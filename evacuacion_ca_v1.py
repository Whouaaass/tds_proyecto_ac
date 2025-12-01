"""
Modelo de evacuación basado en autómatas celulares
--------------------------------------------------

Implementa un modelo 2D con:
- Vecindario de Moore.
- Campo estático por salida (distancia).
- Versión base: solo campo estático.
- Versión adaptada: distancia + congestión + "impaciencia" por tiempo esperando.

Basado en:
- Simulating Evacuations with Obstacles Using a Modified Dynamic Cellular Automata Model (2012)
"""

from dataclasses import dataclass
from bisect import bisect_left
import numpy as np
import random
import matplotlib.pyplot as plt

# -----------------------------
# Constantes para el tipo de celda
# -----------------------------

EMPTY = 0      # espacio libre
WALL = -1      # pared/borde
OBSTACLE = -2  # obstáculo interno (mesas, muros, etc.)
EXIT_CELL = 1  # celda de salida

# Vecindario de Moore (radio 1) + quedarse quieto
NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),  (0, 0),  (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


# -----------------------------
# Clases básicas
# -----------------------------

@dataclass
class Exit:
    id: int
    cells: list  # lista de (fila, columna)

    @property
    def width(self) -> int:
        return len(self.cells)


@dataclass
class Agent:
    id: int
    row: int
    col: int
    wait: int = 0
    evacuated: bool = False
    target_exit: int | None = None

    def pos(self):
        return self.row, self.col


# -----------------------------
# Campo estático (distancia a salidas)
# -----------------------------

def compute_static_field_single_exit(
    grid_type: np.ndarray,
    exit_obj: Exit,
    lambda_diag: float = 1.5,
    wall_value: float = 500.0,
) -> np.ndarray:
    """
    Calcula el campo estático (distancia efectiva) para UNA salida,
    usando una especie de Dijkstra sobre la grilla.
    """
    h, w = grid_type.shape
    static = np.full((h, w), wall_value, dtype=float)

    import heapq
    pq: list[tuple[float, int, int]] = []

    # Las celdas de la salida tienen valor 1
    for (r, c) in exit_obj.cells:
        static[r, c] = 1.0
        heapq.heappush(pq, (1.0, r, c))

    # Propagación a vecinos
    dirs = [
        (-1, 0), (1, 0), (0, -1), (0, 1),      # vertical / horizontal (coste 1)
        (-1, -1), (-1, 1), (1, -1), (1, 1),    # diagonales (coste lambda_diag)
    ]

    while pq:
        val, r, c = heapq.heappop(pq)
        if val > static[r, c]:
            continue
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            if grid_type[nr, nc] in (WALL, OBSTACLE):
                continue
            move_cost = 1.0 if abs(dr) + abs(dc) == 1 else lambda_diag
            new_val = val + move_cost
            if new_val < static[nr, nc]:
                static[nr, nc] = new_val
                heapq.heappush(pq, (new_val, nr, nc))
    return static


def compute_static_fields(
    grid_type: np.ndarray,
    exits: list[Exit],
    lambda_diag: float = 1.5,
    wall_value: float = 500.0,
) -> np.ndarray:
    """
    Devuelve un tensor (num_exits, H, W) con los campos estáticos
    para cada salida.
    """
    fields = [
        compute_static_field_single_exit(grid_type, ex, lambda_diag, wall_value)
        for ex in exits
    ]
    return np.stack(fields, axis=0)


# -----------------------------
# Modelo de evacuación
# -----------------------------

class EvacuationModel:
    def __init__(
        self,
        grid_type: np.ndarray,
        exits: list[Exit],
        agents: list[Agent],
        lambda_diag: float = 1.5,
        wall_value: float = 500.0,
        alpha: float = 5.0,
        T_wait_max: int = 5,
    ):
        """
        grid_type: matriz HxW con EMPTY, WALL, OBSTACLE, EXIT_CELL.
        exits: lista de objetos Exit.
        agents: lista de objetos Agent.
        alpha: peso de la congestión en el campo dinámico.
        T_wait_max: pasos de espera para alcanzar impaciencia máxima (n = 1).
        """
        self.grid_type = grid_type
        self.exits = exits
        self.agents = agents
        self.lambda_diag = lambda_diag
        self.wall_value = wall_value
        self.alpha = alpha
        self.T_wait_max = T_wait_max

        # Campo estático por salida
        self.static_fields = compute_static_fields(
            grid_type, exits, lambda_diag, wall_value
        )

        h, w = grid_type.shape
        # occupancy[r, c] = id del agente o -1 si está vacío
        self.occupancy = np.full((h, w), -1, dtype=int)
        for ag in agents:
            self.occupancy[ag.row, ag.col] = ag.id

        # Conjunto de celdas de salida
        self.exit_cells_set: set[tuple[int, int]] = set()
        for ex in exits:
            for rc in ex.cells:
                self.exit_cells_set.add(rc)

    # -------- utilidades internas --------

    def _get_alive_agents(self) -> list[Agent]:
        return [ag for ag in self.agents if not ag.evacuated]

    def _compute_exit_distance_info(self, alive_agents: list[Agent]):
        """
        Para cada salida:
        - lista ordenada de distancias estáticas de TODOS los agentes vivos.
        """
        num_exits = len(self.exits)
        sorted_dists = []

        for yi in range(num_exits):
            vals: list[float] = []
            sf = self.static_fields[yi]
            for ag in alive_agents:
                d = sf[ag.row, ag.col]
                vals.append(float(d))
            vals.sort()
            sorted_dists.append(vals)
        return sorted_dists

    @staticmethod
    def _count_front(sorted_dists: list[float], w_cell: float) -> int:
        """
        Número de agentes con distancia estática < w_cell.
        """
        return bisect_left(sorted_dists, w_cell)

    # -------- un paso de simulación --------

    def step(self, mode: str = "adapted", rng=None) -> int:
        """
        Ejecuta un paso de tiempo.
        mode: "base" o "adapted".
        Devuelve cuántos agentes evacuaron en ESTE paso.
        """
        if rng is None:
            rng = random

        alive_agents = self._get_alive_agents()
        if not alive_agents:
            return 0

        num_exits = len(self.exits)
        N_total = len(alive_agents)

        if mode == "base":
            sorted_dists = None
            max_dist_per_exit = None
        else:
            sorted_dists = self._compute_exit_distance_info(alive_agents)
            max_dist_per_exit = []
            for yi in range(num_exits):
                if sorted_dists[yi]:
                    max_dist_per_exit.append(sorted_dists[yi][-1])
                else:
                    max_dist_per_exit.append(1.0)

        intentions: dict[int, tuple[int, int]] = {}
        h, w = self.grid_type.shape

        # ---- seleccionar salida y celda destino para cada agente ----
        for ag in alive_agents:
            r, c = ag.row, ag.col

            # 1) Elección de salida
            if mode == "base":
                # Solo distancia estática
                best_val = float("inf")
                best_exits = []
                for yi in range(num_exits):
                    d = self.static_fields[yi, r, c]
                    if d < best_val - 1e-9:
                        best_val = d
                        best_exits = [yi]
                    elif abs(d - best_val) <= 1e-9:
                        best_exits.append(yi)
                target_exit = rng.choice(best_exits)
            else:
                # Distancia + congestión + impaciencia
                exit_costs: list[float] = []
                for yi in range(num_exits):
                    w_here = float(self.static_fields[yi, r, c])
                    if w_here >= self.wall_value:
                        exit_costs.append(float("inf"))
                        continue
                    sorted_d = sorted_dists[yi]
                    N_front_here = self._count_front(sorted_d, w_here)
                    max_dist = max_dist_per_exit[yi]
                    P1 = (w_here / max_dist) if max_dist > 0 else 0.0
                    P2 = (N_front_here / N_total) if N_total > 0 else 0.0
                    n = (
                        min(1.0, ag.wait / self.T_wait_max)
                        if self.T_wait_max > 0
                        else 0.0
                    )
                    P = (1 - n) * P1 + n * P2
                    D = (
                        N_front_here / self.exits[yi].width
                        if self.exits[yi].width > 0
                        else 0.0
                    )
                    W_dyn = w_here + self.alpha * P * D
                    exit_costs.append(W_dyn)

                best_val = min(exit_costs)
                best_exits = [
                    i for i, val in enumerate(exit_costs) if abs(val - best_val) <= 1e-9
                ]
                target_exit = rng.choice(best_exits)

            ag.target_exit = target_exit

            # 2) Elección de celda dentro del vecindario de Moore
            best_val = float("inf")
            best_cells: list[tuple[int, int]] = []
            for dr, dc in NEIGHBOR_OFFSETS:
                nr, nc = r + dr, c + dc
                if nr < 0 or nr >= h or nc < 0 or nc >= w:
                    continue
                cell_type = self.grid_type[nr, nc]
                if cell_type in (WALL, OBSTACLE):
                    continue

                # Si no se queda quieto, la celda debe estar libre
                if (nr, nc) != (r, c):
                    if self.occupancy[nr, nc] != -1:
                        # (las celdas de salida nunca tienen agentes, porque evacúan)
                        continue

                if mode == "base":
                    val = self.static_fields[target_exit, nr, nc]
                else:
                    w_cell = float(self.static_fields[target_exit, nr, nc])
                    if w_cell >= self.wall_value:
                        continue
                    sorted_d = sorted_dists[target_exit]
                    N_front = self._count_front(sorted_d, w_cell)
                    max_dist = max_dist_per_exit[target_exit]
                    P1 = (w_cell / max_dist) if max_dist > 0 else 0.0
                    P2 = (N_front / N_total) if N_total > 0 else 0.0
                    n = (
                        min(1.0, ag.wait / self.T_wait_max)
                        if self.T_wait_max > 0
                        else 0.0
                    )
                    P = (1 - n) * P1 + n * P2
                    D = (
                        N_front / self.exits[target_exit].width
                        if self.exits[target_exit].width > 0
                        else 0.0
                    )
                    val = w_cell + self.alpha * P * D

                if val < best_val - 1e-9:
                    best_val = val
                    best_cells = [(nr, nc)]
                elif abs(val - best_val) <= 1e-9:
                    best_cells.append((nr, nc))

            if best_cells:
                dest = rng.choice(best_cells)
            else:
                dest = (r, c)
            intentions[ag.id] = dest

        # ---- resolución de conflictos de movimiento ----
        dest_to_agents: dict[tuple[int, int], list[int]] = {}
        for ag_id, dest in intentions.items():
            dest_to_agents.setdefault(dest, []).append(ag_id)

        moved: set[int] = set()
        evacuated_now = 0

        for dest, agent_ids in dest_to_agents.items():
            # Si varios quieren la misma celda, se elige uno al azar
            if len(agent_ids) == 1:
                chosen_id = agent_ids[0]
            else:
                chosen_id = rng.choice(agent_ids)

            dest_r, dest_c = dest
            chosen_agent = self.agents[chosen_id]
            if chosen_agent.evacuated:
                continue

            old_r, old_c = chosen_agent.row, chosen_agent.col

            if (dest_r, dest_c) == (old_r, old_c):
                moved_here = False
            elif (dest_r, dest_c) in self.exit_cells_set:
                # El agente sale del sistema
                chosen_agent.evacuated = True
                self.occupancy[old_r, old_c] = -1
                evacuated_now += 1
                moved_here = True
            else:
                # Movimiento normal
                self.occupancy[old_r, old_c] = -1
                self.occupancy[dest_r, dest_c] = chosen_agent.id
                chosen_agent.row, chosen_agent.col = dest_r, dest_c
                moved_here = True

            if moved_here:
                moved.add(chosen_id)
            # Los otros agentes que querían la misma celda se quedan donde estaban

        # ---- actualizar contadores de espera ----
        for ag in alive_agents:
            if ag.evacuated:
                continue
            if ag.id in moved:
                ag.wait = 0
            else:
                ag.wait += 1

        return evacuated_now

    # -------- ejecución completa --------

    def run(
        self,
        max_steps: int = 1000,
        mode: str = "adapted",
        rng=None,
        verbose: bool = False,
        record_history: bool = False,
    ):
        """
        Ejecuta la simulación hasta evacuar a todos o llegar a max_steps.
        Devuelve:
            {
              "steps": pasos_totales,
              "evacuated": número de evacuados,
              "history": [ocupancy_t] (opcional)
            }
        """
        if rng is None:
            rng = random

        total_agents = len(self.agents)
        evacuated_total = 0
        steps = 0
        history: list[np.ndarray] = []

        while steps < max_steps:
            evacuated_now = self.step(mode=mode, rng=rng)
            evacuated_total += evacuated_now
            steps += 1

            if verbose:
                print(
                    f"Paso {steps}: evacuados_este_paso={evacuated_now}, "
                    f"evacuados_totales={evacuated_total}"
                )

            if record_history:
                history.append(self.occupancy.copy())

            if evacuated_total >= total_agents:
                break

        result = {"steps": steps, "evacuated": evacuated_total}
        if record_history:
            result["history"] = history
        return result


# -----------------------------
# Constructores de escenarios
# -----------------------------

def create_simple_room(
    height: int = 14,
    width: int = 18,
    exit_width: int = 4,
    num_agents: int = 150,
    seed: int | None = None,
) -> EvacuationModel:
    """
    Sala rectangular sin obstáculos, una salida en la pared izquierda (como en el paper).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid_type = np.full((height, width), EMPTY, dtype=int)

    # paredes externas
    grid_type[0, :] = WALL
    grid_type[-1, :] = WALL
    grid_type[:, 0] = WALL
    grid_type[:, -1] = WALL

    # salida en el centro de la pared izquierda (columna 0)
    center = height // 2
    start_row = center - exit_width // 2
    cells = []
    for r in range(start_row, start_row + exit_width):
        grid_type[r, 0] = EXIT_CELL
        cells.append((r, 0))
    exits = [Exit(id=0, cells=cells)]

    # posiciones posibles para los agentes (interior, sin salidas ni obstáculos)
    possible_positions = [
        (r, c)
        for r in range(1, height - 1)
        for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes para el espacio disponible")

    random.shuffle(possible_positions)
    agents: list[Agent] = []
    for i in range(num_agents):
        r, c = possible_positions[i]
        agents.append(Agent(id=i, row=r, col=c))

    model = EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)
    return model


def create_room_generic(
    height: int,
    width: int,
    exits_cells_list: list[list[tuple[int, int]]],
    obstacle_cells: list[tuple[int, int]] | None = None,
    num_agents: int = 100,
    seed: int | None = None,
) -> EvacuationModel:
    """
    Constructor genérico para que armes tus propios casos (aula, restaurante, etc.).

    exits_cells_list: lista de listas de celdas, una lista por salida.
    obstacle_cells: lista de celdas que se marcan como OBSTACLE.
    Las coordenadas son (fila, columna) empezando en 0.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid_type = np.full((height, width), EMPTY, dtype=int)

    # paredes externas
    grid_type[0, :] = WALL
    grid_type[-1, :] = WALL
    grid_type[:, 0] = WALL
    grid_type[:, -1] = WALL

    # obstáculos internos
    if obstacle_cells:
        for (r, c) in obstacle_cells:
            grid_type[r, c] = OBSTACLE

    # salidas
    exits: list[Exit] = []
    for i, cells in enumerate(exits_cells_list):
        real_cells: list[tuple[int, int]] = []
        for (r, c) in cells:
            grid_type[r, c] = EXIT_CELL
            real_cells.append((r, c))
        exits.append(Exit(id=i, cells=real_cells))

    # agentes en celdas vacías interiores
    possible_positions = [
        (r, c)
        for r in range(1, height - 1)
        for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes para el espacio disponible")

    random.shuffle(possible_positions)
    agents: list[Agent] = []
    for i in range(num_agents):
        r, c = possible_positions[i]
        agents.append(Agent(id=i, row=r, col=c))

    model = EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)
    return model

# ============================
# AULA 13x28 (10 mesas, 30 alumnos)
# ============================

def classroom_obstacle_cells():
    """
    Devuelve la lista de celdas ocupadas por las 10 mesas (obstáculos)
    en un aula de 13x28. Cada mesa es un bloque de 2x2 celdas.

    Diseño inspirado en la Figura 8 del artículo:
    - Dos filas de mesas (adelante y atrás).
    - Cinco columnas de mesas.
    """
    cells = []

    # Filas "superiores" y "inferiores" de mesas (dentro del aula, lejos de las paredes)
    top_rows = [3, 7]                     # filas de arriba para cada bloque de mesas
    left_cols = [7, 11, 15, 19, 23]       # columnas iniciales de cada mesa (2x2)

    for r in top_rows:
        for c in left_cols:
            for dr in (0, 1):
                for dc in (0, 1):
                    cells.append((r + dr, c + dc))

    return cells


def create_classroom_case(num_agents: int = 30,
                            seed: int | None = None) -> EvacuationModel:
    """
    Crea el escenario de aula de 13x28 con:
      - 10 mesas (obstáculos 2x2) distribuidas en 2 filas x 5 columnas.
      - 2 salidas simples (ancho 1) en la pared izquierda.
      - 30 estudiantes distribuidos aleatoriamente en celdas libres.

    Coincide en tamaño y números con el aula del artículo (13x28, 10 mesas, 30 ocupantes). :contentReference[oaicite:2]{index=2}
    """
    height, width = 13, 28

    # Obstáculos (mesas)
    obstacle_cells = classroom_obstacle_cells()

    # Dos salidas de 1 celda en la pared izquierda, cerca de las esquinas
    exit1 = [(2, 0)]    # salida superior
    exit2 = [(10, 0)]   # salida inferior
    exits_cells_list = [exit1, exit2]

    # Reutilizamos la función genérica que ya tienes
    return create_room_generic(
        height=height,
        width=width,
        exits_cells_list=exits_cells_list,
        obstacle_cells=obstacle_cells,
        num_agents=num_agents,
        seed=seed,
    )


# ============================
# RESTAURANTE 18x28 (18 mesas, 109 personas)
# ============================

def restaurant_obstacle_cells():
    """
    Devuelve la lista de celdas de las 18 mesas (obstáculos) para
    un restaurante de 18x28.

    - 6 filas de mesas (top_rows)
    - 3 columnas de mesas (left_cols)
    - Cada mesa es 2x2 celdas

    Es un diseño razonable y ordenado, inspirado en la distribución
    con pasillos de la Figura 12 del artículo. :contentReference[oaicite:4]{index=4}
    """
    cells = []

    # Filas iniciales de cada fila de mesas (todas dentro del área útil)
    top_rows = [2, 4, 7, 9, 12, 14]       # 6 filas de mesas

    # Columnas iniciales de cada columna de mesas
    left_cols = [5, 13, 21]               # 3 columnas de mesas

    for r in top_rows:
        for c in left_cols:
            for dr in (0, 1):
                for dc in (0, 1):
                    cells.append((r + dr, c + dc))

    return cells


def create_restaurant_contiguous_exit(exit_width: int,
                                      num_agents: int = 109,
                                      with_obstacles: bool = True,
                                      seed: int | None = None) -> EvacuationModel:
    """
    Restaurante 18x28 con UNA salida contigua en la pared izquierda.

    Parámetros:
      - exit_width: 1 (simple), 2 (doble), 4 (cuádruple), etc.
      - with_obstacles: True para incluir las 18 mesas, False para escenario sin mesas.
      - num_agents: normalmente 109 para copiar el paper. :contentReference[oaicite:6]{index=6}
    """
    height, width = 18, 28

    obstacle_cells = restaurant_obstacle_cells() if with_obstacles else []

    # Puerta centrada en la pared izquierda
    center = height // 2       # 9
    start_row = center - exit_width // 2
    exit_cells = [(r, 0) for r in range(start_row, start_row + exit_width)]

    return create_room_generic(
        height=height,
        width=width,
        exits_cells_list=[exit_cells],
        obstacle_cells=obstacle_cells,
        num_agents=num_agents,
        seed=seed,
    )


def create_restaurant_single_exit(num_agents: int = 109,
                                  with_obstacles: bool = True,
                                  seed: int | None = None) -> EvacuationModel:
    """Atajo: restaurante con una puerta simple (ancho 1) centrada."""
    return create_restaurant_contiguous_exit(
        exit_width=1,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_double_exit(num_agents: int = 109,
                                  with_obstacles: bool = True,
                                  seed: int | None = None) -> EvacuationModel:
    """Atajo: restaurante con una puerta doble (ancho 2) centrada."""
    return create_restaurant_contiguous_exit(
        exit_width=2,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_quadruple_exit(num_agents: int = 109,
                                     with_obstacles: bool = True,
                                     seed: int | None = None) -> EvacuationModel:
    """Atajo: restaurante con una puerta cuádruple (ancho 4) centrada."""
    return create_restaurant_contiguous_exit(
        exit_width=4,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_two_single_exits(row1: int = 5,
                                       row2: int = 13,
                                       num_agents: int = 109,
                                       with_obstacles: bool = True,
                                       seed: int | None = None) -> EvacuationModel:
    """
    Restaurante 18x28 con DOS puertas simples (ancho 1) en la pared izquierda.

    row1, row2: filas (dentro de 1..16) donde se ubica cada puerta.

    Por defecto las ponemos separadas verticalmente, en posiciones
    razonables cerca del centro y de los pasillos laterales.
    """
    height, width = 18, 28
    obstacle_cells = restaurant_obstacle_cells() if with_obstacles else []

    exit1 = [(row1, 0)]
    exit2 = [(row2, 0)]
    exits_cells_list = [exit1, exit2]

    return create_room_generic(
        height=height,
        width=width,
        exits_cells_list=exits_cells_list,
        obstacle_cells=obstacle_cells,
        num_agents=num_agents,
        seed=seed,
    )


def create_restaurant_two_double_exits(row_top1: int = 5,
                                       row_top2: int = 12,
                                       door_height: int = 2,
                                       num_agents: int = 109,
                                       with_obstacles: bool = True,
                                       seed: int | None = None) -> EvacuationModel:
    """
    Restaurante 18x28 con DOS puertas dobles (ancho = door_height) en la pared izquierda.

    - row_top1: fila superior de la primera puerta.
    - row_top2: fila superior de la segunda puerta.
    - door_height: alto de cada puerta (normalmente 2 → puerta doble).

    Esto imita el caso de la Figura 19, donde hay dos puertas dobles. :contentReference[oaicite:8]{index=8}
    """
    height, width = 18, 28
    obstacle_cells = restaurant_obstacle_cells() if with_obstacles else []

    exit1 = [(r, 0) for r in range(row_top1, row_top1 + door_height)]
    exit2 = [(r, 0) for r in range(row_top2, row_top2 + door_height)]
    exits_cells_list = [exit1, exit2]

    return create_room_generic(
        height=height,
        width=width,
        exits_cells_list=exits_cells_list,
        obstacle_cells=obstacle_cells,
        num_agents=num_agents,
        seed=seed,
    )


# -----------------------------
# Visualización sencilla
# -----------------------------

def plot_state(model: EvacuationModel, step: int | None = None):
    """
    Muestra el estado actual (paredes, obstáculos, salidas y agentes)
    usando imshow de matplotlib.
    """
    h, w = model.grid_type.shape
    img = np.zeros((h, w), dtype=int)  # 0 = vacío

    img[model.grid_type == WALL] = 1
    img[model.grid_type == OBSTACLE] = 2
    if model.exit_cells_set:
        rows, cols = zip(*model.exit_cells_set)
        img[list(rows), list(cols)] = 3

    for ag in model.agents:
        if not ag.evacuated:
            img[ag.row, ag.col] = 4

    plt.figure()
    plt.imshow(img, origin="upper")
    title = "Estado"
    if step is not None:
        title += f" (paso {step})"
    plt.title(title)
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    # ====== AULA ======
    print("=== Aula 13x28, 10 mesas, 2 salidas simples, 30 estudiantes ===")
    aula_base = create_classroom_case(seed=1)
    aula_adapt = create_classroom_case(seed=1)

    # Ver el estado inicial del aula (versión base)
    plot_state(aula_base, step=0)

    res_aula_base = aula_base.run(max_steps=400, mode="base")
    res_aula_adapt = aula_adapt.run(max_steps=400, mode="adapted")

    print("Aula - pasos hasta evacuar (BASE):    ", res_aula_base["steps"])
    print("Aula - pasos hasta evacuar (ADAPTADO):", res_aula_adapt["steps"])

    # Ver los estados finales
    plot_state(aula_base, step=res_aula_base["steps"])
    plot_state(aula_adapt, step=res_aula_adapt["steps"])

    # ====== RESTAURANTE: una sola puerta simple, con mesas ======
    print("\n=== Restaurante 18x28, 18 mesas, 1 puerta simple centrada, 109 personas ===")
    rest_base = create_restaurant_single_exit(seed=0, with_obstacles=True)
    rest_adapt = create_restaurant_single_exit(seed=0, with_obstacles=True)

    # Estado inicial restaurante
    plot_state(rest_base, step=0)

    res_rest_base = rest_base.run(max_steps=1000, mode="base")
    res_rest_adapt = rest_adapt.run(max_steps=1000, mode="adapted")

    print("Restaurante (1 puerta simple) - BASE:    ", res_rest_base["steps"])
    print("Restaurante (1 puerta simple) - ADAPTADO:", res_rest_adapt["steps"])

    # Estados finales restaurante
    plot_state(rest_base, step=res_rest_base["steps"])
    plot_state(rest_adapt, step=res_rest_adapt["steps"])

    # ====== RESTAURANTE: dos puertas dobles (caso más eficiente) ======
    print("\n=== Restaurante 18x28, 18 mesas, 2 puertas dobles, 109 personas ===")
    rest2 = create_restaurant_two_double_exits(seed=0, with_obstacles=True)
    res_rest2 = rest2.run(max_steps=1000, mode="adapted")
    print("Restaurante (2 puertas dobles, adaptado) - pasos:", res_rest2["steps"])

    plot_state(rest2, step=res_rest2["steps"])
