"""
Autómata celular de evacuación con GUI y botones en español.

Requisitos:
- Python 3.9+
- numpy
- matplotlib
"""

from dataclasses import dataclass
from bisect import bisect_left
import random
from typing import List, Tuple, Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

# -----------------------------
# Constantes para tipos de celda
# -----------------------------

EMPTY = 0
WALL = -1
OBSTACLE = -2
EXIT_CELL = 1

# Vecindario de Moore (radio 1) + quedarse en el lugar
NEIGHBOR_OFFSETS: List[Tuple[int, int]] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 0),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
]


# -----------------------------
# Clases de datos
# -----------------------------


@dataclass
class Exit:
    id: int
    cells: List[Tuple[int, int]]  # lista de (fila, col)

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
    target_exit: Optional[int] = None

    def pos(self) -> Tuple[int, int]:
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
    Calcula el campo estático para UNA salida usando una propagación tipo Dijkstra.
    Valores bajos = más cerca de la salida.
    """
    h, w = grid_type.shape
    static = np.full((h, w), wall_value, dtype=float)

    import heapq

    pq: List[Tuple[float, int, int]] = []

    # Las celdas de la salida empiezan en 1
    for r, c in exit_obj.cells:
        static[r, c] = 1.0
        heapq.heappush(pq, (1.0, r, c))

    # Direcciones: vecinos 4-dir con coste 1, diagonales con coste lambda_diag
    dirs = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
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
    exits: List[Exit],
    lambda_diag: float = 1.5,
    wall_value: float = 500.0,
) -> np.ndarray:
    """
    Devuelve un tensor (num_exits, H, W) con los campos estáticos para cada salida.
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
        exits: List[Exit],
        agents: List[Agent],
        lambda_diag: float = 1.5,
        wall_value: float = 500.0,
        alpha: float = 5.0,
        T_wait_max: int = 5,
    ):
        """
        grid_type: matriz HxW con EMPTY, WALL, OBSTACLE, EXIT_CELL.
        exits: lista de objetos Exit.
        agents: lista de Agent (personas).
        alpha: peso de la congestión en el campo dinámico.
        T_wait_max: pasos de espera para impaciencia máxima.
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
        self.exit_cells_set = set()
        for ex in exits:
            for rc in ex.cells:
                self.exit_cells_set.add(rc)

    # -------- helpers internos --------

    def _get_alive_agents(self) -> List[Agent]:
        return [ag for ag in self.agents if not ag.evacuated]

    def _compute_exit_distance_info(self, alive_agents: List[Agent]):
        """
        Para cada salida:
        - lista ordenada de distancias estáticas de todos los agentes vivos.
        """
        num_exits = len(self.exits)
        sorted_dists: List[List[float]] = []

        for yi in range(num_exits):
            vals: List[float] = []
            sf = self.static_fields[yi]
            for ag in alive_agents:
                d = sf[ag.row, ag.col]
                vals.append(float(d))
            vals.sort()
            sorted_dists.append(vals)
        return sorted_dists

    @staticmethod
    def _count_front(sorted_dists: List[float], w_cell: float) -> int:
        """
        Número de agentes con distancia estática < w_cell.
        """
        return bisect_left(sorted_dists, w_cell)

    @staticmethod
    def _calc_n(wait, T_wait_max):
        return min(1.0, wait / T_wait_max) if T_wait_max > 0 else 0.0

    @staticmethod
    def _calc_P(w_static, w_static_max, N_front, N_total, n):
        P1 = (w_static / w_static_max) if w_static_max > 0 else 0.0
        P2 = (N_front / N_total) if N_total > 0 else 0.0
        return (1 - n) * P1 + n * P2

    @staticmethod
    def _calc_D(N_front, E_y):
        return N_front / E_y if E_y > 0 else 0.0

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

        intentions: Dict[int, Tuple[int, int]] = {}
        h, w = self.grid_type.shape

        # ---- Elección de salida y celda destino para cada agente ----
        for ag in alive_agents:
            r, c = ag.row, ag.col

            # 1) Elección de salida
            if mode == "base":
                # Solo distancia estática
                best_val = float("inf")
                best_exits: List[int] = []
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
                exit_costs: List[float] = []
                for yi in range(num_exits):
                    w_here = float(self.static_fields[yi, r, c])
                    if w_here >= self.wall_value:
                        exit_costs.append(float("inf"))
                        continue
                    sorted_d = sorted_dists[yi]
                    N_front_here = self._count_front(sorted_d, w_here)
                    max_dist = max_dist_per_exit[yi]
                    n = self._calc_n(ag.wait, self.T_wait_max)
                    P = self._calc_P(w_here, max_dist, N_front_here, N_total, n)
                    D = self._calc_D(N_front_here, self.exits[yi].width)
                    W_dyn = w_here + self.alpha * P * D
                    exit_costs.append(W_dyn)

                best_val = min(exit_costs)
                best_exits = [
                    i for i, val in enumerate(exit_costs) if abs(val - best_val) <= 1e-9
                ]
                target_exit = rng.choice(best_exits)

            ag.target_exit = target_exit

            # 2) Movimiento dentro del vecindario de Moore
            best_val = float("inf")
            best_cells: List[Tuple[int, int]] = []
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
                        # Las celdas de salida no contienen agentes (salen de inmediato)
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
                    n = self._calc_n(ag.wait, self.T_wait_max)
                    P = self._calc_P(w_cell, max_dist, N_front, N_total, n)
                    D = self._calc_D(N_front, self.exits[target_exit].width)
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

        # ---- Resolución de conflictos ----
        dest_to_agents: Dict[Tuple[int, int], List[int]] = {}
        for ag_id, dest in intentions.items():
            dest_to_agents.setdefault(dest, []).append(ag_id)

        moved = set()
        evacuated_now = 0

        for dest, agent_ids in dest_to_agents.items():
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

        # ---- Actualizar contadores de espera ----
        for ag in alive_agents:
            if ag.evacuated:
                continue
            if ag.id in moved:
                ag.wait = 0
            else:
                ag.wait += 1

        return evacuated_now

    # -------- run completo (útil para experimentos) --------

    def run(
        self,
        max_steps: int = 1000,
        mode: str = "adapted",
        rng=None,
        verbose: bool = False,
        record_history: bool = False,
    ):
        """
        Corre la simulación hasta evacuar a todos o llegar a max_steps.
        """
        if rng is None:
            rng = random

        total_agents = len(self.agents)
        evacuated_total = 0
        steps = 0
        history: List[np.ndarray] = []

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
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Sala rectangular sin obstáculos internos y una puerta en la pared izquierda.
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
    cells: List[Tuple[int, int]] = []
    for r in range(start_row, start_row + exit_width):
        grid_type[r, 0] = EXIT_CELL
        cells.append((r, 0))
    exits = [Exit(id=0, cells=cells)]

    # posiciones posibles de agentes (interior)
    possible_positions = [
        (r, c)
        for r in range(1, height - 1)
        for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes para el espacio disponible")

    random.shuffle(possible_positions)
    agents: List[Agent] = []
    for i in range(num_agents):
        r, c = possible_positions[i]
        agents.append(Agent(id=i, row=r, col=c))

    model = EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)
    return model


def create_room_generic(
    height: int,
    width: int,
    exits_cells_list: List[List[Tuple[int, int]]],
    obstacle_cells: Optional[List[Tuple[int, int]]] = None,
    num_agents: int = 100,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Constructor genérico para aula, restaurante, etc.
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
        for r, c in obstacle_cells:
            grid_type[r, c] = OBSTACLE

    # salidas
    exits: List[Exit] = []
    for i, cells in enumerate(exits_cells_list):
        real_cells: List[Tuple[int, int]] = []
        for r, c in cells:
            grid_type[r, c] = EXIT_CELL
            real_cells.append((r, c))
        exits.append(Exit(id=i, cells=real_cells))

    # agentes en celdas vacías
    possible_positions = [
        (r, c)
        for r in range(1, height - 1)
        for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes para el espacio disponible")

    random.shuffle(possible_positions)
    agents: List[Agent] = []
    for i in range(num_agents):
        r, c = possible_positions[i]
        agents.append(Agent(id=i, row=r, col=c))

    model = EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)
    return model


# -----------------------------
# Aula (13x28, 10 mesas, 2 salidas)
# -----------------------------


def classroom_obstacle_cells() -> List[Tuple[int, int]]:
    """
    Obstáculos para 10 mesas (bloques 2x2) en un aula de 13x28.
    """
    cells: List[Tuple[int, int]] = []

    top_rows = [3, 7]  # filas para las filas de mesas
    left_cols = [7, 11, 15, 19, 23]  # 5 columnas de mesas

    for r in top_rows:
        for c in left_cols:
            for dr in (0, 1):
                for dc in (0, 1):
                    cells.append((r + dr, c + dc))

    return cells


def create_classroom_case(
    num_agents: int = 30,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Aula 13x28 con:
      - 10 mesas (2x2)
      - 2 salidas simples en la pared izquierda
      - num_agents estudiantes
    """
    height, width = 13, 28

    obstacle_cells = classroom_obstacle_cells()

    exit1 = [(2, 0)]  # salida superior
    exit2 = [(10, 0)]  # salida inferior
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
# Restaurante (18x28, 18 mesas, 109 personas)
# -----------------------------


def restaurant_obstacle_cells() -> List[Tuple[int, int]]:
    """
    Obstáculos para 18 mesas (bloques 2x2) en un restaurante 18x28.
    """
    cells: List[Tuple[int, int]] = []

    top_rows = [2, 4, 7, 9, 12, 14]  # 6 filas
    left_cols = [5, 13, 21]  # 3 columnas

    for r in top_rows:
        for c in left_cols:
            for dr in (0, 1):
                for dc in (0, 1):
                    cells.append((r + dr, c + dc))

    return cells


def create_restaurant_contiguous_exit(
    exit_width: int,
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Restaurante 18x28 con UNA salida contigua en la pared izquierda.
    """
    height, width = 18, 28

    obstacle_cells = restaurant_obstacle_cells() if with_obstacles else []

    center = height // 2  # 9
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


def create_restaurant_single_exit(
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """Restaurante con una puerta simple (ancho 1)."""
    return create_restaurant_contiguous_exit(
        exit_width=1,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_double_exit(
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """Restaurante con una puerta doble (ancho 2)."""
    return create_restaurant_contiguous_exit(
        exit_width=2,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_quadruple_exit(
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """Restaurante con una puerta cuádruple (ancho 4)."""
    return create_restaurant_contiguous_exit(
        exit_width=4,
        num_agents=num_agents,
        with_obstacles=with_obstacles,
        seed=seed,
    )


def create_restaurant_two_single_exits(
    row1: int = 5,
    row2: int = 13,
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Restaurante 18x28 con DOS puertas simples en la pared izquierda.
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


def create_restaurant_two_double_exits(
    row_top1: int = 5,
    row_top2: int = 12,
    door_height: int = 2,
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """
    Restaurante 18x28 con DOS puertas dobles en la pared izquierda.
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
# Visualización (imágenes, campos)
# -----------------------------


def model_to_image(model: EvacuationModel) -> np.ndarray:
    """
    Convierte el estado del modelo en matriz de enteros:
        0 = vacío
        1 = pared
        2 = obstáculo
        3 = salida
        4 = agente
    """
    h, w = model.grid_type.shape
    img = np.zeros((h, w), dtype=int)

    img[model.grid_type == WALL] = 1
    img[model.grid_type == OBSTACLE] = 2

    if model.exit_cells_set:
        rows, cols = zip(*model.exit_cells_set)
        img[list(rows), list(cols)] = 3

    for ag in model.agents:
        if not ag.evacuated:
            img[ag.row, ag.col] = 4

    return img


def plot_static_field(model: EvacuationModel, exit_id: int = 0):
    """
    Muestra el campo estático para una salida.
    """
    field = model.static_fields[exit_id]
    plt.figure()
    plt.imshow(field, origin="upper")
    plt.title(f"Campo estático - salida {exit_id}")
    plt.colorbar(label="peso estático")
    plt.axis("off")
    plt.show()


def compute_dynamic_field(model: EvacuationModel, exit_id: int = 0) -> np.ndarray:
    """
    Campo dinámico aproximado:
    W_dyn(r,c) = W_static + alpha * P * D
    """
    alive = model._get_alive_agents()
    N_total = len(alive)
    if N_total == 0:
        return model.static_fields[exit_id].copy()

    all_sorted_dists = model._compute_exit_distance_info(alive)
    sorted_d = all_sorted_dists[exit_id]
    max_dist = sorted_d[-1] if sorted_d else 1.0

    if model.T_wait_max > 0:
        avg_n = sum(min(1.0, ag.wait / model.T_wait_max) for ag in alive) / N_total
    else:
        avg_n = 0.0

    h, w = model.grid_type.shape
    dyn = np.full((h, w), np.nan, dtype=float)

    for r in range(h):
        for c in range(w):
            if model.grid_type[r, c] in (WALL, OBSTACLE):
                continue

            w_cell = float(model.static_fields[exit_id, r, c])
            if w_cell >= model.wall_value:
                continue

            N_front = bisect_left(sorted_d, w_cell)
            P1 = (w_cell / max_dist) if max_dist > 0 else 0.0
            P2 = (N_front / N_total) if N_total > 0 else 0.0
            P = (1 - avg_n) * P1 + avg_n * P2
            D = (
                (N_front / model.exits[exit_id].width)
                if model.exits[exit_id].width > 0
                else 0.0
            )

            dyn[r, c] = w_cell + model.alpha * P * D

    return dyn


def plot_dynamic_field(model: EvacuationModel, exit_id: int = 0):
    """
    Muestra el campo dinámico aproximado para una salida.
    """
    field = compute_dynamic_field(model, exit_id=exit_id)
    plt.figure()
    plt.imshow(field, origin="upper")
    plt.title(f"Campo dinámico (aprox.) - salida {exit_id}")
    plt.colorbar(label="peso dinámico")
    plt.axis("off")
    plt.show()


# -----------------------------
# GUI con botones en español
# -----------------------------


class EvacuationGUI:
    def __init__(
        self,
        scenarios: List[Tuple[str, callable]],
        max_steps: int = 500,
        mode: str = "adapted",
        interval: int = 200,
    ):
        """
        scenarios: lista de (nombre, función_constructor) donde la función
                   devuelve un EvacuationModel.
        """
        self.scenarios = scenarios
        self.scenario_index = 0
        self.max_steps = max_steps
        self.mode = mode
        self.interval = interval

        self.model: Optional[EvacuationModel] = None
        self.total_agents = 0
        self.evacuated_total = 0
        self.step_count = 0

        # Figura y eje principal
        self.fig, self.ax = plt.subplots()
        plt.subplots_adjust(bottom=0.25)  # espacio para botones

        # Texto con nombres en la esquina inferior derecha
        self.fig.text(
            0.99,
            0.01,
            "Fredy Anaya\nDaniel Ceron\nJuan",
            ha="right",
            va="bottom",
            fontsize=8,
            color="gray",
        )

        # Cargar primer escenario
        self.load_scenario(0)
        img = model_to_image(self.model)
        self.im = self.ax.imshow(img, origin="upper")
        self.ax.axis("off")
        self.ax.set_title(self._make_title())

        # Animación (inicialmente en pausa)
        self.ani = FuncAnimation(
            self.fig,
            self._update,
            frames=self.max_steps,
            interval=self.interval,
            blit=False,
            repeat=False,
        )
        self.ani.event_source.stop()

        # Crear botones
        self._create_buttons()

    # ---- gestión de escenarios ----

    def current_label(self) -> str:
        return self.scenarios[self.scenario_index][0]

    def load_scenario(self, idx: int):
        label, builder = self.scenarios[idx]
        self.model = builder()
        self.total_agents = len(self.model.agents)
        self.evacuated_total = 0
        self.step_count = 0

    def _make_title(self) -> str:
        return (
            f"{self.current_label()} - paso {self.step_count} | "
            f"evacuados: {self.evacuated_total}/{self.total_agents}"
        )

    # ---- actualización de animación ----

    def _update(self, frame):
        if self.model is None:
            return self.im

        if self.evacuated_total >= self.total_agents:
            self.ax.set_title(
                f"{self.current_label()} - terminado en {self.step_count} pasos | "
                f"evacuados: {self.evacuated_total}/{self.total_agents}"
            )
            self.ani.event_source.stop()
            return self.im

        evacuated_now = self.model.step(mode=self.mode)
        self.evacuated_total += evacuated_now
        self.step_count += 1

        img = model_to_image(self.model)
        self.im.set_data(img)
        self.ax.set_title(self._make_title())
        return self.im

    # ---- creación de botones ----

    def _create_buttons(self):
        ax_play = plt.axes([0.10, 0.05, 0.10, 0.07])
        ax_pause = plt.axes([0.22, 0.05, 0.10, 0.07])
        ax_reset = plt.axes([0.34, 0.05, 0.10, 0.07])
        ax_next = plt.axes([0.46, 0.05, 0.14, 0.07])
        ax_static = plt.axes([0.62, 0.05, 0.14, 0.07])
        ax_dynamic = plt.axes([0.78, 0.05, 0.14, 0.07])

        self.btn_play = Button(ax_play, "Iniciar")
        self.btn_pause = Button(ax_pause, "Pausa")
        self.btn_reset = Button(ax_reset, "Reiniciar")
        self.btn_next = Button(ax_next, "Siguiente")
        self.btn_static = Button(ax_static, "Estático")
        self.btn_dynamic = Button(ax_dynamic, "Dinámico")

        self.btn_play.on_clicked(self.on_play)
        self.btn_pause.on_clicked(self.on_pause)
        self.btn_reset.on_clicked(self.on_reset)
        self.btn_next.on_clicked(self.on_next)
        self.btn_static.on_clicked(self.on_static)
        self.btn_dynamic.on_clicked(self.on_dynamic)

    # ---- callbacks de botones ----

    def on_play(self, event):
        self.ani.event_source.start()

    def on_pause(self, event):
        self.ani.event_source.stop()

    def on_reset(self, event):
        self.ani.event_source.stop()
        self.load_scenario(self.scenario_index)
        img = model_to_image(self.model)
        self.im.set_data(img)
        self.ax.set_title(self._make_title())
        self.fig.canvas.draw_idle()

    def on_next(self, event):
        self.ani.event_source.stop()
        self.scenario_index = (self.scenario_index + 1) % len(self.scenarios)
        self.load_scenario(self.scenario_index)
        img = model_to_image(self.model)
        self.im.set_data(img)
        self.ax.set_title(self._make_title())
        self.fig.canvas.draw_idle()

    def on_static(self, event):
        if self.model is not None:
            plot_static_field(self.model, exit_id=0)

    def on_dynamic(self, event):
        if self.model is not None:
            plot_dynamic_field(self.model, exit_id=0)


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    # Lista de escenarios que se recorren con "Siguiente"
    scenarios = [
        ("Aula (13x28)", lambda: create_classroom_case(seed=1)),
        (
            "Restaurante (1 puerta)",
            lambda: create_restaurant_single_exit(seed=0, with_obstacles=True),
        ),
        (
            "Restaurante (2 puertas dobles)",
            lambda: create_restaurant_two_double_exits(seed=0, with_obstacles=True),
        ),
    ]

    gui = EvacuationGUI(scenarios, max_steps=600, mode="adapted", interval=120)
    plt.show()
