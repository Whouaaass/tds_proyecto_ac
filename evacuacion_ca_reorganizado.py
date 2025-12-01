"""
Modelo de evacuación basado en autómatas celulares
--------------------------------------------------
Estructura modularizada para mejor legibilidad
"""

from dataclasses import dataclass
from bisect import bisect_left
import numpy as np
import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from typing import Optional

# =============================================================================
# SECCIÓN 1: CONSTANTES Y CONFIGURACIÓN
# =============================================================================

# Tipos de celda
EMPTY = 0
WALL = -1
OBSTACLE = -2
EXIT_CELL = 1

# Vecindario de Moore (radio 1) + quedarse quieto
NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),  (0, 0),  (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


# =============================================================================
# SECCIÓN 2: CLASES DE DATOS
# =============================================================================

@dataclass
class Exit:
    """Representa una salida de evacuación"""
    id: int
    cells: list  # lista de (fila, columna)

    @property
    def width(self) -> int:
        return len(self.cells)


@dataclass
class Agent:
    """Representa un agente (persona) en la simulación"""
    id: int
    row: int
    col: int
    wait: int = 0
    evacuated: bool = False
    target_exit: Optional[int] = None

    def pos(self):
        return self.row, self.col


# =============================================================================
# SECCIÓN 3: CÁLCULO DE CAMPOS ESTÁTICOS
# =============================================================================

def compute_static_field_single_exit(
    grid_type: np.ndarray,
    exit_obj: Exit,
    lambda_diag: float = 1.5,
    wall_value: float = 500.0,
) -> np.ndarray:
    """
    Calcula el campo estático (distancia efectiva) para UNA salida
    usando Dijkstra sobre la grilla.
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
        (-1, 0), (1, 0), (0, -1), (0, 1),      # vertical / horizontal
        (-1, -1), (-1, 1), (1, -1), (1, 1),    # diagonales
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
    """Calcula campos estáticos para todas las salidas"""
    fields = [
        compute_static_field_single_exit(grid_type, ex, lambda_diag, wall_value)
        for ex in exits
    ]
    return np.stack(fields, axis=0)


# =============================================================================
# SECCIÓN 4: MODELO DE EVACUACIÓN (CORE)
# =============================================================================

class EvacuationModel:
    """Modelo principal de simulación de evacuación"""
    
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
        self.occupancy = np.full((h, w), -1, dtype=int)
        for ag in agents:
            self.occupancy[ag.row, ag.col] = ag.id

        self.exit_cells_set: set[tuple[int, int]] = set()
        for ex in exits:
            for rc in ex.cells:
                self.exit_cells_set.add(rc)

    def _get_alive_agents(self) -> list[Agent]:
        """Retorna lista de agentes no evacuados"""
        return [ag for ag in self.agents if not ag.evacuated]

    def _compute_exit_distance_info(self, alive_agents: list[Agent]):
        """Calcula distancias ordenadas para cada salida"""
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
        """Número de agentes con distancia < w_cell"""
        return bisect_left(sorted_dists, w_cell)

    def step(self, mode: str = "adapted", rng=None) -> int:
        """
        Ejecuta un paso de tiempo.
        Retorna: número de agentes evacuados en este paso
        """
        if rng is None:
            rng = random

        alive_agents = self._get_alive_agents()
        if not alive_agents:
            return 0

        num_exits = len(self.exits)
        N_total = len(alive_agents)

        # Preparar información según el modo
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

        # Fase 1: Cada agente selecciona salida y celda destino
        for ag in alive_agents:
            r, c = ag.row, ag.col

            # Elegir salida
            target_exit = self._select_exit(ag, r, c, mode, num_exits, 
                                           sorted_dists, max_dist_per_exit, 
                                           N_total, rng)
            ag.target_exit = target_exit

            # Elegir celda destino
            dest = self._select_destination(ag, r, c, target_exit, mode, h, w,
                                           sorted_dists, max_dist_per_exit,
                                           N_total, rng)
            intentions[ag.id] = dest

        # Fase 2: Resolver conflictos y mover agentes
        evacuated_now = self._resolve_movements(intentions, rng)

        # Fase 3: Actualizar contadores de espera
        self._update_wait_counters(alive_agents)

        return evacuated_now

    def _select_exit(self, ag, r, c, mode, num_exits, sorted_dists, 
                     max_dist_per_exit, N_total, rng):
        """Selecciona la salida objetivo para un agente"""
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
            return rng.choice(best_exits)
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
                n = (min(1.0, ag.wait / self.T_wait_max) 
                     if self.T_wait_max > 0 else 0.0)
                P = (1 - n) * P1 + n * P2
                D = (N_front_here / self.exits[yi].width 
                     if self.exits[yi].width > 0 else 0.0)
                W_dyn = w_here + self.alpha * P * D
                exit_costs.append(W_dyn)

            best_val = min(exit_costs)
            best_exits = [i for i, val in enumerate(exit_costs) 
                         if abs(val - best_val) <= 1e-9]
            return rng.choice(best_exits)

    def _select_destination(self, ag, r, c, target_exit, mode, h, w,
                           sorted_dists, max_dist_per_exit, N_total, rng):
        """Selecciona celda destino dentro del vecindario de Moore"""
        best_val = float("inf")
        best_cells: list[tuple[int, int]] = []
        
        for dr, dc in NEIGHBOR_OFFSETS:
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= h or nc < 0 or nc >= w:
                continue
            cell_type = self.grid_type[nr, nc]
            if cell_type in (WALL, OBSTACLE):
                continue

            # Verificar disponibilidad
            if (nr, nc) != (r, c):
                if self.occupancy[nr, nc] != -1:
                    continue

            # Calcular valor de la celda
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
                n = (min(1.0, ag.wait / self.T_wait_max) 
                     if self.T_wait_max > 0 else 0.0)
                P = (1 - n) * P1 + n * P2
                D = (N_front / self.exits[target_exit].width 
                     if self.exits[target_exit].width > 0 else 0.0)
                val = w_cell + self.alpha * P * D

            if val < best_val - 1e-9:
                best_val = val
                best_cells = [(nr, nc)]
            elif abs(val - best_val) <= 1e-9:
                best_cells.append((nr, nc))

        return rng.choice(best_cells) if best_cells else (r, c)

    def _resolve_movements(self, intentions, rng):
        """Resuelve conflictos y ejecuta movimientos"""
        dest_to_agents: dict[tuple[int, int], list[int]] = {}
        for ag_id, dest in intentions.items():
            dest_to_agents.setdefault(dest, []).append(ag_id)

        moved: set[int] = set()
        evacuated_now = 0

        for dest, agent_ids in dest_to_agents.items():
            chosen_id = (agent_ids[0] if len(agent_ids) == 1 
                        else rng.choice(agent_ids))

            dest_r, dest_c = dest
            chosen_agent = self.agents[chosen_id]
            if chosen_agent.evacuated:
                continue

            old_r, old_c = chosen_agent.row, chosen_agent.col

            if (dest_r, dest_c) == (old_r, old_c):
                moved_here = False
            elif (dest_r, dest_c) in self.exit_cells_set:
                chosen_agent.evacuated = True
                self.occupancy[old_r, old_c] = -1
                evacuated_now += 1
                moved_here = True
            else:
                self.occupancy[old_r, old_c] = -1
                self.occupancy[dest_r, dest_c] = chosen_agent.id
                chosen_agent.row, chosen_agent.col = dest_r, dest_c
                moved_here = True

            if moved_here:
                moved.add(chosen_id)

        return evacuated_now

    def _update_wait_counters(self, alive_agents):
        """Actualiza contadores de espera de los agentes"""
        moved = {ag.id for ag in alive_agents 
                if ag.evacuated or ag.wait == 0}
        
        for ag in alive_agents:
            if ag.evacuated:
                continue
            if ag.id in moved:
                ag.wait = 0
            else:
                ag.wait += 1

    def run(
        self,
        max_steps: int = 1000,
        mode: str = "adapted",
        rng=None,
        verbose: bool = False,
        record_history: bool = False,
    ):
        """Ejecuta la simulación completa"""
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
                print(f"Paso {steps}: evacuados={evacuated_now}, "
                      f"total={evacuated_total}")

            if record_history:
                history.append(self.occupancy.copy())

            if evacuated_total >= total_agents:
                break

        result = {"steps": steps, "evacuated": evacuated_total}
        if record_history:
            result["history"] = history
        return result


# =============================================================================
# SECCIÓN 5: CONSTRUCTORES DE ESCENARIOS
# =============================================================================

def create_simple_room(
    height: int = 14,
    width: int = 18,
    exit_width: int = 4,
    num_agents: int = 150,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """Sala rectangular sin obstáculos, una salida en pared izquierda"""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid_type = np.full((height, width), EMPTY, dtype=int)

    # Paredes externas
    grid_type[0, :] = WALL
    grid_type[-1, :] = WALL
    grid_type[:, 0] = WALL
    grid_type[:, -1] = WALL

    # Salida centrada en pared izquierda
    center = height // 2
    start_row = center - exit_width // 2
    cells = [(r, 0) for r in range(start_row, start_row + exit_width)]
    grid_type[[r for r, _ in cells], 0] = EXIT_CELL
    exits = [Exit(id=0, cells=cells)]

    # Generar agentes
    possible_positions = [
        (r, c) for r in range(1, height - 1) for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes para el espacio disponible")

    random.shuffle(possible_positions)
    agents = [Agent(id=i, row=r, col=c) 
             for i, (r, c) in enumerate(possible_positions[:num_agents])]

    return EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)


def create_classroom_case(
    num_agents: int = 30,
    seed: Optional[int] = None
) -> EvacuationModel:
    """Aula 13x28 con 10 mesas y 2 salidas"""
    height, width = 13, 28
    
    # Obstáculos (10 mesas 2x2)
    obstacle_cells = []
    top_rows = [3, 7]
    left_cols = [7, 11, 15, 19, 23]
    for r in top_rows:
        for c in left_cols:
            for dr in (0, 1):
                for dc in (0, 1):
                    obstacle_cells.append((r + dr, c + dc))

    # Dos salidas en pared izquierda
    exit1 = [(2, 0)]
    exit2 = [(10, 0)]
    exits_cells_list = [exit1, exit2]

    return create_room_generic(height, width, exits_cells_list, 
                              obstacle_cells, num_agents, seed)


def create_restaurant_single_exit(
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None
) -> EvacuationModel:
    """Restaurante 18x28 con 1 puerta simple"""
    return create_restaurant_contiguous_exit(
        exit_width=1, num_agents=num_agents, 
        with_obstacles=with_obstacles, seed=seed
    )


def create_restaurant_contiguous_exit(
    exit_width: int,
    num_agents: int = 109,
    with_obstacles: bool = True,
    seed: Optional[int] = None
) -> EvacuationModel:
    """Restaurante 18x28 con puerta contigua de ancho variable"""
    height, width = 18, 28

    # Obstáculos (18 mesas 2x2)
    obstacle_cells = []
    if with_obstacles:
        top_rows = [2, 4, 7, 9, 12, 14]
        left_cols = [5, 13, 21]
        for r in top_rows:
            for c in left_cols:
                for dr in (0, 1):
                    for dc in (0, 1):
                        obstacle_cells.append((r + dr, c + dc))

    # Puerta centrada
    center = height // 2
    start_row = center - exit_width // 2
    exit_cells = [(r, 0) for r in range(start_row, start_row + exit_width)]

    return create_room_generic(height, width, [exit_cells], 
                              obstacle_cells, num_agents, seed)


def create_room_generic(
    height: int,
    width: int,
    exits_cells_list: list[list[tuple[int, int]]],
    obstacle_cells: Optional[list[tuple[int, int]]] = None,
    num_agents: int = 100,
    seed: Optional[int] = None,
) -> EvacuationModel:
    """Constructor genérico de escenarios"""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    grid_type = np.full((height, width), EMPTY, dtype=int)

    # Paredes externas
    grid_type[0, :] = WALL
    grid_type[-1, :] = WALL
    grid_type[:, 0] = WALL
    grid_type[:, -1] = WALL

    # Obstáculos
    if obstacle_cells:
        for (r, c) in obstacle_cells:
            grid_type[r, c] = OBSTACLE

    # Salidas
    exits: list[Exit] = []
    for i, cells in enumerate(exits_cells_list):
        for (r, c) in cells:
            grid_type[r, c] = EXIT_CELL
        exits.append(Exit(id=i, cells=cells))

    # Agentes
    possible_positions = [
        (r, c) for r in range(1, height - 1) for c in range(1, width - 1)
        if grid_type[r, c] == EMPTY
    ]
    if num_agents > len(possible_positions):
        raise ValueError("Demasiados agentes")

    random.shuffle(possible_positions)
    agents = [Agent(id=i, row=r, col=c) 
             for i, (r, c) in enumerate(possible_positions[:num_agents])]

    return EvacuationModel(grid_type=grid_type, exits=exits, agents=agents)


# =============================================================================
# SECCIÓN 6: VISUALIZACIÓN
# =============================================================================

def create_state_image(model: EvacuationModel) -> np.ndarray:
    """Crea imagen del estado actual"""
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


def plot_state(model: EvacuationModel, step: Optional[int] = None):
    """Muestra el estado actual (imagen estática)"""
    img = create_state_image(model)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(img, origin="upper", cmap='tab10')
    title = "Estado"
    if step is not None:
        title += f" (paso {step})"
    plt.title(title)
    plt.axis("off")
    plt.colorbar(ticks=[0, 1, 2, 3, 4], 
                label='0:Vacío 1:Pared 2:Obstáculo 3:Salida 4:Agente')
    plt.show()


def animate_evacuation(
    model: EvacuationModel,
    mode: str = "adapted",
    max_steps: int = 500,
    interval: int = 100,
    save_path: Optional[str] = None
):
    """
    Crea una animación de la evacuación
    
    Args:
        model: Modelo de evacuación
        mode: "base" o "adapted"
        max_steps: Máximo de pasos a simular
        interval: Milisegundos entre frames
        save_path: Si se proporciona, guarda la animación (ej: "evacuacion.mp4")
    """
    # Ejecutar simulación guardando historial
    result = model.run(max_steps=max_steps, mode=mode, record_history=True)
    history = result["history"]
    
    if not history:
        print("No se generó historial de la simulación")
        return
    
    # Crear figura
    fig, ax = plt.subplots(figsize=(12, 10))
    
    def create_frame_image(step_idx):
        """Crea imagen para un paso dado"""
        h, w = model.grid_type.shape
        img = np.zeros((h, w), dtype=int)
        
        img[model.grid_type == WALL] = 1
        img[model.grid_type == OBSTACLE] = 2
        if model.exit_cells_set:
            rows, cols = zip(*model.exit_cells_set)
            img[list(rows), list(cols)] = 3
        
        # Usar el historial de ocupación
        occupancy = history[step_idx]
        img[occupancy >= 0] = 4
        
        return img
    
    # Frame inicial
    im = ax.imshow(create_frame_image(0), origin="upper", cmap='tab10', 
                   vmin=0, vmax=4)
    ax.axis("off")
    
    evacuated_count = sum(1 for ag in model.agents if not ag.evacuated)
    title = ax.set_title(f'Paso 0 | Evacuados: 0/{len(model.agents)}')
    
    plt.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4],
                label='0:Vacío 1:Pared 2:Obstáculo 3:Salida 4:Agente')
    
    def update(frame):
        """Actualiza animación"""
        if frame >= len(history):
            return [im, title]
        
        img = create_frame_image(frame)
        im.set_data(img)
        
        # Contar evacuados
        remaining = np.sum(history[frame] >= 0)
        evacuated = len(model.agents) - remaining
        title.set_text(f'Paso {frame + 1} | Evacuados: {evacuated}/{len(model.agents)}')
        
        return [im, title]
    
    anim = FuncAnimation(fig, update, frames=len(history), 
                        interval=interval, blit=True, repeat=True)
    
    if save_path:
        print(f"Guardando animación en {save_path}...")
        anim.save(save_path, writer='pillow', fps=10)
        print("Animación guardada")
    
    plt.tight_layout()
    plt.show()
    
    return anim


# =============================================================================
# SECCIÓN 7: MAIN - EJEMPLOS DE USO
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("SIMULACIÓN DE EVACUACIÓN CON AUTÓMATAS CELULARES")
    print("=" * 70)
    
    # Ejemplo 1: Aula
    print("\n[1] AULA 13x28 - 10 mesas, 2 salidas, 30 estudiantes")
    print("-" * 70)
    aula = create_classroom_case(seed=42)
    print("Ejecutando simulación con animación...")
    animate_evacuation(aula, mode="adapted", max_steps=400, interval=50)
    
    # Ejemplo 2: Restaurante simple
    print("\n[2] RESTAURANTE 18x28 - 18 mesas, 1 puerta simple, 109 personas")
    print("-" * 70)
    rest = create_restaurant_single_exit(seed=42, with_obstacles=True)
    print("Ejecutando simulación con animación...")
    animate_evacuation(rest, mode="adapted", max_steps=500, interval=50)
    
    print("\n" + "=" * 70)
    print("Simulaciones completadas")
    print("=" * 70)