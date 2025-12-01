"""
Constructores de escenarios y layouts predefinidos.
"""

import random
from typing import List, Optional, Tuple

import numpy as np

from constants import EMPTY, EXIT_CELL, OBSTACLE, WALL
from entities import Agent, Exit
from model import EvacuationModel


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
