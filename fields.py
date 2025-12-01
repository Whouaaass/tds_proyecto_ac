"""
Cálculo de campos estáticos para el modelo de evacuación.
"""

from typing import List, Tuple
import heapq

import numpy as np

from constants import OBSTACLE, WALL
from entities import Exit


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
