"""
Constantes compartidas para el autómata celular de evacuación.
"""

from typing import List, Tuple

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
