"""
Clases de datos para salidas y agentes.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple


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
