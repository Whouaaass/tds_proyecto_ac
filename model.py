"""
Lógica central del modelo de evacuación y simulación paso a paso.
"""

from bisect import bisect_left
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from constants import NEIGHBOR_OFFSETS, OBSTACLE, WALL
from entities import Agent, Exit
from fields import compute_static_fields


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
