"""
Funciones de visualización y cálculo de campos dinámicos/estáticos.
"""

from bisect import bisect_left

import numpy as np
import matplotlib.pyplot as plt

from constants import OBSTACLE, WALL
from model import EvacuationModel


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
    Muestra el campo estático con el valor mínimo de todas las salidas.
    """
    # Compute element-wise minimum across all static fields
    min_field = np.minimum.reduce(model.static_fields)
    # Second max number
    s_max_number = np.unique(min_field.flatten())[-2]    
    plt.imshow(min_field, origin="upper", vmin=0, vmax=s_max_number)
    plt.title("Campo estático - mínimo de todas las salidas")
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
