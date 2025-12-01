"""
Autómata celular de evacuación con GUI y escenarios predefinidos.

Este archivo actúa como punto de entrada y orquesta los módulos:
  - constants.py / entities.py / fields.py / model.py
  - scenarios.py (constructores)
  - visualization.py (utilidades de plotting)
  - gui.py (interfaz con botones)
"""

import matplotlib.pyplot as plt

from gui import EvacuationGUI
from scenarios import (
    create_classroom_case,
    create_restaurant_single_exit,
    create_restaurant_two_double_exits,
)


def main():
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


if __name__ == "__main__":
    main()
