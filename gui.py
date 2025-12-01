"""
Interfaz gráfica con botones en español para simular evacuaciones.
"""

from typing import Callable, List, Optional, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

from model import EvacuationModel
from visualization import model_to_image, plot_dynamic_field, plot_static_field

ScenarioBuilder = Callable[[], EvacuationModel]


class EvacuationGUI:
    def __init__(
        self,
        scenarios: List[Tuple[str, ScenarioBuilder]],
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
            "Fredy Anaya\nDaniel Ceron\nJuan Morán",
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
