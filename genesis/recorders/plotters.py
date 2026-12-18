import io
import itertools
import logging
import math
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np

from PIL import Image

import genesis as gs
import genesis.utils.geom as gu
from genesis.options.recorders import (
    BasePlotterOptions,
    LinePlotterMixinOptions,
    MPLImagePlot as MPLImagePlotterOptions,
    MPLLinePlot as MPLLinePlotterOptions,
    MPLVectorFieldPlot as MPLVectorFieldPlotterOptions,
    PyQtLinePlot as PyQtLinePlotterOptions,
)
from genesis.utils import data_to_array, has_display

from .base_recorder import Recorder
from .recorder_manager import RecorderManager, register_recording

IS_PYQTGRAPH_AVAILABLE = False
try:
    import pyqtgraph as pg

    IS_PYQTGRAPH_AVAILABLE = True
except ImportError:
    pass

IS_MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib as mpl

    IS_MATPLOTLIB_AVAILABLE = tuple(map(int, mpl.__version__.replace("+", ".").split(".")[:3])) >= (3, 7, 0)
except ImportError:
    pass


LOGGER = logging.getLogger(__name__)


MPL_PLOTTER_RESCALE_MIN_X = 0.5
MPL_PLOTTER_RESCALE_RATIO_X = 0.15
MPL_PLOTTER_RESCALE_RATIO_Y = 0.15
MPL_PLOTTER_WINDOW_REFRESH_PERIOD = 0.1

COLORS = itertools.cycle(("r", "g", "b", "c", "m", "y"))

# The "hud" style of the line plots: colors of the panel, its axes and its text, and of the lines and their means
HUD_PANEL_COLOR = (0.055, 0.07, 0.10, 0.82)
HUD_BORDER_COLOR = (0.27, 0.34, 0.45, 1.0)
HUD_AXES_COLOR = (0.086, 0.11, 0.157, 0.9)
HUD_GRID_COLOR = (0.22, 0.27, 0.35, 1.0)
HUD_TEXT_COLOR = (0.92, 0.95, 0.99, 1.0)
HUD_TICK_COLOR = (0.61, 0.67, 0.75, 1.0)
HUD_LINE_COLORS = ("#48e0ff", "#ff6fae", "#8cf27a", "#c8a2ff", "#ffd84a", "#ff9a5c")
HUD_MEAN_COLORS = ("#ffc460", "#ffd1e6", "#e4ffb0", "#ede0ff", "#fff1b3", "#ffd6bd")
HUD_FONT_SIZE = 8.5
# The layout of the line plots writing their latest values, in points: the height of a row of text, the margin around
# the figure, the room of the tick labels left of and below the axes, and the gap between two subplots
TEXT_LAYOUT_ROW = 11.0
TEXT_LAYOUT_PAD = 4.0
TEXT_LAYOUT_TICKS_LEFT = 30.0
TEXT_LAYOUT_TICKS_BOTTOM = 14.0
TEXT_LAYOUT_GAP = 4.0


def _format_value(value: float) -> str:
    """Format a value with three significant digits at least and no exponent, "--" when it is not finite."""
    if not math.isfinite(value):
        return "--"
    n_decimals = max(0, 2 - math.floor(math.log10(abs(value)))) if value != 0.0 else 0
    return f"{value:,.{n_decimals}f}"


class BasePlotter[T](Recorder[T]):
    def __init__(self, manager: "RecorderManager", options: BasePlotterOptions, data_func: Callable[[], T]):
        if options.show_window is None:
            options.show_window = has_display()

        super().__init__(manager, options, data_func)
        self._frames_buffer: list[np.ndarray] = []

    @gs.assert_unbuilt
    def build(self):
        super().build()

        self.video_writer = None
        if self._options.save_to_filename:
            # The plotter renders its frame on the stepping thread before the writer samples it, so one is there
            self.video_writer = self._manager.add_recorder(
                data_func=partial(self._frames_buffer.pop, 0),
                rec_options=gs.recorders.VideoFile(
                    filename=self._options.save_to_filename,
                    hz=self._options.hz,
                ),
            )

    def process(self, data, cur_time):
        # Update plot
        self._update_plot()

        # Render frame if necessary
        if self._options.save_to_filename:
            self._frames_buffer.append(self.get_image_array())

    def cleanup(self):
        if self.video_writer is not None:
            self.video_writer.stop()
            self._frames_buffer.clear()
            self.video_writer = None

    def _update_plot(self):
        """
        Update plot.
        """
        raise NotImplementedError(f"[{type(self).__name__}] _update_plot() is not implemented.")

    def get_image_array(self, with_alpha: bool = False):
        """
        Capture the plot image as a video frame.

        Parameters
        ----------
        with_alpha : bool
            Whether to return the opacity of every pixel as a fourth channel. Defaults to False.

        Returns
        -------
        image_array : np.ndarray
            The RGB image, or the RGBA image with `with_alpha`, as a numpy array of 8-bit channels.
        """
        raise NotImplementedError(f"[{type(self).__name__}] get_image_array() is not implemented.")


class LinePlotHelper:
    """
    Helper class that manages line plot data.

    Use composition pattern.
    """

    def __init__(self, options: LinePlotterMixinOptions, data: dict[str, Sequence] | Sequence):
        self.x_data: list[float] = []
        self.y_data: defaultdict[str, defaultdict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        self._history_length = options.history_length
        self._y_log_scale = options.y_log_scale

        # Note that these attributes will be set during first data processing or initialization
        self._is_dict_data: bool | None = None
        self._subplot_structure: dict[str, tuple[str, ...]] = {}

        if isinstance(data, dict):
            self._is_dict_data = True

            if options.labels is not None:
                assert isinstance(options.labels, dict), (
                    f"[{type(self).__name__}] Labels must be a dict when data is a dict"
                )
                assert set(options.labels.keys()) == set(data.keys()), (
                    f"[{type(self).__name__}] Label keys must match data keys"
                )

                for key in data.keys():
                    data_values = np.atleast_1d(data[key])
                    label_values = options.labels[key]
                    assert len(label_values) == len(data_values), (
                        f"[{type(self).__name__}] Label count must match data count for key '{key}'"
                    )
                    self._subplot_structure[key] = tuple(label_values)
            else:
                self._subplot_structure = {}
                for key, values in data.items():
                    values = np.atleast_1d(values)
                    self._subplot_structure[key] = tuple(f"{key}_{i}" for i in range(len(values)))
        else:
            self._is_dict_data = False
            data = np.atleast_1d(data)

            if options.labels is not None:
                labels = options.labels if isinstance(options.labels, Sequence) else (options.labels,)
                assert len(labels) == len(data), f"[{type(self).__name__}] Label count must match data count"
                plot_labels = tuple(labels)
            else:
                plot_labels = tuple(f"data_{i}" for i in range(len(data)))

            self._subplot_structure = {"main": plot_labels}

    def clear_data(self):
        self.x_data.clear()
        self.y_data.clear()

    def process(self, data, cur_time):
        """Process new data point and update plot."""

        if self._is_dict_data:
            processed_data = {}
            for key, values in data.items():
                if key not in self._subplot_structure:
                    continue  # skip keys not included in subplot structure
                values = np.atleast_1d(values)
                processed_data[key] = values
        else:
            data = np.atleast_1d(data)
            processed_data = {"main": data}

        # Update time data
        self.x_data.append(cur_time)

        # Update y data for each subplot
        for subplot_key, subplot_data in processed_data.items():
            channel_labels = self._subplot_structure[subplot_key]
            if len(subplot_data) != len(channel_labels):
                gs.logger.warning(
                    f"[{type(self).__name__}] Data length ({len(subplot_data)}) doesn't match "
                    f"expected number of channels ({len(channel_labels)}) for subplot '{subplot_key}', skipping..."
                )
                continue

            for i, channel_label in enumerate(channel_labels):
                if i < len(subplot_data):
                    self.y_data[subplot_key][channel_label].append(float(subplot_data[i]))

        # Maintain rolling history window
        if len(self.x_data) > self._history_length:
            self.x_data.pop(0)
            for subplot_key in self.y_data:
                for channel_label in self.y_data[subplot_key]:
                    try:
                        self.y_data[subplot_key][channel_label].pop(0)
                    except IndexError:
                        break  # empty, nothing to do.

    def is_log_scale(self, subplot_key):
        """Whether the vertical axis of the subplot is logarithmic (see y_log_scale in LinePlotterMixinOptions)."""
        if isinstance(self._y_log_scale, bool):
            return self._y_log_scale
        return subplot_key in self._y_log_scale

    @property
    def history_length(self):
        return self._history_length

    @property
    def is_dict_data(self):
        return self._is_dict_data

    @property
    def subplot_structure(self):
        return self._subplot_structure


class BasePyQtPlotter[T](BasePlotter[T]):
    """
    Base class for PyQt based plotters.
    """

    def __init__(self, manager: "RecorderManager", options: BasePlotterOptions, data_func: Callable[[], T]):
        super().__init__(manager, options, data_func)
        if threading.current_thread() is not threading.main_thread():
            gs.raise_exception("Impossible to run PyQtPlotter in background thread.")

    @gs.assert_unbuilt
    def build(self):
        if not IS_PYQTGRAPH_AVAILABLE:
            gs.raise_exception(
                f"{type(self).__name__} pyqtgraph is not installed. Please install it with `pip install pyqtgraph`."
            )

        super().build()

        self.app: pg.QtWidgets.QApplication | None = None
        self.widget: pg.GraphicsLayoutWidget | None = None
        self.plot_widgets: list[pg.PlotWidget] = []
        if not pg.QtWidgets.QApplication.instance():
            self.app = pg.QtWidgets.QApplication([])
        else:
            self.app = pg.QtWidgets.QApplication.instance()

        self.widget = pg.GraphicsLayoutWidget(show=self._options.show_window, title=self._options.title)
        if self._options.show_window:
            gs.logger.info(f"[{type(self).__name__}] created PyQtGraph window")
        self.widget.resize(*self._options.window_size)

    def cleanup(self):
        super().cleanup()

        if self.widget:
            try:
                self.widget.close()
                (gs.logger or LOGGER).debug(f"[{type(self).__name__}] closed PyQtGraph window")
            except Exception as e:
                (gs.logger or LOGGER).warning(f"[{type(self).__name__}] Error closing window: {e}")
            finally:
                self.plot_widgets.clear()
                self.widget = None

    @property
    def run_in_thread(self) -> bool:
        # Qt widgets are driven from the thread that owns the application, which is the stepping thread here
        return False

    def get_image_array(self, with_alpha: bool = False):
        """
        Capture the plot image as a video frame, see BasePlotter.get_image_array.
        """
        pixmap = self.widget.grab()
        qimage = pixmap.toImage()

        # pyqtgraph provides imageToArray but it always outputs (b,g,r,a) format
        # https://pyqtgraph.readthedocs.io/en/latest/api_reference/functions.html#pyqtgraph.functions.imageToArray
        image = pg.imageToArray(qimage, copy=True, transpose=True)
        return image[..., [2, 1, 0, 3]] if with_alpha else image[..., 2::-1]


@register_recording(PyQtLinePlotterOptions)
class PyQtLinePlotter(BasePyQtPlotter):
    @gs.assert_unbuilt
    def build(self):
        super().build()

        self.line_plot = LinePlotHelper(options=self._options, data=data_to_array(self._data_func()))
        self.curves: dict[str, list[pg.PlotCurveItem]] = {}

        # create plots for each subplot
        for subplot_idx, (subplot_key, channel_labels) in enumerate(self.line_plot.subplot_structure.items()):
            # add new row if not the first plot
            if subplot_idx > 0:
                self.widget.nextRow()

            plot_widget = self.widget.addPlot(title=subplot_key if self.line_plot.is_dict_data else self._options.title)
            plot_widget.setLabel("bottom", self._options.x_label)
            plot_widget.setLabel("left", self._options.y_label)
            plot_widget.setLogMode(y=self.line_plot.is_log_scale(subplot_key))
            plot_widget.showGrid(x=True, y=True, alpha=0.3)
            plot_widget.addLegend()

            # create lines for this subplot
            subplot_curves = []

            for color, channel_label in zip(COLORS, channel_labels):
                curve = plot_widget.plot(pen=pg.mkPen(color=color, width=2), name=channel_label)
                subplot_curves.append(curve)

            self.plot_widgets.append(plot_widget)
            if self._options.show_window:
                plot_widget.show()

            self.curves[subplot_key] = subplot_curves

    def process(self, data, cur_time):
        self.line_plot.process(data, cur_time)
        super().process(data, cur_time)

    def _update_plot(self):
        # update all curves
        for subplot_key, curves in self.curves.items():
            channel_labels = self.line_plot.subplot_structure[subplot_key]
            for curve, channel_label in zip(curves, channel_labels):
                curve.setData(x=self.line_plot.x_data, y=self.line_plot.y_data[subplot_key][channel_label])

        if self.app:
            self.app.processEvents()

    def cleanup(self):
        super().cleanup()
        self.line_plot.clear_data()
        self.curves.clear()


class BaseMPLPlotter[T](BasePlotter[T]):
    """
    Base class for matplotlib based plotters.
    """

    def __init__(self, manager: "RecorderManager", options: BasePlotterOptions, data_func: Callable[[], T]):
        super().__init__(manager, options, data_func)
        if threading.current_thread() is not threading.main_thread():
            gs.raise_exception("Impossible to run MPLPlotter in background thread.")

    @gs.assert_unbuilt
    def build(self):
        if not IS_MATPLOTLIB_AVAILABLE:
            gs.raise_exception(
                f"{type(self).__name__} matplotlib is not installed. Please install it with `pip install matplotlib>=3.7.0`."
            )

        super().build()

        import matplotlib.pyplot as plt

        self.fig: plt.Figure | None = None
        self.axes: list[plt.Axes] = []
        self._background: Any = None
        self.window_refresh_time = -math.inf

        # matplotlib figsize uses inches
        dpi = mpl.rcParams.get("figure.dpi", 100)
        self.figsize = (self._options.window_size[0] / dpi, self._options.window_size[1] / dpi)

    def _make_subplot_grid(self, n_subplots: int, titles: "Sequence[str] | None" = None) -> "list":
        """
        Create ``self.fig`` with ``n_subplots`` axes in a near-square grid and return them as a flat list (one figure,
        many subplots).

        Unused cells in the grid are hidden, the figure title is set from ``options.title``, and each axis gets the
        matching entry of ``titles`` when provided. Subclasses fill the returned axes and then call
        ``_cache_background()``.
        """
        import matplotlib.pyplot as plt

        n_rows = max(1, int(np.floor(np.sqrt(n_subplots))))
        n_cols = int(np.ceil(n_subplots / n_rows))
        self.fig, axes = plt.subplots(n_rows, n_cols, figsize=self.figsize, squeeze=False, constrained_layout=True)
        axes = list(axes.ravel())
        for ax in axes[n_subplots:]:
            ax.set_visible(False)
        self.axes = axes[:n_subplots]
        if titles is not None:
            for ax, title in zip(self.axes, titles):
                ax.set_title(title)
        self.fig.suptitle(self._options.title)
        return self.axes

    def _cache_background(self):
        """Draw the figure and cache its full background region for fast blitting."""
        self.fig.canvas.draw()
        self._background = self.fig.canvas.copy_from_bbox(self.fig.bbox)

    def on_resize(self, event=None):
        """Re-cache the blit background after a resize."""
        if self.fig is not None and self.axes:
            self._cache_background()

    def _show_fig(self):
        if self._options.show_window:
            self.fig.show()
            gs.logger.info(f"[{type(self).__name__}] created matplotlib window")

    def flush_events(self):
        """Repaint the plot window with the latest drawing, at most once per MPL_PLOTTER_WINDOW_REFRESH_PERIOD."""
        # Repainting the window costs about as much as drawing the figure, while the samples arrive at the simulation
        # rate, which may run far ahead of real time. The drawing stays in the canvas, so a skipped repaint is caught
        # up by the next one.
        now = time.perf_counter()
        if now - self.window_refresh_time < MPL_PLOTTER_WINDOW_REFRESH_PERIOD:
            return
        self.fig.canvas.flush_events()
        self.window_refresh_time = now

    def cleanup(self):
        """Clean up matplotlib resources."""
        super().cleanup()

        # Logger may not be available anymore
        logger_exists = hasattr(gs, "logger")

        if self.fig is not None:
            try:
                import matplotlib.pyplot as plt

                plt.close(self.fig)
                if logger_exists:
                    (gs.logger or LOGGER).debug(f"[{type(self).__name__}] Closed matplotlib window")
            except Exception as e:
                if logger_exists:
                    (gs.logger or LOGGER).warning(f"[{type(self).__name__}] Error closing window: {e}")
            finally:
                self.fig = None

    def get_image_array(self, with_alpha: bool = False):
        """
        Capture the plot image as a video frame, see BasePlotter.get_image_array.
        """
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        if isinstance(self.fig.canvas, FigureCanvasAgg):
            # Read internal buffer
            width, height = self.fig.canvas.get_width_height(physical=True)
            # Without 'with_alpha', the alpha channel is read as padding, so that the resampling below skips
            # premultiplying it
            img = Image.frombuffer("RGBA" if with_alpha else "RGBX", (width, height), self.fig.canvas.buffer_rgba())

            # Rescale image if necessary. A high-DPI canvas holds a whole multiple of the window size along each axis,
            # which PIL reduces much faster than it resamples to an arbitrary size.
            window_width, window_height = self._options.window_size
            if (width, height) != (window_width, window_height):
                if width % window_width == 0 and height % window_height == 0:
                    img = img.reduce((width // window_width, height // window_height))
                else:
                    img = img.resize((window_width, window_height), resample=Image.BOX)
        else:
            # Slower but more generic fallback only if necessary
            buffer = io.BytesIO()
            self.fig.canvas.print_figure(buffer, format="png", dpi="figure")
            buffer.seek(0)
            img = Image.open(buffer)

        return np.asarray(img.convert("RGBA" if with_alpha else "RGB"))

    @property
    def run_in_thread(self) -> bool:
        # Drawing is Python code, so it cannot overlap the stepping thread's hold on the interpreter lock: a worker
        # thread only adds the per-sample queue transfer and the switching between threads, which slows stepping down.
        return False


@register_recording(MPLLinePlotterOptions)
class MPLLinePlotter(BaseMPLPlotter):
    @gs.assert_unbuilt
    def build(self):
        super().build()

        self.line_plot = LinePlotHelper(options=self._options, data=data_to_array(self._data_func()))

        import matplotlib.pyplot as plt
        from matplotlib import ticker

        self.axes: list[plt.Axes] = []
        self.lines: dict[str, list[plt.Line2D]] = {}
        self.caches_bbox: list[Any] = []
        self.cache_xmax: float = -1
        self.x_max_plot: float = -1
        is_hud = self._options.style == "hud"
        # The latest values, the means and the shading change outside of the lines, which blitting the lines alone
        # would leave stale, so the figure is redrawn whole
        self._is_blitting = not (is_hud or self._options.show_latest or self._options.mean_window is not None)
        self.mean_lines: dict[str, list[plt.Line2D]] = {}
        self.latest_texts: dict[str, list[Any]] = {}
        self.fills: dict[str, Any] = {}
        channels_label = set(itertools.chain.from_iterable(self.line_plot.subplot_structure.values()))
        for label in self._options.text_only_labels:
            if label not in channels_label:
                gs.raise_exception(f"[{type(self).__name__}] Text-only label '{label}' is not the label of a line.")

        # Create figure and subplots
        n_subplots = len(self.line_plot.subplot_structure)
        if n_subplots == 1:
            self.fig, ax = plt.subplots(figsize=self.figsize)
            self.axes = [ax]
        else:
            self.fig, axes = plt.subplots(n_subplots, 1, figsize=self.figsize, sharex=True, constrained_layout=True)
            self.axes = axes if isinstance(axes, (list, tuple, np.ndarray)) else [axes]
        # Constrained layouts leave out the texts above the axes, so the rows of the title, of the latest values and of
        # the legend are laid out explicitly
        is_text_layout = is_hud or self._options.show_latest
        if is_hud:
            self.fig.patch.set_facecolor(HUD_PANEL_COLOR)
            self.fig.patch.set_edgecolor(HUD_BORDER_COLOR)
            self.fig.patch.set_linewidth(1.0)
        if not is_text_layout:
            self.fig.suptitle(self._options.title)

        # Create lines for each subplot
        for subplot_idx, (subplot_key, channel_labels) in enumerate(self.line_plot.subplot_structure.items()):
            ax = self.axes[subplot_idx]
            ax.set_xlabel(self._options.x_label)
            ax.set_ylabel(self._options.y_label)
            ax.grid(True, alpha=0.3)
            if is_hud:
                ax.set_facecolor(HUD_AXES_COLOR)
                ax.tick_params(colors=HUD_TICK_COLOR, labelsize=HUD_FONT_SIZE - 1, length=2)
                ax.grid(True, color=HUD_GRID_COLOR, alpha=1.0, linewidth=0.6)
                ax.xaxis.label.set_color(HUD_TICK_COLOR)
                ax.yaxis.label.set_color(HUD_TICK_COLOR)
                for spine in ax.spines.values():
                    spine.set_color(HUD_GRID_COLOR)
                ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=2))
            if self.line_plot.is_log_scale(subplot_key):
                # A dashed grid line at every integer multiple within each decade, the ones at 2 and 5 labelled, so a
                # value reads off the axis whatever the span of the data
                ax.set_yscale("log")
                ax.yaxis.set_minor_locator(ticker.LogLocator(subs=np.arange(2, 10)))
                minor_formatter = ticker.LogFormatterSciNotation(
                    labelOnlyBase=False, minor_thresholds=(math.inf, math.inf)
                )
                ax.yaxis.set_minor_formatter(
                    ticker.FuncFormatter(
                        lambda y, pos: (
                            minor_formatter(y, pos) if round(y / 10 ** math.floor(math.log10(y))) in (2, 5) else ""
                        )
                    )
                )
                ax.grid(True, which="minor", alpha=0.3, linestyle="--")

            if self.line_plot.is_dict_data and n_subplots > 1:
                ax.set_title(subplot_key)
                if is_hud:
                    ax.title.set_color(HUD_TEXT_COLOR)

            subplot_lines = []
            subplot_mean_lines = []
            subplot_texts = []
            for i_channel, (color, channel_label) in enumerate(zip(COLORS, channel_labels)):
                mean_color = color
                if is_hud:
                    color = HUD_LINE_COLORS[i_channel % len(HUD_LINE_COLORS)]
                    mean_color = HUD_MEAN_COLORS[i_channel % len(HUD_MEAN_COLORS)]
                is_plotted = channel_label not in self._options.text_only_labels
                # A line written alone takes no entry in the legend
                (line,) = ax.plot(
                    [],
                    [],
                    color=color,
                    label=channel_label if is_plotted else "_nolegend_",
                    linewidth=1.2 if is_hud else 2,
                    visible=is_plotted,
                )
                subplot_lines.append(line)
                if self._options.mean_window is not None:
                    (mean_line,) = ax.plot(
                        [],
                        [],
                        color=mean_color,
                        label=f"{channel_label} ({self._options.mean_window}-avg)" if is_plotted else "_nolegend_",
                        linewidth=2.2,
                        linestyle="-" if is_hud else "--",
                        visible=is_plotted,
                    )
                    subplot_mean_lines.append(mean_line)
                if self._options.show_latest:
                    # Stacked above the axes, the first line on top, left-aligned with the title (see the layout below)
                    text = ax.annotate(
                        "",
                        xy=(0.0, 1.0),
                        xycoords=("figure fraction", "axes fraction"),
                        xytext=(0.0, TEXT_LAYOUT_GAP + TEXT_LAYOUT_ROW * (len(channel_labels) - 1 - i_channel)),
                        textcoords="offset points",
                        va="bottom",
                        ha="left",
                        color=color,
                        fontsize=HUD_FONT_SIZE,
                        fontweight="bold",
                    )
                    subplot_texts.append(text)

            self.lines[subplot_key] = subplot_lines
            self.mean_lines[subplot_key] = subplot_mean_lines
            self.latest_texts[subplot_key] = subplot_texts

        # Legend must be outside, otherwise it will not play well with blitting
        n_entries = sum(not line.get_label().startswith("_") for ax in self.axes for line in ax.get_lines())
        if is_text_layout:
            # Rows of text above each subplot: its title and the latest values of its lines
            n_rows_above = max(
                len(texts) + (self.line_plot.is_dict_data and n_subplots > 1) for texts in self.latest_texts.values()
            )
            width, height = (size * 72.0 / self.fig.dpi for size in self._options.window_size)
            top = TEXT_LAYOUT_PAD + TEXT_LAYOUT_ROW * (bool(self._options.title) + n_rows_above) + TEXT_LAYOUT_GAP
            bottom = (
                TEXT_LAYOUT_PAD
                + TEXT_LAYOUT_ROW * ((n_entries > 0) + bool(self._options.x_label))
                + TEXT_LAYOUT_TICKS_BOTTOM
            )
            gap = TEXT_LAYOUT_ROW * n_rows_above + 2.0 * TEXT_LAYOUT_GAP
            axes_height = (height - top - bottom - (n_subplots - 1) * gap) / n_subplots
            left = TEXT_LAYOUT_PAD + TEXT_LAYOUT_TICKS_LEFT + TEXT_LAYOUT_ROW * bool(self._options.y_label)
            self.fig.set_layout_engine("none")
            self.fig.subplots_adjust(
                left=left / width,
                right=1.0 - 2.0 * TEXT_LAYOUT_PAD / width,
                top=1.0 - top / height,
                bottom=bottom / height,
                hspace=gap / axes_height,
            )
            for texts in self.latest_texts.values():
                for text in texts:
                    text.xy = (TEXT_LAYOUT_PAD / width, 1.0)
            # The title of a subplot sits above the rows of its latest values
            for ax in self.axes:
                ax.set_title(ax.get_title(), pad=TEXT_LAYOUT_ROW * (n_rows_above - 1) + TEXT_LAYOUT_GAP)
            title = self.fig.suptitle(
                self._options.title,
                x=TEXT_LAYOUT_PAD / width,
                y=1.0 - TEXT_LAYOUT_PAD / height,
                ha="left",
                va="top",
                fontsize=HUD_FONT_SIZE + 1,
            )
            if is_hud:
                title.set_color(HUD_TEXT_COLOR)
                for ax in self.axes:
                    ax.title.set_color(HUD_TEXT_COLOR)
            self.fig.legend(
                ncol=max(n_entries, 1),
                loc="lower center",
                bbox_to_anchor=(0.5, TEXT_LAYOUT_PAD / height),
                frameon=False,
                fontsize=HUD_FONT_SIZE - 1,
                labelcolor=HUD_TICK_COLOR if is_hud else None,
                handlelength=1.2,
                columnspacing=1.0,
                borderpad=0.0,
            )
        else:
            self.fig.legend(ncol=max(n_entries, 1), loc="outside lower center")
        self.fig.canvas.draw()

        for ax in self.axes:
            self.caches_bbox.append(self.fig.canvas.copy_from_bbox(ax.bbox))

        self._show_fig()

    def process(self, data, cur_time):
        self.line_plot.process(data, cur_time)
        super().process(data, cur_time)

    def _update_plot(self):
        # Update limits for each subplot if necessary
        limits_changed = False
        if len(self.line_plot.x_data) > 1:
            # First, check if the limits on y-axis must be extended to display all the available data
            subplots_ylim_data = []
            must_update_limit_y = False
            for ax, subplot_key in zip(self.axes, self.lines.keys()):
                subplot_y_data = self.line_plot.y_data[subplot_key]
                subplot_ylim_data = None
                # A value not available yet reads nan and leaves the limits alone, as does a value a logarithmic axis
                # cannot show. A line written alone leaves them alone too.
                is_log_scale = self.line_plot.is_log_scale(subplot_key)
                all_y_values = [
                    y
                    for label, values in subplot_y_data.items()
                    if label not in self._options.text_only_labels
                    for y in values
                    if math.isfinite(y) and (y > 0.0 or not is_log_scale)
                ]
                if all_y_values:
                    subplot_ylim_data = y_min_data, y_max_data = min(all_y_values), max(all_y_values)
                    y_min_plot, y_max_plot = ax.get_ylim()
                    if y_min_data < y_min_plot or y_max_plot < y_max_data:
                        must_update_limit_y = True
                subplots_ylim_data.append(subplot_ylim_data)

            # Next, adjust the limits on x-axis if they must be extended or adjusting y-axis is already planned. The
            # upper limit is kept as set here, since the axis reports it padded and a comparison against the padded
            # value would call for a rescale on every sample.
            x_limits_changed = False
            x_min_data, x_max_data = self.line_plot.x_data[0], self.line_plot.x_data[-1]
            if must_update_limit_y or self.x_max_plot < x_max_data:
                x_min_plot = max(0.0, x_min_data)
                self.x_max_plot = x_max_data + max(
                    MPL_PLOTTER_RESCALE_RATIO_X * (x_max_data - x_min_data), MPL_PLOTTER_RESCALE_MIN_X
                )
                ax.set_xlim((x_min_plot - gs.EPS, self.x_max_plot + gs.EPS))
                x_limits_changed = True

            # Finally, adjust the limits on y-axis if either x- or y-axis must be extended
            if x_limits_changed or must_update_limit_y:
                for ax, subplot_key, subplot_ylim_data in zip(self.axes, self.lines.keys(), subplots_ylim_data):
                    if subplot_ylim_data is not None:
                        y_min_data, y_max_data = subplot_ylim_data
                        if self.line_plot.is_log_scale(subplot_key):
                            # Padded in log space, which keeps the lower limit positive
                            y_pad = (y_max_data / y_min_data) ** MPL_PLOTTER_RESCALE_RATIO_Y
                            ax.set_ylim((y_min_data / y_pad / (1.0 + gs.EPS), y_max_data * y_pad * (1.0 + gs.EPS)))
                        else:
                            y_min_plot = y_min_data - MPL_PLOTTER_RESCALE_RATIO_Y * (y_max_data - y_min_data)
                            y_max_plot = y_max_data + MPL_PLOTTER_RESCALE_RATIO_Y * (y_max_data - y_min_data)
                            ax.set_ylim((y_min_plot - gs.EPS, y_max_plot + gs.EPS))
                limits_changed = True

        # Must redraw the entire figure if the limits have changed
        if limits_changed:
            self.fig.canvas.draw()

        # Update background if the entire figure has been updated, or the buffer size has been exceeded
        if limits_changed or (len(self.line_plot.x_data) > 1 and self.cache_xmax < self.line_plot.x_data[0] + gs.EPS):
            self.caches_bbox = [self.fig.canvas.copy_from_bbox(ax.bbox) for ax in self.axes]
            self.cache_xmax = self.line_plot.x_data[-2]

        if not self._is_blitting:
            self._update_whole_figure()
            self.flush_events()
            return

        # Update lines for each subplot
        for ax, cache_bbox, (subplot_key, subplot_lines) in zip(self.axes, self.caches_bbox, self.lines.items()):
            # Restore background and update line data for this subplot
            self.fig.canvas.restore_region(cache_bbox)

            # Update lines
            channel_labels = self.line_plot.subplot_structure[subplot_key]
            for line, channel_label in zip(subplot_lines, channel_labels):
                y_data = self.line_plot.y_data[subplot_key][channel_label]
                line.set_data(self.line_plot.x_data, y_data)
                ax.draw_artist(line)

            # Blit the updated subplot
            self.fig.canvas.blit(ax.bbox)

        self.flush_events()

    def _update_whole_figure(self):
        x_data = np.array(self.line_plot.x_data)
        mean_window = self._options.mean_window
        for ax, (subplot_key, subplot_lines) in zip(self.axes, self.lines.items()):
            channel_labels = self.line_plot.subplot_structure[subplot_key]
            for i_channel, (line, channel_label) in enumerate(zip(subplot_lines, channel_labels)):
                y_data = np.array(self.line_plot.y_data[subplot_key][channel_label])
                line.set_data(x_data, y_data)
                text = f"{channel_label}: {_format_value(y_data[-1] if len(y_data) else math.nan)}"
                if mean_window is not None:
                    # The mean of the finite samples among the latest ones, those not available yet being left out
                    is_finite = np.isfinite(y_data)
                    sums = np.concatenate(((0.0,), np.cumsum(np.where(is_finite, y_data, 0.0))))
                    counts = np.concatenate(((0,), np.cumsum(is_finite)))
                    starts = np.maximum(np.arange(1, len(y_data) + 1) - mean_window, 0)
                    n_samples = counts[1:] - counts[starts]
                    means = np.full(len(y_data), math.nan)
                    np.divide(sums[1:] - sums[starts], n_samples, out=means, where=n_samples > 0)
                    self.mean_lines[subplot_key][i_channel].set_data(x_data, means)
                    text += f"  (avg {_format_value(means[-1] if len(means) else math.nan)})"
                if self._options.show_latest:
                    self.latest_texts[subplot_key][i_channel].set_text(text)
            if self._options.style == "hud":
                fill = self.fills.pop(subplot_key, None)
                if fill is not None:
                    fill.remove()
                first_line = next((line for line in subplot_lines if line.get_visible()), None)
                if first_line is not None and len(x_data) > 1:
                    y_data = first_line.get_ydata()
                    self.fills[subplot_key] = ax.fill_between(
                        x_data,
                        y_data,
                        ax.get_ylim()[0],
                        where=np.isfinite(y_data),
                        color=first_line.get_color(),
                        alpha=0.16,
                        linewidth=0.0,
                    )
        self.fig.canvas.draw()

    def cleanup(self):
        super().cleanup()
        self.line_plot.clear_data()
        self.lines.clear()
        self.mean_lines.clear()
        self.latest_texts.clear()
        self.fills.clear()
        self.caches_bbox.clear()
        self.cache_xmax = -1
        self.x_max_plot = -1


@register_recording(MPLImagePlotterOptions)
class MPLImagePlotter(BaseMPLPlotter):
    """
    Live image viewer using matplotlib.

    The image data should be an array-like object with shape (H, W), (H, W, 1), (H, W, 3), or (H, W, 4).
    """

    @gs.assert_unbuilt
    def build(self):
        super().build()

        import matplotlib.pyplot as plt

        self.image_plot = None
        self.background = None

        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        self.fig.tight_layout(pad=0)
        self.ax.set_axis_off()
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.image_plot = self.ax.imshow(np.zeros((1, 1)), cmap="plasma", origin="upper", aspect="auto")
        self._show_fig()

    def process(self, data, cur_time):
        """Process new image data and update display."""
        img_data = np.asarray(data)

        vmin, vmax = np.min(img_data), np.max(img_data)

        current_vmin, current_vmax = self.image_plot.get_clim()
        if vmin != current_vmin or vmax != current_vmax:
            self.image_plot.set_clim(vmin, vmax)
            self.fig.canvas.draw()
            self.background = self.fig.canvas.copy_from_bbox(self.ax.bbox)

        self.fig.canvas.restore_region(self.background)
        self.image_plot.set_data(img_data)
        self.ax.draw_artist(self.image_plot)
        self.fig.canvas.blit(self.ax.bbox)

        self.flush_events()

    def cleanup(self):
        super().cleanup()

        self.ax = None
        self.image_plot = None
        self.background = None


def _project_to_plane(normal: np.ndarray, *arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Project 3D arrays onto the plane perpendicular to normal."""
    uv = np.stack(gu.orthogonals(normal / np.linalg.norm(normal)), axis=1)
    return tuple(data @ uv for data in arrays)


@register_recording(MPLVectorFieldPlotterOptions)
class MPLVectorFieldPlotter(BaseMPLPlotter):
    """
    Live 3D vector field viewer: projects positions and vectors onto a 2D plane and plots arrows colored by magnitude.

    The data_func returns an array of shape (N, 3) with the 3D vector at each position. When ``subplot_titles`` is
    set (K titles), the figure holds K subplots sharing the same positions, and the data_func instead returns shape
    (K, N, 3) -- one vector field per subplot (e.g. one per environment).

    When ``twist_scale_factor`` is set, a curved rotation arrow is overlaid at each position for the twist about the
    view normal (the ``twist_vectors . normal`` component), and the data_func instead returns a pair
    ``(vectors, twist_vectors)`` with each entry shaped as above. Positive twist (right-hand rule about ``normal``)
    sweeps counter-clockwise; the arc is colored by signed twist on a diverging colorbar centered at zero.
    """

    @gs.assert_unbuilt
    def build(self):
        super().build()

        from matplotlib.collections import LineCollection

        opts = self._options
        positions = np.array(opts.positions, dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3:
            gs.raise_exception(f"[{type(self).__name__}] positions must have shape (N, 3), got {positions.shape}.")
        normal = np.array(opts.normal, dtype=float)
        n_norm = np.linalg.norm(normal)
        if normal.size != 3 or n_norm < gs.EPS:
            gs.raise_exception(f"[{type(self).__name__}] normal must be a non-zero 3D vector.")
        normal = normal / n_norm

        (xy,) = _project_to_plane(normal, positions)
        (x_min, y_min), (x_max, y_max) = xy.min(axis=0), xy.max(axis=0)
        margin = 0.1 * max(np.max(np.ptp(xy, axis=0)), gs.EPS)

        titles = opts.subplot_titles
        axes = self._make_subplot_grid(len(titles) if titles else 1, titles)

        self._positions = positions
        self._normal = normal
        self._scale_factor = opts.scale_factor
        self._max_magnitude = opts.max_magnitude
        self._twist_scale_factor = opts.twist_scale_factor
        self._twist_max_magnitude = opts.twist_max_magnitude
        self._scatters = []
        self._quivers = []
        self._twist_arcs = []
        self._twist_heads = []
        n = len(xy)

        # Sign that maps positive twist (right-hand rule about normal) to a counter-clockwise sweep in the projected
        # basis, independent of the handedness of the orthogonals() basis.
        u, v = gu.orthogonals(normal)
        self._twist_sign = 1.0 if np.dot(np.cross(u, v), normal) > 0.0 else -1.0

        for ax in axes:
            ax.set_xlim(x_min - margin, x_max + margin)
            ax.set_ylim(y_min - margin, y_max + margin)
            ax.set_aspect("equal")
            ax.set_axis_off()
            self._scatters.append(
                ax.scatter(
                    xy[:, 0], xy[:, 1], s=8, c=np.zeros(n), cmap="plasma", vmin=0, vmax=self._max_magnitude, zorder=0
                )
            )
            self._quivers.append(
                ax.quiver(
                    xy[:, 0],
                    xy[:, 1],
                    np.zeros(n),
                    np.zeros(n),
                    np.zeros(n),
                    cmap="plasma",
                    clim=(0, self._max_magnitude),
                    zorder=1,
                    scale_units="xy",
                    scale=1,
                    pivot="mid" if self._twist_scale_factor is not None else "tail",
                )
            )
            if self._twist_scale_factor is not None:
                arcs = LineCollection([], cmap="coolwarm", zorder=2)
                arcs.set_clim(-self._twist_max_magnitude, self._twist_max_magnitude)
                arcs.set_array(np.zeros(n))
                ax.add_collection(arcs)
                self._twist_arcs.append(arcs)
                self._twist_heads.append(
                    ax.quiver(
                        xy[:, 0],
                        xy[:, 1],
                        np.zeros(n),
                        np.zeros(n),
                        np.zeros(n),
                        cmap="coolwarm",
                        clim=(-self._twist_max_magnitude, self._twist_max_magnitude),
                        zorder=3,
                        scale_units="xy",
                        scale=1,
                    )
                )
            for artist in (self._scatters[-1], self._quivers[-1], *self._twist_arcs[-1:], *self._twist_heads[-1:]):
                artist.set_clip_box(ax.bbox)
                artist.set_clip_on(True)
            # The zero-length twist-head quiver renders as a dot per taxel; animate it (and the arcs) so it is not
            # baked into the cached background and left ghosting behind the live scatter.
            for artist in (*self._twist_arcs[-1:], *self._twist_heads[-1:]):
                artist.set_animated(True)
        self.fig.colorbar(self._quivers[-1], ax=axes, label="Magnitude")
        if self._twist_scale_factor is not None:
            self.fig.colorbar(self._twist_arcs[-1], ax=axes, label="Twist")
        self._cache_background()
        self._show_fig()

        self.fig.canvas.mpl_connect("resize_event", self.on_resize)

    def process(self, data, cur_time):
        """Process new vector data and update each subplot's quiver (and the twist overlay when enabled)."""
        is_twist = self._twist_scale_factor is not None
        vectors_data, twist_data = data if is_twist else (data, None)
        # Promote a bare (N, 3) field to a single-subplot (K, N, 3) stack.
        vectors_all = np.asarray(vectors_data)
        if vectors_all.ndim == 2:
            vectors_all = vectors_all[None]
        twist_all = None
        if is_twist:
            twist_all = np.asarray(twist_data)
            if twist_all.ndim == 2:
                twist_all = twist_all[None]

        n = len(self._positions)
        if vectors_all.ndim != 3 or vectors_all.shape[1:] != (n, 3):
            return
        if vectors_all.shape[0] != len(self.axes) or self._background is None:
            return
        if is_twist and twist_all.shape != vectors_all.shape:
            return

        # Blit the whole figure, not per-axes: a stroke clipped at an axes box can bleed a pixel past it, and a
        # per-axes blit never restores that sliver, so it would accumulate as residue.
        self.fig.canvas.restore_region(self._background)
        for i_ax, (ax, scatter, quiver, vectors) in enumerate(
            zip(self.axes, self._scatters, self._quivers, vectors_all)
        ):
            magnitudes = np.linalg.norm(vectors, axis=-1)
            xy, uv = _project_to_plane(self._normal, self._positions, vectors)
            scatter.set_offsets(xy)
            scatter.set_array(magnitudes)
            quiver.set_offsets(xy)
            quiver.set_UVC(*(uv * self._scale_factor).T)
            quiver.set_array(magnitudes)
            ax.draw_artist(scatter)
            ax.draw_artist(quiver)
            if is_twist:
                arcs, heads = self._twist_arcs[i_ax], self._twist_heads[i_ax]
                twist = twist_all[i_ax] @ self._normal
                radius = self._twist_scale_factor * np.abs(twist)
                direction = self._twist_sign * np.sign(twist)
                # 270-degree arc per taxel; the open quarter marks the rotation and leaves room for the head.
                ang = direction[:, None] * np.linspace(0.0, 1.5 * np.pi, 16)[None, :]
                xs = xy[:, 0][:, None] + radius[:, None] * np.cos(ang)
                ys = xy[:, 1][:, None] + radius[:, None] * np.sin(ang)
                segments = np.stack((xs, ys), axis=-1)
                arcs.set_segments(list(segments))
                arcs.set_array(twist)
                heads.set_offsets(segments[:, -2])
                heads.set_UVC(segments[:, -1, 0] - segments[:, -2, 0], segments[:, -1, 1] - segments[:, -2, 1], twist)
                ax.draw_artist(arcs)
                ax.draw_artist(heads)
        self.fig.canvas.blit(self.fig.bbox)
        self.flush_events()

    def cleanup(self):
        super().cleanup()
        self._scatters = None
        self._quivers = None
        self._twist_arcs = None
        self._twist_heads = None
        self._positions = None
        self._normal = None
        self._scale_factor = None
        self._max_magnitude = None
        self._twist_scale_factor = None
        self._twist_max_magnitude = None
        self._twist_sign = None
