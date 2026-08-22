"""3D viewport widget for embedding matplotlib in PyQt6.

Provides interactive matplotlib canvas with mouse rotation, zoom,
and real-time rendering for antenna patterns and constellation views.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from beamforge.visualization.ui_theme import COLORS

_BG = COLORS["background"]
_PNL = COLORS["panel"]
_ACC = COLORS["accent"]
_ACM = COLORS["accent_muted"]
_TXT = COLORS["text"]
_GRD = COLORS["grid"]


class MplCanvas(FigureCanvas):
    """Matplotlib canvas for embedding in Qt.

    Parameters:
        width: Figure width (inches).
        height: Figure height (inches).
        dpi: Figure DPI.
    """

    def __init__(self, width: float = 8, height: float = 6, dpi: int = 100) -> None:
        self.fig = Figure(figsize=(width, height), dpi=dpi, facecolor=_BG)
        self.axes = self.fig.add_subplot(111, projection="3d", facecolor=_BG)
        super().__init__(self.fig)
        self.fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

    def clear(self) -> None:
        """Clear the axes."""
        self.axes.clear()
        self.axes.set_facecolor(_BG)


class Viewport3D(QWidget):
    """3D viewport widget with matplotlib canvas.

    Supports both 3D (constellation) and 2D (antenna pattern) views.

    Signals:
        viewChanged: Emitted when user rotates/zooms the view.
    """

    viewChanged = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._home_elev = 25.0
        self._home_azim = 45.0
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the viewport UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Matplotlib canvas
        self.canvas = MplCanvas(width=10, height=8, dpi=100)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self.canvas)

        # Navigation toolbar with home button
        self.toolbar = NavigationToolbar(self.canvas, self)
        self.toolbar.setStyleSheet(f"""
            QToolBar {{
                background-color: {_PNL};
                border-bottom: 1px solid {_GRD};
                spacing: 2px;
                padding: 2px;
            }}
            QToolButton {{
                color: {_TXT};
                background-color: transparent;
                border: none;
                padding: 4px;
            }}
            QToolButton:hover {{
                background-color: {_ACM};
                border-radius: 3px;
            }}
        """)
        
        # Add home button
        self.home_action = self.toolbar.addAction("🏠 Home")
        self.home_action.setToolTip("Reset view to default (Home)")
        self.home_action.triggered.connect(self._on_home)
        
        self.toolbar.hide()  # Hide by default for cleaner look
        layout.addWidget(self.toolbar)

    def _on_home(self) -> None:
        """Reset 3D view to home position."""
        if hasattr(self.canvas.axes, 'view_init'):
            self.canvas.axes.view_init(elev=self._home_elev, azim=self._home_azim)
            self.canvas.draw_idle()

    def set_home_view(self, elev: float, azim: float) -> None:
        """Set the home view angles."""
        self._home_elev = elev
        self._home_azim = azim

    def get_axes(self):
        """Get matplotlib axes for external plotting."""
        return self.canvas.axes

    def get_figure(self) -> Figure:
        """Get matplotlib figure."""
        return self.canvas.fig

    def clear(self) -> None:
        """Clear the viewport."""
        self.canvas.clear()
        self.canvas.draw()

    def draw(self) -> None:
        """Redraw the canvas."""
        self.canvas.draw_idle()

    def set_2d_mode(self) -> None:
        """Switch to 2D polar plotting mode."""
        self.canvas.fig.clear()
        self.canvas.axes = self.canvas.fig.add_subplot(111, polar=True, facecolor=_BG)
        self.canvas.draw()

    def set_3d_mode(self) -> None:
        """Switch to 3D plotting mode."""
        self.canvas.fig.clear()
        self.canvas.axes = self.canvas.fig.add_subplot(111, projection="3d", facecolor=_BG)
        self.canvas.draw()

    def export_frame(self, filepath: str, dpi: int = 300) -> None:
        """Export current frame as image.

        Parameters:
            filepath: Output file path.
            dpi: Output DPI.
        """
        self.canvas.fig.savefig(filepath, dpi=dpi, facecolor=_BG, bbox_inches="tight")

    def resizeEvent(self, event) -> None:
        """Handle resize event."""
        super().resizeEvent(event)
        self.canvas.draw_idle()
