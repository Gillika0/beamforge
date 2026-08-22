"""Control panel widget for BeamForge.

Provides parameter controls for array configuration, constellation settings,
and routing options with real-time updates.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

VIEW_PRESETS = ("Isometric", "Top", "Front", "Side")

GROUND_STATION_NAMES = [
    "Turin", "Paris", "New York", "London", "Tokyo", "Sydney",
    "Cape Town", "Singapore", "São Paulo", "Moscow", "Nairobi", "Los Angeles",
]


def _create_view_preset_buttons(view_layout: QVBoxLayout, signal) -> None:
    """Populate a grid of view preset buttons emitting ``signal`` (str)."""
    preset_grid = QGridLayout()
    preset_grid.setSpacing(6)
    for idx, name in enumerate(VIEW_PRESETS):
        btn = QPushButton(name)
        btn.setToolTip(f"Switch 3D view to {name}")
        btn.clicked.connect(lambda checked=False, n=name: signal.emit(n))
        preset_grid.addWidget(btn, idx // 2, idx % 2)
    view_layout.addLayout(preset_grid)

from beamforge.visualization.ui_theme import COLORS

_BG = COLORS["background"]
_PNL = COLORS["panel"]
_ACC = COLORS["accent"]
_ACM = COLORS["accent_muted"]
_TXT = COLORS["text"]
_GRD = COLORS["grid"]


class ParameterSlider(QWidget):
    """Reusable parameter slider with label and value display.

    Parameters:
        label: Parameter label.
        min_val: Minimum value.
        max_val: Maximum value.
        default: Default value.
        step: Step size.
        suffix: Value suffix (e.g., "°", "dB").
        decimals: Number of decimal places.
        parent: Parent widget.
    """

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        label: str,
        min_val: float,
        max_val: float,
        default: float = 0.0,
        step: float = 1.0,
        suffix: str = "",
        decimals: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.suffix = suffix
        self.decimals = decimals
        self.step = step

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        # Label
        self.label = QLabel(label)
        self.label.setMinimumWidth(120)
        self.label.setStyleSheet(f"color: {_TXT}; font-size: 12px;")
        layout.addWidget(self.label)

        # Slider
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setMinimum(round(min_val / step))
        self.slider.setMaximum(round(max_val / step))
        self.slider.setValue(round(default / step))
        self.slider.setTickPosition(QSlider.TickPosition.NoTicks)
        layout.addWidget(self.slider, stretch=1)

        # Value display
        self.value_label = QLabel(f"{default:.{decimals}f}{suffix}")
        self.value_label.setMinimumWidth(70)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.value_label.setStyleSheet(f"""
            font-family: 'JetBrains Mono', monospace;
            font-size: 12px;
            color: {_ACC};
            background-color: {_PNL};
            border: 1px solid {_GRD};
            border-radius: 3px;
            padding: 2px 6px;
        """)
        layout.addWidget(self.value_label)

        # Connect signals
        self.slider.valueChanged.connect(self._on_slider_changed)

    def _on_slider_changed(self, value: int) -> None:
        """Handle slider value change."""
        real_value = round(value * self.step, self.decimals)
        self.value_label.setText(f"{real_value:.{self.decimals}f}{self.suffix}")
        self.valueChanged.emit(float(real_value))

    def value(self) -> float:
        """Get current value."""
        return round(self.slider.value() * self.step, self.decimals)

    def setValue(self, value: float) -> None:
        """Set value."""
        self.slider.setValue(round(value / self.step))


class ArrayControlPanel(QWidget):
    """Control panel for phased array parameters.

    Signals:
        parameterChanged: Emitted when any parameter changes.
        viewResetRequested: Emitted when view reset is requested.
        viewPresetRequested: Emitted with a preset name (e.g., "Isometric").
        plotRequested: Emitted with an analysis plot key ("steering"/"windows").
    """

    parameterChanged = pyqtSignal()
    viewResetRequested = pyqtSignal()
    viewPresetRequested = pyqtSignal(str)
    plotRequested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the control panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        # Array Parameters Group
        array_group = QGroupBox("Array Parameters")
        array_group.setStyleSheet(f"""
            QGroupBox {{
                border: 1px solid {_GRD};
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 14px;
                font-weight: bold;
                color: {_ACC};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
        """)
        array_layout = QVBoxLayout(array_group)

        # Array type
        type_layout = QHBoxLayout()
        type_label = QLabel("Array Type:")
        type_label.setStyleSheet(f"color: {_TXT};")
        type_layout.addWidget(type_label)

        self.array_type_combo = QComboBox()
        self.array_type_combo.addItems(["ULA", "UPA"])
        self.array_type_combo.currentTextChanged.connect(lambda: self.parameterChanged.emit())
        type_layout.addWidget(self.array_type_combo)
        array_layout.addLayout(type_layout)

        # Frequency
        self.freq_slider = ParameterSlider("Frequency (GHz)", 0.1, 100.0, 5.8, 0.1, " GHz", 1)
        self.freq_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        array_layout.addWidget(self.freq_slider)

        # Number of elements X
        self.nx_spin = self._create_spinbox("Elements Nx:", 1, 128, 8)
        array_layout.addWidget(self.nx_spin)

        # Number of elements Y (for UPA)
        self.ny_spin = self._create_spinbox("Elements Ny:", 1, 128, 8)
        array_layout.addWidget(self.ny_spin)

        # Element spacing
        self.spacing_slider = ParameterSlider("Spacing (d/lambda)", 0.1, 1.0, 0.5, 0.01, "", 2)
        self.spacing_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        array_layout.addWidget(self.spacing_slider)

        layout.addWidget(array_group)

        # Steering Parameters Group
        steering_group = QGroupBox("Steering")
        steering_group.setStyleSheet(array_group.styleSheet())
        steering_layout = QVBoxLayout(steering_group)

        self.theta_slider = ParameterSlider("Steering Theta (deg)", -90.0, 90.0, 0.0, 1.0, " deg", 0)
        self.theta_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        steering_layout.addWidget(self.theta_slider)

        self.phi_slider = ParameterSlider("Steering Phi (deg)", 0.0, 360.0, 0.0, 1.0, " deg", 0)
        self.phi_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        steering_layout.addWidget(self.phi_slider)

        layout.addWidget(steering_group)

        # Windowing Group
        window_group = QGroupBox("Windowing")
        window_group.setStyleSheet(array_group.styleSheet())
        window_layout = QVBoxLayout(window_group)

        window_label = QLabel("Window Function:")
        window_label.setStyleSheet(f"color: {_TXT};")
        window_layout.addWidget(window_label)

        self.window_combo = QComboBox()
        self.window_combo.addItems([
            "Rectangular", "Hamming", "Hanning", "Blackman", "Chebyshev", "Taylor"
        ])
        self.window_combo.currentTextChanged.connect(lambda: self.parameterChanged.emit())
        window_layout.addWidget(self.window_combo)

        # Phase quantization
        quant_label = QLabel("Phase Quantization:")
        quant_label.setStyleSheet(f"color: {_TXT};")
        window_layout.addWidget(quant_label)

        self.quant_combo = QComboBox()
        self.quant_combo.addItems(["Ideal", "3-bit", "4-bit", "5-bit"])
        self.quant_combo.currentTextChanged.connect(lambda: self.parameterChanged.emit())
        window_layout.addWidget(self.quant_combo)

        layout.addWidget(window_group)

        # View Controls Group
        view_group = QGroupBox("View Controls")
        view_group.setStyleSheet(array_group.styleSheet())
        view_layout = QVBoxLayout(view_group)

        self.reset_view_btn = QPushButton("Reset View")
        self.reset_view_btn.setToolTip("Reset 3D view to default orientation")
        self.reset_view_btn.clicked.connect(self.viewResetRequested.emit)
        view_layout.addWidget(self.reset_view_btn)

        _create_view_preset_buttons(view_layout, self.viewPresetRequested)

        layout.addWidget(view_group)

        # Analysis Plots Group
        plot_group = QGroupBox("Analysis Plots")
        plot_group.setStyleSheet(array_group.styleSheet())
        plot_layout = QVBoxLayout(plot_group)

        self.steer_plot_btn = QPushButton("Beam Steering Sweep")
        self.steer_plot_btn.setToolTip("Open a 2x3 polar grid of the beam swept over angles")
        self.steer_plot_btn.clicked.connect(lambda: self.plotRequested.emit("steering"))
        plot_layout.addWidget(self.steer_plot_btn)

        self.window_plot_btn = QPushButton("Windowing Comparison")
        self.window_plot_btn.setToolTip("Open a side-by-side comparison of all window functions")
        self.window_plot_btn.clicked.connect(lambda: self.plotRequested.emit("windows"))
        plot_layout.addWidget(self.window_plot_btn)

        layout.addWidget(plot_group)

        # Add stretch
        layout.addStretch(1)

    def _create_spinbox(self, label: str, min_val: int, max_val: int, default: int) -> QWidget:
        """Create a labeled spinbox widget.

        Parameters:
            label: Spinbox label.
            min_val: Minimum value.
            max_val: Maximum value.
            default: Default value.

        Returns:
            QWidget containing the spinbox.
        """
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        lbl = QLabel(label)
        lbl.setMinimumWidth(120)
        lbl.setStyleSheet(f"color: {_TXT}; font-size: 12px;")
        layout.addWidget(lbl)

        spinbox = QSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(default)
        spinbox.valueChanged.connect(lambda: self.parameterChanged.emit())
        layout.addWidget(spinbox)

        # Store reference for access
        attr_name = "_spinbox_" + "".join(
            c if c.isalnum() else "_" for c in label.split(":")[0].lower()
        )
        setattr(self, attr_name, spinbox)

        return widget

    def get_array_type(self) -> str:
        """Get selected array type."""
        return self.array_type_combo.currentText()

    def get_frequency_ghz(self) -> float:
        """Get frequency in GHz."""
        return self.freq_slider.value()

    def get_nx(self) -> int:
        """Get number of elements in x."""
        spinbox = getattr(self, "_spinbox_elements_nx", None)
        return spinbox.value() if spinbox else 8

    def get_ny(self) -> int:
        """Get number of elements in y."""
        spinbox = getattr(self, "_spinbox_elements_ny", None)
        return spinbox.value() if spinbox else 8

    def get_spacing_lambda(self) -> float:
        """Get element spacing in wavelengths."""
        return self.spacing_slider.value()

    def get_steering_theta(self) -> float:
        """Get steering theta (degrees)."""
        return self.theta_slider.value()

    def get_steering_phi(self) -> float:
        """Get steering phi (degrees)."""
        return self.phi_slider.value()

    def get_window_type(self) -> str:
        """Get selected window type."""
        return self.window_combo.currentText()

    def get_phase_bits(self) -> int:
        """Get phase quantization bits (0 = ideal)."""
        text = self.quant_combo.currentText()
        if text == "Ideal":
            return 0
        return int(text.split("-")[0])


class ConstellationControlPanel(QWidget):
    """Control panel for constellation parameters.

    Signals:
        parameterChanged: Emitted when any parameter changes.
        viewResetRequested: Emitted when view reset is requested.
        viewPresetRequested: Emitted with a preset name (e.g., "Isometric").
    """

    parameterChanged = pyqtSignal()
    viewResetRequested = pyqtSignal()
    viewPresetRequested = pyqtSignal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        ground_station_names: list[str] | None = None,
    ) -> None:
        super().__init__(parent)
        self._station_names = list(
            ground_station_names if ground_station_names else GROUND_STATION_NAMES
        )
        self._setup_ui()

    def _setup_ui(self) -> None:
        """Build the constellation control panel UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(12)

        # Constellation Parameters Group
        const_group = QGroupBox("Constellation Parameters")
        const_group.setStyleSheet(f"""
            QGroupBox {{
                border: 1px solid {_GRD};
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 14px;
                font-weight: bold;
                color: {_ACC};
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }}
        """)
        const_layout = QVBoxLayout(const_group)

        # Orbital planes
        self.planes_spin = self._create_spinbox("Orbital Planes:", 1, 24, 6)
        const_layout.addWidget(self.planes_spin)

        # Satellites per plane
        self.sats_spin = self._create_spinbox("Sats/Plane:", 1, 50, 12)
        const_layout.addWidget(self.sats_spin)

        # Inclination
        self.incl_slider = ParameterSlider("Inclination (deg)", 0.0, 90.0, 53.0, 1.0, " deg", 0)
        self.incl_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        const_layout.addWidget(self.incl_slider)

        # Altitude
        self.alt_slider = ParameterSlider("Altitude (km)", 200.0, 2000.0, 550.0, 10.0, " km", 0)
        self.alt_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        const_layout.addWidget(self.alt_slider)

        # Phasing
        self.phasing_spin = self._create_spinbox("Walker Phasing F:", 0, 10, 1)
        const_layout.addWidget(self.phasing_spin)

        layout.addWidget(const_group)

        # Routing Parameters Group
        routing_group = QGroupBox("Routing")
        routing_group.setStyleSheet(const_group.styleSheet())
        routing_layout = QVBoxLayout(routing_group)

        algo_label = QLabel("Algorithm:")
        algo_label.setStyleSheet(f"color: {_TXT};")
        routing_layout.addWidget(algo_label)

        self.algo_combo = QComboBox()
        self.algo_combo.addItems(["Dijkstra (Hops)", "A* (Latency)"])
        self.algo_combo.currentTextChanged.connect(lambda: self.parameterChanged.emit())
        routing_layout.addWidget(self.algo_combo)

        # Route endpoints
        self.source_combo = self._create_station_combo("Source Station:")
        routing_layout.addWidget(self.source_combo)
        self.source_combo = self._combo_source_station
        self.dest_combo = self._create_station_combo("Destination Station:")
        routing_layout.addWidget(self.dest_combo)
        self.dest_combo = self._combo_destination_station

        # Default route: Turin -> New York when available
        if "Turin" in self._station_names:
            self._combo_source_station.setCurrentText("Turin")
        if "New York" in self._station_names:
            self._combo_destination_station.setCurrentText("New York")

        # Min elevation
        self.elev_slider = ParameterSlider("Min Elevation (deg)", 5.0, 45.0, 10.0, 1.0, " deg", 0)
        self.elev_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        routing_layout.addWidget(self.elev_slider)

        # Processing delay
        self.delay_slider = ParameterSlider("Processing Delay (ms)", 0.0, 50.0, 5.0, 0.5, " ms", 1)
        self.delay_slider.valueChanged.connect(lambda: self.parameterChanged.emit())
        routing_layout.addWidget(self.delay_slider)

        # Show options
        self.show_isl_check = QCheckBox("Show ISL Links")
        self.show_isl_check.setChecked(True)
        self.show_isl_check.stateChanged.connect(lambda: self.parameterChanged.emit())
        routing_layout.addWidget(self.show_isl_check)

        self.show_orbits_check = QCheckBox("Show Orbits")
        self.show_orbits_check.setChecked(True)
        self.show_orbits_check.stateChanged.connect(lambda: self.parameterChanged.emit())
        routing_layout.addWidget(self.show_orbits_check)

        layout.addWidget(routing_group)

        # Ground Stations Group
        gs_group = QGroupBox("Ground Stations")
        gs_group.setStyleSheet(const_group.styleSheet())
        gs_layout = QVBoxLayout(gs_group)

        self.gs_checkboxes: list[QCheckBox] = []
        for station in self._station_names:
            cb = QCheckBox(station)
            cb.setChecked(True)
            cb.stateChanged.connect(lambda: self.parameterChanged.emit())
            gs_layout.addWidget(cb)
            self.gs_checkboxes.append(cb)

        layout.addWidget(gs_group)

        # View Controls Group
        view_group = QGroupBox("View Controls")
        view_group.setStyleSheet(const_group.styleSheet())
        view_layout = QVBoxLayout(view_group)

        self.reset_view_btn = QPushButton("Reset View")
        self.reset_view_btn.setToolTip("Reset 3D view to default orientation")
        self.reset_view_btn.clicked.connect(self.viewResetRequested.emit)
        view_layout.addWidget(self.reset_view_btn)

        _create_view_preset_buttons(view_layout, self.viewPresetRequested)

        layout.addWidget(view_group)

        # Add stretch
        layout.addStretch(1)

    def _create_station_combo(self, label: str) -> QWidget:
        """Create a labeled combo box listing all ground stations."""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        lbl = QLabel(label)
        lbl.setMinimumWidth(120)
        lbl.setStyleSheet(f"color: {_TXT}; font-size: 12px;")
        layout.addWidget(lbl)

        combo = QComboBox()
        combo.addItems(self._station_names)
        combo.currentTextChanged.connect(lambda: self.parameterChanged.emit())
        layout.addWidget(combo, stretch=1)

        # Store reference for access
        attr_name = "_combo_" + "".join(c if c.isalnum() else "_" for c in label.split(":")[0].lower())
        setattr(self, attr_name, combo)

        return widget

    def _create_spinbox(self, label: str, min_val: int, max_val: int, default: int) -> QWidget:
        """Create a labeled spinbox widget."""
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(8)

        lbl = QLabel(label)
        lbl.setMinimumWidth(120)
        lbl.setStyleSheet(f"color: {_TXT}; font-size: 12px;")
        layout.addWidget(lbl)

        spinbox = QSpinBox()
        spinbox.setMinimum(min_val)
        spinbox.setMaximum(max_val)
        spinbox.setValue(default)
        spinbox.valueChanged.connect(lambda: self.parameterChanged.emit())
        layout.addWidget(spinbox)

        # Store reference
        attr_name = "_spinbox_" + "".join(
            c if c.isalnum() else "_" for c in label.split(":")[0].lower()
        )
        setattr(self, attr_name, spinbox)

        return widget

    def get_planes(self) -> int:
        """Get number of orbital planes."""
        spinbox = getattr(self, "_spinbox_orbital_planes", None)
        return spinbox.value() if spinbox else 6

    def get_sats_per_plane(self) -> int:
        """Get satellites per plane."""
        spinbox = getattr(self, "_spinbox_sats_plane", None)
        return spinbox.value() if spinbox else 12

    def get_inclination(self) -> float:
        """Get inclination (degrees)."""
        return self.incl_slider.value()

    def get_altitude(self) -> float:
        """Get altitude (km)."""
        return self.alt_slider.value()

    def get_algorithm(self) -> str:
        """Get selected routing algorithm."""
        return self.algo_combo.currentText()

    def get_min_elevation(self) -> float:
        """Get minimum elevation angle (degrees)."""
        return self.elev_slider.value()

    def get_processing_delay(self) -> float:
        """Get processing delay (ms)."""
        return self.delay_slider.value()

    def get_source_gs_name(self) -> str:
        """Get the selected source ground station name."""
        combo = getattr(self, "_combo_source_station", None)
        return combo.currentText() if combo else (self._station_names[0] if self._station_names else "")

    def get_destination_gs_name(self) -> str:
        """Get the selected destination ground station name."""
        combo = getattr(self, "_combo_destination_station", None)
        return combo.currentText() if combo else (
            self._station_names[1] if len(self._station_names) > 1 else (
                self._station_names[0] if self._station_names else ""
            )
        )

    def get_active_ground_stations(self) -> list[str]:
        """Get list of active ground station names."""
        return [cb.text() for cb in self.gs_checkboxes if cb.isChecked()]
