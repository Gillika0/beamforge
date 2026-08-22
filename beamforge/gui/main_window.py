"""Main application window for BeamForge.

Provides the primary PyQt6 application window with docking panels,
toolbar, status bar, and central viewport with live simulation rendering.
"""

from __future__ import annotations

import time

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QAction, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QScrollArea,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from beamforge.core.array_theory import (
    ArrayConfig,
    ArrayType,
    UniformLinearArray,
    UniformPlanarArray,
)
from beamforge.core.beamformer import Beamformer, BeamformerConfig, WindowType
from beamforge.core.link_budget import LinkBudget, LinkBudgetConfig
from beamforge.core.orbit_mechanics import GroundStation, WalkerConfig, WalkerConstellation
from beamforge.core.routing import Algorithm, RoutingEngine, RoutingPath
from beamforge.gui.control_panel import ArrayControlPanel, ConstellationControlPanel
from beamforge.gui.timeline import Timeline
from beamforge.gui.viewport_3d import Viewport3D
from beamforge.visualization.antenna_plotter import (
    plot_2d_polar_cut,
    plot_3d_radiation_pattern,
    plot_beam_steering_sweep,
    plot_window_comparison,
)
from beamforge.visualization.constellation_viz import plot_constellation_3d
from beamforge.visualization.ui_theme import COLORS, DARK_STYLESHEET, MONOSPACE_FONT

_BG = COLORS["background"]
_PNL = COLORS["panel"]
_ACC = COLORS["accent"]
_ACM = COLORS["accent_muted"]
_TXT = COLORS["text"]
_GRD = COLORS["grid"]
_ERR = COLORS["error"]

# View preset name -> (elevation, azimuth)
VIEW_PRESETS: dict[str, tuple[float, float]] = {
    "Isometric": (30.0, 45.0),
    "Top": (90.0, 0.0),
    "Front": (0.0, 0.0),
    "Side": (0.0, 90.0),
}


class MainWindow(QMainWindow):
    """Main BeamForge application window.

    Wires together control panels, viewport, timeline, and simulation modules.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BeamForge - Phased Array & Satellite Simulator")
        self.setMinimumSize(1200, 800)
        self.resize(1600, 900)

        self.setStyleSheet(DARK_STYLESHEET)
        font = QFont(MONOSPACE_FONT.split(",")[0].strip(), 10)
        QApplication.instance().setFont(font)

        self._current_mode = "Beamforming"
        self._constellation = None
        self._sim_time = 0.0
        self._view_mode = "3d"
        self._bf_cache: dict[str, tuple[ArrayConfig, np.ndarray]] = {}
        self._analysis_figs: dict[str, object] = {}
        self._ground_stations = [
            GroundStation(name="Turin", lat_deg=45.07, lon_deg=7.69),
            GroundStation(name="Paris", lat_deg=48.86, lon_deg=2.35),
            GroundStation(name="New York", lat_deg=40.71, lon_deg=-74.01),
            GroundStation(name="London", lat_deg=51.51, lon_deg=-0.13),
            GroundStation(name="Tokyo", lat_deg=35.68, lon_deg=139.65),
            GroundStation(name="Sydney", lat_deg=-33.87, lon_deg=151.21),
            GroundStation(name="Cape Town", lat_deg=-33.92, lon_deg=18.42),
            GroundStation(name="Singapore", lat_deg=1.35, lon_deg=103.82),
            GroundStation(name="S\u00e3o Paulo", lat_deg=-23.55, lon_deg=-46.63),
            GroundStation(name="Moscow", lat_deg=55.76, lon_deg=37.62),
            GroundStation(name="Nairobi", lat_deg=-1.29, lon_deg=36.82),
            GroundStation(name="Los Angeles", lat_deg=34.05, lon_deg=-118.24),
        ]

        self._create_toolbar()
        self._create_menus()
        self._create_status_bar()
        self._setup_central_widget()
        self._setup_dock_panels()
        self._connect_signals()

        # Render initial plot
        self._render_beamforming()

    def _create_toolbar(self) -> None:
        self.toolbar = QToolBar("Main Toolbar")
        self.toolbar.setMovable(False)
        self.toolbar.setIconSize(self.toolbar.iconSize() * 1.2)
        self.addToolBar(self.toolbar)

        self.play_action = QAction("Play", self)
        self.play_action.setStatusTip("Start animation")
        self.toolbar.addAction(self.play_action)

        self.pause_action = QAction("Pause", self)
        self.pause_action.setStatusTip("Pause animation")
        self.toolbar.addAction(self.pause_action)

        self.reset_action = QAction("Reset", self)
        self.reset_action.setStatusTip("Reset simulation")
        self.toolbar.addAction(self.reset_action)

        self.toolbar.addSeparator()

        self.screenshot_action = QAction("Screenshot", self)
        self.screenshot_action.setStatusTip("Export current frame as PNG (300 DPI)")
        self.screenshot_action.triggered.connect(self._on_screenshot)
        self.toolbar.addAction(self.screenshot_action)

        self.export_gif_action = QAction("Export GIF", self)
        self.export_gif_action.setStatusTip("Export animation as MP4/GIF")
        self.toolbar.addAction(self.export_gif_action)

        self.toolbar.addSeparator()

        self.mode_label = QLabel(" Mode: ")
        self.mode_label.setStyleSheet(f"color: {_TXT}; font-weight: bold;")
        self.toolbar.addWidget(self.mode_label)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Beamforming", "Constellation", "Routing"])
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.toolbar.addWidget(self.mode_combo)

    def _create_menus(self) -> None:
        menubar = self.menuBar()
        menubar.setStyleSheet(
            f"QMenuBar {{ background-color: {_PNL}; color: {_TXT}; border-bottom: 1px solid {_GRD}; }}"
            f"QMenuBar::item:selected {{ background-color: {_ACM}; }}"
        )

        file_menu = menubar.addMenu("&File")
        file_menu.addAction("Exit", self.close)

        view_menu = menubar.addMenu("&View")
        toggle_panel = view_menu.addAction("Toggle Control Panel")
        toggle_panel.triggered.connect(self._toggle_control_panel)
        self._toggle_view_action = view_menu.addAction("Toggle 2D/3D View")
        self._toggle_view_action.triggered.connect(self._toggle_view_mode)

        help_menu = menubar.addMenu("&Help")
        help_menu.addAction("About BeamForge")

    def _create_status_bar(self) -> None:
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)

        self.metrics_label = QLabel(
            "  Array Gain: -- dBi  |  Beamwidth: --\u00b0  |  SLL: -- dB  |  Latency: -- ms  |  FPS: --  "
        )
        self.metrics_label.setStyleSheet(
            "font-family: 'JetBrains Mono', monospace;"
            "font-size: 12px;"
            f"color: {_ACC};"
            "padding: 2px;"
        )
        self.statusBar.addWidget(self.metrics_label)

    def _setup_central_widget(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)

        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.viewport = Viewport3D()
        layout.addWidget(self.viewport)

        self.timeline = Timeline()
        layout.addWidget(self.timeline)

    def _wrap_in_scroll(self, widget: QWidget) -> QScrollArea:
        """Wrap a panel in a scroll area so tall panels stay accessible."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(widget)
        return scroll

    def _setup_dock_panels(self) -> None:
        # Array control panel
        self.array_panel = ArrayControlPanel()
        dock_array = QDockWidget("Array Parameters", self)
        dock_array.setWidget(self._wrap_in_scroll(self.array_panel))
        dock_array.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock_array)

        # Constellation control panel
        self.constellation_panel = ConstellationControlPanel(
            ground_station_names=[gs.name for gs in self._ground_stations]
        )
        dock_const = QDockWidget("Constellation & Routing", self)
        dock_const.setWidget(self._wrap_in_scroll(self.constellation_panel))
        dock_const.setMinimumWidth(280)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock_const)

        # Stacked visibility by mode
        self._dock_array = dock_array
        self._dock_const = dock_const
        dock_const.setVisible(False)

    def _connect_signals(self) -> None:
        self.array_panel.parameterChanged.connect(self._on_array_param_changed)
        self.array_panel.viewResetRequested.connect(self._on_view_reset)
        self.array_panel.viewPresetRequested.connect(self._on_view_preset)
        self.array_panel.plotRequested.connect(self._on_plot_requested)
        self.constellation_panel.parameterChanged.connect(self._on_constellation_param_changed)
        self.constellation_panel.viewResetRequested.connect(self._on_view_reset)
        self.constellation_panel.viewPresetRequested.connect(self._on_view_preset)
        self.play_action.triggered.connect(self._on_play)
        self.pause_action.triggered.connect(self._on_pause)
        self.reset_action.triggered.connect(self._on_reset)
        self.export_gif_action.triggered.connect(self._on_export_gif)
        self.timeline.timeChanged.connect(self._on_time_changed)

    # ── Rendering ──────────────────────────────────────────────────

    def _render_beamforming(self) -> None:
        t0 = time.perf_counter()

        steering_theta = self.array_panel.get_steering_theta()
        steering_phi = self.array_panel.get_steering_phi()
        window_name = self.array_panel.get_window_type()
        phase_bits = self.array_panel.get_phase_bits()
        spacing = self.array_panel.get_spacing_lambda()
        array_type_str = self.array_panel.get_array_type()
        frequency = self.array_panel.get_frequency_ghz() * 1e9
        nx = self.array_panel.get_nx()
        ny = self.array_panel.get_ny()

        num_elements = nx * ny if array_type_str == "UPA" else nx

        window_map = {
            "Rectangular": WindowType.RECTANGULAR,
            "Hamming": WindowType.HAMMING,
            "Hanning": WindowType.HANNING,
            "Blackman": WindowType.BLACKMAN,
            "Chebyshev": WindowType.CHEBYSHEV,
            "Taylor": WindowType.TAYLOR,
        }
        window_type = window_map.get(window_name, WindowType.RECTANGULAR)

        # Cache key for beamformer weights
        cache_key = f"{array_type_str}:{num_elements}:{window_name}:{phase_bits}:{spacing}:{steering_theta}:{steering_phi}"
        
        if cache_key in self._bf_cache:
            weights, cfg = self._bf_cache[cache_key]
        else:
            bf_cfg = BeamformerConfig(
                window_type=window_type,
                num_elements=num_elements,
                phase_bits=0,
                steering_angle_rad=0.0,
                spacing_lambda=spacing,
            )
            beamformer = Beamformer(bf_cfg)
            window_coeffs = beamformer._window_func(num_elements)

            k = 2.0 * np.pi
            if array_type_str == "ULA":
                elem_idx = np.arange(nx)
                steer = np.exp(
                    1j * k * spacing * elem_idx * np.sin(np.radians(steering_theta))
                )
            else:
                mx = np.arange(nx)
                my = np.arange(ny)
                mx_g, my_g = np.meshgrid(mx, my, indexing="xy")
                steer = np.exp(
                    1j * k * spacing
                    * (
                        mx_g.ravel() * np.sin(np.radians(steering_theta)) * np.cos(np.radians(steering_phi))
                        + my_g.ravel() * np.sin(np.radians(steering_theta)) * np.sin(np.radians(steering_phi))
                    )
                )

            weights = window_coeffs * steer

            if phase_bits > 0:
                n_levels = 2**phase_bits
                phases = np.angle(weights)
                mags = np.abs(weights)
                q_phases = np.round(phases * n_levels / (2.0 * np.pi)) * (2.0 * np.pi / n_levels)
                weights = mags * np.exp(1j * q_phases)

            cfg = ArrayConfig(
                array_type=ArrayType.UPA if array_type_str == "UPA" else ArrayType.ULA,
                frequency_hz=frequency,
                nx=nx,
                ny=ny,
                spacing_lambda=spacing,
                steering_theta_deg=0.0,
                steering_phi_deg=0.0,
            )
            self._bf_cache[cache_key] = (weights, cfg)

        if cfg.array_type == ArrayType.ULA:
            arr = UniformLinearArray(cfg)
        else:
            arr = UniformPlanarArray(cfg)

        result = arr.compute(weights=weights)

        self.viewport.clear()
        if self._view_mode == "2d":
            self.viewport.set_2d_mode()
            plot_2d_polar_cut(
                result,
                title=f"{cfg.array_type.value} ({nx}x{ny}) @ {frequency/1e9:.1f} GHz | {window_name}",
                ax=self.viewport.canvas.axes,
            )
        else:
            self.viewport.set_3d_mode()
            plot_3d_radiation_pattern(
                result,
                title=f"{cfg.array_type.value} ({nx}x{ny}) @ {frequency/1e9:.1f} GHz | {window_name}",
                ax=self.viewport.canvas.axes,
            )
        self.viewport.canvas.draw()

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0

        self.update_metrics(
            array_gain=result.directivity_dbi,
            beamwidth=result.hpbw_theta_deg,
            sll=result.peak_sll_db,
            fps=fps,
        )

    def _render_constellation(self) -> None:
        t0 = time.perf_counter()

        cfg = WalkerConfig(
            planes=self.constellation_panel.get_planes(),
            sats_per_plane=self.constellation_panel.get_sats_per_plane(),
            inclination_deg=self.constellation_panel.get_inclination(),
            altitude_km=self.constellation_panel.get_altitude(),
        )
        self._constellation = WalkerConstellation(cfg)
        self.timeline.set_total_time(self._orbital_period_s() * 1000.0)

        self.viewport.clear()
        self.viewport.set_3d_mode()

        active_gs = self.constellation_panel.get_active_ground_stations()
        gs_list = [gs for gs in self._ground_stations if gs.name in active_gs]

        plot_constellation_3d(
            self._constellation,
            ground_stations=gs_list if gs_list else None,
            show_isl=self.constellation_panel.show_isl_check.isChecked(),
            show_orbits=self.constellation_panel.show_orbits_check.isChecked(),
            ax=self.viewport.canvas.axes,
        )
        self.viewport.canvas.draw()

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        self.update_metrics(fps=fps)

    def _render_routing(self) -> None:
        t0 = time.perf_counter()

        cfg = WalkerConfig(
            planes=self.constellation_panel.get_planes(),
            sats_per_plane=self.constellation_panel.get_sats_per_plane(),
            inclination_deg=self.constellation_panel.get_inclination(),
            altitude_km=self.constellation_panel.get_altitude(),
        )
        self._constellation = WalkerConstellation(cfg)
        self.timeline.set_total_time(self._orbital_period_s() * 1000.0)

        algo_text = self.constellation_panel.get_algorithm()
        algo = Algorithm.DIJKSTRA if "Dijkstra" in algo_text else Algorithm.ASTAR

        engine = RoutingEngine(
            self._constellation,
            algorithm=algo,
            min_elevation_deg=self.constellation_panel.get_min_elevation(),
            processing_delay_ms=self.constellation_panel.get_processing_delay(),
        )

        source_gs, target_gs = self._source_target_gs()
        path = engine.route(source_gs, target_gs, time_s=0.0)

        active_gs = self.constellation_panel.get_active_ground_stations()
        gs_list = [gs for gs in self._ground_stations if gs.name in active_gs]

        # Compute link budget for each hop
        lb_cfg = LinkBudgetConfig(
            frequency_hz=self.array_panel.get_frequency_ghz() * 1e9,
            tx_power_dbm=40.0,
            tx_gain_dbi=30.0,
            rx_gain_dbi=25.0,
        )
        link_budget = LinkBudget(lb_cfg)

        self.viewport.clear()
        self.viewport.set_3d_mode()

        if not path.path:
            self._draw_constellation_only(gs_list)
            elapsed = time.perf_counter() - t0
            fps = 1.0 / elapsed if elapsed > 0 else 0
            self.update_metrics(
                fps=fps,
                route_status=(
                    f"No line-of-sight route {source_gs.name} -> {target_gs.name} "
                    "at t=0s "
                    "(no satellite in view) — try scrubbing the timeline"
                ),
            )
            return

        plot_constellation_3d(
            self._constellation,
            ground_stations=gs_list if gs_list else None,
            routing_path=path,
            show_isl=self.constellation_panel.show_isl_check.isChecked(),
            show_orbits=self.constellation_panel.show_orbits_check.isChecked(),
            source_gs=source_gs,
            target_gs=target_gs,
            ax=self.viewport.canvas.axes,
        )
        self.viewport.canvas.draw()

        # Compute link metrics for the path
        link_metrics = self._compute_path_link_metrics(path, link_budget)

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        self.update_metrics(
            latency=path.total_latency_ms,
            fps=fps,
            link_metrics=link_metrics,
        )

    def _compute_path_link_metrics(self, path: RoutingPath, link_budget: LinkBudget) -> dict:
        """Compute link budget metrics for a routing path."""
        if not path.path or len(path.path) < 2:
            return {}

        metrics = {
            "num_hops": len(path.path) - 1,
            "total_distance_km": path.total_distance_km,
            "total_latency_ms": path.total_latency_ms,
            "hop_metrics": [],
        }

        for i in range(len(path.path) - 1):
            sat1 = self._constellation.get_satellite_by_id(path.path[i])
            sat2 = self._constellation.get_satellite_by_id(path.path[i + 1])
            if sat1 and sat2:
                lb_result = link_budget.compute_isl(sat1, sat2)
                metrics["hop_metrics"].append({
                    "from": sat1.satellite_id,
                    "to": sat2.satellite_id,
                    "distance_km": lb_result.distance_km,
                    "fspl_db": lb_result.fspl_db,
                    "snr_db": lb_result.snr_db,
                    "margin_db": lb_result.link_margin_db,
                    "viable": lb_result.is_link_viable,
                })

        # Ground station to first/last satellite
        if path.path:
            source_gs, target_gs = self._source_target_gs()
            first_sat = self._constellation.get_satellite_by_id(path.path[0])
            last_sat = self._constellation.get_satellite_by_id(path.path[-1])
            if first_sat:
                gs_result = link_budget.compute_ground_to_satellite(first_sat, source_gs)
                metrics["gs_up"] = {
                    "distance_km": gs_result.distance_km,
                    "snr_db": gs_result.snr_db,
                    "margin_db": gs_result.link_margin_db,
                    "viable": gs_result.is_link_viable,
                }
            if last_sat:
                gs_result = link_budget.compute_ground_to_satellite(last_sat, target_gs)
                metrics["gs_down"] = {
                    "distance_km": gs_result.distance_km,
                    "snr_db": gs_result.snr_db,
                    "margin_db": gs_result.link_margin_db,
                    "viable": gs_result.is_link_viable,
                }

        return metrics

    def update_metrics(
        self,
        array_gain: float | None = None,
        beamwidth: float | None = None,
        sll: float | None = None,
        latency: float | None = None,
        fps: float | None = None,
        link_metrics: dict | None = None,
        route_status: str | None = None,
    ) -> None:
        gain_str = f"{array_gain:.1f} dBi" if array_gain is not None else "-- dBi"
        bw_str = f"{beamwidth:.1f}\u00b0" if beamwidth is not None else "--\u00b0"
        sll_str = f"{sll:.1f} dB" if sll is not None else "-- dB"
        lat_str = f"{latency:.1f} ms" if latency is not None else "-- ms"
        fps_str = f"{fps:.0f}" if fps is not None else "--"

        base = f"  Array Gain: {gain_str}  |  Beamwidth: {bw_str}  |  SLL: {sll_str}  |  Latency: {lat_str}  |  FPS: {fps_str}  "

        if link_metrics:
            if "gs_up" in link_metrics:
                gs = link_metrics["gs_up"]
                base += f"  GS Up: SNR={gs['snr_db']:.1f} M={gs['margin_db']:.1f} "
            if "gs_down" in link_metrics:
                gs = link_metrics["gs_down"]
                base += f"  GS Down: SNR={gs['snr_db']:.1f} M={gs['margin_db']:.1f} "
            if link_metrics.get("hop_metrics"):
                avg_snr = np.mean([h["snr_db"] for h in link_metrics["hop_metrics"]])
                base += f"  Hops: {link_metrics['num_hops']}  Avg SNR: {avg_snr:.1f} "

        if route_status:
            self.metrics_label.setStyleSheet(
                "font-family: 'JetBrains Mono', monospace;"
                "font-size: 12px;"
                f"color: {_ERR};"
                "padding: 2px;"
            )
            base = f"  ! {route_status}  " + base
        else:
            self.metrics_label.setStyleSheet(
                "font-family: 'JetBrains Mono', monospace;"
                "font-size: 12px;"
                f"color: {_ACC};"
                "padding: 2px;"
            )
        self.metrics_label.setText(base)

    # ── Handlers ───────────────────────────────────────────────────

    def _on_mode_changed(self, mode: str) -> None:
        self._current_mode = mode
        self._dock_array.setVisible(mode == "Beamforming")
        self._dock_const.setVisible(mode in ("Constellation", "Routing"))

        if mode == "Beamforming":
            self._render_beamforming()
        elif mode == "Constellation":
            self._render_constellation()
        elif mode == "Routing":
            self._render_routing()

    def _on_array_param_changed(self) -> None:
        if self._current_mode == "Beamforming":
            self._render_beamforming()

    def _on_constellation_param_changed(self) -> None:
        if self._current_mode == "Constellation":
            self._render_constellation()
        elif self._current_mode == "Routing":
            self._render_routing()

    def _on_screenshot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Screenshot", "beamforge_screenshot.png", "PNG (*.png)"
        )
        if path:
            self.viewport.export_frame(path, dpi=300)

    def _on_play(self) -> None:
        if self._current_mode == "Constellation" or self._current_mode == "Routing":
            self.timeline._on_play()

    def _on_pause(self) -> None:
        self.timeline._on_pause()

    def _on_reset(self) -> None:
        self.timeline._on_stop()
        if self._current_mode == "Beamforming":
            self._render_beamforming()
        elif self._current_mode == "Constellation":
            self._render_constellation()
        elif self._current_mode == "Routing":
            self._render_routing()

    def _on_time_changed(self, time_ms: float) -> None:
        self._sim_time = time_ms / 1000.0
        if self._current_mode == "Constellation":
            self._render_constellation_at_time(self._sim_time)
        elif self._current_mode == "Routing":
            self._render_routing_at_time(self._sim_time)

    def _on_view_reset(self) -> None:
        """Reset the viewport view to home position."""
        self.viewport._on_home()

    def _on_view_preset(self, preset: str) -> None:
        """Apply a named 3D view preset (elevation/azimuth angles)."""
        elev, azim = VIEW_PRESETS.get(preset, (30.0, 45.0))
        ax = self.viewport.canvas.axes
        if hasattr(ax, "view_init"):
            ax.view_init(elev=elev, azim=azim)
            self.viewport.canvas.draw_idle()

    def _on_plot_requested(self, key: str) -> None:
        """Open a standalone analysis figure (steering sweep / windowing)."""
        import matplotlib.pyplot as plt

        if key == "steering":
            fig = plot_beam_steering_sweep(num_elements=self.array_panel.get_nx())
        elif key == "windows":
            fig = plot_window_comparison(num_elements=self.array_panel.get_nx())
        else:
            return

        self._analysis_figs[key] = fig  # keep reference so the window stays alive
        try:
            fig.canvas.manager.show()
        except (AttributeError, TypeError):
            plt.show()

    def _source_target_gs(self) -> tuple[GroundStation, GroundStation]:
        """Resolve the routing source and target ground stations from the panel."""
        by_name = {gs.name: gs for gs in self._ground_stations}
        src_name = self.constellation_panel.get_source_gs_name()
        tgt_name = self.constellation_panel.get_destination_gs_name()
        source = by_name.get(src_name, self._ground_stations[0])
        target = by_name.get(tgt_name, self._ground_stations[-1])
        return source, target

    def _orbital_period_s(self) -> float:
        """Current constellation orbital period (seconds)."""
        from beamforge.core.orbit_mechanics import EARTH_RADIUS_KM, KeplerPropagator

        a = EARTH_RADIUS_KM + self.constellation_panel.get_altitude()
        return KeplerPropagator().orbital_period_s(a)

    def _draw_constellation_only(
        self,
        gs_list: list | None = None,
        source_gs: GroundStation | None = None,
        target_gs: GroundStation | None = None,
    ) -> None:
        """Render the constellation without a routing path (used when no route exists)."""
        plot_constellation_3d(
            self._constellation,
            ground_stations=gs_list if gs_list else None,
            source_gs=source_gs,
            target_gs=target_gs,
            show_isl=self.constellation_panel.show_isl_check.isChecked(),
            show_orbits=self.constellation_panel.show_orbits_check.isChecked(),
            ax=self.viewport.canvas.axes,
        )
        self.viewport.canvas.draw()

    def _render_constellation_at_time(self, t: float) -> None:
        t0 = time.perf_counter()
        cfg = WalkerConfig(
            planes=self.constellation_panel.get_planes(),
            sats_per_plane=self.constellation_panel.get_sats_per_plane(),
            inclination_deg=self.constellation_panel.get_inclination(),
            altitude_km=self.constellation_panel.get_altitude(),
        )
        # Rebuild from pristine t=0 state so absolute time maps 1:1
        self._constellation = WalkerConstellation(cfg)
        self._constellation.propagate(t)
        self.timeline.set_total_time(self._orbital_period_s() * 1000.0)

        self.viewport.clear()
        self.viewport.set_3d_mode()

        active_gs = self.constellation_panel.get_active_ground_stations()
        gs_list = [gs for gs in self._ground_stations if gs.name in active_gs]

        plot_constellation_3d(
            self._constellation,
            ground_stations=gs_list if gs_list else None,
            show_isl=self.constellation_panel.show_isl_check.isChecked(),
            show_orbits=self.constellation_panel.show_orbits_check.isChecked(),
            ax=self.viewport.canvas.axes,
        )
        self.viewport.canvas.draw()

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        self.update_metrics(fps=fps)

    def _render_routing_at_time(self, t: float) -> None:
        t0 = time.perf_counter()
        cfg = WalkerConfig(
            planes=self.constellation_panel.get_planes(),
            sats_per_plane=self.constellation_panel.get_sats_per_plane(),
            inclination_deg=self.constellation_panel.get_inclination(),
            altitude_km=self.constellation_panel.get_altitude(),
        )
        # Rebuild from pristine t=0 state (route() propagates internally)
        self._constellation = WalkerConstellation(cfg)
        self.timeline.set_total_time(self._orbital_period_s() * 1000.0)

        algo_text = self.constellation_panel.get_algorithm()
        algo = Algorithm.DIJKSTRA if "Dijkstra" in algo_text else Algorithm.ASTAR

        engine = RoutingEngine(
            self._constellation,
            algorithm=algo,
            min_elevation_deg=self.constellation_panel.get_min_elevation(),
            processing_delay_ms=self.constellation_panel.get_processing_delay(),
        )

        source_gs, target_gs = self._source_target_gs()
        path = engine.route(source_gs, target_gs, time_s=t)

        active_gs = self.constellation_panel.get_active_ground_stations()
        gs_list = [gs for gs in self._ground_stations if gs.name in active_gs]

        self.viewport.clear()
        self.viewport.set_3d_mode()

        if not path.path:
            self._draw_constellation_only(gs_list, source_gs=source_gs, target_gs=target_gs)
            elapsed = time.perf_counter() - t0
            fps = 1.0 / elapsed if elapsed > 0 else 0
            self.update_metrics(
                fps=fps,
                route_status=(
                    f"No line-of-sight route {source_gs.name} -> {target_gs.name} "
                    f"at t={t:.0f}s "
                    "(no satellite in view) — try scrubbing the timeline"
                ),
            )
            return

        plot_constellation_3d(
            self._constellation,
            ground_stations=gs_list if gs_list else None,
            routing_path=path,
            show_isl=self.constellation_panel.show_isl_check.isChecked(),
            show_orbits=self.constellation_panel.show_orbits_check.isChecked(),
            source_gs=source_gs,
            target_gs=target_gs,
            ax=self.viewport.canvas.axes,
        )
        self.viewport.canvas.draw()

        # Cache link budget
        freq_hz = self.array_panel.get_frequency_ghz() * 1e9
        if not hasattr(self, '_link_budget'):
            self._link_budget = LinkBudget(LinkBudgetConfig(
                frequency_hz=freq_hz,
                tx_power_dbm=40.0,
                tx_gain_dbi=30.0,
                rx_gain_dbi=25.0,
            ))
        link_budget = self._link_budget
        link_metrics = self._compute_path_link_metrics(path, link_budget)

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0
        self.update_metrics(
            latency=path.total_latency_ms,
            fps=fps,
            link_metrics=link_metrics,
        )

    def _on_export_gif(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Export GIF", "beamforge_animation.gif", "GIF (*.gif)"
        )
        if not path:
            return

        if self._current_mode == "Beamforming":
            self.viewport.export_frame(path, dpi=150)
            return

        cfg = WalkerConfig(
            planes=self.constellation_panel.get_planes(),
            sats_per_plane=self.constellation_panel.get_sats_per_plane(),
            inclination_deg=self.constellation_panel.get_inclination(),
            altitude_km=self.constellation_panel.get_altitude(),
        )

        active_gs = self.constellation_panel.get_active_ground_stations()
        gs_list = [gs for gs in self._ground_stations if gs.name in active_gs]
        show_isl = self.constellation_panel.show_isl_check.isChecked()
        show_orbits = self.constellation_panel.show_orbits_check.isChecked()

        # Animate a full orbital period so satellites visibly move and loop.
        total_s = self._orbital_period_s()
        n_frames = 60
        source_gs, target_gs = self._source_target_gs()

        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        frames = []
        for i in range(n_frames):
            t = (i / n_frames) * total_s

            # Fresh constellation per frame: propagate absolute time t
            frame_constellation = WalkerConstellation(cfg)
            frame_constellation.propagate(t)

            fig = Figure(figsize=(10, 8), facecolor=_BG)
            ax = fig.add_subplot(111, projection="3d", facecolor=_BG)

            routing_path = None
            if self._current_mode == "Routing":
                algo_text = self.constellation_panel.get_algorithm()
                algo = Algorithm.DIJKSTRA if "Dijkstra" in algo_text else Algorithm.ASTAR
                engine = RoutingEngine(
                    frame_constellation,
                    algorithm=algo,
                    min_elevation_deg=self.constellation_panel.get_min_elevation(),
                    processing_delay_ms=self.constellation_panel.get_processing_delay(),
                )
                routing_path = engine.route(source_gs, target_gs, time_s=t)

            plot_constellation_3d(
                frame_constellation,
                ground_stations=gs_list if gs_list else None,
                routing_path=routing_path,
                show_isl=show_isl,
                show_orbits=show_orbits,
                source_gs=source_gs,
                target_gs=target_gs,
                ax=ax,
            )

            import io
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, facecolor=_BG, bbox_inches="tight")
            buf.seek(0)
            from PIL import Image
            frame = Image.open(buf)
            frame.load()  # force read into memory before buffer is closed
            frames.append(frame)
            buf.close()
            plt.close(fig)

        if frames:
            frames[0].save(
                path,
                save_all=True,
                append_images=frames[1:],
                duration=int(8000 / n_frames),
                loop=0,
            )

    def _toggle_view_mode(self) -> None:
        if self._current_mode != "Beamforming":
            return
        self._view_mode = "2d" if self._view_mode == "3d" else "3d"
        self._render_beamforming()

    def _toggle_control_panel(self) -> None:
        if self._current_mode == "Beamforming":
            self._dock_array.setVisible(not self._dock_array.isVisible())
        else:
            self._dock_const.setVisible(not self._dock_const.isVisible())
