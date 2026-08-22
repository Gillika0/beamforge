"""Timeline widget for animation control.

Provides play/pause/stop controls, speed slider, and time scrubber
for simulation animation playback.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from beamforge.visualization.ui_theme import COLORS

_BG = COLORS["background"]
_PNL = COLORS["panel"]
_ACC = COLORS["accent"]
_TXT = COLORS["text"]
_GRD = COLORS["grid"]


class Timeline(QWidget):
    """Animation timeline with playback controls.

    Signals:
        play: Emitted when play is pressed.
        pause: Emitted when pause is pressed.
        stop: Emitted when stop is pressed.
        timeChanged: Emitted when time changes (ms).
        speedChanged: Emitted when speed changes (multiplier).
    """

    play = pyqtSignal()
    pause = pyqtSignal()
    stop = pyqtSignal()
    timeChanged = pyqtSignal(float)
    speedChanged = pyqtSignal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._is_playing = False
        self._current_time_ms = 0.0
        self._total_time_ms = 60000.0  # 60 seconds default
        self._speed = 1.0

        self._setup_ui()
        self._setup_timer()
        # Keep _speed in sync with the spinbox default (connection happens in _setup_ui)
        self._speed = float(self.speed_spin.value())

    def _setup_ui(self) -> None:
        """Build the timeline UI."""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(4)

        # Top row: playback controls
        controls_layout = QHBoxLayout()
        controls_layout.setSpacing(8)

        # Play button
        self.play_btn = QPushButton("▶")
        self.play_btn.setObjectName("playButton")
        self.play_btn.setFixedSize(36, 36)
        self.play_btn.setToolTip("Play animation")
        self.play_btn.clicked.connect(self._on_play)
        controls_layout.addWidget(self.play_btn)

        # Pause button
        self.pause_btn = QPushButton("⏸")
        self.pause_btn.setFixedSize(36, 36)
        self.pause_btn.setToolTip("Pause animation")
        self.pause_btn.clicked.connect(self._on_pause)
        controls_layout.addWidget(self.pause_btn)

        # Stop button
        self.stop_btn = QPushButton("⏹")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setFixedSize(36, 36)
        self.stop_btn.setToolTip("Stop animation")
        self.stop_btn.clicked.connect(self._on_stop)
        controls_layout.addWidget(self.stop_btn)

        # Time display
        self.time_label = QLabel("00:00.000")
        self.time_label.setMinimumWidth(100)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.time_label.setStyleSheet(f"""
            font-family: 'JetBrains Mono', monospace;
            font-size: 14px;
            color: {_ACC};
            background-color: {_PNL};
            border: 1px solid {_GRD};
            border-radius: 4px;
            padding: 4px 8px;
        """)
        controls_layout.addWidget(self.time_label)

        controls_layout.addStretch(1)

        # Speed control
        speed_label = QLabel("Speed:")
        speed_label.setStyleSheet(f"color: {_TXT}; font-size: 12px;")
        controls_layout.addWidget(speed_label)

        self.speed_spin = QSpinBox()
        self.speed_spin.setMinimum(1)
        self.speed_spin.setMaximum(500)
        self.speed_spin.setValue(100)
        self.speed_spin.setSuffix("x")
        self.speed_spin.setSingleStep(10)
        self.speed_spin.valueChanged.connect(self._on_speed_changed)
        self.speed_spin.setFixedWidth(70)
        controls_layout.addWidget(self.speed_spin)

        layout.addLayout(controls_layout)

        # Bottom row: time scrubber
        scrubber_layout = QHBoxLayout()
        scrubber_layout.setSpacing(8)

        self.time_slider = QSlider(Qt.Orientation.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(10000)
        self.time_slider.setValue(0)
        self.time_slider.sliderMoved.connect(self._on_slider_moved)
        self.time_slider.setStyleSheet(f"""
            QSlider::groove:horizontal {{
                border: none;
                height: 8px;
                background: {_GRD};
                border-radius: 4px;
            }}
            QSlider::handle:horizontal {{
                background: {_ACC};
                border: none;
                width: 16px;
                height: 16px;
                margin: -4px 0;
                border-radius: 8px;
            }}
        """)
        scrubber_layout.addWidget(self.time_slider, stretch=1)

        layout.addLayout(scrubber_layout)

    def _setup_timer(self) -> None:
        """Setup animation timer."""
        self.timer = QTimer()
        self.timer.timeout.connect(self._on_timer_tick)
        self.timer.setInterval(50)  # ~20fps for smoother animation

    def _on_play(self) -> None:
        """Handle play button."""
        if not self._is_playing:
            self._is_playing = True
            self.timer.start()
            self.play.emit()

    def _on_pause(self) -> None:
        """Handle pause button."""
        if self._is_playing:
            self._is_playing = False
            self.timer.stop()
            self.pause.emit()

    def _on_stop(self) -> None:
        """Handle stop button."""
        self._is_playing = False
        self.timer.stop()
        self._current_time_ms = 0.0
        self._update_display()
        self.stop.emit()

    def _on_timer_tick(self) -> None:
        """Handle timer tick."""
        # Advance time based on speed (timer interval is 50ms)
        self._current_time_ms += 50.0 * self._speed

        if self._current_time_ms >= self._total_time_ms:
            self._current_time_ms = 0.0  # Loop

        self._update_display()
        self.timeChanged.emit(self._current_time_ms)

    def _on_slider_moved(self, value: int) -> None:
        """Handle time slider movement."""
        self._current_time_ms = (value / 10000.0) * self._total_time_ms
        self._update_display()
        self.timeChanged.emit(self._current_time_ms)

    def _on_speed_changed(self, value: int) -> None:
        """Handle speed change (real-time factor, e.g. 100x)."""
        self._speed = float(value)
        self.speedChanged.emit(self._speed)

    def _update_display(self) -> None:
        """Update time display."""
        seconds = self._current_time_ms / 1000.0
        minutes = int(seconds // 60)
        secs = seconds % 60
        self.time_label.setText(f"{minutes:02d}:{secs:06.3f}")

        # Update slider position
        slider_pos = int((self._current_time_ms / self._total_time_ms) * 10000)
        self.time_slider.blockSignals(True)
        self.time_slider.setValue(slider_pos)
        self.time_slider.blockSignals(False)

    def set_total_time(self, total_ms: float) -> None:
        """Set total animation duration.

        Parameters:
            total_ms: Total time in milliseconds.
        """
        self._total_time_ms = total_ms

    def get_current_time_s(self) -> float:
        """Get current time in seconds."""
        return self._current_time_ms / 1000.0

    def get_speed(self) -> float:
        """Get current speed multiplier."""
        return self._speed

    def is_playing(self) -> bool:
        """Check if animation is playing."""
        return self._is_playing
