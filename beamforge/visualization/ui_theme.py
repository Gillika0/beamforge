"""UI theme module with professional dark mode styling.

Provides consistent color palette, typography, and widget styles
for the BeamForge PyQt6 application.
"""

from __future__ import annotations

# Color palette for the dark theme
# Dict version for use in all modules (COLORS["background"] syntax)
COLORS: dict[str, str] = {
    "background": "#0B0C10",
    "panel": "#1F2833",
    "accent": "#66FCF1",
    "accent_muted": "#45A29E",
    "text": "#C5C6C7",
    "text_muted": "#8B8B8B",
    "error": "#FF6B6B",
    "warning": "#FFE66D",
    "success": "#4ECDC4",
    "grid": "#333333",
    "main_beam": "#66FCF1",
    "side_lobes": "#45A29E",
    "grating_lobes": "#FF6B6B",
}


# Qt StyleSheet for dark theme
DARK_STYLESHEET = f"""
QMainWindow {{
    background-color: {COLORS["background"]};
    color: {COLORS["text"]};
}}

QWidget {{
    background-color: {COLORS["background"]};
    color: {COLORS["text"]};
    font-family: 'Inter', 'Segoe UI', sans-serif;
    font-size: 13px;
}}

QGroupBox {{
    border: 1px solid {COLORS["grid"]};
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: bold;
    color: {COLORS["accent"]};
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 5px;
}}

QLabel {{
    color: {COLORS["text"]};
    font-size: 13px;
}}

QLabel#titleLabel {{
    font-size: 18px;
    font-weight: bold;
    color: {COLORS["accent"]};
}}

QLabel#metricsLabel {{
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 12px;
    color: {COLORS["accent"]};
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 4px;
    padding: 6px;
}}

QSlider::groove:horizontal {{
    border: none;
    height: 6px;
    background: {COLORS["grid"]};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background: {COLORS["accent"]};
    border: none;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background: {COLORS["accent_muted"]};
}}

QSpinBox, QDoubleSpinBox {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 4px;
    padding: 4px 8px;
    color: {COLORS["text"]};
    font-family: 'JetBrains Mono', 'Consolas', monospace;
}}

QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {COLORS["accent"]};
}}

QComboBox {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 4px;
    padding: 5px 10px;
    color: {COLORS["text"]};
    min-width: 120px;
}}

QComboBox:hover {{
    border: 1px solid {COLORS["accent"]};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    selection-background-color: {COLORS["accent"]};
    selection-color: {COLORS["background"]};
}}

QPushButton {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 4px;
    padding: 6px 16px;
    color: {COLORS["text"]};
    font-weight: bold;
}}

QPushButton:hover {{
    background-color: {COLORS["accent_muted"]};
    border: 1px solid {COLORS["accent"]};
    color: {COLORS["background"]};
}}

QPushButton:pressed {{
    background-color: {COLORS["accent"]};
    color: {COLORS["background"]};
}}

QPushButton#playButton {{
    background-color: {COLORS["accent"]};
    color: {COLORS["background"]};
    font-size: 14px;
}}

QPushButton#playButton:hover {{
    background-color: {COLORS["accent_muted"]};
}}

QPushButton#stopButton {{
    background-color: {COLORS["error"]};
    color: white;
}}

QToolBar {{
    background-color: {COLORS["panel"]};
    border-bottom: 1px solid {COLORS["grid"]};
    spacing: 4px;
    padding: 4px;
}}

QStatusBar {{
    background-color: {COLORS["panel"]};
    border-top: 1px solid {COLORS["grid"]};
    color: {COLORS["text"]};
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 12px;
}}

QDockWidget {{
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}}

QDockWidget::title {{
    background-color: {COLORS["panel"]};
    padding: 6px;
    border-bottom: 1px solid {COLORS["grid"]};
    color: {COLORS["accent"]};
    font-weight: bold;
}}

QTabWidget::pane {{
    border: 1px solid {COLORS["grid"]};
    background-color: {COLORS["background"]};
}}

QTabBar::tab {{
    background-color: {COLORS["panel"]};
    border: 1px solid {COLORS["grid"]};
    padding: 6px 16px;
    margin-right: 2px;
    color: {COLORS["text"]};
}}

QTabBar::tab:selected {{
    background-color: {COLORS["accent"]};
    color: {COLORS["background"]};
    font-weight: bold;
}}

QScrollBar:vertical {{
    background-color: {COLORS["background"]};
    width: 10px;
    border: none;
}}

QScrollBar::handle:vertical {{
    background-color: {COLORS["grid"]};
    border-radius: 5px;
    min-height: 30px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {COLORS["accent_muted"]};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}

QScrollBar:horizontal {{
    background-color: {COLORS["background"]};
    height: 10px;
    border: none;
}}

QScrollBar::handle:horizontal {{
    background-color: {COLORS["grid"]};
    border-radius: 5px;
    min-width: 30px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {COLORS["accent_muted"]};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}

QSplitter::handle {{
    background-color: {COLORS["grid"]};
}}

QSplitter::handle:horizontal {{
    width: 2px;
}}

QSplitter::handle:vertical {{
    height: 2px;
}}

QCheckBox {{
    spacing: 8px;
    color: {COLORS["text"]};
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {COLORS["grid"]};
    border-radius: 3px;
    background-color: {COLORS["panel"]};
}}

QCheckBox::indicator:checked {{
    background-color: {COLORS["accent"]};
    border: 1px solid {COLORS["accent"]};
}}

QProgressBar {{
    border: 1px solid {COLORS["grid"]};
    border-radius: 4px;
    text-align: center;
    background-color: {COLORS["panel"]};
    color: {COLORS["text"]};
}}

QProgressBar::chunk {{
    background-color: {COLORS["accent"]};
    border-radius: 3px;
}}
"""

# Monospace font for metrics
MONOSPACE_FONT = "JetBrains Mono, Consolas, Courier New, monospace"

# Font sizes
FONT_SIZE_SMALL = 10
FONT_SIZE_NORMAL = 13
FONT_SIZE_LARGE = 16
FONT_SIZE_TITLE = 20
