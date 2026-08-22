"""BeamForge main entry point.

Launches the BeamForge application with the PyQt6 GUI.
"""

from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from beamforge.gui.main_window import MainWindow


def main(args: list[str] | None = None) -> int:
    """Launch BeamForge application.

    Parameters:
        args: Command line arguments. Uses sys.argv if None.

    Returns:
        Application exit code.
    """
    app = QApplication(args or sys.argv)
    app.setApplicationName("BeamForge")
    app.setApplicationVersion("0.1.0")
    app.setOrganizationName("BeamForge")

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
