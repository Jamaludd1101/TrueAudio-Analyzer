from __future__ import annotations

import os
import sys

from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow
from utils.paths import get_resource_path


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("TrueAudio Analyzer")
    app.setOrganizationName("TrueAudio")

    icon_path = get_resource_path("assets/icon.ico")
    if not os.path.exists(icon_path):
        icon_path = get_resource_path("assets/icon.png")
    if os.path.exists(icon_path):
        app.setWindowIcon(QIcon(icon_path))

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
