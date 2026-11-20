"""Entry point of the graphical application."""
from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    os.environ.setdefault("QT_API", "pyside6")
    from PySide6.QtCore import QSettings

    from .desktop import configure_cursor

    settings = QSettings("OpenStereo", "OpenStereo")
    measured = configure_cursor(int(settings.value("cursor_size", 0)),
                                int(settings.value("measured_cursor_size", 0)))
    if measured:
        settings.setValue("measured_cursor_size", measured)
    del settings
    import matplotlib

    matplotlib.use("QtAgg")
    from PySide6.QtWidgets import QApplication

    from .main_window import MainWindow

    app = QApplication(argv)
    app.setApplicationName("OpenStereo")
    app.setOrganizationName("OpenStereo")
    from importlib import resources

    from PySide6.QtGui import QIcon

    app.setWindowIcon(QIcon(str(resources.files("openstereo") / "resources" / "openstereo.svg")))
    win = MainWindow()
    win.show()
    for path in argv[1:]:
        win.open_data(path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
