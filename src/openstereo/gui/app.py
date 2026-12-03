"""Entry point of the graphical application."""
from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    from ..cli import is_command

    if is_command(argv[1:]):  # "openstereo NAME ...": a plugin's command, no window (cli.py)
        from ..cli import main as cli_main
        return cli_main(argv[1:])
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
    _install_language(app)
    from importlib import resources

    from PySide6.QtGui import QIcon

    app.setWindowIcon(QIcon(str(resources.files("openstereo") / "resources" / "openstereo.svg")))
    win = MainWindow()
    win.show()
    for path in argv[1:]:
        win.open_data(path)
    return app.exec()


def _install_language(app) -> None:
    """Translations of OpenStereo (``.po`` files, see openstereo.i18n) and of
    Qt's own texts (OK, Cancel, ... from the qtbase_*.qm shipped with PySide6)."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QSettings, QTranslator

    from .. import i18n

    setting = str(QSettings("OpenStereo", "OpenStereo").value("language", "system"))
    try:
        code = i18n.choose(setting, QLocale.system().name())
        i18n.install(code)
    except ValueError as exc:  # a language chosen earlier whose file was removed
        print(f"OpenStereo: {exc}; using English", file=sys.stderr)
        code = "en"
        i18n.install(code)
    if code != "en":
        qt = QTranslator(app)
        if qt.load(QLocale(code), "qtbase", "_", QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)):
            app.installTranslator(qt)


if __name__ == "__main__":
    sys.exit(main())
