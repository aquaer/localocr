"""Titik masuk GUI: membuka (dan bila perlu membuat/membuka-kunci) database lalu menampilkan jendela utama."""
from __future__ import annotations

import sys
from typing import Optional

from PySide6.QtWidgets import QApplication, QMessageBox

from ..config import Config
from ..errors import LocalOCRError, WrongPasswordError
from ..storage.db import Database
from .widgets import PasswordDialog


def unlock_database(cfg: Config, parent=None) -> Optional[Database]:
    path = cfg.db_path
    if not path.exists():
        dlg = PasswordDialog(creating=True, parent=parent)
        if not dlg.exec():
            return None
        return Database(path, password=dlg.password())
    message = ""
    while True:
        try:
            return Database(path)
        except WrongPasswordError:
            dlg = PasswordDialog(creating=False, parent=parent, message=message)
            if not dlg.exec():
                return None
            try:
                return Database(path, password=dlg.password())
            except WrongPasswordError as e:
                message = f"{e} Coba lagi:"


def run_gui(cfg: Config) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("LocalOCR")
    try:
        db = unlock_database(cfg)
    except LocalOCRError as e:
        QMessageBox.critical(None, "LocalOCR", str(e))
        return 1
    if db is None:
        return 0
    from .main_window import MainWindow
    win = MainWindow(cfg, db)
    win.show()
    return app.exec()
