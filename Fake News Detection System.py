"""Fake News Detection System - entry point.  Run:  python main.py"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from src import config


def setup_logging() -> None:
    config.ensure_directories()
    handler = RotatingFileHandler(config.LOG_PATH, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler, logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def main() -> int:
    setup_logging()
    log = logging.getLogger("main")
    try:
        import tkinter  # noqa: F401
    except ImportError:
        print("Tkinter is not installed. On Windows re-run the Python installer and tick 'tcl/tk and IDLE'.")
        return 1
    try:
        from gui.app import FakeNewsApp
        log.info("Starting %s v%s", config.APP_NAME, config.APP_VERSION)
        FakeNewsApp().mainloop()
    except Exception:
        log.exception("Fatal error")
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
