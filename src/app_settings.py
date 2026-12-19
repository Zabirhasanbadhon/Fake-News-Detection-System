"""Persistent user settings stored as JSON next to the project."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.config import SETTINGS_PATH

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "store_full_text": True,       # privacy: False = headline + metadata only
    "excerpt_length": 0,           # 0 = store the whole text, otherwise first N chars
    "selected_model": "",          # empty = best model chosen at training time
    "show_explanations": True,
}


class AppSettings:
    """Small dictionary-like settings store with safe load/save."""

    def __init__(self, path: Path = SETTINGS_PATH):
        self.path = Path(path)
        self.values: dict[str, Any] = dict(DEFAULTS)
        self.load()

    def load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.values.update({k: v for k, v in data.items() if k in DEFAULTS})
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Could not read settings (%s); using defaults.", exc)

    def save(self) -> bool:
        try:
            self.path.write_text(json.dumps(self.values, indent=2), encoding="utf-8")
            return True
        except OSError as exc:
            logger.error("Could not save settings: %s", exc)
            return False

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        if key in DEFAULTS:
            self.values[key] = value
