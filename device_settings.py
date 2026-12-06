"""Device settings (Vocabulary > Settings), stored in data/settings.json.

    leds_enabled         status LEDs on/off
    led_signals          trigger -> {"leds": [...], "pattern": ...}  (see status_leds.py)
    background_learning  create augmented practice variants while the device is idle
    history_keep_days    auto-delete UNCONFIRMED history recordings older than this (0 = keep forever)

The file is written atomically and fsync'd: the Pi is often switched off at the wall.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import threading
from pathlib import Path

import status_leds

log = logging.getLogger("uvicorn.error")

KEEP_DAYS_CHOICES = (0, 1, 7, 30, 90)
DEFAULTS = {
    "leds_enabled": True,
    "led_signals": copy.deepcopy(status_leds.DEFAULT_SIGNALS),
    "background_learning": True,
    "history_keep_days": 0,
}

_lock = threading.Lock()


def validate(values: dict, base: dict | None = None) -> dict:
    """Merge `values` into `base` (or the defaults), raising ValueError on bad input."""
    out = copy.deepcopy(base or DEFAULTS)
    for key, value in values.items():
        if key == "leds_enabled" or key == "background_learning":
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
            out[key] = value
        elif key == "led_signals":
            if not isinstance(value, dict):
                raise ValueError("led_signals must be an object")
            out[key] = status_leds.validate_signals({**out["led_signals"], **value})
        elif key == "history_keep_days":
            if not isinstance(value, int) or isinstance(value, bool) or value not in KEEP_DAYS_CHOICES:
                raise ValueError(f"history_keep_days must be one of {KEEP_DAYS_CHOICES}")
            out[key] = value
        else:
            raise ValueError(f"Unknown setting: {key}")
    return out


class Settings:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.values = self._load()

    def _load(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return copy.deepcopy(DEFAULTS)
        except (OSError, ValueError) as exc:
            log.warning("Settings file unreadable, using defaults: %s", exc)
            return copy.deepcopy(DEFAULTS)
        values = copy.deepcopy(DEFAULTS)
        for key in DEFAULTS:          # tolerate a partly invalid file: keep what is valid
            if key in raw:
                try:
                    values = validate({key: raw[key]}, values)
                except ValueError as exc:
                    log.warning("Ignoring setting %s: %s", key, exc)
        return values

    def get(self) -> dict:
        with _lock:
            return copy.deepcopy(self.values)

    def update(self, changes: dict) -> dict:
        with _lock:
            values = validate(changes, self.values)
            self._write(values)
            self.values = values
            return copy.deepcopy(values)

    def reset(self) -> dict:
        with _lock:
            values = copy.deepcopy(DEFAULTS)
            self._write(values)
            self.values = values
            return copy.deepcopy(values)

    def _write(self, values: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(values, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        try:
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError:
            pass   # e.g. Windows: directories cannot be fsync'd
