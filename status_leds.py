"""ClefTalk status LEDs (one LED per colour, GPIO -> resistor -> LED -> GND).

    red   (GPIO 23)
    green (GPIO 22)
    blue  (GPIO 27)

(Checked on the device 2026-12-06: these are the pins the colours are actually wired to.)

Which LEDs light, and how, is configurable per trigger (Vocabulary > Settings > Signal LEDs):

    ready       idle, waiting                 default: green, solid
    recording   microphone is capturing       default: red, solid
    processing  AI is recognising             default: blue, solid
    speaking    speech or a replay is playing default: green, solid
    learned     a recording was confirmed     default: green, fast blink (short flash)
    error       something failed              default: red, fast blink (short flash)

"learned" and "error" are short flashes; afterwards the LEDs return to the current state.

If the GPIO library or pins are unavailable (e.g. running on a PC), every call
is a silent no-op so the web app still works.
"""
from __future__ import annotations

import copy
import logging
import os
import threading

log = logging.getLogger("uvicorn.error")

PINS = {
    "red": int(os.environ.get("CLEF_LED_RED", "23")),
    "green": int(os.environ.get("CLEF_LED_GREEN", "22")),
    "blue": int(os.environ.get("CLEF_LED_BLUE", "27")),
}

# (label, description, is a short flash)
TRIGGERS = {
    "ready": ("Ready", "Idle, waiting for a recording", False),
    "recording": ("Recording", "The microphone is capturing", False),
    "processing": ("Processing", "The AI is recognising speech", False),
    "speaking": ("Speaking", "Speech or a replay is playing", False),
    "learned": ("Learned", "A recording was confirmed and saved (short flash)", True),
    "error": ("Error", "Something failed (short flash)", True),
}
# pattern -> (on seconds, off seconds); None = solid
PATTERNS = {
    "solid": None,
    "slow": (0.8, 0.8),
    "blink": (0.35, 0.35),
    "fast": (0.12, 0.12),
    "off": None,
}
PATTERN_LABELS = {"solid": "Solid", "slow": "Slow blink", "blink": "Blink", "fast": "Fast blink", "off": "Off"}
DEFAULT_SIGNALS = {
    "ready": {"leds": ["green"], "pattern": "solid"},
    "recording": {"leds": ["red"], "pattern": "solid"},
    "processing": {"leds": ["blue"], "pattern": "solid"},
    "speaking": {"leds": ["green"], "pattern": "solid"},
    "learned": {"leds": ["green"], "pattern": "fast"},
    "error": {"leds": ["red"], "pattern": "fast"},
}
FLASH_SECONDS = 1.3
PREVIEW_SECONDS = 2.5

_lock = threading.Lock()
_leds: dict = {}
_generation = 0          # bumped on every change; lets timers know if they are stale
_state = "ready"         # current steady (non-flash) trigger
_enabled = True
_signals = copy.deepcopy(DEFAULT_SIGNALS)

try:
    from gpiozero import LED

    for _name, _pin in PINS.items():
        _leds[_name] = LED(_pin)
except Exception as exc:  # no gpiozero/lgpio, not a Pi, or pin busy
    log.warning("Status LEDs disabled: %s", exc)
    for _led in _leds.values():
        _led.close()
    _leds = {}


def available() -> bool:
    return bool(_leds)


def validate_signal(signal) -> dict:
    if not isinstance(signal, dict):
        raise ValueError("LED signal must be an object")
    leds = signal.get("leds", [])
    pattern = signal.get("pattern", "solid")
    if not isinstance(leds, list) or any(c not in PINS for c in leds):
        raise ValueError(f"LEDs must be a list of: {', '.join(PINS)}")
    if pattern not in PATTERNS:
        raise ValueError(f"Pattern must be one of: {', '.join(PATTERNS)}")
    return {"leds": [c for c in PINS if c in leds], "pattern": pattern}


def validate_signals(signals) -> dict:
    """Full, normalised trigger -> signal map (missing triggers get their default)."""
    if not isinstance(signals, dict):
        raise ValueError("LED signals must be an object")
    unknown = set(signals) - set(TRIGGERS)
    if unknown:
        raise ValueError(f"Unknown LED trigger: {', '.join(sorted(unknown))}")
    out = copy.deepcopy(DEFAULT_SIGNALS)
    for trigger, signal in signals.items():
        out[trigger] = validate_signal(signal)
    return out


def configure(signals: dict | None = None, enabled: bool | None = None) -> None:
    """Apply new settings and redraw the current state."""
    global _signals, _enabled
    with _lock:
        if signals is not None:
            _signals = validate_signals(signals)
        if enabled is not None:
            _enabled = bool(enabled)
    _show(_signals_for(_state))


def _signals_for(trigger: str) -> dict:
    return _signals.get(trigger) or DEFAULT_SIGNALS[trigger]


def _show(signal: dict) -> int:
    global _generation
    with _lock:
        _generation += 1
        for led in _leds.values():
            led.off()
        timing = PATTERNS.get(signal["pattern"])
        if _enabled and signal["pattern"] != "off":
            for colour in signal["leds"]:
                led = _leds.get(colour)
                if led is None:
                    continue
                if timing is None:
                    led.on()
                else:
                    led.blink(on_time=timing[0], off_time=timing[1], background=True)
        return _generation


def _after(seconds: float, token: int, fn) -> None:
    def run() -> None:
        if token == _generation:
            fn()
    timer = threading.Timer(seconds, run)
    timer.daemon = True
    timer.start()


def _set(trigger: str) -> int:
    global _state
    _state = trigger
    return _show(_signals_for(trigger))


def _restore() -> None:
    _show(_signals_for(_state))


def ready() -> None:
    _set("ready")


def recording() -> None:
    _set("recording")


def processing() -> None:
    _set("processing")


def speaking() -> int:
    """Returns a token for done(): the LEDs only go back to ready if nothing changed meanwhile."""
    return _set("speaking")


def done(token: int) -> None:
    global _state
    if token == _generation:
        _set("ready")
    elif _state == "speaking":
        _state = "ready"


def flash(trigger: str) -> None:
    """Short signal (learned / error), then back to the current state unless it changed meanwhile."""
    _after(FLASH_SECONDS, _show(_signals_for(trigger)), _restore)


def learned() -> None:
    flash("learned")


def error() -> None:
    global _state
    _state = "ready"      # after an error the device is idle again
    flash("error")


def preview(trigger: str, signal: dict | None = None) -> None:
    """Show a trigger's signal (or an unsaved one) for a moment, then restore the current state."""
    if trigger not in TRIGGERS:
        raise ValueError("Unknown LED trigger")
    signal = validate_signal(signal) if signal is not None else _signals_for(trigger)
    if not _enabled:
        raise ValueError("Status LEDs are switched off")
    seconds = FLASH_SECONDS if TRIGGERS[trigger][2] else PREVIEW_SECONDS
    _after(seconds, _show(signal), _restore)


def off() -> None:
    _show({"leds": [], "pattern": "off"})


def close() -> None:
    off()
    with _lock:
        for led in _leds.values():
            led.close()
        _leds.clear()
