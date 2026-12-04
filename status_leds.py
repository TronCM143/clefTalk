"""ClefTalk status LEDs (one LED per colour, GPIO -> resistor -> LED -> GND).

    green (GPIO 27)  ready / idle
    red   (GPIO 22)  recording
    blue  (GPIO 23)  processing by AI

If the GPIO library or pins are unavailable (e.g. running on a PC), every call
is a silent no-op so the web app still works.
"""
from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger("uvicorn.error")

PINS = {
    "red": int(os.environ.get("CLEF_LED_RED", "22")),
    "green": int(os.environ.get("CLEF_LED_GREEN", "27")),
    "blue": int(os.environ.get("CLEF_LED_BLUE", "23")),
}

_lock = threading.Lock()
_leds: dict = {}
_generation = 0  # bumped on every state change; lets the error timer know if it is stale

try:
    from gpiozero import LED

    for _name, _pin in PINS.items():
        _leds[_name] = LED(_pin)
except Exception as exc:  # no gpiozero/lgpio, not a Pi, or pin busy
    log.warning("Status LEDs disabled: %s", exc)
    for _led in _leds.values():
        _led.close()
    _leds = {}


def _only(name: str | None, blink: bool = False) -> int:
    global _generation
    with _lock:
        _generation += 1
        for led_name, led in _leds.items():
            if led_name != name:
                led.off()
        if name in _leds:
            if blink:
                _leds[name].blink(on_time=0.15, off_time=0.15, n=4, background=True)
            else:
                _leds[name].on()
        return _generation


def ready() -> None:
    _only("green")


def recording() -> None:
    _only("red")


def processing() -> None:
    _only("blue")


def error() -> None:
    """Quick red flash (non-blocking), then back to green unless the state changed meanwhile."""
    token = _only("red", blink=True)

    def back_to_ready() -> None:
        if token == _generation:
            ready()

    timer = threading.Timer(1.3, back_to_ready)
    timer.daemon = True
    timer.start()


def off() -> None:
    _only(None)


def close() -> None:
    off()
    with _lock:
        for led in _leds.values():
            led.close()
        _leds.clear()
