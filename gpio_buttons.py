"""ClefTalk physical buttons (button leg -> GPIO, other leg -> GND; internal pull-up).

    RECORD      GPIO 5   hold to record, release to finish (red LED while held)
    PROCESS     GPIO 6   run the AI on the last recording (blue LED), then speak the top match
    VOLUME UP   GPIO 13  speech volume +10% (says the new level)
    VOLUME DOWN GPIO 25  speech volume -10%
    STOP        GPIO 26  cancel recording / discard draft / stop speaking

If gpiozero or the pins are unavailable the app runs without buttons.
"""
from __future__ import annotations

import logging
import os
import threading

import speech_output as offline_voice

log = logging.getLogger("uvicorn.error")

PINS = {
    "record": int(os.environ.get("CLEF_BTN_RECORD", "5")),
    "process": int(os.environ.get("CLEF_BTN_PROCESS", "6")),
    "volume_up": int(os.environ.get("CLEF_BTN_VOL_UP", "13")),
    "volume_down": int(os.environ.get("CLEF_BTN_VOL_DOWN", "25")),
    "stop": int(os.environ.get("CLEF_BTN_STOP", "26")),
}
PULL_UP = os.environ.get("CLEF_BTN_PULL", "up") != "down"

_buttons: dict = {}
_app = None  # the main module (flow functions)
_volume_announce = threading.Timer(0, lambda: None)


def enabled() -> bool:
    return bool(_buttons)


def _background(fn, *args) -> None:
    threading.Thread(target=fn, args=args, daemon=True).start()


def _safe(label, fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # HTTPException, SpeechError, ...
        log.warning("Button %s: %s", label, getattr(exc, "detail", exc))
        return None


def _on_record_press() -> None:
    _safe("record", _app.begin_recording, "button")


def _on_record_release() -> None:
    _safe("record", _app.finish_recording)


def _process_and_speak() -> None:
    result = _safe("process", _app.process_latest, "button")
    if result and result.get("text"):
        _safe("speak", _app.speak, _app.SpeakRequest(text=result["text"]))


def _announce_volume() -> None:
    _safe("volume", _app.speak, _app.SpeakRequest(text=f"Volume {offline_voice.get_volume()}"))


def _change_volume(delta: int) -> None:
    global _volume_announce
    level = offline_voice.change_volume(delta)
    log.info("Volume %s%%", level)
    # Announce once the presses settle, so repeated presses don't queue up speech.
    _volume_announce.cancel()
    _volume_announce = threading.Timer(0.6, lambda: _background(_announce_volume))
    _volume_announce.daemon = True
    _volume_announce.start()


def start(app_module) -> None:
    global _app
    _app = app_module
    try:
        from gpiozero import Button

        for name, pin in PINS.items():
            _buttons[name] = Button(pin, pull_up=PULL_UP, bounce_time=0.05)
    except Exception as exc:
        log.warning("Buttons disabled: %s", exc)
        stop()
        return
    _buttons["record"].when_pressed = _on_record_press
    _buttons["record"].when_released = _on_record_release
    _buttons["process"].when_pressed = lambda: _background(_process_and_speak)
    _buttons["volume_up"].when_pressed = lambda: _change_volume(+offline_voice.VOLUME_STEP)
    _buttons["volume_down"].when_pressed = lambda: _change_volume(-offline_voice.VOLUME_STEP)
    _buttons["stop"].when_pressed = lambda: _safe("stop", _app.cancel_all)
    log.info("Buttons ready: %s", PINS)


def stop() -> None:
    _volume_announce.cancel()
    for button in _buttons.values():
        button.close()
    _buttons.clear()
