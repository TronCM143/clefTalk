"""Pi speech output: Piper synthesis, software volume, stoppable ALSA playback.

Used by main.py /api/speak on Linux and by the GPIO buttons.

speak_text() / play_file() are synchronous so the web routes and the GPIO buttons
can use them; stop_speaking() interrupts either (STOP button).

Playback goes to the ALSA "default" device. On the Pi, ~/.asoundrc (deploy/asoundrc)
makes that a shared (dmix) voiceHAT speaker, so speech, replays and recording never
block each other with "Device or resource busy".
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

import status_leds

router = APIRouter()
ROOT = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("CLEF_TTS_MODEL", str(ROOT / "translator" / "en_US-lessac-medium.onnx")))
CONFIG = MODEL.with_suffix(".onnx.json")
CACHE = MODEL.parent / "cache"
PLAYBACK_DEVICE = os.getenv("CLEF_PLAYBACK_DEVICE", "default")  # shared voiceHAT speaker (deploy/asoundrc)
VOLUME_FILE = Path(os.environ.get("CLEF_DATA_DIR", str(ROOT / "data"))) / "volume.json"
VOLUME_STEP = 10

_speak_lock = threading.Lock()
_state_lock = threading.Lock()
_player: subprocess.Popen | None = None
_stopped = False


class SpeechError(RuntimeError):
    pass


def _load_volume() -> int:
    try:
        return max(0, min(100, int(json.loads(VOLUME_FILE.read_text())["volume"])))
    except Exception:
        return 70


_volume = _load_volume()


def get_volume() -> int:
    return _volume


def set_volume(value: int) -> int:
    global _volume
    with _state_lock:
        _volume = max(0, min(100, int(value)))
        try:
            VOLUME_FILE.parent.mkdir(parents=True, exist_ok=True)
            VOLUME_FILE.write_text(json.dumps({"volume": _volume}))
        except OSError:
            pass
        return _volume


def change_volume(delta: int) -> int:
    return set_volume(_volume + delta)


def _synthesize(text: str) -> Path:
    if not MODEL.is_file() or not CONFIG.is_file():
        raise SpeechError("Missing Piper ONNX model or JSON configuration in translator/.")
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(
        f"{MODEL.stat().st_mtime_ns}:{CONFIG.stat().st_mtime_ns}:{text}".encode()
    ).hexdigest()
    wav = CACHE / f"{key}.wav"
    if wav.is_file():
        return wav
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        out = Path(tmp) / "voice.wav"
        result = subprocess.run(
            [sys.executable, "-m", "piper", "-m", str(MODEL), "-f", str(out), "--", text],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=60,
        )
        if result.returncode or not out.is_file() or out.stat().st_size <= 44:
            raise SpeechError("Piper produced no audio: " + result.stderr.decode(errors="replace")[-300:])
        out.replace(wav)
    return wav


def _scaled_copy(source: Path, destination: Path, volume: int) -> None:
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(reader.getnframes())
    if params.sampwidth != 2:
        raise SpeechError("Unexpected audio format (16-bit WAV expected)")
    gain = (volume / 100.0) ** 2  # perceptual curve: small steps near the bottom
    samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) * gain
    with wave.open(str(destination), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(np.clip(samples, -32768, 32767).astype(np.int16).tobytes())


def speak_text(text: str) -> bool:
    """Synthesize and play text. Returns False if interrupted by stop_speaking()."""
    global _stopped
    text = text.strip()
    if not text:
        raise SpeechError("No text to speak.")
    with _speak_lock:
        _stopped = False
        return _play(_synthesize(text))


def play_file(path: Path) -> bool:
    """Play a recorded WAV on the device speaker at the current volume.
    Returns False if interrupted by stop_speaking()."""
    global _stopped
    path = Path(path)
    if not path.is_file():
        raise SpeechError("Recording file is missing.")
    with _speak_lock:
        _stopped = False
        return _play(path)


def _play(wav: Path) -> bool:
    """Play wav (scaled to the current volume); caller holds _speak_lock."""
    global _player
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        scaled = Path(tmp) / "play.wav"
        _scaled_copy(wav, scaled, _volume)
        with _state_lock:
            if _stopped:
                return False
            try:
                _player = subprocess.Popen(
                    ["aplay", "-q", "-D", PLAYBACK_DEVICE, str(scaled)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
            except OSError as exc:
                raise SpeechError(f"Cannot start aplay: {exc}") from exc
        player = _player
        led = status_leds.speaking()
        try:
            _, err = player.communicate(timeout=60)
        except subprocess.TimeoutExpired:
            player.kill()
            player.communicate()
            raise SpeechError("Speech playback timed out.")
        finally:
            with _state_lock:
                _player = None
            status_leds.done(led)
        if _stopped:
            return False
        if player.returncode:
            raise SpeechError("Audio playback failed: " + err.decode(errors="replace")[-300:])
    return True


def is_speaking() -> bool:
    return _player is not None


def stop_speaking() -> bool:
    global _stopped
    with _state_lock:
        _stopped = True
        if _player is not None and _player.poll() is None:
            _player.terminate()
            return True
    return False


class VolumeRequest(BaseModel):
    volume: int = Field(ge=0, le=100)


@router.post("/api/speak/stop")
def speak_stop():
    return {"stopped": stop_speaking()}


@router.get("/api/volume")
def volume_get():
    return {"volume": get_volume()}


@router.post("/api/volume")
def volume_set(request: VolumeRequest):
    return {"volume": set_volume(request.volume)}
