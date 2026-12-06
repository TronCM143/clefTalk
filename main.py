#!/usr/bin/env python3
"""ClefTalk web UI: press-and-hold Raspberry Pi microphone recording + local speech model.

Run from this directory: uvicorn main:app --host 0.0.0.0 --port 8000

The browser is only a wired display/controller; sound is captured by Raspberry Pi
via ALSA (arecord). No browser microphone permission or Internet is required.
"""
from __future__ import annotations

import json
import logging
import platform
import sys
import tempfile
import wave
import os
import secrets
import signal
import sqlite3
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from adaptive_learning import AdaptiveEngine
import device_settings
import speech_output
import status_leds

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("CLEF_DATA_DIR", str(BASE_DIR / "data"))).resolve()
RECORDINGS_DIR = DATA_DIR / "recordings"
DB_FILE = DATA_DIR / "history.sqlite3"
MODEL_DIR = Path(os.environ.get("CLEF_ASR_MODEL_PATH", str(BASE_DIR / "output" / "ctc_cleftalk_augmented"))).resolve()
AUDIO_DEVICE = os.environ.get("CLEF_AUDIO_DEVICE", "default")
AUDIO_FORMAT = os.environ.get("CLEF_AUDIO_FORMAT", "S16_LE")
AUDIO_CHANNELS = int(os.environ.get("CLEF_AUDIO_CHANNELS", "1"))
AUDIO_SAMPLE_RATE = int(os.environ.get("CLEF_AUDIO_SAMPLE_RATE", "16000"))
MAX_RECORD_SECONDS = 12  # cleftalk.py accepts up to 12 seconds after trimming.
TOP_K = 5

log = logging.getLogger("uvicorn.error")
WINDOWS = platform.system() == "Windows"
PIPER_MODEL = Path(os.environ.get("CLEF_TTS_MODEL", str(BASE_DIR / "translator" / "en_US-lessac-medium.onnx")))


@dataclass
class ActiveRecording:
    process: object
    path: Path
    started: float
    source: str = "web"


_active: ActiveRecording | None = None
_recording_lock = threading.Lock()
_processing = False
_pending = {}
_speak_lock = threading.Lock()
_pending_source: dict[str, str] = {}   # draft key -> "web" | "button"
_last_result: dict | None = None        # newest recognition, so the screen can follow the buttons
buttons = None                          # gpio_buttons module once started


def init_storage() -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("""
            CREATE TABLE IF NOT EXISTS recordings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                duration_seconds REAL NOT NULL,
                filename TEXT NOT NULL UNIQUE,
                category TEXT NOT NULL,
                text TEXT NOT NULL,
                candidates_json TEXT NOT NULL
            )
        """)
        connection.execute("CREATE INDEX IF NOT EXISTS history_text_idx ON recordings (category, text)")
        # V3: what the user actually meant (only ever set by an explicit confirmation).
        columns = {row[1] for row in connection.execute("PRAGMA table_info(recordings)")}
        for name, kind in (("status", "TEXT"), ("transcription", "TEXT"),
                           ("confirmed_text", "TEXT"), ("confirmed_at", "TEXT")):
            if name not in columns:
                connection.execute(f"ALTER TABLE recordings ADD COLUMN {name} {kind}")
        connection.commit()


init_storage()


def _device_busy() -> bool:
    return _active is not None or _processing or _speak_lock.locked()


engine = AdaptiveEngine(MODEL_DIR, DATA_DIR, busy=_device_busy)
settings = device_settings.Settings(DATA_DIR / "settings.json")


def apply_settings(values: dict) -> None:
    status_leds.configure(values["led_signals"], values["leds_enabled"])
    engine.augment_enabled = values["background_learning"]


apply_settings(settings.get())


@asynccontextmanager
async def lifespan(_app):
    engine.start()      # background augmentation / re-embedding, only while the device is idle
    try:
        prune_history()
    except Exception:
        log.exception("History clean-up failed")
    _start_hardware()
    try:
        yield
    finally:
        _stop_hardware()
        engine.stop()


app = FastAPI(title="ClefTalk", docs_url=None, redoc_url=None, lifespan=lifespan)
app.include_router(speech_output.router)   # /api/volume, /api/speak/stop


# ---- Raspberry Pi status LEDs and GPIO buttons ------------------------------

def _start_hardware() -> None:
    global buttons
    try:
        get_model()
        status_leds.ready()
    except Exception as exc:
        log.warning("Recognition model not ready: %s", exc)
        status_leds.error()
    try:
        import gpio_buttons
        gpio_buttons.start(sys.modules[__name__])
        buttons = gpio_buttons if gpio_buttons.enabled() else None
    except Exception:
        log.exception("GPIO buttons unavailable")


def _stop_hardware() -> None:
    if buttons:
        buttons.stop()
    status_leds.close()


def _latest_draft() -> dict | None:
    """Newest recording that is waiting to be processed (called under _recording_lock)."""
    if not _pending:
        return None
    key = max(_pending, key=lambda k: _pending[k][2])
    return {"recording_id": key, "audio_url": f"/api/record/draft/{key}/audio",
            "source": _pending_source.get(key, "web")}


def get_model():
    return engine.recognizer


def analyze_audio(audio_path: Path) -> dict:
    start = time.monotonic()
    result = engine.recognize(audio_path)
    log.info("Recognition: %.3fs status=%s memory_confidence=%.2f", time.monotonic() - start,
             result["status"], result["memory_confidence"])
    return result


def save_prediction(audio_path: Path, duration: float, prediction: dict) -> dict:
    timestamp = datetime.now(timezone.utc).isoformat()
    embedding = prediction.pop("_embedding", None)
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        cursor = connection.execute("""
            INSERT INTO recordings
            (created_at, duration_seconds, filename, category, text, candidates_json, status, transcription)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            timestamp, round(duration, 2), audio_path.name,
            prediction["category"], prediction["text"],
            json.dumps(prediction["candidates"], ensure_ascii=False),
            prediction.get("status"), prediction.get("transcription"),
        ))
        recording_id = cursor.lastrowid
        connection.commit()
    if embedding is not None:
        engine.remember(recording_id, embedding)
    try:
        prune_history()
    except Exception:
        log.exception("History clean-up failed")
    return {
        "id": recording_id,
        "created_at": timestamp,
        "duration_seconds": round(duration, 2),
        "category": prediction["category"],
        "text": prediction["text"],
        "candidates": prediction["candidates"],
        "transcription": prediction.get("transcription"),
        "status": prediction.get("status"),
        "memory_confidence": prediction.get("memory_confidence"),
        "score_type": prediction.get("score_type"),
        "confirmed_text": None,
        "audio_url": f"/api/history/{recording_id}/audio",
    }


def as_history_row(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"], "created_at": row["created_at"],
        "duration_seconds": row["duration_seconds"],
        "category": row["category"], "text": row["text"],
        "candidates": json.loads(row["candidates_json"]),
        "status": row["status"], "transcription": row["transcription"],
        "confirmed_text": row["confirmed_text"], "confirmed_at": row["confirmed_at"],
        "audio_url": f"/api/history/{row['id']}/audio",
    }


@app.middleware("http")
async def restrict_cross_origin_writes(request: Request, call_next):
    # Browser page must be served from the same Raspberry Pi hostname/port.
    # This is NOT a substitute for a firewall: use on an isolated wired network.
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin:
            from urllib.parse import urlsplit
            parsed = urlsplit(origin)
            if parsed.netloc != request.headers.get("host") or parsed.scheme not in ("http", "https"):
                return JSONResponse({"detail": "Cross-origin request refused"}, status_code=403)
    return await call_next(request)


@app.get("/", include_in_schema=False)
def home():
    # no-store: the kiosk browser must always load the current page, never a cached old version.
    return FileResponse(BASE_DIR / "static" / "index.html", media_type="text/html",
                        headers={"Cache-Control": "no-store"})


@app.get("/api/status")
def status():
    try:
        get_model()
        model_ready = True
        model_error = None
    except Exception as exc:
        model_ready = False
        model_error = str(exc)
    with _recording_lock:
        is_recording = _active is not None
        is_processing = _processing
        draft = _latest_draft()
        last = _last_result
    return {
        "model_ready": model_ready,
        "model_error": model_error,
        "microphone": "Windows default input" if WINDOWS else f"Raspberry Pi ALSA: {AUDIO_DEVICE}",
        "recording": is_recording,
        "processing": is_processing,
        "speaking": _speak_lock.locked(),
        "volume": speech_output.get_volume(),
        "draft": draft,
        "last_result": last,
        "buttons": buttons is not None,
        "max_seconds": MAX_RECORD_SECONDS,
    }


class RecordingRequest(BaseModel):
    recording_id: str


class SpeakRequest(BaseModel):
    text: str


class WindowsRecorder:
    def __init__(self, path):
        import sounddevice as sd
        self.path = path
        self.chunks = []
        self.frames = 0
        self.stream = sd.RawInputStream(samplerate=16000, channels=1,
                                        dtype="int16", callback=self.callback)
        self.stream.start()

    def callback(self, indata, frames, time_info, status):
        remaining = MAX_RECORD_SECONDS * 16000 - self.frames
        take = min(frames, remaining)
        if take > 0:
            self.chunks.append(bytes(indata)[:take * 2])
            self.frames += take

    def finish(self):
        try:
            self.stream.stop()
        finally:
            self.stream.close()
        with wave.open(str(self.path), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(b"".join(self.chunks))


def finish_capture(active):
    proc = active.process
    if isinstance(proc, WindowsRecorder):
        proc.finish()
        return
    try:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        try:
            _, err = proc.communicate(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate(timeout=2)
            raise RuntimeError("Microphone could not stop cleanly")
        if proc.returncode not in (0, 1, -signal.SIGINT, 130):
            raise RuntimeError(f"ALSA capture failed: {err.decode(errors='replace')[-350:]}")
    finally:
        if proc.stderr:
            proc.stderr.close()


def purge_pending():
    # Called under lock, only when no inference is running.
    now = time.monotonic()
    for key, (path, duration, created) in list(_pending.items()):
        if now - created > 1800 or len(_pending) > 20:
            path.unlink(missing_ok=True)
            del _pending[key]


@app.post("/api/record/start")
def start_recording():
    return begin_recording("web")


def begin_recording(source: str = "web") -> dict:
    global _active
    with _recording_lock:
        if _processing:
            raise HTTPException(409, "Another recording is being processed")
        if _active is not None:
            if time.monotonic() - _active.started <= MAX_RECORD_SECONDS + 3:
                raise HTTPException(409, "Another recording is already active")
            stale, _active = _active, None
            try:
                finish_capture(stale)
            except Exception:
                log.exception("Discarding stale recording")
            finally:
                stale.path.unlink(missing_ok=True)
        purge_pending()
        if not WINDOWS:
            speech_output.stop_speaking()   # don't record the speaker
        path = RECORDINGS_DIR / f"{secrets.token_hex(16)}.wav"
        try:
            get_model()
            if WINDOWS:
                proc = WindowsRecorder(path)
            else:
                command = ["arecord", "-q", "-D", AUDIO_DEVICE, "-f", AUDIO_FORMAT,
                           "-c", str(AUDIO_CHANNELS), "-r", str(AUDIO_SAMPLE_RATE),
                           "-t", "wav", "-d", str(MAX_RECORD_SECONDS), str(path)]
                proc = subprocess.Popen(command, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE, start_new_session=True)
                time.sleep(0.12)
                if proc.poll() is not None:
                    _, err = proc.communicate()
                    raise RuntimeError(err.decode(errors="replace")[-350:])
            _active = ActiveRecording(proc, path, time.monotonic(), source)
            status_leds.recording()
        except Exception as exc:
            path.unlink(missing_ok=True)
            log.exception("Microphone start failed")
            status_leds.error()
            raise HTTPException(503, str(exc)) from exc
    return {"recording": True, "max_seconds": MAX_RECORD_SECONDS}


@app.post("/api/record/finish")
def finish_recording():
    global _active, _processing
    with _recording_lock:
        if _active is None:
            raise HTTPException(409, "No active recording")
        active, _active = _active, None
        _processing = True
    try:
        finish_capture(active)
        with wave.open(str(active.path), "rb") as f:
            duration = f.getnframes() / f.getframerate()
        if duration < 0.17:
            raise ValueError("Recording too short")
        key = active.path.stem
        with _recording_lock:
            _pending[key] = (active.path, duration, time.monotonic())
            _pending_source[key] = active.source
        status_leds.ready()
        return {"recording_id": key, "audio_url": f"/api/record/draft/{key}/audio"}
    except Exception as exc:
        active.path.unlink(missing_ok=True)
        log.exception("Recording finish failed")
        status_leds.error()
        raise HTTPException(422, str(exc)) from exc
    finally:
        with _recording_lock:
            _processing = False


def _draft_path(key: str) -> Path:
    with _recording_lock:
        item = _pending.get(key)
    if not item or not item[0].is_file():
        raise HTTPException(404, "Recording expired")
    return item[0]


@app.get("/api/record/draft/{key}/audio")
def draft_audio(key: str):
    return FileResponse(_draft_path(key), media_type="audio/wav")


def play_on_device(path: Path) -> dict:
    """Play a recording through the device speaker (voiceHAT amp), at the device volume.
    Any speech/replay already playing is stopped first; STOP interrupts this one."""
    if WINDOWS:
        raise HTTPException(501, "Speaker playback is only available on the Raspberry Pi")
    speech_output.stop_speaking()
    try:
        return {"played": speech_output.play_file(path)}
    except speech_output.SpeechError as exc:
        log.warning("Replay failed: %s", exc)
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/record/draft/{key}/play")
def draft_play(key: str):
    return play_on_device(_draft_path(key))


@app.post("/api/record/process")
def process_recording(body: RecordingRequest):
    return process_draft(body.recording_id, "web")


def process_draft(recording_id: str, source: str = "web") -> dict:
    global _processing, _last_result
    with _recording_lock:
        if _processing or _active is not None:
            raise HTTPException(409, "Another recording is active or processing")
        item = _pending.get(recording_id)
        if not item:
            raise HTTPException(404, "Recording expired; record again")
        _processing = True
    status_leds.processing()
    failed = True
    try:
        path, duration, _ = item
        result = save_prediction(path, duration, analyze_audio(path))
        with _recording_lock:
            _pending.pop(recording_id, None)
            _pending_source.pop(recording_id, None)
            _last_result = {**result, "source": source}
        failed = False
        return result
    except Exception as exc:
        log.exception("Recognition failed")
        raise HTTPException(422, str(exc)) from exc
    finally:
        with _recording_lock:
            _processing = False
        status_leds.error() if failed else status_leds.ready()


def process_latest(source: str = "button") -> dict:
    """PROCESS button: recognise the newest waiting recording."""
    with _recording_lock:
        draft = _latest_draft()
    if draft is None:
        raise HTTPException(409, "No recording to process; record first")
    return process_draft(draft["recording_id"], source)


def cancel_all() -> dict:
    """STOP button: discard the recording in progress and waiting drafts, stop speech."""
    global _active
    with _recording_lock:
        active, _active = _active, None
        drafts = [] if _processing else list(_pending)
        for key in drafts:
            _pending.pop(key)[0].unlink(missing_ok=True)
            _pending_source.pop(key, None)
    if active is not None:
        try:
            finish_capture(active)
        except Exception:
            pass
        active.path.unlink(missing_ok=True)
    stopped = speech_output.stop_speaking()
    status_leds.ready()
    return {"cancelled_recording": active is not None, "discarded_drafts": len(drafts),
            "stopped_speech": stopped}


@app.post("/api/record/cancel")
def cancel_route():
    return cancel_all()


@app.post("/api/speak")
def speak(body: SpeakRequest):
    text = body.text.strip()
    if not text or len(text) > 500:
        raise HTTPException(422, "Invalid speech text")
    if not PIPER_MODEL.is_file() or not Path(str(PIPER_MODEL) + ".json").is_file():
        raise HTTPException(503, "Piper ONNX model or ONNX JSON configuration is missing")
    if not _speak_lock.acquire(blocking=False):
        raise HTTPException(409, "Speech already playing")
    try:
        if not WINDOWS:
            return {"spoken": speech_output.speak_text(text)}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "speech.wav"
            subprocess.run([sys.executable, "-m", "piper", "--model", str(PIPER_MODEL),
                            "--output_file", str(path)], input=text + "\n", text=True,
                           encoding="utf-8", capture_output=True, timeout=30, check=True)
            if WINDOWS:
                import winsound
                winsound.PlaySound(str(path), winsound.SND_FILENAME)
            else:
                subprocess.run(["aplay", "-q", "-D", os.environ.get("CLEF_PLAYBACK_DEVICE", "default"), str(path)],
                               capture_output=True, check=True, timeout=30)
        return {"spoken": True}
    except Exception as exc:
        log.exception("Speech output failed")
        raise HTTPException(503, str(exc)) from exc
    finally:
        _speak_lock.release()


@app.get("/api/history")
def history(limit: int = Query(default=300, ge=1, le=1000)):
    """Most recent N recordings, grouped by recognized text."""
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute("""
            SELECT * FROM recordings ORDER BY id DESC LIMIT ?
        """, (limit,)).fetchall()
        total = connection.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]
    recent = [as_history_row(row) for row in rows]
    by_text: dict[tuple[str, str], dict] = {}
    for entry in recent:
        key = (entry["category"], entry["text"])
        if key not in by_text:
            by_text[key] = {
                "category": entry["category"], "text": entry["text"],
                "count": 0, "recordings": [],
            }
        by_text[key]["recordings"].append(entry)
        by_text[key]["count"] += 1
    return {"total": total, "showing": len(recent),
            "groups": list(by_text.values()), "recent": recent[:5]}


def _history_path(recording_id: int) -> Path:
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        row = connection.execute("SELECT filename FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Recording not found")
    # The filename was generated by the server; prevent accidental path traversal.
    filename = row[0]
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(404, "Invalid recording file")
    file_path = RECORDINGS_DIR / filename
    if not file_path.is_file():
        raise HTTPException(404, "Recorded audio file is missing")
    return file_path


@app.get("/api/history/{recording_id}/audio")
def history_audio(recording_id: int):
    file_path = _history_path(recording_id)
    return FileResponse(file_path, media_type="audio/wav", filename=file_path.name,
                        content_disposition_type="inline")


@app.post("/api/history/{recording_id}/play")
def history_play(recording_id: int):
    return play_on_device(_history_path(recording_id))


@app.delete("/api/history/{recording_id}")
def delete_recording(recording_id: int):
    """Delete a recording from the history, with its audio file. Anything already learned
    from it stays in the personal memory (it has its own copy; Vocabulary > Forget removes it)."""
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        row = connection.execute("SELECT filename FROM recordings WHERE id = ?", (recording_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Recording not found")
        connection.execute("DELETE FROM recordings WHERE id = ?", (recording_id,))
        connection.commit()
    filename = row[0]
    if Path(filename).name == filename and filename.endswith(".wav"):
        (RECORDINGS_DIR / filename).unlink(missing_ok=True)
    return {"deleted": recording_id}


# --------------------------------------------------------------------------- V3 adaptive learning
class ConfirmRequest(BaseModel):
    text: str = Field(min_length=1, max_length=120)
    how: Literal["confirmed", "corrected", "typed"] = "confirmed"


class ExpressionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=120)


class ActiveRequest(BaseModel):
    active: bool


def history_recording(recording_id: int) -> tuple[sqlite3.Row, Path]:
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute("SELECT * FROM recordings WHERE id = ?", (recording_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Recording not found")
    filename = row["filename"]
    if Path(filename).name != filename or not filename.endswith(".wav"):
        raise HTTPException(404, "Invalid recording file")
    path = RECORDINGS_DIR / filename
    if not path.is_file():
        raise HTTPException(404, "Recorded audio file is missing")
    return row, path


@app.post("/api/history/{recording_id}/confirm")
def confirm_recording(recording_id: int, body: ConfirmRequest):
    """The ONLY way a recording becomes a labelled example (learning safeguard)."""
    row, path = history_recording(recording_id)
    with _recording_lock:
        if _processing:
            raise HTTPException(409, "Please wait for the current recording to finish processing")
    try:
        result = engine.confirm(recording_id, path, body.text, body.how,
                                json.loads(row["candidates_json"]), row["status"])
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.execute("UPDATE recordings SET confirmed_text = ?, confirmed_at = ? WHERE id = ?",
                           (result["text"], datetime.now(timezone.utc).isoformat(), recording_id))
        connection.commit()
    status_leds.learned()
    return result


@app.delete("/api/history/{recording_id}/confirm")
def unconfirm_recording(recording_id: int):
    """Undo a confirmation: the recording is removed from the personal memory."""
    history_recording(recording_id)
    example = engine.memory.history_example(recording_id)
    if example:
        engine.delete_example(example["id"])
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.execute("UPDATE recordings SET confirmed_text = NULL, confirmed_at = NULL WHERE id = ?", (recording_id,))
        connection.commit()
    return {"removed": bool(example)}


@app.get("/api/expressions")
def list_expressions(include_hidden: bool = False):
    return {"expressions": engine.memory.expressions(include_inactive=include_hidden)}


@app.post("/api/expressions")
def add_expression(body: ExpressionRequest):
    try:
        row, created = engine.add_expression(body.text)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"expression": row, "created": created}


@app.patch("/api/expressions/{expression_id}")
def set_expression_active(expression_id: int, body: ActiveRequest):
    try:
        engine.set_active(expression_id, body.active)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"active": body.active}


@app.delete("/api/expressions/{expression_id}")
def delete_expression(expression_id: int):
    try:
        return {"result": engine.delete_expression(expression_id)}
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/expressions/{expression_id}/recordings")
def expression_recordings(expression_id: int):
    if not engine.memory.expression(expression_id):
        raise HTTPException(404, "Expression not found")
    rows = engine.memory.examples(expression_id)
    for r in rows:
        r["audio_url"] = f"/api/learned/{r['id']}/audio"
    return {"recordings": rows}


def _learned_path(example_id: int) -> Path:
    try:
        return Path(engine.memory.example_audio(example_id))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/learned/{example_id}/audio")
def learned_audio(example_id: int):
    return FileResponse(_learned_path(example_id), media_type="audio/wav", content_disposition_type="inline")


@app.post("/api/learned/{example_id}/play")
def learned_play(example_id: int):
    return play_on_device(_learned_path(example_id))


def sync_history_confirmation(history_id, text):
    """Keep the history list consistent when a learned recording is relabelled or deleted."""
    if history_id is None:
        return
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        connection.execute("UPDATE recordings SET confirmed_text = ?, confirmed_at = ? WHERE id = ?",
                           (text, datetime.now(timezone.utc).isoformat() if text else None, history_id))
        connection.commit()


@app.post("/api/learned/{example_id}/relabel")
def relabel_learned(example_id: int, body: ExpressionRequest):
    history_id = engine.memory.example_history_id(example_id)
    try:
        row = engine.relabel_example(example_id, body.text)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    sync_history_confirmation(history_id, row["display"])
    return {"expression": row}


@app.delete("/api/learned/{example_id}")
def delete_learned(example_id: int):
    history_id = engine.memory.example_history_id(example_id)
    try:
        engine.delete_example(example_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    sync_history_confirmation(history_id, None)
    return {"deleted": True}


@app.get("/api/learning")
def learning_stats():
    try:
        return engine.stats()
    except Exception as exc:
        raise HTTPException(503, str(exc)) from exc



# --------------------------------------------------------------------------- settings & data resets
RESET_ACTIONS = ("learning", "history", "unconfirmed", "variants", "stats", "vocabulary", "all")


class SettingsRequest(BaseModel):
    leds_enabled: bool | None = None
    led_signals: dict | None = None
    background_learning: bool | None = None
    history_keep_days: int | None = None


class LedTestRequest(BaseModel):
    trigger: str
    signal: dict | None = None


class ResetRequest(BaseModel):
    action: Literal[RESET_ACTIONS]


def _delete_history(where: str = "1=1", args: tuple = ()) -> list[int]:
    """Delete history rows (and their audio) matching `where`. Returns the deleted ids.
    Learned recordings are unaffected: the personal memory keeps its own copy of the audio."""
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        rows = connection.execute(f"SELECT id, filename FROM recordings WHERE {where}", args).fetchall()
        connection.executemany("DELETE FROM recordings WHERE id = ?", [(r[0],) for r in rows])
        connection.commit()
    for _, filename in rows:
        if Path(filename).name == filename and filename.endswith(".wav"):
            try:
                (RECORDINGS_DIR / filename).unlink(missing_ok=True)
            except OSError:
                pass
    return [r[0] for r in rows]


def prune_history() -> int:
    """Auto-delete unconfirmed history older than the "keep history" setting."""
    days = settings.get()["history_keep_days"]
    if not days:
        return 0
    cutoff = datetime.fromtimestamp(time.time() - days * 86400, timezone.utc).isoformat()
    deleted = _delete_history("confirmed_text IS NULL AND created_at < ?", (cutoff,))
    if deleted:
        log.info("Deleted %d unconfirmed history recording(s) older than %d days", len(deleted), days)
    return len(deleted)


def _clear_confirmations(history_ids) -> None:
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        if history_ids is None:
            connection.execute("UPDATE recordings SET confirmed_text = NULL, confirmed_at = NULL")
        else:
            connection.executemany("UPDATE recordings SET confirmed_text = NULL, confirmed_at = NULL WHERE id = ?",
                                   [(h,) for h in history_ids])
        connection.commit()


def _dir_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.glob("*.wav") if f.is_file())


def storage_info() -> dict:
    with sqlite3.connect(DB_FILE, timeout=10) as connection:
        total, confirmed = connection.execute(
            "SELECT COUNT(*), COUNT(confirmed_text) FROM recordings").fetchone()
    return {"history_recordings": total, "history_confirmed": confirmed,
            "history_bytes": _dir_bytes(RECORDINGS_DIR), **engine.memory.storage()}


@app.get("/api/settings")
def get_settings():
    return {
        "settings": settings.get(),
        "leds": {
            "available": status_leds.available(),
            "pins": status_leds.PINS,
            "triggers": [{"id": k, "label": v[0], "description": v[1], "flash": v[2]}
                         for k, v in status_leds.TRIGGERS.items()],
            "patterns": [{"id": k, "label": v} for k, v in status_leds.PATTERN_LABELS.items()],
            "defaults": status_leds.DEFAULT_SIGNALS,
        },
        "keep_days_choices": device_settings.KEEP_DAYS_CHOICES,
        "storage": storage_info(),
    }


@app.put("/api/settings")
def put_settings(body: SettingsRequest):
    changes = body.model_dump(exclude_none=True)
    try:
        values = settings.update(changes)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    apply_settings(values)
    pruned = prune_history() if "history_keep_days" in changes else 0
    return {"settings": values, "pruned": pruned}


@app.post("/api/settings/defaults")
def default_settings():
    values = settings.reset()
    apply_settings(values)
    return {"settings": values}


@app.post("/api/settings/leds/test")
def test_led(body: LedTestRequest):
    try:
        status_leds.preview(body.trigger, body.signal)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"available": status_leds.available()}


@app.post("/api/settings/reset")
def reset_data(body: ResetRequest):
    """Data resets. Each keeps everything it does not name (see the Settings screen)."""
    global _last_result
    with _recording_lock:
        if _processing or _active is not None:
            raise HTTPException(409, "Wait until the current recording has finished")
    action, done = body.action, {}
    if action in ("learning", "all"):
        n, history_ids = engine.reset_learning()
        _clear_confirmations(None)
        done["forgotten_recordings"] = n
    if action == "variants":
        done["deleted_variants"] = engine.rebuild_variants()
    if action == "stats":
        done["deleted_outcomes"] = engine.memory.clear_outcomes()
    if action in ("vocabulary", "all"):
        deleted, restored, history_ids = engine.reset_vocabulary()
        _clear_confirmations(history_ids)
        done.update(deleted_expressions=deleted, restored_expressions=restored)
    if action == "unconfirmed":
        done["deleted_history"] = len(_delete_history("confirmed_text IS NULL"))
    if action in ("history", "all"):
        ids = _delete_history()
        engine.memory.detach_history(None)
        done["deleted_history"] = len(ids)
        with _recording_lock:
            _last_result = None
    if action == "all":
        cancel_all()      # waiting drafts too
        engine.memory.sweep_orphans()
        with _recording_lock:      # stray audio not referenced by any history row
            keep = {p[0].name for p in _pending.values()} | ({_active.path.name} if _active else set())
        for f in RECORDINGS_DIR.glob("*.wav"):
            if f.name not in keep:
                f.unlink(missing_ok=True)
    log.info("Data reset %s: %s", action, done)
    return {"action": action, **done, "storage": storage_info()}
