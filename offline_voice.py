"""Offline Piper synthesis and Raspberry Pi ALSA playback."""
import asyncio
import hashlib
import os
import sys
import tempfile
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

router = APIRouter()
ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'transaltor' / 'en_US-lessac-medium.onnx'
CONFIG = MODEL.with_suffix('.onnx.json')
CACHE = ROOT / 'transaltor' / 'cache'
LOCK = asyncio.Lock()

class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)

async def run(*args, timeout=60):
    try:
        p = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    except OSError as e:
        raise HTTPException(503, f'Cannot start audio program: {e}') from e
    try:
        _, err = await asyncio.wait_for(p.communicate(), timeout)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        if p.returncode is None:
            p.kill()
        await p.communicate()
        raise
    if p.returncode:
        raise HTTPException(503, 'Audio operation failed: ' + err.decode(errors='replace')[-500:])

@router.post('/api/speak')
async def speak(request: SpeechRequest):
    text = request.text.strip()
    if not text:
        raise HTTPException(422, 'No text to speak.')
    if not MODEL.is_file() or not CONFIG.is_file():
        raise HTTPException(503, 'Missing Piper ONNX model or ONNX JSON configuration in transaltor/.')
    async with LOCK:
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256((str(MODEL.stat().st_mtime_ns) + ':' + str(CONFIG.stat().st_mtime_ns) + ':' + text).encode()).hexdigest()
            wav = CACHE / (key + '.wav')
            if not wav.is_file():
                with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
                    out = Path(tmp) / 'voice.wav'
                    await run(sys.executable, '-m', 'piper', '-m', str(MODEL), '-f', str(out), '--', text)
                    if not out.is_file() or out.stat().st_size <= 44:
                        raise HTTPException(503, 'Piper produced no audio.')
                    out.replace(wav)
            await run('aplay', '-q', '-D', os.getenv('CLEFTALK_ALSA_DEVICE', 'default'), str(wav), timeout=60)
        except asyncio.TimeoutError:
            raise HTTPException(504, 'Speech operation timed out.')
        except OSError as e:
            raise HTTPException(503, f'Audio storage error: {e}') from e
    return {'played': True}
