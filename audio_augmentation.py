"""Conservative, reproducible audio augmentation for ClefTalk's personal speech memory.

Pure numpy/scipy (no librosa) so it runs on the Raspberry Pi. Every variant is fully
described by a small JSON "recipe" (kind + parameters + noise seed), so the Pi stores
recipes, not extra WAV files, and can regenerate a variant whenever the embedding model
changes.

Ranges are deliberately mild: the goal is to simulate a different day, room, microphone
distance or background - not a different speaker or a different word.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt

SR = 16000
N_FFT, HOP = 512, 128


# ---------------------------------------------------------------- primitives
def _window():
    return np.hanning(N_FFT + 1)[:-1]


def _stft(x):
    pad = N_FFT // 2
    x = np.pad(x, (pad, pad), mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(x[idx] * _window(), axis=1)


def _istft(spec, length):
    win = _window()
    frames = np.fft.irfft(spec, n=N_FFT, axis=1) * win
    total = N_FFT + HOP * (len(frames) - 1)
    out = np.zeros(total)
    norm = np.zeros(total)
    for i, frame in enumerate(frames):
        out[i * HOP:i * HOP + N_FFT] += frame
        norm[i * HOP:i * HOP + N_FFT] += win ** 2
    out = (out / np.maximum(norm, 1e-8))[N_FFT // 2:]
    return _fit(out, length)


def _fit(x, length):
    return x[:length] if len(x) >= length else np.pad(x, (0, length - len(x)))


def time_stretch(x, rate):
    """Phase-vocoder tempo change without pitch change. rate > 1 is faster."""
    if not 0.5 <= rate <= 2.0:
        raise ValueError("time-stretch rate out of range")
    spec = _stft(x)
    bins = spec.shape[1]
    expected = 2 * np.pi * HOP * np.arange(bins) / N_FFT
    spec = np.vstack([spec, np.zeros((1, bins))])
    steps = np.arange(0, len(spec) - 1, rate)
    steps = steps[steps < len(spec) - 1]      # float arange can overshoot its stop by rounding
    phase = np.angle(spec[0])
    out = np.empty((len(steps), bins), dtype=complex)
    for t, step in enumerate(steps):
        i = int(step)
        frac = step - i
        mag = (1 - frac) * np.abs(spec[i]) + frac * np.abs(spec[i + 1])
        out[t] = mag * np.exp(1j * phase)
        delta = np.angle(spec[i + 1]) - np.angle(spec[i]) - expected
        delta -= 2 * np.pi * np.round(delta / (2 * np.pi))
        phase = phase + expected + delta
    return _istft(out, int(round(len(x) / rate)))


def _resample(x, ratio):
    f = Fraction(ratio).limit_denominator(64)
    return resample_poly(x, f.numerator, f.denominator)


def speed(x, rate):
    """Kaldi-style speed perturbation: tempo and pitch change together."""
    return _resample(x, 1 / rate)


def pitch_shift(x, semitones):
    factor = 2 ** (semitones / 12)
    stretched = time_stretch(x, 1 / factor)
    return _fit(_resample(stretched, len(x) / len(stretched)), len(x))


def colored_noise(n, color, rng):
    white = rng.standard_normal(n)
    if color == "white":
        return white
    spectrum = np.fft.rfft(white)
    f = np.arange(len(spectrum), dtype=float)
    f[0] = 1.0
    spectrum /= f ** (0.5 if color == "pink" else 1.0)
    return np.fft.irfft(spectrum, n=n)


def add_noise(x, snr_db, color, rng):
    noise = colored_noise(len(x), color, rng)
    rms_x = math.sqrt(float(np.mean(x * x)) + 1e-12)
    rms_n = math.sqrt(float(np.mean(noise * noise)) + 1e-12)
    return x + noise * (rms_x / rms_n) * 10 ** (-snr_db / 20)


def filtered(x, low_hz=None, high_hz=None):
    if low_hz and high_hz:
        sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=SR, output="sos")
    elif high_hz:
        sos = butter(4, high_hz, btype="lowpass", fs=SR, output="sos")
    else:
        sos = butter(2, low_hz, btype="highpass", fs=SR, output="sos")
    return sosfilt(sos, x)


def reverb(x, rt60, wet, rng):
    n = max(1, int(rt60 * SR))
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir[0] = 0.0
    ir /= np.linalg.norm(ir) + 1e-12
    tail = fftconvolve(x, ir)[:len(x)]
    return (1 - wet) * x + wet * tail * (np.linalg.norm(x) / (np.linalg.norm(tail) + 1e-12))


# ---------------------------------------------------------------- recipes
def apply(x, recipe):
    """Regenerate one variant exactly from its recipe."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(recipe.get("seed", 0))
    y = x
    for step in recipe["steps"]:
        op = step["op"]
        if op == "speed":
            y = speed(y, step["rate"])
        elif op == "tempo":
            y = time_stretch(y, step["rate"])
        elif op == "pitch":
            y = pitch_shift(y, step["semitones"])
        elif op == "noise":
            y = add_noise(y, step["snr_db"], step["color"], rng)
        elif op == "filter":
            y = filtered(y, step.get("low_hz"), step.get("high_hz"))
        elif op == "reverb":
            y = reverb(y, step["rt60"], step["wet"], rng)
        elif op == "gain":
            y = y * 10 ** (step["db"] / 20)
        else:
            raise ValueError(f"Unknown augmentation op: {op}")
    if not np.isfinite(y).all() or len(y) < 2720:
        raise ValueError("Augmented audio is invalid")
    peak = float(np.max(np.abs(y)))
    if peak < 1e-6:
        raise ValueError("Augmented audio is silent")
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


def recipes(seed, count=8):
    """Mild, varied recipes for one confirmed recording (deterministic for a seed)."""
    rng = np.random.default_rng(seed)
    u = lambda a, b: round(float(rng.uniform(a, b)), 3)
    sign = lambda: 1 if rng.random() < 0.5 else -1
    s = lambda: int(rng.integers(0, 2**31 - 1))
    plans = [
        dict(kind="speed_slow", steps=[dict(op="speed", rate=u(0.90, 0.95))]),
        dict(kind="speed_fast", steps=[dict(op="speed", rate=u(1.05, 1.10))]),
        dict(kind="pitch_up", steps=[dict(op="pitch", semitones=u(0.8, 1.8))]),
        dict(kind="pitch_down", steps=[dict(op="pitch", semitones=-u(0.8, 1.8))]),
        dict(kind="noise", steps=[dict(op="noise", snr_db=u(15, 25), color=str(rng.choice(["white", "pink", "brown"]))),
                                  dict(op="gain", db=u(-6, 6))]),
        dict(kind="muffled", steps=[dict(op="filter", high_hz=u(3000, 5000)), dict(op="gain", db=u(-4, 4))]),
        dict(kind="room", steps=[dict(op="reverb", rt60=u(0.15, 0.35), wet=u(0.15, 0.35))]),
        dict(kind="combined", steps=[dict(op="tempo", rate=u(0.92, 1.08)),
                                     dict(op="pitch", semitones=sign() * u(0.4, 1.0)),
                                     dict(op="noise", snr_db=u(18, 28), color="pink"),
                                     dict(op="filter", high_hz=u(3500, 6000))]),
    ]
    out = []
    for plan in plans[:count]:
        plan["seed"] = s()
        out.append(plan)
    return out


def augment(x, seed, count=8):
    """Yield (recipe, audio) pairs. Invalid variants are skipped, never raised."""
    for recipe in recipes(seed, count):
        try:
            yield recipe, apply(x, recipe)
        except ValueError:
            continue


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    import soundfile as sf

    p = argparse.ArgumentParser(description="Write augmented variants of one recording for listening checks")
    p.add_argument("audio")
    p.add_argument("--out", default="augmented_preview")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    from speech_recognizer import load_audio
    x = load_audio(a.audio)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for recipe, y in augment(x, a.seed):
        sf.write(out / f"{recipe['kind']}.wav", y, SR, subtype="PCM_16")
        print(recipe["kind"], json.dumps(recipe["steps"]))
    print("Saved to", out.resolve())
