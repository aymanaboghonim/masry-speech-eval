"""Audio I/O helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def save_wav(path: str | Path, wav: np.ndarray, sample_rate: int) -> float:
    """Write a mono float waveform as 16-bit PCM WAV. Returns duration in seconds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    if wav.ndim != 1:
        raise ValueError(f"expected mono waveform, got shape {wav.shape}")
    sf.write(path, wav, sample_rate, subtype="PCM_16")
    return len(wav) / sample_rate


def crop_wav(src: str | Path, dst: str | Path, max_seconds: float) -> float:
    """Copy the first ``max_seconds`` of ``src`` to ``dst``. Returns resulting duration."""
    data, sr = sf.read(src, always_2d=False)
    n = min(len(data), int(round(max_seconds * sr)))
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, data[:n], sr)
    return n / sr


def wav_stats(wav: np.ndarray) -> dict:
    """Cheap sanity statistics used to flag broken output (silence, clipping, NaNs)."""
    wav = np.asarray(wav, dtype=np.float32).squeeze()
    finite = bool(np.isfinite(wav).all())
    absw = np.abs(wav[np.isfinite(wav)]) if wav.size else np.zeros(1)
    return {
        "finite": finite,
        "peak": float(absw.max()) if absw.size else 0.0,
        "rms": float(np.sqrt(np.mean(absw**2))) if absw.size else 0.0,
        "clipped_fraction": float(np.mean(absw >= 0.999)) if absw.size else 0.0,
    }
