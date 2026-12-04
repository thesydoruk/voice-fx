"""Reading an uploaded recording."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

MIN_AUDIO_SEC = 0.05
MAX_AUDIO_SEC = 300.0


def decode(data: bytes, min_sec: float = MIN_AUDIO_SEC) -> tuple[np.ndarray, int]:
    """Mono float64 at the file's own rate; channels are averaged."""
    if not data:
        raise ValueError("empty audio")
    try:
        with sf.SoundFile(io.BytesIO(data)) as handle:
            rate = handle.samplerate
            wave = handle.read(dtype="float64", always_2d=True).mean(axis=1)
    except Exception as exc:  # soundfile raises its own LibsndfileError
        raise ValueError(f"cannot decode audio: {exc}") from exc
    seconds = len(wave) / rate
    if wave.size == 0 and min_sec > 0:
        raise ValueError("audio has no samples")
    if not min_sec <= seconds <= MAX_AUDIO_SEC:
        raise ValueError(f"audio is {seconds:.2f} s; allowed {min_sec}-{MAX_AUDIO_SEC} s")
    return wave, rate
