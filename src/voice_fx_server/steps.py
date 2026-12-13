"""Processing steps an effect is built from, and the chain that runs them.

An effect is a list of steps, each ``{"type": <name>, <param>: <value>, ...}``; a missing
parameter takes its default. Transynth owns the presets (``src/voice/designed/voiceEffect.ts``)
and sends the whole list, so retuning a preset needs no change here.

Every step keeps the number of samples. After the last step the loudness (RMS) of the input
is restored and peaks are kept under full scale. Steps that use noise draw it from a fixed
seed, so the same input and chain always give the same output.

The pitch and vocal-tract work is Praat's ("Change gender", LPC); the rest is filters,
delays and sums.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import parselmouth
from parselmouth.praat import call
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from . import filters
from .filters import shelf_sos  # noqa: F401 - re-exported for callers of the old place

#: The pitch search range Praat is given (Hz).
PITCH_FLOOR, PITCH_CEILING = 60.0, 500.0
#: At or below this a level means "off".
OFF_DB = -60.0
MAX_STEPS = 24


@dataclass(frozen=True)
class Param:
    default: float
    low: float
    high: float


#: name -> parameter -> default and allowed range. ``shelf.kind`` is the one text parameter.
STEPS: dict[str, dict[str, Param]] = {
    # Praat "Change gender": formant scale (below 1 = longer vocal tract), scale of the pitch
    # median, scale of the pitch range (0 = monotone), and a layer an octave below (dB).
    "voice": {"formant": Param(1.0, 0.5, 1.5), "pitch": Param(1.0, 0.5, 1.5), "range": Param(1.0, 0.0, 2.0),
              "sub_db": Param(-120.0, -120.0, 0.0)},
    # Noise shaped by the voice's own spectral envelope (LPC): the same words, whispered.
    # ``level_db`` is the whisper against the input's loudness, ``dry`` scales the voice kept.
    "whisper": {"level_db": Param(-12.0, -60.0, 12.0), "dry": Param(1.0, 0.0, 1.0)},
    # Two copies a few cents above and below, a little late: one throat becomes several.
    "double": {"cents": Param(12.0, 0.0, 100.0), "delay_ms": Param(18.0, 0.0, 80.0), "level_db": Param(-6.0, -60.0, 6.0)},
    # Ring modulation: the metallic, inhuman buzz of a speaker grille.
    "ring": {"freq": Param(50.0, 1.0, 2000.0), "mix": Param(0.5, 0.0, 1.0)},
    # Feedback comb: a short resonating tube or a metal body.
    "comb": {"delay_ms": Param(4.0, 0.3, 50.0), "feedback": Param(0.6, 0.0, 0.95), "mix": Param(0.5, 0.0, 1.0)},
    # Fewer bits and a lower sample rate (sample and hold): a cheap digital voice.
    "crush": {"bits": Param(8.0, 2.0, 16.0), "rate": Param(8000.0, 1000.0, 48000.0)},
    # Butterworth high-pass at ``low_hz`` and low-pass at ``high_hz``; 0 leaves that side open.
    "band": {"low_hz": Param(0.0, 0.0, 8000.0), "high_hz": Param(0.0, 0.0, 20000.0), "order": Param(4.0, 1.0, 8.0)},
    # An RBJ shelf; ``kind`` is "low" or "high".
    "shelf": {"freq": Param(1000.0, 20.0, 16000.0), "gain_db": Param(0.0, -24.0, 24.0)},
    # An RBJ peak: ``gain_db`` around ``freq``, narrower as ``q`` grows.
    "peak": {"freq": Param(1000.0, 20.0, 16000.0), "gain_db": Param(0.0, -24.0, 24.0), "q": Param(1.0, 0.1, 10.0)},
    # Copies of the voice on delays that sway (``rate_hz``, ``depth_ms`` around ``delay_ms``),
    # each voice at its own phase: one speaker becomes a slightly smeared crowd.
    "chorus": {"voices": Param(2.0, 1.0, 6.0), "delay_ms": Param(7.0, 1.0, 40.0), "depth_ms": Param(2.0, 0.0, 10.0),
               "rate_hz": Param(0.8, 0.05, 8.0), "mix": Param(0.5, 0.0, 1.0)},
    # Soft saturation (tanh) of the peak-normalised signal; near 0 is clean.
    "drive": {"amount": Param(1.2, 0.01, 8.0)},
    # A plain compressor on the peak-normalised signal.
    "compress": {"threshold_db": Param(-20.0, -60.0, 0.0), "ratio": Param(4.0, 1.0, 20.0), "ms": Param(20.0, 1.0, 500.0)},
    # White noise against the input's loudness (hiss of a radio set).
    "noise": {"level_db": Param(-40.0, -90.0, 0.0)},
    # Repeats ``delay_ms`` apart, each ``feedback`` times the one before.
    "echo": {"delay_ms": Param(250.0, 10.0, 1500.0), "feedback": Param(0.35, 0.0, 0.9), "mix": Param(0.3, 0.0, 1.0)},
    # A synthetic room: decaying noise as the impulse response; ``seconds`` is the RT60,
    # ``damping`` makes the highs die sooner.
    "reverb": {"seconds": Param(1.2, 0.1, 8.0), "damping": Param(0.5, 0.0, 1.0), "mix": Param(0.25, 0.0, 1.0),
               "predelay_ms": Param(10.0, 0.0, 200.0)},
}
SHELF_KINDS = ("low", "high")


def check_chain(chain: object) -> list[dict]:
    """The chain with every default filled in; ``ValueError`` names what is wrong."""
    if not isinstance(chain, list) or not chain:
        raise ValueError("chain must be a non-empty list of steps")
    if len(chain) > MAX_STEPS:
        raise ValueError(f"chain has {len(chain)} steps; at most {MAX_STEPS}")
    out = []
    for index, step in enumerate(chain):
        if not isinstance(step, dict) or step.get("type") not in STEPS:
            raise ValueError(f"step {index}: type must be one of {sorted(STEPS)}")
        name = step["type"]
        params = STEPS[name]
        unknown = set(step) - set(params) - {"type"} - ({"kind"} if name == "shelf" else set())
        if unknown:
            raise ValueError(f"step {index} ({name}): unknown parameter {sorted(unknown)}")
        filled: dict = {"type": name}
        for key, spec in params.items():
            value = step.get(key, spec.default)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise ValueError(f"step {index} ({name}): {key} must be a number")
            if not spec.low <= value <= spec.high:
                raise ValueError(f"step {index} ({name}): {key} must be within {spec.low}-{spec.high}")
            filled[key] = float(value)
        if name == "shelf":
            kind = step.get("kind", "low")
            if kind not in SHELF_KINDS:
                raise ValueError(f"step {index} (shelf): kind must be one of {SHELF_KINDS}")
            filled["kind"] = kind
        out.append(filled)
    return out


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) if x.size else 0.0


def _fit(values: np.ndarray, length: int) -> np.ndarray:
    return values[:length] if len(values) >= length else np.pad(values, (0, length - len(values)))


def _delay(x: np.ndarray, samples: int) -> np.ndarray:
    return np.concatenate([np.zeros(samples), x[: len(x) - samples]]) if samples > 0 else x


def _median_pitch(sound: parselmouth.Sound) -> float:
    track = sound.to_pitch(pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    median = call(track, "Get quantile", 0, 0, 0.5, "Hertz")
    return median if median == median and median > 0 else 0.0  # NaN for no voice


def _change_gender(sound: parselmouth.Sound, formant: float, pitch_hz: float, pitch_range: float, length: int) -> np.ndarray:
    changed = call(sound, "Change gender", PITCH_FLOOR, PITCH_CEILING, formant, pitch_hz, pitch_range, 1.0)
    return _fit(changed.values[0], length)


def _voice(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    sound = parselmouth.Sound(x, sampling_frequency=rate)
    median = _median_pitch(sound)
    target = median * p["pitch"] if median else 0.0
    out = _change_gender(sound, p["formant"], target, p["range"], len(x))
    if median and p["sub_db"] > OFF_DB:
        low = max(target / 2, PITCH_FLOOR * 0.75)
        out = out + _change_gender(sound, p["formant"], low, p["range"], len(x)) * 10 ** (p["sub_db"] / 20)
    return out


def _whisper(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    sound = parselmouth.Sound(x, sampling_frequency=rate)
    order = min(48, int(2 + rate / 1000))
    lpc = call(sound, "To LPC (burg)", order, 0.025, 0.005, 50.0)
    noise = parselmouth.Sound(np.random.default_rng(3).normal(0.0, 0.1, len(x)), sampling_frequency=rate)
    whispered = _fit(call([noise, lpc], "Filter", "yes").values[0], len(x))
    # The LPC is taken with pre-emphasis: undo the tilt it leaves on the noise.
    whispered = lfilter([1.0], [1.0, -math.exp(-2 * math.pi * 50.0 / rate)], whispered)
    level = _rms(whispered)
    if level <= 0:
        return x * p["dry"]
    return x * p["dry"] + whispered * (_rms(x) / level) * 10 ** (p["level_db"] / 20)


def _double(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    sound = parselmouth.Sound(x, sampling_frequency=rate)
    median = _median_pitch(sound)
    gain = 10 ** (p["level_db"] / 20)
    out = x.copy()
    for sign, late in ((1, 1.0), (-1, 1.6)):
        copy = _change_gender(sound, 1.0, median * 2 ** (sign * p["cents"] / 1200), 1.0, len(x)) if median else x
        out = out + _delay(copy, int(rate * p["delay_ms"] * late / 1000)) * gain
    return out


def _ring(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    carrier = np.sin(2 * np.pi * p["freq"] * np.arange(len(x)) / rate)
    return x * ((1 - p["mix"]) + p["mix"] * carrier)


def _comb(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    lag = max(1, round(rate * p["delay_ms"] / 1000))
    a = np.zeros(lag + 1)
    a[0], a[lag] = 1.0, -p["feedback"]
    wet = lfilter([1.0 - p["feedback"]], a, x)
    return (1 - p["mix"]) * x + p["mix"] * wet


def _crush(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["rate"] < rate:
        held = np.floor(np.arange(len(x)) * p["rate"] / rate) * rate / p["rate"]
        x = x[np.minimum(np.round(held).astype(int), len(x) - 1)]
    peak = float(np.max(np.abs(x))) or 1.0
    levels = 2 ** (p["bits"] - 1)
    return np.round(x / peak * levels) / levels * peak


def _chorus(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    voices = int(round(p["voices"]))
    n = np.arange(len(x))
    wet = np.zeros(len(x))
    for k in range(voices):
        phase = 2 * np.pi * k / voices
        lag = rate / 1000 * (p["delay_ms"] + p["depth_ms"] * np.sin(2 * np.pi * p["rate_hz"] * n / rate + phase))
        wet += np.interp(n - lag, n, x, left=0.0, right=0.0)
    return (1 - p["mix"]) * x + p["mix"] * wet / voices


def _drive(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    peak = float(np.max(np.abs(x))) or 1.0
    return np.tanh(x / peak * p["amount"]) / math.tanh(p["amount"])


def _compress(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    peak = float(np.max(np.abs(x))) or 1.0
    x = x / peak
    pole = math.exp(-1.0 / (rate * p["ms"] / 1000))
    envelope = np.sqrt(np.maximum(lfilter([1 - pole], [1, -pole], x**2), 1e-12))
    threshold = 10 ** (p["threshold_db"] / 20)
    over = np.maximum(envelope / threshold, 1.0)
    return x * over ** (1 / p["ratio"] - 1)


def _noise(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["level_db"] <= -90:
        return x
    return x + hiss(len(x)) * _rms(x) * 10 ** (p["level_db"] / 20)


def _echo(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    lag = round(rate * p["delay_ms"] / 1000)
    repeats = 1 if p["feedback"] <= 0 else max(1, min(40, int(math.log(1e-3) / math.log(p["feedback"])) + 1))
    impulse = np.zeros(lag * repeats + 1)
    for k in range(1, repeats + 1):
        impulse[lag * k] = p["feedback"] ** (k - 1)
    return x + p["mix"] * _fit(fftconvolve(x, impulse), len(x))


#: The longest impulse response of the room, in seconds.
REVERB_MAX_SEC = 6.0


def reverb_length(rate: int, seconds: float) -> int:
    return int(rate * min(seconds * 1.2, REVERB_MAX_SEC))


def reverb_bed(rate: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """The room's noise before it decays, as its lows and its highs. A shorter bed is the
    beginning of a longer one: the noise comes from one seed and the split filter is causal."""
    noise = np.random.default_rng(7).normal(0.0, 1.0, length)
    split = butter(2, min(2000.0, rate * 0.4), "lowpass", fs=rate, output="sos")
    lows = sosfilt(split, noise)
    return lows, noise - lows


def hiss(length: int) -> np.ndarray:
    """The white noise of the ``noise`` step at unit level."""
    return np.random.default_rng(11).normal(0.0, 1.0, length)


def _reverb(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    length = reverb_length(rate, p["seconds"])
    t = np.arange(length) / rate
    lows, highs = reverb_bed(rate, length)
    high_seconds = p["seconds"] * (1 - 0.85 * p["damping"])
    impulse = lows * np.exp(-6.9 * t / p["seconds"]) + highs * np.exp(-6.9 * t / max(high_seconds, 0.02))
    impulse = np.concatenate([np.zeros(int(rate * p["predelay_ms"] / 1000)), impulse])
    wet = _fit(fftconvolve(x, impulse), len(x))
    level = _rms(wet)
    if level <= 0:
        return x
    return (1 - p["mix"]) * x + p["mix"] * wet * (_rms(x) / level)


RUNNERS: dict[str, Callable[[np.ndarray, int, dict], np.ndarray]] = {
    "voice": _voice, "whisper": _whisper, "double": _double, "ring": _ring, "comb": _comb, "crush": _crush,
    "band": filters.band, "shelf": filters.shelf, "peak": filters.peak, "chorus": _chorus, "drive": _drive, "compress": _compress, "noise": _noise, "echo": _echo,
    "reverb": _reverb,
}


#: The steps a video card can do in place of the processor (``cardsteps``), in the order a
#: chain must have them at its end to be split.
TAIL = ("chorus", "echo", "reverb", "noise")
#: Peaks are kept under this after the loudness is restored.
CEILING = 0.98


def split_tail(chain: list[dict]) -> tuple[list[dict], list[dict]]:
    """The chain as its head and the longest ending made of ``TAIL`` steps in ``TAIL`` order,
    each once at most. The fitter's chains always end this way."""
    cut, allowed = len(chain), len(TAIL)
    while cut > 0 and chain[cut - 1]["type"] in TAIL[:allowed]:
        allowed = TAIL.index(chain[cut - 1]["type"])
        cut -= 1
    return chain[:cut], chain[cut:]


def run_steps(samples: np.ndarray, rate: int, chain: list[dict]) -> np.ndarray:
    """The steps alone, without the closing loudness match of :func:`run_chain`."""
    samples = np.asarray(samples, dtype=np.float64)
    out = samples
    for step in chain:
        out = _fit(np.asarray(RUNNERS[step["type"]](out, rate, step), dtype=np.float64), len(samples))
    return out


def run_chain(samples: np.ndarray, rate: int, chain: list[dict]) -> np.ndarray:
    """The chain (as :func:`check_chain` returns it) over mono float samples; same length out."""
    samples = np.asarray(samples, dtype=np.float64)
    rms_in = _rms(samples)
    if rms_in <= 0:
        return samples.copy()
    out = run_steps(samples, rate, chain)
    rms_out = _rms(out) or 1.0
    out = out * (rms_in / rms_out)
    peak = float(np.max(np.abs(out)))
    return out / peak * CEILING if peak > CEILING else out
