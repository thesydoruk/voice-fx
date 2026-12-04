"""Acoustic measures of one voice take: how high, how bright, how voiced.

Transynth reads them to tell a shouted original line from a spoken one (the pitch and the
brightness against the same speaker's calm lines). Nothing here knows about speakers or
decides anything: the numbers are raw, one take at a time.

Pitch is Praat's autocorrelation tracker with its path finder, 50-600 Hz. Measured on 3,087
original Fallout 4 takes of fourteen voices (2026-12-03), against the takes on which Praat's
cross-correlation and subharmonic-summation trackers agree within a semitone (982): the
median pitch is within a semitone on 88 % of them, where the hand-written YIN this replaces
had 82 %; a ceiling of 800 Hz gave 85 % (it lets a low rough voice jump an octave up).

Brightness is the measure the application's rules were set on: the energy of the first
difference over the energy, in dB, of the voiced frames at 11.025 kHz. Sibilants and breath
are left out, or they would pass for a pushed voice. The other spectral numbers describe the
same thing in the usual terms.

The pitch is most of the cost (about 30 ms of processor time for a 3 s take; Praat spreads
it over threads of its own). The first formant, jitter, shimmer, the harmonics-to-noise
ratio and the cepstral peak prominence cost several times more together and told a raised
voice from a calm one no better on 160 lines labelled by ear, so they are measured only on
request (`extended`).

Shipped game audio is level-normalized, a shout and a murmur carry the same RMS: nothing
here measures loudness.

A change to what a number means changes `ANALYZER`; the application stores it beside the
numbers and measures a take again when it differs.
"""

from __future__ import annotations

import math

import numpy as np
import parselmouth
from numpy.lib.stride_tricks import sliding_window_view
from parselmouth.praat import call
from scipy.signal import resample_poly

from .audio import decode

#: Identifies the measures below; stored with them by the caller.
ANALYZER = "praat-ac-1"

#: Everything is measured at this rate; other input is resampled to it first.
RATE = 22050
PITCH_FLOOR, PITCH_CEILING = 50.0, 600.0
PITCH_STEP = 0.01
#: Frames of the brightness measure, at half of `RATE`.
FRAME_SEC, HOP_SEC = 0.04, 0.02
#: Frame RMS below this is silence (500 on a 16-bit scale).
SILENCE_RMS = 500 / 32768
MIN_ACTIVE_FRAMES = 5
MIN_VOICED_FRAMES = 3


def _clean(value: float, digits: int) -> float | None:
    return round(float(value), digits) if value is not None and math.isfinite(value) else None


def _voiced_mask(centres: np.ndarray, f0: np.ndarray, first: float) -> np.ndarray:
    """Is the pitch frame nearest to each time voiced."""
    index = np.rint((centres - first) / PITCH_STEP).astype(int)
    inside = (index >= 0) & (index < len(f0))
    return inside & (f0[np.clip(index, 0, len(f0) - 1)] > 0)


def _brightness(samples: np.ndarray, f0: np.ndarray, first: float) -> tuple[float, int, int] | None:
    """(dB, voiced frames, active frames), or None for a take too short to frame."""
    half = samples[: len(samples) // 2 * 2].reshape(-1, 2).mean(axis=1)
    rate = RATE / 2
    size, hop = int(rate * FRAME_SEC), int(rate * HOP_SEC)
    if len(half) < size:
        return None
    frames = sliding_window_view(half, size)[::hop]
    energy = (frames[:, 1:] ** 2).sum(axis=1)
    difference = ((frames[:, 1:] - frames[:, :-1]) ** 2).sum(axis=1)
    active = np.sqrt(energy / size) >= SILENCE_RMS
    centres = (np.arange(len(frames)) * hop + size / 2) / rate
    voiced = active & _voiced_mask(centres, f0, first)
    if voiced.sum() < MIN_VOICED_FRAMES or energy[voiced].sum() <= 0 or difference[voiced].sum() <= 0:
        return None
    return 10 * math.log10(difference[voiced].sum() / energy[voiced].sum()), int(voiced.sum()), int(active.sum())


def _spectral_balance(samples: np.ndarray, f0: np.ndarray, first: float) -> dict[str, float | None]:
    """The long-term spectrum of the voiced frames, as the ratios effort is usually read from."""
    size, hop = int(RATE * FRAME_SEC), int(RATE * PITCH_STEP)
    if len(samples) < size:
        return {}
    frames = sliding_window_view(samples, size)[::hop]
    keep = _voiced_mask((np.arange(len(frames)) * hop + size / 2) / RATE, f0, first)
    if keep.sum() < MIN_VOICED_FRAMES:
        return {}
    power = (np.abs(np.fft.rfft(frames[keep] * np.hanning(size), axis=1)) ** 2).mean(axis=0) + 1e-18
    freq = np.fft.rfftfreq(size, 1 / RATE)

    def band(low: float, high: float) -> np.ndarray:
        return power[(freq >= low) & (freq < high)]

    fit = (freq >= 100) & (freq < 5000)
    slope = np.polyfit(np.log2(freq[fit]), 10 * np.log10(power[fit]), 1)[0]
    return {
        # Energy of 1-5 kHz over 50 Hz-1 kHz.
        "alpha_db": _clean(10 * math.log10(band(1000, 5000).sum() / band(50, 1000).sum()), 3),
        # Strongest peak below 2 kHz over the strongest of 2-5 kHz.
        "hammarberg_db": _clean(10 * math.log10(band(0, 2000).max() / band(2000, 5000).max()), 3),
        "slope_db_oct": _clean(slope, 3),
        "centroid_hz": _clean((freq * power).sum() / power.sum(), 1),
    }


def _extended(sound: parselmouth.Sound, pitch: parselmouth.Pitch) -> dict[str, float | None]:
    """First formant and voice quality: slow, so only on request."""
    f0 = pitch.selected_array["frequency"]
    formants = sound.to_formant_burg(time_step=PITCH_STEP, max_number_of_formants=5, maximum_formant=5250)
    first = np.array([formants.get_value_at_time(1, t) for t in pitch.xs()[f0 > 0]])
    first = first[np.isfinite(first)]
    try:
        points = call([sound, pitch], "To PointProcess (cc)")
        jitter = call(points, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        shimmer = call([sound, points], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    except parselmouth.PraatError:
        jitter = shimmer = None
    harmonicity = sound.to_harmonicity_cc(time_step=PITCH_STEP, minimum_pitch=PITCH_FLOOR).values[0]
    harmonicity = harmonicity[harmonicity > -100]
    cepstrogram = call(sound, "To PowerCepstrogram", 60, 0.002, 5000, 50)
    cpps = call(cepstrogram, "Get CPPS", "no", 0.02, 0.0005, 60, 330, 0.05, "Parabolic", 0.001, 0.05, "Straight", "Robust")
    return {
        "f1_hz": _clean(np.median(first), 1) if len(first) >= MIN_VOICED_FRAMES else None,
        "jitter": _clean(jitter, 5),
        "shimmer": _clean(shimmer, 5),
        "hnr_db": _clean(harmonicity.mean(), 3) if len(harmonicity) else None,
        "cpps_db": _clean(cpps, 3),
    }


def analyze(samples: np.ndarray, rate: int, extended: bool = False) -> dict[str, float | None] | None:
    """The measures of a take, or None when it holds too little voiced speech to say."""
    samples = np.asarray(samples, dtype=np.float64)
    if rate != RATE:
        divisor = math.gcd(RATE, rate)
        samples = resample_poly(samples, RATE // divisor, rate // divisor)
    sound = parselmouth.Sound(samples, sampling_frequency=RATE)
    try:
        pitch = sound.to_pitch_ac(time_step=PITCH_STEP, pitch_floor=PITCH_FLOOR, pitch_ceiling=PITCH_CEILING)
    except parselmouth.PraatError:  # shorter than the three periods of the floor Praat needs
        return None
    f0 = pitch.selected_array["frequency"]
    voiced_hz = f0[f0 > 0]
    times = pitch.xs()
    brightness = _brightness(samples, f0, times[0]) if len(voiced_hz) >= MIN_VOICED_FRAMES else None
    if brightness is None or brightness[2] < MIN_ACTIVE_FRAMES:
        return None
    brightness_db, voiced_frames, active_frames = brightness

    features: dict[str, float | None] = {
        "f0_median_hz": _clean(np.median(voiced_hz), 2),
        "f0_p10_hz": _clean(np.percentile(voiced_hz, 10), 2),
        "f0_p90_hz": _clean(np.percentile(voiced_hz, 90), 2),
        "f0_sd_st": _clean(np.std(12 * np.log2(voiced_hz)), 3),
        "voiced_ratio": _clean(voiced_frames / active_frames, 4),
        "voiced_sec": _clean(len(voiced_hz) * PITCH_STEP, 2),
        "brightness_db": _clean(brightness_db, 3),
        **_spectral_balance(samples, f0, times[0]),
    }

    intensity = sound.to_intensity(minimum_pitch=PITCH_FLOOR, time_step=PITCH_STEP).values[0]
    features["intensity_sd_db"] = _clean(np.std(intensity[intensity > intensity.max() - 30]), 3)

    if extended:
        features.update(_extended(sound, pitch))
    return features


def analyze_bytes(data: bytes, extended: bool = False) -> dict:
    """The reply of `POST /v1/measure-take` for an uploaded file; a plain function, so it runs in a worker process."""
    # A take of a few samples is a take with nothing to measure, not a bad request: the
    # caller remembers the empty answer and does not send the take again.
    wave, rate = decode(data, min_sec=0)
    return {
        "analyzer": ANALYZER,
        "sample_rate": rate,
        "duration_sec": round(len(wave) / rate, 3),
        "features": analyze(wave, rate, extended) if wave.size else None,
    }
