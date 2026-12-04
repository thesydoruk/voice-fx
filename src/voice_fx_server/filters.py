"""The filter steps: Butterworth band, RBJ shelf and RBJ peak (one biquad each)."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import butter, sosfilt


def band(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    nyquist = rate / 2
    low = p["low_hz"] if 0 < p["low_hz"] < nyquist else 0.0
    high = p["high_hz"] if 0 < p["high_hz"] < nyquist * 0.98 else 0.0
    order = int(round(p["order"]))
    if low and high and low < high:
        return sosfilt(butter(order, [low, high], "bandpass", fs=rate, output="sos"), x)
    if low:
        x = sosfilt(butter(order, low, "highpass", fs=rate, output="sos"), x)
    if high:
        x = sosfilt(butter(order, high, "lowpass", fs=rate, output="sos"), x)
    return x


def _section(b: list[float], den: list[float]) -> np.ndarray:
    return np.array([[b[0] / den[0], b[1] / den[0], b[2] / den[0], 1.0, den[1] / den[0], den[2] / den[0]]])


def shelf_sos(kind: str, freq: float, gain_db: float, rate: int) -> np.ndarray:
    """An RBJ shelving biquad as one second-order section."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    alpha = math.sin(w) / 2 * math.sqrt(2)
    cos = math.cos(w)
    root = 2 * math.sqrt(a) * alpha
    if kind == "low":
        b = [a * ((a + 1) - (a - 1) * cos + root), 2 * a * ((a - 1) - (a + 1) * cos), a * ((a + 1) - (a - 1) * cos - root)]
        den = [(a + 1) + (a - 1) * cos + root, -2 * ((a - 1) + (a + 1) * cos), (a + 1) + (a - 1) * cos - root]
    else:
        b = [a * ((a + 1) + (a - 1) * cos + root), -2 * a * ((a - 1) + (a + 1) * cos), a * ((a + 1) + (a - 1) * cos - root)]
        den = [(a + 1) - (a - 1) * cos + root, 2 * ((a - 1) - (a + 1) * cos), (a + 1) - (a - 1) * cos - root]
    return _section(b, den)


def peak_sos(freq: float, gain_db: float, q: float, rate: int) -> np.ndarray:
    """An RBJ peaking biquad: ``gain_db`` at ``freq``, bandwidth set by ``q``."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    alpha = math.sin(w) / (2 * q)
    cos = math.cos(w)
    return _section([1 + alpha * a, -2 * cos, 1 - alpha * a], [1 + alpha / a, -2 * cos, 1 - alpha / a])


def shelf(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["freq"] >= rate / 2 * 0.95:
        return x
    return sosfilt(shelf_sos(p["kind"], p["freq"], p["gain_db"], rate), x)


def peak(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["freq"] >= rate / 2 * 0.95 or abs(p["gain_db"]) < 1e-3:
        return x
    return sosfilt(peak_sos(p["freq"], p["gain_db"], p["q"], rate), x)
