"""The steps that run on Spotify's pedalboard (JUCE's filters and effects, Rubber Band's pitch
shifter): filters, dynamics, saturation, bit crushing, chorus, comb, echo, reverb, doubling.

The chain the fitter searches is built from the same classes that were rated by ear in the
plugin test of 2026-12-04, so what a fit finds here is what the listener heard. Every runner
takes and returns mono float64; pedalboard works in float32 and reports its own latency,
which it compensates, so the length is kept.
"""

from __future__ import annotations

import math

import numpy as np
import pedalboard as pb


def _run(plugins: list, x: np.ndarray, rate: int) -> np.ndarray:
    if not plugins:
        return x
    y = pb.Pedalboard(plugins)(np.asarray(x, dtype=np.float32)[None, :], float(rate), reset=True)[0]
    y = y.astype(np.float64)
    return y[: len(x)] if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y)))


def band(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """``order`` first-order stages per side (6 dB/octave each); 0 Hz leaves that side open."""
    nyquist = rate / 2
    stages = int(round(p["order"]))
    plugins = []
    if 0 < p["low_hz"] < nyquist:
        plugins += [pb.HighpassFilter(p["low_hz"]) for _ in range(stages)]
    if 0 < p["high_hz"] < nyquist * 0.98:
        plugins += [pb.LowpassFilter(p["high_hz"]) for _ in range(stages)]
    return _run(plugins, x, rate)


def shelf(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["freq"] >= rate / 2 * 0.95:
        return x
    kind = pb.LowShelfFilter if p["kind"] == "low" else pb.HighShelfFilter
    return _run([kind(p["freq"], p["gain_db"], p["q"])], x, rate)


def peak(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    if p["freq"] >= rate / 2 * 0.95 or abs(p["gain_db"]) < 1e-3:
        return x
    return _run([pb.PeakFilter(p["freq"], p["gain_db"], p["q"])], x, rate)


def compress(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    peak_level = float(np.max(np.abs(x))) or 1.0
    plugin = pb.Compressor(threshold_db=p["threshold_db"], ratio=p["ratio"], attack_ms=p["attack_ms"],
                           release_ms=p["release_ms"])
    return _run([plugin], x / peak_level, rate)


def drive(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """tanh of the peak-normalised signal times ``amount``, scaled back so full scale stays full."""
    peak_level = float(np.max(np.abs(x))) or 1.0
    y = _run([pb.Distortion(drive_db=20 * math.log10(p["amount"]))], x / peak_level, rate)
    return y / math.tanh(p["amount"])


def crush(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """Sample and hold down to ``rate`` (when below the take's own), then ``bits`` of depth."""
    peak_level = float(np.max(np.abs(x))) or 1.0
    plugins = []
    if p["rate"] < rate:
        plugins.append(pb.Resample(target_sample_rate=p["rate"], quality=pb.Resample.Quality.ZeroOrderHold))
    plugins.append(pb.Bitcrush(bit_depth=p["bits"]))
    return _run(plugins, x / peak_level, rate) * peak_level


def chorus(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    return _run([pb.Chorus(rate_hz=p["rate_hz"], depth=p["depth"], centre_delay_ms=p["delay_ms"],
                           feedback=p["feedback"], mix=p["mix"])], x, rate)


def comb(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """A delay of a few milliseconds fed back on itself: a resonating tube or a metal body."""
    return _run([pb.Delay(delay_seconds=p["delay_ms"] / 1000, feedback=p["feedback"], mix=p["mix"])], x, rate)


def echo(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    return _run([pb.Delay(delay_seconds=p["delay_ms"] / 1000, feedback=p["feedback"], mix=p["mix"])], x, rate)


def reverb(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """Freeverb; ``mix`` is the wet level, the dry one drops by half of it."""
    return _run([pb.Reverb(room_size=p["room_size"], damping=p["damping"], wet_level=p["mix"],
                           dry_level=1 - p["mix"] / 2, width=1.0)], x, rate)


def double(x: np.ndarray, rate: int, p: dict) -> np.ndarray:
    """Two copies ``cents`` above and below, ``delay_ms`` and 1.6 times that late."""
    gain = 10 ** (p["level_db"] / 20)
    out = x.copy()
    for sign, late in ((1, 1.0), (-1, 1.6)):
        plugins = [pb.PitchShift(semitones=sign * p["cents"] / 100)]
        if p["delay_ms"] > 0:
            plugins.append(pb.Delay(delay_seconds=p["delay_ms"] * late / 1000, feedback=0.0, mix=1.0))
        out = out + _run(plugins, x, rate) * gain
    return out
