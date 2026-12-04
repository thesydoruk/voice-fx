"""The effect the fitter searches: 18 knobs in [0, 1] that become a chain of this service's steps.

The fixed settings (first-order filters, the compressor's 4:1 at 5/80 ms, the chorus, the
echo's 120 ms, Freeverb's damping) are those of the plugin test that was rated by ear on
2026-12-04; only the pitch range differs (Praat here, WORLD there).

Every block has a strength, which is simply where its main knob stands (0 = off): the pitch
range, how far the high-pass is up or the low-pass down, the peak's gain either way, each
effect's mix. A block weaker than ``ACTIVE`` is switched off outright, so a block counted as
off is off in the sound too. The chain keeps only the blocks that are on, in this order:
voice (pitch range) → ring → comb → band → peak → compress → drive → crush → chorus → echo →
reverb → noise.
"""

from __future__ import annotations

import math

import numpy as np

ACTIVE = 0.05
#: Pitch range levels (1 = untouched, 0 = monotone); the voice step is precomputed per level.
PITCH_LEVELS = (1.0, 0.7, 0.45, 0.2, 0.0)
KNOBS = (
    "pitch", "low", "high", "peak_freq", "peak_gain", "ring_freq", "ring_mix", "comb_ms", "comb_fb", "comb_mix",
    "drive", "bits", "chorus", "reverb_mix", "reverb_size", "noise", "comp", "echo",
)
#: The knob positions at which every block is off and the band is open.
OFF = {"pitch": 0.0, "low": 0.0, "high": 1.0, "peak_freq": 0.5, "peak_gain": 0.5, "ring_freq": 0.5, "ring_mix": 0.0,
       "comb_ms": 0.5, "comb_fb": 0.3, "comb_mix": 0.0, "drive": 0.0, "bits": 0.0, "chorus": 0.0, "reverb_mix": 0.0,
       "reverb_size": 0.3, "noise": 0.0, "comp": 0.0, "echo": 0.0}
#: block -> the knobs switched off with it. The band counts as one block (its strength is the
#: stronger side) but each side is gated on its own.
BLOCKS = {
    "pitch": ("pitch",), "peak": ("peak_gain",), "ring": ("ring_mix",),
    "comb": ("comb_mix",), "drive": ("drive",), "crush": ("bits",), "chorus": ("chorus",), "reverb": ("reverb_mix",),
    "noise": ("noise",), "compress": ("comp",), "echo": ("echo",),
}


def off_vector() -> np.ndarray:
    return np.array([OFF[k] for k in KNOBS])


def _log(u: float, lo: float, hi: float) -> float:
    return lo * (hi / lo) ** u


def pitch_level(u: float) -> float:
    return PITCH_LEVELS[min(len(PITCH_LEVELS) - 1, int(u * len(PITCH_LEVELS)))]


def _sides(k: dict) -> tuple[float, float]:
    return float(k["low"]), float(1.0 - k["high"])


def strengths(u: np.ndarray) -> dict[str, float]:
    k = dict(zip(KNOBS, np.clip(u, 0, 1)))
    raw = {
        "pitch": 1.0 - pitch_level(k["pitch"]), "band": max(_sides(k)),
        "peak": abs(2 * k["peak_gain"] - 1), "ring": k["ring_mix"], "comb": k["comb_mix"], "drive": k["drive"],
        "crush": k["bits"], "chorus": k["chorus"], "reverb": k["reverb_mix"], "noise": k["noise"], "compress": k["comp"],
        "echo": k["echo"],
    }
    return {name: float(v) for name, v in raw.items()}


def gate(u: np.ndarray) -> np.ndarray:
    """``u`` with every block weaker than ``ACTIVE`` set to off."""
    out = np.clip(np.asarray(u, dtype=float), 0, 1).copy()
    low, high = _sides(dict(zip(KNOBS, out)))
    if low < ACTIVE:
        out[KNOBS.index("low")] = OFF["low"]
    if high < ACTIVE:
        out[KNOBS.index("high")] = OFF["high"]
    for block, value in strengths(out).items():
        if block != "band" and value < ACTIVE:
            for knob in BLOCKS[block]:
                out[KNOBS.index(knob)] = OFF[knob]
    return out


def names() -> list[str]:
    """The blocks a caller may allow or leave out."""
    return list(strengths(off_vector()))


def restrict(u: np.ndarray, allowed: set[str] | None) -> np.ndarray:
    """``u`` with the knobs of every block not in ``allowed`` held off (``None`` = all allowed)."""
    out = np.asarray(u, dtype=float).copy()
    if allowed is None:
        return out
    for block in set(names()) - allowed:
        for knob in ("low", "high") if block == "band" else BLOCKS[block]:
            out[KNOBS.index(knob)] = OFF[knob]
    return out


def hold_pitch(u: np.ndarray) -> np.ndarray:
    """``u`` with the pitch knob off: a pitch range the caller fixed is neither searched nor paid for."""
    out = np.asarray(u, dtype=float).copy()
    out[KNOBS.index("pitch")] = OFF["pitch"]
    return out


def active(u: np.ndarray) -> dict[str, float]:
    return {name: round(v, 3) for name, v in strengths(u).items() if v >= ACTIVE}


def to_chain(u: np.ndarray, rate: int, with_voice: bool = True, pitch: float | None = None) -> list[dict]:
    """The steps of a gated knob vector at sample rate ``rate`` (values rounded for reading);
    ``pitch`` = a pitch range fixed by the caller, used instead of the pitch knob."""
    k = dict(zip(KNOBS, np.clip(u, 0, 1)))
    s = strengths(u)
    on = {name for name, v in s.items() if v >= ACTIVE}
    top = 0.95 * rate / 2
    chain: list[dict] = []
    level = pitch if pitch is not None else (pitch_level(k["pitch"]) if "pitch" in on else 1.0)
    if with_voice and level < 1.0:
        chain.append({"type": "voice", "formant": 1.0, "pitch": 1.0, "range": level, "sub_db": -120.0})
    if "ring" in on:
        chain.append({"type": "ring", "freq": _log(k["ring_freq"], 20, 600), "mix": 0.8 * k["ring_mix"]})
    if "comb" in on:
        chain.append({"type": "comb", "delay_ms": _log(k["comb_ms"], 0.5, 12), "feedback": 0.85 * k["comb_fb"],
                      "mix": 0.8 * k["comb_mix"]})
    low, high = _sides(k)
    if low >= ACTIVE or high >= ACTIVE:
        chain.append({"type": "band", "low_hz": _log(k["low"], 20, 2500) if low >= ACTIVE else 0.0,
                      "high_hz": _log(k["high"], 1000, max(1001.0, min(11000.0, top))) if high >= ACTIVE else 0.0,
                      "order": 1.0})
    if "peak" in on:
        chain.append({"type": "peak", "freq": _log(k["peak_freq"], 200, max(201.0, min(6000.0, 0.9 * top))),
                      "gain_db": -18 + 36 * k["peak_gain"], "q": 1.0})
    if "compress" in on:
        chain.append({"type": "compress", "threshold_db": -40 * k["comp"], "ratio": 4.0, "attack_ms": 5.0,
                      "release_ms": 80.0})
    if "drive" in on:
        chain.append({"type": "drive", "amount": 0.2 * 40 ** k["drive"]})
    if "crush" in on:
        chain.append({"type": "crush", "bits": 16 - 10 * k["bits"], "rate": 48000.0})
    if "chorus" in on:
        chain.append({"type": "chorus", "rate_hz": 0.8, "depth": 0.25, "delay_ms": 7.0, "feedback": 0.0,
                      "mix": 0.7 * k["chorus"]})
    if "echo" in on:
        chain.append({"type": "echo", "delay_ms": 120.0, "feedback": 0.25, "mix": 0.5 * k["echo"]})
    if "reverb" in on:
        chain.append({"type": "reverb", "room_size": float(k["reverb_size"]), "damping": 0.5,
                      "mix": 0.6 * k["reverb_mix"]})
    if "noise" in on:
        chain.append({"type": "noise", "level_db": -70 + 45 * k["noise"]})
    return [{key: (round(v, 3) if isinstance(v, float) and not math.isnan(v) else v) for key, v in step.items()}
            for step in chain]


def cost(distance: float, u: np.ndarray, penalty: float, max_blocks: int, cap_cost: float = 0.05) -> float:
    """What the search minimises: the style distance plus a price for every effect switched on."""
    s = [v for v in strengths(u).values() if v >= ACTIVE]
    return distance + penalty * sum(s) + cap_cost * max(0, len(s) - max_blocks)
