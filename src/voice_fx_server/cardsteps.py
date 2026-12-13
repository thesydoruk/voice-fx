"""The end of a chain on a video card: chorus, echo, reverb, noise and the closing loudness match.

In a fit the chains of one iteration differ only in their numbers, and these four steps are
always the last ones (``steps.TAIL``). They are sums, shifts, linear interpolation and one
convolution, so a batch of takes goes through them at once on the card, in float64, and comes
out as the numpy steps would have made it: the same seeded noise (``steps.reverb_bed``,
``steps.hiss``), the same formulas. What differs is rounding: the takes arrive as float32
(about 1e-7 of their level, far under a 16-bit step).

The recursive filters before them (comb, band, peak, the compressor's envelope) stay on the
processor: a card would do them sample by sample, or through the spectrum with another sound
at the edges.

``finish`` runs wherever its input tensor lives, so the same code serves a fit that had to
leave a full card for the processor.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.fft import next_fast_len

from . import steps


def _rms(x):
    return x.pow(2).mean(dim=1, keepdim=True).sqrt()


def _column(params: list[dict], key: str, like):
    import torch

    return torch.tensor([p[key] for p in params], dtype=like.dtype, device=like.device)[:, None]


def _groups(params: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[int]]:
    """Rows that share the numbers ``keys`` name (everything but the mix, in a fit)."""
    out: dict[tuple, list[int]] = {}
    for row, p in enumerate(params):
        out.setdefault(tuple(p[k] for k in keys), []).append(row)
    return out


@lru_cache(maxsize=8)
def _bed(rate: int, device: str):
    import torch

    lows, highs = steps.reverb_bed(rate, int(rate * steps.REVERB_MAX_SEC))
    return torch.from_numpy(lows).to(device), torch.from_numpy(highs).to(device)


@lru_cache(maxsize=16)
def _hiss(length: int, device: str):
    import torch

    return torch.from_numpy(steps.hiss(length)).to(device)


def _chorus(x, rate: int, params: list[dict]):
    import torch

    out = x.clone()
    count = x.shape[1]
    n = torch.arange(count, dtype=x.dtype, device=x.device)
    for (voices, delay_ms, depth_ms, rate_hz), rows in _groups(params, ("voices", "delay_ms", "depth_ms", "rate_hz")).items():
        index = torch.tensor(rows, device=x.device)
        dry = x[index]
        wet = torch.zeros_like(dry)
        voices = int(round(voices))
        for k in range(voices):
            phase = 2 * math.pi * k / voices
            lag = rate / 1000 * (delay_ms + depth_ms * torch.sin(2 * math.pi * rate_hz * n / rate + phase))
            at = n - lag
            low = torch.floor(at)
            a = dry[:, low.clamp(0, count - 1).long()]
            b = dry[:, (low + 1).clamp(0, count - 1).long()]
            value = a + (at - low) * (b - a)
            wet += torch.where((at < 0) | (at > count - 1), torch.zeros_like(value), value)
        mix = _column([params[r] for r in rows], "mix", x)
        out[index] = (1 - mix) * dry + mix * wet / voices
    return out


def _echo(x, rate: int, params: list[dict]):
    import torch

    out = x.clone()
    count = x.shape[1]
    for (delay_ms, feedback), rows in _groups(params, ("delay_ms", "feedback")).items():
        index = torch.tensor(rows, device=x.device)
        dry = x[index]
        lag = round(rate * delay_ms / 1000)
        repeats = 1 if feedback <= 0 else max(1, min(40, int(math.log(1e-3) / math.log(feedback)) + 1))
        wet = torch.zeros_like(dry)
        for k in range(1, repeats + 1):
            if lag * k >= count:
                break
            wet[:, lag * k:] += feedback ** (k - 1) * dry[:, : count - lag * k]
        out[index] = dry + _column([params[r] for r in rows], "mix", x) * wet
    return out


def _reverb(x, rate: int, params: list[dict]):
    import torch

    count = x.shape[1]
    lows, highs = _bed(rate, str(x.device))
    spans = [(int(rate * p["predelay_ms"] / 1000), steps.reverb_length(rate, p["seconds"])) for p in params]
    impulse = torch.zeros((len(params), max(pre + length for pre, length in spans)), dtype=x.dtype, device=x.device)
    for row, (p, (pre, length)) in enumerate(zip(params, spans)):
        t = torch.arange(length, dtype=x.dtype, device=x.device) / rate
        high_seconds = p["seconds"] * (1 - 0.85 * p["damping"])
        impulse[row, pre:pre + length] = (lows[:length] * torch.exp(-6.9 * t / p["seconds"])
                                          + highs[:length] * torch.exp(-6.9 * t / max(high_seconds, 0.02)))
    size = next_fast_len(count + impulse.shape[1] - 1, real=True)
    wet = torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(impulse, size), size)[:, :count]
    level = _rms(wet)
    mix = _column(params, "mix", x)
    mixed = (1 - mix) * x + mix * wet * (_rms(x) / level.clamp(min=1e-300))
    return torch.where(level > 0, mixed, x)


def _noise(x, rate: int, params: list[dict]):
    import torch

    level = _column(params, "level_db", x)
    added = x + _hiss(x.shape[1], str(x.device)).to(x.dtype) * _rms(x) * 10 ** (level / 20)
    return torch.where(level > -90, added, x)


_RUNNERS = {"chorus": _chorus, "echo": _echo, "reverb": _reverb, "noise": _noise}


def finish(x, rate: int, tails: list[list[dict]], rms_in) -> object:
    """What ``steps.run_chain`` does after a chain's head.

    ``x`` is a tensor of equal-length rows, each the output of ``steps.run_steps`` for its
    chain's head; ``tails`` gives each row's remaining steps (``steps.split_tail``), ``rms_in``
    the loudness of each row's chain input, which the result gets back. Float32 rows on the
    device of ``x``.
    """
    import torch

    head = x.double()
    out = head.clone()
    named = [{step["type"]: step for step in tail} for tail in tails]
    for name in steps.TAIL:
        rows = [row for row, tail in enumerate(named) if name in tail]
        if rows:
            index = torch.tensor(rows, device=out.device)
            out[index] = _RUNNERS[name](out[index], rate, [named[row][name] for row in rows])
    loud = torch.as_tensor(np.asarray(rms_in, dtype=np.float64), device=out.device)[:, None]
    after = _rms(out)
    out = out * (loud / torch.where(after > 0, after, torch.ones_like(after)))
    peak = out.abs().amax(dim=1, keepdim=True)
    out = torch.where(peak > steps.CEILING, out / peak.clamp(min=1e-300) * steps.CEILING, out)
    # A silent take goes through a chain untouched.
    return torch.where(loud > 0, out, head).float()


def finish_numpy(rows: np.ndarray, rate: int, tails: list[list[dict]], rms_in) -> np.ndarray:
    """:func:`finish` on the processor, numpy in and out."""
    import torch

    with torch.no_grad():
        return finish(torch.from_numpy(np.asarray(rows)), rate, tails, rms_in).numpy()
