"""Fitting an effect: which chain makes the synthesized voice sound processed like the originals.

Target: the mean AFx-Rep style vector of the original takes. For a knob vector the
synthesized samples go through its chain and the cost is their mean style distance to the
target plus a price per effect switched on (:func:`fitspace.cost`). CMA-ES searches the knobs
from "everything off"; a block survives only if it earns its price. Measured 2026-12-04 on
four FO4 speakers: this sparse search matched the full one's distance with 3–4 blocks, and by
ear it added nothing that was not in the original.

All takes are brought to the lowest sample rate among them (at most 48 kHz) before anything,
so a difference in bandwidth between the files is not mistaken for a filter.

The candidates of one iteration are scored in a pool of processes, each with its own copy of
the encoder (about 300 MB). Pitch-range variants of the samples (Praat) are made once.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np
from scipy.signal import resample_poly

from . import fitspace, style
from .steps import check_chain, run_chain

FITTER_ID = "cma-sparse-1"
MAX_FILES = 8
MIN_SEC, MAX_SEC = 0.5, 60.0


@dataclass(frozen=True)
class FitOptions:
    """What a caller may set. The defaults are the setting of the 2026-12-04 listening test."""

    #: CMA-ES iterations and candidates per iteration: 40 × 16 had converged on all four speakers.
    iterations: int = 40
    population: int = 16
    #: Effects allowed before each extra one costs ``block_cost``.
    max_blocks: int = 5
    #: Price per unit of an effect's strength: an effect must bring the voice this much closer.
    penalty: float = 0.03
    block_cost: float = 0.05
    #: The blocks the search may use (``None`` = all of :func:`fitspace.names`).
    blocks: tuple[str, ...] | None = None
    #: A pitch range fixed by hand (0 = monotone, 1 = as spoken) instead of searched: the
    #: metric does not hear intonation, so a robot's monotone is set here.
    pitch_range: float | None = None
    #: First step size of the search, in knob units.
    sigma: float = 0.2
    seed: int = 7

    def check(self) -> FitOptions:
        def within(name: str, value, low, high) -> None:
            if not (isinstance(value, int | float) and math.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} must be within {low}-{high}")

        within("iterations", self.iterations, 1, 200)
        within("population", self.population, 4, 64)
        within("max_blocks", self.max_blocks, 1, len(fitspace.names()))
        within("penalty", self.penalty, 0, 1)
        within("block_cost", self.block_cost, 0, 1)
        within("sigma", self.sigma, 0.01, 0.5)
        if self.pitch_range is not None:
            within("pitch_range", self.pitch_range, 0, 1)
        if self.blocks is not None:
            unknown = set(self.blocks) - set(fitspace.names())
            if unknown or not self.blocks:
                raise ValueError(f"blocks must be some of {fitspace.names()}")
        return self

    def allowed(self) -> set[str] | None:
        return set(self.blocks) if self.blocks is not None else None


def common_rate(waves: list[tuple[np.ndarray, int]]) -> tuple[list[np.ndarray], int]:
    rate = min([r for _, r in waves] + [style.MODEL_RATE])
    out = []
    for wave, r in waves:
        if r != rate:
            g = math.gcd(r, rate)
            wave = resample_poly(wave, rate // g, r // g)
        out.append(np.asarray(wave, dtype=np.float64))
    return out, rate


def check_inputs(originals: list, synthesized: list) -> None:
    for name, items in (("original", originals), ("synthesized", synthesized)):
        if not 1 <= len(items) <= MAX_FILES:
            raise ValueError(f"give 1-{MAX_FILES} {name} takes")
        for wave, rate in items:
            if not MIN_SEC <= len(wave) / rate <= MAX_SEC:
                raise ValueError(f"every {name} take must be {MIN_SEC}-{MAX_SEC} s")


# --- the worker side: one process scores candidates -------------------------------------------

_state: dict = {}


def _init(state: dict, model_path: str | None, threads: int | None, embedder: Callable | None = None) -> None:
    _state.clear()
    _state.update(state)
    _state["embed"] = embedder or style.embed
    if embedder is None:
        style.load(model_path, threads)


def _embed_one(wave: np.ndarray) -> np.ndarray:
    return _state["embed"](wave, _state["rate"])


def _score(task) -> tuple[float, float, list[float]]:
    """(cost, mean distance, distance per sample) of a knob vector against a target; with a
    third item true, of the samples as they are (no effect, not even a fixed pitch range)."""
    u, target, *raw = task
    u, level = _settle(u, _state["options"])
    if raw and raw[0]:
        u, level = fitspace.off_vector(), 1.0
    chain = check_chain(fitspace.to_chain(u, _state["rate"], with_voice=False) or [{"type": "noise", "level_db": -90}])
    per = []
    for variants in _state["pitched"]:
        y = run_chain(variants[level], _state["rate"], chain)
        per.append(style.distance(_state["embed"](y, _state["rate"]), target))
    mean = float(np.mean(per))
    o = _state["options"]
    return fitspace.cost(mean, u, o.penalty, o.max_blocks, o.block_cost), mean, per


def _settle(u, options: FitOptions) -> tuple[np.ndarray, float]:
    """The knobs as the chain will use them, and the pitch range."""
    u = fitspace.gate(fitspace.restrict(np.asarray(u, dtype=float), options.allowed()))
    if options.pitch_range is not None:
        return fitspace.hold_pitch(u), options.pitch_range
    return u, fitspace.pitch_level(u[fitspace.KNOBS.index("pitch")])


# --- the parent side --------------------------------------------------------------------------


class _InProcess:
    """The pool's ``map`` in this process (tests, and ``workers=0``)."""

    def map(self, fn, items):
        return [fn(item) for item in items]

    def shutdown(self, *_, **__):
        pass


def _pitched(samples: list[np.ndarray], rate: int, options: FitOptions) -> list[dict[float, np.ndarray]]:
    if options.pitch_range is not None:
        levels = [options.pitch_range]
    elif options.allowed() is None or "pitch" in options.allowed():
        levels = list(fitspace.PITCH_LEVELS)
    else:
        levels = [1.0]
    out = []
    for x in samples:
        variants = {1.0: x}
        for level in (lv for lv in levels if lv < 1.0):
            step = check_chain([{"type": "voice", "formant": 1.0, "pitch": 1.0, "range": level, "sub_db": -120.0}])
            variants[level] = run_chain(x, rate, step)
        out.append(variants)
    return out


def fit(
    originals: list[tuple[np.ndarray, int]],
    synthesized: list[tuple[np.ndarray, int]],
    options: FitOptions = FitOptions(),
    *,
    workers: int | None = None,
    threads: int | None = None,
    embedder: Callable | None = None,
    progress: Callable[[dict], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict:
    """The fitted chain and what it achieved. ``embedder`` (tests) replaces AFx-Rep in-process."""
    import cma

    options.check()
    check_inputs(originals, synthesized)
    started = time.time()
    waves, rate = common_rate(originals + synthesized)
    origs, samples = waves[: len(originals)], waves[len(originals):]
    progress({"stage": "pitch"})
    state = {"rate": rate, "pitched": _pitched(samples, rate, options), "options": options}
    workers = 0 if embedder is not None else (workers if workers is not None else max(1, (os.cpu_count() or 4) // 4))
    if workers == 0:
        _init(state, None, threads, embedder)
        pool = _InProcess()
    else:
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=_init,
                                   initargs=(state, style.model_path(), threads))
    try:
        progress({"stage": "target"})
        target_parts = list(pool.map(_embed_one, origs))
        target = np.mean(target_parts, axis=0)
        target /= np.linalg.norm(target) or 1.0
        spread = [round(style.distance(e, target), 4) for e in target_parts]
        off = fitspace.off_vector()
        before, start = list(pool.map(_score, [(off, target, True), (off, target)]))
        es = cma.CMAEvolutionStrategy(off.tolist(), options.sigma, {"bounds": [0, 1], "popsize": options.population,
                                                          "maxiter": options.iterations, "seed": options.seed,
                                                          "verbose": -9})
        best_u, best = off, start
        history = []
        while not es.stop():
            if cancelled():
                raise InterruptedError("cancelled")
            xs = es.ask()
            scored = list(pool.map(_score, [(x, target) for x in xs]))
            es.tell(xs, [s[0] for s in scored])
            i = int(np.argmin([s[0] for s in scored]))
            if scored[i][0] < best[0]:
                best_u, best = np.asarray(xs[i]), scored[i]
            history.append(round(best[0], 4))
            progress({"stage": "search", "iteration": len(history), "iterations": options.iterations,
                      "cost": round(best[0], 4), "distance": round(best[1], 4)})
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    gated, level = _settle(best_u, options)
    chain = fitspace.to_chain(gated, rate, pitch=level)
    blocks = fitspace.active(gated)
    if options.pitch_range is not None and level < 1.0:
        blocks["pitch"] = round(1.0 - level, 3)
    return {
        "chain": check_chain(chain) if chain else [],
        "blocks": blocks,
        "distance": {"before": round(before[1], 4), "after": round(best[1], 4),
                     "perSample": [{"before": round(b, 4), "after": round(a, 4)} for b, a in zip(before[2], best[2])],
                     "originalsToTarget": spread},
        "cost": round(best[0], 4),
        "history": history,
        "rate": rate,
        "model": style.MODEL_ID,
        "fitter": FITTER_ID,
        "options": asdict(options),
        "seconds": round(time.time() - started, 1),
    }
