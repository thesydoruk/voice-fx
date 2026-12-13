"""Fitting an effect: which chain makes the synthesized voice sound processed like the originals.

Target: the mean AFx-Rep style vector of the original takes. For a knob vector the
synthesized samples go through its chain and the cost is their mean style distance to the
target plus a price per effect switched on (:func:`fitspace.cost`). CMA-ES searches the knobs
from "everything off"; a block survives only if it earns its price. Measured 2026-12-04 on
four FO4 speakers: this sparse search matched the full one's distance with 3–4 blocks, and by
ear it added nothing that was not in the original.

All takes are brought to the lowest sample rate among them (at most 48 kHz) before anything,
so a difference in bandwidth between the files is not mistaken for a filter.

The candidates of one iteration are scored in a pool of processes. Pitch-range variants of
the samples (Praat) are made once.

On the processor every worker holds its own copy of the encoder (about 300 MB) and scores what
it renders. With a video card (``VOICE_FX_DEVICE``) the workers, one per core, only run each
chain up to its last steps; a process of its own finishes the candidates of each take on the
card as one batch (chorus, echo, reverb, noise and the loudness match: ``cardsteps``) and
embeds them. It ends with the fit, so the card's memory is free again between fits. Measured 2026-12-13:
the encoder was 81 % of a fit's time on the processor, and one fit of four takes went from
about half an hour to 84 s on the same four cores.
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
from .steps import check_chain, run_chain, run_steps, split_tail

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


# --- the worker side: one process renders candidates, and scores them unless a card does ------

_state: dict = {}


def _init(state: dict, model_path: str | None, threads: int | None, embedder: Callable | None = None,
          render_only: bool = False) -> None:
    _state.clear()
    _state.update(state)
    _state["embed"] = embedder or style.embed
    if embedder is None and not render_only:
        style.load(model_path, threads)


def _init_card(model_path: str | None, device: str) -> None:
    style.load(model_path, None, device)


def _embed_one(wave: np.ndarray) -> np.ndarray:
    return _state["embed"](wave, _state["rate"])


def _knobs(u, raw: bool, options: FitOptions) -> tuple[np.ndarray, float]:
    """The knobs as the chain uses them and the pitch range; ``raw`` = the samples as they are
    (no effect, not even a fixed pitch range)."""
    return (fitspace.off_vector(), 1.0) if raw else _settle(u, options)


def _chain(u: np.ndarray, rate: int) -> list[dict]:
    return check_chain(fitspace.to_chain(u, rate, with_voice=False) or [{"type": "noise", "level_db": -90}])


def _render_sample(task) -> np.ndarray:
    """One sample through the chain of a knob vector."""
    u, raw, index = task
    u, level = _knobs(u, raw, _state["options"])
    return run_chain(_state["pitched"][index][level], _state["rate"], _chain(u, _state["rate"]))


def _render_head(task) -> np.ndarray:
    """One sample through its chain up to the steps the card does (``steps.TAIL``)."""
    u, raw, index = task
    u, level = _knobs(u, raw, _state["options"])
    head, _ = split_tail(_chain(u, _state["rate"]))
    return run_steps(_state["pitched"][index][level], _state["rate"], head).astype(np.float32)


def _card_embed(rows: np.ndarray, rate: int, tails: list[list[dict]] | None = None, loud=None) -> np.ndarray:
    """In the card's process: the rows finished (when they come with their chains' ends) and embedded."""
    if tails is None:
        return style.embed_rows(rows, rate)
    from . import cardsteps

    return style.embed_rows(rows, rate, before=lambda x, part: cardsteps.finish(x, rate, tails[part], loud[part]))


def _priced(u: np.ndarray, per: list[float], options: FitOptions) -> tuple[float, float, list[float]]:
    mean = float(np.mean(per))
    return fitspace.cost(mean, u, options.penalty, options.max_blocks, options.block_cost), mean, per


def _score(task) -> tuple[float, float, list[float]]:
    """(cost, mean distance, distance per sample) of a knob vector against a target."""
    u, raw, target = task
    per = [style.distance(_state["embed"](_render_sample((u, raw, index)), _state["rate"]), target)
           for index in range(len(_state["pitched"]))]
    return _priced(_knobs(u, raw, _state["options"])[0], per, _state["options"])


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


class _WorkerScoring:
    """Every worker embeds what it renders (the processor)."""

    device = "cpu"

    def __init__(self, pool):
        self.pool = pool

    def embed(self, waves: list[np.ndarray]) -> list[np.ndarray]:
        return list(self.pool.map(_embed_one, waves))

    def score(self, tasks: list[tuple], target: np.ndarray) -> list[tuple[float, float, list[float]]]:
        return list(self.pool.map(_score, [(u, raw, target) for u, raw in tasks]))

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class _CardScoring:
    """The workers run each chain's head, one sample of one candidate each; ``embed_rows``
    (the card's process) finishes and embeds each sample's candidates as one batch."""

    def __init__(self, pool, embed_rows: Callable[..., np.ndarray], state: dict, card=None):
        self.pool, self.embed_rows, self.card = pool, embed_rows, card
        self.rate, self.options, self.samples = state["rate"], state["options"], len(state["pitched"])
        # The loudness every chain gives back to its output: that of the sample it was given.
        self.loud = [{level: float(np.sqrt(np.mean(np.square(x)))) for level, x in variants.items()}
                     for variants in state["pitched"]]
        self.device = "cuda" if card is not None else "cpu"

    def embed(self, waves: list[np.ndarray]) -> list[np.ndarray]:
        return [self.embed_rows(np.asarray(w, dtype=np.float32)[None, :], self.rate)[0] for w in waves]

    def score(self, tasks: list[tuple], target: np.ndarray) -> list[tuple[float, float, list[float]]]:
        knobs = [_knobs(u, raw, self.options) for u, raw in tasks]
        tails = [split_tail(_chain(u, self.rate))[1] for u, _ in knobs]
        jobs = [(u, raw, index) for index in range(self.samples) for u, raw in tasks]
        rendered = list(self.pool.map(_render_head, jobs))
        per = np.empty((len(tasks), self.samples))
        for index in range(self.samples):
            rows = np.stack(rendered[index * len(tasks):(index + 1) * len(tasks)])
            loud = np.array([self.loud[index][level] for _, level in knobs])
            per[:, index] = 1.0 - self.embed_rows(rows, self.rate, tails, loud) @ target
        return [_priced(u, row.tolist(), self.options) for (u, _), row in zip(knobs, per)]

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        if self.card is not None:
            try:
                self.device = self.card.submit(style.device_in_use).result()
            except Exception:  # noqa: BLE001 - the card's process is gone: nothing to ask
                pass
            # Waited for: the card's memory is free when the fit answers.
            self.card.shutdown(wait=True, cancel_futures=True)


def _card(device: str):
    """A process holding the encoder on the video card, or ``None`` when it ended up on the
    processor (``auto`` without a card, or without room on it)."""
    card = ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_init_card,
                               initargs=(style.model_path(), device))
    try:
        if card.submit(style.device_in_use).result() == "cuda":
            return card
    except BaseException:
        card.shutdown(wait=False, cancel_futures=True)
        raise
    card.shutdown(wait=True)
    return None


def _card_rows(card) -> Callable[..., np.ndarray]:
    return lambda rows, rate, tails=None, loud=None: card.submit(_card_embed, rows, rate, tails, loud).result()


def _stand_in_rows(batch_embedder: Callable[[np.ndarray, int], np.ndarray]) -> Callable[..., np.ndarray]:
    """A test's embedder in the card's place: the rows are finished on the processor first."""
    def rows_of(rows, rate, tails=None, loud=None):
        if tails is not None:
            from . import cardsteps

            rows = cardsteps.finish_numpy(rows, rate, tails, loud)
        return batch_embedder(rows, rate)
    return rows_of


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
    device: str | None = None,
    share: int = 1,
    embedder: Callable | None = None,
    batch_embedder: Callable[[np.ndarray, int], np.ndarray] | None = None,
    progress: Callable[[dict], None] = lambda _: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> dict:
    """The fitted chain and what it achieved.

    ``device`` is where the encoder runs (default :func:`style.wanted_device`). ``share`` is
    how many fits run at once: this one takes that part of the cores. ``embedder``
    (tests) replaces AFx-Rep in-process, take by take; ``batch_embedder`` (tests) replaces the
    card's encoder, rows of one take at a time.
    """
    import cma

    options.check()
    check_inputs(originals, synthesized)
    started = time.time()
    waves, rate = common_rate(originals + synthesized)
    origs, samples = waves[: len(originals)], waves[len(originals):]
    progress({"stage": "pitch"})
    state = {"rate": rate, "pitched": _pitched(samples, rate, options), "options": options}
    cores = max(1, (os.cpu_count() or 4) // max(1, share))
    spawn = get_context("spawn")
    card = None
    if embedder is None and batch_embedder is None and (device or style.wanted_device()) != "cpu":
        progress({"stage": "model"})
        card = _card(device or style.wanted_device())
    if embedder is not None:
        _init(state, None, threads, embedder)
        scoring: _WorkerScoring | _CardScoring = _WorkerScoring(_InProcess())
    elif card is not None or batch_embedder is not None:
        # The workers hold no model and each chain runs on one core: a worker per core.
        count = workers if workers is not None else cores
        if count == 0:
            _init(state, None, None, render_only=True)
            pool = _InProcess()
        else:
            pool = ProcessPoolExecutor(count, mp_context=spawn, initializer=_init, initargs=(state, None, None, None, True))
        scoring = _CardScoring(pool, _stand_in_rows(batch_embedder) if batch_embedder else _card_rows(card), state, card)
    else:
        count = workers if workers is not None else max(1, cores // 4)
        if count == 0:
            _init(state, None, threads)
            scoring = _WorkerScoring(_InProcess())
        else:
            scoring = _WorkerScoring(ProcessPoolExecutor(count, mp_context=spawn, initializer=_init,
                                                         initargs=(state, style.model_path(), threads)))
    try:
        progress({"stage": "target"})
        target_parts = scoring.embed(origs)
        target = np.mean(target_parts, axis=0)
        target /= np.linalg.norm(target) or 1.0
        spread = [round(style.distance(e, target), 4) for e in target_parts]
        off = fitspace.off_vector()
        before, start = scoring.score([(off, True), (off, False)], target)
        es = cma.CMAEvolutionStrategy(off.tolist(), options.sigma, {"bounds": [0, 1], "popsize": options.population,
                                                          "maxiter": options.iterations, "seed": options.seed,
                                                          "verbose": -9})
        best_u, best = off, start
        history = []
        while not es.stop():
            if cancelled():
                raise InterruptedError("cancelled")
            xs = es.ask()
            scored = scoring.score([(x, False) for x in xs], target)
            es.tell(xs, [s[0] for s in scored])
            i = int(np.argmin([s[0] for s in scored]))
            if scored[i][0] < best[0]:
                best_u, best = np.asarray(xs[i]), scored[i]
            history.append(round(best[0], 4))
            progress({"stage": "search", "iteration": len(history), "iterations": options.iterations,
                      "cost": round(best[0], 4), "distance": round(best[1], 4)})
    finally:
        scoring.close()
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
        "device": scoring.device,
        "options": asdict(options),
        "seconds": round(time.time() - started, 1),
    }
