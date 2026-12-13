"""HTTP API: ``GET /health``, ``GET /info``, ``POST /v1/apply-effect``, ``POST /v1/measure-take``, and
fitting an effect to original takes: ``POST /v1/match-effect``, ``GET`` / ``DELETE /v1/match-effect/{id}``."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import multiprocessing
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from . import __version__, fitspace, style
from .analyze import ANALYZER, analyze_bytes
from .audio import decode
from .effect import EffectParams
from .fit import FITTER_ID, FitOptions, check_inputs, fit
from .jobs import FitJobs
from .steps import STEPS, check_chain, run_chain

log = logging.getLogger(__name__)

FORMATS = {"wav": ("WAV", "audio/wav"), "flac": ("FLAC", "audio/flac")}


def _encode(wave: np.ndarray, rate: int, fmt: str) -> tuple[bytes, str]:
    container, media_type = FORMATS[fmt]
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(wave, -1.0, 1.0), rate, format=container, subtype="PCM_16")
    return buffer.getvalue(), media_type


def _process(data: bytes, chain: list[dict], fmt: str) -> tuple[bytes, str, int, int]:
    wave, rate = decode(data)
    body, media_type = _encode(run_chain(wave, rate, chain), rate, fmt)
    return body, media_type, rate, len(wave)


def _env_int(name: str) -> int | None:
    value = os.environ.get(name, "")
    return int(value) if value else None


def _fit_parallel() -> int:
    """Fits running at once (``VOICE_FX_FIT_PARALLEL``, default 1); each takes its share of the cores."""
    return max(1, _env_int("VOICE_FX_FIT_PARALLEL") or 1)


def _run_fit(payload: dict, progress, cancelled) -> dict:
    return fit(payload["original"], payload["synthesized"], payload["options"], workers=_env_int("VOICE_FX_FIT_WORKERS"),
               threads=_env_int("VOICE_FX_FIT_THREADS") or 4, share=_fit_parallel(), progress=progress,
               cancelled=cancelled)


def create_app(max_parallel: int | None = None, fit_runner: Callable[..., dict] | None = None,
               fit_ready: Callable[[], bool] = style.available) -> FastAPI:
    # Praat holds the GIL for most of a call: more threads than cores only queue up.
    parallel = max_parallel or int(os.environ.get("VOICE_FX_MAX_PARALLEL", "0")) or os.cpu_count() or 2
    limit = asyncio.Semaphore(parallel)
    # ...so takes are measured in processes: six threads measured 122 takes a second where
    # one did 127, six processes 249. A process starts when the first take needs it.
    analysts = ProcessPoolExecutor(max_workers=parallel, mp_context=multiprocessing.get_context("spawn"))
    fits = FitJobs(fit_runner or _run_fit, parallel=_fit_parallel())
    device = style.wanted_device()  # a wrong VOICE_FX_DEVICE stops the service at start

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        analysts.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="voice-fx-server", version=__version__, lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/info")
    def info() -> dict:
        return {
            "version": __version__,
            "analyzer": ANALYZER,
            "defaults": asdict(EffectParams()),
            "steps": {name: {key: asdict(spec) for key, spec in params.items()} for name, params in STEPS.items()},
            "formats": sorted(FORMATS),
            "match_effect": {"available": fit_ready(), "model": style.MODEL_ID, "fitter": FITTER_ID, "device": device,
                    "parallel": _fit_parallel(),
                    "blocks": sorted(fitspace.strengths(fitspace.off_vector())), "defaults": asdict(FitOptions())},
        }

    @app.post("/v1/apply-effect")
    async def effect(
        audio: UploadFile = File(..., description="The voice to process (any libsndfile format)."),
        formant: float = Form(EffectParams.formant),
        pitch: float = Form(EffectParams.pitch),
        sub_db: float = Form(EffectParams.sub_db),
        drive: float = Form(EffectParams.drive),
        chain: str | None = Form(None, description="The effect as a JSON list of steps; when given, the four numbers above are ignored."),
        format: str = Form("wav"),  # noqa: A002 - the field name of the API
    ) -> Response:
        if format not in FORMATS:
            raise HTTPException(400, f"format must be one of {sorted(FORMATS)}")
        data = await audio.read()
        try:
            if chain is not None:
                try:
                    steps = check_chain(json.loads(chain))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"chain is not JSON: {exc}") from exc
            else:
                steps = EffectParams(formant=formant, pitch=pitch, sub_db=sub_db, drive=drive).chain()
            async with limit:
                body, media_type, rate, samples = await run_in_threadpool(_process, data, steps, format)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("effect failed")
            raise HTTPException(500, f"effect failed: {exc}") from exc
        return Response(
            body,
            media_type=media_type,
            headers={"X-Sample-Rate": str(rate), "X-Duration-Sec": f"{samples / rate:.3f}"},
        )

    @app.post("/v1/measure-take")
    async def analyze(
        audio: UploadFile = File(..., description="One voice take (any libsndfile format)."),
        extended: bool = Form(False, description="Also the first formant, jitter, shimmer, HNR and CPPS (slow)."),
    ) -> dict:
        data = await audio.read()
        try:
            async with limit:
                return await asyncio.get_running_loop().run_in_executor(analysts, analyze_bytes, data, extended)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            log.exception("analysis failed")
            raise HTTPException(500, f"analysis failed: {exc}") from exc

    @app.post("/v1/match-effect", status_code=202)
    async def fit_start(
        original: list[UploadFile] = File(..., description="Original takes, with the effect to copy (1-8)."),
        synthesized: list[UploadFile] = File(..., description="Takes of the new voice, without effect (1-8)."),
        iterations: int = Form(FitOptions.iterations),
        population: int = Form(FitOptions.population),
        max_blocks: int = Form(FitOptions.max_blocks),
        penalty: float = Form(FitOptions.penalty),
        block_cost: float = Form(FitOptions.block_cost),
        blocks: str | None = Form(None, description="Comma-separated blocks the search may use; default all."),
        pitch_range: float | None = Form(None, description="Fixed pitch range, 0 = monotone; default searched."),
        sigma: float = Form(FitOptions.sigma),
        seed: int = Form(FitOptions.seed),
    ) -> dict:
        if not fit_ready():
            raise HTTPException(503, "the style model is not installed (VOICE_FX_STYLE_MODEL)")
        try:
            allowed = tuple(b.strip() for b in blocks.split(",") if b.strip()) if blocks is not None else None
            options = FitOptions(iterations=iterations, population=population, max_blocks=max_blocks, penalty=penalty,
                                 block_cost=block_cost, blocks=allowed, pitch_range=pitch_range, sigma=sigma,
                                 seed=seed).check()
            payload = {"options": options, "original": [], "synthesized": []}
            for key, files in (("original", original), ("synthesized", synthesized)):
                for upload in files:
                    payload[key].append(decode(await upload.read()))
            check_inputs(payload["original"], payload["synthesized"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return fits.submit(payload)

    @app.get("/v1/match-effect/{job_id}")
    def fit_status(job_id: str) -> dict:
        job = fits.get(job_id)
        if job is None:
            raise HTTPException(404, "no such fit (finished fits are kept until the service restarts)")
        return job

    @app.delete("/v1/match-effect/{job_id}")
    def fit_cancel(job_id: str) -> dict:
        job = fits.cancel(job_id)
        if job is None:
            raise HTTPException(404, "no such fit")
        return job

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(), host="0.0.0.0", port=int(os.environ.get("VOICE_FX_PORT", "8098")), log_level="info")


if __name__ == "__main__":
    main()
