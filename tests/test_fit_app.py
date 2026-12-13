import time

import numpy as np
from fastapi.testclient import TestClient
from test_app import RATE, voice, wav_bytes

from voice_fx_server.app import create_app


def files(n_orig: int = 2, n_synth: int = 1, seconds: float = 1.0):
    take = wav_bytes(voice(seconds=seconds))
    return [("original", (f"o{i}.wav", take, "audio/wav")) for i in range(n_orig)] + [
        ("synthesized", (f"s{i}.wav", take, "audio/wav")) for i in range(n_synth)
    ]


def wait(client: TestClient, job_id: str, until=("done", "failed", "cancelled")) -> dict:
    for _ in range(200):
        job = client.get(f"/v1/match-effect/{job_id}").json()
        if job["status"] in until:
            return job
        time.sleep(0.02)
    raise AssertionError(f"fit stuck: {job}")


def test_fit_runs_as_a_job():
    seen = {}

    def runner(payload, progress, cancelled):
        seen.update(payload)
        progress({"stage": "search", "iteration": 1})
        return {"chain": [{"type": "band", "low_hz": 300.0, "high_hz": 3400.0, "order": 2.0}]}

    client = TestClient(create_app(fit_runner=runner, fit_ready=lambda: True))
    r = client.post("/v1/match-effect", files=files(), data={"iterations": "12", "max_blocks": "4", "blocks": "band, peak",
                                                     "pitch_range": "0", "sigma": "0.1"})
    assert r.status_code == 202
    job = wait(client, r.json()["id"])
    assert job["status"] == "done" and job["result"]["chain"][0]["type"] == "band"
    assert job["progress"] == {"stage": "search", "iteration": 1}
    assert len(seen["original"]) == 2 and len(seen["synthesized"]) == 1
    o = seen["options"]
    assert (o.iterations, o.max_blocks, o.blocks, o.pitch_range, o.sigma) == (12, 4, ("band", "peak"), 0.0, 0.1)
    assert o.penalty == 0.03 and o.population == 16  # left out: the defaults
    wave, rate = seen["original"][0]
    assert rate == RATE and isinstance(wave, np.ndarray)


def test_failed_and_cancelled_fits_say_so():
    def boom(payload, progress, cancelled):
        raise RuntimeError("no luck")

    client = TestClient(create_app(fit_runner=boom, fit_ready=lambda: True))
    job = wait(client, client.post("/v1/match-effect", files=files()).json()["id"])
    assert job["status"] == "failed" and "no luck" in job["error"]

    def slow(payload, progress, cancelled):
        while not cancelled():
            time.sleep(0.01)
        raise InterruptedError

    client = TestClient(create_app(fit_runner=slow, fit_ready=lambda: True))
    job_id = client.post("/v1/match-effect", files=files()).json()["id"]
    wait(client, job_id, until=("running",))
    assert client.delete(f"/v1/match-effect/{job_id}").status_code == 200
    assert wait(client, job_id)["status"] == "cancelled"


def test_fit_refuses_bad_requests():
    client = TestClient(create_app(fit_runner=lambda *a, **k: {}, fit_ready=lambda: True))
    assert client.post("/v1/match-effect", files=files(seconds=0.2)).status_code == 400  # shorter than 0.5 s
    assert client.post("/v1/match-effect", files=files(n_orig=9)).status_code == 400
    assert client.post("/v1/match-effect", files=files(), data={"penalty": "2"}).status_code == 400
    assert client.post("/v1/match-effect", files=files(), data={"blocks": "band,wobble"}).status_code == 400
    assert client.post("/v1/match-effect", files=files(), data={"pitch_range": "-1"}).status_code == 400
    assert client.post("/v1/match-effect", files=files(n_synth=0)).status_code == 422
    assert client.get("/v1/match-effect/nope").status_code == 404
    assert client.delete("/v1/match-effect/nope").status_code == 404


def test_fit_needs_the_model():
    client = TestClient(create_app(fit_runner=lambda *a, **k: {}, fit_ready=lambda: False))
    assert client.post("/v1/match-effect", files=files()).status_code == 503
    info = client.get("/info").json()
    assert info["match_effect"]["available"] is False and "band" in info["match_effect"]["blocks"]
    assert {"peak", "chorus"} <= set(info["steps"])


def test_fits_run_side_by_side_when_asked(monkeypatch):
    import threading

    monkeypatch.setenv("VOICE_FX_FIT_PARALLEL", "2")
    both = threading.Barrier(2, timeout=5)

    def runner(payload, progress, cancelled):
        both.wait()  # passes only while the other fit is running too
        return {"chain": []}

    client = TestClient(create_app(fit_runner=runner, fit_ready=lambda: True))
    ids = [client.post("/v1/match-effect", files=files()).json()["id"] for _ in range(2)]
    assert [wait(client, job_id)["status"] for job_id in ids] == ["done", "done"]
    assert client.get("/info").json()["match_effect"]["parallel"] == 2
