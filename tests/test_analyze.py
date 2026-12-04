import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from voice_fx_server.analyze import ANALYZER, analyze
from voice_fx_server.app import create_app

RATE = 22050


def voice(f0: float = 120.0, seconds: float = 1.5, rolloff: float = 2.0, rate: int = RATE) -> np.ndarray:
    """Harmonics of `f0` falling off as 1/n^rolloff: the lower the rolloff, the brighter."""
    t = np.arange(int(rate * seconds)) / rate
    wave = sum(np.sin(2 * np.pi * f0 * n * t) / n**rolloff for n in range(1, int(4000 / f0)))
    return 0.3 * wave / np.max(np.abs(wave))


def wav_bytes(wave: np.ndarray, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, wave, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(max_parallel=2)) as test_client:
        yield test_client


@pytest.mark.parametrize("f0", [70.0, 120.0, 240.0, 450.0])
def test_the_pitch_of_a_steady_voice_is_found(f0):
    features = analyze(voice(f0), RATE)
    assert features["f0_median_hz"] == pytest.approx(f0, rel=0.02)
    assert features["f0_p10_hz"] <= features["f0_median_hz"] <= features["f0_p90_hz"]
    assert features["voiced_ratio"] > 0.9 and features["f0_sd_st"] < 0.5


def test_a_voice_with_stronger_overtones_is_brighter_in_every_measure():
    dull, bright = analyze(voice(rolloff=2.5), RATE), analyze(voice(rolloff=1.0), RATE)
    assert bright["brightness_db"] > dull["brightness_db"] + 3
    assert bright["alpha_db"] > dull["alpha_db"] + 3
    assert bright["centroid_hz"] > dull["centroid_hz"]
    assert bright["slope_db_oct"] > dull["slope_db_oct"]
    assert bright["hammarberg_db"] < dull["hammarberg_db"]
    assert bright["f0_median_hz"] == pytest.approx(dull["f0_median_hz"], rel=0.01)


def test_the_numbers_do_not_depend_on_the_rate_of_the_file():
    here, there = analyze(voice(), RATE), analyze(voice(rate=44100), 44100)
    assert there["f0_median_hz"] == pytest.approx(here["f0_median_hz"], rel=0.01)
    assert there["brightness_db"] == pytest.approx(here["brightness_db"], abs=0.3)


def test_the_level_of_the_take_changes_nothing_but_what_counts_as_silence():
    loud, soft = analyze(voice(), RATE), analyze(voice() * 0.25, RATE)
    assert soft["f0_median_hz"] == pytest.approx(loud["f0_median_hz"], rel=0.01)
    assert soft["brightness_db"] == pytest.approx(loud["brightness_db"], abs=0.05)


def test_hiss_between_the_words_does_not_brighten_the_voice():
    hiss = np.random.default_rng(3).normal(0, 0.1, RATE)
    alone = analyze(voice(), RATE)
    mixed = analyze(np.concatenate([voice(), hiss, voice()]), RATE)
    assert mixed["brightness_db"] == pytest.approx(alone["brightness_db"], abs=0.5)
    assert mixed["voiced_ratio"] < 0.8


def test_too_little_voice_gives_no_measures():
    assert analyze(np.zeros(RATE), RATE) is None
    assert analyze(np.random.default_rng(1).normal(0, 0.1, RATE), RATE) is None
    assert analyze(voice(seconds=0.05), RATE) is None


def test_the_slow_measures_come_only_when_asked():
    assert not {"f1_hz", "jitter", "shimmer", "hnr_db", "cpps_db"} & set(analyze(voice(), RATE))
    asked = analyze(voice(), RATE, extended=True)
    assert asked["hnr_db"] > 20 and asked["cpps_db"] > 0
    assert asked["jitter"] < 0.01 and asked["shimmer"] < 0.05 and asked["f1_hz"] > 100


def test_analyze_answers_with_the_analyzer_and_the_measures(client):
    response = client.post("/v1/measure-take", files={"audio": ("take.wav", wav_bytes(voice(200.0)), "audio/wav")})
    assert response.status_code == 200
    body = response.json()
    assert body["analyzer"] == ANALYZER == client.get("/info").json()["analyzer"]
    assert body["sample_rate"] == RATE and body["duration_sec"] == pytest.approx(1.5, abs=0.01)
    assert body["features"]["f0_median_hz"] == pytest.approx(200, rel=0.02)
    assert all(value is None or isinstance(value, int | float) for value in body["features"].values())
    more = client.post(
        "/v1/measure-take",
        files={"audio": ("take.wav", wav_bytes(voice(200.0)), "audio/wav")},
        data={"extended": "true"},
    )
    assert "hnr_db" in more.json()["features"] and "hnr_db" not in body["features"]


def test_analyze_of_a_take_without_a_voice_is_an_answer_not_an_error(client):
    for wave in (np.zeros(RATE), voice(seconds=0.01), np.zeros(0)):
        response = client.post("/v1/measure-take", files={"audio": ("take.wav", wav_bytes(wave), "audio/wav")})
        assert response.status_code == 200 and response.json()["features"] is None


def test_analyze_refuses_what_is_not_audio(client):
    assert client.post("/v1/measure-take", files={"audio": ("x.wav", b"not audio", "audio/wav")}).status_code == 400
    assert client.post("/v1/measure-take").status_code == 422
