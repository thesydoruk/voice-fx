import json
import math

import numpy as np
import parselmouth
import pytest
from parselmouth.praat import call
from scipy.signal import sosfilt, welch
from test_app import RATE, median_pitch, voice, wav_bytes

from voice_fx_server.effect import EffectParams, creature
from voice_fx_server.steps import STEPS, check_chain, run_chain


def shelf_sos(kind: str, freq: float, gain_db: float, rate: int) -> np.ndarray:
    """RBJ cookbook shelf, slope 1: the filter the creature effect used before pedalboard."""
    a = 10 ** (gain_db / 40)
    w = 2 * math.pi * freq / rate
    alpha = math.sin(w) / 2 * math.sqrt(2)
    c, root = math.cos(w), 2 * math.sqrt(a) * alpha
    sign = 1 if kind == "low" else -1
    b = [a * ((a + 1) - sign * (a - 1) * c + root), sign * 2 * a * ((a - 1) - sign * (a + 1) * c),
         a * ((a + 1) - sign * (a - 1) * c - root)]
    d = [(a + 1) + sign * (a - 1) * c + root, -sign * 2 * ((a - 1) + sign * (a + 1) * c),
         (a + 1) + sign * (a - 1) * c - root]
    return np.array([[*(x / d[0] for x in b), *(x / d[0] for x in d)]])


def old_creature(samples: np.ndarray, rate: int, p: EffectParams) -> np.ndarray:
    """The creature effect as it was written before chains (2026-12-03), kept as the reference."""
    rms_in = float(np.sqrt(np.mean(samples**2)))
    sound = parselmouth.Sound(samples, sampling_frequency=rate)
    median = call(sound.to_pitch(pitch_floor=60.0, pitch_ceiling=500.0), "Get quantile", 0, 0, 0.5, "Hertz")
    voiced = median == median and median > 0
    target = median * p.pitch if voiced else 0.0
    fit = lambda v: v[: len(samples)] if len(v) >= len(samples) else np.pad(v, (0, len(samples) - len(v)))  # noqa: E731
    out = fit(call(sound, "Change gender", 60.0, 500.0, p.formant, target, 1.0, 1.0).values[0])
    if voiced and p.sub_db > -60.0:
        low = max(target / 2, 45.0)
        out = out + fit(call(sound, "Change gender", 60.0, 500.0, p.formant, low, 1.0, 1.0).values[0]) * 10 ** (p.sub_db / 20)
    peak = float(np.max(np.abs(out))) or 1.0
    out = np.tanh(out / peak * p.drive) / math.tanh(p.drive)
    out = sosfilt(shelf_sos("low", 180, 4, rate), out)
    out = sosfilt(shelf_sos("high", 5000, -3, rate), out)
    out = out * (rms_in / (float(np.sqrt(np.mean(out**2))) or 1.0))
    peak = float(np.max(np.abs(out)))
    return out / peak * 0.98 if peak > 0.98 else out


#: Steps that resynthesise through Praat's "Change gender", which is not repeatable sample for sample.
PRAAT_RESYNTHESIS = {"voice"}


def band_share(wave: np.ndarray, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(wave)) ** 2
    freqs = np.fft.rfftfreq(len(wave), 1 / RATE)
    return float(spectrum[(freqs >= low) & (freqs <= high)].sum() / spectrum.sum())


def log_spectrum(wave: np.ndarray) -> np.ndarray:
    return np.log10(welch(wave, RATE, nperseg=1024)[1] + 1e-12)


def test_creature_as_a_chain_sounds_as_it_did_before():
    # Praat's "Change gender" is not repeatable sample for sample (two runs of the old code
    # differ by up to 0.4 of full scale), so the two are compared by spectrum and pitch.
    source = voice()
    for params in (EffectParams(), EffectParams(0.78, 0.85, -9, 2.0)):
        new, old = creature(source, RATE, params), old_creature(source, RATE, params)
        # Same settings: 0.994-0.9999 over repeated runs; formant 0.95 instead of 0.86 drops it to 0.81.
        assert np.corrcoef(log_spectrum(new), log_spectrum(old))[0, 1] > 0.98
        assert median_pitch(new) == pytest.approx(median_pitch(old), rel=0.01)
        assert np.sqrt(np.mean(new**2)) == pytest.approx(np.sqrt(np.mean(old**2)), rel=0.01)


@pytest.mark.parametrize("name", sorted(STEPS))
def test_every_step_keeps_length_and_level(name):
    source = voice(seconds=1.0)
    chain = check_chain([{"type": name}])
    first = run_chain(source, RATE, chain)
    assert len(first) == len(source)
    assert np.sqrt(np.mean(first**2)) == pytest.approx(np.sqrt(np.mean(source**2)), rel=0.02)
    assert np.max(np.abs(first)) <= 0.98 + 1e-9
    if name not in PRAAT_RESYNTHESIS:
        assert np.array_equal(first, run_chain(source, RATE, chain))


@pytest.mark.parametrize("name", sorted(STEPS))
def test_every_step_passes_silence(name):
    assert not run_chain(np.zeros(RATE // 2), RATE, check_chain([{"type": name}])).any()


def test_band_keeps_the_telephone_band():
    noise = np.random.default_rng(5).normal(0, 0.1, RATE)
    out = run_chain(noise, RATE, check_chain([{"type": "band", "low_hz": 300, "high_hz": 3400, "order": 6}]))
    assert band_share(noise, 300, 3400) < 0.35
    assert band_share(out, 300, 3400) > 0.9


def test_monotone_voice_flattens_the_pitch():
    t = np.arange(int(RATE * 1.5)) / RATE
    glide = 0.3 * np.sin(2 * np.pi * np.cumsum(110 + 60 * t / t[-1]) / RATE)
    f0 = lambda w: parselmouth.Sound(w, sampling_frequency=RATE).to_pitch(pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]  # noqa: E731
    before, after = f0(glide), f0(run_chain(glide, RATE, check_chain([{"type": "voice", "range": 0}])))
    assert np.ptp(before[before > 0]) > 40
    assert np.ptp(after[after > 0]) < 8
    assert median_pitch(voice()) == pytest.approx(120, rel=0.03)


def test_whisper_replaces_the_voice_with_breath():
    def harmonicity(wave: np.ndarray) -> float:
        return call(parselmouth.Sound(wave, sampling_frequency=RATE).to_harmonicity_cc(), "Get mean", 0, 0)

    out = run_chain(voice(), RATE, check_chain([{"type": "whisper", "level_db": 0, "dry": 0}]))
    assert harmonicity(voice()) > 40
    assert harmonicity(out) < 10


def test_reverb_leaves_a_tail_after_the_voice_stops():
    source = np.concatenate([voice(seconds=0.5), np.zeros(RATE // 2)])
    out = run_chain(source, RATE, check_chain([{"type": "reverb", "room_size": 0.8, "mix": 0.5}]))
    assert np.sqrt(np.mean(out[-RATE // 4 :] ** 2)) > 1e-3


@pytest.mark.parametrize(
    "chain",
    [[], "voice", [{"type": "flanger"}], [{"type": "voice", "formant": 3}], [{"type": "voice", "speed": 1}],
     [{"type": "shelf", "kind": "middle"}], [{"type": "ring", "freq": "fast"}], [{"type": "ring", "freq": float("nan")}],
     [{"type": "drive"}] * 25],
)
def test_bad_chains_are_refused(chain):
    with pytest.raises(ValueError):
        check_chain(chain)


def test_the_route_runs_a_chain_and_refuses_a_bad_one(client):
    source = voice()
    chain = [{"type": "band", "low_hz": 300, "high_hz": 3400}, {"type": "drive", "amount": 2}]
    response = client.post("/v1/effect", files={"audio": ("take.wav", wav_bytes(source), "audio/wav")},
                           data={"chain": json.dumps(chain)})
    assert response.status_code == 200
    for bad in ("not json", json.dumps([{"type": "flanger"}])):
        response = client.post("/v1/effect", files={"audio": ("take.wav", wav_bytes(source), "audio/wav")}, data={"chain": bad})
        assert response.status_code == 400


def test_info_lists_the_steps(client):
    steps = client.get("/info").json()["steps"]
    assert set(steps) == set(STEPS) and steps["reverb"]["room_size"]["default"] == 0.5
