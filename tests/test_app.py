import io

import numpy as np
import parselmouth
import pytest
import soundfile as sf

from voice_fx_server.effect import EffectParams, creature

RATE = 22050


def voice(f0: float = 120.0, seconds: float = 1.5) -> np.ndarray:
    """A harmonic tone with three formant-like peaks, standing in for a voice."""
    t = np.arange(int(RATE * seconds)) / RATE
    wave = np.zeros_like(t)
    for harmonic in range(1, 30):
        freq = f0 * harmonic
        gain = sum(np.exp(-(((freq - centre) / 180) ** 2)) for centre in (600, 1500, 2600)) + 0.02
        wave += gain * np.sin(2 * np.pi * freq * t)
    return 0.3 * wave / np.max(np.abs(wave))


def wav_bytes(wave: np.ndarray, rate: int = RATE) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, wave, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def median_pitch(wave: np.ndarray) -> float:
    f0 = parselmouth.Sound(wave, sampling_frequency=RATE).to_pitch(pitch_floor=60, pitch_ceiling=500).selected_array["frequency"]
    return float(np.median(f0[f0 > 0]))


def peak_frequency(wave: np.ndarray, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(wave * np.hanning(len(wave))))
    freqs = np.fft.rfftfreq(len(wave), 1 / RATE)
    band = (freqs >= low) & (freqs <= high)
    return float(freqs[band][np.argmax(spectrum[band])])


def test_the_effect_lowers_pitch_and_formants_and_keeps_length_and_level():
    source = voice()
    out = creature(source, RATE, EffectParams(formant=0.8, pitch=0.9, sub_db=-120, drive=0.05))
    assert len(out) == len(source)
    assert median_pitch(out) == pytest.approx(120 * 0.9, rel=0.04)
    # The strongest partial near the second formant moves down with it.
    assert peak_frequency(out, 900, 2000) < peak_frequency(source, 900, 2000) * 0.9
    assert np.sqrt(np.mean(out**2)) == pytest.approx(np.sqrt(np.mean(source**2)), rel=0.02)
    assert np.max(np.abs(out)) <= 0.98 + 1e-9


def test_silence_and_unvoiced_noise_pass_without_an_error():
    assert not creature(np.zeros(RATE), RATE, EffectParams()).any()
    noise = np.random.default_rng(1).normal(0, 0.1, RATE)
    assert len(creature(noise, RATE, EffectParams())) == RATE


def test_health_and_info(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/info").json()["defaults"] == {"formant": 0.86, "pitch": 0.94, "sub_db": -14.0, "drive": 1.2}


def test_effect_returns_audio_of_the_same_rate_and_length(client):
    source = voice()
    response = client.post("/v1/apply-effect", files={"audio": ("take.wav", wav_bytes(source), "audio/wav")})
    assert response.status_code == 200 and response.headers["content-type"] == "audio/wav"
    wave, rate = sf.read(io.BytesIO(response.content))
    assert rate == RATE == int(response.headers["x-sample-rate"]) and len(wave) == len(source)
    assert median_pitch(wave) == pytest.approx(120 * 0.94, rel=0.04)


def test_effect_refuses_bad_input(client):
    good = {"audio": ("take.wav", wav_bytes(voice()), "audio/wav")}
    assert client.post("/v1/apply-effect", files=good, data={"formant": "3"}).status_code == 400
    assert client.post("/v1/apply-effect", files=good, data={"format": "mp3"}).status_code == 400
    assert client.post("/v1/apply-effect", files={"audio": ("x.wav", b"not audio", "audio/wav")}).status_code == 400
    assert client.post("/v1/apply-effect").status_code == 422
