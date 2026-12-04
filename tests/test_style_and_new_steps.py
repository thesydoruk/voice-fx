import numpy as np
import pytest
from test_app import RATE, voice

from voice_fx_server.steps import check_chain, run_chain


def level_at(wave: np.ndarray, freq: float) -> float:
    spectrum = np.abs(np.fft.rfft(wave * np.hanning(len(wave))))
    return float(spectrum[int(round(freq * len(wave) / RATE))])


def test_peak_boosts_around_its_frequency():
    t = np.arange(RATE) / RATE
    tones = 0.1 * (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 4000 * t))
    from voice_fx_server.filters import peak

    out = peak(tones, RATE, {"freq": 1000.0, "gain_db": 12.0, "q": 2.0})
    assert 20 * np.log10(level_at(out, 1000) / level_at(tones, 1000)) == pytest.approx(12.0, abs=0.5)
    assert 20 * np.log10(level_at(out, 4000) / level_at(tones, 4000)) == pytest.approx(0.0, abs=1.0)


def test_chorus_keeps_length_and_smears():
    x = voice()
    out = run_chain(x, RATE, check_chain([{"type": "chorus", "mix": 0.6}]))
    assert len(out) == len(x)
    assert 0.5 < np.corrcoef(out, x)[0, 1] < 0.99


def test_style_network_loads_its_own_weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from voice_fx_server import style

    net = style._network()
    weights = {k: v for k, v in net.state_dict().items()}
    checkpoint = {"state_dict": {f"encoder.{k}".replace("encoder.melW", "encoder.logmel_extractor.melW"): v
                                 for k, v in weights.items()}}
    checkpoint["state_dict"]["encoder.spectrogram_extractor.stft.conv_real.weight"] = torch.zeros(1)
    checkpoint["state_dict"]["encoder.fc_side.weight"] = torch.zeros(1)
    checkpoint["state_dict"]["other.thing"] = torch.zeros(1)
    torch.save(checkpoint, tmp_path / "afx.ckpt")
    style.convert(str(tmp_path / "afx.ckpt"), str(tmp_path / "enc.pt"))
    style._encoder = None
    try:
        style.load(str(tmp_path / "enc.pt"))
        e = style.embed(voice(seconds=1.0), RATE)
    finally:
        style._encoder = None
    assert e.shape == (512,) and np.linalg.norm(e) == pytest.approx(1.0)
