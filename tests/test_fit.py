import numpy as np
import pytest
from test_app import RATE, voice

from voice_fx_server import fitspace
from voice_fx_server.fit import FitOptions, check_inputs, common_rate, fit
from voice_fx_server.steps import check_chain, run_chain


def bands(wave: np.ndarray, rate: int) -> np.ndarray:
    """A stand-in for AFx-Rep: the log energy in 24 bands, unit length after centring."""
    spectrum = np.abs(np.fft.rfft(wave)) ** 2
    freqs = np.fft.rfftfreq(len(wave), 1 / rate)
    edges = np.geomspace(60, rate / 2, 25)
    e = np.log10([spectrum[(freqs >= a) & (freqs < b)].sum() + 1e-9 for a, b in zip(edges, edges[1:])])
    e = e - e.mean()
    return e / (np.linalg.norm(e) or 1.0)


def test_off_vector_is_no_effect():
    off = fitspace.off_vector()
    assert fitspace.active(off) == {}
    assert fitspace.to_chain(off, RATE) == []
    assert fitspace.cost(0.3, off, 0.03, 5) == pytest.approx(0.3)


def test_gate_switches_weak_blocks_off():
    u = fitspace.off_vector()
    u[fitspace.KNOBS.index("ring_mix")] = 0.03
    u[fitspace.KNOBS.index("drive")] = 0.5
    gated = fitspace.gate(u)
    assert gated[fitspace.KNOBS.index("ring_mix")] == 0.0
    assert fitspace.active(gated) == {"drive": 0.5}
    assert [s["type"] for s in fitspace.to_chain(gated, RATE)] == ["drive"]


def test_band_is_one_block_with_sides_of_its_own():
    u = fitspace.off_vector()
    u[fitspace.KNOBS.index("low")] = 0.6
    u[fitspace.KNOBS.index("high")] = 0.98  # weak side: stays open
    gated = fitspace.gate(u)
    assert fitspace.active(gated) == {"band": 0.6}
    (step,) = fitspace.to_chain(gated, RATE)
    assert step["type"] == "band" and step["low_hz"] > 300 and step["high_hz"] == 0.0


def test_cap_costs_blocks_over_the_limit():
    u = np.full(len(fitspace.KNOBS), 0.5)
    n = len(fitspace.active(u))
    assert n > 5
    extra = fitspace.cost(0.0, u, 0.0, 5) - fitspace.cost(0.0, u, 0.0, n)
    assert extra == pytest.approx(0.05 * (n - 5))


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 48000])
def test_every_knob_vector_makes_a_valid_chain(rate):
    rng = np.random.default_rng(1)
    for _ in range(200):
        chain = fitspace.to_chain(fitspace.gate(rng.random(len(fitspace.KNOBS))), rate)
        if chain:
            check_chain(chain)


def test_common_rate_is_the_lowest():
    waves, rate = common_rate([(np.zeros(44100), 44100), (np.zeros(22050), 22050)])
    assert rate == 22050 and [len(w) for w in waves] == [22050, 22050]


def test_inputs_are_checked():
    ok = (np.zeros(RATE), RATE)
    with pytest.raises(ValueError, match="original"):
        check_inputs([], [ok])
    with pytest.raises(ValueError, match="synthesized"):
        check_inputs([ok], [(np.zeros(100), RATE)])
    with pytest.raises(ValueError, match="iterations"):
        FitOptions(iterations=0).check()


def test_fit_finds_the_band_of_a_telephone_original():
    clean = [voice(110.0, 1.2), voice(140.0, 1.0)]
    phone = check_chain([{"type": "band", "low_hz": 400, "high_hz": 2800, "order": 2}])
    originals = [(run_chain(voice(125.0, 1.1), RATE, phone), RATE), (run_chain(voice(150.0, 0.9), RATE, phone), RATE)]
    seen = []
    result = fit(originals, [(x, RATE) for x in clean], FitOptions(iterations=15, population=8),
                 embedder=bands, progress=seen.append)
    assert result["distance"]["after"] < 0.5 * result["distance"]["before"]
    check_chain(result["chain"])
    assert seen[-1]["stage"] == "search" and seen[-1]["iteration"] == len(result["history"])
    assert result["fitter"] == "cma-sparse-1" and result["rate"] == RATE
    # The band-energy stand-in cannot tell a band from a peak or a chorus, and the pitch block
    # runs Praat's "Change gender", which is not repeatable, so an open search keeps different
    # blocks from run to run. Left only the band, the search must find it.
    narrowed = fit(originals, [(x, RATE) for x in clean],
                   FitOptions(iterations=15, population=8, blocks=("band",)), embedder=bands)
    assert "band" in narrowed["blocks"]
    assert narrowed["distance"]["after"] < 0.5 * narrowed["distance"]["before"]


def test_fit_can_be_cancelled():
    x = [(voice(), RATE)]
    with pytest.raises(InterruptedError):
        fit(x, x, FitOptions(iterations=5, population=4), embedder=bands, cancelled=lambda: True)


def test_options_are_checked():
    for bad in (dict(blocks=("band", "wobble")), dict(blocks=()), dict(pitch_range=1.5), dict(sigma=0.0),
                dict(block_cost=-1.0), dict(max_blocks=0)):
        with pytest.raises(ValueError):
            FitOptions(**bad).check()
    assert FitOptions(blocks=("band", "peak"), pitch_range=0.0).check().allowed() == {"band", "peak"}


def test_fit_keeps_to_the_allowed_blocks_and_a_fixed_pitch():
    phone = check_chain([{"type": "band", "low_hz": 400, "high_hz": 2800, "order": 2}])
    originals = [(run_chain(voice(125.0, 1.1), RATE, phone), RATE)]
    result = fit(originals, [(voice(110.0, 1.2), RATE)],
                 FitOptions(iterations=8, population=8, blocks=("peak", "reverb"), pitch_range=0.0), embedder=bands)
    assert set(result["blocks"]) <= {"peak", "reverb", "pitch"} and result["blocks"]["pitch"] == 1.0
    assert result["chain"][0] == {"type": "voice", "formant": 1.0, "pitch": 1.0, "range": 0.0, "sub_db": -120.0}
    assert all(step["type"] in ("voice", "peak", "reverb") for step in result["chain"])
    assert result["options"]["blocks"] == ("peak", "reverb")


def band_rows(rows: np.ndarray, rate: int) -> np.ndarray:
    return np.stack([bands(row.astype(np.float64), rate) for row in rows])


def test_fit_with_batches_embedded_apart_from_the_workers():
    """The video card's path: the workers render, the candidates of a sample are embedded as rows."""
    phone = check_chain([{"type": "band", "low_hz": 400, "high_hz": 2800, "order": 2}])
    originals = [(run_chain(voice(125.0, 1.1), RATE, phone), RATE), (run_chain(voice(150.0, 0.9), RATE, phone), RATE)]
    clean = [(voice(110.0, 1.2), RATE), (voice(140.0, 1.0), RATE)]
    options = FitOptions(iterations=15, population=8, blocks=("band",))
    seen = []

    def rows(batch, rate):
        seen.append(batch.shape)
        return band_rows(batch, rate)

    result = fit(originals, clean, options, workers=0, batch_embedder=rows)
    assert "band" in result["blocks"] and result["distance"]["after"] < 0.5 * result["distance"]["before"]
    assert len(result["distance"]["perSample"]) == 2
    # two originals one by one, "before" and "start" as rows of two, then a row per candidate
    assert seen[:2] == [(1, len(originals[0][0])), (1, len(originals[1][0]))]
    assert seen[2][0] == 2 and {shape[0] for shape in seen[4:]} == {8}
    # the same search as the path where every worker embeds what it renders: the samples
    # differ only by float32 rounding on their way to the embedder
    same = fit(originals, clean, options, embedder=bands)
    assert result["history"] == pytest.approx(same["history"], abs=2e-4)
    assert result["distance"]["after"] == pytest.approx(same["distance"]["after"], abs=2e-4)


def test_the_card_path_finishes_chains_with_a_tail():
    """Reverb and chorus allowed: the workers stop before them, the stand-in card does them."""
    room = check_chain([{"type": "reverb", "seconds": 1.0, "mix": 0.4}])
    originals = [(run_chain(voice(125.0, 1.1), RATE, room), RATE)]
    clean = [(voice(110.0, 1.2), RATE)]
    options = FitOptions(iterations=6, population=8, blocks=("reverb", "chorus", "band"))
    result = fit(originals, clean, options, workers=0, batch_embedder=band_rows)
    same = fit(originals, clean, options, embedder=bands)
    assert result["history"] == pytest.approx(same["history"], abs=2e-4)
    assert set(result["blocks"]) <= {"reverb", "chorus", "band"}


def test_fit_renders_in_worker_processes_for_the_card():
    x = [(voice(seconds=0.6), RATE)]
    result = fit(x, x, FitOptions(iterations=2, population=4, blocks=("band",)), workers=2, batch_embedder=band_rows)
    assert len(result["history"]) == 2 and result["device"] == "cpu"
