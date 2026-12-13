import numpy as np
import pytest
from test_app import RATE, voice

from voice_fx_server import fitspace
from voice_fx_server.steps import TAIL, check_chain, run_chain, run_steps, split_tail

torch = pytest.importorskip("torch")
from voice_fx_server import cardsteps  # noqa: E402


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def test_split_tail_takes_the_ending_in_order():
    chain = check_chain([{"type": "band", "low_hz": 300}, {"type": "chorus"}, {"type": "reverb"}, {"type": "noise"}])
    head, tail = split_tail(chain)
    assert [s["type"] for s in head] == ["band"] and [s["type"] for s in tail] == ["chorus", "reverb", "noise"]
    # out of order, or twice: only the part that is in order goes to the card
    head, tail = split_tail(check_chain([{"type": "reverb"}, {"type": "echo"}, {"type": "echo"}]))
    assert [s["type"] for s in head] == ["reverb", "echo"] and [s["type"] for s in tail] == ["echo"]
    assert split_tail(check_chain([{"type": "drive"}])) == (check_chain([{"type": "drive"}]), [])


def test_every_fitted_chain_ends_in_a_tail_the_card_can_do():
    rng = np.random.default_rng(3)
    for _ in range(300):
        chain = fitspace.to_chain(fitspace.gate(rng.random(len(fitspace.KNOBS))), RATE, with_voice=False)
        head, _ = split_tail(chain)
        assert not {s["type"] for s in head} & set(TAIL)


@pytest.mark.parametrize("rate", [22050, 44100])
def test_the_card_finishes_a_chain_as_the_processor_does(rate):
    """Random chains of the fitter, a batch at a time: head on numpy, the rest on torch."""
    rng = np.random.default_rng(5)
    t = np.arange(int(rate * 1.3)) / rate
    takes = [np.interp(t * RATE, np.arange(len(v)), v) for v in (voice(110.0, 1.5), voice(170.0, 1.5))]
    worst32 = worst64 = 0.0
    seen = set()
    for x in takes:
        chains = []
        while len(chains) < 12:
            u = fitspace.gate(rng.random(len(fitspace.KNOBS)))
            chain = fitspace.to_chain(u, rate, with_voice=False)
            if chain:
                chains.append(check_chain(chain))
        want = np.stack([run_chain(x, rate, chain) for chain in chains])
        heads = np.stack([run_steps(x, rate, split_tail(chain)[0]) for chain in chains])
        tails = [split_tail(chain)[1] for chain in chains]
        seen |= {s["type"] for tail in tails for s in tail}
        loud = [rms(x)] * len(chains)
        got64 = cardsteps.finish_numpy(heads, rate, tails, loud)
        got32 = cardsteps.finish_numpy(heads.astype(np.float32), rate, tails, loud)
        worst64 = max(worst64, float(np.abs(got64 - want.astype(np.float32)).max()))
        worst32 = max(worst32, float(np.abs(got32 - want).max()))
    assert seen == set(TAIL)
    # float32 out: equal to the processor's samples at float32's own step
    assert worst64 < 2e-7
    # float32 in as well, as the fit sends them: still far under a 16-bit step (3e-5)
    assert worst32 < 2e-6


def test_a_silent_take_stays_as_it_is():
    silent = np.zeros((1, 2000), dtype=np.float32)
    out = cardsteps.finish_numpy(silent, RATE, [check_chain([{"type": "noise", "level_db": -30}])], [0.0])
    assert not out.any()
