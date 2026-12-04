"""The "creature" effect by its four numbers: the API's form before effects became chains.

A request without a ``chain`` still sends ``formant``, ``pitch``, ``sub_db`` and ``drive``;
they make this chain (``steps.py``), which gives the same samples the effect gave as a single
function:

1. Praat's "Change gender" scales the formants and the pitch median; a layer an octave below
   the new pitch is mixed in at ``sub_db`` (skipped for a clip with no measurable pitch).
2. Soft saturation (``drive``), a low shelf up and a high shelf down.
3. The loudness (RMS) of the input is restored and peaks are kept under full scale.

Rated blind on 8 lines of two Fallout 4 super mutant voices (2026-12-03): over a finished
Ukrainian take, formant 0.86 / pitch 0.94 / sub -14 dB / drive 1.2 was picked for 5 lines,
the stronger 0.78 / 0.85 / -9 / 2.0 for one, the unprocessed take for none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .steps import check_chain, run_chain


@dataclass(frozen=True)
class EffectParams:
    #: Formant scale; below 1 lengthens the vocal tract.
    formant: float = 0.86
    #: Scale of the pitch median.
    pitch: float = 0.94
    #: Level of the layer an octave below, in dB; -60 or less turns it off.
    sub_db: float = -14.0
    #: Saturation; near 0 is clean.
    drive: float = 1.2

    def chain(self) -> list[dict]:
        return check_chain([
            {"type": "voice", "formant": self.formant, "pitch": self.pitch, "sub_db": self.sub_db},
            {"type": "drive", "amount": self.drive},
            {"type": "shelf", "kind": "low", "freq": 180, "gain_db": 4},
            {"type": "shelf", "kind": "high", "freq": 5000, "gain_db": -3},
        ])

    def check(self) -> None:
        self.chain()


def creature(samples: np.ndarray, rate: int, params: EffectParams) -> np.ndarray:
    """The effect on mono float samples; the answer has the same number of samples."""
    return run_chain(samples, rate, params.chain())
