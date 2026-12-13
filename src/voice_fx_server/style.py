"""How a recording was processed, as a vector: the AFx-Rep encoder (Steinmetz et al., ST-ITO).

AFx-Rep is a PANNs CNN14 trained to tell audio effects apart, not words or speakers: two
takes of one character with the same radio or robot treatment land close together, the same
voice clean lands far away. The style distance is ``1 - cos`` of two unit vectors (0 = the
same processing).

Only the encoder is used, for inference. The network below follows ``st_ito/models/panns.py``
(Apache-2.0, adapted from audioset_tagging_cnn, MIT) with the training-only parts left out;
the short-time spectrum uses ``torch.stft`` where the original used a convolution with the
same periodic Hann DFT, and the mel matrix is the checkpoint's own. Weights: the
``csteinmetz1/afx-rep`` checkpoint (Apache-2.0), cut down to the encoder by
``python -m voice_fx_server.style convert <afx-rep.ckpt> <out.pt>`` at image build.

torch is imported on first use, so the effect and analysis routes never load it.

The encoder runs on the processor or on a video card (``VOICE_FX_DEVICE``: ``cpu``, ``cuda``
or ``auto``). The card gives the same vectors (distances agree to the fifth decimal in
float32, measured 2026-12-13 on an RTX 5090) about 350 times faster when the candidates of
one take go through it as one batch: :func:`embed_rows`.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np

log = logging.getLogger(__name__)

MODEL_RATE = 48000
WINDOW, HOP, MELS = 2048, 1024, 128
DEFAULT_PATH = "/opt/voice-fx/afx-rep-encoder.pt"
#: Names the model in results, so a stored effect says what it was fitted against.
MODEL_ID = "afx-rep-6582cb5"
DEVICES = ("cpu", "cuda", "auto")
#: Seconds of audio in one batch on the card: 16 takes of 15 s took 1.9 GB of its memory.
BATCH_SEC = 240.0


def wanted_device() -> str:
    """``VOICE_FX_DEVICE``: ``cpu`` (default), ``cuda`` (fail without a card) or ``auto``
    (the card when torch sees one with room for the model, the processor otherwise)."""
    value = os.environ.get("VOICE_FX_DEVICE", "").strip().lower() or "cpu"
    if value not in DEVICES:
        raise ValueError(f"VOICE_FX_DEVICE must be one of {DEVICES}")
    return value


def batch_seconds() -> float:
    value = os.environ.get("VOICE_FX_FIT_BATCH_SEC", "")
    return float(value) if value else BATCH_SEC


def model_path() -> str:
    return os.environ.get("VOICE_FX_STYLE_MODEL", DEFAULT_PATH)


def available() -> bool:
    return os.path.isfile(model_path())


def _network():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ConvBlock(nn.Module):
        def __init__(self, inputs: int, outputs: int):
            super().__init__()
            self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1, bias=False)
            self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(outputs)
            self.bn2 = nn.BatchNorm2d(outputs)

        def forward(self, x, pool):
            x = F.relu_(self.bn2(self.conv2(F.relu_(self.bn1(self.conv1(x))))))
            return F.avg_pool2d(x, kernel_size=pool)

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("melW", torch.zeros(WINDOW // 2 + 1, MELS))
            self.register_buffer("window", torch.hann_window(WINDOW, periodic=True), persistent=False)
            widths = [1, 64, 128, 256, 512, 1024, 2048]
            for i in range(6):
                setattr(self, f"conv_block{i + 1}", ConvBlock(widths[i], widths[i + 1]))
            self.fc_mid = nn.Linear(2048, 512)

        def forward(self, wave):  # (batch, samples) at MODEL_RATE
            spec = torch.stft(wave, WINDOW, HOP, WINDOW, self.window, center=True, pad_mode="reflect", return_complex=True)
            power = spec.abs().pow(2).transpose(1, 2)  # (batch, frames, bins)
            logmel = 10 * torch.log10(torch.clamp(power @ self.melW, min=1e-10))
            x = (logmel.clamp(-80, 40) + 80) / 120 * 2 - 1  # the model's "minmax" input norm
            x = x.unsqueeze(1)
            for i in range(5):
                x = getattr(self, f"conv_block{i + 1}")(x, (2, 2))
            x = self.conv_block6(x, (1, 1)).mean(dim=3)
            return self.fc_mid(x.max(dim=2).values + x.mean(dim=2))

    return Encoder()


_encoder = None
_device = "cpu"


def load(path: str | None = None, threads: int | None = None, device: str = "cpu"):
    """The encoder, loaded once per process. ``device`` as :func:`wanted_device` gives it:
    ``auto`` falls back to the processor when there is no card or no room on it."""
    global _encoder, _device
    if _encoder is None:
        import torch

        if threads:
            torch.set_num_threads(threads)
        model = _network()
        model.load_state_dict(torch.load(path or model_path(), map_location="cpu", weights_only=True))
        model = model.eval()
        _device = "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("VOICE_FX_DEVICE=cuda, but torch sees no video card")
        if device in ("cuda", "auto") and torch.cuda.is_available():
            try:
                model = model.cuda()
                _device = "cuda"
            except torch.cuda.OutOfMemoryError:
                if device == "cuda":
                    raise
                log.warning("no room for the style model on the video card: using the processor")
        _encoder = model
    return _encoder


def device_in_use() -> str:
    """Where this process's encoder is now: ``cuda`` or ``cpu``."""
    return _device


def _forward(x, rate: int):
    """Unit vectors (float64 numpy) of a batch of equal-length rows already on the model's device."""
    import torch
    import torchaudio

    # The resampler is st_ito's own: AFx-Rep hears the difference between resamplers
    # (cosine 0.94 against scipy's polyphase one on 22 kHz takes).
    if rate != MODEL_RATE:
        x = torchaudio.functional.resample(x, int(rate), MODEL_RATE)
    x = x / x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    e = torch.nan_to_num(_encoder(x).double())
    norm = e.norm(dim=1, keepdim=True)
    return (e / torch.where(norm > 0, norm, torch.ones_like(norm))).cpu().numpy()


def embed(wave: np.ndarray, rate: int) -> np.ndarray:
    """Unit-length style vector of mono float samples."""
    return embed_rows(np.asarray(wave, dtype=np.float32)[None, :], rate)[0]


def embed_rows(rows: np.ndarray, rate: int, budget_sec: float | None = None, before=None) -> np.ndarray:
    """Unit-length style vectors of equal-length takes, one per row.

    ``before(tensor, part)`` may finish the rows on the encoder's device first (the end of
    their effect chains, ``cardsteps.finish``); ``part`` is the slice of rows it was given.

    On the card the rows go through in batches of at most ``budget_sec`` seconds of audio
    (default :func:`batch_seconds`). When the card runs out of memory the batch is halved; when
    a single row does not fit either, the encoder moves to the processor for good and says so:
    the vectors are the same, so a fit can finish there.
    """
    global _encoder, _device
    import torch

    load()
    rows = np.asarray(rows, dtype=np.float32)
    if _device == "cpu":
        with torch.no_grad():
            x = torch.from_numpy(rows)
            if before is not None:
                x = before(x, slice(0, len(rows)))
            return np.concatenate([_forward(row[None, :], rate) for row in x])
    seconds = rows.shape[1] / rate
    step = max(1, min(len(rows), int((budget_sec or batch_seconds()) // max(seconds, 1e-6))))
    out: list[np.ndarray] = []
    done = 0
    while done < len(rows):
        try:
            with torch.no_grad():
                x = torch.from_numpy(rows[done:done + step]).cuda()
                if before is not None:
                    x = before(x, slice(done, done + step))
                out.append(_forward(x, rate))
            done += step
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if step > 1:
                step //= 2
                continue
            log.warning("the video card is out of memory: the style model moves to the processor")
            _encoder = _encoder.cpu()
            _device = "cpu"
            torch.cuda.empty_cache()
            rest = None if before is None else (lambda x, part, at=done: before(x, slice(at + part.start, at + part.stop)))
            return np.concatenate([*out, embed_rows(rows[done:], rate, before=rest)])
    return np.concatenate(out)


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(1.0 - a @ b)


def convert(checkpoint: str, out: str) -> None:
    """Keep the encoder's weights of a Lightning checkpoint (the STFT convolutions dropped)."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    keep = {}
    for key, value in state.items():
        if not key.startswith("encoder.") or "spectrogram_extractor" in key:
            continue
        name = key.removeprefix("encoder.").replace("logmel_extractor.melW", "melW")
        if name.startswith(("bn0.", "fc_side.")):
            continue  # unused: input norm is minmax, mono input has no side
        keep[name] = value
    model = _network()
    model.load_state_dict(keep)  # strict: fails here if the checkpoint does not fit
    torch.save(keep, out)


if __name__ == "__main__":
    if sys.argv[1:2] == ["convert"] and len(sys.argv) == 4:
        convert(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: python -m voice_fx_server.style convert <afx-rep.ckpt> <out.pt>")
