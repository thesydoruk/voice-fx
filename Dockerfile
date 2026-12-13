# syntax=docker/dockerfile:1.7

# --- the AFx-Rep encoder for POST /v1/match-effect, cut out of the published checkpoint -----
# csteinmetz1/afx-rep (Apache-2.0), pinned to a revision and checked by sha256. The 1.1 GB
# Lightning checkpoint stays in this stage; the image gets the ~300 MB encoder.
FROM python:3.12-slim AS weights
ARG AFX_REVISION=6582cb5414094146759319819a4242967ecc7e39
ARG AFX_SHA256=3587c4f3a1a8ecbc53b8023c480a0e6ff80719bcc26ce6ee6d08b8daf41d75d4
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install numpy
RUN curl -sSfL -o /tmp/afx-rep.ckpt "https://huggingface.co/csteinmetz1/afx-rep/resolve/${AFX_REVISION}/afx-rep.ckpt" \
 && echo "${AFX_SHA256}  /tmp/afx-rep.ckpt" | sha256sum -c -
COPY src/voice_fx_server/style.py /tmp/style.py
RUN mkdir -p /out && python /tmp/style.py convert /tmp/afx-rep.ckpt /out/afx-rep-encoder.pt && rm /tmp/afx-rep.ckpt

# --- the service ---------------------------------------------------------------------------
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VOICE_FX_STYLE_MODEL=/opt/voice-fx/afx-rep-encoder.pt

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# torch from the CPU index by default: from PyPI it would bring the CUDA build (gigabytes).
# compose.gpu.yml builds with the CUDA 12.8 index instead, for effect matching on a video card.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url ${TORCH_INDEX} torch torchaudio
# Dependencies first, against an empty package, so a code change rebuilds in seconds.
COPY pyproject.toml README.md ./
RUN --mount=type=cache,target=/root/.cache/pip \
    mkdir -p src/voice_fx_server && touch src/voice_fx_server/__init__.py \
 && pip install ".[fit]"
COPY --from=weights /out/afx-rep-encoder.pt /opt/voice-fx/afx-rep-encoder.pt
COPY src ./src
# `build/` still holds the empty package from the step above, and setuptools keeps the
# newer file: without removing it the real `__init__.py` never reaches the wheel.
RUN rm -rf build \
 && pip install --no-deps --force-reinstall . \
 && python -c "import voice_fx_server.app, voice_fx_server; print(voice_fx_server.__version__)"

EXPOSE 8098
CMD ["voice-fx-server"]
