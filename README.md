# voice-fx-server

An HTTP service that processes and measures voice takes. It does three things for
[Transynth](https://github.com/thesydoruk/transynth), the game localization pipeline it was
written for:

- puts an effect over a voice: a chain of steps (Praat's pitch and formant change, a
  whisper made from the voice's own spectral envelope, doubling, ring modulation, a comb,
  bit crushing, filters, saturation, compression, hiss, echo, a synthetic room). Transynth
  runs it over the finished take of a speaker whose designed voice has an effect switched
  on (a super mutant, a robot, a radio voice, a ghost), after Fish Speech and before the
  take is packed. The presets live in Transynth (`src/voice/designed/voiceEffect.ts`);
- measures a take: pitch, voicing, brightness and spectral balance. Transynth measures every
  original take of a mod once and reads from the numbers which lines were shouted;
- matches an effect: given a speaker's original takes (with the game's robot, radio or ghost
  treatment) and takes of the new voice (clean), it finds the chain of steps that makes the
  new voice sound processed like the originals. The chain is then put over every Fish Speech
  take of that speaker with `/v1/apply-effect`.

No GPU is needed: Praat ([parselmouth](https://github.com/YannickJadoul/Parselmouth)) does the
pitch, formant and whisper work and the measuring; the rest is filters, delays and sums
written on numpy and scipy. Only the fit uses a model, the
[AFx-Rep](https://huggingface.co/csteinmetz1/afx-rep) encoder of
[ST-ITO](https://github.com/csteinmetz1/st-ito); it runs on the processor, or on a video card
when the service is given one (`compose.gpu.yml`), which makes a fit several times shorter.
The service keeps nothing on disk.

## API

`POST /v1/apply-effect` — multipart form:

| Field     |                 |                                                           |
| --------- | --------------- | --------------------------------------------------------- |
| `audio`   | file            | the voice, any format libsndfile reads, 0.05–300 s        |
| `formant` | number          | formant scale, default 0.86 (below 1 = longer vocal tract) |
| `pitch`   | number          | scale of the pitch median, default 0.94                   |
| `sub_db`  | number          | level of the octave-lower layer, default -14; ≤ -60 = off |
| `drive`   | number          | saturation, default 1.2                                   |
| `format`  | `wav` or `flac` | default `wav`                                             |
| `chain`   | JSON            | the effect as a list of steps; when given, the four numbers above are ignored |

Without `chain` the four numbers make the creature effect (`voice` + `drive` + two shelves).
A chain is a list of `{"type": <step>, <param>: <value>}`, at most 24; a missing parameter
takes its default. `GET /info` lists every step with its parameters, defaults and ranges;
what each does is written in `src/voice_fx_server/steps.py`. Steps: `voice` (formant,
pitch, pitch range, octave layer), `whisper`, `double`, `ring`, `comb`, `crush`, `band`,
`shelf`, `peak`, `chorus`, `drive`, `compress`, `noise`, `echo`, `reverb`. Every step keeps the length; after
the last one the input's loudness is restored. Noise is drawn from fixed seeds, but Praat's
"Change gender" (`voice`, `double`) is not repeatable sample for sample.

```sh
curl -sf -F audio=@take.wav   -F 'chain=[{"type":"band","low_hz":300,"high_hz":3400},{"type":"drive","amount":1.8}]'   http://127.0.0.1:8098/v1/apply-effect -o take.radio.wav
```

The answer is the audio (mono, 16 bit) at the rate and length it came in, with
`X-Sample-Rate` and `X-Duration-Sec` headers. The loudness of the input is kept.

`POST /v1/measure-take` — multipart form:

| Field      |         |                                                                    |
| ---------- | ------- | ------------------------------------------------------------------ |
| `audio`    | file    | one take, any format libsndfile reads, 0.05–300 s                  |
| `extended` | boolean | also `f1_hz`, `jitter`, `shimmer`, `hnr_db`, `cpps_db`; default no |

```json
{
  "analyzer": "praat-ac-1",
  "sample_rate": 22050,
  "duration_sec": 2.415,
  "features": {
    "f0_median_hz": 187.42, "f0_p10_hz": 160.1, "f0_p90_hz": 231.77, "f0_sd_st": 2.314,
    "voiced_ratio": 0.7143, "voiced_sec": 1.31,
    "brightness_db": -6.482,
    "alpha_db": -9.731, "hammarberg_db": 21.066, "slope_db_oct": -7.905, "centroid_hz": 912.4,
    "intensity_sd_db": 6.118
  }
}
```

`features` is `null` for a take with too little voiced speech to measure (silence, a breath,
a clip of a few hundredths of a second). What each number is and how the pitch tracker was
chosen: `src/voice_fx_server/analyze.py`. `analyzer` names the set of measures; it changes
when the meaning of a number does, and a caller that stores the numbers stores it with them.

A take is measured at 22.05 kHz whatever its own rate. Takes are measured in worker
processes, one per parallel request at most, and Praat's pitch tracker runs threads of its
own, so a few processes already load every core: over HTTP a 6-core desktop measures about
100 takes a second with two processes, 130 with four and no more with twelve. Each process
holds about 145 MB. `extended` costs several times the default set.

### Matching an effect to original takes

`POST /v1/match-effect` — multipart form; answers `202` with a job at once, the fit runs in the
background (one at a time, or `VOICE_FX_FIT_PARALLEL` at a time, each on its share of the
cores; the rest wait in a queue):

| Field         |        |                                                                       |
| ------------- | ------ | --------------------------------------------------------------------- |
| `original`    | files  | 1–8 original takes of the speaker, with the effect, 0.5–60 s each     |
| `synthesized` | files  | 1–8 takes of the new voice without effect, 0.5–60 s each              |
| `iterations`  | number | CMA-ES iterations, default 40 (1–200)                                 |
| `population`  | number | candidates per iteration, default 16 (4–64)                           |
| `max_blocks`  | number | effects allowed before each extra one costs `block_cost`, default 5   |
| `penalty`     | number | price per unit of an effect's strength, default 0.03 (0 = no price)   |
| `block_cost`  | number | price of each effect over `max_blocks`, default 0.05                  |
| `blocks`      | text   | comma-separated blocks the search may use, default all: `pitch`, `band`, `peak`, `ring`, `comb`, `drive`, `crush`, `chorus`, `reverb`, `noise`, `compress`, `echo` |
| `pitch_range` | number | fix the pitch range by hand (0 = monotone, 1 = as spoken) instead of searching it; default searched |
| `sigma`       | number | first step of the search in knob units, default 0.2 (0.01–0.5)        |
| `seed`        | number | default 7; the same inputs and options give the same search           |

Every field but the takes may be left out. The defaults are the setting that was rated by
ear on four Fallout 4 speakers (2026-12-04): 40 × 16 had converged on all of them, and the
price kept 3–4 effects per speaker. Leave out `ring` or `comb` (`blocks`) for a human voice
over a radio, and give `pitch_range` for a robot: the metric does not hear intonation.

```sh
curl -sf -F original=@orig1.wav -F original=@orig2.wav -F synthesized=@ours1.wav \
  http://127.0.0.1:8098/v1/match-effect          # {"id": "…", "status": "queued", "position": 1, …}
curl -sf http://127.0.0.1:8098/v1/match-effect/<id>
```

`GET /v1/match-effect/{id}` gives `status` (`queued`, `running`, `done`, `failed`, `cancelled`),
`progress` (`stage`, `iteration`, `iterations`, best `cost` and `distance` so far) and, when
done, `result`:

```json
{
  "chain": [{"type": "band", "low_hz": 2462.823, "high_hz": 4320.866, "order": 1.0},
            {"type": "peak", "freq": 867.068, "gain_db": 17.774, "q": 1.0},
            {"type": "chorus", "rate_hz": 0.8, "depth": 0.25, "delay_ms": 7.0, "feedback": 0.0, "mix": 0.504},
            {"type": "echo", "delay_ms": 120.0, "feedback": 0.25, "mix": 0.025}],
  "blocks": {"band": 0.997, "peak": 0.987, "chorus": 0.721, "echo": 0.05},
  "distance": {"before": 0.7607, "after": 0.197, "perSample": [{"before": 0.6733, "after": 0.1557}, "…"],
               "originalsToTarget": [0.0183, 0.0131, 0.0218, 0.0207]},
  "cost": 0.2796, "history": [0.6387, "…"], "rate": 22050,
  "model": "afx-rep-6582cb5", "fitter": "cma-sparse-1", "device": "cpu",
  "options": {"iterations": 40, "…": "…"}, "seconds": 272.0
}
```

`chain` goes as it is into `/v1/apply-effect`; `[]` means the originals need no effect. `distance`
is the AFx-Rep style distance (1 − cos; 0 = processed the same way) of the new voice to the
originals before and after the effect, and of each original to their mean for scale.
`model` and `fitter` say what produced the chain, so a caller stores them with it.
`DELETE /v1/match-effect/{id}` cancels a waiting or running fit. Jobs live in memory: a restart
forgets them, and of the finished ones the latest 50 are kept.

How it works (`src/voice_fx_server/fit.py`, `fitspace.py`, `style.py`): the target is the
mean AFx-Rep vector of the originals; the search turns 18 knobs (pitch range, high- and
low-pass, one EQ peak, ring, comb, compressor, drive, bit depth, chorus, echo, reverb,
noise) starting from everything off, and pays for every effect it switches on, so an effect
stays only if it brings the new voice closer to the originals. On four Fallout 4 speakers
(2026-12-04) this matched a search without the price with 3–4 effects each, and by ear
added nothing that was not in the original. The metric does not hear intonation: a robotic
monotone is not reliably found, so `pitch_range` sets it by hand. All takes are first
brought to the lowest sample rate among them, so a difference in bandwidth between the
files is not taken for a filter. Best are takes of the same lines (the original and the new
voice saying the same words), but any takes of the speaker work.

Measured 2026-12-04 (Fallout 4 Silver Shroud, 4 + 4 takes of 8–15 s, defaults): 272 s on 6
workers of 4 threads (a 32-core machine), the container at 4.7 GB at its peak. Workers:
`VOICE_FX_FIT_WORKERS` (default a quarter of the cores), threads each:
`VOICE_FX_FIT_THREADS` (default 4); each worker holds the encoder and the takes, about
0.75 GB. Without
the model file (`VOICE_FX_STYLE_MODEL`, built into the image) the route answers 503.

On the processor the encoder is where the time goes: 81 % of a fit, 0.55 s per vector on four
threads against 0.12 s for the chain (measured 2026-12-13). With a video card
(`VOICE_FX_DEVICE=auto` or `cuda`, set by `compose.gpu.yml`) the workers, one per core, run
each chain up to its last steps, and a process of its own finishes the candidates of each take
on the card as one batch (chorus, echo, reverb, noise and the loudness match, which were two
thirds of the chains' time; `cardsteps.py` gives the processor's samples to float32's own
step) and embeds them. The recursive filters stay on the processor. An
RTX 5090 did an iteration's 64 vectors in 0.1 s where four processor threads took 37 s, with
distances equal to the fifth decimal. One fit of four takes (44 s of audio) took 84 s on four
cores with the card; the same fit on the processor alone was stopped at 11 of 40 iterations
after 489 s. The card's process ends with the fit, so its memory (about 2 GB for
`VOICE_FX_FIT_BATCH_SEC` = 240 s of audio in a batch) is free between fits. `auto` uses the
processor when there is no card or no room on it; when the card fills up during a fit the
batch is halved, and at one take the encoder moves to the processor and the fit finishes
there. The result says where the encoder ran (`device`), `GET /info` what was asked for.
Whether the card and the processor end a search on the same chain was not compared: the
vectors agree, but CMA-ES follows differences in the sixth decimal.

`GET /health` answers 200 as soon as the process is up. `GET /info` lists the creature
defaults, the steps, the `analyzer`, and under `match_effect` whether effect matching is available.

The defaults are the setting picked by ear on Fallout 4 super mutant lines (2026-12-03);
see `src/voice_fx_server/effect.py`.

## Run

```sh
docker compose up -d --build
curl -sf http://127.0.0.1:8098/health
curl -sf -F audio=@take.wav http://127.0.0.1:8098/v1/apply-effect -o take.fx.wav
```

The effect needs about a second of one core for a 4 s take. `VOICE_FX_MAX_PARALLEL` caps the
clips processed at once, effects and analyses together (default: one per core).

With an NVIDIA card (effect matching only):

```sh
docker compose -f compose.yml -f compose.gpu.yml up -d --build
```

Where the card is shared with larger models and a scheduler decides who holds it, load
`compose.fit.yml` instead: `server` stays on the processor (port 8098), and a second service,
`fit` (port 8099), does the matching on the card and can be started and stopped by itself.

```sh
docker compose -f compose.yml -f compose.fit.yml up -d --build
```

## Tests

```sh
pip install -e ".[test,fit]"   # fit: torch from the CPU index is enough
pytest
```

The fit tests stand a band-energy vector in for AFx-Rep; that the service's copy of the
encoder gives the same vectors as ST-ITO's (cosine 1.00000 on 32 real takes) was checked
once against the original code, not in the suite.

## Releases

A release is an annotated tag `vX.Y.Z` matching `version` in `pyproject.toml` and
`__version__` in `src/voice_fx_server/__init__.py`. Transynth's fleet controller deploys the
tag pinned under `release:` in its `fleet.yml`: it checks the tag out in a clone of this
repository on the host, rebuilds the image and replaces the container.

## License

GPL-3.0-or-later, as Praat is. The service is a separate process:
Transynth talks to it over HTTP. The AFx-Rep network in `style.py` follows ST-ITO's `panns.py` (Apache-2.0,
adapted from audioset_tagging_cnn, MIT); its weights are the published AFx-Rep checkpoint
(Apache-2.0).
