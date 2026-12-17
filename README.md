<p align="center"><img src="docs/jolt.svg" alt="" width="76" height="76"></p>

<h1 align="center">jolt mcp</h1>

<p align="center">
  local video editing over stdio for codex and claude.<br>
  search footage, review the cut as json and render with ffmpeg.
</p>

<p align="center">
  <a href="https://rizamohamedt.github.io/jolt-mcp/">website</a> ·
  <a href="https://rizamohamedt.github.io/jolt-mcp/api/">tool explorer</a> ·
  <a href="#connect">setup</a> ·
  <a href="#benchmarks">model benchmark</a> ·
  <a href="https://rizamohamedt.github.io/jolt-mcp/assets/codex.mp4">watch the cut</a> ·
  <a href="https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb">desktop bundle</a>
</p>

<!-- guide -->

## first cut

make a five-second edit with two generated clips and three sound cues. all you need is [uv](https://docs.astral.sh/uv/getting-started/installation/), git and [ffmpeg](https://ffmpeg.org/download.html) on your path. uv handles python 3.11+.

```sh
git clone https://github.com/rizamohamedt/jolt-mcp.git
cd jolt-mcp
uv run --locked jolt-mcp --root . doctor
uv run --locked python examples/first_cut.py demo
```

`doctor` checks ffprobe and the libx264 and aac encoders, then counts the built-in sounds. expect `{"ffmpeg":"ok","ffprobe":"ok","sounds":44}`. choose a new folder name if `demo/` exists.

open **`demo/snooze.mp4`** with sound. the [python client](examples/first_cut.py) calls four tools over the model context protocol. it scouts the shots, builds a [contact sheet](docs/frames.jpg), renders a [saved timeline](examples/codex.json) and checks the output. no account or api key required.

| output time | source time | edit |
| --- | --- | --- |
| 0.00–1.50 s | `shot1.mp4` · 0.00–1.50 | clock ticks from frame 0 |
| 1.50–3.80 s | `shot2.mp4` · 0.00–2.30 | boing at 2.20 s |
| 3.80–5.00 s | `shot2.mp4` · 1.00–2.20 | rewind into a 1.35× replay |

[read the original session](docs/session.md) · [15-second showcase](https://github.com/rizamohamedt/jolt-mcp/releases/download/v0.3.0/showcase.mp4) · [rebuild the showcase](docs/finishing.md#reproduce-the-demo)

## connect

open a dedicated media folder. put your clips directly in `takes/` and run **one** command from its parent. the generated `demo/` folder works too. the shell expands `"$PWD"` once at registration.

**codex**

```sh
codex mcp add jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

**claude code**

```sh
claude mcp add --transport stdio jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

**claude desktop** · [configure stdio](docs/install.md#claude-desktop) for the current tools, or [download the unsigned bundle](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb) for the release. both need uv and ffmpeg.

> **need dialogue editing?** the v0.3.0 bundle has 17 tools. `main` adds `find_context`, `read_dialogue` and `plan_story`. both package manifests say 0.3.0, so check for `plan_story` in `tools/list`. pin a revision by replacing `@main` with a commit sha.

reopen the client. check `codex mcp list` or `/mcp` in claude code, then try this in chat.

> use jolt to scout takes. draft a vertical cut under 20 seconds with build_reel. show me the filenames, source times and reasons for each pick. keep frames and dialogue excerpts off. wait before exporting.

[macos and windows setup](docs/install.md) · [more prompts](docs/recipes.md) · [local transcription](docs/transcription.md)

## cut your own footage

**export now.** from the media folder, this scans `takes/`, picks up to six moments, mixes music and effects, burns in matching subtitles and writes `first.mp4`. the four-second remix counts toward the 30-second ceiling.

```sh
uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root . comedy takes --seconds 30 --shots 6 --aspect 9:16 --remix 4 --output first.mp4
```

**review first.** from the checkout, use the generated clips or replace `demo` with your media root. save a brief, inspect the picks and audit the proposed mix before rendering.

```sh
echo '{"folder":"takes","visual":true,"style":"troll","target_seconds":5,"shots":2,"output":"review.mp4"}' > brief.json
uv run --locked jolt-mcp --root demo reel brief.json > draft.json
uv run --locked jolt-mcp --root demo audit draft.json
```

look at `candidates`, `request.ranges` and `anchors` in `draft.json`. the demo clips are silent, so an inactive foreground is expected. once the timing works, run the repair and render steps.

```sh
uv run --locked jolt-mcp --root demo repair draft.json > mix.json
uv run --locked jolt-mcp --root demo render mix.json
```

the cli reads json files relative to your **working directory**. media paths resolve under **`--root`**. give each export a new plain filename like `review-2.mp4`. jolt writes directly in the root and refuses to replace existing files.

### cut on speech starts

for interviews and dialogue, use `speech_starts` to find the first words after a pause. jolt runs [silero vad](https://github.com/snakers4/silero-vad) and [pyannote segmentation](https://huggingface.co/onnx-community/pyannote-segmentation-3.0) on the cpu. both models ship with jolt. no transcript or api key needed.

from the checkout, point `--root` at a folder containing `interview.mov`. this drafts up to three picks in 12 seconds, with the same settings as the [movie benchmark](#benchmarks).

```sh
echo '{"files":["interview.mov"],"speech_starts":true,"rapid":true,"shots":3,"target_seconds":12}' > speech.json
uv run --locked --extra speech jolt-mcp --root /path/to/media reel speech.json
```

for codex or claude, replace the git url after `--from` in the [setup command](#connect) with `"jolt-mcp[speech] @ git+https://github.com/rizamohamedt/jolt-mcp.git@main"`, including the quotes. pass the same json as the `build_reel` brief. the v0.3.0 release bundle predates speech mode.

look for `"signal": "speech"` in `candidates`. `time` is the estimated onset. check `alternatives` for up to six more timestamps before rendering. the cut starts earlier to keep the lead-in. speech mode skips picture and volume peaks and can return fewer picks. leave `query` empty. [cli and mcp options](docs/tools.md#find-speech-starts)

## mcp wire format

the client launches `jolt-mcp --root /absolute/media/path` over stdio. after initialization, send a `tools/call` request. this one returns a draft without encoding a video.

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "build_reel",
    "arguments": {
      "brief": {
        "folder": "takes",
        "visual": true,
        "rapid": true,
        "aspect": "9:16",
        "target_seconds": 20,
        "output": "vertical.mp4"
      }
    }
  }
}
```

on the wire, serialize each message on one line. the cli’s `reel` command takes just the inner `brief`. check `result.isError` before reading `result.structuredContent`.

| goal | tool | what to use next |
| --- | --- | --- |
| page through a folder | `scout_clips` | follow `next_offset` to null. pass `ranges` to `preview_frames` for a jpeg. |
| find a line | `find_context` → `read_dialogue` | inspect adjacent cues before keeping a suggested pairing. |
| sequence a callback | `plan_story` | edit the returned `story.groups`. `callback.group` is zero-based. |
| change the cut | `build_reel` → `plan_punchlines` | edit `request.ranges` in source seconds and resubmit `request`. |
| mix and render | `repair_mix` → `render_edit` | pass the draft’s `edit` and `anchors` to repair. pass only the repaired `edit` to render. |
| make a finished mp4 | `render_comedy` | exports immediately. inspect `timeline`, `mix` and `notes`. |

**source time vs. timeline time**

the replay above starts at 1.00 s in the source and 3.80 s in the cut. ranges use source time. cues and mix anchors use output time. regenerate anchors whenever you move or trim a shot.

[explore all 20 schemas](https://rizamohamedt.github.io/jolt-mcp/api/) · [tool and cli reference](docs/tools.md) · [review app](docs/tools.md#review-in-chat) · [offline studio and soundboard](docs/tools.md#offline-tools)

## how picks become frames

- **[audio](src/jolt/scan.py)** · decode 8 khz mono. split each 100 ms observation into five 20 ms slices and drop the loudest to suppress clicks. score level contrast, onset clusters and changes across eight fft bands against ±8 s of context.
- **[speech](src/jolt/speech.py)** · align a streaming detector with a second model that can hear both sides of a pause. rank rises on a 32 ms grid using the previous 1.152 seconds of voice activity. [ranking equation](benchmarks/fresh.md#how-the-detector-works).
- **[picture](src/jolt/scene.py)** · sample at 2 fps. difference adjacent 64 × 36 frames before pooling into 32 tiles. the score weights mean change at 70% and the four busiest tiles at 30%. a pan can outrank a reaction.
- **[dialogue](src/jolt/semantic.py)** · a reel query ranks passages of up to four adjacent subtitle cues with bm25, term coverage and phrase matching. [story matching](docs/context.md) groups interruptions, reversals and repeated lines. check both sides of a cross-file exchange.
- **[timing](src/jolt/planner.py)** · round protected ranges out to 30 fps frames. merge overlapping ranges unless marked for replay. spend spare frames on setup and reaction handles. the duration is a ceiling.
- **[mix](src/jolt/audit.py)** · compare cue and foreground rms in 20 ms windows before limiting. above the 0.008 foreground gate, target −12 db or lower for the cue-to-foreground ratio. [repair](src/jolt/repair.py) adds reversible dips to generated cues. check `inactive_indices` and `unresolved_indices`.
- **[output](src/jolt/engine.py)** · encode h.264 at 30 fps and stereo aac at 48 khz, verify the frame count, audio and duration, then publish with a hard link. use a local filesystem that supports hard links.

## limits and privacy

| stage | boundary |
| --- | --- |
| scout | 4,096 videos in one folder, up to 8 per page. mp4, mov, m4v, mkv and webm. |
| draft | up to 64 videos, 12 hours per file, 24 hours total. choose `folder` or `files`. |
| render | up to 600 seconds, 120 clips, 400 cues and 800 dips. [full limits](docs/tools.md#boundaries). |

processing runs locally. the client receives filenames, timings and tool results and may forward them to its model. `preview_frames` sends sampled images. `excerpts: true` shares text. `finish.captions` controls lettering in the exported video independently.

with a nonempty `query`, `build_reel` searches existing same-name subtitles such as `takes/a.srt`. with [whisper.cpp configured](docs/transcription.md), dialogue tools can temporarily transcribe uncaptioned takes up to 60 seconds long. set `listen: false` for subtitles only. `transcribe_clips` writes new srt files beside your videos.

## benchmarks

### speech starts on real footage

**182 of 240 starts (75.83%)** on 80 new movie scenes, up 7.92 percentage points from v1 on the same clips. [try speech mode](#cut-on-speech-starts) · [compare all methods](https://rizamohamedt.github.io/jolt-mcp/benchmarks/fresh/)

each clip lasts 36 seconds. each method gets up to three picks. a hit pairs one pick with one labeled start within ±500 ms. missing picks still count against recall.

| test | clips | jolt speech | speech v1 | best fitted baseline |
| --- | ---: | ---: | ---: | ---: |
| [new movie scenes](benchmarks/fresh.md) | 80 | **182 / 240 (75.83%)** | 163 / 240 (67.92%) | extra trees · 97 / 240 (40.42%) |
| [broadcast · all gaps](benchmarks/broadcast.md) | 106 | **203 / 318 (63.84%)** | 183 / 318 (57.55%) | mlp · 129 / 318 (40.57%) |
| [broadcast · ≥1 s pauses](benchmarks/pauses.md) | 68 | **158 / 204 (77.45%)** | 139 / 204 (68.14%) | mlp · 59 / 204 (28.92%) |

**what changed.** jolt combines silero's streaming score with pyannote's view of the audio on both sides of each pause. at −12 db it found 184 movie starts. reviewing up to six additional suggestions on the original soundtrack raises recall to 87.50% with 34.54% precision. the table counts only the first three. most of the improvement came from scenes with music or noise.

**what's fresh.** the scenes share no frames with the [original 171 / 240 run](benchmarks/footage.md). 41 of the 80 film ids appear in the ava-avd training split listed by pyannote. [see the 39 remaining films separately](benchmarks/fresh.md#how-fresh-are-these-scenes). the two broadcast tests use audio from voxconverse and share 64 recordings. their scores stay separate. pretrained detectors and locally fitted baselines have different training budgets.

[all movie predictions](benchmarks/fresh.json) · [broadcast predictions](benchmarks/broadcast.json) · [pause predictions](benchmarks/pauses.json) · [reproduce the run](benchmarks/fresh.md#reproduce)

```sh
python3 benchmarks/review.py benchmarks/fresh.json benchmarks/broadcast.json benchmarks/pauses.json
uv run --locked pytest -q tests/test_new_scenes.py tests/test_footage.py tests/test_model_stats.py
```

### synthetic flashes and tones

**how many of three marked moments can each system find?** three local models trained on the same 160 synthetic clips. all eight systems then saw the same 160 held-out clips with three picks each. a hit pairs one pick to one event within ±500 ms. we replayed the test clips at −12 db without refitting.

| method | hits / 480 | recall | hits at −12 db | area, 0–1 s |
| --- | ---: | ---: | ---: | ---: |
| logistic regression | 480 | 100.00% | 480 | 0.9677 |
| extra trees | 480 | 100.00% | 385 | 0.9173 |
| mlp · 22 → 32 → 16 → 1 | 480 | 100.00% | 387 | 0.9079 |
| **jolt rapid** | **468** | **97.50%** | **467** | **0.9229** |
| jolt standard | 393 | 81.88% | 392 | 0.7745 |
| rms peaks | 335 | 69.79% | 335 | 0.6654 |
| picture changes | 287 | 59.79% | 287 | 0.5010 |
| uniform | 84 | 17.50% | 84 | 0.1577 |

**timing breaks the tie.** let `Hᵢ(τ)` be the maximum number of one-to-one matches on clip i at tolerance τ in seconds. integrating recall rewards precise picks. a 100 ms error earns 90% of the credit of an exact pick.

```math
R_3(\tau)=\frac{1}{3n}\sum_{i=1}^{n}H_i(\tau),\qquad A=\int_0^1 R_3(\tau)\,d\tau
```

rapid gained **15.63 percentage points** over standard spacing on the original clips. the paired 95% interval was +14.17 to +17.08 points across 10,000 stratified bootstrap draws. logistic regression beat rapid by 2.50 points and kept the same picks on all 160 quieter clips. the trained models share the generator's 100 ms grid. real footage and editorial quality are outside this test.

[compare by clip group, gain and tolerance](https://rizamohamedt.github.io/jolt-mcp/benchmarks/models/) · [math, exact tests and failure cases](benchmarks/models.md) · [predictions](benchmarks/models.json)

```sh
uv run --locked --with scikit-learn==1.7.2 python benchmarks/models.py --workers 5
```

### other checks

| synthetic test | result | comparison |
| --- | ---: | ---: |
| [dialogue groups across 22 scenes](benchmarks/context.md) | 17 / 19 found | 4 extra suggestions |
| [events within 500 ms on a separate 40-clip set](benchmarks/retrieval.md) | 99 / 120 | 81 / 120 by loudness |
| [protected spans kept whole](benchmarks/budgets.md) | 53,384 / 53,384 | 38,114 with fixed windows |
| [active windows over −12 db](benchmarks/mix.md) | 0 / 11,330 after repair | 5,905 before repair |
| [64 clips to draft](benchmarks/throughput.md) | 4.60 s · 3 workers | 10.13 s · 1 worker |

[reproduce the benchmarks](benchmarks/README.md). draft times are local medians on copies of an 18-second clip and exclude model calls, transcription and encoding. the tests measure retrieval, timing and mix behavior. humor still needs a viewer.

## build and test

```sh
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked python benchmarks/context.py
uv build --wheel
uv run --locked python extension/build.py
```

the wheel and desktop bundle land in `dist/`. [verify both over stdio](CONTRIBUTING.md#verify-both-packages) · [report a bug](https://github.com/rizamohamedt/jolt-mcp/issues) · [mit license](LICENSE)
