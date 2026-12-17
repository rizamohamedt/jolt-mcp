# jolt benchmarks

## real footage

jolt v3 found **133 of 141 [audible starts](audible.md) (94.33%)** in 47 clips from two new computer science courses. v2 found 134. each clip contains exactly three marked returns following pauses of a second or more. [caption starts](onsets.md) uses 84 clips from a different course. jolt v3 matched 202 of 252 caption resumes, up from 188 with v2. [inspect individual predictions](https://rizamohamedt.github.io/jolt-mcp/benchmarks/audible/#comparison).

each run uses three picks per 36 s excerpt and one-to-one matching within ±500 ms. the [paired replay](audible.md#same-clips-different-detector) compares v2 and v3 on the same [movies](fresh.md), [broadcast pauses](pauses.md) and [all broadcast gaps](broadcast.md). the two broadcast tests share 64 recordings.

[run the benchmarks](audible.md#reproduce) · [inspect film errors](misses.py) · [speech setup](../README.md#cut-on-speech-starts)

## synthetic clips

[compare eight systems](models.md) on 480 synthetic events. jolt rapid found 468, standard spacing found 393 and three locally trained models found 480 each. replaying the same clips at −12 db separated the models. logistic regression kept all 480 hits, extra trees kept 385 and the mlp kept 387.

[run the experiment](models.md#reproduce-the-run) · [download predictions](models.json) · [inspect the scorer](model_stats.py)

## other experiments

these seven tests use separate synthetic fixtures for dialogue, retrieval, timing, rendering, mixing and runtime.

| Experiment | Jolt | Comparison |
| --- | ---: | ---: |
| [Dialogue groups across 22 scenes](context.md) | 17 / 19 labelled groups | 4 extra suggestions |
| [Events found within 500 ms](retrieval.md) | 99 / 120 | 81 / 120 by loudness |
| [Fast exchanges on a second seed](rapid.md) | 117 / 120 with rapid mode | 100 / 120 with default spacing |
| [Marked spans kept whole in 9,600 plans](budgets.md) | 53,384 / 53,384 | 38,114 / 53,384 with fixed windows |
| [Marked spans recovered from MP4s](#encoded-frame-check) | 18 / 18 | 15 / 18 with fixed windows |
| [Active windows over the mix threshold](mix.md) | 0 / 11,330 after repair | 5,905 / 11,330 before repair |
| [Median time to draft from 64 short clips](throughput.md) | 4.60 s with three workers | 10.13 s with one worker |

The retrieval benchmark estimates a **15.0 percentage point** increase in recall over loudness. Its 95% paired bootstrap interval spans **11.7 to 19.2 points** across 10,000 resamples of 40 clips. Events within a clip stay together in each draw. Closely spaced targets were a weak spot. With the tested spacing rule, the full scan recovered only 20 of 30. This motivated the separate [rapid-mode test](rapid.md).

## Run locally

Use Python 3.11 or newer with uv, FFmpeg and ffprobe. The test suite runs smaller versions of the retrieval, budget and mix checks.

```sh
uv sync --frozen
uv run --frozen pytest -q tests/test_benchmarks.py
uv run --frozen python benchmarks/context.py
uv run --frozen python benchmarks/retrieval.py
uv run --frozen python benchmarks/rapid.py
uv run --frozen python benchmarks/budgets.py
uv run --frozen python benchmarks/timing.py
uv run --frozen python benchmarks/mix.py
uv run --frozen python benchmarks/throughput.py
```

Use `--json` with retrieval, rapid or mix for individual observations. Run throughput on an idle machine when comparing changes. The reported times use copies of the same 18-second 640 × 360 file and exclude model calls, transcription and export.

## Encoded frame check

On six synthetic timelines, Jolt kept **18 of 18** marked lines intact. Equal-length windows kept **15 of 18**. Both methods used exactly 38 seconds of screen time across the six edits. They tied on evenly spaced lines of equal length.

The clearest difference was the nine-second cut. Its three lines last one, four and one seconds. Three fixed windows of three seconds each lose half a second from each end of the middle line. Jolt keeps all four seconds by giving that line more of the budget.

## Reproduce locally

With the project's dependencies already installed and FFmpeg and ffprobe on `PATH`, run this from the repository root. The benchmark uses `libx264`, AAC encoding and FFmpeg's `-fps_mode passthrough` option.

```sh
uv run --offline --no-sync python benchmarks/timing.py
```

The [script](timing.py) creates a silent 24-second video in a temporary directory. Ten black and white bars encode each frame's source index. The script checks all 720 original IDs, renders both edits for each case at 320 × 180 and 30 fps, then reads the IDs back from the finished MP4s. It prints a Markdown table and removes the temporary media.

## Measured results

Python 3.12.14 and FFmpeg 9.0.2 produced these results. Length means playback time. The script stops if either edit misses its assigned frame count.

| Case | Method | Used / budget (frames) | Length (s) | Lost (ms) | Intact | Repeated (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Even, spaced | Fixed | 180 / 180 | 6.00 | 0.0 | 3/3 | 0.0 |
| Even, spaced | Jolt | 180 / 180 | 6.00 | 0.0 | 3/3 | 0.0 |
| Uneven, spaced | Fixed | 270 / 270 | 9.00 | 1000.0 | 2/3 | 0.0 |
| Uneven, spaced | Jolt | 270 / 270 | 9.00 | 0.0 | 3/3 | 0.0 |
| Even, adjacent | Fixed | 150 / 150 | 5.00 | 0.0 | 3/3 | 1333.3 |
| Even, adjacent | Jolt | 150 / 150 | 5.00 | 0.0 | 3/3 | 0.0 |
| Uneven, adjacent pair | Fixed | 180 / 180 | 6.00 | 500.0 | 2/3 | 0.0 |
| Uneven, adjacent pair | Jolt | 180 / 180 | 6.00 | 0.0 | 3/3 | 0.0 |
| Overlap, reordered | Fixed | 180 / 180 | 6.00 | 0.0 | 3/3 | 1000.0 |
| Overlap, reordered | Jolt | 180 / 180 | 6.00 | 0.0 | 3/3 | 0.0 |
| Source boundaries | Fixed | 180 / 180 | 6.00 | 1000.0 | 2/3 | 0.0 |
| Source boundaries | Jolt | 180 / 180 | 6.00 | 0.0 | 3/3 | 0.0 |

## Method and limits

Both methods receive the same three marked intervals in the same order and use the same renderer with sound cues disabled. Fixed divides the budget equally, centers each window on its mark and shifts windows inward at file boundaries. Jolt groups touching or overlapping marks and distributes spare frames using its default 1.5 seconds of setup and 1 second of reaction.

- **Lost** counts marked source frames absent from the entire edit. Shared frames in overlapping marks count once.
- **Intact** counts lines whose full sequence appears at least once in consecutive output frames, including across a cut. Two overlapping lines can both count.
- **Repeated** counts every appearance of a source frame after its first, including unmarked setup and reaction footage. Durations are rounded to 0.1 ms after counting frames.

These six hand-picked cases use a single source, frame-aligned marks and feasible budgets. They test footage retention against one simple baseline. They do not evaluate speech detection, quiet-cut selection, rendering speed or whether viewers prefer the edit.
