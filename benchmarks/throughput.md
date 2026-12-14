# How long does a folder take to scan?

On 64 synthetic recordings, three workers cut the median time to draft a reel from **10.13 seconds to 4.60 seconds**. All eight runs at each folder size returned identical drafts, including source timestamps, alternatives and edit decisions.

## Measured results

Each run requested five shots under 30 seconds with picture scanning enabled. The first two timing columns show individual runs in seconds.

| Files | One worker (s) | Three workers (s) | Median 1 (s) | Median 3 (s) | Speedup |
| ---: | --- | --- | ---: | ---: | ---: |
| 8 | 2.21, 2.95, 2.09, 1.68 | 1.13, 1.37, 1.46, 1.13 | 2.15 | 1.25 | 1.72× |
| 24 | 4.06, 3.68, 3.66, 4.08 | 1.72, 1.60, 1.71, 1.69 | 3.87 | 1.70 | 2.28× |
| 64 | 12.11, 8.58, 9.86, 10.40 | 3.80, 3.96, 5.23, 6.98 | 10.13 | 4.60 | 2.20× |

## Reproduce locally

Install the project dependencies and put FFmpeg and ffprobe on `PATH`. FFmpeg needs the `libx264` and AAC encoders. From the repository root, run

```sh
uv run --frozen python benchmarks/throughput.py
```

The [benchmark script](throughput.py) creates its own temporary media, prints the table and cleans up. It stops if any draft differs from the first draft at that folder size, skips a file, returns a warning or misses the requested five shots.

## What the timer covers

Each run calls [`assemble()`](../src/jolt/reel.py) once. The timer starts before the folder scan and stops when the draft is ready. This includes file inspection, audio analysis, visual analysis, ranking, shot selection and cut planning. Generating the test footage, starting Python and comparing the results happen outside the timer. The script runs without a chat client and performs no transcription or video export.

FFmpeg creates an 18-second, 640 × 360 H.264 clip at 24 fps with an AAC audio track. The sound is a short 680 Hz tone at three seconds. The picture changes from black to white at ten seconds. Each folder contains separate copies of that clip with different names. The identical content produces tied scores, so a change in selection order would show up in the returned draft.

Both configurations use the same code. The benchmark changes only the number of workers that inspect and scan separate recordings. It runs four pairs per folder size, alternating which configuration goes first. Speedup is the median time with one worker divided by the median time with three workers, calculated before rounding.

## Test environment and limits

The measurements came from an 18-core Apple M5 Pro with 48 GiB of memory running macOS 26.5.1, Python 3.13.15, FFmpeg 9.0.2, NumPy 2.5.5 and SciPy 1.18.1. The benchmark ran at reduced scheduling priority (`nice -n 10`) with other applications open.

These clips are short, compress easily and can remain in the filesystem cache. Process startup accounts for part of the elapsed time. Large recordings, different codecs, slower storage and competing workloads can change the results. This comparison measures draft speed and repeatability. It cannot tell whether an editor would choose the same moments.
