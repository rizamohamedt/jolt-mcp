# Can Jolt find an event in a noisy recording?

With three picks per video, Jolt located **99 of 120** planted events within half a second of their centers. Choosing the loudest moments found **81 of 120**. The biggest gain came from combining shots that had different kinds of evidence. A flash without a sound and a sound without a flash could both make the same cut.

## Reproduce the measurement

With FFmpeg, ffprobe and an FFmpeg build that includes libx264, run these commands from the repository root.

```sh
uv sync --frozen
uv run --offline --no-sync python benchmarks/retrieval.py --seed 20261214
```

Add `--json` for the ground truth, ranked timestamps and matched errors in milliseconds for every recording. Use `--smoke` for a quick four-clip check. It skips confidence intervals. The [script](retrieval.py) generates and removes all media in a temporary directory.

## Results

Seed 20261214, Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1 and FFmpeg 9.0.2. Each group has ten independent recordings with three events each.

| Group | RMS | Audio | Picture | Reel |
| --- | ---: | ---: | ---: | ---: |
| Clear | 29/30 | 30/30 | 23/30 | 30/30 |
| Split | 20/30 | 20/30 | 16/30 | 30/30 |
| Clutter | 12/30 | 16/30 | 12/30 | 19/30 |
| Close pair | 20/30 | 20/30 | 17/30 | 20/30 |
| All | 81/120 | 86/120 | 68/120 | 99/120 |

| Method | Recall@3 | Precision | Median absolute error on hits |
| --- | ---: | ---: | ---: |
| RMS | 67.5% | 67.5% | 0 ms |
| Audio | 71.7% | 86.0% | 50 ms |
| Picture | 56.7% | 56.7% | 300 ms |
| Reel | 82.5% | 82.5% | 50 ms |

The difference in recall between Reel and RMS was **+15.0 percentage points**. A paired bootstrap gave a 95% interval of **+11.7 to +19.2 points**. The audio scanner returned only 100 picks, giving it the highest precision. RMS had the smallest median offset among matches. The synthetic event centers fall on a 100 ms grid, so some align exactly with the center of its 200 ms windows.

## How it works

Each 36-second MOV has a flickering 160 × 90 texture at 10 fps, a steady tone and Gaussian noise at 16 kHz. Each target lasts 600 ms. Four unrelated sounds and four unrelated picture changes per clip add distractions. Their centers stay at least 1.5 seconds away from any target.

- **Clear** pairs each tone burst with a bright rectangle. Distractors are short clicks and dimmer rectangles.
- **Split** shuffles three target types across the timeline, one sound, one picture change and one combined event.
- **Clutter** gives distracting tones and rectangles strengths that overlap those of the targets.
- **Close pair** places the first two combined events 1.5 to 2.4 seconds apart. Reel requires four seconds between picks in this configuration, so even with the matching tolerance it can recover at most two events per clip.

Every method receives the same encoded file and can return up to three times. RMS uses [200 ms loudness windows](../src/jolt/engine.py). Audio uses [acoustic contrast](../src/jolt/scan.py). Picture uses [frame changes](../src/jolt/scene.py). Reel runs [the full planner](../src/jolt/reel.py) with one file, `visual=true`, `shots=3` and `target_seconds=12`. The comparison keeps each method's own spacing rules.

We score the suggested times before any human review. Each prediction can match one label within ±500 ms and each label can count once. The script enumerates assignments, maximizes hits, then minimizes total absolute error to break ties. Recall@3 divides hits by all 120 labels. Precision divides hits by the number of returned predictions. The median uses only matched predictions.

For each of 10,000 bootstrap draws, we sample ten recordings with replacement within each group, keeping all three events and all four methods together for every sampled recording. We subtract RMS recall from Reel recall and report the 2.5th and 97.5th percentiles of the differences.

This measures event retrieval under a fixed synthetic distribution. It leaves humor, storytelling across recordings, and viewer preference untested.
