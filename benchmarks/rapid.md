# Can a fast reaction survive the scan?

The [initial event test](retrieval.md) uncovered a spacing problem. If the setup and the reaction were two seconds apart, the four-second selection gap usually suppressed one of them. Rapid mode reduces this gap so both moments can reach the assistant. It also narrows the window for supporting audio and picture evidence and charges overlapping selections only for the extra frames they need.

## Paired comparison

We used a fresh seed, `93171`, and the same [synthetic generator](retrieval.py). Both settings ran on each of 40 encoded clips with `visual=true`, a 12-second budget and up to three picks. We matched suggestions one-to-one within ±500 ms of 120 target events.

| Group | Default | Rapid |
| --- | ---: | ---: |
| Clear | 30/30 | 30/30 |
| Split | 28/30 | 28/30 |
| Clutter | 22/30 | 29/30 |
| Close pair | 20/30 | 30/30 |
| All | 100/120 | 117/120 |

Recall increased from **83.3% to 97.5%**. The paired difference was **+14.17 percentage points**. Its 95% bootstrap interval was **+10.83 to +17.50 points**, resampling recordings within each group 10,000 times. The two settings share the same recordings in every draw.

Rapid mode lets audio candidates through 1.2 seconds apart. Picture candidates can be 1.5 seconds apart on the 2 Hz grid. A second signal can reinforce the first within 750 ms, down from 2.2 seconds by default. The comparison changes these settings together, so no single change can take credit for the full improvement.

The new seed uses the same types of events as the original test. The results describe this synthetic distribution. A single noisy incident in real footage might take up several picks in rapid mode. Use the default to spread picks across more of the source. Neither setting evaluates whether a moment is funny.

## Reproduce

```sh
uv run --frozen python benchmarks/rapid.py
uv run --frozen python benchmarks/rapid.py --json
```

The [script](rapid.py) also supports `--smoke` for one clip per group. Results above used Python 3.13.15, NumPy 2.5.5, SciPy 1.18.1 and FFmpeg 9.0.2.
