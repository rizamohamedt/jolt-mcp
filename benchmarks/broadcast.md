# speech after any gap

archived v2 comparison · [v3 replay on these clips](audible.md#same-clips-different-detector) · [new footage](audible.md)

**203 of 318 starts (63.84%)** in 106 broadcast recordings. v1 found 183 and the best fitted baseline, the mlp, found 129. at −12 db jolt matched 201 starts.

this test counts every positive break in annotated speech. in 13 clips, two starts are less than the detector's 1.2 s spacing apart. [the one-second pause test](pauses.md) asks a different editing question.

## results at ±500 ms

all nine systems receive the same 36 s audio excerpts. each gets up to three picks. every hit consumes one prediction and one label. the −12 db column counts hits on quieter copies. median error uses matched starts only. area averages recall as the tolerance grows from zero to one second.

| system | hits | recall | −12 db | median error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 203 / 318 | 63.84% | 201 | 80 ms | 0.5849 |
| speech v1 | 183 / 318 | 57.55% | 178 | 90 ms | 0.5209 |
| mlp | 129 / 318 | 40.57% | 105 | 80 ms | 0.3718 |
| extra trees | 118 / 318 | 37.11% | 109 | 80 ms | 0.3416 |
| logistic regression | 117 / 318 | 36.79% | 117 | 50 ms | 0.3464 |
| rms peaks | 57 / 318 | 17.92% | 57 | 210 ms | 0.1593 |
| jolt standard | 49 / 318 | 15.41% | 49 | 190 ms | 0.1383 |
| jolt rapid | 48 / 318 | 15.09% | 49 | 190 ms | 0.1356 |
| uniform | 34 / 318 | 10.69% | 34 | 280 ms | 0.0904 |

the paired gain over v1 was **6.29 percentage points** (95% interval 2.83 to 10.06). jolt found more starts on 23 clips, tied on 77 and found fewer on 6. the interval resamples whole clips 10,000 times with seed `917`. it holds the fitted models fixed.

## what the alternatives recover

in `nqyqm.wav`, jolt matched starts at 1.49 and 16.80 s with picks at 1.440 and 16.672 s. the third pick landed at 22.432 s. the last line starts at 34.56 s.

the first three picks form the benchmark. the remaining candidates are optional review work. precision is the fraction of returned timestamps that match a distinct start.

| picks allowed | hits | picks made | recall | precision |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 203 | 310 | 63.84% | 65.48% |
| 6 | 230 | 515 | 72.33% | 44.66% |
| 9 | 237 | 611 | 74.53% | 38.79% |

## where the audio comes from

[voxconverse v0.3](https://github.com/joonson/voxconverse) provides real video soundtracks with speaker intervals. the [audio mirror](https://huggingface.co/datasets/ggfox00000/dia-voxconverse-test) supplies wav files. this is an audio-only evaluation. the [movie run](fresh.md) includes picture baselines.

[the selector](vox.py) orders the 232 recordings in the public test partition by sha-256 of `jolt:vox:split:` plus the recording id. even positions train the three local baselines. odd positions are reserved for scoring. the same assignment applies to both gap rules before window selection. this custom split differs from an official diarization evaluation.

merge overlapping speakers. a new target needs at least **1 ms** between the previous end and the next onset. use zero as the boundary for initial silence. consider whole-second 36 s windows ending by the last annotation. require exactly three targets with at least one second of margin at either end. choose the smallest hash of `jolt:vox:window:{id}:{start_ms}` per eligible recording. 105 training and 106 test recordings qualify.

the [local models](models.md#training-and-controls) get eleven 100 ms log-power values around each tick. 679 of 37,800 training ticks fall within 100 ms of a target. the mlp reached its 150-epoch cap before convergence. standard and rapid use their acoustic detectors. the [two-model speech detector](fresh.md#how-the-detector-works) and [v1](footage.md) use frozen weights. pyannote lists voxconverse as a training source. exact pretraining overlap is unknown.

## reproduce

from the checkout with uv, ffmpeg and ffprobe installed, run

```sh
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/broadcast.py --cache build/vox --gap-ms 1 --workers 4 --json > local-broadcast.json
python3 benchmarks/review.py local-broadcast.json
```

[download timestamps and source hashes](broadcast.json) · [runner](broadcast.py) · [matching rule](models.md#one-to-one-matching)

[voxconverse](https://github.com/joonson/voxconverse) by chung, huh, nagrani, afouras and zisserman, [cc by 4.0](https://creativecommons.org/licenses/by/4.0/). this report converts speaker intervals to excerpt-relative onsets. the original owners retain copyright in the recordings. no audio is redistributed.
