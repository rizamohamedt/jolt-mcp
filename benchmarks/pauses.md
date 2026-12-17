# speech after a one-second pause

archived v2 comparison · [v3 replay on these clips](audible.md#same-clips-different-detector) · [new footage](audible.md)

**158 of 204 starts (77.45%)** in 68 broadcast recordings. v1 found 139. the same detector matched 158 at −12 db. all three picks landed on target in 33 clips.

this test asks where someone starts speaking after at least a second without an annotated voice. [the all-gaps test](broadcast.md) also counts shorter breaks. the two sets share 64 recordings and their scores should stay separate.

## results at ±500 ms

all nine systems receive the same 36 s audio excerpts. each gets up to three picks. every hit consumes one prediction and one label. the −12 db column counts hits on quieter copies. median error uses matched starts only. area averages recall as the tolerance grows from zero to one second.

| system | hits | recall | −12 db | median error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 158 / 204 | 77.45% | 158 | 91 ms | 0.7066 |
| speech v1 | 139 / 204 | 68.14% | 139 | 94 ms | 0.6135 |
| mlp | 59 / 204 | 28.92% | 54 | 100 ms | 0.2685 |
| extra trees | 57 / 204 | 27.94% | 53 | 60 ms | 0.2695 |
| logistic regression | 56 / 204 | 27.45% | 56 | 65 ms | 0.2588 |
| rms peaks | 30 / 204 | 14.71% | 30 | 195 ms | 0.1268 |
| jolt rapid | 27 / 204 | 13.24% | 29 | 130 ms | 0.1227 |
| jolt standard | 26 / 204 | 12.75% | 26 | 155 ms | 0.1172 |
| uniform | 14 / 204 | 6.86% | 14 | 265 ms | 0.0681 |

the paired gain over v1 was **9.31 percentage points** (95% interval 4.41 to 14.22). jolt found more starts on 22 clips, tied on 41 and found fewer on 5. the interval resamples whole clips 10,000 times with seed `917`. it holds the fitted models fixed.

## what the alternatives recover

in `jeymh.wav`, the three labels are at 3.25, 12.24 and 17.37 s. jolt matched the last two at 12.096 and 17.344 s. it spent its third slot at 20.288 s and missed the first line.

the first three picks form the benchmark. the remaining candidates are optional review work. precision is the fraction of returned timestamps that match a distinct start.

| picks allowed | hits | picks made | recall | precision |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 158 | 204 | 77.45% | 77.45% |
| 6 | 179 | 394 | 87.75% | 45.43% |
| 9 | 180 | 523 | 88.24% | 34.42% |

## where the audio comes from

[voxconverse v0.3](https://github.com/joonson/voxconverse) provides real video soundtracks with speaker intervals. the [audio mirror](https://huggingface.co/datasets/ggfox00000/dia-voxconverse-test) supplies wav files. this is an audio-only evaluation. the [movie run](fresh.md) includes picture baselines.

[the selector](vox.py) orders the 232 recordings in the public test partition by sha-256 of `jolt:vox:split:` plus the recording id. even positions train the three local baselines. odd positions are reserved for scoring. the same assignment applies to both gap rules before window selection. this custom split differs from an official diarization evaluation.

merge overlapping speakers. a new target needs at least **1,000 ms** between the previous end and the next onset. use zero as the boundary for initial silence. consider whole-second 36 s windows ending by the last annotation. require exactly three targets with at least one second of margin at either end. choose the smallest hash of `jolt:vox:window:{id}:{start_ms}` per eligible recording. 70 training and 68 test recordings qualify.

the [local models](models.md#training-and-controls) get eleven 100 ms log-power values around each tick. 450 of 25,200 training ticks fall within 100 ms of a target. the mlp reached its 150-epoch cap before convergence. standard and rapid use their acoustic detectors. the [two-model speech detector](fresh.md#how-the-detector-works) and [v1](footage.md) use frozen weights. pyannote lists voxconverse as a training source. exact pretraining overlap is unknown.

## reproduce

from the checkout with uv, ffmpeg and ffprobe installed, run

```sh
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/broadcast.py --cache build/vox --gap-ms 1000 --workers 4 --json > local-pauses.json
python3 benchmarks/review.py local-pauses.json
```

[download timestamps and source hashes](pauses.json) · [runner](broadcast.py) · [matching rule](models.md#one-to-one-matching)

[voxconverse](https://github.com/joonson/voxconverse) by chung, huh, nagrani, afouras and zisserman, [cc by 4.0](https://creativecommons.org/licenses/by/4.0/). this report converts speaker intervals to excerpt-relative onsets. the original owners retain copyright in the recordings. no audio is redistributed.
