# speech starts in new movie scenes

archived v2 comparison · [v3 replay on these clips](audible.md#same-clips-different-detector) · [new footage](audible.md)

**jolt found 182 of 240 starts (75.83%).** the previous detector found 163 on the same scenes. extra trees led the three models trained on movies with 97 hits. the three-pick result fell 35 starts short of breaking 90%.

these are 80 new excerpts from the same films as the [original run](footage.md). the two tests share no footage. each detector gets three picks per 36 s clip. each hit needs a distinct match within ±500 ms. [try speech mode](../README.md#cut-on-speech-starts)

## results at ±500 ms

the −12 db column counts hits after lowering the entire soundtrack without refitting. error is the median absolute timing error among matches. area averages recall over tolerances from zero to one second.

| system | hits | recall | −12 db | median error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 182 / 240 | 75.83% | 184 | 64 ms | 0.6916 |
| speech v1 | 163 / 240 | 67.92% | 154 | 58 ms | 0.6239 |
| extra trees | 97 / 240 | 40.42% | 90 | 50 ms | 0.3800 |
| mlp | 92 / 240 | 38.33% | 81 | 60 ms | 0.3539 |
| logistic regression | 86 / 240 | 35.83% | 86 | 40 ms | 0.3350 |
| jolt rapid | 55 / 240 | 22.92% | 53 | 260 ms | 0.1876 |
| jolt standard | 46 / 240 | 19.17% | 45 | 255 ms | 0.1568 |
| rms peaks | 42 / 240 | 17.50% | 42 | 340 ms | 0.1416 |
| picture changes | 38 / 240 | 15.83% | 38 | 295 ms | 0.1373 |
| uniform | 23 / 240 | 9.58% | 23 | 310 ms | 0.0882 |

the paired gain over v1 was **7.92 percentage points** (95% interval 2.50 to 13.33). jolt found more starts on 24 clips, tied on 46 and found fewer on 10. the interval resamples whole clips 10,000 times with seed `917`. it holds the fitted models fixed. the 95% interval for jolt's recall is 69.58% to 81.67%.

**where the gain came from.** in scenes with music or noise, jolt found 143 of 192 starts (74.48%), up from 123. on mostly clean scenes it found 39 of 48 (81.25%), down from 40. these groups use each excerpt's majority label and also differ in speakers, editing and dialogue density.

## reviewing more candidates

**six picks recovered 27 additional starts.** reviewing the rest added 158 timestamps for just one more hit. precision counts distinct matches per returned timestamp. all three rows use the same 240 targets and the same tolerance.

| picks allowed | hits | picks made | recall | precision |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 182 | 239 | 75.83% | 76.15% |
| 6 | 209 | 450 | 87.08% | 46.44% |
| 9 | 210 | 608 | 87.50% | 34.54% |

## where the ranking changes

these are the first win and first loss for v2 in split order. times are seconds from the excerpt start, sorted for comparison.

| clip | targets | jolt speech | v1 |
| --- | --- | --- | --- |
| `N1K2bEZLL_A.mkv` | 4.590, 17.630, 19.400 | 4.640, 17.632, 19.392 | 9.984, 17.600, 19.392 |
| `QCLQYnt3aMo.webm` | 7.430, 13.710, 18.040 | 0.672, 7.552, 13.824 | 7.552, 13.824, 18.112 |

[all predictions](fresh.json) include original and quieter picks, the full review lists, timestamps, clip hashes and both model digests. add `start_ms` to any prediction to get its position in the film.

## how the detector works

[the scanner](../src/jolt/speech.py) reads 16 khz mono pcm once. [silero vad 6.3](https://github.com/snakers4/silero-vad/tree/v6.3) processes 512 samples at a time. [pyannote segmentation 3.0](https://huggingface.co/onnx-community/pyannote-segmentation-3.0/tree/733a93b6473d019a773298e08cefa686894b1854) scores eight-second blocks with up to one second of audio on either side. the models run locally with onnx runtime. the weights ship with their [silero](../src/jolt/data/LICENSE.silero) and [pyannote](../src/jolt/data/LICENSE.pyannote) licenses.

let S be silero's voice score. interpolate pyannote's probability of any speaker being active onto the same 32 ms grid to obtain P. shift only the causal silero trace by three frames to compensate for delay.

```math
p_t = 0.55 P_t + 0.45 S_{t+3}
```

write B and F for the means of p over the preceding and following n frames. a rise is a local maximum of D over seven frames. the score rewards a quiet lead-in and caps the contribution of voice strength.

```math
D=F_4-B_4,\qquad s=(1-B_{36})^2\min(0.75,0.8F_6+0.2F_{15})(0.9+0.1D)
```

require six frames per side, `D > 0.045`, `F₆ > 0.23`, `F₆ − B₆ > 0.08`, `B₃₆ < 0.9` and at least three of the next six frames at or above 0.2. truncate longer windows at real boundaries. keep the strongest remaining starts at least 1.2 seconds apart in rapid mode. the score ranks starts within a recording. it is uncalibrated.

## how fresh are these scenes?

the [selector](ava.py) keeps the original 80 training movies and every held-out film. from the same eligible 36 s windows it removes any that intersect the earlier test scene. it takes the smallest sha-256 digest of `jolt:fresh:{filename}:{start_ms}`. the closest pair of old and new excerpts has a two-second gap. all 80 films qualified. each target is an annotated transition from `NO_SPEECH` to a speech class.

the ranking settings were checked on 24 training movies and training-side broadcast excerpts. the [detector and selections were fixed](https://github.com/rizamohamedt/jolt-mcp/tree/5b86551) before scoring these new scenes. both voice models use external pretraining. the [pyannote model card](https://huggingface.co/pyannote/segmentation-3.0) lists ava-avd and voxconverse. 41 of the 80 film ids appear in the [ava-avd training list](https://github.com/zcxu-eric/AVA-AVD/blob/8e89732abf101a324b4e02bafbba33095a248335/dataset/split/train.list). exact pretraining exposure is unknown. the following check separates listed from unlisted films.

| movies | starts | jolt speech | speech v1 |
| --- | ---: | ---: | ---: |
| listed · 41 | 123 | 73.98% | 65.85% |
| unlisted · 39 | 117 | 77.78% | 70.09% |

the [fitted baselines](models.md#training-and-controls) see eleven power and eleven picture-change values per tick. v1 replays the [original ranking rule](speech_compare.py). v2 uses `build_reel` with `rapid=true`, `speech_starts=true`, `shots=3` and a 12 s budget. only the three fitted baselines change when switching to synthetic training. [matching and uncertainty](models.md#paired-uncertainty) use the original gain for paired inference.

## reproduce

from a checkout with uv, ffmpeg and ffprobe, the first command downloads several gb of source ranges. the second replays the saved predictions offline. the last fetches the pinned training list and checks film ids.

```sh
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/footage.py --fresh --workers 6 --cache build/ava --json > local-fresh.json
python3 benchmarks/review.py benchmarks/fresh.json
uv run --locked python benchmarks/overlap.py
```

[recorded run](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50099521191) · [method](footage.py) · [all gaps in broadcasts](broadcast.md) · [longer broadcast pauses](pauses.md)

[ava-speech v1.0](https://sites.research.google/gr/ava/download/) annotations by google inc., [cc by 4.0](https://creativecommons.org/licenses/by/4.0/). this experiment converts intervals to clip-relative speech starts. no source footage is distributed.
