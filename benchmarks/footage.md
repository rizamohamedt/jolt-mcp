# original movie benchmark

this page records the first silero-only detector at [a088f9a](https://github.com/rizamohamedt/jolt-mcp/tree/a088f9a). the [new movie benchmark](fresh.md) compares both versions on different scenes.

**jolt speech found 171 of 240 starts.** extra trees found 94 and jolt rapid found 51. speech mode matched all three starts in 33 of 80 movies. at −12 db it found 169 starts.

each system gets up to three picks per movie. a hit lands within half a second of a human-labeled transition into speech. jolt speech uses a pretrained voice detector. the three fitted models learn from 80 separate movies. [try speech mode](../README.md#cut-on-speech-starts).

## the nine systems

the quieter replay lowers the whole soundtrack by 12 db without refitting. error is the median absolute offset on matched starts. area averages recall as the timing tolerance grows from zero to one second. higher is better.

| system | hits / 240 | recall | hits at −12 db | median error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 171 | 71.25% | 169 | 56 ms | 0.6630 |
| extra trees | 94 | 39.17% | 95 | 50 ms | 0.3674 |
| mlp | 91 | 37.92% | 85 | 70 ms | 0.3609 |
| logistic regression | 83 | 34.58% | 83 | 50 ms | 0.3342 |
| jolt rapid | 51 | 21.25% | 46 | 290 ms | 0.1671 |
| jolt standard | 50 | 20.83% | 44 | 240 ms | 0.1713 |
| rms peaks | 36 | 15.00% | 36 | 280 ms | 0.1442 |
| uniform | 21 | 8.75% | 21 | 240 ms | 0.0880 |
| picture changes | 19 | 7.92% | 19 | 180 ms | 0.0826 |

**why rapid was late.** a burst of sound can come well into a line. rapid landed late on 46 of its 51 matches, with a median signed error of +260 ms across all 51. the new detector looks for the transition into speech. its median signed error was +40 ms. extra trees had a median of 0 ms. these figures exclude misses.

**what went unpicked.** speech mode made 231 picks at each gain. on the original audio it filled all three slots on 75 clips, made one or two picks on four clips and returned no picks on one. precision was 171 / 231 (74.03%). all 240 labeled starts count toward recall, including those in clips with empty slots. the other systems used all 240 picks.

## one clip, three starts

in `N1K2bEZLL_A.mkv` the excerpt begins at 15:30. each cell shows the matched timestamp relative to that point and its signed error.

| target | jolt speech | jolt rapid | extra trees |
| --- | ---: | ---: | ---: |
| 12.71 s | 12.800 s (+90 ms) | 12.95 s (+240 ms) | 12.80 s (+90 ms) |
| 19.59 s | 19.584 s (−6 ms) | missed | missed |
| 22.23 s | 22.336 s (+106 ms) | 22.55 s (+320 ms) | 22.30 s (+70 ms) |

rapid spent its other pick at 29.75 s and extra trees at 25.10 s. the speech detector recovered the middle line.

**a miss in noise.** in `Ov0za6Xb1LM.mkv` the targets are 17.76, 19.84 and 34.66 seconds. speech mode made just one pick at 20.864 seconds and missed all three. extra trees hit the first at 17.70 seconds. [inspect both examples](footage.json) in `test` at index fields `5` and `115`.

## timing and background

the first four columns count hits out of 240. the last two split the ±500 ms result by the majority background label in each clip.

| system | ±100 ms | ±250 ms | ±500 ms | ±1,000 ms | clean / 63 | music or noise / 177 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 126 | 162 | 171 | 175 | 54 | 117 |
| extra trees | 72 | 93 | 94 | 96 | 31 | 63 |
| mlp | 68 | 89 | 91 | 102 | 31 | 60 |
| logistic regression | 66 | 83 | 83 | 91 | 30 | 53 |
| jolt rapid | 2 | 20 | 51 | 68 | 19 | 32 |
| jolt standard | 4 | 27 | 50 | 66 | 15 | 35 |
| rms peaks | 1 | 13 | 36 | 66 | 10 | 26 |
| uniform | 4 | 11 | 21 | 46 | 4 | 17 |
| picture changes | 6 | 11 | 19 | 35 | 4 | 15 |

speech mode found 85.71% of starts in mostly clean clips and 66.10% in the other group. extra trees found 49.21% and 35.59% respectively. the movies differ in many ways, so these gaps cannot isolate the effect of background sound.

## what transfers from synthetic clips?

each row uses the same architecture, settings and decoder for two fits. the synthetic fit uses 160 generated clips. the movie fit uses the 80 training movies. all four columns score the same 240 real starts at ±500 ms. changing the training selector leaves the pretrained detector and the highlight modes fixed.

| model | synthetic fit | movie fit | synthetic fit at −12 db | movie fit at −12 db |
| --- | ---: | ---: | ---: | ---: |
| extra trees | 34 | 94 | 21 | 95 |
| mlp | 16 | 91 | 14 | 85 |
| logistic regression | 52 | 83 | 52 | 83 |

the mlp gained 75 hits on the original soundtrack when trained on movies. the run reported a convergence warning at the preset 150-epoch limit. we kept those weights. the two training sets differ in size, signal distribution and target definition, so the comparison measures the combined change.

## paired differences

jolt speech scored **71.25%** with a 95% bootstrap interval of **65.00% to 77.08%**. extra trees scored **39.17%** with an interval of **33.75% to 44.58%**. on each movie, a win means jolt speech matched more starts than the other system. differences are in percentage points.

| jolt speech vs. | difference | paired 95% interval | w / t / l | adjusted p |
| --- | ---: | ---: | ---: | ---: |
| extra trees | +32.08 | [+25.00, +39.17] | 53 / 24 / 3 | 3.986 × 10⁻¹³ |
| mlp | +33.33 | [+25.83, +40.83] | 52 / 25 / 3 | 1.663 × 10⁻¹² |
| logistic regression | +36.67 | [+29.58, +43.75] | 59 / 18 / 3 | 1.192 × 10⁻¹⁴ |
| jolt rapid | +50.00 | [+42.08, +57.50] | 66 / 11 / 3 | 5.996 × 10⁻¹⁷ |
| jolt standard | +50.42 | [+42.92, +57.92] | 68 / 9 / 3 | 2.265 × 10⁻¹⁷ |
| rms peaks | +56.25 | [+49.17, +63.33] | 68 / 12 / 0 | 5.421 × 10⁻²⁰ |
| uniform | +62.50 | [+55.42, +69.17] | 73 / 5 / 2 | 9.672 × 10⁻²⁰ |
| picture changes | +63.33 | [+55.83, +70.42] | 72 / 6 / 2 | 1.391 × 10⁻¹⁹ |

the [paired calculation](models.md#paired-uncertainty) resamples the 21 mostly clean and 59 other test movies separately, holding each movie's predictions together. the intervals use 10,000 draws with seed `917`, conditional on the fitted models. the two-sided sign-flip tests use the original gain at ±500 ms. holm correction covers all eight comparisons. intervals are individual. these are exploratory comparisons on a previously inspected split.

## how the clips were chosen

[ava-speech v1.0](https://sites.research.google/gr/ava/download/) labels stretches of movie audio. [three people annotated each segment](https://www.isca-archive.org/interspeech_2018/chaudhuri18_interspeech.pdf#page=3), and the researchers combined their decisions by frame-level majority vote. we turn those intervals into point targets. an onset is the boundary from `NO_SPEECH` to any speech class. music and other sounds can still be present before a line starts. a change in background during a line earns no new target.

[the selector](ava.py) fixes the split and all windows from the public annotation files before decoding a frame.

1. sort the 160 source filenames by the sha-256 digest of `jolt:split:` followed by the filename. alternate training and test, starting with training. one window per video keeps the two sets disjoint by source id.
2. scan whole-second starts from 900 to 1,764 seconds. keep fully labeled 36-second windows containing exactly three onsets, with at least one second between the outer onsets and the corresponding edges.
3. select the eligible window with the smallest sha-256 digest of `jolt:window:{filename}:{start_ms}`. keep each timestamp relative to that window. the labels stay at their original precision.
4. decode the same excerpt for every method. ffmpeg produces 360 frames at 320 × 180 and 10 fps, plus 576,000 mono samples at 16 khz. the quieter replay copies the picture and reduces the full soundtrack by 12 db. speech and background both get quieter.

the 80 test clips contain 60 clean starts, 56 with music and 124 with other noise. a clip enters the **clean** group if at least two starts are clean. 21 clips qualify. the other 59 form **music or noise**. grouping affects the chart and resampling. the models never see a class label at inference.

## what counts as a hit?

each method gets at most three picks. [the scorer](model_stats.py) matches distinct picks to distinct starts, maximizing the count and then minimizing absolute error. the primary radius is ±500 ms. the chart also offers 100, 250 and 1,000 ms. the 100 ms result is especially sensitive to annotation boundaries and the feature grid.

```math
R_3(\tau)=\frac{1}{240}\sum_{i=1}^{80}\max_{M\in\mathcal{M}_i(\tau)}|M|,
\qquad A=\frac{1}{1000}\int_0^{1000} R_3(\tau)\,d\tau
```

the area A rewards precise matches as the allowed error grows from zero to one second. [the full derivation](models.md#one-to-one-matching) shows how to integrate the exact step function. the median error uses hits only.

**how high is chance?** the closest pair of test onsets is 1.40 s apart. at ±500 ms the three target windows are disjoint, each exactly one second long. for three independent, uniformly random picks, the probability of hitting a particular window at least once is

```math
\mathbb{E}[R_3(500)]=1-\left(1-\frac{1}{36}\right)^3\approx 0.08104
```

that gives 19.45 expected hits out of 240. the **uniform** row uses deterministic picks at 6, 18 and 30 seconds. its observed count can differ from this random reference.

## how jolt finds the first word

in the original run, the [v1 detector](https://github.com/rizamohamedt/jolt-mcp/blob/a088f9a/src/jolt/speech.py) streams 16 khz mono pcm into a frozen [silero vad 6.3](https://github.com/snakers4/silero-vad/tree/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01) on the cpu. it carries 64 samples of context between 512-sample frames and resets the recurrent state for each recording. no transcript is involved.

let `p` be the speech score every 32 ms. smooth with weights (¼, ½, ¼) and consider rising crossings of 0.5. at each crossing, let B and F be the mean raw scores over the preceding and following n frames, respectively. near a boundary the longer windows use the available frames.

```math
s_t = \left(1-0.25 B_8-0.75 B_{32}\right)
      \left(0.70 F_8+0.30 F_{24}\right)
```

require eight frames on each side, `B₈ < 0.4`, `F₈ ≥ 0.55` and `s ≥ 0.25`. this penalizes short dips between syllables and isolated spikes. move the timestamp back three frames (96 ms) to compensate for detection delay. keep the strongest transitions at least 1.2 seconds apart in rapid mode. the score ranks candidates within a clip. it is uncalibrated.

**training budget.** the three fitted baselines learn from the 80 training movies. jolt speech uses external pretraining, so the data budgets differ. silero's pretraining overlap with these movies is unknown. we checked the timing correction on training excerpts and fixed the settings before the [rerun](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50095532846). the [earlier comparison](https://github.com/rizamohamedt/jolt-mcp/blob/8b325a4/benchmarks/footage.md) had already exposed the test split. a fresh collection would be needed for blind validation.

## what the other systems see

the three local models share the [synthetic experiment's feature extractor and settings](models.md#training-and-controls). each 100 ms tick gets eleven log-power values and eleven frame differences over ±500 ms. a tick is positive if it falls within 100 ms of any training onset. 506 of the 28,800 training ticks qualify. we fit the scalers and models once using the original training audio and video. the decoder takes the best remaining score and blocks nearby ticks within 1.2 seconds until it has three picks.

all three jolt modes call `build_reel` with `shots=3` and a 12-second budget. speech mode uses `speech_starts=true` and `rapid=true`. standard and rapid use `visual=true` with their original audio and picture detectors. the other controls use fixed windows, 200 ms rms peaks or picture changes. every system gets the same source clips. all inference runs locally.

the task favors speech detectors. jolt standard and rapid rank highlights, so a reaction, cut or sound effect can be a useful pick and still score zero here. the sample also selects for a particular dialogue density. these estimates cover speech timing in the chosen films. they cannot establish viewer preference, comedy quality or performance on unedited camera footage.

## reproduce the run

from the repository root, put ffmpeg with libx264 and ffprobe on your path and install [uv](https://docs.astral.sh/uv/getting-started/installation/). omit `--fresh` to replay the [v1 ranking rule](speech_compare.py) on the original windows. the first command downloads public movie excerpts from the [cvdf mirror](https://github.com/cvdfoundation/ava-dataset#ava-speech-dataset), fits both sets of models and runs both audio levels. allow several gb for the cache and network transfers. rerunning reuses verified clips.

```sh
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/footage.py --cache build/ava --workers 4 --json > local-footage.json
```

to recompute the published scores offline from the saved predictions after installing the project dependencies, run

```sh
uv run --locked pytest -q tests/test_footage.py tests/test_model_stats.py
```

[the results file](footage.json) includes source ids, window starts, class labels, clip hashes, software versions and predictions. add `start_ms` to a local time in `truth_ms` or `picks_ms` to locate it in the source. differences in decoding and linear algebra libraries can shift predictions. [the workflow](../.github/workflows/footage.yml) runs on demand and saves the measurements for refitting.

[ava-speech v1.0 annotations](https://sites.research.google/gr/ava/download/) by google inc. are licensed under [cc by 4.0](https://creativecommons.org/licenses/by/4.0/). this experiment converts the interval labels to clip-relative starts and groups them by background. the repository contains no movie excerpts.

## repeatability

the [recorded run](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50095532846) used ubuntu 24.04, ffmpeg 6.1.1, python 3.13.18, scikit-learn 1.7.2 and onnx runtime 1.32.0. the results include the sha-256 digest of the [bundled weights](../src/jolt/data/silero_vad_16k_op15.onnx). the [mit license](../src/jolt/data/LICENSE.silero) ships with the model.

all 160 decoded clip hashes matched the [earlier run](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50092008579). rapid, standard, extra trees, logistic regression trained on movies and the three simple controls reproduced every timestamp at both gains. the saved feature values differed by at most 0.000016. the movie-trained mlp moved from 90 to 91 hits on original audio and from 83 to 85 at −12 db. use the [saved timestamps](footage.json) for exact replay.
