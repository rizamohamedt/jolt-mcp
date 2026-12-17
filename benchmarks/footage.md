# when does speech start?

eight systems, 80 held-out movie excerpts, three picks per clip. a hit must land within half a second of a human-labeled transition into speech. another 80 movies supply the training data.

**extra trees found 94 of 240 starts. jolt rapid found 51.** train the same trees on synthetic clips and they find 34 starts on the same test footage.

## the eight systems

every system made 240 picks. the quieter column replays the same soundtrack at −12 db without refitting. error is the median absolute offset on matched events. area averages recall as the allowed error grows from zero to one second. higher is better.

| system | hits / 240 | recall | hits at −12 db | median error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| extra trees | 94 | 39.17% | 95 | 50 ms | 0.3674 |
| mlp | 90 | 37.50% | 83 | 60 ms | 0.3558 |
| logistic regression | 83 | 34.58% | 83 | 50 ms | 0.3342 |
| **jolt rapid** | 51 | 21.25% | 46 | 290 ms | 0.1671 |
| jolt standard | 50 | 20.83% | 44 | 240 ms | 0.1713 |
| rms peaks | 36 | 15.00% | 36 | 280 ms | 0.1442 |
| uniform | 21 | 8.75% | 21 | 240 ms | 0.0880 |
| picture changes | 19 | 7.92% | 19 | 180 ms | 0.0826 |

**timing explains part of the gap.** extra trees landed within 100 ms on 72 events. jolt rapid did that twice. among rapid's 51 matches at the 500 ms cutoff, 46 picks came after speech started and five came before. the median signed offset was +260 ms. the corresponding median for extra trees was zero. those medians exclude misses.

## one clip, three starts

in `N1K2bEZLL_A.mkv` the excerpt begins at 15:30. the three clean speech starts below are relative to that point. each cell shows the matched pick and its signed error.

| target | jolt rapid | logistic regression | extra trees |
| --- | ---: | ---: | ---: |
| 12.71 s | 12.95 s (+240 ms) | 12.80 s (+90 ms) | 12.80 s (+90 ms) |
| 19.59 s | missed | 19.60 s (+10 ms) | missed |
| 22.23 s | 22.55 s (+320 ms) | 22.30 s (+70 ms) | 22.30 s (+70 ms) |

rapid spent its other pick at 29.75 s and extra trees at 25.10 s. the loudness control picked 20.10 s, just 10 ms outside the middle target's scoring window. [inspect all picks](footage.json) under `test` at index field `5`.

## timing and background

the first four columns count hits out of 240. the last two split the ±500 ms result by the majority background label in each clip. the music or noise group has nearly three times as many starts, so compare the fractions.

| system | ±100 ms | ±250 ms | ±500 ms | ±1,000 ms | clean / 63 | music or noise / 177 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| extra trees | 72 | 93 | 94 | 96 | 31 | 63 |
| mlp | 70 | 88 | 90 | 98 | 28 | 62 |
| logistic regression | 66 | 83 | 83 | 91 | 30 | 53 |
| **jolt rapid** | 2 | 20 | 51 | 68 | 19 | 32 |
| jolt standard | 4 | 27 | 50 | 66 | 15 | 35 |
| rms peaks | 1 | 13 | 36 | 66 | 10 | 26 |
| uniform | 4 | 11 | 21 | 46 | 4 | 17 |
| picture changes | 6 | 11 | 19 | 35 | 4 | 15 |

extra trees found 49.21% of starts in mostly clean clips and 35.59% in the other group. rapid found 30.16% and 18.08% respectively. the clips differ in many ways, so these gaps cannot isolate the effect of background sound.

## what transfers from synthetic clips?

each row uses one architecture with the same settings and decoder. the synthetic fit uses the original 160 generated training clips. the movie fit uses the 80 training movies. all four columns score the same 240 real starts at ±500 ms. only the last two use the quieter audio.

| model | synthetic fit | movie fit | synthetic fit at −12 db | movie fit at −12 db |
| --- | ---: | ---: | ---: | ---: |
| extra trees | 34 | 94 | 21 | 95 |
| mlp | 17 | 90 | 17 | 83 |
| logistic regression | 52 | 83 | 52 | 83 |

the mlp gained 73 hits on the original soundtrack when trained on movies. its movie fit reached the preset 150-epoch limit before convergence. we kept those weights. the training sets differ in size, signal distribution and target definition, so this comparison measures the combined change. neither replay adds independent test clips.

## paired differences

rapid scored **21.25%** with a 95% bootstrap interval of **15.42% to 27.08%**. extra trees scored **39.17%** with an interval of **33.75% to 44.58%**. the table compares rapid to each other method on the same clips. differences are percentage points. wins, ties and losses count movies.

| rapid vs. | difference | paired 95% interval | w / t / l | adjusted p |
| --- | ---: | ---: | ---: | ---: |
| extra trees | −17.92 | [−24.17, −11.67] | 10 / 26 / 44 | 5.547 × 10⁻⁶ |
| mlp | −16.25 | [−22.08, −10.42] | 9 / 30 / 41 | 9.307 × 10⁻⁶ |
| logistic regression | −13.33 | [−18.33, −8.33] | 3 / 48 / 29 | 8.70 × 10⁻⁶ |
| jolt standard | +0.42 | [−3.75, +4.58] | 11 / 59 / 10 | 1 |
| rms peaks | +6.25 | [+1.25, +11.67] | 23 / 46 / 11 | 0.06203 |
| uniform | +12.50 | [+6.25, +18.75] | 32 / 37 / 11 | 0.001286 |
| picture changes | +13.33 | [+7.50, +19.17] | 33 / 40 / 7 | 0.0002105 |

the [paired calculation](models.md#paired-uncertainty) resamples the 21 mostly clean and 59 other test movies separately, holding all predictions for each movie together. the intervals use 10,000 draws with seed `917`, conditional on the fitted models. the two-sided sign-flip tests use the original gain at ±500 ms. holm correction covers all seven comparisons. the intervals are individual, with no family-wise adjustment.

rapid gained just one hit over standard. the paired interval includes zero. its 15-hit lead over rms also falls short of the 5% threshold after adjustment. the clearest gaps favor all three movie-trained models over rapid.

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

## what the models see

the three local models share the [synthetic experiment's feature extractor and settings](models.md#training-and-controls). each 100 ms tick gets eleven log-power values and eleven frame differences over ±500 ms. a tick is positive if it falls within 100 ms of any training onset. 506 of the 28,800 training ticks qualify. we fit the scalers and models once using the original training audio and video. the decoder takes the best remaining score and blocks nearby ticks within 1.2 seconds until it has three picks.

jolt's two runs both use `visual=true`, `shots=3` and a 12-second draft budget. standard uses `rapid=false`. the controls use fixed windows, 200 ms rms peaks or picture changes. none of those five methods receives the speech labels for training. all eight evaluate the same video and soundtrack. there are no transcripts or cloud model calls.

the task favors systems trained to locate speech. jolt ranks moments for editing, so a reaction, a cut or a sound effect can be a useful pick and still score zero here. the sample also selects for a particular dialogue density. these estimates cover speech timing in the chosen films. they cannot establish viewer preference, comedy quality or performance on unedited camera footage.

## reproduce the run

from the repository root, put ffmpeg with libx264 and ffprobe on your path and install [uv](https://docs.astral.sh/uv/getting-started/installation/). the first command downloads public movie excerpts from the [cvdf mirror](https://github.com/cvdfoundation/ava-dataset#ava-speech-dataset), fits both sets of models and runs both audio levels. allow several gb for the cache and network transfers. rerunning reuses verified clips.

```sh
uv run --locked --with scikit-learn==1.7.2 python benchmarks/footage.py --cache build/ava --workers 4 --json > local-footage.json
```

to recompute the published scores offline from the saved predictions after installing the project dependencies, run

```sh
uv run --locked pytest -q tests/test_footage.py tests/test_model_stats.py
```

[the results file](footage.json) includes source ids, window starts, class labels, clip hashes, software versions and predictions. add `start_ms` to a local time in `truth_ms` or `picks_ms` to locate it in the source. differences in decoding and linear algebra libraries can shift predictions. [the workflow](../.github/workflows/footage.yml) runs on demand and saves the measurements for refitting.

[ava-speech v1.0 annotations](https://sites.research.google/gr/ava/download/) by google inc. are licensed under [cc by 4.0](https://creativecommons.org/licenses/by/4.0/). this experiment converts the interval labels to clip-relative starts and groups them by background. the repository contains no movie excerpts.

## repeatability

the [recorded run](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50092008579) used ubuntu 24.04, ffmpeg 6.1.1, python 3.13.18 and scikit-learn 1.7.2. a macos refit using the runner's movie features reproduced all six movie-trained hit totals across both gains. extra trees still selected different timestamp sets on 13 of 80 original clips.

decoding the sources again is more sensitive. across 43 test clips decoded separately with ffmpeg 9.0.2 on macos, rapid kept the exact same set of timestamps on 20. regenerating the synthetic training clips locally also moved the transfer totals by up to three hits. use the [saved timestamps](footage.json) to check the reported scores exactly.
