# caption starts in real lectures

**202 of 252 starts · 80.16% recall** on 84 excerpts from 31 linear algebra lectures. v2 found 188. each method got three picks per 36 seconds and a ±500 ms tolerance. the targets here are **caption resumes**. a separate [listening check](#what-the-captions-miss) found more speech returns than the captions indicated.

## what the captions miss

a lecturer can stop to write on the board while the same subtitle stays on screen. the next audible phrase then has no matching caption boundary. the reverse also happens. of 252 caption starts, 227 fell within half a second of a marked return after a one-second pause.

in [lecture 1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), take the 36 seconds starting at 11:37. the pick at **9.920 s** is a miss against the captions and a hit against the listening marks.

| reference | seconds from clip start | v3 hits |
| --- | --- | ---: |
| caption starts | 2.471 · 6.740 · 32.230 | 2 / 3 |
| audible returns | 6.500 · 10.000 · 17.200 · 32.250 | 3 / 4 |
| jolt v3 | 6.432 · 9.920 · 32.160 | |

the [listening marks](acoustic-labels.json) cover **all 84 clips**. one pass per clip used the audio and waveform or spectrogram without model predictions. a return needs at least one second without speech. all speakers and voiced fillers count. breathing, coughs and board sounds do not. these are approximate timings, with notes on borderline gaps and distant voices. there was no second rater.

| original audio | hits / audible starts | recall | precision |
| --- | ---: | ---: | ---: |
| jolt v3 | 249 / 436 | 57.11% | 98.81% |
| speech v2 | 247 / 436 | 56.65% | 98.02% |
| maximum with three picks | 252 / 436 | 57.80% | 100% |

all 50 v3 picks outside the caption tolerance matched a marked return. three caption hits missed the listening marks. 78 of 84 clips contained more than three audible starts. the six clips with exactly three had 18 hits in 18 tries, too few clips for a broad accuracy claim. the [separate audio-labeled test](audible.md) selects windows using the audible starts themselves.

## results against captions

v3 found all three targets in **42 of 84** clips, up from 33 with v2. error is the median absolute timing error among hits. area averages recall over tolerances from 0 to 1 s. the −12 db column counts hits after reducing the gain of the same audio without refitting.

| method | hits | recall | −12 db | error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| **jolt speech** | 202 / 252 | 80.16% | 203 | 55 ms | 0.7437 |
| speech v2 | 188 / 252 | 74.60% | 185 | 54 ms | 0.6957 |
| speech v1 | 139 / 252 | 55.16% | 138 | 68 ms | 0.5017 |
| extra trees | 87 / 252 | 34.52% | 68 | 140 ms | 0.3016 |
| mlp | 82 / 252 | 32.54% | 62 | 130 ms | 0.2878 |
| logistic regression | 63 / 252 | 25.00% | 64 | 150 ms | 0.2153 |
| jolt standard | 61 / 252 | 24.21% | 62 | 240 ms | 0.2029 |
| jolt rapid | 59 / 252 | 23.41% | 58 | 170 ms | 0.2020 |
| rms peaks | 33 / 252 | 13.10% | 33 | 240 ms | 0.1263 |
| uniform | 27 / 252 | 10.71% | 27 | 310 ms | 0.0957 |
| picture changes | 21 / 252 | 8.33% | 21 | 330 ms | 0.0705 |

## how much did the detector change?

the paired gain over v2 was **5.56 percentage points** (95% interval 2.33 to 9.24). v3 did better on 13 recordings, tied on 16 and did worse on two. the interval for v3 recall was 75.55% to 84.62%. the interactive comparison counts clips. inference keeps every clip from a lecture together.

for recording `i` with `nᵢ` clips and `hᵢ` hits, one bootstrap draw assigns multiplicity `wᵢ` to the whole recording. both methods share the same weights.

```math
R_b=\frac{\sum_i w_{bi}h_i}{3\sum_i w_{bi} n_i},\qquad
\Delta_b=R_b^{(3)}-R_b^{(2)}
```

[the scorer](model_stats.py) uses 10,000 draws, seed `917`. an exact paired sign-flip test reverses whole recording differences under exchangeability. for v3 against v2, the holm-adjusted p-value is 0.0057 across ten comparisons. the interval describes recordings in one course with one principal lecturer. it cannot measure generalization across speakers or genres.

## data and controls

the [manifest](lectures-manifest.json) includes every lecture in two mit opencourseware courses. [18.01 calculus](https://ocw.mit.edu/courses/18-01-single-variable-calculus-fall-2006/) supplied 19 development clips from 11 lectures. [18.06 linear algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) supplied all 84 test clips. the [ranking rule and selections](https://github.com/rizamohamedt/jolt-mcp/tree/4077399) were fixed before scoring the held-out course. no test labels, subtitles or transcripts enter the detector. external pretraining exposure is unknown.

a label is the first speech cue following a caption gap of at least one second. 251 of 252 gaps lasted at least two seconds. the [selector](lectures.py) scans each lecture in one-second steps. eligible 36 s windows contain exactly three starts with a second of margin at each end. sha-256 ordering selects up to three disjoint windows per lecture. the same 19 training clips fit [three local baselines](models.md#training-and-controls) on 6,840 ticks, 116 positive. the mlp reached the fixed 150-iteration limit before convergence. v1 and v2 use their [frozen rules](speech_compare.py).

## reproduce

the scorer reads [saved predictions](onsets.json) offline. to repeat inference, install ffmpeg and uv, then run the following commands from the repository root. the last two commands use the network.

```sh
uv run --locked python benchmarks/acoustic.py > listening-replay.json
python3 benchmarks/lectures.py --verify
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/onsets.py --cache build/lectures --workers 5 --json > local-onsets.json
```

derived timings from david jerison and gilbert strang, mit opencourseware, [cc by-nc-sa 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). source links and caption hashes are in the manifest. the repository does not distribute the recordings.
