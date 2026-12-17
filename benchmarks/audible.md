# speech starts after a pause

**94.33% recall with three picks** on 47 new lecture clips. jolt v3 found 133 of 141 marked starts within ±500 ms. v2 found 134. each 36 s clip contains exactly three returns after at least one second without speech. the marks come from one listening pass without independent human validation. [see what happens when the count varies](#all-36-recordings).

## three picks per clip

32 of 36 lectures had eligible windows. jolt found all three starts in **39 of 47 clips**. it matched 85 of 90 in algorithms and 48 of 51 in python. tightening the tolerance to ±250 ms left 130 hits, and ±100 ms left 113.

each pick can match one start. unfilled slots count against recall. error is the median absolute timing error among hits. area averages recall over tolerances from zero to one second. the −12 db column gives the hit count on quieter copies of the same clips. [download all predictions](audible.json).

| method | hits | recall | −12 db | error | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| speech v2 | 134 / 141 | 95.04% | 133 | 71 ms | 0.8754 |
| **jolt speech** | 133 / 141 | 94.33% | 132 | 70 ms | 0.8708 |
| speech v1 | 121 / 141 | 85.82% | 121 | 76 ms | 0.7855 |
| logistic regression | 51 / 141 | 36.17% | 51 | 150 ms | 0.3050 |
| extra trees | 49 / 141 | 34.75% | 43 | 150 ms | 0.3000 |
| mlp | 42 / 141 | 29.79% | 28 | 150 ms | 0.2560 |
| jolt rapid | 29 / 141 | 20.57% | 30 | 300 ms | 0.1582 |
| jolt standard | 28 / 141 | 19.86% | 29 | 275 ms | 0.1571 |
| rms peaks | 25 / 141 | 17.73% | 25 | 250 ms | 0.1394 |
| picture changes | 20 / 141 | 14.18% | 20 | 325 ms | 0.1209 |
| uniform | 14 / 141 | 9.93% | 14 | 225 ms | 0.0844 |

## uncertainty

the 95% interval for v3 recall is **90.78% to 97.44%**. the paired difference from v2 is −0.71 percentage points (95% interval −2.17 to 0.00). the two versions tied on 31 recordings. v2 led on one. the chart above counts clips.

[paired bootstrap draws](onsets.md#how-much-did-the-detector-change) resample whole recordings within each course 10,000 times with seed `917`. the exact sign-flip test gives a holm-adjusted p-value of 1 across ten comparisons. these intervals describe sampling across recordings in two courses. they do not capture uncertainty in listening marks or transfer to other kinds of footage.

## all 36 recordings

what happens if we keep every second of the 36 excerpts? the [full replay](continuous.json) splits 64 minutes and 48 seconds into 108 consecutive 36 s clips. these overlap the primary test. each clip gets three picks even if it has zero or nine starts. there are no edge exclusions.

| original audio | hits / starts | recall | precision |
| --- | ---: | ---: | ---: |
| jolt v3 | 255 / 389 | 65.55% | 78.70% |
| speech v2 | 256 / 389 | 65.81% | 79.01% |

49 clips contain more than three starts. with `nᵢ` marked returns in clip `i`, the most any three-pick method can cover is the sum of `min(3, nᵢ)`. here that gives **265 of 389 (68.12%)**. the cap accounts for at least 124 of v3’s 134 misses. a shorter input window or a larger budget is needed to cover dense dialogue.

## how the clips were chosen

the [ranker](https://github.com/rizamohamedt/jolt-mcp/tree/263d17e) was fixed before testing two new courses from mit opencourseware. [6.006 algorithms](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/) contributed 24 recordings and [6.0001 python](https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/) contributed 12. neither course was used for development. exposure during external pretraining is unknown.

1. [sample](audible.py) 108 seconds from each of the 36 recordings. the start in seconds is `180 + sha256("jolt:audible:v1:<file>") mod 1800`, treating the digest as an unsigned big-endian integer.
2. mark every return after at least one second without speech. a single listening pass with waveform or spectrogram checks included voiced hesitations and other speakers, excluding breaths, coughs and board noise. the [timings and notes](audible-labels.json) were recorded without seeing predictions or captions. times are approximate to 50 ms, with no independent human validation. borderline gaps can change which clips qualify.
3. [scan](lectures.py) in one-second steps for 36 s windows with exactly three marks and at least one second of margin at each end. sort by the sha-256 of `jolt:lectures:v1:<file>:<start_ms>` and take up to three nonoverlapping windows per recording. [freeze the marks](https://github.com/rizamohamedt/jolt-mcp/commit/827a9da) before running inference.

the [three fitted models](models.md#training-and-controls) share 19 clips from 11 separate [calculus lectures](onsets.md#data-and-controls) with caption labels. 116 of 6,840 training ticks were positive. the mlp reached 150 iterations before convergence. jolt uses pretrained local speech models. training budgets differ. every method gets the same test audio at both gain levels. no label, caption or transcript enters the detector.

## why starts get missed

**all eight misses were ranking errors** on the 47-clip test. after scoring, a [separate replay](audible-misses.json) verified the three selected times and inspected the unused suggestions. four missed starts ranked fourth, two fifth and two sixth. widening the tolerance to ±1 s recovered none.

in `cs-02` at 5:26, two starts came just 1.2 seconds apart. both versions found the first. v3 put the second at 22.080 s, just 70 ms from the mark, but ranked it fifth behind a pick at 15.872 s. v2 kept it in third. that one decision accounts for the entire difference in hit count.

a pause between words can be loud. a lecturer writes on the board, the microphone picks up room noise, then the voice comes back quietly. a volume peak can land on the writing. a detector looking for a sudden jump in voice probability can miss the first words.

[an error audit](misses.py) of [80 film scenes](fresh.md) found that v2 missed 58 starts. 28 were in positions four through nine, including 17 in fourth place. the other 30 were absent from the saved list of up to nine candidates. **40 of 57 false picks occurred inside annotated speech.** moving the cutoff to ±1 s added only three hits. short gaps were harder. v2 found 22 of 41 starts after breaks shorter than one second and 160 of 199 after longer breaks.

## the ranking rule

[the detector](../src/jolt/speech.py) runs the same two local voice models as [v2](fresh.md#how-the-detector-works). it mixes pyannote's centered segmentation score `P` and silero's causal score `S` on a 32 ms grid. the shift accounts for silero's lag.

```math
p_t=0.55P_t+0.45S_{t+3},\qquad D_n(t)=F_n(t)-B_n(t)
```

`Bₙ` and `Fₙ` average the preceding and following `n` frames. a candidate can now come from a peak at **128, 320 or 576 ms**. the shortest scale catches sharp starts. the wider scales let the voice build gradually. three of the next six frames still need evidence of speech.

the previous rule stopped distinguishing silence lengths after 36 frames. v3 counts back to the last stable speech region, where at least eight of twelve frames exceed 0.55. a click alone cannot reset this clock. let `g` be the resulting gap in frames. `A` is high when both models independently see a rise over a 480 ms window.

```math
L=1+0.35\min(1,\max(0,(g-30)/45)),\qquad
A=\sqrt{\max(0,D_{15}^{P}(t))\max(0,D_{15}^{S}(t+3))}
```

the score extends [the v2 formula](fresh.md#how-the-detector-works) with the pause bonus, model agreement and the next two seconds of speech. the pause bonus stops growing at 2.4 seconds. a short reply can still rank first.

```math
s_3=\tfrac{1}{2}s_2 L(1+0.25 A)(1+0.25 F_{64})
```

scores rank candidates within the recording. they are uncalibrated. rapid mode keeps starts at least 1.2 s apart. the benchmark uses only the three selected times returned by `build_reel`.

## same clips, different detector

the [linux replay](https://github.com/rizamohamedt/jolt-mcp/actions/runs/50104681079) matched every original clip hash and repeated all three published v2 hit counts. these sets informed development. the two broadcast tests share 64 recordings, so the rows stay separate.

| test | v2 hits | v3 hits | v3 recall | v3 at −12 db |
| --- | ---: | ---: | ---: | ---: |
| [movies](fresh.md) | 182 / 240 | 187 / 240 | 77.92% | 188 |
| [broadcast · ≥1 s](pauses.md) | 158 / 204 | 159 / 204 | 77.94% | 158 |
| [broadcast · any gap](broadcast.md) | 203 / 318 | 202 / 318 | 63.52% | 202 |

the film gain was 2.08 percentage points. its paired 95% interval runs from −0.42 to +4.58 points. very short interruptions remain the hardest case. the all-gap score slipped by one start. the linux replay uses ffmpeg 6.1.1. a local ffmpeg 9 run gave 186 and 188 film hits respectively. compare versions within a run. at reduced gain the broadcast file hashes differ from the earlier mac encodes. [replay data](regression.json) includes those hashes.

## reproduce

run from the repository root with uv, ffmpeg and ffprobe. reading the saved files requires no media. the inference commands download the selected excerpts and cache them locally.

```sh
uv run --locked pytest -q tests/test_onsets.py tests/test_regression.py tests/test_speech.py tests/test_listening.py
python3 benchmarks/misses.py --cache build/replay
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/onsets.py --audible --cache build/lectures --workers 5 --json > local-audible.json
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/misses.py --audible --cache build/lectures > local-misses.json
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/continuous.py --cache build/lectures --workers 4 > local-continuous.json
uv run --locked --extra speech --with scikit-learn==1.7.2 python benchmarks/regression.py --cache build/replay --workers 6 --json > local-replay.json
```

derived timings from erik demaine and srini devadas (6.006), ana bell, eric grimson and john guttag (6.0001), and david jerison (18.01), mit opencourseware, [cc by-nc-sa 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). source urls are in the manifests. recordings stay out of the repository.

[try speech mode](../README.md#cut-on-speech-starts) · [compare caption timing](onsets.md) · [read the scorer](model_stats.py)
