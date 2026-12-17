# three picks per clip

eight systems get the same 160 synthetic clips. each clip has three marked events in 36 seconds of footage. how many can each system find within half a second?

**jolt rapid found 468 of 480 events.** logistic regression, extra trees and a small neural network each found 480. on clips with closely spaced events, switching from standard to rapid recovered all 40 missing events.

## held-out results

[see the same systems on real movie footage](footage.md) for speech onset timing and the effect of changing the training data.

160 test recordings, 40 per group, all synthetic. every method used exactly three picks on every clean clip. that makes micro precision equal to recall in this run. “complete” counts clips with three distinct matches. the area column integrates recall over timing tolerances from 0 to 1 second.

| method | hits / 480 | recall at ±500 ms | complete / 160 | median error on hits | area |
| --- | ---: | ---: | ---: | ---: | ---: |
| logistic regression | 480 | 100.00% | 160 | 0 ms | 0.9677 |
| extra trees | 480 | 100.00% | 160 | 100 ms | 0.9173 |
| mlp | 480 | 100.00% | 160 | 100 ms | 0.9079 |
| **jolt rapid** | **468** | **97.50%** | **148** | **50 ms** | **0.9229** |
| jolt standard | 393 | 81.88% | 79 | 50 ms | 0.7745 |
| rms peaks | 335 | 69.79% | 36 | 0 ms | 0.6654 |
| picture changes | 287 | 59.79% | 25 | 200 ms | 0.5010 |
| uniform | 84 | 17.50% | 2 | 300 ms | 0.1577 |

**why integrate over time?** the neural net and logistic regression tied at 500 ms. at 100 ms the neural net still got all 480, but logistic regression centered more of them exactly. a detector that lands 100 ms late earns 90% of the area of an exact pick. the median alone also hides misses. rms has a median error of zero on hits but missed 145 events.

## where rapid helps

| held-out group | standard | rapid | logistic | extra trees | mlp |
| --- | ---: | ---: | ---: | ---: | ---: |
| clear audio and picture | 120 | 120 | 120 | 120 | 120 |
| split across modalities | 110 | 110 | 120 | 120 | 120 |
| strong distractors | 83 | 118 | 120 | 120 | 120 |
| close pair | 80 | 120 | 120 | 120 | 120 |

ten of rapid's twelve misses came from split clips. all ten were picture-only events picked 600–700 ms late. in `Split` clip `6`, the labels were 7.80, 19.80 and 30.10 s. rapid picked 7.75, 30.05 and 20.50 s. the middle event missed the cutoff by 200 ms. logistic regression picked 7.80, 19.70 and 30.10 s. inspect the [individual predictions](models.json) to trace each error.

## training and controls

the [generator](retrieval.py) encodes clips with 10 fps grayscale scenes and 16 khz mono audio. each clip has three 600 ms targets, four audio distractors and four visual distractors. the split group includes a sound-only target and a picture-only target. the close group places two targets 1.5–2.4 s apart.

- **split** · seed `301211` creates 160 training clips. seed `721297` creates 160 test clips. no clip contributes ticks to both sets. each split covers 96 minutes.
- **features** · at 100 ms intervals, measure log mean-square amplitude and mean absolute frame difference after resizing to 64 × 36. concatenate 11 adjacent samples of both traces, repeating the edge value at boundaries. there are 22 features per tick. no absolute time, group label or filename enters the model.
- **labels** · a training tick is positive within ±100 ms of a target. 1,440 of 57,600 training ticks are positive. held-out evaluation uses one-to-one matching at ±500 ms. feature scalers fit only on training data.

```math
a_t=10\log_{10}\left(10^{-10}+\frac{1}{1600}\sum_{i=1}^{1600}s_{t,i}^{2}\right)
```

```math
v_t=\frac{\lVert I_t-I_{t-1}\rVert_1}{255\cdot64\cdot36},\quad x_t=(a_{t-5:t+5},v_{t-5:t+5})\in\mathbb{R}^{22}
```

the [three fitted models](models.py) score all 360 ticks. the decoder takes the highest score, removes candidates less than 1.2 s away and repeats up to three times. exact ties go to the earlier tick.

| model | fixed configuration |
| --- | --- |
| logistic regression | standardized features, balanced class weights, l2 regularization, `C=1`, lbfgs |
| extremely randomized trees | 128 trees, depth ≤12, ≥3 samples per leaf, balanced class weights |
| multilayer perceptron | standardized features, 22 → 32 → 16 → 1, relu, adam, batches of 256, at most 150 epochs |

the logistic score is the sigmoid of an affine projection. the mlp inserts two learned nonlinear transformations. the tree ensemble averages leaf probabilities across 128 randomized partitions. these models are benchmark dependencies only.

```math
p_{\mathrm{log}}(x)=\sigma(w^\top x+b),\quad \sigma(z)=(1+e^{-z})^{-1}
```

```math
p_{\mathrm{mlp}}(x)=\sigma(w_3^\top\rho(W_2\rho(W_1x+b_1)+b_2)+b_3),\quad \rho(z)=\max(0,z)
```

the controls pick the midpoints of three equal windows, [rms peaks](../src/jolt/engine.py) or [picture changes](../src/jolt/scene.py). both [jolt runs](../src/jolt/reel.py) request `shots=3`, `target_seconds=12` and `visual=true`. “standard” means `rapid=false`. the results json calls it `jolt default`. the normal brief defaults to `visual=false`. rapid also changes overlap accounting and cross-modal support, so the comparison measures the whole policy.

## one-to-one matching

let each clip have three labels and at most three picks. an edge is eligible when the absolute timestamp error is at most the tolerance. every pick and every label can appear at most once. [the scorer](model_stats.py) maximizes the number of matches, then minimizes total absolute error, enumerating at most six assignments per clip.

```math
H_i(\tau)=\max_{M\in\mathcal{M}_i(\tau)}|M|,\qquad R(\tau)=\frac{1}{3n}\sum_{i=1}^{n}H_i(\tau)
```

define `b(i,k)` as the smallest tolerance that allows at least k matches for clip i. a missing pick has infinite threshold. the exact area comes from integrating the step function, with time in milliseconds. the four reported tolerances are samples for inspection.

```math
A=\frac{1}{1000}\int_0^{1000}R(\tau)\,d\tau
=\frac{\sum_{i=1}^n\sum_{k=1}^3\max(0,1000-b_{ik})}{3000n}
```

## paired uncertainty

the primary comparison uses ±500 ms. each difference is **rapid minus the other system** in percentage points. wins, ties and losses count clips by number of hits. resample 40 clips with replacement within each group, keeping all three events and all methods together. the 2.5th and 97.5th percentiles of 10,000 paired draws give the 95% intervals. seed `917`.

| opponent | difference | paired 95% interval | w / t / l | holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| logistic regression | −2.50 | [−3.75, −1.25] | 0 / 148 / 12 | 0.001465 |
| extra trees | −2.50 | [−3.75, −1.25] | 0 / 148 / 12 | 0.001465 |
| mlp | −2.50 | [−3.75, −1.25] | 0 / 148 / 12 | 0.001465 |
| jolt standard | +15.63 | [+14.17, +17.08] | 70 / 90 / 0 | 6.78 × 10⁻²¹ |
| rms peaks | +27.71 | [+25.21, +30.21] | 113 / 47 / 0 | 9.63 × 10⁻³⁴ |
| picture changes | +37.71 | [+34.79, +40.63] | 134 / 26 / 0 | 5.51 × 10⁻⁴⁰ |
| uniform | +80.00 | [+76.46, +83.54] | 157 / 3 / 0 | 7.66 × 10⁻⁴⁷ |

for clip i, let `dᵢ` be the difference in hits. under independent within-clip exchangeability of the two systems, each nonzero difference has a fair random sign. start with one way to make a sum of zero. for each nonzero difference, count the ways to reach every possible signed sum using integer arithmetic.

```math
C_0(s)=\mathbf{1}[s=0],\quad C_j(s)=C_{j-1}(s-|d_j|)+C_{j-1}(s+|d_j|)
```

with m nonzero differences, the exact two-sided tail includes equal extremes. sort the seven p-values in increasing order and apply holm's step-down correction.

```math
p=2^{-m}\sum_{|s|\ge|\sum_i d_i|} C_m(s),\quad p^{\mathrm{adj}}_{(j)}=\min\left(1,\max_{k\le j}(8-k)p_{(k)}\right)
```

against each trained model, only 12 clips differed. all 12 favored that model. just two of 4,096 sign patterns are equally extreme, giving a raw p of 0.000488 and an adjusted p of 0.001465.

## what changes at −12 db?

all three learned models tied at the main cutoff. to probe that ceiling, we replayed the **same** 160 test clips with quieter audio. ffmpeg copies the video stream, scales the samples by about 0.2512 and rounds back to 16-bit pcm. the labels, trained weights, scalers and decoding rules stay fixed. this is an exploratory check on the same observations. the paired tests above use only the original audio.

| method | original hits | quieter hits | change | clips with different timestamps |
| --- | ---: | ---: | ---: | ---: |
| logistic regression | 480 | 480 | 0 | 0 |
| extra trees | 480 | 385 | −95 | 140 |
| mlp | 480 | 387 | −93 | 160 |
| **jolt rapid** | **468** | **467** | **−1** | **4** |
| jolt standard | 393 | 392 | −1 | 2 |
| rms peaks | 335 | 335 | 0 | 1 |
| picture changes | 287 | 287 | 0 | 0 |
| uniform | 84 | 84 | 0 | 0 |

the last column ignores the order of the three picks. the mlp changed at least one timestamp on every clip, yet it still found all 240 targets across the clear and close-pair groups. the 93 misses came from split and clutter clips.

**why did logistic regression keep exactly the same picks?** let g be a positive amplitude multiplier. ignoring quantization and the small log floor, the power term scales by g squared. each log-power feature shifts by the same number of decibels.

```math
a'_t=10\log_{10}(g^2 P_t)=a_t+20\log_{10}g,\qquad g=10^{-12/20}
```

write z for the logit and let A index the eleven audio features. each feature has a fixed training mean and standard deviation. the gain adds one constant to every tick's logit.

```math
z_t=b+\sum_j w_j\frac{x_{tj}-\mu_j}{\sigma_j},\qquad
z'_t-z_t=-12\sum_{j\in A}\frac{w_j}{\sigma_j}
```

the constant cancels in every pairwise difference. the sigmoid preserves order, so greedy peak selection sees the same ranking in exact arithmetic. even with pcm rounding, all 160 ordered lists stayed identical here. a tree can cross a split threshold under the same change. a relu network can switch active units. neither has that ranking guarantee.

## what the numbers cover

these scores measure timestamp retrieval on generated flashes and tones. a fixed detector can exploit regularities in the signal, and the fitted models see the same generator during training. their 100 ms grid lines up with the labels. jolt samples picture changes at 2 hz and reports audio window centers. the rms control uses 200 ms windows. each system also applies its own spacing rules. this compares complete pipelines under a common pick budget.

the 95% bootstrap interval for rapid is **96.25% to 98.75%**. intervals condition on the fitted weights, training set and four equally weighted groups. all three trained models score 100% in every resample because every observed test clip was complete. fresh training seeds, a different generator or camera footage could change that. the test says nothing about joke quality, editorial taste or cloud models.

## reproduce the run

from the repository root, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and put ffmpeg with libx264 and ffprobe on your path. the first command runs a small wiring check. the second fits all three models, evaluates both audio levels and saves the timestamps. the third recomputes the published results from the checked-in predictions.

```sh
uv run --locked --with scikit-learn==1.7.2 python benchmarks/models.py --smoke
uv run --locked --with scikit-learn==1.7.2 python benchmarks/models.py --workers 5 --json > local-results.json
uv run --locked pytest -q tests/test_model_stats.py
```

the run used python 3.13.15, ffmpeg 9.0.2, numpy 2.5.5, scipy 1.18.1 and scikit-learn 1.7.2. the tree and mlp seed is `1643`. different codec and numerical libraries can shift predictions. the app itself needs no trained model for this scan.

[experiment](models.py) · [scorer](model_stats.py) · [labels and predictions](models.json) · [other benchmarks](README.md)
