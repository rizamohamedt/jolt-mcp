# Can a cut keep every marked frame within a hard time limit?

This **planning benchmark** checks which source frames the edit list keeps. The [six-case counter test](README.md) checks encoded MP4 frames separately.

## Results

The [script](budgets.py) generated 1,200 layouts, each in two orders at four feasible budgets. Both methods used exactly the assigned duration in all 9,600 paired comparisons. Jolt also rejected 2,400 requests one frame below the minimum and reported the correct minimum every time.

| Method | Intact marks | Cuts with every mark intact | Output frames | Missing marked frames | Repeated frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Jolt | 53,384 / 53,384 (100.0%) | 9,600 / 9,600 | 4,877,222 | 0 | 0 |
| Fixed | 38,114 / 53,384 (71.4%) | 3,781 / 9,600 | 4,877,222 | 256,073 | 207,868 |

## Distribution per cut

Each cell with four values gives the median, 95th percentile, 99th percentile and maximum in frames, using nearest ranks. At 30 fps, 30 frames equal one second. Jolt had zero missing and repeated frames in every group.

| Group | Fixed cuts with every mark intact | Fixed missing frames | Fixed repeated frames |
| --- | ---: | ---: | ---: |
| All | 3,781 / 9,600 | 12 / 89 / 114 / 145 | 0 / 106 / 190 / 274 |
| Separated, equal length | 1,600 / 1,600 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Separated, mixed lengths | 677 / 1,600 | 14 / 94 / 114 / 134 | 0 / 0 / 0 / 0 |
| Touching | 83 / 1,600 | 26 / 66 / 81 / 93 | 43 / 90 / 108 / 124 |
| Overlapping | 179 / 1,600 | 33 / 97 / 125 / 145 | 73 / 196 / 231 / 274 |
| Edges | 563 / 1,600 | 19 / 95 / 115 / 129 | 0 / 0 / 0 / 0 |
| Multi-file | 679 / 1,600 | 11 / 94 / 114 / 129 | 0 / 0 / 0 / 0 |
| Minimum | 400 / 2,400 | 47 / 101 / 120 / 145 | 0 / 67 / 93 / 132 |
| One spare frame | 400 / 2,400 | 46 / 101 / 120 / 145 | 0 / 67 / 93 / 132 |
| Half the context | 1,160 / 2,400 | 1 / 44 / 62 / 78 | 0 / 118 / 156 / 198 |
| Full context | 1,821 / 2,400 | 0 / 23 / 39 / 60 | 0 / 178 / 228 / 274 |

Layout rows and budget rows group the same comparisons in two ways. The eight paired observations per layout share the same marks, so they are statistically dependent.

## Reproduce

From the repository root, run the full benchmark with seed `20261214` and 200 rounds. For a quick check use `--rounds 2`. The script prints this Markdown report and stops on any failed check.

```sh
uv run --frozen python benchmarks/budgets.py --seed 20261214 --rounds 200
```

## Inputs and checks

- Each round draws one layout per family. Each layout has 3–8 marked ranges of 24–120 whole frames on synthetic 60-second sources. The cases cover equal and variable lengths, touching ranges, overlapping pairs, both file edges and matching timestamps on different files. Each runs in source order and in a shuffled order.
- Every source frame has a unique integer ID. The minimum is the number of distinct marked IDs. Each range already exceeds the three-frame clip minimum, so concatenating the disjoint runs achieves that lower bound. Full context expands each mark by up to 45 frames before and 30 after, clips at file boundaries and counts the union. The two intermediate budgets add one frame or half the available context, rounded down.
- Fixed divides the same budget evenly across marks in request order, giving any leftover frames to the earliest windows. Each window centers on its mark and shifts inward at a file boundary. Jolt can merge marks and move spare frames between shots. Both receive the same ordered marks and frame budget.
- A mark is intact if its entire sequence occurs consecutively anywhere in the output, even across cuts. Missing frames are distinct marked IDs absent from the whole cut. Repeats count every use of any source ID after its first, including optional footage. Intentional replays are disabled here and [tested separately](../tests/test_replay.py).
- The check reconstructs IDs directly from the planned clip starts and durations. It verifies clip bounds, exact output length and each marked sequence at its reported timeline anchor. The one-frame-short requests test rejection only and are excluded from paired results.

The planner receives synthetic metadata for silent clips and runs with sound effects disabled. This comparison measures frame allocation against equal windows. It cannot establish highlight quality, speech detection, audio timing, rendering accuracy or speed.
