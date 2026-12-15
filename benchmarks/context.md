# Can Jolt find the setup and its reply?

Jolt recovered **17 of 19 labelled groups** from 22 synthetic English and Romanized Hinglish scenes. Four of its 21 suggestions were extra. This small regression test measures retrieval from clean subtitles. It cannot establish whether an audience finds a cut funny.

| Measure | Calculation | Result |
| --- | --- | ---: |
| Precision | 17 exact matches / 21 suggestions | 81.0% |
| Recall | 17 exact matches / 19 labels | 89.5% |
| Controls with no suggestion | 4 silent results / 6 negative scenes | 66.7% |

## Reproduce

Run from a checkout after installing the locked Python environment with `uv sync --frozen`.

```sh
uv run --offline --no-sync python benchmarks/context.py
uv run --offline --no-sync python benchmarks/context.py --json
```

The [fixture list](context.py) contains all 56 lines and their labels. Each scene runs separately through [dialogue.analyze](../src/jolt/dialogue.py) with its default limit of 24. The script writes 40 short SRT tracks and empty video path placeholders in a temporary directory. It reads no footage and requires no transcription model, network or FFmpeg. Two scenes supply “rocket” as a recurring phrase, including one where it appears only once.

## Matching rule

Each cue lasts one second, with a one-second gap. In the JSON, `A2` means the second cue in the first take. A hit requires the same group type and the exact sequence of files and cue intervals within the same scene. A second identical suggestion counts as an extra. Order among groups does not affect scoring. The table pools counts across scenes.

The labels cover interruptions, reversals, recording mishaps, dissent, recurring phrases, a question and reaction, and cues for speed or deadline graphics. In `snacks`, the requested order is poll → consensus → dissent, so `A1 A3 A2` moves the dissenting voice to the end. The score ignores graphic parameters and performance timing.

## Where it failed

- In `misdirection`, the detector paired a confident claim about flying a drone with “Wrong receipt” before reaching “It crashed”. That costs one miss and one extra suggestion.
- In `understatement`, the detector missed the contrast between a promised smooth landing and a landing in a tree.
- In `snacks`, “chai chahiye” appeared in both the poll and its reply. The detector also proposed a running joke. The label treats the shared wording as incidental.
- In two controls, a solar power slogan paired with a line about wait times, and an umbrella description paired with a printer failure.

These hand-written cases use known trigger words alongside counterexamples. Real conversations can involve overlapping speakers, transcription errors, unrelated topics and jokes with no verbal cue. Review the suggested pairings before using them.
