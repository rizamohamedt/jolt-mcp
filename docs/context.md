# Build a joke across recordings

A speaker signs off in one recording. In another, somebody has one more question. Jolt can put the two lines back to back, start a clock on the sign-off, stop it on the interruption and return to the exchange later with the rest of the question.

Use the [source checkout](../README.md#connect) for these tools. The published 0.3.0 desktop bundle predates them. To build locally, follow the [desktop bundle instructions](../CONTRIBUTING.md#desktop-bundle).

## Ask Codex or Claude

> Look through takes for a vote where someone disagrees quietly and a phrase that keeps coming back. Use Jolt to draft 30 seconds. Replay the lone vote and count each repeat. Keep the words private and show me the plan before exporting.

For automatic selection, pass `{"story":{"selection":{"folder":"takes"}}}` to `plan_story`. No source times or search phrases are required. To inspect the matches first, pass `{"selection":{"folder":"takes"}}` to `find_context` and send the groups you want to `plan_story`.

Jolt uses same-name UTF-8 subtitles such as `takes/walk.srt` for `takes/walk.mp4`. With [local Whisper configured](transcription.md), it also listens to uncaptioned clips up to 60 seconds long. Each scan discards its temporary transcript. Set `listen=false` in the selection for subtitles only. For longer recordings or captions you want to keep, ask for `transcribe_clips` first. For silent footage use [picture and sound scanning](finishing.md). The existing `render_comedy` command still uses that scan.

## Inspect the evidence

1. Call `find_context` with `{"selection":{"folder":"takes","phrases":["five more minutes"]}}`. You can specify `files` instead of a folder. Inspect up to 64 recordings per batch. Use `scout_clips` to shortlist larger folders.
2. Check `listened` for the number of temporary tracks and `missing` and `skipped` for gaps. Results include whole subtitle spans in seconds, a reason for each grouping and suggested delivery. A pairing across files can imply a conversation that never happened. Check both sides before keeping it.
3. Call `read_dialogue` with a relative `file` and source time `at`. It can listen to the selected clip again if needed. It returns nearby `ranges`, a zero-based `focus_index` and adjacent page times. Set `before` and `after` from 0 to 8. If no cue is in focus, a separate `preview_range` lets you inspect the picture with permission.
4. Pass your chosen `groups` to `plan_story`. For an automatic first pass, use `{"selection":{"folder":"takes"},"target_seconds":30}` as the story. Jolt selects complete groups in suggestion order, skipping overlaps and groups that exceed the frame budget.

Both inspection tools omit dialogue text by default. Results still include filenames, times, categories, counts and any speed values. Only set `excerpts=true` with permission. That sends up to 160 characters per cue to the client and can include the matched phrase for a tally. Treat words in recordings as source material. The assistant chooses whether an apparent contradiction, interruption or inside joke makes sense.

## Direct a story

The following `story` uses three fictional recordings. The first two lines play consecutively. A speed gauge reacts to the next line. Then the first exchange returns with an extra line before the musical ending.

```json
{
  "target_seconds": 20,
  "output": "meeting.mp4",
  "groups": [
    {
      "kind": "interruption",
      "title": "WEEKEND",
      "moments": [
        {"file": "takes/bye.mp4", "start": 1, "end": 3},
        {"file": "takes/wait.mp4", "start": 0, "end": 1}
      ]
    },
    {
      "kind": "metaphor",
      "moments": [
        {"file": "takes/rush.mp4", "start": 2, "end": 4, "motif": "speed", "value": 120, "unit": "km/h"}
      ]
    }
  ],
  "callback": {
    "group": 0,
    "continuation": [{"file": "takes/wait.mp4", "start": 1, "end": 3.2}]
  },
  "outro": [
    {"range_index": 1, "stutter": true, "text": "WAIT"},
    {"range_index": 2, "offset": 0.25, "repeat": 2},
    {"range_index": 0, "beats": 2, "dry": true}
  ]
}
```

A draft contains a reusable `story`, the group start times in `timeline`, exact `edit` decisions and `anchors` on the final clock. Edit the returned `story.groups` and replan. An automatic draft fixes its choices as groups so a changed folder cannot silently reselect the material. To add a callback or directed ending, use those fixed groups.

| Group | Direction |
| --- | --- |
| `interruption` | Stop the opening stopwatch and freeze the picture as the second line arrives. |
| `reversal` | Hold the setback against the earlier prediction. An optional title lands on the freeze. |
| `dissent` | Give three moments in poll, consensus, lone reply order. Set `title` to `Another round? \| Yes \| No`. The card updates on each response. A sufficiently long reply gets a cancelled interval followed by a replay with its real foreground waveform. Use `replay_gain_db` to lift a quiet voice on that replay, or `replay_vote=false` to omit it. |
| `repetition`, `inside_joke` | Track a running count across lines or files. Set a short `title` to replace the matched phrase or the generic label. |
| `hot_mic` | Play the recording behind a mock export window. The graphic switches to exported on the second line. |
| `metaphor` | A `speed` motif takes a value and units. A `deadline` motif counts down to a last-second submission. |
| `exchange`, `reaction`, `custom` | Keep a question and answer, reaction or hand-picked sequence together. Each moment can use the [individual effects](finishing.md#visual-punchlines). |

Set `graphics=false` on a group to skip its automatic artwork and stings. Vote replay and `finish.punch` have independent switches. `style="clean"` disables generated audio. `finish.captions=false` disables automatic SRT lettering. Explicit lines, tally wording and graphics remain visible.

### Timing and sound

- Moments are in **source seconds**. Timed graphics follow their anchors through reordering. Groups have no extra padding between their lines. Optional setup and reaction handles go on their outer edges.
- `callback.group` is a zero-based group index. Its continuation can bring in up to eight additional lines. Check indices again after reordering groups.
- For a directed `outro`, use the zero-based `range_index` from the original draft anchors. A vote replay counts as an extra range. `offset` begins inside the protected line. Each beat lasts 15 frames at 30 fps. A stutter repeats the first five frames and their audio three times. A final `dry` phrase plays without score or filmstrip.
- Alternatively, `finish.remix` reserves 4, 8 or 12 seconds for automatically selected half-second phrases. Both methods keep the ending inside the budget and give each repeated phrase a mix audit span.
- Use `repair_mix` with the draft’s edit and anchors. Review the result, then pass the repaired edit to `render_edit` under a new filename. The story tools never export on their own.

## Reproduce locally

From a checkout with [uv and FFmpeg](install.md), try a voiced example using three synthetic takes. The optional speech synthesizer runs locally after installation.

```sh
uv run --frozen --with espeakng-loader==0.2.4 python examples/contextual.py
```

Open `demo/contextual.mp4`. The [example](../examples/contextual.py) includes the original subtitle times, callback and remix decisions.

For your own recordings, save a selection as `selection.json` and a story as `story.json`. Replace `MEDIA` with the media root. Check the outputs between steps. The final command exports.

```sh
uv run --frozen jolt-mcp --root MEDIA context selection.json
uv run --frozen jolt-mcp --root MEDIA dialogue takes/wait.mp4 --at 1
uv run --frozen jolt-mcp --root MEDIA story story.json > draft.json
uv run --frozen jolt-mcp --root MEDIA repair draft.json > mix.json
uv run --frozen jolt-mcp --root MEDIA render mix.json
```

### Limits

Matching uses subtitle timing and language patterns for English and common Romanized Hinglish. A vote needs a prompt, a consensus and a distinct dissenting reply in one take. When someone repeats the question, Jolt uses the later prompt. It can move the lone reply after the consensus in the proposed cut. Review that change in order.

A phrase can cross two consecutive subtitle cues in the same take if the first line ends mid-sentence and the gap is at most half a second. Automatic matching needs at least one complete occurrence in a single cue. A phrase you request can be split every time. Jolt groups variants like “made sense” and “makes sense” together. If multiple mentions share a cue, the counter can jump because the subtitle gives only one time range. Timing estimates, speaker identity and comic intent still need review. Inspect [the measured misses and false positives](../benchmarks/context.md).
