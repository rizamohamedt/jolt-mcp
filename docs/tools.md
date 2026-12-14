# Jolt tool reference

| MCP tool | CLI after `jolt-mcp --root MEDIA` | Result |
| --- | --- | --- |
| `inspect_media(file)` | `inspect FILE` | Duration, dimensions and audio presence |
| `find_moments(file, count=6)` | `moments FILE --count 6` | 200 ms RMS peaks spaced three seconds apart |
| `list_sounds(details=true)` | `sounds` | Names and lengths, with optional performance hints over MCP |
| `create_studio()` | `studio` | New offline marker page in the media folder |
| `create_soundboard()` | `soundboard` | New offline soundboard, requires FFmpeg with libmp3lame |
| `plan_punchlines(request)` | `plan SELECTS.json` | Editable cut, timing diagnostics and final dialogue ranges |
| `audit_mix(edit, anchors)` | `audit PLAN.json` | Relative effects levels per range |
| `repair_mix(edit, anchors)` | `repair PLAN.json` | Revised edit, removable dips, measurements before and after |
| `render_edit(edit)` | `render EDIT.json` | New H.264 MP4 with stereo AAC |
| `retime_captions(edit, tracks, output)` | MCP only | New SRT and counts of kept, split, dropped and written cues |

`cut_with_jolt` is also available as an MCP prompt. It takes `file`, `seconds` and `style`. Clients choose how to display prompts.

## Review a proposed cut

Start with the two synthetic shots in the [demo](../README.md#render-without-claude). The CLI reads request and timeline JSON paths relative to your working directory. Media filenames inside those files are relative to the media root.

```sh
uv run --frozen jolt-mcp --root demo plan examples/selects.json > plan.json
uv run --frozen jolt-mcp --root demo audit plan.json
uv run --frozen jolt-mcp --root demo repair plan.json > repaired.json
uv run --frozen jolt-mcp --root demo render repaired.json
```

Use a fresh output filename if `reactions.mp4` exists. The CLI accepts a bare edit, a plan envelope or a repair result. Over MCP pass the nested `edit` to `render_edit`. To make an immediate cut from a Studio export, use `make SELECTS.json`. This runs planning and rendering. Use the longer sequence above for measured repair after changing the mix.

### Source time and edit time

[Selects](../examples/selects.json) use source seconds. Mark each line with `file`, `start` and `end`. Set `target_seconds` as an upper bound, `setup` and `reaction` as optional desired handles in seconds (defaults 1.5 and 1). Use `style` to choose `clean`, `playful`, `troll` or `cinema`. Set `sounds` to false to silence automatic effects.

Jolt rounds protected spans outwards, merges touching or overlapping source ranges and keeps the earliest requested position for each merged shot. It can remove up to six frames of optional padding per edge to cut at a quieter point. A short source or a tight gap can leave unused time. It never stretches a clip to fill the budget.

The resulting `anchors` refer to the **finished timeline**. If you change clip order, duration or start time, regenerate the anchors before checking audio. Changing just the effects preserves anchor timing.

### Manual timelines

```json
{
  "output": "take2.mp4",
  "clips": [
    {"file": "shot1.mp4", "duration": 3},
    {"file": "shot2.mp4", "duration": 3, "zoom": 1.1}
  ],
  "cues": [
    {"sound": "rhythm", "at": 0, "duration": 4.32, "gain_db": -14},
    {"sound": "slam", "at": 4.33, "gain_db": -9}
  ],
  "dips": [
    {"start": 1.2, "end": 1.8, "depth_db": 8}
  ]
}
```

- Clips play in order. `start` is source time. Each `duration` rounds to a 30 fps frame. `zoom` ranges from 1 to 3 and crops around the center. Mismatched aspect ratios get black padding.
- Cue `at` is time in the final video. `offset` is time in the sound. `loop` and `rhythm` can repeat. Both run at 120 BPM and last 32 seconds. Use `duration` to trim an effect. Cues duck under foreground audio by default. `duck: false` switches that off for an individual cue.
- Clip `gain_db` or `mute` adjusts source audio. A top-level `soundtrack` WAV replaces clip audio. A short replacement leaves silence at the end. Cues are mixed over the foreground.
- Dips lower the generated effects bus only. A dip starts fading in 45 ms ahead of its range and releases over 180 ms by default. Overlapping dips use the deepest reduction. Remove an entry to undo it.

### Reading the mix report

Each marked region starts its own 20 ms grid. Jolt compares the summed cue RMS to the foreground RMS after ducking and before the master limiter or AAC encoding. The foreground gate is 0.008 RMS. Music and room noise can activate it. `fraction_above_threshold` counts the share of active windows above −12 dB, and `peak_time` is the start of the worst window. The display floor for silent cues is −120 dB.

`repair_mix` uses the peak plus a half-decibel margin to set a dip per affected range, with a 96 dB cap. Review `unresolved_indices` and `inactive_indices`. A silent region has no ratio. Effects already baked into the source or replacement WAV cannot be separated. Listen before publishing.

### Subtitle sidecars

Pass the same `edit` with `tracks` such as `{"shot1.mp4":"shot1.srt","shot2.mp4":"shot2.srt"}` and `output` such as `take2.srt`. Map just the clips that have captions. Supply indexed UTF-8 SubRip blocks with comma milliseconds. Jolt clips subtitle intervals at cut points and repeats captions with reused shots. It reports counts without returning transcript text. The output is a sidecar you can import into a player or editor.

## Boundaries

- MP4, MOV, M4V, WebM and MKV sources. WAV for audio analysis or a replacement track. Studio previews browser-playable MP4 files.
- Up to 120 clips, 400 cues, 800 dips and 600 seconds per render. Use even dimensions between 160 and 2160 with at most 2.1 megapixels. Default is 1280 × 720. Try `1080 × 1920` for portrait video.
- Input paths stay under the chosen root. Remote URLs and absolute media paths are rejected. New outputs go directly in that folder. Use simple filenames and a local filesystem with hard-link support.
- [Edit schema](../src/jolt/model.py) · [Planner](../src/jolt/planner.py) · [Meter](../src/jolt/audit.py) · [Subtitle rules](../src/jolt/captions.py)
