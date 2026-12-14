# Jolt tool reference

[Install Jolt](install.md) · [Prompts for Claude](recipes.md) · [Folder scans](#draft-a-reel) · [Offline tools](#offline-tools) · [Terminal demo](#terminal-demo)

## Choose your starting point

Ask Claude for `build_reel` to explore a folder, `suggest_cut` for a quick pass over one recording’s loudest moments or `plan_punchlines` to preserve specific lines. All three return editable plans. Clients that support MCP Apps can display Jolt’s review panel in chat. In other clients, ask for the source filenames, timestamps, cut order and sound cues in text.

| MCP tool | CLI after `jolt-mcp --root MEDIA` | Result |
| --- | --- | --- |
| `build_reel(brief)` | `reel BRIEF.json` | Draft, candidate moments, alternatives and source coverage |
| `suggest_cut(file, target_seconds=30, style="playful", output="highlights.mp4")` | MCP only | Single-video draft from audio peaks |
| `inspect_media(file)` | `inspect FILE` | Duration, dimensions and audio presence |
| `find_moments(file, count=6)` | `moments FILE --count 6` | 200 ms RMS peaks spaced three seconds apart |
| `list_sounds(details=false)` | `sounds` | Names and lengths. Set `details` to true for hints over MCP. |
| `audition_cue(sound)` | Review app only | Up to three seconds of the built-in sound |
| `create_studio()` | `studio` | New offline marker page in the media folder |
| `create_soundboard()` | `soundboard` | New offline soundboard, requires FFmpeg with libmp3lame |
| `plan_punchlines(request)` | `plan SELECTS.json` | Editable cut, timing diagnostics and final dialogue ranges |
| `audit_mix(edit, anchors)` | `audit PLAN.json` | Relative effects levels per range |
| `repair_mix(edit, anchors)` | `repair PLAN.json` | Revised edit, removable dips, measurements before and after |
| `render_edit(edit)` | `render EDIT.json` | New H.264 MP4 with stereo AAC |
| `retime_captions(edit, tracks, output)` | MCP only | New SRT and counts of kept, split, dropped and written cues |

`cut_with_jolt` is also available as an MCP prompt. It takes `file`, `seconds` and `style`. Clients choose how to display prompts.

## Draft a reel

Save this as `brief.json` and put the recordings in `MEDIA/takes`. In the [terminal commands](#terminal-demo), work from a checkout and replace `MEDIA` with your media folder. In Claude, pass the same object as the `brief` argument to `build_reel`.

```json
{
  "folder": "takes",
  "target_seconds": 30,
  "shots": 5,
  "style": "playful",
  "visual": true,
  "query": "match point",
  "excerpts": false,
  "output": "highlights.mp4"
}
```

```sh
uv run --frozen jolt-mcp --root MEDIA reel brief.json > draft.json
```

- **Choose one input.** Set `folder` to a relative directory or `.` for the media root. Jolt scans direct files only, skipping hidden files and symlinks. For handpicked sources, replace the folder field with `"files": ["takes/a.mp4", "takes/b.mov"]`.
- **Set a ceiling.** A brief allows 1–600 seconds and up to 32 shots. Defaults are 30 seconds and roughly one shot per six seconds. Available footage, spacing and complete caption matches can result in a shorter cut.
- **Choose a style.** `clean` preserves the original audio without adding cues. `playful` adds light accents, `troll` uses comic effects and `cinema` adds dramatic cues.
- **Check coverage.** Look at `sources.scanned`, `sources.seconds`, `sources.with_subtitles`, `sources.skipped` and `notes`. A file can be scanned without appearing in the final picks. The planner favours different recordings and spaces picks from the same source. It can return up to six alternatives.

### How to read a pick

Each candidate identifies the file, source time, signal, score and reason. Scores help rank suggestions within a batch. A loud noise, a camera pan or a passing mention can rank highly. Check the footage before you export.

| Signal | What Jolt looks for |
| --- | --- |
| Audio | Changes relative to nearby sound, including changes in frequency balance and clusters of bursts. This differs from the simple loudness peaks returned by `find_moments`. |
| Picture | Changes between frames sampled twice per second. Set `visual` to true to include these for every source. Jolt also tries this when the audio scan returns no picks. |
| Captions | Add a `query` of up to 256 characters to search matching files such as `takes/a.srt` for `takes/a.mp4`. Jolt weighs word frequency, exact phrases across up to four adjacent cues and a small English vocabulary for introductions, laughter and reactions. |

Caption matches get priority. Other picks can still appear. The reel scanner reads subtitle text only for a nonempty query and has no built-in transcription. Set `excerpts` to true only if you want to share up to 160 characters per caption hit with the client. Otherwise Jolt returns timing and reasons without subtitle text.

### Review in Claude

When the host supports interactive MCP Apps, the panel shows the proposed timeline and the source times. Use **Swap** to choose an available alternative, remove a pick with **×**, or switch styles. The sound buttons preview built-in effects. Check the original recording for context and listen to the finished mix after rendering.

Use **Repair mix** to reduce effects around the marked lines. When you are ready, choose **Export MP4** and **Confirm export**. In a text-only client, ask Claude to show the plan and request your approval before `render_edit`.

For a revision, edit `request.ranges` in the draft, then pass the revised `request` to `plan_punchlines`. To keep the original plan, review `draft.json` and run the following commands from the checkout. Replace `MEDIA` with the same folder you used for the scan.

```sh
uv run --frozen jolt-mcp --root MEDIA repair draft.json > mix.json
uv run --frozen jolt-mcp --root MEDIA render mix.json
```

## Offline tools

- [Download Studio](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-studio.html). Open it in a browser and choose one MP4. Press `I` and `O` to mark each range. Preview and reorder the selections. Set your budget and style, then choose **Copy prompt for Claude** or **Save selects.json**. Put the original video directly in the media root so its filename matches the request.
- [Download the soundboard](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-sounds.html). Open it in a browser, listen to an effect and copy its name into your request. Jolt synthesizes these sounds locally.

[![Jolt Studio with three selections](studio.png)](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-studio.html)

[![Audition a cue in the offline soundboard](soundboard.png)](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-sounds.html)

## Terminal demo

With [uv, Git and FFmpeg installed](install.md#before-you-start), create and edit two silent animated shots.

```sh
git clone --branch v0.1.0 https://github.com/rizamohamedt/jolt-mcp.git
cd jolt-mcp
uv run --frozen python examples/demo.py demo
uv run --frozen jolt-mcp --root demo doctor
uv run --frozen jolt-mcp --root demo render examples/edit.json
```

Open `demo/snooze.mp4` with sound or [download the finished demo](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/snooze.mp4).

[![Animated alarm clock demonstration](preview.gif)](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/snooze.mp4)

## Review a proposed cut

Start with the two shots in the [terminal demo](#terminal-demo). The CLI reads request and timeline JSON paths relative to your working directory. Media filenames inside those files are relative to the media root.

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

[Hear the same line before and after repair](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/compare.mp4) or [recreate the listening demo](../examples/compare.py).

Each marked region starts its own 20 ms grid. Jolt compares the summed cue RMS to the foreground RMS after ducking and before the master limiter or AAC encoding. The foreground gate is 0.008 RMS. Music and room noise can activate it. `fraction_above_threshold` counts the share of active windows above −12 dB, and `peak_time` is the start of the worst window. The display floor for silent cues is −120 dB.

`repair_mix` uses the peak plus a half-decibel margin to set a dip per affected range, with a 96 dB cap. Review `unresolved_indices` and `inactive_indices`. A silent region has no ratio. Effects already baked into the source or replacement WAV cannot be separated. Listen before publishing.

### Subtitle sidecars

Pass the same `edit` with `tracks` such as `{"shot1.mp4":"shot1.srt","shot2.mp4":"shot2.srt"}` and `output` such as `take2.srt`. Map just the clips that have captions. Supply indexed UTF-8 SubRip blocks with comma milliseconds. Jolt clips subtitle intervals at cut points and repeats captions with reused shots. It reports counts without returning transcript text. The output is a separate SRT you can import into a player or editor.

`kept` counts original cues with at least one surviving occurrence. `split` counts the subset that appeared more than once. `dropped` counts cues outside the retained material. `written` counts all output blocks, including repeats.

## Boundaries

- MP4, MOV, M4V, WebM and MKV sources. WAV for audio analysis or a replacement track. Studio previews browser-playable MP4 files.
- A reel can scan up to 64 videos, from 0.1 seconds to 12 hours each and at most 24 hours total. Use separate batches for larger projects. Jolt skips additional paths to the same underlying file. Separate copies can both appear.
- Subtitle inputs allow up to 16 MiB combined. Search accepts up to 200,000 cues and 65,536 characters per cue. Retimed SRT output can be up to 64 MiB.
- Up to 120 clips, 400 cues, 800 dips and 600 seconds per render. Use even dimensions between 160 and 2160 with at most 2.1 megapixels. Default is 1280 × 720. Try `1080 × 1920` for portrait video.
- Input paths stay under the chosen root. Remote URLs and absolute media paths are rejected. New outputs go directly in that folder. Use simple filenames and a local filesystem with hard-link support.
- [Edit schema](../src/jolt/model.py) · [Planner](../src/jolt/planner.py) · [Meter](../src/jolt/audit.py) · [Subtitle rules](../src/jolt/captions.py)
