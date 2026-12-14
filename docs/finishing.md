# From a folder to a finished reel

[Install Jolt](install.md) · [Watch the synthetic example](https://github.com/rizamohamedt/jolt-mcp/releases/download/v0.3.0/showcase.mp4) · [Example timeline](../examples/showcase.json)

## Export one now

Make a project folder and put the originals directly inside a subfolder named `takes`. Choose the project folder as your media root. Then ask Claude or Codex for this.

> Use Jolt’s render_comedy on takes. Make a square cut up to 30 seconds long with 6 picks and a four-second remix. Use “ONE MORE TAKE” as the title, burn in existing subtitles and save it now as first.mp4. Keep frames and transcript text local.

The same request runs from a terminal in the project folder with [uv, Git and FFmpeg](install.md#prepare-a-folder).

```sh
uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@v0.3.0 jolt-mcp --root . comedy takes --seconds 30 --shots 6 --remix 4 --title "ONE MORE TAKE" --output first.mp4
```

The tool scans audio and picture changes, ranks candidates across files, makes timed cuts, mixes the original audio with local music and effects, measures the mix, reduces competing effects and verifies the MP4. It returns the sources scanned, selected times, missing subtitle tracks and mix warnings. Every export needs a new name. The time limit is a ceiling.

Loud sounds and camera changes can be false leads. The automatic pass cannot tell whether a joke lands. Review the cut for context before sharing.

## Direct the jokes yourself

> Scout takes. Start with timings only. Look for a confident prediction followed by a reaction. Use build_reel in troll style with visual and rapid enabled. Set finish to include music and captions. Show me a shortlist with timestamps and wait.

> Keep the first line dry. Freeze on the reaction with the label “too soon”. Replay the prediction with a small zoom and finish with a four-second remix. Show me the new order and check the mix before exporting.

If you approve sharing frames or excerpts, your assistant can use `preview_frames` or a caption search to check the candidates. It can also use your chosen source times directly. The assistant supplies the creative wording. Jolt renders the directions.

1. Call `build_reel` with a `brief`, or skip the search and use `plan_punchlines` with a `request`. Set `finish` in either object.
2. Edit the returned `request.ranges` and pass the request back to `plan_punchlines`. Keep original timestamps for each line. Moving a range moves its graphics with it.
3. Send the resulting `edit` and `anchors` to `repair_mix`. Check `unresolved_indices` and `inactive_indices`, then send the revised `edit` to `render_edit` after approval.

### A ready-to-edit brief

```json
{
  "folder": "takes",
  "target_seconds": 45,
  "style": "troll",
  "visual": true,
  "rapid": true,
  "aspect": "1:1",
  "shots": 8,
  "finish": {
    "title": "ONE MORE TAKE",
    "watermark": "",
    "captions": true,
    "framing": "stage",
    "music": true,
    "punch": true,
    "remix": 4
  },
  "output": "take-two.mp4"
}
```

Save it as `brief.json` in the checkout to use the review workflow from the command line. Replace `MEDIA` with your project directory.

```sh
uv run --frozen jolt-mcp --root MEDIA reel brief.json > draft.json
uv run --frozen jolt-mcp --root MEDIA repair draft.json > mix.json
uv run --frozen jolt-mcp --root MEDIA render mix.json
```

### Controls

| Choice | How it affects the cut |
| --- | --- |
| Captions | Same-name UTF-8 SRT files burn into the picture with `finish.captions`. Times follow each source, including replays. Missing files leave those clips without automatic captions. Use [local transcription](transcription.md) first if needed. A range’s `line` overrides the SRT while active. |
| Framing | `fit` keeps the whole frame with padding at zoom 1. `fill` crops to cover. `stage` reserves a caption lane when a caption track or line is present and otherwise fits. A pixel crop such as `{"x":40,"y":20,"width":640,"height":360}` can isolate a camera inset. Put it in `finish.crop` or on an individual range. |
| Branding | Title appears at the opening. A watermark stays in the lower corner. Leave it empty to skip branding. For a one-time credit use a final range with a label instead. |
| Music | Adds a ducked 120 BPM bed with breaks. Set `music` to false to keep individual stings only. Choose `clean` to disable all generated sound. |
| Timing | Set `beat` to `setup`, `payoff`, `reaction`, `deadpan` or `callback`. A named `accent` asks for a specific effect when there is room. Set `replay` to true on an additional range to repeat a moment. |
| Ending | `remix` reserves 0, 4, 8 or 12 seconds before allocating clips. Each beat reuses half a second of selected picture and audio. Use multiple shots for variety. At least one must last half a second. |
| Scale | Scout up to 4,096 recordings by page. Scan up to 64 videos totalling 24 hours per brief, select up to 96 moments, and export up to 120 shots including remix cuts, 400 audio cues and 800 overlays within ten minutes. See [limits](tools.md#boundaries). |

The CLI also takes `--query`, `--aspect`, `--watermark`, `--framing`, `--no-captions` and `--no-music`. To keep the client from receiving words or pictures, leave previews and excerpts off. The client still sees filenames, timestamps and tool responses.

### Visual punchlines

Add `graphic` and an optional `label` to a range. A bare label becomes a stamp. For example, this cut shows a choice and reveals the second answer in the last third.

```json
{"file":"takes/alarm.mp4","start":0,"end":2.5,"graphic":"poll","label":"Who wakes up first? | Me | My neighbours"}
```

| Effect | What appears |
| --- | --- |
| `poll`, `card` | Two choices separated from the question with vertical bars, or a full-screen cinema title |
| `stamp`, `message`, `counter`, `caption` | A tilted label, message bubble, large count or subtitle |
| `timer`, `meter` | A running clock or a progress bar that stalls at 99% |
| `freeze`, `glitch`, `punch` | Held picture with continuing sound, displaced scan lines or an animated punch-in |
| `replay`, `remix` | Replay badge or a tinted filmstrip |

For direct timelines, `edit.look` takes the visual settings and `edit.overlays` takes entries such as `{"kind":"stamp","text":"AGAIN?","at":2.2,"duration":0.7,"color":"mint"}` in final seconds. Keep anchors in sync when changing clips. The included [Barlow Condensed](https://github.com/google/fonts/tree/main/ofl/barlowcondensed) font uses the [SIL Open Font License](../src/jolt/fonts/OFL.txt). Use Latin script for the built-in lettering.

## Reproduce the demo

From a fresh checkout, run one command. No recordings, model or API keys are needed.

```sh
uv run --frozen python examples/showcase.py
```

Open `demo/showcase.mp4` with sound. The [script](../examples/showcase.py) draws two animated shots, writes subtitles in a temporary folder and applies the [directed edit](../examples/showcase.json) with explicit cue times. To rerun, pass a new output filename.
