![Jolt MCP. Edit around the punchline.](docs/hero.svg)

**Cut a long recording into a short video with Claude.** Mark the lines you want to keep, set a time limit and pick a style. Jolt cuts around those lines, leaves space for reactions and checks whether its sound effects cover the words.

[**Try the soundboard**](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-sounds.html) · [**Download Studio**](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-studio.html) · [**Hear the before and after**](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/compare.mp4) · [**Connect Claude**](#connect-claude)

![Tests](https://github.com/rizamohamedt/jolt-mcp/actions/workflows/test.yml/badge.svg)
[![MIT](https://img.shields.io/badge/license-MIT-1c1c22)](LICENSE)
![Python 3.11 and later](https://img.shields.io/badge/python-3.11+-1c1c22)

## Try it with your own clip

The two HTML downloads work offline. Open them in a browser. You can audition every sound and mark up an MP4 before installing anything.

1. **Open Studio** and drop in an MP4. Press `I` where the words you want to keep start. Press `O` where they end. Repeat and click any selection to preview it.
2. **Pick a length and a style.** Choose **Troll** for a record scratch into a bass hit, **Cinema** for a dramatic reveal, **Playful** for light accents or **Clean** for the original audio only.
3. **Click Copy prompt for Claude.** Paste it into a conversation with [Jolt connected](#connect-claude). Review the proposed timing and ask Claude to render. You can also [render from the terminal](#render-without-claude).

![The Jolt marker page with three selections, a five-second budget and the Troll preset](docs/studio.png)

> Try this in Claude
> “Use Jolt to inspect `podcast.mp4`. Keep 01:12.4–01:16.2 and 03:04–03:06.6 in full. Make a 12-second cut in troll style. Let the second answer hang for half a second before the wrong-answer buzzer. Check the mix. Show me the timeline before exporting `outtakes.mp4`.”

## Connect Claude

Use a dedicated folder for the videos you want to edit. Jolt runs locally over stdio. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), [Git](https://git-scm.com/downloads) and [FFmpeg](https://ffmpeg.org/download.html) with `ffprobe`, `libx264` and AAC. On macOS with Homebrew, run `brew install uv git ffmpeg`. The first launch downloads the Python dependencies.

### Claude Code

From your media folder, run this in a macOS or Linux shell.

```sh
claude mcp add --transport stdio jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@v0.1.0 jolt-mcp --root "$PWD"
```

Start Claude Code in that folder, check `/mcp` and ask it to “list Jolt’s sounds and make me an offline soundboard.” [Claude Code MCP guide](https://code.claude.com/docs/en/mcp)

### Claude Desktop

If your client supports local [MCPB v0.4 extensions with the uv runtime](https://github.com/modelcontextprotocol/mcpb/blob/main/MANIFEST.md#uv-runtime-v04), [download the Jolt extension](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb). Review the local extension, choose the folder containing your clips and enable it. This build is unsigned. Use the manual setup below if your client does not support that runtime.

**Manual setup**

Open **Settings → Developer → Edit Config**. Merge the `jolt` entry into `mcpServers` and replace the media folder with an absolute path. Restart the app. For Windows paths in JSON use doubled backslashes or forward slashes. [Local server setup](https://modelcontextprotocol.io/docs/develop/connect-local-servers)

```json
{
  "mcpServers": {
    "jolt": {
      "command": "uvx",
      "args": [
        "--from", "git+https://github.com/rizamohamedt/jolt-mcp.git@v0.1.0",
        "jolt-mcp", "--root", "/absolute/path/to/media"
      ]
    }
  }
}
```

If a desktop client cannot find `uvx`, use the full path from `which uvx` or `where.exe uvx`. Make sure FFmpeg and ffprobe are also on that client’s `PATH`. The same server works with other clients that launch local MCP tools over stdio.

## What happens to the edit?

**Timing.** Give Jolt three lines lasting 1, 4 and 1 seconds and a nine-second limit. Cutting three equal windows would chop a second off the middle line. Jolt reserves the lines first and shares the remaining three seconds between setups and reactions. It checks nearby audio for quieter cut points. If the lines alone exceed the budget it reports the minimum length.

**Sound.** Pick from 44 locally synthesized sounds. Use the offline board to hear a cue and copy its name. Layer a `drumroll` before the reveal, leave the line clear, then land a `bonk` or a `rimshot`. The mix checker compares the combined effects against the foreground every 20 ms. The repair tool adds reversible volume dips around loud spots, then measures again.

**Captions.** Bring existing UTF-8 SRT files. Jolt trims and reorders their cues to follow the cut and writes a separate subtitle file. You keep the originals.

[![Jolt soundboard with a waveform for each cue](docs/soundboard.png)](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt-sounds.html)

### Listen to the same line twice

[Play the 12-second A/B demo with audio](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/compare.mp4). Try to catch the secret code on the first pass. The second pass uses the same synthesized voice, music and effects with Jolt’s repair applied.

| What we tested | Baseline | Jolt |
| --- | ---: | ---: |
| Complete marked lines in six synthetic edits | 15 / 18 with equal-length cuts | **18 / 18** |
| Repeated footage across those edits | 2.33 s | **0 s** |
| Active windows with effects above the reference level in the listening demo | 162 / 163 before repair | **0 / 163** after repair |

Both cutting methods used 38 seconds of screen time. The mix reference is −12 dB relative to the active foreground. These are controlled examples. A level meter cannot judge intelligibility or comic timing. [Reproduce the timing test](benchmarks/README.md) · [Recreate the listening demo](examples/compare.py)

## Render without Claude

From a checkout with the prerequisites installed, run the built-in demo.

```sh
git clone https://github.com/rizamohamedt/jolt-mcp.git
cd jolt-mcp
uv run --frozen python examples/demo.py demo
uv run --frozen jolt-mcp --root demo doctor
uv run --frozen jolt-mcp --root demo render examples/edit.json
```

[![Six-second animated alarm clock demonstration](docs/preview.gif)](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/snooze.mp4)

Play `demo/snooze.mp4` with audio. To try automatic cuts on the same material, run `uv run --frozen jolt-mcp --root demo make examples/selects.json`.

For your own video, save `selects.json` from Studio. Point `--root` at the folder containing the original MP4.

```sh
uv run --frozen jolt-mcp --root "/path/to/media" make "/path/to/selects.json"
```

The output lands in the media folder. Jolt refuses to overwrite an existing file. If you want another take, change `output` in your request.

## Tools and limits

[All ten tools, timing rules and editable JSON](docs/tools.md) · [Development and testing](CONTRIBUTING.md) · [MIT license](LICENSE)

Jolt needs timestamps from you or your assistant. It can suggest loud moments, which can also be noise or music. It has no built-in speech recognition, joke detector or remote video downloader. Keep edits under ten minutes and use trusted local media you have permission to edit.

Jolt processes the media on your machine. Studio’s copied prompt includes the filename and timings. Your MCP client can send prompts, tool arguments and results to its model provider. Choose a dedicated folder and check what you share.
