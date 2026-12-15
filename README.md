# Jolt MCP

Turn a folder of recordings into a comedy reel in **Claude** or **Codex**. Jolt pairs setups with reactions across local subtitles, times visual jokes to dialogue and mixes 44 built-in sounds. Export in one request or direct the jokes one beat at a time.

[Download for Claude Desktop](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb) · [Watch the 15-second demo](https://github.com/rizamohamedt/jolt-mcp/releases/download/v0.3.0/showcase.mp4) · [Recreate the demo](docs/finishing.md#reproduce-the-demo)

The unsigned desktop download requires uv and FFmpeg. For [dialogue tools](docs/context.md), use the source setup below. [Setup instructions](docs/install.md#claude-desktop)

[![A condensed Codex session with Jolt. Two clips become a five-second MP4 with a zoomed replay.](docs/session.svg)](docs/session.md)

[Watch the result](https://github.com/rizamohamedt/jolt-mcp/raw/refs/heads/main/docs/codex.mp4) · [Replay this session](docs/session.md) · [Benchmarks](benchmarks/README.md) · [Tool reference](docs/tools.md)

## Connect

Install [uv](https://docs.astral.sh/uv/), Git and [FFmpeg](https://ffmpeg.org/). From your media folder, run the command for your client.

**Codex**

```sh
codex mcp add jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

**Claude Code**

```sh
claude mcp add --transport stdio jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

[Claude Desktop and troubleshooting](docs/install.md) · [Local transcription](docs/transcription.md)

## Try it on your recordings

Put your recordings in a `takes` subfolder and reopen your client. Choose how much control you want.

**Export straight away**

> Use Jolt’s render_comedy on takes. Export a 30-second square reel called first.mp4 with six picks, existing subtitles and a four-second remix. Keep the watermark off.

**[Review the story first](docs/context.md)**

> Use Jolt on the takes folder. Make a 30-second troll edit. Use find_context on the subtitles to pair a confident prediction with the moment it goes wrong. Bring the prediction back in a musical outro with plan_story. You can preview frames and read short subtitle excerpts. Show me the cut before exporting.

> Lose the drumroll. Let the reaction hang for a second, then replay the prediction at 1.3× zoom.

For back-to-back reactions, ask for `rapid=true`. For a phone screen, add `aspect="9:16"`. [Captions, music, polls and freeze frames](docs/finishing.md) · [More prompts](docs/recipes.md)

## Benchmarks

| Test | Result | Comparison |
| --- | ---: | ---: |
| [Dialogue groups found](benchmarks/context.md) | 17 / 19 | 4 extra suggestions |
| [Events found within 0.5 s](benchmarks/retrieval.md) | 82.5% | 67.5% by loudness |
| [Marked ranges kept intact](benchmarks/budgets.md) | 53,384 / 53,384 | 38,114 with fixed windows |
| [64 clips to a draft](benchmarks/throughput.md) | 4.60 s | 10.13 s with one worker |
| [Mix windows over −12 dB](benchmarks/mix.md) | 0 / 11,330 | 5,905 before repair |

[Reproduce the tests](benchmarks/README.md). These use synthetic media. Draft time is a local median on 18-second clips and excludes model calls and export. The tests don’t score humor.

## What leaves your computer?

Jolt processes recordings on your machine. Automatic export uses any matching local SRT files for burned-in captions unless you turn captions off. Your MCP client receives filenames, timing and tool results. Frame previews send a sampled JPEG to your client. Caption excerpts are optional. You can ask for a timing-only draft and keep both off.

[Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
