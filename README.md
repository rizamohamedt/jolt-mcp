# Jolt MCP

A local MCP server that lets **Codex** and **Claude** turn a folder of recordings into a short comedy reel.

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

Put your clips in a `takes` subfolder, reopen your client, then ask:

> Use Jolt on the takes folder. Make a 30-second troll edit. Look for a confident prediction and the moment it goes wrong. You can preview frames and read short subtitle excerpts. Show me the cut before exporting.

> Lose the drumroll. Let the reaction hang for a second, then replay the prediction with a slow beat before the punchline.

[More prompts](docs/recipes.md)

## What leaves your computer?

Jolt processes recordings on your machine. Your MCP client receives filenames, timing and tool results. Frame previews send a sampled JPEG to your client. Caption excerpts are optional. You can ask for a timing-only draft and keep both off.

[Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
