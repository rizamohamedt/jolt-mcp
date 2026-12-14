# Jolt MCP

**Turn a folder of random recordings into a short comedy reel with Codex or Claude.** Jolt is a local MCP server. Your assistant picks the story, Jolt handles the cuts, sound effects and MP4 export.

[Connect your client](docs/install.md) · [Try a prompt](docs/recipes.md) · [Tools](docs/tools.md) · [Benchmarks](benchmarks/README.md)

## Try it

Put your videos in `takes` inside your media folder. Ask in your usual chat.

> Make a 30-second troll edit from the takes folder. Look for a confident prediction and the moment it goes wrong. Hold on the reaction. You can sample frames and read short subtitle excerpts. Show me the cut before exporting.

If the shot needs work, tell your assistant what to change.

> Drop the drumroll. Give the reaction half a second of silence, punch in 1.3× and check the mix.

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

## What leaves your computer?

Jolt processes recordings on your machine. Your MCP client receives filenames, timing and tool results. Frame previews send a sampled JPEG to your client. Caption excerpts are optional. You can ask for a timing-only draft and keep both off.

[Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
