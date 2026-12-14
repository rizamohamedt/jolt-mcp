# Connect Jolt

Jolt is a local [MCP](https://modelcontextprotocol.io/) server. Your existing client starts it over standard input and output. There is no browser service to run or separate Jolt account.

[Codex](#codex) · [Claude Code](#claude-code) · [Claude Desktop](#claude-desktop) · [First run](#first-run)

## Prepare a folder

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (includes `uvx`), Git and [FFmpeg](https://ffmpeg.org/download.html) (includes `ffprobe`). On macOS with Homebrew, run:

```sh
brew install uv git ffmpeg
mkdir -p "$HOME/Jolt/takes"
cd "$HOME/Jolt"
```

On Windows, open PowerShell.

```powershell
winget install --id astral-sh.uv -e
winget install --id Git.Git -e
winget install --id Gyan.FFmpeg -e
New-Item -ItemType Directory -Force -Path "$HOME/Jolt/takes"
Set-Location "$HOME/Jolt"
```

Copy a few recordings directly into `takes`. Run the commands below from **Jolt**, the parent folder. If you open a new terminal, go back to that folder first. Jolt can read supported media under this root and saves new exports here. Use a dedicated directory you are comfortable sharing with your client.

## Codex

```sh
codex mcp add jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

Run `codex mcp list` and look for `jolt`. Reopen Codex to pick up the configuration. The CLI registers the server in your user configuration, so the chosen folder stays the same when you open another project. [Codex MCP settings](https://developers.openai.com/codex/mcp/)

## Claude Code

```sh
claude mcp add --transport stdio jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

Start `claude` from the same directory and check `/mcp`. The default scope is local to this project. [Claude Code MCP settings](https://code.claude.com/docs/en/mcp)

## Claude Desktop

Open **Settings → Developer → Edit Config**. Merge the `jolt` entry into any existing `mcpServers` object. Replace the example directory with an absolute path such as `C:/Users/alex/Jolt` on Windows.

```json
{
  "mcpServers": {
    "jolt": {
      "command": "uvx",
      "args": [
        "--from", "git+https://github.com/rizamohamedt/jolt-mcp.git@main",
        "jolt-mcp", "--root", "/Users/alex/Jolt"
      ]
    }
  }
}
```

Quit and reopen Claude. Look for Jolt in **Connectors** in a new chat.

The [unsigned desktop extension](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb) packages the last release. Features added on `main` may be missing. In hosts supporting [MCPB v0.4 with uv](https://github.com/modelcontextprotocol/mcpb/blob/main/MANIFEST.md#uv-runtime-v04), use **Settings → Extensions → Advanced settings → Install Extension** and select your media folder. Use only one installation method.

## First run

The first start may take a minute while uv downloads Python and dependencies. Run this once in your media folder to warm the cache and verify the media tools.

```sh
uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD" doctor
```

In a new chat, try:

> Use Jolt to build a 20-second troll reel from takes. Check sound and picture. Show me the picks with source times and wait before exporting.

Then ask for a specific change, such as “Keep the awkward pause on the last shot and drop the first effect.” [More prompts](recipes.md)

## Troubleshooting

- **Old tools or slow startup.** Run the doctor command with `uvx --refresh` in place of `uvx`, then restart the client. To pin a revision, replace `@main` with a commit SHA.
- **Command not found.** Restart your terminal and client after installing tools. Use `which uvx` or `where.exe uvx` and set the full executable path in your client's configuration. FFmpeg and ffprobe must also be on the client's PATH.
- **No files found.** Check the folder you registered. In chat, refer to files relative to that root, such as `takes/intro.mov`.
- **Export failed.** Choose a fresh output name such as `trip-2.mp4`. FFmpeg needs libx264 and AAC. The separate offline soundboard requires libmp3lame.
- **Disconnect.** Use `codex mcp remove jolt`, `claude mcp remove jolt` in the matching project, or remove the Jolt entry in Claude Desktop.
