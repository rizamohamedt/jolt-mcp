# Connect Jolt to Claude

Choose [Claude Desktop](#claude-desktop) for a chat window or [Claude Code](#claude-code) for a terminal. Both start Jolt on your computer as a local MCP server. **Type your edit request directly in Claude.** Studio is optional for picking timestamps.

## Before you start

Open your home folder with **Shift + Command + H** in Finder or enter `%USERPROFILE%` in the Windows File Explorer address bar. Create a folder named `Jolt`. This is your **media root**, where Jolt saves exports. Inside it, make a `takes` folder and copy a few short videos there. Keep them directly inside `takes`. Jolt skips nested folders.

[uv](https://docs.astral.sh/uv/getting-started/installation/) includes [uvx](https://docs.astral.sh/uv/guides/tools/) and handles Python on first launch. [FFmpeg](https://ffmpeg.org/download.html) includes `ffprobe`. [Git](https://git-scm.com/install/windows) fetches Jolt for manual setup and Claude Code.

**Mac** · Open Terminal with [Homebrew](https://brew.sh/) installed.

```sh
brew install uv git ffmpeg
```

**Windows** · Open PowerShell and run each [WinGet](https://learn.microsoft.com/windows/package-manager/winget/) command. The [Windows FFmpeg build](https://www.gyan.dev/ffmpeg/builds/) comes from Gyan.

```powershell
winget install --id astral-sh.uv -e
winget install --id Git.Git -e
winget install --id Gyan.FFmpeg -e
```

Quit and reopen Claude and your terminal so they can find the new tools.

## Claude Desktop

### Extension

Use this **unsigned** build if your [Claude Desktop](https://claude.com/download) supports [MCPB v0.4 with uv](https://github.com/modelcontextprotocol/mcpb/blob/main/MANIFEST.md#uv-runtime-v04) and allows [custom extensions](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop).

1. Download [jolt.mcpb](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/jolt.mcpb).
2. Open **Settings → Desktop app → Extensions → Manage**. Older versions show **Settings → Extensions**.
3. Choose **Advanced settings → Install Extension…** and select the file. Review the prompts, choose your `Jolt` folder and enable it.
4. Open a new chat. Check **+ → Connectors** for Jolt, then [try your first edit](#your-first-edit).

### Manual setup

If your version lacks the uv runtime, use [local server settings](https://modelcontextprotocol.io/docs/develop/connect-local-servers) instead.

Open **Settings → Developer → Edit Config** in the desktop app. For an empty configuration, paste the JSON below. If you already have servers, add only the `"jolt"` entry inside `"mcpServers"`, separating entries with a comma.

```json
{
  "mcpServers": {
    "jolt": {
      "command": "uvx",
      "args": [
        "--from", "git+https://github.com/rizamohamedt/jolt-mcp.git@v0.1.0",
        "jolt-mcp", "--root", "/Users/alex/Jolt"
      ]
    }
  }
}
```

Replace the last path with your full folder path. Examples are `/Users/alex/Jolt` on Mac and `C:/Users/Alex/Jolt` on Windows. Use forward slashes in JSON. Save, fully quit Claude Desktop, reopen it and check **+ → Connectors**.

## Claude Code

[Install Claude Code](https://code.claude.com/docs/en/quickstart) if needed. In Terminal or PowerShell, run `cd "$HOME/Jolt"` and confirm you're in your media folder before continuing.

```sh
claude mcp add --transport stdio jolt -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@v0.1.0 jolt-mcp --root "$PWD"
claude
```

Sign in if prompted. Type `/mcp` in Claude Code to check that Jolt is connected. The [local connection](https://code.claude.com/docs/en/mcp) applies to this project. Start Claude Code here next time.

## Your first edit

Paste this into a new Claude conversation.

```text
Use Jolt’s build_reel to find three moments in the takes folder.
Plan a playful reel up to 18 seconds long. Show me the filenames,
source times and any skipped files. Wait for me to approve the edit.
```

Check the suggested moments against your recordings. Ask for changes in plain language, such as “Start the second clip a second earlier.” When you’re happy, say “Check the mix, then render the approved cut as highlights.mp4.” Open `Jolt/highlights.mp4` in your player.

**Already know what to keep?** Try “Use Jolt to keep 00:02–00:06 of takes/clip.mp4 and give me a clean cut under eight seconds.” Replace the filename and times with yours.

[More prompts](recipes.md) · [Offline marker and soundboard](tools.md#offline-tools) · [Terminal demo](tools.md#terminal-demo)

## If something goes wrong

- **Claude can't find uvx.** Run `which uvx` on Mac or `where.exe uvx` on Windows. Use its full path for `"command"` in the manual setup. Restart Claude.
- **No moments found.** Steady sound and still pictures can leave little to rank. Give Claude the filename and times to keep, or use the [offline marker](tools.md#offline-tools).
- **Rendering fails.** Check `ffmpeg -version` and `ffprobe -version`. Claude needs both on its PATH, with libx264 and AAC for video and libmp3lame for the optional soundboard.
- **File missing or output already exists.** Check the selected folder and exact filename. Ask for a fresh export name such as `highlight-2.mp4`.
