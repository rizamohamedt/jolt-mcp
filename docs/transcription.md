# Search speech in local videos

Use `transcribe_clips` when you want to search for a spoken phrase and have no subtitles yet. Jolt writes a new UTF-8 SubRip file beside each video. For example, `takes/finals.mp4` gets `takes/finals.srt`. If you already have subtitles, you can go straight to [building a reel](tools.md#draft-a-reel).

## Set up speech recognition

1. Follow the [Jolt setup](install.md) for FFmpeg and your MCP client.
2. Install [whisper.cpp](https://github.com/ggml-org/whisper.cpp) and make sure the server can find `whisper-cli` on its PATH. On a Mac with [Homebrew](https://formulae.brew.sh/formula/whisper.cpp), run `brew install whisper.cpp`.
3. Download a GGML model from the [whisper.cpp model repository](https://huggingface.co/ggerganov/whisper.cpp/tree/main). Try `ggml-base.bin` for multilingual speech or `ggml-base.en.bin` for English. Save the model locally.
4. Set `JOLT_WHISPER_MODEL` to the model's full path in the environment of the **Jolt server**. Restart the client after changing its configuration.

For [manual Claude Desktop setup](install.md#claude-desktop), add an `env` field beside `command` and `args` inside the `jolt` entry. Replace the example path with your own.

```json
"env": {
  "JOLT_WHISPER_MODEL": "/Users/alex/Models/ggml-base.bin"
}
```

On Windows, use a path such as `C:/Users/Alex/Models/ggml-base.bin`. For Codex or Claude Code, pass the model path when registering Jolt. From the media root, choose one command.

```sh
codex mcp add jolt --env "JOLT_WHISPER_MODEL=$HOME/Models/ggml-base.bin" -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
claude mcp add --transport stdio jolt -e "JOLT_WHISPER_MODEL=$HOME/Models/ggml-base.bin" -- uvx --from git+https://github.com/rizamohamedt/jolt-mcp.git@main jolt-mcp --root "$PWD"
```

## Try it in chat

```text
Use Jolt's transcribe_clips on the file takes/finals.mp4 in English (en).
Then use build_reel on that file with the query "match point".
Show the source times and flag picks that came from sound or picture alone.
Keep excerpts off and wait for approval before exporting.
```

For several recordings, ask for `transcribe_clips` with `folder="takes"` instead of `file`. Supply exactly one of the two. The default language is `auto`. For known languages, use a lowercase Whisper language code such as `en`, `hi` or `ml` with a compatible model.

Jolt runs FFmpeg and whisper.cpp locally. The tool downloads nothing and returns filenames, durations, counts and any skip reasons. The transcript stays in the SRT. A later `build_reel` call can share short matching passages if you request `excerpts=true`. Check the words and timestamps against the recording before publishing.

## Limits and retries

- Choose videos with an audio track, each between 0.1 seconds and two hours. Folder selection follows the [reel scan limits](tools.md#boundaries), including up to 64 videos directly in the folder. Each call processes up to four hours of new material in filename order.
- Folder mode skips existing subtitle paths, duplicate files, unreadable clips and videos with conflicting subtitle names. Use distinct filenames for takes like `part1.mov` and `part1.mp4` before searching both. Choose the original media folder directly, without symbolic links.
- In a folder report, `written` counts new tracks and `seconds` totals their video durations. Each entry in `results` gives the source, subtitle path, duration and number of cues written. Check `skipped` for anything left to do. You can rerun the same folder safely after an interruption.
- Long recordings can take time. Jolt groups short takes together and uses up to about 220 MiB of temporary audio per group. If your client times out, try one short file first. Jolt only publishes a new SRT after checking its format.
