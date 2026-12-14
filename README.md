![Jolt MCP. Edit around the punchline.](docs/hero.svg)

**Turn a folder of footage into a highlight reel in Claude.** Jolt scans up to 64 local videos, suggests moments with source timestamps and renders your chosen cut as an MP4.

[**Connect Claude**](docs/install.md) · [**Hear the before and after**](https://github.com/rizamohamedt/jolt-mcp/releases/latest/download/compare.mp4) · [**Copy a prompt**](docs/recipes.md)

## Try this in Claude

Put your recordings in a `takes` folder inside Jolt’s media folder. Paste this into Claude.

```text
Use Jolt’s build_reel on the takes folder. Make a playful 30-second
draft with up to five moments. Show me the source times, why each
moment made the cut and two alternatives if available. Check the
mix and wait for my approval before exporting highlights.mp4.
```

![Jolt’s review panel showing selected shots and sound effects](docs/review.png)

**Review the picks in chat.** In clients supporting MCP Apps, swap a pick, preview an effect or repair the mix from the timeline. You can also ask Claude for changes in plain language.

Jolt looks for changes in sound and picture. To search spoken words, put `take1.srt` beside `take1.mp4` and give Claude a phrase to find.

## Direct the next cut

- **Keep the delivery.** “Keep 01:12–01:16 of takes/take1.mp4 intact. Leave a beat before the rimshot.”
- **Change the mix.** “Lower the effects under the answer, then show me what changed.”
- **Reuse captions.** “Retime the original subtitles to the approved cut and save highlights.srt.”

Jolt processes video locally. Claude can receive filenames, timings and tool results. Caption excerpts are opt-in.

[Tools and limits](docs/tools.md) · [Terminal demo](docs/tools.md#terminal-demo) · [Benchmarks](benchmarks/README.md) · [Contributing](CONTRIBUTING.md) · [MIT](LICENSE)
