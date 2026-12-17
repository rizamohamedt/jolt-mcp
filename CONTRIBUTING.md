# Working on Jolt

Install uv and FFmpeg with ffprobe, libx264 and AAC. The soundboard builder also uses libmp3lame.

```sh
uv sync --frozen
uv run --frozen jolt-mcp --root . doctor
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv run --frozen pytest -q
uv run --offline --no-sync python benchmarks/timing.py
```

Tests exercise real stdio requests, synthetic video renders, sample-level mixing, safe output paths, timing and captions. FFmpeg-dependent tests may skip when its executables are missing.

## Demos

Create synthetic clips with `uv run --frozen python examples/demo.py demo`. Render `examples/edit.json` and experiment with `examples/selects.json`. The optional A/B demo uses an offline synthesized voice. Give it an empty output directory.

```sh
uv run --frozen --with espeakng-loader==0.2.4 python examples/compare.py demo-ab
```

To reproduce the [Codex session](docs/session.md), generate the two clips under `demo-session/takes` and render `examples/codex.json`. Build a new soundboard with `uv run --frozen jolt-mcp --root demo soundboard`.

For a new cue, include its duration, timing hint and a test for stereo output, deterministic synthesis and peak level. For planner changes, include an example showing which source frames should survive. Use synthetic or explicitly shareable media for tests, issues and examples.

## Inline review

Install Chrome and Node.js 20 or newer, then run `npm ci` and `npm run test:review` from the checkout. Only the browser tests need Node. The test runs the MCP Apps page inside a sandboxed iframe with a simulated host. Add `--snapshot` to write an ignored `review.png` in the repository root. The [README transcript](docs/session.md) is a separate Codex CLI example.

## Desktop bundle

Run `uv run --frozen python extension/build.py` to create `dist/jolt.mcpb`. The build uses an explicit file list and fixed timestamps. The media folder comes from the desktop host’s folder picker. The bundle does not include Python or FFmpeg.

## Verify both packages

Run these commands from a checkout. The check starts each packaged server over stdio in a temporary project and renders a synthetic interruption with a three-part stutter. It uses the same FFmpeg installation as the test suite. The isolated environments may download dependencies on first use.

```sh
uv build --wheel
uv run --frozen python extension/build.py
uv run --frozen python extension/verify.py
```

## Documentation site

The site builds the [guide](README.md) and [tool explorer](website/calls.json) from Markdown, the live FastMCP tool definitions and checked example arguments. When adding a tool, add an example keyed by its name. Use files from the [five-second example](examples/first_cut.py) where possible.

```sh
uv run --locked --with markdown-it-py==4.0.0 --with latex2mathml==3.78.1 python website/build.py
python3 website/check.py
```

The build reads the audio in `docs/codex.mp4` to draw the timeline. Serve `build/site` at `/jolt-mcp/` to preview it. The [Pages workflow](.github/workflows/pages.yml) validates links, the sitemap and input schemas before publishing from `main`.
