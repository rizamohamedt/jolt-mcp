# One prompt, four MCP calls

The [terminal summary](session.svg) condenses a Codex CLI 0.164.0 run on the two silent clips in [examples/demo.py](../examples/demo.py). The prompt was:

> Use Jolt to cut the takes folder into a five-second troll edit. Preview the frames, replay the funniest bit with a zoom and save it as snooze.mp4.

1. `scout_clips` returned two three-second files.
2. `preview_frames` sent a JPEG with three samples from each file to Codex.
3. `audit_mix` checked the planned clock, boing and rewind effects. These inputs are silent, so no foreground windows passed the activity gate.
4. `render_edit` wrote [snooze.mp4](codex.mp4) with 150 frames at 30 fps and a stereo AAC track. The last 1.2 seconds replay the second shot at 1.35× zoom.

![The six frames returned by preview_frames](frames.jpg)

## Replay the same decisions

Run these commands from a checkout with uv and FFmpeg installed. Use a new demo folder. The [saved edit](../examples/codex.json) contains the arguments that Codex passed to the renderer.

```sh
uv run --frozen python examples/demo.py demo-session/takes
uv run --frozen jolt-mcp --root demo-session render examples/codex.json
```

Open `demo-session/snooze.mp4`. To try the prompt with your own assistant, connect it to `demo-session` and choose a new filename. Your assistant may make different choices.
