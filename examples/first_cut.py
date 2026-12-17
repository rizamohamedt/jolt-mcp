"""Run a local MCP client on two generated shots and replay the saved five-second edit."""

import argparse
import asyncio
import base64
import json
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

from demo import first_shot, render, second_shot


async def call(session, tool, **arguments):
    result = await session.call_tool(tool, arguments)
    if result.isError:
        raise RuntimeError(f"{tool}: {result.content[0].text}")
    return result


async def first_cut(root: Path):
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "jolt.cli", "--root", str(root), "serve"]
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        # The scout returns source ranges. The preview returns a JPEG content block.
        scout = await call(session, "scout_clips", folder="takes")
        ranges = scout.structuredContent["ranges"]
        preview = await call(session, "preview_frames", ranges=ranges)
        sheet = root / "frames.jpg"
        sheet.write_bytes(base64.b64decode(preview.content[0].data))
        print(f"{sheet} ({len(ranges)} shots, 3 frames each)")

        # Reuse a known timeline so this client needs no model or API key.
        edit = json.loads(Path(__file__).with_name("codex.json").read_text(encoding="utf-8"))
        video = await call(session, "render_edit", edit=edit)
        name = video.structuredContent["output"]
        probe = await call(session, "inspect_media", file=name)
        info = probe.structuredContent
        print(f"{root / name} ({info['duration']:.1f}s, {info['width']}x{info['height']})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new directory for the source shots and cut")
    root = parser.parse_args().folder.expanduser()
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        parser.error("Install FFmpeg and ffprobe and add both to PATH.")
    try:
        root.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{root} already exists. Choose a new folder.")

    root = root.resolve()
    takes = root / "takes"
    takes.mkdir()
    print(f"Generating two silent shots in {takes}...", flush=True)
    render(first_shot, takes / "shot1.mp4")
    render(second_shot, takes / "shot2.mp4")
    asyncio.run(first_cut(root))


if __name__ == "__main__":
    main()
