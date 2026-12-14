"""Exercise the real server as an MCP client over stdin and stdout."""

import asyncio
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client


async def call(session, tool, **arguments):
    result = await session.call_tool(tool, arguments)
    assert not result.isError, result.content
    return result.structuredContent or json.loads(result.content[0].text)


async def exercise(root):
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "jolt.cli", "--root", str(root), "serve"]
    )
    async with stdio_client(server) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = {tool.name for tool in (await session.list_tools()).tools}
        assert {
            "create_studio",
            "create_soundboard",
            "retime_captions",
            "repair_mix",
            "plan_punchlines",
        } <= tools
        guides = await call(session, "list_sounds", details=True)
        assert len(guides) == 44 and "use" in guides["cricket"]
        prompt = await session.get_prompt(
            "cut_with_jolt", {"file": "silent.mp4", "style": "troll", "seconds": "12"}
        )
        assert "troll" in prompt.messages[0].content.text
        await call(session, "create_studio")
        assert (root / "jolt-studio.html").exists()
        source = await call(session, "inspect_media", file="silent.mp4")
        assert source["duration"] == 1 and not source["has_audio"]
        plan = await call(
            session,
            "plan_punchlines",
            request={
                "ranges": [{"file": "silent.mp4", "start": 0.04, "end": 0.6}],
                "target_seconds": 0.8,
            },
        )
        assert plan["duration"] <= 0.8
        review = await call(session, "audit_mix", edit=plan["edit"], anchors=plan["anchors"])
        assert review["regions"][0]["active_windows"] == 0
        repaired = await call(session, "repair_mix", edit=plan["edit"], anchors=plan["anchors"])
        assert repaired["inactive_indices"] == [0]
        assert not (root / "rough-cut.mp4").exists()
        edit = {
            "output": "edited.mp4",
            "width": 320,
            "height": 180,
            "clips": [{"file": "silent.mp4", "start": 0.1, "duration": 0.8}],
            "cues": [{"sound": "coin", "at": 0.2, "duration": 0.15}, {"sound": "slam", "at": 0.5}],
        }
        (root / "silent.srt").write_text(
            "1\n00:00:00,100 --> 00:00:00,600\nHello.\n", encoding="utf-8"
        )
        result = await call(
            session,
            "retime_captions",
            edit=edit,
            tracks={"silent.mp4": "silent.srt"},
            output="revised.srt",
        )
        assert result["kept"] == 1 and "00:00:00,500" in (root / "revised.srt").read_text()
        rendered = await call(session, "render_edit", edit=edit)
        assert rendered["output"] == "edited.mp4"
        output = root / "edited.mp4"
        original = output.read_bytes()
        duplicate = await session.call_tool("render_edit", {"edit": edit})
        assert duplicate.isError
        assert output.read_bytes() == original

        # The server should still respond after rejecting the duplicate.
        info = await call(session, "inspect_media", file="edited.mp4")
        assert (info["width"], info["height"]) == (320, 180)
        assert info["duration"] == pytest.approx(0.8)
        assert info["has_audio"]


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)
def test_stdio_edit(tmp_path):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "lavfi",
            "-i",
            "color=yellow:size=160x160:r=30:d=1",
            "-c:v",
            "libx264",
            tmp_path / "silent.mp4",
        ],
        check=True,
        timeout=30,
    )
    asyncio.run(asyncio.wait_for(exercise(tmp_path), timeout=90))
    # An AAC stream alone does not prove the two cues reached the soundtrack.
    audio = subprocess.check_output(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            tmp_path / "edited.mp4",
            "-ac",
            "1",
            "-ar",
            "8000",
            "-f",
            "s16le",
            "-",
        ],
        timeout=30,
    )
    samples = np.frombuffer(audio, "<i2")
    assert np.max(np.abs(samples[:800])) < 5
    assert np.max(np.abs(samples[1600:2800])) > 100
    assert np.max(np.abs(samples[4000:6400])) > 100
