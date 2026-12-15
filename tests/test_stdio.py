"""Exercise the real server as an MCP client over stdin and stdout."""

import asyncio
import json
import shutil
import subprocess
import sys
from importlib.metadata import version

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
        info = await session.initialize()
        assert info.serverInfo.version == version("jolt-mcp")
        available = {tool.name: tool for tool in (await session.list_tools()).tools}
        tools = available.keys()
        review_uri = "ui://jolt/review.html"
        for name in ("build_reel", "suggest_cut", "plan_punchlines"):
            assert available[name].meta["ui"]["resourceUri"] == review_uri
        resources = (await session.list_resources()).resources
        assert any(str(r.uri) == review_uri for r in resources)
        page = (await session.read_resource(review_uri)).contents[0]
        assert page.mimeType == "text/html;profile=mcp-app"
        assert "ui/notifications/tool-result" in page.text
        assert {
            "create_studio",
            "create_soundboard",
            "retime_captions",
            "repair_mix",
            "plan_punchlines",
        } <= tools
        reel_prompt = await session.get_prompt("comedy_reel", {"folder": "day", "seconds": "17"})
        direction = reel_prompt.messages[0].content.text
        assert "day" in direction and "target_seconds=17" in direction and "troll" in direction
        assert all(
            word in direction
            for word in ("scout_clips", "next_offset", "preview_frames", "replay=true")
        )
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
        for invalid in ({}, {"file": "silent.mp4", "folder": "."}):
            result = await session.call_tool("transcribe_clips", invalid)
            assert result.isError and "exactly one" in result.content[0].text
        report = await call(session, "transcribe_clips", folder=".")
        assert report["written"] == 0 and report["skipped"][0]["file"] == "silent.mp4"
        assert not (root / "silent.srt").exists()
        plan = await call(
            session,
            "plan_punchlines",
            request={
                "ranges": [{"file": "silent.mp4", "start": 0.04, "end": 0.6}],
                "target_seconds": 0.8,
            },
        )
        assert plan["duration"] <= 0.8
        assert plan["request"]["target_seconds"] == 0.8
        assert plan["request"]["ranges"][0]["file"] == "silent.mp4"
        sheet = await session.call_tool("preview_frames", {"ranges": plan["request"]["ranges"]})
        assert not sheet.isError, sheet.content
        assert sheet.content[0].type == "image" and sheet.content[0].mimeType == "image/jpeg"
        assert sheet.content[0].data.startswith("/9j/")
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
        overview = await call(session, "scout_clips", folder=".")
        assert "Hello" not in json.dumps(overview)
        assert overview["total"] == 1 and overview["next_offset"] is None
        sample = await call(session, "scout_clips", folder=".", excerpts=True)
        assert sample["items"][0]["excerpts"][0]["text"] == "Hello."
        preview = await session.call_tool("preview_frames", {"ranges": sample["ranges"]})
        assert preview.content[0].type == "image"
        brief = {"folder": ".", "query": "hello", "style": "clean", "target_seconds": 4}
        reel = await session.call_tool("build_reel", {"brief": brief})
        assert not reel.isError, reel.content
        proposal = reel.structuredContent
        assert proposal["requires_review"]
        assert proposal["candidates"][0]["signal"] == "captions"
        assert "Hello" not in json.dumps(proposal)
        assert not (root / "highlights.mp4").exists()
        replanned = await call(session, "plan_punchlines", request=proposal["request"])
        assert proposal["edit"] == replanned["edit"]
        brief_file = root / "brief.json"
        brief_file.write_text(json.dumps(brief), encoding="utf-8")
        cli = await asyncio.to_thread(
            subprocess.check_output,
            [sys.executable, "-m", "jolt.cli", "--root", str(root), "reel", str(brief_file)],
            timeout=30,
        )
        assert json.loads(cli) == proposal
        assert not (root / "highlights.mp4").exists()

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

        automatic = {
            **brief,
            "files": ["silent.mp4"],
            "output": "auto.mp4",
            "target_seconds": 5,
            "finish": {"remix": 4, "watermark": "DEMO"},
        }
        del automatic["folder"]
        done = await call(session, "render_comedy", brief=automatic)
        assert done["output"] == "auto.mp4" and done["caption_tracks"] == 1
        assert done["duration"] <= 5 and len(done["timeline"]) == 9
        assert "Hello" not in json.dumps(done)
        assert (await session.call_tool("render_comedy", {"brief": automatic})).isError

        await exercise_story(session, root)


async def exercise_story(session, root):
    # Isolate this selection from the earlier exports. Use a real stdio client
    # to round-trip the draft, add a callback, repair the mix and export.
    folder = root / "takes"
    folder.mkdir()
    for name, words in [("close", "You can go, Jamie."), ("wait", "One more question.")]:
        shutil.copyfile(root / "silent.mp4", folder / f"{name}.mp4")
        (folder / f"{name}.srt").write_text(
            f"1\n00:00:00,100 --> 00:00:00,900\n{words}\n", encoding="utf8"
        )

    def cli(*args):
        data = subprocess.check_output(
            [sys.executable, "-m", "jolt.cli", "--root", str(root), *args], timeout=30
        )
        return json.loads(data)

    selection = {"folder": "takes"}
    selection_file = root / "selection.json"
    selection_file.write_text(json.dumps(selection))
    report = await call(session, "find_context", selection=selection)
    assert report == await asyncio.to_thread(cli, "context", str(selection_file))
    assert "Jamie" not in json.dumps(report)
    assert report["groups"][0]["kind"] == "interruption"
    nearby = await call(session, "read_dialogue", file="takes/close.mp4", at=0.25)
    assert "excerpts" not in nearby and nearby["focus_index"] == 0
    shared = await call(session, "read_dialogue", file="takes/close.mp4", at=0.25, excerpts=True)
    assert "Jamie" in shared["excerpts"][0]
    assert shared == await asyncio.to_thread(
        cli, "dialogue", "takes/close.mp4", "--at", "0.25", "--excerpts"
    )
    draft = await call(session, "plan_story", story={"selection": selection, "target_seconds": 5})
    assert draft["requires_review"] and "Jamie" not in json.dumps(draft)
    script = draft["story"]
    script["callback"] = {"group": 0}
    script["outro"] = [{"range_index": 1, "stutter": True}, {"range_index": 0, "dry": True}]
    revised = await call(session, "plan_story", story=script)
    assert len(revised["anchors"]) == 8 and revised["duration"] <= 5
    assert all(a["remix"] for a in revised["anchors"][-4:])
    path = root / "story.json"
    path.write_text(json.dumps(revised))
    assert revised == await asyncio.to_thread(cli, "story", str(path))
    repaired = await call(session, "repair_mix", edit=revised["edit"], anchors=revised["anchors"])
    assert not (root / "story.mp4").exists()
    result = await call(session, "render_edit", edit=repaired["edit"])
    assert result["output"] == "story.mp4" and result["caption_tracks"] == 2
    assert result["duration"] == revised["duration"]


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
