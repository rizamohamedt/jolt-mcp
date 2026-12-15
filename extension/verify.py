"""Exercise the built wheel and Claude Desktop bundle from an empty media root."""

import asyncio
import shutil
import subprocess
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZipFile

from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parents[1]


def sample(root):
    takes = root / "takes"
    takes.mkdir()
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
            takes / "one.mp4",
        ],
        check=True,
        timeout=30,
    )
    shutil.copyfile(takes / "one.mp4", takes / "two.mp4")
    for name, text in [("one", "Meeting khatam."), ("two", "One more question!")]:
        (takes / f"{name}.srt").write_text(
            f"1\n00:00:00,100 --> 00:00:00,900\n{text}\n", encoding="utf8"
        )


async def check(root, name, command, args, version):
    params = StdioServerParameters(
        command=command, args=[*args, "--root", str(root)], cwd=str(root)
    )
    async with stdio_client(params) as (r, w), ClientSession(r, w) as session:
        info = await session.initialize()
        if info.serverInfo.version != version:
            raise RuntimeError(f"{name} reports a different version")
        tools = {tool.name for tool in (await session.list_tools()).tools}
        required = {"plan_story", "read_dialogue", "find_context", "render_edit"}
        if required - tools:
            raise RuntimeError(f"{name} is missing {sorted(required - tools)}")

        async def call(tool, **kwargs):
            result = await session.call_tool(tool, kwargs)
            if result.isError:
                raise RuntimeError(f"{name} failed {tool}: {result.content}")
            return result.structuredContent

        report = await call("find_context", selection={"folder": "takes"})
        if [g["kind"] for g in report["groups"]] != ["interruption"]:
            raise RuntimeError(f"{name} did not find the expected interruption: {report}")
        draft = await call(
            "plan_story",
            story={
                "groups": report["groups"],
                "output": f"{name}.mp4",
                "target_seconds": 3,
                "outro": [{"range_index": 1, "stutter": True}],
            },
        )
        draft["edit"].update(width=320, height=320)
        result = await call("render_edit", edit=draft["edit"])
        if (
            len(draft["anchors"]) != 5
            or result["caption_tracks"] != 2
            or result["duration"] != draft["duration"]
        ):
            raise RuntimeError(f"{name} lost a caption track or changed the timeline")
        print(f"{name} {version} passed with {len(tools)} tools and a {result['duration']}s render")


async def verify():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"][
        "version"
    ]
    wheel = ROOT / "dist" / f"jolt_mcp-{version}-py3-none-any.whl"
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        extension = root / "app"
        with ZipFile(ROOT / "dist" / "jolt.mcpb") as bundle:
            bundle.extractall(extension)
        sample(root)
        await check(root, "wheel", "uvx", ["--isolated", "--from", str(wheel), "jolt-mcp"], version)
        await check(
            root,
            "bundle",
            "uv",
            [
                "run",
                "--directory",
                str(extension),
                "--isolated",
                "--frozen",
                "--no-dev",
                "src/server.py",
            ],
            version,
        )


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(verify(), timeout=300))
