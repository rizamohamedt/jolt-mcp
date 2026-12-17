"""Build dist/jolt.mcpb from an explicit allowlist. Requires Python 3.11+."""

import json
import tempfile
import tomllib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "LICENSE",
    "pyproject.toml",
    "uv.lock",
    "src/jolt/__init__.py",
    "src/jolt/audit.py",
    "src/jolt/audition.py",
    "src/jolt/captions.py",
    "src/jolt/cli.py",
    "src/jolt/context.py",
    "src/jolt/data/LICENSE.pyannote",
    "src/jolt/data/LICENSE.silero",
    "src/jolt/data/segmentation-3.0.onnx",
    "src/jolt/data/silero_vad_16k_op15.onnx",
    "src/jolt/dialogue.py",
    "src/jolt/engine.py",
    "src/jolt/finish.py",
    "src/jolt/foley.py",
    "src/jolt/fonts/BarlowCondensed-ExtraBold.ttf",
    "src/jolt/fonts/OFL.txt",
    "src/jolt/graphics.py",
    "src/jolt/lines.py",
    "src/jolt/model.py",
    "src/jolt/onscreen.py",
    "src/jolt/onscreen.swift",
    "src/jolt/paint.py",
    "src/jolt/planner.py",
    "src/jolt/reactions.py",
    "src/jolt/reel.py",
    "src/jolt/refine.py",
    "src/jolt/remix.py",
    "src/jolt/repair.py",
    "src/jolt/review.html",
    "src/jolt/scan.py",
    "src/jolt/scene.py",
    "src/jolt/score.py",
    "src/jolt/scout.py",
    "src/jolt/semantic.py",
    "src/jolt/soundboard.py",
    "src/jolt/speech.py",
    "src/jolt/story.py",
    "src/jolt/storyboard.py",
    "src/jolt/studio.html",
    "src/jolt/style.py",
    "src/jolt/suggest.py",
    "src/jolt/transcribe.py",
)

# Keep the desktop-specific directory policy independent of the general CLI.
ENTRY = b'''"""Start Jolt only after the host supplies a dedicated folder."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    chosen = parser.parse_args().root
    if not chosen.is_absolute() or not chosen.is_dir():
        parser.error("Choose an existing media folder in the extension settings")
    root = chosen.resolve(strict=True)
    if root.parent == root or root == Path.home().resolve():
        parser.error("Choose a dedicated project folder inside your drive or home directory")

    from jolt.cli import server

    server(root).run(transport="stdio")


if __name__ == "__main__":
    main()
'''


def read_source(relative: str) -> bytes:
    path = ROOT / relative
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Expected a regular project file at {relative}")
    return path.read_bytes()


def build() -> Path:
    files = {name: read_source(name) for name in FILES}
    files["manifest.json"] = read_source("extension/manifest.json")
    files["src/server.py"] = ENTRY
    manifest = json.loads(files["manifest.json"])
    project = tomllib.loads(files["pyproject.toml"].decode())["project"]
    # Hatchling needs a README. Use local extension guidance without website assets.
    files["README.md"] = (
        f"# {manifest['display_name']}\n\n{manifest['long_description']}\n\n"
        f"[Project documentation]({manifest['homepage']})\n"
    ).encode()
    if manifest["version"] != project["version"]:
        raise ValueError("Update the extension version to match pyproject.toml")
    if manifest["server"]["entry_point"] != "src/server.py":
        raise ValueError("Unexpected server entry point")

    output = ROOT / "dist" / "jolt.mcpb"
    output.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        archive = Path(folder) / output.name
        with ZipFile(archive, "w") as bundle:
            for name, contents in sorted(files.items()):
                # Fixed timestamps and permissions keep ZIP metadata reproducible.
                info = ZipInfo(name)
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                bundle.writestr(info, contents, compress_type=ZIP_DEFLATED, compresslevel=9)
        archive.replace(output)
    return output


if __name__ == "__main__":
    print(build().relative_to(ROOT))
