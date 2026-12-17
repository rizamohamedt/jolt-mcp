"""Catch new MCP modules and resources missing from the desktop distribution."""

import json
import runpy
import shutil
from pathlib import Path
from zipfile import ZipFile


def test_bundle_reproducible_and_complete(tmp_path):
    root = Path(__file__).resolve().parents[1]
    for name in ("LICENSE", "pyproject.toml", "uv.lock"):
        shutil.copy(root / name, tmp_path)
    shutil.copytree(root / "extension", tmp_path / "extension")
    source = root / "src" / "jolt"
    files = sorted(p for p in source.iterdir() if p.suffix in {".py", ".html", ".swift"})
    for folder in ("fonts", "data"):
        files.extend(sorted((source / folder).iterdir()))
    (tmp_path / "src" / "jolt").mkdir(parents=True)
    for path in files:
        (tmp_path / path.relative_to(root)).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, tmp_path / path.relative_to(root))

    builder = runpy.run_path(str(tmp_path / "extension" / "build.py"))["build"]
    archive = builder()
    first = archive.read_bytes()
    assert builder().read_bytes() == first
    with ZipFile(archive) as bundle:
        for path in files:
            assert bundle.read(path.relative_to(root).as_posix()) == path.read_bytes()
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest["server"]["entry_point"] in bundle.namelist()
        args = manifest["server"]["mcp_config"]["args"]
        assert args[args.index("--extra") + 1] == "speech"
        assert manifest["version"] in bundle.read("src/jolt/review.html").decode()
