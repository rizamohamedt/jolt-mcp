"""Exercise the public reproduction commands with small workloads in CI."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
media = pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg required"
)


def run(script, *args):
    return subprocess.check_output(
        [sys.executable, str(ROOT / "benchmarks" / script), *args],
        cwd=ROOT,
        timeout=120,
        text=True,
    )


def test_frame_budget_oracle():
    report = run("budgets.py", "--rounds", "2")
    assert "96 / 96" in report and "rejected 24 requests" in report


@media
def test_event_matching():
    report = json.loads(run("retrieval.py", "--smoke", "--json"))
    assert len(report["trials"]) == 4 and report["paired_delta_95"] is None
    for trial in report["trials"]:
        for result in trial["results"].values():
            assert len(result["errors_ms"]) <= len(result["picks_ms"]) <= 3
            assert all(0 <= e <= report["tolerance_ms"] for e in result["errors_ms"])
    assert all(
        len(t["results"]["Reel"]["errors_ms"]) == 3
        for t in report["trials"]
        if t["group"] == "Clear"
    )


@media
def test_mix_repair():
    rows = json.loads(run("mix.py", "--smoke", "--json"))["rows"]
    assert len(rows) == 6 and any(r["over_before"] for r in rows)
    assert all(r["active"] and not r["over_after"] for r in rows)
