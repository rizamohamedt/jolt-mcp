"""Regression checks for exact, one-to-one matching of dialogue groups."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "context.py"


def test_duplicate_wrong_order_and_wrong_kind_are_not_hits():
    score = runpy.run_path(str(SCRIPT))["score"]
    group = "reversal A1 B2"
    totals = score(
        [
            {"expected": [group], "returned": [group, group, "reversal B2 A1", "hot_mic A1 B2"]},
            {"expected": [group], "returned": []},
        ]
    )
    assert totals == {"hits": 1, "returned": 4, "expected": 2, "precision": 0.25, "recall": 0.5}


def test_context_report(tmp_path):
    raw = subprocess.check_output(
        [sys.executable, str(SCRIPT), "--json"], cwd=tmp_path, text=True, timeout=30
    )
    report = json.loads(raw)
    trials, totals = report["trials"], report["totals"]
    assert len({trial["scene"] for trial in trials}) == 22
    assert sum(not trial["expected"] for trial in trials) == 6
    assert totals["expected"] == 19
    assert totals["hits"] >= 17
    assert totals["precision"] >= 0.8
    assert not list(tmp_path.iterdir())
