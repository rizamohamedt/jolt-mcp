"""Numerical checks independent of decoding, model fitting and FFmpeg."""

import json
import runpy
from itertools import product
from pathlib import Path

import pytest

stats = runpy.run_path(str(Path(__file__).resolve().parents[1] / "benchmarks" / "model_stats.py"))
summarize = stats["summarize"]
TRUTH = [0, 3000, 6000]


def clip(group, index, reference, **others):
    return {
        "group": group,
        "index": index,
        "truth_ms": TRUTH,
        "picks_ms": {"jolt rapid": reference, **others},
    }


def test_assignment_prioritizes_count_then_total_error():
    # Greedily assigning 90 to 170 strands the second pick at the 100 ms radius.
    score = stats["_score"]
    assert score([0, 170, 5000], [90, 180]).errors[100] == (10, 90)
    # The minimum-error matching differs across radii. The first hit becomes
    # possible at 10 ms, and the second at 290 ms.
    result = score([0, 300, 5000], [290, 310])
    assert result == score([5000, 300, 0], [310, 290])
    assert result.errors[250] == (10,)
    assert result.errors[500] == (10, 290)
    assert result.area == 990 + 710
    assert score(TRUTH, [0, 0, 0]).errors[500] == (0,)


def test_inclusive_boundaries_and_precision_with_abstentions():
    rows = [
        clip("a", 0, [100, 3250, 6500], silent=[], miss=[1500]),
        clip("b", 0, [1000], silent=[], miss=[]),
    ]
    report = summarize(rows, draws=10)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    model = report["models"]["jolt rapid"]
    assert [model["by_tolerance"][t]["hits"] for t in ("100", "250", "500", "1000")] == [1, 2, 3, 4]
    assert model["recall"] == 3 / 6
    assert model["precision"] == 3 / 4
    assert model["median_error_ms"] == 250
    assert model["all_three"] == 1 and model["all_three_rate"] == 0.5
    assert model["by_group"]["a"]["recall"] == 1
    assert model["by_group"]["b"]["by_tolerance"]["1000"]["precision"] == 1
    assert model["auc_1000"] == (900 + 750 + 500) / 6000
    assert report["models"]["silent"]["precision"] is None
    assert report["models"]["silent"]["median_error_ms"] is None
    assert report["models"]["miss"]["precision"] == 0


def test_stratified_paired_intervals_and_fixed_seed():
    # One fixed clip contributes three hits in every draw. Within each clip
    # the reference always wins by one, so its paired interval has zero width.
    rows = [
        clip("a", 1, TRUTH, alt=TRUTH[:2]),
        clip("b", 0, TRUTH, alt=TRUTH[:2]),
        clip("a", 0, TRUTH[:1], alt=[]),
    ]
    result = summarize(rows, seed=821, draws=1000)
    assert result == summarize(rows[::-1], seed=821, draws=1000)
    assert result["models"]["jolt rapid"]["recall_ci95"] == [5 / 9, 1.0]
    assert result["comparisons"]["alt"]["delta_ci95"] == [1 / 3, 1 / 3]
    reverse = summarize(rows, reference="alt", draws=500)
    assert reverse["comparisons"]["jolt rapid"]["delta_ci95"] == [-1 / 3, -1 / 3]


def test_exact_two_sided_tail_matches_exhaustive_signs():
    differences = [3, 2, -1, 1, 0, -2]
    rows = [
        clip("a", i, TRUTH[: max(d, 0)], alt=TRUTH[: max(-d, 0)]) for i, d in enumerate(differences)
    ]
    comparison = summarize(rows, draws=100)["comparisons"]["alt"]
    assert [comparison[key] for key in ("wins", "ties", "losses")] == [3, 1, 2]
    assert comparison["delta"] == sum(differences) / (3 * len(rows))
    totals = [sum(terms) for terms in product(*[(d, -d) for d in differences])]
    p = sum(abs(v) >= abs(sum(differences)) for v in totals) / len(totals)
    assert comparison["p_exact"] == comparison["p_holm"] == p
    assert stats["_sign_flip"]([3] * 80) == 2 / 2**80


def test_holm_step_down_and_ties():
    rows = [
        clip("a", i, [0], same=[0], first=[], second=[], third=[] if i < 6 else [0])
        for i in range(7)
    ]
    comp = summarize(rows, draws=50)["comparisons"]
    assert comp["first"]["p_exact"] == 2 / 128
    assert comp["first"]["p_holm"] == comp["second"]["p_holm"] == 4 * (2 / 128)
    assert comp["third"]["p_holm"] == 2 * (2 / 64)
    assert comp["same"]["p_holm"] == comp["same"]["p_exact"] == 1
    assert comp["same"]["wins"] == comp["same"]["losses"] == 0


def test_incomplete_or_duplicated_pairs_rejected():
    row = clip("a", 0, TRUTH, alt=[])
    for rows in ([], [row, row], [row, clip("a", 1, TRUTH)], [clip("a", 0, [0] * 4)]):
        with pytest.raises(ValueError):
            summarize(rows)


def test_published_curves_and_paired_inference_replay_from_timestamps():
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "models.json"
    data = json.loads(path.read_text())
    clean, quiet = data["test"], data["attenuated"]
    assert len(clean) == len(quiet) == data["train_clips"] == 160
    assert data["train_seed"] != data["test_seed"]
    for a, b in zip(clean, quiet, strict=True):
        for key in ("group", "index", "truth_ms"):
            assert a[key] == b[key]
        assert a["picks_ms"].keys() == b["picks_ms"].keys()
    assert summarize(clean) == data["summary"]
    assert stats["curves"](quiet) == data["quiet_models"]
