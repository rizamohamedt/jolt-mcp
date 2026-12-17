"""Check the second AVA draw with synthetic labels and no media downloads."""

import runpy
from pathlib import Path

import pytest

select_windows = runpy.run_path(str(Path(__file__).parents[1] / "benchmarks/ava.py"))[
    "select_windows"
]
TRAIN = "tt0t_a1EDCE"
TEST = "00000000005"
FILES = f"{TRAIN}.mkv\n{TEST}.mkv"


def labels(source, blocks):
    """One second of silence, then eleven seconds of speech, per block."""
    rows = []
    for i in range(blocks):
        start = 900 + i * 12
        kind = "CLEAN_SPEECH" if i < 3 else "SPEECH_WITH_NOISE"
        rows.append(f"{source},{start},{start + 1},NO_SPEECH")
        rows.append(f"{source},{start + 1},{start + 12},{kind}")
    return "\n".join(rows) + "\n"


def test_fresh_windows_may_touch_and_recompute_their_labels():
    # These source IDs hash to a single training window and the later test window.
    text = labels(TRAIN, 3) + labels(TEST, 6)
    train, original = select_windows(text, FILES)
    same_train, fresh = select_windows(text, FILES, fresh=True)
    assert same_train == train
    assert original["file"] == fresh["file"] == f"{TEST}.mkv"
    assert original["start_ms"] == 936_000
    assert fresh["start_ms"] == 900_000
    assert original["group"] == "music or noise"
    assert fresh["group"] == "clean"
    assert fresh["classes"] == ["CLEAN_SPEECH"] * 3


def test_fresh_hash_breaks_ties_independently_of_file_order():
    text = labels(TRAIN, 3) + labels(TEST, 10)
    rows = select_windows(text, FILES, fresh=True)
    assert rows == select_windows(text, f"{TEST}.mkv\n{TRAIN}.mkv", fresh=True)
    assert rows[1]["start_ms"] == 977_000
    assert rows[1]["truth_ms"] == [8000, 20_000, 32_000]


def test_no_fallback_or_silent_exclusion_when_windows_overlap():
    text = labels(TRAIN, 3) + labels(TEST, 5)
    assert len(select_windows(text, FILES)) == 2
    with pytest.raises(ValueError, match="No disjoint test window"):
        select_windows(text, FILES, fresh=True)
