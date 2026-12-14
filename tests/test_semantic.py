"""Local caption search with synthetic sidecars and placeholder videos."""

import json

import pytest

from jolt import semantic
from jolt.captions import _stamp
from jolt.semantic import search


def track(root, name, entries):
    (root / name).touch()
    subtitle = f"{name}.srt"
    blocks = [
        f"{n}\r\n{_stamp(start)} --> {_stamp(end)}\r\n{body}\r\n"
        for n, (start, end, body) in enumerate(entries, 1)
    ]
    (root / subtitle).write_bytes("\r\n".join(blocks).encode("utf-8-sig"))
    return {name: subtitle}


def test_rank_across_files_with_private_default_and_opt_in(tmp_path):
    tracks = track(
        tmp_path,
        "a.mp4",
        [(500, 1600, "The café café café café"), (3000, 4100, "Mini at the café")],
    )
    tracks.update(
        track(
            tmp_path,
            "b.mov",
            [
                (200, 800, "You're looking at the <i>Café</i>"),
                (900, 1800, "MINI &amp;\n  stand."),
                (1850, 2300, "Café"),
            ],
        )
    )
    hits = search(tmp_path, tracks, '"CAFE\u0301 mini"')
    assert [item["file"] for item in hits] == ["b.mov", "a.mp4"]
    first = hits[0]
    assert set(first) == {"file", "start", "end", "time", "score", "reason"}
    assert (first["start"], first["end"], first["time"]) == (0.2, 1.8, 1)
    assert first["reason"] == "phrase across subtitles"
    assert 0 < hits[1]["score"] < first["score"] <= 1
    assert "mini" not in json.dumps(hits).lower()
    public = search(tmp_path, tracks, "café mini", 1, excerpts=True)
    assert public[0].pop("excerpt") == "You're looking at the Café MINI & stand."
    assert public == [first]


def test_marked_reactions_and_introductions(tmp_path):
    tracks = track(
        tmp_path,
        "sketch.mp4",
        [
            (1000, 1800, "[audience laughter]"),
            (7000, 9000, "Hi, my name is the night shift."),
            (9050, 9800, "[chuckles]"),
            (13000, 14000, "Oops!"),
            (20000, 21000, "Today's weather forecast."),
            (23000, 25000, "[applause]"),
        ],
    )
    hits = search(tmp_path, tracks, "funny introductions")
    assert (hits[0]["start"], hits[0]["end"]) == (7, 9.8)
    assert {item["start"] for item in hits} == {1, 7, 13}
    assert search(tmp_path, tracks, "laughter")[0]["start"] == 1
    assert search(tmp_path, tracks, "reactions")[0]["start"] == 23
    assert search(tmp_path, tracks, "cable") == []


def test_phrase_spanning_four_cues_and_no_long_distance_join(tmp_path):
    tracks = track(
        tmp_path,
        "talk.mkv",
        [
            (0, 300, "The"),
            (300, 1000, "long"),
            (1000, 1350, "way"),
            (1350, 2100, "home!"),
            (5500, 7000, "The long"),
            (9000, 9600, "way home"),
        ],
    )
    hits = search(tmp_path, tracks, "the long way home")
    assert [(h["start"], h["end"]) for h in hits] == [(0, 2.1), (9, 9.6), (5.5, 7)]
    assert hits[0]["reason"] == "phrase across subtitles"


def test_common_words_have_less_weight_and_matches_are_whole_words(tmp_path):
    entries = [(0, 1000, "Rocketship"), (3000, 4000, "rocket")]
    entries.extend((i * 3000, i * 3000 + 1000, "moon") for i in range(2, 9))
    tracks = track(tmp_path, "stream.mp4", entries)
    hits = search(tmp_path, tracks, "moon rocket")
    assert hits[0]["start"] == 3
    assert hits[0]["score"] > hits[1]["score"]
    assert len(hits) == 8


def test_excerpt_limit_and_echo_suppression_are_per_source(tmp_path):
    entries = [
        (0, 1000, "String " + "x" * 180),
        (1100, 1900, "String " + "y" * 180),
        (6000, 7000, "String " + "a" * 180),
    ]
    tracks = track(tmp_path, "a.mp4", entries) | track(tmp_path, "b.mp4", entries)
    hits = search(tmp_path, tracks, "string", excerpts=True)
    assert len(hits) == 4
    assert all(len(item["excerpt"]) == 160 for item in hits)
    assert [item["start"] for item in hits] == [0, 6, 0, 6]
    assert search(tmp_path, dict(reversed(tracks.items())), "string", 2, True) == hits[:2]


@pytest.mark.parametrize("query", ["", "   ", "?!", "a" * 257, None])
def test_query_validation(tmp_path, query):
    with pytest.raises(ValueError):
        search(tmp_path, {"v.mp4": "v.srt"}, query)


def test_root_and_type_boundaries(tmp_path, monkeypatch):
    media = tmp_path / "media"
    media.mkdir()
    tracks = track(media, "v.mp4", [(0, 2000, "Testing")])
    outside = tmp_path / "elsewhere.srt"
    outside.write_text("unrelated", encoding="utf-8")
    (media / "escape.srt").symlink_to(outside)
    (media / "bad.srt").write_bytes(b"\xff")
    for bad in (
        {},
        {"v.mp4": "../elsewhere.srt"},
        {"v.mp4": "escape.srt"},
        {"../v.mp4": "v.mp4.srt"},
        {"v.mp4": "bad.srt"},
        {**tracks, "./v.mp4": "v.mp4.srt"},
        {"v.mp4": "https://example.invalid/test.srt"},
    ):
        with pytest.raises(ValueError):
            search(media, bad, "testing")
    for count in (0, 101, True, 2.5):
        with pytest.raises(ValueError):
            search(media, tracks, "testing", count=count)
    with pytest.raises(ValueError):
        search(media, tracks, "testing", excerpts="false")
    monkeypatch.setattr(semantic, "_MAX_INPUT", 10)
    with pytest.raises(ValueError, match="MiB"):
        search(media, tracks, "testing")
