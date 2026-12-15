"""Dialogue matching uses local test captions only, without decoding a video."""

import json

import pytest

from jolt import dialogue
from jolt.captions import _stamp
from jolt.dialogue import analyze


def _track(root, name, *texts):
    video = root / name
    video.touch()
    blocks = []
    for i, text in enumerate(texts):
        a, b = _stamp(1500 * i + 100), _stamp(1500 * i + 1100)
        blocks.append(f"{i + 1}\r\n{a} --> {b}\r\n{text}\r\n")
    video.with_suffix(".srt").write_bytes("\r\n".join(blocks).encode("utf-8-sig"))
    return name


def _groups(result, kind):
    return [g for g in result["groups"] if g["kind"] == kind]


def test_cross_file_pairs_are_reviewable_without_sending_words(tmp_path):
    files = [
        _track(tmp_path, "a.mp4", "<i>Ek sawaal</i>, please!", "The mic was still on", "Oops!"),
        _track(tmp_path, "b.mov", "Class khatm!", "Cut this out", "Trust me, it'll work."),
    ]
    private = analyze(tmp_path, files, phrases=[])
    assert private["cues"] == 6
    assert [g["kind"] for g in private["groups"]] == ["interruption", "hot_mic", "reversal"]
    for i, g in enumerate(private["groups"]):
        for j, m in enumerate(g["moments"]):
            assert m == {
                "file": files[1 - j],
                "beat": ("setup", "payoff")[j],
                "start": 0.1 + 1.5 * i,
                "end": 1.1 + 1.5 * i,
            }
    assert "sawaal" not in json.dumps(private)
    shared = analyze(tmp_path, files, phrases=[], excerpts=True, limit=1)
    assert len(shared["groups"]) == 1
    assert shared["groups"][0]["moments"][1]["excerpt"] == "Ek sawaal, please!"


@pytest.mark.parametrize(
    ("claim", "reply", "kind"),
    [
        ("You're free to go.", "Wait, one more thing!", "interruption"),
        ("We are done.", "I have a question.", "interruption"),
        ("Pakka ho jayega.", "Nahi hua yaar.", "reversal"),
        ("Nothing can go wrong.", "It broke.", "reversal"),
        ("I can edit that out.", "We're still recording!", "hot_mic"),
        ("Ye edit kar dena", "Recording chal rahi hai", "hot_mic"),
        ("Kya hua", "Kuch nahi", "exchange"),
        ("The toaster won.", "[Audience laughter]", "reaction"),
    ],
)
def test_multiple_local_patterns(tmp_path, claim, reply, kind):
    name = _track(tmp_path, "clip.mp4", claim, reply)
    found = _groups(analyze(tmp_path, [name], phrases=[]), kind)
    assert len(found) == 1
    assert [m["start"] for m in found[0]["moments"]] == [0.1, 1.6]


def test_local_payoff_preferred_and_long_pauses_respected(tmp_path):
    files = [
        _track(tmp_path, "a.mp4", "Oops!"),
        _track(tmp_path, "b.mp4", "Definitely", "Uh oh", "Call it a day.", "One last thing"),
    ]
    srt = tmp_path / "b.srt"
    text = (
        srt.read_text()
        .replace("00:00:04,600", "00:01:04,600")
        .replace("00:00:05,600", "00:01:05,600")
    )
    srt.write_text(text)
    result = analyze(tmp_path, files, phrases=[])
    assert [m["file"] for m in _groups(result, "reversal")[0]["moments"]] == ["b.mp4"] * 2
    assert not _groups(result, "interruption")


def test_vote_preserves_entire_mutter_and_separate_consensus(tmp_path):
    name = _track(
        tmp_path,
        "vote.mkv",
        "Kis kis ko chaiye?",
        "Continue.",
        "(softly) Mereko toh chahiye.",
        "Kisi ko nhi chahiye.",
    )
    result = analyze(tmp_path, [name], phrases=[])
    moments = _groups(result, "dissent")[0]["moments"]
    assert [m["beat"] for m in moments] == ["setup", "payoff", "reaction"]
    assert [(m["start"], m["end"]) for m in moments] == [(0.1, 1.1), (4.6, 5.6), (3.1, 4.1)]


def test_question_and_consensus_without_dissent_do_not_invent_vote(tmp_path):
    name = _track(
        tmp_path, "vote.mkv", "Who wants another round?", "No one.", "Mujhe nahi chahiye."
    )
    result = analyze(tmp_path, [name], phrases=[])
    assert _groups(result, "exchange")
    assert not _groups(result, "dissent")


def test_repetition_counts_without_fake_word_timings(tmp_path):
    files = [
        _track(tmp_path, "a.mp4", "OR, or, or...", "or?", "Make sense?"),
        _track(tmp_path, "b.mp4", "It doesn't make sense. That doesn't make sense either."),
    ]
    groups = _groups(analyze(tmp_path, files, phrases=[], excerpts=True), "repetition")
    counts = {g["phrase"]: [m["count"] for m in g["moments"]] for g in groups}
    assert counts == {"or": [3, 4], "make sense": [1, 3]}
    assert [m["beat"] for m in groups[0]["moments"]] == ["setup", "callback"]
    assert _groups(analyze(tmp_path, files, phrases=[]), "repetition")[0].keys() == {
        "kind",
        "reason",
        "moments",
    }


def test_requested_single_word_inside_joke_unicode_and_word_boundaries(tmp_path):
    name = _track(
        tmp_path, "one.webm", "Cookie café", "cookiecutter", "COOKIe! cookie?", "Cafe\u0301"
    )
    private = analyze(tmp_path, [name], phrases=["cookie", "café"])
    assert "cookie" not in json.dumps(private).lower()
    groups = _groups(
        analyze(tmp_path, [name], phrases=["cookie", "café"], excerpts=True), "inside_joke"
    )
    assert [g["phrase"] for g in groups] == ["cookie", "café"]
    assert [m["count"] for m in groups[0]["moments"]] == [1, 3]
    assert [m["start"] for m in groups[0]["moments"]] == [0.1, 3.1]


def test_catchphrase_capped_and_other_kinds_not_crowded_out(tmp_path):
    name = _track(tmp_path, "one.webm", *(["Heavy metal", "Blue sofa"] * 100), "Deadline tonight")
    result = analyze(tmp_path, [name], phrases=["heavy metal", "blue sofa"], limit=2)
    assert [g["kind"] for g in result["groups"]] == ["inside_joke", "metaphor"]
    assert [m["count"] for m in result["groups"][0]["moments"]] == list(range(1, 9))
    assert result == analyze(tmp_path, [name], phrases=["heavy metal", "blue sofa"], limit=2)


def test_speed_and_deadline_suggestions_do_not_assume_units(tmp_path):
    name = _track(
        tmp_path,
        "speed.mp4",
        "A thousand miles an hour!",
        "Velocity 90 km/h.",
        "1,250 mph",
        "Due by midnight",
        "0 mph",
        "One hundred kilometres per hour.",
        "25km/h",
        "22.5 mph",
    )
    result = analyze(tmp_path, [name], phrases=[])
    moments = [g["moments"][0] for g in _groups(result, "metaphor")]
    assert [(m["motif"], m.get("value"), m.get("unit")) for m in moments] == [
        ("speed", 1000, "mph"),
        ("speed", 90, "km/h"),
        ("speed", 1250, "mph"),
        ("deadline", None, None),
        ("speed", 100, "km/h"),
        ("speed", 25, "km/h"),
        ("speed", None, "mph"),
    ]


def test_unreadable_sidecars_and_rounding(tmp_path):
    files = ["broken.mp4", "bad.mp4", "missing.mp4", "good.mp4"]
    for name in files:
        (tmp_path / name).touch()
    (tmp_path / "broken.srt").write_text("PRIVATE invalid transcript")
    (tmp_path / "bad.srt").symlink_to(tmp_path / "broken.srt")
    _track(tmp_path, "good.mp4", "Trust me", "Oops!", "Actually")
    durations = dict.fromkeys(files, 2.5667)
    result = analyze(tmp_path, files, phrases=[], durations=durations)
    assert [s["file"] for s in result["skipped"]] == ["broken.mp4", "good.mp4"]
    assert result["missing"] == ["bad.mp4", "missing.mp4"]
    assert result["groups"][0]["moments"][1]["end"] == 2.5667
    assert "PRIVATE" not in json.dumps(result)
    assert result["cues"] == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"files": []},
        {"files": [None]},
        {"files": ["x.mp4"] * 65},
        {"files": ["../x.mp4"]},
        {"phrases": ["wow"] * 17},
        {"phrases": [" !!!"]},
        {"phrases": ["a" * 129]},
        {"excerpts": "false"},
        {"limit": True},
        {"limit": 101},
    ],
)
def test_reject_bad_inputs(tmp_path, bad):
    with pytest.raises(ValueError):
        analyze(tmp_path, **({"files": ["x.mp4"], "phrases": []} | bad))


def test_enforce_combined_limit(tmp_path, monkeypatch):
    files = [_track(tmp_path, name, "hey!") for name in ["a.mp4", "b.mp4"]]
    monkeypatch.setattr(dialogue, "_MAX_INPUT", (tmp_path / "a.srt").stat().st_size + 1)
    with pytest.raises(ValueError, match="16 MiB"):
        analyze(tmp_path, files, phrases=[])


def test_no_false_reversals_for_negations(tmp_path):
    name = _track(
        tmp_path, "claims.mp4", "Don't trust me.", "Oops!", "I promise.", "Nothing can go wrong."
    )
    assert not _groups(analyze(tmp_path, [name], phrases=[]), "reversal")


def test_multiple_occurrences_in_one_cue_use_original_span(tmp_path):
    name = _track(tmp_path, "echo.mp4", "Lots, lots, lots of rain!")
    (group,) = analyze(tmp_path, [name], phrases=[])["groups"]
    assert group["kind"] == "repetition"
    assert group["moments"] == [
        {"file": name, "start": 0.1, "end": 1.1, "count": 3, "beat": "setup"}
    ]


@pytest.mark.parametrize("phrases", [[], ["makes sense"]])
def test_count_variants_and_split_phrases_with_whole_spans(tmp_path, phrases):
    name = _track(
        tmp_path,
        "take.mp4",
        "The chart makes",
        "sense.",
        "It made sense yesterday.",
        "Is this making sense?",
        "That would make",
        "sense later.",
    )
    kind = "inside_joke" if phrases else "repetition"
    result = analyze(tmp_path, [name], phrases=phrases)
    assert "sense" not in json.dumps(result)
    (group,) = _groups(result, kind)
    assert [(m["start"], m["end"], m["count"]) for m in group["moments"]] == [
        (0.1, 2.6, 1),
        (3.1, 4.1, 2),
        (4.6, 5.6, 3),
        (6.1, 8.6, 4),
    ]
    shared = analyze(tmp_path, [name], phrases=phrases, excerpts=True)
    (group,) = _groups(shared, kind)
    assert group["phrase"] == (phrases[0] if phrases else "make sense")
    assert group["moments"][0]["excerpt"] == "The chart makes sense."


def test_two_mentions_sharing_a_subtitle_protect_the_span_once(tmp_path):
    name = _track(tmp_path, "take.mp4", "Tartan hat and a tartan", "hat!", "Tartan hat.")
    result = analyze(tmp_path, [name], phrases=[])
    (group,) = _groups(result, "repetition")
    assert [(m["start"], m["end"], m["count"]) for m in group["moments"]] == [
        (0.1, 2.6, 2),
        (3.1, 4.1, 3),
    ]


def test_only_explicit_search_allows_all_occurrences_split(tmp_path):
    name = _track(tmp_path, "take.mp4", "Purple", "bicycle.", "Purple", "bicycle.")
    assert not _groups(analyze(tmp_path, [name], phrases=[]), "repetition")
    result = analyze(tmp_path, [name], phrases=["purple bicycle"])
    (group,) = _groups(result, "inside_joke")
    assert [m["count"] for m in group["moments"]] == [1, 2]


@pytest.mark.parametrize("stop", [".", "?", "!", "overlap", "gap", "file"])
def test_never_bridge_separate_utterances(tmp_path, stop):
    if stop == "file":
        names = [
            _track(tmp_path, "left.mp4", "Stone soup.", "Stone"),
            _track(tmp_path, "right.mp4", "Soup"),
        ]
        srt = tmp_path / "right.srt"
        srt.write_text(srt.read_text().replace("00,100", "03,100").replace("01,100", "04,100"))
    else:
        punctuation = stop if len(stop) == 1 else ""
        names = [_track(tmp_path, "take.mp4", "Stone soup.", "Stone" + punctuation, "Soup")]
        if stop in {"gap", "overlap"}:
            srt = tmp_path / "take.srt"
            onset = "03,101" if stop == "gap" else "02,500"
            srt.write_text(srt.read_text().replace("03,100", onset))
    result = analyze(tmp_path, names, phrases=["stone soup"])
    assert not _groups(result, "inside_joke")


def test_stage_directions_are_not_recurring_dialogue(tmp_path):
    name = _track(tmp_path, "sound.mp4", *(["[Speaking in foreign language]", "(Music)"] * 3))
    assert not _groups(analyze(tmp_path, [name], phrases=[]), "repetition")


def test_local_run_ranks_above_incidental_matches_across_files(tmp_path):
    names = [_track(tmp_path, f"{i}.mp4", "Take two.") for i in range(5)]
    names.append(_track(tmp_path, "local.mp4", "Rice cake.", "A rice cake!", "Rice cake."))
    result = analyze(tmp_path, names, phrases=[], excerpts=True, limit=1)
    assert result["groups"][0]["phrase"] == "rice cake"


def test_varied_context_wins_ties_unless_user_requested_an_order(tmp_path):
    name = _track(
        tmp_path,
        "take.mp4",
        "Hot chocolate.",
        "Hot chocolate.",
        "More hot chocolate.",
        "Mint tea.",
        "Cold mint tea.",
        "Mint tea again.",
    )
    automatic = analyze(tmp_path, [name], phrases=[], excerpts=True, limit=1)
    assert automatic["groups"][0]["phrase"] == "mint tea"
    directed = analyze(tmp_path, [name], phrases=["hot chocolate", "mint tea"], excerpts=True)
    assert [g["phrase"] for g in _groups(directed, "inside_joke")] == ["hot chocolate", "mint tea"]


@pytest.mark.parametrize("lines", [("Go", "go go"), ("Go", "go", "go")])
def test_split_query_cannot_reuse_the_same_word_twice(tmp_path, lines):
    name = _track(tmp_path, "take.mp4", *lines)
    result = analyze(tmp_path, [name], phrases=["go go"])
    assert not _groups(result, "inside_joke")


def test_restated_poll_does_not_reuse_the_same_answers(tmp_path):
    name = _track(
        tmp_path,
        "survey.mp4",
        "Who wants a refill?",
        "More tea?",
        "Show of hands.",
        "I do.",
        "Nobody?",
    )
    (vote,) = _groups(analyze(tmp_path, [name], phrases=[]), "dissent")
    assert [m["start"] for m in vote["moments"]] == [3.1, 6.1, 4.6]


def test_poll_needs_nonoverlapping_responses(tmp_path):
    name = _track(tmp_path, "cup.mp4", "Anyone want coffee?", "Nobody.", "Count me in.")
    srt = tmp_path / "cup.srt"
    srt.write_text(srt.read_text().replace("03,100", "02,100"))
    assert not _groups(analyze(tmp_path, [name], phrases=[]), "dissent")


@pytest.mark.parametrize(
    "answers", [("Nobody.", "I want a break."), ("I want a break.", "Nobody.")]
)
def test_positive_vote_is_not_another_prompt(tmp_path, answers):
    name = _track(tmp_path, "trip.mp4", "Want a break?", *answers)
    (group,) = _groups(analyze(tmp_path, [name], phrases=[], excerpts=True), "dissent")
    assert [m["excerpt"] for m in group["moments"]] == [
        "Want a break?",
        "Nobody.",
        "I want a break.",
    ]
