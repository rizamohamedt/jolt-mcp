"""Use fictional takes to exercise the optional short-clip checks."""

import json
from pathlib import Path

import pytest

from jolt import refine
from jolt.captions import _Caption


def _rows(*sentences):
    return [_Caption(1000 * i, 1000 * (i + 1), text) for i, text in enumerate(sentences)]


def _fail():
    pytest.fail("unexpected second pass")


def test_partial_poll_requires_a_full_exchange_on_screen(monkeypatch):
    first = _rows("Do you want refills?")
    screen = _rows("Anyone want refills?", "I do!")
    monkeypatch.setattr(refine.onscreen, "recover", lambda *_: screen)
    path = Path("party.mp4")
    assert refine.recover(path, 6, first, _fail) is first
    screen.append(_Caption(2000, 3000, "No one."))
    assert refine.recover(path, 6, first, _fail) == screen
    monkeypatch.setattr(refine.onscreen, "recover", lambda *_: _fail())
    assert refine.recover(path, 6, screen, _fail) is screen
    assert refine.recover(path, 61, first, _fail) is first


def test_no_vote_from_a_question_or_a_filename(monkeypatch):
    monkeypatch.setattr(refine.onscreen, "recover", lambda *_: _fail())
    cues = _rows("Flowers?", "I like roses.")
    assert refine.recover(Path("break vote.mp4"), 5, cues, _fail) is cues


def test_recover_extra_mention_only_with_matching_context_and_timing():
    first = _rows("Bring a cup.", "More mint tea?", "Some mint tea.")
    retry = _rows("Bring a cup of mint tea.", "More mint tea?", "Some mint tea.")
    assert refine.recover(None, 5, first, lambda: retry) is retry
    displaced = [_Caption(c.start + 3000, c.end + 3000, c.text) for c in retry]
    assert refine.recover(None, 8, first, lambda: displaced) is first
    loop = _rows(*["Mint tea."] * 6)
    assert refine.recover(None, 6, first, lambda: loop) is first
    assert refine.recover(None, 6, first, list) is first

    def unavailable():
        raise RuntimeError("no support for word timing")

    assert refine.recover(None, 6, first, unavailable) is first


def test_word_timing_uses_whisper_boundaries_including_zero_duration_tokens(tmp_path):
    path = tmp_path / "temp.json"
    words = [
        (0, 0, ""),
        (0, 250, " Hello"),
        (250, 250, " there,"),
        (250, 690, " again."),
        (690, 980, " Huh"),
        (1700, 1900, " Gone"),
    ]
    path.write_text(
        json.dumps(
            {
                "transcription": [
                    {"text": text, "offsets": {"from": a, "to": b}} for a, b, text in words
                ]
            }
        )
    )
    assert refine.clauses(path, 2) == [
        _Caption(0, 250, "Hello there,"),
        _Caption(250, 690, "again."),
        _Caption(690, 980, "Huh"),
        _Caption(1700, 1900, "Gone"),
    ]
    assert refine.clauses(path, 1) == []


def test_partial_subtitling_preserves_the_rest_of_the_audio(monkeypatch):
    spoken = _rows("Next stop.", "Who wants tea?", "Unclear.", "Next stop.")
    visible = [
        _Caption(1000, 1700, "Show of hands."),
        _Caption(1800, 2300, "Count me in."),
        _Caption(2400, 3000, "No one?"),
    ]
    monkeypatch.setattr(refine.onscreen, "recover", lambda *_: visible)
    assert refine.recover(None, 4, spoken, _fail) == [spoken[0], *visible, spoken[-1]]
