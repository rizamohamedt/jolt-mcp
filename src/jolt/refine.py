"""Cross-check uncertain dialogue in short clips before trusting a second pass."""

import json
import re
from collections import Counter
from pathlib import Path

from . import captions, dialogue, onscreen
from .captions import _Caption


def clauses(path: Path, duration: float) -> list[_Caption]:
    """Regroup Whisper word offsets at pauses and punctuation, without interpolating."""
    if path.is_symlink() or not path.is_file():
        return []
    with path.open("rb") as stream:
        data = stream.read(captions._MAX_INPUT + 1)
    if len(data) > captions._MAX_INPUT:
        return []
    cues = []
    words = []
    start = end = 0
    for item in json.loads(data)["transcription"]:
        text = item["text"].strip()
        if not text:
            continue
        times = item["offsets"]
        a, b = times["from"], times["to"]
        if not (type(a) is type(b) is int and end <= a <= b <= duration * 1000 + 50):
            return []
        # A word can share an offset with its neighbour. Keep it with the
        # spoken clause instead of emitting an empty or zero-length subtitle.
        if (
            words
            and end > start
            and (
                a - end > 500
                or words[-1].endswith((".", "?", "!", ",", "…", "।", "。"))
                or end - start >= 4000
            )
        ):
            cues.append(_Caption(start, end, " ".join(words)))
            words = []
        if not words:
            start = a
        words.append(text)
        end = b
    if words and end > start:
        cues.append(_Caption(start, end, " ".join(words)))
    return cues


def _lines(cues, duration):
    return [line for cue in cues if (line := dialogue._line("", cue, duration))]


def _has_vote(lines):
    return any(kind == "dissent" for kind, _ in dialogue._links(lines))


def _runs(lines):
    return {
        phrase: moments
        for _, moments, phrase in dialogue._echoes(lines, [])
        if " " in phrase and len(moments) >= 2
    }


def _covers(before, after):
    """Every earlier mention must overlap a distinct new one in source order."""
    candidates = iter(after)
    return all(
        any(a["start"] < b["end"] and b["start"] < a["end"] for b in candidates) for a in before
    )


def _consistent(before, after):
    # An alternate decode can invent a fluent loop over unintelligible audio.
    # Require most of the original words, in both directions, counting duplicates.
    def tokens(lines):
        return Counter(word for line in lines for word in line.text.split())

    left, right = tokens(before), tokens(after)
    return (left & right).total() >= 0.7 * max(left.total(), right.total())


def recover(path, duration, cues, retry):
    """Return a better supported track, or the original unmodified cues."""
    if duration > 60 or len(cues) > 500:
        return cues
    lines = _lines(cues, duration)
    if _has_vote(lines):
        return cues
    if any("poll" in line.tags or re.search(r"\bbreak\b", line.text) for line in lines):
        visible = onscreen.recover(path, duration)
        if _has_vote(_lines(visible, duration)):
            # Burned-in subtitles can cover only the exchange. Retain
            # whole speech cues outside that window, never both versions.
            before = [c for c in cues if c.end <= visible[0].start]
            after = [c for c in cues if c.start >= visible[-1].end]
            return before + visible + after

    runs = _runs(lines)
    if not runs:
        return cues
    try:
        alternative = retry()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError):
        # A missing or incompatible optional word-timing output must not
        # invalidate the initial, already checked transcript.
        return cues
    other = _lines(alternative, duration)
    if not _consistent(lines, other):
        return cues
    for phrase, moments in _runs(other).items():
        previous = runs.get(phrase)
        if previous and len(moments) > len(previous) and _covers(previous, moments):
            return alternative
    return cues
