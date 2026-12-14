"""Rank local caption passages by phrase, term relevance and explicit reaction cues."""

import html
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .captions import _MAX_INPUT, _parse, _track
from .model import source


def _vocabulary(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Ignore filler for scoring, but keep every word for ordered phrase matching.
_FILLER = _vocabulary(
    "a an the of to is at and or in on for about me show find clip clips scenes moments"
)
_LAUGHS = _vocabulary(
    "funny funniest comedy comic hilarious humor humour joke jokes laugh laughs laughed laughing "
    "laughter chuckle chuckles chuckling giggle giggles giggling haha hahaha lol"
)
_INTROS = _vocabulary("intro intros introduction introductions introduce introducing")
_REACTIONS = _vocabulary(
    "reaction reactions gasp gasps gasping applause clapping cheering cheers shocked surprise"
)
_COMIC = _vocabulary("oops blooper bloopers punchline awkward fail fails prank")
_INTRO_PHRASES = (" my name is ", " hello everyone ", " hi i m ", " hi i am ", " welcome to ")
_TAGS = re.compile(r"<[/!?a-zA-Z][^<>\n]{0,200}>|\{\\[^{}]{1,100}\}")
_TOKEN = re.compile(r"[^\W_]+")


def _words(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def _visible(text: str) -> str:
    return " ".join(html.unescape(_TAGS.sub("", text)).split())


def _family(word: str) -> str:
    if word in _LAUGHS:
        return "laugh"
    if word in _INTROS:
        return "intro"
    if word in _REACTIONS:
        return "reaction"
    return word


@dataclass(slots=True)
class _Line:
    start: int
    end: int
    size: int
    phrase: str
    terms: dict[str, float]
    excerpt: str


def _line(caption, wanted, excerpts):
    visible = _visible(caption.text)
    words = _words(visible)
    phrase = " " + " ".join(words) + " "
    terms = {}
    for word in words:
        key = _family(word)
        if key in wanted:
            # Repeated mentions of an alias must not overwhelm literal matches.
            if word in wanted[key]:
                terms[key] = int(terms.get(key, 0)) + 1
            else:
                terms.setdefault(key, 0.8)
        elif "laugh" in wanted and (word in _COMIC or re.fullmatch(r"(?:ha){2,}", word)):
            terms.setdefault("laugh", 0.55)
        if "reaction" in wanted and word in _LAUGHS:
            terms.setdefault("reaction", 0.55)
    if "intro" in wanted and any(p in phrase for p in _INTRO_PHRASES):
        terms.setdefault("intro", 0.8)
    return _Line(
        caption.start, caption.end, len(words), phrase, terms, visible[:161] if excerpts else ""
    )


def _read(root, tracks, wanted, excerpts):
    # Document frequency is per original subtitle, never per overlapping search window.
    remaining = _MAX_INPUT
    remaining_cues = 200_000
    frequencies = Counter()
    files = {}
    seen = set()
    total = size = 0
    for name, subtitle in tracks.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Expected a relative video filename")
        path = source(root, name)
        if path in seen:
            raise ValueError("Provide only one subtitle track per video")
        seen.add(path)
        with _track(root, subtitle).open("rb") as stream:
            data = stream.read(remaining + 1)
        remaining -= len(data)
        if remaining < 0:
            raise ValueError("Combined subtitle inputs exceed 16 MiB")
        remaining_cues -= data.count(b"-->")
        if remaining_cues < 0:
            raise ValueError("Provide at most 200,000 subtitle cues")
        lines = []
        for caption in _parse(data):
            if len(caption.text) > 65536:
                raise ValueError("A single subtitle exceeds 65,536 characters")
            if caption.end >= 10**15:
                raise ValueError("Subtitle timestamp out of range")
            line = _line(caption, wanted, excerpts)
            lines.append(line)
            frequencies.update(line.terms.keys())
            total += 1
            size += line.size
        files[Path(name).as_posix()] = lines
    weights = {
        key: math.log1p((total - frequencies[key] + 0.5) / (frequencies[key] + 0.5))
        for key in wanted
    }
    return files, weights, max(1, size / total)


def _rank(terms, weights, norm, length, average, exact, extra):
    # BM25 with k1=1.2 and b=0.6. Divide each term by its asymptotic maximum,
    # then combine with breadth so a repeated word cannot outvote a phrase.
    k = 1.2 * (0.4 + 0.6 * length / average)
    bm = sum(weights[t] * f / (k + f) for t, f in terms.items()) / norm
    breadth = sum(min(f, 1) for f in terms.values()) / len(weights)
    return (0.48 * breadth + 0.32 * bm + 0.20 * exact) / (1 + 0.025 * extra)


def _passages(lines, phrase, weights, average):
    norm = sum(weights.values())
    first_token = " " + phrase.split()[0] + " "
    for i, line in enumerate(lines):
        if not line.terms and first_token not in line.phrase:
            continue
        end = line.end
        pause = 0
        text = ""
        size = 0
        terms = {}
        best = None
        for j in range(i, min(i + 4, len(lines))):
            current = lines[j]
            end = max(end, current.end)
            if j > i:
                gap = current.start - lines[j - 1].end
                if gap > 1500 or end - line.start > 15000:
                    break
                pause = max(pause, gap)
            text += current.phrase[1:] if text else current.phrase
            size += current.size
            old = len(terms)
            for key, freq in current.terms.items():
                prev = terms.get(key, 0)
                terms[key] = prev + freq if min(prev, freq) >= 1 else max(prev, freq)
            # A phrase has to begin in the first cue. Otherwise an unrelated
            # preceding cue could claim a phrase found only in the next one.
            exact = pause <= 750 and 0 <= text.find(phrase) < len(line.phrase) - 1
            if not terms or (not exact and (not line.terms or old == len(terms))):
                continue
            score = _rank(terms, weights, norm, size, average, exact, j - i)
            if exact:
                reason = "phrase across subtitles" if j > i else "exact match"
            elif any(f < 1 for f in terms.values()):
                reason = "related terms or reaction cues"
            else:
                reason = "keyword match"
            if best is None or score > best[0]:
                best = (score, line.start, end, i, j, reason)
            if exact:
                break
        if best:
            yield best


def search(
    root: Path, tracks: dict[str, str], query: str, count: int = 30, excerpts: bool = False
) -> list[dict]:
    """Find nearby caption matches. Scores rank text relevance only."""
    if not isinstance(tracks, dict) or not 1 <= len(tracks) <= 120:
        raise ValueError("Provide 1 to 120 video-to-SRT mappings")
    if type(count) is not int or not 1 <= count <= 100:
        raise ValueError("Count must be between 1 and 100")
    if type(excerpts) is not bool:
        raise ValueError("Set excerpts to true or false")
    if not isinstance(query, str) or not 1 <= len(query) <= 256 or not (words := _words(query)):
        raise ValueError("Use a query containing words or numbers, up to 256 characters")
    wanted = {}
    for word in [w for w in words if w not in _FILLER] or words:
        wanted.setdefault(_family(word), set()).add(word)
    phrase = " " + " ".join(words) + " "
    files, weights, average = _read(root.resolve(strict=True), tracks, wanted, excerpts)
    # Select the strongest hit first and remove overlaps and nearby echoes
    # only within the same recording. Store offsets, never joined transcript bodies.
    hits = []
    for name, lines in files.items():
        for score, start, end, i, j, reason in _passages(lines, phrase, weights, average):
            hits.append((-score, name, start, end, i, j, reason))
    hits.sort()
    taken = {}
    results = []
    for negative, name, start, end, i, j, reason in hits:
        used = taken.setdefault(name, [])
        if any(start < b + 1500 and end > a - 1500 for a, b in used):
            continue
        used.append((start, end))
        item = {
            "file": name,
            "start": start / 1000,
            "end": end / 1000,
            "time": (start + end) / 2000,
            "score": round(-negative, 6),
            "reason": reason,
        }
        if excerpts:
            text = " ".join(c.excerpt for c in files[name][i : j + 1] if c.excerpt)
            item["excerpt"] = text[:159].rstrip() + "…" if len(text) > 160 else text
        results.append(item)
        if len(results) == count:
            break
    return results
