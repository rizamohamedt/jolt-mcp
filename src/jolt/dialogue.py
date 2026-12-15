"""Find reviewable comic patterns in timed dialogue without returning a transcript.

A moment always uses complete subtitle cues. Pairing two different recordings is an
editorial suggestion, never evidence of who said what in the same conversation.
"""

import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby, zip_longest
from pathlib import Path

from .captions import _MAX_INPUT, MAX_RENDER_CHARS, _parse, _track
from .model import source
from .semantic import _visible, _vocabulary, _words

# Put the most specific links first, then interleave kinds for a varied shortlist.
_REASONS = {
    "inside_joke": "A requested phrase occurs more than once.",
    "interruption": "A sign-off pairs with an interruption.",
    "dissent": "A poll, an apparent consensus and a dissenting reply.",
    "hot_mic": "An editing or privacy promise pairs with a live recording.",
    "reversal": "A confident claim pairs with a setback.",
    "repetition": "Repeated wording suggests a running count or callback.",
    "metaphor": "The line suggests a visual for a speed or time limit.",
    "reaction": "A captioned reaction follows a line.",
    "exchange": "A question has a nearby possible answer.",
}

# Normalize common Romanized variants for matching only. Preserve subtitle
# spelling, punctuation and code switches in any explicitly requested excerpts.
_VARIANTS = {
    "nhi": "nahi",
    "nahin": "nahi",
    "nahee": "nahi",
    "nahiin": "nahi",
    "mujhey": "mujhe",
    "muje": "mujhe",
    "meko": "mujhe",
    "mereko": "mujhe",
    "merko": "mujhe",
    "chaahiye": "chahiye",
    "chahie": "chahiye",
    "chaiye": "chahiye",
    "toh": "to",
    "sawaal": "sawal",
    "haanji": "haan",
    "han": "haan",
    "poochna": "puchna",
    "pooch": "puch",
    "hogaya": "ho gaya",
    "jayega": "jaayega",
    "khatm": "khatam",
    "haath": "hath",
    "achha": "accha",
}


def _normalize(text):
    # Keep 2.5 mph from being interpreted as 5 mph. Only explicit integer
    # speeds get a numeric dial, all others keep the generic meter.
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(?<=\d)[.,](?=\d)", "point", text)
    tokens = _words(re.sub(r"(?<=\d)(?=mph|km)", " ", text, flags=re.IGNORECASE))
    return " ".join(_VARIANTS.get(t, t) for t in tokens).replace("mere ko ", "mujhe ")


def _pattern(expr):
    return re.compile(rf"\b(?:{expr})\b")


_PATTERNS = {
    "dismiss": _pattern(
        r"free time|day off|you (?:re|are) free|you can go|let you go|class dismissed|"
        r"that s (?:all|it) for today|we (?:re|are) done|call it a day|see you (?:all|tomorrow|next)|"
        r"(?:class|meeting|aaj ke liye) khatam|chh?utti|jaa? sakte ho|bas itna hi"
    ),
    "interrupt": _pattern(
        r"(?:a|another|one|quick|last|more) question|one (?:more|last) thing|^wait|hold on|"
        r"just a second|before you go|ek (?:minute|second|sawal|baat)|ruko|puchna (?:tha|hai)"
    ),
    "confident": _pattern(
        r"(?<!don t )(?<!do not )trust me|i promise|guaranteed|definitely|can t fail|nothing can go wrong|"
        r"no problem|(?:is|be|s) (?:so )?(?:easy|fine|fun)|i (?:got|ve got) this|"
        r"it (?:will|ll) work|pakka|tension mat lo|ho jaayega|aasaan hai"
    ),
    "setback": _pattern(
        r"oops|uh oh|oh no|never mind|spoke too soon|broke|failed|wrong|mistake|"
        r"(?:didn t|did not|doesn t|won t|can t) work|we have a problem|it crashed|"
        r"gaya kaam se|nahi (?:hua|hoga|chala)|galat|gadbad"
    ),
    "omit": _pattern(
        r"(?:edit|cut|bleep) (?:it |that |this |them )?out|(?:delete|remove) (?:it|this|that)|"
        r"off the record|don t record|record mat|edit kar|kaat dena|hata dena"
    ),
    "live": _pattern(
        r"(?:mic|microphone) (?:(?:is|was|s|still|on|bhi) ){0,3}(?:on|live|unmuted)|"
        r"(?:still|we re|we are|already) recording|caught on (?:tape|camera)|"
        r"(?:record|recording) (?:ho|chal|on)|mic khula"
    ),
    "poll": _pattern(
        r"who wants|anyone (?:want|in)|do you (?:all )?want|raise (?:a|your) hand|"
        r"show of hands|kis(?: kis)? ko|kisko|hath utha(?:o|a?ye)|^(?:you )?want a break"
    ),
    "consensus": _pattern(
        r"no one|nobody|everyone agrees|unanimous|kisi ko nahi|koi nahi|sab raazi"
    ),
    "minority": _pattern(
        r"i (?:do|would|want|disagree|object|vote)(?! not)|yes please|count me in|except me|"
        r"mujhe (?:to |bhi )?(?!nahi )(?:\w+ )?chahiye|main (?:bhi|hoon)|meri taraf se"
    ),
    "response": _pattern(r"^(?:yes|no|actually|maybe|because|it s|of course|haan|nahi|kyunki|ji)"),
    "react": _pattern(
        r"^(?:(?:audience|crowd|everyone|all|people) )?(?:laughs?|laughing|laughter|chuckles?|"
        r"giggles?|gasps?|applause|cheering|hahaha|haha|hansi)$"
    ),
    "deadline": _pattern(
        r"deadline|(?:last|final) (?:second|minute)|due (?:at|by|tonight|tomorrow)|"
        r"time s up|aakhri (?:minute|second)|samay khatam"
    ),
}
_NUMBERS = ("a", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_SPEED = _pattern(
    rf"(?:(\d{{1,6}}|(?:{'|'.join(_NUMBERS)}) (?:hundred|thousand)) )?"
    r"(mph|miles? (?:an|per) hour|km ?h|kmph|(?:kilomet(?:er|re)s?|km) (?:an|per) hour)"
)


@dataclass(slots=True)
class _Line:
    file: str
    start: float
    end: float
    text: str
    tags: set[str]
    excerpt: str

    def moment(self, beat):
        data = {"file": self.file, "start": self.start, "end": self.end, "beat": beat}
        if self.excerpt:
            data["excerpt"] = self.excerpt
        return data


def _metaphor(line):
    if match := _SPEED.search(line.text):
        number, unit = match.groups()
        m = line.moment("payoff")
        m.update(motif="speed", unit="mph" if unit.startswith("m") else "km/h")
        if number:
            if number.isdigit():
                if not int(number):
                    return None
                m["value"] = int(number)
            else:
                digit, scale = number.split()
                factor = _NUMBERS.index(digit) or 1
                m["value"] = factor * (1000 if scale == "thousand" else 100)
        return m
    if "deadline" in line.tags:
        return dict(line.moment("payoff"), motif="deadline")


def _line(name, cue, duration, excerpts=False):
    visible = _visible(cue.text)
    text = _normalize(visible)
    if not text:
        return None
    tags = {tag for tag, pattern in _PATTERNS.items() if pattern.search(text)}
    if "nothing can go wrong" in text or "nothing went wrong" in text:
        tags.discard("setback")
    if "?" in visible or "？" in visible or text.startswith(("kya ", "kyun ", "kaise ")):
        tags.add("question")
    if visible.rstrip("’”'\"").endswith((".", "!", "?", "。", "！", "？", "।", "…")):
        tags.add("terminal")
    if re.fullmatch(r"\([^()]*\)|\[[^\[\]]*\]|♪.*♪", visible):
        tags.add("sound")
    return _Line(
        name,
        cue.start / 1000,
        min(cue.end / 1000, duration),
        text,
        tags,
        visible[:160] if excerpts else "",
    )


def _read(root, files, durations, excerpts, tracks):
    remaining = _MAX_INPUT
    cue_budget, word_budget = 100_000, 300_000
    seen, missing, skipped, lines = set(), [], [], []
    for name in files:
        video = source(root, name)
        if name in tracks:
            data = tracks[name]
        else:
            side = video.with_suffix(".srt")
            if side.is_symlink() or not side.is_file():
                missing.append(name)
                continue
            if side in seen:
                skipped.append({"file": name, "reason": "Duplicate subtitle track"})
                continue
            seen.add(side)
            path = _track(root, side.relative_to(root).as_posix())
            try:
                with path.open("rb") as stream:
                    data = stream.read(remaining + 1)
            except OSError:
                skipped.append({"file": name, "reason": "Could not read subtitle track"})
                continue
        remaining -= len(data)
        cue_budget -= data.count(b"-->")
        if remaining < 0 or cue_budget < 0:
            raise ValueError("Use at most 16 MiB and 100,000 subtitle cues per batch")
        try:
            cues = _parse(data)
        except ValueError:
            skipped.append({"file": name, "reason": "Could not parse UTF-8 SRT"})
            continue
        if any(len(c.text) > MAX_RENDER_CHARS for c in cues):
            skipped.append(
                {"file": name, "reason": "Shorten subtitle cues to 8192 characters or fewer"}
            )
            continue
        duration = durations[name] if durations is not None else 43200
        rejected = 0
        for cue in cues:
            # Some transcribers round the last timestamp up to a centisecond.
            if cue.end / 1000 > duration + 0.05 + 1e-9 or cue.start / 1000 >= duration:
                rejected += 1
                continue
            line = _line(name, cue, duration, excerpts)
            if line is None:
                continue
            word_budget -= line.text.count(" ") + 1
            if word_budget < 0:
                raise ValueError("Use at most 300,000 subtitle words per batch")
            lines.append(line)
        if rejected:
            skipped.append({"file": name, "reason": f"{rejected} cues outside the recording"})
    return lines, missing, skipped


def _links(lines):
    # Index one possible payoff per recording. Prefer a nearby response, falling
    # back to another file only for distinctive pairs, never arbitrary replies.
    links = (
        ("interruption", "dismiss", "interrupt"),
        ("hot_mic", "omit", "live"),
        ("reversal", "confident", "setback"),
    )
    first = defaultdict(dict)
    for line in lines:
        for _, _, tag in links:
            if tag in line.tags:
                first[tag].setdefault(line.file, line)
    for i, line in enumerate(lines):
        if metaphor := _metaphor(line):
            yield "metaphor", [metaphor]
        nearby = [
            other
            for other in lines[i + 1 : i + 10]
            if other.file == line.file and 0 <= other.start - line.end <= 15
        ]
        setup = line.moment("setup")
        for kind, trigger, tag in links:
            if trigger not in line.tags:
                continue
            payoff = next((n for n in nearby if tag in n.tags), None)
            if payoff is None:
                payoff = next((n for f, n in first[tag].items() if f != line.file), None)
            if payoff:
                yield kind, [setup, payoff.moment("payoff")]
        if "poll" in line.tags:
            # A restated question supersedes the earlier prompt. Never use
            # the same answer for two polls or combine overlapping speakers.
            answers = []
            for other in nearby:
                if "poll" in other.tags:
                    break
                answers.append(other)
            consensus = next((n for n in answers if "consensus" in n.tags), None)
            minority = next(
                (n for n in answers if "minority" in n.tags and "consensus" not in n.tags), None
            )
            if (
                consensus
                and minority
                and (consensus.end <= minority.start or minority.end <= consensus.start)
            ):
                yield "dissent", [setup, consensus.moment("payoff"), minority.moment("reaction")]
        if i + 1 == len(lines):
            continue
        nxt = lines[i + 1]
        across = line.file != nxt.file
        if not across and not 0 <= nxt.start - line.end <= 3:
            continue
        if "react" in nxt.tags and "react" not in line.tags:
            yield "reaction", [setup, nxt.moment("reaction")]
        elif (
            "question" in line.tags
            and "question" not in nxt.tags
            and (not across or "response" in nxt.tags)
        ):
            yield "exchange", [setup, nxt.moment("payoff")]


# Use adjacent content words as anchors. Keep intervening words in the match so
# e.g. "take the train" does not match "take a train".
_FILLER = _vocabulary(
    "a an the i we you he she they them this that it is was were are be do did does to in of and "
    "or at my for from on but just with very not s t m ve ll d so if as me your can have had "
    "doesn didn won couldn don hasn isn weren wasn wouldn re haven shouldn ain aren must "
    "will would hai ho hain tha thi ke ki ka se aur ko bhi mujhe nahi haan main ek kya"
)


def _echo_key(text):
    # Keep verb forms together only in this idiom. Do not stem unrelated words
    # or rewrite the original captions used for review.
    return re.sub(r"\b(?:makes|making|made)(?= sense\b)", "make", text)


def _anchors(words, split=0):
    last = None
    for i, word in enumerate(words):
        if word not in _FILLER:
            if (
                last is not None
                and word != words[last]
                and i - last <= 3
                and (not split or last < split <= i)
            ):
                yield " ".join(words[last : i + 1])
            last = i
    if split:
        return
    # A stutter can itself be the gag, even for a filler word. Count whole
    # utterances and adjacent runs, not every "or" across a day of recordings.
    for word, run in groupby(words):
        count = sum(1 for _ in run)
        if count >= 3 or count == len(words):
            yield from [word] * count


def _hits(lines, requested):
    """Yield matched phrases and inclusive source cue indices, never word times."""
    consumed = {}
    for i, line in enumerate(lines):
        # A split query can consume the start of the next subtitle. Do not
        # count the same words again in overlapping searches for e.g. "go go".
        offsets, consumed = consumed, {}
        if "sound" in line.tags:
            continue
        text = _echo_key(line.text)
        hits = Counter(_anchors(text.split()))
        for phrase, pattern in requested.items():
            source_text = text if " " in phrase else line.text
            if phrase in source_text:
                hits[phrase] = len(pattern.findall(source_text, offsets.get(phrase, 0)))
        for phrase, count in hits.items():
            if count:
                yield phrase, i, i, count

        if i + 1 == len(lines) or "terminal" in line.tags:
            continue
        nxt = lines[i + 1]
        if (
            line.file != nxt.file
            or "sound" in nxt.tags
            or not 0 <= nxt.start - line.end <= 0.5 + 1e-9
        ):
            continue
        # Only count matches that straddle the join. Both sides will also
        # be searched individually, including any other hits on these lines.
        joined = _echo_key(line.text + " " + nxt.text)
        split = text.count(" ") + 1
        words = joined.split()
        crossing = set(_anchors(words, split))
        if requested:
            boundary = len(" ".join(words[:split]))
            for phrase, pattern in requested.items():
                if " " not in phrase or phrase not in joined:
                    continue
                for match in pattern.finditer(joined, offsets.get(phrase, 0)):
                    if match.start() < boundary < match.end():
                        crossing.add(phrase)
                        consumed[phrase] = match.end() - boundary - 1
                        break
        for phrase in sorted(crossing):
            yield phrase, i, i + 1, 1


def _echoes(lines, phrases):
    # Store one span per first sighting, expanding to a list only for repetitions.
    first, repeated = {}, defaultdict(list)
    labels = {_echo_key(p): p for p in phrases}
    requested = {p: _pattern(re.escape(p)) for p in labels}
    for phrase, i, j, count in _hits(lines, requested):
        event = (i, j, count)
        if phrase not in first:
            first[phrase] = event
            if count == 1:
                continue
        events = repeated[phrase]
        if not events and first[phrase] != event:
            events.append(first[phrase])
        if len(events) < 8:
            events.append(event)

    def rank(phrase):
        if phrase in requested:
            return 0, list(requested).index(phrase)
        # Prefer a run in one take. Break ties in favor of repeated wording
        # in different sentences over duplicates of an identical line.
        events = repeated[phrase]
        local = Counter(lines[i].file for i, _, _ in events)
        variants = {" ".join(line.text for line in lines[i : j + 1]) for i, j, _ in events}
        return 1, -max(local.values()), -len(events), -len(variants)

    # Several matching word pairs can point to the same spoken lines.
    seen = set()
    for phrase in sorted(repeated, key=rank):
        events = repeated[phrase]
        if phrase not in requested:
            if " " not in phrase and sum(n for _, _, n in events) < 3:
                continue
            # Don't propose a new catchphrase solely from cue boundaries.
            if not any(i == j for i, j, _ in events):
                continue
        spans = []
        for i, j, count in events:
            if spans and spans[-1][1] == i:
                # Two mentions share a subtitle. Protect the whole span once.
                i, _, previous = spans.pop()
                count += previous
            spans.append((i, j, count))
        key = tuple((i, j) for i, j, _ in spans)
        if key in seen:
            continue
        seen.add(key)
        moments = []
        total = 0
        for i, j, count in spans:
            total += count
            moment = lines[i].moment("callback" if moments else "setup")
            moment.update(count=total, end=lines[j].end)
            if i != j and lines[i].excerpt:
                moment["excerpt"] = " ".join(line.excerpt for line in lines[i : j + 1])[:160]
            moments.append(moment)
        kind = "inside_joke" if phrase in requested else "repetition"
        yield kind, moments, labels.get(phrase, phrase)


def analyze(
    root: Path,
    files: list[str],
    *,
    phrases: list[str],
    excerpts: bool = False,
    limit: int = 24,
    durations: dict[str, float] | None = None,
    tracks: dict[str, bytes] | None = None,
) -> dict:
    """Suggest context using subtitle order, cue timing and explicit language patterns."""
    if (
        not isinstance(files, list)
        or not 1 <= len(files) <= 64
        or any(not isinstance(f, str) or not f for f in files)
    ):
        raise ValueError("Choose 1 to 64 videos")
    if type(excerpts) is not bool or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Use a boolean for excerpts and a limit between 1 and 100")
    if (
        not isinstance(phrases, list)
        or len(phrases) > 16
        or any(not isinstance(p, str) or len(p) > 128 or not _normalize(p) for p in phrases)
    ):
        raise ValueError("Choose up to 16 phrases containing words, each up to 128 characters")
    lines, missing, skipped = _read(
        root.resolve(strict=True), files, durations, excerpts, tracks or {}
    )
    buckets = {kind: [] for kind in _REASONS}
    for kind, moments in _links(lines):
        if len(buckets[kind]) < limit:
            buckets[kind].append({"kind": kind, "reason": _REASONS[kind], "moments": moments})
    for kind, moments, phrase in _echoes(lines, [_normalize(p) for p in phrases]):
        if len(buckets[kind]) < limit:
            group = {"kind": kind, "reason": _REASONS[kind], "moments": moments}
            if excerpts:
                group["phrase"] = phrase[:64]
            buckets[kind].append(group)
        if kind == "repetition" and len(buckets[kind]) == limit:
            break
    groups = [group for row in zip_longest(*buckets.values()) for group in row if group]
    return {"groups": groups[:limit], "cues": len(lines), "missing": missing, "skipped": skipped}
