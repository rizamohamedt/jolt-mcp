"""Direct a story in source time and attach its visual reveals on the final clock."""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from . import planner
from .audit import Span
from .context import ContextQuery, Group, find_context, select_groups
from .model import DURATIONS, FPS, Cue, Edit, Strict
from .reel import OutputName
from .remix import RemixBeat, apply_remix, remix_seconds
from .style import Finish, Overlay


class Callback(Strict):
    """Bring back an earlier group, then let the audience hear the rest."""

    group: int = Field(0, ge=0, lt=24, strict=True, description="Zero-based index in groups")
    continuation: list[planner.Range] = Field(default_factory=list, max_length=8)
    zoom: float = Field(1.18, ge=1, le=3)


class Story(Strict):
    """Supply groups in story order OR select a batch to find groups automatically."""

    groups: list[Group] | None = Field(None, min_length=1, max_length=24)
    selection: ContextQuery | None = None
    target_seconds: float = Field(30, ge=0.1, le=600)
    callback: Callback | None = None
    outro: list[RemixBeat] = Field(
        default_factory=list,
        max_length=48,
        description="Directed phrase remix. Use range_index from the draft's anchors.",
    )
    setup: float = Field(0.12, ge=0, le=10, description="Maximum lead-in before each group")
    reaction: float = Field(0.32, ge=0, le=10, description="Maximum tail after each group")
    finish: Finish = Field(default_factory=Finish)
    style: Literal["clean", "playful", "troll", "cinema"] = "troll"
    aspect: planner.Aspect = "1:1"
    output: OutputName = "story.mp4"

    @model_validator(mode="after")
    def check_story(self):
        if (self.groups is None) == (self.selection is None):
            raise ValueError("Provide groups or a selection, never both")
        if self.outro and self.finish.remix:
            raise ValueError("Choose directed outro beats or finish.remix")
        if self.selection and (self.callback or self.outro):
            raise ValueError("Direct a callback or outro on the returned story with fixed groups")
        if self.callback and self.callback.group >= len(self.groups):
            raise ValueError("Callback needs an existing group")
        return self


def _cut_list(groups, callback):
    """Map groups to consecutive ranges, including each explicit return visit."""
    ranges, joins, starts = [], set(), []
    for group in groups:
        base = len(ranges)
        starts.append(base)
        for i, moment in enumerate(group.moments):
            cut = moment.cut()
            if group.kind != "custom" and cut.beat == "auto":
                cut.beat = "setup" if i == 0 else "payoff"
            ranges.append(cut)
        if group.kind == "dissent" and group.replay_vote:
            # Revisit the original vote. No synthetic voice or new caption.
            vote = ranges[-1].model_copy(update={"replay": True, "beat": "callback"})
            ranges.append(vote)
        joins.update(range(base, len(ranges) - 1))
    if callback:
        base = len(ranges)
        for m in groups[callback.group].moments:
            ranges.append(
                m.cut().model_copy(
                    update={
                        "zoom": callback.zoom,
                        "beat": "callback",
                        "replay": True,
                    }
                )
            )
        ranges.extend(callback.continuation)
        joins.update(range(base, len(ranges) - 1))
    if len(ranges) > 120:
        raise ValueError("Use at most 120 moments including replays and callbacks")
    return ranges, joins, starts


def _direct(group, anchors, marks, layers, cues, sound):
    """Reveal the punchline when its source line starts, after all trimming."""

    def add(kind, i, j=None, *, text="", **kw):
        start = anchors[i]["start"]
        end = anchors[i if j is None else j]["end"]
        layers.append(Overlay(kind=kind, at=start, duration=end - start, text=text, **kw))

    def sting(i, name):
        if sound and marks[i].accent is None:
            # Soft punctuation under the response. Timed and ducked on the final mix.
            cues.append(
                Cue(
                    sound=name,
                    at=anchors[i]["start"],
                    duration=min(DURATIONS[name], 0.35, anchors[i]["end"] - anchors[i]["start"]),
                    gain_db=-22,
                )
            )

    if not group.graphics:
        return
    kind = group.kind
    if kind in {"interruption", "hot_mic"}:
        stopped = anchors[1]["start"] - anchors[0]["start"]
        add(
            "stopwatch" if kind == "interruption" else "recording",
            0,
            1,
            text=group.title,
            reveal=stopped,
        )
        if kind == "interruption":
            add("freeze", 1)
        sting(1, "scratch" if kind == "interruption" else "shutter")
    elif kind == "dissent":
        # Claim and exception stay in the supplied story order. The cinema
        # card takes the tail of the reply only when it has time to read.
        reveal = anchors[2]["start"]
        # The source may start partway through a frame. Hold the insert
        # until the actual replay reveal, covering any subframe lead-in.
        end = anchors[3]["start"] if group.replay_vote else anchors[2]["end"]
        start = anchors[0]["start"]
        split = end
        if group.replay_vote and end - reveal >= 0.8:
            split = reveal + (end - reveal) * 0.42
            layers.append(
                Overlay(
                    kind="interval", at=split, duration=end - split, reveal=(end - split) * 0.43
                )
            )
        layers.append(
            Overlay(
                kind="vote",
                response=anchors[1]["start"] - start,
                text=group.title or "VOTE? | YES | NO",
                at=start,
                duration=split - start,
                reveal=reveal - start,
            )
        )
        sting(2, "pop")
        if group.replay_vote:
            add("evidence", 3, text="1 VOTE FOUND")
            sting(3, "rewind")
    elif kind in {"inside_joke", "repetition"}:
        for i, m in enumerate(group.moments):
            add("tally", i, text=group.title or group.phrase, value=m.count or i + 1)
            if i:
                sting(i, "pop")
    elif kind == "metaphor":
        for i, m in enumerate(group.moments):
            if m.motif == "deadline":
                add("deadline", i, text=group.title or "DEADLINE")
            elif m.value:
                add("speedometer", i, text=m.unit or "mph", value=m.value)
            else:
                add("meter", i)
    elif kind == "reversal":
        add("freeze", 1, text=group.title)
        sting(1, "wrong")
    elif kind in {"exchange", "reaction"} and group.title:
        add("stamp", 1, text=group.title)


def _auto_outro(marks: list[planner.Range], seconds: int) -> list[RemixBeat]:
    """Use only protected words for the automatic recap and audit every beat."""
    count = seconds * 2
    indices = [i for i, m in enumerate(marks) if m.end - m.start >= 0.5 - 1e-9]
    if not indices:
        raise ValueError("A story remix needs at least one half-second dialogue range")
    # Cycle a short cast, or sample across a longer story. Close on the opener.
    selected = []
    for i in range(count - 1):
        position = i % len(indices) if len(indices) <= count else i * len(indices) // count
        selected.append(RemixBeat(range_index=indices[position]))
    return [*selected, RemixBeat(range_index=indices[0])]


def plan_story(root: Path, story: Story) -> dict:
    """Produce a reviewable, reproducible edit. No file is written."""
    root = root.resolve(strict=True)
    if (root / story.output).exists() or (root / story.output).is_symlink():
        raise ValueError("Choose a new output filename")
    seconds = story.target_seconds - remix_seconds(story.outro) - story.finish.remix
    if seconds < 0.1 - 1e-8:
        raise ValueError("Leave room for dialogue before the outro")
    analysis = {}
    if story.selection:
        report = find_context(root, story.selection)
        groups = select_groups(report, planner._frames(seconds), 120 - 2 * story.finish.remix)
        analysis = {k: report[k] for k in ("scanned", "listened", "missing", "skipped", "cues")}
        analysis["proposed"] = len(report["groups"])
        story = Story.model_validate({**story.model_dump(), "selection": None, "groups": groups})
    groups = story.groups
    marks, joins, starts = _cut_list(groups, story.callback)
    outro = _auto_outro(marks, story.finish.remix) if story.finish.remix else story.outro
    req = planner.Request(
        ranges=marks,
        target_seconds=max(0.1, seconds),
        output=story.output,
        setup=story.setup,
        reaction=story.reaction,
        finish=story.finish.model_copy(update={"remix": 0}),
        style=story.style,
        aspect=story.aspect,
    )
    result = planner.plan(root, req, joins=joins)
    anchors = result["anchors"]
    edit = Edit.model_validate(result["edit"])
    layers = list(edit.overlays or ())
    cues = list(edit.cues)
    sound = story.style != "clean"
    for group, start in zip(groups, starts, strict=True):
        if group.replay_gain_db:
            # Each story moment is a distinct shot. The fourth shot in a vote
            # is the replay. Include the gain in audits and in the waveform.
            edit.clips[start + 3].gain_db = group.replay_gain_db
        _direct(group, anchors[start:], marks[start:], layers, cues, sound)
    if story.callback:
        group = groups[story.callback.group]
        index = len(marks) - len(story.callback.continuation) - len(group.moments)
        _direct(
            group.model_copy(update={"replay_vote": False}),
            anchors[index:],
            marks[index:],
            layers,
            cues,
            sound,
        )
    edit = Edit.model_validate(
        {**edit.model_dump(), "overlays": layers or None, "cues": sorted(cues, key=lambda c: c.at)}
    )
    edit, anchors = apply_remix(edit, anchors, outro, music=sound and story.finish.music)
    for anchor in anchors:
        Span.model_validate(anchor)
    duration = edit.frames / FPS
    slack = round(story.target_seconds - duration, 9)
    return {
        "story": story.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
        "edit": edit.model_dump(mode="json", exclude_none=True),
        "anchors": anchors,
        "timeline": [
            {"kind": group.kind, "first_range": start, "at": anchors[start]["start"]}
            for start, group in zip(starts, groups, strict=True)
        ],
        "duration": duration,
        "slack_seconds": slack,
        "requires_review": True,
        "sources": analysis,
        "note": "Check source order, edit decisions and any implied dialogue across recordings before export.",
        "diagnostics": [
            f"Planned {len(groups)} groups, {len(edit.clips)} shots and {len(edit.cues)} cues.",
            *(s for s in result["diagnostics"] if s.startswith("Shot ")),
            f"Used {edit.frames} frames. Budget slack {slack:.3f} s.",
        ],
    }
