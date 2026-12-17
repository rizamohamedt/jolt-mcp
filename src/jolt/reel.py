"""From a folder of rushes to a reviewable, source-linked rough cut."""

import math
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from . import engine, planner, scan, scene, semantic, speech
from .audit import Span
from .finish import available
from .model import FPS, Edit, Strict, source
from .repair import repair
from .style import Finish
from .suggest import _mark

OutputName = Edit.model_fields["output"].rebuild_annotation()
_VIDEO = {".mp4", ".m4v", ".webm", ".mkv", ".mov"}
_WORKERS = 3


class NoSpeechStarts(ValueError):
    """Speech-only selection found no voiced candidates in the source media."""


class Brief(Strict):
    folder: str | None = Field(
        None,
        description="One explicitly chosen folder under the media root, or . for the root. Direct children only.",
    )
    files: list[str] | None = Field(
        None,
        min_length=1,
        max_length=64,
        description="Specific local video files instead of a folder",
    )
    target_seconds: float = Field(30, ge=1, le=600)
    query: str = Field(
        "",
        max_length=256,
        description="Search local same-name SRT captions for these words or phrases",
    )
    excerpts: bool = Field(
        False,
        description="Only enable on request. Include short subtitle texts in returned candidates.",
    )
    style: Literal["clean", "playful", "troll", "cinema"] = "playful"
    visual: bool = Field(
        False,
        description="Also look for picture changes. Automatic for files without usable audio.",
    )
    speech_starts: bool = Field(
        False,
        strict=True,
        description=(
            "Pick only speech starts. Overrides visual and disables fallback to other sounds "
            "or picture changes. Leave query empty."
        ),
    )
    rapid: bool = Field(
        False,
        strict=True,
        description=(
            "Allow picks as close as 1.2 seconds apart in one recording for a quick setup "
            "and payoff. Overlapping ranges play together as one shot."
        ),
    )
    finish: Finish | None = None
    output: OutputName = "highlights.mp4"
    aspect: planner.Aspect = "16:9"
    shots: int | None = Field(None, ge=1, le=96, description="Desired maximum number of moments")

    @model_validator(mode="after")
    def exclusive(self):
        if (self.files is None) == (self.folder is None):
            raise ValueError("Choose either a folder or a list of files")
        if self.speech_starts and self.query.strip():
            raise ValueError("Choose either speech_starts or a caption query")
        return self


class ComedyBrief(Brief):
    """Scan, mix and write one finished video on an explicit request to export."""

    rapid: bool = Field(True, strict=True)
    visual: bool = True
    style: Literal["clean", "playful", "troll", "cinema"] = "troll"
    aspect: planner.Aspect = "1:1"
    finish: Finish = Field(default_factory=Finish)
    output: OutputName = "comedy.mp4"
    excerpts: Literal[False] = False


def render_folder(root: Path, brief: ComedyBrief) -> dict:
    proposal = assemble(root, brief)
    fixed = repair(
        root,
        Edit.model_validate(proposal["edit"]),
        [Span.model_validate(a) for a in proposal["anchors"]],
    )
    edit = Edit.model_validate(fixed["edit"])
    result = engine.render(root, edit)
    return {
        **result,
        "sources": proposal["sources"],
        "moments": len(proposal["candidates"]),
        "timeline": [c.model_dump(include={"file", "start", "duration"}) for c in edit.clips],
        "mix": {k: fixed[k] for k in ("added_dips", "inactive_indices", "unresolved_indices")},
        "notes": proposal["notes"],
    }


def _ordered(task, items):
    """Bound simultaneous decoders and keep source order for ties and diagnostics."""
    if len(items) <= 1:
        yield from map(task, items)
        return
    with ThreadPoolExecutor(max_workers=_WORKERS) as workers:
        yield from workers.map(task, items)


def _inventory(root, brief):
    if brief.files is not None:
        paths = brief.files
    else:
        pick = Path(brief.folder)
        if pick.is_absolute() or ".." in pick.parts or not brief.folder.strip():
            raise ValueError("Choose a relative folder")
        folder = (root / pick).resolve()
        if not folder.is_relative_to(root) or not folder.is_dir():
            raise ValueError("Folder unavailable under media root")
        paths = []
        for p in folder.iterdir():
            if (
                p.suffix.lower() in _VIDEO
                and not p.name.startswith(".")
                and not p.is_symlink()
                and p.is_file()
            ):
                paths.append(p.relative_to(root).as_posix())
                if len(paths) > 64:
                    raise ValueError("Choose up to 64 source videos per batch")
        paths.sort(key=lambda value: (value.casefold(), value))
    if not paths:
        raise ValueError("No supported videos here. Choose a folder containing the files directly.")
    seen = set()
    entries = []
    for name in paths:
        p = source(root, name)
        stat = p.stat()
        identity = stat.st_dev, stat.st_ino
        entries.append((p.relative_to(root).as_posix(), identity in seen))
        seen.add(identity)

    def inspect(entry):
        name, duplicate = entry
        if duplicate:
            return name, None, "Duplicate local file"
        try:
            info = engine.probe(root, name)
        except (ValueError, RuntimeError):
            return name, None, "Could not inspect media"
        if not info["width"] or info["duration"] < 0.1 or info["duration"] > 43200:
            return name, None, "No picture or duration outside 0.1 s to 12 h"
        return name, info, None

    found = {}
    skipped = []
    for name, info, reason in _ordered(inspect, entries):
        if reason:
            skipped.append({"file": name, "reason": reason})
        else:
            found[name] = info
    if sum(x["duration"] for x in found.values()) > 86400:
        raise ValueError("Choose a batch no longer than 24 hours")
    if not found:
        raise ValueError("No readable video between 0.1 seconds and 12 hours in this selection")
    return found, skipped


def _ranked(pool, seconds, *, rapid=False):
    """Group supporting signals per source and spread picks across recordings."""
    # Apply the same guard across modalities. Allow for floating-point subtraction
    # when two source timestamps are exactly 1.2 seconds apart.
    spacing = scan.RAPID_SECONDS - 1e-9 if rapid else max(seconds, 2)
    support = 0.75 if rapid else 2.2
    by_file = defaultdict(list)
    for hit in pool:
        by_file[hit["file"]].append(hit)
    # A caption and a nearby sound change are stronger together. The score
    # only ranks candidates in this batch and is never a probability.
    for hit in pool:
        hit["rank"] = hit["score"] + (0.92 if hit["signal"] == "captions" else 0)
        if any(
            h["signal"] != hit["signal"] and abs(h["time"] - hit["time"]) <= support
            for h in by_file[hit["file"]]
        ):
            hit["rank"] += 0.15

    counts = Counter()
    while pool:
        best = max(pool, key=lambda h: h["rank"] - 0.24 * counts[h["file"]])
        counts[best["file"]] += 1
        pool = [
            h for h in pool if h["file"] != best["file"] or abs(h["time"] - best["time"]) >= spacing
        ]
        yield {k: v for k, v in best.items() if k != "rank"}


def _select(pool, media, limit, context, budget, *, rapid=False):
    """Keep whole caption matches and return source spans even for alternatives."""
    marks, selected, alternatives = [], [], []
    omitted = 0
    for hit in _ranked(pool, context, rapid=rapid):
        name = hit["file"]
        length = media[name]["duration"]
        if hit["signal"] == "captions":
            mark = planner.Range(file=name, start=hit["start"], end=hit["end"])
        else:
            frames = min(planner._frames(length), max(3, round(context * FPS * 0.39)))
            mark = _mark(name, hit["time"], length, frames)
            hit.update(start=mark.start, end=mark.end)

        # Charge overlapping rapid picks only for the extra frames they retain.
        prior = [(i, m) for i, m in enumerate(marks) if m.file == name] if rapid else []
        try:
            shots = planner._shots(name, [*prior, (len(marks), mark)], length, 0, 0)
            need = sum(shot.minimum for shot in shots)
            if prior:
                need -= sum(s.minimum for s in planner._shots(name, prior, length, 0, 0))
        except ValueError:
            omitted += 1
            continue
        if len(marks) < limit and need <= budget:
            budget -= need
            marks.append(mark)
            selected.append(hit)
        else:
            if len(marks) < limit:
                omitted += 1
            if len(alternatives) < 6:
                alternatives.append(hit)
        if (len(marks) == limit or (budget < 3 and not rapid)) and len(alternatives) == 6:
            break
    if not marks:
        raise ValueError(
            "No whole candidate fits. Increase the time budget or mark a shorter range."
        )
    return marks, selected, alternatives, omitted


def assemble(root: Path, brief: Brief) -> dict:
    """Return an editable proposal. All candidate times refer to source media."""
    root = root.resolve(strict=True)
    if (root / brief.output).exists() or (root / brief.output).is_symlink():
        raise ValueError("Choose a new output filename")
    seconds = available(brief.target_seconds, brief.finish)
    media, skipped = _inventory(root, brief)
    limit = min(
        brief.shots or max(1, round(seconds / 6)),
        96,
        max(1, math.floor(seconds)),
    )
    context = min(12, seconds / limit)
    scan_options = {"rapid": True} if brief.rapid else {}
    count = min(100, max(9 if brief.speech_starts else 8, limit * 2))

    def scan_recording(name):
        # Finish one decoder before starting the next for the same recording.
        info = media[name]
        if brief.speech_starts:
            if not info["has_audio"]:
                return name, [], [f"No audio track in {name}."]
            starts = speech.scan(root, name, count, rapid=brief.rapid)
            return name, [dict(a, file=name, signal="speech") for a in starts], []
        warnings = []
        try:
            audio = scan.scan(root, name, count, **scan_options) if info["has_audio"] else []
        except (ValueError, RuntimeError):
            audio = []
            warnings.append(f"Audio scan unavailable for {name}.")
        hits = [dict(a, file=name, signal="audio") for a in audio]
        if brief.visual or not audio:
            try:
                hits.extend(
                    dict(a, file=name, signal="picture")
                    for a in scene.changes(root, name, min(100, max(6, limit)), **scan_options)
                )
            except (ValueError, RuntimeError):
                warnings.append(f"Picture scan unavailable for {name}.")
        return name, hits, warnings

    pool = []
    notes = []
    tracks = {}
    for name, hits, warnings in _ordered(scan_recording, media):
        side = (root / name).with_suffix(".srt")
        if side.is_file() and not side.is_symlink():
            tracks[name] = side.relative_to(root).as_posix()
        pool.extend(hits)
        notes.extend(warnings)
    if brief.query.strip():
        if tracks:
            try:
                hits = semantic.search(
                    root, tracks, brief.query.strip(), count=100, excerpts=brief.excerpts
                )
            except ValueError as exc:
                notes.append(f"Caption search unavailable. {exc}")
                hits = []
            good = [h for h in hits if 0 <= h["start"] < h["end"] <= media[h["file"]]["duration"]]
            pool.extend(dict(a, signal="captions") for a in good)
            if not good:
                notes.append(
                    "No usable caption match. Other picks are based on audio or picture changes only."
                )
        else:
            notes.append("No matching SRT files. The words in the brief could not be searched.")
    if not pool:
        if brief.speech_starts:
            raise NoSpeechStarts(
                "No speech starts found. Choose a video with audible speech or disable speech_starts."
            )
        raise ValueError(
            "No distinct moments found. Mark ranges manually or supply matching SRT files and a search query."
        )
    marks, selected, alternatives, omitted = _select(
        pool, media, limit, context, planner._frames(seconds), rapid=brief.rapid
    )
    if omitted:
        notes.append(f"Skipped {omitted} suggested moments that could not fit in full.")
    request = planner.Request(
        ranges=marks,
        target_seconds=brief.target_seconds,
        style=brief.style,
        output=brief.output,
        aspect=brief.aspect,
        finish=brief.finish,
        setup=min(6, context * 0.55),
        reaction=min(4, context * 0.35),
    )

    return {
        **planner.plan(root, request),
        "request": request.model_dump(mode="json"),
        "candidates": selected,
        "alternatives": alternatives,
        "sources": {
            "scanned": len(media),
            "seconds": round(sum(x["duration"] for x in media.values()), 3),
            "with_subtitles": len(tracks),
            "skipped": skipped,
        },
        "notes": notes,
        "requires_review": True,
        "note": (
            "Review the source times. Speech starts are estimates. Scores do not measure humour or quality."
            if brief.speech_starts
            else "Review the source times. Audio contrast, picture changes and text matches are suggestions. Scores do not measure humour or quality."
        ),
    }
