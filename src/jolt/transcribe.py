"""Optional local speech recognition for videos missing a source SRT."""

import os
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from . import captions, engine, reel, refine
from .model import source

_MAX_SECONDS = 2 * 3600
_BATCH_SECONDS = 4 * 3600


def _local(root: Path, name: str) -> Path:
    """Reject links in the folder as well as the final filename."""
    path = Path(name)
    if path.anchor or ".." in path.parts or re.search(r"[:\x00-\x1f]", name):
        raise ValueError("Use a relative local media path")
    current = root
    for part in path.parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Choose a path without symbolic links")
    return current


def _command(language: str, *, words=False) -> list[str]:
    if not re.fullmatch(r"auto|[a-z]{2,3}", language):
        raise ValueError("Use auto or a lowercase Whisper language code such as en")
    model = Path(os.environ.get("JOLT_WHISPER_MODEL", ""))
    if not model.is_absolute() or not model.is_file():
        raise RuntimeError("Set JOLT_WHISPER_MODEL to an absolute path to a local GGML model")
    tool = shutil.which("whisper-cli")
    if not tool:
        raise RuntimeError("Install whisper.cpp and put whisper-cli on PATH")
    base = [tool, "-m", str(model), "-l", language, "-sow"]
    if words:
        # A narrower beam can preserve repeats collapsed by the first decode.
        return [*base, "-bs", "3", "-ml", "1", "-oj"]
    return [*base, "-osrt", "-ml", "44"]


def _recognize(command, audio, seconds):
    # whisper-cli appends .srt to each WAV path. Its console output includes speech.
    try:
        subprocess.run(
            [*command, *map(str, audio)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=120 + 2 * seconds,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError("Local transcription exceeded the time limit") from None
    except (subprocess.CalledProcessError, OSError):
        raise RuntimeError("Could not run whisper-cli. Check the model and language.") from None


def _extract(path, duration, wav):
    engine._run(
        "ffmpeg",
        [
            *engine._input(path),
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-af",
            "aresample=16000:async=1:first_pts=0",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-t",
            str(duration),
            str(wav),
        ],
    )


def _fit(cues, duration):
    # Whisper may pad its last segment to the next whole second. Only touch
    # generated tracks, and never shift a line that starts beyond the picture.
    end = round(duration * 1000)
    if all(c.end <= end for c in cues):
        return cues
    return [captions._Caption(c.start, min(c.end, end), c.text) for c in cues if c.start < end]


def _encode(cues):
    data = "".join(
        f"{i}\n{captions._stamp(cue.start)} --> {captions._stamp(cue.end)}\n{cue.text}\n\n"
        for i, cue in enumerate(cues, 1)
    ).encode()
    if len(data) > captions._MAX_INPUT or captions._parse(data) != cues:
        raise ValueError("Could not verify generated subtitles")
    return data


def _prepare(path, duration, wav, language):
    def retry():
        _recognize(_command(language, words=True), [wav], duration)
        return refine.clauses(wav.with_suffix(".wav.json"), duration)

    srt = wav.with_suffix(".wav.srt")
    if srt.is_symlink() or not srt.is_file():
        raise ValueError("No subtitles returned. Check the model and language.")
    with srt.open("rb") as stream:
        data = stream.read(captions._MAX_INPUT + 1)
    if not data.strip():
        raise ValueError("No speech detected")
    if len(data) > captions._MAX_INPUT or data.count(b"-->") > 200_000:
        raise ValueError("Generated subtitles exceed the caption search limits")
    cues = captions._parse(data)
    if any(len(cue.text) > 65536 for cue in cues):
        raise ValueError("Generated subtitle too long for search")
    original = cues
    cues = _fit(original, duration)
    if not cues:
        raise ValueError("No speech within the recording")
    recovered = _fit(refine.recover(path, duration, cues, retry), duration)
    if (
        recovered
        and recovered is not cues
        and all(len(c.text) <= captions.MAX_RENDER_CHARS for c in recovered)
    ):
        try:
            data = _encode(recovered)
        except ValueError:
            pass  # Keep the valid speech track if an optional refinement failed.
        else:
            srt.write_bytes(data)
            return srt, len(recovered)
    if cues is not original:
        srt.write_bytes(_encode(cues))
    return srt, len(cues)


def _publish(root, name, duration, srt, written):
    # Recheck the source path after inference. link() also refuses a newly created target.
    dest = _local(root, name).with_suffix(".srt")
    os.link(srt, dest)
    return {
        "file": name,
        "output": dest.relative_to(root).as_posix(),
        "duration": duration,
        "written": written,
    }


def _groups(jobs):
    # Share a model load across short takes. Bound scratch PCM to two hours (~220 MiB).
    group = {}
    seconds = 0
    for name, duration in jobs.items():
        if len(group) == 8 or seconds + duration > _MAX_SECONDS:
            yield group
            group = {}
            seconds = 0
        group[name] = duration
        seconds += duration
    if group:
        yield group


def _process(root, jobs, language, skipped=None, *, temporary=None):
    # Atomic sidecar publication needs the media filesystem. Read-only scans
    # use a private system temporary directory, including for read-only drives.
    scratch = root if temporary is None else None
    remaining = captions._MAX_INPUT
    command = _command(language)
    results = []
    for group in _groups(jobs):
        with TemporaryDirectory(dir=scratch, prefix=".jolt-") as folder:
            ready = {}
            for index, (name, duration) in enumerate(group.items()):
                wav = Path(folder) / f"{index}.wav"
                try:
                    _extract(_local(root, name), duration, wav)
                except ValueError:
                    if skipped is None:
                        raise
                    skipped.append({"file": name, "reason": "Could not decode audio"})
                else:
                    ready[name] = wav
            if not ready:
                continue
            _recognize(command, ready.values(), sum(group.values()))
            for name, wav in ready.items():
                try:
                    prepared = _prepare(_local(root, name), group[name], wav, language)
                    if temporary is None:
                        results.append(_publish(root, name, group[name], *prepared))
                    else:
                        srt, _ = prepared
                        with srt.open("rb") as stream:
                            data = stream.read(remaining + 1)
                        if len(data) > remaining:
                            raise ValueError("Generated tracks exceed 16 MiB per batch")
                        temporary[name] = data
                        remaining -= len(data)
                except (ValueError, OSError) as exc:
                    if skipped is None:
                        raise
                    reason = str(exc) if isinstance(exc, ValueError) else "Could not save new SRT"
                    skipped.append({"file": name, "reason": reason})
    return results


def _skip(info):
    if not info["width"] or not info["has_audio"]:
        return "Expected a video with an audio track"
    if not 0.1 <= info["duration"] <= _MAX_SECONDS:
        return "Choose a video between 0.1 seconds and 2 hours"
    return None


def listen(root, media, skipped):
    """Fill missing short tracks for one context scan. Never install a sidecar."""
    tracks = {}
    if not os.environ.get("JOLT_WHISPER_MODEL"):
        return tracks
    jobs = {
        name: info["duration"]
        for name, info in media.items()
        if info["duration"] <= 60
        and info.get("has_audio")
        and not os.path.lexists((root / name).with_suffix(".srt"))
    }
    if jobs:
        try:
            _process(root, jobs, "auto", skipped, temporary=tracks)
        except (RuntimeError, OSError):
            # A missing model or offline helper must not hide the usable SRTs.
            failed = {row["file"] for row in skipped}
            for name in jobs:
                if name not in tracks and name not in failed:
                    skipped.append({"file": name, "reason": "Check local Whisper and FFmpeg setup"})

    return tracks


def transcribe(root: Path, file: str, language: str = "auto") -> dict:
    """Transcribe one video to a new same-stem SRT. Return no transcript text."""
    root = root.resolve(strict=True)
    path = _local(root, file)
    source(root, file)
    if os.path.lexists(path.with_suffix(".srt")):
        raise FileExistsError("Subtitle path already exists")
    name = path.relative_to(root).as_posix()
    info = engine.probe(root, name)
    if reason := _skip(info):
        raise ValueError(reason)
    return _process(root, {name: info["duration"]}, language)[0]


def transcribe_folder(root: Path, folder: str, language: str = "auto") -> dict:
    """Transcribe missing sidecars for the chosen folder's direct video children."""
    root = root.resolve(strict=True)
    _local(root, folder)
    media, skipped = reel._inventory(root, reel.Brief(folder=folder))
    scanned = len(media) + len(skipped)
    stems = Counter(Path(name).stem.casefold() for name in media)
    jobs = {}
    seconds = 0
    for name, info in media.items():
        path = root / name
        reason = _skip(info)
        if os.path.lexists(path.with_suffix(".srt")):
            reason = "Subtitle path already exists"
        if not reason and stems[path.stem.casefold()] > 1:
            reason = "Multiple videos share this subtitle path"
        if not reason and seconds + info["duration"] > _BATCH_SECONDS:
            reason = "Four-hour transcription budget reached"
        if reason:
            skipped.append({"file": name, "reason": reason})
        else:
            jobs[name] = info["duration"]
            seconds += info["duration"]
    results = _process(root, jobs, language, skipped) if jobs else []
    return {
        "scanned": scanned,
        "seconds": round(sum(row["duration"] for row in results), 3),
        "written": len(results),
        "results": results,
        "skipped": skipped,
    }
