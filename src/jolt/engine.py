"""Local, frame-counted video cuts and blockwise audio processing."""

import json
import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import wavfile

from .model import FPS, RATE, Clip, Edit, source

_SAMPLES = RATE // FPS
_ACTIVITY_RMS = 0.008
_MUSIC = {"loop", "rhythm", "fill", "button"}
_PROTOCOLS = ["-protocol_whitelist", "file,pipe"]


def _run(tool, args, timeout=600):
    command = [tool, "-v", "error"]
    if tool == "ffmpeg":
        command += ["-nostdin", "-n"]
    try:
        return subprocess.run(
            command + args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        ).stdout
    except FileNotFoundError:
        raise RuntimeError(f"{tool} is required on PATH") from None
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"{tool} exceeded the time limit") from None
    except subprocess.CalledProcessError:
        raise ValueError(f"{tool} could not process the media") from None


def _input(path):
    # No playlist autodetection or remote protocols on user-controlled media.
    ext = path.suffix.lower()
    fmt = "wav" if ext == ".wav" else "matroska" if ext in {".mkv", ".webm"} else "mov"
    return [*_PROTOCOLS, "-f", fmt, "-i", str(path)]


def _inspect(path):
    raw = _run(
        "ffprobe",
        [
            "-show_entries",
            "format=duration:stream=codec_type,width,height,duration,nb_frames:stream_disposition=attached_pic",
            "-of",
            "json",
            *_input(path),
        ],
        timeout=30,
    )
    data = json.loads(raw)
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        {},
    )
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Media has no usable duration")
    return {
        "duration": duration,
        "width": video.get("width", 0),
        "height": video.get("height", 0),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }, int(video.get("nb_frames") or 0)


def _media(root, file):
    return source(root.resolve(strict=True), file, audio=Path(file).suffix.lower() == ".wav")


def probe(root: Path, file: str) -> dict:
    """Read the primary video dimensions and duration, or a WAV's audio duration."""
    return _inspect(_media(root, file))[0]


def moments(root: Path, file: str, count: int = 6) -> list[dict]:
    """Rank 200 ms RMS peaks, with three seconds between picks. Silence yields no picks."""
    if not 1 <= count <= 100:
        raise ValueError("count must be between 1 and 100")
    path = _media(root, file)
    info = _inspect(path)[0]
    if not info["has_audio"]:
        return []
    limit = 12 * 3600
    if info["duration"] > limit:
        raise ValueError("Scan a source of at most twelve hours")
    # Decode to disk so even multi-hour recordings use bounded memory.
    levels = []
    with TemporaryDirectory() as folder:
        pcm = Path(folder) / "scan.pcm"
        _run(
            "ffmpeg",
            [
                *_input(path),
                "-map",
                "0:a:0",
                "-t",
                str(limit),
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                str(pcm),
            ],
        )
        with pcm.open("rb") as f:
            while block := f.read(1600 * 2 * 256):
                audio = np.frombuffer(block, "<i2").astype(np.float32) / 32768
                audio = np.pad(audio, (0, (-len(audio)) % 1600)).reshape(-1, 1600)
                levels.extend(np.mean(audio**2, axis=1))
    if not levels:
        return []
    power = np.asarray(levels)
    peaks = []
    for _ in range(count):
        i = int(np.argmax(power))
        if power[i] < 1e-7:
            break
        peaks.append(
            {
                "time": min((2 * i + 1) / 10, info["duration"]),
                "rms_db": round(10 * math.log10(power[i]), 2),
            }
        )
        power[max(0, i - 14) : i + 15] = 0
    return peaks


def _cut(path: Path, clip: Clip, edit: Edit, dest: Path):
    w, h, z = edit.width, edit.height, clip.zoom
    # One frame count governs picture, sound and the final verification. Padding
    # accommodates the rounding at the end of low-rate sources and fractional cuts.
    filters = (
        f"tpad=stop_mode=clone:stop_duration=1,fps={FPS}:start_time=0,"
        f"crop=iw/{z}:ih/{z},"
        f"scale=w='max(2,trunc(min({w},{h}*dar)/2)*2)':h='max(2,trunc(min({h},{w}/dar)/2)*2)',"
        f"setsar=1,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:black,format=yuv420p"
    )
    _run(
        "ffmpeg",
        [
            "-ss",
            f"{clip.start:.9f}",
            *_input(path),
            "-map",
            "0:V:0",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-an",
            "-vf",
            filters,
            "-frames:v",
            str(clip.frames),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-video_track_timescale",
            "90000",
            str(dest),
        ],
    )


def _decode(path, start, samples, dest):
    _run(
        "ffmpeg",
        [
            "-ss",
            f"{start:.9f}",
            *_input(path),
            "-map",
            "0:a:0",
            "-af",
            f"aresample={RATE}:async=1:first_pts=0",
            "-ac",
            "2",
            "-t",
            str(samples / RATE),
            "-f",
            "f32le",
            str(dest),
        ],
    )


def _fade(audio, pos, length):
    """Taper just the ends, even when a layer crosses multiple processing blocks."""
    edge = min(RATE // 200, length // 2)
    if edge and (pos < edge or pos + len(audio) > length - edge):
        index = pos + np.arange(len(audio))
        gain = np.minimum(1, np.minimum(index, length - 1 - index) / edge)
        audio *= gain[:, None]


def _duck(audio, last):
    # Track 10 ms stereo levels. A fast attack and slower release protect speech
    # without following each individual syllable back up to full volume.
    hop = RATE // 100
    padded = np.pad(audio, ((0, (-len(audio)) % hop), (0, 0)))
    levels = np.sqrt(np.mean(padded.reshape(-1, hop * 2) ** 2, axis=1))
    points = [last]
    for rms in levels:
        target = max(0.25, 1 - max(0, float(rms) - _ACTIVITY_RMS) * 12)
        last += (0.6 if target < last else 0.04) * (target - last)
        points.append(last)
    return np.interp(np.arange(len(audio)), np.arange(len(points)) * hop, points), last


def _cues(edit, temp):
    wanted = {cue.sound for cue in edit.cues}
    if wanted & _MUSIC:
        from . import score

        score.generate(temp)
    from . import reactions

    if wanted & reactions.DURATIONS.keys():
        reactions.generate(temp, wanted)
    if wanted - _MUSIC - reactions.DURATIONS.keys():
        from . import foley

        foley.generate(temp)
    bank = {s: wavfile.read(temp / f"{s}.wav")[1] for s in wanted}
    layers = []
    for cue in edit.cues:
        data = bank[cue.sound]
        start = round(cue.at * RATE)
        offset = round(cue.offset * RATE)
        duration = round(cue.duration * RATE) if cue.duration else len(data) - offset
        length = min(duration, edit.frames * _SAMPLES - start)
        if length > 0:
            layers.append((start, length, offset, data, 10 ** (cue.gain_db / 20) / 32768, cue.duck))
    return layers


def _protect(cues, clock, dips):
    """Apply the strongest requested attenuation, including across block boundaries."""
    attenuation = np.zeros(len(cues), dtype=np.float32)
    for dip in dips:
        start, end = round(dip.start * RATE) - clock, round(dip.end * RATE) - clock
        attack, release = round(dip.attack * RATE), round(dip.release * RATE)
        if end + release <= 0 or start - attack >= len(cues):
            continue
        a, b = max(start, 0), min(end, len(cues))
        if b > a:
            np.maximum(attenuation[a:b], dip.depth_db, out=attenuation[a:b])
        for lo, hi, reverse in [(start - attack, start, False), (end, end + release, True)]:
            a, b = max(lo, 0), min(hi, len(cues))
            if a >= b:
                continue
            progress = (np.arange(a, b) - lo) / (hi - lo)
            if reverse:
                progress = 1 - progress
            ramp = dip.depth_db * progress**2 * (3 - 2 * progress)
            np.maximum(attenuation[a:b], ramp, out=attenuation[a:b])
    cues *= (10 ** (-attenuation / 20))[:, None]


def _audio_blocks(edit, temp, tracks, *, separate, on_foreground=None):
    """Mix one-second blocks before the master limiter.

    Audits get separate foreground and cue buses. When encoding without dips both names
    refer to the same array, preserving the render's in-place summation order.
    """
    layers = _cues(edit, temp)
    duck = 1.0
    clock = 0
    for path, length, gain_db in tracks:
        with path.open("rb") as f:
            actual = min(length, path.stat().st_size // 8)
            for pos in range(0, length, RATE):
                size = min(RATE, length - pos)
                audio = np.zeros((size, 2), dtype=np.float32)
                raw = np.frombuffer(f.read(size * 8), "<f4").reshape(-1, 2)
                if len(raw):
                    audio[: len(raw)] = raw * 10 ** (gain_db / 20)
                    _fade(audio[: len(raw)], pos, actual)
                if on_foreground is not None:
                    on_foreground(clock, audio)
                envelope, duck = _duck(audio, duck)
                bus = np.zeros_like(audio) if separate or edit.dips else audio
                for start, span, offset, data, gain, lower in layers:
                    a, b = max(start - clock, 0), min(start + span - clock, size)
                    if b <= a:
                        continue
                    skip = clock + a - start
                    idx = (np.arange(b - a) + offset + skip) % len(data)
                    effect = data[idx].astype(np.float32) * gain
                    if lower:
                        effect *= envelope[a:b, None]
                    _fade(effect, skip, span)
                    bus[a:b] += effect
                if edit.dips:
                    _protect(bus, clock, edit.dips)
                    if not separate:
                        audio += bus
                yield audio, bus
                clock += size


def _mix(edit, temp, tracks, *, on_foreground=None):
    """Stream foreground and effects in one-second blocks to a stereo PCM file."""
    dest = temp / "mix.pcm"
    with dest.open("xb") as out:
        for audio, _ in _audio_blocks(
            edit, temp, tracks, separate=False, on_foreground=on_foreground
        ):
            # A smooth, bounded knee leaves typical speech levels unchanged.
            hot = np.abs(audio) > 0.82
            audio[hot] = np.sign(audio[hot]) * (
                0.82 + 0.13 * np.tanh((np.abs(audio[hot]) - 0.82) / 0.13)
            )
            out.write((audio * 32767).astype("<i2").tobytes())
    return dest


def _inputs(root: Path, edit: Edit):
    """Resolve and validate every source used in this edit."""
    soundtrack = source(root, edit.soundtrack, audio=True) if edit.soundtrack is not None else None
    if soundtrack is not None and not _inspect(soundtrack)[0]["has_audio"]:
        raise ValueError("Soundtrack has no audio")
    paths = [source(root, c.file) for c in edit.clips]
    info = {p: _inspect(p)[0] for p in set(paths)}
    for clip, p in zip(edit.clips, paths, strict=True):
        region = clip.crop or (edit.look.crop if edit.look else None)
        if region and (
            region.x + region.width > info[p]["width"]
            or region.y + region.height > info[p]["height"]
        ):
            raise ValueError("Camera crop outside the source picture")
        if (
            not info[p]["width"]
            or clip.start >= info[p]["duration"]
            or clip.start + clip.duration > info[p]["duration"] + 0.5 / FPS
        ):
            raise ValueError("Clip extends outside the source video")
    return paths, info, soundtrack


def _tracks(edit, temp, paths, info, soundtrack):
    """Decode the replacement WAV or assemble frame-aligned foreground clips."""
    if soundtrack is not None:
        audio = temp / "music.raw"
        _decode(soundtrack, 0, edit.frames * _SAMPLES, audio)
        return [(audio, edit.frames * _SAMPLES, 0)]
    tracks = []
    empty = temp / "silence"
    empty.touch()
    for i, (clip, path) in enumerate(zip(edit.clips, paths, strict=True)):
        samples = clip.frames * _SAMPLES
        audio = empty
        if info[path]["has_audio"] and not clip.mute:
            audio = temp / f"{i}.raw"
            _decode(path, clip.start, samples, audio)
        tracks.append((audio, samples, clip.gain_db))
    return tracks


def render(root: Path, edit: Edit) -> dict:
    """Publish one new MP4 after every stream has been rendered and verified."""
    root = root.resolve(strict=True)
    output = root / edit.output
    if output.exists() or output.is_symlink():
        raise FileExistsError("Output already exists")
    paths, info, soundtrack = _inputs(root, edit)
    with TemporaryDirectory(prefix=".jolt-", dir=root) as folder:
        temp = Path(folder)
        painter = None
        if edit.look or edit.overlays or any(c.crop for c in edit.clips):
            from .paint import Renderer

            painter = Renderer(root, edit, paths)
        # Meter the existing audio pass for replay graphics, before any effects
        # reach the foreground. This avoids a second decode or a second mix.
        tracks = _tracks(edit, temp, paths, info, soundtrack)
        meter = painter.waveform.measure if painter and painter.waveform else None
        pcm = _mix(edit, temp, tracks, on_foreground=meter)
        lines = []
        frame = 0
        for i, (clip, path) in enumerate(zip(edit.clips, paths, strict=True)):
            video = temp / f"{i}.mp4"
            if painter:
                painter.encode(path, clip, video, _input(path))
            else:
                _cut(path, clip, edit, video)
            # The concat file contains only our own sequential file names.
            # MP4 containers can round duration to milliseconds. Give concat
            # exact frame boundaries to prevent drift across many tiny cuts.
            cut_us = round((frame + clip.frames) * 1_000_000 / FPS) - round(frame * 1_000_000 / FPS)
            lines.append(f"file '{video.name}'\nduration {cut_us / 1_000_000:.6f}\n")
            frame += clip.frames
        manifest = temp / "cuts.txt"
        manifest.write_text("".join(lines), encoding="ascii")
        result = temp / "movie.mp4"
        _run(
            "ffmpeg",
            [
                *_PROTOCOLS,
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(manifest),
                *_PROTOCOLS,
                "-f",
                "s16le",
                "-ar",
                str(RATE),
                "-ac",
                "2",
                "-i",
                str(pcm),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(result),
            ],
        )
        media, frames = _inspect(result)
        if (
            frames != edit.frames
            or not media["has_audio"]
            or abs(media["duration"] - edit.frames / FPS) > 1 / FPS
        ):
            raise ValueError("Rendered streams did not match the requested timeline")
        os.link(result, output)
    return {
        "output": edit.output,
        "duration": edit.frames / FPS,
        "width": edit.width,
        "height": edit.height,
        **(
            {"caption_tracks": len(painter.tracks), "missing_subtitles": painter.missing}
            if painter and painter.look.captions
            else {}
        ),
    }
