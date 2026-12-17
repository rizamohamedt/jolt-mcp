"""Freeze and retrieve MIT OpenCourseWare excerpts using only published WebVTT timings.

Run python benchmarks/lectures.py --verify to reconstruct the manifest from OCW.
Run python benchmarks/lectures.py --fetch /path/to/cache [--split train|test] for media.
The labels measure captioned speech resumptions, not hand-verified acoustic boundaries.
"""

import argparse
import hashlib
import json
import re
import subprocess
import time
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("lectures-manifest.json")
OCW = "https://ocw.mit.edu"
COURSES = {
    "18.01": {
        "split": "train",
        "instructor": "David Jerison",
        "course": "18-01-single-variable-calculus-fall-2006",
    },
    "18.06": {
        "split": "test",
        "instructor": "Gilbert Strang",
        "course": "18-06-linear-algebra-spring-2010",
    },
}
GAP = 1000
LENGTH = 36_000
SEED = "jolt:lectures:v1"
LIMIT = 3


def _ms(clock):
    hours, minutes, seconds, millis = map(int, re.split(r"[:.]", clock))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def cues(data):
    """Extract speech cue intervals, retaining numbers but dropping stage directions."""
    text = data.decode("utf-8-sig").replace("\r\n", "\n")
    if not text.startswith("WEBVTT"):
        raise ValueError("Expected WebVTT")
    intervals = []
    clock = r"(\d+:\d\d:\d\d\.\d{3})"
    for block in re.split(r"\n\s*\n", text):
        if "-->" not in block:
            continue
        timing = re.search(rf"^{clock} --> {clock}.*\n", block, re.MULTILINE)
        if not timing:
            raise ValueError(f"Invalid caption time: {block[:35]}")
        start, end = map(_ms, timing.groups())
        if end <= start:
            raise ValueError("Empty or reversed caption")
        body = re.sub(r"\[.*?\]|<.*?>", "", block[timing.end() :], flags=re.DOTALL)
        if any(c.isalnum() for c in body):
            intervals.append((start, end))
    if not intervals:
        raise ValueError("No speech cues found")
    return sorted(intervals)


def select_windows(name, intervals):
    """Rank by hash independently of source order and without using media or scores."""
    pauses = {}
    last = 0
    for start, end in sorted(intervals):
        if start - last >= GAP:
            pauses[start] = start - last
        last = max(end, last)

    return windows(name, list(pauses), last, pauses)


def windows(name, times, last, pauses=None):
    """Choose disjoint 36 s windows given ordered recording-relative labels."""
    candidates = []
    for start in range(0, last - LENGTH + 1, 1000):
        end = start + LENGTH
        picks = times[bisect_left(times, start) : bisect_left(times, end)]
        if len(picks) == 3 and picks[0] >= start + 1000 and picks[-1] <= end - 1000:
            rank = hashlib.sha256(f"{SEED}:{name}:{start}".encode()).digest()
            candidates.append((rank, start, picks))

    chosen = []
    for _, start, picks in sorted(candidates):
        if all(abs(start - row["start_ms"]) >= LENGTH for row in chosen):
            chosen.append(
                {
                    "start_ms": start,
                    "onsets_ms": picks,
                    **({"pauses_ms": [pauses[t] for t in picks]} if pauses is not None else {}),
                }
            )
            if len(chosen) == LIMIT:
                break
    return sorted(chosen, key=lambda row: row["start_ms"])


def _source(course, page, video_url, vtt_url, data):
    name = course + "/" + Path(video_url).stem
    return {
        "file": name,
        "page": page,
        "video_url": video_url,
        "vtt_url": vtt_url,
        "vtt_sha256": hashlib.sha256(data).hexdigest(),
        "windows": select_windows(name, cues(data)),
    }


def _manifest(sources):
    sources = sorted(sources, key=lambda s: s["file"])
    if len({s["video_url"] for s in sources}) != len(sources):
        raise ValueError("Duplicate lecture")
    return {
        "dataset": "MIT OpenCourseWare 18.01 and 18.06",
        "attribution": "David Jerison (18.01) and Gilbert Strang (18.06), MIT OpenCourseWare",
        "license": "CC BY-NC-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "annotations": "MIT OCW WebVTT cue starts after gaps in speech captions, in source ms",
        "selection": (
            "36 s windows on a 1 s grid ending by the last speech caption. "
            "Exactly three starts with 1 s margins. Ascending SHA-256 of "
            f"'{SEED}:<file>:<start_ms>', up to {LIMIT} disjoint windows per lecture."
        ),
        "gap_ms": GAP,
        "courses": COURSES,
        "sources": sources,
    }


def _serialize(manifest):
    return (json.dumps(manifest, indent=2) + "\n").encode()


def metadata():
    data = MANIFEST.read_bytes()
    info = json.loads(data)
    del info["sources"]
    info["annotation_sha256"] = hashlib.sha256(data).hexdigest()
    return info


def rows():
    """Read the fixed split and convert absolute starts to clip-relative milliseconds."""
    manifest = json.loads(MANIFEST.read_bytes())
    result = []
    for source in manifest["sources"]:
        course = source["file"].split("/")[0]
        for window in source["windows"]:
            start = window["start_ms"]
            result.append(
                {
                    "file": source["file"],
                    "group": course,
                    "split": manifest["courses"][course]["split"],
                    "start_ms": start,
                    "truth_ms": [t - start for t in window["onsets_ms"]],
                    "pauses_ms": window["pauses_ms"],
                    "gap_ms": manifest["gap_ms"],
                    "video_url": source["video_url"],
                }
            )
    return result


def _validate(path, seconds=36):
    details = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_entries",
            "stream=codec_name,width,height,nb_frames,duration,start_time,channels,sample_rate",
            str(path),
        ],
        timeout=30,
    )
    video, audio = json.loads(details)["streams"]
    if (
        (video["width"], video["height"], int(video["nb_frames"])) != (320, 180, seconds * 10)
        or (audio["codec_name"], audio["channels"], int(audio["sample_rate"]))
        != ("pcm_s16le", 1, 16000)
        or int(audio["nb_frames"]) != seconds * 16000
        or any(
            float(s["duration"]) != seconds or float(s["start_time"]) != 0 for s in (video, audio)
        )
    ):
        raise ValueError(f"Incomplete lecture clip {path}")


def fetch(row, cache: Path) -> Path:
    """Seek the archive MP4 and retain both streams. Never substitute another excerpt."""
    url = row["video_url"]
    start = row["start_ms"]
    if (
        not re.fullmatch(r"https://archive\.org/download/[\w.-]+/[\w.-]+\.mp4", url)
        or not re.fullmatch(r"18\.0[16]/[\w.-]+", row["file"])
        or Path(url).stem != row["file"].split("/")[1]
        or type(start) is not int
        or start < 0
        or start % 1000
    ):
        raise ValueError("Unexpected lecture source")
    target = cache / f"mit_{row['file'].replace('/', '_')}_{start}.mov"
    return extract(url, start, target)


def extract(url, start, target, seconds=36):
    """Decode fixed-length media without padding missing frames or short files."""
    cache = target.parent
    cache.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        _validate(target, seconds)
        return target

    for attempt in range(4):
        try:
            with TemporaryDirectory(dir=cache) as folder:
                path = Path(folder) / "clip.mov"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-xerror",
                        *(["-rw_timeout", "30000000"] if isinstance(url, str) else []),
                        "-ss",
                        str(start // 1000),
                        "-i",
                        url,
                        "-t",
                        str(seconds),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a:0",
                        "-filter_threads",
                        "1",
                        "-vf",
                        "fps=10:start_time=0,scale=320:180:flags=area,format=yuv420p",
                        "-af",
                        "aresample=16000:async=1:first_pts=0",
                        "-ac",
                        "1",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "ultrafast",
                        "-qp",
                        "0",
                        "-threads",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(path),
                    ],
                    check=True,
                    timeout=180,
                )
                _validate(path, seconds)
                path.replace(target)
                return target
        except (subprocess.SubprocessError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _download(url):
    if not url.startswith(OCW + "/courses/"):
        raise ValueError("Unexpected OCW resource")
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def _lecture(item):
    course, page = item
    html = _download(page).decode()
    video = re.search(r'data-downloadlink\s*=\s*"([^"]+)"', html)
    captions = re.search(r'track kind="captions" src="([^"]+)"', html)
    if not video or not captions:
        raise ValueError(f"Missing lecture or captions at {page}")
    url = video[1].replace("http://", "https://").replace("www.archive.org", "archive.org")
    track = urljoin(OCW, captions[1])
    return _source(course, page, url, track, _download(track))


def build_manifest(workers):
    """Collect every recording, including those with no qualifying window."""
    pages = []
    for course, info in COURSES.items():
        gallery = f"{OCW}/courses/{info['course']}/video_galleries/video-lectures/"
        html = _download(gallery).decode()
        links = re.findall(r'class="video-link" href="([^"]+)"', html)
        if len(links) != 35:
            raise ValueError(f"Expected 35 published lectures for {course}")
        pages.extend((course, urljoin(OCW, link)) for link in links)
    with ThreadPoolExecutor(workers) as pool:
        return _manifest(pool.map(_lecture, pages))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="rebuild and compare to pinned labels")
    mode.add_argument("--write", type=Path, help="rebuild from OCW to this new file")
    mode.add_argument("--fetch", type=Path, help="cache the pinned 36 s clips")
    cli.add_argument("--split", choices=("train", "test"))
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    if args.fetch:
        clips = [r for r in rows() if not args.split or r["split"] == args.split]
        with ThreadPoolExecutor(args.workers) as pool:
            for i, path in enumerate(pool.map(lambda r: fetch(r, args.fetch), clips), 1):
                print(f"{i}/{len(clips)} {path}", flush=True)
        return
    data = _serialize(build_manifest(args.workers))
    if args.write:
        with args.write.open("xb") as out:
            out.write(data)
    elif data != MANIFEST.read_bytes():
        raise SystemExit("OCW source metadata, captions or window selection changed")
    print(hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
