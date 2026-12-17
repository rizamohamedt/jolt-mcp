"""Select disjoint movie clips from AVA-Speech v1.0. No source media is packaged."""

import csv
import hashlib
import json
import re
import subprocess
import sys
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

BASE = "https://s3.amazonaws.com/ava-dataset"
LABELS = "ava_speech_labels_v1.csv"
FILES = "ava_speech_file_names_v1.txt"
SHA256 = {
    LABELS: "9936403f9abcb9e768d1b6889ceeadb6d6797d70c39cf9cf1062cdc2f3577377",
    FILES: "dd70457e0caaaab3038cfa981c03692b8592c669a7e51088e3e039274b77460f",
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select_windows(labels_text, files_text, *, fresh=False):
    """Keep training clips fixed and optionally draw new, disjoint test windows."""
    labels = defaultdict(list)
    for key, start, end, kind in csv.reader(labels_text.splitlines()):
        labels[key].append((round(float(start) * 1000), round(float(end) * 1000), kind))

    names = files_text.splitlines()
    if len({Path(name).stem for name in names}) != len(names):
        raise ValueError("Duplicate source")
    clips = []
    for index, name in enumerate(sorted(names, key=lambda n: digest("jolt:split:" + n))):
        rows = labels[Path(name).stem]
        onsets = {
            b[0]: b[2]
            for a, b in pairwise(rows)
            if a[1] == b[0] and a[2] == "NO_SPEECH" and b[2] != "NO_SPEECH"
        }
        times = sorted(onsets)
        choices = []
        for start in range(900000, 1764001, 1000):
            if not rows or rows[0][0] > start or rows[-1][1] < start + 36000:
                continue
            picks = times[bisect_left(times, start) : bisect_left(times, start + 36000)]
            if len(picks) == 3 and picks[0] >= start + 1000 and picks[-1] <= start + 35000:
                choices.append((start, picks))
        if not choices:
            raise ValueError(f"No eligible window for {name}")
        split = "train" if index % 2 == 0 else "test"
        start, picks = min(choices, key=lambda c: digest(f"jolt:window:{name}:{c[0]}"))
        if fresh and split == "test":
            # Half-open 36 s windows may touch but must never share footage.
            disjoint = [c for c in choices if abs(c[0] - start) >= 36_000]
            if not disjoint:
                raise ValueError(f"No disjoint test window for {name}")
            start, picks = min(disjoint, key=lambda c: digest(f"jolt:fresh:{name}:{c[0]}"))
        kinds = [onsets[t] for t in picks]
        clips.append(
            {
                "file": name,
                "index": index,
                "split": split,
                "start_ms": start,
                "truth_ms": [t - start for t in picks],
                "classes": kinds,
                "group": "clean" if kinds.count("CLEAN_SPEECH") >= 2 else "music or noise",
            }
        )
    return clips


def annotation(root, name):
    path = root / name
    if not path.exists():
        with urlopen(f"{BASE}/annotations/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256[name]:
            raise ValueError(f"Unexpected AVA release for {name}")
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[name]:
        raise ValueError(f"Unexpected cached annotation for {name}")
    return data.decode()


def movie(root, row):
    return root / f"ava_{Path(row['file']).stem}_{row['start_ms']}.mov"


def validate(video):
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=nb_frames,duration,start_time",
                "-of",
                "json",
                str(video),
            ],
            timeout=30,
        )
    )
    streams = probe["streams"]
    if [int(s["nb_frames"]) for s in streams] != [360, 576000] or any(
        float(s["duration"]) != 36 or float(s["start_time"]) != 0 for s in streams
    ):
        raise ValueError(f"Incomplete clip {video}: {streams}")


def _fetch(root, row):
    name = row["file"]
    if not re.fullmatch(r"[\w-]{11}\.(mp4|mkv|webm)", name):
        raise ValueError(f"Unexpected video filename {name}")
    target = movie(root, row)
    if target.is_file():
        validate(target)
        return
    with TemporaryDirectory(dir=root) as tmp:
        video = Path(tmp) / "clip.mov"
        # Input seeking lets FFmpeg request just the relevant byte ranges on indexed files.
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-threads",
                "1",
                "-rw_timeout",
                "20000000",
                "-ss",
                str(row["start_ms"] / 1000),
                "-i",
                f"{BASE}/trainval/{name}",
                "-t",
                "36",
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
                str(video),
            ],
            check=True,
            timeout=300,
        )
        validate(video)
        video.replace(target)


def fetch(root, row):
    for attempt in range(3):
        try:
            _fetch(root, row)
            return
        except (subprocess.SubprocessError, ValueError):
            if attempt == 2:
                raise
            print(f"retrying {row['file']}", file=sys.stderr)


def prepare(root, workers, *, fresh=False):
    root.mkdir(exist_ok=True, parents=True)
    clips = select_windows(annotation(root, LABELS), annotation(root, FILES), fresh=fresh)
    if len(clips) != 160 or sum(row["split"] == "test" for row in clips) != 80:
        raise ValueError("Expected 80 training and 80 test sources from AVA-Speech")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(lambda row: fetch(root, row), clips), start=1):
            if count % 20 == 0:
                print(f"{count}/{len(clips)} clips verified", file=sys.stderr)
    return clips
