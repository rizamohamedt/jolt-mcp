"""Select one disjoint audio excerpt per eligible VoxConverse test recording."""

import hashlib
import re
import sys
import time
import wave
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from http.client import IncompleteRead
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

RTTM_URL = (
    "https://codeload.github.com/joonson/voxconverse/zip/24bf60be297701cd7e4ef18550c6d390c1b87365"
)
RTTM_SHA256 = "c340d2cd9da2f19eff8a3adc55b0818ec45cd0770ef72c6926c4de6efe9e9a1d"
BASE = (
    "https://huggingface.co/datasets/ggfox00000/dia-voxconverse-test/"
    "resolve/7e3ea2807400b9ed79451e20513f7a50ac4fd846/audio/test"
)
_SECONDS = 36
_RATE = 16000


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def annotation(root):
    root.mkdir(exist_ok=True, parents=True)
    path = root / "rttm.zip"
    if not path.exists():
        with urlopen(RTTM_URL, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != RTTM_SHA256:
            raise ValueError("Unexpected VoxConverse annotation release")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != RTTM_SHA256:
        raise ValueError("Unexpected cached VoxConverse annotations")
    return path


def _window(stem, text, gap_ms):
    intervals = []
    for line in text.splitlines():
        if not line.strip():
            continue
        kind, name, _, offset, duration, *_ = line.split()
        start = round(float(offset) * 1000)
        end = round((float(offset) + float(duration)) * 1000)
        if kind != "SPEAKER" or name != stem or start < 0 or end <= start:
            raise ValueError(f"Invalid RTTM line for {stem}")
        intervals.append((start, end))

    # Merge overlaps across speakers. A speaker change during speech is not an onset.
    last = 0
    pauses = {}
    for start, end in sorted(intervals):
        if start - last >= gap_ms:
            pauses[start] = start - last
        last = max(last, end)
    times = list(pauses)
    choices = []
    for start in range(0, last - _SECONDS * 1000 + 1, 1000):
        end = start + _SECONDS * 1000
        picks = times[bisect_left(times, start) : bisect_left(times, end)]
        if len(picks) == 3 and picks[0] >= start + 1000 and picks[-1] <= end - 1000:
            choices.append((digest(f"jolt:vox:window:{stem}:{start}"), start, picks))
    if not choices:
        return None
    _, start, picks = min(choices)
    return {
        "start_ms": start,
        "truth_ms": [t - start for t in picks],
        "gap_ms": gap_ms,
        "pauses_ms": [pauses[t] for t in picks],
    }


def select_windows(archive: Path, *, gap_ms=1000):
    """Assign sources to splits before inspecting eligibility or audio."""
    if type(gap_ms) is not int or gap_ms < 1:
        raise ValueError("gap_ms must be a positive integer")
    clips = []
    with ZipFile(archive) as labels:
        names = {}
        for name in labels.namelist():
            path = Path(name)
            if path.suffix == ".rttm" and path.parent.name == "test":
                if path.stem in names:
                    raise ValueError("Duplicate VoxConverse source")
                names[path.stem] = name
        order = sorted(names, key=lambda stem: digest("jolt:vox:split:" + stem))
        for index, stem in enumerate(order):
            window = _window(stem, labels.read(names[stem]).decode(), gap_ms)
            if window:
                clips.append(
                    {
                        "file": stem + ".wav",
                        "index": index,
                        "split": "test" if index % 2 else "train",
                        "group": "broadcast",
                        **window,
                    }
                )
    return clips


def movie(root, row):
    return root / f"vox_{Path(row['file']).stem}_{row['start_ms']}.wav"


def _range(url, start, length):
    last = start + length - 1
    request = Request(url, headers={"Range": f"bytes={start}-{last}"})
    with urlopen(request, timeout=60) as response:
        header = response.headers.get("Content-Range", "")
        if response.status != 206 or not re.fullmatch(rf"bytes {start}-{last}/[0-9]+", header):
            raise ValueError(f"Incorrect byte range for {url}")
        payload = response.read(length + 1)
        if len(payload) != length:
            raise ValueError(f"Incomplete byte range for {url}")
        return payload


def _check_format(audio):
    if (
        audio.getnchannels() != 1
        or audio.getsampwidth() != 2
        or audio.getframerate() != _RATE
        or audio.getcomptype() != "NONE"
    ):
        raise ValueError("Expected mono 16 kHz signed 16-bit PCM")


def validate(path):
    with wave.open(str(path), "rb") as audio:
        _check_format(audio)
        frames = _SECONDS * _RATE
        if audio.getnframes() != frames or len(audio.readframes(frames)) != frames * 2:
            raise ValueError(f"Incomplete clip {path}")


def _fetch(root, row):
    url = f"{BASE}/{row['file']}"
    # The mirror includes a LIST chunk. Read the real data offset rather than assuming 44.
    header = BytesIO(_range(url, 0, 1024))
    with wave.open(header, "rb") as audio:
        _check_format(audio)
        start = row["start_ms"] * _RATE // 1000
        frames = _SECONDS * _RATE
        if start + frames > audio.getnframes():
            raise ValueError(f"Range beyond recording {row['file']}")
        offset = header.tell() + start * 2
    pcm = _range(url, offset, frames * 2)
    with TemporaryDirectory(dir=root) as folder:
        path = Path(folder) / "clip.wav"
        with wave.open(str(path), "wb") as out:
            out.setparams((1, 2, _RATE, 0, "NONE", ""))
            out.writeframes(pcm)
        validate(path)
        path.replace(movie(root, row))


def fetch(root, row):
    """Fetch a single window. Never score a partial or padded recording."""
    if not re.fullmatch(r"[a-z]{5}\.wav", row["file"]) or row["start_ms"] < 0:
        raise ValueError("Unexpected VoxConverse source")
    root.mkdir(exist_ok=True, parents=True)
    path = movie(root, row)
    if path.exists():
        validate(path)
        return path
    for attempt in range(4):
        try:
            _fetch(root, row)
            return path
        except (OSError, IncompleteRead, ValueError):
            if attempt == 3:
                raise
            print(f"retrying {row['file']}", file=sys.stderr)
            time.sleep(2**attempt)


def prepare(root, workers, *, gap_ms=1000):
    clips = select_windows(annotation(root), gap_ms=gap_ms)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for count, _ in enumerate(pool.map(lambda row: fetch(root, row), clips), start=1):
            if count % 20 == 0:
                print(f"{count}/{len(clips)} clips verified", file=sys.stderr)
    return clips
