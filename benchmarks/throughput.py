"""Time full draft generation with one and three workers, checking all returned fields."""

import shutil
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from jolt import reel


def make_source(path):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-n",
            "-f",
            "lavfi",
            "-i",
            "color=black:size=640x360:r=24:d=18,drawbox=color=white:t=fill:enable='gte(t,10)'",
            "-f",
            "lavfi",
            "-i",
            "sine=f=680:d=18,volume=0:enable='not(between(t,3,3.6))'",
            "-c:v",
            "libx264",
            "-threads:v",
            "2",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        timeout=60,
    )


def compare(root, count):
    brief = reel.Brief(folder="takes", target_seconds=30, shots=5, visual=True)
    samples = {1: [], 3: []}
    reference = None
    # Both configurations go first twice. Only the assemble() call is timed.
    for pair in ((1, 3), (3, 1)) * 2:
        for workers in pair:
            with patch.object(reel, "_WORKERS", workers):
                start = perf_counter()
                result = reel.assemble(root, brief)
                samples[workers].append(perf_counter() - start)
            sources = result["sources"]
            if sources["scanned"] != count or sources["skipped"] or result["notes"]:
                raise RuntimeError(f"Incomplete scan for {count} files with {workers} worker(s)")
            if len(result["candidates"]) != brief.shots:
                raise RuntimeError("Unexpected number of selected shots")
            if reference is None:
                reference = result
            elif result != reference:
                raise RuntimeError(f"Draft changed for {count} files with {workers} worker(s)")
    return samples


def benchmark(root):
    source = root / "source.mp4"
    make_source(source)
    takes = root / "takes"
    takes.mkdir()
    print("| Files | One worker (s) | Three workers (s) | Median 1 (s) | Median 3 (s) | Speedup |")
    print("| ---: | --- | --- | ---: | ---: | ---: |")
    previous = 0
    for count in (8, 24, 64):
        for i in range(previous, count):
            shutil.copyfile(source, takes / f"take{i:02}.mp4")
        previous = count
        times = compare(root, count)
        one, three = median(times[1]), median(times[3])
        runs = [", ".join(f"{t:.2f}" for t in times[workers]) for workers in (1, 3)]
        print(
            f"| {count} | {runs[0]} | {runs[1]} | {one:.2f} | {three:.2f} | {one / three:.2f}× |",
            flush=True,
        )


if __name__ == "__main__":
    with TemporaryDirectory(prefix="jolt-throughput-") as folder:
        benchmark(Path(folder))
