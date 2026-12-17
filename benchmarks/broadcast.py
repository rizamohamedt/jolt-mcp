"""Compare audio-only speech start retrieval on disjoint VoxConverse recordings."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import models
import numpy as np
import vox
from model_stats import curves, summarize
from speech_compare import audio_picks, model_info
from threadpoolctl import threadpool_limits

from jolt import engine, scan, speech

REFERENCE = "jolt speech"


def features(path):
    """The same 11 log-power values as the movie benchmark, without video features."""
    pcm = models.decode(path, "-map", "0:a:0", "-ar", str(models.RATE), "-ac", "1", "-f", "f32le")
    audio = np.frombuffer(pcm, "<f4").reshape(models.TICKS, models.RATE // models.FPS)
    db = 10 * np.log10(1e-10 + np.mean(audio**2, axis=1))
    padded = np.pad(db.astype(float), models.HALO, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, 2 * models.HALO + 1)


def attenuate(source, destination):
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(source),
            "-map",
            "0:a:0",
            "-af",
            "volume=-12dB",
            "-c:a",
            "pcm_s16le",
            str(destination),
        ],
        check=True,
        timeout=30,
    )
    vox.validate(destination)
    return destination


def checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def detectors(path):
    root, name = path.parent, path.name
    picks = {
        "uniform": [6000, 18000, 30000],
        "rms": [round(c["time"] * 1000) for c in engine.moments(root, name, models.K)],
    }
    for rapid, label in [(False, "jolt default"), (True, "jolt rapid")]:
        found = scan.scan(root, name, models.K, rapid=rapid)
        picks[label] = [round(c["time"] * 1000) for c in found]
    starts, review = audio_picks(path)
    if review[: models.K] != starts[REFERENCE] or len(review) > 9:
        raise ValueError("Review picks must extend the same ranked list")
    return {**picks, **starts}, review


def run(root, workers, gap_ms=1000):
    clips = vox.prepare(root, workers, gap_ms=gap_ms)
    train = [row for row in clips if row["split"] == "train"]
    test = [row for row in clips if row["split"] == "test"]

    def observe(row, quiet):
        path = vox.movie(root, row)
        record = dict(row)
        with TemporaryDirectory() as tmp:
            if quiet:
                path = attenuate(path, Path(tmp) / "quiet.wav")
                record["attenuated_sha256"] = checksum(path)
            record["picks_ms"], record["review_ms"] = detectors(path)
            return features(path), record

    with ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(limits=1):
        paths = [vox.movie(root, row) for row in clips]
        for row, sha in zip(clips, pool.map(checksum, paths), strict=True):
            row["clip_sha256"] = sha
        x = np.concatenate(list(pool.map(lambda row: features(vox.movie(root, row)), train)))
        y = np.concatenate([models.targets(row["truth_ms"]) for row in train])
        fitted = models.fit_models(x, y)

        def evaluate(quiet):
            inputs, rows = zip(*pool.map(lambda row: observe(row, quiet), test), strict=True)
            models.predict(fitted, inputs, rows)
            return rows

        original = evaluate(False)
        attenuated = evaluate(True)

    return {
        "dataset": "VoxConverse v0.3",
        "source_split": "test",
        "annotations": vox.RTTM_URL,
        "annotation_sha256": vox.RTTM_SHA256,
        "audio": vox.BASE,
        "attribution": (
            "Chung, Huh, Nagrani, Afouras and Zisserman, Spot the conversation: "
            "speaker diarisation in the wild, Interspeech 2020. "
            "Speech starts derived from the union of speaker intervals. "
            "VoxConverse CC BY 4.0. Video copyright remains with the original owners."
        ),
        "license": "https://creativecommons.org/licenses/by/4.0/",
        "gap_ms": gap_ms,
        "versions": {
            **models.versions(),
            "onnxruntime": version("onnxruntime"),
            "silero-vad": speech.MODEL_VERSION,
        },
        **model_info(),
        "model_seed": models.MODEL_SEED,
        "train_clips": len(train),
        "train_ticks": len(y),
        "positive_ticks": int(y.sum()),
        "k": models.K,
        "train": train,
        "test": original,
        "attenuated": attenuated,
        "summary": summarize(original, reference=REFERENCE),
        "quiet_models": curves(attenuated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory for VoxConverse WAVs")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--gap-ms", type=int, choices=(1000, 1), default=1000)
    parser.add_argument("--json", action="store_true", help="save all predictions to stdout")
    args = parser.parse_args()
    data = run(args.cache.resolve(), args.workers, args.gap_ms)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("method           hits    recall ±500 ms   hits at −12 dB")
    for name, result in data["summary"]["models"].items():
        quiet = data["quiet_models"][name]["hits"]
        print(f"{name:14}  {result['hits']:4}      {result['recall']:7.2%}           {quiet:4}")


if __name__ == "__main__":
    main()
