"""Three picks per lecture excerpt, with paired inference by source recording."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import footage
import lectures
import models
import numpy as np
import speech_compare
from model_stats import curves, summarize
from threadpoolctl import threadpool_limits

from jolt import speech

REFERENCE = "jolt speech"


def _clips(dataset=lectures):
    """Index every frozen window before training and reject recording leakage."""
    clips = []
    splits = {}
    starts = {}
    for index, row in enumerate(dataset.rows()):
        file, start, split = row["file"], row["start_ms"], row["split"]
        if splits.setdefault(file, split) != split:
            raise ValueError(f"{file} occurs in both splits")
        prior = starts.setdefault(file, [])
        if any(abs(start - t) < lectures.LENGTH for t in prior):
            raise ValueError(f"Overlapping windows in {file}")
        prior.append(start)
        if len(row["truth_ms"]) != models.K:
            raise ValueError(f"Expected three labels in {file} at {start} ms")
        clips.append({**row, "index": index})
    if set(splits.values()) != {"train", "test"}:
        raise ValueError("Expected train and test recordings")
    return clips


def _checksum(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(root, workers, dataset=lectures):
    root.mkdir(exist_ok=True, parents=True)
    clips = _clips(dataset)
    train = [row for row in clips if row["split"] == "train"]
    test = [row for row in clips if row["split"] == "test"]

    def observe(row, quiet):
        record = dict(row)
        video = paths[row["index"]]
        with TemporaryDirectory() as tmp:
            if quiet:
                video = models.attenuate(video, Path(tmp) / "quiet.mov")
                record["attenuated_sha256"] = _checksum(video)
            picks = models.detectors(video)
            picks["speech v1"] = speech_compare.previous(video)
            picks["speech v2"] = speech_compare.v2(video)
            picks[REFERENCE] = footage.speech_picks(video)[0]
            record["picks_ms"] = picks
            return models.features(video), record

    with ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(limits=1):
        paths = list(pool.map(lambda row: dataset.fetch(row, root), clips))
        for row, sha in zip(clips, pool.map(_checksum, paths), strict=True):
            row["clip_sha256"] = sha
        if len({row["clip_sha256"] for row in clips}) != len(clips):
            raise ValueError("Duplicate media in lecture windows")

        x = np.concatenate(list(pool.map(models.features, [paths[r["index"]] for r in train])))
        y = np.concatenate([models.targets(r["truth_ms"]) for r in train])
        fitted = models.fit_models(x, y)

        def evaluate(quiet):
            inputs, rows = zip(*pool.map(lambda row: observe(row, quiet), test), strict=True)
            models.predict(fitted, inputs, rows)
            return rows

        original = evaluate(False)
        attenuated = evaluate(True)

    return {
        **dataset.metadata(),
        "versions": {
            **models.versions(),
            "onnxruntime": version("onnxruntime"),
            "silero-vad": speech.MODEL_VERSION,
        },
        **speech_compare.model_info(),
        "speech_version": 3,
        "model_seed": models.MODEL_SEED,
        "train_clips": len(train),
        "train_ticks": len(y),
        "positive_ticks": int(y.sum()),
        "k": models.K,
        "train": train,
        "test": original,
        "attenuated": attenuated,
        "summary": summarize(original, reference=REFERENCE, cluster_key="file"),
        "quiet_models": curves(attenuated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="directory for lecture excerpts")
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--json", action="store_true", help="save all predictions to stdout")
    parser.add_argument(
        "--audible",
        action="store_true",
        help="use the independently timed computer science footage",
    )
    args = parser.parse_args()
    if args.audible:
        import audible

        data = run(args.cache.resolve(), args.workers, audible)
    else:
        data = run(args.cache.resolve(), args.workers)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("method           hits    recall ±500 ms   hits at −12 dB")
    for name, result in data["summary"]["models"].items():
        quiet = data["quiet_models"][name]["hits"]
        print(f"{name:14}  {result['hits']:4}      {result['recall']:7.2%}           {quiet:4}")


if __name__ == "__main__":
    main()
