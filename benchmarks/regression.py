"""Replay the two speech rankers on the archived AVA and VoxConverse test windows."""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import ava
import speech_compare
import vox
from model_stats import PRIMARY_MS, K, summarize

from jolt import speech

CORPORA = {"fresh": ava, "pauses": vox, "broadcast": vox}


def _v3(path):
    if path.suffix == ".wav":
        picks = speech.scan(path.parent, path.name, count=K, rapid=True)
        return [round(p["time"] * 1000) for p in picks]
    import footage

    return footage.speech_picks(path)[0]


def _score(path, row, checksum):
    result = {key: row[key] for key in ("index", "group", "truth_ms")}
    # Muxer versions can change container hashes. Record any divergence explicitly.
    if checksum is not None:
        with path.open("rb") as media:
            actual = file_digest(media, "sha256").hexdigest()
        if actual != checksum:
            print(f"archive hash differs for {path.name} ({row['file']})", file=sys.stderr)
            result["changed_sha256"] = actual
    result["picks_ms"] = {"v2": speech_compare.v2(path), "v3": _v3(path)}
    return result


def _replay(root, pool, archive, source, attenuate):
    raw = archive.read_bytes()
    data = json.loads(raw)
    rows = data["test"]
    if data["k"] != K or len(rows) != len({row["file"] for row in rows}):
        raise ValueError(f"Expected one three-pick test per recording in {archive.name}")
    for row, quiet in zip(rows, data["attenuated"], strict=True):
        keys = ("file", "split", "start_ms", "index", "group", "truth_ms", "clip_sha256")
        if row["split"] != "test" or any(row[key] != quiet[key] for key in keys):
            raise ValueError(f"Unpaired gain conditions in {archive.name}")

    def observe(row, quiet):
        source.fetch(root, row)
        path = source.movie(root, row)
        original = _score(path, row, row["clip_sha256"])
        with TemporaryDirectory() as tmp:
            lowered = attenuate(path, Path(tmp) / ("quiet" + path.suffix))
            return original, _score(lowered, quiet, quiet.get("attenuated_sha256"))

    original, quiet = zip(*pool.map(observe, rows, data["attenuated"]), strict=True)
    result = {
        "archive": archive.name,
        "archive_sha256": sha256(raw).hexdigest(),
        **{
            key: data[key] for key in ("dataset", "attribution", "license", "gap_ms") if key in data
        },
    }
    for key, gain, predictions in (("test", 0, original), ("attenuated", -12, quiet)):
        result[key] = {
            "gain_db": gain,
            "predictions": list(predictions),
            "summary": summarize(predictions, reference="v3"),
        }
    return result


def run(root, workers):
    import broadcast
    import models
    from threadpoolctl import threadpool_limits

    root.mkdir(exist_ok=True, parents=True)
    corpora = {}
    with ThreadPoolExecutor(max_workers=workers) as pool, threadpool_limits(limits=1):
        for name, source in CORPORA.items():
            archive = Path(__file__).with_name(f"{name}.json")
            attenuate = models.attenuate if source is ava else broadcast.attenuate
            corpora[name] = _replay(root, pool, archive, source, attenuate)
            print(f"{name} complete", file=sys.stderr)
    return {
        "k": K,
        "tolerance_ms": PRIMARY_MS,
        "versions": {**models.versions(), "onnxruntime": version("onnxruntime")},
        **speech_compare.model_info(),
        "speech_version": 3,
        "corpora": corpora,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, required=True, help="shared AVA and VoxConverse cache"
    )
    parser.add_argument("--workers", type=int, choices=range(1, 11), default=4)
    parser.add_argument("--json", action="store_true", help="save all predictions to stdout")
    args = parser.parse_args()
    data = run(args.cache.resolve(), args.workers)
    if args.json:
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    print("corpus     gain    v2 hits    v3 hits    v3 recall    paired delta")
    for name, result in data["corpora"].items():
        for level in (result["test"], result["attenuated"]):
            summary = level["summary"]
            v2, v3 = (summary["models"][key] for key in ("v2", "v3"))
            delta = summary["comparisons"]["v2"]["delta"]
            print(
                f"{name:10} {level['gain_db']:3} dB {v2['hits']:7}    {v3['hits']:7}"
                f"    {v3['recall']:9.2%}    {100 * delta:+8.2f} pp"
            )


if __name__ == "__main__":
    main()
