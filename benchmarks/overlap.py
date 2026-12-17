"""Check movie source overlap with the published AVA-AVD training split."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from model_stats import curves

LIST = (
    "https://raw.githubusercontent.com/zcxu-eric/AVA-AVD/"
    "8e89732abf101a324b4e02bafbba33095a248335/dataset/split/train.list"
)
SHA256 = "fad2f910048ebbff8b7abe57259a40d2cfcfce9c16df4a26be11f5f7a736b156"


def split(rows, data):
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected AVA-AVD split")
    sources = {line.rsplit("_c_", 1)[0] for line in data.decode().splitlines() if line}
    return {
        label: [r for r in rows if (Path(r["file"]).stem in sources) == listed]
        for label, listed in [("listed", True), ("unlisted", False)]
    }


if __name__ == "__main__":
    results = json.loads(Path(__file__).with_name("fresh.json").read_text())
    with urlopen(LIST, timeout=30) as response:
        data = response.read()
    for label, rows in split(results["test"], data).items():
        stats = curves(rows)
        print(label, len(rows), "movies")
        for method in ("jolt speech", "speech v1", "extra trees", "mlp", "logistic"):
            print(method, stats[method]["hits"], "/", stats[method]["labels"])
