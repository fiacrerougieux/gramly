"""Independent tally of model labels, including placeholder values."""

from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor
import gzip
import io
from pathlib import Path
import sys
import tarfile
from .workload import loads


def model_counts(path):
    counts = Counter()
    with tarfile.open(path, mode="r|gz", bufsize=1024 * 1024) as tar:
        for m in tar:
            if not m.isfile() or not m.name.endswith(".jsonl.gz"):
                continue
            with gzip.GzipFile(fileobj=io.BytesIO(tar.extractfile(m).read())) as f:
                for line in f:
                    for turn in loads(line)["turns"]:
                        for c in turn["llm_calls"]:
                            counts[
                                (
                                    c.get("model"),
                                    c["result"],
                                    (c.get("tokens") or {}).get("cached") is not None,
                                )
                            ] += 1
    return counts


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        c = sum(
            pool.map(
                model_counts, sorted(Path(sys.argv[1]).glob("date.2026-06-0?.tar.gz"))
            ),
            Counter(),
        )
    assert sum(c.values()) == 9310255
    with Path(sys.argv[2]).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["label", "calls", "success", "with_cache_counter"])
        for model in sorted(set(k[0] for k in c), key=str):
            w.writerow(
                [
                    model,
                    sum(v for k, v in c.items() if k[0] == model),
                    sum(v for k, v in c.items() if k[0] == model and k[1] == "Success"),
                    sum(v for k, v in c.items() if k[0] == model and k[2]),
                ]
            )
