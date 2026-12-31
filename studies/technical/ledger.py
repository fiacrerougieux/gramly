"""Validate and export dated research observations without writing production data."""
import argparse
import csv
from datetime import date
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from scripts.build_disclosure_index import validate_against_schema

HERE = Path(__file__).resolve().parent
INDEX = HERE.parents[1] / "data/disclosure_index.json"
LEDGER = HERE / "2026-12-30.json"
SCHEMA = json.loads((HERE / "schema.json").read_text(encoding="utf-8"))


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)


def candidates(index):
    """Return the technical-only host cohort for this index revision."""
    result = {}
    for row in index["companies"]:
        if row["role"] != "host":
            continue
        scores = row["scored"]
        if not (scores["location"] or scores["hardware"]):
            continue
        if any(scores[k] for k in ("per_request_energy", "pue", "accounting", "water_embodied")):
            continue
        if row["name"] in result:
            raise ValueError(f"duplicate host {row['name']}")
        result[row["name"]] = row["points"]
    return result


def validate(data, index=None):
    errors = validate_against_schema(data, SCHEMA)
    if errors:
        raise ValueError("\n".join(errors))
    if index is not None:
        if data["index_version"] != index["_meta"]["index_version"]:
            raise ValueError("supply the matching disclosure snapshot")
        if {h: case["disclosure_points"] for h, case in data["hosts"].items()} != candidates(index):
            raise ValueError("host cohort or points differ from disclosure index")
    cutoff = date.fromisoformat(data["as_of"])
    seen = set()
    for host, case in data["hosts"].items():
        if not host.strip() or host != host.strip():
            raise ValueError(f"invalid host {host!r}")
        for item in case["observations"]:
            key = item["id"]
            if key in seen:
                raise ValueError(f"duplicate observation {key}")
            seen.add(key)
            if date.fromisoformat(item["retrieved"]) > cutoff:
                raise ValueError(f"{key}: retrieval after snapshot")
            url = urlsplit(item["source"])
            if url.scheme != "https" or not url.hostname or url.username is not None:
                raise ValueError(f"{key}: expected HTTPS source")
            metric = item.get("metric")
            if metric is not None:
                unit, value = metric["unit"], metric["value"]
                if not 0 <= value < float("inf") or (unit == "fraction" and value > 1):
                    raise ValueError(f"{key}: invalid {unit}")
                if unit == "tokens/J" and item["boundary"] not in ("core_rail", "board", "rack_pdu", "server_ac"):
                    raise ValueError(f"{key}: energy efficiency requires a physical boundary")
                if unit == "output_rate_ratio" and "sessions" not in metric:
                    raise ValueError(f"{key}: throughput comparison requires concurrency")


def export(data, stream):
    fields = ["host", "disclosure_points", "production_comparison", "as_of", "index_version"]
    fields += [k for k in SCHEMA["$defs"]["observation"]["properties"] if k != "metric"]
    fields += list(SCHEMA["$defs"]["metric"]["properties"])
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for host, case in sorted(data["hosts"].items()):
        for item in case["observations"]:
            row = dict(item)
            metric = row.pop("metric", {})
            writer.writerow(dict(row, **metric, host=host, as_of=data["as_of"],
                                 index_version=data["index_version"],
                                 disclosure_points=case["disclosure_points"],
                                 production_comparison=case["production_comparison"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, nargs="?", default=LEDGER)
    parser.add_argument("--index", type=Path, help="also reproduce the cohort against this index")
    parser.add_argument("--csv", action="store_true", help="write validated observations to stdout")
    args = parser.parse_args(argv)
    try:
        data = read(args.ledger)
        validate(data, read(args.index) if args.index else None)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.csv:
        export(data, sys.stdout)
    else:
        hosts = data["hosts"]
        count = sum(len(case["observations"]) for case in hosts.values())
        print(f"{data['as_of']} | {len(hosts)} hosts | {count} observations | 0 production comparisons")


if __name__ == "__main__":
    main()
