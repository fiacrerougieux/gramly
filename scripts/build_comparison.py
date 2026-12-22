"""Rebuild the standing estimator replay or run a local JSONL response stream."""

import argparse
import csv
import hashlib
import io
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studies.comparison import meter, replay as rp

HERE = ROOT / "studies/comparison"
INPUT = ROOT / "fixtures/comparison/v1.json"
OUTPUT = ROOT / "data/estimator_comparison.json"
GREEN = "d59bf68d66d6d4d2da7a7872e72fd8b945fdd7df"
ECO = "0.12.0"


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def cases():
    spec = json.loads(INPUT.read_text())
    for track in ("defaults", "controlled"):
        for model in spec[track]:
            for scenario, counts in spec["scenarios"].items():
                response = rp.Request(model, *counts).response()
                response["created"] = spec["created"]
                yield dict(
                    id=model.split("/")[-1] + "-" + scenario,
                    track=track,
                    scenario=scenario,
                    response=response,
                )


def stable(value):
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [stable(v) for v in value]
    return value


def verify_packages():
    from importlib.metadata import version
    import green_ai
    import subprocess

    src = Path(green_ai.__file__).resolve().parent
    rev = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=src, text=True
    ).strip()
    if rev != GREEN or version("ecologits") != ECO or green_ai.__version__ != "0.2.0":
        raise SystemExit("Unexpected peer versions. See studies/comparison/README.md")
    if subprocess.check_output(["git", "status", "--porcelain", "--", "."], cwd=src):
        raise SystemExit("Dirty green-ai source")


def build(native):
    files = [
        INPUT,
        HERE / "requirements.txt",
        HERE / "replay.py",
        HERE / "meter.py",
        ROOT / "scripts/serving_candidate.py",
        ROOT / "reports/Wall measurements.json",
        ROOT / "data/mlperf_power.json",
        Path(__file__).resolve(),
        ROOT / "token_carbon.py",
    ]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    for fn in (rp.report.estimate_call, rp.report.estimate_response):
        hashes[f"report.py#{fn.__name__}"] = hashlib.sha256(
            inspect.getsource(fn).encode()
        ).hexdigest()
    meta = dict(gramly=rp.tc.__version__, ecologits=ECO, green_ai=GREEN, sha256=hashes)
    saved = {}
    if native:
        verify_packages()
    else:
        previous = json.loads(OUTPUT.read_text())
        old = previous["manifest"]
        if any(old[key] != meta[key] for key in ("ecologits", "green_ai")) or any(
            old["sha256"][k] != v
            for k, v in hashes.items()
            if k.startswith(("fixtures/", "studies/"))
        ):
            raise SystemExit("Peer inputs changed. Rebuild with --native")
        saved = {c["id"]: c for c in previous["cases"]}
    rows = []
    for case in cases():
        r = rp.Request.read(case["response"])
        batch = 64 if case["track"] == "controlled" else None
        results = {}
        for name, adapter in rp.ADAPTERS.items():
            if native or name == "Gramly":
                results[name] = stable(rp.profile(adapter, r, batch))
            else:
                prior = saved[case["id"]]
                if prior["response"] != case["response"] or prior.get("params_b") != (
                    list(rp.tc.MODELS[r.model]) if batch else None
                ):
                    raise SystemExit("Case changed. Rebuild with --native")
                results[name] = prior["results"][name]
        if any("unsupported" in result for result in results.values()):
            raise SystemExit(
                f"Unsupported standing case {case['id']}. Review coverage before publishing."
            )
        if batch:
            case["params_b"] = list(rp.tc.MODELS[r.model])
            case["law"] = stable(rp.decode_pair(r, batch, results["Gramly"]))
        case.update(results=results, pairs=stable(rp.explain(results)))
        rows.append(case)
    return dict(
        manifest=meta,
        cases=rows,
        wall=stable(meter.benchmark(None if native else previous["wall"])),
    )


def artifacts(data):
    encoded = json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    yield OUTPUT, json.dumps(data, indent=2, allow_nan=False) + "\n"
    csv_out = io.StringIO()
    fields = [
        "a",
        "b",
        "percent",
        "delta_wh",
        "prompt_wh",
        "cache_wh",
        "batch_wh",
        "residual_wh",
    ]
    writer = csv.writer(csv_out, lineterminator="\n")
    writer.writerow(["id", "track", *fields])
    for row in data["cases"]:
        for pair in row["pairs"]:
            writer.writerow([row["id"], row["track"], *(pair.get(k) for k in fields)])
    yield OUTPUT.with_suffix(".csv"), csv_out.getvalue()
    template = (HERE / "compare.html").read_text(encoding="utf-8")
    yield (
        ROOT / "docs/compare.html",
        template.replace("DATA_HERE", encoded.replace("<", r"\u003c")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="run prompt and cache counterfactuals with --jsonl",
    )
    parser.add_argument(
        "--native",
        action="store_true",
        help="rerun pinned peers instead of reading their snapshot",
    )
    parser.add_argument("--case", help="print just this case as JSON")
    parser.add_argument(
        "--jsonl", action="store_true", help="read finalized responses on stdin"
    )
    parser.add_argument(
        "--estimators", default="Gramly", help="comma-separated names for --jsonl"
    )
    args = parser.parse_args()
    if args.jsonl:
        for line in sys.stdin:
            results = rp.compare(
                json.loads(line), args.estimators.split(","), explain_gap=args.explain
            )
            print(json.dumps(results, allow_nan=False), flush=True)
        return
    data = build(args.native)
    if args.case:
        for row in data["cases"]:
            if row["id"] == args.case:
                print(json.dumps(row, indent=2))
                return
        parser.error("unknown case")
    for path, content in artifacts(data):
        if args.check:
            if path.read_text(encoding="utf-8") != content:
                raise SystemExit(
                    f"Stale {path.name}. Run scripts/build_comparison.py --native"
                )
        else:
            path.write_text(content, encoding="utf-8")
    print(
        len(data["cases"]), "cases,", "native replay" if args.native else "frozen peers"
    )


if __name__ == "__main__":
    main()
