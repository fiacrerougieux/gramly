"""Offline publisher holdouts, architecture ablations and wall sensitivity replay."""

import argparse
import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import token_carbon as tc
from scripts import validate_model as vm, validate_wall as wall

BASE = ROOT / "research/benchmarks/architecture-v3.json"
REPORT = ROOT / "reports/Architecture masking.md"
INPUTS = (
    "data/mlenergy_v3.json",
    "data/inferencex_power.json",
    "data/provider_hardware.json",
    "reports/Wall measurements.json",
)
RULES = {
    "dense": "ML.ENERGY measured H100/B200 lm-arena-chat without known artefacts",
    "moe": "InferenceX routed models with measured GPU p50 excluding MI325X fp4",
    "mask": "Same ML.ENERGY rules as dense, including sparse models. Keep all batch and GPU counts.",
    "folds": "Leave one lower-case publisher out, including in auxiliary fits. Inner publisher holdouts set absolute log residual p90.",
    "wall": "All six MLPerf MaxQ runs, 500 input tokens, FP8, no idle uplift or PUE. Never fit.",
    "selection": "Retrospective only. GPQA excluded, previously inspected. No untouched publisher reserve.",
}


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def eligible(rows):
    return [
        r
        for r in rows
        if r["basis"] == "gpu_measured"
        and not r.get("known_artefact")
        and r["task"] == "lm-arena-chat"
        and r["gpu_model"] in {"H100", "B200"}
    ]


def publisher(r):
    return r["model_id"].split("/")[0].lower()


def snapshot():
    ml, ix = load(INPUTS[0])["rows"], load(INPUTS[1])["models"]
    cv = vm.run_grouped_cv(ml, ix)
    sets = dict(zip(("dense", "moe"), vm.grouped_rows(ml, ix)))
    sets["mask"] = [{"group": publisher(r)} for r in eligible(ml)]
    membership = {k: [r["group"] for r in rows] for k, rows in sets.items()}
    return dict(
        version=3,
        rules=RULES,
        inputs={p: digest(p) for p in INPUTS},
        membership=membership,
        grouped=cv,
    )


def serial(data):
    # Avoid treating last-bit differences in libm as model changes.
    return (
        json.dumps(
            json.loads(json.dumps(data), parse_float=lambda x: round(float(x), 10)),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def freeze():
    data = snapshot()
    data["implementation"] = {
        p: digest(p)
        for p in (
            "scripts/validate_model.py",
            "scripts/validate_wall.py",
            "token_carbon.py",
        )
    }
    with BASE.open("x", encoding="utf-8") as f:
        f.write(serial(data))


def compare(current, baseline):
    for field in ("version", "rules", "inputs", "membership"):
        if current[field] != baseline[field]:
            raise ValueError(
                f"Benchmark {field} changed. Preserve the frozen file and define a new version."
            )
    return {
        name: {
            k: round(row[k], 10) - baseline["grouped"][name][k]
            for k in ("median_factor", "bias", "hits", "width")
        }
        for name, row in current["grouped"].items()
    }


# Architecture features never include a name, outcome, duration, realised batch or power.
def features(r, mode):
    b = r["max_num_seqs"]
    x = [
        1.0,
        math.log(b),
        max(0.0, math.log(b / 64)),
        float(r["gpu_model"] == "B200"),
        math.log(r["num_gpus"]),
        math.log(vm.BPP[r["precision"]]),
    ]
    if mode == "no count":
        return x[:4] + x[5:]
    if mode == "E":
        return x
    if mode in ("active", "total"):
        return x + [math.log(r[mode + "_params_b"])]
    if mode == "D":
        return x + [float(r["total_params_b"] >= 30), float(r["total_params_b"] >= 100)]
    t, a = r["total_params_b"], r["active_params_b"]
    if mode == "C":
        return x + [math.floor(math.log2(v)) * math.log(2) for v in (t, a)]
    x += [math.log(t), math.log(a)]
    if mode == "A":
        experts, top, *_ = r["routing"] or (1, 1)
        x += [math.log(experts), math.log(top), math.log(min(experts, b * top))]
    return x


def ridge(xs, ys):
    """Solve small positive definite normal equations, unit penalty except intercept."""
    cols = list(zip(*xs))
    mat = [
        [
            sum(a * b for a, b in zip(c, d)) + int(i == j and i > 0)
            for j, d in enumerate(cols)
        ]
        + [sum(a * b for a, b in zip(c, ys))]
        for i, c in enumerate(cols)
    ]
    for i, row in enumerate(mat):
        pivot = row[i]
        mat[i] = [x / pivot for x in row]
        for j, other in enumerate(mat):
            if i != j:
                mat[j] = [x - other[i] * y for x, y in zip(other, mat[i])]
    return [r[-1] for r in mat]


def predictor(train, mode):
    if mode == "median":
        m = st.median(r["y"] for r in train)
        return lambda r: m
    if mode in ("physics", "legacy", "fallback"):

        def estimate(r):
            bits = 16 if mode == "fallback" else tc.QUANT_TO_BITS[r["precision"]]
            t, a = r["total_params_b"], r["active_params_b"]
            # Shared illustrative chat length. No trace-specific response or KV telemetry.
            e = tc.energy(
                t,
                a,
                400,
                0,
                quant_bits=bits,
                uncached_in_tokens=300,
                batch=tc.BATCH if mode == "fallback" else r["max_num_seqs"],
                use_ecologits_decode=mode != "physics",
                routing=r["routing"] if mode == "physics" else None,
            )
            return (
                e.gpu_wh
                * (3600 / 400)
                * tc._hw_mult(r["gpu_model"].lower(), a < t, bits)[1]
            )

        return estimate
    if mode in ("ensemble", "blind fallback"):
        fit = predictor(train, "B" if mode == "ensemble" else "fallback")
        sizes = sorted({(r["total_params_b"], r["active_params_b"]) for r in train})
        return lambda r: st.geometric_mean(
            fit(dict(r, total_params_b=t, active_params_b=a)) for t, a in sizes
        )
    # Penalised publisher intercepts for training only. An unseen group has zero offset.
    levels = sorted({r["group"] for r in train}) if mode == "hierarchical" else []
    xs = [features(r, mode) + [float(r["group"] == g) for g in levels] for r in train]
    weights = ridge(xs, [math.log(r["y"]) for r in train])[
        : len(features(train[0], mode))
    ]
    return lambda r: math.exp(sum(w * x for w, x in zip(weights, features(r, mode))))


def masked(rows):
    groups = sorted({publisher(r) for r in rows})
    sample = []
    for r in rows:
        fields = {
            k: r[k]
            for k in (
                "gpu_model",
                "num_gpus",
                "max_num_seqs",
                "precision",
                "total_params_b",
                "active_params_b",
            )
        }
        fields.update(
            group=publisher(r),
            routing=None if r["is_dense"] else tc.MOE_ROUTING[r["openrouter_id"]],
            y=r["energy_per_token_joules"],
        )
        sample.append(fields)
    # Strip labels and training-only group identifiers before every held-out call.
    inputs = [
        {k: v for k, v in row.items() if k not in ("group", "y")} for row in sample
    ]
    pairs = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(rows):
        key = (r["openrouter_id"], r["num_gpus"], r["precision"], r["max_num_seqs"])
        pairs[key][r["gpu_model"]].append(i)
    matched = [tuple(p.values()) for p in pairs.values() if len(p) == 2]
    results = {}
    for mode in (
        "A",
        "B",
        "C",
        "D",
        "E",
        "active",
        "total",
        "ensemble",
        "median",
        "legacy",
        "physics",
        "hierarchical",
        "no count",
        "fallback",
        "blind fallback",
    ):
        pred = {}
        widths, errors, by_group = [], [], {}
        for held in groups:
            train = [r for r, raw in zip(sample, rows) if publisher(raw) != held]
            fit = predictor(train, mode)
            inner_errors = []
            for inner in groups:
                if inner == held:
                    continue
                sub = predictor(
                    [
                        r
                        for r, raw in zip(sample, rows)
                        if publisher(raw) not in (inner, held)
                    ],
                    mode,
                )
                inner_errors.extend(
                    abs(math.log(sub(inputs[i]) / sample[i]["y"]))
                    for i, raw in enumerate(rows)
                    if publisher(raw) == inner
                )
            radius = sorted(inner_errors)[math.ceil(0.9 * len(inner_errors)) - 1]
            ratios = []
            for i, raw in enumerate(rows):
                if publisher(raw) != held:
                    continue
                r = sample[i]
                pred[i] = fit(inputs[i])
                ratios.append(pred[i] / r["y"])
                widths.append(radius)
                errors.append(math.log(ratios[-1]))
            by_group[held] = vm._group_metrics(ratios)
        # A tie abstains. Split its counterfactual cost equally across both choices.
        credit, regret, ties = [], [], 0
        for left, right in matched:
            i, j = left[0], right[0]
            a, b = (st.mean(sample[k]["y"] for k in side) for side in (left, right))
            if a == b:
                continue
            if pred[i] == pred[j]:
                ties += 1
                credit.append(0.5)
                regret.append(abs(a - b) / 2)
            else:
                chosen = a if pred[i] < pred[j] else b
                credit.append(int(chosen == min(a, b)))
                regret.append(chosen - min(a, b))
        results[mode] = dict(
            median=st.median(math.exp(abs(v)) for v in errors),
            bias=math.exp(st.mean(errors)),
            male=st.mean(map(abs, errors)),
            groups=by_group,
            coverage=st.mean(abs(e) <= w for e, w in zip(errors, widths)),
            width=math.exp(2 * st.mean(widths)),
            pairs=len(credit),
            ties=ties,
            accuracy=st.mean(credit),
            wrong=len(credit) - sum(credit) - ties / 2,
            regret=st.mean(regret),
        )
    return results


def wall_replay():
    result = []
    for r in load(INPUTS[3]):
        measured = r["mean_w"] / r["tokens_s"]
        lo, default, hi = wall.predict(r)
        limit = wall.predict(r, batch=r["configured_batch"])[1]
        power = wall.node_power(r, False) / wall.node_power(r, True)
        result.append(
            dict(
                run=f"{r['gpu']} {r['model']} {r['scenario']}",
                ratio=default / measured,
                batch=default / limit,
                cap=power,
                residual=limit / power / measured,
                floor=wall.midpoint_floor(r) / measured,
                covered=lo <= measured <= hi,
                lower_bound=r["mean_w"] / (8 * r["cap_w"]),
            )
        )
    return result


def hardware_checks():
    cells = defaultdict(lambda: defaultdict(list))
    for r in load(INPUTS[0])["rows"]:
        if (
            r["basis"] != "gpu_measured"
            or r.get("known_artefact")
            or r["is_dense"]
            or r["max_num_seqs"] != 64
        ):
            continue
        key = (r["model_id"], r["precision"], r["task"], r["num_gpus"])
        cells[key][r["gpu_model"]].append(r["energy_per_token_joules"])
    return [
        st.mean(v["B200"]) / st.mean(v["H100"])
        for v in cells.values()
        if "B200" in v and "H100" in v
    ]


def tasks():
    from scripts import pareto_study as ps

    models = ps.load_dataset()["models"]
    ratios = {}
    for spec in ps.MODEL_SPECS:
        if not spec["open_weight"]:
            continue
        rows = list(models[spec["key"]]["instances"].values())
        output = [
            st.mean(
                sum(t[2] for t in v["turns"]) for v in rows if v["resolved"] == solved
            )
            for solved in (False, True)
        ]
        ratios[spec["key"]] = output[0] / output[1]
    first, second = (models["claude-4.5-" + k]["instances"] for k in ("sonnet", "opus"))
    if first.keys() != second.keys():
        raise ValueError("Unpaired task IDs")
    failed = [i for i in first if not first[i]["resolved"]]
    extra = sum(second[i]["output_tokens"] for i in failed)
    solved = len(first) - len(failed) + sum(second[i]["resolved"] for i in failed)
    return dict(
        failure_ratios=ratios,
        n=len(first),
        cascade_solved=solved,
        cascade=(sum(v["output_tokens"] for v in first.values()) + extra) / solved,
        opus=sum(v["output_tokens"] for v in second.values())
        / sum(v["resolved"] for v in second.values()),
    )


def routes():
    import router

    result = {}
    with tc.grid.offline_mode(True, pinned=True):
        for m, eps in load("data/openrouter_endpoints_snapshot.json")["models"].items():
            if m not in tc.MODELS:
                continue
            scores = router.rank_endpoints(
                eps,
                model=m,
                strategy="high",
                prompt_tokens=1500,
                output_tokens=500,
                rank_by="carbon",
            )
            if len(scores) < 2:
                continue
            a, b = scores[0], min(scores, key=lambda x: x.task_cost_usd)
            delta = b.carbon_g_mid - a.carbon_g_mid
            result[m] = dict(
                n=len(scores),
                score=router.confidence_tie_set(scores)["min_prob_lower"],
                cost=1e6 * (a.task_cost_usd - b.task_cost_usd) / delta
                if delta > 0
                else None,
            )
    return result


def audit():
    import csv

    records = []
    missing = []
    for name in (
        "Proprietary inference energy",
        "Server and facility electricity",
        "Hardware and precision scaling",
        "Routing and portfolio uncertainty",
        "Task completion and rebound",
    ):
        path = ROOT / "research_notes" / name / "evidence_inventory.json"
        rows = load(path)["records"]
        ids = {r["id"] for r in rows}
        with path.with_suffix(".csv").open(encoding="utf-8", newline="") as f:
            table = list(csv.DictReader(f))
        if len(ids) != len(rows) or len(table) != len(rows):
            raise ValueError(name)
        for r, row in zip(rows, table):
            missing.extend((r["id"], k) for k in sorted(row.keys() - r.keys()))
            flat = {
                k: ("; ".join(v) if isinstance(v, list) else v or "")
                for k, v in r.items()
            }
            if (
                not set(r["overlaps_with"]) <= ids
                or not flat.keys() <= row.keys()
                or any(row[k] != flat.get(k, "") for k in row)
            ):
                raise ValueError(r["id"])
        records.extend(rows)
    return dict(
        n=len(records), urls=len({r["direct_url"] for r in records}), missing=missing
    )


def study():
    snap = snapshot()
    delta = compare(snap, load(BASE))
    return dict(
        delta=delta,
        grouped=snap["grouped"],
        mask=masked(eligible(load(INPUTS[0])["rows"])),
        wall=wall_replay(),
        hardware=hardware_checks(),
        tasks=tasks(),
        routing=routes(),
        inventories=audit(),
        silicon={
            a["id"]: a["meter_shares"]["active_silicon"]
            for a in load("data/dc_power_hierarchy.json")["archetypes"]
        },
    )


def markdown(s):
    lines = [
        "# What does hiding architecture cost?",
        "",
        "Retrospective v3 study. Run `python3 scripts/no_network.py -- python3 scripts/architecture_study.py --check`. "
        "Use `--json` for fold metrics and `--write` to regenerate this report. "
        "See the [six-memo audit](../research/benchmarks/evidence-review.md).",
        "",
        "## Frozen research baseline",
        "",
        "Version 3 was frozen on 1 January 2027, when the InferenceX file gained its readings at 64 requests at once. This study doesn't use them, so its fits equal "
        "those of [version 2](../research/benchmarks/architecture-v2.json). Version 2 was frozen the same day, after we corrected InferenceX readings that left out the GPUs reading the prompt "
        "and took in its newer runs. [Version 1](../research/benchmarks/architecture-v1.json) is kept unchanged. Its results used the old readings.",
        "",
        "The [v3 reference](../research/benchmarks/architecture-v3.json) records input and source hashes, "
        "ordered publisher membership, fits and inner-fold bands. Training uses every other publisher. "
        "The dense auxiliary fit also excludes the held publisher. "
        "Changes to inputs or splits stop comparison. Delta is current minus frozen median factor.",
        "",
        "| GPU set | Rows | Publishers | Median factor | Bias | Coverage | Width | Seen n / factor | Unseen n / factor | Delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in s["grouped"].items():

        def subgroup(g):
            return f"{g['n']} / {g['median_factor']:.3f}" if g["n"] else "0 / n.a."

        lines.append(
            f"| {k} | {v['n']} | {len(v['folds'])} | {v['median_factor']:.3f} | {v['bias']:.3f} "
            f"| {v['hits'] / v['n']:.1%} | {v['width']:.2f} | {subgroup(v['seen'])} | {subgroup(v['unseen'])} "
            f"| {s['delta'][k]['median_factor']:+.3f} |"
        )
    masks = s["mask"]
    a, b, e, hidden = (masks[k] for k in ("A", "B", "E", "no count"))
    n = sum(g["n"] for g in a["groups"].values())
    lines += [
        "",
        "## Architecture masking",
        "",
        f"On {n} ML.ENERGY chat runs, median error rose from {b['median']:.2f}× with both sizes "
        f"to {e['median']:.2f}× without sizes and {hidden['median']:.2f}× when GPU count was hidden too. "
        "GPU count can reveal model size indirectly. These results cannot establish proprietary API accuracy.",
        "",
        "This is a separate pooled dense and MoE experiment. The baseline above uses InferenceX for MoE. "
        "Keep measured H100 and B200 rows, excluding known artefacts. Leave each publisher out across all its "
        "models, precisions and batch sizes. GPQA has already been inspected and cannot serve as an untouched reserve.",
        "",
        "Fit log GPU joules/output token by ridge regression (unit penalty, free intercept). "
        "Deployment inputs are GPU type, log GPU count, log bytes per weight and log configured batch with a hinge at 64. "
        "No realised throughput, duration, average batch, names or measured power enter these predictors.",
        "",
        "- A adds log total and active parameters, expert count, top-k and an upper bound on experts touched. "
        "It is the richest available feature set, with no kernel or interconnect telemetry.",
        "- B retains both sizes. C gives only their powers-of-two bins. D uses broad total-size classes "
        "(30B and 100B cutoffs) as a synthetic sensitivity. No independent capability label exists here. "
        "D intentionally reveals some size information. E has deployment inputs alone.",
        "- Active and total use one log size. Hierarchical adds penalised training publisher intercepts to B "
        "with zero offset at test. Ensemble averages B predictions geometrically over distinct training size pairs. "
        "Median uses training outcomes alone.",
        "- Physics and legacy call the existing routing-aware and EcoLogits kernels at recorded precision and batch. "
        "Fallback uses EcoLogits at 16 bits and batch 64. Blind fallback averages over training sizes. "
        "All four use 300 input and 400 output tokens as a common scenario, not a transcript reconstruction. "
        "These fixed references can reuse prior calibration data and are not independently trained competitors.",
        "",
        "Factor is median multiplicative error. Bias is geometric predicted/measured. MALE is mean absolute log error. "
        "Worst is the largest publisher median. Inner publisher holdouts set the 90th percentile absolute log error. "
        "Coverage counts outer hits and width is geometric upper/lower. Few correlated publishers limit generalisation.",
        "",
        "| Inputs | Factor | Bias | MALE | Worst | Coverage | Width | Pair accuracy | Wrong | Ties | Regret J/token |",
        "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k, v in masks.items():
        worst = max(v["groups"], key=lambda g: v["groups"][g]["median_factor"])
        lines.append(
            f"| {k} | {v['median']:.3f} | {v['bias']:.3f} | {v['male']:.3f} "
            f"| {worst} {v['groups'][worst]['median_factor']:.2f} | {v['coverage']:.1%} "
            f"| {v['width']:.2f} | {v['accuracy']:.1%} | {v['wrong']:.0f} | {v['ties']} | {v['regret']:.4f} |"
        )
    lines += [
        "",
        f"Compare {a['pairs']} H100/B200 pairs at matched model, GPU count, precision and batch. "
        "Average repeated readings per device. Ties get half credit and half the absolute energy difference. "
        "Regret averages excess GPU joules per output token over all pairs. At fixed grid and overhead it is proportional "
        "to operational carbon regret. No endpoint location or facility energy was observed.",
        "",
        f"A picks the lower-energy GPU {a['accuracy']:.1%} of the time versus {b['accuracy']:.1%} for B, "
        f"but incurs {a['regret']:.4f} versus {b['regret']:.4f} J/token regret. "
        "One GPU indicator cannot model workload-dependent reversals within a fold. Test interactions on new families before promotion.",
        "",
        "## Whole-server AC sensitivity",
        "",
        "Divide measured AC watts by measured output tokens/second. Use the [wall protocol](Wall%20validation.md) "
        "at default batch and at each configured limit. The power scenario divides reference by capped model watts "
        "at fixed throughput. Residual divides the original ratio by both assumed factors.",
        "",
        "| Run | Default/measured | Batch | Power | Residual | Floor/measured |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    keys = ("ratio", "batch", "cap", "residual", "floor")
    means = {k: st.geometric_mean(r[k] for r in s["wall"]) for k in keys}
    for r in s["wall"] + [dict(run="Geometric mean", **means)]:
        lines.append(
            "| " + r["run"] + " | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |"
        )
    routes = s["routing"]
    t = s["tasks"]
    inv = s["inventories"]
    shares = s["silicon"]
    lines += [
        "",
        f"Default bands cover {sum(r['covered'] for r in s['wall'])}/{len(s['wall'])}. "
        "The product reconstructs the discrepancy by definition. Configured batch is a ceiling. "
        "AC watts divided by eight GPU caps gives a conditional lower bound on AC/GPU "
        f"({st.geometric_mean(r['lower_bound'] for r in s['wall']):.3f}× geometric mean). "
        "Actual GPU draw and batch occupancy were unobserved. The residual cannot identify precision, engine or host effects.",
        "",
        "## Other memo checks",
        "",
        f"- The {inv['n']} inventory rows have {inv['urls']} distinct direct URL strings. "
        "Missing JSON fields (blank CSV cells): "
        + ", ".join(f"`{i}` (`{k}`)" for i, k in inv["missing"])
        + ".",
        "- Sparse B200/H100 GPU energy ratios at batch 64 across tasks, matched on checkpoint, workload, precision and device count: "
        + ", ".join(f"{v:.3f}" for v in sorted(s["hardware"]))
        + ".",
        f"- Pinned high strategy, 1,500 input and 500 output tokens: {len(routes)} models and "
        f"{sum(v['n'] for v in routes.values())} endpoints. {sum(v['score'] < 0.85 for v in routes.values())} "
        "models fall below the 85% pairwise threshold. The implied incremental costs per attributed tonne are "
        f"${routes['google/gemma-3-12b-it']['cost']:,.0f} for Gemma 12B and "
        f"${routes['mistralai/mistral-nemo']['cost']:,.0f} for Mistral Nemo.",
        f"- Across {len(t['failure_ratios'])} open-weight models, mean failed/successful output tokens range from "
        f"{min(t['failure_ratios'].values()):.2f}× to {max(t['failure_ratios'].values()):.2f}×. "
        f"Pairing Sonnet then Opus on failures resolves {t['cascade_solved']}/{t['n']} in replay at "
        f"{t['cascade']:,.0f} output tokens/resolution versus {t['opus']:,.0f} for Opus alone.",
        f"- The hierarchy assigns {shares['dgx_h100_air']:.1%} and {shares['gb200_nvl72_liquid']:.1%} "
        "of illustrative utility input to active silicon on air H100 and liquid GB200 respectively.",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    for name in ("freeze", "check", "write", "json"):
        actions.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    results = study()
    if args.json:
        print(serial(results), end="")
        return
    report = markdown(results)
    if args.write:
        REPORT.write_text(report, encoding="utf-8")
    elif args.check:
        if REPORT.read_text(encoding="utf-8") != report:
            raise SystemExit("Architecture masking report differs from offline replay")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
