"""Pinned external traces. Read data members only, never run upstream scripts."""

from bisect import bisect_right
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys
import tarfile
from unittest.mock import patch

import router
import token_carbon as tc
from studies.transfer.audit import folds, metrics, restrict

SHA = "6cf7a4899ba570676f5e112c0dbc6793b6c3056b278a0cc52e828541541b70af"
CHIPS = ("h200", "mi300x")
BITS = {"8b_stock": 16, "70b-fp8_stock": 8, "gptoss120b_stock": 4}


def windows(trace, seconds):
    """Exact extrema with left-held power. A moving integral changes slope only at knots."""
    times, watts = zip(*trace)
    if not all(math.isfinite(t) and 0 < w < math.inf for t, w in trace):
        raise ValueError("invalid reading")
    sums = [0.0]
    for a, b, w in zip(times, times[1:], watts):
        if not 0 < b - a <= 1.5:
            raise ValueError("sample gap")
        sums.append(sums[-1] + (b - a) * w)
    if not 0 < seconds <= times[-1] - times[0]:
        raise ValueError("duration")

    def integral(t):
        i = bisect_right(times, t) - 1
        return sums[i] + watts[i] * (t - times[i])

    values = [
        integral(x + seconds) - integral(x)
        for t in times
        for x in (t, t - seconds)
        if times[0] <= x <= times[-1] - seconds
    ]
    return min(values), max(values)


def pairs(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("archive digest")
    with tarfile.open(path) as tar:
        prefix = tar.getnames()[0].split("/")[0]

        def read(name):
            return tar.extractfile(prefix + "/" + name).read().decode()

        if (
            len(
                {
                    tuple(read(c + "/results/model_hashes.txt").splitlines()[3:])
                    for c in CHIPS
                }
            )
            != 1
        ):
            raise ValueError("model hashes")
        for name in sorted(tar.getnames()):
            match = re.fullmatch(
                prefix
                + "/h200/results/serve/(.*_stock)/isl(\\d+)_osl(\\d+)_c(\\d+).json",
                name,
            )
            if not match:
                continue
            lane = match[1]
            prompt, out, cap = map(int, match.groups()[1:])
            readings = []
            for chip in CHIPS:
                stem = name.split("/", 1)[1].replace("h200/", chip + "/")[:-5]
                d = json.loads(read(stem + ".json"))
                n = d["completed"]
                if (
                    d["failed"]
                    or n != d["num_prompts"]
                    or n <= 0
                    or d["max_concurrency"] != cap
                    or d["total_output_tokens"] != out * n
                    or d["total_input_tokens"] != prompt * n
                ):
                    raise ValueError(stem)
                trace = [
                    (float(r["t_s"]), float(r["power_w"]))
                    for r in csv.DictReader(read(stem + ".telemetry.csv").splitlines())
                ]
                lo, hi = windows(trace, d["duration"])
                readings.append(
                    (
                        d["model_id"].lower(),
                        n,
                        lo / (out * n),
                        hi / (out * n),
                        d["max_concurrent_requests"],
                    )
                )
            if readings[0][:2] != readings[1][:2]:
                raise ValueError("unequal work")
            yield readings[0][0], BITS[lane], prompt, out, cap, readings


def forecast(model, bits, prompt, out, cap, chip, kind):
    total, active = tc.MODELS[model]
    ls, _ = tc.model_context_profile(model, total, active)
    duration = tc._pred_duration_s(active, out, prompt, 0, bits, ls)
    refs = restrict("baseline" if kind == "cap" else kind, chip, model, bits)
    with patch.object(tc, "INFERENCEX_POWER", refs):
        p = tc.estimate_it_energy(
            model,
            None,
            total,
            active,
            out,
            prompt,
            0,
            duration,
            bits,
            "user",
            False,
            hardware=chip,
            apply_idle=False,
            batch=cap if kind == "cap" else None,
        )
    if (p.get("implied_gpu_power_share") or 0) > 1:
        raise ValueError("power veto required")
    if p["energy_basis"] == "it_modeled":
        raise ValueError("no GPU basis")
    ratio = (
        tc.hw_it_to_gpu_ratio(p["inferencex_row"]["gpu_family"])
        if "gpu_measured" in p["energy_basis"]
        else tc.IT_TO_GPU_RATIO
    )
    return tuple(p["it_wh_" + q] * 3600 / out / ratio for q in ("low", "mid", "high"))


def endpoint(model, bits, chip, band, grid, load):
    a, b, c = [x / 3600 for x in band]
    return router.EndpointScore(
        chip,
        chip,
        str(bits),
        model=model,
        hardware_class=chip,
        batch=load,
        pue_low=1,
        pue=1,
        pue_high=1,
        intensity_low=grid,
        intensity_mid=grid,
        intensity_high=grid,
        it_wh_low=a,
        it_wh_mid=b,
        it_wh_high=c,
        energy_wh_low=a,
        energy_wh_mid=b,
        energy_wh_high=c,
        carbon_g_low=a * grid / 1000,
        carbon_g_mid=b * grid / 1000,
        carbon_g_high=c * grid / 1000,
    )


def route(data, predictions, grids, cap_proxy):
    results = []
    accepted = 0
    for (model, bits, _, _, cap, readings), bands in zip(
        data, predictions, strict=True
    ):
        (a, b), (c, d) = [
            (r[2] * g / 100, r[3] * g / 100) for r, g in zip(readings, grids)
        ]
        truth = int(d < a)
        y = [(a + b) / 2, (c + d) / 2]
        scores = [
            endpoint(model, bits, h, p, g, cap if cap_proxy else tc.BATCH)
            for h, p, g in zip(CHIPS, bands, grids)
        ]
        order = sorted(scores, key=router._sort_key_for("carbon", "high"))
        vote = router.confidence_tie_set(order)
        accepted += int(not vote["abstain"])
        if not (b < c or d < a):
            continue

        def pick(x, z):
            return 0.5 if x == z else int(z < x)

        actions = [
            0.5,
            pick(*grids),
            pick(*(s.it_wh_mid for s in scores)),
            pick(*(s.carbon_g_mid for s in scores)),
            pick(*(s.carbon_g_high for s in scores)),
            truth,
            None if vote["abstain"] else scores.index(order[0]),
        ]
        results.append((truth, y, actions, router.paired_prob_lower(*scores)))
    print(
        "grid",
        grids,
        "all picks",
        accepted,
        "decisive",
        len(results),
        "H wins",
        sum(1 - t for t, *_ in results),
        "Brier",
        round(mean((p - (1 - t)) ** 2 for t, _, _, p in results), 4),
    )
    for i, name in enumerate(
        ("equal/random", "grid", "energy", "mid", "upper", "oracle", "router")
    ):
        losses = []
        for t, y, actions, _ in results:
            if (choice := actions[i]) is not None:
                err = abs(choice - t)
                regret = err * abs(y[0] - y[1])
                losses.append((1 - err, regret, regret / min(y)))
        if losses:
            acc, j, rel = zip(*losses)
            print(
                name,
                len(acc),
                *(
                    round(v, 5)
                    for v in (
                        mean(acc),
                        2 * mean(acc) - 1,
                        mean(j),
                        mean(rel),
                        max(rel),
                        max(j),
                    )
                ),
            )
        else:
            print(name, "all abstain")


def main(path):
    data = list(pairs(path))
    print(
        "pairs",
        len(data),
        "peak vs cap",
        Counter((r[4] > cap) - (r[4] < cap) for *_, cap, rs in data for r in rs),
    )
    for kind in ("baseline", "exact", "analytical", "cap"):
        bands = [[forecast(*row[:-1], chip, kind) for chip in CHIPS] for row in data]
        points = [
            (*p, r[2], r[3])
            for row, ps in zip(data, bands)
            for p, r in zip(ps, row[-1])
        ]
        rows = [(l, m, h, (a + b) / 2) for l, m, h, a, b in points]
        print(
            kind,
            metrics(rows),
            "edges",
            *[metrics([(*x[:3], x[i]) for x in points])[3] for i in (3, 4)],
        )
        print(
            "timing factor bounds",
            *[
                round(
                    math.exp(
                        median(
                            fn(abs(math.log(m / a)), abs(math.log(m / b)))
                            if fn == max or not a <= m <= b
                            else 0
                            for _, m, _, a, b in points
                        )
                    ),
                    4,
                )
                for fn in (min, max)
            ],
        )
        print(
            "coverage bounds",
            mean(l <= a and b <= h for l, m, h, a, b in points),
            mean(l <= b and a <= h for l, m, h, a, b in points),
        )
        for groups in (
            [row[0].split("/")[0] for row in data for _ in CHIPS],
            [row[0] for row in data for _ in CHIPS],
            list(CHIPS) * len(data),
            [row[4] == 1 for row in data for _ in CHIPS],
        ):
            print(
                "fold",
                metrics(folds(rows, groups)),
                {
                    g: metrics([r for r, k in zip(rows, groups) if k == g])[3]
                    for g in sorted(set(groups))
                },
            )
        for grids in ((100, 100), (100, 200), (200, 100)):
            route(data, bands, grids, kind == "cap")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
