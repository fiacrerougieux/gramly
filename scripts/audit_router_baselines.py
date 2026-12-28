#!/usr/bin/env python3
"""Live & snapshot audit comparing full-carbon routing against grid-only, cheapest, and speed baselines.

Usage:
    python3 scripts/audit_router_baselines.py --write-report
    python3 scripts/audit_router_baselines.py --save-snapshot --write-report
    python3 scripts/audit_router_baselines.py --offline --write-report   # also writes the manifest
    python3 scripts/audit_router_baselines.py --verify                   # rebuild the published audit offline

An offline report comes with a manifest (`reports/Router baseline audit.manifest.json`): the
workload, the snapshot and estimator input hashes, the code revision, the hashes of the source files
that ran (so a manifest written from a modified tree still says which bytes produced it) and a digest
of the result. `--verify` reruns the audit offline from repository files only. It checks the
result digest, inputs, headline and complete rendered report, and reports source drift. A matching digest
from changed inputs is "inputs_changed", because the published report no longer records what it was
made from. Changed source files with a matching digest are reported but do not fail the check.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import statistics
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import provenance
import router
import token_carbon as tc

DEFAULT_SNAPSHOT = ROOT / "data" / "openrouter_endpoints_snapshot.json"
DEFAULT_REPORT = ROOT / "reports" / "Router baseline audit.md"
DEFAULT_MANIFEST = ROOT / "reports" / "Router baseline audit.manifest.json"
MANIFEST_VERSION = 2
# Source files whose bytes decide the audit's numbers, hashed into the manifest.
AUDIT_SOURCES = ("token_carbon.py", "grid.py", "router.py", "provenance.py", "scripts/audit_router_baselines.py")


def _rel(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def result_digest(audit: dict) -> str:
    """Digest of the audit's numbers, without the run date."""
    return provenance.digest({k: v for k, v in audit.items() if k != "generated"})


def _headline(audit: dict) -> dict:
    summary = audit["summary_high"]
    if not summary["n_models"]:
        raise ValueError("The audit needs at least one model with two eligible endpoints.")
    return {
        "strategy": "high", "n_models": summary["n_models"], "n_abstain": summary["n_abstain"],
        "threshold": audit["models"][0]["high"]["abstention"]["threshold"],
        "n_interval_overlaps_all": summary["n_interval_overlaps_all"],
    }


def _snapshot_note(snapshot: Path, checked: str) -> str:
    return f"saved snapshot `{snapshot.name}` (fetched {checked}), annual grid averages"


def build_manifest(audit: dict, snapshot: Path) -> dict:
    snap_meta = json.loads(snapshot.read_text()).get("_meta", {})
    return {
        "manifest_version": MANIFEST_VERSION,
        "generated": audit["generated"],
        "command": "python3 scripts/audit_router_baselines.py --offline --write-report",
        "workload": audit["workload"],
        "grid": "annual average (offline)",
        "snapshot": {"path": _rel(snapshot), "checked": snap_meta.get("checked"),
                     "sha256": provenance.file_sha256(snapshot)},
        "provenance": provenance.record(),
        "sources": provenance.input_hashes(AUDIT_SOURCES),
        "result_digest": result_digest(audit),
        "headline": _headline(audit),
    }


def verify_manifest(manifest_path: Path = DEFAULT_MANIFEST, report_path: Path = DEFAULT_REPORT) -> dict:
    """Replay the recorded workload, including the published headline and Markdown.

    Restore the publication date and estimator version for a date-independent comparison.
    Input drift takes precedence over result drift. A source change alone is advisory.
    """
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    snapshot = ROOT / man["snapshot"]["path"]
    now = provenance.record()
    changed = provenance.changed_inputs(man["provenance"], now)
    snap = json.loads(snapshot.read_text(encoding="utf-8"))
    checked = snap["_meta"]["checked"]
    if provenance.file_sha256(snapshot) != man["snapshot"]["sha256"] or checked != man["snapshot"]["checked"]:
        changed.append(man["snapshot"]["path"])
    audit = run_audit(snap["models"],
                      prompt_tokens=man["workload"]["prompt_tokens"],
                      output_tokens=man["workload"]["output_tokens"], offline_grid=True)
    got = result_digest(audit)
    output_matches = got == man["result_digest"]
    headline = _headline(audit)
    headline_matches = headline == man.get("headline")
    rendered = render_markdown({**audit, "generated": man["generated"]}, _snapshot_note(snapshot, checked),
                               version=man["provenance"]["estimator_version"])
    report_matches = report_path.is_file() and report_path.read_text(encoding="utf-8") == rendered
    rec_sources = man.get("sources")
    changed_sources = None
    if rec_sources:
        cur = provenance.input_hashes(tuple(rec_sources))
        changed_sources = sorted(k for k, v in rec_sources.items() if cur.get(k) != v)
    if changed:
        status = "inputs_changed"
    elif not output_matches:
        status = "mismatch"
    elif not headline_matches:
        status = "headline_changed"
    elif not report_matches:
        status = "report_changed"
    else:
        status = "reproduced"
    return {"status": status, "output_matches": output_matches,
            "headline": headline, "headline_matches": headline_matches, "report_matches": report_matches,
            "recorded_digest": man["result_digest"], "digest": got,
            "changed_inputs": changed, "changed_sources": changed_sources,
            "recorded_commit": man["provenance"]["code"]["commit"],
            "recorded_dirty": man["provenance"]["code"].get("dirty"),
            "commit": now["code"]["commit"]}


def fetch_catalog_ids(host: str = "https://openrouter.ai", timeout: int = 30) -> set[str]:
    url = f"{host.rstrip('/')}/api/v1/models"
    req = urllib.request.Request(url, headers={"User-Agent": "grams-per-token/0.3"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return {m["id"] for m in data.get("data", []) if isinstance(m, dict) and m.get("id")}


def fetch_all_model_endpoints(models: list[str], host: str = "https://openrouter.ai") -> dict[str, list[dict]]:
    catalog = fetch_catalog_ids(host=host)
    out: dict[str, list[dict]] = {}
    for m in models:
        if catalog and m not in catalog:
            continue
        try:
            eps = router.fetch_endpoints(m, host=host, timeout=20)
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue
        active = [e for e in eps if e.get("status") in (None, 0)]
        if active:
            out[m] = active
    return out


def run_audit(endpoints_by_model: dict[str, list[dict]], *,
              prompt_tokens: int = router.DEFAULT_PROMPT_TOKENS,
              output_tokens: int = router.DEFAULT_OUTPUT_TOKENS,
              offline_grid: bool = False) -> dict:
    orig_grid_intensity = router.tc.grid.intensity
    stack = contextlib.ExitStack()
    if offline_grid:
        # No network at all, and cloud regions resolve from the repository's own table rather than
        # this machine's cached region map, so the replay reads the same bytes everywhere.
        stack.enter_context(router.tc.grid.offline_mode(True, pinned=True))
    try:
        rows: list[dict] = []
        for model in sorted(endpoints_by_model):
            if model not in tc.MODELS:
                continue
            eps = endpoints_by_model[model]
            scored_hi = router.rank_endpoints(
                eps, model=model, strategy="high",
                prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                rank_by="carbon",
            )
            if len(scored_hi) < 2:
                continue
            cmp_hi = router.compare_policies(scored_hi, strategy="high")
            cmp_mid = router.compare_policies(scored_hi, strategy="mid")

            # Static annual-mean placement baseline (separates static geography vs. live hourly grid dynamics)
            if offline_grid:
                static_hi = {
                    **cmp_hi["full_carbon"],
                    "disagrees_with_carbon": False,
                    "attributed_carbon_mid_diff_pct": 0.0,
                    "attributed_carbon_high_diff_pct": 0.0,
                }
                static_mid = {
                    **cmp_mid["full_carbon"],
                    "disagrees_with_carbon": False,
                    "attributed_carbon_mid_diff_pct": 0.0,
                    "attributed_carbon_high_diff_pct": 0.0,
                }
            else:
                router.tc.grid.intensity = lambda *_a, **_kw: None
                try:
                    scored_static = router.rank_endpoints(
                        eps, model=model, strategy="high",
                        prompt_tokens=prompt_tokens, output_tokens=output_tokens,
                        rank_by="carbon",
                    )
                finally:
                    router.tc.grid.intensity = orig_grid_intensity
                by_tag_live = {s.tag: s for s in scored_hi}
                st_hi_tag = scored_static[0].tag
                st_mid_tag = min(scored_static, key=router._sort_key_for("carbon", "mid")).tag

                def _eval_static(st_tag: str, cmp_obj: dict) -> dict | None:
                    live_ep = by_tag_live.get(st_tag)
                    ref = cmp_obj["full_carbon"]
                    if not live_ep or not ref:
                        return None
                    out = {
                        "tag": live_ep.tag,
                        "disagrees_with_carbon": live_ep.tag != ref["tag"],
                        "carbon_g_mid": live_ep.carbon_g_mid,
                        "carbon_g_high": live_ep.carbon_g_high,
                        "task_cost_usd": live_ep.task_cost_usd,
                    }
                    if live_ep.carbon_g_mid and ref["carbon_g_mid"]:
                        out["attributed_carbon_mid_diff_pct"] = round(
                            (live_ep.carbon_g_mid - ref["carbon_g_mid"]) / live_ep.carbon_g_mid * 100.0, 2
                        )
                    if live_ep.carbon_g_high and ref["carbon_g_high"]:
                        out["attributed_carbon_high_diff_pct"] = round(
                            (live_ep.carbon_g_high - ref["carbon_g_high"]) / live_ep.carbon_g_high * 100.0, 2
                        )
                    if live_ep.task_cost_usd and ref.get("task_cost_usd") is not None and live_ep.task_cost_usd > 0:
                        out["cost_delta_pct"] = round(
                            (ref["task_cost_usd"] - live_ep.task_cost_usd) / live_ep.task_cost_usd * 100.0, 2
                        )
                    return out

                static_hi = _eval_static(st_hi_tag, cmp_hi)
                static_mid = _eval_static(st_mid_tag, cmp_mid)

            cmp_hi["static_annual"] = static_hi
            cmp_mid["static_annual"] = static_mid
            rows.append({
                "model": model,
                "n_endpoints": len(scored_hi),
                "n_pinned": sum(1 for s in scored_hi if s.pinned),
                "n_priced": sum(1 for s in scored_hi if s.task_cost_usd is not None),
                "n_with_tps": sum(1 for s in scored_hi if s.throughput_p50_tps is not None),
                "high": cmp_hi,
                "mid": cmp_mid,
            })
    finally:
        stack.close()

    def _summarize(strat_key: str) -> dict:
        n = len(rows)
        if not n:
            return {"n_models": 0}

        def _agg(policy: str) -> dict:
            applicable = [r for r in rows if r[strat_key].get(policy) is not None]
            if not applicable:
                return {"n_applicable": 0}
            dis = [r for r in applicable if r[strat_key][policy]["disagrees_with_carbon"]]
            saved_mid = [r[strat_key][policy]["attributed_carbon_mid_diff_pct"]
                         for r in dis if r[strat_key][policy].get("attributed_carbon_mid_diff_pct") is not None]
            saved_hi = [r[strat_key][policy]["attributed_carbon_high_diff_pct"]
                        for r in dis if r[strat_key][policy].get("attributed_carbon_high_diff_pct") is not None]
            saved_all_mid = [r[strat_key][policy].get("attributed_carbon_mid_diff_pct", 0.0)
                             for r in applicable if r[strat_key][policy].get("attributed_carbon_mid_diff_pct") is not None]
            cost_d = [r[strat_key][policy]["cost_delta_pct"]
                      for r in dis if r[strat_key][policy].get("cost_delta_pct") is not None]
            return {
                "n_applicable": len(applicable),
                "n_disagree": len(dis),
                "disagree_pct": round(len(dis) / len(applicable) * 100.0, 1),
                "median_mid_diff_when_disagree_pct": round(statistics.median(saved_mid), 1) if saved_mid else 0.0,
                "median_high_diff_when_disagree_pct": round(statistics.median(saved_hi), 1) if saved_hi else 0.0,
                "median_mid_diff_all_pct": round(statistics.median(saved_all_mid), 1) if saved_all_mid else 0.0,
                "median_cost_delta_when_disagree_pct": round(statistics.median(cost_d), 1) if cost_d else None,
            }

        abstain_n = sum(1 for r in rows if r[strat_key].get("abstention", {}).get("abstain"))
        overlap_all_n = sum(1 for r in rows if r[strat_key].get("abstention", {}).get("interval_overlaps_all"))
        checks = [c for r in rows if (c := r[strat_key].get("abstention", {}).get("load_check"))]
        return {
            "n_models": n,
            "total_endpoints": sum(r["n_endpoints"] for r in rows),
            "n_abstain": abstain_n,
            "abstain_pct": round(abstain_n / n * 100.0, 1),
            "n_one_host": sum(1 for r in rows if r[strat_key].get("abstention", {}).get("one_host")),
            "n_interval_overlaps_all": overlap_all_n,
            "n_load_checked": len(checks),
            "n_holds_moderate_load": sum(c["holds_at_moderate_load"] for c in checks),
            "n_holds_any_load": sum(c["holds_quiet_against_busy"] for c in checks),
            "median_flip_ratio": round(statistics.median(c["flip_ratio"] for c in checks), 2) if checks else None,
            "grid_only": _agg("grid_only"),
            "static_annual": _agg("static_annual"),
            "carbon_blind_mean": _agg("carbon_blind_mean"),
            "cheapest": _agg("cheapest"),
            "fastest": _agg("fastest"),
            "lowest_latency": _agg("lowest_latency"),
        }

    return {
        "generated": dt.date.today().isoformat(),
        "offline_grid": offline_grid,
        "workload": {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens},
        "summary_high": _summarize("high"),
        "summary_mid": _summarize("mid"),
        "models": rows,
    }


def render_markdown(audit: dict, source_note: str, *, version: str = tc.__version__) -> str:
    sh = audit["summary_high"]
    sm = audit["summary_mid"]
    w = audit["workload"]
    threshold = _headline(audit)["threshold"]
    lines = [
        "# Router baseline audit: full task carbon vs. grid-only, price, and speed",
        "",
        f"*Generated: {audit['generated']} (`grams-per-token v{version}`) by `scripts/audit_router_baselines.py`.*",
        f"*Source: {source_note}. Representative workload: `{w['prompt_tokens']}` prompt / `{w['output_tokens']}` output tokens (operational CO2e).*",
        *(["*Run `python3 scripts/audit_router_baselines.py --verify` to check the inputs, numerical results, headline and this report offline. The replay also lists any changed source files.*"]
          if audit["offline_grid"] else []),
        "",
        "## 1. When can we choose an endpoint?",
        "",
        f"The router abstained on **{sh['n_abstain']}/{sh['n_models']} models ({sh['abstain_pct']:.1f}%)**. "
        f"We compared {sh['total_endpoints']} endpoints in total, ranking them within each model by their upper CO2e estimate. "
        f"The leader needs a paired score of at least {threshold:.2f} against every alternative, and a lead that moderate server load alone "
        "could not reverse. Unsupported load, incompatible precision or accounting, missing zones, a failed reference power check "
        "or a possible loss of the lead across the candidate grid intensities also block a pick.",
        "",
        f"For {sh['n_one_host']} of these models only one host was listed, at several prices with the same estimate, so there was no host to choose. "
        f"The other {sh['n_models'] - sh['n_one_host']} had a real choice.",
        "",
        f"For **{sh['n_interval_overlaps_all']} of {sh['n_models']} models**, the leader’s full range overlaps every alternative. "
        "The paired score can still distinguish endpoints because it cancels shared model and hardware assumptions "
        "when both have the same IT energy estimate, while retaining uncertainty about serving load. "
        "We have no paired meter readings of two hosts to calibrate these scores or verify a reduction in emissions. "
        "On public readings of one model on two GPUs, we [measured how much error is shared](Same%20model%20on%20two%20GPUs.md).",
        "",
        f"**Server load can reverse these rankings.** We could check {sm['n_load_checked']} models, using the lowest middle estimate as the leader. "
        f"In the median case it loses its lead if load makes its server use {sm['median_flip_ratio']} times the energy per token of the closest alternative. "
        f"{sm['n_holds_moderate_load']} of {sm['n_load_checked']} leads are larger than the spread in our readings at moderate load, "
        f"and {sm['n_holds_any_load']} are larger than the spread between busy and quiet servers. Providers do not publish their load.",
        "",
        "For each endpoint the score uses the larger log distance from its midpoint to either bound, divided by 1.645. "
        "This is a scale assumption. Pairwise scores give no simultaneous guarantee across providers.", "",
        *(["The offline annual baseline is identical by construction and omitted from the comparisons.", ""] if audit["offline_grid"] else []),
        "The tables compare rankings even when the router abstains. Carbon differences use the baseline as the denominator. "
        "A positive difference means the carbon ranking gives a lower estimate. A positive cost delta means it costs more.",
        "",
        "| Strategy | Baseline compared | Applicable models | Disagreement rate | Median attributed mid CO2e diff (when disagree) | Median attributed high CO2e diff (when disagree) | Median cost delta (when disagree) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]

    for label, summ in [("Conservative (`high`)", sh), ("Midpoint (`mid`)", sm)]:
        for p_label, p_key in [("Grid-only (`PUE x I`)", "grid_only"),
                               ("Static annual-mean placement", "static_annual"),
                               ("Carbon-blind default (equal-weight mean)", "carbon_blind_mean"),
                               ("Cheapest (`:floor`)", "cheapest"),
                               ("Fastest (`:nitro`)", "fastest")]:
            if p_key == "static_annual" and audit["offline_grid"]:
                continue
            d = summ.get(p_key, {})
            if not d.get("n_applicable"):
                lines.append(f"| {label} | {p_label} | 0 | - | - | - | - |")
                continue
            cd = d.get("median_cost_delta_when_disagree_pct")
            cd_s = f"{cd:+.1f}%" if cd is not None else "-"
            lines.append(
                f"| {label} | {p_label} | {d['n_applicable']} | "
                f"**{d['n_disagree']}/{d['n_applicable']} ({d['disagree_pct']:.1f}%)** | "
                f"{d['median_mid_diff_when_disagree_pct']:+.1f}% | "
                f"{d['median_high_diff_when_disagree_pct']:+.1f}% | {cd_s} |"
            )

    lines.extend([
        "",
        "## 2. Where full task carbon disagrees with grid-only (`PUE x I`)",
        "",
        "The full estimate multiplies IT energy by facility overhead (PUE) and grid intensity. The grid-only ranking omits IT energy.",
        "",
        "| Model | Strategy | Carbon leader (HW · grid·PUE · mid mg) | Grid-only leader (HW · grid·PUE · mid mg) | Attributed mid diff | Attributed high diff |",
        "|---|---|---|---|---:|---:|",
    ])
    dis_grid_rows = []
    for r in audit["models"]:
        for sk, sl in [("high", "high"), ("mid", "mid")]:
            g = r[sk]["grid_only"]
            fc = r[sk]["full_carbon"]
            if g and g["disagrees_with_carbon"]:
                dis_grid_rows.append((
                    r["model"], sl,
                    f"`{fc['tag']}` ({fc['hardware_class'] or '?'}, {fc['grid_pue_mid']:.0f} g/kWh, {fc['carbon_g_mid']*1000:.1f} mg)",
                    f"`{g['tag']}` ({g['hardware_class'] or '?'}, {g['grid_pue_mid']:.0f} g/kWh, {g['carbon_g_mid']*1000:.1f} mg)",
                    f"{g.get('attributed_carbon_mid_diff_pct', 0):+.1f}%",
                    f"{g.get('attributed_carbon_high_diff_pct', 0):+.1f}%",
                ))
    if dis_grid_rows:
        for row in dis_grid_rows:
            lines.append("| " + " | ".join(row) + " |")
    else:
        lines.append("| *(No disagreements in this snapshot)* | - | - | - | - | - |")

    lines.extend([
        "",
        "## 3. Full task carbon vs. cheapest (`:floor`) per model (`strategy='high'`)",
        "",
        "The lowest paired score is rounded to three decimals. The decision uses the unrounded value.",
        "",
        "| Model | Endpoints (pinned) | Decision | Lowest paired score | Lowest upper estimate | Mid / High mg | $/1k reqs | Cheapest (`:floor`) | Mid / High mg | $/1k reqs | Attributed mid diff | Cost delta |",
        "|---|---:|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ])
    for r in audit["models"]:
        fc = r["high"]["full_carbon"]
        ch = r["high"]["cheapest"]
        ab = r["high"]["abstention"]
        ab_s = "Abstain" if ab["abstain"] else "Clears threshold"
        fc_mg = f"{fc['carbon_g_mid']*1000:.1f} / {fc['carbon_g_high']*1000:.1f}"
        fc_c = f"${fc['task_cost_usd']*1000:.3f}" if fc["task_cost_usd"] is not None else "-"
        if ch:
            ch_mg = f"{ch['carbon_g_mid']*1000:.1f} / {ch['carbon_g_high']*1000:.1f}"
            ch_c = f"${ch['task_cost_usd']*1000:.3f}" if ch["task_cost_usd"] is not None else "-"
            saved = "0.0% (same)" if not ch["disagrees_with_carbon"] else f"**{ch.get('attributed_carbon_mid_diff_pct', 0):+.1f}%**"
            cd = ch.get("cost_delta_pct")
            cd_s = "0.0%" if not ch["disagrees_with_carbon"] else (f"{cd:+.0f}%" if cd is not None else "-")
            ch_tag = f"`{ch['tag']}`"
        else:
            ch_tag = ch_mg = ch_c = saved = cd_s = "-"
        lines.append(
            f"| `{r['model']}` | {r['n_endpoints']} ({r['n_pinned']}) | {ab_s} | {ab['min_prob_lower']:.3f} | `{fc['tag']}` | {fc_mg} | {fc_c} | "
            f"{ch_tag} | {ch_mg} | {ch_c} | {saved} | {cd_s} |"
        )

    lines.extend([
        "",
        "## 4. What the comparisons can tell us",
        "",
        "- **Attribution.** The estimates use average grid intensity. Tracking how much electricity generation actually changed would require different evidence. The conservative strategy minimises the high estimate by construction.",
        "- **Annual grid.** The offline replay uses annual means for both rankings. Their agreement cannot tell us how much hourly routing would change.",
        "- **Equal weights.** We give each endpoint the same weight because we do not know the actual traffic split. We count a disagreement when the mean midpoint exceeds the carbon leader’s midpoint by more than 1%.",
        "- **Price and speed.** Each baseline needs at least one endpoint with the relevant data. Missing throughput or prices limit these comparisons. Switching endpoints can also lose cached prompts, a cost this one-request comparison omits.",
        "",
        "To test a decision, run the same workload on the leading endpoint and its closest alternative. "
        "Record the serving region, hardware, load and energy at the same meter boundary on both.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit full-carbon routing vs. OpenRouter baselines")
    ap.add_argument("--offline", action="store_true", help="Read saved snapshot instead of querying OpenRouter")
    ap.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT, help="Snapshot JSON path")
    ap.add_argument("--save-snapshot", action="store_true", help="Save fetched live endpoints to snapshot JSON")
    ap.add_argument("--write-report", action="store_true", help="Write reports/Router baseline audit.md")
    ap.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Report output path")
    ap.add_argument("--in-tokens", type=int, default=router.DEFAULT_PROMPT_TOKENS)
    ap.add_argument("--out-tokens", type=int, default=router.DEFAULT_OUTPUT_TOKENS)
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Manifest path (offline reports)")
    ap.add_argument("--verify", action="store_true",
                    help="Check inputs, results, headline and report against the offline replay")
    args = ap.parse_args()

    if args.verify:
        if args.write_report or args.save_snapshot:
            ap.error("--verify cannot be combined with write options")
        try:
            res = verify_manifest(args.manifest, args.report)
        except (OSError, KeyError, ValueError) as exc:
            ap.error(f"Cannot replay the audit: {exc}")
        print(json.dumps(res, indent=2))
        if res["status"] == "inputs_changed":
            what = ("The digest still matches, but the published audit records other input bytes"
                    if res["output_matches"] else "The digest above is a re-estimate")
            print(f"Inputs changed since {res['recorded_commit']}: {', '.join(res['changed_inputs'])}. "
                  f"{what}; regenerate the report and manifest to publish it.", file=sys.stderr)
        elif res["status"] == "mismatch":
            print("Same inputs, different numbers: a code change moved the published audit"
                  + (f" ({', '.join(res['changed_sources'])})" if res["changed_sources"] else "")
                  + ". Regenerate the report and manifest.", file=sys.stderr)
        elif res["status"] == "headline_changed":
            print("The manifest headline differs from the recomputed routing decisions.", file=sys.stderr)
        elif res["status"] == "report_changed":
            print(f"The report {args.report} is missing or differs from the offline replay.", file=sys.stderr)
        elif res["changed_sources"]:
            print(f"Reproduced; source files changed since the recorded run without moving the numbers: "
                  f"{', '.join(res['changed_sources'])}.", file=sys.stderr)
        sys.exit(0 if res["status"] == "reproduced" else 1)

    if args.offline:
        snap = json.loads(args.snapshot.read_text())
        eps_by_model = snap["models"]
        src_note = _snapshot_note(args.snapshot, snap["_meta"]["checked"])
    else:
        eps_by_model = fetch_all_model_endpoints(sorted(tc.MODELS))
        src_note = f"live OpenRouter `/api/v1/models/{{id}}/endpoints` ({dt.date.today().isoformat()})"
    audit = run_audit(
        eps_by_model,
        prompt_tokens=args.in_tokens,
        output_tokens=args.out_tokens,
        offline_grid=args.offline,
    )
    if not audit["models"]:
        ap.error("No models with at least two eligible endpoints. No files written.")
    md = render_markdown(audit, src_note)
    if args.save_snapshot and not args.offline:
        payload = {
            "_meta": {
                "checked": dt.date.today().isoformat(),
                "description": "Public OpenRouter model endpoint catalog snapshot for offline baseline routing audits.",
                "source": "https://openrouter.ai/api/v1/models/{model}/endpoints",
            },
            "models": eps_by_model,
        }
        args.snapshot.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Saved snapshot ({len(eps_by_model)} models) to {args.snapshot}")
    if args.write_report:
        args.report.write_text(md)
        print(f"Wrote {args.report}")
        if args.offline:
            args.manifest.write_text(json.dumps(build_manifest(audit, args.snapshot), indent=2) + "\n")
            print(f"Wrote {args.manifest}")
    else:
        print(md)


if __name__ == "__main__":
    main()
