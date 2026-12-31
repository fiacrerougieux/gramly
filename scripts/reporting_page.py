"""Static, linkable research tables. The page adds local filters when JS is enabled."""
from html import escape
import json
from pathlib import Path
import re
from string import Template

from scripts.site_assets import versioned
from scripts.site_nav import menu

REPO = "https://github.com/fiacrerougieux/gramly/blob/main"


def priority_rows(providers):
    peak = max(row["reduction_mg"] for row in providers) or 1
    for row in providers:
        grade = row["location_grade"]
        label = "No host" if grade is None else f"{grade}/3"
        if grade is not None:
            anchor = re.sub("[^a-z0-9]+", "-", row["company"].lower()).strip("-")
            flag = "*" if row["recheck_failed"] else ""
            label = f'<a href="./index.html#company-{anchor}-location">{label}{flag}</a>'
        name, delta = escape(row["provider"]), row["reduction_mg"]
        yield (f'<tr data-provider="{name}"><th scope="row">{name}</th><td>{label}</td>'
               f'<td class="offered">{row["models"]}</td><td><div class="bar" aria-hidden="true">'
               f'<i style="width:{100 * delta / peak:.3f}%"></i></div><span>{delta:.2f}</span></td></tr>')


def field_table(title, summary, fields):
    rows = "".join(
        f'<tr><th scope="row">{escape(f["label"])}</th><td>{f["published"]}</td><td>{f["full"]}</td></tr>'
        for f in fields if f["applicable"])
    return (f'<div><h3>{title}</h3><p>Evidence on {summary["published_fields"]} of {summary["applicable_fields"]} fields.'
            f' Allocated API energy for {summary["api_energy"]} of {summary["companies"]}.</p>'
            f'<table aria-label="{title} with public evidence"><thead><tr><th scope="col">Field</th>'
            '<th scope="col">Any grade above 0</th><th scope="col">3/3</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div>')


def decision_rows(rows):
    for row in rows:
        if row["models"] is None:
            continue
        yield (f'<tr><th scope="row">{escape(row["signal"])}</th>'
               f'<td>{row["helped"]}/{row["models"]}</td><td>{row["reduction_mg"]:.2f}</td>'
               f'<td>{row["reduction_pct"]:.2f}%</td></tr>')


def factor_row(row):
    name = escape(row["id"])
    original = row["source"].startswith("ORFEO")
    channel = "orfeo" if original else "mlperf"
    model = "ORFEO" if original else escape(row["model"])
    profile = escape(row["workload"]) + " · " + escape(row["hardware"])
    value = row["wh_per_1000_output"]
    cite = escape(row["citation"])
    details = f'{row["observations"]} {row["observation_unit"]}s' if original else escape(row["precision"])
    if row["cap_w_per_gpu"]:
        details += f' · {row["cap_w_per_gpu"]} W cap per GPU'
    if original:
        details += (f' · {row["output_tokens"]:,} output tokens · {row["assigned_kwh"]:,.2f} kWh assigned'
                    f' · {row["residual_kwh"]:,.2f} kWh separate')
    return (
        f'<details data-source="{channel}" id="factor-{name}"><summary><span class="profile"><b>{model}</b>'
        f'<span>{profile}</span><span>{escape(row["allocation"])}</span><strong>{value:,.4f} Wh</strong>'
        f'</span></summary><div class="factor-detail"><p>{escape(row["system"])} · {escape(row["meter"])}'
        f' · {escape(row["observed"])} · {details}</p><p>{row["mean_w"]:,.1f} W mean · '
        f'{row["output_tokens_s"]:,.3f} output tokens/s · {escape(row["basis"])}</p>'
        f'<p><a href="#factor-{name}">{name}</a> · <a href="{cite}">{escape(row["source"])}</a>'
        f' · {escape(row["licence"])} · {escape(row["uncertainty"])}</p></div></details>')


def render_page(data):
    tables, r, m = data["tables"], data["routing"], data["allocation"]
    roles, refs = [], []
    for key, label in (("host", "Inference hosts"), ("maker", "Model makers")):
        fields = [f for f in tables["fields"] if f["role"] == key]
        roles.append(field_table(label, data["roles"][key], fields))
        pts = sum(f["points_at_cap"] or 0 for f in fields)
        possible = sum(f["available_at_cap"] or 0 for f in fields)
        omitted = [escape(f["label"]).lower() for f in fields if f["reference_cap"] == 0]
        refs.append(f"{label} cover {pts} of {possible} weighted points"
                    + (f' (excluding {", ".join(omitted)})' if omitted else "") + ".")
    models = "".join(f'<option>{escape(row["model"])}</option>' for row in tables["models"])
    state = {k: tables[k] for k in ("models", "providers", "by_model")}
    state.update(routing=r, allocation=m)
    pue_text = (f'Learning only facility efficiency (PUE) can change the minimum on {r["pue_switch"]} '
                f'of {r["models"]} models within the study ranges. The wider stress test allows '
                f'{r["wide_pue_switch"]} of {r["models"]} to change.')
    page = Template(Path(__file__).with_name("evidence.html.in").read_text(encoding="utf-8"))
    return page.substitute(
        menu=menu("evidence"), theme=versioned("theme.css"), styles=versioned("evidence.css"), script=versioned("evidence.js"),
        repo=REPO, date=data["index_date"], snapshot=data["snapshot"], model_count=r["models"],
        model_options=models, prompt=f'{data["workload"]["prompt_tokens"]:,}', output=data["workload"]["output_tokens"],
        endpoint_count=r["endpoints"], cap=data["price_multiple"], helped=r["helped"], gain=f'{r["reduction_pct"]:.2f}',
        before=f'{r["base_mg"]:,.2f} mg', after=f'{r["known_mg"]:,.2f} mg',
        provider_rows="\n".join(priority_rows(tables["providers"])), host_rows=r["host"], maker_rows=r["maker"],
        unlinked=r["unlinked"], pue_text=pue_text, threshold=data["threshold"], abstain=r["abstentions"],
        multi=r["multizone"], recommend=r["recommend"], withdraw=r["withdraw"], reverse=r["reverse"],
        unchanged=r["unchanged"], roles="".join(roles), reference_date=data["reference_date"],
        decision_rows="\n".join(decision_rows(tables["decisions"])),
        extra=f'{r["pue_after_zone_mg"]:.2f}', zone_gain=f'{r["base_mg"]-r["known_mg"]:.2f}',
        reference_text=" ".join(refs), edition=m["edition"], out_tokens=f'{m["output_tokens"]:,}',
        hours=m["retained_hours"], active_hours=m["active_hours"], all_wh=f'{m["all_wh"]:.2f}',
        all_kwh=f'{m["full_kwh"]:,.2f}', idle_hours=m["idle_hours"], idle_kwh=f'{m["idle_only_kwh"]:,.2f}',
        active_wh=f'{m["active_wh"]:.2f}', high_wh=f'{m["default_high_wh"]:.2f}',
        min_coverage=f'{100*m["min_coverage"]:.0f}', dropped=m["excluded_hours"], in_tokens=f'{m["prompt_tokens"]:,}',
        idle_w=f'{m["idle_w"]:,.1f}', min_rate=m["min_extra_rate"], busy_runs=m["busy_runs"], systems=m["systems"],
        factor_rows="\n".join(factor_row(row) for row in tables["factors"]), version=data["method_version"],
        index_version=data["index_version"], issued=m["issued"],
        data=json.dumps(state, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"))


def render_note(data):
    r, m = data["routing"], data["allocation"]
    priorities = "\n".join(
        f'| {p["provider"]} | {p["helped"]}/{p["models"]} | {p["reduction_mg"]:.2f} | '
        f'{p["equal_reduction_mg"]:.2f} | {p["capped_reduction_mg"]:.2f} | {p["noisy_reduction_mg"]:.2f} |'
        for p in data["tables"]["providers"])
    return f"""# What can advance disclosure change?

Generated by `scripts/build_reporting.py` · method {data["method_version"]} · index {data["index_version"]} · factor edition {m["edition"]}.

[Interactive study](../../docs/evidence.html) · [Inputs and SHA-256](inputs.csv) · [Result files](../../docs/reporting/) · [Licences](../../DATA_LICENSES.md)

## Design

Use the [router audit](../../reports/Router%20baseline%20audit.md) from the {data["snapshot"]} endpoint snapshot. Give each of {r["models"]} models one request of {data["workload"]["prompt_tokens"]:,} input and {data["workload"]["output_tokens"]:,} output tokens. Each choice is between endpoints for the same model. Of {r["endpoints"]} endpoint rows, {r["host"]} link to a graded host, {r["maker"]} only to a maker and {r["unlinked"]} have no link. A link cannot establish the serving site or hardware.

For each model, compare the lowest current mean with the expected minimum conditional on the revealed zone. Calculate each conditional estimate as IT Wh × PUE × annual zone g CO2e/kWh, in mg. Group endpoints with the same provider and placement distribution into a single draw. Use independent draws between groups. Enumerate these exactly, merging equal minima. Grid zones have the [joint study](../../reports/Joint%20routing.md) weights, with equal mass where no weights exist.

| Scenario | Before, mg | With signal, mg | Reduction | Models with lower expected emissions |
|---|---:|---:|---:|---:|
| Base | {r["base_mg"]:.2f} | {r["known_mg"]:.2f} | {r["reduction_pct"]:.2f}% | {r["helped"]} |
| Uniform zones | {r["equal_base_mg"]:.2f} | {r["equal_known_mg"]:.2f} | {r["equal_reduction_pct"]:.2f}% | {r["equal_helped"]} |
| Price ≤ {data["price_multiple"]}× cheapest per model | {r["capped_base_mg"]:.2f} | {r["capped_known_mg"]:.2f} | {r["capped_reduction_pct"]:.2f}% | {r["capped_helped"]} |
| Half the messages independently redrawn | {r["noisy_base_mg"]:.2f} | {r["noisy_known_mg"]:.2f} | {r["noisy_reduction_pct"]:.2f}% | {r["noisy_helped"]} |

Select the lowest conditional mean even if the router would decline to choose. Price limits use the original weights, excluding unknown prices. Actual workload, feasible regions, latency and paired meter winners remain unknown. These scenarios give no observed savings.

## When two disclosures interact

In the noisy scenario, a message reports the true zone with probability one half and otherwise draws independently from the same prior. A redraw can coincide with the true zone. The buyer cannot tell which mechanism produced a given message. The posterior mean is halfway between the reported zone's value and the original mean. This is a sensitivity test. No operator accuracy was measured.

With the original zone weights, revealing PUE alone gives {r["pue_only_mg"]:.2f} mg. Revealing both location and PUE gives {r["zone_and_pue_mg"]:.2f} mg. Learning PUE after location adds {r["pue_after_zone_mg"]:.2f} mg of improvement across {r["pue_after_zone_helped"]} models, compared with {r["base_mg"]-r["known_mg"]:.2f} mg for location alone. Values are conditional. Neither coverage nor a threshold crossing estimates the value of information.

Integrate the joint study’s symmetric uniform PUE shock shared within each supplier. For each supplier, enumerate its placement assignments. Between crossings of the linear endpoint estimates the lowest value varies uniformly or stays constant. Weight each piece by its probability. Multiply the suppliers’ survival probabilities, then integrate that product to obtain the expected minimum. With the PUE variation disabled this must reproduce the placement calculation for every model.

The [decision table](../../docs/reporting/decisions.csv) joins the role-specific counts to the tests. Each repeated coverage count describes the same field. The combined row has no separate grade. Comparisons start with no new information, except for the incremental PUE row which starts with location already known. A late receipt has zero impact on a completed dispatch by design. Blank effects are untested. The reporting column suggests a use, with no implied empirical effect on a filing.

## One supplier at a time

Each row reveals just that supplier’s groups across all offered models. Do not add rows. Every column compares with its own baseline. A receipt arriving after dispatch has zero value for changing the completed choice. It can still help reconcile a bill.

| Supplier | Helped / offered | Base mg reduction | Uniform zones mg | With price cap mg | Noisy message mg |
|---|---:|---:|---:|---:|---:|
{priorities}

## Two other questions

**Facility efficiency.** Compare every alternative’s lowest expected emissions to the incumbent’s highest as PUE varies. Use a shared normalised shock within a provider and independent shocks across providers. The difference is linear on each side of the midpoint. Check both extremes. The symmetric ranges stop at the nearer edge and allow a strict improvement for {r["pue_switch"]}/{r["models"]} models. The full bands allow {r["wide_pue_switch"]}/{r["models"]}. A possible switch is not an expected saving.

**Recommendation.** For the router’s actual high strategy, {r["abstentions"]}/{r["models"]} models start with abstention. Reveal a single placement group and recompute upper estimates, the {data["threshold"]} paired rule and checks for load, placement, precision and accounting. Keep original energy and PUE distributions. Among {r["multizone"]} uncertain groups out of {r["groups"]}, {r["recommend"]} could gain a recommendation, {r["withdraw"]} could lose one, {r["reverse"]} could reverse and {r["unchanged"]} never change. Events can overlap for a given group. The p_ columns are conditional scenario probabilities. Single-zone rows have blank probabilities. A threshold crossing does not measure emissions avoided.

**Disclosure coverage.** Any positive grade counts once in its role. Only a 3/3 request energy grade counts for allocated API energy. An API field based on assumed power does not qualify. The optional peer reference freezes the highest published grade per field and role, and its weight, on {data["reference_date"]}. Cap later grades at that reference and exclude zero or inapplicable caps. The official scale and scoring weights stay unchanged. No result establishes what anyone holds privately.

## Electricity allocation

On ORFEO dgx005, {m["retained_hours"]} retained hours used {m["full_kwh"]:.4f} kWh for {m["prompt_tokens"]:,} prompt and {m["output_tokens"]:,} output tokens. Assign every hour to output to get {m["all_wh"]:.2f} Wh per 1,000 output tokens. Set aside {m["idle_only_kwh"]:.4f} kWh in {m["idle_hours"]} idle hours and assign {m["active_kwh"]:.4f} kWh to the {m["active_hours"]} active hours to get {m["active_wh"]:.2f}. Both include idle draw during requests. The separate pool must remain in the accounting. No allocation establishes a causal effect.

For each matched load band in [Light load validation](../../reports/Light%20load%20validation.md), pool electricity and tokens before dividing. For an above-idle row, subtract {m["idle_w"]:.1f} W times the included hours. This is the median power in quiet hours with quiet neighbours. Omit subtraction below {m["min_extra_rate"]} output tokens/s because noise can swamp the signal. Drop hours with less than {100*m["min_coverage"]:.0f}% meter coverage. For [MLPerf](../../reports/MLPerf%20power%20validation.md), divide mean AC W by credited output tokens/s and then by 3.6. This covers {m["busy_runs"]} chat runs on {m["systems"]} systems. GPT-J uses a different output convention and is excluded.

Use these data only for the indicated workload and boundary. Rows overlap. There is no universal factor, prediction interval, facility electricity, customer allocation or carbon conversion. Cite the edition, issue date, factor ID, meter scope, workload, allocation rule, upstream citation and SHA-256 in the [manifest](../../docs/reporting/manifest.json). Keep older releases and document changes before using a later edition. The preview has no independent DOI or assurance.

## Reproduce

Run `python3 scripts/no_network.py -- python3 scripts/build_reporting.py --check` from a checkout. Replace `--check` with `--write` to regenerate. File hashes use UTF-8 with LF newlines. The audit result digest is `{data["audit_digest"]}`.
"""
