"""Compare a supplier's energy-per-token figure with a meter reading of the same work.

    python3 -m studies.server_meter.check_number RUN_FOLDER CLAIM.json > report.md
    python3 -m studies.server_meter.check_number --write-sample    # rebuild SAMPLE_CHECK.md from made-up data

RUN_FOLDER holds run.json, meter.csv and attempts.csv, as in the synthetic example. ENERGY_PER_TOKEN.md
explains why one reading gives several figures, and lists what a claim must state.
"""
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .reconcile import read_csv, reconcile, require, utc

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "SAMPLE_CHECK.md"
COUNTS = {
    "output": "Output only",
    "processed": "Output and uncached input",
    "all": "Output and all input",
}
SETUP = {
    "yes": "Yes: same model and server",
    "no": "No: a different model or server",
    "not stated": "Unknown: the claim names no model or server",
}
TEXT = ("supplier", "claim_quote", "claim_source", "claim_date", "report_id", "issued", "contact", "independence",
        "supplier_reply", "model", "hardware", "software", "workload",
        "token_source", "response_time", "failures", "reasoning_tokens", "warm_up", "load_note", "meter", "meter_error", "calibrated", "raw_data")


def per_million(run):
    """kWh per million tokens for each way of counting them, from one meter reading."""
    out, prompt, cached = (run[f"successful_{k}_tokens"] for k in ("output", "prompt", "cached"))
    require(out > 0, "No successful output to divide by")
    tokens = {"output": out, "processed": out + prompt - cached, "all": out + prompt}
    return {k: (n, run["ac_Wh"] * 1000 / n) for k, n in tokens.items()}


def check(run, claim):
    """Which ways of counting tokens bring the reading within the limit set before the test."""
    for key in TEXT:
        require(bool(str(claim.get(key) or "").strip()), f"Missing {key}. Write 'Not recorded' if you don't know.")
    value, limit = float(claim["claim_kwh_per_million"]), float(claim["limit_pct"])
    require(math.isfinite(value) and value > 0, "The claim must be a positive number")
    require(0 < limit < 100, "The limit must be between 0 and 100 percent")
    stated = claim.get("tokens_counted")
    require(stated is None or stated in COUNTS, f"tokens_counted must be null or one of: {', '.join(COUNTS)}")
    require(claim.get("setup_matches") in SETUP, f"setup_matches must be one of: {', '.join(SETUP)}")
    error = float(claim["meter_error_pct"])
    require(0 <= error < 100, "The meter error must be between 0 and 100 percent")
    figures = per_million(run)
    ratios = {k: kwh / value for k, (_, kwh) in figures.items()}
    return {"figures": figures, "ratios": ratios, "stated": stated, "error": error,
            "fits": [k for k, r in ratios.items() if abs(r - 1) <= limit / 100]}


def number(x):
    return f"{x:.3g}" if x < 100 else f"{x:,.0f}"


def low(key):
    return COUNTS[key][0].lower() + COUNTS[key][1:]


def times(ratio):
    return f"{ratio:.1f}×" if ratio >= 1.05 else f"{ratio:.2f}×"


def finding(c, claim):
    """The result, worded for what the claim states and what the numbers show."""
    value, limit = number(float(claim["claim_kwh_per_million"])), claim["limit_pct"]
    same, stated, fits = claim["setup_matches"] == "yes", c["stated"], c["fits"]
    unsaid = [] if stated else ["which tokens it counts"]
    if claim["setup_matches"] == "not stated":
        unsaid.append("which model and server it describes")
    every = len(fits) == len(COUNTS)
    if same and stated:
        head = f"**Our result {'agrees' if stated in fits else 'does not agree'} with this claim.**"
    elif same and (every or not fits):
        head = f"**Our result {'agrees' if every else 'does not agree'} with this claim, whichever tokens it counts.**"
    else:
        head = "**We could not confirm or rule out this claim.**"
    if unsaid:
        head += f" It does not say {' or '.join(unsaid)}."
    if claim["setup_matches"] == "no":
        head += " We tested a different model or server from the one it describes."

    if stated:
        kwh, ratio = number(c["figures"][stated][1]), c["ratios"][stated]
        body = f"It counts {low(stated)}. Counted that way, our server used {kwh} kWh per million tokens, which is {times(ratio)} the claimed {value}."
    elif every:
        body = f"On our server, every way of counting tokens gave a figure within {limit}% of the claimed {value}."
    elif not fits:
        body = f"On our server, no way of counting tokens gave a figure within {limit}% of the claimed {value}."
    else:
        body = f"On our server, we came within {limit}% of the claimed {value} only by counting {' or '.join(low(k) for k in fits)}."
        if "output" not in fits:
            body += f" Counting output only, we measured {times(c['ratios']['output'])} the claim."
    body += " The figures depend on the request size we chose, so a different size could change the result."
    if not same:
        body += " A match here does not confirm the claim, and a mismatch does not disprove it, because the supplier's model and server may differ from ours."
    if not stated:
        body += f"\n\nUntil the supplier says which tokens it counts, {value} cannot be compared with another supplier's figure or multiplied by your own token use."
    return f"{head}\n\n{body}"


def report(run, claim):
    c = check(run, claim)
    limit, value = claim["limit_pct"], number(float(claim["claim_kwh_per_million"]))
    failed = run["attempts"] - run["successful_tasks"]
    rows = "\n".join(f"| {COUNTS[k]} | {n:,} | {number(kwh)} | {times(c['ratios'][k])} | {'Yes' if k in c['fits'] else 'No'} |"
                     for k, (n, kwh) in c["figures"].items())
    feeds = "\n".join(f"| {name} | {a:,.0f} | {b:,.0f} | {b - a:,.0f} |" for name, a, b in run["feeds"])
    questions = ["Which tokens does the figure count? Does it include cached input?"] if not c["stated"] else []
    if claim["setup_matches"] == "not stated":
        questions.append("Which model, server and serving software does it describe?")
    questions += ["How many requests ran at once, and how long were they?",
                  "Was it measured at the server's AC power inlets, or read from the GPUs?",
                  "Does it include idle time, failed requests and building cooling?"]
    asks = "\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1))
    settle = "These answers would show whether our test is a fair comparison" if claim["setup_matches"] != "yes" or not c["stated"] else "These answers would help explain the result"
    banner = "> **Sample with made-up numbers.** No real supplier, server or reading.\n\n" if run["synthetic"] else ""
    claimed = float(claim["claim_kwh_per_million"])
    band = f"{number(claimed * (1 - limit / 100))} to {number(claimed * (1 + limit / 100))}"
    return f"""# Check of an energy claim: {claim['supplier']}

{banner}| Item | Detail |
|---|---|
| Claim | "{claim['claim_quote']}" |
| Source | {claim['claim_source']}, seen {claim['claim_date']} |
| Report | {claim['report_id']}, issued {claim['issued']} |
| Contact | {claim['contact']} |
| Independence | {claim['independence']} |
| Supplier's reply | {claim['supplier_reply']} |

## Result

{finding(c, claim)}

## Measurements

We define energy per token as electricity divided by output tokens ([our definition, version 1](ENERGY_PER_TOKEN.md)). The other two rows show common alternatives. Each figure is {run['ac_Wh'] / 1000:.2f} kWh, the electricity the server used, divided by the tokens counted.

| Tokens counted | Number of tokens | Measured, kWh per million | Compared with the claimed {value} | Within {limit}%? |
|---|---:|---:|---:|---|
{rows}

A token is a short piece of text, often part of a word. Cached input is text the server has already processed and can reuse.

Within {limit}% means {band} kWh per million. We chose that limit before the test, as a judgement. We have not measured how much results vary between runs, so a repeat could move a figure across it. Meter error adds ±{claim['meter_error_pct']}% to each figure.

{claim['load_note']}

## Questions for the supplier

{settle}:

{asks}

## Method

**Setup**

| Item | Detail |
|---|---|
| Matches the claimed setup | {SETUP[claim['setup_matches']]} |
| Model | {claim['model']} |
| Server | {claim['hardware']} |
| Software | {claim['software']} |

**Workload**

| Item | Detail |
|---|---|
| Requests | {claim['workload']} |
| Token counts | {claim['token_source']} |
| Response time | {claim['response_time']} |
| Completed | {run['successful_tasks']:,} of {run['attempts']:,}. The energy of the {failed:,} failed requests is included, but not their tokens. {claim['failures']} |
| Reasoning tokens | {claim['reasoning_tokens']} |
| Speed | {run['successful_output_tokens_per_s']:,.0f} output tokens per second |

**Energy**

| Item | Detail |
|---|---|
| Window | {run['start_utc'][:16].replace('T', ' ')} to {run['end_utc'][:16].replace('T', ' ')} UTC, from the first request sent to the last one finished |
| Warm-up | {claim['warm_up']} |
| Average power | {run['mean_ac_W']:,.0f} W |
| Meter | {claim['meter']} |
| Meter error | {claim['meter_error']}. Last calibrated {claim['calibrated']}. |
| Data file | {claim['raw_data']} |

| Power inlet | Start, Wh | End, Wh | Used, Wh |
|---|---:|---:|---:|
{feeds}

The energy covers the whole server, including idle time between requests. Building cooling and other building overhead are not included.

## Limits

- One run, so we cannot say how repeatable the result is.
- One model, one server and one request size.
- A steady load. Quiet periods in a live service would raise the energy per token, and this test does not include them.
"""


def sample_run(folder, requests=14_400, seconds=3600, watts=4000):
    """One hour at four requests a second, about 20 in progress. Every value is made up."""
    start = datetime(2027, 2, 1, 9, tzinfo=timezone.utc)
    stamp = lambda s: (start + timedelta(seconds=s)).isoformat()
    (folder / "run.json").write_text(json.dumps({
        "run_id": "sample", "synthetic": True, "dedicated_and_drained": True, "clock_alignment_checked": True,
        "start_utc": stamp(0), "end_utc": stamp(seconds), "ac_feeds": ["Inlet A", "Inlet B"], "expected_attempts": requests}))
    with (folder / "meter.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "utc", "feed_id", "cumulative_ac_Wh", "quality"])
        w.writerows(["sample", stamp(s), feed, base + watts * share * s / 3600, "ok"]
                    for feed, base, share in (("Inlet A", 51230, 0.51), ("Inlet B", 49810, 0.49)) for s in range(0, seconds + 1, 30))
    with (folder / "attempts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "task_id", "attempt_id", "arrival_utc", "end_utc", "status", "prompt_tokens", "cached_tokens", "generated_tokens"])
        for i in range(requests):
            t = i * (seconds - 5) / requests
            ok = i % 200 != 0
            w.writerow(["sample", i, 1, stamp(t), stamp(t + 5), "success" if ok else "timeout", *((1000, 400, 250) if ok else ("", "", ""))])


SAMPLE_CLAIM = {
    "supplier": "Example AI Cloud",
    "claim_quote": "Just 0.23 kWh per million tokens",
    "claim_source": "[example.com/energy](https://example.com/energy) ([saved copy](https://example.com/saved-copy))",
    "claim_date": "2027-01-15",
    "claim_kwh_per_million": 0.23,
    "tokens_counted": None,
    "setup_matches": "not stated",
    "report_id": "SAMPLE-1",
    "issued": "2027-02-22",
    "contact": "A. Tester, test lead, tester@example.com",
    "independence": "Tested, funded and hosted by Example University. The supplier did not pay for, host or take part in the test.",
    "supplier_reply": "We sent the draft and these questions on 2027-02-08. No reply by 2027-02-22.",
    "limit_pct": 10,
    "model": "Example 70B: open model, 70 billion parameters, 8-bit weights",
    "hardware": "One server with eight Example GPUs, 700 W limit each, no other users",
    "software": "Example Engine 1.0, up to 64 requests at once, prefix caching on",
    "workload": "A new request every 0.25 seconds, so about 20 ran at once. Each had 1,000 input tokens (400 cached) and was set to stop at exactly 250 output tokens. The prompts were random text.",
    "token_source": "From the server's own log, including the cached tokens it reported",
    "response_time": "5 seconds on average",
    "failures": "They timed out.",
    "reasoning_tokens": "None. The model does not produce them.",
    "load_note": "We ran about 20 requests at once, and the software allowed 64. A fuller server would probably give lower figures than ours.",
    "warm_up": "10 minutes, then we let all requests finish before starting. Not included in the energy or token counts.",
    "meter": "Example Meter 2, one on each of the two AC power inlets. We used each meter's running energy total.",
    "meter_error_pct": 1,
    "meter_error": "±1% for each meter, from the maker's specification",
    "calibrated": "2026-11-03",
    "raw_data": "None. `check_number.py` makes up the readings for this sample.",
}


def build(folder, claim):
    run = reconcile(folder)
    config = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    run.update(start_utc=config["start_utc"], end_utc=config["end_utc"], feeds=[])
    readings = {(r["feed_id"], utc(r["utc"])): float(r["cumulative_ac_Wh"]) for r in read_csv(folder, "meter.csv", config["run_id"])}
    for feed in config["ac_feeds"]:
        run["feeds"].append((feed, *(readings[feed, utc(config[k])] for k in ("start_utc", "end_utc"))))
    return report(run, claim)


def sample():
    with TemporaryDirectory() as d:
        sample_run(Path(d))
        return build(Path(d), SAMPLE_CLAIM)


def main(argv):
    if argv == ["--write-sample"]:
        SAMPLE.write_text(sample(), encoding="utf-8")
        return 0
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    print(build(Path(argv[0]), json.loads(Path(argv[1]).read_text(encoding="utf-8"))), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
