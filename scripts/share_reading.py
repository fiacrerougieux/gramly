#!/usr/bin/env python3
"""Turn meter and server counters into a reading, check it, and print a filled-in form link.

    python3 scripts/share_reading.py --new reading.json    # asks about your server
    curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --start --meter 18204.3
    curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py reading.json --end --meter 18208.5
    python3 scripts/share_reading.py reading.json          # show the result again

Runs offline and sends nothing. The guide is studies/server_meter/SHARE_A_READING.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
from pathlib import Path
import sys
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import token_carbon as tc  # noqa: E402
from scripts import ingest_meter_export as ingest  # noqa: E402

FORM = "https://github.com/fiacrerougieux/gramly/issues/new"
EMAIL = "gramly.research@gmail.com"
COUNTERS = {
    "time": "local time, such as 2027-01-15 14:00",
    "meter": "the meter's energy total",
    "requests": "finished requests, from the server's counter",
    "input_tokens": "input tokens, cached ones included",
    "cached_input_tokens": 'cached input tokens, or "unknown"',
    "output_tokens": "output tokens",
    "requests_running": "requests in progress at that moment, or 0",
}
TOTALS = ("time", "meter", "requests", "input_tokens", "cached_input_tokens", "output_tokens")
VLLM = {
    "requests": "vllm:request_success_total",
    "input_tokens": "vllm:prompt_tokens_total",
    "cached_input_tokens": "vllm:prompt_tokens_cached_total",
    "output_tokens": "vllm:generation_tokens_total",
    "requests_running": "vllm:num_requests_running",
}
SETUP = {
    "model": "the name you pass to your server",
    "precision": "weight format, such as fp8, bf16 or int4",
    "server_software": "name and version, such as vllm 0.9.1",
    "chip": "such as h100, h100_pcie, h200 or mi300x",
    "chips_running_model": "how many GPUs or other chips run this model, such as 8",
    "chips_on_meter": "how many the meter covers, such as 8",
    "copies_on_meter": "how many copies of the model run on them, usually 1",
    "meter_type": "wall, server or gpu",
    "power_feeds": "power feeds metered, out of how many, such as 2/2",
    "meter_unit": "kWh, Wh, J or mJ for an energy total, or W if it only shows watts",
    "anything_else_on_meter": "anything else using power on this meter, other jobs included: no, or say what",
}
METERS = {
    "wall": "External AC meter (PDU or wattmeter)",
    "server": "Server sensor (BMC or power supply)",
    "gpu": "GPU sensor",
}
WH = {"kWh": 1000, "Wh": 1, "J": 1 / 3600, "mJ": 1 / 3.6e6}
# With fewer meter steps than this, rounding alone can move the result by more than 5%.
MIN_STEPS = 20
CURL = "curl -sSf localhost:8000/metrics | python3 scripts/share_reading.py"
# The longest a watts log may go without a reading.
MAX_GAP_S = 120
# Watts per chip outside which a reading is probably a typing or unit mistake.
LOW_W, HIGH_W = 40, 2500


class NotReady(ValueError):
    """Problems to fix, one per line."""


def vllm_counters(text: str) -> dict:
    """The counters on a vLLM metrics page, added up over every label."""
    if not text.strip():
        raise NotReady("No metrics arrived. Check the address and port in the curl command.")
    sums: dict[str, float] = {}
    for line in text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in VLLM.values():
            sums[name] = sums.get(name, 0) + float(line.rsplit(None, 1)[1])
    missing = [VLLM[k] for k in ("requests", "input_tokens", "output_tokens") if VLLM[k] not in sums]
    if missing:
        raise NotReady("Could not find these on the metrics page:", *(f"  {m}" for m in missing),
                       "Is this a vLLM server that has answered at least one request? For other software, fill in the file by hand.")
    return {k: round(sums[n]) if n in sums else ("unknown" if k == "cached_input_tokens" else 0) for k, n in VLLM.items()}


def average_watts(path: Path, start: float, end: float) -> float:
    """The mean of the readings taken between start and end, from lines of "unix_time watts"."""
    try:
        rows = [tuple(map(float, line.split())) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        inside = sorted((t, w) for t, w in rows if start <= t <= end)
    except ValueError:
        raise NotReady(f"Every line of {path} should be a time and a number of watts, such as: 1800000000 4065") from None
    times = [start, *(t for t, _ in inside), end]
    gap = max(b - a for a, b in zip(times, times[1:]))
    if gap > MAX_GAP_S:
        raise NotReady(f"{path} has {len(inside)} readings between the start and now, with a gap of {gap / 60:,.0f} minutes. "
                       "It must cover the whole test.")
    return round(sum(w for _, w in inside) / len(inside), 1)


def record(reading: dict, when: str, page: str, meter: float | None, watts: Path | None) -> str:
    """Store the time, meter and counters for the start or end, and say what was stored."""
    in_watts = reading["meter_unit"] == "W"
    if in_watts and meter is not None:
        raise NotReady("meter_unit is W, so leave out --meter. Log the watts and add --watts watts.txt with --end.")
    if not in_watts and meter is None:
        raise NotReady("Add the number your meter shows now, such as --meter 18204.3.")
    if when == "end" and reading["start"].get("time") is None:
        raise NotReady("There is no start yet. Use --start first.")
    if in_watts and when == "end" and not watts:
        raise NotReady("Add your watts log: --watts watts.txt")
    if when == "start" and reading["start"].get("time") is not None:
        raise NotReady(f"The start was already saved at {reading['start']['time']}. To begin again, make a new file with --new.")
    copies = page.count("# TYPE vllm:num_requests_running ")
    now = dt.datetime.now()
    got = {"time": now.isoformat(sep=" ", timespec="seconds"), "meter": meter, **vllm_counters(page), "copies": copies}
    if copies != reading["copies_on_meter"]:
        raise NotReady(f"copies_on_meter is {reading['copies_on_meter']}, but the metrics came from {copies}. "
                       "List every address in the curl command, or correct copies_on_meter.")
    if in_watts and when == "end":
        reading["average_watts"] = average_watts(watts, dt.datetime.fromisoformat(reading["start"]["time"]).timestamp(), now.timestamp())
    reading[when] = got
    level = "" if meter is None else f", meter {meter:,} {reading['meter_unit']}"
    if in_watts and when == "end":
        level = f", {reading['average_watts']:,} W on average"
    return (f"Saved the {when} at {got['time'][11:16]}{level}. Metrics from {copies} {'copy' if copies == 1 else 'copies'} of the model, "
            f"{got['requests_running']} requests in progress.")


def blank() -> dict:
    return {**dict.fromkeys(SETUP), "average_watts": None, "start": dict.fromkeys(COUNTERS), "end": dict.fromkeys(COUNTERS)}


def asked(reading: dict, key: str) -> bool:
    """Only a wall meter can miss a power feed."""
    return key != "power_feeds" or reading.get("meter_type") == "wall"


def feeds(reading: dict) -> tuple[int, int] | None:
    """Metered and total power feeds, or None if the answer is not like 2/2."""
    parts = str(reading["power_feeds"]).split("/")
    if len(parts) != 2 or not all(p.strip().isdigit() for p in parts) or not 1 <= int(parts[0]) <= int(parts[1]):
        return None
    return int(parts[0]), int(parts[1])


def setup_problems(reading: dict) -> list[str]:
    """What is blank or wrong in the description of the server."""
    if not isinstance(reading, dict) or not all(isinstance(reading.get(k), dict) for k in ("start", "end")):
        raise NotReady('The file needs "start" and "end". Make a new one with --new.')
    bad = [f"{k} is blank: {hint}." for k, hint in SETUP.items() if reading.get(k) in (None, "") and asked(reading, k)]
    for key, allowed in (("meter_type", tuple(METERS)), ("meter_unit", (*WH, "W"))):
        if reading.get(key) not in (None, "", *allowed):
            bad.append(f"{key} is {reading[key]!r}. Use {', '.join(allowed[:-1])} or {allowed[-1]}.")
    chips = [reading.get(k) for k in ("chips_running_model", "chips_on_meter")]
    for key, n in zip(("chips_running_model", "chips_on_meter", "copies_on_meter"), (*chips, reading.get("copies_on_meter"))):
        if n not in (None, "") and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
            bad.append(f"{key} is {n!r}. Enter a whole number, such as 8.")
    if asked(reading, "power_feeds") and reading.get("power_feeds") not in (None, "") and not feeds(reading):
        bad.append(f"power_feeds is {reading['power_feeds']!r}. Enter the metered and total number, such as 2/2.")
    if all(type(n) is int for n in chips) and chips[0] > chips[1]:
        bad.append("chips_on_meter is smaller than chips_running_model. It should count every chip the meter covers.")
    return bad


def check(reading: dict) -> dict:
    """The change between start and end, or NotReady with every problem found."""
    bad = setup_problems(reading)
    in_watts = reading.get("meter_unit") == "W"
    needed = [k for k in COUNTERS if not (in_watts and k == "meter")]
    empty = {when: [k for k in needed if reading[when].get(k) in (None, "")] for when in ("start", "end")}
    if bad:
        raise NotReady("Please check:", *(f"  {b}" for b in bad))
    for when, keys in empty.items():
        if len(keys) == len(needed):
            option = "" if in_watts and when == "start" else " --watts watts.txt" if in_watts else " --meter NUMBER"
            wait = "" if when == "start" else " after about an hour"
            raise NotReady(f"The {when} has not been saved yet. Run this{wait}:", f"  {CURL} FILE --{when}{option}")
        bad += [f"{when} {k} is blank: {COUNTERS[k]}." for k in keys]
    if bad:
        raise NotReady("Please check:", *(f"  {b}" for b in bad))

    def value(when: str, key: str):
        raw = reading[when][key]
        if key == "cached_input_tokens" and raw == "unknown":
            return None
        try:
            v = dt.datetime.fromisoformat(raw) if key == "time" else float(raw)
        except (TypeError, ValueError):
            v = None
        if v is None or isinstance(v, float) and not (math.isfinite(v) and v >= 0):
            bad.append(f"{when} {key} is {raw!r}. Enter {COUNTERS[key]}.")
            return None
        return v

    running = [value(when, "requests_running") for when in ("start", "end")]
    change = {}
    for key in TOTALS:
        if in_watts and key == "meter":
            continue
        a, b = value("start", key), value("end", key)
        if a is None or b is None:
            change[key] = None
            continue
        try:
            d = b - a
        except TypeError:
            bad.append("Write both times the same way, with or without a time zone.")
            continue
        change[key] = d.total_seconds() if key == "time" else d
        if change[key] < 0 or change[key] == 0 and key != "cached_input_tokens":
            a, b = (x if key == "time" else f"{x:,.10g}" for x in (a, b))
            bad.append(f"{key} went from {a} to {b}, but it should go up."
                       + ("" if key in ("time", "meter") else " If the server restarted, take a new start and end."))
    try:
        logged = float(reading["average_watts"]) if in_watts else None
    except (KeyError, TypeError, ValueError):
        bad.append("average_watts is missing. Enter the average for the whole test.")
    if bad:
        raise NotReady("Please check:", *(f"  {b}" for b in bad))

    if change["cached_input_tokens"] is not None and change["cached_input_tokens"] > change["input_tokens"]:
        raise NotReady("Please check:", "  More cached input tokens than input tokens. The input count must include cached ones.")
    unit, chips, steps = reading["meter_unit"], reading["chips_on_meter"], None
    if in_watts:
        watts = logged
    else:
        watts = change["meter"] * WH[unit] * 3600 / change["time"]
        decimals = max(len(f"{float(reading[w]['meter']):.10f}".rstrip("0").split(".")[1]) for w in ("start", "end"))
        steps = round(change["meter"] * 10 ** decimals)
    wh = watts * change["time"] / 3600
    per_chip = watts / chips
    if not LOW_W <= per_chip <= HIGH_W:
        fixes = [f"  If the meter reads {u}, set meter_unit to {u}. That gives {w:,.0f} W." for u, k in WH.items()
                 if not in_watts and u != unit and LOW_W <= (w := change["meter"] * k * 3600 / change["time"]) / chips <= HIGH_W]
        raise NotReady("Please check:", f"  This works out at {watts:,.0f} W for {chips} chips, which is too "
                       f"{'low' if per_chip < LOW_W else 'high'} to be likely.", *(fixes or ["  Check the times and the meter unit."]))
    return {**{k: reading.get(k) for k in SETUP}, "date": str(reading["start"]["time"])[:10], "seconds": change["time"], "running": [round(n) for n in running], "wh": wh, "watts": watts, "steps": steps,
            **{k: None if change[k] is None else round(change[k]) for k in ("requests", "input_tokens", "cached_input_tokens", "output_tokens")}}


def estimate(r: dict) -> dict | None:
    """Our whole-server estimate for the same work, or None if we have no size or chip data for it."""
    model, chip, bits = tc.resolve_model_id(str(r["model"])), str(r["chip"]).lower(), str(r["precision"]).lower()
    if model not in tc.MODELS or chip not in tc.PROVIDER_HARDWARE["hardware"] or bits not in tc.QUANT_TO_BITS:
        return None
    return ingest.predict({"model": model, "hardware": chip, "precision": bits, "serving_regime": "single_node",
                           "prompt_tokens": r["input_tokens"], "cached_tokens": r["cached_input_tokens"] or 0,
                           "output_tokens": r["output_tokens"], "n_requests": r["requests"]})["default"]


def comparison(r: dict) -> list[str]:
    measured = r["wh"] * 3600 / r["output_tokens"]
    where = {"wall": "whole server, at the wall", "server": "whole server, its own sensor", "gpu": "chips only"}[r["meter_type"]]
    lines = [f"  Your reading   {measured:.2g} J per output token ({where})"]
    est = estimate(r)
    if est is None:
        return lines + ["  Our estimate   none for this model, chip and precision. Your reading is still useful."]
    lines.append(f"  Our estimate   {est['mid_j']:.2g} (range {est['lo_j']:.2g} to {est['hi_j']:.2g}, whole server)")
    if r["meter_type"] == "gpu":
        return lines + ["  These cover different things, because your reading leaves out the rest of the server."]
    if str(r["anything_else_on_meter"]).lower() != "no":
        return lines + ["  Your reading includes other equipment, so the model alone used less."]
    if est["lo_j"] <= measured <= est["hi_j"]:
        return lines + ["  Your reading is inside our range."]
    ratio = measured / est["mid_j"]
    gap = f"{ratio:.1f} times our estimate" if ratio > 1 else f"{ratio:.0%} of our estimate"
    return lines + [f"  Your reading is {gap}, and outside our range. That can be real: light traffic and long",
                    "  prompts both raise energy per output token. These readings are the most useful to us."]


def reading_text(r: dict) -> str:
    est = estimate(r)
    ours = "none" if est is None else f"{est['mid_j']:.2g} ({est['lo_j']:.2g} to {est['hi_j']:.2g}), version {tc.__version__}"
    cached = "unknown" if r["cached_input_tokens"] is None else f"{r['cached_input_tokens']:,}"
    return "\n".join((
        f"- Energy: {r['wh']:,.0f} Wh", f"- Length: {r['seconds'] / 60:,.1f} minutes, on {r['date']}", f"- Requests: {r['requests']:,}",
        f"- Input tokens: {r['input_tokens']:,}", f"- Cached input tokens: {cached}", f"- Output tokens: {r['output_tokens']:,}",
        f"- Chips running the model: {r['chips_running_model']} of {r['chips_on_meter']} on the meter",
        f"- Copies of the model on the meter: {r['copies_on_meter']}",
        *([f"- Power feeds metered: {r['power_feeds']}"] if r["meter_type"] == "wall" else []),
        f"- Anything else on the meter: {r['anything_else_on_meter']}",
        f"- Requests running at the start and end: {r['running'][0]} and {r['running'][1]}",
        f"- Server software: {r['server_software']}",
        f"- Result: {r['wh'] * 3600 / r['output_tokens']:.2g} J per output token", f"- Gramly estimate: {ours}"))


def link(r: dict) -> str:
    return FORM + "?" + urlencode({
        "template": "meter-reading.yml", "title": f"[Meter reading] {r['model']} on {r['chip']}",
        "model": f"{r['model']}, {r['precision']}", "hardware": f"{r['chip']}, {r['chips_on_meter']} GPUs", "reading": reading_text(r)})


def output(r: dict) -> str:
    n = r["requests"]
    warnings = []
    if r["steps"] is not None and r["steps"] < MIN_STEPS:
        warnings.append(f"As entered, the meter moved only {r['steps']} of its smallest steps, so rounding could shift this by about "
                        f"{1 / r['steps']:.0%}. Wait longer, then run --end again.")
    if r["meter_type"] == "wall" and len(set(feeds(r))) == 2:
        warnings.append(f"The meter covers {r['power_feeds']} power feeds, so the server used more than this. Please still tell us.")
    return "\n".join((
        "Your result", "", *comparison(r), "",
        f"  Average power     {r['watts']:,.0f} W, or {r['watts'] / r['chips_on_meter']:,.0f} W per chip",
        f"  Output speed      {r['output_tokens'] / r['seconds']:,.0f} tokens per second",
        f"  Average request   {r['input_tokens'] / n:,.0f} tokens in, {r['output_tokens'] / n:,.0f} out", "",
        *(f"  Warning: {w}\n" for w in warnings),
        "Send it in private", "",
        f"  Email this to {EMAIL}, with the subject \"Meter reading\":", "",
        f"    {r['model']}, {r['precision']}, on {r['chip']}. {METERS[r['meter_type']]}.",
        *(f"    {line}" for line in reading_text(r).splitlines()), "",
        "Or send it in public, with your GitHub name", "",
        "  1. Open the link below on any computer. The form is filled in.",
        f"  2. Under \"What took the reading?\", choose \"{METERS[r['meter_type']]}\".",
        "  3. Choose a licence. CC BY 4.0 lets anyone reuse the numbers if they credit the source.",
        "  4. Submit.", "", link(r), "",
        "Nothing has been sent yet.")) + "\n"


def ask(prompt=input) -> dict:
    """The description of the server, one question at a time. Asks again when an answer can't be right."""
    reading = blank()
    for key, hint in SETUP.items():
        while asked(reading, key):
            answer = prompt(f"{key} ({hint}): ").strip()
            reading[key] = int(answer) if key.startswith(("chips_", "copies_")) and answer.isdigit() else answer
            wrong = [b for b in setup_problems(reading) if b.startswith(f"{key} ")]
            if not wrong:
                break
            print(f"  {wrong[0]}")
    return reading


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reading", nargs="?", type=Path)
    ap.add_argument("--new", type=Path, metavar="FILE", help="describe your server and make a reading file")
    moment = ap.add_mutually_exclusive_group()
    moment.add_argument("--start", action="store_true", help="save the start: pipe in the vLLM metrics page")
    moment.add_argument("--end", action="store_true", help="save the end: pipe in the vLLM metrics page")
    ap.add_argument("--meter", type=float, help="the meter's energy total now, with --start or --end")
    ap.add_argument("--watts", type=Path, metavar="FILE", help="a log of watts, one reading per line, with --end")
    args = ap.parse_args(argv)
    if args.new:
        if args.new.exists():
            print(f"{args.new} already exists. Choose another name.", file=sys.stderr)
            return 1
        reading = ask() if sys.stdin.isatty() else blank()
        with args.new.open("x", encoding="utf-8") as f:
            f.write(json.dumps(reading, indent=2) + "\n")
        print(f"\nSaved {args.new}. You can edit it by hand.")
        return 0
    if not args.reading:
        ap.error("give a reading file, or --new FILE to make one")
    try:
        reading = json.loads(args.reading.read_text(encoding="utf-8"))
        if args.start or args.end:
            when = "start" if args.start else "end"
            if sys.stdin.isatty():
                raise NotReady("Pipe in the metrics page:", f"  {CURL} {args.reading} --{when} ...")
            bad = setup_problems(reading)
            if bad:
                raise NotReady(f"Not saved. Fix these in {args.reading} first:", *(f"  {b}" for b in bad))
            try:
                saved = record(reading, when, sys.stdin.read(), args.meter, args.watts)
            except NotReady as exc:
                again = "" if reading["meter_unit"] == "W" else " Read the meter again before you retry."
                raise NotReady(*exc.args, f"Nothing was saved.{again}") from None
            args.reading.write_text(json.dumps(reading, indent=2) + "\n", encoding="utf-8")
            print(saved, flush=True)
            if args.start:
                option = "--watts watts.txt" if reading["meter_unit"] == "W" else "--meter NUMBER"
                print(f"Wait about an hour, then run the same command with: --end {option}")
                return 0
            print(flush=True)
            try:
                check(reading)
            except NotReady as exc:
                raise NotReady(*exc.args, f"The reading is saved. Correct {args.reading}, then run: python3 scripts/share_reading.py {args.reading}") from None
        print(output(check(reading)), end="")
    except NotReady as exc:
        print("\n".join(exc.args).replace("share_reading.py FILE", f"share_reading.py {args.reading}"), file=sys.stderr)
        return 1
    except (OSError, json.JSONDecodeError) as exc:
        print(f"Could not read {args.reading}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
