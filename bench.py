"""grams-bench: what your LLM server uses at idle, with one user, with 20 users and at full load.

    grams-bench --home --url http://localhost:11434/v1 --meter server      # a Mac laptop, with its own sensor
    grams-bench --meter gpu --hardware h100 --precision fp8
    grams-bench --meter wall --power-url http://192.168.1.50/rpc/Switch.GetStatus?id=0 --power-field apower
    grams-bench --meter server --power-command "ipmitool dcmi power reading" --price 0.30

It sends made-up prompts to an OpenAI-compatible server you run (vLLM, llama.cpp, Ollama, SGLang) for about
15 minutes and reads watts once a second. Gramly's prediction is saved before the first request. Nothing is
sent anywhere else: at the end you get a link to a filled-in form, and its exact text.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable
from urllib.parse import urlencode, urlparse

if TYPE_CHECKING or __package__:
    from . import token_carbon as tc
else:
    import token_carbon as tc

__all__ = ["METERS", "BenchError", "Phase", "predict", "run_phase", "main"]

FORM = "https://github.com/fiacrerougieux/gramly/issues/new"
# Readings of different kinds cover different parts of the server, so results always name the kind.
METERS = {
    "wall": ("External AC meter (PDU or wattmeter)", "everything plugged into the meter"),
    "server": ("Server sensor (BMC or power supply)", "the whole server, by its own sensor"),
    "gpu": ("GPU sensor", "GPUs only, without the CPU, fans or power supply"),
}
GPU_COMMAND = "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits"
# What a Mac laptop draws, in mW. Only laptops report it, and it reads the wall adapter, so keep it plugged in.
MAC_COMMAND = "ioreg -rn AppleSmartBattery"
# It gives a new average only once a minute, so the first minute of each part still shows the part before.
MAC_SETTLE_S = 60.0
MAC_FIELD = re.compile(r'"SystemPowerIn"\s*=\s*(\d+)')
# Name, requests at once (None: --full-users) and share of the test.
SERVER_LOADS = (("Idle", 0, 0.2), ("One user", 1, 0.25), ("20 users", 20, 0.275), ("Full load", None, 0.275))
HOME_LOADS = (("Idle", 0, 0.2), ("One user", 1, 0.4), ("Four users", 4, 0.4))
WORDS = ("river stone lamp orbit cedar signal harbour copper meadow engine violet anchor winter ledger canyon "
         "marble falcon ribbon timber cobalt garden mirror tunnel saddle beacon").split()
SAMPLE_S = 1.0
MAX_FAILED_SHARE = 0.05
HOURS_PER_MONTH = 730


class BenchError(ValueError):
    """Something the person running the test can fix."""


@dataclass
class Phase:
    name: str
    users: int
    seconds: float
    watts: float
    requests: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def wh(self) -> float:
        return self.watts * self.seconds / 3600

    @property
    def wh_per_1k(self) -> float | None:
        return 1000 * self.wh / self.output_tokens if self.output_tokens else None


# --- power -----------------------------------------------------------------------
WATTS = r"(?<![\d.,-])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?:\s*W(?:atts)?)?"


def watts_from(text: str, field: str | None) -> float:
    """Watts from a meter's reply: a named JSON field, one number a line (added up), or one "123 Watts"."""
    if field:
        value: Any = json.loads(text)
        for part in field.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        return float(value)
    if mac := MAC_FIELD.search(text):
        return int(mac[1]) / 1000
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and all(re.fullmatch(WATTS, line, re.I) for line in lines):  # one number a line, such as one for each GPU
        return sum(float(re.sub(r"[^\d.]", "", line)) for line in lines)
    # A BMC prints the current, lowest, highest and average power, and other tools print a limit beside the reading.
    # Only the current one is a reading, so take every number with a unit and refuse to guess between them.
    def readings(line: str) -> list[str]:
        return [m[1] for m in re.finditer(WATTS + r"\b", line, re.I) if re.search(r"[a-z]", m[0], re.I)]

    named = [n for line in lines for n in readings(line)]
    now = [n for line in lines if re.match("instant", line, re.I) for n in readings(line)]
    found = now or named
    if not now and any(re.search(r"\b(limit|max|maximum|cap|min|minimum|nom\w*|rated|rating)\b", line, re.I) for line in lines if readings(line)):
        found = []      # the one number with a unit may be the limit, not the reading
    if len(found) != 1:
        raise BenchError(f"found {len(found)} readings in watts, and need one. Make the command print only the number.")
    return float(found[0].replace(",", ""))


def power_reader(command: str | None, url: str | None, field: str | None) -> Callable[[], float]:
    def read() -> float:
        try:
            if url:
                with urllib.request.urlopen(url, timeout=5) as reply:
                    text = reply.read().decode()
            else:
                text = subprocess.run(command or GPU_COMMAND, shell=True, capture_output=True, text=True, timeout=10,
                                      check=True).stdout
            watts = watts_from(text, field)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise BenchError(f"Could not read the power meter: {exc}") from exc
        if not (math.isfinite(watts) and watts > 0):
            raise BenchError(f"The power meter gave {watts} W. Check --power-field, or the command's output.")
        return watts
    return read


class Sampler:
    """Reads watts in the background and averages them over time."""

    def __init__(self, read: Callable[[], float], every: float = SAMPLE_S) -> None:
        self.read, self.every = read, every
        self.samples: list[tuple[float, float]] = []
        self.error: BenchError | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append((time.monotonic(), self.read()))
            except BenchError as exc:
                self.error = exc
                return
            self._stop.wait(self.every)

    def __enter__(self) -> Sampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()

    def mean(self) -> float:
        if self.error:
            raise self.error
        if len(self.samples) < 2:
            raise BenchError("The meter gave fewer than two readings. Use a longer test or a faster meter.")
        area = sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(self.samples, self.samples[1:]))
        return area / (self.samples[-1][0] - self.samples[0][0])


# --- load ------------------------------------------------------------------------
def prompt(tokens: int, seed: str) -> str:
    """A made-up prompt of roughly this many tokens. Each differs from its first word, so caches cannot help."""
    rng = random.Random(seed)
    return f"Note {rng.getrandbits(64):x}. " + " ".join(rng.choice(WORDS) for _ in range(tokens)) + "\nContinue this list."


def post(url: str, body: dict, key: str | None) -> dict:
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.loads(reply.read())


def run_phase(name: str, users: int, seconds: float, read: Callable[[], float],
              send: Callable[[str], tuple[int, int]], every: float = SAMPLE_S, settle: float = 0.0) -> Phase:
    """Keep `users` requests in progress for `seconds`, then wait for the last reply. Counts all but the first `settle`
    seconds. A request already running then counts for the share of it that comes after."""
    done, lock = Phase(name, users, 0.0, 0.0), threading.Lock()
    start = time.monotonic()

    def user(number: int) -> None:
        turn = 0
        while time.monotonic() - start < seconds:
            turn += 1
            began = time.monotonic()
            try:
                tokens_in, tokens_out = send(f"{name}-{number}-{turn}")
            except (OSError, ValueError, KeyError, TypeError):
                with lock:
                    done.failed += time.monotonic() - start >= settle
                time.sleep(min(1.0, seconds / 10))
                continue
            ended = time.monotonic()
            share = min(1.0, max(0.0, (ended - start - settle) / max(ended - began, 1e-9)))
            if share:
                with lock:
                    done.requests += 1
                    done.input_tokens += round(tokens_in * share)
                    done.output_tokens += round(tokens_out * share)

    threads = [threading.Thread(target=user, args=(n,), daemon=True) for n in range(users)]
    for thread in threads:
        thread.start()
    time.sleep(settle)
    counted = time.monotonic()
    with Sampler(read, every) as sampler:
        for thread in threads:
            thread.join()
        time.sleep(max(0.0, seconds - (time.monotonic() - start)))
    done.seconds, done.watts = time.monotonic() - counted, sampler.mean()
    if users and done.failed > MAX_FAILED_SHARE * (done.requests + done.failed):
        raise BenchError(f"{name}: {done.failed} of {done.requests + done.failed} requests failed. Check the server's log.")
    return done


# --- prediction and result ---------------------------------------------------------
def predict(model: str | None, hardware: str | None, precision: str | None, tokens_in: int, tokens_out: int) -> dict | None:
    """Gramly's whole-server Wh per 1,000 output tokens at each load, or None without a size, chip or precision."""
    slug = tc.resolve_model_id(model) if model else ""
    if precision is None or slug not in tc.MODELS or hardware not in tc.PROVIDER_HARDWARE["hardware"]:
        return None
    total_b, active_b = float(tc.MODELS[slug][0]), float(tc.MODELS[slug][1])
    context, _ = tc.model_context_profile(slug, total_b, active_b)
    bits = tc.QUANT_TO_BITS[precision]
    seconds = tc._pred_duration_s(active_b, tokens_out, tokens_in, 0, bits, context)
    e = tc.estimate_it_energy(slug, None, total_b, active_b, tokens_out, tokens_in, 0, seconds, bits, "user", False,
                              hardware=hardware, apply_idle=False, serving_regime="single_node")
    per_1k = {k: e[f"it_wh_{k}"] * 1000 / tokens_out for k in ("low", "mid", "high")}
    return {"made_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "estimator_version": tc.__version__,
            "model": slug, "hardware": hardware, "precision": precision, "unit": "Wh per 1,000 output tokens, whole server",
            "default": {k: round(v, 4) for k, v in per_1k.items()},
            "by_load": {key: [round(per_1k["mid"] * lo, 4), round(per_1k["mid"] * hi, 4)]
                        for key, _, lo, hi, _ in tc.LOAD_SCENARIOS}}


def table(phases: list[Phase]) -> str:
    rows = [("", "Average W", "Tokens/s out", "Wh per 1,000 tokens out")]
    for p in phases:
        rows.append((p.name, f"{p.watts:,.0f}", f"{p.output_tokens / p.seconds:,.0f}" if p.users else "",
                     f"{p.wh_per_1k:.3g}" if p.wh_per_1k is not None else ""))
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    return "\n".join("  " + r[0].ljust(widths[0]) + "".join("  " + r[i].rjust(widths[i]) for i in (1, 2, 3)) for r in rows)


def summary(result: dict, phases: list[Phase], price: float | None) -> str:
    idle = phases[0].watts
    kwh = idle * HOURS_PER_MONTH / 1000
    lines = [f"Measured: {METERS[result['meter']][1]}", "", table(phases), "",
             f"  Left idle, this uses {kwh:,.0f} kWh a month" + (f", or {kwh * price:,.2f} at {price:g} per kWh." if price else ".")]
    guess = result["prediction"]
    if guess is None:
        lines += ["  Gramly made no prediction. It needs --precision, --hardware and a model whose size it knows.",
                  "  Your reading is still useful."]
    else:
        d, load = guess["default"], guess["by_load"]
        lines += ["", "  Gramly predicted, before the test and for the whole server, in Wh per 1,000 tokens out:",
                  f"    without knowing the load  {d['mid']:.3g} ({d['low']:.3g} to {d['high']:.3g})",
                  f"    20 users                  {load['moderate'][0]:.3g} to {load['moderate'][1]:.3g}",
                  f"    full load                 {load['busy'][0]:.3g} to {load['busy'][1]:.3g}"]
        if result["meter"] == "gpu":
            lines += ["  Your meter leaves out part of the server, so it should read lower than these."]
    return "\n".join(lines)


def reading(result: dict, phases: list[Phase]) -> str:
    """The public text. It holds no prompts, addresses, commands or host names."""
    lines = [f"grams-bench {result['version']}, {result['date']}",
             f"Requests of about {result['tokens_in']:,} tokens in and up to {result['tokens_out']:,} out, prompts all different"]
    for p in phases:
        lines.append(f"- {p.name}: {p.wh:,.2f} Wh in {p.seconds:,.0f} s, {p.watts:,.1f} W average"
                     + (f", {p.users} at once, {p.requests:,} requests, {p.failed} failed, {p.input_tokens:,} tokens in, "
                        f"{p.output_tokens:,} out" if p.users else ""))
    lines.append(f"- Anything else on the meter: {result['also_on_meter']}")
    return "\n".join(lines)


def form_link(result: dict, text: str) -> str:
    fields = {"template": "meter-reading.yml", "title": f"[Meter reading] {result['model']} on {result['hardware_text']}",
              "model": f"{result['model']}, {result['precision'] or 'precision not stated'}", "hardware": result["hardware_text"], "reading": text}
    if result["prediction"]:
        fields["prediction"] = json.dumps(result["prediction"], indent=1)
    return FORM + "?" + urlencode(fields)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="grams-bench", description=(__doc__ or "").split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=(__doc__ or "").split("\n\n", 1)[-1])
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    ap.add_argument("--url", default="http://localhost:8000/v1", help="your server's OpenAI-compatible address (default: %(default)s)")
    ap.add_argument("--model", help="the name your server uses (default: the first one it lists)")
    ap.add_argument("--api-key", help="if your server needs one")
    ap.add_argument("--meter", choices=sorted(METERS), required=True, help="what takes the reading")
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--power-command", help="a command that prints watts (default with --meter gpu: nvidia-smi)")
    source.add_argument("--power-url", help="an address that returns watts, such as a smart plug's")
    ap.add_argument("--power-field", help="where the watts are in a JSON reply, such as apower or StatusSNS.ENERGY.Power")
    ap.add_argument("--also-on-meter", default="not stated", metavar="TEXT", help='other things on this meter, or "nothing"')
    ap.add_argument("--catalogue-model", help="the model's OpenRouter name, for the prediction, if your server uses another")
    ap.add_argument("--hardware", help="your chip, such as h100, for the prediction")
    ap.add_argument("--gpus", type=int, default=1, help="how many chips are in the server (default: %(default)s)")
    ap.add_argument("--precision", choices=sorted(tc.QUANT_TO_BITS), help="weight format, for the prediction")
    ap.add_argument("--home", action="store_true", help="for one person's computer: idle, one user and four users")
    ap.add_argument("--minutes", type=float, default=15, help="length of the whole test (default: %(default)s)")
    ap.add_argument("--full-users", type=int, default=128, help="requests at once at full load (default: %(default)s)")
    ap.add_argument("--tokens-in", type=int, default=1000)
    ap.add_argument("--tokens-out", type=int, default=250)
    ap.add_argument("--price", type=float, help="your electricity price per kWh")
    ap.add_argument("--out", type=Path, default=Path("grams-bench.json"), help="result file (default: %(default)s)")
    return ap


def main(argv: list[str] | None = None, *, every: float = SAMPLE_S) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if a.meter == "server" and sys.platform == "darwin" and not (a.power_command or a.power_url):
        a.power_command = MAC_COMMAND
    if a.meter != "gpu" and not (a.power_command or a.power_url):
        ap.error(f"--meter {a.meter} needs --power-command or --power-url")
    if urlparse(a.url).scheme not in ("http", "https") or a.power_url and urlparse(a.power_url).scheme not in ("http", "https"):
        ap.error("addresses must start with http:// or https://")
    if a.minutes <= 0 or min(a.tokens_in, a.tokens_out, a.full_users, a.gpus) < 1:
        ap.error("--minutes, --tokens-in, --tokens-out, --full-users and --gpus must be above zero")
    loads = HOME_LOADS if a.home else SERVER_LOADS
    settle = MAC_SETTLE_S if a.power_command == MAC_COMMAND else 0.0
    if (need := 3 * settle / min(share for _, _, share in loads) / 60) > a.minutes + 1e-9:
        ap.error(f"this Mac's sensor updates once a minute, so the test needs --minutes {need:g} or more")
    if a.out.exists():
        ap.error(f"{a.out} already exists. Choose another --out, so that no earlier result is lost.")
    base = a.url.rstrip("/")
    try:
        read = power_reader(a.power_command, a.power_url, a.power_field)
        read()
        model = a.model
        if not model:
            headers = {"Authorization": f"Bearer {a.api_key}"} if a.api_key else {}
            try:
                with urllib.request.urlopen(urllib.request.Request(f"{base}/models", headers=headers), timeout=10) as reply:
                    model = str(json.loads(reply.read())["data"][0]["id"])
            except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
                raise BenchError(f"No model found at {base}/models: {exc}. Check --url, or give --model.") from exc

        def send(seed: str) -> tuple[int, int]:
            usage = post(f"{base}/chat/completions", {
                "model": model, "max_tokens": a.tokens_out, "messages": [{"role": "user", "content": prompt(a.tokens_in, seed)}],
            }, a.api_key)["usage"]
            return int(usage["prompt_tokens"]), int(usage["completion_tokens"])

        result = {
            "version": tc.__version__, "date": dt.date.today().isoformat(), "model": model, "precision": a.precision,
            "hardware_text": f"{a.hardware or 'chip not stated'}, {a.gpus} in the server", "meter": a.meter,
            "also_on_meter": a.also_on_meter, "tokens_in": a.tokens_in, "tokens_out": a.tokens_out,
            "prediction": predict(a.catalogue_model or model, a.hardware, a.precision, a.tokens_in, a.tokens_out), "phases": [],
        }
        # Saved first, so the result can test the prediction.
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"Prediction saved to {a.out}. Testing {model} for about {a.minutes:g} minutes. Leave the server alone.", file=sys.stderr)
        try:
            send("warm-up")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise BenchError(f"The server did not answer a test request: {exc}") from exc
        phases = []
        for name, at_once, share in loads:
            users = a.full_users if at_once is None else at_once
            print(f"  {name} ...", file=sys.stderr)
            phases.append(run_phase(name, users, a.minutes * 60 * share, read, send, every, settle))
            result["phases"] = [asdict(p) for p in phases]
            a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    except BenchError as exc:
        print(f"grams-bench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ngrams-bench: stopped. Finished parts are in the result file.", file=sys.stderr)
        return 130
    text = reading(result, phases)
    print("\n".join(("", summary(result, phases, a.price), "",
                     "To share it, open the link below. It fills in a public GitHub form with this text"
                     + (" and the prediction:" if result["prediction"] else ":"), "",
                     *("    " + line for line in text.splitlines()), "",
                     f"Under \"What took the reading?\", choose \"{METERS[a.meter][0]}\".", form_link(result, text), "",
                     "Nothing has been sent.")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
