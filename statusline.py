"""Claude Code live statusLine command backed by grams-per-token.

Reads Claude Code's statusLine JSON payload from stdin, parses the active session
transcript offline with usage_import.parse_claude_code() and report.estimate_call(),
and prints one compact status line showing the session's estimated CO2e range.

Configure in ~/.claude/settings.json:
    {
      "statusLine": {
        "type": "command",
        "command": "grams-statusline"
      }
    }

Or without installing the Python package:
    {
      "statusLine": {
        "type": "command",
        "command": "npx -y @gramly/cli statusline"
      }
    }

Standard library only. Offline by default; no prompts or transcript paths are written to cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
    from . import report
    from . import token_carbon as tc
    from . import usage_import as ui
else:  # run from a checkout
    import report
    import token_carbon as tc
    import usage_import as ui

__all__ = [
    "estimate_statusline_payload",
    "format_statusline",
    "config_snippet",
    "main",
]

MAX_CACHE_ENTRIES = 64


def _cache_file() -> Path:
    base = Path(os.environ.get("GRAMS_PER_TOKEN_CACHE", Path.home() / ".cache" / "grams-per-token"))
    return base / "statusline_cache.json"


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(path: Path, data: dict[str, dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Keep only the most recent entries so the file stays small.
        if len(data) > MAX_CACHE_ENTRIES:
            keys = list(data.keys())[-MAX_CACHE_ENTRIES:]
            data = {k: data[k] for k in keys}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _fmt_g(g: float) -> str:
    if g <= 0:
        return "0 g"
    if g >= 1000.0:
        kg = g / 1000.0
        return f"{kg:.2f} kg" if kg < 10 else f"{kg:.1f} kg"
    if g < 0.01:
        return f"{g:.3f} g"
    if g < 1.0:
        return f"{g:.2f} g"
    if g < 10.0:
        return f"{g:.2f} g"
    return f"{g:.1f} g"


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k"
    return str(n)


def _estimate_transcript(transcript_path: Path, *, provider: str = "Anthropic",
                         use_cache: bool = True) -> dict[str, Any]:
    """Estimate cumulative usage CO2e for a Claude Code JSONL transcript and its subagents, with mtime+size cache."""
    session = transcript_path.with_suffix("")      # subagents write their own files in a folder beside it
    files = [transcript_path, *sorted((session / "subagents").rglob("*.jsonl"))]
    stats = [f.stat() for f in files]
    size, mtime_ns = sum(s.st_size for s in stats), max(s.st_mtime_ns for s in stats)
    mkey = report.method_key()
    cache_key = hashlib.sha256(f"{transcript_path.resolve()}|{provider}|{mkey}".encode()).hexdigest()[:24]
    cpath = _cache_file()
    cache = _load_cache(cpath) if use_cache else {}
    hit = cache.get(cache_key)
    if (
        isinstance(hit, dict)
        and hit.get("size") == size
        and hit.get("mtime_ns") == mtime_ns
        and "failed_calls" in hit  # entries written before failures were counted
    ):
        return {**hit, "cache_hit": True}

    found: dict[str, ui.Call] = {}
    for f in files:
        for call in ui.parse_claude_code(f, provider=provider)[0]:
            found[call.call_id] = ui.better_copy(found.get(call.call_id, call), call)
    calls = list(found.values())
    if not calls:
        summary = {
            "size": size, "mtime_ns": mtime_ns,
            "calls": 0, "failed_calls": 0, "lo_g": 0.0, "mid_g": 0.0, "hi_g": 0.0, "embodied_g": 0.0,
            "tokens_prompt": 0, "tokens_cached": 0, "tokens_out": 0,
            "cache_hit": False,
        }
        if use_cache:
            cache[cache_key] = {k: v for k, v in summary.items() if k != "cache_hit"}
            _save_cache(cpath, cache)
        return summary

    speeds = report.speed_table(calls)
    timed_calls, _ = report.fill_speeds(calls, speeds)
    lo = mid = hi = emb = 0.0
    t_in = t_cached = t_out = failed = 0
    for c in timed_calls:
        est = report.estimate_call(c, offline=True)
        if "err" in est:
            failed += 1
        else:
            lo += est["lo"]
            mid += est["mid"]
            hi += est["hi"]
            emb += est["emb"]
        t_in += c.tokens_prompt
        t_cached += c.tokens_cached
        t_out += c.tokens_out

    summary = {
        "size": size, "mtime_ns": mtime_ns,
        "calls": len(calls), "failed_calls": failed,
        "lo_g": round(lo, 6), "mid_g": round(mid, 6), "hi_g": round(hi, 6), "embodied_g": round(emb, 6),
        "tokens_prompt": t_in, "tokens_cached": t_cached, "tokens_out": t_out,
        "cache_hit": False,
    }
    if use_cache:
        cache[cache_key] = {k: v for k, v in summary.items() if k != "cache_hit"}
        _save_cache(cpath, cache)
    return summary


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def estimate_statusline_payload(payload: dict[str, Any], *, provider: str = "Anthropic",
                                use_cache: bool = True) -> dict[str, Any]:
    """Compute status-line metrics from Claude Code's stdin JSON payload."""
    model_obj = _as_dict(payload.get("model"))
    model_id = str(model_obj.get("id") or "")
    model_label = str(model_obj.get("display_name") or model_id)
    cost_obj = _as_dict(payload.get("cost"))
    cost_usd = cost_obj.get("total_cost_usd")
    if not isinstance(cost_usd, (int, float)):
        cost_usd = None

    tpath_raw = payload.get("transcript_path")
    summary: dict[str, Any] | None = None
    if isinstance(tpath_raw, str) and tpath_raw.strip():
        tp = Path(tpath_raw).expanduser()
        if tp.is_file():
            try:
                summary = _estimate_transcript(tp, provider=provider, use_cache=use_cache)
            except OSError:
                summary = None

    # Fallback before the transcript file is flushed: estimate current_usage if present.
    if summary is None:
        cw = _as_dict(payload.get("context_window"))
        cur_raw = cw.get("current_usage")
        cur = cur_raw if isinstance(cur_raw, dict) else None
        if cur and model_id:
            try:
                est = report.estimate_response(
                    {"type": "message", "model": model_id, "usage": cur},
                    provider=provider,
                    offline=True,
                )
            except ValueError:
                est = {"err": "invalid"}
            if "err" in est:
                summary = {
                    "calls": 1, "failed_calls": 1, "lo_g": 0.0, "mid_g": 0.0, "hi_g": 0.0, "embodied_g": 0.0,
                    "tokens_prompt": 0, "tokens_cached": 0, "tokens_out": 0, "cache_hit": False,
                }
            else:
                c_read = int(cur.get("cache_read_input_tokens") or 0)
                c_write = int(cur.get("cache_creation_input_tokens") or 0)
                t_in = int(cur.get("input_tokens") or 0) + c_read + c_write
                t_out = int(cur.get("output_tokens") or 0)
                summary = {
                    "calls": 1, "failed_calls": 0,
                    "lo_g": round(est["lo"], 6), "mid_g": round(est["mid"], 6),
                    "hi_g": round(est["hi"], 6), "embodied_g": round(est["emb"], 6),
                    "tokens_prompt": t_in, "tokens_cached": c_read, "tokens_out": t_out,
                    "cache_hit": False,
                }

    if summary is None:
        summary = {
            "calls": 0, "failed_calls": 0, "lo_g": 0.0, "mid_g": 0.0, "hi_g": 0.0, "embodied_g": 0.0,
            "tokens_prompt": 0, "tokens_cached": 0, "tokens_out": 0, "cache_hit": False,
        }

    return {
        "model": model_label,
        "model_id": model_id,
        "cost_usd": cost_usd,
        "calls": summary["calls"],
        "failed_calls": summary["failed_calls"],
        "lo_g": summary["lo_g"],
        "mid_g": summary["mid_g"],
        "hi_g": summary["hi_g"],
        "embodied_g": summary["embodied_g"],
        "load_scenarios": [{k: c[k] for k in ("key", "label", "usage_g_low", "usage_g_high")}
                           for c in tc.load_scenarios(summary["mid_g"], 0.0)] if summary["mid_g"] > 0 else [],
        "tokens_prompt": summary["tokens_prompt"],
        "tokens_cached": summary["tokens_cached"],
        "tokens_out": summary["tokens_out"],
        "cache_hit": bool(summary.get("cache_hit")),
    }


def format_statusline(data: dict[str, Any], *, verbose: bool = False,
                      show_range: bool = True, with_cost: bool = False,
                      with_model: bool = False) -> str:
    """Render one terminal-safe status line."""
    parts: list[str] = []
    if with_model and data.get("model"):
        parts.append(str(data["model"]))
    if with_cost and data.get("cost_usd") is not None:
        parts.append(f"${data['cost_usd']:.2f}")

    mid = float(data.get("mid_g") or 0.0)
    calls = int(data.get("calls") or 0)
    failed = int(data.get("failed_calls") or 0)
    if failed and failed >= calls:
        parts.append("CO2e not estimated")
    elif calls == 0 or mid <= 0:
        parts.append("CO2e 0 g")
    elif show_range:
        # Server load is the biggest unknown, so show both ends of it instead of one middle figure.
        cases = {c["key"]: f"{_fmt_g(c['usage_g_low'])}-{_fmt_g(c['usage_g_high'])}" for c in tc.load_scenarios(mid, 0.0)}
        parts.append(f"CO2e {cases['busy']} on busy servers, {cases['light']} on quiet ones (middle grid figure)")
    else:
        parts.append(f"CO2e ~{_fmt_g(mid)} (default scenario)")
    if 0 < failed < calls:
        parts.append(f"{failed} of {calls} calls not estimated")

    if verbose and data.get("calls", 0) > 0:
        tot_tok = int(data.get("tokens_prompt") or 0) + int(data.get("tokens_out") or 0)
        t_in = int(data.get("tokens_prompt") or 0)
        t_cached = int(data.get("tokens_cached") or 0)
        if t_in > 0 and t_cached > 0:
            pct = round(100 * t_cached / t_in)
            parts.append(f"{_fmt_tok(tot_tok)} tok ({pct}% cached)")
        else:
            parts.append(f"{_fmt_tok(tot_tok)} tok")
        n = int(data["calls"])
        parts.append(f"{n} call" if n == 1 else f"{n} calls")
    return " | ".join(parts)


def format_short(data: dict[str, Any]) -> str:
    """A segment for other status bars, such as ccstatusline: the range across server loads at our middle grid figure."""
    mid = float(data.get("mid_g") or 0.0)
    if data.get("failed_calls") and data["failed_calls"] >= data.get("calls", 0):
        return "CO2e n/a"
    if mid <= 0:
        return "CO2e 0 g"
    ends = [g for c in tc.load_scenarios(mid, 0.0) for g in (c["usage_g_low"], c["usage_g_high"])]
    return f"CO2e {_fmt_g(min(ends))}-{_fmt_g(max(ends))} (mid grid)"


def config_snippet(command: str = "grams-statusline") -> str:
    return json.dumps({"statusLine": {"type": "command", "command": command}}, indent=2)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Claude Code statusLine CO2e estimator (offline)")
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {tc.__version__}")
    ap.add_argument("--transcript", help="read a Claude Code session JSONL file directly instead of stdin")
    ap.add_argument("--provider", default="Anthropic",
                    help="serving provider for Claude Code calls (Anthropic, Bedrock, Vertex)")
    ap.add_argument("--verbose", action="store_true", help="include token total, cache share and call count")
    ap.add_argument("--no-range", action="store_true", help="print the default scenario only, without the server load cases")
    ap.add_argument("--short", action="store_true", help="print only the CO2e range, for a segment in another status bar")
    ap.add_argument("--with-cost", action="store_true", help="include Claude Code's session USD cost")
    ap.add_argument("--with-model", action="store_true", help="include the active model display name")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a status line")
    ap.add_argument("-q", "--quiet", action="store_true", help="emit nothing when the session has zero calls")
    ap.add_argument("--no-cache", action="store_true", help="disable the mtime/size transcript cache")
    ap.add_argument("--print-config", action="store_true",
                    help="print the ~/.claude/settings.json statusLine snippet and exit")
    args = ap.parse_args(argv)

    if args.print_config:
        print(config_snippet())
        return 0

    payload: dict[str, Any] = {}
    if args.transcript:
        payload["transcript_path"] = args.transcript
    elif not sys.stdin.isatty():
        raw = sys.stdin.read().strip()
        if raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    payload = parsed
            except ValueError:
                payload = {}

    data = estimate_statusline_payload(payload, provider=args.provider, use_cache=not args.no_cache)
    if args.json:
        print(json.dumps(data))
    elif args.quiet and data.get("calls", 0) == 0:
        return 0
    elif args.short:
        print(format_short(data))
    else:
        print(format_statusline(
            data,
            verbose=args.verbose,
            show_range=not args.no_range,
            with_cost=args.with_cost,
            with_model=args.with_model,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
