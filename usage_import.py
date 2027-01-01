"""Read local AI usage logs into one clean record per model call, for the usage report.

Sources (v0.1):
    Claude Code   session JSONL under $CLAUDE_CONFIG_DIR/projects, ~/.claude/projects, ~/.config/claude/projects
    Codex CLI     session JSONL under $CODEX_HOME/sessions or ~/.codex/sessions
    OpenRouter    Activity CSV (or generation JSON/JSONL) exported from the website

Normalising rules (each has a fixture test in test_report.py):
    - One record per call. Claude Code writes one JSONL line per content block, all carrying the same
      usage: deduplicate on message.id + requestId. Codex token_count events carry running totals: use
      token_usage_record (one per response_id) when the file has them, else token_count's
      last_token_usage, skipping events whose running total did not change.
    - Cached tokens added back. Anthropic-style input_tokens exclude cache reads and writes, so
      prompt = input + cache read + cache write and cached = cache read. OpenAI/Codex input already
      includes cached tokens.
    - Provider names match data/provider_zones.json ("Anthropic", "OpenAI"); OpenRouter keeps the upstream
      provider, never "OpenRouter".
    - Model ids become OpenRouter slugs (claude-opus-5-5 -> anthropic/claude-opus-5.5).
    - Each call keeps its own timestamp; generation time is taken only from OpenRouter records.
    - Unknown or malformed lines are skipped and counted, never fatal.

Only numbers are kept: model, provider, token counts, timestamps, and hashed project and session ids.
Message text is never read into a record. Standard library only.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Iterator

__all__ = [
    "SCHEMA_VERSION",
    "AGENTS",
    "AGENT_LABEL",
    "Call",
    "ParseStats",
    "SourceSummary",
    "UsageStore",
    "ImportResult",
    "PARSERS",
    "short_hash",
    "model_slug",
    "claude_dirs",
    "codex_dirs",
    "gemini_dirs",
    "antigravity_dirs",
    "pi_dirs",
    "opencode_dirs",
    "session_files",
    "summarise",
    "parse_claude_code",
    "parse_codex",
    "codex_logged_totals",
    "parse_gemini_cli",
    "parse_antigravity",
    "parse_pi",
    "parse_opencode",
    "parse_openrouter",
    "default_cache_path",
    "stored_call_id",
    "file_key",
    "import_files",
    "call_hash",
    "parse_settings",
    "as_dict",
    "now_iso",
]


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}

USAGE_SPEC: dict[str, Any] = json.loads((Path(__file__).parent / "data" / "usage_sources.json").read_text(encoding="utf-8"))
SCHEMA_VERSION = 8
AGENTS = ("claude-code", "codex", "pi", "opencode", "gemini-cli", "antigravity", "openrouter")
AGENT_LABEL: dict[str, str] = {"claude-code": "Claude Code", "codex": "Codex CLI", "pi": "pi", "opencode": "OpenCode",
               "gemini-cli": "Gemini CLI", "antigravity": "Antigravity CLI", "openrouter": "OpenRouter"}
AGENT_LABEL.update({key: cfg["label"] for key, cfg in USAGE_SPEC["sources"].items()})
MAX_TIMED_S = 1800                    # a reply timed longer than this is treated as untimed (stalled or resumed)

CODEX_PROVIDERS = {"openai": "OpenAI", "azure": "Azure", "openrouter": None}
LOCAL_CODEX_PROVIDERS = set(USAGE_SPEC["local_providers"])
AGENT_PROVIDERS = {
    "anthropic": "Anthropic", "openai": "OpenAI", "google": "Google", "vertex": "Google",
    "google-vertex": "Google", "azure": "Azure", "bedrock": "Amazon Bedrock",
    "amazon-bedrock": "Amazon Bedrock", "aws-bedrock": "Amazon Bedrock", "openrouter": None,
    "deepseek": "DeepSeek", "mistral": "Mistral", "xai": "xAI", "groq": "Groq",
    "fireworks": "Fireworks", "together": "Together", "deepinfra": "DeepInfra",
}


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:n]


@dataclass
class Call:
    call_id: str
    agent: str
    model_raw: str
    model: str
    provider: str | None
    created_at: str | None            # aware UTC ISO 8601
    tokens_prompt: int                # every prompt token sent, cached ones included
    tokens_cached: int                # cache reads
    tokens_cache_write: int = 0
    tokens_out: int = 0               # output tokens, reasoning included
    tokens_reasoning: int = 0
    generation_time_ms: float | None = None   # request sent -> reply finished, as the agent logged it
    latency_ms: float | None = None
    streamed: bool = False
    project_hash: str = ""
    session_hash: str = ""
    subagent: bool = False
    logged_cost_usd: float | None = None
    quantization: str | None = None   # serving precision the provider reported (OpenRouter records)
    hardware: str | None = None       # accelerator the record names, when it names one
    file_key: str = ""
    # False when the source gave no cached-token count: tokens_cached is then 0 for the estimate
    # (the uncached upper case) but is not an observed cache miss.
    cache_observed: bool = True
    endpoint_tag: str | None = None   # provider endpoint tag, e.g. "mistral/eu" (OpenRouter records)
    data_region: str | None = None    # requested data region, "us" or "europe" (OpenRouter records)
    request_hash: str | None = None   # optional telemetry reconciliation key
    endpoint_region: str | None = None
    workload: str | None = None


@dataclass
class ParseStats:
    lines: int = 0
    calls: int = 0
    duplicates: int = 0               # repeated lines for a call already read in this file
    skipped: int = 0                  # unreadable or unusable lines (bad JSON, missing usage, synthetic, errors)
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    totals_checked: int = 0           # files whose own running totals were compared with the parsed calls
    totals_off: int = 0               # ... of which input or output differed by more than 1%

    def skip(self, why: str) -> None:
        self.skipped += 1
        self.skipped_reasons[why] = self.skipped_reasons.get(why, 0) + 1

    def merge(self, other: "ParseStats") -> None:
        self.lines += other.lines
        self.calls += other.calls
        self.duplicates += other.duplicates
        self.skipped += other.skipped
        self.totals_checked += other.totals_checked
        self.totals_off += other.totals_off
        for k, v in other.skipped_reasons.items():
            self.skipped_reasons[k] = self.skipped_reasons.get(k, 0) + v


# --- names ---------------------------------------------------------------------
_DATE_SUFFIX = re.compile(r"-(?:\d{8}|\d{4}-\d{2}-\d{2}|latest)$")
_VERSION_PAIR = re.compile(r"(?<=-)(\d{1,2})-(\d{1,2})(?=-|$)")


def model_slug(raw: str, maker: str) -> str:
    """Map an agent's model name to an OpenRouter slug.

    claude-opus-5-5 -> anthropic/claude-opus-5.5; claude-3-5-sonnet-20241022 -> anthropic/claude-3.5-sonnet;
    gpt-5.4 -> openai/gpt-5.4. Names that already carry a maker prefix are kept.
    """
    s = (raw or "").strip().lower()
    s = re.sub(r"\[[^\[\]]*\]$", "", s)        # claude-opus-4-6[1m]; no "[" inside, or long names take seconds
    if not s:
        return ""
    if "/" in s:
        return s
    s = _DATE_SUFFIX.sub("", s)
    if maker == "anthropic":
        s = _VERSION_PAIR.sub(r"\1.\2", s)
    return f"{maker}/{s}"


def _iso(ts) -> str | None:
    if ts in (None, ""):
        return None
    try:
        if isinstance(ts, (int, float)):
            t = float(ts)
            dt = datetime.fromtimestamp(t / 1000 if t > 1e11 else t, tz=timezone.utc)
        else:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except (ValueError, OverflowError, OSError):
        return None


def _int(v) -> int:
    try:
        return max(0, int(v or 0))
    except (TypeError, ValueError):
        return 0


# --- discovery -------------------------------------------------------------------
def _home() -> Path:
    return Path.home()


def claude_dirs() -> list[Path]:
    """Claude Code project folders that exist, most specific first, without duplicates."""
    cands: list[Path] = []
    for d in (os.environ.get("CLAUDE_CONFIG_DIR") or "").split(","):
        if d.strip():
            cands.append(Path(d.strip()).expanduser() / "projects")
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        cands.append(Path(xdg) / "claude" / "projects")
    cands += [_home() / ".claude" / "projects", _home() / ".config" / "claude" / "projects"]
    return _unique_existing(cands)


def codex_dirs() -> list[Path]:
    cands = []
    if os.environ.get("CODEX_HOME"):
        cands.append(Path(os.environ["CODEX_HOME"]).expanduser() / "sessions")
    cands.append(_home() / ".codex" / "sessions")
    cands.extend(d.parent / "archived_sessions" for d in list(cands))
    return _unique_existing(cands)


def gemini_dirs() -> list[Path]:
    """Gemini CLI saves each chat as tmp/<project hash>/chats/*.json under ~/.gemini."""
    cands = []
    if os.environ.get("GEMINI_CLI_HOME"):
        cands.append(Path(os.environ["GEMINI_CLI_HOME"]).expanduser() / ".gemini" / "tmp")
    cands.append(_home() / ".gemini" / "tmp")
    return _unique_existing(cands)


def antigravity_dirs() -> list[Path]:
    """The Antigravity CLI (agy) keeps one folder per conversation under ~/.gemini/antigravity-cli/brain."""
    return _unique_existing([_home() / ".gemini" / "antigravity-cli" / "brain"])


def pi_dirs() -> list[Path]:
    """pi coding agent stores session JSONL under $PI_AGENT_DIR/sessions or ~/.pi/agent/sessions."""
    cands = []
    if os.environ.get("PI_AGENT_DIR"):
        cands.append(Path(os.environ["PI_AGENT_DIR"]).expanduser() / "sessions")
    cands.append(_home() / ".pi" / "agent" / "sessions")
    return _unique_existing(cands)


def opencode_dirs() -> list[Path]:
    """OpenCode stores opencode.db (and legacy storage/message JSON) under ~/.local/share/opencode."""
    cands = []
    if os.environ.get("OPENCODE_DATA_DIR"):
        cands.append(Path(os.environ["OPENCODE_DATA_DIR"]).expanduser())
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        cands.append(Path(xdg).expanduser() / "opencode")
    cands.append(_home() / ".local" / "share" / "opencode")
    for env_key in ("LOCALAPPDATA", "APPDATA"):
        if os.environ.get(env_key):
            cands.append(Path(os.environ[env_key]).expanduser() / "opencode")
    return _unique_existing(cands)


def _unique_existing(paths: Iterable[Path]) -> list[Path]:
    out, seen = [], set()
    for p in paths:
        try:
            r = p.resolve()
            is_dir = r.is_dir()
        except OSError:
            continue
        if is_dir and r not in seen:
            seen.add(r)
            out.append(r)
    return out


def session_files(dirs: Iterable[Path], agent: str = "") -> list[Path]:
    """Session log files under the given folders, in each agent's own layout."""
    files: set[Path] = set()
    for d in dirs:
        root = Path(d)
        if agent == "gemini-cli":
            # Gemini CLI writes .jsonl since 2026. Resuming an old .json chat copies all of it into a .jsonl beside it.
            files.update(p for p in root.glob("*/chats/*.json") if p.is_file() and not p.with_suffix(".jsonl").is_file())
            files.update(p for p in root.glob("*/chats/**/*.jsonl") if p.is_file())
        elif agent == "antigravity":
            # transcript_full.jsonl holds every step; transcript.jsonl and chunks/ repeat it.
            files.update(p for p in root.glob("*/.system_generated/logs/transcript_full.jsonl") if p.is_file())
        elif agent == "opencode":
            db_file = root / "opencode.db"
            if db_file.is_file():
                files.add(db_file)
            msg_dir = root / "storage" / "message"
            if msg_dir.is_dir():
                files.update(p for p in msg_dir.rglob("*.json") if p.is_file())
            for p in root.glob("*.json"):
                if p.is_file() and p.name not in {"auth.json", "config.json", "opencode.json"}:
                    files.add(p)
        else:
            files.update(p for p in root.rglob("*.jsonl") if p.is_file())
    return sorted(files)


def _secs(ts) -> float | None:
    iso = _iso(ts)
    return datetime.fromisoformat(iso).timestamp() if iso else None


def _timed_ms(start: float | None, end: float | None) -> float | None:
    if start is None or end is None or not (0 < end - start <= MAX_TIMED_S):
        return None
    return round((end - start) * 1000, 1)


@dataclass
class SourceSummary:
    agent: str
    folders: list[str]
    files: list[Path]
    first: str | None
    last: str | None

    def describe(self) -> str:
        span = f"{self.first} to {self.last}" if self.first else "no dates"
        return (f"{AGENT_LABEL[self.agent]}: {len(self.files)} session file(s) in "
                f"{', '.join(self.folders) or '(none)'}; files modified {span}")


def summarise(agent: str, folders: list[Path], files: list[Path]) -> SourceSummary:
    mt = []
    for f in files:
        try:
            mt.append(f.stat().st_mtime)
        except OSError:
            pass
    day = lambda t: datetime.fromtimestamp(t).date().isoformat()   # noqa: E731
    return SourceSummary(agent, [str(f) for f in folders], files,
                         day(min(mt)) if mt else None, day(max(mt)) if mt else None)


# --- parsers ---------------------------------------------------------------------
def _lines(path: Path) -> Iterator[tuple[int, str]]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if line.strip():
                yield i, line


def parse_claude_code(path: Path, *, provider: str = "Anthropic", file_key: str = "",
                      names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per assistant response in a Claude Code session file."""
    st = ParseStats()
    calls: dict[str, Call] = {}
    sub_file = "subagents" in Path(path).parts
    # Timing: Claude Code writes an "api-request" line when it sends a request and one assistant line per
    # finished content block, so request -> last block is the reply's duration (thinking included).
    req_at: float | None = None
    started: dict[str, float] = {}
    for _i, line in _lines(path):
        st.lines += 1
        try:
            o = json.loads(line)
        except ValueError:
            st.skip("bad JSON")
            continue
        if not isinstance(o, dict):
            continue
        if o.get("type") == "api-request":
            req_at = _secs(o.get("timestamp"))
            continue
        if o.get("type") != "assistant":
            continue
        msg = o.get("message")
        if not isinstance(msg, dict):
            st.skip("assistant line without usage or model")
            continue
        usage = msg.get("usage")
        model = msg.get("model")
        if not isinstance(usage, dict) or not model:
            st.skip("assistant line without usage or model")
            continue
        if model == "<synthetic>" or o.get("isApiErrorMessage"):
            st.skip("synthetic or API error message")
            continue
        mid = msg.get("id") or o.get("uuid") or ""
        if not mid and not o.get("requestId"):
            mid = f"line-{short_hash(str(path))}-{_i}"
        cid = f"claude-code:{mid}:{o.get('requestId') or ''}"
        if cid in calls:
            st.duplicates += 1
            prior = calls[cid]
            prior.tokens_out = max(prior.tokens_out, _int(usage.get("output_tokens")))
            det = usage.get("output_tokens_details")
            if isinstance(det, dict):
                reasoning = _int(det.get("thinking_tokens") or det.get("reasoning_tokens"))
                prior.tokens_reasoning = max(prior.tokens_reasoning, min(reasoning, prior.tokens_out))
            if cid in started:
                calls[cid].generation_time_ms = _timed_ms(started[cid], _secs(o.get("timestamp")))
            continue
        if req_at is not None:
            started[cid] = req_at              # the request this reply answers; one reply per request line
            req_at = None
        cache_read = _int(usage.get("cache_read_input_tokens"))
        cache_write = _int(usage.get("cache_creation_input_tokens"))
        out = _int(usage.get("output_tokens"))
        det = _as_dict(usage.get("output_tokens_details"))
        cwd = str(o.get("cwd") or Path(path).parent.name)
        p_hash = short_hash(cwd)
        if names is not None:
            names.setdefault(p_hash, Path(cwd).name or cwd)
        calls[cid] = Call(
            request_hash=short_hash(str(o["requestId"]), 24) if o.get("requestId") else None,
            call_id=cid, agent="claude-code", model_raw=str(model), model=model_slug(str(model), "anthropic"),
            provider=provider, created_at=_iso(o.get("timestamp")),
            tokens_prompt=_int(usage.get("input_tokens")) + cache_read + cache_write,
            cache_observed=usage.get("cache_read_input_tokens") is not None,
            tokens_cached=cache_read, tokens_cache_write=cache_write, tokens_out=out,
            tokens_reasoning=min(_int(det.get("thinking_tokens") or det.get("reasoning_tokens")), out),
            project_hash=p_hash, session_hash=short_hash(str(o.get("sessionId") or path)),
            subagent=bool(o.get("isSidechain")) or sub_file, file_key=file_key,
            generation_time_ms=_timed_ms(started.get(cid), _secs(o.get("timestamp"))),
        )
    st.calls = len(calls)
    return list(calls.values()), st


class _RunningTotal:
    """What a file's own running totals say its calls used. A forked or resumed session's total can start
    from the parent's count (baseline = first total minus that call's own usage) or restart from zero."""

    def __init__(self) -> None:
        self.done_in = self.done_out = 0
        self.base: tuple[int, int] | None = None
        self.cur = (0, 0)
        self.seen = False

    def see(self, tot: dict, last: dict | None) -> None:
        i, o = _int(tot.get("input_tokens")), _int(tot.get("output_tokens"))
        if self.base is not None and (i < self.cur[0] or o < self.cur[1]):      # restarted
            self.done_in += self.cur[0] - self.base[0]
            self.done_out += self.cur[1] - self.base[1]
            self.base = None
        if self.base is None:
            lu = last or {}
            self.base = (i - _int(lu.get("input_tokens")), o - _int(lu.get("output_tokens")))
        self.cur, self.seen = (i, o), True

    def total(self) -> tuple[int, int]:
        b = self.base or (0, 0)
        return self.done_in + self.cur[0] - b[0], self.done_out + self.cur[1] - b[1]


CODEX_COPY_S = 2.0      # Codex writes the copied lines together with the fork's first line


def parse_codex(path: Path, *, file_key: str = "",
                names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per model response in a Codex CLI session (rollout) file."""
    st = ParseStats()
    model = ""
    cwd = ""
    session = str(path)
    family = ""                                    # the session this one was forked from, or itself
    copied_until: float | None = None              # a fork's file opens with lines copied from its parent
    provider: str | None = "OpenAI"
    local = False
    records: list[tuple[str, dict, str, str | None, float | None]] = []   # (id, usage, model, time, ms)
    counts: list[tuple[str, dict, str, str | None, float | None]] = []
    # Timing: Codex logs no request-start line, so a reply is timed from what triggered it (the user's
    # message, a tool result or the previous reply) to its usage record. Client-side delays count as
    # generation time, so this is a lower bound on speed. Older files without usage records stay untimed.
    trigger: float | None = None
    prev_total = None
    repeated_totals = 0
    logged = _RunningTotal()                       # Codex's own running total, for the self-check
    for i, line in _lines(path):
        st.lines += 1
        try:
            o = json.loads(line)
        except ValueError:
            st.skip("bad JSON")
            continue
        if not isinstance(o, dict):
            st.skip("not a JSON object")
            continue
        t = o.get("type")
        p = _as_dict(o.get("payload"))
        now = _secs(o.get("timestamp"))
        if copied_until is not None and now is not None and now <= copied_until:
            trigger = None                         # copied lines are stamped when copied: the gaps time nothing
        if t == "response_item" and (str(p.get("type", "")).endswith("_output")
                                     or (p.get("type") == "message" and p.get("role") == "user")):
            trigger = now
        if t == "session_meta":
            own = str(p.get("id") or p.get("session_id") or session)
            if not family:                         # later ones are copied from the session it was forked from
                cwd = str(p.get("cwd") or cwd)
                session = own
                mp = str(p.get("model_provider") or "openai").lower()
                local = mp in LOCAL_CODEX_PROVIDERS
                provider = CODEX_PROVIDERS.get(mp, mp)
                if p.get("forked_from_id") and now is not None:
                    copied_until = now + CODEX_COPY_S
            family = str(p.get("forked_from_id") or own)
        elif t == "turn_context":
            model = str(p.get("model") or model)
            cwd = str(p.get("cwd") or cwd)
        elif t == "token_usage_record":
            u = p.get("usage")
            if not isinstance(u, dict):
                st.skip("usage record without usage")
                continue
            if isinstance(p.get("thread_token_usage"), dict):
                logged.see(p["thread_token_usage"], p.get("usage") if isinstance(p.get("usage"), dict) else None)
            rid = str(p.get("response_id") or f"{session}:{o.get('ordinal', i)}")
            records.append((f"codex:{rid}", u, str(p.get("model") or model), o.get("timestamp"),
                            _timed_ms(trigger, now)))
            trigger = now
        elif t == "event_msg" and p.get("type") == "token_count":
            info = p.get("info")
            if not isinstance(info, dict):
                continue                               # rate-limit-only update, not a call
            tot, last = info.get("total_token_usage"), info.get("last_token_usage")
            if records:
                continue                               # the usage records already hold this call
            # Codex copies running totals into a subagent's file without the parent's usage records, so
            # these calls could not be matched with the parent's. They are counted in the parent's file.
            if copied_until is not None and now is not None and now <= copied_until:
                continue
            if isinstance(tot, dict):
                logged.see(tot, last if isinstance(last, dict) else None)
            if not isinstance(last, dict):
                st.skip("token_count without last_token_usage")
                continue
            if tot is not None and tot == prev_total:
                repeated_totals += 1                   # repeated running total: no new call
                continue
            prev_total = tot
            # Untimed: the running-total event is written after the tool output that follows the reply.
            # A fork copies its parent's lines, so name the call by the running total both files show.
            mark = short_hash(json.dumps([tot, last], sort_keys=True), 24) if isinstance(tot, dict) else o.get("ordinal", i)
            counts.append((f"codex:{family if isinstance(tot, dict) else session}:{mark}", last, model,
                           o.get("timestamp"), None))
    if local:
        st.skip("local model session (estimated separately from v0.3)")
        return [], st
    # A session begun by an older Codex has running totals first and usage records later. The last total can
    # belong to the first record.
    if records and counts and all(_int(counts[-1][1].get(k)) == _int(records[0][1].get(k))
                                  for k in ("input_tokens", "output_tokens")):
        counts.pop()
    recorded = {r[0] for r in records}
    chosen = counts + records
    if not records:
        st.duplicates += repeated_totals
    p_hash = short_hash(cwd or str(Path(path).parent))
    if names is not None and cwd:
        names.setdefault(p_hash, Path(cwd).name or cwd)
    calls: dict[str, Call] = {}
    for cid, u, mdl, ts, ms in chosen:
        if cid in calls:
            st.duplicates += 1
            continue
        if not mdl:
            st.skip("call before any model was named")
            continue
        out = _int(u.get("output_tokens"))
        prompt = _int(u.get("input_tokens"))
        calls[cid] = Call(
            request_hash=short_hash(cid.removeprefix("codex:"), 24) if cid in recorded else None,
            call_id=cid, agent="codex", model_raw=mdl, model=model_slug(mdl, "openai"), provider=provider,
            created_at=_iso(ts), tokens_prompt=prompt,
            cache_observed=u.get("cached_input_tokens") is not None,
            tokens_cached=min(_int(u.get("cached_input_tokens")), prompt),
            tokens_cache_write=min(_int(u.get("cache_write_input_tokens")), prompt),
            tokens_out=out, tokens_reasoning=min(_int(u.get("reasoning_output_tokens")), out),
            project_hash=p_hash, session_hash=short_hash(session), file_key=file_key,
            generation_time_ms=ms,
        )
    st.calls = len(calls)
    if logged.seen and calls:
        st.totals_checked = 1
        theirs_in, theirs_out = logged.total()
        for ours, theirs in ((sum(c.tokens_prompt for c in calls.values()), theirs_in),
                             (sum(c.tokens_out for c in calls.values()), theirs_out)):
            if abs(ours - theirs) > 0.01 * max(ours, theirs, 1):
                st.totals_off = 1
    return list(calls.values()), st


def codex_logged_totals(path: Path) -> dict[str, int]:
    """Codex's own running totals at the end of a session (for checking the importer)."""
    last: dict = {}
    for _i, line in _lines(path):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if not isinstance(o, dict):
            continue
        p = _as_dict(o.get("payload"))
        if o.get("type") == "token_usage_record" and isinstance(p.get("thread_token_usage"), dict):
            last = p["thread_token_usage"]
        elif o.get("type") == "event_msg" and p.get("type") == "token_count" and isinstance(p.get("info"), dict):
            last = p["info"].get("total_token_usage") or last
    return {k: _int(v) for k, v in last.items()}


_EFFORT_SUFFIX = re.compile(USAGE_SPEC["effort_suffix"])


def _google_tool_slug(raw: str) -> tuple[str, str]:
    """(slug, maker) for a model name in a Google agent's log; drops a trailing effort level (gemini-4-neon-high)."""
    s = _EFFORT_SUFFIX.sub("", (raw or "").strip().lower())
    if s.startswith("claude"):
        return model_slug(s, "anthropic"), "anthropic"
    if s.startswith(("gpt", "o1", "o3", "o4")):
        return model_slug(s, "openai"), "openai"
    return model_slug(s, "google"), "google"


def _gemini_chat(path: Path, st: ParseStats) -> tuple[dict, list[dict]]:
    """(chat details, messages) from either format: one JSON object, or a line per change to the chat.

    A reply is written again when its tokens arrive, so the last copy with tokens counts. Replies the user
    rewound past stay in: their tokens were used.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    if Path(path).suffix != ".jsonl":
        whole = json.loads(text)
        records = [whole]
    else:
        records = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except ValueError:
                st.skip("bad JSON")
    info: dict = {}
    messages: dict[Any, dict] = {}
    for o in records:
        if not isinstance(o, dict):
            st.skip("not a chat file")
            continue
        change = o["$set"] if isinstance(o.get("$set"), dict) else o
        if "type" in change and "id" in change:
            found = [change]
        else:
            for k in ("sessionId", "projectHash"):
                info.setdefault(k, change.get(k)) if change.get(k) else None
            found = change["messages"] if isinstance(change.get("messages"), list) else []
        for m in found:
            st.lines += 1
            if isinstance(m, dict):
                key = m.get("id") or f"line-{st.lines}"
                st.duplicates += key in messages and len(records) == 1
                if key not in messages or isinstance(m.get("tokens"), dict):
                    messages[key] = {**m, "id": key}
    return info, list(messages.values())


def parse_gemini_cli(path: Path, *, file_key: str = "",
                     names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per model reply in a Gemini CLI chat file (~/.gemini/tmp/<project>/chats/).

    Gemini counts thinking outside the output: total = input + output + thoughts + tool. Output here is
    output + thoughts, and tool-use prompt tokens are added to the prompt. Input already includes cache reads.
    """
    st = ParseStats()
    d, messages = _gemini_chat(path, st)
    session = str(d.get("sessionId") or path)
    folder = Path(path).parent
    subagent = folder.name != "chats"              # chats/<parent session>/<subagent>.jsonl
    p_hash = short_hash(str(d.get("projectHash") or (folder.parent if subagent else folder).parent.name))
    calls: dict[str, Call] = {}
    for m in messages:
        if m.get("type") != "gemini":
            continue
        t = m.get("tokens")
        if not isinstance(t, dict) or not m.get("model"):
            st.skip("reply without tokens or model")
            continue
        cid = f"gemini-cli:{session}:{m['id']}"
        thoughts = _int(t.get("thoughts"))
        out = _int(t.get("output")) + thoughts
        prompt = _int(t.get("input")) + _int(t.get("tool"))
        slug, _maker = _google_tool_slug(str(m["model"]))
        calls[cid] = Call(
            call_id=cid, agent="gemini-cli", model_raw=str(m["model"]), model=slug, provider="Google",
            created_at=_iso(m.get("timestamp")), tokens_prompt=prompt,
            cache_observed=t.get("cached") is not None,
            tokens_cached=min(_int(t.get("cached")), prompt), tokens_out=out, tokens_reasoning=thoughts,
            project_hash=p_hash, session_hash=short_hash(session), subagent=subagent, file_key=file_key)
    st.calls = len(calls)
    return list(calls.values()), st


def parse_antigravity(path: Path, *, file_key: str = "",
                      names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per planner response in an Antigravity CLI transcript (brain/<id>/.system_generated/logs/).

    input_tokens excludes cache reads, so the prompt is input + cache_read. No thinking count is logged:
    shown thinking text appears to be inside output_tokens, which cannot be confirmed for hidden thinking.
    Claude models here are served through Google Cloud.
    """
    st = ParseStats()
    conv = Path(path).parents[2].name
    calls: dict[str, Call] = {}
    for i, line in _lines(path):
        st.lines += 1
        try:
            o = json.loads(line)
        except ValueError:
            st.skip("bad JSON")
            continue
        if not isinstance(o, dict) or o.get("type") != "PLANNER_RESPONSE":
            continue
        if o.get("output_tokens") is None or not o.get("model"):
            st.skip("response without tokens or model")
            continue
        cid = f"antigravity:{conv}:{o.get('step_index')}:{i}"     # a step can hold several responses
        if cid in calls:
            st.duplicates += 1
            continue
        cache_read = _int(o.get("cache_read_tokens"))
        slug, _maker = _google_tool_slug(str(o["model"]))
        calls[cid] = Call(
            call_id=cid, agent="antigravity", model_raw=str(o["model"]), model=slug, provider="Google",
            created_at=_iso(o.get("created_at")), tokens_prompt=_int(o.get("input_tokens")) + cache_read,
            cache_observed=o.get("cache_read_tokens") is not None,
            tokens_cached=cache_read, tokens_out=_int(o.get("output_tokens")),
            project_hash=short_hash(conv), session_hash=short_hash(conv), file_key=file_key)
    st.calls = len(calls)
    return list(calls.values()), st


def _infer_maker(raw_model: str, raw_provider: str | None = None) -> str:
    """Who made a model named without its maker. The dashboard reads the same table."""
    low = (raw_model or "").strip().lower()
    table = USAGE_SPEC["makers"]
    for start, maker in table["prefix"]:
        if low.startswith(start):
            return maker
    for part, maker in table["contains"]:
        if part in low:
            return maker
    return table["provider"].get(((raw_provider or "").strip().lower().split() or [""])[0], "")


def _norm_provider(raw_provider: str | None) -> tuple[str | None, bool]:
    """Return (canonical_provider_or_None, is_local)."""
    if not raw_provider:
        return None, False
    p = str(raw_provider).strip().lower()
    if p in LOCAL_CODEX_PROVIDERS:
        return None, True
    if p in AGENT_PROVIDERS:
        return AGENT_PROVIDERS[p], False
    return str(raw_provider).strip(), False


def parse_pi(path: Path, *, file_key: str = "",
             names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per assistant usage entry in a pi coding-agent session JSONL file."""
    st = ParseStats()
    cwd = ""
    session = Path(path).stem
    calls: dict[str, Call] = {}
    for i, line in _lines(path):
        st.lines += 1
        try:
            o = json.loads(line)
        except ValueError:
            st.skip("bad JSON")
            continue
        if not isinstance(o, dict):
            continue
        t = o.get("type")
        if t == "session":
            if isinstance(o.get("id"), str) and o["id"]:
                session = o["id"]
            if isinstance(o.get("cwd"), str) and o["cwd"]:
                cwd = o["cwd"]
            continue
        if t != "message":
            continue
        msg = o.get("message")
        if not isinstance(msg, dict):
            continue
        usage = msg.get("usage")
        model = msg.get("model")
        if not isinstance(usage, dict) or not model:
            continue
        provider, is_local = _norm_provider(msg.get("provider"))
        if is_local:
            st.skip("local model call")
            continue
        base_in = _int(usage.get("input") if usage.get("input") is not None else usage.get("inputTokens"))
        cache_read = _int(usage.get("cacheRead"))
        cache_write = _int(usage.get("cacheWrite"))
        prompt = base_in + cache_read + cache_write
        out = _int(usage.get("output") if usage.get("output") is not None else usage.get("outputTokens"))
        reasoning = min(_int(usage.get("reasoning") or usage.get("thinkingTokens")), out)
        if prompt == 0 and out == 0:
            st.skip("zero-token message")
            continue
        maker = _infer_maker(str(model), msg.get("provider"))
        slug = model_slug(str(model), maker) if maker else str(model).strip().lower()
        # A forked session copies its parent's entries, id and time included, so leave the session out.
        mid = msg.get("id") or o.get("id")
        cid = f"pi:{mid}:{o.get('timestamp') or msg.get('timestamp')}" if mid else f"pi:{session}:{i}"
        if cid in calls:
            st.duplicates += 1
            continue
        proj = cwd or Path(path).parent.name
        p_hash = short_hash(proj)
        if names is not None:
            names.setdefault(p_hash, Path(proj).name or proj)
        calls[cid] = Call(
            call_id=cid, agent="pi", model_raw=str(model), model=slug, provider=provider,
            created_at=_iso(o.get("timestamp") or msg.get("timestamp")),
            cache_observed=usage.get("cacheRead") is not None,
            tokens_prompt=prompt, tokens_cached=cache_read, tokens_cache_write=cache_write,
            tokens_out=out, tokens_reasoning=reasoning,
            project_hash=p_hash, session_hash=short_hash(session), file_key=file_key,
        )
    st.calls = len(calls)
    return list(calls.values()), st


def better_copy(a: Call, b: Call) -> Call:
    """Which of two logged copies of one call to keep: the finished one, then the earlier one.

    A fork can copy a reply that was still being written, and can restamp copied calls with a later time.
    """
    if a.tokens_out != b.tokens_out:
        return a if a.tokens_out > b.tokens_out else b
    return a if a.created_at and (not b.created_at or a.created_at <= b.created_at) else b


def _opencode_call_from_msg(
    msg_id: str, session_id: str, data: dict, *,
    project: str, subagent: bool, file_key: str, names: dict[str, str] | None,
    st: ParseStats,
) -> Call | None:
    if data.get("role") != "assistant":
        return None
    tokens = data.get("tokens")
    model_raw = data.get("modelID") or data.get("model")
    if not isinstance(tokens, dict) or not model_raw:
        st.skip("assistant message without tokens or model")
        return None
    provider_raw = data.get("providerID") or data.get("provider")
    provider, is_local = _norm_provider(provider_raw)
    if is_local:
        st.skip("local model call")
        return None
    cache = _as_dict(tokens.get("cache"))
    base_in = _int(tokens.get("input"))
    cache_read = _int(cache.get("read"))
    cache_write = _int(cache.get("write"))
    prompt = base_in + cache_read + cache_write
    out_raw = _int(tokens.get("output"))
    reasoning = _int(tokens.get("reasoning"))
    total_logged = _int(tokens.get("total"))
    # OpenCode tracks total = input + output + reasoning + cache.read + cache.write.
    # Avoid double-counting if a build already folded reasoning into output.
    if total_logged > 0 and reasoning > 0 and total_logged == prompt + out_raw:
        out = out_raw
    else:
        out = out_raw + reasoning
    reasoning = min(reasoning, out)
    if prompt == 0 and out == 0:
        st.skip("zero-token message")
        return None
    maker = _infer_maker(str(model_raw), provider_raw)
    slug = model_slug(str(model_raw), maker) if maker else str(model_raw).strip().lower()
    time_obj = _as_dict(data.get("time"))
    t_created = time_obj.get("created") or data.get("time_created") or data.get("createdAt")
    t_completed = time_obj.get("completed") or data.get("time_completed")
    cost_raw = data.get("cost")
    cost_usd = float(cost_raw) if isinstance(cost_raw, (int, float)) and not isinstance(cost_raw, bool) and cost_raw > 0 else None
    p_hash = short_hash(project or session_id)
    if names is not None and project:
        names.setdefault(p_hash, Path(project).name or project)
    # A fork copies every message under new ids but keeps its times and tokens, so name the call by those.
    copy = short_hash(json.dumps([t_created, t_completed, str(model_raw), prompt, cache_read, cache_write, out]), 24)
    return Call(
        call_id=f"opencode:{copy if t_created and t_completed else f'{session_id}:{msg_id}'}",
        agent="opencode",
        model_raw=str(model_raw),
        model=slug,
        provider=provider,
        created_at=_iso(t_created),
        tokens_prompt=prompt,
        cache_observed=cache.get("read") is not None,
        tokens_cached=min(cache_read, prompt),
        tokens_cache_write=min(cache_write, max(0, prompt - cache_read)),
        tokens_out=out,
        tokens_reasoning=reasoning,
        generation_time_ms=_timed_ms(_secs(t_created), _secs(t_completed)),
        project_hash=p_hash,
        session_hash=short_hash(session_id),
        subagent=subagent,
        logged_cost_usd=cost_usd,
        file_key=file_key,
    )


def parse_opencode(path: Path, *, file_key: str = "",
                   names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """One Call per assistant response from OpenCode's SQLite database (opencode.db) or JSON exports."""
    st = ParseStats()
    p = Path(path)
    calls: dict[str, Call] = {}

    if p.suffix.lower() == ".db":
        uri = p.resolve().as_uri()
        conn = None
        for suffix in ("?mode=ro", "?mode=ro&immutable=1"):
            try:
                conn = sqlite3.connect(uri + suffix, uri=True)
                conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
                break
            except sqlite3.Error:
                if conn is not None:
                    conn.close()
                    conn = None
        if conn is None:
            st.skip("unreadable sqlite database")
            return [], st
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            sessions: dict[str, tuple[str, bool]] = {}
            for stab in ("session", "session_v2"):
                if stab not in tables:
                    continue
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({stab})")}
                if "id" not in cols:
                    continue
                dir_col = "directory" if "directory" in cols else ("project_id" if "project_id" in cols else "NULL")
                par_col = "parent_id" if "parent_id" in cols else "NULL"
                for sid, proj, parent in conn.execute(f"SELECT id, {dir_col}, {par_col} FROM {stab}"):
                    if sid:
                        sessions[str(sid)] = (str(proj or ""), bool(parent))
            for mtab in ("message", "session_message"):
                if mtab not in tables:
                    continue
                cols = {r[1] for r in conn.execute(f"PRAGMA table_info({mtab})")}
                if not {"id", "session_id", "data"}.issubset(cols):
                    continue
                tc_col = "time_created" if "time_created" in cols else "NULL"
                for mid, sid, raw_data, tc_val in conn.execute(
                    f"SELECT id, session_id, data, {tc_col} FROM {mtab}"
                ):
                    st.lines += 1
                    try:
                        data = json.loads(raw_data) if isinstance(raw_data, str) else {}
                    except ValueError:
                        st.skip("bad JSON")
                        continue
                    if not isinstance(data, dict):
                        continue
                    if tc_val is not None and "time" not in data:
                        data = {**data, "time_created": tc_val}
                    proj, subagent = sessions.get(str(sid or ""), ("", False))
                    if not proj:
                        path_obj = _as_dict(data.get("path"))
                        proj = str(path_obj.get("cwd") or path_obj.get("root") or "")
                    call = _opencode_call_from_msg(
                        str(mid or st.lines), str(sid or p.name), data,
                        project=proj, subagent=subagent, file_key=file_key, names=names, st=st,
                    )
                    if call is None:
                        continue
                    if call.call_id in calls:
                        st.duplicates += 1
                        continue
                    calls[call.call_id] = call
        finally:
            conn.close()
        st.calls = len(calls)
        return list(calls.values()), st

    # JSON: either a single legacy message file (storage/message/<ses>/<msg>.json) or `opencode session export`.
    try:
        doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        st.skip("bad JSON")
        return [], st
    if not isinstance(doc, dict):
        st.skip("not a JSON object")
        return [], st
    if isinstance(doc.get("messages"), list):
        info = _as_dict(doc.get("info"))
        sid = str(info.get("id") or p.stem)
        proj = str(info.get("directory") or info.get("projectID") or p.parent.name)
        subagent = bool(info.get("parentID"))
        for idx, entry in enumerate(doc["messages"]):
            st.lines += 1
            if not isinstance(entry, dict):
                continue
            info_raw = entry.get("info")
            data = info_raw if isinstance(info_raw, dict) else entry
            mid = str(data.get("id") or idx)
            call = _opencode_call_from_msg(
                mid, sid, data, project=proj, subagent=subagent, file_key=file_key, names=names, st=st,
            )
            if call is None:
                continue
            if call.call_id in calls:
                st.duplicates += 1
                continue
            calls[call.call_id] = call
    else:
        st.lines += 1
        sid = str(doc.get("sessionID") or p.parent.name)
        mid = str(doc.get("id") or p.stem)
        path_obj = _as_dict(doc.get("path"))
        proj = str(path_obj.get("cwd") or path_obj.get("root") or p.parent.name)
        call = _opencode_call_from_msg(
            mid, sid, doc, project=proj, subagent=False, file_key=file_key, names=names, st=st,
        )
        if call is not None:
            calls[call.call_id] = call
    st.calls = len(calls)
    return list(calls.values()), st


def _known_hardware(hw: str | None) -> str | None:
    """A record's accelerator name if the estimator has a profile for it; otherwise leave it to the defaults."""
    if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
        from . import token_carbon as tc
    else:  # run from a checkout
        import token_carbon as tc
    g = (hw or "").lower().strip()
    return g if g in tc.PROVIDER_HARDWARE.get("hardware", {}) else None


def parse_openrouter(path: Path, *, file_key: str = "",
                     names: dict[str, str] | None = None) -> tuple[list[Call], ParseStats]:
    """OpenRouter Activity CSV, or generation records as JSON/JSONL (parsed by advisor.py)."""
    if TYPE_CHECKING or __package__:  # installed as the grams_per_token package
        from . import advisor
    else:  # run from a checkout
        import advisor
    st = ParseStats()
    recs = advisor.load_records(path)
    calls: dict[str, Call] = {}
    for i, rec in enumerate(recs):
        st.lines += 1
        try:
            n = advisor.normalize_record(rec, i)
        except (ValueError, TypeError) as e:
            st.skip(f"unreadable record ({type(e).__name__})")
            continue
        if not n.model:
            st.skip("record without model")
            continue
        gid = rec.get("generation_id") or rec.get("id")
        if not gid:
            gid = short_hash(json.dumps([n.created_at, n.model, n.provider, n.tokens_in, n.tokens_out, i]), 16)
        cid = f"openrouter:{gid}"
        if cid in calls:
            st.duplicates += 1
            continue
        app = str(rec.get("app_name") or rec.get("app") or "OpenRouter")
        p_hash = short_hash(f"openrouter:{app}")
        if names is not None:
            names.setdefault(p_hash, app)
        calls[cid] = Call(
            request_hash=short_hash(str(gid), 24),
            call_id=cid, agent="openrouter", model_raw=n.raw_model, model=n.model, provider=n.provider,
            created_at=n.created_at, tokens_prompt=n.tokens_in, tokens_cached=n.tokens_cached,
            tokens_out=n.tokens_out, tokens_reasoning=n.tokens_reasoning,
            generation_time_ms=n.generation_time_ms, latency_ms=n.latency_ms, streamed=n.streamed,
            # No session ID stays no session ID: grouping by app would invent a session for advice.
            project_hash=p_hash, session_hash=short_hash(f"openrouter:{n.session_id}") if n.session_id else "",
            logged_cost_usd=n.cost_usd, quantization=n.quantization, hardware=_known_hardware(n.hardware),
            file_key=file_key, cache_observed=n.cache_observed, endpoint_tag=n.endpoint_tag,
            data_region=n.data_region, endpoint_region=n.endpoint_region, workload=n.workload,
        )
    st.calls = len(calls)
    return list(calls.values()), st


# --- cache -----------------------------------------------------------------------
def default_cache_path() -> Path:
    base = Path(os.environ.get("GRAMS_PER_TOKEN_CACHE", _home() / ".cache" / "grams-per-token"))
    return base / "usage_report.sqlite"


def stored_call_id(call_id: str) -> str:
    """The call identity the cache keeps: the agent prefix and a hash of the raw key.

    Raw keys hold session, conversation or response ids, and sometimes a log file's path, so they are
    hashed before they reach SQLite. The hash is deterministic, so the same call read from two files still
    matches, and a key that is already hashed is left as it is.
    """
    agent, sep, rest = call_id.partition(":")
    if sep and len(rest) == 24 and all(ch in "0123456789abcdef" for ch in rest):
        return call_id
    return f"{agent}:{short_hash(call_id, 24)}" if sep else short_hash(call_id, 24)


def file_key(agent: str, path: Path) -> str:
    """Stable id for a log file that does not store its path (paths carry project names)."""
    return f"{agent}:{short_hash(str(Path(path).resolve()), 20)}"


_CALL_COLS = [f.name for f in fields(Call)]


class UsageStore:
    """SQLite cache of normalised calls and estimates; only new or changed files are re-read."""

    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._make_private(self.path)
        self.db = sqlite3.connect(str(self.path) if self.path else ":memory:")
        self.db.execute("PRAGMA journal_mode=WAL") if self.path else None
        self._init()

    @staticmethod
    def _make_private(path: Path) -> None:
        """Only this user may read the cache. SQLite gives its side files the same mode as the database."""
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        for p in (path, *(path.with_name(path.name + s) for s in ("-wal", "-shm"))):
            with contextlib.suppress(OSError):  # not there, or shared by a user who does not own it
                p.chmod(0o600)

    def _init(self) -> None:
        cur = self.db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
        row = cur.execute("SELECT v FROM meta WHERE k='schema'").fetchone()
        if row and int(row[0]) != SCHEMA_VERSION:
            for t in ("files", "calls", "call_files", "estimates"):
                self.db.execute(f"DROP TABLE IF EXISTS {t}")
            self.db.commit()
            # Dropped rows stay in free pages until the file is rewritten; older caches held raw call ids.
            self.db.execute("VACUUM")
            if self.path:
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        cols = ", ".join(f"{c} {'TEXT PRIMARY KEY' if c == 'call_id' else ''}" for c in _CALL_COLS)
        self.db.executescript(f"""
            CREATE TABLE IF NOT EXISTS files (key TEXT PRIMARY KEY, agent TEXT, size INTEGER, mtime_ns INTEGER,
                                              calls INTEGER, duplicates INTEGER, skipped INTEGER, reasons TEXT,
                                              totals_checked INTEGER, totals_off INTEGER, settings TEXT);
            CREATE TABLE IF NOT EXISTS calls ({cols});
            CREATE TABLE IF NOT EXISTS call_files (call_id TEXT, file_key TEXT, PRIMARY KEY (call_id, file_key));
            CREATE INDEX IF NOT EXISTS call_files_file ON call_files(file_key);
            CREATE TABLE IF NOT EXISTS estimates (call_id TEXT, method TEXT, variant TEXT, call_hash TEXT,
                                                  payload TEXT, PRIMARY KEY (call_id, method, variant));
        """)
        existing = {col[1] for col in self.db.execute("PRAGMA table_info(calls)")}
        for column in ("request_hash", "endpoint_region", "workload"):
            if column not in existing:
                self.db.execute(f"ALTER TABLE calls ADD COLUMN {column} TEXT")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('schema', ?)", (str(SCHEMA_VERSION),))
        self.db.commit()

    def get_meta(self, k: str) -> str | None:
        row = self.db.execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set_meta(self, k: str, v: str) -> None:
        self.db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, v))
        self.db.commit()

    def unchanged(self, key: str, path: Path, settings: str = "") -> ParseStats | None:
        """The file's stored stats if it is unchanged on disk and was parsed with the same settings."""
        row = self.db.execute("SELECT size, mtime_ns, calls, duplicates, skipped, reasons, totals_checked, totals_off, "
                              "settings FROM files WHERE key=?",
                              (key,)).fetchone()
        try:
            s = Path(path).stat()
        except OSError:
            return None
        if row and row[0] == s.st_size and row[1] == s.st_mtime_ns and (row[8] or "") == settings:
            return ParseStats(calls=row[2], duplicates=row[3], skipped=row[4],
                              skipped_reasons=json.loads(row[5] or "{}"), totals_checked=row[6] or 0,
                              totals_off=row[7] or 0)
        return None

    def replace_file(self, key: str, agent: str, path: Path, calls: list[Call], st: ParseStats,
                     settings: str = "") -> int:
        """Store a file's calls; returns how many were already stored from another file (cross-file duplicates).

        A call seen in several files is stored once and linked to each of them, so selecting any one of those
        files returns it, and dropping or re-reading one file never takes it from the others. Between files,
        better_copy chooses which fields to store.
        """
        s = Path(path).stat()
        calls = [replace(c, call_id=stored_call_id(c.call_id)) for c in calls]
        for n, c in enumerate(calls):
            row = self.db.execute(f"SELECT {', '.join(_CALL_COLS)} FROM calls WHERE call_id=? AND EXISTS (SELECT 1 FROM "
                                  "call_files WHERE call_files.call_id=calls.call_id AND file_key<>?)", (c.call_id, key)).fetchone()
            if row:
                calls[n] = better_copy(Call(**dict(zip(_CALL_COLS, row))), c)
        old = [r[0] for r in self.db.execute("SELECT call_id FROM call_files WHERE file_key=?", (key,))]
        self.db.execute("DELETE FROM call_files WHERE file_key=?", (key,))
        ids = list(dict.fromkeys(c.call_id for c in calls))
        elsewhere = 0
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            elsewhere += self.db.execute(
                f"SELECT COUNT(DISTINCT call_id) FROM call_files WHERE call_id IN ({', '.join('?' * len(chunk))})",
                chunk).fetchone()[0]
        q = f"INSERT OR REPLACE INTO calls ({', '.join(_CALL_COLS)}) VALUES ({', '.join('?' * len(_CALL_COLS))})"
        self.db.executemany(q, [tuple(getattr(c, k) for k in _CALL_COLS) for c in calls])
        self.db.executemany("INSERT OR IGNORE INTO call_files VALUES (?, ?)", [(i, key) for i in ids])
        gone = sorted(set(old) - set(ids))
        for i in range(0, len(gone), 500):
            chunk = gone[i:i + 500]
            marks = ', '.join('?' * len(chunk))
            self.db.execute(f"DELETE FROM calls WHERE call_id IN ({marks}) "
                            f"AND call_id NOT IN (SELECT call_id FROM call_files WHERE call_id IN ({marks}))",
                            chunk + chunk)
        self.db.execute("INSERT OR REPLACE INTO files VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (key, agent, s.st_size, s.st_mtime_ns, st.calls, st.duplicates, st.skipped,
                         json.dumps(st.skipped_reasons), st.totals_checked, st.totals_off, settings))
        self.db.commit()
        return elsewhere

    def calls_for(self, keys: Iterable[str]) -> list[Call]:
        keys = list(keys)
        out: list[Call] = []
        seen: set[str] = set()
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = (f"SELECT {', '.join(_CALL_COLS)} FROM calls WHERE call_id IN "
                 f"(SELECT call_id FROM call_files WHERE file_key IN ({', '.join('?' * len(chunk))}))")
            for row in self.db.execute(q, chunk):
                c = Call(**dict(zip(_CALL_COLS, row)))
                if c.call_id in seen:
                    continue
                seen.add(c.call_id)
                c.streamed, c.subagent, c.cache_observed = bool(c.streamed), bool(c.subagent), bool(c.cache_observed)
                out.append(c)
        return out

    def get_estimates(self, method: str, variant: str, hashes: dict[str, str]) -> dict[str, dict]:
        """Cached estimates for call_id -> call_hash; an estimate made from different call fields is a miss."""
        out: dict[str, dict] = {}
        ids = list(hashes)
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            q = (f"SELECT call_id, call_hash, payload FROM estimates WHERE method=? AND variant=? "
                 f"AND call_id IN ({', '.join('?' * len(chunk))})")
            for cid, h, payload in self.db.execute(q, [method, variant, *chunk]):
                if h == hashes[cid]:
                    out[cid] = json.loads(payload)
        return out

    def put_estimates(self, method: str, variant: str, rows: dict[str, tuple[str, dict]]) -> None:
        """Store estimates as call_id -> (call_hash, payload)."""
        self.db.executemany("INSERT OR REPLACE INTO estimates VALUES (?, ?, ?, ?, ?)",
                            [(cid, method, variant, h, json.dumps(p)) for cid, (h, p) in rows.items()])
        self.db.commit()

    def close(self) -> None:
        self.db.close()


PARSERS: dict[str, Callable[..., tuple[list[Call], ParseStats]]] = {
    "claude-code": parse_claude_code, "codex": parse_codex, "pi": parse_pi,
    "opencode": parse_opencode, "gemini-cli": parse_gemini_cli,
    "antigravity": parse_antigravity, "openrouter": parse_openrouter,
}


@dataclass
class ImportResult:
    calls: list[Call]
    stats: dict[str, ParseStats]
    files_read: int
    files_cached: int
    cross_file_duplicates: int
    project_names: dict[str, str]


def import_files(store: UsageStore, files: dict[str, list[Path]], *, claude_provider: str = "Anthropic",
                 force: bool = False, want_names: bool = False, progress=None) -> ImportResult:
    """Read new or changed files into the store and return every call from the given files."""
    stats = {a: ParseStats() for a in files}
    names: dict[str, str] = {}
    keys: list[str] = []
    read = cached = xdup = 0
    for agent, paths in files.items():
        for path in paths:
            key = file_key(agent, path)
            keys.append(key)
            settings = parse_settings(agent, claude_provider)
            hit = None if (force or want_names) else store.unchanged(key, path, settings)
            if hit is not None:
                stats[agent].merge(hit)
                cached += 1
                continue
            kw = {"file_key": key, "names": names if want_names else None}
            if agent == "claude-code":
                kw["provider"] = claude_provider
            try:
                calls, st = PARSERS[agent](path, **kw)
            except (OSError, ValueError, UnicodeDecodeError) as e:
                stats[agent].skip(f"unreadable file ({type(e).__name__})")
                continue
            xdup += store.replace_file(key, agent, path, calls, st, settings)
            stats[agent].merge(st)
            read += 1
            if progress:
                progress(read)
    calls = store.calls_for(keys)
    return ImportResult(calls, stats, read, cached, xdup, names)


def call_hash(c: Call) -> str:
    """Hash of every field an estimate can depend on (all but the file it was read from)."""
    d = asdict(c)
    d.pop("file_key", None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:24]


def parse_settings(agent: str, claude_provider: str) -> str:
    """The parser settings a file's cached calls depend on; a change forces a re-read."""
    d: dict = {"parser": agent, "schema": SCHEMA_VERSION, "cache_presence": 1}
    if agent == "openrouter":
        d["usage_revision"] = 2
    if agent in ("codex", "gemini-cli", "pi", "opencode", "antigravity"):
        d["usage_revision"] = 3
    if agent == "claude-code":
        d["provider"] = claude_provider
        d["usage_revision"] = 2
    return json.dumps(d, sort_keys=True)


def as_dict(c: Call) -> dict:
    return asdict(c)


def now_iso() -> str:
    return datetime.fromtimestamp(time.time(), tz=timezone.utc).isoformat()
