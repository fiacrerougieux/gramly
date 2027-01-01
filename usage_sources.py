"""Metadata-only offline adapters. All paths and counter conventions are shared with Bun."""

from __future__ import annotations

import csv
import json
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING or __package__:
    from . import usage_import as ui
else:
    import usage_import as ui

__all__ = ["arguments", "discover", "read", "SOURCES"]

SPEC = ui.USAGE_SPEC
SOURCES = SPEC["sources"]


def arguments(parser):
    parser.add_argument(
        "--no-discovery",
        action="store_true",
        help="Only read explicitly selected files and directories",
    )
    for agent, cfg in SOURCES.items():
        if "flag" not in cfg:
            parser.add_argument(
                "--no-" + agent, action="store_true", help="Skip " + cfg["label"]
            )
        parser.add_argument(
            "--" + cfg.get("flag", agent + "-dir"),
            action="append",
            default=[],
            metavar="FILE" if "flag" in cfg else "DIR",
            help=cfg["label"] + " (repeatable)",
        )


def roots(cfg):
    override = os.environ.get(cfg["env"])
    if override:
        return [Path(d.strip()).expanduser() for d in override.split(",") if d.strip()]
    home = ui._home()
    data = os.getenv("XDG_DATA_HOME") or str(home / ".local/share")
    app = os.getenv("APPDATA") or str(home / "AppData/Roaming")
    config = os.getenv("XDG_CONFIG_HOME") or str(home / ".config")
    editors = [
        str(Path(d) / "Code/User/globalStorage")
        for d in (config, app, home / "Library/Application Support")
    ]
    editors.append(str(home / ".vscode-server/data/User/globalStorage"))
    return [
        Path(
            root.replace("$editor", editor)
            .replace("$appdata", app)
            .replace("$data", data)
            .replace("~", str(home), 1)
        )
        for root in cfg["roots"]
        for editor in (editors if "$editor" in root else [""])
    ]


def discover(args):
    explicit = any(
        v
        for k, v in vars(args).items()
        if k.endswith("_dir") or k in ("openrouter_csv", "cursor_csv", "otel_file")
    )
    for agent, cfg in SOURCES.items():
        if getattr(args, "no_" + agent, False):
            continue
        given = getattr(args, cfg.get("flag", agent + "-dir").replace("-", "_"))
        paths = [Path(d).expanduser() for d in given]
        if "flag" in cfg:
            files = sorted(set(paths))
            paths = [p.parent for p in files]
        else:
            if not paths and not args.no_discovery and not explicit:
                paths = roots(cfg)
            files = sorted(
                {
                    p
                    for d in paths
                    if d.is_dir()
                    for pattern in cfg["patterns"]
                    for p in d.glob(pattern)
                    if p.is_file()
                    and not p.is_symlink()
                    and p.resolve().is_relative_to(d.resolve())
                }
            )
        if files or given:
            yield ui.summarise(agent, paths, files)


def number(value):
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or not 0 <= value <= 2**53 - 1:
        raise ValueError("Invalid counter")
    return value


def counters(fmt, u):
    keys = SPEC["counters"][fmt]
    values = [u.get(k) if k else None for k in keys] + [None] * 3
    i, o, r, w, h, t = values[:6]
    read, write, thinking, total = [
        number(v) if v is not None else 0 for v in (r, w, h, t)
    ]
    prompt = number(i)
    if fmt in SPEC["exclusive_input"]:
        prompt += read + write
    if fmt == "otel" and read + write > prompt:
        prompt += read + write      # this exporter left cached tokens out of the input, as in otel.py
    if read + write > prompt:
        raise ValueError("Invalid cache")
    output = (
        total - prompt if fmt == "qwen" and o is None and total >= prompt else number(o)
    )
    if fmt in ("qwen", "kilo", "droid"):
        output += min(thinking, max(0, total - prompt - output)) if total else thinking
    if not 0 < prompt + output <= 2**53 - 1:
        raise ValueError("Empty usage")
    return prompt, output, read, write, min(output, thinking), r is not None


def database(path, agent):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        if agent == "kilo":
            for row in conn.execute("SELECT id, session_id, data FROM message"):
                yield dict(id=row["id"], sessionId=row["session_id"], data=row["data"])
        else:
            allowed = (
                "id",
                "model",
                "started_at",
                "created_at",
                "input_tokens",
                "output_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "reasoning_tokens",
                "total_tokens",
                "accumulated_input_tokens",
                "accumulated_output_tokens",
                "accumulated_total_tokens",
            )
            cols = {row[1] for row in conn.execute("PRAGMA table_info(sessions)")}
            query = (
                "SELECT " + ",".join(k for k in allowed if k in cols) + " FROM sessions"
            )
            for row in conn.execute(query):
                yield dict(row)


def objects(agent, path, stats):
    if path.suffix == ".db" and agent in ("kilo", "hermes", "goose"):
        yield from database(path, agent)
        return
    with path.open(encoding="utf-8-sig", newline="") as f:
        if agent == "cursor":
            yield from csv.DictReader(f)
        elif agent in ("cline", "roo", "kilo", "droid"):
            doc = json.load(f)
            yield from doc if isinstance(doc, list) else doc.get("messages", [doc])
        elif agent == "otel":
            try:
                doc = json.load(f)
            except ValueError:
                f.seek(0)
            else:
                yield from doc if isinstance(doc, list) else [doc]
                return
            yield from lines(f, stats)
        else:
            yield from lines(f, stats)


def lines(f, stats):
    for line in f:
        if line.strip():
            try:
                yield json.loads(line)
            except ValueError:
                stats.skip("bad JSON")


def spans(doc):
    if "resourceSpans" not in doc:
        yield from doc.get("spans", [doc])
        return
    for resource in doc["resourceSpans"]:
        for scope in resource.get("scopeSpans", []):
            yield from scope.get("spans", [])


def telemetry(span):
    attrs = span.get("attributes", {})
    if isinstance(attrs, list):
        attrs = {
            item["key"]: next(iter(item["value"].values()), None) for item in attrs
        }
    kind = str(
        attrs.get("openinference.span.kind") or span.get("span_kind") or ""
    ).lower()
    if (
        kind
        and kind != "llm"
        or attrs.get("gen_ai.operation.name")
        in ("invoke_agent", "execute_tool", "create_agent")
    ):
        return None
    u = {
        k: next((attrs[n] for n in names if n in attrs), None)
        for k, names in SPEC["otel"].items()
    }
    if u["input"] is None and u["output"] is None:
        return None
    return u


def parse(agent, path, stats):
    """Yield only usage counters, never message bodies or raw source identifiers."""
    session = (
        path.name.split(".jsonl")[0]
        if agent in ("openclaw", "qwen")
        else path.parent.name
    )
    if agent == "droid":
        session = path.stem
    model = provider = None
    previous = {}
    recorded = set()
    occurrences = Counter()
    docs = objects(agent, path, stats)
    if agent == "otel":
        docs = (span for doc in docs for span in spans(doc))
    for n, row in enumerate(docs):
        stats.lines += 1
        try:
            fmt = agent
            stamp = row.get("timestamp")
            sid = row.get("sessionId") or session
            uid = row.get("id") or n
            raw = row.get("model")
            prov = row.get("provider")
            request = None
            typ = row.get("type")
            if agent == "copilot":
                data = row.get("data", {})
                if typ == "session.start":
                    session = data.get("sessionId") or session
                    continue
                if typ in ("session.shutdown", "session.usage_checkpoint"):
                    if data.get("usageAccountingWatermarks"):
                        continue
                    for name, metrics in data.get("modelMetrics", {}).items():
                        if (sid, name) in recorded or not metrics.get("usage"):
                            continue
                        current = counters(fmt, metrics["usage"])[:2]
                        last = previous.get((sid, name), (0, 0))
                        if any(a < b for a, b in zip(current, last)):
                            stats.skip("counter reset")
                            continue
                        previous[sid, name] = current
                        delta = sum(current) - sum(last)
                        if delta:
                            yield dict(
                                key=ui.short_hash(str((agent, sid, name, current)), 24),
                                at=ui._iso(stamp),
                                excluded=delta,
                                grade="C",
                            )
                    continue
                if typ != "session.usage_record":
                    continue
                u = data["usage"]
                raw = u["model"]
                recorded.add((sid, raw))
                acct = u.get("accounting") or {}
                if acct.get("sourceSessionId") and acct.get("sequence", 0) > 0:
                    sid, uid = acct["sourceSessionId"], acct["sequence"]
                request = u.get("serviceRequestId")
            elif agent == "openclaw":
                if typ == "session":
                    session = row.get("id") or session
                    continue
                if typ == "model_change" or row.get("customType") == "model-snapshot":
                    meta = row.get("data", row)
                    model, provider = meta.get("modelId"), meta.get("provider")
                    continue
                msg = row.get("message", {})
                if msg.get("role") != "assistant" or not msg.get("usage"):
                    continue
                raw = msg.get("model") or msg.get("modelId") or model
                prov = msg.get("provider") or provider
                stamp = stamp or msg.get("timestamp")
                u = msg["usage"]
            elif agent == "qwen":
                if typ != "assistant" or not row.get("usageMetadata"):
                    continue
                u = row["usageMetadata"]
                if row.get("uuid"):     # /branch copies the record and changes only its session
                    sid, uid = "", (row["uuid"], stamp)
            elif agent == "kimi":
                sid = str(path.parent)
                if typ == "usage.record" and row.get("usageScope") == "turn":
                    fmt = "kimi-code"
                    stamp = row.get("time")
                    u = row["usage"]
                elif (row.get("message") or {}).get("type") == "StatusUpdate":
                    payload = row["message"]["payload"]
                    if not payload.get("token_usage"):
                        continue
                    u = payload["token_usage"]
                    uid = payload.get("message_id") or uid
                else:
                    continue
            elif agent == "droid":
                stamp = row.get("providerLockTimestamp")
                u = row["tokenUsage"]
            elif agent in ("hermes", "goose"):
                sid = uid = row["id"]
                stamp = row.get("started_at") or row.get("created_at")
                u = row
                if agent == "goose" and all(
                    row.get("accumulated_" + k) is not None
                    for k in ("input_tokens", "output_tokens")
                ):
                    u = {
                        k: row.get("accumulated_" + k)
                        for k in ("input_tokens", "output_tokens", "total_tokens")
                    }
            elif agent == "kilo" and path.suffix == ".db":
                msg = json.loads(row["data"])
                if msg.get("role") != "assistant" or not msg.get("tokens"):
                    continue
                raw, prov = msg.get("modelID"), msg.get("providerID")
                stamp = msg.get("time", {}).get("created")
                u = {**msg["tokens"], **msg["tokens"].get("cache", {})}
                if msg.get("time", {}).get("completed"):    # a fork copies the reply under a new id
                    sid, uid = "", (stamp, msg["time"]["completed"], raw, json.dumps(msg["tokens"], sort_keys=True))
            elif agent in ("cline", "roo", "kilo"):
                info = row.get("modelInfo") or {}
                stamp = row.get("ts") or stamp
                if row.get("say") == "api_req_started" and not row.get("partial"):
                    fmt = "editor"
                    u = json.loads(row["text"])
                    if agent != "cline":
                        # Roo's tokensIn includes cached tokens. Older logs left them out, which shows when
                        # the cache is larger.
                        cache = number(u.get("cacheReads") or 0) + number(u.get("cacheWrites") or 0)
                        if number(u.get("tokensIn")) >= cache:
                            u["tokensIn"] = number(u["tokensIn"]) - cache
                    raw = info.get("modelId") or u.get("modelId") or raw
                    prov = info.get("providerId")
                elif row.get("role") == "assistant" and row.get("metrics"):
                    fmt = "cline-cli"
                    u = row["metrics"]
                    raw, prov = info.get("id"), info.get("provider")
                else:
                    continue
            elif agent == "cursor":
                raw, stamp = row["Model"], row["Date"]
                u = dict(row)
                base = number(row["Input (w/o Cache Write)"])
                combined = number(row["Input (w/ Cache Write)"])
                # Some CSV versions have separate buckets, others include base in combined.
                total = number(row["Total Tokens"])
                write = (
                    total
                    - base
                    - number(row["Cache Read"])
                    - number(row["Output Tokens"])
                )
                if combined not in (write, base + write):
                    raise ValueError("Inconsistent CSV")
                u.update(input=base, write=write)
                sid = stamp
                fingerprint = (
                    stamp,
                    raw,
                    base,
                    write,
                    row["Cache Read"],
                    row["Output Tokens"],
                    row.get("User"),
                )
                occurrences[fingerprint] += 1
                uid = (fingerprint, occurrences[fingerprint])
            elif agent == "otel":
                u = telemetry(row)
                if not u:
                    continue
                sid = row.get("traceId") or row.get("context", {}).get("trace_id")
                uid = row.get("spanId") or row.get("context", {}).get("span_id")
                if not sid or not uid:
                    raise ValueError("Missing trace identity")
                raw, prov, request = u["model"], u["provider"], u["request"]
                stamp = (
                    int(row["startTimeUnixNano"]) / 1e9
                    if row.get("startTimeUnixNano")
                    else row.get("start_time")
                )
            else:
                raise ValueError("Unknown source")
            p, o, r, w, h, observed = counters(fmt, u)
            key = ui.short_hash(str((agent, sid, uid)), 24)
            at = ui._iso(stamp)
            aggregate = fmt in SPEC["aggregate"]
            if (
                aggregate
                or not isinstance(raw, str)
                or not raw.strip()
                or raw.lower() in ("unknown", "auto")
            ):
                yield dict(
                    key=key, at=at, excluded=p + o, grade="C" if aggregate else "D"
                )
                continue
            if not isinstance(prov, str):
                prov = None
            provider_name, local = ui._norm_provider(prov)
            if local:
                stats.skip("local model call")
                continue
            maker = ui._infer_maker(raw, provider_name)
            slug = ui.model_slug(raw, maker) if maker or "/" in raw else raw
            call = ui.Call(
                agent + ":" + key,
                agent,
                raw,
                slug,
                provider_name,
                at,
                p,
                r,
                w,
                o,
                h,
                session_hash=ui.short_hash(str((agent, sid))),
                cache_observed=observed,
                request_hash=ui.short_hash(str(request), 24) if request else None,
            )
            yield dict(
                key=key,
                at=at,
                call=call,
                request=call.request_hash,
            )
        except (TypeError, KeyError, AttributeError, ValueError, OverflowError):
            stats.skip("invalid usage")


def read(files, stats, existing=()):
    result = []
    seen = set()
    requests = {c.request_hash for c in existing if c.request_hash}
    for agent in sorted(files, key=lambda k: k == "otel"):
        st = stats[agent] = ui.ParseStats()
        for path in files[agent]:
            try:
                for item in parse(agent, path, st):
                    request = item.get("request")
                    if item["key"] in seen or request and request in requests:
                        st.duplicates += 1
                        continue
                    seen.add(item["key"])
                    if request:
                        requests.add(request)
                    item["agent"] = agent
                    result.append(item)
                    st.calls += int("call" in item)
            except (
                OSError,
                sqlite3.Error,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
                csv.Error,
            ):
                st.skip("unreadable file")
    return result
