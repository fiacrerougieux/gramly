#!/usr/bin/env python3
"""Monthly disclosure watch for the provider scorecard (no model, no API key).

Checks three things and writes a Markdown report:
  1. Evidence pages: every URL cited in data/disclosure.json, plus each provider's `watch` pages.
     Only sentences that mention energy, emissions, location or efficiency terms are compared,
     so layout, cookie-banner and navigation changes do not raise an alert. State keeps hashes
     of those sentences, never page text.
  2. OpenRouter's public provider list: registry changes, mapping gaps and declared data centres.
  3. Review gaps: grades older than --max-age-days or awaiting a failed recheck.

It never changes a grade. With --update it rewrites data/disclosure_watch.json so the next run
compares against today; the GitHub Action saves that file to a branch and opens an issue with this report.

Usage:
    python3 scripts/watch_disclosure.py                          # report to stdout, no state change
    python3 scripts/watch_disclosure.py --update --report out.md # refresh state, write report
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import html.parser
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DISCLOSURE = ROOT / "data" / "disclosure.json"
STATE = ROOT / "data" / "disclosure_watch.json"
OPENROUTER_PROVIDERS = "https://openrouter.ai/api/v1/providers"
UA = "grams-per-token-disclosure-watch/1.0"
MAX_BYTES = 64_000_000  # some cited sustainability reports pass 12 MB
WORKERS = 8

TERMS = re.compile(
    r"\b(energy|electricity|kwh|mwh|wh|watt|joule|emission|emissions|carbon|co2|co₂|ghg|scope [123]|"
    r"pue|power usage effectiveness|renewable|carbon[- ]free|cfe|water|wue|data ?cent(?:er|re)s?|"
    r"per (?:prompt|query|request|token|response)|footprint|sustainab\w*|gpu|tpu|accelerator|"
    r"region|located|hosted|processed in|gpu[- ]hours|training (?:run|compute|emissions))\b", re.I)
SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "svg", "form", "button"}


class _Text(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag in {"p", "li", "td", "th", "h1", "h2", "h3", "h4", "br", "div", "tr"}:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def page_text(raw: bytes, content_type: str) -> str:
    if "pdf" in content_type or raw[:5] == b"%PDF-":
        return ""  # PDFs are compared by whole-file hash only
    p = _Text()
    p.feed(raw.decode("utf-8", "replace"))
    return "".join(p.out)


def key_sentences(text: str) -> list[str]:
    """Sentences mentioning watched terms, whitespace-normalised, without volatile clock times."""
    out = []
    for chunk in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = re.sub(r"\s+", " ", chunk).strip()
        s = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", "", s)
        if 20 <= len(s) <= 600 and TERMS.search(s):
            out.append(s)
    return sorted(set(out))


def _h(s: str | bytes) -> str:
    return hashlib.sha256(s if isinstance(s, bytes) else s.encode()).hexdigest()[:16]


def fetch(url: str, timeout: int = 30) -> tuple[int, str, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/pdf,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(MAX_BYTES + 1)
            if len(raw) > MAX_BYTES:  # a hash of part of a file would hide later changes
                return 413, "", b""
            return r.status, r.headers.get("Content-Type", ""), raw
    except urllib.error.HTTPError as e:
        return e.code, "", b""
    except (urllib.error.URLError, TimeoutError, OSError):
        return 0, "", b""


def all_grades(e: dict) -> list[tuple[str, dict]]:
    """Company grades (the main model's included), then those of the maker's other models."""
    out = list(e.get("grades", {}).items())
    for m in e.get("other_models", []):
        out += [(f"{m['name']}: {crit}", g) for crit, g in m["grades"].items()]
    return out


def watched_urls(disc: dict) -> dict[str, list[str]]:
    """url -> providers citing it."""
    urls: dict[str, list[str]] = {}
    for name, e in disc.get("providers", {}).items():
        found = list(e.get("watch", []))
        for review in e.get("reviews", []):
            found.extend(review["sources"].values())
            if review.get("unreadable"):
                found.append(review["unreadable"])
        for _, g in all_grades(e):
            if g.get("src"):
                found.append(g["src"])
        for f in e.get("published_figures", []):
            if f.get("src"):
                found.append(f["src"])
        for u in found:
            urls.setdefault(u, [])
            if name not in urls[u]:
                urls[u].append(name)
    return urls


def read_page(url: str, fetcher=fetch) -> tuple[int, list[str] | None, str]:
    """Status, watched sentences (None for a PDF or textless page) and whole-file hash; drops the page itself."""
    status, ctype, raw = fetcher(url)
    if status != 200 or not raw:
        return status, None, ""
    text = page_text(raw, ctype)
    return status, key_sentences(text) if text else None, _h(raw)


def check_pages(disc: dict, state: dict, fetcher=fetch) -> tuple[dict, list[dict]]:
    pages = state.get("pages", {})
    new_pages, events = {}, []
    watched = sorted(watched_urls(disc).items())
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        read = list(pool.map(lambda item: read_page(item[0], fetcher), watched))
    for (url, who), (status, sents, digest) in zip(watched, read):
        prev = pages.get(url)
        if not digest:
            events.append({"kind": "unreachable", "url": url, "providers": who, "status": status})
            if prev:
                new_pages[url] = prev  # keep the last good state
            continue
        if sents is not None:
            cur = {"mode": "sentences", "hashes": sorted({_h(s) for s in sents})}
            if prev and prev.get("mode") == "sentences":
                old = set(prev.get("hashes", []))
                added = [s for s in sents if _h(s) not in old]
                removed = len(old - set(cur["hashes"]))
                if added or removed:
                    events.append({"kind": "changed", "url": url, "providers": who,
                                   "added": added[:12], "n_added": len(added), "n_removed": removed})
        else:
            cur = {"mode": "file", "hash": digest}
            if prev and prev.get("hash") != cur["hash"]:
                events.append({"kind": "changed", "url": url, "providers": who,
                               "added": [], "n_added": 0, "n_removed": 0, "file": True})
        if not prev:
            events.append({"kind": "new", "url": url, "providers": who})
        new_pages[url] = cur
    return new_pages, events


def registry_changes(rows: list[dict], previous: dict, services: dict, mapped: set[str]) -> tuple[dict, list[dict]]:
    """Compare stable registry slugs. Retain absent keys even on a truncated fetch."""
    known = {s["slug"]: name for name, s in services.items() if s.get("slug")}
    prior = previous.get("names", known)
    current = {}
    for row in rows:
        slug, name = row.get("slug"), row.get("name")
        if (not isinstance(slug, str) or not slug.strip() or slug in current
                or not isinstance(name, str) or not name.strip()):
            return previous, [{"kind": "unreachable", "url": OPENROUTER_PROVIDERS,
                               "status": "invalid registry identity", "providers": []}]
        current[slug] = name
    if not current:
        return previous, []
    changes = []
    aliases = {s["label"].casefold(): k for k, s in services.items()}
    for slug, name in sorted(current.items()):
        if slug not in prior:
            alias = aliases.get(name.casefold())
            changes.append(f"New slug {slug} for {name}" + (f", possible alias of {alias}" if alias else ""))
        elif name != prior[slug]:
            changes.append(f"Name changed for {slug} from {prior[slug]} to {name}")
    missing = sorted(prior.keys() - current.keys())
    if missing and missing != previous.get("missing"):
        changes.append("Absent from response, check for truncation or inactivity: " + ", ".join(missing))
    gaps = sorted(name for name in current.values() if name not in mapped and
                  services.get(name, {}).get("status") != "registry only")
    if gaps != previous.get("unmapped", []) and gaps:
        changes.append("Without location mappings, including specialist services: " + ", ".join(gaps))
    events = [{"kind": "catalogue", "providers": [], "detail": change} for change in changes]
    return {"names": {**prior, **current}, "missing": missing, "unmapped": gaps}, events


def check_openrouter(disc: dict, state: dict, fetcher=fetch, *, registry: dict | None = None) -> tuple[dict, list[dict]]:
    status, _, raw = fetcher(OPENROUTER_PROVIDERS)
    prev = state.get("openrouter", {})
    def unavailable(reason: str | int) -> tuple[dict, list[dict]]:
        return prev, [{"kind": "unreachable", "url": OPENROUTER_PROVIDERS, "providers": [], "status": reason}]

    if status != 200:
        return unavailable(status)
    try:
        payload = json.loads(raw)
    except ValueError:
        return unavailable("bad json")
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        return unavailable("missing provider list")
    names = {alias.casefold(): name for name, entry in disc.get("providers", {}).items()
             for alias in (name, entry.get("zones_key", name))}
    # Keep the last usable baseline for providers omitted from a partial response.
    current = {}
    for row in payload["data"]:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            return unavailable("invalid provider")
        name = names.get(row["name"].casefold())
        if registry is not None and not name:
            name = row["name"]
        if not name or "datacenters" not in row:
            continue
        sites = row["datacenters"]
        if sites is None:
            continue
        if not isinstance(sites, list) or not all(isinstance(site, str) for site in sites):
            return unavailable("invalid data centre list")
        current[name] = sorted(sites)
    if not current and (registry is None or not payload["data"]):
        return unavailable("no matching data centre lists")
    events = []
    for n, dcs in sorted(current.items()):
        if n in prev and prev[n] != dcs:
            events.append({"kind": "openrouter", "providers": [n], "before": prev[n], "after": dcs})
    if registry is not None:
        services = json.loads((ROOT / "data/provider_catalogue.json").read_text(encoding="utf-8"))["services"]
        mapped = json.loads((ROOT / "data/provider_zones.json").read_text())["providers"]
        snapshot, changes = registry_changes(payload["data"], registry, services, set(mapped))
        if any(change["kind"] == "unreachable" for change in changes):
            return prev, changes
        registry.update(snapshot)
        events.extend(changes)
    return {**prev, **current}, events


def check_stale(disc: dict, today: dt.date, max_age: int) -> list[dict]:
    out = []
    for name, e in disc.get("providers", {}).items():
        for crit, g in all_grades(e):
            c = g.get("checked")
            if g.get("recheck_failed"):
                out.append({"kind": "incomplete", "providers": [name], "criterion": crit,
                            "checked": c, "recheck_failed": g["recheck_failed"]})
            elif not c or (today - dt.date.fromisoformat(c)).days > max_age:
                out.append({"kind": "stale", "providers": [name], "criterion": crit, "checked": c})
    return out


def render(events: list[dict], today: dt.date) -> str:
    by = {k: [e for e in events if e["kind"] == k]
          for k in ("changed", "openrouter", "incomplete", "stale", "unreachable", "new")}
    lines = [f"# Disclosure watch, {today.isoformat()}", ""]
    if not events:
        lines.append("No disclosure-relevant changes.")
    catalogue = [e for e in events if e["kind"] == "catalogue"]
    if catalogue:
        lines += ["## Service catalogue review", ""]
        for event in catalogue:
            lines.append("    " + " ".join(event["detail"].split()))
        lines.append("")
    if by["incomplete"]:
        lines += ["## Recheck incomplete", "", "Open the source again before updating the last successful check.", ""]
        for e in by["incomplete"]:
            lines.append(f"- **{e['providers'][0]}** `{e['criterion']}` last checked {e['checked']}, "
                         f"unreadable on {e['recheck_failed']}")
        lines.append("")
    if by["changed"]:
        lines += ["## Pages whose energy or emissions wording changed", "",
                  "Re-read these and re-grade if needed. Nothing has been re-graded automatically.", ""]
        for e in by["changed"]:
            lines.append(f"- **{', '.join(e['providers'])}**: {e['url']}"
                         + (" (file changed)" if e.get("file") else f" (+{e['n_added']} / -{e['n_removed']} sentences)"))
            for s in e["added"]:
                lines.append(f"  - new: \"{s[:280]}\"")
        lines.append("")
    if by["openrouter"]:
        lines += ["## OpenRouter declared data centres changed", ""]
        for e in by["openrouter"]:
            lines.append(f"- **{e['providers'][0]}**: {e['before'] or 'none'} → {e['after'] or 'none'}")
        lines.append("")
    if by["stale"]:
        lines += ["## Grades older than the staleness limit", ""]
        for e in by["stale"]:
            lines.append(f"- **{e['providers'][0]}** `{e['criterion']}`: checked {e['checked'] or 'never'}")
        lines.append("")
    if by["unreachable"]:
        lines += ["## Unreachable (not treated as a change)", ""]
        for e in by["unreachable"]:
            lines.append(f"- {e['url']} (status {e['status']})")
        lines.append("")
    if by["new"]:
        lines += [f"{len(by['new'])} page(s) watched for the first time; baseline recorded.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--update", action="store_true", help="Rewrite data/disclosure_watch.json.")
    ap.add_argument("--report", help="Write the Markdown report here (default: stdout).")
    ap.add_argument("--max-age-days", type=int, default=180)
    a = ap.parse_args(argv)
    today = dt.date.today()
    disc = json.loads(DISCLOSURE.read_text())
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    pages, ev_p = check_pages(disc, state)
    registry = dict(state.get("registry", {}))
    orr, ev_o = check_openrouter(disc, state, registry=registry)
    events = ev_p + ev_o + check_stale(disc, today, a.max_age_days)
    report = render(events, today)
    if a.report:
        Path(a.report).write_text(report + "\n")
    else:
        print(report)
    if a.update:
        STATE.write_text(json.dumps({"checked": today.isoformat(), "pages": pages, "openrouter": orr, "registry": registry},
                                    indent=1, sort_keys=True) + "\n")
    # New baselines count too, so the first run (and any newly cited page) gets committed.
    actionable = any(e["kind"] in ("catalogue", "changed", "openrouter", "incomplete", "stale", "new") for e in events)
    flag = f"actionable={'true' if actionable else 'false'}"
    print(flag, file=sys.stderr)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as fh:
            fh.write(flag + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
