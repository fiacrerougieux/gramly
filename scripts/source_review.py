#!/usr/bin/env python3
"""Check the sources behind disclosure grades and host labels, one decision at a time.

    python3 scripts/source_review.py list  --base origin/main   # Markdown for the pull request description
    python3 scripts/source_review.py check --base origin/main   # look for each quote on its page (uses the network)
    python3 scripts/source_review.py serve --base origin/main --reviewer NAME   # review page on this computer
    python3 scripts/source_review.py status                     # how many grades and labels a person has checked

--base limits the work to grades and links added or changed since that commit. Leave it out for every grade.

Decisions are saved in data/source_reviews.json with a fingerprint of the grade, quote and link. A later
change to any of those makes the decision out of date. Only the review page can save a decision: AI tools
must not record one, because it says that a person read the source.

PDF quotes need pdftotext (Poppler) or pypdf. Without either, they are reported as not checked.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import hmac
import functools
import html
import io
import json
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import quote as urlquote
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_facts import LABELS  # noqa: E402
from watch_disclosure import UA, page_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GRADES = "data/disclosure.json"
FACTS = "data/host_facts.json"
DECISIONS = ROOT / "data" / "source_reviews.json"
CHECKS = ROOT / "local" / "source_checks.json"   # gitignored: what the quote check last saw
VERDICTS = {"supports": "Supports it", "does_not_support": "Doesn't support it", "unsure": "Can't tell"}
FOUND = {"found": "quote found", "table": "every word is on the page, in another order",
         "partial": "only part of the quote found", "missing": "quote not found",
         "unopened": "page would not open", "unread": "page text could not be read", "unchecked": "not checked yet"}
URL = re.compile(r"https?://[^\s\"'<>)\]\\|`]+")
# Links in these files are generated from the curated ones, invented for tests, or not evidence.
SKIP = re.compile(r"^(?:docs/|tests/|fixtures/|app/|\.github/|CHANGELOG\.md$|scripts/source_review\.py$|"
                  r"data/(?:disclosure|host_facts|scorecard|source_reviews|energy_gallery|calibration_leaderboard))")
OWN = re.compile(r"^https?://(?:localhost|127\.|\[|\$|\{|[^/]*example\.|[^/]*\.test\b|fiacrerougieux\.github\.io|"
                 r"github\.com/fiacrerougieux/)")
MAX_BYTES = 60_000_000
MIN_TEXT = 1000   # a web page with less text than this usually fills itself in with scripts


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def fingerprint(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def grade_items(disc: dict) -> dict[str, dict]:
    """One item per graded criterion, keyed by company, model (if not the main one) and criterion."""
    out = {}
    rubric = disc["_meta"]["rubric"]
    for company, entry in disc["providers"].items():
        pages: dict[str, dict[str, str]] = {}
        for review in entry.get("reviews", []):
            for crit in review["criteria"]:
                pages.setdefault(crit, {}).update(review["sources"])
        models = [(None, entry["grades"])] + [(m["name"], m["grades"]) for m in entry.get("other_models", [])]
        for model, grades in models:
            for crit, g in grades.items():
                if g.get("g") == "na":
                    continue
                key = " | ".join(x for x in (company, model, crit) if x)
                looked = {} if model or g["g"] else pages.get(crit, {})
                proof = [g["src"], g.get("quote", "")] if g.get("src") else [g.get("note", ""), looked]
                if crit == "per_request_energy" and "api_evidence" in g:
                    api = {k: v for k, v in g["api_evidence"].items() if k != "checked"}
                    proof.extend([g.get("evidence_kind"), g.get("note"), api])
                out[key] = {
                    "key": key, "company": company, "model": model, "criterion": crit, "grade": g["g"],
                    "api": g.get("api_evidence"),
                    "meaning": rubric[crit][g["g"]], "url": g.get("src"), "quote": g.get("quote", ""),
                    "note": g.get("note", ""), "pages": looked, "fingerprint": fingerprint(g["g"], *proof),
                }
    return out


def fact_items(doc: dict) -> dict[str, dict]:
    """One item per host label with its own source. Labels that share a grade's source are reviewed there."""
    out = {}
    for company, entry in doc["hosts"].items():
        for name, fact in entry["facts"].items():
            if fact.get("src"):
                key, text = f"{company} | label | {name}", LABELS[name][2][fact["value"]]
                out[key] = {
                    "key": key, "company": company, "model": None, "criterion": f"{name}_label", "grade": text,
                    "meaning": LABELS[name][1], "url": fact["src"], "quote": fact["quote"],
                    "note": fact.get("note", ""), "pages": {},
                    "fingerprint": fingerprint(fact["value"], fact["src"], fact["quote"]),
                }
    return out


def at_commit(ref: str, path: str) -> dict:
    """A JSON file as it was in a commit, or an empty dict if it did not exist yet."""
    shown = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return json.loads(shown.stdout) if shown.returncode == 0 else {}


def linked_urls(ref: str | None) -> dict[str, tuple[str, str]]:
    """url -> (file, line) for links in hand-written files, in a commit or (None) the working tree."""
    cmd = ["git", "grep", "-I", "-z", "-E", "https?://", *([ref] if ref else []), "--"]
    raw = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True).stdout
    out: dict[str, tuple[str, str]] = {}
    for row in raw.split("\n"):
        path, sep, line = row.partition("\0")
        path = path.removeprefix(f"{ref}:") if ref else path
        if not sep or SKIP.match(path):
            continue
        for u in URL.findall(line):
            u = u.rstrip(".,;:*")
            if urlsplit(u).hostname and not OWN.match(u):
                out.setdefault(u, (path, line.strip()[:400]))
    return out


def items_since(base: str | None) -> list[dict]:
    now = (grade_items(json.loads((ROOT / GRADES).read_text(encoding="utf-8")))
           | fact_items(json.loads((ROOT / FACTS).read_text(encoding="utf-8"))))
    if not base:
        return list(now.values())
    base = git("merge-base", base, "HEAD").strip()
    before = grade_items(json.loads(git("show", f"{base}:{GRADES}"))) | fact_items(at_commit(base, FACTS) or {"hosts": {}})
    changed = []
    for key, item in now.items():
        old = before.get(key)
        if not old or old["fingerprint"] != item["fingerprint"]:
            changed.append(item | {"was": old["grade"] if old else None, "new": not old})
    known, graded = linked_urls(base), {i["url"] for i in now.values()}
    for u, (path, line) in sorted(linked_urls(None).items()):
        if u not in known and u not in graded:
            changed.append({"key": f"link | {u}", "company": path, "model": None, "criterion": "link", "grade": None,
                            "meaning": "", "url": u, "quote": "", "note": line, "pages": {},
                            "fingerprint": fingerprint(u, line)})
    return changed


# ---- Does the page contain the quote? ----

@functools.lru_cache(4096)   # many quotes come from the same few long reports
def squash(s: str) -> str:
    """Letters and digits only, so line breaks, dashes and quote marks cannot cause a mismatch."""
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def fragments(quote: str) -> list[str]:
    """A quote can skip words with an ellipsis or join table cells with a bar."""
    return [f.strip() for f in re.split(r"\[?(?:…|\.\.\.)\]?|\s\|\s", quote) if squash(f)]


def pdf_pages(raw: bytes) -> list[str]:
    if shutil.which("pdftotext"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.pdf"
            path.write_bytes(raw)
            run = subprocess.run(["pdftotext", "-q", str(path), "-"], capture_output=True, timeout=120)
            return run.stdout.decode("utf-8", "replace").split("\f")
    try:
        import pypdf
    except ImportError:
        return []
    return [p.extract_text() or "" for p in pypdf.PdfReader(io.BytesIO(raw)).pages]


def look_for(quote: str, pages: list[str]) -> dict:
    """Match against single pages first so a PDF link can open at the right one."""
    want = [squash(f) for f in fragments(quote)]
    have = [squash(p) for p in pages]
    if not any(have):
        return {"result": "unread"}
    if not want:
        return {"result": "unchecked"}
    whole = "".join(have)
    hits = [w for w in want if w in whole]
    if len(hits) < len(want) and len(pages) > 1:  # PDF readers often return a table column by column
        words = {squash(w) for w in quote.split()} - {""}
        for n, text in enumerate(pages, 1):
            if len(words) > 2 and words <= {squash(w) for w in text.split()}:
                return {"result": "table", "page": n}
    if not hits:
        return {"result": "missing"}
    page = next((n for n, text in enumerate(have, 1) if hits[0] in text), None)
    return {"result": "found" if len(hits) == len(want) else "partial"} | ({"page": page} if page else {})


def fetch(url: str) -> tuple[str, bytes]:
    if urlsplit(url).scheme not in ("http", "https"):
        return "", b""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/pdf,*/*"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            raw = r.read(MAX_BYTES + 1)
            return r.headers.get("Content-Type", ""), raw if len(raw) <= MAX_BYTES else b""
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return "", b""


def check_quotes(items: list[dict], fetcher=fetch) -> dict[str, dict]:
    """fingerprint -> result. Each page is fetched once, 16 at a time."""
    todo = [i for i in items if i["url"] and i["quote"]]

    def read(url: str) -> tuple[bool, bool, list[str]]:
        ctype, raw = fetcher(url)
        if not raw:
            return False, False, []
        pdf = "pdf" in ctype or raw[:5] == b"%PDF-"
        try:
            return True, pdf, pdf_pages(raw) if pdf else [page_text(raw, ctype)]
        except Exception:  # a broken PDF should not stop the other checks
            return True, pdf, []

    urls = sorted({i["url"] for i in todo})
    with concurrent.futures.ThreadPoolExecutor(16) as pool:
        pages = dict(zip(urls, pool.map(read, urls)))
    out, today = {}, dt.date.today().isoformat()
    for i in todo:
        opened, pdf, text = pages[i["url"]]
        got = look_for(i["quote"], text) if opened else {"result": "unopened"}
        if got["result"] == "missing" and not pdf and len(" ".join(text[0].split())) < MIN_TEXT:
            got = {"result": "unread"}
        if not pdf:
            got.pop("page", None)
        out[i["fingerprint"]] = got | {"checked": today}
    return out


def open_link(url: str, quote: str = "", page: int | None = None) -> str:
    """A PDF opens at the page. A web page opens at the quote, highlighted, in browsers that support it."""
    if page:
        return f"{url.split('#')[0]}#page={page}"
    parts = fragments(quote)
    if not parts or url.lower().split("?")[0].endswith(".pdf"):
        return url
    words = max(parts, key=len).split()
    enc = lambda ws: urlquote(" ".join(ws), safe="").replace("-", "%2D")  # noqa: E731
    text = enc(words) if len(words) <= 8 else f"{enc(words[:4])},{enc(words[-4:])}"
    return f"{url}{'' if '#' in url else '#'}:~:text={text}"


# ---- Decisions ----

def load(path: Path, empty: dict) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty


def load_decisions(path: Path | None = None) -> dict:
    return load(path or DECISIONS, {"_meta": {}, "decisions": []})


def current(item: dict, decisions: list[dict]) -> list[dict]:
    return [d for d in decisions if d["key"] == item["key"] and d["fingerprint"] == item["fingerprint"]]


def out_of_date(item: dict, decisions: list[dict]) -> bool:
    return not current(item, decisions) and any(d["key"] == item["key"] for d in decisions)


def moved(item: dict) -> bool:
    return not item.get("new", True) and item.get("was") != item["grade"]


def done(item: dict, decisions: list[dict]) -> bool:
    """Settled when someone says the source supports it and nobody disagrees. A moved grade needs two people."""
    now = current(item, decisions)
    return (all(d["verdict"] == "supports" for d in now)
            and len({d["reviewer"].casefold() for d in now}) >= (2 if moved(item) else 1))


def save_decision(item: dict, verdict: str, reviewer: str, note: str = "", path: Path | None = None) -> dict:
    if verdict not in VERDICTS or not reviewer.strip():
        raise ValueError("a decision needs a reviewer and one of: " + ", ".join(VERDICTS))
    path = path or DECISIONS
    data = load_decisions(path)
    row = {"key": item["key"], "fingerprint": item["fingerprint"], "verdict": verdict,
           "reviewer": reviewer.strip(), "date": dt.date.today().isoformat()}
    if note.strip():
        row["note"] = note.strip()[:1000]
    same = lambda d: d["key"] == row["key"] and d["reviewer"].casefold() == row["reviewer"].casefold()  # noqa: E731
    data["decisions"] = sorted([d for d in data["decisions"] if not same(d)] + [row],
                               key=lambda d: (d["key"], d["reviewer"]))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return row


# ---- Output ----

def title(item: dict) -> str:
    if item["criterion"] == "link":
        return f"New link in {item['company']}"
    name = item["company"] + (f" ({item['model']})" if item["model"] else "")
    change = f"{item['was']} → {item['grade']}" if moved(item) else str(item["grade"])
    return f"{name}, {item['criterion'].replace('_', ' ')}: {change}"


def md(s: str) -> str:
    """Page text is untrusted: no markup, mentions or line breaks reach the pull request."""
    s = html.escape(re.sub(r"\s+", " ", s), quote=False)
    return re.sub(r"([\\`*_\[\]|~])", r"\\\1", s).replace("@", "@\u200b")


def md_link(label: str, url: str) -> str:
    return f"[{md(label)}](<{url.replace('<', '%3C').replace('>', '%3E')}>)"


def render_markdown(items: list[dict], decisions: list[dict], checks: dict) -> str:
    if not items:
        return "## Sources to review\n\nNo sources to review: this change adds or alters none.\n"
    left = sum(not done(i, decisions) for i in items)
    out = ["## Sources to review", "", f"{left} of {len(items)} left. Run `python3 scripts/source_review.py serve "
           "--base origin/main --reviewer NAME` to record decisions.", ""]
    for i in items:
        seen = checks.get(i["fingerprint"], {"result": "unchecked"})
        out.append(f"- [{'x' if done(i, decisions) else ' '}] **{md(title(i))}**"
                   + (f" ({md(i['meaning'])})" if i["meaning"] else ""))
        if i["quote"]:
            out.append(f"  “{md(i['quote'])}”")
        if i["url"]:
            at = f"Open PDF, page {seen['page']}" if seen.get("page") else "Open source"
            out.append(f"  {md_link(at, open_link(i['url'], i['quote'], seen.get('page')))}"
                       + (f" · {FOUND[seen['result']]}" if i["quote"] else ""))
        elif i["pages"]:
            out.append("  Nothing found. Pages checked: " + ", ".join(md_link(n, u) for n, u in i["pages"].items()))
        else:
            out.append(f"  Nothing found. {md(i['note'])}")
        if api := i.get("api"):
            out.append("  " + md_link("API documentation", api["source"]) + " · " + md(api["field"]))
        for d in current(i, decisions):
            out.append(f"  {VERDICTS[d['verdict']]}: {md(d['reviewer'])}, {d['date']}")
        if out_of_date(i, decisions):
            out.append("  Checked before, but the grade, quote or link has changed since.")
        if moved(i) and not done(i, decisions):
            out.append("  The grade changed, so it needs two people.")
    return "\n".join(out) + "\n"


def page_rows(items: list[dict], decisions: list[dict], checks: dict) -> list[dict]:
    rows = []
    for n, i in enumerate(items):
        seen = checks.get(i["fingerprint"], {"result": "unchecked"})
        pdf_page = seen.get("page")
        links = ([[f"Open PDF, page {pdf_page}" if pdf_page else "Open source",
                   open_link(i["url"], i["quote"], pdf_page)]] if i["url"]
                 else [[name, url] for name, url in i["pages"].items()])
        note = i["note"]
        if api := i.get("api"):
            if api["source"] != i["url"]:
                links.append(["API documentation", api["source"]])
            note += " " + " · ".join(api[k] for k in ("field", "boundary", "method", "fallback", "checked"))
        rows.append({
            "n": n, "title": title(i), "meaning": i["meaning"], "quote": i["quote"], "note": note,
            "links": [x for x in links if urlsplit(x[1]).scheme in ("http", "https")],
            "found": seen["result"] if i["quote"] else "", "foundText": FOUND[seen["result"]] if i["quote"] else "",
            "question": question(i), "two": moved(i), "stale": out_of_date(i, decisions),
            "decisions": current(i, decisions),
        })
    return rows


def question(i: dict) -> str:
    if i["criterion"] == "link":
        return "Does this source support the text it is cited for?"
    if i.get("api"):
        return f"Do the sources support grade {i['grade']}, the API field, boundary, method and fallback?"
    if i["criterion"].endswith("_label"):
        return f"Does this quote support the label “{i['grade']}”?"
    if i["url"]:
        return f"Does this quote support a grade of {i['grade']}?"
    return "Do these pages support a grade of 0?" if i["pages"] else "Is a grade of 0 right?"


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Source review</title><style nonce="NONCE">
:root{color-scheme:light dark;--line:light-dark(#d9d9d4,#3a3a38);--soft:light-dark(#f5f5f1,#242423);--go:#1f7a4d;--no:#b3372b}
body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:24px 20px 80px}
header{position:sticky;top:0;background:Canvas;padding:12px 0;border-bottom:1px solid var(--line);z-index:1}
h1{font-size:20px;margin:0}h2{font-size:17px;margin:0}article{border-bottom:1px solid var(--line);padding:24px 0}
blockquote{margin:12px 0;padding:12px 16px;background:var(--soft);border-radius:6px;overflow-wrap:anywhere}
p{margin:8px 0;overflow-wrap:anywhere}.dim{opacity:.72}.missing,.partial,.unopened,.unread{color:var(--no)}.found{color:var(--go)}
button,input{font:inherit;padding:7px 12px;border:1px solid var(--line);border-radius:6px;background:Canvas;color:inherit}
button{cursor:pointer}button[aria-pressed=true]{background:var(--go);color:#fff;border-color:var(--go)}
button.bad[aria-pressed=true]{background:var(--no);border-color:var(--no)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:12px}input{flex:1 1 200px}input[type=checkbox]{flex:none}
label{margin-left:12px}.links a{margin-right:14px}</style>
<header><h1>Source review</h1><div class="row" id="count" role="status"></div>
<label><input type="checkbox" id="left" checked> Show only undecided</label></header><main></main>
<script nonce="NONCE">
const ROWS=DATA,ME=REVIEWER,TOKEN=SECRET,V=VERDICTS_JSON,main=document.querySelector("main"),left=document.querySelector("#left");
const el=(t,c,s)=>{const e=document.createElement(t);if(c)e.className=c;if(s)e.textContent=s;return e};
const mine=r=>r.decisions.find(d=>d.reviewer.toLowerCase()===ME.toLowerCase());
function count(){const n=ROWS.filter(mine).length;document.querySelector("#count").textContent=`${n} of ${ROWS.length} decided by ${ME}`}
function card(r){const a=el("article");a.append(el("h2","",r.title));if(r.meaning)a.append(el("p","dim","This grade means: "+r.meaning));
 if(r.quote)a.append(el("blockquote","",r.quote));if(r.note)a.append(el("p","",(r.quote?"Our note: ":"")+r.note));
 const l=el("p","links");for(const [t,u] of r.links){const x=el("a","",t);x.href=u;x.target="_blank";x.rel="noopener noreferrer";l.append(x)}
 if(r.found)l.append(el("span",r.found,r.foundText));a.append(l);
 if(r.stale)a.append(el("p","missing","Checked before, but the grade, quote or link has changed since."));
 if(r.two)a.append(el("p","dim","The grade changed, so it needs two people."));
 for(const d of r.decisions)if(d!==mine(r))a.append(el("p","dim",`${V[d.verdict]}: ${d.reviewer}, ${d.date}`));
 a.append(el("p","",r.question));const b=el("div","row"),note=el("input"),msg=el("span");note.placeholder="Note (optional)";note.setAttribute("aria-label","Note for "+r.title);note.value=mine(r)?.note||"";msg.setAttribute("role","status");
 for(const k in V){const x=el("button",k==="supports"?"":"bad",V[k]);x.setAttribute("aria-pressed",mine(r)?.verdict===k);
  x.onclick=async()=>{msg.textContent="Saving";try{const q=await fetch("/decide",{method:"POST",headers:{"Content-Type":"application/json","X-Token":TOKEN},body:JSON.stringify({n:r.n,verdict:k,note:note.value})});
   if(!q.ok)throw 0;const d=await q.json();r.decisions=r.decisions.filter(z=>z.reviewer.toLowerCase()!==ME.toLowerCase()).concat(d);r.stale=false;
   for(const y of b.querySelectorAll("button"))y.setAttribute("aria-pressed",y===x);msg.textContent="Saved";count()}catch{msg.textContent="Not saved. Is the review command still running?"}};b.append(x)}
 b.append(note,msg);a.append(b);return a}
function draw(){main.replaceChildren(...ROWS.filter(r=>!left.checked||!mine(r)).map(card));if(!main.children.length)main.append(el("p","","Nothing left to review."));count()}
left.onchange=draw;draw()</script></html>"""


def script_json(value: object) -> str:
    return (json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def make_server(items: list[dict], reviewer: str, checks: dict, port: int = 0, path: Path | None = None) -> tuple[HTTPServer, str]:
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str, nonce: str = "") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; base-uri 'none'; "
                             f"frame-ancestors 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'")
            self.end_headers()
            self.wfile.write(body)

        def _local(self) -> bool:
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self) -> None:
            if not self._local() or not hmac.compare_digest(self.path.encode(), f"/?t={token}".encode()):
                return self._send(403, b"Open the link printed by the review command.", "text/plain")
            nonce = secrets.token_urlsafe(16)
            rows = page_rows(items, load_decisions(path)["decisions"], checks)
            fill = {"NONCE": nonce, "DATA": script_json(rows), "REVIEWER": script_json(reviewer),
                    "SECRET": script_json(token), "VERDICTS_JSON": script_json(VERDICTS)}
            body = re.sub(r"\b(?:NONCE|DATA|REVIEWER|SECRET|VERDICTS_JSON)\b", lambda m: fill[m[0]], PAGE)
            self._send(200, body.encode(), "text/html; charset=utf-8", nonce)

        def do_POST(self) -> None:
            origin = f"http://127.0.0.1:{self.server.server_port}"
            sent = (self.headers.get("X-Token") or "").encode()
            if (self.path != "/decide" or not self._local() or self.headers.get("Origin") != origin
                    or not hmac.compare_digest(sent, token.encode())):
                return self._send(403, b"{}", "application/json")
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if not 0 < size <= 10_000:
                    raise ValueError("size")
                d = json.loads(self.rfile.read(size))
                n = d["n"]
                if type(n) is not int or not 0 <= n < len(items):
                    raise ValueError("item")
                row = save_decision(items[n], d["verdict"], reviewer, str(d.get("note") or ""), path)
            except (ValueError, KeyError, TypeError):
                return self._send(400, b"{}", "application/json")
            self._send(200, json.dumps(row).encode(), "application/json")

    class LocalServer(HTTPServer):
        def server_bind(self) -> None:  # HTTPServer looks up the host name here, which can take seconds
            import socketserver
            socketserver.TCPServer.server_bind(self)
            self.server_name, self.server_port = self.server_address[:2]

    server = LocalServer(("127.0.0.1", port), Handler)
    return server, f"http://127.0.0.1:{server.server_port}/?t={token}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "check", "serve", "status"])
    ap.add_argument("--base", help="only what was added or changed since this commit, e.g. origin/main")
    ap.add_argument("--reviewer", help="your name or GitHub handle, saved publicly with each decision")
    ap.add_argument("--again", action="store_true", help="check: repeat quotes found in the last 30 days")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true", help="print the link without opening it")
    a = ap.parse_args(argv)
    items, checks = items_since(a.base), load(CHECKS, {})
    decisions = load_decisions()["decisions"]

    if a.action == "list":
        print(render_markdown(items, decisions, checks), end="")
    elif a.action == "status":
        stale = sum(out_of_date(i, decisions) for i in items)
        print(f"{sum(bool(current(i, decisions)) for i in items)} of {len(items)} checked by a person, "
              f"{stale} out of date")
    elif a.action == "check":
        recent = (dt.date.today() - dt.timedelta(days=30)).isoformat()
        known = {f for f, c in checks.items() if not a.again and c["result"] == "found" and c["checked"] >= recent}
        new = check_quotes([i for i in items if i["fingerprint"] not in known])
        CHECKS.parent.mkdir(exist_ok=True)
        CHECKS.write_text(json.dumps(checks | new, indent=1) + "\n", encoding="utf-8")
        for i in items:
            got = new.get(i["fingerprint"])
            if got and got["result"] != "found":
                print(f"{FOUND[got['result']]}: {title(i)}\n    {i['url']}")
        tally = {k: sum(v["result"] == k for v in new.values()) for k in FOUND}
        print(", ".join(f"{n} {FOUND[k]}" for k, n in tally.items() if n) or "no quotes to check")
        if skipped := sum(i["fingerprint"] in known for i in items):
            print(f"{skipped} already found in the last 30 days, skipped (--again repeats them)")
    else:
        if not a.reviewer:
            ap.error("serve needs --reviewer, so each decision says who made it")
        server, url = make_server(items, a.reviewer, checks, a.port)
        print(f"{len(items)} to review. Open {url}\nDecisions are saved in {DECISIONS.relative_to(ROOT)}. "
              "Press Ctrl+C to stop.", flush=True)
        if not a.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
