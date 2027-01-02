"""One list of the site's pages. It writes the menu on every page, and docs/pages.html.

    python3 scripts/site_nav.py            # rewrite stale menus (the default)
    python3 scripts/site_nav.py --check    # exit 1 when a menu is out of date

To add a page, add it to GROUPS. tests/test_site_nav.py fails while a page in docs/ is missing from it.
Generated pages call menu() from their own builder. The others are updated here.
"""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.site_assets import versioned  # noqa: E402

DOCS = ROOT / "docs"
REPO = "https://github.com/fiacrerougieux/gramly"


class Page(NamedTuple):
    path: str  # below docs/, without .html
    label: str
    about: str
    sections: tuple[tuple[str, str], ...] = ()  # (id, label), listed under the page while it is open


class Group(NamedTuple):
    label: str
    question: str  # heading on the All pages page
    pages: tuple[Page, ...]


GROUPS = (
    Group("Rankings", "Who publishes what?", (
        Page("index", "Hosts and model makers", "Who publishes what about the energy behind a request.",
             (("hosts", "Inference hosts"), ("makers", "Model makers"), ("how-hosts-run", "How hosts run"),
              ("methodology", "How we score them"))),
        Page("evidence", "What changes a choice", "Which published facts would make you pick a different provider.",
             (("routing", "Location"), ("fields", "What we can test"), ("factors", "Idle electricity"),
              ("downloads", "Data and method"))),
        Page("disclosure-index", "All the data", "Every grade, source and change, with downloads.",
             (("sec-companies", "Companies"), ("sec-models", "Models"), ("sec-providers", "Where providers run"),
              ("sec-changelog", "What has changed"), ("sec-cite", "Cite this"))),
    )),
    Group("Explainers", "How does it work?", (
        Page("losses", "Where the electricity goes", "What is lost between the utility meter and the chip.",
             (("chip", "From the meter to the chip"), ("cooling", "Does liquid cooling fix it?"),
              ("meter", "Where is the meter?"), ("prompt", "A real prompt"), ("evidence", "The evidence leaks too"))),
        Page("waiting", "While a server waits", "What servers and GPUs use with no requests, and what fixes it.",
             (("quiet", "Quiet and busy hours"), ("clock", "Why GPUs stay awake"), ("share", "How much it adds up to"),
              ("fix", "Can it be fixed?"), ("ask", "What to ask a host"))),
        Page("inside", "Inside a model", "Which part of a model uses the electricity, and why.",
             (("token", "Writing one token"), ("context-effect", "Longer conversations"), ("sharing", "Sharing the chips"),
              ("experts", "Experts"), ("prompt", "Reading the prompt"), ("readings", "Against GPU readings"), ("evidence", "What the papers say"))),
        Page("bits", "Number formats", "When a model in 8 or 4 bits saves electricity, and when it uses more.",
             (("bits", "What are the bits?"), ("load", "Quiet and busy servers"), ("software", "The software"),
              ("tasks", "Calls and finished tasks"), ("ours", "Our estimates"), ("ask", "What to ask a host"))),
        Page("speed", "Fast answers", "What a speed promise costs in electricity.",
             (("promise", "Speed and sharing"), ("spare", "Spare servers"), ("who", "Who needs it fast?"),
              ("guess", "Speed is not energy"), ("ask", "What to ask a host"))),
        Page("questions", "Who can get an answer", "Five people, five questions, and how many hosts can answer.",
             (("people", "Five people"), ("types", "Like with like"), ("hand-offs", "Why can’t my host tell me?"),
              ("next", "What to publish next"), ("industry", "Where everyone stops"))),
        Page("lab/datacenter", "Power map of a data centre", "Zoom in from the grid to the maths inside the chip.",
             (("sankey", "From the grid to the chip"), ("icicle", "Inside each layer"),
              ("meter", "What your meter misses"), ("workload", "Quiet servers"), ("physics", "Inside the chip"))),
        Page("copilot", "Cache in coding sessions", "How much of a coding session is read from cache.",
             (("size", "How big is a session?"), ("cache", "Who uses the cache most?"),
              ("breaks", "After a break"),
              ("assume", "Can you assume a share?"))),
        Page("bibliography", "Papers to read", "The papers we use, by question, with what each one found.",
             (("start", "Where to start"), *((t["id"], t["label"]) for t in json.loads(
                 (ROOT / "data/bibliography.json").read_text(encoding="utf-8"))["themes"]), ("about", "About this list"))),
    )),
    Group("Tools", "What about my own use?", (
        Page("calculator", "Request calculator", "An estimate for one request: tokens, chip and region.",
             (("compare", "Compare two"), ("usage", "Check your own usage"), ("run", "Command line"),
              ("limits", "What we leave out"))),
        Page("lab/gallery", "Model energy gallery", "Energy ranges for open and closed models, side by side.",
             (("compare", "Pick two"), ("timeline", "Newer chips"), ("cite", "Cite this"))),
        Page("lab/label", "Carbon label", "Make a carbon label for an AI endpoint and compare providers.",
             (("sec-gen", "Make a label"), ("sec-rfp", "Providers side by side"))),
        Page("reporting", "Inference electricity review", "Check a supplier’s inference bill for one month.",
             (("services-title", "Services"), ("check-title", "Billing period"), ("save", "Save the evidence"))),
        Page("tools", "Command line and dashboard", "Read your own coding logs, on your computer.",
             (("one-request", "One request"), ("agents", "Coding agents"), ("projects", "All your projects"),
              ("purchasing", "Purchasing teams"), ("lab", "Lab"))),
    )),
    Group("How accurate are we?", "Can I trust the numbers?", (
        Page("research", "Our estimates against meters", "Where our estimates land next to real power readings.",
             (("meters", "Meter readings"), ("notes", "Notes"), ("projects", "What we are working on"),
              ("data", "Data"), ("reproduce", "Run it yourself"), ("join", "Work with us"))),
        Page("lab/calibration", "Estimators, run by run", "Every method against servers measured at the wall.",
             (("sec-external", "Readings we did not fit"), ("sec-roadmap", "We need more meters"),
              ("sec-board", "Side by side"), ("sec-wall-chart", "Run by run"), ("sec-methods", "Equations"))),
        Page("compare", "Estimators side by side", "Why different calculators give different answers.",
             (("summary", "Against a meter"), ("synthetic", "Why they differ"), ("run", "Run it yourself"))),
    )),
)
PAGES = {page.path: page for group in GROUPS for page in group.pages}

# Pages edited by hand, and the source of the one that build_comparison copies into docs/.
SOURCES = {name: f"docs/{name}.html" for name in
           ("research", "calculator", "tools", "reporting", "lab/datacenter", "lab/label")}
SOURCES["compare"] = "studies/comparison/compare.html"

START = "<!-- Menu: edit scripts/site_nav.py -->"
MENU = re.compile(re.escape(START) + r'.*?<script src="[./]*navigation\.js[^"]*"></script>', re.DOTALL)


def menu(name: str, inline: bool = False) -> str:
    """The skip link, menu and menu script for a page. inline embeds the script, for pages that travel alone."""
    if name != "pages" and name not in PAGES:
        raise KeyError(f"{name} is not in GROUPS")
    base = "../" if "/" in name else "./"

    def link(path: str, label: str) -> str:
        current = ' aria-current="page"' if path == name else ""
        return f'<a href="{base}{path}.html"{current}>{escape(label)}</a>'

    out = [START, '<a class="skip-link" href="#main-content">Skip to content</a>', '<div class="site-bar">',
           f' <a class="brand" href="{base}index.html" aria-label="Gramly home">Gramly</a>',
           ' <button type="button" hidden aria-expanded="false" aria-controls="site-links">Menu</button>',
           ' <nav id="site-links" aria-label="Site">']
    for group in GROUPS:
        out += [f"  <details open><summary>{escape(group.label)}</summary>", "   <ul>"]
        for page in group.pages:
            sections = ""
            if page.path == name:
                sections = "<ul>" + "".join(f'<li><a href="#{i}">{escape(t)}</a></li>' for i, t in page.sections) + "</ul>"
            out.append(f"    <li>{link(page.path, page.label)}{sections}</li>")
        out += ["   </ul>", "  </details>"]
    out += [f'  <p>{link("pages", "All pages")}<a href="{REPO}">GitHub</a></p>', " </nav>", "</div>"]
    if inline:
        out.append(f'<script>{(DOCS / "navigation.js").read_text(encoding="utf-8")}</script>')
    else:
        out.append(f'<script src="{base}{versioned("navigation.js")}"></script>')
    return "\n".join(out)


def all_pages() -> str:
    """docs/pages.html: every page, under the question it answers."""
    body = []
    for group in GROUPS:
        rows = "".join(f'<li><a href="./{p.path}.html">{escape(p.label)}</a><span>{escape(p.about)}</span></li>\n'
                       for p in group.pages)
        body.append(f"<section>\n<h2>{escape(group.question)}</h2>\n<ul>\n{rows}</ul>\n</section>")
    page = (ROOT / "scripts/pages.html.in").read_text(encoding="utf-8")
    for token, value in (("@THEME@", versioned("theme.css")), ("@STYLE@", versioned("notes.css")),
                         ("@MENU@", menu("pages")), ("@GROUPS@", "\n".join(body))):
        page = page.replace(token, value)
    return page


def render() -> dict[Path, str]:
    out = {DOCS / "pages.html": all_pages()}
    for name, source in SOURCES.items():
        block = menu(name)
        page, count = MENU.subn(lambda _, block=block: block, (ROOT / source).read_text(encoding="utf-8"))
        if count != 1:
            raise ValueError(f"Expected one menu in {source}, found {count}")
        out[ROOT / source] = page
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the menu on every page.")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Update the menus (the default)")
    mode.add_argument("--check", action="store_true", help="Exit 1 when a menu is out of date")
    a = ap.parse_args(argv)
    stale = {p: t for p, t in render().items() if not p.exists() or p.read_text(encoding="utf-8") != t}
    if a.check:
        if stale:
            print("Stale menus: " + ", ".join(p.name for p in stale) + ". Run: python3 scripts/site_nav.py",
                  file=sys.stderr)
        return int(bool(stale))
    for path, text in stale.items():
        path.write_text(text, encoding="utf-8")
        print(f"Wrote {path.relative_to(ROOT)}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
