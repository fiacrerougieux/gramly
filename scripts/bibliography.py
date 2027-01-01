"""The papers on docs/bibliography.html and in docs/bibliography.bib, from data/bibliography.json.

scripts/build_notes.py writes both files. To add a paper, add it to data/bibliography.json with a theme.
Papers with says and use get a note. Papers with found are ones we haven't used yet, listed with a gist if we could read the
abstract. Once we use one, replace found and gist with says, use, kind and see. The others, which only research_notes/ cites,
are listed by title.
"""
from __future__ import annotations

import json
import re
import unicodedata
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/bibliography.json"
BLOB = "https://github.com/fiacrerougieux/gramly/blob/main/"
KINDS = {"measured": "Measured", "model": "Modelled", "review": "Review", "theory": "Theory", "system": "System design",
         "model card": "Model report", "method": "Method", "opinion": "Position paper", "trial": "Trial with people",
         "data": "Data analysis", "both": "Measured and modelled", "lca": "Life-cycle study"}
PAGES = {"docs/calculator.html": "Calculator", "docs/copilot.html": "Cache in coding sessions", "docs/inside.html": "Inside a model",
         "docs/lab/calibration.html": "Estimators, run by run", "METHODOLOGY.md": "Methodology",
         "docs/index.html": "Rankings", "docs/disclosure-index.html": "All the data", "data/opt_in_hardware.json": "Our optional chips",
         "data/provider_hardware.json": "Our chip data", "data/training.json": "Our training data", "token_carbon.py": "Our estimator code",
         "router.py": "Our router code", "reports/Audit research agenda evidence.md": "Our evidence review",
         "reports/Recent arXiv approaches to learn from.md": "Our notes on recent papers"}

# Words people search for that our notes say another way.
ALSO = {"-bit": "quantization", "cache": "caching", "caching": "cache", "manufactur": "embodied", "making": "embodied",
        "mixture-of-experts": "moe", "speculative decoding": "draft model", "disaggregated": "splitting"}


def load() -> dict[str, Any]:
    return json.loads(DATA.read_text(encoding="utf-8"))


def link(paper: dict[str, Any]) -> str:
    return f"https://doi.org/{paper['id']}" if paper["id"].startswith("10.") else f"https://arxiv.org/abs/{paper['id']}"


def surname(name: str) -> str:
    return name.split(",")[0]


def people(paper: dict[str, Any]) -> str:
    names = [surname(n) for n in paper["authors"]]
    if paper["author_count"] > 2:
        return f"{names[0]} et\u00a0al."
    return " and ".join(names)


def used_in(path: str) -> str:
    """A link to the place in Gramly that uses a paper."""
    label = PAGES.get(path) or Path(path).stem
    if label == "README":
        label = Path(path).parent.name.capitalize() + " study"
    if path.startswith("docs/"):
        return f'<a href="./{quote(path.removeprefix("docs/"))}">{escape(label)}</a>'
    return f'<a href="{BLOB}{quote(path)}">{escape(label)}</a>'


def slug(paper: dict[str, Any]) -> str:
    return "p-" + re.sub(r"[^a-z0-9]+", "-", paper["id"].lower())


def entry(paper: dict[str, Any], label: str) -> str:
    said = f"{paper['title']} {paper['says']} {paper['use']}".lower()
    find = " ".join([label, *map(surname, paper["authors"]), *dict.fromkeys(v for k, v in ALSO.items() if k in said)])
    flag = '<p class="flag">Start with this one</p>' if paper.get("lead") else ""
    why = f'<p class="why"><b>Read it for</b> {escape(paper["read"])}</p>' if "read" in paper else ""
    kinds = {"both": "measured model"}.get(paper["kind"], paper["kind"].replace(" ", "-")) + (" full" if why else "")
    classes = ' class="lead"' if flag else ""
    venue = f" <span>{escape(paper['venue'])}</span>" if paper.get("venue") else ""
    # The line under the title names one author, so search reads the rest from data-find.
    return (f'<li id="{slug(paper)}"{classes} data-kind="{kinds}" data-find="{escape(find, quote=True)}">{flag}<h3><a href="{link(paper)}">{escape(paper["title"])}</a></h3>'
            f'<p class="by"><span>{KINDS[paper["kind"]]}</span> <span>{escape(people(paper))}, {paper["year"]}</span>{venue}</p>'
            f'<p>{escape(paper["says"])}</p>{why}'
            f'<p class="here"><b>In Gramly</b> {escape(paper["use"])} {used_in(paper["see"])}</p></li>')


def short(paper: dict[str, Any]) -> str:
    free = f' <span><a href="https://arxiv.org/abs/{paper["arxiv"]}">Free copy</a></span>' if "arxiv" in paper else ""
    gist = f'<p>{escape(paper["gist"])}</p>' if "gist" in paper else ""
    return f'<li><a href="{link(paper)}">{escape(paper["title"])}</a> <span>{escape(people(paper))}, {paper["year"]}</span>{free}{gist}</li>'


def folded(papers: list[dict[str, Any]], label: str) -> str:
    """Papers without a full note. The label follows the count, and search shows it too."""
    if not papers:
        return ""
    return (f'<details class="more"><summary data-label="{escape(label, quote=True)}">{len(papers)} {escape(label)}</summary>'
            f'<ul>{"".join(map(short, papers))}</ul></details>')


def theme(t: dict[str, str], papers: list[dict[str, Any]]) -> str:
    mine = [p for p in papers if p["theme"] == t["id"]]
    noted = [p for p in mine if "says" in p]
    found = [p for p in mine if "found" in p]
    rest = sorted((p for p in mine if "says" not in p and "found" not in p), key=lambda p: (-p["year"], p["title"]))
    more = folded(found, "we\u2019ve found but not used yet") + folded(rest, "more in our research notes, by title only")
    return (f'<section class="theme" aria-labelledby="{t["id"]}"><div class="title"><h2 id="{t["id"]}">{escape(t["question"])}</h2><span class="tally">{len(noted)} papers</span></div>\n<p>{escape(t["intro"])}</p>\n'
            f'{listed(noted, t["label"])}{more}</section>')


def start(papers: list[dict[str, Any]]) -> str:
    first = sorted((p for p in papers if "start" in p), key=lambda p: p["start"][0])
    return "".join(f'<li><a href="#{slug(p)}">{escape(p["title"])}</a><span>{escape(p["start"][1])}</span></li>' for p in first)


def listed(noted: list[dict[str, Any]], label: str) -> str:
    """The papers of a group in reading order, with a heading wherever a paper opens a new part."""
    out = ""
    for paper in noted:
        if "part" in paper or not out:
            out += ("</ol>" if out else "") + (f'<p class="part">{escape(paper["part"])}</p>' if "part" in paper else "") + '<ol class="papers">'
        out += entry(paper, label)
    return out + "</ol>"


def contents(themes: list[dict[str, str]]) -> str:
    return "".join(f'<li><a href="#{t["id"]}">{escape(t["question"])}</a></li>' for t in themes)


def values() -> dict[str, Any]:
    doc = load()
    papers = doc["papers"]
    noted = sum("says" in p for p in papers)
    found = sum("found" in p for p in papers)
    return {"BIB_START": start(papers), "BIB_CONTENTS": contents(doc["themes"]), "BIB_FULL": sum("read" in p for p in papers), "BIB_THEMES": "\n".join(theme(t, papers) for t in doc["themes"]),
            "BIB_NOTED": noted, "BIB_FOUND": found, "BIB_OTHERS": len(papers) - noted - found, "BIB_TOTAL": len(papers)}


def bibtex(papers: list[dict[str, Any]]) -> str:
    """One entry a paper. Keys are surname, year and the first long word of the title, then a letter if that repeats."""
    used: set[str] = set()
    out = []
    for p in papers:
        plain = [unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower() for s in (surname(p["authors"][0]), p["title"])]
        word = next((w for w in re.findall(r"[a-z]+", plain[1]) if len(w) > 3), "paper")
        base = key = f"{re.sub('[^a-z]', '', plain[0])}{p['year']}{word}"
        for letter in "bcdefgh":
            if key not in used:
                break
            key = base + letter
        used.add(key)
        # Names without a comma are teams, and braces stop BibTeX splitting them.
        names = [n if "," in n else f"{{{n}}}" for n in p["authors"]] + (["others"] if p["author_count"] > len(p["authors"]) else [])
        title = re.sub(r"([&%$#_])", r"\\\1", p["title"])
        fields = {"title": f"{{{title}}}", "author": " and ".join(names), "year": str(p["year"]), "url": link(p)}
        if p.get("venue"):
            fields["journal"] = re.sub(r"([&%$#_])", r"\\\1", p["venue"])
        if doi := p.get("doi") or (p["id"] if p["id"].startswith("10.") else None):
            fields["doi"] = doi
        if not p["id"].startswith("10."):
            fields |= {"eprint": p["id"], "archivePrefix": "arXiv"}
        fields["keywords"] = p["theme"]
        out.append(f"@{'article' if p.get('venue') else 'misc'}{{{key},\n" + "".join(f"  {k} = {{{v}}},\n" for k, v in fields.items()) + "}\n")
    return "% Papers Gramly uses, cites or plans to look at. Written by scripts/build_notes.py from data/bibliography.json.\n\n" + "\n".join(out)
