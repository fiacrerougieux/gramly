"""Build the static Copilot explorer from the tracked aggregate snapshot."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))

from scripts.site_nav import menu  # noqa: E402

DEST = ROOT.parents[1] / "docs" / "copilot.html"


def render(source=ROOT / "results"):
    def rows(name):
        with (source / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    payload = {
        "summary": json.loads((source / "summary.json").read_text(encoding="utf-8")),
        "dist": rows("distributions"),
        "calls": rows("by_calls"),
        "timing": rows("by_gap"),
        "holdout": rows("holdout"),
    }
    page = (ROOT / "viewer.html.in").read_text(encoding="utf-8")
    # Keep the viewer usable when copied away from the rest of the site.
    page = page.replace("/*theme.css*/", (DEST.parent / "theme.css").read_text(encoding="utf-8"))
    page = page.replace("<!--menu-->", menu("copilot", inline=True))
    return page.replace("/*DATA*/", json.dumps(payload).replace("<", r"\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--source", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    page = render(args.source)
    if args.check:
        if args.output.read_text(encoding="utf-8") != page:
            raise SystemExit("Rebuild the viewer with python3 -m studies.copilot.view")
    else:
        args.output.write_text(page, encoding="utf-8")
