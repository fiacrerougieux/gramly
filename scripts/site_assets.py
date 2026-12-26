"""Version local site assets by content. Run after editing shared styles."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def versioned(name: str) -> str:
    # Normalise line endings for checkouts with automatic CRLF conversion.
    content = (DOCS / name).read_text(encoding="utf-8")
    return f"{name}?v={sha256(content.encode()).hexdigest()[:12]}"


PAGES = ("docs/research.html", "docs/calculator.html", "docs/tools.html", "docs/reporting.html",
         "docs/lab/datacenter.html", "docs/lab/label.html", "studies/comparison/compare.html")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Update the links (the default)")
    mode.add_argument("--check", action="store_true", help="Exit 1 when a link is out of date")
    a = ap.parse_args(argv)
    stale = []
    # Generated rankings and gallery URLs are resolved by their builders.
    for source in PAGES:
        path = ROOT / source
        page = path.read_text(encoding="utf-8")
        updated = re.sub(r'/(theme\.css|rankings\.css|meters\.css|meters\.js|meter-runs\.js|'
                         r'review\.css|review\.js|reconciliation\.js)(?:\?v=[a-f0-9]+)?"',
                         lambda m: '/' + versioned(m[1]) + '"', page)
        if page != updated:
            stale.append(source)
            if not a.check:
                path.write_text(updated, encoding="utf-8")
    if a.check and stale:
        print("Stale asset links: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
