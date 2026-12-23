"""Version local site assets by content. Run after editing shared styles."""
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def versioned(name: str) -> str:
    # Normalise line endings for checkouts with automatic CRLF conversion.
    content = (DOCS / name).read_text(encoding="utf-8")
    return f"{name}?v={sha256(content.encode()).hexdigest()[:12]}"


if __name__ == "__main__":
    # Generated rankings and gallery URLs are resolved by their builders.
    for source in ("docs/research.html", "docs/calculator.html", "docs/tools.html",
                   "docs/lab/datacenter.html", "docs/lab/label.html", "studies/comparison/compare.html"):
        path = ROOT / source
        page = path.read_text(encoding="utf-8")
        updated = re.sub(r'/(theme\.css|rankings\.css|meters\.css|meters\.js|meter-runs\.js)(?:\?v=[a-f0-9]+)?"',
                         lambda m: '/' + versioned(m[1]) + '"', page)
        if page != updated:
            path.write_text(updated, encoding="utf-8")
