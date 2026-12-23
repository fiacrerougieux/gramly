"""Check the visible AI assistance field in a GitHub PR description."""
import json
import os
from pathlib import Path
import re


def disclosed(body: str) -> bool:
    visible = re.sub(r"<!--.*?(?:-->|\Z)", "", body, flags=re.S)
    fields = re.findall(r"^AI assistance:[ \t]*(.*)$", visible, re.M)
    if len(fields) != 1:
        return False
    value = fields[0].strip().casefold()
    return value == "none" or (
        value not in {"todo", "n/a", "tbd", "yes", "no", "unknown"}
        and any(c.isalpha() for c in value)
        and not value.startswith(("<", "["))
    )


if __name__ == "__main__":
    pr = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
    if pr["user"]["login"] != "dependabot[bot]" and not disclosed(pr["body"] or ""):
        raise SystemExit("Add one line 'AI assistance: none' or name the tool and its role.")
