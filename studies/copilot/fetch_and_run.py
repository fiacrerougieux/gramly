"""Optional online rebuild, one GitHub archive at a time. See README.md."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen
import shutil
from . import workload

RELEASE = "https://github.com/Azure/AzurePublicDataset/releases/download/ghcp-coding-agent-2026/"


def days():
    entries = [
        line.split() for line in (workload.ROOT / "SHA256SUMS").read_text().splitlines()
    ]
    if [name for _, name in entries] != [
        f"date.2026-06-{i:02d}.tar.gz" for i in range(1, 8)
    ]:
        raise ValueError("Unexpected manifest")
    for digest, name in entries:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            print("Downloading", name, flush=True)
            with urlopen(RELEASE + name, timeout=120) as f, path.open("xb") as out:
                shutil.copyfileobj(f, out, length=1024 * 1024)
            result = workload.analyse_file((path, digest))
        yield result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python3 -m studies.copilot.fetch_and_run NEW_RESULTS_DIRECTORY")
    target = Path(sys.argv[1])
    if target.exists():
        raise SystemExit("Choose a new directory for this download-based rebuild")
    workload.combine(days(), target)
