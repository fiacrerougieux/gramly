"""Stage only the dashboard runtime and Python wheel resources for npm."""
import json
import shutil
import tempfile
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
app = root / "app"
out = root / "dist" / "npm"
out.parent.mkdir(parents=True, exist_ok=True)
if out.is_symlink():
    raise ValueError("Refusing to stage through a symlink")
manifest = json.loads((app / "package.json").read_text())
wheel = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
files = [
    *wheel["only-include"], "docs/estimator.js",
    "docs/vendor/d3.v7.min.js", "docs/vendor/d3-sankey.min.js",
    "docs/dc-power-data.js", "docs/dc-power-viz.js", "docs/dc-power-viz.css",
    "LICENSE", "LICENSES/Apache-2.0.txt", "DATA_LICENSES.md", "app/cli.mjs",
    "app/sidecar/emissions_server.py",
    *(f.relative_to(root).as_posix() for f in (app / "src").rglob("*.ts")),
    *(f.relative_to(root).as_posix() for f in (app / "public").glob("*") if f.suffix in {".html", ".css", ".js", ".svg"}),
]
# Preserve earlier local archives and any unexpected files outside the package.
allowed = {*files, "README.md", "package.json"}
if out.exists() and any(
    p.is_symlink() or (p.is_file() and p.relative_to(out).as_posix() not in allowed)
    for p in out.rglob("*")
):
    backup = Path(tempfile.mkdtemp(prefix="previous-npm-", dir=out.parent)) / "npm"
    out.rename(backup)
    print(f"Previous staging tree saved in {backup}")
for name in files:
    dest = out / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / name, dest)
(out / "app/cli.mjs").chmod(0o755)
shutil.copyfile(app / "npm.md", out / "README.md")
package = {
    "name": "gramlyai", "version": manifest["version"],
    "description": "Local dashboard for AI coding sessions, costs and estimated carbon emissions",
    "repository": {
        "type": "git",
        "url": "https://github.com/fiacrerougieux/gramly.git",
    },
    "license": "MIT",
    "bin": {"gramly": "app/cli.mjs"}, "files": sorted(files),
    "os": ["darwin", "linux"], "engines": {"node": ">=22"},
    "dependencies": {**manifest["dependencies"], "bun": "1.4.5"},
}
(out / "package.json").write_text(json.dumps(package, indent=2)+"\n")
print(out)
