"""Stage only the dashboard runtime and Python wheel resources for npm."""
import json
import shutil
import tomllib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
app = root / "app"
out = root / "dist" / "npm"
out.mkdir(parents=True, exist_ok=True)
manifest = json.loads((app / "package.json").read_text())
wheel = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
files = [
    *wheel["only-include"], "LICENSE", "DATA_LICENSES.md", "app/cli.mjs",
    "app/sidecar/emissions_server.py",
    *(str(f.relative_to(root)) for f in (app / "src").rglob("*.ts")),
    *(str(f.relative_to(root)) for f in (app / "public").glob("*") if f.suffix in {".html", ".css", ".js", ".svg"}),
]
for name in files:
    dest = out / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / name, dest)
(out / "app/cli.mjs").chmod(0o755)
shutil.copyfile(app / "npm.md", out / "README.md")
package = {
    "name": "gramlyai", "version": manifest["version"],
    "description": "Local dashboard for AI coding sessions, costs and estimated carbon emissions",
    "repository": "github:fiacrerougieux/grams-per-token", "license": "MIT",
    "bin": {"gramly": "app/cli.mjs"}, "files": sorted(files),
    "os": ["darwin", "linux"], "engines": {"node": ">=22"},
    "dependencies": {**manifest["dependencies"], "bun": "1.4.5"},
}
(out / "package.json").write_text(json.dumps(package, indent=2)+"\n")
print(out)
