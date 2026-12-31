"""Stage the terminal summary, dashboard sources and Python wheel resources for npm. Needs Bun to bundle the summary."""
import json
import shutil
import subprocess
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
built = ["app/dist/summary.mjs", "app/dashboard.json"]
allowed = {*files, *built, "README.md", "package.json"}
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
subprocess.run(["bun", "run", "build"], cwd=app, check=True)
(out / "app/dist").mkdir(exist_ok=True)
shutil.copyfile(app / "dist/summary.mjs", out / "app/dist/summary.mjs")
shutil.copyfile(app / "npm.md", out / "README.md")
package = {
    "name": "@gramly/cli", "version": manifest["version"],
    "description": "Estimate the emissions of your AI coding sessions from local logs, in the terminal or a dashboard",
    "repository": {
        "type": "git",
        "url": "https://github.com/fiacrerougieux/gramly.git",
    },
    "license": "MIT",
    "bin": {"gramly": "app/cli.mjs"}, "files": sorted([*files, *built]),
    "os": ["darwin", "linux"], "engines": {"node": ">=22"},
}
# The dashboard's packages are large, so app/cli.mjs installs them from this file on first use.
dashboard = {"name": "gramly-dashboard", "version": manifest["version"], "private": True,
             "dependencies": {**manifest["dependencies"], "bun": "1.4.5"},
             # The trace SDK's peer range stops short of the API version we pin and test with.
             "overrides": {"@opentelemetry/api": "$@opentelemetry/api"}}
(out / "app/dashboard.json").write_text(json.dumps(dashboard, indent=2) + "\n")
(out / "package.json").write_text(json.dumps(package, indent=2)+"\n")
# The package was called gramlyai up to 0.13.0. That name stays as a small package that runs this one.
old = out.with_name("npm-gramlyai")
if old.is_symlink():
    raise ValueError("Refusing to stage through a symlink")
old.mkdir(exist_ok=True)
shutil.copyfile(root / "LICENSE", old / "LICENSE")
(old / "cli.mjs").write_text('#!/usr/bin/env node\nimport "@gramly/cli/app/cli.mjs";\n')
(old / "cli.mjs").chmod(0o755)
(old / "README.md").write_text("# gramlyai\n\nThis package is now [`@gramly/cli`](https://www.npmjs.com/package/@gramly/cli). "
                               "`npx gramlyai` still works and runs the new one.\n")
(old / "package.json").write_text(json.dumps({
    **{k: package[k] for k in ("version", "repository", "license", "os", "engines")},
    "name": "gramlyai", "description": "Renamed to @gramly/cli. This package runs it.",
    "bin": {"gramly": "cli.mjs"}, "files": ["cli.mjs"], "dependencies": {"@gramly/cli": manifest["version"]},
}, indent=2) + "\n")
print(out)
