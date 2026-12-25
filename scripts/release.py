#!/usr/bin/env python3
"""Version bumper driven by Conventional Commits.

Commit subjects since the last v* tag decide the next version:

    <type>(<scope>)!: <description>

    feat      a new capability                      -> minor
    fix       a bug fix                             -> patch
    perf      faster, same results                  -> patch
    data      sourced data that changes estimates   -> patch
    docs, test, ci, build, refactor, style, chore, revert -> no release on their own
    ! after the type/scope, or a "BREAKING CHANGE:" footer -> major (minor while the version is 0.x)

The scope is the area the repository already names in subjects: usage-report, router, provider-zones,
settlement, scorecard, web, grid, estimator, release, ...

Usage:
    python3 scripts/release.py              # show the commits, the bump and the next version
    python3 scripts/release.py --lint       # fail if a commit since the last tag breaks the convention
    python3 scripts/release.py --lint-message FILE   # check one message (commit-msg hook)
    python3 scripts/release.py --write      # update the version, rebuild generated files, test, commit, tag v<next>
    python3 scripts/release.py --write --no-tag      # the same for a release pull request; tag after it merges
    python3 scripts/release.py --write --bump minor  # override the computed bump

--write takes a few minutes. If a rebuild or a test fails, it stops before committing and leaves the files
for you to read. It never pushes: run `git push --follow-tags` afterwards.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANGELOG = ROOT / "CHANGELOG.md"
VERSION_FILE = ROOT / "token_carbon.py"
PACKAGE_FILE = ROOT / "app" / "package.json"
CITATION_FILE = ROOT / "CITATION.cff"
README_FILE = ROOT / "README.md"
METHODOLOGY_FILE = ROOT / "METHODOLOGY.md"
VERSION_RE = re.compile(r'^__version__ = "(\d+)\.(\d+)\.(\d+)"$', re.M)
PACKAGE_VERSION_RE = re.compile(r'^(  "version": ")[^"]+(",?)$', re.M)
CITATION_VERSION_RE = re.compile(r'^version:\s*"[^"]+"$', re.M)
CITATION_DATE_RE = re.compile(r'^date-released:\s*"[^"]+"$', re.M)
BIBTEX_VERSION_RE = re.compile(r'^(\s*version\s*=\s*\{)\d+\.\d+\.\d+(\},?)$', re.M)
ARCHIVE_DOI_RE = re.compile(r"To cite the exact \*\*v[\d.]+\*\* archive, use \[[^\]]+\]\([^)]+\)")
PLAIN_CITATION_VERSION_RE = re.compile(r'(\*Gramly \(grams-per-token\)\* \(Version )\d+\.\d+\.\d+(\))')

TYPES = {"feat": "minor", "fix": "patch", "perf": "patch", "data": "patch",
         "docs": None, "test": None, "ci": None, "build": None, "refactor": None,
         "style": None, "chore": None, "revert": None}
SECTIONS = [("breaking", "Breaking changes"), ("feat", "Features"), ("fix", "Fixes"),
            ("perf", "Performance"), ("data", "Data")]
SUBJECT_RE = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[a-z0-9][a-z0-9._/-]*)\))?(?P<bang>!)?: (?P<desc>\S.*)$")
RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}
# Subjects git writes itself, accepted as they are.
GIT_SUBJECT_RE = re.compile(r"^(Merge |Revert \"|fixup! |squash! )")


@dataclass
class Commit:
    sha: str
    subject: str
    body: str
    type: str | None = None
    scope: str | None = None
    desc: str = ""
    breaking: bool = False

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse(sha: str, subject: str, body: str) -> Commit:
    c = Commit(sha, subject.strip(), body)
    m = SUBJECT_RE.match(c.subject)
    if m and m["type"] in TYPES:
        c.type, c.scope, c.desc = m["type"], m["scope"], m["desc"]
        c.breaking = bool(m["bang"]) or bool(re.search(r"^BREAKING[ -]CHANGE: ", body, re.M))
    return c


def lint_message(text: str) -> str | None:
    """None if the message follows the convention, else the reason."""
    lines = [l for l in text.splitlines() if not l.startswith("#")]
    subject = next((l for l in lines if l.strip()), "")
    if GIT_SUBJECT_RE.match(subject):
        return None
    m = SUBJECT_RE.match(subject)
    if not m:
        return (f"subject {subject!r} is not '<type>(<scope>): <description>'; "
                f"types: {', '.join(TYPES)}")
    if m["type"] not in TYPES:
        return f"unknown type {m['type']!r}; use one of {', '.join(TYPES)}"
    if len(subject) > 100:
        return f"subject is {len(subject)} characters; keep it to 100"
    return None


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def last_tag() -> str | None:
    try:
        return git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*").strip() or None
    except subprocess.CalledProcessError:
        return None


def commits_since(tag: str | None) -> list[Commit]:
    rng = f"{tag}..HEAD" if tag else "HEAD"
    raw = git("log", "--no-merges", "--reverse", "--format=%H%x1f%s%x1f%b%x1e", rng)
    out = []
    for rec in raw.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, subject, body = (rec.split("\x1f") + ["", ""])[:3]
        out.append(parse(sha, subject, body))
    return out


def current_version() -> tuple[int, int, int]:
    m = VERSION_RE.search(VERSION_FILE.read_text())
    if not m:
        sys.exit(f"no __version__ line in {VERSION_FILE.name}")
    return int(m[1]), int(m[2]), int(m[3])


def bump_for(commits: list[Commit], major: int) -> str | None:
    level = None
    for c in commits:
        lv = "major" if c.breaking else TYPES.get(c.type or "")
        if RANK[lv] > RANK[level]:
            level = lv
    if level == "major" and major == 0:
        level = "minor"   # 0.x: a breaking change is a minor bump until 1.0.0
    return level


def next_version(v: tuple[int, int, int], level: str) -> tuple[int, int, int]:
    a, b, c = v
    return {"major": (a + 1, 0, 0), "minor": (a, b + 1, 0), "patch": (a, b, c + 1)}[level]


def release_notes(commits: list[Commit]) -> str:
    groups: dict[str, list[str]] = {k: [] for k, _ in SECTIONS}
    for c in commits:
        if not c.conventional:
            continue
        line = f"- {'**' + c.scope + ':** ' if c.scope else ''}{c.desc} ({c.sha[:7]})"
        if c.breaking:
            groups["breaking"].append(line)   # listed once, under its most important heading
        elif c.type in groups:
            groups[c.type].append(line)
    parts = [f"### {title}\n\n" + "\n".join(groups[k]) for k, title in SECTIONS if groups[k]]
    return "\n\n".join(parts)


def write_changelog(version: str, date: str, notes: str) -> None:
    text = CHANGELOG.read_text()
    found = list(re.finditer(r"^## Unreleased[ \t]*\n", text, re.M))
    if len(found) != 1:
        sys.exit(f"CHANGELOG.md needs exactly one '## Unreleased' heading, found {len(found)}")
    m = found[0]
    nxt = re.search(r"^## ", text[m.end():], re.M)
    end = m.end() + nxt.start() if nxt else len(text)
    hand = text[m.end():end].strip()
    body = "\n\n".join(p for p in (hand, notes) if p)
    section = f"## Unreleased\n\n## [{version}] - {date}\n\n{body}\n\n"
    CHANGELOG.write_text(text[:m.start()] + section + text[end:])


def write_version(version: str) -> None:
    text = VERSION_FILE.read_text()
    VERSION_FILE.write_text(VERSION_RE.sub(f'__version__ = "{version}"', text, count=1))
    package, n = PACKAGE_VERSION_RE.subn(rf"\g<1>{version}\g<2>", PACKAGE_FILE.read_text(encoding="utf-8"), count=1)
    if n != 1:
        sys.exit(f"{PACKAGE_FILE.name} has no version line")
    PACKAGE_FILE.write_text(package, encoding="utf-8")


def write_citation(version: str, date: str) -> list[Path]:
    updated: list[Path] = []
    if CITATION_FILE.exists():
        text = CITATION_FILE.read_text(encoding="utf-8")
        if not CITATION_VERSION_RE.search(text) or not CITATION_DATE_RE.search(text):
            sys.exit(f"{CITATION_FILE.name} is missing version or date-released lines")
        text = CITATION_VERSION_RE.sub(f'version: "{version}"', text, count=1)
        text = CITATION_DATE_RE.sub(f'date-released: "{date}"', text, count=1)
        CITATION_FILE.write_text(text, encoding="utf-8")
        updated.append(CITATION_FILE)
    for doc_path in (README_FILE, METHODOLOGY_FILE):
        if not doc_path.exists():
            continue
        orig = doc_path.read_text(encoding="utf-8")
        new_text = BIBTEX_VERSION_RE.sub(rf"\g<1>{version}\g<2>", orig)
        new_text = PLAIN_CITATION_VERSION_RE.sub(rf"\g<1>{version}\g<2>", new_text)
        if new_text != orig:
            doc_path.write_text(new_text, encoding="utf-8")
            updated.append(doc_path)
    return updated


def verify(*commands: tuple[str, ...]) -> bool:
    """Run each command from the repository root, without provider keys, stopping at the first failure."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    for c in commands:
        print("running " + " ".join(c), flush=True)
        if subprocess.run([sys.executable, *c], cwd=ROOT, env=env).returncode:
            print(f"failed: {' '.join(c)}", file=sys.stderr)
            return False
    return True


def write_doi(doi: str) -> None:
    """Point the README at the current version's archive. Zenodo mints the DOI after the release is published."""
    if not re.fullmatch(r"10\.5281/zenodo\.\d+", doi):
        sys.exit("expected a Zenodo DOI such as 10.5281/zenodo.123")
    version = ".".join(map(str, current_version()))
    text, n = ARCHIVE_DOI_RE.subn(f"To cite the exact **v{version}** archive, use [{doi}](https://doi.org/{doi})",
                                  README_FILE.read_text(encoding="utf-8"))
    if n != 1:
        sys.exit("README.md needs exactly one archive citation line")
    README_FILE.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lint", action="store_true", help="Check every commit since the last tag")
    ap.add_argument("--lint-message", metavar="FILE", help="Check one commit message file (commit-msg hook)")
    ap.add_argument("--doi", help="After release: put this version's Zenodo DOI in README.md")
    ap.add_argument("--write", action="store_true", help="Update files, rebuild, test, commit and tag (never pushes)")
    ap.add_argument("--no-tag", action="store_true", help="With --write: commit without tagging, for a release PR")
    ap.add_argument("--bump", choices=["major", "minor", "patch"], help="Override the computed bump")
    ap.add_argument("--date", default=None, help="Release date, YYYY-MM-DD (default: today, UTC)")
    ap.add_argument("--trailer", action="append", default=[], metavar="KEY: VALUE",
                    help="Trailer for the release commit (repeatable), e.g. Assisted-by: <tool/model>")
    a = ap.parse_args(argv)

    if a.lint_message:
        why = lint_message(Path(a.lint_message).read_text())
        if why:
            print(f"commit message: {why}\nSee scripts/release.py for the convention.", file=sys.stderr)
            return 1
        return 0

    if a.doi:
        write_doi(a.doi)
        return 0

    tag = last_tag()
    commits = commits_since(tag)
    bad = [c for c in commits if lint_message(c.subject)]
    if a.lint:
        for c in bad:
            print(f"{c.sha[:7]} {c.subject}", file=sys.stderr)
        print(f"{len(commits) - len(bad)}/{len(commits)} commits since {tag or 'the start'} follow the convention")
        return 1 if bad else 0

    cur = current_version()
    level = a.bump or bump_for(commits, cur[0])
    print(f"last tag {tag or '(none)'}, __version__ {'.'.join(map(str, cur))}, {len(commits)} commits since")
    for c in commits:
        lv = "major" if c.breaking else TYPES.get(c.type or "")
        print(f"  {c.sha[:7]} {(lv or '-'):5s} {c.subject}")
    if bad:
        print(f"warning: {len(bad)} commits do not follow the convention and do not count toward the bump",
              file=sys.stderr)
    if tag and tag != "v" + ".".join(map(str, cur)):
        print(f"warning: __version__ {'.'.join(map(str, cur))} does not match tag {tag}", file=sys.stderr)
    if not level:
        print("nothing to release: no feat, fix, perf, data or breaking commits (pass --bump to force)")
        return 0
    new = ".".join(map(str, next_version(cur, level)))
    print(f"bump: {level}{' (override)' if a.bump else ''} -> {new}")
    if not a.write:
        print("dry run; pass --write to update the version, rebuild, test, commit and tag")
        return 0

    if git("status", "--porcelain", "--untracked-files=no").strip():
        sys.exit("working tree has uncommitted changes to tracked files; commit or stash them first")
    date = a.date or dt.datetime.now(dt.timezone.utc).date().isoformat()
    write_changelog(new, date, release_notes(commits))
    write_version(new)
    write_citation(new, date)
    if not verify(("scripts/regenerate.py",), ("scripts/no_network.py",)):
        print("nothing committed. Fix the cause, or discard the changes with: git checkout -- .", file=sys.stderr)
        return 1
    git("add", "-u")
    git("commit", "-q", "-m", f"chore(release): v{new}", *[x for t in a.trailer for x in ("--trailer", t)])
    # This one clones the commit, so it can only run now.
    if not verify(("scripts/release_check.py",)):
        print("committed but not tagged. Fix the cause before tagging.", file=sys.stderr)
        return 1
    tag_command = f"git tag -a v{new} -m v{new}"
    if a.no_tag:
        print(f"committed v{new}. After the pull request merges, tag the merge commit: {tag_command}")
        return 0
    git("tag", "-a", f"v{new}", "-m", f"v{new}")
    print(f"committed and tagged v{new}; push with: git push --follow-tags")
    print("once Zenodo archives the release, run: python3 scripts/release.py --doi 10.5281/zenodo.<id>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
