"""Check the two research scorecards against their evidence."""
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote
from scripts import site_nav
from scripts.site_assets import versioned

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "docs/research.html").read_text()
RESEARCH = ROOT / "research"


class ResearchTests(unittest.TestCase):
    def test_shared_theme(self):
        self.assertTrue((ROOT / "docs/theme.css").is_file())
        for page in (PAGE, (ROOT / "docs/index.html").read_text()):
            self.assertIn(f'<link rel="stylesheet" href="./{versioned("theme.css")}">', page)
            self.assertNotRegex(page, r"--(?:bg|ink|rule|wine|accent)\s*:")

    def test_ranking_asset_versions(self):
        for name in ("index", "tools"):
            page = (ROOT / "docs" / f"{name}.html").read_text()
            self.assertIn(f'href="./{versioned("rankings.css")}"', page)
            if name == "index":
                self.assertIn(f'src="./{versioned("rankings.js")}"', page)

    def test_static_findings_match_the_data(self):
        for name in ("meters.css", "meters.js", "meter-runs.js"):
            self.assertIn(f'"./{versioned(name)}"', PAGE)
        runs = json.loads((ROOT / "docs/meter-runs.js").read_text().removeprefix("const meterRuns = ").rstrip(";\n"))
        hits = sum(r["gramly_default_band"][0] <= r["measured_j"] <= r["gramly_default_band"][1] for r in runs)
        self.assertIn(f"<span>{hits} of {len(runs)}</span> meter readings", PAGE)
        misses = [r["estimate"] / r["measured_j"] for r in runs]
        self.assertIn(f"ran {min(misses):.1f} to {max(misses):.1f} times", PAGE)
        self.assertIn("For 17 of 17 models", PAGE)
        self.assertEqual((PAGE.count("<i class=on></i>"), PAGE.count("<i></i>")), (0, 17))

    def test_shared_navigation(self):
        self.assertTrue((ROOT / "docs/navigation.js").is_file())
        for path in (ROOT / "docs").rglob("*.html"):
            if path.parent.name == "docs" and path.stem in {"gallery", "label", "datacenter", "calibration"}:
                continue
            page = path.read_text()
            self.assertIn(site_nav.menu(path.relative_to(ROOT / "docs").with_suffix("").as_posix(),
                                        inline=path.stem in {"disclosure-index", "calibration", "copilot"}), page)
            if path.stem in {"disclosure-index", "calibration", "copilot"}:
                for asset in ("theme.css", "navigation.js"):
                    self.assertIn((ROOT / "docs" / asset).read_text(), page)
            else:
                prefix = "../" if path.parent.name == "lab" else "./"
                self.assertIn(f'<link rel="stylesheet" href="{prefix}{versioned("theme.css")}">', page)
                self.assertIn(f'<script src="{prefix}{versioned("navigation.js")}"></script>', page)
            self.assertIn('aria-label="Gramly home">Gramly</a>', page)
            self.assertIn('hidden aria-expanded="false" aria-controls="site-links"', page)
            self.assertEqual(page.count('id="site-links"'), 1)
            nav = page.split('<nav id="site-links"', 1)[1].split("</nav>", 1)[0]
            self.assertEqual(nav.count('aria-current="page"'), 1, path)
            self.assertEqual(page.count('>Skip to '), 1, path)
            for link in re.findall('href="([^"#:]+)"', nav):
                self.assertTrue((path.parent / link).is_file(), link)
            for target in ["main-content", *re.findall('href="#([^"]+)"', nav)]:
                self.assertEqual(len(re.findall(f'id="?{target}[" >]', page)), 1, (path, target))

    def test_calculator_and_lab_redirects(self):
        page = (ROOT / "docs/calculator.html").read_text()
        self.assertEqual(page.count("<h1>"), 1)
        self.assertLess(page.index('id="tools"'), page.index('id="why"'))
        for name in ("gallery", "label", "datacenter", "calibration"):
            self.assertNotIn(name + ".html", page.split("</nav>", 1)[1])  # below the site menu
            old = ROOT / "docs" / (name + ".html")
            self.assertIn(f'"./lab/{old.name}" + location.search + location.hash', old.read_text())
            target = old.parent / "lab" / old.name
            for link in re.findall(r'(?:href|src)="(\.{1,2}/[^"?#]+)', target.read_text()):
                self.assertTrue((target.parent / link).is_file(), link)

    def test_scorecards(self):
        load = json.loads((ROOT / "reports/Load validation.json").read_text())
        rate = load["wall_rates"]["Mode + cap"]
        energy = load["wall_energy"]["Mode + cap"]
        transfer = (ROOT / "studies/kestrel/README.md").read_text()
        frozen = re.search(r"\| Frozen saturation \| ([\d.]+×) \|", transfer)[1]
        register = (RESEARCH / "protocols/README.md").read_text()
        count = re.search(r"Accepted real runs: (\d+)", register)[1]
        plan = json.loads(subprocess.check_output([
            sys.executable, "-m", "studies.server_meter.pilot", "plan",
            "studies/server_meter/example.json",
        ], cwd=ROOT))
        self.assertTrue(plan["config"]["synthetic"])
        expected = [
            (f"{rate['factor']:.3f}×", "≤1.20×"),
            (f"{energy['factor']:.3f}×", "≤1.20×"),
            (f"{energy['bias']:.3f}", "0.95–1.05"),
            (frozen, "≤1.20×"),
            (count, f"≥{len(plan['runs'])}"),
        ]
        self.assertEqual(re.findall(r"<b>(.*?)</b><span>(.*?)</span>", PAGE), expected)
        markdown = (RESEARCH / "benchmarks/README.md").read_text()
        for value, target in expected:
            self.assertIn(f"| {value} | {target} |", markdown)

    def test_navigation(self):
        self.assertIn('href="../research.html"', (ROOT / "docs/lab/gallery.html").read_text())
        self.assertNotIn("\u2014", PAGE)
        for link in re.findall('href="([^"]+)"', PAGE):
            if link.startswith("#"):
                self.assertIn(f'id="{link[1:]}"', PAGE)
            elif "/blob/main/" in link or link.startswith("./"):
                base = ROOT / "docs" if link.startswith("./") else ROOT
                path = unquote(link.split("/blob/main/")[-1].split("#")[0].split("?")[0])
                self.assertTrue((base / path).is_file(), link)
        roadmap = (RESEARCH / "ROADMAP.md").read_text()
        for project in range(1, 7):
            heading = re.search(fr"## (GR-0{project} .*)", roadmap)[1]
            for part in heading.split(" · "):
                self.assertIn(part, PAGE)
