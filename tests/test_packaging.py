"""The wheel must carry every data file the runtime modules read (pyproject.toml only-include)."""
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ["token_carbon.py", "grid.py", "provenance.py", "router.py", "advisor.py", "report.py", "statusline.py", "usage_import.py"]


class WheelContents(unittest.TestCase):
    def setUp(self):
        cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.wheel = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
        self.included = set(self.wheel["only-include"])

    def test_runtime_modules_ship(self):
        self.assertTrue(set(RUNTIME) <= self.included, set(RUNTIME) - self.included)

    def test_data_files_read_at_run_time_ship(self):
        names = {p.name for p in (ROOT / "data").iterdir() if p.is_file()} | {"zone_codes.json"}
        used = set()
        for f in RUNTIME:
            used |= {n for n in re.findall(r"[\"']([\w.-]+\.(?:json|html))[\"']", (ROOT / f).read_text()) if n in names}
        shipped = {Path(p).name for p in self.included}
        self.assertTrue(used, "no data file references found")
        self.assertEqual(used - shipped, set())

    def test_included_paths_exist(self):
        for p in self.included:
            self.assertTrue((ROOT / p).exists(), p)

    def test_package_init_exists(self):
        for src in self.wheel.get("force-include", {}):
            self.assertTrue((ROOT / src).exists(), src)


if __name__ == "__main__":
    unittest.main()
