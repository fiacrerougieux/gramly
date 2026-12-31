"""The wheel must carry every data file the runtime modules read (pyproject.toml only-include)."""
import ast
import importlib
import re
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = [
    "token_carbon.py", "grid.py", "provenance.py", "router.py", "advisor.py", "disclosure.py",
    "report.py", "statusline.py", "usage_import.py", "usage_sources.py", "otel.py", "mcp_server.py", "label.py",
    "bench.py",
]


class WheelContents(unittest.TestCase):
    def setUp(self):
        self.cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.wheel = self.cfg["tool"]["hatch"]["build"]["targets"]["wheel"]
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

    def test_pep561_py_typed_marker_ships(self):
        fi = self.wheel.get("force-include", {})
        self.assertEqual(fi.get("scripts/py.typed"), "py.typed")
        self.assertTrue((ROOT / "scripts" / "py.typed").is_file())
        self.assertEqual((ROOT / "scripts" / "py.typed").stat().st_size, 0)
        self.assertIn("Typing :: Typed", self.cfg["project"].get("classifiers", []))

    def test_public_all_exports_resolve(self):
        for f in RUNTIME:
            mod = importlib.import_module(Path(f).stem)
            with self.subTest(module=mod.__name__):
                all_names = getattr(mod, "__all__", None)
                self.assertIsInstance(all_names, list)
                self.assertTrue(all_names)
                missing = [n for n in all_names if not hasattr(mod, n)]
                self.assertEqual(missing, [])
        init_src = (ROOT / "scripts" / "grams_per_token_init.py").read_text(encoding="utf-8")
        tree = ast.parse(init_src)
        imported = {
            alias.asname or alias.name
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module != "__future__"
            for alias in node.names
        }
        all_node = next(
            node.value for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        )
        exported = set(ast.literal_eval(all_node))
        self.assertEqual(exported, imported)
        for core in ("__version__", "Footprint", "footprint", "footprint_from_response", "normalize_response", "offline_mode"):
            self.assertIn(core, exported)


if __name__ == "__main__":
    unittest.main()
