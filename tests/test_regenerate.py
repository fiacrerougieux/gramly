"""The one command that rebuilds stale generated files (scripts/regenerate.py)."""
import unittest
from pathlib import Path
from unittest import mock

from scripts import regenerate

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class Steps(unittest.TestCase):
    def test_every_script_with_a_check_is_listed(self):
        """A new generator must be added here, or it goes stale without anyone noticing."""
        checked = {p.stem for p in SCRIPTS.glob("*.py")
                   if "argparse" in (text := p.read_text(encoding="utf-8")) and '"--check"' in text
                   or '"check"' in text and "add_argument" in text}
        listed = [s.script for s in regenerate.STEPS]
        self.assertEqual(len(listed), len(set(listed)))
        missing = checked - set(listed) - set(regenerate.EXCLUDED) - {"regenerate", "source_review"}
        self.assertEqual(missing, set())
        for name in listed:
            self.assertTrue((SCRIPTS / f"{name}.py").exists(), name)

    def test_order_follows_what_reads_what(self):
        order = [s.script for s in regenerate.STEPS]
        for first, then in (("pareto_study", "sync_web_constants"), ("scorecard", "sync_web_constants"),
                            ("build_comparison", "validate_hybrid"), ("validate_hybrid", "validate_load"),
                            ("validate_load", "sparse_decision"), ("audit_router_baselines", "headline_results"),
                            ("headline_results", "build_disclosure_index"),
                            ("build_disclosure_index", "build_reporting"),
                            ("validate_light_load", "build_reporting")):
            self.assertLess(order.index(first), order.index(then), (first, then))


class Run(unittest.TestCase):
    def test_the_audit_is_stale_when_only_its_source_hashes_moved(self):
        audit = next(s for s in regenerate.STEPS if s.script == "audit_router_baselines")
        for err, ok in ((f"Reproduced; {audit.stale_if}: grid.py", False), ("Reproduced", True)):
            done = mock.Mock(returncode=0, stdout="", stderr=err)
            with mock.patch.object(regenerate.subprocess, "run", return_value=done) as call, \
                    mock.patch.dict("os.environ", {"OPENAI_API_KEY": "k"}):
                self.assertEqual(regenerate.run(audit, audit.check), (ok, err))
            self.assertNotIn("OPENAI_API_KEY", call.call_args.kwargs["env"])


class Loop(unittest.TestCase):
    A, B, SLOW = (regenerate.Step(n, slow=n == "slow") for n in ("a", "b", "slow"))

    def run_with(self, stale, writes):
        """`writes` maps a script to a function that changes the set of stale scripts."""
        log = []

        def run(step, flags):
            log.append((step.script, flags[0]))
            if flags == step.write:
                writes[step.script](stale)
                return True, ""
            return step.script not in stale, "why"

        with mock.patch.object(regenerate, "run", run):
            return regenerate.regenerate([self.SLOW, self.A, self.B]), [n for n, f in log if f == "--write"]

    def test_only_stale_files_are_written(self):
        bad, wrote = self.run_with({"b"}, {"b": lambda s: s.discard("b")})
        self.assertEqual((bad, wrote), ([], ["b"]))

    def test_a_file_made_stale_by_an_earlier_write_is_rebuilt(self):
        def write_a(stale):
            stale.discard("a")
            stale.add("b")

        bad, wrote = self.run_with({"a"}, {"a": write_a, "b": lambda s: s.discard("b")})
        self.assertEqual((bad, wrote), ([], ["a", "b"]))

    def test_a_generator_that_never_settles_is_reported(self):
        bad, wrote = self.run_with({"a"}, {"a": lambda s: None})
        self.assertEqual(([(s.script, why) for s, why in bad], wrote), ([("a", "why")], ["a", "a"]))


if __name__ == "__main__":
    unittest.main()
