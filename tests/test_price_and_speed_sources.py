"""Speeds stay openly licensed and reproducible; implausible list prices never get in."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import report  # noqa: E402
from scripts import update_list_prices as lp  # noqa: E402
from scripts import update_model_speeds as ms  # noqa: E402

SPEEDS = json.loads((ROOT / "data" / "model_speeds.json").read_text(encoding="utf-8"))
PRICES = json.loads((ROOT / "data" / "list_prices.json").read_text(encoding="utf-8"))


def _export(**meta) -> dict:
    rows = [{"benchmark": b, "model_slug": m, "provider_name": h, "avg_output_tokens_per_task": 1000,
             "avg_duration_per_task_ms": ms_, "total_questions": 50, "last_run_timestamp": "2026-11-20T18:00:00Z"}
            for m in ms.MODELS for h in (ms.MAKER_HOSTS[m.split("/")[0]], "Other host")
            for b, ms_ in ((ms.BENCHMARK, 20_000 if h != "Other host" else 1), ("gpqa_diamond", 5_000))]
    return {"snapshot_date": "2026-12-25", "attribution": "Source: OpenRouter", "rows": rows,
            "license": {"name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}, **meta}


class Speeds(unittest.TestCase):
    def test_file_is_openly_licensed_and_credited(self):
        self.assertIn("creativecommons.org/licenses/by/4.0", SPEEDS["_meta"]["license"])
        for key in ("attribution", "source_url", "changes"):
            self.assertIn("penRouter", SPEEDS["_meta"][key] + SPEEDS["_meta"]["attribution"])
        self.assertEqual(sorted(SPEEDS["models"]), sorted(ms.MODELS))
        self.assertNotIn("artificial analysis", json.dumps(SPEEDS).lower())
        self.assertTrue(all(10 < v["tps"] < 1000 for v in SPEEDS["models"].values()))

    def test_uses_the_airline_run_on_the_makers_own_api(self):
        self.assertEqual({v["tps"] for v in ms.build(_export())["models"].values()}, {50.0})

    def test_stops_on_a_changed_licence_or_missing_model(self):
        with self.assertRaisesRegex(ValueError, "licence changed"):
            ms.build(_export(license={"name": "Proprietary", "url": ""}))
        with self.assertRaisesRegex(ValueError, "no tau_bench"):
            ms.build(_export(rows=[]))


class Prices(unittest.TestCase):
    MODEL = {"id": "moonshotai/kimi-x", "pricing": {"prompt": "0.0000001", "completion": "0.000015"}}

    @staticmethod
    def _hosts(*rows):
        return lambda url: {"data": {"endpoints": [
            {"provider_name": h, "pricing": {"prompt": str(i / 1e6), "completion": str(o / 1e6)}} for h, i, o in rows]}}

    def test_vendored_prices_are_plausible(self):
        self.assertEqual([m for m, r in PRICES["models"].items() if lp.implausible(r)], [])

    def test_implausible_price_becomes_the_makers_own(self):
        t = lp.build([self.MODEL], get=self._hosts(("Cheap host", 0.1, 15), ("Moonshot AI", 4, 20), ("Moonshot AI", 3, 15)))
        self.assertEqual((t["models"]["moonshotai/kimi-x"]["input"], t["_meta"]["maker_priced"]), (3.0, ["moonshotai/kimi-x"]))

    def test_implausible_price_without_a_maker_price_stops(self):
        with self.assertRaisesRegex(ValueError, "check it by hand"):
            lp.build([self.MODEL], get=self._hosts(("Cheap host", 0.1, 15)))

    def test_withdrawn_models_keep_their_last_price(self):
        old = {"openai/o3": {"input": 2.0, "output": 8.0, "cache_read": 0.5, "cache_write": None}}
        t = lp.build([], old)
        self.assertEqual((t["models"], t["_meta"]["withdrawn_last_known"]), (old, ["openai/o3"]))

    def test_new_claude_models_have_a_price_and_a_size(self):
        for new, same in (("opus-5.6", "opus-5.5"), ("sonnet-5.6", "sonnet-5.5")):
            a, b = f"anthropic/claude-{new}", f"anthropic/claude-{same}"
            self.assertEqual(PRICES["models"][a], PRICES["models"][b])
            self.assertEqual(report.size_tier(a), report.size_tier(b))


if __name__ == "__main__":
    unittest.main()
