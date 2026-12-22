import csv
import json
import unittest

from scripts import routing_study as study


def example(provider, values):
    s = study.router.EndpointScore(
        provider,
        provider,
        None,
        zones=[dict(zone=str(i), carbonIntensity=x) for i, x in enumerate(values)],
        it_wh_low=1,
        it_wh_mid=1,
        it_wh_high=1,
        pue=1,
        pue_low=1,
        pue_high=1,
        carbon_g_mid=sum(values) / len(values) / 1000,
        task_cost_usd=0.01,
    )
    return study.candidate(s)


class RoutingStudy(unittest.TestCase):
    def test_joint_and_pairwise_disagree(self):
        cols = [[2, 2, 2, 2], [1, 3, 3, 3], [3, 1, 3, 3]]
        stats = study.metrics(cols)
        self.assertEqual(study.paired_min(cols), 0.75)
        self.assertEqual(stats[0], dict(p_best=0.5, regret_mg=0.5))
        self.assertEqual(sum(v["p_best"] for v in stats), 1)
        self.assertEqual(study.metrics([[1], [1], [1]])[0]["p_best"], 1 / 3)

    def test_exact_information_value(self):
        a = example("A", [10, 90])
        b = example("B", [40])
        # Before disclosure choose B at 40. After disclosure pay 10 or 40.
        self.assertAlmostEqual(study.location_value([a, b], a.location), 15)
        self.assertEqual(study.location_value([a, b], b.location), 0)
        self.assertEqual(study.location_value([a, a], a.location), 0)
        a.score.missing_zones = 1
        with self.assertRaises(ValueError):
            study.candidate(a.score)

    def test_shared_draws_and_seed(self):
        a = example("A", [10, 90])
        groups = {"one": [a], "two": [a]}
        draws = study.simulate(groups, 100, 42)
        self.assertEqual(draws, study.simulate(groups, 100, 42))
        self.assertEqual(draws["one"], draws["two"])
        alt = study.simulate(groups, 100, 42, independent_locations=True)
        self.assertNotEqual(alt["one"], alt["two"])
        self.assertTrue(
            any(abs(x - y) > 50 for x, y in zip(alt["one"][0], alt["two"][0]))
        )
        cols = [x[0] for x in draws.values()]
        self.assertAlmostEqual(
            study.interval(cols)["mean_mg"], study.interval(cols, True)["mean_mg"]
        )

    def test_strict_feasibility(self):
        a, b, c = [example(k, [10]) for k in "ABC"]
        a.score.latency_p50_ms = 1000
        b.score.latency_p50_ms = 1001
        c.score.task_cost_usd = None
        self.assertEqual(study.eligible([a, b, c], max_latency_ms=1000), [0])
        self.assertEqual(study.eligible([a, b, c], max_usd=0.01), [0, 1])
        self.assertEqual(study.eligible([a, b, c], max_usd=0.009), [])

    def test_audit_and_inventory(self):
        data = json.loads((study.NOTES / "results.json").read_text())
        scores, digest = study.inputs()
        self.assertEqual(digest, data["audit"])
        self.assertEqual(len(scores), 17)
        with (study.NOTES / "results.csv").open() as f:
            self.assertEqual(len(list(csv.DictReader(f))), 97)
        for m, ss in scores.items():
            row = data["models"][m]
            eps = row["endpoints"]
            self.assertAlmostEqual(sum(e["p_best"] for e in eps), 1)
            self.assertLessEqual(eps[0]["p_best"], row["sampled_pair"])
            self.assertIsNone(row["fast"])
            self.assertLessEqual(
                eps[row["budget"]]["usd"], 2 * min(e["usd"] for e in eps)
            )
            for s, e in zip(ss, eps, strict=True):
                self.assertEqual(e["tag"], s.tag)
                self.assertAlmostEqual(e["mean_mg"], 1000 * s.carbon_g_mid)
                self.assertGreaterEqual(e["regret_mg"], 0)
