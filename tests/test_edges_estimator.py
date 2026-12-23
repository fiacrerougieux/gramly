"""Offline regression cases for estimator fallbacks and API adapters."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import grid
import token_carbon as tc

MODEL = "deepseek/deepseek-r1"
GEN = dict(model=MODEL, native_tokens_prompt=100, native_tokens_completion=50)
PROFILE = "b200-llama2-70b-offline"


class Estimator(unittest.TestCase):
    def setUp(self):
        self.enterContext(grid.offline_mode(pinned=True))

    def test_incomplete_hardware_metadata(self):
        with patch.dict(tc.PROVIDER_HARDWARE, hardware={}):
            self.assertEqual(tc._rack_profile_for_hardware("tpu"), "tpu_pod")
            self.assertEqual(tc._rack_profile_for_hardware("gb200"), "liquid_orv3")
        self.assertEqual(tc._hw_mult("unspecified", True), (1, 1, 1))
        with self.assertRaises(ValueError):
            tc.resolve_hardware(None, MODEL, 671, 37, "invalid")
        self.assertEqual(tc.resolve_model_id(MODEL.upper()), MODEL)
        for arch, size in [("mla_moe", 75000), ("hybrid_moe", 35000)]:
            with patch.dict(tc.MODEL_ARCH, example=arch):
                self.assertEqual(tc.model_kv_bytes_per_tok("example", 500, 30), size)

    def test_architecture_proxy_requires_matching_anchor(self):
        def estimate(**kwargs):
            return tc.estimate_it_energy(
                "example",
                None,
                500,
                30,
                50,
                100,
                0,
                1,
                8,
                "default",
                False,
                hardware="h100",
                **kwargs,
            )

        with self.assertRaises(ValueError):
            estimate(batch=0)
        with self.assertRaises(ValueError):
            tc.speculative_decode_band("bad", 1, True)
        with (
            patch.dict(tc.MODEL_ARCH, example="mla_moe"),
            patch.dict(tc.INFERENCEX_POWER, {"unlisted": {}}, clear=True),
        ):
            self.assertGreater(estimate()["energy_tier"], 3)
        anchor = tc.INFERENCEX_POWER[MODEL]
        rows = [row for row in anchor["rows"] if row["gpu_family"] == "b200"]
        with (
            patch.dict(tc.MODEL_ARCH, example="mla_moe"),
            patch.dict(
                tc.INFERENCEX_POWER,
                {MODEL: {**anchor, "rows": rows}, "openai/gpt-oss-120b": {}},
                clear=True,
            ),
        ):
            result = estimate()
            self.assertEqual(result["energy_tier"], 3)
            self.assertGreater(result["it_wh_mid"], 0)

    def test_range_limits(self):
        self.assertEqual(tc._combine_log_rss(2, [(0, 2, 4)]), (0, 4))
        for speed in (None, 10):
            self.assertIsNone(tc._streamed_speed_sensitivity_j({}, speed))
        self.assertEqual(tc._interp_curve([[1, 2], [3, 4]], float("nan")), 4)
        with self.assertRaisesRegex(ValueError, "numerical range"):
            tc._server_energy(PROFILE, 1e-308, None, None)

    def test_site_defaults(self):
        with patch.dict(tc.PROVIDER_ZONES, example={"pue": 1.2}):
            self.assertEqual(
                tc.provider_pue_band("example"), ((1.17, 1.2, 1.23), "published")
            )
        spec = dict(
            f_btm=[0, 0.5], onsite_gen=[dict(zone="FR", phases=[dict(f_btm=[1, 1])])]
        )
        for zone, date in [("FR", "bad"), ("DE", "2026-01-01")]:
            self.assertEqual(tc._dated_btm_f_range(spec, zone, date), (0, 0.5))
        self.assertEqual(tc.weighted_zone_mean([], [], None), (0, False))

    def test_duplicate_resolved_zone_retains_valid_reading(self):
        empty = dict(zone="FR", carbonIntensity=None)
        live = dict(
            empty,
            carbonIntensity=45,
            lag_minutes=95,
            source="test",
            basis="direct",
            datetime=None,
        )
        with patch.object(grid, "intensity", return_value=live):
            self.assertEqual(tc.grid_intensity("FR"), live)
        with patch.object(tc, "grid_intensity", side_effect=[empty, live, empty]):
            fp = tc.footprint(dict(GEN, quantization="unknown"), zones=["FR", "DE"])
            self.assertEqual(fp.zones, [live])
            self.assertIn("95 min", str(fp.notes))
            with self.assertRaisesRegex(RuntimeError, "No grid"):
                tc.footprint(GEN, zones=["FR"])

    def test_claim_scope(self):
        band = dict(g_mid=0.1, g_low=0.05, g_high=0.2)
        self.assertIn(
            "separate",
            tc.training_line(
                dict(
                    band,
                    lifetime_tokens=[100, 200, 300],
                    tokens=10,
                    trainer="example",
                    tco2e_final_run=10,
                    scope="test",
                )
            ),
        )
        self.assertIsNone(tc.contract_line(None))
        self.assertIn(
            "FR 90%",
            tc.contract_line(dict(hourly_cfe=dict(band, cfe={"FR": 0.9}, year=2025))),
        )
        self.assertIn(
            "unverified", tc.contract_line(dict(matching="unknown", claim="unverified"))
        )


class Responses(unittest.TestCase):
    def test_sdk_fallback(self):
        class Response:
            def model_dump(self, required):
                return {}

        obj = Response()
        obj.native_tokens_prompt = 1
        gen, _ = tc.normalize_response(
            obj, model="gemini-test", created_at=1700000000000
        )
        self.assertEqual(gen["model"], "google/gemini-test")
        self.assertEqual(gen["created_at"], tc._resp_iso(1700000000))
        self.assertIsNone(tc._resp_iso("  "))

    def test_response_timestamps_and_required_model(self):
        for record in [
            dict(tokens_prompt=1),
            dict(usageMetadata=dict(promptTokenCount=2)),
            dict(usage=dict(cache_read_input_tokens=1, input_tokens="bad")),
            dict(usage=dict(prompt_tokens=1)),
        ]:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, "model"):
                    tc.normalize_response(record)
                gen, _ = tc.normalize_response(
                    record, model=MODEL, created_at="2026-01-01"
                )
                self.assertEqual(gen["created_at"], "2026-01-01T00:00:00+00:00")
        with self.assertRaisesRegex(ValueError, "schema"):
            tc.normalize_response(dict(model=MODEL, usage=dict(other=10)))


class Client(unittest.TestCase):
    def setUp(self):
        self.client = tc.CarbonOpenRouter("synthetic")
        self.enterContext(grid.offline_mode(pinned=True))
        self.err = self.enterContext(redirect_stderr(io.StringIO()))
        self.out = self.enterContext(redirect_stdout(io.StringIO()))

    def test_chat_and_stats_transport(self):
        reply = dict(id="example", choices=[dict(message=dict(content="hello"))])
        responses = [
            io.BytesIO(json.dumps(obj).encode()) for obj in (reply, dict(data=GEN))
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as send:
            response, fp = self.client.chat(MODEL, [], zones=["FR"])
        self.assertEqual(response, reply)
        self.assertEqual(fp.model, MODEL)
        self.assertEqual(
            [c.args[0].get_method() for c in send.call_args_list], ["POST", "GET"]
        )
        with patch.object(tc, "CarbonOpenRouter") as client:
            chat = client.return_value.chat
            chat.side_effect = [(reply, fp), KeyboardInterrupt()]
            self.assertEqual(
                tc.main(["hello", "--provider", "example", "--claims", "--training"]), 0
            )
            self.assertFalse(chat.call_args.kwargs["provider"]["allow_fallbacks"])
            self.assertIn("hello", self.err.getvalue())
            self.assertIn("training", self.out.getvalue())
            self.assertEqual(tc.main(["hello"]), 130)

    def test_stats_polling(self):
        missing = HTTPError("https://example.invalid", 404, "pending", {}, None)
        with (
            patch.object(tc, "_http", side_effect=[missing, {"data": GEN}, missing]),
            patch("time.sleep") as sleep,
        ):
            self.assertEqual(self.client.generation("example"), GEN)
            with self.assertRaises(HTTPError):
                self.client.generation("example", retries=1)
            sleep.assert_called_once_with(0.5)
            with self.assertRaises(RuntimeError):
                self.client.generation("example", retries=0)

    def test_preflight_and_post_payment_failure(self):
        with (
            patch.object(tc, "secret", return_value=None),
            self.assertRaises(RuntimeError),
        ):
            tc.CarbonOpenRouter()
        reply = dict(id="paid")
        with patch.object(
            tc, "_http", side_effect=[reply, OSError("stats unavailable")]
        ) as send:
            with self.assertRaises(ValueError):
                self.client.chat(MODEL, [], serving_regime="invalid")
            send.assert_not_called()
            with self.assertRaises(tc.FootprintError) as caught:
                self.client.chat(MODEL, [])
            self.assertIs(caught.exception.response, reply)
            self.assertEqual(send.call_count, 2)

    def test_invalid_profile_options(self):
        for args in [
            ["--server-profile", PROFILE, "prompt"],
            ["--server-profile", PROFILE, "--ac-w", "10"],
            ["--aggregate-tps", "1"],
        ]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                tc.main(args)
