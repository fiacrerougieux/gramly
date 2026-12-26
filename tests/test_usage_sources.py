import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
import report
import usage_import as ui
import usage_sources as src

FIX = json.loads(Path("fixtures/usage/sources.json").read_text())


class SourceAccounting(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = {}
        for f in FIX:
            a = f["agent"]
            path = self.root / a / f["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if "sql" in f:
                db = sqlite3.connect(path)
                db.executescript(f["sql"])
                db.close()
            elif "records" in f:
                path.write_text("\n".join(map(json.dumps, f["records"])))
            else:
                path.write_text(f.get("text") or json.dumps(f["doc"]))
            self.files.setdefault(a, []).append(path)

    def run_report(self, *args):
        out = self.root / "out"
        self.assertEqual(
            report.main(
                [
                    "--no-discovery",
                    "--no-cache",
                    "--quiet",
                    "--yes",
                    "--out",
                    str(out),
                    *map(str, args),
                ]
            ),
            0,
        )
        for suffix in ("html", "json"):
            self.assertNotIn("private-", (out / ("report." + suffix)).read_text())
        return json.loads((out / "report.json").read_text())

    def test_all_formats(self):
        for f in FIX:
            with self.subTest(f["path"]):
                st = ui.ParseStats()
                (row,) = src.parse(f["agent"], self.root / f["agent"] / f["path"], st)
                self.assertNotIn("private-", str(row))
                self.assertEqual(st.skipped, 0)
                self.assertEqual(row["at"], "2026-01-01T12:00:00+00:00")
                if f.get("excluded"):
                    self.assertEqual(row["excluded"], 120)
                else:
                    c = row["call"]
                    self.assertEqual(
                        (
                            c.tokens_prompt,
                            c.tokens_out,
                            c.tokens_cached,
                            c.tokens_cache_write,
                            c.tokens_reasoning,
                        ),
                        (100, 20, 30, f.get("write", 10), f.get("reasoning", 0)),
                    )

    def test_export_reconciliation(self):
        args = []
        for agent, files in self.files.items():
            cfg = src.SOURCES[agent]
            if "flag" in cfg:
                for path in files:
                    args += ["--" + cfg["flag"], path]
            else:
                args += ["--" + agent + "-dir", self.root / agent]
        rep = self.run_report(*args)
        self.assertEqual(rep["total"]["calls"], 10)
        self.assertEqual(rep["usage_coverage"]["excluded_tokens"], 480)
        self.assertEqual(
            rep["skipped"]["OpenTelemetry / OpenInference"]["duplicate_lines"], 1
        )
        self.assertEqual(rep["total"]["prompt"], 1000)
        self.assertEqual(rep["total"]["out"], 200)

    def test_no_aggregate_estimation(self):
        rep = self.run_report("--hermes-dir", self.root / "hermes", "--procurement")
        self.assertEqual(rep["total"]["calls"], 0)
        self.assertFalse(rep["advice"])
        self.assertEqual(rep["usage_coverage"]["excluded_tokens"], 120)
        proc = report.build_procurement_export(rep)
        self.assertFalse(proc["by_provider"])
        self.assertEqual(proc["usage_coverage"]["sources"][0]["aggregate_tokens"], 120)
        self.assertIn("120", (self.root / "out" / "procurement_coverage.csv").read_text())

    def test_cumulative_before_filter_and_missing_cache(self):
        path = self.files["copilot"][0]
        data = []
        for day, t in enumerate((50, 80, 80), 1):
            data.append(
                dict(
                    type="session.usage_checkpoint",
                    timestamp=f"2026-02-0{day}T12:00:00Z",
                    data=dict(
                        modelMetrics={
                            "gpt-5": dict(usage=dict(inputTokens=t, outputTokens=10))
                        }
                    ),
                )
            )
        path.write_text("\n".join(map(json.dumps, data)))
        rep = self.run_report(
            "--copilot-dir",
            self.root / "copilot",
            "--since",
            str(report._local_day(data[1]["timestamp"])),
        )
        self.assertEqual(rep["usage_coverage"]["excluded_tokens"], 30)
        q = self.files["qwen"][0]
        row = json.loads(q.read_text())
        del row["usageMetadata"]["cachedContentTokenCount"]
        q.write_text(json.dumps(row) + "\n{bad")
        rep = self.run_report("--qwen-dir", self.root / "qwen")
        self.assertEqual(rep["sources"][0]["missing_cache"], 1)
        self.assertEqual(rep["sources"][0]["skipped_records"], 1)

    def test_wal_snapshot_no_source_mutation(self):
        path = self.files["hermes"][0]
        with sqlite3.connect(path) as writer:
            writer.execute("pragma journal_mode=wal")
            writer.execute("update sessions set output_tokens=55")
            writer.commit()
            self.assertTrue(Path(str(path) + "-wal").exists())
            (rec,) = src.parse("hermes", path, ui.ParseStats())
            self.assertEqual(rec["excluded"], 155)
            self.assertEqual(
                writer.execute("select output_tokens from sessions").fetchone()[0], 55
            )
        writer.close()

    def test_native_response_before_duplicate_trace(self):
        path = self.root / "codex" / "a.jsonl"
        path.parent.mkdir()
        path.write_text(
            json.dumps(
                dict(
                    type="token_usage_record",
                    payload=dict(
                        model="gpt-5",
                        response_id="private-request",
                        usage=dict(input_tokens=100, output_tokens=20),
                    ),
                )
            )
        )
        rep = self.run_report(
            "--codex-dir", path.parent, "--otel-file", self.files["otel"][0]
        )
        self.assertEqual(rep["total"]["calls"], 1)
        self.assertEqual(
            rep["skipped"]["OpenTelemetry / OpenInference"]["duplicate_lines"], 1
        )

    def test_unknown_model_and_malformed_counters(self):
        path = self.files["qwen"][0]
        row = json.loads(path.read_text())
        row.pop("model")
        invalid = json.loads(json.dumps(row))
        invalid["usageMetadata"]["cachedContentTokenCount"] = 101
        path.write_text(json.dumps(invalid) + "\n" + json.dumps(row))
        rep = self.run_report("--qwen-dir", self.root / "qwen")
        self.assertEqual(rep["total"]["calls"], 0)
        self.assertEqual(rep["sources"][0]["excluded_tokens"], 120)
        self.assertEqual(rep["sources"][0]["skipped_records"], 1)
        self.assertEqual(rep["sources"][0]["aggregate_tokens"], 0)

    def test_codex_archived(self):
        for d in ("sessions", "archived_sessions"):
            folder = self.root / d
            folder.mkdir()
            (folder / "a.jsonl").write_text(
                json.dumps(
                    dict(
                        type="token_usage_record",
                        payload=dict(
                            model="gpt-5",
                            response_id="private-id",
                            usage=dict(input_tokens=100, output_tokens=20),
                        ),
                    )
                )
            )
        with (
            patch.dict("os.environ", {"CODEX_HOME": str(self.root)}),
            patch.object(ui, "_home", return_value=self.root),
        ):
            self.assertEqual(len(ui.codex_dirs()), 2)
            rep = self.run_report(
                "--codex-dir",
                self.root / "sessions",
                "--codex-dir",
                self.root / "archived_sessions",
            )
            self.assertEqual(rep["total"]["calls"], 1)
