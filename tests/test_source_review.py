"""The source review tool: what needs review, whether a quote is on its page, and who decided what."""
import contextlib
import http.client
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import source_review as sr  # noqa: E402


def item(**kw):
    base = {"key": "Acme | pue", "company": "Acme", "model": None, "criterion": "pue", "grade": 1, "meaning": "fleet average",
            "url": "https://acme.test/report", "quote": "Our fleet PUE was 1.12", "note": "", "pages": {},
            "fingerprint": "aaaa"}
    return base | kw


class ItemTests(unittest.TestCase):
    def test_every_graded_criterion_is_listed_once(self):
        disc = json.loads((ROOT / sr.GRADES).read_text(encoding="utf-8"))
        items = sr.grade_items(disc)
        want = sum(g["g"] != "na" for e in disc["providers"].values()
                   for grades in [e["grades"], *(m["grades"] for m in e.get("other_models", []))] for g in grades.values())
        self.assertEqual(len(items), want)
        self.assertEqual(len({(i["key"]) for i in items.values()}), want)

    def test_fingerprint_follows_grade_quote_and_link_but_not_check_date(self):
        def one(**kw):
            g = {"g": 1, "src": "https://a.test/", "quote": "q", "checked": "2026-01-01", "note": "n"} | kw
            disc = {"_meta": {"rubric": {"pue": ["none", "fleet", "site"]}}, "providers": {"Acme": {"grades": {"pue": g}}}}
            return sr.grade_items(disc)["Acme | pue"]["fingerprint"]
        self.assertEqual(one(), one(checked="2026-02-02"))
        for change in ({"g": 2}, {"src": "https://b.test/"}, {"quote": "other"}):
            self.assertNotEqual(one(), one(**change))

    def test_api_method_changes_require_a_fresh_review(self):
        disc = json.loads((ROOT / "data/disclosure.json").read_text())
        api = disc["providers"]["GreenPT"]["grades"]["per_request_energy"]["api_evidence"]

        def fingerprint():
            return sr.grade_items(disc)["GreenPT | per_request_energy"]["fingerprint"]

        items = [sr.grade_items(disc)["GreenPT | per_request_energy"]]
        row = sr.page_rows(items, [], {})[0]
        self.assertIn(["API documentation", api["source"]], row["links"])
        self.assertIn(api["method"], row["note"])
        self.assertIn(api["source"], sr.render_markdown(items, [], {}))
        previous = fingerprint()
        api["checked"] = "2027-01-01"
        self.assertEqual(previous, fingerprint())
        api["method"] = "Different method"
        self.assertNotEqual(previous, fingerprint())

    def test_zero_grade_carries_the_pages_that_were_searched(self):
        disc = {"_meta": {"rubric": {"pue": ["nothing"]}}, "providers": {"Acme": {
            "grades": {"pue": {"g": 0, "note": "none found"}},
            "reviews": [{"criteria": ["pue"], "sources": {"Report": "https://a.test/r"}}]}}}
        self.assertEqual(sr.grade_items(disc)["Acme | pue"]["pages"], {"Report": "https://a.test/r"})

    def test_labels_with_their_own_source_are_listed(self):
        doc = {"hosts": {"Acme": {"facts": {
            "water": {"value": "site", "src": "https://a.test/w", "quote": "WUE 0.1"},
            "pue": {"value": "site", "grade": "pue"}, "power": {"value": "not_found"}}}}}
        items = sr.fact_items(doc)
        self.assertEqual(list(items), ["Acme | label | water"])
        item = items["Acme | label | water"]
        self.assertEqual(sr.title(item), "Acme, water label: By site or region")
        self.assertIn("By site or region", sr.question(item))
        before = item["fingerprint"]
        doc["hosts"]["Acme"]["facts"]["water"]["quote"] = "WUE 0.2"
        self.assertNotEqual(sr.fact_items(doc)["Acme | label | water"]["fingerprint"], before)

    def test_a_file_missing_from_a_commit_is_empty(self):
        self.assertEqual(sr.at_commit("HEAD", "data/no-such-file.json"), {})

    def test_saved_decisions_are_well_formed(self):
        for d in sr.load_decisions()["decisions"]:
            self.assertIn(d["verdict"], sr.VERDICTS)
            self.assertTrue(d["reviewer"].strip() and d["key"] and d["fingerprint"] and d["date"])


class QuoteTests(unittest.TestCase):
    def test_layout_differences_do_not_hide_a_quote(self):
        self.assertEqual(sr.look_for("fleet-wide PUE of “1.12”", ["Our fleet\u2011wide\nPUE  of \"1.12\" in 2025"])["result"], "found")

    def test_changed_number_is_not_found(self):
        self.assertEqual(sr.look_for("PUE of 1.12", ["PUE of 1.21"])["result"], "missing")

    def test_ellipsis_and_table_bars_split_a_quote(self):
        page = ["Houston, TX\n us-southcentral1-a. We ran it. It was long. Then it ended."]
        self.assertEqual(sr.look_for("Houston, TX | us-southcentral1-a", page)["result"], "found")
        self.assertEqual(sr.look_for("We ran it … Then it ended", page)["result"], "found")
        self.assertEqual(sr.look_for("We ran it … never written", page)["result"], "partial")

    def test_pdf_page_number_and_link(self):
        got = sr.look_for("PUE was 1.12", ["cover", "PUE was 1.12"])
        self.assertEqual(got, {"result": "found", "page": 2})
        self.assertEqual(sr.open_link("https://a.test/r.pdf", "PUE was 1.12", 2), "https://a.test/r.pdf#page=2")

    def test_web_link_opens_at_the_quote(self):
        self.assertEqual(sr.open_link("https://a.test/p", "low-carbon power"), "https://a.test/p#:~:text=low%2Dcarbon%20power")
        self.assertIn("#top:~:text=", sr.open_link("https://a.test/p#top", "power"))
        self.assertEqual(sr.open_link("https://a.test/p"), "https://a.test/p")

    def test_table_read_in_another_order(self):
        pages = ["cover", "Subject PUE WUE Reported value 1.08 0.14"]
        self.assertEqual(sr.look_for("PUE Reported 1.08", pages), {"result": "table", "page": 2})
        self.assertEqual(sr.look_for("PUE Reported 1.09", pages)["result"], "missing")

    def test_page_filled_in_by_scripts_is_not_called_missing(self):
        short, full = b"<p>Menu</p>", b"<p>" + b"other words " * 200 + b"</p>"
        self.assertEqual(sr.check_quotes([item()], lambda u: ("text/html", short))["aaaa"]["result"], "unread")
        self.assertEqual(sr.check_quotes([item()], lambda u: ("text/html", full))["aaaa"]["result"], "missing")

    def test_recently_found_quotes_are_not_fetched_again(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(sr, "CHECKS", Path(tmp) / "c.json"), \
                mock.patch.object(sr, "items_since", return_value=[item(), item(fingerprint="old"), item(fingerprint="gone")]), \
                mock.patch.object(sr, "check_quotes", return_value={}) as check, contextlib.redirect_stdout(io.StringIO()):
            today = sr.dt.date.today().isoformat()
            sr.CHECKS.write_text(json.dumps({"aaaa": {"result": "found", "checked": today},
                                             "old": {"result": "found", "checked": "2020-01-01"},
                                             "gone": {"result": "missing", "checked": today}}))
            sr.main(["check"])
            self.assertEqual([i["fingerprint"] for i in check.call_args[0][0]], ["old", "gone"])
            sr.main(["check", "--again"])
            self.assertEqual(len(check.call_args[0][0]), 3)

    def test_unopened_and_unreadable_pages_are_not_called_missing(self):
        a, b = item(), item(key="B | pue", fingerprint="bbbb", url="https://b.test/")
        got = sr.check_quotes([a, b], lambda u: ("", b"") if "acme" in u else ("text/html", b"<script>x</script>"))
        self.assertEqual((got["aaaa"]["result"], got["bbbb"]["result"]), ("unopened", "unread"))

    def test_only_web_addresses_are_fetched(self):
        with mock.patch("urllib.request.urlopen") as opened:
            self.assertEqual(sr.fetch("file:///etc/passwd"), ("", b""))
        opened.assert_not_called()


class DecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "reviews.json"

    def saved(self):
        return sr.load_decisions(self.path)["decisions"]

    def test_changed_source_makes_a_decision_out_of_date(self):
        sr.save_decision(item(), "supports", "Ann", path=self.path)
        self.assertTrue(sr.done(item(), self.saved()))
        later = item(fingerprint="cccc")
        self.assertFalse(sr.done(later, self.saved()))
        self.assertTrue(sr.out_of_date(later, self.saved()))

    def test_moved_grade_needs_two_different_people(self):
        up = item(was=0, new=False)
        sr.save_decision(up, "supports", "Ann", path=self.path)
        sr.save_decision(up, "supports", "ann", path=self.path)
        self.assertEqual(len(self.saved()), 1)
        self.assertFalse(sr.done(up, self.saved()))
        sr.save_decision(up, "supports", "Ben", path=self.path)
        self.assertTrue(sr.done(up, self.saved()))

    def test_disagreement_stays_open(self):
        sr.save_decision(item(), "supports", "Ann", path=self.path)
        sr.save_decision(item(), "does_not_support", "Ben", path=self.path)
        self.assertFalse(sr.done(item(), self.saved()))

    def test_markdown_escapes_page_text(self):
        text = sr.render_markdown([item(quote="@team <img src=x> [x](http://e.test)")], [], {})
        for bad in ("@team", "<img", "[x](http"):
            self.assertNotIn(bad, text)
        self.assertIn("1 of 1 left", text)
        self.assertIn("No sources to review", sr.render_markdown([], [], {}))

    def test_server_saves_only_requests_from_its_own_page(self):
        server, url = sr.make_server([item(quote="</script><script>alert(1)</script>")], "Ann", {}, path=self.path)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port, token = server.server_port, url.split("t=")[1]
        origin = f"http://127.0.0.1:{port}"

        def call(method, path, body=None, **headers):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            conn.request(method, path, body, {k.replace("_", "-"): v for k, v in headers.items()})
            r = conn.getresponse()
            out = r.status, r.read().decode()
            conn.close()
            return out

        good = json.dumps({"n": 0, "verdict": "supports", "note": "p. 4"})
        self.assertEqual(call("GET", "/")[0], 403)
        self.assertEqual(call("GET", f"/?t={token}", Host="evil.test")[0], 403)
        status, page = call("GET", f"/?t={token}")
        self.assertEqual(status, 200)
        self.assertNotIn("</script><script>alert", page)
        self.assertEqual(call("POST", "/decide", good, X_Token=token, Origin="http://evil.test")[0], 403)
        self.assertEqual(call("POST", "/decide", good, X_Token="wrong", Origin=origin)[0], 403)
        for bad in ("{", "[]", '{"n":-1,"verdict":"supports"}', '{"n":0,"verdict":"yes"}'):
            self.assertEqual(call("POST", "/decide", bad, X_Token=token, Origin=origin)[0], 400)
        self.assertEqual(self.saved(), [])
        self.assertEqual(call("POST", "/decide", good, X_Token=token, Origin=origin)[0], 200)
        self.assertEqual([(d["reviewer"], d["verdict"], d["note"]) for d in self.saved()], [("Ann", "supports", "p. 4")])

    def test_serve_needs_a_reviewer(self):
        with mock.patch.object(sr, "items_since", return_value=[]), contextlib.redirect_stderr(io.StringIO()), \
                self.assertRaises(SystemExit):
            sr.main(["serve"])


if __name__ == "__main__":
    unittest.main()
