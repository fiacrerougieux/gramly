"""The daily check that the public site matches main (scripts/check_live_site.py)."""
import unittest
import urllib.error
from unittest import mock

from scripts import check_live_site as live


def served(name):
    return (live.DOCS / name).read_bytes()


class LiveSite(unittest.TestCase):
    def check(self, *rounds):
        """Each round is a function standing in for the site; the last one repeats."""
        tries = iter(rounds)
        current = [next(tries)]

        def sleep(_):
            current[0] = next(tries, current[0])

        with mock.patch.object(live, "fetch", lambda name: current[0](name)), \
                mock.patch.object(live.time, "sleep", side_effect=sleep) as waits:
            return live.main(), waits.call_count

    def test_matching_site_passes_at_once(self):
        self.assertEqual(self.check(served), (0, 0))

    def test_a_deploy_in_progress_is_given_time(self):
        self.assertEqual(self.check(lambda name: b"old", served), (0, 1))

    def test_an_old_version_or_a_missing_page_fails(self):
        def old_version(name):
            return served(name).replace(b"0.", b"9.") if name == "estimator.js" else served(name)

        def missing(name):
            raise urllib.error.HTTPError(name, 404, "Not Found", {}, None)

        for site in (old_version, missing):
            self.assertEqual(self.check(site), (1, len(live.WAITS)))


if __name__ == "__main__":
    unittest.main()
