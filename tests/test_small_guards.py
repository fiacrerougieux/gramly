"""Guards for files that must not drift: frozen predictions and the provider CSV."""
import csv
import hashlib
import io
import json
import unittest
from pathlib import Path

from scripts import build_disclosure_index as bdi

ROOT = Path(__file__).resolve().parents[1]

# These predictions were written before the readings were seen. A failure here means a file changed:
# restore it with `git checkout`. Never update a hash to make this pass.
FROZEN = {
    "data/frozen_predictions.json": "f17a34c0a4f1062acb3d4997e3f8d9d6471cfd46298248b5d203ca1a709101d1",
    "studies/server_meter/three_state_predictions.json": "9183bddfa805e2d9914999ea8480d673fbe5045a6fffad7da1f5448d43650bcd",
}


def yes(value):
    return "yes" if value else "no"


def text(value):
    return "" if value is None else str(value)


# What each CSV column must hold, by name, written separately from the code that fills the columns in order.
PROVIDER_COLUMNS = {
    "name": lambda p: p["name"],
    "confidence": lambda p: p["confidence"],
    "disclosure_company": lambda p: text(p["disclosure_company"]),
    "disclosure_tier": lambda p: text(p["disclosure_tier"]),
    "zone_count": lambda p: text(p["zone_count"]),
    "resolved_zones": lambda p: ";".join(p["resolved_zones"]),
    "grid_min_g_per_kwh": lambda p: text(p["grid_intensity_g_per_kwh"]["min"]),
    "grid_mid_g_per_kwh": lambda p: text(p["grid_intensity_g_per_kwh"]["mid"]),
    "grid_max_g_per_kwh": lambda p: text(p["grid_intensity_g_per_kwh"]["max"]),
    "pue_published": lambda p: text(p["pue_published"]),
    "pue_class": lambda p: text(p["pue_class"]),
    "pue_low": lambda p: text(p["pue_band"][0]),
    "pue_mid": lambda p: text(p["pue_band"][1]),
    "pue_high": lambda p: text(p["pue_band"][2]),
    "has_zone_pue": lambda p: yes(p["has_zone_pue"]),
    "has_btm_gas": lambda p: yes(p["has_btm_gas"]),
    "btm_zones": lambda p: ";".join(p["btm_zones"]),
    "procurement_matching": lambda p: text(p["procurement_matching"]),
    "has_zone_weights": lambda p: yes(p["has_zone_weights"]),
    "has_served_catalog": lambda p: yes(p["has_served_catalog"]),
    "grid_midpoint_weighted": lambda p: yes(p["grid_midpoint_weighted"]),
    "has_zone_dates": lambda p: yes(p["has_zone_dates"]),
}


def csv_problems(content, providers):
    """Cells that differ from the index, matched by column name."""
    header, *rows = csv.reader(io.StringIO(content))
    if sorted(header) != sorted(PROVIDER_COLUMNS):
        return [f"columns differ: {sorted(set(header) ^ set(PROVIDER_COLUMNS))}"]
    if len(rows) != len(providers):
        return [f"{len(rows)} rows for {len(providers)} providers"]
    found = []
    for cells, provider in zip(rows, providers):
        if len(cells) != len(header):
            found.append(f"{provider['name']}: {len(cells)} cells for {len(header)} columns")
            continue
        for column, cell in zip(header, cells):
            want = PROVIDER_COLUMNS[column](provider)
            if cell != want:
                found.append(f"{provider['name']}, {column}: {cell!r} should be {want!r}")
    return found


class Guards(unittest.TestCase):
    def test_frozen_predictions_have_not_changed(self):
        for name, want in FROZEN.items():
            with self.subTest(name):
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), want,
                                 f"{name} changed. Restore it. Do not update the hash.")

    def test_provider_csv_columns_hold_what_their_names_say(self):
        providers = json.loads(bdi.OUT_JSON.read_text(encoding="utf-8"))["providers"]
        content = bdi.OUT_PROVIDERS_CSV.read_text(encoding="utf-8")
        self.assertEqual(csv_problems(content, providers), [])

        header, *rows = csv.reader(io.StringIO(content))
        a, b = header.index("has_zone_pue"), header.index("has_btm_gas")
        swapped = [r[:] for r in rows]
        for r in swapped:
            r[a], r[b] = r[b], r[a]
        shifted = [r[:9] + r[10:] for r in rows]
        for broken in (swapped, shifted, rows[1:]):
            out = io.StringIO()
            csv.writer(out, lineterminator="\n").writerows([header, *broken])
            self.assertTrue(csv_problems(out.getvalue(), providers))


if __name__ == "__main__":
    unittest.main()
