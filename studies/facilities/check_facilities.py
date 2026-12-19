"""Read public exports locally. Only print aggregate NABERS figures and plant name matches."""

import csv
import io
import re
import statistics
import zipfile
from collections import Counter
from datetime import datetime, date
from hashlib import file_digest
from pathlib import Path
import openpyxl

AS_OF = date(2026, 12, 19)


def stamp(p):
    with p.open("rb") as f:
        print(p.name, file_digest(f, "sha256").hexdigest(), flush=True)


def d(s):
    return datetime.strptime(s, "%d/%m/%Y").date()


def nabers(p):
    stamp(p)
    with p.open(encoding="utf-8-sig", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["BuildingType"] == "Data Centre"
            and r["RatingType"] == "Energy"
            and r["RatingScope"] == "Infrastructure"
            and d(r["CertificateValidFrom"]) <= AS_OF <= d(r["CertificateValidTo"])
        ]
    print(
        "ratings, distinct premises", len(rows), len(set(x["PremiseID"] for x in rows))
    )
    print("jurisdictions", dict(Counter(r["State"] for r in rows)))
    pue = [float(x["DataCentre_PUE"]) for x in rows if x["DataCentre_PUE"]]
    print(
        "valid, min, median, max", len(pue), min(pue), statistics.median(pue), max(pue)
    )
    print(
        "reporting years",
        dict(Counter(r["RatingPeriodEndDate"].split()[0].split("/")[2] for r in rows)),
    )
    for limit in [1.4, 1.54]:
        print("above", limit, sum(x > limit for x in pue))


def eia(path):
    stamp(path)
    with zipfile.ZipFile(path) as z:
        n = next(n for n in z.namelist() if "Schedules_2_3_4_5" in n)
        print(n)
        wb = openpyxl.load_workbook(
            io.BytesIO(z.read(n)), read_only=True, data_only=True
        )
        sheet = wb["Page 1 Generation and Fuel Data"]
        reader = sheet.iter_rows(min_row=6, values_only=True)
        header = [str(x).replace("\n", " ") for x in next(reader)]
        assert header[3:5] == ["Plant Name", "Operator Name"]
        matches = Counter()
        plants = set()
        pat = re.compile(
            r"\bx[ .-]?ai\b|x\.ai|xai|colossus|memphis|southaven|mara holdings|marathon digital|openai|open ai|abilene|crusoe|stargate|volta[ -]?(grid|energy)|m[eo]mp[h]?is|x a i|mzx|mzz|m[ao]crohard|generational power|data cent(er|re)|oracle|microsoft|amazon data|google|meta platforms|digital realty|equinix|lancium|coreweave|turbine tech",
            re.I,
        )
        for r in reader:
            k = (r[0], r[3], r[4], r[6])
            plants.add(r[0])
            if pat.search(str(r[3]) + " " + str(r[4])) or str(r[10]).startswith("5182"):
                matches[k] += 1
        print("plant IDs", len(plants), "candidate matches", len(matches))
        for k, v in matches.items():
            print(k, v)
        wb.close()


if __name__ == "__main__":
    nabers(Path("RatingRegister.csv"))
    for path in sorted(Path(".").glob("f923_*.zip")):
        eia(path)
