"""One scoring rule for the disclosure index, history, labels and procurement exports.

Scores describe the evidence a company publishes. They cannot rank emissions.
"""
from __future__ import annotations

from typing import Any

__all__ = ["CRITERIA_WEIGHTS", "TIERS", "grade_totals", "tier_for_share", "provider_scores"]

# Impact weights reflecting each criterion's leverage on per-request CO2e uncertainty:
# model_size / per_request_energy (10-30x) and location (5-15x) carry 4x; hardware (2-4x) carries 2x;
# PUE (1.1-1.3x), accounting, water/embodied and training carry 1x.
CRITERIA_WEIGHTS: dict[str, int] = {
    "location": 4,
    "pue": 1,
    "hardware": 2,
    "model_size": 4,
    "per_request_energy": 4,
    "accounting": 1,
    "water_embodied": 1,
    "training": 1,
}

# A point threshold alone cannot imply disclosure of any particular field.
TIERS = (
    ("S", "75% or more", 0.75),
    ("A", "40% to under 75%", 0.40),
    ("B", "30% to under 40%", 0.30),
    ("C", "20% to under 30%, or capped", 0.20),
    ("D", "15% to under 20%", 0.15),
    ("F", "Under 15%", 0.00),
)


def grade_totals(role: str, grades: dict[str, int | str]) -> tuple[int, int, bool]:
    """Weighted points, possible points and estimability for the criteria reviewed.

    Earlier snapshots predate the training criterion. Keep their original set
    of criteria, applying the same weights and maker cap as the current index.
    """
    if role not in ("host", "maker"):
        raise ValueError(f"Unknown disclosure role {role!r}")
    points = possible = 0
    for key, grade in grades.items():
        if role == "host" and key in ("model_size", "training"):
            if grade != "na":
                raise ValueError(f"{key} must be na for hosts")
            continue
        if type(grade) is not int or not 0 <= grade <= 3:
            raise ValueError(f"Invalid {key} grade for {role}: {grade!r}")
        points += grade * CRITERIA_WEIGHTS[key]
        possible += 3 * CRITERIA_WEIGHTS[key]
    estimable = (role == "host" or grades.get("model_size") in (2, 3)
                 or grades.get("per_request_energy") == 3)
    return points, possible, estimable


def tier_for_share(share: float, *, estimable: bool = True) -> tuple[str, str]:
    """Map a weighted share to a tier, capping makers with insufficient model evidence."""
    if not 0 <= share <= 1:
        raise ValueError(f"Invalid disclosure share {share!r}")
    code, label = next((c, text) for c, text, threshold in TIERS if share >= threshold)
    if not estimable and code in ("S", "A", "B"):
        return "C", "Capped because the maker reports neither model size nor energy through the API"
    return code, label


def provider_scores(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index current company scores by company name and the exact provider_zones key."""
    scores: dict[str, dict[str, Any]] = {}
    for name, company in data.get("providers", {}).items():
        grades = {key: company["grades"][key]["g"] for key in CRITERIA_WEIGHTS}
        points, maximum, estimable = grade_totals(company["role"], grades)
        share = points / maximum
        tier, label = tier_for_share(share, estimable=estimable)
        score = {"company": name, "tier": tier, "tier_label": label, "points": points,
                 "max_points": maximum, "share_pct": round(share * 100, 1)}
        for key in (name.lower(), company.get("zones_key", name).lower()):
            if key in scores and scores[key]["company"] != name:
                raise ValueError(f"Ambiguous disclosure provider {key!r}")
            scores[key] = score
    return scores
