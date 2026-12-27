"""One scoring rule for the disclosure index, history, labels and procurement exports.

Scores describe the evidence a company publishes. They cannot rank emissions.
"""
from __future__ import annotations

from typing import Any

__all__ = ["CRITERIA_WEIGHTS", "TIERS", "USAGE_CRITERIA", "company_grades", "grade_level", "grade_totals", "tier_for_share",
           "provider_scores", "usage_mix"]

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

# These two differ from model to model, so a maker's grade is averaged over the models people use.
# Energy per request stays a company grade: the figures published so far cover a whole product.
USAGE_CRITERIA = ("model_size", "training")
# Below this share of graded use, the average would rest on too little, so the main model stands in.
MIN_GRADED_SHARE = 0.5

# A point threshold alone cannot imply disclosure of any particular field.
TIERS = (
    ("S", "75% or more", 0.75),
    ("A", "40% to under 75%", 0.40),
    ("B", "30% to under 40%", 0.30),
    ("C", "20% to under 30%, or capped", 0.20),
    ("D", "15% to under 20%", 0.15),
    ("F", "Under 15%", 0.00),
)


def usage_mix(company: dict[str, Any]) -> list[dict[str, Any]]:
    """The graded models that set a maker's average, with weights that sum to 1.

    Empty when there is no usage data, or when under half of the listed use is graded.
    """
    used = company.get("usage", {}).get("models", [])
    graded = {company["main_model"]["name"]: company["grades"]} if used else {}
    graded |= {m["name"]: m["grades"] for m in company.get("other_models", [])}
    rows = [(m["name"], m["tokens"], graded[m["name"]]) for m in used if m["name"] in graded]
    known = sum(tokens for _, tokens, _ in rows)
    if not known or known < MIN_GRADED_SHARE * sum(m["tokens"] for m in used):
        return []
    return [{"name": name, "weight": tokens / known, "grades": {c: grades[c]["g"] for c in USAGE_CRITERIA}}
            for name, tokens, grades in rows]


def company_grades(company: dict[str, Any]) -> dict[str, int | float | str]:
    """The grades a company is scored on. A maker's model grades are averaged by use."""
    grades = {key: item["g"] for key, item in company["grades"].items()}
    mix = usage_mix(company)
    for key in USAGE_CRITERIA if mix else ():
        grades[key] = _whole(round(sum(m["weight"] * m["grades"][key] for m in mix), 2))
    return grades


def grade_level(grade: int | float) -> int:
    """The whole grade a maker's average has reached. Any published size counts as at least 1."""
    return max(1, int(grade)) if grade else 0


def _whole(value: float) -> int | float:
    """Drop the decimals of a whole number, so unweighted scores stay integers."""
    return int(value) if value == int(value) else value


def grade_totals(role: str, grades: dict[str, int | float | str]) -> tuple[int | float, int, bool]:
    """Weighted points, possible points and estimability for the criteria reviewed.

    Earlier snapshots predate the training criterion. Keep their original set
    of criteria, applying the same weights and maker cap as the current index.
    """
    if role not in ("host", "maker"):
        raise ValueError(f"Unknown disclosure role {role!r}")
    points: int | float = 0
    possible = 0
    for key, grade in grades.items():
        if role == "host" and key in ("model_size", "training"):
            if grade != "na":
                raise ValueError(f"{key} must be na for hosts")
            continue
        averaged = role == "maker" and key in USAGE_CRITERIA and type(grade) is float
        if isinstance(grade, str) or not (type(grade) is int or averaged) or not 0 <= grade <= 3:
            raise ValueError(f"Invalid {key} grade for {role}: {grade!r}")
        points += grade * CRITERIA_WEIGHTS[key]
        possible += 3 * CRITERIA_WEIGHTS[key]
    size = grades.get("model_size", 0)
    published = not isinstance(size, str) and size >= 2
    estimable = role == "host" or published or grades.get("per_request_energy") == 3
    return _whole(round(points, 1)), possible, estimable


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
        grades = company_grades({**company, "grades": {key: company["grades"][key] for key in CRITERIA_WEIGHTS}})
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
