"""Free grid carbon intensity, rebuilt from public grid-operator data.

Method:
    intensity = sum(generation_by_fuel * emission_factor) / sum(generation)

Backends, tried in order for a zone:
    1. Electricity Maps API      if a paid key exists (env ELECTRICITYMAPS_API_KEY or keychain; consumption-based, flow-traced)
    2. UK NESO Carbon Intensity  GB, 30-min, no key (consumption-based, incl. imports; converted to lifecycle when requested)
    3. ENTSO-E Transparency      Europe, mostly 15-min, free token (production-based)
    4. EIA Open Data             US + some CA/MX, hourly, free key (production-based)
    5. Open Electricity          Australia (NEM regions + WEM), 5-min, free key, CC BY-NC 4.0 (production-based)
Returns None if nothing works; the caller decides on a fallback.

Offline mode (env GPT_OFFLINE=1, or `with offline_mode():`) skips every backend and the region-map
download: intensity() returns None and data_centers() reads only the local cache, so callers fall back
to the annual table with no network request and no timeout. `offline_mode(pinned=True)` also ignores
that cache, so cloud regions resolve through REGION_FALLBACK and a replay reads only files in the
repository: the result is then the same on every machine.

Accounting note: ENTSO-E, EIA and Open Electricity backends are production-based (no cross-border flow
tracing), whereas Electricity Maps and UK NESO are consumption-based (including imports).
All backends respect the requested `basis` ("lifecycle" default, or "direct").
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import http.client
import json
import os
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "is_offline",
    "is_pinned",
    "offline_mode",
    "secret",
    "intensity",
    "data_centers",
    "resolve_zone",
]

HERE = Path(__file__).parent
CACHE = Path(os.environ.get("GRAMS_PER_TOKEN_CACHE", Path.home() / ".cache" / "grams-per-token"))

# Emission factors, gCO2e/kWh. Values as listed in electricitymaps-contrib
# config/defaults.yaml (fetched 2026-11-03); original sources are IPCC 2014
# (most fuels), UK POST 2014 (oil lifecycle), BEIS 2021 / EIA 2020 (direct).
FACTORS = {
    "lifecycle": {"biomass": 230, "coal": 820, "gas": 490, "geothermal": 38, "hydro": 24,
                  "nuclear": 12, "oil": 650, "solar": 45, "wind": 11, "unknown": 700,
                  "storage": 358.44},   # storage discharge: 2025 EM global mean
    "direct": {"biomass": 0, "coal": 760, "gas": 370, "geothermal": 0, "hydro": 0,
               "nuclear": 0, "oil": 406, "solar": 0, "wind": 0, "unknown": 575,
               "storage": 297.68},
}

ENTSOE_PSR = {  # ENTSO-E production type codes -> fuel
    "B01": "biomass", "B17": "biomass", "B02": "coal", "B05": "coal", "B07": "coal", "B08": "coal",
    "B03": "gas", "B04": "gas", "B06": "oil", "B09": "geothermal", "B11": "hydro", "B12": "hydro",
    "B14": "nuclear", "B16": "solar", "B18": "wind", "B19": "wind",
    "B13": "unknown", "B15": "biomass", "B20": "unknown", "B10": "storage", "B25": "storage",
}
EIA_FUEL = {"BM": "biomass", "COL": "coal", "NG": "gas", "GEO": "geothermal", "WAT": "hydro",
            "NUC": "nuclear", "OIL": "oil", "SUN": "solar", "WND": "wind", "OTH": "unknown",
            "BAT": "storage", "PS": "storage", "OES": "storage", "UES": "storage", "SNB": "solar", "WNB": "wind"}

# Open Electricity fueltech codes -> fuel, by prefix. Loads (pumps, battery charging) are skipped.
OE_SKIP = ("pumps", "battery_charging", "battery_charge")
OE_PREFIX = (("battery_discharging", "storage"), ("battery", "storage"), ("coal", "coal"), ("gas", "gas"),
             ("wind", "wind"), ("solar", "solar"), ("hydro", "hydro"), ("bioenergy", "biomass"),
             ("distillate", "oil"), ("nuclear", "nuclear"))
OE_TZ = {"NEM": timezone(timedelta(hours=10)), "WEM": timezone(timedelta(hours=8))}  # network time, no DST

_CODES = json.loads((HERE / "zone_codes.json").read_text())
_mem: dict[tuple, tuple[float, dict]] = {}   # key -> (stored monotonic time, record)
LIVE_TTL_S = 300.0   # a live reading is reused for at most 5 minutes

_OFFLINE: contextvars.ContextVar[bool | None] = contextvars.ContextVar("grams_per_token_offline", default=None)
_PINNED: contextvars.ContextVar[bool] = contextvars.ContextVar("grams_per_token_pinned", default=False)
_DC_RETRY_S = 900.0   # after a failed region-map download, wait this long before trying again
_dc_failed_at: float | None = None


def is_offline() -> bool:
    """True inside offline_mode(True), or when GPT_OFFLINE is set to 1/true/yes and no override is active."""
    v = _OFFLINE.get()
    if v is not None:
        return v
    return os.environ.get("GPT_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def is_pinned() -> bool:
    """True inside offline_mode(pinned=True): only files in the repository are read."""
    return _PINNED.get() and is_offline()


@contextlib.contextmanager
def offline_mode(on: bool = True, *, pinned: bool = False) -> Iterator[None]:
    """Within the block, no grid lookup or region-map download touches the network (on=False forces online).

    pinned=True also ignores the machine-local region map, for replays that must not depend on the
    machine they run on.
    """
    tok = _OFFLINE.set(on)
    ptok = _PINNED.set(pinned)
    try:
        yield
    finally:
        _PINNED.reset(ptok)
        _OFFLINE.reset(tok)


@functools.lru_cache(maxsize=None)
def secret(service: str, *envs: str) -> str | None:
    """First set env var in `envs`, else macOS keychain item `service` (cached per process)."""
    env_val = next((os.environ[e] for e in envs if os.environ.get(e)), None)
    if env_val:
        return env_val
    try:
        r = subprocess.run(["security", "find-generic-password", "-s", service, "-w"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def _get(url: str, headers: dict | None = None, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "grams-per-token/0.1", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _parse_at(at: str | datetime | None) -> datetime:
    if at is None:
        return datetime.now(timezone.utc)
    dt = at if isinstance(at, datetime) else datetime.fromisoformat(at.replace("Z", "+00:00"))
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _mix_to_intensity(mix: dict[str, float], basis: str) -> float | None:
    mix = {k: v for k, v in mix.items() if v and v > 0}   # drop storage charging / negatives
    total = sum(mix.values())
    if total <= 0:
        return None
    f = FACTORS[basis]
    return sum(v * f[k] for k, v in mix.items()) / total


# Fossil plants in each US balancing area against the world-average factors above: EPA's measured 2023 CO2e over the
# 2023 fuel mix times our direct factors (eGRID2023 Rev 2, sheet BA23). The mix is the one EIA's hourly readings add up
# to, where they agree with EPA within 10% on fossil and total generation, and EPA's own elsewhere.
# Areas with under 5% fossil power, or a ratio outside 0.9 to 1.6 (heat and power plants skew it), stay at 1.
# scripts/hourly_grid.py --import computes this table and the next one, and stops if they have changed.
EIA_FOSSIL_SCALE = {
    "US-CAL-BANC": 1.095, "US-CAL-CISO": 1.074, "US-CAL-IID": 1.581, "US-CAL-LDWP": 1.313, "US-CAL-TIDC": 1.256,
    "US-CAR-CPLE": 1.146, "US-CAR-DUK": 0.993, "US-CAR-SC": 1.322, "US-CAR-SCEG": 1.207, "US-CENT-SPA": 1.421,
    "US-CENT-SWPP": 1.285, "US-FLA-FMPP": 1.197, "US-FLA-FPC": 1.156, "US-FLA-FPL": 1.082, "US-FLA-JEA": 1.027,
    "US-FLA-SEC": 1.137, "US-FLA-TAL": 1.074, "US-FLA-TEC": 1.013, "US-MIDA-PJM": 1.174, "US-MIDW-AECI": 1.199,
    "US-MIDW-LGEE": 1.265, "US-MIDW-MISO": 1.236, "US-NE-ISNE": 1.111, "US-NW-AVA": 1.324, "US-NW-AVRN": 1.139,
    "US-NW-BPAT": 1.206, "US-NW-GRID": 1.079, "US-NW-IPCO": 1.2, "US-NW-NEVP": 1.159, "US-NW-NWMT": 1.523,
    "US-NW-PACE": 1.432, "US-NW-PACW": 1.08, "US-NW-PGE": 1.306, "US-NW-PSCO": 1.353, "US-NW-PSEI": 1.055,
    "US-NW-WACM": 1.448, "US-NY-NYIS": 1.098, "US-SE-SOCO": 1.195, "US-SW-AZPS": 1.248, "US-SW-DEAA": 1.071,
    "US-SW-EPE": 1.371, "US-SW-GRIF": 1.057, "US-SW-HGMA": 1.022, "US-SW-PNM": 1.199, "US-SW-SRP": 1.205,
    "US-SW-TEPC": 1.337, "US-SW-WALC": 1.238, "US-TEN-TVA": 1.272, "US-TEX-ERCO": 1.184,
}


# What EIA's "Other" is in each area: (biomass, geothermal) shares in EPA's 2023 figures. The rest is unidentified.
# In EIA_OTHER_STORAGE areas it falls below zero as often as it rises above, so it is batteries charging and discharging.
EIA_OTHER_STORAGE = {"US-CAL-CISO"}
EIA_OTHER: dict[str, tuple[float, float]] = {
    "US-CAL-BANC": (1.0, 0.0), "US-CAL-IID": (0.05, 0.95), "US-CAL-LDWP": (0.11, 0.0), "US-CAR-CPLE": (0.84, 0.0),
    "US-CAR-DUK": (1.0, 0.0), "US-CAR-SC": (0.95, 0.0), "US-CAR-SCEG": (1.0, 0.0), "US-CENT-SWPP": (0.67, 0.0),
    "US-FLA-FMPP": (1.0, 0.0), "US-FLA-FPC": (0.57, 0.0), "US-FLA-FPL": (0.57, 0.0), "US-FLA-GVL": (1.0, 0.0),
    "US-FLA-JEA": (1.0, 0.0), "US-FLA-SEC": (1.0, 0.0), "US-FLA-TEC": (0.13, 0.0), "US-MIDA-PJM": (0.64, 0.0),
    "US-MIDW-AECI": (1.0, 0.0), "US-MIDW-MISO": (0.52, 0.0), "US-NE-ISNE": (0.72, 0.0), "US-NW-AVA": (0.92, 0.0),
    "US-NW-BPAT": (0.92, 0.08), "US-NW-IPCO": (0.25, 0.54), "US-NW-NEVP": (0.01, 0.99), "US-NW-PACE": (0.11, 0.42),
    "US-NW-PACW": (1.0, 0.0), "US-NW-PGE": (0.6, 0.0), "US-NW-PSCO": (1.0, 0.0), "US-NW-PSEI": (0.44, 0.0),
    "US-NW-SCL": (1.0, 0.0), "US-NW-TPWR": (1.0, 0.0), "US-NY-NYIS": (0.62, 0.0), "US-SE-SEPA": (1.0, 0.0),
    "US-SE-SOCO": (1.0, 0.0), "US-SW-AZPS": (1.0, 0.0), "US-SW-EPE": (1.0, 0.0), "US-SW-PNM": (0.33, 0.67),
    "US-TEN-TVA": (1.0, 0.0), "US-TEX-ERCO": (0.2, 0.0),
}


def _eia_intensity(mix: dict[str, float], zone: str, basis: str) -> float | None:
    """Like _mix_to_intensity, with this area's own fossil plants and its own kinds of "Other" power."""
    other = max(0.0, mix.get("unknown") or 0.0)
    biomass, geothermal = EIA_OTHER.get(zone, (0.0, 0.0))
    storage = 1.0 if zone in EIA_OTHER_STORAGE else 0.0
    mix = {**mix, "unknown": other * (1 - biomass - geothermal - storage)}
    for kind, share in (("biomass", biomass), ("geothermal", geothermal), ("storage", storage)):
        mix[kind] = max(0.0, mix.get(kind) or 0.0) + other * share
    ci = _mix_to_intensity(mix, basis)
    total = sum(v for v in mix.values() if v and v > 0)
    if ci is None:
        return None
    fossil = sum(max(0.0, mix.get(k) or 0.0) * FACTORS[basis][k] for k in ("coal", "gas", "oil", "unknown")) / total
    return ci + fossil * (EIA_FOSSIL_SCALE.get(zone, 1.0) - 1)


# --- backends ---------------------------------------------------------------
def _electricitymaps(zone: str, at: datetime, live: bool, basis: str = "lifecycle") -> dict | None:
    key = secret("electricitymaps-api-key", "ELECTRICITYMAPS_API_KEY")
    if not key:
        return None
    q = {"zone": zone, "temporalGranularity": "15_minutes", "emissionFactorType": basis}
    path = "latest" if live else "past"
    if not live:
        q["datetime"] = at.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        d = json.loads(_get(f"https://api.electricitymap.org/v3/carbon-intensity/{path}?"
                            + urllib.parse.urlencode(q), {"auth-token": key}, 20))
    except urllib.error.HTTPError:
        return None
    return {"carbonIntensity": d.get("carbonIntensity"), "datetime": d.get("datetime"),
            "basis": d.get("emissionFactorType", basis), "accounting": "consumption",
            "source": "electricitymaps", "resolution": "15min"}


def _uk(zone: str, at: datetime, live: bool, basis: str = "lifecycle") -> dict | None:
    if zone != "GB":
        return None
    url = "https://api.carbonintensity.org.uk/intensity"
    if not live:
        url += "/" + at.strftime("%Y-%m-%dT%H:%MZ")
    data = json.loads(_get(url, {"Accept": "application/json"})).get("data") or []
    if not data:
        return None
    d = data[0]
    raw = d["intensity"]["actual"] if d["intensity"].get("actual") is not None else d["intensity"]["forecast"]
    if raw is None:
        return None
    if basis == "lifecycle":
        # NESO reports combustion only (plus imports). This line fits NESO's own generation mix with the lifecycle
        # factors above, over 7,475 half hours from 13 days of each month of 2025. Their average goes from 142 to 190.
        val = round(float(raw) * 1.22 + 17.5, 1)
        basis_lbl = "lifecycle (NESO operational converted)"
    else:
        val = float(raw)
        basis_lbl = "direct (NESO operational, incl. imports)"
    return {"carbonIntensity": val, "operationalIntensity": raw, "datetime": d["from"],
            "basis": basis_lbl, "accounting": "consumption",
            "source": "uk-carbon-intensity" + ("" if d["intensity"].get("actual") is not None else " (forecast)"),
            "resolution": "30min"}


def _entsoe(zone: str, at: datetime, live: bool, basis: str) -> dict | None:
    eic = _CODES["entsoe"].get(zone)
    token = secret("entsoe-api-key", "ENTSOE_API_KEY", "ENTSOE_TOKEN")
    if not eic or not token:
        return None
    start = (at - timedelta(hours=3)).strftime("%Y%m%d%H00")
    end = (at + timedelta(hours=1)).strftime("%Y%m%d%H00")
    q = {"securityToken": token, "documentType": "A75", "processType": "A16",
         "in_Domain": eic, "periodStart": start, "periodEnd": end}
    try:
        root = ET.fromstring(_get("https://web-api.tp.entsoe.eu/api?" + urllib.parse.urlencode(q), timeout=60))
    except urllib.error.HTTPError:
        return None
    ns = {"n": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    p = "n:" if ns else ""
    by_time: dict[datetime, dict[str, float]] = {}
    intervals: list[tuple[datetime, datetime, str, float]] = []
    res_seen: set[str] = set()
    for ts in root.iter(f"{{{ns['n']}}}TimeSeries" if ns else "TimeSeries"):
        if ts.find(f"{p}outBiddingZone_Domain.mRID", ns) is not None:
            continue  # consumption series (e.g. pumped-storage charging)
        curve_el = ts.find(f"{p}curveType", ns)
        curve_type = curve_el.text if curve_el is not None else "A01"
        psr = ts.find(f"{p}MktPSRType/{p}psrType", ns)
        psr_code = psr.text if psr is not None and psr.text is not None else ""
        fuel = ENTSOE_PSR.get(psr_code, "unknown")
        for period in ts.findall(f"{p}Period", ns):
            t0_el = period.find(f"{p}timeInterval/{p}start", ns)
            res_el = period.find(f"{p}resolution", ns)
            if t0_el is None or not t0_el.text or res_el is None or not res_el.text:
                continue
            t0 = _parse_at(t0_el.text)
            t_end_el = period.find(f"{p}timeInterval/{p}end", ns)
            t_end = _parse_at(t_end_el.text) if t_end_el is not None and t_end_el.text else at + timedelta(hours=1)
            res = res_el.text  # PT15M / PT30M / PT60M
            res_seen.add(res)
            step = timedelta(minutes=int(res[2:-1]) * (60 if res.endswith("H") else 1))
            pts: list[tuple[int, float]] = []
            for pt in period.findall(f"{p}Point", ns):
                pos_el = pt.find(f"{p}position", ns)
                qty_el = pt.find(f"{p}quantity", ns)
                if pos_el is None or not pos_el.text or qty_el is None or not qty_el.text:
                    continue
                pts.append((int(pos_el.text), float(qty_el.text)))
            pts.sort()
            if curve_type == "A03" and pts:
                n_slots = max(pts[-1][0], int((t_end - t0) // step))
                expanded = []
                for idx, (pos, qty) in enumerate(pts):
                    next_pos = pts[idx + 1][0] if idx + 1 < len(pts) else n_slots + 1
                    for slot in range(pos, next_pos):
                        expanded.append((slot, qty))
                pts = expanded
            for pos, qty in pts:
                t = t0 + step * (pos - 1)
                # Select the interval containing the query for each series. An
                # hourly series remains active across all four quarter hours.
                if t <= at:
                    mix = by_time.setdefault(t, {})
                    mix[fuel] = mix.get(fuel, 0) + qty
                    intervals.append((t, min(t + step, t_end), fuel, qty))
    if not by_time:
        return None
    # Project onto actual start times, preserving hourly timestamps when
    # no finer series is present. Do not carry values past interval ends.
    if len(res_seen) > 1:
        for iv_start, iv_end, fuel, qty in intervals:
            for stamp, mix in by_time.items():
                if iv_start < stamp < iv_end:
                    mix[fuel] = mix.get(fuel, 0) + qty
    # newest interval that has most fuels reported (latest one is often partial)
    width = max(len(m) for m in by_time.values())
    t = max(k for k, m in by_time.items() if len(m) >= width - 1)
    ci = _mix_to_intensity(by_time[t], basis)
    return None if ci is None else {"carbonIntensity": round(ci, 1), "datetime": t.isoformat(), "basis": basis,
                   "accounting": "production", "source": "entso-e",
                   "resolution": "/".join(sorted(res_seen)), "mix_mw": by_time[t]}


def _eia(zone: str, at: datetime, live: bool, basis: str) -> dict | None:
    ba = _CODES["eia"].get(zone)
    key = secret("eia-api-key", "EIA_API_KEY", "EIA_KEY")
    if not ba or not key:
        return None
    q = [("api_key", key), ("frequency", "hourly"), ("data[0]", "value"),
         ("facets[respondent][]", ba), ("sort[0][column]", "period"), ("sort[0][direction]", "desc"),
         ("end", at.strftime("%Y-%m-%dT%H")), ("start", (at - timedelta(hours=48)).strftime("%Y-%m-%dT%H")),
         ("length", "1000")]
    try:
        rows = json.loads(_get("https://api.eia.gov/v2/electricity/rto/fuel-type-data/data/?"
                               + urllib.parse.urlencode(q)))["response"]["data"]
    except (urllib.error.HTTPError, KeyError):
        return None
    by_hour: dict[str, dict[str, float]] = {}
    for r in rows:
        if r.get("value") is None:
            continue
        fuel = EIA_FUEL.get(r["fueltype"], "unknown")
        m = by_hour.setdefault(r["period"], {})
        m[fuel] = m.get(fuel, 0) + max(0.0, float(r["value"]))
    if not by_hour:
        return None
    # newest hour with most fuels reported (avoid partially published latest hour)
    width = max(len(m) for m in by_hour.values())
    hour = max(k for k, m in by_hour.items() if len(m) >= width - 1)
    ci = _eia_intensity(by_hour[hour], zone, basis)
    return None if ci is None else {"carbonIntensity": round(ci, 1), "datetime": hour + ":00Z", "basis": basis,
                   "accounting": "production", "source": "eia",
                   "resolution": "hourly", "mix_mwh": by_hour[hour]}


def _oe_fuel(code: str) -> str | None:
    c = (code or "").lower()
    if c.startswith(OE_SKIP):
        return None
    return next((fuel for pre, fuel in OE_PREFIX if c.startswith(pre)), "unknown")


def _openelectricity(zone: str, at: datetime, live: bool, basis: str) -> dict | None:
    """Open Electricity v4 network data: 5-min power by fueltech for one AEMO region (CC BY-NC 4.0)."""
    code = _CODES.get("openelectricity", {}).get(zone)
    key = secret("openelectricity-api-key", "OPENELECTRICITY_API_KEY")
    if not code or not key:
        return None
    network, region = code
    tz = OE_TZ[network]
    end = at.astimezone(tz).replace(tzinfo=None, second=0, microsecond=0)   # network-local, timezone-naive
    q = [("metrics", "power"), ("interval", "5m"), ("network_region", region),
         ("secondary_grouping", "fueltech"),
         ("date_start", (end - timedelta(hours=3)).isoformat()), ("date_end", end.isoformat())]
    try:
        d = json.loads(_get(f"https://api.openelectricity.org.au/v4/data/network/{network}?"
                            + urllib.parse.urlencode(q), {"Authorization": f"Bearer {key}"}, 30))
    except urllib.error.HTTPError:
        return None
    by_time: dict[datetime, dict[str, float]] = {}
    reporting: dict[datetime, int] = {}
    for ts in d.get("data") or []:
        for res in ts.get("results") or []:
            cols = res.get("columns") or {}
            fuel = _oe_fuel(cols.get("fueltech") or cols.get("fueltech_group") or res.get("name", "").split("_", 1)[-1])
            if fuel is None:
                continue
            for t_raw, v in res.get("data") or []:
                if v is None:
                    continue
                t = _parse_at(t_raw) if ("+" in t_raw[10:] or t_raw.endswith("Z")) else \
                    datetime.fromisoformat(t_raw).replace(tzinfo=tz).astimezone(timezone.utc)
                if t > at:
                    continue
                m = by_time.setdefault(t, {})
                m[fuel] = m.get(fuel, 0.0) + float(v)
                reporting[t] = reporting.get(t, 0) + 1
    if not by_time:
        return None
    # Rooftop solar actuals land 30-60 min after the 5-min dispatch data: take the newest
    # interval in which every series is reported, so the latest slots don't read dirtier.
    full = max(reporting.values())
    t = max(k for k, n in reporting.items() if n >= full)
    ci = _mix_to_intensity(by_time[t], basis)
    return None if ci is None else {"carbonIntensity": round(ci, 1), "datetime": t.isoformat(), "basis": basis,
                   "accounting": "production", "source": "openelectricity",
                   "resolution": "5min", "mix_mw": by_time[t]}


# --- public -----------------------------------------------------------------
def intensity(zone: str, at: str | datetime | None = None, basis: str = "lifecycle") -> dict | None:
    """Carbon intensity (gCO2e/kWh) for an Electricity Maps zone key at time `at` (default now).

    Returns None in offline mode without trying any backend.
    """
    if is_offline():
        return None
    live = at is None
    t = _parse_at(at)
    # Live reads (which may be forecasts) and historical reads never share a key. Historical reads
    # are keyed to the minute, so an earlier request is never served a later observation from a
    # finer-resolution backend; live entries expire after LIVE_TTL_S.
    k: tuple[Any, ...]
    if live:
        k = (zone, basis, "live")
    else:
        k = (zone, basis, "at", t.replace(second=0, microsecond=0))
    hit = _mem.get(k)
    if hit is not None:
        stored, rec = hit
        if not live or time.monotonic() - stored < LIVE_TTL_S:
            return rec
    out = None
    for fn in (lambda: _electricitymaps(zone, t, live, basis), lambda: _uk(zone, t, live, basis),
               lambda: _entsoe(zone, t, live, basis), lambda: _eia(zone, t, live, basis),
               lambda: _openelectricity(zone, t, live, basis)):
        try:
            out = fn()
        except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, ET.ParseError):
            # One flaky backend (reset connection, malformed payload) must not abort the lookup.
            out = None
        if out and out.get("carbonIntensity") is not None:
            break
    if out:
        out = {"zone": zone, **out}
        if out["source"] != "electricitymaps" and out.get("datetime"):
            lag = (t - _parse_at(out["datetime"])).total_seconds() / 60
            out["lag_minutes"] = round(lag)
        _mem[k] = (time.monotonic(), out)   # failures are not cached, so a transient error is retried next call
    return out


def data_centers(max_age_days: int = 7, *, offline: bool = False) -> dict:
    """Cloud region -> zone map from electricitymaps-contrib, cached locally (not redistributed).

    offline=True never touches the network: it reads whatever cache exists (any age) or returns {}.
    Under offline_mode(pinned=True) it returns {} without reading the cache.
    A download is validated as a JSON object before it atomically replaces the cache, so a partial
    or malformed response never overwrites a good map. A corrupt cache reads as {}. A failed
    download is not retried for _DC_RETRY_S seconds, so a process without network makes one attempt,
    not one per lookup.
    """
    global _dc_failed_at
    if is_pinned():
        return {}
    offline = offline or is_offline()
    f = CACHE / "data_centers.json"
    stale = not f.exists() or time.time() - f.stat().st_mtime > max_age_days * 86400
    backoff = _dc_failed_at is not None and time.monotonic() - _dc_failed_at < _DC_RETRY_S
    if stale and not offline and not backoff:
        url = ("https://raw.githubusercontent.com/electricitymaps/electricitymaps-contrib/"
               "master/config/data_centers/data_centers.json")
        try:
            raw = _get(url)
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not parsed:
                raise ValueError("data_centers.json is not a non-empty JSON object")
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".json.tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, f)
            _dc_failed_at = None
            return parsed
        except (OSError, http.client.HTTPException, ValueError):
            _dc_failed_at = time.monotonic()
    if not f.exists():
        return {}
    try:
        parsed = json.loads(f.read_text())
    except (OSError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


# Grid zones for the cloud regions named in data/provider_zones.json, from each provider's published
# region location, so a fresh install resolves them offline before any region map is cached. The cached
# map (electricitymaps-contrib, AGPL-3.0, never redistributed) wins when present.
REGION_FALLBACK = {
    "aws-us-east-1": "US-MIDA-PJM",        # Northern Virginia
    "aws-us-east-2": "US-MIDA-PJM",        # Ohio
    "aws-us-west-2": "US-NW-PACW",         # Oregon
    "aws-eu-west-1": "IE",                 # Ireland
    "aws-eu-north-1": "SE-SE3",            # Stockholm
    "azure-eastus": "US-MIDA-PJM",         # Virginia
    "azure-eastus2": "US-MIDA-PJM",        # Virginia
    "azure-westeurope": "NL",              # Netherlands
    "azure-swedencentral": "SE-SE3",       # Gavle and Sandviken
    "gcp-us-central1": "US-CENT-SWPP",     # Council Bluffs, Iowa
    "gcp-us-east5": "US-MIDA-PJM",         # Columbus, Ohio
    "gcp-europe-west1": "BE",              # St. Ghislain, Belgium
    "gcp-europe-west4": "NL",              # Eemshaven, Netherlands
}


def resolve_zone(z: str, *, offline: bool = False) -> str:
    # offline_mode() / GPT_OFFLINE also apply here through data_centers().
    """Accepts a zone key ('SE-SE3') or a cloud region ('aws:us-east-1', 'gcp-us-central1')."""
    key = z.replace(":", "-").lower()
    if key.split("-")[0] in {"aws", "gcp", "azure", "ovh", "meta"}:
        dc = data_centers(offline=offline).get(key)
        if not dc and key in REGION_FALLBACK:
            return REGION_FALLBACK[key]
        if not dc:
            raise KeyError(f"Unknown data centre {z!r}; see {CACHE / 'data_centers.json'}")
        return dc["zoneKey"]
    return z


if __name__ == "__main__":
    import sys
    for z in sys.argv[1:] or ["GB", "FR", "US-CAL-CISO"]:
        print(json.dumps(intensity(resolve_zone(z)), indent=1, default=str))
