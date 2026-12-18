# Operating Data-Center Capacity Priors for Macro Grid Zones (2026)

Research date: 2026-12-18.

## Purpose

Prior to this change, `token_carbon.py`, `router.py`, `advisor.py`, and `docs/estimator.js` computed the central grid intensity (`i_mid`) for macro candidate groups (`@US`, `@EU`, `@GLOBAL`, and `DEFAULT_CANDIDATES`) as an unweighted arithmetic mean (`statistics.fmean`). Unweighted averaging gave tiny data-centre markets (e.g. New England `US-NE-ISNE`, Sweden `SE-SE3`, France `FR`) the exact same weight as dominant hubs (`US-MIDA-PJM`, `US-MIDW-MISO`, `DE`, `IE`, `GB`), systematically understating central grid intensities by ~11% on `@US`, ~33-46% on `@EU`, and ~40-49% on `@GLOBAL`.

This note documents the **open/public primary sources** used to derive `group_weights` and `Azure.zone_weights` in `data/provider_zones.json`, together with cross-checks against commercial operating-capacity trackers.

**Design boundary:** Weights affect **only the central midpoint (`i_mid`)**; `[i_lo, i_hi]` always remains the full `[min, max]` candidate envelope so uncertainty bands never artificially narrow.

---

## 1. Primary Open & Public Sources (Used in `data/provider_zones.json`)

1. **IEA *Energy and AI* (April 2025) & *Key Questions on Energy and AI* (2026):**
   - Global data-centre electricity consumption: ~415 TWh (2024), ~470-485 TWh (2025), ~545 TWh (2026), projected ~945-950 TWh by 2030.
   - Regional electricity shares: **United States ~45%**, **China ~25%**, **Europe ~15%**, **Rest of World ~15%**.
   - Renormalizing ex-China (since Chinese APIs route explicitly to `CN`, while Western commercial global profiles route across US, Europe+UK, and APAC): **US 60.0%**, **Europe+UK 20.0%**, **APAC 20.0%**.
   - Also tracks US onsite behind-the-meter gas: 5.6 GW under construction, 70+ GW in development.

2. **EU Energy Efficiency Directive (EED, Art. 12, Directive 2023/1791 & Delegated Regulation 2024/1364), JRC / Commission 2026 reviews, Borderstep Institute, and Ireland CSO:**
   - EU-27 data-centre electricity consumption: ~68 TWh (average PUE ~1.36, spread 1.15-1.66).
   - **Germany (Borderstep):** ~21 TWh/yr (avg PUE ~1.42; projected 35-38 TWh by 2030).
   - **France (Borderstep / Ember):** ~11 TWh/yr (~2% of national electricity).
   - **Netherlands:** ~7% of national electricity (~8.0 TWh/yr).
   - **Ireland (Central Statistics Office, *Data Centres Metered Electricity Consumption 2025*, July 2026):** **7,663 GWh** (7.66 TWh, 23% of total Irish metered electricity = 875 MW average grid draw).
   - Normalized across the 7 `@EU` zones (`DE`, `FR`, `NL`, `IE`, `SE-SE3`, `BE`, `FI`): `DE 0.370, FR 0.200, NL 0.140, IE 0.140, SE-SE3 0.060, BE 0.050, FI 0.040`.
   - Resulting weighted `@EU` intensity: **213.6 gCO2e/kWh** (vs unweighted `160.5 gCO2e/kWh`, +33.1%).

3. **US DOE / LBNL, EPRI State Load Studies, PNNL IM3 Open Source Data Center Atlas (`DOI: 10.57931/17054299`), and Epoch AI Frontier Data Centers (CC-BY 4.0):**
   - EPRI / LBNL state-level shares confirm extreme concentration in Northern Virginia (`US-MIDA-PJM`, ~25-26% of Virginia electricity), Texas (`US-TEX-ERCO`), Ohio (`US-MIDA-PJM`), Illinois (`US-MIDA-PJM` ComEd / MISO), Oregon (`US-NW-BPAT` + `US-NW-PACW`), Arizona (`US-SW-AZPS`), Georgia (`US-SE-SOCO`), Iowa/Indiana (`US-MIDW-MISO`), and Tennessee (`US-TEN-TVA`).
   - PNNL IM3 Open Source Data Center Atlas maps US facility footprints to counties/substations, informing multi-BA state splits (notably Oregon split 50/50 between hydro-heavy `US-NW-BPAT` [The Dalles / Boardman] and `US-NW-PACW` [Hillsboro / Prineville], and Chicago ComEd assigned to `US-MIDA-PJM`).
   - Resulting weighted `@US` intensity across 14 BAs: **404.0 gCO2e/kWh** (vs old 9-zone unweighted `363.6 gCO2e/kWh`, +11.1%; `[min, max] = [56.0, 501.1]`).

4. **Microsoft 2026 Environmental Data Fact Sheet (FY25, Table 15 — Owned Datacenter Electricity by Location):**
   - Total company electricity: ~37,026 GWh.
   - Disclosed owned site MWh include: Boydton VA `3,113,847`, Des Moines IA `2,152,335`, San Antonio TX `1,440,710`, Quincy WA `1,381,569`, Dublin IE `1,308,581`, Hollands Kroon NL `1,291,170`, Cheyenne WY `1,091,460`, Phoenix AZ `954,206`, Sweden (Gavle) `704,549`, Chicago IL `369,328`, Singapore `338,845`, Atlanta GA `11,718`.
   - Direct metered weights for `Azure` EU (`azure:westeurope` [`NL`] vs `azure:swedencentral` [`SE-SE3`]): `NL: 0.647, SE-SE3: 0.353`, raising `Azure` EU midpoint from `144.4` to **176.5 gCO2e/kWh**.

---

## 2. Independent Cross-Checks Against Commercial Operating Trackers (Not Vendored)

Proprietary/commercial trackers were consulted only as sanity checks (no raw proprietary tables are vendored in `data/`):

- **Grounded Compute (Nov 1, 2026 — US operating nameplate capacity, 44.0+ GW across 46 states + DC; 401.5 GW pipeline):**
  - Top states: Virginia `10.8+ GW`, Texas `4.3+ GW`, Oregon `3.6 GW`, Ohio `3.3 GW`, Arizona `2.4+ GW`, Georgia `2.1+ GW`, Iowa `1.8 GW`, Indiana `1.4+ GW`, California `1.3+ GW`, Illinois `1.3+ GW`, Tennessee `1.3+ GW`, Nebraska `995 MW`, Washington `813+ MW`.
  - Compiled 39 states sum to `44,028 MW` (100.1% of the 44.0+ GW total) and yield `US-MIDA-PJM 38.2%`, `US-MIDW-MISO 11.8%`, `US-TEX-ERCO 9.8%`, `US-SE-SOCO 8.0%`, `US-SW-AZPS 6.3%` -> weighted US CI **391.8 g/kWh** (all OR in BPAT) to **404.0 g/kWh** (OR 50/50 BPAT/PACW).
- **IDCA 2026 Global Energy Report (facility power draw including PUE: 67.7 GW global):**
  - Top 5 countries: US `29.2 GW` (43.1%, ~66% of Grounded Compute's 44 GW nameplate), China `8.5 GW`, Germany `5.5 GW` (note: ~2x Borderstep/IEA), UK `2.0 GW`, Japan `1.7 GW`.
  - Ex-China top-4 weighted CI = **386.9 g/kWh** (within 2.7% of our `@GLOBAL` weighted **397.5 g/kWh**).
- **Knight Frank Data Centre Atlas 2026 / `dcatlas.io` (live IT capacity excluding PUE):**
  - Europe FLAP-D: London `1,467 MW`, Dublin `1,254 MW`, Frankfurt `980 MW`, Amsterdam `829 MW`, Paris `696 MW` -> weighted FLAP-D CI **230.1 g/kWh** (EU-4 excl. London **235.1 g/kWh**). Comparing Dublin `1,254 MW` live IT against Ireland CSO metered `875 MW` total grid draw (~700 MW avg IT at 1.25 PUE) implies ~56% average load factor.
  - APAC live IT: Tokyo `1,473 MW`, Singapore `1,118 MW`, Johor `1,110 MW`, Sydney `~1,007 MW`, Indonesia `~900 MW`, Hong Kong `800+ MW`, Mumbai `774 MW`, Seoul `738 MW`, Melbourne `443 MW`. All major APAC cloud hubs sit at `417-856 gCO2e/kWh`, confirming why omitting APAC from `@GLOBAL` understated global midpoints.
- **Synergy Research Group (TechInsights) & CBRE Q1 2026:**
  - Synergy reports hyperscale operators hold ~48% of global operating capacity (60% in 20 metros, 15 in the US). CBRE tracks multi-tenant colocation inventory only (Northern Virginia ~5.1 GW vs Grounded Compute's 10.8+ GW including self-built hyperscale), illustrating why cross-tracker raw MW ratios must never be mixed.
