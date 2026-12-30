---
type: Dataset
title: BDBV Modeling Hub
description: Versioned weekly and daily confirmed case counts and provincial reporting delays for the 2026 Bundibugyo Ebola virus disease outbreak in DRC.
resource: https://github.com/InsightNet-US/BDBV-Modeling-Hub
tags: [dataset, ebola, bdbv, drc, hubverse, nowcasting, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:12:00Z" }
sources:
  - id: bdbv-repo
    resource: https://github.com/InsightNet-US/BDBV-Modeling-Hub
    title: InsightNet-US/BDBV-Modeling-Hub
    author: "team:insightnet-bdbv-hub"
    last_modified: "2026-12-27T00:00:00Z"
---

# Overview

The BDBV Modeling Hub collects weekly nowcasts and 1–3 week ahead forecasts of confirmed cases by symptom onset date for the 2026 Bundibugyo virus disease outbreak in the Democratic Republic of the Congo (DRC).[^bdbv-repo] Surveillance data originate from INSP and IMST (DRC) and are processed by ACCIDDA and the Kinshasa School of Public Health.[^bdbv-repo]

# Schema

Local files downloaded under `data/bdbv/`:

| File | Granularity | Rows / Scope | Key Columns |
|---|---|---|---|
| `time-series.csv` | Weekly epi-week (`target_end_date`) | 271,908 rows across 13 `as_of` snapshots (`2026-08-18` to `2026-12-27`), 46 epi weeks (`2026-02-14` to `2026-12-26`) | `as_of`, `target_end_date`, `location`, `location_name`, `location_type`, `observation` |
| `daily-confirmed-case.csv` | Daily symptom onset | 246 unique onset days (`2026-02-09` to `2026-12-26`), 13 `as_of` snapshots | `as_of`, `target_end_date`, `location`, `location_type`, `observation`, `imputed` |
| `weekly-reporting-delays-by-province.csv` | Case-level onset-to-report delay | Province-level delays by `week_ending` and `as_of` | `week_ending`, `location_name`, `days_sym_to_report`, `as_of` |
| `locations.csv` | Administrative hierarchy | Country (`CD`), 26 provinces, 519 health zones | `location`, `location_name`, `location_type`, `parent` |

# Active Epidemiological Profile (as of `2026-12-27`)

- **Active provinces (8 of 26):** Ituri (`CD-IT`: 8,919 cases), Nord Kivu (`CD-NK`: 4,749), Haut Uele (`CD-HU`: 658), Tshopo (`CD-TO`: 143), Bas Uele (`CD-BU`: 13), Nord Ubangi (`CD-NU`: 11), Sud Kivu (`CD-SK`: 3), Sud Ubangi (`CD-SU`: 2).
- **Active health zones (69 of 519):** Led by Bunia (`CD-IT-10`: 2,077), Beni (`CD-NK-03`: 1,679), Rwampara (`CD-IT-35`: 1,530), Nizi (`CD-IT-30`: 1,018), Katwa (`CD-NK-14`: 934), Mandima (`CD-IT-26`: 824), Mongbwalu (`CD-IT-28`: 759), Mangala (`CD-IT-27`: 564), Butembo (`CD-NK-07`: 447).

# Forecasting Nuances

1. **Right-truncation & backfill:** Recent epi-weeks are systematically under-reported in early `as_of` snapshots and revised upward in later snapshots. Experiments must distinguish finalized trajectories from vintage-aware (`as_of`) forecasting.
2. **Short weekly horizon vs. daily resolution:** Only 46 weekly observations exist, making daily series (246 days) critical for reliable Rényi entropy estimation alongside coarse discretization on weekly series.
3. **Zero-inflation in peripheral zones:** Most provinces and health zones exhibit long stretches of zeros followed by outbreak bursts—ideal for `HurdleBins` and tail-weighted $q < 1$ RTE.

[^bdbv-repo]: InsightNet-US/BDBV-Modeling-Hub repository and target/auxiliary documentation.
