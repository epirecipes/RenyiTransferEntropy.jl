---
type: Dataset
title: Project Tycho Level 2 (US 1888–2014)
description: Standardized historical weekly infectious disease case and death counts across US states and cities (1888–2014) from Project Tycho Level 2 v1.1.0 (Zenodo 10.5281/zenodo.12608994, CC-BY-4.0).
resource: https://zenodo.org/records/12608994
tags: [dataset, tycho, us, poliomyelitis, smallpox, hepatitis-a, scarlet-fever, measles, influenza, epidemiology]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T18:08:00Z" }
sources:
  - id: tycho-zenodo
    resource: https://zenodo.org/records/12608994
    title: "Project Tycho Level 2 data v1.1.0: Counts of multiple diseases reported in USA, 1888–2014 (DOI: 10.5281/zenodo.12608994)"
  - id: vanpanhuis2013
    resource: https://doi.org/10.1056/NEJMms1215400
    title: "van Panhuis et al. (2013), Contagious Diseases in the United States from 1888 to the Present, NEJM 369(22):2152–2158"
---

# Overview

**Project Tycho Level 2 v1.1.0** provides standardized weekly historical surveillance counts (cases and deaths) digitized from US Public Health Reports and MMWR tables spanning **1888–2014** across **112 `(disease, event, loc_type)` groups** (`427 MB` CSV, CC-BY-4.0).[^tycho-zenodo][^vanpanhuis2013]

# Schema & Missing-Value Semantics

Local files downloaded under `data/tycho/` (gitignored):

| File | Size | Contents |
|---|---|---|
| `ProjectTycho_Level2_v1.1.0.zip` | 21 MB | Original Zenodo archive (`10.5281/zenodo.12608994`) |
| `ProjectTycho_Level2_v1.1.0.csv` | 427 MB | 11 columns: `epi_week`, `country`, `state`, `loc`, `loc_type` (`STATE`/`CITY`), `disease`, `event` (`CASES`/`DEATHS`), `number`, `from_date`, `to_date`, `url` |
| `ProjectTycho_Level2_v1.1.0.readme.txt` | 20 KB | Documentation, citation, and CC-BY-4.0 license |

**Important missing-value semantics:** As documented in `ProjectTycho_Level2_v1.1.0.readme.txt`, inconsistent historical report rows were filtered out during standardization, so absent `(location, epi_week)` entries represent **missing data (`NaN`)**, not confirmed zeros (except where explicit `0` rows appear, as in `POLIOMYELITIS` and `SMALLPOX`). All extracted panels in `data/tycho/panels/` preserve absent weeks strictly as `NaN`.

# Top Candidate Panels for Rényi Transfer Entropy

Surveying all 112 series groups identifies **six complementary spatial panels** plus a **within-city multi-pathogen panel** spanning vastly different seasonality, zero-inflation, and transmission regimes:

| Panel Slug | Disease & Event | Scale | Window | Weeks | Locs | Zero% | Epidemiological Archetype |
|---|---|---|---|---:|---:|---:|---|
| `polio_state` | `POLIOMYELITIS` (cases) | US States | 1930–1955 | 1,355 | 20 | 27.7% | Explosive summer-autumn waves; classic South $\to$ North latitudinal progression |
| `smallpox_state` | `SMALLPOX` (cases) | US States | 1920–1941 | 1,120 | 20 | 38.4% | Extreme zero-inflated focal outbreak bursts; regional border spillover |
| `hepa_state` | `HEPATITIS A` (cases) | US States | 1966–1994 | 1,469 | 20 | 0.0% | Weakly seasonal multi-year slow regional waves (minimal seasonal confounding) |
| `pi_city` | `PNEUMONIA AND INFLUENZA` (deaths) | US Cities | 1968–2004 | 1,930 | 20 | 0.0% | Continuous winter respiratory mortality (CDC 122 Cities system) |
| `scarlet_state` | `SCARLET FEVER` (cases) | US States | 1928–1951 | 1,249 | 20 | 0.1% | Continental winter-seasonal endemic childhood disease (98.8% complete) |
| `measles_state` | `MEASLES` (cases) | US States | 1928–1962 | 1,827 | 20 | 0.2% | Continental spring-seasonal endemic childhood disease (US counterpart to UK measles) |
| `multipathogen` | `MEASLES`, `SCARLET FEVER`, `WHOOPING COUGH`, `DIPHTHERIA` | 12 US Cities | 1920–1945 | 1,357 | 12×4 | varies | Concurrent within-city multi-pathogen ecological interaction benchmark |

[^tycho-zenodo]: Project Tycho Level 2 v1.1.0 Zenodo deposit (`10.5281/zenodo.12608994`).
[^vanpanhuis2013]: van Panhuis WG et al. *New England Journal of Medicine* 369(22), 2152–2158 (2013).
