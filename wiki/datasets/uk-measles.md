---
type: Dataset
title: UK Measles (panelPomp)
description: Pre-vaccination weekly measles case reports, annual demographics (population and births), and geographic coordinates across 362 towns and cities in England and Wales (1944–1965) from panelPomp::uk_measles.
resource: https://rdrr.io/cran/panelPomp/man/uk_measles.html
tags: [dataset, measles, uk, metapopulation, ccs, panelpomp, epidemiology]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T15:10:00Z" }
sources:
  - id: panelpomp-uk
    resource: https://rdrr.io/cran/panelPomp/man/uk_measles.html
    title: "panelPomp::uk_measles — Pre-vaccination measles in the UK"
  - id: panelpomp-rda
    resource: https://raw.githubusercontent.com/cran/panelPomp/master/data/uk_measles.rda
    title: "CRAN mirror data/uk_measles.rda (panelPomp)"
  - id: grenfell2001
    resource: https://doi.org/10.1038/414716a
    title: "Grenfell, Bjørnstad & Kappey (2001), Travelling waves and spatial hierarchies in measles epidemics, Nature 414:716–723"
---

# Overview

`panelPomp::uk_measles` provides classic pre-vaccination weekly measles surveillance data for **362 towns and cities across England and Wales** spanning **`1944-01-07` to `1965-03-26`** (**1,108 consecutive weeks**), paired with annual populations, annual births, and geographic coordinates for 92 locations.[^panelpomp-uk][^panelpomp-rda] Pre-vaccination UK measles is the canonical benchmark for spatiotemporal metapopulation epidemiology: school-term forcing drives strongly synchronized biennial epidemic waves, while stochastic fadeouts below the **Critical Community Size (CCS $\approx 250{,}000\text{--}300{,}000$)** create asymmetric hub-to-satellite spatial travelling waves governed by gravity-model coupling.[^grenfell2001]

# Local Files & Schema

Downloaded from CRAN (`panelPomp/data/uk_measles.rda`) and exported via `Rscript` under `data/uk-measles/`:[^panelpomp-rda]

| File | Rows | Columns | Coverage & Notes |
|---|---|---|---|
| `uk_measles.rda` | — | R list (`measles`, `demog`, `coord`) | Original R data archive from `panelPomp` |
| `uk_measles_measles.csv` | 401,096 | `unit`, `date`, `cases` | Weekly case notifications across 362 UK locations (`1944-01-07`–`1965-03-26`, 1,108 weeks) |
| `uk_measles_demog.csv` | 7,602 | `unit`, `year`, `pop`, `births` | Annual population and birth counts across 362 locations (1944–1964) |
| `uk_measles_coord.csv` | 92 | `unit`, `long`, `lat` | WGS84 longitude/latitude for 92 towns & cities (`2,222` `Halesworth` to `3,194,423` `London`) |

# Key Epidemiological Properties

- **Generation time:** Measles has a sharp ~12–14 day serial/generation interval, making **2 weeks (`h = 2`)** the natural single-generation lag for directed spatial information flow.[^grenfell2001]
- **Critical Community Size (CCS):** Major urban hubs ($\ge 280\text{k}$: `London`, `Birmingham`, `Liverpool`, `Manchester`, `Leeds`, `Sheffield`, `Bristol`, `Nottingham`, `Hull`, `Bradford`) exhibit endemic persistence (rare/zero fadeouts), whereas below-CCS satellites (`57k–245k`) repeatedly experience zero-case fadeouts and require spatial re-introduction from larger or neighboring communities.
- **Pacemaker confounding vs. exogenous seasonality:** Unlike BDBV (where a national wave reflects diffuse multi-zone transmission) or NHS-EAD (where an external winter flu/congestion wave confounds pediatric proxies), England & Wales's largest cities *generate* the national biennial measles wave. Conditioning on an endogenous national total therefore risks mediator bias, whereas conditioning on **exogenous school-term calendar phase** removes shared seasonal forcing without conditioning away megacity-to-satellite transmission.

[^panelpomp-uk]: `panelPomp::uk_measles` manual page on CRAN/rdrr.io.
[^panelpomp-rda]: `uk_measles.rda` retrieved from `github.com/cran/panelPomp` and exported to `data/uk-measles/*.csv`.
[^grenfell2001]: Grenfell BT, Bjørnstad ON, Kappey J. *Nature* 414, 716–723 (2001).
