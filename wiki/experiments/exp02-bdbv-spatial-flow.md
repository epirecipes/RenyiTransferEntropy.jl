---
type: Experiment
title: "Exp 02: BDBV Spatial Information Flow"
description: Directed Rényi transfer entropy across DRC provinces and top-10 health zones in the 2026 BDBV outbreak across daily and weekly resolutions.
tags: [experiment, bdbv, spatial-spread, ebola, renyi]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:22:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T04:22:00Z" }
sources:
  - id: h2
    resource: /hypotheses/h2-bdbv-spatial-flow.md
    title: "H2: BDBV Spatial Information Flow"
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
---

# Setup

- **Hypothesis tested:** [H2: BDBV Spatial Information Flow](/hypotheses/h2-bdbv-spatial-flow.md)[^h2]
- **Dataset:** [BDBV Modeling Hub](/datasets/bdbv-modeling-hub.md) (`as_of = 2026-12-27`, excluding final 14 days / 2 weeks to avoid right-truncation backfill bias; finalized daily span `2026-03-03` to `2026-12-12`, $N = 285$ days).[^bdbv-data]
- **Code:** `experiments/02_bdbv_spatial_flow/run.jl`
- **Outputs:** `experiments/02_bdbv_spatial_flow/results/partA_province_daily_rte.csv`, `partB_healthzone_hubs.csv`, `partC_province_weekly_rte.csv`
- **Estimators:** Daily counts with `HurdleBins(2)` and 7-day rolling-mean `growth_rate` with `QuantileBins(3)`; `CircularShift(14)` surrogates ($n_{\text{boot}} = 150\text{--}200$).

# Key Results

## Part A: Directed Inter-Province Flow (Daily Counts, `HurdleBins(2)`)

| Source $\to$ Target | $q$ | $h$ (days) | $\mathrm{ET}^R$ | Net $\Delta\mathrm{ET}^R$ | $z$ | $p$-value | Lagged $r$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Nord Kivu -> Tshopo` | 0.50 | 7 | **+0.0767** | **+0.1085** | 2.44 | **0.015** | 0.450 |
| `Nord Kivu -> Tshopo` | 1.00 | 7 | +0.0454 | +0.0499 | 1.87 | **0.020** | 0.450 |
| `Haut Uele -> Tshopo` | 1.00 | 7 | +0.1034 | +0.0929 | 2.32 | **0.005** | 0.365 |
| `Haut Uele -> Tshopo` | 1.50 | 7 | **+0.2026** | +0.0951 | 3.27 | **0.005** | 0.365 |
| `Haut Uele -> Tshopo` | 1.50 | 14 | +0.1847 | +0.1020 | 2.79 | **0.010** | 0.320 |
| `Ituri -> Haut Uele` | 1.00 | 14 | +0.0382 | +0.0957 | 1.40 | 0.100 | 0.549 |
| `Nord Kivu -> Ituri` | 0.50 | 7 | +0.0710 | +0.1376 | 2.21 | **0.030** | 0.311 |
| `Tshopo -> Nord Kivu` (reverse) | 0.50 | 7 | -0.0327 | -0.1087 | -0.54 | 0.677 | 0.445 |

## Part B: Top-10 Health-Zone Hub Rankings ($h = 7$ days, Net Outflow = $\sum \mathrm{Out} - \sum \mathrm{In}$)

- **`hz_hurdle` ($q = 0.5$):** Top net sources are **`Rwampara`** (`NetOut = +0.637`), **`Bunia`** (`+0.595`), **`Beni`** (`+0.416`), and **`Nizi`** (`+0.125`); top net sinks are **`Butembo`** (`-0.529`), **`Nia Nia`** (`-0.328`), and **`Mangala`** (`-0.283`).
- **`hz_hurdle` ($q = 1.0$):** Identical top-4 sources (`Bunia` `+0.633`, `Rwampara` `+0.494`, `Beni` `+0.226`, `Nizi` `+0.183`; 3–4 significant outgoing edges each, 0–1 incoming) and top sinks (`Butembo` `-0.583`, `Mangala` `-0.296`, `Katwa` `-0.202`).
- **`hz_growth` ($q = 1.0$):** **`Rwampara`** (early June peak epicenter) leads with **7 significant outgoing edges** (`NetOut = +0.217`), followed by **`Nia Nia`** (`+0.179`) and **`Bunia`** (`+0.060`, 5 outgoing edges), while **`Beni`** (late November surge) flips to the largest net sink (`NetOut = -0.190`, 6 significant incoming edges).

## Part C: Weekly Resolution Sample-Size Limit ($N = 41$ weeks)

On the 41 finalized weekly points, 3-state joint histograms ($3^3 = 27$ cells, $\approx 1.5$ observations/cell) become severely sparse, producing unstable p-values including an epidemiologically implausible `Tshopo -> Ituri` edge ($p = 0.030$).

# Interpretation and Verdict on H2

- **H2.1 & H2.2 (Confirmed on daily data):** Daily RTE recovers clear directional hierarchy from core Ituri/Nord Kivu/Haut Uele hubs toward secondary spillover sinks (`Tshopo` at province level; `Butembo`, `Mangala`, `Katwa` at health-zone level), whereas symmetric Pearson correlation (`r = 0.450` vs `0.445` for `Nord Kivu <-> Tshopo`) cannot distinguish directionality.
- **H2.3 (Nuanced):** `q = 0.5` sharply separates `Nord Kivu -> Tshopo` ($p = 0.015$) and late-outbreak `Nord Kivu -> Ituri` feedback ($p = 0.030$), while `q = 1.0` and `q = 1.5` yield stronger signal on `Haut Uele -> Tshopo`. Weekly data ($N = 41$) are too short for unsmoothed 3-bin RTE; daily onset series ($N = 285$) are essential.

[^h2]: Hypothesis H2 definition.
[^bdbv-data]: BDBV Modeling Hub dataset documentation.
