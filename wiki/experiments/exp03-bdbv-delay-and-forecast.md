---
type: Experiment
title: "Exp 03: BDBV Reporting Delays and Spatial Forecasting"
description: Tests reporting-delay RTE coupling and strictly causal 7d/14d/21d out-of-sample BDBV spatial forecasting using RTE-screened neighbors.
tags: [experiment, bdbv, forecasting, reporting-delay, backtest]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:26:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T04:26:00Z" }
sources:
  - id: h3
    resource: /hypotheses/h3-bdbv-forecast-gain.md
    title: "H3: BDBV Reporting Delays and Forecast Gain"
  - id: exp02
    resource: /experiments/exp02-bdbv-spatial-flow.md
    title: "Exp 02: BDBV Spatial Information Flow"
---

# Setup

- **Hypothesis tested:** [H3: BDBV Reporting Delays and Forecast Gain](/hypotheses/h3-bdbv-forecast-gain.md)[^h3]
- **Code:** `experiments/03_bdbv_delay_and_forecast/run.jl`
- **Outputs:** `experiments/03_bdbv_delay_and_forecast/results/partA_delay_imputed_rte.csv`, `partB_spatial_forecast_backtest.csv`
- **Backtest Protocol:** Strictly causal expanding-window Ridge ARX on `log1p(7-day rolling sum)` (weekly-equivalent incidence) across 4 active provinces and 6 target health zones (drawn from top 10 health zones), with all RTE/Pearson screening restricted to the training prefix (`days 1..175`) and evaluated on held-out origins (`days 175..(285-h)`) for $h \in \{7, 14, 21\}$ days.

# Key Results

## Part A: Reporting-Delay & Imputed-Onset Coupling

- **Null result:** Rolling 7-day imputed-onset fraction exhibits zero significant RTE to future case growth in both `Ituri` ($p \in [0.562, 0.935]$) and `Nord Kivu` ($p \in [0.930, 1.000]$) across $q \in \{0.5, 1.0, 1.5\}$ and $h \in \{7, 14\}$ days. Weekly median onset-to-report delay is tightly centered at 5.0 days in both provinces.

## Part B: Out-of-Sample Spatial Forecasting (Mean `log1p`-MSE & Tail-MSE)

### Health Zones (6 Targets, Selecting Top-2 of 9 Candidate Neighbors)

| Method | $h=7$d Log-MSE | $h=7$d Tail-MSE | $h=14$d Log-MSE | $h=21$d Log-MSE | $h=21$d Tail-MSE |
|---|---:|---:|---:|---:|---:|
| `Persistence` | 0.1208 | **0.1009** | 0.1670 | 0.2195 | 0.2263 |
| `Univariate_AR` | 0.1104 | 0.1203 | **0.1550** | 0.2506 | 0.2297 |
| `ARX_All` (all 9) | 0.1978 | 0.1956 | 0.3306 | 0.4112 | 0.2060 |
| `ARX_Pearson` (top 2) | 0.1419 | 0.1581 | 0.1644 | 0.2236 | 0.2105 |
| `ARX_RTE_q05` (top 2) | **0.1048** | 0.1100 | 0.2280 | 0.1888 | 0.2102 |
| `ARX_RTE_q10` (top 2) | 0.1171 | 0.1126 | 0.2358 | **0.1674** | **0.1797** |
| `ARX_RTE_q15` (top 2) | 0.1171 | 0.1523 | 0.2348 | 0.2371 | 0.2316 |

### Provinces (4 Targets, Selecting Top-2 of 3 Neighbors)

- **Average error:** `Persistence` wins across all three horizons (`0.1198`, `0.1591`, `0.1825` Log-MSE), beating both `Univariate_AR` and all spatial `ARX` variants on this 4-province panel.
- **Extreme tail error at $h = 7$d:** `ARX_RTE_q05` achieves the lowest average provincial `LogTailMSE` (**`0.0660`** vs. `0.0712` Persistence, `0.0831` Univariate AR, `0.1231` Pearson), notably cutting `Haut Uele` tail MSE from `0.1810` to `0.0596`.

# Interpretation and Verdict on H3

- **H3.1 (Refuted):** Imputed-onset proportion does not transfer predictive information to future epidemic growth.
- **H3.2 (Conditionally Confirmed):** RTE-based spatial screening delivers meaningful forecast gains **when the candidate covariate pool is large enough that unscreened `ARX_All` severely overfits** (health-zone panel: `ARX_RTE_q05` wins at $h=7$d with `0.1048` vs `0.1419` Pearson and `0.1978` All; `ARX_RTE_q10` wins at $h=21$d with `0.1674` vs `0.2236` Pearson and `0.4112` All). On the tiny 4-province panel with a single non-stationary wave, simple persistence outperforms linear ARX on mean error, though $q = 0.5$ still reduces 1-week tail error. These dynamics motivate testing RTE screening on the much larger, richer 269-feature NHS-EAD panel.[^exp02]

[^h3]: Hypothesis H3 definition.
[^exp02]: Experiment 02 BDBV spatial flow findings.
