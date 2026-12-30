---
type: Experiment
title: "Exp 07: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting"
description: Real-time Hub backtest across 7 historical BDBV as_of snapshots combining causal chain-ladder backfill nowcasting with vintage-aware RTE spatial screening.
tags: [experiment, bdbv, nowcasting, vintages, forecasting, hubverse]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:50:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T04:50:00Z" }
sources:
  - id: h7
    resource: /hypotheses/h7-bdbv-vintage-nowcast.md
    title: "H7: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting"
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
  - id: exp03
    resource: /experiments/exp03-bdbv-delay-and-forecast.md
    title: "Exp 03: BDBV Reporting Delays and Spatial Forecasting"
---

# Setup

- **Hypothesis tested:** [H7: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting](/hypotheses/h7-bdbv-vintage-nowcast.md)[^h7]
- **Protocol:** Evaluated across 7 consecutive weekly Hub vintages (`2026-10-24` through `2026-12-06`) from [BDBV Modeling Hub](/datasets/bdbv-modeling-hub.md), scoring $h = 0$ (nowcast) and $h = 1, 2, 3$ week ahead forecasts against matured `2026-12-27` ground truth (target epi-weeks $\le$ `2026-12-12`).[^bdbv-data]
- **Strictly causal pipeline:** At each `as_of` date, hierarchical empirical-Bayes chain-ladder multipliers (shrunk toward national DRC development factors) are estimated solely from prior vintage revisions $a' \le \text{as\_of}$, and spatial RTE/Pearson neighbor screening uses solely daily onset data available in that `as_of` snapshot (excluding the last 14 days of backfill).
- **Code:** `experiments/07_bdbv_vintage_nowcast_forecast/run.jl`
- **Outputs:** `experiments/07_bdbv_vintage_nowcast_forecast/results/partA_nowcast_h0.csv`, `partB_vintage_forecasts.csv`

# Key Results

## Backfill Completeness Profile (Across 13 Historical `as_of` Vintages)

| Location | Lag 0 wk | Lag 1 wk | Lag 2 wk | Lag 3 wk | Lag 4 wk |
|---|---:|---:|---:|---:|---:|
| `DRC` (national) | 24.0% | 68.9% | 86.9% | 92.2% | 96.1% |
| `Ituri` | 29.8% | 74.2% | 89.3% | 94.4% | 98.1% |
| `Nord Kivu` | 17.9% | 61.7% | 82.8% | 87.7% | 92.4% |
| `Haut Uele` | 22.1% | 74.2% | 93.2% | 98.3% | 98.4% |

## Part A: Causal Chain-Ladder Nowcast Accuracy ($h = 0$ week)

| Panel | Raw `lag=0` Log-MSE | Raw MAE | Raw Bias | Chain-Ladder Log-MSE | Chain-Ladder MAE | Chain-Ladder Bias |
|---|---:|---:|---:|---:|---:|---:|
| Provinces (4) | 2.2414 | 97.64 | -97.64 | **0.4379** (-80%) | **41.48** | **-22.14** |
| Health Zones (6) | 2.1440 | 30.40 | -30.40 | **0.4076** (-81%) | **12.15** | **-9.23** |

## Part B: Real-Time Vintage Forecasting (Pooled $h = 1\text{--}3$ Weeks)

| Method | Provinces Log-MSE | Prov $h=1/2/3$ MSE | Health Zones Log-MSE | HZ Raw-MAE | HZ $h=1/2/3$ MSE |
|---|---:|---:|---:|---:|---:|
| `Raw_Persistence` | 2.1752 | 2.24 / 2.05 / 2.24 | 2.2449 | 28.99 | 2.20 / 2.16 / 2.41 |
| `Lag2_Persistence` | **0.3509** | 0.30 / 0.35 / 0.42 | 0.2141 | 11.89 | 0.22 / 0.22 / 0.20 |
| `Nowcast_Persistence` | 0.7148 | 0.72 / 0.66 / 0.78 | 0.6168 | 15.36 | 0.58 / 0.53 / 0.77 |
| `Nowcast_AR` | 0.3769 | **0.28** / 0.39 / 0.49 | **0.1749** | **10.53** | **0.18** / **0.15** / **0.20** |
| `Nowcast_ARX_Pearson` | 0.3816 | 0.32 / 0.39 / 0.46 | 0.2788 | 14.56 | 0.29 / 0.26 / 0.28 |
| `Nowcast_ARX_RTE_q05` | 0.3641 | 0.31 / 0.37 / 0.43 | 0.2541 | 14.90 | 0.27 / 0.24 / 0.25 |
| `Nowcast_ARX_RTE_q10` | 0.3950 | 0.33 / 0.41 / 0.48 | 0.2658 | 15.10 | 0.28 / 0.25 / 0.27 |
| `Nowcast_ARX_RTE_q15` | 0.3913 | 0.31 / 0.42 / 0.47 | 0.2820 | 15.08 | 0.30 / 0.24 / 0.30 |

# Interpretation and Verdict on H7

- **H7.1 (Strongly Confirmed):** Raw `lag=0` observations capture only 18%–30% of true cases, causing massive under-prediction (`Log-MSE > 2.1`). Causal chain-ladder nowcasting eliminates ~80% of $h=0$ squared log-error.
- **H7.2 (Partially Confirmed / Important Real-Time Caveat):**
  - Combining chain-ladder nowcasting with weekly regularized AR (`Nowcast_AR`) is the standout health-zone model (`Log-MSE = 0.1749` vs `0.2141` `Lag2_Persistence` and `0.6168` `Nowcast_Persistence`), because AR weights the reliable `lag=1, 2` weeks alongside the noisier `lag=0` nowcast.
  - Across **both** provinces and health zones, **`Nowcast_ARX_RTE_q05` consistently beat `Nowcast_ARX_Pearson`** (`0.3641` vs `0.3816` on provinces; `0.2541` vs `0.2788` on health zones) and beat `Nowcast_AR` on provinces at $h = 2, 3$ weeks.
  - However, unlike the finalized daily backtest in [Exp 03](/experiments/exp03-bdbv-delay-and-forecast.md), weekly `Nowcast_ARX` underperformed `Nowcast_AR` on health zones (`0.254` vs `0.175`) because **feeding noisy `lag=0` nowcasts of neighboring health zones into a 25-point weekly regression amplifies covariate measurement error**. Operational spatial ARX should lag spatial covariates to matured weeks (`lag >= 1–2`) or propagate nowcast variance explicitly.[^exp03]

[^h7]: Hypothesis H7 definition.
[^bdbv-data]: BDBV Modeling Hub dataset documentation.
[^exp03]: Experiment 03 finalized daily BDBV backtest.
