---
type: Hypothesis
title: "H3: BDBV Reporting Delays and Forecast Gain"
description: Incorporating RTE-selected leading spatial units (and reporting-delay summaries) improves out-of-sample 1-to-3-week BDBV incidence forecasts over univariate autoregressive baselines.
tags: [hypothesis, bdbv, forecasting, reporting-delay, backtest]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:15:00Z" }
sources:
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
  - id: rte-screen
    resource: /methods/rte-forecast-screening.md
    title: RTE-Guided Forecast Screening
---

# Statement

1. **Reporting Delay Coupling:** Provincial median/mean reporting delays (`days_sym_to_report`) and the fraction of imputed-onset cases exhibit measurable RTE with observed weekly case trajectories and backfill revisions across `as_of` snapshots.[^bdbv-data]
2. **Forecasting Gain:** On rolling out-of-sample 7-day, 14-day, and 21-day ahead forecasts (corresponding to the Hub's 1–3 week horizons) on finalized daily/weekly BDBV series, adding top-$K$ neighboring locations screened by training-only RTE ($q = 0.5$ or $q = 1.0$) lowers out-of-sample log-scale MSE/MAE relative to a univariate AR baseline and correlation-screened ARX—particularly for secondary provinces and health zones receiving imported cases.[^rte-screen]
3. **Null / Negative Outcome Criterion:** If a location's epidemic is locally self-sustaining and noisy (short sample $N \approx 246$ days), RTE-screened ARX may fail to beat simple univariate AR; any such null result will be explicitly recorded.

# Test Protocol

Evaluated in Experiment 03 (`experiments/03_bdbv_delay_and_forecast/`).

[^bdbv-data]: BDBV Modeling Hub dataset documentation.
[^rte-screen]: RTE-Guided Forecast Screening method.
