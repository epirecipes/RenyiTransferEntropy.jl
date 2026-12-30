---
type: Hypothesis
title: "H7: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting"
description: Combining empirical chain-ladder backfill nowcasting across historical BDBV as_of vintages with RTE-screened spatial predictors improves real-time 1–3 week forecasts scored against finalized truth.
tags: [hypothesis, bdbv, nowcasting, vintages, forecasting, hubverse]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:42:00Z" }
sources:
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
  - id: exp03
    resource: /experiments/exp03-bdbv-delay-and-forecast.md
    title: "Exp 03: BDBV Reporting Delays and Spatial Forecasting"
---

# Statement

In [Exp 03](/experiments/exp03-bdbv-delay-and-forecast.md), backtesting used finalized daily series excluding the last 14 days of right-truncation.[^exp03] Real-time Hub forecasting requires operating directly on incomplete `as_of` snapshots.[^bdbv-data]

1. **Quantifiable Backfill Bias:** Across the 13 historical `as_of` snapshots (`2026-08-18` through `2026-12-27`), the most recent 1–2 epi weeks before `as_of` are systematically under-reported, causing naive un-nowcasted persistence/AR forecasts to under-predict future weeks.
2. **Nowcast + Spatial RTE Gain:** Applying strictly causal chain-ladder backfill correction (estimated only from past vintage revisions available at each `as_of` date) reduces forecast bias at horizons 1–3 weeks, and adding RTE-screened leading health zones / provinces further reduces error on secondary/downstream locations relative to unscreened or un-nowcasted baselines.

# Test Protocol

Evaluated in Experiment 07 (`experiments/07_bdbv_vintage_nowcast_forecast/`).

[^bdbv-data]: BDBV Modeling Hub dataset documentation.
[^exp03]: Experiment 03 finalized BDBV spatial backtest.
