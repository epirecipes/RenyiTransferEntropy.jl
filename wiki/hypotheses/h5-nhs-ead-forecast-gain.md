---
type: Hypothesis
title: "H5: NHS-EAD Out-of-Sample Forecast Gain"
description: On the held-out 131 sliding 10-day assessment windows of NHS-EAD, Ridge ARX models built on RTE-screened predictors achieve lower 1–5d and 6–10d MSE (especially on high-harm tail days) than AR-only, full-feature, and correlation-screened baselines.
tags: [hypothesis, nhs-ead, forecasting, mse, feature-selection]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:15:00Z" }
sources:
  - id: nhs-data
    resource: /datasets/nhs-ead-forecast.md
    title: NHS-EAD Forecast
  - id: rte-screen
    resource: /methods/rte-forecast-screening.md
    title: RTE-Guided Forecast Screening
---

# Statement

Evaluating strictly according to the SPHERE-PPL competition protocol (131 sliding 10-day windows from `2025-10-01` to `2026-02-17`, midday cutoff, $\delta_Y = 3$ day target lag, no test-period leakage during screening):[^nhs-data]

1. **Short-Horizon Gain ($\mathrm{MSE}_{1\text{--}5\mathrm{d}}$):** Feature subsets selected via forecast-aligned Effective RTE ($q \in \{0.5, 1.0, 1.5\}$) outperform univariate AR, unscreened high-dimensional Ridge, and Pearson-correlation screening on $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$.
2. **Medium-Horizon Gain ($\mathrm{MSE}_{6\text{--}10\mathrm{d}}$):** Horizon-matched RTE screening ($h \in \{6..10\}$) identifies slower-moving capacity/occupancy variables that improve $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ compared to short-lag proxies.
3. **Tail-Day Performance:** Predictors screened at $q = 0.5$ reduce squared error disproportionately on the top-decile (highest-EAD) assessment days relative to $q = 1.0$ and $q = 2.0$.[^rte-screen]

# Test Protocol

Evaluated in Experiment 05 (`experiments/05_nhs_ead_forecasting/`).

[^nhs-data]: NHS-EAD Forecast dataset documentation.
[^rte-screen]: RTE-Guided Forecast Screening method.
