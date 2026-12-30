---
type: Hypothesis
title: "H4: NHS-EAD Tail-Weighted Predictor Screening"
description: Under the official 3-day target reporting lag, forecast-aligned RTE across q = 0.5, 1.0, 2.0 identifies distinct leading NHS operational precursors of Estimated Avoidable Deaths compared to linear correlation.
tags: [hypothesis, nhs-ead, screening, tail-risk, reporting-lag]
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

On the NHS-EAD development period (`2023-03-16` to `2025-09-30`, midday-aggregated daily features, $\delta_Y = 3$ day target lag):[^nhs-data]

1. **Gap-Bridging Information Flow:** Because `estimated_avoidable_deaths` is lagged by 3 days while ED/hospital operational metrics are observed up to midday on day $D$, near-real-time congestion metrics (e.g., ED DTAs, 4hr breaches, ambulance handover delays, bed occupancy) exhibit strongly significant positive Effective RTE to $Y_{D+h}$ for $h \in \{1..5\}$ and decaying but non-zero RTE for $h \in \{6..10\}$.[^rte-screen]
2. **Tail ($q < 1$) vs. Bulk ($q > 1$) Divergence:** Ranking the 200+ predictors by $\mathrm{ET}^R_{X \to Y}(q = 0.5)$ surfaces nonlinear bottleneck/escalation metrics that predict *extreme avoidable-death spikes* differently from both linear correlation $|\rho|$ and mode-weighted $\mathrm{ET}^R(q = 2.0)$.
3. **Directionality Sanity Check:** Operational ED congestion metrics exhibit stronger forward flow ($X \to \mathrm{EAD}$) than reverse flow ($\mathrm{EAD} \to X$) once autocorrelation is controlled via `CircularShift` / `MarkovBlockBootstrap`.

# Test Protocol

Evaluated in Experiment 04 (`experiments/04_nhs_ead_rte_screening/`).

[^nhs-data]: NHS-EAD Forecast dataset documentation.
[^rte-screen]: RTE-Guided Forecast Screening method.
