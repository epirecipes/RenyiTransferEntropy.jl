---
type: Hypothesis
title: "H6: Nonlinear Forecasters Unlock High-RTE Low-Correlation Signals"
description: Pairing RTE-screened predictors with nonlinear forecasters (spline GAM-Ridge and gradient-boosted trees) improves NHS-EAD 1–5d, 6–10d, and tail MSE beyond linear Ridge ARX and nonlinear Pearson-screened baselines.
tags: [hypothesis, nhs-ead, nonlinear, gbm, splines, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:42:00Z" }
sources:
  - id: exp04
    resource: /experiments/exp04-nhs-ead-rte-screening.md
    title: "Exp 04: NHS-EAD Lag-Aware RTE Screening"
  - id: exp05
    resource: /experiments/exp05-nhs-ead-forecasting.md
    title: "Exp 05: NHS-EAD Out-of-Sample Forecasting Benchmark"
---

# Statement

In [Exp 04](/experiments/exp04-nhs-ead-rte-screening.md), RTE surfaced predictors with strong nonlinear directed information flow but near-zero linear correlation (e.g., `Automated OPEL [WGH]`, $r = -0.017$, #1 at $q=2.0, h=7$d), whereas [Exp 05](/experiments/exp05-nhs-ead-forecasting.md) evaluated only linear Ridge ARX.[^exp04][^exp05]

1. **Spline / Piecewise-Linear Expansion (GAM-Ridge):** Expanding RTE-selected predictors with knot/hinge basis functions (capturing threshold escalation effects) reduces $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$, $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$, and top-decile $\mathrm{Tail\text{-}MSE}$ relative to linear Ridge ARX on the same predictors.
2. **Gradient-Boosted Decision Trees (GBM):** A shallow-tree GBM trained on RTE-screened predictors outperforms a GBM trained on Pearson-screened predictors and captures threshold interactions (e.g., simultaneous bed occupancy + discharge blocking) that linear Ridge misses.
3. **Ensemble Combination:** Combining linear Ridge + nonlinear GBM on RTE-screened predictors improves stability across the winter 2025–2026 distribution shift (`mean EAD = 0.958` vs dev `0.670`).

# Test Protocol

Evaluated in Experiment 06 (`experiments/06_nhs_ead_nonlinear_forecasting/`) on the exact 131 sliding 10-day SPHERE-PPL assessment windows.

[^exp04]: Experiment 04 NHS-EAD screening findings.
[^exp05]: Experiment 05 linear Ridge NHS-EAD benchmark.
