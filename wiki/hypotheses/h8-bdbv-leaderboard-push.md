---
type: Hypothesis
title: "H8: Probabilistic Bayesian State-Space RTE Nowcasting Against the BDBV Leaderboard"
description: Combining recency-weighted Bayesian state-space delay nowcasting, mean-preserving log-normal dynamics, and causal daily RTE spatial coupling can outperform all full-coverage BDBV Hub leaderboard models across Incidence, Energy, Presence, and Trend endpoints.
tags: [hypothesis, bdbv, leaderboard, nowcasting, probabilistic, wis, energy-score]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T06:35:00Z" }
sources:
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
  - id: exp07
    resource: /experiments/exp07-bdbv-vintage-nowcast.md
    title: "Exp 07: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting"
---

# Statement

Evaluating strictly causally (`as_of <= R - 4` days) across all 6 official baseline-scored rounds (`2026-11-07` through `2026-12-12`), all 546 Hub locations (1 country, 26 provinces, 519 health zones), and all 4 official `scoringutils 2.3.0` endpoints (`incidence`, `energy`, `presence`, `trend`, cutoff `2026-11-28`):[^bdbv-data]

1. **Bayesian State-Space Nowcasting:** Because lag-0 reporting completeness has large week-to-week batch variance (CV ~38–45%) relative to smooth weekly incidence (CV ~12–16%), precision-weighted log-normal Bayesian fusion (combining smooth state-space priors with recency-weighted chain-ladder / case-delay CDF likelihoods) plus exact Itô drift correction ($-\tfrac{1}{2}\sigma^2$) eliminates the covariate-nowcast variance blowup observed in [Exp 07](/experiments/exp07-bdbv-vintage-nowcast.md).[^exp07]
2. **Causal RTE Spatial Coupling:** Adding zero-local-drift, $z$-gated ($z \ge 1.25$) daily RTE spatial drift and spillover emergence improves health-zone forecasts, joint trajectory energy score, case presence, and trend scores over the identical no-RTE state-space model (`M0_StateSpace_NoRTE`).
3. **Leaderboard Benchmark:** The resulting 100%-coverage probabilistic system beats `BDBVHub-baseline`, `BDBV-dashboard-ensemble`, and all full-coverage competing models on headline WIS and Energy Score across all three geographic levels—while transparently checking exact shared-subset pairwise ratios against partial-coverage mechanistic models (`UQPSU-SEIHRD_CTMC`, `MOBS-GLEAM_BDBV`, `seabbs-foundation`).

# Test Protocol

Evaluated in Experiment 08 (`experiments/08_bdbv_leaderboard_push/`) using exact `scoringutils 2.3.0`-verified metrics (`src/scoring.jl`, verified to 4 significant digits against official `BDBVHub-baseline` JSON scores).

[^bdbv-data]: BDBV Modeling Hub dataset documentation.
[^exp07]: Experiment 07 vintage-aware BDBV backtest.
