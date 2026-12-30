---
type: Hypothesis
title: "H10: Conditional RTE Separates Genuine Zone-to-Zone Spillover from Shared Macro-Wave Phase"
description: Conditioning health-zone Rényi transfer entropy on leave-two-out national and parent-province epidemic wave phase prunes shared-wave confounding (especially long-range cross-province and symmetric edges), isolates geographically coherent local spillover corridors, and clarifies the trade-off between causal discovery and predictive coupling.
tags: [hypothesis, bdbv, conditional-rte, confounding, spatial-spillover, causal-discovery]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:10:00Z" }
sources:
  - id: exp02
    resource: /experiments/exp02-bdbv-spatial-flow.md
    title: "Exp 02: BDBV Spatial Information Flow"
  - id: exp09
    resource: /experiments/exp09-bdbv-kalman-mack-rte.md
    title: "Exp 09: Kalman-Mack Latent State-Space, Pipeline Throughput, and Causal EB-RTE vs. BDBV Leaderboard"
---

# Statement

Unconditional daily RTE on BDBV health zones ([Exp 02](/experiments/exp02-bdbv-spatial-flow.md), [Exp 09](/experiments/exp09-bdbv-kalman-mack-rte.md)) detects dense cross-province networks (`64%–67%` cross-province edges) and symmetric local pairs (`Mabalako <-> Vuhovi`), which could mix **true zone-to-zone spillover** with **shared macro-epidemic wave phase** or **synchronized reporting batches**.[^exp02][^exp09] Applying `conditional_renyi_te(X, Y, Z)` with strictly **leave-two-out** confounders $Z^{(-X,-Y)}$ tests three predictions:

1. **Macro-Wave Confounding Test:** Conditioning on 7-day smoothed leave-two-out national (`NatWave`) and parent-province (`ProvWave`) incidence will collapse a large fraction of unconditional long-range cross-province and symmetric edges, whereas raw daily national conditioning (`NatDaily`) tests whether confounding stems from slow epidemic wave phase versus single-day reporting-batch synchrony.
2. **Genuine Corridor Recovery:** Edges that survive **both** `NatWave` and `ProvWave` conditioning ($p \le 0.05$) will concentrate along geographically adjacent transport corridors in eastern DRC (e.g., `Mandima -> Mambasa -> Nia Nia`, `Bunia -> Butembo`, `Pawa -> Wamba`), with strong directional asymmetry.
3. **Causal Discovery vs. Forecasting Trade-Off:** Because 4-dimensional joint histograms (`54` cells for 2-bin $Z$) increase finite-sample variance (especially at $q = 0.5$) and remove leading macro-wave momentum that is useful for zero-drift forecasting, conditional RTE should be sharper for **causal interpretation** while its downstream forecasting impact on the 519-zone BDBV leaderboard must be tested explicitly against unconditional RTE.

# Test Protocol

Evaluated in [Exp 10](/experiments/exp10-bdbv-conditional-rte.md) (`experiments/10_bdbv_conditional_rte/run.jl`):
- **Part A:** 600 ordered pairs across the top 25 active health zones on mature finalized daily series (`2026-03-03`–`2026-12-13`, $N = 286$ days, `nboot = 150`, $h = 7$d) at $q \in \{1.0, 0.5\}$.
- **Part B:** Strictly causal 6-round BDBV Health-Zone leaderboard comparison (`N = 10,899` targets) inside the Exp 09 Kalman-Mack-throughput pipeline.

[^exp02]: Experiment 02 unconditional BDBV spatial RTE results.
[^exp09]: Experiment 09 strictly causal BDBV leaderboard benchmark.
