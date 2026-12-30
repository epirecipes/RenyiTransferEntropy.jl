---
type: Hypothesis
title: "H11: Isolated Ablation of Five RTE Forecasting and Nowcasting Mechanisms"
description: Single-factor and leave-one-out ablation across all three BDBV Hub levels isolates which of five Exp 10-derived mechanisms—explicit macro-wave drift, de-waved 3D RTE vs. bin-free Gaussian-copula conditional TE, reporting-speed-weighted lag-aware cross-location nowcasting, role-matched multi-q presence/magnitude coupling, and two-level spatial covariance—genuinely improve probabilistic nowcasting and forecasting.
tags: [hypothesis, bdbv, ablation, dewaved-rte, gaussian-copula, nowcasting, multi-q, covariance]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:22:00Z" }
sources:
  - id: exp09
    resource: /experiments/exp09-bdbv-kalman-mack-rte.md
    title: "Exp 09: Kalman-Mack Latent State-Space, Pipeline Throughput, and Causal EB-RTE vs. BDBV Leaderboard"
  - id: exp10
    resource: /experiments/exp10-bdbv-conditional-rte.md
    title: "Exp 10: Conditional RTE — Separating Zone-to-Zone Spillover from Shared Macro-Wave Phase"
---

# Statement

Diagnosing why 4D discrete `conditional_renyi_te` pruned 86% of macro-wave confounding yet underperformed unconditional 3D RTE in [Exp 10](/experiments/exp10-bdbv-conditional-rte.md) suggested five distinct mechanisms for improving RTE-driven forecasting and nowcasting:[^exp09][^exp10]

1. **Clue 1 — Explicit Hierarchical Macro-Wave Drift (`F1a`/`F1b`):** Adding an explicit parent-province/national macro-wave growth term so local conditional RTE only models excess local residuals.
2. **Clue 2 — Breaking the 4D Histogram Bottleneck (`F2a`/`F2b`):**
   - `F2a`: **De-waved 3D RTE** — normalizing each location's 7-day rolling incidence by its parent macro wave ($\log((X_{7\text{d}} + 0.25)/(\bar{Z}_{\text{macro},7\text{d}} + 1.0))$) *before* 3D `QuantileBins(3)` discretization (preserving 27-cell sample efficiency while stripping shared macro-wave phase).
   - `F2b`: **Bin-free Gaussian-Copula Conditional TE** — exact closed-form conditional TE on rank-normal marginals with `CircularShift(14)` surrogates.
3. **Clue 3 — Reporting-Speed-Weighted Cross-Location Nowcasting (`F3`):** Using lag-aware spatial RTE (`target_lag = 7d`) weighted by source-to-target completeness ratio ($\hat{p}_{\text{src}} / \hat{p}_{\text{dst}}$) so faster-reporting upstream hubs inform slower-reporting downstream nowcasts.
4. **Clue 4 — Role-Matched Multi-$q$ Coupling (`F4`):** Pairing de-waved $q = 0.5$ RTE specifically for rare-event `Presence` emergence floors with $q = 1.0$ for magnitude evolution.
5. **Clue 5 — Two-Level Spatial Covariance (`F5`):** Replacing dense unconditional innovation correlation with an explicit parent-province/national latent shock plus sparse conditional-RTE local spillover shocks.

# Test Protocol

Evaluated in [Exp 11](/experiments/exp11-bdbv-rte-ablations.md) (`experiments/11_bdbv_rte_ablations/run.jl`) using **exact common random numbers**, strict causality (`as_of <= R - 4`), single-factor ablations against identical `A0_NoRTE` and `A1_Uncond_RTE_q10` references, combined models (`C1`/`C2`), and leave-one-out verification across all 3 BDBV levels (Country, Province, Health Zone) and all 4 official endpoints.

[^exp09]: Experiment 09 baseline Kalman-Mack-throughput RTE pipeline.
[^exp10]: Experiment 10 conditional RTE discovery and forecasting diagnosis.
