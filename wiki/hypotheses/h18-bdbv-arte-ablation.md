---
type: Hypothesis
title: "H18: Arimoto–Rényi TE, Mid-PIT Directional Sign, Step-Down Max-T, and Exceedance TE on BDBV Nowcasting & Forecasting"
description: Testing whether the five primitives ported from `arte` in v0.5.0—Arimoto–Rényi TE (q=0.5 and bulk-weighted q=2.0), per-target symmetric step-down max-T pruning, signed/positive-gated mid-PIT directional companions, and binary presence exceedance TE—improve strictly causal BDBV Modeling Hub nowcasting and forecasting beyond our Experiment 12 Ebola-renewal + de-waved JKS Shannon baseline.
tags: [hypothesis, bdbv, arimoto, arte, directional, mid-pit, thresholds, stepdown-maxt, forecasting, nowcasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-31T02:02:00Z" }
sources:
  - id: exp12
    resource: /experiments/exp12-bdbv-renewal-daily-multilag.md
    title: "Exp 12: Ebola Renewal Dynamics, Day-Level Nowcasting, and Multi-Lag/Accel RTE Ablation"
  - id: h12
    resource: /hypotheses/h12-bdbv-renewal-daily-multilag.md
    title: "H12: Day-Level Delay Nowcasting, Ebola Generation-Time Renewal Prior, and Multi-Lag/Acceleration De-Waved RTE"
---

# Statement

Following the `v0.5.0` port of five statistical primitives from `arte` into `RenyiTransferEntropy.jl` (`arimoto_te`, `exceedance_te`, `directional_te`, `stepdown_maxt`, `SeasonalAnomalyShift`, and the order-2 spherical Bayes-risk bridge), we test four specific mechanisms on the exact strictly causal [Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md) BDBV Modeling Hub benchmark (`6 rounds × 546 locations = 11,466 targets`, `as_of <= R - 4`, common random numbers):[^exp12][^h12]

1. **Order-2 Bulk Arimoto–Rényi TE (`q = 2.0`) vs. Tail (`q = 0.5`) and JKS Shannon (`q = 1.0`):** Because `arimoto_te` is strictly zero under conditional independence for all $q > 0$ and order-2 Arimoto TE maps directly to spherical proper-score Bayes-risk gain, de-waved `arimoto_te(q = 2.0)` should down-weight single-case reporting jitter and outperform both `q = 0.5` and JKS `q = 1.0` on incidence WIS and Energy Score.
2. **Signed Mid-PIT Directional Weighting (`directional_te`):** On de-waved excess log-share series $u_j(t)$, spatial wave migration creates negatively associated pairs where Zone A's share falls as Zone B's share rises (positive unsigned TE, negative directional sign). Multiplying coupling weights by the mid-PIT sign (`sign(dir_ij)`)—or gating to positive spillover—should prevent unsigned TE from pushing forecast drift in the wrong direction.
3. **Symmetric `stepdown_maxt` Pruning:** Family-wise per-target pruning (`p_stepdown <= 0.20`) will sharply sparsify the coupling graph; we test whether this helps or hurts predictive variance relative to mild `z >= 1.15` pooling.
4. **Binary Presence Exceedance TE (`exceedance_te(..., threshold = 1.0)`):** Driving re-emergence hazards with exact binary presence exceedance TE ($E_1 = \mathbf{1}(X_7 \ge 1)$) should specifically sharpen Presence Brier and Log Score.

# Test Protocol

Evaluated in [Exp 18](/experiments/exp18-bdbv-arte-ablation.md) (`experiments/18_bdbv_arte_ablation/run.jl`) across 12 strictly causal configurations on both the Exp 12 Ebola-renewal state-space base and the non-renewal base.

[^exp12]: Experiment 12 BDBV renewal and de-waved RTE ablation.
[^h12]: Hypothesis H12 on BDBV renewal prior and multi-lag RTE.
