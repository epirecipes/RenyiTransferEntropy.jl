---
type: Hypothesis
title: "H19: v0.6.0 ARTE in Hybrid JEPA + TriParadigm BDBV Ensembles and NHS-EAD Surge Forecasting"
description: Testing (a) whether upgrading the Renyi member inside zero-leakage TriParadigm (JEPA + DSA + Renyi) on BDBV with v0.6.0 Arimoto q=2.0 + continuous-residualized signed mid-PIT directional_te closes the gap with standalone EpiJEPA, and (b) whether v0.6.0 Arimoto, Exceedance Q85, Mid-PIT, and disjoint-X BCT PIP screening improve 131-window NHS-EAD surge forecasting.
tags: [hypothesis, bdbv, nhs-ead, arimoto, arte, directional, thresholds, bct, jepa, triparadigm, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-31T07:05:00Z" }
sources:
  - id: exp18
    resource: /experiments/exp18-bdbv-arte-ablation.md
    title: "Exp 18: Does Porting `arte` (v0.5.0) Improve BDBV Nowcasting & Forecasting?"
  - id: exp13
    resource: /experiments/exp13-nhs-ead-dewaved-gcopula.md
    title: "Exp 13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcasting on NHS-EAD"
---

# Statement

Following `RenyiTransferEntropy.jl v0.6.0` (continuous-residualized `directional_te`, exact disjoint-$X$ BCT `log_bf10`/`pip`, `fit_ridge(...; standardize = false)` differential ridge shrinkage), we test two cross-benchmark operational hypotheses:[^exp18][^exp13]

1. **H19A (BDBV Hybrid `TriParadigm` + `v0.6.0` ARTE):** Grafting `v0.6.0` `arimoto_te(q = 2.0)` + continuous-residualized `directional_te(residualize_y = true)` onto the strictly zero-tuning `Renyi-D2-NoLeak` base (`Renyi-D2-NoLeak-ARTE`) and combining with `EpiJEPA` (`JEPA-v21/v20`) and `DSA-rt_unified` via strictly causal minimax Hedge (`PreqQuant`) and Schaake-coupled Vincentized `QuantPool` will preserve bit-for-bit causal invariance (`+9,999` post-`as_of` audit) while improving multi-scale BDBV scores over standalone `EpiJEPA` on the Hub-Only tier and Health Zones.
2. **H19B (NHS-EAD Surge Forecasting with `v0.6.0` ARTE, Exceedance Q85, and Disjoint BCT PIP):** Screening the 269 NHS-EAD operational covariates strictly on dev (`1..930`) with `arimoto_te(q = 2.0)`, upper-tail surge `exceedance_te(Q85)`, continuous-residualized `directional_te`, and disjoint-$X$ `bct_te_uncertainty` (`log_bf10`/`pip`) will identify distinct acute/staffing surge triggers and improve 1–5d MSE, Day-0 nowcasting, and 6–10d extreme tail MSE beyond Experiment 13's `S10_RTEq20_K10_PlusNC` benchmark.

# Test Protocol

Evaluated in [Exp 19](/experiments/exp19-rte-jepa-hybrid-and-nhs-arte.md) (`experiments/19_rte_jepa_hybrid_and_nhs_arte/`) across all 9 official BDBV rounds (`546` locations, `as_of <= R - 4`) and all `131` official SPHERE-PPL NHS-EAD assessment windows.

[^exp18]: Experiment 18 BDBV ARTE ablation.
[^exp13]: Experiment 13 NHS-EAD de-waved RTE, Gaussian-copula TE, and lag-3 nowcasting benchmark.
