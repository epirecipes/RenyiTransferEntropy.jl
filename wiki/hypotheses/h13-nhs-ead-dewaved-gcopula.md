---
type: Hypothesis
title: "H13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcast-Bridging on NHS-EAD"
description: Applying our newly integrated package methods—dewaved_renyi_te, gcopula_conditional_te, and explicit lag-3-to-day-0 operational nowcasting—separates genuine acute hospital bottleneck triggers from winter co-seasonality proxies across all 269 NHS-EAD features and improves out-of-sample 1–10d MSE, top-decile Tail-MSE, and probabilistic WIS.
tags: [hypothesis, nhs-ead, dewaved-rte, gaussian-copula, nowcasting, reporting-lag, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:48:00Z" }
sources:
  - id: nhs-data
    resource: /datasets/nhs-ead-forecast.md
    title: NHS-EAD Forecast
  - id: exp05
    resource: /experiments/exp05-nhs-ead-forecasting.md
    title: "Exp 05: NHS-EAD Out-of-Sample Forecasting Benchmark"
  - id: exp11
    resource: /experiments/exp11-bdbv-rte-ablations.md
    title: "Exp 11: Strict Single-Factor and Leave-One-Out Ablation of Five RTE Mechanisms"
---

# Statement

Transferring the core breakthroughs proven on BDBV in [Exp 10](/experiments/exp10-bdbv-conditional-rte.md)–[Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md) back to the 269-feature Bristol [NHS-EAD Forecast](/datasets/nhs-ead-forecast.md) dataset (under its fixed 3-day reporting lag $\delta_Y = 3$ and official 131-window winter-surge assessment period):[^nhs-data][^exp05][^exp11]

1. **Confounding Separation (`dewaved_renyi_te` & `gcopula_conditional_te`):** Because hospital metrics share a strong winter congestion wave ($r = 0.563$ with dev EAD), de-waving against a strictly causal 28-day hospital-wide congestion index (`mode=:residual`) and applying bin-free `gcopula_conditional_te(..., target_lag=3)` will collapse non-causal winter co-seasonal proxies while retaining genuine acute adult hospital bottleneck triggers.
2. **Horizon-Specific Screening Skill:** De-waved RTE (`q = 0.5 / 1.0`) will outperform unconditional RTE and Pearson correlation on medium-horizon (`6–10d`) structural persistence, while bin-free `gcopula_conditional_te` and `Uncond_RTE_q20` will sharpen short-horizon (`1–5d`) acute surge forecasts.
3. **Lag-3 $\to$ Day-0 Operational Nowcast Bridging:** Explicitly nowcasting the unseen current-day harm $Y_D$ from midday operational predictors (bridging the 3-day reporting lag) and feeding $\hat{Y}_D$ into the 1–10d Ridge forecaster will reduce top-decile Tail-MSE and strictly causal probabilistic WIS.

# Test Protocol

Evaluated in [Exp 13](/experiments/exp13-nhs-ead-dewaved-gcopula.md) (`experiments/13_nhs_ead_dewaved_gcopula/run.jl`) using strictly dev-only (`1..930`) screening, congestion-wave orientation, and $\lambda$ tuning, evaluated on the official 131 sliding 10-day assessment windows (`2025-10-01`–`2026-02-17`).

[^nhs-data]: NHS-EAD Forecast dataset profile.
[^exp05]: Experiment 05 official 131-window NHS-EAD linear forecasting benchmark.
[^exp11]: Experiment 11 de-waved 3D RTE and Gaussian-copula conditional TE ablation.
