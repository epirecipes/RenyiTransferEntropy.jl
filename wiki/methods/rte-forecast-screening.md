---
type: Method
title: RTE-Guided Forecast Screening
description: Protocol for selecting lagged covariates across the Rényi q-spectrum under real-world reporting delays for out-of-sample forecasting.
tags: [forecasting, feature-selection, reporting-lag, renyi]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:12:00Z" }
sources:
  - id: rte-def
    resource: /methods/renyi-transfer-entropy.md
    title: Rényi Transfer Entropy
---

# Forecast-Aligned Transfer Entropy

In real-time forecasting at origin $t$ for target horizon $h \ge 1$, the target $Y$ may be subject to a reporting delay $\delta_Y \ge 0$ (for example, $\delta_Y = 3$ days in [NHS-EAD Forecast](/datasets/nhs-ead-forecast.md), or partial right-truncation in [BDBV Modeling Hub](/datasets/bdbv-modeling-hub.md)).

To prevent look-ahead leakage during feature screening, all RTE scores must condition only on the **actually available** target history $Y_{t-\delta_Y}^{(k)}$ and available covariate history $X_t^{(l)}$:

$$T^R_{X \to Y}(q;\, k, l, h, \delta_Y) = H_q\!\left(Y_{t+h} \mid Y_{t-\delta_Y}^{(k)}\right) - H_q\!\left(Y_{t+h} \mid Y_{t-\delta_Y}^{(k)}, X_t^{(l)}\right)$$

Notice that when $\delta_Y > 0$, covariates observed up to time $t$ bridge the "information gap" between $t - \delta_Y$ and $t + h$, making directed information flow from $X_t$ to $Y_{t+h}$ especially valuable for short-horizon forecasting.[^rte-def]

# Screening Protocol

1. **Strict temporal split:** Compute all discretization bin edges, surrogate distributions, and RTE screening scores strictly on the training window (never on the assessment window).
2. **Macro-wave de-waving & bin-free conditional screening:** When panels share a strong seasonal or epidemic wave $Z_t$, strip shared wave confounding *prior* to 3D discretization via `dewaved_renyi_te` (`mode=:log_share` for epidemic counts, `mode=:residual` for continuous operational/meteorological series) or apply bin-free continuous rank-normal `gcopula_conditional_te(..., target_lag=δ_Y)` to avoid 4D histogram sparsity.
3. **Multi-$q$ comparison:** Rank candidate predictors by effective RTE $\mathrm{ET}^R_{X \to Y}(q;\, h, \delta_Y)$ at tail-weighted ($q = 0.5$), Shannon ($q = 1.0$), and mode-weighted ($q = 1.5$ or $2.0$) orders, alongside linear correlation $|\rho(X_t, Y_{t+h})|$ and reverse-direction control $\mathrm{ET}^R_{Y \to X}(q)$.
4. **Lag-bridging nowcasting & downstream forecaster:** Where $\delta_Y > 0$, bridge the reporting gap using causal `mack_chain_ladder` + `throughput_adjust` (for right-truncated counts) or an RTE-screened lag-0 nowcaster (for fixed-delay targets), then fit identical regularized forecasters (e.g., Ridge ARX or `renewal_convolve` state-space models) and compare out-of-sample MSE, top-decile Tail-MSE, and probabilistic `score_wis`.

[^rte-def]: Internal method definition in Rényi Transfer Entropy.
