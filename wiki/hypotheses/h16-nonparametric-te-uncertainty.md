---
type: Hypothesis
title: "H16: Nonparametric Uncertainty Bounds, Directional Probabilities, and Flow-Weighted Forecasting for Rényi TE"
description: Nonparametric uncertainty quantification for Rényi and Gaussian-copula transfer entropy—via joint Season-Block Bootstrap, Block Bayesian Bootstrap, N_eff-tempered Dirichlet posteriors, and analytic Fisher-z/BIC Posterior Inclusion Probabilities (PIPs)—delivers calibrated interval coverage (requiring bias-corrected pivotal intervals for q < 1), distinguishes unidirectional vs. bidirectional corridors, detects non-stationary regime shifts, and improves out-of-sample forecasting when used to weight or screen spatial predictors.
tags: [hypothesis, uncertainty, bootstrap, bayesian-bootstrap, dirichlet, bayes-factor, pip, coverage, forecasting, tycho]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T20:00:00Z" }
sources:
  - id: exp15
    resource: /experiments/exp15-tycho-rte-survey.md
    title: "Exp 15: Project Tycho Level 2 Multi-Disease RTE Suitability Survey"
  - id: rte-method
    resource: /methods/renyi-transfer-entropy.md
    title: "Rényi Transfer Entropy"
---

# Statement

Standard surrogate testing for transfer entropy only assesses the sharp null $H_0: T^R = 0$ without attaching nonparametric uncertainty to causal-flow magnitude, net directionality, or network topology.[^rte-method][^exp15] Evaluating four fully nonparametric uncertainty methods—**Dirichlet posteriors (`Dirichlet_Raw`, `Dirichlet_Neff`)**, **Joint Season-Block Bootstrap (`SeasonBlockBoot`)**, **Block Bayesian Bootstrap (`BlockBayesBoot`)**, and **Gaussian-Copula $N_{\text{eff}}$ Fisher-$z$ / BIC Posterior Inclusion Probabilities (`GCop_FisherNeff` / `PIP`)**—without fitting parametric epidemic dynamics:

1. **Order-Dependent Finite-Sample Bias Requires Pivotal / Bias-Corrected Intervals at $q < 1$:** On stationary autocorrelated seasonal dynamics, naive percentile intervals from both Dirichlet and block bootstraps will severely under-cover at $q = 0.5$ due to amplified upward finite-sample bias in sparse tail bins, whereas bias-corrected (pivotal) intervals will rescue coverage. At $q \ge 1$ and continuous `GCop`, block resampling and $N_{\text{eff}}$-adjusted Fisher-$z$ intervals will approach nominal 95% coverage while maintaining calibrated null false-positive and directional-error rates.
2. **Coherent Joint-Season Posteriors Separate Unidirectional Waves from Symmetric Coupling:** Resampling aligned 52-week seasons jointly across all locations yields calibrated credible intervals on network summaries ($\rho_S(\text{Net}, \text{Lat})$, $\rho_S(\text{Net}, \log \text{Vol})$), edge top-$K$ stability, and pairwise directional probabilities $P(T_{i\to j} > T_{j\to i} \mid \text{data})$ that distinguish genuine unidirectional conduits from strong but bidirectional neighbor pairs.
3. **Out-of-Epoch CI Exceedance Detects Structural Non-Stationarity:** Comparing held-out epoch TE against training-epoch 95% Block-Bayesian-Bootstrap CIs separates finite-sample uncertainty from structural network rewiring (e.g., US Hepatitis A's post-1986 regime shift).
4. **Uncertainty-Weighted Spatial Screening Improves Out-of-Sample Forecasting:** Weighting spatial neighbors smoothly by Bayesian `PIP` (`GCop_PIP_Wt`) or screening via the Block-Bayesian-Bootstrap lower confidence bound (`BBB_LCB`) will beat hard top-$K$ point-estimate screening on strongly coupled panels (`Polio`, `P&I`) and curb non-stationary overfitting on `Hepatitis A`.

# Test Protocol

Evaluated standalone in [Exp 16](/experiments/exp16-nonparametric-te-uncertainty.md) (`experiments/16_nonparametric_te_uncertainty/run.jl`) without modifying `RenyiTransferEntropy.jl` core source.

[^exp15]: Project Tycho Level 2 spatial & cross-disease survey.
[^rte-method]: Core Jizba escort Rényi transfer entropy definition.
