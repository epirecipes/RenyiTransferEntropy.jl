---
okf_version: "0.3"
title: Rényi Transfer Entropy for Epidemic and Health-System Forecasting
description: Research wiki documenting RenyiTransferEntropy.jl methods, datasets (BDBV-Modeling-Hub, NHS-EAD-forecast, panelPomp UK measles, and Project Tycho Level 2), structured hypotheses, reproducible experiments, and forecasting findings.
license: MIT
---

# Methods

* [Rényi Transfer Entropy](methods/renyi-transfer-entropy.md) - Jizba escort-distribution formulation, conditional RTE, effective RTE, and negative-RTE interpretation.
* [Discretization and Surrogates](methods/discretization-and-surrogates.md) - Encoders for skewed/zero-inflated series and autocorrelation/seasonality-preserving null models.
* [RTE-Guided Forecast Screening](methods/rte-forecast-screening.md) - Lag-aware predictor selection across the Rényi $q$-spectrum under reporting lags.
* [Associations.jl Package Extension](methods/associations-extension.md) - Zero-cost Julia weak-dependency extension bridging continuous k-NN and binning estimators from `Associations.jl`.

# Datasets

* [BDBV Modeling Hub](datasets/bdbv-modeling-hub.md) - 2026 DRC Bundibugyo Ebola outbreak target time series, daily onset counts, and province reporting delays.
* [NHS-EAD Forecast](datasets/nhs-ead-forecast.md) - Bristol NHS daily Estimated Avoidable Deaths and 220+ near-real-time hospital and operational predictors.
* [UK Measles (panelPomp)](datasets/uk-measles.md) - Pre-vaccination weekly measles cases, annual demographics, and coordinates for 362 towns and cities in England and Wales (1944–1965).
* [Project Tycho Level 2 (US 1888–2014)](datasets/project-tycho.md) - Standardized historical weekly US state and city counts across 112 disease-event-scale series groups (Poliomyelitis, Smallpox, Hepatitis A, Pneumonia & Influenza, Scarlet Fever, Measles; Zenodo `10.5281/zenodo.12608994`).

# Hypotheses

* [H1: Synthetic Calibration and Tail Recovery](hypotheses/h1-synthetic-calibration.md) - Can RTE recover nonlinear/tail forcing while suppressing shared-seasonality false positives?
* [H2: BDBV Spatial Information Flow](hypotheses/h2-bdbv-spatial-flow.md) - Do core outbreak provinces and health zones exhibit directed tail-sensitive RTE to peripheral regions?
* [H3: BDBV Reporting Delays and Forecast Gain](hypotheses/h3-bdbv-forecast-gain.md) - Do RTE-identified leading locations or delay signals improve short-term BDBV case forecasts?
* [H4: NHS-EAD Tail-Weighted Predictor Screening](hypotheses/h4-nhs-ead-tail-screening.md) - Does lag-aware RTE ($q < 1$ vs. $q = 1$ vs. $q > 1$) identify stronger operational precursors of avoidable deaths than linear correlation?
* [H5: NHS-EAD Out-of-Sample Forecast Gain](hypotheses/h5-nhs-ead-forecast-gain.md) - Does RTE-based predictor screening reduce 1–5d and 6–10d MSE on the NHS-EAD assessment period?
* [H6: Nonlinear Forecasters Unlock High-RTE Low-Correlation Signals](hypotheses/h6-nhs-ead-nonlinear.md) - Do spline GAM-Ridge or GBM models on RTE-screened predictors beat linear Ridge?
* [H7: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting](hypotheses/h7-bdbv-vintage-nowcast.md) - Does causal chain-ladder nowcasting paired with RTE spatial screening improve real-time `as_of` BDBV forecasts?
* [H8: Probabilistic Bayesian State-Space RTE Nowcasting Against the BDBV Leaderboard](hypotheses/h8-bdbv-leaderboard-push.md) - Can Bayesian state-space nowcasting + causal RTE beat all metrics on the official BDBV leaderboard?
* [H9: Kalman-Mack Latent State-Space, Real-Time Pipeline Throughput, and Causal Empirical-Bayes RTE](hypotheses/h9-bdbv-kalman-mack-rte.md) - Can Mack cumulative variance, Kalman prediction variance, real-time pipeline throughput, and causal EB-RTE hazards push BDBV nowcasting and spatial forecasting even further?
* [H10: Conditional RTE Separates Genuine Zone-to-Zone Spillover from Shared Macro-Wave Phase](hypotheses/h10-bdbv-conditional-rte.md) - Which BDBV health-zone RTE links survive conditioning on leave-two-out national and parent-province epidemic wave phase?
* [H11: Isolated Ablation of Five RTE Forecasting and Nowcasting Mechanisms](hypotheses/h11-bdbv-rte-ablations.md) - Which of five Exp 10-derived RTE upgrades genuinely improve BDBV nowcasting and forecasting under strict single-factor and leave-one-out ablation?
* [H12: Day-Level Delay Nowcasting, Ebola Generation-Time Renewal Prior, and Multi-Lag/Acceleration De-Waved RTE](hypotheses/h12-bdbv-renewal-daily-multilag.md) - Do day-level block nowcasting, Ebola generation-time renewal dynamics, or multi-lag/acceleration de-waved RTE push BDBV performance further?
* [H13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcast-Bridging on NHS-EAD](hypotheses/h13-nhs-ead-dewaved-gcopula.md) - Do de-waved RTE, bin-free Gaussian-copula conditional TE, and lag-3 operational nowcasting separate acute hospital triggers from winter co-seasonality and improve NHS-EAD forecasts?
* [H14: Predictive Spatial Flows, CCS Hierarchy, and Out-of-Sample Forecasting in UK Measles](hypotheses/h14-uk-measles-spatial-rte.md) - Does RTE recover the Grenfell–Bjørnstad CCS hub hierarchy and gravity-model distance decay in `panelPomp::uk_measles`, distinguish exogenous seasonality from endogenous-mediator conditioning, and improve spatial forecasts and fadeout re-introduction?
* [H15: Cross-Disease RTE Suitability Survey Across Project Tycho Level 2](hypotheses/h15-tycho-rte-survey.md) - Which Project Tycho US disease panels (Poliomyelitis, Pneumonia & Influenza, Smallpox, Hepatitis A, Scarlet Fever, Measles, and within-city multi-pathogen series) provide the strongest spatial flow and strictly nested forecasting benchmarks for RTE?
* [H16: Nonparametric Uncertainty Bounds, Directional Probabilities, and Flow-Weighted Forecasting for Rényi TE](hypotheses/h16-nonparametric-te-uncertainty.md) - Do fully nonparametric bootstrap, Block Bayesian Bootstrap, tempered Dirichlet, and Gaussian-copula PIP bounds yield calibrated coverage, directional/topology uncertainty, structural-break diagnostics, and improved out-of-sample forecasting?
* [H17: Block-BCa vs. Pivotal Bootstraps and Coupled Bayesian Context Tree (BCT) Intervals for Transfer Entropy](hypotheses/h17-bca-and-bct-intervals.md) - Does Efron's Block-BCa improve coverage over pivotal block bootstraps, and do coupled single-tree Bayesian Context Trees (BCT) solve variable-memory lag uncertainty with exact surrogate-free Bayes Factors?
* [H18: Arimoto–Rényi TE, Mid-PIT Directional Sign, Step-Down Max-T, and Exceedance TE on BDBV Nowcasting & Forecasting](hypotheses/h18-bdbv-arte-ablation.md) - Do the `arte`-ported v0.5.0 primitives (bulk Arimoto $q=2.0$, signed mid-PIT direction, step-down max-T, and presence exceedance TE) improve strictly causal BDBV nowcasting and forecasting beyond our Exp 12 renewal + JKS baseline?

# Experiments

* [Experiments Index](experiments/index.md) - Eighteen reproducible hypothesis-driven experiments stored under `/experiments/`.

# Findings

* [Forecasting Synthesis](findings/forecasting-synthesis.md) - Cross-dataset synthesis of when Rényi transfer entropy helps—and where it fails—in infectious disease and health-system forecasting.
