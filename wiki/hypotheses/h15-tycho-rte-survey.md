---
type: Hypothesis
title: "H15: Cross-Disease RTE Suitability Survey Across Project Tycho Level 2"
description: Across six distinct US spatial disease panels (Poliomyelitis, Smallpox, Hepatitis A, Pneumonia & Influenza, Scarlet Fever, Measles) and a 12-city four-pathogen panel from Project Tycho Level 2 (1920–2004), Rényi transfer entropy's spatial discovery power, geographic distance decay, latitudinal wave sensitivity, and strictly nested forecasting gain vary systematically with seasonal confounding strength, zero-inflation, and multi-year wave locality.
tags: [hypothesis, tycho, poliomyelitis, smallpox, hepatitis-a, scarlet-fever, measles, influenza, cross-disease, spatial-flow]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T18:08:00Z" }
sources:
  - id: tycho-data
    resource: /datasets/project-tycho.md
    title: "Project Tycho Level 2 (US 1888–2014)"
  - id: exp14
    resource: /experiments/exp14-uk-measles-spatial-rte.md
    title: "Exp 14: UK Measles Spatial RTE Flows, CCS Hierarchy, Gravity Law, and Out-of-Sample Forecasting"
---

# Statement

Evaluating six diverse US spatial disease panels (`polio_state`, `smallpox_state`, `hepa_state`, `pi_city`, `scarlet_state`, `measles_state`; 20 locations = 380 ordered pairs each at $h = 2$ weeks) plus a 12-city × 4-pathogen within-city panel (`1920–1945`) from [Project Tycho Level 2](/datasets/project-tycho.md) using `RenyiTransferEntropy.jl v0.2.0` (`ConditionalShuffle()`, calendar-aligned `BlockShuffle(52)`, overlap-free `dewaved_renyi_te`, `gcopula_conditional_te`, BH FDR control, and strictly nested forecasting):[^tycho-data][^exp14]

1. **Low-Seasonality Regional Waves (`Hepatitis A`, `Smallpox`) Yield the Cleanest Unconfounded Spatial RTE:** Because weakly seasonal diseases suffer minimal shared-calendar confounding, RTE will uncover substantially stronger geographic distance decay ($r(\mathrm{eTE}, \log d)$) and near-neighbor enrichment (`< 600 km` vs. `>= 600 km`) than highly seasonal endemic diseases (`Measles`, `Scarlet Fever`).
2. **Directional Latitudinal & Outbreak-Tail Signatures (`Poliomyelitis`, `Smallpox`):** Pre-vaccine US Poliomyelitis will exhibit a clear **South $\to$ North** latitudinal net-outflow gradient ($\rho_S(\text{Net}, \text{Lat}) < 0$) and strong geographic decay, while zero-inflated `Smallpox` and `Polio` will test whether tail-weighted $q = 0.5$ (`HurdleBins` + `ConditionalShuffle`) adds value beyond Shannon $q = 1.0$.
3. **Cross-Disease Seasonal Falsification (`12 US Cities`, 1920–1945):** Naive `IIDShuffle` will falsely flag strong coupling among `{Measles, Scarlet Fever, Whooping Cough, Diphtheria}` within the same cities, whereas calendar-phase `ConditionalShuffle()` and deseasonalized `gcopula_conditional_te` (`BlockShuffle(52)`) will prune shared school-term seasonality and isolate any replicable lagged cross-pathogen signal.
4. **Regime-Dependent Strictly Nested Forecasting Gain:** Under strictly nested two-stage spatial Ridge (`70/30` split, inner `75/25` screening and $\lambda_{\text{sp}}$ tuning), spatial RTE will deliver its strongest out-of-sample `LogMSE` gains on diseases with genuine regional travelling waves and low seasonal predictability.

# Test Protocol

Evaluated standalone in [Exp 15](/experiments/exp15-tycho-rte-survey.md) (`experiments/15_tycho_rte_survey/prepare_panels.py` + `run.jl`) without modifying `RenyiTransferEntropy.jl` core source.

[^tycho-data]: Project Tycho Level 2 dataset profile.
[^exp14]: Experiment 14 UK measles spatial RTE benchmark.
