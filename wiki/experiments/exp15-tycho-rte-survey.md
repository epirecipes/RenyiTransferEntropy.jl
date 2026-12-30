---
type: Experiment
title: "Exp 15: Project Tycho Level 2 Multi-Disease RTE Suitability Survey"
description: Standalone cross-disease benchmark across six US spatial panels (Poliomyelitis, Smallpox, Hepatitis A, Pneumonia & Influenza, Scarlet Fever, Measles) plus a 12-city four-pathogen panel from Project Tycho Level 2 (1920–2004), identifying US Poliomyelitis, CDC 122-Cities Pneumonia & Influenza, and US Scarlet Fever as premier RTE datasets while demonstrating cross-disease seasonal falsification.
tags: [experiment, tycho, poliomyelitis, smallpox, hepatitis-a, influenza, scarlet-fever, measles, cross-disease, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T18:10:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T18:04:00Z" }
sources:
  - id: h15
    resource: /hypotheses/h15-tycho-rte-survey.md
    title: "H15: Cross-Disease RTE Suitability Survey Across Project Tycho Level 2"
  - id: tycho-data
    resource: /datasets/project-tycho.md
    title: "Project Tycho Level 2 (US 1888–2014)"
  - id: exp14
    resource: /experiments/exp14-uk-measles-spatial-rte.md
    title: "Exp 14: UK Measles Spatial RTE Flows, CCS Hierarchy, Gravity Law, and Out-of-Sample Forecasting"
---

# Setup

- **Scripts:** `experiments/15_tycho_rte_survey/prepare_panels.py` (extracts 6 gap-preserving 20-location weekly spatial panels + 12-city × 4-pathogen panel from `data/tycho/ProjectTycho_Level2_v1.1.0.csv` into `data/tycho/panels/`) and `experiments/15_tycho_rte_survey/run.jl` (standalone benchmark using `RenyiTransferEntropy.jl v0.2.0` without modifying `src/`).
- **Part A (Spatial RTE Suitability, $h = 2$ weeks, 20 locs = 380 ordered pairs per disease, `nboot = 99`, BH FDR $q \le 0.05$):** Evaluates `CondPhase_q05` & `CondPhase_q10` (4-bin `dayofyear` calendar phase + `ConditionalShuffle()`), `Deseas_GCop` (`P_yr = 365.25/7` Fourier anomalies + `BlockShuffle(52)`), overlap-free `Dewaved_q10` (`smooth_window = 2 <= h`, `leave_two_out = true`), and `GCop_CondAgg` (conditioned on leave-two-out aggregate total). Validates purely against geographic coordinates never shown to the estimators: distance decay $r(\mathrm{eTE}, \log d)$, `< 600 km` near/far enrichment, latitudinal wave direction $\rho_S(\text{Net}, \text{Lat})$, and volume correlation $\rho_S(\text{Net}, \log \text{Vol})$.[^tycho-data][^h15]
- **Part B (Cross-Disease Within-City Falsification, 12 US Cities, 1920–1945, $h \in \{2, 4\}$ weeks):** Tests all 12 directed pairs among `{Measles, Scarlet Fever, Pertussis, Diphtheria}` across 12 major US cities under naive `IIDShuffle` vs. `CondPhase` (`ConditionalShuffle`) vs. `Deseas_GCop` (`BlockShuffle(52)`).
- **Part C (Strictly Nested Two-Stage Spatial Forecasting, 70/30 split, $h \in \{2, 4\}$ weeks):** Inner 75/25 training split strictly refits screening, Fourier deseasonalization, and $\lambda_{\text{sp}}$ before held-out evaluation on truly observed (non-missing) test targets across `AR_Seasonal`, `GeoNearest`, `Pearson`, `Tail_q05`, `Dewaved_q10`, and `Deseas_GCop`.

# Results

## Part A: Spatial Flow Discovery & Geographic Validation ($h = 2$ Weeks, 380 Pairs Each)

| Panel (Window, Wks) | Seas $R^2$ | Zero% | Best Spatial Estimator | BH-FDR $\le 0.05$ | $r(\mathrm{eTE}, \log d)$ | Near/Far (`<600km`) | $\rho_S(\text{Net}, \text{Lat})$ | $\rho_S(\text{Net}, \text{Vol})$ | Top `GCop_CondAgg` Corridors |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| **`polio_state`** (1930–55, 1,355w) | 0.392 | 27.7% | `GCop_CondAgg` / `Deseas_GCop` | **111 / 380** (`368` des) | **`-0.500`** (`-0.518` dew) | **`4.48×`** (`5.36×` dew) | **`-0.865`** (South $\to$ North!) | `-0.214` | `TX->OK` (427km), `MS->AR` (383km), `AL->GA` (320km) |
| **`hepa_state`** (1966–94, 1,469w) | **0.011** | 0.0% | `Deseas_GCop` / `CondPhase_q10` | **112 / 380** (`209` q10) | **`-0.573`** | **`2.64×`** (`2.75×` agg) | `+0.135` | `+0.120` | `TN->FL`, `TN->MI`, `MI->OH` (486km) |
| **`scarlet_state`** (1928–51, 1,249w) | 0.564 | 0.1% | `Deseas_GCop` / `CondPhase_q05` | **265 / 380** (`179` q05) | **`-0.431`** (`-0.366` q05) | `1.90×` | `-0.612` (`q05`) | `+0.478` (`des`) | `WV->IL`, `WV->WI`, `KS->MO` (590km) |
| **`pi_city`** (1968–04, 1,930w) | 0.074 | 0.0% | `Dewaved_q10` / `Deseas_GCop` | **153 / 380** (`174` des) | `-0.099` (`+0.196` des) | `1.40×` (non-local air hubs) | `+0.417` | **`+0.549`** | `Minneapolis->Dayton`, `Baltimore->Dayton` |
| **`measles_state`** (1928–62, 1,827w) | 0.550 | 0.2% | `CondPhase_q10` | 256 / 380 | `-0.361` | `1.59×` (`2.77×` des) | `-0.044` | `+0.445` (`agg`) | `WA->OR` (439km), long-range sync |
| **`smallpox_state`** (1920–41, 1,120w) | 0.157 | 38.4% | `CondPhase_q10` | 202 / 380 | `-0.178` (`-0.261` agg) | `1.57×` (`2.15×` des) | `+0.579` | `+0.460` | `MI->IN` (451km) |

## Part B: Cross-Disease Within-City Falsification (12 US Cities, 1920–1945)

| Pair ($h = 4$ wks) | Naive `IIDShuffle` | `CondPhase q=1.0` | `CondPhase q=0.5` | `Deseas_GCop` (`BlockShuffle(52)`) | Mean `GCop` Net |
|---|---:|---:|---:|---:|---:|
| `Measles -> Scarlet` | **12 / 12** | 11 / 12 | 8 / 12 | **3 / 12** | `+0.00209` |
| `Scarlet -> Measles` | **12 / 12** | 10 / 12 | 5 / 12 | **1 / 12** | `-0.00191` |
| `Scarlet -> Diphtheria` | **10 / 12** | 7 / 12 | 1 / 12 | **2 / 12** | `-0.00086` |
| `Pertussis -> Diphtheria` | **9 / 12** | 6 / 12 | 4 / 12 | **3 / 12** | `-0.00047` |
| `Diphtheria -> Measles` | **8 / 12** | 8 / 12 | 3 / 12 | **0 / 12** | `-0.00158` |

**Interpretation:** Naive `IIDShuffle` falsely flags `8–12 / 12` US cities across winter/spring childhood diseases (and 4-bin calendar phase alone leaves residual within-season wave alignment), whereas Fourier deseasonalization + calendar-aligned `BlockShuffle(52)` collapses nearly every cross-pathogen link to `0–3 / 12` cities—serving as a striking **real-world negative control / seasonal-falsification benchmark** (with only weak suggestive `Measles -> Scarlet` residual asymmetry at $h = 4$ weeks).

## Part C: Strictly Nested Out-of-Sample Spatial Forecasting (70/30 Split)

| Panel | Horizon | `AR_Seasonal` | `GeoNearest` | `Pearson` | **`Tail_q05`** | **`Dewaved_q10`** | **`Deseas_GCop`** | Best Gain vs. AR |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`polio_state`** | $h = 2$w | 0.3364 | 0.2842 (`-15.5%`) | 0.2873 (`-14.6%`) | 0.2898 (`-13.8%`) | 0.2824 (`-16.0%`) | **0.2730 (`-18.85%`)** | **`-18.85%`** (`Tail -39.8%`) |
| **`polio_state`** | $h = 4$w | 0.5640 | 0.4768 (`-15.5%`) | 0.4654 (`-17.5%`) | 0.4719 (`-16.3%`) | 0.4443 (`-21.2%`) | **0.4187 (`-25.76%`)** | **`-25.76%`** (`Tail -39.4%`) |
| **`pi_city`** | $h = 2$w | 0.2007 | 0.1988 (`-0.9%`) | 0.1965 (`-2.1%`) | **0.1947 (`-2.97%`)** | 0.1953 (`-2.7%`) | 0.1973 (`-1.7%`) | **`-2.97%`** (`Tail -11.6%`) |
| **`pi_city`** | $h = 4$w | 0.2131 | 0.2114 (`-0.8%`) | 0.2076 (`-2.6%`) | **0.2055 (`-3.56%`)** | 0.2075 (`-2.6%`) | 0.2071 (`-2.8%`) | **`-3.56%`** (`Tail -10.1%`) |
| **`scarlet_state`** | $h = 2$w | 0.1716 | 0.1702 (`-0.8%`) | 0.1677 (`-2.3%`) | **0.1663 (`-3.11%`)** | 0.1703 (`-0.8%`) | 0.1684 (`-1.9%`) | **`-3.11%`** |
| **`scarlet_state`** | $h = 4$w | 0.2847 | 0.2879 (`+1.1%`) | 0.2779 (`-2.4%`) | **0.2772 (`-2.64%`)** | 0.2824 (`-0.8%`) | 0.2872 (`+0.9%`) | **`-2.64%`** |
| **`measles_state`** | $h = 2$w | 0.2790 | 0.2779 (`-0.4%`) | 0.2779 (`-0.4%`) | 0.2784 (`-0.2%`) | **0.2771 (`-0.69%`)** | 0.2786 (`-0.2%`) | **`-0.69%`** |
| **`measles_state`** | $h = 4$w | 0.4039 | 0.4015 (`-0.6%`) | **0.3994 (`-1.11%`)** | 0.4021 (`-0.4%`) | 0.3998 (`-1.0%`) | 0.4034 (`-0.1%`) | `-1.11%` (`Dewaved -1.01%`) |
| **`smallpox_state`** | $h = 4$w | 0.4946 | 0.4957 (`+0.2%`) | 0.4931 (`-0.3%`) | **0.4928 (`-0.36%`)** | 0.4962 (`+0.3%`) | 0.4951 (`+0.1%`) | `-0.36%` (marginal) |
| **`hepa_state`** | $h = 2, 4$w | **0.3570 / 0.3566** | +0.3% / +1.0% | +0.9% / +1.5% | +0.7% / +1.0% | +0.7% / +0.8% | +0.9% / +1.9% | `0%` (non-stationary shift) |

# Conclusions — Ranking Tycho Datasets for RTE

1. **#1 Standout Dataset Overall — `POLIOMYELITIS` (`STATE`, 1930–1955):** The strongest RTE benchmark discovered in the entire project. Even after conditioning on the leave-two-out US national wave (`GCop_CondAgg`), it recovers `111/380` BH-FDR edges, **`4.48×` (`5.36×` de-waved) near-neighbor enrichment**, **`r(logDist) = -0.500`**, and an unmistakable **South $\to$ North continental wave (`ρ_S(Net, Lat) = -0.865`, `TX -> OK`, `MS -> AR`, `AL -> GA`)** with *negative* volume correlation (`-0.214`, ruling out population-SNR artifacts!). On strictly nested forecasting (`1948–1955`), **`Deseas_GCop` slashes 4-week `LogMSE` by `-25.76%`** (`Dewaved_q10 -21.23%`), beating `GeoNearest` (`-15.46%`) and `Pearson` (`-17.48%`) by a wide margin!
2. **#2 Best Tail-Weighted (`q = 0.5`) Non-Local Forecasting Dataset — `PNEUMONIA AND INFLUENZA` (`CITY`, 1968–2004):** Because continental flu spreads across **non-local air-travel hubs** (`r(logDist) > 0`), `GeoNearest` fails (`-0.8%`), whereas **`Tail_q05` ($q = 0.5$ RTE) wins BOTH $h = 2$ (`-2.97%`) and $h = 4$ (`-3.56%`, `Tail -10.1%`)** ahead of `Pearson`, `GeoNearest`, `Dewaved_q10`, and `Deseas_GCop`!
3. **#3 Best High-Completeness Endemic Childhood Benchmark — `SCARLET FEVER` (`STATE`, 1928–1951, 98.8% complete):** Cleaner distance decay than US measles (`r(logDist) = -0.431`) and **`Tail_q05` wins BOTH $h = 2$ (`-3.11%`) and $h = 4$ (`-2.64%`)**, cleanly outperforming `GeoNearest` (`+1.12%` at $h = 4$).
4. **Best Low-Seasonality Spatial-Flow vs. Non-Stationary Forecasting Contrast — `HEPATITIS A` (`STATE`, 1966–1994, `SeasR2 = 0.011`):** Delivers the strongest raw distance decay (`r(logDist) = -0.573`, `2.64×–2.75×` near/far enrichment) with almost zero seasonal confounding, yet zero forecasting gain due to post-1986 regional non-stationarity.
5. **Best Empirical Seasonal-Falsification Benchmark — 12-City Multi-Pathogen Panel (`1920–1945`):** Cleanly illustrates how naive `IIDShuffle` hallucinates `12/12` city cross-disease coupling (`Measles <-> Scarlet Fever`) that `Deseas_GCop` + `BlockShuffle(52)` collapses to chance (`0–3/12`).

[^h15]: Hypothesis H15 statement and test protocol.
[^tycho-data]: Project Tycho Level 2 dataset profile (`10.5281/zenodo.12608994`).
[^exp14]: Experiment 14 UK measles spatial RTE benchmark.
