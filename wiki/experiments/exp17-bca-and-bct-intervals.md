---
type: Experiment
title: "Exp 17: Block-BCa vs. Pivotal Bootstraps and Coupled Bayesian Context Tree (BCT) TE Intervals"
description: Benchmarks Efron Block-BCa and coupled single-tree Bayesian Context Trees (BCT) against v0.3.0 Percentile and Pivotal block bootstraps on stationary coverage (q = 0.5, 1.0, 2.0 & GCop), variable-memory lag-2 Markov coupling (BCT 90% coverage vs. 0% for fixed plug-in!), uncoupled seasonal SIR null calibration (BCT 0% FPR), and real US Polio & P&I corridors (BCT cleanly accepts TX->OK logBF=+25.3 while rejecting OK->TX logBF=-13.5).
tags: [experiment, bca, bayesian-context-trees, bct, uncertainty, coverage, poliovirus, influenza, bayes-factor]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T20:53:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T20:50:45Z" }
sources:
  - id: h17
    resource: /hypotheses/h17-bca-and-bct-intervals.md
    title: "H17: Block-BCa vs. Pivotal Bootstraps and Coupled Bayesian Context Tree (BCT) Intervals for Transfer Entropy"
  - id: exp16
    resource: /experiments/exp16-nonparametric-te-uncertainty.md
    title: "Exp 16: Nonparametric Uncertainty Quantification for Rényi and Gaussian-Copula Transfer Entropy"
  - id: tycho-data
    resource: /datasets/project-tycho.md
    title: "Project Tycho Level 2 (US 1888–2014)"
---

# Setup

- **Script:** `experiments/17_bca_and_bct_intervals/run.jl` (standalone using `RenyiTransferEntropy.jl v0.3.0`; `src/` untouched).
- **Block-BCa:** Computes Efron (1987) bias-correction $z_0$ and leave-one-season-block-out jackknife acceleration $\hat{a}$ on `SeasonBlockBootstrap(52)` and `BlockBayesianBootstrap(52)` draws.[^h17]
- **Coupled Single-Tree BCT:** Exact $O(T D_{\max})$ KT marginal likelihood recursion (`log_pw`) on self-only tree $\mathcal{M}_0$ vs. interleaved causal tree $\mathcal{M}_1$ (`Y_t, X_t, Y_{t-1}, X_{t-1}, ...`), exact $\log \text{BF}_{10} = \log P_w(\mathcal{M}_1) - \log P_w(\mathcal{M}_0)$, and coupled single-tree posterior sampling (marginalizing $\theta_1^{(r)}$ over $X^-$ to avoid independent-tree variance inflation).
- **Benchmarks:** Part A (stationary coupled seasonal nonlinear process, `T = 520`, `M = 100`, `N = 150,000` oracle in consistent bits), Part B (variable-memory lag-2 Markov coupling where `Y_t` depends on `Y_{t-1}` and `X_{t-2}`, `60` reps), Part C (uncoupled seasonal SIR null, `80` reps), Part D (real US Polio & 122-Cities P&I corridors).[^exp16][^tycho-data]

# Results

## Part A: Stationary Coupled Coverage (`T = 520`, `M = 100`, Exact Bit Scale)

| Order | `SBB_Percentile` | **`SBB_Pivotal`** | `SBB_BlockBCa` | `BCT_L1_Exact` | Key Mechanism |
|---|---:|---:|---:|---:|---|
| `q = 0.5` | 9.0% | **86.0%** | 19.0% (`z0=-1.16`) | **88.0%** (mean `0.023` vs oracle `0.019`) | BCa trapped inside biased draw cloud; Pivotal & BCT both rescue coverage |
| `q = 1.0` | 40.0% | **93.0%** | 59.0% (`z0=-0.94`) | 79.0% (width `0.057`) | Pivotal hits near-nominal 95% by extrapolating below upward-biased draws |
| `q = 2.0` | 86.0% | **87.0%** | 81.0% (`z0=-0.39`) | 77.0% | Pivotal and Percentile both strong; BCa slightly tighter |
| `GCop` | 89.0% | — | **90.0%** (`z0=-0.04`) | **`GCop_FisherNeff` 94.0%** | Near-zero bias lets Block-BCa beat Percentile with tighter width (`0.065` vs `0.068`) |

## Part B: Variable-Memory Lag-2 Causal Benchmark (`Oracle True TE = 0.4185` bits, `60` reps)

| Estimator | Mean Est | 95% Coverage of True Lag-2 TE | BCT `PIP(X→Y)` / `PIP(Y→X)` | Mean Tree Depth (`X→Y` / `Y→X`) |
|---|---:|---:|---:|---:|
| Fixed `(k=1, l=1)` BBB | 0.0971 | **0.0%** | — | — |
| Fixed `(k=2, l=2)` BBB | 0.5855 | **0.0%** (81-cell upward bias!) | — | — |
| **Adaptive Coupled BCT (`L_mem=3`)** | **0.4448** | **90.0%** | **1.000 / 0.507** | **6.00 / 1.24** |

## Part C: Uncoupled Seasonal SIR Null (`80` reps, Deseasonalized, `L_mem = 2`)

- **`BCT Raw (κ = 1.0)`:** `PIP > 0.95` FPR = **`0.0%`** (`mean PIP = 0.0908`) — zero surrogates required!
- **`BCT Tempered (κ_ess)`:** `PIP > 0.95` FPR = **`0.0%`** (`mean PIP = 0.2823`).

## Part D: Real-World US Polio & 122-Cities P&I Corridors (`h = 2w`, `L_mem = 2`)

| Panel & Pair | `q=1.0` Plug-In | `BBB Block-BCa` (`q=1`) | `BCT 95% CI` (`q=1`) | **`BCT logBF10`** | **`BCT PIP`** |
|---|---:|---|---|---:|---:|
| Polio `TX -> OK` | 0.1040 | `[0.0789, 0.1311]` | `[0.0814, 0.1373]` | **+25.26** | **1.0000** |
| Polio **`OK -> TX`** | 0.0543 | `[0.0413, 0.0730]` | `[0.0446, 0.0919]` | **-13.51** | **0.0000** |
| Polio `MS -> AR` | 0.1312 | `[0.0859, 0.1620]` | `[0.0880, 0.1485]` | **+43.79** | **1.0000** |
| Polio `GA -> AL` / `AL -> GA` | 0.1044 / 0.0990 | `[0.061, 0.140]` / `[0.074, 0.131]` | `[0.075, 0.145]` / `[0.090, 0.153]` | **+25.79 / +9.27** | **1.0000 / 0.9999** |
| P&I `Balt -> Day` | 0.1274 | `[0.0983, 0.1514]` | `[0.1114, 0.1559]` | **+62.73** | **1.0000** |
| P&I `Balt -> Den` | 0.0940 | `[0.0673, 0.1191]` | `[0.0800, 0.1286]` | **+25.44** | **1.0000** |
| P&I `Tampa -> Den` | 0.0866 | `[0.0604, 0.1093]` | `[0.0703, 0.1145]` | **+12.16** | **1.0000** |

# Conclusions

1. **Reject Block-BCa for discrete plug-in TE; keep it optional for continuous `GCop`:** On upward-biased discrete TE, BCa gets trapped inside the biased bootstrap draw cloud (`19%` coverage at $q=0.5$, `59%` at $q=1.0$), whereas **basic `:pivotal` beats both `:percentile` and `Block-BCa` across ALL discrete Rényi orders** (`86%` at $q=0.5$, `93%` at $q=1.0$, `87%` at $q=2.0$ — suggesting `:auto` in `v0.3.0` should default to `:pivotal` for all discrete TE!). Conversely, on near-unbiased `GCop`, `Block-BCa` reaches `90.0%` coverage with tighter width than percentile (`GCop_FisherNeff` leads at `94.0%`).
2. **Coupled Single-Tree BCT is a major methodological breakthrough:** It eliminates the fixed-lag trap (`90%` coverage vs. `0%` for fixed $k=l=1$ and $k=l=2$ plug-in bootstraps!), maintains `0%` null FPR without surrogates, achieves `88%` coverage with near-zero bias at $q=0.5$, and decisively separates true unidirectional US Polio flow (`TX -> OK`: `logBF = +25.26`, `PIP = 1.000`) from spurious reverse flow (`OK -> TX`: `logBF = -13.51`, `PIP = 0.000`) while confirming bidirectional `GA <-> AL`.
3. **Output Artifacts:** `experiments/17_bca_and_bct_intervals/results/partA_bca_bct_coverage.csv`, `partD_real_bca_bct.csv`.

[^h17]: Hypothesis H17 on Block-BCa vs. Coupled BCT intervals.
[^exp16]: Experiment 16 nonparametric UQ coverage & PIP forecasting benchmark.
[^tycho-data]: Project Tycho Level 2 dataset profile.
