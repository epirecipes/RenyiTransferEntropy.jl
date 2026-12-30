---
type: Hypothesis
title: "H17: Block-BCa vs. Pivotal Bootstraps and Coupled Bayesian Context Tree (BCT) Intervals for Transfer Entropy"
description: Testing whether Efron's Block-BCa intervals improve finite-sample coverage over basic pivotal and percentile block bootstraps across Rényi orders (q = 0.5, 1.0, 2.0) and Gaussian-copula TE, and whether coupled single-tree Bayesian Context Trees (BCT, Papageorgiou & Kontoyiannis 2024) simultaneously solve lag/memory-order uncertainty, eliminate 81-cell plug-in bias, and deliver exact surrogate-free Bayes Factors for causal directionality.
tags: [hypothesis, bca, bayesian-context-trees, bct, uncertainty, coverage, variable-memory, bayes-factor, tycho]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T20:52:00Z" }
sources:
  - id: exp16
    resource: /experiments/exp16-nonparametric-te-uncertainty.md
    title: "Exp 16: Nonparametric Uncertainty Quantification for Rényi and Gaussian-Copula Transfer Entropy"
  - id: h16
    resource: /hypotheses/h16-nonparametric-te-uncertainty.md
    title: "H16: Nonparametric Uncertainty Bounds, Directional Probabilities, and Flow-Weighted Forecasting for Rényi TE"
---

# Statement

Following [Exp 16](/experiments/exp16-nonparametric-te-uncertainty.md), two deeper nonparametric uncertainty mechanisms from the literature merit head-to-head evaluation:[^exp16][^h16]

1. **Block-BCa vs. Basic Pivotal & Percentile Bootstraps:** Efron's (1987) Bias-Corrected and Accelerated (`BCa`) interval uses median bias $z_0$ and leave-one-season-block-out jackknife acceleration $\hat{a}$. On low-bias continuous estimators (`GCop`), Block-BCa should outperform raw percentile intervals; however, on strongly upward-biased discrete TE (`q = 0.5, 1.0`), BCa's constraint to stay inside the bootstrap draw support `[min(draws), max(draws)]` may fail where basic pivotal intervals (`2*te - q`) can extrapolate below the biased resample cloud.
2. **Coupled Single-Tree Bayesian Context Trees (`BCT`):** Extending Papageorgiou & Kontoyiannis (2024) to interleaved causal context trees $(Y_t, X_t, Y_{t-1}, X_{t-1}, \dots)$ with exact Krichevsky–Trofimov (KT) marginal likelihoods and **single-tree marginalization** (computing $H_q(Y^+ \mid Y^-)$ by marginalizing the sampled causal tree $\theta_1^{(r)}$ over $X^-$ to preserve $\operatorname{Cov}(H_0, H_1)$ and induce an exact spike-and-slab mass at `0` when $X$-splits are pruned) will:
   - achieve well-calibrated 95% coverage and near-zero bias on variable-memory/lag-2 Markov coupling where both fixed $(k=1,l=1)$ and fixed $(k=2,l=2)$ plug-in bootstraps fail (`0%` coverage);
   - deliver `0%` false-positive rate (`PIP > 0.95`) on deseasonalized uncoupled seasonal SIR nulls without surrogates; and
   - sharply separate unidirectional (`TX -> OK`) from spurious reverse (`OK -> TX`) and bidirectional (`GA <-> AL`) corridors on real Project Tycho surveillance panels via exact `log_BF10`.

# Test Protocol

Evaluated standalone in [Exp 17](/experiments/exp17-bca-and-bct-intervals.md) (`experiments/17_bca_and_bct_intervals/run.jl`) without modifying `src/`.

[^exp16]: Experiment 16 nonparametric UQ coverage & PIP forecasting benchmark.
[^h16]: Hypothesis H16 on nonparametric TE uncertainty bounds.
