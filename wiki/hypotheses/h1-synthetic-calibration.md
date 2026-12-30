---
type: Hypothesis
title: "H1: Synthetic Calibration and Tail Recovery"
description: Tail-weighted RTE (q < 1) recovers threshold-triggered epidemic forcing more strongly than mode-weighted RTE (q > 1), while seasonal surrogates prevent spurious detection under uncoupled shared seasonality.
tags: [hypothesis, calibration, synthetic, seasonality, tail-events]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:15:00Z" }
sources:
  - id: rte-method
    resource: /methods/renyi-transfer-entropy.md
    title: Rényi Transfer Entropy
  - id: disc-surr
    resource: /methods/discretization-and-surrogates.md
    title: Discretization and Surrogates
---

# Statement

1. **Exactness:** As $q \to 1$, `renyi_te` matches Shannon transfer entropy to machine precision, and independent series yield near-zero Effective RTE.
2. **Seasonal Confounding Trap:** On two *uncoupled* series sharing a 52-week sinusoidal cycle (independent seasonal covariate + independent seasonally forced SIR), naive `IIDShuffle` produces high false-positive rates in both directions ($M \to I$ and $I \to M$), whereas `CircularShift`, `PhaseRandomize`, and Conditional RTE given seasonal phase restore nominal false-positive control.[^disc-surr]
3. **Tail-Forcing Sensitivity:** On a stochastic epidemic where a covariate drives transmission only during rare extreme excursions (threshold forcing), Effective RTE at $q < 1$ (e.g., $q = 0.5$) achieves higher signal-to-noise ratio (z-score / power) than $q > 1$ (e.g., $q = 2.0$), and correctly identifies the true causal lag $h = \tau$.[^rte-method]

# Test Protocol

Evaluated in Experiment 01 (`experiments/01_synthetic_calibration/`).

[^rte-method]: Internal method definition in Rényi Transfer Entropy.
[^disc-surr]: Internal method definition in Discretization and Surrogates.
