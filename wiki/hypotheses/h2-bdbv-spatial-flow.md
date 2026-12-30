---
type: Hypothesis
title: "H2: BDBV Spatial Information Flow"
description: In the 2026 DRC BDBV outbreak, major epicenter provinces and health zones exhibit asymmetric directed RTE toward secondary/peripheral locations, with q < 1 highlighting spillover and outbreak-burst dynamics.
tags: [hypothesis, bdbv, spatial-spread, ebola, renyi]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:15:00Z" }
sources:
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
---

# Statement

Using daily confirmed BDBV incidence (246 days across active provinces and top health zones) and weekly incidence (46 weeks):[^bdbv-data]

1. **Directed Inter-Province Flow:** Core epicenters (`Ituri`, `Nord Kivu`) exhibit positive net Effective RTE ($\mathrm{ET}^R_{A \to B} - \mathrm{ET}^R_{B \to A}$) toward adjacent secondary provinces (`Haut Uele`, `Tshopo`) at biologically plausible serial-interval lags ($h \in [3, 21]$ days / $1$–$3$ weeks).
2. **Health-Zone Hub Structure:** Among the top active health zones (e.g., `Bunia`, `Beni`, `Rwampara`, `Nizi`, `Katwa`, `Mandima`, `Mongbwalu`, `Butembo`), pairwise RTE identifies asymmetric leader–follower hubs that differ from symmetric Pearson cross-correlation.
3. **$q$-Spectrum Differentiation:** With `HurdleBins` and `QuantileBins`, tail-weighted RTE ($q = 0.5$) detects early spillover bursts into low-count/intermittent zones more strongly than mode-weighted RTE ($q = 2.0$), while negative raw RTE flags heteroskedastic burst uncertainty.

# Test Protocol

Evaluated in Experiment 02 (`experiments/02_bdbv_spatial_flow/`).

[^bdbv-data]: BDBV Modeling Hub dataset documentation.
