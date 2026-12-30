---
type: Experiment
title: "Exp 10: Conditional RTE — Separating Zone-to-Zone Spillover from Shared Macro-Wave Phase"
description: Conditioning BDBV health-zone RTE on leave-two-out national and parent-province wave phase prunes 86% of unconditional edges (leaving 14 geographically coherent highway/border spillover corridors at q=1.0), reveals finite-sample collapse of 4D conditional RTE at q=0.5, and establishes the causal-discovery vs. predictive-coupling trade-off on the BDBV leaderboard.
tags: [experiment, bdbv, conditional-rte, confounding, spillover, causal-discovery, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:10:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T14:08:00Z" }
sources:
  - id: h10
    resource: /hypotheses/h10-bdbv-conditional-rte.md
    title: "H10: Conditional RTE Separates Genuine Zone-to-Zone Spillover from Shared Macro-Wave Phase"
  - id: run10
    resource: /experiments/10_bdbv_conditional_rte/run.jl
    title: "Experiment 10 Julia Driver"
  - id: partA
    resource: /experiments/10_bdbv_conditional_rte/results/partA_conditional_hz_flows.csv
    title: "Part A Conditional Health-Zone RTE Results (600 pairs x 2 q)"
  - id: partB
    resource: /experiments/10_bdbv_conditional_rte/results/partB_hz_forecast_scores.csv
    title: "Part B Strictly Causal Health-Zone Forecast Comparison"
---

# Design

Testing [H10](/hypotheses/h10-bdbv-conditional-rte.md) in `experiments/10_bdbv_conditional_rte/run.jl`, we constructed strictly **leave-two-out** confounders $Z^{(-X,-Y)}$ (subtracting both source $X$ and target $Y$ so large hubs like `Bunia` and `Rwampara` never self-condition) across four conditioning regimes (`h = 7d`, `HurdleBins(2)` on $X, Y$, `CircularShift(14)`):[^h10][^run10]

1. **`Unconditional RTE`**: Baseline `renyi_te(X, Y)` (27 joint cells).
2. **`Cond: National Wave (2-bin / 3-bin)`**: `conditional_renyi_te` on 7-day causal rolling mean of leave-two-out national incidence $Z_{\text{nat}}^{(-X,-Y)}$ (controls slow shared macro epidemic wave phase; 54 / 81 cells).
3. **`Cond: Parent-Prov Wave (2-bin)`**: 7-day causal rolling mean of leave-two-out parent-province incidence of target $Y$ (falls back to national when rest-of-province `< 25` cases).
4. **`Cond: National Daily (2-bin)`**: Raw unsmoothed daily leave-two-out national incidence (controls synchronized daily reporting-batch artifacts).

# Key Results

## Part A: Causal Spillover vs. Shared Macro-Wave Confounding (Top 25 Health Zones, 600 Pairs, $N = 286$d)

| Estimator ($p \le 0.05$) | $q = 1.0$ Edges ($p \le 0.01$) | Cross-Prov | Bidir Pairs | $q = 0.5$ Edges ($p \le 0.01$) | Bidir Pairs |
|---|---:|---:|---:|---:|---:|
| `Unconditional RTE` | 99 (29) | 57 (57.6%) | 10 | 27 (5) | 1 |
| `Cond: National Wave (2-bin)` | 53 (15) | 28 (52.8%) | 4 | 4 (0) | 0 |
| `Cond: Parent-Prov Wave (2-bin)` | 66 (26) | 43 (65.2%) | 4 | 11 (3) | 0 |
| `Cond: National Daily (2-bin)` | 62 (12) | 33 (53.2%) | 4 | 4 (0) | 0 |
| `Cond: National Wave (3-bin)` | 30 (3) | 17 (56.7%) | 1 | 1 (0) | 0 |

### 1. ~71%–86% of Unconditional Edges Reflect Shared Macro-Wave Phase
At $q = 1.0$, only **28/99 (28.3%)** unconditional edges survive `NatWave` (`mean eTE Δ = -47.1%`), **29/99 (29.3%)** survive `ProvWave` (`Δ = -46.9%`), and just **14/99 (14.1%)** survive **both** simultaneously (with bidirectional pairs cut from `10 -> 4`).[^partA] Crucially, more edges survive raw daily conditioning (`40/99 = 40.4%`) than 7-day smoothed wave conditioning (`28.3%`), demonstrating that **slow shared epidemic wave phase**—not single-day reporting synchrony—is the dominant confounder.

### 2. The 14 Surviving Edges Trace Exact Eastern DRC Highway & Border Corridors ($q = 1.0$)
- **RN4 Forest Highway chain (Ituri):** `Mandima -> Mambasa` (`NatW z=+2.7, ProvW z=+3.1`, rev `z=+0.2`) continuing west to `Mambasa -> Nia Nia` (`NatW z=+3.1, ProvW z=+2.8`, rev `z=-1.2`).
- **RN27/RN2 Urban Trade Axis:** `Bunia [Ituri] -> Butembo [Nord Kivu]` (`NatW z=+2.5, ProvW z=+2.5`, rev `z=-1.0`).
- **Southern Ituri–Beni/Butembo Border Belt:** `Bunia -> Lita`, `Rwampara -> Nizi`, `Mandima -> Fataki`, `Komanda -> Musienene` (`ProvW z=+3.6`, rev `z=-2.0`), `Lita -> Katwa` (`z=+3.0`, rev `+0.3`), `Lita -> Musienene`, `Mongbwalu -> Katwa`, `Mutwanga -> Mabalako` (`NatW z=+3.7, ProvW z=+2.0`, rev `+0.7`), and `Kalunguta <-> Komanda`.
- **Haut-Uele Local Corridor:** `Pawa -> Wamba` (`NatW z=+3.2, ProvW z=+2.9`).
- **Collapsed macro-wave artifacts ($p > 0.15$ under both `NatWave` and `ProvWave`):** Long-range Nord Kivu $\leftrightarrow$ Haut-Uele pairs (`Musienene <-> Wamba`, `Katwa -> Wamba`, `Pawa -> Butembo`), intra-Nord-Kivu synchronized pairs (`Katwa -> Butembo`, `Katwa -> Musienene`), and `Nizi -> Butembo/Musienene` all dropped to near-zero conditional eTE (`-0.012` to `+0.023`).
- **Post-conditioning local hub hierarchy (`ProvWave` net outflow):** True local spillover engines shift toward border/transit hubs—**`Oicha (+0.508)`**, **`Mandima (+0.472)`**, **`Mutwanga (+0.467)`**, **`Mabalako (+0.293)`**, **`Bunia (+0.148)`**, **`Nyankunde (+0.134)`**—while **`Fataki (-0.535)`**, **`Lita (-0.459)`**, **`Mangala (-0.367)`**, **`Nia Nia (-0.314)`**, **`Mongbwalu (-0.297)`** remain net local sinks.

### 3. Finite-Sample Collapse of 4D Conditional RTE at $q = 0.5$
At $q = 0.5$, splitting $N = 286$ observations across 54 joint cells collapses statistical power: **0/27 (0%)** unconditional edges survive `NatWave` (`Δ = -74.7%`), and only **5/27 (18.5%)** survive `ProvWave` (`0` survive both). Low-$q$ conditional RTE requires substantially larger $N$ than 286 days; on moderate samples, **conditional RTE must be evaluated at $q = 1.0$**.

## Part B: Causal Discovery vs. Forecasting on the 519-Zone BDBV Leaderboard

Plugging strictly causal conditional RTE coupling matrices (`z >= 1.15`, $N = 10{,}899$ targets across 6 rounds) into the Exp 09 Kalman-Mack-throughput Health-Zone forecaster:[^partB]

| Model (Health Zone) | Mean Edges | WIS All (Rel) | WIS Now (Rel) | WIS Fc (Rel) | Energy | Brier | T_RPS | T_LogS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_NoRTE` | 0.0 | 0.224 (0.780) | 0.179 (0.629) | 0.273 (0.944) | 0.568 | 0.0213 | 0.0500 | 0.1420 |
| **`B1_Uncond_RTE_q10`** | **502.8** | **0.223 (0.776)** | **0.178 (0.626)** | **0.271 (0.939)** | **0.565** | 0.0212 | **0.0490** | **0.1411** |
| `B2_CondNatWave_q10` | 329.5 | 0.224 (0.780) | 0.179 (0.627) | 0.274 (0.947) | 0.568 | 0.0213 | 0.0498 | 0.1422 |
| `B3_CondProvWave_q10` | 396.5 | 0.224 (0.781) | 0.179 (0.627) | 0.274 (0.949) | 0.569 | 0.0213 | 0.0502 | 0.1431 |
| `B4_Uncond_RTE_q05` | 93.2 | 0.223 (0.778) | 0.179 (0.628) | 0.272 (0.941) | 0.567 | 0.0215 | 0.0497 | 0.1426 |
| `B5_CondNatWave_q05` | 56.2 | 0.224 (0.780) | 0.179 (0.628) | 0.273 (0.945) | 0.568 | 0.0214 | 0.0502 | 0.1423 |
| `B6_CondProvWave_q05` | 75.2 | 0.224 (0.779) | 0.179 (0.627) | 0.273 (0.945) | 0.568 | **0.0211** | 0.0501 | 0.1424 |

**Why unconditional RTE still wins forecasting while conditional RTE wins causal inference:**
1. **Shared macro-wave phase is predictive for zero-drift zone forecasters:** Because individual health zones evolve without an explicit national/provincial macro-drift term, unconditional RTE borrows leading macro-wave momentum *plus* local spillover; conditioning out the macro wave removes that predictive signal unless an explicit hierarchical macro-drift factor is added back.
2. **4D histogram estimation variance:** On shorter early-November vintages ($N \approx 225$ days), 54-cell conditional histograms have higher weight noise than 27-cell unconditional histograms (though `B6_CondProvWave_q05` did edge out all models on Presence Brier at `0.0211`).

[^h10]: Hypothesis H10 on conditional RTE spillover vs. macro-wave confounding.
[^run10]: Experiment 10 Julia script `experiments/10_bdbv_conditional_rte/run.jl`.
[^partA]: Saved 600-pair Part A conditional RTE results CSV.
[^partB]: Saved Part B strictly causal 6-round Health-Zone forecast scores CSV.
