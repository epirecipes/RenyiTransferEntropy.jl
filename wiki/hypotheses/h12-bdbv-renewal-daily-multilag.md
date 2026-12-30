---
type: Hypothesis
title: "H12: Day-Level Delay Nowcasting, Ebola Generation-Time Renewal Prior, and Multi-Lag/Acceleration De-Waved RTE"
description: Testing five final BDBV structural and RTE hypotheses via strict single-factor ablation—day-level precision-weighted block nowcasting (D1), Ebola generation-time renewal dynamics (D2, with matched NoRTE control), horizon-matched multi-lag de-waved RTE (D3a), acceleration-embedded RTE (D3b), and a within-week early-vs-late delay-shift sensor (D4).
tags: [hypothesis, bdbv, renewal-equation, day-level-nowcasting, multilag-rte, ablation]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:32:00Z" }
sources:
  - id: exp11
    resource: /experiments/exp11-bdbv-rte-ablations.md
    title: "Exp 11: Strict Single-Factor and Leave-One-Out Ablation of Five RTE Mechanisms"
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
---

# Statement

Following [Exp 11](/experiments/exp11-bdbv-rte-ablations.md), where de-waved 3D RTE (`F2a_Dewaved_Pure`) ranked #1 among full-coverage models on WIS and Energy Score across all three BDBV levels, the remaining performance gaps against partial-coverage mechanistic models (`UQPSU-SEIHRD_CTMC`) and `BDBV-dashboard-ensemble` concentrated on Country/Province nowcasting (`h = -2, -1`) and `Trend RPS`.[^exp11][^bdbv-data] We test five strictly causal (`as_of <= R - 4`) mechanisms independently:

1. **`D1_DayLevel_Nowcast`:** Precision-weighted early-vs-late within-week block chain-ladder on `daily-confirmed-case.csv` ($\tau = 5\dots 7$d vs. $1\dots 4$d inside `h = -1`; $\tau = 10\dots 14$d vs. $8\dots 9$d inside `h = -2`).
2. **`D2_Renewal_Prior` (+ matched `D2_Renewal_NoRTE` control):** Replacing the lag-1 random walk with an Ebola generation-time renewal state-space equation ($\Lambda_t = 0.50 I_{t-1} + 0.35 I_{t-2} + 0.15 I_{t-3}$, mean-reverting $\log R_t = 0.65 \log R_{t-1} + \eta_t$) to damp single-week reporting noise and test whether de-waved RTE still adds value on top of mechanistic renewal dynamics.
3. **`D3a_MultiLag_RTE`:** Horizon-matched de-waved 3D RTE (`h = 7d` for step 1, `h = 14d` for step 2, `h = 21d` for steps 3–4).
4. **`D3b_Accel_RTE`:** Acceleration-embedded (`l = 2, τx = 7`) and 7-day-difference de-waved RTE targeting `Trend RPS`.
5. **`D4_EarlyLate_Sensor`:** Strictly causal within-week `late4 / early3` daily count ratio at `h = -1` detecting temporary reporting-cutoff shifts.

# Test Protocol

Evaluated in [Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md) (`experiments/12_bdbv_daily_renewal_multilag_rte/run.jl`) across all 6 official rounds and 546 BDBV locations using exact common random numbers and `scoringutils 2.3.0`-verified metrics.

[^exp11]: Experiment 11 de-waved 3D RTE ablation results.
[^bdbv-data]: BDBV Modeling Hub daily and weekly vintage time series.
