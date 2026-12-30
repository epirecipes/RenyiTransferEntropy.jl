---
type: Experiment
title: "Exp 13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcasting on NHS-EAD"
description: Applying newly integrated RenyiTransferEntropy.jl methods to all 269 NHS-EAD predictors cleanly collapses winter-confounded pediatric A&E proxies (5/5 top collapsed metrics are BRI Children's Hospital) while retaining adult acute triggers; lag-3-to-day-0 operational nowcasting cuts day-0 MSE by 86.1% and sets new NHS-EAD records on Tail 1-5d (0.28715) and probabilistic WIS (0.1652), while Dewaved_RTE_q05/q10 win MSE 6-10d (0.11946) and Tail 6-10d (0.55072).
tags: [experiment, nhs-ead, dewaved-rte, gaussian-copula, nowcasting, confounding, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:48:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T14:46:00Z" }
sources:
  - id: h13
    resource: /hypotheses/h13-nhs-ead-dewaved-gcopula.md
    title: "H13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcast-Bridging on NHS-EAD"
  - id: run13
    resource: /experiments/13_nhs_ead_dewaved_gcopula/run.jl
    title: "Experiment 13 NHS-EAD Driver"
  - id: partA13
    resource: /experiments/13_nhs_ead_dewaved_gcopula/results/partA_nhs_confounding_separation.csv
    title: "Part A Confounding Separation Across 269 Predictors"
  - id: partB13
    resource: /experiments/13_nhs_ead_dewaved_gcopula/results/partB_nhs_ablation_scores.csv
    title: "Part B Official 131-Window Ablation Results"
---

# Design

Testing [H13](/hypotheses/h13-nhs-ead-dewaved-gcopula.md) directly with our newly integrated package functions (`dewaved_renyi_te`, `gcopula_conditional_te`, `score_wis`) on `data/nhs-ead/nhs_ead_daily_midday.csv` (`N_dev = 930`, `269` active operational predictors, $\delta_Y = 3$ days, `131` official sliding 10-day assessment windows `2025-10-01`–`2026-02-17`), we constructed a strictly causal 28-day hospital-wide congestion wave `Z_hosp_wave` (oriented strictly on dev, $r = 0.563$ with dev EAD) and ran a two-part confounding + forecasting ablation.[^h13][^run13]

# Key Results

## Part A: Confounding Separation Across All 269 Operational Metrics ($h = 1$d, $\delta_Y = 3$d)

- **Survival rates ($p \le 0.05$):** Unconditional `renyi_te(q=1.0)` flagged `75/269` predictors; `dewaved_renyi_te` retained **`44/75` (58.7%)** (`63` total significant). Bin-free `gcopula_conditional_te` flagged `84/269` unconditionally and retained **`59/84` (70.2%)** after conditioning on `Z_hosp_wave` (`75` under harmonic seasonality `Z_season`).[^partA13]
- **Striking clinical validation — Top 5 collapsed proxies were ALL Pediatric (`BRI Children's Hospital`) A&E queues:**
  - `A&E attends - paediatrics [BRI]` (`r = +0.35, unc = 0.043 (p=0.01)` $\to$ **`dw1 = 0.001 (p=0.36)`, `gcopC = 0.002 (p=0.33)`**)
  - `Patients in A&E [BRI (Children's)]`, `Total Breaches Since Midnight [BRI (Children's)]`, `New Arrivals in Last Hour [BRI (Children's)]`, and `Average Time to Assessment [BRI (Children's)]` all collapsed to `dw1 = -0.003..-0.002` ($p = 0.57\text{--}0.72$) and `gcopC = -0.006..0.000` ($p = 0.30\text{--}0.75$). Pediatric winter RSV/respiratory queues co-move with adult winter frailty surges without driving adult avoidable deaths.
- **Top genuine acute triggers surviving BOTH `dewaved_renyi_te` and `gcopula_conditional_te` (with strongly positive bidirectional `net eTE`):**
  - `Escalation beds open [WGH]` (`dw1 = 0.127, net = +0.134`; `gcopC = 0.154, net = +0.159`)
  - `Escalation beds open [BRI]` (`dw1 = 0.049`; `gcopC = 0.135, net = +0.146`)
  - `Patients Admitted to DtA P2 - YESTERDAY'S DATA` (`r = -0.29`, fewer discharge placements $\implies$ higher EAD; `dw1 = 0.060, net = +0.048`; `gcopC = 0.068, net = +0.044`)
  - `Number of Medical Outliers [BRI]` (`dw1 = 0.042`; `gcopC = 0.068, net = +0.075`) and `Number of Outliers (excluding paediatrics)` (`gcopC = 0.066, net = +0.071`)
  - `999 Call Stack (Active & Waiting)`, `Category 2 Mean Response`, `OPEL [BRI/NBT]`, and `Patients in A&E [BRI]`.

## Part B: Official 131-Window Out-of-Sample Forecasting Ablation (Matched `t >= 120` Training Origin)

- **Strictly Causal Lag-3 $\to$ Day-0 Operational Nowcaster:** Predicting unseen current-day EAD $Y_D$ from midday top-10 fused features (`K=10, λ=20`) achieved **Assessment Day-0 MSE = `0.03061` vs. Lag-3 Persistence `0.22087` (`86.1%` MSE reduction!)**.

| Strategy ($K=10$ unless noted) | MSE 1–5d | MSE 6–10d | MSE 1–10d | Tail 1–5d | Tail 6–10d | WIS (Conformal) |
|---|---:|---:|---:|---:|---:|---:|
| `S0_AR_Calendar` | 0.11776 | 0.12506 | 0.12141 | 0.50764 | 0.58164 | 0.1791 |
| `S1_Pearson_K10` | 0.09786 | 0.13520 | 0.11653 | 0.40127 | 0.63055 | 0.1734 |
| `S2_Uncond_RTE_q20_K10` | 0.09105 | 0.12241 | 0.10673 | 0.30316 | 0.56525 | 0.1655 |
| **`S3_Dewaved_RTE_q05_K10`** | 0.10019 | **0.11946** | 0.10982 | 0.42898 | **0.55072** | 0.1696 |
| **`S4_Dewaved_RTE_q10_K10`** | 0.09534 | **0.11946** | 0.10740 | 0.39033 | **0.55072** | 0.1676 |
| `S6_GCop_Uncond_K10` | 0.09904 | 0.12431 | 0.11167 | 0.35689 | 0.59206 | 0.1695 |
| `S7_GCop_CondWave_K10` | 0.09234 | 0.14041 | 0.11637 | 0.29279 | 0.69695 | 0.1689 |
| **`S10_RTEq20_K10_PlusNC`** *(+Lag-3 Nowcast)* | 0.09112 | 0.12220 | **0.10666** | **0.28715** | 0.56344 | **0.1652** |
| `S11_RTEq20_K10_Decay365` | 0.09436 | 0.12457 | 0.10947 | 0.31614 | 0.57790 | 0.1681 |
| **`E1_PredPool_RTE_DW_GCop`** | **0.09061** | 0.12576 | 0.10818 | 0.34808 | 0.60611 | — |

# Key Takeaways

1. **Horizon-specific division of labor:** `Dewaved_RTE_q05` and `Dewaved_RTE_q10` achieved the **lowest `MSE 6–10d` (`0.11946`, `-2.4%` vs. `Uncond_RTE_q20`, `-11.6%` vs. `Pearson`) and lowest `Tail 6–10d` (`0.55072`)** across all 17 strategies because de-waving removes transient co-seasonal noise and retains structural discharge/outlier bottlenecks that persist 6–10 days ahead.[^partB13]
2. **Lag-3 Nowcast-bridging sets new tail & probabilistic records:** Adding the causal lag-3 $\to$ day-0 operational nowcast (`S10_RTEq20_K10_PlusNC`) achieved the **lowest overall `MSE 1–10d` (`0.10666`), lowest `Tail 1–5d` (`0.28715`, `-5.3%` vs. `S2`, `-28.4%` vs. `Pearson_K10`), and lowest probabilistic `WIS` (`0.1652`)**.
3. **Bin-free `GCop_CondWave` excels on acute short-term tails (`Tail 1–5d = 0.29279`)** and equal-weight prediction pooling (`E1`) achieved the lowest `MSE 1–5d` (`0.09061`), while exponential recency decay (`Decay365`) hurt all metrics by downweighting prior winters' surge training data.

[^h13]: Hypothesis H13 on de-waved RTE, Gaussian-copula conditional TE, and lag-3 nowcasting on NHS-EAD.
[^run13]: Experiment 13 Julia driver `experiments/13_nhs_ead_dewaved_gcopula/run.jl`.
[^partA13]: Saved 269-feature confounding separation table.
[^partB13]: Saved 131-window forecasting ablation scores CSV.
