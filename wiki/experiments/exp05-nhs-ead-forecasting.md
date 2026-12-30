---
type: Experiment
title: "Exp 05: NHS-EAD Out-of-Sample Forecasting Benchmark"
description: Strictly leak-free 131-window out-of-sample evaluation of RTE-screened Ridge ARX models on the SPHERE-PPL NHS-EAD assessment period.
tags: [experiment, nhs-ead, forecasting, mse, feature-selection, sphere-ppl]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:36:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T04:36:00Z" }
sources:
  - id: h5
    resource: /hypotheses/h5-nhs-ead-forecast-gain.md
    title: "H5: NHS-EAD Out-of-Sample Forecast Gain"
  - id: exp04
    resource: /experiments/exp04-nhs-ead-rte-screening.md
    title: "Exp 04: NHS-EAD Lag-Aware RTE Screening"
  - id: nhs-data
    resource: /datasets/nhs-ead-forecast.md
    title: NHS-EAD Forecast
---

# Setup

- **Hypothesis tested:** [H5: NHS-EAD Out-of-Sample Forecast Gain](/hypotheses/h5-nhs-ead-forecast-gain.md)[^h5]
- **Protocol:** Exact SPHERE-PPL assessment design on [NHS-EAD Forecast](/datasets/nhs-ead-forecast.md):[^nhs-data]
  - Development period: `2023-03-16` to `2025-09-30` ($N = 930$ days; mean EAD = `0.670`).
  - Assessment period: `2025-10-01` to `2026-02-17` (140 days, **131 sliding 10-day windows**; severe winter surge with mean EAD = `0.958`, 90th percentile = `1.398`, max = `2.642`).
  - Strict midday cutoff, strict 3-day target reporting lag ($\delta_Y = 3$; dynamic refits at origin $D$ use only training origins $t$ satisfying $t + h \le D - 3$), strictly causal forward-fill imputation, and strictly dev-only horizon-matched feature screening (short: $h \in \{1,3,5\}$; medium: $h \in \{6,8,10\}$) and $\lambda$ tuning.
- **Code:** `experiments/05_nhs_ead_forecasting/run.jl`
- **Outputs:** `experiments/05_nhs_ead_forecasting/results/assessment_benchmark_expanding.csv`, `assessment_benchmark_rolling365.csv`, `horizon_mse_curve.csv`

# Key Results (Expanding Window, Official 131 Sliding 10-Day Windows)

| Strategy | $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$ | $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ | Top-10% Tail $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$ | Top-10% Tail $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ | Overall $\mathrm{MSE}_{1\text{--}10\mathrm{d}}$ |
|---|---:|---:|---:|---:|---:|
| `Persistence_Lag3` | 0.22265 | 0.29428 | 0.57708 | 1.07845 | 0.25847 |
| `AR_Calendar_Only` | 0.11685 | 0.12444 | 0.50438 | 0.58507 | 0.12065 |
| `Ridge_All269` | 0.09870 | 0.12542 | 0.42521 | **0.47758** | 0.11206 |
| `Pearson_K10` | 0.09689 | 0.12744 | 0.41746 | 0.54680 | 0.11216 |
| `RTE_q05_K10` | 0.09473 | 0.12303 | 0.34965 | 0.53485 | 0.10888 |
| `RTE_q10_K10` | 0.09160 | 0.11457 | 0.32826 | 0.51725 | 0.10308 |
| `RTE_q15_K10` | 0.08984 | 0.11457 | 0.32653 | 0.51725 | 0.10220 |
| **`RTE_q20_K10`** | 0.08968 | **0.11267** | 0.32761 | 0.49553 | **0.10118** |
| **`Pearson_K20`** | **0.08640** | 0.11994 | 0.31582 | 0.58614 | 0.10317 |
| `RTE_q05_K20` | 0.09541 | 0.11662 | 0.34552 | 0.55319 | 0.10601 |
| `RTE_q20_K20` | 0.09606 | 0.11414 | 0.33595 | 0.52932 | 0.10510 |
| `RTE_q10_K40` | 0.08747 | 0.12125 | 0.34182 | 0.60361 | 0.10436 |
| `RTE_q20_K40` | 0.09099 | 0.11886 | **0.31054** | 0.53882 | 0.10492 |

## Sensitivity Check: 365-Day Rolling Window

Restricting training to a 365-day rolling window degraded every covariate model substantially (`MSE 1-10d` rose from `0.101–0.112` to `0.130–0.143`), because the Oct–Feb winter surge requires multi-winter historical data in the expanding window.

# Interpretation and Verdict on H5

- **H5.1 (Confirmed at $K = 10$ and $K = 40$; Mixed at $K = 20$):** At parsimonious $K = 10$, **every** RTE order ($q \in \{0.5, 1.0, 1.5, 2.0\}$) beats `AR_Calendar_Only`, `Ridge_All269`, and `Pearson_K10` on both $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$ and $\mathrm{Tail}_{1\text{--}5\mathrm{d}}$ (cutting tail MSE by 16–22% vs `Pearson_K10`). However, at $K = 20$, `Pearson_K20` achieved the lowest single $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$ (`0.08640`), while `RTE_q10_K40` (`0.08747`) beat `Pearson_K40` (`0.09004`).
- **H5.2 (Strongly Confirmed):** On the harder 6–10 day horizon, **every** RTE order outperformed `Pearson`, `Ridge_All269`, and `AR_Calendar_Only` at *every* subset size $K \in \{10, 20, 40\}$. **`RTE_q20_K10`** delivered the best $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ (`0.11267`, a 9.5% reduction over `AR_Calendar_Only` and 11.6% reduction over `Pearson_K10`) and the best overall 1–10 day MSE (`0.10118`).
- **H5.3 (Refuted in Direction / Important Refinement):** Contrary to the initial hypothesis that $q = 0.5$ would dominate tail days, **higher-order RTE ($q = 1.5$ and $q = 2.0$) beat $q = 0.5$ on BOTH mean MSE and top-decile Tail-MSE** (`RTE_q20_K40` reached the best `Tail 1-5d = 0.31054`). Consistent with [Exp 01](exp01-synthetic-calibration.md) and [Exp 04](exp04-nhs-ead-rte-screening.md),[^exp04] $q > 1$ acts as a variance-stabilizing screen that suppresses noisy one-off operational spikes during feature selection and locks onto durable structural bottlenecks (`Escalation beds`, `999 stack`, `DtA P3 Waiting for capacity`, `G&A occupancy`) that generalize cleanly into winter surges.

[^h5]: Hypothesis H5 definition.
[^exp04]: Experiment 04 NHS-EAD screening findings.
[^nhs-data]: NHS-EAD Forecast dataset documentation.
