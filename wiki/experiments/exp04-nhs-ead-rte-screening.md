---
type: Experiment
title: "Exp 04: NHS-EAD Lag-Aware RTE Screening"
description: Screening 269 near-real-time NHS operational metrics for directed Rényi transfer entropy to Estimated Avoidable Deaths under the 3-day reporting lag.
tags: [experiment, nhs-ead, screening, reporting-lag, tail-risk]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:30:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T04:30:00Z" }
sources:
  - id: h4
    resource: /hypotheses/h4-nhs-ead-tail-screening.md
    title: "H4: NHS-EAD Tail-Weighted Predictor Screening"
  - id: nhs-data
    resource: /datasets/nhs-ead-forecast.md
    title: NHS-EAD Forecast
---

# Setup

- **Hypothesis tested:** [H4: NHS-EAD Tail-Weighted Predictor Screening](/hypotheses/h4-nhs-ead-tail-screening.md)[^h4]
- **Dataset:** [NHS-EAD Forecast](/datasets/nhs-ead-forecast.md) development split strictly (`2023-03-16` to `2025-09-30`, $N = 930$ days; zero access to validation split).[^nhs-data] Midday-aggregated daily wide table built via `scripts/prepare_nhs_ead.py` (269 active predictors with $\ge 60\%$ coverage in both splits; strictly causal forward-fill imputation).
- **Code:** `experiments/04_nhs_ead_rte_screening/run.jl`
- **Outputs:** `experiments/04_nhs_ead_rte_screening/results/screening_h1.csv`, `screening_h3.csv`, `screening_h7.csv`, `top15_bidirectional_h1.csv`
- **Parameters:** `target_lag = 3` (official 3-day target reporting lag), `QuantileBins(3)`, `CircularShift(21)` surrogates ($n_{\text{boot}} = 80$ for full 269-feature scan; $n_{\text{boot}} = 150$ for bidirectional top-15 check), $q \in \{0.5, 1.0, 1.5, 2.0\}$, $h \in \{1, 3, 7\}$ days.

# Key Results

## Target Distribution (Development Split, $N = 930$ days)

- `estimated_avoidable_deaths`: mean `0.670`, sd `0.349`, median `0.604`, 90th percentile `1.152`, max `2.204`, lag-3 autocorrelation `0.374`.

## Screening Yield & Rank Divergence Across $q$ and Linear Correlation $|r|$

| Horizon $h$ | Sig ($p<0.05$) $q=0.5$ | Sig ($p<0.05$) $q=1.0$ | Sig ($p<0.05$) $q=2.0$ | Max $z$ ($q=0.5$) | $\rho_S(q=0.5, |r|)$ | $\rho_S(q=0.5, q=2.0)$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 day | 71 / 269 | 78 / 269 | 75 / 269 | **13.50** | 0.731 | 0.819 |
| 3 days | 27 / 269 | 34 / 269 | 48 / 269 | 4.42 | **0.365** | **0.479** |
| 7 days | 44 / 269 | 53 / 269 | 52 / 269 | **7.08** | 0.588 | 0.866 |

## Horizon-Specific Clinical Mechanism Shift

- **$h = 1$ day (acute ED/bed crisis):** `Escalation beds open [WGH]` (`EffTE = 0.0833` at $q=0.5$, `0.1646` at $q=1.0$), `Escalation beds open [BRI]`, `G&A Bed occupancy [BRI]`, `999 Active/Waiting Call Stack [BNSSG]`, `No. of DTAs [NBT]`.
- **$h = 3$ days (upstream triage & discharge-blocking wave):** `(Severnside) Calls Triaged/Answered/Received`, `% of beds occupied by patients with NCtR [BRI]` (tail-weighted $q=0.5$ rank #4!), and `(SWASFT) Number of NHS 111 Incidents`.
- **$h = 7$ days (structural hospital outflow & capacity bottlenecks):** `BRI P0 Discharges [Sirona]` (negative correlation $r = -0.284$, yet **#1 ranked at $q=0.5$ ($z = 7.08$) and $q=1.0$**), `Number of Medical Outliers [BRI]`, `G&A Bed occupancy [BRI]`, `DtA P3 Waiting for capacity`, and nonlinear discrete `Automated OPEL [WGH]` (#1 at $q=2.0$ despite $r = -0.017$!).

## Bidirectional Directionality Control ($h = 1$ day, Top 15 Predictors)

**15 of 15** top operational metrics show $p = 0.007$ forward flow and strictly positive net directional flow ($\mathrm{ET}^R_{X \to \mathrm{EAD}} - \mathrm{ET}^R_{\mathrm{EAD} \to X} > 0$). For the top three (`Escalation beds open [WGH]`, `Escalation beds open [BRI]`, `G&A Bed occupancy [BRI]`), reverse flow is essentially zero (`-0.0025`, `-0.0110`, `-0.0056`), while forward flow is `+0.118` to `+0.164` bits.

# Interpretation and Verdict on H4

- **H4.1, H4.2, and H4.3 (All Strongly Confirmed):** Forecast-aligned RTE under $\delta_Y = 3$ cleanly bridges the 3-day target reporting lag, uncovers distinct horizon-specific operational mechanisms (1d acute escalation beds $\to$ 3d NHS 111/Severnside triage & NCtR discharge blocking $\to$ 7d Sirona P0 community discharges & medical outliers), diverges substantially from linear correlation (Spearman $\rho = 0.365$ at $h=3$d; detects `Automated OPEL [WGH]` at $r = -0.017$), and passes bidirectional causal falsification 15/15.

[^h4]: Hypothesis H4 definition.
[^nhs-data]: NHS-EAD Forecast dataset documentation.
