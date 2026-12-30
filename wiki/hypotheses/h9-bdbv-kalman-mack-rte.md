---
type: Hypothesis
title: "H9: Kalman-Mack Latent State-Space, Real-Time Pipeline Throughput, and Causal Empirical-Bayes RTE"
description: Fixing four mathematical and physical bottlenecks diagnosed from Exp 08—exact Mack cumulative chain-ladder variance, Kalman prediction-step variance at h=-2, real-time 7-day reporting-pipeline throughput calibration, and causal empirical-Bayes + RTE invasion/re-emergence hazards—further reduces WIS, Energy Score, Presence Brier/LogS, and Trend RPS/LogS across all three BDBV Hub levels without any future leakage.
tags: [hypothesis, bdbv, nowcasting, mack-chain-ladder, kalman-filter, throughput, empirical-bayes, rte]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T06:50:00Z" }
sources:
  - id: exp08
    resource: /experiments/exp08-bdbv-leaderboard-push.md
    title: "Exp 08: Probabilistic Bayesian State-Space RTE vs. Official BDBV Leaderboard"
  - id: bdbv-data
    resource: /datasets/bdbv-modeling-hub.md
    title: BDBV Modeling Hub
---

# Statement

Error decomposition of [Exp 08](/experiments/exp08-bdbv-leaderboard-push.md) against the official BDBV Modeling Hub ensemble (`BDBV-dashboard-ensemble`) and all 17 Hub models revealed four strictly causal, first-principles structural improvements:[^exp08][^bdbv-data]

1. **Exact Mack Cumulative Chain-Ladder Variance & Unobserved Binomial Factor:** Replacing single-step delay SDs with the Mack (1993) cumulative log-variance $\operatorname{Var}(\log M_d) = \sum_{k=d}^{3} \operatorname{Var}(\log f_k)$ and replacing the naive $1 / (c_{\text{obs}} + 1)$ count variance with the exact conditional unobserved-part variance $(1 - \hat{p}) / (c_{\text{obs}} + 0.5)$ prevents 4× over-shrinkage on partially observed counts at $h = -2$.
2. **Exact Kalman Prediction-Step Variance & Posterior Debiasing:** Propagating $h = -3$ estimation variance $P_{-3|-3}$ into the $h = -2$ prior ($P_{-2|-3} = \sigma_{\text{epi}}^2 + P_{-3|-3}$) and removing the spurious Itô term ($-\tfrac{1}{2}\sigma_{\text{post}}^2$) from the Bayesian posterior updates (retaining it strictly for forward geometric Brownian motion transitions $h = 0\dots 3$) corrects negative bias and under-dispersion.
3. **Real-Time Reporting-Pipeline Throughput Calibration:** At each vintage $V$, the 7-day total new-report inflow normalized by recent baseline incidence ($r_V = (\text{new\_rep}_V \cdot 7 / \Delta t_V) / \bar{I}_V$) is observable at forecast time and directly tracks slow vs. catch-up surveillance batches across provinces (`0.82` on slow week `2026-11-15` vs. `1.42`–`1.52` on catch-up weeks `2026-11-01` and `2026-11-22`). Scaling $\hat{p}_h \mapsto \hat{p}_h r_V^{\alpha_h}$ should substantially cut both nowcast and forecast WIS and Energy Score.
4. **Causal Empirical-Bayes + RTE Invasion/Re-emergence Hazards & Latent-Observation Separation:** Separating smooth latent log-incidence ($\sigma_{\text{lat}}$) from transient weekly noise ($\sigma_{\text{obs}}$) and estimating active-province invasion (`never_seen -> >0`) and re-emergence (`dormant_6w -> >0`) hazards strictly causally inside each vintage $V$ (boosted by causal RTE inflow) should sharply reduce Health-Zone Presence Brier/LogS and Trend RPS/LogS while preserving causal RTE dominance over the no-RTE ablation.

# Test Protocol

Evaluated in [Exp 09](/experiments/exp09-bdbv-kalman-mack-rte.md) (`experiments/09_bdbv_daily_statespace_rte/`) via a 7-model strictly causal ablation ladder (`E0`–`E6`) on the exact 6-round, 546-location BDBV leaderboard grid (`as_of <= R - 4`, cutoff `2026-11-28`) across all 4 `scoringutils 2.3.0` endpoints.

[^exp08]: Experiment 08 official BDBV leaderboard benchmark and diagnostic baseline.
[^bdbv-data]: BDBV Modeling Hub weekly vintage time series and reporting-delay archives.
