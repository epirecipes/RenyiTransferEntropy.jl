---
type: Finding
title: Forecasting Synthesis
description: Cross-dataset synthesis of fourteen hypothesis-driven experiments on when Rényi transfer entropy improves infectious disease and health-system forecasting and causal spillover inference.
tags: [synthesis, forecasting, bdbv, nhs-ead, uk-measles, renyi, guidelines]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T15:15:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T15:15:00Z" }
sources:
  - id: exp01
    resource: /experiments/exp01-synthetic-calibration.md
    title: "Exp 01: Synthetic Calibration and Tail Recovery"
  - id: exp02
    resource: /experiments/exp02-bdbv-spatial-flow.md
    title: "Exp 02: BDBV Spatial Information Flow"
  - id: exp03
    resource: /experiments/exp03-bdbv-delay-and-forecast.md
    title: "Exp 03: BDBV Reporting Delays and Spatial Forecasting"
  - id: exp04
    resource: /experiments/exp04-nhs-ead-rte-screening.md
    title: "Exp 04: NHS-EAD Lag-Aware RTE Screening"
  - id: exp05
    resource: /experiments/exp05-nhs-ead-forecasting.md
    title: "Exp 05: NHS-EAD Out-of-Sample Forecasting Benchmark"
  - id: exp06
    resource: /experiments/exp06-nhs-ead-nonlinear.md
    title: "Exp 06: Nonlinear Forecasters on RTE-Screened NHS-EAD Features"
  - id: exp07
    resource: /experiments/exp07-bdbv-vintage-nowcast.md
    title: "Exp 07: Vintage-Aware BDBV Nowcasting and RTE Spatial Forecasting"
  - id: exp08
    resource: /experiments/exp08-bdbv-leaderboard-push.md
    title: "Exp 08: Probabilistic Bayesian State-Space RTE vs. Official BDBV Leaderboard"
  - id: exp09
    resource: /experiments/exp09-bdbv-kalman-mack-rte.md
    title: "Exp 09: Kalman-Mack Latent State-Space, Pipeline Throughput, and Causal EB-RTE vs. BDBV Leaderboard"
  - id: exp10
    resource: /experiments/exp10-bdbv-conditional-rte.md
    title: "Exp 10: Conditional RTE — Separating Zone-to-Zone Spillover from Shared Macro-Wave Phase"
  - id: exp11
    resource: /experiments/exp11-bdbv-rte-ablations.md
    title: "Exp 11: Strict Single-Factor and Leave-One-Out Ablation of Five RTE Mechanisms"
  - id: exp12
    resource: /experiments/exp12-bdbv-renewal-daily-multilag.md
    title: "Exp 12: Ebola Renewal Dynamics, Day-Level Nowcasting, and Multi-Lag/Accel RTE Ablation"
  - id: exp13
    resource: /experiments/exp13-nhs-ead-dewaved-gcopula.md
    title: "Exp 13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcasting on NHS-EAD"
  - id: exp14
    resource: /experiments/exp14-uk-measles-spatial-rte.md
    title: "Exp 14: UK Measles Spatial RTE Flows, CCS Hierarchy, Gravity Law, and Out-of-Sample Forecasting"
---

# Executive Summary

Across fourteen hypothesis-driven experiments spanning mechanistic epidemic benchmarks, the 2026 DRC Bundibugyo Ebola outbreak ([BDBV Modeling Hub](/datasets/bdbv-modeling-hub.md)), the Bristol NHS severe patient harm challenge ([NHS-EAD Forecast](/datasets/nhs-ead-forecast.md)), and classic pre-vaccination England & Wales measles metapopulation data ([UK Measles](/datasets/uk-measles.md)), **Rényi Transfer Entropy (RTE) delivers its strongest forecasting and causal-attribution impact when shared confounding is removed at the right causal level—exogenous seasonality when megacities generate the aggregate wave, or leave-two-out macro-wave de-waving (`dewaved_renyi_te`) / bin-free rank-normal conditioning (`gcopula_conditional_te`) when the macro wave is diffuse or external**—paired with lag-bridging nowcasting and properly decoupled regularization.

# Thirteen Cross-Dataset Findings

## 1. Surrogate Design Is Make-or-Break for Seasonal / Autocorrelated Series
In [Exp 01](/experiments/exp01-synthetic-calibration.md), naive `IIDShuffle` and order-1 `MarkovBlockBootstrap` produced **44%–100% false positives** on uncoupled 52-week seasonal epidemics—including spurious cases-causing-weather findings.[^exp01] Combining `growth_rate` / `seasonal_anomaly` preprocessing with `CircularShift` (or `conditional_renyi_te` on seasonal phase) restored nominal 4%–8% Type-I error.

## 2. The Finite-Sample $q$-Spectrum Variance Trade-Off
Empirical evidence across [Exp 01](/experiments/exp01-synthetic-calibration.md), [Exp 03](/experiments/exp03-bdbv-delay-and-forecast.md), and [Exp 05](/experiments/exp05-nhs-ead-forecasting.md) establishes a sharp trade-off between tail weighting ($q < 1$) and finite-sample variance:
- **$q < 1$ ($q = 0.5$)** shines on **sparse, hurdle-encoded outbreak bursts** where rare transitions genuinely mark spatial spillover (e.g., `Nord Kivu -> Tshopo` $p = 0.015$ in [Exp 02](/experiments/exp02-bdbv-spatial-flow.md); best 7-day BDBV health-zone Log-MSE `0.1048` and 7-day provincial Tail-MSE `0.0660` in [Exp 03](/experiments/exp03-bdbv-delay-and-forecast.md); best ARX variant in real-time BDBV vintages in [Exp 07](/experiments/exp07-bdbv-vintage-nowcast.md)).[^exp02][^exp03][^exp07]
- **$q = 1.0$ (Shannon)** maximizes statistical $z$-scores on moderate sample sizes ($N \approx 300\text{--}500$) and delivered the strongest 21-day finalized BDBV health-zone forecasts (`Log-MSE = 0.1674` vs. `0.2195` persistence and `0.2236` Pearson).[^exp01][^exp03]
- **$q > 1$ ($q = 1.5\text{--}2.0$)** excelled on **noisy, high-dimensional operational forecasting** ([Exp 05](/experiments/exp05-nhs-ead-forecasting.md)): `RTE_q20_K10 + ridge` won both official $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ (`0.11267`) and overall $\mathrm{MSE}_{1\text{--}10\mathrm{d}}$ (`0.10116`). By downweighting erratic single-day operational outliers during ranking, $q > 1$ acts as a variance-stabilizing structural filter that generalizes into winter surges.[^exp05]

## 3. Nonlinear Screening + Linear Extrapolation Beats Nonlinear Forecasters Under Surge Shifts
In [Exp 06](/experiments/exp06-nhs-ead-nonlinear.md), a 27-configuration factorial test showed that **linear `ridge` beat spline `gam_ridge`, `gbm`, and ensembles across every feature set**.[^exp06] During the +43% winter EAD surge (`2025-10` to `2026-02`), regression trees suffered severe upper-tail ceiling clipping (`Tail 1-5d` degraded from `0.31–0.33` to `0.58–0.71`). Pairing **hybrid nonlinear+linear screening (`Hybrid_Pear_RTEq20`, $K=10$) with linear `ridge`** achieved the best top-decile `Tail 1-5d` (`0.30935`, 26% better than `Pearson_K10 + ridge`) while maintaining near-optimal overall MSE (`0.10146`).

## 4. Reporting-Lag Alignment Unlocks Gap-Bridging Operational Signals
Conditioning RTE explicitly on the 3-day target reporting lag ($\delta_Y = 3$) in [Exp 04](/experiments/exp04-nhs-ead-rte-screening.md) uncovered clinically coherent, horizon-specific operational precursors passing 15/15 bidirectional causal falsification checks:[^exp04]
- **1 day ahead:** Acute hospital escalation (`Escalation beds open`, `G&A Bed occupancy`, `999 Call Stack`, `No. of DTAs`).
- **3 days ahead:** Upstream call-triage demand (`Severnside Calls`, `NHS 111 Incidents`) and discharge blocking (`% beds with NCtR`).
- **7 days ahead:** Structural outflow bottlenecks (`BRI P0 Discharges [Sirona]`, `Medical Outliers`, `DtA P3 Waiting for capacity`, nonlinear `Automated OPEL [WGH]` with $r = -0.017$).

## 5. Sample Size Floor: Daily vs. Weekly Resolution
In [Exp 02](/experiments/exp02-bdbv-spatial-flow.md), 3-bin joint histograms ($3^3 = 27$ cells) broke down on 41 finalized weekly BDBV observations, whereas daily onset series ($N = 285$ days) cleanly recovered the core-to-periphery hub hierarchy (`Rwampara`, `Bunia` $\to$ `Butembo`, `Mangala`, `Katwa`, `Tshopo`).[^exp02] Require $N \ge 150\text{--}200$ observations for 3-bin RTE ($k = l = 1$).

## 6. Real-Time Backfill Uncertainty Must Be Handled Before Spatial ARX
In [Exp 07](/experiments/exp07-bdbv-vintage-nowcast.md), raw `lag=0` BDBV observations captured only 18%–30% of true cases (`Log-MSE > 2.1`). Causal hierarchical chain-ladder nowcasting eliminated ~80% of $h=0$ squared log-error, and `Nowcast_AR` decisively beat both `Lag2_Persistence` and `Nowcast_Persistence` on real-time health zones (`Log-MSE = 0.1749` vs `0.2141` / `0.6168`).[^exp07] Although `Nowcast_ARX_RTE_q05` outperformed `Nowcast_ARX_Pearson` on both panels, feeding noisy `lag=0` nowcasts of neighboring health zones into a 25-point weekly regression inflated covariate noise—indicating that operational spatial ARX should either lag neighboring covariates to matured weeks (`lag >= 1–2`) or propagate nowcast uncertainty explicitly.

## 7. Full-Scale BDBV Leaderboard Performance ([Exp 08](/experiments/exp08-bdbv-leaderboard-push.md) & [Exp 09](/experiments/exp09-bdbv-kalman-mack-rte.md))
Replacing naive chain-ladder division with precision-weighted Bayesian state-space nowcasting + exact Itô correction ($-\tfrac{1}{2}\sigma^2$) + $z$-gated causal daily RTE spatial coupling in [Exp 08](/experiments/exp08-bdbv-leaderboard-push.md) elevated our 100%-coverage model to **#1 among all full-coverage BDBV Hub models** on headline WIS and Energy Score across all three levels (`Country RelWIS = 0.566`, `Province RelWIS = 0.776`, `Health Zone RelWIS = 0.790`).[^exp08] Pushing further in [Exp 09](/experiments/exp09-bdbv-kalman-mack-rte.md) with exact Mack cumulative chain-ladder variance, Kalman prediction-step variance at $h = -2$, real-time 7-day reporting-pipeline throughput calibration, and strictly causal empirical-Bayes + RTE invasion/re-emergence hazards drove scores even lower across every scale: **Country `RelWIS = 0.534` (`RelES = 0.529`)**, **Province `RelWIS = 0.720` (`RelES = 0.735`, `RelBrier = 0.945`)**, and **Health Zone `RelWIS = 0.776` (`RelES = 0.799`, `RelWIS_Fc = 0.939`—still the only Hub model beating `BDBVHub-baseline` on Health-Zone forecasts)**. Crucially, the matched ablation (`E4` vs. `E2`) confirmed that causal RTE beat the identical no-RTE Kalman-Mack-throughput baseline across **every** endpoint on the 519-zone health-zone network (`WIS`, `Energy`, `Brier`, `Trend RPS`, `Trend LogS`), while partial-coverage mechanistic SEIHRD models (`UQPSU-SEIHRD_CTMC`) retain an edge on their 15-target Country and 60-target active-Province subsets.[^exp09]

## 8. Conditional RTE: Causal Spillover vs. Predictive Coupling ([Exp 10](/experiments/exp10-bdbv-conditional-rte.md))
Conditioning health-zone RTE on strictly leave-two-out national and parent-province 7-day wave phase pruned **86% of unconditional $q=1.0$ edges** (`99 -> 14` surviving both confounders) and collapsed long-range cross-province and synchronized intra-province artifacts (`Katwa -> Butembo`, `Musienene <-> Wamba`), isolating geographically adjacent DRC highway and border corridors (`Mandima -> Mambasa -> Nia Nia`, `Bunia -> Butembo`, `Pawa -> Wamba`, `Mutwanga -> Mabalako`, `Komanda -> Musienene`).[^exp10] However, 4D conditional RTE collapsed at $q = 0.5$ on $N = 286$ days (`0/27` surviving `NatWave`) due to finite-sample cell sparsity, and unconditional $q=1.0$ RTE remained superior for zero-drift forecasting (`WIS = 0.223` vs. `0.224`) because shared macro-wave momentum is itself a valuable predictive signal—highlighting a sharp practical separation between **conditional RTE for causal attribution** and **unconditional RTE for forecasting**.

## 9. De-Waved 3D RTE Breaks the 4D Conditioning Bottleneck ([Exp 11](/experiments/exp11-bdbv-rte-ablations.md))
Strict 16-configuration single-factor and leave-one-out ablation in [Exp 11](/experiments/exp11-bdbv-rte-ablations.md) resolved the Exp 10 trade-off: **de-waving each sub-series into its macro-normalized excess log-share before 3D RTE (`F2a_Dewaved_Pure`)** stripped shared macro-wave confounding while retaining 27-cell sample efficiency—simultaneously beating `A0_NoRTE`, `A1_Uncond_RTE_q10`, and bin-free Gaussian-copula conditional TE (`F2b`) across **all three BDBV levels**: **Country `RelWIS = 0.531` (`RelES = 0.527`, beating `UQPSU-SEIHRD_CTMC` on forecasts `Fc = 0.990`)**, **Province `RelWIS = 0.704` (`RelES = 0.718`, surpassing `MOBS-GLEAM_BDBV` `0.709`)**, and **Health Zone `RelWIS = 0.776` (`RelBrier = 0.919`)**. Conversely, explicit macro-wave drift (`F1a`) hurt every level on the Nov–Dec plateau, while role-matched $q = 0.5$ presence (`F4`), two-level covariance (`F5`), and reporting-speed-weighted cross-location nowcasting (`F3`) provided targeted Health-Zone gains confirmed by leave-one-out checks.[^exp11]

## 10. Mechanistic Renewal + De-Waved RTE Division of Labor ([Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md))
Replacing the lag-1 random walk with an Ebola generation-time renewal equation ($\Lambda_t = 0.50 I_{t-1} + 0.35 I_{t-2} + 0.15 I_{t-3}$) in [Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md) pushed Country `RelWIS` down to **`0.513`** (`Nowcast = 0.406`, `RelES = 0.511`, beating `seabbs-foundation` `0.867`) and Health-Zone `RelWIS` to **`0.764`** (**`#1 / 14` across every model in the entire BDBV Hub, full-coverage and partial**, `RelES = 0.786`, beating `BDBV-dashboard-ensemble` across 5 of 6 horizons `h = -1..+3`).[^exp12] The matched `D2_Renewal_NoRTE` control cleanly separated roles: renewal dynamics drove the macro nowcasting leap, while de-waved 3D RTE still provided complementary forward-forecast (`Country Fc 27.10 -> 26.98`, `HZ Fc 0.939 -> 0.933`) and fine-scale emergence (`HZ Presence Brier -3.2%`, `0.0216 -> 0.0209`) gains; meanwhile day-level sub-block nowcasting (`D1`), acceleration RTE (`D3b`), and within-week delay sensors (`D4`) were rejected by ablation, marking the principled ceiling on BDBV's case-only panel.

## 11. Cross-Domain Validation on NHS-EAD: De-Waving, Gaussian-Copula TE & Lag-3 Nowcasting ([Exp 13](/experiments/exp13-nhs-ead-dewaved-gcopula.md))
Applying our integrated `dewaved_renyi_te` and `gcopula_conditional_te` functions to all 269 NHS-EAD predictors in [Exp 13](/experiments/exp13-nhs-ead-dewaved-gcopula.md) reproduced the exact BDBV confounding-separation law in a clinical setting: **5/5 top collapsed proxies were pediatric (`BRI Children's Hospital`) A&E metrics** that co-moved with adult winter surges without driving adult harm, while adult escalation beds, medical outliers, DtA P2 discharge blocking, and 999 call stacks survived strongly with positive net directional TE.[^exp13] On the 131-window assessment benchmark, **explicit lag-3 $\to$ day-0 operational nowcasting cut day-0 MSE by 86.1%** (`0.22087 -> 0.03061`) and drove new records on overall `MSE 1–10d` (`0.10666`), `Tail 1–5d` (`0.28715`, `-28.4%` vs. Pearson), and probabilistic `WIS` (`0.1652`), while **`Dewaved_RTE_q05/q10` won `MSE 6–10d` (`0.11946`) and `Tail 6–10d` (`0.55072`)**.

## 12. Pacemaker Mediator Bias & Peak-Forecasting Skill in Metapopulation Measles ([Exp 14](/experiments/exp14-uk-measles-spatial-rte.md))
Evaluating 870 ordered city pairs across 30 England & Wales locations (`1944–1965`, 1,108 weeks) in [Exp 14](/experiments/exp14-uk-measles-spatial-rte.md) established a crucial causal-conditioning boundary condition: **when large urban hubs *generate* the national epidemic wave (pre-vaccination UK measles), conditioning on the endogenous national sum (`nat_tot`) introduces mediator bias**—attenuating $r(\mathrm{Net}, \log P)$ from `+0.789` down to `+0.240` (`q=2.0`) / `+0.038` (`q=1.0`) while isolating ultra-local twin-city spillover (`Sheffield -> Rotherham`, `Manchester -> Blackburn`). Conditioning instead on **exogenous school-term calendar phase** preserves the classic Grenfell–Bjørnstad **3.0×–3.5× $\mathrm{Hub} \to \mathrm{Sat}$ CCS hierarchy** (`r(Net, logP) = +0.554` to `+0.739`) and gravity distance decay purely from case counts.[^exp14] On strictly causal held-out forecasting (`1959–1965`), decoupling spatial regularization via two-stage residual Ridge unlocked gains over `AR_Biennial` at every horizon (`h = 1, 2, 4` weeks): zero-parameter `Gravity` won overall `LogMSE` and fadeout re-introduction `Brier`, while **information-theoretic screening (`Deseas_GCop` at $h = 1, 2$; `Uncond_q20` at $h = 4$) beat `Gravity`, `Pearson`, and `AR_Biennial` on top-decile epidemic-peak `Tail-MSE` at every single horizon (`-5.0%` to `-7.5%`)**.

## 13. Package Architecture Validated
`RenyiTransferEntropy.jl` runs all 14 experiments with a zero-dependency pure-Julia core (`dewaved_series`, `dewaved_renyi_te`, `gcopula_conditional_te`, `mack_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and `scoringutils 2.3.0`-verified probabilistic scoring rules; 69/69 unit tests passing) while exposing continuous `Associations.jl` $k$-NN and binning estimators through `ext/AssociationsExt.jl` ([Associations.jl Package Extension](/methods/associations-extension.md)).

[^exp01]: Experiment 01 synthetic calibration results.
[^exp02]: Experiment 02 BDBV spatial flow results.
[^exp03]: Experiment 03 BDBV delay and forecasting results.
[^exp04]: Experiment 04 NHS-EAD screening results.
[^exp05]: Experiment 05 NHS-EAD linear forecasting results.
[^exp06]: Experiment 06 NHS-EAD nonlinear forecasting results.
[^exp07]: Experiment 07 BDBV vintage-aware nowcasting and forecasting results.
[^exp08]: Experiment 08 official BDBV leaderboard benchmark results.
[^exp09]: Experiment 09 Kalman-Mack, pipeline-throughput, and causal EB-RTE official BDBV leaderboard results.
[^exp10]: Experiment 10 conditional RTE spillover vs. macro-wave confounding results.
[^exp11]: Experiment 11 16-configuration single-factor and leave-one-out RTE ablation results.
[^exp12]: Experiment 12 Ebola renewal dynamics, day-level nowcasting, and multi-lag/accel RTE ablation results.
[^exp13]: Experiment 13 NHS-EAD de-waved RTE, Gaussian-copula conditional TE, and lag-3 nowcasting results.
[^exp14]: Experiment 14 UK measles spatial RTE flows, CCS hierarchy, mediator-bias contrast, and two-stage forecasting results.
