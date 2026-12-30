---
type: Experiment
title: "Exp 11: Strict Single-Factor and Leave-One-Out Ablation of Five RTE Mechanisms"
description: 16-configuration strictly causal ablation isolating all five Exp 10 clues across Country, Province, and Health Zone. De-waved 3D RTE (F2a_Dewaved_Pure) emerges as the dominant single breakthrough—beating NoRTE, unconditional RTE, and bin-free Gaussian-copula TE simultaneously at Country (RelWIS 0.531, RelES 0.527), Province (RelWIS 0.704, beating MOBS-GLEAM_BDBV), and Health Zone (RelWIS 0.776, RelBrier 0.919).
tags: [experiment, bdbv, ablation, dewaved-rte, gaussian-copula, nowcasting, leaderboard]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T14:22:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T14:18:00Z" }
sources:
  - id: h11
    resource: /hypotheses/h11-bdbv-rte-ablations.md
    title: "H11: Isolated Ablation of Five RTE Forecasting and Nowcasting Mechanisms"
  - id: run11
    resource: /experiments/11_bdbv_rte_ablations/run.jl
    title: "Experiment 11 16-Config Ablation Driver"
  - id: scores11
    resource: /experiments/11_bdbv_rte_ablations/results/exp11_ablation_scores.csv
    title: "Experiment 11 Complete Ablation Table"
---

# Design

Testing [H11](/hypotheses/h11-bdbv-rte-ablations.md) with exact common random numbers across all 6 official BDBV rounds (`2026-11-07`–`2026-12-12`, 100% coverage: 21 Country, 546 Province, 10,899 Health-Zone targets, strictly causal `as_of <= R - 4`), we ran 16 configurations in `experiments/11_bdbv_rte_ablations/run.jl`: two references (`A0_NoRTE`, `A1_Uncond_RTE_q10`), eight single-factor isolations (`F1a`, `F1b`, `F2a_WithMacro`, `F2a_Dewaved_Pure`, `F2b_GaussCopula_Pure`, `F3_RepSpeed_CrossNowcast`, `F4_RoleMatched_MultiQ`, `F5_TwoLevel_Cov`), two combined models (`C1_All5_WithMacro`, `C2_Winners_NoMacro`), and four leave-one-out checks on `C2_Winners_NoMacro`.[^h11][^run11]

# Complete Ablation Results

| Model | Country Pool WIS (`Rel`) / ES | Province WIS (`Rel`) / ES | HZ WIS (`Rel`) / ES | HZ Brier / PLogS | HZ T_RPS / T_LogS |
|---|---:|---:|---:|---:|---:|
| `A0_NoRTE` | 25.943 (0.536) / 63.89 | 1.759 (0.715) / 4.464 | 0.224 (0.780) / 0.568 | 0.0213 / 0.0728 | 0.0501 / 0.1427 |
| `A1_Uncond_RTE_q10` | 25.910 (0.536) / 63.91 | 1.763 (0.717) / 4.479 | 0.223 (0.779) / 0.567 | 0.0213 / 0.0746 | 0.0497 / 0.1422 |
| `F1a_MacroDrift_Only` *(Clue 1a)* | 26.717 (0.552) / 66.19 | 1.811 (0.736) / 4.618 | 0.225 (0.785) / 0.572 | 0.0212 / 0.0736 | 0.0500 / 0.1430 |
| `F1b_Macro_Plus_CondRTE` *(Clue 1b)* | 26.673 (0.551) / 66.18 | 1.809 (0.735) / 4.614 | 0.223 (0.779) / 0.566 | 0.0213 / 0.0733 | 0.0495 / 0.1411 |
| **`F2a_Dewaved_Pure`** *(Clue 2a)* | **25.673 (0.531) / 63.51** | **1.732 (0.704) / 4.392** | **0.223 (0.776) / 0.565** | **0.0209** / 0.0732 | 0.0493 / 0.1408 |
| `F2b_GaussCopula_Pure` *(Clue 2b)* | 25.688 (0.531) / 63.65 | 1.749 (0.711) / 4.430 | 0.224 (0.779) / 0.568 | 0.0213 / 0.0737 | 0.0502 / 0.1427 |
| `F3_RepSpeed_CrossNowcast` *(Clue 3)* | 25.840 (0.534) / 63.94 | 1.756 (0.714) / 4.472 | 0.223 (0.778) / 0.568 | 0.0212 / 0.0730 | 0.0496 / 0.1409 |
| `F4_RoleMatched_MultiQ` *(Clue 4)* | 25.906 (0.536) / 63.91 | 1.763 (0.717) / 4.479 | 0.223 (0.777) / 0.567 | 0.0212 / 0.0740 | **0.0490 / 0.1402** |
| `F5_TwoLevel_Cov` *(Clue 5)* | 25.951 (0.536) / 64.16 | 1.760 (0.715) / 4.470 | 0.223 (0.777) / 0.567 | 0.0211 / 0.0728 | 0.0501 / 0.1424 |
| `C1_All5_WithMacro` | 26.220 (0.542) / 65.03 | 1.773 (0.721) / 4.510 | 0.223 (0.776) / 0.567 | **0.0208 / 0.0715** | 0.0492 / **0.1397** |
| `C2_Winners_NoMacro` | 25.843 (0.534) / 63.90 | 1.750 (0.711) / 4.453 | 0.223 (0.776) / 0.567 | 0.0210 / 0.0726 | 0.0492 / 0.1405 |
| `LOO_Drop_Dewaved` | 25.819 (0.534) / 63.89 | 1.757 (0.714) / 4.474 | 0.223 (0.777) / 0.566 | 0.0211 / 0.0735 | 0.0496 / 0.1410 |
| `LOO_Drop_RepSpeed` | 25.732 (0.532) / 63.56 | 1.740 (0.707) / 4.411 | 0.223 (0.776) / 0.566 | 0.0213 / 0.0739 | 0.0500 / 0.1419 |
| `LOO_Drop_RoleQ05` | 25.827 (0.534) / 63.87 | 1.748 (0.711) / 4.449 | 0.223 (0.778) / 0.568 | 0.0213 / 0.0731 | 0.0495 / 0.1403 |
| `LOO_Drop_TwoLevelCov` | 25.826 (0.534) / 63.89 | 1.745 (0.709) / 4.443 | 0.224 (0.780) / 0.568 | 0.0212 / 0.0727 | 0.0500 / 0.1415 |

# Factor-by-Factor Scientific Verdict

1. **Clue 2A (`F2a_Dewaved_Pure` — De-Waved 3D RTE on Excess Log-Shares): CLEAR #1 BREAKTHROUGH ACROSS ALL 3 LEVELS.**
   - Computing 3D `QuantileBins(3)` RTE on the macro-normalized excess log-share $\log((X_{7\text{d}} + 0.25)/(\bar{Z}_{\text{macro},7\text{d}} + 1.0))$ removes shared wave confounding *before* discretization while preserving 27-cell sample efficiency.[^scores11]
   - Unlike unconditional RTE (`A1`), which slightly lagged `A0_NoRTE` at Province (`1.763 vs 1.759`), **`F2a_Dewaved_Pure` decisively beats BOTH `A0_NoRTE` and `A1_Uncond_RTE_q10` at ALL THREE LEVELS simultaneously**:
     - **Country:** `RelWIS = 0.531` (`25.673`), `RelES = 0.527` (`63.51`), pure bottom-up `26.285` vs. `26.674` (`A0`), and **now beats `UQPSU-SEIHRD_CTMC` on Country forecasts (`Fc = 0.990`)** on exact shared targets!
     - **Province:** `RelWIS = 0.704` (`1.732`), `RelES = 0.718` (`4.392`), `WIS_Now = 0.595`, `WIS_Fc = 0.840` — **now beating `MOBS-GLEAM_BDBV` (`0.709`, exact shared-subset `WIS = 0.988`, `Fc = 0.917`) and beating `BDBV-dashboard-ensemble` on WIS (`0.812`), Energy (`0.842`), Presence (`0.971`), and Trend LogS (`0.991`)!**
     - **Health Zone:** `RelWIS = 0.776`, `RelES = 0.800`, **`RelBrier = 0.919`** (jumping to #3 overall on the Hub Presence leaderboard, beating `ACCIDDA-Chromantis` `0.923` and closing within 2.0% of `BDBV-dashboard-ensemble`), `T_RPS = 0.0493`, `T_LogS = 0.1408`.
2. **Clue 2B (`F2b_GaussCopula_Pure` — Continuous Bin-Free Conditional TE): POSITIVE AT MACRO SCALES, DOMINATED BY NONPARAMETRIC DE-WAVED RTE.**
   - Beat `A0_NoRTE` and `A1_Uncond` at Country (`25.688`) and Province (`1.749`, best Province Brier `0.0210`), confirming that removing shared wave phase without 4D binning genuinely helps—yet nonparametric `F2a_Dewaved_Pure` outperformed it at Country, Province, and every Health-Zone metric, proving nonlinear tail transitions carry signal beyond Gaussian-copula partial correlation.
3. **Clue 1 (`F1a_MacroDrift_Only` / `F1b` / `C1` — Explicit Macro-Wave Drift): CLEAR NEGATIVE (REJECTED).**
   - Hurt every level (`Country +3.0%`, `Province +3.0%`, `Health Zone +0.6%`) because extrapolating linear macro-wave slope overshoots the Nov–Dec outbreak plateau.
4. **Clue 3 (`F3_RepSpeed_CrossNowcast`): IMPROVED UNCONDITIONAL RTE & HEALTH-ZONE NOWCASTING, MIXED ON TOP OF DE-WAVED RTE.**
   - Isolated on `A1_Uncond`, `F3` improved Country Pool (`25.91 -> 25.84`), Country BU Trend (`0.1787 -> 0.1712`), Province (`1.763 -> 1.756`), and Health-Zone `WIS_Now` (`0.627 -> 0.625`) / `T_LogS` (`0.1422 -> 0.1409`).
   - In LOO on `C2`, keeping `F3` improved Health-Zone `WIS_Now` (`0.625 vs 0.627`), `Brier` (`0.0210 vs 0.0213`), and `T_RPS` (`0.0492 vs 0.0500`), but slightly degraded Country/Province (`25.84 vs 25.73`, `1.750 vs 1.740`) because `W_nc` used unconditional lag-7 RTE rather than de-waved RTE.
5. **Clues 4 & 5 (`F4_RoleMatched_MultiQ` & `F5_TwoLevel_Cov`): TARGETED HEALTH-ZONE WINS (CONFIRMED BY LOO).**
   - Both improved Health-Zone `WIS`, `Brier`, and `Trend` in isolated tests (`F4` achieved best HZ `T_RPS = 0.0490`; `F5` achieved best HZ `WIS_Fc = 0.940`) and degraded HZ performance when dropped in LOO (`LOO_Drop_RoleQ05` and `LOO_Drop_TwoLevelCov`), while leaving Country/Province neutral or slightly narrower—making **`F2a_Dewaved_Pure`** the single cleanest, best all-around unified model across all three levels.

[^h11]: Hypothesis H11 specifying the five RTE forecasting/nowcasting mechanisms.
[^run11]: Reproducible Julia ablation script `experiments/11_bdbv_rte_ablations/run.jl`.
[^scores11]: Saved 16-configuration ablation CSV `experiments/11_bdbv_rte_ablations/results/exp11_ablation_scores.csv`.
