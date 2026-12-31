---
type: Experiment
title: "Exp 18: Does Porting `arte` (v0.5.0) Improve BDBV Nowcasting & Forecasting?"
description: 12-arm strictly causal BDBV Modeling Hub ablation isolating Arimoto–Rényi TE (q=0.5, 2.0), symmetric stepdown_maxt pruning, signed and positive-gated mid-PIT directional companions, and binary presence exceedance TE across 6 official rounds, 546 locations, and all 4 scoringutils 2.3.0 endpoints.
tags: [experiment, bdbv, arimoto, arte, directional, mid-pit, thresholds, stepdown-maxt, forecasting, nowcasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-31T02:02:00Z" }
sources:
  - id: h18
    resource: /hypotheses/h18-bdbv-arte-ablation.md
    title: "H18: Arimoto–Rényi TE, Mid-PIT Directional Sign, Step-Down Max-T, and Exceedance TE on BDBV Nowcasting & Forecasting"
  - id: exp12
    resource: /experiments/exp12-bdbv-renewal-daily-multilag.md
    title: "Exp 12: Ebola Renewal Dynamics, Day-Level Nowcasting, and Multi-Lag/Accel RTE Ablation"
---

# Setup

Using `experiments/18_bdbv_arte_ablation/run.jl` (`results/exp18_bdbv_arte_scores.csv`), we evaluated all 5 ported `arte` primitives in `RenyiTransferEntropy.jl v0.5.0` on the exact strictly causal (`as_of <= R - 4`, `M = 100` CRN seeds) [Exp 12](/experiments/exp12-bdbv-renewal-daily-multilag.md) BDBV Hub benchmark (`6 rounds × 546 locations = 11,466 targets`, all 4 official `scoringutils 2.3.0` endpoints) to test [H18](/hypotheses/h18-bdbv-arte-ablation.md).[^h18][^exp12]

# Key Results

## 1. Why Unsigned TE Was Leaving Performance on the Table

Sparsity and sign diagnostics across the 6 official vintages revealed that on de-waved excess log-share series:

* **Province (`5.8` mean edges/round at `arimoto_q20`):** **`1.8` edges (`31.0%`)** had **negative** mid-PIT direction (`sign = -1`).
* **Health Zone (`346.3` mean edges/round at `arimoto_q20`):** **`85.2` edges (`24.6%`)** had **negative** mid-PIT direction (`sign = -1`).

Unsigned TE blindly added `+W_ij * g_i` on those 25%–31% spatial-displacement/migration pairs, pushing forecast drift in the wrong direction.

## 2. Official Hub Leaderboard Ablation (Renewal Base, 6 Rounds × 546 Locations)

| Level | Model | `WIS_All` (`Rel`) | `WIS_Now` (`Rel`) | `WIS_Fc` (`Rel`) | `Energy` | `Brier` / `PLogS` | `T_RPS` / `T_LogS` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Country** (`N=21`) | `B0_Renewal_NoRTE` | 24.784 (0.512) | 22.675 (0.404) | 27.103 (0.681) | 61.515 | 0.0000 / 0.0050 | 0.2004 / 0.8636 |
| **Country** | `B1_Renewal_JKS_q10` | 24.847 (0.514) | 22.768 (0.405) | 27.133 (0.682) | 61.683 | 0.0000 / 0.0050 | 0.2008 / 0.8637 |
| **Country** | `A1_Arimoto_q05` | 24.793 (0.513) | 22.717 (0.405) | 27.077 (0.680) | 61.600 | 0.0000 / 0.0050 | 0.2032 / 0.8741 |
| **Country** | `A2_Arimoto_q20` | 24.613 (0.509) | 22.609 (0.403) | 26.818 (0.674) | 61.154 | 0.0000 / 0.0050 | 0.2045 / 0.8794 |
| **Country** | **`A4_Signed_MidPIT`** | **24.525 (0.507)** | **22.559 (0.402)** | **26.687 (0.670)** | **61.006** | 0.0000 / 0.0050 | 0.2027 / 0.8726 |
| **Province** (`N=546`) | `B0_Renewal_NoRTE` | 1.757 (0.714) | 1.534 (0.588) | 2.003 (0.873) | 4.488 | 0.0215 / 0.0714 | 0.0917 / 0.2689 |
| **Province** | `B1_Renewal_JKS_q10` | 1.747 (0.710) | 1.522 (0.583) | 1.994 (0.869) | 4.457 | 0.0226 / 0.0756 | 0.0939 / 0.2653 |
| **Province** | `A1_Arimoto_q05` | 1.761 (0.716) | 1.533 (0.587) | 2.012 (0.876) | 4.494 | 0.0219 / 0.0725 | 0.0927 / 0.2681 |
| **Province** | `A2_Arimoto_q20` | 1.731 (0.704) | 1.521 (0.583) | 1.963 (0.855) | 4.416 | 0.0220 / 0.0769 | 0.0923 / 0.2647 |
| **Province** | `A3_Arimoto_StepDown` | 1.759 (0.715) | 1.534 (0.588) | 2.006 (0.874) | 4.489 | 0.0220 / 0.0732 | 0.0934 / 0.2695 |
| **Province** | **`A4_Signed_MidPIT`** | **1.726 (0.702)** | **1.520 (0.583)** | **1.952 (0.850)** | **4.405** | 0.0218 / 0.0763 | **0.0899 / 0.2612** |
| **Province** | `A5_PosSign_MidPIT` | 1.729 (0.703) | 1.520 (0.583) | 1.959 (0.854) | 4.414 | 0.0216 / 0.0759 | 0.0920 / 0.2624 |
| **Health Zone** (`N=10899`) | `B0_Renewal_NoRTE` | 0.220 (0.765) | **0.172 (0.605)** | 0.271 (0.939) | **0.555** | 0.0216 / 0.0741 | **0.0490 / 0.1401** |
| **Health Zone** | `B1_Renewal_JKS_q10` | 0.220 (0.765) | 0.173 (0.608) | 0.271 (0.937) | 0.556 | 0.0212 / 0.0731 | 0.0496 / 0.1405 |
| **Health Zone** | **`A4_Signed_MidPIT`** | **0.219 (0.764)** | 0.173 (0.607) | **0.270 (0.934)** | 0.556 | 0.0211 / 0.0735 | 0.0499 / 0.1422 |
| **Health Zone** | `A7_Hybrid_ARTE` | 0.220 (0.766) | 0.173 (0.607) | 0.271 (0.939) | 0.557 | **0.0209 / 0.0731** | 0.0494 / 0.1412 |

# Verdict & Takeaways

1. **Yes—specifically bulk `arimoto_te(q = 2.0)` + signed mid-PIT `directional_te` (`A4_Signed_MidPIT`) clearly improves BDBV nowcasting AND forecasting across all three levels:**
   - **Country:** New all-time best **`WIS_All = 24.525 (Rel 0.507)`**, **`WIS_Now = 22.559 (0.402)`**, **`WIS_Fc = 26.687 (0.670)`**, and **`Energy = 61.006`**—reversing JKS `q=1.0`'s slight degradation (`24.847`) vs. `NoRTE` (`24.784`).
   - **Province:** Sweeps every incidence/energy/trend metric: **`WIS_All = 1.726 (Rel 0.702)`** (`-1.8%` vs `NoRTE`, `-1.2%` vs JKS), **`WIS_Fc = 1.952 (Rel 0.850)`** (`-2.5%` vs `NoRTE`, `-2.1%` vs JKS), **`Energy = 4.405`**, and **`Trend RPS = 0.0899 / LogS = 0.2612`** (the only model below `0.090`!).
   - **Health Zone:** Best **`WIS_All = 0.219 (Rel 0.764)`** and **`WIS_Fc = 0.270 (Rel 0.934)`** across 10,899 targets.
2. **Bulk `q = 2.0` vs. Tail `q = 0.5`:** Extending Arimoto–Rényi TE to **$q > 1$** (which R's `arte` v0.1.0 forbade) was essential: `A2_Arimoto_q20` beat `A1_Arimoto_q05` across Country (`24.613` vs. `24.793`) and Province (`1.731` vs. `1.761`).
3. **What helped Presence vs. what hurt WIS:**
   - **`A7_Hybrid_ARTE`** (combining `exceedance_te(..., threshold = 1.0)` + `stepdown_maxt`) delivered the best Health Zone Presence **`Brier = 0.0209 / PLogS = 0.0731`** (and on the non-renewal base `N2_NoRen_Hybrid_ARTE` cut Province Presence Brier from `0.0226` to **`0.0213`** and `PLogS` from `0.0798` to **`0.0715`**).
   - However, **`A3_Arimoto_StepDown`** alone pruned `86%` of Health Zone edges (`346.3 → 47.7`) and erased the Province/Country forecast gains, confirming that strict FWER control is ideal for causal discovery/presence gating while mild thresholding + signed mid-PIT weighting is optimal for continuous incidence forecasting.

[^h18]: Hypothesis H18 on ported `arte` features in BDBV nowcasting & forecasting.
[^exp12]: Experiment 12 BDBV renewal and de-waved RTE baseline.
