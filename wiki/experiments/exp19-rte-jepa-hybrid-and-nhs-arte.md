---
type: Experiment
title: "Exp 19: v0.6.0 ARTE in Hybrid TriParadigm + JEPA on BDBV & Surge Screening on NHS-EAD"
description: Strictly zero-leakage evaluation of v0.6.0 Arimoto q=2.0 + continuous-residualized mid-PIT directional_te standalone and inside TriParadigm (JEPA + DSA + Renyi) on all 546 BDBV locations (9 rounds) plus a 14-arm ARTE/Exceedance/BCT ablation on 131 NHS-EAD windows.
tags: [experiment, bdbv, nhs-ead, arimoto, arte, directional, thresholds, bct, jepa, triparadigm, forecasting]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-31T07:05:00Z" }
sources:
  - id: h19
    resource: /hypotheses/h19-rte-jepa-hybrid-and-nhs-arte.md
    title: "H19: v0.6.0 ARTE in Hybrid JEPA + TriParadigm BDBV Ensembles and NHS-EAD Surge Forecasting"
  - id: exp18
    resource: /experiments/exp18-bdbv-arte-ablation.md
    title: "Exp 18: Does Porting `arte` (v0.5.0) Improve BDBV Nowcasting & Forecasting?"
  - id: exp13
    resource: /experiments/exp13-nhs-ead-dewaved-gcopula.md
    title: "Exp 13: De-Waved RTE, Bin-Free Gaussian-Copula Conditional TE, and Lag-3 Nowcasting on NHS-EAD"
---

# Setup

To test [H19](/hypotheses/h19-rte-jepa-hybrid-and-nhs-arte.md), we ran two strictly causal benchmarks in `experiments/19_rte_jepa_hybrid_and_nhs_arte/`:[^h19][^exp18][^exp13]

1. **Part A (BDBV `TriParadigm` + `v0.6.0` ARTE):** Exported 9 official Hub rounds (`2026-10-31`..`2026-12-26`, `546` DRC locations, `100` trajectories) for both the Exp 18 base (`Renyi-A4-ARTE-v060`, `residualize_y = true` vs `false`) and an exact apples-to-apples graft onto the zero-tuning `run_noleak.jl` engine (`Renyi-D2-NoLeak-ARTE`, verified bit-for-bit invariant with `max|diff| = 0.0` under `+9,999` post-`as_of` perturbation), evaluated head-to-head inside `TriParadigm` (`JEPA + DSA + Renyi`) on the official `bdbv_eval.py` engine (`cutoff = 2026-11-28`, `as_of = 2026-12-27`).
2. **Part B (NHS-EAD `v0.6.0` ARTE / Exceedance / Disjoint BCT):** 14-arm ablation on the exact 131-window SPHERE-PPL benchmark (`dev = 1..930`, `269` covariates, 3-day target reporting lag `target_lag = 3`, dev Q85 surge threshold `1.0158`).

# Key Results

## Part A: BDBV 546-Location & Focal-12 Head-to-Head (`cutoff = 2026-11-28`)

| Model | Tier | Country `relWIS` | Province `relWIS` (`TrRPS`) | All-519 HZ `relWIS` (`WIS` / `Brier`) | Focal-12 HZ `relWIS` |
|---|---|---:|---:|---:|---:|
| **`Tri-Full-ARTE-QuantP` (Exp18 base)** | Full (`Hub+SitRep`) | 0.5147 | 0.6105 (`0.0953`) | **0.6588** (`0.206` / **0.01533**) | **0.6787** |
| **`Tri-Full-ARTE-QuantP` (NoLeak base)** | Full (`Hub+SitRep`) | 0.4438 | 0.5882 (`0.0967`) | **0.6600** (**0.204** / `0.01603`) | 0.6860 |
| `Tri-Full-ARTE-PreqQ` (NoLeak base) | Full (`Hub+SitRep`) | 0.4245 | 0.5816 (`0.0969`) | 0.6653 (`0.205` / `0.01639`) | 0.6912 |
| `Tri-Full-Base-PreqQ` (`Renyi-D2-NoLeak`) | Full (`Hub+SitRep`) | 0.4245 | 0.5803 (`0.0978`) | 0.6624 (`0.206` / `0.01638`) | 0.6840 |
| `JEPA-v21-SitRep` (standalone) | Full (`Hub+SitRep`) | **0.4223** | **0.4882** (`0.0914`) | 0.7123 (`0.140` / `0.01171`) | 0.7577 |
| `Tri-HubOnly-Base-PreqQ` | Hub-Only | **0.4479** | **0.6690** (`0.1003`) | **0.7072** (`0.219` / `0.01758`) | **0.7207** |
| `Tri-HubOnly-ARTE-PreqQ` (NoLeak base) | Hub-Only | **0.4479** | 0.6700 (`0.1006`) | 0.7113 (`0.218` / `0.01754`) | 0.7276 |
| `JEPA-v21-Triangle` (standalone) | Hub-Only | 0.4883 | 0.6940 (`0.0965`) | 0.7595 (`0.150` / `0.01258`) | 0.8085 |
| `Renyi-D2-NoLeak-ARTE` (standalone) | Hub-Only | 0.7225 | 0.8955 (`0.0980`) | 0.8317 (**0.260** / `0.01796`) | 0.9977 |
| `Renyi-D2-NoLeak` (standalone) | Hub-Only | 0.7225 | 0.8931 (`0.0993`) | 0.8154 (`0.262` / `0.01804`) | 0.9636 |

Key BDBV diagnostics:
- **Causal invariance audit:** Both `Renyi-D2-NoLeak-ARTE` (`max|diff| = 0.0`) and `Tri-HubOnly/Full-ARTE-PreqQ` (`max|w_diff| = 0.0`, `max|traj_diff| = 0.0`) passed the `+9,999` future-perturbation test bit-for-bit.
- **Why `TriParadigm` beats standalone `JEPA`:** On the **100% Hub-Only tier**, `TriParadigm` (`JEPA-Triangle + DSA + Renyi`) beats `JEPA-v21-Triangle` across **all three levels** (`-8.3%` Country, `-3.6%` Province, `-6.9%` All-519 HZ, `-10.9%` Focal-12 HZ). On the **Full-Information tier**, `Tri-Full-ARTE-QuantP` sets a new Health Zone record (`0.6588` / `0.6600` all-519, `0.6787` Focal-12 vs. `JEPA-v21-SitRep` `0.7123` / `0.7577`).
- **Second-order TE swap vs. first-order base/ensemble effect:** On the zero-tuning `run_noleak.jl` base (`z >= 1.96` gate), `v0.6.0` continuous-residualized `directional_te` boosted the causal OLS province drift slope $\hat{\beta}_{\text{ARTE}}$ 10× on `2026-11-28` (`0.128` vs `0.013` unsigned) and improved standalone Province Trend RPS (`0.0980` vs `0.0993`), Province/HZ Brier, and raw HZ WIS (`0.260` vs `0.262`), while aggregate `relWIS` changed by only `±0.002–0.015`. In contrast, Exp 18's tuned `prov_thru` base under-predicted `2026-10-31` and `2026-11-14` (`0.940` Country `relWIS`), proving that zero-tuning reporting calibration matters far more at macro scale than the choice of TE estimator.

## Part B: NHS-EAD 131-Window Surge Forecasting Benchmark

| Strategy | MSE 1–5d | MSE 6–10d | MSE 1–10d | Tail 1–5d | Tail 6–10d | `WIS_All` |
|---|---:|---:|---:|---:|---:|---:|
| `S0_AR_Calendar` | 0.11776 | 0.12506 | 0.12141 | 0.50764 | 0.58164 | 0.1791 |
| `S1_JKS_q20_K10` | 0.09105 | 0.12010 | **0.10557** | 0.30316 | 0.54477 | 0.1647 |
| `S2_JKS_q20_K10_PlusNC` | 0.09159 | **0.11995** | 0.10577 | **0.30087** | 0.54401 | **0.1646** |
| `A1_Arimoto_q05_K10` | 0.09236 | 0.12149 | 0.10692 | 0.31390 | 0.56140 | 0.1657 |
| `A2_Arimoto_q20_K10` | 0.09377 | 0.12216 | 0.10796 | 0.32574 | 0.56483 | 0.1663 |
| `A5_Exceedance_Q85_K10_PlusNC` | 0.09216 | 0.14305 | 0.11760 | 0.32874 | 0.72330 | 0.1725 |
| **`A9_Hybrid_Arimoto_Exceed_NC`** | **0.09039** | 0.12739 | 0.10889 | 0.31800 | 0.59641 | 0.1667 |
| **`A10_Hybrid_Arimoto_BCT_NC`** | 0.09662 | 0.12418 | 0.11040 | 0.33208 | **0.51631** | 0.1694 |

Key NHS-EAD findings:
- **`Exceed_Q85` discovered community staffing triggers missed by JKS:** `Sirona BNSSG % Staffing Reduction` (#1) and `Sirona SASS % Staffing Reduction` (#3) emerged as top upper-tail surge predictors; combining `Arimoto q = 2.0 + Exceedance Q85` produced the **best Day-0 nowcaster (`MSE = 0.03003`, `-86.4%` vs lag-3 persistence)** and **best 1–5d MSE (`0.09039`, `-23.2%` vs AR)**.
- **`Arimoto + Disjoint BCT` won 6–10d extreme tail MSE (`0.51631`, `-5.1%` vs JKS)** by surfacing SevernSide out-of-hours GP call triage volumes alongside hospital escalation beds.
- **Horizon specialization:** Standalone binary `Exceedance_Q85` degrades at 6–10d (`0.14305`) because threshold indicators discard sub-threshold persistence, whereas `S1/S2_JKS_q20` keeps the lowest full 1–10d average MSE (`0.10557`, `WIS 0.1646`).

[^h19]: Hypothesis H19 on v0.6.0 ARTE in BDBV TriParadigm ensembles and NHS-EAD surge forecasting.
[^exp18]: Experiment 18 BDBV ARTE ablation.
[^exp13]: Experiment 13 NHS-EAD baseline.
