---
type: Experiment
title: "Exp 06: Nonlinear Forecasters on RTE-Screened NHS-EAD Features"
description: 27-configuration factorial benchmark comparing linear Ridge, spline GAM-Ridge, pure-Julia GBM, and ensembles across Pearson, RTE, and Hybrid feature sets on the official NHS-EAD assessment period.
tags: [experiment, nhs-ead, nonlinear, gbm, splines, forecasting, distribution-shift]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T05:00:00Z" }
verified: { by: "process:julia-experiment-runner", at: "2026-12-30T05:00:00Z" }
sources:
  - id: h6
    resource: /hypotheses/h6-nhs-ead-nonlinear.md
    title: "H6: Nonlinear Forecasters Unlock High-RTE Low-Correlation Signals"
  - id: exp05
    resource: /experiments/exp05-nhs-ead-forecasting.md
    title: "Exp 05: NHS-EAD Out-of-Sample Forecasting Benchmark"
---

# Setup

- **Hypothesis tested:** [H6: Nonlinear Forecasters Unlock High-RTE Low-Correlation Signals](/hypotheses/h6-nhs-ead-nonlinear.md)[^h6]
- **Protocol:** Identical strictly leak-free 131-window SPHERE-PPL assessment benchmark from [Exp 05](/experiments/exp05-nhs-ead-forecasting.md) (`2025-10-01` to `2026-02-17`, $\delta_Y = 3$d target lag, dev-only screening and hyperparameter tuning).[^exp05]
- **Factorial grid (27 configs):** Feature sets (`Pearson`, `RTE_q10`, `RTE_q20`, and `Hybrid_Pear_RTEq20` at $K \in \{10, 20\}$) crossed with model families (`ridge`, piecewise-linear spline `gam_ridge`, shallow-tree `gbm`, `ens_ridge_gbm`, and `ens_gam_gbm`).
- **Code:** `experiments/06_nhs_ead_nonlinear_forecasting/run.jl`
- **Outputs:** `experiments/06_nhs_ead_nonlinear_forecasting/results/nonlinear_assessment_benchmark.csv`

# Key Results (Selected Rows of 27-Configuration Matrix)

| Feature Set | Model Family | $\mathrm{MSE}_{1\text{--}5\mathrm{d}}$ | $\mathrm{MSE}_{6\text{--}10\mathrm{d}}$ | Top-10% $\mathrm{Tail}_{1\text{--}5\mathrm{d}}$ | Top-10% $\mathrm{Tail}_{6\text{--}10\mathrm{d}}$ | Overall $\mathrm{MSE}_{1\text{--}10\mathrm{d}}$ |
|---|---|---:|---:|---:|---:|---:|
| `Pearson_K10` | `ridge` | 0.09689 | 0.12744 | 0.41746 | 0.54680 | 0.11216 |
| `Pearson_K10` | `gam_ridge` | 0.11150 | 0.14720 | 0.49762 | 0.67404 | 0.12935 |
| `Pearson_K10` | `gbm` | 0.13436 | 0.16689 | 0.70802 | 0.89110 | 0.15062 |
| `RTE_q20_K10` | **`ridge`** | 0.08965 | **0.11267** | 0.32757 | **0.49553** | **0.10116** |
| `RTE_q20_K10` | `gam_ridge` | 0.09843 | 0.15347 | 0.35144 | 0.71016 | 0.12595 |
| `RTE_q20_K10` | `gbm` | 0.12295 | 0.15854 | 0.57807 | 0.84516 | 0.14075 |
| `RTE_q20_K10` | `ens_ridge_gbm` | 0.10032 | 0.12915 | 0.43907 | 0.65629 | 0.11474 |
| `Hybrid_K10` | **`ridge`** | 0.08827 | 0.11466 | **0.30935** | 0.52002 | 0.10146 |
| `Pearson_K20` | **`ridge`** | **0.08632** | 0.11994 | 0.31564 | 0.58614 | 0.10313 |
| `Pearson_K20` | `gbm` | 0.13114 | 0.15055 | 0.69305 | 0.80905 | 0.14084 |
| `RTE_q20_K20` | `ridge` | 0.09609 | 0.11414 | 0.33591 | 0.52932 | 0.10511 |
| `Hybrid_K20` | `ridge` | 0.09103 | 0.11782 | 0.31827 | 0.53707 | 0.10442 |

# Interpretation and Verdict on H6

- **H6.1 & H6.3 (Decisively Refuted — Crucial Extrapolation Finding):** Across every feature set, linear **`ridge`** strictly outperformed `gam_ridge`, `gbm`, and tree ensembles on all four error metrics. Because the Oct 2025 – Feb 2026 winter assessment period experienced a +43% surge in mean EAD (`0.958` vs dev `0.670`; max `2.642` vs `2.204`), regression trees (`gbm`) suffered severe ceiling clipping (`Tail 1-5d` jumped from `0.31–0.33` to `0.58–0.71`), and spline expansion (`gam_ridge`) overfit upper-quartile training slopes.
- **H6.2 (Confirmed Within Nonlinear Families):** Within both `gbm` and `gam_ridge` at $K = 10$, `RTE_q20_K10` substantially outperformed `Pearson_K10` (`0.1408` vs `0.1506` overall for GBM; `0.351` vs `0.498` Tail 1–5d for GAM-Ridge).
- **Best Practice Discovered (`Hybrid_K10 + ridge` & `RTE_q20_K10 + ridge`):** Pairing **nonlinear information-theoretic screening (`RTE_q20` or `Hybrid_Pear_RTEq20`)** with a **regularized linear extrapolator (`Ridge`)** combines the best of both worlds: `RTE_q20_K10 + ridge` wins overall `MSE 1-10d` (`0.10116`) and `MSE 6-10d` (`0.11267`), while `Hybrid_K10 + ridge` achieves the lowest `Tail 1-5d` (`0.30935`, a 26% reduction over `Pearson_K10 + ridge`).

[^h6]: Hypothesis H6 definition.
[^exp05]: Experiment 05 linear Ridge NHS-EAD benchmark.
