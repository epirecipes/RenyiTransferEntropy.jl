# RenyiTransferEntropy.jl

A lightweight, pure-Julia (`epirecipes`-style) package for **Rényi Transfer Entropy (RTE)** in infectious disease dynamics, healthcare demand, and covariate-driven forecasting.

## Highlights

- **Exact Jizba–Kleinert–Shefaat (2012) Rényi Transfer Entropy** ($q > 0$, log-sum-exp stabilized and collapsing smoothly to Shannon transfer entropy as $q \to 1$), including **Conditional RTE** $T^R_{X \to Y \mid Z}(q)$ and surrogate-centered **Effective RTE**.
- **Domain-aware discretizers:** quantile binning, uniform binning, zero-separated **hurdle binning** (for zero-inflated incidence counts), and **Bandt–Pompe ordinal patterns**.
- **Structured surrogate inference:** stratified **`ConditionalShuffle`** (default for $q \ne 1$ and `conditional_renyi_te`, preserving $P(X_{\text{past}} \mid Y_{\text{past}}, Z_{\text{past}})$), period-locked **`SeasonalShift`** and calendar-aligned **`BlockShuffle`**, stationary **`CircularShift`**, **Markov block bootstrap** (Dimpfl & Peter 2013), and direct-DFT **`PhaseRandomize`**.
- **Confounding control & nowcasting primitives:** `dewaved_series` / `dewaved_renyi_te` (with overlap guard `smooth_window <= h`), bin-free regularized `gcopula_conditional_te`, exposure-weighted **Mack (1993)** chain-ladder MSEP (`mack_chain_ladder`), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and Hub probabilistic scoring rules (`score_wis`, `score_energy`, `score_presence`, `score_trend`).
- **Forecasting & screening toolkit:** lag-aware $(q, h)$ scans (`target_lag` reporting-delay alignment), `screen_predictors`, `build_lagged_design`, `fit_ridge`, `fit_gam_ridge`, `fit_gbm`, and `evaluate_forecasts`.
- **Nonparametric uncertainty quantification & Bayesian Context Trees (`v0.4.0`):** `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty` (auto bias-corrected pivotal CIs across all discrete Rényi orders), `gcopula_te_uncertainty` (Bartlett $N_{\text{eff}}$, Ince et al. 2017 digamma bias `gcopula_bias`, Fisher-$z$ CIs, leave-one-season-block-out `block_bca_interval` / `ci_bca`, BIC edge `pip`), exact variable-memory **Bayesian Context Trees** (`fit_bct`, `bct_log_marginal_likelihood`, Coupled Single-Tree `bct_te_uncertainty` with surrogate-free `log_bf10`/`pip`), coherent joint-season `pairwise_te_uncertainty`, and `uncertainty_screen_predictors`—cross-verified to ~1–16 ULP against CRAN `RTransferEntropy`, `infotheo`, `boot`, `BCT 1.3`, and R `stats`.
- **Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Value (`v0.5.0`, ported from `arte`):** `arimoto_conditional_entropy`, `arimoto_te_from_pmf`, `arimoto_te` (and `te_uncertainty(...; estimator=:arimoto)`—strictly $\ge 0$ and $= 0$ iff conditionally independent across all $q > 0$), `exceedance_te` & `threshold_profile` with permutation-equivariant `stepdown_maxt`, `SeasonalAnomalyShift` surrogates, signed mid-PIT `directional_te` (`mid_pit`, `hac_wald_stat`), and bounded proper `score_spherical`/`score_brier_pmf` with the exact order-2 `arimoto_spherical_bridge`—verified to **0.0–8.0 ULP** against R `arte`.
- **Zero external runtime dependencies** in the core package (Julia standard libraries only), plus an optional `Associations.jl` weak-dependency extension (`ext/AssociationsExt.jl`).

## Repository Layout

- [`src/`](src/) — `RenyiTransferEntropy.jl` pure-Julia core source code.
- [`ext/`](ext/) — Optional `Associations.jl` package extension (`associations_renyi_te`).
- [`vignettes/`](vignettes/) — Progressive 4-part, 15-vignette executable Quarto curriculum ([`vignettes/index.qmd`](vignettes/index.qmd)), from RTE basics and seasonal surrogates to de-waved/Gaussian-copula TE, nowcasting, pre-vaccination UK measles spatial flows, five Project Tycho US surveillance case studies (`Graphs.jl` directed networks + Rényi vs. Shannon benchmarks), nonparametric uncertainty bounds, exact variable-memory Bayesian Context Trees (`BCT`), and Arimoto–Rényi TE / threshold profiles / directional companions with CRAN R & `arte` reference parity.
- [`test/`](test/) — Mathematical, statistical, and benchmark test suite.
- [`wiki/`](wiki/) — [Open Knowledge Format (OKF v0.3)](https://github.com/open-knowledge-format/open-knowledge-format/blob/main/SPEC.md) research wiki tracking methods, datasets, hypotheses, experiments, and findings.
- [`experiments/`](experiments/) — Self-contained, reproducible experiment directories addressing structured hypotheses on synthetic epidemic testbeds, [`BDBV-Modeling-Hub`](https://github.com/InsightNet-US/BDBV-Modeling-Hub), [`NHS-EAD-forecast`](https://github.com/SPHERE-PPL/NHS-EAD-forecast), [`panelPomp::uk_measles`](https://rdrr.io/cran/panelPomp/man/uk_measles.html), and [Project Tycho Level 2](https://zenodo.org/records/12608994).

## Rendering & Verifying Vignettes

From the repository root:

```bash
julia vignettes/manifest.jl
julia --project=vignettes -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=vignettes vignettes/verify_vignettes.jl
quarto render vignettes
```
