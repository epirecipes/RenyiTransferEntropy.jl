# RenyiTransferEntropy.jl

A lightweight, pure-Julia (`epirecipes`-style) package for **Rényi Transfer Entropy (RTE)** in infectious disease dynamics and covariate-driven forecasting.

## Highlights

- **Exact Jizba–Kleinert–Shefaat (2012) Rényi Transfer Entropy** ($q > 0$, log-sum-exp stabilized and collapsing smoothly to Shannon transfer entropy as $q \to 1$), including **Conditional RTE** $T^R_{X \to Y \mid Z}(q)$ and surrogate-centered **Effective RTE**.
- **Domain-aware discretizers:** quantile binning, uniform binning, zero-separated **hurdle binning** (for zero-inflated incidence counts), and **Bandt–Pompe ordinal patterns**.
- **Structured surrogate inference:** stratified **`ConditionalShuffle`** (default for $q \ne 1$ and `conditional_renyi_te`, preserving $P(X_{\text{past}} \mid Y_{\text{past}}, Z_{\text{past}})$), period-locked **`SeasonalShift`** and calendar-aligned **`BlockShuffle`**, stationary **`CircularShift`**, **Markov block bootstrap** (Dimpfl & Peter 2013), and direct-DFT **`PhaseRandomize`**.
- **Confounding control & nowcasting primitives:** `dewaved_series` / `dewaved_renyi_te` (with overlap guard `smooth_window <= h`), bin-free regularized `gcopula_conditional_te`, exposure-weighted **Mack (1993)** chain-ladder MSEP (`mack_chain_ladder`), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and Hub probabilistic scoring rules (`score_wis`, `score_energy`, `score_presence`, `score_trend`).
- **Forecasting & screening toolkit:** lag-aware $(q, h)$ scans (`target_lag` reporting-delay alignment), `screen_predictors`, `adjust_pvalues` (BH/BY/Holm multiplicity control), `build_lagged_design`, `fit_ridge` (with optional differential `feature_weights`), `fit_gam_ridge`, `fit_gbm`, and `evaluate_forecasts`.
- **Nonparametric uncertainty quantification & Bayesian Context Trees:** `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty` (auto bias-corrected pivotal CIs across all discrete Rényi orders, guarded against `< 2` informative blocks), `gcopula_te_uncertainty` (Bartlett $N_{\text{eff}}$, Ince et al. 2017 digamma bias `gcopula_bias`, rank-revealing Fisher-$z$ CIs, leave-one-season-block-out `block_bca_interval` / `ci_bca`, BIC edge `pip`), exact variable-memory **Bayesian Context Trees** (`fit_bct`, `bct_log_marginal_likelihood`, Coupled Single-Tree `bct_te_uncertainty` with disjoint $X$-inclusion `log_bf10`/`pip` and leaf-invariant Arimoto conditional entropy for $q \ne 1$), coherent joint-season `pairwise_te_uncertainty`, and `uncertainty_screen_predictors`—cross-verified against CRAN `RTransferEntropy`, `infotheo`, `boot`, `BCT 1.3`, and R `stats` (CTW logML $\le 11$ ULP; discrete TE & `rank_normal_scores` $\le 16$ ULP; weighted GCop max abs error `3.4e-15`).
- **Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Value (`v0.6.0`, ported from `arte`):** `arimoto_conditional_entropy`, `arimoto_te_from_pmf`, `arimoto_te` (and `te_uncertainty(...; estimator=:arimoto)`—strictly $\ge 0$ and $= 0$ iff conditionally independent across all $q > 0$), `exceedance_te` & `threshold_profile` with permutation-equivariant `stepdown_maxt`, `SeasonalAnomalyShift` surrogates, $O(n \log n)$ continuous-residualized signed mid-PIT `directional_te` (`mid_pit`, `hac_wald_stat`), and bounded proper `score_spherical`/`score_brier_pmf` with the exact order-2 `arimoto_spherical_bridge`—verified to **0.0–14.0 unit-scale ULP** against R `arte` (`0.0 ULP` on PMF ARTE & scores, `0.1 ULP` on `stepdown_maxt`).
- **Compositional Arimoto–Rényi TE & Analytical UQ (`v0.8.0`):** `hierarchical_arimoto_decomposition`, `blackwell_garbling_ratio`, `coarse_grain_blocks` / `coarse_grain_spectrum`, `arimoto_pid` / `arimoto_pid_order2`, `arimoto_influence_uq` (closed-form influence-function HAC CIs, generalized Miller–Madow debiasing, and floor-free generalized Wilks boundary limits), `phase_split_bct_te`, `dirichlet_arimoto_posterior`, `confounder_sensitivity_bounds`, and `sequential_evalue_te`.
- **Incomplete, Asynchronous & Non-Overlapping Surveillance Streams (`v0.9.0`):** `ipw_arimoto_te` (stratum-$1/\pi_c$ Horvitz–Thompson IPW & one-step RRZ AIPW with calibrated HAC CIs under MAR gaps), `rubin_mi_arimoto_te` (per-stratum Type-II MLE EB-shrunk joint Multiple Imputation + Rubin's rules), `manski_missingness_bounds` / `exact_mnar_breakdown_delta` (nonparametric MNAR contamination bounds & exact universal breakdown fraction $\delta^*$), `overlap_shrinkage_arimoto_te` (disjoint bias-adjusted JSD-guarded short-overlap prior centering), `clock_window_arimoto_te` (non-anticipative half-open trailing clock-window alignment), and `bridge_nonoverlap_bounds` (zero-overlap bridge-mediated lagged MI, directional $q$-DPI, Dobrushin SDPI & certified non-Markov outer bounds).
- **Continuous-State Arimoto–Rényi TE & Continuous-Time Point-Process TE (`v0.10.0`):** `continuous_arimoto_te` (bin-free marginal-invariant Gaussian-copula & regime-heteroscedastic Arimoto TE with digamma debiasing, partial-$F$ analytical $p$-values, and circular block-bootstrap CIs; plus nonparametric $k$-NN KSG-1 at $q = 1$ and Leonenko–Pronzato–Savani order-$q$ Rényi TE with delete-block jackknife CIs and circular-shift surrogates) and `point_process_te` / `simulate_hawkes_pair` (Spinney–Prokopenko–Lizier 2017 continuous-time event-stream transfer entropy via globally concave `O(n)` exponential-kernel Hawkes EM, boundary Wilks LRT, and circular event-shift surrogates).
- **Zero external runtime dependencies** in the core package (Julia standard libraries only), plus an optional `Associations.jl` weak-dependency extension (`ext/AssociationsExt.jl`).

## Repository Layout

- [`src/`](src/) — `RenyiTransferEntropy.jl` pure-Julia core source code.
- [`ext/`](ext/) — Optional `Associations.jl` package extension (`associations_renyi_te`).
- [`vignettes/`](vignettes/) — Progressive executable Quarto curriculum ([`vignettes/index.qmd`](vignettes/index.qmd)), from RTE basics and seasonal surrogates to de-waved/Gaussian-copula TE, nowcasting, pre-vaccination UK measles & DRC Bundibugyo Ebola spatial flows, Project Tycho US surveillance networks (`Graphs.jl` directed networks + Rényi vs. Shannon benchmarks), nonparametric uncertainty bounds, exact variable-memory Bayesian Context Trees (`BCT`), and Arimoto–Rényi TE / threshold profiles / directional companions with CRAN R & `arte` reference parity.
- [`test/`](test/) — Mathematical, statistical, and cross-language reference parity test suite.

## Rendering & Verifying Vignettes

From the repository root:

```bash
julia vignettes/manifest.jl
julia --project=vignettes -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=vignettes vignettes/verify_vignettes.jl
quarto render vignettes
```
