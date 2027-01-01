# RenyiTransferEntropy.jl

A lightweight, pure-Julia (`epirecipes`-style) package for **Rényi Transfer Entropy (RTE)** in infectious disease dynamics and covariate-driven forecasting.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/epirecipes/RenyiTransferEntropy.jl")
using RenyiTransferEntropy
```

To enable optional weak-dependency extensions (`AssociationsExt`, `TablesExt`, `GraphsExt`, `MakieExt`), simply load the corresponding package alongside `RenyiTransferEntropy.jl`:

```julia
using RenyiTransferEntropy
using Tables, Graphs, CairoMakie   # activates TablesExt, GraphsExt, MakieExt
using Associations                 # activates AssociationsExt
```

## Highlights

- **Exact Jizba–Kleinert–Shefaat (2012) Rényi Transfer Entropy** ($q > 0$, log-sum-exp stabilized and collapsing smoothly to Shannon transfer entropy as $q \to 1$), including **Conditional RTE** $T^R_{X \to Y \mid Z}(q)$ and surrogate-centered **Effective RTE**.
- **Domain-aware discretizers:** `QuantileBins`, `UniformBins`, zero-separated `HurdleBins` (for zero-inflated incidence counts), `OrdinalPattern` (Bandt–Pompe), and `PreEncoded`.
- **Structured surrogate inference:** stratified `ConditionalShuffle` (default for $q \ne 1$ and `conditional_renyi_te`), period-locked `SeasonalShift` and calendar-aligned `BlockShuffle`, stationary `CircularShift`, `MarkovBlockBootstrap` (Dimpfl & Peter 2013), and direct-DFT `PhaseRandomize`.
- **Confounding control & nowcasting primitives:** overlap-guarded `dewaved_series` / `dewaved_renyi_te`, bin-free regularized `gcopula_conditional_te`, exposure-weighted **Mack (1993)** chain-ladder MSEP (`mack_chain_ladder`), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and Hub probabilistic scoring rules (`score_wis`, `score_energy`, `score_presence`, `score_trend`).
- **Forecasting & screening toolkit:** lag-aware $(q, h)$ scans (`target_lag` reporting-delay alignment), `screen_predictors`, `adjust_pvalues` (BH/BY/Holm multiplicity control for vectors & pairwise matrices), `build_lagged_design`, `fit_ridge` (with optional differential `feature_weights`), `fit_gam_ridge`, `fit_gbm`, and `evaluate_forecasts`.
- **Nonparametric uncertainty & exact Bayesian Context Trees:** `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty` (auto pivotal CIs, guarded against `< 2` informative blocks), `gcopula_te_uncertainty` (Ince 2017 `gcopula_bias`, Bartlett $N_{\text{eff}}$, `block_bca_interval`/`ci_bca`, BIC `pip`), exact variable-memory **Bayesian Context Trees** (`fit_bct`, `bct_log_marginal_likelihood`, Coupled Single-Tree `bct_te_uncertainty` with disjoint $X$-inclusion `log_bf10`/`pip` and leaf-invariant Arimoto conditional entropy for $q \ne 1$), `pairwise_te_uncertainty`, and `uncertainty_screen_predictors`—verified against CRAN `RTransferEntropy`, `infotheo`, `boot`, and `BCT 1.3` (CTW logML $\le 11$ ULP; discrete TE $\le 16$ ULP; weighted GCop max abs error `3.4e-15`).
- **Arimoto–Rényi TE, Threshold Profiles & Directional Sign (`v0.6.0`):** `arimoto_te` (exact zero under conditional independence $\forall q > 0$), `exceedance_te`, `threshold_profile`, permutation-equivariant `stepdown_maxt`, `SeasonalAnomalyShift`, $O(n \log n)$ continuous-residualized mid-PIT `directional_te`, and the order-2 `arimoto_spherical_bridge`—verified to **0.0–14.0 unit-scale ULP** against R `arte` (`0.0 ULP` on PMF ARTE & scores, `0.1 ULP` on `stepdown_maxt`).
- **Compositional Arimoto–Rényi TE & Analytical UQ (`v0.8.0`):** `hierarchical_arimoto_decomposition` (exact non-negative telescoping chain rule), `blackwell_garbling_ratio`, `coarse_grain_blocks` / `coarse_grain_spectrum`, `arimoto_pid` / `arimoto_pid_order2`, `arimoto_influence_uq` (exact second-order generalized Miller–Madow bias, first-order influence function with Newey–West HAC SE, and surrogate-free generalized Wilks weighted-$\chi^2$ boundary $p$-values), `phase_split_bct_te` (exact multi-step joint-likelihood BCT Bayes factors), `dirichlet_arimoto_posterior`, `confounder_sensitivity_bounds` ($\Gamma$-breakdown), and `sequential_evalue_te` (composite-null Universal-Inference phase-split e-processes & online rewiring detection).
- **Incomplete, Asynchronous & Non-Overlapping Streams (`v0.9.0`):** `ipw_arimoto_te`, `rubin_mi_arimoto_te`, `manski_missingness_bounds`, `exact_mnar_breakdown_delta`, `overlap_shrinkage_arimoto_te`, `clock_window_arimoto_te`, and `bridge_nonoverlap_bounds`.
- **Continuous-State & Multivariate Point-Process TE (`v0.10.0`–`v0.11.0`):** `continuous_arimoto_te` (Gaussian-copula & stratum-specific heteroscedastic Arimoto–Rényi TE, Mesner–Shalizi tie-safe $k$-NN KSG-1 `:knn`, and continuous z-score LPS Jizba–Rényi `:knn_jks`) and `point_process_te` / `multivariate_point_process_te` / `simulate_hawkes_network` (Spinney–Prokopenko–Lizier 2017 conditional & $M$-node Hawkes event-stream TE).
- **Zero-dependency core with opt-in extensions (`v0.11.0`):** `TablesExt` (table inputs/outputs), `GraphsExt` (`causal_flow_graph`), `MakieExt` (`plot_q_spectrum`, `plot_qh_heatmap`, `plot_causal_network`, `plot_mnar_breakdown`, `plot_point_process_intensity`), and `AssociationsExt`.

## Quick Start

```julia
using Random, RenyiTransferEntropy

sim = simulate_forced_tsir(nweeks = 520, lag = 4, forcing = :hump, strength = 0.55, seed = 42)
res = renyi_te(
    sim.covariate, growth_rate(sim.cases);
    q = 1.0, h = 4,
    encoder = QuantileBins(3),
    surrogate = CircularShift(14),
    nboot = 120,
    bidirectional = true,
    rng = MersenneTwister(101),
)
```

See the [Vignettes](vignettes.md) page for the complete Quarto curriculum (covering Rényi basics, seasonal surrogates, de-waved/Gaussian-copula confounding control, delay nowcasting, pre-vaccination UK measles & DRC Bundibugyo Ebola spatial flows, Project Tycho US surveillance networks with `Graphs.jl`, nonparametric uncertainty quantification, exact Bayesian Context Trees, and Arimoto–Rényi TE with threshold profiles and directional companions) and the [API Reference](api.md) for all exported types and functions.
