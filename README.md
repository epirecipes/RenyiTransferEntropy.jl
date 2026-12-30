# RenyiTransferEntropy.jl

A lightweight, pure-Julia (`epirecipes`-style) package for **Rényi Transfer Entropy (RTE)** in infectious disease dynamics, healthcare demand, and covariate-driven forecasting.

## Highlights

- **Exact Jizba–Kleinert–Shefaat (2012) Rényi Transfer Entropy** ($q > 0$, log-sum-exp stabilized and collapsing smoothly to Shannon transfer entropy as $q \to 1$), including **Conditional RTE** $T^R_{X \to Y \mid Z}(q)$ and surrogate-centered **Effective RTE**.
- **Domain-aware discretizers:** quantile binning, uniform binning, zero-separated **hurdle binning** (for zero-inflated incidence counts), and **Bandt–Pompe ordinal patterns**.
- **Structured surrogate inference:** stratified **`ConditionalShuffle`** (default for $q \ne 1$ and `conditional_renyi_te`, preserving $P(X_{\text{past}} \mid Y_{\text{past}}, Z_{\text{past}})$), period-locked **`SeasonalShift`** and calendar-aligned **`BlockShuffle`**, stationary **`CircularShift`**, **Markov block bootstrap** (Dimpfl & Peter 2013), and direct-DFT **`PhaseRandomize`**.
- **Confounding control & nowcasting primitives:** `dewaved_series` / `dewaved_renyi_te` (with overlap guard `smooth_window <= h`), bin-free regularized `gcopula_conditional_te`, exposure-weighted **Mack (1993)** chain-ladder MSEP (`mack_chain_ladder`), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and Hub probabilistic scoring rules (`score_wis`, `score_energy`, `score_presence`, `score_trend`).
- **Forecasting & screening toolkit:** lag-aware $(q, h)$ scans (`target_lag` reporting-delay alignment), `screen_predictors`, `build_lagged_design`, `fit_ridge`, `fit_gam_ridge`, `fit_gbm`, and `evaluate_forecasts`.
- **Zero external runtime dependencies** in the core package (Julia standard libraries only), plus an optional `Associations.jl` weak-dependency extension (`ext/AssociationsExt.jl`).

## Repository Layout

- [`src/`](src/) — `RenyiTransferEntropy.jl` pure-Julia core source code.
- [`ext/`](ext/) — Optional `Associations.jl` package extension (`associations_renyi_te`).
- [`vignettes/`](vignettes/) — Progressive 4-part, 12-vignette executable Quarto curriculum ([`vignettes/index.qmd`](vignettes/index.qmd)), from RTE basics and seasonal surrogates to de-waved/Gaussian-copula TE, nowcasting, pre-vaccination UK measles spatial flows, applied surveillance workflows, and five figure-rich Project Tycho US surveillance case studies (`Graphs.jl` directed networks + Rényi vs. Shannon benchmarks).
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
