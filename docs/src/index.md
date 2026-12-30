# RenyiTransferEntropy.jl

A lightweight, pure-Julia (`epirecipes`-style) package for **Rényi Transfer Entropy (RTE)** in infectious disease dynamics, healthcare demand, and covariate-driven forecasting.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/epirecipes/RenyiTransferEntropy.jl")
using RenyiTransferEntropy
```

To enable continuous nearest-neighbor (`Kraskov` / `LeonenkoProzantoSavani`) and binning estimators via the optional weak-dependency extension (`ext/AssociationsExt.jl`), install and load `Associations.jl` alongside `RenyiTransferEntropy.jl`:

```julia
using RenyiTransferEntropy
using Associations
```

## Highlights

- **Exact Jizba–Kleinert–Shefaat (2012) Rényi Transfer Entropy** ($q > 0$, log-sum-exp stabilized and collapsing smoothly to Shannon transfer entropy as $q \to 1$), including **Conditional RTE** $T^R_{X \to Y \mid Z}(q)$ and surrogate-centered **Effective RTE**.
- **Domain-aware discretizers:** `QuantileBins`, `UniformBins`, zero-separated `HurdleBins` (for zero-inflated incidence counts), `OrdinalPattern` (Bandt–Pompe), and `PreEncoded`.
- **Structured surrogate inference:** stratified `ConditionalShuffle` (default for $q \ne 1$ and `conditional_renyi_te`), period-locked `SeasonalShift` and calendar-aligned `BlockShuffle`, stationary `CircularShift`, `MarkovBlockBootstrap` (Dimpfl & Peter 2013), and direct-DFT `PhaseRandomize`.
- **Confounding control & nowcasting primitives:** overlap-guarded `dewaved_series` / `dewaved_renyi_te`, bin-free regularized `gcopula_conditional_te`, exposure-weighted **Mack (1993)** chain-ladder MSEP (`mack_chain_ladder`), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and Hub probabilistic scoring rules (`score_wis`, `score_energy`, `score_presence`, `score_trend`).
- **Forecasting & screening toolkit:** lag-aware $(q, h)$ scans (`target_lag` reporting-delay alignment), `screen_predictors`, `build_lagged_design`, `fit_ridge`, `fit_gam_ridge`, `fit_gbm`, and `evaluate_forecasts`.
- **Zero external runtime dependencies** in the core package (Julia standard libraries only).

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

See the [Vignettes](vignettes.md) page for the complete 4-part, 13-notebook Quarto curriculum (including pre-vaccination UK measles spatial flows, five Project Tycho US surveillance case studies with `Graphs.jl` networks, and nonparametric uncertainty quantification with CRAN R reference parity) and the [API Reference](api.md) for all exported types and functions.
