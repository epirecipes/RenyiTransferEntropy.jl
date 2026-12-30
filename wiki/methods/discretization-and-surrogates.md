---
type: Method
title: Discretization and Surrogates
description: Discretization encoders for zero-inflated or skewed epidemiological series and autocorrelation-preserving surrogate tests.
tags: [discretization, surrogates, bootstrap, epidemiology]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:12:00Z" }
sources:
  - id: behrendt2019
    resource: https://doi.org/10.1016/j.softx.2019.100265
    title: "Behrendt et al. (2019): RTransferEntropy"
  - id: bandt2002
    resource: https://doi.org/10.1103/PhysRevLett.88.174102
    title: "Bandt & Pompe (2002): Permutation entropy"
---

# Discretization Encoders

Because plug-in Rényi entropy operates on symbolic states, discretization strongly affects bias and tail sensitivity in [Rényi Transfer Entropy](renyi-transfer-entropy.md):

| Encoder | Construction | Epidemiological Use Case |
|---|---|---|
| `QuantileBins(nbins)` | Equal-frequency empirical quantiles (or custom cutpoints like `[0.05, 0.95]`).[^behrendt2019] | Continuous hospital metrics, meteorological covariates, log-growth rates. |
| `HurdleBins(npos)` | Reserves state `1` strictly for `x <= threshold` (e.g., `0`), splitting positive values into `npos` quantile bins. | Zero-inflated case counts (e.g., health-zone Ebola incidence). |
| `UniformBins(nbins)` | Equal-width bins between `min(x)` and `max(x)`. | Detecting extreme-magnitude spikes where quantile bins would compress outliers. |
| `OrdinalPattern(m, τ)` | Bandt–Pompe rank-order patterns of embedding dimension `m` and delay `τ`.[^bandt2002] | Non-stationary series with trends where local directional motifs matter more than amplitude. |

# Surrogate Null Models

Testing $H_0: T^R_{X \to Y}(q) = 0$ on epidemiological time series requires preserving within-series serial dependence (and seasonality when present):

1. **`IIDShuffle`:** Random permutation of $X$; fast baseline for bias correction (effective TE), but anti-conservative for autocorrelated series.
2. **`MarkovBlockBootstrap(order)`:** Simulates surrogate $X^{(m)}$ from the empirical Markov transition matrix of discretized $X$, preserving short-range autocorrelation while destroying cross-coupling.[^behrendt2019]
3. **`CircularShift(min_shift)`:** Cyclically rotates $X$ by a random shift $\delta \in [\delta_{\min}, N - \delta_{\min}]$, preserving exact marginal distribution and full autocorrelation spectrum (except boundary wrap).
4. **`BlockShuffle(block_len)`:** Permutes contiguous blocks (e.g., 52-week or 7-day blocks) to preserve within-block dynamics.
5. **`PhaseRandomize`:** Randomizes Fourier phases of continuous $X$ before re-encoding, preserving the linear power spectrum and seasonal period.

[^behrendt2019]: Behrendt et al. (2019), SoftwareX 10:100265.
[^bandt2002]: Bandt & Pompe (2002), Physical Review Letters 88(17):174102.
