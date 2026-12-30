---
type: Method
title: Associations.jl Package Extension
description: Zero-cost Julia weak-dependency extension bridging RenyiTransferEntropy.jl with Associations.jl continuous k-NN and binning estimators.
tags: [julia, extension, associations, knn, continuous-estimators]
status: stable
generated: { by: antigravity/gemini-neon, at: "2026-12-30T04:52:00Z" }
sources:
  - id: assoc-pkg
    resource: https://github.com/JuliaDynamics/Associations.jl
    title: JuliaDynamics/Associations.jl
  - id: rte-method
    resource: /methods/renyi-transfer-entropy.md
    title: Rényi Transfer Entropy
---

# Design

To preserve `RenyiTransferEntropy.jl`'s fast, stdlib-only core while allowing seamless comparison against continuous differential-entropy estimators, `Associations.jl` (`uuid = 614afb3a-e278-4863-8805-9959372b9ec2`) is wired as a Julia 1.10+ `[weakdeps]` / `[extensions]` package extension (`ext/AssociationsExt.jl`).[^assoc-pkg]

# Capabilities

Loading `using Associations` alongside `using RenyiTransferEntropy` activates `associations_renyi_te(x, y; ...)`:

- **`method = :knn`:** Uses `Associations.TERenyiJizba` with `LeonenkoProzantoSavani` (for $q \neq 1$) or `TEShannon` with `KozachenkoLeonenko` (for $q = 1$), enabling discretization-free continuous Rényi transfer entropy.[^rte-method]
- **`method = :binning`:** Uses `Associations.EntropyDecomposition` with `PlugIn(Renyi(q))` and `RectangularBinning` for direct parity benchmarking against the pure-Julia core.
- **Unified epidemiological contract:** Preserves exact `target_lag` ($\delta_Y$) alignment, `RenyiTransferEntropy.jl` autocorrelation-preserving surrogates (`CircularShift`, `PhaseRandomize`, `BlockShuffle`), bidirectional negative-control testing, and `TEResult` output.

# Usage

```julia
using RenyiTransferEntropy
using Associations # activates ext/AssociationsExt.jl

res = associations_renyi_te(x, y; q=0.5, h=3, target_lag=3, method=:knn, k_nn=5,
                            surrogate=CircularShift(21), nboot=100)
```

[^assoc-pkg]: JuliaDynamics/Associations.jl repository.
[^rte-method]: Rényi Transfer Entropy core method documentation.
