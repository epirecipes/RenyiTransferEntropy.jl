# Abstract hierarchies and result structures for RenyiTransferEntropy.jl

abstract type AbstractEncoder end
abstract type AbstractSurrogate end

"""
    QuantileBins(nbins::Int)
    QuantileBins(probs::Vector{Float64})

Discretize a continuous series using empirical quantiles. When `probs` is supplied
(e.g., `[0.05, 0.95]` as in RTransferEntropy), interior cutpoints are taken at those
probabilities, yielding `length(probs) + 1` states.
"""
struct QuantileBins <: AbstractEncoder
    probs::Vector{Float64}
    function QuantileBins(probs::AbstractVector{<:Real})
        isempty(probs) && throw(ArgumentError("Quantile probabilities must be non-empty."))
        p = sort(Float64.(probs))
        all(v -> isfinite(v) && 0.0 < v < 1.0, p) ||
            throw(ArgumentError("Quantile probabilities must lie strictly in (0, 1)."))
        length(unique(p)) == length(p) ||
            throw(ArgumentError("Quantile probabilities must be distinct."))
        new(p)
    end
end
function QuantileBins(nbins::Int)
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2."))
    QuantileBins([i / nbins for i in 1:(nbins - 1)])
end

"""
    UniformBins(nbins::Int)

Equal-width binning between `minimum(x)` and `maximum(x)`.
"""
struct UniformBins <: AbstractEncoder
    nbins::Int
    function UniformBins(nbins::Int)
        nbins >= 2 || throw(ArgumentError("nbins must be >= 2."))
        new(nbins)
    end
end

"""
    HurdleBins(npos::Int; threshold::Float64=0.0)

Zero-inflated (hurdle) discretizer: values `<= threshold` map to state `1`,
and values `> threshold` are partitioned into `npos` quantile bins (`2:(npos + 1)`).
"""
struct HurdleBins <: AbstractEncoder
    npos::Int
    threshold::Float64
    function HurdleBins(npos::Int; threshold::Real=0.0)
        npos >= 1 || throw(ArgumentError("npos must be >= 1."))
        tf = Float64(threshold)
        isfinite(tf) || throw(ArgumentError("threshold must be finite."))
        new(npos, tf)
    end
end

"""
    OrdinalPattern(m::Int=3, τ::Int=1)

Bandt–Pompe ordinal pattern (permutation) encoder of order `m` and delay `τ`.
Maps each length-`m` window to an integer in `1:factorial(m)` (padded on the left
with `0` so output length matches input length for alignment, with valid indices
starting at `1 + (m - 1) * τ`). Ties are broken deterministically by index order.
"""
struct OrdinalPattern <: AbstractEncoder
    m::Int
    τ::Int
    function OrdinalPattern(m::Int=3, τ::Int=1)
        2 <= m <= 6 || throw(ArgumentError("OrdinalPattern order m must be in 2:6."))
        τ >= 1 || throw(ArgumentError("Delay τ must be >= 1."))
        new(m, τ)
    end
end

"""
    PreEncoded()

Pass-through encoder for data already represented as positive integer states.
Non-finite values or values `<= 0` are treated as missing (`0`).
"""
struct PreEncoded <: AbstractEncoder end

"""
    IIDShuffle()

Random permutation of the source series (preserves marginal distribution only).
"""
struct IIDShuffle <: AbstractSurrogate end

"""
    ConditionalShuffle()

Stratified conditional-permutation null: permutes the aligned source state vector
`X_past` strictly within each unique stratum of the conditioning state `(Y_past, [Z_past])`.
Preserves `P(X_past | Y_past, Z_past)` exactly and tests the conditional-independence null
`Y_fut ⟂ X_past | (Y_past, Z_past)`. Recommended—and used by default—for non-Shannon
Rényi orders (`q != 1`, where JKS escort weights shift when `X_past` depends on `Y_past`)
and for `conditional_renyi_te`.
"""
struct ConditionalShuffle <: AbstractSurrogate end

"""
    MarkovBlockBootstrap(order::Int=1)

Simulates surrogate discrete sequences from the empirical `order`-th order Markov
transition matrix of the encoded source series (Dimpfl & Peter 2013), preserving the
observed missing-state mask. Note: an order-1 chain does not preserve annual seasonality.
"""
struct MarkovBlockBootstrap <: AbstractSurrogate
    order::Int
    function MarkovBlockBootstrap(order::Int=1)
        order >= 1 || throw(ArgumentError("Markov order must be >= 1."))
        new(order)
    end
end

"""
    CircularShift(min_shift::Int=1)

Cyclically shifts the source series by a uniform random offset in
`[min_shift, N - min_shift]`, preserving stationary autocorrelation and marginal
distribution. Note: arbitrary shifts break calendar seasonal phase alignment; for
strictly phase-locked seasonal nulls use `SeasonalShift(period)` or `BlockShuffle(period)`.
"""
struct CircularShift <: AbstractSurrogate
    min_shift::Int
    function CircularShift(min_shift::Int=1)
        min_shift >= 1 || throw(ArgumentError("min_shift must be >= 1."))
        new(min_shift)
    end
end

"""
    SeasonalShift(period::Int=52; min_periods::Int=1)

Period-locked calendar surrogate: shifts the complete-period prefix `1:(n_periods * period)`
by a random integer multiple `k * period` (`min_periods <= k <= n_periods - min_periods`),
leaving any trailing partial period fixed in place. Preserves exact calendar seasonal phase
alignment with zero wraparound discontinuity.
"""
struct SeasonalShift <: AbstractSurrogate
    period::Int
    min_periods::Int
    function SeasonalShift(period::Int=52; min_periods::Int=1)
        period >= 2 || throw(ArgumentError("period must be >= 2."))
        min_periods >= 1 || throw(ArgumentError("min_periods must be >= 1."))
        new(period, min_periods)
    end
end

"""
    SeasonalAnomalyShift(period::Int=52; min_shift::Int=1)

Seasonal-anomaly circular-shift surrogate (ported from `arte`'s `surrogate = "anomaly"`,
CLAIM-042): decomposes the continuous source series into per-season mean `μ_s`, per-season
SD `σ_s`, and standardized anomalies `a_t = (x_t - μ_s) / σ_s`, circularly shifts the
anomalies by a random offset in `[min_shift, N - min_shift]` (preserving inter-step
anomaly autocorrelation!), and reconstructs `μ_s + σ_s * a_{shift(t)}`.
"""
struct SeasonalAnomalyShift <: AbstractSurrogate
    period::Int
    min_shift::Int
    function SeasonalAnomalyShift(period::Int=52; min_shift::Int=1)
        period >= 2 || throw(ArgumentError("period must be >= 2."))
        min_shift >= 1 || throw(ArgumentError("min_shift must be >= 1."))
        new(period, min_shift)
    end
end

"""
    BlockShuffle(block_len::Int=7)

Permutes contiguous complete blocks of length `block_len` while keeping any trailing
incomplete remainder block fixed in place. When `block_len` equals the seasonal period
(e.g., `52` for weekly data), `BlockShuffle(52)` acts as an exact calendar-aligned
year-block permutation null.
"""
struct BlockShuffle <: AbstractSurrogate
    block_len::Int
    function BlockShuffle(block_len::Int=7)
        block_len >= 2 || throw(ArgumentError("block_len must be >= 2."))
        new(block_len)
    end
end

"""
    PhaseRandomize()

Fourier phase randomization of the continuous source series before discretization,
preserving its linear power spectrum while randomizing interior harmonic phases.
"""
struct PhaseRandomize <: AbstractSurrogate end

"""
    TEResult

Structured output of `renyi_te`, `conditional_renyi_te`, `dewaved_renyi_te`,
`gcopula_conditional_te`, and `associations_renyi_te`.
"""
struct TEResult
    te::Float64
    effective_te::Float64
    surrogate_mean::Float64
    surrogate_std::Float64
    zscore::Float64
    pvalue::Float64
    q::Float64
    k::Int
    l::Int
    h::Int
    target_lag::Int
    n_eff::Int
    nboot::Int
    negative_warning::Bool
    reverse_te::Float64
    reverse_effective_te::Float64
    net_effective_te::Float64
    n_valid::Int
end

# Backwards-compatible 17-argument constructor
function TEResult(
    te, eff, smean, sstd, z, pval, q, k, l, h, target_lag, neff, nboot,
    neg_warn, rev_te, rev_eff, net_eff,
)
    return TEResult(
        te, eff, smean, sstd, z, pval, q, k, l, h, target_lag, neff, nboot,
        neg_warn, rev_te, rev_eff, net_eff, nboot,
    )
end

function Base.show(io::IO, r::TEResult)
    @printf(io,
        "TEResult(q=%.2f, h=%d, δY=%d, n=%d | TE=%.4f, EffTE=%.4f, z=%.2f, p=%.4f%s%s)",
        r.q, r.h, r.target_lag, r.n_eff, r.te, r.effective_te, r.zscore, r.pvalue,
        r.negative_warning ? " [neg-RTE]" : "",
        isnan(r.net_effective_te) ? "" : @sprintf(", net=%.4f", r.net_effective_te)
    )
end

struct QHProfile
    qs::Vector{Float64}
    hs::Vector{Int}
    te::Matrix{Float64}
    effective_te::Matrix{Float64}
    zscore::Matrix{Float64}
    pvalue::Matrix{Float64}
end

struct ScreeningRow
    name::String
    index::Int
    q::Float64
    h::Int
    te::Float64
    effective_te::Float64
    zscore::Float64
    pvalue::Float64
    pearson_r::Float64
    reverse_effective_te::Float64
    net_effective_te::Float64
    n_eff::Int
end

struct PairwiseTEResult
    names::Vector{String}
    q::Float64
    h::Int
    te::Matrix{Float64}
    effective_te::Matrix{Float64}
    net_effective_te::Matrix{Float64}
    zscore::Matrix{Float64}
    pvalue::Matrix{Float64}
end
