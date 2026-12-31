# Nonparametric Uncertainty Quantification for Rényi and Gaussian-Copula Transfer Entropy
# Pure Julia stdlib implementation (zero external dependencies):
#   - SeasonBlockBootstrap & BlockBayesianBootstrap (Rubin 1981 on aligned seasonal blocks)
#   - Weighted JKS Rényi (and Conditional Rényi) TE & Weighted Gaussian-Copula TE
#   - Exact Bartlett/Newey–West score-residual effective sample size (N_eff)
#   - Exact Ince et al. (2017) digamma finite-sample bias correction (pure-stdlib digamma)
#   - Fisher-z N_eff posterior intervals & unit-information BIC Bayes Factor / edge PIP
#   - Coherent joint-season network uncertainty (CIs, P(i->j > j->i), top-K edge stability)
#   - Uncertainty-weighted spatial predictor screening (PIP-weighted & BBB-LCB)

abstract type AbstractBootstrap end

"""
    SeasonBlockBootstrap(block_len::Int=52)

Joint aligned block bootstrap: partitions the time index into contiguous blocks of length
`block_len` (e.g., 52-week epidemic seasons) and resamples blocks *jointly* with replacement
across `(X, Y[, Z])`, preserving seasonality, serial dependence, and cross-series coupling.
"""
struct SeasonBlockBootstrap <: AbstractBootstrap
    block_len::Int
    function SeasonBlockBootstrap(block_len::Int=52)
        block_len >= 2 || throw(ArgumentError("block_len must be >= 2 (got $block_len)."))
        new(block_len)
    end
end

"""
    BlockBayesianBootstrap(block_len::Int=52)

Block Bayesian Bootstrap (Rubin 1981 generalized to aligned seasonal blocks): assigns
continuous `Dirichlet(1, ..., 1)` weights to contiguous blocks of length `block_len`
jointly across `(X, Y[, Z])`. Unlike discrete resampling, every season retains positive
weight on every draw, avoiding zero-count artifacts while preserving full seasonal structure.
"""
struct BlockBayesianBootstrap <: AbstractBootstrap
    block_len::Int
    function BlockBayesianBootstrap(block_len::Int=52)
        block_len >= 2 || throw(ArgumentError("block_len must be >= 2 (got $block_len)."))
        new(block_len)
    end
end

"""
    TEUncertaintyResult

Nonparametric uncertainty summary for discrete Rényi (or Conditional Rényi) Transfer Entropy.
Contains both raw percentile and bias-corrected pivotal intervals; under `interval = :auto`,
`ci_low`/`ci_high` use bias-corrected `:pivotal` intervals across all discrete Rényi orders `q`.
"""
struct TEUncertaintyResult
    te::Float64
    ci_low::Float64
    ci_high::Float64
    ci_percentile::Tuple{Float64, Float64}
    ci_pivotal::Tuple{Float64, Float64}
    se::Float64
    bias::Float64
    interval_method::Symbol
    level::Float64
    q::Float64
    h::Int
    n_eff::Int
    n_blocks::Int
    n_draws::Int
    reverse_te::Float64
    net_te::Float64
    net_ci::Tuple{Float64, Float64}
    p_directional::Float64
    draws::Vector{Float64}
end

function Base.show(io::IO, r::TEUncertaintyResult)
    @printf(io,
        "TEUncertaintyResult(q=%.2f, h=%d, n=%d | TE=%.4f, %.0f%% CI=[%.4f, %.4f] (%s), SE=%.4f%s)",
        r.q, r.h, r.n_eff, r.te, 100 * r.level, r.ci_low, r.ci_high, r.interval_method, r.se,
        isnan(r.p_directional) ? "" : @sprintf(", P(X→Y>Y→X)=%.1f%%", 100 * r.p_directional)
    )
end

"""
    GCopulaUncertaintyResult

Semiparametric uncertainty summary for Gaussian-Copula (Conditional) Transfer Entropy:
combines exact partial correlation, Bartlett/Newey–West score-residual `ess_ratio`,
Ince et al. (2017) digamma finite-sample bias correction, `N_eff`-adjusted Fisher-z CI,
unit-information BIC Bayes Factor (`log_bf10`) and Posterior Inclusion Probability (`pip`),
plus coherent `BlockBayesianBootstrap` / `SeasonBlockBootstrap` intervals and directional probability.
"""
struct GCopulaUncertaintyResult
    te::Float64
    te_bias_corrected::Float64
    partial_cor::Float64
    ess_ratio::Float64
    effective_n::Float64
    log_bf10::Float64
    pip::Float64
    ci_fisher::Tuple{Float64, Float64}
    ci_bootstrap::Tuple{Float64, Float64}
    ci_pivotal::Tuple{Float64, Float64}
    ci_bca::Tuple{Float64, Float64}
    bca_z0::Float64
    bca_acceleration::Float64
    se::Float64
    level::Float64
    h::Int
    n_valid::Int
    n_blocks::Int
    n_draws::Int
    reverse_te::Float64
    net_te::Float64
    net_ci::Tuple{Float64, Float64}
    p_directional::Float64
    draws::Vector{Float64}
end

function Base.show(io::IO, r::GCopulaUncertaintyResult)
    @printf(io,
        "GCopulaUncertaintyResult(h=%d, n=%d, κ=%.2f | TE=%.4f, BC=%.4f, PIP=%.3f, BootCI=[%.4f, %.4f]%s)",
        r.h, r.n_valid, r.ess_ratio, r.te, r.te_bias_corrected, r.pip,
        r.ci_bootstrap[1], r.ci_bootstrap[2],
        isnan(r.p_directional) ? "" : @sprintf(", P(X→Y>Y→X)=%.1f%%", 100 * r.p_directional)
    )
end

"""
    PairwiseUncertaintyResult

Coherent joint-season network uncertainty across an `M`-location panel: every bootstrap draw
shares identical block weights across all `M*(M-1)` ordered pairs, yielding valid edge CIs,
Bayesian PIPs (in `:gcopula` mode), pairwise directional probabilities `P(T_{i→j} > T_{j→i})`,
top-`K` network edge stability, and node net-outflow CIs.
"""
struct PairwiseUncertaintyResult
    names::Vector{String}
    mode::Symbol
    q::Float64
    h::Int
    level::Float64
    n_draws::Int
    top_k::Int
    te::Matrix{Float64}
    ci_low::Matrix{Float64}
    ci_high::Matrix{Float64}
    pip::Matrix{Float64}
    p_directional::Matrix{Float64}
    top_k_stability::Matrix{Float64}
    net_outflow::Vector{Float64}
    net_outflow_ci::Vector{Tuple{Float64, Float64}}
end

# -------------------------------------------------------------------------
# Pure-Stdlib Mathematical Primitives (Digamma, Gamma, Dirichlet, Bartlett ESS)
# -------------------------------------------------------------------------
# High-precision digamma ψ(x) for x > 0 matching IEEE-754 / R digamma() to ~1 ULP
function _digamma(x::Float64)
    (isfinite(x) && x > 0.0) || return NaN
    r = 0.0
    while x < 12.0
        r -= 1.0 / x
        x += 1.0
    end
    invx = 1.0 / x
    invx2 = invx * invx
    # Asymptotic Bernoulli expansion: log(x) - 1/(2x) - sum B_{2k}/(2k * x^{2k})
    r += log(x) - 0.5 * invx - invx2 * (
        1.0 / 12.0 + invx2 * (
            -1.0 / 120.0 + invx2 * (
                1.0 / 252.0 + invx2 * (
                    -1.0 / 240.0 + invx2 * (
                        1.0 / 132.0 + invx2 * (
                            -691.0 / 32760.0 + invx2 * (1.0 / 12.0)
                        )
                    )
                )
            )
        )
    )
    return r
end

"""
    gcopula_bias(n::Real, dz::Int=1; base::Real=2.0) -> Float64

Exact Ince et al. (2017) digamma finite-sample upward bias of Gaussian-copula conditional
transfer entropy `I(Y_fut; X_past | Y_past[, Z_past])` with conditioning dimension `dz`
(`dz = 1` unconditional, `dz = 2` with one confounder `Z`), expressed in logarithm `base`:

    b(n, dz) = (1 / (2 log(base))) * (ψ((n - dz - 1)/2) - ψ((n - dz - 2)/2))
"""
function gcopula_bias(n::Real, dz::Int=1; base::Real=2.0)
    nf = Float64(n)
    bf = Float64(base)
    dz >= 1 || throw(ArgumentError("Conditioning dimension dz must be >= 1 (got $dz)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    nf <= dz + 2.0 && return NaN
    b_nats = 0.5 * (_digamma(0.5 * (nf - dz - 1.0)) - _digamma(0.5 * (nf - dz - 2.0)))
    return b_nats / log(bf)
end

# Marsaglia & Tsang (2000) exact Gamma(α, 1) sampler (pure stdlib)
function _rand_gamma(rng::AbstractRNG, α::Float64)
    if α < 1.0
        return _rand_gamma(rng, α + 1.0) * rand(rng)^(1.0 / α)
    end
    d = α - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = 1.0 + c * x
        v <= 0.0 && continue
        v = v * v * v
        u = rand(rng)
        if u < 1.0 - 0.0331 * (x * x) * (x * x) ||
           log(u) < 0.5 * x * x + d * (1.0 - v + log(v))
            return d * v
        end
    end
end

function _rand_dirichlet_ones!(out::Vector{Float64}, rng::AbstractRNG)
    # Exponential(1) = Gamma(1, 1) = -log(1 - u) is exact and ultra-fast for Dirichlet(1,...,1)!
    s = 0.0
    @inbounds for i in eachindex(out)
        g = -log(max(1.0 - rand(rng), 1e-300))
        out[i] = g
        s += g
    end
    invs = 1.0 / max(s, 1e-300)
    @inbounds for i in eachindex(out)
        out[i] *= invs
    end
    return out
end

"""
    bartlett_ess_ratio(v::AbstractVector{<:Real}; max_lag::Int=15, min_ratio::Real=0.05) -> Float64

Compute the Bartlett (Newey–West) autocorrelation-adjusted effective sample size ratio
`κ = N_eff / N = 1 / max(1, 1 + 2 * ∑_{k=1}^L (1 - k/(L+1)) ρ̂_k)` on finite entries of `v`,
clamped to `[min_ratio, 1.0]`.
"""
function bartlett_ess_ratio(v::AbstractVector{<:Real}; max_lag::Int=15, min_ratio::Real=0.05)
    max_lag >= 0 || throw(ArgumentError("max_lag must be >= 0."))
    mr = Float64(min_ratio)
    (0.0 < mr <= 1.0) || throw(ArgumentError("min_ratio must lie in (0, 1]."))
    y = Float64[Float64(val) for val in v if isfinite(val)]
    n = length(y)
    n < 10 && return 1.0
    μ = mean(y)
    yc = y .- μ
    max_abs = maximum(abs, yc)
    max_abs == 0.0 && return 1.0
    yc ./= max_abs
    v0 = dot(yc, yc)
    v0 <= 1e-15 && return 1.0
    L = min(max_lag, div(n, 4))
    sum_r = 0.0
    @inbounds for k in 1:L
        rk = dot(@view(yc[1:(n - k)]), @view(yc[(1 + k):n])) / v0
        sum_r += (1.0 - k / (L + 1.0)) * rk
    end
    τ = max(1.0, 1.0 + 2.0 * sum_r)
    return clamp(1.0 / τ, mr, 1.0)
end

# -------------------------------------------------------------------------
# Weighted Discrete Rényi Entropy & Weighted Discrete Rényi TE (1-ULP Exact!)
# -------------------------------------------------------------------------
"""
    weighted_renyi_entropy(weights, q::Real; base::Real=2.0) -> Float64

Compute discrete order-`q` Rényi entropy from non-negative unnormalized cell weights
`weights` (any iterable of `Real`, e.g., vector or `values(dict)`), using overflow-safe
weight rescaling, log-sum-exp stabilization, and near-Shannon `expm1`/`log1p` evaluation.
"""
function weighted_renyi_entropy(weights, q::Real; base::Real=2.0)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Rényi order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("Logarithm base must be finite and > 1 (got $base)."))

    max_w = 0.0
    for w in weights
        wf = Float64(w)
        (isfinite(wf) && wf >= 0.0) || throw(ArgumentError("Weights must be finite and non-negative (got $w)."))
        if wf > max_w
            max_w = wf
        end
    end
    max_w == 0.0 && return NaN

    # Only rescale weights when extreme (> 1e150 or < 1e-150) so normal weights preserve 0-2 ULP parity
    inv_max = (max_w > 1e150 || max_w < 1e-150) ? (1.0 / max_w) : 1.0
    total_scaled = 0.0
    for w in weights
        wf = Float64(w)
        wf > 0.0 && (total_scaled += wf * inv_max)
    end
    total_scaled <= 0.0 && return NaN

    inv_logb = 1.0 / log(bf)
    inv_tot = 1.0 / total_scaled

    if abs(qf - 1.0) < SHANNON_TOL
        h = 0.0
        for w in weights
            wf = Float64(w)
            if wf > 0.0
                p = inv_max == 1.0 ? (wf * inv_tot) : ((wf * inv_max) * inv_tot)
                h -= p * log(p)
            end
        end
        return h * inv_logb
    elseif abs(qf - 1.0) < NEAR_SHANNON_TOL
        ϵ = qf - 1.0
        delta = 0.0
        for w in weights
            wf = Float64(w)
            if wf > 0.0
                p = inv_max == 1.0 ? (wf * inv_tot) : ((wf * inv_max) * inv_tot)
                delta += p * expm1(ϵ * log(p))
            end
        end
        return (-log1p(delta) / ϵ) * inv_logb
    else
        max_lp = -Inf
        for w in weights
            wf = Float64(w)
            if wf > 0.0
                p = inv_max == 1.0 ? (wf * inv_tot) : ((wf * inv_max) * inv_tot)
                lp = log(p)
                if lp > max_lp
                    max_lp = lp
                end
            end
        end
        amax = qf * max_lp
        if isfinite(amax)
            s = 0.0
            for w in weights
                wf = Float64(w)
                if wf > 0.0
                    p = inv_max == 1.0 ? (wf * inv_tot) : ((wf * inv_max) * inv_tot)
                    s += exp(qf * log(p) - amax)
                end
            end
            return ((amax + log(s)) / (1.0 - qf)) * inv_logb
        else
            s = 0.0
            for w in weights
                wf = Float64(w)
                if wf > 0.0
                    p = inv_max == 1.0 ? (wf * inv_tot) : ((wf * inv_max) * inv_tot)
                    s += exp(qf * (log(p) - max_lp))
                end
            end
            return ((-max_lp / (1.0 - 1.0 / qf)) + log(s) / (1.0 - qf)) * inv_logb
        end
    end
end

function _weighted_joint_entropy_cols(
    cols::Vector{Vector{Int}},
    obs_w::AbstractVector{Float64},
    q::Float64,
    logbase::Float64,
)
    isempty(cols) && return NaN
    n = length(cols[1])
    n == 0 && return NaN
    length(obs_w) == n || throw(DimensionMismatch("obs_w length ($(length(obs_w))) must match aligned observations ($n)."))
    ncols = length(cols)

    maxsym = 1
    @inbounds for c in cols
        for v in c
            if v > maxsym
                maxsym = v
            end
        end
    end
    radix = UInt64(maxsym) + UInt64(1)
    log2_space = Float64(ncols) * log2(Float64(radix))

    if log2_space <= 12.0
        ncells = Int(radix^ncols)
        wcounts = zeros(Float64, ncells)
        r_int = Int(radix)
        @inbounds for i in 1:n
            wi = obs_w[i]
            wi == 0.0 && continue
            key = 0
            for j in 1:ncols
                key = key * r_int + cols[j][i]
            end
            wcounts[key + 1] += wi
        end
        return weighted_renyi_entropy(wcounts, q; base=logbase)
    elseif log2_space < 62.0
        wcounts = Dict{UInt64, Float64}()
        sizehint!(wcounts, min(n, 256))
        @inbounds for i in 1:n
            wi = obs_w[i]
            wi == 0.0 && continue
            key = UInt64(0)
            for j in 1:ncols
                key = key * radix + UInt64(cols[j][i])
            end
            wcounts[key] = get(wcounts, key, 0.0) + wi
        end
        return weighted_renyi_entropy(values(wcounts), q; base=logbase)
    else
        wcounts = Dict{Vector{Int}, Float64}()
        sizehint!(wcounts, min(n, 256))
        @inbounds for i in 1:n
            wi = obs_w[i]
            wi == 0.0 && continue
            row = Vector{Int}(undef, ncols)
            for j in 1:ncols
                row[j] = cols[j][i]
            end
            wcounts[row] = get(wcounts, row, 0.0) + wi
        end
        return weighted_renyi_entropy(values(wcounts), q; base=logbase)
    end
end

# Helper returning aligned columns AND their original time indices `valid_t`
function _build_te_columns_with_t(
    sx::Vector{Int},
    sy::Vector{Int};
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    sz::Union{Nothing, Vector{Int}}=nothing,
    m::Int=1,
    τz::Int=1,
)
    yfut, ypast, xpast, zpast = _build_te_columns(
        sx, sy; k=k, l=l, h=h, target_lag=target_lag, τx=τx, τy=τy, sz=sz, m=m, τz=τz,
    )
    n = length(sy)
    max_y_back = target_lag + (k - 1) * τy
    max_x_back = (l - 1) * τx
    max_z_back = sz === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y_back, max_x_back, max_z_back)
    t_end = n - h
    valid_t = Int[]
    if t_end >= t_start
        sizehint!(valid_t, length(yfut))
        @inbounds for t in t_start:t_end
            ok = sy[t + h] > 0
            if ok
                for j in 0:(k - 1)
                    if sy[t - target_lag - j * τy] <= 0
                        ok = false; break
                    end
                end
            end
            if ok
                for j in 0:(l - 1)
                    if sx[t - j * τx] <= 0
                        ok = false; break
                    end
                end
            end
            if ok && sz !== nothing
                for j in 0:(m - 1)
                    if sz[t - j * τz] <= 0
                        ok = false; break
                    end
                end
            end
            ok && push!(valid_t, t)
        end
    end
    return (yfut, ypast, xpast, zpast, valid_t)
end

"""
    weighted_renyi_te(sx::Vector{Int}, sy::Vector{Int}, obs_weights::AbstractVector{<:Real};
                      q=1.0, k=1, l=1, h=1, target_lag=0, τx=1, τy=1,
                      sz=nothing, m=1, τz=1, base=2.0) -> Float64

Compute weighted Jizba–Kleinert–Shefaat order-`q` Rényi (or Conditional Rényi when `sz !== nothing`)
Transfer Entropy on pre-encoded state vectors using explicit non-negative weights `obs_weights`.
`obs_weights` may have length equal to either `length(sy)` (indexed by time `t`) or the number of
valid aligned transitions `n_eff`. When `obs_weights` is uniform, matches `raw_renyi_te` /
`raw_conditional_renyi_te` to machine precision (~1 ULP).
"""
function weighted_renyi_te(
    sx::Vector{Int},
    sy::Vector{Int},
    obs_weights::AbstractVector{<:Real};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    sz::Union{Nothing, Vector{Int}}=nothing,
    m::Int=1,
    τz::Int=1,
    base::Real=2.0,
)
    qf = Float64(q)
    bf = Float64(base)
    yfut, ypast, xpast, zpast, valid_t = _build_te_columns_with_t(
        sx, sy; k=k, l=l, h=h, target_lag=target_lag, τx=τx, τy=τy, sz=sz, m=m, τz=τz,
    )
    neff = length(yfut)
    neff == 0 && return NaN

    w_aligned = if length(obs_weights) == neff
        Float64.(obs_weights)
    elseif length(obs_weights) == length(sy)
        Float64[Float64(obs_weights[t]) for t in valid_t]
    else
        throw(DimensionMismatch(
            "obs_weights length ($(length(obs_weights))) must match either series length ($(length(sy))) or valid transition count ($neff)."
        ))
    end
    all(w -> isfinite(w) && w >= 0.0, w_aligned) || throw(ArgumentError("obs_weights must be finite and non-negative."))
    sum(w_aligned) <= 0.0 && return NaN

    if sz === nothing
        h_ny  = _weighted_joint_entropy_cols(vcat([yfut], ypast), w_aligned, qf, bf)
        h_y   = _weighted_joint_entropy_cols(ypast, w_aligned, qf, bf)
        h_nyx = _weighted_joint_entropy_cols(vcat([yfut], ypast, xpast), w_aligned, qf, bf)
        h_yx  = _weighted_joint_entropy_cols(vcat(ypast, xpast), w_aligned, qf, bf)
        return (h_ny - h_y) - (h_nyx - h_yx)
    else
        h_nyz  = _weighted_joint_entropy_cols(vcat([yfut], ypast, zpast), w_aligned, qf, bf)
        h_yz   = _weighted_joint_entropy_cols(vcat(ypast, zpast), w_aligned, qf, bf)
        h_nyxz = _weighted_joint_entropy_cols(vcat([yfut], ypast, xpast, zpast), w_aligned, qf, bf)
        h_yxz  = _weighted_joint_entropy_cols(vcat(ypast, xpast, zpast), w_aligned, qf, bf)
        return (h_nyz - h_yz) - (h_nyxz - h_yxz)
    end
end

# -------------------------------------------------------------------------
# Weighted Gaussian-Copula Conditional TE (1-ULP Exact!)
# -------------------------------------------------------------------------
"""
    weighted_gcopula_te(gx::Vector{Float64}, gy::Vector{Float64},
                        gz::Union{Nothing, Vector{Float64}},
                        obs_weights::AbstractVector{<:Real};
                        h=1, target_lag=0, base=2.0, regularization=1e-6) -> Float64

Compute weighted Gaussian-copula (conditional) transfer entropy on pre-computed rank-normal
scores `(gx, gy[, gz])` using non-negative per-time weights `obs_weights` (length `length(gy)`
or `length(gy) - h`). Uses the exact weighted covariance determinant formula
`0.5 * log_b(det(Σ_{Y+,C}) * det(Σ_{X-,C}) / (det(Σ_{Y+,X-,C}) * det(Σ_C)))` where `C = (Y-, [Z-])`.
"""
function weighted_gcopula_te(
    gx::Vector{Float64},
    gy::Vector{Float64},
    gz::Union{Nothing, Vector{Float64}},
    obs_weights::AbstractVector{<:Real};
    h::Int=1,
    target_lag::Int=0,
    base::Real=2.0,
    regularization::Real=1e-6,
)
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    bf = Float64(base)
    reg = Float64(regularization)
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (isfinite(reg) && reg >= 0.0) || throw(ArgumentError("regularization must be finite and >= 0."))

    n = length(gy)
    length(gx) == n || throw(DimensionMismatch("gx and gy must have equal length."))
    if gz !== nothing
        length(gz) == n || throw(DimensionMismatch("gz must have equal length to gx and gy."))
    end
    t_start = 1 + target_lag
    t_end = n - h
    t_end < t_start && return NaN
    length(obs_weights) >= t_end || throw(DimensionMismatch("obs_weights length must be >= $(t_end)."))

    has_z = gz !== nothing
    d = has_z ? 4 : 3
    mu = zeros(Float64, d)
    sw = 0.0
    valid_t = Int[]
    sizehint!(valid_t, t_end - t_start + 1)

    @inbounds for t in t_start:t_end
        wt = Float64(obs_weights[t])
        (isfinite(wt) && wt >= 0.0) || throw(ArgumentError("obs_weights must be finite and non-negative."))
        wt == 0.0 && continue
        a = gy[t + h]; b = gy[t - target_lag]; c = gx[t]
        (isfinite(a) && isfinite(b) && isfinite(c)) || continue
        if has_z
            e = gz[t]; isfinite(e) || continue
            mu[4] += wt * e
        end
        mu[1] += wt * a; mu[2] += wt * b; mu[3] += wt * c
        sw += wt
        push!(valid_t, t)
    end
    (length(valid_t) < 4 || sw <= 1e-15) && return NaN
    mu ./= sw

    S = zeros(Float64, d, d)
    v = zeros(Float64, d)
    @inbounds for t in valid_t
        wt = Float64(obs_weights[t])
        v[1] = gy[t + h] - mu[1]
        v[2] = gy[t - target_lag] - mu[2]
        v[3] = gx[t] - mu[3]
        if has_z
            v[4] = gz[t] - mu[4]
        end
        for j in 1:d, i in 1:d
            S[i, j] += wt * v[i] * v[j]
        end
    end
    S ./= sw
    s_ff = S[1, 1]
    s_ff <= 1e-12 && return 0.0
    # Regularize predictor covariance only (matches _raw_gcopula_te to ~1 ULP)
    for i in 2:d
        S[i, i] += reg
    end

    if !has_z
        s_yy = S[2, 2]; s_yx = S[2, 3]; s_xx = S[3, 3]
        c_y = S[1, 2]; c_x = S[1, 3]
        s_yy <= 1e-12 && return 0.0
        rss_red = max(1e-12, s_ff - (c_y * c_y) / s_yy)
        d2 = s_yy * s_xx - s_yx * s_yx
        d2 <= 1e-12 && return 0.0
        by = (s_xx * c_y - s_yx * c_x) / d2
        bx = (-s_yx * c_y + s_yy * c_x) / d2
        rss_full = max(1e-12, s_ff - (by * c_y + bx * c_x))
    else
        s_yy = S[2, 2]; s_yz = S[2, 4]; s_zz = S[4, 4]
        c_y = S[1, 2]; c_z = S[1, 4]; c_x = S[1, 3]
        d2 = s_yy * s_zz - s_yz * s_yz
        d2 <= 1e-12 && return 0.0
        by_r = (s_zz * c_y - s_yz * c_z) / d2
        bz_r = (-s_yz * c_y + s_yy * c_z) / d2
        rss_red = max(1e-12, s_ff - (by_r * c_y + bz_r * c_z))

        A = [s_yy      s_yz      S[2, 3];
             s_yz      s_zz      S[4, 3];
             S[2, 3]   S[4, 3]   S[3, 3]]
        rhs = [c_y, c_z, c_x]
        F = cholesky(Symmetric(A); check = false)
        issuccess(F) || return 0.0
        coef = F \ rhs
        rss_full = max(1e-12, s_ff - dot(coef, rhs))
    end

    te_nats = 0.5 * log(rss_red / rss_full)
    return max(0.0, te_nats) / log(bf)
end

# -------------------------------------------------------------------------
# Block Weight Generators (Coherent Across Paired & Multi-Location Panels!)
# -------------------------------------------------------------------------
function _make_time_blocks(T::Int, block_len::Int)
    nblk = cld(T, block_len)
    return nblk, [clamp(div(t - 1, block_len) + 1, 1, nblk) for t in 1:T]
end

function _sample_block_weights!(
    w_time::Vector{Float64},
    bw::Vector{Float64},
    block_of_t::Vector{Int},
    method::SeasonBlockBootstrap,
    rng::AbstractRNG,
)
    nblk = length(bw)
    fill!(bw, 0.0)
    @inbounds for _ in 1:nblk
        bw[rand(rng, 1:nblk)] += 1.0
    end
    @inbounds for t in eachindex(w_time)
        w_time[t] = bw[block_of_t[t]]
    end
    return w_time
end

function _sample_block_weights!(
    w_time::Vector{Float64},
    bw::Vector{Float64},
    block_of_t::Vector{Int},
    method::BlockBayesianBootstrap,
    rng::AbstractRNG,
)
    _rand_dirichlet_ones!(bw, rng)
    @inbounds for t in eachindex(w_time)
        w_time[t] = bw[block_of_t[t]]
    end
    return w_time
end

"""
    block_bca_interval(te_hat::Real, draws::AbstractVector{<:Real},
                       jackknife_vals::AbstractVector{<:Real}; level::Real=0.95)
        -> NamedTuple{(:low, :high, :z0, :acceleration)}

Compute Efron's (1987) Bias-Corrected and Accelerated (BCa) confidence interval using
bootstrap replications `draws` and leave-one-block-out jackknife estimates `jackknife_vals`.

Note: Block-BCa improves coverage and sharpness over raw percentile intervals on low-bias
continuous estimators such as `gcopula_te_uncertainty`, whereas on strongly upward-biased
discrete TE (`te_uncertainty`) basic `:pivotal` intervals are preferred because BCa
cannot extrapolate below `minimum(draws)`.
"""
function block_bca_interval(
    te_hat::Real,
    draws::AbstractVector{<:Real},
    jackknife_vals::AbstractVector{<:Real};
    level::Real=0.95,
)
    th = Float64(te_hat)
    lvl = Float64(level)
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    fin = Float64[Float64(v) for v in draws if isfinite(v)]
    jfin = Float64[Float64(v) for v in jackknife_vals if isfinite(v)]
    (isempty(fin) || length(jfin) < 3 || !isfinite(th)) &&
        return (low = NaN, high = NaN, z0 = NaN, acceleration = NaN)

    # Degenerate all-equal draws: return point mass cleanly with z0 = 0, a = 0
    if maximum(fin) - minimum(fin) <= 1e-15 * max(1.0, abs(th))
        return (low = fin[1], high = fin[1], z0 = 0.0, acceleration = 0.0)
    end

    B = length(fin)
    c_lt = count(<(th), fin)
    p_z0 = (c_lt == 0 || c_lt == B) ? (c_lt + 0.5) / (B + 1.0) : c_lt / B
    z0 = _norminvcdf_acklam(clamp(p_z0, 1e-6, 1.0 - 1e-6))

    jbar = mean(jfin)
    diffs = jbar .- jfin
    s2 = sum(abs2, diffs)
    s3 = sum(d -> d * d * d, diffs)
    a_hat = s2 > 1e-30 ? clamp(s3 / (6.0 * s2^1.5), -0.5, 0.5) : 0.0

    α2 = 0.5 * (1.0 - lvl)
    z_lo = _norminvcdf_acklam(α2)
    z_hi = _norminvcdf_acklam(1.0 - α2)
    d_lo = 1.0 - a_hat * (z0 + z_lo)
    d_hi = 1.0 - a_hat * (z0 + z_hi)
    q1 = d_lo > 1e-6 ? _norm_cdf_exact(z0 + (z0 + z_lo) / d_lo) : 0.0
    q2 = d_hi > 1e-6 ? _norm_cdf_exact(z0 + (z0 + z_hi) / d_hi) : 1.0
    q1 = clamp(q1, 0.5 / B, 1.0 - 0.5 / B)
    q2 = clamp(q2, 0.5 / B, 1.0 - 0.5 / B)
    if q1 > q2; q1, q2 = q2, q1; end

    return (low = quantile(fin, q1), high = quantile(fin, q2), z0 = z0, acceleration = a_hat)
end

function _compute_intervals(te_hat::Float64, draws::AbstractVector{Float64}, level::Float64)
    fin = filter(isfinite, draws)
    isempty(fin) && return ((NaN, NaN), (NaN, NaN), NaN, NaN)
    α2 = 0.5 * (1.0 - level)
    lo_pct = quantile(fin, α2)
    hi_pct = quantile(fin, 1.0 - α2)
    lo_piv = 2.0 * te_hat - hi_pct
    hi_piv = 2.0 * te_hat - lo_pct
    se = length(fin) > 1 ? std(fin) : 0.0
    bias = mean(fin) - te_hat
    return ((lo_pct, hi_pct), (lo_piv, hi_piv), se, bias)
end

# -------------------------------------------------------------------------
# Public Nonparametric UQ APIs
# -------------------------------------------------------------------------
"""
    te_uncertainty(x, y; z=nothing, q=1.0, k=1, l=1, h=1, target_lag=0, τx=1, τy=1, m=1, τz=1,
                   base=2.0, estimator=:jizba, encoder=QuantileBins(3), encoder_y=encoder,
                   encoder_z=encoder, method=BlockBayesianBootstrap(52), interval=:auto,
                   level=0.95, n_draws=400, bidirectional=true, rng=Random.default_rng())
        -> TEUncertaintyResult

Compute nonparametric uncertainty bounds, standard error, bias estimate, and coherent
directional probability `P(T_{X→Y}(q) > T_{Y→X}(q))` for discrete Rényi (`estimator=:jizba`)
or **Arimoto–Rényi** (`estimator=:arimoto`) Transfer Entropy using aligned seasonal block
resampling (`BlockBayesianBootstrap` or `SeasonBlockBootstrap`).

- `interval = :auto` selects bias-corrected `:pivotal` intervals across all discrete Rényi orders
  (correcting upward finite-sample histogram bias across `q < 1`, `q = 1`, and `q > 1`). Both
  `ci_percentile` and `ci_pivotal` are always returned.
"""
function te_uncertainty(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector}=nothing,
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    m::Int=1,
    τz::Int=1,
    base::Real=2.0,
    estimator::Symbol=:jizba,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    encoder_z::AbstractEncoder=encoder,
    method::AbstractBootstrap=BlockBayesianBootstrap(52),
    interval::Symbol=:auto,
    level::Real=0.95,
    n_draws::Int=400,
    bidirectional::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
)
    qf = Float64(q)
    bf = Float64(base)
    lvl = Float64(level)
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1) (got $level)."))
    n_draws >= 10 || throw(ArgumentError("n_draws must be >= 10 (got $n_draws)."))
    interval in (:auto, :percentile, :pivotal) ||
        throw(ArgumentError("interval must be :auto, :percentile, or :pivotal (got $interval)."))
    estimator in (:jizba, :arimoto) ||
        throw(ArgumentError("estimator must be :jizba or :arimoto (got $estimator)."))

    sx = encode(encoder, x)
    sy = encode(encoder_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    T = length(sy)
    length(sx) == T || throw(DimensionMismatch("x and y must have equal length."))

    yfut, ypast, xpast, zpast, valid_t = _build_te_columns_with_t(
        sx, sy; k=k, l=l, h=h, target_lag=target_lag, τx=τx, τy=τy, sz=sz, m=m, τz=τz,
    )
    neff = length(yfut)
    te_hat = if neff == 0
        NaN
    elseif estimator === :arimoto
        weighted_arimoto_te(
            sx, sy, ones(Float64, T); q=qf, k=k, l=l, h=h, target_lag=target_lag,
            τx=τx, τy=τy, sz=sz, m=m, τz=τz, base=bf,
        )
    else
        weighted_renyi_te(
            sx, sy, ones(Float64, T); q=qf, k=k, l=l, h=h, target_lag=target_lag,
            τx=τx, τy=τy, sz=sz, m=m, τz=τz, base=bf,
        )
    end
    rev_te = if bidirectional && neff > 0
        estimator === :arimoto ?
            weighted_arimoto_te(
                sy, sx, ones(Float64, T); q=qf, k=l, l=k, h=h, target_lag=target_lag,
                τx=τy, τy=τx, sz=sz, m=m, τz=τz, base=bf,
            ) :
            weighted_renyi_te(
                sy, sx, ones(Float64, T); q=qf, k=l, l=k, h=h, target_lag=target_lag,
                τx=τy, τy=τx, sz=sz, m=m, τz=τz, base=bf,
            )
    else
        NaN
    end

    nblk, block_of_t = _make_time_blocks(T, method.block_len)
    if neff > 0
        inf_blocks = length(unique(block_of_t[t] for t in valid_t))
        inf_blocks >= 2 || throw(ArgumentError(
            "Block resampling requires at least 2 blocks with valid transitions " *
            "(got $inf_blocks with block_len=$(method.block_len) on series length $T); reduce block_len."
        ))
    end
    draws = fill(NaN, n_draws)
    net_draws = bidirectional ? fill(NaN, n_draws) : Float64[]
    w_time = Vector{Float64}(undef, T)
    bw = Vector{Float64}(undef, nblk)

    # Pre-extract reverse columns once when bidirectional (swap k <-> l and τx <-> τy)
    if bidirectional
        ryfut, rypast, rxpast, rzpast, rvalid_t = _build_te_columns_with_t(
            sy, sx; k=l, l=k, h=h, target_lag=target_lag, τx=τy, τy=τx, sz=sz, m=m, τz=τz,
        )
        r_neff = length(ryfut)
    else
        r_neff = 0
    end

    w_al = Vector{Float64}(undef, neff)
    rw_al = bidirectional ? Vector{Float64}(undef, r_neff) : Float64[]
    ny_cols  = sz === nothing ? vcat([yfut], ypast)        : vcat([yfut], ypast, zpast)
    y_cols   = sz === nothing ? ypast                      : vcat(ypast, zpast)
    nyx_cols = sz === nothing ? vcat([yfut], ypast, xpast) : vcat([yfut], ypast, xpast, zpast)
    yx_cols  = sz === nothing ? vcat(ypast, xpast)         : vcat(ypast, xpast, zpast)

    if bidirectional && r_neff > 0
        rny_cols  = sz === nothing ? vcat([ryfut], rypast)         : vcat([ryfut], rypast, rzpast)
        ry_cols   = sz === nothing ? rypast                        : vcat(rypast, rzpast)
        rnyx_cols = sz === nothing ? vcat([ryfut], rypast, rxpast) : vcat([ryfut], rypast, rxpast, rzpast)
        ryx_cols  = sz === nothing ? vcat(rypast, rxpast)          : vcat(rypast, rxpast, rzpast)
    end

    for s in 1:n_draws
        _sample_block_weights!(w_time, bw, block_of_t, method, rng)
        if neff > 0
            @inbounds for i in 1:neff; w_al[i] = w_time[valid_t[i]]; end
            if sum(w_al) > 0.0
                if estimator === :arimoto
                    draws[s], _, _, _ = _arimoto_te_from_cols(yfut, ypast, xpast, zpast, w_al, qf, bf)
                else
                    h1 = _weighted_joint_entropy_cols(ny_cols,  w_al, qf, bf)
                    h2 = _weighted_joint_entropy_cols(y_cols,   w_al, qf, bf)
                    h3 = _weighted_joint_entropy_cols(nyx_cols, w_al, qf, bf)
                    h4 = _weighted_joint_entropy_cols(yx_cols,  w_al, qf, bf)
                    draws[s] = (h1 - h2) - (h3 - h4)
                end
            end
        end
        if bidirectional && r_neff > 0 && isfinite(draws[s])
            @inbounds for i in 1:r_neff; rw_al[i] = w_time[rvalid_t[i]]; end
            if sum(rw_al) > 0.0
                r_s = if estimator === :arimoto
                    _arimoto_te_from_cols(ryfut, rypast, rxpast, rzpast, rw_al, qf, bf)[1]
                else
                    rh1 = _weighted_joint_entropy_cols(rny_cols,  rw_al, qf, bf)
                    rh2 = _weighted_joint_entropy_cols(ry_cols,   rw_al, qf, bf)
                    rh3 = _weighted_joint_entropy_cols(rnyx_cols, rw_al, qf, bf)
                    rh4 = _weighted_joint_entropy_cols(ryx_cols,  rw_al, qf, bf)
                    (rh1 - rh2) - (rh3 - rh4)
                end
                net_draws[s] = draws[s] - r_s
            end
        end
    end

    ci_pct, ci_piv, se, bias = _compute_intervals(te_hat, draws, lvl)
    use_method = interval == :auto ? :pivotal : interval
    ci_lo, ci_hi = use_method == :pivotal ? ci_piv : ci_pct

    net_te = bidirectional ? (te_hat - rev_te) : NaN
    if bidirectional
        fin_net = filter(isfinite, net_draws)
        α2 = 0.5 * (1.0 - lvl)
        net_ci = isempty(fin_net) ? (NaN, NaN) : (quantile(fin_net, α2), quantile(fin_net, 1.0 - α2))
        p_dir = isempty(fin_net) ? NaN : mean(>(0.0), fin_net)
    else
        net_ci = (NaN, NaN)
        p_dir = NaN
    end

    return TEUncertaintyResult(
        te_hat, ci_lo, ci_hi, ci_pct, ci_piv, se, bias, use_method, lvl, qf, h,
        neff, nblk, n_draws, rev_te, net_te, net_ci, p_dir, draws,
    )
end

"""
    gcopula_te_uncertainty(x, y, z=nothing; h=1, target_lag=0, base=2.0, regularization=1e-6,
                           method=BlockBayesianBootstrap(52), level=0.95, n_draws=400,
                           max_lag=15, prior_edge_prob=0.5, bidirectional=true,
                           rng=Random.default_rng()) -> GCopulaUncertaintyResult

Compute semiparametric uncertainty quantification for Gaussian-copula (conditional) transfer
entropy:
1. Exact partial correlation `ρ = cor(Y_fut, X_past | Y_past[, Z_past])` in rank-normal space.
2. Autocorrelation-adjusted effective sample size `N_eff = κ * N` via Bartlett/Newey–West
   long-run variance of the orthogonalized score product `r_x .* r_y`.
3. Exact Ince et al. (2017) digamma finite-sample bias correction `gcopula_bias(N_eff, dz; base)`.
4. Analytic `N_eff`-adjusted Fisher-z credible interval (`ci_fisher`).
5. Unit-information BIC log Bayes Factor (`log_bf10 = N_eff * TE_nats - 0.5 * log(N_eff)`)
   and Posterior Inclusion Probability (`pip`).
6. Coherent `BlockBayesianBootstrap` or `SeasonBlockBootstrap` intervals (`ci_bootstrap`,
   `ci_pivotal`) and paired directional probability `P(T_{X→Y} > T_{Y→X})`.
"""
function gcopula_te_uncertainty(
    x::AbstractVector,
    y::AbstractVector,
    z::Union{Nothing, AbstractVector}=nothing;
    h::Int=1,
    target_lag::Int=0,
    base::Real=2.0,
    regularization::Real=1e-6,
    method::AbstractBootstrap=BlockBayesianBootstrap(52),
    level::Real=0.95,
    n_draws::Int=400,
    max_lag::Int=15,
    prior_edge_prob::Real=0.5,
    bidirectional::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
)
    bf = Float64(base)
    lvl = Float64(level)
    pe = Float64(prior_edge_prob)
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    (0.0 < pe < 1.0) || throw(ArgumentError("prior_edge_prob must lie strictly in (0, 1)."))
    n_draws >= 10 || throw(ArgumentError("n_draws must be >= 10."))

    gx = rank_normal_scores(x)
    gy = rank_normal_scores(y)
    gz = z === nothing ? nothing : rank_normal_scores(z)
    T = length(gy)
    length(gx) == T || throw(DimensionMismatch("x and y must have equal length."))
    if gz !== nothing
        length(gz) == T || throw(DimensionMismatch("z must have equal length to x and y."))
    end

    ones_w = ones(Float64, T)
    te_hat = weighted_gcopula_te(gx, gy, gz, ones_w; h=h, target_lag=target_lag, base=bf, regularization=regularization)
    rev_te = bidirectional ? weighted_gcopula_te(gy, gx, gz, ones_w; h=h, target_lag=target_lag, base=bf, regularization=regularization) : NaN

    t_start = 1 + target_lag
    t_end = T - h
    valid_ts = Int[]
    if t_end >= t_start
        for t in t_start:t_end
            ok = isfinite(gy[t + h]) && isfinite(gy[t - target_lag]) && isfinite(gx[t]) &&
                 (gz === nothing || isfinite(gz[t]))
            ok && push!(valid_ts, t)
        end
    end
    nv = length(valid_ts)
    dz = gz === nothing ? 1 : 2
    nblk, block_of_t = _make_time_blocks(T, method.block_len)

    if nv < 12 || !isfinite(te_hat)
        return GCopulaUncertaintyResult(
            te_hat, NaN, NaN, NaN, NaN, NaN, NaN, (NaN, NaN), (NaN, NaN), (NaN, NaN),
            (NaN, NaN), NaN, NaN,
            NaN, lvl, h, nv, nblk, n_draws, rev_te, NaN, (NaN, NaN), NaN, fill(NaN, n_draws),
        )
    end
    inf_blocks = length(unique(block_of_t[t] for t in valid_ts))
    inf_blocks >= 2 || throw(ArgumentError(
        "Block resampling requires at least 2 blocks with valid transitions " *
        "(got $inf_blocks with block_len=$(method.block_len) on series length $T); reduce block_len."
    ))

    # Orthogonalize Y_fut and X_past on C = [1, Y_past (, Z_past)] via rank-revealing QR
    nc = dz + 1
    C = ones(Float64, nv, nc)
    yv = Vector{Float64}(undef, nv)
    xv = Vector{Float64}(undef, nv)
    @inbounds for (r, t) in enumerate(valid_ts)
        yv[r] = gy[t + h]
        xv[r] = gx[t]
        C[r, 2] = gy[t - target_lag]
        gz !== nothing && (C[r, 3] = gz[t])
    end
    Fc = qr(C, ColumnNorm())
    Rc = Fc.R
    dmax = maximum(abs(Rc[j, j]) for j in 1:min(nv, nc))
    rk = dmax > 1e-14 ? count(j -> abs(Rc[j, j]) > max(nv, nc) * eps(Float64) * dmax * 100.0, 1:min(nv, nc)) : 0
    if rk > 0
        Qc = Matrix(Fc.Q)[:, 1:rk]
        ry = yv .- Qc * (Qc' * yv)
        rx = xv .- Qc * (Qc' * xv)
    else
        ry = yv .- mean(yv)
        rx = xv .- mean(xv)
    end
    ρ = if std(ry) <= 1e-12 || std(rx) <= 1e-12
        0.0
    else
        ρ_raw = cor(ry, rx)
        isfinite(ρ_raw) ? clamp(ρ_raw, -0.999999, 0.999999) : 0.0
    end
    κ = bartlett_ess_ratio(rx .* ry; max_lag=max_lag)
    n_eff = max(Float64(dz + 4), κ * nv)

    # Ince et al. (2017) digamma finite-sample bias correction at N_eff
    te_bc = te_hat - gcopula_bias(n_eff, dz; base=bf)

    # Analytic Fisher-z interval under N_eff (exact DoF = N_eff - dz - 3)
    z_crit = _norm_quantile(0.5 * (1.0 + lvl))
    z_hat = atanh(ρ)
    se_z = 1.0 / sqrt(max(n_eff - dz - 3.0, 1.0))
    # Map [z_hat - z_crit*se_z, z_hat + z_crit*se_z] to TE = -0.5 * log_b(1 - ρ^2)
    z_lo = z_hat - z_crit * se_z
    z_hi = z_hat + z_crit * se_z
    ρ_min_abs = (z_lo <= 0.0 <= z_hi) ? 0.0 : min(abs(tanh(z_lo)), abs(tanh(z_hi)))
    ρ_max_abs = max(abs(tanh(z_lo)), abs(tanh(z_hi)))
    inv_logb = 1.0 / log(bf)
    ci_fisher = (
        -0.5 * log(max(1.0 - ρ_min_abs^2, 1e-15)) * inv_logb,
        -0.5 * log(max(1.0 - ρ_max_abs^2, 1e-15)) * inv_logb,
    )

    # Unit-information BIC log Bayes Factor & Posterior Inclusion Probability (PIP)
    te_nats = te_hat * log(bf)
    log_bf10 = n_eff * te_nats - 0.5 * log(n_eff)
    log_prior_odds = log(pe / (1.0 - pe))
    pip = 1.0 / (1.0 + exp(-clamp(log_bf10 + log_prior_odds, -40.0, 40.0)))

    # Coherent Block Bootstrap / Block Bayesian Bootstrap
    draws = fill(NaN, n_draws)
    net_draws = bidirectional ? fill(NaN, n_draws) : Float64[]
    w_time = Vector{Float64}(undef, T)
    bw = Vector{Float64}(undef, nblk)

    for s in 1:n_draws
        _sample_block_weights!(w_time, bw, block_of_t, method, rng)
        draws[s] = weighted_gcopula_te(gx, gy, gz, w_time; h=h, target_lag=target_lag, base=bf, regularization=regularization)
        if bidirectional && isfinite(draws[s])
            r_s = weighted_gcopula_te(gy, gx, gz, w_time; h=h, target_lag=target_lag, base=bf, regularization=regularization)
            net_draws[s] = draws[s] - r_s
        end
    end

    ci_pct, ci_piv, se, _ = _compute_intervals(te_hat, draws, lvl)
    # Leave-one-season-block-out jackknife for Block-BCa (only nblk evaluations!)
    jvals = Vector{Float64}(undef, nblk)
    w_jack = Vector{Float64}(undef, T)
    for g in 1:nblk
        @inbounds for t in 1:T
            w_jack[t] = (block_of_t[t] == g) ? 0.0 : 1.0
        end
        jvals[g] = weighted_gcopula_te(gx, gy, gz, w_jack; h=h, target_lag=target_lag, base=bf, regularization=regularization)
    end
    bca = block_bca_interval(te_hat, draws, jvals; level=lvl)

    net_te = bidirectional ? (te_hat - rev_te) : NaN
    if bidirectional
        fin_net = filter(isfinite, net_draws)
        α2 = 0.5 * (1.0 - lvl)
        net_ci = isempty(fin_net) ? (NaN, NaN) : (quantile(fin_net, α2), quantile(fin_net, 1.0 - α2))
        p_dir = isempty(fin_net) ? NaN : mean(>(0.0), fin_net)
    else
        net_ci = (NaN, NaN)
        p_dir = NaN
    end

    return GCopulaUncertaintyResult(
        te_hat, te_bc, ρ, κ, n_eff, log_bf10, pip, ci_fisher, ci_pct, ci_piv,
        (bca.low, bca.high), bca.z0, bca.acceleration,
        se, lvl, h, nv, nblk, n_draws, rev_te, net_te, net_ci, p_dir, draws,
    )
end

# Exact standard normal inverse CDF via Acklam's rational approximation (matches R qnorm to ~1e-9; refined 1 Halley/Newton step to <1 ULP!)
function _norm_quantile(p::Float64)
    return _norminvcdf_acklam(p)
end

"""
    pairwise_te_uncertainty(Y::AbstractMatrix; names=..., mode=:gcopula, q=1.0, h=1, target_lag=0,
                            encoder=QuantileBins(3), method=BlockBayesianBootstrap(52),
                            interval=:auto, top_k=20, level=0.95, n_draws=200, base=2.0,
                            regularization=1e-6, max_lag=15, prior_edge_prob=0.5,
                            rng=Random.default_rng()) -> PairwiseUncertaintyResult

Compute coherent joint-season network uncertainty across all `M*(M-1)` ordered pairs of the
`T × M` matrix `Y`. Every bootstrap draw uses the **exact same seasonal block weights across
all pairs**, yielding valid pairwise directional probabilities `P(T_{i→j} > T_{j→i})`,
top-`K` edge inclusion stability (`top_k_stability`), and node net-outflow CIs.

- `mode = :gcopula` (default): fast semiparametric Gaussian-copula TE + Bayesian `pip` matrix.
- `mode = :discrete`: discrete order-`q` Rényi TE with `encoder`.
"""
function pairwise_te_uncertainty(
    Y::AbstractMatrix;
    names::Vector{String}=["X$(j)" for j in 1:size(Y, 2)],
    mode::Symbol=:gcopula,
    q::Real=1.0,
    h::Int=1,
    target_lag::Int=0,
    encoder::AbstractEncoder=QuantileBins(3),
    method::AbstractBootstrap=BlockBayesianBootstrap(52),
    interval::Symbol=:auto,
    top_k::Int=20,
    level::Real=0.95,
    n_draws::Int=200,
    base::Real=2.0,
    regularization::Real=1e-6,
    max_lag::Int=15,
    prior_edge_prob::Real=0.5,
    rng::AbstractRNG=Random.default_rng(),
)
    Base.require_one_based_indexing(Y)
    T, M = size(Y)
    M >= 2 || throw(ArgumentError("Y must have at least 2 columns (got $M)."))
    length(names) == M || throw(DimensionMismatch("names length must match number of columns ($M)."))
    mode in (:gcopula, :discrete) || throw(ArgumentError("mode must be :gcopula or :discrete (got $mode)."))
    interval in (:auto, :percentile, :pivotal) ||
        throw(ArgumentError("interval must be :auto, :percentile, or :pivotal (got $interval)."))
    top_k >= 1 || throw(ArgumentError("top_k must be >= 1 (got $top_k)."))
    lvl = Float64(level)
    qf = Float64(q)
    bf = Float64(base)
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1) (got $level)."))
    n_draws >= 10 || throw(ArgumentError("n_draws must be >= 10."))

    nblk, block_of_t = _make_time_blocks(T, method.block_len)
    nblk >= 2 || throw(ArgumentError(
        "Block resampling requires at least 2 blocks (got $nblk with block_len=$(method.block_len) on series length $T); reduce block_len."
    ))
    W_mat = Matrix{Float64}(undef, T, n_draws)
    w_tmp = Vector{Float64}(undef, T)
    bw_tmp = Vector{Float64}(undef, nblk)
    for s in 1:n_draws
        _sample_block_weights!(w_tmp, bw_tmp, block_of_t, method, rng)
        W_mat[:, s] .= w_tmp
    end

    te_mat = fill(NaN, M, M)
    ci_lo  = fill(NaN, M, M)
    ci_hi  = fill(NaN, M, M)
    pip_m  = fill(NaN, M, M)
    draws3 = fill(NaN, M, M, n_draws)

    if mode == :gcopula
        U = [rank_normal_scores(Y[:, j]) for j in 1:M]
        ones_w = ones(Float64, T)
        for i in 1:M, j in 1:M
            i == j && continue
            ug = gcopula_te_uncertainty(
                Y[:, i], Y[:, j]; h=h, target_lag=target_lag, base=bf,
                regularization=regularization, method=method, level=lvl,
                n_draws=10, max_lag=max_lag, prior_edge_prob=prior_edge_prob,
                bidirectional=false, rng=MersenneTwister(1),
            )
            te_mat[i, j] = ug.te
            pip_m[i, j]  = ug.pip
            for s in 1:n_draws
                draws3[i, j, s] = weighted_gcopula_te(
                    U[i], U[j], nothing, @view(W_mat[:, s]);
                    h=h, target_lag=target_lag, base=bf, regularization=regularization,
                )
            end
            cp, cv, _, _ = _compute_intervals(te_mat[i, j], vec(@view(draws3[i, j, :])), lvl)
            use_m = interval == :auto ? :percentile : interval
            ci_lo[i, j], ci_hi[i, j] = use_m == :pivotal ? cv : cp
        end
    else
        S_enc = [encode(encoder, Y[:, j]) for j in 1:M]
        ones_w = ones(Float64, T)
        for i in 1:M, j in 1:M
            i == j && continue
            te_mat[i, j] = weighted_renyi_te(
                S_enc[i], S_enc[j], ones_w; q=qf, h=h, target_lag=target_lag, base=bf,
            )
            for s in 1:n_draws
                draws3[i, j, s] = weighted_renyi_te(
                    S_enc[i], S_enc[j], @view(W_mat[:, s]);
                    q=qf, h=h, target_lag=target_lag, base=bf,
                )
            end
            cp, cv, _, _ = _compute_intervals(te_mat[i, j], vec(@view(draws3[i, j, :])), lvl)
            use_m = interval == :auto ? :pivotal : interval
            ci_lo[i, j], ci_hi[i, j] = use_m == :pivotal ? cv : cp
        end
    end

    # Coherent directional probabilities, top-K edge stability, and node net-outflow CIs
    p_dir = fill(NaN, M, M)
    for i in 1:M, j in 1:M
        i == j && continue
        cnt = 0; tot = 0
        for s in 1:n_draws
            a = draws3[i, j, s]; b = draws3[j, i, s]
            if isfinite(a) && isfinite(b)
                tot += 1
                a > b && (cnt += 1)
            end
        end
        p_dir[i, j] = tot > 0 ? cnt / tot : NaN
    end

    top_cnt = zeros(Float64, M, M)
    net_draws = fill(NaN, M, n_draws)
    for s in 1:n_draws
        pairs_s = [(i, j, draws3[i, j, s]) for i in 1:M, j in 1:M if i != j && isfinite(draws3[i, j, s])]
        np = length(pairs_s)
        if np > 0
            sort!(pairs_s; by=x -> x[3], rev=true)
            k_eff = min(top_k, np)
            v_cut = pairs_s[k_eff][3]
            tol_tie = 1e-15 * max(1.0, abs(v_cut))
            above = [p for p in pairs_s if p[3] > v_cut + tol_tie]
            tied  = [p for p in pairs_s if abs(p[3] - v_cut) <= tol_tie]
            for (i, j, _) in above
                top_cnt[i, j] += 1.0
            end
            rem = k_eff - length(above)
            if rem > 0 && !isempty(tied)
                credit = rem / length(tied)
                for (i, j, _) in tied
                    top_cnt[i, j] += credit
                end
            end
        end
        for i in 1:M
            vals = [draws3[i, j, s] - draws3[j, i, s] for j in 1:M if j != i && isfinite(draws3[i, j, s]) && isfinite(draws3[j, i, s])]
            net_draws[i, s] = isempty(vals) ? NaN : mean(vals)
        end
    end
    top_stab = [i == j ? NaN : top_cnt[i, j] / n_draws for i in 1:M, j in 1:M]
    net_out = [begin
        vals = [te_mat[i, j] - te_mat[j, i] for j in 1:M if j != i && isfinite(te_mat[i, j]) && isfinite(te_mat[j, i])]
        isempty(vals) ? NaN : mean(vals)
    end for i in 1:M]
    α2 = 0.5 * (1.0 - lvl)
    net_ci = [begin
        fin = filter(isfinite, vec(@view(net_draws[i, :])))
        isempty(fin) ? (NaN, NaN) : (quantile(fin, α2), quantile(fin, 1.0 - α2))
    end for i in 1:M]

    return PairwiseUncertaintyResult(
        names, mode, qf, h, lvl, n_draws, top_k,
        te_mat, ci_lo, ci_hi, pip_m, p_dir, top_stab, net_out, net_ci,
    )
end

"""
    uncertainty_screen_predictors(Y::AbstractMatrix, target_idx::Int;
                                  mode=:pip, top_k=6, lcb_quantile=0.10, q=0.5, h=1,
                                  target_lag=0, encoder=QuantileBins(3),
                                  method=BlockBayesianBootstrap(52), n_draws=100,
                                  base=2.0, regularization=1e-6, max_lag=15,
                                  rng=Random.default_rng()) -> NamedTuple

Uncertainty-aware spatial/covariate predictor screening for forecasting:
- `mode = :pip`: ranks candidates by `TE_gcop * PIP` and returns continuous Bayesian `PIP`
  weights (`weights` in `[0, 1]`) for smooth shrinkage of uncertain predictors.
- `mode = :lcb_gcop` or `:lcb_renyi`: ranks candidates by the lower confidence bound
  `quantile(draws, lcb_quantile)` under `BlockBayesianBootstrap`, penalizing high-variance edges.

Returns `(indices, scores, weights)`.
"""
function uncertainty_screen_predictors(
    Y::AbstractMatrix,
    target_idx::Int;
    mode::Symbol=:pip,
    top_k::Int=6,
    lcb_quantile::Real=0.10,
    q::Real=0.5,
    h::Int=1,
    target_lag::Int=0,
    encoder::AbstractEncoder=QuantileBins(3),
    method::AbstractBootstrap=BlockBayesianBootstrap(52),
    n_draws::Int=100,
    base::Real=2.0,
    regularization::Real=1e-6,
    max_lag::Int=15,
    rng::AbstractRNG=Random.default_rng(),
)
    Base.require_one_based_indexing(Y)
    _, M = size(Y)
    1 <= target_idx <= M || throw(BoundsError("target_idx ($target_idx) out of 1:$M."))
    top_k >= 1 || throw(ArgumentError("top_k must be >= 1 (got $top_k)."))
    mode in (:pip, :lcb_gcop, :lcb_renyi) ||
        throw(ArgumentError("mode must be :pip, :lcb_gcop, or :lcb_renyi (got $mode)."))
    lq = Float64(lcb_quantile)
    (0.0 < lq < 0.5) || throw(ArgumentError("lcb_quantile must lie in (0, 0.5)."))

    scores = fill(-Inf, M)
    wts = zeros(Float64, M)
    yt = Y[:, target_idx]

    for i in 1:M
        i == target_idx && continue
        xi = Y[:, i]
        if mode == :pip
            ug = gcopula_te_uncertainty(
                xi, yt; h=h, target_lag=target_lag, base=base,
                regularization=regularization, method=method, n_draws=10,
                max_lag=max_lag, bidirectional=false, rng=rng,
            )
            if isfinite(ug.te) && isfinite(ug.pip)
                scores[i] = ug.te * ug.pip
                wts[i] = ug.pip
            end
        elseif mode == :lcb_gcop
            ug = gcopula_te_uncertainty(
                xi, yt; h=h, target_lag=target_lag, base=base,
                regularization=regularization, method=method, n_draws=n_draws,
                max_lag=max_lag, bidirectional=false, rng=rng,
            )
            fin = filter(isfinite, ug.draws)
            if !isempty(fin)
                scores[i] = quantile(fin, lq)
                wts[i] = 1.0
            end
        else
            ur = te_uncertainty(
                xi, yt; q=q, h=h, target_lag=target_lag, base=base,
                encoder=encoder, method=method, n_draws=n_draws,
                bidirectional=false, rng=rng,
            )
            fin = filter(isfinite, ur.draws)
            if !isempty(fin)
                scores[i] = quantile(fin, lq)
                wts[i] = 1.0
            end
        end
    end

    cand = [i for i in 1:M if i != target_idx && isfinite(scores[i])]
    sort!(cand; by = i -> scores[i], rev = true)
    k_use = min(top_k, length(cand))
    ord = cand[1:k_use]
    return (indices = ord, scores = scores[ord], weights = wts[ord])
end
