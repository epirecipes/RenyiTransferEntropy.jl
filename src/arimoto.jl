# Arimoto–Rényi Transfer Entropy (ARTE), Exceedance/Threshold Profiles,
# Mid-PIT Directional Sign Companion, Symmetric Step-Down Max-T Multiplicity,
# and Order-2 Spherical Proper-Score Bridge.
#
# Core mathematical formulations ported from `arte` (Frost, https://github.com/sdwfrost/arte)
# into zero-dependency pure Julia, extended to support ALL orders q > 0 (both 0 < q <= 1
# and q > 1, since Q_q(p) = ||p||_q is concave for 0 < q < 1 and convex for q > 1, making
# Arimoto conditional Rényi entropy strictly non-negative and zero iff conditionally
# independent across the entire half-line q > 0).

# -------------------------------------------------------------------------
# 1. Arimoto Conditional Rényi Entropy & PMF Functional (exact `arte` parity)
# -------------------------------------------------------------------------
@inline function _arimoto_logsumexp(xs::AbstractVector{Float64})
    isempty(xs) && return -Inf
    m = maximum(xs)
    !isfinite(m) && return m
    s = 0.0
    @inbounds for x in xs
        s += exp(x - m)
    end
    return m + log(s)
end

function _arimoto_validate_pmf(pmf::AbstractMatrix{<:Real}; tol::Float64=1e-8)
    nrows, ncols = size(pmf)
    (nrows >= 1 && ncols >= 1) || throw(ArgumentError("pmf must have at least one row and one column."))
    p = Matrix{Float64}(undef, nrows, ncols)
    s = Vector{Float64}(undef, nrows)
    @inbounds for i in 1:nrows
        rs = 0.0
        for j in 1:ncols
            v = Float64(pmf[i, j])
            (isfinite(v) && v >= 0.0) || throw(ArgumentError("pmf entries must be finite and non-negative."))
            p[i, j] = v
            rs += v
        end
        (rs > 0.0 && abs(rs - 1.0) <= tol) ||
            throw(ArgumentError("Each row of pmf must sum to 1 within tol=$tol (row $i summed to $rs)."))
        s[i] = rs
    end
    return p, s
end

function _arimoto_validate_weights(weights, n::Int)
    weights === nothing && return ones(Float64, n)
    length(weights) == n || throw(DimensionMismatch("weights must have length $n (got $(length(weights)))."))
    w = Vector{Float64}(undef, n)
    tot = 0.0
    @inbounds for i in 1:n
        v = Float64(weights[i])
        (isfinite(v) && v >= 0.0) || throw(ArgumentError("weights must be finite and non-negative."))
        w[i] = v
        tot += v
    end
    tot > 0.0 || throw(ArgumentError("weights must have a strictly positive sum."))
    return w
end

function _arimoto_row_logpower(p::Matrix{Float64}, s::Vector{Float64}, q::Float64)
    nrows, ncols = size(p)
    delta = q - 1.0
    l = Vector{Float64}(undef, nrows)
    if abs(delta) < 0.5
        # Cancellation-free identity (arte CLAIM-015):
        # log sum (p/s)^q = log1p(sum(p * expm1(delta * log(p))) / s) - delta * log(s)
        @inbounds for i in 1:nrows
            acc = 0.0
            for j in 1:ncols
                pij = p[i, j]
                if pij > 0.0
                    acc += pij * expm1(delta * log(pij))
                end
            end
            si = s[i]
            l[i] = log1p(acc / si) - delta * log(si)
        end
    else
        @inbounds for i in 1:nrows
            # Factor out max_logp BEFORE multiplying by q to prevent overflow for huge q (e.g. q=1e308)!
            max_lp = -Inf
            for j in 1:ncols
                pij = p[i, j]
                if pij > 0.0
                    lp = log(pij)
                    if lp > max_lp; max_lp = lp; end
                end
            end
            acc = 0.0
            for j in 1:ncols
                pij = p[i, j]
                if pij > 0.0
                    diff_lp = log(pij) - max_lp
                    acc += diff_lp == 0.0 ? 1.0 : exp(q * diff_lp)
                end
            end
            # log(sum_j (p_ij / s_i)^q) / q = (max_lp - log(s_i)) + log(acc) / q
            # Wait: caller divides by q for a_i; store scaled value safely when q is huge
            l[i] = isfinite(q * (max_lp - log(s[i]))) ? (q * (max_lp - log(s[i])) + log(acc)) : NaN
        end
    end
    return l
end

function _arimoto_shannon_row_entropy(p::Matrix{Float64}, s::Vector{Float64})
    nrows, ncols = size(p)
    h = Vector{Float64}(undef, nrows)
    @inbounds for i in 1:nrows
        acc = 0.0
        for j in 1:ncols
            pij = p[i, j]
            if pij > 0.0
                acc += pij * log(pij)
            end
        end
        si = s[i]
        h[i] = log(si) - acc / si
    end
    return h
end

function _arimoto_entropy_one_nats(p::Matrix{Float64}, s::Vector{Float64}, w::Vector{Float64}, q::Float64)
    if q == 1.0
        wmax = maximum(w)
        wn = w ./ wmax
        hrow = _arimoto_shannon_row_entropy(p, s)
        return dot(wn, hrow) / sum(wn)
    elseif q <= 0.5
        keep = findall(>(0.0), w)
        pk = p[keep, :]
        sk = s[keep]
        power = _arimoto_row_logpower(pk, sk, q)
        m = maximum(power)
        log_w = log.(w[keep])
        lse_w = _arimoto_logsumexp(log_w)
        terms = [log_w[i] - lse_w + (power[i] - m) / q for i in eachindex(keep)]
        correction = _arimoto_logsumexp(terms)
        return (m + q * correction) / (1.0 - q)
    else
        wmax = maximum(w)
        wn = w ./ wmax
        delta = q - 1.0
        # Compute a_i = log(||p_i / s_i||_q) directly so huge q (e.g. 1.7e308) NEVER overflows!
        nrows, ncols = size(p)
        a = if abs(delta) < 0.5
            _arimoto_row_logpower(p, s, q) ./ q
        else
            avec = Vector{Float64}(undef, nrows)
            @inbounds for i in 1:nrows
                max_lp = -Inf
                for j in 1:ncols
                    pij = p[i, j]
                    if pij > 0.0
                        lp = log(pij)
                        if lp > max_lp; max_lp = lp; end
                    end
                end
                acc = 0.0
                for j in 1:ncols
                    pij = p[i, j]
                    if pij > 0.0
                        diff_lp = log(pij) - max_lp
                        acc += diff_lp == 0.0 ? 1.0 : exp(q * diff_lp)
                    end
                end
                avec[i] = (max_lp - log(s[i])) + log(acc) / q
            end
            avec
        end
        if abs(delta) < 0.5
            # Cancellation-free outer expectation: all a_i share the sign of -delta
            ws = sum(wn)
            acc = 0.0
            @inbounds for i in eachindex(wn)
                if wn[i] > 0.0
                    acc += wn[i] * expm1(a[i])
                end
            end
            log_eq = log1p(acc / ws)
        else
            keep = findall(>(0.0), wn)
            log_w = log.(wn[keep])
            log_eq = _arimoto_logsumexp([a[i] + log(wn[i]) for i in keep]) - _arimoto_logsumexp(log_w)
        end
        # Use -(q / delta) for normal q (exact 0-2 ULP parity near q=1),
        # and -(1 / (1 - 1/q)) only for extreme q > 1e150 to avoid overflow
        return q > 1e150 ? (-(1.0 / (1.0 - 1.0 / q)) * log_eq) : (-(q / delta) * log_eq)
    end
end

"""
    arimoto_conditional_entropy(pmf::AbstractMatrix{<:Real}, q::Real;
                                weights=nothing, base::Real=2.0, tol::Real=1e-8) -> Float64

Compute the Arimoto conditional Rényi entropy of order `q > 0`:
`H^A_q(Y | H) = (q / (1 - q)) * log_b( sum_i w_i * (sum_y p_i(y)^q)^(1/q) / sum_i w_i )`,
collapsing smoothly to exact Shannon conditional entropy at `q = 1`.

Uses the cancellation-free `expm1`/`log1p` formulation for `|q - 1| < 0.5` and max-shifted
log-sum-exp for `q <= 0.5` (ported from `arte::arimoto_conditional_entropy_from_pmf`,
extended here to all `q > 0`). Zero-probability states contribute nothing (zero-padding
invariant).
"""
function arimoto_conditional_entropy(
    pmf::AbstractMatrix{<:Real},
    q::Real;
    weights=nothing,
    base::Real=2.0,
    tol::Real=1e-8,
)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    p, s = _arimoto_validate_pmf(pmf; tol=Float64(tol))
    w = _arimoto_validate_weights(weights, size(p, 1))
    return _arimoto_entropy_one_nats(p, s, w, qf) / log(bf)
end

function arimoto_conditional_entropy(
    pmf::AbstractVector{<:Real},
    q::Real;
    weights=nothing,
    base::Real=2.0,
    tol::Real=1e-8,
)
    mat = reshape(Float64.(pmf), 1, length(pmf))
    return arimoto_conditional_entropy(mat, q; weights=weights, base=base, tol=tol)
end

"""
    arimoto_te_from_pmf(reduced::AbstractMatrix{<:Real}, full::AbstractMatrix{<:Real};
                        q::Real=0.5, weights=nothing, base::Real=2.0, tol::Real=1e-8)
        -> NamedTuple{(:te, :h_reduced, :h_full)}

Compute exact Arimoto–Rényi Transfer Entropy `T^A_q = H^A_q(Y_fut | H_0) - H^A_q(Y_fut | H_1)`
from paired reduced and full conditional PMF matrices (matching `arte::arte_from_pmf`).
For any joint probability law and any `q > 0`, `T^A_q >= 0` with equality if and only if
`Y_fut ⟂ X_past | H_0` (unlike Jizba–Kleinert–Shefaat Rényi TE at `q != 1`).
"""
function arimoto_te_from_pmf(
    reduced::AbstractMatrix{<:Real},
    full::AbstractMatrix{<:Real};
    q::Real=0.5,
    weights=nothing,
    base::Real=2.0,
    tol::Real=1e-8,
)
    size(reduced, 1) == size(full, 1) ||
        throw(DimensionMismatch("reduced and full PMF matrices must have equal row counts."))
    hr = arimoto_conditional_entropy(reduced, q; weights=weights, base=base, tol=tol)
    hf = arimoto_conditional_entropy(full, q; weights=weights, base=base, tol=tol)
    return (te = hr - hf, h_reduced = hr, h_full = hf)
end

# -------------------------------------------------------------------------
# 2. Discrete & Weighted Empirical Arimoto–Rényi Transfer Entropy
# -------------------------------------------------------------------------
# Build unique conditioning-stratum empirical conditional PMF matrix and stratum weights
function _empirical_cond_pmf(
    yfut::Vector{Int},
    cond_cols::Vector{Vector{Int}},
    obs_w::Union{Nothing, AbstractVector{Float64}},
)
    neff = length(yfut)
    neff == 0 && return (zeros(Float64, 0, 0), Float64[], Int[])

    # Map distinct target states to 1:Ay
    supp_set = sort!(unique(yfut))
    Ay = length(supp_set)
    ymap = Dict{Int, Int}(v => idx for (idx, v) in enumerate(supp_set))

    nc = length(cond_cols)
    key_buf = Vector{Int}(undef, nc)
    strata_counts = Dict{Vector{Int}, Vector{Float64}}()

    @inbounds for i in 1:neff
        wi = obs_w === nothing ? 1.0 : obs_w[i]
        wi <= 0.0 && continue
        for c in 1:nc
            key_buf[c] = cond_cols[c][i]
        end
        cnt = get(strata_counts, key_buf, nothing)
        if cnt === nothing
            kcopy = copy(key_buf)
            cnt = zeros(Float64, Ay)
            cnt[ymap[yfut[i]]] = wi
            strata_counts[kcopy] = cnt
        else
            cnt[ymap[yfut[i]]] += wi
        end
    end

    n_strata = length(strata_counts)
    n_strata == 0 && return (zeros(Float64, 0, 0), Float64[], supp_set)
    pmf = Matrix{Float64}(undef, n_strata, Ay)
    w_strata = Vector{Float64}(undef, n_strata)
    row = 0
    for cnt in values(strata_counts)
        row += 1
        sw = sum(cnt)
        w_strata[row] = sw
        inv_sw = 1.0 / sw
        @inbounds for j in 1:Ay
            pmf[row, j] = cnt[j] * inv_sw
        end
    end
    return pmf, w_strata, supp_set
end

function _arimoto_te_from_cols(
    yfut::Vector{Int},
    ypast::Vector{Vector{Int}},
    xpast::Vector{Vector{Int}},
    zpast::Vector{Vector{Int}},
    obs_w::Union{Nothing, AbstractVector{Float64}},
    q::Float64,
    base::Float64,
)
    neff = length(yfut)
    neff == 0 && return (NaN, NaN, NaN, 0)
    red_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
    full_cols = vcat(red_cols, xpast)

    pmf_red, w_red, _ = _empirical_cond_pmf(yfut, red_cols, obs_w)
    pmf_full, w_full, _ = _empirical_cond_pmf(yfut, full_cols, obs_w)
    (isempty(w_red) || isempty(w_full)) && return (NaN, NaN, NaN, neff)

    hr = arimoto_conditional_entropy(pmf_red, q; weights=w_red, base=base)
    hf = arimoto_conditional_entropy(pmf_full, q; weights=w_full, base=base)
    return (hr - hf, hr, hf, neff)
end

"""
    raw_arimoto_te(sx, sy; q=0.5, k=1, l=1, h=1, target_lag=0, τx=1, τy=1,
                   sz=nothing, m=1, τz=1, base=2.0) -> (te, n_eff)

Compute raw discrete Arimoto–Rényi Transfer Entropy `T^A_q(X -> Y [| Z])` on pre-encoded
integer state vectors. Unlike Jizba–Kleinert–Shefaat Rényi TE, `raw_arimoto_te` is
guaranteed non-negative on any empirical joint distribution and equals zero if and only if
`Y_fut ⟂ X_past | (Y_past, [Z_past])` for all `q > 0`.
"""
function raw_arimoto_te(
    sx::Vector{Int},
    sy::Vector{Int};
    q::Real=0.5,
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
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    te, _, _, neff = _arimoto_te_from_cols(yfut, ypast, xpast, zpast, nothing, qf, bf)
    return (te, neff)
end

"""
    weighted_arimoto_te(sx, sy, weights; q=0.5, k=1, l=1, h=1, target_lag=0, τx=1, τy=1,
                        sz=nothing, m=1, τz=1, base=2.0) -> Float64

Compute observation-weighted discrete Arimoto–Rényi Transfer Entropy for seasonal block
bootstrap / Block Bayesian Bootstrap uncertainty quantification.
"""
function weighted_arimoto_te(
    sx::Vector{Int},
    sy::Vector{Int},
    weights::AbstractVector{<:Real};
    q::Real=0.5,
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
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    wf = Float64.(weights)
    length(wf) == length(sy) || throw(DimensionMismatch("weights must have length $(length(sy))."))
    all(w -> isfinite(w) && w >= 0.0, wf) ||
        throw(ArgumentError("weights must be finite and non-negative."))
    yfut, ypast, xpast, zpast, valid_t = _build_te_columns_with_t(
        sx, sy; k=k, l=l, h=h, target_lag=target_lag, τx=τx, τy=τy, sz=sz, m=m, τz=τz,
    )
    neff = length(yfut)
    neff == 0 && return NaN
    w_al = Float64[wf[valid_t[i]] for i in 1:neff]
    sum(w_al) <= 0.0 && return NaN
    te, _, _, _ = _arimoto_te_from_cols(yfut, ypast, xpast, zpast, w_al, qf, bf)
    return te
end

# Stratified ConditionalShuffle null for Arimoto TE
function _run_arimoto_conditional_shuffle(
    yfut::Vector{Int},
    ypast::Vector{Vector{Int}},
    xpast::Vector{Vector{Int}},
    zpast::Vector{Vector{Int}},
    nboot::Int,
    rng::AbstractRNG,
    qf::Float64,
    bf::Float64,
)
    neff = length(yfut)
    (nboot <= 0 || neff < 2) && return Float64[]
    cond_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
    pmf_red, w_red, _ = _empirical_cond_pmf(yfut, cond_cols, nothing)
    hr = arimoto_conditional_entropy(pmf_red, qf; weights=w_red, base=bf)

    strata_dict = Dict{Vector{Int}, Vector{Int}}()
    nc = length(cond_cols)
    key_buf = Vector{Int}(undef, nc)
    for i in 1:neff
        @inbounds for j in 1:nc; key_buf[j] = cond_cols[j][i]; end
        grp = get(strata_dict, key_buf, nothing)
        if grp === nothing
            strata_dict[copy(key_buf)] = Int[i]
        else
            push!(grp, i)
        end
    end
    strata = collect(values(strata_dict))
    l = length(xpast)
    xperm = [Vector{Int}(undef, neff) for _ in 1:l]
    perm_idx = collect(1:neff)
    full_cols = vcat(cond_cols, xperm)

    vals = Vector{Float64}(undef, nboot)
    for b in 1:nboot
        for grp in strata
            ng = length(grp)
            if ng == 1
                perm_idx[grp[1]] = grp[1]
            else
                @inbounds for i in 1:ng; perm_idx[grp[i]] = grp[i]; end
                @inbounds for i in ng:-1:2
                    r = rand(rng, 1:i)
                    a, c = grp[i], grp[r]
                    perm_idx[a], perm_idx[c] = perm_idx[c], perm_idx[a]
                end
            end
        end
        @inbounds for j in 1:l
            xj = xpast[j]; xpj = xperm[j]
            for i in 1:neff; xpj[i] = xj[perm_idx[i]]; end
        end
        pmf_full, w_full, _ = _empirical_cond_pmf(yfut, full_cols, nothing)
        hf = arimoto_conditional_entropy(pmf_full, qf; weights=w_full, base=bf)
        vals[b] = hr - hf
    end
    return vals
end

function _run_arimoto_surrogates(
    x_raw::AbstractVector{<:Real},
    sx::Vector{Int},
    sy::Vector{Int},
    sz::Union{Nothing, Vector{Int}},
    encoder::AbstractEncoder,
    surrogate::AbstractSurrogate,
    nboot::Int,
    rng::AbstractRNG;
    q::Float64,
    k::Int,
    l::Int,
    m::Int,
    h::Int,
    target_lag::Int,
    τx::Int,
    τy::Int,
    τz::Int,
    base::Float64,
)
    nboot <= 0 && return Float64[]
    if (surrogate isa PhaseRandomize || surrogate isa SeasonalAnomalyShift) && encoder isa PreEncoded
        throw(ArgumentError(
            "$(typeof(surrogate)) produces continuous surrogate series and cannot be combined with PreEncoded()."
        ))
    end
    if surrogate isa ConditionalShuffle
        yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
        return _run_arimoto_conditional_shuffle(yfut, ypast, xpast, zpast, nboot, rng, q, base)
    end
    vals = Vector{Float64}(undef, nboot)
    if surrogate isa MarkovBlockBootstrap
        model = _fit_markov_model(sx, surrogate.order)
        n = length(sx)
        for b in 1:nboot
            sx_b = _sample_markov(model, n, rng)
            vals[b], _ = raw_arimoto_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, sz, m, τz, base)
        end
    elseif surrogate isa PhaseRandomize
        spec = _fit_phase_spectrum(x_raw)
        for b in 1:nboot
            sx_b = encode(encoder, _sample_phase_surrogate(spec, rng))
            vals[b], _ = raw_arimoto_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, sz, m, τz, base)
        end
    elseif surrogate isa SeasonalAnomalyShift
        amodel = _fit_seasonal_anomaly(x_raw, surrogate.period, surrogate.min_shift)
        for b in 1:nboot
            sx_b = encode(encoder, _sample_seasonal_anomaly(amodel, rng))
            vals[b], _ = raw_arimoto_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, sz, m, τz, base)
        end
    else
        for b in 1:nboot
            sx_b = generate_surrogate(surrogate, sx, rng)
            vals[b], _ = raw_arimoto_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, sz, m, τz, base)
        end
    end
    return vals
end

"""
    arimoto_te(x, y; z=nothing, q=0.5, k=1, l=1, m=1, h=1, target_lag=0,
               τx=1, τy=1, τz=1, base=2.0,
               encoder=QuantileBins(3), encoder_y=encoder, encoder_z=encoder,
               surrogate=nothing, nboot=100, bidirectional=false,
               rng=Random.default_rng()) -> TEResult

Estimate discrete **Arimoto–Rényi Transfer Entropy (ARTE)** `T^A_q(X -> Y [| Z])` with
surrogate inference. Supports both tail-weighted orders (`0 < q < 1`), exact Shannon TE
(`q = 1`), and bulk-weighted orders (`q > 1`).

Unlike Jizba–Kleinert–Shefaat Rényi TE, ARTE is strictly non-negative on any joint
distribution and equals zero if and only if `Y_fut ⟂ X_past | (Y_past, [Z_past])` for all
`q > 0`. Defaults to `CircularShift(14)` when `z === nothing` and `ConditionalShuffle()`
when `z !== nothing`.
"""
function arimoto_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}}=nothing,
    q::Real=0.5,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    base::Real=2.0,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    encoder_z::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=nothing,
    nboot::Int=100,
    bidirectional::Bool=false,
    rng::AbstractRNG=Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0."))

    surr = surrogate === nothing ? (z === nothing ? CircularShift(14) : ConditionalShuffle()) : surrogate
    sx = encode(encoder, x)
    sy = encode(encoder_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)

    te, neff = raw_arimoto_te(sx, sy; q=qf, k=k, l=l, h=h, target_lag=target_lag,
                              τx=τx, τy=τy, sz=sz, m=m, τz=τz, base=bf)
    surr_vals = _run_arimoto_surrogates(
        x, sx, sy, sz, encoder, surr, nboot, rng;
        q=qf, k=k, l=l, m=m, h=h, target_lag=target_lag, τx=τx, τy=τy, τz=τz, base=bf,
    )
    st = _summarize_surrogates(te, surr_vals)

    rev_te = NaN; rev_eff = NaN; net_eff = NaN
    if bidirectional
        rev = arimoto_te(
            y, x; z=z, q=qf, k=l, l=k, m=m, h=h, target_lag=target_lag,
            τx=τy, τy=τx, τz=τz, base=bf,
            encoder=encoder_y, encoder_y=encoder, encoder_z=encoder_z,
            surrogate=surr, nboot=nboot, bidirectional=false, rng=rng,
        )
        rev_te = rev.te
        rev_eff = rev.effective_te
        net_eff = st.eff - rev_eff
    end

    return TEResult(
        te, st.eff, st.smean, st.sstd, st.z, st.pval,
        qf, k, l, h, target_lag, neff, nboot,
        isfinite(te) && te < -1e-12,
        rev_te, rev_eff, net_eff, st.n_valid,
    )
end

# -------------------------------------------------------------------------
# 3. Symmetric Step-Down Max-T Multiplicity (exact `arte` CLAIM-046 / 051.F)
# -------------------------------------------------------------------------
function _standardize_cells_sym(obs::Vector{Float64}, null_mat::Matrix{Float64})
    B, C = size(null_mat)
    n_all = B + 1
    z_obs = Vector{Float64}(undef, C)
    z_null = Matrix{Float64}(undef, B, C)
    col = Vector{Float64}(undef, n_all)
    @inbounds for c in 1:C
        col[1] = obs[c]
        mag = abs(obs[c])
        for b in 1:B
            v = null_mat[b, c]
            col[b + 1] = v
            av = abs(v)
            if av > mag; mag = av; end
        end
        if mag > 0.0
            inv_m = 1.0 / mag
            for i in 1:n_all; col[i] *= inv_m; end
        end
        μ = mean(col)
        σ = std(col)
        if σ > 0.0
            inv_s = 1.0 / σ
            z_obs[c] = (col[1] - μ) * inv_s
            for b in 1:B
                z_null[b, c] = (col[b + 1] - μ) * inv_s
            end
        else
            z_obs[c] = 0.0
            for b in 1:B; z_null[b, c] = 0.0; end
        end
    end
    return z_obs, z_null
end

function _adjust_holm(p::Vector{Float64})
    m = length(p)
    ord = sortperm(p)
    adj = Vector{Float64}(undef, m)
    runmax = 0.0
    for (rank, idx) in enumerate(ord)
        v = min(1.0, (m - rank + 1) * p[idx])
        runmax = max(runmax, v)
        adj[idx] = runmax
    end
    return adj
end

function _adjust_bh(p::Vector{Float64})
    m = length(p)
    ord = sortperm(p; rev=true)
    adj = Vector{Float64}(undef, m)
    runmin = 1.0
    for (pos, idx) in enumerate(ord)
        rank = m - pos + 1
        v = min(1.0, (m / rank) * p[idx])
        runmin = min(runmin, v)
        adj[idx] = runmin
    end
    return adj
end

function _adjust_by(p::Vector{Float64})
    m = length(p)
    cm = sum(1.0 / i for i in 1:m)
    ord = sortperm(p; rev=true)
    adj = Vector{Float64}(undef, m)
    runmin = 1.0
    for (pos, idx) in enumerate(ord)
        rank = m - pos + 1
        v = min(1.0, (cm * m / rank) * p[idx])
        runmin = min(runmin, v)
        adj[idx] = runmin
    end
    return adj
end

"""
    stepdown_maxt(obs::AbstractVector{<:Real}, null_mat::AbstractMatrix{<:Real};
                  standardize::Bool=true) -> NamedTuple

Permutation-equivariant Westfall–Young step-down and single-step max-T multiplicity
adjustment over `C` jointly tested cells from `B` aligned surrogate rows (`B × C` matrix
`null_mat`), ported from `arte:::surrogate_inference` (CLAIM-046, CLAIM-051.F).

When `standardize = true` (default), each column is centered and scaled using the mean and
sample SD across all `B + 1` datasets **including the observed row** so that cells with larger
null variability (e.g. small `q`) do not dominate the maximum while preserving exact
permutation equivariance. Returns `(p_raw, p_maxt, p_stepdown, p_holm, p_bh, p_by, effective,
null_mean, null_sd)`.
"""
function stepdown_maxt(
    obs::AbstractVector{<:Real},
    null_mat::AbstractMatrix{<:Real};
    standardize::Bool=true,
)
    obs_f = Float64.(obs)
    null_f = Float64.(null_mat)
    B, C = size(null_f)
    (C == length(obs_f) && C >= 1 && B >= 1) ||
        throw(DimensionMismatch("null_mat must be B × length(obs) with B >= 1, C >= 1."))
    all(isfinite, obs_f) || throw(ArgumentError("obs must contain only finite values."))
    all(isfinite, null_f) || throw(ArgumentError("null_mat must contain only finite values."))

    tol_raw = [1e-12 * max(1.0, abs(obs_f[c])) for c in 1:C]
    p_raw = Vector{Float64}(undef, C)
    null_mean = Vector{Float64}(undef, C)
    null_sd = Vector{Float64}(undef, C)
    for c in 1:C
        col = @view null_f[:, c]
        p_raw[c] = (1 + count(v -> v >= obs_f[c] - tol_raw[c], col)) / (B + 1)
        null_mean[c] = mean(col)
        null_sd[c] = B > 1 ? std(col) : NaN
    end
    effective = obs_f .- null_mean

    if standardize
        t_use, s_use = _standardize_cells_sym(obs_f, null_f)
        tol_use = fill(1e-12, C)
    else
        t_use, s_use = obs_f, null_f
        tol_use = tol_raw
    end

    # Single-step max-T
    row_max = [maximum(@view s_use[b, :]) for b in 1:B]
    single = [(1 + count(v -> v >= t_use[c] - tol_use[c], row_max)) / (B + 1) for c in 1:C]
    p_maxt = max.(single, p_raw)

    # Step-down max-T (Westfall & Young 1993)
    ord = sortperm(t_use; rev=true)
    m_mat = copy(s_use[:, ord])
    if C > 1
        @inbounds for j in (C - 1):-1:1
            for b in 1:B
                if m_mat[b, j + 1] > m_mat[b, j]
                    m_mat[b, j] = m_mat[b, j + 1]
                end
            end
        end
    end
    step = Vector{Float64}(undef, C)
    runmax = 0.0
    for j in 1:C
        tc = t_use[ord[j]] - tol_use[ord[j]]
        pj = (1 + count(v -> v >= tc, @view m_mat[:, j])) / (B + 1)
        runmax = max(runmax, pj)
        step[j] = runmax
    end
    step_unsorted = Vector{Float64}(undef, C)
    step_unsorted[ord] .= step
    p_stepdown = max.(step_unsorted, p_raw)

    return (
        p_raw = p_raw,
        p_maxt = p_maxt,
        p_stepdown = p_stepdown,
        p_holm = _adjust_holm(p_raw),
        p_bh = _adjust_bh(p_raw),
        p_by = _adjust_by(p_raw),
        effective = effective,
        null_mean = null_mean,
        null_sd = null_sd,
    )
end

# -------------------------------------------------------------------------
# 4. Exceedance TE & Threshold Profiles (`arte_exceedance` / `arte_thresholds`)
# -------------------------------------------------------------------------
"""
    ThresholdProfileResult

Structured output of `threshold_profile`: exceedance TE across a sorted ladder of
thresholds `u`, showing **where in the outcome distribution** a driver acts via
`normalised` (`T_{E_u} / H(E_u | H_0)`, guaranteed in `[0, 1]` for `:arimoto` and for
Shannon `q = 1`; unconstrained for `:jizba` at `q != 1`), exact Shannon `share`
(`T_{E_u} / T_total` at `q = 1`, `arte` CLAIM-034), and family-wise `stepdown_maxt`
adjusted p-values (`p_adj`) computed on shared surrogate draws.
"""
struct ThresholdProfileResult
    thresholds::Vector{Float64}
    exceed_rates::Vector{Float64}
    te::Vector{Float64}
    effective_te::Vector{Float64}
    h_reduced::Vector{Float64}
    normalised::Vector{Float64}
    share::Vector{Float64}
    p_raw::Vector{Float64}
    p_adj::Vector{Float64}
    total_te::Float64
    total_effective_te::Float64
    total_pvalue::Float64
    q::Float64
    h::Int
    estimator::Symbol
    n_eff::Int
    nboot::Int
end

function Base.show(io::IO, r::ThresholdProfileResult)
    @printf(io,
        "ThresholdProfileResult(est=:%s, q=%.2f, h=%d, n=%d, nboot=%d | total_TE=%.4f)\n",
        r.estimator, r.q, r.h, r.n_eff, r.nboot, r.total_te
    )
    println(io, "  threshold | exceed% |    TE   |  EffTE  |  norm   |  share  |  p_adj")
    for i in eachindex(r.thresholds)
        sh_str = isfinite(r.share[i]) ? @sprintf("%7.3f", r.share[i]) : "     NA"
        @printf(io, "  %9.3g | %6.1f%% | %7.4f | %7.4f | %7.3f | %s | %6.4f\n",
                r.thresholds[i], 100.0 * r.exceed_rates[i], r.te[i], r.effective_te[i],
                r.normalised[i], sh_str, r.p_adj[i])
    end
end

# Build aligned columns (and valid origin indices `valid_t`) where yfut is binary exceedance
# 1(y[t+h] >= threshold) in {1, 2}, while ypast keeps the FULL uncoarsened sy encoding
# (avoiding arte CLAIM-032 leakage!)
function _build_exceedance_columns_with_t(
    sx::Vector{Int},
    sy_hist::Vector{Int},
    y_raw::AbstractVector{<:Real},
    threshold::Float64;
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
    Base.require_one_based_indexing(sx, sy_hist, y_raw)
    n = length(y_raw)
    length(sx) == n || throw(DimensionMismatch("sx and y must have equal length ($n vs $(length(sx)))."))
    length(sy_hist) == n || throw(DimensionMismatch("sy and y must have equal length ($n vs $(length(sy_hist)))."))
    if sz !== nothing
        Base.require_one_based_indexing(sz)
        length(sz) == n || throw(DimensionMismatch("z must have equal length to x and y ($n vs $(length(sz)))."))
    end
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))
    if sz !== nothing
        m >= 1 || throw(ArgumentError("m must be >= 1 (got $m)."))
        τz >= 1 || throw(ArgumentError("τz must be >= 1 (got $τz)."))
    end
    isfinite(threshold) || throw(ArgumentError("threshold must be finite (got $threshold)."))

    max_y_back = target_lag + (k - 1) * τy
    max_x_back = (l - 1) * τx
    max_z_back = sz === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y_back, max_x_back, max_z_back)
    t_end = n - h
    t_end < t_start && return (Int[], Vector{Vector{Int}}(), Vector{Vector{Int}}(), Vector{Vector{Int}}(), Int[])

    valid_t = Int[]
    @inbounds for t in t_start:t_end
        yv = Float64(y_raw[t + h])
        ok = isfinite(yv)
        if ok
            for j in 0:(k - 1)
                if sy_hist[t - target_lag - j * τy] <= 0; ok = false; break; end
            end
        end
        if ok
            for j in 0:(l - 1)
                if sx[t - j * τx] <= 0; ok = false; break; end
            end
        end
        if ok && sz !== nothing
            for j in 0:(m - 1)
                if sz[t - j * τz] <= 0; ok = false; break; end
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    yfut = Vector{Int}(undef, neff)
    ypast = [Vector{Int}(undef, neff) for _ in 1:k]
    xpast = [Vector{Int}(undef, neff) for _ in 1:l]
    zpast = sz === nothing ? Vector{Vector{Int}}() : [Vector{Int}(undef, neff) for _ in 1:m]

    @inbounds for (idx, t) in enumerate(valid_t)
        yfut[idx] = Float64(y_raw[t + h]) >= threshold ? 2 : 1
        for j in 1:k; ypast[j][idx] = sy_hist[t - target_lag - (j - 1) * τy]; end
        for j in 1:l; xpast[j][idx] = sx[t - (j - 1) * τx]; end
        if sz !== nothing
            for j in 1:m; zpast[j][idx] = sz[t - (j - 1) * τz]; end
        end
    end
    return (yfut, ypast, xpast, zpast, valid_t)
end

function _build_exceedance_columns(
    sx::Vector{Int},
    sy_hist::Vector{Int},
    y_raw::AbstractVector{<:Real},
    threshold::Float64;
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
    yfut, ypast, xpast, zpast, _ = _build_exceedance_columns_with_t(
        sx, sy_hist, y_raw, threshold; k, l, h, target_lag, τx, τy, sz, m, τz,
    )
    return (yfut, ypast, xpast, zpast)
end

function _eval_exceedance_raw(
    sx::Vector{Int},
    sy_hist::Vector{Int},
    y_raw::AbstractVector{<:Real},
    threshold::Float64;
    estimator::Symbol,
    q::Float64,
    k::Int,
    l::Int,
    h::Int,
    target_lag::Int,
    τx::Int,
    τy::Int,
    sz::Union{Nothing, Vector{Int}},
    m::Int,
    τz::Int,
    base::Float64,
)
    yfut, ypast, xpast, zpast = _build_exceedance_columns(
        sx, sy_hist, y_raw, threshold; k, l, h, target_lag, τx, τy, sz, m, τz,
    )
    neff = length(yfut)
    neff == 0 && return (NaN, NaN, 0)
    if estimator === :arimoto
        te, hr, _, _ = _arimoto_te_from_cols(yfut, ypast, xpast, zpast, nothing, q, base)
        return (te, hr, neff)
    else
        cond_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
        h_yf_c = _joint_entropy_cols(vcat([yfut], cond_cols), q, base)
        h_c = _joint_entropy_cols(cond_cols, q, base)
        h_yf_c_xp = _joint_entropy_cols(vcat([yfut], cond_cols, xpast), q, base)
        h_c_xp = _joint_entropy_cols(vcat(cond_cols, xpast), q, base)
        hr = h_yf_c - h_c
        te = hr - (h_yf_c_xp - h_c_xp)
        return (te, hr, neff)
    end
end

"""
    exceedance_te(x, y, threshold; z=nothing, q=1.0, estimator=:arimoto, k=1, l=1, m=1,
                  h=1, target_lag=0, encoder=QuantileBins(3), encoder_y=encoder,
                  encoder_z=encoder, surrogate=nothing, nboot=100, base=2.0,
                  rng=Random.default_rng()) -> TEResult

Estimate Transfer Entropy from `x` to the binary upper-tail exceedance event
`E_u = 1(Y_{t+h} >= threshold)` while preserving the full uncoarsened history encoding
`encoder_y(y)` for `Y_past` (preventing history-coarsening leakage, `arte` CLAIM-031/032).
"""
function exceedance_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    threshold::Real;
    z::Union{Nothing, AbstractVector{<:Real}}=nothing,
    q::Real=1.0,
    estimator::Symbol=:arimoto,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    base::Real=2.0,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    encoder_z::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=nothing,
    nboot::Int=100,
    rng::AbstractRNG=Random.default_rng(),
)
    Base.require_one_based_indexing(x, y)
    n = length(y)
    length(x) == n || throw(DimensionMismatch("x and y must have equal length."))
    if z !== nothing
        Base.require_one_based_indexing(z)
        length(z) == n || throw(DimensionMismatch("z must have equal length to x and y."))
    end
    estimator in (:arimoto, :jizba) || throw(ArgumentError("estimator must be :arimoto or :jizba."))
    qf = Float64(q); bf = Float64(base); thr = Float64(threshold)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    isfinite(thr) || throw(ArgumentError("threshold must be finite (got $threshold)."))
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))
    if z !== nothing
        m >= 1 || throw(ArgumentError("m must be >= 1 (got $m)."))
        τz >= 1 || throw(ArgumentError("τz must be >= 1 (got $τz)."))
    end
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))

    surr = surrogate === nothing ? (z === nothing ? CircularShift(14) : ConditionalShuffle()) : surrogate
    if nboot > 0 && (surr isa PhaseRandomize || surr isa SeasonalAnomalyShift) && encoder isa PreEncoded
        throw(ArgumentError(
            "$(typeof(surr)) produces continuous surrogate series and cannot be combined with PreEncoded()."
        ))
    end
    sx = encode(encoder, x)
    sy_hist = encode(encoder_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)

    te, _, neff = _eval_exceedance_raw(
        sx, sy_hist, y, thr; estimator, q=qf, k, l, h, target_lag, τx, τy, sz, m, τz, base=bf,
    )
    surr_vals = Float64[]
    if nboot > 0 && neff >= 2
        if surr isa ConditionalShuffle
            yfut, ypast, xpast, zpast = _build_exceedance_columns(
                sx, sy_hist, y, thr; k, l, h, target_lag, τx, τy, sz, m, τz,
            )
            surr_vals = estimator === :arimoto ?
                _run_arimoto_conditional_shuffle(yfut, ypast, xpast, zpast, nboot, rng, qf, bf) :
                _run_conditional_shuffle(yfut, ypast, xpast, zpast, nboot, rng, qf, bf)
        else
            surr_vals = Vector{Float64}(undef, nboot)
            amodel = surr isa SeasonalAnomalyShift ? _fit_seasonal_anomaly(x, surr.period, surr.min_shift) : nothing
            pspec  = surr isa PhaseRandomize ? _fit_phase_spectrum(x) : nothing
            mmod   = surr isa MarkovBlockBootstrap ? _fit_markov_model(sx, surr.order) : nothing
            for b in 1:nboot
                sx_b = if surr isa SeasonalAnomalyShift
                    encode(encoder, _sample_seasonal_anomaly(amodel, rng))
                elseif surr isa PhaseRandomize
                    encode(encoder, _sample_phase_surrogate(pspec, rng))
                elseif surr isa MarkovBlockBootstrap
                    _sample_markov(mmod, length(sx), rng)
                else
                    generate_surrogate(surr, sx, rng)
                end
                surr_vals[b], _, _ = _eval_exceedance_raw(
                    sx_b, sy_hist, y, thr; estimator, q=qf, k, l, h, target_lag, τx, τy, sz, m, τz, base=bf,
                )
            end
        end
    end
    st = _summarize_surrogates(te, surr_vals)
    return TEResult(
        te, st.eff, st.smean, st.sstd, st.z, st.pval,
        qf, k, l, h, target_lag, neff, nboot,
        isfinite(te) && te < -1e-12,
        NaN, NaN, NaN, st.n_valid,
    )
end

"""
    threshold_profile(x, y, thresholds; z=nothing, q=1.0, estimator=:arimoto, k=1, l=1, m=1,
                      h=1, target_lag=0, encoder=QuantileBins(3), encoder_y=encoder,
                      encoder_z=encoder, surrogate=nothing, nboot=199,
                      p_adjust=:stepdown, base=2.0, rng=Random.default_rng())
        -> ThresholdProfileResult

Evaluate where in the outcome distribution `x` carries predictive information about `y`
across a strictly increasing ladder of `thresholds` (ported from `arte::arte_thresholds`).

All thresholds share the **exact same surrogate realizations** so `p_adj` applies exact
permutation-equivariant `stepdown_maxt` (or `:maxt`, `:holm`, `:bh`, `:by`, `:none`) across
the entire threshold ladder. At `q = 1.0`, `share = TE(E_u) / TE(Y)` is the Shannon
information share (`arte` CLAIM-034; guaranteed in `[0, 1]` whenever `E_u` is a
deterministic function of the encoded total target, e.g. `PreEncoded()` discrete counts,
while values `> 1` under coarse quantile binning reveal upper-tail signal merged by the top
bin); for `q != 1`, `share` is `NaN` (`CLAIM-025`/`036`).
"""
function threshold_profile(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    thresholds::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}}=nothing,
    q::Real=1.0,
    estimator::Symbol=:arimoto,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    base::Real=2.0,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    encoder_z::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=nothing,
    nboot::Int=199,
    p_adjust::Symbol=:stepdown,
    rng::AbstractRNG=Random.default_rng(),
)
    Base.require_one_based_indexing(x, y)
    n = length(y)
    length(x) == n || throw(DimensionMismatch("x and y must have equal length."))
    if z !== nothing
        Base.require_one_based_indexing(z)
        length(z) == n || throw(DimensionMismatch("z must have equal length to x and y."))
    end
    estimator in (:arimoto, :jizba) || throw(ArgumentError("estimator must be :arimoto or :jizba."))
    p_adjust in (:stepdown, :maxt, :holm, :bh, :by, :none) ||
        throw(ArgumentError("p_adjust must be :stepdown, :maxt, :holm, :bh, :by, or :none."))
    thrs = Float64.(thresholds)
    !isempty(thrs) || throw(ArgumentError("thresholds must be non-empty."))
    all(isfinite, thrs) || throw(ArgumentError("thresholds must be finite."))
    issorted(thrs; lt=<=) && all(i -> thrs[i] > thrs[i - 1], 2:length(thrs)) ||
        throw(ArgumentError("thresholds must be strictly increasing."))

    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))
    if z !== nothing
        m >= 1 || throw(ArgumentError("m must be >= 1 (got $m)."))
        τz >= 1 || throw(ArgumentError("τz must be >= 1 (got $τz)."))
    end
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))

    surr = surrogate === nothing ? (z === nothing ? CircularShift(14) : ConditionalShuffle()) : surrogate
    if nboot > 0 && (surr isa PhaseRandomize || surr isa SeasonalAnomalyShift) && encoder isa PreEncoded
        throw(ArgumentError(
            "$(typeof(surr)) produces continuous surrogate series and cannot be combined with PreEncoded()."
        ))
    end
    sx = encode(encoder, x)
    sy = encode(encoder_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)

    # Single shared exceedance alignment mask (matches exceedance_te identically!)
    _, yp_ex, xp_ex, zp_ex, vt_ex = _build_exceedance_columns_with_t(
        sx, sy, y, thrs[1]; k, l, h, target_lag, τx, τy, sz, m, τz,
    )
    ne_ex = length(vt_ex)
    y_rate_vec = ne_ex > 0 ? Float64[Float64(y[t + h]) for t in vt_ex] :
                             Float64[Float64(v) for v in y if isfinite(Float64(v))]
    rates = isempty(y_rate_vec) ? fill(NaN, length(thrs)) : [mean(v -> v >= u, y_rate_vec) for u in thrs]

    # Total target TE
    tot_te, neff = estimator === :arimoto ?
        raw_arimoto_te(sx, sy; q=qf, k, l, h, target_lag, τx, τy, sz, m, τz, base=bf) :
        (sz === nothing ?
            raw_renyi_te(sx, sy; q=qf, k, l, h, target_lag, τx, τy, base=bf) :
            raw_conditional_renyi_te(sx, sy, sz; q=qf, k, l, m, h, target_lag, τx, τy, τz, base=bf))

    nt = length(thrs)
    tes = Vector{Float64}(undef, nt)
    hrs = Vector{Float64}(undef, nt)
    yf_thrs = [Int[Float64(y[vt_ex[i] + h]) >= thrs[j] ? 2 : 1 for i in 1:ne_ex] for j in 1:nt]
    for j in 1:nt
        if ne_ex == 0
            tes[j] = NaN; hrs[j] = NaN
        elseif estimator === :arimoto
            tes[j], hrs[j], _, _ = _arimoto_te_from_cols(yf_thrs[j], yp_ex, xp_ex, zp_ex, nothing, qf, bf)
        else
            cond_cols = isempty(zp_ex) ? yp_ex : vcat(yp_ex, zp_ex)
            h_yf_c = _joint_entropy_cols(vcat([yf_thrs[j]], cond_cols), qf, bf)
            h_c = _joint_entropy_cols(cond_cols, qf, bf)
            h_yf_c_xp = _joint_entropy_cols(vcat([yf_thrs[j]], cond_cols, xp_ex), qf, bf)
            h_c_xp = _joint_entropy_cols(vcat(cond_cols, xp_ex), qf, bf)
            hrs[j] = h_yf_c - h_c
            tes[j] = hrs[j] - (h_yf_c_xp - h_c_xp)
        end
    end

    null_mat = fill(NaN, nboot, nt)
    tot_null = fill(NaN, nboot)
    if nboot > 0
        if surr isa ConditionalShuffle
            if ne_ex >= 2
                cond_cols = isempty(zp_ex) ? yp_ex : vcat(yp_ex, zp_ex)
                nc_c = length(cond_cols)
                strata_dict = Dict{Vector{Int}, Vector{Int}}()
                kbuf = Vector{Int}(undef, nc_c)
                for i in 1:ne_ex
                    for c in 1:nc_c; kbuf[c] = cond_cols[c][i]; end
                    grp = get(strata_dict, kbuf, nothing)
                    if grp === nothing; strata_dict[copy(kbuf)] = Int[i]; else; push!(grp, i); end
                end
                strata = collect(values(strata_dict))
                xperm = [Vector{Int}(undef, ne_ex) for _ in 1:l]
                pidx = collect(1:ne_ex)

                yfut_t, yp_t, xp_t, zp_t, vt_tot = _build_te_columns_with_t(
                    sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz,
                )
                same_mask = (vt_tot == vt_ex)

                for b in 1:nboot
                    for grp in strata
                        ng = length(grp)
                        if ng == 1
                            pidx[grp[1]] = grp[1]
                        else
                            @inbounds for i in 1:ng; pidx[grp[i]] = grp[i]; end
                            @inbounds for i in ng:-1:2
                                r = rand(rng, 1:i)
                                a, c = grp[i], grp[r]
                                pidx[a], pidx[c] = pidx[c], pidx[a]
                            end
                        end
                    end
                    @inbounds for c in 1:l, i in 1:ne_ex
                        xperm[c][i] = xp_ex[c][pidx[i]]
                    end
                    if estimator === :arimoto
                        if same_mask
                            tot_null[b], _, _, _ = _arimoto_te_from_cols(yfut_t, yp_ex, xperm, zp_ex, nothing, qf, bf)
                        end
                        for j in 1:nt
                            null_mat[b, j], _, _, _ = _arimoto_te_from_cols(yf_thrs[j], yp_ex, xperm, zp_ex, nothing, qf, bf)
                        end
                    else
                        hc = _joint_entropy_cols(cond_cols, qf, bf)
                        hcx = _joint_entropy_cols(vcat(cond_cols, xperm), qf, bf)
                        if same_mask
                            tot_null[b] = (_joint_entropy_cols(vcat([yfut_t], cond_cols), qf, bf) - hc) -
                                          (_joint_entropy_cols(vcat([yfut_t], cond_cols, xperm), qf, bf) - hcx)
                        end
                        for j in 1:nt
                            null_mat[b, j] = (_joint_entropy_cols(vcat([yf_thrs[j]], cond_cols), qf, bf) - hc) -
                                             (_joint_entropy_cols(vcat([yf_thrs[j]], cond_cols, xperm), qf, bf) - hcx)
                        end
                    end
                end
                if !same_mask && length(yfut_t) >= 2
                    tot_null = estimator === :arimoto ?
                        _run_arimoto_conditional_shuffle(yfut_t, yp_t, xp_t, zp_t, nboot, rng, qf, bf) :
                        _run_conditional_shuffle(yfut_t, yp_t, xp_t, zp_t, nboot, rng, qf, bf)
                end
            end
        else
            amodel = surr isa SeasonalAnomalyShift ? _fit_seasonal_anomaly(x, surr.period, surr.min_shift) : nothing
            pspec  = surr isa PhaseRandomize ? _fit_phase_spectrum(x) : nothing
            mmod   = surr isa MarkovBlockBootstrap ? _fit_markov_model(sx, surr.order) : nothing
            for b in 1:nboot
                sx_b = if surr isa SeasonalAnomalyShift
                    encode(encoder, _sample_seasonal_anomaly(amodel, rng))
                elseif surr isa PhaseRandomize
                    encode(encoder, _sample_phase_surrogate(pspec, rng))
                elseif surr isa MarkovBlockBootstrap
                    _sample_markov(mmod, length(sx), rng)
                else
                    generate_surrogate(surr, sx, rng)
                end
                tot_null[b], _ = estimator === :arimoto ?
                    raw_arimoto_te(sx_b, sy; q=qf, k, l, h, target_lag, τx, τy, sz, m, τz, base=bf) :
                    (sz === nothing ?
                        raw_renyi_te(sx_b, sy; q=qf, k, l, h, target_lag, τx, τy, base=bf) :
                        raw_conditional_renyi_te(sx_b, sy, sz; q=qf, k, l, m, h, target_lag, τx, τy, τz, base=bf))
                for j in 1:nt
                    null_mat[b, j], _, _ = _eval_exceedance_raw(
                        sx_b, sy, y, thrs[j]; estimator, q=qf, k, l, h, target_lag, τx, τy, sz, m, τz, base=bf,
                    )
                end
            end
        end
    end

    if nboot > 0 && all(isfinite, tes) && all(isfinite, null_mat)
        inf = stepdown_maxt(tes, null_mat; standardize=true)
        effs = inf.effective
        p_raw = inf.p_raw
        p_adj = p_adjust === :stepdown ? inf.p_stepdown :
                p_adjust === :maxt     ? inf.p_maxt :
                p_adjust === :holm     ? inf.p_holm :
                p_adjust === :bh       ? inf.p_bh :
                p_adjust === :by       ? inf.p_by : inf.p_raw
        tot_st = _summarize_surrogates(tot_te, tot_null)
        tot_eff = tot_st.eff
        tot_p = tot_st.pval
    else
        effs = copy(tes); p_raw = fill(NaN, nt); p_adj = fill(NaN, nt)
        tot_eff = tot_te; tot_p = NaN
    end

    normalised = [hrs[j] > 0.0 ? tes[j] / hrs[j] : NaN for j in 1:nt]
    is_shannon = abs(qf - 1.0) < SHANNON_TOL
    share = [(is_shannon && isfinite(tot_te) && tot_te > 0.0) ? tes[j] / tot_te : NaN for j in 1:nt]

    return ThresholdProfileResult(
        thrs, rates, tes, effs, hrs, normalised, share, p_raw, p_adj,
        tot_te, tot_eff, tot_p, qf, h, estimator, neff, nboot,
    )
end

# -------------------------------------------------------------------------
# 5. Mid-PIT & Directional Sign Companion (`arte::arte_directional`)
# -------------------------------------------------------------------------
"""
    mid_pit(pmf::AbstractMatrix{<:Real}, support::AbstractVector{<:Real},
            targets::AbstractVector{<:Real}) -> Vector{Float64}

Compute the mid-distribution probability integral transform (mid-PIT) for discrete targets:
`u_i = sum_{s < y_i} p_i(s) + 0.5 * p_i(y_i)` (exact port of `arte:::mid_pit`, CLAIM-037).
Under the true conditional PMF, `E[u_i | H_i] = 1/2`.
"""
function mid_pit(
    pmf::AbstractMatrix{<:Real},
    support::AbstractVector{<:Real},
    targets::AbstractVector{<:Real},
)
    Base.require_one_based_indexing(pmf, support, targets)
    n, K = size(pmf)
    length(support) == K || throw(DimensionMismatch("length(support) must match ncol(pmf)."))
    length(targets) == n || throw(DimensionMismatch("length(targets) must match nrow(pmf)."))
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        yi = Float64(targets[i])
        if !isfinite(yi)
            out[i] = NaN
            continue
        end
        lt = 0.0
        eq = 0.0
        for j in 1:K
            sj = Float64(support[j])
            pij = Float64(pmf[i, j])
            if sj < yi
                lt += pij
            elseif sj == yi
                eq += pij
            end
        end
        out[i] = lt + 0.5 * eq
    end
    return out
end

"""
    hac_wald_stat(P::AbstractMatrix{<:Real}; lag::Int=0) -> NamedTuple{(:statistic, :df)}

Compute the Newey–West (Bartlett) HAC Wald statistic on mean-zero product-score matrix `P`
(`n × d`), matching `arte:::wald_statistic` on non-degenerate inputs: each column is
standardized by its sample SD, Bartlett lag covariance is accumulated up to `lag`, and
directions with eigenvalue `> 1e-10 * max(eig)` are inverted. If any column is strictly
constant and nonzero (`std == 0` with `|mean| > 1e-12`, e.g., exact deterministic coupling),
returns `(statistic = Inf, df = n_const_nonzero)`.
"""
function hac_wald_stat(P::AbstractMatrix{<:Real}; lag::Int=0)
    Base.require_one_based_indexing(P)
    n, d = size(P)
    (n >= 2 && d >= 1) || throw(ArgumentError("P must have at least 2 rows and 1 column."))
    lag >= 0 || throw(ArgumentError("lag must be >= 0."))

    Ps = Matrix{Float64}(undef, n, d)
    n_const_nz = 0
    @inbounds for j in 1:d
        col = Float64[Float64(P[i, j]) for i in 1:n]
        all(isfinite, col) || throw(ArgumentError("P must contain only finite values."))
        sc = std(col)
        if sc == 0.0 && abs(col[1]) > 1e-12
            n_const_nz += 1
        end
        inv_s = sc > 0.0 ? 1.0 / sc : 1.0
        for i in 1:n
            Ps[i, j] = col[i] * inv_s
        end
    end
    n_const_nz > 0 && return (statistic = Inf, df = n_const_nz)

    m = vec(mean(Ps; dims=1))
    Pc = Ps .- m'
    V = (Pc' * Pc) ./ n
    L = min(lag, n - 1)
    for k in 1:L
        Gk = (@view(Pc[(k + 1):n, :])' * @view(Pc[1:(n - k), :])) ./ n
        w = 1.0 - k / (L + 1.0)
        V .+= w .* (Gk .+ Gk')
    end
    V = 0.5 .* (V .+ V')

    eg = eigen(Symmetric(V))
    max_ev = max(maximum(eg.values), 0.0)
    keep = findall(v -> v > max_ev * 1e-10, eg.values)
    isempty(keep) && return (statistic = 0.0, df = 0)
    vecs = eg.vectors[:, keep]
    vals = eg.values[keep]
    proj = vecs' * m
    stat = n * sum((proj[j]^2) / vals[j] for j in eachindex(vals))
    return (statistic = stat, df = length(keep))
end

"""
    DirectionalTEResult

Structured output of `directional_te`: tests whether a driver `x` pushes future target `y`
**upward (`sign = +1`)** or **downward (`sign = -1`)** relative to the reduced conditional
distribution `P(Y_{t+h} | Y_past[, Z_past])`, via centered mid-PIT residuals and a
Newey–West HAC Wald statistic calibrated by surrogates (ported from `arte::arte_directional`).
"""
struct DirectionalTEResult
    direction::Float64
    sign::Int
    wald_stat::Float64
    df::Int
    pvalue::Float64
    null_mean::Float64
    mid_pit_mean::Float64
    hac_lag::Int
    h::Int
    n_eff::Int
    nboot::Int
end

function Base.show(io::IO, r::DirectionalTEResult)
    dir_lbl = r.sign > 0 ? "+ (upward)" : (r.sign < 0 ? "- (downward)" : "0 (flat)")
    @printf(io,
        "DirectionalTEResult(h=%d, n=%d | dir=%+.4f [%s], Wald=%.2f (df=%d), p=%.4f)",
        r.h, r.n_eff, r.direction, dir_lbl, r.wald_stat, r.df, r.pvalue
    )
end

# O(n log n) exact within-stratum tied midranks, identical to mid_pit(empirical_pmf, supp, yfut_vals)
function _stratum_mid_pit(
    yfut_vals::Vector{Float64},
    stratum_ids::Vector{Int},
    n_strata::Int,
)
    neff = length(yfut_vals)
    strata_idx = [Int[] for _ in 1:n_strata]
    @inbounds for i in 1:neff
        push!(strata_idx[stratum_ids[i]], i)
    end
    mp = Vector{Float64}(undef, neff)
    for idxs in strata_idx
        ns = length(idxs)
        ns == 0 && continue
        sort!(idxs; by = i -> yfut_vals[i])
        inv_ns = 1.0 / ns
        a = 1
        @inbounds while a <= ns
            va = yfut_vals[idxs[a]]
            b = a
            while b < ns && yfut_vals[idxs[b + 1]] == va
                b += 1
            end
            u = ((a - 1) + 0.5 * (b - a + 1)) * inv_ns
            for r in a:b
                mp[idxs[r]] = u
            end
            a = b + 1
        end
    end
    return mp, strata_idx
end

# Rank-revealing orthonormal basis Q for columns of C (handles collinear/constant columns cleanly)
function _orthonormal_basis(C::Matrix{Float64})
    nr, nc = size(C)
    (nr == 0 || nc == 0) && return zeros(Float64, nr, 0)
    F = qr(C, ColumnNorm())
    R = F.R
    diag_max = maximum(abs(R[j, j]) for j in 1:min(nr, nc))
    diag_max <= 1e-14 && return zeros(Float64, nr, 0)
    tol = max(nr, nc) * eps(Float64) * diag_max * 100.0
    rk = count(j -> abs(R[j, j]) > tol, 1:min(nr, nc))
    rk == 0 && return zeros(Float64, nr, 0)
    return Matrix(F.Q)[:, 1:rk]
end

# Project vector v orthogonal to within-stratum covariates (or pure stratum mean when !residualize)
function _residualize_within_strata(
    v::Vector{Float64},
    strata_idx::Vector{Vector{Int}},
    Q_strata::Union{Nothing, Vector{Matrix{Float64}}},
)
    out = copy(v)
    if Q_strata === nothing
        @inbounds for idxs in strata_idx
            ns = length(idxs)
            ns == 0 && continue
            s = 0.0
            for i in idxs; s += v[i]; end
            m = s / ns
            for i in idxs; out[i] = v[i] - m; end
        end
    else
        for (s, idxs) in enumerate(strata_idx)
            ns = length(idxs)
            ns == 0 && continue
            Qs = Q_strata[s]
            vs = Float64[v[i] for i in idxs]
            if size(Qs, 2) > 0
                vs .-= Qs * (Qs' * vs)
            else
                vs .-= mean(vs)
            end
            @inbounds for (r, i) in enumerate(idxs)
                out[i] = vs[r]
            end
        end
    end
    return out
end

function _directional_eval(
    x_raw::Vector{Float64},
    valid_t::Vector{Int},
    mp_resid::Vector{Float64},
    stratum_ids::Vector{Int},
    strata_idx::Vector{Vector{Int}},
    n_strata::Int,
    C_full::Union{Nothing, Matrix{Float64}},
    Q_strata::Union{Nothing, Vector{Matrix{Float64}}},
    l::Int,
    τx::Int,
    lag::Int,
)
    neff = length(valid_t)
    # Check whether all lagged x_raw values are finite on valid_t (common fast path!)
    all_fin = true
    @inbounds for i in 1:neff
        ti = valid_t[i]
        for j in 1:l
            if !isfinite(x_raw[ti - (j - 1) * τx])
                all_fin = false
                break
            end
        end
        all_fin || break
    end

    if all_fin
        neff < 6 && return (wald = NaN, df = 0, dir = NaN)
        P = Matrix{Float64}(undef, neff, l)
        xbuf = Vector{Float64}(undef, neff)
        dir_lag0 = 0.0
        for j in 1:l
            @inbounds for i in 1:neff
                xbuf[i] = x_raw[valid_t[i] - (j - 1) * τx]
            end
            xr = _residualize_within_strata(xbuf, strata_idx, Q_strata)
            @inbounds for i in 1:neff
                P[i, j] = mp_resid[i] * xr[i]
            end
            if j == 1
                col = @view P[:, 1]
                m1 = mean(col)
                sc = std(col)
                dir_lag0 = sc > 0.0 ? m1 / sc : (abs(m1) > 1e-12 ? m1 : 0.0)
            end
        end
        w = hac_wald_stat(P; lag=lag)
        return (wald = w.statistic, df = w.df, dir = dir_lag0)
    end

    # Fallback when shifted surrogate contains NaNs on valid_t
    keep = Int[]
    sizehint!(keep, neff)
    @inbounds for i in 1:neff
        ti = valid_t[i]
        ok = true
        for j in 1:l
            if !isfinite(x_raw[ti - (j - 1) * τx])
                ok = false; break
            end
        end
        ok && push!(keep, i)
    end
    nk = length(keep)
    nk < 6 && return (wald = NaN, df = 0, dir = NaN)

    sub_strata = [Int[] for _ in 1:n_strata]
    for (r, i) in enumerate(keep)
        push!(sub_strata[stratum_ids[i]], r)
    end
    Q_sub = if C_full === nothing
        nothing
    else
        p_cov = size(C_full, 2)
        [begin
            ns = length(idxs)
            if ns > p_cov + 2
                Cs = Matrix{Float64}(undef, ns, p_cov)
                for (a, r) in enumerate(idxs), c in 1:p_cov
                    Cs[a, c] = C_full[keep[r], c]
                end
                _orthonormal_basis(Cs)
            else
                zeros(Float64, ns, 0)
            end
        end for idxs in sub_strata]
    end
    mp_sub = Float64[mp_resid[i] for i in keep]
    mp_sub_orth = _residualize_within_strata(mp_sub, sub_strata, Q_sub)

    P = Matrix{Float64}(undef, nk, l)
    xbuf = Vector{Float64}(undef, nk)
    dir_lag0 = 0.0
    for j in 1:l
        @inbounds for (r, i) in enumerate(keep)
            xbuf[r] = x_raw[valid_t[i] - (j - 1) * τx]
        end
        xr = _residualize_within_strata(xbuf, sub_strata, Q_sub)
        @inbounds for r in 1:nk
            P[r, j] = mp_sub_orth[r] * xr[r]
        end
        if j == 1
            col = @view P[:, 1]
            m1 = mean(col)
            sc = std(col)
            dir_lag0 = sc > 0.0 ? m1 / sc : (abs(m1) > 1e-12 ? m1 : 0.0)
        end
    end
    w = hac_wald_stat(P; lag=lag)
    return (wald = w.statistic, df = w.df, dir = dir_lag0)
end

"""
    directional_te(x, y; z=nothing, h=1, k=1, l=1, m=1, target_lag=0,
                   τx=1, τy=1, τz=1, encoder_y=QuantileBins(3), encoder_z=encoder_y,
                   residualize_y=!(encoder_y isa PreEncoded),
                   surrogate=CircularShift(14), nboot=199, hac_lag=nothing,
                   rng=Random.default_rng()) -> DirectionalTEResult

Mid-PIT directional sign companion (ported from `arte::arte_directional`, CLAIM-037–040):
answers whether higher values of `x` push future `y_{t+h}` **upward (`sign = +1`)** or
**downward (`sign = -1`)** relative to `P(Y_{t+h} | Y_past[, Z_past])`.

Uses `O(n log n)` exact within-stratum tied midranks for the centered mid-PIT residual
`u_i - 1/2`, paired with reduced-history-residualized source lags `X_{t - (j-1)*τx}`, and
aggregated via a Newey–West HAC Wald statistic with default lag
`floor(4 * (n / 100)^(2/9)) + h - 1` and surrogate calibration.

When `residualize_y = true` (default for continuous/binned `encoder_y`), both the centered
mid-PIT residual and lagged `X` are additionally projected orthogonal to continuous
`[1, Y_past(, Z_past)]` within each stratum via rank-revealing QR so coarse quantile binning
cannot leak within-bin target autocorrelation into spurious reverse/contemporaneous direction.
Set `residualize_y = false` for exact discrete/bin-only stratum conditioning (default under
`encoder_y = PreEncoded()`).
"""
function directional_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}}=nothing,
    h::Int=1,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    encoder_y::AbstractEncoder=QuantileBins(3),
    encoder_z::AbstractEncoder=encoder_y,
    residualize_y::Bool=!(encoder_y isa PreEncoded),
    surrogate::AbstractSurrogate=CircularShift(14),
    nboot::Int=199,
    hac_lag::Union{Nothing, Int}=nothing,
    rng::AbstractRNG=Random.default_rng(),
)
    Base.require_one_based_indexing(x, y)
    n = length(y)
    length(x) == n || throw(DimensionMismatch("x and y must have equal length."))
    if z !== nothing
        Base.require_one_based_indexing(z)
        length(z) == n || throw(DimensionMismatch("z must have equal length to x and y."))
    end
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))
    if z !== nothing
        m >= 1 || throw(ArgumentError("m must be >= 1 (got $m)."))
        τz >= 1 || throw(ArgumentError("τz must be >= 1 (got $τz)."))
    end
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))
    (hac_lag === nothing || hac_lag >= 0) || throw(ArgumentError("hac_lag must be >= 0 (got $hac_lag)."))
    if nboot > 0 && surrogate isa MarkovBlockBootstrap
        throw(ArgumentError("MarkovBlockBootstrap requires discrete integer series and is not supported in directional_te."))
    end

    xf = Float64.(x)
    yf = Float64.(y)
    zf = z === nothing ? nothing : Float64.(z)
    sy = encode(encoder_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)

    # Align valid indices where x lags, y lags, y[t+h], and z lags are finite/valid
    max_y_back = target_lag + (k - 1) * τy
    max_x_back = (l - 1) * τx
    max_z_back = sz === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y_back, max_x_back, max_z_back)
    t_end = n - h
    valid_t = Int[]
    @inbounds for t in t_start:t_end
        ok = isfinite(yf[t + h]) && sy[t + h] > 0
        if ok
            for j in 0:(k - 1)
                idx_y = t - target_lag - j * τy
                if sy[idx_y] <= 0 || (residualize_y && !isfinite(yf[idx_y]))
                    ok = false; break
                end
            end
        end
        if ok
            for j in 0:(l - 1)
                if !isfinite(xf[t - j * τx]); ok = false; break; end
            end
        end
        if ok && sz !== nothing
            for j in 0:(m - 1)
                idx_z = t - j * τz
                if sz[idx_z] <= 0 || (residualize_y && !isfinite(zf[idx_z]))
                    ok = false; break
                end
            end
        end
        ok && push!(valid_t, t)
    end
    neff = length(valid_t)
    neff < 6 && return DirectionalTEResult(NaN, 0, NaN, 0, NaN, NaN, NaN, 0, h, neff, nboot)

    # Assign each valid observation to its reduced conditioning stratum (Y_past[, Z_past])
    nc = sz === nothing ? k : k + m
    stratum_map = Dict{Vector{Int}, Int}()
    stratum_ids = Vector{Int}(undef, neff)
    kbuf = Vector{Int}(undef, nc)
    @inbounds for (i, t) in enumerate(valid_t)
        for j in 1:k; kbuf[j] = sy[t - target_lag - (j - 1) * τy]; end
        if sz !== nothing
            for j in 1:m; kbuf[k + j] = sz[t - (j - 1) * τz]; end
        end
        sid = get(stratum_map, kbuf, 0)
        if sid == 0
            sid = length(stratum_map) + 1
            stratum_map[copy(kbuf)] = sid
        end
        stratum_ids[i] = sid
    end
    n_strata = length(stratum_map)

    # Exact O(n log n) within-stratum tied midranks (identical to empirical PMF mid_pit)
    yfut_vals = Float64[yf[t + h] for t in valid_t]
    mp, strata_idx = _stratum_mid_pit(yfut_vals, stratum_ids, n_strata)
    mp_resid_raw = mp .- 0.5

    # Optional within-stratum continuous residualization against [1, Y_past(, Z_past)]
    C_full = nothing
    Q_strata = nothing
    if residualize_y
        p_cov = 1 + k + (zf === nothing ? 0 : m)
        C_mat = ones(Float64, neff, p_cov)
        @inbounds for (i, t) in enumerate(valid_t)
            for j in 1:k
                C_mat[i, 1 + j] = yf[t - target_lag - (j - 1) * τy]
            end
            if zf !== nothing
                for j in 1:m
                    C_mat[i, 1 + k + j] = zf[t - (j - 1) * τz]
                end
            end
        end
        C_full = C_mat
        Q_strata = [begin
            ns = length(idxs)
            if ns > p_cov + 2
                Cs = Matrix{Float64}(undef, ns, p_cov)
                @inbounds for (a, i) in enumerate(idxs), c in 1:p_cov
                    Cs[a, c] = C_mat[i, c]
                end
                _orthonormal_basis(Cs)
            else
                zeros(Float64, ns, 0)
            end
        end for idxs in strata_idx]
    end
    mp_resid = _residualize_within_strata(mp_resid_raw, strata_idx, Q_strata)

    lag_use = hac_lag === nothing ? floor(Int, 4.0 * (neff / 100.0)^(2.0 / 9.0)) + h - 1 : hac_lag

    obs = _directional_eval(xf, valid_t, mp_resid, stratum_ids, strata_idx, n_strata, C_full, Q_strata, l, τx, lag_use)
    sgn = obs.dir > 1e-12 ? 1 : (obs.dir < -1e-12 ? -1 : 0)

    null_walds = Float64[]
    if nboot > 0
        null_walds = Vector{Float64}(undef, nboot)
        amodel = surrogate isa SeasonalAnomalyShift ? _fit_seasonal_anomaly(xf, surrogate.period, surrogate.min_shift) : nothing
        pspec  = surrogate isa PhaseRandomize ? _fit_phase_spectrum(xf) : nothing
        if surrogate isa ConditionalShuffle
            # Stratify-permute aligned residualized X columns within reduced strata
            Xorth = Matrix{Float64}(undef, neff, l)
            xbuf = Vector{Float64}(undef, neff)
            for j in 1:l
                @inbounds for i in 1:neff
                    xbuf[i] = xf[valid_t[i] - (j - 1) * τx]
                end
                Xorth[:, j] .= _residualize_within_strata(xbuf, strata_idx, Q_strata)
            end
            Pbuf = Matrix{Float64}(undef, neff, l)
            xperm_col = Vector{Float64}(undef, neff)
            pidx = collect(1:neff)
            for b in 1:nboot
                for grp in strata_idx
                    ng = length(grp)
                    if ng == 1
                        pidx[grp[1]] = grp[1]
                    else
                        @inbounds for i in 1:ng; pidx[grp[i]] = grp[i]; end
                        @inbounds for i in ng:-1:2
                            r = rand(rng, 1:i)
                            a, c = grp[i], grp[r]
                            pidx[a], pidx[c] = pidx[c], pidx[a]
                        end
                    end
                end
                for j in 1:l
                    @inbounds for i in 1:neff
                        xperm_col[i] = Xorth[pidx[i], j]
                    end
                    xr_b = Q_strata === nothing ? xperm_col : _residualize_within_strata(xperm_col, strata_idx, Q_strata)
                    @inbounds for i in 1:neff
                        Pbuf[i, j] = mp_resid[i] * xr_b[i]
                    end
                end
                null_walds[b] = hac_wald_stat(Pbuf; lag=lag_use).statistic
            end
        else
            for b in 1:nboot
                xb = if surrogate isa SeasonalAnomalyShift
                    _sample_seasonal_anomaly(amodel, rng)
                elseif surrogate isa PhaseRandomize
                    _sample_phase_surrogate(pspec, rng)
                else
                    Float64.(generate_surrogate(surrogate, xf, rng))
                end
                null_walds[b] = _directional_eval(
                    xb, valid_t, mp_resid, stratum_ids, strata_idx, n_strata, C_full, Q_strata, l, τx, lag_use,
                ).wald
            end
        end
    end

    if isinf(obs.wald) && obs.wald > 0.0
        non_nan = Float64[v for v in null_walds if !isnan(v)]
        nv = length(non_nan)
        fin_null = Float64[v for v in non_nan if isfinite(v)]
        pval = nv > 0 ? (1 + count(==(Inf), non_nan)) / (nv + 1) : NaN
        smean = isempty(fin_null) ? NaN : mean(fin_null)
    else
        st = _summarize_surrogates(obs.wald, null_walds)
        pval = st.pval
        smean = st.smean
    end
    return DirectionalTEResult(
        obs.dir, sgn, obs.wald, obs.df, pval, smean, mean(mp), lag_use, h, neff, nboot,
    )
end

# -------------------------------------------------------------------------
# 6. Order-2 Spherical Score, Multiclass Brier Score & Arimoto Bridge
#    (`arte::score_discrete` & CLAIM-066–068)
# -------------------------------------------------------------------------
"""
    score_spherical(pmf::AbstractMatrix{<:Real}, targets::AbstractVector{<:Real},
                    support::AbstractVector{<:Real}) -> Vector{Float64}

Bounded proper spherical loss `1 - p(y) / ||p||_2 ∈ [0, 1]` for discrete PMF forecasts
(lower is better; exact port of `arte::score_discrete(..., score = "spherical")`).
Outcomes outside `support` receive probability `0` and loss `1.0`.
"""
function score_spherical(
    pmf::AbstractMatrix{<:Real},
    targets::AbstractVector{<:Real},
    support::AbstractVector{<:Real},
)
    p, s = _arimoto_validate_pmf(pmf)
    n, K = size(p)
    length(targets) == n || throw(DimensionMismatch("length(targets) must equal nrow(pmf)."))
    length(support) == K || throw(DimensionMismatch("length(support) must equal ncol(pmf)."))
    smap = Dict{Float64, Int}(Float64(support[j]) => j for j in 1:K)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        inv_s = 1.0 / s[i]
        sq = 0.0
        for j in 1:K
            pij = p[i, j] * inv_s
            sq += pij * pij
        end
        jhit = get(smap, Float64(targets[i]), 0)
        py = jhit > 0 ? p[i, jhit] * inv_s : 0.0
        out[i] = clamp(1.0 - py / sqrt(sq), 0.0, 1.0)
    end
    return out
end

"""
    score_brier_pmf(pmf::AbstractMatrix{<:Real}, targets::AbstractVector{<:Real},
                    support::AbstractVector{<:Real}) -> Vector{Float64}

Bounded proper half-multiclass Brier loss `(1 + ||p||_2^2 - 2 p(y)) / 2 ∈ [0, 1]` for
discrete PMF forecasts (exact port of `arte::score_discrete(..., score = "brier")`,
collapsing to the standard binary Brier score when `K = 2`).
"""
function score_brier_pmf(
    pmf::AbstractMatrix{<:Real},
    targets::AbstractVector{<:Real},
    support::AbstractVector{<:Real},
)
    p, s = _arimoto_validate_pmf(pmf)
    n, K = size(p)
    length(targets) == n || throw(DimensionMismatch("length(targets) must equal nrow(pmf)."))
    length(support) == K || throw(DimensionMismatch("length(support) must equal ncol(pmf)."))
    smap = Dict{Float64, Int}(Float64(support[j]) => j for j in 1:K)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        inv_s = 1.0 / s[i]
        sq = 0.0
        for j in 1:K
            pij = p[i, j] * inv_s
            sq += pij * pij
        end
        jhit = get(smap, Float64(targets[i]), 0)
        py = jhit > 0 ? p[i, jhit] * inv_s : 0.0
        out[i] = clamp(0.5 * (1.0 + sq - 2.0 * py), 0.0, 1.0)
    end
    return out
end

"""
    arimoto_spherical_bridge(reduced_pmf, full_pmf; weights=nothing, base=2.0) -> NamedTuple

Verify and evaluate the exact finite-population order-2 Arimoto decision-value identity
(`arte` CLAIM-066–067): with spherical Bayes risk `R(p) = 1 - E[||p||_2] = 1 - A`, the
Bayes-risk gain from adding the source equals
`A_full - A_reduced == A_reduced * expm1(T^A_{2, nats} / 2)`.
"""
function arimoto_spherical_bridge(
    reduced_pmf::AbstractMatrix{<:Real},
    full_pmf::AbstractMatrix{<:Real};
    weights=nothing,
    base::Real=2.0,
)
    size(reduced_pmf, 1) == size(full_pmf, 1) ||
        throw(DimensionMismatch("reduced_pmf and full_pmf must have equal row counts."))
    pr, sr = _arimoto_validate_pmf(reduced_pmf)
    pf, sf = _arimoto_validate_pmf(full_pmf)
    n = size(pr, 1)
    w = _arimoto_validate_weights(weights, n)
    wn = w ./ sum(w)

    a_red = 0.0
    a_full = 0.0
    @inbounds for i in 1:n
        inv_sr = 1.0 / sr[i]
        sq_r = 0.0
        for j in 1:size(pr, 2)
            v = pr[i, j] * inv_sr
            sq_r += v * v
        end
        a_red += wn[i] * sqrt(sq_r)

        inv_sf = 1.0 / sf[i]
        sq_f = 0.0
        for j in 1:size(pf, 2)
            v = pf[i, j] * inv_sf
            sq_f += v * v
        end
        a_full += wn[i] * sqrt(sq_f)
    end

    te2_nats = _arimoto_entropy_one_nats(pr, sr, w, 2.0) - _arimoto_entropy_one_nats(pf, sf, w, 2.0)
    te2_out = te2_nats / log(Float64(base))
    direct_gain = a_full - a_red
    bridge_gain = a_red * expm1(0.5 * te2_nats)
    return (
        arimoto_te_2 = te2_out,
        arimoto_te_2_nats = te2_nats,
        a_reduced = a_red,
        a_full = a_full,
        bayes_risk_reduced = 1.0 - a_red,
        bayes_risk_full = 1.0 - a_full,
        bayes_risk_gain = direct_gain,
        bridge_identity_gain = bridge_gain,
        abs_identity_error = abs(direct_gain - bridge_gain),
    )
end
