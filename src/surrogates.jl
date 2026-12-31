# Surrogate null-model generators for epidemiological & time-series inference

"""
    generate_surrogate(surr::AbstractSurrogate, x::AbstractVector, rng::AbstractRNG)

Generate a single null-hypothesis surrogate of `x`.
"""
function generate_surrogate(::IIDShuffle, x::AbstractVector{T}, rng::AbstractRNG) where {T}
    out = collect(x)
    shuffle!(rng, out)
    return out
end

function generate_surrogate(::ConditionalShuffle, x::AbstractVector, rng::AbstractRNG)
    throw(ArgumentError(
        "ConditionalShuffle requires aligned conditioning states (Y_past[, Z_past]); " *
        "pass `surrogate=ConditionalShuffle()` to `renyi_te`, `conditional_renyi_te`, or `dewaved_renyi_te`."
    ))
end

function generate_surrogate(surr::CircularShift, x::AbstractVector{T}, rng::AbstractRNG) where {T}
    Base.require_one_based_indexing(x)
    n = length(x)
    lo = surr.min_shift
    hi = n - surr.min_shift
    hi > lo || throw(ArgumentError(
        "CircularShift(min_shift=$lo) has fewer than 2 distinct shifts for series length n=$n " *
        "(requires n >= $(2 * lo + 2)); reduce min_shift or supply a longer series."
    ))
    shift = rand(rng, lo:hi)
    return circshift(x, shift)
end

function generate_surrogate(surr::SeasonalShift, x::AbstractVector{T}, rng::AbstractRNG) where {T}
    Base.require_one_based_indexing(x)
    n = length(x)
    P = surr.period
    n_periods = n ÷ P
    n_periods < 2 && throw(ArgumentError(
        "SeasonalShift(period=$P) requires at least 2 complete periods (length(x) = $n)."
    ))
    nfull = n_periods * P
    mp = min(surr.min_periods, max(1, n_periods ÷ 2))
    hi = max(mp, n_periods - mp)
    k_shift = rand(rng, mp:hi)
    out = collect(x)
    out[1:nfull] .= circshift(view(x, 1:nfull), k_shift * P)
    return out
end

# Precomputed seasonal anomaly decomposition matching `arte:::surrogate_source(..., "anomaly")`
struct _SeasonalAnomalyModel
    mu::Vector{Float64}
    sd::Vector{Float64}
    anomaly::Vector{Float64}
    min_shift::Int
end

function _fit_seasonal_anomaly(x::AbstractVector, period::Int, min_shift::Int)
    Base.require_one_based_indexing(x)
    n = length(x)
    n >= 2 * period || throw(ArgumentError(
        "SeasonalAnomalyShift(period=$period) requires at least 2 complete periods (got length $n)."
    ))
    n - min_shift > min_shift || throw(ArgumentError(
        "SeasonalAnomalyShift(min_shift=$min_shift) has fewer than 2 distinct shifts for length n=$n " *
        "(requires n >= $(2 * min_shift + 2))."
    ))
    xf = Float64[(ismissing(v) || !isfinite(Float64(v))) ? NaN : Float64(v) for v in x]
    mu = Vector{Float64}(undef, n)
    sd = Vector{Float64}(undef, n)
    # O(n) single-pass seasonal grouping
    for s in 1:period
        idxs = s:period:n
        vals = Float64[xf[t] for t in idxs if isfinite(xf[t])]
        m = isempty(vals) ? NaN : mean(vals)
        v = length(vals) > 1 ? std(vals) : 0.0
        sv = (isfinite(v) && v > 0.0) ? v : 0.0
        for t in idxs
            mu[t] = m
            sd[t] = sv
        end
    end
    anom = Vector{Float64}(undef, n)
    @inbounds for t in 1:n
        if isfinite(xf[t]) && isfinite(mu[t])
            anom[t] = sd[t] > 0.0 ? (xf[t] - mu[t]) / sd[t] : 0.0
        else
            anom[t] = NaN
        end
    end
    return _SeasonalAnomalyModel(mu, sd, anom, min_shift)
end

# Deterministic index-map application (1-based `idx[t]` matches R `mu + s * anomaly[idx]`)
function _apply_seasonal_anomaly_index(model::_SeasonalAnomalyModel, idx::AbstractVector{Int})
    n = length(model.mu)
    out = Vector{Float64}(undef, n)
    @inbounds for t in 1:n
        a = model.anomaly[idx[t]]
        out[t] = (isfinite(a) && isfinite(model.mu[t])) ? (model.mu[t] + model.sd[t] * a) : NaN
    end
    return out
end

function _sample_seasonal_anomaly(model::_SeasonalAnomalyModel, rng::AbstractRNG)
    n = length(model.mu)
    lo = model.min_shift
    hi = n - model.min_shift
    shift = rand(rng, lo:hi)
    out = Vector{Float64}(undef, n)
    @inbounds for t in 1:n
        src = mod1(t + shift, n)
        a = model.anomaly[src]
        out[t] = (isfinite(a) && isfinite(model.mu[t])) ? (model.mu[t] + model.sd[t] * a) : NaN
    end
    return out
end

function generate_surrogate(surr::SeasonalAnomalyShift, x::AbstractVector, rng::AbstractRNG)
    model = _fit_seasonal_anomaly(x, surr.period, surr.min_shift)
    return _sample_seasonal_anomaly(model, rng)
end

function generate_surrogate(surr::BlockShuffle, x::AbstractVector{T}, rng::AbstractRNG) where {T}
    Base.require_one_based_indexing(x)
    n = length(x)
    b = surr.block_len
    nfull = n ÷ b
    if nfull < 2
        throw(ArgumentError(
            "BlockShuffle(block_len=$b) requires at least 2 complete blocks (length(x) = $n)."
        ))
    end
    perm = randperm(rng, nfull)
    out = collect(x)
    @inbounds for (dst_blk, src_blk) in enumerate(perm)
        d0 = (dst_blk - 1) * b
        s0 = (src_blk - 1) * b
        for j in 1:b
            out[d0 + j] = x[s0 + j]
        end
    end
    # Trailing partial block (nfull*b+1):n stays fixed in place to preserve calendar alignment
    return out
end

# Precomputed empirical Markov transition table for fast repeated bootstrap draws
struct _MarkovModel
    order::Int
    valid_states::Vector{Int}
    starts::Vector{Vector{Int}}
    transitions::Dict{Vector{Int}, Vector{Int}}
    missing_mask::BitVector
end

function _fit_markov_model(sx::Vector{Int}, order::Int)
    n = length(sx)
    missing_mask = BitVector(v <= 0 for v in sx)
    valid_states = Int[v for v in sx if v > 0]
    starts = Vector{Vector{Int}}()
    transitions = Dict{Vector{Int}, Vector{Int}}()
    if n <= order || isempty(valid_states)
        return _MarkovModel(order, valid_states, starts, transitions, missing_mask)
    end
    for i in 1:(n - order)
        ctx = sx[i:(i + order - 1)]
        nxt = sx[i + order]
        if all(>(0), ctx)
            push!(starts, ctx)
            if nxt > 0
                vec = get!(transitions, ctx, Int[])
                push!(vec, nxt)
            end
        end
    end
    return _MarkovModel(order, valid_states, starts, transitions, missing_mask)
end

function _sample_markov(model::_MarkovModel, n::Int, rng::AbstractRNG)
    out = zeros(Int, n)
    isempty(model.valid_states) && return out
    if isempty(model.starts) || n <= model.order
        for i in 1:n
            out[i] = rand(rng, model.valid_states)
        end
    else
        init = rand(rng, model.starts)
        out[1:model.order] .= init
        m = model.order
        ctx = Vector{Int}(undef, m)
        @inbounds for i in (m + 1):n
            for j in 1:m
                ctx[j] = out[i - m - 1 + j]
            end
            candidates = get(model.transitions, ctx, nothing)
            if candidates === nothing || isempty(candidates)
                out[i] = rand(rng, model.valid_states)
            else
                out[i] = rand(rng, candidates)
            end
        end
    end
    # Preserve the observed missing-state mask so surrogate n_eff matches observed n_eff
    if length(model.missing_mask) == n
        @inbounds for i in 1:n
            if model.missing_mask[i]
                out[i] = 0
            end
        end
    end
    return out
end

function generate_surrogate(surr::MarkovBlockBootstrap, sx::AbstractVector{Int}, rng::AbstractRNG)
    model = _fit_markov_model(collect(Int, sx), surr.order)
    return _sample_markov(model, length(sx), rng)
end

function generate_surrogate(::MarkovBlockBootstrap, x::AbstractVector{<:AbstractFloat}, ::AbstractRNG)
    throw(ArgumentError(
        "MarkovBlockBootstrap operates on discrete integer states, not continuous floating-point series. " *
        "Use CircularShift, SeasonalShift, BlockShuffle, or PhaseRandomize for continuous estimators."
    ))
end

# Precomputed DFT amplitudes for fast repeated Fourier phase randomization (O(N^2) once)
struct _PhaseSpectrum
    n::Int
    finite_idx::Vector{Int}
    μ::Float64
    re0::Float64
    amps::Vector{Float64}    # length nhalf (k = 1..nhalf)
    nyquist_re::Float64
    is_even::Bool
    orig::Vector{Float64}
end

function _fit_phase_spectrum(x::AbstractVector{<:Real})
    xf = Float64.(x)
    n = length(xf)
    finite_idx = findall(isfinite, xf)
    m = length(finite_idx)
    if m < 4
        return _PhaseSpectrum(n, finite_idx, 0.0, 0.0, Float64[], 0.0, false, xf)
    end
    y = xf[finite_idx]
    μ = mean(y)
    yc = y .- μ
    nhalf = m ÷ 2
    two_pi_over_m = 2.0 * π / m

    re0 = sum(yc)
    amps = Vector{Float64}(undef, nhalf)
    nyq = 0.0
    @inbounds for k in 1:nhalf
        wk = two_pi_over_m * k
        sr = 0.0
        si = 0.0
        for t in 0:(m - 1)
            s, c = sincos(wk * t)
            yt = yc[t + 1]
            sr += yt * c
            si -= yt * s
        end
        if iseven(m) && k == nhalf
            nyq = sr
            amps[k] = abs(sr)
        else
            amps[k] = hypot(sr, si)
        end
    end
    return _PhaseSpectrum(n, finite_idx, μ, re0, amps, nyq, iseven(m), xf)
end

function _sample_phase_surrogate(spec::_PhaseSpectrum, rng::AbstractRNG)
    m = length(spec.finite_idx)
    m < 4 && return copy(spec.orig)
    nhalf = length(spec.amps)
    two_pi_over_m = 2.0 * π / m

    re = Vector{Float64}(undef, nhalf)
    im = Vector{Float64}(undef, nhalf)
    @inbounds for k in 1:nhalf
        if spec.is_even && k == nhalf
            re[k] = spec.nyquist_re
            im[k] = 0.0
        else
            phi = 2.0 * π * rand(rng)
            s, c = sincos(phi)
            a = spec.amps[k]
            re[k] = a * c
            im[k] = a * s
        end
    end

    ys = Vector{Float64}(undef, m)
    @inbounds for t in 0:(m - 1)
        val = spec.re0
        for k in 1:nhalf
            s, c = sincos(two_pi_over_m * k * t)
            term = re[k] * c - im[k] * s
            if spec.is_even && k == nhalf
                val += term
            else
                val += 2.0 * term
            end
        end
        ys[t + 1] = val / m + spec.μ
    end

    out = copy(spec.orig)
    out[spec.finite_idx] .= ys
    return out
end

function generate_surrogate(::PhaseRandomize, x::AbstractVector{<:Real}, rng::AbstractRNG)
    spec = _fit_phase_spectrum(x)
    return _sample_phase_surrogate(spec, rng)
end
