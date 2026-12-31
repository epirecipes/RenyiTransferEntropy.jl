# Multi-order (q), multi-lag (h), pairwise network, and high-dimensional predictor screening

"""
    scan_q(x, y; qs=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0], kwargs...) -> Vector{TEResult}

Evaluate Rényi Transfer Entropy across a spectrum of orders `qs`.
"""
function scan_q(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    qs::AbstractVector{<:Real}=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
    kwargs...,
)
    return [renyi_te(x, y; q=Float64(q), kwargs...) for q in qs]
end

"""
    scan_lag(x, y; hs=1:12, kwargs...) -> Vector{TEResult}

Evaluate Rényi Transfer Entropy across forecast horizons `hs` (`Y[t + h]` given `Y[t - target_lag]`).
"""
function scan_lag(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    hs::AbstractVector{Int}=1:12,
    kwargs...,
)
    return [renyi_te(x, y; h=h, kwargs...) for h in hs]
end

"""
    scan_qh(x, y; qs=[0.5, 1.0, 1.5, 2.0], hs=1:10, kwargs...) -> QHProfile

Compute the 2D Rényi Transfer Entropy surface over orders `qs` and horizons `hs`.
"""
function scan_qh(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    qs::AbstractVector{<:Real}=[0.5, 1.0, 1.5, 2.0],
    hs::AbstractVector{Int}=1:10,
    kwargs...,
)
    qf = Float64.(qs)
    hv = collect(Int, hs)
    nq, nh = length(qf), length(hv)
    te_m = Matrix{Float64}(undef, nq, nh)
    eff_m = Matrix{Float64}(undef, nq, nh)
    z_m = Matrix{Float64}(undef, nq, nh)
    p_m = Matrix{Float64}(undef, nq, nh)

    for (iq, q) in enumerate(qf), (ih, h) in enumerate(hv)
        r = renyi_te(x, y; q=q, h=h, kwargs...)
        te_m[iq, ih] = r.te
        eff_m[iq, ih] = r.effective_te
        z_m[iq, ih] = r.zscore
        p_m[iq, ih] = r.pvalue
    end
    return QHProfile(qf, hv, te_m, eff_m, z_m, p_m)
end

"""
    pairwise_te_matrix(X::AbstractMatrix{<:Real}; names=nothing, q=1.0, h=1, kwargs...) -> PairwiseTEResult

Compute directed pairwise Rényi Transfer Entropy `X[:, i] -> X[:, j]` for all `i != j`.
"""
function pairwise_te_matrix(
    X::AbstractMatrix{<:Real};
    names::Union{Nothing, AbstractVector{<:AbstractString}}=nothing,
    q::Real=1.0,
    h::Int=1,
    kwargs...,
)
    p = size(X, 2)
    if names !== nothing && length(names) != p
        throw(DimensionMismatch("Length of names ($(length(names))) must match number of columns ($p)."))
    end
    lbls = names === nothing ? ["V$i" for i in 1:p] : String.(names)
    te_m = zeros(Float64, p, p)
    eff_m = zeros(Float64, p, p)
    z_m = zeros(Float64, p, p)
    p_m = ones(Float64, p, p)

    for i in 1:p, j in 1:p
        i == j && continue
        r = renyi_te(view(X, :, i), view(X, :, j); q=q, h=h, bidirectional=false, kwargs...)
        te_m[i, j] = r.te
        eff_m[i, j] = r.effective_te
        z_m[i, j] = r.zscore
        p_m[i, j] = r.pvalue
    end
    net_m = eff_m .- eff_m'
    return PairwiseTEResult(lbls, Float64(q), h, te_m, eff_m, net_m, z_m, p_m)
end

function _lagged_pearson(x::AbstractVector{<:Real}, y::AbstractVector{<:Real}, h::Int)
    n = length(y)
    (h < 1 || n <= h + 2) && return NaN
    xv = Float64[]
    yv = Float64[]
    @inbounds for t in 1:(n - h)
        a, b = Float64(x[t]), Float64(y[t + h])
        if isfinite(a) && isfinite(b)
            push!(xv, a)
            push!(yv, b)
        end
    end
    length(xv) < 3 && return NaN
    sx, sy = std(xv), std(yv)
    (sx <= 1e-12 || sy <= 1e-12) && return NaN
    return cor(xv, yv)
end

"""
    screen_predictors(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
                      names=nothing, q=1.0, h=1, target_lag=0,
                      bidirectional=false, sort_by=:effective_te, kwargs...) -> Vector{ScreeningRow}

Screen candidate predictors (columns of `X`) for directed forecast-aligned Rényi TE to `y`.
"""
function screen_predictors(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    names::Union{Nothing, AbstractVector{<:AbstractString}}=nothing,
    q::Real=1.0,
    h::Int=1,
    target_lag::Int=0,
    bidirectional::Bool=false,
    sort_by::Symbol=:effective_te,
    kwargs...,
)
    size(X, 1) == length(y) || throw(DimensionMismatch("Number of rows in X ($(size(X, 1))) must match length(y) ($(length(y)))."))
    p = size(X, 2)
    if names !== nothing && length(names) != p
        throw(DimensionMismatch("Length of names ($(length(names))) must match number of columns ($p)."))
    end
    lbls = names === nothing ? ["X$j" for j in 1:p] : String.(names)
    rows = Vector{ScreeningRow}(undef, p)

    for j in 1:p
        xj = view(X, :, j)
        r = renyi_te(xj, y; q=q, h=h, target_lag=target_lag, bidirectional=bidirectional, kwargs...)
        pr = _lagged_pearson(xj, y, h)
        rows[j] = ScreeningRow(
            lbls[j], j, Float64(q), h,
            r.te, r.effective_te, r.zscore, r.pvalue,
            pr, r.reverse_effective_te, r.net_effective_te, r.n_eff
        )
    end

    if sort_by == :effective_te
        sort!(rows; by=r -> isfinite(r.effective_te) ? r.effective_te : -Inf, rev=true)
    elseif sort_by == :zscore
        sort!(rows; by=r -> isfinite(r.zscore) ? r.zscore : -Inf, rev=true)
    elseif sort_by == :te
        sort!(rows; by=r -> isfinite(r.te) ? r.te : -Inf, rev=true)
    elseif sort_by == :abs_pearson
        sort!(rows; by=r -> isfinite(r.pearson_r) ? abs(r.pearson_r) : -Inf, rev=true)
    else
        throw(ArgumentError("Unknown sort_by=$sort_by"))
    end
    return rows
end

"""
    adjust_pvalues(pvals::AbstractVector{<:Real}; method::Symbol=:bh) -> Vector{Float64}
    adjust_pvalues(P::AbstractMatrix{<:Real}; method::Symbol=:bh,
                   ignore_diagonal::Bool=true) -> Matrix{Float64}

Adjust a vector or pairwise matrix of p-values for multiple testing using Benjamini–Hochberg
FDR (`:bh`, default), Benjamini–Yekutieli FDR (`:by`), or Holm step-down FWER (`:holm`).
Non-finite entries (`NaN`) are preserved in place and excluded from the family size `m`.
For square matrices, `ignore_diagonal = true` (default) sets diagonal entries to `NaN` and
adjusts only the finite off-diagonal pairs.
"""
function adjust_pvalues(pvals::AbstractVector{<:Real}; method::Symbol=:bh)
    method in (:bh, :by, :holm) ||
        throw(ArgumentError("Unknown p-value adjustment method=$(repr(method)); expected :bh, :by, or :holm."))
    n = length(pvals)
    out = fill(NaN, n)
    idx = Int[]
    vals = Float64[]
    @inbounds for i in 1:n
        v = Float64(pvals[i])
        if isfinite(v)
            (0.0 <= v <= 1.0) ||
                throw(ArgumentError("All finite p-values must lie in [0, 1] (got $v at index $i)."))
            push!(idx, i)
            push!(vals, v)
        end
    end
    isempty(vals) && return out
    adj = if method == :bh
        _adjust_bh(vals)
    elseif method == :by
        _adjust_by(vals)
    else
        _adjust_holm(vals)
    end
    @inbounds for (k, i) in enumerate(idx)
        out[i] = adj[k]
    end
    return out
end

function adjust_pvalues(P::AbstractMatrix{<:Real}; method::Symbol=:bh, ignore_diagonal::Bool=true)
    method in (:bh, :by, :holm) ||
        throw(ArgumentError("Unknown p-value adjustment method=$(repr(method)); expected :bh, :by, or :holm."))
    nr, nc = size(P)
    skip_diag = ignore_diagonal && (nr == nc)
    out = fill(NaN, nr, nc)
    coords = Tuple{Int, Int}[]
    vals = Float64[]
    @inbounds for j in 1:nc, i in 1:nr
        (skip_diag && i == j) && continue
        v = Float64(P[i, j])
        if isfinite(v)
            (0.0 <= v <= 1.0) ||
                throw(ArgumentError("All finite p-values must lie in [0, 1] (got $v at ($i, $j))."))
            push!(coords, (i, j))
            push!(vals, v)
        end
    end
    isempty(vals) && return out
    adj = if method == :bh
        _adjust_bh(vals)
    elseif method == :by
        _adjust_by(vals)
    else
        _adjust_holm(vals)
    end
    @inbounds for (k, (i, j)) in enumerate(coords)
        out[i, j] = adj[k]
    end
    return out
end
