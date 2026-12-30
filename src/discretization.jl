# Discretization encoders for continuous, skewed, zero-inflated, and symbolic time series

@inline _is_valid_real(v) = !(v === missing) && isfinite(Float64(v))

"""
    fit_edges(enc::QuantileBins, x::AbstractVector) -> Vector{Float64}
    fit_edges(enc::UniformBins, x::AbstractVector) -> Vector{Float64}
    fit_edges(enc::HurdleBins, x::AbstractVector) -> Vector{Float64}

Compute interior bin cutpoints strictly from finite, non-missing values of `x`.
"""
function fit_edges(enc::QuantileBins, x::AbstractVector{<:Union{Missing, Real}})
    vals = Float64[Float64(v) for v in x if _is_valid_real(v)]
    isempty(vals) && return Float64[]
    edges = quantile(vals, enc.probs)
    return unique(edges)
end

function fit_edges(enc::UniformBins, x::AbstractVector{<:Union{Missing, Real}})
    vals = Float64[Float64(v) for v in x if _is_valid_real(v)]
    isempty(vals) && return Float64[]
    lo, hi = extrema(vals)
    lo == hi && return Float64[]
    step = (hi - lo) / enc.nbins
    return [lo + i * step for i in 1:(enc.nbins - 1)]
end

function fit_edges(enc::HurdleBins, x::AbstractVector{<:Union{Missing, Real}})
    pos = Float64[Float64(v) for v in x if _is_valid_real(v) && Float64(v) > enc.threshold]
    if isempty(pos) || enc.npos == 1
        return [enc.threshold]
    end
    probs = [i / enc.npos for i in 1:(enc.npos - 1)]
    qedges = unique(quantile(pos, probs))
    edges = Float64[enc.threshold]
    for e in qedges
        if e > enc.threshold
            push!(edges, e)
        end
    end
    return edges
end

"""
    apply_edges(edges::AbstractVector{<:Real}, x::AbstractVector) -> Vector{Int}

Map finite, non-missing values of `x` to integer states `1:(length(edges) + 1)` using `<=`
cutpoints. Requires `edges` to be finite and non-decreasing. Missing or non-finite values
map to `0` (treated as missing by the transfer entropy aligner).
"""
function apply_edges(edges::AbstractVector{<:Real}, x::AbstractVector{<:Union{Missing, Real}})
    Base.require_one_based_indexing(edges, x)
    m = length(edges)
    ef = Vector{Float64}(undef, m)
    @inbounds for j in 1:m
        ej = Float64(edges[j])
        isfinite(ej) || throw(ArgumentError("edges must contain only finite values."))
        if j > 1 && ej < ef[j - 1]
            throw(ArgumentError("edges must be sorted in non-decreasing order."))
        end
        ef[j] = ej
    end

    n = length(x)
    out = Vector{Int}(undef, n)
    @inbounds for i in 1:n
        xi = x[i]
        if !_is_valid_real(xi)
            out[i] = 0
        else
            v = Float64(xi)
            s = 1
            while s <= m && v > ef[s]
                s += 1
            end
            out[i] = s
        end
    end
    return out
end

function encode(enc::QuantileBins, x::AbstractVector{<:Union{Missing, Real}})
    edges = fit_edges(enc, x)
    return apply_edges(edges, x)
end

function encode(enc::UniformBins, x::AbstractVector{<:Union{Missing, Real}})
    edges = fit_edges(enc, x)
    return apply_edges(edges, x)
end

function encode(enc::HurdleBins, x::AbstractVector{<:Union{Missing, Real}})
    edges = fit_edges(enc, x)
    return apply_edges(edges, x)
end

function encode(::PreEncoded, x::AbstractVector{<:Union{Missing, Real}})
    Base.require_one_based_indexing(x)
    out = Vector{Int}(undef, length(x))
    @inbounds for i in eachindex(x)
        xi = x[i]
        if !_is_valid_real(xi)
            out[i] = 0
        else
            vf = Float64(xi)
            isinteger(vf) || throw(ArgumentError("PreEncoded expects integer state values (got $xi at index $i)."))
            iv = Int(vf)
            out[i] = iv > 0 ? iv : 0
        end
    end
    return out
end

# Lehmer rank in 1:m! for an ordinal pattern of length m (ties broken by index order)
function _ordinal_rank(vals::AbstractVector{Float64})
    m = length(vals)
    p = sortperm(vals)
    rank = 0
    fact = 1
    for i in 2:m
        fact *= i
    end
    used = falses(m)
    @inbounds for i in 1:m
        fact ÷= (m - i + 1)
        smaller = 0
        pi = p[i]
        for j in 1:(pi - 1)
            smaller += !used[j]
        end
        rank += smaller * fact
        used[pi] = true
    end
    return rank + 1
end

function encode(enc::OrdinalPattern, x::AbstractVector{<:Union{Missing, Real}})
    Base.require_one_based_indexing(x)
    n = length(x)
    out = zeros(Int, n)
    span = (enc.m - 1) * enc.τ
    buf = Vector{Float64}(undef, enc.m)
    @inbounds for t in (span + 1):n
        ok = true
        for j in 1:enc.m
            xi = x[t - (enc.m - j) * enc.τ]
            if !_is_valid_real(xi)
                ok = false
                break
            end
            buf[j] = Float64(xi)
        end
        if ok
            out[t] = _ordinal_rank(buf)
        end
    end
    return out
end
