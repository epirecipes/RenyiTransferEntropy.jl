# Epidemiological and time-series preprocessing utilities (strictly causal where needed)

"""
    growth_rate(x::AbstractVector{<:Real}; pseudocount::Real=1.0) -> Vector{Float64}

Compute empirical log-growth rate `r[t] = log((x[t] + c) / (x[t-1] + c))` (with `r[1] = NaN`
so index `t` stays aligned with the input series without look-ahead leakage).
"""
function growth_rate(x::AbstractVector{<:Real}; pseudocount::Real=1.0)
    Base.require_one_based_indexing(x)
    n = length(x)
    out = fill(NaN, n)
    c = Float64(pseudocount)
    @inbounds for t in 2:n
        a, b = Float64(x[t - 1]), Float64(x[t])
        if isfinite(a) && isfinite(b) && (a + c > 0) && (b + c > 0)
            out[t] = log((b + c) / (a + c))
        end
    end
    return out
end

"""
    log1p_diff(x::AbstractVector{<:Real}) -> Vector{Float64}

First difference of `log1p(max(x, 0))`, aligned so index `t` uses only `t` and `t-1`.
"""
log1p_diff(x::AbstractVector{<:Real}) = growth_rate(max.(Float64.(x), 0.0); pseudocount=1.0)

"""
    seasonal_anomaly(x::AbstractVector{<:Real}; period::Real=52.0, harmonics::Int=2) -> Vector{Float64}

Remove sinusoidal seasonal cycle of period `period` (with `harmonics` Fourier pairs) via OLS.
Note: this is a batch procedure over `x`; for forecasting backtests, fit strictly on the training slice.
"""
function seasonal_anomaly(x::AbstractVector{<:Real}; period::Real=52.0, harmonics::Int=2)
    Base.require_one_based_indexing(x)
    pf = Float64(period)
    (isfinite(pf) && pf > 0.0) || throw(ArgumentError("period must be finite and > 0 (got $period)."))
    harmonics >= 1 || throw(ArgumentError("harmonics must be >= 1 (got $harmonics)."))

    n = length(x)
    xf = Float64.(x)
    idx = findall(isfinite, xf)
    p = 1 + 2 * harmonics
    length(idx) <= p && return copy(xf)

    X = ones(Float64, length(idx), p)
    for (row, t) in enumerate(idx)
        for j in 1:harmonics
            ω = 2.0 * π * j * t / pf
            X[row, 2j] = sin(ω)
            X[row, 2j + 1] = cos(ω)
        end
    end
    β = X \ xf[idx]
    out = fill(NaN, n)
    out[idx] .= xf[idx] .- X * β
    return out
end

"""
    harmonic_phase(n::Int; period::Real=52.0, nbins::Int=4) -> Vector{Int}

Discretize periodic calendar phase `t mod period` into `1:nbins` equal-width seasonal bins for
use as a conditioning variable `z` in `conditional_renyi_te`.
"""
function harmonic_phase(n::Int; period::Real=52.0, nbins::Int=4)
    n >= 0 || throw(ArgumentError("n must be >= 0 (got $n)."))
    P = Float64(period)
    (isfinite(P) && P > 0.0) || throw(ArgumentError("period must be finite and > 0 (got $period)."))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)."))

    out = Vector{Int}(undef, n)
    @inbounds for t in 1:n
        frac = mod(Float64(t - 1), P) / P
        b = floor(Int, frac * nbins) + 1
        out[t] = clamp(b, 1, nbins)
    end
    return out
end

"""
    rolling_mean(x::AbstractVector{<:Real}, w::Int) -> Vector{Float64}

Strictly backward-looking (causal) rolling mean of window `w >= 1` at each index `t` in `O(n)` time.
"""
function rolling_mean(x::AbstractVector{<:Real}, w::Int)
    Base.require_one_based_indexing(x)
    w >= 1 || throw(ArgumentError("Window size w must be >= 1 (got $w)."))
    n = length(x)
    out = fill(NaN, n)
    s = 0.0
    cnt = 0
    @inbounds for t in 1:n
        v_in = Float64(x[t])
        if isfinite(v_in)
            s += v_in
            cnt += 1
        end
        if t > w
            v_out = Float64(x[t - w])
            if isfinite(v_out)
                s -= v_out
                cnt -= 1
            end
        end
        if cnt > 0
            out[t] = s / cnt
        end
    end
    return out
end

"""
    rolling_std(x::AbstractVector{<:Real}, w::Int) -> Vector{Float64}

Strictly backward-looking (causal) rolling sample standard deviation of window `w >= 2`.
"""
function rolling_std(x::AbstractVector{<:Real}, w::Int)
    Base.require_one_based_indexing(x)
    w >= 1 || throw(ArgumentError("Window size w must be >= 1 (got $w)."))
    n = length(x)
    out = fill(NaN, n)
    w < 2 && return out
    @inbounds for t in 1:n
        lo = max(1, t - w + 1)
        # Two-pass numerically stable window variance (zero heap allocation)
        s = 0.0
        cnt = 0
        for j in lo:t
            v = Float64(x[j])
            if isfinite(v)
                s += v
                cnt += 1
            end
        end
        if cnt >= 2
            m = s / cnt
            ss = 0.0
            for j in lo:t
                v = Float64(x[j])
                if isfinite(v)
                    d = v - m
                    ss += d * d
                end
            end
            out[t] = sqrt(ss / (cnt - 1))
        end
    end
    return out
end

"""
    causal_ffill_impute(x::AbstractVector{<:Real}; fallback::Real=0.0) -> Vector{Float64}

Strictly causal forward-fill imputation (never looks into future time points).
Leading missing values prior to the first finite observation are filled with `fallback`.
"""
function causal_ffill_impute(x::AbstractVector{<:Real}; fallback::Real=0.0)
    Base.require_one_based_indexing(x)
    n = length(x)
    out = Vector{Float64}(undef, n)
    last_val = Float64(fallback)
    @inbounds for t in 1:n
        v = Float64(x[t])
        if isfinite(v)
            last_val = v
            out[t] = v
        else
            out[t] = last_val
        end
    end
    return out
end

"""
    zscore_fit_transform(X_train::AbstractMatrix{<:Real}, X_test::AbstractMatrix{<:Real})

Standardize columns using means and standard deviations computed strictly on `X_train`.
Requires matching column counts and finite values; zero-variance columns are left centered at `0`.
"""
function zscore_fit_transform(X_train::AbstractMatrix{<:Real}, X_test::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(X_train, X_test)
    p = size(X_train, 2)
    size(X_test, 2) == p ||
        throw(DimensionMismatch("X_train has $p columns, but X_test has $(size(X_test, 2))."))
    size(X_train, 1) >= 1 || throw(ArgumentError("X_train must have at least 1 row."))

    μ = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Ztr = Matrix{Float64}(undef, size(X_train))
    Zte = Matrix{Float64}(undef, size(X_test))
    for j in 1:p
        col = Float64.(view(X_train, :, j))
        all(isfinite, col) || throw(ArgumentError("X_train contains non-finite values in column $j."))
        m = mean(col)
        s = size(X_train, 1) > 1 ? std(col) : 0.0
        μ[j] = m
        σ[j] = s > 1e-12 ? s : 1.0
        Ztr[:, j] .= (col .- m) ./ σ[j]
        Zte[:, j] .= (Float64.(view(X_test, :, j)) .- m) ./ σ[j]
    end
    return Ztr, Zte, μ, σ
end

"""
    _norminvcdf_acklam(p::Float64) -> Float64

Accurate rational approximation (Acklam) to the standard normal inverse CDF Φ⁻¹(p).
"""
function _norminvcdf_acklam(p::Float64)
    p = clamp(p, 1e-12, 1.0 - 1e-12)
    a = (-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00)
    b = (-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00)
    d = ( 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00)
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow
        q = sqrt(-2.0 * log(p))
        return (((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) /
               ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1.0)
    elseif p <= phigh
        q = p - 0.5
        r = q * q
        return (((((a[1]*r + a[2])*r + a[3])*r + a[4])*r + a[5])*r + a[6]) * q /
               (((((b[1]*r + b[2])*r + b[3])*r + b[4])*r + b[5])*r + 1.0)
    else
        q = sqrt(-2.0 * log(1.0 - p))
        return -(((((c[1]*q + c[2])*q + c[3])*q + c[4])*q + c[5])*q + c[6]) /
                ((((d[1]*q + d[2])*q + d[3])*q + d[4])*q + 1.0)
    end
end

"""
    rank_normal_scores(x::AbstractVector{<:Real}) -> Vector{Float64}

Transform finite observations to standard normal scores via mid-ranks `Φ⁻¹(rank / (n + 1))`,
preserving `NaN` positions. Used for nonparametric Gaussian-copula conditional transfer entropy.
"""
function rank_normal_scores(x::AbstractVector{<:Real})
    Base.require_one_based_indexing(x)
    n = length(x)
    out = fill(NaN, n)
    idx = findall(v -> isfinite(Float64(v)), x)
    m = length(idx)
    m == 0 && return out
    vals = Float64[Float64(x[i]) for i in idx]
    ord = sortperm(vals)
    i = 1
    while i <= m
        j = i
        while j < m && vals[ord[j + 1]] == vals[ord[i]]
            j += 1
        end
        avg_r = 0.5 * (i + j)
        zval = _norminvcdf_acklam(avg_r / (m + 1.0))
        for k in i:j
            out[idx[ord[k]]] = zval
        end
        i = j + 1
    end
    return out
end

"""
    dewaved_series(x, macro_wave; mode=:log_share, smooth_window=1, cx=0.25, cz=1.0, causal_expanding=false) -> Vector{Float64}

Transform `x` relative to a shared macro wave `macro_wave` prior to 3D discretization.

Modes:
- `:log_share`: `log((max(rolling_mean(x, w), 0) + cx) / (max(rolling_mean(z, w), 0) + cz))`.
- `:residual`: OLS residual of `x` on `[1, z]` (or strictly one-step-ahead Welford-stable
  expanding causal OLS when `causal_expanding=true`, emitting `NaN` during the first 5 warmup points).
- `:ratio`: `(max(rolling_mean(x, w), 0) + cx) / (max(rolling_mean(z, w), 0) + cz)`.
"""
function dewaved_series(
    x::AbstractVector{<:Real},
    macro_wave::AbstractVector{<:Real};
    mode::Symbol=:log_share,
    smooth_window::Int=1,
    cx::Real=0.25,
    cz::Real=1.0,
    causal_expanding::Bool=false,
)
    Base.require_one_based_indexing(x, macro_wave)
    smooth_window >= 1 || throw(ArgumentError("smooth_window must be >= 1 (got $smooth_window)."))
    n = length(x)
    length(macro_wave) == n || throw(DimensionMismatch("x and macro_wave must have equal length."))
    if mode == :log_share || mode == :ratio
        xw = smooth_window > 1 ? rolling_mean(x, smooth_window) : Float64.(x)
        zw = smooth_window > 1 ? rolling_mean(macro_wave, smooth_window) : Float64.(macro_wave)
        cxf, czf = Float64(cx), Float64(cz)
        (cxf > 0.0 && czf > 0.0) || throw(ArgumentError("Pseudocounts cx and cz must be strictly positive."))
        out = fill(NaN, n)
        @inbounds for t in 1:n
            if isfinite(xw[t]) && isfinite(zw[t])
                num = max(xw[t], 0.0) + cxf
                den = max(zw[t], 0.0) + czf
                out[t] = mode == :log_share ? log(num / den) : (num / den)
            end
        end
        return out
    elseif mode == :residual
        xf = Float64.(x)
        zf = smooth_window > 1 ? rolling_mean(macro_wave, smooth_window) : Float64.(macro_wave)
        out = fill(NaN, n)
        if !causal_expanding
            idx = [t for t in 1:n if isfinite(xf[t]) && isfinite(zf[t])]
            length(idx) < 4 && return out
            mx = mean(xf[idx]); mz = mean(zf[idx])
            szz = sum((zf[t] - mz)^2 for t in idx)
            sxz = sum((xf[t] - mx) * (zf[t] - mz) for t in idx)
            β = szz > 1e-12 ? sxz / szz : 0.0
            α = mx - β * mz
            for t in idx
                out[t] = xf[t] - (α + β * zf[t])
            end
        else
            # Strictly one-step-ahead Welford-stable expanding OLS residualization
            # Uses parameters fitted strictly through t-1, emitting NaN for warmup (cnt < 5)
            cnt = 0
            mx = 0.0
            mz = 0.0
            m_zz = 0.0
            m_xz = 0.0
            @inbounds for t in 1:n
                xt = xf[t]
                zt = zf[t]
                if isfinite(xt) && isfinite(zt)
                    if cnt >= 5
                        β = m_zz > 1e-12 ? m_xz / m_zz : 0.0
                        α = mx - β * mz
                        out[t] = xt - (α + β * zt)
                    end
                    cnt += 1
                    dx = xt - mx
                    dz = zt - mz
                    mx += dx / cnt
                    mz += dz / cnt
                    dz2 = zt - mz
                    m_zz += dz * dz2
                    m_xz += dx * dz2
                end
            end
        end
        return out
    else
        throw(ArgumentError("Unknown dewaved_series mode=:$mode (supported: :log_share, :residual, :ratio)"))
    end
end

"""
    renewal_convolve(incidence::AbstractVector{<:Real}, weights::AbstractVector{<:Real};
                     boundary::Symbol=:renormalize) -> Vector{Float64}

Compute the causal generation-time renewal pressure `Λ[t] = ∑_{s=1}^S w[s] * I[t - s]`
with non-negative weights normalized to sum to 1.

Boundary handling for early indices `t <= S`:
- `boundary = :renormalize` (default): renormalizes available finite weights for `t >= 2`
  and sets `Λ[1] = NaN` (strictly previous-incidence; pass `boundary = :zero_pad` for
  zero-padded convolution with un-renormalized weights).
"""
function renewal_convolve(
    incidence::AbstractVector{<:Real},
    weights::AbstractVector{<:Real};
    boundary::Symbol=:renormalize,
)
    Base.require_one_based_indexing(incidence, weights)
    isempty(weights) && throw(ArgumentError("weights must be non-empty."))
    wf = Float64.(weights)
    all(w -> isfinite(w) && w >= 0.0, wf) ||
        throw(ArgumentError("weights must be finite and non-negative."))
    sw = sum(wf)
    sw > 0.0 || throw(ArgumentError("weights must have positive sum."))
    wf ./= sw
    (boundary == :renormalize || boundary == :zero_pad) ||
        throw(ArgumentError("Unknown boundary=:$boundary (supported: :renormalize, :zero_pad)."))

    n = length(incidence)
    S = length(wf)
    out = fill(NaN, n)
    @inbounds for t in 1:n
        if t == 1
            out[1] = boundary == :zero_pad ? 0.0 : NaN
        else
            acc = 0.0
            wsum = 0.0
            for s in 1:min(S, t - 1)
                v = Float64(incidence[t - s])
                if isfinite(v)
                    acc += wf[s] * v
                    wsum += wf[s]
                end
            end
            if boundary == :zero_pad
                out[t] = acc
            else
                out[t] = wsum > 0.0 ? acc / wsum : NaN
            end
        end
    end
    return out
end
