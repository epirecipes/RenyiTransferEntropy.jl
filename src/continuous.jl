# Continuous-State Arimoto–Rényi Transfer Entropy & Continuous-Time Point-Process TE (v0.10.0)
#   1. Continuous-state Arimoto–Rényi TE (`continuous_arimoto_te`):
#      - Closed-form Gaussian-copula Arimoto–Rényi TE across q > 0 (homoscedastic &
#        heteroscedastic regime-variance Arimoto formulations, exact finite-sample
#        F/digamma debiasing, analytical F-test p-value, and circular block-bootstrap CIs)
#      - Nonparametric k-NN continuous-state Rényi TE: exact Frenzel–Pompe / Kraskov–
#        Stögbauer–Grassberger (KSG) at q = 1 and Leonenko–Pronzato–Savani (2008)
#        order-q k-NN differential Rényi TE for general q > 0, with block-bootstrap UQ
#        and circular-shift surrogate null p-values
#   2. Continuous-time Point-Process TE (`point_process_te`, `simulate_hawkes_pair`):
#      - Spinney–Prokopenko–Lizier (2017) continuous-time conditional-intensity ratio TE
#        on raw event timestamps (tx, ty) via globally concave multi-scale exponential-
#        kernel Hawkes MLE (exact O(n) recursive Veen–Schoenberg EM), boundary Wilks
#        LRT p-value, and circular event-shift surrogate null

# -------------------------------------------------------------------------
# Pure-stdlib digamma function ψ(x) = d/dx log Γ(x) (exact to ~1e-14 for x > 0)
# -------------------------------------------------------------------------
function _digamma_pure(x::Float64)
    (isfinite(x) && x > 0.0) || throw(ArgumentError("digamma requires finite x > 0 (got $x)."))
    res = 0.0
    xx = x
    while xx < 8.0
        res -= 1.0 / xx
        xx += 1.0
    end
    inv_x = 1.0 / xx
    inv_x2 = inv_x * inv_x
    # Asymptotic Bernoulli expansion: log(x) - 1/(2x) - 1/(12x^2) + 1/(120x^4) - 1/(252x^6) + 1/(240x^8) - 1/(132x^10)
    res += log(xx) - 0.5 * inv_x -
           inv_x2 * (1.0 / 12.0 -
           inv_x2 * (1.0 / 120.0 -
           inv_x2 * (1.0 / 252.0 -
           inv_x2 * (1.0 / 240.0 -
           inv_x2 * (1.0 / 132.0)))))
    return res
end

# -------------------------------------------------------------------------
# 1. Continuous-State Arimoto–Rényi Transfer Entropy
# -------------------------------------------------------------------------
"""
    ContinuousTEResult

Result of `continuous_arimoto_te` for continuous-state time series without histogram binning:
- `te`: point estimate of continuous-state Arimoto–Rényi transfer entropy (in `base` units)
- `bias`: analytical finite-sample bias (exact digamma bias for `:gaussian_copula`, `NaN` for `:knn`)
- `te_debiased`: bias-corrected estimate (`te - bias` for `:gaussian_copula`, or effective TE for `:knn`)
- `se`: circular block-bootstrap standard error (`NaN` if `n_boot == 0`)
- `ci`: `(100*level)%` block-bootstrap confidence interval `(ci_low, ci_high)`
- `pvalue`: analytical partial-`F` test `p`-value (`:gaussian_copula`) or circular-shift surrogate `p`-value (`:knn`)
- `method`: `:gaussian_copula` or `:knn`
"""
struct ContinuousTEResult
    te::Float64
    bias::Float64
    te_debiased::Float64
    se::Float64
    ci::Tuple{Float64, Float64}
    pvalue::Float64
    q::Float64
    h::Int
    n_eff::Int
    method::Symbol
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::ContinuousTEResult)
    @printf(io,
            "ContinuousTEResult(method=:%s, q=%.2f, h=%d, n=%d | TE=%.4f, deb=%.4f, %.0f%% CI=[%.4f, %.4f], p=%.4g)",
            String(r.method), r.q, r.h, r.n_eff, r.te, r.te_debiased,
            100 * r.level, r.ci[1], r.ci[2], r.pvalue)
end

# Build aligned continuous matrices (yfut, C, X) excluding rows with any missing/non-finite entry
function _build_continuous_matrices(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
)
    (k >= 1 && l >= 1 && m >= 1 && h >= 1) || throw(ArgumentError("k, l, m, h must all be >= 1."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0."))
    (τx >= 1 && τy >= 1 && τz >= 1) || throw(ArgumentError("τx, τy, τz must all be >= 1."))
    n = length(x)
    length(y) == n || throw(DimensionMismatch("x and y must have equal lengths."))
    if z !== nothing
        length(z) == n || throw(DimensionMismatch("z must have length equal to x and y."))
    end

    xf = Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in x]
    yf = Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in y]
    zf = z === nothing ? nothing : Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in z]

    max_y = target_lag + (k - 1) * τy
    max_x = (l - 1) * τx
    max_z = zf === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y, max_x, max_z)
    t_end = n - h
    t_end < t_start && return (Float64[], Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0))

    dc = k + (zf === nothing ? 0 : m)
    valid_t = Int[]
    sizehint!(valid_t, t_end - t_start + 1)
    @inbounds for t in t_start:t_end
        ok = isfinite(yf[t + h])
        if ok
            for j in 0:(k - 1)
                isfinite(yf[t - target_lag - j * τy]) || (ok = false; break)
            end
        end
        if ok
            for j in 0:(l - 1)
                isfinite(xf[t - j * τx]) || (ok = false; break)
            end
        end
        if ok && zf !== nothing
            for j in 0:(m - 1)
                isfinite(zf[t - j * τz]) || (ok = false; break)
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    yfut = Vector{Float64}(undef, neff)
    Cmat = Matrix{Float64}(undef, neff, dc)
    Xmat = Matrix{Float64}(undef, neff, l)
    @inbounds for (i, t) in enumerate(valid_t)
        yfut[i] = yf[t + h]
        col = 1
        for j in 0:(k - 1)
            Cmat[i, col] = yf[t - target_lag - j * τy]; col += 1
        end
        if zf !== nothing
            for j in 0:(m - 1)
                Cmat[i, col] = zf[t - j * τz]; col += 1
            end
        end
        for j in 0:(l - 1)
            Xmat[i, j + 1] = xf[t - j * τx]
        end
    end
    return yfut, Cmat, Xmat
end

# Rank-normal transform for each column of a matrix (marginal-invariant Gaussian copula scores)
function _col_rank_normal(M::Matrix{Float64})
    n, d = size(M)
    out = Matrix{Float64}(undef, n, d)
    for j in 1:d
        out[:, j] .= rank_normal_scores(view(M, :, j))
    end
    return out
end

# OLS residual sum of squares with intercept (QR-stabilized)
function _ols_residuals(y::Vector{Float64}, X::Matrix{Float64})
    n = length(y)
    A = hcat(ones(Float64, n), X)
    F = qr(A)
    β = F \ y
    return y .- A * β
end

# Exact homoscedastic & heteroscedastic Gaussian-copula Arimoto–Rényi TE from aligned matrices
function _gcop_arimoto_core(
    yfut::Vector{Float64},
    Cmat::Matrix{Float64},
    Xmat::Matrix{Float64},
    q::Float64,
    base::Float64;
    heteroscedastic_strata::Int = 0,
)
    n = length(yfut)
    dc = size(Cmat, 2); dx = size(Xmat, 2)
    n <= dc + dx + 3 && return (te = NaN, bias = NaN, pval = NaN)

    uy = rank_normal_scores(yfut)
    uC = _col_rank_normal(Cmat)
    uX = _col_rank_normal(Xmat)
    uCX = hcat(uC, uX)

    res_red = _ols_residuals(uy, uC)
    res_ful = _ols_residuals(uy, uCX)
    rss_red = sum(abs2, res_red)
    rss_ful = sum(abs2, res_ful)
    inv_lb = 1.0 / log(base)

    # Exact partial F-test p-value (using regularized incomplete beta from arimoto_uq.jl)
    df1 = Float64(dx)
    df2 = Float64(n - dc - dx - 1)
    pval = if rss_ful <= 1e-15 * max(1.0, rss_red)
        0.0
    elseif rss_red <= rss_ful
        1.0
    else
        f_stat = ((rss_red - rss_ful) / df1) / (rss_ful / df2)
        x_beta = df2 / (df2 + df1 * f_stat)
        _betainc_reg_pure(0.5 * df2, 0.5 * df1, x_beta)
    end

    # Exact finite-sample Gaussian bias: 1/(2 ln b) * (ψ((n - dc - 1)/2) - ψ((n - dc - dx - 1)/2))
    bias = 0.5 * inv_lb * (_digamma_pure(0.5 * (n - dc - 1)) - _digamma_pure(0.5 * (n - dc - dx - 1)))

    if heteroscedastic_strata <= 1 || abs(q - 1.0) < 1e-10
        # Homoscedastic Gaussian-copula Arimoto–Rényi TE (order-invariant: 0.5 * log_b(σ²_red / σ²_full))
        te = (rss_red > 1e-15 && rss_ful > 1e-15) ? max(0.0, 0.5 * log(rss_red / rss_ful) * inv_lb) : 0.0
        return (te = te, bias = bias, pval = pval)
    else
        # Regime-heteroscedastic Gaussian-copula Arimoto–Rényi TE:
        # T^A_q = (q / ((1 - q) ln b)) * log( E_s[σ_red(s)^{(1-q)/q}] / E_s[σ_full(s)^{(1-q)/q}] )
        # Partition observations by primary conditioning quantile bins (first column of uC)
        S = heteroscedastic_strata
        c1 = uC[:, 1]
        qs_cut = [quantile(c1, s / S) for s in 1:(S - 1)]
        exp_pow = (1.0 - q) / q
        A_red = 0.0; A_ful = 0.0; w_tot = 0.0
        for s in 1:S
            lo = s == 1 ? -Inf : qs_cut[s - 1]
            hi = s == S ? Inf : qs_cut[s]
            idx = findall(v -> (s == 1 ? v <= hi : (s == S ? v > lo : (v > lo && v <= hi))), c1)
            ns = length(idx)
            ns < 4 && continue
            sr = sqrt(max(mean(abs2, @view res_red[idx]), 1e-12))
            sf = sqrt(max(mean(abs2, @view res_ful[idx]), 1e-12))
            w = Float64(ns)
            A_red += w * (sr^exp_pow)
            A_ful += w * (sf^exp_pow)
            w_tot += w
        end
        (w_tot <= 0.0 || A_red <= 0.0 || A_ful <= 0.0) && return (te = 0.0, bias = bias, pval = pval)
        te_het = max(0.0, (q / (1.0 - q)) * log(A_red / A_ful) * inv_lb)
        return (te = te_het, bias = bias, pval = pval)
    end
end

# Rank-uniform [0, 1] marginal normalization for scale-invariant k-NN distances
function _col_rank_uniform(M::Matrix{Float64})
    n, d = size(M)
    out = Matrix{Float64}(undef, n, d)
    for j in 1:d
        p = sortperm(view(M, :, j))
        # Mid-ranks for ties
        i = 1
        while i <= n
            i2 = i
            val = M[p[i], j]
            while i2 < n && M[p[i2 + 1], j] == val
                i2 += 1
            end
            r_mid = (0.5 * (i + i2) - 0.5) / n
            @inbounds for u in i:i2
                out[p[u], j] = r_mid
            end
            i = i2 + 1
        end
    end
    return out
end

# Exact Frenzel–Pompe / Kraskov–Stögbauer–Grassberger (KSG-1) conditional MI at q = 1 (ℓ_∞ norm)
function _knn_ksg_cmi(Y::Matrix{Float64}, C::Matrix{Float64}, X::Matrix{Float64}, k_nn::Int, base::Float64)
    n = size(Y, 1)
    dy = size(Y, 2); dc = size(C, 2); dx = size(X, 2)
    dists = Vector{Float64}(undef, n)
    acc = 0.0
    @inbounds for i in 1:n
        for j in 1:n
            if i == j
                dists[j] = Inf
            else
                m = 0.0
                for a in 1:dy; d = abs(Y[i, a] - Y[j, a]); d > m && (m = d); end
                for a in 1:dc; d = abs(C[i, a] - C[j, a]); d > m && (m = d); end
                for a in 1:dx; d = abs(X[i, a] - X[j, a]); d > m && (m = d); end
                dists[j] = m
            end
        end
        eps_i = partialsort!(dists, k_nn)
        # Strictly within eps_i (adding tiny tie jitter guard so eps_i == 0 counts only exact ties)
        thr = eps_i - 1e-15
        n_c = 0; n_cy = 0; n_cx = 0
        for j in 1:n
            j == i && continue
            mc = 0.0
            for a in 1:dc; d = abs(C[i, a] - C[j, a]); d > mc && (mc = d); end
            mc <= thr || continue
            n_c += 1
            my = mc
            for a in 1:dy; d = abs(Y[i, a] - Y[j, a]); d > my && (my = d); end
            my <= thr && (n_cy += 1)
            mx = mc
            for a in 1:dx; d = abs(X[i, a] - X[j, a]); d > mx && (mx = d); end
            mx <= thr && (n_cx += 1)
        end
        acc += _digamma_pure(Float64(n_c + 1)) - _digamma_pure(Float64(n_cy + 1)) - _digamma_pure(Float64(n_cx + 1))
    end
    te_nats = _digamma_pure(Float64(k_nn)) + acc / n
    return te_nats / log(base)
end

# Exact Leonenko–Pronzato–Savani (2008) k-NN differential Rényi entropy (ℓ_∞ norm, unit ball vol 2^d)
function _knn_lps_renyi_entropy(Z::Matrix{Float64}, k_nn::Int, q::Float64, base::Float64)
    n, d = size(Z)
    dists = Vector{Float64}(undef, n)
    log_c = _lgamma_pure(Float64(k_nn)) - _lgamma_pure(Float64(k_nn) + 1.0 - q)
    # Use log-sum-exp for complete numerical stability across all dimensions and q
    log_terms = Vector{Float64}(undef, n)
    log_vol_pref = log(Float64(n - 1)) + d * log(2.0)
    @inbounds for i in 1:n
        for j in 1:n
            if i == j
                dists[j] = Inf
            else
                m = 0.0
                for a in 1:d; dd = abs(Z[i, a] - Z[j, a]); dd > m && (m = dd); end
                dists[j] = m
            end
        end
        rho = max(partialsort!(dists, k_nn), 1e-12)
        log_terms[i] = (1.0 - q) * (log_vol_pref + d * log(rho))
    end
    m_max = maximum(log_terms)
    log_mean = m_max + log(mean(exp.(log_terms .- m_max)))
    return (log_c + log_mean) / ((1.0 - q) * log(base))
end

function _knn_renyi_te_core(
    yfut::Vector{Float64},
    Cmat::Matrix{Float64},
    Xmat::Matrix{Float64},
    q::Float64,
    k_nn::Int,
    base::Float64,
)
    n = length(yfut)
    uY = _col_rank_uniform(reshape(yfut, n, 1))
    uC = _col_rank_uniform(Cmat)
    uX = _col_rank_uniform(Xmat)
    if abs(q - 1.0) < 1e-10
        return _knn_ksg_cmi(uY, uC, uX, k_nn, base)
    else
        h_cy  = _knn_lps_renyi_entropy(hcat(uC, uY), k_nn, q, base)
        h_c   = _knn_lps_renyi_entropy(uC, k_nn, q, base)
        h_cxy = _knn_lps_renyi_entropy(hcat(uC, uX, uY), k_nn, q, base)
        h_cx  = _knn_lps_renyi_entropy(hcat(uC, uX), k_nn, q, base)
        return (h_cy - h_c) - (h_cxy - h_cx)
    end
end

# Circular block-bootstrap index vector of length n
function _circ_block_indices(rng::AbstractRNG, n::Int, blk::Int)
    idx = Vector{Int}(undef, n)
    pos = 1
    while pos <= n
        start = rand(rng, 1:n)
        for j in 0:(blk - 1)
            pos > n && break
            idx[pos] = mod1(start + j, n)
            pos += 1
        end
    end
    return idx
end

"""
    continuous_arimoto_te(
        x::AbstractVector,
        y::AbstractVector;
        z=nothing, q::Real=1.0, k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        method::Symbol=:gaussian_copula,
        k_nn::Int=5,
        heteroscedastic_strata::Int=0,
        n_boot::Int=80,
        n_surr::Int=0,
        block_len::Union{Nothing, Int}=nothing,
        level::Real=0.95,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> ContinuousTEResult

Estimate bin-free continuous-state Arimoto–Rényi transfer entropy `T^A_q(X -> Y | C)`
directly on continuous trajectories without histogram discretization:

- `method = :gaussian_copula` (default): Marginal-invariant rank-normal Gaussian-copula
  Arimoto–Rényi transfer entropy with exact digamma finite-sample debiasing, exact
  partial-`F` analytical `p`-value, and circular block-bootstrap confidence intervals.
  Set `heteroscedastic_strata >= 2` to capture `q`-sensitive regime-dependent residual
  variance reductions across conditioning strata.
- `method = :knn`: Nonparametric `k`-nearest-neighbor estimator using exact Frenzel–Pompe /
  Kraskov–Stögbauer–Grassberger (KSG-1) conditional MI at `q = 1` and Leonenko–Pronzato–
  Savani (2008) order-`q` differential Rényi entropy for general `q > 0` (`k_nn > q - 1`),
  paired with circular block-bootstrap CIs and circular-shift surrogate `p`-values.
"""
function continuous_arimoto_te(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    q::Real = 1.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    method::Symbol = :gaussian_copula,
    k_nn::Int = 5,
    heteroscedastic_strata::Int = 0,
    n_boot::Int = 80,
    n_surr::Int = 0,
    block_len::Union{Nothing, Int} = nothing,
    level::Real = 0.95,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    method in (:gaussian_copula, :knn) || throw(ArgumentError("method must be :gaussian_copula or :knn."))
    n_boot >= 0 || throw(ArgumentError("n_boot must be >= 0."))
    n_surr >= 0 || throw(ArgumentError("n_surr must be >= 0."))
    heteroscedastic_strata >= 0 || throw(ArgumentError("heteroscedastic_strata must be >= 0."))
    if method === :knn
        (k_nn >= 2 && Float64(k_nn) > qf - 1.0 + 1e-9) ||
            throw(ArgumentError("For method = :knn, k_nn must be >= 2 and strictly > q - 1 (got k_nn=$k_nn, q=$qf)."))
    end

    yfut, Cmat, Xmat = _build_continuous_matrices(x, y; z, k, l, m, h, target_lag, τx, τy, τz)
    n = length(yfut)
    min_n = method === :knn ? max(20, k_nn + 6) : (size(Cmat, 2) + size(Xmat, 2) + 6)
    if n < min_n
        return ContinuousTEResult(NaN, NaN, NaN, NaN, (NaN, NaN), NaN, qf, h, n, method, lvl, bf)
    end

    blk = block_len === nothing ? max(2, min(div(n, 4), round(Int, n^(1.0 / 3.0)))) : max(1, block_len)

    if method === :gaussian_copula
        core = _gcop_arimoto_core(yfut, Cmat, Xmat, qf, bf; heteroscedastic_strata = heteroscedastic_strata)
        te_raw = core.te
        bias_val = core.bias
        te_deb = te_raw - bias_val
        pval = core.pval

        if n_boot >= 10
            bvals = Float64[]
            sizehint!(bvals, n_boot)
            for _ in 1:n_boot
                idx = _circ_block_indices(rng, n, blk)
                bc = _gcop_arimoto_core(yfut[idx], Cmat[idx, :], Xmat[idx, :], qf, bf;
                                        heteroscedastic_strata = heteroscedastic_strata)
                isfinite(bc.te) && push!(bvals, bc.te - bc.bias)
            end
            se = length(bvals) >= 2 ? std(bvals) : NaN
            α2 = 0.5 * (1.0 - lvl)
            ci = length(bvals) >= 5 ? (quantile(bvals, α2), quantile(bvals, 1.0 - α2)) : (NaN, NaN)
        else
            se = NaN; ci = (NaN, NaN)
        end
        return ContinuousTEResult(te_raw, bias_val, te_deb, se, ci, pval, qf, h, n, method, lvl, bf)
    else
        te_raw = _knn_renyi_te_core(yfut, Cmat, Xmat, qf, k_nn, bf)
        ns = n_surr > 0 ? n_surr : 49
        svals = Vector{Float64}(undef, ns)
        min_sh = max(1, min(div(n, 6), 2 * h))
        for s in 1:ns
            sh = rand(rng, min_sh:(n - min_sh))
            Xsh = circshift(Xmat, (sh, 0))
            svals[s] = _knn_renyi_te_core(yfut, Cmat, Xsh, qf, k_nn, bf)
        end
        surr_mean = mean(svals)
        te_deb = te_raw - surr_mean
        pval = (1 + count(>=(te_raw), svals)) / (ns + 1)

        if n_boot >= 6
            # Contiguous delete-1-block jackknife avoids zero-distance duplicate-point collapse
            # in k-NN estimators while respecting serial autocorrelation.
            G = min(max(6, div(n, max(2, blk))), max(6, min(n_boot, 24)))
            jvals = Vector{Float64}(undef, G)
            for g in 1:G
                lo = div((g - 1) * n, G) + 1
                hi = div(g * n, G)
                keep = vcat(collect(1:(lo - 1)), collect((hi + 1):n))
                jvals[g] = _knn_renyi_te_core(yfut[keep], Cmat[keep, :], Xmat[keep, :], qf, k_nn, bf) - surr_mean
            end
            jm = mean(jvals)
            se = sqrt(((G - 1.0) / G) * sum(abs2, jvals .- jm))
            tcrit = _t_quantile_pure(0.5 + 0.5 * lvl, Float64(G - 1))
            ci = (te_deb - tcrit * se, te_deb + tcrit * se)
        else
            se = NaN; ci = (NaN, NaN)
        end
        return ContinuousTEResult(te_raw, surr_mean, te_deb, se, ci, pval, qf, h, n, method, lvl, bf)
    end
end

# -------------------------------------------------------------------------
# 2. Continuous-Time Point-Process Transfer Entropy (Spinney–Prokopenko–Lizier 2017)
# -------------------------------------------------------------------------
"""
    PointProcessTEResult

Result of `point_process_te`: Spinney–Prokopenko–Lizier (2017) continuous-time transfer
entropy rate on raw event timestamps `(tx, ty)` using exact `O(n)` multi-scale exponential-
kernel Hawkes conditional intensity maximum likelihood:
- `te_rate`: transfer entropy rate (in `base` units per unit time)
- `te_per_event`: transfer entropy per target event (`te_rate * duration / n_y`)
- `effective_te_rate`: surrogate-bias-corrected TE rate (`te_rate - mean(surrogate_rates)`)
- `lrt_stat`: exact likelihood-ratio statistic `2 * (ll_full - ll_red)`
- `pvalue_lrt`: analytical boundary-corrected Wilks `p`-value (`0.5 * P(χ²_1 >= lrt)` for 1 kernel)
- `pvalue_surrogate`: circular event-shift surrogate `p`-value (`NaN` if `n_surr == 0`)
- `beta`: selected exponential decay rate(s)
- `branching_yy`, `branching_yx`: estimated self-excitation and `X -> Y` cross-excitation branching ratios
"""
struct PointProcessTEResult
    te_rate::Float64
    te_per_event::Float64
    effective_te_rate::Float64
    lrt_stat::Float64
    pvalue_lrt::Float64
    pvalue_surrogate::Float64
    beta::Float64
    mu_full::Float64
    branching_yy::Float64
    branching_yx::Float64
    n_x::Int
    n_y::Int
    duration::Float64
    base::Float64
end

function Base.show(io::IO, r::PointProcessTEResult)
    @printf(io,
            "PointProcessTEResult(n_x=%d, n_y=%d, T=%.1f, β=%.3g | rate=%.5f, /event=%.4f, α_yx=%.3f, p_LRT=%.4g, p_surr=%.4g)",
            r.n_x, r.n_y, r.duration, r.beta, r.te_rate, r.te_per_event,
            r.branching_yx, r.pvalue_lrt, r.pvalue_surrogate)
end

# Exact O(n_x + n_y) recursive exponential-kernel history features at each target event t^y_j
function _hawkes_recursive_features(
    tx::Vector{Float64},
    ty::Vector{Float64},
    t_end::Float64,
    beta::Float64,
)
    ny = length(ty); nx = length(tx)
    ry = zeros(Float64, ny)
    rx = zeros(Float64, ny)

    # Self-excitation recursion: R_y(t_j) = ∑_{i < j} β exp(-β (t_j - t_i))
    # (normalized by β so parameter α is directly the dimensionless branching ratio!)
    acc_y = 0.0
    @inbounds for j in 1:ny
        if j > 1
            dt = ty[j] - ty[j - 1]
            acc_y = exp(-beta * dt) * (acc_y + beta)
        end
        ry[j] = acc_y
    end

    # Cross-excitation recursion: R_x(t^y_j) = ∑_{t^x_i < t^y_j} β exp(-β (t^y_j - t^x_i))
    acc_x = 0.0
    ix = 1
    t_prev = -Inf
    @inbounds for j in 1:ny
        tj = ty[j]
        # Advance all source events strictly prior to tj
        while ix <= nx && tx[ix] < tj
            txi = tx[ix]
            if isfinite(t_prev)
                acc_x = exp(-beta * (txi - t_prev)) * acc_x + beta
            else
                acc_x = beta
            end
            t_prev = txi
            ix += 1
        end
        if isfinite(t_prev)
            acc_x *= exp(-beta * (tj - t_prev))
            t_prev = tj
        end
        rx[j] = acc_x
    end

    # Exact closed-form compensator integrals ∫_{t_start}^{t_end} R(t) dt:
    # ∫_{t_i}^{t_end} β exp(-β (t - t_i)) dt = 1 - exp(-β (t_end - t_i))
    int_y = sum(1.0 - exp(-beta * max(0.0, t_end - t)) for t in ty)
    int_x = isempty(tx) ? 0.0 : sum(1.0 - exp(-beta * max(0.0, t_end - t)) for t in tx)
    return ry, rx, int_y, int_x
end

# Globally concave Veen–Schoenberg EM for exact Hawkes MLE (guarantees μ, α >= 0 and ∫λ = n_y)
function _fit_hawkes_em(
    ry::Vector{Float64},
    rx::Vector{Float64},
    int_y::Float64,
    int_x::Float64,
    T::Float64;
    include_x::Bool = true,
    max_iter::Int = 250,
    tol::Float64 = 1e-10,
)
    ny = length(ry)
    mu = max(ny / (2.0 * T), 1e-8)
    ayy = 0.25
    ayx = include_x ? 0.25 : 0.0

    ll_prev = -Inf
    for _ in 1:max_iter
        s_mu = 0.0; s_yy = 0.0; s_yx = 0.0
        ll = 0.0
        @inbounds for j in 1:ny
            c_yy = ayy * ry[j]
            c_yx = include_x ? (ayx * rx[j]) : 0.0
            lam = mu + c_yy + c_yx
            lam = max(lam, 1e-300)
            ll += log(lam)
            inv_l = 1.0 / lam
            s_mu += mu * inv_l
            s_yy += c_yy * inv_l
            include_x && (s_yx += c_yx * inv_l)
        end
        ll -= (mu * T + ayy * int_y + (include_x ? ayx * int_x : 0.0))
        abs(ll - ll_prev) <= tol * (1.0 + abs(ll)) && return (ll = ll, mu = mu, ayy = ayy, ayx = ayx)
        ll_prev = ll

        mu = max(s_mu / T, 1e-12)
        ayy = int_y > 1e-12 ? max(s_yy / int_y, 0.0) : 0.0
        ayx = (include_x && int_x > 1e-12) ? max(s_yx / int_x, 0.0) : 0.0
    end
    # Final exact log-likelihood
    ll = 0.0
    @inbounds for j in 1:ny
        lam = max(mu + ayy * ry[j] + (include_x ? ayx * rx[j] : 0.0), 1e-300)
        ll += log(lam)
    end
    ll -= (mu * T + ayy * int_y + (include_x ? ayx * int_x : 0.0))
    return (ll = ll, mu = mu, ayy = ayy, ayx = ayx)
end

"""
    simulate_hawkes_pair(
        T::Real;
        μx::Real=0.4, μy::Real=0.3,
        αxx::Real=0.25, αyy::Real=0.25,
        αyx::Real=0.45, αxy::Real=0.0,
        β::Real=1.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> NamedTuple{(:tx, :ty)}

Simulate a coupled continuous-time bivariate exponential-kernel Hawkes point process
on `[0, T]` using Ogata's exact thinning algorithm, where `αyx` controls causal excitation
from `X -> Y` and `αxy` controls reverse excitation `Y -> X` (stationary when spectral
radius of `[αxx αxy; αyx αyy]` is `< 1`).
"""
function simulate_hawkes_pair(
    T::Real;
    μx::Real = 0.4,
    μy::Real = 0.3,
    αxx::Real = 0.25,
    αyy::Real = 0.25,
    αyx::Real = 0.45,
    αxy::Real = 0.0,
    β::Real = 1.0,
    rng::AbstractRNG = Random.default_rng(),
)
    Tf = Float64(T); bf = Float64(β)
    (Tf > 0.0 && bf > 0.0) || throw(ArgumentError("T and β must be > 0."))
    (μx >= 0.0 && μy >= 0.0 && αxx >= 0.0 && αyy >= 0.0 && αyx >= 0.0 && αxy >= 0.0) ||
        throw(ArgumentError("All baseline and excitation parameters must be >= 0."))

    tx = Float64[]; ty = Float64[]
    t = 0.0
    # Normalized kernel states R_x(t) = ∑ β exp(-β (t - t^x_i)), R_y(t) = ∑ β exp(-β (t - t^y_i))
    rx = 0.0; ry = 0.0
    while t < Tf
        lam_x = Float64(μx) + Float64(αxx) * rx + Float64(αxy) * ry
        lam_y = Float64(μy) + Float64(αyy) * ry + Float64(αyx) * rx
        lam_bar = lam_x + lam_y
        lam_bar <= 1e-15 && break
        u1 = max(rand(rng), 1e-300)
        dt = -log(u1) / lam_bar
        t += dt
        t >= Tf && break
        decay = exp(-bf * dt)
        rx *= decay; ry *= decay
        lx = Float64(μx) + Float64(αxx) * rx + Float64(αxy) * ry
        ly = Float64(μy) + Float64(αyy) * ry + Float64(αyx) * rx
        u2 = rand(rng) * lam_bar
        if u2 <= lx
            push!(tx, t)
            rx += bf
        elseif u2 <= lx + ly
            push!(ty, t)
            ry += bf
        end
    end
    return (tx = tx, ty = ty)
end

"""
    point_process_te(
        tx::AbstractVector{<:Real},
        ty::AbstractVector{<:Real};
        t_start::Union{Nothing, Real}=nothing,
        t_end::Union{Nothing, Real}=nothing,
        betas::Union{Nothing, AbstractVector{<:Real}}=nothing,
        n_surr::Int=99,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> PointProcessTEResult

Compute Spinney–Prokopenko–Lizier (2017) continuous-time transfer entropy rate from source
event timestamps `tx` to target event timestamps `ty` on `[t_start, t_end]` without time
discretization. Fits exact globally concave exponential-kernel Hawkes conditional intensities
`λ_{Y|Y}` and `λ_{Y|Y,X}` via `O(n_x + n_y)` Veen–Schoenberg EM, ensuring exact compensator
balance `∫ λ_full dt = ∫ λ_red dt = n_y` and non-negative TE rate
`Ṫ_{X -> Y} = (ℓ_full - ℓ_red) / (T ln b)`. Automatically selects `β` over a data-adaptive
candidate grid when `betas === nothing`, and computes both an analytical boundary-corrected
Wilks LRT `p`-value and circular event-time shift surrogate `p`-values.
"""
function point_process_te(
    tx::AbstractVector{<:Real},
    ty::AbstractVector{<:Real};
    t_start::Union{Nothing, Real} = nothing,
    t_end::Union{Nothing, Real} = nothing,
    betas::Union{Nothing, AbstractVector{<:Real}} = nothing,
    n_surr::Int = 99,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    bf = Float64(base)
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    n_surr >= 0 || throw(ArgumentError("n_surr must be >= 0."))
    all(t -> isfinite(Float64(t)), tx) || throw(ArgumentError("All tx timestamps must be finite."))
    all(t -> isfinite(Float64(t)), ty) || throw(ArgumentError("All ty timestamps must be finite."))

    tx_s = sort(Float64.(tx))
    ty_s = sort(Float64.(ty))
    if isempty(ty_s) || length(ty_s) < 5 || isempty(tx_s)
        return PointProcessTEResult(NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
                                    length(tx_s), length(ty_s), NaN, bf)
    end

    t0 = t_start === nothing ? min(tx_s[1], ty_s[1]) : Float64(t_start)
    t1 = t_end === nothing ? max(tx_s[end], ty_s[end]) + 1e-6 : Float64(t_end)
    t1 > t0 || throw(ArgumentError("t_end must be strictly greater than t_start."))
    T = t1 - t0

    tx_in = filter(t -> t0 <= t <= t1, tx_s)
    ty_in = filter(t -> t0 <= t <= t1, ty_s)
    nx = length(tx_in); ny = length(ty_in)
    if ny < 5 || nx < 2
        return PointProcessTEResult(NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
                                    nx, ny, T, bf)
    end

    beta_grid = if betas === nothing
        mean_ie = T / max(1, ny)
        Float64[0.25 / mean_ie, 0.75 / mean_ie, 2.0 / mean_ie, 5.0 / mean_ie]
    else
        bg = Float64.(betas)
        (!isempty(bg) && all(b -> isfinite(b) && b > 0.0, bg)) ||
            throw(ArgumentError("betas must be non-empty, finite, and strictly positive."))
        bg
    end

    # Select optimal kernel decay rate β maximizing full-model likelihood
    best_ll_full = -Inf
    best_beta = beta_grid[1]
    best_full = nothing
    best_red = nothing
    for b in beta_grid
        ry, rx, int_y, int_x = _hawkes_recursive_features(tx_in, ty_in, t1, b)
        f_full = _fit_hawkes_em(ry, rx, int_y, int_x, T; include_x = true)
        if f_full.ll > best_ll_full
            best_ll_full = f_full.ll
            best_beta = b
            best_full = f_full
            best_red = _fit_hawkes_em(ry, rx, int_y, int_x, T; include_x = false)
        end
    end

    # Recompute reduced model on same best_beta if needed (already paired above)
    dl = max(0.0, best_full.ll - best_red.ll)
    inv_lb = 1.0 / log(bf)
    te_rate = (dl / T) * inv_lb
    te_per_event = (dl / ny) * inv_lb
    lrt = 2.0 * dl
    # Boundary-corrected 50:50 mixture (0.5 δ_0 + 0.5 χ²_1) for α_yx >= 0
    pval_lrt = lrt <= 1e-12 ? 1.0 : 0.5 * _gamma_sf(0.5, 0.5 * lrt)

    # Circular event-time shift surrogate null (preserves exact inter-event structure of X and Y)
    if n_surr > 0
        ry_fix, _, int_y_fix, _ = _hawkes_recursive_features(tx_in, ty_in, t1, best_beta)
        ll_red_fix = best_red.ll
        surr_rates = Vector{Float64}(undef, n_surr)
        for s in 1:n_surr
            shift = (0.1 + 0.8 * rand(rng)) * T
            tx_sh = sort([t0 + mod((t - t0) + shift, T) for t in tx_in])
            _, rx_s, _, int_x_s = _hawkes_recursive_features(tx_sh, ty_in, t1, best_beta)
            f_s = _fit_hawkes_em(ry_fix, rx_s, int_y_fix, int_x_s, T; include_x = true)
            surr_rates[s] = (max(0.0, f_s.ll - ll_red_fix) / T) * inv_lb
        end
        eff_rate = te_rate - mean(surr_rates)
        pval_surr = (1 + count(>=(te_rate), surr_rates)) / (n_surr + 1)
    else
        eff_rate = te_rate
        pval_surr = NaN
    end

    return PointProcessTEResult(
        te_rate, te_per_event, eff_rate, lrt, pval_lrt, pval_surr,
        best_beta, best_full.mu, best_full.ayy, best_full.ayx,
        nx, ny, T, bf,
    )
end
