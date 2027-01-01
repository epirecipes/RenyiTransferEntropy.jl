# Continuous-State Arimoto–Rényi Transfer Entropy & Continuous-Time Point-Process TE (v0.11.0)
#   1. Continuous-state transfer entropy (`continuous_arimoto_te`):
#      - `:gaussian_copula`: Gaussian-copula Arimoto–Rényi TE on the normal-score reference
#        scale (homoscedastic & stratum-specific heteroscedastic Arimoto–Rényi formulations
#        with smooth q -> 1 continuity, pivoted-QR rank safety, exact finite-sample digamma/
#        gamma debiasing, partial-F / time-lag Newey–West HAC Wald p-values, and centered
#        circular block-bootstrap CIs; supports univariate or multivariate conditioning z)
#      - `:knn`: Exact Frenzel–Pompe / Kraskov–Stögbauer–Grassberger (KSG-1) conditional MI
#        at q = 1 with Mesner–Shalizi tie handling, Runge (2018) local C-neighborhood
#        conditional permutation or circular-shift surrogates, and feasibility-checked
#        delete-1-block jackknife SE/CIs
#      - `:knn_jks`: Leonenko–Pronzato–Savani (2008) 4-entropy order-q differential Jizba–
#        Kleinert–Shefaat Rényi TE on continuous z-scored coordinates (avoiding rank-lattice
#        spacing bias; explicitly distinct from Arimoto–Rényi TE for q != 1)
#   2. Continuous-time point-process TE (`point_process_te`, `multivariate_point_process_te`,
#      `simulate_hawkes_pair`, `simulate_hawkes_network`):
#      - Spinney–Prokopenko–Lizier (2017) parametric exponential-kernel Hawkes likelihood-
#        ratio transfer entropy rate on raw event timestamps (tx, ty) with optional
#        conditioning streams tz, time-unit-invariant SQUAREM-accelerated Veen–Schoenberg EM,
#        KKT convergence verification, tied-timestamp batching, pre-window history warm-up,
#        independent profile-LRT β selection, and full-grid-reoptimized surrogate p-values

# -------------------------------------------------------------------------
# Pure-stdlib digamma function ψ(x) = d/dx log Γ(x) (accuracy ~2e-15 for x >= 1)
# -------------------------------------------------------------------------
function _digamma_pure(x::Float64)
    (isfinite(x) && x > 0.0) || throw(ArgumentError("digamma requires finite x > 0 (got $x)."))
    res = 0.0
    xx = x
    while xx < 12.0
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
# 1. Continuous-State Arimoto–Rényi & k-NN Transfer Entropy
# -------------------------------------------------------------------------
"""
    ContinuousTEResult

Result of `continuous_arimoto_te` for continuous-state time series without histogram binning:
- `te`: raw point estimate of continuous-state transfer entropy (in `base` units)
- `bias`: analytical finite-sample bias (`:gaussian_copula`) or surrogate mean (`:knn`/`:knn_jks`, `NaN` when `n_surr == 0`)
- `te_debiased`: bias-corrected TE (`te - bias` for `:gaussian_copula`; effective TE `te - surrogate_mean` for `:knn`/`:knn_jks` when `n_surr > 0`, else `te`)
- `se`: uncertainty standard error (circular block-bootstrap SE for `:gaussian_copula`; contiguous delete-1-block jackknife SE for `:knn`/`:knn_jks`; `NaN` if disabled or infeasible)
- `ci`: `(100*level)%` confidence interval `(ci_low, ci_high)`
- `pvalue`: partial-`F` (`h == 1`, homoscedastic) or Newey–West HAC Wald (`h > 1` or stratified) `p`-value for `:gaussian_copula` (or surrogate `p`-value if `n_surr > 0`); surrogate `p`-value for `:knn`/`:knn_jks` (`NaN` if `n_surr == 0`)
- `method`: `:gaussian_copula`, `:knn` (`q == 1` KSG-1), or `:knn_jks` (LPS 4-entropy Jizba–Kleinert–Shefaat Rényi TE)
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

# Build aligned continuous matrices (yfut, C, X, valid_t) supporting univariate or multivariate z
function _build_continuous_matrices(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector, AbstractMatrix} = nothing,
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

    xf = Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in x]
    yf = Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in y]

    Zmat = if z === nothing
        nothing
    elseif z isa AbstractVector
        length(z) == n || throw(DimensionMismatch("z must have length equal to x and y."))
        reshape(Float64[(v === missing || !isfinite(Float64(v))) ? NaN : Float64(v) for v in z], n, 1)
    else
        size(z, 1) == n || throw(DimensionMismatch("z matrix must have $(n) rows (got $(size(z, 1)))."))
        nz = size(z, 2)
        M = Matrix{Float64}(undef, n, nz)
        @inbounds for j in 1:nz, i in 1:n
            v = z[i, j]
            M[i, j] = (v === missing || !isfinite(Float64(v))) ? NaN : Float64(v)
        end
        M
    end
    nz_cols = Zmat === nothing ? 0 : size(Zmat, 2)

    max_y = target_lag + (k - 1) * τy
    max_x = (l - 1) * τx
    max_z = nz_cols == 0 ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y, max_x, max_z)
    t_end = n - h
    t_end < t_start && return (Float64[], Matrix{Float64}(undef, 0, 0), Matrix{Float64}(undef, 0, 0), Int[])

    dc = k + nz_cols * m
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
        if ok && Zmat !== nothing
            for c in 1:nz_cols
                for j in 0:(m - 1)
                    isfinite(Zmat[t - j * τz, c]) || (ok = false; break)
                end
                ok || break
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
        if Zmat !== nothing
            for c in 1:nz_cols, j in 0:(m - 1)
                Cmat[i, col] = Zmat[t - j * τz, c]; col += 1
            end
        end
        for j in 0:(l - 1)
            Xmat[i, j + 1] = xf[t - j * τx]
        end
    end
    return yfut, Cmat, Xmat, valid_t
end

# Rank-normal transform for each column of a matrix (normal-score reference scale)
function _col_rank_normal(M::Matrix{Float64})
    n, d = size(M)
    out = Matrix{Float64}(undef, n, d)
    for j in 1:d
        col = view(M, :, j)
        if maximum(col) == minimum(col)
            fill!(view(out, :, j), 0.0)
        else
            out[:, j] .= rank_normal_scores(col)
        end
    end
    return out
end

# Continuous z-score standardization (preserves continuous neighbor spacing statistics for LPS)
function _col_zscore(M::Matrix{Float64})
    n, d = size(M)
    out = Matrix{Float64}(undef, n, d)
    for j in 1:d
        col = view(M, :, j)
        μ = mean(col)
        σ = std(col)
        if σ <= 1e-15 || !isfinite(σ)
            fill!(view(out, :, j), 0.0)
        else
            @inbounds for i in 1:n
                out[i, j] = (col[i] - μ) / σ
            end
        end
    end
    return out
end

# Orthonormal basis via column-pivoted QR (rank-safe for collinear/constant columns)
function _cont_orthonormal_basis(A::Matrix{Float64})
    n, p = size(A)
    (n == 0 || p == 0) && return Matrix{Float64}(undef, n, 0)
    F = qr(A, ColumnNorm())
    R = F.R
    dmax = min(n, p)
    r11 = dmax >= 1 ? abs(R[1, 1]) : 0.0
    if r11 <= 1e-15
        return Matrix{Float64}(undef, n, 0)
    end
    tol = max(n, p) * eps(Float64) * r11 * 100.0
    r = 0
    for i in 1:dmax
        if abs(R[i, i]) > tol
            r = i
        else
            break
        end
    end
    Q_full = Matrix(F.Q)
    return Q_full[:, 1:r]
end

# Nested FWL orthonormal fit: returns (rss_red, rss_ful, df_red, df_ful, df1, Q_delta, gamma, res_ful, y_var)
function _nested_fwl_fit(y::Vector{Float64}, C::Matrix{Float64}, X::Matrix{Float64})
    n = length(y)
    yc = y .- mean(y)
    y_ss = sum(abs2, yc)
    A_red = hcat(ones(Float64, n), C)
    Qc = _cont_orthonormal_basis(A_red)
    r_red = size(Qc, 2)
    y_tilde = y .- Qc * (Qc' * y)
    rss_red = sum(abs2, y_tilde)

    X_tilde = X .- Qc * (Qc' * X)
    # Guard against numerical residual noise when a column of X is collinear with [1, C]
    nx_cols = size(X, 2)
    @inbounds for col in 1:nx_cols
        nx = norm(view(X, :, col))
        nt = norm(view(X_tilde, :, col))
        if nt <= 1e-10 * max(1.0, nx)
            fill!(view(X_tilde, :, col), 0.0)
        end
    end
    Qd = _cont_orthonormal_basis(X_tilde)
    df1 = size(Qd, 2)
    r_ful = r_red + df1
    df_red = n - r_red
    df_ful = n - r_ful

    if df1 == 0
        return (rss_red = rss_red, rss_ful = rss_red, df_red = df_red, df_ful = df_ful,
                df1 = 0, Qd = Qd, gamma = Float64[], res_ful = y_tilde, y_ss = y_ss)
    end
    gamma = Qd' * y_tilde
    res_ful = y_tilde .- Qd * gamma
    rss_ful = sum(abs2, res_ful)
    return (rss_red = rss_red, rss_ful = rss_ful, df_red = df_red, df_ful = df_ful,
            df1 = df1, Qd = Qd, gamma = gamma, res_ful = res_ful, y_ss = y_ss)
end

# Time-gap-aware Bartlett / Newey-West HAC Wald statistic from a general n × d score matrix U
function _score_matrix_hac_wald_stat(U::Matrix{Float64}, gamma::Vector{Float64},
                                     times::Vector{Int}, L_hac::Int)
    n, d = size(U)
    d == 0 && return 0.0
    Omega = U' * U
    if L_hac > 0 && n > 1
        # Accumulate lags strictly by physical time difference |times[i] - times[j]| == ell
        @inbounds for i in 1:n
            ti = times[i]
            j = i + 1
            while j <= n
                dt = times[j] - ti
                dt > L_hac && break
                if dt >= 1
                    w = 1.0 - dt / (L_hac + 1.0)
                    for a in 1:d, b in 1:d
                        Omega[a, b] += w * (U[j, a] * U[i, b] + U[i, a] * U[j, b])
                    end
                end
                j += 1
            end
        end
    end
    # Symmetrize & tiny ridge guard for near-singular small-sample meat
    Omega_s = 0.5 .* (Omega .+ Omega')
    tr_scale = max(tr(Omega_s) / d, 1e-15)
    ev = eigen(Symmetric(Omega_s))
    min_ev = max(1e-12 * tr_scale, 1e-15)
    vals = max.(ev.values, min_ev)
    proj = ev.vectors' * gamma
    return sum((proj[i]^2) / vals[i] for i in 1:d)
end

# Time-gap-aware Bartlett / Newey-West HAC Wald statistic for orthonormal FWL score U_t = e_t * Qd[t, :]
function _fwl_hac_wald_stat(Qd::Matrix{Float64}, gamma::Vector{Float64}, res::Vector{Float64},
                            times::Vector{Int}, L_hac::Int)
    size(Qd, 2) == 0 && return 0.0
    U = Qd .* res # n x d, rows are score vectors u_t
    return _score_matrix_hac_wald_stat(U, gamma, times, L_hac)
end

# Smooth weighted power-mean log contrast for heteroscedastic Arimoto–Rényi TE
# Given stratum log-SDs L_r, L_f (allowing -Inf for exact zero-variance strata) and
# normalized weights w, computes:
#   T^A_q = (log E_w[exp(a * L_r)] - log E_w[exp(a * L_f)]) / (a * ln b)
# with smooth Taylor transition as a = (1 - q) / q -> 0 (continuous at q = 1!).
# Note: for 0 < q < 1 (a > 0), a zero-SD full stratum contributes exp(-Inf) = 0 to the
# denominator, leaving T^A_q strictly FINITE whenever another positive-weight stratum has σ_f > 0!
function _weighted_arimoto_sd_contrast(Lr::Vector{Float64}, Lf::Vector{Float64},
                                       w::Vector{Float64}, a::Float64, inv_lb::Float64;
                                       clamp_zero::Bool = true)
    # Check degenerate -Inf (zero-SD) strata cleanly
    any_f_zero = any(i -> w[i] > 0.0 && Lf[i] == -Inf, eachindex(w))
    any_r_zero = any(i -> w[i] > 0.0 && Lr[i] == -Inf, eachindex(w))
    all_f_zero = all(i -> w[i] == 0.0 || Lf[i] == -Inf, eachindex(w))
    all_r_zero = all(i -> w[i] == 0.0 || Lr[i] == -Inf, eachindex(w))

    if all_r_zero && all_f_zero
        return 0.0
    end
    if abs(a) < 1e-5
        # q ≈ 1: log-geometric mean diverges if any positive-weight stratum has σ_f = 0 < σ_r
        if any_f_zero || any_r_zero
            has_strict = any(i -> w[i] > 0.0 && Lf[i] == -Inf && Lr[i] > -Inf, eachindex(w))
            return has_strict ? Inf : 0.0
        end
        mr = sum(w[i] * Lr[i] for i in eachindex(w))
        mf = sum(w[i] * Lf[i] for i in eachindex(w))
        vr = sum(w[i] * (Lr[i] - mr)^2 for i in eachindex(w))
        vf = sum(w[i] * (Lf[i] - mf)^2 for i in eachindex(w))
        val = ((mr + 0.5 * a * vr) - (mf + 0.5 * a * vf)) * inv_lb
        return clamp_zero ? max(0.0, val) : val
    elseif a > 0.0
        # 0 < q < 1: σ^a -> 0 when L == -Inf; finite unless ALL full strata vanish while some reduced > 0
        if all_f_zero
            return all_r_zero ? 0.0 : Inf
        end
        ar = [w[i] > 0.0 ? a * Lr[i] : -Inf for i in eachindex(w)]
        af = [w[i] > 0.0 ? a * Lf[i] : -Inf for i in eachindex(w)]
        mr = maximum(ar)
        mf = maximum(af)
        gr = mr + log(sum(w[i] > 0.0 && ar[i] > -Inf ? w[i] * exp(ar[i] - mr) : 0.0 for i in eachindex(w)))
        gf = mf + log(sum(w[i] > 0.0 && af[i] > -Inf ? w[i] * exp(af[i] - mf) : 0.0 for i in eachindex(w)))
        val = ((gr - gf) / a) * inv_lb
        return clamp_zero ? max(0.0, val) : val
    else
        # q > 1 (a < 0): σ^a -> +Inf when L == -Inf (since a < 0)
        if any_f_zero
            return any_r_zero ? 0.0 : Inf
        elseif any_r_zero
            return 0.0
        end
        ar = a .* Lr
        af = a .* Lf
        mr = maximum(ar)
        mf = maximum(af)
        gr = mr + log(sum(w[i] * exp(ar[i] - mr) for i in eachindex(w)))
        gf = mf + log(sum(w[i] * exp(af[i] - mf) for i in eachindex(w)))
        val = ((gr - gf) / a) * inv_lb
        return clamp_zero ? max(0.0, val) : val
    end
end

# Exact finite-sample Gaussian log-SD bias offset for stratum df ν and Arimoto exponent a = (1-q)/q:
# E[(RSS/ν)^(a/2)] = σ^a * (2/ν)^(a/2) * Γ((ν+a)/2) / Γ(ν/2)
# Returns δ_L such that replacing L_s = 0.5*log(RSS/ν) by L_s - δ_L yields an unbiased estimator of σ^a!
function _gaussian_sd_log_bias_offset(nu::Float64, a::Float64)
    if abs(a) < 1e-5
        return 0.5 * (_digamma_pure(0.5 * nu) - log(0.5 * nu))
    else
        return 0.5 * log(2.0 / nu) + (_lgamma_pure(0.5 * (nu + a)) - _lgamma_pure(0.5 * nu)) / a
    end
end

# Gaussian-copula Arimoto–Rényi TE (homoscedastic & stratum-specific heteroscedastic)
function _gcop_arimoto_core(
    yfut::Vector{Float64},
    Cmat::Matrix{Float64},
    Xmat::Matrix{Float64},
    times::Vector{Int},
    q::Float64,
    h::Int,
    base::Float64;
    heteroscedastic_strata::Int = 0,
)
    n = length(yfut)
    dc = size(Cmat, 2); dx = size(Xmat, 2)
    n <= dc + dx + 3 && return (te = NaN, bias = NaN, te_deb = NaN, pval = NaN)

    uy = maximum(yfut) == minimum(yfut) ? zeros(Float64, n) : rank_normal_scores(yfut)
    uC = _col_rank_normal(Cmat)
    uX = _col_rank_normal(Xmat)
    inv_lb = 1.0 / log(base)
    L_hac = max(h - 1, floor(Int, 4.0 * (n / 100.0)^(2.0 / 9.0)))

    if heteroscedastic_strata <= 1
        fit = _nested_fwl_fit(uy, uC, uX)
        tol = 1e-13 * max(1.0, fit.y_ss)
        if fit.df1 == 0 || fit.df_ful <= 1 || fit.rss_red <= tol
            return (te = 0.0, bias = 0.0, te_deb = 0.0, pval = 1.0)
        end
        if fit.rss_ful <= tol
            return (te = Inf, bias = 0.0, te_deb = Inf, pval = 0.0)
        end
        te = max(0.0, 0.5 * log(fit.rss_red / fit.rss_ful) * inv_lb)
        bias = 0.5 * inv_lb * (_digamma_pure(0.5 * fit.df_red) - _digamma_pure(0.5 * fit.df_ful))
        te_deb = te - bias

        pval = if h == 1
            df1 = Float64(fit.df1); df2 = Float64(fit.df_ful)
            f_stat = ((fit.rss_red - fit.rss_ful) / df1) / (fit.rss_ful / df2)
            x_beta = df2 / (df2 + df1 * max(0.0, f_stat))
            _betainc_reg_pure(0.5 * df2, 0.5 * df1, x_beta)
        else
            W = _fwl_hac_wald_stat(fit.Qd, fit.gamma, fit.res_ful, times, L_hac)
            _gamma_sf(0.5 * fit.df1, 0.5 * max(0.0, W))
        end
        return (te = te, bias = bias, te_deb = te_deb, pval = pval)
    else
        # Stratum-specific nested OLS + exact heteroscedastic Arimoto–Rényi TE (continuous at q = 1)
        S = heteroscedastic_strata
        c1 = uC[:, 1]
        qs_cut = [quantile(c1, s / S) for s in 1:(S - 1)]
        a = (1.0 - q) / q

        Lr_raw = Vector{Float64}(undef, S)
        Lf_raw = Vector{Float64}(undef, S)
        Lr_deb = Vector{Float64}(undef, S)
        Lf_deb = Vector{Float64}(undef, S)
        ws = Vector{Float64}(undef, S)
        W_tot = 0.0
        df_tot = 0
        any_inf = false

        for s in 1:S
            lo = s == 1 ? -Inf : qs_cut[s - 1]
            hi = s == S ? Inf : qs_cut[s]
            idx = findall(v -> (s == 1 ? v <= hi : (s == S ? v > lo : (v > lo && v <= hi))), c1)
            ns = length(idx)
            ns <= dc + dx + 2 && return (te = NaN, bias = NaN, te_deb = NaN, pval = NaN)

            fit_s = _nested_fwl_fit(uy[idx], uC[idx, :], uX[idx, :])
            fit_s.df_ful <= 1 && return (te = NaN, bias = NaN, te_deb = NaN, pval = NaN)
            tol_s = 1e-13 * max(1.0, fit_s.y_ss)
            ws[s] = Float64(ns)

            if fit_s.df1 == 0 || fit_s.rss_red <= tol_s
                sd_r = sqrt(max(fit_s.rss_red, tol_s) / ns)
                Lr_raw[s] = log(sd_r); Lf_raw[s] = log(sd_r)
                Lr_deb[s] = log(sd_r); Lf_deb[s] = log(sd_r)
            elseif fit_s.rss_ful <= tol_s
                any_inf = true
                W_tot += Inf; df_tot += fit_s.df1
            else
                Lr_raw[s] = 0.5 * log(fit_s.rss_red / ns)
                Lf_raw[s] = 0.5 * log(fit_s.rss_ful / ns)
                # Exact Gaussian finite-sample Gamma/digamma unbiased log-SD shift
                Lr_deb[s] = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
                Lf_deb[s] = 0.5 * log(fit_s.rss_ful / fit_s.df_ful) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_ful), a)
                W_tot += _fwl_hac_wald_stat(fit_s.Qd, fit_s.gamma, fit_s.res_ful, times[idx], L_hac)
                df_tot += fit_s.df1
            end
        end

        any_inf && return (te = Inf, bias = 0.0, te_deb = Inf, pval = 0.0)
        ws ./= sum(ws)
        te_raw = _weighted_arimoto_sd_contrast(Lr_raw, Lf_raw, ws, a, inv_lb)
        te_deb = _weighted_arimoto_sd_contrast(Lr_deb, Lf_deb, ws, a, inv_lb)
        bias = te_raw - te_deb
        pval = df_tot == 0 ? 1.0 : _gamma_sf(0.5 * df_tot, 0.5 * max(0.0, W_tot))
        return (te = te_raw, bias = bias, te_deb = te_deb, pval = pval)
    end
end

# Rank-uniform [0, 1] marginal normalization for KSG-1 (q = 1)
function _col_rank_uniform(M::Matrix{Float64})
    n, d = size(M)
    out = Matrix{Float64}(undef, n, d)
    for j in 1:d
        p = sortperm(view(M, :, j))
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
# with Mesner–Shalizi (2020) exact tie/atomic-point handling and precomputed integer digamma table.
function _knn_ksg_cmi(Y::Matrix{Float64}, C::Matrix{Float64}, X::Matrix{Float64}, k_nn::Int, base::Float64)
    n = size(Y, 1)
    dy = size(Y, 2); dc = size(C, 2); dx = size(X, 2)
    psi_tbl = [_digamma_pure(Float64(i)) for i in 1:(n + 1)]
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
        n_c = 0; n_cy = 0; n_cx = 0
        if eps_i == 0.0
            # Mesner–Shalizi atomic/tie handling: count exact joint ties k0 and exact marginal ties
            k0 = 0
            for j in 1:n
                dists[j] == 0.0 && (k0 += 1)
            end
            for j in 1:n
                j == i && continue
                mc = 0.0
                for a in 1:dc; d = abs(C[i, a] - C[j, a]); d > mc && (mc = d); end
                mc == 0.0 || continue
                n_c += 1
                my = mc
                for a in 1:dy; d = abs(Y[i, a] - Y[j, a]); d > my && (my = d); end
                my == 0.0 && (n_cy += 1)
                mx = mc
                for a in 1:dx; d = abs(X[i, a] - X[j, a]); d > mx && (mx = d); end
                mx == 0.0 && (n_cx += 1)
            end
            acc += psi_tbl[k0 + 1] + psi_tbl[n_c + 1] - psi_tbl[n_cy + 1] - psi_tbl[n_cx + 1]
        else
            # Strict < eps_i neighbor counts
            for j in 1:n
                j == i && continue
                mc = 0.0
                for a in 1:dc; d = abs(C[i, a] - C[j, a]); d > mc && (mc = d); end
                mc < eps_i || continue
                n_c += 1
                my = mc
                for a in 1:dy; d = abs(Y[i, a] - Y[j, a]); d > my && (my = d); end
                my < eps_i && (n_cy += 1)
                mx = mc
                for a in 1:dx; d = abs(X[i, a] - X[j, a]); d > mx && (mx = d); end
                mx < eps_i && (n_cx += 1)
            end
            acc += psi_tbl[k_nn] + psi_tbl[n_c + 1] - psi_tbl[n_cy + 1] - psi_tbl[n_cx + 1]
        end
    end
    return (acc / n) / log(base)
end

# Exact Leonenko–Pronzato–Savani (2008) k-NN differential Rényi entropy (ℓ_∞ norm, unit ball vol 2^d)
function _knn_lps_renyi_entropy(Z::Matrix{Float64}, k_nn::Int, q::Float64, base::Float64)
    n, d = size(Z)
    dists = Vector{Float64}(undef, n)
    log_c = _lgamma_pure(Float64(k_nn)) - _lgamma_pure(Float64(k_nn) + 1.0 - q)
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
        rho = partialsort!(dists, k_nn)
        rho <= 0.0 && return NaN
        log_terms[i] = (1.0 - q) * (log_vol_pref + d * log(rho))
    end
    m_max = maximum(log_terms)
    log_mean = m_max + log(mean(exp.(log_terms .- m_max)))
    return (log_c + log_mean) / ((1.0 - q) * log(base))
end

# Pre-scaled k-NN cores (avoids re-ranking Y and C inside surrogate loops)
function _knn_ksg_from_scaled(uY::Matrix{Float64}, uC::Matrix{Float64}, uX::Matrix{Float64},
                              k_nn::Int, base::Float64)
    return _knn_ksg_cmi(uY, uC, uX, k_nn, base)
end

function _knn_jks_from_scaled(zY::Matrix{Float64}, zC::Matrix{Float64}, zX::Matrix{Float64},
                              q::Float64, k_nn::Int, base::Float64)
    if abs(q - 1.0) < 1e-10
        return _knn_ksg_cmi(zY, zC, zX, k_nn, base)
    end
    h_cy  = _knn_lps_renyi_entropy(hcat(zC, zY), k_nn, q, base)
    h_c   = _knn_lps_renyi_entropy(zC, k_nn, q, base)
    h_cxy = _knn_lps_renyi_entropy(hcat(zC, zX, zY), k_nn, q, base)
    h_cx  = _knn_lps_renyi_entropy(hcat(zC, zX), k_nn, q, base)
    return (h_cy - h_c) - (h_cxy - h_cx)
end

# Runge (2018) local C-neighborhood conditional permutation surrogate (preserves X-C dependence)
function _local_c_permutation(rng::AbstractRNG, C::Matrix{Float64}, k_perm::Int)
    n, d = size(C)
    kp = min(max(2, k_perm), n - 1)
    # Precompute k_perm nearest neighbors in C (ℓ_∞ norm)
    nbrs = Matrix{Int}(undef, n, kp)
    dists = Vector{Float64}(undef, n)
    idx_buf = collect(1:n)
    @inbounds for i in 1:n
        for j in 1:n
            if i == j
                dists[j] = Inf
            else
                m = 0.0
                for a in 1:d; dd = abs(C[i, a] - C[j, a]); dd > m && (m = dd); end
                dists[j] = m
            end
        end
        partialsortperm!(idx_buf, dists, 1:kp)
        for u in 1:kp
            nbrs[i, u] = idx_buf[u]
        end
    end
    # Restricted greedy permutation sampling without replacement inside local C-neighborhoods
    used = falses(n)
    perm = Vector{Int}(undef, n)
    order = randperm(rng, n)
    @inbounds for i in order
        # Collect unused neighbors
        cand = Int[]
        for u in 1:kp
            nb = nbrs[i, u]
            used[nb] || push!(cand, nb)
        end
        chosen = if !isempty(cand)
            cand[rand(rng, 1:length(cand))]
        else
            # Fallback: nearest unused point to i in C
            best_j = 0; best_d = Inf
            for j in 1:n
                used[j] && continue
                m = 0.0
                for a in 1:d; dd = abs(C[i, a] - C[j, a]); dd > m && (m = dd); end
                if m < best_d
                    best_d = m; best_j = j
                end
            end
            best_j
        end
        perm[i] = chosen
        used[chosen] = true
    end
    return perm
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
        surrogate_mode::Symbol=:auto,
        n_boot::Int=80,
        n_surr::Union{Nothing, Int}=nothing,
        block_len::Union{Nothing, Int}=nothing,
        level::Real=0.95,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> ContinuousTEResult

Estimate bin-free continuous-state transfer entropy `T(X -> Y | Y_past, Z_past)` directly on
continuous trajectories (with optional univariate vector or multivariate matrix confounder `z`):

- `method = :gaussian_copula` (default): Gaussian-copula Arimoto–Rényi TE on the rank-normal
  reference scale. Supports both homoscedastic (`heteroscedastic_strata <= 1`) and
  stratum-specific heteroscedastic (`heteroscedastic_strata >= 2`, continuous across `q = 1`)
  Arimoto–Rényi formulations, pivoted-QR rank safety, exact finite-sample Gaussian
  digamma/gamma debiasing, partial-`F` (`h == 1`, homoscedastic) or time-gap Newey–West HAC
  Wald (`h > 1` or stratified) `p`-values, and centered circular block-bootstrap CIs.
- `method = :knn`: Exact Frenzel–Pompe / Kraskov–Stögbauer–Grassberger (KSG-1) conditional
  mutual information for Shannon order `q = 1`, with Mesner–Shalizi exact tie handling,
  feasibility-checked contiguous delete-1-block jackknife SE/CIs, and Runge (2018) local
  `C`-neighborhood conditional permutation (`:local_perm`, default when `z !== nothing`) or
  circular-shift surrogates (`:circular_shift`).
- `method = :knn_jks`: Leonenko–Pronzato–Savani (2008) 4-entropy order-`q` differential
  **Jizba–Kleinert–Shefaat (JKS)** Rényi transfer entropy on continuous z-scored coordinates
  (avoiding empirical rank-lattice spacing bias; requires `k_nn > q - 1`, finite variance
  requires `k_nn > 2(q - 1)`). Unlike Arimoto–Rényi TE, JKS differential Rényi TE for `q != 1`
  uses escort weighting and can be negative or nonzero under conditional independence.
"""
function continuous_arimoto_te(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector, AbstractMatrix} = nothing,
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
    surrogate_mode::Symbol = :auto,
    n_boot::Int = 80,
    n_surr::Union{Nothing, Int} = nothing,
    block_len::Union{Nothing, Int} = nothing,
    level::Real = 0.95,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    method in (:gaussian_copula, :knn, :knn_jks) ||
        throw(ArgumentError("method must be :gaussian_copula, :knn, or :knn_jks (got :$method)."))
    surrogate_mode in (:auto, :circular_shift, :local_perm) ||
        throw(ArgumentError("surrogate_mode must be :auto, :circular_shift, or :local_perm."))
    n_boot >= 0 || throw(ArgumentError("n_boot must be >= 0."))
    ns = n_surr === nothing ? (method === :gaussian_copula ? 0 : 49) : n_surr
    ns >= 0 || throw(ArgumentError("n_surr must be >= 0."))
    heteroscedastic_strata >= 0 || throw(ArgumentError("heteroscedastic_strata must be >= 0."))
    if method !== :gaussian_copula && heteroscedastic_strata > 0
        throw(ArgumentError("heteroscedastic_strata is only supported for method = :gaussian_copula."))
    end
    if method === :knn && abs(qf - 1.0) > 1e-10
        throw(ArgumentError(
            "method = :knn implements exact Frenzel–Pompe / KSG-1 conditional mutual information for q = 1 only. " *
            "For order-q != 1 differential Jizba–Kleinert–Shefaat Rényi TE use method = :knn_jks, " *
            "or for genuine continuous-state Arimoto–Rényi TE use method = :gaussian_copula with heteroscedastic_strata >= 2."
        ))
    end
    if method in (:knn, :knn_jks)
        (k_nn >= 2 && Float64(k_nn) > qf - 1.0) ||
            throw(ArgumentError("For method = :$method, k_nn must be >= 2 and strictly > q - 1 (got k_nn=$k_nn, q=$qf)."))
    end
    if block_len !== nothing && block_len < 1
        throw(ArgumentError("block_len must be >= 1 (got $block_len)."))
    end

    yfut, Cmat, Xmat, valid_t = _build_continuous_matrices(x, y; z, k, l, m, h, target_lag, τx, τy, τz)
    n = length(yfut)
    min_n = method === :gaussian_copula ? (size(Cmat, 2) + size(Xmat, 2) + 6) : max(20, k_nn + 6)
    if n < min_n
        return ContinuousTEResult(NaN, NaN, NaN, NaN, (NaN, NaN), NaN, qf, h, n, method, lvl, bf)
    end
    if block_len !== nothing && block_len >= n
        throw(ArgumentError("block_len ($block_len) must be strictly less than effective sample size ($n)."))
    end

    span = h + max(target_lag + (k - 1) * τy, (l - 1) * τx)
    blk = block_len === nothing ? max(2, min(div(n, 4), max(span, round(Int, n^(1.0 / 3.0))))) : block_len

    if method === :gaussian_copula
        core = _gcop_arimoto_core(yfut, Cmat, Xmat, valid_t, qf, h, bf;
                                  heteroscedastic_strata = heteroscedastic_strata)
        te_raw = core.te
        bias_val = core.bias
        te_deb = core.te_deb
        pval = core.pval

        if ns > 0 && isfinite(te_raw)
            svals = Float64[]
            sizehint!(svals, ns)
            use_local = (surrogate_mode === :local_perm) || (surrogate_mode === :auto && z !== nothing)
            min_sh = max(1, min(div(n, 5), max(2 * h, span + 1)))
            uC_s = use_local ? _col_rank_normal(Cmat) : Matrix{Float64}(undef, 0, 0)
            k_perm = max(5, min(15, div(n, 10)))
            for _ in 1:ns
                Xsh = if use_local
                    Xmat[_local_c_permutation(rng, uC_s, k_perm), :]
                else
                    circshift(Xmat, (rand(rng, min_sh:(n - min_sh)), 0))
                end
                sc = _gcop_arimoto_core(yfut, Cmat, Xsh, valid_t, qf, h, bf;
                                        heteroscedastic_strata = heteroscedastic_strata)
                isfinite(sc.te) && push!(svals, sc.te)
            end
            if !isempty(svals)
                pval = (1 + count(>=(te_raw), svals)) / (length(svals) + 1)
            end
        end

        if n_boot >= 10 && isfinite(te_deb)
            bvals = Float64[]
            sizehint!(bvals, n_boot)
            for _ in 1:n_boot
                idx = _circ_block_indices(rng, n, blk)
                # Use synthetic contiguous pseudo-time inside bootstrap replicate
                bc = _gcop_arimoto_core(yfut[idx], Cmat[idx, :], Xmat[idx, :], collect(1:n), qf, h, bf;
                                        heteroscedastic_strata = heteroscedastic_strata)
                isfinite(bc.te) && push!(bvals, bc.te)
            end
            se = length(bvals) >= 2 ? std(bvals) : NaN
            α2 = 0.5 * (1.0 - lvl)
            # Bias-centered percentile interval (avoids double-biasing bootstrap replicates)
            if length(bvals) >= 5
                shift = te_deb - mean(bvals)
                ci = (quantile(bvals, α2) + shift, quantile(bvals, 1.0 - α2) + shift)
            else
                ci = (NaN, NaN)
            end
        else
            se = NaN; ci = (NaN, NaN)
        end
        return ContinuousTEResult(te_raw, bias_val, te_deb, se, ci, pval, qf, h, n, method, lvl, bf)
    else
        # Pre-scale coordinates once (rank-uniform for KSG-1 q=1; continuous z-score for LPS q!=1)
        Y_col = reshape(yfut, n, 1)
        sY = method === :knn ? _col_rank_uniform(Y_col) : _col_zscore(Y_col)
        sC = method === :knn ? _col_rank_uniform(Cmat)  : _col_zscore(Cmat)
        sX = method === :knn ? _col_rank_uniform(Xmat)  : _col_zscore(Xmat)

        eval_fn = (Ya, Ca, Xa) -> (method === :knn ?
            _knn_ksg_from_scaled(Ya, Ca, Xa, k_nn, bf) :
            _knn_jks_from_scaled(Ya, Ca, Xa, qf, k_nn, bf))

        te_raw = eval_fn(sY, sC, sX)

        if ns > 0 && isfinite(te_raw)
            use_local = (surrogate_mode === :local_perm) || (surrogate_mode === :auto && z !== nothing)
            min_sh = max(1, min(div(n, 5), max(2 * h, span + 1)))
            k_perm = max(5, min(15, div(n, 10)))
            svals = Float64[]
            sizehint!(svals, ns)
            for _ in 1:ns
                sX_sh = if use_local
                    sX[_local_c_permutation(rng, sC, k_perm), :]
                else
                    circshift(sX, (rand(rng, min_sh:(n - min_sh)), 0))
                end
                v = eval_fn(sY, sC, sX_sh)
                isfinite(v) && push!(svals, v)
            end
            surr_mean = isempty(svals) ? NaN : mean(svals)
            te_deb = isfinite(surr_mean) ? (te_raw - surr_mean) : te_raw
            pval = isempty(svals) ? NaN : (1 + count(>=(te_raw), svals)) / (length(svals) + 1)
        else
            surr_mean = NaN
            te_deb = te_raw
            pval = NaN
        end

        se = NaN; ci = (NaN, NaN)
        if n_boot >= 6 && isfinite(te_raw)
            # Contiguous delete-1-block jackknife with strict neighborhood feasibility check:
            # every delete-1 subset must retain strictly > k_nn points (n - cld(n, G) > k_nn)
            G_cand = min(max(6, div(n, max(2, blk))), max(6, min(n_boot, 24)))
            # Increase G (smaller dropped blocks) if needed, up to n - k_nn - 1 >= 6
            while G_cand <= min(n, 64) && (n - cld(n, G_cand)) <= k_nn
                G_cand += 1
            end
            if (n - cld(n, G_cand)) > k_nn && G_cand >= 4
                jvals = Float64[]
                sizehint!(jvals, G_cand)
                for g in 1:G_cand
                    lo = div((g - 1) * n, G_cand) + 1
                    hi = div(g * n, G_cand)
                    keep = vcat(collect(1:(lo - 1)), collect((hi + 1):n))
                    length(keep) <= k_nn && continue
                    v = eval_fn(sY[keep, :], sC[keep, :], sX[keep, :])
                    isfinite(v) && push!(jvals, v)
                end
                if length(jvals) >= 4
                    G_eff = length(jvals)
                    jm = mean(jvals)
                    se = sqrt(((G_eff - 1.0) / G_eff) * sum(abs2, jvals .- jm))
                    tcrit = _t_quantile_pure(0.5 + 0.5 * lvl, Float64(G_eff - 1))
                    center = isfinite(te_deb) ? te_deb : te_raw
                    ci = (center - tcrit * se, center + tcrit * se)
                end
            end
        end
        return ContinuousTEResult(te_raw, surr_mean, te_deb, se, ci, pval, qf, h, n, method, lvl, bf)
    end
end

# -------------------------------------------------------------------------
# 2. Continuous-Time Point-Process TE (Spinney–Prokopenko–Lizier 2017 Hawkes)
# -------------------------------------------------------------------------
"""
    PointProcessTEResult

Result of `point_process_te`: parametric exponential-kernel Hawkes likelihood-ratio
transfer entropy rate (Spinney–Prokopenko–Lizier 2017) on raw continuous-time event
timestamps `(tx, ty)` (optionally conditioned on additional event stream(s) `tz`):
- `te_rate`: fitted Hawkes transfer entropy rate `(ℓ_full - ℓ_red) / (T ln b)` (in `base` units per unit time)
- `te_per_event`: transfer entropy per target event (`te_rate * duration / n_y`)
- `effective_te_rate`: surrogate-bias-corrected TE rate (`te_rate - mean(surrogate_rates)`)
- `lrt_stat`: exact profile likelihood-ratio statistic `2 * (max_β ℓ_full(β) - max_β ℓ_red(β))`
- `pvalue_lrt`: analytical boundary-corrected Wilks `p`-value (`0.5 * P(χ²_1 >= lrt)`) when `betas` is a single fixed decay rate; `NaN` when `length(betas) > 1` (use `pvalue_surrogate` for grid-calibrated inference)
- `pvalue_surrogate`: circular event-shift surrogate `p`-value with full `betas` re-optimization (`NaN` if `n_surr == 0`)
- `beta`: selected exponential decay rate maximizing the full model
- `beta_red`: selected exponential decay rate maximizing the reduced model
- `mu_full`: estimated baseline target intensity (events per unit time)
- `branching_yy`, `branching_yx`: estimated self-excitation and `X -> Y` cross-excitation branching ratios
- `converged`: `true` if both full and reduced Hawkes EM optimizations satisfied KKT stationarity tolerance
"""
struct PointProcessTEResult
    te_rate::Float64
    te_per_event::Float64
    effective_te_rate::Float64
    lrt_stat::Float64
    pvalue_lrt::Float64
    pvalue_surrogate::Float64
    beta::Float64
    beta_red::Float64
    mu_full::Float64
    branching_yy::Float64
    branching_yx::Float64
    n_x::Int
    n_y::Int
    duration::Float64
    base::Float64
    converged::Bool
end

function Base.show(io::IO, r::PointProcessTEResult)
    @printf(io,
            "PointProcessTEResult(n_x=%d, n_y=%d, T=%.1f, β=%.3g | rate=%.5f, /event=%.4f, α_yx=%.3f, p_LRT=%.4g, p_surr=%.4g%s)",
            r.n_x, r.n_y, r.duration, r.beta, r.te_rate, r.te_per_event,
            r.branching_yx, r.pvalue_lrt, r.pvalue_surrogate,
            r.converged ? "" : " [unconverged]")
end

"""
    MultivariatePointProcessResult

Directed `M × M` continuous-time Hawkes point-process transfer entropy network returned by
`multivariate_point_process_te`:
- `names`: stream labels (length `M`)
- `te_rate`, `te_per_event`, `effective_te_rate`: `M × M` matrices (`[i, j]` is `i -> j`)
- `branching`: `M × M` estimated cross-excitation branching ratios (`[i, j]` is `α_{j <- i}`)
- `pvalue_lrt`, `pvalue_surrogate`: `M × M` `p`-value matrices
- `beta`: `M × M` selected full-model decay rates
- `n_events`: event count per stream inside `[t_start, t_end]`
- `duration`, `conditional`, `base`
"""
struct MultivariatePointProcessResult
    names::Vector{String}
    te_rate::Matrix{Float64}
    te_per_event::Matrix{Float64}
    effective_te_rate::Matrix{Float64}
    branching::Matrix{Float64}
    pvalue_lrt::Matrix{Float64}
    pvalue_surrogate::Matrix{Float64}
    beta::Matrix{Float64}
    n_events::Vector{Int}
    duration::Float64
    conditional::Bool
    base::Float64
end

function Base.show(io::IO, r::MultivariatePointProcessResult)
    @printf(io,
            "MultivariatePointProcessResult(M=%d, T=%.1f, conditional=%s, max_rate=%.5f)",
            length(r.names), r.duration, string(r.conditional), maximum(r.te_rate))
end

# Exact O(n_src + n_y) normalized exponential-kernel feature vector on unit interval u ∈ [0, 1]
# with pre-window warm-up (u < 0) and exact batching for simultaneous tied target events!
function _hawkes_self_feature_unit(u_pre::Vector{Float64}, u_in::Vector{Float64}, beta_u::Float64)
    ny = length(u_in)
    ry = zeros(Float64, ny)

    # Warm-up kernel state at u = 0 from pre-window events u_pre < 0
    acc_pre = 0.0
    @inbounds for u in u_pre
        acc_pre += beta_u * exp(beta_u * u) # u < 0
    end

    # Self-excitation recursion with exact simultaneous-tie batching (no lag-0 self-excitation)
    acc = acc_pre
    t_prev = 0.0
    i = 1
    @inbounds while i <= ny
        ui = u_in[i]
        acc *= exp(-beta_u * (ui - t_prev))
        t_prev = ui
        # All simultaneous target events at timestamp ui share the strictly-earlier state acc
        i2 = i
        while i2 < ny && u_in[i2 + 1] == ui
            i2 += 1
        end
        for u in i:i2
            ry[u] = acc
        end
        acc += (i2 - i + 1) * beta_u
        i = i2 + 1
    end

    # Exact compensator integral ∫_0^1 R(u) du using -expm1 for full precision
    int_pre = acc_pre > 0.0 ? (acc_pre / beta_u) * (-expm1(-beta_u)) : 0.0
    int_in = 0.0
    @inbounds for u in u_in
        int_in += -expm1(-beta_u * max(0.0, 1.0 - u))
    end
    return ry, int_pre + int_in
end

function _hawkes_cross_feature_unit(src_pre::Vector{Float64}, src_in::Vector{Float64},
                                    u_y::Vector{Float64}, beta_u::Float64)
    ny = length(u_y); ns = length(src_in)
    rx = zeros(Float64, ny)

    acc_pre = 0.0
    @inbounds for u in src_pre
        acc_pre += beta_u * exp(beta_u * u)
    end

    acc = acc_pre
    t_prev = 0.0
    ix = 1
    @inbounds for j in 1:ny
        uj = u_y[j]
        while ix <= ns && src_in[ix] < uj
            ux = src_in[ix]
            acc = exp(-beta_u * (ux - t_prev)) * acc + beta_u
            t_prev = ux
            ix += 1
        end
        acc *= exp(-beta_u * (uj - t_prev))
        t_prev = uj
        rx[j] = acc
    end

    int_pre = acc_pre > 0.0 ? (acc_pre / beta_u) * (-expm1(-beta_u)) : 0.0
    int_in = 0.0
    @inbounds for u in src_in
        int_in += -expm1(-beta_u * max(0.0, 1.0 - u))
    end
    return rx, int_pre + int_in
end

# Log-likelihood and KKT residuals on unit interval T = 1 for λ_j = μ + ∑_p α_p R[j, p]
function _hawkes_ll_kkt(R::Matrix{Float64}, A::Vector{Float64}, mu::Float64, alpha::Vector{Float64})
    ny, P = size(R)
    ll = 0.0
    g_mu = -1.0
    g_a = copy(A) .* (-1.0)
    @inbounds for j in 1:ny
        lam = mu
        for p in 1:P
            lam += alpha[p] * R[j, p]
        end
        lam <= 0.0 && return (ll = -Inf, kkt = Inf)
        ll += log(lam)
        inv_l = 1.0 / lam
        g_mu += inv_l
        for p in 1:P
            g_a[p] += R[j, p] * inv_l
        end
    end
    ll -= mu
    @inbounds for p in 1:P
        ll -= alpha[p] * A[p]
    end
    # Relative KKT residual normalized by ny
    scale = max(1.0, Float64(ny))
    kkt = mu > 1e-12 ? abs(g_mu) / scale : max(0.0, g_mu) / scale
    @inbounds for p in 1:P
        rp = alpha[p] > 1e-10 ? abs(g_a[p]) : max(0.0, g_a[p])
        rp /= scale
        rp > kkt && (kkt = rp)
    end
    return (ll = ll, kkt = kkt)
end

# Single Veen–Schoenberg EM step on unit interval T = 1
function _hawkes_em_step(R::Matrix{Float64}, A::Vector{Float64}, mu::Float64, alpha::Vector{Float64})
    ny, P = size(R)
    s_mu = 0.0
    s_a = zeros(Float64, P)
    @inbounds for j in 1:ny
        lam = mu
        for p in 1:P
            lam += alpha[p] * R[j, p]
        end
        lam = max(lam, 1e-300)
        inv_l = 1.0 / lam
        s_mu += mu * inv_l
        for p in 1:P
            s_a[p] += alpha[p] * R[j, p] * inv_l
        end
    end
    mu_new = max(s_mu, 1e-300)
    a_new = Vector{Float64}(undef, P)
    @inbounds for p in 1:P
        a_new[p] = A[p] > 0.0 ? max(s_a[p] / A[p], 0.0) : 0.0
    end
    return mu_new, a_new
end

# Scale-invariant SQUAREM-accelerated Veen–Schoenberg EM on unit interval T = 1
# Supports arbitrary P >= 1 nonnegative excitation basis columns with KKT verification.
function _fit_hawkes_multi_em(
    R::Matrix{Float64},
    A::Vector{Float64};
    init_mu::Union{Nothing, Float64} = nothing,
    init_alpha::Union{Nothing, Vector{Float64}} = nothing,
    max_iter::Int = 400,
    kkt_tol::Float64 = 1e-6,
)
    ny, P = size(R)
    mu = init_mu === nothing ? max(0.5 * Float64(ny), 1e-6) : max(init_mu, 1e-12)
    alpha = init_alpha === nothing ? fill(0.2 / max(1, P), P) : copy(init_alpha)
    for p in 1:P
        A[p] <= 0.0 && (alpha[p] = 0.0)
    end

    st = _hawkes_ll_kkt(R, A, mu, alpha)
    ll = st.ll
    kkt = st.kkt
    kkt <= kkt_tol && return (ll = ll, mu = mu, alpha = alpha, converged = true, kkt = kkt)

    for _ in 1:max_iter
        # Two EM steps for SQUAREM extrapolation
        mu1, a1 = _hawkes_em_step(R, A, mu, alpha)
        mu2, a2 = _hawkes_em_step(R, A, mu1, a1)

        r_mu = mu1 - mu
        v_mu = (mu2 - mu1) - r_mu
        r_sq = r_mu * r_mu
        v_sq = v_mu * v_mu
        @inbounds for p in 1:P
            rp = a1[p] - alpha[p]
            vp = (a2[p] - a1[p]) - rp
            r_sq += rp * rp
            v_sq += vp * vp
        end

        accepted_sq = false
        if v_sq > 1e-30 && r_sq > 1e-30
            step = -max(1.0, min(50.0, sqrt(r_sq / v_sq)))
            mu_sq = mu - 2.0 * step * r_mu + step * step * v_mu
            a_sq = Vector{Float64}(undef, P)
            feas = mu_sq > 0.0 && isfinite(mu_sq)
            if feas
                @inbounds for p in 1:P
                    val = alpha[p] - 2.0 * step * (a1[p] - alpha[p]) + step * step * ((a2[p] - a1[p]) - (a1[p] - alpha[p]))
                    a_sq[p] = max(0.0, val)
                    isfinite(a_sq[p]) || (feas = false; break)
                end
            end
            if feas
                # Safeguard with one stabilizing EM step
                mu_try, a_try = _hawkes_em_step(R, A, mu_sq, a_sq)
                st_try = _hawkes_ll_kkt(R, A, mu_try, a_try)
                st2 = _hawkes_ll_kkt(R, A, mu2, a2)
                if st_try.ll >= st2.ll
                    mu, alpha, ll, kkt = mu_try, a_try, st_try.ll, st_try.kkt
                    accepted_sq = true
                else
                    mu, alpha, ll, kkt = mu2, a2, st2.ll, st2.kkt
                    accepted_sq = true
                end
            end
        end
        if !accepted_sq
            st2 = _hawkes_ll_kkt(R, A, mu2, a2)
            mu, alpha, ll, kkt = mu2, a2, st2.ll, st2.kkt
        end
        kkt <= kkt_tol && return (ll = ll, mu = mu, alpha = alpha, converged = true, kkt = kkt)
    end
    return (ll = ll, mu = mu, alpha = alpha, converged = (kkt <= 10.0 * kkt_tol), kkt = kkt)
end

"""
    simulate_hawkes_network(
        T::Real,
        μ::AbstractVector{<:Real},
        A::AbstractMatrix{<:Real};
        β::Real=1.0,
        burnin::Real=0.0,
        check_stability::Bool=true,
        rng::AbstractRNG=Random.default_rng(),
    ) -> Vector{Vector{Float64}}

Simulate an `M`-node coupled continuous-time exponential-kernel Hawkes network on `[0, T]`
using Ogata's exact thinning algorithm, where `A[j, i]` is the dimensionless branching ratio
for excitation from source node `i` to target node `j` (`λ_j(t) = μ_j + ∑_i A[j, i] R_i(t)`).
Checks stationarity (`spectral_radius(A) < 1`) when `check_stability = true`, and supports an
optional pre-window `burnin >= 0` discarded prior to shifting events into `[0, T]`.
"""
function simulate_hawkes_network(
    T::Real,
    μ::AbstractVector{<:Real},
    A::AbstractMatrix{<:Real};
    β::Real = 1.0,
    burnin::Real = 0.0,
    check_stability::Bool = true,
    rng::AbstractRNG = Random.default_rng(),
)
    Tf = Float64(T); bf = Float64(β); b_in = Float64(burnin)
    (isfinite(Tf) && Tf > 0.0) || throw(ArgumentError("T must be finite and > 0."))
    (isfinite(bf) && bf > 0.0) || throw(ArgumentError("β must be finite and > 0."))
    (isfinite(b_in) && b_in >= 0.0) || throw(ArgumentError("burnin must be finite and >= 0."))

    M = length(μ)
    M >= 1 || throw(ArgumentError("μ must be non-empty."))
    size(A) == (M, M) || throw(DimensionMismatch("A must be $(M) × $(M) (got $(size(A)))."))
    muf = Float64.(μ)
    Af = Float64.(A)
    all(v -> isfinite(v) && v >= 0.0, muf) || throw(ArgumentError("All μ entries must be finite and >= 0."))
    all(v -> isfinite(v) && v >= 0.0, Af) || throw(ArgumentError("All A entries must be finite and >= 0."))

    if check_stability
        rho = maximum(abs.(eigvals(Af)))
        rho < 1.0 || throw(ArgumentError("Hawkes excitation matrix A is not stationary: spectral radius ρ(A) = $(round(rho; digits=4)) >= 1. Set check_stability=false to override."))
    end

    T_tot = Tf + b_in
    events = [Float64[] for _ in 1:M]
    R = zeros(Float64, M)
    lams = zeros(Float64, M)
    t = 0.0
    while t < T_tot
        lam_bar = 0.0
        @inbounds for j in 1:M
            s = muf[j]
            for i in 1:M
                s += Af[j, i] * R[i]
            end
            lams[j] = s
            lam_bar += s
        end
        isfinite(lam_bar) || throw(OverflowError("Non-finite Hawkes intensity encountered during simulation."))
        iszero(lam_bar) && break
        dt = randexp(rng) / lam_bar
        t_next = t + dt
        (t_next >= T_tot || t_next == t) && break
        t = t_next
        decay = exp(-bf * dt)
        @inbounds for i in 1:M
            R[i] *= decay
        end
        u2 = rand(rng) * lam_bar
        cum = 0.0
        @inbounds for j in 1:M
            s = muf[j]
            for i in 1:M
                s += Af[j, i] * R[i]
            end
            cum += s
            if u2 < cum
                if t >= b_in
                    push!(events[j], t - b_in)
                end
                R[j] += bf
                break
            end
        end
    end
    return events
end

"""
    simulate_hawkes_pair(
        T::Real;
        μx::Real=0.4, μy::Real=0.3,
        αxx::Real=0.25, αyy::Real=0.25,
        αyx::Real=0.45, αxy::Real=0.0,
        β::Real=1.0,
        burnin::Real=0.0,
        check_stability::Bool=true,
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
    burnin::Real = 0.0,
    check_stability::Bool = true,
    rng::AbstractRNG = Random.default_rng(),
)
    ev = simulate_hawkes_network(
        T, Float64[μx, μy], Float64[αxx αxy; αyx αyy];
        β = β, burnin = burnin, check_stability = check_stability, rng = rng,
    )
    return (tx = ev[1], ty = ev[2])
end

# Normalize optional conditioning event stream(s) tz into Vector{Vector{Float64}}
function _normalize_tz(tz)
    tz === nothing && return Vector{Float64}[]
    if tz isa AbstractVector{<:Real}
        all(t -> isfinite(Float64(t)), tz) || throw(ArgumentError("All tz timestamps must be finite."))
        return [sort(Float64.(tz))]
    elseif tz isa AbstractVector{<:AbstractVector{<:Real}}
        out = Vector{Vector{Float64}}(undef, length(tz))
        for (i, s) in enumerate(tz)
            all(t -> isfinite(Float64(t)), s) || throw(ArgumentError("All tz[$i] timestamps must be finite."))
            out[i] = sort(Float64.(s))
        end
        return out
    else
        throw(ArgumentError("tz must be nothing, a vector of timestamps, or a vector of timestamp vectors."))
    end
end

"""
    point_process_te(
        tx::AbstractVector{<:Real},
        ty::AbstractVector{<:Real};
        tz=nothing,
        t_start::Union{Nothing, Real}=nothing,
        t_end::Union{Nothing, Real}=nothing,
        betas::Union{Nothing, AbstractVector{<:Real}}=nothing,
        n_surr::Int=99,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> PointProcessTEResult

Compute parametric continuous-time Hawkes likelihood-ratio transfer entropy rate
(Spinney–Prokopenko–Lizier 2017) from source event timestamps `tx` to target event
timestamps `ty` on `[t_start, t_end]`, optionally conditioned on confounding event
stream(s) `tz` (either a single vector of timestamps or a vector of timestamp vectors).

Fits globally concave exponential-kernel Hawkes conditional intensities `λ_{Y|Y,Z}` and
`λ_{Y|Y,Z,X}` in time-unit-invariant coordinates via SQUAREM-accelerated Veen–Schoenberg EM
with KKT convergence verification, exact batching for tied timestamps, and pre-window event
warm-up when events precede `t_start`. When `betas` contains multiple candidate decay rates,
both reduced and full models are profiled independently over `betas`, `pvalue_lrt` is
reported as `NaN` to prevent Davies/look-elsewhere inflation, and `pvalue_surrogate`
re-optimizes the full `betas` grid inside every circular event-shift surrogate.

Note: `te_rate` is a parametric Hawkes Granger-type TE estimator; under model misspecification
of the marginalized reduced intensity `λ_{Y|Y,Z}`, the asymptotic limit equals true TE plus
the reduced-model KL divergence rate.
"""
function point_process_te(
    tx::AbstractVector{<:Real},
    ty::AbstractVector{<:Real};
    tz = nothing,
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
    tz_list = _normalize_tz(tz)

    tx_s = sort(Float64.(tx))
    ty_s = sort(Float64.(ty))
    if isempty(ty_s) || length(ty_s) < 5 || isempty(tx_s)
        return PointProcessTEResult(NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
                                    length(tx_s), length(ty_s), NaN, bf, false)
    end

    t0 = t_start === nothing ? min(tx_s[1], ty_s[1]) : Float64(t_start)
    t1 = t_end === nothing ? max(tx_s[end], ty_s[end]) : Float64(t_end)
    (isfinite(t0) && isfinite(t1) && t1 > t0) ||
        throw(ArgumentError("t_start and t_end must be finite with t_end > t_start."))
    T = t1 - t0
    isfinite(T) && T > 0.0 || throw(ArgumentError("Observation duration T = t_end - t_start must be finite and > 0."))

    # Partition into pre-window warm-up events (t < t0) and in-window events (t0 <= t <= t1),
    # normalized to dimensionless unit time u = (t - t0) / T ∈ [0, 1]
    uy_pre = Float64[(t - t0) / T for t in ty_s if t < t0]
    uy_in  = Float64[(t - t0) / T for t in ty_s if t0 <= t <= t1]
    ux_pre = Float64[(t - t0) / T for t in tx_s if t < t0]
    ux_in  = Float64[(t - t0) / T for t in tx_s if t0 <= t <= t1]
    uz_pre = [Float64[(t - t0) / T for t in zs if t < t0] for zs in tz_list]
    uz_in  = [Float64[(t - t0) / T for t in zs if t0 <= t <= t1] for zs in tz_list]

    nx = length(ux_in); ny = length(uy_in); nz = length(tz_list)
    if ny < 5 || nx < 2
        return PointProcessTEResult(NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
                                    nx, ny, T, bf, false)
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

    # Precompute reduced features (Y self + optional Z streams) at each β in beta_grid
    # so both reduced MLE and full-grid surrogates reuse them cleanly
    nb = length(beta_grid)
    R_red_cache = Vector{Matrix{Float64}}(undef, nb)
    A_red_cache = Vector{Vector{Float64}}(undef, nb)
    red_fits = Vector{NamedTuple}(undef, nb)

    best_red_ll = -Inf
    best_beta_red = beta_grid[1]
    best_red_conv = false

    best_full_ll = -Inf
    best_beta_full = beta_grid[1]
    best_full_fit = nothing

    for (bi, b) in enumerate(beta_grid)
        bu = b * T
        ry, int_y = _hawkes_self_feature_unit(uy_pre, uy_in, bu)
        R_red = Matrix{Float64}(undef, ny, 1 + nz)
        A_red = Vector{Float64}(undef, 1 + nz)
        R_red[:, 1] .= ry
        A_red[1] = int_y
        for c in 1:nz
            rz, int_z = _hawkes_cross_feature_unit(uz_pre[c], uz_in[c], uy_in, bu)
            R_red[:, 1 + c] .= rz
            A_red[1 + c] = int_z
        end
        R_red_cache[bi] = R_red
        A_red_cache[bi] = A_red

        f_red = _fit_hawkes_multi_em(R_red, A_red)
        red_fits[bi] = f_red
        if f_red.ll > best_red_ll
            best_red_ll = f_red.ll
            best_beta_red = b
            best_red_conv = f_red.converged
        end

        rx, int_x = _hawkes_cross_feature_unit(ux_pre, ux_in, uy_in, bu)
        R_ful = hcat(R_red, rx)
        A_ful = vcat(A_red, int_x)
        # Warm-start full EM from reduced MLE + small α_yx = 1e-2 (guarantees nesting!)
        f_ful = _fit_hawkes_multi_em(R_ful, A_ful; init_mu = f_red.mu,
                                     init_alpha = vcat(f_red.alpha, 1e-2))
        # Explicit nesting safeguard: boundary α_yx = 0 is always feasible
        if f_red.ll > f_ful.ll
            f_ful = (ll = f_red.ll, mu = f_red.mu, alpha = vcat(f_red.alpha, 0.0),
                     converged = f_red.converged, kkt = f_red.kkt)
        end
        if f_ful.ll > best_full_ll
            best_full_ll = f_ful.ll
            best_beta_full = b
            best_full_fit = f_ful
        end
    end

    # Profile log-likelihood ratio: max_β ℓ_full(β) - max_β ℓ_red(β) >= 0
    dl = max(0.0, best_full_ll - best_red_ll)
    inv_lb = 1.0 / log(bf)
    te_rate = (dl / T) * inv_lb
    te_per_event = (dl / ny) * inv_lb
    lrt = 2.0 * dl
    # Analytical 50:50 boundary Wilks p-value is valid only for fixed β (no β-selection Davies inflation)
    pval_lrt = if nb == 1
        lrt <= 1e-12 ? 1.0 : 0.5 * _gamma_sf(0.5, 0.5 * lrt)
    else
        NaN
    end

    # Circular event-time shift surrogate null WITH full β-grid re-optimization!
    if n_surr > 0
        empty_pre = Float64[]
        surr_rates = Vector{Float64}(undef, n_surr)
        for s in 1:n_surr
            shift_u = 0.1 + 0.8 * rand(rng)
            ux_sh = sort([mod(u + shift_u, 1.0) for u in ux_in])
            s_best_ll = best_red_ll
            for (bi, b) in enumerate(beta_grid)
                bu = b * T
                rx_s, int_x_s = _hawkes_cross_feature_unit(empty_pre, ux_sh, uy_in, bu)
                R_s = hcat(R_red_cache[bi], rx_s)
                A_s = vcat(A_red_cache[bi], int_x_s)
                fr = red_fits[bi]
                f_s = _fit_hawkes_multi_em(R_s, A_s; init_mu = fr.mu,
                                           init_alpha = vcat(fr.alpha, 1e-2))
                f_s.ll > s_best_ll && (s_best_ll = f_s.ll)
            end
            surr_rates[s] = (max(0.0, s_best_ll - best_red_ll) / T) * inv_lb
        end
        eff_rate = te_rate - mean(surr_rates)
        pval_surr = (1 + count(>=(te_rate), surr_rates)) / (n_surr + 1)
    else
        eff_rate = te_rate
        pval_surr = NaN
    end

    mu_orig = best_full_fit.mu / T
    ayy_est = best_full_fit.alpha[1]
    ayx_est = best_full_fit.alpha[end]
    conv_ok = best_full_fit.converged && best_red_conv

    return PointProcessTEResult(
        te_rate, te_per_event, eff_rate, lrt, pval_lrt, pval_surr,
        best_beta_full, best_beta_red, mu_orig, ayy_est, ayx_est,
        nx, ny, T, bf, conv_ok,
    )
end

"""
    multivariate_point_process_te(
        streams::AbstractVector{<:AbstractVector{<:Real}};
        names=nothing,
        conditional::Bool=true,
        t_start::Union{Nothing, Real}=nothing,
        t_end::Union{Nothing, Real}=nothing,
        betas::Union{Nothing, AbstractVector{<:Real}}=nothing,
        n_surr::Int=49,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> MultivariatePointProcessResult

Compute the directed `M × M` continuous-time Hawkes transfer entropy network across `M`
event timestamp streams. Entry `[i, j]` measures `streams[i] -> streams[j]`. When
`conditional = true` (default) and `M >= 3`, each directed edge `i -> j` is conditioned on
all remaining `M - 2` streams to separate direct excitation from common-driver confounding.
"""
function multivariate_point_process_te(
    streams::AbstractVector{<:AbstractVector{<:Real}};
    names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    conditional::Bool = true,
    t_start::Union{Nothing, Real} = nothing,
    t_end::Union{Nothing, Real} = nothing,
    betas::Union{Nothing, AbstractVector{<:Real}} = nothing,
    n_surr::Int = 49,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    M = length(streams)
    M >= 2 || throw(ArgumentError("streams must contain at least 2 event streams (got $M)."))
    lbls = names === nothing ? ["S$i" for i in 1:M] : String.(names)
    length(lbls) == M || throw(DimensionMismatch("names length ($(length(lbls))) must match number of streams ($M)."))

    sorted = [sort(Float64.(s)) for s in streams]
    nonempty = filter(!isempty, sorted)
    isempty(nonempty) && throw(ArgumentError("All event streams are empty."))
    t0 = t_start === nothing ? minimum(first, nonempty) : Float64(t_start)
    t1 = t_end === nothing ? maximum(last, nonempty) : Float64(t_end)
    t1 > t0 || throw(ArgumentError("t_end must be strictly greater than t_start."))
    T = t1 - t0
    nev = [count(t -> t0 <= t <= t1, s) for s in sorted]

    te_rate = zeros(Float64, M, M)
    te_ev   = zeros(Float64, M, M)
    eff_r   = zeros(Float64, M, M)
    branch  = zeros(Float64, M, M)
    p_lrt   = ones(Float64, M, M)
    p_surr  = ones(Float64, M, M)
    beta_m  = fill(NaN, M, M)

    for i in 1:M, j in 1:M
        i == j && continue
        tz_arg = (conditional && M >= 3) ? [sorted[k] for k in 1:M if k != i && k != j] : nothing
        r = point_process_te(sorted[i], sorted[j]; tz = tz_arg, t_start = t0, t_end = t1,
                             betas = betas, n_surr = n_surr, base = base, rng = rng)
        te_rate[i, j] = r.te_rate
        te_ev[i, j]   = r.te_per_event
        eff_r[i, j]   = r.effective_te_rate
        branch[i, j]  = r.branching_yx
        p_lrt[i, j]   = r.pvalue_lrt
        p_surr[i, j]  = r.pvalue_surrogate
        beta_m[i, j]  = r.beta
    end

    return MultivariatePointProcessResult(
        lbls, te_rate, te_ev, eff_r, branch, p_lrt, p_surr, beta_m,
        nev, T, conditional, Float64(base),
    )
end
