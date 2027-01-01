# Analytical & Bayesian Uncertainty Quantification for Arimoto–Rényi Transfer Entropy:
#   1. Exact Second-Order Generalized Miller–Madow Bias, First-Order Influence Function
#      (i.i.d. + Newey–West HAC SE), and Generalized Wilks Weighted-χ² Boundary Null p-value
#   2. Phase-Split Exact Multi-Step Joint-Likelihood BCT Bayes Factors (resolving h > 1
#      composite-likelihood inflation)
#   3. Hierarchical Dirichlet–Arimoto Posteriors (shrinking toward conditional independence,
#      yielding strictly nonnegative credible intervals + exact order-2 spherical risk CIs)
#   4. Unobserved-Confounder Partial-Identification Sensitivity Bounds (Γ-breakdown analysis)
#   5. Anytime-Valid Sequential Prequential E-Process & Online Rewiring Monitor

# -------------------------------------------------------------------------
# Pure-stdlib special functions (zero external dependencies)
# -------------------------------------------------------------------------
function _lgamma_pure(z::Float64)
    # Lanczos approximation (g = 7, 9 coefficients), accurate to ~1e-15 for z > 0
    z <= 0.0 && return Inf
    p = (
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7,
    )
    if z < 0.5
        return log(pi / sin(pi * z)) - _lgamma_pure(1.0 - z)
    end
    zm = z - 1.0
    x = p[1]
    @inbounds for i in 2:9
        x += p[i] / (zm + (i - 1))
    end
    t = zm + 7.5
    return 0.5 * log(2.0 * pi) + (zm + 0.5) * log(t) - t + log(x)
end

# Regularized upper incomplete gamma Q(a, x) = Γ(a, x) / Γ(a) = P(Gamma(a, 1) >= x)
function _gamma_sf(a::Float64, x::Float64)
    (a > 0.0 && isfinite(a) && isfinite(x)) || return NaN
    x <= 0.0 && return 1.0
    lga = _lgamma_pure(a)
    if x < a + 1.0
        # Series for P(a, x) = 1 - Q(a, x)
        ap = a
        term = 1.0 / a
        sum_p = term
        for _ in 1:400
            ap += 1.0
            term *= x / ap
            sum_p += term
            abs(term) <= abs(sum_p) * 1e-14 && break
        end
        p_val = sum_p * exp(-x + a * log(x) - lga)
        return clamp(1.0 - p_val, 0.0, 1.0)
    else
        # Modified Lentz continued fraction for Q(a, x)
        fpmin = 1e-300
        b = x + 1.0 - a
        c = 1.0 / fpmin
        d = 1.0 / b
        h = d
        for i in 1:400
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            abs(d) < fpmin && (d = fpmin)
            c = b + an / c
            abs(c) < fpmin && (c = fpmin)
            d = 1.0 / d
            del = d * c
            h *= del
            abs(del - 1.0) <= 1e-14 && break
        end
        return clamp(exp(-x + a * log(x) - lga) * h, 0.0, 1.0)
    end
end

# Marsaglia–Tsang Gamma(α, 1) sampler in pure stdlib
function _rand_gamma_pure(rng::AbstractRNG, α::Float64)
    α <= 0.0 && return 0.0
    if α < 1.0
        u = max(rand(rng), 1e-300)
        return _rand_gamma_pure(rng, α + 1.0) * (u^(1.0 / α))
    end
    d = α - 1.0 / 3.0
    c = 1.0 / sqrt(9.0 * d)
    while true
        x = randn(rng)
        v = 1.0 + c * x
        v <= 0.0 && continue
        v3 = v * v * v
        u = rand(rng)
        if u < 1.0 - 0.0331 * (x * x) * (x * x)
            return d * v3
        end
        if log(max(u, 1e-300)) < 0.5 * x * x + d * (1.0 - v3 + log(v3))
            return d * v3
        end
    end
end

# Acklam's rational approximation to standard normal quantile Φ^{-1}(p)
function _norm_quantile_pure(p::Float64)
    (0.0 < p < 1.0) || throw(ArgumentError("p must lie strictly in (0, 1)."))
    a = (-3.969683028665376e+01,  2.209460984245205e+02, -2.759285104469687e+02,
          1.383577518672690e+02, -3.066479806614716e+01,  2.506628277459239e+00)
    b = (-5.447609879822406e+01,  1.615858368580409e+02, -1.556989798598866e+02,
          6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00,  4.374664141464968e+00,  2.938163982698783e+00)
    d = ( 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e+00,
          3.754408661907416e+00)
    plow = 0.02425; phigh = 1.0 - plow
    if p < plow
        q = sqrt(-2.0 * log(p))
        return (((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) /
               ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1.0)
    elseif p <= phigh
        q = p - 0.5; r = q * q
        return (((((a[1]*r+a[2])*r+a[3])*r+a[4])*r+a[5])*r+a[6])*q /
               (((((b[1]*r+b[2])*r+b[3])*r+b[4])*r+b[5])*r+1.0)
    else
        q = sqrt(-2.0 * log(1.0 - p))
        return -(((((c[1]*q+c[2])*q+c[3])*q+c[4])*q+c[5])*q+c[6]) /
                ((((d[1]*q+d[2])*q+d[3])*q+d[4])*q+1.0)
    end
end

# Regularized incomplete beta I_x(a, b) via Lentz continued fraction (pure stdlib)
function _betacf_pure(a::Float64, b::Float64, x::Float64)
    fpmin = 1e-300
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    abs(d) < fpmin && (d = fpmin)
    d = 1.0 / d
    h = d
    for m in 1:400
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; abs(d) < fpmin && (d = fpmin)
        c = 1.0 + aa / c; abs(c) < fpmin && (c = fpmin)
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; abs(d) < fpmin && (d = fpmin)
        c = 1.0 + aa / c; abs(c) < fpmin && (c = fpmin)
        d = 1.0 / d
        del = d * c
        h *= del
        abs(del - 1.0) <= 1e-14 && break
    end
    return h
end

function _betainc_reg_pure(a::Float64, b::Float64, x::Float64)
    x <= 0.0 && return 0.0
    x >= 1.0 && return 1.0
    lbeta = _lgamma_pure(a) + _lgamma_pure(b) - _lgamma_pure(a + b)
    bt = exp(a * log(x) + b * log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0)
        return clamp(bt * _betacf_pure(a, b, x) / a, 0.0, 1.0)
    else
        return clamp(1.0 - bt * _betacf_pure(b, a, 1.0 - x) / b, 0.0, 1.0)
    end
end

# Exact Student-t quantile t_{p, df} in pure stdlib (accurate to ~1e-12 for all df > 0)
function _t_quantile_pure(p::Float64, df::Float64)
    (0.0 < p < 1.0) || throw(ArgumentError("p must lie strictly in (0, 1)."))
    (isfinite(df) && df > 0.0) || throw(ArgumentError("df must be finite and > 0."))
    abs(p - 0.5) < 1e-15 && return 0.0
    p < 0.5 && return -_t_quantile_pure(1.0 - p, df)
    df >= 1e6 && return _norm_quantile_pure(p)
    abs(df - 1.0) < 1e-12 && return tan(pi * (p - 0.5))
    abs(df - 2.0) < 1e-12 && return (2.0 * p - 1.0) / sqrt(2.0 * p * (1.0 - p))

    # Solve I_x(df/2, 1/2) = 2 * (1 - p) for x = df / (df + t^2) in (0, 1)
    target = 2.0 * (1.0 - p)
    a = 0.5 * df; b = 0.5
    lbeta = _lgamma_pure(a) + _lgamma_pure(b) - _lgamma_pure(a + b)
    lo = 0.0; hi = 1.0
    z0 = _norm_quantile_pure(p)
    t_init = z0 + (z0^3 + z0) / (4.0 * df)
    x = clamp(df / (df + t_init * t_init), 1e-12, 1.0 - 1e-12)
    for _ in 1:60
        fx = _betainc_reg_pure(a, b, x) - target
        abs(fx) <= 1e-13 && break
        if fx < 0.0
            lo = x
        else
            hi = x
        end
        deriv = exp((a - 1.0) * log(x) + (b - 1.0) * log(1.0 - x) - lbeta)
        x_new = (isfinite(deriv) && deriv > 1e-300) ? (x - fx / deriv) : 0.5 * (lo + hi)
        if !(lo < x_new < hi)
            x_new = 0.5 * (lo + hi)
        end
        abs(x_new - x) <= 1e-14 * max(1.0, x) && (x = x_new; break)
        x = x_new
    end
    return sqrt(df * (1.0 - x) / x)
end

# Newey–West Bartlett HAC long-run variance of a zero-mean influence-function series
function _hac_long_run_var_pure(psi::AbstractVector{Float64}, max_lag::Int)
    max_lag >= 0 || throw(ArgumentError("max_lag must be >= 0."))
    n = length(psi)
    n <= 1 && return 0.0
    μ = mean(psi)
    c0 = sum((x - μ)^2 for x in psi) / n
    L = min(max_lag, n - 1)
    lrv = c0
    for lag in 1:L
        w = 1.0 - lag / (L + 1.0)
        cov_l = 0.0
        @inbounds for t in (lag + 1):n
            cov_l += (psi[t] - μ) * (psi[t - lag] - μ)
        end
        lrv += 2.0 * w * (cov_l / n)
    end
    return max(lrv, 0.0)
end

# -------------------------------------------------------------------------
# 1. Exact Influence Function, Second-Order Bias, & Generalized Wilks Null
# -------------------------------------------------------------------------
"""
    ArimotoInfluenceResult

Analytical first-principles uncertainty summary for Arimoto–Rényi transfer entropy `T^A_q`:
- `te`: plug-in Arimoto–Rényi TE (in `base` units)
- `bias`: exact closed-form second-order generalized Miller–Madow bias `B_q(n)`
- `te_debiased`: analytically debiased estimator `te - bias`
- `se_iid`, `se_hac`: exact first-order influence-function standard errors (i.i.d. and Newey–West HAC)
- `ci_wald_iid`, `ci_wald_hac`: bias-corrected Wald confidence intervals centered on `te_debiased`
- `wilks_stat`: boundary null statistic `2 * n_eff * te_nats`
- `wilks_mean`, `wilks_var`, `wilks_eigenvalues`: exact generalized Wilks weighted-χ² null moments
- `pvalue_wilks`: surrogate-free analytical `p`-value at the `T^A_q = 0` boundary (Satterthwaite–Patnaik gamma match)
- `influence_scores`: per-observation influence values `ψ_q(Y_t, C_t, X_t)` (in `base` units)
"""
struct ArimotoInfluenceResult
    te::Float64
    bias::Float64
    te_debiased::Float64
    se_iid::Float64
    se_hac::Float64
    ci_wald_iid::Tuple{Float64, Float64}
    ci_wald_hac::Tuple{Float64, Float64}
    wilks_stat::Float64
    wilks_mean::Float64
    wilks_var::Float64
    wilks_eigenvalues::Vector{Float64}
    pvalue_wilks::Float64
    influence_scores::Vector{Float64}
    q::Float64
    h::Int
    n_eff::Int
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::ArimotoInfluenceResult)
    @printf(io,
            "ArimotoInfluenceResult(q=%.2f, h=%d, n=%d | TE=%.4f, deb=%.4f, SE_HAC=%.4f, %.0f%% CI=[%.4f, %.4f], Wilks p=%.4g)",
            r.q, r.h, r.n_eff, r.te, r.te_debiased, r.se_hac, 100 * r.level,
            r.ci_wald_hac[1], r.ci_wald_hac[2], r.pvalue_wilks)
end

"""
    arimoto_influence_uq(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        z=nothing, q::Real=1.0, k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=QuantileBins(3),
        max_lag::Union{Nothing, Int}=nothing,
        level::Real=0.95,
        base::Real=2.0,
    ) -> ArimotoInfluenceResult

Compute exact analytical uncertainty quantification for discrete Arimoto–Rényi transfer entropy
across all orders `q > 0`:
1. Exact closed-form second-order bias `B_q(n)` generalizing Miller–Madow (`q = 1`) to all `q > 0`;
2. Exact first-order influence function `ψ_q(Y_t, C_t, X_t)` with both i.i.d. and Newey–West HAC SE;
3. Exact generalized Wilks weighted-`χ²` boundary null distribution (`2 n T^A_q -> ∑ λ_r χ²_1`)
   yielding fast, surrogate-free analytical `p`-values at `T^A_q = 0` without a `1/(B+1)` floor.
"""
function arimoto_influence_uq(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 1.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    max_lag::Union{Nothing, Int} = nothing,
    level::Real = 0.95,
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    (max_lag === nothing || max_lag >= 0) || throw(ArgumentError("max_lag must be >= 0."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x)
    sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    n = length(yfut)
    if n < 5
        return ArimotoInfluenceResult(NaN, NaN, NaN, NaN, NaN, (NaN, NaN), (NaN, NaN),
                                      NaN, NaN, NaN, Float64[], NaN, Float64[], qf, h, n, lvl, bf)
    end

    cond_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
    nc = length(cond_cols); nx = length(xpast)
    c_keys = [Int[cond_cols[j][i] for j in 1:nc] for i in 1:n]
    x_keys = [Int[xpast[j][i] for j in 1:nx] for i in 1:n]
    f_keys = [vcat(c_keys[i], x_keys[i]) for i in 1:n]

    c_counts = Dict{Vector{Int}, Dict{Int, Int}}()
    f_counts = Dict{Vector{Int}, Dict{Int, Int}}()
    cx_sets  = Dict{Vector{Int}, Set{Vector{Int}}}()
    for i in 1:n
        ck = c_keys[i]; fk = f_keys[i]; yv = yfut[i]
        d1 = get!(c_counts, ck, Dict{Int, Int}()); d1[yv] = get(d1, yv, 0) + 1
        d2 = get!(f_counts, fk, Dict{Int, Int}()); d2[yv] = get(d2, yv, 0) + 1
        push!(get!(cx_sets, ck, Set{Vector{Int}}()), x_keys[i])
    end

    function _norm_kap_g(counts_map)
        A = 0.0; sum_kap = 0.0
        g_map = Dict{Vector{Int}, Dict{Int, Float64}}()
        p_map = Dict{Vector{Int}, Dict{Int, Float64}}()
        for (hk, ymap) in counts_map
            nh = sum(values(ymap))
            ps = [cnt / nh for cnt in values(ymap)]
            ys = collect(keys(ymap))
            if abs(qf - 1.0) < 1e-10
                A += nh / n
                sum_kap += (length(ps) - 1)
                gd = Dict{Int, Float64}(); pd = Dict{Int, Float64}()
                for (yv, p) in zip(ys, ps)
                    gd[yv] = 1.0; pd[yv] = p
                end
                g_map[hk] = gd; p_map[hk] = pd
            else
                nq = sum(p^qf for p in ps)^(1.0 / qf)
                A += (nh / n) * nq
                k1 = sum(p^(qf - 1.0) for p in ps) / (nq^(qf - 1.0))
                k2 = sum(p^(2.0 * qf - 1.0) for p in ps) / (nq^(2.0 * qf - 1.0))
                sum_kap += (k1 - k2)
                gd = Dict{Int, Float64}(); pd = Dict{Int, Float64}()
                for (yv, p) in zip(ys, ps)
                    gd[yv] = (p / nq)^(qf - 1.0); pd[yv] = p
                end
                g_map[hk] = gd; p_map[hk] = pd
            end
        end
        return A, sum_kap, g_map, p_map
    end

    A_red, kap_red, g_red, p_red = _norm_kap_g(c_counts)
    A_ful, kap_ful, g_ful, p_ful = _norm_kap_g(f_counts)

    inv_logb = 1.0 / log(bf)
    te_nats = if abs(qf - 1.0) < 1e-10
        acc = 0.0
        for i in 1:n
            acc += log(p_ful[f_keys[i]][yfut[i]] / p_red[c_keys[i]][yfut[i]])
        end
        acc / n
    else
        (qf / (1.0 - qf)) * log(A_red / A_ful)
    end

    psi_nats = Vector{Float64}(undef, n)
    gr_v = Vector{Float64}(undef, n)
    gf_v = Vector{Float64}(undef, n)
    for i in 1:n
        ck = c_keys[i]; fk = f_keys[i]; yv = yfut[i]
        gr = g_red[ck][yv]; gf = g_ful[fk][yv]
        gr_v[i] = gr; gf_v[i] = gf
        if abs(qf - 1.0) < 1e-10
            psi_nats[i] = log(p_ful[fk][yv] / p_red[ck][yv]) - te_nats
        else
            psi_nats[i] = (qf / (1.0 - qf)) * (gr / A_red - gf / A_ful)
        end
    end

    # Second-order generalized Miller–Madow bias (in nats)
    bias_red = -(qf / (2.0 * n * A_red)) * kap_red -
               (abs(qf - 1.0) < 1e-10 ? 0.0 : (qf / (2.0 * (1.0 - qf) * n)) * var(gr_v) / (A_red^2))
    bias_ful = -(qf / (2.0 * n * A_ful)) * kap_ful -
               (abs(qf - 1.0) < 1e-10 ? 0.0 : (qf / (2.0 * (1.0 - qf) * n)) * var(gf_v) / (A_ful^2))
    bias_nats = bias_red - bias_ful

    L_hac = max_lag === nothing ? max(1, h - 1, floor(Int, 4.0 * (n / 100.0)^(2.0 / 9.0))) : max_lag
    se_iid_nats = std(psi_nats) / sqrt(n)
    se_hac_nats = sqrt(_hac_long_run_var_pure(psi_nats, L_hac) / n)

    # Generalized Wilks weighted-χ² null eigenvalues of 2*n*T^A_{q,nats} under H_0
    eigs = Float64[]
    for (ck, ymap) in c_counts
        kx = length(cx_sets[ck])
        kx <= 1 && continue
        nh = sum(values(ymap))
        ps = [cnt / nh for cnt in values(ymap)]
        ky = length(ps)
        ky <= 1 && continue
        if abs(qf - 1.0) < 1e-10
            for _ in 1:((kx - 1) * (ky - 1)); push!(eigs, 1.0); end
        else
            nq = sum(p^qf for p in ps)^(1.0 / qf)
            gq = [(p / nq)^(qf - 1.0) for p in ps]
            Mq = (1.0 / nq) * (Diagonal([(p / nq)^(qf - 2.0) for p in ps]) - gq * transpose(gq))
            Sigma_p = Diagonal(ps) - ps * transpose(ps)
            ev = eigen(Symmetric(Sigma_p))
            S_half = ev.vectors * Diagonal(sqrt.(max.(ev.values, 0.0))) * transpose(ev.vectors)
            Qc = Symmetric((qf / A_red) * (S_half * Mq * S_half))
            for lam in eigvals(Qc)
                if lam > 1e-10
                    for _ in 1:(kx - 1); push!(eigs, lam); end
                end
            end
        end
    end

    wilks_stat = max(0.0, 2.0 * n * te_nats)
    wilks_mean = isempty(eigs) ? 0.0 : sum(eigs)
    wilks_var  = isempty(eigs) ? 0.0 : 2.0 * sum(abs2, eigs)
    # Satterthwaite–Patnaik gamma match: shape a = μ² / σ², scale θ = σ² / μ => x/θ ~ Gamma(a, 1)
    # When isempty(eigs) (zero testable degrees of freedom, e.g., constant source), p-value is 1.0.
    pval_wilks = if isempty(eigs)
        1.0
    elseif wilks_mean <= 1e-12 || wilks_var <= 1e-12
        wilks_stat <= 1e-12 ? 1.0 : 0.0
    else
        shape_a = (wilks_mean * wilks_mean) / wilks_var
        scale_th = wilks_var / wilks_mean
        _gamma_sf(shape_a, wilks_stat / scale_th)
    end

    te_b = te_nats * inv_logb
    bias_b = bias_nats * inv_logb
    deb_b = te_b - bias_b
    se_iid_b = se_iid_nats * inv_logb
    se_hac_b = se_hac_nats * inv_logb
    zcrit = _norm_quantile_pure(0.5 + 0.5 * lvl)
    ci_iid = (deb_b - zcrit * se_iid_b, deb_b + zcrit * se_iid_b)
    ci_hac = (deb_b - zcrit * se_hac_b, deb_b + zcrit * se_hac_b)

    return ArimotoInfluenceResult(
        te_b, bias_b, deb_b, se_iid_b, se_hac_b, ci_iid, ci_hac,
        wilks_stat, wilks_mean, wilks_var, sort(eigs; rev = true), pval_wilks,
        psi_nats .* inv_logb, qf, h, n, lvl, bf,
    )
end

# -------------------------------------------------------------------------
# 2. Phase-Split Exact Multi-Step Joint-Likelihood BCT Bayes Factors
# -------------------------------------------------------------------------
"""
    PhaseSplitBCTResult

Exact multi-step (`h >= 1`) joint-likelihood Bayesian Context Tree evidence obtained by
partitioning the series into `h` non-overlapping thinned phase chains `t ≡ r (mod h)`
(`r = 1, ..., h`). Each phase chain forms an exact joint likelihood without overlapping
multi-step transitions, resolving composite-likelihood inflation at `h > 1`:
- `phase_log_bf10`: exact disjoint `X`-inclusion `log BF_10` on each of the `h` phase chains
- `log_bf10_mean`: arithmetic mean across phases (per-phase average exact log Bayes factor, summarizing single-chain evidence rather than a joint multi-phase Bayes factor across dependent phases)
- `log_bf10_median`: robust median across phases
- `log_bf10_composite`: standard overlapping-transition composite `log BF_10` for direct comparison
- `inflation_factor`: ratio `log_bf10_composite / log_bf10_mean` (typically `≈ h`)
- `pip`: posterior inclusion probability calibrated to the per-phase mean exact `log BF_10`
"""
struct PhaseSplitBCTResult
    phase_log_bf10::Vector{Float64}
    log_bf10_mean::Float64
    log_bf10_median::Float64
    log_bf10_composite::Float64
    inflation_factor::Float64
    pip::Float64
    prior_edge::Float64
    h::Int
    max_lag::Int
end

function Base.show(io::IO, r::PhaseSplitBCTResult)
    @printf(io,
            "PhaseSplitBCTResult(h=%d | exact mean logBF=%.2f, median=%.2f, PIP=%.3f | composite=%.2f, ratio=%.2f×)",
            r.h, r.log_bf10_mean, r.log_bf10_median, r.pip, r.log_bf10_composite, r.inflation_factor)
end

"""
    phase_split_bct_te(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        q::Real=1.0, h::Int=2, max_lag::Int=2,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        prior_edge::Real=0.5,
        alpha::Real=0.5,
        n_draws::Int=80,
        rng::AbstractRNG=Random.default_rng(),
    ) -> PhaseSplitBCTResult

Resolve composite-likelihood inflation in multi-step (`h > 1`) Coupled Single-Tree BCT
Bayes factors by subsampling `h` disjoint phase chains `t = r, r+h, r+2h, ...` (`r = 1:h`)
so each phase evaluates a genuine non-overlapping joint marginal likelihood at 1-step lag.
"""
function phase_split_bct_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    q::Real = 1.0,
    h::Int = 2,
    max_lag::Int = 2,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    prior_edge::Real = 0.5,
    alpha::Real = 0.5,
    n_draws::Int = 80,
    rng::AbstractRNG = Random.default_rng(),
)
    h >= 1 || throw(ArgumentError("h must be >= 1."))
    max_lag >= 1 || throw(ArgumentError("max_lag must be >= 1."))
    (isfinite(Float64(q)) && Float64(q) > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(Float64(alpha)) && Float64(alpha) > 0.0) || throw(ArgumentError("alpha must be finite and > 0."))
    (0.0 < Float64(prior_edge) < 1.0) || throw(ArgumentError("prior_edge must lie strictly in (0, 1)."))
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1."))
    length(x) == length(y) || throw(DimensionMismatch("x and y must have equal length."))
    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x)
    sy = encode(enc_y, y)

    comp = bct_te_uncertainty(sx, sy; q = q, h = h, max_lag = max_lag,
                              encoder = PreEncoded(), encoder_y = PreEncoded(),
                              alpha = alpha, prior_edge_prob = prior_edge,
                              n_draws = n_draws, bidirectional = false, rng = rng)

    if h == 1
        return PhaseSplitBCTResult([comp.log_bf10], comp.log_bf10, comp.log_bf10,
                                   comp.log_bf10, 1.0, comp.pip, Float64(prior_edge), 1, max_lag)
    end

    phase_lbfs = Float64[]
    T = length(sx)
    for r in 1:h
        idxs = r:h:T
        length(idxs) <= max_lag + 3 && continue
        sub = bct_te_uncertainty(sx[idxs], sy[idxs]; q = q, h = 1, max_lag = max_lag,
                                 encoder = PreEncoded(), encoder_y = PreEncoded(),
                                 alpha = alpha, prior_edge_prob = prior_edge,
                                 n_draws = n_draws, bidirectional = false, rng = rng)
        isfinite(sub.log_bf10) && push!(phase_lbfs, sub.log_bf10)
    end
    isempty(phase_lbfs) && return PhaseSplitBCTResult(Float64[], NaN, NaN, comp.log_bf10, NaN, NaN, Float64(prior_edge), h, max_lag)

    lbf_mean = mean(phase_lbfs)
    lbf_med  = median(phase_lbfs)
    pe = Float64(prior_edge)
    log_odds = log(pe / (1.0 - pe)) + lbf_mean
    pip = log_odds >= 0.0 ? 1.0 / (1.0 + exp(-log_odds)) : exp(log_odds) / (1.0 + exp(log_odds))
    infl = abs(lbf_mean) > 1e-8 ? (comp.log_bf10 / lbf_mean) : NaN
    return PhaseSplitBCTResult(phase_lbfs, lbf_mean, lbf_med, comp.log_bf10, infl, pip, pe, h, max_lag)
end

# -------------------------------------------------------------------------
# 3. Hierarchical Dirichlet–Arimoto Posterior
# -------------------------------------------------------------------------
"""
    DirichletArimotoResult

Hierarchical Dirichlet–Arimoto posterior summary obtained by centering the full conditional
prior `p(· | c, x) ~ Dir(α · p̂(· | c))` on the reduced conditional distribution `p̂(· | c)`,
automatically shrinking sparse cells toward exact conditional independence (`T^A_q = 0`)
while guaranteeing strictly non-negative posterior draws. At `q = 2`, also propagates exact
posterior credible intervals for bounded spherical proper-score Bayes-risk reduction.
"""
struct DirichletArimotoResult
    posterior_mean::Float64
    posterior_median::Float64
    ci_low::Float64
    ci_high::Float64
    spherical_gain_mean::Float64
    spherical_gain_ci::Tuple{Float64, Float64}
    draws::Vector{Float64}
    alpha::Float64
    q::Float64
    h::Int
    n_eff::Int
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::DirichletArimotoResult)
    @printf(io,
            "DirichletArimotoResult(q=%.2f, h=%d, α=%.2f | mean=%.4f, %.0f%% CrI=[%.4f, %.4f])",
            r.q, r.h, r.alpha, r.posterior_mean, 100 * r.level, r.ci_low, r.ci_high)
end

"""
    dirichlet_arimoto_posterior(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        z=nothing, q::Real=2.0, k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=QuantileBins(3),
        alpha::Real=2.0,
        n_draws::Int=400,
        level::Real=0.95,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> DirichletArimotoResult

Sample from the empirical-Bayes hierarchical Dirichlet–Arimoto posterior over coherent joint
conditional tables `p(y | c, x) ~ Dir(n_{c,x,y} + α · p̂(y | c))` with Jeffreys stratum and
source weights `w_c ~ Dir(n_c + 0.5)`, `w_{x|c} ~ Dir(n_{c,x} + 0.5)`, enforcing marginal
coherence `p(y | c) = ∑_x w_{x|c} p(y | c, x)` on every draw so that every draw satisfies
`T^A_q >= 0` identically. Centering on `p̂(y | c)` shrinks sparse cells toward conditional
independence (mitigating plug-in upward bias, though strictly non-negative posterior draws
retain positive mass near the `T^A_q = 0` boundary).
"""
function dirichlet_arimoto_posterior(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 2.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    alpha::Real = 2.0,
    n_draws::Int = 400,
    level::Real = 0.95,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base); af = Float64(alpha); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (isfinite(af) && af > 0.0) || throw(ArgumentError("alpha must be finite and > 0."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    n_draws >= 1 || throw(ArgumentError("n_draws must be >= 1."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x); sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    n = length(yfut)
    if n < 5
        return DirichletArimotoResult(NaN, NaN, NaN, NaN, NaN, (NaN, NaN), Float64[], af, qf, h, n, lvl, bf)
    end

    ys_u = sort(unique(yfut))
    K_y = length(ys_u)
    y_idx = Dict(yv => idx for (idx, yv) in enumerate(ys_u))

    cond_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
    nc = length(cond_cols); nx = length(xpast)
    # Build c -> Dict{x -> counts[1:K_y]}
    cmap = Dict{Vector{Int}, Dict{Vector{Int}, Vector{Int}}}()
    cbuf = Vector{Int}(undef, nc); xbuf = Vector{Int}(undef, nx)
    for i in 1:n
        @inbounds for j in 1:nc; cbuf[j] = cond_cols[j][i]; end
        @inbounds for j in 1:nx; xbuf[j] = xpast[j][i]; end
        d_x = get(cmap, cbuf, nothing)
        if d_x === nothing
            v = zeros(Int, K_y); v[y_idx[yfut[i]]] = 1
            cmap[copy(cbuf)] = Dict{Vector{Int}, Vector{Int}}(copy(xbuf) => v)
        else
            v = get(d_x, xbuf, nothing)
            if v === nothing
                v = zeros(Int, K_y); v[y_idx[yfut[i]]] = 1
                d_x[copy(xbuf)] = v
            else
                v[y_idx[yfut[i]]] += 1
            end
        end
    end

    # Pre-flatten strata for fast sampling
    c_list = collect(values(cmap))
    n_c = length(c_list)
    c_totals = [sum(sum(v) for v in values(dx)) for dx in c_list]
    # Empirical reduced prior p̂(y|c) smoothed lightly by 1e-3/K_y so prior params > 0
    c_priors = Vector{Vector{Float64}}(undef, n_c)
    c_x_counts = Vector{Vector{Vector{Int}}}(undef, n_c)
    for ic in 1:n_c
        tot_y = zeros(Float64, K_y)
        xvecs = collect(values(c_list[ic]))
        for v in xvecs; tot_y .+= v; end
        p0 = (tot_y .+ 1e-3 / K_y) ./ (sum(tot_y) + 1e-3)
        c_priors[ic] = af .* p0
        c_x_counts[ic] = xvecs
    end

    inv_logb = 1.0 / log(bf)
    draws = Vector{Float64}(undef, n_draws)
    sph_draws = Vector{Float64}(undef, n_draws)
    p_cx = Vector{Float64}(undef, K_y)
    p_c  = Vector{Float64}(undef, K_y)

    for d in 1:n_draws
        # Sample outer stratum weights w_c ~ Dir(n_c_tot + 0.5)
        wc_raw = [_rand_gamma_pure(rng, c_totals[ic] + 0.5) for ic in 1:n_c]
        wc_sum = sum(wc_raw)

        A_red = 0.0; A_ful = 0.0
        H_red_sh = 0.0; H_ful_sh = 0.0

        for ic in 1:n_c
            wc = wc_raw[ic] / wc_sum
            xvecs = c_x_counts[ic]
            kx = length(xvecs)
            # Sample within-c X weights w_{x|c} ~ Dir(n_{c,x} + 0.5)
            wx_raw = [_rand_gamma_pure(rng, sum(xvecs[ix]) + 0.5) for ix in 1:kx]
            wx_sum = sum(wx_raw)
            fill!(p_c, 0.0)
            prior_y = c_priors[ic]

            for ix in 1:kx
                w_xc = wx_raw[ix] / wx_sum
                cnts = xvecs[ix]
                s_p = 0.0
                for iy in 1:K_y
                    g = _rand_gamma_pure(rng, cnts[iy] + prior_y[iy])
                    p_cx[iy] = g; s_p += g
                end
                for iy in 1:K_y
                    p_cx[iy] /= s_p
                    p_c[iy] += w_xc * p_cx[iy]
                end
                if abs(qf - 1.0) < 1e-10
                    h_loc = 0.0
                    for iy in 1:K_y
                        p = p_cx[iy]
                        p > 0.0 && (h_loc -= p * log(p))
                    end
                    H_ful_sh += wc * w_xc * h_loc
                else
                    s_q = 0.0
                    for iy in 1:K_y; s_q += p_cx[iy]^qf; end
                    A_ful += wc * w_xc * (s_q^(1.0 / qf))
                end
            end

            if abs(qf - 1.0) < 1e-10
                h_loc = 0.0
                for iy in 1:K_y
                    p = p_c[iy]
                    p > 0.0 && (h_loc -= p * log(p))
                end
                H_red_sh += wc * h_loc
            else
                s_q = 0.0
                for iy in 1:K_y; s_q += p_c[iy]^qf; end
                A_red += wc * (s_q^(1.0 / qf))
            end
        end

        if abs(qf - 1.0) < 1e-10
            draws[d] = max(0.0, (H_red_sh - H_ful_sh) * inv_logb)
            sph_draws[d] = NaN
        else
            te_nats = (qf / (1.0 - qf)) * log(A_red / A_ful)
            draws[d] = max(0.0, te_nats * inv_logb)
            sph_draws[d] = abs(qf - 2.0) < 1e-10 ? max(0.0, A_ful - A_red) : NaN
        end
    end

    α2 = 0.5 * (1.0 - lvl)
    ci_lo = quantile(draws, α2); ci_hi = quantile(draws, 1.0 - α2)
    sph_mean = abs(qf - 2.0) < 1e-10 ? mean(sph_draws) : NaN
    sph_ci   = abs(qf - 2.0) < 1e-10 ? (quantile(sph_draws, α2), quantile(sph_draws, 1.0 - α2)) : (NaN, NaN)
    return DirichletArimotoResult(mean(draws), median(draws), ci_lo, ci_hi,
                                  sph_mean, sph_ci, draws, af, qf, h, n, lvl, bf)
end

# -------------------------------------------------------------------------
# 4. Partial-Identification Sensitivity Bounds for Unobserved Confounders
# -------------------------------------------------------------------------
"""
    ConfounderSensitivityResult

Partial-identification sensitivity envelope for an observed Arimoto–Rényi transfer entropy
`te_obs = T^A_q(X -> Y | C)` under an unobserved confounder `U` bounded by conditional
information strength `Γ >= 0` (i.e. `T^A_q(U -> Y | C) <= Γ` and `T^A_q(U -> Y | C, X) <= Γ`):

    max(0, te_obs - Γ) <= T^A_q(X -> Y | C, U) <= te_obs + Γ.

The breakdown threshold `gamma_breakdown = te_obs` is the minimum hidden confounder strength
(in the same entropy units) required to explain away the entire observed predictive flow.
"""
struct ConfounderSensitivityResult
    te_obs::Float64
    gamma_grid::Vector{Float64}
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    gamma_breakdown::Float64
end

function Base.show(io::IO, r::ConfounderSensitivityResult)
    @printf(io, "ConfounderSensitivityResult(TE_obs=%.4f, breakdown Γ*=%.4f across %d grid points)",
            r.te_obs, r.gamma_breakdown, length(r.gamma_grid))
end

"""
    confounder_sensitivity_bounds(te_obs::Real, gamma_grid::AbstractVector{<:Real}) -> ConfounderSensitivityResult

Compute exact Arimoto telescoping-chain-rule partial-identification bounds on the true
confounder-adjusted transfer entropy `T^A_q(X -> Y | C, U)` as a function of the maximum
hidden confounder predictive strength `Γ`:

Since `T^A_q(X -> Y | C, U) - T^A_q(X -> Y | C) = T^A_q(U -> Y | C, X) - T^A_q(U -> Y | C)`
by exact Arimoto telescoping, and each confounder term lies in `[0, Γ]`, their difference
lies in `[-Γ, +Γ]`, yielding exact worst-case bounds `[max(0, te_obs - Γ), max(0, te_obs) + Γ]`
and breakdown point `Γ* = max(0, te_obs)`.
"""
function confounder_sensitivity_bounds(te_obs::Real, gamma_grid::AbstractVector{<:Real})
    to = Float64(te_obs)
    isfinite(to) || throw(ArgumentError("te_obs must be finite."))
    gs = Float64.(gamma_grid)
    all(g -> isfinite(g) && g >= 0.0, gs) || throw(ArgumentError("All gamma values must be finite and >= 0."))
    lbs = [max(0.0, to - g) for g in gs]
    ubs = [max(0.0, to) + g for g in gs]
    return ConfounderSensitivityResult(to, gs, lbs, ubs, max(0.0, to))
end

# -------------------------------------------------------------------------
# 5. Anytime-Valid Sequential Universal-Inference E-Process & Online Rewiring Monitor
# -------------------------------------------------------------------------
"""
    SequentialEValueResult

Anytime-valid composite-null sequential e-process for predictive flow `X -> Y` using
exact Universal-Inference profile-MLE denominators (phase-split into `h` non-overlapping
chains with Bonferroni–Ville union combination when `h > 1`):
- `log_e_values`: running cumulative Universal-Inference log e-value at each origin step `t`
  (arrival index `t + h`), satisfying `P_{H_0}(∃ t: exp(log_e_values[t]) >= 1/α) <= α`
  uniformly over the entire composite null `H_0: Y_{t+h} ⟂ X_t | Y_t`
- `anytime_pvalues`: anytime-valid sequential `p`-values `p_t = min(1, 1 / max_{s <= t} e_s)` (Ville's inequality)
- `first_detection_idx`: first origin index `t` (corresponding to arrival `t + h`) where
  `anytime_pvalues[t] <= alpha_level` (`nothing` if never crossed)
- `rolling_log_lr`: sliding-window mean prequential log likelihood ratio over valid steps
  (positive = active link, near/below zero = rewiring / decay)
"""
struct SequentialEValueResult
    log_e_values::Vector{Float64}
    anytime_pvalues::Vector{Float64}
    final_log_e::Float64
    final_pvalue::Float64
    first_detection_idx::Union{Nothing, Int}
    rolling_log_lr::Vector{Float64}
    h::Int
    alpha_level::Float64
    window::Int
end

function Base.show(io::IO, r::SequentialEValueResult)
    det = r.first_detection_idx === nothing ? "none" : string(r.first_detection_idx)
    @printf(io,
            "SequentialEValueResult(h=%d | final logE=%.2f, anytime p=%.4g, first det=%s)",
            r.h, r.final_log_e, r.final_pvalue, det)
end

"""
    sequential_evalue_te(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        h::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        dirichlet_alpha::Real=0.5,
        alpha_level::Real=0.05,
        window::Int=52,
    ) -> SequentialEValueResult

Compute an anytime-valid composite-null Universal-Inference sequential e-process testing
`H_0: Y_{t+h} ⟂ X_t | Y_t` online as observations arrive. Within each non-overlapping thinned
phase `r ∈ 1:h`, compares the exact prequential Dirichlet–multinomial full-model marginal
likelihood `M_full(D_t^{(r)})` against the exact composite-null profile MLE
`L̂_0(D_t^{(r)}) = ∏_{c,y} (n_{c,y}/n_c)^{n_{c,y}}`, so `E_t^{UI,(r)} = M_full / L̂_0` is
pathwise dominated by the exact true-null test martingale `M_full / L_{P_0}` for every
`P_0 ∈ H_0`. Across `h > 1` phases, combines via Bonferroni–Ville union
`E_t = (1/h) max_r E_t^{UI,(r)}`, preserving `P_{H_0}(∃ t: E_t >= 1/α) <= α` under
arbitrary cross-phase dependence. `first_detection_idx` reports the origin index `t`
(corresponding to observation arrival time `t + h`).
"""
function sequential_evalue_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    h::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    dirichlet_alpha::Real = 0.5,
    alpha_level::Real = 0.05,
    window::Int = 52,
)
    h >= 1 || throw(ArgumentError("h must be >= 1."))
    af = Float64(dirichlet_alpha)
    (isfinite(af) && af > 0.0) || throw(ArgumentError("dirichlet_alpha must be finite and > 0."))
    al = Float64(alpha_level)
    (isfinite(al) && 0.0 < al < 1.0) || throw(ArgumentError("alpha_level must lie strictly in (0, 1)."))
    window >= 1 || throw(ArgumentError("window must be >= 1."))
    length(x) == length(y) || throw(DimensionMismatch("x and y must have equal length."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x); sy = encode(enc_y, y)
    T = length(sy)
    valid_y = filter(>(0), sy)
    A_y = isempty(valid_y) ? 2 : max(2, maximum(valid_y))

    # Maintain h disjoint phase Universal-Inference e-processes:
    # log E_t^{UI,(r)} = log M_full(D_t^{(r)}) - log L̂_0(D_t^{(r)})
    phase_log_m_full = zeros(Float64, h)
    phase_log_l0_mle = zeros(Float64, h)
    phase_log_e      = zeros(Float64, h)
    red_prior_counts = [Dict{Int, Vector{Float64}}() for _ in 1:h]
    red_raw_counts   = [Dict{Int, Vector{Int}}() for _ in 1:h]
    red_raw_totals   = [Dict{Int, Int}() for _ in 1:h]
    ful_counts       = [Dict{Tuple{Int, Int}, Vector{Float64}}() for _ in 1:h]

    n_steps = max(0, T - h)
    log_e_traj = zeros(Float64, n_steps)
    step_llr   = fill(NaN, n_steps)
    any_p      = ones(Float64, n_steps)

    running_max_log_e = 0.0
    first_det = nothing
    log_thresh = -log(al)
    log_h = log(Float64(h))

    for t in 1:n_steps
        yt = sy[t]; xt = sx[t]; yf = sy[t + h]
        r = mod1(t, h)
        if yt > 0 && xt > 0 && yf > 0
            c_red_p = get!(red_prior_counts[r], yt) do; fill(af, A_y); end
            c_red_n = get!(red_raw_counts[r], yt) do; zeros(Int, A_y); end
            c_ful   = get!(ful_counts[r], (yt, xt)) do; fill(af, A_y); end

            # Prequential predictive probabilities BEFORE updating with yf
            p_red = c_red_p[yf] / sum(c_red_p)
            p_ful = c_ful[yf] / sum(c_ful)
            step_llr[t] = log(p_ful / p_red)
            phase_log_m_full[r] += log(p_ful)

            # Exact O(1) incremental update of composite-null profile MLE log L̂_0(D_t^{(r)})
            n_old = get(red_raw_totals[r], yt, 0)
            k_old = c_red_n[yf]
            n_new = n_old + 1
            k_new = k_old + 1
            d_k = k_new * log(Float64(k_new)) - (k_old > 0 ? k_old * log(Float64(k_old)) : 0.0)
            d_n = n_new * log(Float64(n_new)) - (n_old > 0 ? n_old * log(Float64(n_old)) : 0.0)
            phase_log_l0_mle[r] += d_k - d_n
            phase_log_e[r] = phase_log_m_full[r] - phase_log_l0_mle[r]

            # Update counts
            red_raw_totals[r][yt] = n_new
            c_red_n[yf] = k_new
            c_red_p[yf] += 1.0
            c_ful[yf] += 1.0
        end
        # Bonferroni–Ville combination across h phases: E_t = (1/h) max_r E_t^{UI,(r)}
        cur_log_e = maximum(phase_log_e) - log_h
        log_e_traj[t] = cur_log_e
        if cur_log_e > running_max_log_e
            running_max_log_e = cur_log_e
        end
        any_p[t] = min(1.0, exp(-running_max_log_e))
        if first_det === nothing && running_max_log_e >= log_thresh
            first_det = t
        end
    end

    # Sliding-window mean prequential log-LR over valid steps only
    roll = fill(NaN, n_steps)
    w = max(2, window)
    for t in w:n_steps
        s = 0.0; cnt = 0
        @inbounds for u in (t - w + 1):t
            v = step_llr[u]
            if isfinite(v)
                s += v; cnt += 1
            end
        end
        cnt > 0 && (roll[t] = s / cnt)
    end

    final_le = isempty(log_e_traj) ? 0.0 : log_e_traj[end]
    final_p  = isempty(any_p) ? 1.0 : any_p[end]
    return SequentialEValueResult(log_e_traj, any_p, final_le, final_p, first_det, roll, h, al, w)
end
