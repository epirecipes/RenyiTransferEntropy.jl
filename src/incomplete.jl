# Incomplete, Gapped, Asynchronous, and Non-Overlapping Surveillance Transfer Entropy:
#   1. Horvitz–Thompson IPW (exact stratum-1/π_c debiasing) & Doubly Robust RRZ AIPW
#      Arimoto–Rényi transfer entropy for MAR gaps (`ipw_arimoto_te`)
#   2. Per-stratum evidence-maximized Empirical-Bayes shrunk MAR-congenial Multiple
#      Imputation + Rubin's rules with closed-form HAC variance (`rubin_mi_arimoto_te`)
#   3. Sharp nonparametric MNAR credal-ball bounds [T_min(δ), T_max(δ)] & exact
#      order-independent breakdown fraction δ* (`manski_missingness_bounds`,
#      `exact_mnar_breakdown_delta`)
#   4. Short-overlap semi-supervised empirical-Bayes shrinkage with automatic
#      Jensen–Shannon stationarity guard (`overlap_shrinkage_arimoto_te`)
#   5. Asynchronous / irregular timestamp trailing-window TE (`clock_window_arimoto_te`)
#   6. Zero-overlap bridge-mediated indirect flow, DPI/SDPI ceiling & non-Markov
#      Fréchet–Hoeffding partial-identification bounds (`bridge_nonoverlap_bounds`)

# -------------------------------------------------------------------------
# Internal joint-PMF helpers (reusing _lgamma_pure, _rand_gamma_pure,
# _norm_quantile_pure, and _hac_long_run_var_pure from arimoto_uq.jl)
# -------------------------------------------------------------------------
function _inc_arimoto_from_joint(P::Array{Float64, 3}, q::Real; base::Real = 2.0)
    qf = Float64(q); inv_lb = 1.0 / log(Float64(base))
    C, X, Y = size(P)
    P_red = dropdims(sum(P; dims = 2); dims = 2)
    if abs(qf - 1.0) < 1e-10
        te_nats = 0.0
        for c in 1:C
            wc = sum(@view P_red[c, :])
            wc <= 0.0 && continue
            for x in 1:X
                wcx = sum(@view P[c, x, :])
                wcx <= 0.0 && continue
                for y in 1:Y
                    pxy = P[c, x, y]
                    pxy <= 0.0 && continue
                    te_nats += pxy * log((pxy / wcx) / (P_red[c, y] / wc))
                end
            end
        end
        return max(0.0, te_nats * inv_lb)
    end
    A_red = 0.0
    for c in 1:C
        s = 0.0
        for y in 1:Y
            v = P_red[c, y]; v > 0.0 && (s += v^qf)
        end
        s > 0.0 && (A_red += s^(1.0 / qf))
    end
    A_ful = 0.0
    for c in 1:C, x in 1:X
        s = 0.0
        for y in 1:Y
            v = P[c, x, y]; v > 0.0 && (s += v^qf)
        end
        s > 0.0 && (A_ful += s^(1.0 / qf))
    end
    (A_red <= 0.0 || A_ful <= 0.0) && return 0.0
    return max(0.0, (qf / (1.0 - qf)) * log(A_red / A_ful) * inv_lb)
end

function _inc_arimoto_grad_joint(P::Array{Float64, 3}, q::Real; base::Real = 2.0)
    qf = Float64(q); inv_lb = 1.0 / log(Float64(base))
    C, X, Y = size(P)
    P_red = dropdims(sum(P; dims = 2); dims = 2)
    G = zeros(Float64, C, X, Y)
    if abs(qf - 1.0) < 1e-10
        te_nats = _inc_arimoto_from_joint(P, 1.0; base = exp(1.0))
        for c in 1:C
            wc = sum(@view P_red[c, :])
            wc <= 0.0 && continue
            for x in 1:X
                wcx = sum(@view P[c, x, :])
                wcx <= 0.0 && continue
                for y in 1:Y
                    py_c  = max(P_red[c, y] / wc, 1e-15)
                    py_cx = max(P[c, x, y] / wcx, 1e-15)
                    G[c, x, y] = (log(py_cx / py_c) - te_nats) * inv_lb
                end
            end
        end
        return G
    end
    A_red = 0.0
    g_red = zeros(Float64, C, Y)
    zero_subgrad = qf < 1.0 ? (1e-12)^(qf - 1.0) : 0.0
    for c in 1:C
        s = 0.0
        for y in 1:Y
            v = P_red[c, y]; v > 0.0 && (s += v^qf)
        end
        if s > 0.0
            nr = s^(1.0 / qf)
            A_red += nr
            for y in 1:Y
                v = P_red[c, y]
                g_red[c, y] = v > 0.0 ? (v / nr)^(qf - 1.0) : zero_subgrad
            end
        else
            # Directional derivative of ||0 + ε e_y||_q at ε = 0^+ is identically 1.0
            for y in 1:Y
                g_red[c, y] = 1.0
            end
        end
    end
    A_ful = 0.0
    g_ful = zeros(Float64, C, X, Y)
    for c in 1:C, x in 1:X
        s = 0.0
        for y in 1:Y
            v = P[c, x, y]; v > 0.0 && (s += v^qf)
        end
        if s > 0.0
            nf = s^(1.0 / qf)
            A_ful += nf
            for y in 1:Y
                v = P[c, x, y]
                g_ful[c, x, y] = v > 0.0 ? (v / nf)^(qf - 1.0) : zero_subgrad
            end
        else
            for y in 1:Y
                g_ful[c, x, y] = 1.0
            end
        end
    end
    pref = (qf / (1.0 - qf)) * inv_lb
    for c in 1:C, x in 1:X, y in 1:Y
        G[c, x, y] = pref * (g_red[c, y] / max(A_red, 1e-15) - g_ful[c, x, y] / max(A_ful, 1e-15))
    end
    return G
end

function _inc_aligned_tuples(sx::Vector{Int}, sy::Vector{Int}, sz::Union{Nothing, Vector{Int}}; h::Int = 1)
    length(sx) == length(sy) || throw(DimensionMismatch("x and y must have equal lengths (got $(length(sx)) and $(length(sy)))."))
    if sz !== nothing
        length(sz) == length(sx) || throw(DimensionMismatch("z must have length equal to x and y (got $(length(sz)) vs $(length(sx)))."))
    end
    T = length(sx)
    n_tot = max(0, T - h)
    valid = falses(n_tot)
    yp = Vector{Int}(undef, n_tot)
    xp = Vector{Int}(undef, n_tot)
    yf = Vector{Int}(undef, n_tot)
    zp = sz === nothing ? ones(Int, n_tot) : Vector{Int}(undef, n_tot)
    @inbounds for t in 1:n_tot
        yp[t] = sy[t]
        xp[t] = sx[t]
        yf[t] = sy[t + h]
        zp[t] = sz === nothing ? 1 : sz[t]
        valid[t] = (yp[t] > 0) && (xp[t] > 0) && (yf[t] > 0) && (zp[t] > 0)
    end
    return (valid = valid, yp = yp, xp = xp, yf = yf, zp = zp, n_tot = n_tot)
end

function _inc_joint_from_weights(
    c_idx::Vector{Int}, x_idx::Vector{Int}, y_idx::Vector{Int},
    w::Vector{Float64}, C::Int, X::Int, Y::Int,
)
    P = zeros(Float64, C, X, Y)
    sw = 0.0
    @inbounds for i in eachindex(w)
        wi = w[i]
        if wi > 0.0 && c_idx[i] > 0 && x_idx[i] > 0 && y_idx[i] > 0
            P[c_idx[i], x_idx[i], y_idx[i]] += wi
            sw += wi
        end
    end
    sw > 0.0 && (P ./= sw)
    return P, sw
end

function _inc_gmm_bias_stratum_weighted(
    P::Array{Float64, 3}, pi_by_c::Vector{Float64}, n_tot::Int, q::Real; base::Real = 2.0,
)
    qf = Float64(q); nf = Float64(n_tot); inv_lb = 1.0 / log(Float64(base))
    nf <= 1.0 && return 0.0
    C, X, Y = size(P)
    P_red = dropdims(sum(P; dims = 2); dims = 2)

    function _ent_bias_w(is_full::Bool)
        if abs(qf - 1.0) < 1e-10
            acc = 0.0
            for c in 1:C
                inv_pi = 1.0 / max(pi_by_c[c], 1e-6)
                if is_full
                    for x in 1:X
                        k = count(>(1e-15), @view P[c, x, :])
                        k > 1 && (acc += inv_pi * (k - 1))
                    end
                else
                    k = count(>(1e-15), @view P_red[c, :])
                    k > 1 && (acc += inv_pi * (k - 1))
                end
            end
            return -(acc / (2.0 * nf)) * inv_lb
        end
        A = 0.0; sum_w_kap = 0.0; var_w_g = 0.0
        for c in 1:C
            if is_full
                for x in 1:X
                    wcx = sum(@view P[c, x, :])
                    wcx <= 1e-15 && continue
                    ps = Float64[P[c, x, y] / wcx for y in 1:Y if P[c, x, y] > 1e-15]
                    A += wcx * (sum(p^qf for p in ps)^(1.0 / qf))
                end
            else
                wc = sum(@view P_red[c, :])
                wc <= 1e-15 && continue
                ps = Float64[P_red[c, y] / wc for y in 1:Y if P_red[c, y] > 1e-15]
                A += wc * (sum(p^qf for p in ps)^(1.0 / qf))
            end
        end
        A <= 1e-15 && return 0.0
        for c in 1:C
            inv_pi = 1.0 / max(pi_by_c[c], 1e-6)
            if is_full
                for x in 1:X
                    wcx = sum(@view P[c, x, :])
                    wcx <= 1e-15 && continue
                    ps = Float64[P[c, x, y] / wcx for y in 1:Y if P[c, x, y] > 1e-15]
                    nq = sum(p^qf for p in ps)^(1.0 / qf)
                    k1 = sum(p^(qf - 1.0) for p in ps) / (nq^(qf - 1.0))
                    k2 = sum(p^(2.0 * qf - 1.0) for p in ps) / (nq^(2.0 * qf - 1.0))
                    sum_w_kap += inv_pi * (k1 - k2)
                    for p in ps
                        g = (p / nq)^(qf - 1.0)
                        var_w_g += inv_pi * wcx * p * (g - A)^2
                    end
                end
            else
                wc = sum(@view P_red[c, :])
                wc <= 1e-15 && continue
                ps = Float64[P_red[c, y] / wc for y in 1:Y if P_red[c, y] > 1e-15]
                nq = sum(p^qf for p in ps)^(1.0 / qf)
                k1 = sum(p^(qf - 1.0) for p in ps) / (nq^(qf - 1.0))
                k2 = sum(p^(2.0 * qf - 1.0) for p in ps) / (nq^(2.0 * qf - 1.0))
                sum_w_kap += inv_pi * (k1 - k2)
                for p in ps
                    g = (p / nq)^(qf - 1.0)
                    var_w_g += inv_pi * wc * p * (g - A)^2
                end
            end
        end
        b_nats = -(qf / (2.0 * nf * A)) * sum_w_kap -
                 (qf / (2.0 * (1.0 - qf) * nf)) * (var_w_g / (A^2))
        return b_nats * inv_lb
    end
    return _ent_bias_w(false) - _ent_bias_w(true)
end

function _inc_rand_dir(rng::AbstractRNG, a::AbstractVector{Float64})
    g = [_rand_gamma_pure(rng, max(v, 1e-6)) for v in a]
    s = sum(g)
    return s > 0.0 ? g ./ s : fill(1.0 / length(a), length(a))
end

function _inc_sample_cat(rng::AbstractRNG, probs::AbstractVector{Float64})
    u = rand(rng)
    acc = 0.0
    for i in eachindex(probs)
        acc += probs[i]
        u <= acc && return i
    end
    return length(probs)
end

# -------------------------------------------------------------------------
# 1. IPW & Doubly Robust (RRZ AIPW) Arimoto–Rényi TE under MAR Gaps
# -------------------------------------------------------------------------
"""
    IPWArimotoResult

Result of `ipw_arimoto_te`: complete-case, Horvitz–Thompson IPW (with exact
stratum-`1/π_c` generalized Miller–Madow debiasing and estimated-propensity
projected HAC standard errors), and Doubly Robust Robins–Rotnitzky–Zhao (RRZ)
AIPW Arimoto–Rényi transfer entropy under Missing-at-Random (MAR) gaps.
"""
struct IPWArimotoResult
    te_cc::Float64
    te_cc_debiased::Float64
    te_ipw::Float64
    te_ipw_debiased::Float64
    se_ipw_hac::Float64
    ci_ipw_hac::Tuple{Float64, Float64}
    te_aipw::Float64
    te_aipw_debiased::Float64
    se_aipw_hac::Float64
    ci_aipw_hac::Tuple{Float64, Float64}
    n_total::Int
    n_observed::Int
    n_kish::Float64
    missing_frac::Float64
    q::Float64
    h::Int
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::IPWArimotoResult)
    @printf(io,
            "IPWArimotoResult(q=%.2f, h=%d, miss=%.1f%% | CC=%.4f, IPW=%.4f [%.4f, %.4f], AIPW=%.4f [%.4f, %.4f])",
            r.q, r.h, 100 * r.missing_frac, r.te_cc_debiased,
            r.te_ipw_debiased, r.ci_ipw_hac[1], r.ci_ipw_hac[2],
            r.te_aipw_debiased, r.ci_aipw_hac[1], r.ci_aipw_hac[2])
end

"""
    ipw_arimoto_te(
        x::AbstractVector,
        y::AbstractVector;
        z=nothing, q::Real=2.0, h::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=PreEncoded(),
        propensity_strata=nothing,
        true_propensity=nothing,
        pi_min::Real=0.05,
        level::Real=0.95,
        base::Real=2.0,
    ) -> IPWArimotoResult

Compute MAR-consistent Horvitz–Thompson IPW and Doubly Robust (RRZ AIPW)
Arimoto–Rényi transfer entropy with exact stratum-`1/π_c` second-order debiasing
and Newey–West Bartlett HAC confidence intervals.

- Missing entries may be encoded as `missing`, `NaN`, or `<= 0` (when using `PreEncoded()`).
- Propensities `π̂_t = P(R_t = 1 | S_t)` default to empirical observation rates within
  conditioning strata `(y_t, z_t)`, or may be supplied via `propensity_strata` or
  `true_propensity`.
"""
function ipw_arimoto_te(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    q::Real = 2.0,
    h::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = PreEncoded(),
    propensity_strata::Union{Nothing, AbstractVector} = nothing,
    true_propensity::Union{Nothing, AbstractVector{<:Real}} = nothing,
    pi_min::Real = 0.05,
    level::Real = 0.95,
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level); pmin = Float64(pi_min)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    (0.0 < pmin < 1.0) || throw(ArgumentError("pi_min must lie strictly in (0, 1)."))
    h >= 1 || throw(ArgumentError("h must be >= 1."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x)
    sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    tup = _inc_aligned_tuples(sx, sy, sz; h = h)
    n_tot = tup.n_tot
    n_obs = count(tup.valid)
    missing_frac = 1.0 - n_obs / max(1, n_tot)
    if n_obs < 5
        return IPWArimotoResult(NaN, NaN, NaN, NaN, NaN, (NaN, NaN),
                                NaN, NaN, NaN, (NaN, NaN),
                                n_tot, n_obs, 0.0, missing_frac, qf, h, lvl, bf)
    end

    c_map = Dict{Tuple{Int, Int}, Int}()
    for t in 1:n_tot
        if tup.yp[t] > 0 && tup.zp[t] > 0
            key = (tup.yp[t], tup.zp[t])
            haskey(c_map, key) || (c_map[key] = length(c_map) + 1)
        end
    end
    C = max(1, length(c_map))
    X = max(1, maximum(vcat([0], filter(>(0), tup.xp))))
    Y = max(1, maximum(vcat([0], filter(>(0), tup.yf))))

    c_idx = [tup.yp[t] > 0 && tup.zp[t] > 0 ? c_map[(tup.yp[t], tup.zp[t])] : 0 for t in 1:n_tot]
    x_idx = tup.xp
    y_idx = tup.yf

    pi_hat = ones(Float64, n_tot)
    if true_propensity !== nothing
        length(true_propensity) >= n_tot || throw(DimensionMismatch("true_propensity must have length >= T - h."))
        for t in 1:n_tot
            pv = Float64(true_propensity[t])
            (isfinite(pv) && pv > 0.0 && pv <= 1.0) || throw(ArgumentError("true_propensity entries must be finite and in (0, 1]."))
            pi_hat[t] = clamp(pv, pmin, 1.0)
        end
    else
        if propensity_strata !== nothing
            length(propensity_strata) >= n_tot || throw(DimensionMismatch("propensity_strata must have length >= T - h."))
        end
        strata = propensity_strata === nothing ? c_idx : propensity_strata[1:n_tot]
        s_tot = Dict{Any, Int}()
        s_obs = Dict{Any, Int}()
        for t in 1:n_tot
            st = strata[t]
            s_tot[st] = get(s_tot, st, 0) + 1
            tup.valid[t] && (s_obs[st] = get(s_obs, st, 0) + 1)
        end
        for t in 1:n_tot
            st = strata[t]
            obs_s = get(s_obs, st, 0); tot_s = get(s_tot, st, 0)
            p_est = obs_s == tot_s ? 1.0 : (obs_s + 0.5) / (tot_s + 1.0)
            pi_hat[t] = clamp(p_est, pmin, 1.0)
        end
    end

    # Count rows with observed conditioning stratum c_t > 0 (relevant when default strata=c_idx)
    n_c_obs = count(>(0), c_idx)
    use_c_sub = (true_propensity === nothing && propensity_strata === nothing && n_c_obs < n_tot)
    n_eff_ipw = use_c_sub ? max(1, n_c_obs) : n_tot

    # 1. Complete case
    w_cc = Float64[tup.valid[t] ? 1.0 : 0.0 for t in 1:n_tot]
    P_cc, _ = _inc_joint_from_weights(c_idx, x_idx, y_idx, w_cc, C, X, Y)
    te_cc = _inc_arimoto_from_joint(P_cc, qf; base = bf)
    bias_cc = _inc_gmm_bias_stratum_weighted(P_cc, ones(Float64, C), n_obs, qf; base = bf)
    te_cc_deb = te_cc - bias_cc

    # 2. Horvitz–Thompson IPW with exact stratum-1/π_c debiasing & RRZ projection SE
    w_ipw = Float64[tup.valid[t] ? 1.0 / pi_hat[t] : 0.0 for t in 1:n_tot]
    sw = sum(w_ipw)
    sw2 = sum(wi^2 for wi in w_ipw)
    n_kish = sw2 > 0.0 ? (sw^2) / sw2 : 0.0
    P_ipw, _ = _inc_joint_from_weights(c_idx, x_idx, y_idx, w_ipw, C, X, Y)
    te_ipw = _inc_arimoto_from_joint(P_ipw, qf; base = bf)

    pi_by_c = ones(Float64, C)
    for c in 1:C
        idx_c = findall(t -> c_idx[t] == c, 1:n_tot)
        isempty(idx_c) || (pi_by_c[c] = clamp(mean(pi_hat[t] for t in idx_c), pmin, 1.0))
    end
    bias_ipw = _inc_gmm_bias_stratum_weighted(P_ipw, pi_by_c, n_eff_ipw, qf; base = bf)
    te_ipw_deb = te_ipw - bias_ipw

    z_crit = _norm_quantile_pure(0.5 + 0.5 * lvl)
    L_hac = max(1, h - 1, floor(Int, 4.0 * (n_eff_ipw / 100.0)^(2.0 / 9.0)))

    G_ipw = _inc_arimoto_grad_joint(P_ipw, qf; base = bf)
    mean_G = sum(P_ipw[c, x, y] * G_ipw[c, x, y] for c in 1:C, x in 1:X, y in 1:Y)
    mG_by_c = zeros(Float64, C)
    for c in 1:C
        wc = sum(@view P_ipw[c, :, :])
        wc > 1e-15 && (mG_by_c[c] = sum(P_ipw[c, x, y] * (G_ipw[c, x, y] - mean_G) for x in 1:X, y in 1:Y) / wc)
    end
    psi_ipw = zeros(Float64, n_tot)
    w_scale = sw / max(1, n_eff_ipw)
    inv_w_scale = 1.0 / max(w_scale, 1e-12)
    for t in 1:n_tot
        ct = c_idx[t]
        raw_t = tup.valid[t] ? w_ipw[t] * (G_ipw[ct, x_idx[t], y_idx[t]] - mean_G) : 0.0
        if true_propensity === nothing && propensity_strata === nothing && ct > 0
            r_over_pi = tup.valid[t] ? (1.0 / pi_hat[t]) : 0.0
            psi_ipw[t] = inv_w_scale * (raw_t - (r_over_pi - 1.0) * mG_by_c[ct])
        else
            psi_ipw[t] = inv_w_scale * raw_t
        end
    end
    psi_ipw_eff = use_c_sub ? Float64[psi_ipw[t] for t in 1:n_tot if c_idx[t] > 0] : psi_ipw
    se_ipw_hac = sqrt(_hac_long_run_var_pure(psi_ipw_eff, L_hac) / max(1, length(psi_ipw_eff)))
    ci_ipw_hac = (te_ipw_deb - z_crit * se_ipw_hac, te_ipw_deb + z_crit * se_ipw_hac)

    # 3. True One-Step Doubly Robust RRZ AIPW (no signed-PMF clamping)
    # Working outcome model P_mod(c, x, y) = P_all(c) * P_cc(x|c) * P_cc(y|c, x)
    # (exact unsmoothed P_cc when n_obs == n_tot for machine-precision zero-missingness parity).
    x_has_miss = any(t -> tup.xp[t] <= 0, 1:n_tot)
    y_has_miss = any(t -> tup.yf[t] <= 0, 1:n_tot)
    c_has_miss = any(t -> c_idx[t] <= 0, 1:n_tot)
    zero_miss = (n_obs == n_tot) && all(p -> abs(p - 1.0) <= 1e-12, pi_hat)

    if zero_miss
        te_aipw = te_cc
        te_aipw_deb = te_cc_deb
        se_aipw_hac = se_ipw_hac
        ci_aipw_hac = ci_ipw_hac
    else
        c_all_counts = zeros(Float64, C)
        for t in 1:n_tot
            c_idx[t] > 0 && (c_all_counts[c_idx[t]] += 1.0)
        end
        P_mod_c = (c_all_counts .+ 0.5) ./ (sum(c_all_counts) + 0.5 * C)
        P_mod_x_given_c  = zeros(Float64, C, X)
        P_mod_y_given_cx = zeros(Float64, C, X, Y)
        P_mod = zeros(Float64, C, X, Y)
        for c in 1:C
            wc = sum(@view P_cc[c, :, :])
            for x in 1:X
                wcx = sum(@view P_cc[c, x, :])
                P_mod_x_given_c[c, x] = (wcx * n_obs + 0.5) / (wc * n_obs + 0.5 * X)
                for y in 1:Y
                    P_mod_y_given_cx[c, x, y] = (P_cc[c, x, y] * n_obs + 0.5 / Y) / (wcx * n_obs + 0.5)
                    P_mod[c, x, y] = P_mod_c[c] * P_mod_x_given_c[c, x] * P_mod_y_given_cx[c, x, y]
                end
            end
        end

        te_mod = _inc_arimoto_from_joint(P_mod, qf; base = bf)
        G_mod = _inc_arimoto_grad_joint(P_mod, qf; base = bf)
        mean_G_mod = sum(P_mod[c, x, y] * G_mod[c, x, y] for c in 1:C, x in 1:X, y in 1:Y)
        psi_mod = G_mod .- mean_G_mod

        # Per-stratum conditional expectations of zero-mean influence function psi_mod
        # Condition on (c, y) when only x is missing, on (c, x) when only y is missing,
        # and ALWAYS condition on c_t whenever c_t > 0 (never discarding c_t because of a single missing y!).
        m_by_c = zeros(Float64, C)
        for c in 1:C
            m_by_c[c] = sum(P_mod_x_given_c[c, x] * P_mod_y_given_cx[c, x, y] * psi_mod[c, x, y] for x in 1:X, y in 1:Y)
        end

        function _aug_eval_psi(ct::Int, xt::Int, yt::Int)
            if !c_has_miss && !y_has_miss && x_has_miss && ct > 0 && yt > 0
                denom = sum(P_mod_x_given_c[ct, x] * P_mod_y_given_cx[ct, x, yt] for x in 1:X)
                return denom > 0.0 ? sum((P_mod_x_given_c[ct, x] * P_mod_y_given_cx[ct, x, yt] / denom) * psi_mod[ct, x, yt] for x in 1:X) : m_by_c[ct]
            elseif !c_has_miss && !x_has_miss && y_has_miss && ct > 0 && xt > 0
                return sum(P_mod_y_given_cx[ct, xt, y] * psi_mod[ct, xt, y] for y in 1:Y)
            elseif ct > 0
                return m_by_c[ct]
            else
                return 0.0
            end
        end

        psi_aipw = zeros(Float64, n_tot)
        for t in 1:n_tot
            r_over_pi = tup.valid[t] ? 1.0 / pi_hat[t] : 0.0
            ct = c_idx[t]; xt = x_idx[t]; yt = y_idx[t]
            m_t = _aug_eval_psi(ct, xt, yt)
            obs_psi = tup.valid[t] ? psi_mod[ct, xt, yt] : 0.0
            psi_aipw[t] = r_over_pi * (obs_psi - m_t) + m_t
        end
        psi_aipw_eff = use_c_sub ? Float64[psi_aipw[t] for t in 1:n_tot if c_idx[t] > 0] : psi_aipw
        te_aipw = te_mod + mean(psi_aipw_eff)
        bias_aipw = _inc_gmm_bias_stratum_weighted(P_mod, pi_by_c, length(psi_aipw_eff), qf; base = bf)
        te_aipw_deb = te_aipw - bias_aipw
        se_aipw_hac = sqrt(_hac_long_run_var_pure(psi_aipw_eff, L_hac) / max(1, length(psi_aipw_eff)))
        ci_aipw_hac = (te_aipw_deb - z_crit * se_aipw_hac, te_aipw_deb + z_crit * se_aipw_hac)
    end

    return IPWArimotoResult(
        te_cc, te_cc_deb, te_ipw, te_ipw_deb, se_ipw_hac, ci_ipw_hac,
        te_aipw, te_aipw_deb, se_aipw_hac, ci_aipw_hac,
        n_tot, n_obs, n_kish, missing_frac, qf, h, lvl, bf,
    )
end

# -------------------------------------------------------------------------
# 2. Per-Stratum Evidence-Maximized EB-Shrunk Joint MI + Rubin's Rules
# -------------------------------------------------------------------------
"""
    RubinMIArimotoResult

Result of `rubin_mi_arimoto_te`: pooled Arimoto–Rényi transfer entropy via Rubin's
rules combining `M` probabilistic gap completions with closed-form HAC variance
(`arimoto_influence_uq`), reporting within/between standard errors, Fraction of
Missing Information (`fmi`), and the median per-stratum Type-II MLE shrinkage
concentration (`alpha_eb`).
"""
struct RubinMIArimotoResult
    te_mi::Float64
    se_total::Float64
    se_within::Float64
    se_between::Float64
    fmi::Float64
    ci::Tuple{Float64, Float64}
    alpha_eb::Float64
    M::Int
    mode::Symbol
    draws::Vector{Float64}
    q::Float64
    h::Int
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::RubinMIArimotoResult)
    @printf(io,
            "RubinMIArimotoResult(mode=:%s, M=%d, q=%.2f, h=%d | TE=%.4f, SE=%.4f, %.0f%% CI=[%.4f, %.4f], FMI=%.2f, α_EB=%.1f)",
            String(r.mode), r.M, r.q, r.h, r.te_mi, r.se_total, 100 * r.level,
            r.ci[1], r.ci[2], r.fmi, r.alpha_eb)
end

function _inc_select_eb_alpha_by_stratum(
    coupled_counts::Dict{Tuple{Int, Int, Int}, Vector{Float64}},
    p_red_map::Dict{Tuple{Int, Int}, Vector{Float64}},
    Kx::Int, Ky::Int,
)
    alphas = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 150.0, 400.0)
    alpha_map = Dict{Tuple{Int, Int}, Float64}()
    for (ckey, pr) in p_red_map
        yt, sea = ckey
        best_a = 8.0; best_ll = -Inf
        for a in alphas
            ll = 0.0
            for xt in 1:Kx
                cnt = get(coupled_counts, (yt, xt, sea), nothing)
                cnt === nothing && continue
                ncx = sum(cnt)
                ncx <= 0.0 && continue
                ll += _lgamma_pure(a) - _lgamma_pure(a + ncx)
                for y in 1:Ky
                    ay = max(a * pr[y], 1e-6)
                    ll += _lgamma_pure(ay + cnt[y]) - _lgamma_pure(ay)
                end
            end
            if ll > best_ll
                best_ll = ll; best_a = a
            end
        end
        alpha_map[ckey] = best_a
    end
    return alpha_map
end

function _inc_impute_univariate_markov(s::Vector{Int}, season::Vector{Int}, K::Int, rng::AbstractRNG)
    T = length(s); S_max = maximum(season)
    marg = [fill(0.5, K) for _ in 1:S_max]
    trans = Dict{Tuple{Int, Int}, Vector{Float64}}()
    for t in 1:T
        st = s[t]; sea = season[t]
        if st > 0
            marg[sea][st] += 1.0
            if t > 1 && s[t - 1] > 0
                v = get!(trans, (s[t - 1], sea)) do; fill(0.5, K); end
                v[st] += 1.0
            end
        end
    end
    out = copy(s)
    for t in 1:T
        out[t] > 0 && continue
        sea = season[t]
        p = if t > 1 && out[t - 1] > 0 && haskey(trans, (out[t - 1], sea))
            v = trans[(out[t - 1], sea)]; v ./ sum(v)
        else
            marg[sea] ./ sum(marg[sea])
        end
        if t < T && out[t + 1] > 0
            sea_n = season[t + 1]
            for cand in 1:K
                if haskey(trans, (cand, sea_n))
                    vn = trans[(cand, sea_n)]
                    p[cand] *= vn[out[t + 1]] / sum(vn)
                end
            end
            sp = sum(p); sp > 0.0 && (p ./= sp)
        end
        out[t] = _inc_sample_cat(rng, p)
    end
    return out
end

function _inc_impute_joint_eb(
    sx::Vector{Int}, sy::Vector{Int}, season::Vector{Int},
    Kx::Int, Ky::Int, h::Int, rng::AbstractRNG;
    alpha_map_cached::Union{Nothing, Dict{Tuple{Int, Int}, Float64}} = nothing,
)
    T = length(sx); S_max = maximum(season)
    red_counts  = Dict{Tuple{Int, Int}, Vector{Float64}}()
    x_given_c   = Dict{Tuple{Int, Int}, Vector{Float64}}()
    coupled_raw = Dict{Tuple{Int, Int, Int}, Vector{Float64}}()
    xmarg = [fill(0.5, Kx) for _ in 1:S_max]
    ymarg = [fill(0.5, Ky) for _ in 1:S_max]

    for t in 1:T
        sea = season[t]
        sx[t] > 0 && (xmarg[sea][sx[t]] += 1.0)
        sy[t] > 0 && (ymarg[sea][sy[t]] += 1.0)
        if sy[t] > 0 && sx[t] > 0
            vx = get!(x_given_c, (sy[t], sea)) do; zeros(Float64, Kx); end
            vx[sx[t]] += 1.0
        end
        if t + h <= T && sy[t] > 0 && sy[t + h] > 0
            vr = get!(red_counts, (sy[t], sea)) do; zeros(Float64, Ky); end
            vr[sy[t + h]] += 1.0
            if sx[t] > 0
                vc = get!(coupled_raw, (sy[t], sx[t], sea)) do; zeros(Float64, Ky); end
                vc[sy[t + h]] += 1.0
            end
        end
    end

    p_red_map = Dict{Tuple{Int, Int}, Vector{Float64}}()
    for (k, cnt) in red_counts
        v = cnt .+ 0.25
        p_red_map[k] = v ./ sum(v)
    end
    amap = alpha_map_cached === nothing ? _inc_select_eb_alpha_by_stratum(coupled_raw, p_red_map, Kx, Ky) : alpha_map_cached

    q_x_draw = Dict{Tuple{Int, Int}, Vector{Float64}}()
    for (k, cnt) in x_given_c
        q_x_draw[k] = _inc_rand_dir(rng, cnt .+ 0.5)
    end
    p_y_draw = Dict{Tuple{Int, Int, Int}, Vector{Float64}}()
    for ((yt, sea), pr) in p_red_map
        a_c = get(amap, (yt, sea), 8.0)
        for xt in 1:Kx
            cnt = get(coupled_raw, (yt, xt, sea), zeros(Float64, Ky))
            p_y_draw[(yt, xt, sea)] = _inc_rand_dir(rng, cnt .+ a_c .* pr)
        end
    end

    ox = copy(sx); oy = copy(sy)
    for t in 1:T
        sea = season[t]
        if sx[t] <= 0
            if oy[t] > 0
                pr_x = haskey(q_x_draw, (oy[t], sea)) ? copy(q_x_draw[(oy[t], sea)]) : (xmarg[sea] ./ sum(xmarg[sea]))
                if t + h <= T && oy[t + h] > 0
                    y_fb = ymarg[sea][oy[t + h]] / sum(ymarg[sea])
                    for cand in 1:Kx
                        key = (oy[t], cand, sea)
                        pr_x[cand] *= haskey(p_y_draw, key) ? p_y_draw[key][oy[t + h]] : y_fb
                    end
                end
                sp = sum(pr_x)
                ox[t] = sp > 0.0 ? _inc_sample_cat(rng, pr_x ./ sp) : rand(rng, 1:Kx)
            else
                ox[t] = _inc_sample_cat(rng, xmarg[sea] ./ sum(xmarg[sea]))
            end
        end
        if sy[t] <= 0
            p = if t > h && oy[t - h] > 0 && ox[t - h] > 0 && haskey(p_y_draw, (oy[t - h], ox[t - h], season[t - h]))
                copy(p_y_draw[(oy[t - h], ox[t - h], season[t - h])])
            else
                ymarg[sea] ./ sum(ymarg[sea])
            end
            if ox[t] > 0
                x_fb = xmarg[sea][ox[t]] / sum(xmarg[sea])
                for cand in 1:Ky
                    p[cand] *= haskey(q_x_draw, (cand, sea)) ? q_x_draw[(cand, sea)][ox[t]] : x_fb
                end
            end
            if t + h <= T && ox[t] > 0 && oy[t + h] > 0
                y_fb = ymarg[sea][oy[t + h]] / sum(ymarg[sea])
                for cand in 1:Ky
                    key = (cand, ox[t], sea)
                    p[cand] *= haskey(p_y_draw, key) ? p_y_draw[key][oy[t + h]] : y_fb
                end
            end
            sp = sum(p)
            oy[t] = sp > 0.0 ? _inc_sample_cat(rng, p ./ sp) : rand(rng, 1:Ky)
        end
    end
    return ox, oy, amap
end

"""
    rubin_mi_arimoto_te(
        x::AbstractVector,
        y::AbstractVector;
        z=nothing, q::Real=2.0, h::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=PreEncoded(),
        mode::Symbol=:joint_eb,
        M::Int=25,
        level::Real=0.95,
        rng::AbstractRNG=Random.default_rng(),
        base::Real=2.0,
    ) -> RubinMIArimotoResult

Probabilistic Multiple Imputation for gapped discrete transfer entropy combined via
Rubin's rules using `arimoto_influence_uq`'s fast O(n) analytical HAC variance
(zero nested bootstrapping).

- `mode = :joint_eb` (default): Per-stratum Dirichlet–multinomial Type-II MLE
  Empirical-Bayes shrunk MAR-congenial imputation centering coupled rows toward
  `p̂_red(·|c)` with exact MAR source prior `q(x|c)`.
- `mode = :univariate`: Uncongenial univariate Markov-bridge imputation (for diagnostics).
"""
function rubin_mi_arimoto_te(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    q::Real = 2.0,
    h::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = PreEncoded(),
    mode::Symbol = :joint_eb,
    M::Int = 25,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    M >= 2 || throw(ArgumentError("M must be >= 2 for Rubin's rules variance pooling."))
    h >= 1 || throw(ArgumentError("h must be >= 1."))
    mode in (:joint_eb, :univariate) || throw(ArgumentError("mode must be :joint_eb or :univariate."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x)
    sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    length(sx) == length(sy) || throw(DimensionMismatch("x and y must have equal lengths."))
    if sz !== nothing
        length(sz) == length(sx) || throw(DimensionMismatch("z must have length equal to x and y."))
    end
    T = length(sx)
    season = sz === nothing ? ones(Int, T) : [sz[t] > 0 ? sz[t] : 1 for t in 1:T]
    Kx = max(2, maximum(vcat([0], filter(>(0), sx))))
    Ky = max(2, maximum(vcat([0], filter(>(0), sy))))

    amap_cached = nothing
    ts = Vector{Float64}(undef, M)
    vs = Vector{Float64}(undef, M)
    for m in 1:M
        sx_m, sy_m = if mode === :univariate
            (_inc_impute_univariate_markov(sx[1:T], season, Kx, rng),
             _inc_impute_univariate_markov(sy[1:T], season, Ky, rng))
        else
            ox, oy, amap_out = _inc_impute_joint_eb(sx[1:T], sy[1:T], season, Kx, Ky, h, rng;
                                                    alpha_map_cached = amap_cached)
            amap_cached = amap_out
            (ox, oy)
        end
        r = arimoto_influence_uq(sx_m, sy_m; z = sz === nothing ? nothing : sz[1:T],
                                 q = qf, h = h, encoder = PreEncoded(),
                                 encoder_y = PreEncoded(), encoder_z = PreEncoded(), base = bf)
        ts[m] = r.te_debiased
        vs[m] = r.se_hac^2
    end
    alpha_med = amap_cached === nothing || isempty(amap_cached) ? NaN : median(collect(values(amap_cached)))

    T_bar = mean(ts)
    V_within = mean(vs)
    B_between = var(ts; corrected = true)
    V_total = V_within + (1.0 + 1.0 / M) * B_between
    se_total = sqrt(max(V_total, 0.0))
    fmi = V_total > 0.0 ? ((1.0 + 1.0 / M) * B_between) / V_total : 0.0
    df_rubin = B_between > 1e-16 ? (M - 1) * (1.0 + V_within / ((1.0 + 1.0 / M) * B_between))^2 : 1e6
    t_crit = _t_quantile_pure(0.5 + 0.5 * lvl, df_rubin)
    ci = (T_bar - t_crit * se_total, T_bar + t_crit * se_total)

    return RubinMIArimotoResult(
        T_bar, se_total, sqrt(max(V_within, 0.0)), sqrt(max(B_between, 0.0)),
        fmi, ci, alpha_med, M, mode, ts, qf, h, lvl, bf,
    )
end

# -------------------------------------------------------------------------
# 3. Sharp Nonparametric MNAR Credal-Ball Bounds & Universal Breakdown δ*
# -------------------------------------------------------------------------
"""
    ManskiMissingnessResult

Sharp nonparametric Missing-Not-at-Random (MNAR) partial-identification bounds
`[T_min(δ), T_max(δ)]` over all unobserved joint laws `Q` in the credal ball
`P_δ = (1 - δ) P_obs + δ Q`, together with the exact order-independent universal
breakdown fraction `delta_star` (smallest `δ` at which `T^A_q(P_δ) = 0` is achievable)
and the closed-form marginal-preserving Sibson-∞ upper bound `delta_sibson`.
"""
struct ManskiMissingnessResult
    te_obs::Float64
    delta_obs::Float64
    delta_star::Float64
    delta_sibson::Float64
    lb_at_obs::Float64
    ub_at_obs::Float64
    delta_grid::Vector{Float64}
    lower_bounds::Vector{Float64}
    upper_bounds::Vector{Float64}
    q::Float64
    h::Int
    base::Float64
end

function Base.show(io::IO, r::ManskiMissingnessResult)
    @printf(io,
            "ManskiMissingnessResult(q=%.2f, h=%d | T_obs=%.4f, miss=%.1f%%, exact δ*=%.1f%% (Sibson %.1f%%), bounds@obs=[%.4f, %.4f])",
            r.q, r.h, r.te_obs, 100 * r.delta_obs, 100 * r.delta_star, 100 * r.delta_sibson,
            r.lb_at_obs, r.ub_at_obs)
end

"""
    exact_mnar_breakdown_delta(P_obs::Array{Float64, 3}; n_iter::Int=400)

Compute the exact universal MNAR missingness breakdown fraction `δ* ∈ [0, 1)` for a
discrete joint distribution `P_obs[c, x, y]`: the smallest contamination fraction `δ`
such that an adversarial missing law `Q` can make `P_δ = (1 - δ) P_obs + δ Q` satisfy
exact conditional independence `Y ⟂ X | C` (so `T^A_q(P_δ) = 0` for all `q > 0`).

Also returns the closed-form Sibson-∞ marginal-preserving bound `delta_sibson` and
the explicit adversarial null-achieving distribution `Q_star`.
"""
function exact_mnar_breakdown_delta(P_obs::Array{Float64, 3}; n_iter::Int = 500)
    n_iter >= 1 || throw(ArgumentError("n_iter must be >= 1."))
    all(isfinite, P_obs) || throw(ArgumentError("P_obs entries must be finite."))
    all(>=(0.0), P_obs) || throw(ArgumentError("P_obs entries must be non-negative."))
    C, X, Y = size(P_obs)
    sP = sum(P_obs)
    sP > 0.0 || throw(ArgumentError("P_obs must have strictly positive total probability mass."))
    P = P_obs ./ sP

    sibson_sum = 0.0
    for c in 1:C
        wc = sum(@view P[c, :, :])
        wc <= 1e-15 && continue
        s_max = 0.0
        for y in 1:Y
            mx = 0.0
            for x in 1:X
                wcx = sum(@view P[c, x, :])
                wcx > 1e-15 && (mx = max(mx, P[c, x, y] / wcx))
            end
            s_max += mx
        end
        sibson_sum += wc * s_max
    end
    delta_sibson = max(0.0, 1.0 - 1.0 / max(1.0, sibson_sum))

    L_tot = 0.0
    M_opt = zeros(Float64, C, X)
    r_opt = zeros(Float64, C, Y)
    for c in 1:C
        A = @view P[c, :, :]
        wc = sum(A)
        if wc <= 1e-15
            r_opt[c, :] .= 1.0 / Y
            continue
        end
        r = [sum(@view A[:, y]) / wc for y in 1:Y]
        active_y = [sum(@view A[:, y]) > 1e-15 for y in 1:Y]
        best_r = copy(r); best_val = Inf
        for it in 1:n_iter
            val = 0.0
            grad = zeros(Float64, Y)
            for x in 1:X
                mx = 0.0; argy = 1
                for y in 1:Y
                    active_y[y] || continue
                    v = A[x, y] / max(r[y], 1e-12)
                    if v > mx
                        mx = v; argy = y
                    end
                end
                val += mx
                mx > 0.0 && (grad[argy] -= A[x, argy] / max(r[argy]^2, 1e-24))
            end
            if val < best_val
                best_val = val; best_r .= r
            end
            gnorm = maximum(abs.(grad))
            if gnorm > 0.0
                step = 0.4 / sqrt(Float64(it))
                for y in 1:Y
                    r[y] = active_y[y] ? r[y] * exp(-step * (grad[y] / gnorm)) : 0.0
                end
                r ./= sum(r)
            end
        end
        r_opt[c, :] .= best_r
        L_c = 0.0
        for x in 1:X
            mx = 0.0
            for y in 1:Y
                active_y[y] && (mx = max(mx, A[x, y] / max(best_r[y], 1e-12)))
            end
            M_opt[c, x] = mx
            L_c += mx
        end
        L_tot += L_c
    end
    delta_star = max(0.0, 1.0 - 1.0 / max(1.0, L_tot))

    Q_star = zeros(Float64, C, X, Y)
    if delta_star > 1e-12
        for c in 1:C, x in 1:X, y in 1:Y
            target = (M_opt[c, x] / L_tot) * r_opt[c, y]
            Q_star[c, x, y] = max(0.0, (target - (1.0 - delta_star) * P[c, x, y]) / delta_star)
        end
        sq = sum(Q_star)
        sq > 0.0 && (Q_star ./= sq)
    end
    return (
        delta_star = delta_star,
        delta_sibson = delta_sibson,
        L_tot = L_tot,
        Q_star = Q_star,
    )
end

"""
    manski_missingness_bounds(
        x::AbstractVector,
        y::AbstractVector;
        z=nothing, q::Real=2.0, h::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=PreEncoded(),
        delta_grid=nothing,
        base::Real=2.0,
    ) -> ManskiMissingnessResult

Compute numerical nonparametric MNAR credal-ball bounds `[T_min(δ), T_max(δ)]` over
the observed discrete support via Frank–Wolfe optimization driven by the exact Arimoto
influence-function gradient `∇_Q T^A_q(P_δ) = δ ψ_q(P_δ)`, together with the exact
universal order-independent breakdown fraction `δ*` (`T_min(δ) = 0` for all `δ >= δ*`).
"""
function manski_missingness_bounds(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    q::Real = 2.0,
    h::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = PreEncoded(),
    delta_grid::Union{Nothing, AbstractVector{<:Real}} = nothing,
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    h >= 1 || throw(ArgumentError("h must be >= 1."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x); sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    tup = _inc_aligned_tuples(sx, sy, sz; h = h)
    n_obs = count(tup.valid)
    delta_obs = 1.0 - n_obs / max(1, tup.n_tot)
    if n_obs < 5
        dg = delta_grid === nothing ? Float64[0.0] : Float64.(delta_grid)
        return ManskiMissingnessResult(NaN, delta_obs, NaN, NaN, NaN, NaN,
                                       dg, fill(NaN, length(dg)), fill(NaN, length(dg)), qf, h, bf)
    end

    c_map = Dict{Tuple{Int, Int}, Int}()
    for t in 1:tup.n_tot
        if tup.valid[t]
            key = (tup.yp[t], tup.zp[t])
            haskey(c_map, key) || (c_map[key] = length(c_map) + 1)
        end
    end
    C = max(1, length(c_map))
    X = max(1, maximum(vcat([0], filter(>(0), tup.xp))))
    Y = max(1, maximum(vcat([0], filter(>(0), tup.yf))))
    c_idx = [tup.valid[t] ? c_map[(tup.yp[t], tup.zp[t])] : 0 for t in 1:tup.n_tot]
    w_cc = Float64[tup.valid[t] ? 1.0 : 0.0 for t in 1:tup.n_tot]
    P_obs, _ = _inc_joint_from_weights(c_idx, tup.xp, tup.yf, w_cc, C, X, Y)

    te_obs = _inc_arimoto_from_joint(P_obs, qf; base = bf)
    bd = exact_mnar_breakdown_delta(P_obs)

    dgrid = if delta_grid === nothing
        sort(unique(vcat([0.0, delta_obs], collect(range(0.0, 0.40; length = 21)))))
    else
        dg = Float64.(delta_grid)
        all(d -> 0.0 <= d < 1.0, dg) || throw(ArgumentError("delta_grid entries must lie in [0, 1)."))
        dg
    end

    function _opt_bound(delta::Float64, mode::Symbol)
        delta <= 1e-12 && return te_obs
        if mode === :min && delta >= bd.delta_star - 1e-9
            return 0.0
        end
        starts = Array{Float64, 3}[]
        if mode === :min
            push!(starts, bd.Q_star)
            push!(starts, fill(1.0 / (C * X * Y), C, X, Y))
        else
            c_big = argmax([sum(@view P_obs[c, :, :]) for c in 1:C])
            k_min = min(X, Y)
            Q_det = zeros(Float64, C, X, Y)
            for k in 1:k_min; Q_det[c_big, k, k] = 1.0 / k_min; end
            push!(starts, Q_det)
            Q_det2 = zeros(Float64, C, X, Y)
            for k in 1:k_min; Q_det2[c_big, k, Y - k + 1] = 1.0 / k_min; end
            push!(starts, Q_det2)
        end
        best_val = mode === :min ? Inf : -Inf
        for Q0 in starts
            Q = copy(Q0)
            for it in 1:80
                P_mix = (1.0 - delta) .* P_obs .+ delta .* Q
                val = _inc_arimoto_from_joint(P_mix, qf; base = bf)
                if (mode === :min && val < best_val) || (mode === :max && val > best_val)
                    best_val = val
                end
                G = _inc_arimoto_grad_joint(P_mix, qf; base = bf)
                idx = mode === :min ? argmin(G) : argmax(G)
                best_step_val = val; best_Q = Q
                for alpha in (2.0 / (it + 2.0), 0.15, 0.03)
                    Q_cand = (1.0 - alpha) .* Q
                    Q_cand[idx] += alpha
                    v_cand = _inc_arimoto_from_joint((1.0 - delta) .* P_obs .+ delta .* Q_cand, qf; base = bf)
                    if (mode === :min && v_cand < best_step_val) || (mode === :max && v_cand > best_step_val)
                        best_step_val = v_cand; best_Q = Q_cand
                    end
                end
                Q = best_Q
            end
            val = _inc_arimoto_from_joint((1.0 - delta) .* P_obs .+ delta .* Q, qf; base = bf)
            if (mode === :min && val < best_val) || (mode === :max && val > best_val)
                best_val = val
            end
        end
        return best_val
    end

    lb = [_opt_bound(d, :min) for d in dgrid]
    ub = [_opt_bound(d, :max) for d in dgrid]
    # Enforce exact nested-ball monotonicity across delta_grid
    ord = sortperm(dgrid)
    for idx in 2:length(ord)
        i_prev = ord[idx - 1]; i_cur = ord[idx]
        lb[i_cur] = min(lb[i_cur], lb[i_prev])
        ub[i_cur] = max(ub[i_cur], ub[i_prev])
    end
    idx_obs = findfirst(d -> abs(d - delta_obs) < 1e-12, dgrid)
    lb_obs = idx_obs === nothing ? _opt_bound(delta_obs, :min) : lb[idx_obs]
    ub_obs = idx_obs === nothing ? _opt_bound(delta_obs, :max) : ub[idx_obs]

    return ManskiMissingnessResult(
        te_obs, delta_obs, bd.delta_star, bd.delta_sibson,
        lb_obs, ub_obs, dgrid, lb, ub, qf, h, bf,
    )
end

# -------------------------------------------------------------------------
# 4. Short-Overlap Semi-Supervised Empirical-Bayes Dirichlet–Arimoto Shrinkage
# -------------------------------------------------------------------------
"""
    OverlapShrinkageResult

Result of `overlap_shrinkage_arimoto_te` for short-overlap streams where target `y`
has a long history (`n_long_target >> n_overlap`). Centers sparse overlap Dirichlet
rows toward `λ_long * p̂_long(·|c) + (1 - λ_long) * p̂_ov(·|c)` with automatic
Jensen–Shannon stationarity attenuation `λ_long = exp(-jsd_decay * stationarity_jsd)`.
"""
struct OverlapShrinkageResult
    te_ov_debiased::Float64
    se_ov_hac::Float64
    ci_ov_hac::Tuple{Float64, Float64}
    te_dir_ov_mean::Float64
    ci_dir_ov::Tuple{Float64, Float64}
    te_dir_ss_mean::Float64
    ci_dir_ss::Tuple{Float64, Float64}
    stationarity_jsd::Float64
    lambda_long::Float64
    n_overlap::Int
    n_long_target::Int
    q::Float64
    h::Int
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::OverlapShrinkageResult)
    @printf(io,
            "OverlapShrinkageResult(n_ov=%d/%d, JSD=%.4f, λ=%.2f | OvDeb=%.4f, DirOv=%.4f, DirSS=%.4f [%.4f, %.4f])",
            r.n_overlap, r.n_long_target, r.stationarity_jsd, r.lambda_long,
            r.te_ov_debiased, r.te_dir_ov_mean, r.te_dir_ss_mean, r.ci_dir_ss[1], r.ci_dir_ss[2])
end

"""
    overlap_shrinkage_arimoto_te(
        x::AbstractVector,
        y::AbstractVector;
        z=nothing, q::Real=2.0, h::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=PreEncoded(),
        alpha::Real=3.0,
        jsd_decay::Real=20.0,
        n_draws::Int=400,
        level::Real=0.95,
        rng::AbstractRNG=Random.default_rng(),
        base::Real=2.0,
    ) -> OverlapShrinkageResult

Short-overlap semi-supervised empirical-Bayes Dirichlet–Arimoto transfer entropy.
Evaluates likelihood counts strictly on the co-observed overlap window (preventing
epoch drift from mimicking causal flow), while borrowing the target's full long
history to stabilize prior centering `p̂_long(·|c)` with an automatic Jensen–Shannon
stationarity guard.
"""
function overlap_shrinkage_arimoto_te(
    x::AbstractVector,
    y::AbstractVector;
    z::Union{Nothing, AbstractVector} = nothing,
    q::Real = 2.0,
    h::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = PreEncoded(),
    alpha::Real = 3.0,
    jsd_decay::Real = 20.0,
    n_draws::Int = 400,
    level::Real = 0.95,
    rng::AbstractRNG = Random.default_rng(),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    af = Float64(alpha); jd = Float64(jsd_decay)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    (isfinite(af) && af > 0.0) || throw(ArgumentError("alpha must be finite and > 0."))
    (isfinite(jd) && jd >= 0.0) || throw(ArgumentError("jsd_decay must be finite and >= 0."))
    n_draws >= 20 || throw(ArgumentError("n_draws must be >= 20."))
    h >= 1 || throw(ArgumentError("h must be >= 1."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x); sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    tup = _inc_aligned_tuples(sx, sy, sz; h = h)

    r_ov = arimoto_influence_uq(sx, sy; z = sz, q = qf, h = h, encoder = PreEncoded(),
                                encoder_y = PreEncoded(), encoder_z = PreEncoded(),
                                level = lvl, base = bf)
    d_ov = dirichlet_arimoto_posterior(sx, sy; z = sz, q = qf, h = h, encoder = PreEncoded(),
                                       encoder_y = PreEncoded(), encoder_z = PreEncoded(),
                                       alpha = alpha, n_draws = n_draws, level = lvl,
                                       rng = MersenneTwister(rand(rng, UInt32)), base = bf)

    c_map = Dict{Tuple{Int, Int}, Int}()
    for t in 1:tup.n_tot
        if tup.yp[t] > 0 && tup.zp[t] > 0 && tup.yf[t] > 0
            key = (tup.yp[t], tup.zp[t])
            haskey(c_map, key) || (c_map[key] = length(c_map) + 1)
        end
    end
    C = max(1, length(c_map))
    X = max(1, maximum(vcat([0], filter(>(0), tup.xp))))
    Y = max(1, maximum(vcat([0], filter(>(0), tup.yf))))

    long_cy = zeros(Float64, C, Y)
    ov_cxy  = zeros(Float64, C, X, Y)
    n_long = 0; n_ov = 0
    for t in 1:tup.n_tot
        if tup.yp[t] > 0 && tup.zp[t] > 0 && tup.yf[t] > 0
            ci = c_map[(tup.yp[t], tup.zp[t])]
            long_cy[ci, tup.yf[t]] += 1.0
            n_long += 1
            if tup.xp[t] > 0
                ov_cxy[ci, tup.xp[t], tup.yf[t]] += 1.0
                n_ov += 1
            end
        end
    end
    ov_cy = dropdims(sum(ov_cxy; dims = 2); dims = 2)
    if n_ov < 5
        return OverlapShrinkageResult(
            NaN, NaN, (NaN, NaN), NaN, (NaN, NaN), NaN, (NaN, NaN),
            NaN, NaN, n_ov, n_long, qf, h, lvl, bf,
        )
    end
    nonov_cy = long_cy .- ov_cy
    n_nonov = n_long - n_ov

    # Bias-adjusted Jensen–Shannon divergence between overlap and disjoint non-overlap target laws
    jsd_raw = 0.0
    jsd_null_bias = 0.0
    p_long_cond = zeros(Float64, C, Y)
    p_ov_cond   = zeros(Float64, C, Y)
    for c in 1:C
        nl = sum(@view long_cy[c, :])
        no = sum(@view ov_cy[c, :])
        nno = sum(@view nonov_cy[c, :])
        p_long_cond[c, :] .= (nl > 0 ? long_cy[c, :] ./ nl : fill(1.0 / Y, Y))
        p_ov_cond[c, :]   .= (no > 0 ? ov_cy[c, :] ./ no   : p_long_cond[c, :])
        if no > 0 && nno > 0
            p_nonov_c = nonov_cy[c, :] ./ nno
            w = no / n_ov
            m = 0.5 .* (p_ov_cond[c, :] .+ p_nonov_c)
            kl1 = sum(p_ov_cond[c, y] > 0 ? p_ov_cond[c, y] * log2(p_ov_cond[c, y] / m[y]) : 0.0 for y in 1:Y)
            kl2 = sum(p_nonov_c[y] > 0 ? p_nonov_c[y] * log2(p_nonov_c[y] / m[y]) : 0.0 for y in 1:Y)
            jsd_raw += w * 0.5 * (kl1 + kl2)
            k_act = max(1, count(y -> long_cy[c, y] > 0.0, 1:Y))
            jsd_null_bias += w * ((k_act - 1.0) / (8.0 * log(2.0))) * (1.0 / no + 1.0 / nno)
        end
    end
    jsd = n_nonov > 0 ? max(0.0, jsd_raw - jsd_null_bias) : 0.0
    lambda_long = exp(-jd * jsd)
    p_prior_center = lambda_long .* p_long_cond .+ (1.0 - lambda_long) .* p_ov_cond

    draws_ss = Vector{Float64}(undef, n_draws)
    ov_c  = [sum(@view ov_cy[c, :]) for c in 1:C]
    ov_cx = [sum(@view ov_cxy[c, x, :]) for c in 1:C, x in 1:X]
    P_draw = zeros(Float64, C, X, Y)
    for d in 1:n_draws
        wc = _inc_rand_dir(rng, ov_c .+ 0.5)
        for c in 1:C
            wx = _inc_rand_dir(rng, vec(ov_cx[c, :]) .+ 0.5)
            for x in 1:X
                py = _inc_rand_dir(rng, vec(ov_cxy[c, x, :]) .+ af .* vec(p_prior_center[c, :]))
                for y in 1:Y
                    P_draw[c, x, y] = wc[c] * wx[x] * py[y]
                end
            end
        end
        draws_ss[d] = _inc_arimoto_from_joint(P_draw, qf; base = bf)
    end
    tail = 0.5 * (1.0 - lvl)
    lo = quantile(draws_ss, tail)
    hi = quantile(draws_ss, 1.0 - tail)

    return OverlapShrinkageResult(
        r_ov.te_debiased, r_ov.se_hac, r_ov.ci_wald_hac,
        d_ov.posterior_mean, (d_ov.ci_low, d_ov.ci_high),
        mean(draws_ss), (lo, hi), jsd, lambda_long,
        n_ov, n_long, qf, h, lvl, bf,
    )
end

# -------------------------------------------------------------------------
# 5. Asynchronous / Irregular Timestamp Trailing-Window TE
# -------------------------------------------------------------------------
"""
    ClockWindowTEResult

Result of `clock_window_arimoto_te` for asynchronously or irregularly sampled
surveillance streams `(tx, x)` and `(ty, y)`, aligned via trailing clock-time
windows `[t_y - window_x, t_y]` without interpolation.
"""
struct ClockWindowTEResult
    te_raw::Float64
    te_debiased::Float64
    se_hac::Float64
    ci_hac::Tuple{Float64, Float64}
    n_matched::Int
    horizon::Float64
    window_x::Float64
    agg::Symbol
    q::Float64
    level::Float64
    base::Float64
end

function Base.show(io::IO, r::ClockWindowTEResult)
    @printf(io,
            "ClockWindowTEResult(q=%.2f, h=%.1f, win=%.1f, agg=:%s, n=%d | TE_deb=%.4f, SE_HAC=%.4f, %.0f%% CI=[%.4f, %.4f])",
            r.q, r.horizon, r.window_x, String(r.agg), r.n_matched,
            r.te_debiased, r.se_hac, 100 * r.level, r.ci_hac[1], r.ci_hac[2])
end

"""
    clock_window_arimoto_te(
        tx::AbstractVector{<:Real},
        x::AbstractVector,
        ty::AbstractVector{<:Real},
        y::AbstractVector;
        horizon::Real=7.0,
        window_x::Real=7.0,
        tol_h::Real=1.5,
        agg::Symbol=:mean,
        q::Real=2.0,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        level::Real=0.95,
        base::Real=2.0,
    ) -> ClockWindowTEResult

Compute analytically debiased Arimoto–Rényi transfer entropy and HAC confidence
intervals between two asynchronously or irregularly sampled streams `(tx, x)` and
`(ty, y)` (sorted timestamps in continuous units, e.g., days) without interpolation.

For each target timestamp `ty[i]`, finds the future target closest to `ty[i] + horizon`
within `±tol_h`, and aggregates source observations in the trailing clock window
`[ty[i] - window_x, ty[i]]` using `agg` (`:mean`, `:max`, or `:last`).
"""
function clock_window_arimoto_te(
    tx::AbstractVector{<:Real},
    x::AbstractVector,
    ty::AbstractVector{<:Real},
    y::AbstractVector;
    horizon::Real = 7.0,
    window_x::Real = 7.0,
    tol_h::Real = 1.5,
    agg::Symbol = :mean,
    q::Real = 2.0,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    level::Real = 0.95,
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    horizon > 0.0 || throw(ArgumentError("horizon must be > 0."))
    window_x >= 0.0 || throw(ArgumentError("window_x must be >= 0."))
    tol_h >= 0.0 || throw(ArgumentError("tol_h must be >= 0."))
    agg in (:mean, :max, :last) || throw(ArgumentError("agg must be :mean, :max, or :last."))
    length(tx) == length(x) || throw(DimensionMismatch("tx and x must have equal lengths."))
    length(ty) == length(y) || throw(DimensionMismatch("ty and y must have equal lengths."))
    all(t -> isfinite(Float64(t)), tx) || throw(ArgumentError("All tx timestamps must be finite."))
    all(t -> isfinite(Float64(t)), ty) || throw(ArgumentError("All ty timestamps must be finite."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    px = sortperm(tx); py = sortperm(ty)
    tx_s = Float64.(tx[px]); ty_s = Float64.(ty[py])
    x_s = Float64[(x[i] === missing || !isfinite(Float64(x[i]))) ? NaN : Float64(x[i]) for i in px]
    y_s = Float64[(y[i] === missing || !isfinite(Float64(y[i]))) ? NaN : Float64(y[i]) for i in py]

    ny = length(ty_s); nx = length(tx_s)
    yp_vals = Float64[]; yf_vals = Float64[]; xp_vals = Float64[]
    k_lo = 1
    for i in 1:ny
        isfinite(y_s[i]) || continue
        ti = ty_s[i]
        best_j = 0; best_dt = Float64(tol_h) + 1e-12
        for j in (i + 1):ny
            dt_raw = ty_s[j] - ti
            if dt_raw > Float64(horizon) + Float64(tol_h)
                break
            end
            dt = abs(dt_raw - Float64(horizon))
            if dt <= best_dt && isfinite(y_s[j])
                best_dt = dt; best_j = j
            end
        end
        best_j == 0 && continue

        # Half-open trailing window (ti - window_x, ti] (or exact match when window_x == 0)
        # prevents double-counting endpoints on aligned periodic grids.
        win_lo = Float64(window_x) > 0.0 ? (ti - Float64(window_x) + 1e-12) : (ti - 1e-12)
        while k_lo <= nx && tx_s[k_lo] < win_lo
            k_lo += 1
        end
        x_win = Float64[]
        for k in k_lo:nx
            tx_s[k] > ti + 1e-12 && break
            isfinite(x_s[k]) && push!(x_win, x_s[k])
        end
        isempty(x_win) && continue
        xv = agg === :max ? maximum(x_win) : (agg === :last ? x_win[end] : mean(x_win))
        push!(yp_vals, y_s[i]); push!(yf_vals, y_s[best_j]); push!(xp_vals, xv)
    end

    n_matched = length(yp_vals)
    if n_matched < 10
        return ClockWindowTEResult(NaN, NaN, NaN, (NaN, NaN), n_matched,
                                   Float64(horizon), Float64(window_x), agg, qf, lvl, bf)
    end

    sx = encode(encoder, xp_vals)
    sy_all = encode(enc_y, vcat(yp_vals, yf_vals))
    sy_p = sy_all[1:n_matched]
    sy_f = sy_all[(n_matched + 1):(2 * n_matched)]

    C = max(1, maximum(sy_p)); X = max(1, maximum(sx)); Y = max(1, maximum(sy_f))
    P, _ = _inc_joint_from_weights(sy_p, sx, sy_f, ones(Float64, n_matched), C, X, Y)
    te_raw = _inc_arimoto_from_joint(P, qf; base = bf)
    bias = _inc_gmm_bias_stratum_weighted(P, ones(Float64, C), n_matched, qf; base = bf)
    te_deb = te_raw - bias
    G = _inc_arimoto_grad_joint(P, qf; base = bf)
    mG = sum(P[c, x, y] * G[c, x, y] for c in 1:C, x in 1:X, y in 1:Y)
    psi = [G[sy_p[i], sx[i], sy_f[i]] - mG for i in 1:n_matched]
    L_hac = max(1, floor(Int, 4.0 * (n_matched / 100.0)^(2.0 / 9.0)))
    se_hac = sqrt(_hac_long_run_var_pure(psi, L_hac) / n_matched)
    z_crit = _norm_quantile_pure(0.5 + 0.5 * lvl)

    return ClockWindowTEResult(
        te_raw, te_deb, se_hac, (te_deb - z_crit * se_hac, te_deb + z_crit * se_hac),
        n_matched, Float64(horizon), Float64(window_x), agg, qf, lvl, bf,
    )
end

# -------------------------------------------------------------------------
# 6. Zero Direct Overlap via Shared Bridge Z (SDPI & Fréchet–Hoeffding Bounds)
# -------------------------------------------------------------------------
"""
    BridgeNonOverlapResult

Result of `bridge_nonoverlap_bounds` when source `X` and target `Y` never overlap
directly, but `(X, Z)` overlaps in Epoch 1 and `(Z, Y)` overlaps in Epoch 2.
Reports pairwise debiased TE (`te_xz_deb`, `te_zy_deb`), Markov-mediated indirect
information `markov_mediated_mi`, the exact Data Processing Inequality ceiling
`markov_dpi_ceiling`, Dobrushin total-variation contraction `eta_tv`, and the
non-Markov Fréchet–Hoeffding upper bound `nonmarkov_frechet_upper`.
"""
struct BridgeNonOverlapResult
    te_xz_deb::Float64
    te_zy_deb::Float64
    mi_xz::Float64
    mi_zy::Float64
    eta_tv::Float64
    markov_mediated_mi::Float64
    markov_dpi_ceiling::Float64
    sdpi_shannon_bound::Float64
    nonmarkov_frechet_lower::Float64
    nonmarkov_frechet_upper::Float64
    q::Float64
    h1::Int
    h2::Int
    base::Float64
end

function Base.show(io::IO, r::BridgeNonOverlapResult)
    @printf(io,
            "BridgeNonOverlapResult(q=%.2f, h=(%d,%d) | Mediated=%.4f, DPI_ceil=%.4f, η_TV=%.3f, Fréchet=[0, %.4f])",
            r.q, r.h1, r.h2, r.markov_mediated_mi, r.markov_dpi_ceiling,
            r.eta_tv, r.nonmarkov_frechet_upper)
end

"""
    bridge_nonoverlap_bounds(
        x_ep1::AbstractVector,
        z_ep1::AbstractVector,
        z_ep2::AbstractVector,
        y_ep2::AbstractVector;
        q::Real=2.0, h1::Int=1, h2::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        base::Real=2.0,
    ) -> BridgeNonOverlapResult

Analyze mediated indirect predictability and non-Markov partial-identification
bounds when `X` and `Y` are never observed concurrently, using a shared bridge
stream `Z` observed alongside `X` in Epoch 1 and alongside `Y` in Epoch 2.
"""
function bridge_nonoverlap_bounds(
    x_ep1::AbstractVector,
    z_ep1::AbstractVector,
    z_ep2::AbstractVector,
    y_ep2::AbstractVector;
    q::Real = 2.0,
    h1::Int = 1,
    h2::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    (h1 >= 1 && h2 >= 1) || throw(ArgumentError("h1 and h2 must be >= 1."))
    length(x_ep1) == length(z_ep1) || throw(DimensionMismatch("x_ep1 and z_ep1 must have equal lengths."))
    length(z_ep2) == length(y_ep2) || throw(DimensionMismatch("z_ep2 and y_ep2 must have equal lengths."))

    sz_all = encode(encoder, vcat(z_ep1, z_ep2))
    sz1 = sz_all[1:length(z_ep1)]
    sz2 = sz_all[(length(z_ep1) + 1):end]
    sx1 = encode(encoder, x_ep1)
    sy2 = encode(encoder, y_ep2)

    r_xz = arimoto_influence_uq(sx1, sz1; q = qf, h = h1, encoder = PreEncoded(), encoder_y = PreEncoded(), base = bf)
    r_zy = arimoto_influence_uq(sz2, sy2; q = qf, h = h2, encoder = PreEncoded(), encoder_y = PreEncoded(), base = bf)

    Kx = max(2, maximum(vcat([0], filter(>(0), sx1))))
    Kz = max(2, maximum(vcat([0], filter(>(0), sz_all))))
    Ky = max(2, maximum(vcat([0], filter(>(0), sy2))))

    C_xz = zeros(Float64, Kx, Kz)
    for t in 1:(length(sx1) - h1)
        (sx1[t] > 0 && sz1[t + h1] > 0) && (C_xz[sx1[t], sz1[t + h1]] += 1.0)
    end
    C_zy = zeros(Float64, Kz, Ky)
    for t in 1:(length(sz2) - h2)
        (sz2[t] > 0 && sy2[t + h2] > 0) && (C_zy[sz2[t], sy2[t + h2]] += 1.0)
    end
    P_x = [sum(@view C_xz[x, :]) for x in 1:Kx]; P_x ./= max(sum(P_x), 1e-12)
    K_xz = zeros(Float64, Kx, Kz)
    for x in 1:Kx
        s = sum(@view C_xz[x, :])
        K_xz[x, :] .= s > 0 ? C_xz[x, :] ./ s : fill(1.0 / Kz, Kz)
    end
    K_zy = zeros(Float64, Kz, Ky)
    for z in 1:Kz
        s = sum(@view C_zy[z, :])
        K_zy[z, :] .= s > 0 ? C_zy[z, :] ./ s : fill(1.0 / Ky, Ky)
    end

    # Dobrushin total-variation contraction η_TV(K_{Z -> Y}) strictly over observed Z rows
    active_z = [z for z in 1:Kz if sum(@view C_zy[z, :]) > 0.0]
    eta_tv = 0.0
    for i in 1:length(active_z), j in (i + 1):length(active_z)
        z1 = active_z[i]; z2 = active_z[j]
        tv = 0.5 * sum(abs(K_zy[z1, y] - K_zy[z2, y]) for y in 1:Ky)
        eta_tv = max(eta_tv, tv)
    end

    K_xy_med = K_xz * K_zy
    P_med = zeros(Float64, 1, Kx, Ky)
    for x in 1:Kx, y in 1:Ky
        P_med[1, x, y] = P_x[x] * K_xy_med[x, y]
    end
    te_mediated = _inc_arimoto_from_joint(P_med, qf; base = bf)

    P_xz_3 = reshape(Diagonal(P_x) * K_xz, 1, Kx, Kz)
    P_z_ep1 = vec(sum(Diagonal(P_x) * K_xz; dims = 1))
    P_z_ep1 ./= max(sum(P_z_ep1), 1e-12)
    P_zy_ep1_3 = reshape(Diagonal(P_z_ep1) * K_zy, 1, Kz, Ky)
    P_z_ep2 = [sum(@view C_zy[z, :]) for z in 1:Kz]; P_z_ep2 ./= max(sum(P_z_ep2), 1e-12)
    P_zy_ep2_3 = reshape(Diagonal(P_z_ep2) * K_zy, 1, Kz, Ky)

    mi_xz = _inc_arimoto_from_joint(P_xz_3, qf; base = bf)
    mi_zy = _inc_arimoto_from_joint(P_zy_ep2_3, qf; base = bf)
    mi_zy_at_p1 = _inc_arimoto_from_joint(P_zy_ep1_3, qf; base = bf)

    # Exact Data Processing Inequality ceiling along X - Z - Y:
    # For q != 1, Arimoto MI is monotone in the conditioning variable (I_q(X->Y) <= I_q(Z->Y)|_{P_{Z,1}}),
    # whereas target-variable monotonicity (<= I_q(X->Z)) holds generally only at q = 1.
    dpi_ceiling = abs(qf - 1.0) < 1e-10 ? min(mi_xz, mi_zy_at_p1) : mi_zy_at_p1

    # Exact Dobrushin SDPI bound for Shannon MI: I_1(X; Y) <= η_TV(K_{Z -> Y}) * I_1(X; Z)
    mi_xz_shannon = _inc_arimoto_from_joint(P_xz_3, 1.0; base = bf)
    sdpi_shannon_bound = eta_tv * mi_xz_shannon

    # Certified non-Markov partial-identification upper bound over ALL couplings P(X, Z, Y)
    # consistent with P_1(X, Z) and K_{Z -> Y}:
    inv_lb = 1.0 / log(bf)
    P_y_ep1 = vec(transpose(P_z_ep1) * K_zy)
    P_y_ep1 ./= max(sum(P_y_ep1), 1e-12)
    frechet_upper = if abs(qf - 1.0) < 1e-10
        h_x = -sum(p > 0 ? p * log(p) : 0.0 for p in P_x) * inv_lb
        h_y = -sum(p > 0 ? p * log(p) : 0.0 for p in P_y_ep1) * inv_lb
        P_xz_norm = C_xz ./ max(sum(C_xz), 1e-12)
        cond_cap = 0.0
        for z in 1:Kz
            wz = P_z_ep1[z]
            wz <= 1e-15 && continue
            px_gz = vec(P_xz_norm[:, z]) ./ max(sum(@view P_xz_norm[:, z]), 1e-15)
            py_gz = vec(K_zy[z, :])
            hx_z = -sum(p > 0 ? p * log(p) : 0.0 for p in px_gz) * inv_lb
            hy_z = -sum(p > 0 ? p * log(p) : 0.0 for p in py_gz) * inv_lb
            cond_cap += wz * min(hx_z, hy_z)
        end
        min(h_x, h_y, mi_xz_shannon + cond_cap)
    else
        # For q != 1, I^A_q(X -> Y) = H^A_q(Y) - H^A_q(Y|X) <= H^A_q(Y) under P_{Y,1} = P_{Z,1} K_{Z->Y}
        s_q = sum(p > 0 ? p^qf : 0.0 for p in P_y_ep1)
        s_q > 0.0 ? (1.0 / (1.0 - qf)) * log(s_q) * inv_lb : 0.0
    end

    return BridgeNonOverlapResult(
        r_xz.te_debiased, r_zy.te_debiased, mi_xz, mi_zy, eta_tv,
        te_mediated, dpi_ceiling, sdpi_shannon_bound, 0.0, frechet_upper,
        qf, h1, h2, bf,
    )
end
