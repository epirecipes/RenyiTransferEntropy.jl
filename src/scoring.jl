# Probabilistic proper scoring rules matching Hubverse / scoringutils (>= 2.1.0)
# Covers all four BDBV Modeling Hub leaderboard endpoints:
#   1. Weekly incidence (WIS, over/underprediction, dispersion, bias, AE_median, 50%/95% coverage)
#   2. Joint multivariate trajectory Energy Score (empirical scoringRules::es_sample convention)
#   3. Binary case presence P(>= 1 case) (Brier score, log score)
#   4. Ordinal 3-class trend (decrease / stable / increase: unnormalized RPS, log score)

const HUB_QUANTILES = Float64[
    0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50,
    0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99,
]

function _validate_wis_probs(probs::AbstractVector{<:Real})
    Base.require_one_based_indexing(probs)
    n_q = length(probs)
    (n_q >= 1 && isodd(n_q)) ||
        throw(ArgumentError("probs must have odd length with a central 0.5 median (got length $n_q)."))
    pf = Float64.(probs)
    all(p -> isfinite(p) && 0.0 < p < 1.0, pf) ||
        throw(ArgumentError("All probs must be finite and strictly in (0, 1)."))
    for i in 2:n_q
        pf[i] > pf[i - 1] || throw(ArgumentError("probs must be strictly increasing."))
    end
    mid = (n_q + 1) ÷ 2
    isapprox(pf[mid], 0.5; atol=1e-9) ||
        throw(ArgumentError("Central probability probs[$mid] must be 0.5 (got $(pf[mid]))."))
    for k in 1:(mid - 1)
        isapprox(pf[k] + pf[n_q - k + 1], 1.0; atol=1e-9) ||
            throw(ArgumentError("probs must be symmetric around 0.5 (probs[$k]=$(pf[k]), probs[$(n_q-k+1)]=$(pf[n_q-k+1]))."))
    end
    return pf
end

"""
    score_wis(samples::AbstractVector{<:Real}, obs::Real; probs=HUB_QUANTILES)

Compute exact `scoringutils` Weighted Interval Score (WIS) decomposition, quantile bias,
absolute error of median, and 50% / 95% central interval coverage from trajectory samples.
Requires `probs` to be an odd-length, strictly increasing, symmetric quantile grid centered at `0.5`.
"""
function score_wis(samples::AbstractVector{<:Real}, obs::Real; probs::AbstractVector{<:Real}=HUB_QUANTILES)
    isempty(samples) && throw(ArgumentError("samples must be non-empty."))
    sf = Float64.(samples)
    all(isfinite, sf) || throw(ArgumentError("samples must contain only finite values."))
    y = Float64(obs)
    isfinite(y) || throw(ArgumentError("obs must be finite."))

    pf = _validate_wis_probs(probs)
    qs = quantile(sf, pf)
    n_q = length(pf)
    K = (n_q - 1) ÷ 2
    mid = K + 1
    med = qs[mid]

    ae_med = abs(y - med)
    over_m = max(0.0, med - y)
    under_m = max(0.0, y - med)

    disp = 0.0
    over = 0.5 * over_m
    under = 0.5 * under_m

    @inbounds for k in 1:K
        α = 2.0 * pf[k]
        l = qs[k]
        u = qs[n_q - k + 1]
        disp += (α / 2.0) * (u - l)
        if y < l
            over += (l - y)
        elseif y > u
            under += (y - u)
        end
    end

    denom = K + 0.5
    disp /= denom
    over /= denom
    under /= denom
    wis = disp + over + under

    bias = _scoringutils_quantile_bias(qs, pf, y)

    i25 = findfirst(p -> isapprox(p, 0.25; atol=1e-9), pf)
    i75 = findfirst(p -> isapprox(p, 0.75; atol=1e-9), pf)
    i025 = findfirst(p -> isapprox(p, 0.025; atol=1e-9), pf)
    i975 = findfirst(p -> isapprox(p, 0.975; atol=1e-9), pf)
    cov50 = (i25 !== nothing && i75 !== nothing) ? Float64(qs[i25] <= y <= qs[i75]) : NaN
    cov95 = (i025 !== nothing && i975 !== nothing) ? Float64(qs[i025] <= y <= qs[i975]) : NaN

    return (
        wis=wis,
        overprediction=over,
        underprediction=under,
        dispersion=disp,
        bias=bias,
        ae_median=ae_med,
        cov50=cov50,
        cov95=cov95,
    )
end

# Exact scoringutils::bias_quantile implementation for ordered symmetric quantile grids
function _scoringutils_quantile_bias(qs::AbstractVector{Float64}, probs::AbstractVector{Float64}, y::Float64)
    if all(q -> q == y, qs)
        return 0.0
    end
    med_idx = (length(probs) + 1) ÷ 2
    if qs[med_idx] == y
        lo_p = minimum(probs[i] for i in eachindex(qs) if qs[i] == y)
        hi_p = maximum(probs[i] for i in eachindex(qs) if qs[i] == y)
        if lo_p <= 0.5 <= hi_p
            return 0.0
        end
    end
    if y < qs[1]
        return 1.0
    elseif y > qs[end]
        return -1.0
    elseif y < qs[med_idx]
        idx = findfirst(q -> q >= y, qs)
        p_star = idx === nothing ? 0.0 : probs[idx]
        return 1.0 - 2.0 * p_star
    else
        idx = findlast(q -> q <= y, qs)
        p_star = idx === nothing ? 1.0 : probs[idx]
        return 1.0 - 2.0 * p_star
    end
end

"""
    score_energy(S::AbstractMatrix{<:Real}, obs::AbstractVector{<:Real}) -> Float64

Compute exact `scoringRules::es_sample` empirical multivariate Energy Score from an
`M × D` sample matrix `S` (M joint trajectories over D horizons) and length-`D` observation
vector `obs`:
`ES(S, y) = (1/M) ∑_i ||x_i - y||_2 - (1/(2 M^2)) ∑_{i,j} ||x_i - x_j||_2`.
(Note: uses the `1 / M^2` empirical V-statistic convention matching `scoringRules::es_sample`.)
"""
function score_energy(S::AbstractMatrix{<:Real}, obs::AbstractVector{<:Real})
    Base.require_one_based_indexing(S, obs)
    M, D = size(S)
    M >= 1 || throw(ArgumentError("Sample matrix S must have at least 1 trajectory row."))
    length(obs) == D || throw(DimensionMismatch("Length of obs ($(length(obs))) must match columns of S ($D)."))
    all(isfinite, S) || throw(ArgumentError("Sample matrix S contains non-finite values."))
    all(isfinite, obs) || throw(ArgumentError("Observation vector obs contains non-finite values."))

    term1 = 0.0
    @inbounds for i in 1:M
        s2 = 0.0
        for d in 1:D
            diff = Float64(S[i, d]) - Float64(obs[d])
            s2 += diff * diff
        end
        term1 += sqrt(s2)
    end
    term1 /= M

    term2 = 0.0
    @inbounds for i in 1:(M - 1)
        for j in (i + 1):M
            s2 = 0.0
            for d in 1:D
                diff = Float64(S[i, d]) - Float64(S[j, d])
                s2 += diff * diff
            end
            term2 += sqrt(s2)
        end
    end
    return term1 - term2 / (M * M)
end

"""
    score_presence(samples::AbstractVector{<:Real}, obs::Real; p_floor=0.005)

Compute BDBV Hub binary presence scores (`brier_score`, `log_score`, `prob`, `raw_prob`)
for `I(cases >= 1)`. Setting `p_floor = 0.005` matches the BDBV Hub `evaluate.R` floor
(clipping before both Brier and log scores); set `p_floor = 0.0` for unclipped Brier scoring.
"""
function score_presence(samples::AbstractVector{<:Real}, obs::Real; p_floor::Real=0.005)
    isempty(samples) && throw(ArgumentError("samples must be non-empty."))
    sf = Float64.(samples)
    all(isfinite, sf) || throw(ArgumentError("samples must contain only finite values."))
    y = Float64(obs)
    isfinite(y) || throw(ArgumentError("obs must be finite."))
    pf = Float64(p_floor)
    (isfinite(pf) && 0.0 <= pf < 0.5) || throw(ArgumentError("p_floor must lie in [0, 0.5)."))

    p_raw = mean(v -> v >= 1.0, sf)
    p = pf > 0.0 ? clamp(Float64(p_raw), pf, 1.0 - pf) : Float64(p_raw)
    o = y >= 1.0 ? 1.0 : 0.0
    brier = (p - o)^2
    p_log = clamp(p, max(pf, 1e-12), 1.0 - max(pf, 1e-12))
    logs = o == 1.0 ? -log(p_log) : -log(1.0 - p_log)
    return (brier_score=brier, log_score=logs, prob=p, raw_prob=Float64(p_raw))
end

"""
    score_trend(samples_h, samples_base, obs_h, obs_base; threshold=0.10, p_floor=0.005)

Compute exact BDBV Hub ordinal 3-class trend scores (`rps`, `log_score`) comparing
horizon `h` against baseline week `R - 7` under the `±threshold` relative rule.
"""
function score_trend(
    samples_h::AbstractVector{<:Real},
    samples_base::AbstractVector{<:Real},
    obs_h::Real,
    obs_base::Real;
    threshold::Real=0.10,
    p_floor::Real=0.005,
)
    Base.require_one_based_indexing(samples_h, samples_base)
    M = length(samples_h)
    M >= 1 || throw(ArgumentError("samples_h must be non-empty."))
    length(samples_base) == M || throw(DimensionMismatch("samples_h and samples_base must have equal length."))
    all(isfinite, samples_h) && all(isfinite, samples_base) ||
        throw(ArgumentError("samples_h and samples_base must contain only finite values."))
    ov, ob = Float64(obs_h), Float64(obs_base)
    (isfinite(ov) && isfinite(ob)) || throw(ArgumentError("obs_h and obs_base must be finite."))
    thr = Float64(threshold)
    (isfinite(thr) && thr >= 0.0) || throw(ArgumentError("threshold must be finite and >= 0."))
    pf = Float64(p_floor)
    (isfinite(pf) && 0.0 <= pf < 1.0 / 3.0) || throw(ArgumentError("p_floor must lie in [0, 1/3)."))

    n_dec = 0
    n_inc = 0
    @inbounds for i in 1:M
        v = Float64(samples_h[i])
        b = Float64(samples_base[i])
        if b > 0.0
            if v < (1.0 - thr) * b
                n_dec += 1
            elseif v > (1.0 + thr) * b
                n_inc += 1
            end
        else
            if v > 0.0
                n_inc += 1
            end
        end
    end
    p_dec = n_dec / M
    p_inc = n_inc / M
    p_stab = max(0.0, 1.0 - p_dec - p_inc)

    ps = pf > 0.0 ? [max(p_dec, pf), max(p_stab, pf), max(p_inc, pf)] : [p_dec, p_stab, p_inc]
    ps ./= sum(ps)

    obs_cls = if ob > 0.0
        ov < (1.0 - thr) * ob ? 1 : (ov > (1.0 + thr) * ob ? 3 : 2)
    else
        ov > 0.0 ? 3 : 2
    end

    F1 = ps[1]
    F2 = ps[1] + ps[2]
    O1 = obs_cls <= 1 ? 1.0 : 0.0
    O2 = obs_cls <= 2 ? 1.0 : 0.0
    rps = (F1 - O1)^2 + (F2 - O2)^2
    logs = -log(max(ps[obs_cls], 1e-12))

    return (rps=rps, log_score=logs, probs=ps, obs_class=obs_cls)
end
