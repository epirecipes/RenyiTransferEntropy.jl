# Strictly causal surveillance reporting-delay nowcasting utilities:
# 1. Exact exposure-weighted Mack (1993) chain-ladder MSEP on a reporting-delay triangle
# 2. Regularized empirical-Bayes log-link-ratio chain-ladder heuristic
# 3. Real-time reporting-pipeline throughput calibration heuristic

"""
    mack_chain_ladder(C::AbstractMatrix{<:Union{Missing, Real}}) -> NamedTuple

Exact exposure-weighted **Mack (1993)** distribution-free chain-ladder nowcasting and
mean squared error of prediction (MSEP) from a cumulative reporting-delay triangle `C`
of size `(I, J)` (rows = onset/origin periods `1:I`, columns = development lags `1:J`;
unobserved future cells represented as `NaN` or `missing`).

Model assumptions (Mack 1993, ASTIN Bulletin 23(2):213–225):
- `E[C_{i, k+1} | F_{i,k}] = f_k * C_{i,k}`
- `Var(C_{i, k+1} | F_{i,k}) = σ_k^2 * C_{i,k}`

Estimators:
- Development factors: `f̂_k = (∑_{i ∈ I_k} C_{i,k+1}) / (∑_{i ∈ I_k} C_{i,k})`
- Variance parameters: `σ̂_k^2 = (1 / (n_k - 1)) ∑_{i ∈ I_k} C_{i,k} (C_{i,k+1}/C_{i,k} - f̂_k)^2`
  (with Mack's Eq. 5 tail-variance extrapolation when `n_{J-1} == 1` and `J >= 4`)
- Row-wise MSEP (Theorem 3):
  `MSEP_i = Ĉ_{i,J}^2 ∑_{k=d_i}^{J-1} (σ̂_k^2 / f̂_k^2) * (1 / Ĉ_{i,k} + 1 / S_k)`
  decomposed cleanly into `process_var` (`1 / Ĉ_{i,k}`) and `param_var` (`1 / S_k`),
  where `S_k = ∑_{j ∈ I_k} C_{j,k}`.
- Total reserve MSEP across all incomplete origins (Theorem 11), including cross-row
  shared-factor parameter covariance.
"""
function mack_chain_ladder(C::AbstractMatrix{<:Union{Missing, Real}})
    Base.require_one_based_indexing(C)
    I, J = size(C)
    (I >= 2 && J >= 2) || throw(ArgumentError("Development triangle C must have at least 2 rows and 2 columns (got $(I)x$(J))."))

    Cf = Matrix{Float64}(undef, I, J)
    @inbounds for j in 1:J, i in 1:I
        v = C[i, j]
        if v === missing || !isfinite(Float64(v))
            Cf[i, j] = NaN
        else
            vf = Float64(v)
            vf >= 0.0 || throw(ArgumentError("Triangle entries must be non-negative (got $vf at ($i, $j))."))
            Cf[i, j] = vf
        end
    end

    # Latest observed development column d_i for each origin row
    latest_col = zeros(Int, I)
    for i in 1:I
        last_j = 0
        for j in 1:J
            if isfinite(Cf[i, j])
                last_j = j
            end
        end
        last_j >= 1 || throw(ArgumentError("Origin row $i has no finite observed values."))
        latest_col[i] = last_j
    end

    # 1. Exposure-weighted development factors f̂_k and Mack variance parameters σ̂_k^2
    f_hat = ones(Float64, J - 1)
    S_k = zeros(Float64, J - 1)
    n_k = zeros(Int, J - 1)
    sigma2 = fill(NaN, J - 1)

    for k in 1:(J - 1)
        num = 0.0
        den = 0.0
        obs_i = Int[]
        for i in 1:I
            if isfinite(Cf[i, k]) && Cf[i, k] > 0.0 && isfinite(Cf[i, k + 1])
                num += Cf[i, k + 1]
                den += Cf[i, k]
                push!(obs_i, i)
            end
        end
        den > 0.0 || throw(ArgumentError("Development period $k has zero positive exposure; cannot estimate f_$k."))
        f_hat[k] = num / den
        S_k[k] = den
        n_k[k] = length(obs_i)

        if n_k[k] >= 2
            rss = 0.0
            for i in obs_i
                ratio = Cf[i, k + 1] / Cf[i, k]
                diff = ratio - f_hat[k]
                rss += Cf[i, k] * diff * diff
            end
            sigma2[k] = rss / (n_k[k] - 1)
        end
    end

    # Mack (1993) Eq. 5 extrapolation when final development step has only 1 observed pair;
    # otherwise sigma2[k] stays NaN when unidentified (fewer than 2 observed development pairs).
    if n_k[J - 1] < 2
        if J >= 4 && isfinite(sigma2[J - 2]) && isfinite(sigma2[J - 3]) && sigma2[J - 3] > 0.0
            sigma2[J - 1] = min(
                (sigma2[J - 2]^2) / sigma2[J - 3],
                min(sigma2[J - 3], sigma2[J - 2]),
            )
        end
    end

    # Cumulative multipliers and completeness per development column d = 1..J
    cum_mult = ones(Float64, J)
    for k in (J - 1):-1:1
        cum_mult[k] = cum_mult[k + 1] * f_hat[k]
    end
    completeness = [m > 0.0 ? 1.0 / m : NaN for m in cum_mult]

    # 2. Project full triangle Ĉ_{i,k}
    proj = copy(Cf)
    for i in 1:I
        d = latest_col[i]
        for k in d:(J - 1)
            proj[i, k + 1] = proj[i, k] * f_hat[k]
        end
    end

    ultimate = proj[:, J]
    latest_val = [Cf[i, latest_col[i]] for i in 1:I]
    reserve = ultimate .- latest_val

    # 3. Exact row-wise Mack (1993) MSEP = process_var + param_var (Theorem 3)
    process_var = zeros(Float64, I)
    param_var = zeros(Float64, I)
    msep = zeros(Float64, I)
    for i in 1:I
        d = latest_col[i]
        if d < J && ultimate[i] > 0.0
            p_sum = 0.0
            e_sum = 0.0
            for k in d:(J - 1)
                c_ik = proj[i, k]
                fk = f_hat[k]
                if fk > 0.0 && c_ik > 0.0
                    ratio_var = sigma2[k] / (fk * fk)
                    p_sum += ratio_var / c_ik
                    e_sum += ratio_var / S_k[k]
                end
            end
            u2 = ultimate[i]^2
            process_var[i] = u2 * p_sum
            param_var[i] = u2 * e_sum
            msep[i] = process_var[i] + param_var[i]
        end
    end
    se = sqrt.(msep)
    rel_se = [ultimate[i] > 0.0 ? se[i] / ultimate[i] : NaN for i in 1:I]

    # 4. Exact aggregate reserve MSEP across all incomplete origins (Theorem 11)
    total_reserve = sum(reserve)
    total_msep = sum(msep)
    for i in 1:(I - 1), j in (i + 1):I
        d_cov = max(latest_col[i], latest_col[j])
        if d_cov < J && ultimate[i] > 0.0 && ultimate[j] > 0.0
            cov_sum = 0.0
            for k in d_cov:(J - 1)
                fk = f_hat[k]
                if fk > 0.0
                    cov_sum += (sigma2[k] / (fk * fk)) / S_k[k]
                end
            end
            total_msep += 2.0 * ultimate[i] * ultimate[j] * cov_sum
        end
    end
    total_se = sqrt(max(0.0, total_msep))

    return (
        step_factors = f_hat,
        cumulative_multipliers = cum_mult,
        completeness = completeness,
        sigma2 = sigma2,
        exposure = S_k,
        n_pairs = n_k,
        latest_col = latest_col,
        projected = proj,
        ultimate = ultimate,
        reserve = reserve,
        process_var = process_var,
        param_var = param_var,
        msep = msep,
        se = se,
        rel_se = rel_se,
        total_reserve = total_reserve,
        total_msep = total_msep,
        total_se = total_se,
    )
end

"""
    regularized_chain_ladder(step_num, step_den, step_logs;
                             prior_factors=nothing, prior_weight=15.0,
                             default_step_sd=[0.36, 0.14, 0.07, 0.04],
                             min_factor=1.0, max_factor=Inf,
                             clamp_sd=false) -> NamedTuple

Empirical-Bayes log-link-ratio chain-ladder heuristic for sparse subnational surveillance
vintages where a full development triangle is unavailable. Combines recency-weighted
development ratios with shrinkage toward `prior_factors` and computes cumulative log-SD
`heuristic_log_sd[d] = sqrt(∑_{k=d}^K sd_k^2 * (1 + 1 / max(n_k, 1)))` (including a
finite-sample `1 / n_k` estimation-uncertainty term).

Note: unlike `mack_chain_ladder(C)`, this heuristic does not depend on target exposure
`C_{i,k}` and should not be attributed to Mack (1993).
"""
function regularized_chain_ladder(
    step_num::AbstractVector{<:Real},
    step_den::AbstractVector{<:Real},
    step_logs::AbstractVector{<:AbstractVector{<:Real}};
    prior_factors::Union{Nothing, AbstractVector{<:Real}}=nothing,
    prior_weight::Real=15.0,
    default_step_sd::AbstractVector{<:Real}=[0.36, 0.14, 0.07, 0.04],
    min_factor::Real=1.0,
    max_factor::Real=Inf,
    clamp_sd::Bool=false,
)
    K = length(step_num)
    K >= 1 || throw(ArgumentError("step_num must be non-empty."))
    length(step_den) == K && length(step_logs) == K ||
        throw(DimensionMismatch("step_num, step_den, and step_logs must have equal length."))
    if prior_factors !== nothing && length(prior_factors) != K
        throw(DimensionMismatch("prior_factors must have length $K."))
    end
    isempty(default_step_sd) && throw(ArgumentError("default_step_sd must be non-empty."))
    pw = Float64(prior_weight)
    pw >= 0.0 || throw(ArgumentError("prior_weight must be >= 0."))
    lo_f, hi_f = Float64(min_factor), Float64(max_factor)
    lo_f <= hi_f || throw(ArgumentError("min_factor must be <= max_factor."))

    f_step = ones(Float64, K)
    factor_clamped = falses(K)
    for k in 1:K
        fn = prior_factors === nothing ? 1.0 : clamp(Float64(prior_factors[k]), lo_f, hi_f)
        num = Float64(step_num[k])
        den = Float64(step_den[k])
        raw_f = if prior_factors === nothing
            den > 0.0 ? (num / den) : 1.0
        else
            (den + pw) > 0.0 ? ((num + pw * fn) / (den + pw)) : fn
        end
        clamped_f = clamp(raw_f, lo_f, hi_f)
        factor_clamped[k] = (clamped_f != raw_f)
        f_step[k] = clamped_f
    end

    cum_mult = ones(Float64, K)
    acc = 1.0
    for k in K:-1:1
        acc *= f_step[k]
        cum_mult[k] = acc
    end
    completeness = [m > 0.0 ? 1.0 / m : NaN for m in cum_mult]

    step_sd = Vector{Float64}(undef, K)
    n_obs = zeros(Int, K)
    for k in 1:K
        def_s = k <= length(default_step_sd) ? Float64(default_step_sd[k]) : Float64(default_step_sd[end])
        def_s >= 0.0 || throw(ArgumentError("default_step_sd entries must be >= 0."))
        logs_k = Float64[Float64(v) for v in step_logs[k] if isfinite(Float64(v))]
        n_obs[k] = length(logs_k)
        if n_obs[k] >= 3
            s_emp = std(logs_k)
            w_e = n_obs[k] / (n_obs[k] + 3.0)
            s_val = w_e * s_emp + (1.0 - w_e) * def_s
            step_sd[k] = clamp_sd ? clamp(s_val, 0.6 * def_s, 1.8 * def_s) : s_val
        else
            step_sd[k] = def_s
        end
    end

    heuristic_sd = Vector{Float64}(undef, K)
    v_acc = 0.0
    for k in K:-1:1
        # Include finite-sample 1 / max(n_k, 1) estimation-uncertainty factor
        infl = 1.0 + 1.0 / max(n_obs[k], 1)
        v_acc += (step_sd[k]^2) * infl
        heuristic_sd[k] = sqrt(v_acc)
    end

    return (
        step_factors = f_step,
        cumulative_multipliers = cum_mult,
        completeness = completeness,
        step_sd = step_sd,
        heuristic_log_sd = heuristic_sd,
        factor_clamped = factor_clamped,
    )
end

"""
    throughput_adjust(p_hat, new_reports, baseline_inc; dt_days=7.0, alpha=0.55,
                      ratio_bounds=(0.72, 1.38), p_bounds=(0.12, 0.95)) -> (p_adj, throughput_ratio)

Bounded heuristic calibration of instantaneous reporting completeness `p_hat` using the
reporting-pipeline throughput ratio `r = (new_reports * (7 / dt_days)) / baseline_inc`,
returning `(p_adj = clamp(p_hat * r^alpha, p_bounds...), throughput_ratio = r)`.

Note: callers must ensure `new_reports` and `baseline_inc` are strictly causal as of the
forecast origin; rapid true incidence growth can also raise `r`.
"""
function throughput_adjust(
    p_hat::Real,
    new_reports::Real,
    baseline_inc::Real;
    dt_days::Real=7.0,
    alpha::Real=0.55,
    ratio_bounds::Tuple{Real, Real}=(0.72, 1.38),
    p_bounds::Tuple{Real, Real}=(0.12, 0.95),
)
    pf = Float64(p_hat)
    dt = Float64(dt_days)
    af = Float64(alpha)
    rlo, rhi = Float64(ratio_bounds[1]), Float64(ratio_bounds[2])
    plo, phi = Float64(p_bounds[1]), Float64(p_bounds[2])

    (isfinite(pf) && pf >= 0.0) || throw(ArgumentError("p_hat must be finite and >= 0."))
    (isfinite(dt) && dt > 0.0) || throw(ArgumentError("dt_days must be finite and > 0."))
    isfinite(af) || throw(ArgumentError("alpha must be finite."))
    (0.0 < rlo <= rhi) || throw(ArgumentError("ratio_bounds must satisfy 0 < lo <= hi."))
    (0.0 < plo <= phi <= 1.0) || throw(ArgumentError("p_bounds must lie in (0, 1] with lo <= hi."))

    b = Float64(baseline_inc)
    nr = Float64(new_reports)
    if !isfinite(b) || !isfinite(nr) || b <= 0.0
        return (p_adj=clamp(pf, plo, phi), throughput_ratio=1.0)
    end
    raw_r = (max(0.0, nr) * (7.0 / dt)) / b
    r = clamp(raw_r, rlo, rhi)
    p_adj = clamp(pf * (r^af), plo, phi)
    return (p_adj=p_adj, throughput_ratio=r)
end
