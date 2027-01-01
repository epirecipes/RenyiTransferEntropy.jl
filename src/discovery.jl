# Automated Multivariate Causal Graph Discovery via Arimoto–Rényi PCMCI+
#
# Implements:
#   1. `discover_causal_network`: Order-independent Arimoto–Rényi PCMCI+ (Runge et al. 2019,
#      Science Advances; Runge 2020, UAI) combining:
#      - Stage 1: PC_1 lagged parent discovery (always conditioning on self-history autolags)
#      - Stage 2 / Stage 3:
#        * Lagged-only mode (`include_contemporaneous=false`): Momentary Conditional
#          Independence (MCI) testing on all (i, τ) → j conditioned on target parents
#          P(X^j_t) \ {(i, τ)} union top-`max_conds_px` shifted source parents P(X^i_{t-τ}).
#        * Full PCMCI+ mode (`include_contemporaneous=true`): Joint PC-stable skeleton
#          discovery over BOTH contemporaneous edges {i, j} (conditioned on full lagged
#          parent union P(X^i_t) ∪ P(X^j_t) and lag-0 subsets S_0 ⊆ adj0) AND lagged
#          parents (k, τ) → j (conditioned on MCI lagged parents plus multi-variable lag-0
#          subsets S_0 ⊆ adj0(j)), recording complete separating sets for both families,
#          followed by separating-set-based lagged–contemporaneous & pure contemporaneous
#          collider/mediation orientation on the pc_alpha skeleton and simultaneous-snapshot
#          order-independent Meek R1–R3 closure before final multiplicity reporting.
#      - Supports `:gaussian_copula` (homoscedastic & heteroscedastic order-q Arimoto–Rényi
#        TE with exact finite-SD limits at q < 1, joint cross-stratum Bartlett HAC Wald or
#        partial-F inference), `:knn` (KSG-1 CMI at q=1 with random-tie-broken local C-
#        permutation surrogates & constant short-circuit), and `:discrete` (exact discrete
#        Arimoto–Rényi CMI at any q > 0 with sparse-alphabet remapping & exchangeable-strata
#        validation).
#   2. `simulate_var_network`: Structural VAR / SVAR / nonlinear / heteroscedastic
#      multivariate time-series generator with DAG acyclicity and spectral-radius guards.
#   3. `causal_graph_metrics`: Precision, recall, F1, FDR, and Structural Hamming Distance
#      (SHD, entry-wise `fp + fn` and reversal-1 `shd_rev1`) for 2D summary and 3D lagged graphs.

"""
    CausalDiscoveryResult

Output of `discover_causal_network` (Arimoto–Rényi PCMCI / PCMCI+):
- `names`: node labels of length `M`
- `te`, `te_debiased`, `pvalue`, `pvalue_adj`: `M × M × max_lag` lagged MCI tensors
  (entry `[i, j, τ]` is the directed link `X^i_{t-τ} → X^j_t`; untestable entries have `NaN`)
- `contemp_te`, `contemp_te_debiased`, `contemp_pvalue`, `contemp_pvalue_adj`: `M × M`
  contemporaneous (`τ = 0`) matrices (`NaN` when `include_contemporaneous=false` or untestable)
- `contemp_graph`: `M × M` matrix of `Symbol` edge states at lag 0:
  `:none`, `:directed` (`i → j`), `:undirected` (`i — j`), or `:conflict` (`i ×—× j`)
- `summary_te`, `summary_pvalue`, `summary_pvalue_adj`: `M × M` off-diagonal summary
  matrices (`summary_pvalue` uses Simes combination across candidate lags)
- `best_lag`: `M × M` matrix of optimal lag `τ* ∈ 0:max_lag` (`-1` if no testable link)
- `adjacency`: `M × M` `BitMatrix` of significant directed edges (`i → j`, `i ≠ j`)
- `parents`: `Vector{Vector{Tuple{Int, Int}}}` of `PC_1`-discovered lagged parents `(i, τ)`
  for each target node `j`
- `autolag_te`, `autolag_pvalue`, `autolag_pvalue_adj`: `M × max_lag` self-lag (`i == j`)
  MCI diagnostics (raw and adjusted p-values)
- `q`, `max_lag`, `method`, `alpha`, `pc_alpha`, `adjust`, `adjust_scope`, `summary_mode`,
  `include_contemporaneous`, `n_eff`, `n_tests`, `base`: configuration and provenance metadata
"""
struct CausalDiscoveryResult
    names::Vector{String}
    te::Array{Float64, 3}
    te_debiased::Array{Float64, 3}
    pvalue::Array{Float64, 3}
    pvalue_adj::Array{Float64, 3}
    contemp_te::Matrix{Float64}
    contemp_te_debiased::Matrix{Float64}
    contemp_pvalue::Matrix{Float64}
    contemp_pvalue_adj::Matrix{Float64}
    contemp_graph::Matrix{Symbol}
    summary_te::Matrix{Float64}
    summary_pvalue::Matrix{Float64}
    summary_pvalue_adj::Matrix{Float64}
    best_lag::Matrix{Int}
    adjacency::BitMatrix
    parents::Vector{Vector{Tuple{Int, Int}}}
    autolag_te::Matrix{Float64}
    autolag_pvalue::Matrix{Float64}
    autolag_pvalue_adj::Matrix{Float64}
    q::Float64
    max_lag::Int
    method::Symbol
    alpha::Float64
    pc_alpha::Float64
    adjust::Symbol
    adjust_scope::Symbol
    summary_mode::Symbol
    include_contemporaneous::Bool
    n_eff::Int
    n_tests::Int
    base::Float64
end

function Base.show(io::IO, r::CausalDiscoveryResult)
    M = length(r.names)
    n_dir = count(r.adjacency)
    n_undir = 0
    n_conf = 0
    for i in 1:M, j in (i + 1):M
        if r.contemp_graph[i, j] === :undirected
            n_undir += 1
        elseif r.contemp_graph[i, j] === :conflict
            n_conf += 1
        end
    end
    alg = r.include_contemporaneous ? "PCMCI+" : "PCMCI"
    @printf(io,
            "CausalDiscoveryResult(%s, M=%d, max_lag=%d, method=:%s, q=%.2f, α=%.3g [%s/%s] | %d directed",
            alg, M, r.max_lag, String(r.method), r.q, r.alpha, String(r.adjust), String(r.adjust_scope), n_dir)
    if r.include_contemporaneous
        @printf(io, ", %d undir-lag0", n_undir)
        n_conf > 0 && @printf(io, ", %d conflict", n_conf)
    end
    @printf(io, ", %d CI tests)", r.n_tests)
end

@inline _valid_te(t::Float64) = !isnan(t) && t != -Inf

# Centralized edge-selection helper shared by core summary, GraphsExt, and MakieExt
function _extract_discovery_edges(
    res::CausalDiscoveryResult;
    alpha::Real = res.alpha,
    min_te::Real = -Inf,
    include_contemporaneous::Bool = res.include_contemporaneous,
)
    M = length(res.names)
    af = Float64(alpha)
    (0.0 < af <= 1.0) || throw(ArgumentError("alpha must lie in (0, 1] (got $alpha)."))
    mt = Float64(min_te)
    if include_contemporaneous && res.include_contemporaneous && af > res.alpha + 1e-15
        throw(ArgumentError("Cannot raise alpha ($af) above fitted res.alpha ($(res.alpha)) for contemporaneous edges; re-run discover_causal_network with a larger alpha."))
    end

    adj = falses(M, M)
    W = zeros(Float64, M, M)
    best_lag = fill(-1, M, M)
    p_adj = fill(NaN, M, M)

    for i in 1:M, j in 1:M
        i == j && continue
        cand = collect(1:res.max_lag)
        if include_contemporaneous && res.include_contemporaneous && res.contemp_graph[i, j] === :directed
            pushfirst!(cand, 0)
        end

        sig_lags = Int[]
        for lag in cand
            pa = lag == 0 ? res.contemp_pvalue_adj[i, j] : res.pvalue_adj[i, j, lag]
            w  = lag == 0 ? res.contemp_te_debiased[i, j] : res.te_debiased[i, j, lag]
            if isfinite(pa) && pa <= af && _valid_te(w) && w > mt
                push!(sig_lags, lag)
            end
        end

        pool = isempty(sig_lags) ? cand : sig_lags
        chosen = -1
        best_sc = -Inf
        for lag in pool
            pa = lag == 0 ? res.contemp_pvalue_adj[i, j] : res.pvalue_adj[i, j, lag]
            w  = lag == 0 ? res.contemp_te_debiased[i, j] : res.te_debiased[i, j, lag]
            sc = if res.summary_mode === :max_te
                _valid_te(w) ? w : -Inf
            else
                isfinite(pa) ? -pa : -Inf
            end
            if chosen < 0 || sc > best_sc
                best_sc = sc
                chosen = lag
            end
        end

        if chosen >= 0
            best_lag[i, j] = chosen
            w = chosen == 0 ? res.contemp_te_debiased[i, j] : res.te_debiased[i, j, chosen]
            pa = chosen == 0 ? res.contemp_pvalue_adj[i, j] : res.pvalue_adj[i, j, chosen]
            p_adj[i, j] = pa
            if !isempty(sig_lags)
                adj[i, j] = true
                W[i, j] = w
            end
        end
    end

    undir = Tuple{Int, Int}[]
    conflicts = Tuple{Int, Int}[]
    if include_contemporaneous && res.include_contemporaneous
        for i in 1:M, j in (i + 1):M
            pa = res.contemp_pvalue_adj[i, j]
            w  = res.contemp_te_debiased[i, j]
            ok = isfinite(pa) && pa <= af && _valid_te(w) && w > mt
            ok || continue
            if res.contemp_graph[i, j] === :undirected
                push!(undir, (i, j))
            elseif res.contemp_graph[i, j] === :conflict
                push!(conflicts, (i, j))
            end
        end
    end

    return (
        adjacency = adj,
        weights = W,
        best_lag = best_lag,
        pvalues_adj = p_adj,
        undirected_pairs = undir,
        conflict_pairs = conflicts,
    )
end

# -------------------------------------------------------------------------
# Internal Helpers: Panel Alignment, Combinations, & Conditional Independence Tests
# -------------------------------------------------------------------------

# Generate up to `max_comb` subsets of size `p` from `items` in lexicographic order
function _ordered_subsets(items::Vector{T}, p::Int, max_comb::Int) where {T}
    n = length(items)
    out = Vector{Vector{T}}()
    if p == 0
        push!(out, T[])
        return out
    end
    (p < 0 || p > n || max_comb <= 0) && return out
    idx = collect(1:p)
    while true
        push!(out, [items[k] for k in idx])
        length(out) >= max_comb && break
        k = p
        while k >= 1 && idx[k] == n - p + k
            k -= 1
        end
        k < 1 && break
        idx[k] += 1
        for j in (k + 1):p
            idx[j] = idx[j - 1] + 1
        end
    end
    return out
end

# Simes combined p-value across finite candidate lags for an ordered pair (i, j)
function _simes_combine(pvals::Vector{Float64})
    ps = sort([p for p in pvals if isfinite(p)])
    m = length(ps)
    m == 0 && return NaN
    best = 1.0
    @inbounds for k in 1:m
        v = (m / k) * ps[k]
        v < best && (best = v)
    end
    return min(1.0, best)
end

# Extract aligned (y, x, C, times, any_dropped) for testing X^src_i_{t - src_lag} -> X^tgt_j_t | conds
function _extract_panel_ci_arrays(
    X::Matrix{Float64},
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    conds::Vector{Tuple{Int, Int}},
)
    N = size(X, 1)
    max_l = src_lag
    @inbounds for (_, lag) in conds
        lag > max_l && (max_l = lag)
    end
    t_start = 1 + max_l
    t_start > N && return (Float64[], Float64[], Matrix{Float64}(undef, 0, length(conds)), Int[], false)

    dc = length(conds)
    valid_t = Int[]
    n_span = N - t_start + 1
    sizehint!(valid_t, n_span)
    @inbounds for t in t_start:N
        ok = isfinite(X[t, tgt_j]) && isfinite(X[t - src_lag, src_i])
        if ok
            for c in 1:dc
                node, lag = conds[c]
                if !isfinite(X[t - lag, node])
                    ok = false
                    break
                end
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    any_dropped = (neff < n_span)
    y = Vector{Float64}(undef, neff)
    x = Vector{Float64}(undef, neff)
    C = Matrix{Float64}(undef, neff, dc)
    @inbounds for (r, t) in enumerate(valid_t)
        y[r] = X[t, tgt_j]
        x[r] = X[t - src_lag, src_i]
        for c in 1:dc
            node, lag = conds[c]
            C[r, c] = X[t - lag, node]
        end
    end
    return y, x, C, valid_t, any_dropped
end

# Extract aligned integer codes for discrete Arimoto–Rényi CMI test
function _extract_panel_discrete_arrays(
    S_codes::Matrix{Int},
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    conds::Vector{Tuple{Int, Int}},
)
    N = size(S_codes, 1)
    max_l = src_lag
    @inbounds for (_, lag) in conds
        lag > max_l && (max_l = lag)
    end
    t_start = 1 + max_l
    t_start > N && return (Int[], Int[], Int[])

    dc = length(conds)
    valid_t = Int[]
    sizehint!(valid_t, N - t_start + 1)
    @inbounds for t in t_start:N
        ok = (S_codes[t, tgt_j] > 0) && (S_codes[t - src_lag, src_i] > 0)
        if ok
            for c in 1:dc
                node, lag = conds[c]
                if S_codes[t - lag, node] <= 0
                    ok = false
                    break
                end
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    y = Vector{Int}(undef, neff)
    x = Vector{Int}(undef, neff)
    c_code = Vector{Int}(undef, neff)
    if dc == 0
        @inbounds for (r, t) in enumerate(valid_t)
            y[r] = S_codes[t, tgt_j]
            x[r] = S_codes[t - src_lag, src_i]
            c_code[r] = 1
        end
        return y, x, c_code
    end

    cmap = Dict{Vector{Int}, Int}()
    buf = Vector{Int}(undef, dc)
    next_id = 0
    @inbounds for (r, t) in enumerate(valid_t)
        y[r] = S_codes[t, tgt_j]
        x[r] = S_codes[t - src_lag, src_i]
        for c in 1:dc
            node, lag = conds[c]
            buf[c] = S_codes[t - lag, node]
        end
        id = get(cmap, buf, 0)
        if id == 0
            next_id += 1
            cmap[copy(buf)] = next_id
            id = next_id
        end
        c_code[r] = id
    end
    return y, x, c_code
end

# Exact discrete Arimoto–Rényi conditional MI with sparse-alphabet contiguous remapping
function _discrete_arimoto_cmi(y::Vector{Int}, x::Vector{Int}, c_code::Vector{Int},
                               q::Float64, base::Float64)
    n = length(y)
    n < 4 && return NaN
    # Remap observed y states to 1..ny (avoids huge allocations for sparse PreEncoded labels)
    ymap = Dict{Int, Int}()
    y_rel = Vector{Int}(undef, n)
    ny = 0
    @inbounds for i in 1:n
        yi = y[i]
        id = get(ymap, yi, 0)
        if id == 0
            ny += 1
            ymap[yi] = ny
            id = ny
        end
        y_rel[i] = id
    end
    ny <= 1 && return 0.0

    c_counts = Dict{Int, Vector{Float64}}()
    cx_counts = Dict{Tuple{Int, Int}, Vector{Float64}}()
    @inbounds for i in 1:n
        ci = c_code[i]; xi = x[i]; yi = y_rel[i]
        vc = get!(c_counts, ci) do; zeros(Float64, ny); end
        vc[yi] += 1.0
        vcx = get!(cx_counts, (ci, xi)) do; zeros(Float64, ny); end
        vcx[yi] += 1.0
    end

    function _cond_h(d::Dict)
        nr = length(d)
        pmf = Matrix{Float64}(undef, nr, ny)
        w = Vector{Float64}(undef, nr)
        row = 1
        for (_, v) in d
            s = sum(v)
            w[row] = s
            @inbounds for k in 1:ny
                pmf[row, k] = v[k] / s
            end
            row += 1
        end
        return arimoto_conditional_entropy(pmf, q; weights = w, base = base)
    end

    h_y_c = _cond_h(c_counts)
    h_y_cx = _cond_h(cx_counts)
    return max(0.0, h_y_c - h_y_cx)
end

# Stratified conditional permutation test for discrete Arimoto–Rényi CMI with exchangeable-strata check
function _discrete_arimoto_cmi_test(
    y::Vector{Int},
    x::Vector{Int},
    c_code::Vector{Int},
    q::Float64,
    base::Float64,
    n_surr::Int,
    rng::AbstractRNG;
    unconditional_shift::Bool = false,
)
    n = length(y)
    n < 10 && return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
    te_obs = _discrete_arimoto_cmi(y, x, c_code, q, base)
    isfinite(te_obs) || return (te = NaN, te_deb = NaN, pval = NaN, testable = false)

    # Constant x or y -> exact 0 independence
    if maximum(x) == minimum(x) || maximum(y) == minimum(y)
        return (te = 0.0, te_deb = 0.0, pval = 1.0, testable = true)
    end

    strata = Dict{Int, Vector{Int}}()
    @inbounds for i in 1:n
        push!(get!(strata, c_code[i], Int[]), i)
    end
    strata_vecs = collect(values(strata))

    # Count observations in non-degenerate strata where x actually varies (exchangeable mass)
    n_exch = 0
    for idxs in strata_vecs
        m = length(idxs)
        m < 2 && continue
        x0 = x[idxs[1]]
        varies = false
        @inbounds for k in 2:m
            if x[idxs[k]] != x0
                varies = true
                break
            end
        end
        varies && (n_exch += m)
    end
    # If fewer than 10 observations (or < 10% of sample) lie in exchangeable strata,
    # the discrete conditional permutation test has no resolution -> mark untestable!
    if n_exch < max(10, floor(Int, 0.10 * n))
        return (te = te_obs, te_deb = NaN, pval = NaN, testable = false)
    end

    x_perm = copy(x)
    ge = 0
    s_acc = 0.0
    n_ok = 0
    min_shift = max(1, min(5, n ÷ 4))
    for _ in 1:n_surr
        if unconditional_shift && length(strata_vecs) == 1
            sh = rand(rng, min_shift:(n - min_shift))
            @inbounds for i in 1:n
                j = i + sh
                j > n && (j -= n)
                x_perm[i] = x[j]
            end
        else
            for idxs in strata_vecs
                m = length(idxs)
                if m == 1
                    x_perm[idxs[1]] = x[idxs[1]]
                else
                    perm = randperm(rng, m)
                    @inbounds for k in 1:m
                        x_perm[idxs[k]] = x[idxs[perm[k]]]
                    end
                end
            end
        end
        ts = _discrete_arimoto_cmi(y, x_perm, c_code, q, base)
        if isfinite(ts)
            s_acc += ts
            n_ok += 1
            ts >= te_obs - 1e-12 && (ge += 1)
        end
    end
    n_ok == 0 && return (te = te_obs, te_deb = NaN, pval = NaN, testable = false)
    s_mean = s_acc / n_ok
    pval = (1 + ge) / (1 + n_ok)
    return (te = te_obs, te_deb = te_obs - s_mean, pval = pval, testable = true)
end

# Fast Gaussian-copula CI test operating on pre-normal-scored complete columns (re-ranking
# locally only when the aligned test slice actually drops missing rows).
function _gcop_panel_ci_test(
    X_raw::Matrix{Float64},
    U_cols::Vector{Vector{Float64}},
    col_has_nan::BitVector,
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    conds::Vector{Tuple{Int, Int}},
    q::Float64,
    base::Float64;
    heteroscedastic_strata::Int = 0,
    use_hac::Union{Symbol, Bool} = :auto,
)
    # Check whether ANY variable involved in this specific test has missing values
    involved_nan = col_has_nan[src_i] || col_has_nan[tgt_j]
    if !involved_nan
        @inbounds for (node, _) in conds
            if col_has_nan[node]
                involved_nan = true
                break
            end
        end
    end

    N = size(X_raw, 1)
    dc = length(conds)
    max_l = src_lag
    @inbounds for (_, lag) in conds
        lag > max_l && (max_l = lag)
    end
    t_start = 1 + max_l
    t_start > N && return (te = NaN, te_deb = NaN, pval = NaN, testable = false)

    if !involved_nan
        neff = N - t_start + 1
        neff <= dc + 4 && return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
        uy = U_cols[tgt_j][t_start:N]
        ux_col = U_cols[src_i][(t_start - src_lag):(N - src_lag)]
        uX = reshape(ux_col, neff, 1)
        uC = Matrix{Float64}(undef, neff, dc)
        @inbounds for c in 1:dc
            node, lag = conds[c]
            ucol = U_cols[node]
            for r in 1:neff
                uC[r, c] = ucol[t_start + r - 1 - lag]
            end
        end
        times = collect(t_start:N)
    else
        y, x, C, times, _ = _extract_panel_ci_arrays(X_raw, src_i, src_lag, tgt_j, conds)
        neff = length(y)
        neff <= dc + 4 && return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
        uy = maximum(y) == minimum(y) ? zeros(Float64, neff) : rank_normal_scores(y)
        ux_col = maximum(x) == minimum(x) ? zeros(Float64, neff) : rank_normal_scores(x)
        uX = reshape(ux_col, neff, 1)
        uC = dc > 0 ? _col_rank_normal(C) : C
    end

    n = length(uy)
    inv_lb = 1.0 / log(base)
    L_hac = floor(Int, 4.0 * (n / 100.0)^(2.0 / 9.0))
    # Consistent calibration across all lags: in MCI, the target is always 1-step-ahead
    # regardless of src_lag, so `:auto` uses partial-F whenever conditioned (dc >= 1, homoscedastic)
    # and F-scaled Bartlett HAC for unconditional tests (dc == 0) or heteroscedastic strata.
    do_hac = if use_hac === true
        true
    elseif use_hac === false
        false
    else
        (dc == 0) || (heteroscedastic_strata >= 2)
    end

    if heteroscedastic_strata <= 1 || dc == 0
        fit = _nested_fwl_fit(uy, uC, uX)
        tol = 1e-13 * max(1.0, fit.y_ss)
        if fit.df1 == 0 || fit.df_ful <= 1 || fit.rss_red <= tol
            return (te = 0.0, te_deb = 0.0, pval = 1.0, testable = true)
        end
        if fit.rss_ful <= tol
            return (te = Inf, te_deb = Inf, pval = 0.0, testable = true)
        end
        te = max(0.0, 0.5 * log(fit.rss_red / fit.rss_ful) * inv_lb)
        bias = 0.5 * inv_lb * (_digamma_pure(0.5 * fit.df_red) - _digamma_pure(0.5 * fit.df_ful))
        te_deb = te - bias
        df1 = Float64(fit.df1); df2 = Float64(fit.df_ful)
        pval = if do_hac
            W = _fwl_hac_wald_stat(fit.Qd, fit.gamma, fit.res_ful, times, L_hac)
            # Finite-sample F-scaled HAC inference (df2 / n scaling compared against F(df1, df2))
            f_hac = max(0.0, (W / df1) * (df2 / n))
            x_beta = df2 / (df2 + df1 * f_hac)
            _betainc_reg_pure(0.5 * df2, 0.5 * df1, x_beta)
        else
            f_stat = ((fit.rss_red - fit.rss_ful) / df1) / (fit.rss_ful / df2)
            x_beta = df2 / (df2 + df1 * max(0.0, f_stat))
            _betainc_reg_pure(0.5 * df2, 0.5 * df1, x_beta)
        end
        return (te = te, te_deb = te_deb, pval = pval, testable = true)
    else
        # Stratify on target's smallest self-lag in conds (if present), else first column of C
        strat_col = 1
        best_self_lag = typemax(Int)
        for (idx, (node, lag)) in enumerate(conds)
            if node == tgt_j && lag >= 1 && lag < best_self_lag
                best_self_lag = lag
                strat_col = idx
            end
        end
        S = heteroscedastic_strata
        c1 = uC[:, strat_col]
        qs_cut = [quantile(c1, s / S) for s in 1:(S - 1)]
        a = (1.0 - q) / q

        Lr_raw = Vector{Float64}(undef, S)
        Lf_raw = Vector{Float64}(undef, S)
        Lr_deb = Vector{Float64}(undef, S)
        Lf_deb = Vector{Float64}(undef, S)
        ws = Vector{Float64}(undef, S)
        # Joint cross-stratum score blocks over the full timeline `times`
        stratum_fits = Vector{Any}(undef, S)
        stratum_idxs = Vector{Vector{Int}}(undef, S)
        any_perfect = false

        for s in 1:S
            lo = s == 1 ? -Inf : qs_cut[s - 1]
            hi = s == S ? Inf : qs_cut[s]
            idx = findall(v -> (s == 1 ? v <= hi : (s == S ? v > lo : (v > lo && v <= hi))), c1)
            ns = length(idx)
            if ns <= dc + 3
                return _gcop_panel_ci_test(
                    X_raw, U_cols, col_has_nan, src_i, src_lag, tgt_j, conds, q, base;
                    heteroscedastic_strata = 0, use_hac = use_hac,
                )
            end
            fit_s = _nested_fwl_fit(uy[idx], uC[idx, :], uX[idx, :])
            if fit_s.df_ful <= 1
                return _gcop_panel_ci_test(
                    X_raw, U_cols, col_has_nan, src_i, src_lag, tgt_j, conds, q, base;
                    heteroscedastic_strata = 0, use_hac = use_hac,
                )
            end
            stratum_fits[s] = fit_s
            stratum_idxs[s] = idx
            tol_s = 1e-13 * max(1.0, fit_s.y_ss)
            ws[s] = Float64(ns)

            if fit_s.df1 == 0 || fit_s.rss_red <= tol_s
                if fit_s.rss_red <= tol_s
                    Lr_raw[s] = -Inf; Lf_raw[s] = -Inf
                    Lr_deb[s] = -Inf; Lf_deb[s] = -Inf
                else
                    sd_r = sqrt(fit_s.rss_red / ns)
                    Lr_raw[s] = log(sd_r); Lf_raw[s] = log(sd_r)
                    sd_rd = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
                    Lr_deb[s] = sd_rd; Lf_deb[s] = sd_rd
                end
            elseif fit_s.rss_ful <= tol_s
                # Exact zero residual variance in stratum s (finite T_q for 0 < q < 1 if other strata > 0!)
                any_perfect = true
                Lr_raw[s] = 0.5 * log(fit_s.rss_red / ns)
                Lf_raw[s] = -Inf
                Lr_deb[s] = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
                Lf_deb[s] = -Inf
            else
                Lr_raw[s] = 0.5 * log(fit_s.rss_red / ns)
                Lf_raw[s] = 0.5 * log(fit_s.rss_ful / ns)
                Lr_deb[s] = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
                Lf_deb[s] = 0.5 * log(fit_s.rss_ful / fit_s.df_ful) -
                            _gaussian_sd_log_bias_offset(Float64(fit_s.df_ful), a)
            end
        end

        ws ./= sum(ws)
        te_raw = _weighted_arimoto_sd_contrast(Lr_raw, Lf_raw, ws, a, inv_lb; clamp_zero = true)
        te_deb = _weighted_arimoto_sd_contrast(Lr_deb, Lf_deb, ws, a, inv_lb; clamp_zero = false)

        if any_perfect
            return (te = te_raw, te_deb = te_deb, pval = 0.0, testable = true)
        end

        # Assemble joint multi-stratum score matrix across the full timeline `times`
        # so Bartlett HAC captures ALL cross-stratum temporal covariances!
        df_tot = sum(f.df1 for f in stratum_fits)
        if df_tot == 0
            return (te = te_raw, te_deb = te_deb, pval = 1.0, testable = true)
        end

        df_ful_tot = sum(f.df_ful for f in stratum_fits)
        pval = if do_hac
            U_joint = zeros(Float64, n, df_tot)
            gamma_joint = Vector{Float64}(undef, df_tot)
            col_off = 0
            for s in 1:S
                fs = stratum_fits[s]
                ds = fs.df1
                ds == 0 && continue
                idx = stratum_idxs[s]
                @inbounds for (local_r, global_r) in enumerate(idx)
                    r_val = fs.res_ful[local_r]
                    for k in 1:ds
                        U_joint[global_r, col_off + k] = fs.Qd[local_r, k] * r_val
                    end
                end
                gamma_joint[(col_off + 1):(col_off + ds)] .= fs.gamma
                col_off += ds
            end
            W = _score_matrix_hac_wald_stat(U_joint, gamma_joint, times, L_hac)
            df1_f = Float64(df_tot); df2_f = Float64(max(1, df_ful_tot))
            f_hac = max(0.0, (W / df1_f) * (df2_f / n))
            x_beta = df2_f / (df2_f + df1_f * f_hac)
            _betainc_reg_pure(0.5 * df2_f, 0.5 * df1_f, x_beta)
        else
            # Respect use_hac = false: classical per-stratum Wald sum -> F(df_tot, df_ful_tot)
            W_class = 0.0
            for s in 1:S
                fs = stratum_fits[s]
                fs.df1 == 0 && continue
                sig2 = fs.rss_ful / fs.df_ful
                if sig2 > 0.0
                    W_class += sum(abs2, fs.gamma) / sig2
                end
            end
            df1_f = Float64(df_tot); df2_f = Float64(max(1, df_ful_tot))
            f_stat = max(0.0, W_class / df1_f)
            x_beta = df2_f / (df2_f + df1_f * f_stat)
            _betainc_reg_pure(0.5 * df2_f, 0.5 * df1_f, x_beta)
        end
        return (te = te_raw, te_deb = te_deb, pval = pval, testable = true)
    end
end

# KSG-1 nonlinear CI test on panel arrays (q = 1) with constant short-circuit,
# random tie-breaking, and nearest-unused-neighbor Runge (2018) local permutation.
function _knn_panel_ci_test(
    X_raw::Matrix{Float64},
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    conds::Vector{Tuple{Int, Int}},
    k_nn::Int,
    k_perm::Int,
    n_surr::Int,
    base::Float64,
    rng::AbstractRNG,
)
    y, x, C, _, _ = _extract_panel_ci_arrays(X_raw, src_i, src_lag, tgt_j, conds)
    n = length(y)
    dc = size(C, 2)
    n <= max(k_nn + 4, 15) && return (te = NaN, te_deb = NaN, pval = NaN, testable = false)

    # Short-circuit constant source or target (eliminates rank-grid positive-radius tie artifact)
    if maximum(x) == minimum(x) || maximum(y) == minimum(y)
        return (te = 0.0, te_deb = 0.0, pval = 1.0, testable = true)
    end

    uY = _col_rank_uniform(reshape(y, n, 1))
    uX = _col_rank_uniform(reshape(x, n, 1))
    uC = dc == 0 ? Matrix{Float64}(undef, n, 0) : _col_rank_uniform(C)

    te_obs = _knn_ksg_from_scaled(uY, uC, uX, k_nn, base)
    isfinite(te_obs) || return (te = NaN, te_deb = NaN, pval = NaN, testable = false)

    ge = 0
    s_acc = 0.0
    n_ok = 0
    uX_surr = Matrix{Float64}(undef, n, 1)
    if dc == 0
        min_shift = max(1, min(5, n ÷ 4))
        for _ in 1:n_surr
            sh = rand(rng, min_shift:(n - min_shift))
            @inbounds for r in 1:n
                j = r + sh
                j > n && (j -= n)
                uX_surr[r, 1] = uX[j, 1]
            end
            ts = _knn_ksg_from_scaled(uY, uC, uX_surr, k_nn, base)
            if isfinite(ts)
                s_acc += ts; n_ok += 1
                ts >= te_obs - 1e-12 && (ge += 1)
            end
        end
    else
        # Precompute C-distance matrix & random-tie-broken k_perm neighbor table once
        kp = min(max(2, k_perm), n - 1)
        nbrs = Matrix{Int}(undef, n, kp)
        dmat = Matrix{Float64}(undef, n, n)
        idx_buf = collect(1:n)
        tb = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            dmat[i, i] = Inf
            for j in (i + 1):n
                m = 0.0
                for a in 1:dc
                    d = abs(uC[i, a] - uC[j, a])
                    d > m && (m = d)
                end
                dmat[i, j] = m
                dmat[j, i] = m
            end
        end
        for i in 1:n
            rand!(rng, tb)
            @inbounds for j in 1:n; idx_buf[j] = j; end
            partialsort!(idx_buf, 1:kp; by = j -> (dmat[i, j], tb[j]))
            @inbounds for r in 1:kp
                nbrs[i, r] = idx_buf[r]
            end
        end

        used = falses(n)
        order = collect(1:n)
        perm = Vector{Int}(undef, n)
        for _ in 1:n_surr
            fill!(used, false)
            shuffle!(rng, order)
            @inbounds for i in order
                chosen = 0
                r0 = rand(rng, 1:kp)
                for offset in 0:(kp - 1)
                    cand = nbrs[i, ((r0 + offset - 1) % kp) + 1]
                    if !used[cand]
                        chosen = cand
                        break
                    end
                end
                if chosen == 0
                    # Nearest unused neighbor fallback (true bijection, matching src/continuous.jl)
                    best_d = Inf
                    for j in 1:n
                        if !used[j]
                            dj = j == i ? 0.0 : dmat[i, j]
                            if dj < best_d
                                best_d = dj
                                chosen = j
                            end
                        end
                    end
                    chosen == 0 && (chosen = i)
                end
                used[chosen] = true
                perm[i] = chosen
            end
            @inbounds for r in 1:n
                uX_surr[r, 1] = uX[perm[r], 1]
            end
            ts = _knn_ksg_from_scaled(uY, uC, uX_surr, k_nn, base)
            if isfinite(ts)
                s_acc += ts; n_ok += 1
                ts >= te_obs - 1e-12 && (ge += 1)
            end
        end
    end
    n_ok == 0 && return (te = te_obs, te_deb = NaN, pval = NaN, testable = false)
    s_mean = s_acc / n_ok
    pval = (1 + ge) / (1 + n_ok)
    return (te = te_obs, te_deb = te_obs - s_mean, pval = pval, testable = true)
end

# Unified CI dispatcher (returns (te, te_deb, pval, testable) with exact symmetry when symmetric=true)
function _pcmci_ci_dispatch(
    X_raw::Matrix{Float64},
    U_cols::Vector{Vector{Float64}},
    col_has_nan::BitVector,
    S_codes::Matrix{Int},
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    conds::Vector{Tuple{Int, Int}},
    method::Symbol,
    q::Float64,
    base::Float64,
    heteroscedastic_strata::Int,
    use_hac::Union{Symbol, Bool},
    k_nn::Int,
    k_perm::Int,
    n_surr::Int,
    rng::AbstractRNG;
    symmetric::Bool = false,
)
    function _sym_merge(r1, r2)
        if !r1.testable && !r2.testable
            return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
        elseif !r1.testable
            return r2
        elseif !r2.testable
            return r1
        end
        return (
            te = 0.5 * (r1.te + r2.te),
            te_deb = 0.5 * (r1.te_deb + r2.te_deb),
            pval = max(r1.pval, r2.pval),
            testable = true,
        )
    end

    if method === :gaussian_copula
        r1 = _gcop_panel_ci_test(
            X_raw, U_cols, col_has_nan, src_i, src_lag, tgt_j, conds, q, base;
            heteroscedastic_strata = heteroscedastic_strata, use_hac = use_hac,
        )
        # Symmetrize whenever symmetric=true and HAC or heteroscedastic strata could break exact i<->j symmetry
        need_sym = symmetric && (heteroscedastic_strata >= 2 || use_hac === true || (use_hac === :auto && isempty(conds)))
        if !need_sym
            return r1
        end
        r2 = _gcop_panel_ci_test(
            X_raw, U_cols, col_has_nan, tgt_j, src_lag, src_i, conds, q, base;
            heteroscedastic_strata = heteroscedastic_strata, use_hac = use_hac,
        )
        return _sym_merge(r1, r2)
    elseif method === :knn
        r1 = _knn_panel_ci_test(
            X_raw, src_i, src_lag, tgt_j, conds, k_nn, k_perm, n_surr, base, rng,
        )
        if !symmetric
            return r1
        end
        r2 = _knn_panel_ci_test(
            X_raw, tgt_j, src_lag, src_i, conds, k_nn, k_perm, n_surr, base, rng,
        )
        return _sym_merge(r1, r2)
    else # :discrete
        y, x, c_code = _extract_panel_discrete_arrays(S_codes, src_i, src_lag, tgt_j, conds)
        r1 = _discrete_arimoto_cmi_test(
            y, x, c_code, q, base, n_surr, rng; unconditional_shift = isempty(conds),
        )
        if !symmetric
            return r1
        end
        r2 = _discrete_arimoto_cmi_test(
            x, y, c_code, q, base, n_surr, rng; unconditional_shift = isempty(conds),
        )
        return _sym_merge(r1, r2)
    end
end

# -------------------------------------------------------------------------
# 1. Automated Multivariate Causal Graph Discovery (Arimoto–Rényi PCMCI / PCMCI+)
# -------------------------------------------------------------------------
"""
    discover_causal_network(X::AbstractMatrix;
                            names=nothing,
                            max_lag::Int=2,
                            q::Real=1.0,
                            method::Symbol=:gaussian_copula,
                            alpha::Real=0.05,
                            pc_alpha::Real=0.10,
                            adjust::Symbol=:bh,
                            adjust_scope::Symbol=:joint,
                            max_conds_dim::Int=3,
                            max_conds_px::Int=3,
                            max_combinations::Int=1,
                            max_combinations_contemp::Int=typemax(Int),
                            include_contemporaneous::Bool=false,
                            collider_rule::Symbol=:conservative,
                            include_autolags::Bool=true,
                            heteroscedastic_strata::Int=0,
                            use_hac::Union{Symbol, Bool}=:auto,
                            k_nn::Int=5,
                            k_perm::Int=5,
                            n_surr::Int=99,
                            encoder::AbstractEncoder=QuantileBins(3),
                            summary_mode::Symbol=:max_te,
                            warn_resolution::Bool=true,
                            base::Real=2.0,
                            rng::AbstractRNG=MersenneTwister(42)) -> CausalDiscoveryResult

Automated multivariate causal graph discovery for `N × M` time-series panels using
**Arimoto–Rényi PCMCI / PCMCI+** (Runge et al. 2019; Runge 2020):

1. **Stage 1 (`PC_1` lagged parent selection):** For each target `j ∈ 1:M`, iteratively prunes
   spurious lagged predictors `(i, τ)` (`1 ≤ τ ≤ max_lag`) by conditioning on the strongest
   `p = 0, 1, …, max_conds_dim` other candidate parents (`pc_alpha` threshold). Self-history
   autolags are always included during conditioning so `include_autolags=false` suppresses
   only self-lag reporting without compromising transfer-entropy conditioning.
2. **Stage 2 / Stage 3:**
   - When `include_contemporaneous=false` (**PCMCI**): Evaluates Momentary Conditional
     Independence (MCI) on every `(i, τ) → j` conditioned on target parents
     `P(X^j_t) \\ {(i, τ)}` union the top `max_conds_px` time-shifted source parents
     `P_{p_X}(X^i_{t-τ})`.
   - When `include_contemporaneous=true` (**PCMCI+**): Runs a joint PC-stable skeleton search
     over BOTH contemporaneous pairs `{i, j}` (conditioned on the full lagged parent union
     `P(X^i_t) ∪ P(X^j_t)` and contemporaneous subsets `S_0 ⊆ adj0`) AND lagged candidates
     `(k, τ) → j` (conditioned on MCI lagged parents plus multi-node contemporaneous subsets
     `S_0 ⊆ adj0(j)`), recording complete separating sets for both families. Performs
     separating-set-based lagged–contemporaneous and pure contemporaneous collider/mediation
     orientation on the `pc_alpha` skeleton plus simultaneous-snapshot order-independent Meek
     R1–R3 closure prior to final multiplicity filtering.
3. **Stage 4 (Multiplicity & Summary Graph):** Applies `adjust` (`:bh`, `:by`, `:holm`, or
   `:none`) over `adjust_scope` (`:joint` pools cross-variable lagged links and lag-0 pairs
   into one FDR family; `:separate` adjusts them separately), computes Simes pair-level
   `summary_pvalue`, and builds `M × M` summary matrices consistent with `GraphsExt`,
   `MakieExt`, and `TablesExt`.
"""
function discover_causal_network(
    X::AbstractMatrix;
    names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    max_lag::Int = 2,
    q::Real = 1.0,
    method::Symbol = :gaussian_copula,
    alpha::Real = 0.05,
    pc_alpha::Real = 0.10,
    adjust::Symbol = :bh,
    adjust_scope::Symbol = :joint,
    max_conds_dim::Int = 3,
    max_conds_px::Int = 3,
    max_combinations::Int = 1,
    max_combinations_contemp::Int = typemax(Int),
    include_contemporaneous::Bool = false,
    collider_rule::Symbol = :conservative,
    include_autolags::Bool = true,
    heteroscedastic_strata::Int = 0,
    use_hac::Union{Symbol, Bool} = :auto,
    k_nn::Int = 5,
    k_perm::Int = 5,
    n_surr::Int = 99,
    encoder::AbstractEncoder = QuantileBins(3),
    summary_mode::Symbol = :max_te,
    warn_resolution::Bool = true,
    base::Real = 2.0,
    rng::AbstractRNG = MersenneTwister(42),
)
    Base.require_one_based_indexing(X)
    N, M = size(X)
    M >= 2 || throw(ArgumentError("X must have at least 2 columns/variables (got M=$M)."))
    max_lag >= 1 || throw(ArgumentError("max_lag must be >= 1 (got $max_lag)."))
    N > 2 * max_lag + 8 || throw(ArgumentError("Time series length N=$N is too short for max_lag=$max_lag."))
    qf = Float64(q)
    bf = Float64(base)
    af = Float64(alpha)
    pcaf = Float64(pc_alpha)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    (0.0 < af <= 1.0) || throw(ArgumentError("alpha must lie in (0, 1] (got $alpha)."))
    (0.0 < pcaf <= 1.0) || throw(ArgumentError("pc_alpha must lie in (0, 1] (got $pc_alpha)."))
    method in (:gaussian_copula, :knn, :discrete) ||
        throw(ArgumentError("method must be :gaussian_copula, :knn, or :discrete (got :$method)."))
    if method === :knn && abs(qf - 1.0) > 1e-10
        throw(ArgumentError("method=:knn implements exact KSG-1 conditional MI at q=1.0; use method=:gaussian_copula (with heteroscedastic_strata >= 2) or method=:discrete for q != 1."))
    end
    if method in (:knn, :discrete)
        n_surr >= 1 || throw(ArgumentError("method=:$method requires n_surr >= 1 for permutation p-values (got $n_surr)."))
    end
    if method === :knn
        k_nn >= 1 || throw(ArgumentError("k_nn must be >= 1 (got $k_nn)."))
        k_perm >= 1 || throw(ArgumentError("k_perm must be >= 1 (got $k_perm)."))
    end
    adjust in (:none, :bh, :by, :holm) || throw(ArgumentError("adjust must be :none, :bh, :by, or :holm."))
    adjust_scope in (:joint, :separate) || throw(ArgumentError("adjust_scope must be :joint or :separate."))
    collider_rule in (:conservative, :standard) || throw(ArgumentError("collider_rule must be :conservative or :standard."))
    summary_mode in (:max_te, :min_p) || throw(ArgumentError("summary_mode must be :max_te or :min_p."))
    max_conds_dim >= 0 || throw(ArgumentError("max_conds_dim must be >= 0."))
    max_conds_px >= 0 || throw(ArgumentError("max_conds_px must be >= 0."))
    max_combinations >= 1 || throw(ArgumentError("max_combinations must be >= 1."))
    max_combinations_contemp >= 1 || throw(ArgumentError("max_combinations_contemp must be >= 1."))
    heteroscedastic_strata >= 0 || throw(ArgumentError("heteroscedastic_strata must be >= 0."))
    (use_hac === :auto || use_hac isa Bool) || throw(ArgumentError("use_hac must be :auto, true, or false."))

    lbls = names === nothing ? ["V$i" for i in 1:M] : String.(names)
    length(lbls) == M || throw(DimensionMismatch("names length $(length(lbls)) must match columns M=$M."))

    if warn_resolution && method === :gaussian_copula && heteroscedastic_strata <= 1 && abs(qf - 1.0) > 1e-8
        @warn "Homoscedastic :gaussian_copula Arimoto–Rényi TE is invariant to q (q=$qf); set heteroscedastic_strata >= 2 or method=:discrete for tail-weighted order-q discovery."
    end
    if warn_resolution && method in (:knn, :discrete) && adjust !== :none
        m_hyp = M * (M - 1) * max_lag + (include_contemporaneous ? (M * (M - 1)) ÷ 2 : 0)
        p_min = 1.0 / (n_surr + 1)
        if p_min > af / m_hyp
            @warn "Surrogate p-value floor 1/(n_surr+1)=$(round(p_min, sigdigits=3)) exceeds α/m=$(round(af/m_hyp, sigdigits=3)) for m=$m_hyp hypotheses under adjust=:$adjust; sparse links may lack power unless n_surr is increased."
        end
    end

    # Sanitize panel to Float64 with NaN for missing/non-finite entries and per-column NaN mask
    X_raw = Matrix{Float64}(undef, N, M)
    col_has_nan = falses(M)
    @inbounds for j in 1:M, t in 1:N
        v = X[t, j]
        if v === missing || !isfinite(Float64(v))
            X_raw[t, j] = NaN
            col_has_nan[j] = true
        else
            X_raw[t, j] = Float64(v)
        end
    end

    # Precompute normal-score columns for complete columns (missing-free columns stay invariant)
    U_cols = Vector{Vector{Float64}}(undef, M)
    if method === :gaussian_copula
        for j in 1:M
            if !col_has_nan[j]
                col = X_raw[:, j]
                U_cols[j] = maximum(col) == minimum(col) ? zeros(Float64, N) : rank_normal_scores(col)
            else
                U_cols[j] = Float64[]
            end
        end
    else
        for j in 1:M
            U_cols[j] = Float64[]
        end
    end

    # Encode full columns natively (preserves temporal gaps for OrdinalPattern without compression!)
    S_codes = if method === :discrete
        S_mat = zeros(Int, N, M)
        for j in 1:M
            col = X_raw[:, j]
            enc = encode(encoder, col)
            Base.require_one_based_indexing(enc)
            length(enc) == N || throw(DimensionMismatch("Encoder returned length $(length(enc)) != N=$N."))
            @inbounds for t in 1:N
                S_mat[t, j] = enc[t]
            end
        end
        S_mat
    else
        Matrix{Int}(undef, 0, 0)
    end

    n_tests_ref = Ref(0)
    ci_eval = function (src_i::Int, src_lag::Int, tgt_j::Int, conds::Vector{Tuple{Int, Int}};
                        symmetric::Bool = false)
        n_tests_ref[] += 1
        return _pcmci_ci_dispatch(
            X_raw, U_cols, col_has_nan, S_codes,
            src_i, src_lag, tgt_j, conds,
            method, qf, bf, heteroscedastic_strata, use_hac,
            k_nn, k_perm, n_surr, rng; symmetric = symmetric,
        )
    end

    # Helper to construct MCI lagged conditioning set:
    # Full target parents P(tgt_j) \ {(src_i, src_lag)} UNION top max_conds_px shifted source parents.
    function _mci_conds(parents_vec::Vector{Vector{Tuple{Int, Int}}}, src_i::Int, src_lag::Int, tgt_j::Int)
        conds = Tuple{Int, Int}[]
        seen = Set{Tuple{Int, Int}}()
        for p in parents_vec[tgt_j]
            p == (src_i, src_lag) && continue
            if !(p in seen)
                push!(seen, p)
                push!(conds, p)
            end
        end
        if max_conds_px > 0
            # Select the top max_conds_px source parents FIRST, then shift & deduplicate (Runge 2019)
            ps = parents_vec[src_i]
            n_lim = min(length(ps), max_conds_px)
            for idx in 1:n_lim
                u, ell = ps[idx]
                shifted = (u, ell + src_lag)
                shifted == (src_i, src_lag) && continue
                shifted == (tgt_j, 0) && continue
                if !(shifted in seen)
                    push!(seen, shifted)
                    push!(conds, shifted)
                end
            end
        end
        return conds
    end

    # ---------------------------------------------------------------------
    # Stage 1: Order-Independent PC_1 Lagged Parent Discovery
    # (Always includes self-history autolags so conditioning preserves TE semantics!)
    # ---------------------------------------------------------------------
    parents = [Tuple{Int, Int}[] for _ in 1:M]
    sepset_pc1_empty = Set{Tuple{Int, Int, Int}}() # (i, j, lag) pruned with testable empty/lagged sepset

    for j in 1:M
        cand = Tuple{Int, Int}[]
        for i in 1:M, lag in 1:max_lag
            push!(cand, (i, lag))
        end
        min_stat = Dict{Tuple{Int, Int}, Float64}()
        for c in cand
            min_stat[c] = Inf
        end

        p_dim = 0
        while p_dim <= max_conds_dim && length(cand) > p_dim
            # Rank Inf (deterministic) links FIRST, NaN last, tie-break cleanly
            ordered = sort(cand; by = c -> (isnan(min_stat[c]) ? Inf : -min_stat[c], c[2], c[1]))
            to_remove = Set{Tuple{Int, Int}}()

            for c in ordered
                others = [u for u in ordered if u != c]
                length(others) < p_dim && continue
                subsets = _ordered_subsets(others, p_dim, max_combinations)
                for S in subsets
                    res = ci_eval(c[1], c[2], j, S; symmetric = false)
                    res.testable || continue # Never prune on untestable!
                    stat = isnan(res.te_deb) ? -Inf : res.te_deb
                    if stat < min_stat[c]
                        min_stat[c] = stat
                    end
                    if res.pval > pcaf
                        push!(to_remove, c)
                        push!(sepset_pc1_empty, (c[1], j, c[2]))
                        break
                    end
                end
            end

            filter!(c -> !(c in to_remove), cand)
            p_dim += 1
        end

        sort!(cand; by = c -> (isnan(min_stat[c]) ? Inf : -min_stat[c], c[2], c[1]))
        parents[j] = cand
    end

    # ---------------------------------------------------------------------
    # Stage 2 / Stage 3: Lagged MCI or Full Joint PCMCI+ Skeleton & Orientation
    # ---------------------------------------------------------------------
    te_arr = fill(NaN, M, M, max_lag)
    te_deb_arr = fill(NaN, M, M, max_lag)
    pval_arr = fill(NaN, M, M, max_lag)
    testable_lag = falses(M, M, max_lag)

    contemp_te = fill(NaN, M, M)
    contemp_te_deb = fill(NaN, M, M)
    contemp_pval = fill(NaN, M, M)
    contemp_pval_adj = fill(NaN, M, M)
    contemp_graph = fill(:none, M, M)
    testable_contemp = falses(M, M)

    adj0 = falses(M, M)
    adj_lag = falses(M, M, max_lag)
    sepset0 = Dict{Tuple{Int, Int}, Vector{Int}}()
    sepset_lag = Dict{Tuple{Int, Int, Int}, Vector{Int}}()

    if !include_contemporaneous
        # Standard PCMCI Stage 2: MCI testing on all lagged pairs (i, lag) -> j
        for j in 1:M, i in 1:M, lag in 1:max_lag
            conds = _mci_conds(parents, i, lag, j)
            res = ci_eval(i, lag, j, conds; symmetric = false)
            if res.testable
                te_arr[i, j, lag] = res.te
                te_deb_arr[i, j, lag] = res.te_deb
                pval_arr[i, j, lag] = res.pval
                testable_lag[i, j, lag] = true
            end
        end
    else
        # -----------------------------------------------------------------
        # True Joint PCMCI+ (Runge 2020, Algorithm 2):
        # Joint PC-stable skeleton over BOTH contemporaneous pairs {i, j} AND
        # lagged links (k, lag) -> j conditioned on contemporaneous subsets S0 ⊆ adj0!
        # -----------------------------------------------------------------
        adj0 = trues(M, M)
        for i in 1:M; adj0[i, i] = false; end

        # Lagged skeleton starts from Stage-1 PC_1 parents (superset of true lagged parents)
        adj_lag = falses(M, M, max_lag)
        for j in 1:M
            for (i, lag) in parents[j]
                adj_lag[i, j, lag] = true
            end
        end

        sepset0 = Dict{Tuple{Int, Int}, Vector{Int}}()
        sepset_lag = Dict{Tuple{Int, Int, Int}, Vector{Int}}()

        best_p0 = fill(-1.0, M, M)
        best_te0 = fill(NaN, M, M)
        best_ted0 = fill(NaN, M, M)

        best_plag = fill(-1.0, M, M, max_lag)
        best_telag = fill(NaN, M, M, max_lag)
        best_tedlag = fill(NaN, M, M, max_lag)

        # Full lagged parent union P(i) ∪ P(j) for contemporaneous CI tests (Runge 2020 Eq. 2)
        function _full_lagged_union(i::Int, j::Int)
            u = Tuple{Int, Int}[]
            seen = Set{Tuple{Int, Int}}()
            for p in parents[i]
                if !(p in seen); push!(seen, p); push!(u, p); end
            end
            for p in parents[j]
                if !(p in seen); push!(seen, p); push!(u, p); end
            end
            return u
        end

        # Evaluate plain MCI for lagged pairs NOT in Stage-1 parents[j] so the full tensor
        # has valid p-values and separating sets for every testable non-adjacent lagged pair.
        for j in 1:M, i in 1:M, lag in 1:max_lag
            adj_lag[i, j, lag] && continue
            conds = _mci_conds(parents, i, lag, j)
            res = ci_eval(i, lag, j, conds; symmetric = false)
            if res.testable
                te_arr[i, j, lag] = res.te
                te_deb_arr[i, j, lag] = res.te_deb
                pval_arr[i, j, lag] = res.pval
                testable_lag[i, j, lag] = true
                if res.pval > pcaf
                    sepset_lag[(i, j, lag)] = Int[]
                end
            end
        end

        # Joint skeleton search over contemporaneous conditioning cardinality p_dim = 0..max_conds_dim
        p_dim = 0
        while p_dim <= max_conds_dim
            adj0_snap = copy(adj0)
            ted0_snap = copy(best_ted0) # Immutable snapshot for strict column-permutation equivariance!
            max_deg = maximum(count(view(adj0_snap, i, :)) for i in 1:M)
            # Note: at p_dim == 0 we MUST run even if max_deg == 0 to populate p_dim = 0 tests;
            # for p_dim >= 1, stop when no node has enough lag-0 neighbors for lagged OR contemp tests.
            (p_dim > 0 && max_deg < p_dim) && break

            rem0 = Tuple{Int, Int}[]
            rem_lag = Tuple{Int, Int, Int}[]

            # Part A: Contemporaneous pairs {i, j} (i < j)
            for i in 1:M, j in (i + 1):M
                adj0_snap[i, j] || continue
                lag_u = _full_lagged_union(i, j)

                c_subsets = Vector{Vector{Int}}()
                seen_sub = Set{Vector{Int}}()
                if p_dim == 0
                    push!(c_subsets, Int[])
                else
                    nbrs_i = [k for k in 1:M if k != i && k != j && adj0_snap[i, k]]
                    nbrs_j = [k for k in 1:M if k != i && k != j && adj0_snap[j, k]]
                    sort!(nbrs_i; by = k -> (isnan(ted0_snap[i, k]) ? Inf : -ted0_snap[i, k]))
                    sort!(nbrs_j; by = k -> (isnan(ted0_snap[j, k]) ? Inf : -ted0_snap[j, k]))
                    for S in _ordered_subsets(nbrs_i, p_dim, max_combinations_contemp)
                        ss = sort(S)
                        if !(ss in seen_sub); push!(seen_sub, ss); push!(c_subsets, ss); end
                    end
                    for S in _ordered_subsets(nbrs_j, p_dim, max_combinations_contemp)
                        ss = sort(S)
                        if !(ss in seen_sub); push!(seen_sub, ss); push!(c_subsets, ss); end
                    end
                end

                for S0 in c_subsets
                    conds = copy(lag_u)
                    for k in S0; push!(conds, (k, 0)); end
                    res = ci_eval(i, 0, j, conds; symmetric = true)
                    res.testable || continue
                    testable_contemp[i, j] = true; testable_contemp[j, i] = true
                    if res.pval > best_p0[i, j]
                        best_p0[i, j] = res.pval; best_p0[j, i] = res.pval
                        best_te0[i, j] = res.te; best_te0[j, i] = res.te
                        best_ted0[i, j] = res.te_deb; best_ted0[j, i] = res.te_deb
                    end
                    if res.pval > pcaf
                        push!(rem0, (i, j))
                        sepset0[(i, j)] = copy(S0)
                        sepset0[(j, i)] = copy(S0)
                        break
                    end
                end
            end

            # Part B: Lagged links (k, lag) -> j conditioned on lag-0 subsets S0 ⊆ adj0_snap(j)
            for j in 1:M
                nbrs_j = [m for m in 1:M if m != j && adj0_snap[j, m]]
                if p_dim > 0
                    length(nbrs_j) < p_dim && continue
                    sort!(nbrs_j; by = m -> (isnan(ted0_snap[j, m]) ? Inf : -ted0_snap[j, m]))
                    s_list = _ordered_subsets(nbrs_j, p_dim, max_combinations_contemp)
                else
                    s_list = [Int[]]
                end

                for k in 1:M, lag in 1:max_lag
                    adj_lag[k, j, lag] || continue
                    base_conds = _mci_conds(parents, k, lag, j)
                    for S0 in s_list
                        conds = copy(base_conds)
                        for m in S0; push!(conds, (m, 0)); end
                        res = ci_eval(k, lag, j, conds; symmetric = false)
                        res.testable || continue
                        testable_lag[k, j, lag] = true
                        if res.pval > best_plag[k, j, lag]
                            best_plag[k, j, lag] = res.pval
                            best_telag[k, j, lag] = res.te
                            best_tedlag[k, j, lag] = res.te_deb
                        end
                        if res.pval > pcaf
                            push!(rem_lag, (k, j, lag))
                            sepset_lag[(k, j, lag)] = copy(S0)
                            break
                        end
                    end
                end
            end

            for (i, j) in rem0
                adj0[i, j] = false
                adj0[j, i] = false
            end
            for (k, j, lag) in rem_lag
                adj_lag[k, j, lag] = false
            end
            p_dim += 1
        end

        # Populate lagged tensors from joint skeleton results (for Stage-1 parents)
        for j in 1:M, k in 1:M, lag in 1:max_lag
            if best_plag[k, j, lag] >= 0.0
                te_arr[k, j, lag] = best_telag[k, j, lag]
                te_deb_arr[k, j, lag] = best_tedlag[k, j, lag]
                pval_arr[k, j, lag] = best_plag[k, j, lag]
            end
        end

        # Populate contemporaneous matrices
        for i in 1:M, j in 1:M
            if i == j
                contemp_te[i, j] = NaN
                contemp_te_deb[i, j] = NaN
                contemp_pval[i, j] = NaN
            elseif best_p0[i, j] >= 0.0
                contemp_te[i, j] = best_te0[i, j]
                contemp_te_deb[i, j] = best_ted0[i, j]
                contemp_pval[i, j] = best_p0[i, j]
            end
        end
    end

    # ---------------------------------------------------------------------
    # Stage 4A: Multiple-Testing Adjustment
    # ---------------------------------------------------------------------
    pval_adj_arr = fill(NaN, M, M, max_lag)

    function _apply_adj(vals::Vector{Float64})
        (adjust === :none || isempty(vals)) && return copy(vals)
        adjust === :bh && return _adjust_bh(vals)
        adjust === :by && return _adjust_by(vals)
        return _adjust_holm(vals)
    end

    cross_coords = Tuple{Int, Int, Int}[]
    cross_vals = Float64[]
    auto_coords = Tuple{Int, Int, Int}[]
    auto_vals = Float64[]
    contemp_coords = Tuple{Int, Int}[]
    contemp_vals = Float64[]

    for i in 1:M, j in 1:M, lag in 1:max_lag
        testable_lag[i, j, lag] || continue
        if i == j
            push!(auto_coords, (i, j, lag))
            push!(auto_vals, pval_arr[i, j, lag])
        else
            push!(cross_coords, (i, j, lag))
            push!(cross_vals, pval_arr[i, j, lag])
        end
    end
    if include_contemporaneous
        for i in 1:M, j in (i + 1):M
            testable_contemp[i, j] || continue
            push!(contemp_coords, (i, j))
            push!(contemp_vals, contemp_pval[i, j])
        end
    end

    if include_contemporaneous && adjust_scope === :joint
        # Pool cross-variable lagged links and lag-0 pairs into ONE single FDR family!
        n_cr = length(cross_vals)
        pooled = vcat(cross_vals, contemp_vals)
        pooled_adj = _apply_adj(pooled)
        for idx in 1:n_cr
            i, j, lag = cross_coords[idx]
            pval_adj_arr[i, j, lag] = pooled_adj[idx]
        end
        for idx in 1:length(contemp_coords)
            i, j = contemp_coords[idx]
            pa = pooled_adj[n_cr + idx]
            contemp_pval_adj[i, j] = pa
            contemp_pval_adj[j, i] = pa
        end
    else
        cross_adj = _apply_adj(cross_vals)
        for (idx, (i, j, lag)) in enumerate(cross_coords)
            pval_adj_arr[i, j, lag] = cross_adj[idx]
        end
        if include_contemporaneous
            c_adj = _apply_adj(contemp_vals)
            for (idx, (i, j)) in enumerate(contemp_coords)
                contemp_pval_adj[i, j] = c_adj[idx]
                contemp_pval_adj[j, i] = c_adj[idx]
            end
        end
    end

    auto_adj = _apply_adj(auto_vals)
    for (idx, (i, j, lag)) in enumerate(auto_coords)
        pval_adj_arr[i, j, lag] = auto_adj[idx]
    end

    # ---------------------------------------------------------------------
    # Stage 4B: Sound PCMCI+ Orientation on Multiplicity-Filtered Skeleton
    # Uses ONLY explicitly recorded separating sets from Stage 3 (never defaults
    # missing separating sets to Int[], eliminating both false-edge votes AND
    # lost-sepset false colliders!).
    # ---------------------------------------------------------------------
    if include_contemporaneous
        skel0 = falses(M, M)
        for i in 1:M, j in (i + 1):M
            pa = contemp_pval_adj[i, j]
            if adj0[i, j] && testable_contemp[i, j] && isfinite(pa) && pa <= af
                skel0[i, j] = true
                skel0[j, i] = true
                contemp_graph[i, j] = :undirected
                contemp_graph[j, i] = :undirected
            end
        end

        skel_lag = falses(M, M, max_lag)
        for i in 1:M, j in 1:M, lag in 1:max_lag
            pa = pval_adj_arr[i, j, lag]
            if adj_lag[i, j, lag] && testable_lag[i, j, lag] && isfinite(pa) && pa <= af
                skel_lag[i, j, lag] = true
            end
        end

        votes_dir = falses(M, M)

        # Rule 0A: Lagged–contemporaneous unshielded triples (k, lag) -> i — j
        # Require BOTH adjusted significance of (k, lag) -> i AND an explicitly recorded
        # separating set sepset_lag[(k, j, lag)] from skeleton pruning!
        # Under collider_rule=:conservative (Ramsey et al. 2006 / Runge 2020), a candidate
        # collider (k, lag) -> i <- j (where i ∉ sep) is only oriented if adding (i, 0) to
        # the conditioning set actually breaks independence (explaining-away collider effect,
        # preventing weak unfaithful chains from creating false colliders!).
        for i in 1:M, j in (i + 1):M
            skel0[i, j] || continue
            for k in 1:M, lag in 1:max_lag
                a_ki = skel_lag[k, i, lag]
                a_kj = skel_lag[k, j, lag]
                if a_ki && !a_kj && haskey(sepset_lag, (k, j, lag))
                    sep = sepset_lag[(k, j, lag)]
                    if i in sep
                        votes_dir[i, j] = true
                    else
                        confirm = true
                        if collider_rule === :conservative
                            conds_chk = _mci_conds(parents, k, lag, j)
                            for m in sep; push!(conds_chk, (m, 0)); end
                            push!(conds_chk, (i, 0))
                            rchk = ci_eval(k, lag, j, conds_chk; symmetric = false)
                            confirm = rchk.testable && isfinite(rchk.pval) && (rchk.pval <= af)
                        end
                        confirm && (votes_dir[j, i] = true)
                    end
                elseif a_kj && !a_ki && haskey(sepset_lag, (k, i, lag))
                    sep = sepset_lag[(k, i, lag)]
                    if j in sep
                        votes_dir[j, i] = true
                    else
                        confirm = true
                        if collider_rule === :conservative
                            conds_chk = _mci_conds(parents, k, lag, i)
                            for m in sep; push!(conds_chk, (m, 0)); end
                            push!(conds_chk, (j, 0))
                            rchk = ci_eval(k, lag, i, conds_chk; symmetric = false)
                            confirm = rchk.testable && isfinite(rchk.pval) && (rchk.pval <= af)
                        end
                        confirm && (votes_dir[i, j] = true)
                    end
                end
            end
        end

        # Rule 0B: Pure contemporaneous unshielded colliders i — k — j (!skel0[i, j])
        # ONLY orient when sepset0[(i, j)] was explicitly recorded during skeleton pruning,
        # and under collider_rule=:conservative verify that conditioning on k breaks i ⊥ j!
        for i in 1:M, j in (i + 1):M
            skel0[i, j] && continue
            haskey(sepset0, (i, j)) || continue
            sep = sepset0[(i, j)]
            for k in 1:M
                (k == i || k == j) && continue
                if skel0[i, k] && skel0[j, k] && !(k in sep)
                    confirm = true
                    if collider_rule === :conservative
                        conds_chk = Tuple{Int, Int}[]
                        seen_c = Set{Tuple{Int, Int}}()
                        for p in parents[i]
                            if !(p in seen_c); push!(seen_c, p); push!(conds_chk, p); end
                        end
                        for p in parents[j]
                            if !(p in seen_c); push!(seen_c, p); push!(conds_chk, p); end
                        end
                        for m in sep
                            if !((m, 0) in seen_c); push!(seen_c, (m, 0)); push!(conds_chk, (m, 0)); end
                        end
                        push!(conds_chk, (k, 0))
                        rchk = ci_eval(i, 0, j, conds_chk; symmetric = true)
                        confirm = rchk.testable && isfinite(rchk.pval) && (rchk.pval <= af)
                    end
                    if confirm
                        votes_dir[i, k] = true
                        votes_dir[j, k] = true
                    end
                end
            end
        end

        # Apply collider/mediation votes simultaneously with explicit conflict marking
        for i in 1:M, j in (i + 1):M
            skel0[i, j] || continue
            v_ij = votes_dir[i, j]
            v_ji = votes_dir[j, i]
            if v_ij && v_ji
                contemp_graph[i, j] = :conflict
                contemp_graph[j, i] = :conflict
            elseif v_ij
                contemp_graph[i, j] = :directed
                contemp_graph[j, i] = :none
            elseif v_ji
                contemp_graph[j, i] = :directed
                contemp_graph[i, j] = :none
            end
        end

        # Order-independent simultaneous-snapshot Meek rules R1–R3 to fixed point
        changed = true
        while changed
            changed = false
            snap = copy(contemp_graph)
            prop = falses(M, M)

            for a in 1:M, b in 1:M
                (a == b || snap[a, b] !== :undirected) && continue
                # R1: c -> a — b with c non-adjacent to b => a -> b
                for c in 1:M
                    (c == a || c == b) && continue
                    if snap[c, a] === :directed && !skel0[c, b]
                        prop[a, b] = true
                        break
                    end
                end
                # R2: a -> c -> b and a — b => a -> b
                if !prop[a, b]
                    for c in 1:M
                        (c == a || c == b) && continue
                        if snap[a, c] === :directed && snap[c, b] === :directed
                            prop[a, b] = true
                            break
                        end
                    end
                end
                # R3: a — c -> b and a — d -> b with c, d non-adjacent => a -> b
                if !prop[a, b]
                    cands = [c for c in 1:M if c != a && c != b &&
                             snap[a, c] === :undirected && snap[c, b] === :directed]
                    for u in 1:length(cands), v in (u + 1):length(cands)
                        if !skel0[cands[u], cands[v]]
                            prop[a, b] = true
                            break
                        end
                    end
                end
            end

            for a in 1:M, b in (a + 1):M
                snap[a, b] === :undirected || continue
                p_ab = prop[a, b]
                p_ba = prop[b, a]
                if p_ab && p_ba
                    contemp_graph[a, b] = :conflict
                    contemp_graph[b, a] = :conflict
                    changed = true
                elseif p_ab
                    contemp_graph[a, b] = :directed
                    contemp_graph[b, a] = :none
                    changed = true
                elseif p_ba
                    contemp_graph[b, a] = :directed
                    contemp_graph[a, b] = :none
                    changed = true
                end
            end
        end
    end

    # Autolag diagnostics (raw & adjusted; masked to NaN only if include_autolags=false)
    autolag_te = fill(NaN, M, max_lag)
    autolag_pval = fill(NaN, M, max_lag)
    autolag_pval_adj = fill(NaN, M, max_lag)
    if include_autolags
        for i in 1:M, lag in 1:max_lag
            autolag_te[i, lag] = te_deb_arr[i, i, lag]
            autolag_pval[i, lag] = pval_arr[i, i, lag]
            autolag_pval_adj[i, lag] = pval_adj_arr[i, i, lag]
        end
    else
        for i in 1:M, lag in 1:max_lag
            te_arr[i, i, lag] = NaN
            te_deb_arr[i, i, lag] = NaN
            pval_arr[i, i, lag] = NaN
            pval_adj_arr[i, i, lag] = NaN
        end
    end

    # Build M × M off-diagonal summary matrices (preserving exact Inf TE & valid Simes pair p-values)
    summary_te = zeros(Float64, M, M)
    summary_pval = fill(NaN, M, M)
    summary_pval_adj = fill(NaN, M, M)
    best_lag = fill(-1, M, M)
    adjacency = falses(M, M)

    for i in 1:M, j in 1:M
        i == j && continue
        cand_lags = collect(1:max_lag)
        if include_contemporaneous && contemp_graph[i, j] === :directed
            pushfirst!(cand_lags, 0)
        end

        raw_ps = Float64[]
        sig_lags = Int[]
        for lag in cand_lags
            pr = lag == 0 ? contemp_pval[i, j] : pval_arr[i, j, lag]
            pa = lag == 0 ? contemp_pval_adj[i, j] : pval_adj_arr[i, j, lag]
            isfinite(pr) && push!(raw_ps, pr)
            if isfinite(pa) && pa <= af
                push!(sig_lags, lag)
            end
        end
        summary_pval[i, j] = _simes_combine(raw_ps)

        pool = isempty(sig_lags) ? cand_lags : sig_lags
        chosen_lag = -1
        best_score = -Inf
        for lag in pool
            ted = lag == 0 ? contemp_te_deb[i, j] : te_deb_arr[i, j, lag]
            pa  = lag == 0 ? contemp_pval_adj[i, j] : pval_adj_arr[i, j, lag]
            sc = if summary_mode === :max_te
                _valid_te(ted) ? ted : -Inf
            else
                isfinite(pa) ? -pa : -Inf
            end
            if chosen_lag < 0 || sc > best_score
                best_score = sc
                chosen_lag = lag
            end
        end

        if chosen_lag >= 0
            best_lag[i, j] = chosen_lag
            if chosen_lag == 0
                summary_te[i, j] = _valid_te(contemp_te_deb[i, j]) ? contemp_te_deb[i, j] : 0.0
                summary_pval_adj[i, j] = contemp_pval_adj[i, j]
            else
                summary_te[i, j] = _valid_te(te_deb_arr[i, j, chosen_lag]) ? te_deb_arr[i, j, chosen_lag] : 0.0
                summary_pval_adj[i, j] = pval_adj_arr[i, j, chosen_lag]
            end
            adjacency[i, j] = !isempty(sig_lags)
        end
    end

    # Effective common-window sample size accounting for shifted MCI parents & complete rows
    n_complete = count(t -> all(j -> isfinite(X_raw[t, j]), 1:M), (1 + max_lag):N)
    return CausalDiscoveryResult(
        lbls,
        te_arr, te_deb_arr, pval_arr, pval_adj_arr,
        contemp_te, contemp_te_deb, contemp_pval, contemp_pval_adj, contemp_graph,
        summary_te, summary_pval, summary_pval_adj, best_lag, adjacency,
        parents, autolag_te, autolag_pval, autolag_pval_adj,
        qf, max_lag, method, af, pcaf, adjust, adjust_scope, summary_mode,
        include_contemporaneous, n_complete, n_tests_ref[], bf,
    )
end

# -------------------------------------------------------------------------
# 2. Structural VAR / Nonlinear / Heteroscedastic Network Simulator
# -------------------------------------------------------------------------
# Check strict DAG acyclicity of contemporaneous matrix A0 (A0[j, i] != 0 means i -> j)
function _is_dag_matrix(A0::AbstractMatrix{<:Real})
    M = size(A0, 1)
    indeg = zeros(Int, M)
    adj = [Int[] for _ in 1:M]
    for j in 1:M, i in 1:M
        if A0[j, i] != 0
            i == j && return false
            push!(adj[i], j)
            indeg[j] += 1
        end
    end
    q = [i for i in 1:M if indeg[i] == 0]
    visited = 0
    while !isempty(q)
        u = popfirst!(q)
        visited += 1
        for v in adj[u]
            indeg[v] -= 1
            indeg[v] == 0 && push!(q, v)
        end
    end
    return visited == M
end

"""
    simulate_var_network(A_lags::AbstractVector{<:AbstractMatrix{<:Real}}, n::Int;
                         A0::Union{Nothing, AbstractMatrix{<:Real}}=nothing,
                         sigma::Union{Real, AbstractVector{<:Real}}=1.0,
                         noise::Symbol=:gaussian,
                         nonlinear_edges::Vector=Any[],
                         heteroscedastic_edges::Vector=Any[],
                         burnin::Int=200,
                         rng::AbstractRNG=MersenneTwister(42)) -> Matrix{Float64}

Simulate an `n × M` multivariate time series from a stationary structural vector
autoregressive (SVAR) network with optional contemporaneous DAG matrix `A0`, nonlinear
coupling terms, and regime-dependent heteroscedastic edges:
```
X_t = A0 * X_t + Σ_{τ=1}^L A_τ * X_{t-τ} + f_nl(X_{t-1:t-L}) + ε_t
```
where entry `A_τ[j, i]` (or `A0[j, i]`) is the causal effect of source `i` on target `j`.

Verifies DAG acyclicity of `A0`, finite parameters, and linear companion-matrix spectral
radius `ρ < 1` before simulating, and throws if nonlinear/heteroscedastic terms cause
numerical divergence.
"""
function simulate_var_network(
    A_lags::AbstractVector{<:AbstractMatrix{<:Real}},
    n::Int;
    A0::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    sigma::Union{Real, AbstractVector{<:Real}} = 1.0,
    noise::Symbol = :gaussian,
    nonlinear_edges::AbstractVector = Any[],
    heteroscedastic_edges::AbstractVector = Any[],
    burnin::Int = 200,
    rng::AbstractRNG = MersenneTwister(42),
)
    isempty(A_lags) && throw(ArgumentError("A_lags must contain at least one lag matrix."))
    n >= 10 || throw(ArgumentError("n must be >= 10."))
    burnin >= 0 || throw(ArgumentError("burnin must be >= 0."))
    noise in (:gaussian, :student_t, :laplace) ||
        throw(ArgumentError("noise must be :gaussian, :student_t, or :laplace."))

    L = length(A_lags)
    A_mats = Vector{Matrix{Float64}}(undef, L)
    M = size(A_lags[1], 1)
    for (ell, A) in enumerate(A_lags)
        Base.require_one_based_indexing(A)
        size(A) == (M, M) || throw(DimensionMismatch("A_lags[$ell] must be $M × $M (got $(size(A)))."))
        Af = Matrix{Float64}(A)
        all(isfinite, Af) || throw(ArgumentError("A_lags[$ell] must contain only finite values."))
        A_mats[ell] = Af
    end

    B_inv = if A0 === nothing
        Matrix{Float64}(I, M, M)
    else
        Base.require_one_based_indexing(A0)
        size(A0) == (M, M) || throw(DimensionMismatch("A0 must be $M × $M (got $(size(A0)))."))
        A0f = Matrix{Float64}(A0)
        all(isfinite, A0f) || throw(ArgumentError("A0 must contain only finite values."))
        all(iszero, diag(A0f)) || throw(ArgumentError("Contemporaneous matrix A0 must have zero diagonal."))
        _is_dag_matrix(A0f) || throw(ArgumentError("Contemporaneous matrix A0 must be acyclic (DAG)."))
        inv(Matrix{Float64}(I, M, M) .- A0f)
    end

    # Validate nonlinear and heteroscedastic edge specifications
    max_edge_lag = L
    for edge in nonlinear_edges
        src, tgt, lag, _ = edge
        (1 <= src <= M && 1 <= tgt <= M) || throw(ArgumentError("nonlinear_edges indices ($src, $tgt) out of range 1:$M."))
        lag >= 1 || throw(ArgumentError("nonlinear_edges lag must be >= 1 (got $lag)."))
        lag > max_edge_lag && (max_edge_lag = lag)
    end
    for hedge in heteroscedastic_edges
        src, tgt, lag, c_hi, c_lo, thresh = hedge
        (1 <= src <= M && 1 <= tgt <= M) || throw(ArgumentError("heteroscedastic_edges indices ($src, $tgt) out of range 1:$M."))
        lag >= 1 || throw(ArgumentError("heteroscedastic_edges lag must be >= 1 (got $lag)."))
        (isfinite(Float64(c_hi)) && isfinite(Float64(c_lo)) && isfinite(Float64(thresh))) ||
            throw(ArgumentError("heteroscedastic_edges coefficients and threshold must be finite."))
        lag > max_edge_lag && (max_edge_lag = lag)
    end

    # Linear reduced-form companion matrix stability check: ρ(C) < 1
    red_lags = [B_inv * A for A in A_mats]
    comp = zeros(Float64, M * L, M * L)
    for ell in 1:L
        comp[1:M, ((ell - 1) * M + 1):(ell * M)] .= red_lags[ell]
    end
    for ell in 1:(L - 1)
        comp[(ell * M + 1):((ell + 1) * M), ((ell - 1) * M + 1):(ell * M)] .= Matrix{Float64}(I, M, M)
    end
    rho = maximum(abs, eigvals(comp))
    rho < 1.0 - 1e-8 || throw(ArgumentError("SVAR linear companion spectral radius ρ=$(round(rho, digits=4)) >= 1 (non-stationary)."))

    sig_vec = if sigma isa Real
        s = Float64(sigma)
        (isfinite(s) && s > 0.0) || throw(ArgumentError("sigma must be finite and > 0."))
        fill(s, M)
    else
        Base.require_one_based_indexing(sigma)
        length(sigma) == M || throw(DimensionMismatch("sigma vector length must equal M=$M."))
        sv = Float64.(sigma)
        all(v -> isfinite(v) && v > 0.0, sv) || throw(ArgumentError("All entries of sigma must be finite and > 0."))
        sv
    end

    total = n + burnin + max_edge_lag
    X = zeros(Float64, total, M)
    eps_t = Vector{Float64}(undef, M)
    rhs = Vector{Float64}(undef, M)

    function _draw_noise()
        if noise === :gaussian
            return randn(rng)
        elseif noise === :laplace
            u = rand(rng) - 0.5
            return -sign(u) * log(max(1e-15, 1.0 - 2.0 * abs(u))) / sqrt(2.0)
        else
            z = randn(rng)
            chi2 = sum(abs2, randn(rng) for _ in 1:5)
            return z / sqrt(chi2 / 5.0) * sqrt(3.0 / 5.0)
        end
    end

    for t in (max_edge_lag + 1):total
        fill!(rhs, 0.0)
        for ell in 1:L
            A = A_mats[ell]
            @inbounds for j in 1:M
                acc = 0.0
                for i in 1:M
                    a = A[j, i]
                    a != 0.0 && (acc += a * X[t - ell, i])
                end
                rhs[j] += acc
            end
        end
        for edge in nonlinear_edges
            src, tgt, lag, fn = edge
            rhs[tgt] += Float64(fn(X[t - lag, src]))
        end
        for hedge in heteroscedastic_edges
            src, tgt, lag, c_hi, c_lo, thresh = hedge
            coef = X[t - 1, tgt] > Float64(thresh) ? Float64(c_hi) : Float64(c_lo)
            rhs[tgt] += coef * X[t - lag, src]
        end
        @inbounds for j in 1:M
            eps_t[j] = sig_vec[j] * _draw_noise()
            rhs[j] += eps_t[j]
        end
        xt = B_inv * rhs
        @inbounds for j in 1:M
            isfinite(xt[j]) || throw(DomainError(xt[j], "Simulated SVAR diverged to non-finite value at t=$t (nonlinear/heteroscedastic instability)."))
            X[t, j] = xt[j]
        end
    end

    return X[(max_edge_lag + burnin + 1):total, :]
end

# -------------------------------------------------------------------------
# 3. Structural Causal Graph Evaluation Metrics (Precision, Recall, F1, SHD)
# -------------------------------------------------------------------------
"""
    causal_graph_metrics(discovered::AbstractMatrix{Bool}, truth::AbstractMatrix{Bool};
                         ignore_diagonal::Bool=true)
    causal_graph_metrics(discovered::AbstractArray{Bool, 3}, truth::AbstractArray{Bool, 3};
                         ignore_diagonal::Bool=true)
    causal_graph_metrics(res::CausalDiscoveryResult, truth::AbstractMatrix{Bool};
                         ignore_diagonal::Bool=true)
    causal_graph_metrics(res::CausalDiscoveryResult, truth::AbstractArray{Bool, 3};
                         alpha::Real=res.alpha, ignore_diagonal::Bool=true)

Compute exact causal discovery accuracy metrics (`tp`, `fp`, `fn`, `tn`, `precision`,
`recall`, `f1`, `fdr`, `shd`, `shd_rev1`) comparing a discovered directed adjacency matrix
(or lagged 3D tensor) against ground truth.

Note: `shd = fp + fn` counts entry-wise directed mismatches (a reversed edge counts as 2),
while `shd_rev1` (for 2D graphs) counts each single reversed edge `i ← j` vs `i → j` as 1.
"""
function causal_graph_metrics(
    discovered::AbstractMatrix{Bool},
    truth::AbstractMatrix{Bool};
    ignore_diagonal::Bool = true,
)
    Base.require_one_based_indexing(discovered, truth)
    size(discovered) == size(truth) ||
        throw(DimensionMismatch("discovered $(size(discovered)) and truth $(size(truth)) must match."))
    M, M2 = size(discovered)
    M == M2 || throw(DimensionMismatch("Adjacency matrices must be square."))

    tp = 0; fp = 0; fn = 0; tn = 0
    @inbounds for i in 1:M, j in 1:M
        (ignore_diagonal && i == j) && continue
        d = discovered[i, j]; t = truth[i, j]
        if d && t
            tp += 1
        elseif d && !t
            fp += 1
        elseif !d && t
            fn += 1
        else
            tn += 1
        end
    end
    # Count exact single-edge reversals (truth has i->j only, discovered has j->i only)
    reversals = 0
    @inbounds for i in 1:M, j in (i + 1):M
        t_ij = truth[i, j]; t_ji = truth[j, i]
        d_ij = discovered[i, j]; d_ji = discovered[j, i]
        if (t_ij && !t_ji && !d_ij && d_ji) || (!t_ij && t_ji && d_ij && !d_ji)
            reversals += 1
        end
    end
    prec = (tp + fp) == 0 ? 1.0 : tp / (tp + fp)
    rec  = (tp + fn) == 0 ? 1.0 : tp / (tp + fn)
    f1   = (prec + rec) == 0.0 ? 0.0 : 2.0 * prec * rec / (prec + rec)
    fdr  = (tp + fp) == 0 ? 0.0 : fp / (tp + fp)
    shd  = fp + fn
    shd_rev1 = shd - reversals
    return (tp = tp, fp = fp, fn = fn, tn = tn, precision = prec, recall = rec, f1 = f1, fdr = fdr,
            shd = shd, shd_rev1 = shd_rev1)
end

function causal_graph_metrics(
    discovered::AbstractArray{Bool, 3},
    truth::AbstractArray{Bool, 3};
    ignore_diagonal::Bool = true,
)
    Base.require_one_based_indexing(discovered, truth)
    size(discovered) == size(truth) ||
        throw(DimensionMismatch("discovered $(size(discovered)) and truth $(size(truth)) must match."))
    M, M2, L = size(discovered)
    M == M2 || throw(DimensionMismatch("First two dimensions must be square."))

    tp = 0; fp = 0; fn = 0; tn = 0
    @inbounds for lag in 1:L, i in 1:M, j in 1:M
        (ignore_diagonal && i == j) && continue
        d = discovered[i, j, lag]; t = truth[i, j, lag]
        if d && t
            tp += 1
        elseif d && !t
            fp += 1
        elseif !d && t
            fn += 1
        else
            tn += 1
        end
    end
    prec = (tp + fp) == 0 ? 1.0 : tp / (tp + fp)
    rec  = (tp + fn) == 0 ? 1.0 : tp / (tp + fn)
    f1   = (prec + rec) == 0.0 ? 0.0 : 2.0 * prec * rec / (prec + rec)
    fdr  = (tp + fp) == 0 ? 0.0 : fp / (tp + fp)
    shd  = fp + fn
    return (tp = tp, fp = fp, fn = fn, tn = tn, precision = prec, recall = rec, f1 = f1, fdr = fdr, shd = shd)
end

function causal_graph_metrics(
    res::CausalDiscoveryResult,
    truth::AbstractMatrix{Bool};
    ignore_diagonal::Bool = true,
)
    return causal_graph_metrics(res.adjacency, truth; ignore_diagonal = ignore_diagonal)
end

function causal_graph_metrics(
    res::CausalDiscoveryResult,
    truth::AbstractArray{Bool, 3};
    alpha::Real = res.alpha,
    ignore_diagonal::Bool = true,
)
    disc = BitArray(isfinite(res.pvalue_adj[i, j, lag]) && res.pvalue_adj[i, j, lag] <= Float64(alpha)
                    for i in 1:size(res.pvalue_adj, 1), j in 1:size(res.pvalue_adj, 2), lag in 1:size(res.pvalue_adj, 3))
    return causal_graph_metrics(disc, truth; ignore_diagonal = ignore_diagonal)
end
