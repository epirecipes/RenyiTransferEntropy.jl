# Exact Bayesian Context Trees (BCT) for Univariate Entropy Modeling and
# Coupled Single-Tree Transfer Entropy (Kontoyiannis et al. 2022 JRSS-B;
# Papageorgiou & Kontoyiannis 2024 IEEE TIT).
# Pure Julia stdlib implementation (zero external dependencies), verified to ~1 ULP
# against CRAN `BCT::CTW` and `BCT::BCT`.

# High-precision Lanczos log-gamma log(Γ(z)) for z > 0 (~1-2 ULP)
const _BCT_LANCZOS_G = 7.0
const _BCT_LANCZOS_P = (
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

function _loggamma(z::Float64)
    # Recurrence log Γ(z) = log Γ(z + 1) - log(z) preserves ~1 ULP accuracy for tiny z > 0
    if z < 0.5
        return _loggamma(z + 1.0) - log(z)
    end
    z = z - 1.0
    x = _BCT_LANCZOS_P[1]
    @inbounds for i in 2:9
        x += _BCT_LANCZOS_P[i] / (z + (i - 1))
    end
    t = z + _BCT_LANCZOS_G + 0.5
    return 0.5 * log(2.0 * pi) + (z + 0.5) * log(t) - t + log(x)
end

@inline function _bct_logaddexp(a::Float64, b::Float64)
    a == -Inf && return b
    b == -Inf && return a
    m = max(a, b)
    return m + log(exp(a - m) + exp(b - m))
end

@inline function _bct_log1pexp(x::Float64)
    x > 37.0 && return x
    x < -37.0 && return exp(x)
    return log1p(exp(x))
end

# Cancellation-free computation of log(prod_i (1 + exp(d_i)) - 1) for arbitrary d_i ∈ (-∞, +∞)
function _bct_log_prod1p_minus1(ds::Vector{Float64})
    isempty(ds) && return -Inf
    md = maximum(ds)
    if md < -30.0
        # prod(1 + exp(d_i)) - 1 == sum(exp(d_i)) to < 1e-13 relative error; safe down to d = -1e6
        s = 0.0
        for d in ds
            s += exp(d - md)
        end
        return md + log(s)
    end
    S = 0.0
    for d in ds
        S += _bct_log1pexp(d)
    end
    return S > 37.0 ? S : log(expm1(S))
end

"""
    BCTNode

Node in a Bayesian Context Tree storing next-symbol empirical counts, child branches,
exact Krichevsky–Trofimov leaf marginal log-likelihood (`log_pe`), exact CTW/BCT weighted
marginal log-likelihood (`log_pw`), and exact MAP subtree log-likelihood (`log_pm`).
"""
mutable struct BCTNode
    counts::Vector{Float64}
    children::Dict{Int, BCTNode}
    log_pe::Float64
    log_pw::Float64
    log_pm::Float64
    map_stop::Bool
    depth::Int
end

BCTNode(A::Int, d::Int) = BCTNode(zeros(Float64, A), Dict{Int, BCTNode}(), 0.0, 0.0, 0.0, true, d)

"""
    BCTModel

Fitted univariate Bayesian Context Tree (Kontoyiannis et al. 2022) containing the exact
weighted marginal log-likelihood (`log_marginal_likelihood`, matching CRAN `BCT::CTW`),
MAP tree posterior probability (`map_posterior`, matching CRAN `BCT::BCT`), MAP depth,
and MAP leaf count.
"""
struct BCTModel
    root::BCTNode
    alphabet_size::Int
    depth::Int
    beta::Float64
    alpha::Float64
    n_obs::Int
    log_marginal_likelihood::Float64
    map_log_posterior::Float64
    map_posterior::Float64
    map_depth::Int
    map_n_leaves::Int
end

function Base.show(io::IO, m::BCTModel)
    @printf(io,
        "BCTModel(A=%d, D=%d, β=%.3f, n=%d | logML=%.4f, MAP_post=%.4f, MAP_depth=%d, leaves=%d)",
        m.alphabet_size, m.depth, m.beta, m.n_obs,
        m.log_marginal_likelihood, m.map_posterior, m.map_depth, m.map_n_leaves
    )
end

"""
    BCTTEResult

Full Bayesian posterior result for Coupled Single-Tree Bayesian Context Tree Transfer Entropy:
- `log_ml_self`, `log_ml_causal`, `log_bf10`, `pip`: exact KT/BCT marginal log-likelihoods
  for the disjoint hypotheses `H_0` (self-only `Y` context tree) vs `H_1` (interleaved
  causal trees that strictly include at least one `X`-split on observed `Y`-contexts),
  integrating out variable Markov depth `0..max_lag` and all Dirichlet leaf transition
  parameters (zero surrogates required). `log_bf10 = log_ml_causal - log_ml_self -> -∞`
  (`pip -> 0`) under any null (including i.i.d. and Markov-1 `Y`), and `-> +∞` (`pip -> 1`)
  under causal alternatives.
- `te_mean`, `te_median`, `ci_low`, `ci_high`, `se`, `draws`: coupled single-tree posterior
  distribution of order-`q` Arimoto–Rényi (exact Shannon at `q = 1`) Transfer Entropy,
  marginalizing each sampled causal tree `θ_1^(r)` over `X_past` so `Cov(H_0, H_1)` is
  preserved, leaf coarsening is invariant for all `q > 0`, and pruned `X`-trees yield exact `0.0`.
"""
struct BCTTEResult
    te_mean::Float64
    te_median::Float64
    ci_low::Float64
    ci_high::Float64
    se::Float64
    log_ml_self::Float64
    log_ml_causal::Float64
    log_bf10::Float64
    pip::Float64
    p_nonzero::Float64
    mean_depth_self::Float64
    mean_depth_causal::Float64
    map_depth_self::Int
    map_depth_causal::Int
    q::Float64
    h::Int
    max_lag::Int
    n_obs::Int
    level::Float64
    n_draws::Int
    reverse_te_mean::Float64
    reverse_log_bf10::Float64
    reverse_pip::Float64
    net_te_mean::Float64
    p_directional::Float64
    draws::Vector{Float64}
end

function Base.show(io::IO, r::BCTTEResult)
    @printf(io,
        "BCTTEResult(q=%.2f, h=%d, L=%d, n=%d | TE=%.4f, %.0f%% CI=[%.4f, %.4f], logBF=%.2f, PIP=%.4f, depth=%.2f%s)",
        r.q, r.h, r.max_lag, r.n_obs, r.te_mean, 100 * r.level, r.ci_low, r.ci_high,
        r.log_bf10, r.pip, r.mean_depth_causal,
        isnan(r.p_directional) ? "" : @sprintf(", P(X→Y>Y→X)=%.1f%%", 100 * r.p_directional)
    )
end

# Exact Krichevsky-Trofimov Dirichlet(α, ..., α) marginal log-likelihood at one context node
function _kt_log_pe(counts::Vector{Float64}, α::Float64)
    A = length(counts)
    M = sum(counts)
    M <= 0.0 && return 0.0
    s = _loggamma(A * α) - _loggamma(M + A * α)
    lg_a = _loggamma(α)
    @inbounds for j in 1:A
        c = counts[j]
        c > 0.0 && (s += _loggamma(c + α) - lg_a)
    end
    return s
end

function _fit_bct_trie(
    targets::Vector{Int},
    contexts::Vector{Vector{Int}},
    A::Int,
    D_max::Int;
    beta::Float64=0.5,
    alpha::Float64=0.5,
    branch_arity::Union{Int, Vector{Int}}=A,
)
    arity_at_depth = branch_arity isa Int ? fill(branch_arity, D_max) : branch_arity
    length(arity_at_depth) == D_max ||
        throw(DimensionMismatch("branch_arity vector length must equal D_max ($D_max)."))

    root = BCTNode(A, 0)
    @inbounds for (i, yval) in enumerate(targets)
        ctx = contexts[i]
        node = root
        node.counts[yval] += 1.0
        for d in 1:D_max
            sym = ctx[d]
            child = get!(node.children, sym) do
                BCTNode(A, d)
            end
            child.counts[yval] += 1.0
            node = child
        end
    end

    log_β = log(beta)
    log_1mβ = log(1.0 - beta)
    # Exact MAP value, depth, and leaf count of an unvisited (zero-count) subtree at each depth d.
    # For β < 0.5, an empty internal node prefers branching (e.g., 4 leaves at D=2, A=2, β=0.1).
    empty_pm = zeros(Float64, D_max + 1)
    empty_depth = Vector{Int}(undef, D_max + 1)
    empty_leaves = Vector{Int}(undef, D_max + 1)
    empty_depth[D_max + 1] = D_max
    empty_leaves[D_max + 1] = 1
    for d in (D_max - 1):-1:0
        ar = arity_at_depth[d + 1]
        lp_stop_e = log_β
        lp_branch_e = log_1mβ + ar * empty_pm[d + 2]
        if lp_stop_e >= lp_branch_e
            empty_pm[d + 1] = lp_stop_e
            empty_depth[d + 1] = d
            empty_leaves[d + 1] = 1
        else
            empty_pm[d + 1] = lp_branch_e
            empty_depth[d + 1] = empty_depth[d + 2]
            empty_leaves[d + 1] = ar * empty_leaves[d + 2]
        end
    end

    function recurse!(nd::BCTNode)
        nd.log_pe = _kt_log_pe(nd.counts, alpha)
        if nd.depth >= D_max
            nd.log_pw = nd.log_pe
            nd.log_pm = nd.log_pe
            nd.map_stop = true
        elseif isempty(nd.children)
            ar = arity_at_depth[nd.depth + 1]
            nd.log_pw = nd.log_pe
            lp_stop = log_β + nd.log_pe
            lp_branch = log_1mβ + ar * empty_pm[nd.depth + 2]
            nd.log_pm = max(lp_stop, lp_branch)
            nd.map_stop = lp_stop >= lp_branch
        else
            ar = arity_at_depth[nd.depth + 1]
            sum_pw = 0.0
            sum_pm = 0.0
            for ch in values(nd.children)
                recurse!(ch)
                sum_pw += ch.log_pw
                sum_pm += ch.log_pm
            end
            n_missing = max(0, ar - length(nd.children))
            sum_pm += n_missing * empty_pm[nd.depth + 2]
            nd.log_pw = _bct_logaddexp(log_β + nd.log_pe, log_1mβ + sum_pw)
            lp_stop = log_β + nd.log_pe
            lp_branch = log_1mβ + sum_pm
            if lp_stop >= lp_branch
                nd.log_pm = lp_stop
                nd.map_stop = true
            else
                nd.log_pm = lp_branch
                nd.map_stop = false
            end
        end
        return nothing
    end
    recurse!(root)

    function map_stats(nd::BCTNode)
        if nd.map_stop || nd.depth >= D_max
            return (nd.depth, 1)
        end
        ar = arity_at_depth[nd.depth + 1]
        n_missing = max(0, ar - length(nd.children))
        md = n_missing > 0 ? max(nd.depth, empty_depth[nd.depth + 2]) : nd.depth
        nl = n_missing * empty_leaves[nd.depth + 2]
        for ch in values(nd.children)
            cd, cl = map_stats(ch)
            md = max(md, cd)
            nl += cl
        end
        return (md, nl)
    end
    map_d, map_leaves = map_stats(root)
    return root, map_d, map_leaves
end

# Exact normalized marginal log-likelihood of the disjoint X-including model class
# H_1^{with X} = {T ∈ T_1 : at least one visited depth-1 Y-context branches on X_t}.
function _bct_log_ml_with_x(root1::BCTNode, beta::Float64)
    isempty(root1.children) && return -Inf
    log_β = log(beta)
    log_1mβ = log(1.0 - beta)
    n_vis = length(root1.children)
    La = 0.0
    ds = Vector{Float64}(undef, n_vis)
    idx = 0
    for ch in values(root1.children)
        idx += 1
        sum_pw = 0.0
        for gch in values(ch.children)
            sum_pw += gch.log_pw
        end
        a_v = log_β + ch.log_pe
        b_v = log_1mβ + sum_pw
        La += a_v
        ds[idx] = b_v - a_v
    end
    log_num = La + _bct_log_prod1p_minus1(ds)
    # Prior normalizing mass for "at least one visited depth-1 node branches": 1 - β^n_vis
    log_norm = log(-expm1(n_vis * log_β))
    return log_num - log_norm
end

"""
    fit_bct(s::AbstractVector{Int}; depth::Int=2, alphabet_size=nothing,
            beta=nothing, alpha::Real=0.5) -> BCTModel

Fit an exact univariate Bayesian Context Tree (Kontoyiannis et al. 2022) of maximum depth
`depth` to a discrete symbol sequence `s` (positive integers `1:A`). Uses observations
`1:depth` as initial context and evaluates the exact marginal likelihood over `(depth+1):length(s)`,
matching CRAN `BCT::CTW` (`log_marginal_likelihood`) and `BCT::BCT` (`map_posterior`) to ~1 ULP.

When `beta === nothing`, defaults to Kontoyiannis et al.'s `1 - 2^(-(A - 1))`.
"""
function fit_bct(
    s::AbstractVector{Int};
    depth::Int=2,
    alphabet_size::Union{Nothing, Int}=nothing,
    beta::Union{Nothing, Real}=nothing,
    alpha::Real=0.5,
)
    depth >= 0 || throw(ArgumentError("depth must be >= 0 (got $depth)."))
    af = Float64(alpha)
    (isfinite(af) && af > 0.0) || throw(ArgumentError("alpha must be finite and > 0."))
    T = length(s)
    T > depth || throw(ArgumentError("Sequence length ($T) must exceed depth ($depth)."))
    all(>(0), s) || throw(ArgumentError("Symbol sequence s must contain positive integers 1:A."))

    A = alphabet_size === nothing ? maximum(s) : alphabet_size
    A >= 2 || throw(ArgumentError("alphabet_size must be >= 2 (got $A)."))
    maximum(s) <= A || throw(ArgumentError("Symbol values exceed alphabet_size ($A)."))

    β = beta === nothing ? min(1.0 - 2.0^(-(A - 1)), 1.0 - 1e-12) : Float64(beta)
    (0.0 < β < 1.0) || throw(ArgumentError("beta must lie strictly in (0, 1) (got $β)."))

    n_obs = T - depth
    targets = Vector{Int}(undef, n_obs)
    contexts = Vector{Vector{Int}}(undef, n_obs)
    @inbounds for (i, t) in enumerate((depth + 1):T)
        targets[i] = s[t]
        contexts[i] = [s[t - d] for d in 1:depth]
    end

    root, map_d, map_leaves = _fit_bct_trie(targets, contexts, A, depth; beta=β, alpha=af, branch_arity=A)
    log_ml = root.log_pw
    map_log_post = root.log_pm - root.log_pw
    return BCTModel(root, A, depth, β, af, n_obs, log_ml, map_log_post, exp(map_log_post), map_d, map_leaves)
end

"""
    bct_log_marginal_likelihood(s::AbstractVector{Int}; depth::Int=2, alphabet_size=nothing,
                                beta=nothing, alpha::Real=0.5) -> Float64

Return the exact BCT/CTW weighted marginal log-likelihood `log P_w(s[(depth+1):end] | s[1:depth])`,
matching CRAN `BCT::CTW` to ~1 ULP.
"""
function bct_log_marginal_likelihood(
    s::AbstractVector{Int};
    depth::Int=2,
    alphabet_size::Union{Nothing, Int}=nothing,
    beta::Union{Nothing, Real}=nothing,
    alpha::Real=0.5,
)
    return fit_bct(s; depth=depth, alphabet_size=alphabet_size, beta=beta, alpha=alpha).log_marginal_likelihood
end

# Sampled posterior tree + leaf Dirichlet parameters
struct _SampledBCT
    is_leaf::Bool
    theta::Vector{Float64}
    children::Dict{Int, _SampledBCT}
end

function _sample_bct_tree(nd::BCTNode, A::Int, D_max::Int, beta::Float64, alpha::Float64, rng::AbstractRNG)
    function draw_theta(counts::Vector{Float64})
        th = Vector{Float64}(undef, A)
        s = 0.0
        @inbounds for j in 1:A
            g = _rand_gamma(rng, counts[j] + alpha)
            th[j] = g
            s += g
        end
        invs = 1.0 / max(s, 1e-300)
        @inbounds for j in 1:A
            th[j] *= invs
        end
        return th
    end

    if nd.depth >= D_max || isempty(nd.children)
        return _SampledBCT(true, draw_theta(nd.counts), Dict{Int, _SampledBCT}()), nd.depth
    end
    p_stop = clamp(exp(log(beta) + nd.log_pe - nd.log_pw), 0.0, 1.0)
    if rand(rng) < p_stop
        return _SampledBCT(true, draw_theta(nd.counts), Dict{Int, _SampledBCT}()), nd.depth
    else
        chs = Dict{Int, _SampledBCT}()
        max_d = nd.depth
        for (sym, ch) in nd.children
            sub_t, sub_d = _sample_bct_tree(ch, A, D_max, beta, alpha, rng)
            chs[sym] = sub_t
            max_d = max(max_d, sub_d)
        end
        return _SampledBCT(false, draw_theta(nd.counts), chs), max_d
    end
end

@inline function _lookup_bct_theta(st::_SampledBCT, ctx::Vector{Int})
    cur = st
    d = 1
    @inbounds while !cur.is_leaf && d <= length(ctx)
        nxt = get(cur.children, ctx[d], nothing)
        nxt === nothing && break
        cur = nxt
        d += 1
    end
    return cur.theta
end

# Sample only the posterior depth of a tree (avoids unused Dirichlet leaf draws for root0)
function _sample_bct_depth(nd::BCTNode, D_max::Int, beta::Float64, rng::AbstractRNG)
    if nd.depth >= D_max || isempty(nd.children)
        return nd.depth
    end
    p_stop = clamp(exp(log(beta) + nd.log_pe - nd.log_pw), 0.0, 1.0)
    if rand(rng) < p_stop
        return nd.depth
    end
    max_d = nd.depth
    for ch in values(nd.children)
        max_d = max(max_d, _sample_bct_depth(ch, D_max, beta, rng))
    end
    return max_d
end

# Exact coupled single-tree marginalized conditional Arimoto-Rényi (exact Shannon at q=1) TE
# from one causal draw `st1`. Using Arimoto conditional entropy guarantees:
#   1. Exact equality with Shannon TE at q = 1.
#   2. Strict invariance to leaf-merging / coarsening for ALL q > 0.
#   3. Non-negativity and exact 0.0 spike whenever X-splits are pruned (including near q = 1).
function _bct_coupled_te(
    st1::_SampledBCT,
    ctx_self::Vector{Vector{Int}},
    ctx_both::Vector{Vector{Int}},
    q::Float64,
    base::Float64,
)
    N = length(ctx_both)
    joint_map = Dict{Tuple{Vector{Int}, UInt}, Tuple{Int, Vector{Float64}}}()
    self_cnt  = Dict{Vector{Int}, Int}()
    self_sum  = Dict{Vector{Int}, Vector{Float64}}()
    A = 0

    for i in 1:N
        cs = ctx_self[i]
        cb = ctx_both[i]
        th = _lookup_bct_theta(st1, cb)
        A == 0 && (A = length(th))
        jk = (cs, objectid(th))
        if haskey(joint_map, jk)
            c, t = joint_map[jk]
            joint_map[jk] = (c + 1, t)
        else
            joint_map[jk] = (1, th)
        end
        self_cnt[cs] = get(self_cnt, cs, 0) + 1
        if haskey(self_sum, cs)
            self_sum[cs] .+= th
        else
            self_sum[cs] = copy(th)
        end
    end

    # Exact 0.0 spike whenever st1 uses zero X-splits on the observed Y-contexts
    length(joint_map) == length(self_cnt) && return 0.0

    n0 = length(self_cnt)
    pmf0 = Matrix{Float64}(undef, n0, A)
    w0 = Vector{Float64}(undef, n0)
    r = 0
    for (cs, cnt) in self_cnt
        r += 1
        w0[r] = Float64(cnt)
        th0 = self_sum[cs]
        inv_c = 1.0 / cnt
        @inbounds for j in 1:A
            pmf0[r, j] = th0[j] * inv_c
        end
    end

    n1 = length(joint_map)
    pmf1 = Matrix{Float64}(undef, n1, A)
    w1 = Vector{Float64}(undef, n1)
    r = 0
    for (cnt, th) in values(joint_map)
        r += 1
        w1[r] = Float64(cnt)
        @inbounds for j in 1:A
            pmf1[r, j] = th[j]
        end
    end

    h0 = arimoto_conditional_entropy(pmf0, q; weights=w0, base=base)
    h1 = arimoto_conditional_entropy(pmf1, q; weights=w1, base=base)
    return max(0.0, h0 - h1)
end

function _build_bct_te_data(sx::Vector{Int}, sy::Vector{Int}; h::Int=1, max_lag::Int=2, target_lag::Int=0)
    T = length(sy)
    t_start = max_lag + target_lag
    t_end = T - h
    targs = Int[]
    ctx_self = Vector{Int}[]
    ctx_both = Vector{Int}[]
    if t_end >= t_start
        @inbounds for t in t_start:t_end
            ok = sy[t + h] > 0
            if ok
                for d in 0:(max_lag - 1)
                    if sy[t - target_lag - d] <= 0 || sx[t - d] <= 0
                        ok = false; break
                    end
                end
            end
            ok || continue
            push!(targs, sy[t + h])
            cs = [sy[t - target_lag - d] for d in 0:(max_lag - 1)]
            cb = Vector{Int}(undef, 2 * max_lag)
            for d in 0:(max_lag - 1)
                cb[2d + 1] = sy[t - target_lag - d]
                cb[2d + 2] = sx[t - d]
            end
            push!(ctx_self, cs)
            push!(ctx_both, cb)
        end
    end
    Ay = isempty(targs) ? 1 : max(maximum(targs), maximum(sy))
    Ax = isempty(targs) ? 1 : max(1, maximum(sx))
    return targs, ctx_self, ctx_both, Ay, Ax
end

"""
    bct_te_uncertainty(x, y; q=1.0, h=1, max_lag=2, target_lag=0,
                       encoder=QuantileBins(3), encoder_y=encoder,
                       beta=0.5, alpha=0.5, level=0.95, n_draws=300,
                       prior_edge_prob=0.5, base=2.0, bidirectional=true,
                       rng=Random.default_rng()) -> BCTTEResult

Compute a fully Bayesian, variable-memory posterior distribution and exact surrogate-free
Bayes Factor for discrete Transfer Entropy (and order-`q` Arimoto–Rényi TE) using Coupled
Single-Tree Bayesian Context Trees (Papageorgiou & Kontoyiannis 2024):

1. Fits exact self-only context tree `M_0` (`Y_past` up to depth `max_lag`, arity `A_y`) and
   interleaved causal context tree `M_1` (`Y_t, X_t, Y_{t-1}, X_{t-1}, ...` up to depth
   `2 * max_lag`, alternating arities `A_y, A_x`).
2. Computes exact disjoint `log_bf10 = log P(D | H_1^{with X}) - log P_w(M_0)` and Posterior
   Inclusion Probability `pip`, where `H_1^{with X}` restricts `M_1` to trees that strictly
   include at least one `X`-split on observed `Y`-contexts (so `log_bf10 -> -∞`, `pip -> 0`
   under any null including i.i.d. and Markov-1 `Y`).
3. Samples exact posterior causal trees `(T_1^(r), θ_1^(r))` and evaluates conditional
   Arimoto–Rényi entropy (exact Shannon at `q = 1`) by marginalizing the **same** sampled
   `θ_1^(r)` over `X_past`, preserving `Cov(H_0, H_1)` and yielding an exact spike-and-slab
   posterior mass at `0.0` whenever `X`-splits are pruned.

Note: For multi-step horizons `h > 1`, overlapping `h`-step transitions are treated via a
composite (quasi-)likelihood rather than an exact joint likelihood; interpret `log_bf10`
and credible intervals at `h > 1` accordingly.
"""
function bct_te_uncertainty(
    x::AbstractVector,
    y::AbstractVector;
    q::Real=1.0,
    h::Int=1,
    max_lag::Int=2,
    target_lag::Int=0,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    beta::Real=0.5,
    alpha::Real=0.5,
    level::Real=0.95,
    n_draws::Int=300,
    prior_edge_prob::Real=0.5,
    base::Real=2.0,
    bidirectional::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base); lvl = Float64(level)
    β = Float64(beta); af = Float64(alpha); pe = Float64(prior_edge_prob)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    h >= 1 || throw(ArgumentError("h must be >= 1."))
    max_lag >= 1 || throw(ArgumentError("max_lag must be >= 1."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0."))
    (0.0 < β < 1.0) || throw(ArgumentError("beta must lie strictly in (0, 1)."))
    (isfinite(af) && af > 0.0) || throw(ArgumentError("alpha must be finite and > 0."))
    (0.0 < lvl < 1.0) || throw(ArgumentError("level must lie strictly in (0, 1)."))
    (0.0 < pe < 1.0) || throw(ArgumentError("prior_edge_prob must lie strictly in (0, 1)."))
    n_draws >= 10 || throw(ArgumentError("n_draws must be >= 10."))

    sx = encode(encoder, x)
    sy = encode(encoder_y, y)
    length(sx) == length(sy) || throw(DimensionMismatch("x and y must have equal length."))

    targs, ctx_self, ctx_both, Ay, Ax = _build_bct_te_data(sx, sy; h=h, max_lag=max_lag, target_lag=target_lag)
    n_obs = length(targs)
    if n_obs < 12
        return BCTTEResult(
            NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN,
            NaN, NaN, 0, 0, qf, h, max_lag, n_obs, lvl, n_draws,
            NaN, NaN, NaN, NaN, NaN, fill(NaN, n_draws),
        )
    end

    arity1 = [isodd(d) ? Ay : Ax for d in 1:(2 * max_lag)]
    root0, map_d0, _ = _fit_bct_trie(targs, ctx_self, Ay, max_lag;     beta=β, alpha=af, branch_arity=Ay)
    root1, map_d1, _ = _fit_bct_trie(targs, ctx_both, Ay, 2 * max_lag; beta=β, alpha=af, branch_arity=arity1)

    log_ml0 = root0.log_pw
    log_ml1 = _bct_log_ml_with_x(root1, β)
    log_bf10 = log_ml1 - log_ml0
    log_prior_odds = log(pe / (1.0 - pe))
    pip = 1.0 / (1.0 + exp(-clamp(log_bf10 + log_prior_odds, -40.0, 40.0)))

    draws = Vector{Float64}(undef, n_draws)
    d0s = Vector{Int}(undef, n_draws)
    d1s = Vector{Int}(undef, n_draws)
    for r in 1:n_draws
        d0s[r] = _sample_bct_depth(root0, max_lag, β, rng)
        st1, d1 = _sample_bct_tree(root1, Ay, 2 * max_lag, β, af, rng)
        d1s[r] = d1
        draws[r] = _bct_coupled_te(st1, ctx_self, ctx_both, qf, bf)
    end

    α2 = 0.5 * (1.0 - lvl)
    ci_lo = quantile(draws, α2)
    ci_hi = quantile(draws, 1.0 - α2)
    te_mean = mean(draws)
    te_med  = median(draws)
    se = std(draws)
    p_nz = mean(v -> abs(v) > 1e-12, draws)

    if bidirectional
        rev = bct_te_uncertainty(
            y, x; q=qf, h=h, max_lag=max_lag, target_lag=target_lag,
            encoder=encoder_y, encoder_y=encoder, beta=β, alpha=af, level=lvl,
            n_draws=n_draws, prior_edge_prob=pe, base=bf, bidirectional=false, rng=rng,
        )
        rev_mean = rev.te_mean
        rev_lbf  = rev.log_bf10
        rev_pip  = rev.pip
        net_mean = te_mean - rev_mean
        p_dir = mean(draws .> rev.draws)
    else
        rev_mean = NaN; rev_lbf = NaN; rev_pip = NaN; net_mean = NaN; p_dir = NaN
    end

    return BCTTEResult(
        te_mean, te_med, ci_lo, ci_hi, se, log_ml0, log_ml1, log_bf10, pip, p_nz,
        mean(d0s), mean(d1s), map_d0, map_d1, qf, h, max_lag, n_obs, lvl, n_draws,
        rev_mean, rev_lbf, rev_pip, net_mean, p_dir, draws,
    )
end
