# Automated Multivariate Causal Discovery under Latent Confounding
# (Arimoto–Rényi SVAR-FCI Partial Ancestral Graph Discovery)
#
# Implements:
#   1. `discover_pag_network`: Order-independent Arimoto–Rényi time-series SVAR-FCI
#      (Spirtes et al. 2000; Zhang 2008, Artificial Intelligence; Malinsky & Spirtes 2018,
#      UAI) returning a stationary finite-window Partial Ancestral Graph
#      (`PAGDiscoveryResult`) over lags `0:max_lag` without assuming causal sufficiency
#      (assuming no selection bias):
#      - Stage 1: Order-independent time-window PC-stable skeleton search over the unified
#        lag window `0:max_lag` for both contemporaneous `(i, 0) — (j, 0)` and lagged
#        `(i, τ) — (j, 0)` pairs (including self-lags for TE conditioning without blindly
#        forcing autolags at `p = 0`), caching canonical CI queries and selecting the
#        highest-p separating set per cardinality for permutation equivariance.
#      - Stage 2: Preliminary standard-R0 collider orientation + exhaustive Possible-D-Sep
#        (PDS) refinement (`use_pds = true`) from both endpoints (reusing the canonical CI
#        cache without invalid neighborhood-exclusion shortcuts).
#      - Stage 3: Joint or separate BH / BY / Holm multiplicity adjustment over cross-node
#        lagged links and contemporaneous pairs (autolags adjusted independently).
#      - Stage 4: Zhang (2008) FCI orientation rules without selection bias (R0–R4, R8–R10)
#        with temporal ordering (lagged target always `:arrow`), stationary repeating-window
#        propagation, certified non-collider guards across R1/R3/R9/R10, simple-path
#        enforcement & conflict quarantining in R9/R10, conservative explaining-away
#        verification in R0 and R4 (`collider_rule = :conservative`), and simultaneous-
#        snapshot updates to fixed point.
#   2. `simulate_latent_var_network`: Stationary linear/nonlinear/heteroscedastic SVAR
#      generator with explicit observed and latent (marginalized) variables.
#   3. `pag_graph_metrics`: Skeleton F1/SHD, definite ancestral (`-->`) accuracy, definite
#      bidirected (`<->`) detection, and contemporaneous/lagged endpoint-mark metrics.
#   4. `pag_edge_string`: Canonical per-endpoint PAG edge formatter (`-->`, `o->`, `<->`,
#      `o-o`, `---`, `x->`, `x-x`, etc.).

"""
    pag_edge_string(src_mark::Symbol, tgt_mark::Symbol) -> String

Format a pair of PAG endpoint marks (`:tail`, `:arrow`, `:circle`, `:conflict`, `:none`)
into a canonical per-endpoint edge symbol (`"-->"`, `"o->"`, `"<->"`, `"o-o"`, `"---"`,
`"<--"`, `"<-o"`, `"x->"`, `"x-x"`, or `""` when either endpoint is `:none`).
"""
function pag_edge_string(src_mark::Symbol, tgt_mark::Symbol)
    (src_mark === :none || tgt_mark === :none) && return ""
    left = src_mark === :tail ? "-" :
           src_mark === :arrow ? "<" :
           src_mark === :circle ? "o" :
           src_mark === :conflict ? "x" : "?"
    right = tgt_mark === :tail ? "-" :
            tgt_mark === :arrow ? ">" :
            tgt_mark === :circle ? "o" :
            tgt_mark === :conflict ? "x" : "?"
    return left * "-" * right
end

"""
    PAGDiscoveryResult

Output of `discover_pag_network` (Arimoto–Rényi SVAR-FCI Partial Ancestral Graph discovery
over the stationary time window `0:max_lag`, without assuming causal sufficiency or
selection bias):

- `names`: observed node labels of length `M`
- `te`, `te_debiased`, `pvalue`, `pvalue_adj`: `M × M × max_lag` lagged conditional
  Arimoto–Rényi TE tensors (entry `[i, j, τ]` is `(i, t-τ) — (j, t)`)
- `lag_src_mark`, `lag_tgt_mark`: `M × M × max_lag` endpoint marks (`:none`, `:circle`,
  `:tail`, `:arrow`, `:conflict`) at the lagged source `(i, t-τ)` and target `(j, t)`.
  By temporal precedence, `lag_tgt_mark[i, j, τ]` is `:arrow` whenever the edge is present,
  while `lag_src_mark[i, j, τ]` resolves to:
  - `:tail` (`-->`): definite ancestral direction (`i` is an ancestor of `j`; may be
    indirect and does not rule out additional latent confounding unless the edge is visible),
  - `:arrow` (`<->`): neither endpoint is an ancestor of the other (consistent with a latent
    common cause or an observed common cause acting beyond `max_lag`),
  - `:circle` (`o->`): `j` is not an ancestor of `i`; source ancestry unresolved.
- `contemp_te`, `contemp_te_debiased`, `contemp_pvalue`, `contemp_pvalue_adj`: `M × M`
  contemporaneous (`τ = 0`) matrices (`NaN` when `include_contemporaneous = false` or untestable)
- `contemp_mark`: `M × M` PAG endpoint-mark matrix at lag 0 using the standard FCI
  convention that `contemp_mark[i, j]` is the mark at endpoint `j` on the edge between
  `i` and `j`:
  - `i --> j` ⟺ `contemp_mark[j, i] === :tail && contemp_mark[i, j] === :arrow`
  - `i o-> j` ⟺ `contemp_mark[j, i] === :circle && contemp_mark[i, j] === :arrow`
  - `i <-> j` ⟺ `contemp_mark[j, i] === :arrow && contemp_mark[i, j] === :arrow`
  - `i o-o j` ⟺ `contemp_mark[j, i] === :circle && contemp_mark[i, j] === :circle`
- `summary_te`, `summary_pvalue`, `summary_pvalue_adj`, `best_lag`: `M × M` off-diagonal
  pair-level association summary matrices (`summary_te` is `NaN` and `best_lag == -1` when
  a pair is completely untestable; `summary_pvalue` is the raw Simes combination across
  candidate lags, while `summary_pvalue_adj` is the adjusted p-value at `best_lag`)
- `definite_causal`: `M × M` `BitMatrix` (`i --> j` definite ancestral link at any lag `0:max_lag`)
- `possible_causal`: `M × M` `BitMatrix` (`i --> j`, `i o-> j`, or `i o-o j` at any lag)
- `latent_confounded`: symmetric `M × M` `BitMatrix` (definite `i <-> j` at any lag)
- `skeleton`: symmetric `M × M` `BitMatrix` of any significant adjacency between `i` and `j`
- `autolag_te`, `autolag_pvalue`, `autolag_pvalue_adj`: `M × max_lag` self-lag diagnostics
- `n_pds_pruned`: count of edges removed during the Possible-D-Sep (PDS) refinement pass
- `q`, `max_lag`, `method`, `alpha`, `pc_alpha`, `adjust`, `adjust_scope`, `collider_rule`,
  `use_pds`, `include_contemporaneous`, `n_eff`, `n_tests`, `base`: provenance metadata
  (`n_eff` is the nominal complete-row count after `max_lag`; `n_tests` counts unique
  canonical CI queries evaluated)
"""
struct PAGDiscoveryResult
    names::Vector{String}
    te::Array{Float64, 3}
    te_debiased::Array{Float64, 3}
    pvalue::Array{Float64, 3}
    pvalue_adj::Array{Float64, 3}
    lag_src_mark::Array{Symbol, 3}
    lag_tgt_mark::Array{Symbol, 3}
    contemp_te::Matrix{Float64}
    contemp_te_debiased::Matrix{Float64}
    contemp_pvalue::Matrix{Float64}
    contemp_pvalue_adj::Matrix{Float64}
    contemp_mark::Matrix{Symbol}
    summary_te::Matrix{Float64}
    summary_pvalue::Matrix{Float64}
    summary_pvalue_adj::Matrix{Float64}
    best_lag::Matrix{Int}
    definite_causal::BitMatrix
    possible_causal::BitMatrix
    latent_confounded::BitMatrix
    skeleton::BitMatrix
    autolag_te::Matrix{Float64}
    autolag_pvalue::Matrix{Float64}
    autolag_pvalue_adj::Matrix{Float64}
    n_pds_pruned::Int
    q::Float64
    max_lag::Int
    method::Symbol
    alpha::Float64
    pc_alpha::Float64
    adjust::Symbol
    adjust_scope::Symbol
    collider_rule::Symbol
    use_pds::Bool
    include_contemporaneous::Bool
    n_eff::Int
    n_tests::Int
    base::Float64
    include_autolags::Bool
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}
    has_sepsets::Bool
end

# Backward-compatible 37-argument constructor (for synthetic oracle fixtures)
function PAGDiscoveryResult(
    names::Vector{String},
    te::Array{Float64, 3}, te_debiased::Array{Float64, 3},
    pvalue::Array{Float64, 3}, pvalue_adj::Array{Float64, 3},
    lag_src_mark::Array{Symbol, 3}, lag_tgt_mark::Array{Symbol, 3},
    contemp_te::Matrix{Float64}, contemp_te_debiased::Matrix{Float64},
    contemp_pvalue::Matrix{Float64}, contemp_pvalue_adj::Matrix{Float64},
    contemp_mark::Matrix{Symbol},
    summary_te::Matrix{Float64}, summary_pvalue::Matrix{Float64},
    summary_pvalue_adj::Matrix{Float64}, best_lag::Matrix{Int},
    definite_causal::BitMatrix, possible_causal::BitMatrix,
    latent_confounded::BitMatrix, skeleton::BitMatrix,
    autolag_te::Matrix{Float64}, autolag_pvalue::Matrix{Float64},
    autolag_pvalue_adj::Matrix{Float64},
    n_pds_pruned::Int, q::Float64, max_lag::Int, method::Symbol,
    alpha::Float64, pc_alpha::Float64, adjust::Symbol, adjust_scope::Symbol,
    collider_rule::Symbol, use_pds::Bool, include_contemporaneous::Bool,
    n_eff::Int, n_tests::Int, base::Float64,
)
    return PAGDiscoveryResult(
        names, te, te_debiased, pvalue, pvalue_adj, lag_src_mark, lag_tgt_mark,
        contemp_te, contemp_te_debiased, contemp_pvalue, contemp_pvalue_adj, contemp_mark,
        summary_te, summary_pvalue, summary_pvalue_adj, best_lag,
        definite_causal, possible_causal, latent_confounded, skeleton,
        autolag_te, autolag_pvalue, autolag_pvalue_adj,
        n_pds_pruned, q, max_lag, method, alpha, pc_alpha, adjust, adjust_scope,
        collider_rule, use_pds, include_contemporaneous, n_eff, n_tests, base,
        true,
        Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
        Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
        false,
    )
end

function Base.show(io::IO, r::PAGDiscoveryResult)
    M = length(r.names)
    n_def = count(r.definite_causal)
    n_lat = count(i < j && r.latent_confounded[i, j] for i in 1:M, j in 1:M)
    # Count unordered uncertain pairs (pairs adjacent in skeleton with no definite or latent edge)
    n_unc = 0
    for i in 1:M, j in (i + 1):M
        if r.skeleton[i, j] && !r.latent_confounded[i, j] &&
           !r.definite_causal[i, j] && !r.definite_causal[j, i]
            n_unc += 1
        end
    end
    @printf(io,
            "PAGDiscoveryResult(SVAR-FCI, M=%d, max_lag=%d, method=:%s, q=%.2f, α=%.3g [%s/%s] | %d definite -->, %d bidirected <->, %d uncertain pairs, %d PDS pruned, %d CI queries)",
            M, r.max_lag, String(r.method), r.q, r.alpha, String(r.adjust), String(r.adjust_scope),
            n_def, n_lat, n_unc, r.n_pds_pruned, r.n_tests)
end

# -------------------------------------------------------------------------
# Internal Time-Window Graph Helpers (Stationary Repeating Window 0:L)
# -------------------------------------------------------------------------

@inline function _win_adjacent(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)
    u == v && return false
    i, lu = u; j, lv = v
    if lu == lv
        return adj0[i, j]
    elseif lu > lv
        dt = lu - lv
        return dt <= L && adj_lag[i, j, dt]
    else
        dt = lv - lu
        return dt <= L && adj_lag[j, i, dt]
    end
end

# Mark at endpoint `v` on edge (u, v) in the repeating window graph
@inline function _win_mark(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)
    u == v && return :none
    i, lu = u; j, lv = v
    if lu == lv
        return cm[i, j]
    elseif lu > lv
        dt = lu - lv
        return dt <= L ? ltgt[i, j, dt] : :none
    else
        dt = lv - lu
        return dt <= L ? lsrc[j, i, dt] : :none
    end
end

# True if either endpoint of edge (u, v) is marked :conflict
@inline function _win_is_conflicted(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)
    return _win_mark(cm, lsrc, ltgt, u, v, L) === :conflict ||
           _win_mark(cm, lsrc, ltgt, v, u, L) === :conflict
end

# Look up explicit separating set for non-adjacent window pair (u, v), translated by min(lu, lv)
function _win_sepset(
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)
    i, lu = u; j, lv = v
    if lu == lv
        key = i < j ? (i, j) : (j, i)
        haskey(sepset0, key) || return nothing
        return [(w, ell + lu) for (w, ell) in sepset0[key]]
    elseif lu > lv
        dt = lu - lv
        (dt <= L && haskey(sepset_lag, (i, j, dt))) || return nothing
        return [(w, ell + lv) for (w, ell) in sepset_lag[(i, j, dt)]]
    else
        dt = lv - lu
        (dt <= L && haskey(sepset_lag, (j, i, dt))) || return nothing
        return [(w, ell + lu) for (w, ell) in sepset_lag[(j, i, dt)]]
    end
end

# Certified non-collider predicate: a and c are non-adjacent, have an explicitly recorded
# separating set from CI testing (not merely dropped by multiplicity adjustment), and b ∈ sepset(a, c).
@inline function _certified_noncollider(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    a::Tuple{Int, Int},
    b::Tuple{Int, Int},
    c::Tuple{Int, Int},
    L::Int,
)
    _win_adjacent(adj0, adj_lag, a, c, L) && return false
    sep = _win_sepset(sepset0, sepset_lag, a, c, L)
    return sep !== nothing && (b in sep)
end

# Positive predicate for a potentially directed, conflict-free edge step u *-* v (u -> v allowed):
# mark at u must be :circle or :tail, and mark at v must be :circle or :arrow.
@inline function _pd_step(m_at_u::Symbol, m_at_v::Symbol)
    return (m_at_u === :circle || m_at_u === :tail) &&
           (m_at_v === :circle || m_at_v === :arrow)
end

# All window neighbors of vertex u = (node, lag) strictly within lag window 0:L
function _win_neighbors(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    u::Tuple{Int, Int},
    M::Int,
    L::Int,
)
    i, lu = u
    nbrs = Tuple{Int, Int}[]
    # Contemporaneous neighbors at lag lu
    for k in 1:M
        (k != i && adj0[i, k]) && push!(nbrs, (k, lu))
    end
    # Past neighbors (k, lu + dt) -> (i, lu) within 0:L
    for dt in 1:(L - lu), k in 1:M
        adj_lag[k, i, dt] && push!(nbrs, (k, lu + dt))
    end
    # Future neighbors (i, lu) -> (k, lu - dt) within 0:L
    for dt in 1:lu, k in 1:M
        adj_lag[i, k, dt] && push!(nbrs, (k, lu - dt))
    end
    return nbrs
end

# Possible-D-Sep(u, v) in the preliminary oriented window graph 0:L:
# All vertices w != u, v reachable from u via an undirected path where every consecutive
# triple (x, y, z) is either a collider (x *-> y <-* z) or a triangle (x adjacent to z).
function _possible_d_sep(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    M::Int,
    L::Int,
)
    pds = Set{Tuple{Int, Int}}()
    visited_edges = Set{Tuple{Tuple{Int, Int}, Tuple{Int, Int}}}()
    queue = Tuple{Tuple{Int, Int}, Tuple{Int, Int}}[]
    head = 1

    # Cache neighborhood lookups on the fixed snapshot
    nbr_cache = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    get_nbrs(w) = get!(nbr_cache, w) do
        _win_neighbors(adj0, adj_lag, w, M, L)
    end

    for nbr in get_nbrs(u)
        nbr == v && continue
        push!(pds, nbr)
        e = (u, nbr)
        push!(visited_edges, e)
        push!(queue, e)
    end

    while head <= length(queue)
        prev, curr = queue[head]
        head += 1
        for nxt in get_nbrs(curr)
            (nxt == prev || nxt == u || nxt == v) && continue
            is_coll = (_win_mark(cm, lsrc, ltgt, prev, curr, L) === :arrow) &&
                      (_win_mark(cm, lsrc, ltgt, nxt, curr, L) === :arrow)
            is_tri = _win_adjacent(adj0, adj_lag, prev, nxt, L)
            if is_coll || is_tri
                push!(pds, nxt)
                e = (curr, nxt)
                if !(e in visited_edges)
                    push!(visited_edges, e)
                    push!(queue, e)
                end
            end
        end
    end
    delete!(pds, u)
    delete!(pds, v)
    return collect(pds)
end

# Find first steps `first_v` of SIMPLE, conflict-free, certified-uncovered potentially
# directed (p.d.) paths from `start` to `goal` (used by Zhang 2008 R9 and R10).
# - Every step obeys `_pd_step` (rejecting `:conflict` and `:none`).
# - Every internal triple (prev, curr, nxt) satisfies `_certified_noncollider` (ensuring
#   both uncoveredness and certified non-collider status under conservative / BH filtering).
# - Enforces simple paths via path-local vertex membership (`!(nxt in path)`), preventing
#   repeated-vertex walks from producing false witnesses.
function _find_uncovered_pd_first_steps(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    start::Tuple{Int, Int},
    goal::Tuple{Int, Int},
    M::Int,
    L::Int;
    max_depth::Int = 0,
    require_first_certified_noncollider_with_goal::Bool = false,
)
    first_steps = Tuple{Int, Int}[]
    dep_cap = max_depth <= 0 ? (M * (L + 1)) : max_depth

    for first_v in _win_neighbors(adj0, adj_lag, start, M, L)
        first_v == goal && continue
        if require_first_certified_noncollider_with_goal &&
           !_certified_noncollider(adj0, adj_lag, sepset0, sepset_lag, first_v, start, goal, L)
            continue
        end
        m_back = _win_mark(cm, lsrc, ltgt, first_v, start, L)
        m_fwd  = _win_mark(cm, lsrc, ltgt, start, first_v, L)
        _pd_step(m_back, m_fwd) || continue

        # DFS with explicit simple-path stack (no repeated vertices!)
        found = false
        path = Tuple{Int, Int}[start, first_v]
        function _dfs(prev::Tuple{Int, Int}, curr::Tuple{Int, Int}, dep::Int)
            found && return
            if curr == goal
                found = true
                return
            end
            dep >= dep_cap && return
            for nxt in _win_neighbors(adj0, adj_lag, curr, M, L)
                (nxt in path) && continue
                _certified_noncollider(adj0, adj_lag, sepset0, sepset_lag, prev, curr, nxt, L) || continue
                mb = _win_mark(cm, lsrc, ltgt, nxt, curr, L)
                mf = _win_mark(cm, lsrc, ltgt, curr, nxt, L)
                _pd_step(mb, mf) || continue
                if nxt == goal
                    found = true
                    return
                end
                push!(path, nxt)
                _dfs(curr, nxt, dep + 1)
                pop!(path)
                found && return
            end
        end
        _dfs(start, first_v, 1)
        found && push!(first_steps, first_v)
    end
    return first_steps
end

# Canonical CI query evaluation helper for an arbitrary window pair (a, c) + conditioning set S.
# Translates (a, c, S) by min(a[2], c[2]) so the later endpoint sits at lag 0.
function _eval_window_ci(
    ci_eval::Function,
    a::Tuple{Int, Int},
    c::Tuple{Int, Int},
    S::Vector{Tuple{Int, Int}},
)
    ia, la = a; ic, lc = c
    if la == lc
        conds = Tuple{Int, Int}[]
        seen = Set{Tuple{Int, Int}}()
        for (w, ell) in S
            ell - la >= 0 || return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
            p = (w, ell - la)
            if !(p in seen); push!(seen, p); push!(conds, p); end
        end
        return ci_eval(ia, 0, ic, conds; symmetric = true)
    elseif la > lc
        conds = Tuple{Int, Int}[]
        seen = Set{Tuple{Int, Int}}()
        for (w, ell) in S
            ell - lc >= 0 || return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
            p = (w, ell - lc)
            if !(p in seen); push!(seen, p); push!(conds, p); end
        end
        return ci_eval(ia, la - lc, ic, conds; symmetric = false)
    else
        conds = Tuple{Int, Int}[]
        seen = Set{Tuple{Int, Int}}()
        for (w, ell) in S
            ell - la >= 0 || return (te = NaN, te_deb = NaN, pval = NaN, testable = false)
            p = (w, ell - la)
            if !(p in seen); push!(seen, p); push!(conds, p); end
        end
        return ci_eval(ic, lc - la, ia, conds; symmetric = false)
    end
end

# Conservative explaining-away check: returns true iff adding `b` to `sep` breaks independence
# between `a` and `c` (or `b` is strictly in the future of both `a` and `c`, where temporal
# precedence alone forces a collider).
function _confirm_collider_ci(
    ci_eval::Union{Nothing, Function},
    a::Tuple{Int, Int},
    b::Tuple{Int, Int},
    c::Tuple{Int, Int},
    sep::Vector{Tuple{Int, Int}},
    alpha_confirm::Float64,
    collider_rule::Symbol,
)
    collider_rule === :standard && return true
    b[2] < min(a[2], c[2]) && return true
    ci_eval === nothing && return true
    S_plus = copy(sep)
    !(b in S_plus) && push!(S_plus, b)
    r = _eval_window_ci(ci_eval, a, c, S_plus)
    return r.testable && isfinite(r.pval) && (r.pval <= alpha_confirm)
end

# Run Zhang (2008) Rule R0 on a time-window skeleton.
# Returns (contemp_mark, lag_src_mark, lag_tgt_mark) initialized to o-o / o-> plus R0 arrowheads.
function _apply_pag_r0(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    ci_eval::Union{Nothing, Function},
    alpha_confirm::Float64,
    collider_rule::Symbol,
    M::Int,
    L::Int,
)
    cm = fill(:none, M, M)
    lsrc = fill(:none, M, M, L)
    ltgt = fill(:none, M, M, L)

    for i in 1:M, j in (i + 1):M
        if adj0[i, j]
            cm[i, j] = :circle
            cm[j, i] = :circle
        end
    end
    for i in 1:M, j in 1:M, lag in 1:L
        if adj_lag[i, j, lag]
            lsrc[i, j, lag] = :circle
            ltgt[i, j, lag] = :arrow # Temporal precedence: future cannot cause past
        end
    end

    arrow_c = falses(M, M)
    arrow_lsrc = falses(M, M, L)

    function _vote_arrow!(u::Tuple{Int, Int}, v::Tuple{Int, Int})
        iu, lu = u; iv, lv = v
        if lu == lv
            arrow_c[iu, iv] = true
        elseif lu < lv
            dt = lv - lu
            dt <= L && (arrow_lsrc[iv, iu, dt] = true)
        end
    end

    verts = [(i, ell) for ell in 0:L for i in 1:M]
    for b in verts
        nbrs_b = _win_neighbors(adj0, adj_lag, b, M, L)
        nb = length(nbrs_b)
        nb < 2 && continue
        for p1 in 1:(nb - 1), p2 in (p1 + 1):nb
            a = nbrs_b[p1]; c = nbrs_b[p2]
            min(a[2], b[2], c[2]) == 0 || continue
            _win_adjacent(adj0, adj_lag, a, c, L) && continue
            sep = _win_sepset(sepset0, sepset_lag, a, c, L)
            sep === nothing && continue
            (b in sep) && continue
            if _confirm_collider_ci(ci_eval, a, b, c, sep, alpha_confirm, collider_rule)
                _vote_arrow!(a, b)
                _vote_arrow!(c, b)
            end
        end
    end

    for i in 1:M, j in 1:M
        (i != j && adj0[i, j] && arrow_c[i, j]) && (cm[i, j] = :arrow)
    end
    for i in 1:M, j in 1:M, lag in 1:L
        (adj_lag[i, j, lag] && arrow_lsrc[i, j, lag]) && (lsrc[i, j, lag] = :arrow)
    end

    return cm, lsrc, ltgt
end

# Run Zhang (2008) complete FCI orientation rules without selection bias (R1–R4, R8–R10)
# with simultaneous immutable snapshots per sweep, certified non-collider guards across
# R1/R3/R9/R10, conservative explaining-away verification on R4's collider branch,
# simple-path & conflict-quarantine enforcement, and defensive fixed-point iteration.
function _apply_pag_closure!(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    collider_rule::Symbol,
    M::Int,
    L::Int;
    ci_eval::Union{Nothing, Function} = nothing,
    alpha_confirm::Float64 = 0.05,
    max_disc_len::Int = 0,
    max_pd_len::Int = 0,
)
    verts = [(i, ell) for ell in 0:L for i in 1:M]
    disc_cap = max_disc_len <= 0 ? (M * (L + 1)) : max_disc_len
    max_iters = 2 * M * M * (L + 1) + 10
    changed = true
    iter = 0

    while changed && iter < max_iters
        changed = false
        iter += 1

        cm_s = copy(cm)
        lsrc_s = copy(lsrc)
        ltgt_s = copy(ltgt)

        prop_c_arrow = falses(M, M)
        prop_c_tail  = falses(M, M)
        prop_lsrc_arrow = falses(M, M, L)
        prop_lsrc_tail  = falses(M, M, L)

        function _propose!(u::Tuple{Int, Int}, v::Tuple{Int, Int}, mark::Symbol)
            iu, lu = u; iv, lv = v
            if lu == lv
                if mark === :arrow
                    prop_c_arrow[iu, iv] = true
                elseif mark === :tail
                    prop_c_tail[iu, iv] = true
                end
            elseif lu < lv
                dt = lv - lu
                if dt <= L
                    if mark === :arrow
                        prop_lsrc_arrow[iv, iu, dt] = true
                    elseif mark === :tail
                        prop_lsrc_tail[iv, iu, dt] = true
                    end
                end
            end
        end

        # --- R1: a *-> b o-* c, certified non-collider (a, b, c) => b --> c ---
        for b in verts
            nbrs_b = _win_neighbors(adj0, adj_lag, b, M, L)
            for a in nbrs_b
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, b, L) && continue
                _win_mark(cm_s, lsrc_s, ltgt_s, a, b, L) === :arrow || continue
                for c in nbrs_b
                    (c == a) && continue
                    min(a[2], b[2], c[2]) == 0 || continue
                    _win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, c, L) && continue
                    _win_mark(cm_s, lsrc_s, ltgt_s, c, b, L) === :circle || continue
                    b[2] >= c[2] || continue
                    _certified_noncollider(adj0, adj_lag, sepset0, sepset_lag, a, b, c, L) || continue
                    _propose!(c, b, :tail)
                    _propose!(b, c, :arrow)
                end
            end
        end

        # --- R2: (a --> b *-> c  OR  a *-> b --> c) AND a *-o c => a *-> c ---
        # Canonical shift check includes ALL three vertices (a, b, c) so b at lag 0 is never skipped!
        for a in verts, c in _win_neighbors(adj0, adj_lag, a, M, L)
            _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, c, L) && continue
            _win_mark(cm_s, lsrc_s, ltgt_s, a, c, L) === :circle || continue
            for b in _win_neighbors(adj0, adj_lag, a, M, L)
                (b == c || !_win_adjacent(adj0, adj_lag, b, c, L)) && continue
                min(a[2], b[2], c[2]) == 0 || continue
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, b, L) && continue
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, c, L) && continue
                ab_dir = (_win_mark(cm_s, lsrc_s, ltgt_s, b, a, L) === :tail) &&
                         (_win_mark(cm_s, lsrc_s, ltgt_s, a, b, L) === :arrow)
                bc_arr = (_win_mark(cm_s, lsrc_s, ltgt_s, b, c, L) === :arrow)
                ab_arr = (_win_mark(cm_s, lsrc_s, ltgt_s, a, b, L) === :arrow)
                bc_dir = (_win_mark(cm_s, lsrc_s, ltgt_s, c, b, L) === :tail) &&
                         (_win_mark(cm_s, lsrc_s, ltgt_s, b, c, L) === :arrow)
                if (ab_dir && bc_arr) || (ab_arr && bc_dir)
                    _propose!(a, c, :arrow)
                    break
                end
            end
        end

        # --- R3: a *-> b <-* c (certified non-collider a-d-c), a *-o d o-* c, d *-o b => d *-> b ---
        for b in verts
            nbrs_b = _win_neighbors(adj0, adj_lag, b, M, L)
            arr_into_b = [x for x in nbrs_b if !_win_is_conflicted(cm_s, lsrc_s, ltgt_s, x, b, L) &&
                                               _win_mark(cm_s, lsrc_s, ltgt_s, x, b, L) === :arrow]
            length(arr_into_b) < 2 && continue
            circ_into_b = [d for d in nbrs_b if !_win_is_conflicted(cm_s, lsrc_s, ltgt_s, d, b, L) &&
                                                _win_mark(cm_s, lsrc_s, ltgt_s, d, b, L) === :circle]
            isempty(circ_into_b) && continue
            for d in circ_into_b
                for p1 in 1:(length(arr_into_b) - 1), p2 in (p1 + 1):length(arr_into_b)
                    a = arr_into_b[p1]; c = arr_into_b[p2]
                    (a == d || c == d) && continue
                    (_win_adjacent(adj0, adj_lag, a, d, L) && _win_adjacent(adj0, adj_lag, c, d, L)) || continue
                    _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, d, L) && continue
                    _win_is_conflicted(cm_s, lsrc_s, ltgt_s, c, d, L) && continue
                    _certified_noncollider(adj0, adj_lag, sepset0, sepset_lag, a, d, c, L) || continue
                    if _win_mark(cm_s, lsrc_s, ltgt_s, a, d, L) === :circle &&
                       _win_mark(cm_s, lsrc_s, ltgt_s, c, d, L) === :circle
                        _propose!(d, b, :arrow)
                        break
                    end
                end
            end
        end

        # --- R4 (Discriminating Path Rule, Zhang 2008): ---
        # Path p = <d, ..., a, b, c> where d and c are non-adjacent (with explicit sepset),
        # every internal vertex q between d and b is a collider on p AND a parent (q --> c),
        # and b o-* c. If b ∈ sepset(d, c) => b --> c; else (confirmed under conservative) => a <-> b <-> c!
        for c in verts
            nbrs_c = _win_neighbors(adj0, adj_lag, c, M, L)
            parents_c = Set(q for q in nbrs_c if
                            !_win_is_conflicted(cm_s, lsrc_s, ltgt_s, q, c, L) &&
                            _win_mark(cm_s, lsrc_s, ltgt_s, c, q, L) === :tail &&
                            _win_mark(cm_s, lsrc_s, ltgt_s, q, c, L) === :arrow)
            isempty(parents_c) && continue

            for b in nbrs_c
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, c, L) && continue
                _win_mark(cm_s, lsrc_s, ltgt_s, c, b, L) === :circle || continue

                # Backtracking DFS along collider parents of c (zero per-step vector copies!)
                path_vec = Tuple{Int, Int}[c, b]
                for a in _win_neighbors(adj0, adj_lag, b, M, L)
                    (a == c || !(a in parents_c)) && continue
                    _win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, a, L) && continue
                    _win_mark(cm_s, lsrc_s, ltgt_s, b, a, L) === :arrow || continue
                    push!(path_vec, a)

                    function _r4_dfs(curr::Tuple{Int, Int}, first_a::Tuple{Int, Int}, dep::Int)
                        dep > disc_cap && return
                        for prev_v in _win_neighbors(adj0, adj_lag, curr, M, L)
                            (prev_v in path_vec) && continue
                            _win_is_conflicted(cm_s, lsrc_s, ltgt_s, prev_v, curr, L) && continue
                            _win_mark(cm_s, lsrc_s, ltgt_s, prev_v, curr, L) === :arrow || continue
                            if !_win_adjacent(adj0, adj_lag, prev_v, c, L)
                                sep = _win_sepset(sepset0, sepset_lag, prev_v, c, L)
                                sep === nothing && continue
                                if b in sep
                                    if b[2] >= c[2]
                                        _propose!(c, b, :tail)
                                        _propose!(b, c, :arrow)
                                    end
                                elseif _confirm_collider_ci(ci_eval, prev_v, b, c, sep, alpha_confirm, collider_rule)
                                    _propose!(first_a, b, :arrow)
                                    _propose!(b, first_a, :arrow)
                                    _propose!(b, c, :arrow)
                                    _propose!(c, b, :arrow)
                                end
                            elseif (prev_v in parents_c) && (_win_mark(cm_s, lsrc_s, ltgt_s, curr, prev_v, L) === :arrow)
                                push!(path_vec, prev_v)
                                _r4_dfs(prev_v, first_a, dep + 1)
                                pop!(path_vec)
                            end
                        end
                    end

                    _r4_dfs(a, a, 2)
                    pop!(path_vec)
                end
            end
        end

        # --- R8: a --> b --> c AND a o-> c => a --> c (no selection bias) ---
        for a in verts, c in _win_neighbors(adj0, adj_lag, a, M, L)
            min(a[2], c[2]) == 0 || continue
            _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, c, L) && continue
            (_win_mark(cm_s, lsrc_s, ltgt_s, c, a, L) === :circle &&
             _win_mark(cm_s, lsrc_s, ltgt_s, a, c, L) === :arrow) || continue
            a[2] >= c[2] || continue
            for b in _win_neighbors(adj0, adj_lag, a, M, L)
                (b == c || !_win_adjacent(adj0, adj_lag, b, c, L)) && continue
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, b, L) && continue
                _win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, c, L) && continue
                ab_dir = (_win_mark(cm_s, lsrc_s, ltgt_s, b, a, L) === :tail) &&
                         (_win_mark(cm_s, lsrc_s, ltgt_s, a, b, L) === :arrow)
                bc_dir = (_win_mark(cm_s, lsrc_s, ltgt_s, c, b, L) === :tail) &&
                         (_win_mark(cm_s, lsrc_s, ltgt_s, b, c, L) === :arrow)
                if ab_dir && bc_dir
                    _propose!(c, a, :tail)
                    break
                end
            end
        end

        # --- R9: a o-> c AND simple certified-uncovered p.d. path <a, b, ..., c> => a --> c ---
        for a in verts, c in _win_neighbors(adj0, adj_lag, a, M, L)
            min(a[2], c[2]) == 0 || continue
            _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, c, L) && continue
            (_win_mark(cm_s, lsrc_s, ltgt_s, c, a, L) === :circle &&
             _win_mark(cm_s, lsrc_s, ltgt_s, a, c, L) === :arrow) || continue
            a[2] >= c[2] || continue
            fs = _find_uncovered_pd_first_steps(
                adj0, adj_lag, cm_s, lsrc_s, ltgt_s, sepset0, sepset_lag, a, c, M, L;
                max_depth = max_pd_len, require_first_certified_noncollider_with_goal = true,
            )
            if !isempty(fs)
                _propose!(c, a, :tail)
            end
        end

        # --- R10: a o-> c, b --> c <-- d, simple certified-uncovered p.d. paths a..b & a..d
        #          with distinct certified-non-collider first steps (u1, a, u2) => a --> c ---
        for a in verts, c in _win_neighbors(adj0, adj_lag, a, M, L)
            min(a[2], c[2]) == 0 || continue
            _win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, c, L) && continue
            (_win_mark(cm_s, lsrc_s, ltgt_s, c, a, L) === :circle &&
             _win_mark(cm_s, lsrc_s, ltgt_s, a, c, L) === :arrow) || continue
            a[2] >= c[2] || continue
            parents_c = [b for b in _win_neighbors(adj0, adj_lag, c, M, L)
                         if b != a &&
                            !_win_is_conflicted(cm_s, lsrc_s, ltgt_s, b, c, L) &&
                            _win_mark(cm_s, lsrc_s, ltgt_s, c, b, L) === :tail &&
                            _win_mark(cm_s, lsrc_s, ltgt_s, b, c, L) === :arrow]
            length(parents_c) < 2 && continue
            parent_fs = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
            for b in parents_c
                fs = _find_uncovered_pd_first_steps(
                    adj0, adj_lag, cm_s, lsrc_s, ltgt_s, sepset0, sepset_lag, a, b, M, L;
                    max_depth = max_pd_len, require_first_certified_noncollider_with_goal = false,
                )
                if _win_adjacent(adj0, adj_lag, a, b, L) &&
                   !_win_is_conflicted(cm_s, lsrc_s, ltgt_s, a, b, L) &&
                   _pd_step(_win_mark(cm_s, lsrc_s, ltgt_s, b, a, L), _win_mark(cm_s, lsrc_s, ltgt_s, a, b, L))
                    !(b in fs) && push!(fs, b)
                end
                !isempty(fs) && (parent_fs[b] = fs)
            end
            found_r10 = false
            pkeys = collect(keys(parent_fs))
            for p1 in 1:(length(pkeys) - 1), p2 in (p1 + 1):length(pkeys)
                b = pkeys[p1]; d = pkeys[p2]
                for u1 in parent_fs[b], u2 in parent_fs[d]
                    if u1 != u2 && _certified_noncollider(adj0, adj_lag, sepset0, sepset_lag, u1, a, u2, L)
                        found_r10 = true
                        break
                    end
                end
                found_r10 && break
            end
            found_r10 && _propose!(c, a, :tail)
        end

        # Commit simultaneous proposals with explicit conflict detection (tail vs arrow at same endpoint)
        for i in 1:M, j in 1:M
            (i == j || !adj0[i, j]) && continue
            cur = cm[i, j]
            pa = prop_c_arrow[i, j]
            pt = prop_c_tail[i, j]
            if cur === :circle
                if pa && pt
                    cm[i, j] = :conflict; changed = true
                elseif pa
                    cm[i, j] = :arrow; changed = true
                elseif pt
                    cm[i, j] = :tail; changed = true
                end
            elseif cur === :tail && pa
                cm[i, j] = :conflict; changed = true
            elseif cur === :arrow && pt
                cm[i, j] = :conflict; changed = true
            end
        end
        for i in 1:M, j in 1:M, lag in 1:L
            adj_lag[i, j, lag] || continue
            cur = lsrc[i, j, lag]
            pa = prop_lsrc_arrow[i, j, lag]
            pt = prop_lsrc_tail[i, j, lag]
            if cur === :circle
                if pa && pt
                    lsrc[i, j, lag] = :conflict; changed = true
                elseif pa
                    lsrc[i, j, lag] = :arrow; changed = true
                elseif pt
                    lsrc[i, j, lag] = :tail; changed = true
                end
            elseif cur === :tail && pa
                lsrc[i, j, lag] = :conflict; changed = true
            elseif cur === :arrow && pt
                lsrc[i, j, lag] = :conflict; changed = true
            end
        end
    end
    iter >= max_iters && @warn "PAG orientation closure reached defensive sweep bound ($max_iters)."
    return cm, lsrc, ltgt
end

# -------------------------------------------------------------------------
# Injectable-CI Core SVAR-FCI Engine (used by discover_pag_network & exact oracle tests!)
# -------------------------------------------------------------------------
function _run_svar_fci_core(
    M::Int,
    max_lag::Int,
    ci_eval_raw::Function;
    alpha::Float64 = 0.05,
    pc_alpha::Float64 = 0.10,
    adjust::Symbol = :bh,
    adjust_scope::Symbol = :joint,
    max_conds_dim::Int = 3,
    max_combinations::Int = typemax(Int),
    include_contemporaneous::Bool = true,
    collider_rule::Symbol = :conservative,
    use_pds::Bool = true,
    col_keys::Vector{UInt64} = [UInt64(i) for i in 1:M],
    max_disc_len::Int = 0,
    max_pd_len::Int = 0,
)
    # Canonical CI query cache (deduplicates Stage 1 & Stage 2 queries exactly!)
    ci_cache = Dict{Tuple{Int, Int, Int, Vector{Tuple{Int, Int}}}, NamedTuple{(:te, :te_deb, :pval, :testable), Tuple{Float64, Float64, Float64, Bool}}}()
    n_queries_ref = Ref(0)

    function ci_eval(src_i::Int, src_lag::Int, tgt_j::Int, conds::Vector{Tuple{Int, Int}}; symmetric::Bool = false)
        # Canonicalize conditioning set order by content key + lag for permutation equivariance
        sc = sort(conds; by = p -> (col_keys[p[1]], p[2], p[1]))
        if symmetric && src_lag == 0 && src_i > tgt_j
            key = (tgt_j, 0, src_i, sc)
        else
            key = (src_i, src_lag, tgt_j, sc)
        end
        if haskey(ci_cache, key)
            return ci_cache[key]
        end
        n_queries_ref[] += 1
        res = ci_eval_raw(key[1], key[2], key[3], sc; symmetric = symmetric)
        ci_cache[key] = res
        return res
    end

    # Update best (worst-case max pval; tie-break by smaller conditional TE so floor-tied
    # surrogate p-values or underflowed p==0 report conditional rather than marginal TE!)
    @inline function _is_better_worst(p_new::Float64, ted_new::Float64, p_old::Float64, ted_old::Float64)
        p_new > p_old && return true
        if p_new == p_old && _valid_te(ted_new)
            return !_valid_te(ted_old) || ted_new < ted_old
        end
        return false
    end

    adj0 = include_contemporaneous ? trues(M, M) : falses(M, M)
    for i in 1:M; adj0[i, i] = false; end
    adj_lag = trues(M, M, max_lag)

    best_p0 = fill(-1.0, M, M)
    best_te0 = fill(NaN, M, M)
    best_ted0 = fill(NaN, M, M)
    testable0 = falses(M, M)

    best_plag = fill(-1.0, M, M, max_lag)
    best_telag = fill(NaN, M, M, max_lag)
    best_tedlag = fill(NaN, M, M, max_lag)
    testable_lag = falses(M, M, max_lag)

    sepset0 = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    sepset_lag = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}()

    # Permutation-invariant ranking of window neighbors by descending TE, breaking ties by content key
    function _rank_nbrs!(nbrs::Vector{Tuple{Int, Int}}, anchor::Tuple{Int, Int},
                         ted0_s::Matrix{Float64}, tedlag_s::Array{Float64, 3})
        ai, al = anchor
        sort!(nbrs; by = w -> begin
            wi, wl = w
            st = if wl == al
                ted0_s[wi, ai]
            elseif wl > al
                tedlag_s[wi, ai, wl - al]
            else
                tedlag_s[ai, wi, al - wl]
            end
            (isnan(st) ? Inf : -st, abs(wl - al), col_keys[wi], wi)
        end)
        return nbrs
    end

    # ---------------------------------------------------------------------
    # Stage 1: Order-Independent Time-Window PC-Stable Skeleton Search (0:max_lag)
    # Evaluates ALL eligible subsets at cardinality `p_dim` from BOTH endpoints and selects
    # the separating set with maximum p-value (tie-broken by minimum conditional TE) so
    # separator selection is strictly invariant to column ordering!
    # ---------------------------------------------------------------------
    p_dim = 0
    while p_dim <= max_conds_dim
        adj0_s = copy(adj0)
        adj_lag_s = copy(adj_lag)
        ted0_s = copy(best_ted0)
        tedlag_s = copy(best_tedlag)

        any_eligible = (p_dim == 0)
        rem0 = Tuple{Int, Int, Vector{Tuple{Int, Int}}}[]
        rem_lag = Tuple{Int, Int, Int, Vector{Tuple{Int, Int}}}[]

        # Part A: Contemporaneous pairs {i, j} (i < j)
        if include_contemporaneous
            for i in 1:M, j in (i + 1):M
                adj0_s[i, j] || continue
                u = (i, 0); v = (j, 0)
                c_subsets = Vector{Vector{Tuple{Int, Int}}}()
                seen_sub = Set{Vector{Tuple{Int, Int}}}()
                if p_dim == 0
                    push!(c_subsets, Tuple{Int, Int}[])
                else
                    Nu = _rank_nbrs!(filter(w -> w != v, _win_neighbors(adj0_s, adj_lag_s, u, M, max_lag)), u, ted0_s, tedlag_s)
                    Nv = _rank_nbrs!(filter(w -> w != u, _win_neighbors(adj0_s, adj_lag_s, v, M, max_lag)), v, ted0_s, tedlag_s)
                    if length(Nu) >= p_dim || length(Nv) >= p_dim
                        any_eligible = true
                    end
                    for pool in (Nu, Nv)
                        length(pool) < p_dim && continue
                        for S in _ordered_subsets(pool, p_dim, max_combinations)
                            ss = sort(S)
                            if !(ss in seen_sub); push!(seen_sub, ss); push!(c_subsets, ss); end
                        end
                    end
                end
                best_sep_p = -1.0
                best_sep_ted = Inf
                best_sep = nothing
                for S in c_subsets
                    res = ci_eval(i, 0, j, S; symmetric = true)
                    res.testable || continue
                    testable0[i, j] = true; testable0[j, i] = true
                    if _is_better_worst(res.pval, res.te_deb, best_p0[i, j], best_ted0[i, j])
                        best_p0[i, j] = res.pval; best_p0[j, i] = res.pval
                        best_te0[i, j] = res.te; best_te0[j, i] = res.te
                        best_ted0[i, j] = res.te_deb; best_ted0[j, i] = res.te_deb
                    end
                    if res.pval > pc_alpha && _is_better_worst(res.pval, res.te_deb, best_sep_p, best_sep_ted)
                        best_sep_p = res.pval
                        best_sep_ted = res.te_deb
                        best_sep = S
                    end
                end
                if best_sep !== nothing
                    push!(rem0, (i, j, copy(best_sep)))
                end
            end
        end

        # Part B: Lagged links (i, lag) — (j, 0) within unified window 0:max_lag
        for j in 1:M, i in 1:M, lag in 1:max_lag
            adj_lag_s[i, j, lag] || continue
            u = (i, lag); v = (j, 0)
            c_subsets = Vector{Vector{Tuple{Int, Int}}}()
            seen_sub = Set{Vector{Tuple{Int, Int}}}()
            if p_dim == 0
                push!(c_subsets, Tuple{Int, Int}[])
            else
                Nu = _rank_nbrs!(filter(w -> w != v, _win_neighbors(adj0_s, adj_lag_s, u, M, max_lag)), u, ted0_s, tedlag_s)
                Nv = _rank_nbrs!(filter(w -> w != u, _win_neighbors(adj0_s, adj_lag_s, v, M, max_lag)), v, ted0_s, tedlag_s)
                if length(Nu) >= p_dim || length(Nv) >= p_dim
                    any_eligible = true
                end
                for pool in (Nv, Nu)
                    length(pool) < p_dim && continue
                    for S in _ordered_subsets(pool, p_dim, max_combinations)
                        ss = sort(S)
                        if !(ss in seen_sub); push!(seen_sub, ss); push!(c_subsets, ss); end
                    end
                end
            end
            best_sep_p = -1.0
            best_sep_ted = Inf
            best_sep = nothing
            for S in c_subsets
                res = ci_eval(i, lag, j, S; symmetric = false)
                res.testable || continue
                testable_lag[i, j, lag] = true
                if _is_better_worst(res.pval, res.te_deb, best_plag[i, j, lag], best_tedlag[i, j, lag])
                    best_plag[i, j, lag] = res.pval
                    best_telag[i, j, lag] = res.te
                    best_tedlag[i, j, lag] = res.te_deb
                end
                if res.pval > pc_alpha && _is_better_worst(res.pval, res.te_deb, best_sep_p, best_sep_ted)
                    best_sep_p = res.pval
                    best_sep_ted = res.te_deb
                    best_sep = S
                end
            end
            if best_sep !== nothing
                push!(rem_lag, (i, j, lag, copy(best_sep)))
            end
        end

        for (i, j, S) in rem0
            adj0[i, j] = false; adj0[j, i] = false
            sepset0[(i, j)] = S
        end
        for (i, j, lag, S) in rem_lag
            adj_lag[i, j, lag] = false
            sepset_lag[(i, j, lag)] = S
        end
        any_eligible || break
        p_dim += 1
    end

    # ---------------------------------------------------------------------
    # Stage 2: Preliminary Standard-R0 Orientation + Full Possible-D-Sep (PDS) Refinement
    # Uses :standard R0 so preliminary PDS is ALWAYS a superset of true D-Sep, searches
    # BOTH endpoints for BOTH contemporaneous and lagged edges, and skips only literally
    # cached CI queries (zero invalid `has_external` shortcut!).
    # ---------------------------------------------------------------------
    n_pds_pruned = 0
    if use_pds && max_conds_dim >= 1
        cm_pre, lsrc_pre, ltgt_pre = _apply_pag_r0(
            adj0, adj_lag, sepset0, sepset_lag, nothing, pc_alpha, :standard, M, max_lag,
        )
        adj0_s = copy(adj0)
        adj_lag_s = copy(adj_lag)
        ted0_s = copy(best_ted0)
        tedlag_s = copy(best_tedlag)
        rem0_pds = Tuple{Int, Int, Vector{Tuple{Int, Int}}}[]
        rem_lag_pds = Tuple{Int, Int, Int, Vector{Tuple{Int, Int}}}[]

        # PDS check for surviving contemporaneous edges {i, j}
        if include_contemporaneous
            for i in 1:M, j in (i + 1):M
                adj0_s[i, j] || continue
                u = (i, 0); v = (j, 0)
                pds_u = _rank_nbrs!(_possible_d_sep(adj0_s, adj_lag_s, cm_pre, lsrc_pre, ltgt_pre, u, v, M, max_lag), u, ted0_s, tedlag_s)
                pds_v = _rank_nbrs!(_possible_d_sep(adj0_s, adj_lag_s, cm_pre, lsrc_pre, ltgt_pre, v, u, M, max_lag), v, ted0_s, tedlag_s)
                max_sz = min(max_conds_dim, max(length(pds_u), length(pds_v)))
                best_sep_p = -1.0; best_sep_ted = Inf; best_sep = nothing
                for sz in 1:max_sz
                    seen_s = Set{Vector{Tuple{Int, Int}}}()
                    for pool in (pds_u, pds_v)
                        length(pool) < sz && continue
                        for S in _ordered_subsets(pool, sz, max_combinations)
                            ss = sort(S)
                            (ss in seen_s) && continue
                            push!(seen_s, ss)
                            res = ci_eval(i, 0, j, ss; symmetric = true)
                            res.testable || continue
                            testable0[i, j] = true; testable0[j, i] = true
                            if _is_better_worst(res.pval, res.te_deb, best_p0[i, j], best_ted0[i, j])
                                best_p0[i, j] = res.pval; best_p0[j, i] = res.pval
                                best_te0[i, j] = res.te; best_te0[j, i] = res.te
                                best_ted0[i, j] = res.te_deb; best_ted0[j, i] = res.te_deb
                            end
                            if res.pval > pc_alpha && _is_better_worst(res.pval, res.te_deb, best_sep_p, best_sep_ted)
                                best_sep_p = res.pval; best_sep_ted = res.te_deb; best_sep = ss
                            end
                        end
                    end
                    best_sep !== nothing && break
                end
                best_sep !== nothing && push!(rem0_pds, (i, j, copy(best_sep)))
            end
        end

        # PDS check for surviving lagged edges (i, lag) — (j, 0) from BOTH endpoints!
        for j in 1:M, i in 1:M, lag in 1:max_lag
            adj_lag_s[i, j, lag] || continue
            u = (i, lag); v = (j, 0)
            pds_u = _rank_nbrs!(_possible_d_sep(adj0_s, adj_lag_s, cm_pre, lsrc_pre, ltgt_pre, u, v, M, max_lag), u, ted0_s, tedlag_s)
            pds_v = _rank_nbrs!(_possible_d_sep(adj0_s, adj_lag_s, cm_pre, lsrc_pre, ltgt_pre, v, u, M, max_lag), v, ted0_s, tedlag_s)
            max_sz = min(max_conds_dim, max(length(pds_u), length(pds_v)))
            best_sep_p = -1.0; best_sep_ted = Inf; best_sep = nothing
            for sz in 1:max_sz
                seen_s = Set{Vector{Tuple{Int, Int}}}()
                for pool in (pds_v, pds_u)
                    length(pool) < sz && continue
                    for S in _ordered_subsets(pool, sz, max_combinations)
                        ss = sort(S)
                        (ss in seen_s) && continue
                        push!(seen_s, ss)
                        res = ci_eval(i, lag, j, ss; symmetric = false)
                        res.testable || continue
                        testable_lag[i, j, lag] = true
                        if _is_better_worst(res.pval, res.te_deb, best_plag[i, j, lag], best_tedlag[i, j, lag])
                            best_plag[i, j, lag] = res.pval
                            best_telag[i, j, lag] = res.te
                            best_tedlag[i, j, lag] = res.te_deb
                        end
                        if res.pval > pc_alpha && _is_better_worst(res.pval, res.te_deb, best_sep_p, best_sep_ted)
                            best_sep_p = res.pval; best_sep_ted = res.te_deb; best_sep = ss
                        end
                    end
                end
                best_sep !== nothing && break
            end
            best_sep !== nothing && push!(rem_lag_pds, (i, j, lag, copy(best_sep)))
        end

        for (i, j, S) in rem0_pds
            adj0[i, j] = false; adj0[j, i] = false
            sepset0[(i, j)] = S
            n_pds_pruned += 1
        end
        for (i, j, lag, S) in rem_lag_pds
            adj_lag[i, j, lag] = false
            sepset_lag[(i, j, lag)] = S
            n_pds_pruned += 1
        end
    end

    # Populate raw tensors
    te_arr = fill(NaN, M, M, max_lag)
    te_deb_arr = fill(NaN, M, M, max_lag)
    pval_arr = fill(NaN, M, M, max_lag)
    for j in 1:M, i in 1:M, lag in 1:max_lag
        if best_plag[i, j, lag] >= 0.0
            te_arr[i, j, lag] = best_telag[i, j, lag]
            te_deb_arr[i, j, lag] = best_tedlag[i, j, lag]
            pval_arr[i, j, lag] = best_plag[i, j, lag]
        end
    end

    contemp_te = fill(NaN, M, M)
    contemp_te_deb = fill(NaN, M, M)
    contemp_pval = fill(NaN, M, M)
    contemp_pval_adj = fill(NaN, M, M)
    if include_contemporaneous
        for i in 1:M, j in 1:M
            if i != j && best_p0[i, j] >= 0.0
                contemp_te[i, j] = best_te0[i, j]
                contemp_te_deb[i, j] = best_ted0[i, j]
                contemp_pval[i, j] = best_p0[i, j]
            end
        end
    end

    # ---------------------------------------------------------------------
    # Stage 3: Multiple-Testing Adjustment (Joint or Separate)
    # ---------------------------------------------------------------------
    pval_adj_arr = fill(NaN, M, M, max_lag)
    function _apply_adj_pag(vals::Vector{Float64})
        (adjust === :none || isempty(vals)) && return copy(vals)
        adjust === :bh && return _adjust_bh(vals)
        adjust === :by && return _adjust_by(vals)
        return _adjust_holm(vals)
    end

    cross_coords = Tuple{Int, Int, Int}[]; cross_vals = Float64[]
    auto_coords = Tuple{Int, Int, Int}[]; auto_vals = Float64[]
    contemp_coords = Tuple{Int, Int}[]; contemp_vals = Float64[]

    for i in 1:M, j in 1:M, lag in 1:max_lag
        testable_lag[i, j, lag] || continue
        if i == j
            push!(auto_coords, (i, j, lag)); push!(auto_vals, pval_arr[i, j, lag])
        else
            push!(cross_coords, (i, j, lag)); push!(cross_vals, pval_arr[i, j, lag])
        end
    end
    if include_contemporaneous
        for i in 1:M, j in (i + 1):M
            testable0[i, j] || continue
            push!(contemp_coords, (i, j)); push!(contemp_vals, contemp_pval[i, j])
        end
    end

    if include_contemporaneous && adjust_scope === :joint
        n_cr = length(cross_vals)
        pooled_adj = _apply_adj_pag(vcat(cross_vals, contemp_vals))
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
        cross_adj = _apply_adj_pag(cross_vals)
        for (idx, (i, j, lag)) in enumerate(cross_coords)
            pval_adj_arr[i, j, lag] = cross_adj[idx]
        end
        if include_contemporaneous
            c_adj = _apply_adj_pag(contemp_vals)
            for (idx, (i, j)) in enumerate(contemp_coords)
                contemp_pval_adj[i, j] = c_adj[idx]
                contemp_pval_adj[j, i] = c_adj[idx]
            end
        end
    end
    auto_adj = _apply_adj_pag(auto_vals)
    for (idx, (i, j, lag)) in enumerate(auto_coords)
        pval_adj_arr[i, j, lag] = auto_adj[idx]
    end

    # ---------------------------------------------------------------------
    # Stage 4: Multiplicity-Filtered Skeleton & Complete Zhang (2008) Orientation
    # ---------------------------------------------------------------------
    skel0 = falses(M, M)
    if include_contemporaneous
        for i in 1:M, j in (i + 1):M
            pa = contemp_pval_adj[i, j]
            if adj0[i, j] && testable0[i, j] && isfinite(pa) && pa <= alpha
                skel0[i, j] = true; skel0[j, i] = true
            end
        end
    end
    skel_lag = falses(M, M, max_lag)
    for i in 1:M, j in 1:M, lag in 1:max_lag
        pa = pval_adj_arr[i, j, lag]
        if adj_lag[i, j, lag] && testable_lag[i, j, lag] && isfinite(pa) && pa <= alpha
            skel_lag[i, j, lag] = true
        end
    end

    contemp_mark, lag_src_mark, lag_tgt_mark = _apply_pag_r0(
        skel0, skel_lag, sepset0, sepset_lag, ci_eval, alpha, collider_rule, M, max_lag,
    )
    _apply_pag_closure!(
        contemp_mark, lag_src_mark, lag_tgt_mark,
        skel0, skel_lag, sepset0, sepset_lag, collider_rule, M, max_lag;
        ci_eval = ci_eval, alpha_confirm = alpha,
        max_disc_len = max_disc_len, max_pd_len = max_pd_len,
    )

    return (
        te_arr = te_arr, te_deb_arr = te_deb_arr, pval_arr = pval_arr, pval_adj_arr = pval_adj_arr,
        contemp_te = contemp_te, contemp_te_deb = contemp_te_deb,
        contemp_pval = contemp_pval, contemp_pval_adj = contemp_pval_adj,
        contemp_mark = contemp_mark, lag_src_mark = lag_src_mark, lag_tgt_mark = lag_tgt_mark,
        skel0 = skel0, skel_lag = skel_lag,
        sepset0 = sepset0, sepset_lag = sepset_lag,
        n_pds_pruned = n_pds_pruned, n_tests = n_queries_ref[],
    )
end

# -------------------------------------------------------------------------
# 1. Main Public API: Arimoto–Rényi SVAR-FCI PAG Discovery
# -------------------------------------------------------------------------
"""
    discover_pag_network(X::AbstractMatrix;
                         names=nothing,
                         max_lag::Int=2,
                         q::Real=1.0,
                         method::Symbol=:gaussian_copula,
                         alpha::Real=0.05,
                         pc_alpha::Real=0.10,
                         adjust::Symbol=:bh,
                         adjust_scope::Symbol=:joint,
                         max_conds_dim::Int=3,
                         max_combinations::Int=typemax(Int),
                         include_contemporaneous::Bool=true,
                         collider_rule::Symbol=:conservative,
                         use_pds::Bool=true,
                         include_autolags::Bool=true,
                         heteroscedastic_strata::Int=0,
                         use_hac::Union{Symbol, Bool}=:auto,
                         k_nn::Int=5,
                         k_perm::Int=5,
                         n_surr::Int=99,
                         encoder::AbstractEncoder=QuantileBins(3),
                         max_disc_len::Int=0,
                         max_pd_len::Int=0,
                         warn_resolution::Bool=true,
                         base::Real=2.0,
                         rng::AbstractRNG=MersenneTwister(42)) -> PAGDiscoveryResult

Automated multivariate causal graph discovery **under latent confounding** using
**Arimoto–Rényi SVAR-FCI** (Spirtes et al. 2000; Zhang 2008; Malinsky & Spirtes 2018) over
the stationary finite window `0:max_lag` (assuming no selection bias). Unlike
`discover_causal_network` (which assumes causal sufficiency), `discover_pag_network` outputs
a time-series Partial Ancestral Graph (`PAGDiscoveryResult`) distinguishing:

- **Definite ancestral links (`-->`):** `:tail` at source, `:arrow` at target (`i` is an
  ancestor of `j`; may be indirect, and does not exclude additional latent confounding unless
  the edge is visible).
- **Definite bidirected links (`<->`):** `:arrow` at both ends (neither node is an ancestor
  of the other; consistent with an unobserved common cause or an observed common cause
  acting beyond `max_lag`).
- **Uncertain links (`o->`, `o-o`):** circle marks where the Markov equivalence class leaves
  ancestral direction unresolved.

Under `use_hac = :auto`, `:gaussian_copula` uses Bartlett HAC inference whenever the tested
conditioning set lacks either the target's lag-1 self-history or the source's lag-1 shifted
self-history, guarding against autocorrelation inflation on arbitrary FCI subsets. Under
`:knn` and `:discrete`, per-query RNG streams are deterministically derived from `rng` and
permutation-invariant column-content keys so discovery is column-permutation equivariant.
"""
function discover_pag_network(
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
    max_combinations::Int = typemax(Int),
    include_contemporaneous::Bool = true,
    collider_rule::Symbol = :conservative,
    use_pds::Bool = true,
    include_autolags::Bool = true,
    heteroscedastic_strata::Int = 0,
    use_hac::Union{Symbol, Bool} = :auto,
    k_nn::Int = 5,
    k_perm::Int = 5,
    n_surr::Int = 99,
    encoder::AbstractEncoder = QuantileBins(3),
    max_disc_len::Int = 0,
    max_pd_len::Int = 0,
    warn_resolution::Bool = true,
    base::Real = 2.0,
    rng::AbstractRNG = MersenneTwister(42),
)
    Base.require_one_based_indexing(X)
    N, M = size(X)
    M >= 2 || throw(ArgumentError("X must have at least 2 columns/variables (got M=$M)."))
    max_lag >= 1 || throw(ArgumentError("max_lag must be >= 1 (got $max_lag)."))
    N > 2 * max_lag + 8 || throw(ArgumentError("Time series length N=$N is too short for max_lag=$max_lag."))
    qf = Float64(q); bf = Float64(base); af = Float64(alpha); pcaf = Float64(pc_alpha)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    (0.0 < af <= 1.0) || throw(ArgumentError("alpha must lie in (0, 1] (got $alpha)."))
    (0.0 < pcaf <= 1.0) || throw(ArgumentError("pc_alpha must lie in (0, 1] (got $pc_alpha)."))
    pcaf + 1e-15 >= af || throw(ArgumentError("pc_alpha ($pcaf) must be >= alpha ($af) so Stage 1–2 screening never drops edges below final significance threshold."))
    method in (:gaussian_copula, :knn, :discrete) ||
        throw(ArgumentError("method must be :gaussian_copula, :knn, or :discrete (got :$method)."))
    if method === :knn && abs(qf - 1.0) > 1e-10
        throw(ArgumentError("method=:knn implements exact KSG-1 conditional MI at q=1.0; use method=:gaussian_copula (with heteroscedastic_strata >= 2) or method=:discrete for q != 1."))
    end
    if method in (:knn, :discrete)
        n_surr >= 1 || throw(ArgumentError("method=:$method requires n_surr >= 1 (got $n_surr)."))
    end
    if method === :knn
        k_nn >= 1 || throw(ArgumentError("k_nn must be >= 1 (got $k_nn)."))
        k_perm >= 1 || throw(ArgumentError("k_perm must be >= 1 (got $k_perm)."))
    end
    adjust in (:none, :bh, :by, :holm) || throw(ArgumentError("adjust must be :none, :bh, :by, or :holm."))
    adjust_scope in (:joint, :separate) || throw(ArgumentError("adjust_scope must be :joint or :separate."))
    collider_rule in (:conservative, :standard) || throw(ArgumentError("collider_rule must be :conservative or :standard."))
    max_conds_dim >= 0 || throw(ArgumentError("max_conds_dim must be >= 0."))
    max_combinations >= 1 || throw(ArgumentError("max_combinations must be >= 1."))
    heteroscedastic_strata >= 0 || throw(ArgumentError("heteroscedastic_strata must be >= 0."))
    max_disc_len >= 0 || throw(ArgumentError("max_disc_len must be >= 0."))
    max_pd_len >= 0 || throw(ArgumentError("max_pd_len must be >= 0."))
    (use_hac === :auto || use_hac isa Bool) || throw(ArgumentError("use_hac must be :auto, true, or false."))

    lbls = names === nothing ? ["V$i" for i in 1:M] : String.(names)
    length(lbls) == M || throw(DimensionMismatch("names length $(length(lbls)) must match columns M=$M."))

    if warn_resolution && method === :gaussian_copula && heteroscedastic_strata <= 1 && abs(qf - 1.0) > 1e-8
        @warn "Homoscedastic :gaussian_copula Arimoto–Rényi TE is invariant to q (q=$qf); set heteroscedastic_strata >= 2 or method=:discrete for tail-weighted order-q PAG discovery."
    end
    if warn_resolution && method in (:knn, :discrete) && adjust !== :none
        m_lag = M * (M - 1) * max_lag
        m_c0  = include_contemporaneous ? (M * (M - 1)) ÷ 2 : 0
        m_eff = adjust_scope === :joint ? (m_lag + m_c0) : max(m_lag, m_c0)
        by_fac = adjust === :by ? sum(1.0 / k for k in 1:max(1, m_eff)) : 1.0
        p_min = 1.0 / (n_surr + 1)
        if m_eff > 0 && p_min > af / (m_eff * by_fac)
            @warn "Surrogate p-value floor 1/(n_surr+1)=$(round(p_min, sigdigits=3)) exceeds threshold $(round(af/(m_eff*by_fac), sigdigits=3)) for m=$m_eff hypotheses under adjust=:$adjust; sparse links may lack power unless n_surr is increased."
        end
    end

    # Sanitize panel to Float64 with NaN for missing/non-finite entries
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

    # Permutation-invariant column content hashes (independent of column index!)
    col_keys = [hash(view(X_raw, :, j)) for j in 1:M]
    master_seed = rand(rng, UInt64)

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
        for j in 1:M; U_cols[j] = Float64[]; end
    end

    S_codes = if method === :discrete
        S_mat = zeros(Int, N, M)
        for j in 1:M
            enc = encode(encoder, X_raw[:, j])
            Base.require_one_based_indexing(enc)
            length(enc) == N || throw(DimensionMismatch("Encoder returned length $(length(enc)) != N=$N."))
            @inbounds for t in 1:N; S_mat[t, j] = enc[t]; end
        end
        S_mat
    else
        Matrix{Int}(undef, 0, 0)
    end

    # Permutation-equivariant CI evaluator:
    # - Uses HAC under `use_hac=:auto` whenever the conditioning set does not include both
    #   target's lag-1 self-lag and source's lag-1 shifted self-lag (preventing AR(1) null
    #   inflation on arbitrary FCI subsets!).
    # - Derives deterministic per-query RNG streams from content hashes + lags for :knn/:discrete!
    ci_eval_raw = function (src_i::Int, src_lag::Int, tgt_j::Int, conds::Vector{Tuple{Int, Int}};
                            symmetric::Bool = false)
        hac_eff = if use_hac === :auto
            has_tgt_ar = (tgt_j, 1) in conds
            has_src_ar = (src_i, src_lag + 1) in conds
            !(has_tgt_ar && has_src_ar)
        else
            use_hac
        end
        ckeys = Tuple((col_keys[w], ell) for (w, ell) in conds)
        s_i, t_j = src_i, tgt_j
        if symmetric && src_lag == 0
            k1 = col_keys[src_i]; k2 = col_keys[tgt_j]
            if k1 > k2
                s_i, t_j = tgt_j, src_i
                k1, k2 = k2, k1
            end
            qseed = hash((master_seed, k1, k2, 0, ckeys))
        else
            qseed = hash((master_seed, col_keys[src_i], src_lag, col_keys[tgt_j], ckeys))
        end
        qrng = MersenneTwister(qseed)
        return _pcmci_ci_dispatch(
            X_raw, U_cols, col_has_nan, S_codes,
            s_i, src_lag, t_j, conds,
            method, qf, bf, heteroscedastic_strata, hac_eff,
            k_nn, k_perm, n_surr, qrng; symmetric = symmetric,
        )
    end

    core = _run_svar_fci_core(
        M, max_lag, ci_eval_raw;
        alpha = af, pc_alpha = pcaf, adjust = adjust, adjust_scope = adjust_scope,
        max_conds_dim = max_conds_dim, max_combinations = max_combinations,
        include_contemporaneous = include_contemporaneous,
        collider_rule = collider_rule, use_pds = use_pds,
        col_keys = col_keys, max_disc_len = max_disc_len, max_pd_len = max_pd_len,
    )

    te_arr = core.te_arr; te_deb_arr = core.te_deb_arr
    pval_arr = core.pval_arr; pval_adj_arr = core.pval_adj_arr
    contemp_te = core.contemp_te; contemp_te_deb = core.contemp_te_deb
    contemp_pval = core.contemp_pval; contemp_pval_adj = core.contemp_pval_adj
    contemp_mark = core.contemp_mark
    lag_src_mark = core.lag_src_mark; lag_tgt_mark = core.lag_tgt_mark
    skel0 = core.skel0; skel_lag = core.skel_lag

    # Autolag diagnostics (masked only if include_autolags = false; autolags ALWAYS
    # participate in skeleton search and orientation during Stages 1–4, and their structural
    # PAG endpoint marks & testability p-values are preserved so downstream visibility,
    # GAC adjustment, and effect-bounding never mistake masked autolags for absent edges!).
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
            te_arr[i, i, lag] = NaN; te_deb_arr[i, i, lag] = NaN
        end
    end

    # Build M × M summary matrices (NaN / -1 when completely untestable!)
    summary_te = fill(NaN, M, M)
    summary_pval = fill(NaN, M, M)
    summary_pval_adj = fill(NaN, M, M)
    best_lag = fill(-1, M, M)
    definite_causal = falses(M, M)
    possible_causal = falses(M, M)
    latent_confounded = falses(M, M)
    skeleton = falses(M, M)

    for i in 1:M, j in 1:M
        i == j && continue
        cand_lags = collect(1:max_lag)
        include_contemporaneous && pushfirst!(cand_lags, 0)

        raw_ps = Float64[]
        sig_lags = Int[]
        for lag in cand_lags
            if lag == 0
                pr = contemp_pval[i, j]
                isfinite(pr) && push!(raw_ps, pr)
                if skel0[i, j]
                    push!(sig_lags, 0)
                    skeleton[i, j] = true; skeleton[j, i] = true
                    m_src = contemp_mark[j, i]
                    m_tgt = contemp_mark[i, j]
                    if m_src === :tail && m_tgt === :arrow
                        definite_causal[i, j] = true
                        possible_causal[i, j] = true
                    elseif m_src === :arrow && m_tgt === :arrow
                        latent_confounded[i, j] = true
                        latent_confounded[j, i] = true
                    elseif m_src === :circle && (m_tgt === :arrow || m_tgt === :circle)
                        possible_causal[i, j] = true
                    end
                end
            else
                pr = pval_arr[i, j, lag]
                isfinite(pr) && push!(raw_ps, pr)
                if skel_lag[i, j, lag]
                    push!(sig_lags, lag)
                    skeleton[i, j] = true; skeleton[j, i] = true
                    m_src = lag_src_mark[i, j, lag]
                    m_tgt = lag_tgt_mark[i, j, lag]
                    if m_src === :tail && m_tgt === :arrow
                        definite_causal[i, j] = true
                        possible_causal[i, j] = true
                    elseif m_src === :arrow && m_tgt === :arrow
                        latent_confounded[i, j] = true
                        latent_confounded[j, i] = true
                    elseif m_src === :circle && m_tgt === :arrow
                        possible_causal[i, j] = true
                    end
                end
            end
        end
        summary_pval[i, j] = _simes_combine(raw_ps)

        pool = isempty(sig_lags) ? cand_lags : sig_lags
        chosen = -1; best_sc = -Inf
        for lag in pool
            ted = lag == 0 ? contemp_te_deb[i, j] : te_deb_arr[i, j, lag]
            _valid_te(ted) || continue
            if chosen < 0 || ted > best_sc
                best_sc = ted; chosen = lag
            end
        end
        if chosen >= 0
            best_lag[i, j] = chosen
            if chosen == 0
                summary_te[i, j] = contemp_te_deb[i, j]
                summary_pval_adj[i, j] = contemp_pval_adj[i, j]
            else
                summary_te[i, j] = te_deb_arr[i, j, chosen]
                summary_pval_adj[i, j] = pval_adj_arr[i, j, chosen]
            end
        end
    end

    n_complete = count(t -> all(j -> isfinite(X_raw[t, j]), 1:M), (1 + max_lag):N)
    return PAGDiscoveryResult(
        lbls,
        te_arr, te_deb_arr, pval_arr, pval_adj_arr,
        lag_src_mark, lag_tgt_mark,
        contemp_te, contemp_te_deb, contemp_pval, contemp_pval_adj, contemp_mark,
        summary_te, summary_pval, summary_pval_adj, best_lag,
        definite_causal, possible_causal, latent_confounded, skeleton,
        autolag_te, autolag_pval, autolag_pval_adj,
        core.n_pds_pruned,
        qf, max_lag, method, af, pcaf, adjust, adjust_scope, collider_rule,
        use_pds, include_contemporaneous, n_complete, core.n_tests, bf,
        include_autolags, core.sepset0, core.sepset_lag, true,
    )
end

# -------------------------------------------------------------------------
# 2. Latent-Confounded Structural VAR Simulator
# -------------------------------------------------------------------------
"""
    simulate_latent_var_network(A_lags::AbstractVector{<:AbstractMatrix{<:Real}},
                                n::Int,
                                latent_indices::AbstractVector{Int};
                                A0=nothing, sigma=1.0, noise=:gaussian,
                                nonlinear_edges=Any[], heteroscedastic_edges=Any[],
                                burnin::Int=200, rng=MersenneTwister(42))

Simulate an SVAR network via `simulate_var_network` over all `M_total` variables (checking
DAG acyclicity of `A0` and linear companion spectral radius `< 1`) and marginalize out the
unobserved variables at `latent_indices`, returning:
- `X_obs::Matrix{Float64}`: `n × M_obs` matrix of observed streams
- `X_latent::Matrix{Float64}`: `n × M_lat` matrix of hidden latent confounders
- `observed_indices::Vector{Int}`, `latent_indices::Vector{Int}`: index partition
"""
function simulate_latent_var_network(
    A_lags::AbstractVector{<:AbstractMatrix{<:Real}},
    n::Int,
    latent_indices::AbstractVector{Int};
    A0::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    sigma::Union{Real, AbstractVector{<:Real}} = 1.0,
    noise::Symbol = :gaussian,
    nonlinear_edges::AbstractVector = Any[],
    heteroscedastic_edges::AbstractVector = Any[],
    burnin::Int = 200,
    rng::AbstractRNG = MersenneTwister(42),
)
    isempty(A_lags) && throw(ArgumentError("A_lags must contain at least one lag matrix."))
    M_tot = size(A_lags[1], 1)
    lat_vec = sort(unique(Int.(latent_indices)))
    all(i -> 1 <= i <= M_tot, lat_vec) ||
        throw(ArgumentError("latent_indices must all lie in 1:$M_tot (got $latent_indices)."))
    obs_vec = [i for i in 1:M_tot if !(i in lat_vec)]
    length(obs_vec) >= 2 || throw(ArgumentError("At least 2 observed variables must remain after removing latent_indices."))

    X_full = simulate_var_network(
        A_lags, n;
        A0 = A0, sigma = sigma, noise = noise,
        nonlinear_edges = nonlinear_edges,
        heteroscedastic_edges = heteroscedastic_edges,
        burnin = burnin, rng = rng,
    )
    return (
        X_obs = X_full[:, obs_vec],
        X_latent = X_full[:, lat_vec],
        observed_indices = obs_vec,
        latent_indices = lat_vec,
    )
end

# -------------------------------------------------------------------------
# 3. PAG Evaluation Metrics (Skeleton, Definite Ancestral, Latent Bidirected, Endpoint Marks)
# -------------------------------------------------------------------------
"""
    pag_graph_metrics(res::PAGDiscoveryResult;
                      truth_skeleton=nothing,
                      truth_definite_causal=nothing,
                      truth_latent_confounded=nothing,
                      truth_contemp_mark=nothing,
                      truth_lag_src_mark=nothing)

Compute structural accuracy metrics for a `PAGDiscoveryResult`:
- Skeleton precision/recall/F1/SHD (`truth_skeleton`)
- Definite ancestral (`-->`) precision/recall/F1 (`truth_definite_causal`)
- Definite bidirected (`<->`) precision/recall/F1 (`truth_latent_confounded`)
- Contemporaneous endpoint-mark accuracy (`arrow_f1`, `tail_f1`, `mark_shd`) (`truth_contemp_mark`)
- Lagged source endpoint-mark accuracy (`arrow_f1`, `tail_f1`, `mark_shd`) (`truth_lag_src_mark`).
"""
function pag_graph_metrics(
    res::PAGDiscoveryResult;
    truth_skeleton::Union{Nothing, AbstractMatrix{Bool}} = nothing,
    truth_definite_causal::Union{Nothing, AbstractMatrix{Bool}} = nothing,
    truth_latent_confounded::Union{Nothing, AbstractMatrix{Bool}} = nothing,
    truth_contemp_mark::Union{Nothing, AbstractMatrix{Symbol}} = nothing,
    truth_lag_src_mark::Union{Nothing, AbstractArray{Symbol, 3}} = nothing,
)
    M = length(res.names)

    function _undir_metrics(est::AbstractMatrix{Bool}, tru::AbstractMatrix{Bool})
        size(tru) == (M, M) || throw(DimensionMismatch("Truth matrix must be $M × $M."))
        tp = fp = fn = tn = 0
        for i in 1:M, j in (i + 1):M
            e = est[i, j] || est[j, i]
            t = tru[i, j] || tru[j, i]
            if e && t; tp += 1
            elseif e && !t; fp += 1
            elseif !e && t; fn += 1
            else; tn += 1
            end
        end
        p = (tp + fp) == 0 ? 1.0 : tp / (tp + fp)
        r = (tp + fn) == 0 ? 1.0 : tp / (tp + fn)
        f1 = (p + r) == 0.0 ? 0.0 : 2p * r / (p + r)
        return (tp = tp, fp = fp, fn = fn, tn = tn, precision = p, recall = r, f1 = f1, shd = fp + fn)
    end

    function _mark_metrics(est::AbstractArray{Symbol}, tru::AbstractArray{Symbol}; skip_diag::Bool)
        size(est) == size(tru) || throw(DimensionMismatch("Mark arrays must have identical size."))
        atp = afp = afn = 0
        ttp = tfp = tfn = 0
        m_shd = 0
        for idx in CartesianIndices(est)
            (skip_diag && idx[1] == idx[2]) && continue
            e = est[idx]; t = tru[idx]
            e !== t && (m_shd += 1)
            if e === :arrow && t === :arrow; atp += 1
            elseif e === :arrow && t !== :arrow; afp += 1
            elseif e !== :arrow && t === :arrow; afn += 1
            end
            if e === :tail && t === :tail; ttp += 1
            elseif e === :tail && t !== :tail; tfp += 1
            elseif e !== :tail && t === :tail; tfn += 1
            end
        end
        ap = (atp + afp) == 0 ? 1.0 : atp / (atp + afp)
        ar = (atp + afn) == 0 ? 1.0 : atp / (atp + afn)
        af1 = (ap + ar) == 0.0 ? 0.0 : 2ap * ar / (ap + ar)
        tp_p = (ttp + tfp) == 0 ? 1.0 : ttp / (ttp + tfp)
        tp_r = (ttp + tfn) == 0 ? 1.0 : ttp / (ttp + tfn)
        tf1 = (tp_p + tp_r) == 0.0 ? 0.0 : 2tp_p * tp_r / (tp_p + tp_r)
        return (arrow_precision = ap, arrow_recall = ar, arrow_f1 = af1,
                tail_precision = tp_p, tail_recall = tp_r, tail_f1 = tf1, mark_shd = m_shd)
    end

    skel_m = truth_skeleton === nothing ? nothing : _undir_metrics(res.skeleton, truth_skeleton)
    def_m  = truth_definite_causal === nothing ? nothing : causal_graph_metrics(res.definite_causal, truth_definite_causal)
    lat_m  = truth_latent_confounded === nothing ? nothing : _undir_metrics(res.latent_confounded, truth_latent_confounded)
    cm_m   = truth_contemp_mark === nothing ? nothing : _mark_metrics(res.contemp_mark, truth_contemp_mark; skip_diag = true)
    ls_m   = truth_lag_src_mark === nothing ? nothing : _mark_metrics(res.lag_src_mark, truth_lag_src_mark; skip_diag = false)

    return (
        skeleton = skel_m,
        definite_causal = def_m,
        latent_confounded = lat_m,
        contemp_marks = cm_m,
        lag_src_marks = ls_m,
    )
end
