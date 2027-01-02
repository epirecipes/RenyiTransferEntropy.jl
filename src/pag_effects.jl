# PAG Edge Visibility, Generalized Adjustment Sets & Interventional Effect Bounds
#
# Implements:
#   1. `pag_visible_edges`: Exact Zhang (2008, JMLR 9, Def. 8 & Lemma 9) edge visibility
#      certification on the infinite stationary repeating PAG induced by a lag-`0:L`
#      template (no selection bias), checking both past (`lag > L`) and future bidirected
#      (`lag < 0`) witnesses within the exact sufficient neighborhood `[-L, 2L]` while
#      never treating untested pairs as non-adjacent.
#   2. `pag_adjustment_sets`: Exact Perković, Textor, Kalisch & Maathuis (2018, JMLR 18,
#      Defs. 3–5, Lemma 10, Thm. 14 / Thm. 4.19 & Cor. 4.21) Generalized Adjustment
#      Criterion (GAC) on stationary time-series PAGs:
#      - Exact O(V + E) reachability for proper potentially directed first steps and
#        forbidden descendants `Forb(X, Y) = PossDe(pdp(X, Y) \ {X})` (no path-count cap),
#      - Exact internal & first-step conflict detection with conflict-bearing witnesses,
#      - Exact simple-path definite-status noncausal blocking (rejecting shielded
#        ambiguous triples as non-definite-status, guarding conservative uncertified
#        unshielded triples, and preventing repeated-vertex walks),
#      - Explicit separation of edge-lag support `L` from unrolled stationary horizon `H`
#        with sound infinite-past boundary closure via a virtual past-portal node `P_past`
#        (auto-extending `H` or returning `:boundary_unresolved` rather than falsely
#        certifying identification when confounding can enter from beyond `H`).
#   3. `pag_effect_bounds`: Interventional linear total causal effect (SVD-FWL OLS with
#      treatment collinearity detection and original-timestamp gap-aware Newey–West Bartlett
#      HAC SE/CI) and GAC-adjusted conditional Arimoto–Rényi transfer entropy (reusing the
#      bias-corrected, q->1 continuous Gaussian-copula / heteroscedastic estimator from
#      `src/continuous.jl`), plus equivalence-preserving complete-MAG LV-IDA enumeration
#      (Malinsky & Spirtes 2017; Ali, Richardson & Spirtes 2009) over unique stationary
#      template circle keys with ancestrality, maximality, unshielded-collider, and
#      discriminating-path checks and explicit separation of `:identifiably_zero`,
#      `:point_identified`, `:partially_identified`, `:unidentified_latent`,
#      `:boundary_unresolved`, `:enumeration_incomplete`, `:estimation_failed`,
#      `:incomplete_pag`, `:untested`, `:no_valid_mag`, and `:conflicted` statuses.

# -------------------------------------------------------------------------
# Internal Stationary Template Accessors (Arbitrary Integer Lags)
# -------------------------------------------------------------------------

function _pag_window_adj(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
)
    M = size(cm, 1)
    L = size(lsrc, 3)
    adj0 = falses(M, M)
    for i in 1:M, j in 1:M
        i == j && continue
        if cm[i, j] !== :none && cm[j, i] !== :none
            adj0[i, j] = true
        end
    end
    adj_lag = falses(M, M, L)
    for i in 1:M, j in 1:M, lag in 1:L
        if lsrc[i, j, lag] !== :none && ltgt[i, j, lag] !== :none
            adj_lag[i, j, lag] = true
        end
    end
    return adj0, adj_lag
end

@inline function _pag_node_label(names::Vector{String}, v::Tuple{Int, Int})
    i, lag = v
    i == 0 && return "PAST(t<t-$(lag - 1))"
    if lag == 0
        return "$(names[i])(t)"
    elseif lag > 0
        return "$(names[i])(t-$lag)"
    else
        return "$(names[i])(t+$(-lag))"
    end
end

# Mark at endpoint `v` on the stationary edge between `u` and `v` for arbitrary integer lags.
@inline function _tpl_mark(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)::Symbol
    u == v && return :none
    iu, lu = u
    iv, lv = v
    (iu == 0 || iv == 0) && return :none
    if lu == lv
        return cm[iu, iv]
    elseif lu > lv
        dt = lu - lv
        dt > L && return :none
        return ltgt[iu, iv, dt]
    else
        dt = lv - lu
        dt > L && return :none
        return lsrc[iv, iu, dt]
    end
end

@inline function _tpl_adjacent(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)::Bool
    return _tpl_mark(cm, lsrc, ltgt, u, v, L) !== :none &&
           _tpl_mark(cm, lsrc, ltgt, v, u, L) !== :none
end

# All stationary template neighbors of `u` whose lag falls inside `[lag_lo, lag_hi]`.
function _tpl_neighbors_in_range(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    u::Tuple{Int, Int},
    M::Int,
    L::Int,
    lag_lo::Int,
    lag_hi::Int,
)
    iu, lu = u
    nbrs = Tuple{Int, Int}[]
    # Contemporaneous neighbors at lag lu
    if lag_lo <= lu <= lag_hi
        for j in 1:M
            j != iu && adj0[iu, j] && push!(nbrs, (j, lu))
        end
    end
    # Older neighbors (j, lu + dt) -> (iu, lu)
    max_older = min(L, lag_hi - lu)
    for dt in 1:max_older
        lv = lu + dt
        lv < lag_lo && continue
        for j in 1:M
            adj_lag[j, iu, dt] && push!(nbrs, (j, lv))
        end
    end
    # Newer neighbors (iu, lu) -> (j, lu - dt)
    max_newer = min(L, lu - lag_lo)
    for dt in 1:max_newer
        lv = lu - dt
        lv > lag_hi && continue
        for j in 1:M
            adj_lag[iu, j, dt] && push!(nbrs, (j, lv))
        end
    end
    return nbrs
end

# Definite directed edge u --> v (non-conflicted: tail at u, arrow at v)
@inline function _tpl_is_directed(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)::Bool
    return _tpl_mark(cm, lsrc, ltgt, v, u, L) === :tail &&
           _tpl_mark(cm, lsrc, ltgt, u, v, L) === :arrow
end

# Definite bidirected edge u <-> v (non-conflicted: arrow at both endpoints)
@inline function _tpl_is_bidirected(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)::Bool
    return _tpl_mark(cm, lsrc, ltgt, v, u, L) === :arrow &&
           _tpl_mark(cm, lsrc, ltgt, u, v, L) === :arrow
end

# Non-conflicted arrowhead into v: u *-> v
@inline function _tpl_has_arrow_into(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int,
)::Bool
    m_v = _tpl_mark(cm, lsrc, ltgt, u, v, L)
    m_u = _tpl_mark(cm, lsrc, ltgt, v, u, L)
    return m_v === :arrow && m_u !== :none && m_u !== :conflict
end

# Potentially directed step u -> v (strictly non-conflicted when allow_conflict=false)
@inline function _tpl_pd_step(
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    L::Int;
    allow_conflict::Bool = false,
)::Bool
    u == v && return false
    m_u = _tpl_mark(cm, lsrc, ltgt, v, u, L)
    m_v = _tpl_mark(cm, lsrc, ltgt, u, v, L)
    (m_u === :none || m_v === :none) && return false
    if m_u === :conflict || m_v === :conflict
        return allow_conflict && (u[2] >= v[2])
    end
    return _pd_step(m_u, m_v)
end

# Test whether pair (u, v) was actually tested during discovery (not untested NaN / omitted lag-0)
@inline function _tpl_pair_tested(
    res::PAGDiscoveryResult,
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
)::Bool
    u == v && return true
    iu, lu = u
    iv, lv = v
    L = res.max_lag
    dt = abs(lu - lv)
    dt > L && return true # non-adjacent by stationary max-lag support L
    if dt == 0
        res.include_contemporaneous || return false
        return isfinite(res.contemp_pvalue[iu, iv])
    elseif lu > lv
        return isfinite(res.pvalue[iu, iv, dt])
    else
        return isfinite(res.pvalue[iv, iu, dt])
    end
end

# Check whether any pair in the lag-0:L template was untested
function _pag_has_untested_pairs(res::PAGDiscoveryResult)::Bool
    M = length(res.names)
    L = res.max_lag
    res.include_contemporaneous || return true
    for i in 1:M, j in 1:M
        if i != j && !isfinite(res.contemp_pvalue[i, j])
            return true
        end
        for lag in 1:L
            !isfinite(res.pvalue[i, j, lag]) && return true
        end
    end
    return false
end

# Check whether an unshielded triple (u, v, w) has a recorded sepset containing v
function _sepset_lookup(
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
    u::Tuple{Int, Int},
    w::Tuple{Int, Int},
    L::Int,
)
    iu, lu = u
    iw, lw = w
    dt = abs(lu - lw)
    dt > L && return (found = false, S = Tuple{Int, Int}[], shift = 0)
    shift = min(lu, lw)
    if dt == 0
        key = iu < iw ? (iu, iw) : (iw, iu)
        S = get(sepset0, key, nothing)
        return S === nothing ? (found = false, S = Tuple{Int, Int}[], shift = shift) :
                               (found = true, S = S, shift = shift)
    elseif lu > lw
        S = get(sepset_lag, (iu, iw, dt), nothing)
        return S === nothing ? (found = false, S = Tuple{Int, Int}[], shift = shift) :
                               (found = true, S = S, shift = shift)
    else
        S = get(sepset_lag, (iw, iu, dt), nothing)
        return S === nothing ? (found = false, S = Tuple{Int, Int}[], shift = shift) :
                               (found = true, S = S, shift = shift)
    end
end

function _is_certified_noncollider_unshielded(
    u::Tuple{Int, Int},
    v::Tuple{Int, Int},
    w::Tuple{Int, Int},
    L::Int,
    collider_rule::Symbol,
    has_sepsets::Bool,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
)::Bool
    abs(u[2] - w[2]) > L && return false
    if collider_rule === :standard
        has_sepsets || return true
        lk = _sepset_lookup(sepset0, sepset_lag, u, w, L)
        return lk.found
    else
        has_sepsets || return false
        lk = _sepset_lookup(sepset0, sepset_lag, u, w, L)
        lk.found || return false
        v_shifted = (v[1], v[2] - lk.shift)
        return v_shifted in lk.S
    end
end

# Possible descendants of `seeds` inside `[0, H]`
function _tpl_possible_descendants(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    seeds::AbstractVector{Tuple{Int, Int}},
    M::Int,
    L::Int,
    H::Int;
    allow_conflict::Bool = false,
)
    vis = Set{Tuple{Int, Int}}(seeds)
    queue = collect(seeds)
    head = 1
    while head <= length(queue)
        u = queue[head]; head += 1
        for w in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
            w in vis && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, w, L; allow_conflict = allow_conflict)
                push!(vis, w)
                push!(queue, w)
            end
        end
    end
    return vis
end

# Possible ancestors of `seeds` inside `[0, H]`
function _tpl_possible_ancestors(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    seeds::AbstractVector{Tuple{Int, Int}},
    M::Int,
    L::Int,
    H::Int;
    allow_conflict::Bool = false,
)
    vis = Set{Tuple{Int, Int}}(seeds)
    queue = collect(seeds)
    head = 1
    while head <= length(queue)
        v = queue[head]; head += 1
        for u in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
            u in vis && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, v, L; allow_conflict = allow_conflict)
                push!(vis, u)
                push!(queue, u)
            end
        end
    end
    return vis
end

# Definite ancestors of `seeds` inside `[0, H]` (using only definite directed edges u --> v)
function _tpl_definite_ancestors(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    seeds::AbstractVector{Tuple{Int, Int}},
    M::Int,
    L::Int,
    H::Int,
)
    vis = Set{Tuple{Int, Int}}(seeds)
    queue = collect(seeds)
    head = 1
    while head <= length(queue)
        v = queue[head]; head += 1
        for u in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
            u in vis && continue
            if _tpl_is_directed(cm, lsrc, ltgt, u, v, L)
                push!(vis, u)
                push!(queue, u)
            end
        end
    end
    return vis
end

# -------------------------------------------------------------------------
# 1. Exact Zhang (2008, JMLR Def. 8 & Lemma 9) Edge Visibility
# -------------------------------------------------------------------------

"""
    PAGVisibleEdge

Visibility record for a single definite directed edge `(src, t - lag) --> (tgt, t)` in a
stationary time-series PAG (Zhang 2008, *JMLR* 9, Definition 8 & Lemma 9):

- `source`, `target`: `(node_index, lag)` tuples with target normalized to `(tgt, 0)`
- `source_name`, `target_name`: human-readable node labels
- `lag`: edge lag `0 <= lag <= max_lag`
- `visible`: `true` iff the edge is Zhang-visible (cannot share a latent confounder in any
  compatible DAG with latent variables)
- `witness_type`: `:direct_arrowhead` (Case 1: `Z *-> X` with `Z ∉ adj(Y)`),
  `:collider_path` (Case 2: `Z *-> V_1 <-> ... <-> V_k <-> X` with every `V_m --> Y` and
  `Z ∉ adj(Y)`), or `:none` (invisible)
- `witness_path`: ordered vertices `[Z]` (Case 1) or `[Z, V_1, ..., V_k]` (Case 2) certifying
  visibility, or empty when invisible. Note that stationary witnesses can lie at lags
  outside `0:max_lag` (specifically in `[-max_lag, 2*max_lag]`).
"""
struct PAGVisibleEdge
    source::Tuple{Int, Int}
    target::Tuple{Int, Int}
    source_name::String
    target_name::String
    lag::Int
    visible::Bool
    witness_type::Symbol
    witness_path::Vector{Tuple{Int, Int}}
end

"""
    PAGVisibilityResult

Output of `pag_visible_edges(res::PAGDiscoveryResult)`:

- `names`: observed node labels of length `M`
- `max_lag`: maximum edge lag `L`
- `edges`: all definite directed edges (`-->`) in the stationary PAG template with their
  visibility status and auditable witnesses
- `visible_contemp`: `M × M` `BitMatrix` (`visible_contemp[i, j]` = `(i, t) --> (j, t)` visible)
- `visible_lagged`: `M × M × max_lag` `BitArray{3}` (`visible_lagged[i, j, τ]` = `(i, t-τ) --> (j, t)` visible)
- `visible_any`: `M × M` `BitMatrix` (any visible definite directed edge `i --> j` across lags `0:max_lag`)
- `n_definite`, `n_visible`, `n_invisible`: summary counts.
"""
struct PAGVisibilityResult
    names::Vector{String}
    max_lag::Int
    edges::Vector{PAGVisibleEdge}
    visible_contemp::BitMatrix
    visible_lagged::BitArray{3}
    visible_any::BitMatrix
    n_definite::Int
    n_visible::Int
    n_invisible::Int
end

function Base.show(io::IO, r::PAGVisibilityResult)
    @printf(io,
            "PAGVisibilityResult(M=%d, max_lag=%d | %d definite --> edges: %d visible, %d invisible)",
            length(r.names), r.max_lag, r.n_definite, r.n_visible, r.n_invisible)
end

# Exact Zhang (2008, Def. 8) visibility test for a definite directed edge u --> v in the
# infinite stationary repeating PAG with edge-lag support L.
# Translates v to lag 0 so u = (i, du) with 0 <= du <= L and v = (j, 0).
# Every Case 1 witness lies in [du - L, du + L] ⊆ [-L, 2L]; every Case 2 internal parent
# of v lies strictly in [0, L], and every Case 2 external witness lies in [-L, 2L].
function _pag_edge_visibility(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    u_raw::Tuple{Int, Int},
    v_raw::Tuple{Int, Int},
    M::Int,
    L::Int;
    pair_tested_fn::Union{Nothing, Function} = nothing,
)
    # Shift by v_raw[2] so v = (j, 0) and u = (i, du)
    shift = v_raw[2]
    du = u_raw[2] - shift
    (du < 0 || du > L) && return (visible = false, witness_type = :none, witness_path = Tuple{Int, Int}[])
    u = (u_raw[1], du)
    v = (v_raw[1], 0)
    _tpl_is_directed(cm, lsrc, ltgt, u, v, L) ||
        return (visible = false, witness_type = :none, witness_path = Tuple{Int, Int}[])

    is_cert_nonadj(w::Tuple{Int, Int}) = begin
        w == v && return false
        _tpl_adjacent(cm, lsrc, ltgt, w, v, L) && return false
        if pair_tested_fn !== nothing
            return pair_tested_fn(w, v)
        end
        return true
    end

    # Case 1: Direct arrowhead Z *-> u with Z non-adjacent to v (certified non-adjacent!)
    # Search entire stationary neighborhood [du - L, du + L] ⊆ [-L, 2L].
    for w in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, du - L, du + L)
        (w == u || w == v) && continue
        if _tpl_has_arrow_into(cm, lsrc, ltgt, w, u, L) && is_cert_nonadj(w)
            return (visible = true, witness_type = :direct_arrowhead,
                    witness_path = [(w[1], w[2] + shift)])
        end
    end

    # Case 2: Collider path Z *-> V_1 <-> V_2 <-> ... <-> V_k <-> u (k >= 1)
    # where every V_m is a definite parent of v = (j, 0) (hence lag ∈ [0, L] strictly!)
    # and Z is certified non-adjacent to v (lag ∈ [-L, 2L]).
    def_parents_v = Set{Tuple{Int, Int}}()
    for p in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, L)
        p == u && continue
        _tpl_is_directed(cm, lsrc, ltgt, p, v, L) && push!(def_parents_v, p)
    end
    isempty(def_parents_v) &&
        return (visible = false, witness_type = :none, witness_path = Tuple{Int, Int}[])

    # BFS backward from u over bidirected edges restricted to def_parents_v
    parent_map = Dict{Tuple{Int, Int}, Tuple{Int, Int}}()
    queue = Tuple{Int, Int}[]
    for vm in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, L)
        if (vm in def_parents_v) && _tpl_is_bidirected(cm, lsrc, ltgt, vm, u, L)
            if !haskey(parent_map, vm)
                parent_map[vm] = u
                push!(queue, vm)
            end
        end
    end

    head = 1
    while head <= length(queue)
        curr = queue[head]; head += 1
        # Check external witness Z *-> curr with Z certified non-adjacent to v
        for z in _tpl_neighbors_in_range(adj0, adj_lag, curr, M, L, curr[2] - L, curr[2] + L)
            (z == u || z == v || z == curr) && continue
            if _tpl_has_arrow_into(cm, lsrc, ltgt, z, curr, L) && is_cert_nonadj(z)
                # Reconstruct [Z, V_1=curr, V_2, ..., V_k] (Z ∉ def_parents_v so path is simple!)
                path = Tuple{Int, Int}[(z[1], z[2] + shift)]
                node = curr
                while node != u
                    push!(path, (node[1], node[2] + shift))
                    node = parent_map[node]
                end
                return (visible = true, witness_type = :collider_path, witness_path = path)
            end
        end
        # Expand bidirected collider path to another definite parent of v
        for prev in _tpl_neighbors_in_range(adj0, adj_lag, curr, M, L, 0, L)
            if (prev in def_parents_v) && !haskey(parent_map, prev) &&
               _tpl_is_bidirected(cm, lsrc, ltgt, prev, curr, L)
                parent_map[prev] = curr
                push!(queue, prev)
            end
        end
    end

    return (visible = false, witness_type = :none, witness_path = Tuple{Int, Int}[])
end

"""
    pag_visible_edges(res::PAGDiscoveryResult) -> PAGVisibilityResult

Classify every definite directed edge (`-->`) in a stationary time-series PAG as
**visible** (unconfounded in every compatible DAG with latent variables) or **invisible**
using Zhang (2008, *JMLR* 9, Definition 8 & Lemma 9), returning explicit auditable
witness paths (`:direct_arrowhead` or `:collider_path`).

Searches the exact infinite-time stationary witness neighborhood `[-max_lag, 2*max_lag]`
(catching both older-than-window witnesses `t - (lag + k)` and future bidirected witnesses)
and never accepts an untested pair as a certified non-adjacency.
"""
function pag_visible_edges(res::PAGDiscoveryResult)
    M = length(res.names)
    L = res.max_lag
    cm = res.contemp_mark
    lsrc = res.lag_src_mark
    ltgt = res.lag_tgt_mark
    adj0, adj_lag = _pag_window_adj(cm, lsrc, ltgt)
    pair_tested_fn = (w, v) -> _tpl_pair_tested(res, w, v)

    edges = PAGVisibleEdge[]
    vis0 = falses(M, M)
    vis_lag = falses(M, M, L)
    vis_any = falses(M, M)

    # Contemporaneous definite edges (i, 0) --> (j, 0)
    for i in 1:M, j in 1:M
        i == j && continue
        if cm[j, i] === :tail && cm[i, j] === :arrow
            chk = _pag_edge_visibility(adj0, adj_lag, cm, lsrc, ltgt, (i, 0), (j, 0), M, L;
                                       pair_tested_fn = pair_tested_fn)
            push!(edges, PAGVisibleEdge(
                (i, 0), (j, 0), res.names[i], res.names[j], 0,
                chk.visible, chk.witness_type, chk.witness_path,
            ))
            if chk.visible
                vis0[i, j] = true
                vis_any[i, j] = true
            end
        end
    end

    # Lagged definite edges (i, lag) --> (j, 0)
    for lag in 1:L, i in 1:M, j in 1:M
        if lsrc[i, j, lag] === :tail && ltgt[i, j, lag] === :arrow
            chk = _pag_edge_visibility(adj0, adj_lag, cm, lsrc, ltgt, (i, lag), (j, 0), M, L;
                                       pair_tested_fn = pair_tested_fn)
            push!(edges, PAGVisibleEdge(
                (i, lag), (j, 0), res.names[i], res.names[j], lag,
                chk.visible, chk.witness_type, chk.witness_path,
            ))
            if chk.visible
                vis_lag[i, j, lag] = true
                vis_any[i, j] = true
            end
        end
    end

    n_def = length(edges)
    n_vis = count(e -> e.visible, edges)
    return PAGVisibilityResult(
        copy(res.names), L, edges, vis0, vis_lag, vis_any,
        n_def, n_vis, n_def - n_vis,
    )
end

# -------------------------------------------------------------------------
# 2. Exact Perković et al. (2018) Generalized Adjustment Criterion (GAC)
# -------------------------------------------------------------------------

"""
    PAGAdjustmentResult

Output of `pag_adjustment_sets(res, src, tgt; src_lag=0, ...)` certifying valid back-door
adjustment sets for the total causal effect of `(src, t - src_lag)` on `(tgt, t)` in a
stationary time-series PAG (no selection bias) via Perković, Textor, Kalisch & Maathuis
(2018, *JMLR* 18, Definitions 3–5, Lemma 10, Theorem 14 & Corollary 4.21):

- `source`, `target`: `(node_index, lag)` tuples for treatment `(src, src_lag)` and outcome `(tgt, 0)`
- `source_name`, `target_name`: human-readable labels
- `status`: one of:
  - `:identifiably_zero` (no potentially directed path from `source` to `target`; exact
    structural total effect is `0.0`; `canonical_set === nothing` and `minimal_sets` is empty
    since no regression adjustment certificate is needed or implied),
  - `:amenable` (amenable, boundary-certified, and `canonical_set` blocks all proper
    definite-status noncausal paths; total causal effect is point-identified by adjustment),
  - `:not_amenable` (at least one proper potentially directed path starts with a non-visible
    or circle edge, so no single adjustment set works across the entire PAG),
  - `:no_valid_set` (amenable, yet an unblockable proper definite-status noncausal path
    remains open inside `[0, horizon]` even under `Adjust(X, Y, G)`),
  - `:boundary_unresolved` (an open noncausal path can escape past the unrolled past horizon
    `horizon`, so stationary infinite-past validity cannot be certified without a larger horizon),
  - `:search_incomplete` (blocking search hit `max_dfs_steps` without finding an open path;
    does not certify validity),
  - `:untested` (the PAG contains untested pairs — e.g. `include_contemporaneous = false`
    or `NaN` p-values — so non-adjacencies cannot be certified),
  - `:conflicted` (a `:conflict` mark lies on a candidate potentially directed path).
- `amenable`, `identifiable`: booleans (`identifiable` is `true` for `:identifiably_zero`
  and `:amenable`)
- `forbidden_set`: Perković forbidden set `Forb(X, Y) = PossDe(pdp(X, Y) \\ {X})` (excludes `X`)
- `canonical_set`: Perković canonical adjustment set `Adjust(X, Y, G)` when `:amenable`
  (`nothing` otherwise, including `:identifiably_zero`)
- `minimal_sets`: inclusion-minimal valid subsets of `canonical_set` (empty when not `:amenable`)
- `minimal_enumeration_complete`: `true` iff exhaustive subset search found all minimal sets
  (including minimum-cardinality sets); `false` if greedy inclusion-minimal reduction was used
- `horizon`: unrolled stationary past horizon `H` used for identification (`>= src_lag`)
- `boundary_certified`: `true` iff infinite-past closure beyond `horizon` was certified
- `blocking_path`: witness path explaining `:not_amenable`, `:no_valid_set`,
  `:boundary_unresolved`, or `:conflicted` (empty otherwise).
"""
struct PAGAdjustmentResult
    source::Tuple{Int, Int}
    target::Tuple{Int, Int}
    source_name::String
    target_name::String
    status::Symbol
    amenable::Bool
    identifiable::Bool
    forbidden_set::Vector{Tuple{Int, Int}}
    canonical_set::Union{Nothing, Vector{Tuple{Int, Int}}}
    minimal_sets::Vector{Vector{Tuple{Int, Int}}}
    blocking_path::Vector{Tuple{Int, Int}}
    names::Vector{String}
    horizon::Int
    boundary_certified::Bool
    minimal_enumeration_complete::Bool
end

function Base.show(io::IO, r::PAGAdjustmentResult)
    fmt(S) = "[" * join([_pag_node_label(r.names, v) for v in S], ", ") * "]"
    if r.status === :amenable && r.canonical_set !== nothing
        @printf(io,
                "PAGAdjustmentResult(%s -> %s | :amenable, H=%d, boundary_certified=%s, canonical=%s, %d minimal set%s)",
                r.source_name, r.target_name, r.horizon, string(r.boundary_certified),
                fmt(r.canonical_set), length(r.minimal_sets), length(r.minimal_sets) == 1 ? "" : "s")
    elseif r.status === :identifiably_zero
        @printf(io, "PAGAdjustmentResult(%s -> %s | :identifiably_zero, total effect = 0)",
                r.source_name, r.target_name)
    else
        @printf(io, "PAGAdjustmentResult(%s -> %s | :%s, H=%d, amenable=%s, identifiable=false)",
                r.source_name, r.target_name, String(r.status), r.horizon, string(r.amenable))
    end
end

# Shortest simple path from `start` to `goal` in the possibly-directed graph (with optional
# forbidden set of vertices to avoid), used only to build clean witness paths.
function _shortest_pd_path(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    start::Tuple{Int, Int},
    goal::Tuple{Int, Int},
    M::Int,
    L::Int,
    H::Int;
    allow_conflict::Bool = false,
    avoid::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}(),
)
    start == goal && return Tuple{Int, Int}[start]
    parent = Dict{Tuple{Int, Int}, Tuple{Int, Int}}()
    visited = Set{Tuple{Int, Int}}([start])
    queue = Tuple{Int, Int}[start]
    head = 1
    while head <= length(queue)
        u = queue[head]; head += 1
        for w in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
            (w in visited || (w != goal && (w in avoid))) && continue
            _tpl_pd_step(cm, lsrc, ltgt, u, w, L; allow_conflict = allow_conflict) || continue
            parent[w] = u
            if w == goal
                path = Tuple{Int, Int}[goal]
                cur = goal
                while cur != start
                    cur = parent[cur]
                    pushfirst!(path, cur)
                end
                return path
            end
            push!(visited, w)
            push!(queue, w)
        end
    end
    return nothing
end

# Exact O(V + E) computation of:
#   - `first_edges`: exact set of v1 such that (src, v1) is the first edge of a simple
#     strict proper potentially directed path from src to tgt,
#   - `pdp_core`: exact set of non-src vertices lying on fwd_strict ∩ bwd_strict
#     (proved: PossDe(pdp_core) == Forb(src, tgt) exactly!),
#   - `conflict_witness`: exact simple conflict-bearing potentially directed path from src
#     to tgt if ANY conflicted edge lies on a simple conflict-tolerant p.d. path, else empty.
function _pag_pd_reachability(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    src::Tuple{Int, Int},
    tgt::Tuple{Int, Int},
    M::Int,
    L::Int,
    H::Int,
)
    # 1. Strict forward reachability from src (in [0, H], in fact lags 0:src[2])
    fwd_strict = Set{Tuple{Int, Int}}([src])
    q = Tuple{Int, Int}[src]
    h = 1
    while h <= length(q)
        u = q[h]; h += 1
        u == tgt && continue
        for w in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
            w in fwd_strict && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, w, L; allow_conflict = false)
                push!(fwd_strict, w)
                push!(q, w)
            end
        end
    end

    # 2. Strict backward reachability to tgt in G \ {src}
    bwd_strict = Set{Tuple{Int, Int}}([tgt])
    q = Tuple{Int, Int}[tgt]
    h = 1
    while h <= length(q)
        v = q[h]; h += 1
        for u in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
            (u == src || (u in bwd_strict)) && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, v, L; allow_conflict = false)
                push!(bwd_strict, u)
                push!(q, u)
            end
        end
    end

    # Exact first edges of simple proper strict p.d. paths
    first_edges = Tuple{Int, Int}[]
    for v1 in _tpl_neighbors_in_range(adj0, adj_lag, src, M, L, 0, H)
        if (v1 in bwd_strict) && _tpl_pd_step(cm, lsrc, ltgt, src, v1, L; allow_conflict = false)
            push!(first_edges, v1)
        end
    end
    sort!(first_edges)

    # Exact core for forbidden set (PossDe(pdp_core) == Forb(src, tgt))
    pdp_core = Tuple{Int, Int}[]
    for v in fwd_strict
        v == src && continue
        (v in bwd_strict) && push!(pdp_core, v)
    end
    sort!(pdp_core)

    # 3. Conflict-tolerant reachability to catch BOTH first-step AND internal conflicted edges!
    fwd_conf = Set{Tuple{Int, Int}}([src])
    q = Tuple{Int, Int}[src]
    h = 1
    while h <= length(q)
        u = q[h]; h += 1
        u == tgt && continue
        for w in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
            w in fwd_conf && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, w, L; allow_conflict = true)
                push!(fwd_conf, w)
                push!(q, w)
            end
        end
    end

    bwd_conf = Set{Tuple{Int, Int}}([tgt])
    q = Tuple{Int, Int}[tgt]
    h = 1
    while h <= length(q)
        v = q[h]; h += 1
        for u in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
            (u == src || (u in bwd_conf)) && continue
            if _tpl_pd_step(cm, lsrc, ltgt, u, v, L; allow_conflict = true)
                push!(bwd_conf, u)
                push!(q, u)
            end
        end
    end

    # Search for any conflicted edge (u, v) on a simple conflict-tolerant p.d. path src ~> u -> v ~> tgt
    conflict_witness = Tuple{Int, Int}[]
    for u in sort!(collect(fwd_conf))
        u == tgt && continue
        for v in _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
            (v == src || !(v in bwd_conf)) && continue
            m_u = _tpl_mark(cm, lsrc, ltgt, v, u, L)
            m_v = _tpl_mark(cm, lsrc, ltgt, u, v, L)
            ((m_u === :conflict || m_v === :conflict) && u[2] >= v[2]) || continue
            # Verify existence of a simple path src ~> u followed by edge (u, v) followed by v ~> tgt
            p1 = _shortest_pd_path(adj0, adj_lag, cm, lsrc, ltgt, src, u, M, L, H;
                                   allow_conflict = true, avoid = Set([v, tgt]))
            p1 === nothing && continue
            avoid_set = Set{Tuple{Int, Int}}(p1)
            p2 = _shortest_pd_path(adj0, adj_lag, cm, lsrc, ltgt, v, tgt, M, L, H;
                                   allow_conflict = true, avoid = avoid_set)
            if p2 !== nothing
                conflict_witness = vcat(p1, p2)
                break
            end
            # Fallback: try finding p2 first then p1 avoiding p2 (in case shortest p1 collided with p2)
            p2b = _shortest_pd_path(adj0, adj_lag, cm, lsrc, ltgt, v, tgt, M, L, H;
                                    allow_conflict = true, avoid = Set([src, u]))
            if p2b !== nothing
                p1b = _shortest_pd_path(adj0, adj_lag, cm, lsrc, ltgt, src, u, M, L, H;
                                        allow_conflict = true, avoid = Set(p2b))
                if p1b !== nothing
                    conflict_witness = vcat(p1b, p2b)
                    break
                end
            end
        end
        isempty(conflict_witness) || break
    end

    return (
        first_edges = first_edges,
        pdp_core = pdp_core,
        conflict_witness = conflict_witness,
    )
end

# Identify past-boundary portal vertices in [max(0, H - L + 1), H] that have at least one
# stationary incoming edge from a vertex at lag > H.
function _past_boundary_portals(
    adj_lag::BitArray{3},
    M::Int,
    L::Int,
    H::Int,
)
    portals = Set{Tuple{Int, Int}}()
    lag_start = max(0, H - L + 1)
    for lu in lag_start:H
        min_dt = (H + 1) - lu
        for iu in 1:M
            found = false
            for dt in min_dt:L
                for j in 1:M
                    if adj_lag[j, iu, dt]
                        found = true
                        break
                    end
                end
                found && break
            end
            found && push!(portals, (iu, lu))
        end
    end
    return portals
end

# Exact simple-path definite-status noncausal blocking verifier (Perković et al. 2018,
# Defs. 3–5, Lemma 10, Thm. 14) with optional infinite-past boundary-closure check via
# virtual past portal `P_past = (0, H + 1)`.
#
# Guarantees:
#   - Strictly simple paths (no repeated vertices -> immune to non-simple walks!).
#   - Shielded circle triples are NOT definite-status -> pruned (matches exact MAG classes!).
#   - Unshielded circle triples are definite non-colliders only when certified (under
#     :conservative, requires v ∈ sepset(u, w); otherwise conservatively treated as open!).
#   - If step budget `max_dfs_steps` is exhausted without finding an open path, returns
#     `search_incomplete = true` (NEVER silently certifies `blocked = true`!).
function _pag_check_noncausal_blocked(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    src::Tuple{Int, Int},
    tgt::Tuple{Int, Int},
    Z::Set{Tuple{Int, Int}},
    M::Int,
    L::Int,
    H::Int;
    collider_rule::Symbol = :standard,
    has_sepsets::Bool = false,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
    check_past_boundary::Bool = true,
    max_dfs_steps::Int = 500_000,
)
    poss_an_Z = _tpl_possible_ancestors(adj0, adj_lag, cm, lsrc, ltgt, collect(Z), M, L, H)
    P_past = (0, H + 1)
    portals = check_past_boundary ? _past_boundary_portals(adj_lag, M, L, H) : Set{Tuple{Int, Int}}()

    # Precompute neighbor lists inside [0, H] for fast DFS
    nbr_cache = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    for lag in 0:H, i in 1:M
        u = (i, lag)
        nbr_cache[u] = _tpl_neighbors_in_range(adj0, adj_lag, u, M, L, 0, H)
    end
    portal_list = sort!(collect(portals))

    # Triple transition check: can a simple definite-status path continue prev - curr - nxt?
    function _triple_is_open(prev::Tuple{Int, Int}, curr::Tuple{Int, Int}, nxt::Tuple{Int, Int})::Bool
        if curr == P_past
            return prev != nxt
        end
        m_prev = prev == P_past ? :arrow : _tpl_mark(cm, lsrc, ltgt, prev, curr, L)
        m_next = nxt == P_past ? :arrow : _tpl_mark(cm, lsrc, ltgt, nxt, curr, L)
        (m_prev === :none || m_next === :none) && return false
        (m_prev === :conflict || m_next === :conflict) && return true
        # Definite collider: *-> curr <-*
        if m_prev === :arrow && m_next === :arrow
            return curr in poss_an_Z
        end
        # Definite non-collider via tail: --* curr or curr *--
        if m_prev === :tail || m_next === :tail
            return !(curr in Z)
        end
        # Remaining cases: at least one :circle at curr, no :tail, not both :arrow
        if prev == P_past || nxt == P_past
            # Hidden vertex beyond H may be non-adjacent and uncertified -> conservatively open
            return true
        end
        # Shielded circle triple -> NOT a definite-status path (Perković et al. 2018 Def. 4)!
        _tpl_adjacent(cm, lsrc, ltgt, prev, nxt, L) && return false
        # Unshielded triple with circle at curr:
        if _is_certified_noncollider_unshielded(
            prev, curr, nxt, L, collider_rule, has_sepsets, sepset0, sepset_lag,
        )
            return !(curr in Z)
        else
            # Ambiguous unshielded triple (e.g. conservative FCI or beyond-L pair): open!
            return true
        end
    end

    function _run_dfs(allow_past::Bool)
        # First check direct noncausal edge src - tgt (length-1 path!)
        if _tpl_adjacent(cm, lsrc, ltgt, src, tgt, L) &&
           !_tpl_pd_step(cm, lsrc, ltgt, src, tgt, L; allow_conflict = false)
            return (found = true, incomplete = false, path = Tuple{Int, Int}[src, tgt])
        end

        in_path = Set{Tuple{Int, Int}}([src])
        path = Tuple{Int, Int}[src]
        steps = Ref(0)
        incomplete = Ref(false)
        found_path = Tuple{Int, Int}[]

        function dfs(prev::Tuple{Int, Int}, curr::Tuple{Int, Int}, still_pd::Bool)::Bool
            steps[] += 1
            if steps[] > max_dfs_steps
                incomplete[] = true
                return false
            end

            # Candidate next vertices from curr
            if curr == P_past
                cands = portal_list
            else
                cands = nbr_cache[curr]
            end

            # Check if tgt is directly reachable in one step from curr
            for nxt in cands
                nxt == tgt || continue
                if _triple_is_open(prev, curr, tgt)
                    nxt_pd = still_pd && (curr != P_past) &&
                             _tpl_pd_step(cm, lsrc, ltgt, curr, tgt, L; allow_conflict = false)
                    if !nxt_pd
                        push!(path, tgt)
                        append!(found_path, path)
                        pop!(path)
                        return true
                    end
                end
            end

            # Expand internal neighbors
            for nxt in cands
                (nxt == tgt || (nxt in in_path)) && continue
                _triple_is_open(prev, curr, nxt) || continue
                nxt_pd = still_pd && (curr != P_past) &&
                         _tpl_pd_step(cm, lsrc, ltgt, curr, nxt, L; allow_conflict = false)
                push!(in_path, nxt)
                push!(path, nxt)
                if dfs(curr, nxt, nxt_pd)
                    return true
                end
                pop!(path)
                delete!(in_path, nxt)
                incomplete[] && return false
            end

            # Expand into virtual past portal P_past if curr is a past portal
            if allow_past && curr != P_past && (curr in portals) && !(P_past in in_path)
                if _triple_is_open(prev, curr, P_past)
                    push!(in_path, P_past)
                    push!(path, P_past)
                    if dfs(curr, P_past, false)
                        return true
                    end
                    pop!(path)
                    delete!(in_path, P_past)
                    incomplete[] && return false
                end
            end
            return false
        end

        # Launch from every first neighbor of src
        for v1 in nbr_cache[src]
            v1 == tgt && continue # length-1 already checked above
            pd1 = _tpl_pd_step(cm, lsrc, ltgt, src, v1, L; allow_conflict = false)
            push!(in_path, v1)
            push!(path, v1)
            if dfs(src, v1, pd1)
                return (found = true, incomplete = false, path = found_path)
            end
            pop!(path)
            delete!(in_path, v1)
            incomplete[] && return (found = false, incomplete = true, path = Tuple{Int, Int}[])
        end

        # Launch directly into P_past if src itself is a past portal (src <-* w with w > H)
        if allow_past && (src in portals)
            push!(in_path, P_past)
            push!(path, P_past)
            if dfs(src, P_past, false)
                return (found = true, incomplete = false, path = found_path)
            end
            pop!(path)
            delete!(in_path, P_past)
            incomplete[] && return (found = false, incomplete = true, path = Tuple{Int, Int}[])
        end

        return (found = false, incomplete = false, path = Tuple{Int, Int}[])
    end

    # Phase 1: Internal [0, H] check (no past portal)
    r_int = _run_dfs(false)
    if r_int.found
        return (blocked = false, boundary_open = false, search_incomplete = false,
                open_path = r_int.path)
    elseif r_int.incomplete
        return (blocked = false, boundary_open = false, search_incomplete = true,
                open_path = Tuple{Int, Int}[])
    end

    # Phase 2: Past-boundary check via P_past
    if check_past_boundary && !isempty(portals)
        r_past = _run_dfs(true)
        if r_past.found
            return (blocked = false, boundary_open = true, search_incomplete = false,
                    open_path = r_past.path)
        elseif r_past.incomplete
            return (blocked = false, boundary_open = false, search_incomplete = true,
                    open_path = Tuple{Int, Int}[])
        end
    end

    return (blocked = true, boundary_open = false, search_incomplete = false,
            open_path = Tuple{Int, Int}[])
end

# Evaluate GAC adjustment at a fixed horizon H
function _pag_adjustment_at_horizon(
    names::Vector{String},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    src_i::Int,
    tgt_j::Int,
    src_lag::Int,
    H::Int;
    max_minimal_sets::Int = 16,
    max_minimal_candidates::Int = 12,
    collider_rule::Symbol = :standard,
    has_sepsets::Bool = false,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
    pair_tested_fn::Union{Nothing, Function} = nothing,
    check_past_boundary::Bool = true,
    max_dfs_steps::Int = 500_000,
)
    M = length(names)
    L = size(lsrc, 3)
    src = (src_i, src_lag)
    tgt = (tgt_j, 0)
    src_lbl = _pag_node_label(names, src)
    tgt_lbl = _pag_node_label(names, tgt)
    adj0, adj_lag = _pag_window_adj(cm, lsrc, ltgt)

    # 1. Exact O(V + E) causal reachability & conflict check
    reach = _pag_pd_reachability(adj0, adj_lag, cm, lsrc, ltgt, src, tgt, M, L, H)

    if !isempty(reach.conflict_witness)
        return PAGAdjustmentResult(
            src, tgt, src_lbl, tgt_lbl, :conflicted, false, false,
            Tuple{Int, Int}[], nothing, Vector{Vector{Tuple{Int, Int}}}(),
            reach.conflict_witness, copy(names), H, false, true,
        )
    end

    # 2. No potentially directed path -> :identifiably_zero (structural zero, NOT adjustment!)
    if isempty(reach.first_edges)
        return PAGAdjustmentResult(
            src, tgt, src_lbl, tgt_lbl, :identifiably_zero, true, true,
            Tuple{Int, Int}[], nothing, Vector{Vector{Tuple{Int, Int}}}(),
            Tuple{Int, Int}[], copy(names), H, true, true,
        )
    end

    # 3. Forbidden set Forb(X, Y) = PossDe(pdp(X, Y) \ {X}) (excludes X per Perković Def. 11!)
    forb_set = _tpl_possible_descendants(adj0, adj_lag, cm, lsrc, ltgt, reach.pdp_core, M, L, H)
    delete!(forb_set, src)
    forb_vec = sort!(collect(forb_set))

    # 4. Amenability: every first edge (src, v1) must be definite directed AND Zhang-visible!
    for v1 in reach.first_edges
        vis = _pag_edge_visibility(adj0, adj_lag, cm, lsrc, ltgt, src, v1, M, L;
                                   pair_tested_fn = pair_tested_fn)
        if !vis.visible
            p_tail = _shortest_pd_path(adj0, adj_lag, cm, lsrc, ltgt, v1, tgt, M, L, H;
                                       allow_conflict = false, avoid = Set([src]))
            wpath = p_tail === nothing ? Tuple{Int, Int}[src, v1] : vcat([src], p_tail)
            return PAGAdjustmentResult(
                src, tgt, src_lbl, tgt_lbl, :not_amenable, false, false,
                forb_vec, nothing, Vector{Vector{Tuple{Int, Int}}}(),
                wpath, copy(names), H, false, true,
            )
        end
    end

    # 5. Canonical adjustment set Adjust(X, Y, G) = PossAn({X, Y}) \ (Forb(X, Y) ∪ {X, Y})
    poss_an_xy = _tpl_possible_ancestors(adj0, adj_lag, cm, lsrc, ltgt, [src, tgt], M, L, H)
    canon_set = setdiff(poss_an_xy, forb_set)
    delete!(canon_set, src)
    delete!(canon_set, tgt)
    canon_vec = sort!(collect(canon_set))

    chk = _pag_check_noncausal_blocked(
        adj0, adj_lag, cm, lsrc, ltgt, src, tgt, canon_set, M, L, H;
        collider_rule = collider_rule, has_sepsets = has_sepsets,
        sepset0 = sepset0, sepset_lag = sepset_lag,
        check_past_boundary = check_past_boundary, max_dfs_steps = max_dfs_steps,
    )
    if !chk.blocked
        st = chk.search_incomplete ? :search_incomplete :
             chk.boundary_open ? :boundary_unresolved : :no_valid_set
        return PAGAdjustmentResult(
            src, tgt, src_lbl, tgt_lbl, st, true, false,
            forb_vec, nothing, Vector{Vector{Tuple{Int, Int}}}(),
            chk.open_path, copy(names), H, !chk.boundary_open && !chk.search_incomplete, true,
        )
    end

    # 6. Inclusion-minimal valid subsets of canonical_set
    minimal_sets = Vector{Vector{Tuple{Int, Int}}}()
    k = length(canon_vec)
    min_complete = true
    if k <= max_minimal_candidates
        # Exact cardinality-ordered enumeration (guaranteed minimum-cardinality first!)
        for sz in 0:k
            length(minimal_sets) >= max_minimal_sets && (min_complete = false; break)
            for idxs in _combs(k, sz)
                sub = Tuple{Int, Int}[canon_vec[i] for i in idxs]
                # Skip supersets of already found minimal sets
                any(ms -> all(v -> v in sub, ms), minimal_sets) && continue
                sub_chk = _pag_check_noncausal_blocked(
                    adj0, adj_lag, cm, lsrc, ltgt, src, tgt, Set{Tuple{Int, Int}}(sub), M, L, H;
                    collider_rule = collider_rule, has_sepsets = has_sepsets,
                    sepset0 = sepset0, sepset_lag = sepset_lag,
                    check_past_boundary = check_past_boundary, max_dfs_steps = max_dfs_steps,
                )
                if sub_chk.blocked
                    push!(minimal_sets, sub)
                    if length(minimal_sets) >= max_minimal_sets
                        min_complete = false
                        break
                    end
                end
            end
        end
    else
        # Iterated deletion to fixed point: guaranteed inclusion-minimal (not minimum cardinality)
        min_complete = false
        cur = copy(canon_vec)
        changed = true
        while changed
            changed = false
            for idx in length(cur):-1:1
                trial = Tuple{Int, Int}[cur[i] for i in eachindex(cur) if i != idx]
                t_chk = _pag_check_noncausal_blocked(
                    adj0, adj_lag, cm, lsrc, ltgt, src, tgt, Set{Tuple{Int, Int}}(trial), M, L, H;
                    collider_rule = collider_rule, has_sepsets = has_sepsets,
                    sepset0 = sepset0, sepset_lag = sepset_lag,
                    check_past_boundary = check_past_boundary, max_dfs_steps = max_dfs_steps,
                )
                if t_chk.blocked
                    cur = trial
                    changed = true
                end
            end
        end
        push!(minimal_sets, cur)
    end

    return PAGAdjustmentResult(
        src, tgt, src_lbl, tgt_lbl, :amenable, true, true,
        forb_vec, canon_vec, minimal_sets, Tuple{Int, Int}[], copy(names),
        H, check_past_boundary, min_complete,
    )
end

# Core GAC solver with auto-horizon extension when horizon === nothing
function _pag_adjustment_core(
    names::Vector{String},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    src_i::Int,
    tgt_j::Int,
    src_lag::Int;
    horizon::Union{Nothing, Int} = nothing,
    max_horizon::Union{Nothing, Int} = nothing,
    max_minimal_sets::Int = 16,
    max_minimal_candidates::Int = 12,
    collider_rule::Symbol = :standard,
    has_sepsets::Bool = false,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
    pair_tested_fn::Union{Nothing, Function} = nothing,
    check_past_boundary::Bool = true,
    max_dfs_steps::Int = 500_000,
)
    L = size(lsrc, 3)
    if horizon !== nothing
        horizon >= src_lag || throw(ArgumentError("horizon ($horizon) must be >= src_lag ($src_lag)."))
        return _pag_adjustment_at_horizon(
            names, cm, lsrc, ltgt, src_i, tgt_j, src_lag, horizon;
            max_minimal_sets = max_minimal_sets,
            max_minimal_candidates = max_minimal_candidates,
            collider_rule = collider_rule, has_sepsets = has_sepsets,
            sepset0 = sepset0, sepset_lag = sepset_lag,
            pair_tested_fn = pair_tested_fn,
            check_past_boundary = check_past_boundary,
            max_dfs_steps = max_dfs_steps,
        )
    end

    # Auto-horizon mode: start at src_lag + L (contains all parents of lags 0:src_lag)
    # and step up to max_H if a past-boundary escape is detected.
    H_start = src_lag + L
    H_max = max_horizon === nothing ? max(src_lag + 3 * L, H_start) : max(H_start, max_horizon)
    last_res = nothing
    for H in H_start:H_max
        res = _pag_adjustment_at_horizon(
            names, cm, lsrc, ltgt, src_i, tgt_j, src_lag, H;
            max_minimal_sets = max_minimal_sets,
            max_minimal_candidates = max_minimal_candidates,
            collider_rule = collider_rule, has_sepsets = has_sepsets,
            sepset0 = sepset0, sepset_lag = sepset_lag,
            pair_tested_fn = pair_tested_fn,
            check_past_boundary = check_past_boundary,
            max_dfs_steps = max_dfs_steps,
        )
        last_res = res
        res.status !== :boundary_unresolved && return res
    end
    return last_res
end

# Lightweight combinations iterator over 1:n of size k
function _combs(n::Int, k::Int)
    out = Vector{Vector{Int}}()
    k == 0 && (push!(out, Int[]); return out)
    k > n && return out
    buf = Vector{Int}(undef, k)
    function rec(start::Int, depth::Int)
        if depth > k
            push!(out, copy(buf))
            return
        end
        for i in start:(n - (k - depth))
            buf[depth] = i
            rec(i + 1, depth + 1)
        end
    end
    rec(1, 1)
    return out
end

"""
    pag_adjustment_sets(res::PAGDiscoveryResult, src::Int, tgt::Int;
                        src_lag::Int=0, horizon=nothing, max_horizon=nothing,
                        max_minimal_sets::Int=16, max_minimal_candidates::Int=12,
                        check_past_boundary::Bool=true, max_dfs_steps::Int=500_000) -> PAGAdjustmentResult
    pag_adjustment_sets(res::PAGDiscoveryResult, src::AbstractString, tgt::AbstractString; ...) -> PAGAdjustmentResult

Compute valid back-door adjustment sets for the total causal effect of `(src, t - src_lag)`
on `(tgt, t)` in a stationary time-series PAG (no selection bias) using the Generalized
Adjustment Criterion of Perković, Textor, Kalisch & Maathuis (2018, *JMLR* 18, Theorem 14 /
Theorem 4.19 & Corollary 4.21).

Separates edge-lag support `res.max_lag` from the unrolled stationary history horizon `H`
(defaulting to `src_lag + max_lag` and auto-extending up to `max_horizon` when needed),
verifying infinite-past boundary closure via a virtual past-portal node so older-than-window
confounders can never produce false point-identification certificates.
"""
function pag_adjustment_sets(
    res::PAGDiscoveryResult,
    src::Int,
    tgt::Int;
    src_lag::Int = 0,
    horizon::Union{Nothing, Int} = nothing,
    max_horizon::Union{Nothing, Int} = nothing,
    max_minimal_sets::Int = 16,
    max_minimal_candidates::Int = 12,
    check_past_boundary::Bool = true,
    max_dfs_steps::Int = 500_000,
)
    M = length(res.names)
    (1 <= src <= M && 1 <= tgt <= M) ||
        throw(ArgumentError("src ($src) and tgt ($tgt) must lie in 1:$M."))
    (0 <= src_lag <= res.max_lag) ||
        throw(ArgumentError("src_lag ($src_lag) must lie in 0:$(res.max_lag)."))
    (src == tgt && src_lag == 0) &&
        throw(ArgumentError("Treatment (src, src_lag) and outcome (tgt, 0) must be distinct vertices."))
    max_minimal_sets >= 1 || throw(ArgumentError("max_minimal_sets must be >= 1."))
    max_minimal_candidates >= 0 || throw(ArgumentError("max_minimal_candidates must be >= 0."))
    max_dfs_steps >= 100 || throw(ArgumentError("max_dfs_steps must be >= 100."))
    if horizon !== nothing && horizon < src_lag
        throw(ArgumentError("horizon ($horizon) must be >= src_lag ($src_lag)."))
    end

    if _pag_has_untested_pairs(res)
        src_v = (src, src_lag); tgt_v = (tgt, 0)
        return PAGAdjustmentResult(
            src_v, tgt_v, _pag_node_label(res.names, src_v), _pag_node_label(res.names, tgt_v),
            :untested, false, false, Tuple{Int, Int}[], nothing,
            Vector{Vector{Tuple{Int, Int}}}(), Tuple{Int, Int}[], copy(res.names),
            horizon === nothing ? src_lag + res.max_lag : horizon, false, true,
        )
    end

    return _pag_adjustment_core(
        res.names, res.contemp_mark, res.lag_src_mark, res.lag_tgt_mark,
        src, tgt, src_lag;
        horizon = horizon, max_horizon = max_horizon,
        max_minimal_sets = max_minimal_sets,
        max_minimal_candidates = max_minimal_candidates,
        collider_rule = res.collider_rule, has_sepsets = res.has_sepsets,
        sepset0 = res.sepset0, sepset_lag = res.sepset_lag,
        pair_tested_fn = (w, v) -> _tpl_pair_tested(res, w, v),
        check_past_boundary = check_past_boundary,
        max_dfs_steps = max_dfs_steps,
    )
end

function pag_adjustment_sets(
    res::PAGDiscoveryResult,
    src::AbstractString,
    tgt::AbstractString;
    kwargs...,
)
    i = findfirst(==(String(src)), res.names)
    j = findfirst(==(String(tgt)), res.names)
    i === nothing && throw(ArgumentError("Unknown source node \"$src\" (available: $(res.names))."))
    j === nothing && throw(ArgumentError("Unknown target node \"$tgt\" (available: $(res.names))."))
    return pag_adjustment_sets(res, i, j; kwargs...)
end

# -------------------------------------------------------------------------
# 3. Complete-MAG Enumeration & Equivalence Verification (LV-IDA)
# -------------------------------------------------------------------------

# Detect any unoriented R4 discriminating path in the PAG within [0, H]:
# ⟨x, q_1, ..., q_k, v, y⟩ (k >= 1) with x ∉ adj(y), every q_i a definite collider on the
# path and a definite parent of y, v adjacent to y, and at least one :circle at v on
# (q_k, v) or (v, y). If found, the input graph is NOT a closed PAG under Zhang's R4!
function _pag_has_unoriented_r4(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    M::Int,
    L::Int,
    H::Int,
)::Bool
    for ly in 0:H, iy in 1:M
        y = (iy, ly)
        # Definite parents of y inside [0, H]
        def_par_y = Set{Tuple{Int, Int}}()
        nbrs_y = _tpl_neighbors_in_range(adj0, adj_lag, y, M, L, 0, H)
        for p in nbrs_y
            _tpl_is_directed(cm, lsrc, ltgt, p, y, L) && push!(def_par_y, p)
        end
        isempty(def_par_y) && continue

        # Candidate discriminated vertices v adjacent to y with a circle mark at v
        for v in nbrs_y
            m_vy_at_v = _tpl_mark(cm, lsrc, ltgt, y, v, L)
            m_yv_at_y = _tpl_mark(cm, lsrc, ltgt, v, y, L)
            # Check neighbors q_k ∈ def_par_y with q_k *-> v (or q_k *-o v)
            for qk in _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
                (qk == y || !(qk in def_par_y)) && continue
                m_qkv_at_v = _tpl_mark(cm, lsrc, ltgt, qk, v, L)
                m_qkv_at_qk = _tpl_mark(cm, lsrc, ltgt, v, qk, L)
                # qk must have arrowhead from v (so qk is a collider on ⟨..., qk, v⟩)
                m_qkv_at_qk === :arrow || continue
                # v must still have an unoriented :circle on (qk, v) or (v, y)
                (m_vy_at_v === :circle || m_qkv_at_v === :circle || m_yv_at_y === :circle) || continue
                # BFS backward from qk over bidirected edges inside def_par_y \ {v} to find
                # x ∉ adj(y) with x *-> q_1
                seen = Set{Tuple{Int, Int}}([y, v, qk])
                queue = Tuple{Int, Int}[qk]
                head = 1
                while head <= length(queue)
                    curr = queue[head]; head += 1
                    for z in _tpl_neighbors_in_range(adj0, adj_lag, curr, M, L, 0, H)
                        (z in seen) && continue
                        if _tpl_has_arrow_into(cm, lsrc, ltgt, z, curr, L) &&
                           !_tpl_adjacent(cm, lsrc, ltgt, z, y, L)
                            return true
                        end
                        if (z in def_par_y) && _tpl_is_bidirected(cm, lsrc, ltgt, z, curr, L)
                            push!(seen, z)
                            push!(queue, z)
                        end
                    end
                end
            end
        end
    end
    return false
end

# Check if lag-0 definite directed subgraph has a directed cycle (O(M^2))
function _has_lag0_directed_cycle(cm::Matrix{Symbol}, M::Int)::Bool
    color = zeros(Int, M) # 0=white, 1=gray, 2=black
    function dfs(u::Int)::Bool
        color[u] = 1
        for v in 1:M
            v == u && continue
            if cm[v, u] === :tail && cm[u, v] === :arrow
                color[v] == 1 && return true
                color[v] == 0 && dfs(v) && return true
            end
        end
        color[u] = 2
        return false
    end
    for i in 1:M
        color[i] == 0 && dfs(i) && return true
    end
    return false
end

# Check almost-directed cycles: any bidirected edge u <-> v with u ∈ An(v) or v ∈ An(u) in [0, H]
function _has_almost_directed_cycle(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    M::Int,
    L::Int,
    H::Int,
)::Bool
    # Precompute definite ancestors of every node at lag 0 (and up to H)
    # By stationarity, checking every template bidirected edge at lag 0 (u=(i,0) <-> v=(j,0))
    # and lagged (u=(i,lag) <-> v=(j,0)) against definite ancestors in [0, max(L, H)] is exact!
    for i in 1:M, j in (i + 1):M
        if cm[i, j] === :arrow && cm[j, i] === :arrow
            an_j = _tpl_definite_ancestors(adj0, adj_lag, cm, lsrc, ltgt, [(j, 0)], M, L, H)
            (i, 0) in an_j && return true
            an_i = _tpl_definite_ancestors(adj0, adj_lag, cm, lsrc, ltgt, [(i, 0)], M, L, H)
            (j, 0) in an_i && return true
        end
    end
    for lag in 1:L, i in 1:M, j in 1:M
        if lsrc[i, j, lag] === :arrow && ltgt[i, j, lag] === :arrow
            an_j = _tpl_definite_ancestors(adj0, adj_lag, cm, lsrc, ltgt, [(j, 0)], M, L, H)
            (i, lag) in an_j && return true
        end
    end
    return false
end

# Check whether any new unshielded collider was created in [0, H] relative to base PAG
function _has_forbidden_new_unshielded_collider(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm_base::Matrix{Symbol},
    lsrc_base::Array{Symbol, 3},
    ltgt_base::Array{Symbol, 3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    M::Int,
    L::Int,
    H::Int,
    collider_rule::Symbol,
    has_sepsets::Bool,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}},
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}},
)::Bool
    for lv in 0:H, iv in 1:M
        v = (iv, lv)
        nbrs = _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
        nn = length(nbrs)
        nn < 2 && continue
        for a in 1:(nn - 1)
            u = nbrs[a]
            _tpl_has_arrow_into(cm, lsrc, ltgt, u, v, L) || continue
            for b in (a + 1):nn
                w = nbrs[b]
                _tpl_has_arrow_into(cm, lsrc, ltgt, w, v, L) || continue
                _tpl_adjacent(cm, lsrc, ltgt, u, w, L) && continue
                # (u, v, w) is an unshielded collider in current candidate!
                # Allowed iff it was ALREADY a definite collider in base PAG, OR
                # it is an uncertified ambiguous triple under :conservative (or beyond-L)!
                was_def_coll = _tpl_has_arrow_into(cm_base, lsrc_base, ltgt_base, u, v, L) &&
                               _tpl_has_arrow_into(cm_base, lsrc_base, ltgt_base, w, v, L)
                was_def_coll && continue
                # Check if base PAG certified (u, v, w) as a non-collider
                m_uv_b = _tpl_mark(cm_base, lsrc_base, ltgt_base, u, v, L)
                m_wv_b = _tpl_mark(cm_base, lsrc_base, ltgt_base, w, v, L)
                if m_uv_b === :tail || m_wv_b === :tail
                    return true
                end
                if _is_certified_noncollider_unshielded(
                    u, v, w, L, collider_rule, has_sepsets, sepset0, sepset_lag,
                )
                    return true
                end
            end
        end
    end
    return false
end

# Check maximality of a complete mixed graph (no inducing path between any non-adjacent pair
# in [0, H]!). Since an inducing path in an ancestral graph with no selection bias has all
# interior vertices as colliders in An({u, v}) connected by bidirected edges, this is a fast
# BFS per non-adjacent pair!
function _is_maximal_mag(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    M::Int,
    L::Int,
    H::Int,
)::Bool
    verts = [(i, lag) for lag in 0:H for i in 1:M]
    nv = length(verts)
    # Precompute definite ancestors of every vertex in [0, H]
    an_map = Dict{Tuple{Int, Int}, Set{Tuple{Int, Int}}}()
    nbr_map = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
    for v in verts
        an_map[v] = _tpl_definite_ancestors(adj0, adj_lag, cm, lsrc, ltgt, [v], M, L, H)
        nbr_map[v] = _tpl_neighbors_in_range(adj0, adj_lag, v, M, L, 0, H)
    end

    for a in 1:(nv - 1)
        u = verts[a]
        an_u = an_map[u]
        for b in (a + 1):nv
            v = verts[b]
            _tpl_adjacent(cm, lsrc, ltgt, u, v, L) && continue
            an_v = an_map[v]
            # BFS over bidirected interior vertices w ∈ An({u, v}) \ {u, v}
            # starting from w1 adjacent to u with u *-> w1
            visited = Set{Tuple{Int, Int}}()
            queue = Tuple{Int, Int}[]
            for w1 in nbr_map[u]
                (w1 == v || !((w1 in an_u) || (w1 in an_v))) && continue
                if _tpl_has_arrow_into(cm, lsrc, ltgt, u, w1, L)
                    push!(visited, w1)
                    push!(queue, w1)
                end
            end
            head = 1
            while head <= length(queue)
                curr = queue[head]; head += 1
                # Check if curr <-* v completes an inducing path u *-> ... <-> curr <-* v
                if _tpl_adjacent(cm, lsrc, ltgt, curr, v, L) &&
                   _tpl_has_arrow_into(cm, lsrc, ltgt, v, curr, L)
                    return false
                end
                for nxt in nbr_map[curr]
                    (nxt == u || nxt == v || (nxt in visited)) && continue
                    ((nxt in an_u) || (nxt in an_v)) || continue
                    if _tpl_is_bidirected(cm, lsrc, ltgt, curr, nxt, L)
                        push!(visited, nxt)
                        push!(queue, nxt)
                    end
                end
            end
        end
    end
    return true
end

# Extract all discriminating-path collider statuses in a complete MAG within [0, H]
# Returns Dict{(x, q_chain, v, y) => is_collider_at_v::Bool} for exact Ali-Richardson-Spirtes
# (2009, Thm. 3.7) Markov-equivalence checking.
function _mag_discriminating_statuses(
    adj0::BitMatrix,
    adj_lag::BitArray{3},
    cm::Matrix{Symbol},
    lsrc::Array{Symbol, 3},
    ltgt::Array{Symbol, 3},
    M::Int,
    L::Int,
    H::Int,
)
    statuses = Dict{Tuple{Tuple{Int, Int}, Vector{Tuple{Int, Int}}, Tuple{Int, Int}, Tuple{Int, Int}}, Bool}()
    for ly in 0:H, iy in 1:M
        y = (iy, ly)
        nbrs_y = _tpl_neighbors_in_range(adj0, adj_lag, y, M, L, 0, H)
        def_par_y = Set{Tuple{Int, Int}}()
        for p in nbrs_y
            _tpl_is_directed(cm, lsrc, ltgt, p, y, L) && push!(def_par_y, p)
        end
        isempty(def_par_y) && continue

        for v in nbrs_y
            # DFS backward from v through q_k, ..., q_1 ∈ def_par_y (simple path)
            in_p = Set{Tuple{Int, Int}}([y, v])
            chain = Tuple{Int, Int}[]
            function rec(curr::Tuple{Int, Int})
                for prev in _tpl_neighbors_in_range(adj0, adj_lag, curr, M, L, 0, H)
                    prev in in_p && continue
                    if isempty(chain)
                        # First step v -> q_k: q_k must be in def_par_y and have arrow at q_k (v *-> q_k)
                        (prev in def_par_y) || continue
                        _tpl_has_arrow_into(cm, lsrc, ltgt, v, prev, L) || continue
                        push!(in_p, prev); push!(chain, prev)
                        rec(prev)
                        pop!(chain); delete!(in_p, prev)
                    else
                        # Check if prev = x (non-adjacent to y with x *-> curr)
                        if _tpl_has_arrow_into(cm, lsrc, ltgt, prev, curr, L) &&
                           !_tpl_adjacent(cm, lsrc, ltgt, prev, y, L)
                            qk = chain[1]
                            is_coll = _tpl_has_arrow_into(cm, lsrc, ltgt, qk, v, L) &&
                                      _tpl_has_arrow_into(cm, lsrc, ltgt, y, v, L)
                            statuses[(prev, copy(chain), v, y)] = is_coll
                        end
                        # Continue collider chain inside def_par_y
                        if (prev in def_par_y) && _tpl_is_bidirected(cm, lsrc, ltgt, prev, curr, L)
                            push!(in_p, prev); push!(chain, prev)
                            rec(prev)
                            pop!(chain); delete!(in_p, prev)
                        end
                    end
                end
            end
            rec(v)
        end
    end
    return statuses
end

# Enumerate complete stationary Markov-equivalent MAGs in [G] over UNIQUE template circle
# keys in the skeleton connected component of {src, tgt}.
function _enumerate_valid_mags(
    cm_base::Matrix{Symbol},
    lsrc_base::Array{Symbol, 3},
    ltgt_base::Array{Symbol, 3},
    M::Int,
    L::Int,
    H_mag::Int,
    src_i::Int,
    tgt_j::Int;
    collider_rule::Symbol = :standard,
    has_sepsets::Bool = false,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
    max_mags::Int = 512,
)
    adj0, adj_lag = _pag_window_adj(cm_base, lsrc_base, ltgt_base)

    # Restrict template circle keys to the undirected skeleton component of {src_i, tgt_j}
    comp = Set{Int}([src_i, tgt_j])
    q = Int[src_i, tgt_j]
    h = 1
    while h <= length(q)
        u = q[h]; h += 1
        for v in 1:M
            v in comp && continue
            is_conn = adj0[u, v] || any(l -> adj_lag[u, v, l] || adj_lag[v, u, l], 1:L)
            if is_conn
                push!(comp, v); push!(q, v)
            end
        end
    end

    # Collect UNIQUE stationary template circle keys: (lag, i, j)
    #   lag == 0: i < j with cm_base[i, j] == :circle || cm_base[j, i] == :circle
    #   lag >= 1: any (i, j) with lsrc_base[i, j, lag] == :circle
    # Self-lag (lag, X, X) appears AT MOST ONCE!
    circle_keys = Tuple{Int, Int, Int}[]
    for i in 1:M, j in (i + 1):M
        ((i in comp) && (j in comp)) || continue
        if adj0[i, j] && (cm_base[i, j] === :circle || cm_base[j, i] === :circle)
            push!(circle_keys, (0, i, j))
        end
    end
    for lag in 1:L, i in 1:M, j in 1:M
        ((i in comp) && (j in comp)) || continue
        if adj_lag[i, j, lag] && lsrc_base[i, j, lag] === :circle
            push!(circle_keys, (lag, i, j))
        end
    end

    mags = Vector{Tuple{Matrix{Symbol}, Array{Symbol, 3}, Array{Symbol, 3}}}()
    ref_disc = Ref{Union{Nothing, Dict{Tuple{Tuple{Int, Int}, Vector{Tuple{Int, Int}}, Tuple{Int, Int}, Tuple{Int, Int}}, Bool}}}(nothing)
    truncated = Ref(false)

    cm_w = copy(cm_base)
    lsrc_w = copy(lsrc_base)
    ltgt_w = copy(ltgt_base)

    function backtrack(idx::Int)
        if idx > length(circle_keys)
            # Complete mixed graph leaf: verify full ancestrality, maximality, & equivalence!
            _has_lag0_directed_cycle(cm_w, M) && return
            _has_almost_directed_cycle(adj0, adj_lag, cm_w, lsrc_w, ltgt_w, M, L, H_mag) && return
            _has_forbidden_new_unshielded_collider(
                adj0, adj_lag, cm_base, lsrc_base, ltgt_base,
                cm_w, lsrc_w, ltgt_w, M, L, H_mag,
                collider_rule, has_sepsets, sepset0, sepset_lag,
            ) && return
            _is_maximal_mag(adj0, adj_lag, cm_w, lsrc_w, ltgt_w, M, L, H_mag) || return

            # Discriminating-path Markov equivalence check (Ali-Richardson-Spirtes Thm. 3.7)
            disc_cur = _mag_discriminating_statuses(adj0, adj_lag, cm_w, lsrc_w, ltgt_w, M, L, H_mag)
            if ref_disc[] === nothing
                ref_disc[] = disc_cur
            else
                rd = ref_disc[]
                for (k, val) in disc_cur
                    if haskey(rd, k) && rd[k] != val
                        return
                    end
                end
            end

            if length(mags) >= max_mags
                truncated[] = true
                return
            end
            push!(mags, (copy(cm_w), copy(lsrc_w), copy(ltgt_w)))
            return
        end

        lag, i, j = circle_keys[idx]
        if lag == 0
            old_ij = cm_w[i, j] # mark at j
            old_ji = cm_w[j, i] # mark at i
            # Allowed resolutions (no undirected --- edges since no selection bias!)
            opts = Tuple{Symbol, Symbol}[] # (mark_at_i, mark_at_j)
            if old_ji === :circle && old_ij === :circle
                push!(opts, (:tail, :arrow), (:arrow, :tail), (:arrow, :arrow))
            elseif old_ji === :circle
                push!(opts, (:tail, old_ij), (:arrow, old_ij))
            else
                push!(opts, (old_ji, :tail), (old_ji, :arrow))
            end
            for (mi, mj) in opts
                (mi === :tail && mj === :tail) && continue
                cm_w[j, i] = mi; cm_w[i, j] = mj
                # Incremental pruning (cycles + new unshielded colliders)
                if !_has_lag0_directed_cycle(cm_w, M) &&
                   !_has_almost_directed_cycle(adj0, adj_lag, cm_w, lsrc_w, ltgt_w, M, L, H_mag) &&
                   !_has_forbidden_new_unshielded_collider(
                       adj0, adj_lag, cm_base, lsrc_base, ltgt_base,
                       cm_w, lsrc_w, ltgt_w, M, L, H_mag,
                       collider_rule, has_sepsets, sepset0, sepset_lag,
                   )
                    backtrack(idx + 1)
                    truncated[] && break
                end
            end
            cm_w[i, j] = old_ij; cm_w[j, i] = old_ji
        else
            old_s = lsrc_w[i, j, lag]
            for ms in (:tail, :arrow)
                lsrc_w[i, j, lag] = ms
                if !_has_almost_directed_cycle(adj0, adj_lag, cm_w, lsrc_w, ltgt_w, M, L, H_mag) &&
                   !_has_forbidden_new_unshielded_collider(
                       adj0, adj_lag, cm_base, lsrc_base, ltgt_base,
                       cm_w, lsrc_w, ltgt_w, M, L, H_mag,
                       collider_rule, has_sepsets, sepset0, sepset_lag,
                   )
                    backtrack(idx + 1)
                    truncated[] && break
                end
            end
            lsrc_w[i, j, lag] = old_s
        end
    end

    backtrack(1)
    return (mags = mags, truncated = truncated[], n_circle_keys = length(circle_keys))
end

# -------------------------------------------------------------------------
# 4. Statistical Estimation: SVD-FWL OLS, Gap-Aware HAC & Continuous AR-TE
# -------------------------------------------------------------------------

"""
    PAGEffectBoundsResult

Output of `pag_effect_bounds(res, X, src, tgt; src_lag=0, ...)` estimating:
1. The **interventional linear total causal effect**
   `∂/∂x E[Y_t | do(X_{t - src_lag} = x)]` (via SVD-FWL OLS with explicit treatment
   collinearity detection and original-timestamp gap-aware Newey–West Bartlett HAC SE/CI),
2. The **GAC-adjusted conditional Arimoto–Rényi transfer entropy**
   `T^A_q(X_{t - src_lag} -> Y_t | Z)` evaluated on the selected valid adjustment set `Z`
   (reusing the bias-corrected, `q -> 1`-continuous Gaussian-copula / heteroscedastic
   estimator from `src/continuous.jl`). Note that while the linear total effect is invariant
   across valid GAC adjustment sets, conditional mutual information can depend on the choice
   of `Z` when `Z` contains non-confounding predictors of `Y`.

Fields:
- `source`, `target`, `source_name`, `target_name`: treatment `(src, src_lag)` and outcome `(tgt, 0)`
- `status`: one of:
  - `:identifiably_zero` (no potentially directed path; exact structural total effect `0.0`),
  - `:point_identified` (GAC-amenable, boundary-certified, and numerically estimable),
  - `:partially_identified` (complete equivalence-preserving MAG enumeration found all valid
    MAGs to be either zero or GAC-identifiable with finite estimates; `bounded = true`),
  - `:unidentified_latent` (complete enumeration found at least one Markov-equivalent MAG
    with an invisible/unblockable causal path; `bounded = false`, `beta_bounds = (-Inf, Inf)`,
    while `identified_betas` / `identified_tes` report the identifiable MAG branches),
  - `:boundary_unresolved` (an open noncausal path can escape past the unrolled past horizon),
  - `:enumeration_incomplete` (MAG enumeration hit `max_local_mags` before completion),
  - `:estimation_failed` (numerical estimation failed — e.g. collinear treatment, singular
    design, or insufficient complete observations — on a required identified branch),
  - `:incomplete_pag` (input graph has an unoriented R4 discriminating path, so it is not
    a closed PAG equivalence class),
  - `:untested` (input PAG has untested pairs, e.g. `include_contemporaneous = false`),
  - `:no_valid_mag` (no valid ancestral maximal MAG exists in the equivalence class),
  - `:conflicted` (a `:conflict` mark lies on a candidate potentially directed path).
- `identifiable`: `true` for `:identifiably_zero` and `:point_identified`
- `bounded`: `true` ONLY for `:identifiably_zero`, `:point_identified`, and `:partially_identified`
  with finite numerical estimates
- `beta_bounds`, `te_bounds`: `(lower, upper)` bounds
- `beta_hat`, `se_hac`, `ci_lower`, `ci_upper`: point estimate, gap-aware HAC SE, and 95% CI
- `identified_betas`, `identified_ses`, `identified_tes`, `identified_n_effs`: per-branch
  estimates and exact complete-case sample sizes
- `adjustment_sets`: corresponding adjustment sets for each identified branch
- `n_local_mags`, `n_identified_mags`, `n_zero_mags`, `n_unidentified_mags`: MAG counts
- `truncated`: `true` iff MAG enumeration hit `max_local_mags`
- `horizon`, `boundary_certified`: unrolled history horizon and infinite-past closure flag
- `q`, `standardize`, `n_eff`, `base`: estimation provenance (`n_eff` is the exact sample
  size for point-identified / zero cases, or minimum across identified branches).
"""
struct PAGEffectBoundsResult
    source::Tuple{Int, Int}
    target::Tuple{Int, Int}
    source_name::String
    target_name::String
    status::Symbol
    identifiable::Bool
    bounded::Bool
    beta_bounds::Tuple{Float64, Float64}
    te_bounds::Tuple{Float64, Float64}
    beta_hat::Float64
    se_hac::Float64
    ci_lower::Float64
    ci_upper::Float64
    identified_betas::Vector{Float64}
    identified_ses::Vector{Float64}
    identified_tes::Vector{Float64}
    identified_n_effs::Vector{Int}
    adjustment_sets::Vector{Vector{Tuple{Int, Int}}}
    n_local_mags::Int
    n_identified_mags::Int
    n_zero_mags::Int
    n_unidentified_mags::Int
    truncated::Bool
    horizon::Int
    boundary_certified::Bool
    q::Float64
    standardize::Bool
    n_eff::Int
    base::Float64
end

function Base.show(io::IO, r::PAGEffectBoundsResult)
    if r.status === :identifiably_zero
        @printf(io, "PAGEffectBoundsResult(%s -> %s | :identifiably_zero, β = 0.0, TE = 0.0, n_eff=%d)",
                r.source_name, r.target_name, r.n_eff)
    elseif r.status === :point_identified
        @printf(io, "PAGEffectBoundsResult(%s -> %s | :point_identified, β = %.4f ± %.4f (95%% CI [%.4f, %.4f]), TE(q=%.2g) = %.4f, H=%d, n_eff=%d)",
                r.source_name, r.target_name, r.beta_hat, r.se_hac, r.ci_lower, r.ci_upper,
                r.q, r.te_bounds[1], r.horizon, r.n_eff)
    elseif r.status === :partially_identified
        @printf(io, "PAGEffectBoundsResult(%s -> %s | :partially_identified (%d MAGs), β ∈ [%.4f, %.4f], TE(q=%.2g) ∈ [%.4f, %.4f])",
                r.source_name, r.target_name, r.n_local_mags,
                r.beta_bounds[1], r.beta_bounds[2], r.q, r.te_bounds[1], r.te_bounds[2])
    else
        @printf(io, "PAGEffectBoundsResult(%s -> %s | :%s (H=%d, %d MAGs: %d identified, %d zero, %d unidentified%s))",
                r.source_name, r.target_name, String(r.status), r.horizon,
                r.n_local_mags, r.n_identified_mags, r.n_zero_mags, r.n_unidentified_mags,
                r.truncated ? ", truncated" : "")
    end
end

# Compute a purely Z-measurable stratification score (first principal component of centered
# rank-normal uC, sign-normalized for permutation invariance) for heteroscedastic Arimoto TE.
function _z_only_stratification_score(uC::Matrix{Float64})::Vector{Float64}
    n, d = size(uC)
    d == 1 && return vec(uC)
    C_cent = uC .- mean(uC; dims = 1)
    F = svd(C_cent)
    sc = F.U[:, 1] .* F.S[1]
    # Deterministic sign convention (sum of column correlations >= 0)
    v1 = F.Vt[1, :]
    if sum(v1) < 0.0
        sc .= .-sc
    end
    return sc
end

# Conditional Gaussian-copula / heteroscedastic Arimoto–Rényi TE given adjustment set Z
# Reuses `_nested_fwl_fit`, `_weighted_arimoto_sd_contrast`, `_gaussian_sd_log_bias_offset`,
# and `_gcop_arimoto_core` from `src/continuous.jl`:
#   - Strictly continuous across q = 1 (identical stratum model & analytic Taylor limit)
#   - Zero leakage of X or Y into reduced model stratification (when k == 0, ALWAYS homoscedastic!)
#   - Exact finite-sample Gaussian bias correction (`te_deb`)
#   - Exact `Inf` for deterministic dependence (no arbitrary 1 - 1e-12 clipping)
#   - Returns NaN on insufficient stratum samples (no silent fallback to q = 1!)
function _aligned_gcop_arimoto_te(
    y_vec::Vector{Float64},
    x_vec::Vector{Float64},
    Z_mat::Matrix{Float64},
    valid_ts::Vector{Int},
    q::Float64,
    base::Float64;
    heteroscedastic_strata::Int = 0,
)::Float64
    n = length(y_vec)
    k = size(Z_mat, 2)
    Xmat = reshape(x_vec, n, 1)

    # When no conditioning set Z exists (k == 0) or heteroscedastic_strata <= 1:
    # use exact homoscedastic `_gcop_arimoto_core` (invariant across q > 0, continuous at q = 1!).
    if k == 0 || heteroscedastic_strata <= 1
        res = _gcop_arimoto_core(y_vec, Z_mat, Xmat, valid_ts, q, 1, base;
                                 heteroscedastic_strata = 0)
        isfinite(res.te_deb) || return res.te_deb # preserves NaN and Inf
        return max(0.0, res.te_deb)
    end

    # Heteroscedastic stratum-specific Arimoto–Rényi TE (k >= 1, S >= 2):
    # Stratify strictly on a Z-only measurable score (first PC of centered rank-normal uC)
    # and apply the exact same nested-FWL + power-mean contrast for ALL q > 0 including q = 1!
    n <= k + 4 && return NaN
    uy = maximum(y_vec) == minimum(y_vec) ? zeros(Float64, n) : rank_normal_scores(y_vec)
    uC = _col_rank_normal(Z_mat)
    uX = _col_rank_normal(Xmat)
    inv_lb = 1.0 / log(base)
    S = heteroscedastic_strata
    sc = _z_only_stratification_score(uC)
    qs_cut = [quantile(sc, s / S) for s in 1:(S - 1)]
    a = (1.0 - q) / q

    Lr_deb = Vector{Float64}(undef, S)
    Lf_deb = Vector{Float64}(undef, S)
    ws = Vector{Float64}(undef, S)
    for s in 1:S
        lo = s == 1 ? -Inf : qs_cut[s - 1]
        hi = s == S ? Inf : qs_cut[s]
        idx = findall(v -> (s == 1 ? v <= hi : (s == S ? v > lo : (v > lo && v <= hi))), sc)
        ns = length(idx)
        ns <= k + 3 && return NaN
        fit_s = _nested_fwl_fit(uy[idx], uC[idx, :], uX[idx, :])
        fit_s.df_ful <= 1 && return NaN
        tol_s = 1e-13 * max(1.0, fit_s.y_ss)
        ws[s] = Float64(ns)
        if fit_s.df1 == 0
            # Treatment collinear with Z inside this stratum -> unestimable!
            return NaN
        elseif fit_s.rss_red <= tol_s
            Lr_deb[s] = -Inf; Lf_deb[s] = -Inf
        elseif fit_s.rss_ful <= tol_s
            Lr_deb[s] = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                        _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
            Lf_deb[s] = -Inf
        else
            Lr_deb[s] = 0.5 * log(fit_s.rss_red / fit_s.df_red) -
                        _gaussian_sd_log_bias_offset(Float64(fit_s.df_red), a)
            Lf_deb[s] = 0.5 * log(fit_s.rss_ful / fit_s.df_ful) -
                        _gaussian_sd_log_bias_offset(Float64(fit_s.df_ful), a)
        end
    end
    ws ./= sum(ws)
    return _weighted_arimoto_sd_contrast(Lr_deb, Lf_deb, ws, a, inv_lb; clamp_zero = true)
end

# Exact SVD-FWL OLS + treatment collinearity check + original-timestamp gap-aware
# Newey–West Bartlett HAC SE + GAC-adjusted conditional Arimoto–Rényi TE.
function _estimate_adjusted_effect_and_te(
    X_raw::Matrix{Float64},
    src_i::Int,
    src_lag::Int,
    tgt_j::Int,
    adj_set::Vector{Tuple{Int, Int}},
    q::Float64,
    base::Float64;
    standardize::Bool = false,
    hac_lags::Union{Nothing, Int} = nothing,
    heteroscedastic_strata::Int = 0,
)
    N = size(X_raw, 1)
    max_used_lag = src_lag
    for (_, lag) in adj_set
        lag > max_used_lag && (max_used_lag = lag)
    end
    k = length(adj_set)
    t0 = max_used_lag + 1
    t0 > N && return (estimable = false, beta = NaN, se_hac = NaN, ci_low = NaN,
                      ci_high = NaN, te = NaN, n_eff = 0)

    valid_ts = Int[]
    sizehint!(valid_ts, N - t0 + 1)
    for t in t0:N
        ok = isfinite(X_raw[t, tgt_j]) && isfinite(X_raw[t - src_lag, src_i])
        if ok
            for (u, lag) in adj_set
                if !isfinite(X_raw[t - lag, u])
                    ok = false; break
                end
            end
        end
        ok && push!(valid_ts, t)
    end

    n = length(valid_ts)
    n <= k + 3 && return (estimable = false, beta = NaN, se_hac = NaN, ci_low = NaN,
                          ci_high = NaN, te = NaN, n_eff = n)

    y_vec = Vector{Float64}(undef, n)
    x_vec = Vector{Float64}(undef, n)
    Z_mat = Matrix{Float64}(undef, n, k)
    @inbounds for (row, t) in enumerate(valid_ts)
        y_vec[row] = X_raw[t, tgt_j]
        x_vec[row] = X_raw[t - src_lag, src_i]
        for (c, (u, lag)) in enumerate(adj_set)
            Z_mat[row, c] = X_raw[t - lag, u]
        end
    end

    y_reg = copy(y_vec)
    x_reg = copy(x_vec)
    Z_reg = copy(Z_mat)
    if standardize
        sy = std(y_reg); sx = std(x_reg)
        if !(isfinite(sy) && isfinite(sx) && sy > 1e-12 && sx > 1e-12)
            return (estimable = false, beta = NaN, se_hac = NaN, ci_low = NaN,
                    ci_high = NaN, te = NaN, n_eff = n)
        end
        y_reg .= (y_reg .- mean(y_reg)) ./ sy
        x_reg .= (x_reg .- mean(x_reg)) ./ sx
        for c in 1:k
            sc = std(view(Z_reg, :, c))
            if isfinite(sc) && sc > 1e-12
                Z_reg[:, c] .= (Z_reg[:, c] .- mean(view(Z_reg, :, c))) ./ sc
            else
                fill!(view(Z_reg, :, c), 0.0)
            end
        end
    end

    # SVD orthonormal basis for nuisance subspace W = [1, Z_reg]
    # Automatically drops redundant/constant nuisance columns while preserving exact rank!
    W = hcat(ones(Float64, n), Z_reg)
    F_W = svd(W)
    smax_W = isempty(F_W.S) ? 0.0 : F_W.S[1]
    tol_W = max(n, size(W, 2)) * eps(Float64) * max(smax_W, 1.0) * 1e3
    r_W = count(s -> s > tol_W, F_W.S)
    Q_W = F_W.U[:, 1:r_W]

    # Explicit treatment estimability / collinearity check (S1!):
    x_cent_norm = norm(x_reg .- mean(x_reg))
    x_perp = x_reg .- Q_W * (Q_W' * x_reg)
    x_perp_norm = norm(x_perp)
    if !(isfinite(x_cent_norm) && x_cent_norm > 1e-12 &&
         isfinite(x_perp_norm) && x_perp_norm > 1e-8 * max(x_cent_norm, 1e-12))
        return (estimable = false, beta = NaN, se_hac = NaN, ci_low = NaN,
                ci_high = NaN, te = NaN, n_eff = n)
    end

    r_full = r_W + 1
    df = n - r_full
    df <= 1 && return (estimable = false, beta = NaN, se_hac = NaN, ci_low = NaN,
                       ci_high = NaN, te = NaN, n_eff = n)

    # Exact Frisch–Waugh–Lovell slope & residuals (no ill-conditioned normal equations!)
    y_perp = y_reg .- Q_W * (Q_W' * y_reg)
    x_ss = dot(x_perp, x_perp)
    beta = dot(x_perp, y_perp) / x_ss
    res = y_perp .- beta .* x_perp

    # Original-timestamp gap-aware Newey–West Bartlett HAC variance (S2!):
    # Matches score pairs strictly by physical time difference `valid_ts[b] - valid_ts[a] == ell`!
    L_hac = hac_lags === nothing ? max(1, floor(Int, 4.0 * (n / 100.0)^(2.0 / 9.0))) : hac_lags
    scores = x_perp .* res
    omega = dot(scores, scores)
    if L_hac > 0 && n > 1
        @inbounds for a in 1:(n - 1)
            ta = valid_ts[a]
            sa = scores[a]
            b = a + 1
            while b <= n
                dt = valid_ts[b] - ta
                dt > L_hac && break
                if dt >= 1
                    w = 1.0 - dt / (L_hac + 1.0)
                    omega += 2.0 * w * sa * scores[b]
                end
                b += 1
            end
        end
    end
    var_beta = max(0.0, (n / df) * omega / (x_ss * x_ss))
    se_hac = sqrt(var_beta)
    zcrit = 1.959963984540054

    # Conditional Arimoto–Rényi TE given Z (continuous at q = 1, bias-corrected!)
    te_val = _aligned_gcop_arimoto_te(
        y_vec, x_vec, Z_mat, valid_ts, q, base;
        heteroscedastic_strata = heteroscedastic_strata,
    )

    return (
        estimable = isfinite(beta) && isfinite(se_hac),
        beta = beta,
        se_hac = se_hac,
        ci_low = beta - zcrit * se_hac,
        ci_high = beta + zcrit * se_hac,
        te = te_val,
        n_eff = n,
    )
end

"""
    pag_effect_bounds(res::PAGDiscoveryResult, X::AbstractMatrix, src::Int, tgt::Int;
                      src_lag::Int=0, q::Real=res.q, base::Real=res.base,
                      standardize::Bool=false, adjustment::Symbol=:canonical,
                      horizon=nothing, max_horizon=nothing,
                      max_local_mags::Int=512, hac_lags=nothing,
                      heteroscedastic_strata::Int=0,
                      check_past_boundary::Bool=true,
                      max_dfs_steps::Int=500_000) -> PAGEffectBoundsResult
    pag_effect_bounds(res::PAGDiscoveryResult, X::AbstractMatrix, src::AbstractString,
                      tgt::AbstractString; ...) -> PAGEffectBoundsResult

Estimate interventional linear total causal effect bounds (with original-timestamp gap-aware
Newey–West HAC SE/CI) and GAC-adjusted conditional Arimoto–Rényi transfer entropy bounds for
`(src, t - src_lag) -> (tgt, t)` from time-series data `X` (`N × M`) and a discovered PAG
`res`.

Workflow:
1. Guards against untested pairs (`:untested`) and conflicts (`:conflicted`).
2. Runs Perković GAC (`pag_adjustment_sets`) with explicit infinite-past boundary closure:
   - `:identifiably_zero` -> exact `0.0` effect and `0.0` TE (`bounded = true`).
   - `:amenable` -> point-identified via `adjustment` (`:canonical` or `:minimal`); returns
     `:point_identified` when numerically estimable, or `:estimation_failed` if collinear /
     insufficient data.
   - `:boundary_unresolved` / `:search_incomplete` -> returns that explicit status without
     falsely certifying identification.
3. If `:not_amenable` (or `:no_valid_set`), verifies R4 closure (`:incomplete_pag` if an
   unoriented discriminating path exists) and enumerates complete, ancestral, maximal,
   Markov-equivalent stationary MAGs over unique template circle keys (`max_local_mags`),
   evaluating GAC on each valid MAG and distinguishing `:partially_identified`,
   `:unidentified_latent`, `:enumeration_incomplete`, `:boundary_unresolved`,
   `:estimation_failed`, and `:no_valid_mag`.
"""
function pag_effect_bounds(
    res::PAGDiscoveryResult,
    X::AbstractMatrix,
    src::Int,
    tgt::Int;
    src_lag::Int = 0,
    q::Real = res.q,
    base::Real = res.base,
    standardize::Bool = false,
    adjustment::Symbol = :canonical,
    horizon::Union{Nothing, Int} = nothing,
    max_horizon::Union{Nothing, Int} = nothing,
    max_local_mags::Int = 512,
    hac_lags::Union{Nothing, Int} = nothing,
    heteroscedastic_strata::Int = 0,
    check_past_boundary::Bool = true,
    max_dfs_steps::Int = 500_000,
)
    Base.require_one_based_indexing(X)
    N, M_x = size(X)
    M = length(res.names)
    M_x == M || throw(DimensionMismatch("X has $M_x columns, expected M=$M matching res.names."))
    (1 <= src <= M && 1 <= tgt <= M) ||
        throw(ArgumentError("src ($src) and tgt ($tgt) must lie in 1:$M."))
    (0 <= src_lag <= res.max_lag) ||
        throw(ArgumentError("src_lag ($src_lag) must lie in 0:$(res.max_lag)."))
    (src == tgt && src_lag == 0) &&
        throw(ArgumentError("Treatment (src, src_lag) and outcome (tgt, 0) must be distinct vertices."))
    adjustment in (:canonical, :minimal) ||
        throw(ArgumentError("adjustment must be :canonical or :minimal (got :$adjustment)."))
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    heteroscedastic_strata >= 0 ||
        throw(ArgumentError("heteroscedastic_strata must be >= 0 (got $heteroscedastic_strata)."))
    max_local_mags >= 1 || throw(ArgumentError("max_local_mags must be >= 1."))
    if hac_lags !== nothing && hac_lags < 0
        throw(ArgumentError("hac_lags must be >= 0 (got $hac_lags)."))
    end
    if horizon !== nothing && horizon < src_lag
        throw(ArgumentError("horizon ($horizon) must be >= src_lag ($src_lag)."))
    end

    X_raw = Matrix{Float64}(undef, N, M)
    @inbounds for j in 1:M, i in 1:N
        v = X[i, j]
        X_raw[i, j] = (ismissing(v) || (v isa AbstractFloat && !isfinite(v))) ? NaN : Float64(v)
    end

    src_v = (src, src_lag)
    tgt_v = (tgt, 0)
    src_lbl = _pag_node_label(res.names, src_v)
    tgt_lbl = _pag_node_label(res.names, tgt_v)

    # Complete-case pair count for (X_{t-src_lag}, Y_t) (exact n_eff for structural zero!)
    n_pair_complete = count(
        t -> isfinite(X_raw[t, tgt]) && isfinite(X_raw[t - src_lag, src]),
        (src_lag + 1):N,
    )

    # Helper to construct failure / non-point statuses cleanly
    function _make_result(
        status::Symbol;
        identifiable::Bool = false,
        bounded::Bool = false,
        beta_bounds::Tuple{Float64, Float64} = (NaN, NaN),
        te_bounds::Tuple{Float64, Float64} = (NaN, NaN),
        beta_hat::Float64 = NaN,
        se_hac::Float64 = NaN,
        ci_lower::Float64 = NaN,
        ci_upper::Float64 = NaN,
        id_betas::Vector{Float64} = Float64[],
        id_ses::Vector{Float64} = Float64[],
        id_tes::Vector{Float64} = Float64[],
        id_neffs::Vector{Int} = Int[],
        adj_sets::Vector{Vector{Tuple{Int, Int}}} = Vector{Vector{Tuple{Int, Int}}}(),
        n_mags::Int = 0,
        n_id::Int = 0,
        n_zero::Int = 0,
        n_unid::Int = 0,
        truncated::Bool = false,
        H_used::Int = horizon === nothing ? src_lag + res.max_lag : horizon,
        b_cert::Bool = false,
        n_eff_val::Int = 0,
    )
        return PAGEffectBoundsResult(
            src_v, tgt_v, src_lbl, tgt_lbl,
            status, identifiable, bounded,
            beta_bounds, te_bounds,
            beta_hat, se_hac, ci_lower, ci_upper,
            id_betas, id_ses, id_tes, id_neffs, adj_sets,
            n_mags, n_id, n_zero, n_unid, truncated, H_used, b_cert,
            qf, standardize, n_eff_val, bf,
        )
    end

    # Step 1: Run GAC on the PAG itself
    gac = pag_adjustment_sets(
        res, src, tgt;
        src_lag = src_lag, horizon = horizon, max_horizon = max_horizon,
        check_past_boundary = check_past_boundary, max_dfs_steps = max_dfs_steps,
    )
    H_used = gac.horizon

    if gac.status in (:untested, :conflicted, :boundary_unresolved, :search_incomplete)
        bb = gac.status === :boundary_unresolved ? (-Inf, Inf) : (NaN, NaN)
        tb = gac.status === :boundary_unresolved ? (0.0, Inf) : (NaN, NaN)
        return _make_result(gac.status; beta_bounds = bb, te_bounds = tb,
                            H_used = H_used, b_cert = gac.boundary_certified)
    elseif gac.status === :identifiably_zero
        return _make_result(
            :identifiably_zero;
            identifiable = true, bounded = true,
            beta_bounds = (0.0, 0.0), te_bounds = (0.0, 0.0),
            beta_hat = 0.0, se_hac = 0.0, ci_lower = 0.0, ci_upper = 0.0,
            id_betas = [0.0], id_ses = [0.0], id_tes = [0.0], id_neffs = [n_pair_complete],
            adj_sets = Vector{Vector{Tuple{Int, Int}}}(),
            n_mags = 1, n_id = 1, n_zero = 1, n_unid = 0,
            H_used = H_used, b_cert = true, n_eff_val = n_pair_complete,
        )
    elseif gac.status === :amenable
        chosen_adj = (adjustment === :minimal && !isempty(gac.minimal_sets)) ?
                     gac.minimal_sets[1] : gac.canonical_set
        est = _estimate_adjusted_effect_and_te(
            X_raw, src, src_lag, tgt, chosen_adj, qf, bf;
            standardize = standardize, hac_lags = hac_lags,
            heteroscedastic_strata = heteroscedastic_strata,
        )
        # Never report bounded=true if numerical estimation failed! (P0-6 / L4)
        if !est.estimable || !isfinite(est.beta) || !isfinite(est.se_hac) || isnan(est.te)
            return _make_result(
                :estimation_failed;
                identifiable = false, bounded = false,
                beta_bounds = (NaN, NaN), te_bounds = (NaN, NaN),
                adj_sets = [chosen_adj],
                n_mags = 1, n_id = 0, n_zero = 0, n_unid = 0,
                H_used = H_used, b_cert = gac.boundary_certified, n_eff_val = est.n_eff,
            )
        end
        return _make_result(
            :point_identified;
            identifiable = true, bounded = true,
            beta_bounds = (est.beta, est.beta), te_bounds = (est.te, est.te),
            beta_hat = est.beta, se_hac = est.se_hac,
            ci_lower = est.ci_low, ci_upper = est.ci_high,
            id_betas = [est.beta], id_ses = [est.se_hac], id_tes = [est.te],
            id_neffs = [est.n_eff], adj_sets = [chosen_adj],
            n_mags = 1, n_id = 1, n_zero = 0, n_unid = 0,
            H_used = H_used, b_cert = gac.boundary_certified, n_eff_val = est.n_eff,
        )
    end

    # Step 2: PAG is :not_amenable or :no_valid_set -> Complete-MAG LV-IDA Enumeration!
    # First check that the input PAG is closed under Zhang's R4 discriminating-path rule
    # (catches invalid/unclosed PAG fixtures before enumerating incompatible equivalence classes!).
    M_n = M
    L = res.max_lag
    adj0_b, adj_lag_b = _pag_window_adj(res.contemp_mark, res.lag_src_mark, res.lag_tgt_mark)
    H_mag = max(H_used, L)
    if _pag_has_unoriented_r4(adj0_b, adj_lag_b, res.contemp_mark, res.lag_src_mark,
                              res.lag_tgt_mark, M_n, L, H_mag)
        return _make_result(:incomplete_pag; H_used = H_used, b_cert = false)
    end

    enum_res = _enumerate_valid_mags(
        res.contemp_mark, res.lag_src_mark, res.lag_tgt_mark,
        M_n, L, H_mag, src, tgt;
        collider_rule = res.collider_rule, has_sepsets = res.has_sepsets,
        sepset0 = res.sepset0, sepset_lag = res.sepset_lag,
        max_mags = max_local_mags,
    )

    mags = enum_res.mags
    truncated = enum_res.truncated
    n_mags = length(mags)

    if n_mags == 0
        return _make_result(:no_valid_mag; truncated = truncated, H_used = H_used)
    end

    id_betas = Float64[]
    id_ses = Float64[]
    id_tes = Float64[]
    id_neffs = Int[]
    adj_sets = Vector{Vector{Tuple{Int, Int}}}()
    n_zero = 0
    n_id = 0
    n_unid = 0
    any_est_failed = false
    any_boundary_unres = false
    any_search_incomp = false
    pair_tested_fn = (w, v) -> _tpl_pair_tested(res, w, v)

    for (cm_m, lsrc_m, ltgt_m) in mags
        gac_m = _pag_adjustment_core(
            res.names, cm_m, lsrc_m, ltgt_m, src, tgt, src_lag;
            horizon = horizon, max_horizon = max_horizon,
            collider_rule = :standard, has_sepsets = false,
            pair_tested_fn = pair_tested_fn,
            check_past_boundary = check_past_boundary,
            max_dfs_steps = max_dfs_steps,
        )
        if gac_m.status === :identifiably_zero
            n_zero += 1
            n_id += 1
            push!(id_betas, 0.0)
            push!(id_ses, 0.0)
            push!(id_tes, 0.0)
            push!(id_neffs, n_pair_complete)
            push!(adj_sets, Tuple{Int, Int}[])
        elseif gac_m.status === :amenable
            chosen_adj = (adjustment === :minimal && !isempty(gac_m.minimal_sets)) ?
                         gac_m.minimal_sets[1] : gac_m.canonical_set
            est = _estimate_adjusted_effect_and_te(
                X_raw, src, src_lag, tgt, chosen_adj, qf, bf;
                standardize = standardize, hac_lags = hac_lags,
                heteroscedastic_strata = heteroscedastic_strata,
            )
            if !est.estimable || !isfinite(est.beta) || !isfinite(est.se_hac) || isnan(est.te)
                any_est_failed = true
            else
                n_id += 1
                push!(id_betas, est.beta)
                push!(id_ses, est.se_hac)
                push!(id_tes, est.te)
                push!(id_neffs, est.n_eff)
                push!(adj_sets, chosen_adj)
            end
        elseif gac_m.status === :boundary_unresolved
            any_boundary_unres = true
        elseif gac_m.status === :search_incomplete
            any_search_incomp = true
        else
            n_unid += 1
        end
    end

    neff_summary = isempty(id_neffs) ? 0 : minimum(id_neffs)

    # Strict separation of numerical failure, enumeration truncation, boundary failure,
    # latent non-identification, and certified partial identification!
    if any_est_failed
        return _make_result(
            :estimation_failed;
            beta_bounds = (NaN, NaN), te_bounds = (NaN, NaN),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = n_unid,
            truncated = truncated, H_used = H_used, b_cert = !any_boundary_unres,
            n_eff_val = neff_summary,
        )
    elseif truncated
        return _make_result(
            :enumeration_incomplete;
            beta_bounds = (-Inf, Inf), te_bounds = (0.0, Inf),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = n_unid,
            truncated = true, H_used = H_used, b_cert = !any_boundary_unres,
            n_eff_val = neff_summary,
        )
    elseif any_search_incomp
        return _make_result(
            :search_incomplete;
            beta_bounds = (NaN, NaN), te_bounds = (NaN, NaN),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = n_unid,
            truncated = false, H_used = H_used, b_cert = false,
            n_eff_val = neff_summary,
        )
    elseif any_boundary_unres
        return _make_result(
            :boundary_unresolved;
            beta_bounds = (-Inf, Inf), te_bounds = (0.0, Inf),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = n_unid,
            truncated = false, H_used = H_used, b_cert = false,
            n_eff_val = neff_summary,
        )
    elseif n_unid == 0 && n_id == n_mags && n_id > 0
        b_lo, b_hi = extrema(id_betas)
        t_lo, t_hi = extrema(id_tes)
        return _make_result(
            :partially_identified;
            identifiable = false, bounded = true,
            beta_bounds = (b_lo, b_hi), te_bounds = (t_lo, t_hi),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = 0,
            truncated = false, H_used = H_used, b_cert = check_past_boundary,
            n_eff_val = neff_summary,
        )
    else
        return _make_result(
            :unidentified_latent;
            identifiable = false, bounded = false,
            beta_bounds = (-Inf, Inf), te_bounds = (0.0, Inf),
            id_betas = id_betas, id_ses = id_ses, id_tes = id_tes,
            id_neffs = id_neffs, adj_sets = adj_sets,
            n_mags = n_mags, n_id = n_id, n_zero = n_zero, n_unid = n_unid,
            truncated = false, H_used = H_used, b_cert = check_past_boundary,
            n_eff_val = neff_summary,
        )
    end
end

function pag_effect_bounds(
    res::PAGDiscoveryResult,
    X::AbstractMatrix,
    src::AbstractString,
    tgt::AbstractString;
    kwargs...,
)
    i = findfirst(==(String(src)), res.names)
    j = findfirst(==(String(tgt)), res.names)
    i === nothing && throw(ArgumentError("Unknown source node \"$src\" (available: $(res.names))."))
    j === nothing && throw(ArgumentError("Unknown target node \"$tgt\" (available: $(res.names))."))
    return pag_effect_bounds(res, X, i, j; kwargs...)
end
