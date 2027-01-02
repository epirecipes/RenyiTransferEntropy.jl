module GraphsExt

using Graphs
using RenyiTransferEntropy

function RenyiTransferEntropy.causal_flow_graph(
    te_mat::AbstractMatrix{<:Real},
    p_mat::AbstractMatrix{<:Real};
    names::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    use_net::Bool = false,
)
    M, M2 = size(te_mat)
    M == M2 || throw(DimensionMismatch("te_mat must be square (got $(size(te_mat)))."))
    size(p_mat) == (M, M) || throw(DimensionMismatch("p_mat size $(size(p_mat)) must match te_mat ($M, $M)."))
    (0.0 < Float64(alpha) <= 1.0) || throw(ArgumentError("alpha must lie in (0, 1]."))
    adjust in (:none, :bh, :by, :holm) || throw(ArgumentError("adjust must be :none, :bh, :by, or :holm."))

    lbls = names === nothing ? ["V$i" for i in 1:M] : String.(names)
    length(lbls) == M || throw(DimensionMismatch("names length must match matrix dimension $M."))

    p_adj = adjust === :none ? Float64.(p_mat) : adjust_pvalues(Float64.(p_mat); method = adjust, ignore_diagonal = true)
    g = Graphs.SimpleDiGraph(M)
    W = zeros(Float64, M, M)

    for i in 1:M, j in 1:M
        i == j && continue
        w = use_net ? (Float64(te_mat[i, j]) - Float64(te_mat[j, i])) : Float64(te_mat[i, j])
        pv = p_adj[i, j]
        if isfinite(w) && w > Float64(min_te) && isfinite(pv) && pv <= Float64(alpha)
            Graphs.add_edge!(g, i, j)
            W[i, j] = w
        end
    end

    out_s = vec(sum(W; dims = 2))
    in_s  = vec(sum(W; dims = 1))
    net_s = out_s .- in_s
    hub_order = sortperm(net_s; rev = true)

    return (
        graph = g,
        names = lbls,
        weights = W,
        pvalues_adj = p_adj,
        out_strength = out_s,
        in_strength = in_s,
        net_strength = net_s,
        hub_order = hub_order,
    )
end

function RenyiTransferEntropy.causal_flow_graph(
    res::PairwiseTEResult;
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    use_net::Bool = false,
)
    return causal_flow_graph(
        res.effective_te, res.pvalue;
        names = res.names, alpha = alpha, adjust = adjust, min_te = min_te, use_net = use_net,
    )
end

function RenyiTransferEntropy.causal_flow_graph(
    res::MultivariatePointProcessResult;
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    use_net::Bool = false,
    use_lrt::Union{Nothing, Bool} = nothing,
)
    M = length(res.names)
    p_mat = Matrix{Float64}(undef, M, M)
    for i in 1:M, j in 1:M
        if i == j
            p_mat[i, j] = 1.0
        elseif use_lrt === true
            p_mat[i, j] = res.pvalue_lrt[i, j]
        elseif use_lrt === false
            p_mat[i, j] = res.pvalue_surrogate[i, j]
        else
            p_mat[i, j] = isfinite(res.pvalue_surrogate[i, j]) ? res.pvalue_surrogate[i, j] : res.pvalue_lrt[i, j]
        end
    end
    return causal_flow_graph(
        res.te_rate, p_mat;
        names = res.names, alpha = alpha, adjust = adjust, min_te = min_te, use_net = use_net,
    )
end

function RenyiTransferEntropy.causal_flow_graph(
    res::CausalDiscoveryResult;
    alpha::Real = res.alpha,
    min_te::Real = -Inf,
    include_contemporaneous::Bool = res.include_contemporaneous,
)
    sel = RenyiTransferEntropy._extract_discovery_edges(
        res; alpha = alpha, min_te = min_te, include_contemporaneous = include_contemporaneous,
    )
    M = length(res.names)
    g = Graphs.SimpleDiGraph(M)
    for i in 1:M, j in 1:M
        sel.adjacency[i, j] && Graphs.add_edge!(g, i, j)
    end
    W = sel.weights
    # Compute finite-safe node strengths (preserving Inf if an exact deterministic edge exists)
    out_s = [sum(sel.adjacency[i, j] ? W[i, j] : 0.0 for j in 1:M) for i in 1:M]
    in_s  = [sum(sel.adjacency[i, j] ? W[i, j] : 0.0 for i in 1:M) for j in 1:M]
    net_s = out_s .- in_s
    hub_order = sortperm(net_s; by = v -> isnan(v) ? -Inf : v, rev = true)

    return (
        graph = g,
        names = copy(res.names),
        weights = W,
        best_lag = sel.best_lag,
        pvalues_adj = sel.pvalues_adj,
        undirected_pairs = sel.undirected_pairs,
        conflict_pairs = sel.conflict_pairs,
        out_strength = out_s,
        in_strength = in_s,
        net_strength = net_s,
        hub_order = hub_order,
    )
end

function RenyiTransferEntropy.causal_flow_graph(
    res::PAGDiscoveryResult;
    alpha::Real = res.alpha,
    min_te::Real = -Inf,
    include_possible::Bool = false,
    visible_only::Bool = false,
    include_contemporaneous::Bool = res.include_contemporaneous,
)
    M = length(res.names)
    af = Float64(alpha)
    (0.0 < af <= 1.0) || throw(ArgumentError("alpha must lie in (0, 1] (got $alpha)."))
    if af > res.alpha + 1e-15
        throw(ArgumentError("Cannot raise alpha ($af) above fitted res.alpha ($(res.alpha)) on a PAGDiscoveryResult; re-run discover_pag_network with a larger alpha."))
    end
    if visible_only && include_possible
        throw(ArgumentError("visible_only=true cannot be combined with include_possible=true (only definite directed edges can be Zhang-visible)."))
    end
    if visible_only && af < res.alpha - 1e-15
        throw(ArgumentError("visible_only=true requires alpha == res.alpha ($(res.alpha)); Zhang edge visibility depends on the full PAG skeleton at the fitted alpha."))
    end
    mt = Float64(min_te)
    vis = visible_only ? pag_visible_edges(res) : nothing

    g = Graphs.SimpleDiGraph(M)
    W = zeros(Float64, M, M)
    best_lag = fill(-1, M, M)
    p_adj = fill(NaN, M, M)
    latent_pairs = Tuple{Int, Int}[]
    possible_pairs = Tuple{Int, Int}[]
    conflict_pairs = Tuple{Int, Int}[]

    for i in 1:M, j in 1:M
        i == j && continue
        # Check directed definite causal (-->) or optionally possible causal (o->) across lags
        best_w = -Inf
        chosen = -1
        chosen_p = NaN
        for lag in 1:res.max_lag
            ms = res.lag_src_mark[i, j, lag]
            m_t = res.lag_tgt_mark[i, j, lag]
            (ms === :none || m_t === :none) && continue
            pa = res.pvalue_adj[i, j, lag]
            w = res.te_debiased[i, j, lag]
            (isfinite(pa) && pa <= af && !isnan(w) && w != -Inf && w > mt) || continue
            ok = (ms === :tail && m_t === :arrow && (!visible_only || vis.visible_lagged[i, j, lag])) ||
                 (!visible_only && include_possible && ms === :circle && m_t === :arrow)
            if ok && (chosen < 0 || w > best_w)
                chosen = lag; best_w = w; chosen_p = pa
            end
        end
        if include_contemporaneous && res.include_contemporaneous
            ms = res.contemp_mark[j, i]
            m_t = res.contemp_mark[i, j]
            pa = res.contemp_pvalue_adj[i, j]
            w = res.contemp_te_debiased[i, j]
            if ms !== :none && m_t !== :none && isfinite(pa) && pa <= af && !isnan(w) && w != -Inf && w > mt
                ok = (ms === :tail && m_t === :arrow && (!visible_only || vis.visible_contemp[i, j])) ||
                     (!visible_only && include_possible && ms === :circle && m_t === :arrow)
                if ok && (chosen < 0 || w > best_w)
                    chosen = 0; best_w = w; chosen_p = pa
                end
            end
        end
        if chosen >= 0
            Graphs.add_edge!(g, i, j)
            W[i, j] = best_w
            best_lag[i, j] = chosen
            p_adj[i, j] = chosen_p
        end
    end

    for i in 1:M, j in (i + 1):M
        # Filter ALL categories (latent, possible, conflict) using the EXACT SAME (alpha, min_te,
        # include_contemporaneous) eligibility criteria as directed edges, keeping categories independent!
        is_lat = false
        is_poss = false
        is_conf = false

        for lag in 1:res.max_lag
            for (u, v) in ((i, j), (j, i))
                ms = res.lag_src_mark[u, v, lag]; m_t = res.lag_tgt_mark[u, v, lag]
                (ms === :none || m_t === :none) && continue
                pa = res.pvalue_adj[u, v, lag]; w = res.te_debiased[u, v, lag]
                (isfinite(pa) && pa <= af && RenyiTransferEntropy._valid_te(w) && w > mt) || continue
                (ms === :arrow && m_t === :arrow) && (is_lat = true)
                (ms === :circle && m_t === :arrow) && (is_poss = true)
                (ms === :conflict || m_t === :conflict) && (is_conf = true)
            end
        end
        if include_contemporaneous && res.include_contemporaneous
            m_i = res.contemp_mark[j, i]; m_j = res.contemp_mark[i, j]
            pa = res.contemp_pvalue_adj[i, j]; w = res.contemp_te_debiased[i, j]
            if m_i !== :none && m_j !== :none && isfinite(pa) && pa <= af &&
               RenyiTransferEntropy._valid_te(w) && w > mt
                (m_i === :arrow && m_j === :arrow) && (is_lat = true)
                ((m_i === :circle && m_j === :circle) ||
                 (m_i === :circle && m_j === :arrow) ||
                 (m_j === :circle && m_i === :arrow)) && (is_poss = true)
                (m_i === :conflict || m_j === :conflict) && (is_conf = true)
            end
        end
        is_lat && push!(latent_pairs, (i, j))
        is_conf && push!(conflict_pairs, (i, j))
        is_poss && push!(possible_pairs, (i, j))
    end

    out_s = [sum(Graphs.has_edge(g, i, j) ? W[i, j] : 0.0 for j in 1:M) for i in 1:M]
    in_s  = [sum(Graphs.has_edge(g, i, j) ? W[i, j] : 0.0 for i in 1:M) for j in 1:M]
    net_s = out_s .- in_s
    hub_order = sortperm(net_s; by = v -> isnan(v) ? -Inf : v, rev = true)

    return (
        graph = g,
        names = copy(res.names),
        weights = W,
        best_lag = best_lag,
        pvalues_adj = p_adj,
        latent_pairs = latent_pairs,
        possible_pairs = possible_pairs,
        conflict_pairs = conflict_pairs,
        out_strength = out_s,
        in_strength = in_s,
        net_strength = net_s,
        hub_order = hub_order,
    )
end

end # module GraphsExt
