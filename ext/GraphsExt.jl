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

end # module GraphsExt
