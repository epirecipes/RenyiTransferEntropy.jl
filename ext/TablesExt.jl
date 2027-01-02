module TablesExt

using Tables
using RenyiTransferEntropy

function _extract_col(tbl, col::Union{Symbol, AbstractString})
    Tables.istable(tbl) || throw(ArgumentError("Input must satisfy the Tables.jl interface (got $(typeof(tbl)))."))
    cols = Tables.columns(tbl)
    sym = Symbol(col)
    sym in Tables.columnnames(cols) || throw(ArgumentError("Column :$sym not found in table (available: $(Tables.columnnames(cols)))."))
    return collect(Tables.getcolumn(cols, sym))
end

# -------------------------------------------------------------------------
# Tables.jl input overloads for core RenyiTransferEntropy estimators
# -------------------------------------------------------------------------
function RenyiTransferEntropy.renyi_te(
    tbl,
    xcol::Union{Symbol, AbstractString},
    ycol::Union{Symbol, AbstractString};
    kwargs...,
)
    return renyi_te(_extract_col(tbl, xcol), _extract_col(tbl, ycol); kwargs...)
end

function RenyiTransferEntropy.conditional_renyi_te(
    tbl,
    xcol::Union{Symbol, AbstractString},
    ycol::Union{Symbol, AbstractString},
    zcol::Union{Symbol, AbstractString};
    kwargs...,
)
    return conditional_renyi_te(
        _extract_col(tbl, xcol),
        _extract_col(tbl, ycol),
        _extract_col(tbl, zcol);
        kwargs...,
    )
end

function RenyiTransferEntropy.arimoto_te(
    tbl,
    xcol::Union{Symbol, AbstractString},
    ycol::Union{Symbol, AbstractString};
    zcol::Union{Nothing, Symbol, AbstractString} = nothing,
    kwargs...,
)
    x = _extract_col(tbl, xcol)
    y = _extract_col(tbl, ycol)
    z = zcol === nothing ? nothing : _extract_col(tbl, zcol)
    return arimoto_te(x, y; z = z, kwargs...)
end

function RenyiTransferEntropy.continuous_arimoto_te(
    tbl,
    xcol::Union{Symbol, AbstractString},
    ycol::Union{Symbol, AbstractString};
    zcols::Union{Nothing, Symbol, AbstractString, AbstractVector} = nothing,
    kwargs...,
)
    x = _extract_col(tbl, xcol)
    y = _extract_col(tbl, ycol)
    z = if zcols === nothing
        nothing
    elseif zcols isa Union{Symbol, AbstractString}
        _extract_col(tbl, zcols)
    else
        vecs = [_extract_col(tbl, c) for c in zcols]
        reduce(hcat, vecs)
    end
    return continuous_arimoto_te(x, y; z = z, kwargs...)
end

function RenyiTransferEntropy.pairwise_te_matrix(
    tbl;
    cols::Union{Nothing, AbstractVector} = nothing,
    kwargs...,
)
    Tables.istable(tbl) || throw(MethodError(pairwise_te_matrix, (tbl,)))
    tcols = Tables.columns(tbl)
    cnames = if cols === nothing
        [c for c in Tables.columnnames(tcols) if eltype(Tables.getcolumn(tcols, c)) <: Union{Missing, Real}]
    else
        Symbol.(cols)
    end
    isempty(cnames) && throw(ArgumentError("No numeric columns found in table."))
    vecs = [Float64[(v === missing ? NaN : Float64(v)) for v in Tables.getcolumn(tcols, c)] for c in cnames]
    X = reduce(hcat, vecs)
    return pairwise_te_matrix(X; names = String.(cnames), kwargs...)
end

function RenyiTransferEntropy.screen_predictors(
    tbl,
    ycol::Union{Symbol, AbstractString};
    xcols::Union{Nothing, AbstractVector} = nothing,
    kwargs...,
)
    Tables.istable(tbl) || throw(ArgumentError("Input must satisfy the Tables.jl interface."))
    tcols = Tables.columns(tbl)
    ysym = Symbol(ycol)
    y = Float64[(v === missing ? NaN : Float64(v)) for v in _extract_col(tbl, ysym)]
    cnames = if xcols === nothing
        [c for c in Tables.columnnames(tcols) if c != ysym && eltype(Tables.getcolumn(tcols, c)) <: Union{Missing, Real}]
    else
        Symbol.(xcols)
    end
    isempty(cnames) && throw(ArgumentError("No predictor columns selected."))
    vecs = [Float64[(v === missing ? NaN : Float64(v)) for v in Tables.getcolumn(tcols, c)] for c in cnames]
    X = reduce(hcat, vecs)
    return screen_predictors(X, y; names = String.(cnames), kwargs...)
end

function RenyiTransferEntropy.discover_causal_network(
    tbl;
    cols::Union{Nothing, AbstractVector} = nothing,
    kwargs...,
)
    Tables.istable(tbl) || throw(MethodError(discover_causal_network, (tbl,)))
    tcols = Tables.columns(tbl)
    cnames = if cols === nothing
        [c for c in Tables.columnnames(tcols) if eltype(Tables.getcolumn(tcols, c)) <: Union{Missing, Real}]
    else
        Symbol.(cols)
    end
    length(cnames) >= 2 || throw(ArgumentError("Need at least 2 numeric columns in table (got $(length(cnames)))."))
    vecs = [Float64[(v === missing ? NaN : Float64(v)) for v in Tables.getcolumn(tcols, c)] for c in cnames]
    X = reduce(hcat, vecs)
    return discover_causal_network(X; names = String.(cnames), kwargs...)
end

function RenyiTransferEntropy.discover_pag_network(
    tbl;
    cols::Union{Nothing, AbstractVector} = nothing,
    kwargs...,
)
    Tables.istable(tbl) || throw(MethodError(discover_pag_network, (tbl,)))
    tcols = Tables.columns(tbl)
    cnames = if cols === nothing
        [c for c in Tables.columnnames(tcols) if eltype(Tables.getcolumn(tcols, c)) <: Union{Missing, Real}]
    else
        Symbol.(cols)
    end
    length(cnames) >= 2 || throw(ArgumentError("Need at least 2 numeric columns in table (got $(length(cnames)))."))
    vecs = [Float64[(v === missing ? NaN : Float64(v)) for v in Tables.getcolumn(tcols, c)] for c in cnames]
    X = reduce(hcat, vecs)
    return discover_pag_network(X; names = String.(cnames), kwargs...)
end

function RenyiTransferEntropy.pag_effect_bounds(
    res::PAGDiscoveryResult,
    tbl,
    src,
    tgt;
    cols::Union{Nothing, AbstractVector} = nothing,
    kwargs...,
)
    Tables.istable(tbl) || throw(MethodError(pag_effect_bounds, (res, tbl, src, tgt)))
    tcols = Tables.columns(tbl)
    if cols === nothing
        cnames = Symbol.(res.names)
    else
        cnames = Symbol.(cols)
        length(cnames) == length(res.names) ||
            throw(DimensionMismatch("Expected $(length(res.names)) columns matching res.names, got $(length(cnames))."))
        # Guard against silently reordered column names matching res.names in a different order
        c_strs = String.(cnames)
        if Set(c_strs) == Set(res.names) && c_strs != res.names
            throw(ArgumentError("cols=$c_strs are a reordered permutation of res.names=$(res.names); pass cols in res.names order (or omit cols) to avoid misaligning variables."))
        end
    end
    vecs = [Float64[(v === missing ? NaN : Float64(v)) for v in Tables.getcolumn(tcols, c)] for c in cnames]
    X = reduce(hcat, vecs)
    return pag_effect_bounds(res, X, src, tgt; kwargs...)
end

# -------------------------------------------------------------------------
# Tables.jl output interface for PairwiseTEResult, MultivariatePointProcessResult, QHProfile
# -------------------------------------------------------------------------
Tables.istable(::Type{PairwiseTEResult}) = true
Tables.rowaccess(::Type{PairwiseTEResult}) = true
function Tables.rows(r::PairwiseTEResult)
    M = length(r.names)
    out = NamedTuple{(:source, :target, :te, :effective_te, :net_effective_te, :zscore, :pvalue),
                     Tuple{String, String, Float64, Float64, Float64, Float64, Float64}}[]
    sizehint!(out, M * (M - 1))
    for i in 1:M, j in 1:M
        i == j && continue
        push!(out, (
            source = r.names[i],
            target = r.names[j],
            te = r.te[i, j],
            effective_te = r.effective_te[i, j],
            net_effective_te = r.net_effective_te[i, j],
            zscore = r.zscore[i, j],
            pvalue = r.pvalue[i, j],
        ))
    end
    return out
end

Tables.istable(::Type{MultivariatePointProcessResult}) = true
Tables.rowaccess(::Type{MultivariatePointProcessResult}) = true
function Tables.rows(r::MultivariatePointProcessResult)
    M = length(r.names)
    out = NamedTuple{(:source, :target, :te_rate, :te_per_event, :effective_te_rate, :branching, :pvalue_lrt, :pvalue_surrogate, :beta),
                     Tuple{String, String, Float64, Float64, Float64, Float64, Float64, Float64, Float64}}[]
    sizehint!(out, M * (M - 1))
    for i in 1:M, j in 1:M
        i == j && continue
        push!(out, (
            source = r.names[i],
            target = r.names[j],
            te_rate = r.te_rate[i, j],
            te_per_event = r.te_per_event[i, j],
            effective_te_rate = r.effective_te_rate[i, j],
            branching = r.branching[i, j],
            pvalue_lrt = r.pvalue_lrt[i, j],
            pvalue_surrogate = r.pvalue_surrogate[i, j],
            beta = r.beta[i, j],
        ))
    end
    return out
end

Tables.istable(::Type{QHProfile}) = true
Tables.rowaccess(::Type{QHProfile}) = true
function Tables.rows(p::QHProfile)
    nq, nh = length(p.qs), length(p.hs)
    out = NamedTuple{(:q, :h, :te, :effective_te, :zscore, :pvalue),
                     Tuple{Float64, Int, Float64, Float64, Float64, Float64}}[]
    sizehint!(out, nq * nh)
    for iq in 1:nq, ih in 1:nh
        push!(out, (
            q = p.qs[iq],
            h = p.hs[ih],
            te = p.te[iq, ih],
            effective_te = p.effective_te[iq, ih],
            zscore = p.zscore[iq, ih],
            pvalue = p.pvalue[iq, ih],
        ))
    end
    return out
end

Tables.istable(::Type{CausalDiscoveryResult}) = true
Tables.rowaccess(::Type{CausalDiscoveryResult}) = true
function Tables.rows(r::CausalDiscoveryResult)
    M = length(r.names)
    L = r.max_lag
    out = NamedTuple{(:source, :target, :lag, :edge_type, :te, :te_debiased, :pvalue, :pvalue_adj, :significant),
                     Tuple{String, String, Int, Symbol, Float64, Float64, Float64, Float64, Bool}}[]
    sizehint!(out, M * (M - 1) * L + (r.include_contemporaneous ? M * (M - 1) ÷ 2 : 0))
    for i in 1:M, j in 1:M
        i == j && continue
        for lag in 1:L
            pa = r.pvalue_adj[i, j, lag]
            sig = isfinite(pa) && pa <= r.alpha
            push!(out, (
                source = r.names[i],
                target = r.names[j],
                lag = lag,
                edge_type = sig ? :directed : :none,
                te = r.te[i, j, lag],
                te_debiased = r.te_debiased[i, j, lag],
                pvalue = r.pvalue[i, j, lag],
                pvalue_adj = pa,
                significant = sig,
            ))
        end
    end
    if r.include_contemporaneous
        for i in 1:M, j in (i + 1):M
            gij = r.contemp_graph[i, j]
            gji = r.contemp_graph[j, i]
            pa = r.contemp_pvalue_adj[i, j]
            sig = isfinite(pa) && pa <= r.alpha && (gij !== :none || gji !== :none)
            if gij === :directed
                push!(out, (
                    source = r.names[i], target = r.names[j], lag = 0, edge_type = :directed,
                    te = r.contemp_te[i, j], te_debiased = r.contemp_te_debiased[i, j],
                    pvalue = r.contemp_pvalue[i, j], pvalue_adj = pa, significant = sig,
                ))
            elseif gji === :directed
                push!(out, (
                    source = r.names[j], target = r.names[i], lag = 0, edge_type = :directed,
                    te = r.contemp_te[j, i], te_debiased = r.contemp_te_debiased[j, i],
                    pvalue = r.contemp_pvalue[j, i], pvalue_adj = pa, significant = sig,
                ))
            else
                push!(out, (
                    source = r.names[i], target = r.names[j], lag = 0, edge_type = gij,
                    te = r.contemp_te[i, j], te_debiased = r.contemp_te_debiased[i, j],
                    pvalue = r.contemp_pvalue[i, j], pvalue_adj = pa, significant = sig,
                ))
            end
        end
    end
    return out
end

Tables.istable(::Type{PAGDiscoveryResult}) = true
Tables.rowaccess(::Type{PAGDiscoveryResult}) = true
function Tables.rows(r::PAGDiscoveryResult)
    M = length(r.names)
    L = r.max_lag
    out = NamedTuple{(:source, :target, :lag, :src_mark, :tgt_mark, :edge_symbol, :te, :te_debiased, :pvalue, :pvalue_adj, :significant),
                     Tuple{String, String, Int, Symbol, Symbol, String, Float64, Float64, Float64, Float64, Bool}}[]
    sizehint!(out, M * (M - 1) * L + (r.include_contemporaneous ? M * (M - 1) ÷ 2 : 0))
    for i in 1:M, j in 1:M
        i == j && continue
        for lag in 1:L
            ms = r.lag_src_mark[i, j, lag]
            mt = r.lag_tgt_mark[i, j, lag]
            pa = r.pvalue_adj[i, j, lag]
            sig = ms !== :none && mt !== :none && isfinite(pa) && pa <= r.alpha
            push!(out, (
                source = r.names[i],
                target = r.names[j],
                lag = lag,
                src_mark = ms,
                tgt_mark = mt,
                edge_symbol = pag_edge_string(ms, mt),
                te = r.te[i, j, lag],
                te_debiased = r.te_debiased[i, j, lag],
                pvalue = r.pvalue[i, j, lag],
                pvalue_adj = pa,
                significant = sig,
            ))
        end
    end
    if r.include_contemporaneous
        for i in 1:M, j in (i + 1):M
            m_at_i = r.contemp_mark[j, i]
            m_at_j = r.contemp_mark[i, j]
            pa = r.contemp_pvalue_adj[i, j]
            sig = m_at_i !== :none && m_at_j !== :none && isfinite(pa) && pa <= r.alpha
            # Orient canonical row as source -> target when unambiguously directed i --> j or j --> i
            if m_at_i === :arrow && m_at_j !== :arrow
                push!(out, (
                    source = r.names[j], target = r.names[i], lag = 0,
                    src_mark = m_at_j, tgt_mark = m_at_i,
                    edge_symbol = pag_edge_string(m_at_j, m_at_i),
                    te = r.contemp_te[j, i], te_debiased = r.contemp_te_debiased[j, i],
                    pvalue = r.contemp_pvalue[j, i], pvalue_adj = pa, significant = sig,
                ))
            else
                push!(out, (
                    source = r.names[i], target = r.names[j], lag = 0,
                    src_mark = m_at_i, tgt_mark = m_at_j,
                    edge_symbol = pag_edge_string(m_at_i, m_at_j),
                    te = r.contemp_te[i, j], te_debiased = r.contemp_te_debiased[i, j],
                    pvalue = r.contemp_pvalue[i, j], pvalue_adj = pa, significant = sig,
                ))
            end
        end
    end
    return out
end

Tables.istable(::Type{PAGVisibilityResult}) = true
Tables.rowaccess(::Type{PAGVisibilityResult}) = true
function Tables.rows(r::PAGVisibilityResult)
    return [
        (
            source = e.source_name,
            target = e.target_name,
            lag = e.lag,
            visible = e.visible,
            witness_type = e.witness_type,
            witness = join([RenyiTransferEntropy._pag_node_label(r.names, w) for w in e.witness_path], ", "),
        )
        for e in r.edges
    ]
end

Tables.istable(::Type{PAGEffectBoundsResult}) = true
Tables.rowaccess(::Type{PAGEffectBoundsResult}) = true
function Tables.rows(r::PAGEffectBoundsResult)
    return [(
        source = r.source_name,
        target = r.target_name,
        src_lag = r.source[2],
        status = r.status,
        identifiable = r.identifiable,
        bounded = r.bounded,
        beta_lower = r.beta_bounds[1],
        beta_upper = r.beta_bounds[2],
        beta_hat = r.beta_hat,
        se_hac = r.se_hac,
        ci_lower = r.ci_lower,
        ci_upper = r.ci_upper,
        te_lower = r.te_bounds[1],
        te_upper = r.te_bounds[2],
        n_local_mags = r.n_local_mags,
        n_identified_mags = r.n_identified_mags,
        n_zero_mags = r.n_zero_mags,
        n_unidentified_mags = r.n_unidentified_mags,
        truncated = r.truncated,
        horizon = r.horizon,
        boundary_certified = r.boundary_certified,
        q = r.q,
        base = r.base,
        standardize = r.standardize,
        n_eff = r.n_eff,
    )]
end

end # module TablesExt
