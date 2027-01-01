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

end # module TablesExt
