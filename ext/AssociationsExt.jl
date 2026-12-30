module AssociationsExt

using Associations
using Random
using Statistics
using RenyiTransferEntropy

# Build exact gap-preserving aligned rows (X_past, Y_fut, Y_past) respecting
# forecast horizon `h`, target reporting lag `target_lag`, and embedding dimensions `k, l`.
# Never deletes gaps prior to lagging and never double-truncates endpoints.
function _build_aligned_continuous(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
)
    Base.require_one_based_indexing(x, y)
    n = length(y)
    length(x) == n || throw(DimensionMismatch("Source and target must have equal length."))
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))

    t_start = 1 + max(target_lag + (k - 1) * τy, (l - 1) * τx)
    t_end = n - h
    t_end < t_start && return (Matrix{Float64}(undef, 0, l), Float64[], Matrix{Float64}(undef, 0, k))

    valid_t = Int[]
    sizehint!(valid_t, t_end - t_start + 1)
    @inbounds for t in t_start:t_end
        ok = isfinite(Float64(y[t + h]))
        if ok
            for j in 0:(k - 1)
                if !isfinite(Float64(y[t - target_lag - j * τy]))
                    ok = false
                    break
                end
            end
        end
        if ok
            for j in 0:(l - 1)
                if !isfinite(Float64(x[t - j * τx]))
                    ok = false
                    break
                end
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    X_past = Matrix{Float64}(undef, neff, l)
    Y_fut = Vector{Float64}(undef, neff)
    Y_past = Matrix{Float64}(undef, neff, k)
    @inbounds for (r, t) in enumerate(valid_t)
        Y_fut[r] = Float64(y[t + h])
        for j in 1:l
            X_past[r, j] = Float64(x[t - (j - 1) * τx])
        end
        for j in 1:k
            Y_past[r, j] = Float64(y[t - target_lag - (j - 1) * τy])
        end
    end
    return (X_past, Y_fut, Y_past)
end

function _build_cmi_estimator(q::Float64, base::Float64, method::Symbol, k_nn::Int, nbins::Int)
    is_shannon = abs(q - 1.0) < 1e-10
    measure = is_shannon ?
        Associations.CMIShannon(; base=base) :
        Associations.CMIRenyiJizba(; q=q, base=base)

    if method == :knn
        diff_est = is_shannon ?
            Associations.Kraskov(Associations.Shannon(; base=base); k=k_nn) :
            Associations.LeonenkoProzantoSavani(Associations.Renyi(; q=q, base=base); k=k_nn)
        return Associations.EntropyDecomposition(measure, diff_est)
    elseif method == :binning
        disc = Associations.CodifyVariables(Associations.ValueBinning(Associations.RectangularBinning(nbins)))
        ent_def = is_shannon ?
            Associations.Shannon(; base=base) :
            Associations.Renyi(; q=q, base=base)
        return Associations.EntropyDecomposition(measure, Associations.PlugIn(ent_def), disc)
    else
        throw(ArgumentError("Unknown AssociationsExt method=:$method (supported: :knn, :binning)"))
    end
end

function _eval_cmi(est, X_past::Matrix{Float64}, Y_fut::Vector{Float64}, Y_past::Matrix{Float64})
    sX = size(X_past, 2) == 1 ? vec(X_past) : Associations.StateSpaceSet(X_past)
    sY = size(Y_past, 2) == 1 ? vec(Y_past) : Associations.StateSpaceSet(Y_past)
    return Float64(Associations.association(est, sX, Y_fut, sY))
end

"""
    RenyiTransferEntropy.associations_renyi_te(x, y; q=1.0, k=1, l=1, h=1, target_lag=0,
        τx=1, τy=1, base=2.0, method=:knn, k_nn=5, nbins=3,
        surrogate=CircularShift(14), nboot=100,
        bidirectional=false, reverse_target_lag=target_lag,
        rng=Random.default_rng()) -> TEResult

Compute Rényi Transfer Entropy using `Associations.jl` (`CMIRenyiJizba` / `CMIShannon` on
exact gap-preserving aligned embeddings with `Kraskov` / `LeonenkoProzantoSavani(Renyi(...))`
k-NN or `RectangularBinning`), wrapped in `RenyiTransferEntropy.jl`'s surrogates and `TEResult`.
"""
function RenyiTransferEntropy.associations_renyi_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    base::Real=2.0,
    method::Symbol=:knn,
    k_nn::Int=5,
    nbins::Int=3,
    surrogate::AbstractSurrogate=CircularShift(14),
    nboot::Int=100,
    bidirectional::Bool=false,
    reverse_target_lag::Int=target_lag,
    rng::AbstractRNG=Random.default_rng(),
)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Rényi order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("Logarithm base must be finite and > 1 (got $base)."))
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))
    k_nn >= 1 || throw(ArgumentError("k_nn must be >= 1 (got $k_nn)."))
    nbins >= 2 || throw(ArgumentError("nbins must be >= 2 (got $nbins)."))
    if surrogate isa MarkovBlockBootstrap || surrogate isa ConditionalShuffle
        throw(ArgumentError(
            "associations_renyi_te operates on continuous series and does not support $(typeof(surrogate)). " *
            "Use CircularShift, SeasonalShift, BlockShuffle, PhaseRandomize, or IIDShuffle."
        ))
    end

    X_past, Y_fut, Y_past = _build_aligned_continuous(x, y; k, l, h, target_lag, τx, τy)
    neff = length(Y_fut)
    min_req = method == :knn ? max(10, k_nn + 3) : 10
    if neff < min_req
        return TEResult(NaN, NaN, NaN, NaN, NaN, NaN, qf, k, l, h, target_lag, neff, nboot, false, NaN, NaN, NaN, 0)
    end

    est = _build_cmi_estimator(qf, bf, method, k_nn, nbins)
    te = _eval_cmi(est, X_past, Y_fut, Y_past)

    surr_vals = Float64[]
    if nboot > 0 && isfinite(te)
        sizehint!(surr_vals, nboot)
        xf = Float64.(x)
        spec = surrogate isa PhaseRandomize ? RenyiTransferEntropy._fit_phase_spectrum(xf) : nothing
        for _ in 1:nboot
            xb = spec === nothing ? generate_surrogate(surrogate, xf, rng) :
                                    RenyiTransferEntropy._sample_phase_surrogate(spec, rng)
            Xb_past, Yb_fut, Yb_past = _build_aligned_continuous(xb, y; k, l, h, target_lag, τx, τy)
            if length(Yb_fut) >= min_req
                push!(surr_vals, _eval_cmi(est, Xb_past, Yb_fut, Yb_past))
            end
        end
    end
    stats = RenyiTransferEntropy._summarize_surrogates(te, surr_vals)

    rev_te, rev_eff, net_eff = NaN, NaN, NaN
    if bidirectional
        rev = RenyiTransferEntropy.associations_renyi_te(
            y, x;
            q=qf, k=l, l=k, h=h, target_lag=reverse_target_lag, τx=τy, τy=τx, base=bf,
            method=method, k_nn=k_nn, nbins=nbins,
            surrogate=surrogate, nboot=nboot, bidirectional=false, rng=rng,
        )
        rev_te = rev.te
        rev_eff = rev.effective_te
        net_eff = stats.eff - rev_eff
    end

    return TEResult(
        te, stats.eff, stats.smean, stats.sstd, stats.z, stats.pval,
        qf, k, l, h, target_lag, neff, nboot,
        isfinite(te) && te < -1e-12,
        rev_te, rev_eff, net_eff, stats.n_valid,
    )
end

end # module AssociationsExt
