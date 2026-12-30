# Core Rényi Transfer Entropy, Conditional RTE, De-Waved RTE, and Gaussian-Copula TE estimators

"""
    _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz=nothing, m=1, τz=1)

Align valid time indices where future target `Y[t + h]`, available target history
`Y[t - target_lag - (0:k-1)*τy]`, available source history `X[t - (0:l-1)*τx]`,
and optional confounder history `Z[t - (0:m-1)*τz]` are all strictly positive (valid states).
"""
function _build_te_columns(
    sx::Vector{Int},
    sy::Vector{Int};
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    sz::Union{Nothing, Vector{Int}}=nothing,
    m::Int=1,
    τz::Int=1,
)
    Base.require_one_based_indexing(sx, sy)
    n = length(sy)
    length(sx) == n || throw(DimensionMismatch("Source and target must have equal length."))
    if sz !== nothing
        Base.require_one_based_indexing(sz)
        length(sz) == n || throw(DimensionMismatch("Confounder z must have equal length to x and y."))
    end
    k >= 1 || throw(ArgumentError("k must be >= 1 (got $k)."))
    l >= 1 || throw(ArgumentError("l must be >= 1 (got $l)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    τx >= 1 || throw(ArgumentError("τx must be >= 1 (got $τx)."))
    τy >= 1 || throw(ArgumentError("τy must be >= 1 (got $τy)."))
    if sz !== nothing
        m >= 1 || throw(ArgumentError("m must be >= 1 (got $m)."))
        τz >= 1 || throw(ArgumentError("τz must be >= 1 (got $τz)."))
    end

    max_y_back = target_lag + (k - 1) * τy
    max_x_back = (l - 1) * τx
    max_z_back = sz === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y_back, max_x_back, max_z_back)
    t_end = n - h

    if t_end < t_start
        return (Int[], Vector{Vector{Int}}(), Vector{Vector{Int}}(), Vector{Vector{Int}}())
    end

    valid_t = Int[]
    sizehint!(valid_t, t_end - t_start + 1)
    @inbounds for t in t_start:t_end
        ok = sy[t + h] > 0
        if ok
            for j in 0:(k - 1)
                if sy[t - target_lag - j * τy] <= 0
                    ok = false
                    break
                end
            end
        end
        if ok
            for j in 0:(l - 1)
                if sx[t - j * τx] <= 0
                    ok = false
                    break
                end
            end
        end
        if ok && sz !== nothing
            for j in 0:(m - 1)
                if sz[t - j * τz] <= 0
                    ok = false
                    break
                end
            end
        end
        if ok
            push!(valid_t, t)
        end
    end

    neff = length(valid_t)
    yfut = Vector{Int}(undef, neff)
    ypast = [Vector{Int}(undef, neff) for _ in 1:k]
    xpast = [Vector{Int}(undef, neff) for _ in 1:l]
    zpast = sz === nothing ? Vector{Vector{Int}}() : [Vector{Int}(undef, neff) for _ in 1:m]

    @inbounds for (idx, t) in enumerate(valid_t)
        yfut[idx] = sy[t + h]
        for j in 1:k
            ypast[j][idx] = sy[t - target_lag - (j - 1) * τy]
        end
        for j in 1:l
            xpast[j][idx] = sx[t - (j - 1) * τx]
        end
        if sz !== nothing
            for j in 1:m
                zpast[j][idx] = sz[t - (j - 1) * τz]
            end
        end
    end

    return (yfut, ypast, xpast, zpast)
end

"""
    raw_renyi_te(sx::Vector{Int}, sy::Vector{Int}; q=1.0, k=1, l=1, h=1, target_lag=0, τx=1, τy=1, base=2.0)

Compute raw Jizba–Kleinert–Shefaat (2012) order-`q` Rényi Transfer Entropy on pre-encoded integer state vectors:
`T^R_{X->Y}(q) = [H_q(Y_fut, Y_past) - H_q(Y_past)] - [H_q(Y_fut, Y_past, X_past) - H_q(Y_past, X_past)]`.

Note on interpretation: `h` is the forecast horizon relative to `Y_past = Y[t - target_lag]`,
and for `q != 1` JKS Rényi TE can be non-zero under exact conditional independence
`Y_fut ⟂ X_past | Y_past` whenever `X_past` depends on `Y_past` (via escort reweighting).
Use `ConditionalShuffle()` for hypothesis testing at `q != 1`.
Returns `(te, n_eff)`.
"""
function raw_renyi_te(
    sx::Vector{Int},
    sy::Vector{Int};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    base::Real=2.0,
)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Rényi order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("Logarithm base must be finite and > 1 (got $base)."))

    yfut, ypast, xpast, _ = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy)
    neff = length(yfut)
    neff < 2 && return (NaN, neff)

    h_yf_yp = _joint_entropy_cols(vcat([yfut], ypast), qf, bf)
    h_yp = _joint_entropy_cols(ypast, qf, bf)
    h_yf_yp_xp = _joint_entropy_cols(vcat([yfut], ypast, xpast), qf, bf)
    h_yp_xp = _joint_entropy_cols(vcat(ypast, xpast), qf, bf)

    te = (h_yf_yp - h_yp) - (h_yf_yp_xp - h_yp_xp)
    return (te, neff)
end

"""
    raw_conditional_renyi_te(sx, sy, sz; q=1.0, k=1, l=1, m=1, h=1, target_lag=0, τx=1, τy=1, τz=1, base=2.0)

Compute raw Conditional Rényi Transfer Entropy `T^R_{X -> Y | Z}(q)` on pre-encoded state vectors.
Returns `(te, n_eff)`.
"""
function raw_conditional_renyi_te(
    sx::Vector{Int},
    sy::Vector{Int},
    sz::Vector{Int};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    base::Real=2.0,
)
    qf = Float64(q)
    bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("Rényi order q must be finite and > 0 (got $q)."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("Logarithm base must be finite and > 1 (got $base)."))

    yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    neff = length(yfut)
    neff < 2 && return (NaN, neff)

    h_yf_yp_zp = _joint_entropy_cols(vcat([yfut], ypast, zpast), qf, bf)
    h_yp_zp = _joint_entropy_cols(vcat(ypast, zpast), qf, bf)
    h_yf_yp_xp_zp = _joint_entropy_cols(vcat([yfut], ypast, xpast, zpast), qf, bf)
    h_yp_xp_zp = _joint_entropy_cols(vcat(ypast, xpast, zpast), qf, bf)

    te = (h_yf_yp_zp - h_yp_zp) - (h_yf_yp_xp_zp - h_yp_xp_zp)
    return (te, neff)
end

# Centralized surrogate inference summary (strictly guards NaN/Inf observed TE)
function _summarize_surrogates(te::Float64, surr_vals::Vector{Float64})
    if !isfinite(te)
        return (eff=NaN, smean=NaN, sstd=NaN, z=NaN, pval=NaN, n_valid=0)
    end
    valid_surr = Float64[v for v in surr_vals if isfinite(v)]
    nv = length(valid_surr)
    if nv == 0
        return (eff=te, smean=NaN, sstd=NaN, z=NaN, pval=NaN, n_valid=0)
    end
    smean = mean(valid_surr)
    sstd = nv > 1 ? std(valid_surr) : 0.0
    eff = te - smean
    z = sstd > 1e-12 ? (te - smean) / sstd : NaN
    pval = (1 + count(>=(te), valid_surr)) / (nv + 1)
    return (eff=eff, smean=smean, sstd=sstd, z=z, pval=pval, n_valid=nv)
end

# Stratified ConditionalShuffle null: permutes rows of xpast strictly within each stratum
# of C = (ypast..., [zpast...]). Preserves P(X_past | C) exactly and reuses the three
# stratum-invariant entropies H_q(Y_fut, C), H_q(C), and H_q(C, X_past)!
function _run_conditional_shuffle(
    yfut::Vector{Int},
    ypast::Vector{Vector{Int}},
    xpast::Vector{Vector{Int}},
    zpast::Vector{Vector{Int}},
    nboot::Int,
    rng::AbstractRNG,
    qf::Float64,
    bf::Float64,
)
    neff = length(yfut)
    (nboot <= 0 || neff < 2) && return Float64[]

    cond_cols = isempty(zpast) ? ypast : vcat(ypast, zpast)
    h_yf_c = _joint_entropy_cols(vcat([yfut], cond_cols), qf, bf)
    h_c = _joint_entropy_cols(cond_cols, qf, bf)
    h_c_xp = _joint_entropy_cols(vcat(cond_cols, xpast), qf, bf)
    const_term = (h_yf_c - h_c) + h_c_xp

    # Group observation indices 1:neff by exact conditioning state tuple
    strata_dict = Dict{Vector{Int}, Vector{Int}}()
    nc = length(cond_cols)
    key_buf = Vector{Int}(undef, nc)
    for i in 1:neff
        @inbounds for j in 1:nc
            key_buf[j] = cond_cols[j][i]
        end
        grp = get(strata_dict, key_buf, nothing)
        if grp === nothing
            strata_dict[copy(key_buf)] = Int[i]
        else
            push!(grp, i)
        end
    end
    strata = collect(values(strata_dict))

    l = length(xpast)
    xperm = [Vector{Int}(undef, neff) for _ in 1:l]
    perm_idx = collect(1:neff)
    full_cols = vcat([yfut], cond_cols, xperm)

    vals = Vector{Float64}(undef, nboot)
    for b in 1:nboot
        # Permute indices strictly within each stratum of C
        for grp in strata
            ng = length(grp)
            if ng == 1
                perm_idx[grp[1]] = grp[1]
            else
                # Fisher-Yates shuffle into perm_idx on stratum grp
                @inbounds for k in 1:ng
                    perm_idx[grp[k]] = grp[k]
                end
                @inbounds for k in ng:-1:2
                    r = rand(rng, 1:k)
                    a, c = grp[k], grp[r]
                    perm_idx[a], perm_idx[c] = perm_idx[c], perm_idx[a]
                end
            end
        end
        @inbounds for j in 1:l
            xj = xpast[j]
            xpj = xperm[j]
            for i in 1:neff
                xpj[i] = xj[perm_idx[i]]
            end
        end
        h_yf_c_xp = _joint_entropy_cols(full_cols, qf, bf)
        vals[b] = const_term - h_yf_c_xp
    end
    return vals
end

# Internal helper to run surrogate distribution for unconditional or conditional RTE
function _run_surrogates(
    x_raw::AbstractVector{<:Real},
    sx::Vector{Int},
    sy::Vector{Int},
    sz::Union{Nothing, Vector{Int}},
    encoder::AbstractEncoder,
    surrogate::AbstractSurrogate,
    nboot::Int,
    rng::AbstractRNG;
    q::Float64,
    k::Int,
    l::Int,
    m::Int,
    h::Int,
    target_lag::Int,
    τx::Int,
    τy::Int,
    τz::Int,
    base::Float64,
)
    nboot <= 0 && return Float64[]
    if (surrogate isa PhaseRandomize || surrogate isa SeasonalAnomalyShift) && encoder isa PreEncoded
        throw(ArgumentError(
            "$(typeof(surrogate)) produces continuous surrogate series and cannot be combined with PreEncoded(). " *
            "Use ConditionalShuffle(), CircularShift(), SeasonalShift(), BlockShuffle(), or MarkovBlockBootstrap()."
        ))
    end

    if surrogate isa ConditionalShuffle
        yfut, ypast, xpast, zpast = _build_te_columns(sx, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
        return _run_conditional_shuffle(yfut, ypast, xpast, zpast, nboot, rng, q, base)
    end

    vals = Vector{Float64}(undef, nboot)

    if surrogate isa MarkovBlockBootstrap
        model = _fit_markov_model(sx, surrogate.order)
        n = length(sx)
        for b in 1:nboot
            sx_b = _sample_markov(model, n, rng)
            tval, _ = sz === nothing ?
                raw_renyi_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, base) :
                raw_conditional_renyi_te(sx_b, sy, sz; q, k, l, m, h, target_lag, τx, τy, τz, base)
            vals[b] = tval
        end
    elseif surrogate isa PhaseRandomize
        spec = _fit_phase_spectrum(x_raw)
        for b in 1:nboot
            xb = _sample_phase_surrogate(spec, rng)
            sx_b = encode(encoder, xb)
            tval, _ = sz === nothing ?
                raw_renyi_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, base) :
                raw_conditional_renyi_te(sx_b, sy, sz; q, k, l, m, h, target_lag, τx, τy, τz, base)
            vals[b] = tval
        end
    elseif surrogate isa SeasonalAnomalyShift
        amodel = _fit_seasonal_anomaly(x_raw, surrogate.period, surrogate.min_shift)
        for b in 1:nboot
            xb = _sample_seasonal_anomaly(amodel, rng)
            sx_b = encode(encoder, xb)
            tval, _ = sz === nothing ?
                raw_renyi_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, base) :
                raw_conditional_renyi_te(sx_b, sy, sz; q, k, l, m, h, target_lag, τx, τy, τz, base)
            vals[b] = tval
        end
    else
        for b in 1:nboot
            sx_b = generate_surrogate(surrogate, sx, rng)
            tval, _ = sz === nothing ?
                raw_renyi_te(sx_b, sy; q, k, l, h, target_lag, τx, τy, base) :
                raw_conditional_renyi_te(sx_b, sy, sz; q, k, l, m, h, target_lag, τx, τy, τz, base)
            vals[b] = tval
        end
    end
    return vals
end

"""
    renyi_te(x, y; q=1.0, k=1, l=1, h=1, target_lag=0, τx=1, τy=1, base=2.0,
             encoder=QuantileBins(3), encoder_y=encoder,
             surrogate=nothing, nboot=200,
             bidirectional=false, reverse_target_lag=target_lag,
             rng=Random.default_rng()) -> TEResult

Compute Rényi Transfer Entropy from `x` to `y`, along with surrogate-centered
Effective RTE, z-score, Monte Carlo p-value, and optional reverse-direction control.

Default surrogate selection (`surrogate=nothing`):
- Uses `ConditionalShuffle()` when `q != 1` (preserving `P(X_past | Y_past)` so JKS
  escort reweighting does not inflate false positives under `Y_fut ⟂ X_past | Y_past`).
- Uses `CircularShift(14)` when `q == 1` (preserving stationary autocorrelation).
For strictly phase-locked seasonal nulls, pass `SeasonalShift(period)` or `BlockShuffle(period)`.
"""
function renyi_te(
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
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=nothing,
    nboot::Int=200,
    bidirectional::Bool=false,
    reverse_target_lag::Int=target_lag,
    rng::AbstractRNG=Random.default_rng(),
)
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))
    qf = Float64(q)
    bf = Float64(base)
    surr_use = surrogate === nothing ?
        (abs(qf - 1.0) >= SHANNON_TOL ? ConditionalShuffle() : CircularShift(14)) :
        surrogate

    sx = encode(encoder, x)
    sy = encode(encoder_y, y)

    te, neff = raw_renyi_te(sx, sy; q=qf, k, l, h, target_lag, τx, τy, base=bf)

    surr_vals = (isfinite(te) && nboot > 0) ? _run_surrogates(
        x, sx, sy, nothing, encoder, surr_use, nboot, rng;
        q=qf, k, l, m=1, h, target_lag, τx, τy, τz=1, base=bf
    ) : Float64[]
    stats = _summarize_surrogates(te, surr_vals)

    rev_te = NaN
    rev_eff = NaN
    net_eff = NaN
    if bidirectional
        rev = renyi_te(
            y, x;
            q=qf, k=l, l=k, h=h, target_lag=reverse_target_lag, τx=τy, τy=τx, base=bf,
            encoder=encoder_y, encoder_y=encoder,
            surrogate=surr_use, nboot=nboot, bidirectional=false, rng=rng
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

"""
    conditional_renyi_te(x, y, z; q=1.0, k=1, l=1, m=1, h=1, target_lag=0,
                         τx=1, τy=1, τz=1, base=2.0,
                         encoder=QuantileBins(3), encoder_y=encoder, encoder_z=encoder,
                         surrogate=ConditionalShuffle(), nboot=200,
                         rng=Random.default_rng()) -> TEResult

Compute Conditional Rényi Transfer Entropy `T^R_{X -> Y | Z}(q)` controlling for confounder `z`.
Defaults to `ConditionalShuffle()`, permuting `X_past` strictly within strata of `(Y_past, Z_past)`
so both `P(X_past | Y_past, Z_past)` and conditional state-space occupancy are preserved.
"""
function conditional_renyi_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    m::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    τz::Int=1,
    base::Real=2.0,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    encoder_z::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=ConditionalShuffle(),
    nboot::Int=200,
    rng::AbstractRNG=Random.default_rng(),
)
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))
    qf = Float64(q)
    bf = Float64(base)
    surr_use = surrogate === nothing ? ConditionalShuffle() : surrogate

    sx = encode(encoder, x)
    sy = encode(encoder_y, y)
    sz = encode(encoder_z, z)

    te, neff = raw_conditional_renyi_te(sx, sy, sz; q=qf, k, l, m, h, target_lag, τx, τy, τz, base=bf)

    surr_vals = (isfinite(te) && nboot > 0) ? _run_surrogates(
        x, sx, sy, sz, encoder, surr_use, nboot, rng;
        q=qf, k, l, m, h, target_lag, τx, τy, τz, base=bf
    ) : Float64[]
    stats = _summarize_surrogates(te, surr_vals)

    return TEResult(
        te, stats.eff, stats.smean, stats.sstd, stats.z, stats.pval,
        qf, k, l, h, target_lag, neff, nboot,
        isfinite(te) && te < -1e-12,
        NaN, NaN, NaN, stats.n_valid,
    )
end

"""
    dewaved_renyi_te(x, y, z; q=1.0, k=1, l=1, h=1, target_lag=0, τx=1, τy=1, base=2.0,
                     mode=:log_share, smooth_window=1, cx=0.25, cz=1.0,
                     leave_two_out=false, causal_expanding=false, allow_overlap=false,
                     encoder=QuantileBins(3), encoder_y=encoder,
                     surrogate=nothing, nboot=200,
                     bidirectional=false, reverse_target_lag=target_lag,
                     rng=Random.default_rng()) -> TEResult

Compute 3D Rényi Transfer Entropy after transforming `x` and `y` relative to a shared macro wave `z`
via `dewaved_series` prior to discretization.

To prevent overlapping backward-smoothing windows from turning contemporaneous correlation into
apparent directed TE (`uy[t + h]` overlapping indices `<= t`), `smooth_window <= h` is enforced
unless `allow_overlap=true` is explicitly passed.

Note: dividing two series by a common autocorrelated denominator `z` can still induce ratio
dependence when `x` and `y` are independent of `z`; verify against `gcopula_conditional_te` or
exogenous seasonal conditioning when `z` is endogenous.
"""
function dewaved_renyi_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    z::AbstractVector{<:Real};
    q::Real=1.0,
    k::Int=1,
    l::Int=1,
    h::Int=1,
    target_lag::Int=0,
    τx::Int=1,
    τy::Int=1,
    base::Real=2.0,
    mode::Symbol=:log_share,
    smooth_window::Int=1,
    cx::Real=0.25,
    cz::Real=1.0,
    leave_two_out::Bool=false,
    causal_expanding::Bool=false,
    allow_overlap::Bool=false,
    encoder::AbstractEncoder=QuantileBins(3),
    encoder_y::AbstractEncoder=encoder,
    surrogate::Union{Nothing, AbstractSurrogate}=nothing,
    nboot::Int=200,
    bidirectional::Bool=false,
    reverse_target_lag::Int=target_lag,
    rng::AbstractRNG=Random.default_rng(),
)
    smooth_window >= 1 || throw(ArgumentError("smooth_window must be >= 1 (got $smooth_window)."))
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    if smooth_window > h && !allow_overlap
        throw(ArgumentError(
            "smooth_window ($smooth_window) > h ($h) creates overlapping smoothing windows between " *
            "ux[t] and uy[t+h], leaking contemporaneous correlation into directed TE. " *
            "Set smooth_window <= h, or pass allow_overlap=true to override explicitly."
        ))
    end
    n = length(y)
    length(x) == n && length(z) == n || throw(DimensionMismatch("x, y, and z must have equal length."))
    z_use = leave_two_out ? max.(0.0, Float64.(z) .- Float64.(x) .- Float64.(y)) : Float64.(z)
    ux = dewaved_series(x, z_use; mode=mode, smooth_window=smooth_window, cx=cx, cz=cz, causal_expanding=causal_expanding)
    uy = dewaved_series(y, z_use; mode=mode, smooth_window=smooth_window, cx=cx, cz=cz, causal_expanding=causal_expanding)
    return renyi_te(
        ux, uy;
        q=q, k=k, l=l, h=h, target_lag=target_lag, τx=τx, τy=τy, base=base,
        encoder=encoder, encoder_y=encoder_y, surrogate=surrogate, nboot=nboot,
        bidirectional=bidirectional, reverse_target_lag=reverse_target_lag, rng=rng,
    )
end

# Regularized Gaussian-copula (conditional) transfer entropy on pre-normalized rank-normal scores
function _raw_gcopula_te(
    gx::Vector{Float64},
    gy::Vector{Float64},
    gz::Union{Nothing, Vector{Float64}};
    h::Int=1,
    target_lag::Int=0,
    base::Float64=2.0,
    regularization::Float64=1e-6,
)
    h >= 1 || throw(ArgumentError("h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    (isfinite(base) && base > 1.0) || throw(ArgumentError("base must be finite and > 1 (got $base)."))
    (isfinite(regularization) && regularization >= 0.0) || throw(ArgumentError("regularization must be finite and >= 0."))

    n = length(gy)
    t_start = 1 + target_lag
    t_end = n - h
    t_end < t_start && return (NaN, 0)

    yf = Float64[]; yp = Float64[]; xp = Float64[]; zp = Float64[]
    sizehint!(yf, t_end - t_start + 1)
    sizehint!(yp, t_end - t_start + 1)
    sizehint!(xp, t_end - t_start + 1)
    gz !== nothing && sizehint!(zp, t_end - t_start + 1)

    @inbounds for t in t_start:t_end
        a = gy[t + h]
        b = gy[t - target_lag]
        c = gx[t]
        if isfinite(a) && isfinite(b) && isfinite(c)
            if gz === nothing
                push!(yf, a); push!(yp, b); push!(xp, c)
            else
                d = gz[t]
                if isfinite(d)
                    push!(yf, a); push!(yp, b); push!(xp, c); push!(zp, d)
                end
            end
        end
    end
    neff = length(yf)
    neff < 8 && return (NaN, neff)

    myf = mean(yf); myp = mean(yp); mxp = mean(xp)
    reg = regularization * neff
    s_ff = 0.0; s_yy = 0.0; s_yx = 0.0; s_xx = 0.0; c_y = 0.0; c_x = 0.0
    if gz === nothing
        @inbounds for i in 1:neff
            a = yf[i] - myf; b = yp[i] - myp; c = xp[i] - mxp
            s_ff += a * a
            s_yy += b * b; s_yx += b * c; s_xx += c * c
            c_y += a * b; c_x += a * c
        end
        s_ff <= 1e-12 && return (0.0, neff)
        rss_red = max(1e-12, s_ff - (c_y * c_y) / (s_yy + reg))
        d2 = (s_yy + reg) * (s_xx + reg) - s_yx * s_yx
        d2 <= 1e-12 && return (0.0, neff)
        by = ((s_xx + reg) * c_y - s_yx * c_x) / d2
        bx = (-s_yx * c_y + (s_yy + reg) * c_x) / d2
        rss_full = max(1e-12, s_ff - (by * c_y + bx * c_x))
    else
        mzp = mean(zp)
        s_yz = 0.0; s_zz = 0.0; s_zx = 0.0; c_z = 0.0
        @inbounds for i in 1:neff
            a = yf[i] - myf; b = yp[i] - myp; c = xp[i] - mxp; d = zp[i] - mzp
            s_ff += a * a
            s_yy += b * b; s_yz += b * d; s_zz += d * d
            s_yx += b * c; s_zx += d * c; s_xx += c * c
            c_y += a * b; c_z += a * d; c_x += a * c
        end
        s_ff <= 1e-12 && return (0.0, neff)
        d2 = (s_yy + reg) * (s_zz + reg) - s_yz * s_yz
        d2 <= 1e-12 && return (0.0, neff)
        by_r = ((s_zz + reg) * c_y - s_yz * c_z) / d2
        bz_r = (-s_yz * c_y + (s_yy + reg) * c_z) / d2
        rss_red = max(1e-12, s_ff - (by_r * c_y + bz_r * c_z))

        A = [s_yy + reg  s_yz        s_yx;
             s_yz        s_zz + reg  s_zx;
             s_yx        s_zx        s_xx + reg]
        rhs = [c_y, c_z, c_x]
        coef = A \ rhs
        rss_full = max(1e-12, s_ff - dot(coef, rhs))
    end
    te = max(0.0, 0.5 * log(rss_red / rss_full) / log(base))
    return (te, neff)
end

"""
    gcopula_conditional_te(x, y, z=nothing; h=1, target_lag=0, base=2.0,
                           regularization=1e-6, surrogate=CircularShift(14), nboot=100,
                           bidirectional=false, reverse_target_lag=target_lag,
                           rng=Random.default_rng()) -> TEResult

Bin-free continuous regularized Gaussian-copula conditional transfer entropy (`k = l = m = 1`)
on empirical rank-normal marginals (`0.5 * log_base(RSS_red / RSS_full)` under mild ridge
regularization `regularization * n_eff`). Exact under a continuous Gaussian copula when
`regularization = 0` and predictors are full-rank; eliminates 4D histogram sparsity while
supporting target reporting-lag alignment (`target_lag`).
"""
function gcopula_conditional_te(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    z::Union{Nothing, AbstractVector{<:Real}}=nothing;
    h::Int=1,
    target_lag::Int=0,
    base::Real=2.0,
    regularization::Real=1e-6,
    surrogate::AbstractSurrogate=CircularShift(14),
    nboot::Int=100,
    bidirectional::Bool=false,
    reverse_target_lag::Int=target_lag,
    rng::AbstractRNG=Random.default_rng(),
)
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0 (got $nboot)."))
    if surrogate isa MarkovBlockBootstrap || surrogate isa ConditionalShuffle
        throw(ArgumentError(
            "gcopula_conditional_te operates on continuous rank-normal scores and does not support " *
            "$(typeof(surrogate)). Use CircularShift, SeasonalShift, BlockShuffle, PhaseRandomize, or IIDShuffle."
        ))
    end
    n = length(y)
    length(x) == n || throw(DimensionMismatch("x and y must have equal length."))
    if z !== nothing
        length(z) == n || throw(DimensionMismatch("z must have equal length to x and y."))
    end
    bf = Float64(base)
    regf = Float64(regularization)
    gx = rank_normal_scores(x)
    gy = rank_normal_scores(y)
    gz = z === nothing ? nothing : rank_normal_scores(z)

    te, neff = _raw_gcopula_te(gx, gy, gz; h=h, target_lag=target_lag, base=bf, regularization=regf)

    surr_vals = Float64[]
    if nboot > 0 && isfinite(te)
        sizehint!(surr_vals, nboot)
        spec = surrogate isa PhaseRandomize ? _fit_phase_spectrum(gx) : nothing
        for _ in 1:nboot
            gx_b = spec === nothing ? generate_surrogate(surrogate, gx, rng) : _sample_phase_surrogate(spec, rng)
            tv, _ = _raw_gcopula_te(gx_b, gy, gz; h=h, target_lag=target_lag, base=bf, regularization=regf)
            push!(surr_vals, tv)
        end
    end
    stats = _summarize_surrogates(te, surr_vals)

    rev_te, rev_eff, net_eff = NaN, NaN, NaN
    if bidirectional
        rev = gcopula_conditional_te(
            y, x, z;
            h=h, target_lag=reverse_target_lag, base=bf, regularization=regf,
            surrogate=surrogate, nboot=nboot, bidirectional=false, rng=rng,
        )
        rev_te = rev.te
        rev_eff = rev.effective_te
        net_eff = stats.eff - rev_eff
    end

    return TEResult(
        te, stats.eff, stats.smean, stats.sstd, stats.z, stats.pval,
        1.0, 1, 1, h, target_lag, neff, nboot,
        false, rev_te, rev_eff, net_eff, stats.n_valid,
    )
end

"""
    associations_renyi_te(x, y; kwargs...) -> TEResult

Optional backend bridge powered by `Associations.jl` (loaded automatically as a Julia
package extension when the user runs `using Associations`). Provides continuous
nearest-neighbor (`Kraskov` / `LeonenkoProzantoSavani`) and `Associations.jl` binning
estimators paired with `RenyiTransferEntropy.jl`'s surrogates and `target_lag` alignment.
"""
function associations_renyi_te(args...; kwargs...)
    throw(ErrorException(
        "associations_renyi_te requires the optional Associations.jl package extension. " *
        "Run `using Associations` alongside `using RenyiTransferEntropy` to activate it."
    ))
end
