# Compositional Arimoto–Rényi Transfer Entropy:
#   1. Exact Non-Negative Telescoping Chain-Rule / Hierarchical Layer Decomposition
#   2. Blackwell Source-Garbling Monotonicity & Empirical SDPI Contraction Ratio
#   3. Disjoint Temporal Coarse-Graining & Tail-to-Bulk Crossover Spectrum
#   4. Per-Stratum Arimoto–Rényi Partial Information Decomposition (Redundancy, Unique, Synergy)

"""
    HierarchicalDecompositionResult

Exact non-negative telescoping chain-rule decomposition of Arimoto–Rényi transfer entropy
across an ordered sequence of predictor layers `(X_1, X_2, ..., X_R)` predicting `Y` given
baseline history `C = (Y_past[, Z_past])`:

    T^A_q((X_1, ..., X_R) -> Y | C) = Σ_{r=1}^R Δ_r,   Δ_r = T^A_q(X_r -> Y | C, X_1, ..., X_{r-1}) >= 0.
"""
struct HierarchicalDecompositionResult
    labels::Vector{String}
    increments::Vector{Float64}
    cumulative::Vector{Float64}
    fractions::Vector{Float64}
    total_te::Float64
    baseline_entropy::Float64
    final_entropy::Float64
    telescoping_error::Float64
    q::Float64
    h::Int
    n_eff::Int
    base::Float64
end

function Base.show(io::IO, r::HierarchicalDecompositionResult)
    @printf(io, "HierarchicalDecompositionResult(q=%.2f, h=%d, n=%d | Total=%.4f, err=%.1e | %s)",
            r.q, r.h, r.n_eff, r.total_te, r.telescoping_error,
            join([@sprintf("%s=%.4f(%.0f%%)", lb, inc, 100 * fr)
                  for (lb, inc, fr) in zip(r.labels, r.increments, r.fractions)], ", "))
end

"""
    BlackwellGarblingResult

Verification of Blackwell / data-processing monotonicity for Arimoto–Rényi transfer entropy
under a source garbling or coarsening channel `X -> X̃ = K(X)`:

    T^A_q(X̃ -> Y | C) <= T^A_q(X -> Y | C),   η̂_q = T^A_q(X̃ -> Y | C) / T^A_q(X -> Y | C) ∈ [0, 1].
"""
struct BlackwellGarblingResult
    te_original::Float64
    te_garbled::Float64
    contraction_ratio::Float64
    information_loss::Float64
    monotone_ok::Bool
    q::Float64
    h::Int
    n_eff::Int
    base::Float64
end

function Base.show(io::IO, r::BlackwellGarblingResult)
    @printf(io, "BlackwellGarblingResult(q=%.2f, h=%d | Orig=%.4f, Garbled=%.4f, η̂_q=%.3f, loss=%.4f, ok=%s)",
            r.q, r.h, r.te_original, r.te_garbled, r.contraction_ratio, r.information_loss, string(r.monotone_ok))
end

"""
    CoarseGrainScaleRow

Summary row for a single disjoint temporal coarse-graining block scale `delta` and Rényi order `q`.
"""
struct CoarseGrainScaleRow
    delta::Int
    q::Float64
    n_blocks::Int
    zero_frac_x::Float64
    zero_frac_y::Float64
    kurtosis_x::Float64
    kurtosis_y::Float64
    raw_te::Float64
    effective_te::Float64
    pvalue::Float64
end

"""
    ArimotoPIDResult

Per-stratum Arimoto–Rényi Partial Information Decomposition of two sources `(X_1, X_2)`
predicting `Y` given conditioning history `C = (Y_past[, Z_past])`:

    I_1 = R + U_1,   I_2 = R + U_2,   I_12 = R + U_1 + U_2 + S,

with guaranteed non-negativity `R >= 0`, `U_1 >= 0`, `U_2 >= 0` for all `q > 0`, exact
pure redundancy on identical copies, pure unique information on independent noise, and pure
synergy on XOR couplings. At `q = 2`, all components map monotonically onto bounded spherical
proper-score Bayes-risk reductions (Theorem 2).
"""
struct ArimotoPIDResult
    i1::Float64
    i2::Float64
    i12::Float64
    redundancy::Float64
    unique1::Float64
    unique2::Float64
    synergy::Float64
    mmi_redundancy::Float64
    q::Float64
    h::Int
    n_eff::Int
    base::Float64
end

function Base.show(io::IO, r::ArimotoPIDResult)
    @printf(io,
            "ArimotoPIDResult(q=%.2f, h=%d, n=%d | I12=%.4f = R:%.4f + U1:%.4f + U2:%.4f + S:%.4f)",
            r.q, r.h, r.n_eff, r.i12, r.redundancy, r.unique1, r.unique2, r.synergy)
end

# -------------------------------------------------------------------------
# Internal multi-source alignment helper
# -------------------------------------------------------------------------
function _align_multi_source_columns(
    sxs::Vector{Vector{Int}},
    sy::Vector{Int};
    k::Int = 1,
    l::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    sz::Union{Nothing, Vector{Int}} = nothing,
    m::Int = 1,
    τz::Int = 1,
)
    (h >= 1 && k >= 1 && l >= 1 && m >= 1) || throw(ArgumentError("h, k, l, m must all be >= 1."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0."))
    (τx >= 1 && τy >= 1 && τz >= 1) || throw(ArgumentError("τx, τy, τz must all be >= 1."))
    n = length(sy)
    isempty(sxs) && throw(ArgumentError("At least one source series must be provided."))
    for sx in sxs
        length(sx) == n || throw(DimensionMismatch("All source series must have length equal to target ($n)."))
    end
    if sz !== nothing
        length(sz) == n || throw(DimensionMismatch("Confounder z must have length equal to target ($n)."))
    end
    max_y_back = target_lag + (k - 1) * τy
    max_x_back = (l - 1) * τx
    max_z_back = sz === nothing ? 0 : (m - 1) * τz
    t_start = 1 + max(max_y_back, max_x_back, max_z_back)
    t_end = n - h
    t_end < t_start && return (Int[], Vector{Vector{Int}}(), Vector{Vector{Vector{Int}}}())

    valid_t = Int[]
    sizehint!(valid_t, t_end - t_start + 1)
    @inbounds for t in t_start:t_end
        ok = sy[t + h] > 0
        if ok
            for j in 0:(k - 1)
                if sy[t - target_lag - j * τy] <= 0; ok = false; break; end
            end
        end
        if ok
            for sx in sxs
                for j in 0:(l - 1)
                    if sx[t - j * τx] <= 0; ok = false; break; end
                end
                !ok && break
            end
        end
        if ok && sz !== nothing
            for j in 0:(m - 1)
                if sz[t - j * τz] <= 0; ok = false; break; end
            end
        end
        ok && push!(valid_t, t)
    end

    neff = length(valid_t)
    yfut = [sy[t + h] for t in valid_t]
    base_cols = Vector{Vector{Int}}()
    for j in 0:(k - 1)
        push!(base_cols, [sy[t - target_lag - j * τy] for t in valid_t])
    end
    if sz !== nothing
        for j in 0:(m - 1)
            push!(base_cols, [sz[t - j * τz] for t in valid_t])
        end
    end
    src_cols = Vector{Vector{Vector{Int}}}()
    for sx in sxs
        cols_r = Vector{Vector{Int}}()
        for j in 0:(l - 1)
            push!(cols_r, [sx[t - j * τx] for t in valid_t])
        end
        push!(src_cols, cols_r)
    end
    return yfut, base_cols, src_cols
end

# -------------------------------------------------------------------------
# 1. Exact Non-Negative Telescoping Hierarchical Decomposition
# -------------------------------------------------------------------------
"""
    hierarchical_arimoto_decomposition(
        sources::AbstractVector,
        y::AbstractVector;
        labels=nothing,
        z=nothing,
        q::Real=1.0,
        k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=QuantileBins(3),
        base::Real=2.0,
    ) -> HierarchicalDecompositionResult

Compute the exact non-negative telescoping Arimoto–Rényi chain-rule decomposition across
an ordered hierarchy of source series `sources = [X_1, X_2, ..., X_R]` (for example,
`[national_wave, regional_wave, local_neighbor]`) predicting `y` given `Y_past` (and
optional confounder `z`). Every incremental layer `Δ_r = H^A_q(Y | C_{r-1}) - H^A_q(Y | C_r)`
is guaranteed non-negative for all `q > 0` and sums identically to the joint Arimoto–Rényi
transfer entropy `T^A_q((X_1, ..., X_R) -> Y | C_0)`.
"""
function hierarchical_arimoto_decomposition(
    sources::AbstractVector,
    y::AbstractVector{<:Real};
    labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 1.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    R = length(sources)
    R >= 1 || throw(ArgumentError("sources must contain at least one predictor series."))
    lbls = labels === nothing ? ["Layer_$r" for r in 1:R] : String.(labels)
    length(lbls) == R || throw(DimensionMismatch("labels length ($(length(lbls))) must match sources ($R)."))

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sy = encode(enc_y, y)
    sxs = [encode(encoder, src) for src in sources]
    sz = z === nothing ? nothing : encode(encoder_z, z)

    yfut, base_cols, src_cols = _align_multi_source_columns(sxs, sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    neff = length(yfut)
    if neff == 0
        return HierarchicalDecompositionResult(lbls, fill(NaN, R), fill(NaN, R), fill(NaN, R),
                                               NaN, NaN, NaN, NaN, qf, h, 0, bf)
    end

    pmf0, w0, _ = _empirical_cond_pmf(yfut, base_cols, nothing)
    H_prev = arimoto_conditional_entropy(pmf0, qf; weights = w0, base = bf)
    H_base = H_prev

    cur_cols = copy(base_cols)
    incs = Vector{Float64}(undef, R)
    cums = Vector{Float64}(undef, R)
    for r in 1:R
        append!(cur_cols, src_cols[r])
        pmf_r, w_r, _ = _empirical_cond_pmf(yfut, cur_cols, nothing)
        H_cur = arimoto_conditional_entropy(pmf_r, qf; weights = w_r, base = bf)
        incs[r] = max(0.0, H_prev - H_cur)
        cums[r] = max(0.0, H_base - H_cur)
        H_prev = H_cur
    end
    H_final = H_prev
    total_te = max(0.0, H_base - H_final)
    err = abs(sum(incs) - total_te)
    fracs = total_te > 1e-12 ? (incs ./ total_te) : zeros(Float64, R)
    return HierarchicalDecompositionResult(lbls, incs, cums, fracs, total_te, H_base, H_final, err, qf, h, neff, bf)
end

# -------------------------------------------------------------------------
# 2. Blackwell Source-Garbling Monotonicity & SDPI Contraction Ratio
# -------------------------------------------------------------------------
"""
    blackwell_garbling_ratio(
        x::AbstractVector,
        y::AbstractVector,
        garbled_x::AbstractVector;
        z=nothing, q::Real=1.0, k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_garbled::Union{Nothing, AbstractEncoder}=nothing,
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=QuantileBins(3),
        base::Real=2.0,
    ) -> BlackwellGarblingResult

Evaluate empirical Blackwell / data-processing contraction of Arimoto–Rényi transfer entropy
when source `x` is passed through a coarsening or garbling channel `garbled_x = K(x)`.
Under any deterministic function `K(x)` (coarsening / aggregation), Arimoto–Rényi TE satisfies
exact finite-sample monotonicity `T^A_q(K(X) -> Y | C) <= T^A_q(X -> Y | C)` for all `q > 0`.
"""
function blackwell_garbling_ratio(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    garbled_x::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 1.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_garbled::Union{Nothing, AbstractEncoder} = nothing,
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    enc_y = encoder_y === nothing ? encoder : encoder_y
    enc_g = encoder_garbled === nothing ? encoder : encoder_garbled
    sx = encode(encoder, x)
    sg = encode(enc_g, garbled_x)
    sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)

    # Align jointly so both original and garbled TE use the exact same valid indices
    yfut, base_cols, src_cols = _align_multi_source_columns([sx, sg], sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    neff = length(yfut)
    if neff == 0
        return BlackwellGarblingResult(NaN, NaN, NaN, NaN, false, qf, h, 0, bf)
    end
    pmf0, w0, _ = _empirical_cond_pmf(yfut, base_cols, nothing)
    H0 = arimoto_conditional_entropy(pmf0, qf; weights = w0, base = bf)
    pmf_x, w_x, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[1]), nothing)
    pmf_g, w_g, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[2]), nothing)
    te_orig = H0 - arimoto_conditional_entropy(pmf_x, qf; weights = w_x, base = bf)
    te_garb = H0 - arimoto_conditional_entropy(pmf_g, qf; weights = w_g, base = bf)
    ratio = te_orig > 1e-12 ? (te_garb / te_orig) : (te_garb <= 1e-12 ? 0.0 : Inf)
    loss = te_orig - te_garb
    ok = te_garb <= te_orig + 1e-9 * max(1.0, te_orig)
    return BlackwellGarblingResult(te_orig, te_garb, ratio, loss, ok, qf, h, neff, bf)
end

"""
    blackwell_garbling_ratio(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real},
        K::AbstractMatrix{<:Real};
        z=nothing, q::Real=1.0, h::Int=1, rng::AbstractRNG=Random.default_rng(), kwargs...
    ) -> BlackwellGarblingResult

Push the empirical joint distribution `P(C, X, Y)` deterministically through the discrete
row-stochastic Markov garbling kernel `K` (`K[a, b] = P(X̃ = b | X = a)`), forming the exact
garbled joint law `P̃(C, X̃, Y) = ∑_x P(C, x, Y) K(x, X̃)` (or the `l`-fold memoryless product
kernel when `l > 1`), guaranteeing exact Blackwell data-processing contraction
`T^A_q(X̃ -> Y | C) <= T^A_q(X -> Y | C)` for all `q > 0`. (`rng` is accepted for API
compatibility and unused.)
"""
function blackwell_garbling_ratio(
    x::AbstractVector{<:Real},
    y::AbstractVector{<:Real},
    K::AbstractMatrix{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 1.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    nrows, ncols = size(K)
    (nrows >= 1 && ncols >= 1) || throw(ArgumentError("Garbling kernel K must be non-empty."))
    Kf = Matrix{Float64}(undef, nrows, ncols)
    for i in 1:nrows
        rs = 0.0
        for j in 1:ncols
            v = Float64(K[i, j])
            (isfinite(v) && v >= 0.0) || throw(ArgumentError("Kernel entries must be finite and non-negative."))
            Kf[i, j] = v
            rs += v
        end
        abs(rs - 1.0) <= 1e-8 || throw(ArgumentError("Row $i of garbling kernel K must sum to 1 (got $rs)."))
        Kf[i, :] ./= rs
    end

    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx = encode(encoder, x)
    sy = encode(enc_y, y)
    sz = z === nothing ? nothing : encode(encoder_z, z)
    yfut, base_cols, src_cols = _align_multi_source_columns([sx], sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    neff = length(yfut)
    if neff == 0
        return BlackwellGarblingResult(NaN, NaN, NaN, NaN, false, qf, h, 0, bf)
    end
    ncols^l <= 4096 || throw(ArgumentError("Product kernel output cardinality ncols^l = $(ncols^l) exceeds 4096."))

    # Exact empirical H0 and H_orig
    pmf0, w0, _ = _empirical_cond_pmf(yfut, base_cols, nothing)
    H0 = arimoto_conditional_entropy(pmf0, qf; weights = w0, base = bf)
    pmf_x, w_x, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[1]), nothing)
    te_orig = H0 - arimoto_conditional_entropy(pmf_x, qf; weights = w_x, base = bf)

    # Push exact empirical joint P(c, x, y) through K (or K^{⊗l} for l > 1)
    ys_u = sort(unique(yfut))
    K_y = length(ys_u)
    y_map = Dict(yv => idx for (idx, yv) in enumerate(ys_u))
    nc = length(base_cols)
    xcols = src_cols[1]

    # Map c_key -> Dict{x_tuple -> counts[1:K_y]}
    c_orig = Dict{Vector{Int}, Dict{Vector{Int}, Vector{Float64}}}()
    cbuf = Vector{Int}(undef, nc); xbuf = Vector{Int}(undef, l)
    for i in 1:neff
        @inbounds for j in 1:nc; cbuf[j] = base_cols[j][i]; end
        @inbounds for j in 1:l
            xj = xcols[j][i]
            (1 <= xj <= nrows) || throw(ArgumentError("Encoded state $xj exceeds kernel rows ($nrows)."))
            xbuf[j] = xj
        end
        dx = get!(c_orig, copy(cbuf)) do; Dict{Vector{Int}, Vector{Float64}}(); end
        vy = get!(dx, copy(xbuf)) do; zeros(Float64, K_y); end
        vy[y_map[yfut[i]]] += 1.0 / neff
    end

    # Accumulate exact garbled conditional PMF rows and weights
    garb_rows = Vector{Float64}[]
    garb_w = Float64[]
    out_tuples = [collect(Tuple(ci)) for ci in CartesianIndices(ntuple(_ -> ncols, l))]
    for (_, dx) in c_orig
        for xt_out in out_tuples
            p_row = zeros(Float64, K_y)
            for (xt_in, vy) in dx
                kprod = 1.0
                @inbounds for j in 1:l
                    kprod *= Kf[xt_in[j], xt_out[j]]
                end
                kprod <= 0.0 && continue
                @inbounds for iy in 1:K_y
                    p_row[iy] += vy[iy] * kprod
                end
            end
            w_row = sum(p_row)
            if w_row > 1e-15
                p_row ./= w_row
                push!(garb_rows, p_row)
                push!(garb_w, w_row)
            end
        end
    end
    n_rows = length(garb_rows)
    pmf_g = Matrix{Float64}(undef, n_rows, K_y)
    for i in 1:n_rows
        pmf_g[i, :] .= garb_rows[i]
    end
    H_garb = arimoto_conditional_entropy(pmf_g, qf; weights = garb_w, base = bf)
    te_garb = max(0.0, H0 - H_garb)
    ratio = te_orig > 1e-12 ? (te_garb / te_orig) : (te_garb <= 1e-12 ? 0.0 : Inf)
    loss = te_orig - te_garb
    ok = te_garb <= te_orig + 1e-9 * max(1.0, te_orig)
    return BlackwellGarblingResult(te_orig, te_garb, ratio, loss, ok, qf, h, neff, bf)
end

# -------------------------------------------------------------------------
# 3. Disjoint Temporal Coarse-Graining & Tail-to-Bulk Spectrum
# -------------------------------------------------------------------------
"""
    coarse_grain_blocks(v::AbstractVector{<:Real}, block_w::Int; agg::Symbol=:sum) -> Vector{Float64}

Aggregate a time series into strictly non-overlapping disjoint blocks of width `block_w`
(`:sum` or `:mean`). Propagates missing/non-finite entries as `NaN` within any incomplete block.
Evaluating 1-block-lag transfer entropy on disjoint blocks automatically satisfies the
zero-overlap condition `w <= h`.
"""
function coarse_grain_blocks(v::AbstractVector{<:Union{Missing, Real}}, block_w::Int; agg::Symbol = :sum)
    block_w >= 1 || throw(ArgumentError("block_w must be >= 1 (got $block_w)."))
    (agg == :sum || agg == :mean) || throw(ArgumentError("agg must be :sum or :mean."))
    nb = div(length(v), block_w)
    out = fill(NaN, nb)
    @inbounds for b in 1:nb
        s = 0.0; ok = true
        for t in ((b - 1) * block_w + 1):(b * block_w)
            raw = v[t]
            if raw === missing
                ok = false; break
            end
            val = Float64(raw)
            if isfinite(val); s += val; else; ok = false; break; end
        end
        if ok
            out[b] = agg == :mean ? (s / block_w) : s
        end
    end
    return out
end

function coarse_grain_blocks(Y::AbstractMatrix{<:Union{Missing, Real}}, block_w::Int; agg::Symbol = :sum)
    block_w >= 1 || throw(ArgumentError("block_w must be >= 1 (got $block_w)."))
    (agg == :sum || agg == :mean) || throw(ArgumentError("agg must be :sum or :mean."))
    nb = div(size(Y, 1), block_w)
    M = size(Y, 2)
    out = fill(NaN, nb, M)
    for j in 1:M
        out[:, j] .= coarse_grain_blocks(view(Y, :, j), block_w; agg = agg)
    end
    return out
end

function _sample_excess_kurtosis(v::AbstractVector{<:Real})
    vals = Float64[Float64(x) for x in v if isfinite(x)]
    length(vals) < 4 && return NaN
    μ = mean(vals); σ = std(vals)
    σ <= 1e-12 && return NaN
    return mean(((vals .- μ) ./ σ).^4) - 3.0
end

"""
    coarse_grain_spectrum(
        x::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        deltas::AbstractVector{Int}=[1, 2, 4, 13],
        qs::AbstractVector{<:Real}=[0.5, 1.0, 2.0],
        period::Int=52,
        agg::Symbol=:sum,
        encoder::AbstractEncoder=HurdleBins(2),
        nboot::Int=99,
        base::Real=2.0,
        rng::AbstractRNG=Random.default_rng(),
    ) -> Vector{CoarseGrainScaleRow}

Evaluate Arimoto–Rényi transfer entropy across non-overlapping disjoint coarse-graining
scales `deltas` (ideally exact divisors of `period`, e.g., `1, 2, 4, 13` for a 52-week year)
at 1-block lag (zero smoothing overlap) paired with matched calendar-locked `BlockShuffle(period ÷ delta)`
surrogates. Tracks zero-inflation and excess kurtosis alongside effective TE to diagnose
tail-to-bulk dominance crossovers across temporal scales.
"""
function coarse_grain_spectrum(
    x::AbstractVector{<:Union{Missing, Real}},
    y::AbstractVector{<:Union{Missing, Real}};
    deltas::AbstractVector{Int} = [1, 2, 4, 13],
    qs::AbstractVector{<:Real} = [0.5, 1.0, 2.0],
    period::Int = 52,
    agg::Symbol = :sum,
    encoder::AbstractEncoder = HurdleBins(2),
    nboot::Int = 99,
    base::Real = 2.0,
    rng::AbstractRNG = Random.default_rng(),
)
    length(x) == length(y) || throw(DimensionMismatch("x and y must have equal length."))
    all(>=(1), deltas) || throw(ArgumentError("All deltas must be >= 1."))
    period >= 1 || throw(ArgumentError("period must be >= 1."))
    all(qv -> isfinite(Float64(qv)) && Float64(qv) > 0.0, qs) || throw(ArgumentError("All qs must be finite and > 0."))
    nboot >= 0 || throw(ArgumentError("nboot must be >= 0."))
    (isfinite(Float64(base)) && Float64(base) > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    rows = CoarseGrainScaleRow[]
    for Δ in deltas
        xc = coarse_grain_blocks(x, Δ; agg = agg)
        yc = coarse_grain_blocks(y, Δ; agg = agg)
        nb = length(xc)
        fx = filter(isfinite, xc); fy = filter(isfinite, yc)
        zfx = isempty(fx) ? NaN : count(==(0.0), fx) / length(fx)
        zfy = isempty(fy) ? NaN : count(==(0.0), fy) / length(fy)
        kx = _sample_excess_kurtosis(xc)
        ky = _sample_excess_kurtosis(yc)
        blk_p = max(2, round(Int, period / Δ))
        surr = nb >= 2 * blk_p ? BlockShuffle(blk_p) : CircularShift(max(1, min(4, div(nb, 4))))
        for qv in qs
            r = arimoto_te(xc, yc; q = qv, h = 1, encoder = encoder, surrogate = surr,
                           nboot = nboot, base = base, rng = rng)
            push!(rows, CoarseGrainScaleRow(Δ, Float64(qv), nb, zfx, zfy, kx, ky,
                                            r.te, r.effective_te, r.pvalue))
        end
    end
    return rows
end

# -------------------------------------------------------------------------
# 4. Per-Stratum Arimoto–Rényi Partial Information Decomposition (PID)
# -------------------------------------------------------------------------
function _arimoto_cond_norm_by_stratum(yfut::Vector{Int}, c_cols::Vector{Vector{Int}},
                                       x_cols::Vector{Vector{Int}}, q::Float64)
    neff = length(yfut)
    nc = length(c_cols); nx = length(x_cols)
    # Map c_key -> (Ref(count_c), Dict{x_key -> Dict{y -> count}})
    cmap = Dict{Vector{Int}, Tuple{Base.RefValue{Int}, Dict{Vector{Int}, Dict{Int, Int}}}}()
    cbuf = Vector{Int}(undef, nc)
    xbuf = Vector{Int}(undef, nx)
    for i in 1:neff
        @inbounds for j in 1:nc; cbuf[j] = c_cols[j][i]; end
        @inbounds for j in 1:nx; xbuf[j] = x_cols[j][i]; end
        entry = get(cmap, cbuf, nothing)
        if entry === nothing
            d_y = Dict{Int, Int}(yfut[i] => 1)
            d_x = Dict{Vector{Int}, Dict{Int, Int}}(copy(xbuf) => d_y)
            cmap[copy(cbuf)] = (Ref(1), d_x)
        else
            cnt_ref, d_x = entry
            cnt_ref[] += 1
            d_y = get(d_x, xbuf, nothing)
            if d_y === nothing
                d_x[copy(xbuf)] = Dict{Int, Int}(yfut[i] => 1)
            else
                d_y[yfut[i]] = get(d_y, yfut[i], 0) + 1
            end
        end
    end

    # Return Dict{c_key => (w_c, E_{X|c}[||p(.|c,X)||_q])} (or H_1(Y|c,X) for q==1)
    out = Dict{Vector{Int}, Tuple{Float64, Float64}}()
    for (ck, (cnt_ref, d_x)) in cmap
        cnt_c = cnt_ref[]
        wc = cnt_c / neff
        acc = 0.0
        for (_, d_y) in d_x
            ncx = sum(values(d_y))
            w_xc = ncx / cnt_c
            if abs(q - 1.0) < 1e-10
                h_cx = 0.0
                for cval in values(d_y)
                    p = cval / ncx
                    h_cx -= p * log(p)
                end
                acc += w_xc * h_cx
            else
                s = 0.0
                for cval in values(d_y)
                    p = cval / ncx
                    s += p^q
                end
                acc += w_xc * (s^(1.0 / q))
            end
        end
        out[ck] = (wc, acc)
    end
    return out
end

"""
    arimoto_pid(
        x1::AbstractVector{<:Real},
        x2::AbstractVector{<:Real},
        y::AbstractVector{<:Real};
        z=nothing, q::Real=2.0, k::Int=1, l::Int=1, m::Int=1, h::Int=1,
        target_lag::Int=0, τx::Int=1, τy::Int=1, τz::Int=1,
        encoder::AbstractEncoder=QuantileBins(3),
        encoder_y::Union{Nothing, AbstractEncoder}=nothing,
        encoder_z::AbstractEncoder=QuantileBins(3),
        base::Real=2.0,
    ) -> ArimotoPIDResult

Decompose the joint Arimoto–Rényi transfer entropy `I_12 = T^A_q((X_1, X_2) -> Y | C)` into
non-negative **redundancy** `R`, **unique informations** `U_1, U_2`, and **synergy** `S`
satisfying `I_1 = R + U_1`, `I_2 = R + U_2`, and `I_12 = R + U_1 + U_2 + S`. Uses the exact
per-stratum Arimoto norm bound (minimum expected norm across `X_1, X_2` for `q > 1`, maximum
for `0 < q < 1`, and maximum conditional entropy for `q = 1`), guaranteeing `R, U_1, U_2 >= 0`
for all `q > 0`. Synergy `S` is unconditionally non-negative for `0 < q <= 1` (and on
single-stratum laws for all `q > 0`), whereas for `q > 1` on heterogeneous multi-stratum
mixtures `S` can occasionally be negative because of the concave `q/(1-q) log` outer transform.
At `q = 2`, this corresponds directly to bounded spherical proper-score Bayes-risk decomposition.
"""
function arimoto_pid(
    x1::AbstractVector{<:Real},
    x2::AbstractVector{<:Real},
    y::AbstractVector{<:Real};
    z::Union{Nothing, AbstractVector{<:Real}} = nothing,
    q::Real = 2.0,
    k::Int = 1,
    l::Int = 1,
    m::Int = 1,
    h::Int = 1,
    target_lag::Int = 0,
    τx::Int = 1,
    τy::Int = 1,
    τz::Int = 1,
    encoder::AbstractEncoder = QuantileBins(3),
    encoder_y::Union{Nothing, AbstractEncoder} = nothing,
    encoder_z::AbstractEncoder = QuantileBins(3),
    base::Real = 2.0,
)
    qf = Float64(q); bf = Float64(base)
    (isfinite(qf) && qf > 0.0) || throw(ArgumentError("q must be finite and > 0."))
    (isfinite(bf) && bf > 1.0) || throw(ArgumentError("base must be finite and > 1."))
    enc_y = encoder_y === nothing ? encoder : encoder_y
    sx1 = encode(encoder, x1)
    sx2 = encode(encoder, x2)
    sy  = encode(enc_y, y)
    sz  = z === nothing ? nothing : encode(encoder_z, z)

    yfut, base_cols, src_cols = _align_multi_source_columns([sx1, sx2], sy; k, l, h, target_lag, τx, τy, sz, m, τz)
    neff = length(yfut)
    if neff == 0
        return ArimotoPIDResult(NaN, NaN, NaN, NaN, NaN, NaN, NaN, NaN, qf, h, 0, bf)
    end

    # Exact marginal and joint Arimoto TEs
    pmf0, w0, _ = _empirical_cond_pmf(yfut, base_cols, nothing)
    H0 = arimoto_conditional_entropy(pmf0, qf; weights = w0, base = bf)
    pmf1, w1, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[1]), nothing)
    pmf2, w2, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[2]), nothing)
    pmf12, w12, _ = _empirical_cond_pmf(yfut, vcat(base_cols, src_cols[1], src_cols[2]), nothing)

    H1  = arimoto_conditional_entropy(pmf1, qf; weights = w1, base = bf)
    H2  = arimoto_conditional_entropy(pmf2, qf; weights = w2, base = bf)
    H12 = arimoto_conditional_entropy(pmf12, qf; weights = w12, base = bf)

    I1  = max(0.0, H0 - H1)
    I2  = max(0.0, H0 - H2)
    I12 = max(0.0, H0 - H12)

    # Per-stratum Arimoto redundancy bound
    s1 = _arimoto_cond_norm_by_stratum(yfut, base_cols, src_cols[1], qf)
    s2 = _arimoto_cond_norm_by_stratum(yfut, base_cols, src_cols[2], qf)
    inv_logb = 1.0 / log(bf)
    if abs(qf - 1.0) < 1e-10
        H_min = sum(wc * max(v1, s2[ck][2]) for (ck, (wc, v1)) in s1) * inv_logb
    elseif qf > 1.0
        A_min = sum(wc * min(v1, s2[ck][2]) for (ck, (wc, v1)) in s1)
        H_min = (qf / (1.0 - qf)) * log(A_min) * inv_logb
    else
        A_min = sum(wc * max(v1, s2[ck][2]) for (ck, (wc, v1)) in s1)
        H_min = (qf / (1.0 - qf)) * log(A_min) * inv_logb
    end

    R = clamp(H0 - H_min, 0.0, min(I1, I2))
    U1 = max(0.0, I1 - R)
    U2 = max(0.0, I2 - R)
    S = I12 - I1 - I2 + R
    return ArimotoPIDResult(I1, I2, I12, R, U1, U2, S, min(I1, I2), qf, h, neff, bf)
end

"""
    arimoto_pid_order2(x1, x2, y; kwargs...) -> ArimotoPIDResult

Convenience wrapper for `arimoto_pid(x1, x2, y; q = 2.0, kwargs...)` (order-2 spherical
proper-score Bayes-risk Partial Information Decomposition). Rejects overriding `q`.
"""
function arimoto_pid_order2(x1::AbstractVector{<:Real}, x2::AbstractVector{<:Real}, y::AbstractVector{<:Real}; kwargs...)
    haskey(kwargs, :q) && throw(ArgumentError("arimoto_pid_order2 fixes q = 2.0; call arimoto_pid for general q."))
    return arimoto_pid(x1, x2, y; q = 2.0, kwargs...)
end
