# Causal forecasting toolkit: lag-aware Ridge ARX, additive hinge GAM-Ridge, GBM, and scoring

function _check_forecast_pair(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real})
    length(y) == length(yhat) ||
        throw(DimensionMismatch("Observed y (length $(length(y))) and predicted yhat (length $(length(yhat))) must have equal length."))
    isempty(y) && throw(ArgumentError("Forecast vectors must be non-empty."))
end

function mse(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real})
    _check_forecast_pair(y, yhat)
    return mean((Float64.(y) .- Float64.(yhat)).^2)
end

function mae(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real})
    _check_forecast_pair(y, yhat)
    return mean(abs.(Float64.(y) .- Float64.(yhat)))
end

rmse(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real}) = sqrt(mse(y, yhat))

"""
    tail_mse(y, yhat; quantile_thresh=0.9) -> Float64

Descriptive mean squared error restricted to extreme upper-tail observations
(`y >= quantile(y, quantile_thresh)`).

Note (forecaster's dilemma): conditioning strictly on realized outcomes is not a proper
scoring rule on its own and can reward upward bias; always evaluate alongside full-sample
proper scores (`mse`, `score_wis`, `score_energy`).
"""
function tail_mse(y::AbstractVector{<:Real}, yhat::AbstractVector{<:Real}; quantile_thresh::Real=0.9)
    _check_forecast_pair(y, yhat)
    qt = Float64(quantile_thresh)
    (0.0 < qt < 1.0) || throw(ArgumentError("quantile_thresh must lie strictly in (0, 1)."))
    yf = Float64.(y)
    yhf = Float64.(yhat)
    thr = quantile(yf, qt)
    idx = findall(>=(thr), yf)
    isempty(idx) && return NaN
    return mse(yf[idx], yhf[idx])
end

"""
    fit_ridge(X::AbstractMatrix{<:Real}, y::AbstractVector{<:Real};
              λ::Real=1.0, standardize::Bool=true,
              feature_weights::Union{Nothing, AbstractVector{<:Real}}=nothing) -> (intercept, coef, μ, σ)

Fit L2-regularized linear regression (unpenalized intercept).
Requires finite inputs and `λ >= 0` (uses SVD/QR least squares when `λ == 0`).
When `standardize = true` (default), each predictor column is centered and scaled to unit SD
prior to ridge penalization. When `feature_weights` (non-negative vector of length `size(X, 2)`)
is supplied, predictor `j` receives differential ridge penalty `λ / feature_weights[j]` on the
standardized scale (equivalently scaling column `j` by `sqrt(feature_weights[j])` before ridge
fitting and folding the weight back into `coef` so `predict_ridge(model, X_new)` operates
directly on raw `X_new`; zero-weight predictors receive `coef[j] = 0.0`).
"""
function fit_ridge(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    λ::Real=1.0,
    standardize::Bool=true,
    feature_weights::Union{Nothing, AbstractVector{<:Real}}=nothing,
)
    Base.require_one_based_indexing(X, y)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("Rows of X ($n) must match length(y) ($(length(y)))."))
    n >= 1 || throw(ArgumentError("X and y must have at least 1 observation."))
    λf = Float64(λ)
    (isfinite(λf) && λf >= 0.0) || throw(ArgumentError("Ridge penalty λ must be finite and >= 0 (got $λ)."))

    sw = nothing
    if feature_weights !== nothing
        length(feature_weights) == p ||
            throw(DimensionMismatch("Length of feature_weights ($(length(feature_weights))) must match columns of X ($p)."))
        sw = Vector{Float64}(undef, p)
        @inbounds for j in 1:p
            wj = Float64(feature_weights[j])
            (isfinite(wj) && wj >= 0.0) ||
                throw(ArgumentError("All feature_weights must be finite and >= 0 (got $wj at index $j)."))
            sw[j] = sqrt(wj)
        end
    end

    yf = Float64.(y)
    all(isfinite, yf) || throw(ArgumentError("Target vector y contains non-finite values."))

    ȳ = mean(yf)
    yc = yf .- ȳ

    if p == 0
        return (intercept=ȳ, coef=Float64[], μ=Float64[], σ=Float64[])
    end

    μ = Vector{Float64}(undef, p)
    σ = Vector{Float64}(undef, p)
    Z = Matrix{Float64}(undef, n, p)
    for j in 1:p
        col = Float64.(view(X, :, j))
        all(isfinite, col) || throw(ArgumentError("Feature matrix X contains non-finite values in column $j."))
        m = mean(col)
        s = (standardize && n > 1) ? std(col) : 1.0
        μ[j] = m
        σ[j] = (standardize && s > 1e-12) ? s : 1.0
        if sw === nothing
            Z[:, j] .= (col .- m) ./ σ[j]
        elseif sw[j] == 0.0
            Z[:, j] .= 0.0
        else
            Z[:, j] .= ((col .- m) ./ σ[j]) .* sw[j]
        end
    end

    if λf == 0.0
        β = Z \ yc
    elseif p <= n
        A = Z' * Z
        for j in 1:p
            A[j, j] += λf
        end
        β = A \ (Z' * yc)
    else
        G = Z * Z'
        for i in 1:n
            G[i, i] += λf
        end
        β = Z' * (G \ yc)
    end
    if sw !== nothing
        @inbounds for j in 1:p
            β[j] = sw[j] == 0.0 ? 0.0 : β[j] * sw[j]
        end
    end
    return (intercept=ȳ, coef=β, μ=μ, σ=σ)
end

function predict_ridge(model, X::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(X)
    n, p = size(X)
    p == length(model.coef) ||
        throw(DimensionMismatch("X has $p columns, but fitted ridge model expects $(length(model.coef))."))
    if p == 0
        return fill(model.intercept, n)
    end
    out = fill(model.intercept, n)
    @inbounds for j in 1:p
        bj = model.coef[j]
        mj = model.μ[j]
        sj = model.σ[j]
        for i in 1:n
            out[i] += bj * (Float64(X[i, j]) - mj) / sj
        end
    end
    return out
end

"""
    build_lagged_design(y, X_cov; h=1, target_lag=0, ar_lags=[0, 1, 2], x_lags=[0], orig_indices=nothing)

Construct strictly causal design matrix and target vector for direct horizon-`h` forecasting:
at forecast origin `t`, target is `y[t + h]`, AR features are `y[t - target_lag - lag]` for
non-negative `lag in ar_lags`, and covariate features are `X_cov[t - lag, :]` for non-negative
`lag in x_lags`. Returns `(D, yt, ts)`.
"""
function build_lagged_design(
    y::AbstractVector{<:Real},
    X_cov::Union{Nothing, AbstractMatrix{<:Real}};
    h::Int=1,
    target_lag::Int=0,
    ar_lags::AbstractVector{Int}=[0, 1, 2],
    x_lags::AbstractVector{Int}=[0],
    orig_indices::Union{Nothing, AbstractVector{Int}}=nothing,
)
    Base.require_one_based_indexing(y)
    h >= 1 || throw(ArgumentError("Horizon h must be >= 1 (got $h)."))
    target_lag >= 0 || throw(ArgumentError("target_lag must be >= 0 (got $target_lag)."))
    all(>=(0), ar_lags) || throw(ArgumentError("All ar_lags must be non-negative to prevent target leakage."))
    all(>=(0), x_lags) || throw(ArgumentError("All x_lags must be non-negative to prevent target leakage."))

    n = length(y)
    if X_cov !== nothing
        Base.require_one_based_indexing(X_cov)
        size(X_cov, 1) == n ||
            throw(DimensionMismatch("Rows of X_cov ($(size(X_cov, 1))) must match length(y) ($n)."))
    end
    p_cov = X_cov === nothing ? 0 : size(X_cov, 2)
    max_ar = isempty(ar_lags) ? 0 : target_lag + maximum(ar_lags)
    max_x = (p_cov == 0 || isempty(x_lags)) ? 0 : maximum(x_lags)
    min_t = 1 + max(max_ar, max_x)
    max_t = n - h

    ts = orig_indices === nothing ? collect(min_t:max_t) : [t for t in orig_indices if min_t <= t <= max_t]
    n_ar = length(ar_lags)
    n_xf = p_cov * length(x_lags)
    nrows = length(ts)
    D = Matrix{Float64}(undef, nrows, n_ar + n_xf)
    yt = Vector{Float64}(undef, nrows)

    @inbounds for (r, t) in enumerate(ts)
        yt[r] = Float64(y[t + h])
        col = 1
        for lag in ar_lags
            D[r, col] = Float64(y[t - target_lag - lag])
            col += 1
        end
        if p_cov > 0
            for lag in x_lags
                for j in 1:p_cov
                    D[r, col] = Float64(X_cov[t - lag, j])
                    col += 1
                end
            end
        end
    end
    return (D, yt, ts)
end

"""
    evaluate_forecasts(y_true::AbstractMatrix, y_pred::AbstractMatrix; tail_quantile=0.9)

Compute aggregate and per-horizon MSE, MAE, RMSE, and descriptive upper-tail MSE
from `(n_windows, n_horizons)` matrices.
"""
function evaluate_forecasts(
    y_true::AbstractMatrix{<:Real},
    y_pred::AbstractMatrix{<:Real};
    tail_quantile::Real=0.9,
)
    size(y_true) == size(y_pred) ||
        throw(DimensionMismatch("y_true ($(size(y_true))) and y_pred ($(size(y_pred))) must have identical dimensions."))
    _, H = size(y_true)
    yt_all = vec(Float64.(y_true))
    yp_all = vec(Float64.(y_pred))
    h_mse = [mse(view(y_true, :, h), view(y_pred, :, h)) for h in 1:H]
    h_mae = [mae(view(y_true, :, h), view(y_pred, :, h)) for h in 1:H]
    return (
        mse = mse(yt_all, yp_all),
        mae = mae(yt_all, yp_all),
        rmse = rmse(yt_all, yp_all),
        tail_mse = tail_mse(yt_all, yp_all; quantile_thresh=tail_quantile),
        horizon_mse = h_mse,
        horizon_mae = h_mae,
    )
end

# -------------------------------------------------------------------------
# Nonlinear Forecaster 1: Additive Hinge-Basis Spline GAM-Ridge
# -------------------------------------------------------------------------
function _expand_hinge_basis(X::AbstractMatrix{<:Real}, knots_per_col::Vector{Vector{Float64}})
    Base.require_one_based_indexing(X)
    n, p = size(X)
    p == length(knots_per_col) ||
        throw(DimensionMismatch("X has $p columns, but GAM-Ridge model expects $(length(knots_per_col))."))
    total_cols = p + sum(length, knots_per_col; init=0)
    B = Matrix{Float64}(undef, n, total_cols)
    col = 1
    @inbounds for j in 1:p
        for i in 1:n
            B[i, col] = Float64(X[i, j])
        end
        col += 1
        for κ in knots_per_col[j]
            for i in 1:n
                v = Float64(X[i, j]) - κ
                B[i, col] = v > 0.0 ? v : 0.0
            end
            col += 1
        end
    end
    return B
end

"""
    fit_gam_ridge(X, y; λ=10.0, knot_probs=[0.25, 0.5, 0.75])

Fit an L2-regularized additive piecewise-linear hinge model (GAM-Ridge).
Columns with `>= 4` unique values are expanded with hinge terms `max(0, x_j - κ)` at
training quantiles (standardized ridge shrinkage on basis terms, not a second-derivative
roughness penalty).
"""
function fit_gam_ridge(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    λ::Real=10.0,
    knot_probs::AbstractVector{<:Real}=[0.25, 0.5, 0.75],
)
    Base.require_one_based_indexing(X, y)
    p = size(X, 2)
    knots_per_col = Vector{Vector{Float64}}(undef, p)
    for j in 1:p
        col = Float64.(view(X, :, j))
        all(isfinite, col) || throw(ArgumentError("Feature matrix X contains non-finite values in column $j."))
        u = unique(col)
        if length(u) <= 3
            knots_per_col[j] = Float64[]
        else
            ks = unique(quantile(col, knot_probs))
            lo, hi = extrema(col)
            knots_per_col[j] = Float64[k for k in ks if lo < k < hi]
        end
    end
    B = _expand_hinge_basis(X, knots_per_col)
    ridge = fit_ridge(B, y; λ=λ)
    return (ridge=ridge, knots=knots_per_col)
end

function predict_gam_ridge(model, X::AbstractMatrix{<:Real})
    B = _expand_hinge_basis(X, model.knots)
    return predict_ridge(model.ridge, B)
end

# -------------------------------------------------------------------------
# Nonlinear Forecaster 2: Pure-Julia Gradient-Boosted Regression Trees (GBM)
# -------------------------------------------------------------------------
struct _RegTreeNode
    feature::Int       # 0 for leaf
    threshold::Float64
    value::Float64
    left::Int          # 0 for leaf
    right::Int         # 0 for leaf
end

function _build_reg_tree!(
    nodes::Vector{_RegTreeNode},
    X::Matrix{Float64},
    r::Vector{Float64},
    cand_splits::Vector{Vector{Float64}},
    idxs::Vector{Int},
    depth::Int,
    max_depth::Int,
    min_leaf::Int,
    col_indices::Vector{Int},
)::Int
    n = length(idxs)
    s_tot = 0.0
    @inbounds for i in idxs
        s_tot += r[i]
    end
    mean_val = s_tot / n
    if depth >= max_depth || n < 2 * min_leaf
        push!(nodes, _RegTreeNode(0, 0.0, mean_val, 0, 0))
        return length(nodes)
    end

    base_gain = (s_tot * s_tot) / n
    best_gain = base_gain + 1e-12
    best_f = 0
    best_thr = 0.0

    @inbounds for f in col_indices
        splits = cand_splits[f]
        isempty(splits) && continue
        for thr in splits
            nl = 0
            sl = 0.0
            for i in idxs
                if X[i, f] <= thr
                    nl += 1
                    sl += r[i]
                end
            end
            nr = n - nl
            if nl >= min_leaf && nr >= min_leaf
                sr = s_tot - sl
                gain = (sl * sl) / nl + (sr * sr) / nr
                if gain > best_gain
                    best_gain = gain
                    best_f = f
                    best_thr = thr
                end
            end
        end
    end

    if best_f == 0
        push!(nodes, _RegTreeNode(0, 0.0, mean_val, 0, 0))
        return length(nodes)
    end

    l_idx = Int[]
    r_idx = Int[]
    sizehint!(l_idx, n)
    sizehint!(r_idx, n)
    @inbounds for i in idxs
        if X[i, best_f] <= best_thr
            push!(l_idx, i)
        else
            push!(r_idx, i)
        end
    end

    my_id = length(nodes) + 1
    push!(nodes, _RegTreeNode(best_f, best_thr, mean_val, 0, 0))
    left_id = _build_reg_tree!(nodes, X, r, cand_splits, l_idx, depth + 1, max_depth, min_leaf, col_indices)
    right_id = _build_reg_tree!(nodes, X, r, cand_splits, r_idx, depth + 1, max_depth, min_leaf, col_indices)
    nodes[my_id] = _RegTreeNode(best_f, best_thr, mean_val, left_id, right_id)
    return my_id
end

function _fit_reg_tree(
    X::Matrix{Float64},
    r::Vector{Float64},
    cand_splits::Vector{Vector{Float64}},
    idxs::Vector{Int},
    max_depth::Int,
    min_leaf::Int,
    col_indices::Vector{Int},
)
    nodes = _RegTreeNode[]
    _build_reg_tree!(nodes, X, r, cand_splits, idxs, 0, max_depth, min_leaf, col_indices)
    return nodes
end

@inline function _predict_tree_row(nodes::Vector{_RegTreeNode}, X::AbstractMatrix{<:Real}, row::Int)
    idx = 1
    @inbounds while true
        nd = nodes[idx]
        if nd.feature == 0
            return nd.value
        end
        idx = Float64(X[row, nd.feature]) <= nd.threshold ? nd.left : nd.right
    end
end

"""
    fit_gbm(X, y; n_trees=120, lr=0.05, max_depth=2, min_leaf=10,
            subsample=0.8, colsample=0.8, n_bins=12, rng=MersenneTwister(42))

Fit a lightweight pure-Julia Gradient-Boosted Regression Tree ensemble (squared-error loss,
greedy quantile-binned splits). Preserves all exact split boundaries for binary and
low-cardinality features (`<= n_bins + 1` unique values).
"""
function fit_gbm(
    X::AbstractMatrix{<:Real},
    y::AbstractVector{<:Real};
    n_trees::Int=120,
    lr::Real=0.05,
    max_depth::Int=2,
    min_leaf::Int=10,
    subsample::Real=0.8,
    colsample::Real=0.8,
    n_bins::Int=12,
    rng::AbstractRNG=MersenneTwister(42),
)
    Base.require_one_based_indexing(X, y)
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("Rows of X ($n) must match length(y) ($(length(y)))."))
    n >= 1 || throw(ArgumentError("X and y must have at least 1 observation."))
    n_trees >= 0 || throw(ArgumentError("n_trees must be >= 0."))
    max_depth >= 0 || throw(ArgumentError("max_depth must be >= 0."))
    min_leaf >= 1 || throw(ArgumentError("min_leaf must be >= 1."))
    n_bins >= 1 || throw(ArgumentError("n_bins must be >= 1."))
    lrf = Float64(lr)
    (isfinite(lrf) && lrf > 0.0) || throw(ArgumentError("Learning rate lr must be finite and > 0."))
    (0.0 < Float64(subsample) <= 1.0) || throw(ArgumentError("subsample must lie in (0, 1]."))
    (0.0 < Float64(colsample) <= 1.0) || throw(ArgumentError("colsample must lie in (0, 1]."))

    Xf = Matrix{Float64}(X)
    yf = Vector{Float64}(y)
    all(isfinite, Xf) || throw(ArgumentError("Feature matrix X contains non-finite values."))
    all(isfinite, yf) || throw(ArgumentError("Target vector y contains non-finite values."))

    f0 = mean(yf)
    pred = fill(f0, n)

    # Precompute valid candidate thresholds (preserving binary & low-cardinality split boundaries!)
    probs = [i / (n_bins + 1) for i in 1:n_bins]
    cand_splits = Vector{Vector{Float64}}(undef, p)
    for j in 1:p
        u = sort!(unique(view(Xf, :, j)))
        if length(u) <= 1
            cand_splits[j] = Float64[]
        elseif length(u) <= n_bins + 1
            cand_splits[j] = Float64[u[k] for k in 1:(length(u) - 1)]
        else
            lo, hi = u[1], u[end]
            cand_splits[j] = unique(Float64[q for q in quantile(view(Xf, :, j), probs) if lo <= q < hi])
        end
    end

    trees = Vector{Vector{_RegTreeNode}}(undef, n_trees)
    n_sub = max(1, min(n, round(Int, Float64(subsample) * n)))
    n_col = p == 0 ? 0 : max(1, min(p, round(Int, Float64(colsample) * p)))
    resid = Vector{Float64}(undef, n)

    for m in 1:n_trees
        @inbounds for i in 1:n
            resid[i] = yf[i] - pred[i]
        end
        rows = n_sub == n ? collect(1:n) : randperm(rng, n)[1:n_sub]
        cols = p == 0 ? Int[] : (n_col == p ? collect(1:p) : randperm(rng, p)[1:n_col])
        nodes = _fit_reg_tree(Xf, resid, cand_splits, rows, max_depth, min_leaf, cols)
        trees[m] = nodes
        @inbounds for i in 1:n
            pred[i] += lrf * _predict_tree_row(nodes, Xf, i)
        end
    end
    return (f0=f0, lr=lrf, trees=trees, n_features=p)
end

function predict_gbm(model, X::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(X)
    n, p = size(X)
    p == model.n_features ||
        throw(DimensionMismatch("X has $p columns, but fitted GBM model expects $(model.n_features)."))
    out = fill(model.f0, n)
    lrf = model.lr
    for nodes in model.trees
        @inbounds for i in 1:n
            out[i] += lrf * _predict_tree_row(nodes, X, i)
        end
    end
    return out
end
