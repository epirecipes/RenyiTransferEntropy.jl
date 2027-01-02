module MakieExt

using Makie
using Printf
using Statistics
using RenyiTransferEntropy

const _OI_BLUE   = "#0072B2"
const _OI_ORANGE = "#E69F00"
const _OI_GREEN  = "#009E73"
const _OI_RED    = "#D55E00"
const _OI_PURPLE = "#CC79A7"
const _OI_GRAY   = "#6E7781"

function RenyiTransferEntropy.plot_q_spectrum(
    results::AbstractVector{TEResult};
    title::AbstractString = "Rényi Transfer Entropy q-Spectrum",
    alpha::Real = 0.05,
    figsize::Tuple{Int, Int} = (680, 420),
)
    isempty(results) && throw(ArgumentError("results vector must be non-empty."))
    qs    = [r.q for r in results]
    raw   = [r.te for r in results]
    eff   = [r.effective_te for r in results]
    smean = [r.surrogate_mean for r in results]
    sstd  = [r.surrogate_std for r in results]
    sig   = [isfinite(r.pvalue) && r.pvalue <= alpha for r in results]

    fig = Makie.Figure(size = figsize, figure_padding = 14)
    ax = Makie.Axis(fig[1, 1];
        title = title,
        xlabel = "Rényi order q",
        ylabel = "Transfer Entropy",
        topspinevisible = false,
        rightspinevisible = false,
    )
    if all(isfinite, smean) && all(isfinite, sstd)
        Makie.band!(ax, qs, smean .- 1.96 .* sstd, smean .+ 1.96 .* sstd;
                    color = (_OI_GRAY, 0.22), label = "Surrogate 95% band")
        Makie.lines!(ax, qs, smean; color = _OI_GRAY, linestyle = :dash, linewidth = 1.5, label = "Surrogate mean")
    end
    Makie.hlines!(ax, [0.0]; color = (:black, 0.4), linestyle = :dot)
    Makie.lines!(ax, qs, raw; color = _OI_ORANGE, linewidth = 2.0, linestyle = :dash, label = "Raw TE")
    Makie.scatterlines!(ax, qs, eff; color = _OI_BLUE, linewidth = 2.6, markersize = 8, label = "Effective TE")
    if any(sig)
        Makie.scatter!(ax, qs[sig], eff[sig]; color = _OI_RED, marker = :star5, markersize = 13,
                       label = @sprintf("p ≤ %.2f", alpha))
    end
    Makie.axislegend(ax; position = :rt, framevisible = false)
    return fig
end

function RenyiTransferEntropy.plot_qh_heatmap(
    prof::QHProfile;
    metric::Symbol = :effective_te,
    alpha::Real = 0.05,
    title::AbstractString = "Rényi TE (q, h) Surface",
    figsize::Tuple{Int, Int} = (680, 420),
)
    Z = if metric === :effective_te
        prof.effective_te
    elseif metric === :te
        prof.te
    elseif metric === :zscore
        prof.zscore
    else
        throw(ArgumentError("metric must be :effective_te, :te, or :zscore (got :$metric)."))
    end

    nq, nh = size(Z)
    fig = Makie.Figure(size = figsize, figure_padding = 14)
    ax = Makie.Axis(fig[1, 1];
        title = title,
        xlabel = "Horizon h",
        ylabel = "Rényi order q",
        xticks = (1:nh, string.(prof.hs)),
        yticks = (1:nq, [@sprintf("%.2g", q) for q in prof.qs]),
    )
    hm = Makie.heatmap!(ax, 1:nh, 1:nq, permutedims(Z); colormap = :viridis)
    for iq in 1:nq, ih in 1:nh
        if isfinite(prof.pvalue[iq, ih]) && prof.pvalue[iq, ih] <= alpha
            Makie.text!(ax, ih, iq; text = "*", align = (:center, :center),
                        color = :white, fontsize = 16, font = :bold)
        end
    end
    Makie.Colorbar(fig[1, 2], hm; label = String(metric))
    return fig
end

function _plot_network_from_matrices(
    names::Vector{String},
    W_raw::Matrix{Float64},
    P_raw::Matrix{Float64};
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    title::AbstractString = "Directed Causal Flow Network",
    figsize::Tuple{Int, Int} = (640, 560),
)
    M = length(names)
    p_adj = adjust === :none ? P_raw : adjust_pvalues(P_raw; method = adjust, ignore_diagonal = true)
    W = zeros(Float64, M, M)
    for i in 1:M, j in 1:M
        i == j && continue
        if isfinite(W_raw[i, j]) && W_raw[i, j] > Float64(min_te) && isfinite(p_adj[i, j]) && p_adj[i, j] <= Float64(alpha)
            W[i, j] = W_raw[i, j]
        end
    end
    out_s = vec(sum(W; dims = 2))
    in_s  = vec(sum(W; dims = 1))
    net_s = out_s .- in_s
    wmax = max(maximum(W), 1e-12)

    angles = [pi / 2 - 2pi * (i - 1) / M for i in 1:M]
    xs = cos.(angles)
    ys = sin.(angles)

    fig = Makie.Figure(size = figsize, figure_padding = 16)
    ax = Makie.Axis(fig[1, 1]; title = title, aspect = Makie.DataAspect())
    Makie.hidedecorations!(ax)
    Makie.hidespines!(ax)
    Makie.xlims!(ax, -1.45, 1.45)
    Makie.ylims!(ax, -1.45, 1.45)

    # Draw directed edges slightly offset if reciprocal edges exist
    for i in 1:M, j in 1:M
        i == j && continue
        w = W[i, j]
        w <= 0.0 && continue
        dx = xs[j] - xs[i]; dy = ys[j] - ys[i]
        dist = hypot(dx, dy)
        dist <= 1e-9 && continue
        ux, uy = dx / dist, dy / dist
        # Slight perpendicular shift if reverse edge also exists
        off = W[j, i] > 0.0 ? 0.045 : 0.0
        px, py = -uy * off, ux * off
        x1 = xs[i] + 0.14 * ux + px
        y1 = ys[i] + 0.14 * uy + py
        x2 = xs[j] - 0.16 * ux + px
        y2 = ys[j] - 0.16 * uy + py
        lw = 1.2 + 3.8 * (w / wmax)
        Makie.lines!(ax, [x1, x2], [y1, y2]; color = (_OI_BLUE, 0.78), linewidth = lw)
        Makie.scatter!(ax, [x2], [y2]; color = _OI_BLUE, marker = :dtriangle, markersize = 8 + 4 * (w / wmax),
                       rotation = atan(uy, ux) + pi / 2)
    end

    cmax = max(maximum(abs, net_s), 1e-9)
    sc = Makie.scatter!(ax, xs, ys; color = net_s, colormap = :RdBu, colorrange = (-cmax, cmax),
                        markersize = 26, strokecolor = :black, strokewidth = 1.5)
    for i in 1:M
        Makie.text!(ax, 1.24 * xs[i], 1.24 * ys[i]; text = names[i],
                    align = (:center, :center), fontsize = 12, font = :bold)
    end
    Makie.Colorbar(fig[1, 2], sc; label = "Net Outflow (Source + / Sink −)")
    return fig
end

function RenyiTransferEntropy.plot_causal_network(
    res::PairwiseTEResult;
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    title::AbstractString = @sprintf("Causal Flow Network (q=%.2g, h=%d)", res.q, res.h),
    figsize::Tuple{Int, Int} = (640, 560),
)
    return _plot_network_from_matrices(res.names, res.effective_te, res.pvalue;
                                       alpha = alpha, adjust = adjust, min_te = min_te,
                                       title = title, figsize = figsize)
end

function RenyiTransferEntropy.plot_causal_network(
    res::MultivariatePointProcessResult;
    alpha::Real = 0.05,
    adjust::Symbol = :bh,
    min_te::Real = 0.0,
    title::AbstractString = "Continuous-Time Hawkes Causal Flow Network",
    figsize::Tuple{Int, Int} = (640, 560),
)
    M = length(res.names)
    P = [i == j ? 1.0 : (isfinite(res.pvalue_surrogate[i, j]) ? res.pvalue_surrogate[i, j] : res.pvalue_lrt[i, j])
         for i in 1:M, j in 1:M]
    return _plot_network_from_matrices(res.names, res.te_rate, P;
                                       alpha = alpha, adjust = adjust, min_te = min_te,
                                       title = title, figsize = figsize)
end

function RenyiTransferEntropy.plot_causal_network(
    res::CausalDiscoveryResult;
    alpha::Real = res.alpha,
    min_te::Real = -Inf,
    show_lags::Bool = true,
    include_contemporaneous::Bool = res.include_contemporaneous,
    title::AbstractString = @sprintf("%s Causal Network (:%s, q=%.2g, L=%d)",
                                     (include_contemporaneous && res.include_contemporaneous) ? "PCMCI+" : "PCMCI",
                                     String(res.method), res.q, res.max_lag),
    figsize::Tuple{Int, Int} = (680, 580),
)
    sel = RenyiTransferEntropy._extract_discovery_edges(
        res; alpha = alpha, min_te = min_te, include_contemporaneous = include_contemporaneous,
    )
    M = length(res.names)
    adj = sel.adjacency
    W_raw = sel.weights
    lags = sel.best_lag

    # Compute display weights safely (cap Inf to finite display ceiling so exact deterministic edges render cleanly!)
    finite_pos = [W_raw[i, j] for i in 1:M, j in 1:M if adj[i, j] && isfinite(W_raw[i, j]) && W_raw[i, j] > 0.0]
    w_cap = isempty(finite_pos) ? 1.0 : maximum(finite_pos)
    W_disp = zeros(Float64, M, M)
    for i in 1:M, j in 1:M
        adj[i, j] || continue
        w = W_raw[i, j]
        W_disp[i, j] = isinf(w) ? w_cap : max(0.0, w)
    end
    out_s = vec(sum(W_disp; dims = 2))
    in_s  = vec(sum(W_disp; dims = 1))
    net_s = out_s .- in_s
    wmax = max(maximum(W_disp), 1e-12)

    angles = [pi / 2 - 2pi * (i - 1) / M for i in 1:M]
    xs = cos.(angles)
    ys = sin.(angles)

    fig = Makie.Figure(size = figsize, figure_padding = 16)
    ax = Makie.Axis(fig[1, 1]; title = title, aspect = Makie.DataAspect())
    Makie.hidedecorations!(ax)
    Makie.hidespines!(ax)
    Makie.xlims!(ax, -1.5, 1.5)
    Makie.ylims!(ax, -1.5, 1.5)

    # Undirected / conflict lag-0 edges (perpendicularly offset if a lagged edge coincides)
    for (pair_list, col) in ((sel.undirected_pairs, _OI_ORANGE), (sel.conflict_pairs, _OI_RED))
        for (i, j) in pair_list
            dx = xs[j] - xs[i]; dy = ys[j] - ys[i]
            dist = hypot(dx, dy)
            dist <= 1e-9 && continue
            ux, uy = dx / dist, dy / dist
            coinc = adj[i, j] || adj[j, i]
            off = coinc ? 0.06 : 0.0
            px, py = -uy * off, ux * off
            Makie.lines!(ax, [xs[i] + px, xs[j] + px], [ys[i] + py, ys[j] + py];
                         color = (col, 0.85), linewidth = 2.2, linestyle = :dash)
        end
    end

    # Directed edges (solid blue for lagged, solid green for oriented lag-0)
    for i in 1:M, j in 1:M
        adj[i, j] || continue
        w = W_disp[i, j]
        dx = xs[j] - xs[i]; dy = ys[j] - ys[i]
        dist = hypot(dx, dy)
        dist <= 1e-9 && continue
        ux, uy = dx / dist, dy / dist
        off = adj[j, i] ? 0.05 : 0.0
        px, py = -uy * off, ux * off
        x1 = xs[i] + 0.14 * ux + px
        y1 = ys[i] + 0.14 * uy + py
        x2 = xs[j] - 0.16 * ux + px
        y2 = ys[j] - 0.16 * uy + py
        lw = 1.4 + 3.6 * (w / wmax)
        ecol = lags[i, j] == 0 ? _OI_GREEN : _OI_BLUE
        Makie.lines!(ax, [x1, x2], [y1, y2]; color = (ecol, 0.84), linewidth = lw)
        Makie.scatter!(ax, [x2], [y2]; color = ecol, marker = :dtriangle,
                       markersize = 8 + 4 * (w / wmax), rotation = atan(uy, ux) + pi / 2)
        if show_lags
            mx = 0.5 * (x1 + x2) - 0.07 * uy
            my = 0.5 * (y1 + y2) + 0.07 * ux
            Makie.text!(ax, mx, my; text = @sprintf("τ=%d", lags[i, j]),
                        align = (:center, :center), fontsize = 10, color = ecol, font = :bold)
        end
    end

    cmax = max(maximum(abs, net_s), 1e-9)
    sc = Makie.scatter!(ax, xs, ys; color = net_s, colormap = :RdBu, colorrange = (-cmax, cmax),
                        markersize = 26, strokecolor = :black, strokewidth = 1.5)
    for i in 1:M
        Makie.text!(ax, 1.26 * xs[i], 1.26 * ys[i]; text = res.names[i],
                    align = (:center, :center), fontsize = 12, font = :bold)
    end
    Makie.Colorbar(fig[1, 2], sc; label = "Net Outflow (Source + / Sink −)")
    return fig
end

function RenyiTransferEntropy.plot_causal_network(
    res::PAGDiscoveryResult;
    show_lags::Bool = true,
    include_contemporaneous::Bool = res.include_contemporaneous,
    title::AbstractString = @sprintf("Arimoto–Rényi PAG (:%s, q=%.2g, L=%d)",
                                     String(res.method), res.q, res.max_lag),
    figsize::Tuple{Int, Int} = (700, 580),
)
    M = length(res.names)
    angles = [pi / 2 - 2pi * (i - 1) / M for i in 1:M]
    xs = cos.(angles)
    ys = sin.(angles)

    fig = Makie.Figure(size = figsize, figure_padding = 16)
    ax = Makie.Axis(fig[1, 1]; title = title, aspect = Makie.DataAspect())
    Makie.hidedecorations!(ax)
    Makie.hidespines!(ax)
    Makie.xlims!(ax, -1.52, 1.52)
    Makie.ylims!(ax, -1.52, 1.52)

    function _draw_pag_edge!(x1, y1, x2, y2, ms::Symbol, mt::Symbol, col, lw, ls, lbl_str)
        dx = x2 - x1; dy = y2 - y1
        dist = hypot(dx, dy)
        dist <= 1e-9 && return
        ux, uy = dx / dist, dy / dist
        ax1 = x1 + 0.16 * ux; ay1 = y1 + 0.16 * uy
        ax2 = x2 - 0.16 * ux; ay2 = y2 - 0.16 * uy
        Makie.lines!(ax, [ax1, ax2], [ay1, ay2]; color = (col, 0.88), linewidth = lw, linestyle = ls)
        # Endpoint markers (including explicit :xcross for :conflict endpoints!)
        if mt === :arrow
            Makie.scatter!(ax, [ax2], [ay2]; color = col, marker = :dtriangle,
                           markersize = 10, rotation = atan(uy, ux) + pi / 2)
        elseif mt === :circle
            Makie.scatter!(ax, [ax2], [ay2]; color = :white, strokecolor = col,
                           strokewidth = 1.8, marker = :circle, markersize = 8)
        elseif mt === :conflict
            Makie.scatter!(ax, [ax2], [ay2]; color = _OI_RED, marker = :xcross, markersize = 10)
        end
        if ms === :arrow
            Makie.scatter!(ax, [ax1], [ay1]; color = col, marker = :dtriangle,
                           markersize = 10, rotation = atan(-uy, -ux) + pi / 2)
        elseif ms === :circle
            Makie.scatter!(ax, [ax1], [ay1]; color = :white, strokecolor = col,
                           strokewidth = 1.8, marker = :circle, markersize = 8)
        elseif ms === :conflict
            Makie.scatter!(ax, [ax1], [ay1]; color = _OI_RED, marker = :xcross, markersize = 10)
        end
        if show_lags && !isempty(lbl_str)
            mx = 0.5 * (ax1 + ax2) - 0.08 * uy
            my = 0.5 * (ay1 + ay2) + 0.08 * ux
            Makie.text!(ax, mx, my; text = lbl_str, align = (:center, :center),
                        fontsize = 9.5, color = col, font = :bold)
        end
    end

    # Draw lagged PAG edges (i, lag) -> j
    for i in 1:M, j in 1:M
        i == j && continue
        # Pick strongest significant lag (prioritizing definite --> over uncertain, preserving +Inf!)
        chosen = -1; best_prio = -1; best_w = -Inf
        for lag in 1:res.max_lag
            ms = res.lag_src_mark[i, j, lag]; mt = res.lag_tgt_mark[i, j, lag]
            (ms === :none || mt === :none) && continue
            w = res.te_debiased[i, j, lag]
            RenyiTransferEntropy._valid_te(w) || continue
            prio = (ms === :tail && mt === :arrow) ? 2 : ((ms === :arrow && mt === :arrow) ? 1 : 0)
            if chosen < 0 || prio > best_prio || (prio == best_prio && w > best_w)
                chosen = lag; best_prio = prio; best_w = w
            end
        end
        chosen < 0 && continue
        ms = res.lag_src_mark[i, j, chosen]; mt = res.lag_tgt_mark[i, j, chosen]
        has_rev = any(l -> res.lag_src_mark[j, i, l] !== :none, 1:res.max_lag)
        dx = xs[j] - xs[i]; dy = ys[j] - ys[i]; d = hypot(dx, dy)
        off = has_rev ? 0.055 : 0.0
        px = -dy / d * off; py = dx / d * off
        col = (ms === :arrow && mt === :arrow) ? _OI_PURPLE :
              (ms === :tail && mt === :arrow) ? _OI_BLUE :
              (ms === :conflict || mt === :conflict) ? _OI_RED : _OI_ORANGE
        ls = (ms === :arrow && mt === :arrow) ? :dash : :solid
        _draw_pag_edge!(xs[i] + px, ys[i] + py, xs[j] + px, ys[j] + py, ms, mt, col, 2.4, ls, "τ=$chosen")
    end

    # Draw contemporaneous lag-0 PAG edges
    if include_contemporaneous && res.include_contemporaneous
        for i in 1:M, j in (i + 1):M
            m_i = res.contemp_mark[j, i]
            m_j = res.contemp_mark[i, j]
            (m_i === :none || m_j === :none) && continue
            coinc = any(l -> res.lag_src_mark[i, j, l] !== :none || res.lag_src_mark[j, i, l] !== :none, 1:res.max_lag)
            dx = xs[j] - xs[i]; dy = ys[j] - ys[i]; d = hypot(dx, dy)
            off = coinc ? 0.075 : 0.0
            px = -dy / d * off; py = dx / d * off
            col = (m_i === :arrow && m_j === :arrow) ? _OI_PURPLE :
                  ((m_i === :tail && m_j === :arrow) || (m_j === :tail && m_i === :arrow)) ? _OI_GREEN :
                  (m_i === :conflict || m_j === :conflict) ? _OI_RED : _OI_ORANGE
            ls = (m_i === :arrow && m_j === :arrow) || (m_i === :circle && m_j === :circle) ? :dash : :solid
            _draw_pag_edge!(xs[i] + px, ys[i] + py, xs[j] + px, ys[j] + py, m_i, m_j, col, 2.5, ls, "τ=0")
        end
    end

    # Nodes colored by net definite ancestral outflow (respecting include_contemporaneous!)
    def_adj = falses(M, M)
    for i in 1:M, j in 1:M
        i == j && continue
        has_lag_def = any(l -> res.lag_src_mark[i, j, l] === :tail && res.lag_tgt_mark[i, j, l] === :arrow, 1:res.max_lag)
        has_c0_def = include_contemporaneous && res.include_contemporaneous &&
                     res.contemp_mark[j, i] === :tail && res.contemp_mark[i, j] === :arrow
        def_adj[i, j] = has_lag_def || has_c0_def
    end
    def_out = [count(def_adj[i, :]) - count(def_adj[:, i]) for i in 1:M]
    cmax = max(maximum(abs, def_out), 1)
    Makie.scatter!(ax, xs, ys; color = Float64.(def_out), colormap = :RdBu, colorrange = (-Float64(cmax), Float64(cmax)),
                   markersize = 26, strokecolor = :black, strokewidth = 1.5)
    for i in 1:M
        Makie.text!(ax, 1.28 * xs[i], 1.28 * ys[i]; text = res.names[i],
                    align = (:center, :center), fontsize = 12, font = :bold)
    end
    # Complete legend for PAG mark semantics
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_BLUE, linewidth = 2.4, label = "Lagged ancestral (-->)")
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_GREEN, linewidth = 2.4, label = "Lag-0 ancestral (-->)")
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_PURPLE, linewidth = 2.4, linestyle = :dash, label = "Bidirected / latent (<->)")
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_ORANGE, linewidth = 2.2, label = "Uncertain (o-> / o-o)")
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_RED, linewidth = 2.2, label = "Conflict (x)")
    Makie.Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

function RenyiTransferEntropy.plot_mnar_breakdown(
    res::ManskiMissingnessResult;
    title::AbstractString = @sprintf("Manski–Arimoto MNAR Bounds (q=%.2g, h=%d)", res.q, res.h),
    figsize::Tuple{Int, Int} = (680, 420),
)
    fig = Makie.Figure(size = figsize, figure_padding = 14)
    ax = Makie.Axis(fig[1, 1];
        title = title,
        xlabel = "Missingness fraction δ",
        ylabel = "Transfer Entropy (bits)",
        topspinevisible = false,
        rightspinevisible = false,
    )
    Makie.band!(ax, res.delta_grid, res.lower_bounds, res.upper_bounds;
                color = (_OI_BLUE, 0.22), label = "Credal MNAR envelope [LB, UB]")
    Makie.lines!(ax, res.delta_grid, res.lower_bounds; color = _OI_BLUE, linewidth = 2.4, label = "Sharp lower bound")
    Makie.lines!(ax, res.delta_grid, res.upper_bounds; color = _OI_ORANGE, linewidth = 2.0, linestyle = :dash, label = "Upper bound")
    Makie.hlines!(ax, [res.te_obs]; color = _OI_GRAY, linestyle = :dot, linewidth = 1.6, label = "Observed T_obs")
    if isfinite(res.delta_obs)
        Makie.vlines!(ax, [res.delta_obs]; color = _OI_GREEN, linewidth = 2.0,
                      label = @sprintf("Observed δ = %.1f%%", 100 * res.delta_obs))
    end
    if isfinite(res.delta_star)
        Makie.vlines!(ax, [res.delta_star]; color = _OI_RED, linewidth = 2.2, linestyle = :dash,
                      label = @sprintf("Exact δ* = %.1f%%", 100 * res.delta_star))
    end
    if isfinite(res.delta_sibson)
        Makie.vlines!(ax, [res.delta_sibson]; color = _OI_PURPLE, linewidth = 1.8, linestyle = :dot,
                      label = @sprintf("Sibson δ = %.1f%%", 100 * res.delta_sibson))
    end
    Makie.Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

function RenyiTransferEntropy.plot_point_process_intensity(
    tx::AbstractVector{<:Real},
    ty::AbstractVector{<:Real},
    res::PointProcessTEResult;
    t_start::Union{Nothing, Real} = nothing,
    t_end::Union{Nothing, Real} = nothing,
    n_grid::Int = 400,
    title::AbstractString = "Continuous-Time Hawkes Conditional Intensity",
    figsize::Tuple{Int, Int} = (760, 480),
)
    tx_s = sort(Float64.(tx))
    ty_s = sort(Float64.(ty))
    t0 = t_start === nothing ? min(tx_s[1], ty_s[1]) : Float64(t_start)
    t1 = t_end === nothing ? max(tx_s[end], ty_s[end]) : Float64(t_end)
    grid = collect(range(t0, t1; length = max(50, n_grid)))

    b = res.beta
    function _eval_kernel_on_grid(ts::Vector{Float64}, gr::Vector{Float64}, t0::Float64, b::Float64)
        out = Vector{Float64}(undef, length(gr))
        acc = 0.0
        idx = 1
        while idx <= length(ts) && ts[idx] < t0
            acc += b * exp(-b * (t0 - ts[idx]))
            idx += 1
        end
        tp = t0
        @inbounds for (k, tg) in enumerate(gr)
            while idx <= length(ts) && ts[idx] < tg
                ti = ts[idx]
                acc = exp(-b * (ti - tp)) * acc + b
                tp = ti
                idx += 1
            end
            acc *= exp(-b * (tg - tp))
            tp = tg
            out[k] = acc
        end
        return out
    end
    rx_g = _eval_kernel_on_grid(tx_s, grid, t0, b)
    ry_g = _eval_kernel_on_grid(ty_s, grid, t0, b)
    lam_self = res.mu_full .+ res.branching_yy .* ry_g
    lam_full = lam_self .+ res.branching_yx .* rx_g

    fig = Makie.Figure(size = figsize, figure_padding = 14)
    ax1 = Makie.Axis(fig[1, 1];
        title = title,
        ylabel = "Intensity λ(t)",
        topspinevisible = false,
        rightspinevisible = false,
    )
    Makie.lines!(ax1, grid, lam_full; color = _OI_BLUE, linewidth = 2.0, label = "Full λ(t | Y, X)")
    Makie.lines!(ax1, grid, lam_self; color = _OI_ORANGE, linestyle = :dash, linewidth = 1.8, label = "Baseline + Self λ(t | Y)")
    Makie.axislegend(ax1; position = :rt, framevisible = false)

    ax2 = Makie.Axis(fig[2, 1];
        xlabel = "Time t",
        ylabel = "Events",
        yticks = ([0.0, 1.0], ["Target Y", "Source X"]),
        topspinevisible = false,
        rightspinevisible = false,
    )
    tx_in = filter(t -> t0 <= t <= t1, tx_s)
    ty_in = filter(t -> t0 <= t <= t1, ty_s)
    Makie.scatter!(ax2, tx_in, ones(length(tx_in)); color = _OI_GREEN, marker = :vline, markersize = 14)
    Makie.scatter!(ax2, ty_in, zeros(length(ty_in)); color = _OI_RED, marker = :vline, markersize = 14)
    Makie.ylims!(ax2, -0.5, 1.5)
    Makie.linkxaxes!(ax1, ax2)
    Makie.rowsize!(fig.layout, 1, Makie.Relative(0.72))
    return fig
end

function _te_base_units(base::Float64)::String
    abs(base - 2.0) < 1e-9 && return "bits"
    abs(base - MathConstants.e) < 1e-9 && return "nats"
    abs(base - 10.0) < 1e-9 && return "dits"
    return "log_$(round(base; digits = 2)) units"
end

function RenyiTransferEntropy.plot_pag_effect_bounds(
    results::AbstractVector{PAGEffectBoundsResult};
    metric::Symbol = :beta,
    title::AbstractString = metric === :te ? "PAG Adjusted Arimoto–Rényi TE Bounds" : "PAG Interventional Causal Effect Bounds (LV-IDA / GAC)",
    figsize::Tuple{Int, Int} = (780, max(280, 95 + 48 * length(results))),
)
    isempty(results) && throw(ArgumentError("results must be non-empty."))
    (metric === :beta || metric === :te) || throw(ArgumentError("metric must be :beta or :te (got :$metric)."))
    base0 = results[1].base
    std0 = results[1].standardize
    if metric === :te && any(r -> abs(r.base - base0) > 1e-9, results)
        throw(ArgumentError("Cannot combine PAGEffectBoundsResult objects with different logarithm bases in a single TE plot."))
    end
    if metric === :beta && any(r -> r.standardize != std0, results)
        throw(ArgumentError("Cannot combine standardized and unstandardized PAGEffectBoundsResult objects in a single slope plot."))
    end

    n = length(results)
    labels = ["$(r.source_name) → $(r.target_name)" for r in results]
    ys = collect(Float64, n:-1:1)
    unit_str = _te_base_units(base0)
    beta_lbl = std0 ? "Standardized total causal slope β (HAC 95% CI / LV-IDA interval)" :
                      "Total causal slope β (HAC 95% CI / LV-IDA interval)"

    fig = Makie.Figure(size = figsize, figure_padding = 16)
    ax = Makie.Axis(
        fig[1, 1];
        title = title,
        xlabel = metric === :te ? "GAC-adjusted Arimoto–Rényi TE ($unit_str)" : beta_lbl,
        yticks = (ys, labels),
        topspinevisible = false,
        rightspinevisible = false,
    )
    metric === :beta && Makie.vlines!(ax, [0.0]; color = :gray60, linestyle = :dot, linewidth = 1.3)

    # Determine sensible x-range across finite estimates for annotating non-finite/unidentified pairs
    finite_vals = Float64[]
    for r in results
        if metric === :beta
            for v in (r.beta_bounds[1], r.beta_bounds[2], r.ci_lower, r.ci_upper, r.beta_hat)
                isfinite(v) && push!(finite_vals, v)
            end
        else
            for v in (r.te_bounds[1], r.te_bounds[2])
                isfinite(v) && push!(finite_vals, v)
            end
        end
    end
    x_mid = isempty(finite_vals) ? 0.0 : 0.5 * (minimum(finite_vals) + maximum(finite_vals))

    status_labels = Dict(
        :unidentified_latent => "unidentified (latent)",
        :boundary_unresolved => "boundary unresolved",
        :enumeration_incomplete => "enumeration incomplete",
        :estimation_failed => "estimation failed",
        :incomplete_pag => "incomplete PAG (R4)",
        :untested => "untested pairs",
        :no_valid_mag => "no valid MAG",
        :conflicted => "conflicted",
        :search_incomplete => "search incomplete",
    )

    for (idx, r) in enumerate(results)
        y = ys[idx]
        if r.status === :identifiably_zero
            Makie.scatter!(ax, [0.0], [y]; color = _OI_GRAY, marker = :diamond, markersize = 10)
        elseif r.status === :point_identified
            if metric === :beta
                if isfinite(r.beta_hat)
                    if isfinite(r.ci_lower) && isfinite(r.ci_upper)
                        Makie.rangebars!(ax, [y], [r.ci_lower], [r.ci_upper];
                                         direction = :x, color = _OI_BLUE, linewidth = 2.6, whiskerwidth = 8)
                    end
                    Makie.scatter!(ax, [r.beta_hat], [y]; color = _OI_BLUE, markersize = 11)
                else
                    Makie.scatter!(ax, [x_mid], [y]; color = _OI_PURPLE, marker = :xcross, markersize = 10)
                    Makie.text!(ax, x_mid, y; text = "  non-finite estimate", align = (:left, :center),
                                fontsize = 10.0, font = :italic, color = _OI_PURPLE)
                end
            else
                if isfinite(r.te_bounds[1])
                    Makie.scatter!(ax, [r.te_bounds[1]], [y]; color = _OI_BLUE, markersize = 11)
                else
                    lbl_nf = isinf(r.te_bounds[1]) ? "  +∞ (deterministic)" : "  non-finite TE"
                    Makie.scatter!(ax, [x_mid], [y]; color = _OI_PURPLE, marker = :xcross, markersize = 10)
                    Makie.text!(ax, x_mid, y; text = lbl_nf, align = (:left, :center),
                                fontsize = 10.0, font = :italic, color = _OI_PURPLE)
                end
            end
        elseif r.status === :partially_identified
            lo, hi = metric === :beta ? r.beta_bounds : r.te_bounds
            if isfinite(lo) && isfinite(hi)
                Makie.rangebars!(ax, [y], [lo], [hi];
                                 direction = :x, color = _OI_ORANGE, linewidth = 4.0, whiskerwidth = 10)
                Makie.scatter!(ax, [lo, hi], [y, y]; color = _OI_ORANGE, markersize = 8)
            else
                Makie.scatter!(ax, [x_mid], [y]; color = _OI_PURPLE, marker = :xcross, markersize = 10)
                Makie.text!(ax, x_mid, y; text = "  non-finite bounds", align = (:left, :center),
                            fontsize = 10.0, font = :italic, color = _OI_PURPLE)
            end
        else
            lbl_s = get(status_labels, r.status, String(r.status))
            Makie.scatter!(ax, [x_mid], [y]; color = _OI_PURPLE, marker = :xcross, markersize = 9)
            Makie.text!(ax, x_mid, y; text = "  " * lbl_s, align = (:left, :center),
                        fontsize = 10.0, font = :italic, color = _OI_PURPLE)
        end
    end

    Makie.scatter!(ax, [NaN], [NaN]; color = _OI_BLUE, markersize = 10, label = "Point-identified (GAC)")
    Makie.lines!(ax, [NaN], [NaN]; color = _OI_ORANGE, linewidth = 3.5, label = "Partially identified (LV-IDA)")
    Makie.scatter!(ax, [NaN], [NaN]; color = _OI_GRAY, marker = :diamond, markersize = 9, label = "Identifiably zero")
    Makie.scatter!(ax, [NaN], [NaN]; color = _OI_PURPLE, marker = :xcross, markersize = 9, label = "Unidentified / failed")
    Makie.Legend(fig[1, 2], ax; framevisible = false)
    return fig
end

RenyiTransferEntropy.plot_pag_effect_bounds(r::PAGEffectBoundsResult; kwargs...) =
    RenyiTransferEntropy.plot_pag_effect_bounds([r]; kwargs...)

end # module MakieExt
