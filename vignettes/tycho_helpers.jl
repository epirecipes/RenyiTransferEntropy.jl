# Shared utilities for the Project Tycho Level 2 vignettes (08–12).
# Provides gap-preserving panel loaders, exact rank/FDR statistics,
# Graphs.jl directed network constructors & centrality diagnostics,
# strictly nested two-stage spatial forecasting, and publication-grade
# CairoMakie plotting helpers (including US geographic Graphs.SimpleDiGraph maps).

using Dates
using Printf
using Random
using Statistics
using LinearAlgebra
using Graphs
using Colors
using CairoMakie
using RenyiTransferEntropy

const TYCHO_P_YR = 365.25 / 7.0
const TYCHO_DATA_DIR = joinpath(@__DIR__, "data")

# Cohesive colorblind-safe palette
const PAL = (
    navy      = colorant"#1B3B6F",
    teal      = colorant"#00897B",
    coral     = colorant"#D95F02",
    purple    = colorant"#6A3D9A",
    gold      = colorant"#E6AB02",
    slate     = colorant"#4A5568",
    sky       = colorant"#3182CE",
    crimson   = colorant"#C53030",
    muted     = colorant"#A0AEC0",
    land      = colorant"#F1F5F9",
    coast     = colorant"#94A3B8",
)

function set_tycho_theme!()
    CairoMakie.activate!(type = "png", px_per_unit = 2.0)
    set_theme!(Theme(
        fontsize = 11.5,
        figure_padding = 12,
        backgroundcolor = :white,
        Axis = (
            topspinevisible = false,
            rightspinevisible = false,
            spinewidth = 0.9,
            xgridcolor = (:gray, 0.16),
            ygridcolor = (:gray, 0.16),
            xgridstyle = :dash,
            ygridstyle = :dash,
            titlesize = 12.5,
            titlefont = :bold,
            xlabelsize = 11,
            ylabelsize = 11,
            xticklabelsize = 9.5,
            yticklabelsize = 9.5,
        ),
        Legend = (
            framevisible = false,
            labelsize = 9.5,
            titlesize = 10,
            padding = (4, 4, 4, 4),
            rowgap = 2,
        ),
    ))
end

# Simplified contiguous US coastline polygon (lon, lat) for crisp map backdrops
const US_COAST_LON = Float64[
    -124.7, -124.2, -124.5, -123.8, -122.4, -120.6, -118.5, -117.1,
    -114.7, -111.1, -108.2, -106.5, -104.0, -102.0, -99.5, -97.2,
    -97.1, -95.2, -93.8, -90.0, -89.2, -87.5, -85.0, -83.0, -82.5,
    -81.8, -80.4, -80.1, -80.5, -81.4, -80.9, -78.8, -76.5, -75.5,
    -76.0, -75.0, -74.0, -72.0, -70.0, -70.8, -69.5, -67.0,
    -67.8, -69.2, -71.0, -72.5, -74.8, -76.2, -78.9, -82.5,
    -82.8, -84.6, -86.2, -87.6, -87.8, -87.0, -88.2, -90.0,
    -92.1, -95.1, -97.2, -104.0, -111.0, -117.0, -122.8, -124.7,
]
const US_COAST_LAT = Float64[
    48.4, 46.2, 42.8, 40.0, 37.8, 34.5, 33.9, 32.5,
    32.7, 31.3, 31.3, 31.8, 29.5, 29.8, 27.8, 25.9,
    27.8, 29.0, 29.7, 29.1, 30.2, 30.3, 29.7, 29.1, 27.5,
    25.2, 25.2, 26.8, 28.5, 30.7, 32.1, 33.8, 34.7, 35.8,
    37.0, 38.5, 40.5, 41.2, 41.8, 42.8, 43.9, 44.9,
    47.3, 47.4, 45.0, 45.0, 45.0, 44.2, 43.3, 42.0,
    43.0, 45.8, 45.8, 42.0, 43.5, 45.5, 46.8, 48.0,
    46.8, 49.0, 49.0, 49.0, 49.0, 49.0, 49.0, 48.4,
]

# -------------------------------------------------------------------------
# CSV & Statistical Helpers
# -------------------------------------------------------------------------
function parse_csv_line(line::AbstractString)
    fields = String[]; buf = IOBuffer(); in_quotes = false
    for c in line
        if c == '"'
            in_quotes = !in_quotes
        elseif c == ',' && !in_quotes
            push!(fields, String(take!(buf)))
        else
            write(buf, c)
        end
    end
    push!(fields, String(take!(buf)))
    return fields
end

function haversine_km(lon1::Real, lat1::Real, lon2::Real, lat2::Real)
    R = 6371.0
    dlat = deg2rad(lat2 - lat1); dlon = deg2rad(lon2 - lon1)
    a = sin(dlat / 2)^2 + cos(deg2rad(lat1)) * cos(deg2rad(lat2)) * sin(dlon / 2)^2
    return 2R * asin(min(1.0, sqrt(a)))
end

function average_ranks(v::AbstractVector{Float64})
    m = length(v)
    ord = sortperm(v)
    r = Vector{Float64}(undef, m)
    i = 1
    while i <= m
        j = i
        while j < m && v[ord[j + 1]] == v[ord[i]]
            j += 1
        end
        avg = 0.5 * (i + j)
        for k in i:j
            r[ord[k]] = avg
        end
        i = j + 1
    end
    return r
end

function spearman_r(a::AbstractVector{<:Real}, b::AbstractVector{<:Real})
    idx = [i for i in eachindex(a) if isfinite(a[i]) && isfinite(b[i])]
    length(idx) < 4 && return NaN
    return cor(average_ranks(Float64.(a[idx])), average_ranks(Float64.(b[idx])))
end

bh_fdr(pvals::AbstractVector{<:Real}) = adjust_pvalues(pvals; method = :bh)
bh_fdr_matrix(P::AbstractMatrix{<:Real}) = adjust_pvalues(P; method = :bh, ignore_diagonal = true)

function read_ref_csv(path::AbstractString)
    lines = filter(!isempty, readlines(path))
    hdr = String.(split(lines[1], ','))
    cols = Dict(h => String[] for h in hdr)
    for line in lines[2:end]
        for (h, v) in zip(hdr, split(line, ','))
            push!(cols[h], String(v))
        end
    end
    return cols, length(lines) - 1
end

ulp_unit(a::Real, b::Real) = abs(Float64(a) - Float64(b)) / eps(max(1.0, abs(Float64(b))))

function load_uk_measles_panel()
    cities = String[]; is_hub = Bool[]; lons = Float64[]; lats = Float64[]
    pop_le1955 = Float64[]; pop_le1958 = Float64[]; pops_full = Float64[]
    open(joinpath(TYCHO_DATA_DIR, "uk_measles_16city_meta.csv")) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(cities, f[1])
            push!(is_hub, parse(Int, f[2]) == 1)
            push!(lons, parse(Float64, f[3]))
            push!(lats, parse(Float64, f[4]))
            push!(pop_le1955, parse(Float64, f[5]))
            push!(pop_le1958, parse(Float64, f[6]))
            push!(pops_full,  parse(Float64, f[7]))
        end
    end
    M = length(cities)
    dates = Date[]; panel_agg = Float64[]; rows_Y = Vector{Float64}[]
    open(joinpath(TYCHO_DATA_DIR, "uk_measles_16city.csv")) do io
        hdr = parse_csv_line(readline(io))
        @assert hdr[3:end] == cities "Header city order mismatch"
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(dates, Date(f[1]))
            push!(panel_agg, parse(Float64, f[2]))
            push!(rows_Y, [parse(Float64, f[2 + j]) for j in 1:M])
        end
    end
    T = length(dates)
    @assert all(dates[t] - dates[t - 1] == Day(7) for t in 2:T) "Expected exact 7-day spacing"
    Y = [rows_Y[t][j] for t in 1:T, j in 1:M]
    @assert all(isfinite, Y) && all(isfinite, panel_agg)
    D_km = [i == j ? 0.0 : haversine_km(lons[i], lats[i], lons[j], lats[j]) for i in 1:M, j in 1:M]
    cal_phase4 = [clamp(floor(Int, (dayofyear(dt) - 1) / (366.0 / 4.0)) + 1, 1, 4) for dt in dates]
    return (
        cities = cities, is_hub = is_hub, lons = lons, lats = lats,
        pop_le1955 = pop_le1955, pop_le1958 = pop_le1958, pops_full = pops_full,
        dates = dates, panel_agg = panel_agg, Y = Y, L = log1p.(Y),
        D_km = D_km, cal_phase4 = cal_phase4,
    )
end

function load_bdbv_panel()
    codes = String[]; names = String[]; parents = String[]
    open(joinpath(TYCHO_DATA_DIR, "bdbv_top12_meta.csv")) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(codes, f[1]); push!(names, f[2]); push!(parents, f[3])
        end
    end
    M = length(codes)
    days = Date[]; nat_daily = Float64[]; rows_Y = Vector{Float64}[]
    open(joinpath(TYCHO_DATA_DIR, "bdbv_top12_daily.csv")) do io
        hdr = parse_csv_line(readline(io))
        @assert hdr[3:end] == codes "Header health-zone order mismatch"
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(days, Date(f[1]))
            push!(nat_daily, parse(Float64, f[2]))
            push!(rows_Y, [parse(Float64, f[2 + j]) for j in 1:M])
        end
    end
    T = length(days)
    Y = [rows_Y[t][j] for t in 1:T, j in 1:M]
    return (codes = codes, names = names, parents = parents, days = days,
            nat_daily = nat_daily, Y = Y, L = log1p.(Y))
end

function seasonal_r2(v::AbstractVector{Float64})
    idx = findall(isfinite, v)
    length(idx) < 20 && return NaN
    y = v[idx]
    tot = sum((y .- mean(y)).^2)
    tot <= 1e-12 && return 0.0
    res = seasonal_anomaly(v; period = TYCHO_P_YR, harmonics = 2)
    return clamp(1.0 - sum(res[idx].^2) / tot, 0.0, 1.0)
end

function short_unit_label(u::AbstractString)
    if occursin("_", u)
        city, st = split(u, "_"; limit = 2)
        words = split(city, " ")
        c_title = join([uppercase(w[1:1]) * lowercase(w[2:end]) for w in words], " ")
        # Shorten a few long city names for crisp map typography
        c_title = replace(c_title,
            "Philadelphia" => "Phila",
            "San Francisco" => "SF",
            "Los Angeles" => "LA",
            "New Orleans" => "NOLA",
            "Minneapolis" => "Mpls",
            "Indianapolis" => "Indy",
            "Washington" => "DC",
            "Pittsburgh" => "Pitt",
            "Cincinnati" => "Cincy",
            "Kansas City" => "KC",
            "Milwaukee" => "Milw",
            "Baltimore" => "Balt",
            "Cleveland" => "Cleve",
            "New York" => "NYC",
            "St Louis" => "StL",
            "Detroit" => "Det",
            "Chicago" => "Chi",
            "Houston" => "Hou",
            "Atlanta" => "Atl",
            "Seattle" => "Sea",
            "Boston" => "Bos",
            "Denver" => "Den",
            "Dallas" => "Dal",
            "Dayton" => "Day",
            "Buffalo" => "Buf",
            "Newark" => "Nwk",
            "Syracuse" => "Syr",
            "Springfield" => "Spfld",
            "Providence" => "Prov",
            "Wichita" => "Wich",
            "Rochester" => "Roch",
            "Worcester" => "Worc",
            "Grand Rapids" => "GR",
            "Nashville" => "Nash",
        )
        return c_title
    end
    return String(u)
end

function load_tycho_spatial_panel(slug::AbstractString)
    units = String[]; lons = Float64[]; lats = Float64[]
    comps = Float64[]; tots = Float64[]; zfrs = Float64[]
    open(joinpath(TYCHO_DATA_DIR, "$(slug)_meta.csv")) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(units, f[1])
            push!(lons, parse(Float64, f[2]))
            push!(lats, parse(Float64, f[3]))
            push!(comps, parse(Float64, f[4]))
            push!(tots, parse(Float64, f[5]))
            push!(zfrs, parse(Float64, f[6]))
        end
    end
    M = length(units)
    dates = Date[]; agg = Float64[]; rows = Vector{Float64}[]
    open(joinpath(TYCHO_DATA_DIR, "$(slug)_weekly.csv")) do io
        readline(io)
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(dates, Date(f[1]))
            push!(agg, isempty(f[2]) ? NaN : parse(Float64, f[2]))
            push!(rows, [isempty(f[2 + j]) ? NaN : parse(Float64, f[2 + j]) for j in 1:M])
        end
    end
    T = length(dates)
    Y = [rows[t][j] for t in 1:T, j in 1:M]
    L = [isfinite(Y[t, j]) ? log1p(Y[t, j]) : NaN for t in 1:T, j in 1:M]
    D_km = [i == j ? 0.0 : haversine_km(lons[i], lats[i], lons[j], lats[j]) for i in 1:M, j in 1:M]
    cal_phase4 = [clamp(floor(Int, (dayofyear(dt) - 1) / (366.0 / 4.0)) + 1, 1, 4) for dt in dates]
    return (
        slug = String(slug), units = units, short_labels = short_unit_label.(units),
        lons = lons, lats = lats, comps = comps, tots = tots, zfrs = zfrs,
        dates = dates, agg = agg, Y = Y, L = L, D_km = D_km, cal_phase4 = cal_phase4,
    )
end

function load_tycho_multipathogen_panel()
    hdr = String[]; dates = Date[]; rows = Vector{Float64}[]
    open(joinpath(TYCHO_DATA_DIR, "multipathogen_cities_weekly.csv")) do io
        append!(hdr, parse_csv_line(readline(io)))
        for line in eachline(io)
            isempty(line) && continue
            f = parse_csv_line(line)
            push!(dates, Date(f[1]))
            push!(rows, [isempty(f[1 + c]) ? NaN : parse(Float64, f[1 + c]) for c in 1:(length(hdr) - 1)])
        end
    end
    T = length(dates); C = length(hdr) - 1
    M_mat = [rows[t][c] for t in 1:T, c in 1:C]
    cities = unique([String(split(col, "|")[1]) for col in hdr[2:end]])
    diseases = ["MEASLES", "SCARLET FEVER", "WHOOPING COUGH [PERTUSSIS]", "DIPHTHERIA"]
    dis_short = ["Measles", "Scarlet", "Pertussis", "Diphtheria"]
    col_lookup = Dict(hdr[1 + c] => c for c in 1:C)
    cal_phase4 = [clamp(floor(Int, (dayofyear(dt) - 1) / (366.0 / 4.0)) + 1, 1, 4) for dt in dates]
    return (dates = dates, Y = M_mat, cities = cities, short_cities = short_unit_label.(cities),
            diseases = diseases, dis_short = dis_short, col_lookup = col_lookup, cal_phase4 = cal_phase4)
end

# -------------------------------------------------------------------------
# Graphs.jl Directed Predictive Network Builder & Diagnostics
# -------------------------------------------------------------------------
"""
    build_te_digraph(E, P; fdr_alpha=0.05, top_k=30, require_fdr=false)

Constructs a `Graphs.SimpleDiGraph` from an effective-TE matrix `E` and p-value matrix `P`.
Includes the top `top_k` positive-eTE directed edges (optionally restricted to BH-FDR <= `fdr_alpha`).
Returns the `SimpleDiGraph`, edge weights dict, BH-FDR matrix, net outflow vector,
PageRank vector, betweenness centrality, and out/in degrees.
"""
function build_te_digraph(
    E::AbstractMatrix{Float64},
    P::AbstractMatrix{Float64};
    fdr_alpha::Float64 = 0.05,
    top_k::Int = 28,
    require_fdr::Bool = false,
)
    M = size(E, 1)
    Q = bh_fdr_matrix(P)
    cands = Tuple{Int, Int, Float64}[]
    for i in 1:M, j in 1:M
        i == j && continue
        isfinite(E[i, j]) && E[i, j] > 0.0 || continue
        if require_fdr
            isfinite(Q[i, j]) && Q[i, j] <= fdr_alpha || continue
        end
        push!(cands, (i, j, E[i, j]))
    end
    sort!(cands; by = x -> x[3], rev = true)
    chosen = cands[1:min(top_k, length(cands))]

    g = SimpleDiGraph(M)
    edge_w = Dict{Tuple{Int, Int}, Float64}()
    for (i, j, w) in chosen
        add_edge!(g, i, j)
        edge_w[(i, j)] = w
    end

    net_out = [begin
        vals = [E[i, j] - E[j, i] for j in 1:M if j != i && isfinite(E[i, j]) && isfinite(E[j, i])]
        isempty(vals) ? 0.0 : mean(vals)
    end for i in 1:M]
    pr = ne(g) > 0 ? pagerank(g) : fill(1.0 / M, M)
    btw = ne(g) > 0 ? betweenness_centrality(g) : zeros(Float64, M)
    od = outdegree(g)
    id = indegree(g)
    sccs = strongly_connected_components(g)
    n_fdr = count(i -> isfinite(Q[i]) && Q[i] <= fdr_alpha, eachindex(Q))

    return (g = g, edge_w = edge_w, Q = Q, n_fdr = n_fdr,
            net_out = net_out, pagerank = pr, betweenness = btw,
            out_deg = od, in_deg = id, sccs = sccs)
end

function spatial_network_metrics(E::AbstractMatrix{Float64}, P::AbstractMatrix{Float64},
                                 D_km::AbstractMatrix{Float64}, lats::AbstractVector{Float64},
                                 tots::AbstractVector{Float64}; near_km::Float64 = 600.0)
    M = size(E, 1)
    Q = bh_fdr_matrix(P)
    n_fdr = count(v -> isfinite(v) && v <= 0.05, vec(Q))
    n_nom = count(v -> isfinite(v) && v <= 0.05, [P[i, j] for i in 1:M, j in 1:M if i != j])

    ev = Float64[]; dv = Float64[]; ne_v = Float64[]; fe_v = Float64[]
    for i in 1:M, j in 1:M
        i == j && continue
        v = E[i, j]
        isfinite(v) || continue
        push!(ev, v); push!(dv, log(D_km[i, j]))
        if D_km[i, j] < near_km
            push!(ne_v, v)
        else
            push!(fe_v, v)
        end
    end
    r_dist = length(ev) >= 10 ? cor(ev, dv) : NaN
    nf = (!isempty(ne_v) && !isempty(fe_v) && mean(fe_v) > 1e-5) ? mean(ne_v) / mean(fe_v) : NaN
    net_out = [mean(E[i, j] - E[j, i] for j in 1:M if j != i && isfinite(E[i, j]) && isfinite(E[j, i])) for i in 1:M]
    return (n_nom = n_nom, n_fdr = n_fdr, r_dist = r_dist, near_far = nf,
            rho_lat = spearman_r(net_out, lats), rho_vol = spearman_r(net_out, log.(tots)),
            mean_ete = isempty(ev) ? NaN : mean(ev), net_out = net_out)
end

# -------------------------------------------------------------------------
# Strictly Nested Spatial Forecasting Engine (with Trajectory Capture)
# -------------------------------------------------------------------------
function run_tycho_nested_forecast(
    p;
    use_hurdle::Bool = false,
    horizons::Tuple{Vararg{Int}} = (2, 4),
    strategies::Vector{String} = ["AR_Seasonal", "GeoNearest", "Pearson",
                                  "Shannon_q10", "Renyi_q05", "Renyi_q20",
                                  "Dewaved_q10", "Deseas_GCop"],
    K_nbrs::Int = 3,
    train_frac::Float64 = 0.70,
    val_frac::Float64 = 0.52,
)
    T, M = size(p.Y)
    L_raw = p.L
    L_imp = hcat([causal_ffill_impute(L_raw[:, j]; fallback = 0.0) for j in 1:M]...)
    Y_imp = [exp(L_imp[t, j]) - 1.0 for t in 1:T, j in 1:M]
    agg_imp = causal_ffill_impute(p.agg; fallback = 0.0)

    t_train_end = round(Int, train_frac * T)
    t_val_start = round(Int, val_frac * T)
    enc_disc = use_hurdle ? HurdleBins(2) : QuantileBins(3)
    λ_grid = [25.0, 100.0, 400.0, 1500.0, 6000.0, 1e9]
    ar_lags = [0, 1, 2, 3, 51, 52]

    function compute_screens(t_end::Int, h::Int)
        Yt = Y_imp[1:t_end, :]; Lt = L_imp[1:t_end, :]; at = agg_imp[1:t_end]
        Ltd = hcat([seasonal_anomaly(Lt[:, j]; period = TYCHO_P_YR, harmonics = 2) for j in 1:M]...)
        S = Dict(st => fill(-Inf, M, M) for st in strategies if st != "AR_Seasonal")
        sw = min(2, h)
        for i in 1:M, j in 1:M
            i == j && continue
            if haskey(S, "GeoNearest")
                S["GeoNearest"][i, j] = -p.D_km[i, j]
            end
            if haskey(S, "Pearson")
                c = cor(Lt[1:(end - h), i], Lt[(1 + h):end, j])
                S["Pearson"][i, j] = isfinite(c) ? abs(c) : -Inf
            end
            if haskey(S, "Shannon_q10")
                S["Shannon_q10"][i, j] = renyi_te(Yt[:, i], Yt[:, j]; q = 1.0, h = h, encoder = enc_disc, nboot = 0).te
            end
            if haskey(S, "Renyi_q05")
                S["Renyi_q05"][i, j] = renyi_te(Yt[:, i], Yt[:, j]; q = 0.5, h = h, encoder = enc_disc, nboot = 0).te
            end
            if haskey(S, "Renyi_q20")
                S["Renyi_q20"][i, j] = renyi_te(Yt[:, i], Yt[:, j]; q = 2.0, h = h, encoder = enc_disc, nboot = 0).te
            end
            if haskey(S, "Dewaved_q10")
                S["Dewaved_q10"][i, j] = dewaved_renyi_te(Yt[:, i], Yt[:, j], at; q = 1.0, h = h,
                                                          mode = :log_share, smooth_window = sw,
                                                          leave_two_out = true, encoder = QuantileBins(3),
                                                          nboot = 0).te
            end
            if haskey(S, "Dewaved_q20")
                S["Dewaved_q20"][i, j] = dewaved_renyi_te(Yt[:, i], Yt[:, j], at; q = 2.0, h = h,
                                                          mode = :log_share, smooth_window = sw,
                                                          leave_two_out = true, encoder = QuantileBins(3),
                                                          nboot = 0).te
            end
            if haskey(S, "Deseas_GCop")
                S["Deseas_GCop"][i, j] = gcopula_conditional_te(Ltd[:, i], Ltd[:, j]; h = h, nboot = 0).te
            end
        end
        return S
    end

    function build_ar(j::Int, ts::Vector{Int})
        X = Matrix{Float64}(undef, length(ts), length(ar_lags) + 4)
        for (r, t) in enumerate(ts)
            for (c, lg) in enumerate(ar_lags); X[r, c] = L_imp[t - lg, j]; end
            ω1 = 2π * t / TYCHO_P_YR; ω2 = 2π * t / (2 * TYCHO_P_YR)
            X[r, end - 3] = sin(ω1); X[r, end - 2] = cos(ω1)
            X[r, end - 1] = sin(ω2); X[r, end]     = cos(ω2)
        end
        return X
    end

    function build_sp(nbrs::Vector{Int}, ts::Vector{Int})
        X = Matrix{Float64}(undef, length(ts), 2 * length(nbrs))
        for (r, t) in enumerate(ts), (k, nb) in enumerate(nbrs)
            X[r, 2k - 1] = L_imp[t, nb]
            X[r, 2k]     = L_imp[t, nb] - L_imp[t - 2, nb]
        end
        return X
    end

    out = Dict{Int, NamedTuple}()
    for h in horizons
        scr_in   = compute_screens(t_val_start, h)
        scr_full = compute_screens(t_train_end, h)
        ts_sub    = collect(54:(t_val_start - h))
        ts_val    = collect((t_val_start + 1):(t_train_end - h))
        ts_tr     = collect(54:(t_train_end - h))
        ts_te_all = collect((t_train_end + 1):(T - h))

        summary = Dict{String, NamedTuple}()
        per_unit_mse  = Dict(st => fill(NaN, M) for st in strategies)
        per_unit_tail = Dict(st => fill(NaN, M) for st in strategies)
        preds_mat     = Dict(st => fill(NaN, length(ts_te_all), M) for st in strategies)
        y_true_mat    = fill(NaN, length(ts_te_all), M)
        test_dates    = [p.dates[t + h] for t in ts_te_all]

        for j in 1:M
            valid_pos = [idx for (idx, t) in enumerate(ts_te_all) if isfinite(L_raw[t + h, j])]
            length(valid_pos) < 20 && continue
            ts_te = ts_te_all[valid_pos]

            y_sub = [L_imp[t + h, j] for t in ts_sub]
            y_val = [L_imp[t + h, j] for t in ts_val]
            y_tr  = [L_imp[t + h, j] for t in ts_tr]
            y_te  = [L_raw[t + h, j] for t in ts_te]
            for (idx, v) in zip(valid_pos, y_te); y_true_mat[idx, j] = v; end

            m_ar_sub  = fit_ridge(build_ar(j, ts_sub), y_sub; λ = 2.0)
            res_sub   = y_sub .- predict_ridge(m_ar_sub, build_ar(j, ts_sub))
            res_val   = y_val .- predict_ridge(m_ar_sub, build_ar(j, ts_val))

            m_ar_full = fit_ridge(build_ar(j, ts_tr), y_tr; λ = 2.0)
            res_tr    = y_tr .- predict_ridge(m_ar_full, build_ar(j, ts_tr))
            yhat_ar   = predict_ridge(m_ar_full, build_ar(j, ts_te))

            for st in strategies
                yh = copy(yhat_ar)
                if st != "AR_Seasonal"
                    Si = scr_in[st]
                    nb_i = sortperm([isfinite(Si[i, j]) ? Si[i, j] : -Inf for i in 1:M]; rev = true)[1:K_nbrs]
                    Xsp_s = build_sp(nb_i, ts_sub); Xsp_v = build_sp(nb_i, ts_val)
                    bλ = 1e9; bv = mse(res_val, zeros(length(res_val)))
                    for λ in λ_grid
                        ms = fit_ridge(Xsp_s, res_sub; λ = λ)
                        ev = mse(res_val, predict_ridge(ms, Xsp_v))
                        if ev < bv; bv = ev; bλ = λ; end
                    end
                    if bλ < 1e8
                        Sf = scr_full[st]
                        nb_f = sortperm([isfinite(Sf[i, j]) ? Sf[i, j] : -Inf for i in 1:M]; rev = true)[1:K_nbrs]
                        ms_f = fit_ridge(build_sp(nb_f, ts_tr), res_tr; λ = bλ)
                        yh = yh .+ predict_ridge(ms_f, build_sp(nb_f, ts_te))
                    end
                end
                per_unit_mse[st][j]  = mse(y_te, yh)
                per_unit_tail[st][j] = tail_mse(y_te, yh; quantile_thresh = 0.90)
                for (idx, v) in zip(valid_pos, yh); preds_mat[st][idx, j] = v; end
            end
        end

        ar_m = mean(filter(isfinite, per_unit_mse["AR_Seasonal"]))
        ar_t = mean(filter(isfinite, per_unit_tail["AR_Seasonal"]))
        for st in strategies
            m_all = mean(filter(isfinite, per_unit_mse[st]))
            t_all = mean(filter(isfinite, per_unit_tail[st]))
            summary[st] = (
                mse = m_all, tail_mse = t_all,
                delta_pct = 100 * (m_all - ar_m) / ar_m,
                tail_delta_pct = 100 * (t_all - ar_t) / ar_t,
            )
        end
        out[h] = (summary = summary, per_unit_mse = per_unit_mse, per_unit_tail = per_unit_tail,
                  preds = preds_mat, y_true = y_true_mat, test_dates = test_dates,
                  t_val_start = t_val_start, t_train_end = t_train_end)
    end
    return out
end

# -------------------------------------------------------------------------
# Publication-Grade CairoMakie Plotting Helpers
# -------------------------------------------------------------------------
"""
    draw_curved_arrow!(ax, x1, y1, x2, y2; curve=0.14, color, linewidth, head_len, shorten)

Draws a smooth quadratic Bézier directed arc from `(x1, y1)` to `(x2, y2)` with a filled
triangular arrowhead stopped just before the target node marker. Curving right of the travel
vector ensures reciprocal edges (`u -> v` and `v -> u`) separate cleanly.
"""
function draw_curved_arrow!(
    ax, x1::Real, y1::Real, x2::Real, y2::Real;
    curve::Real = 0.14,
    color = PAL.navy,
    linewidth::Real = 1.6,
    head_len::Real = 0.95,
    head_width::Real = 0.45,
    shorten_start::Real = 0.85,
    shorten_end::Real = 1.15,
    npts::Int = 28,
)
    dx = x2 - x1; dy = y2 - y1
    dist = hypot(dx, dy)
    dist < 1e-6 && return
    # Right-hand perpendicular unit vector
    nx = dy / dist; ny = -dx / dist
    mx = 0.5 * (x1 + x2) + curve * dist * nx
    my = 0.5 * (y1 + y2) + curve * dist * ny

    ts = range(0.0, 1.0; length = npts)
    xs = [(1 - t)^2 * x1 + 2 * (1 - t) * t * mx + t^2 * x2 for t in ts]
    ys = [(1 - t)^2 * y1 + 2 * (1 - t) * t * my + t^2 * y2 for t in ts]

    # Scale shortening & arrowhead cleanly to edge length so short corridors stay crisp
    sh_s = min(shorten_start, 0.22 * dist)
    sh_e = min(shorten_end,   0.26 * dist)
    hl   = min(head_len,      0.30 * dist)
    hw   = min(head_width,    0.46 * hl)

    t0 = clamp(sh_s / max(dist, 1e-3), 0.02, 0.28)
    t1 = clamp(1.0 - sh_e / max(dist, 1e-3), 0.72, 0.96)
    ts_sub = range(t0, t1; length = npts)
    xs_sub = [(1 - t)^2 * x1 + 2 * (1 - t) * t * mx + t^2 * x2 for t in ts_sub]
    ys_sub = [(1 - t)^2 * y1 + 2 * (1 - t) * t * my + t^2 * y2 for t in ts_sub]
    lines!(ax, xs_sub, ys_sub; color = color, linewidth = linewidth)

    # Tangent at t1 for crisp arrowhead
    tx = 2 * (1 - t1) * (mx - x1) + 2 * t1 * (x2 - mx)
    ty = 2 * (1 - t1) * (my - y1) + 2 * t1 * (y2 - my)
    tnorm = hypot(tx, ty)
    tnorm < 1e-8 && return
    ux = tx / tnorm; uy = ty / tnorm
    px = -uy; py = ux

    tip_x = xs_sub[end]; tip_y = ys_sub[end]
    base_x = tip_x - hl * ux; base_y = tip_y - hl * uy
    poly!(ax, Point2f[
        (tip_x, tip_y),
        (base_x + hw * px, base_y + hw * py),
        (base_x - hw * px, base_y - hw * py),
    ]; color = color, strokewidth = 0)
end

# Subtle per-label offsets for dense Northeast/Mid-Atlantic clusters
const US_LABEL_OFFSETS = Dict(
    "MD" => (1.1, -0.7), "VA" => (1.3, -0.5), "PA" => (-1.3, 0.6),
    "NY" => (0.0, 1.0), "NJ" => (1.5, -0.1), "MA" => (1.4, 0.65),
    "CT" => (1.4, -0.4), "OH" => (0.0, -1.1), "IN" => (-0.5, -1.0),
    "IL" => (-0.3, -1.1), "IA" => (-0.5, 1.0), "KY" => (0.2, -1.0),
    "NC" => (1.3, -0.4), "SC" => (1.2, -0.5), "GA" => (1.1, -0.8),
    "AL" => (0.0, -1.15), "MS" => (-0.2, -1.2), "LA" => (-1.3, -0.7),
    "AR" => (-0.2, 1.05), "OK" => (-0.4, 1.05), "TX" => (-1.3, -0.2),
    "TN" => (0.3, 0.9), "MI" => (0.3, 1.0), "MN" => (0.0, 1.0),
    "FL" => (1.2, 0.0), "CA" => (-1.1, 0.6), "WA" => (0.0, 1.05), "OR" => (-1.1, 0.2),
    "NYC" => (1.8, 0.7), "Phila" => (1.9, -0.4), "Balt" => (-1.5, -0.8),
    "DC" => (1.6, -1.0), "Bos" => (1.6, 0.9), "Nwk" => (-1.4, 0.95),
    "Pitt" => (-0.3, 1.0), "Cleve" => (-0.4, 1.05), "Det" => (0.4, 1.05),
    "Cincy" => (0.2, -1.05), "Day" => (-1.4, 0.45), "Chi" => (-1.2, 0.75),
    "Milw" => (-0.3, 1.15), "Buf" => (-0.3, 1.1), "StL" => (-1.1, -0.6),
    "KC" => (-1.2, 0.6), "Mpls" => (0.0, 1.1), "Atl" => (1.2, -0.7),
    "NOLA" => (-1.4, -0.6), "Dal" => (-1.3, 0.4), "Hou" => (1.3, -0.4),
    "Den" => (0.0, 1.05), "Sea" => (0.0, 1.05), "SF" => (-1.2, 0.3), "LA" => (-1.2, -0.3),
    "Syr" => (-0.4, 0.9), "Spfld" => (-1.6, -1.0), "Prov" => (1.3, -0.3), "Wich" => (-0.5, 0.9),
    "Roch" => (0.7, 1.15), "Worc" => (-0.6, 1.25), "GR" => (-1.3, 0.95), "Nash" => (0.0, -1.1),
)

"""
    plot_us_te_network!(ax, net, labels, lons, lats; title="", edge_cmap=:viridis, ...)

Renders a `Graphs.SimpleDiGraph` built from Tycho TE results onto a clean contiguous US map.
Edge width & color encode effective TE; node size encodes `Graphs.pagerank`; node color encodes
mean net outflow (warm coral = net source, cool blue = net sink).
"""
function plot_us_te_network!(
    ax, net, labels::AbstractVector{<:AbstractString},
    lons::AbstractVector{Float64}, lats::AbstractVector{Float64};
    title::AbstractString = "",
    edge_color = PAL.navy,
    net_clim::Float64 = NaN,
)
    # Draw US land polygon backdrop
    poly!(ax, Point2f.(US_COAST_LON, US_COAST_LAT);
          color = PAL.land, strokecolor = PAL.coast, strokewidth = 1.1)

    g = net.g
    ew = net.edge_w
    wvals = collect(values(ew))
    wmin = isempty(wvals) ? 0.0 : minimum(wvals)
    wmax = isempty(wvals) ? 1.0 : maximum(wvals)
    wspan = max(wmax - wmin, 1e-6)

    # Sort edges from weakest to strongest so strongest corridors render on top
    edge_list = sort(collect(edges(g)); by = e -> get(ew, (src(e), dst(e)), 0.0))
    for e in edge_list
        u, v = src(e), dst(e)
        w = get(ew, (u, v), 0.0)
        frac = clamp((w - wmin) / wspan, 0.0, 1.0)
        lw = 0.8 + 2.4 * frac
        alp = 0.30 + 0.62 * frac
        c = (edge_color, alp)
        draw_curved_arrow!(ax, lons[u], lats[u], lons[v], lats[v];
                           curve = 0.14, color = c, linewidth = lw,
                           head_len = 0.75 + 0.45 * frac,
                           head_width = 0.34 + 0.20 * frac,
                           shorten_start = 0.85, shorten_end = 1.10)
    end

    # Node size by Graphs.pagerank + out-degree; color by net outflow
    pr = net.pagerank
    pr_norm = (pr .- minimum(pr)) ./ max(maximum(pr) - minimum(pr), 1e-6)
    msizes = 10.5 .+ 11.5 .* pr_norm
    nmax = isnan(net_clim) ? max(maximum(abs, net.net_out), 1e-4) : net_clim

    sc = scatter!(ax, lons, lats;
                  markersize = msizes,
                  color = net.net_out,
                  colormap = Reverse(:RdBu),
                  colorrange = (-nmax, nmax),
                  strokecolor = colorant"#334155",
                  strokewidth = 1.0)

    for i in eachindex(labels)
        ox, oy = get(US_LABEL_OFFSETS, labels[i], (0.0, 0.85))
        text!(ax, lons[i] + ox, lats[i] + oy;
              text = labels[i], fontsize = 8.2, font = :bold,
              color = colorant"#1E293B", align = (:center, :center))
    end

    xlims!(ax, -126.0, -66.0)
    ylims!(ax, 24.0, 50.2)
    hidedecorations!(ax)
    hidespines!(ax)
    ax.title = title
    return sc
end

"""
    plot_pathogen_digraph!(ax, g, edge_scores, labels; title="", max_score=12.0, ...)

Plots a 4-node `Graphs.SimpleDiGraph` of within-city cross-pathogen directed links with
curved non-overlapping reciprocal edges and edge annotations.
"""
function plot_pathogen_digraph!(
    ax, g::SimpleDiGraph, edge_scores::AbstractMatrix{Float64},
    labels::AbstractVector{<:AbstractString};
    title::AbstractString = "",
    max_score::Float64 = 12.0,
    is_count::Bool = true,
    node_colors = [PAL.coral, PAL.purple, PAL.teal, PAL.sky],
)
    # Diamond/square layout for 4 pathogens
    xs = [-1.0, 1.0, 1.0, -1.0]
    ys = [ 1.0, 1.0, -1.0, -1.0]

    for e in edges(g)
        u, v = src(e), dst(e)
        sc = edge_scores[u, v]
        frac = clamp(sc / max(max_score, 1e-6), 0.0, 1.0)
        col = frac >= 0.5 ? (PAL.crimson, 0.40 + 0.55 * frac) : (PAL.navy, 0.25 + 0.65 * frac)
        draw_curved_arrow!(ax, xs[u], ys[u], xs[v], ys[v];
                           curve = 0.20, color = col, linewidth = 1.2 + 3.2 * frac,
                           head_len = 0.16, head_width = 0.08,
                           shorten_start = 0.28, shorten_end = 0.30)
        # Midpoint label on the arc
        dx = xs[v] - xs[u]; dy = ys[v] - ys[u]
        dist = hypot(dx, dy)
        nx = dy / dist; ny = -dx / dist
        lx = 0.5 * (xs[u] + xs[v]) + 0.14 * dist * nx
        ly = 0.5 * (ys[u] + ys[v]) + 0.14 * dist * ny
        lbl = is_count ? "$(round(Int, sc))/12" : @sprintf("%+.3f", sc)
        text!(ax, lx, ly; text = lbl, fontsize = 8.2, font = :bold,
              color = frac >= 0.5 ? PAL.crimson : PAL.slate, align = (:center, :center))
    end

    scatter!(ax, xs, ys; markersize = 54, color = node_colors,
             strokecolor = :white, strokewidth = 2.0)
    for i in eachindex(labels)
        text!(ax, xs[i], ys[i]; text = labels[i], fontsize = 7.2, font = :bold,
              color = :white, align = (:center, :center))
    end

    xlims!(ax, -1.65, 1.65)
    ylims!(ax, -1.65, 1.65)
    hidedecorations!(ax)
    hidespines!(ax)
    ax.title = title
end

"""
    plot_forecast_comparison!(fig_pos, fc_res, strategies; title="")

Plots a clean two-horizon (`h=2w`, `h=4w`) grouped bar chart of `% Δ LogMSE` and `% Δ Tail-MSE`
relative to `AR_Seasonal`, highlighting Rényi orders vs. Shannon (`q=1.0`) and linear baselines.
"""
function plot_forecast_bars(
    fc_res::Dict{Int, NamedTuple},
    strategies::Vector{String};
    title::AbstractString = "Strictly Nested Out-of-Sample Spatial Forecasting",
)
    st_plot = [s for s in strategies if s != "AR_Seasonal"]
    K = length(st_plot)
    fig = Figure(size = (920, 390))

    strat_colors = Dict(
        "GeoNearest"  => PAL.muted,
        "Pearson"     => PAL.sky,
        "Shannon_q10" => PAL.slate,
        "Renyi_q05"   => PAL.teal,
        "Renyi_q20"   => PAL.coral,
        "Dewaved_q10" => PAL.gold,
        "Dewaved_q20" => colorant"#B7791F",
        "Deseas_GCop" => PAL.purple,
    )
    cols = [get(strat_colors, s, PAL.navy) for s in st_plot]

    for (panel_i, (metric, ylabel, ptitle)) in enumerate([
        (:delta_pct,      "% Δ Overall LogMSE vs. AR", "Overall LogMSE Change (Lower Is Better)"),
        (:tail_delta_pct, "% Δ Upper-Tail MSE vs. AR", "Peak / Tail-MSE Change (Top 10% Weeks)"),
    ])
        ax = Axis(fig[1, panel_i];
                  title = ptitle,
                  ylabel = ylabel,
                  xticks = (1:K, st_plot),
                  xticklabelrotation = 0.48)
        hlines!(ax, [0.0]; color = :black, linewidth = 1.0, linestyle = :dash)
        v2 = [getproperty(fc_res[2].summary[s], metric) for s in st_plot]
        v4 = [getproperty(fc_res[4].summary[s], metric) for s in st_plot]
        barplot!(ax, (1:K) .- 0.19, v2; width = 0.35, color = [(c, 0.92) for c in cols],
                 label = "h = 2 wks")
        barplot!(ax, (1:K) .+ 0.19, v4; width = 0.35, color = [(c, 0.48) for c in cols],
                 strokecolor = cols, strokewidth = 1.2, label = "h = 4 wks")
        # Highlight Shannon vs. Renyi visually with direct value annotations
        for i in 1:K
            va2 = v2[i]; va4 = v4[i]
            yoff2 = va2 < 0 ? va2 - 0.5 : va2 + 0.5
            yoff4 = va4 < 0 ? va4 - 0.5 : va4 + 0.5
            text!(ax, i - 0.19, va2; text = @sprintf("%+.1f", va2), fontsize = 7.4,
                  align = (:center, va2 < 0 ? :top : :bottom), offset = (0, va2 < 0 ? -2 : 2))
            text!(ax, i + 0.19, va4; text = @sprintf("%+.1f", va4), fontsize = 7.4,
                  align = (:center, va4 < 0 ? :top : :bottom), offset = (0, va4 < 0 ? -2 : 2))
        end
        all_v = vcat(v2, v4, [0.0])
        vmin, vmax = minimum(all_v), maximum(all_v)
        pad = max(0.18 * (vmax - vmin), 0.6)
        ylims!(ax, vmin - pad, vmax + pad)
        if panel_i == 1
            axislegend(ax; position = (vmin < -5 ? :lb : :rt))
        end
    end
    Label(fig[0, :], title; fontsize = 13.5, font = :bold)
    return fig
end

# Simplified England & Wales coastline polygon (lon, lat) for UK Measles spatial network maps
const EW_COAST_LON = Float64[
    -5.70, -5.00, -4.15, -3.50, -2.50, -1.95, -1.10, -0.10,  0.65,  1.42,
     1.35,  0.75,  1.15,  1.75,  1.30,  0.40,  0.20,  0.00,  0.15, -0.45,
    -1.05, -1.45, -1.65, -2.05, -2.70, -3.15, -3.60, -3.05, -2.95, -3.10,
    -3.80, -4.55, -4.15, -4.60, -5.25, -4.85, -3.95, -3.15, -2.75, -3.45,
    -4.20, -4.95, -5.70,
]
const EW_COAST_LAT = Float64[
    50.06, 50.25, 50.36, 50.62, 50.60, 50.72, 50.79, 50.82, 50.86, 51.15,
    51.40, 51.52, 51.85, 52.45, 52.95, 52.85, 53.30, 53.60, 54.05, 54.50,
    54.62, 55.02, 55.50, 55.78, 55.05, 54.85, 54.50, 54.08, 53.55, 53.35,
    53.32, 53.20, 52.60, 52.08, 51.85, 51.62, 51.58, 51.45, 51.55, 51.20,
    51.22, 50.60, 50.06,
]

const UK_LABEL_OFFSETS = Dict(
    "London"       => ( 0.42, -0.10),
    "Birmingham"   => (-0.62, -0.05),
    "Liverpool"    => (-0.62,  0.03),
    "Manchester"   => ( 0.02,  0.22),
    "Sheffield"    => (-0.52,  0.14),
    "Bristol"      => ( 0.45, -0.05),
    "Cardiff"      => (-0.55,  0.00),
    "Sunderland"   => ( 0.58,  0.05),
    "Luton"        => ( 0.42,  0.10),
    "Blackburn"    => (-0.18,  0.24),
    "Northampton"  => ( 0.65,  0.05),
    "Rotherham"    => ( 0.60,  0.12),
    "Wigan"        => (-0.48,  0.20),
    "Watford"      => (-0.52,  0.05),
    "Worthing"     => ( 0.52, -0.14),
    "Chesterfield" => ( 0.65, -0.14),
)

"""
    plot_uk_te_network!(ax, net, cities, lons, lats, is_hub; title="", edge_color=PAL.navy)

Render a `Graphs.SimpleDiGraph` of UK cities onto a clean England & Wales map backdrop.
Above-CCS hubs are plotted as diamonds; below-CCS satellites as circles.
"""
function plot_uk_te_network!(
    ax, net, cities::AbstractVector{<:AbstractString},
    lons::AbstractVector{Float64}, lats::AbstractVector{Float64},
    is_hub::AbstractVector{Bool};
    title::AbstractString = "",
    edge_color = PAL.navy,
    net_clim::Float64 = NaN,
)
    poly!(ax, Point2f.(EW_COAST_LON, EW_COAST_LAT);
          color = PAL.land, strokecolor = PAL.coast, strokewidth = 1.1)

    g = net.g; ew = net.edge_w
    wvals = collect(values(ew))
    wmin = isempty(wvals) ? 0.0 : minimum(wvals)
    wmax = isempty(wvals) ? 1.0 : maximum(wvals)
    wspan = max(wmax - wmin, 1e-6)

    for e in sort(collect(edges(g)); by = e -> get(ew, (src(e), dst(e)), 0.0))
        u, v = src(e), dst(e)
        w = get(ew, (u, v), 0.0)
        frac = clamp((w - wmin) / wspan, 0.0, 1.0)
        draw_curved_arrow!(ax, lons[u], lats[u], lons[v], lats[v];
                           curve = 0.16, color = (edge_color, 0.32 + 0.62 * frac),
                           linewidth = 1.0 + 2.4 * frac,
                           head_len = 0.14 + 0.09 * frac,
                           head_width = 0.065 + 0.04 * frac,
                           shorten_start = 0.12, shorten_end = 0.16)
    end

    pr = net.pagerank
    pr_norm = (pr .- minimum(pr)) ./ max(maximum(pr) - minimum(pr), 1e-6)
    msizes = 11.0 .+ 11.0 .* pr_norm
    nmax = isnan(net_clim) ? max(maximum(abs, net.net_out), 1e-4) : net_clim

    hub_idx = findall(is_hub)
    sat_idx = findall(.!is_hub)
    sc = scatter!(ax, lons[hub_idx], lats[hub_idx];
                  marker = :diamond, markersize = msizes[hub_idx] .+ 2.0,
                  color = net.net_out[hub_idx], colormap = Reverse(:RdBu),
                  colorrange = (-nmax, nmax), strokecolor = colorant"#1E293B", strokewidth = 1.2)
    scatter!(ax, lons[sat_idx], lats[sat_idx];
             marker = :circle, markersize = msizes[sat_idx],
             color = net.net_out[sat_idx], colormap = Reverse(:RdBu),
             colorrange = (-nmax, nmax), strokecolor = colorant"#475569", strokewidth = 0.9)

    for i in eachindex(cities)
        ox, oy = get(UK_LABEL_OFFSETS, cities[i], (0.0, 0.15))
        text!(ax, lons[i] + ox, lats[i] + oy;
              text = cities[i], fontsize = is_hub[i] ? 8.4 : 7.6,
              font = is_hub[i] ? :bold : :regular,
              color = colorant"#1E293B", align = (:center, :center))
    end

    xlims!(ax, -5.8, 2.2)
    ylims!(ax, 49.9, 55.9)
    hidedecorations!(ax)
    hidespines!(ax)
    ax.title = title
    return sc
end

"""
    plot_clustered_te_network!(ax, net, labels, groups; title="", group_colors=..., edge_color=PAL.navy)

Render a `Graphs.SimpleDiGraph` arranged by group/province clusters on a clean circular layout
with curved directed arrows, group-colored nodes, and external labels.
"""
function plot_clustered_te_network!(
    ax, net, labels::AbstractVector{<:AbstractString},
    groups::AbstractVector{<:AbstractString};
    title::AbstractString = "",
    group_colors::Dict{String, <:Any} = Dict{String, Any}(),
    edge_color = PAL.navy,
)
    M = length(labels)
    ug = unique(groups)
    # Order nodes by group so members of each province/cluster sit contiguously on the circle
    ord = vcat([findall(==(g), groups) for g in ug]...)
    angles = Dict{Int, Float64}()
    for (pos, idx) in enumerate(ord)
        angles[idx] = 2π * (pos - 1) / M + π / 6
    end
    xs = [cos(angles[i]) for i in 1:M]
    ys = [sin(angles[i]) for i in 1:M]

    g = net.g; ew = net.edge_w
    wvals = collect(values(ew))
    wmin = isempty(wvals) ? 0.0 : minimum(wvals)
    wmax = isempty(wvals) ? 1.0 : maximum(wvals)
    wspan = max(wmax - wmin, 1e-6)

    for e in sort(collect(edges(g)); by = e -> get(ew, (src(e), dst(e)), 0.0))
        u, v = src(e), dst(e)
        w = get(ew, (u, v), 0.0)
        frac = clamp((w - wmin) / wspan, 0.0, 1.0)
        same_grp = groups[u] == groups[v]
        ecol = same_grp ? edge_color : PAL.coral
        draw_curved_arrow!(ax, xs[u], ys[u], xs[v], ys[v];
                           curve = 0.16, color = (ecol, 0.35 + 0.60 * frac),
                           linewidth = 1.0 + 2.5 * frac,
                           head_len = 0.11 + 0.05 * frac,
                           head_width = 0.055 + 0.025 * frac,
                           shorten_start = 0.15, shorten_end = 0.18)
    end

    default_cols = [PAL.navy, PAL.teal, PAL.coral, PAL.purple, PAL.gold]
    gcol_map = Dict(g => get(group_colors, g, default_cols[mod1(k, length(default_cols))])
                    for (k, g) in enumerate(ug))
    deg = [outdegree(g, i) + indegree(g, i) for i in 1:M]
    msizes = [16.0 + 2.2 * min(d, 8) for d in deg]
    ncols = [gcol_map[groups[i]] for i in 1:M]

    scatter!(ax, xs, ys; markersize = msizes, color = ncols,
             strokecolor = :white, strokewidth = 1.6)
    for i in 1:M
        r_lbl = 1.24
        lx, ly = r_lbl * xs[i], r_lbl * ys[i]
        ha = xs[i] > 0.25 ? :left : (xs[i] < -0.25 ? :right : :center)
        text!(ax, lx, ly; text = labels[i], fontsize = 8.4, font = :bold,
              color = colorant"#1E293B", align = (ha, :center))
    end

    xlims!(ax, -1.72, 1.72)
    ylims!(ax, -1.52, 1.52)
    hidedecorations!(ax)
    hidespines!(ax)
    ax.title = title
    return gcol_map
end
