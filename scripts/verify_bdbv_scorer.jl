#!/usr/bin/env julia
# Cross-verify RenyiTransferEntropy.jl's scoring.jl against official scoringutils 2.3.0
# outputs for BDBVHub-baseline on round 2026-11-07 across ALL 4 endpoints!

using Dates
using Printf
using Statistics
using RenyiTransferEntropy

function parse_csv_line(line::AbstractString)
    fields = String[]
    buf = IOBuffer()
    in_quotes = false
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

# Load truth as_of = 2026-12-27
truth = Dict{Tuple{String, String}, Float64}()
open("data/bdbv/time-series.csv") do io
    hdr = parse_csv_line(readline(io))
    ia, id, il, iob = findfirst(==("as_of"), hdr), findfirst(==("target_end_date"), hdr), findfirst(==("location"), hdr), findfirst(==("observation"), hdr)
    for line in eachline(io)
        isempty(line) && continue
        f = parse_csv_line(line)
        f[ia] == "2026-12-27" || continue
        truth[(f[il], f[id])] = parse(Float64, f[iob])
    end
end

# Load 2026-11-07-BDBVHub-baseline.csv for CD (country) and CD-IT, CD-NK (provinces)
locs_check = ["CD", "CD-IT", "CD-NK", "CD-HU", "CD-TO"]
samples = Dict{Tuple{String, String}, Vector{Float64}}()
open("data/bdbv/2026-11-07-BDBVHub-baseline.csv") do io
    hdr = parse_csv_line(readline(io))
    il, id, isid, iv = findfirst(==("location"), hdr), findfirst(==("target_end_date"), hdr), findfirst(==("output_type_id"), hdr), findfirst(==("value"), hdr)
    for line in eachline(io)
        isempty(line) && continue
        f = parse_csv_line(line)
        f[il] in locs_check || continue
        v = get!(samples, (f[il], f[id]), Vector{Float64}(undef, 100))
        v[parse(Int, f[isid])] = parse(Float64, f[iv])
    end
end

ref = Date(2026, 11, 7)
wks = [string(ref + Day(7 * h)) for h in -2:3]

println("Julia scoring.jl verification for 2026-11-07-BDBVHub-baseline:")
for loc in ["CD", "CD-IT", "CD-NK"]
    println("\nLocation = $loc:")
    for (idx, h) in enumerate(-2:3)
        w = wks[idx]
        s = samples[(loc, w)]
        obs = truth[(loc, w)]
        sc = score_wis(s, obs)
        pr = score_presence(s, obs)
        @printf("  h=%+2d (%s) obs=%6.0f | WIS=%7.3f (over=%6.3f, under=%6.3f, disp=%6.3f) bias=%+.3f AE=%6.2f | Brier=%.4f\n",
                h, w, obs, sc.wis, sc.overprediction, sc.underprediction, sc.dispersion, sc.bias, sc.ae_median, pr.brier_score)
    end
    # Energy over all 6 weeks
    Smat = hcat([samples[(loc, w)] for w in wks]...)
    ovec = [truth[(loc, w)] for w in wks]
    es = score_energy(Smat, ovec)
    # Trend for h = 0..3 vs h = -1 (R-7 = 2026-10-31)
    sb = samples[(loc, wks[2])]
    ob = truth[(loc, wks[2])]
    rpss = [score_trend(samples[(loc, wks[2 + h + 1])], sb, truth[(loc, wks[2 + h + 1])], ob).rps for h in 0:3]
    lss  = [score_trend(samples[(loc, wks[2 + h + 1])], sb, truth[(loc, wks[2 + h + 1])], ob).log_score for h in 0:3]
    @printf("  Energy(6 wks)=%.4f | Trend RPS(h=0..3)=%s | Trend LogS=%s\n",
            es, join([@sprintf("%.4f", x) for x in rpss], ","), join([@sprintf("%.4f", x) for x in lss], ","))
end
