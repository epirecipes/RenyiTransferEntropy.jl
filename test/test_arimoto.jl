# Comprehensive unit tests and IEEE-754 ULP reference parity tests against the local
# `arte` R package (Arimoto-Rényi TE, Threshold Profiles, Mid-PIT Directional Companion,
# Symmetric Step-Down Max-T, SeasonalAnomalyShift, and Order-2 Spherical Score Bridge).

using Test
using Printf
using Random
using Statistics
using RenyiTransferEntropy

function _arte_read_csv(path::AbstractString)
    lines = filter(!isempty, readlines(path))
    hdr = String.(split(lines[1], ','))
    cols = Dict(h => String[] for h in hdr)
    for line in lines[2:end]
        vals = split(line, ',')
        for (h, v) in zip(hdr, vals)
            push!(cols[h], String(v))
        end
    end
    return cols, length(lines) - 1
end

@inline _arte_ulp_unit(a::Float64, b::Float64) = abs(a - b) / eps(max(1.0, abs(b)))

@testset "Arimoto-Rényi TE, Thresholds, Directional, Max-T & Spherical Bridge (v0.5.0)" begin
    refdir = joinpath(@__DIR__, "r_comparison")

    # ---------------------------------------------------------------------
    # 1. Exact IEEE-754 Parity vs. `arte` R Reference Fixtures
    # ---------------------------------------------------------------------
    @testset "IEEE-754 Parity vs. R arte (arimoto_conditional_entropy & arte_from_pmf)" begin
        red_pmf = [
            0.50 0.30 0.15 0.05;
            0.10 0.25 0.40 0.25;
            0.70 0.20 0.10 0.00;
            0.05 0.15 0.35 0.45;
            0.30 0.30 0.20 0.20;
        ]
        full_pmf = [
            0.80 0.15 0.04 0.01;
            0.02 0.10 0.58 0.30;
            0.90 0.08 0.02 0.00;
            0.00 0.05 0.25 0.70;
            0.15 0.45 0.30 0.10;
        ]
        wts_pmf = [1.5, 2.25, 0.75, 3.0, 1.0]

        pmf_csv, n_rows = _arte_read_csv(joinpath(refdir, "ref_arte_pmf.csv"))
        max_ulp_h = 0.0
        max_ulp_te = 0.0
        for r in 1:n_rows
            use_w = parse(Int, pmf_csv["weighted"][r]) == 1
            units = pmf_csv["units"][r]
            alpha = parse(Float64, pmf_csv["alpha"][r])
            r_hr  = parse(Float64, pmf_csv["h_reduced"][r])
            r_hf  = parse(Float64, pmf_csv["h_full"][r])
            r_te  = parse(Float64, pmf_csv["arte"][r])

            bf = units == "bits" ? 2.0 : MathConstants.e
            w = use_w ? wts_pmf : nothing
            res = arimoto_te_from_pmf(red_pmf, full_pmf; q = alpha, weights = w, base = bf)

            u_hr = _arte_ulp_unit(res.h_reduced, r_hr)
            u_hf = _arte_ulp_unit(res.h_full, r_hf)
            u_te = _arte_ulp_unit(res.te, r_te)
            max_ulp_h  = max(max_ulp_h, u_hr, u_hf)
            max_ulp_te = max(max_ulp_te, u_te)

            @test u_hr <= 8.0
            @test u_hf <= 8.0
            @test u_te <= 8.0
        end
        @info @sprintf("R arte PMF parity (28 configs): H max=%.1f ULP, ARTE max=%.1f ULP",
                       max_ulp_h, max_ulp_te)

        # Zero-padding invariance (arte CLAIM-011) across all q > 0 (including q > 1!)
        red_pad = hcat(red_pmf, zeros(5, 3))
        for q in (0.25, 0.5, 0.99, 1.0, 1.25, 2.0, 5.0)
            @test arimoto_conditional_entropy(red_pmf, q) == arimoto_conditional_entropy(red_pad, q)
        end
    end

    @testset "IEEE-754 Parity vs. R arte (stepdown_maxt)" begin
        mt_in, n_in = _arte_read_csv(joinpath(refdir, "ref_arte_maxt_input.csv"))
        C = 6
        B = n_in - 1
        obs = Float64[parse(Float64, mt_in["c$c"][1]) for c in 1:C]
        null_mat = Matrix{Float64}(undef, B, C)
        for b in 1:B, c in 1:C
            null_mat[b, c] = parse(Float64, mt_in["c$c"][b + 1])
        end

        mt_out, n_out = _arte_read_csv(joinpath(refdir, "ref_arte_maxt_output.csv"))
        j_std = stepdown_maxt(obs, null_mat; standardize = true)
        j_raw = stepdown_maxt(obs, null_mat; standardize = false)

        max_ulp_mt = 0.0
        for r in 1:n_out
            mode = mt_out["mode"][r]
            c    = parse(Int, mt_out["cell"][r])
            jr   = mode == "standardized" ? j_std : j_raw
            for (jval, rcol) in [
                (jr.null_mean[c],  "null_mean"),
                (jr.null_sd[c],    "null_sd"),
                (jr.effective[c],  "effective_arte"),
                (jr.p_raw[c],      "p_value"),
                (jr.p_maxt[c],     "p_maxT"),
                (jr.p_stepdown[c], "p_stepdown"),
                (jr.p_holm[c],     "p_holm"),
                (jr.p_bh[c],       "p_bh"),
                (jr.p_by[c],       "p_by"),
            ]
                rval = parse(Float64, mt_out[rcol][r])
                u = _arte_ulp_unit(jval, rval)
                max_ulp_mt = max(max_ulp_mt, u)
                @test u <= 8.0
            end
        end
        @info @sprintf("R arte stepdown_maxt parity (std & raw): max=%.1f ULP", max_ulp_mt)
    end

    @testset "IEEE-754 Parity vs. R arte (mid_pit, spherical, brier, HAC Wald, SeasonalAnomalyShift)" begin
        full_pmf = [
            0.80 0.15 0.04 0.01;
            0.02 0.10 0.58 0.30;
            0.90 0.08 0.02 0.00;
            0.00 0.05 0.25 0.70;
            0.15 0.45 0.30 0.10;
        ]
        supp = [0, 1, 2, 5]
        sm_csv, n_sm = _arte_read_csv(joinpath(refdir, "ref_arte_scores_midpit.csv"))
        y_mp = parse.(Float64, sm_csv["y_mp"])
        y_sc = parse.(Float64, sm_csv["y_score"])
        j_mp  = mid_pit(full_pmf, supp, y_mp)
        j_sph = score_spherical(full_pmf, y_sc, supp)
        j_bri = score_brier_pmf(full_pmf, y_sc, supp)

        max_ulp_sc = 0.0
        for i in 1:n_sm
            u1 = _arte_ulp_unit(j_mp[i],  parse(Float64, sm_csv["mid_pit"][i]))
            u2 = _arte_ulp_unit(j_sph[i], parse(Float64, sm_csv["spherical"][i]))
            u3 = _arte_ulp_unit(j_bri[i], parse(Float64, sm_csv["brier"][i]))
            max_ulp_sc = max(max_ulp_sc, u1, u2, u3)
            @test u1 <= 4.0 && u2 <= 4.0 && u3 <= 4.0
        end
        # Out-of-support target y=3 (row 5) gives exact spherical loss 1.0
        @test j_sph[5] == 1.0

        # HAC Wald parity vs. arte:::wald_statistic (lags 0, 3, 6)
        hac_in, n_hi = _arte_read_csv(joinpath(refdir, "ref_arte_hac_input.csv"))
        P_hac = hcat(parse.(Float64, hac_in["p1"]),
                     parse.(Float64, hac_in["p2"]),
                     parse.(Float64, hac_in["p3"]))
        hac_out, n_ho = _arte_read_csv(joinpath(refdir, "ref_arte_hac_output.csv"))
        max_ulp_hac = 0.0
        for r in 1:n_ho
            lg = parse(Int, hac_out["lag"][r])
            r_stat = parse(Float64, hac_out["statistic"][r])
            r_df   = parse(Int, hac_out["df"][r])
            jw = hac_wald_stat(P_hac; lag = lg)
            @test jw.df == r_df
            u = _arte_ulp_unit(jw.statistic, r_stat)
            max_ulp_hac = max(max_ulp_hac, u)
            @test u <= 32.0
        end

        # SeasonalAnomalyShift exact deterministic parity vs. arte:::surrogate_source(..., "anomaly")
        an_csv, n_an = _arte_read_csv(joinpath(refdir, "ref_arte_anomaly.csv"))
        x_an   = parse.(Float64, an_csv["x"])
        idx_an = parse.(Int, an_csv["idx"])
        r_surr = parse.(Float64, an_csv["x_surr"])
        amodel = RenyiTransferEntropy._fit_seasonal_anomaly(x_an, 52, 1)
        j_surr = RenyiTransferEntropy._apply_seasonal_anomaly_index(amodel, idx_an)
        max_ulp_an = maximum(_arte_ulp_unit(j_surr[t], r_surr[t]) for t in 1:n_an)
        @test max_ulp_an <= 8.0

        @info @sprintf("R arte parity: mid_pit/scores max=%.1f ULP, HAC Wald max=%.1f ULP, anomaly surr max=%.1f ULP",
                       max_ulp_sc, max_ulp_hac, max_ulp_an)
    end

    # ---------------------------------------------------------------------
    # 2. Exact Mathematical Guarantees: Zero Under CI for ALL q > 0 & Spherical Bridge
    # ---------------------------------------------------------------------
    @testset "Arimoto Zero-Under-CI (All q > 0) & Order-2 Spherical Bridge" begin
        # Exact counterexample where Jizba TE at q = 2 is +log2(10/9) = +0.1520 bits
        # despite exact conditional independence Y_fut ⟂ X_past | (Y_past, Z_past)!
        x_16 = [ones(Int, 6); 2; 2; ones(Int, 8)]
        y_16 = [ones(Int, 12); 1; 2; 1; 2]
        z_16 = [ones(Int, 4); fill(2, 12)]

        # Jizba is falsely positive at q = 2, whereas Arimoto is EXACTLY 0 for ALL q > 0!
        @test raw_conditional_renyi_te(x_16, y_16, z_16; h = 8, q = 2.0)[1] > 0.15
        for q in (0.25, 0.5, 0.75, 0.99, 1.0, 1.25, 2.0, 4.0)
            te_a, neff = raw_arimoto_te(x_16, y_16; sz = z_16, h = 8, q = q)
            @test neff == 8
            @test abs(te_a) <= 1e-14
        end

        # Arimoto TE at q = 1 coincides exactly with Shannon TE, and is >= 0 for all q > 0
        rng = MersenneTwister(202605)
        sx = rand(rng, 1:3, 300)
        sy = rand(rng, 1:3, 300)
        @test isapprox(raw_arimoto_te(sx, sy; q = 1.0)[1], raw_renyi_te(sx, sy; q = 1.0)[1]; atol = 1e-14)
        for q in (0.2, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0)
            @test raw_arimoto_te(sx, sy; q = q)[1] >= -1e-15
        end

        # Exact Order-2 Arimoto / Spherical Bayes-Risk Bridge (CLAIM-066–067):
        # A_full - A_reduced == A_reduced * expm1(T^A_{2,nats} / 2)
        red_pmf = [0.5 0.3 0.2; 0.2 0.5 0.3; 0.6 0.2 0.2; 0.1 0.4 0.5]
        full_pmf = [0.85 0.10 0.05; 0.05 0.80 0.15; 0.90 0.05 0.05; 0.02 0.18 0.80]
        br = arimoto_spherical_bridge(red_pmf, full_pmf; weights = [1.0, 2.0, 1.5, 0.5])
        @test br.arimoto_te_2 > 0.0
        @test br.bayes_risk_gain > 0.0
        @test br.abs_identity_error <= 1e-14
    end

    # ---------------------------------------------------------------------
    # 3. Functional Tests: arimoto_te, te_uncertainty(:arimoto), Thresholds, Directional, Anomaly
    # ---------------------------------------------------------------------
    @testset "Functional APIs: arimoto_te, UQ, Threshold Profiles, Directional & SeasonalAnomalyShift" begin
        rng = MersenneTwister(42)
        n = 500
        x = zeros(n); y_pos = zeros(n); y_neg = zeros(n); y_tail = zeros(n)
        for t in 2:n
            x[t] = 0.5 * x[t - 1] + randn(rng)
            y_pos[t] = 0.3 * y_pos[t - 1] + 0.85 * x[t - 1] + 0.4 * randn(rng)
            y_neg[t] = 0.3 * y_neg[t - 1] - 0.85 * x[t - 1] + 0.4 * randn(rng)
            # Tail-only trigger: x only triggers extreme spikes (> 4) when x[t-1] > 1.2
            base_val = 0.2 * y_tail[t - 1] + 0.5 * randn(rng)
            y_tail[t] = x[t - 1] > 1.2 ? (5.0 + abs(randn(rng))) : base_val
        end

        # 1. arimoto_te across q < 1, q = 1, and q > 1
        for q in (0.5, 1.0, 2.0)
            r = arimoto_te(x, y_pos; q = q, h = 1, nboot = 99, bidirectional = true, rng = MersenneTwister(11))
            @test r.effective_te > 0.10
            @test r.pvalue < 0.05
            @test r.net_effective_te > 0.05
        end

        # 2. te_uncertainty with estimator = :arimoto
        ua = te_uncertainty(x, y_pos; q = 0.5, h = 1, estimator = :arimoto,
                            method = BlockBayesianBootstrap(25), n_draws = 150, rng = MersenneTwister(12))
        @test ua.te > 0.10 && ua.ci_low > 0.0 && ua.p_directional > 0.90

        # 3. exceedance_te & threshold_profile
        ex_hi = exceedance_te(x, y_tail, 3.5; q = 1.0, h = 1, nboot = 99, rng = MersenneTwister(13))
        @test ex_hi.effective_te > 0.15 && ex_hi.pvalue < 0.05

        prof = threshold_profile(x, y_tail, [-0.3, 0.3, 3.5]; q = 1.0, h = 1, nboot = 99, rng = MersenneTwister(14))
        @test length(prof.thresholds) == 3
        @test all(v -> isfinite(v) && 0.0 <= v <= 1.0 + 1e-12, prof.normalised)
        @test prof.normalised[3] > prof.normalised[1] # peak information is in the upper tail!
        @test prof.p_adj[3] < 0.05
        @test all(isfinite, prof.share)

        # Exact CLAIM-034 share ∈ [0, 1] when E_u is a function of the total target (PreEncoded states 1:5)
        y_disc = [clamp(round(Int, y_pos[t] + 3.0), 1, 5) for t in 1:n]
        prof_disc = threshold_profile(x, y_disc, [2, 3, 4]; q = 1.0, h = 1,
                                      encoder = QuantileBins(3), encoder_y = PreEncoded(),
                                      nboot = 49, rng = MersenneTwister(14))
        @test all(v -> isfinite(v) && 0.0 <= v <= 1.0 + 1e-12, prof_disc.share)

        prof_q05 = threshold_profile(x, y_tail, [-0.3, 3.5]; q = 0.5, h = 1, nboot = 49, rng = MersenneTwister(15))
        @test all(isnan, prof_q05.share) # share is undefined (NaN) for q != 1 (CLAIM-025/036)

        # 4. directional_te recovers exact +1 / -1 signs and null calibration
        d_pos = directional_te(x, y_pos; h = 1, nboot = 99, rng = MersenneTwister(16))
        d_neg = directional_te(x, y_neg; h = 1, nboot = 99, rng = MersenneTwister(17))
        d_ind = directional_te(randn(MersenneTwister(18), n), y_pos; h = 1, nboot = 99, rng = MersenneTwister(19))
        @test d_pos.sign == 1 && d_pos.direction > 0.0 && d_pos.pvalue < 0.05
        @test d_neg.sign == -1 && d_neg.direction < 0.0 && d_neg.pvalue < 0.05
        @test d_ind.pvalue > 0.05

        # NaN robustness under CircularShift surrogates (missing surveillance weeks)
        x_nan = copy(x); x_nan[[15, 120, 250]] .= NaN
        d_nan = directional_te(x_nan, y_pos; h = 1, surrogate = CircularShift(14), nboot = 49, rng = MersenneTwister(22))
        @test d_nan.sign == 1 && isfinite(d_nan.pvalue) && d_nan.pvalue < 0.05

        # 5. SeasonalAnomalyShift preserves exact per-season mean/SD and anomaly autocorrelation!
        n_yr = 5 * 52
        t_s = collect(1:n_yr)
        anom_true = zeros(n_yr)
        for t in 2:n_yr; anom_true[t] = 0.75 * anom_true[t - 1] + randn(rng); end
        x_seas = 10.0 .+ 5.0 .* sin.(2π .* t_s ./ 52.0) .+ anom_true
        xs_surr = generate_surrogate(SeasonalAnomalyShift(52; min_shift = 10), x_seas, MersenneTwister(20))
        for s in 1:52
            idxs = s:52:n_yr
            @test isapprox(mean(xs_surr[idxs]), mean(x_seas[idxs]); atol = 1e-12)
            @test isapprox(std(xs_surr[idxs]),  std(x_seas[idxs]);  atol = 1e-12)
        end
        # Re-extracted surrogate anomalies preserve high lag-1 autocorrelation
        a_surr = [xs_surr[t] - mean(xs_surr[mod1(t, 52):52:n_yr]) for t in 1:n_yr]
        @test cor(a_surr[1:(end - 1)], a_surr[2:end]) > 0.50

        # Integration inside renyi_te & arimoto_te
        r_sa = arimoto_te(x_seas, y_pos[1:n_yr]; q = 0.5, h = 1,
                          surrogate = SeasonalAnomalyShift(52; min_shift = 10),
                          nboot = 30, rng = MersenneTwister(21))
        @test isfinite(r_sa.pvalue) && r_sa.n_valid == 30
    end

    @testset "v0.6.0 Phase 1 + Phase 2 Arimoto, Threshold, Directional & Surrogate Regression Guards" begin
        rng = MersenneTwister(202606)
        x = randn(rng, 200); y = randn(rng, 200)

        # 1. P0-1: Strict argument & length validation (no unchecked @inbounds OOB reads)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; k = 0)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; l = 0)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; h = 0)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; target_lag = -1)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; τx = 0)
        @test_throws ArgumentError exceedance_te(x, y, 0.0; τy = 0)
        @test_throws ArgumentError exceedance_te(x, y, NaN)
        @test_throws DimensionMismatch exceedance_te(x[1:50], y, 0.0)
        @test_throws ArgumentError threshold_profile(x, y, [0.0]; h = 0)
        @test_throws DimensionMismatch threshold_profile(x[1:50], y, [0.0])
        @test_throws ArgumentError directional_te(x, y; h = 0)
        @test_throws ArgumentError directional_te(x, y; k = 0)
        @test_throws ArgumentError directional_te(x, y; l = 0)
        @test_throws ArgumentError directional_te(x, y; target_lag = -1)
        @test_throws ArgumentError directional_te(x, y; hac_lag = -1)
        @test_throws ArgumentError directional_te(x, y; surrogate = MarkovBlockBootstrap(1))
        @test_throws DimensionMismatch directional_te(x, y; z = x[1:50])

        # PreEncoded + continuous surrogate guard on exceedance_te & threshold_profile
        xi = rand(rng, 1:3, 200); yi = rand(rng, 1:3, 200)
        @test_throws ArgumentError exceedance_te(xi, yi, 2.0; encoder = PreEncoded(), surrogate = PhaseRandomize())
        @test_throws ArgumentError threshold_profile(xi, yi, [2.0]; encoder = PreEncoded(), surrogate = SeasonalAnomalyShift(20))

        # 2. P0-4: Reverse/contemporaneous sync null calibration in directional_te (continuous residualization)
        y_ar = zeros(Float64, 500)
        for t in 2:500; y_ar[t] = 0.9 * y_ar[t - 1] + randn(rng); end
        x_sync = y_ar .+ 0.3 .* randn(rng, 500)
        d_sync = directional_te(x_sync, y_ar; h = 1, nboot = 199, rng = MersenneTwister(901))
        @test d_sync.pvalue > 0.05
        @test abs(d_sync.direction) < 0.25

        # 3. P0-7: Exact deterministic coupling X_t = Y_{t+1} yields finite sign = +1, Wald > 0 / Inf, p < 0.05!
        y_bin = Float64.(rand(MersenneTwister(902), [1, 2], 200))
        x_det = vcat(y_bin[2:end], y_bin[1])
        d_det = directional_te(x_det, y_bin; h = 1, encoder_y = PreEncoded(),
                               surrogate = CircularShift(14), nboot = 99, rng = MersenneTwister(903))
        @test d_det.sign == 1 && d_det.direction > 0.0
        @test d_det.wald_stat > 100.0 && d_det.df >= 1
        @test isfinite(d_det.pvalue) && d_det.pvalue <= 0.05
        # Strictly balanced binary target -> identically constant positive product column -> Wald = Inf, sign = +1!
        y_bal = vcat(repeat([1.0, 1.0, 2.0, 2.0], 50), 1.0)
        x_bal = vcat(y_bal[2:end], y_bal[1])
        d_bal = directional_te(x_bal, y_bal; h = 1, encoder_y = PreEncoded(),
                               surrogate = CircularShift(14), nboot = 99, rng = MersenneTwister(903))
        @test d_bal.sign == 1 && d_bal.direction > 0.0
        @test isinf(d_bal.wald_stat) && d_bal.df >= 1
        @test isfinite(d_bal.pvalue) && d_bal.pvalue <= 0.05
        # Constant-nonzero matrix in hac_wald_stat returns Inf, while constant-zero returns 0.0
        @test isinf(hac_wald_stat(ones(20, 1)).statistic)
        @test hac_wald_stat(zeros(20, 1)).statistic == 0.0

        # 4. P0-8: threshold_profile matches exceedance_te identically on 1 threshold with PreEncoded zeros
        y_zero = Float64.(rand(MersenneTwister(904), [0, 1, 2, 3], 250))
        x_zero = Float64.(rand(MersenneTwister(905), [1, 2, 3], 250))
        ex1 = exceedance_te(x_zero, y_zero, 2.0; encoder = PreEncoded(), encoder_y = PreEncoded(),
                            surrogate = ConditionalShuffle(), nboot = 99, rng = MersenneTwister(906))
        tp1 = threshold_profile(x_zero, y_zero, [2.0]; encoder = PreEncoded(), encoder_y = PreEncoded(),
                                surrogate = ConditionalShuffle(), nboot = 99, rng = MersenneTwister(906))
        @test abs(tp1.te[1] - ex1.te) <= 1e-14
        @test abs(tp1.p_raw[1] - ex1.pvalue) <= 1e-14

        # 5. P0-6: CircularShift rejects degenerate < 2 admissible shifts; SeasonalAnomalyShift guards
        @test_throws ArgumentError generate_surrogate(CircularShift(14), collect(1:20), MersenneTwister(1))
        @test_throws ArgumentError generate_surrogate(CircularShift(10), collect(1:20), MersenneTwister(1))
        @test length(generate_surrogate(CircularShift(9), collect(1:20), MersenneTwister(1))) == 20
        @test_throws ArgumentError generate_surrogate(SeasonalAnomalyShift(52), randn(60), MersenneTwister(1))
        # Constant seasonal stratum keeps zero variance (not inflated by sd = 1.0)
        x_const = repeat([5.0, 10.0, 15.0, 20.0], 10)
        xs_c = generate_surrogate(SeasonalAnomalyShift(4; min_shift = 2), x_const, MersenneTwister(1))
        @test xs_c == x_const

        # 6. Numerical edge cases: extreme q = 1.7e308, mid_pit NaN target, weighted_arimoto_te negative weights
        pmf_u = [0.5 0.5; 0.25 0.75]
        h_ext = arimoto_conditional_entropy(pmf_u, 1.7e308; base = 2.0)
        @test isfinite(h_ext) && isapprox(h_ext, -log2(0.5 * (0.5 + 0.75)); atol = 1e-12)
        mp_nan = mid_pit([0.5 0.5; 0.5 0.5], [1.0, 2.0], [1.0, NaN])
        @test mp_nan[1] == 0.25 && isnan(mp_nan[2])
        @test_throws ArgumentError weighted_arimoto_te(xi, yi, vcat(-1.0, ones(199)); q = 0.5)
        @test_throws ArgumentError weighted_arimoto_te(xi, yi, ones(200); q = -0.5)

        # 7. mack_chain_ladder unidentified variance propagates NaN (not 0.0 SE!)
        C_unid = [
            100.0 200.0 250.0;
            110.0 220.0   NaN;
            120.0   NaN   NaN;
        ]
        mk_u = mack_chain_ladder(C_unid)
        @test isnan(mk_u.sigma2[2])
        @test isnan(mk_u.se[2]) && isnan(mk_u.se[3])
    end
end
