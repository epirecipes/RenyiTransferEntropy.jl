# Unit and statistical calibration tests for src/uncertainty.jl

using Test
using Random
using Statistics
using RenyiTransferEntropy

@testset "Nonparametric TE Uncertainty Quantification" begin
    @testset "Primitives: _digamma, gcopula_bias, bartlett_ess_ratio, weighted_renyi_entropy" begin
        # gcopula_bias: positive, decreasing in n, scaling accurately with base
        b_bits = gcopula_bias(100, 1; base = 2.0)
        b_nats = gcopula_bias(100, 1; base = MathConstants.e)
        @test b_bits > 0.0
        @test isapprox(b_bits * log(2.0), b_nats; atol = 1e-15)
        @test gcopula_bias(500, 1) < gcopula_bias(100, 1)
        @test gcopula_bias(100, 2) > gcopula_bias(100, 1)
        @test isnan(gcopula_bias(3, 1))
        @test_throws ArgumentError gcopula_bias(100, 0)

        # bartlett_ess_ratio: white noise near 1.0, strong AR(1) << 1.0
        rng = MersenneTwister(11)
        wn = randn(rng, 1000)
        @test bartlett_ess_ratio(wn) > 0.75
        ar = zeros(Float64, 1000)
        for t in 2:1000; ar[t] = 0.85 * ar[t - 1] + 0.4 * randn(rng); end
        @test bartlett_ess_ratio(ar) < 0.25
        @test bartlett_ess_ratio([NaN, 1.0, NaN]) == 1.0
        @test_throws ArgumentError bartlett_ess_ratio(wn; max_lag = -1)

        # weighted_renyi_entropy matches renyi_entropy to ~1 ULP for uniform/integer weights
        counts = [12, 25, 0, 8, 55]
        for q in (0.25, 0.5, 0.99999, 1.0, 1.00001, 2.0, 10.0)
            h1 = renyi_entropy(counts, sum(counts), q; base = 2.0)
            h2 = weighted_renyi_entropy(Float64.(counts), q; base = 2.0)
            @test abs(h1 - h2) <= 4 * eps(h1)
            # Scale invariance of weights
            h3 = weighted_renyi_entropy(3.7 .* Float64.(counts), q; base = 2.0)
            @test abs(h1 - h3) <= 8 * eps(h1)
        end
        @test_throws ArgumentError weighted_renyi_entropy([-1.0, 2.0], 1.0)
    end

    @testset "weighted_renyi_te & weighted_gcopula_te uniform parity & guards" begin
        rng = MersenneTwister(22)
        T = 300
        x = randn(rng, T)
        y = zeros(Float64, T); z = randn(rng, T)
        for t in 2:T; y[t] = 0.5 * y[t - 1] + 0.6 * x[t - 1] + 0.3 * z[t - 1] + 0.4 * randn(rng); end
        sx = encode(QuantileBins(3), x)
        sy = encode(QuantileBins(3), y)
        sz = encode(QuantileBins(3), z)

        for q in (0.5, 1.0, 2.0)
            r_raw, _ = raw_renyi_te(sx, sy; q = q, h = 1, base = 2.0)
            r_wt = weighted_renyi_te(sx, sy, ones(Float64, T); q = q, h = 1, base = 2.0)
            @test abs(r_raw - r_wt) <= 4 * eps(max(abs(r_raw), 1.0))

            rc_raw, _ = raw_conditional_renyi_te(sx, sy, sz; q = q, h = 1, base = 2.0)
            rc_wt = weighted_renyi_te(sx, sy, ones(Float64, T); q = q, h = 1, sz = sz, base = 2.0)
            @test abs(rc_raw - rc_wt) <= 8 * eps(max(abs(rc_raw), 1.0))
        end

        gx = rank_normal_scores(x); gy = rank_normal_scores(y); gz = rank_normal_scores(z)
        g_raw = gcopula_conditional_te(x, y; h = 1, base = 2.0, nboot = 0, regularization = 1e-6).te
        g_wt  = weighted_gcopula_te(gx, gy, nothing, ones(Float64, T); h = 1, base = 2.0, regularization = 1e-6)
        @test abs(g_raw - g_wt) <= 1e-13
        gc_raw_z = gcopula_conditional_te(x, y, z; h = 1, base = 2.0, nboot = 0, regularization = 1e-6).te
        gc_wt_z  = weighted_gcopula_te(gx, gy, gz, ones(Float64, T); h = 1, base = 2.0, regularization = 1e-6)
        @test abs(gc_raw_z - gc_wt_z) <= 1e-13

        @test_throws DimensionMismatch weighted_renyi_te(sx, sy, ones(Float64, 5))
        @test_throws ArgumentError SeasonBlockBootstrap(1)
        @test_throws ArgumentError BlockBayesianBootstrap(1)
    end

    @testset "te_uncertainty & gcopula_te_uncertainty on coupled vs uncoupled dynamics" begin
        rng = MersenneTwister(33)
        T = 520
        x = zeros(Float64, T); y = zeros(Float64, T); y_indep = zeros(Float64, T)
        for t in 2:T
            seas = 0.5 * sin(2π * t / 52.0)
            x[t] = 0.65 * x[t - 1] + seas + 0.5 * randn(rng)
            y[t] = 0.55 * y[t - 1] + seas + 0.55 * x[t - 1] + 0.45 * randn(rng)
            y_indep[t] = 0.55 * y_indep[t - 1] + seas + 0.5 * randn(rng)
        end
        xa = seasonal_anomaly(x; period = 52.0, harmonics = 2)
        ya = seasonal_anomaly(y; period = 52.0, harmonics = 2)
        yi = seasonal_anomaly(y_indep; period = 52.0, harmonics = 2)

        # Auto interval selects :pivotal across all discrete orders (Exp 17 calibration)
        u05 = te_uncertainty(xa, ya; q = 0.5, h = 1, method = BlockBayesianBootstrap(52),
                             n_draws = 120, rng = MersenneTwister(101))
        u10 = te_uncertainty(xa, ya; q = 1.0, h = 1, method = SeasonBlockBootstrap(52),
                             n_draws = 120, rng = MersenneTwister(101))
        @test u05.interval_method == :pivotal
        @test u10.interval_method == :pivotal
        @test u05.ci_low < u05.ci_high
        @test u10.ci_low < u10.ci_high
        @test u10.p_directional > 0.90
        @test u10.net_te > 0.0

        # Reproducibility with identical RNG
        u10_dup = te_uncertainty(xa, ya; q = 1.0, h = 1, method = SeasonBlockBootstrap(52),
                                 n_draws = 120, rng = MersenneTwister(101))
        @test u10.draws == u10_dup.draws

        # Gaussian-copula UQ: high PIP, valid Block-BCa, and directional certainty on coupled pair; low PIP on independent pair
        gc_c = gcopula_te_uncertainty(xa, ya; h = 1, n_draws = 120, rng = MersenneTwister(202))
        gc_u = gcopula_te_uncertainty(xa, yi; h = 1, n_draws = 120, rng = MersenneTwister(202))
        @test gc_c.pip > 0.99
        @test gc_c.p_directional > 0.95
        @test gc_c.ci_fisher[1] > 0.0
        @test gc_c.ci_bca[1] > 0.0 && gc_c.ci_bca[1] < gc_c.ci_bca[2]
        @test isfinite(gc_c.bca_z0) && isfinite(gc_c.bca_acceleration)
        @test gc_c.te_bias_corrected < gc_c.te
        @test gc_u.pip < 0.50

        # Gap-preserving NaN handling
        xa_nan = copy(xa); xa_nan[40:55] .= NaN
        gc_nan = gcopula_te_uncertainty(xa_nan, ya; h = 1, n_draws = 60, rng = MersenneTwister(203))
        @test isfinite(gc_nan.te) && isfinite(gc_nan.pip) && gc_nan.n_valid < gc_c.n_valid
    end

    @testset "pairwise_te_uncertainty & uncertainty_screen_predictors" begin
        rng = MersenneTwister(44)
        T = 416; M = 4
        Y = zeros(Float64, T, M)
        # Hub 1 drives 2 -> 3; 4 is independent noise
        for t in 2:T
            Y[t, 1] = 0.6 * Y[t - 1, 1] + 0.6 * randn(rng)
            Y[t, 2] = 0.5 * Y[t - 1, 2] + 0.65 * Y[t - 1, 1] + 0.45 * randn(rng)
            Y[t, 3] = 0.5 * Y[t - 1, 3] + 0.55 * Y[t - 1, 2] + 0.45 * randn(rng)
            Y[t, 4] = 0.6 * Y[t - 1, 4] + 0.6 * randn(rng)
        end
        pw = pairwise_te_uncertainty(Y; names = ["Hub", "Mid", "Sink", "Noise"],
                                     mode = :gcopula, h = 1, top_k = 2, n_draws = 100,
                                     rng = MersenneTwister(303))
        @test pw.pip[1, 2] > 0.99
        @test pw.pip[2, 3] > 0.99
        @test pw.pip[4, 1] < 0.50
        @test pw.p_directional[1, 2] > 0.95
        @test pw.top_k_stability[1, 2] > 0.85
        @test pw.net_outflow[1] > pw.net_outflow[3]

        # Discrete pairwise uncertainty
        pw_d = pairwise_te_uncertainty(Y; mode = :discrete, q = 0.5, h = 1, top_k = 2,
                                       n_draws = 60, rng = MersenneTwister(304))
        @test isfinite(pw_d.te[1, 2]) && isfinite(pw_d.ci_low[1, 2])

        # Uncertainty-aware screening picks Hub (1) as top predictor of Mid (2) with high PIP weight
        sc_pip = uncertainty_screen_predictors(Y, 2; mode = :pip, top_k = 2, h = 1, rng = MersenneTwister(305))
        @test sc_pip.indices[1] == 1
        @test sc_pip.weights[1] > 0.99
        sc_lcb = uncertainty_screen_predictors(Y, 2; mode = :lcb_renyi, q = 0.5, top_k = 2, h = 1,
                                               n_draws = 60, rng = MersenneTwister(306))
        @test sc_lcb.indices[1] == 1
    end

    @testset "Bayesian Context Trees (fit_bct & bct_te_uncertainty)" begin
        # Variable-memory lag-2 coupling: Y_t depends on X_{t-2} and Y_{t-1}
        rng = MersenneTwister(55)
        T = 600
        sx = Vector{Int}(undef, T); sy = Vector{Int}(undef, T); sz_null = rand(rng, 1:3, T)
        sx[1] = 1; sx[2] = 2; sy[1] = 1; sy[2] = 2
        for t in 3:T
            sx[t] = rand(rng) < 0.45 ? sx[t - 1] : rand(rng, 1:3)
            u = rand(rng)
            sy[t] = u < 0.58 ? mod1(sx[t - 2] + 1, 3) : (u < 0.80 ? sy[t - 1] : rand(rng, 1:3))
        end

        m = fit_bct(sy; depth = 2)
        @test m.alphabet_size == 3 && m.n_obs == T - 2
        @test isfinite(m.log_marginal_likelihood) && 0.0 < m.map_posterior <= 1.0
        @test_throws ArgumentError fit_bct([1, 2]; depth = 3)
        @test_throws ArgumentError fit_bct([0, 1, 2]; depth = 1)

        # Coupled BCT discovers lag-2 causal coupling with PIP ≈ 1.0 and positive CI
        b_xy = bct_te_uncertainty(sx, sy; q = 1.0, h = 1, max_lag = 3, encoder = PreEncoded(),
                                  n_draws = 150, bidirectional = true, rng = MersenneTwister(401))
        @test b_xy.log_bf10 > 15.0
        @test b_xy.pip > 0.9999
        @test b_xy.ci_low > 0.15 && b_xy.ci_low < b_xy.te_mean < b_xy.ci_high
        @test b_xy.reverse_pip < 0.95
        @test b_xy.p_directional > 0.95

        # Rényi q = 0.5 BCT works cleanly and stays finite
        b_q05 = bct_te_uncertainty(sx, sy; q = 0.5, h = 1, max_lag = 2, encoder = PreEncoded(),
                                   n_draws = 100, bidirectional = false, rng = MersenneTwister(402))
        @test isfinite(b_q05.te_mean) && b_q05.ci_low < b_q05.ci_high

        # Independent noise yields negative disjoint log_bf10 -> low PIP (P0-2!)
        b_null = bct_te_uncertainty(sz_null, sy; q = 1.0, h = 1, max_lag = 2, encoder = PreEncoded(),
                                    n_draws = 100, bidirectional = false, rng = MersenneTwister(403))
        @test b_null.log_bf10 < -1.0
        @test b_null.pip < 0.30
        @test b_null.te_mean < 0.05
    end

    @testset "v0.6.0 Phase 1 + Phase 2 UQ & BCT Regression Guards" begin
        # 1. P0-2: BCT disjoint X-inclusion BF/PIP -> 0 on BOTH i.i.d. and Markov-1 nulls!
        # Use n = 1200 (and median over 3 seeds) so test is invariant to Julia 1.10 vs 1.13 RNG streams
        iid_lbfs = Float64[]; iid_pips = Float64[]
        m1_lbfs  = Float64[]; m1_pips  = Float64[]
        for seed in (777, 778, 779)
            rng = MersenneTwister(seed)
            s_iid_x = rand(rng, 1:3, 1200)
            s_iid_y = rand(rng, 1:3, 1200)
            b_iid = bct_te_uncertainty(s_iid_x, s_iid_y; q = 1.0, max_lag = 2, encoder = PreEncoded(),
                                       n_draws = 40, bidirectional = false, rng = MersenneTwister(seed + 10))
            push!(iid_lbfs, b_iid.log_bf10); push!(iid_pips, b_iid.pip)

            s_m1_y = Vector{Int}(undef, 1200); s_m1_y[1] = 1
            for t in 2:1200
                s_m1_y[t] = rand(rng) < 0.7 ? s_m1_y[t - 1] : rand(rng, 1:3)
            end
            b_m1 = bct_te_uncertainty(s_iid_x, s_m1_y; q = 1.0, max_lag = 2, encoder = PreEncoded(),
                                      n_draws = 40, bidirectional = false, rng = MersenneTwister(seed + 20))
            push!(m1_lbfs, b_m1.log_bf10); push!(m1_pips, b_m1.pip)
        end
        @test median(iid_lbfs) < -4.0
        @test median(iid_pips) < 0.05
        @test median(m1_lbfs) < -3.0
        @test median(m1_pips) < 0.10
        s_iid_x = rand(MersenneTwister(777), 1:3, 400)
        s_m1_y = Vector{Int}(undef, 400); s_m1_y[1] = 1
        let rng_m1 = MersenneTwister(778)
            for t in 2:400; s_m1_y[t] = rand(rng_m1) < 0.7 ? s_m1_y[t - 1] : rand(rng_m1, 1:3); end
        end

        # 2. P0-3: BCT at q != 1 uses leaf-invariant Arimoto entropy & no near-Shannon cancellation
        s_same = rand(MersenneTwister(780), 1:3, 300)
        b_near1 = bct_te_uncertainty(s_same, s_same; q = 1.0 + 2e-10, max_lag = 2, encoder = PreEncoded(),
                                     n_draws = 80, bidirectional = false, rng = MersenneTwister(781))
        @test b_near1.p_nonzero == 0.0
        @test b_near1.te_mean == 0.0

        # Arimoto BCT is strictly non-negative for q = 2.0 even under partial pruning
        b_q2 = bct_te_uncertainty(s_iid_x, s_m1_y; q = 2.0, max_lag = 2, encoder = PreEncoded(),
                                  n_draws = 80, bidirectional = false, rng = MersenneTwister(782))
        @test all(>=(0.0), b_q2.draws)

        # 3. BCT edge cases: beta < 0.5 empty-subtree MAP leaves, tiny alpha, large A = 55
        m_b01 = fit_bct(ones(Int, 10); depth = 2, beta = 0.1, alphabet_size = 2)
        @test m_b01.map_depth == 2 && m_b01.map_n_leaves == 4
        m_tiny_a = fit_bct([1, 2, 1, 2, 1, 2, 1, 2]; depth = 1, alpha = 1e-20)
        @test isfinite(m_tiny_a.log_marginal_likelihood)
        m_a55 = fit_bct(collect(1:55); depth = 1, alphabet_size = 55)
        @test isfinite(m_a55.log_marginal_likelihood) && 0.0 < m_a55.beta < 1.0

        # 4. P0-9: Reject < 2 informative blocks instead of silent 0-width CI
        x40 = randn(MersenneTwister(801), 40)
        y40 = randn(MersenneTwister(802), 40)
        @test_throws ArgumentError te_uncertainty(x40, y40; method = BlockBayesianBootstrap(52), n_draws = 20)
        @test_throws ArgumentError gcopula_te_uncertainty(x40, y40; method = BlockBayesianBootstrap(52), n_draws = 20)
        @test_throws ArgumentError pairwise_te_uncertainty(hcat(x40, y40); method = BlockBayesianBootstrap(52), n_draws = 20)
        # Missing tail leaving valid transitions in only 1 block also throws
        x100 = randn(MersenneTwister(803), 100); y100 = randn(MersenneTwister(804), 100)
        y100[40:end] .= NaN
        @test_throws ArgumentError te_uncertainty(x100, y100; method = BlockBayesianBootstrap(50), n_draws = 20)
        @test_throws ArgumentError gcopula_te_uncertainty(x100, y100; method = BlockBayesianBootstrap(50), n_draws = 20)

        # 5. P0-9: uncertainty_screen_predictors never returns target_idx when all scores are -Inf
        Y_nan = fill(NaN, 120, 4)
        sc_nan = uncertainty_screen_predictors(Y_nan, 2; mode = :pip, top_k = 3, method = BlockBayesianBootstrap(30))
        @test isempty(sc_nan.indices)
        @test !(2 in sc_nan.indices)
        @test_throws ArgumentError uncertainty_screen_predictors(randn(120, 4), 2; top_k = 0, method = BlockBayesianBootstrap(30))

        # 6. Numerical stability: extreme weights, extreme q, scale-invariant ESS, constant target
        @test isapprox(weighted_renyi_entropy([1e308, 1e308], 1.0; base = 2.0), 1.0; atol = 1e-12)
        @test isapprox(weighted_renyi_entropy([1e308, 1e308], 1e308; base = 2.0), 1.0; atol = 1e-12)
        @test isapprox(renyi_entropy([5, 5], 10, 1e308; base = 2.0), 1.0; atol = 1e-12)
        ar = zeros(Float64, 300)
        rng_ar = MersenneTwister(805)
        for t in 2:300; ar[t] = 0.85 * ar[t - 1] + 0.4 * randn(rng_ar); end
        @test isapprox(bartlett_ess_ratio(ar), bartlett_ess_ratio(1e-12 .* ar); atol = 1e-12)

        # Constant target in gcopula_te_uncertainty: no SingularException
        gc_const = gcopula_te_uncertainty(randn(MersenneTwister(806), 120), ones(120);
                                          method = BlockBayesianBootstrap(30), n_draws = 30, rng = MersenneTwister(807))
        @test gc_const.te == 0.0 && gc_const.partial_cor == 0.0 && isfinite(gc_const.pip)

        # Degenerate all-equal draws in block_bca_interval -> z0 == 0.0
        bca_deg = block_bca_interval(0.0, zeros(50), zeros(5))
        @test bca_deg.low == 0.0 && bca_deg.high == 0.0 && bca_deg.z0 == 0.0 && bca_deg.acceleration == 0.0

        # 7. te_uncertainty reverse swaps k <-> l when k != l
        x200 = randn(MersenneTwister(808), 200); y200 = randn(MersenneTwister(809), 200)
        u_kl = te_uncertainty(x200, y200; k = 2, l = 1, method = BlockBayesianBootstrap(40),
                              n_draws = 30, bidirectional = true, rng = MersenneTwister(810))
        u_rev = te_uncertainty(y200, x200; k = 1, l = 2, method = BlockBayesianBootstrap(40),
                               n_draws = 30, bidirectional = false, rng = MersenneTwister(811))
        @test abs(u_kl.reverse_te - u_rev.te) <= 1e-14

        # 8. pairwise_te_uncertainty: unbiased top_k_stability on tied/constant matrix & discrete :auto == :pivotal
        pw_const = pairwise_te_uncertainty(ones(120, 4); mode = :gcopula, top_k = 3,
                                           method = BlockBayesianBootstrap(30), n_draws = 30, rng = MersenneTwister(812))
        off_diag = [pw_const.top_k_stability[i, j] for i in 1:4, j in 1:4 if i != j]
        @test all(v -> isapprox(v, 3.0 / 12.0; atol = 1e-12), off_diag)
        @test_throws ArgumentError pairwise_te_uncertainty(randn(120, 3); interval = :bogus, method = BlockBayesianBootstrap(30))
        @test_throws ArgumentError pairwise_te_uncertainty(randn(120, 3); top_k = 0, method = BlockBayesianBootstrap(30))

        # 9. fit_ridge(standardize=false) respects differential predictor weighting (P0-5)
        Xr = randn(MersenneTwister(813), 100, 2)
        yr = 0.5 .* Xr[:, 1] .+ 0.5 .* Xr[:, 2] .+ 0.1 .* randn(MersenneTwister(814), 100)
        Xw = hcat(Xr[:, 1] .* sqrt(1.0), Xr[:, 2] .* sqrt(0.05))
        m_std   = fit_ridge(Xw, yr; λ = 10.0, standardize = true)
        m_unstd = fit_ridge(Xw, yr; λ = 10.0, standardize = false)
        @test abs(predict_ridge(m_std, Xw)[1] - predict_ridge(fit_ridge(Xr, yr; λ = 10.0, standardize = true), Xr)[1]) < 1e-12
        @test abs(predict_ridge(m_unstd, Xw)[1] - predict_ridge(m_std, Xw)[1]) > 1e-2
    end
end
