using Test
using Random
using Statistics
using RenyiTransferEntropy

@testset "RenyiTransferEntropy.jl" begin

    @testset "Module Export Hygiene" begin
        for sym in names(RenyiTransferEntropy)
            @test isdefined(RenyiTransferEntropy, sym)
        end
        @test !isdefined(RenyiTransferEntropy, :ForecastBacktestResult)
    end

    @testset "Rényi Entropy Mathematical Identities & Numerical Stability" begin
        counts_unif = Dict(1 => 25, 2 => 25, 3 => 25, 4 => 25)
        for q in [0.2, 0.5, 0.999999, 1.0, 1.000001, 2.0, 5.0, 1100.0]
            @test isapprox(renyi_entropy(counts_unif, 100, q; base=2.0), 2.0; atol=1e-9)
        end

        # Regression: large order q = 1100 must NOT underflow to Inf (P0-9)
        @test isapprox(renyi_entropy([1, 1], 2, 1100; base=2.0), 1.0; atol=1e-12)
        @test isapprox(renyi_entropy([1, 1], 2, 1.0 + 1e-8; base=2.0), 1.0; atol=1e-9)
        @test isapprox(renyi_entropy([1, 1], 2, 1.0 - 1e-8; base=2.0), 1.0; atol=1e-9)

        # Input validation
        @test_throws ArgumentError renyi_entropy([1, 1], 2, 0.0)
        @test_throws ArgumentError renyi_entropy([1, 1], 2, -1.0)
        @test_throws ArgumentError renyi_entropy([1, 1], 2, 1.0; base=1.0)
        @test_throws ArgumentError renyi_entropy([1, 1], 5, 1.0) # sum mismatch
        @test_throws ArgumentError renyi_entropy([-1, 3], 2, 1.0)

        counts_skew = Dict(1 => 70, 2 => 20, 3 => 8, 4 => 2)
        h_shannon = renyi_entropy(counts_skew, 100, 1.0; base=2.0)
        h_lo = renyi_entropy(counts_skew, 100, 1.0 - 1e-6; base=2.0)
        h_hi = renyi_entropy(counts_skew, 100, 1.0 + 1e-6; base=2.0)
        @test isapprox(h_shannon, h_lo; atol=1e-5)
        @test isapprox(h_shannon, h_hi; atol=1e-5)

        qs = [0.25, 0.5, 1.0, 1.5, 2.0, 4.0]
        hs = [renyi_entropy(counts_skew, 100, q; base=2.0) for q in qs]
        for i in 1:(length(hs) - 1)
            @test hs[i] > hs[i + 1]
        end
    end

    @testset "Exact Analytical TE, NaN Guard & ConditionalShuffle Calibration" begin
        rng = MersenneTwister(1234)
        n = 4000
        sx = rand(rng, 1:2, n)
        sy = vcat(rand(rng, 1:2, 1), sx[1:(n - 1)])

        for q in [0.5, 1.0, 1.5, 2.0]
            te_xy, neff = raw_renyi_te(sx, sy; q=q, k=1, l=1, h=1)
            te_yx, _ = raw_renyi_te(sy, sx; q=q, k=1, l=1, h=1)
            @test neff == n - 1
            @test isapprox(te_xy, 1.0; atol=0.03)
            @test abs(te_yx) < 0.02
        end

        # Regression (P0-1): undefined / NaN TE MUST return p = NaN, never p = 1/(B+1)
        r_nan = renyi_te([0, 0, 0, 1], [1, 2, 1, 2]; encoder=PreEncoded(),
                         surrogate=MarkovBlockBootstrap(1), nboot=99, rng=MersenneTwister(1))
        @test r_nan.n_eff == 0
        @test isnan(r_nan.te)
        @test isnan(r_nan.pvalue)
        @test r_nan.n_valid == 0

        # Regression (P0-2): exact conditional independence counterexample at q = 2
        # 1) Exact 16-element vector: raw JKS T_1 = 0, raw JKS T_2 = log2(10/9) = +0.1520 bits
        x_16 = [ones(Int, 6); 2; 2; ones(Int, 8)]
        y_16 = [ones(Int, 12); 1; 2; 1; 2]
        z_16 = [ones(Int, 4); fill(2, 12)]
        t1_ci, _ = raw_conditional_renyi_te(x_16, y_16, z_16; h=8, q=1.0)
        t2_ci, _ = raw_conditional_renyi_te(x_16, y_16, z_16; h=8, q=2.0)
        @test abs(t1_ci) < 1e-12
        @test isapprox(t2_ci, log2(10 / 9); atol=1e-10)

        # 2) Large-sample exact conditional independence (Y[t+1] ⟂ X[t] | Z[t], Y[t] constant):
        #    When Z=1: X=1, Y_fut=1 (deterministic); when Z=2: X, Y_fut indep uniform {1,2}.
        #    Unconditional IIDShuffle rejects spuriously, while ConditionalShuffle() centers at 0!
        rng_ci = MersenneTwister(42)
        n_ci = 600
        z_ci = rand(rng_ci, 1:2, n_ci)
        x_ci = [z_ci[t] == 1 ? 1 : rand(rng_ci, 1:2) for t in 1:n_ci]
        y_ci = [t == 1 ? 1 : (z_ci[t - 1] == 1 ? 1 : rand(rng_ci, 1:2)) for t in 1:n_ci]
        # Condition on z_ci (using k=1 with y_ci and z_ci): raw q=2 is > 0, ConditionalShuffle calibrates!
        r_ci_cond = conditional_renyi_te(x_ci, y_ci, z_ci; h=1, q=2.0, encoder=PreEncoded(),
                                         surrogate=ConditionalShuffle(), nboot=120, rng=MersenneTwister(7))
        @test r_ci_cond.te > 0.05
        @test abs(r_ci_cond.effective_te) < 0.03
        @test r_ci_cond.pvalue > 0.10

        # Conditional RTE blocks common-cause confounding: Z[t] -> X[t] and Z[t] -> Y[t+1]
        sz = rand(rng, 1:2, n)
        sx_conf = [rand(rng) < 0.9 ? sz[t] : 3 - sz[t] for t in 1:n]
        sy_conf = vcat([1], [rand(rng) < 0.9 ? sz[t] : 3 - sz[t] for t in 1:(n - 1)])
        te_uncond = raw_renyi_te(sx_conf, sy_conf; q=0.75)[1]
        te_cond = raw_conditional_renyi_te(sx_conf, sy_conf, sz; q=0.75)[1]
        @test te_uncond > 0.20
        @test abs(te_cond) < 0.02

        # Regression (P0-5): negative/zero lag validation before @inbounds
        @test_throws ArgumentError raw_renyi_te([1, 2, 1, 2], [2, 1, 2, 1]; l=2, τx=-1)
        @test_throws ArgumentError raw_renyi_te([1, 2, 1, 2], [2, 1, 2, 1]; k=2, τy=0)
        @test_throws ArgumentError raw_conditional_renyi_te([1, 2, 1], [1, 2, 1], [1, 1, 2]; m=0)
        @test_throws ArgumentError raw_conditional_renyi_te([1, 2, 1], [1, 2, 1], [1, 1, 2]; τz=-2)
        @test_throws ArgumentError renyi_te([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]; nboot=-5)
    end

    @testset "Target Reporting Lag Alignment" begin
        rng = MersenneTwister(99)
        n = 1500
        sx = rand(rng, 1:3, n)
        sy = ones(Int, n)
        for t in 1:(n - 2)
            sy[t + 2] = sx[t]
        end
        res = renyi_te(sx, sy; q=0.5, h=2, target_lag=3, encoder=PreEncoded(),
                       surrogate=ConditionalShuffle(), nboot=50, rng=MersenneTwister(1))
        @test res.target_lag == 3
        @test res.effective_te > 1.2
        @test res.pvalue < 0.05
    end

    @testset "Discretizers, Calendar Surrogates & Spectral Preservation" begin
        x = [0.0, 0.0, 0.0, 1.0, 2.0, 5.0, 10.0, NaN, 20.0, 0.0]
        sh = encode(HurdleBins(2), x)
        @test sh[1] == 1 && sh[2] == 1 && sh[3] == 1 && sh[10] == 1
        @test sh[8] == 0
        @test all(in((2, 3)), sh[[4, 5, 6, 7, 9]])

        # Missing support & UniformBins
        xm = Union{Missing, Float64}[1.0, 2.0, missing, 4.0, 5.0, 6.0]
        su = encode(UniformBins(3), xm)
        @test su[3] == 0 && su[1] == 1 && su[6] == 3
        @test_throws ArgumentError apply_edges([2.0, 1.0], [1.0, 2.0])
        @test_throws ArgumentError encode(PreEncoded(), [1.5, 2.0])

        sq = encode(QuantileBins([0.1, 0.9]), collect(1.0:100.0))
        @test count(==(1), sq) == 10 && count(==(3), sq) == 10
        @test_throws ArgumentError QuantileBins(Float64[])
        @test_throws ArgumentError QuantileBins([0.5, 0.5])

        so = encode(OrdinalPattern(3, 1), [1.0, 2.0, 3.0, 2.0, 1.0])
        @test so[1] == 0 && so[2] == 0 && so[3] != so[5]

        # Period-locked SeasonalShift & calendar-aligned BlockShuffle (P0-3)
        rng = MersenneTwister(7)
        # 4 full years + 16-week trailing partial year (1108 mod 52 = 16 pattern)
        cal_sig = [sin(2π * t / 52.0) for t in 1:(4 * 52 + 16)]
        s_seas = generate_surrogate(SeasonalShift(52), cal_sig, rng)
        s_blk = generate_surrogate(BlockShuffle(52), cal_sig, rng)
        @test isapprox(s_seas, cal_sig; atol=1e-12) # exact period-locked phase preservation!
        @test isapprox(s_blk, cal_sig; atol=1e-12)  # full-year permutation + fixed partial tail!

        # MarkovBlockBootstrap preserves missing-state mask
        s_gap = [1, 2, 0, 0, 1, 2, 2, 1, 0, 2, 1, 2]
        s_mk = generate_surrogate(MarkovBlockBootstrap(1), s_gap, rng)
        @test findall(==(0), s_mk) == findall(==(0), s_gap)
        @test_throws ArgumentError generate_surrogate(MarkovBlockBootstrap(1), randn(rng, 20), rng)
        @test_throws ArgumentError renyi_te([1, 2, 1, 2, 1], [2, 1, 2, 1, 2];
                                            encoder=PreEncoded(), surrogate=PhaseRandomize(), nboot=5)

        # PhaseRandomize preserves mean, variance, and exact DFT magnitudes for odd & even lengths
        for m in (64, 65)
            xc = sin.(range(0, 8π; length=m)) .+ 0.3 .* randn(rng, m)
            xp = generate_surrogate(PhaseRandomize(), xc, rng)
            @test isapprox(mean(xc), mean(xp); atol=1e-10)
            @test isapprox(var(xc), var(xp); atol=1e-10)
            # Verify per-frequency amplitude preservation via direct DFT
            spec_c = RenyiTransferEntropy._fit_phase_spectrum(xc)
            spec_p = RenyiTransferEntropy._fit_phase_spectrum(xp)
            @test isapprox(spec_c.amps, spec_p.amps; atol=1e-8)
        end
    end

    @testset "Synthetic Benchmarks, Scanning, Design Guards & Binary GBM" begin
        sim = simulate_two_patch_epidemic(; ndays=300, lag=4, coupling=0.25, seed=11)
        res = renyi_te(sim.patchA, sim.patchB; q=0.5, h=4, encoder=HurdleBins(3),
                       surrogate=ConditionalShuffle(), nboot=80, bidirectional=true, rng=MersenneTwister(11))
        @test res.effective_te > 0.0 && res.net_effective_te > 0.0

        prof = scan_qh(sim.patchA, sim.patchB; qs=[0.5, 1.0], hs=[2, 4, 6],
                       encoder=QuantileBins(3), surrogate=IIDShuffle(), nboot=30, rng=MersenneTwister(2))
        @test size(prof.effective_te) == (2, 3)

        # pairwise_te_matrix & screen_predictors
        Xmat = hcat(sim.patchA, sim.patchB, randn(MersenneTwister(5), length(sim.patchA)))
        pw = pairwise_te_matrix(Xmat; names=["A", "B", "N"], q=1.0, h=4,
                                encoder=QuantileBins(3), nboot=20, rng=MersenneTwister(6))
        @test pw.effective_te[1, 2] > pw.effective_te[2, 1]
        @test_throws DimensionMismatch pairwise_te_matrix(Xmat; names=["only_one"])

        scr = screen_predictors(Xmat[:, [1, 3]], sim.patchB; names=["A", "N"], q=1.0, h=4,
                                encoder=QuantileBins(3), nboot=20, rng=MersenneTwister(7))
        @test scr[1].name == "A"

        # build_lagged_design negative-lag guard (P0-5)
        @test_throws ArgumentError build_lagged_design(1:10, nothing; h=1, ar_lags=[-1])
        @test_throws ArgumentError build_lagged_design(1:10, randn(10, 2); h=1, x_lags=[-2])
        @test_throws DimensionMismatch build_lagged_design(1:10, randn(5, 2); h=1)

        # Ridge, GAM-Ridge & GBM (including binary GBM regression test P0-7!)
        rng = MersenneTwister(3)
        X = randn(rng, 180, 4)
        y = 2.0 .+ 2.5 .* X[:, 1] .- 1.5 .* (X[:, 2].^2) .+ 0.1 .* randn(rng, 180)
        m_lin = fit_ridge(X[1:140, :], y[1:140]; λ=0.5)
        m_gam = fit_gam_ridge(X[1:140, :], y[1:140]; λ=0.5)
        m_gbm = fit_gbm(X[1:140, :], y[1:140]; n_trees=100, lr=0.08, max_depth=2, min_leaf=6, rng=MersenneTwister(4))
        @test mse(y[141:180], predict_gam_ridge(m_gam, X[141:180, :])) < mse(y[141:180], predict_ridge(m_lin, X[141:180, :])) * 0.5
        @test mse(y[141:180], predict_gbm(m_gbm, X[141:180, :])) < mse(y[141:180], predict_ridge(m_lin, X[141:180, :])) * 0.5
        @test_throws DimensionMismatch predict_ridge(m_lin, randn(5, 3))
        @test_throws DimensionMismatch predict_gam_ridge(m_gam, randn(5, 3))
        @test_throws DimensionMismatch predict_gbm(m_gbm, randn(5, 3))

        # Regression (P0-7): binary feature must NOT be ignored by fit_gbm
        xb = repeat([0.0, 1.0], 50)
        Xb = reshape(xb, :, 1)
        m_bin = fit_gbm(Xb, xb; n_trees=80, lr=0.1, max_depth=1, subsample=1.0, rng=MersenneTwister(1))
        @test mse(xb, predict_gbm(m_bin, Xb)) < 0.01

        # Differential ridge shrinkage via feature_weights
        fw = [1.0, 0.25, 0.0, 4.0]
        m_fw = fit_ridge(X[1:140, :], y[1:140]; λ=10.0, feature_weights=fw)
        @test m_fw.coef[3] == 0.0
        # Exact equivalence to manual training standardization + sqrt.(fw) scaling + standardize=false
        Ztr_man, Zte_man, _, _ = zscore_fit_transform(X[1:140, :], X[141:180, :])
        Ztr_w = Ztr_man .* sqrt.(fw)'
        Zte_w = Zte_man .* sqrt.(fw)'
        m_man = fit_ridge(Ztr_w, y[1:140]; λ=10.0, standardize=false)
        @test isapprox(predict_ridge(m_fw, X[141:180, :]), predict_ridge(m_man, Zte_w); atol=1e-12)
        @test isapprox(predict_ridge(fit_ridge(X[1:140, :], y[1:140]; λ=5.0, feature_weights=ones(4)), X[141:180, :]),
                       predict_ridge(fit_ridge(X[1:140, :], y[1:140]; λ=5.0), X[141:180, :]); atol=1e-12)
        @test_throws DimensionMismatch fit_ridge(X[1:140, :], y[1:140]; feature_weights=[1.0, 1.0])
        @test_throws ArgumentError fit_ridge(X[1:140, :], y[1:140]; feature_weights=[1.0, -0.5, 1.0, 1.0])

        # Multiple-testing adjustment: adjust_pvalues (vector + matrix + NaN preservation)
        pv = [0.005, 0.02, NaN, 0.04, 0.50]
        q_bh = adjust_pvalues(pv; method=:bh)
        @test isnan(q_bh[3])
        @test isapprox(q_bh[[1, 2, 4, 5]], [0.02, 0.04, 4 * 0.04 / 3, 0.50]; atol=1e-12)
        q_holm = adjust_pvalues(pv; method=:holm)
        @test isapprox(q_holm[[1, 2, 4, 5]], [0.02, 0.06, 0.08, 0.50]; atol=1e-12)
        q_by = adjust_pvalues(pv; method=:by)
        @test all(q_by[[1, 2, 4, 5]] .>= q_bh[[1, 2, 4, 5]] .- 1e-12)
        Pmat = [1.0 0.01 0.04; 0.20 1.0 NaN; 0.005 0.50 1.0]
        Qmat = adjust_pvalues(Pmat; method=:bh, ignore_diagonal=true)
        @test all(isnan, [Qmat[1, 1], Qmat[2, 2], Qmat[3, 3], Qmat[2, 3]])
        @test isapprox(Qmat[3, 1], 5 * 0.005; atol=1e-12)
        @test isapprox(Qmat[1, 2], 5 * 0.01 / 2; atol=1e-12)
        @test_throws ArgumentError adjust_pvalues([0.05, 1.5])
        @test_throws ArgumentError adjust_pvalues([0.05]; method=:unknown)

        # Extension stub guard
        @test_throws ErrorException associations_renyi_te(randn(rng, 50), randn(rng, 50))
    end

    @testset "Probabilistic Scoring Rules (scoringutils parity & guards)" begin
        s0 = fill(10.0, 100)
        sc = score_wis(s0, 10.0)
        @test isapprox(sc.wis, 0.0; atol=1e-12)
        @test sc.bias == 0.0 && sc.cov50 == 1.0 && sc.cov95 == 1.0
        @test isapprox(score_energy(fill(10.0, 100, 3), [10.0, 10.0, 10.0]), 0.0; atol=1e-12)

        # Non-degenerate analytical WIS check on 3-quantile symmetric grid [0.25, 0.50, 0.75]
        # Uniform samples 0..10 -> q25=2.5, q50=5.0, q75=7.5; obs y = 10.0 (above q75)
        # disp = (0.5/2)*(7.5-2.5) / 1.5 = 1.25/1.5; under = (0.5*5.0 + 2.5) / 1.5 = 5.0/1.5
        sc_nd = score_wis(collect(0.0:0.01:10.0), 10.0; probs=[0.25, 0.50, 0.75])
        @test isapprox(sc_nd.dispersion, 1.25 / 1.5; atol=1e-6)
        @test isapprox(sc_nd.underprediction, 5.0 / 1.5; atol=1e-6)
        @test isapprox(sc_nd.overprediction, 0.0; atol=1e-12)
        @test isapprox(sc_nd.bias, -1.0; atol=1e-12)

        # Invalid custom probs & non-finite scoring input guards
        @test_throws ArgumentError score_wis([0.0, 10.0], 5.0; probs=[0.25, 0.75])
        @test_throws ArgumentError score_wis([0.0, 10.0], 5.0; probs=[0.1, 0.5, 0.8])
        @test_throws ArgumentError score_presence([NaN], NaN)
        @test_throws ArgumentError score_trend([1.0], [1.0], NaN, 1.0)
        @test_throws ArgumentError score_energy([1.0 NaN; 2.0 3.0], [1.0, 2.0])

        # Presence (Hub floored & unclipped) and trend
        pr = score_presence(fill(5.0, 100), 3.0; p_floor=0.005)
        @test isapprox(pr.brier_score, 0.005^2; atol=1e-12)
        @test isapprox(pr.log_score, -log(0.995); atol=1e-12)
        pr0 = score_presence(fill(5.0, 100), 3.0; p_floor=0.0)
        @test isapprox(pr0.brier_score, 0.0; atol=1e-12)

        tr = score_trend(fill(12.0, 100), fill(10.0, 100), 12.0, 10.0; threshold=0.10, p_floor=0.005)
        @test tr.obs_class == 3 && tr.rps < 0.001
    end

    @testset "De-Waved RTE, Gaussian-Copula TE, Exact Mack (1993) & Renewal" begin
        rng = MersenneTwister(2026)
        n = 400
        t_grid = collect(1.0:n)
        z_wave = 50.0 .+ 35.0 .* sin.(2π .* t_grid ./ 60.0)
        x_local = zeros(n); y_local = zeros(n)
        for t in 2:n
            x_local[t] = 0.5 * x_local[t - 1] + randn(rng)
            y_local[t] = 0.4 * y_local[t - 1] + (t > 3 ? 0.75 * x_local[t - 3] : 0.0) + 0.5 * randn(rng)
        end
        x_obs = max.(0.0, z_wave .* exp.(0.25 .* x_local))
        y_obs = max.(0.0, z_wave .* exp.(0.25 .* y_local))
        w_obs = max.(0.0, z_wave .* exp.(0.25 .* (0.5 .* randn(rng, n))))

        # 1. dewaved_series, seasonal_anomaly & rank_normal_scores
        ux_ls = dewaved_series(x_obs, z_wave; mode=:log_share, smooth_window=3)
        ux_rs = dewaved_series(x_obs, z_wave; mode=:residual, smooth_window=1, causal_expanding=true)
        @test all(isfinite, ux_ls)
        @test all(isnan, ux_rs[1:5]) && all(isfinite, ux_rs[6:end]) # strict one-step-ahead warmup!
        sa = seasonal_anomaly(z_wave; period=60.0, harmonics=1)
        @test maximum(abs, sa) < 1e-10
        rn = rank_normal_scores([1.0, 2.0, NaN, 2.0, 10.0])
        @test isnan(rn[3]) && rn[2] == rn[4] && rn[1] < rn[2] < rn[5]

        # 2. dewaved_renyi_te overlap guard (P0-6) and local recovery
        @test_throws ArgumentError dewaved_renyi_te(x_obs, y_obs, z_wave; h=2, smooth_window=3)
        r_true = dewaved_renyi_te(x_obs, y_obs, z_wave; q=1.0, h=3, mode=:log_share, smooth_window=3,
                                  surrogate=CircularShift(14), nboot=80, bidirectional=true, rng=MersenneTwister(1))
        @test r_true.effective_te > 0.05 && r_true.pvalue < 0.05 && r_true.net_effective_te > 0.0

        # 3. gcopula_conditional_te recovers true lagged coupling and validates surrogate type
        @test_throws ArgumentError gcopula_conditional_te(x_obs, y_obs, z_wave; surrogate=MarkovBlockBootstrap(1))
        g_true = gcopula_conditional_te(x_obs, y_obs, z_wave; h=3, target_lag=2,
                                        surrogate=CircularShift(14), nboot=80, bidirectional=true, rng=MersenneTwister(3))
        @test g_true.effective_te > 0.05 && g_true.pvalue < 0.05 && g_true.net_effective_te > 0.0

        # 4. Exact exposure-weighted Mack (1993) triangle verification (P0-4)
        C = [
            100.0  200.0  240.0;
            120.0  252.0  297.0;
             80.0  152.0  184.0;
            110.0  225.0    NaN;
             90.0    NaN    NaN;
        ]
        mk = mack_chain_ladder(C)
        # Hand-verify f̂_1 = (200+252+152+225)/(100+120+80+110) = 829/410
        @test isapprox(mk.step_factors[1], 829.0 / 410.0; atol=1e-12)
        # Hand-verify f̂_2 = (240+297+184)/(200+252+152) = 721/604
        @test isapprox(mk.step_factors[2], 721.0 / 604.0; atol=1e-12)
        # Exact MSEP decomposition: msep == process_var + param_var
        @test isapprox(mk.msep, mk.process_var .+ mk.param_var; atol=1e-12)
        @test mk.se[5] > mk.se[4] > 0.0
        @test mk.total_msep > sum(mk.msep) # strictly positive cross-row shared-factor covariance!
        # Unit invariance: rescaling the entire triangle by 100x leaves rel_se invariant
        mk100 = mack_chain_ladder(100.0 .* C)
        @test isapprox(mk.rel_se[5], mk100.rel_se[5]; rtol=1e-12)
        # Exposure scaling within the same triangle: two incomplete rows at lag 1 with exposure 10 vs 1000
        # have process relative SE differing by exactly sqrt(1000 / 10) = 10x!
        C_exp = [
            100.0   200.0   240.0;
            120.0   252.0   297.0;
             80.0   152.0   184.0;
             10.0     NaN     NaN;
           1000.0     NaN     NaN;
        ]
        mk_exp = mack_chain_ladder(C_exp)
        proc_rel_small = sqrt(mk_exp.process_var[4]) / mk_exp.ultimate[4]
        proc_rel_large = sqrt(mk_exp.process_var[5]) / mk_exp.ultimate[5]
        @test isapprox(proc_rel_small / proc_rel_large, 10.0; rtol=1e-12)

        # 5. Renamed regularized_chain_ladder heuristic & throughput_adjust
        rcl = regularized_chain_ladder([300.0, 125.0, 108.0, 102.0], [100.0, 100.0, 100.0, 100.0],
                                       [[1.0, 1.1, 1.2], [0.2, 0.25, 0.22], [0.06, 0.08, 0.07], [0.01, 0.02, 0.03]])
        @test isapprox(rcl.step_factors[1], 3.0; atol=1e-9)
        @test rcl.completeness[1] < rcl.completeness[2] < rcl.completeness[3] < rcl.completeness[4]
        @test rcl.heuristic_log_sd[1] > rcl.heuristic_log_sd[2] > rcl.heuristic_log_sd[3] > rcl.heuristic_log_sd[4]

        ta_hi = throughput_adjust(0.25, 600.0, 450.0; dt_days=7.0, alpha=0.55)
        ta_lo = throughput_adjust(0.25, 350.0, 450.0; dt_days=7.0, alpha=0.55)
        @test ta_hi.p_adj > 0.25 && ta_lo.p_adj < 0.25

        # 6. renewal_convolve boundary policies & non-negative weight validation
        rc = renewal_convolve([10.0, 20.0, 30.0, 40.0], [0.5, 0.35, 0.15]; boundary=:renormalize)
        @test isnan(rc[1])
        @test isapprox(rc[4], 0.5 * 30.0 + 0.35 * 20.0 + 0.15 * 10.0; atol=1e-9)
        rc0 = renewal_convolve([10.0, 20.0, 30.0], [0.5, 0.35, 0.15]; boundary=:zero_pad)
        @test rc0[1] == 0.0 && isapprox(rc0[2], 5.0; atol=1e-9) && isapprox(rc0[3], 13.5; atol=1e-9)
        @test_throws ArgumentError renewal_convolve([10.0, 20.0], [-0.2, 1.2])
    end

    include("test_uncertainty.jl")
    include("test_r_reference_parity.jl")
    include("test_arimoto.jl")
    include("test_composition_and_uq.jl")
    include("test_incomplete.jl")
    include("test_continuous.jl")
    include("test_discovery.jl")
    include("test_pag_discovery.jl")
    include("test_pag_effects.jl")
end
