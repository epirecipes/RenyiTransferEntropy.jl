@testset "Continuous-State Arimoto–Rényi TE & Continuous-Time Point-Process TE (v0.11.0)" begin

    @testset "1. Pure-Stdlib Digamma Exactness (Threshold 12)" begin
        γ = 0.5772156649015328606065120900824
        @test isapprox(RenyiTransferEntropy._digamma_pure(1.0), -γ; atol = 1e-14)
        @test isapprox(RenyiTransferEntropy._digamma_pure(2.0), 1.0 - γ; atol = 1e-14)
        @test isapprox(RenyiTransferEntropy._digamma_pure(3.0), 1.5 - γ; atol = 1e-14)
        @test isapprox(RenyiTransferEntropy._digamma_pure(0.5), -γ - 2.0 * log(2.0); atol = 1e-14)
        @test isapprox(RenyiTransferEntropy._digamma_pure(12.0), sum(1.0 / k for k in 1:11) - γ; atol = 1e-14)
        @test isapprox(RenyiTransferEntropy._digamma_pure(1e-8), -1e8 - γ; rtol = 1e-12)
        @test_throws ArgumentError RenyiTransferEntropy._digamma_pure(0.0)
        @test_throws ArgumentError RenyiTransferEntropy._digamma_pure(-2.5)
        @test_throws ArgumentError RenyiTransferEntropy._digamma_pure(NaN)
        @test_throws ArgumentError RenyiTransferEntropy._digamma_pure(Inf)
    end

    @testset "2. Continuous-State Gaussian-Copula Arimoto–Rényi TE & Audit Fixes" begin
        rng = MersenneTwister(1001)
        n = 1500
        # Unidirectional linear Gaussian VAR(1): Y_{t+1} = 0.6 Y_t + 0.7 X_t + 0.5 ε_t
        # Exact analytical TE = 0.5 * log2((0.7^2 + 0.5^2) / 0.5^2) ≈ 0.7828 bits
        x = randn(rng, n)
        y = zeros(n)
        for t in 1:(n - 1)
            y[t + 1] = 0.6 * y[t] + 0.7 * x[t] + 0.5 * randn(rng)
        end
        true_te = 0.5 * log2((0.7^2 + 0.5^2) / 0.5^2)

        r_fwd = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 50, rng = MersenneTwister(11))
        r_rev = continuous_arimoto_te(y, x; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 50, rng = MersenneTwister(12))
        @test isapprox(r_fwd.te_debiased, true_te; atol = 0.08)
        @test r_fwd.pvalue < 1e-12
        @test r_fwd.ci[1] < true_te < r_fwd.ci[2]
        @test abs(r_rev.te_debiased) < 0.02
        @test r_rev.pvalue > 0.05

        # Homoscedastic Gaussian order-invariance across q and exact base conversion
        r_q05 = continuous_arimoto_te(x, y; q = 0.5, h = 1, method = :gaussian_copula, n_boot = 0)
        r_q20 = continuous_arimoto_te(x, y; q = 2.0, h = 1, method = :gaussian_copula, n_boot = 0)
        r_nat = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :gaussian_copula, base = MathConstants.e, n_boot = 0)
        @test isapprox(r_q05.te, r_fwd.te; atol = 1e-14)
        @test isapprox(r_q20.te, r_fwd.te; atol = 1e-14)
        @test isapprox(r_fwd.te, r_nat.te / log(2.0); atol = 1e-12)

        # Strict monotone marginal invariance on the normal-score reference scale
        r_exp = continuous_arimoto_te(x, exp.(0.4 .* y); q = 2.0, h = 1, method = :gaussian_copula, n_boot = 0)
        @test isapprox(r_exp.te, r_fwd.te; atol = 1e-12)

        # Degenerate & rank-deficient inputs: perfect copy -> Inf, constant/collinear -> 0 & p=1
        x_perf = randn(rng, 200)
        y_perf = vcat([0.0], x_perf[1:199])
        r_perf = continuous_arimoto_te(x_perf, y_perf; h = 1, method = :gaussian_copula, n_boot = 0)
        @test isinf(r_perf.te) && r_perf.pvalue == 0.0

        r_const_x = continuous_arimoto_te(ones(200), y_perf; h = 1, method = :gaussian_copula, n_boot = 0)
        @test r_const_x.te == 0.0 && r_const_x.pvalue == 1.0
        r_const_y = continuous_arimoto_te(x_perf, ones(200); h = 1, method = :gaussian_copula, n_boot = 0)
        @test r_const_y.te == 0.0 && r_const_y.pvalue == 1.0
        r_collin = continuous_arimoto_te(x_perf, y_perf; z = x_perf, h = 1, method = :gaussian_copula, n_boot = 0)
        @test r_collin.te == 0.0 && r_collin.pvalue == 1.0

        # Multivariate conditioning z::Matrix prunes multiple shared confounders simultaneously
        z1 = zeros(n); z2 = zeros(n)
        for t in 2:n
            z1[t] = 0.75 * z1[t - 1] + 0.5 * randn(rng)
            z2[t] = 0.65 * z2[t - 1] + 0.5 * randn(rng)
        end
        x_mc = [0.7 * z1[t] - 0.6 * z2[t] + 0.3 * randn(rng) for t in 1:n]
        y_mc = vcat([0.0], [0.5 * z1[t] - 0.5 * z2[t] + 0.4 * randn(rng) for t in 1:(n - 1)])
        r_mc_uncond = continuous_arimoto_te(x_mc, y_mc; h = 1, method = :gaussian_copula, n_boot = 0)
        r_mc_z1     = continuous_arimoto_te(x_mc, y_mc; z = z1, h = 1, method = :gaussian_copula, n_boot = 0)
        r_mc_both   = continuous_arimoto_te(x_mc, y_mc; z = hcat(z1, z2), h = 1, method = :gaussian_copula, n_boot = 0)
        @test r_mc_uncond.te_debiased > 0.25
        @test r_mc_z1.te_debiased > 0.05
        @test abs(r_mc_both.te_debiased) < 0.02
        @test r_mc_both.pvalue > 0.05

        # Heteroscedastic stratum-specific Arimoto TE: smooth continuity across q = 1
        # AND recovery of sign-flipping regime coupling that pooled OLS completely misses!
        xh = randn(rng, 2400)
        yh = zeros(2400)
        for t in 1:2399
            coup = yh[t] > 0.0 ? 0.85 : -0.85
            yh[t + 1] = 0.4 * yh[t] + coup * xh[t] + 0.4 * randn(rng)
        end
        r_pool   = continuous_arimoto_te(xh, yh; q = 1.0, method = :gaussian_copula, heteroscedastic_strata = 0, n_boot = 0)
        r_het_lo = continuous_arimoto_te(xh, yh; q = 0.9999, method = :gaussian_copula, heteroscedastic_strata = 2, n_boot = 0)
        r_het_1  = continuous_arimoto_te(xh, yh; q = 1.0,    method = :gaussian_copula, heteroscedastic_strata = 2, n_boot = 0)
        r_het_hi = continuous_arimoto_te(xh, yh; q = 1.0001, method = :gaussian_copula, heteroscedastic_strata = 2, n_boot = 0)
        @test r_pool.te_debiased < 0.05
        @test r_het_1.te_debiased > 0.50
        @test r_het_1.pvalue < 1e-10
        @test isapprox(r_het_lo.te, r_het_1.te; atol = 1e-3)
        @test isapprox(r_het_hi.te, r_het_1.te; atol = 1e-3)

        # Asymmetric heteroscedastic variances: exact oracle check for weighted log-SD at q = 1 vs q = 2
        Lr_test = log.([3.0, 1.0]); Lf_test = log.([2.0, 1.0]); w_test = [0.5, 0.5]
        t1_oracle = 0.5 * log2(3.0 / 2.0) # ≈ 0.29248125 bits (NOT pooled 0.5 bits!)
        t2_oracle = -2.0 * log2((0.5 * 3.0^(-0.5) + 0.5 * 1.0) / (0.5 * 2.0^(-0.5) + 0.5 * 1.0))
        @test isapprox(RenyiTransferEntropy._weighted_arimoto_sd_contrast(Lr_test, Lf_test, w_test, 0.0, 1.0 / log(2.0)), t1_oracle; atol = 1e-12)
        @test isapprox(RenyiTransferEntropy._weighted_arimoto_sd_contrast(Lr_test, Lf_test, w_test, -0.5, 1.0 / log(2.0)), t2_oracle; atol = 1e-12)

        # h > 1 HAC Wald calibration under persistent independent AR(1) null (φ = 0.85, h = 5)
        n_rep = 100
        rejects = 0
        for rep in 1:n_rep
            r_sim = MersenneTwister(5000 + rep)
            xa = zeros(500); ya = zeros(500)
            for t in 2:500
                xa[t] = 0.85 * xa[t - 1] + randn(r_sim)
                ya[t] = 0.85 * ya[t - 1] + randn(r_sim)
            end
            res_h5 = continuous_arimoto_te(xa, ya; h = 5, method = :gaussian_copula, n_boot = 0)
            res_h5.pvalue < 0.05 && (rejects += 1)
        end
        @test rejects / n_rep <= 0.16 # HAC eliminates the ~33% raw F-test inflation!
    end

    @testset "3. Nonparametric k-NN KSG-1 (:knn) & LPS Jizba-Rényi (:knn_jks)" begin
        rng = MersenneTwister(1002)
        n = 500
        # Nonlinear quadratic coupling: Y_{t+1} = 0.4 Y_t + 0.9 * (X_t^2 - 1) + 0.3 ε_t
        x = randn(rng, n)
        y = zeros(n)
        for t in 1:(n - 1)
            y[t + 1] = 0.4 * y[t] + 0.9 * (x[t]^2 - 1.0) + 0.3 * randn(rng)
        end
        r_gcop = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 0)
        r_ksg  = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :knn, k_nn = 5, n_boot = 20, n_surr = 29, rng = MersenneTwister(21))
        r_ksg_rev = continuous_arimoto_te(y, x; q = 1.0, h = 1, method = :knn, k_nn = 5, n_boot = 0, n_surr = 29, rng = MersenneTwister(22))
        @test abs(r_gcop.te_debiased) < 0.05
        @test r_ksg.te_debiased > 0.25
        @test r_ksg.pvalue <= 0.05
        @test isfinite(r_ksg.se) && r_ksg.ci[1] < r_ksg.te_debiased < r_ksg.ci[2]
        @test abs(r_ksg_rev.te_debiased) < 0.08
        @test r_ksg_rev.pvalue > 0.05

        # Mesner–Shalizi tie / constant-input safety: constant inputs give EXACTLY 0.0 (not 3.006 bits!)
        r_zeros = continuous_arimoto_te(zeros(60), zeros(60); method = :knn, k_nn = 5, n_boot = 0, n_surr = 0)
        @test r_zeros.te == 0.0
        @test isnan(r_zeros.bias) && isnan(r_zeros.pvalue) # n_surr=0 genuinely disables surrogates!

        # Discrete tied counts under independence: no spurious 2.9-bit tie explosion
        rng_p = MersenneTwister(1099)
        xp = Float64[count(<(0.5), rand(rng_p, 2)) for _ in 1:200]
        yp = Float64[count(<(0.5), rand(rng_p, 2)) for _ in 1:200]
        r_ties = continuous_arimoto_te(xp, yp; method = :knn, k_nn = 5, n_boot = 0, n_surr = 0)
        @test abs(r_ties.te) < 0.15

        # LPS differential entropy oracle on continuous U(0,1) (truth = 0 bits) and N(0,1) (truth = 0.5*log2(2π) + log2(q)/(2(q-1)))
        rng_l = MersenneTwister(1055)
        u_raw = rand(rng_l, 2000, 1)
        g_raw = randn(rng_l, 2000, 1)
        h_u2 = RenyiTransferEntropy._knn_lps_renyi_entropy(u_raw, 6, 2.0, 2.0)
        h_g2 = RenyiTransferEntropy._knn_lps_renyi_entropy(g_raw, 6, 2.0, 2.0)
        true_g2 = 0.5 * log2(2.0 * pi) + 0.5 * log2(2.0) / (2.0 - 1.0) # ≈ 1.8258 bits? Wait: h_q(N(0,1)) = 0.5*log2(2π) + log2(q)/(2(q-1))
        # Exact differential Rényi entropy of N(0,1): 0.5*log2(2π) + log2(q)/(2(q-1)) = 1.32575 + 0.5 = 1.82575 bits
        @test isapprox(h_u2, 0.0; atol = 0.08)
        @test isapprox(h_g2, true_g2; atol = 0.10)

        # Strict method separation: :knn rejects q != 1, :knn_jks computes order-q JKS TE on continuous z-scores
        @test_throws ArgumentError continuous_arimoto_te(x, y; q = 2.0, method = :knn)
        r_jks05 = continuous_arimoto_te(x, y; q = 0.5, h = 1, method = :knn_jks, k_nn = 6, n_boot = 0, n_surr = 29, rng = MersenneTwister(23))
        r_jks20 = continuous_arimoto_te(x, y; q = 2.0, h = 1, method = :knn_jks, k_nn = 6, n_boot = 0, n_surr = 29, rng = MersenneTwister(24))
        @test r_jks05.te_debiased > 0.15 && r_jks05.pvalue <= 0.05
        @test r_jks20.te_debiased > 0.15 && r_jks20.pvalue <= 0.05

        # Jackknife feasibility guard: large k_nn near n never throws BoundsError
        r_largek = continuous_arimoto_te(randn(rng, 145), randn(rng, 145); method = :knn, k_nn = 138, n_boot = 24, n_surr = 0)
        @test isfinite(r_largek.te) && isfinite(r_largek.se) # adapts G to remain feasible
        r_infeas = continuous_arimoto_te(randn(rng, 145), randn(rng, 145); method = :knn, k_nn = 142, n_boot = 24, n_surr = 0)
        @test isnan(r_infeas.te) && isnan(r_infeas.se) # cleanly returns NaN when n < k_nn + 6

        # Runge local C-neighborhood conditional permutation surrogate prunes shared confounder Z
        rng_c = MersenneTwister(1088)
        nc = 320
        zc = randn(rng_c, nc)
        xc = 0.85 .* zc .+ 0.3 .* randn(rng_c, nc)
        yc = vcat([0.0], 0.85 .* zc[1:(nc - 1)] .+ 0.3 .* randn(rng_c, nc - 1))
        r_kcond = continuous_arimoto_te(xc, yc; z = zc, method = :knn, k_nn = 5,
                                        surrogate_mode = :local_perm, n_boot = 0, n_surr = 29, rng = MersenneTwister(29))
        @test r_kcond.pvalue > 0.05

        # Input validation
        @test_throws ArgumentError continuous_arimoto_te(x, y; method = :invalid)
        @test_throws ArgumentError continuous_arimoto_te(x, y; method = :knn_jks, q = 6.0, k_nn = 5)
        @test_throws ArgumentError continuous_arimoto_te(x, y; method = :knn, heteroscedastic_strata = 2)
        @test_throws ArgumentError continuous_arimoto_te(x, y; block_len = 0)
        @test_throws DimensionMismatch continuous_arimoto_te(x[1:50], y)
    end

    @testset "4. Continuous-Time Point-Process TE, Exact Identities & Multivariate Hawkes" begin
        rng = MersenneTwister(1003)
        # Bidirectional stationary Hawkes simulation mean-rate check against (I - A)^(-1) μ
        sim_bi = simulate_hawkes_pair(4000.0; μx = 0.4, μy = 0.3, αxx = 0.25, αxy = 0.20,
                                      αyx = 0.45, αyy = 0.25, β = 1.0, burnin = 50.0, rng = MersenneTwister(701))
        exp_rates = ([1.0 0.0; 0.0 1.0] - [0.25 0.20; 0.45 0.25]) \ [0.4, 0.3]
        @test isapprox(length(sim_bi.tx) / 4000.0, exp_rates[1]; rtol = 0.08)
        @test isapprox(length(sim_bi.ty) / 4000.0, exp_rates[2]; rtol = 0.08)

        # Instability guard in simulate_hawkes_pair
        @test_throws ArgumentError simulate_hawkes_pair(100.0; αxx = 0.7, αyy = 0.7, αyx = 0.5, αxy = 0.5)

        # Unidirectional Hawkes cascade X -> Y (αyx = 0.55, αxy = 0.0)
        sim = simulate_hawkes_pair(500.0; μx = 0.5, μy = 0.35, αxx = 0.20, αyy = 0.20,
                                   αyx = 0.55, αxy = 0.0, β = 1.0, burnin = 20.0, rng = rng)
        pp_fix = point_process_te(sim.tx, sim.ty; t_start = 0.0, t_end = 500.0,
                                  betas = [1.0], n_surr = 39, rng = MersenneTwister(31))
        pp_grid = point_process_te(sim.tx, sim.ty; t_start = 0.0, t_end = 500.0,
                                   betas = [0.5, 1.0, 2.0], n_surr = 39, rng = MersenneTwister(32))
        pp_rev = point_process_te(sim.ty, sim.tx; t_start = 0.0, t_end = 500.0,
                                  betas = [0.5, 1.0, 2.0], n_surr = 39, rng = MersenneTwister(33))

        @test pp_fix.converged && pp_grid.converged && pp_rev.converged
        @test pp_fix.te_rate > 0.02
        @test pp_fix.pvalue_lrt < 1e-6
        @test isnan(pp_grid.pvalue_lrt) # grid search disables uncalibrated Wilks p-value!
        @test pp_grid.pvalue_surrogate <= 0.05
        @test isapprox(pp_fix.branching_yx, 0.55; atol = 0.20)
        @test pp_grid.te_rate > 5.0 * pp_rev.te_rate
        @test pp_rev.pvalue_surrogate > 0.05

        # Exact algebraic & scale-invariance identities
        @test isapprox(pp_fix.te_rate * pp_fix.duration, pp_fix.te_per_event * pp_fix.n_y; atol = 1e-12)
        @test isapprox(pp_fix.lrt_stat, 2.0 * pp_fix.duration * log(pp_fix.base) * pp_fix.te_rate; atol = 1e-12)

        # Exact time-unit invariance across 1e8 rescaling (fixed Astra #13!)
        scale = 1e8
        pp_scaled = point_process_te(sim.tx .* scale, sim.ty .* scale;
                                     t_start = 0.0, t_end = 500.0 * scale,
                                     betas = [1.0 / scale], n_surr = 0)
        @test isapprox(pp_scaled.te_per_event, pp_fix.te_per_event; rtol = 1e-8)
        @test isapprox(pp_scaled.branching_yx, pp_fix.branching_yx; rtol = 1e-6)
        @test isapprox(pp_scaled.lrt_stat, pp_fix.lrt_stat; rtol = 1e-7)

        # Exact tied-timestamp batching: simultaneous events at t=2.0 must NOT self-excite at lag 0!
        ry_tie, _ = RenyiTransferEntropy._hawkes_self_feature_unit(Float64[], [0.2, 0.2, 0.5, 0.8], 5.0)
        @test ry_tie[1] == 0.0 && ry_tie[2] == 0.0
        @test isapprox(ry_tie[3], 2.0 * 5.0 * exp(-5.0 * 0.3); atol = 1e-12)

        # Exact pre-window history warm-up check against direct quadratic sum
        ry_warm, _ = RenyiTransferEntropy._hawkes_self_feature_unit([-0.2], [0.1, 0.4], 3.0)
        @test isapprox(ry_warm[1], 3.0 * exp(-3.0 * 0.3); atol = 1e-12)
        @test isapprox(ry_warm[2], 3.0 * exp(-3.0 * 0.6) + 3.0 * exp(-3.0 * 0.3); atol = 1e-12)

        # Conditional & Multivariate 3-node Hawkes network: Z -> X and Z -> Y (confounded fork, NO direct X -> Y)
        μ3 = [0.4, 0.25, 0.25]
        # Node 1 = Z (driver), Node 2 = X, Node 3 = Y; A[target, source]
        A3 = [0.15 0.00 0.00;
              0.65 0.15 0.00;
              0.65 0.00 0.15]
        streams3 = simulate_hawkes_network(600.0, μ3, A3; β = 1.0, burnin = 20.0, rng = MersenneTwister(808))
        pp_uncond_xy = point_process_te(streams3[2], streams3[3]; t_start = 0.0, t_end = 600.0, betas = [1.0], n_surr = 0)
        pp_cond_xy   = point_process_te(streams3[2], streams3[3]; tz = streams3[1], t_start = 0.0, t_end = 600.0, betas = [1.0], n_surr = 0)
        @test pp_uncond_xy.te_rate > 3.0 * pp_cond_xy.te_rate
        @test pp_cond_xy.pvalue_lrt > 0.05

        mv = multivariate_point_process_te(streams3; names = ["Z", "X", "Y"], conditional = true,
                                           t_start = 0.0, t_end = 600.0, betas = [1.0], n_surr = 0)
        @test mv.te_rate[1, 2] > 0.02 && mv.pvalue_lrt[1, 2] < 1e-6 # Z -> X detected
        @test mv.te_rate[1, 3] > 0.02 && mv.pvalue_lrt[1, 3] < 1e-6 # Z -> Y detected
        @test mv.pvalue_lrt[2, 3] > 0.05 && mv.pvalue_lrt[3, 2] > 0.05 # X <-> Y pruned!

        # Validation & show methods
        @test_throws ArgumentError point_process_te([NaN, 1.0], [1.0, 2.0])
        @test_throws ArgumentError point_process_te(sim.tx, sim.ty; t_start = 10.0, t_end = 5.0)
        @test_throws ArgumentError point_process_te(sim.tx, sim.ty; betas = [-1.0])
        @test occursin("ContinuousTEResult", sprint(show, continuous_arimoto_te(randn(rng, 60), randn(rng, 60); n_boot = 0)))
        @test occursin("PointProcessTEResult", sprint(show, pp_fix))
        @test occursin("MultivariatePointProcessResult", sprint(show, mv))
    end
end
