@testset "Continuous-State Arimoto–Rényi TE & Continuous-Time Point-Process TE (v0.10.0)" begin

    @testset "1. Pure-Stdlib Digamma Exactness" begin
        γ = 0.5772156649015328606
        @test isapprox(RenyiTransferEntropy._digamma_pure(1.0), -γ; atol = 1e-12)
        @test isapprox(RenyiTransferEntropy._digamma_pure(2.0), 1.0 - γ; atol = 1e-12)
        @test isapprox(RenyiTransferEntropy._digamma_pure(3.0), 1.5 - γ; atol = 1e-12)
        @test isapprox(RenyiTransferEntropy._digamma_pure(0.5), -γ - 2.0 * log(2.0); atol = 1e-12)
        @test_throws ArgumentError RenyiTransferEntropy._digamma_pure(0.0)
    end

    @testset "2. Continuous-State Gaussian-Copula Arimoto–Rényi TE" begin
        rng = MersenneTwister(1001)
        n = 1500
        # Unidirectional linear Gaussian VAR(1): Y_{t+1} = 0.6 Y_t + 0.7 X_t + 0.5 ε_t, X_t ~ N(0, 1) i.i.d.
        # Exact theoretical conditional variance ratio: (0.7^2 + 0.5^2) / 0.5^2 = 0.74 / 0.25 = 2.96
        # Exact theoretical TE = 0.5 * log2(2.96) ≈ 0.7828 bits
        x = randn(rng, n)
        y = zeros(n)
        for t in 1:(n - 1)
            y[t + 1] = 0.6 * y[t] + 0.7 * x[t] + 0.5 * randn(rng)
        end
        true_te = 0.5 * log2((0.7^2 + 0.5^2) / 0.5^2)

        r_fwd = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 40, rng = MersenneTwister(11))
        r_rev = continuous_arimoto_te(y, x; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 40, rng = MersenneTwister(12))
        @test isapprox(r_fwd.te_debiased, true_te; atol = 0.08)
        @test r_fwd.pvalue < 1e-12
        @test r_fwd.ci[1] < r_fwd.te_debiased < r_fwd.ci[2]
        @test abs(r_rev.te_debiased) < 0.02
        @test r_rev.pvalue > 0.05

        # Strict marginal monotonicity invariance: exp(y) gives identical Gaussian-copula TE!
        r_exp = continuous_arimoto_te(x, exp.(0.4 .* y); q = 2.0, h = 1, method = :gaussian_copula, n_boot = 0)
        @test isapprox(r_exp.te, r_fwd.te; atol = 1e-12)

        # Conditional confounder pruning: Z drives both X and Y, zero direct X -> Y
        z = zeros(n)
        for t in 2:n; z[t] = 0.8 * z[t - 1] + 0.6 * randn(rng); end
        x_conf = [0.8 * z[t] + 0.3 * randn(rng) for t in 1:n]
        y_conf = vcat([0.0], [0.5 * z[t] + 0.4 * randn(rng) for t in 1:(n - 1)])
        r_uncond = continuous_arimoto_te(x_conf, y_conf; h = 1, method = :gaussian_copula, n_boot = 0)
        r_cond   = continuous_arimoto_te(x_conf, y_conf; z = z, h = 1, method = :gaussian_copula, n_boot = 0)
        @test r_uncond.te_debiased > 0.15
        @test abs(r_cond.te_debiased) < 0.02
        @test r_cond.pvalue > 0.05

        # Heteroscedastic regime-variance Arimoto sensitivity across q = 0.5, 1.0, 2.0
        # Coupling active only when Y_t > 0 (high-state regime) -> order-q varies across q!
        xh = randn(rng, 1800)
        yh = zeros(1800)
        for t in 1:1799
            coup = yh[t] > 0.0 ? 0.85 : 0.05
            yh[t + 1] = 0.5 * yh[t] + coup * xh[t] + 0.4 * randn(rng)
        end
        rh05 = continuous_arimoto_te(xh, yh; q = 0.5, h = 1, method = :gaussian_copula, heteroscedastic_strata = 3, n_boot = 0)
        rh20 = continuous_arimoto_te(xh, yh; q = 2.0, h = 1, method = :gaussian_copula, heteroscedastic_strata = 3, n_boot = 0)
        @test rh05.te > 0.05 && rh20.te > 0.05
        @test abs(rh05.te - rh20.te) > 0.01
    end

    @testset "3. Nonparametric k-NN Continuous-State Rényi TE (KSG q=1 & LPS q!=1)" begin
        rng = MersenneTwister(1002)
        n = 550
        # Nonlinear quadratic coupling: Y_{t+1} = 0.4 Y_t + 0.9 * (X_t^2 - 1) + 0.3 ε_t
        # Gaussian copula sees ~0 linear correlation, while k-NN KSG & LPS detect strong nonlinear flow!
        x = randn(rng, n)
        y = zeros(n)
        for t in 1:(n - 1)
            y[t + 1] = 0.4 * y[t] + 0.9 * (x[t]^2 - 1.0) + 0.3 * randn(rng)
        end
        r_gcop = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :gaussian_copula, n_boot = 0)
        r_ksg  = continuous_arimoto_te(x, y; q = 1.0, h = 1, method = :knn, k_nn = 5, n_boot = 25, n_surr = 29, rng = MersenneTwister(21))
        r_ksg_rev = continuous_arimoto_te(y, x; q = 1.0, h = 1, method = :knn, k_nn = 5, n_boot = 0, n_surr = 29, rng = MersenneTwister(22))
        @test abs(r_gcop.te_debiased) < 0.04
        @test r_ksg.te_debiased > 0.25
        @test r_ksg.pvalue <= 0.05
        @test r_ksg.ci[1] < r_ksg.te_debiased < r_ksg.ci[2]
        @test abs(r_ksg_rev.te_debiased) < 0.08
        @test r_ksg_rev.pvalue > 0.05

        # Order-q != 1 Leonenko–Pronzato–Savani k-NN Rényi TE (q = 0.5 and q = 2.0)
        r_lps05 = continuous_arimoto_te(x, y; q = 0.5, h = 1, method = :knn, k_nn = 6, n_boot = 0, n_surr = 29, rng = MersenneTwister(23))
        r_lps20 = continuous_arimoto_te(x, y; q = 2.0, h = 1, method = :knn, k_nn = 6, n_boot = 0, n_surr = 29, rng = MersenneTwister(24))
        @test r_lps05.te_debiased > 0.10 && r_lps05.pvalue <= 0.05
        @test r_lps20.te_debiased > 0.10 && r_lps20.pvalue <= 0.05

        # Input validation
        @test_throws ArgumentError continuous_arimoto_te(x, y; method = :invalid)
        @test_throws ArgumentError continuous_arimoto_te(x, y; method = :knn, q = 6.0, k_nn = 5)
        @test_throws DimensionMismatch continuous_arimoto_te(x[1:50], y)
    end

    @testset "4. Continuous-Time Point-Process TE (Spinney–Prokopenko–Lizier Hawkes)" begin
        rng = MersenneTwister(1003)
        # Unidirectional continuous-time Hawkes cascade: X -> Y (αyx = 0.55), zero Y -> X (αxy = 0.0)
        sim = simulate_hawkes_pair(500.0; μx = 0.5, μy = 0.35, αxx = 0.20, αyy = 0.20,
                                   αyx = 0.55, αxy = 0.0, β = 1.0, rng = rng)
        @test length(sim.tx) > 150 && length(sim.ty) > 150

        pp_fwd = point_process_te(sim.tx, sim.ty; t_start = 0.0, t_end = 500.0,
                                  betas = [0.5, 1.0, 2.0], n_surr = 49, rng = MersenneTwister(31))
        pp_rev = point_process_te(sim.ty, sim.tx; t_start = 0.0, t_end = 500.0,
                                  betas = [0.5, 1.0, 2.0], n_surr = 49, rng = MersenneTwister(32))

        @test pp_fwd.te_rate > 0.02
        @test pp_fwd.te_per_event > 0.03
        @test pp_fwd.pvalue_lrt < 1e-6
        @test pp_fwd.pvalue_surrogate <= 0.04
        @test isapprox(pp_fwd.branching_yx, 0.55; atol = 0.20)
        @test pp_fwd.te_rate > 5.0 * pp_rev.te_rate
        @test pp_rev.pvalue_surrogate > 0.05

        # Independent Poisson processes (αyx = αxy = 0)
        sim0 = simulate_hawkes_pair(400.0; μx = 0.5, μy = 0.5, αxx = 0.0, αyy = 0.0,
                                    αyx = 0.0, αxy = 0.0, β = 1.0, rng = MersenneTwister(1004))
        pp0 = point_process_te(sim0.tx, sim0.ty; t_start = 0.0, t_end = 400.0, n_surr = 39, rng = MersenneTwister(33))
        @test pp0.te_per_event < 0.03
        @test pp0.pvalue_surrogate > 0.05

        # Validation & show methods
        @test_throws ArgumentError point_process_te([NaN, 1.0], [1.0, 2.0])
        @test_throws ArgumentError point_process_te(sim.tx, sim.ty; t_start = 10.0, t_end = 5.0)
        @test_throws ArgumentError point_process_te(sim.tx, sim.ty; betas = [-1.0])
        @test occursin("ContinuousTEResult", sprint(show, continuous_arimoto_te(randn(rng, 60), randn(rng, 60); n_boot = 0)))
        @test occursin("PointProcessTEResult", sprint(show, pp0))
    end
end
