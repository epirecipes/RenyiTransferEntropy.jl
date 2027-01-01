@testset "Compositional Arimoto–Rényi TE & Theoretical UQ (v0.8)" begin

    @testset "1. Exact Non-Negative Telescoping Hierarchical Decomposition" begin
        rng = MersenneTwister(2026)
        n = 1200
        z_nat = rand(rng, 1:2, n)
        z_reg = [rand(rng) < 0.75 ? z_nat[t] : 3 - z_nat[t] for t in 1:n]
        x_nbr = rand(rng, 1:2, n)
        y = ones(Int, n)
        for t in 1:(n - 1)
            # Y_{t+1} depends on z_nat, z_reg, and x_nbr
            u = rand(rng)
            p_hi = 0.15 + 0.35 * (z_nat[t] == 2) + 0.20 * (z_reg[t] == 2) + 0.25 * (x_nbr[t] == 2)
            y[t + 1] = u < p_hi ? 2 : 1
        end
        for q in (0.5, 1.0, 1.5, 2.0)
            hd = hierarchical_arimoto_decomposition(
                [z_nat, z_reg, x_nbr], y;
                labels = ["Nation", "Region", "Neighbor"],
                q = q, h = 1, encoder = PreEncoded(),
            )
            @test hd.n_eff == n - 1
            @test hd.telescoping_error < 1e-12
            @test all(>=(0.0), hd.increments)
            @test isapprox(sum(hd.increments), hd.total_te; atol = 1e-12)
            @test isapprox(sum(hd.fractions), 1.0; atol = 1e-12)
            @test hd.cumulative[end] ≈ hd.total_te
            @test hd.increments[1] > 0.01 && hd.increments[3] > 0.01
        end
    end

    @testset "2. Blackwell Source-Garbling Monotonicity & SDPI Contraction" begin
        rng = MersenneTwister(303)
        n = 2000
        x = rand(rng, 1:4, n)
        y = ones(Int, n)
        for t in 1:(n - 1)
            y[t + 1] = rand(rng) < 0.85 ? x[t] : rand(rng, 1:4)
        end
        # Deterministic coarsening {1,2}->1, {3,4}->2 MUST satisfy exact finite-sample monotonicity
        x_coarse = [v <= 2 ? 1 : 2 for v in x]
        for q in (0.5, 1.0, 2.0)
            bg = blackwell_garbling_ratio(x, y, x_coarse; q = q, h = 1, encoder = PreEncoded())
            @test bg.monotone_ok
            @test 0.0 < bg.contraction_ratio < 1.0
            @test bg.information_loss > 0.05
        end
        # Stochastic Markov kernel garbling (symmetric 4-state noise) — exact deterministic push-forward
        K = fill(0.10, 4, 4)
        for i in 1:4; K[i, i] = 0.70; end
        bg_k = blackwell_garbling_ratio(x, y, K; q = 2.0, h = 1, encoder = PreEncoded(), rng = MersenneTwister(5))
        bg_k2 = blackwell_garbling_ratio(x, y, K; q = 2.0, h = 1, encoder = PreEncoded(), rng = MersenneTwister(99))
        @test bg_k.monotone_ok
        @test 0.0 < bg_k.contraction_ratio < 1.0
        @test bg_k.te_garbled == bg_k2.te_garbled
        # Exact contraction holds deterministically even on tiny n = 20 samples
        bg_small = blackwell_garbling_ratio(x[1:20], y[1:20], K; q = 2.0, h = 1, encoder = PreEncoded())
        @test bg_small.monotone_ok
    end

    @testset "3. Disjoint Temporal Coarse-Graining & Spectrum" begin
        Y_toy = Float64[1 10; 2 20; 3 NaN; 4 40; 5 50]
        Yc = coarse_grain_blocks(Y_toy, 2; agg = :sum)
        @test size(Yc) == (2, 2)
        @test Yc[1, 1] == 3.0 && Yc[1, 2] == 30.0
        @test Yc[2, 1] == 7.0 && isnan(Yc[2, 2])
        Ym = coarse_grain_blocks(Y_toy[:, 1], 2; agg = :mean)
        @test Ym == [1.5, 3.5]
        v_miss = Union{Missing, Float64}[1.0, 2.0, missing, 4.0]
        @test isequal(coarse_grain_blocks(v_miss, 2; agg = :sum), [3.0, NaN])
        @test_throws ArgumentError coarse_grain_blocks(Y_toy, 0)

        # Zero-inflated coupled series: coarse-graining reduces zero-fraction
        rng = MersenneTwister(404)
        n = 520
        x = [rand(rng) < 0.35 ? 0.0 : exp(1.5 * randn(rng)) for _ in 1:n]
        y = vcat([0.0], [rand(rng) < 0.25 ? 0.0 : (0.6 * x[t] + 0.5 * abs(randn(rng))) for t in 1:(n - 1)])
        spec = coarse_grain_spectrum(x, y; deltas = [1, 2, 4], qs = [0.5, 2.0], period = 52, nboot = 29, rng = MersenneTwister(9))
        @test length(spec) == 6
        z1 = first(r.zero_frac_x for r in spec if r.delta == 1)
        z4 = first(r.zero_frac_x for r in spec if r.delta == 4)
        @test z4 < z1
    end

    @testset "4. Arimoto–Rényi Partial Information Decomposition (XOR / Copy / Unique)" begin
        rng = MersenneTwister(505)
        n = 4000
        x1 = rand(rng, 1:2, n)
        x2 = rand(rng, 1:2, n)

        # Pure Synergy: Y_{t+1} = XOR(X1_t, X2_t)
        y_xor = vcat([1], [((x1[t] - 1) ⊻ (x2[t] - 1)) + 1 for t in 1:(n - 1)])
        for q in (0.5, 1.0, 2.0)
            p_xor = arimoto_pid(x1, x2, y_xor; q = q, h = 1, encoder = PreEncoded())
            @test p_xor.redundancy < 0.02
            @test p_xor.unique1 < 0.02 && p_xor.unique2 < 0.02
            @test p_xor.synergy > 0.90
            @test isapprox(p_xor.redundancy + p_xor.unique1 + p_xor.unique2 + p_xor.synergy, p_xor.i12; atol = 1e-12)
        end

        # Pure Redundancy: X2 = X1 and Y_{t+1} = X1_t
        y_copy = vcat([1], x1[1:(n - 1)])
        p_copy = arimoto_pid_order2(x1, x1, y_copy; h = 1, encoder = PreEncoded())
        @test p_copy.redundancy > 0.95
        @test p_copy.unique1 < 1e-10 && p_copy.unique2 < 1e-10 && abs(p_copy.synergy) < 1e-10

        # Pure Unique: Y_{t+1} = X1_t, X2 independent
        p_uniq = arimoto_pid_order2(x1, x2, y_copy; h = 1, encoder = PreEncoded())
        @test p_uniq.unique1 > 0.95
        @test p_uniq.redundancy < 0.02 && p_uniq.unique2 < 0.02
        @test_throws ArgumentError arimoto_pid_order2(x1, x2, y_copy; q = 1.0, encoder = PreEncoded())
    end

    @testset "5. Exact Influence Function, Generalized Miller–Madow Bias, & Wilks Null" begin
        # Coupled alternative: debiased TE removes >75% of plug-in bias & IF SE tracks empirical SD
        rng = MersenneTwister(606)
        n = 1800
        sx = rand(rng, 1:3, n); sy = ones(Int, n)
        for t in 1:(n - 1)
            u = rand(rng)
            if sx[t] == 1; sy[t + 1] = u < 0.75 ? 1 : (u < 0.90 ? 2 : 3)
            elseif sx[t] == 2; sy[t + 1] = u < 0.20 ? 1 : (u < 0.80 ? 2 : 3)
            else; sy[t + 1] = u < 0.15 ? 1 : (u < 0.35 ? 2 : 3); end
        end
        for q in (0.5, 1.0, 2.0)
            u = arimoto_influence_uq(sx, sy; q = q, h = 1, encoder = PreEncoded())
            @test u.te > 0.10
            @test u.bias > 0.0
            @test u.te_debiased < u.te
            @test u.se_iid > 0.0 && u.se_hac > 0.0
            @test u.ci_wald_hac[1] < u.te_debiased < u.ci_wald_hac[2]
            @test u.pvalue_wilks < 1e-6
        end

        # Independent null: Wilks analytical p-value is well-calibrated (no systematic false rejections)
        n_fp = 0
        for rep in 1:60
            rm = MersenneTwister(7000 + rep)
            x0 = rand(rm, 1:2, 600); y0 = rand(rm, 1:2, 600)
            u0 = arimoto_influence_uq(x0, y0; q = 2.0, h = 1, encoder = PreEncoded())
            @test 0.0 <= u0.pvalue_wilks <= 1.0
            n_fp += (u0.pvalue_wilks <= 0.05)
        end
        @test n_fp <= 8 # binomial 99% upper bound for 60 reps at alpha=0.05 is ~8

        # Constant source (0 testable degrees of freedom): Wilks p-value MUST be 1.0, never 0.0
        u_const = arimoto_influence_uq(ones(Int, 2500), rand(MersenneTwister(607), 1:3, 2500);
                                       q = 2.0, h = 1, encoder = PreEncoded())
        @test isempty(u_const.wilks_eigenvalues)
        @test u_const.pvalue_wilks == 1.0

        # Exact pure-stdlib Student-t quantiles across small and moderate df
        @test isapprox(RenyiTransferEntropy._t_quantile_pure(0.975, 1.0), 12.706204736432095; rtol = 1e-10)
        @test isapprox(RenyiTransferEntropy._t_quantile_pure(0.975, 2.0), 4.302652729911275; rtol = 1e-10)
        @test isapprox(RenyiTransferEntropy._t_quantile_pure(0.975, 10.0), 2.2281388519649385; rtol = 1e-10)
        @test isapprox(RenyiTransferEntropy._t_quantile_pure(0.975, 30.0), 2.0422724563012373; rtol = 1e-10)
    end

    @testset "6. Phase-Split Exact Multi-Step BCT Bayes Factors" begin
        rng = MersenneTwister(808)
        n = 600
        # Coupled at h = 2
        x = rand(rng, 1:2, n)
        y = ones(Int, n)
        for t in 1:(n - 2)
            y[t + 2] = rand(rng) < 0.80 ? x[t] : 3 - x[t]
        end
        ps = phase_split_bct_te(x, y; h = 2, max_lag = 1, encoder = PreEncoded(), n_draws = 40, rng = MersenneTwister(1))
        @test length(ps.phase_log_bf10) == 2
        @test ps.log_bf10_mean > 20.0
        @test ps.pip > 0.999
        # Composite overlapping logBF at h=2 should be roughly ~2x the single-phase exact logBF
        @test 1.3 < ps.inflation_factor < 2.8

        # Null at h = 2
        x0 = rand(MersenneTwister(809), 1:2, n)
        y0 = rand(MersenneTwister(810), 1:2, n)
        ps0 = phase_split_bct_te(x0, y0; h = 2, max_lag = 1, encoder = PreEncoded(), n_draws = 40, rng = MersenneTwister(2))
        @test ps0.log_bf10_mean < 0.0
        @test ps0.pip < 0.30
    end

    @testset "7. Hierarchical Dirichlet–Arimoto Posterior" begin
        rng = MersenneTwister(909)
        n = 800
        x = rand(rng, 1:2, n)
        y = vcat([1], [rand(rng) < 0.82 ? x[t] : 3 - x[t] for t in 1:(n - 1)])
        dp = dirichlet_arimoto_posterior(x, y; q = 2.0, h = 1, encoder = PreEncoded(),
                                         alpha = 2.0, n_draws = 250, rng = MersenneTwister(11))
        @test all(>=(0.0), dp.draws)
        @test dp.ci_low < dp.posterior_mean < dp.ci_high
        @test dp.posterior_mean > 0.15
        @test dp.spherical_gain_mean > 0.05
        @test dp.spherical_gain_ci[1] < dp.spherical_gain_mean < dp.spherical_gain_ci[2]
    end

    @testset "8. Unobserved-Confounder Partial-Identification Sensitivity Bounds" begin
        cs = confounder_sensitivity_bounds(0.18, [0.0, 0.05, 0.18, 0.30])
        @test cs.gamma_breakdown == 0.18
        @test cs.lower_bounds == [0.18, 0.13, 0.0, 0.0]
        @test cs.upper_bounds ≈ [0.18, 0.23, 0.36, 0.48]
        @test_throws ArgumentError confounder_sensitivity_bounds(0.1, [-0.1])
    end

    @testset "9. Anytime-Valid Sequential E-Process & Online Rewiring Monitor" begin
        rng = MersenneTwister(1010)
        n = 600
        # Active coupling in first half (1..300), completely uncoupled rewiring in second half (301..600)
        x = rand(rng, 1:2, n)
        y = ones(Int, n)
        for t in 1:(n - 2)
            if t <= 300
                y[t + 2] = rand(rng) < 0.85 ? x[t] : 3 - x[t]
            else
                y[t + 2] = rand(rng, 1:2)
            end
        end
        ev = sequential_evalue_te(x, y; h = 2, encoder = PreEncoded(), window = 60)
        @test ev.first_detection_idx !== nothing && ev.first_detection_idx < 150
        @test ev.final_pvalue < 1e-6
        # Rolling LLR is strongly positive in active era and drops near/below zero after rewiring
        @test mean(ev.rolling_log_lr[100:280]) > 0.10
        @test mean(ev.rolling_log_lr[420:580]) < 0.05

        # Independent null: anytime-valid false-alarm rate under Ville's inequality stays <= 5%
        n_fa = 0
        for rep in 1:80
            rm = MersenneTwister(9000 + rep)
            x0 = rand(rm, 1:2, 300); y0 = rand(rm, 1:2, 300)
            ev0 = sequential_evalue_te(x0, y0; h = 2, encoder = PreEncoded())
            n_fa += (ev0.first_detection_idx !== nothing)
        end
        @test n_fa <= 6

        # Composite-null boundary test: constant Y under H_0 MUST have log_e_values <= 0 everywhere
        # (universal inference profile-MLE denominator prevents KT/KT composite-null > 1 violations)
        ev_const = sequential_evalue_te([1, 2, 1, 2, 1, 2], [1, 1, 1, 1, 1, 1]; h = 1, encoder = PreEncoded())
        @test all(<=(1e-12), ev_const.log_e_values)
        @test ev_const.first_detection_idx === nothing
        @test_throws ArgumentError sequential_evalue_te(x, y; alpha_level = 1.5, encoder = PreEncoded())
    end
end
