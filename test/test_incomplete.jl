@testset "Incomplete, Asynchronous & Non-Overlapping Surveillance TE (v0.9.0)" begin
    # Helper: 3-state surge-coupled DGP where coupling is strongest in state 3
    function _sim_surge_mar(n::Int, rng::AbstractRNG)
        P_cond = Array{Float64, 3}(undef, 3, 3, 3)
        for yp in 1:3, xp in 1:3
            base_p, coup = yp == 1 ? ([0.65, 0.25, 0.10], 0.05) :
                           (yp == 2 ? ([0.25, 0.50, 0.25], 0.25) : ([0.10, 0.25, 0.65], 0.60))
            v = (1.0 - coup) .* base_p .+ coup .* [xp == k ? 1.0 : 0.0 for k in 1:3]
            P_cond[yp, xp, :] .= v ./ sum(v)
        end
        T_y = [mean(P_cond[yp, xp, yf] for xp in 1:3) for yp in 1:3, yf in 1:3]
        π_y = fill(1.0 / 3.0, 3)
        for _ in 1:300; π_y = transpose(T_y) * π_y; end
        P_pop = [π_y[yp] * (1.0 / 3.0) * P_cond[yp, xp, yf] for yp in 1:3, xp in 1:3, yf in 1:3]
        true_q2 = RenyiTransferEntropy._inc_arimoto_from_joint(P_pop, 2.0)
        x = rand(rng, 1:3, n)
        y = Vector{Int}(undef, n); y[1] = 1
        for t in 1:(n - 1)
            u = rand(rng); acc = 0.0; yf = 3
            for k in 1:3
                acc += P_cond[y[t], x[t], k]
                if u <= acc; yf = k; break; end
            end
            y[t + 1] = yf
        end
        return x, y, true_q2
    end

    @testset "1. IPW & Doubly Robust RRZ AIPW (Zero-Missing Parity & MAR Debiasing)" begin
        rng = MersenneTwister(901)
        x, y, true_q2 = _sim_surge_mar(1500, rng)

        # Exact zero-missingness parity with arimoto_influence_uq across q = 0.5, 1.0, 2.0
        for q in (0.5, 1.0, 2.0)
            r_ref = arimoto_influence_uq(x, y; q = q, h = 1, encoder = PreEncoded())
            r_ipw = ipw_arimoto_te(x, y; q = q, h = 1, encoder = PreEncoded())
            @test r_ipw.missing_frac == 0.0
            @test isapprox(r_ipw.te_cc, r_ref.te; atol = 1e-12)
            @test isapprox(r_ipw.te_ipw, r_ref.te; atol = 1e-12)
            @test isapprox(r_ipw.te_aipw, r_ref.te; atol = 1e-12)
            @test isapprox(r_ipw.te_cc_debiased, r_ref.te_debiased; atol = 1e-5)
            @test isapprox(r_ipw.se_ipw_hac, r_ref.se_hac; rtol = 0.05)
        end

        # MAR surge-dependent dropout: IPW & AIPW eliminate >80% of complete-case MAR bias
        pi_by_y = [0.92, 0.70, 0.25]
        cc_errs = Float64[]; ipw_errs = Float64[]; aipw_errs = Float64[]
        for rep in 1:25
            xr, yr, _ = _sim_surge_mar(1200, rng)
            xg = Union{Missing, Int}[rand(rng) <= pi_by_y[yr[t]] ? xr[t] : missing for t in 1:1200]
            res = ipw_arimoto_te(xg, yr; q = 2.0, h = 1, encoder = PreEncoded())
            push!(cc_errs, res.te_cc_debiased - true_q2)
            push!(ipw_errs, res.te_ipw_debiased - true_q2)
            push!(aipw_errs, res.te_aipw_debiased - true_q2)
        end
        @test abs(mean(cc_errs)) > 0.08
        @test abs(mean(ipw_errs)) < 0.025
        @test abs(mean(aipw_errs)) < 0.025

        # Single missing y observation must NOT collapse AIPW conditioning on observed c_t
        xr1, yr1, _ = _sim_surge_mar(1500, rng)
        xg1 = Union{Missing, Int}[rand(rng) <= pi_by_y[yr1[t]] ? xr1[t] : missing for t in 1:1500]
        yg1 = Union{Missing, Int}[t == 50 ? missing : yr1[t] for t in 1:1500]
        r_one_ymiss = ipw_arimoto_te(xg1, yg1; q = 2.0, h = 1, encoder = PreEncoded())
        @test abs(r_one_ymiss.te_aipw_debiased - true_q2) < abs(r_one_ymiss.te_cc_debiased - true_q2)

        # Input validation
        @test_throws ArgumentError ipw_arimoto_te(x, y; q = 0.0, encoder = PreEncoded())
        @test_throws ArgumentError ipw_arimoto_te(x, y; pi_min = 1.2, encoder = PreEncoded())
        @test_throws ArgumentError ipw_arimoto_te(x, y; true_propensity = fill(NaN, length(x)), encoder = PreEncoded())
        @test_throws DimensionMismatch ipw_arimoto_te(x, y; true_propensity = [0.5, 0.5], encoder = PreEncoded())
        @test_throws DimensionMismatch ipw_arimoto_te(x[1:100], y; encoder = PreEncoded())
    end

    @testset "2. Per-Stratum EB-Shrunk Joint MI + Rubin's Rules" begin
        rng = MersenneTwister(902)
        x, y, true_q2 = _sim_surge_mar(1400, rng)
        pi_by_y = [0.92, 0.70, 0.25]
        xg = Float64[rand(rng) <= pi_by_y[y[t]] ? Float64(x[t]) : NaN for t in 1:1400]

        mi_eb = rubin_mi_arimoto_te(xg, y; q = 2.0, h = 1, encoder = PreEncoded(),
                                    mode = :joint_eb, M = 15, rng = MersenneTwister(11))
        mi_uv = rubin_mi_arimoto_te(xg, y; q = 2.0, h = 1, encoder = PreEncoded(),
                                    mode = :univariate, M = 15, rng = MersenneTwister(11))
        # Jointly congenial EB MI dramatically beats uncongenial univariate MI under MAR!
        @test abs(mi_eb.te_mi - true_q2) < abs(mi_uv.te_mi - true_q2) * 0.45
        @test 0.0 <= mi_eb.fmi <= 1.0
        @test mi_eb.se_total >= mi_eb.se_within - 1e-12
        @test mi_eb.ci[1] < mi_eb.te_mi < mi_eb.ci[2]

        # Under MAR null H0, per-stratum Type-II MLE snaps α_EB high and prevents boundary overshoot
        x_null = rand(rng, 1:3, 1200)
        xg_null = Float64[rand(rng) <= pi_by_y[y[t]] ? Float64(x_null[t]) : NaN for t in 1:1200]
        mi_null = rubin_mi_arimoto_te(xg_null, y[1:1200]; q = 2.0, h = 1, encoder = PreEncoded(),
                                      mode = :joint_eb, M = 12, rng = MersenneTwister(12))
        @test mi_null.alpha_eb >= 64.0
        @test abs(mi_null.te_mi) < 0.025

        @test_throws ArgumentError rubin_mi_arimoto_te(xg, y; M = 1, encoder = PreEncoded())
        @test_throws ArgumentError rubin_mi_arimoto_te(xg, y; mode = :invalid, encoder = PreEncoded())
    end

    @testset "3. Sharp MNAR Credal-Ball Bounds & Universal Exact Breakdown δ*" begin
        # Constructed exact joint PMF P_obs[c, x, y] with strong coupling
        P_obs = zeros(Float64, 2, 2, 2)
        P_obs[1, 1, 1] = 0.22; P_obs[1, 1, 2] = 0.03
        P_obs[1, 2, 1] = 0.05; P_obs[1, 2, 2] = 0.20
        P_obs[2, 1, 1] = 0.18; P_obs[2, 1, 2] = 0.07
        P_obs[2, 2, 1] = 0.08; P_obs[2, 2, 2] = 0.17
        bd = exact_mnar_breakdown_delta(P_obs)
        @test 0.0 < bd.delta_star <= bd.delta_sibson + 1e-9 < 1.0
        @test isapprox(sum(bd.Q_star), 1.0; atol = 1e-10)
        @test all(>=(-1e-12), bd.Q_star)
        # Universal order-independence: P_{δ*} = (1-δ*)P_obs + δ* Q* achieves T^A_q == 0 for ALL q > 0!
        P_mix = (1.0 - bd.delta_star) .* P_obs .+ bd.delta_star .* bd.Q_star
        for q in (0.5, 1.0, 2.0)
            @test RenyiTransferEntropy._inc_arimoto_from_joint(P_mix, q) < 1e-6
        end

        # Full series manski_missingness_bounds monotonicity & exact breakdown
        rng = MersenneTwister(903)
        x, y, _ = _sim_surge_mar(1000, rng)
        dgrid = [0.0, 0.05, 0.15, 0.30, 0.50]
        mb = manski_missingness_bounds(x, y; q = 2.0, h = 1, encoder = PreEncoded(), delta_grid = dgrid)
        @test isapprox(mb.lower_bounds[1], mb.te_obs; atol = 1e-12)
        @test isapprox(mb.upper_bounds[1], mb.te_obs; atol = 1e-12)
        for i in 1:(length(dgrid) - 1)
            @test mb.lower_bounds[i] >= mb.lower_bounds[i + 1] - 1e-6
            @test mb.upper_bounds[i] <= mb.upper_bounds[i + 1] + 1e-6
        end
        @test mb.lower_bounds[end] == 0.0 || dgrid[end] < mb.delta_star
        @test_throws ArgumentError manski_missingness_bounds(x, y; delta_grid = [-0.1, 0.2], encoder = PreEncoded())
    end

    @testset "4. Short-Overlap Semi-Supervised Shrinkage" begin
        rng = MersenneTwister(904)
        x, y, true_q2 = _sim_surge_mar(1500, rng)
        x_short = Union{Missing, Int}[t <= 1250 ? missing : x[t] for t in 1:1500]
        ov = overlap_shrinkage_arimoto_te(x_short, y; q = 2.0, h = 1, encoder = PreEncoded(),
                                          alpha = 3.0, n_draws = 200, rng = MersenneTwister(14))
        @test ov.n_overlap == 249
        @test ov.n_long_target == 1499
        @test 0.0 <= ov.stationarity_jsd < 0.15
        @test 0.0 < ov.lambda_long <= 1.0
        @test ov.ci_dir_ss[1] <= ov.te_dir_ss_mean <= ov.ci_dir_ss[2]
        @test ov.te_dir_ss_mean > 0.05

        # Guarded behavior on zero/insufficient overlap
        x_none = Union{Missing, Int}[missing for _ in 1:100]
        ov_none = overlap_shrinkage_arimoto_te(x_none, y[1:100]; encoder = PreEncoded())
        @test ov_none.n_overlap == 0 && isnan(ov_none.te_dir_ss_mean)
        @test_throws ArgumentError overlap_shrinkage_arimoto_te(x_short, y; jsd_decay = -1.0, encoder = PreEncoded())
    end

    @testset "5. Asynchronous / Irregular Cadence Trailing-Window TE" begin
        rng = MersenneTwister(905)
        n_days = 1800
        xd = zeros(n_days); yd = zeros(n_days)
        for d in 2:n_days
            xd[d] = 0.85 * xd[d - 1] + 0.55 * randn(rng)
            yd[d] = 0.70 * yd[d - 1] + (d > 7 ? 0.55 * xd[d - 7] : 0.0) + 0.45 * randn(rng)
        end
        ty = Float64.(7:7:n_days)
        y_wk = [yd[Int(t)] for t in ty]
        tx = Float64[1.0]
        while tx[end] < n_days - 5
            push!(tx, tx[end] + rand(rng, [2.0, 3.0, 4.0, 5.0]))
        end
        x_irr = [xd[Int(t)] for t in tx]

        fwd = clock_window_arimoto_te(tx, x_irr, ty, y_wk; horizon = 7.0, window_x = 7.0, agg = :mean, q = 2.0)
        rev = clock_window_arimoto_te(ty, y_wk, tx, x_irr; horizon = 7.0, window_x = 7.0, tol_h = 3.0, agg = :mean, q = 2.0)
        @test fwd.n_matched >= 200
        @test fwd.te_debiased > 0.15
        @test fwd.te_debiased > rev.te_debiased * 3.0
        @test fwd.ci_hac[1] > 0.0
        @test_throws ArgumentError clock_window_arimoto_te(tx, x_irr, ty, y_wk; agg = :median)
        @test_throws ArgumentError clock_window_arimoto_te([NaN, 1.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0])
    end

    @testset "6. Zero Direct Overlap via Shared Bridge Z" begin
        rng = MersenneTwister(906)
        n = 2000
        xs = rand(rng, 1:3, n)
        zs = [t == 1 ? rand(rng, 1:3) : (rand(rng) < 0.72 ? xs[t - 1] : rand(rng, 1:3)) for t in 1:n]
        ys = [t == 1 ? rand(rng, 1:3) : (rand(rng) < 0.72 ? zs[t - 1] : rand(rng, 1:3)) for t in 1:n]
        P_true = zeros(1, 3, 3)
        for t in 3:n; P_true[1, xs[t - 2], ys[t]] += 1.0; end
        P_true ./= sum(P_true)
        true_mi = RenyiTransferEntropy._inc_arimoto_from_joint(P_true, 2.0)

        br = bridge_nonoverlap_bounds(xs[1:1000], zs[1:1000], zs[1001:2000], ys[1001:2000];
                                      q = 2.0, h1 = 1, h2 = 1, encoder = PreEncoded())
        @test 0.0 <= br.eta_tv <= 1.0
        @test br.markov_mediated_mi <= br.markov_dpi_ceiling + 1e-10
        @test br.markov_dpi_ceiling <= br.nonmarkov_frechet_upper + 1e-10
        @test isapprox(br.markov_mediated_mi, true_mi; atol = 0.08)
        @test br.nonmarkov_frechet_lower == 0.0
        @test_throws DimensionMismatch bridge_nonoverlap_bounds(xs[1:50], zs[1:40], zs[1:40], ys[1:40]; encoder = PreEncoded())

        # Asymmetric bridge with epoch-1 != epoch-2 P_Z and non-uniform channels across q = 0.5, 1.0, 2.0:
        # verifies exact DPI directionality, Dobrushin SDPI, and certified non-Markov upper bound
        x_a = repeat([1, 1, 2, 2], 40)
        z_a1 = repeat([1, 2, 3, 3], 40)
        z_a2 = vcat(repeat([1], 80), repeat([2], 40), repeat([3], 40))
        y_a2 = vcat(repeat([1, 2], 40), repeat([2], 40), repeat([1], 40))
        for qv in (0.5, 1.0, 2.0)
            bra = bridge_nonoverlap_bounds(x_a, z_a1, z_a2, y_a2; q = qv, h1 = 1, h2 = 1, encoder = PreEncoded())
            @test bra.markov_mediated_mi <= bra.markov_dpi_ceiling + 1e-10
            @test bra.markov_dpi_ceiling <= bra.nonmarkov_frechet_upper + 1e-10
            if qv == 1.0
                @test bra.markov_mediated_mi <= bra.sdpi_shannon_bound + 1e-10
            end
        end
    end

    @testset "7. Show Methods Smoke Test" begin
        rng = MersenneTwister(907)
        x, y, _ = _sim_surge_mar(300, rng)
        xg = Union{Missing, Int}[rand(rng) < 0.8 ? x[t] : missing for t in 1:300]
        @test occursin("IPWArimotoResult", sprint(show, ipw_arimoto_te(xg, y; encoder = PreEncoded())))
        @test occursin("RubinMIArimotoResult", sprint(show, rubin_mi_arimoto_te(xg, y; M = 4, encoder = PreEncoded(), rng = rng)))
        @test occursin("ManskiMissingnessResult", sprint(show, manski_missingness_bounds(xg, y; delta_grid = [0.0, 0.1], encoder = PreEncoded())))
        @test occursin("OverlapShrinkageResult", sprint(show, overlap_shrinkage_arimoto_te(xg, y; n_draws = 30, encoder = PreEncoded(), rng = rng)))
        @test occursin("ClockWindowTEResult", sprint(show, clock_window_arimoto_te(collect(1.0:300.0), Float64.(x), collect(1.0:300.0), Float64.(y); horizon = 1.0, window_x = 1.0, tol_h = 0.5)))
        @test occursin("BridgeNonOverlapResult", sprint(show, bridge_nonoverlap_bounds(x[1:150], y[1:150], x[151:300], y[151:300]; encoder = PreEncoded())))
    end
end
