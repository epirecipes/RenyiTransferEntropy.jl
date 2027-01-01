using Test
using Random
using Statistics
using LinearAlgebra
using RenyiTransferEntropy

@testset "Automated Multivariate Causal Graph Discovery — Arimoto–Rényi PCMCI+ (v0.12.0)" begin

    @testset "1. SVAR Network Simulator & Structural Metrics" begin
        A1 = [0.6 0.0 0.0;
              0.5 0.5 0.0;
              0.0 0.5 0.5]
        X = simulate_var_network([A1], 300; sigma = 0.8, rng = MersenneTwister(11))
        @test size(X) == (300, 3)
        @test all(isfinite, X)

        # Student-t and Laplace noise options
        Xt = simulate_var_network([A1], 200; noise = :student_t, rng = MersenneTwister(12))
        Xl = simulate_var_network([A1], 200; noise = :laplace, rng = MersenneTwister(13))
        @test size(Xt) == (200, 3) && all(isfinite, Xt)
        @test size(Xl) == (200, 3) && all(isfinite, Xl)

        # Stability & validation guards
        A_unstable = [1.05 0.0; 0.0 0.5]
        @test_throws ArgumentError simulate_var_network([A_unstable], 100)
        @test_throws ArgumentError simulate_var_network([A1], 100; A0 = [0.5 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0])
        @test_throws ArgumentError simulate_var_network([A1], 100; A0 = [0.0 1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0])

        # Exact metrics on 2D and 3D adjacency
        truth = BitMatrix([false true false;
                           false false true;
                           false false false])
        disc  = BitMatrix([false true true;
                           false false false;
                           false false false])
        m = causal_graph_metrics(disc, truth)
        @test m.tp == 1 && m.fp == 1 && m.fn == 1 && m.tn == 3
        @test isapprox(m.precision, 0.5; atol = 1e-12)
        @test isapprox(m.recall, 0.5; atol = 1e-12)
        @test isapprox(m.f1, 0.5; atol = 1e-12)
        @test m.shd == 2

        t3 = falses(3, 3, 2); t3[1, 2, 1] = true; t3[2, 3, 2] = true
        d3 = copy(t3)
        m3 = causal_graph_metrics(d3, t3)
        @test m3.f1 == 1.0 && m3.shd == 0
    end

    @testset "2. Lagged PCMCI Pruning (Chain + Fork + Collider + Autocorrelated Null)" begin
        # 6-node epidemic-like VAR(2):
        #   1 (Hub) -> 2 (lag 1), 1 -> 3 (lag 1) [Fork]
        #   2 -> 4 (lag 1) [Chain 1 -> 2 -> 4]
        #   3 -> 5 (lag 2), 4 -> 5 (lag 1) [Multi-lag + Collider at 5]
        #   6 isolated with strong persistence φ = 0.85
        M = 6
        A1 = zeros(M, M)
        A2 = zeros(M, M)
        for i in 1:5; A1[i, i] = 0.55; end
        A1[6, 6] = 0.85
        A1[2, 1] = 0.50 # 1 -> 2 (lag 1)
        A1[3, 1] = 0.50 # 1 -> 3 (lag 1)
        A1[4, 2] = 0.55 # 2 -> 4 (lag 1)
        A1[5, 4] = 0.50 # 4 -> 5 (lag 1)
        A2[5, 3] = 0.45 # 3 -> 5 (lag 2)

        X = simulate_var_network([A1, A2], 900; sigma = 0.7, rng = MersenneTwister(2025))
        names = ["Hub", "East", "West", "South", "Clinic", "Isolated"]
        res = discover_causal_network(
            X; names = names, max_lag = 2, method = :gaussian_copula,
            alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
        )

        # Ground-truth summary & lagged 3D adjacency
        truth_sum = falses(M, M)
        truth_sum[1, 2] = true; truth_sum[1, 3] = true
        truth_sum[2, 4] = true; truth_sum[4, 5] = true; truth_sum[3, 5] = true

        truth_3d = falses(M, M, 2)
        truth_3d[1, 2, 1] = true; truth_3d[1, 3, 1] = true
        truth_3d[2, 4, 1] = true; truth_3d[4, 5, 1] = true; truth_3d[3, 5, 2] = true

        m_sum = causal_graph_metrics(res, truth_sum)
        m_3d  = causal_graph_metrics(res, truth_3d)
        @test m_sum.f1 >= 0.90
        @test m_3d.f1 >= 0.90
        @test m_sum.recall == 1.0
        # Chain (1 -> 4), fork (2 <-> 3), and isolated node 6 must be pruned!
        @test !res.adjacency[1, 4]
        @test !res.adjacency[2, 3] && !res.adjacency[3, 2]
        @test !any(res.adjacency[6, :]) && !any(res.adjacency[:, 6])
        # Optimal lags exact
        @test res.best_lag[1, 2] == 1 && res.best_lag[3, 5] == 2 && res.best_lag[4, 5] == 1
        # Pretty printing works
        s = sprint(show, res)
        @test occursin("CausalDiscoveryResult", s)
    end

    @testset "3. PCMCI+ Contemporaneous Skeleton, Colliders, Mediation & Meek Rules" begin
        # 3A: Lagged-contemporaneous mediated chain: (1, lag=1) -> 2 -> 3 (lag=0)
        A1_chain = [0.5 0.0 0.0;
                    0.6 0.4 0.0;
                    0.0 0.0 0.4]
        A0_chain = [0.0 0.0 0.0;
                    0.0 0.0 0.0;
                    0.0 0.7 0.0] # 2 -> 3 contemporaneously
        Xc = simulate_var_network([A1_chain], 1000; A0 = A0_chain, sigma = 0.6, rng = MersenneTwister(301))
        rc = discover_causal_network(
            Xc; names = ["A", "B", "C"], max_lag = 1, include_contemporaneous = true,
            alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
        )
        @test rc.contemp_graph[2, 3] === :directed
        @test rc.contemp_graph[3, 2] === :none
        @test rc.adjacency[1, 2] && rc.adjacency[2, 3]
        @test rc.best_lag[2, 3] == 0
        # Indirect lag-0-mediated lagged edge (1, 1) -> 3 must be pruned!
        @test !rc.adjacency[1, 3]

        # 3B: Lagged-contemporaneous collider: (1, lag=1) -> 2 <- 3 (lag=0)
        A1_col = [0.5 0.0 0.0;
                  0.6 0.4 0.0;
                  0.0 0.0 0.5]
        A0_col = [0.0 0.0 0.0;
                  0.0 0.0 0.7; # 3 -> 2 contemporaneously
                  0.0 0.0 0.0]
        Xcol = simulate_var_network([A1_col], 1000; A0 = A0_col, sigma = 0.6, rng = MersenneTwister(302))
        rcol = discover_causal_network(
            Xcol; names = ["A", "B", "C"], max_lag = 1, include_contemporaneous = true,
            alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
        )
        @test rcol.contemp_graph[3, 2] === :directed
        @test rcol.contemp_graph[2, 3] === :none
        @test rcol.adjacency[1, 2] && rcol.adjacency[3, 2]
        @test !rcol.adjacency[1, 3] && !rcol.adjacency[3, 1]

        # 3C: Pure contemporaneous unshielded collider 1 -> 2 <- 3 + Meek R1 chain 2 -> 4
        A1_meek = Diagonal([0.4, 0.4, 0.4, 0.4]) |> Matrix
        A0_meek = [0.0 0.0 0.0 0.0;
                   0.65 0.0 0.65 0.0; # 1 -> 2 and 3 -> 2
                   0.0 0.0 0.0 0.0;
                   0.0 0.70 0.0 0.0]  # 2 -> 4 (oriented by Meek R1!)
        Xm = simulate_var_network([A1_meek], 1200; A0 = A0_meek, sigma = 0.5, rng = MersenneTwister(303))
        rm = discover_causal_network(
            Xm; names = ["N1", "N2", "N3", "N4"], max_lag = 1, include_contemporaneous = true,
            alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
        )
        @test rm.contemp_graph[1, 2] === :directed
        @test rm.contemp_graph[3, 2] === :directed
        @test rm.contemp_graph[2, 4] === :directed
        @test rm.contemp_graph[1, 3] === :none
        @test rm.contemp_graph[1, 4] === :none && rm.contemp_graph[3, 4] === :none
    end

    @testset "4. Heteroscedastic Tail-Weighted (q ≠ 1) & Discrete Arimoto–Rényi PCMCI" begin
        # Surge-regime heteroscedastic epidemic network:
        # In the surge regime (node 2 high), node 2 has higher volatility AND node 1 strongly
        # predicts node 2; in the low baseline regime, node 2 has lower volatility and no forcing from 1.
        rng_h = MersenneTwister(401)
        nh = 1400
        X_het = zeros(nh, 3)
        for t in 2:nh
            X_het[t, 1] = 0.5 * X_het[t - 1, 1] + 0.8 * randn(rng_h)
            if X_het[t - 1, 2] > 0.0
                # High-volatility surge regime: strong forcing from node 1 + larger residual scale
                X_het[t, 2] = 0.4 * X_het[t - 1, 2] + 0.90 * X_het[t - 1, 1] + 1.2 * randn(rng_h)
            else
                # Calm baseline regime: low residual scale, no coupling from node 1
                X_het[t, 2] = 0.4 * X_het[t - 1, 2] + 0.35 * randn(rng_h)
            end
            X_het[t, 3] = 0.45 * X_het[t - 1, 3] + 0.50 * X_het[t - 1, 2] + 0.6 * randn(rng_h)
        end
        r_qlo = discover_causal_network(
            X_het; max_lag = 1, q = 0.5, method = :gaussian_copula,
            heteroscedastic_strata = 2, alpha = 0.05, adjust = :bh,
        )
        r_qhi = discover_causal_network(
            X_het; max_lag = 1, q = 2.0, method = :gaussian_copula,
            heteroscedastic_strata = 2, alpha = 0.05, adjust = :bh,
        )
        @test r_qlo.adjacency[1, 2] && r_qlo.adjacency[2, 3]
        @test !r_qlo.adjacency[1, 3]
        # Low-q (surge-weighting) emphasizes the high-variance surge stratum more than q = 2
        @test r_qlo.te_debiased[1, 2, 1] > r_qhi.te_debiased[1, 2, 1]

        # Discrete Arimoto–Rényi PCMCI on 3-node chain at q = 0.5 and q = 2.0
        A1_d = [0.5 0.0 0.0; 0.65 0.4 0.0; 0.0 0.65 0.4]
        X_d = simulate_var_network([A1_d], 700; sigma = 0.5, rng = MersenneTwister(402))
        for qd in (0.5, 2.0)
            rd = discover_causal_network(
                X_d; max_lag = 1, q = qd, method = :discrete,
                encoder = QuantileBins(3), n_surr = 99, alpha = 0.05, pc_alpha = 0.10,
                adjust = :bh, rng = MersenneTwister(403),
            )
            @test rd.adjacency[1, 2] && rd.adjacency[2, 3]
            @test !rd.adjacency[1, 3]
            @test !rd.adjacency[2, 1] && !rd.adjacency[3, 2]
        end
    end

    @testset "5. Nonlinear KSG-1 PCMCI (:knn) vs Gaussian Copula" begin
        # Non-monotone quadratic coupling 1 -> 2, linear 2 -> 3
        A1_nl = [0.3 0.0 0.0;
                 0.0 0.3 0.0;
                 0.0 0.6 0.3]
        X_nl = simulate_var_network(
            [A1_nl], 450; sigma = 0.45,
            nonlinear_edges = [(1, 2, 1, x -> 0.85 * (x^2 - 1.0))],
            rng = MersenneTwister(501),
        )
        r_gc = discover_causal_network(X_nl; max_lag = 1, method = :gaussian_copula, alpha = 0.05, adjust = :bh)
        r_knn = discover_causal_network(
            X_nl; max_lag = 1, q = 1.0, method = :knn, k_nn = 5, k_perm = 5, n_surr = 149,
            alpha = 0.05, pc_alpha = 0.10, adjust = :bh, rng = MersenneTwister(502),
        )
        # Linear Gaussian copula is blind to symmetric quadratic 1 -> 2, whereas KSG-1 detects it!
        @test !r_gc.adjacency[1, 2]
        @test r_knn.adjacency[1, 2]
        @test r_knn.adjacency[2, 3]
        @test !r_knn.adjacency[1, 3]
        @test !r_knn.adjacency[2, 1]

        # Reject q != 1 for :knn
        @test_throws ArgumentError discover_causal_network(X_nl; max_lag = 1, q = 2.0, method = :knn)
    end

    @testset "6. Scalability (M = 15 Network), Missing Values & Input Validation" begin
        # 15-node sparse spatial surveillance network (VAR(2), 12 true directed links)
        M = 15
        A1 = Matrix{Float64}(0.50 * I, M, M)
        A2 = zeros(M, M)
        true_edges = [
            (1, 2, 1), (1, 3, 1), (2, 4, 1), (2, 5, 1), (3, 6, 1), (3, 7, 2),
            (4, 8, 1), (5, 9, 2), (6, 10, 1), (7, 11, 1), (8, 12, 1), (9, 13, 1),
        ]
        truth_sum = falses(M, M)
        for (s, t, lag) in true_edges
            if lag == 1
                A1[t, s] = 0.50
            else
                A2[t, s] = 0.45
            end
            truth_sum[s, t] = true
        end
        X15 = simulate_var_network([A1, A2], 600; sigma = 0.65, rng = MersenneTwister(601))
        r15 = discover_causal_network(
            X15; max_lag = 2, method = :gaussian_copula, alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
        )
        m15 = causal_graph_metrics(r15, truth_sum)
        @test m15.f1 >= 0.85
        @test m15.recall >= 0.90
        @test m15.fdr <= 0.20

        # Panel with 5% random missing/NaN entries recovers 4-node network cleanly
        A1_4 = [0.5 0.0 0.0 0.0;
                0.55 0.45 0.0 0.0;
                0.0 0.55 0.45 0.0;
                0.0 0.0 0.0 0.7]
        X4 = simulate_var_network([A1_4], 500; sigma = 0.6, rng = MersenneTwister(602))
        X4_miss = Matrix{Union{Missing, Float64}}(X4)
        rng_m = MersenneTwister(603)
        for idx in eachindex(X4_miss)
            rand(rng_m) < 0.04 && (X4_miss[idx] = rand(rng_m) < 0.5 ? missing : NaN)
        end
        r4 = discover_causal_network(X4_miss; max_lag = 1, alpha = 0.05, adjust = :bh)
        @test r4.adjacency[1, 2] && r4.adjacency[2, 3]
        @test !r4.adjacency[1, 3] && !r4.adjacency[4, 1]

        # Input validation guards
        @test_throws ArgumentError discover_causal_network(randn(100, 1))
        @test_throws ArgumentError discover_causal_network(randn(50, 3); max_lag = 0)
        @test_throws ArgumentError discover_causal_network(randn(50, 3); q = 0.0)
        @test_throws ArgumentError discover_causal_network(randn(50, 3); method = :bad)
        @test_throws ArgumentError discover_causal_network(randn(60, 3); method = :knn, n_surr = 0)
        @test_throws ArgumentError discover_causal_network(randn(60, 3); method = :discrete, n_surr = 0)
        @test_throws ArgumentError discover_causal_network(randn(60, 3); method = :knn, k_nn = 0)
        @test_throws DimensionMismatch discover_causal_network(randn(50, 3); names = ["A", "B"])
    end

    @testset "7. Audit Regression Tests (Diamond, Lost-Sepset, Inf-TE, Permutation Equivariance)" begin
        # 7A (P0.1): Two-mediator diamond X(t-1) -> {A(t), B(t)} -> Y(t)
        # Joint lagged + lag-0 skeleton must prune direct X(t-1) -> Y(t) and orient A->Y, B->Y!
        rng_d = MersenneTwister(7)
        nd = 2500
        xd = randn(rng_d, nd)
        ad = circshift(xd, 1) .+ randn(rng_d, nd)
        bd = circshift(xd, 1) .+ randn(rng_d, nd)
        yd = ad .+ bd .+ randn(rng_d, nd)
        r_diam = discover_causal_network(
            hcat(xd, ad, bd, yd);
            names = ["X", "A", "B", "Y"], max_lag = 1, include_contemporaneous = true,
            adjust = :none, alpha = 0.005, pc_alpha = 0.005,
        )
        @test !r_diam.adjacency[1, 4] # Spurious direct X(t-1) -> Y(t) pruned by {A(t), B(t)}!
        @test r_diam.adjacency[1, 2] && r_diam.adjacency[1, 3]
        @test r_diam.contemp_graph[2, 4] === :directed
        @test r_diam.contemp_graph[3, 4] === :directed

        # 7B (P0.2): Chain X -> B -> Y with p(X, Y) in (alpha, pc_alpha) MUST NOT create false collider!
        rng_c = MersenneTwister(94)
        xc = randn(rng_c, 500)
        bc = 0.3 .* xc .+ randn(rng_c, 500)
        yc = 0.3 .* bc .+ randn(rng_c, 500)
        r_chain = discover_causal_network(
            hcat(xc, bc, yc); max_lag = 1, include_contemporaneous = true,
            pc_alpha = 0.10, alpha = 0.05, adjust = :none,
        )
        @test !(r_chain.contemp_graph[1, 2] === :directed && r_chain.contemp_graph[3, 2] === :directed)

        # 7C (P0.3 & P1.12): Perfect lagged copy preserved (TE = Inf -> adjacency = true),
        # and duplicated variable gives exact 0 / p = 1 when conditioned on copy!
        x_perf = randn(MersenneTwister(4), 200)
        r_perf = discover_causal_network(hcat(x_perf, circshift(x_perf, 1)); max_lag = 1)
        @test isinf(r_perf.te[1, 2, 1]) && r_perf.pvalue_adj[1, 2, 1] == 0.0
        @test r_perf.adjacency[1, 2]
        @test r_perf.best_lag[1, 2] == 1

        # Duplicated series: V3 == V1, V2_t = 0.6 V1_{t-1} + eps -> conditioning on V1 leaves V3 collinear
        rng_dup = MersenneTwister(88)
        v1 = randn(rng_dup, 300)
        v2 = zeros(300)
        for t in 2:300; v2[t] = 0.6 * v1[t - 1] + 0.5 * randn(rng_dup); end
        fit_dup = RenyiTransferEntropy._nested_fwl_fit(v2[2:end], reshape(v1[1:end-1], :, 1), reshape(v1[1:end-1], :, 1))
        @test fit_dup.df1 == 0

        # 7D (P1.5): Exact column-permutation equivariance for PCMCI+
        A1_p = Matrix(Diagonal([0.4, 0.4, 0.4, 0.4]))
        A0_p = [0.0 0.0 0.0 0.0;
                0.65 0.0 0.65 0.0;
                0.0 0.0 0.0 0.0;
                0.0 0.70 0.0 0.0]
        Xp = simulate_var_network([A1_p], 900; A0 = A0_p, sigma = 0.5, rng = MersenneTwister(704))
        perm = [3, 1, 4, 2]
        invp = invperm(perm)
        r_orig = discover_causal_network(Xp; max_lag = 1, include_contemporaneous = true, alpha = 0.05)
        r_perm = discover_causal_network(Xp[:, perm]; max_lag = 1, include_contemporaneous = true, alpha = 0.05)
        @test r_orig.adjacency == r_perm.adjacency[invp, invp]
        @test r_orig.contemp_graph == r_perm.contemp_graph[invp, invp]

        # 7E (P1.3): include_autolags=false still conditions on self-history and orients lag-0 cleanly
        A1_a = [0.65 0.0; 0.0 0.4]
        A0_a = [0.0 0.0; 0.75 0.0] # 1 -> 2 contemporaneously
        Xa = simulate_var_network([A1_a], 900; A0 = A0_a, sigma = 0.5, rng = MersenneTwister(705))
        r_noauto = discover_causal_network(Xa; max_lag = 1, include_contemporaneous = true,
                                           include_autolags = false, alpha = 0.05)
        @test r_noauto.contemp_graph[1, 2] === :directed
        @test !r_noauto.adjacency[2, 1]
        @test all(isnan, r_noauto.autolag_te)

        # 7F (P1.8 & P1.9): Exact heteroscedastic zero-SD limit at q=0.5 (1.0 bit, NOT Inf!)
        # and use_hac=false respected in stratified mode
        inv_l2 = 1.0 / log(2.0)
        @test isapprox(RenyiTransferEntropy._weighted_arimoto_sd_contrast([0.0, 0.0], [-Inf, 0.0], [0.5, 0.5], 1.0, inv_l2), 1.0; atol = 1e-12)
        @test isinf(RenyiTransferEntropy._weighted_arimoto_sd_contrast([0.0, 0.0], [-Inf, 0.0], [0.5, 0.5], 0.0, inv_l2))
        @test isinf(RenyiTransferEntropy._weighted_arimoto_sd_contrast([0.0, 0.0], [-Inf, 0.0], [0.5, 0.5], -0.5, inv_l2))
        r_nohac = discover_causal_network(Xa; max_lag = 1, q = 0.5, heteroscedastic_strata = 2,
                                          use_hac = false, warn_resolution = false)
        @test r_nohac isa CausalDiscoveryResult

        # 7G (P1.11, P2.4, P2.5, P2.9): Constant KSG input, sparse PreEncoded labels, OrdinalPattern w/ NaN, cyclic A0 guard
        x_const = ones(100)
        y_inc = collect(1.0:100.0)
        r_const = discover_causal_network(hcat(x_const, y_inc); max_lag = 1, method = :knn,
                                          n_surr = 19, warn_resolution = false, rng = MersenneTwister(706))
        @test r_const.te[1, 2, 1] == 0.0 && r_const.pvalue[1, 2, 1] == 1.0

        # Sparse PreEncoded labels (e.g., 10_000, 20_000) must not allocate giant dense arrays
        rng_sp = MersenneTwister(707)
        s1 = rand(rng_sp, [10_000, 20_000], 300)
        s2 = vcat(10_000, s1[1:end-1])
        r_sp = discover_causal_network(hcat(s1, s2); max_lag = 1, method = :discrete,
                                       encoder = PreEncoded(), n_surr = 49, warn_resolution = false,
                                       rng = MersenneTwister(708))
        @test r_sp.adjacency[1, 2] && !r_sp.adjacency[2, 1]

        # OrdinalPattern with interior NaN gap runs cleanly without crashing
        Xo = copy(Xa[1:250, :])
        Xo[50, 1] = NaN
        r_ord = discover_causal_network(Xo; max_lag = 1, method = :discrete,
                                        encoder = OrdinalPattern(3, 1), n_surr = 29,
                                        warn_resolution = false, rng = MersenneTwister(709))
        @test r_ord isa CausalDiscoveryResult

        # Cyclic invertible A0 rejected by simulate_var_network; out-of-range nonlinear lag rejected
        A0_cyc = [0.0 0.5; 0.5 0.0] # invertible (det = 0.75) but cyclic!
        @test_throws ArgumentError simulate_var_network([0.3 * Matrix{Float64}(I, 2, 2)], 100; A0 = A0_cyc)
        @test_throws ArgumentError simulate_var_network([0.3 * Matrix{Float64}(I, 2, 2)], 100;
                                                        nonlinear_edges = [(1, 2, 0, identity)])
    end

end
