using Test
using Random
using Statistics
using LinearAlgebra
using RenyiTransferEntropy

@testset "Arimoto–Rényi SVAR-FCI / LPCMCI PAG Discovery (Latent Confounding)" begin

    @testset "pag_edge_string & Input Validation" begin
        @test pag_edge_string(:tail, :arrow) == "-->"
        @test pag_edge_string(:circle, :arrow) == "o->"
        @test pag_edge_string(:arrow, :arrow) == "<->"
        @test pag_edge_string(:circle, :circle) == "o-o"
        @test pag_edge_string(:arrow, :tail) == "<--"
        @test pag_edge_string(:arrow, :circle) == "<-o"
        @test pag_edge_string(:tail, :tail) == "---"
        @test pag_edge_string(:conflict, :arrow) == "x->"
        @test pag_edge_string(:conflict, :conflict) == "x-x"
        @test pag_edge_string(:none, :arrow) == ""

        rng = MersenneTwister(1)
        X = randn(rng, 80, 3)
        @test_throws ArgumentError discover_pag_network(randn(rng, 80, 1))
        @test_throws ArgumentError discover_pag_network(X; max_lag = 0)
        @test_throws ArgumentError discover_pag_network(X; q = -0.5)
        @test_throws ArgumentError discover_pag_network(X; method = :invalid)
        @test_throws ArgumentError discover_pag_network(X; method = :knn, q = 0.5)
        @test_throws ArgumentError discover_pag_network(X; adjust = :bad)
        @test_throws ArgumentError discover_pag_network(X; collider_rule = :bad)
        @test_throws ArgumentError discover_pag_network(X; alpha = 0.05, pc_alpha = 0.01)
        @test_throws DimensionMismatch discover_pag_network(X; names = ["A", "B"])
        @test_throws ArgumentError simulate_latent_var_network([0.3 * I(3)], 100, [1, 2])
        @test_throws ArgumentError simulate_latent_var_network([0.3 * I(3)], 100, [5])

        # All-NaN panel must keep best_lag == -1 and NaN summary_te (Astra P1.14)
        pag_nan = discover_pag_network(fill(NaN, 32, 2); max_lag = 1)
        @test all(==(-1), pag_nan.best_lag)
        @test all(isnan, pag_nan.summary_te)
    end

    @testset "1. Definite Latent Confounder (<->) Detection vs. PCMCI+ Conflict" begin
        # True 5-node SVAR with unobserved confounder L (index 5):
        # Observed nodes: 1=X, 2=A, 3=B, 4=Y; Latent: 5=L
        # Structure: X_{t-1} -> A_t, Y_{t-1} -> B_t, L_t -> A_t, L_t -> B_t (pure contemporaneous confounder!)
        # Exact PAG over observed {X, A, B, Y}:
        #   - X_{t-1} o-> A_t, Y_{t-1} o-> B_t
        #   - A_t <-> B_t (DEFINITE latent bidirected edge: two R0 arrowheads from X_{t-1} and Y_{t-1}!)
        #   - No direct edge A -> B or B -> A!
        M_tot = 5
        A1 = zeros(M_tot, M_tot)
        for i in 1:4; A1[i, i] = 0.40; end
        A1[5, 5] = 0.0   # white-noise latent confounder L_t
        A1[2, 1] = 0.65  # X_{t-1} -> A_t
        A1[3, 4] = 0.65  # Y_{t-1} -> B_t
        A0 = zeros(M_tot, M_tot)
        A0[2, 5] = 0.85  # L_t -> A_t
        A0[3, 5] = 0.85  # L_t -> B_t

        sim = simulate_latent_var_network([A1], 1600, [5]; A0 = A0, sigma = 0.55, rng = MersenneTwister(101))
        @test size(sim.X_obs) == (1600, 4)
        @test size(sim.X_latent) == (1600, 1)
        @test sim.observed_indices == [1, 2, 3, 4]

        pag = discover_pag_network(sim.X_obs; names = ["X", "A", "B", "Y"], max_lag = 1,
                                   alpha = 0.01, pc_alpha = 0.05, adjust = :bh,
                                   collider_rule = :conservative, use_pds = true)
        @test pag isa PAGDiscoveryResult
        @test occursin("PAGDiscoveryResult", sprint(show, pag))
        # Definite bidirected latent confounder A <-> B!
        @test pag.contemp_mark[2, 3] === :arrow
        @test pag.contemp_mark[3, 2] === :arrow
        @test pag.latent_confounded[2, 3] && pag.latent_confounded[3, 2]
        @test !pag.definite_causal[2, 3] && !pag.definite_causal[3, 2]
        # True lagged parents X -> A and Y -> B present in skeleton, no spurious X-B or Y-A
        @test pag.lag_tgt_mark[1, 2, 1] === :arrow
        @test pag.lag_tgt_mark[4, 3, 1] === :arrow
        @test !pag.skeleton[1, 3] && !pag.skeleton[4, 2]

        # Contrast with PCMCI+ (which assumes causal sufficiency and marks A-B as :conflict!)
        pcp = discover_causal_network(sim.X_obs; names = ["X", "A", "B", "Y"], max_lag = 1,
                                      include_contemporaneous = true, alpha = 0.01, pc_alpha = 0.05, adjust = :bh)
        @test pcp.contemp_graph[2, 3] === :conflict
    end

    @testset "2. Definite Causal Chain Orientation (--> via R1) Without False <->" begin
        # Observed chain without latent confounders:
        # X_{t-1} -> A_t -> B_t -> C_t (all lag-0 chain A -> B -> C seeded by lagged X_{t-1} -> A_t)
        A1 = zeros(4, 4)
        for i in 1:4; A1[i, i] = 0.35; end
        A1[2, 1] = 0.70  # X_{t-1} -> A_t
        A0 = zeros(4, 4)
        A0[3, 2] = 0.75  # A_t -> B_t
        A0[4, 3] = 0.75  # B_t -> C_t

        X = simulate_var_network([A1], 1600; A0 = A0, sigma = 0.50, rng = MersenneTwister(202))
        pag = discover_pag_network(X; names = ["X", "A", "B", "C"], max_lag = 1,
                                   alpha = 0.01, pc_alpha = 0.05, adjust = :bh,
                                   collider_rule = :conservative, use_pds = true)

        # R1 propagates definite causal tails along the chain: A --> B --> C!
        @test pag.contemp_mark[3, 2] === :tail && pag.contemp_mark[2, 3] === :arrow
        @test pag.contemp_mark[4, 3] === :tail && pag.contemp_mark[3, 4] === :arrow
        @test pag.definite_causal[2, 3] && pag.definite_causal[3, 4]
        @test !any(pag.latent_confounded)

        # Verify pag_graph_metrics
        truth_def = falses(4, 4); truth_def[2, 3] = true; truth_def[3, 4] = true
        truth_lat = falses(4, 4)
        m = pag_graph_metrics(pag; truth_definite_causal = truth_def, truth_latent_confounded = truth_lat)
        @test m.definite_causal.recall == 1.0
        @test m.latent_confounded.fp == 0
    end

    @testset "3. Discriminating Path Rule R4 (Shielded Latent Confounder & Direct Edge)" begin
        # Exact unit test of Zhang (2008) Rule R4 on a shielded triple (A, B, C):
        # Path <D, A, B, C> where D and C are non-adjacent, A is a collider on D -> A <- B
        # and A --> C (parent of C), and B o-o C.
        # Case 3A: B ∉ sepset(D, C) => R4 MUST orient A <-> B <-> C!
        M = 4; L = 1
        adj0 = falses(M, M)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (2, 4)] # D=1, A=2, B=3, C=4
            adj0[u, v] = true; adj0[v, u] = true
        end
        adj_lag = falses(M, M, L)
        sepset0 = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}((1, 4) => Tuple{Int, Int}[], (4, 1) => Tuple{Int, Int}[])
        sepset_lag = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}()

        # Pre-oriented marks: D *-> A (arrow at A), A --> C (tail at A, arrow at C),
        # B -> A (arrow at A, circle at B), B o-o C (circle at B and C)
        cm = fill(:none, M, M)
        cm[2, 1] = :circle; cm[1, 2] = :arrow   # D o-> A
        cm[4, 2] = :tail;   cm[2, 4] = :arrow   # A --> C
        cm[3, 2] = :arrow;  cm[2, 3] = :circle  # A <-o B
        cm[4, 3] = :circle; cm[3, 4] = :circle  # B o-o C
        lsrc = fill(:none, M, M, L); ltgt = fill(:none, M, M, L)

        RenyiTransferEntropy._apply_pag_closure!(cm, lsrc, ltgt, adj0, adj_lag, sepset0, sepset_lag, :conservative, M, L)
        # B ∉ sepset(D, C) => R4 orients A <-> B <-> C!
        @test cm[2, 3] === :arrow && cm[3, 2] === :arrow
        @test cm[3, 4] === :arrow && cm[4, 3] === :arrow

        # Case 3B: B ∈ sepset(D, C) => R4 MUST orient B --> C!
        sepset0_b = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}((1, 4) => [(3, 0)], (4, 1) => [(3, 0)])
        cm_b = fill(:none, M, M)
        cm_b[2, 1] = :circle; cm_b[1, 2] = :arrow
        cm_b[4, 2] = :tail;   cm_b[2, 4] = :arrow
        cm_b[3, 2] = :arrow;  cm_b[2, 3] = :circle
        cm_b[4, 3] = :circle; cm_b[3, 4] = :circle
        RenyiTransferEntropy._apply_pag_closure!(cm_b, lsrc, ltgt, adj0, adj_lag, sepset0_b, sepset_lag, :conservative, M, L)
        @test cm_b[4, 3] === :tail && cm_b[3, 4] === :arrow
    end

    @testset "4. Possible-D-Sep (PDS) Non-Local Separation Under Latent Confounders" begin
        # Classic 4-observed-node + 2-latent-confounder FCI PDS benchmark (Spirtes et al. 2000):
        #   Observed: 1=A, 2=B, 3=C, 4=D; Latent: 5=L1 (A <-> B), 6=L2 (B <-> C)
        #   True edges: A -> D, B -> D, C -> D, L1 -> {A, B}, L2 -> {B, C}
        #   Wait: here A and C are marginally independent! Even sharper PDS example:
        #   Classic 5-observed + 2-latent inducing-collider graph:
        #   Observed: 1=X, 2=A, 3=B, 4=C, 5=Y; Latent: 6=L1, 7=L2
        #   L1 -> {X, A}, L2 -> {A, C}, X -> B, B -> Y, A -> B, C -> Y (and X, Y non-adjacent):
        #   To separate X and Y, conditioning on B opens collider X -> B <- A <-> C -> Y,
        #   so we MUST ALSO condition on A or C (C is NOT adjacent to X and A is NOT adjacent to Y!).
        #   Wait: verify directly via _possible_d_sep helper AND live simulation!
        M_tot = 7
        A1 = zeros(M_tot, M_tot) # i.i.d. across time so exact contemporaneous PDS is cleanly isolated
        A0 = zeros(M_tot, M_tot)
        # 1=X, 2=A, 3=B, 4=C, 5=Y, 6=L1, 7=L2
        A0[1, 6] = 0.85; A0[2, 6] = 0.85  # L1 -> {X, A} (X <-> A)
        A0[2, 7] = 0.85; A0[4, 7] = 0.85  # L2 -> {A, C} (A <-> C)
        A0[3, 1] = 0.70; A0[3, 2] = 0.70  # X -> B <- A
        A0[5, 3] = 0.75; A0[5, 4] = 0.75  # B -> Y <- C
        # Note: X and Y are NOT adjacent; conditioning on {B} opens X -> B <- A <-> C -> Y;
        # separating {X, Y} requires {B, A} or {B, C}, where A ∈ adj(X) and C ∈ adj(Y)!
        # Let's ALSO test _possible_d_sep directly on a graph where the separator lies strictly
        # outside BOTH adj(u) and adj(v) (a 2-hop collider path u -> w1 <-> w2 <-> w3 <- v)!
        adj0_p = falses(5, 5)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (4, 5), (1, 5)]
            adj0_p[u, v] = true; adj0_p[v, u] = true
        end
        cm_p = fill(:none, 5, 5)
        cm_p[1, 2] = :arrow; cm_p[2, 1] = :circle  # 1 o-> 2
        cm_p[2, 3] = :arrow; cm_p[3, 2] = :arrow   # 2 <-> 3 (collider at 2!)
        cm_p[3, 4] = :arrow; cm_p[4, 3] = :arrow   # 3 <-> 4 (collider at 3!)
        cm_p[4, 5] = :circle; cm_p[5, 4] = :arrow  # 4 <-o 5 (collider at 4!)
        cm_p[1, 5] = :circle; cm_p[5, 1] = :circle # 1 o-o 5
        lsrc_p = fill(:none, 5, 5, 1); ltgt_p = fill(:none, 5, 5, 1)
        pds_15 = RenyiTransferEntropy._possible_d_sep(adj0_p, falses(5, 5, 1), cm_p, lsrc_p, ltgt_p, (1, 0), (5, 0), 5, 1)
        # Node (3, 0) is NOT adjacent to (1, 0) OR (5, 0), yet MUST appear in PDS((1,0), (5,0))!
        @test (3, 0) in pds_15
        @test (4, 0) in pds_15
        @test !((1, 0) in pds_15) && !((5, 0) in pds_15)

        # Live simulation check: both X and Y separated cleanly with zero false X-Y edge
        sim = simulate_latent_var_network([A1], 2000, [6, 7]; A0 = A0, sigma = 0.45, rng = MersenneTwister(404))
        pag = discover_pag_network(sim.X_obs; names = ["X", "A", "B", "C", "Y"], max_lag = 1,
                                   alpha = 0.01, pc_alpha = 0.05, adjust = :bh, use_pds = true)
        @test !pag.skeleton[1, 5] # X and Y cleanly separated!
    end

    @testset "5. Autocorrelated Latent Confounder & Lagged Bidirected (<->) Detection" begin
        # Autocorrelated latent confounder L_t = 0.70 L_{t-1} + η_t driving A_t and B_t,
        # plus lagged instruments X_{t-1} -> A_t and Y_{t-1} -> B_t.
        M_tot = 5
        A1 = zeros(M_tot, M_tot)
        A1[1, 1] = 0.45; A1[4, 4] = 0.45
        A1[5, 5] = 0.70  # persistent autocorrelated latent confounder!
        A1[2, 1] = 0.65  # X_{t-1} -> A_t
        A1[3, 4] = 0.65  # Y_{t-1} -> B_t
        A0 = zeros(M_tot, M_tot)
        A0[2, 5] = 0.85  # L_t -> A_t
        A0[3, 5] = 0.85  # L_t -> B_t

        sim = simulate_latent_var_network([A1], 2000, [5]; A0 = A0, sigma = 0.50, rng = MersenneTwister(505))
        pag = discover_pag_network(sim.X_obs; names = ["X", "A", "B", "Y"], max_lag = 1,
                                   alpha = 0.01, pc_alpha = 0.05, adjust = :bh,
                                   collider_rule = :conservative, use_pds = true)
        # Even with strongly autocorrelated latent L_t, A <-> B is identified as definite latent!
        @test pag.contemp_mark[2, 3] === :arrow && pag.contemp_mark[3, 2] === :arrow
        @test pag.latent_confounded[2, 3]
        @test !pag.definite_causal[2, 3] && !pag.definite_causal[3, 2]
        @test !pag.skeleton[1, 3] && !pag.skeleton[4, 2]
    end

    @testset "6. Conservative R0/R1 Guard Prevents Weak-Chain False Colliders" begin
        # Weak contemporaneous chain X -> B -> Y (a = b = 0.30) across 40 replicates:
        # Conservative PAG orientation must keep false collider rate (X *-> B <-* Y) <= 0.10!
        n_rep = 40
        n_false_coll = 0
        for rep in 1:n_rep
            rng = MersenneTwister(6000 + rep)
            x = randn(rng, 400); b = 0.30 .* x .+ randn(rng, 400); y = 0.30 .* b .+ randn(rng, 400)
            Xc = hcat(x, b, y)
            pag = discover_pag_network(Xc; max_lag = 1, alpha = 0.05, pc_alpha = 0.10,
                                       adjust = :none, collider_rule = :conservative, use_pds = true)
            if pag.contemp_mark[1, 2] === :arrow && pag.contemp_mark[3, 2] === :arrow
                n_false_coll += 1
            end
        end
        @test n_false_coll / n_rep <= 0.10
    end

    @testset "7. Exact Column-Permutation Equivariance" begin
        M_tot = 5
        A1 = zeros(M_tot, M_tot)
        for i in 1:4; A1[i, i] = 0.35; end
        A1[2, 1] = 0.65; A1[3, 4] = 0.65
        A0 = zeros(M_tot, M_tot)
        A0[2, 5] = 0.85; A0[3, 5] = 0.85
        sim = simulate_latent_var_network([A1], 1200, [5]; A0 = A0, sigma = 0.55, rng = MersenneTwister(707))
        base = discover_pag_network(sim.X_obs; max_lag = 1, alpha = 0.01, pc_alpha = 0.05, adjust = :bh)

        for rep in 1:10
            p = randperm(MersenneTwister(7100 + rep), 4)
            invp = invperm(p)
            rp = discover_pag_network(sim.X_obs[:, p]; max_lag = 1, alpha = 0.01, pc_alpha = 0.05, adjust = :bh)
            @test rp.contemp_mark[invp, invp] == base.contemp_mark
            @test rp.lag_src_mark[invp, invp, :] == base.lag_src_mark
            @test rp.lag_tgt_mark[invp, invp, :] == base.lag_tgt_mark
            @test rp.definite_causal[invp, invp] == base.definite_causal
            @test rp.latent_confounded[invp, invp] == base.latent_confounded
        end
    end

    @testset "8. Heteroscedastic q, Nonlinear :knn, :discrete & Missing-Value Handling" begin
        # Missing values (NaN & missing) + heteroscedastic order-q
        A1 = [0.4 0.0 0.0; 0.6 0.4 0.0; 0.0 0.6 0.4]
        X = simulate_var_network([A1], 500; sigma = 0.6, rng = MersenneTwister(808))
        Xm = Matrix{Union{Missing, Float64}}(X)
        Xm[10, 1] = missing; Xm[45, 2] = NaN; Xm[120, 3] = missing
        pag_m = discover_pag_network(Xm; max_lag = 1, alpha = 0.05, pc_alpha = 0.10, adjust = :bh)
        @test pag_m.skeleton[1, 2] && pag_m.skeleton[2, 3]

        pag_het = discover_pag_network(X; max_lag = 1, q = 0.5, heteroscedastic_strata = 2,
                                       alpha = 0.05, pc_alpha = 0.10, adjust = :bh)
        @test pag_het.q == 0.5
        @test pag_het.skeleton[1, 2] && pag_het.skeleton[2, 3]

        # Nonlinear :knn backend on quadratic coupling 1 -> 2
        A1_nl = [0.3 0.0 0.0; 0.0 0.3 0.0; 0.0 0.6 0.3]
        Xnl = simulate_var_network([A1_nl], 350; sigma = 0.45,
                                   nonlinear_edges = [(1, 2, 1, x -> 0.85 * (x^2 - 1.0))],
                                   rng = MersenneTwister(811))
        pag_knn = discover_pag_network(Xnl; max_lag = 1, method = :knn, k_nn = 5, k_perm = 5,
                                       n_surr = 149, alpha = 0.05, pc_alpha = 0.10, adjust = :bh,
                                       include_contemporaneous = false, warn_resolution = false,
                                       rng = MersenneTwister(812))
        @test pag_knn.skeleton[1, 2] && pag_knn.skeleton[2, 3]

        # Discrete Arimoto q = 0.5 backend
        pag_disc = discover_pag_network(X[1:350, :]; max_lag = 1, q = 0.5, method = :discrete,
                                        encoder = QuantileBins(3), n_surr = 149, alpha = 0.05,
                                        pc_alpha = 0.10, adjust = :bh, include_contemporaneous = false,
                                        warn_resolution = false, rng = MersenneTwister(813))
        @test pag_disc.skeleton[1, 2] && pag_disc.skeleton[2, 3]
    end

    @testset "9. Exact Oracle & Adversarial Regression Suite (Opus + Astra P0/P1)" begin
        # 9A (Astra P0.1): Exact 6-node DAG d-separation oracle where X-Y separator {A,B,U,V}
        # lies in N(X) ∪ N(Y) but NOT in N(X) or N(Y) individually (removed ONLY by PDS!)
        # Nodes: 1=X, 2=Y, 3=A, 4=B, 5=U, 6=V, 7=L1 (X<->A), 8=L2 (Y<->B)
        # Edges: L1->{X,A}, L2->{Y,B}, A->Y, B->X, U->{X,B}, V->{Y,A}
        parents_dag = Dict(
            1 => [4, 5, 7], # B->X, U->X, L1->X
            2 => [3, 6, 8], # A->Y, V->Y, L2->Y
            3 => [6, 7],    # V->A, L1->A
            4 => [5, 8],    # U->B, L2->B
            5 => Int[], 6 => Int[], 7 => Int[], 8 => Int[],
        )
        children_dag = Dict(i => Int[] for i in 1:8)
        for (ch, ps) in parents_dag, p in ps; push!(children_dag[p], ch); end

        function dag_dsep(x::Int, y::Int, Z::Set{Int})
            # Exact Bayes-ball d-separation on the 8-node DAG
            anc = copy(Z)
            q = collect(Z)
            while !isempty(q)
                u = popfirst!(q)
                for p in parents_dag[u]
                    if !(p in anc); push!(anc, p); push!(q, p); end
                end
            end
            visited = Set{Tuple{Int, Symbol}}()
            queue = Tuple{Int, Symbol}[(x, :up), (x, :down)]
            while !isempty(queue)
                u, dir = popfirst!(queue)
                u == y && return false
                (u, dir) in visited && continue
                push!(visited, (u, dir))
                if dir === :up && !(u in Z)
                    for p in parents_dag[u]; push!(queue, (p, :up)); end
                    for c in children_dag[u]; push!(queue, (c, :down)); end
                elseif dir === :down
                    if !(u in Z)
                        for c in children_dag[u]; push!(queue, (c, :down)); end
                    end
                    if u in anc
                        for p in parents_dag[u]; push!(queue, (p, :up)); end
                    end
                end
            end
            return true
        end

        function oracle_ci(src_i::Int, src_lag::Int, tgt_j::Int, conds::Vector{Tuple{Int, Int}}; symmetric::Bool = false)
            # Stationary i.i.d.-across-time oracle: lagged pairs are independent; lag-0 uses dag_dsep
            if src_lag > 0
                return (te = 0.0, te_deb = 0.0, pval = 1.0, testable = true)
            end
            Z0 = Set(w for (w, ell) in conds if ell == 0)
            indep = dag_dsep(src_i, tgt_j, Z0)
            return indep ? (te = 0.0, te_deb = 0.0, pval = 1.0, testable = true) :
                           (te = 0.5, te_deb = 0.5, pval = 0.0, testable = true)
        end

        res_pds = RenyiTransferEntropy._run_svar_fci_core(
            6, 1, oracle_ci; alpha = 0.05, pc_alpha = 0.05, adjust = :none,
            max_conds_dim = 6, use_pds = true, collider_rule = :standard,
        )
        res_nopds = RenyiTransferEntropy._run_svar_fci_core(
            6, 1, oracle_ci; alpha = 0.05, pc_alpha = 0.05, adjust = :none,
            max_conds_dim = 6, use_pds = false, collider_rule = :standard,
        )
        @test !res_pds.skel0[1, 2]       # X-Y cleanly separated by PDS!
        @test res_pds.n_pds_pruned >= 1
        @test res_nopds.skel0[1, 2]      # Without PDS, X-Y falsely remains!

        # 9B (Opus P0-3 / Astra P1.1): Shifted R2 witness A(t-1) --> B(t) <-> C(t-1) with A(t-1) o-o C(t-1)
        M2 = 3; L2 = 1
        adj0_r2 = falses(M2, M2); adj0_r2[1, 3] = true; adj0_r2[3, 1] = true
        adj_lag_r2 = falses(M2, M2, L2); adj_lag_r2[1, 2, 1] = true; adj_lag_r2[3, 2, 1] = true
        cm_r2 = fill(:none, M2, M2); cm_r2[1, 3] = :circle; cm_r2[3, 1] = :circle
        lsrc_r2 = fill(:none, M2, M2, L2); ltgt_r2 = fill(:none, M2, M2, L2)
        lsrc_r2[1, 2, 1] = :tail;  ltgt_r2[1, 2, 1] = :arrow # A(t-1) --> B(t)
        lsrc_r2[3, 2, 1] = :arrow; ltgt_r2[3, 2, 1] = :arrow # C(t-1) <-> B(t)
        RenyiTransferEntropy._apply_pag_closure!(
            cm_r2, lsrc_r2, ltgt_r2, adj0_r2, adj_lag_r2,
            Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
            Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
            :conservative, M2, L2,
        )
        @test cm_r2[1, 3] === :arrow # R2 MUST orient arrowhead at C on A-C!

        # 9C (Opus P0-1 & P0-2 / Astra P0.5 & P0.6): Missing-sepset R1 and R9 must NOT emit tails!
        # R1 under :standard with missing sepset (e.g., BH-filtered triangle edge)
        adj0_r1 = falses(3, 3); adj0_r1[1, 2] = adj0_r1[2, 1] = true; adj0_r1[2, 3] = adj0_r1[3, 2] = true
        cm_r1 = fill(:none, 3, 3)
        cm_r1[2, 1] = :circle; cm_r1[1, 2] = :arrow
        cm_r1[2, 3] = :circle; cm_r1[3, 2] = :circle
        RenyiTransferEntropy._apply_pag_closure!(
            cm_r1, fill(:none, 3, 3, 1), fill(:none, 3, 3, 1), adj0_r1, falses(3, 3, 1),
            Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
            Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
            :standard, 3, 1,
        )
        @test cm_r1[3, 2] === :circle # No false tail without certified sepset!

        # R9 with uncertified triples (A o-o B o-o D o-o C, A o-> C, no sepsets)
        adj0_r9 = falses(4, 4)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (1, 4)]; adj0_r9[u, v] = adj0_r9[v, u] = true; end
        cm_r9 = fill(:none, 4, 4)
        for (u, v) in [(1, 2), (2, 3), (3, 4)]; cm_r9[u, v] = cm_r9[v, u] = :circle; end
        cm_r9[4, 1] = :circle; cm_r9[1, 4] = :arrow # A o-> C
        RenyiTransferEntropy._apply_pag_closure!(
            cm_r9, fill(:none, 4, 4, 1), fill(:none, 4, 4, 1), adj0_r9, falses(4, 4, 1),
            Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
            Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
            :conservative, 4, 1,
        )
        @test cm_r9[4, 1] === :circle # R9 MUST NOT emit tail without certified non-colliders!

        # 9D (Astra P0.7): Repeated-vertex R9 walk (1-2-3-4-5-6-7-4-8 with 1 o-> 8 and 8 o-> 3)
        # must NOT be accepted as a simple uncovered p.d. path, and :conflict edges must be rejected!
        adj0_w = falses(8, 8)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 4), (4, 8), (1, 8), (3, 8)]
            adj0_w[u, v] = adj0_w[v, u] = true
        end
        cm_w = fill(:none, 8, 8)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 4), (4, 8)]
            cm_w[u, v] = cm_w[v, u] = :circle
        end
        cm_w[8, 1] = :circle; cm_w[1, 8] = :arrow # 1 o-> 8
        cm_w[3, 8] = :circle; cm_w[8, 3] = :arrow # 8 o-> 3
        # Provide certified sepsets for all non-adjacent pairs so ONLY simple-path rule blocks 1..8 via 2!
        sep_w = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}()
        for u in 1:8, v in (u + 1):8
            adj0_w[u, v] && continue
            sep_w[(u, v)] = [(k, 0) for k in 1:8 if k != u && k != v]
        end
        fs_w = RenyiTransferEntropy._find_uncovered_pd_first_steps(
            adj0_w, falses(8, 8, 1), cm_w, fill(:none, 8, 8, 1), fill(:none, 8, 8, 1),
            sep_w, Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
            (1, 0), (8, 0), 8, 1; require_first_certified_noncollider_with_goal = true,
        )
        @test !((2, 0) in fs_w) # Repeated-vertex walk rejected!

        # Conflict-bearing edge must NOT serve as an R9 witness
        adj0_cf = falses(4, 4)
        for (u, v) in [(1, 2), (2, 3), (3, 4), (1, 4)]; adj0_cf[u, v] = adj0_cf[v, u] = true; end
        cm_cf = fill(:none, 4, 4)
        cm_cf[1, 2] = :conflict; cm_cf[2, 1] = :circle
        cm_cf[2, 3] = cm_cf[3, 2] = :circle; cm_cf[3, 4] = cm_cf[4, 3] = :circle
        cm_cf[4, 1] = :circle; cm_cf[1, 4] = :arrow
        sep_cf = Dict((1, 3) => [(2, 0)], (2, 4) => [(3, 0)])
        fs_cf = RenyiTransferEntropy._find_uncovered_pd_first_steps(
            adj0_cf, falses(4, 4, 1), cm_cf, fill(:none, 4, 4, 1), fill(:none, 4, 4, 1),
            sep_cf, Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
            (1, 0), (4, 0), 4, 1; require_first_certified_noncollider_with_goal = true,
        )
        @test isempty(fs_cf)

        # 9E (Astra P1.6 & P1.7): Strict permutation equivariance across ALL 3 backends (incl. n_tests & p-values!)
        rng_eq = MersenneTwister(5)
        X_eq = randn(rng_eq, 100, 4) .+ randn(rng_eq, 100)
        p_rev = [4, 3, 2, 1]
        for (meth, kw) in [
            (:gaussian_copula, (max_lag = 1, adjust = :none, alpha = 0.05, pc_alpha = 0.10)),
            (:discrete, (max_lag = 1, adjust = :none, n_surr = 19, max_conds_dim = 1, warn_resolution = false)),
            (:knn, (max_lag = 1, adjust = :none, n_surr = 19, max_conds_dim = 0, warn_resolution = false)),
        ]
            a = discover_pag_network(X_eq; method = meth, rng = MersenneTwister(99), kw...)
            b = discover_pag_network(X_eq[:, p_rev]; method = meth, rng = MersenneTwister(99), kw...)
            @test a.n_tests == b.n_tests
            @test a.contemp_mark == b.contemp_mark[p_rev, p_rev]
            @test a.lag_src_mark == b.lag_src_mark[p_rev, p_rev, :]
            for i in 1:4, j in 1:4
                i == j && continue
                if isfinite(a.contemp_pvalue[i, j])
                    @test isapprox(a.contemp_pvalue[i, j], b.contemp_pvalue[p_rev[i], p_rev[j]]; atol = 1e-10)
                end
            end
        end
    end

end
