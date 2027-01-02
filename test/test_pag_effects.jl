using Test
using Random
using Statistics
using LinearAlgebra
using RenyiTransferEntropy

# Helper: build a synthetic PAGDiscoveryResult directly from explicit mark matrices for exact oracle tests
function _mock_pag(
    names::Vector{String},
    cm::Matrix{Symbol};
    lsrc::Union{Nothing, Array{Symbol, 3}} = nothing,
    ltgt::Union{Nothing, Array{Symbol, 3}} = nothing,
    max_lag::Int = 1,
    collider_rule::Symbol = :standard,
    include_contemporaneous::Bool = true,
    pv_override::Union{Nothing, Array{Float64, 3}} = nothing,
    cpv_override::Union{Nothing, Matrix{Float64}} = nothing,
    sepset0::Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int}, Vector{Tuple{Int, Int}}}(),
    sepset_lag::Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}} = Dict{Tuple{Int, Int, Int}, Vector{Tuple{Int, Int}}}(),
    has_sepsets::Bool = false,
    base::Float64 = 2.0,
)
    M = length(names)
    ls = lsrc === nothing ? fill(:none, M, M, max_lag) : lsrc
    lt = ltgt === nothing ? fill(:none, M, M, max_lag) : ltgt
    te = fill(0.1, M, M, max_lag)
    pv = pv_override === nothing ? fill(0.001, M, M, max_lag) : pv_override
    cte = fill(0.1, M, M)
    cpv = cpv_override === nothing ? fill(include_contemporaneous ? 0.001 : NaN, M, M) : cpv_override
    for i in 1:M
        cte[i, i] = NaN; cpv[i, i] = NaN
    end
    def = falses(M, M); poss = falses(M, M); lat = falses(M, M); skel = falses(M, M)
    for i in 1:M, j in 1:M
        i == j && continue
        if cm[i, j] !== :none && cm[j, i] !== :none
            skel[i, j] = true; skel[j, i] = true
            (cm[j, i] === :tail && cm[i, j] === :arrow) && (def[i, j] = true; poss[i, j] = true)
            (cm[j, i] === :arrow && cm[i, j] === :arrow) && (lat[i, j] = true; lat[j, i] = true)
            (cm[j, i] === :circle) && (poss[i, j] = true)
        end
        for l in 1:max_lag
            if ls[i, j, l] !== :none && lt[i, j, l] !== :none
                skel[i, j] = true; skel[j, i] = true
                (ls[i, j, l] === :tail && lt[i, j, l] === :arrow) && (def[i, j] = true; poss[i, j] = true)
                (ls[i, j, l] === :arrow && lt[i, j, l] === :arrow) && (lat[i, j] = true; lat[j, i] = true)
                (ls[i, j, l] === :circle && lt[i, j, l] === :arrow) && (poss[i, j] = true)
            end
        end
    end
    return PAGDiscoveryResult(
        names, te, copy(te), pv, copy(pv), ls, lt,
        cte, copy(cte), cpv, copy(cpv), cm,
        fill(0.1, M, M), fill(0.001, M, M), fill(0.001, M, M), fill(0, M, M),
        def, poss, lat, skel,
        fill(0.1, M, max_lag), fill(0.001, M, max_lag), fill(0.001, M, max_lag),
        0, 1.0, max_lag, :gaussian_copula, 0.05, 0.05, :bh, :joint, collider_rule,
        true, include_contemporaneous, 500, 10, base,
        true, sepset0, sepset_lag, has_sepsets,
    )
end

@inline function _set0!(cm::Matrix{Symbol}, u::Int, v::Int, m_u::Symbol, m_v::Symbol)
    cm[v, u] = m_u
    cm[u, v] = m_v
end

@testset "PAG Edge Visibility, Perković GAC & LV-IDA Effect Bounds" begin

    @testset "1. Zhang (2008, JMLR Def. 8 & Lemma 9) Exact Visibility Oracles" begin
        # 1A: Case 1 (Direct arrowhead Z *-> X --> Y with Z ∉ adj(Y))
        cm = fill(:none, 3, 3) # 1=Z, 2=X, 3=Y
        _set0!(cm, 1, 2, :circle, :arrow) # Z o-> X
        _set0!(cm, 2, 3, :tail, :arrow)   # X --> Y
        pag = _mock_pag(["Z", "X", "Y"], cm)
        vis = pag_visible_edges(pag)
        @test vis isa PAGVisibilityResult
        @test occursin("PAGVisibilityResult", sprint(show, vis))
        @test vis.n_definite == 1 && vis.n_visible == 1 && vis.n_invisible == 0
        @test vis.visible_contemp[2, 3] && vis.visible_any[2, 3]
        @test vis.edges[1].witness_type === :direct_arrowhead
        @test vis.edges[1].witness_path == [(1, 0)]

        # 1B: Shielded triangle Z o-> X --> Y and Z o-> Y -> INVISIBLE!
        cm_sh = copy(cm)
        _set0!(cm_sh, 1, 3, :circle, :arrow)
        vis_sh = pag_visible_edges(_mock_pag(["Z", "X", "Y"], cm_sh))
        @test vis_sh.n_definite == 1 && vis_sh.n_visible == 0 && vis_sh.n_invisible == 1
        @test !vis_sh.visible_contemp[2, 3]
        @test vis_sh.edges[1].witness_type === :none

        # 1C: Case 2 (Collider path Z o-> V1 <-> V2 <-> X with V1 --> Y, V2 --> Y, Z ∉ adj(Y))
        cm2 = fill(:none, 5, 5) # 1=Z, 2=V1, 3=V2, 4=X, 5=Y
        _set0!(cm2, 1, 2, :circle, :arrow) # Z o-> V1
        _set0!(cm2, 2, 3, :arrow, :arrow)  # V1 <-> V2
        _set0!(cm2, 3, 4, :arrow, :arrow)  # V2 <-> X
        _set0!(cm2, 2, 5, :tail, :arrow)   # V1 --> Y
        _set0!(cm2, 3, 5, :tail, :arrow)   # V2 --> Y
        _set0!(cm2, 4, 5, :tail, :arrow)   # X --> Y
        vis2 = pag_visible_edges(_mock_pag(["Z", "V1", "V2", "X", "Y"], cm2))
        @test vis2.visible_contemp[2, 5]
        @test vis2.visible_contemp[3, 5]
        @test vis2.visible_contemp[4, 5]
        e_xy = only(filter(e -> e.source == (4, 0) && e.target == (5, 0), vis2.edges))
        @test e_xy.witness_type === :collider_path
        @test e_xy.witness_path == [(1, 0), (2, 0), (3, 0)]

        # Break parent condition V1 o-> Y -> V2 --> Y and X --> Y become invisible
        cm2_bad = copy(cm2)
        _set0!(cm2_bad, 2, 5, :circle, :arrow)
        vis2_bad = pag_visible_edges(_mock_pag(["Z", "V1", "V2", "X", "Y"], cm2_bad))
        @test !vis2_bad.visible_contemp[4, 5]
        @test !vis2_bad.visible_contemp[3, 5]

        # 1D: Conflict quarantine — conflicted witness Z x-> X must NOT certify visibility
        cm_cf = copy(cm)
        _set0!(cm_cf, 1, 2, :conflict, :arrow)
        vis_cf = pag_visible_edges(_mock_pag(["Z", "X", "Y"], cm_cf))
        @test !vis_cf.visible_contemp[2, 3]

        # 1E: Lagged visibility — Z(t-1) o-> X(t) --> Y(t)
        cm_lag = fill(:none, 3, 3)
        _set0!(cm_lag, 2, 3, :tail, :arrow)
        lsrc = fill(:none, 3, 3, 1); ltgt = fill(:none, 3, 3, 1)
        lsrc[1, 2, 1] = :circle; ltgt[1, 2, 1] = :arrow
        vis_lag = pag_visible_edges(_mock_pag(["Z", "X", "Y"], cm_lag; lsrc = lsrc, ltgt = ltgt))
        @test vis_lag.visible_contemp[2, 3]
        @test vis_lag.edges[1].witness_path == [(1, 1)]

        # 1F (G2 Regression): Past witness outside 0:L!
        # L=1, Z(t-2) --> X(t-1) --> Y(t): Z(t-2) is at lag 2 > L=1 and non-adjacent to Y(t)!
        cm_g2 = fill(:none, 3, 3) # 1=Z, 2=X, 3=Y
        lsrc_g2 = fill(:none, 3, 3, 1); ltgt_g2 = fill(:none, 3, 3, 1)
        lsrc_g2[1, 2, 1] = :tail; ltgt_g2[1, 2, 1] = :arrow # Z(t-1) --> X(t) (so Z(t-2) --> X(t-1))
        lsrc_g2[2, 3, 1] = :tail; ltgt_g2[2, 3, 1] = :arrow # X(t-1) --> Y(t)
        pag_g2 = _mock_pag(["Z", "X", "Y"], cm_g2; lsrc = lsrc_g2, ltgt = ltgt_g2, max_lag = 1)
        vis_g2 = pag_visible_edges(pag_g2)
        @test vis_g2.visible_lagged[2, 3, 1]
        e_g2 = only(filter(e -> e.source == (2, 1) && e.target == (3, 0), vis_g2.edges))
        @test e_g2.witness_type === :direct_arrowhead && e_g2.witness_path == [(1, 2)]
        adj_g2 = pag_adjustment_sets(pag_g2, "X", "Y"; src_lag = 1)
        @test adj_g2.status === :amenable && adj_g2.identifiable

        # 1G (G2 Future Bidirected Witness): X(t-1) --> Y(t) with bidirected X(t-1) <-> F(t), F(t) ∉ adj(Y(t))
        cm_g2f = fill(:none, 3, 3) # 1=F, 2=X, 3=Y
        lsrc_g2f = fill(:none, 3, 3, 1); ltgt_g2f = fill(:none, 3, 3, 1)
        lsrc_g2f[2, 3, 1] = :tail;  ltgt_g2f[2, 3, 1] = :arrow # X(t-1) --> Y(t)
        lsrc_g2f[2, 1, 1] = :arrow; ltgt_g2f[2, 1, 1] = :arrow # X(t-1) <-> F(t)
        vis_g2f = pag_visible_edges(_mock_pag(["F", "X", "Y"], cm_g2f; lsrc = lsrc_g2f, ltgt = ltgt_g2f, max_lag = 1))
        @test vis_g2f.visible_lagged[2, 3, 1]
        e_g2f = only(filter(e -> e.source == (2, 1) && e.target == (3, 0), vis_g2f.edges))
        @test e_g2f.witness_path == [(1, 0)]

        # 1H (Opus P0-2): include_autolags=false in discover_pag_network preserves structural self-lag marks!
        A1_auto = [0.75 0.0; 0.0 0.25]
        A0_auto = [0.0 0.0; 0.70 0.0] # X(t-1) -> X(t) -> Y(t)
        X_auto = simulate_var_network([A1_auto], 900; A0 = A0_auto, sigma = 0.5, rng = MersenneTwister(111))
        pag_noauto = discover_pag_network(X_auto; names = ["X", "Y"], max_lag = 1,
                                          include_autolags = false, alpha = 0.01, pc_alpha = 0.05)
        @test all(isnan, pag_noauto.autolag_te)
        @test pag_noauto.lag_src_mark[1, 1, 1] !== :none # self-lag PAG mark preserved!
        adj_auto = pag_adjustment_sets(pag_noauto, "X", "Y"; src_lag = 1)
        @test adj_auto.status !== :identifiably_zero # must NOT falsely certify zero effect!
    end

    @testset "2. Perković GAC Oracles & Exact Audit Counterexamples (G1, G3–G8, P0-1..P0-5)" begin
        # 2A: Basic confounded visible edge + Forb(X, Y) semantics (G7: X ∉ Forb!)
        cm = fill(:none, 4, 4) # 1=W, 2=C, 3=X, 4=Y
        _set0!(cm, 1, 3, :circle, :arrow)
        _set0!(cm, 2, 3, :tail, :arrow)
        _set0!(cm, 2, 4, :tail, :arrow)
        _set0!(cm, 3, 4, :tail, :arrow)
        adj = pag_adjustment_sets(_mock_pag(["W", "C", "X", "Y"], cm), "X", "Y")
        @test adj.status === :amenable && adj.amenable && adj.identifiable
        @test adj.forbidden_set == [(4, 0)] # G7: Forb({X}, {Y}) = {Y}, excludes X!
        @test (2, 0) in adj.canonical_set && !((3, 0) in adj.canonical_set)
        @test [(2, 0)] in adj.minimal_sets

        # 2B: M-bias collider
        cm_m = fill(:none, 6, 6) # 1=W, 2=X, 3=Y, 4=U1, 5=U2, 6=M
        _set0!(cm_m, 1, 2, :circle, :arrow); _set0!(cm_m, 2, 3, :tail, :arrow)
        _set0!(cm_m, 4, 2, :tail, :arrow);   _set0!(cm_m, 4, 6, :tail, :arrow)
        _set0!(cm_m, 5, 6, :tail, :arrow);   _set0!(cm_m, 5, 3, :tail, :arrow)
        adj_m = pag_adjustment_sets(_mock_pag(["W", "X", "Y", "U1", "U2", "M"], cm_m), "X", "Y")
        @test adj_m.status === :amenable && adj_m.identifiable
        @test !((6, 0) in adj_m.canonical_set)
        @test Tuple{Int, Int}[] in adj_m.minimal_sets

        # 2C: Forbidden descendant of mediator
        cm_f = fill(:none, 5, 5) # 1=W, 2=X, 3=M, 4=Y, 5=D
        _set0!(cm_f, 1, 2, :circle, :arrow); _set0!(cm_f, 2, 3, :tail, :arrow)
        _set0!(cm_f, 3, 4, :tail, :arrow);   _set0!(cm_f, 3, 5, :tail, :arrow)
        adj_f = pag_adjustment_sets(_mock_pag(["W", "X", "M", "Y", "D"], cm_f), "X", "Y")
        @test adj_f.status === :amenable && adj_f.identifiable
        @test (3, 0) in adj_f.forbidden_set && (5, 0) in adj_f.forbidden_set
        @test !((2, 0) in adj_f.forbidden_set) # X excluded from Forb!
        @test !((3, 0) in adj_f.canonical_set) && !((5, 0) in adj_f.canonical_set)

        # 2D (G7): :identifiably_zero on X <-> Y returns canonical_set === nothing and empty minimal_sets!
        cm_z = fill(:none, 2, 2); _set0!(cm_z, 1, 2, :arrow, :arrow)
        adj_z = pag_adjustment_sets(_mock_pag(["X", "Y"], cm_z), "X", "Y")
        @test adj_z.status === :identifiably_zero && adj_z.identifiable
        @test adj_z.canonical_set === nothing && isempty(adj_z.minimal_sets)

        # 2E (Non-ancestral input robustness — Astra T2): X --> M --> Y + X <-> Y returns :no_valid_set
        cm_u = copy(cm_f); _set0!(cm_u, 2, 4, :arrow, :arrow)
        adj_u = pag_adjustment_sets(_mock_pag(["W", "X", "M", "Y", "D"], cm_u), "X", "Y")
        @test adj_u.amenable && !adj_u.identifiable && adj_u.status === :no_valid_set
        @test adj_u.blocking_path == [(2, 0), (4, 0)]

        # 2F (G1 / Opus P0-1 Regression): Older-than-window confounding!
        # L=1, src_lag=1: W(t-1) -> X(t-1) -> M(t-1) -> Y(t), C(t-2) -> X(t-1), C(t-2) -> M(t-1)
        # 1=W, 2=C, 3=X, 4=M, 5=Y
        cm_g1 = fill(:none, 5, 5)
        _set0!(cm_g1, 1, 3, :tail, :arrow) # W -> X
        _set0!(cm_g1, 3, 4, :tail, :arrow) # X -> M
        lsrc_g1 = fill(:none, 5, 5, 1); ltgt_g1 = fill(:none, 5, 5, 1)
        lsrc_g1[2, 3, 1] = :tail; ltgt_g1[2, 3, 1] = :arrow # C(t-1) -> X(t)
        lsrc_g1[2, 4, 1] = :tail; ltgt_g1[2, 4, 1] = :arrow # C(t-1) -> M(t)
        lsrc_g1[4, 5, 1] = :tail; ltgt_g1[4, 5, 1] = :arrow # M(t-1) -> Y(t)
        pag_g1 = _mock_pag(["W", "C", "X", "M", "Y"], cm_g1; lsrc = lsrc_g1, ltgt = ltgt_g1, max_lag = 1)

        # At truncated horizon=1: MUST refuse to certify (:boundary_unresolved)!
        adj_g1_h1 = pag_adjustment_sets(pag_g1, "X", "Y"; src_lag = 1, horizon = 1)
        @test adj_g1_h1.status === :boundary_unresolved && !adj_g1_h1.identifiable && !adj_g1_h1.boundary_certified

        # At default horizon (auto H = src_lag + L = 2): MUST include C(t-2) and recover true β = 1.0!
        adj_g1_auto = pag_adjustment_sets(pag_g1, "X", "Y"; src_lag = 1)
        @test adj_g1_auto.status === :amenable && adj_g1_auto.identifiable && adj_g1_auto.boundary_certified
        @test adj_g1_auto.horizon == 2
        @test (2, 2) in adj_g1_auto.canonical_set # C(t-2)!
        @test [(2, 2)] in adj_g1_auto.minimal_sets

        # Numerical verification on Astra's G1 DGP: true total effect = 1.0 (old buggy code gave 1.509!)
        rng_g1 = MersenneTwister(2027)
        N_g1 = 6000
        W_g1 = randn(rng_g1, N_g1); C_g1 = randn(rng_g1, N_g1)
        X_g1 = zeros(N_g1); M_g1 = zeros(N_g1); Y_g1 = zeros(N_g1)
        for s in 2:N_g1
            X_g1[s] = W_g1[s] + C_g1[s - 1] + randn(rng_g1)
            M_g1[s] = X_g1[s] + C_g1[s - 1] + randn(rng_g1)
            Y_g1[s] = M_g1[s - 1] + randn(rng_g1)
        end
        mat_g1 = hcat(W_g1, C_g1, X_g1, M_g1, Y_g1)
        eff_g1 = pag_effect_bounds(pag_g1, mat_g1, "X", "Y"; src_lag = 1)
        @test eff_g1.status === :point_identified && eff_g1.bounded && eff_g1.boundary_certified
        @test abs(eff_g1.beta_hat - 1.0) < 0.05 # unbiased! (was 1.509!)
        @test eff_g1.ci_lower < 1.0 < eff_g1.ci_upper
        eff_g1_h1 = pag_effect_bounds(pag_g1, mat_g1, "X", "Y"; src_lag = 1, horizon = 1)
        @test eff_g1_h1.status === :boundary_unresolved && !eff_g1_h1.bounded

        # 2G (Opus P0-1 #2): Minimal set at src_lag=0, L=2 with C(t-3) -> A(t-2) -> X(t) and C(t-3) -> B(t-1) -> Y(t)
        # 1=W, 2=C, 3=A, 4=B, 5=X, 6=Y
        cm_p1 = fill(:none, 6, 6); _set0!(cm_p1, 5, 6, :tail, :arrow) # X(t) -> Y(t)
        ls_p1 = fill(:none, 6, 6, 2); lt_p1 = fill(:none, 6, 6, 2)
        ls_p1[1, 5, 1] = :tail; lt_p1[1, 5, 1] = :arrow # W(t-1) -> X(t)
        ls_p1[2, 3, 1] = :tail; lt_p1[2, 3, 1] = :arrow # C(t-1) -> A(t) (so C(t-3) -> A(t-2))
        ls_p1[3, 5, 2] = :tail; lt_p1[3, 5, 2] = :arrow # A(t-2) -> X(t)
        ls_p1[2, 4, 2] = :tail; lt_p1[2, 4, 2] = :arrow # C(t-2) -> B(t) (so C(t-3) -> B(t-1))
        ls_p1[4, 6, 1] = :tail; lt_p1[4, 6, 1] = :arrow # B(t-1) -> Y(t)
        pag_p1 = _mock_pag(["W", "C", "A", "B", "X", "Y"], cm_p1; lsrc = ls_p1, ltgt = lt_p1, max_lag = 2)
        adj_p1 = pag_adjustment_sets(pag_p1, "X", "Y"; src_lag = 0)
        @test adj_p1.status === :amenable && adj_p1.identifiable && adj_p1.boundary_certified
        @test !(Tuple{Int, Int}[] in adj_p1.minimal_sets) # empty set MUST be rejected!
        @test [(3, 2)] in adj_p1.minimal_sets # {A(t-2)} blocks!
        @test [(4, 1)] in adj_p1.minimal_sets # {B(t-1)} blocks!

        # 2H (G3 / Opus P0-5 Regression): 18-node DAG with 2^13 = 8192 paths!
        # 1=W, 2=X, 3:16=M1..M14 (complete DAG -> Y), 17=Y, 18=B (X -> B -> Y, W -> B so X->B invisible!)
        cm_g3 = fill(:none, 18, 18)
        _set0!(cm_g3, 1, 2, :tail, :arrow)  # W -> X
        _set0!(cm_g3, 2, 3, :tail, :arrow)  # X -> M1 (visible via W)
        for a in 3:16, b in (a + 1):17
            _set0!(cm_g3, a, b, :tail, :arrow)
        end
        _set0!(cm_g3, 2, 18, :tail, :arrow)  # X -> B (INVISIBLE because W -> B!)
        _set0!(cm_g3, 18, 17, :tail, :arrow) # B -> Y
        _set0!(cm_g3, 1, 18, :tail, :arrow)  # W -> B
        names_g3 = vcat(["W", "X"], ["M$i" for i in 1:14], ["Y", "B"])
        adj_g3 = pag_adjustment_sets(_mock_pag(names_g3, cm_g3), "X", "Y")
        @test adj_g3.status === :not_amenable && !adj_g3.amenable && !adj_g3.identifiable
        @test (18, 0) in adj_g3.forbidden_set # mediator B MUST be forbidden!

        # 2I (G4 Regression — Astra's 52-MAG exact oracle!):
        # 1=W, 2=X, 3=Y, 4=A, 5=B, 6=C
        cm_52 = fill(:none, 6, 6)
        _set0!(cm_52, 1, 2, :circle, :arrow)  # W o-> X
        _set0!(cm_52, 2, 3, :tail, :arrow)    # X --> Y
        _set0!(cm_52, 4, 2, :circle, :arrow)  # A o-> X
        _set0!(cm_52, 5, 2, :circle, :arrow)  # B o-> X
        _set0!(cm_52, 4, 5, :circle, :circle) # A o-o B
        _set0!(cm_52, 4, 6, :circle, :circle) # A o-o C
        _set0!(cm_52, 5, 6, :circle, :circle) # B o-o C
        _set0!(cm_52, 5, 3, :tail, :arrow)    # B --> Y
        _set0!(cm_52, 6, 3, :tail, :arrow)    # C --> Y
        pag_52 = _mock_pag(["W", "X", "Y", "A", "B", "C"], cm_52; collider_rule = :standard)
        adj_52 = pag_adjustment_sets(pag_52, "X", "Y")
        @test adj_52.status === :amenable && adj_52.identifiable
        @test [(4, 0), (5, 0)] in adj_52.minimal_sets # {A, B} MUST be accepted!
        @test [(5, 0), (6, 0)] in adj_52.minimal_sets # {B, C} MUST be accepted!
        @test length(adj_52.minimal_sets) == 2
        # Verify exact MAG enumeration count == 52!
        em52 = RenyiTransferEntropy._enumerate_valid_mags(
            cm_52, pag_52.lag_src_mark, pag_52.lag_tgt_mark, 6, 1, 1, 2, 3;
            collider_rule = :standard, max_mags = 500,
        )
        @test !em52.truncated && length(em52.mags) == 52

        # 2J (G5 Regression — Astra's 116-MAG exact oracle!):
        # 1=W, 2=X, 3=Y, 4=B, 5=D, 6=F, 7=E, 8=C
        cm_116 = fill(:none, 8, 8)
        _set0!(cm_116, 1, 2, :circle, :arrow)  # W o-> X
        _set0!(cm_116, 2, 3, :tail, :arrow)    # X --> Y
        _set0!(cm_116, 4, 2, :circle, :arrow)  # B o-> X
        _set0!(cm_116, 5, 2, :circle, :arrow)  # D o-> X
        _set0!(cm_116, 8, 3, :tail, :arrow)    # C --> Y
        for (a, b) in ((4, 5), (4, 6), (4, 7), (4, 8), (5, 6), (6, 7), (7, 8))
            _set0!(cm_116, a, b, :circle, :circle)
        end
        pag_116 = _mock_pag(["W", "X", "Y", "B", "D", "F", "E", "C"], cm_116; collider_rule = :standard)
        adj0_116, adjl_116 = RenyiTransferEntropy._pag_window_adj(cm_116, pag_116.lag_src_mark, pag_116.lag_tgt_mark)
        chk_116 = RenyiTransferEntropy._pag_check_noncausal_blocked(
            adj0_116, adjl_116, cm_116, pag_116.lag_src_mark, pag_116.lag_tgt_mark,
            (2, 0), (3, 0), Set([(4, 0), (5, 0), (7, 0)]), 8, 1, 1;
            collider_rule = :standard, check_past_boundary = false,
        )
        @test chk_116.blocked # Z = {B, D, E} MUST block all definite-status simple noncausal paths!
        # Verify exact MAG enumeration count == 116!
        em116 = RenyiTransferEntropy._enumerate_valid_mags(
            cm_116, pag_116.lag_src_mark, pag_116.lag_tgt_mark, 8, 1, 1, 2, 3;
            collider_rule = :standard, max_mags = 500,
        )
        @test !em116.truncated && length(em116.mags) == 116

        # 2K (G6 Regression): Internal conflicted edge A x-x B on causal paths!
        # 1=W, 2=X, 3=A, 4=B, 5=Y: W->X, X->A->Y, X->B->Y, A x-x B
        cm_g6 = fill(:none, 5, 5)
        _set0!(cm_g6, 1, 2, :tail, :arrow); _set0!(cm_g6, 2, 3, :tail, :arrow)
        _set0!(cm_g6, 3, 5, :tail, :arrow); _set0!(cm_g6, 2, 4, :tail, :arrow)
        _set0!(cm_g6, 4, 5, :tail, :arrow); _set0!(cm_g6, 3, 4, :conflict, :conflict)
        adj_g6 = pag_adjustment_sets(_mock_pag(["W", "X", "A", "B", "Y"], cm_g6), "X", "Y")
        @test adj_g6.status === :conflicted && !adj_g6.identifiable
        @test (3, 0) in adj_g6.blocking_path && (4, 0) in adj_g6.blocking_path

        # 2L (Opus P0-3): Untested pairs (include_contemporaneous = false) MUST return :untested!
        pag_untest = _mock_pag(["X", "Y"], fill(:none, 2, 2); include_contemporaneous = false)
        adj_ut = pag_adjustment_sets(pag_untest, "X", "Y")
        @test adj_ut.status === :untested && !adj_ut.identifiable
        eff_ut = pag_effect_bounds(pag_untest, randn(MersenneTwister(1), 100, 2), "X", "Y")
        @test eff_ut.status === :untested && !eff_ut.bounded

        # 2M (Opus P0-4): Conservative ambiguous unshielded triple X <-o V o-> Y!
        # 1=W, 2=X, 3=M, 4=Y, 5=V
        cm_p4 = fill(:none, 5, 5)
        _set0!(cm_p4, 1, 2, :circle, :arrow); _set0!(cm_p4, 2, 3, :tail, :arrow)
        _set0!(cm_p4, 3, 4, :tail, :arrow)
        _set0!(cm_p4, 5, 2, :circle, :arrow) # V o-> X (mark at V is circle!)
        _set0!(cm_p4, 5, 4, :circle, :arrow) # V o-> Y (mark at V is circle!)
        pag_p4_cons = _mock_pag(["W", "X", "M", "Y", "V"], cm_p4; collider_rule = :conservative, has_sepsets = false)
        adj_p4_cons = pag_adjustment_sets(pag_p4_cons, "X", "Y")
        @test adj_p4_cons.status === :no_valid_set && !adj_p4_cons.identifiable
        # Whereas if V IS certified in sepset(X, Y), it IS a definite non-collider -> :amenable!
        pag_p4_cert = _mock_pag(["W", "X", "M", "Y", "V"], cm_p4; collider_rule = :conservative,
                                has_sepsets = true, sepset0 = Dict((2, 4) => [(5, 0)]))
        adj_p4_cert = pag_adjustment_sets(pag_p4_cert, "X", "Y")
        @test adj_p4_cert.status === :amenable && [(5, 0)] in adj_p4_cert.minimal_sets

        # 2N (G8): Greedy minimization provenance flag when candidate count exceeds cutoff
        adj_g8 = pag_adjustment_sets(_mock_pag(["W", "C", "X", "Y"], cm), "X", "Y"; max_minimal_candidates = 1)
        @test adj_g8.status === :amenable && !adj_g8.minimal_enumeration_complete
        @test [(2, 0)] in adj_g8.minimal_sets
    end

    @testset "3. Exact Complete-MAG LV-IDA Enumeration (L1–L4, T1)" begin
        X_dummy = randn(MersenneTwister(301), 400, 3)

        # 3A (Astra L1 #1): X o-o M o-o Y -> EXACTLY 5 compatible MAGs, 4 imply zero effect, 1 unidentified!
        cm_xmy = fill(:none, 3, 3)
        _set0!(cm_xmy, 1, 2, :circle, :circle)
        _set0!(cm_xmy, 2, 3, :circle, :circle)
        pag_xmy = _mock_pag(["X", "M", "Y"], cm_xmy; collider_rule = :standard)
        eff_xmy = pag_effect_bounds(pag_xmy, X_dummy, "X", "Y")
        @test eff_xmy.n_local_mags == 5
        @test eff_xmy.n_zero_mags == 4
        @test eff_xmy.n_unidentified_mags == 1
        @test eff_xmy.status === :unidentified_latent && !eff_xmy.bounded
        @test eff_xmy.beta_bounds == (-Inf, Inf)

        # 3B (Astra L1 #2): All-circle triangle X o-o M o-o Y o-o X -> EXACTLY 19 valid ancestral MAGs!
        cm_tri = fill(:none, 3, 3)
        _set0!(cm_tri, 1, 2, :circle, :circle)
        _set0!(cm_tri, 2, 3, :circle, :circle)
        _set0!(cm_tri, 1, 3, :circle, :circle)
        em_tri = RenyiTransferEntropy._enumerate_valid_mags(
            cm_tri, fill(:none, 3, 3, 1), fill(:none, 3, 3, 1), 3, 1, 1, 1, 3;
            collider_rule = :standard, max_mags = 100,
        )
        @test !em_tri.truncated && length(em_tri.mags) == 19

        # 3C: Complete PAG Z o-o X o-o Y (5 MAGs: 2 visible nonzero + 2 zero + 1 invisible -> :unidentified_latent!)
        rng_zxy = MersenneTwister(302)
        Z_v = randn(rng_zxy, 1200)
        X_v = 0.8 .* Z_v .+ randn(rng_zxy, 1200)
        Y_v = 0.7 .* X_v .+ randn(rng_zxy, 1200)
        pag_zxy = _mock_pag(["Z", "X", "Y"], cm_xmy; collider_rule = :standard)
        eff_zxy = pag_effect_bounds(pag_zxy, hcat(Z_v, X_v, Y_v), "X", "Y")
        @test eff_zxy.n_local_mags == 5
        @test eff_zxy.n_identified_mags == 4
        @test eff_zxy.n_zero_mags == 2
        @test eff_zxy.n_unidentified_mags == 1
        @test eff_zxy.status === :unidentified_latent && !eff_zxy.bounded
        nz_betas = filter(b -> b != 0.0, eff_zxy.identified_betas)
        @test length(nz_betas) == 2 && all(b -> abs(b - 0.7) < 0.08, nz_betas)

        # 3D (Astra L3): Enumeration truncation MUST report :enumeration_incomplete (NEVER :unidentified_latent!)
        eff_trunc = pag_effect_bounds(pag_zxy, hcat(Z_v, X_v, Y_v), "X", "Y"; max_local_mags = 2)
        @test eff_trunc.status === :enumeration_incomplete && eff_trunc.truncated && !eff_trunc.bounded

        # 3E (Astra L2 / Opus P1-5): Self-lag template key deduplication!
        # L=2, src_lag=1, X(t-1) o-> X(t) and X(t-1) o-> Y(t): ONLY 2 unique template circle keys!
        cm_sl = fill(:none, 2, 2)
        ls_sl = fill(:none, 2, 2, 2); lt_sl = fill(:none, 2, 2, 2)
        ls_sl[1, 1, 1] = :circle; lt_sl[1, 1, 1] = :arrow # X(t-1) o-> X(t)
        ls_sl[1, 2, 1] = :circle; lt_sl[1, 2, 1] = :arrow # X(t-1) o-> Y(t)
        em_sl = RenyiTransferEntropy._enumerate_valid_mags(
            cm_sl, ls_sl, lt_sl, 2, 2, 2, 1, 2;
            collider_rule = :standard, max_mags = 50,
        )
        @test em_sl.n_circle_keys == 2 # self-lag NOT duplicated!

        # 3F (Astra T1): Unclosed R4 discriminating path Z o-> V1 <-> A o-o B, V1 -> B MUST be caught as :incomplete_pag!
        cm_r4 = fill(:none, 4, 4) # 1=Z, 2=V1, 3=A, 4=B
        _set0!(cm_r4, 2, 3, :arrow, :arrow)
        _set0!(cm_r4, 2, 4, :tail, :arrow)
        _set0!(cm_r4, 3, 4, :circle, :circle)
        ls_r4 = fill(:none, 4, 4, 1); lt_r4 = fill(:none, 4, 4, 1)
        ls_r4[1, 2, 1] = :circle; lt_r4[1, 2, 1] = :arrow
        pag_r4 = _mock_pag(["Z", "V1", "A", "B"], cm_r4; lsrc = ls_r4, ltgt = lt_r4)
        eff_r4 = pag_effect_bounds(pag_r4, randn(MersenneTwister(303), 200, 4), "A", "B")
        @test eff_r4.status === :incomplete_pag && !eff_r4.bounded

        # 3G (Opus P0-6 & Astra L4): Non-finite / failed branch estimation MUST return :estimation_failed (NEVER drop NaN!)
        X_tiny = randn(MersenneTwister(304), 4, 3) # too few rows for OLS!
        eff_fail_lv = pag_effect_bounds(pag_zxy, X_tiny, "X", "Y")
        @test eff_fail_lv.status === :estimation_failed && !eff_fail_lv.bounded
        # Point-identified with all-NaN adjuster column
        cm_pt = fill(:none, 4, 4) # 1=W, 2=C, 3=X, 4=Y
        _set0!(cm_pt, 1, 3, :circle, :arrow); _set0!(cm_pt, 2, 3, :tail, :arrow)
        _set0!(cm_pt, 2, 4, :tail, :arrow);   _set0!(cm_pt, 3, 4, :tail, :arrow)
        pag_pt = _mock_pag(["W", "C", "X", "Y"], cm_pt)
        X_nan = randn(MersenneTwister(305), 100, 4); X_nan[:, 2] .= NaN
        eff_fail_pt = pag_effect_bounds(pag_pt, X_nan, "X", "Y")
        @test eff_fail_pt.status === :estimation_failed && !eff_fail_pt.bounded && !eff_fail_pt.identifiable
    end

    @testset "4. Statistical & Numerical Soundness Oracles (S1–S6)" begin
        # 4A (Astra S1): Collinear treatment x == z MUST return :estimation_failed (NOT beta=1.0!)
        cm_s1 = fill(:none, 4, 4) # 1=W, 2=Z, 3=X, 4=Y
        _set0!(cm_s1, 1, 3, :circle, :arrow); _set0!(cm_s1, 2, 3, :tail, :arrow)
        _set0!(cm_s1, 2, 4, :tail, :arrow);   _set0!(cm_s1, 3, 4, :tail, :arrow)
        pag_s1 = _mock_pag(["W", "Z", "X", "Y"], cm_s1)
        x_s1 = collect(1.0:100.0)
        mat_s1 = hcat(randn(MersenneTwister(401), 100), copy(x_s1), x_s1, 2.0 .* x_s1)
        eff_s1 = pag_effect_bounds(pag_s1, mat_s1, "X", "Y")
        @test eff_s1.status === :estimation_failed && !eff_s1.bounded && isnan(eff_s1.beta_hat)

        # 4B (Astra S2): Gap-aware original-timestamp Newey-West HAC!
        # 12 observed rows spaced 4 original time units apart, all intermediate rows NaN, hac_lags = 2
        x_obs = repeat([-1.0, 1.0], 6)
        e_obs = repeat([-1.0, -1.0, 1.0, 1.0], 3)
        y_obs = 2.0 .* x_obs .+ e_obs
        N_s2 = 4 * 12
        mat_s2 = fill(NaN, N_s2, 3) # 1=W, 2=X, 3=Y
        for k in 1:12
            t = 4 * k
            mat_s2[t, 1] = Float64(k)
            mat_s2[t, 2] = x_obs[k]
            mat_s2[t, 3] = y_obs[k]
        end
        cm_s2 = fill(:none, 3, 3)
        _set0!(cm_s2, 1, 2, :circle, :arrow); _set0!(cm_s2, 2, 3, :tail, :arrow)
        pag_s2 = _mock_pag(["W", "X", "Y"], cm_s2)
        eff_s2 = pag_effect_bounds(pag_s2, mat_s2, "X", "Y"; adjustment = :minimal, hac_lags = 2)
        @test eff_s2.status === :point_identified
        @test eff_s2.n_eff == 12 # S6: exact complete-case count, NOT res.n_eff=500!
        @test abs(eff_s2.beta_hat - 2.0) < 1e-10
        # Exact original-time Bartlett SE = sqrt((12/10) * 12 / 144) = sqrt(0.1) = 0.316227766...
        @test abs(eff_s2.se_hac - sqrt(0.1)) < 1e-6

        # 4C (Astra S3 & S4): Arimoto-Renyi TE continuity at q = 1 and zero X-leakage when Z = []!
        x_sq = collect(-100.0:100.0)
        y_sq = x_sq .^ 2
        Z_empty = zeros(Float64, length(x_sq), 0)
        ts_sq = collect(1:length(x_sq))
        te_q1 = RenyiTransferEntropy._aligned_gcop_arimoto_te(y_sq, x_sq, Z_empty, ts_sq, 1.0, 2.0; heteroscedastic_strata = 3)
        te_q1p = RenyiTransferEntropy._aligned_gcop_arimoto_te(y_sq, x_sq, Z_empty, ts_sq, 1.000001, 2.0; heteroscedastic_strata = 3)
        te_q2 = RenyiTransferEntropy._aligned_gcop_arimoto_te(y_sq, x_sq, Z_empty, ts_sq, 2.0, 2.0; heteroscedastic_strata = 3)
        @test abs(te_q1 - te_q1p) < 1e-6 && abs(te_q1 - te_q2) < 1e-6

        # Linear Gaussian ρ = 0.8 with Z = []: exact analytical TE = -0.5 * log2(1 - 0.64) ≈ 0.7370 bits across all q!
        rng_lg = MersenneTwister(402)
        xg = randn(rng_lg, 4000)
        yg = 0.8 .* xg .+ 0.6 .* randn(rng_lg, 4000)
        ts_g = collect(1:4000)
        te_g1 = RenyiTransferEntropy._aligned_gcop_arimoto_te(yg, xg, zeros(4000, 0), ts_g, 1.0, 2.0; heteroscedastic_strata = 3)
        te_g2 = RenyiTransferEntropy._aligned_gcop_arimoto_te(yg, xg, zeros(4000, 0), ts_g, 2.0, 2.0; heteroscedastic_strata = 3)
        @test abs(te_g1 - te_g2) < 1e-10
        @test abs(te_g1 - (-0.5 * log2(1.0 - 0.64))) < 0.05

        # Heteroscedastic Z (k >= 1, strata = 3): smooth continuity across q = 1!
        zg = randn(rng_lg, 1500)
        xh = randn(rng_lg, 1500)
        yh = 0.5 .* zg .+ (0.2 .+ 0.8 .* (zg .> 0.0)) .* xh .+ 0.5 .* randn(rng_lg, 1500)
        Zh = reshape(zg, 1500, 1)
        ts_h = collect(1:1500)
        teh_1m = RenyiTransferEntropy._aligned_gcop_arimoto_te(yh, xh, Zh, ts_h, 0.999999, 2.0; heteroscedastic_strata = 3)
        teh_1  = RenyiTransferEntropy._aligned_gcop_arimoto_te(yh, xh, Zh, ts_h, 1.0, 2.0; heteroscedastic_strata = 3)
        teh_1p = RenyiTransferEntropy._aligned_gcop_arimoto_te(yh, xh, Zh, ts_h, 1.000001, 2.0; heteroscedastic_strata = 3)
        @test abs(teh_1 - teh_1m) < 1e-4 && abs(teh_1 - teh_1p) < 1e-4

        # 4D (Astra S5): Strict parameter validation
        X_val = randn(MersenneTwister(403), 50, 2)
        pag_val = _mock_pag(["A", "B"], _set0!(fill(:none, 2, 2), 1, 2, :tail, :arrow) === :arrow ? fill(:none, 2, 2) : fill(:none, 2, 2))
        cm_val = fill(:none, 2, 2); _set0!(cm_val, 1, 2, :tail, :arrow)
        pag_val = _mock_pag(["A", "B"], cm_val)
        @test_throws ArgumentError pag_adjustment_sets(pag_val, 0, 2)
        @test_throws ArgumentError pag_adjustment_sets(pag_val, 1, 1; src_lag = 0)
        @test_throws ArgumentError pag_adjustment_sets(pag_val, 1, 2; src_lag = 5)
        @test_throws ArgumentError pag_adjustment_sets(pag_val, "Missing", "B")
        @test_throws DimensionMismatch pag_effect_bounds(pag_val, randn(50, 3), 1, 2)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; q = -1.0)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; q = Inf)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; base = Inf)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; base = 1.0)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; heteroscedastic_strata = -1)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; hac_lags = -1)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; max_local_mags = 0)
        @test_throws ArgumentError pag_effect_bounds(pag_val, X_val, 1, 2; adjustment = :invalid)
    end

    @testset "5. Live SVAR GAC Debiasing, Positive Lag & Latent Identifiably Zero" begin
        # 5A: Faithful 5-node SVAR with observed confounder C(t) -> {X(t), Y(t)}
        names5 = ["W", "Zc", "C", "X", "Y"]
        A1 = zeros(5, 5); A0 = zeros(5, 5)
        for i in 1:5; A1[i, i] = 0.30; end
        A1[4, 1] = 0.75  # W(t-1) -> X(t)
        A1[3, 2] = 0.75  # Zc(t-1) -> C(t)
        A0[4, 3] = 0.75  # C(t) -> X(t)
        A0[5, 3] = -0.80 # C(t) -> Y(t)
        A0[5, 4] = 0.70  # X(t) -> Y(t) (TRUE β = +0.70!)

        X_sim = simulate_var_network([A1], 1800; A0 = A0, sigma = 0.55, rng = MersenneTwister(901))
        pag = discover_pag_network(X_sim; names = names5, max_lag = 1, alpha = 0.01,
                                   pc_alpha = 0.05, adjust = :bh)
        @test pag.has_sepsets
        vis = pag_visible_edges(pag)
        @test vis.visible_contemp[4, 5]

        adj = pag_adjustment_sets(pag, "X", "Y")
        @test adj.status === :amenable && adj.identifiable && adj.boundary_certified
        @test (3, 0) in adj.canonical_set

        eff = pag_effect_bounds(pag, X_sim, "X", "Y")
        @test eff isa PAGEffectBoundsResult
        @test occursin("PAGEffectBoundsResult", sprint(show, eff))
        @test eff.status === :point_identified && eff.identifiable && eff.bounded
        β_naive = cov(X_sim[:, 4], X_sim[:, 5]) / var(X_sim[:, 4])
        @test β_naive < 0.40
        @test abs(eff.beta_hat - 0.70) < 0.08
        @test eff.ci_lower < 0.70 < eff.ci_upper
        @test eff.te_bounds[1] > 0.15

        # Heteroscedastic strata + q=2.0 + standardized + base=10
        eff_q2 = pag_effect_bounds(pag, X_sim, "X", "Y"; q = 2.0, heteroscedastic_strata = 3,
                                   standardize = true, base = 10.0)
        @test eff_q2.status === :point_identified && isfinite(eff_q2.beta_hat) && eff_q2.base == 10.0
        eff_min = pag_effect_bounds(pag, X_sim, "X", "Y"; adjustment = :minimal)
        @test eff_min.status === :point_identified && isfinite(eff_min.beta_hat)

        # 5B: Latent-confounded A <-> B -> :identifiably_zero total effect!
        A1_l = zeros(5, 5); for i in 1:4; A1_l[i, i] = 0.40; end
        A1_l[3, 1] = 0.65; A1_l[4, 2] = 0.65
        A0_l = zeros(5, 5); A0_l[3, 5] = 0.90; A0_l[4, 5] = 0.90
        sim_l = simulate_latent_var_network([A1_l], 1400, [5]; A0 = A0_l, sigma = 0.55, rng = MersenneTwister(902))
        pag_l = discover_pag_network(sim_l.X_obs; names = ["X", "Y", "A", "B"], max_lag = 1,
                                     alpha = 0.01, pc_alpha = 0.05, adjust = :bh)
        eff_z = pag_effect_bounds(pag_l, sim_l.X_obs, "A", "B")
        @test eff_z.status === :identifiably_zero && eff_z.identifiable && eff_z.bounded
        @test eff_z.beta_bounds == (0.0, 0.0) && eff_z.te_bounds == (0.0, 0.0)
        @test eff_z.n_eff == 1400
    end
end
