#!/usr/bin/env julia
# Single-source manifest for the RenyiTransferEntropy.jl vignette curriculum.
# Running `julia vignettes/manifest.jl` validates file presence and regenerates
# `vignettes/index.qmd` and `docs/src/vignettes.md` (with Part and per-vignette headings
# so the Documenter sidebar lists every section and individual vignette).

struct VignetteEntry
    num::Int
    stem::String
    title::String
    summary::String
    capabilities::String
    prereqs::String
end

VignetteEntry(num::Int, stem::String, title::String, summary::String, capabilities::String) =
    VignetteEntry(num, stem, title, summary, capabilities, "")

struct VignettePart
    numeral::String
    name::String
    summary::String
    entries::Vector{VignetteEntry}
end

const VIGNETTE_PARTS = [
    VignettePart(
        "Part I",
        "Foundations: Rényi Transfer Entropy, Discretization & Surrogates",
        "Core Jizba escort-distribution Rényi transfer entropy, order-q tail weighting, leak-free discretization encoders for skewed and zero-inflated incidence, and structured seasonal and conditional surrogate nulls.",
        [
            VignetteEntry(
                1,
                "01_rte_basics_and_q_spectrum",
                "Rényi Transfer Entropy Basics & the q-Spectrum",
                "Escort-distribution tail weighting on nonlinearly forced TSIR epidemics, 2D (q, h) lag recovery, and leak-free encoder comparisons on zero-inflated two-patch outbreaks.",
                "`renyi_entropy`, `renyi_te`, `TEResult`, `QuantileBins`, `UniformBins`, `HurdleBins`, `OrdinalPattern`, `fit_edges`, `apply_edges`, `scan_q`, `scan_lag`, `scan_qh`, `simulate_forced_tsir`, `simulate_two_patch_epidemic`",
            ),
            VignetteEntry(
                2,
                "02_seasonality_and_surrogates",
                "Seasonal Confounding, Preprocessing & Surrogate Nulls",
                "Visualizing surrogate waveforms and Monte Carlo false-positive calibration on uncoupled seasonal SIR epidemics.",
                "`simulate_uncoupled_seasonal_sir`, `generate_surrogate`, `IIDShuffle`, `ConditionalShuffle`, `MarkovBlockBootstrap`, `SeasonalShift`, `BlockShuffle`, `PhaseRandomize`, `CircularShift`, `rolling_mean`, `rolling_std`, `growth_rate`, `log1p_diff`, `seasonal_anomaly`, `harmonic_phase`, `conditional_renyi_te`",
                "1",
            ),
        ],
    ),
    VignettePart(
        "Part II",
        "Confounding Control, Forecast Screening & Delay Nowcasting",
        "Resolving 4D conditional histogram sparsity via overlap-guarded de-waved 3D RTE and bin-free Gaussian-copula TE, lag-aware predictor screening, regularized forecasting under surges, proper Hub scoring, and exposure-weighted Mack (1993) delay nowcasting.",
        [
            VignetteEntry(
                3,
                "03_conditional_dewaved_and_gcopula_te",
                "Conditional, De-Waved & Gaussian-Copula Transfer Entropy",
                "Why q != 1 requires stratified `ConditionalShuffle()`, plus `Graphs.jl` pruning of shared macro-wave confounding with overlap-guarded 3D de-waving and bin-free Gaussian-copula TE.",
                "`ConditionalShuffle`, `conditional_renyi_te`, `dewaved_series`, `dewaved_renyi_te` (`smooth_window <= h`, `leave_two_out`, `:log_share`, `:residual`), `rank_normal_scores`, `gcopula_conditional_te`, `pairwise_te_matrix`",
                "1, 2",
            ),
            VignetteEntry(
                4,
                "04_lag_aware_screening_and_forecasting",
                "Reporting-Lag Screening, Regularized Forecasting & Scoring",
                "Reporting-lag-aligned predictor screening (`target_lag`), Ridge vs. GAM vs. GBM extrapolation under epidemic surges, multi-horizon evaluation, and Hub proper scoring rules.",
                "`screen_predictors` (`target_lag`), `build_lagged_design`, `causal_ffill_impute`, `zscore_fit_transform`, `fit_ridge`/`predict_ridge`, `fit_gam_ridge`, `fit_gbm`, `evaluate_forecasts`, `mse`, `tail_mse`, `HUB_QUANTILES`, `score_wis`, `score_energy`, `score_presence`, `score_trend`",
                "1, 2, 3",
            ),
            VignetteEntry(
                5,
                "05_nowcasting_and_renewal_dynamics",
                "Reporting-Delay Nowcasting, Renewal Priors & Associations.jl",
                "Exposure-weighted Mack (1993) triangle MSEP decomposition, empirical-Bayes subnational shrinkage, pipeline throughput adjustment, renewal convolution priors, and the `Associations.jl` extension.",
                "`mack_chain_ladder`, `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, `associations_renyi_te`",
                "3, 4",
            ),
        ],
    ),
    VignettePart(
        "Part III",
        "Spatial Outbreak Case Studies: UK Measles & DRC Bundibugyo Ebola",
        "End-to-end real-world spatial flow discovery with `Graphs.jl` networks, causal confounding diagnosis, negative-control calibration, and strictly nested forecasting across contrasting endemic and emerging outbreak regimes.",
        [
            VignetteEntry(
                6,
                "06_uk_measles_spatial_flows",
                "Pre-Vaccination UK Measles: Spatial Flows, Graphs.jl Network & Forecasting",
                "End-to-end `panelPomp::uk_measles` (1944–1965) workflow: England & Wales `Graphs.SimpleDiGraph` maps, Grenfell–Bjørnstad CCS hub asymmetry, population-noise negative control, `adjust_pvalues` BH-FDR control, and strictly nested 1959–1965 forecasting.",
                "`adjust_pvalues`, `conditional_renyi_te`, `dewaved_renyi_te`, `gcopula_conditional_te`, `BlockShuffle`, `ConditionalShuffle`, `fit_ridge`, `Graphs.SimpleDiGraph`",
                "1, 2, 3, 4",
            ),
            VignetteEntry(
                7,
                "07_applied_surveillance_workflows",
                "Emerging Outbreak Spillover: DRC Bundibugyo Ebola (BDBV)",
                "Real-data 2026 DRC Bundibugyo Ebola health-zone analysis: province-clustered `Graphs.SimpleDiGraph` networks contrasting unconditional macro-wave hairballs against leave-two-out de-waved 3D RTE and bin-free Gaussian-copula spillover corridors, verified with signed `directional_te`.",
                "`dewaved_renyi_te` (`leave_two_out = true`), `gcopula_conditional_te`, `conditional_renyi_te`, `directional_te`, `rolling_mean`, `Graphs.SimpleDiGraph`",
                "3, 4, 5, 6",
            ),
        ],
    ),
    VignettePart(
        "Part IV",
        "Project Tycho US Surveillance Networks: Graphs.jl Flows & Rényi vs. Shannon",
        "Visual case studies built on Project Tycho Level 2 (Zenodo 10.5281/zenodo.12608994, CC-BY-4.0) combining `Graphs.jl` directed US flow maps, `CairoMakie` spatiotemporal visualizations, head-to-head Rényi (q != 1) vs. Shannon (q = 1) benchmarks, and strictly nested spatial forecasting.",
        [
            VignetteEntry(
                8,
                "08_tycho_polio_continental_wave",
                "Project Tycho US Poliomyelitis: Continental Wave, Graphs.jl Network & Forecasting",
                "US state polio (1930–1955): South→North Hovmöller travelling wave, `Graphs.SimpleDiGraph` interstate maps, bulk Rényi q=2.0 vs. Shannon q=1.0 locality (6.6× vs. 5.4× Near/Far), and −19% to −26% nested spatial forecasting gains.",
                "`scan_q` across states, `dewaved_renyi_te`, `gcopula_conditional_te`, `adjust_pvalues`, `Graphs.SimpleDiGraph`, nested Ridge forecasting",
                "1, 2, 3, 4",
            ),
            VignetteEntry(
                9,
                "09_tycho_pi_airhub_network",
                "Project Tycho 122-Cities Pneumonia & Influenza: Air-Hub Network & Rényi Tail Advantage",
                "US metropolitan P&I deaths (1968–2004): non-local `Graphs.jl` air-hub topology, escort-weight mechanics, more BH-FDR edges at q=1.5–2.0, and Rényi q=2.0 (h=2w) & q=0.5 (h=4w) beating Shannon TE in nested forecasting.",
                "`renyi_te` (q=0.5..2.0), `gcopula_conditional_te`, `Graphs.SimpleDiGraph`, nested forecasting",
                "1, 2, 3, 4, 8",
            ),
            VignetteEntry(
                10,
                "10_tycho_scarlet_fever_endemic",
                "Project Tycho US Scarlet Fever: High-Completeness Endemic Flows & Two-Sided Rényi Gains",
                "98.8%-complete state scarlet fever (1928–1951): `Graphs.jl` Midwest–Northeast corridors, sharper spatial localization at q=0.5–0.75 vs. Shannon, and Rényi q=2.0 & q=0.5 forecasting wins at h=2 and h=4 weeks.",
                "`conditional_renyi_te`, `dewaved_renyi_te`, `gcopula_conditional_te`, `Graphs.SimpleDiGraph`",
                "1, 2, 3, 4, 8",
            ),
            VignetteEntry(
                11,
                "11_tycho_hepatitis_a_nonstationarity",
                "Project Tycho US Hepatitis A: Unconfounded Distance Decay & Non-Stationary Forecast Failure",
                "Low-seasonality state Hepatitis A (1966–1994, Seas R²=0.011): steepest distance decay (r=−0.57), q=1.5–2.0 gains over Shannon, `Graphs.jl` regional clusters, and epoch-rewiring diagnosis of static vs. rolling forecasts.",
                "`renyi_te`, `gcopula_conditional_te`, `Graphs.SimpleDiGraph`, epoch-stationarity diagnostics",
                "2, 3, 4, 8",
            ),
            VignetteEntry(
                12,
                "12_tycho_multipathogen_falsification",
                "Project Tycho 12-City × 4-Pathogen Panel: Seasonal Falsification, Graphs.jl & Rényi Synthesis",
                "12 US cities × 4 concurrent diseases (1920–1945): `Graphs.jl` seasonal falsification cliff, 12-city spatial positive control, forecasting falsification, and cross-pathogen Rényi vs. Shannon synthesis.",
                "`IIDShuffle`, `BlockShuffle`, `ConditionalShuffle`, `conditional_renyi_te`, `gcopula_conditional_te`, `Graphs.SimpleDiGraph`",
                "2, 3, 4, 8, 9, 10, 11",
            ),
        ],
    ),
    VignettePart(
        "Part V",
        "Uncertainty Quantification, Bayesian Context Trees & Arimoto–Rényi Extensions",
        "Model-free credible intervals, directional probabilities, exact variable-memory Bayesian Context Trees, Arimoto–Rényi TE across all q > 0, exceedance threshold profiles, signed mid-PIT companions, and IEEE-754 reference parity vs. CRAN R packages.",
        [
            VignetteEntry(
                13,
                "13_nonparametric_uncertainty_and_reference_parity",
                "Nonparametric Uncertainty Bounds, Directional Probabilities & R Reference Parity",
                "Coherent seasonal block bootstrap intervals, bias-corrected pivotal CIs, Bartlett N_eff & BIC PIPs, `Graphs.jl` bootstrap-stable backbones, PIP-weighted `fit_ridge(..., feature_weights=...)`, and ~1–16 ULP parity vs. CRAN `RTransferEntropy`, `infotheo` & `boot`.",
                "`weighted_renyi_entropy`, `bartlett_ess_ratio`, `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty`, `gcopula_te_uncertainty`, `gcopula_bias`, `pairwise_te_uncertainty`, `uncertainty_screen_predictors`, `fit_ridge(..., feature_weights=...)`",
                "1, 3, 4, 8, 9",
            ),
            VignetteEntry(
                14,
                "14_bayesian_context_trees_and_bca",
                "Bayesian Context Trees (BCT) & Block-BCa Uncertainty Intervals",
                "Exact variable-memory KT/CTW marginal likelihoods, Coupled Single-Tree BCT TE with disjoint X-inclusion surrogate-free Bayes factors, pivotal vs. `Block-BCa` interval geometry, and ≤11 ULP parity vs. CRAN `BCT 1.3`.",
                "`fit_bct`, `bct_log_marginal_likelihood`, `bct_te_uncertainty`, `block_bca_interval`, `BCTModel`, `BCTTEResult`",
                "1, 3, 8, 9, 13",
            ),
            VignetteEntry(
                15,
                "15_arimoto_thresholds_and_directional",
                "Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Value",
                "Exact zero-under-CI Arimoto–Rényi TE ∀ q > 0, exceedance threshold ladders with symmetric `stepdown_maxt`, signed `directional_te` mid-PIT companions, `SeasonalAnomalyShift`, order-2 spherical Bayes-risk bridge, and 0–14 ULP parity vs. R `arte`.",
                "`arimoto_conditional_entropy`, `arimoto_te_from_pmf`, `raw_arimoto_te`, `weighted_arimoto_te`, `arimoto_te`, `exceedance_te`, `threshold_profile`, `stepdown_maxt`, `SeasonalAnomalyShift`, `mid_pit`, `hac_wald_stat`, `directional_te`, `score_spherical`, `score_brier_pmf`, `arimoto_spherical_bridge`",
                "1, 2, 8, 9, 13",
            ),
            VignetteEntry(
                16,
                "16_compositional_and_analytical_uq",
                "Compositional Arimoto–Rényi TE & Analytical Uncertainty Quantification",
                "Exact non-negative hierarchical telescoping, Blackwell garbling contraction, disjoint coarse-graining spectra, order-q Arimoto PID, exact influence functions & generalized Wilks boundary nulls, phase-split multi-step BCT, Dirichlet–Arimoto posteriors, Γ-confounder bounds, and anytime-valid sequential e-processes.",
                "`hierarchical_arimoto_decomposition`, `blackwell_garbling_ratio`, `coarse_grain_blocks`, `coarse_grain_spectrum`, `arimoto_pid`, `arimoto_pid_order2`, `arimoto_influence_uq`, `phase_split_bct_te`, `dirichlet_arimoto_posterior`, `confounder_sensitivity_bounds`, `sequential_evalue_te`",
                "1, 13, 14, 15",
            ),
            VignetteEntry(
                17,
                "17_incomplete_and_nonoverlapping_streams",
                "Incomplete, Asynchronous & Non-Overlapping Surveillance Streams",
                "Stratum-1/π_c IPW & doubly robust RRZ AIPW under MAR dropout, per-stratum EB-shrunk joint Multiple Imputation + Rubin's rules, exact universal MNAR credal-ball breakdown δ*, short-overlap long-history shrinkage, irregular trailing-window alignment, and zero-overlap bridge bounds.",
                "`ipw_arimoto_te`, `rubin_mi_arimoto_te`, `manski_missingness_bounds`, `exact_mnar_breakdown_delta`, `overlap_shrinkage_arimoto_te`, `clock_window_arimoto_te`, `bridge_nonoverlap_bounds`",
                "1, 13, 15, 16",
            ),
            VignetteEntry(
                18,
                "18_continuous_state_and_point_process_te",
                "Continuous-State Arimoto–Rényi TE & Continuous-Time Point-Process TE",
                "Bin-free Gaussian-copula & stratum-specific heteroscedastic Arimoto–Rényi TE, nonparametric k-NN KSG-1 (q=1) and continuous z-score Leonenko–Pronzato–Savani Jizba–Rényi TE (q!=1), and Spinney–Prokopenko–Lizier continuous-time Hawkes event-stream TE.",
                "`continuous_arimoto_te`, `ContinuousTEResult`, `point_process_te`, `PointProcessTEResult`, `simulate_hawkes_pair`",
                "1, 3, 15, 16, 17",
            ),
            VignetteEntry(
                19,
                "19_multivariate_hawkes_and_extensions",
                "Multivariate Hawkes Networks & Zero-Dependency Extensions (Tables, Graphs, Makie)",
                "Conditional M-node continuous-time Hawkes networks (`multivariate_point_process_te`, `simulate_hawkes_network`), multivariate confounder pruning, and opt-in `TablesExt`, `GraphsExt` (`causal_flow_graph`), and `MakieExt` plotting recipes.",
                "`multivariate_point_process_te`, `MultivariatePointProcessResult`, `simulate_hawkes_network`, `causal_flow_graph`, `plot_q_spectrum`, `plot_qh_heatmap`, `plot_causal_network`, `plot_mnar_breakdown`, `plot_point_process_intensity`",
                "3, 17, 18",
            ),
            VignetteEntry(
                20,
                "20_causal_network_discovery_pcmci",
                "Automated Multivariate Causal Graph Discovery (Arimoto–Rényi PCMCI+)",
                "Order-independent Arimoto–Rényi PCMCI / PCMCI+ (`discover_causal_network`) for M-node spatial and multi-pathogen panels: iterative `PC_1` parent pruning, MCI conditioning, joint lagged–contemporaneous skeleton & conservative collider/Meek orientation, heteroscedastic tail weighting (`q != 1`), nonlinear KSG-1 discovery, and `Tables`/`Graphs`/`Makie` integration.",
                "`discover_causal_network`, `CausalDiscoveryResult`, `simulate_var_network`, `causal_graph_metrics`, `causal_flow_graph`, `plot_causal_network`",
                "3, 18, 19",
            ),
            VignetteEntry(
                21,
                "21_tycho_multipathogen_causal_discovery",
                "Project Tycho 48-Stream Multi-Pathogen Causal Discovery (PCMCI+)",
                "Real-world three-tier causal discovery on 22 years of 12-city × 4-pathogen US Project Tycho surveillance (1924–1945): 99.85% negative-control pruning (674 → 1), unsupervised geographic corridor recovery with `GraphsExt`, surge vs. bulk heteroscedastic q-spectra across pathogens, and targeted KSG-1 nonlinear follow-up.",
                "`discover_causal_network`, `continuous_arimoto_te`, `causal_flow_graph`, `adjust_pvalues`, `TablesExt`, `GraphsExt`",
                "12, 18, 20",
            ),
            VignetteEntry(
                22,
                "22_latent_confounder_pag_discovery",
                "Latent-Confounder Causal Discovery (Arimoto–Rényi SVAR-FCI PAGs)",
                "Partial Ancestral Graph discovery without causal sufficiency (`discover_pag_network`): resolving PCMCI+ `:conflict` edges into definite latent-confounded `<->` links, Zhang (2008) R0–R4/R8–R10 orientation, Possible-D-Sep refinement (`use_pds = true`), real Project Tycho seasonality & regional-shock ablations, and heteroscedastic `q != 1` / nonlinear `:knn` PAGs.",
                "`discover_pag_network`, `PAGDiscoveryResult`, `simulate_latent_var_network`, `pag_graph_metrics`, `pag_edge_string`, `causal_flow_graph`, `plot_causal_network`, `TablesExt`, `GraphsExt`, `MakieExt`",
                "12, 18, 20, 21",
            ),
            VignetteEntry(
                23,
                "23_pag_visibility_and_effect_bounds",
                "PAG Edge Visibility, Generalized Adjustment Sets & Interventional Effect Bounds",
                "Exact Zhang (2008) stationary edge visibility (`pag_visible_edges`), Perković et al. (2018) Generalized Adjustment Criterion with infinite-past boundary closure (`pag_adjustment_sets`), and equivalence-preserving complete-MAG LV-IDA interventional slope & adjusted Arimoto–Rényi TE bounds (`pag_effect_bounds`, `plot_pag_effect_bounds`) on simulated SVARs and Project Tycho Scarlet Fever corridors.",
                "`pag_visible_edges`, `PAGVisibilityResult`, `PAGVisibleEdge`, `pag_adjustment_sets`, `PAGAdjustmentResult`, `pag_effect_bounds`, `PAGEffectBoundsResult`, `plot_pag_effect_bounds`, `causal_flow_graph(..., visible_only=true)`, `TablesExt`, `GraphsExt`, `MakieExt`",
                "12, 18, 20, 22",
            ),
        ],
    ),
]

const MATURITY_TABLE = """
## Scope & Feature Maturity

| Capability | Vignettes | Scope / Guarantees |
|---|---|---|
| Core Rényi & Conditional TE (`renyi_entropy`, `renyi_te`, `conditional_renyi_te`, `scan_q`, `scan_lag`, `scan_qh`, `pairwise_te_matrix`, `adjust_pvalues`) | 1–3, 6–12 | Pure-Julia stdlib core; log-sum-exp stabilized JKS escort formulation with surrogate-centered effective TE, bidirectional net flow, and vector/matrix BH/BY/Holm multiplicity control |
| Discretization & Surrogates (`QuantileBins`, `HurdleBins`, `OrdinalPattern`, `fit_edges`, `apply_edges`, `generate_surrogate`, `ConditionalShuffle`, `SeasonalShift`, `BlockShuffle`, `CircularShift`, `PhaseRandomize`) | 1–3, 6, 12 | Zero-inflated hurdle encoding, leak-free train/test discretization, stratified conditional-permutation nulls (`q != 1` & conditional TE), and calendar-aligned seasonal nulls |
| Macro-Wave Confounding Control (`dewaved_series`, `dewaved_renyi_te`, `rank_normal_scores`, `gcopula_conditional_te`) | 3, 6–12 | Overlap-guarded (`smooth_window <= h`) 3D de-waving and regularized bin-free Gaussian-copula conditional TE |
| Forecasting, Nowcasting & Proper Scoring (`screen_predictors`, `fit_ridge` with `feature_weights`, `fit_gam_ridge`, `fit_gbm`, `evaluate_forecasts`, `mack_chain_ladder`, `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, `score_wis`, `score_energy`) | 4–13 | Strictly causal lag-aligned design builders, differential weighted ridge shrinkage, exposure-weighted Mack (1993) triangle MSEP, and Hub probabilistic scoring rules |
| Nonparametric Uncertainty & Bayesian Edge PIPs (`weighted_renyi_entropy`, `bartlett_ess_ratio`, `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty`, `gcopula_te_uncertainty`, `block_bca_interval`, `pairwise_te_uncertainty`, `uncertainty_screen_predictors`) | 13–14 | Pure-stdlib coherent seasonal block bootstrap, auto-pivotal CIs for discrete TE, `Block-BCa` for `GCop`, Ince (2017) digamma bias, Bartlett \$N_{\\text{eff}}\$ Fisher-\$z\$ & BIC edge PIPs; verified to ~1–16 ULP vs. CRAN `RTransferEntropy`/`infotheo`/`boot` |
| Exact Bayesian Context Trees (`fit_bct`, `bct_log_marginal_likelihood`, `bct_te_uncertainty`, `BCTModel`, `BCTTEResult`) | 14 | Pure-stdlib exact KT/CTW variable-memory context trees matching CRAN `BCT 1.3` to ≤11 ULP, plus Coupled Single-Tree BCT TE with exact surrogate-free `log_bf10`/`pip` and spike-and-slab posterior intervals |
| Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Bridge (`arimoto_te`, `weighted_arimoto_te`, `exceedance_te`, `threshold_profile`, `directional_te`, `stepdown_maxt`, `SeasonalAnomalyShift`, `score_spherical`, `score_brier_pmf`, `arimoto_spherical_bridge`) | 7, 15 | Pure-stdlib Arimoto conditional Rényi TE (strictly ≥ 0 and 0 iff conditionally independent ∀ \$q > 0\$), exceedance ladders with family-wise step-down max-T, signed mid-PIT HAC Wald companion, and order-2 spherical Bayes-risk bridge; verified to 0.0–14.0 ULP vs. R `arte` |
| Compositional Arimoto–Rényi TE & Analytical UQ (`hierarchical_arimoto_decomposition`, `blackwell_garbling_ratio`, `coarse_grain_blocks`, `coarse_grain_spectrum`, `arimoto_pid`, `arimoto_influence_uq`, `phase_split_bct_te`, `dirichlet_arimoto_posterior`, `confounder_sensitivity_bounds`, `sequential_evalue_te`) | 16 | Pure-stdlib exact non-negative telescoping layer peeling, Blackwell garbling contraction, disjoint coarse-graining spectra, order-\$q\$ PID, exact second-order generalized Miller–Madow bias & influence-function HAC SE, surrogate-free generalized Wilks boundary \$p\$-values, phase-split exact multi-step BCT, hierarchical Dirichlet–Arimoto posteriors, \$\\Gamma\$-confounder bounds, and anytime-valid sequential e-processes |
| Incomplete, Asynchronous & Non-Overlapping Streams (`ipw_arimoto_te`, `rubin_mi_arimoto_te`, `manski_missingness_bounds`, `exact_mnar_breakdown_delta`, `overlap_shrinkage_arimoto_te`, `clock_window_arimoto_te`, `bridge_nonoverlap_bounds`) | 17 | Pure-stdlib MAR stratum-\$1/\\pi_c\$ IPW & doubly robust RRZ AIPW with calibrated HAC CIs, per-stratum Type-II MLE EB-shrunk joint MI + Rubin's rules, exact universal MNAR credal-ball breakdown \$\\delta^*\$ & Frank–Wolfe bounds, JSD-guarded short-overlap prior centering, irregular clock-window alignment, and zero-overlap bridge SDPI & Fréchet–Hoeffding bounds |
| Continuous-State & Continuous-Time Point-Process TE (`continuous_arimoto_te`, `point_process_te`, `multivariate_point_process_te`, `simulate_hawkes_pair`, `simulate_hawkes_network`) | 18–19 | Pure-stdlib bin-free Gaussian-copula & stratum-specific heteroscedastic Arimoto TE (continuous across \$q=1\$, univariate/multivariate `z`, partial-\$F\$ / Newey–West HAC Wald \$p\$-values), Mesner–Shalizi tie-safe \$k\$-NN KSG-1 (`:knn`) & continuous z-score LPS Jizba–Rényi (`:knn_jks`) with Runge local-neighborhood surrogates, and conditional/multivariate Spinney–Prokopenko–Lizier Hawkes event-stream TE via time-unit-invariant SQUAREM-EM |
| Automated Multivariate Causal Discovery (`discover_causal_network`, `CausalDiscoveryResult`, `simulate_var_network`, `causal_graph_metrics`) | 20–21 | Pure-stdlib Arimoto–Rényi PCMCI / PCMCI+: order-independent `PC_1` parent pruning, MCI conditioning on target + shifted source parents, joint lagged–contemporaneous skeleton search, conservative collider & simultaneous-snapshot Meek R1–R3 orientation, joint/separate BH/BY/Holm multiplicity, heteroscedastic order-\$q\$ joint cross-stratum HAC, nonlinear KSG-1, and discrete Arimoto modes |
| Latent-Confounder PAG Discovery (`discover_pag_network`, `PAGDiscoveryResult`, `simulate_latent_var_network`, `pag_graph_metrics`, `pag_edge_string`) | 22 | Pure-stdlib order-independent Arimoto–Rényi time-series SVAR-FCI without causal sufficiency (assuming no selection bias): unified `0:max_lag` PC-stable skeleton with canonical CI caching, exhaustive Possible-D-Sep (`use_pds = true`), Zhang (2008) R0–R4/R8–R10 orientation with certified non-collider & conflict-quarantine guards, exact column-permutation equivariance across `:gaussian_copula`, `:knn`, and `:discrete`, and `TablesExt`/`GraphsExt`/`MakieExt` integration |
| PAG Edge Visibility, GAC & Interventional Effect Bounds (`pag_visible_edges`, `pag_adjustment_sets`, `pag_effect_bounds`, `plot_pag_effect_bounds`) | 23 | Pure-stdlib Zhang (2008) stationary edge visibility over `[-max_lag, 2*max_lag]`, Perković et al. (2018) GAC with \$O(V+E)\$ reachability, exact simple-path definite-status blocking, and infinite-past boundary closure, plus SVD–FWL OLS with collinearity detection, gap-aware Newey–West HAC SEs, bias-corrected \$q \\to 1\$-continuous Arimoto–Rényi TE, and equivalence-preserving complete-MAG LV-IDA enumeration |
| Optional Weak-Dependency Extensions (`AssociationsExt`, `TablesExt`, `GraphsExt`, `MakieExt`) | 5, 19–23 | Zero-cost Julia 1.9+ extensions (`ext/`): `associations_renyi_te`, `Tables.jl` table inputs/outputs, `Graphs.SimpleDiGraph` `causal_flow_graph` (with `visible_only`), and Okabe–Ito `Makie` recipes (`plot_q_spectrum`, `plot_qh_heatmap`, `plot_causal_network`, `plot_mnar_breakdown`, `plot_point_process_intensity`, `plot_pag_effect_bounds`) |

## Which Estimator or Conditioning Strategy Should I Use?

- **Quick exploratory check for nonlinear/tail coupling on stationary anomalies:** `renyi_te(..., q=0.5, encoder=QuantileBins(3))` (automatically defaults to `ConditionalShuffle()` at \$q \\ne 1\$; Vignettes 1, 3).
- **Zero-inflated outbreak counts with fadeouts or sparse bursts:** `HurdleBins(2)` with `q=0.5` or `q=2.0` (Vignettes 1, 6–8).
- **Strongly seasonal series (annual/biennial climate or respiratory cycles):** `SeasonalShift(period)` or calendar-aligned `BlockShuffle(period)` combined with `seasonal_anomaly` or `conditional_renyi_te(..., harmonic_phase(...); surrogate=ConditionalShuffle())` (Vignettes 2, 6, 12).
- **Diffuse shared epidemic wave across locations (e.g., emerging multi-zone outbreak):** `dewaved_renyi_te(..., smooth_window <= h, leave_two_out=true)` or bin-free `gcopula_conditional_te` (Vignettes 3, 7–8).
- **Metapopulation with dominant pacemaker hubs (e.g., UK measles megacities):** Condition on **annual calendar phase** (`dayofyear`-based phase / deseasonalized `gcopula_conditional_te`) paired with a population-noise negative control to evaluate the hub hierarchy, and reserve `dewaved_renyi_te` on the aggregate sum for inspecting residual local corridors (Vignette 6).
- **Operational forecasting under target reporting lags (\$\\delta_Y > 0\$):** `screen_predictors(..., target_lag=δY)` + `mack_chain_ladder` / `regularized_chain_ladder` + `throughput_adjust` nowcasting + strictly nested regularized `fit_ridge` (Vignettes 4–6).
- **Effect-size uncertainty, variable Markov memory, and signed directionality:** `te_uncertainty` / `gcopula_te_uncertainty` / `pairwise_te_uncertainty`, surrogate-free `bct_te_uncertainty`, exact zero-under-CI `arimoto_te`, `threshold_profile`, and `directional_te` (Vignettes 13–15).
- **Automated multivariate network discovery & interventional effect bounds:** `discover_causal_network` (PCMCI+) when major shared drivers are observed on large panels (Vignettes 20–21), `discover_pag_network` (SVAR-FCI Partial Ancestral Graphs) when unobserved common causes or contemporaneous `:conflict` edges are present (Vignette 22), and `pag_visible_edges` / `pag_adjustment_sets` / `pag_effect_bounds` to certify unconfounded edges, compute infinite-past-closed GAC adjustment sets, and estimate interventional slopes and LV-IDA bounds (Vignette 23).
"""

function validate_manifest(vignettes_dir::AbstractString)
    all_entries = [e for p in VIGNETTE_PARTS for e in p.entries]
    expected_nums = collect(1:length(all_entries))
    actual_nums = [e.num for e in all_entries]
    actual_nums == expected_nums || error("Vignette numbering gap/mismatch: $(actual_nums)")

    stems = [e.stem for e in all_entries]
    length(unique(stems)) == length(stems) || error("Duplicate vignette stems detected in manifest.")

    expected_files = Set(e.stem * ".qmd" for e in all_entries)
    disk_files = Set(filter(f -> occursin(r"^\d\d_.*\.qmd$", f), readdir(vignettes_dir)))

    missing_files = setdiff(expected_files, disk_files)
    extra_files = setdiff(disk_files, expected_files)
    isempty(missing_files) || error("Manifest references missing .qmd files: $(sort!(collect(missing_files)))")
    isempty(extra_files) || error("Unlisted numbered .qmd files in vignettes/: $(sort!(collect(extra_files)))")
    return length(all_entries)
end

function render_quarto_tables(; link_prefix::AbstractString, link_ext::AbstractString)
    io = IOBuffer()
    for part in VIGNETTE_PARTS
        println(io, "### $(part.numeral): $(part.name)\n")
        println(io, "$(part.summary)\n")
        println(io, "| # | Vignette | Core Capabilities Covered |")
        println(io, "|--:|---|---|")
        for e in part.entries
            href = "$(link_prefix)$(e.stem)$(link_ext)"
            pr_str = isempty(e.prereqs) ? "" : " *(Builds on: $(e.prereqs))*"
            println(io, "| $(e.num) | [$(e.title)]($(href))$(pr_str) | $(e.capabilities) |")
        end
        println(io)
    end
    return String(take!(io))
end

# Documenter's left sidebar lists every H1 (`#`) and H2 (`##`) heading on the active page,
# so using `#` for Parts and `##` for individual vignettes exposes both all section headings
# and every individual vignette directly in the `/vignettes/` sidebar.
function render_documenter_sections(; link_prefix::AbstractString, link_ext::AbstractString)
    io = IOBuffer()
    for part in VIGNETTE_PARTS
        println(io, "# $(part.numeral): $(part.name)\n")
        println(io, "$(part.summary)\n")
        for e in part.entries
            href = "$(link_prefix)$(e.stem)$(link_ext)"
            pr_str = isempty(e.prereqs) ? "" : " · *Builds on: $(e.prereqs)*"
            println(io, "## $(e.num). $(e.title)\n")
            println(io, "$(e.summary)\n")
            println(io, "[**Open rendered vignette →**]($(href))$(pr_str)\n")
            println(io, "**Capabilities:** $(e.capabilities)\n")
        end
    end
    return String(take!(io))
end

function generate_all()
    vignettes_dir = @__DIR__
    repo_root = normpath(joinpath(vignettes_dir, ".."))
    n = validate_manifest(vignettes_dir)

    index_qmd = """
    ---
    title: "RenyiTransferEntropy.jl Vignettes"
    subtitle: "A Progressive Curriculum from Rényi Transfer Entropy Basics and Seasonal Surrogates to Spatial Outbreak Networks, Project Tycho Case Studies, Uncertainty Quantification, and Arimoto–Rényi Extensions"
    ---

    Welcome to the **RenyiTransferEntropy.jl** vignette series—executable Quarto `.qmd` notebooks using the Julia engine. The curriculum progresses from foundational Rényi transfer entropy estimation and structured surrogate calibration through conditional-permutation, de-waved, and Gaussian-copula confounding control, reporting-lag forecast screening, exposure-weighted Mack (1993) delay nowcasting, spatial outbreak case studies (UK measles and DRC Bundibugyo Ebola), Project Tycho US surveillance networks with `Graphs.jl`, nonparametric uncertainty bounds, exact Bayesian Context Trees, and Arimoto–Rényi extensions.

    ## Curriculum

    $(render_quarto_tables(; link_prefix = "", link_ext = ".qmd"))
    $(MATURITY_TABLE)
    ## Rendering & Verifying Locally

    Run all commands from the repository root:

    ```bash
    julia vignettes/manifest.jl
    julia --project=vignettes -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
    julia --project=vignettes vignettes/verify_vignettes.jl
    quarto render vignettes
    ```
    """

    write(joinpath(vignettes_dir, "index.qmd"), index_qmd)
    println("Manifest validated ($(n) vignettes across $(length(VIGNETTE_PARTS)) parts).")
    println("Wrote vignettes/index.qmd.")

    docs_src = joinpath(repo_root, "docs", "src")
    if isdir(docs_src)
        docs_md = """
        # Vignettes

        The **RenyiTransferEntropy.jl** vignettes are executable Quarto notebooks (Julia engine) in the `vignettes/` directory of the repository, organized as a progressive curriculum from foundational concepts to real-world epidemiological networks, uncertainty quantification, and Arimoto–Rényi extensions. Run from the repository root:

        ```sh
        julia --project=vignettes -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
        quarto render vignettes
        ```

        $(render_documenter_sections(; link_prefix = "vignettes/", link_ext = ".html"))
        $(MATURITY_TABLE)
        """
        write(joinpath(docs_src, "vignettes.md"), docs_md)
        println("Wrote docs/src/vignettes.md.")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate_all()
end
