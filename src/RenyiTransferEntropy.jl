module RenyiTransferEntropy

using LinearAlgebra
using Printf
using Random
using Statistics

export AbstractEncoder, QuantileBins, UniformBins, HurdleBins, OrdinalPattern, PreEncoded
export AbstractSurrogate, IIDShuffle, ConditionalShuffle, MarkovBlockBootstrap
export CircularShift, SeasonalShift, SeasonalAnomalyShift, BlockShuffle, PhaseRandomize
export AbstractBootstrap, SeasonBlockBootstrap, BlockBayesianBootstrap
export TEResult, QHProfile, ScreeningRow, PairwiseTEResult
export TEUncertaintyResult, GCopulaUncertaintyResult, PairwiseUncertaintyResult
export BCTNode, BCTModel, BCTTEResult
export ThresholdProfileResult, DirectionalTEResult
export HierarchicalDecompositionResult, BlackwellGarblingResult, CoarseGrainScaleRow, ArimotoPIDResult
export ArimotoInfluenceResult, PhaseSplitBCTResult, DirichletArimotoResult, ConfounderSensitivityResult, SequentialEValueResult
export IPWArimotoResult, RubinMIArimotoResult, ManskiMissingnessResult, OverlapShrinkageResult, ClockWindowTEResult, BridgeNonOverlapResult
export ContinuousTEResult, PointProcessTEResult, MultivariatePointProcessResult
export CausalDiscoveryResult, PAGDiscoveryResult
export PAGVisibleEdge, PAGVisibilityResult, PAGAdjustmentResult, PAGEffectBoundsResult

export encode, fit_edges, apply_edges
export renyi_entropy, weighted_renyi_entropy, raw_renyi_te, raw_conditional_renyi_te
export weighted_renyi_te, weighted_gcopula_te
export renyi_te, conditional_renyi_te, dewaved_renyi_te, gcopula_conditional_te, associations_renyi_te
export arimoto_conditional_entropy, arimoto_te_from_pmf, raw_arimoto_te, weighted_arimoto_te, arimoto_te
export hierarchical_arimoto_decomposition, blackwell_garbling_ratio, coarse_grain_blocks, coarse_grain_spectrum, arimoto_pid, arimoto_pid_order2
export arimoto_influence_uq, phase_split_bct_te, dirichlet_arimoto_posterior, confounder_sensitivity_bounds, sequential_evalue_te
export ipw_arimoto_te, rubin_mi_arimoto_te, manski_missingness_bounds, exact_mnar_breakdown_delta, overlap_shrinkage_arimoto_te, clock_window_arimoto_te, bridge_nonoverlap_bounds
export continuous_arimoto_te, point_process_te, multivariate_point_process_te, simulate_hawkes_pair, simulate_hawkes_network
export discover_causal_network, simulate_var_network, causal_graph_metrics
export discover_pag_network, simulate_latent_var_network, pag_graph_metrics, pag_edge_string
export pag_visible_edges, pag_adjustment_sets, pag_effect_bounds
export causal_flow_graph
export plot_q_spectrum, plot_qh_heatmap, plot_causal_network, plot_mnar_breakdown, plot_point_process_intensity, plot_pag_effect_bounds
export exceedance_te, threshold_profile, stepdown_maxt
export mid_pit, hac_wald_stat, directional_te
export score_spherical, score_brier_pmf, arimoto_spherical_bridge
export bartlett_ess_ratio, gcopula_bias, block_bca_interval
export te_uncertainty, gcopula_te_uncertainty, pairwise_te_uncertainty, uncertainty_screen_predictors
export fit_bct, bct_log_marginal_likelihood, bct_te_uncertainty
export generate_surrogate
export growth_rate, log1p_diff, seasonal_anomaly, harmonic_phase, rolling_mean, rolling_std
export causal_ffill_impute, zscore_fit_transform, rank_normal_scores, dewaved_series, renewal_convolve
export mack_chain_ladder, regularized_chain_ladder, throughput_adjust
export scan_q, scan_lag, scan_qh, pairwise_te_matrix, screen_predictors, adjust_pvalues
export fit_ridge, predict_ridge, build_lagged_design, evaluate_forecasts
export fit_gam_ridge, predict_gam_ridge, fit_gbm, predict_gbm
export mse, mae, rmse, tail_mse
export HUB_QUANTILES, score_wis, score_energy, score_presence, score_trend
export simulate_uncoupled_seasonal_sir, simulate_forced_tsir, simulate_two_patch_epidemic

include("types.jl")
include("discretization.jl")
include("entropy.jl")
include("surrogates.jl")
include("preprocessing.jl")
include("transfer_entropy.jl")
include("uncertainty.jl")
include("bct.jl")
include("arimoto.jl")
include("composition.jl")
include("arimoto_uq.jl")
include("incomplete.jl")
include("continuous.jl")
include("discovery.jl")
include("pag_discovery.jl")
include("pag_effects.jl")
include("scanning.jl")
include("forecasting.jl")
include("nowcasting.jl")
include("scoring.jl")
include("benchmarks.jl")
include("extensions_api.jl")

end # module RenyiTransferEntropy
