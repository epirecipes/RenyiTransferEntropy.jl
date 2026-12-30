# Vignettes

The vignettes are 15 executable Quarto documents (Julia engine) in the `vignettes/` directory of the repository, organized into four parts. Run from the repository root:

```sh
julia --project=vignettes -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
quarto render vignettes
```

### Part I: Foundations: Rényi Transfer Entropy, Discretization & Surrogates

Core Jizba escort-distribution Rényi transfer entropy, order-q tail weighting, discretization encoders for skewed and zero-inflated incidence, and structured seasonal and conditional surrogate nulls.

| # | Vignette | Core Capabilities Covered |
|--:|---|---|
| 1 | [Rényi Transfer Entropy Basics & the q-Spectrum](vignettes/01_rte_basics_and_q_spectrum.html) | `renyi_te`, `TEResult`, `QuantileBins`, `UniformBins`, `HurdleBins`, `OrdinalPattern`, `scan_q`, `scan_lag`, `scan_qh`, `simulate_forced_tsir` |
| 2 | [Seasonal Confounding, Preprocessing & Surrogate Nulls](vignettes/02_seasonality_and_surrogates.html) *(Builds on: 1)* | `simulate_uncoupled_seasonal_sir`, `IIDShuffle`, `ConditionalShuffle`, `MarkovBlockBootstrap`, `SeasonalShift`, `BlockShuffle`, `PhaseRandomize`, `CircularShift`, `growth_rate`, `log1p_diff`, `seasonal_anomaly`, `harmonic_phase`, `conditional_renyi_te` |

### Part II: Confounding Control, Forecast Screening & Delay Nowcasting

Resolving 4D conditional histogram sparsity via overlap-guarded de-waved 3D RTE and bin-free Gaussian-copula TE, stratified conditional-permutation nulls for q != 1, lag-aware predictor screening, regularized forecasting, proper scoring, and exposure-weighted Mack (1993) nowcasting.

| # | Vignette | Core Capabilities Covered |
|--:|---|---|
| 3 | [Conditional, De-Waved & Gaussian-Copula Transfer Entropy](vignettes/03_conditional_dewaved_and_gcopula_te.html) *(Builds on: 1, 2)* | `ConditionalShuffle`, `conditional_renyi_te`, `dewaved_series`, `dewaved_renyi_te` (`smooth_window <= h`, `leave_two_out`, `:log_share`, `:residual`), `rank_normal_scores`, `gcopula_conditional_te`, `pairwise_te_matrix` |
| 4 | [Reporting-Lag Screening, Regularized Forecasting & Scoring](vignettes/04_lag_aware_screening_and_forecasting.html) *(Builds on: 1, 2, 3)* | `screen_predictors` (`target_lag`), `build_lagged_design`, `causal_ffill_impute`, `zscore_fit_transform`, `fit_ridge`/`predict_ridge`, `fit_gam_ridge`, `fit_gbm`, `mse`, `tail_mse`, `HUB_QUANTILES`, `score_wis`, `score_energy`, `score_presence`, `score_trend` |
| 5 | [Reporting-Delay Nowcasting, Renewal Priors & Associations.jl](vignettes/05_nowcasting_and_renewal_dynamics.html) *(Builds on: 3, 4)* | Exposure-weighted `mack_chain_ladder` (Mack 1993 process + parameter MSEP), `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, and the optional `Associations.jl` extension (`associations_renyi_te`) |

### Part III: Applied Epidemiological Case Studies

End-to-end real-world spatial flow discovery, causal confounding diagnosis, negative-control calibration, and strictly nested out-of-sample forecasting on classic UK measles metapopulations, DRC Bundibugyo Ebola surveillance, and Bristol NHS hospital harm.

| # | Vignette | Core Capabilities Covered |
|--:|---|---|
| 6 | [Pre-Vaccination UK Measles: Spatial Flows, CCS Hierarchy & Forecasting](vignettes/06_uk_measles_spatial_flows.html) *(Builds on: 1, 2, 3, 4)* | End-to-end `panelPomp::uk_measles` (1944–1965) workflow: Grenfell–Bjørnstad CCS hub asymmetry, population-noise negative control, annual calendar-phase vs. aggregate-sum conditioning, BH FDR multiplicity control, and strictly nested two-stage spatial forecasting (`1959–1965`) |
| 7 | [Applied Surveillance: Outbreak Spillover (BDBV) & Hospital Harm (NHS-EAD)](vignettes/07_applied_surveillance_workflows.html) *(Builds on: 3, 4, 5, 6)* | Real-data DRC BDBV Ebola health-zone de-waved spillover vs. shared-wave confounding, lag-3 NHS-EAD hospital harm screening principles, and cross-domain conditioning & forecasting decision guide |

### Part IV: Project Tycho US Surveillance Case Studies (1920–2004): Graphs.jl Networks & Rényi vs. Shannon

Five figure-rich visual case studies built on Project Tycho Level 2 (Zenodo 10.5281/zenodo.12608994, CC-BY-4.0) combining `Graphs.jl` directed predictive flow networks, `CairoMakie` geographic & trajectory visualizations, head-to-head Rényi (q != 1) vs. Shannon (q = 1) benchmarks, and strictly nested spatial forecasting.

| # | Vignette | Core Capabilities Covered |
|--:|---|---|
| 8 | [Project Tycho US Poliomyelitis: Continental Wave, Graphs.jl Network & Forecasting](vignettes/08_tycho_polio_continental_wave.html) *(Builds on: 1, 2, 3, 4)* | US state polio (1930–1955): South→North Hovmöller wave, `Graphs.SimpleDiGraph` interstate flow maps, bulk Rényi q=2.0 vs. Shannon q=1.0 locality (6.7× vs. 5.4× Near/Far), and −19% to −26% nested spatial forecasting gains |
| 9 | [Project Tycho 122-Cities Pneumonia & Influenza: Air-Hub Network & Rényi Tail Advantage](vignettes/09_tycho_pi_airhub_network.html) *(Builds on: 1, 2, 3, 4, 8)* | US metropolitan P&I deaths (1968–2004): non-local `Graphs.jl` air-hub topology, escort-weight mechanics, +22% more BH-FDR edges at q=1.5–2.0, and Rényi q=2.0 (h=2w) & q=0.5 (h=4w) beating Shannon TE in nested forecasting |
| 10 | [Project Tycho US Scarlet Fever: High-Completeness Endemic Flows & Two-Sided Rényi Gains](vignettes/10_tycho_scarlet_fever_endemic.html) *(Builds on: 1, 2, 3, 4, 8)* | 98.8%-complete state scarlet fever (1928–1951): `Graphs.jl` Midwest–Northeast corridors, sharper spatial localization at q=0.5–0.75 vs. Shannon, and Rényi q=2.0 & q=0.5 forecasting wins at h=2 and h=4 weeks |
| 11 | [Project Tycho US Hepatitis A: Unconfounded Distance Decay & Non-Stationary Forecast Failure](vignettes/11_tycho_hepatitis_a_nonstationarity.html) *(Builds on: 2, 3, 4, 8)* | Low-seasonality state Hepatitis A (1966–1994, Seas R²=0.011): steepest distance decay (r=−0.57), q=1.5–2.0 gains over Shannon, `Graphs.jl` regional clusters, epoch-rewiring diagnosis, and static vs. rolling-window forecast comparison |
| 12 | [Project Tycho 12-City × 4-Pathogen Panel: Seasonal Falsification, Graphs.jl & Rényi Synthesis](vignettes/12_tycho_multipathogen_falsification.html) *(Builds on: 2, 3, 4, 8, 9, 10, 11)* | 12 US cities × 4 concurrent diseases (1920–1945): `Graphs.jl` seasonal falsification cliff (IIDShuffle 12/12 collapsed by CondPhase q=0.5 & BlockShuffle(52)), 12-city spatial positive control, forecasting falsification, and 5-panel Rényi vs. Shannon guide |
| 13 | [Nonparametric Uncertainty Bounds, Directional Probabilities & R Reference Parity](vignettes/13_nonparametric_uncertainty_and_reference_parity.html) *(Builds on: 1, 3, 4, 8, 9)* | `BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty` (auto bias-corrected pivotal CIs), `gcopula_te_uncertainty` (`bartlett_ess_ratio`, Ince 2017 `gcopula_bias`, Fisher-z, `ci_bca`, BIC `pip`), `pairwise_te_uncertainty`, `uncertainty_screen_predictors`, and ~1–16 ULP parity vs. CRAN `RTransferEntropy`, `infotheo` & `boot` |
| 14 | [Bayesian Context Trees (BCT) & Block-BCa Uncertainty Intervals](vignettes/14_bayesian_context_trees_and_bca.html) *(Builds on: 1, 3, 8, 9, 13)* | `fit_bct`, `bct_log_marginal_likelihood`, `bct_te_uncertainty` (Coupled Single-Tree variable-memory BCT, surrogate-free `log_bf10` & `pip`), `block_bca_interval`, pivotal vs. BCa geometry, and ~1–11 ULP parity vs. CRAN `BCT 1.3` |
| 15 | [Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Value](vignettes/15_arimoto_thresholds_and_directional.html) *(Builds on: 1, 2, 8, 9, 13)* | `arimoto_conditional_entropy`, `arimoto_te` (exact zero under CI ∀ q > 0), `exceedance_te`, `threshold_profile`, `stepdown_maxt`, `SeasonalAnomalyShift`, `mid_pit`, `hac_wald_stat`, `directional_te`, `score_spherical`, `arimoto_spherical_bridge`, and 0–8 ULP parity vs. R `arte` |


## Scope & Feature Maturity

| Capability | Vignettes | Scope / Guarantees |
|---|---|---|
| Core Rényi & Conditional TE (`renyi_te`, `conditional_renyi_te`, `scan_q`, `scan_lag`, `scan_qh`, `pairwise_te_matrix`) | 1–3, 6–7 | Pure-Julia stdlib core; log-sum-exp stabilized JKS escort formulation with surrogate-centered effective TE and bidirectional net flow |
| Discretization & Surrogates (`QuantileBins`, `HurdleBins`, `OrdinalPattern`, `ConditionalShuffle`, `SeasonalShift`, `BlockShuffle`, `CircularShift`, `PhaseRandomize`) | 1–3, 6 | Zero-inflated hurdle encoding, stratified conditional-permutation nulls (`q != 1` & conditional TE), and calendar-aligned seasonal nulls |
| Macro-Wave Confounding Control (`dewaved_series`, `dewaved_renyi_te`, `rank_normal_scores`, `gcopula_conditional_te`) | 3, 6–7 | Overlap-guarded (`smooth_window <= h`) 3D de-waving and regularized bin-free Gaussian-copula conditional TE |
| Forecasting, Nowcasting & Proper Scoring (`screen_predictors`, `fit_ridge`, `fit_gam_ridge`, `fit_gbm`, `mack_chain_ladder`, `regularized_chain_ladder`, `throughput_adjust`, `renewal_convolve`, `score_wis`, `score_energy`) | 4–7 | Strictly causal lag-aligned design builders, exposure-weighted Mack (1993) triangle MSEP, and Hub probabilistic scoring rules |
| Nonparametric Uncertainty & Bayesian Edge PIPs (`BlockBayesianBootstrap`, `SeasonBlockBootstrap`, `te_uncertainty`, `gcopula_te_uncertainty`, `block_bca_interval`, `pairwise_te_uncertainty`, `uncertainty_screen_predictors`) | 13–14 | Pure-stdlib coherent seasonal block bootstrap, auto-pivotal CIs for discrete TE, `Block-BCa` for `GCop`, Ince (2017) digamma bias, Bartlett $N_{\text{eff}}$ Fisher-$z$ & BIC edge PIPs; verified to ~1–16 ULP vs. CRAN `RTransferEntropy`/`infotheo`/`boot` |
| Exact Bayesian Context Trees (`fit_bct`, `bct_log_marginal_likelihood`, `bct_te_uncertainty`, `BCTModel`, `BCTTEResult`) | 14 | Pure-stdlib exact KT/CTW variable-memory context trees matching CRAN `BCT 1.3` to ~1–11 ULP, plus Coupled Single-Tree BCT TE with exact surrogate-free `log_bf10`/`pip` and spike-and-slab posterior intervals |
| Arimoto–Rényi TE, Threshold Profiles, Directional Sign & Spherical Bridge (`arimoto_te`, `exceedance_te`, `threshold_profile`, `directional_te`, `stepdown_maxt`, `SeasonalAnomalyShift`, `score_spherical`, `arimoto_spherical_bridge`) | 15 | Pure-stdlib Arimoto conditional Rényi TE (strictly ≥ 0 and 0 iff conditionally independent ∀ $q > 0$), exceedance ladders with family-wise step-down max-T, signed mid-PIT HAC Wald companion, and order-2 spherical Bayes-risk bridge; verified to 0.0–8.0 ULP vs. R `arte` |
| Optional `Associations.jl` Extension (`associations_renyi_te`) | 5 | Zero-cost weak-dependency extension (`ext/AssociationsExt.jl`) bridging gap-preserving continuous $k$-NN and binning CMI estimators |

## Which Estimator or Conditioning Strategy Should I Use?

- **Quick exploratory check for nonlinear/tail coupling on stationary anomalies:** `renyi_te(..., q=0.5, encoder=QuantileBins(3))` (automatically defaults to `ConditionalShuffle()` at $q \ne 1$; Vignettes 1, 3).
- **Zero-inflated outbreak counts with fadeouts or sparse bursts:** `HurdleBins(2)` with `q=0.5` or `q=1.0` (Vignettes 1, 6, 7).
- **Strongly seasonal series (annual/biennial climate or respiratory cycles):** `SeasonalShift(period)` or calendar-aligned `BlockShuffle(period)` combined with `seasonal_anomaly` or `conditional_renyi_te(..., harmonic_phase(...); surrogate=ConditionalShuffle())` (Vignettes 2, 6).
- **Diffuse or external shared epidemic wave (e.g., multi-zone outbreak or hospital winter congestion):** `dewaved_renyi_te(..., smooth_window <= h, leave_two_out=true)` or bin-free `gcopula_conditional_te` (Vignettes 3, 7).
- **Metapopulation with dominant pacemaker hubs (e.g., UK measles megacities):** Condition on **annual calendar phase** (`dayofyear`-based phase / deseasonalized `gcopula_conditional_te`) paired with a population-noise negative control to evaluate the hub hierarchy, and reserve `dewaved_renyi_te` on the aggregate sum for inspecting residual local corridors (Vignette 6).
- **Operational forecasting under target reporting lags ($\delta_Y > 0$):** `screen_predictors(..., target_lag=δY)` + `mack_chain_ladder` / `regularized_chain_ladder` + `throughput_adjust` nowcasting + strictly nested regularized `fit_ridge` (Vignettes 4–7).

