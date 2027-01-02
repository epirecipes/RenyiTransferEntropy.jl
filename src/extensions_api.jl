# Public stub functions implemented by Julia 1.9+ weak-dependency package extensions:
#   - `ext/GraphsExt.jl` (loaded when `using Graphs`)
#   - `ext/MakieExt.jl`  (loaded when `using Makie` / `CairoMakie` / `GLMakie` / `WGLMakie`)
#   - `ext/TablesExt.jl` (loaded when `using Tables` / `DataFrames` / `CSV`)

"""
    causal_flow_graph(res; alpha=0.05, adjust=:bh, min_te=0.0, use_net=false)
    causal_flow_graph(res::CausalDiscoveryResult; alpha=res.alpha, min_te=-Inf,
                      include_contemporaneous=res.include_contemporaneous)
    causal_flow_graph(res::PAGDiscoveryResult; alpha=res.alpha, min_te=-Inf,
                      include_possible=false, visible_only=false,
                      include_contemporaneous=res.include_contemporaneous)

Construct a directed weighted `Graphs.SimpleDiGraph` from a `PairwiseTEResult`,
`MultivariatePointProcessResult`, `CausalDiscoveryResult`, `PAGDiscoveryResult`, or
`(te_matrix, p_matrix)` pair. For `PAGDiscoveryResult`, directed edges include definite
causal (`-->`) links (plus uncertain `o->` links when `include_possible=true`; or only
Zhang-visible definite directed links when `visible_only=true`, which requires
`include_possible=false` and `alpha == res.alpha`), while definite latent-confounded
(`<->`), uncertain (`o-o`/`o->`), and `:conflict` pairs are returned separately. Requires
loading `Graphs.jl` (`using Graphs`) to activate `GraphsExt`.
"""
function causal_flow_graph end

"""
    plot_q_spectrum(results; kwargs...)

Plot Rényi/Arimoto transfer entropy across orders `q` with surrogate uncertainty bands.
Requires loading a Makie backend (e.g., `using CairoMakie`) to activate `MakieExt`.
"""
function plot_q_spectrum end

"""
    plot_qh_heatmap(profile::QHProfile; metric=:effective_te, alpha=0.05, kwargs...)

Plot a 2D heatmap of transfer entropy across Rényi orders `q` and forecast horizons `h`.
Requires loading a Makie backend (e.g., `using CairoMakie`) to activate `MakieExt`.
"""
function plot_qh_heatmap end

"""
    plot_causal_network(res; alpha=0.05, adjust=:bh, min_te=0.0, kwargs...)
    plot_causal_network(res::CausalDiscoveryResult; alpha=res.alpha, min_te=-Inf,
                        show_lags=true, include_contemporaneous=res.include_contemporaneous, kwargs...)
    plot_causal_network(res::PAGDiscoveryResult; show_lags=true,
                        include_contemporaneous=res.include_contemporaneous, kwargs...)

Plot a directed causal flow network diagram from a `PairwiseTEResult`,
`MultivariatePointProcessResult`, `CausalDiscoveryResult`, or `PAGDiscoveryResult`
(rendering definite causal `-->`, definite latent-confounded `<->`, and uncertain
`o->` / `o-o` PAG endpoint marks). Requires loading a Makie backend to activate `MakieExt`.
"""
function plot_causal_network end

"""
    plot_mnar_breakdown(res::ManskiMissingnessResult; kwargs...)

Plot the Manski–Arimoto MNAR partial-identification envelope `[lower, upper]` across
missingness fractions `δ`, marking observed missingness `δ_obs`, exact universal breakdown
`δ*`, and the Sibson closed-form bound `δ_Sibson`. Requires loading a Makie backend.
"""
function plot_mnar_breakdown end

"""
    plot_point_process_intensity(tx, ty, res::PointProcessTEResult; n_grid=400, kwargs...)

Plot source and target event rasters alongside fitted full `λ_{Y|Y,X}(t)` and reduced
`λ_{Y|Y}(t)` Hawkes conditional intensity trajectories. Requires loading a Makie backend.
"""
function plot_point_process_intensity end

"""
    plot_pag_effect_bounds(results::AbstractVector{PAGEffectBoundsResult}; metric=:beta, kwargs...)
    plot_pag_effect_bounds(res::PAGEffectBoundsResult; metric=:beta, kwargs...)

Plot interventional effect bounds (`metric=:beta`, linear total causal slope with HAC 95%
CIs for point-identified effects and `[lower, upper]` LV-IDA intervals for partially
identified effects) or adjustment-set Arimoto–Rényi transfer entropy bounds (`metric=:te`)
across one or more `PAGEffectBoundsResult` objects, visually distinguishing
`:identifiably_zero`, `:point_identified`, `:partially_identified`, and
`:unidentified_latent` pairs. Requires loading a Makie backend.
"""
function plot_pag_effect_bounds end
