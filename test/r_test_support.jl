# Subprocess probe for optional live R reference parity checks
# Modeled on ecorecipes/GAM.jl's test/r_test_support.jl pattern:
#   - Offline/default CI runs against committed IEEE-754 fixtures in test/r_comparison/.
#   - When Rscript + RTransferEntropy + infotheo + boot are installed, live checks also run.
#   - Set ENV["RTE_REQUIRE_R"] = "true" to fail rather than skip if R references are unavailable.

module RTestSupport

export probe_r_reference, r_reference_available

const _CACHED_OK = Ref{Union{Nothing, Bool}}(nothing)

function probe_r_reference(; required::Bool = get(ENV, "RTE_REQUIRE_R", "false") == "true")
    if _CACHED_OK[] !== nothing
        ok = _CACHED_OK[]::Bool
        if !ok && required
            error("RTE_REQUIRE_R=true, but Rscript with RTransferEntropy/infotheo/boot is unavailable.")
        end
        return ok
    end
    cmd = `Rscript -e "suppressPackageStartupMessages({library(RTransferEntropy); library(infotheo); library(boot); library(BCT)}); cat('OK\n')"`
    ok = false
    try
        out = read(pipeline(cmd; stderr = devnull), String)
        ok = occursin("OK", out)
    catch
        ok = false
    end
    _CACHED_OK[] = ok
    if !ok && required
        error("RTE_REQUIRE_R=true, but the Rscript reference probe failed.")
    end
    return ok
end

r_reference_available() = probe_r_reference()

end # module RTestSupport
