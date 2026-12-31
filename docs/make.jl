using Documenter
using RenyiTransferEntropy

# Bundle rendered Quarto vignettes into `docs/src/vignettes/` so Documenter copies
# them directly into the built HTML site (following the epirecipes/Sellke.jl pattern).
const SRC = joinpath(@__DIR__, "src")
const VIGNETTES = normpath(joinpath(@__DIR__, "..", "vignettes"))
let copied = 0
    if isdir(VIGNETTES)
        dest = joinpath(SRC, "vignettes")
        mkpath(dest)
        for f in sort(filter(f -> endswith(f, ".html") && occursin(r"^\d\d_", f), readdir(VIGNETTES)))
            cp(joinpath(VIGNETTES, f), joinpath(dest, f); force = true)
            copied += 1
        end
    end
    copied == 0 &&
        @warn "No rendered vignettes found in $(VIGNETTES); run `quarto render` in vignettes/ first."
    @info "Bundled $(copied) rendered vignette HTML file(s)."
end

DocMeta.setdocmeta!(RenyiTransferEntropy, :DocTestSetup, :(using RenyiTransferEntropy); recursive = true)

makedocs(;
    sitename = "RenyiTransferEntropy.jl",
    modules = [RenyiTransferEntropy],
    authors = "Simon D. W. Frost and contributors",
    repo = Remotes.GitHub("epirecipes", "RenyiTransferEntropy.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        edit_link = "main",
        canonical = "https://epirecip.es/RenyiTransferEntropy.jl",
        assets = String[],
        collapselevel = 3,
        size_threshold = 600 * 1024,
        size_threshold_warn = 200 * 1024,
    ),
    pages = [
        "Home" => "index.md",
        "Vignettes" => "vignettes.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
    warnonly = [:cross_references, :missing_docs],
    linkcheck = false,
)

deploydocs(;
    repo = "github.com/epirecipes/RenyiTransferEntropy.jl",
    devbranch = "main",
    push_preview = true,
)
