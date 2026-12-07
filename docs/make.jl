using Documenter
using Literate
using GravitationalWaveBayes

const DOCS_SRC = joinpath(@__DIR__, "src")
const LITERATE_DIR = joinpath(@__DIR__, "literate")
const GENERATED_DIR = joinpath(DOCS_SRC, "generated")

# Tutorials: docs/literate/*.jl -> docs/src/generated/*.md (build artifacts, gitignored). The same sources make
# notebooks/*.ipynb (notebooks/generate.jl). Add new tutorials to this list and to `pages`.
# `execute = false`: GPU-scale or large-download tutorials, shown with their code but not run by the docs build.
const LITERATE_TOPICS = [
    (name="01_first_analysis", title="Your first analysis", execute=true),
    (name="02_likelihood_and_gradients", title="The likelihood and its gradient", execute=true),
    (name="03_working_with_results", title="Working with results", execute=true),
    (name="04_injection_studies", title="Injection studies and P-P tests", execute=true),
    (name="05_gw150914", title="GW150914 on real data", execute=true),
    (name="06_source_frame_cosmology", title="Source frame and cosmology", execute=true),
    (name="07_gpu_production", title="Production runs on a GPU", execute=false),
]

# The run-config reference lives next to the configs (scripts/configs/README.md); copy it in rather than keeping a
# second copy.
mkpath(joinpath(DOCS_SRC, "guide"))
cp(joinpath(@__DIR__, "..", "scripts", "configs", "README.md"), joinpath(DOCS_SRC, "guide", "configs.md"); force=true)

mkpath(GENERATED_DIR)
for t in LITERATE_TOPICS
    kw = t.execute ? (;) : (; codefence="```julia" => "```")
    Literate.markdown(joinpath(LITERATE_DIR, "$(t.name).jl"), GENERATED_DIR; documenter=true, kw...)
end

DocMeta.setdocmeta!(GravitationalWaveBayes, :DocTestSetup, :(using GravitationalWaveBayes); recursive=true)

makedocs(;
    sitename="GravitationalWaveBayes.jl",
    modules=[GravitationalWaveBayes],
    authors="Paul Hopkins <paul.hopkins256@gmail.com>",
    format=Documenter.HTML(;
        canonical="https://juliagravitationalwaves.github.io/GravitationalWaveBayes.jl",
        edit_link="main",
        assets=String[],
        size_threshold_ignore=["guide/configs.md"],
        example_size_threshold=0,
    ),
    pages=[
        "Home" => "index.md",
        "Installation" => "installation.md",
        "Tutorials" => ["generated/$(t.name).md" for t in LITERATE_TOPICS],
        "User guide" => [
            "How an analysis works" => "guide/overview.md",
            "Waveform models" => "guide/models.md",
            "Choosing a sampler" => "guide/samplers.md",
            "Run outputs" => "guide/outputs.md",
            "Large studies" => "guide/studies.md",
            "Running on GPUs" => "guide/gpu.md",
            "Configuration reference" => "guide/configs.md",
        ],
        "Notebooks" => "notebooks.md",
        "API Reference" => [
            "Data, likelihoods and priors" => "api/data.md",
            "Samplers" => "api/sampling.md",
            "Diagnostics and utilities" => "api/tools.md",
        ],
    ],
    checkdocs=:exports,
    warnonly=[:missing_docs, :cross_references],
)

# The executed tutorials write their run directories next to the generated pages; keep them off the website.
rm(joinpath(@__DIR__, "build", "generated", "runs"); recursive=true, force=true)

deploydocs(;
    repo="github.com/JuliaGravitationalWaves/GravitationalWaveBayes.jl",
    devbranch="main",
)
