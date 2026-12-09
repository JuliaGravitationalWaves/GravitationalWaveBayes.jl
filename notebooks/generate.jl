using Literate

# Regenerates every notebooks/*.ipynb from its docs/literate/*.jl source.
# Run with: julia --project=docs notebooks/generate.jl
# The notebooks are committed (unlike docs/src/generated/, a build artifact) and saved unexecuted.

const ROOT = joinpath(@__DIR__, "..")
const LITERATE_DIR = joinpath(ROOT, "docs", "literate")

for file in sort(readdir(LITERATE_DIR))
    endswith(file, ".jl") || continue
    Literate.notebook(joinpath(LITERATE_DIR, file), @__DIR__; execute=false)
end
