# GravitationalWaveBayes.jl notebooks

- `*.ipynb`: Jupyter notebooks, one per documentation tutorial, generated from `docs/literate/*.jl` with
  `julia --project=docs notebooks/generate.jl`. Do not edit them by hand: edit the Literate source in
  `docs/literate/` and regenerate. They need an IJulia kernel, installed in your global environment
  (`using Pkg; Pkg.add("IJulia")`), preferably with threads
  (`IJulia.installkernel("Julia 8 threads", env=Dict("JULIA_NUM_THREADS" => "8"))`). The first cell of each
  notebook activates this directory's `Project.toml` (GravitationalWaveBayes from the repository root via
  `[sources]`) and installs it. Run directories go to `notebooks/runs/` (gitignored).
- `pluto/*.jl`: interactive [Pluto.jl](https://plutojl.org/) notebooks, edited directly (not generated):
  - `likelihood_explorer.jl`: sliders over an injected signal's parameters, showing the whitened template,
    the residual and log-likelihood slices;
  - `posterior_explorer.jl`: corner plots, credible intervals and SMC diagnostics for any run directory, with an
    optional second run to overlay.

  Open them with `julia --project=notebooks -e 'using Pluto; Pluto.run()'` and pick the file. Each notebook
  activates this directory's environment itself.

Each notebook starts with its settings (particle count, device, number of injections). The defaults run on a laptop
CPU in minutes; the same notebooks run production-size analyses on a GPU when you change them. See the
documentation's [Large studies](https://juliagravitationalwaves.github.io/GravitationalWaveBayes.jl/dev/guide/studies/)
page.
