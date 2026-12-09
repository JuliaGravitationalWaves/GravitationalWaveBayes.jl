### A Pluto.jl notebook ###
# v1.0.3

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 168f2c55-621a-4b88-95d8-f2809ba7c22d
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))     # the notebooks/ environment
    Pkg.instantiate()
end

# ╔═╡ a175f0f7-a53c-434a-bef3-c8cb45a34b92
using GravitationalWaveBayes, CairoMakie, PairPlots, PlutoUI, Serialization, Statistics, TOML, Printf

# ╔═╡ f1e23ff9-586e-4e5f-9525-9e65c600afc4
default_run = normpath(joinpath(@__DIR__, "..", "runs", "first_analysis"))

# ╔═╡ 7f5170f5-5828-4a47-bbae-d0f3871639b0
md"""
# Posterior explorer

Point this notebook at any run directory written by `scripts/run_from_config.jl` (SMC, NUTS, CPU or GPU, any
model). It converts the chain to physical parameters, draws a corner plot of the parameters you pick, and
overlays a second run if you give one. The defaults are the run directories of the tutorials (run
`01_first_analysis.ipynb` and `05_gw150914.ipynb` first), but any path works.

Run directory: $(@bind dir1 PlutoUI.TextField(80; default=default_run))

Second run to overlay (optional): $(@bind dir2 PlutoUI.TextField(80; default=""))
"""

# ╔═╡ 285ba4a8-f8a2-409f-b30c-1f949b8f0c1e
"""
    load_run(dir) -> (; post, names, config, summary)

Physical posterior samples of a run directory (as in the tutorial *Working with results*): NUTS warmup dropped,
isotropic-spin rows mapped to spins, component masses, effective spin, angles, distance in Mpc.
"""
function load_run(dir)
    c = deserialize(joinpath(dir, "chain.jls"))
    cfg = TOML.parsefile(joinpath(dir, "config_used.toml"))
    sampler = get(cfg, "sampler", Dict())
    smc = get(sampler, "method", "nuts") == "smc"
    nwarm = smc ? 0 : get(sampler, "nwarmup", get(sampler, "nsteps", 200) ÷ 2)
    chain = c.chain[:, :, (nwarm + 1):end]
    X = reshape(chain, size(chain, 1), :)
    prior = get(cfg, "prior", Dict())
    if get(prior, "spins", "ball") == "isotropic"
        a = get(prior, "spin_max", 0.99)
        X = isotropic_spins!(similar(X), X, a isa AbstractVector ? Tuple(Float64.(a)) : Float64(a))
    end
    row(n) = X[findfirst(==(n), c.names), :]
    mc, q = row("mc"), row("q")
    M = mc ./ (q ./ (1 .+ q) .^ 2) .^ (3 / 5)
    m1, m2 = M ./ (1 .+ q), M .* q ./ (1 .+ q)
    chi1, chi2 = row("chi1"), row("chi2")
    post = (; mc, q, m1, m2, M, chi1, chi2, chi_eff=(chi1 .* m1 .+ chi2 .* m2) ./ M, dL=1000 .* row("dL"),
            ra=row("ra"), dec=asin.(clamp.(row("sin_dec"), -1, 1)),
            theta_jn=acos.(clamp.(row("cos_theta_jn"), -1, 1)), cos_theta_jn=row("cos_theta_jn"), psi=row("psi"),
            phase=row("phase"), time=row("t_c"))
    if "chi1x" in c.names
        a1p, a2p = hypot.(row("chi1x"), row("chi1y")), hypot.(row("chi2x"), row("chi2y"))
        post = (; post..., chi_p=max.(a1p, (4 .* q .+ 3) ./ (4 .+ 3 .* q) .* q .* a2p),
                a1=hypot.(a1p, chi1), a2=hypot.(a2p, chi2))
    end
    sfile = joinpath(dir, "smc_summary.txt")
    summary = isfile(sfile) ? Dict(strip(k) => strip(v) for (k, v) in (split(l, " = "; limit=2) for l in eachline(sfile))) :
              Dict{String,String}()
    return (; post, names=c.names, config=cfg, summary)
end

# ╔═╡ 3254943e-d77a-4948-940c-96e1dc671eae
run1 = isfile(joinpath(dir1, "chain.jls")) ? load_run(dir1) : nothing

# ╔═╡ b114de50-a9b5-4265-a733-bb7fb2367e20
run2 = (!isempty(strip(dir2)) && isfile(joinpath(dir2, "chain.jls"))) ? load_run(dir2) : nothing

# ╔═╡ 9372779f-5f2b-4a2c-bf97-1fdf309d2261
if run1 === nothing
    md"!!! warning \"No run\"\n    `$(dir1)` has no `chain.jls`. Run a tutorial notebook first, or enter another run directory."
else
    s = run1.summary
    cfg = run1.config
    md"""
    **$(get(get(cfg, "model", Dict()), "name", "?"))**, $(get(get(cfg, "sampler", Dict()), "method", "nuts")) on $(get(get(cfg, "sampler", Dict()), "device", "cpu")),
    $(length(run1.post.mc)) samples. $(isempty(s) ? "" : "log Z = $(s["logZ"]), $(s["nstages"]) stages, $(s["ancestors_unique"]) unique ancestors, $(round(parse(Float64, s["wall_seconds"]); digits=0)) s wall time.")
    """
end

# ╔═╡ 7d52042f-3356-4016-a05e-91f624b23b3d
md"""
## Parameters

$(@bind params PlutoUI.MultiCheckBox(run1 === nothing ? [:mc] : collect(keys(run1.post)); default=[:mc, :q, :chi_eff, :dL, :cos_theta_jn]))

Credible level: $(@bind level PlutoUI.Slider([0.5, 0.68, 0.9, 0.95, 0.99]; default=0.9, show_value=true))
"""

# ╔═╡ 0165ed01-f3e4-44a8-8327-b6a28f557cac
const LABELS = Dict(:mc => "𝓜 [M⊙]", :q => "q", :m1 => "m₁ [M⊙]", :m2 => "m₂ [M⊙]", :M => "M [M⊙]",
                    :chi1 => "χ₁", :chi2 => "χ₂", :chi_eff => "χ_eff", :chi_p => "χ_p", :a1 => "a₁", :a2 => "a₂",
                    :dL => "d_L [Mpc]", :ra => "α", :dec => "δ", :theta_jn => "θ_JN", :cos_theta_jn => "cos θ_JN",
                    :psi => "ψ", :phase => "φ", :time => "t")

# ╔═╡ 59060b4d-e49a-4f8c-9bd8-a2ad800715fb
if run1 !== nothing && !isempty(params)
    sel(r) = NamedTuple{Tuple(filter(k -> haskey(r.post, k), params))}(map(k -> r.post[k], filter(k -> haskey(r.post, k), params)))
    series = Any[PairPlots.Series(sel(run1); label=basename(normpath(dir1)), color=Makie.wong_colors()[1])]
    run2 === nothing || push!(series, PairPlots.Series(sel(run2); label=basename(normpath(dir2)), color=Makie.wong_colors()[2]))
    pairplot(series...; labels=LABELS)
end

# ╔═╡ fc1d3cf1-430b-4180-92d2-32978bb799cd
if run1 !== nothing
    lo, hi = (1 - level) / 2, (1 + level) / 2
    rows = String[]
    for k in params
        cells = String[]
        for r in (run1, run2)
            (r === nothing || !haskey(r.post, k)) && continue
            x = r.post[k]
            m = median(x)
            push!(cells, @sprintf("%.3f (+%.3f / −%.3f)", m, quantile(x, hi) - m, m - quantile(x, lo)))
        end
        push!(rows, "| $(get(LABELS, k, string(k))) | " * join(cells, " | ") * " |")
    end
    head = run2 === nothing ? "| parameter | median ($(round(Int, 100level))%) |\n|---|---|" :
           "| parameter | run 1 | run 2 |\n|---|---|---|"
    Markdown.parse(head * "\n" * join(rows, "\n"))
end

# ╔═╡ 4c7ebd12-3771-4fdb-a4ef-a6011e0f39a0
md"""
## SMC ladder

The tempering ladder of an SMC run: one point per stage. Long runs of tiny β steps mean the posterior is much
narrower than the prior in some direction. That is a candidate for better likelihood options (a time reference,
marginalization) or more particles.
"""

# ╔═╡ 68980148-f320-43ec-9bdc-f0e48db7dd6e
if run1 !== nothing && haskey(run1.summary, "beta_schedule")
    fig = Figure(size=(560, 300))
    ax = Axis(fig[1, 1]; xlabel="stage", ylabel="β", yscale=log10)
    for (r, d, c) in ((run1, dir1, 1), (run2, dir2, 2))
        (r === nothing || !haskey(r.summary, "beta_schedule")) && continue
        b = parse.(Float64, split(strip(r.summary["beta_schedule"], ['[', ']']), ","))
        scatterlines!(ax, 1:length(b), max.(b, 1e-6); label=basename(normpath(d)), color=Makie.wong_colors()[c])
    end
    axislegend(ax; position=:rb)
    fig
end

# ╔═╡ Cell order:
# ╟─7f5170f5-5828-4a47-bbae-d0f3871639b0
# ╟─f1e23ff9-586e-4e5f-9525-9e65c600afc4
# ╠═168f2c55-621a-4b88-95d8-f2809ba7c22d
# ╠═a175f0f7-a53c-434a-bef3-c8cb45a34b92
# ╟─285ba4a8-f8a2-409f-b30c-1f949b8f0c1e
# ╠═3254943e-d77a-4948-940c-96e1dc671eae
# ╠═b114de50-a9b5-4265-a733-bb7fb2367e20
# ╟─9372779f-5f2b-4a2c-bf97-1fdf309d2261
# ╟─7d52042f-3356-4016-a05e-91f624b23b3d
# ╟─0165ed01-f3e4-44a8-8327-b6a28f557cac
# ╟─59060b4d-e49a-4f8c-9bd8-a2ad800715fb
# ╟─fc1d3cf1-430b-4180-92d2-32978bb799cd
# ╟─4c7ebd12-3771-4fdb-a4ef-a6011e0f39a0
# ╟─68980148-f320-43ec-9bdc-f0e48db7dd6e
