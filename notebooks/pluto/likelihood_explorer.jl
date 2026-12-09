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

# ╔═╡ a612c777-25d0-40b5-bbcd-bc32232dfe5d
begin
    import Pkg
    Pkg.activate(joinpath(@__DIR__, ".."))     # the notebooks/ environment
    Pkg.instantiate()
end

# ╔═╡ 520e21d9-8c11-4423-bb22-86fe45c37f0b
using GravitationalWaveBayes, GravitationalWaveforms, GravitationalWaveData, CairoMakie, PlutoUI, Random, Printf

# ╔═╡ e2a8ca1c-e237-4917-8779-80d8853137ea
md"""
# Likelihood explorer

A binary black hole signal is injected into two simulated LIGO detectors at O4 design sensitivity (the same
injection as the tutorial *Your first analysis*). Move the sliders to change the template, and watch the whitened
template, the residual and the log-likelihood respond. This is the surface the samplers explore.

Everything uses the package's own forward model ([`simulate_injection`], [`detector_strain`],
[`batched_log_likelihood_kernel!`]), so what you see is exactly what the likelihood sees.
"""

# ╔═╡ 384aeb9a-b597-423a-a6c5-a14fbbec919c
md"""
## The injection
"""

# ╔═╡ 1065d61c-cd1a-4b84-8573-dc4e060fc94b
begin
    O4_ASD = joinpath(pkgdir(GravitationalWaveBayes), "data", "noise_curves", "aligo_O4high.txt")
    templates = [synthetic_gwdata(; detector=det, trigger_time=1126259462.4, duration=4.0, f_min=20.0,
                                  f_max=512.0, asd_file=O4_ASD) for det in (H1, L1)]
    freqs = templates[1].freqs
    df = freqs[2] - freqs[1]
    model = SEOBNRv5IMRAlignedSpinF2()
    component_masses(mc, q) = (M = mc / (q / (1 + q)^2)^(3 / 5); (M / (1 + q), M * q / (1 + q)))
    truth_sampled = (mc=30.0, q=0.8, chi1=0.3, chi2=0.1, dL=1.6, t_c=0.0, phase=1.0, ra=1.2, dec=-0.5,
                     theta_jn=0.5, psi=0.7)
    physical(p) = [component_masses(p.mc, p.q)..., p.chi1, p.chi2, p.dL, p.t_c, p.phase, p.ra, p.dec,
                   p.theta_jn, p.psi]
    data, info = simulate_injection(model, physical(truth_sampled), templates; rng=Xoshiro(3))
    lnL_noise = -sum(2df * sum(abs2.(d.strain) ./ d.psd) for d in data)
    md"Injected network SNR **$(round(info.network_optimal_snr; digits=1))**; truth: $(truth_sampled)"
end

# ╔═╡ 1b1ddb19-35c8-4e8b-8cff-b691decef6d0
md"""
## Template parameters

Start at the truth and move one slider at a time.

| | |
|---|---|
| chirp mass 𝓜 [M⊙] | $(@bind mc PlutoUI.Slider(28.0:0.01:32.0; default=30.0, show_value=true)) |
| mass ratio q | $(@bind q PlutoUI.Slider(0.3:0.01:1.0; default=0.8, show_value=true)) |
| spin χ₁ | $(@bind chi1 PlutoUI.Slider(-0.8:0.01:0.8; default=0.3, show_value=true)) |
| spin χ₂ | $(@bind chi2 PlutoUI.Slider(-0.8:0.01:0.8; default=0.1, show_value=true)) |
| distance d_L [Gpc] | $(@bind dL PlutoUI.Slider(0.5:0.01:3.0; default=1.6, show_value=true)) |
| time t_c [ms] | $(@bind tc_ms PlutoUI.Slider(-10.0:0.05:10.0; default=0.0, show_value=true)) |
| phase [rad] | $(@bind phase PlutoUI.Slider(0.0:0.01:6.28; default=1.0, show_value=true)) |
| inclination θ_JN [rad] | $(@bind theta_jn PlutoUI.Slider(0.0:0.01:3.14; default=0.5, show_value=true)) |
| detector to plot | $(@bind det_index PlutoUI.Select([1 => "H1", 2 => "L1"])) |
"""

# ╔═╡ d996a29a-27c5-4882-8126-bc29342dbe44
p = (; truth_sampled..., mc, q, chi1, chi2, dL, t_c=tc_ms / 1000, phase, theta_jn)

# ╔═╡ 3ee4470e-3e5c-4572-a3f8-de0c8df351c2
begin
    cfg1 = PEConfig{Float64}(length(freqs), 1, 1e-3, 1)
    ll = zeros(1)
    batched_log_likelihood_kernel!(ll, reshape(physical(p), :, 1), cfg1, data; model)
    h = [detector_strain(model, t, physical(p)) for t in templates]
    snr_opt = sqrt(sum(4df * sum(abs2.(hk) ./ d.psd) for (hk, d) in zip(h, data)))
    snr_mf = sum(4df * real(sum(conj.(d.strain) .* hk ./ d.psd)) for (hk, d) in zip(h, data)) / snr_opt
    md"""
    **ln L − ln L(noise) = $(round(ll[1] - lnL_noise; digits=2))** (at the truth ≈ $(round(info.network_matched_filter_snr^2 / 2; digits=1)) = SNR²/2);
    template optimal SNR $(round(snr_opt; digits=2)), matched-filter SNR $(round(snr_mf; digits=2)).
    """
end

# ╔═╡ 60f911b8-444f-4c5c-a475-64aabcbfdfb6
md"""
## Whitened data and template

Dividing by the noise amplitude ``\sqrt{S_n(f)/(4\Delta f)}`` puts every frequency on the same footing: the noise
then has unit variance per bin. The top panel shows the real part of the whitened data and template, the bottom
panel the residual. A good template makes the residual look like the noise. Change the chirp mass by a few
hundredths and watch the phases drift apart at high frequency.
"""

# ╔═╡ 1ffcf1cb-1ab2-4773-b030-1f245e4f076d
let k = det_index
    d = data[k]
    white = sqrt.(d.psd ./ (4df))
    sel = 20 .<= freqs .<= 250
    fig = Figure(size=(780, 480))
    ax1 = Axis(fig[1, 1]; ylabel="Re whitened", title=["H1", "L1"][k])
    lines!(ax1, freqs[sel], real.(d.strain[sel] ./ white[sel]); color=(:gray, 0.6), label="data")
    lines!(ax1, freqs[sel], real.(h[k][sel] ./ white[sel]); color=:crimson, label="template")
    axislegend(ax1; position=:rt)
    ax2 = Axis(fig[2, 1]; xlabel="frequency [Hz]", ylabel="Re residual")
    lines!(ax2, freqs[sel], real.((d.strain[sel] .- h[k][sel]) ./ white[sel]); color=:steelblue)
    linkxaxes!(ax1, ax2)
    fig
end

# ╔═╡ d5a8e4fa-be5a-4e76-ad9a-77c577ce9f4d
md"""
## The likelihood along one parameter

A batched call evaluates the likelihood along a slice through the current point. Choose the parameter. The red
line is the slider value, the dashed line the truth.

Slice through: $(@bind slice_param PlutoUI.Select(["mc" => "chirp mass", "q" => "mass ratio", "chi1" => "χ₁", "dL" => "distance", "t_c" => "time"]))
"""

# ╔═╡ 168509b2-6653-4356-8772-1800920e7602
let
    ranges = Dict("mc" => range(28.0, 32.0; length=201), "q" => range(0.3, 1.0; length=201),
                  "chi1" => range(-0.8, 0.8; length=201), "dL" => range(0.5, 3.0; length=201),
                  "t_c" => range(-0.01, 0.01; length=201))
    xs = ranges[slice_param]
    sym = Symbol(slice_param)
    P = reduce(hcat, [physical(merge(p, NamedTuple{(sym,)}((x,)))) for x in xs])
    cfgn = PEConfig{Float64}(length(freqs), length(xs), 1e-3, 1)
    lls = zeros(length(xs))
    batched_log_likelihood_kernel!(lls, P, cfgn, data; model)
    fig = Figure(size=(640, 320))
    ax = Axis(fig[1, 1]; xlabel=slice_param, ylabel="ln L − ln L(noise)")
    lines!(ax, xs, lls .- lnL_noise)
    vlines!(ax, [getfield(p, sym)]; color=:crimson)
    vlines!(ax, [getfield(truth_sampled, sym)]; color=:black, linestyle=:dash)
    fig
end

# ╔═╡ 78a0ed26-c598-4c9b-a572-928cccae1407
md"""
Things to try:

- **Chirp mass vs mass ratio.** Move ``q`` away from the truth: the peak in 𝓜 shifts, but stays almost as high.
  That is the mass ridge of the posterior.
- **Spin vs mass ratio.** Change χ₁ and compensate with q. The phase depends mainly on a combination, so the
  likelihood barely changes along it.
- **Distance vs inclination.** Increase d_L and decrease θ_JN together: the amplitude stays the same.
- **Time.** The likelihood oscillates in ``t_c`` with a period of about one cycle at the signal's dominant frequency.
  That is why the samplers use a time reference in the sensitive band.
"""

# ╔═╡ Cell order:
# ╟─e2a8ca1c-e237-4917-8779-80d8853137ea
# ╠═a612c777-25d0-40b5-bbcd-bc32232dfe5d
# ╠═520e21d9-8c11-4423-bb22-86fe45c37f0b
# ╟─384aeb9a-b597-423a-a6c5-a14fbbec919c
# ╠═1065d61c-cd1a-4b84-8573-dc4e060fc94b
# ╟─1b1ddb19-35c8-4e8b-8cff-b691decef6d0
# ╠═d996a29a-27c5-4882-8126-bc29342dbe44
# ╟─3ee4470e-3e5c-4572-a3f8-de0c8df351c2
# ╟─60f911b8-444f-4c5c-a475-64aabcbfdfb6
# ╟─1ffcf1cb-1ab2-4773-b030-1f245e4f076d
# ╟─d5a8e4fa-be5a-4e76-ad9a-77c577ce9f4d
# ╟─168509b2-6653-4356-8772-1800920e7602
# ╟─78a0ed26-c598-4c9b-a572-928cccae1407
