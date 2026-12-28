# ---------------------------------------------------------------------------------------------
# Adaptive tempered Sequential Monte Carlo with batched NUTS mutations (included inside NUTSCore).
#
# The population alternative to parallel tempering. Both anneal along the same path
#   pi_beta(theta) ∝ prior(theta) * L(theta)^beta,  beta: 0 -> 1,
# but where PT keeps one chain population per rung FOR THE WHOLE RUN (and only the beta = 1 rung
# produces samples), SMC moves ONE population of N particles up the ladder once:
#
#   1. draw N particles from the prior (beta = 0);
#   2. pick the next beta so the conditional ESS of the incremental weights L^(beta' - beta) is
#      `target_cess * N` (Zhou, Johansen & Aston 2016) -- the schedule adapts itself, with the same
#      thermodynamic-length geometry as the PT communication barrier (stages ~ sqrt(d/2) log(1/beta_0)
#      for a Gaussian);
#   3. accumulate log Z (the evidence comes for free), resample (systematic);
#   4. mutate every particle with NUTS (or, `moves = :rw`, a gradient-free random-walk Metropolis) at
#      the new beta, using a metric estimated from the weighted particle cloud (population adaptation
#      is exact: the kernel is fixed before the stage's draws, cf. Buchholz, Chopin & Jacob 2021),
#      until the particles have decorrelated;
#   5. at beta = 1, run `nfinal` further draws and keep them ALL (every particle is a chain started
#      in equilibrium, so there is no burn-in to discard).
#
# Everything is batched across particles exactly as `nuts_draw!` batches walkers, so the GPU/quorum
# machinery applies unchanged. `logp_and_grad!` must be the TEMPERED log-density
# `betas[w] * logL + logprior` reading the caller's `betas` vector by reference (e.g.
# `BatchedNUTS.gw_logp_and_grad(...; beta=betas)`), and `loglik!(ll, positions)` the untempered
# log-likelihood. `positions0` must be exact draws from the SAME prior the tempered density uses.
# ---------------------------------------------------------------------------------------------

function _logsumexp(x::AbstractVector{T}) where {T}
    m = maximum(x)
    isfinite(m) || return m
    s = zero(T)
    @inbounds for v in x
        s += exp(v - m)
    end
    return m + log(s)
end

# Normalized weights and ESS/N of log-weights `logw`.
function _normalized_weights(logw::AbstractVector{T}) where {T}
    W = exp.(logw .- _logsumexp(logw))
    return W, one(T) / (sum(abs2, W) * length(W))
end

# Largest beta' in (beta, 1] with ESS(exp((beta' - beta) * ll)) / N >= rho, by bisection.
function _next_beta(ll::AbstractVector{T}, beta::T, rho::T) where {T}
    ess(db) = _normalized_weights(db .* ll)[2]
    ess(one(T) - beta) >= rho && return one(T)
    lo, hi = zero(T), one(T) - beta
    for _ in 1:60
        mid = (lo + hi) / 2
        ess(mid) >= rho ? (lo = mid) : (hi = mid)
    end
    return beta + max(lo, eps(T) * 16)
end

# Systematic resampling: N indices drawn from the normalized weights W.
function _systematic_resample(rng::AbstractRNG, W::AbstractVector{T}) where {T}
    n = length(W)
    idx = Vector{Int}(undef, n)
    u = rand(rng, T) / n
    c = W[1]
    j = 1
    @inbounds for i in 1:n
        while u > c && j < n
            j += 1
            c += W[j]
        end
        idx[i] = j
        u += one(T) / n
    end
    return idx
end

# Systematic resampling of `m` indices from normalized weights W over a pool of any size.
function _systematic_resample_n(rng::AbstractRNG, W::AbstractVector{T}, m::Int) where {T}
    idx = Vector{Int}(undef, m)
    u = rand(rng, T) / m
    c = W[1]
    j = 1
    @inbounds for i in 1:m
        while u > c && j < length(W)
            j += 1
            c += W[j]
        end
        idx[i] = j
        u += one(T) / m
    end
    return idx
end

# Weighted covariance of the particle cloud -> metric for the next mutation. `mass_blocks` masks
# cross-block entries (see `NUTSConfig.mass_blocks`); `dense=false` keeps the diagonal only. Falls
# back to the diagonal, then to `fallback`, if the estimate is not positive definite.
function _smc_metric(positions::AbstractMatrix{T}, W::AbstractVector{T}, dense::Bool,
                     mass_blocks, fallback) where {T}
    nparams = size(positions, 1)
    mu = positions * W
    X = positions .- mu
    S = (X .* reshape(W, 1, :)) * X'
    S ./= max(one(T) - sum(abs2, W), eps(T))            # unbiased weighted covariance
    d = diag_of(S)
    ok = all(v -> isfinite(v) && v > 0, d)
    ok || return fallback
    if dense
        A = Matrix{T}(Symmetric(_block_mask(S, mass_blocks)))
        for i in 1:nparams
            A[i, i] *= one(T) + T(1e-6)
        end
        isposdef(Symmetric(A)) && return DenseMetric(A)
    end
    return DenseMetric(Matrix{T}(Diagonal(d)))
end

diag_of(S::AbstractMatrix) = [S[i, i] for i in 1:size(S, 1)]

# `hessian_metric = k`: the stage metric with the local curvature folded in. Hbar = the negative Hessian of the tempered
# log target averaged over up to k distinct top-logL particles (central differences of `lpg!`, steps 1e-3 population
# sds, all columns in ONE batched call). In coordinates whitened by the population metric Sigma = L L', A = L' Hbar L =
# V diag(lambda) V'; Minv = L V diag(1 / max(lambda, 1)) V' L': directions the target pins far more tightly than the
# population spread (lambda >> 1) get the local width, all others keep Sigma exactly (a Gaussian, whose tempered
# population already has the target's shape, gets lambda ~ 1: Sigma unchanged). For SEOBNRv5PHM the inspiral
# phase-coherence direction (mc, chi1z, q, phase) has lambda ~ 1e4 (next 1e2) and caps every step without it. A fixed
# metric per stage: moves stay exact. Returns (metric, gradient columns used).
function _hessian_metric(metric::DenseMetric{T}, positions::AbstractMatrix{T}, ll::AbstractVector{T}, lpg!, k::Int,
                         dense::Bool; select::Symbol=:top) where {T}
    nparams, n = size(positions)
    k = min(k, n ÷ (2nparams))
    k >= 1 || return metric, 0
    order = sortperm(ll; rev=true)
    # select = :spread: ranks evenly spaced over the (equally weighted, resampled)
    # population instead of the top-k logL -- on the 55-D sampled-cal XPHM target the top-8 Hessian fixes the phase ridge
    # only near the peak (stable NUTS step 0.04-0.10); a population-spread average allows ~0.3 (scripts/metric_diag)
    select === :top || select === :spread || throw(ArgumentError("hessian select: :top or :spread, got :$select"))
    if select === :spread
        stride = max(1, n ÷ k)
        order = order[reduce(vcat, [collect(j:stride:n) for j in 1:stride])]
    end
    tops = Int[]
    for w in order                                  # distinct positions (resampling duplicates particles)
        isfinite(ll[w]) || continue
        any(j -> view(positions, :, j) == view(positions, :, w), tops) || push!(tops, w)
        length(tops) == k && break
    end
    isempty(tops) && return metric, 0
    h = T(1e-3) .* sqrt.(diag_of(metric.Minv))
    P = repeat(positions[:, tops[1]], 1, n)
    for (j, w) in enumerate(tops), r in 1:nparams
        c = (j - 1) * 2nparams + 2r - 1
        @views P[:, c] .= positions[:, w]; P[r, c] += h[r]
        @views P[:, c+1] .= positions[:, w]; P[r, c+1] -= h[r]
    end
    G = similar(P); lp = Vector{T}(undef, n)
    # only the difference columns are read: the mask lets a compacting closure (the SEOBNR binned tiers) run them
    # on a narrower device
    used = falses(n); used[1:2nparams*length(tops)] .= true
    lpg!(G, lp, P, used)
    H = zeros(T, nparams, nparams); m = 0
    for j in eachindex(tops)
        cols = (j - 1) * 2nparams .+ (1:2nparams)
        (all(isfinite, view(lp, cols)) && all(isfinite, view(G, :, cols))) || continue
        for r in 1:nparams
            c = (j - 1) * 2nparams + 2r - 1
            @views H[:, r] .-= (G[:, c] .- G[:, c+1]) ./ (2h[r])
        end
        m += 1
    end
    m == 0 && return metric, n
    H ./= m
    L = metric.L
    E = eigen(Symmetric(L' * ((H .+ H') ./ 2) * L))
    B = L * E.vectors
    A = B * Diagonal(one(T) ./ max.(E.values, one(T))) * B'
    A = Matrix{T}(Symmetric((A .+ A') ./ 2))
    dense || (A = Matrix{T}(Diagonal(diag_of(A))))
    isposdef(Symmetric(A)) || return metric, n
    return DenseMetric(A), n
end

# `metric_core` (a fraction c): the weights the metric is estimated with -- W restricted to the ceil(c n) particles with
# the highest log-likelihood, renormalized. While the population is still handing over to a narrow signal mode, a few
# prior-like stragglers set the population covariance (e.g. a time row ~100x wider than the mode), which forces tiny
# whitened steps on every particle; any fixed positive-definite metric keeps the moves exact. `nothing`: W itself.
function _metric_weights(W::AbstractVector{T}, ll::AbstractVector{T}, core) where {T}
    core === nothing && return W
    n = length(W)
    keep = partialsortperm(ll, 1:clamp(ceil(Int, core * n), 2, n); rev=true)
    Wm = zeros(T, n)
    Wm[keep] .= W[keep]
    s = sum(Wm)
    return s > 0 ? Wm ./ s : W
end

# (min over rows of RMS_particles(after - before) / population sd, argmin row). A fully decorrelated
# move of a stationary chain has RMS sqrt(2) sd; 1 sd means a lag-one correlation of about 0.5.
function _slowest_row_move(before::AbstractMatrix{T}, after::AbstractMatrix{T}, metric::DenseMetric{T}) where {T}
    nparams, n = size(before)
    best, arg = T(Inf), 0
    for r in 1:nparams
        m = zero(T)
        for w in 1:n
            m += abs2(after[r, w] - before[r, w])
        end
        v = sqrt(m / n) / sqrt(metric.Minv[r, r])
        v < best && ((best, arg) = (v, r))
    end
    return best, arg
end

# Robust variant: (min over rows of sqrt(2) median_w |after - before| / median_w |before_w - before_pi(w)|, argmin row),
# pi a fixed random pairing of the particles. The denominator is the typical displacement of a FULLY decorrelated move
# for any row shape (flat, skewed, bimodal), so the statistic is sqrt(2) for independent draws and 1 at lag-one
# correlation 0.5 for a Gaussian -- the RMS rule's calibration -- but neither a few particles jumping between modes
# (which dominate an RMS) nor a minor mode (which inflates the sd) decides the stage length: both made the RMS rule
# stop after 5 or after 20 draws on the same problem. (A MAD denominator would saturate below 1 for flat rows.)
function _slowest_row_move_median(before::AbstractMatrix{T}, after::AbstractMatrix{T}, metric::DenseMetric{T}) where {T}
    nparams, n = size(before)
    perm = randperm(Xoshiro(0x5eed), n)          # fixed pairing, independent of the sampler's RNG stream
    best, arg = T(Inf), 0
    d = Vector{T}(undef, n)
    for r in 1:nparams
        for w in 1:n
            d[w] = abs(after[r, w] - before[r, w])
        end
        md = median!(d)
        for w in 1:n
            d[w] = abs(before[r, w] - before[r, perm[w]])
        end
        ref = median!(d)
        # More than half the pairs identical (heavy duplication): the Gaussian value from the population sd.
        ref > 0 || (ref = T(0.9539) * sqrt(metric.Minv[r, r]))
        v = sqrt(T(2)) * md / ref
        v < best && ((best, arg) = (v, r))
    end
    return best, arg
end

_slowest_move(stat::Symbol, before, after, metric) =
    stat === :median ? _slowest_row_move_median(before, after, metric) :
    stat === :rms ? _slowest_row_move(before, after, metric) :
    throw(ArgumentError("move_stat must be :median or :rms, got :$stat"))

# A reference's log densities without gradients: its `logq!(lq, pos)` / `logprior!(lp, pos)` fields if it has them, else the
# gradient versions with a scratch gradient. `logq!` remembers its last call and evaluates only the columns that changed:
# a gradient-free move needs q0 at every proposal twice, in the base density and in `llk!`, and between the two only the
# columns outside the support are replaced (by the current state). With a 400-kernel KDE on the host this was half the
# wall time of a GPU run (GW200115 XPHM: 1472 s a stage, 597 s of it on the GPU).
function _reference_values(reference, ::Type{T}) where {T}
    plain(val, vg) = hasproperty(reference, val) ? getproperty(reference, val) :
                     (l, pos) -> (getproperty(reference, vg)(l, Matrix{T}(undef, size(pos)), pos); l)
    return (; logq! = _remember_last(plain(:logq!, :logq_and_grad!), T), logprior! = plain(:logprior!, :logprior_and_grad!))
end
function _remember_last(f!, ::Type{T}) where {T}
    X = Ref(Matrix{T}(undef, 0, 0)); L = Ref(T[])
    return function (l, pos)
        n = size(pos, 2)
        if size(X[]) == size(pos)
            x = X[]
            new = findall(w -> any(r -> !(x[r, w] == pos[r, w]), axes(pos, 1)), 1:n)      # (NaN: evaluated again)
        else
            new = collect(1:n)
        end
        if length(new) == n
            f!(l, pos)
            X[] = Matrix{T}(pos); L[] = Vector{T}(l)
        else
            if !isempty(new)
                sub = Matrix{T}(pos[:, new]); ls = Vector{T}(undef, length(new))
                f!(ls, sub)
                X[][:, new] .= sub; L[][new] .= ls
            end
            copyto!(l, L[])
        end
        return l
    end
end

# The geometric path from a normalized reference q0 instead of the prior: pi_beta ∝ q0^(1-beta) (prior L)^beta.
# The weights use the log-ratio r = logL + logprior - logq0 in place of logL (`llk!`), and the mutation target adds
# (1-beta)(logq0 - logprior) to the caller's `beta logL + logprior` (`lpg!`, beta read from `beta_ref`).
# `dens`: `_reference_values(reference, T)`, shared with the moves' base density.
function _smc_reference_path(reference, dens, base_lpg!, base_ll!, beta_ref::Ref{T}, nparams, n) where {T}
    lp_buf = Vector{T}(undef, n); lq_buf = Vector{T}(undef, n)
    gp_buf = Matrix{T}(undef, nparams, n); gq_buf = Matrix{T}(undef, nparams, n)
    lpg! = function (grad, logp, pos, mask)
        # The reference terms do not depend on the target: computed on another task while `base_lpg!` runs (a
        # device likelihood leaves the host idle; with thousands of particles they cost ~0.1 s per call).
        ref_task = Threads.@spawn begin
            reference.logprior_and_grad!(lp_buf, gp_buf, pos)
            reference.logq_and_grad!(lq_buf, gq_buf, pos)
        end
        base_lpg!(grad, logp, pos, mask)
        fetch(ref_task)
        c = one(T) - beta_ref[]
        logp .+= c .* (lq_buf .- lp_buf)
        grad .+= c .* (gq_buf .- gp_buf)
        return nothing
    end
    llk! = function (ll, pos)
        base_ll!(ll, pos)
        dens.logprior!(lp_buf, pos)
        dens.logq!(lq_buf, pos)
        ll .+= lp_buf .- lq_buf
        return ll
    end
    return lpg!, llk!
end

# `de_tries` differential-evolution Metropolis steps (see `smc_sample`'s `de_tries`) on all particles; `logp` holds the
# tempered log density beta * loglik + logprior of the current states and stays exact. Proposals outside the prior
# support are not evaluated (their column is the current state in the one batched `llk!` call, a fixed batch shape).
function _de_steps!(positions, logp, start, metric, betas, xp, z, llp, lbp, llk!, logprior!, bounds, ntries, de_jump,
                    acc, cnt, rng)
    T = eltype(positions)
    nparams, n = size(positions)
    g0 = T(2.38) / sqrt(T(2 * nparams))
    for _ in 1:ntries
        randn!(rng, z)
        mul!(xp, LowerTriangular(metric.L), z)
        @inbounds for w in 1:n
            a = rand(rng, 1:n); b = rand(rng, 1:n-1); b += b >= a
            g = rand(rng, T) < de_jump ? one(T) : g0 * (T(0.8) + T(0.4) * rand(rng, T))
            for r in 1:nparams
                dd = start[r, a] - start[r, b]
                per = bounds !== nothing && bounds.periodic[r]
                per && (dd -= (bounds.hi[r] - bounds.lo[r]) * round(dd / (bounds.hi[r] - bounds.lo[r])))
                x = positions[r, w] + g * dd + T(0.01) * g * xp[r, w]
                per && (x = bounds.lo[r] + mod(x - bounds.lo[r], bounds.hi[r] - bounds.lo[r]))
                xp[r, w] = x
            end
        end
        logprior!(lbp, xp)
        @inbounds for w in 1:n
            isfinite(lbp[w]) || (@views xp[:, w] .= positions[:, w])
        end
        llk!(llp, xp)
        @inbounds for w in 1:n
            (isfinite(lbp[w]) && isfinite(llp[w])) || continue
            lpn = betas[w] * llp[w] + lbp[w]
            if !isfinite(logp[w]) || log(rand(rng, T)) < lpn - logp[w]
                @views positions[:, w] .= xp[:, w]
                logp[w] = lpn
                acc[] += 1
            end
        end
        cnt[] += n
    end
    return nothing
end

# The population on the jump `rows` as standardized features (one column per particle): a periodic row of `bounds` as
# (cos, sin) of its period, every feature centred and scaled to unit sd.
function _mode_jump_features(X::AbstractMatrix{T}, rows, bounds) where {T}
    n = size(X, 2)
    per(r) = bounds !== nothing && bounds.periodic[r]
    nf = sum(r -> per(r) ? 2 : 1, rows)
    F = Matrix{T}(undef, nf, n)
    i = 0
    for r in rows
        if per(r)
            P = bounds.hi[r] - bounds.lo[r]
            @inbounds for w in 1:n
                F[i+1, w], F[i+2, w] = cos(2pi * X[r, w] / P), sin(2pi * X[r, w] / P)
            end
            i += 2
        else
            @views F[i+1, :] .= X[r, :]
            i += 1
        end
    end
    for f in 1:nf
        m = sum(view(F, f, :)) / n
        s = sqrt(sum(x -> abs2(x - m), view(F, f, :)) / (n - 1))
        @views F[f, :] .= (F[f, :] .- m) ./ (s + T(1e-12))
    end
    return F
end

# mean(X[:, a]) - mean(X[:, b]) on the jump `rows` (circular means, shortest signed difference, on periodic rows of
# `bounds`), zero off `rows`
function _mode_jump_diff(X::AbstractMatrix{T}, a, b, rows, bounds) where {T}
    d = zeros(T, size(X, 1))
    for r in rows
        if bounds !== nothing && bounds.periodic[r]
            P = bounds.hi[r] - bounds.lo[r]
            ang(ix) = (c = zero(T); s = zero(T); @inbounds(for w in ix; c += cos(2pi * X[r, w] / P); s += sin(2pi * X[r, w] / P); end);
                       atan(s, c) * P / 2pi)
            d[r] = mod(ang(a) - ang(b) + P / 2, P) - P / 2
        else
            sa = zero(T); sb = zero(T)
            @inbounds for w in a; sa += X[r, w]; end
            @inbounds for w in b; sb += X[r, w]; end
            d[r] = sa / length(a) - sb / length(b)
        end
    end
    return d
end

# Tail-targeted jump vectors (`mode_jump_learn = :tails`). A minor mode that hangs off the bulk along a
# physical direction (the GW150914 XPHM low-Mc / anti-aligned corner: a TAIL of the chi_eff / Mc distribution, not a
# k-means cell) is reached by the vector from the rest of the population to its tail along that quantity: for every
# tail quantity q (a function `q(X) -> Vector` of the population matrix, one value per particle) and every fraction p
# in `fracs`, the lower and the upper p-tail of q's finite values (>= `min_count` particles, rest >= `min_count`) give
# mean(tail) - mean(rest) on the jump `rows` (`_mode_jump_diff`), appended to `deltas`. `npcs` adds the leading
# principal components of the standardized jump-row features (`_mode_jump_features`) as quantities. On the s62 stage
# dumps the lowest-2% chi_eff vector had cos 0.91-0.97 with the release corner-minus-bulk oracle from beta 0.07 on.
# Returns (vectors added, quantities used).
function _mode_jump_tails!(deltas::Vector{Vector{T}}, X::AbstractMatrix{T}, rows, bounds, quantities, fracs,
                           min_count::Int, npcs::Int) where {T}
    n = size(X, 2)
    vals = Vector{Vector{T}}()
    for q in quantities
        v = q(X)
        length(v) == n || throw(ArgumentError("mode-jump tail quantity returned $(length(v)) values for $n particles"))
        push!(vals, Vector{T}(v))
    end
    if npcs > 0
        F = _mode_jump_features(X, rows, bounds)
        E = eigen(Symmetric(F * F' ./ (n - 1)))
        for j in 1:min(npcs, size(F, 1))
            push!(vals, vec(E.vectors[:, end+1-j]' * F))
        end
    end
    added = 0
    for v in vals
        fin = findall(isfinite, v)
        nf = length(fin)
        o = fin[sortperm(v[fin])]
        for p in fracs
            m = round(Int, p * nf)
            (m >= min_count && nf - m >= min_count) || continue
            lo = o[1:m]; hi = o[nf-m+1:nf]
            push!(deltas, _mode_jump_diff(X, lo, setdiff(fin, lo), rows, bounds))
            push!(deltas, _mode_jump_diff(X, hi, setdiff(fin, hi), rows, bounds))
            added += 2
        end
    end
    return added, length(vals)
end

# Mode jumps (`smc_sample`'s `mode_jumps`; a mode-jumping proposal, Tjelmeland & Hegstad 2001, with the jump
# vectors learned from the population like differential evolution's mode hops). After a stage, k-means (k-means++, 20
# Lloyd iterations) clusters the population on the jump `rows`, standardized, periodic rows embedded as (cos, sin) of
# their period; the mean difference (circular on periodic rows, zero off `rows`) of every pair of cells holding
# >= max(10, min_cell n) particles is appended to `deltas`. Vectors are never dropped: a minor mode that is a populated
# cell early on (the GW150914 XPHM low-Mc / anti-aligned corner holds 5-14% of the particles at beta ~0.1) keeps its
# vector after tempering has drained it. Returns (vectors added, populated cells).
function _mode_jump_learn!(deltas::Vector{Vector{T}}, X::AbstractMatrix{T}, rows, bounds, k::Int, min_cell,
                           rng::AbstractRNG) where {T}
    nparams, n = size(X)
    per(r) = bounds !== nothing && bounds.periodic[r]
    F = _mode_jump_features(X, rows, bounds)
    nf = size(F, 1)
    k = min(k, n)
    d2(w, C, c) = (s = zero(T); @inbounds(for f in 1:nf; s += abs2(F[f, w] - C[f, c]); end); s)
    C = Matrix{T}(undef, nf, k)
    C[:, 1] .= view(F, :, rand(rng, 1:n))
    dmin = fill(T(Inf), n)
    for c in 2:k                                  # k-means++ seeding
        for w in 1:n
            dmin[w] = min(dmin[w], d2(w, C, c - 1))
        end
        u = rand(rng, T) * sum(dmin); acc = zero(T); j = n
        for w in 1:n
            acc += dmin[w]
            acc >= u && (j = w; break)
        end
        C[:, c] .= view(F, :, j)
    end
    a = ones(Int, n); cnt = zeros(Int, k)
    for _ in 1:20                                 # Lloyd
        for w in 1:n
            best = T(Inf)
            for c in 1:k
                v = d2(w, C, c)
                v < best && (best = v; a[w] = c)
            end
        end
        fill!(cnt, 0)
        S = zeros(T, nf, k)
        for w in 1:n
            cnt[a[w]] += 1
            @views S[:, a[w]] .+= F[:, w]
        end
        for c in 1:k
            cnt[c] > 0 && (@views C[:, c] .= S[:, c] ./ cnt[c])
        end
    end
    big = [c for c in 1:k if cnt[c] >= max(10, min_cell * n)]
    # per-cell means on the original rows (circular means on periodic rows)
    mu = zeros(T, nparams, k); ms = zeros(T, nparams, k)
    for w in 1:n, r in rows
        if per(r)
            P = bounds.hi[r] - bounds.lo[r]
            mu[r, a[w]] += cos(2pi * X[r, w] / P); ms[r, a[w]] += sin(2pi * X[r, w] / P)
        else
            mu[r, a[w]] += X[r, w]
        end
    end
    added = 0
    for i in big, j in big
        i < j || continue
        d = zeros(T, nparams)
        for r in rows
            if per(r)
                P = bounds.hi[r] - bounds.lo[r]
                ci, cj = atan(ms[r, i], mu[r, i]) * P / 2pi, atan(ms[r, j], mu[r, j]) * P / 2pi
                d[r] = mod(ci - cj + P / 2, P) - P / 2
            else
                d[r] = mu[r, i] / cnt[i] - mu[r, j] / cnt[j]
            end
        end
        push!(deltas, d)
        added += 1
    end
    return added, length(big)
end

# `ntries` mode-jump MH steps for every particle: x' = x + s delta on the jump rows (periodic rows wrapped), delta uniform
# over `deltas` (fixed during the stage), |s| ~ U(smin, smax) with a random sign -- symmetric with a unit Jacobian (the
# set is used with both signs), so plain MH on base + beta llk. `cur`, `ll`, `lb` hold the current states' target
# density, log-likelihood and base density and are updated on acceptance (`moved[w]` set). The tries are evaluated
# speculatively in rounds of up to `batch` per particle from its current state, column (t - 1) n + w = its t-th try of
# the round, in one `llk!` call of `batch n` columns; they are applied in order, and after an acceptance the particle's
# remaining tries of the round are discarded (their proposals assumed the old state; the next round redraws them from
# the new one). That is the same chain as `ntries` sequential steps; `batch = 1` IS the sequential evaluation. Columns
# without a try (or outside the base density's support) hold the current state; a round with nothing to evaluate makes
# no `llk!` call. Returns the number of evaluated columns.
function _mode_jump_tries!(positions::AbstractMatrix{T}, cur, ll, lb, moved, beta, deltas, rows, bounds, ntries::Int,
                           smin, smax, batch::Int, llk!, base!, buf, acc, cnt, rng::AbstractRNG;
                           disp=nothing, d2=nothing) where {T}
    isempty(deltas) && return 0
    n = size(positions, 2)
    Xb, lbb, llb, live = buf
    left = fill(ntries, n)
    ncols = 0
    while any(>(0), left)
        @inbounds for w in 1:n, t in 1:batch
            j = (t - 1) * n + w
            @views Xb[:, j] .= positions[:, w]
            live[j] = t <= left[w]
            live[j] || continue
            d = deltas[rand(rng, 1:length(deltas))]
            s = (smin + (smax - smin) * rand(rng, T)) * (rand(rng, Bool) ? one(T) : -one(T))
            for r in rows
                x = positions[r, w] + s * d[r]
                if bounds !== nothing && bounds.periodic[r]
                    x = bounds.lo[r] + mod(x - bounds.lo[r], bounds.hi[r] - bounds.lo[r])
                end
                Xb[r, j] = x
            end
        end
        base!(lbb, Xb)
        any_live = false
        @inbounds for j in eachindex(live)
            if live[j] && !isfinite(lbb[j])
                live[j] = false                   # outside the support: a rejected try, not evaluated
                @views Xb[:, j] .= positions[:, mod1(j, n)]
            end
            any_live |= live[j]
        end
        if any_live
            llk!(llb, Xb)
            ncols += length(llb)
        end
        @inbounds for w in 1:n
            for t in 1:min(batch, left[w])
                j = (t - 1) * n + w
                left[w] -= 1; cnt[] += 1
                (live[j] && isfinite(llb[j])) || continue
                lpn = lbb[j] + beta * llb[j]
                if !isfinite(cur[w]) || log(rand(rng, T)) < lpn - cur[w]
                    disp === nothing || (d2[] += _disp2(disp, positions, w, view(Xb, :, j)))
                    @views positions[:, w] .= Xb[:, j]
                    cur[w] = lpn; ll[w] = llb[j]; lb[w] = lbb[j]; moved[w] = true
                    acc[] += 1
                    break
                end
            end
        end
    end
    return ncols
end

# Does any in-support column of the proposal `xp` differ from the current state? (No: an `rw_moves` proposal is a no-op
# and its likelihood call is skipped.)
function _any_moved(xp::AbstractMatrix, positions::AbstractMatrix, lb::AbstractVector)
    @inbounds for w in axes(xp, 2)
        isfinite(lb[w]) && any(r -> xp[r, w] != positions[r, w], axes(xp, 1)) && return true
    end
    return false
end

# Per-walker diagnostics for `rw_moves` (observation only, the chain is unchanged): a move type that defines
# `_wants_record(m) = true` gets `_move_record!(m, moved, acc)` after each application, `moved[w]` = walker w had a real
# proposal, `acc[w]` = it was accepted (the walker now sits at the proposal).
_wants_record(move) = false
_move_record!(move, moved, acc) = nothing
_moved_mask(xp, positions, lb) = [isfinite(lb[w]) && any(r -> xp[r, w] != positions[r, w], axes(xp, 1)) for w in axes(xp, 2)]
_record_move!(move, moved, xp, positions) =
    _move_record!(move, moved, [moved[w] && all(r -> positions[r, w] == xp[r, w], axes(xp, 1)) for w in axes(xp, 2)])

# The online proposal for a stage at beta from the previous stage's mutation states (`pool`, sampled at beta - dbeta):
# thinned at random to `pool_max` (diverse, unlike the freshly resampled particles), with normalized importance
# weights exp(dbeta * ll) toward the new tempered target (uniform if a log-likelihood is unknown), passed as
# `online_proposal(states, weights)`. Returns the new proposal or `nothing` (keep the previous one).
function _online_build(online_proposal, pool, pool_ll, dbeta, pool_max, rng)
    T = eltype(pool_ll)
    sel = length(pool) <= pool_max ? collect(1:length(pool)) : randperm(rng, length(pool))[1:pool_max]
    lw = [dbeta * pool_ll[i] for i in sel]
    if any(isnan, lw) || !any(isfinite, lw)
        W = ones(T, length(sel))
    else
        m = maximum(filter(isfinite, lw))
        W = [isfinite(x) ? exp(x - m) : zero(T) for x in lw]
    end
    W ./= sum(W)
    return online_proposal(reduce(hcat, pool[sel]), W)
end

# `latent_nuts` (NeuTra, Hoffman et al. 2019): the stage target pulled back through the stage's flow proposal x = T(z)
# (`proposal.from_latent(Z) -> (X, ldj, pull)`, `pull(GX)` = J' GX + d ldj/dz), log pi~(z) = log pi(T(z)) + ldj(z).
# T is a fixed bijection during the stage, so an exact kernel on z is an exact kernel on x. Where the flow has learned
# the posterior, pi~ is close to N(0, I): the thin, curved directions that cap the x-space step size are straightened.
function _latent_lpg(lpg!, proposal, nparams::Int, n::Int, ::Type{T}) where {T}
    gx = Matrix{T}(undef, nparams, n); lpx = Vector{T}(undef, n)
    return function (gz, lpz, Z, mask)
        X, ld, pull = proposal.from_latent(Z)
        lpg!(gx, lpx, Matrix{T}(X), mask)
        gz .= pull(gx)
        @inbounds for w in eachindex(lpz)
            lpz[w] = isfinite(lpx[w]) && isfinite(ld[w]) ? lpx[w] + ld[w] : T(-Inf)
        end
        return nothing
    end
end

# `spin_latent`: a smooth bijection of each spin ball |y| <= R onto R^3 for the NUTS kernel only,
# y = R tanh(|u|) u / |u| (u = atanh(|y| / R) y / |y|). The kernel targets pi(x(u)) |det dx/du| -- exact, like the flow
# latent kernel (`_latent_lpg`), with the same `(X, ldj, pull)` interface. Why: reflecting at the sphere
# (`NUTSBounds.balls`) is exact but its leapfrog energy error is FIRST order in eps at each collision
# (dH ~ eps (s - 1/2) g . (v - v'), s the hit fraction, g the force) where the leapfrog's is second order; with a
# population piled against |y| = 1 under an outward force (the 15-D XPHM stage at beta 0.055) the shared step halves
# and the trees run to depth ~7 (17x the gradients of the -Inf wall, whose divergences cut the trees short). In u the
# wall is gone: ldj = 3 log R + 2 log(tanh s / s) + log sech^2 s (s = |u|) decays like -2 s and the likelihood force
# is damped by dy/ds = R sech^2 s, so the target is smooth with exponential tails.
function _spin_latent_map(balls, ::Type{T}) where {T}
    to = function (X)
        U = Matrix{T}(X)
        @inbounds for w in axes(U, 2), (i, j, k, R) in balls
            y1, y2, y3 = X[i, w] / R, X[j, w] / R, X[k, w] / R
            r = sqrt(y1^2 + y2^2 + y3^2)
            f = r < T(1e-8) ? one(T) : atanh(min(r, one(T) - eps(T))) / r
            U[i, w] = f * y1; U[j, w] = f * y2; U[k, w] = f * y3
        end
        return U
    end
    from = function (U)
        X = Matrix{T}(U)
        n = size(U, 2)
        ld = zeros(T, n)
        @inbounds for w in 1:n, (i, j, k, R) in balls
            s = sqrt(U[i, w]^2 + U[j, w]^2 + U[k, w]^2)
            ts = s < T(1e-6) ? one(T) - s^2 / 3 : min(tanh(s), one(T) - 4 * eps(T)) / s
            # (the cap keeps |y| < R after rounding where tanh rounds to 1, s > ~19: prior mass ~ e^-38 there)
            lsech2 = -2 * (s + log1p(exp(-2s)) - log(T(2)))
            X[i, w] = R * ts * U[i, w]; X[j, w] = R * ts * U[j, w]; X[k, w] = R * ts * U[k, w]
            ld[w] += 3 * log(R) + 2 * log(ts) + lsech2
        end
        pull = function (GX)
            GU = Matrix{T}(GX)
            @inbounds for w in 1:n, (i, j, k, R) in balls
                u1, u2, u3 = U[i, w], U[j, w], U[k, w]
                s = sqrt(u1^2 + u2^2 + u3^2)
                g1, g2, g3 = GX[i, w], GX[j, w], GX[k, w]
                if s < T(1e-6)
                    a = R * (one(T) - s^2 / 3)              # J ~ R (1 - s^2/3) I; d ldj / du = -10/3 u
                    GU[i, w] = a * g1 - T(10) / 3 * u1; GU[j, w] = a * g2 - T(10) / 3 * u2; GU[k, w] = a * g3 - T(10) / 3 * u3
                else
                    t = tanh(s); sech2 = one(T) - t^2
                    a = R * t / s; b = R * sech2 - a          # J = a I + b uhat uhat'
                    dld = 4 / sinh(2s) - 2 / s - 2t           # d ldj / ds
                    proj = (u1 * g1 + u2 * g2 + u3 * g3) / s
                    c = b * proj / s + dld / s
                    GU[i, w] = a * g1 + c * u1; GU[j, w] = a * g2 + c * u2; GU[k, w] = a * g3 + c * u3
                end
            end
            return GU
        end
        return X, ld, pull
    end
    return (; to_latent=to, from_latent=from)
end

# `cfg` without support bounds (the latent space is unbounded; the flow maps it into the prior box)
_unbounded(cfg::NUTSConfig{T}) where {T} =
    NUTSConfig{T}((f === :bounds ? nothing : getfield(cfg, f) for f in fieldnames(NUTSConfig))...)
# `cfg` with another tree-depth cap (`final_max_treedepth`)
_with_max_treedepth(cfg::NUTSConfig{T}, d::Int) where {T} =
    NUTSConfig{T}((f === :max_treedepth ? d : getfield(cfg, f) for f in fieldnames(NUTSConfig))...)

# One MALA draw (`local_kernel = :mala`, flowMC's local sampler): `nsteps` preconditioned Metropolis-adjusted Langevin
# steps x' = x + (h^2/2) Minv g(x) + h L xi (Minv = L L', h = `step[w]`, drawn independently of the state), each an exact
# MH step with the proposal-density ratio. One gradient call per step plus one for the starting state; the support
# is enforced by rejection (`lpg!` returns -Inf outside it). Returns (; accept_stat, n_leapfrog) like `nuts_draw!`.
function mala_draw!(positions::AbstractMatrix{T}, logp::AbstractVector{T}, step::AbstractVector{T}, lpg!,
                    metric::DenseMetric{T}, nsteps::Int, rng::AbstractRNG) where {T}
    d, n = size(positions)
    g = similar(positions); gp = similar(positions); lpp = similar(logp)
    lpg!(g, logp, positions, trues(n))
    Lt = LowerTriangular(metric.L)
    acc = zeros(T, n)
    xp = similar(positions)
    for _ in 1:nsteps
        xi = randn(rng, T, d, n)
        mg = metric.Minv * g
        xp .= positions .+ (step' .^ 2 ./ 2) .* mg .+ (Lt * xi) .* step'
        lpg!(gp, lpp, xp, trues(n))
        # reverse-move residual x - x' - (h^2/2) Minv g(x'), whitened: L^-1 r / h
        Rw = Lt \ (positions .- xp .- (step' .^ 2 ./ 2) .* (metric.Minv * gp))
        @inbounds for w in 1:n
            if !isfinite(lpp[w])
                continue
            elseif !isfinite(logp[w])
                a = one(T)
            else
                la = lpp[w] - logp[w] + T(0.5) * sum(abs2, view(xi, :, w)) - T(0.5) * sum(abs2, view(Rw, :, w)) / step[w]^2
                a = isfinite(la) ? min(one(T), exp(la)) : zero(T)
            end
            acc[w] += a
            if rand(rng, T) < a
                @views positions[:, w] .= xp[:, w]
                @views g[:, w] .= gp[:, w]
                logp[w] = lpp[w]
            end
        end
    end
    return (; accept_stat=acc ./ nsteps, n_leapfrog=fill(nsteps + 1, n))
end

# ---------------------------------------------------------------------------------------------------------------------
# Delayed acceptance (`smc_sample`'s `da_llk`; Christen & Fox 2005, J. Comput. Graph. Stat. 14:795-810).
# A proposal y from x is first screened with a cheap surrogate log-likelihood s (stage 1):
#     a1 = min(1, pi~(y) q(y, x) / (pi~(x) q(x, y))),      pi~ = base * exp(beta s);
# only stage-1 survivors pay the full log-likelihood, and stage 2 corrects exactly:
#     a2 = min(1, pi(y) pi~(x) / (pi(x) pi~(y))) = min(1, exp(beta [(llk(y) - llk(x)) - (s(y) - s(x))])),
# so the composite kernel a1 a2 q is pi-reversible for ANY surrogate s (its quality only sets a2). s must be a fixed
# function of the point: where the cheap closure fails (non-finite) s is the full log-likelihood there (that point's
# stage 1 is then decided after its full evaluation, same uniforms), and s(x) of the current state is cached and
# refreshed whenever x changes. Used for the learned mode jumps (symmetric q) and the online-proposal independence
# tries (q(x, y) = q(y)) of the RW stages and the RW recorded phase.
#
# Scheduling (`_da_tries!`): every particle runs its own sequence of `njump` jump tries then `nind` independence tries.
# A round draws the next try of every particle that is not waiting for a full evaluation, evaluates the surrogate on
# them (one cheap call, N wide), and parks stage-1 survivors; once `batch` survivors are parked, or no particle can
# progress, the parked columns get ONE full call (`full!`, any width: survivors only) and their stage-2 decisions are
# applied. A particle's chain is the same sequence of DA steps whatever the interleaving (each uses fresh uniforms and
# the proposal set / surrogate / beta are fixed during the stage), so this is exact.
# ---------------------------------------------------------------------------------------------------------------------
mutable struct _DAStats
    cheap_calls::Int; cheap_cols::Int     # surrogate calls; live (proposal) columns in them
    full_calls::Int; full_cols::Int       # survivor full calls; their columns
    tries_j::Int; pass_j::Int; acc_j::Int # jump tries, stage-1 survivors, accepted
    tries_i::Int; pass_i::Int; acc_i::Int # independence tries, ...
    cross_j::Int; cross_i::Int            # accepted moves that changed the tail label (`label`)
    tries_m::Int; pass_m::Int; acc_m::Int # local moves (`da_rw`: the RW step and `rw_moves`)
    cheap_cols_j::Int; cheap_cols_i::Int  # `_da_tries!`'s surrogate columns per kind (jumps, independence)
    full_cols_j::Int; full_cols_i::Int    # ... and its survivor columns per kind
end
_DAStats() = _DAStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
_da_nt(s::_DAStats) = NamedTuple{fieldnames(_DAStats)}(Tuple(getfield(s, f) for f in fieldnames(_DAStats)))

"""
    SMCStopped(stage, beta, draw, stored)

Thrown by `smc_sample` after it handed its state to `checkpoint` because `control` returned `:stop`: not a failure, the run
continues from that state (`resume`).
"""
struct SMCStopped <: Exception
    stage::Int
    beta::Float64
    draw::Int
    stored::Int
end
Base.showerror(io::IO, e::SMCStopped) =
    print(io, "SMCStopped: saved and stopped on request in stage ", e.stage, " (beta = ", round(e.beta; sigdigits=4), ", draw ", e.draw,
          ", ", e.stored, " stored states)")
# a training pool (vector of columns) as one matrix, as a checkpoint holds it (one array instead of a million)
_pool_matrix(pool, nparams::Int, ::Type{T}) where {T} = isempty(pool) ? Matrix{T}(undef, nparams, 0) : reduce(hcat, pool)

# Movement per unit cost of each RW-stage move type (`smc_sample`'s `stage_tries`, `adapt_tries`): tries,
# accepted moves, the sum over accepted moves of the squared standardized displacement sum_r ((x'_r - x_r) / sd_r)^2
# (expected squared jump distance, `esjd`), wall seconds, full-likelihood columns and surrogate columns.
mutable struct _MoveEff
    tries::Int; acc::Int; esjd::Float64; sec::Float64; cols::Float64; ccols::Float64
end
_MoveEff() = _MoveEff(0, 0, 0.0, 0.0, 0.0, 0.0)
_reset!(m::_MoveEff) = (m.tries = 0; m.acc = 0; m.esjd = 0.0; m.sec = 0.0; m.cols = 0.0; m.ccols = 0.0; m)
# cost: `:time` wall seconds, `:evals` full-likelihood columns + `cheap` x surrogate columns (deterministic)
_move_cost(m::_MoveEff, cost::Symbol, cheap) = cost === :time ? m.sec : m.cols + cheap * m.ccols
_move_eff(m::_MoveEff, cost::Symbol, cheap) = (c = _move_cost(m, cost, cheap); m.tries > 0 && c > 0 ? m.esjd / c : NaN)
const _EffNT = @NamedTuple{tries::Int, acc::Int, esjd::Float64, sec::Float64, cols::Float64, ccols::Float64, eff::Float64}
_eff_nt(m::_MoveEff, cost::Symbol, cheap) =
    _EffNT((m.tries, m.acc, m.esjd, m.sec, m.cols, m.ccols, _move_eff(m, cost, cheap)))
const _TriesRec = @NamedTuple{beta::Float64, recorded::Bool, draws::Int, jump_tries::Int, ind_tries::Int, rw::_EffNT,
                              moves::_EffNT, jump::_EffNT, ind::_EffNT, next_jump_tries::Int, next_ind_tries::Int}

# The displacement scale of a stage: 1 / sd_r from the stage metric's diagonal (the population sd the RW proposal and the
# stage's `_slowest_move` use). Periodic rows of `bounds` take the shortest wrapped difference (a wrap across the
# boundary is a short move, not a long one).
struct _DispScale{T,B}
    isd::Vector{T}
    bounds::B
end
_DispScale(metric::DenseMetric{T}, bounds) where {T} =
    _DispScale(T[one(T) / sqrt(metric.Minv[r, r]) for r in 1:size(metric.Minv, 1)], bounds)
function _disp2(ds::_DispScale{T}, positions::AbstractMatrix, w::Int, x::AbstractVector) where {T}
    b = ds.bounds
    s = zero(T)
    @inbounds for r in eachindex(ds.isd)
        d = x[r] - positions[r, w]
        if b !== nothing && b.periodic[r]
            P = b.hi[r] - b.lo[r]
            d -= P * round(d / P)
        end
        s += abs2(d * ds.isd[r])
    end
    return Float64(s)
end

# `adapt_tries`: the next stage's try count of a global move type from its efficiency `e` against the RW step's `e_rw`
# (both displacement per cost): halve below `factor e_rw`, double above `2 factor e_rw`, within [tmin, tmax]; unchanged
# without a measurement (no tries, or no cost recorded).
function _adapt_try_count(cur::Int, tmin::Int, tmax::Int, e, e_rw, factor)
    (isfinite(e) && isfinite(e_rw)) || return cur
    e < factor * e_rw && return clamp(cur ÷ 2, tmin, tmax)
    e > 2 * factor * e_rw && return clamp(2cur, tmin, tmax)
    return clamp(cur, tmin, tmax)
end

function _da_buffers(::Type{T}, nparams::Int, n::Int) where {T}
    return (; Xb=Matrix{T}(undef, nparams, n), lbb=Vector{T}(undef, n), scb=Vector{T}(undef, n),
            lqb=Vector{T}(undef, n), lqt=Vector{T}(undef, n), gq=Matrix{T}(undef, nparams, n),
            Xp=Matrix{T}(undef, nparams, n), lbp=Vector{T}(undef, n), scp=Vector{T}(undef, n), lqp=Vector{T}(undef, n),
            isj=falses(n), pend=falses(n), s1u=falses(n), live=falses(n), stale=trues(n), t=zeros(Int, n))
end

# `njump` mode-jump tries (vectors `deltas` on `rows`, |s| ~ U(smin, smax), random sign; skipped if `deltas` is empty)
# then `nind` independence tries from `proposal` (skipped if `nothing`) for every particle, each a delayed-acceptance MH
# step on base + beta llk. `ll`, `lb`, `sc` are the current states' full log-likelihood, base density and surrogate
# value (finite wherever `ll` is), `lqc` their proposal density (refreshed here: entries marked stale are recomputed
# before a particle's first independence try). `cheap!(s, X)` is N wide, `full!(ll, X)` takes any width.
# `label(x) -> Int` (optional): accepted moves that change it are counted (`cross_j`, `cross_i`).
# Observation only (`adapt_tries`; the chain is unchanged): `disp` (`_DispScale`) adds every accepted move's squared
# standardized displacement to `d2[1]` (jumps) / `d2[2]` (independence); `dsec` gets the wall time of every surrogate,
# survivor, base-density and proposal call, split between the kinds by their columns in that call (proposal draws and
# densities: independence only).
function _da_tries!(positions::AbstractMatrix{T}, ll, lb, sc, lqc, beta, njump::Int, nind::Int, deltas, rows, bounds,
                    smin, smax, proposal, base!, cheap!, full!, batch::Int, buf, st::_DAStats, rng::AbstractRNG;
                    label=nothing, disp=nothing, d2=nothing, dsec=nothing) where {T}
    nparams, n = size(positions)
    nj = isempty(deltas) ? 0 : njump
    ni = proposal === nothing ? 0 : nind
    total = nj + ni
    total == 0 && return nothing
    (; Xb, lbb, scb, lqb, lqt, gq, Xp, lbp, scp, lqp, isj, pend, s1u, live, stale, t) = buf
    fill!(t, 0); fill!(pend, false); fill!(stale, true)
    npend = 0
    lab(w, X) = label === nothing ? 0 : label(view(X, :, w))
    function tsplit!(t0, kj, ki)
        (dsec === nothing || kj + ki == 0) && return nothing
        dt = (time_ns() - t0) / 1e9
        dsec[1] += dt * kj / (kj + ki); dsec[2] += dt * ki / (kj + ki)
        return nothing
    end
    function accept!(w, lf)
        old = label === nothing ? 0 : lab(w, positions)
        disp === nothing || (d2[isj[w] ? 1 : 2] += _disp2(disp, positions, w, view(Xp, :, w)))
        @views positions[:, w] .= Xp[:, w]
        ll[w] = lf; lb[w] = lbp[w]; sc[w] = isfinite(scp[w]) ? scp[w] : lf
        if isj[w]
            stale[w] = true; st.acc_j += 1
            label === nothing || (st.cross_j += lab(w, positions) != old)
        else
            lqc[w] = lqp[w]; stale[w] = false; st.acc_i += 1
            label === nothing || (st.cross_i += lab(w, positions) != old)
        end
        return nothing
    end
    while true
        can = false; needq = false; flow = false
        @inbounds for w in 1:n
            (!pend[w] && t[w] < total) || continue
            can = true
            t[w] >= nj && (flow = true; stale[w] && (needq = true))
        end
        if can && npend < batch
            if needq                                  # proposal density of the current states (fixed proposal)
                t0 = time_ns()
                proposal.logq_and_grad!(lqt, gq, positions)
                @inbounds for w in 1:n
                    stale[w] && (lqc[w] = lqt[w]; stale[w] = false)
                end
                tsplit!(t0, 0, 1)
            end
            t0 = time_ns()
            Xf = flow ? proposal.sample(rng, n) : nothing
            flow && tsplit!(t0, 0, 1)
            fill!(live, false)
            lj = 0
            @inbounds for w in 1:n
                @views Xb[:, w] .= positions[:, w]
                (!pend[w] && t[w] < total) || continue
                t[w] += 1
                live[w] = true
                if t[w] <= nj
                    isj[w] = true; st.tries_j += 1; lj += 1
                    d = deltas[rand(rng, 1:length(deltas))]
                    s = (smin + (smax - smin) * rand(rng, T)) * (rand(rng, Bool) ? one(T) : -one(T))
                    for r in rows
                        x = positions[r, w] + s * d[r]
                        if bounds !== nothing && bounds.periodic[r]
                            x = bounds.lo[r] + mod(x - bounds.lo[r], bounds.hi[r] - bounds.lo[r])
                        end
                        Xb[r, w] = x
                    end
                else
                    isj[w] = false; st.tries_i += 1
                    @views Xb[:, w] .= Xf[:, w]
                end
            end
            t0 = time_ns()
            base!(lbb, Xb)
            tsplit!(t0, lj, count(live) - lj)
            anyl = false; lj = 0; li = 0
            @inbounds for w in 1:n
                live[w] || continue
                if !isfinite(lbb[w])                  # outside the support: a rejected try, not evaluated
                    live[w] = false
                    @views Xb[:, w] .= positions[:, w]
                end
                anyl |= live[w]
                live[w] && (isj[w] ? (lj += 1) : (li += 1))
            end
            anyl || continue
            t0 = time_ns()
            cheap!(scb, Xb)
            tsplit!(t0, lj, li)
            st.cheap_calls += 1; st.cheap_cols += lj + li
            st.cheap_cols_j += lj; st.cheap_cols_i += li
            t0 = time_ns()
            flow && (proposal.logq_and_grad!(lqb, gq, Xb); tsplit!(t0, 0, 1))
            @inbounds for w in 1:n
                live[w] || continue
                lqp[w] = isj[w] ? zero(T) : lqb[w]
                if !isfinite(scb[w]) || !isfinite(ll[w])
                    s1u[w] = true                     # surrogate unknown at y (or x invalid): stage 1 after the full value
                else
                    a1 = (lbb[w] + beta * scb[w]) - (lb[w] + beta * sc[w])
                    isj[w] || (a1 += lqc[w] - lqb[w])
                    log(rand(rng, T)) < a1 || continue
                    s1u[w] = false
                    isj[w] ? (st.pass_j += 1) : (st.pass_i += 1)
                end
                @views Xp[:, w] .= Xb[:, w]
                lbp[w] = lbb[w]; scp[w] = scb[w]
                pend[w] = true; npend += 1
            end
        elseif npend > 0
            idx = findall(pend)
            k = length(idx)
            Xk = Xp[:, idx]
            lk = Vector{T}(undef, k)
            kj = count(w -> isj[w], idx)
            t0 = time_ns()
            full!(lk, Xk)
            tsplit!(t0, kj, k - kj)
            st.full_calls += 1; st.full_cols += k
            st.full_cols_j += kj; st.full_cols_i += k - kj
            @inbounds for (j, w) in enumerate(idx)
                pend[w] = false
                lf = lk[j]
                isfinite(lf) || continue
                if !isfinite(ll[w])                   # invalid current state: any valid proposal is accepted
                    accept!(w, lf)
                    continue
                end
                sy = isfinite(scp[w]) ? scp[w] : lf    # s(y) = full(y) where the surrogate failed
                if s1u[w]
                    a1 = (lbp[w] + beta * sy) - (lb[w] + beta * sc[w])
                    isj[w] || (a1 += lqc[w] - lqp[w])
                    log(rand(rng, T)) < a1 || continue
                    isj[w] ? (st.pass_j += 1) : (st.pass_i += 1)
                end
                log(rand(rng, T)) < beta * ((lf - ll[w]) - (sy - sc[w])) || continue
                accept!(w, lf)
            end
            npend = 0
        else
            break
        end
    end
    return nothing
end

# One delayed-acceptance MH step for a batch of SYMMETRIC proposals `Xp` (one column per particle; columns outside the
# support, `lbp = -Inf`, are rejected unevaluated): the surrogate on all columns, stage 1, ONE full call on the
# survivors, stage 2 (as `_da_tries!`). `ll`, `lb`, `sc` and `positions` are updated on acceptance. Returns the number
# accepted.
function _da_batch_step!(positions::AbstractMatrix{T}, ll, lb, sc, Xp, lbp, beta, cheap!, full!, scb, pass, s1u,
                         st::_DAStats, rng::AbstractRNG; disp=nothing, d2=nothing) where {T}
    n = size(positions, 2)
    st.tries_m += n
    nl = count(isfinite, lbp)
    nl == 0 && return 0
    cheap!(scb, Xp)
    st.cheap_calls += 1; st.cheap_cols += nl
    fill!(pass, false)
    @inbounds for w in 1:n
        isfinite(lbp[w]) || continue
        if !isfinite(scb[w]) || !isfinite(ll[w])
            pass[w] = true; s1u[w] = true
        elseif log(rand(rng, T)) < (lbp[w] + beta * scb[w]) - (lb[w] + beta * sc[w])
            pass[w] = true; s1u[w] = false; st.pass_m += 1
        end
    end
    idx = findall(pass)
    isempty(idx) && return 0
    lk = Vector{T}(undef, length(idx))
    full!(lk, Xp[:, idx])
    st.full_calls += 1; st.full_cols += length(idx)
    acc = 0
    @inbounds for (j, w) in enumerate(idx)
        lf = lk[j]
        isfinite(lf) || continue
        sy = isfinite(scb[w]) ? scb[w] : lf
        if isfinite(ll[w])
            if s1u[w]
                log(rand(rng, T)) < (lbp[w] + beta * sy) - (lb[w] + beta * sc[w]) || continue
                st.pass_m += 1
            end
            log(rand(rng, T)) < beta * ((lf - ll[w]) - (sy - sc[w])) || continue
        end
        disp === nothing || (d2[] += _disp2(disp, positions, w, view(Xp, :, w)))
        @views positions[:, w] .= Xp[:, w]
        ll[w] = lf; lb[w] = lbp[w]; sc[w] = sy
        acc += 1
    end
    st.acc_m += acc
    return acc
end

"""
    da_width_router(closures) -> (ll, X) -> ll

A variable-width log-likelihood for delayed acceptance's survivor calls (`smc_sample`'s `da_full_llk`) from fixed-width
closures `[(W1, f1), (W2, f2), ...]` (`f(ll, X)` needs exactly W columns): k columns go to the narrowest closure with
W >= k, padded with copies of the last column; more than the widest W are split into chunks of the widest. Returns the
router and a stats `Dict` (calls per width).
"""
function da_width_router(closures)
    ws = sort!([Int(w) for (w, _) in closures])
    fs = Dict(Int(w) => f for (w, f) in closures)
    stats = Dict{Int,Int}()
    router = function (ll::AbstractVector{T}, X::AbstractMatrix) where {T}
        k = size(X, 2)
        j0 = 0
        while j0 < k
            m = k - j0
            i = findfirst(>=(m), ws)
            W = i === nothing ? ws[end] : ws[i]
            c = min(m, W)
            Xc = Matrix{T}(undef, size(X, 1), W)
            @inbounds for j in 1:W
                @views Xc[:, j] .= X[:, j0 + min(j, c)]
            end
            lc = Vector{T}(undef, W)
            fs[W](lc, Xc)
            stats[W] = get(stats, W, 0) + 1
            @views ll[j0+1:j0+c] .= lc[1:c]
            j0 += c
        end
        return ll
    end
    return router, stats
end

# The tail-membership label of the adaptive jump frequency (`mode_jump_adapt`): for every tail quantity q (functions of
# a population matrix, as `mode_jump_tails`) the population's p and 1 - p quantiles at the stage start; a state's label
# is the base-3 number of its (below, inside, above) position per quantity. `nothing` without quantities.
function _tail_labeler(quantities, X::AbstractMatrix{T}, p) where {T}
    isempty(quantities) && return nothing
    thr = Tuple{T,T}[]
    for q in quantities
        v = sort!(filter(isfinite, Vector{T}(q(X))))
        isempty(v) && return nothing
        m = length(v)
        push!(thr, (v[clamp(round(Int, p * m), 1, m)], v[clamp(round(Int, (1 - p) * m), 1, m)]))
    end
    qs = collect(quantities)
    return function (x::AbstractVector)
        Xc = reshape(collect(x), :, 1)
        lab = 0
        for (i, q) in enumerate(qs)
            v = q(Xc)[1]
            lo, hi = thr[i]
            lab += 3^(i - 1) * (v < lo ? 0 : v > hi ? 2 : 1)
        end
        return lab
    end
end

# Pooled-chain ESS (`Diagnostics.ess_multichain`'s estimator; that module loads after this file): `draws` is
# (ndraws, nchains), autocorrelation about the pooled mean, Geyer's initial monotone sequence.
# Within-mode pooled ESS: `draws` (ndraws, nchains) centred on the mean of its own mode (`side`, same shape: true / false
# = the two modes, e.g. cos_theta_jn > 0) before `_smc_ess_pooled`. A mode change of a particle then no longer counts as
# a slow between-chain excursion; the mode weights themselves come from the tempering ladder (see `final_ess_mode_row`).
function _smc_ess_within_mode(draws::AbstractMatrix{T}, side::AbstractMatrix{Bool}) where {T}
    size(side) == size(draws) || throw(DimensionMismatch("side $(size(side)) vs draws $(size(draws))"))
    y = copy(draws)
    for b in (true, false)
        c = 0; s = zero(T)
        @inbounds for i in eachindex(draws)
            side[i] == b && (c += 1; s += draws[i])
        end
        c == 0 && continue
        mu = s / c
        @inbounds for i in eachindex(y)
            side[i] == b && (y[i] -= mu)
        end
    end
    return _smc_ess_pooled(y)
end

function _smc_ess_pooled(draws::AbstractMatrix{T}) where {T}
    nd, m = size(draws)
    nd >= 2 || return T(nd * m)
    mu = sum(draws) / (nd * m)
    s2 = sum(x -> abs2(x - mu), draws) / (nd * m)
    s2 == zero(T) && return T(NaN)
    rho(k) = (s = zero(T); @inbounds(for j in 1:m, i in 1:(nd - k); s += (draws[i, j] - mu) * (draws[i + k, j] - mu); end);
              s / ((nd - k) * m) / s2)
    tau = -one(T); prev = T(Inf); k = 0
    while 2k + 1 <= nd - 1
        pair = rho(2k) + rho(2k + 1)
        pair > zero(T) || break
        pair = min(pair, prev)
        tau += 2pair; prev = pair; k += 1
    end
    return T(nd * m) / max(tau, one(T))
end

"""
    smc_sample(positions0, loglik!, logp_and_grad!, betas; cfg, rng, kwargs...) -> NamedTuple

Adaptive tempered SMC sampler with batched NUTS mutations (see the comment block at the top of
`SMCCore.jl`). `positions0` is `(nparams, N)`: N exact prior draws. `betas` is the length-N vector
the tempered `logp_and_grad!` closure reads; this function overwrites it with the current stage's
beta before every mutation.

Keywords:
- `cfg::NUTSConfig`: tree depth, bounds, quorum; its `nwarmup`/`adapt_mass` are ignored (the metric
  and step size are set by the population), `mass_blocks` restricts the population metric.
- `moves` (`:nuts`): the mutation kernel. `:rw` = gradient-free adaptive random-walk Metropolis with the
  population covariance as the proposal shape (for models whose gradient costs many likelihoods); it only calls
  `loglik!` (one batched call per draw over all particles) and `logprior!`, and `logp_and_grad!` may be
  `nothing`. Needs `logprior!(lp, positions)`: the log prior per column, `-Inf` outside its support (no
  likelihood is evaluated there). Periodic rows of `cfg.bounds` are wrapped. The scale starts at `rw_scale0`
  (2.38/sqrt(d) whitened) and is tuned after every ladder draw toward `rw_target_accept` (0.234); `max_mutate`
  defaults to 1000 draws and `disp_target` to 1.2 (at 1.0 a correlated d = 6 Gaussian's log Z came out 0.25 low
  on average over 8 seeds, at 1.2 and 1.35 unbiased within 0.06 / 0.07; independent draws give sqrt(2)). The recorded beta = 1 phase keeps one state every `rw_thin` draws (default: the last
  ladder stage's draw count). A fraction `rw_de` (0.5) of the proposals are differential-evolution steps
  x + s/sqrt(2) (x_a - x_b) (+ 1% jitter) along differences of the stage's starting population, the full difference
  (a mode jump) with probability `rw_de_jump` (0.1); `rw_de = 0` = Gaussian steps only. Not combinable with
  `independence`, `online_proposal` or `block_move`.
- `target_cess` (0.5): conditional-ESS fraction that sets each beta increment.
- `max_beta_step` (`nothing` = off): the largest beta increment. When no particle has found a narrow peak all weights are about
  equal, so the conditional ESS sends the first stage to beta = 1, and the particles the mutations bring to the peak are never
  resampled (the posterior stays the prior while the best particle sits at the peak).
- `mix_coupling` (false): couple the beta schedule to the mutations. A stage that used its whole draw cap (`max_mutate`,
  `nuts_max_mutate` in a hybrid's NUTS stages) with the slowest row short of `disp_target` makes the next increment keep a
  higher conditional ESS: `1 - (1 - target_cess) f` with `f = clamp(slowest / disp_target, mix_floor, 1)` (`mix_floor` 0.25),
  and blocks the `final_ess` jump to beta = 1. Without it the schedule follows the weights alone and an unmixed population can
  be carried to beta = 1 in one step (V100: GW151226 XPHM 0.70 -> 1 after three unmixed stages, Rhat 1.6, the
  release's low-q / high-spin tail missing). Every stage is recorded either way (`stage_mix` in the result).
- `final_ess` (`nothing` = off): a stage that would stop short of beta = 1 (in a hybrid only from the first NUTS
  stage on) goes to beta = 1 instead when the incremental weights' ESS / N there is >= `final_ess`. Only useful below
  `target_cess` (at or above it the target alone already decides).
- `dense` (true): block-dense population metric; `false` = diagonal. `mass_blocks` (default
  `cfg.mass_blocks`) masks cross-block entries, as in `NUTSConfig`.
- `min_mutate`/`max_mutate` (2/20): NUTS draws per stage; a stage stops once EVERY row's typical
  displacement from the post-resampling positions reaches `disp_target` (1.0) population sds, so
  resampled duplicates have separated in the slowest direction, not just in unconstrained ones.
  `move_stat` (`:median`) measures it as sqrt(2) median |displacement| / median distance between
  randomly paired particles (robust to particles jumping between modes, to minor modes and to flat
  rows); `:rms` = RMS displacement / weighted population sd (the earlier rule).
- `nfinal` (20): draws at beta = 1 after the ladder, all recorded (`chain`, `(nparams, N, nfinal)`).
- `final_max_treedepth` (`nothing` = `cfg.max_treedepth`): the NUTS tree-depth cap of the recorded beta = 1 phase only
  (every move stays exact; a shallower cap trades autocorrelation between recorded draws for gradients per draw).
- `step_size0` (0.5): initial step size in whitened units (refined once by the step-size heuristic),
  then tuned after every ladder draw toward `cfg.target_accept` from the population's mean
  acceptance statistic; frozen during the recorded beta = 1 phase.
- `reference` (default `nothing` = anneal from the prior): a NamedTuple
  `(; logq_and_grad!, logprior_and_grad!)`, each `(lp, grad, positions) -> nothing` filling a
  log-density and its gradient. `positions0` are then draws from the NORMALIZED reference q0 and the
  path is `q0^(1-beta) (prior L)^beta`; `logZ` is still the evidence relative to the prior (exact
  as long as q0 is normalized on the sampled support and covers the posterior -- use a defensive
  mixture with the prior). The returned `ll` is then `logL + logprior - logq0`. Optional `logq!` / `logprior!` fields,
  `(lp, positions)`, give the same values without the gradient (used wherever no gradient is needed). An optional
  `sample(rng, n)` field enables `independence`.
- `independence` (false): after every NUTS draw, also propose each particle afresh from q0 and
  accept by independence Metropolis-Hastings (exact for pi_beta; a global move across modes/ridges).
- `online_proposal` (default `nothing`): a function `(pool, weights) -> (; sample, logq_and_grad!)` (or `nothing`
  to keep the current proposal). After every ladder stage it is called with that stage's mutation
  states (`(nparams, m)`, thinned to `online_pool_max`) and the returned normalized density is used for
  independence-MH moves throughout the NEXT stage (and the final phase). The annealing path is unchanged
  (prior, or `reference`); only the global proposal adapts, and each stage's proposal is fixed before its
  moves, so every move is exact for its pi_beta. This is the training-free analogue of flowMC's
  on-the-fly flow (e.g. a local KDE of the pool plus a prior component), removing the need for a
  reference from an earlier run. `online_nuts = false`: a hybrid builds and uses it in its RW stages only (a
  hybrid's NUTS stages then make no independence moves and fit no proposal).
- `persistent` (false): persistent sampling (Karamanis et al. 2025). Every stage's post-mutation
  population is kept; each new stage resamples from the WHOLE pool with multiple-importance weights
  against the equal mixture of the earlier targets, and log Z uses the same weights. Particles lost to an
  earlier resampling can return, which stabilizes minor-mode weights at no extra likelihood cost (the
  pool's log-ratios are stored). The beta schedule still uses the current population's CESS.
- `independence_tries` (1): independence / online-proposal MH steps per NUTS draw (each one exact; cheap with
  `logprior!`, so several per draw multiply the global moves at little cost).
- `ind_llk` (`nothing`): a log-likelihood `ind_llk(ll, X)` for `independence_tries * N` columns at once (prior or reference path
  with `logprior!` only; with `adapt_tries`, `t * N` for the stage's current t <= `independence_tries`). All of a draw's
  independence proposals are then drawn and evaluated in one batch (one wide
  device call instead of `independence_tries` narrow ones) and applied as the same sequence of MH steps: the proposals
  do not depend on the current state, so this is the same chain.
- `de_tries` (0), `de_jump` (0.1): differential-evolution Metropolis steps per NUTS draw (needs `logprior!`, prior
  path): x' = x + g (x_a - x_b) + 1% jitter with a random pair of the stage's starting population, g = 2.38/sqrt(2d)
  (x U(0.8, 1.2)) or 1 with probability `de_jump`; one likelihood call each. They follow curved ridges and jump
  between modes, where NUTS with one population metric needs tiny steps.
- `logprior!` with `moves = :nuts`: optional; on the prior path it makes independence / online-proposal moves
  evaluate `beta * loglik! + logprior!` (one likelihood call) instead of `logp_and_grad!` (must be the same density).
- `rw_moves` (`()`, `moves = :rw` only): extra proposals after every random-walk draw, each a function
  `move!(xp, positions, rng)` filling `xp` (`(nparams, N)`) with one proposal per particle; each must be symmetric
  with respect to Lebesgue measure on the sampled coordinates (e.g. a measure-preserving map with a symmetrically
  drawn parameter: a rotation of the sky about a detector baseline by a random angle), so plain MH applies. One
  likelihood call each; acceptance reported as `move_accept`.
- `mode_jumps` (false): learned mode-jumping moves (`_mode_jump_learn!`, `_mode_jump_tries!`). After every ladder stage
  at beta >= `mode_jump_learn_beta` (0) the population is clustered by k-means into `mode_jump_k` (10) cells on the
  `mode_jump_rows` (`nothing` = all rows; standardized, periodic rows of `cfg.bounds` as (cos, sin)), and the mean
  difference of every pair of cells holding >= max(10, `mode_jump_min_cell` (0.01) N) particles joins a growing set of
  jump vectors (never dropped). After every draw of every kernel (RW, NUTS, the recorded phase) each particle then makes
  `mode_jump_tries` (12) MH steps x -> x + s delta on those rows, delta uniform over the set as it stood at the stage's
  start, |s| ~ U(`mode_jump_scale`...) ((0.2, 0.7)) with a random sign: symmetric, unit Jacobian, plain MH on the stage
  density. Carries weight between a bulk and a minor mode that NUTS / RW cannot cross, and refills a minor mode that
  tempering resampling drained. Needs `logprior!`. The tries are evaluated in rounds of up to `mode_jump_batch` (1) per
  particle, one `mode_jump_llk` call (default `loglik!`; it must accept `mode_jump_batch * N` columns; prior path only
  when > 1) per round (the same chain as sequential tries; a wide device call amortizes latency). Acceptance
  `mode_jump_accept`, set size `mode_jumps`, evaluated columns `mode_jump_evals` (not in `n_loglik`).
  `mode_jump_learn` (`:kmeans`) picks the vector source: `:tails` (`_mode_jump_tails!`) instead appends, for every tail
  quantity in `mode_jump_tails` (functions `q(X) -> values`, one per particle; `nothing` = every non-periodic jump row)
  plus `mode_jump_tail_pcs` leading principal components (default 3 without `mode_jump_tails`, else 0), and every
  fraction p in `mode_jump_tail_frac` ((0.02, 0.05)), mean(tail) - mean(rest) on the jump rows for the lower and the
  upper p-tail (>= `mode_jump_tail_min` (8) particles); `:both` appends both kinds. The callback's `mode_jump_cells`
  then counts the tail quantities used. Applying the jumps is the same either way.
- `mode_jump_adapt` (`nothing`): `(tmin, target)` adapts the jump tries per draw BETWEEN stages (each stage's kernel stays
  fixed, so every move is exact). During a RW stage every accepted jump / independence move that changes a particle's
  tail label (`_tail_labeler`: below / inside / above the stage-start population's p and 1 - p quantiles of every tail
  quantity, p = max(`mode_jump_tail_frac`)) is counted; the next stage (and the recorded phase) then uses
  clamp(ceil((target - r_ind) / u_jump), tmin, `mode_jump_tries`) tries, u_jump = label changes per jump try, r_ind =
  label changes per particle and draw by the independence moves (tmin once those alone reach `target`). Reported as
  `mode_jump_tries` (callback and result), `jump_cross`, `ind_cross`.
- `stage_tries` (always recorded, `moves = :rw`; observation only, the chain is unchanged): for every RW stage and the RW
  recorded phase, per move type -- `rw` (the random-walk step), `moves` (all `rw_moves`), `jump` (mode jumps), `ind`
  (online-proposal independence tries) -- the tries, accepted moves, `esjd` = the sum over accepted moves of the squared
  standardized displacement sum_r ((x'_r - x_r) / sd_r)^2 (sd_r from the stage metric's diagonal, periodic rows of
  `cfg.bounds` by their shortest wrapped difference), wall seconds `sec`, full-likelihood columns `cols`, surrogate
  columns `ccols`, and `eff` = esjd / cost (see `adapt_tries_cost`), with the tries the stage used (`jump_tries`,
  `ind_tries`) and set for the next one (`next_*`). Delayed acceptance makes the jump and independence tries in one
  `_da_tries!` call: each surrogate, survivor and base-density call's time goes to the kinds by their columns in it, proposal
  draws / densities to the independence tries, and the rest (the current states' surrogate refresh, host-side scheduling)
  by their tries. In the callback as `tries` (`nothing` after a NUTS stage), in the result as `stage_tries`.
- `adapt_tries` (false; `moves = :rw` without `nuts_beta`): adapt the global tries per draw BETWEEN stages (each stage's
  kernel stays fixed, so every move is exact). After every RW stage, for the mode jumps and the independence tries
  separately, a type whose `eff` is below `adapt_tries_factor` (1) x the RW step's has its tries halved for the next
  stage, one above 2 `adapt_tries_factor` x the RW step's has them doubled, within [`adapt_tries_min` (1),
  `mode_jump_tries` / `independence_tries`] (never 0: the floor keeps cross-mode moves alive); a type without tries in the
  stage (no jump vectors yet, no proposal yet) keeps its count. The recorded phase runs with the last stage's tries (no
  adaptation inside it). With `mode_jump_adapt` the jumps follow that rule and `adapt_tries` sets the independence tries
  only. The cost is `adapt_tries_cost` (`:time`, wall seconds; `:evals`: full-likelihood columns +
  `adapt_tries_cheap_cost` (0.25) x surrogate columns, deterministic -- a run then reproduces itself and resumes exactly;
  with `:time` the tries depend on the machine's timings). The current independence tries are `independence_tries` in the
  callback and result; with `ind_llk` each batch then has `tries * N` columns. The ESJD credits a random walk's
  back-and-forth steps in full (k small steps count k s^2, not their net displacement), so the rule leans toward the RW
  step; a global move has to beat it per unit cost by that margin.
- `da_llk` (`nothing`; `moves = :rw`, prior path, no `ind_llk`, `mode_jump_batch = 1`): delayed acceptance (Christen &
  Fox 2005, `_da_tries!`) for the mode-jump and online-proposal independence tries of the RW stages and the RW recorded
  phase. `da_llk(s, X)` is a cheap surrogate log-likelihood (N wide); a try is first accepted or rejected on base +
  beta s, and only stage-1 survivors are evaluated by `da_full_llk` (any width; default `loglik!` padded to N columns,
  see `da_width_router`) and accepted with exp(beta [(llk(y) - llk(x)) - (s(y) - s(x))]): exact for any surrogate.
  `da_batch` (1): survivors are evaluated once that many are parked (1 = after every try round); larger values let the
  other particles run ahead (fewer, wider survivor calls, more surrogate rounds). Counters in `da` (callback, result):
  surrogate calls / proposal columns, survivor calls / columns, tries, stage-1 survivors and acceptances per kind.
- `final_ess_target` (`nothing`): stop the RW recorded phase once the pooled ESS (`Diagnostics.ess_multichain`'s
  estimator over the particles' stored states) of every row in `final_ess_rows` (`nothing` = all rows; non-finite
  ESS, e.g. of a constant row, ignored) reaches the target, checked every `final_ess_check` (5) stored states; `nfinal`
  stays the cap. The returned `chain` holds the stored states (`final_ess_stop` = the ESS reached, NaN if not stopped).
- `final_ess_mode_row` (`nothing`): with `final_ess_target`, measure the stopping ESS WITHIN the two modes split by the
  sign of this row (e.g. cos_theta_jn: face-on / face-off): every checked row is centred on its mean in the stored
  state's own mode before the pooled ESS (`_smc_ess_within_mode`). The mode weights are set by the tempering ladder
  (importance weights and resampling), not by beta = 1 hops between the modes, which the plain ESS mostly counts when a
  mode holds ~1% of the mass. `final_ess_trace` returns (stored states, plain min ESS, within-mode min ESS) per check.
  `final_state_seconds` (RW recorded phase; empty otherwise): wall seconds since the start of `smc_sample` at each stored state.
- `nuts_beta` (`nothing`; `moves = :rw` only): a hybrid -- from the first stage at beta >= `nuts_beta` (and in the
  recorded beta = 1 phase) mutate with NUTS (`logp_and_grad!` required, with `logprior!` the same density), whose
  whitened step size is set once at the switch (Stan's heuristic) and tuned as in `moves = :nuts`; at most
  `nuts_max_mutate` (20) draws per stage. Random walk finds the signal cheaply while the population is prior-like; NUTS
  follows the curved posterior manifolds (e.g. mass-spin) once it has. `rw_moves` keep running after every NUTS draw
  (prior path).
- `metric_core` (`nothing`): estimate each stage's metric (NUTS mass matrix / RW proposal shape) from only the
  fraction `metric_core` of particles with the highest log-likelihood (`_metric_weights`): robust to prior-like
  stragglers while the population hands over to a narrow mode. Any fixed metric keeps the moves exact.
- `hessian_metric` (0): fold the local curvature into each stage's metric, Minv = (Sigma^-1 + Hbar)^-1 with Hbar the
  negative Hessian of the tempered target averaged over up to `hessian_metric` distinct top-logL particles (one
  batched `logp_and_grad!` call per stage; needs `logp_and_grad!`; a hybrid applies it in its NUTS stages only). For
  targets far thinner locally than the population in a few directions (`_hessian_metric`).
- `local_kernel` (`:nuts`): the gradient kernel of `moves = :nuts` and of a hybrid's NUTS stages. `:mala` = `mala_steps`
  (10) preconditioned MALA steps per draw (flowMC's local sampler; one gradient each), step size tuned toward
  `mala_target_accept` (0.574).
- `latent_nuts` (false): run the gradient kernel in the latent space of the stage's online proposal (NeuTra): the
  proposal must provide `to_latent(X) -> Z` and `from_latent(Z) -> (X, ldj, pull)` (as the flow proposals do; stages
  whose proposal does not fall back to x space). The kernel targets pi(T(z)) |det dT/dz| with the population metric
  of the particles' latent coordinates and its own step size (`_latent_lpg`).
- `block_move` (default `nothing`): a function `(positions, betas, metric, rng) -> n_evals` called after
  every NUTS draw; it must leave each particle's pi_beta = prior L^beta invariant (e.g. NUTS on a
  parameter block at fixed other rows -- Metropolis-within-Gibbs) and returns the number of (cheap)
  evaluations it made, reported as `block_evals`. Prior path only (no `reference`).
- `stage_hook(stage, positions, ll, beta)`: after each ladder stage; returning `true` says the likelihood function changed
  (a re-centred relative-binning fiducial): `ll` is refreshed, the particles reweighted by `beta (ll' - ll)` and resampled.
- `coord_hook(stage, positions, ll, beta)`: after each ladder stage (after `stage_hook`); returns `nothing` or a change of the
  sampled coordinates that leaves the target unchanged (unit Jacobian, same log-likelihood at the mapped point, e.g. a new phase
  shear): `(; positions!, delta!)`. `positions!(X)` maps the columns of a matrix in place: applied to the population and to the
  online proposal's training pool; `delta!(d)` (optional) maps a mode-jump vector in place. `ll` and the weights stay as they are.
- `checkpoint(state)`: called with the full sampler state after each ladder stage; `resume = state` continues from it,
  reproducing an uninterrupted run with the same seed. The caller stores it and any state of its own closures.
- `control(info) -> Symbol` (needs `checkpoint`): asked after every draw of the random-walk stages and of the random-walk recorded
  phase, and after every stage (`info`: `phase` `:stage` / `:final` / `:boundary`, `stage`, `beta`, `draw`, `stored` recorded states).
  `:go` continues; `:save` hands the state, taken inside the stage (its `mid` field), to `checkpoint` and continues; `:stop` does that
  and throws [`SMCStopped`](@ref); `:finish` saves and ends the recorded phase there once it holds 4 states (ignored before: the
  ladder has no posterior yet), `finished_early = true` in the result. NUTS stages are asked at their end only.
- `resume_proposal() -> proposal`: the online proposal in use when a state was saved, rebuilt by the caller from its own saved state
  (no new fit). Needed to resume inside a stage or the recorded phase of a run with an `online_proposal`; at a stage boundary it keeps
  the old proposal for the case that the next stage builds none.
- `callback(stage, info)`: optional per-stage hook for progress output (`info.positions`, `info.ll`: the current
  population, not copies).

Returns `(; positions, ll, logp, logZ, beta_schedule, chain, nstages, n_leapfrog, n_loglik, step_size,
metric, accept, ancestors_unique, mode_jump_accept, mode_jumps, mode_jump_evals, ...)`: `logZ` is the log-evidence estimate (normalized to the prior),
`n_leapfrog` the total gradient evaluations summed over particles, `n_loglik` the untempered
log-likelihood evaluations (`step_size` is the RW scale for `moves = :rw`), `ancestors_unique` how many
distinct initial prior draws survive in the final population (a mode-collapse diagnostic).
"""
function smc_sample(positions0::AbstractMatrix{T}, loglik!::L, logp_and_grad!::F,
                    betas::AbstractVector{T}; cfg::NUTSConfig{T}, rng::AbstractRNG=Random.default_rng(),
                    moves::Symbol=:nuts, logprior! = nothing,
                    target_cess=T(0.5), max_beta_step=nothing, mix_coupling::Bool=false, mix_floor=T(0.25),
                    dense::Bool=true, min_mutate::Int=2,
                    max_mutate::Int=(moves === :rw ? 1000 : 20),
                    disp_target=T(moves === :rw ? 1.2 : 1.0), nfinal::Int=20, step_size0=T(0.5), max_stages::Int=1000,
                    rw_scale0=T(2.38) / sqrt(T(size(positions0, 1))), rw_target_accept=T(0.234),
                    rw_thin::Union{Nothing,Int}=nothing, rw_de=T(0.5), rw_de_jump=T(0.1),
                    mass_blocks=cfg.mass_blocks, reference=nothing, independence::Bool=false,
                    online_proposal=nothing, online_pool_max::Int=512, independence_tries::Int=1, online_nuts::Bool=true,
                    ind_llk=nothing, de_tries::Int=0, de_jump=T(0.1), persistent::Bool=false,
                    block_move=nothing, rw_moves=(), nuts_beta=nothing, nuts_max_mutate::Int=20, metric_core=nothing,
                    hessian_metric::Int=0, hessian_select::Symbol=:top, local_kernel::Symbol=:nuts, mala_steps::Int=10,
                    mala_target_accept=T(0.574), latent_nuts::Bool=false,
                    move_stat::Symbol=:median, final_ess=nothing, final_max_treedepth=nothing,
                    mode_jumps::Bool=false, mode_jump_rows=nothing, mode_jump_tries::Int=12, mode_jump_k::Int=10,
                    mode_jump_learn_beta=T(0), mode_jump_scale=(T(0.2), T(0.7)), mode_jump_min_cell=T(0.01),
                    mode_jump_batch::Int=1, mode_jump_llk=nothing, mode_jump_learn::Symbol=:kmeans,
                    mode_jump_tails=nothing, mode_jump_tail_frac=(T(0.02), T(0.05)), mode_jump_tail_min::Int=8,
                    mode_jump_tail_pcs=nothing, mode_jump_adapt=nothing,
                    adapt_tries::Bool=false, adapt_tries_min::Int=1, adapt_tries_factor=1.0, adapt_tries_cost::Symbol=:time,
                    adapt_tries_cheap_cost=0.25,
                    da_llk=nothing, da_full_llk=nothing, da_batch::Int=1, da_rw::Bool=false,
                    final_ess_target=nothing, final_ess_check::Int=5, final_ess_rows=nothing, final_ess_mode_row=nothing,
                    prior_rows=Int[], prior_rows_draw! = nothing, spin_latent=(),
                    callback=nothing, stage_hook=nothing, coord_hook=nothing, checkpoint=nothing, resume=nothing,
                    control=nothing, resume_proposal=nothing) where {T,L,F}
    nparams, n = size(positions0)
    length(betas) == n || throw(ArgumentError("`betas` must have one entry per particle"))
    n >= 4 || throw(ArgumentError("smc_sample needs at least 4 particles"))
    moves in (:nuts, :rw) || throw(ArgumentError("moves must be :nuts or :rw, got :$moves"))
    local_kernel in (:nuts, :mala) || throw(ArgumentError("local_kernel must be :nuts or :mala, got :$local_kernel"))
    mala_steps >= 1 || throw(ArgumentError("mala_steps must be >= 1"))
    rw = moves === :rw
    rw && logprior! === nothing && throw(ArgumentError("moves = :rw needs `logprior!`"))
    # (online proposals on a reference path are exact too: the RW state's base is log q0 and `llk!` the reference-path
    # log-likelihood, so base + beta llk is the tempered target)
    rw && (independence || block_move !== nothing) &&
        throw(ArgumentError("moves = :rw does not support independence or block_move"))
    (!rw && logp_and_grad! === nothing) && throw(ArgumentError("moves = :nuts needs `logp_and_grad!`"))
    (!rw && !isempty(rw_moves)) && throw(ArgumentError("rw_moves need moves = :rw"))
    hybrid = nuts_beta !== nothing
    hybrid && (rw && logp_and_grad! !== nothing) || !hybrid ||
        throw(ArgumentError("nuts_beta needs moves = :rw and `logp_and_grad!`"))
    (independence && (reference === nothing || !hasproperty(reference, :sample))) && throw(ArgumentError(
        "independence moves need a `reference` with a `sample(rng, n)` field"))
    (block_move !== nothing && reference !== nothing) && throw(ArgumentError(
        "block_move targets prior * L^beta; it cannot be combined with a `reference` path"))
    jrows = mode_jump_rows === nothing ? collect(1:nparams) : collect(Int, mode_jump_rows)
    prows = collect(Int, prior_rows)
    if !isempty(prows)
        (all(r -> 1 <= r <= nparams, prows) && allunique(prows)) ||
            throw(ArgumentError("prior_rows must be distinct rows in 1:$nparams, got $prows"))
        (prior_rows_draw! !== nothing && logprior! !== nothing && reference === nothing) ||
            throw(ArgumentError("prior_rows needs `prior_rows_draw!`, `logprior!` and the prior path (no reference)"))
        (local_kernel === :nuts && !latent_nuts) ||
            throw(ArgumentError("prior_rows needs local_kernel = :nuts in x space (no latent_nuts)"))
        # the refresh runs after NUTS draws only: pure RW moves would silently ignore it
        (!rw || hybrid) ||
            throw(ArgumentError("prior_rows refreshes rows after NUTS draws: it needs moves = :nuts or a hybrid (nuts_beta)"))
    end
    sballs = Tuple{Int,Int,Int,T}[(Int(b[1]), Int(b[2]), Int(b[3]), T(b[4])) for b in spin_latent]
    spin_map = isempty(sballs) ? nothing : _spin_latent_map(sballs, T)
    cfg_u = cfg
    if spin_map !== nothing
        (local_kernel === :nuts && !latent_nuts) ||
            throw(ArgumentError("spin_latent needs local_kernel = :nuts and no latent_nuts"))
        b = cfg.bounds
        if b !== nothing
            isempty(b.balls) || throw(ArgumentError("spin_latent replaces the spherical walls: pass bounds without balls"))
            lo_u = copy(b.lo); hi_u = copy(b.hi)
            for (i, j, k, R) in sballs, r in (i, j, k)
                (lo_u[r] <= -R && hi_u[r] >= R && !b.periodic[r]) ||
                    throw(ArgumentError("spin_latent: row $r's box must contain [-R, R] (the ball is the only constraint)"))
                lo_u[r] = T(-Inf); hi_u[r] = T(Inf)
            end
            cfg_u = NUTSConfig{T}((f === :bounds ? NUTSBounds(lo_u, hi_u; periodic=b.periodic) : getfield(cfg, f)
                                   for f in fieldnames(NUTSConfig))...)
        end
    end
    if mode_jumps
        logprior! === nothing && throw(ArgumentError("mode_jumps needs `logprior!`"))
        (!isempty(jrows) && all(r -> 1 <= r <= nparams, jrows) && allunique(jrows)) ||
            throw(ArgumentError("mode_jump_rows must be distinct rows in 1:$nparams, got $jrows"))
        (mode_jump_tries >= 1 && mode_jump_k >= 2 && mode_jump_batch >= 1) ||
            throw(ArgumentError("mode_jump_tries, mode_jump_batch must be >= 1 and mode_jump_k >= 2"))
        0 <= mode_jump_scale[1] <= mode_jump_scale[2] ||
            throw(ArgumentError("mode_jump_scale must be (smin, smax) with 0 <= smin <= smax"))
        (mode_jump_batch > 1 && reference !== nothing) &&
            throw(ArgumentError("mode_jump_batch > 1 needs the prior path (no reference)"))
        mode_jump_learn in (:kmeans, :tails, :both) ||
            throw(ArgumentError("mode_jump_learn must be :kmeans, :tails or :both, got :$mode_jump_learn"))
        (all(p -> 0 < p < 1, mode_jump_tail_frac) && mode_jump_tail_min >= 1) ||
            throw(ArgumentError("mode_jump_tail_frac must lie in (0, 1) and mode_jump_tail_min be >= 1"))
    end
    da_on = da_llk !== nothing
    if da_on
        rw || throw(ArgumentError("da_llk (delayed acceptance) needs moves = :rw"))
        reference === nothing || throw(ArgumentError("da_llk needs the prior path (no reference)"))
        ind_llk === nothing || throw(ArgumentError("da_llk does not combine with ind_llk"))
        mode_jump_batch == 1 || throw(ArgumentError("da_llk does not combine with mode_jump_batch > 1"))
        da_batch >= 1 || throw(ArgumentError("da_batch must be >= 1"))
        # only the RW stages screen with the surrogate; the NUTS stages of a hybrid would run
        # without it, so the combination is refused rather than silently half-applied
        hybrid && throw(ArgumentError("da_llk (delayed acceptance) is not wired for the NUTS stages of a hybrid (nuts_beta)"))
    end
    (da_rw && !da_on) && throw(ArgumentError("da_rw needs da_llk"))
    if mode_jump_adapt !== nothing
        (mode_jumps && length(mode_jump_adapt) == 2 && 1 <= mode_jump_adapt[1] <= mode_jump_tries && mode_jump_adapt[2] >= 0) ||
            throw(ArgumentError("mode_jump_adapt = (tmin, target) needs mode_jumps, 1 <= tmin <= mode_jump_tries, target >= 0"))
    end
    (final_ess_target === nothing || final_ess_check >= 2) || throw(ArgumentError("final_ess_check must be >= 2"))
    if adapt_tries
        (rw && !hybrid) || throw(ArgumentError("adapt_tries measures and adapts in the random-walk stages: it needs moves = :rw without nuts_beta"))
        adapt_tries_min >= 1 || throw(ArgumentError("adapt_tries_min must be >= 1 (a floor keeps the global moves alive)"))
        adapt_tries_factor > 0 || throw(ArgumentError("adapt_tries_factor must be > 0"))
        adapt_tries_cost in (:time, :evals) || throw(ArgumentError("adapt_tries_cost must be :time or :evals, got :$adapt_tries_cost"))
        adapt_tries_cheap_cost >= 0 || throw(ArgumentError("adapt_tries_cheap_cost must be >= 0"))
    end
    # tail quantities (`mode_jump_learn = :tails`): the caller's, else every non-periodic jump row plus the leading
    # principal components (`mode_jump_tail_pcs`: default 3 without caller quantities, 0 with)
    mj_tailq = mode_jump_tails !== nothing ? collect(Any, mode_jump_tails) :
               Any[let r = r; X -> X[r, :]; end for r in jrows if !(cfg.bounds !== nothing && cfg.bounds.periodic[r])]
    mj_npcs = Int(something(mode_jump_tail_pcs, mode_jump_tails === nothing ? 3 : 0))
    control === nothing || checkpoint !== nothing || throw(ArgumentError("control needs `checkpoint`"))
    (stage_hook !== nothing && persistent) && throw(ArgumentError("stage_hook: not with persistent sampling"))
    (coord_hook !== nothing && persistent) && throw(ArgumentError("coord_hook: not with persistent sampling"))
    beta = zero(T)
    # No closure below captures a variable that is reassigned (no Core.Box): the current beta reaches the reference path
    # through `beta_ref`, and `mutate!` takes the evolving state as arguments. Julia 1.13.0/1.13.1 deleted every store
    # into some boxed captures of `mutate!` (`beta`, `total_leap`, `block_evals`) for some argument types (a capturing
    # `callback`), which surfaced as an UndefVarError inside `mutate!`.
    beta_ref = Ref(beta)
    dens = reference === nothing ? nothing : _reference_values(reference, T)
    lpg!, llk! = reference === nothing ? (logp_and_grad!, loglik!) :
                 _smc_reference_path(reference, dens, logp_and_grad!, loglik!, beta_ref, nparams, n)
    total_ll = n                      # untempered log-likelihood evaluations (particles x calls)
    positions = Matrix{T}(positions0)
    ll = Vector{T}(undef, n)
    if resume === nothing                 # (`resume`: `ll` is in the checkpoint; no likelihood call)
        llk!(ll, positions)
        ll[.!isfinite.(ll)] .= T(-Inf)
    end
    ancestor = collect(1:n)
    logZ = zero(T)
    schedule = T[beta]
    metric = DenseMetric(Matrix{T}(I, nparams, nparams))
    eps_ = rw ? T(rw_scale0) : T(step_size0)      # NUTS step size, or the RW proposal scale (whitened units)
    nuts_eps = T(step_size0); nuts_started = false # the NUTS step size (moves = :nuts, or a hybrid's NUTS stages)
    lat_eps = T(step_size0); x_set = false    # latent / x-space kernel step sizes (x: carried once set)
    stage_latent = false; hsteps = (T(NaN), T(NaN))   # this stage's kernel space; heuristic steps (latent, x)
    logp = Vector{T}(undef, n)
    total_leap = 0
    block_evals = 0
    accept_hist = T[]
    last_move = Ref((T(NaN), 0))
    stage = 0
    last_k = 1
    # `mix_coupling`: the last stage's mixing fraction (1 = mixed or uncapped); `stage_mix`: every tempering stage's
    # (beta, draws, cap, slowest move / disp_target, slowest row), returned and used by the convergence verdict
    mix_f = one(T)
    stage_mix = @NamedTuple{beta::Float64, draws::Int, cap::Int, move::Float64, row::Int}[]
    g_ind =Matrix{T}(undef, nparams, n); lp_ind = Vector{T}(undef, n); ll_ind = Vector{T}(undef, n)
    lb_ind = Vector{T}(undef, n)
    # Independence proposals need only the tempered log density: on the prior path with `logprior!` it is
    # beta * loglik + log prior (what `logp_and_grad!` computes, the NUTS draw recomputes its own gradient), one
    # likelihood call instead of a gradient call.
    cheap_ind = reference === nothing && logprior! !== nothing
    lqp_ind = Vector{T}(undef, n); lqc_ind = Vector{T}(undef, n); gq_ind = Matrix{T}(undef, nparams, n)
    ind_acc = Ref(0); ind_tries = Ref(0)
    # per-stage wall-time split (seconds, reset every stage; `callback`'s `time_split`): `llk` likelihood calls (device +
    # the closure's host side), `base` prior / reference density, `flow_sample` / `flow_logq` online-proposal draws and
    # densities, `moves` the caller's rw_moves proposals, `flow_fit` the online proposal's build, `nuts` NUTS mutations
    prof = Dict{Symbol,Float64}()
    tacc!(k, t0) = (prof[k] = get(prof, k, 0.0) + (time_ns() - t0) / 1e9; nothing)
    (ind_llk === nothing || logprior! !== nothing) || throw(ArgumentError("ind_llk needs `logprior!`"))
    nb_ind = independence_tries * n
    lb_b = ind_llk === nothing ? T[] : Vector{T}(undef, nb_ind); ll_b = similar(lb_b); lq_b = similar(lb_b)
    gq_b = ind_llk === nothing ? Matrix{T}(undef, 0, 0) : Matrix{T}(undef, nparams, nb_ind)
    # reference path: the tempered density `logp` holds there is beta logL + logprior + (1 - beta)(logq0 -
    # logprior_ref) (`_smc_reference_path`'s `lpg!`), so the batch also needs q0's and the reference prior's densities
    rq_b = (ind_llk === nothing || reference === nothing) ? T[] : similar(lb_b); rp_b = similar(rq_b)
    # All `independence_tries` proposals of a draw in one batch (`ind_llk`): log prior, log-likelihood and proposal
    # density of every column, invalid columns replaced by the particle's current state (rejected anyway). Returns the
    # proposals; column (t - 1) N + w is try t of particle w. `tries` < `independence_tries` (`adapt_tries`): the first
    # `tries * N` columns of the buffers (`ind_llk` then gets `tries * N` columns).
    function ind_batch!(proposal, positions, tries)
        m = tries * n
        full = m == nb_ind
        lbv = full ? lb_b : view(lb_b, 1:m); llv = full ? ll_b : view(ll_b, 1:m); lqv = full ? lq_b : view(lq_b, 1:m)
        gqv = full ? gq_b : view(gq_b, :, 1:m)
        t1 = time_ns(); xb = proposal.sample(rng, m); tacc!(:flow_sample, t1)
        t1 = time_ns(); logprior!(lbv, xb); tacc!(:base, t1)
        @inbounds for j in 1:m
            isfinite(lb_b[j]) || (@views xb[:, j] .= positions[:, mod1(j, n)])
        end
        t1 = time_ns(); ind_llk(llv, xb); tacc!(:llk, t1)
        if reference !== nothing
            t1 = time_ns()
            dens.logq!(full ? rq_b : view(rq_b, 1:m), xb)
            dens.logprior!(full ? rp_b : view(rp_b, 1:m), xb)
            tacc!(:base, t1)
        end
        t1 = time_ns()
        proposal.logq_and_grad!(lqv, gqv, xb)
        proposal.logq_and_grad!(lqc_ind, gq_ind, positions)
        tacc!(:flow_logq, t1)
        return xb
    end
    # Differential-evolution Metropolis steps after each NUTS draw (`de_tries`, prior path with `logprior!`):
    # x' = x + g (x_a - x_b) + jitter, (a, b) a random pair of the stage's starting population (fixed during the stage:
    # the proposal is symmetric), g = 2.38 / sqrt(2 d) jittered, or 1 (a jump between modes) with probability `de_jump`.
    (de_tries > 0 && !cheap_ind) && throw(ArgumentError("de_tries needs `logprior!` and the prior path (no reference)"))
    de_xp = Matrix{T}(undef, nparams, n); de_z = Matrix{T}(undef, nparams, n)
    de_acc = Ref(0); de_n = Ref(0)
    mv_acc = Ref(0); mv_n = Ref(0)                # `rw_moves`
    mv_xp = Matrix{T}(undef, nparams, n); mv_lp = Vector{T}(undef, n); mv_ll = Vector{T}(undef, n)
    mv_lq = Vector{T}(undef, n)
    # The base density of the tempered target base + beta * llk: the log prior, or on a reference path log q0 (inside
    # the prior's support; `llk!` is then logL + logprior - logq0), so base + beta llk is what the NUTS `logp` holds.
    function base_density!(lb, pos)
        logprior!(lb, pos)
        reference === nothing && return lb
        dens.logq!(mv_lq, pos)
        @inbounds for w in eachindex(lb)
            lb[w] = isfinite(lb[w]) ? mv_lq[w] : T(-Inf)
        end
        return lb
    end
    # Mode jumps (docstring): the learned vectors (appended between stages only), counters, round buffers.
    mj_deltas = Vector{Vector{T}}()
    mj_acc = Ref(0); mj_n = Ref(0); mj_cols = Ref(0)
    mj_buf = mode_jumps ? (Matrix{T}(undef, nparams, mode_jump_batch * n), Vector{T}(undef, mode_jump_batch * n),
                           Vector{T}(undef, mode_jump_batch * n), falses(mode_jump_batch * n)) : nothing
    mj_llk! = something(mode_jump_llk, llk!)
    mj_base! = mode_jump_batch > 1 ? logprior! : base_density!
    mj_ll = Vector{T}(undef, n); mj_lb = Vector{T}(undef, n); mj_old = Vector{T}(undef, n); mj_moved = falses(n)
    # adaptive jump frequency (`mode_jump_adapt`): the tries per draw of the current stage (set between stages only, so
    # every stage's kernel is fixed), the stage's tail labeler and the label-changing ("crossing") accepted moves
    mj_tries_ref = Ref(mode_jump_tries)
    lab_ref = Ref{Any}(nothing)
    cross_j = Ref(0); cross_i = Ref(0)
    lab_before = zeros(Int, n); lab_moved = falses(n)
    # `adapt_tries` (docstring): the independence tries per draw of the current RW stage (set between stages only, like
    # `mj_tries_ref`); per-move-type movement and cost of the current RW stage / recorded phase (always measured,
    # observation only), and every RW stage's record (`stage_tries`)
    it_ref = Ref(independence_tries)
    me_rw = _MoveEff(); me_mv = _MoveEff(); me_j = _MoveEff(); me_i = _MoveEff()
    d2_ref = Ref(0.0); da_d2 = zeros(2); da_dsec = zeros(2)
    eff_cost = adapt_tries_cost; eff_cheap = Float64(adapt_tries_cheap_cost)
    stage_tries = _TriesRec[]
    tries_rec(beta, recorded, draws, jt, itr) =
        _TriesRec((Float64(beta), recorded, draws, jt, itr, _eff_nt(me_rw, eff_cost, eff_cheap),
                   _eff_nt(me_mv, eff_cost, eff_cheap), _eff_nt(me_j, eff_cost, eff_cheap), _eff_nt(me_i, eff_cost, eff_cheap),
                   mj_tries_ref[], it_ref[]))
    # delayed acceptance (`da_llk`): surrogate values of the current states, buffers, counters, survivor closure
    da_st = _DAStats()
    da_sc = Vector{T}(undef, n); da_scb = Vector{T}(undef, n); da_pass = falses(n); da_s1u = falses(n)
    da_buf = da_on ? _da_buffers(T, nparams, n) : nothing
    da_full! = da_full_llk !== nothing ? da_full_llk : first(da_width_router([(n, llk!)]))
    # recorded phase: stored states, and the ESS at which `final_ess_target` stopped it
    nrec_ref = Ref(0); ess_stop_ref = Ref(T(NaN)); early_ref = Ref(false)
    t_smc0 = time_ns(); t_off = Ref(0.0); rec_seconds = Float64[]; ess_trace = NTuple{3,Float64}[]
    # per stored state of the recorded phase: acceptance over its `thin` draws -- random walk, independence (flow) moves,
    # mode jumps (NaN when none were tried): whether a proposal fitted once for the whole phase goes stale
    rec_accept = NTuple{3,Float64}[]
    function mode_jump!(positions, cur, ll, lb, beta; disp=nothing)
        fill!(mj_moved, false)
        (mode_jumps && !isempty(mj_deltas)) || return nothing
        t1 = time_ns()
        mj_cols[] += _mode_jump_tries!(positions, cur, ll, lb, mj_moved, beta, mj_deltas, jrows, cfg.bounds,
                                       mj_tries_ref[], T(mode_jump_scale[1]), T(mode_jump_scale[2]), mode_jump_batch,
                                       mj_llk!, mj_base!, mj_buf, mj_acc, mj_n, rng; disp, d2=d2_ref)
        tacc!(:jumps, t1)
        return nothing
    end
    # `rw_moves` after a NUTS draw (hybrid), then the mode jumps (any NUTS stage): plain MH on base + beta * llk. On the prior path that is the density
    # `logp` holds. On a reference path `logp` (from `lpg!`) carries the caller's unnormalized prior where llk carries
    # the reference's normalized one -- they differ by a constant -- so the current states' base + beta llk is evaluated
    # (one `llk!` call) and `logp` is shifted by the accepted difference, keeping its own normalization.
    mv_cur = Vector{T}(undef, n)
    function nuts_rw_moves!(positions, beta)
        (isempty(rw_moves) && (!mode_jumps || isempty(mj_deltas))) && return nothing
        if reference === nothing
            mv_cur .= logp
        else
            llk!(mv_ll, positions)
            base_density!(mv_lp, positions)
            @inbounds for w in 1:n
                mv_cur[w] = beta * mv_ll[w] + mv_lp[w]
            end
        end
        for move! in rw_moves
            move!(mv_xp, positions, rng)
            base_density!(mv_lp, mv_xp)
            @inbounds for w in 1:n
                isfinite(mv_lp[w]) || (@views mv_xp[:, w] .= positions[:, w])
            end
            mv_n[] += n
            rec = _wants_record(move!) ? _moved_mask(mv_xp, positions, mv_lp) : nothing
            _any_moved(mv_xp, positions, mv_lp) || continue           # a no-op proposal: no likelihood call
            llk!(mv_ll, mv_xp)
            @inbounds for w in 1:n
                (isfinite(mv_lp[w]) && isfinite(mv_ll[w])) || continue
                lpn = beta * mv_ll[w] + mv_lp[w]
                if !isfinite(logp[w]) || !isfinite(mv_cur[w]) || log(rand(rng, T)) < lpn - mv_cur[w]
                    @views positions[:, w] .= mv_xp[:, w]
                    logp[w] = isfinite(logp[w]) && isfinite(mv_cur[w]) ? logp[w] + (lpn - mv_cur[w]) : lpn
                    mv_cur[w] = lpn
                    mv_acc[] += 1
                end
            end
            rec === nothing || _record_move!(move!, rec, mv_xp, positions)
        end
        if mode_jumps
            # (`mv_cur` is base + beta llk of the current states; `logp` shifted by the accepted difference, as above)
            mj_old .= mv_cur
            mode_jump!(positions, mv_cur, mj_ll, mj_lb, beta)
            @inbounds for w in 1:n
                mj_moved[w] || continue
                logp[w] = isfinite(logp[w]) && isfinite(mj_old[w]) ? logp[w] + (mv_cur[w] - mj_old[w]) : mv_cur[w]
            end
        end
        return nothing
    end
    # Online proposal (see docstring): built after every ladder stage from that stage's mutation states,
    # fixed during the next stage. `pool` holds the states of the current stage.
    proposal = independence ? reference : nothing
    pool = Vector{Vector{T}}()
    pool_ll = T[]                     # the pool states' untempered log-likelihoods (NaN: unknown)
    pool_beta = Ref(zero(T))          # the beta the pool was sampled at
    # Persistent sampling: every stage's post-mutation population with its log-ratios, beta and log Z.
    ps_pos = Matrix{T}[]; ps_r = Vector{T}[]; ps_beta = T[]; ps_logZ = T[]; ps_anc = Vector{Int}[]

    # Stan's step-size heuristic for a kernel at the current particles: the median step with a single-leapfrog
    # acceptance of 0.5, in that kernel's whitened units (one batched gradient call per doubling / halving from `start`).
    function heuristic_step(kern, positions, beta, start)
        fill!(betas, beta)
        ss = fill(T(start), n)
        _find_reasonable_step_size!(ss, Matrix{T}(kern.latent ? kern.to(positions) : positions), kern.lpg, kern.cfg, rng,
                                    kern.metric)
        return sort(ss)[cld(n, 2)]
    end
    # The gradient kernel for a stage and its starting step size: x space (log density `lpg!`, the population metric,
    # the tuned step carried between stages in `x_known`, or the heuristic's / 2 the first time), or -- `latent_nuts`
    # with a proposal providing the maps -- the latent space of the stage's proposal, with the population metric of the
    # particles' latent coordinates. The latent space is used only where it is better conditioned: both heuristic steps
    # are in population-whitened units, so the larger one marks the space the kernel moves further in per gradient (a
    # flow fitted to too few states can make the latent target far stiffer than x). Decided before the stage's moves
    # from the population, like the metric: every move stays exact. (State passed in: no boxed captures.)
    function stage_kernel(proposal, positions, metric, beta, x_known, umetric=nothing)
        if spin_map !== nothing                    # `spin_latent`: the smooth spin-ball map, every NUTS stage
            sk = (; latent=true, lpg=_latent_lpg(lpg!, spin_map, nparams, n, T), metric=frozen_metric(umetric, prows),
                  cfg=cfg_u, to=spin_map.to_latent, from=spin_map.from_latent)
            return sk, something(x_known, heuristic_step(sk, positions, beta, step_size0) / 2), (T(NaN), T(NaN))
        end
        xk = (; latent=false, lpg=lpg!, metric=frozen_metric(metric, prows), cfg, to=identity, from=identity)
        if latent_nuts && proposal !== nothing && hasproperty(proposal, :from_latent)
            Z0 = Matrix{T}(proposal.to_latent(positions))
            km = _smc_metric(Z0, fill(one(T) / n, n), dense, nothing, DenseMetric(Matrix{T}(I, nparams, nparams)))
            lk = (; latent=true, lpg=_latent_lpg(lpg!, proposal, nparams, n, T), metric=km, cfg=_unbounded(cfg),
                  to=proposal.to_latent, from=proposal.from_latent)
            hz = heuristic_step(lk, positions, beta, step_size0)
            hx = heuristic_step(xk, positions, beta, x_known === nothing ? step_size0 : 2x_known)
            hz > hx && return lk, hz / 2, (hz, hx)
            return xk, something(x_known, hx / 2), (hz, hx)
        end
        return xk, x_known === nothing ? heuristic_step(xk, positions, beta, step_size0) / 2 : x_known, (T(NaN), T(NaN))
    end
    tgt_accept = local_kernel === :mala ? T(mala_target_accept) : cfg.target_accept
    # One mutation stage at `beta`: NUTS draws until the particles have moved `disp_target` whitened
    # sds (bounded by min/max_mutate), or exactly `ndraws` draws when given (the final beta = 1
    # sampling phase, which records every draw). Updates `positions`, `ll` (and `logp`) in place;
    # returns (draws, step size, gradient evaluations, block evaluations). `kern`: `stage_kernel`.
    pr_lb0 = zeros(T, n); pr_lb1 = zeros(T, n)
    # `spin_latent`: the NUTS stage metric in the latent coordinates -- the population covariance of u plus, with
    # `hessian_metric`, the same curvature correction computed through the latent density (one batched gradient call).
    function spin_umetric(positions, ll, beta)
        spin_map === nothing && return nothing, 0
        U0 = Matrix{T}(spin_map.to_latent(positions))
        um = _smc_metric(U0, fill(one(T) / n, n), dense, mass_blocks, DenseMetric(Matrix{T}(I, nparams, nparams)))
        hessian_metric > 0 || return um, 0
        fill!(betas, beta)
        return _hessian_metric(um, U0, ll, _latent_lpg(lpg!, spin_map, nparams, n, T), hessian_metric, dense;
                               select=hessian_select)
    end
    function mutate!(ndraws, chain, positions, ll, metric, eps_, beta, proposal, kern)
        fill!(betas, beta)
        start = copy(positions)
        empty!(pool); empty!(pool_ll)
        acc_sum = zero(T); nacc = 0
        nleap = 0; nblock = 0
        k = 0
        while true
            k += 1
            step = eps_ .* (T(0.8) .+ T(0.4) .* rand(rng, T, n))          # jittered, shared scale
            P = kern.latent ? Matrix{T}(kern.to(positions)) : positions
            stats = local_kernel === :mala ? mala_draw!(P, logp, step, kern.lpg, kern.metric, mala_steps, rng) :
                    nuts_draw!(P, logp, step, kern.lpg, kern.cfg, rng, kern.metric)
            if kern.latent                         # back to x; logp from the latent density: log pi(x) = log pi~(z) - ldj
                X, ld, _ = kern.from(P)
                positions .= X
                @inbounds for w in 1:n
                    logp[w] = isfinite(logp[w]) ? logp[w] - ld[w] : T(-Inf)
                end
            end
            if !isempty(prows)
                # `prior_rows`: rows the tempered target depends on only through their own independent prior factor
                # (e.g. d_L with the distance marginalized). NUTS above moved the other rows at fixed values of these
                # (`frozen_metric`); now an exact Gibbs refresh of them from their prior -- their conditional under
                # pi_beta = prior * L^beta when L does not read them. `logp` changes by the prior ratio only.
                logprior!(pr_lb0, positions)
                prior_rows_draw!(positions, prows, rng)
                logprior!(pr_lb1, positions)
                @inbounds for w in 1:n
                    isfinite(logp[w]) && (logp[w] += pr_lb1[w] - pr_lb0[w])
                end
            end
            nleap += sum(stats.n_leapfrog)
            acc_sum += sum(stats.accept_stat); nacc += n
            if block_move !== nothing
                # Caller-supplied pi_beta-invariant block update (e.g. extrinsic parameters with a cached
                # waveform); its evaluations are counted separately (they are much cheaper).
                nblock += block_move(positions, betas, metric, rng)
                if proposal !== nothing
                    lpg!(g_ind, logp, positions, trues(n))
                    nleap += n
                end
            end
            if proposal !== nothing
                # Independence Metropolis-Hastings from a proposal that is fixed during this stage (the
                # reference q0, or the online proposal built from the previous stage): exact for pi_beta,
                # and a global move -- it jumps between modes/ridges NUTS can only diffuse across. One
                # log-density evaluation per particle and try (`independence_tries` per draw; each try is an exact
                # MH step, so any number is valid).
                if ind_llk !== nothing
                    xb = ind_batch!(proposal, positions, independence_tries)
                    @inbounds for t in 1:independence_tries, w in 1:n
                        j = (t - 1) * n + w
                        lpj = isfinite(lb_b[j]) && isfinite(ll_b[j]) ? betas[w] * ll_b[j] + lb_b[j] : T(-Inf)
                        reference === nothing || (lpj += (one(T) - betas[w]) * (rq_b[j] - rp_b[j]))
                        la = (lpj - lq_b[j]) - (logp[w] - lqc_ind[w])
                        if isfinite(la) && log(rand(rng, T)) < la
                            @views positions[:, w] .= xb[:, j]
                            logp[w] = lpj; lqc_ind[w] = lq_b[j]
                            ind_acc[] += 1
                        end
                    end
                    ind_tries[] += nb_ind
                end
                for _ in 1:(ind_llk === nothing ? independence_tries : 0)
                    xp = proposal.sample(rng, n)
                    if cheap_ind
                        # proposals outside the prior's support are not evaluated (a global proposal can land
                        # anywhere in the box, e.g. at spin magnitudes > 1 where a waveform throws): their column is
                        # replaced by the current state in the one batched `llk!` call, and they are rejected below
                        logprior!(lb_ind, xp)
                        xe = copy(xp)
                        @inbounds for w in 1:n
                            isfinite(lb_ind[w]) || (@views xe[:, w] .= positions[:, w])
                        end
                        llk!(ll_ind, xe)
                        @inbounds for w in 1:n
                            lp_ind[w] = isfinite(lb_ind[w]) && isfinite(ll_ind[w]) ? betas[w] * ll_ind[w] + lb_ind[w] : T(-Inf)
                        end
                    else
                        lpg!(g_ind, lp_ind, xp, trues(n))
                    end
                    proposal.logq_and_grad!(lqp_ind, gq_ind, xp)
                    proposal.logq_and_grad!(lqc_ind, gq_ind, positions)
                    cheap_ind || (nleap += n)                 # (likelihood-only tries are counted in `ind_tries`)
                    for w in 1:n
                        la = (lp_ind[w] - lqp_ind[w]) - (logp[w] - lqc_ind[w])
                        if isfinite(la) && log(rand(rng, T)) < la
                            @views positions[:, w] .= xp[:, w]
                            logp[w] = lp_ind[w]
                            ind_acc[] += 1
                        end
                    end
                    ind_tries[] += n
                end
            end
            if de_tries > 0
                _de_steps!(positions, logp, start, metric, betas, de_xp, de_z, ll_ind, lb_ind, llk!, logprior!, cfg.bounds,
                           de_tries, de_jump, de_acc, de_n, rng)
            end
            (hybrid || mode_jumps) && nuts_rw_moves!(positions, beta)
            chain === nothing || (chain[:, :, k] .= positions)
            logprior! === nothing || base_density!(lb_ind, positions)
            for w in 1:n
                push!(pool, positions[:, w])
                push!(pool_ll, logprior! === nothing ? T(NaN) : (logp[w] - lb_ind[w]) / beta)
            end
            pool_beta[] = beta
            if ndraws === nothing
                # Ladder stages: population step-size update after every draw (Robbins-Monro on log eps
                # toward `cfg.target_accept`; it couples particles only through the population mean,
                # an O(1/N) effect). The recorded beta = 1 phase keeps the step frozen (exact MCMC).
                a = sum(stats.accept_stat) / n
                eps_ *= exp(clamp(T(2) * (a - tgt_accept), T(-1), T(0.5)))
                # Slowest row's RMS displacement in units of the population sd. The MIN over rows
                # matters: rows the likelihood does not constrain (e.g. marginalized phase/distance)
                # move freely and would satisfy an averaged criterion on their own.
                slowest = _slowest_move(move_stat, start, positions, metric)
                (k >= (hybrid ? nuts_max_mutate : max_mutate) || (k >= min_mutate && slowest[1] >= disp_target)) && break
            else
                k >= ndraws && break
            end
        end
        llk!(ll, positions)
        ll[.!isfinite.(ll)] .= T(-Inf)
        acc = acc_sum / nacc
        push!(accept_hist, acc)
        last_move[] = _slowest_move(move_stat, start, positions, metric)
        return k, eps_, nleap, nblock
    end

    # Gradient-free mutation (`moves = :rw`): Gaussian random-walk Metropolis with the population covariance
    # (`metric.Minv = L L'`) as the proposal shape, x' = x + s L z, targeting base(x) + beta * llk(x), where base is the
    # log prior (or log q0 on a reference path; then llk = logL + logprior - logq0, see `_smc_reference_path`). The
    # scale s is shared, jittered by U(0.8, 1.2) per particle and draw (state-independent, so the proposal stays
    # symmetric), and tuned after every ladder draw toward `rw_target_accept`; frozen in the recorded phase.
    # With probability `rw_de` a particle's proposal is instead a differential-evolution step along the difference of
    # two particles of the stage's starting population (fixed during the stage, like the covariance; the pairs (a, b)
    # and (b, a) are equally likely, so the proposal is symmetric): it follows curved ridges and, with the full
    # difference (`rw_de_jump`), jumps between modes, which one global Gaussian cannot.
    # Periodic rows of `cfg.bounds` are wrapped (symmetric: a sum over translates); every other support boundary is a
    # rejection -- reflecting a CORRELATED proposal per coordinate would not be symmetric. Proposals outside the base
    # density's support are not evaluated (their column is replaced by the current state in the one batched `llk!`
    # call per draw, so device closures see a fixed batch shape). `ll` stays exact for the current states throughout,
    # so no re-evaluation at the end. `ndraws`/`chain`: the recorded phase, one stored state every `thin` draws.
    # Returns (draws, scale, log-likelihood evaluations).
    rw_lb = Vector{T}(undef, n); rw_lbp = Vector{T}(undef, n); rw_llp = Vector{T}(undef, n)
    rw_xp = Matrix{T}(undef, nparams, n); rw_z = Matrix{T}(undef, nparams, n)
    rw_lpr = Vector{T}(undef, n)
    function rw_base!(lb, pos)
        logprior!(lb, pos)
        reference === nothing && return lb
        dens.logq!(rw_lpr, pos)
        @inbounds for w in eachindex(lb)
            lb[w] = isfinite(lb[w]) ? rw_lpr[w] : T(-Inf)
        end
        return lb
    end
    # A checkpoint: `v` (the values that the stage loop owns and reassigns, so no closure may capture them) with everything that
    # lives in buffers and Refs. Copies throughout.
    function full_state(v)
        return merge((; nparams, accept_hist=copy(accept_hist), last_move=last_move[], pool=_pool_matrix(pool, nparams, T),
                      pool_ll=copy(pool_ll), pool_beta=pool_beta[],
                      counters=(ind_acc[], ind_tries[], de_acc[], de_n[], mv_acc[], mv_n[], mj_acc[], mj_n[], mj_cols[]),
                      mj_deltas=copy(mj_deltas), mj_tries=mj_tries_ref[], cross=(cross_j[], cross_i[]), da_st=_da_nt(da_st),
                      rng=copy(rng), stage_mix=copy(stage_mix), it_tries=it_ref[], stage_tries=copy(stage_tries),
                      seconds=t_off[] + (time_ns() - t_smc0) / 1e9, mid=nothing), v)
    end
    # `outer`: the stage loop's values, for a checkpoint taken inside this call; `mid0`: the `mid` field of such a checkpoint,
    # to continue from (the draw loop then goes on exactly where it was saved), else `nothing`
    function rw_mutate!(ndraws, thin, chain, positions, ll, logp, metric, scale, beta, proposal, outer, mid0)
        start = mid0 === nothing ? copy(positions) : copy(mid0.start)
        mid0 === nothing ? rw_base!(rw_lb, positions) : copyto!(rw_lb, mid0.lb)
        bounds = cfg.bounds
        acc_sum = zero(T)
        nevals = 0
        k = 0
        p_acc = zero(T); p_ind = (ind_acc[], ind_tries[]); p_mj = (mj_acc[], mj_n[])
        # per-move-type movement / cost of this call (`stage_tries`; observation only: no RNG draws, no state change)
        ds = _DispScale(metric, bounds)
        _reset!(me_rw); _reset!(me_mv); _reset!(me_j); _reset!(me_i)
        e_mv0 = (mv_acc[], mv_n[]); e_j0 = (mj_acc[], mj_n[]); e_i0 = (ind_acc[], ind_tries[])
        itries = it_ref[]
        if mid0 !== nothing
            mid0.thin == thin || throw(ArgumentError("resume: saved with $(mid0.thin) draws per recorded state, not $thin"))
            k = mid0.k; scale = mid0.scale; acc_sum = mid0.acc_sum; nevals = mid0.nevals
            p_acc = mid0.p_acc; p_ind = mid0.p_ind; p_mj = mid0.p_mj
            e_mv0, e_j0, e_i0 = mid0.e0
            for (m, f) in zip((me_rw, me_mv, me_j, me_i), mid0.me), q in fieldnames(_MoveEff)
                setfield!(m, q, getfield(f, q))
            end
            if ndraws !== nothing
                nrec_ref[] = size(mid0.chain, 3)
                nrec_ref[] < ndraws || throw(ArgumentError("resume: the checkpoint holds $(nrec_ref[]) recorded states, nfinal is $ndraws"))
                copyto!(view(chain, :, :, 1:nrec_ref[]), mid0.chain)
                append!(rec_seconds, mid0.rec_seconds); append!(rec_accept, mid0.rec_accept); append!(ess_trace, mid0.ess_trace)
            end
        end
        while true
            k += 1
            t_rw = time_ns(); cc_rw = da_st.cheap_cols; fc_rw = da_st.full_cols
            if da_rw
                # (`da_rw`) the surrogate of the current states, kept up to date by every DA step of this draw
                t1 = time_ns()
                da_llk(da_sc, positions)
                da_st.cheap_calls += 1; da_st.cheap_cols += n
                @inbounds for w in 1:n
                    isfinite(da_sc[w]) || (da_sc[w] = ll[w])
                end
                tacc!(:da, t1)
            end
            randn!(rng, rw_z)
            mul!(rw_xp, LowerTriangular(metric.L), rw_z)
            @inbounds for w in 1:n
                s = scale * (T(0.8) + T(0.4) * rand(rng, T))
                if rw_de > 0 && rand(rng, T) < rw_de
                    # differential evolution: s/sqrt(2) (x_a - x_b) (the same size as s L z), or the whole difference
                    # (a jump between modes) with probability `rw_de_jump`, plus a 1% Gaussian jitter
                    a = rand(rng, 1:n); b = rand(rng, 1:n-1); b += b >= a
                    g = rand(rng, T) < rw_de_jump ? one(T) : s / sqrt(T(2))
                    for r in 1:nparams
                        dd = start[r, a] - start[r, b]
                        if bounds !== nothing && bounds.periodic[r]
                            P = bounds.hi[r] - bounds.lo[r]
                            dd -= P * round(dd / P)
                        end
                        x = positions[r, w] + g * dd + T(0.01) * s * rw_xp[r, w]
                        if bounds !== nothing && bounds.periodic[r]
                            x = bounds.lo[r] + mod(x - bounds.lo[r], bounds.hi[r] - bounds.lo[r])
                        end
                        rw_xp[r, w] = x
                    end
                    continue
                end
                for r in 1:nparams
                    x = positions[r, w] + s * rw_xp[r, w]
                    if bounds !== nothing && bounds.periodic[r]
                        x = bounds.lo[r] + mod(x - bounds.lo[r], bounds.hi[r] - bounds.lo[r])
                    end
                    rw_xp[r, w] = x
                end
            end
            t1 = time_ns(); rw_base!(rw_lbp, rw_xp); tacc!(:base, t1)
            @inbounds for w in 1:n
                isfinite(rw_lbp[w]) || (@views rw_xp[:, w] .= positions[:, w])
            end
            nacc = 0
            if da_rw
                t1 = time_ns(); fc0 = da_st.full_cols
                d2_ref[] = 0.0
                nacc = _da_batch_step!(positions, ll, rw_lb, da_sc, rw_xp, rw_lbp, beta, da_llk, da_full!, da_scb, da_pass,
                                       da_s1u, da_st, rng; disp=ds, d2=d2_ref)
                me_rw.esjd += d2_ref[]
                nevals += da_st.full_cols - fc0
                tacc!(:da, t1)
            else
                t1 = time_ns(); llk!(rw_llp, rw_xp); tacc!(:llk, t1)
                nevals += n
                @inbounds for w in 1:n
                    (isfinite(rw_lbp[w]) && isfinite(rw_llp[w])) || continue
                    lpn = rw_lbp[w] + beta * rw_llp[w]
                    lpc = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
                    if !isfinite(lpc) || log(rand(rng, T)) < lpn - lpc
                        me_rw.esjd += _disp2(ds, positions, w, view(rw_xp, :, w))
                        @views positions[:, w] .= rw_xp[:, w]
                        ll[w] = rw_llp[w]; rw_lb[w] = rw_lbp[w]
                        nacc += 1
                    end
                end
            end
            acc_sum += nacc
            me_rw.sec += (time_ns() - t_rw) / 1e9
            me_rw.cols += da_rw ? da_st.full_cols - fc_rw : n
            me_rw.ccols += da_st.cheap_cols - cc_rw
            for move! in rw_moves
                # caller-supplied symmetric proposals (docstring), plain MH against base + beta llk
                t_mv = time_ns(); cc_mv = da_st.cheap_cols; fc_mv = da_st.full_cols
                t1 = time_ns(); move!(rw_xp, positions, rng); tacc!(:moves, t1)
                t1 = time_ns(); rw_base!(rw_lbp, rw_xp); tacc!(:base, t1)
                @inbounds for w in 1:n
                    isfinite(rw_lbp[w]) || (@views rw_xp[:, w] .= positions[:, w])
                end
                mv_n[] += n
                rec = _wants_record(move!) ? _moved_mask(rw_xp, positions, rw_lbp) : nothing
                if !_any_moved(rw_xp, positions, rw_lbp)                # a no-op proposal: no likelihood call
                    me_mv.sec += (time_ns() - t_mv) / 1e9
                    continue
                end
                if da_rw
                    t1 = time_ns(); fc0 = da_st.full_cols
                    d2_ref[] = 0.0
                    mv_acc[] += _da_batch_step!(positions, ll, rw_lb, da_sc, rw_xp, rw_lbp, beta, da_llk, da_full!, da_scb,
                                                da_pass, da_s1u, da_st, rng; disp=ds, d2=d2_ref)
                    me_mv.esjd += d2_ref[]
                    nevals += da_st.full_cols - fc0
                    tacc!(:da, t1)
                    rec === nothing || _record_move!(move!, rec, rw_xp, positions)
                    me_mv.sec += (time_ns() - t_mv) / 1e9
                    me_mv.cols += da_st.full_cols - fc_mv; me_mv.ccols += da_st.cheap_cols - cc_mv
                    continue
                end
                t1 = time_ns(); llk!(rw_llp, rw_xp); tacc!(:llk, t1)
                nevals += n
                @inbounds for w in 1:n
                    (isfinite(rw_lbp[w]) && isfinite(rw_llp[w])) || continue
                    lpn = rw_lbp[w] + beta * rw_llp[w]
                    lpc = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
                    if !isfinite(lpc) || log(rand(rng, T)) < lpn - lpc
                        me_mv.esjd += _disp2(ds, positions, w, view(rw_xp, :, w))
                        @views positions[:, w] .= rw_xp[:, w]
                        ll[w] = rw_llp[w]; rw_lb[w] = rw_lbp[w]
                        mv_acc[] += 1
                    end
                end
                rec === nothing || _record_move!(move!, rec, rw_xp, positions)
                me_mv.sec += (time_ns() - t_mv) / 1e9; me_mv.cols += n
            end
            if da_on && ((mode_jumps && !isempty(mj_deltas)) || proposal !== nothing)
                # delayed acceptance (`_da_tries!`): the same jump tries then independence tries, screened by the
                # surrogate; one surrogate call for the current states first (they moved in the RW / rw_moves steps)
                t1 = time_ns()
                if !da_rw                             # (with `da_rw` the tracked values are current)
                    da_llk(da_sc, positions)
                    da_st.cheap_calls += 1; da_st.cheap_cols += n
                    @inbounds for w in 1:n
                        isfinite(da_sc[w]) || (da_sc[w] = ll[w])
                    end
                end
                tj0, aj0, ti0, ai0, fc0 = da_st.tries_j, da_st.acc_j, da_st.tries_i, da_st.acc_i, da_st.full_cols
                cj0, ci0 = da_st.cross_j, da_st.cross_i
                ccj0, cci0, fcj0, fci0 = da_st.cheap_cols_j, da_st.cheap_cols_i, da_st.full_cols_j, da_st.full_cols_i
                fill!(da_d2, 0.0); fill!(da_dsec, 0.0)
                _da_tries!(positions, ll, rw_lb, da_sc, lqc_ind, beta, mode_jumps ? mj_tries_ref[] : 0,
                           itries, mj_deltas, jrows, cfg.bounds, T(mode_jump_scale[1]),
                           T(mode_jump_scale[2]), proposal, rw_base!, da_llk, da_full!, da_batch, da_buf, da_st, rng;
                           label=lab_ref[], disp=ds, d2=da_d2, dsec=da_dsec)
                mj_n[] += da_st.tries_j - tj0; mj_acc[] += da_st.acc_j - aj0
                ind_tries[] += da_st.tries_i - ti0; ind_acc[] += da_st.acc_i - ai0
                cross_j[] += da_st.cross_j - cj0; cross_i[] += da_st.cross_i - ci0
                nevals += da_st.full_cols - fc0
                tacc!(:da, t1)
                # per-kind cost: the calls `_da_tries!` timed, split by their columns; the rest (the current states'
                # surrogate refresh above, host-side scheduling) split by the kinds' tries
                dtj, dti = da_st.tries_j - tj0, da_st.tries_i - ti0
                fj = dtj + dti > 0 ? dtj / (dtj + dti) : 0.5
                rest = max((time_ns() - t1) / 1e9 - da_dsec[1] - da_dsec[2], 0.0)
                me_j.sec += da_dsec[1] + fj * rest; me_i.sec += da_dsec[2] + (1 - fj) * rest
                me_j.esjd += da_d2[1]; me_i.esjd += da_d2[2]
                me_j.cols += da_st.full_cols_j - fcj0; me_i.cols += da_st.full_cols_i - fci0
                ref_cols = da_rw ? 0 : n
                me_j.ccols += da_st.cheap_cols_j - ccj0 + fj * ref_cols
                me_i.ccols += da_st.cheap_cols_i - cci0 + (1 - fj) * ref_cols
            else
                if mode_jumps && !isempty(mj_deltas)
                    # learned mode jumps on base + beta llk; `ll` / `rw_lb` updated in place
                    @inbounds for w in 1:n
                        mv_cur[w] = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
                    end
                    labf = lab_ref[]
                    labf === nothing || (@inbounds for w in 1:n; lab_before[w] = labf(view(positions, :, w)); end)
                    t_j = time_ns(); c_j = mj_cols[]; d2_ref[] = 0.0
                    mode_jump!(positions, mv_cur, ll, rw_lb, beta; disp=ds)
                    me_j.sec += (time_ns() - t_j) / 1e9; me_j.cols += mj_cols[] - c_j; me_j.esjd += d2_ref[]
                    labf === nothing || (@inbounds for w in 1:n
                        mj_moved[w] && (cross_j[] += labf(view(positions, :, w)) != lab_before[w])
                    end)
                end
                if proposal !== nothing
                    # online-proposal independence MH (`independence_tries` per draw), as in `mutate!`
                    labf = lab_ref[]
                    if labf !== nothing
                        fill!(lab_moved, false)
                        @inbounds for w in 1:n; lab_before[w] = labf(view(positions, :, w)); end
                    end
                    t_i = time_ns()
                    if ind_llk !== nothing
                        xb = ind_batch!(proposal, positions, itries)
                        nevals += itries * n; me_i.cols += itries * n
                        @inbounds for t in 1:itries, w in 1:n
                            j = (t - 1) * n + w
                            (isfinite(lb_b[j]) && isfinite(ll_b[j])) || continue
                            # (reference path: base log q0, llk logL + logprior_ref - logq0, as `rw_base!` / `llk!`)
                            lbj = reference === nothing ? lb_b[j] : rq_b[j]
                            llj = reference === nothing ? ll_b[j] : ll_b[j] + rp_b[j] - rq_b[j]
                            lpn = lbj + beta * llj
                            lpc = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
                            if !isfinite(lpc) || log(rand(rng, T)) < (lpn - lq_b[j]) - (lpc - lqc_ind[w])
                                me_i.esjd += _disp2(ds, positions, w, view(xb, :, j))
                                @views positions[:, w] .= xb[:, j]
                                ll[w] = llj; rw_lb[w] = lbj; lqc_ind[w] = lq_b[j]
                                ind_acc[] += 1
                            end
                        end
                        ind_tries[] += itries * n
                    end
                    for _ in 1:(ind_llk === nothing ? itries : 0)
                        t1 = time_ns(); xp = proposal.sample(rng, n); tacc!(:flow_sample, t1)
                        t1 = time_ns(); rw_base!(lb_ind, xp); tacc!(:base, t1)
                        @inbounds for w in 1:n
                            isfinite(lb_ind[w]) || (@views xp[:, w] .= positions[:, w])
                        end
                        t1 = time_ns(); llk!(ll_ind, xp); tacc!(:llk, t1)
                        nevals += n; me_i.cols += n
                        t1 = time_ns()
                        proposal.logq_and_grad!(lqp_ind, gq_ind, xp)
                        proposal.logq_and_grad!(lqc_ind, gq_ind, positions)
                        tacc!(:flow_logq, t1)
                        @inbounds for w in 1:n
                            (isfinite(lb_ind[w]) && isfinite(ll_ind[w])) || continue
                            lpn = lb_ind[w] + beta * ll_ind[w]
                            lpc = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
                            if !isfinite(lpc) || log(rand(rng, T)) < (lpn - lqp_ind[w]) - (lpc - lqc_ind[w])
                                me_i.esjd += _disp2(ds, positions, w, view(xp, :, w))
                                @views positions[:, w] .= xp[:, w]
                                ll[w] = ll_ind[w]; rw_lb[w] = lb_ind[w]
                                ind_acc[] += 1; lab_moved[w] = true
                            end
                        end
                        ind_tries[] += n
                    end
                    me_i.sec += (time_ns() - t_i) / 1e9
                    labf === nothing || (@inbounds for w in 1:n
                        lab_moved[w] && (cross_i[] += labf(view(positions, :, w)) != lab_before[w])
                    end)
                end
            end
            if online_proposal !== nothing && ndraws === nothing
                for w in 1:n
                    push!(pool, positions[:, w])
                    push!(pool_ll, ll[w])
                end
                pool_beta[] = beta
            end
            if ndraws === nothing
                scale *= exp(clamp(T(nacc) / n - T(rw_target_accept), T(-1), T(0.5)))
                slowest = _slowest_move(move_stat, start, positions, metric)
                (k >= max_mutate || (k >= min_mutate && slowest[1] >= disp_target)) && break
            else
                if k % thin == 0
                    mrec = k ÷ thin
                    chain[:, :, mrec] .= positions
                    nrec_ref[] = mrec
                    length(rec_seconds) < mrec && push!(rec_seconds, t_off[] + (time_ns() - t_smc0) / 1e9)
                    if length(rec_accept) < mrec
                        di = ind_tries[] - p_ind[2]; dj = mj_n[] - p_mj[2]
                        push!(rec_accept, (Float64((acc_sum - p_acc) / (thin * n)),
                                           di > 0 ? Float64((ind_acc[] - p_ind[1]) / di) : NaN,
                                           dj > 0 ? Float64((mj_acc[] - p_mj[1]) / dj) : NaN))
                    end
                    p_acc = acc_sum; p_ind = (ind_acc[], ind_tries[]); p_mj = (mj_acc[], mj_n[])
                    # `final_ess_target`: stop once the pooled ESS of every checked row reaches the target (checked
                    # every `final_ess_check` stored states; the kernel itself is unchanged). `final_ess_mode_row`:
                    # the ESS within the modes split by the sign of that row
                    if final_ess_target !== nothing && mrec % final_ess_check == 0 && mrec < ndraws
                        ess_plain = T(Inf); ess_wm = T(Inf)
                        side = final_ess_mode_row === nothing ? nothing :
                               permutedims(view(chain, final_ess_mode_row, :, 1:mrec) .> 0)
                        for r in (final_ess_rows === nothing ? (1:nparams) : final_ess_rows)
                            d = permutedims(chain[r, :, 1:mrec])
                            er = _smc_ess_pooled(d)
                            isfinite(er) && (ess_plain = min(ess_plain, er))
                            if side !== nothing
                                ew = _smc_ess_within_mode(d, side)
                                isfinite(ew) && (ess_wm = min(ess_wm, ew))
                            end
                        end
                        push!(ess_trace, (Float64(mrec), Float64(ess_plain), side === nothing ? NaN : Float64(ess_wm)))
                        ess_min = side === nothing ? ess_plain : ess_wm
                        if isfinite(ess_min) && ess_min >= final_ess_target
                            ess_stop_ref[] = ess_min
                            break
                        end
                    end
                end
                k >= ndraws * thin && break
            end
            if control !== nothing
                # `control`: between two draws everything the rest of the call reads is in `outer`, the buffers and `mid`
                act = control((; phase=ndraws === nothing ? :stage : :final, outer.stage, beta, draw=k, stored=nrec_ref[]))
                fin = act === :finish && ndraws !== nothing && nrec_ref[] >= 4
                if act === :save || act === :stop || fin
                    checkpoint(merge(full_state(outer), (; positions=copy(positions), ll=copy(ll),
                        mid=(; phase=ndraws === nothing ? :stage : :final, k, thin, start=copy(start), lb=copy(rw_lb), scale, acc_sum,
                             nevals, p_acc, p_ind, p_mj, e0=(e_mv0, e_j0, e_i0),
                             me=map(m -> NamedTuple{fieldnames(_MoveEff)}(Tuple(getfield(m, q) for q in fieldnames(_MoveEff))),
                                    (me_rw, me_mv, me_j, me_i)),
                             cross0=outer.cross0, chain=ndraws === nothing ? nothing : chain[:, :, 1:nrec_ref[]],
                             rec_seconds=copy(rec_seconds), rec_accept=copy(rec_accept), ess_trace=copy(ess_trace)))))
                end
                act === :stop && throw(SMCStopped(outer.stage, beta, k, nrec_ref[]))
                fin && (early_ref[] = true; break)
            end
        end
        @inbounds for w in 1:n
            logp[w] = isfinite(ll[w]) ? rw_lb[w] + beta * ll[w] : T(-Inf)
        end
        me_rw.tries = k * n; me_rw.acc = round(Int, acc_sum)
        me_mv.tries = mv_n[] - e_mv0[2]; me_mv.acc = mv_acc[] - e_mv0[1]
        me_j.tries = mj_n[] - e_j0[2]; me_j.acc = mj_acc[] - e_j0[1]
        me_i.tries = ind_tries[] - e_i0[2]; me_i.acc = ind_acc[] - e_i0[1]
        push!(accept_hist, acc_sum / (k * n))
        last_move[] = _slowest_move(move_stat, start, positions, metric)
        return k, scale, nevals
    end

    # Resume from a `checkpoint` state (a stage boundary, or inside a stage / the recorded phase: `mid`): everything the rest of the
    # run reads, including the RNG.
    mid = nothing
    if resume !== nothing
        r = resume
        (r.nparams == nparams && size(r.positions, 2) == n) || throw(ArgumentError("resume: a checkpoint of another problem"))
        stage = r.stage; beta = r.beta; beta_ref[] = beta; positions = r.positions; ll = r.ll; ancestor = r.ancestor
        logZ = r.logZ; schedule = r.schedule; metric = r.metric; eps_ = r.eps_; nuts_eps = r.nuts_eps
        nuts_started = r.nuts_started; lat_eps = r.lat_eps; x_set = r.x_set; stage_latent = r.stage_latent; hsteps = r.hsteps
        total_ll = r.total_ll; total_leap = r.total_leap; block_evals = r.block_evals; last_k = r.last_k
        append!(accept_hist, r.accept_hist); last_move[] = r.last_move
        append!(pool, Vector{T}[r.pool[:, j] for j in axes(r.pool, 2)]); append!(pool_ll, r.pool_ll); pool_beta[] = r.pool_beta
        ind_acc[] = r.counters[1]; ind_tries[] = r.counters[2]; de_acc[] = r.counters[3]; de_n[] = r.counters[4]
        mv_acc[] = r.counters[5]; mv_n[] = r.counters[6]; mj_acc[] = r.counters[7]; mj_n[] = r.counters[8]; mj_cols[] = r.counters[9]
        append!(mj_deltas, r.mj_deltas)
        mix_f = r.mix_f; append!(stage_mix, r.stage_mix)
        it_ref[] = r.it_tries; append!(stage_tries, r.stage_tries)
        t_off[] = r.seconds; mid = r.mid
        if r.has_proposal
            resume_proposal === nothing || (proposal = resume_proposal())
            (mid !== nothing && proposal === nothing) &&
                throw(ArgumentError("resume: saved inside a stage with an online proposal, which needs `resume_proposal`"))
        end
        mj_tries_ref[] = r.mj_tries; cross_j[] = r.cross[1]; cross_i[] = r.cross[2]
        for f in fieldnames(_DAStats)
            setfield!(da_st, f, getfield(r.da_st, f))
        end
        copy!(rng, r.rng)
    end
    while beta < one(T) || (mid !== nothing && mid.phase === :stage)
        empty!(prof); t_stage = time_ns()
        # continuing inside a stage (`resume`): its weights, resampling, metric and proposal are already in the state
        smid = mid; mid = nothing
        if smid === nothing
            stage += 1
            stage > max_stages && throw(ErrorException("smc_sample: exceeded max_stages=$max_stages (beta=$beta)"))
            any(isfinite, ll) || throw(ErrorException("smc_sample: no particle has a finite log-likelihood"))
            # `mix_coupling`: after a capped, unmixed stage the next increment keeps more conditional ESS (see the docstring)
            rho = mix_coupling ? one(T) - (one(T) - T(target_cess)) * mix_f : T(target_cess)
            beta_new = _next_beta(ll, beta, rho)
            # `final_ess`: a stage that would stop short of beta = 1 -- in a hybrid, only once the NUTS stages
            # begin -- goes straight to 1 when the incremental weights' ESS / N there is still >= final_ess: no short last
            # stage (a NUTS stage costs about the same number of draws whatever its beta step)
            if final_ess !== nothing && beta_new < one(T) && (!hybrid || beta_new >= nuts_beta) &&
               (!mix_coupling || mix_f >= one(T)) &&
               _normalized_weights((one(T) - beta) .* ll)[2] >= T(final_ess)
                beta_new = one(T)
            end
            max_beta_step === nothing || (beta_new = min(beta_new, beta + T(max_beta_step)))
            if persistent
                # Persistent sampling (Karamanis et al. 2025): resample from ALL stored populations, weighted by
                # multiple importance sampling against the equal mixture of their targets pi_s ∝ p0 L^beta_s / Z_s
                # (p0 = prior or reference; it cancels): w ∝ exp(beta_new r) / mean_s exp(beta_s r - log Z_s).
                push!(ps_pos, copy(positions)); push!(ps_r, copy(ll)); push!(ps_beta, beta); push!(ps_logZ, logZ)
                push!(ps_anc, copy(ancestor))
                Xp = reduce(hcat, ps_pos); Rp = reduce(vcat, ps_r); Ap = reduce(vcat, ps_anc)
                S = length(ps_beta)
                logw = similar(Rp)
                terms = Vector{T}(undef, S)
                for i in eachindex(Rp)
                    if isfinite(Rp[i])
                        for j in 1:S
                            terms[j] = ps_beta[j] * Rp[i] - ps_logZ[j]
                        end
                        logw[i] = beta_new * Rp[i] - (_logsumexp(terms) - log(T(S)))
                    else
                        logw[i] = T(-Inf)
                    end
                end
                logZ = _logsumexp(logw) - log(T(length(logw)))
                W, _ = _normalized_weights(logw)
                metric = _smc_metric(Xp, _metric_weights(W, Rp, metric_core), dense, mass_blocks, metric)
                idx = _systematic_resample_n(rng, W, n)
                positions = Xp[:, idx]
                ll = Rp[idx]
                ancestor = Ap[idx]
            else
                logw = (beta_new - beta) .* ll
                logZ += _logsumexp(logw) - log(T(n))
                W, _ = _normalized_weights(logw)
                metric = _smc_metric(positions, _metric_weights(W, ll, metric_core), dense, mass_blocks, metric)
                idx = _systematic_resample(rng, W)
                positions = positions[:, idx]
                ll = ll[idx]
                ancestor = ancestor[idx]
            end
            beta = beta_new
            beta_ref[] = beta
            # (a hybrid: its NUTS stages only -- the toy showed no gain for RW moves, and an early gradient call would take
            # the GPU stack reservation while the RW stages' wide value-only closure is still alive, `smc_ind_release`)
            if hessian_metric > 0 && lpg! !== nothing && (!hybrid || beta >= nuts_beta)
                fill!(betas, beta)
                metric, nh = _hessian_metric(metric, positions, ll, lpg!, hessian_metric, dense; select=hessian_select)
                total_leap += nh
            end
            if online_proposal !== nothing && !online_nuts && hybrid && beta_new >= nuts_beta
                # (`online_nuts = false`: no online proposal -- and no fit -- in a hybrid's NUTS stages)
                proposal = nothing
            elseif online_proposal !== nothing && !isempty(pool)
                # the previous stage's mutation states, weighted to this stage's beta (see `_online_build`)
                t1 = time_ns()
                proposal = something(_online_build(online_proposal, pool, pool_ll, beta - pool_beta[], online_pool_max, rng),
                                     Some(proposal))
                tacc!(:flow_fit, t1)
            end
            push!(schedule, beta)
        end
        stage_rec = nothing                   # (this RW stage's `stage_tries` record, for the callback)
        if rw && (!hybrid || beta < nuts_beta)
            smid === nothing && (empty!(pool); empty!(pool_ll))
            # adaptive jump frequency: this stage's tail labeler (from the resampled population) and counters
            mode_jump_adapt === nothing ||
                (lab_ref[] = _tail_labeler(mj_tailq, smid === nothing ? positions : smid.start, T(maximum(mode_jump_tail_frac))))
            sj_tries, (sj_cross, si_cross) = smid === nothing ? (mj_n[], (cross_j[], cross_i[])) : (smid.e0[2][2], smid.cross0)
            jt_used, it_used = mj_tries_ref[], it_ref[]
            k, eps_, nl = rw_mutate!(nothing, 1, nothing, positions, ll, logp, metric, eps_, beta, proposal,
                                     (; stage, beta, ancestor=copy(ancestor), logZ, schedule=copy(schedule), metric, eps_, nuts_eps,
                                      nuts_started, lat_eps, x_set, stage_latent, hsteps, total_ll, total_leap, block_evals, last_k,
                                      mix_f, has_proposal=online_proposal !== nothing && proposal !== nothing, cross0=(sj_cross, si_cross)), smid)
            total_ll += nl; last_k = k
            if mode_jump_adapt !== nothing && lab_ref[] !== nothing && mj_n[] > sj_tries
                # next stage's tries (fixed during it): enough jump tries per draw for `target` label-changing moves
                # per particle and draw on top of what the independence moves already made, in [tmin, mode_jump_tries]
                uj = (cross_j[] - sj_cross) / (mj_n[] - sj_tries)
                rf = (cross_i[] - si_cross) / (k * n)
                need = T(mode_jump_adapt[2]) - rf
                mj_tries_ref[] = need <= 0 || uj <= 0 ? Int(mode_jump_adapt[1]) :
                                 clamp(ceil(Int, need / uj), Int(mode_jump_adapt[1]), mode_jump_tries)
            end
            if adapt_tries
                # `adapt_tries`: next stage's global tries (fixed during it) from each type's movement per cost against the
                # RW step's; the jumps only without `mode_jump_adapt` (which then sets them from the label changes)
                e_rw = _move_eff(me_rw, eff_cost, eff_cheap); fac = Float64(adapt_tries_factor)
                (mode_jumps && mode_jump_adapt === nothing) &&
                    (mj_tries_ref[] = _adapt_try_count(mj_tries_ref[], min(adapt_tries_min, mode_jump_tries), mode_jump_tries,
                                                       _move_eff(me_j, eff_cost, eff_cheap), e_rw, fac))
                online_proposal !== nothing &&
                    (it_ref[] = _adapt_try_count(it_ref[], min(adapt_tries_min, independence_tries), independence_tries,
                                                 _move_eff(me_i, eff_cost, eff_cheap), e_rw, fac))
            end
            push!(stage_tries, tries_rec(beta, false, k, jt_used, it_used))
            stage_rec = stage_tries[end]
        else
            t1 = time_ns()
            um, nh2 = spin_umetric(positions, ll, beta)
            total_leap += nh2
            kern, keps, hsteps = stage_kernel(proposal, positions, metric, beta, spin_map === nothing ?
                                              (x_set ? nuts_eps : nothing) : (nuts_started ? lat_eps : nothing), um)
            nuts_started = true
            k, keps, nl, nb = mutate!(nothing, nothing, positions, ll, metric, keps, beta, proposal, kern)
            tacc!(:nuts, t1)
            kern.latent ? (lat_eps = keps) : (nuts_eps = keps; x_set = true)
            stage_latent = kern.latent
            total_leap += nl; block_evals += nb; total_ll += n
        end
        # mixing of this stage: capped at its draw limit with the slowest row short of disp_target -> f < 1
        let cap = (rw && (!hybrid || beta < nuts_beta)) ? max_mutate : (hybrid ? nuts_max_mutate : max_mutate),
            fm = last_move[][1] / T(disp_target)
            push!(stage_mix, (; beta=Float64(beta), draws=k, cap, move=Float64(fm), row=last_move[][2]))
            mix_f = (k >= cap && isfinite(fm) && fm < one(T)) ? clamp(fm, T(mix_floor), one(T)) : one(T)
        end
        mj_added = (0, 0)
        if mode_jumps && beta >= mode_jump_learn_beta
            # learn from this stage's population; the next stage (and the recorded phase) uses the grown set
            t1 = time_ns()
            ka, kc = mode_jump_learn === :tails ? (0, 0) :
                     _mode_jump_learn!(mj_deltas, positions, jrows, cfg.bounds, mode_jump_k, T(mode_jump_min_cell), rng)
            ta, tq = mode_jump_learn === :kmeans ? (0, 0) :
                     _mode_jump_tails!(mj_deltas, positions, jrows, cfg.bounds, mj_tailq, T.(mode_jump_tail_frac),
                                       mode_jump_tail_min, mj_npcs)
            mj_added = (ka + ta, kc + tq)
            tacc!(:jump_learn, t1)
        end
        callback === nothing || callback(stage, (; beta, logZ, ndraws=k,
                                                 step_size=nuts_started ? (stage_latent ? lat_eps : nuts_eps) : eps_,
                                                 nuts=nuts_started, latent=stage_latent, heuristic_steps=hsteps,
                                                 accept=accept_hist[end], total_leap, total_ll,
                                                 slowest_move=last_move[][1], slowest_row=last_move[][2], block_evals,
                                                 independence_accept=ind_tries[] == 0 ? T(NaN) : ind_acc[] / ind_tries[],
                                                 de_accept=de_n[] == 0 ? T(NaN) : de_acc[] / de_n[],
                                                 move_accept=mv_n[] == 0 ? T(NaN) : mv_acc[] / mv_n[],
                                                 mode_jump_accept=mj_n[] == 0 ? T(NaN) : mj_acc[] / mj_n[],
                                                 mode_jumps=length(mj_deltas), mode_jumps_added=mj_added[1],
                                                 mode_jump_cells=mj_added[2], mode_jump_evals=mj_cols[],
                                                 mode_jump_tries=mj_tries_ref[], jump_cross=cross_j[], ind_cross=cross_i[],
                                                 independence_tries=it_ref[],
                                                 # this RW stage's per-move-type movement / cost and the next stage's
                                                 # tries (`nothing` after a NUTS stage)
                                                 tries=stage_rec,
                                                 da=da_on ? _da_nt(da_st) : nothing,
                                                 unique=length(unique(ancestor)), positions, ll, mix=stage_mix[end],
                                                 # (read-only: this stage's mutation states, the training pool of the next
                                                 # stage's online proposal, with their log-likelihoods and beta)
                                                 pool, pool_ll, pool_beta=pool_beta[],
                                                 mix_next=mix_coupling ? mix_f : T(NaN),
                                                 time_split=merge(copy(prof), Dict(:total => (time_ns() - t_stage) / 1e9))))
        # `stage_hook(stage, positions, ll, beta)` returning true: the likelihood itself changed (relative binning
        # re-centred on a new fiducial). The target goes from p L^beta to p L'^beta, one more valid step of the sequence:
        # weights beta (ll' - ll), and the evidence stays that of the current target. Always resampled, so `ll` stays
        # exact for equal-weight particles (near-uniform weights: systematic resampling adds little noise).
        if stage_hook !== nothing && stage_hook(stage, positions, ll, beta) === true
            llr = Vector{T}(undef, n)
            llk!(llr, positions)
            llr[.!isfinite.(llr)] .= T(-Inf)
            total_ll += n
            logw = @. ifelse(isfinite(ll) & isfinite(llr), beta * (llr - ll), T(-Inf))
            logZ += _logsumexp(logw) - log(T(n))
            W, _ = _normalized_weights(logw)
            idx = _systematic_resample(rng, W)
            positions = positions[:, idx]
            ll = llr[idx]
            ancestor = ancestor[idx]
            empty!(pool); empty!(pool_ll)     # (states of the old target: the next stage keeps its proposal)
        end
        # `coord_hook`: new sampled coordinates for the same target (population, proposal pool, mode-jump vectors)
        if coord_hook !== nothing
            cmap = coord_hook(stage, positions, ll, beta)
            if cmap !== nothing
                cmap.positions!(positions)
                for v in pool
                    cmap.positions!(reshape(v, :, 1))
                end
                if haskey(cmap, :delta!)
                    for d in mj_deltas
                        cmap.delta!(d)
                    end
                end
            end
        end
        # `checkpoint(state)` at the stage boundary; `resume = state` continues from it (same RNG stream, same results).
        act = control === nothing ? :go : control((; phase=:boundary, stage, beta, draw=k, stored=0))
        if checkpoint !== nothing
            checkpoint(full_state((; stage, beta, positions=copy(positions), ll=copy(ll), ancestor=copy(ancestor), logZ,
                                   schedule=copy(schedule), metric, eps_, nuts_eps, nuts_started, lat_eps, x_set, stage_latent, hsteps,
                                   total_ll, total_leap, block_evals, last_k, mix_f, has_proposal=online_proposal !== nothing && proposal !== nothing)))
        end
        act === :stop && throw(SMCStopped(stage, beta, k, 0))
    end
    if mid === nothing                    # (continuing inside the recorded phase: proposal and metric are in the state)
        if online_proposal !== nothing && !isempty(pool) && (online_nuts || !hybrid)
            proposal = something(_online_build(online_proposal, pool, pool_ll, beta - pool_beta[], online_pool_max, rng),
                                 Some(proposal))
        end
        # Final metric from the equilibrated beta = 1 cloud, then the recorded sampling phase.
        metric = _smc_metric(positions, _metric_weights(fill(one(T) / n, n), ll, metric_core), dense, mass_blocks, metric)
        if hessian_metric > 0 && lpg! !== nothing
            fill!(betas, beta)
            metric, nh = _hessian_metric(metric, positions, ll, lpg!, hessian_metric, dense; select=hessian_select)
            total_leap += nh
        end
    end
    chain = Array{T}(undef, nparams, n, max(nfinal, 1))
    if nfinal > 0 && rw && !hybrid
        # One recorded state every `rw_thin` draws (default: the last ladder stage's draw count, i.e. about
        # `disp_target` population sds of movement between recorded states).
        mode_jump_adapt === nothing ||
            (lab_ref[] = _tail_labeler(mj_tailq, mid === nothing ? positions : mid.start, T(maximum(mode_jump_tail_frac))))
        jt_used, it_used = mj_tries_ref[], it_ref[]
        kf, _, nl = rw_mutate!(nfinal, max(something(rw_thin, last_k), 1), chain, positions, ll, logp, metric, eps_, beta,
                               proposal, (; stage, beta, ancestor=copy(ancestor), logZ, schedule=copy(schedule), metric, eps_, nuts_eps,
                                          nuts_started, lat_eps, x_set, stage_latent, hsteps, total_ll, total_leap, block_evals, last_k,
                                          mix_f, has_proposal=online_proposal !== nothing && proposal !== nothing, cross0=(cross_j[], cross_i[])), mid)
        total_ll += nl
        # (the recorded phase runs with the last stage's tries: not adapted within it)
        push!(stage_tries, tries_rec(beta, true, kf, jt_used, it_used))
        0 < nrec_ref[] < nfinal && (chain = chain[:, :, 1:nrec_ref[]])
    elseif nfinal > 0
        # (also a hybrid whose ladder ended below nuts_beta)
        um, nh2 = spin_umetric(positions, ll, beta)
        total_leap += nh2
        kern, keps, _ = stage_kernel(proposal, positions, metric, beta, spin_map === nothing ?
                                     (x_set ? nuts_eps : nothing) : (nuts_started ? lat_eps : nothing), um)
        final_max_treedepth === nothing ||
            (kern = merge(kern, (; cfg=_with_max_treedepth(kern.cfg, Int(final_max_treedepth)))))
        nuts_started = true
        _, _, nl, nb = mutate!(nfinal, chain, positions, ll, metric, keps, beta, proposal, kern)
        kern.latent ? (lat_eps = keps) : (nuts_eps = keps)
        total_leap += nl; block_evals += nb; total_ll += n
    end
    nfinal == 0 && (chain[:, :, 1] .= positions)
    return (; positions, ll, logp, logZ, beta_schedule=schedule, chain, nstages=stage, block_evals,
            independence_accept=ind_tries[] == 0 ? T(NaN) : ind_acc[] / ind_tries[],
            de_accept=de_n[] == 0 ? T(NaN) : de_acc[] / de_n[],
            move_accept=mv_n[] == 0 ? T(NaN) : mv_acc[] / mv_n[],
            mode_jump_accept=mj_n[] == 0 ? T(NaN) : mj_acc[] / mj_n[], mode_jumps=length(mj_deltas),
            mode_jump_evals=mj_cols[], mode_jump_tries=mj_tries_ref[], jump_cross=cross_j[], ind_cross=cross_i[],
            independence_tries=it_ref[], stage_tries,
            da=da_on ? _da_nt(da_st) : nothing, final_ess_stop=ess_stop_ref[], final_ess_trace=ess_trace,
            finished_early=early_ref[], final_state_seconds=rec_seconds, final_state_accept=rec_accept, stage_mix, disp_target=T(disp_target),
            n_leapfrog=total_leap, n_loglik=total_ll, step_size=(rw && !hybrid) ? eps_ : nuts_eps, metric, accept=accept_hist,
            ancestors_unique=length(unique(ancestor)))
end

"""
    smc_convergence(stage_mix; final_ess_target = nothing, final_ess_stop = NaN, rhat = NaN, peak_gap = NaN) -> (verdict, reasons)

A run's convergence verdict, `"ok"`, `"warn"` or `"fail"`, with the reasons, from `smc_sample`'s `stage_mix` (every tempering
stage's draws, cap and slowest move as a fraction of `disp_target`), the recorded phase's ESS stop and the chain's worst
split-Rhat. Calibrated on V100 runs: converged runs end tempering with the last stage
mixed (unmixed stages early on recover), the failed ones (GW151226 XPHM, GW190425 XP_NRTv3 seed 44, Rhat 1.6-2.1) entered
beta = 1 at 0.2-0.3 of disp_target.

- fail: the stage that reached beta = 1 used its draw cap below 0.5 of disp_target; worst Rhat > 1.5; the final draws' median
  logL is more than 20 below the relative-binning fiducial's (`peak_gap`): the particles never found the signal, and a
  population that samples only noise mixes well and passes every other check (GW200115 XPHM)
- warn: that stage capped below 1; a capped stage at beta >= 0.5 below 0.5; the recorded phase ended on request (`finished_early`); `unknown_stages` > 0 (a run
  started from another run's stage dump, whose mixing is not in `stage_mix`); the
  ESS target not reached; worst Rhat > 1.3
"""
function smc_convergence(stage_mix; final_ess_target = nothing, final_ess_stop = NaN, rhat = NaN, peak_gap = NaN, finished_early = false, unknown_stages = 0)
    fail = String[]; warn = String[]
    peak_gap > 20 && push!(fail, "missed the peak: the final draws' median logL is $(round(peak_gap; digits=1)) below the fiducial's")
    capped(s) = s.draws >= s.cap && isfinite(s.move)
    if !isempty(stage_mix)
        fin = stage_mix[end]
        if capped(fin) && fin.move < 0.5
            push!(fail, "the beta = 1 stage used its draw cap ($(fin.cap)) at $(round(fin.move; digits=2)) of disp_target (row $(fin.row))")
        elseif capped(fin) && fin.move < 1
            push!(warn, "the beta = 1 stage used its draw cap ($(fin.cap)) at $(round(fin.move; digits=2)) of disp_target (row $(fin.row))")
        end
        for s in stage_mix[1:end-1]
            (s.beta >= 0.5 && capped(s) && s.move < 0.5) &&
                push!(warn, "stage at beta $(round(s.beta; sigdigits=3)) used its draw cap at $(round(s.move; digits=2)) of disp_target (row $(s.row))")
        end
    end
    unknown_stages > 0 && push!(warn, "the mixing of $(unknown_stages) tempering stage(s) is not known here (started from a stage dump): see the old run's log")
    finished_early && push!(warn, "the recorded phase was ended early, on request")
    final_ess_target === nothing || !isnan(final_ess_stop) ||
        push!(warn, "the recorded phase ended without reaching the ESS target $(final_ess_target)")
    if isfinite(rhat)
        rhat > 1.5 ? push!(fail, "worst split-Rhat $(round(rhat; digits=3)) > 1.5") :
        rhat > 1.3 && push!(warn, "worst split-Rhat $(round(rhat; digits=3)) > 1.3")
    end
    verdict = !isempty(fail) ? "fail" : !isempty(warn) ? "warn" : "ok"
    return verdict, vcat(fail, warn)
end
