"""
    PosthocEvidence

A path-independent log-evidence for a finished run: importance sampling (IS) and Meng-Wong bridge sampling with a
defensive Gaussian-mixture proposal fitted to beta = 1 (posterior) samples. It shares nothing with an SMC run's
tempering path except the likelihood and prior closures, so it checks the SMC normalizing-constant estimate
(`smc_sample`'s `logZ`), which is exact only in expectation and only for invariant mutation kernels.

    q(x) = (1 - defensive) sum_k w_k N(x; mu_k, inflate S_k) + defensive sum_k w_k N(x; mu_k, 4 inflate S_k)

(the second part: the same components at doubled scale, so the importance weights stay bounded where the fitted
components are too narrow). Both estimators are unbiased for Z (IS) / consistent (bridge) whatever q is, as long as q
covers the posterior; q only sets the variance. Proposal draws outside the prior's support (`logprior!` = -Inf) are not
evaluated and count as weight 0; draws where the likelihood is non-finite or the closure throws count as weight 0 too
and are reported as `n_failed` (an estimate is then exact only if the model genuinely has no support there).
"""
module PosthocEvidence

using LinearAlgebra
using Random
using Statistics

export posthoc_logz, split_population

function _logsumexp(x::AbstractVector{T}) where {T}
    isempty(x) && return T(-Inf)
    m = maximum(x)
    isfinite(m) || return m
    s = zero(T)
    @inbounds for v in x
        s += exp(v - m)
    end
    return m + log(s)
end

_logaddexp(a::T, b::T) where {T} = (m = max(a, b); isfinite(m) ? m + log(exp(a - m) + exp(b - m)) : m)

# ---------------------------------------------------------------------------------------------------------------------
# Gaussian mixture by EM (full covariances; k-means++ start in whitened coordinates). Components that end up with
# fewer than d + 1 effective points are dropped (a covariance from fewer points is singular).
struct GaussianMixtureFit{T}
    w::Vector{T}
    mu::Vector{Vector{T}}
    S::Vector{Matrix{T}}
end

function _chol_jitter(S::AbstractMatrix{T}, scale::AbstractVector{T}) where {T}
    C = cholesky(Symmetric(Matrix{T}(S)); check=false)
    issuccess(C) && return C
    for j in (1e-10, 1e-8, 1e-6, 1e-4, 1e-2)
        C = cholesky(Symmetric(S + T(j) * Diagonal(scale)); check=false)
        issuccess(C) && return C
    end
    throw(ArgumentError("posthoc_logz: covariance not positive definite even with jitter"))
end

"""
    fit_gmm(X, K, rng; iters=60) -> GaussianMixtureFit

EM fit of a K-component full-covariance Gaussian mixture to the columns of `X` (`(d, n)`), k-means++ start.
"""
function fit_gmm(X::AbstractMatrix{T}, K::Int, rng::AbstractRNG; iters::Int=60) where {T}
    d, n = size(X)
    n >= d + 2 || throw(ArgumentError("posthoc_logz: need at least d + 2 = $(d + 2) distinct fit points, got $n"))
    mu0 = vec(mean(X; dims=2))
    S0 = cov(X; dims=2)
    dg = max.(diag(S0), eps(T))
    L0 = _chol_jitter(S0, dg).L
    Z = L0 \ (X .- mu0)
    K = clamp(K, 1, n)
    c = [rand(rng, 1:n)]
    d2 = fill(T(Inf), n)
    for _ in 2:K
        zc = Z[:, c[end]]
        @inbounds for j in 1:n
            s = zero(T)
            for r in 1:d
                s += abs2(Z[r, j] - zc[r])
            end
            d2[j] = min(d2[j], s)
        end
        cw = cumsum(d2)
        cw[end] > 0 || break
        push!(c, min(searchsortedfirst(cw, rand(rng, T) * cw[end]), n))
    end
    K = length(c)
    mus = [X[:, j] for j in c]
    Ss = [Matrix{T}(S0 ./ T(K)^(T(2) / d)) for _ in 1:K]
    w = fill(one(T) / K, K)
    reg = T(1e-6) .* dg                                   # ridge, relative to the global variances
    for _ in 1:iters
        R = Matrix{T}(undef, length(w), n)
        for k in eachindex(w)
            Lk = _chol_jitter(Ss[k], dg).L
            A = Lk \ (X .- mus[k])
            ld = sum(log, diag(Lk))
            @inbounds for j in 1:n
                s = zero(T)
                for r in 1:d
                    s += abs2(A[r, j])
                end
                R[k, j] = log(w[k]) - ld - s / 2
            end
        end
        for j in 1:n
            m = _logsumexp(view(R, :, j))
            @views R[:, j] .= exp.(R[:, j] .- m)
        end
        keep = Int[]
        for k in eachindex(w)
            rk = view(R, k, :)
            nk = sum(rk)
            nk >= d + 1 || continue
            push!(keep, k)
            w[k] = nk / n
            mus[k] = (X * rk) ./ nk
            Xc = X .- mus[k]
            Ss[k] = Matrix(Symmetric((Xc .* rk') * Xc' ./ nk)) + Diagonal(reg)
        end
        isempty(keep) && throw(ArgumentError("posthoc_logz: every mixture component collapsed"))
        if length(keep) < length(w)
            w = w[keep]; mus = mus[keep]; Ss = Ss[keep]
        end
        w ./= sum(w)
    end
    return GaussianMixtureFit{T}(w, mus, Ss)
end

# The defensive proposal: (1 - a) sum_k w_k N(mu_k, f S_k) + a sum_k w_k N(mu_k, 4 f S_k).
struct DefensiveMixture{T}
    w::Vector{T}
    mu::Vector{Vector{T}}
    L::Vector{Matrix{T}}          # chol(f S_k).L
    logdetL::Vector{T}
    defensive::T
end

function DefensiveMixture(g::GaussianMixtureFit{T}, inflate, defensive) where {T}
    0 <= defensive < 1 || throw(ArgumentError("posthoc_logz: defensive must lie in [0, 1), got $defensive"))
    Ls = Matrix{T}[]
    lds = T[]
    for S in g.S
        L = Matrix{T}(_chol_jitter(T(inflate) .* S, max.(diag(S), eps(T))).L)
        push!(Ls, L)
        push!(lds, sum(log, diag(L)))
    end
    return DefensiveMixture{T}(copy(g.w), copy(g.mu), Ls, lds, T(defensive))
end

function proposal_logpdf(q::DefensiveMixture{T}, X::AbstractMatrix{T}) where {T}
    d, n = size(X)
    K = length(q.w)
    out = Vector{T}(undef, n)
    tq = Matrix{T}(undef, K, n)                        # squared whitened distance to component k
    for k in 1:K
        A = LowerTriangular(q.L[k]) \ (X .- q.mu[k])
        @inbounds for j in 1:n
            s = zero(T)
            for r in 1:d
                s += abs2(A[r, j])
            end
            tq[k, j] = s
        end
    end
    la = log1p(-q.defensive)
    lb = q.defensive > 0 ? log(q.defensive) : T(-Inf)
    t = Vector{T}(undef, 2K)
    c = d / 2 * log(2 * T(pi))
    @inbounds for j in 1:n
        for k in 1:K
            base = log(q.w[k]) - q.logdetL[k]
            t[k] = la + base - tq[k, j] / 2
            t[K+k] = lb + base - d * log(T(2)) - tq[k, j] / 8
        end
        out[j] = _logsumexp(t) - c
    end
    return out
end

function proposal_sample(rng::AbstractRNG, q::DefensiveMixture{T}, n::Int) where {T}
    d = length(q.mu[1])
    X = Matrix{T}(undef, d, n)
    cw = cumsum(q.w)
    z = Vector{T}(undef, d)
    for j in 1:n
        k = min(searchsortedfirst(cw, rand(rng, T) * cw[end]), length(q.w))
        s = rand(rng, T) < q.defensive ? T(2) : one(T)
        randn!(rng, z)
        @views X[:, j] .= q.mu[k] .+ s .* (q.L[k] * z)
    end
    return X
end

# ---------------------------------------------------------------------------------------------------------------------
# Target log density log L + log prior - lpn (normalized prior) per column, evaluated through a fixed-width closure.
mutable struct _EvalStats
    calls::Int
    failed_batches::Int
    seconds::Float64
end

# One padded closure call on `Xb` (width W); returns false if the closure threw.
function _call!(ll, loglik!, Xb, st::_EvalStats)
    t0 = time_ns()
    ok = try
        loglik!(ll, Xb)
        true
    catch err
        err isa InterruptException && rethrow()
        false
    end
    st.calls += 1
    st.seconds += (time_ns() - t0) / 1e9
    return ok
end

"""
    _target!(res, loglik!, logprior!, lpn, X, W, xsafe, st) -> (n_in_support, n_failed)

`res[j] = logL(X[:, j]) + logprior(X[:, j]) - lpn`, `-Inf` outside the prior support (not evaluated) and where the
likelihood is non-finite or the closure throws (counted as failed). Columns go to `loglik!` W at a time; a partial
batch and out-of-support columns are padded with `xsafe` (a point inside the support). If a batch throws, its columns
are retried one per call (padded with `xsafe`), so one bad point does not cost the whole batch.
"""
function _target!(res::AbstractVector{T}, loglik!, logprior!, lpn::T, X::AbstractMatrix{T}, W::Int,
                  xsafe::AbstractVector{T}, st::_EvalStats) where {T}
    d, n = size(X)
    lp = zeros(T, n)
    logprior!(lp, X)
    fill!(res, T(-Inf))
    Xb = Matrix{T}(undef, d, W)
    ll = Vector{T}(undef, W)
    cols = [j for j in 1:n if isfinite(lp[j])]       # only points inside the support are evaluated
    nfail = 0
    for c0 in 1:W:length(cols)
        k = min(W, length(cols) - c0 + 1)
        for i in 1:W
            @views Xb[:, i] .= i <= k ? X[:, cols[c0+i-1]] : xsafe
        end
        fill!(ll, T(NaN))
        if _call!(ll, loglik!, Xb, st)
            for i in 1:k
                j = cols[c0+i-1]
                if isfinite(ll[i])
                    res[j] = ll[i] + lp[j] - lpn
                else
                    nfail += 1                            # NaN / -Inf inside the prior support: the model failed
                end
            end
        else
            st.failed_batches += 1
            for i in 1:k                                  # one column at a time
                j = cols[c0+i-1]
                for m in 1:W
                    @views Xb[:, m] .= m == 1 ? X[:, j] : xsafe
                end
                fill!(ll, T(NaN))
                if _call!(ll, loglik!, Xb, st) && isfinite(ll[1])
                    res[j] = ll[1] + lp[j] - lpn
                else
                    nfail += 1
                end
            end
        end
    end
    return length(cols), nfail
end

# ---------------------------------------------------------------------------------------------------------------------
# Estimators on log ratios l = log target - log q.

# IS: log mean exp(l2), its delta-method standard error, the weights' ESS and the largest weight's share.
function _is_estimate(l2::AbstractVector{T}) where {T}
    n = length(l2)
    lse = _logsumexp(l2)
    isfinite(lse) || return (; logZ=T(-Inf), se=T(Inf), ess=zero(T), max_share=T(NaN))
    wv = exp.(l2 .- maximum(l2))
    m = mean(wv)
    se = std(wv) / (sqrt(T(n)) * m)                    # sd(log Zhat) ~ sd(w) / (sqrt(n) mean(w))
    return (; logZ=lse - log(T(n)), se, ess=sum(wv)^2 / sum(abs2, wv), max_share=exp(maximum(l2) - lse))
end

"""
    _bridge(l1, l2; n1_eff) -> log Z

Meng & Wong (1996) iterative optimal bridge estimate in log space: `l1` = log target - log q at posterior samples (only
finite entries are used), `l2` at proposal draws (-Inf entries included: zero target there). `n1_eff` (default the
number of finite `l1`) sets s1 = n1_eff / (n1_eff + n2): correlated or duplicated posterior samples carry less
information than their count.
"""
function _bridge(l1::AbstractVector{T}, l2::AbstractVector{T}; n1_eff=nothing, tol=1e-10, maxiter::Int=1000) where {T}
    a = filter(isfinite, l1)
    n1 = length(a); n2 = length(l2)
    (n1 == 0 || n2 == 0) && return T(NaN)
    ne = T(something(n1_eff, n1))
    ls1 = log(ne / (ne + n2)); ls2 = log(T(n2) / (ne + n2))
    lr = median(a)                                     # start: a typical posterior ratio
    num = Vector{T}(undef, n2); den = Vector{T}(undef, n1)
    for _ in 1:maxiter
        @inbounds for j in 1:n2
            num[j] = l2[j] - _logaddexp(ls1 + l2[j], ls2 + lr)
        end
        @inbounds for i in 1:n1
            den[i] = -_logaddexp(ls1 + a[i], ls2 + lr)
        end
        lrn = (_logsumexp(num) - log(T(n2))) - (_logsumexp(den) - log(T(n1)))
        isfinite(lrn) || return T(NaN)
        conv = abs(lrn - lr) < tol
        lr = lrn
        conv && break
    end
    return lr
end

_blocks(v::AbstractVector, nb::Int) = [v[b:nb:end] for b in 1:nb]
_block_se(vals) = (f = filter(isfinite, vals); length(f) < 2 ? oftype(float(first(vals)), Inf) : std(f) / sqrt(length(f)))

"""
    split_population(positions, rng) -> (fit, bridge)

Split one beta = 1 population into disjoint fit and bridge sets. Identical columns (duplicates left by resampling and
rejected moves) form one group, and every group goes wholly to one side: the fit set gets its distinct points, the bridge
set keeps its columns WITH their multiplicities (an equally weighted posterior sample; dropping duplicates there would
under-weight the high-density regions that resampling duplicated). Groups are assigned in random order until the fit set
holds half the distinct points.

Trade-off: with one population, each estimator sees about half of it. The fitted proposal is noisier (wider inflation
or fewer components may be needed), and the bridge set is half as large; but fitting q to the bridge points themselves
would make q too good AT those points (overfitting), biasing the bridge estimate. Two independent runs (one to fit,
one to bridge) avoid the trade-off.
"""
function split_population(positions::AbstractMatrix{T}, rng::AbstractRNG) where {T}
    n = size(positions, 2)
    groups = Dict{Vector{T},Vector{Int}}()
    for j in 1:n
        push!(get!(groups, positions[:, j], Int[]), j)
    end
    keysv = collect(keys(groups))
    sort!(keysv)                                       # deterministic order before the shuffle
    shuffle!(rng, keysv)
    nd = length(keysv)
    nd >= 4 || throw(ArgumentError("split_population: need at least 4 distinct points, got $nd"))
    nfit = nd ÷ 2
    fit = reduce(hcat, (reshape(k, :, 1) for k in keysv[1:nfit]))
    bcols = sort!(reduce(vcat, (groups[k] for k in keysv[nfit+1:end])))
    return Matrix{T}(fit), Matrix{T}(positions[:, bcols])
end

"""
    posthoc_logz(loglik!, logprior!, lpn, fit_positions, bridge_positions; width, n_proposal, K=20, inflate=1.3,
                 defensive=0.1, rng, nblocks=10, iters=60) -> NamedTuple
    posthoc_logz(loglik!, logprior!, lpn, positions; ...)        # one population, `split_population`

Log-evidence (relative to the prior normalized by `exp(lpn)`, like `smc_sample`'s `logZ`) by importance sampling and
bridge sampling with a defensive Gaussian mixture (`PosthocEvidence` module docstring) fitted to the distinct columns
of `fit_positions` (posterior samples, `(d, n)`); `bridge_positions` are further posterior samples, disjoint from the
fit set, used by the bridge estimator.

- `loglik!(ll, X)`: the untempered log-likelihood of the `width` columns of `X` (a fixed-width closure: partial batches
  are padded, see `_target!`); may run on a device. `logprior!(lp, X)`: the (unnormalized) log prior per column, `-Inf`
  outside its support; `lpn` its log normalizer (`prior_log_normalizer`).
- `n_proposal` (default `100 width`): proposal draws, rounded up to whole closure calls.
- `K`: mixture components, capped at `n_fit ÷ (d (d + 3) / 2)` (the parameters of one full-covariance component) so
  every component is estimable; `inflate` scales the fitted covariances, `defensive` is the weight of the doubled-scale
  copies.
- `nblocks`: standard errors from the spread of the estimate over `nblocks` interleaved blocks of both sample sets
  (`bridge_se`, `is_block_se`); `is_se` is the IS delta-method error.

Returns `(; logZ_is, is_se, is_block_se, is_ess, max_weight_share, logZ_bridge, bridge_se, n_proposal, n_in_support,
n_failed, n_bridge, n_bridge_failed, n_fit, K, n_calls, failed_batches, seconds)`. `n_failed` counts proposal draws
inside the prior support where the likelihood was non-finite or threw (weight 0); `n_bridge_failed` the same for the
bridge set (dropped). A `max_weight_share` near 1 or `is_ess` of a few means the IS estimate is unreliable (proposal too
narrow somewhere); the bridge estimate is far less sensitive to that.
"""
function posthoc_logz(loglik!, logprior!, lpn::Real, fit_positions::AbstractMatrix{T},
                      bridge_positions::AbstractMatrix{T}; width::Integer, n_proposal::Integer=100 * width, K::Integer=20,
                      inflate::Real=1.3, defensive::Real=0.1, rng::AbstractRNG=Random.default_rng(), nblocks::Integer=10,
                      iters::Integer=60) where {T<:AbstractFloat}
    t0 = time()
    d = size(fit_positions, 1)
    size(bridge_positions, 1) == d || throw(ArgumentError("posthoc_logz: fit and bridge sets have different row counts"))
    W = Int(width)
    W >= 1 || throw(ArgumentError("posthoc_logz: width must be >= 1"))
    nb = Int(nblocks)
    nb >= 2 || throw(ArgumentError("posthoc_logz: nblocks must be >= 2"))
    lpnT = T(lpn)
    Xf = unique(Matrix{T}(fit_positions); dims=2)
    nfit = size(Xf, 2)
    Kc = max(1, min(Int(K), nfit ÷ (d * (d + 3) ÷ 2)))
    gm = fit_gmm(Xf, Kc, rng; iters=Int(iters))
    q = DefensiveMixture(gm, inflate, defensive)
    X1 = Matrix{T}(bridge_positions)
    N1 = size(X1, 2)
    st = _EvalStats(0, 0, 0.0)
    # padding column: a posterior point inside the support (the first bridge or fit column the prior accepts)
    lpb = zeros(T, N1); logprior!(lpb, X1)
    isafe = findfirst(isfinite, lpb)
    xsafe = if isafe !== nothing
        X1[:, isafe]
    else
        lpf = zeros(T, nfit); logprior!(lpf, Xf)
        i = findfirst(isfinite, lpf)
        i === nothing && throw(ArgumentError("posthoc_logz: no fit or bridge column is inside the prior support"))
        Xf[:, i]
    end
    N2 = cld(Int(n_proposal), W) * W
    X2 = proposal_sample(rng, q, N2)
    t1 = Vector{T}(undef, N1); t2 = Vector{T}(undef, N2)
    _, nfail1 = _target!(t1, loglik!, logprior!, lpnT, X1, W, xsafe, st)
    nin2, nfail2 = _target!(t2, loglik!, logprior!, lpnT, X2, W, xsafe, st)
    l1 = t1 .- proposal_logpdf(q, X1)
    l2 = t2 .- proposal_logpdf(q, X2)
    # bridge set's information: duplicated columns are one draw (s1 from the distinct count)
    n1_eff = size(unique(X1[:, isfinite.(l1)]; dims=2), 2)
    is = _is_estimate(l2)
    isb = [_is_estimate(b).logZ for b in _blocks(l2, nb)]
    lzb = _bridge(l1, l2; n1_eff)
    bb = [_bridge(a, b; n1_eff=n1_eff / nb) for (a, b) in zip(_blocks(l1, nb), _blocks(l2, nb))]
    return (; logZ_is=is.logZ, is_se=is.se, is_block_se=_block_se(isb), is_ess=is.ess, max_weight_share=is.max_share,
            logZ_bridge=lzb, bridge_se=_block_se(bb), n_proposal=N2, n_in_support=nin2, n_failed=nfail2,
            n_bridge=N1, n_bridge_failed=nfail1, n_fit=nfit, K=length(q.w), n_calls=st.calls,
            failed_batches=st.failed_batches, seconds=time() - t0)
end

function posthoc_logz(loglik!, logprior!, lpn::Real, positions::AbstractMatrix{T}; rng::AbstractRNG=Random.default_rng(),
                      kwargs...) where {T<:AbstractFloat}
    fit, br = split_population(positions, rng)
    return posthoc_logz(loglik!, logprior!, lpn, fit, br; rng, kwargs...)
end

end # module
