"""
    InflowOutflow() <: BoundaryCondition

The boundary condition of a transport problem in a [`SpatialELMAnsatz`](@ref): the transported
field, component 1, vanishes at the inflow end of `xspan` and is lifted there by the problem's
inflow value, and the adjoint field, component 2, vanishes at the outflow end.

The inflow end is the left end `a` of `xspan` for a speed `c > 0` and the right end `b` for
`c < 0`, with `c` the problem's parameter. The condition takes the density of
[`LinearTransport`](@ref) alone; [`check_ansatz`](@ref) refuses any other density, and a speed that
is zero or not finite, when the integrator is built.
"""
struct InflowOutflow <: BoundaryCondition end

"""The feature families of a [`SpatialELMAnsatz`](@ref)."""
const ELM_FEATURES = (:tanh, :sin, :silu, :swish, :mish, :snake, :rational, :periodic_rbf,
    :fourier, :chebykan)

"""The time schemes of a [`SpatialELMAnsatz`](@ref)."""
const ELM_TIME_SCHEMES = (:midpoint, :gauss2, :newmark_beta16)

"""
    ELMFeatures{T}

The raw features of a [`SpatialELMAnsatz`](@ref): the family, the number of features, the input
weights and biases of the activation families, and the space interval that the features are
scaled to.
"""
struct ELMFeatures{T}
    family::Symbol
    nfeatures::Int
    weights::Vector{T}
    biases::Vector{T}
    xspan::NTuple{2, T}
end

"""
    SpatialELMAnsatz(; xspan, nfeatures, features, x_boundary = Dirichlet(),
        time_scheme = :midpoint, ncells = 32, n = 4, seed = 1234, rtol = nothing)

A space-time ansatz of one slab with a fixed, orthonormal spatial basis of random or deterministic
features, which pairs with [`CoefficientRestriction`](@ref). It takes the initial guess
`Continuation()` only; a `FitTo` guess is refused when the integrator is built.

On `xspan = (a, b)`, with `L = b - a` and `s = (x - a) / L`, the ansatz samples `nfeatures` raw
features `F` at the nodes `x_r` of a composite Gauss–Legendre rule of `ncells` uniform cells and
`n` nodes per cell, with weights `w_r`. The weighted SVD `diag(√w) F = U Σ Vᵀ` keeps the `r`
singular values `σ_j > max(rtol, min(q, nfeatures) eps(T)) σ₁`, with `q = ncells n` the number of
nodes; the floor is the cut of `LinearAlgebra.rank`, below which a singular value is round-off.
The basis is `Φ = F V_r Σ_r⁻¹ R⁻¹`, with `R` the triangular factor of the weighted QR
factorisation of `F V_r Σ_r⁻¹`, so that `Φᵀ W Φ = I_r` to round-off. The default `rtol` is `max(T(1e-10), 1000 eps(T))`; a given `rtol` is finite and in
`[0, 1)`. The field is

```math
u_h(t̂, x) = \\sum_{k=1}^{N_t} \\sum_{j=1}^{r} c_{k,j} \\, \\phi_k(t̂) \\, Φ_j(x) + ℓ(t, x),
```

with `ℓ` the lift of the boundary data. The ansatz is linear in its coefficients, and its basis
does not depend on the state, so the step map of the slab is symplectic.

`features` is one of `:tanh`, `:sin`, `:silu`, `:swish`, `:mish`, `:snake` and `:rational`, the
activations `σ` of AbstractNeuralNetworks with Swish's `β = 2` and Snake's `α = 0.8`, whose bare
feature is `σ(w_j (2s - 1) + b_j)` with the input weights
`w_j = ±(0.6 + 2.6 (j - 1) / max(nfeatures - 1, 1))`, negative for even `j`, and the biases
`b_j = -1.4 + 2.8 (j - 1) / max(nfeatures - 1, 1)` plus a jitter in `±0.15` drawn from
`Xoshiro(seed)`; `:periodic_rbf`, the periodic Gaussians `exp(κ (cos(2π(s - c_j)) - 1))` with
`c_j = (j - 1.5) / max(nfeatures - 1, 1)` and `κ = 1 / (1.8 Δθ)²`, `Δθ = 2π / max(nfeatures - 1,
1)`; `:fourier`, `1, cos 2πs, sin 2πs, cos 4πs, …`; or `:chebykan`, the Chebyshev polynomials
`T_{j-1}(2s - 1)`.

`x_boundary` sets the envelope and the lift:

  - `Dirichlet()`: each bare feature times `4s(1 - s)`, and the lift
    `ℓ = (1 - s) g_a(t) + s g_b(t)` of the problem's side data `g_a` and `g_b`, per component;
  - `Periodic()`: the features on the periodic embedding `θ = 2πs` — an activation of
    `|w_j| cos(θ - 2π(j - 1)/nfeatures) + b_j`, and for `:chebykan` `T_k(cos θ)` and
    `sin θ U_{k-1}(cos θ)` in the order of `:fourier` — with the first feature the constant 1, and
    no lift;
  - `Free()`: the bare features, and no lift;
  - [`InflowOutflow()`](@ref InflowOutflow): two bases, the bare features times `s` and times
    `1 - s`, each orthonormalised and both cut to the smaller rank, for a transport problem.

`time_scheme` is `:midpoint`, the linear nodal time basis `(1 - t̂, t̂)` on the 1-node Gauss rule;
`:gauss2`, the quadratic Lobatto basis on the 2-node Gauss rule, of fourth order; or
`:newmark_beta16`, the linear basis on the 2-node Gauss rule, a consistent-mass Newmark scheme with
`β = 1/6` that is stable only below its CFL limit.

The ansatz takes `Float32` or `Float64`, from the type of `xspan`. The features act on `s`, so the
drawn parameters and `r` do not depend on `L`; `Φ` scales as `L^(-1/2)` and its derivative as
`L^(-3/2)`, and a span on which either leaves the normal range of the type is outside the domain of
the ansatz. So is a span whose ends are so large against `L` that the type does not resolve the
nodes of the rule: the nodes then coincide, and the basis loses rank. A span on which the basis
has no function at all is refused with an `ArgumentError`.

```julia
ansatz = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 20, features = :silu,
    ncells = 16, n = 4)
```
"""
struct SpatialELMAnsatz{T, BC <: BoundaryCondition} <: SpaceTimeAnsatz
    raw::ELMFeatures{T}
    x_boundary::BC
    time_scheme::Symbol
    ncells::Int
    n::Int
    seed::Int
    rtol::T
    nodes::Vector{T}
    qweights::Vector{T}
    Φ::Matrix{T}
    Φx::Matrix{T}
    transform::Matrix{T}
    singular_values::Vector{T}
    Φ2::Matrix{T}
    Φx2::Matrix{T}
    transform2::Matrix{T}
    singular_values2::Vector{T}
end

function _validate_elm_xspan(xspan, type_error)
    length(xspan) == 2 || throw(ArgumentError("xspan must hold two values, got $xspan"))
    T = _coordinate_type(xspan)
    (T === Float32 || T === Float64) || throw(ArgumentError(type_error(T, xspan)))
    xsp = (convert(T, xspan[1]), convert(T, xspan[2]))
    (isfinite(xsp[1]) && isfinite(xsp[2])) ||
        throw(ArgumentError("xspan must be finite, got $xsp"))
    xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
    isfinite(xsp[2] - xsp[1]) || throw(ArgumentError("xspan width overflows, got $xsp"))
    return xsp
end

function _build_elm_spatial_basis(xsp::NTuple{2, T}, features, nfeatures,
        x_boundary, ncells, n, seed, rtol, owner::AbstractString) where {T}
    nf = _count_keyword(nfeatures, :nfeatures)
    nc = _count_keyword(ncells, :ncells)
    nn = _count_keyword(n, :n)
    sd = _integer_keyword(seed, :seed)
    any(isequal(features), ELM_FEATURES) || throw(ArgumentError(
        "features must be one of $(ELM_FEATURES), got $(repr(features))"))
    cut = rtol === nothing ? max(T(1e-10), 1000 * eps(T)) : _check_rtol(T, rtol)
    raw = ELMFeatures{T}(features, nf, _feature_draws(T, nf, sd)..., xsp)
    nodes, qweights = _composite_gauss(xsp, nc, nn)
    sw = sqrt.(qweights)
    Φ, Φx, transform, σ = _orthonormal_basis(raw, x_boundary, 1, nodes, sw, cut)
    if x_boundary isa InflowOutflow
        Φ2, Φx2, transform2, σ2 = _orthonormal_basis(raw, x_boundary, 2, nodes, sw, cut)
        r = min(size(Φ, 2), size(Φ2, 2))
        Φ, Φx, transform = Φ[:, 1:r], Φx[:, 1:r], transform[:, 1:r]
        Φ2, Φx2, transform2 = Φ2[:, 1:r], Φx2[:, 1:r], transform2[:, 1:r]
    else
        Φ2, Φx2, transform2, σ2 = Φ, Φx, transform, σ
    end
    size(Φ, 2) ≥ 1 || throw(ArgumentError(
        "$owner has no basis function on xspan = $xsp: the weighted features " *
        "have rank 0 in $T"))
    return (; nc, nn, sd, cut, raw, nodes, qweights, Φ, Φx, transform, σ,
        Φ2, Φx2, transform2, σ2)
end

function SpatialELMAnsatz(; xspan, nfeatures, features, x_boundary = Dirichlet(),
        time_scheme = :midpoint, ncells = 32, n = 4, seed = 1234, rtol = nothing)
    xsp = _validate_elm_xspan(
        xspan, (S, _) -> "SpatialELMAnsatz takes Float32 or Float64, got $S")
    T = eltype(xsp)
    any(isequal(time_scheme), ELM_TIME_SCHEMES) || throw(ArgumentError(
        "time_scheme must be one of $(ELM_TIME_SCHEMES), got $(repr(time_scheme))"))
    x_boundary isa Union{Dirichlet, Periodic, Free, InflowOutflow} || throw(ArgumentError(
        "x_boundary must be Dirichlet(), Periodic(), Free() or InflowOutflow(), " *
        "got $(repr(x_boundary))"))
    b = _build_elm_spatial_basis(xsp, features, nfeatures, x_boundary, ncells, n, seed,
        rtol, "SpatialELMAnsatz")
    return SpatialELMAnsatz{T, typeof(x_boundary)}(
        b.raw, x_boundary, time_scheme, b.nc, b.nn, b.sd, b.cut, b.nodes, b.qweights,
        b.Φ, b.Φx, b.transform, b.σ, b.Φ2, b.Φx2, b.transform2, b.σ2)
end

# The `n`-point Gauss–Legendre rule on `[0, 1]`, computed in `Float64` and rounded to `T`.
_gauss_rule(::Type{T}, n::Int) where {T} = map(v -> T.(v), gauss_legendre(n, Float64))

# The composite Gauss–Legendre rule of `n` nodes on each of `ncells` uniform cells of `xspan`.
function _composite_gauss(xspan::NTuple{2, T}, ncells::Int, n::Int) where {T}
    ξ, ω = _gauss_rule(T, n)
    a, b = xspan
    h = (b - a) / ncells
    nodes = [a + h * ((k - 1) + ξ[r]) for r in 1:n, k in 1:ncells]
    weights = [h * ω[r] for r in 1:n, k in 1:ncells]
    return vec(nodes), vec(weights)
end

# An integer keyword: any `Integer` but a `Bool` whose value fits in `Int`, converted to `Int`.
function _integer_keyword(x, name::Symbol)
    x isa Bool && throw(ArgumentError("$name must be an integer, not a Bool, got $x"))
    x isa Integer || throw(ArgumentError("$name must be an integer, got $(repr(x))"))
    typemin(Int) ≤ x ≤ typemax(Int) ||
        throw(ArgumentError("$name must fit in Int, got $x"))
    return Int(x)
end

# A count keyword: an integer keyword of at least 1.
function _count_keyword(x, name::Symbol)
    k = _integer_keyword(x, name)
    k ≥ 1 || throw(ArgumentError("$name must be ≥ 1, got $k"))
    return k
end

# A caller's cut of the singular values, converted to `T` and then checked.
function _check_rtol(::Type{T}, rtol) where {T}
    rtol isa Real || throw(ArgumentError("rtol must be a real number, got $(repr(rtol))"))
    cut = convert(T, rtol)
    (isfinite(cut) && zero(T) ≤ cut < one(T)) ||
        throw(ArgumentError("rtol must be finite and in [0, 1), got $rtol"))
    return cut
end

# The input weights and biases of the activation families: the weights a deterministic ramp, and the
# biases a ramp with a jitter drawn from `Xoshiro(seed)` in the highest precision and rounded on
# assignment, so that a `Float32` and a `Float64` ansatz of one seed differ by rounding alone.
function _feature_draws(::Type{T}, nf::Int, seed::Int) where {T}
    rng = Xoshiro(seed)
    weights = Vector{T}(undef, nf)
    biases = Vector{T}(undef, nf)
    m = max(nf - 1, 1)
    for j in 1:nf
        w = 0.6 + 2.6 * (j - 1) / m
        weights[j] = iseven(j) ? -w : w
        biases[j] = -1.4 + 2.8 * (j - 1) / m + 0.15 * (2 * rand(rng) - 1)
    end
    return weights, biases
end

# The weighted SVD of the raw features of envelope `side` at the nodes, cut at `max(rtol, min(q,
# nfeatures) eps(T)) σ₁` with `q` the number of nodes: the basis,
# its derivative, the transform from the raw features to the basis, and the singular values.
# `F V_r Σ_r⁻¹` is orthonormal only to about `eps σ₁ / σ_r`, so a second pass, the weighted QR
# factorisation `diag(√w) F V_r Σ_r⁻¹ = Q R` with a positive diagonal of `R`, divides the basis by
# `R`: the result is orthonormal to round-off, and its first `k` functions span the first `k` of
# the SVD for each `k`.
function _orthonormal_basis(raw::ELMFeatures{T}, boundary::BoundaryCondition, side::Int,
        nodes::Vector{T}, sw::Vector{T}, rtol::T) where {T}
    F, Fx = _feature_matrices(raw, boundary, side, nodes)
    sv = svd!(sw .* F)
    σ = sv.S
    # the floor of the cut is `LinearAlgebra.rank`'s, below which a singular value is round-off
    cut = max(rtol, minimum(size(F)) * eps(T))
    r = count(j -> σ[j] > cut * σ[1], eachindex(σ))
    transform = sv.V[:, 1:r] * Diagonal(inv.(σ[1:r]))
    Φ = F * transform
    R = qr(sw .* Φ).R
    R = UpperTriangular(sign.(Diagonal(R)) * R)
    return Φ / R, (Fx * transform) / R, transform / R, σ
end

# The raw features and their derivatives at the points, a row per point and a column per feature.
function _feature_matrices(raw::ELMFeatures{T}, boundary::BoundaryCondition, side::Int,
        points::AbstractVector) where {T}
    F = Matrix{T}(undef, length(points), raw.nfeatures)
    Fx = Matrix{T}(undef, length(points), raw.nfeatures)
    for j in 1:(raw.nfeatures), (r, x) in enumerate(points)

        F[r, j], Fx[r, j] = raw_feature(raw, boundary, j, x, side)
    end
    return F, Fx
end

"""
    raw_feature(raw::ELMFeatures, boundary, j, x, side = 1)
    raw_feature(ansatz::SpatialELMAnsatz, j, x, side = 1)

The raw feature `j` of the family at the point `x`, with the envelope of `boundary`, and its
derivative in `x`. `side` selects the envelope of [`InflowOutflow`](@ref): `s` for 1, `1 - s` for
2; the other kinds have one envelope. `x` may be a `ForwardDiff.Dual`.
"""
function raw_feature(raw::ELMFeatures{T}, boundary::BoundaryCondition, j::Integer, x,
        side::Integer = 1) where {T}
    a, b = raw.xspan
    L = b - a
    s = (x - a) / L
    if boundary isa Periodic
        f, fs = _periodic_feature(raw, j, s)
    else
        g, gs = _bare_feature(raw, j, s)
        if boundary isa Dirichlet
            e = 4 * s * (one(s) - s)
            f, fs = e * g, 4 * (one(s) - 2s) * g + e * gs
        elseif boundary isa InflowOutflow
            f, fs = side == 1 ? (s * g, g + s * gs) :
                    ((one(s) - s) * g, -g + (one(s) - s) * gs)
        else
            f, fs = g, gs
        end
    end
    fx = fs / L
    return f, fx
end

function raw_feature(a::SpatialELMAnsatz, j::Integer, x, side::Integer = 1)
    return raw_feature(a.raw, a.x_boundary, j, x, side)
end

# The activation of a family, with the parameters of its element type.
function _activation(family::Symbol, ::Type{T}) where {T}
    family === :tanh && return tanh
    family === :sin && return SinActivation()
    family === :silu && return SiLUActivation()
    family === :swish && return SwishActivation(T(2))
    family === :mish && return MishActivation()
    family === :snake && return SnakeActivation(T(4 // 5))
    return RationalActivation()
end

# An activation's value and derivative at `z`, from one dual evaluation.
function _value_slope(σ::F, z::R) where {F, R <: Real}
    d = σ(Dual{typeof(Tag(σ, R))}(z, one(z)))
    return value(d), dual_partials(d, 1)
end

# The Chebyshev polynomials `T_n(z)` and `U_{n-1}(z)`, with `U_{-1} = 0`, by their recurrences.
function _chebyshev(n::Integer, z)
    t0, t1 = one(z), z
    u0, u1 = zero(z), one(z)
    n == 0 && return t0, u0
    for _ in 2:n
        t0, t1 = t1, 2z * t1 - t0
        u0, u1 = u1, 2z * u1 - u0
    end
    return t1, u1
end

# The Fourier feature `j` at `s`, and its derivative in `s`: 1, then cos 2πms and sin 2πms.
# The arguments of the periodic features are written in half turns, `cospi(y) = cos(πy)`, so that `π`
# is not rounded into them.
function _fourier_feature(j::Integer, s)
    j == 1 && return one(s), zero(s)
    m = j ÷ 2
    y = 2m * s
    ω = 2 * oftype(s, π) * m
    return iseven(j) ? (cospi(y), -ω * sinpi(y)) : (sinpi(y), ω * cospi(y))
end

# The periodic Gaussian `j` at `s`, and its derivative in `s`.
function _rbf_feature(raw::ELMFeatures{T}, j::Integer, s) where {T}
    m = max(raw.nfeatures - 1, 1)
    c = (j - T(3 // 2)) / m
    Δθ = 2 * T(π) / m
    κ = 1 / (T(9 // 5) * Δθ)^2
    y = 2 * (s - c)
    g = exp(κ * (cospi(y) - 1))
    return g, -κ * sinpi(y) * 2 * T(π) * g
end

# The bare feature `j` at `s`, and its derivative in `s`, before any envelope.
function _bare_feature(raw::ELMFeatures{T}, j::Integer, s) where {T}
    family = raw.family
    family === :periodic_rbf && return _rbf_feature(raw, j, s)
    family === :fourier && return _fourier_feature(j, s)
    if family === :chebykan
        z = 2s - 1
        t, u = _chebyshev(j - 1, z)
        return t, 2 * (j - 1) * u
    end
    w = raw.weights[j]
    σ, σ′ = _value_slope(_activation(family, T), w * (2s - 1) + raw.biases[j])
    return σ, σ′ * 2w
end

# The periodic feature `j` at `s`, and its derivative in `s`, on the embedding `θ = 2πs`; the first
# feature is the constant.
function _periodic_feature(raw::ELMFeatures{T}, j::Integer, s) where {T}
    j == 1 && return (one(s), zero(s))
    family = raw.family
    family === :periodic_rbf && return _rbf_feature(raw, j, s)
    family === :fourier && return _fourier_feature(j, s)
    if family === :chebykan
        m = j ÷ 2
        t, u = _chebyshev(m, cospi(2s))
        sine = sinpi(2s) * u
        return iseven(j) ? (t, -2 * T(π) * m * sine) : (sine, 2 * T(π) * m * t)
    end
    w = abs(raw.weights[j])
    y = 2s - T(2 * (j - 1)) / raw.nfeatures
    σ, σ′ = _value_slope(_activation(family, T), w * cospi(y) + raw.biases[j])
    return σ, -σ′ * w * sinpi(y) * 2 * T(π)
end

"""
    elm_basis(ansatz::SpatialELMAnsatz, x, side = 1)

The basis functions of the ansatz at the point `x`, and their derivatives in `x`, as two vectors:
the raw features at `x` times the transform of the orthonormalisation. `side` selects the second
basis of [`InflowOutflow`](@ref), whose envelope is `1 - s`.
"""
function elm_basis(a::SpatialELMAnsatz, x, side::Integer = 1)
    f = [raw_feature(a, j, x, side) for j in 1:(a.raw.nfeatures)]
    transform = side == 1 ? a.transform : a.transform2
    return transpose(transform) * first.(f), transpose(transform) * last.(f)
end

"""The space interval of the ansatz."""
xspan(a::SpatialELMAnsatz) = a.raw.xspan

x_boundary(a::SpatialELMAnsatz) = a.x_boundary

"""The number of basis functions of the orthonormal spatial basis, its rank `r`."""
nspace_functions(a::SpatialELMAnsatz) = size(a.Φ, 2)

# The time basis is linear for `:midpoint` and `:newmark_beta16`, and quadratic for `:gauss2`.
_time_degree(scheme::Symbol) = scheme === :gauss2 ? 2 : 1

# `:midpoint` integrates the slab in time on 1 Gauss node, the two other schemes on 2.
_time_nodes(scheme::Symbol) = scheme === :midpoint ? 1 : 2

ntime_functions(a::SpatialELMAnsatz) = _time_degree(a.time_scheme) + 1

# The nodal Lobatto time function `k` of degree `p` at `τ`, and its derivative.
function _time_function(p::Integer, k::Integer, τ)
    if p == 1
        return k == 1 ? (one(τ) - τ, -one(τ)) : (τ, one(τ))
    end
    k == 1 && return ((one(τ) - τ) * (one(τ) - 2τ), 4τ - 3)
    k == 2 && return (4τ * (one(τ) - τ), 4 - 8τ)
    return (τ * (2τ - one(τ)), 4τ - one(τ))
end

"""The nodes of the composite Gauss–Legendre rule of the ansatz, where its trace is stored."""
space_quadrature_nodes(a::SpatialELMAnsatz) = a.nodes

"""The weights of the composite Gauss–Legendre rule of the ansatz, which sum to `L`."""
space_quadrature_weights(a::SpatialELMAnsatz) = a.qweights

is_linear_in_coefficients(::SpatialELMAnsatz) = true

direct_method(::SpatialELMAnsatz, ::Type) = GeometricSolvers.LUFactorization()

function nunknowns(a::SpatialELMAnsatz, coupling::SlabCoupling, problem::LagrangianPDEProblem)
    return free_rows(coupling, a) * nspace_functions(a) * components(problem)
end

# The inflow end of a transport problem is `a` where its speed is positive.
function _inflow_left(problem::LagrangianPDEProblem{T}, ::InflowOutflow) where {T}
    c = convert(T, parameters(problem).c)
    return c > zero(c)
end

_inflow_left(::LagrangianPDEProblem, ::BoundaryCondition) = true

"""
    check_ansatz(problem, ansatz::SpatialELMAnsatz)

A spatial ELM ansatz must be of the problem's element type, compared first, and on the problem's
space interval. Under [`InflowOutflow`](@ref) the problem's density must be the transport density of
[`LinearTransport`](@ref), of two components, with a speed `c` that is finite and non-zero in the
problem's element type.
"""
function check_ansatz(problem::LagrangianPDEProblem{PT}, a::SpatialELMAnsatz{T}) where {
        PT, T}
    T === PT || throw(ArgumentError(
        "the ansatz element type $T does not match the problem's $PT"))
    xspan(a) == xspan(problem) || throw(ArgumentError(
        "the ansatz xspan $(xspan(a)) does not match the problem's $(xspan(problem))"))
    if a.x_boundary isa InflowOutflow
        (problem.density isa LinearTransport.TransportDensity &&
         components(problem) == 2) ||
            throw(ArgumentError(
                "InflowOutflow() takes the transport density of LinearTransport, got a density " *
                "of type $(nameof(typeof(problem.density))) with $(components(problem)) " *
                "component(s)"))
        c = convert(PT, parameters(problem).c)
        (isfinite(c) && !iszero(c)) || throw(ArgumentError(
            "InflowOutflow() needs a finite, non-zero speed c, got c = $c"))
    end
    return nothing
end

function check_coupling(::LagrangianPDEProblem, ::CoefficientRestriction, ::SpatialELMAnsatz)
    nothing
end

function check_coupling(::LagrangianPDEProblem, c::SlabCoupling, ::SpatialELMAnsatz)
    return _refuse_elm_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::HardConstraintLifting, ::SpatialELMAnsatz)
    return _refuse_elm_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::FixedBoundary, ::SpatialELMAnsatz)
    return _refuse_elm_coupling(c)
end

"""
    check_method(problem, method::SpaceTimeGalerkin{<:SpatialELMAnsatz, <:SlabCoupling, <:FitTo})

A spatial ELM ansatz starts each step from `Continuation()`: a `FitTo` guess of any target is
refused when the integrator is built.
"""
function check_method(::LagrangianPDEProblem,
        method::SpaceTimeGalerkin{A, C, G}) where {
        A <: SpatialELMAnsatz, C <: SlabCoupling,
        G <: FitTo}
    throw(ArgumentError("SpatialELMAnsatz takes the initial guess Continuation(), got FitTo"))
end

function _refuse_elm_coupling(c::SlabCoupling)
    throw(ArgumentError("$(nameof(typeof(c))) cannot pair with a SpatialELMAnsatz; " *
                        "a SpatialELMAnsatz takes CoefficientRestriction"))
end

"""
    SpatialELMEvaluation{T}

The spatial basis of each component at a set of points: the points, and per component the basis
functions and their derivatives there, a row per point.
"""
struct SpatialELMEvaluation{T}
    points::Vector{T}
    value::Vector{Matrix{T}}
    slope::Vector{Matrix{T}}
end

evaluation_points(e::SpatialELMEvaluation) = e.points

"""
    SpatialELMSlab{ST, T, BC}

The cache block of a [`SpatialELMAnsatz`](@ref): the coefficient array `coeffs` of size
`(Nt, r, D)`, its interior weak form `residual`, and the top row `top` of the last solved slab;
`tabulations`, the assembly tables of each component's basis; `output` and `trace`, each
component's basis at the output grid and at the nodes of the space rule; the values and the slopes
of the time functions at the top of the slab; the space interval, the boundary condition, whether
the inflow end is the left one, `start`, the start time of the slab, `sides`, the [`SideTable`](@ref) of the slab's side values at
`[0; tnodes; 1]` in `T` (which has no column where the boundary condition carries no lift), and
sum-factorization scratch buffers `sf_val`, `sf_slp` (`qt × r`) and `wf_buf` (`qt × qx`).
"""
struct SpatialELMSlab{ST, T, BC <: BoundaryCondition}
    coeffs::Array{ST, 3}
    residual::Array{ST, 3}
    top::Matrix{ST}
    tabulations::Vector{SlabTabulation{T}}
    output::SpatialELMEvaluation{T}
    trace::SpatialELMEvaluation{T}
    top_values::Vector{T}
    top_slopes::Vector{T}
    xspan::NTuple{2, T}
    x_boundary::BC
    inflow_left::Bool
    start::Vector{T}
    sides::SideTable{T}
    sf_val::Matrix{ST}
    sf_slp::Matrix{ST}
    wf_buf::Matrix{ST}
end

# The basis of component `d`: the first one, except under `InflowOutflow`, where component 1 takes the
# basis that vanishes at the inflow end and component 2 the one that vanishes at the outflow end.
function _component_side(a::SpatialELMAnsatz, d::Integer, inflow_left::Bool)
    return (a.x_boundary isa InflowOutflow && (d == 1) != inflow_left) ? 2 : 1
end

# The time axis of the slab: the time functions on the scheme's Gauss rule on `[0, 1]`.
function _time_tabulation(a::SpatialELMAnsatz{T}) where {T}
    p = _time_degree(a.time_scheme)
    node, weight = _gauss_rule(T, _time_nodes(a.time_scheme))
    nt = p + 1
    q = length(node)
    value = [_time_function(p, k, node[i])[1] for i in 1:q, k in 1:nt]
    slope = [_time_function(p, k, node[i])[2] for i in 1:q, k in 1:nt]
    index = [k for _ in 1:q, k in 1:nt]
    return AxisTabulation{T}(nt, index, value, slope, node, weight)
end

# The space axis of one basis: dense, every function at every node. The tables are the ansatz's own
# arrays, which every cache of the ansatz reads and none writes.
function _space_tabulation(a::SpatialELMAnsatz{T}, side::Integer) where {T}
    Φ, Φx = side == 1 ? (a.Φ, a.Φx) : (a.Φ2, a.Φx2)
    q, r = size(Φ)
    index = [j for _ in 1:q, j in 1:r]
    return AxisTabulation{T}(r, index, Φ, Φx, a.nodes, a.qweights)
end

# Each component's basis at the points.
function _elm_evaluation(a::SpatialELMAnsatz{T}, points::AbstractVector,
        sides::Vector{Int}) where {T}
    value = Matrix{T}[]
    slope = Matrix{T}[]
    for side in sides
        F, Fx = _feature_matrices(a.raw, a.x_boundary, side, points)
        transform = side == 1 ? a.transform : a.transform2
        push!(value, F * transform)
        push!(slope, Fx * transform)
    end
    return SpatialELMEvaluation{T}(collect(T, points), value, slope)
end

# Reuse the ansatz's orthonormal basis matrices at its quadrature nodes `a.nodes`.
function _elm_trace_evaluation(a::SpatialELMAnsatz{T}, sides::Vector{Int}) where {T}
    value = Matrix{T}[side == 1 ? a.Φ : a.Φ2 for side in sides]
    slope = Matrix{T}[side == 1 ? a.Φx : a.Φx2 for side in sides]
    return SpatialELMEvaluation{T}(a.nodes, value, slope)
end

# The boundary conditions that lift the field read the problem's side values, and the others none.
const LiftedBoundary = Union{Dirichlet, InflowOutflow}
elm_side_components(::LiftedBoundary, D::Integer) = D
elm_side_components(::BoundaryCondition, ::Integer) = 0
function elm_tabulate_sides!(s::SpatialELMSlab{ST, T, <:LiftedBoundary}, problem) where {
        ST, T}
    tabulate_sides!(s.sides, problem, s.start[1])
end
elm_tabulate_sides!(::SpatialELMSlab, problem) = nothing

function ansatz_data(a::SpatialELMAnsatz{T, BC}, problem::LagrangianPDEProblem,
        ::Type{ST}) where {T, BC, ST}
    nt = ntime_functions(a)
    nx = nspace_functions(a)
    D = components(problem)
    inflow = _inflow_left(problem, a.x_boundary)
    sides = [_component_side(a, d, inflow) for d in 1:D]
    time = _time_tabulation(a)
    spaces = Dict(side => _space_tabulation(a, side) for side in unique(sides))
    coeffs = zeros(ST, nt, nx, D)
    qt = nquadrature(time)
    qx = length(a.nodes)
    p = _time_degree(a.time_scheme)
    slab = SpatialELMSlab{ST, T, BC}(
        coeffs, similar(coeffs), zeros(ST, nx, D),
        [SlabTabulation{T}(time, spaces[side]) for side in sides],
        _elm_evaluation(a, collect(xgrid(problem)), sides),
        _elm_trace_evaluation(a, sides),
        [_time_function(p, k, one(T))[1] for k in 1:nt],
        [_time_function(p, k, one(T))[2] for k in 1:nt],
        xspan(a), a.x_boundary, inflow, [timespan(problem)[1]],
        SideTable{T}(time.node, elm_side_components(a.x_boundary, D)),
        zeros(ST, qt, nx), zeros(ST, qt, nx), zeros(ST, qt, qx))
    elm_tabulate_sides!(slab, problem)
    return slab
end

function ansatz_data_type(::SpatialELMAnsatz{T, BC}, ::LagrangianPDEProblem,
        ::Type{ST}) where {T, BC, ST}
    return SpatialELMSlab{ST, T, BC}
end

# The start time and the side table of the slab are the data carried across caches.
function copy_ansatz_data!(c::SpatialELMSlab, d::SpatialELMSlab)
    c === d && return nothing
    c.start[1] = d.start[1]
    copy_sides!(c.sides, d.sides)
    return nothing
end

function quadrature_points(s::SpatialELMSlab)
    t = first(s.tabulations)
    return (t.time.node, t.space.node)
end

output_evaluation(s::SpatialELMSlab) = s.output
trace_evaluation(s::SpatialELMSlab) = s.trace

function _elm_slab_field_blas!(u, v, w, coeffs, tab::SlabTabulation{T}, hh::T,
        sf_val::Matrix{T}, sf_slp::Matrix{T}, d::Integer) where {T <:
                                                                 Union{Float32, Float64}}
    t, x = tab.time, tab.space
    C = view(coeffs, :, :, d)
    U = view(u, :, :, d)
    V = view(v, :, :, d)
    W = view(w, :, :, d)
    mul!(sf_val, t.value, C)
    mul!(sf_slp, t.slope, C)
    mul!(U, sf_val, transpose(x.value))
    mul!(V, sf_slp, transpose(x.value))
    for i in axes(V, 2), q in axes(V, 1)

        V[q, i] /= hh
    end
    mul!(W, sf_val, transpose(x.slope))
    return nothing
end

function _elm_slab_field_generic!(u, v, w, coeffs, tab::SlabTabulation, hh::ST,
        sf_val::Matrix{ST}, sf_slp::Matrix{ST}, d::Integer) where {ST}
    t, x = tab.time, tab.space
    qt, nt = size(t.value)
    qx, r = size(x.value)
    for j in 1:r
        for q in 1:qt
            sv = zero(ST)
            ss = zero(ST)
            for k in 1:nt
                c = coeffs[k, j, d]
                sv += c * t.value[q, k]
                ss += c * t.slope[q, k]
            end
            sf_val[q, j] = sv
            sf_slp[q, j] = ss / hh
        end
    end
    for i in 1:qx, q in 1:qt

        u[q, i, d] = zero(ST)
        v[q, i, d] = zero(ST)
        w[q, i, d] = zero(ST)
    end
    for j in 1:r
        for q in 1:qt
            sv = sf_val[q, j]
            ss = sf_slp[q, j]
            for i in 1:qx
                ψ = x.value[i, j]
                ψ′ = x.slope[i, j]
                u[q, i, d] += sv * ψ
                v[q, i, d] += ss * ψ
                w[q, i, d] += sv * ψ′
            end
        end
    end
    return nothing
end

function slab_field!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        s::SpatialELMSlab{ST, T}, x::AbstractVector{ST}, bottom, nf::Integer,
        h) where {ST, T}
    scatter!(s.coeffs, x, bottom, nf)
    hh = convert(ST, h)
    if ST <: Union{Float32, Float64} && T === ST &&
       u isa StridedArray{ST, 3} && v isa StridedArray{ST, 3} && w isa StridedArray{ST, 3}
        for d in axes(s.coeffs, 3)
            _elm_slab_field_blas!(u, v, w, s.coeffs, s.tabulations[d], hh,
                s.sf_val, s.sf_slp, d)
        end
    else
        for d in axes(s.coeffs, 3)
            _elm_slab_field_generic!(u, v, w, s.coeffs, s.tabulations[d], hh,
                s.sf_val, s.sf_slp, d)
        end
    end
    return nothing
end

function _elm_scale_wf!(wf_buf::Matrix{T}, src, tw::Vector{T}, xw::Vector{T},
        scale::T, d::Integer) where {T}
    for i in axes(wf_buf, 2)
        wx = xw[i]
        for q in axes(wf_buf, 1)
            wf_buf[q, i] = scale * (tw[q] * wx) * src[q, i, d]
        end
    end
    return nothing
end

function _elm_slab_weak_form_blas!(residual, ∂u, ∂v, ∂w, tab::SlabTabulation{T}, hh::T,
        sf_val::Matrix{T}, sf_slp::Matrix{T}, wf_buf::Matrix{T},
        d::Integer) where {T <: Union{Float32, Float64}}
    t, x = tab.time, tab.space
    _elm_scale_wf!(wf_buf, ∂u, t.weight, x.weight, hh, d)
    mul!(sf_val, wf_buf, x.value)
    _elm_scale_wf!(wf_buf, ∂w, t.weight, x.weight, hh, d)
    mul!(sf_val, wf_buf, x.slope, one(T), one(T))
    _elm_scale_wf!(wf_buf, ∂v, t.weight, x.weight, one(T), d)
    mul!(sf_slp, wf_buf, x.value)
    R = view(residual, :, :, d)
    mul!(R, transpose(t.value), sf_val)
    mul!(R, transpose(t.slope), sf_slp, one(T), one(T))
    return nothing
end

function _elm_slab_weak_form_generic!(residual, ∂u, ∂v, ∂w, tab::SlabTabulation, hh::ST,
        sf_val::Matrix{ST}, sf_slp::Matrix{ST}, wf_buf::Matrix{ST}, d::Integer) where {ST}
    t, x = tab.time, tab.space
    qt, nt = size(t.value)
    qx, r = size(x.value)
    for i in 1:qx
        wx = convert(ST, x.weight[i])
        for q in 1:qt
            wf_buf[q, i] = hh * (convert(ST, t.weight[q]) * wx) * ∂u[q, i, d]
        end
    end
    for j in 1:r
        for q in 1:qt
            acc = zero(ST)
            for i in 1:qx
                acc += wf_buf[q, i] * x.value[i, j]
            end
            sf_val[q, j] = acc
        end
    end
    for i in 1:qx
        wx = convert(ST, x.weight[i])
        for q in 1:qt
            wf_buf[q, i] = hh * (convert(ST, t.weight[q]) * wx) * ∂w[q, i, d]
        end
    end
    for j in 1:r
        for q in 1:qt
            acc = sf_val[q, j]
            for i in 1:qx
                acc += wf_buf[q, i] * x.slope[i, j]
            end
            sf_val[q, j] = acc
        end
    end
    for i in 1:qx
        wx = convert(ST, x.weight[i])
        for q in 1:qt
            wf_buf[q, i] = (convert(ST, t.weight[q]) * wx) * ∂v[q, i, d]
        end
    end
    for j in 1:r
        for q in 1:qt
            acc = zero(ST)
            for i in 1:qx
                acc += wf_buf[q, i] * x.value[i, j]
            end
            sf_slp[q, j] = acc
        end
    end
    for j in 1:r
        for k in 1:nt
            acc = zero(ST)
            for q in 1:qt
                acc += sf_val[q, j] * t.value[q, k] + sf_slp[q, j] * t.slope[q, k]
            end
            residual[k, j, d] = acc
        end
    end
    return nothing
end

function slab_weak_form!(s::SpatialELMSlab{ST, T}, ∂u, ∂v, ∂w, h) where {ST, T}
    hh = convert(ST, h)
    if ST <: Union{Float32, Float64} && T === ST
        for d in axes(s.residual, 3)
            _elm_slab_weak_form_blas!(s.residual, ∂u, ∂v, ∂w, s.tabulations[d], hh,
                s.sf_val, s.sf_slp, s.wf_buf, d)
        end
    else
        for d in axes(s.residual, 3)
            _elm_slab_weak_form_generic!(s.residual, ∂u, ∂v, ∂w, s.tabulations[d], hh,
                s.sf_val, s.sf_slp, s.wf_buf, d)
        end
    end
    return nothing
end

function free_residual!(b::AbstractVector, s::SpatialELMSlab, nf::Integer)
    _, nx, D = size(s.residual)
    for d in 1:D, j in 1:nx, k in 1:nf
        b[free_index(k, j, d, nf, nx)] = s.residual[k, j, d]
    end
    return nothing
end

function keep_top!(s::SpatialELMSlab)
    s.top .= view(s.coeffs, size(s.coeffs, 1), :, :)
    return nothing
end

function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::SpatialELMSlab{ST}, e::SpatialELMEvaluation, h) where {ST}
    nt, nx, D = size(s.coeffs)
    hh = convert(ST, h)
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for d in 1:D
        value = e.value[d]
        slope = e.slope[d]
        for j in 1:nx
            cu = zero(ST)
            cv = zero(ST)
            for k in 1:nt
                cu += s.coeffs[k, j, d] * s.top_values[k]
                cv += s.coeffs[k, j, d] * s.top_slopes[k]
            end
            cv /= hh
            for i in axes(value, 1)
                u[i, d] += cu * value[i, j]
                w[i, d] += cu * slope[i, j]
                v[i, d] += cv * value[i, j]
            end
        end
    end
    return nothing
end

"""
    dirichlet_lift(sides, d, x, xspan)

The lift `(ℓ_u, ℓ_v, ℓ_w)` of component `d` at the point `x` from the side data `sides` of the
problem's `bcs_function` at one time: `ℓ_u = (1 - s) u_a + s u_b`, `ℓ_v = (1 - s) v_a + s v_b` and
`ℓ_w = (u_b - u_a) / L`, with `s = (x - a) / L`, in the element type of `xspan`.
"""
function dirichlet_lift(sides, d::Integer, x, xspan::NTuple{2, T}) where {T}
    a, b = xspan
    L = b - a
    s = (x - a) / L
    uL, uR = convert(T, sides.left.u[d]), convert(T, sides.right.u[d])
    vL, vR = convert(T, sides.left.v[d]), convert(T, sides.right.v[d])
    ℓu = (one(T) - s) * uL + s * uR
    ℓv = (one(T) - s) * vL + s * vR
    ℓw = (uR - uL) / L
    return ℓu, ℓv, ℓw
end

"""
    inflow_lift(sides, inflow_left, T)

The lift `(ℓ_u, ℓ_v, ℓ_w)` of the transported component under [`InflowOutflow`](@ref): the inflow
value and its time derivative at the inflow end, constant in `x`, in the element type `T`.
"""
function inflow_lift(sides, inflow_left::Bool, ::Type{T}) where {T}
    side = inflow_left ? sides.left : sides.right
    return convert(T, side.u[1]), convert(T, side.v[1]), zero(T)
end

function transform_field!(u, v, w, ::RestrictionData, block::SpatialELMSlab, t̂, x, h,
        problem::LagrangianPDEProblem)
    _lift!(u, v, w, block, block.x_boundary, t̂, x, h, problem)
    return nothing
end

_lift!(u, v, w, block, ::BoundaryCondition, t̂, x, h, problem) = nothing

# The row of the slab's side table at `t̂[q]`. The core evaluates the slab at the time nodes of its
# rule and at its top, `t̂ = 1`, which are all rows of the table; any other time is refused.
@inline function elm_side_row(block::SpatialELMSlab, t̂, q::Integer)
    i = side_index(block.sides, t̂[q], q)
    i == 0 && elm_untabulated_time(t̂[q])
    return side_row(block.sides, i)
end

@noinline function elm_untabulated_time(t̂)
    throw(ArgumentError("SpatialELMAnsatz lifts its field only at the slab times 0, 1 and the " *
                        "time nodes of its rule, where the side values are tabulated, not at t̂ = $t̂"))
end

function _lift!(u, v, w, block::SpatialELMSlab, ::Dirichlet, t̂, x, h,
        problem::LagrangianPDEProblem)
    for q in axes(u, 1)
        sides = elm_side_row(block, t̂, q)
        for d in axes(u, 3), r in axes(u, 2)

            ℓu, ℓv, ℓw = dirichlet_lift(sides, d, x[r], block.xspan)
            u[q, r, d] += ℓu
            v[q, r, d] += ℓv
            w[q, r, d] += ℓw
        end
    end
    return nothing
end

function _lift!(u, v, w, block::SpatialELMSlab{ST, T}, ::InflowOutflow, t̂, x, h,
        problem::LagrangianPDEProblem) where {ST, T}
    for q in axes(u, 1)
        ℓu, ℓv, ℓw = inflow_lift(elm_side_row(block, t̂, q), block.inflow_left, T)
        for r in axes(u, 2)
            u[q, r, 1] += ℓu
            v[q, r, 1] += ℓv
            w[q, r, 1] += ℓw
        end
    end
    return nothing
end

function coupling_data(coupling::CoefficientRestriction, a::SpatialELMAnsatz,
        problem::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return RestrictionData{ST}(coupling, nspace_functions(a), components(problem))
end

function coupling_data_type(coupling::CoefficientRestriction, ::SpatialELMAnsatz,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return RestrictionData{ST, typeof(coupling)}
end

function slab_bottom!(c::SpaceTimeGalerkinCache, data::RestrictionData,
        problem::LagrangianPDEProblem, a::SpatialELMAnsatz{T}, sol) where {T}
    c.ansatz.start[1] = convert(T, slab_start(problem, sol))
    elm_tabulate_sides!(c.ansatz, problem)
    if c.steps == 0
        elm_initial_trace!(data, c, problem, a)
    else
        data.bottom .= c.ansatz.top
    end
    return nothing
end

"""
    elm_initial_trace!(data, cache, problem, ansatz)

The datum of the first slab: the initial condition less its lift at the initial time, projected on
each component's orthonormal basis, `Φᵀ W (u₀ - ℓ₀)`, and the momentum load `Φᵀ W ∂L/∂v(u₀, v₀,
w₀)` that enters with it.
"""
function elm_initial_trace!(data::RestrictionData{ST}, c::SpaceTimeGalerkinCache{ST},
        problem::LagrangianPDEProblem, a::SpatialELMAnsatz{T}) where {ST, T}
    D = components(problem)
    xq = a.nodes
    qx = length(xq)
    sampled = problem.ics_function(xq, parameters(problem))
    u0 = T[sampled.u[r, d] for r in 1:qx, d in 1:D]
    v0 = T[sampled.v[r, d] for r in 1:qx, d in 1:D]
    w0 = T[sampled.w[r, d] for r in 1:qx, d in 1:D]
    lift = zeros(T, 1, qx, D)
    _lift!(lift, zeros(T, 1, qx, D), zeros(T, 1, qx, D), c.ansatz, c.ansatz.x_boundary,
        (zero(T),), xq, timestep(problem), problem)
    ℓ0 = lift[1, :, :]
    q0 = u0 .- ℓ0
    momentum = similar(u0, ST)
    momentum_load!(momentum, problem.density, u0, v0, w0, parameters(problem); xnodes = xq)
    for d in 1:D
        tab = c.ansatz.tabulations[d]
        boundary_form!(view(data.bottom, :, d:d), view(q0, :, d:d), tab)
        boundary_form!(view(data.flux, :, d:d), view(momentum, :, d:d), tab)
    end
    return nothing
end

function coupling_update!(data::RestrictionData, x, c::SpaceTimeGalerkinCache,
        a::SpatialELMAnsatz, problem)
    data.flux .= view(c.ansatz.residual, ntime_functions(a), :, :)
    return nothing
end

# Every free row starts at the datum: the projected initial condition at the first slab, the top row
# of the previous slab after it.
function apply_guess!(c::SpaceTimeGalerkinCache, ::Continuation, a::SpatialELMAnsatz,
        problem::LagrangianPDEProblem, sol)
    bottom = c.coupling.bottom
    nf = free_rows(coupling(c.coupling), a)
    nx = nspace_functions(a)
    for d in axes(bottom, 2), j in 1:nx, k in 1:nf
        c.x[free_index(k, j, d, nf, nx)] = bottom[j, d]
    end
    return nothing
end

# The energy deviation of a run, on the ansatz's own rule.
function energy_error(problem::LagrangianPDEProblem, a::SpatialELMAnsatz, traces)
    return quadrature_energy_error(problem, space_quadrature_weights(a), traces,
        space_quadrature_nodes(a))
end

function Base.show(io::IO, a::SpatialELMAnsatz{T}) where {T}
    print(io, "SpatialELMAnsatz{$T} of $(a.raw.nfeatures) :$(a.raw.family) features, ",
        "$(ntime_functions(a)) × $(nspace_functions(a)) functions, :$(a.time_scheme), ",
        "x ∈ $(xspan(a)), $(a.x_boundary)")
end
