"""
    ZoomComposedAnsatz(q₀, q̇₀; nq, width, zoom_max = 0.82, inertia = 2e-3)

The local-zoom pullback of a Dirichlet sine basis, for a [`SeparableLagrangianPDEProblem`](@ref)
with `x_boundary = Dirichlet()` on a box of `d = 1` or `2` dimensions: each axis `μ` of the box
`[a_μ, b_μ]`, of length `L_μ`, is warped by the map

```math
x(ξ) = a + L \\frac{g(ξ) - g(a)}{g(b) - g(a)}, \\qquad
g(ξ) = ξ - γ σ \\tanh\\!\\left(\\frac{ξ - c}{σ}\\right), \\qquad
γ = \\mathrm{zoom\\_max} \\cdot \\frac{1}{1 + e^{-β}},
```

with `σ = width`, which fixes both sides and refines the resolution around the centre `c` by the
factor `1 / (1 - γ)`, and the field is a sine series in the reference coordinates `ξ`,

```math
u(x(ξ)) = U(ξ) = \\sum_{m_1, …, m_d = 1}^{M} C_{m_1 … m_d} \\prod_{μ=1}^d
    \\sqrt{2 / L_μ} \\sin\\!\\big(m_μ π (ξ_μ - a_μ) / L_μ\\big) .
```

The state `q` holds `(c_1, β_1, …, c_d, β_d, vec(C))`, `C` an `M × ⋯ × M` array in column order,
so `n = 2d + M^d` entries, and `integrate` infers `M` from `n`. The centre `c` is in box
coordinates and is not wrapped; a centre outside the box is valid. The logistic is formed from
`exp(-|β|)`, so that the map and its derivatives are finite at every finite `β`. `zoom_max = 0` is
the static sine series, whose warp entries carry the inertia alone.

The Lagrangian is the pullback of the problem's density to the tensor grid of `nq` midpoint nodes
per axis, `ξ_i = a + (i - ½) L / nq`, each of weight `L / nq`, with the measure `Π_μ J_μ`,
`J_μ = ∂x_μ/∂ξ_μ`, the transported velocity `u_t = U_t - Σ_μ (ẋ_μ / J_μ) ∂U/∂ξ_μ` and the gradient
`∂u/∂x_μ = (∂U/∂ξ_μ) / J_μ`, plus the inertia `½ inertia Σ_{j ≤ 2d} q̇_j²` on the warp entries. The
inertia keeps the mass matrix nonsingular where the field vanishes. On the midpoint nodes the sine
basis and its derivative are discretely orthogonal, and the derivative of mode `nq` vanishes at
every node, so `nq` must exceed `M`.

The ansatz is no `SpaceTimeAnsatz`: `integrate(problem, ansatz)` takes it directly, as it takes a
[`VariationalFTTAnsatz`](@ref), and steps it by the same midpoint variational integrator.

The method holds for boxes of moderate scale, a width above the node spacing `L / nq` and a field
that the `M` modes resolve. Boxes of a side near `1e±8`, `floatmax` or `floatmin`, a width below
the node spacing or of the order of `floatmax`, and amplitudes beyond the resolvable frequency lie
outside it.

Throws a `DimensionMismatch` where `q̇₀` and `q₀` differ in length, and an `ArgumentError` for an
empty state, for a `Bool`, non-real or non-finite entry, for `nq < 2`, for a `width` that is not
finite and positive, for a `zoom_max` outside `[0, 1)`, for an `inertia` that is negative or not
finite, and for a `width`, `zoom_max` or `inertia` that is a `Bool` or not real. `integrate` checks
the rest, as its docstring says. `integrate`, `zoom_lagrangian`, `zoom_mass_matrix`, `zoom_step`,
`zoom_map`, `zoom_inverse` and `zoom_field` throw an `ArgumentError` for a problem with
`x_boundary = Periodic()` or more than two dimensions.
"""
struct ZoomComposedAnsatz{S <: AbstractFloat, P <: AbstractFloat}
    q₀::Vector{S}
    q̇₀::Vector{S}
    nq::Int
    width::P
    zoom_max::P
    inertia::P
end

function ZoomComposedAnsatz(q₀::AbstractVector, q̇₀::AbstractVector; nq::Integer, width,
        zoom_max = 0.82, inertia = 2e-3)
    fn = "ZoomComposedAnsatz"
    isempty(q₀) && throw(ArgumentError("$fn: the state must be non-empty"))
    length(q̇₀) == length(q₀) || throw(DimensionMismatch(
        "$fn: q̇₀ has length $(length(q̇₀)) and q₀ has length $(length(q₀))"))
    S = _audit_float_type(fn, q₀, q̇₀)
    q = _to_finite_vector(S, fn, "q₀", q₀)
    q̇ = _to_finite_vector(S, fn, "q̇₀", q̇₀)
    nq ≥ 2 || throw(ArgumentError("$fn: nq must be at least 2, got $nq"))
    σ = _real_scalar(float, width, "$fn: width", true)
    σ > zero(σ) || throw(ArgumentError("$fn: width must be positive, got $σ"))
    γ = _real_scalar(float, zoom_max, "$fn: zoom_max", true)
    γ < one(γ) || throw(ArgumentError("$fn: zoom_max must lie in [0, 1), got $γ"))
    ε = _real_scalar(float, inertia, "$fn: inertia", true)
    P = promote_type(typeof(σ), typeof(γ), typeof(ε))
    return ZoomComposedAnsatz{S, P}(q, q̇, Int(nq), P(σ), P(γ), P(ε))
end

# The data of the action in the problem's element type `T`: the box, the modes and the nodes per
# axis, the parameters of the density and of the warp, and per axis the sine basis `Φ`, its first
# and its second derivative at the midpoint nodes, each `nq × M`.
struct ZoomModel{d, T} <: SeparableModel{d, T}
    lower::NTuple{d, T}
    upper::NTuple{d, T}
    lengths::NTuple{d, T}
    M::Int
    nq::Int
    c::T
    m::T
    β::T
    trap::NTuple{d, T}
    width::T
    zoom_max::T
    inertia::T
    ξ::NTuple{d, Vector{T}}
    Φ::NTuple{d, Matrix{T}}
    dΦ::NTuple{d, Matrix{T}}
    ddΦ::NTuple{d, Matrix{T}}
end

# The number of modes per axis of a state of `n` entries on a box of `d` dimensions, `n = 2d + M^d`.
function _zoom_modes(d::Int, n::Int)
    k = n - 2d
    M = d == 1 ? k : isqrt(max(k, 0))
    (k ≥ 1 && M^d == k) || throw(DimensionMismatch(
        "a state on a $d-dimensional box has 2d + M^d entries for an integer " *
        "M ≥ 1, got $n"))
    return M
end

# Lightweight stack-allocated geometry of a `ZoomComposedAnsatz` box for point queries
# (`zoom_map`, `zoom_inverse`, `zoom_field`) that need no quadrature node or basis tables.
struct _ZoomGeometry{d, T}
    lower::NTuple{d, T}
    upper::NTuple{d, T}
    lengths::NTuple{d, T}
    M::Int
    width::T
    zoom_max::T
end

function _zoom_geometry(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz) where {d, T}
    x_boundary(problem) isa Dirichlet || throw(ArgumentError(
        "ZoomComposedAnsatz takes a Dirichlet() box, got $(x_boundary(problem))"))
    d ≤ 2 || throw(ArgumentError(
        "ZoomComposedAnsatz takes a box of one or two dimensions, got $d"))
    sides = xspan(problem)
    M = _zoom_modes(d, length(ansatz.q₀))
    lower = map(first, sides)
    upper = map(last, sides)
    lengths = map(s -> s[2] - s[1], sides)
    return _ZoomGeometry{d, T}(lower, upper, lengths, M,
        convert(T, ansatz.width), convert(T, ansatz.zoom_max))
end

function vftt_model(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz) where {d, T}
    geom = _zoom_geometry(problem, ansatz)
    lower, upper, lengths, M = geom.lower, geom.upper, geom.lengths, geom.M
    nq = ansatz.nq
    ξ = map((a, L) -> [a + (2i - 1) * L / (2nq) for i in 1:nq], lower, lengths)
    # sin(m π (ξ_i - a) / L) with (ξ_i - a) / L = (2i - 1) / (2nq), exactly
    θ(i, m) = T(m * (2i - 1)) / (2nq)
    Φ = map(L -> [sqrt(2 / L) * sinpi(θ(i, m)) for i in 1:nq, m in 1:M], lengths)
    dΦ = map(L -> [sqrt(2 / L) * (m * T(π) / L) * cospi(θ(i, m)) for i in 1:nq, m in 1:M],
        lengths)
    ddΦ = map(
        L -> [-sqrt(2 / L) * (m * T(π) / L)^2 * sinpi(θ(i, m)) for i in 1:nq, m in 1:M],
        lengths)
    return ZoomModel{d, T}(lower, upper, lengths, M, nq, problem.c, problem.m, problem.β,
        problem.trap, geom.width, geom.zoom_max,
        convert(T, ansatz.inertia), ξ, Φ, dΦ, ddΦ)
end

# The logistic `s = 1 / (1 + e^{-β})` and its derivative `s (1 - s)`, from `e = exp(-|β|)` on each
# sign. One comparison selects both the exponent and the form, so that the two agree at `β = ±0`
# for a `ForwardDiff.Dual`, whose `signbit` and `abs` disagree there.
@inline function _zoom_logistic(β)
    if β ≥ 0
        e = exp(-β)
        s = 1 / (1 + e)
    else
        e = exp(β)
        s = e / (1 + e)
    end
    return s, e / (1 + e)^2
end

# The warp of axis `μ` at the reference coordinate `ξ` for the centre `c` and the zoom parameter
# `β`, and along the velocity `(ċ, β̇)`: the position `x`, the Jacobian `J = ∂x/∂ξ`, its derivative
# `J_ξ = ∂J/∂ξ` and the velocity `ẋ`.
@inline function _zoom_warp(
        model::Union{ZoomModel, _ZoomGeometry}, μ::Int, ξ, c, β, ċ, β̇)
    a = model.lower[μ]
    b = model.upper[μ]
    σ = model.width
    s, s′ = _zoom_logistic(β)
    γ = model.zoom_max * s
    γ̇ = model.zoom_max * s′ * β̇
    t_ξ = tanh((ξ - c) / σ)
    t_a = tanh((a - c) / σ)
    t_b = tanh((b - c) / σ)
    sech²_ξ = 1 - t_ξ^2
    num = (ξ - a) - γ * σ * (t_ξ - t_a)
    den = (b - a) - γ * σ * (t_b - t_a)
    scale = (b - a) / den
    x = a + scale * num
    J = scale * (1 - γ * sech²_ξ)
    J_ξ = scale * 2 * γ * sech²_ξ * t_ξ / σ
    # the time derivative of g(z) = z - γ σ tanh((z - c) / σ) at z = ξ, a and b
    ġ(t) = -γ̇ * σ * t + γ * (1 - t^2) * ċ
    ẋ = scale * ((ġ(t_ξ) - ġ(t_a)) - (num / den) * (ġ(t_b) - ġ(t_a)))
    return x, J, J_ξ, ẋ
end

# The positions, the Jacobians and the transport velocities `ẋ / J` of axis `μ` at its nodes,
# written into `x`, `J` and `v`, with the axis-wide warp constants hoisted out of the node loop.
function _zoom_axis!(x::Vector{S}, J::Vector{S}, v::Vector{S},
        model::ZoomModel{d, T}, μ::Int, c, β, ċ, β̇) where {d, T, S}
    a = model.lower[μ]
    b = model.upper[μ]
    σ = model.width
    s, s′ = _zoom_logistic(β)
    γ = model.zoom_max * s
    γ̇ = model.zoom_max * s′ * β̇
    t_a = tanh((a - c) / σ)
    t_b = tanh((b - c) / σ)
    den = (b - a) - γ * σ * (t_b - t_a)
    scale = (b - a) / den
    ġ_a = -γ̇ * σ * t_a + γ * (1 - t_a^2) * ċ
    ġ_b = -γ̇ * σ * t_b + γ * (1 - t_b^2) * ċ
    dġ_ba = ġ_b - ġ_a
    ξs = model.ξ[μ]
    @inbounds for i in 1:(model.nq)
        ξ = ξs[i]
        t_ξ = tanh((ξ - c) / σ)
        sech²_ξ = 1 - t_ξ^2
        num = (ξ - a) - γ * σ * (t_ξ - t_a)
        xi = a + scale * num
        Ji = scale * (1 - γ * sech²_ξ)
        ġ_ξ = -γ̇ * σ * t_ξ + γ * sech²_ξ * ċ
        ẋi = scale * ((ġ_ξ - ġ_a) - (num / den) * dġ_ba)
        x[i] = xi
        J[i] = Ji
        v[i] = ẋi / Ji
    end
    return nothing
end

# In-place tensor-product evaluation of `C` on the node grid into `out`, using `tmp` (`nq × M`)
# for `d = 2`. Generic in `S` (floats, nested `ForwardDiff.Dual`s, and `RunningError`s).
function _tensor_apply!(out::Vector{S}, ::Matrix{S},
        A::NTuple{1, Matrix{T}}, C::AbstractVector) where {S, T}
    A1 = A[1]
    nq, M = size(A1)
    fill!(out, zero(S))
    @inbounds for m in 1:M
        cm = C[m]
        for i in 1:nq
            out[i] += A1[i, m] * cm
        end
    end
    return out
end

function _tensor_apply!(out::Matrix{S}, tmp::Matrix{S},
        A::NTuple{2, Matrix{T}}, C::AbstractMatrix) where {S, T}
    A1, A2 = A
    nq, M = size(A1)
    fill!(tmp, zero(S))
    @inbounds for m2 in 1:M, m1 in 1:M

        c = C[m1, m2]
        for i in 1:nq
            tmp[i, m2] += A1[i, m1] * c
        end
    end
    fill!(out, zero(S))
    @inbounds for j in 1:nq, m2 in 1:M

        a = A2[j, m2]
        for i in 1:nq
            out[i, j] += tmp[i, m2] * a
        end
    end
    return out
end

# Reusable workspace for `_zoom_energies` / `_vftt_lagrangian` on a `ZoomModel{d}`, typed by the
# promoted evaluation scalar type `S` (floats, single or nested `ForwardDiff.Dual`s).
struct _ZoomScratch{d, S}
    U::Array{S, d}
    Ut::Array{S, d}
    Uξ::NTuple{d, Array{S, d}}
    tmp::Matrix{S}
    x::NTuple{d, Vector{S}}
    J::NTuple{d, Vector{S}}
    v::NTuple{d, Vector{S}}
end

function _ZoomScratch{d, S}(nq::Int, M::Int) where {d, S}
    dims = ntuple(_ -> nq, Val(d))
    return _ZoomScratch{d, S}(
        Array{S, d}(undef, dims),
        Array{S, d}(undef, dims),
        ntuple(_ -> Array{S, d}(undef, dims), Val(d)),
        Matrix{S}(undef, d == 2 ? nq : 0, d == 2 ? M : 0),
        ntuple(_ -> Vector{S}(undef, nq), Val(d)),
        ntuple(_ -> Vector{S}(undef, nq), Val(d)),
        ntuple(_ -> Vector{S}(undef, nq), Val(d)))
end

function _vftt_lagrangian_scratch(
        model::ZoomModel{d, T}, n::Int, ::Type{S} = T) where {d, T, S}
    return _ZoomScratch{d, S}(model.nq, model.M)
end

# The coefficient array of the state `q`, an `M × ⋯ × M` view of its entries after the warp.
function _zoom_coefficients(model::ZoomModel{d}, q) where {d}
    return reshape(view(q, (2d + 1):length(q)), ntuple(_ -> model.M, Val(d)))
end

# The kinetic energy `½ ∫ u_t² + ½ inertia Σ_{j ≤ 2d} q̇_j²` and the potential energy
# `∫ ½ c² |∇u|² + ½ (m² + Σ_μ (ω_μ² (x_μ - x̄_μ)² - c ω_μ)) u² + ¼ β u⁴` of the pullback rule at
# `(q, q̇)`, reusing `scratch`.
function _zoom_energies(model::ZoomModel{d, T}, q, q̇,
        scratch::_ZoomScratch{d, S}) where {d, T, S}
    Base.require_one_based_indexing(q, q̇)
    expected = 2d + model.M^d
    length(q) == expected || throw(DimensionMismatch(
        "_zoom_energies: q has length $(length(q)), expected $expected"))
    length(q̇) == expected || throw(DimensionMismatch(
        "_zoom_energies: q̇ has length $(length(q̇)), expected $expected"))
    dims = ntuple(_ -> model.nq, Val(d))
    (size(scratch.U) == dims && size(scratch.Ut) == dims &&
     all(a -> size(a) == dims, scratch.Uξ) &&
     (d == 1 || size(scratch.tmp) == (model.nq, model.M)) &&
     all(a -> length(a) == model.nq, scratch.x) &&
     all(a -> length(a) == model.nq, scratch.J) &&
     all(a -> length(a) == model.nq, scratch.v)) || throw(DimensionMismatch(
        "_zoom_energies: scratch sizes do not match $dims / ($(model.nq), $(model.M))"))
    P = promote_type(T, eltype(q), eltype(q̇))
    promote_type(S, P) === S || throw(ArgumentError(
        "_zoom_energies: scratch element type $S would narrow $P"))
    Cq = _zoom_coefficients(model, q)
    Cq̇ = _zoom_coefficients(model, q̇)
    U, Ut, Uξ, tmp = scratch.U, scratch.Ut, scratch.Uξ, scratch.tmp
    _tensor_apply!(U, tmp, model.Φ, Cq)
    _tensor_apply!(Ut, tmp, model.Φ, Cq̇)
    for ν in 1:d
        Aν = ntuple(μ -> μ == ν ? model.dΦ[μ] : model.Φ[μ], Val(d))
        _tensor_apply!(Uξ[ν], tmp, Aν, Cq)
    end
    for μ in 1:d
        _zoom_axis!(scratch.x[μ], scratch.J[μ], scratch.v[μ],
            model, μ, q[2μ - 1], q[2μ], q̇[2μ - 1], q̇[2μ])
    end
    centre = map((a, b) -> (a + b) / 2, model.lower, model.upper)
    c = model.c
    c² = c^2
    m² = model.m^2
    β_half = model.β / 2
    xs, Js, vs = scratch.x, scratch.J, scratch.v
    kinetic = zero(S)
    potential = zero(S)
    @inbounds for I in CartesianIndices(U)
        measure = one(S)
        ut = zero(S) + Ut[I]
        gradient² = zero(S)
        trap = zero(S) + m²
        for μ in 1:d
            i = I[μ]
            Jμ = Js[μ][i]
            uξ = Uξ[μ][I]
            measure *= Jμ
            ut -= vs[μ][i] * uξ
            gradient² += (uξ / Jμ)^2
            ω = model.trap[μ]
            trap += ω^2 * (xs[μ][i] - centre[μ])^2 - c * ω
        end
        u = U[I]
        u² = u^2
        kinetic += measure * ut^2
        potential += measure * (c² * gradient² + trap * u² + β_half * u²^2)
    end
    w = prod(model.lengths) / model.nq^d
    inertia = zero(S)
    @inbounds for j in 1:(2d)
        inertia += q̇[j]^2
    end
    return (w * kinetic + model.inertia * inertia) / 2, w * potential / 2
end

function _zoom_energies(model::ZoomModel{d, T}, q, q̇) where {d, T}
    S = promote_type(T, eltype(q), eltype(q̇))
    return _zoom_energies(model, q, q̇, _ZoomScratch{d, S}(model.nq, model.M))
end

_vftt_kinetic(model::ZoomModel, q, q̇) = first(_zoom_energies(model, q, q̇))

function _vftt_lagrangian(model::ZoomModel, q, q̇)
    kinetic, potential = _zoom_energies(model, q, q̇)
    return kinetic - potential, kinetic + potential
end

function _vftt_lagrangian(model::ZoomModel, q, q̇, scratch::_ZoomScratch)
    kinetic, potential = _zoom_energies(model, q, q̇, scratch)
    return kinetic - potential, kinetic + potential
end

# Axis-wise Jacobian `J` and unit warp transport sensitivities `-∂x/∂c / J` and `-∂x/∂β / J`
# at the nodes of axis `μ`, for the analytical mass matrix of a `ZoomModel`.
function _zoom_mass_axis(model::ZoomModel{d, T}, μ::Int, c, β, ::Type{S}) where {d, T, S}
    a = model.lower[μ]
    b = model.upper[μ]
    σ = model.width
    s, s′ = _zoom_logistic(β)
    γ = model.zoom_max * s
    γ_β = model.zoom_max * s′
    t_a = tanh((a - c) / σ)
    t_b = tanh((b - c) / σ)
    den = (b - a) - γ * σ * (t_b - t_a)
    scale = (b - a) / den
    gc_a = γ * (1 - t_a^2)
    gc_b = γ * (1 - t_b^2)
    dgc_ba = gc_b - gc_a
    gβ_a = -γ_β * σ * t_a
    gβ_b = -γ_β * σ * t_b
    dgβ_ba = gβ_b - gβ_a
    nq = model.nq
    ξs = model.ξ[μ]
    J = Vector{S}(undef, nq)
    vc = Vector{S}(undef, nq)
    vβ = Vector{S}(undef, nq)
    @inbounds for i in 1:nq
        ξ = ξs[i]
        t_ξ = tanh((ξ - c) / σ)
        sech²_ξ = 1 - t_ξ^2
        num = (ξ - a) - γ * σ * (t_ξ - t_a)
        frac = num / den
        Ji = scale * (1 - γ * sech²_ξ)
        xc = scale * ((γ * sech²_ξ - gc_a) - frac * dgc_ba)
        xβ = scale * ((-γ_β * σ * t_ξ - gβ_a) - frac * dgβ_ba)
        J[i] = Ji
        vc[i] = -xc / Ji
        vβ[i] = -xβ / Ji
    end
    return J, vc, vβ
end

# Analytical mass matrix `M = ∂²T_kin/∂q̇²` of a `ZoomModel{d, T}` at `q`:
# - warp-warp block (`2d × 2d`): weighted Gram matrix of the warp tangent columns plus `inertia I`;
# - warp-mode block (`2d × M^d`): separable projection of each weighted warp tangent onto `Φ`;
# - mode-mode block (`M^d × M^d`): Kronecker product of 1D weighted basis Gram matrices
#   `G_μ = Φ_μᵀ Diag(J_μ) Φ_μ`.
# Generic in `S = promote_type(T, eltype(q))`, so `ForwardDiff.Dual` inputs pass through.
function _vftt_mass_matrix(model::ZoomModel{d, T}, q::AbstractVector) where {d, T}
    Base.require_one_based_indexing(q)
    M_modes = model.M
    nq = model.nq
    n = 2d + M_modes^d
    length(q) == n || throw(DimensionMismatch(
        "_vftt_mass_matrix: q has length $(length(q)), expected $n"))
    S = promote_type(T, eltype(q))
    Cq = _zoom_coefficients(model, q)
    dims = ntuple(_ -> nq, Val(d))
    tmp = Matrix{S}(undef, d == 2 ? nq : 0, d == 2 ? M_modes : 0)
    Uξ = ntuple(Val(d)) do ν
        out = Array{S, d}(undef, dims)
        Aν = ntuple(μ -> μ == ν ? model.dΦ[μ] : model.Φ[μ], Val(d))
        _tensor_apply!(out, tmp, Aν, Cq)
        out
    end
    axes_data = ntuple(μ -> _zoom_mass_axis(model, μ, q[2μ - 1], q[2μ], S), Val(d))
    w = prod(model.lengths) / nq^d
    M_mat = Matrix{S}(undef, n, n)

    # 1D weighted basis Gram matrices G_μ = Φ_μᵀ Diag(J_μ) Φ_μ.
    G = ntuple(Val(d)) do μ
        Jμ = axes_data[μ][1]
        Φμ = model.Φ[μ]
        Gμ = Matrix{S}(undef, M_modes, M_modes)
        @inbounds for m2 in 1:M_modes, m1 in 1:m2

            acc = zero(S)
            for i in 1:nq
                acc += Jμ[i] * Φμ[i, m1] * Φμ[i, m2]
            end
            Gμ[m1, m2] = acc
            Gμ[m2, m1] = acc
        end
        Gμ
    end

    # Mode-mode block.
    if d == 1
        G1 = G[1]
        @inbounds for m2 in 1:M_modes, m1 in 1:M_modes

            M_mat[2 + m1, 2 + m2] = w * G1[m1, m2]
        end
    else
        G1, G2 = G[1], G[2]
        @inbounds for k2 in 1:M_modes, k1 in 1:M_modes

            col = 4 + k1 + (k2 - 1) * M_modes
            for m2 in 1:M_modes
                g2 = w * G2[m2, k2]
                row_base = 4 + (m2 - 1) * M_modes
                for m1 in 1:M_modes
                    M_mat[row_base + m1, col] = g2 * G1[m1, k1]
                end
            end
        end
    end

    # Warp columns J_w[a] at grid nodes (a = 1..2d) and warp-warp + warp-mode blocks.
    Jw = ntuple(Val(2d)) do a
        μ = (a + 1) ÷ 2
        vμ = isodd(a) ? axes_data[μ][2] : axes_data[μ][3]
        uξ = Uξ[μ]
        col = Array{S, d}(undef, dims)
        @inbounds for I in CartesianIndices(col)
            col[I] = vμ[I[μ]] * uξ[I]
        end
        col
    end

    # Warp-warp block.
    @inbounds for b in 1:(2d), a in 1:b

        Ja, Jb = Jw[a], Jw[b]
        acc = zero(S)
        if d == 1
            J1 = axes_data[1][1]
            for i in 1:nq
                acc += J1[i] * Ja[i] * Jb[i]
            end
        else
            J1, J2 = axes_data[1][1], axes_data[2][1]
            for j in 1:nq
                j2 = J2[j]
                inner = zero(S)
                for i in 1:nq
                    inner += J1[i] * Ja[i, j] * Jb[i, j]
                end
                acc += j2 * inner
            end
        end
        val = w * acc + (a == b ? model.inertia : zero(S))
        M_mat[a, b] = val
        M_mat[b, a] = val
    end

    # Warp-mode block.
    if d == 1
        J1 = axes_data[1][1]
        Φ1 = model.Φ[1]
        @inbounds for a in 1:2
            Ja = Jw[a]
            for m in 1:M_modes
                acc = zero(S)
                for i in 1:nq
                    acc += J1[i] * Ja[i] * Φ1[i, m]
                end
                val = w * acc
                M_mat[a, 2 + m] = val
                M_mat[2 + m, a] = val
            end
        end
    else
        J1, J2 = axes_data[1][1], axes_data[2][1]
        Φ1, Φ2 = model.Φ[1], model.Φ[2]
        @inbounds for a in 1:4
            Ja = Jw[a]
            fill!(tmp, zero(S))
            for m2 in 1:M_modes, j in 1:nq

                scale2 = J2[j] * Φ2[j, m2]
                for i in 1:nq
                    tmp[i, m2] += scale2 * Ja[i, j]
                end
            end
            for m2 in 1:M_modes
                base = 4 + (m2 - 1) * M_modes
                for m1 in 1:M_modes
                    acc = zero(S)
                    for i in 1:nq
                        acc += J1[i] * Φ1[i, m1] * tmp[i, m2]
                    end
                    val = w * acc
                    M_mat[a, base + m1] = val
                    M_mat[base + m1, a] = val
                end
            end
        end
    end
    return M_mat
end

"""
    zoom_lagrangian(problem, ansatz, q, q̇) -> (L, E)

The Lagrangian `L = T_kin - V` and the energy `E = T_kin + V` of the state `(q, q̇)` of a
[`ZoomComposedAnsatz`](@ref), the pullback of the density of `problem` to the tensor grid of
`ansatz.nq` midpoint nodes per axis, the inertia of the warp entries included in `T_kin`. Generic
in the element types of `q` and `q̇`, which may be nested `ForwardDiff.Dual`s; both values have the
element type that promotes those with the problem's.
"""
function zoom_lagrangian(problem::SeparableLagrangianPDEProblem,
        ansatz::ZoomComposedAnsatz, q::AbstractVector, q̇::AbstractVector)
    return _vftt_lagrangian(vftt_model(problem, ansatz), q, q̇)
end

"""
    zoom_mass_matrix(problem, ansatz, q) -> M

The mass matrix `M = ∂²L/∂q̇²` of a [`ZoomComposedAnsatz`](@ref) at the state `q`, the inertia of
the warp entries included, assembled analytically from the warp and basis derivatives of the
kinetic energy, which is quadratic in `q̇`. Generic in the element type of `q`.
"""
function zoom_mass_matrix(problem::SeparableLagrangianPDEProblem,
        ansatz::ZoomComposedAnsatz, q::AbstractVector)
    return _vftt_mass_matrix(vftt_model(problem, ansatz), q)
end

"""
    zoom_map(problem, ansatz, q, μ, ξ) -> (x, J)

The position `x(ξ)` and the Jacobian `J = ∂x/∂ξ` of the warp of axis `μ` of a
[`ZoomComposedAnsatz`](@ref) at the reference coordinate `ξ`, for the warp entries
`(q[2μ - 1], q[2μ])` of the state `q`. Generic in the element types of `q` and `ξ`.
"""
function zoom_map(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz,
        q::AbstractVector, μ::Integer, ξ::Real)
    geom = _zoom_geometry(problem, ansatz)
    x, J, _, _ = _zoom_warp(geom, Int(μ), ξ, q[2μ - 1], q[2μ], false, false)
    return x, J
end

# The reference coordinate `ξ` of the point `x` of axis `μ`, by bisection of the increasing warp
# on `[a, b]`; the bisection stops where the midpoint equals an end or the bracket is at most
# `4 eps(T) max(|a|, |b|)`.
function _zoom_inverse(
        model::Union{ZoomModel{d, T}, _ZoomGeometry{d, T}}, μ::Int, c::T, β::T,
        x::T) where {d, T}
    a = model.lower[μ]
    b = model.upper[μ]
    a ≤ x ≤ b ||
        throw(ArgumentError("x must lie in the box, got $x on side $μ, [$a, $b]"))
    # a comparison with NaN is false, so the bisection would walk a NaN warp to the side `a`
    (isfinite(c) && isfinite(β)) || throw(ArgumentError(
        "the warp entries must be finite, got c = $c and β = $β on side $μ"))
    lo, hi = a, b
    tol = 4 * eps(T) * max(abs(a), abs(b))
    while hi - lo > tol
        mid = (lo + hi) / 2
        (mid == lo || mid == hi) && break
        if first(_zoom_warp(model, μ, mid, c, β, zero(T), zero(T))) < x
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

"""
    zoom_inverse(problem, ansatz, q, μ, x) -> ξ

The reference coordinate `ξ` of the point `x` of axis `μ` under the warp of a
[`ZoomComposedAnsatz`](@ref) at the state `q`, by bisection on the side `[a, b]` in the problem's
element type `T`, to a bracket of `4 eps(T) max(|a|, |b|)`. Throws an `ArgumentError` for an `x`
outside the side, and for a warp entry `q[2μ - 1]` or `q[2μ]` that is not finite in `T`.
"""
function zoom_inverse(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz, q::AbstractVector{<:AbstractFloat}, μ::Integer,
        x::Real) where {d, T}
    geom = _zoom_geometry(problem, ansatz)
    return _zoom_inverse(geom, Int(μ), T(q[2μ - 1]), T(q[2μ]), T(x))
end

# The field `U(ξ) = Σ C Π_μ √(2/L_μ) sin(m_μ π (ξ_μ - a_μ) / L_μ)` of the state `q` at the
# reference point `ξ`, evaluated in the element type `T` without heap allocations.
function _zoom_value(
        model::Union{ZoomModel{1, T}, _ZoomGeometry{1, T}}, q, ξ::NTuple{1, T}) where {T}
    M = model.M
    a1 = model.lower[1]
    L1 = model.lengths[1]
    s1 = sqrt(2 / L1)
    u1 = (ξ[1] - a1) / L1
    acc = zero(T)
    @inbounds for m in 1:M
        acc += T(q[2 + m]) * (s1 * sinpi(m * u1))
    end
    return acc
end

function _zoom_value(
        model::Union{ZoomModel{2, T}, _ZoomGeometry{2, T}}, q, ξ::NTuple{2, T}) where {T}
    M = model.M
    a1, a2 = model.lower
    L1, L2 = model.lengths
    s1 = sqrt(2 / L1)
    s2 = sqrt(2 / L2)
    u1 = (ξ[1] - a1) / L1
    u2 = (ξ[2] - a2) / L2
    acc = zero(T)
    @inbounds for m2 in 1:M
        φ2 = s2 * sinpi(m2 * u2)
        base = 4 + (m2 - 1) * M
        inner = zero(T)
        for m1 in 1:M
            inner += T(q[base + m1]) * (s1 * sinpi(m1 * u1))
        end
        acc += inner * φ2
    end
    return acc
end

"""
    zoom_field(problem, ansatz, q, x) -> u

The field `u(x)` of the state `q` of a [`ZoomComposedAnsatz`](@ref) at the point `x::NTuple{d}` of
the box, in the problem's element type `T`: the reference point by bisection of the inverse warp of
each axis, as [`zoom_inverse`](@ref) gives it, and the sine series there. The bisection makes the
field no differentiable function of `q`: `q` takes float entries only, converted to `T`. Throws an
`ArgumentError` for a point outside the box, and for a warp entry of `q` that is not finite in `T`.
"""
function zoom_field(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz, q::AbstractVector{<:AbstractFloat},
        x::NTuple{d, Real}) where {d, T}
    geom = _zoom_geometry(problem, ansatz)
    Base.require_one_based_indexing(q)
    expected = 2d + geom.M^d
    length(q) == expected || throw(DimensionMismatch(
        "zoom_field: q has length $(length(q)), expected $expected"))
    ξ = ntuple(μ -> _zoom_inverse(geom, μ, T(q[2μ - 1]), T(q[2μ]), T(x[μ])), Val(d))
    return _zoom_value(geom, q, ξ)
end

# Tags for the nested 1-variable second derivative `d²/ds² u(x_i; q + s q̇)|_{s=0}` in `_zoom_perp`.
struct _ZoomCurvTag1 end
struct _ZoomCurvTag2 end
≺(::Type{Tag{_ZoomCurvTag1, T}}, ::Type{Tag{_ZoomCurvTag2, T}}) where {T} = true
≺(::Type{Tag{_ZoomCurvTag2, T}}, ::Type{Tag{_ZoomCurvTag1, T}}) where {T} = false

# Reusable workspace for `_zoom_perp`, eliminating per-step grid, tangent, and nested-Dual
# allocations across `vftt_run`.
struct _ZoomPerpWorkspace{d, T, D2}
    U::Array{T, d}
    Uξ::NTuple{d, Array{T, d}}
    Uξξ::NTuple{d, Array{T, d}}
    tmp::Matrix{T}
    axis::NTuple{d, Vector{NTuple{5, T}}}
    a_pde::Vector{T}
    a_curv::Vector{T}
    weights::Vector{T}
    J_u::Matrix{T}
    Φ_dd::NTuple{d, Matrix{D2}}
    C_dd::Array{D2, d}
    U_dd::Array{D2, d}
    tmp_dd::Matrix{D2}
end

function _ZoomPerpWorkspace(model::ZoomModel{d, T}) where {d, T}
    nq = model.nq
    M = model.M
    n = 2d + M^d
    dims = ntuple(_ -> nq, Val(d))
    N = nq^d
    D1 = Dual{Tag{_ZoomCurvTag1, T}, T, 1}
    D2 = Dual{Tag{_ZoomCurvTag2, T}, D1, 1}
    return _ZoomPerpWorkspace{d, T, D2}(
        Array{T, d}(undef, dims),
        ntuple(_ -> Array{T, d}(undef, dims), Val(d)),
        ntuple(_ -> Array{T, d}(undef, dims), Val(d)),
        Matrix{T}(undef, d == 2 ? nq : 0, d == 2 ? M : 0),
        ntuple(_ -> Vector{NTuple{5, T}}(undef, nq), Val(d)),
        Vector{T}(undef, N),
        Vector{T}(undef, N),
        Vector{T}(undef, N),
        Matrix{T}(undef, N, n),
        ntuple(_ -> Matrix{D2}(undef, nq, M), Val(d)),
        Array{D2, d}(undef, ntuple(_ -> M, Val(d))),
        Array{D2, d}(undef, dims),
        Matrix{D2}(undef, d == 2 ? nq : 0, d == 2 ? M : 0))
end

# The normal-manifold residual of the state `(q, q̇)` at the physical nodes `x_i = x(ξ_i)`, with
# the weights `w Π_μ J_μ`: `a_pde = c² Δu - (m² + trap) u - β u³`, the Laplacian pulled back as
# `∂²u/∂x_μ² = (∂²U/∂ξ_μ² - (J_ξ / J) ∂U/∂ξ_μ) / J²`; `a_curv = d²/ds² u(x_i; q + s q̇)` at
# `s = 0`, through the separable 1D implicit derivatives of the inverse warp in nested Dual
# arithmetic; and the tangent map `J_u = ∂u(x_i)/∂q`, whose warp columns are
# `-(∂U/∂ξ_μ / J_μ) ∂x_μ/∂q_j`. `NaN` for a state that is not finite, or whose terms are not,
# which a step that does not succeed can leave.
function _zoom_perp(model::ZoomModel{d, T}, q::AbstractVector{T},
        q̇::AbstractVector{T}, ws::_ZoomPerpWorkspace{d, T, D2}) where {d, T, D2}
    Base.require_one_based_indexing(q, q̇)
    nq = model.nq
    M = model.M
    expected = 2d + M^d
    length(q) == expected || throw(DimensionMismatch(
        "_zoom_perp: q has length $(length(q)), expected $expected"))
    length(q̇) == expected || throw(DimensionMismatch(
        "_zoom_perp: q̇ has length $(length(q̇)), expected $expected"))
    dims = ntuple(_ -> nq, Val(d))
    mode_dims = ntuple(_ -> M, Val(d))
    N = nq^d
    (size(ws.U) == dims &&
     all(a -> size(a) == dims, ws.Uξ) &&
     all(a -> size(a) == dims, ws.Uξξ) &&
     (d == 1 || size(ws.tmp) == (nq, M)) &&
     all(a -> length(a) == nq, ws.axis) &&
     length(ws.a_pde) == N &&
     length(ws.a_curv) == N &&
     length(ws.weights) == N &&
     size(ws.J_u) == (N, expected) &&
     all(a -> size(a) == (nq, M), ws.Φ_dd) &&
     size(ws.C_dd) == mode_dims &&
     size(ws.U_dd) == dims &&
     (d == 1 || size(ws.tmp_dd) == (nq, M))) || throw(DimensionMismatch(
        "_zoom_perp: workspace sizes do not match $dims / ($nq, $M)"))
    C = _zoom_coefficients(model, q)
    Cq̇ = _zoom_coefficients(model, q̇)
    U, Uξ, Uξξ, tmp = ws.U, ws.Uξ, ws.Uξξ, ws.tmp
    _tensor_apply!(U, tmp, model.Φ, C)
    for ν in 1:d
        Aν = ntuple(μ -> μ == ν ? model.dΦ[μ] : model.Φ[μ], Val(d))
        _tensor_apply!(Uξ[ν], tmp, Aν, C)
        Aν_dd = ntuple(μ -> μ == ν ? model.ddΦ[μ] : model.Φ[μ], Val(d))
        _tensor_apply!(Uξξ[ν], tmp, Aν_dd, C)
    end
    # per axis and node: x, J, J_ξ, and ∂x/∂c and ∂x/∂β as the velocities of unit warp rates
    axis = ws.axis
    for μ in 1:d
        c, β = q[2μ - 1], q[2μ]
        ξs = model.ξ[μ]
        ax = axis[μ]
        @inbounds for i in 1:(model.nq)
            ξ = ξs[i]
            x, J, J_ξ, x_c = _zoom_warp(model, μ, ξ, c, β, one(T), zero(T))
            x_β = last(_zoom_warp(model, μ, ξ, c, β, zero(T), one(T)))
            ax[i] = (x, J, J_ξ, x_c, x_β)
        end
    end
    centre = map((a, b) -> (a + b) / 2, model.lower, model.upper)
    w = prod(model.lengths) / model.nq^d
    grid = CartesianIndices(U)
    a_pde, a_curv, weights, J_u = ws.a_pde, ws.a_curv, ws.weights, ws.J_u
    modes = CartesianIndices(C)
    @inbounds for (k, I) in enumerate(grid)
        laplacian = zero(T)
        measure = one(T)
        trap = model.m^2
        for μ in 1:d
            x, J, J_ξ, x_c, x_β = axis[μ][I[μ]]
            laplacian += (Uξξ[μ][I] - (J_ξ / J) * Uξ[μ][I]) / J^2
            measure *= J
            ω = model.trap[μ]
            trap += ω^2 * (x - centre[μ])^2 - model.c * ω
            J_u[k, 2μ - 1] = -(Uξ[μ][I] / J) * x_c
            J_u[k, 2μ] = -(Uξ[μ][I] / J) * x_β
        end
        u = U[I]
        a_pde[k] = model.c^2 * laplacian - trap * u - model.β * u^3
        weights[k] = w * measure
        for (j, K) in enumerate(modes)
            φ = one(T)
            for μ in 1:d
                φ *= model.Φ[μ][I[μ], K[μ]]
            end
            J_u[k, 2d + j] = φ
        end
    end
    # separable 1D inverse-warp two-step Newton correction in nested Dual arithmetic along
    # `q + s q̇` at `s = 0`: `dual_partials(dual_partials(U_dd[k], 1), 1) == d²/ds² u(x_k; q + s q̇)|_{s=0}`
    T1 = Tag{_ZoomCurvTag1, T}
    T2 = Tag{_ZoomCurvTag2, T}
    s_dd = Dual{T2}(Dual{T1}(zero(T), one(T)), Dual{T1}(one(T), zero(T)))
    for μ in 1:d
        c_dd = q[2μ - 1] + s_dd * q̇[2μ - 1]
        β_dd = q[2μ] + s_dd * q̇[2μ]
        a_μ = model.lower[μ]
        L_μ = model.lengths[μ]
        scale_μ = sqrt(2 / L_μ)
        ξs = model.ξ[μ]
        ax = axis[μ]
        Φμ = ws.Φ_dd[μ]
        @inbounds for i in 1:(model.nq)
            ξ₀ = ξs[i]
            x_i = ax[i][1]
            x₁, J₁, _, _ = _zoom_warp(model, μ, ξ₀, c_dd, β_dd, false, false)
            ξ₁ = ξ₀ - (x₁ - x_i) / J₁
            x₂, J₂, _, _ = _zoom_warp(model, μ, ξ₁, c_dd, β_dd, false, false)
            ξ₂ = ξ₁ - (x₂ - x_i) / J₂
            u_ξ = (ξ₂ - a_μ) / L_μ
            for m in 1:M
                Φμ[i, m] = scale_μ * sinpi(m * u_ξ)
            end
        end
    end
    C_dd = ws.C_dd
    @inbounds for I in eachindex(C_dd)
        C_dd[I] = C[I] + s_dd * Cq̇[I]
    end
    _tensor_apply!(ws.U_dd, ws.tmp_dd, ws.Φ_dd, C_dd)
    @inbounds for k in eachindex(a_curv)
        a_curv[k] = dual_partials(dual_partials(ws.U_dd[k], 1), 1)
    end
    (all(isfinite, a_pde) && all(isfinite, a_curv) && all(isfinite, J_u) &&
     all(w -> isfinite(w) && w > zero(T), weights)) || return T(NaN)
    return normal_manifold_residual(a_pde, a_curv, J_u, weights).residual
end

function _zoom_perp(model::ZoomModel{d, T}, q::AbstractVector{T},
        q̇::AbstractVector{T}) where {d, T}
    return _zoom_perp(model, q, q̇, _ZoomPerpWorkspace(model))
end

_perp_trace(::ZoomModel{d, T}, N::Int) where {d, T} = Vector{T}(undef, N + 1)
_perp_workspace(model::ZoomModel) = _ZoomPerpWorkspace(model)
function _perp_record!(R_perp::Vector, k::Int, model::ZoomModel, q, q̇,
        ws::_ZoomPerpWorkspace)
    R_perp[k] = _zoom_perp(model, q, q̇, ws)
    return nothing
end

_degeneracy_note(::ZoomModel) = "; a positive inertia covers the warp of a vanishing field"

# The start of a run in the problem's element type: the state, the velocity and the model, with the
# checks that need `d` and `T`; `vftt_model` refuses a box that is not Dirichlet or has more than
# two dimensions.
function vftt_start(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz) where {d, T}
    model = vftt_model(problem, ansatz)
    ansatz.nq > model.M || throw(ArgumentError(
        "integrate: nq must exceed the number of modes per axis M = $(model.M), got $(ansatz.nq)"))
    q₀ = _to_finite_vector(T, "integrate", "q₀", ansatz.q₀)
    q̇₀ = _to_finite_vector(T, "integrate", "q̇₀", ansatz.q̇₀)
    (isfinite(model.width) && model.width > zero(T)) || throw(ArgumentError(
        "integrate: width must be finite and positive in $T, got $(model.width)"))
    model.zoom_max < one(T) || throw(ArgumentError(
        "integrate: zoom_max must lie below 1 in $T, got $(model.zoom_max)"))
    isfinite(model.inertia) || throw(ArgumentError(
        "integrate: inertia must be finite in $T, got $(model.inertia)"))
    return q₀, q̇₀, model
end

"""
    zoom_step(problem, ansatz, q_n, p_n; guess = nothing) -> (q_{n+1}, p_{n+1})

One step of the variational integrator of a [`ZoomComposedAnsatz`](@ref) from `(q_n, p_n)`, in the
problem's element type, `Float32` or `Float64`, by the rule of [`vftt_step`](@ref): the solve of
`∂S/∂q_n(q_n, q_{n+1}) + p_n = 0` for `q_{n+1}` and the momentum `p_{n+1} = ∂S/∂q_{n+1}`, starting
at `guess`, and at `q_n + h M(q_n)⁻¹ p_n` where `guess` is `nothing`. GeometricSolvers'
`StationarityProblem` refuses a `ForwardDiff.Dual` iterate, so forward-mode differentiation does not
pass through the step. Throws an `ErrorException` where the step does not converge.
"""
function zoom_step(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz,
        q_n::AbstractVector, p_n::AbstractVector; guess = nothing)
    return _model_step(
        "zoom_step", vftt_model(problem, ansatz), timestep(problem), q_n, p_n,
        guess)
end

"""
    integrate(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz;
        on_failure = :warn)
        -> (; times, q, p, energy, cond_M, R_perp, residual, bound, converged)

Integrate the φ⁴ field of `problem`, a box of one or two dimensions with `x_boundary =
Dirichlet()`, in the state of `ansatz` by the midpoint variational integrator of
[`VariationalFTTAnsatz`](@ref), with the same solve, stop, guesses and records: the discrete action
`S(q_n, q_{n+1}) = h L((q_n + q_{n+1}) / 2, (q_{n+1} - q_n) / h)`, solved by GeometricSolvers'
`Newton` with `LUFactorization` and `Backtracking` at `f_abstol = 8 eps(T)` raised by the step's
round-off bound, `f_reltol = 0`, in the max norm and with at least two Newton steps.

Returns the fields of the `VariationalFTTAnsatz` run and `R_perp`: the normal-manifold residual
`‖(I - P)(a_pde - a_curv)‖ / ‖a_pde‖` of [`normal_manifold_residual`](@ref) at the physical nodes
`x(ξ_i)` with the weights `w Π_μ J_μ`, at the states of `energy` — `(q₀, q̇₀)`, then the midpoint
state and the difference velocity of each step — and `NaN` at a state that is not finite. Where
`a_pde` vanishes, as at a state with `C = 0`, the entry is the absolute residual
`‖(I - P)(a_pde - a_curv)‖`, as `normal_manifold_residual` returns it. `a_pde`
is the field's acceleration that the PDE asks for, `a_curv` the second derivative of the field at
the fixed nodes along the velocity, and `P` the projection on the tangent space of the ansatz.
`R_perp` is evaluated at the run's own state, so it does not contain the projection error of the
initial data and does not compare two ansätze; read it beside that error.
Every field but `converged` is in the element type `T` of the problem.

A step that does not converge warns with `on_failure = :warn`, the default, and the run goes on;
with `on_failure = :error` it throws an `ErrorException`. Both name the step, its residual and its
bound. Any other value of `on_failure` throws an `ArgumentError` before the first step.

Throws an `ArgumentError` for a problem with `x_boundary = Periodic()` or more than two
dimensions, for `nq ≤ M`, for a `width`, `zoom_max` or `inertia` that leaves its range in `T`, for
an entry that is not finite in `T`, for an action, an energy or a mass matrix that is not finite at
the start, for a mass matrix at the start that `legendre_nondegeneracy` reports degenerate, and for
an element type other than `Float32` and `Float64`; and a `DimensionMismatch` for a state whose
length is not `2d + M^d` for an integer `M ≥ 1`.

```julia
problem = SeparableLagrangianPDEProblem(; xspan = ((0, 2π),), timespan = (0.0, 0.4),
    timestep = 0.04, c = 1, m = sqrt(0.15), β = 0.75, x_boundary = Dirichlet())
q₀ = [2.4, 1.8, 0.3, 0.1, -0.2, 0.0, 0.05, 0.0]
q̇₀ = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
result = integrate(problem, ZoomComposedAnsatz(q₀, q̇₀; nq = 32, width = 0.9))
```
"""
function integrate(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz;
        on_failure = :warn)
    return vftt_run(vftt_step!, problem, ansatz; on_failure)
end
