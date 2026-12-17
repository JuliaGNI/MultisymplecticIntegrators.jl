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
        "integrate: a state on a $d-dimensional box has 2d + M^d entries for an integer " *
        "M ≥ 1, got $n"))
    return M
end

function vftt_model(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz) where {d, T}
    x_boundary(problem) isa Dirichlet || throw(ArgumentError(
        "ZoomComposedAnsatz takes a Dirichlet() box, got $(x_boundary(problem))"))
    d ≤ 2 || throw(ArgumentError(
        "ZoomComposedAnsatz takes a box of one or two dimensions, got $d"))
    sides = xspan(problem)
    M = _zoom_modes(d, length(ansatz.q₀))
    nq = ansatz.nq
    lower = map(first, sides)
    upper = map(last, sides)
    lengths = map(s -> s[2] - s[1], sides)
    ξ = map((a, L) -> [a + (2i - 1) * L / (2nq) for i in 1:nq], lower, lengths)
    # sin(m π (ξ_i - a) / L) with (ξ_i - a) / L = (2i - 1) / (2nq), exactly
    θ(i, m) = T(m * (2i - 1)) / (2nq)
    Φ = map(L -> [sqrt(2 / L) * sinpi(θ(i, m)) for i in 1:nq, m in 1:M], lengths)
    dΦ = map(L -> [sqrt(2 / L) * (m * π / L) * cospi(θ(i, m)) for i in 1:nq, m in 1:M],
        lengths)
    ddΦ = map(L -> [-sqrt(2 / L) * (m * π / L)^2 * sinpi(θ(i, m)) for i in 1:nq, m in 1:M],
        lengths)
    return ZoomModel{d, T}(lower, upper, lengths, M, nq, problem.c, problem.m, problem.β,
        problem.trap, convert(T, ansatz.width), convert(T, ansatz.zoom_max),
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
@inline function _zoom_warp(model::ZoomModel, μ::Int, ξ, c, β, ċ, β̇)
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

# The positions, the Jacobians and the transport velocities `ẋ / J` of axis `μ` at its nodes, for
# the warp entries `(c, β)` and their velocities `(ċ, β̇)`.
function _zoom_axis(model::ZoomModel{d, T}, μ::Int, c, β, ċ, β̇) where {d, T}
    S = promote_type(T, typeof(c), typeof(β), typeof(ċ), typeof(β̇))
    nq = model.nq
    x = Vector{S}(undef, nq)
    J = Vector{S}(undef, nq)
    v = Vector{S}(undef, nq)
    for i in 1:nq
        x[i], J[i], _, ẋ = _zoom_warp(model, μ, model.ξ[μ][i], c, β, ċ, β̇)
        v[i] = ẋ / J[i]
    end
    return x, J, v
end

# The values of the coefficient array `C` on the node grid, with the matrix `A[μ]` of axis `μ`
# applied along that axis.
_tensor_apply(A::NTuple{1, AbstractMatrix}, C::AbstractVector) = A[1] * C
_tensor_apply(A::NTuple{2, AbstractMatrix}, C::AbstractMatrix) = A[1] * C * transpose(A[2])

# The coefficient array of the state `q`, an `M × ⋯ × M` view of its entries after the warp.
function _zoom_coefficients(model::ZoomModel{d}, q) where {d}
    return reshape(view(q, (2d + 1):length(q)), ntuple(_ -> model.M, Val(d)))
end

# The field `U` and its derivatives `∂U/∂ξ_ν` at the nodes, for the coefficients `C`.
function _zoom_grid(model::ZoomModel{d}, C) where {d}
    U = _tensor_apply(model.Φ, C)
    Uξ = ntuple(
        ν -> _tensor_apply(ntuple(μ -> μ == ν ? model.dΦ[μ] : model.Φ[μ], Val(d)), C),
        Val(d))
    return U, Uξ
end

# The kinetic energy `½ ∫ u_t² + ½ inertia Σ_{j ≤ 2d} q̇_j²` and the potential energy
# `∫ ½ c² |∇u|² + ½ (m² + Σ_μ (ω_μ² (x_μ - x̄_μ)² - c ω_μ)) u² + ¼ β u⁴` of the pullback rule at
# `(q, q̇)`.
function _zoom_energies(model::ZoomModel{d, T}, q, q̇) where {d, T}
    S = promote_type(T, eltype(q), eltype(q̇))
    U, Uξ = _zoom_grid(model, _zoom_coefficients(model, q))
    Ut = _tensor_apply(model.Φ, _zoom_coefficients(model, q̇))
    warps = ntuple(μ -> _zoom_axis(model, μ, q[2μ - 1], q[2μ], q̇[2μ - 1], q̇[2μ]), Val(d))
    centre = map((a, b) -> (a + b) / 2, model.lower, model.upper)
    c = model.c
    kinetic = zero(S)
    potential = zero(S)
    for I in CartesianIndices(U)
        measure = one(S)
        ut = zero(S) + Ut[I]
        gradient² = zero(S)
        trap = zero(S) + model.m^2
        for μ in 1:d
            x, J, v = warps[μ]
            i = I[μ]
            measure *= J[i]
            ut -= v[i] * Uξ[μ][I]
            gradient² += (Uξ[μ][I] / J[i])^2
            ω = model.trap[μ]
            trap += ω^2 * (x[i] - centre[μ])^2 - c * ω
        end
        u = U[I]
        kinetic += measure * ut^2
        potential += measure * (c^2 * gradient² + trap * u^2 + model.β * u^4 / 2)
    end
    w = prod(model.lengths) / model.nq^d
    inertia = zero(S)
    for j in 1:(2d)
        inertia += q̇[j]^2
    end
    return (w * kinetic + model.inertia * inertia) / 2, w * potential / 2
end

_vftt_kinetic(model::ZoomModel, q, q̇) = first(_zoom_energies(model, q, q̇))

function _vftt_lagrangian(model::ZoomModel, q, q̇)
    kinetic, potential = _zoom_energies(model, q, q̇)
    return kinetic - potential, kinetic + potential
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
the warp entries included, by forward-mode differentiation of the kinetic energy, which is
quadratic in `q̇`. Generic in the element type of `q`.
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
    model = vftt_model(problem, ansatz)
    x, J, _, _ = _zoom_warp(model, Int(μ), ξ, q[2μ - 1], q[2μ], false, false)
    return x, J
end

# The reference coordinate `ξ` of the point `x` of axis `μ`, by bisection of the increasing warp
# on `[a, b]`; the bisection stops where the midpoint equals an end or the bracket is at most
# `4 eps(T) max(|a|, |b|)`.
function _zoom_inverse(model::ZoomModel{d, T}, μ::Int, c::T, β::T, x::T) where {d, T}
    a = model.lower[μ]
    b = model.upper[μ]
    a ≤ x ≤ b ||
        throw(ArgumentError("zoom_field: x must lie in the box, got $x on side $μ, [$a, $b]"))
    # a comparison with NaN is false, so the bisection would walk a NaN warp to the side `a`
    (isfinite(c) && isfinite(β)) || throw(ArgumentError(
        "zoom_field: the warp entries must be finite, got c = $c and β = $β on side $μ"))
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
    model = vftt_model(problem, ansatz)
    return _zoom_inverse(model, Int(μ), T(q[2μ - 1]), T(q[2μ]), T(x))
end

# The field `U(ξ) = Σ C Π_μ √(2/L_μ) sin(m_μ π (ξ_μ - a_μ) / L_μ)` of the state `p` at the
# reference point `ξ`.
function _zoom_value(model::ZoomModel{d, T}, p, ξ::NTuple{d}) where {d, T}
    φ = ntuple(
        μ -> [sqrt(2 / model.lengths[μ]) *
              sinpi(m * (ξ[μ] - model.lower[μ]) / model.lengths[μ]) for m in 1:(model.M)],
        Val(d))
    C = _zoom_coefficients(model, p)
    u = zero(promote_type(T, eltype(p), map(eltype, φ)...))
    for K in CartesianIndices(C)
        term = zero(u) + C[K]
        for μ in 1:d
            term *= φ[μ][K[μ]]
        end
        u += term
    end
    return u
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
    model = vftt_model(problem, ansatz)
    p = Vector{T}(q)
    ξ = ntuple(μ -> _zoom_inverse(model, μ, p[2μ - 1], p[2μ], T(x[μ])), Val(d))
    return _zoom_value(model, p, ξ)
end

# The field at the fixed physical point `x` for the state `p`, whose reference point `ξ₀` is that
# of `x` for the primal state: two Newton corrections `ξ ← ξ - (x(ξ) - x) / J(ξ)` from `ξ₀` carry
# the implicit derivatives of the inverse warp to second order in the partials of `p`.
function _zoom_value_at(model::ZoomModel{d}, p, ξ₀::NTuple{d}, x::NTuple{d}) where {d}
    ξ = ntuple(Val(d)) do μ
        c, β = p[2μ - 1], p[2μ]
        x₁, J₁, _, _ = _zoom_warp(model, μ, ξ₀[μ], c, β, false, false)
        ξ₁ = ξ₀[μ] - (x₁ - x[μ]) / J₁
        x₂, J₂, _, _ = _zoom_warp(model, μ, ξ₁, c, β, false, false)
        ξ₁ - (x₂ - x[μ]) / J₂
    end
    return _zoom_value(model, p, ξ)
end

# The normal-manifold residual of the state `(q, q̇)` at the physical nodes `x_i = x(ξ_i)`, with
# the weights `w Π_μ J_μ`: `a_pde = c² Δu - (m² + trap) u - β u³`, the Laplacian pulled back as
# `∂²u/∂x_μ² = (∂²U/∂ξ_μ² - (J_ξ / J) ∂U/∂ξ_μ) / J²`; `a_curv = d²/ds² u(x_i; q + s q̇)` at
# `s = 0`, through the implicit derivatives of the inverse warp; and the tangent map
# `J_u = ∂u(x_i)/∂q`, whose warp columns are `-(∂U/∂ξ_μ / J_μ) ∂x_μ/∂q_j`. `NaN` for a state that
# is not finite, or whose terms are not, which a step that does not succeed can leave.
function _zoom_perp(model::ZoomModel{d, T}, q::AbstractVector{T},
        q̇::AbstractVector{T}) where {d, T}
    n = length(q)
    C = _zoom_coefficients(model, q)
    U, Uξ = _zoom_grid(model, C)
    Uξξ = ntuple(
        ν -> _tensor_apply(ntuple(μ -> μ == ν ? model.ddΦ[μ] : model.Φ[μ], Val(d)),
            C), Val(d))
    # per axis and node: x, J, J_ξ, and ∂x/∂c and ∂x/∂β as the velocities of unit warp rates
    axis = ntuple(Val(d)) do μ
        c, β = q[2μ - 1], q[2μ]
        map(model.ξ[μ]) do ξ
            x, J, J_ξ, x_c = _zoom_warp(model, μ, ξ, c, β, one(T), zero(T))
            x_β = last(_zoom_warp(model, μ, ξ, c, β, zero(T), one(T)))
            (x, J, J_ξ, x_c, x_β)
        end
    end
    centre = map((a, b) -> (a + b) / 2, model.lower, model.upper)
    w = prod(model.lengths) / model.nq^d
    grid = CartesianIndices(U)
    N = length(grid)
    a_pde = Vector{T}(undef, N)
    weights = Vector{T}(undef, N)
    J_u = zeros(T, N, n)
    modes = CartesianIndices(C)
    for (k, I) in enumerate(grid)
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
    points = map(I -> ntuple(μ -> axis[μ][I[μ]][1], Val(d)), vec(grid))
    references = map(I -> ntuple(μ -> model.ξ[μ][I[μ]], Val(d)), vec(grid))
    # the field at the nodes along `q + s q̇`, and its second derivative in `s` at `s = 0` as the
    # Jacobian of its Jacobian, one partial at each level
    field(s) = (p = q .+ s[1] .* q̇;
        map((ξ₀, x) -> _zoom_value_at(model, p, ξ₀, x), references, points))
    rate(s) = vec(jacobian(field, s, JacobianConfig(field, s, Chunk{1}())))
    s₀ = [zero(T)]
    a_curv = vec(jacobian(rate, s₀, JacobianConfig(rate, s₀, Chunk{1}())))
    (all(isfinite, a_pde) && all(isfinite, a_curv) && all(isfinite, J_u) &&
     all(w -> isfinite(w) && w > zero(T), weights)) || return T(NaN)
    return normal_manifold_residual(a_pde, a_curv, J_u, weights).residual
end

_perp_trace(::ZoomModel{d, T}, N::Int) where {d, T} = Vector{T}(undef, N + 1)
function _perp_record!(R_perp::Vector, k::Int, model::ZoomModel, q, q̇)
    R_perp[k] = _zoom_perp(model, q, q̇)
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
    integrate(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz)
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
Every field but `converged` is in the element type `T` of the problem.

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
function integrate(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz)
    return vftt_run(vftt_step!, problem, ansatz)
end
