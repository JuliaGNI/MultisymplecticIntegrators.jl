"""
    Wave

The scalar wave equation `∂ₜ²u − c² ∂ₓ²u = 0` on `x ∈ [0, l]`, with the standing-wave exact
solution of the two lowest harmonics.

The Lagrangian density is `L = ½v² − ½c²w²`, and the exact solution is

```math
u(t, x) = (A₁\\cos(πct/l) + B₁\\sin(πct/l + π/6)) \\sin(πx/l)
        + (A₂\\cos(2πct/l) + B₂\\sin(2πct/l + π/6)) \\sin(2πx/l),
```

with `v = ∂ₜu` and `w = ∂ₓu` its derivatives.

```julia
problem = Wave.problem(timespan = (0.0, 3.0), timestep = 0.3, xstep = 0.01)
```
"""
module Wave

export default_parameters, density, problem, periodic_problem, multisymplectic_problem,
       solution_u, solution_v, solution_w, initial_data, side_data

using MultisymplecticIntegrators
import MultisymplecticIntegrators: _check_real_finite_params

const DEFAULT_PARAMETERS = (c = 0.5, A1 = 0.8, A2 = 0.0, B1 = 0.8, B2 = 0.0, l = 1.0)

default_parameters() = DEFAULT_PARAMETERS

_wave_L(u, v, w, c) = v^2 / 2 - c^2 * w^2 / 2
_wave_du(u, v, w, c) = 0
_wave_dv(u, v, w, c) = v
_wave_dw(u, v, w, c) = -c^2 * w

struct _WavePotentialL{T}
    m²::T
    β::T
end

function (f::_WavePotentialL)(u, v, w, c)
    L = v^2 / 2 - c^2 * w^2 / 2
    iszero(f.m²) || (L -= f.m² * u^2 / 2)
    iszero(f.β) || (L -= f.β * u^4 / 4)
    return L
end

struct _WavePotentialDu{T}
    m²::T
    β::T
end

function (f::_WavePotentialDu)(u, v, w, c)
    if iszero(f.m²)
        return -f.β * u^3
    elseif iszero(f.β)
        return -f.m² * u
    else
        return -f.m² * u - f.β * u^3
    end
end

"""
    density(; params = default_parameters(), m = 0.0, β = 0.0)

The Lagrangian density of the wave equation, `L = ½v² − ½c²w²`, as a [`LagrangianDensity`](@ref)
whose parameter is `c`. A non-zero mass `m` or coupling `β` adds `−½m²u² − ¼βu⁴` to the
expression, with `m` and `β` fixed at construction.
"""
function density(; params = default_parameters(), m = 0.0, β = 0.0)
    T = float(typeof(params.c))
    mT = convert(T, m)
    βT = convert(T, β)
    p = (c = params.c,)
    m² = mT^2
    if iszero(m²) && iszero(βT)
        return LagrangianDensity(_wave_L, _wave_du, _wave_dv, _wave_dw, (:c,), p, true)
    end
    return LagrangianDensity(
        _WavePotentialL{T}(m², βT), _WavePotentialDu{T}(m², βT), _wave_dv, _wave_dw,
        (:c,), p, iszero(βT))
end

@inline function _solution_type(t, x, params)
    T = float(promote_type(typeof(t), typeof(x)))
    return promote_type(T, float(typeof(params.c)), float(typeof(params.l)),
        float(typeof(params.A1)), float(typeof(params.A2)),
        float(typeof(params.B1)), float(typeof(params.B2)))
end

function solution_u(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return solution_u(t, x, convert_parameters(T, default_parameters()))
end

function solution_u(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    ω₁ = T(π) * p.c / p.l
    return (p.A1 * cos(ω₁ * t) + p.B1 * sin(ω₁ * t + T(π) / 6)) * sin(T(π) * x / p.l) +
           (p.A2 * cos(2ω₁ * t) + p.B2 * sin(2ω₁ * t + T(π) / 6)) *
           sin(2 * T(π) * x / p.l)
end

function solution_v(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return solution_v(t, x, convert_parameters(T, default_parameters()))
end

function solution_v(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    ω₁ = T(π) * p.c / p.l
    return (-p.A1 * ω₁ * sin(ω₁ * t) + p.B1 * ω₁ * cos(ω₁ * t + T(π) / 6)) *
           sin(T(π) * x / p.l) +
           (-2 * p.A2 * ω₁ * sin(2ω₁ * t) + 2 * p.B2 * ω₁ * cos(2ω₁ * t + T(π) / 6)) *
           sin(2 * T(π) * x / p.l)
end

function solution_w(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return solution_w(t, x, convert_parameters(T, default_parameters()))
end

function solution_w(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    return (p.A1 * cos(T(π) * p.c * t / p.l) +
            p.B1 * sin(T(π) * p.c * t / p.l + T(π) / 6)) * T(π) / p.l *
           cos(T(π) * x / p.l) +
           (p.A2 * cos(2 * T(π) * p.c * t / p.l) +
            p.B2 * sin(2 * T(π) * p.c * t / p.l + T(π) / 6)) * 2 * T(π) / p.l *
           cos(2 * T(π) * x / p.l)
end

"""
    initial_data(x::AbstractVector, params, D = 1, t = 0.0)

The initial data `(u = …, v = …, w = …)` at time `t`, each entry a `length(x) × D` matrix.
"""
function initial_data(x::AbstractVector, params = default_parameters(), D::Integer = 1, t = 0.0)
    field_initial_data(solutions(D), x, params, D, t)
end

"""The exact solution of the wave of `D` components, as [`field_exact`](@ref) lifts it."""
function solutions(D::Integer = 1)
    return (u = field_exact(solution_u, D), v = field_exact(solution_v, D),
        w = field_exact(solution_w, D))
end

"""
    side_data(t, xspan, params, D = 1)

The side data of the slab at the one time `t`: `left` and `right`, each `(u = …, v = …, w = …)` of
`D`-vectors evaluated directly from `solution_u`, `solution_v` and `solution_w`.
"""
function side_data(t, xspan, params = default_parameters(), D::Integer = 1)
    a, b = first(xspan), last(xspan)
    return (
        left = (u = fill(solution_u(t, a, params), D),
            v = fill(solution_v(t, a, params), D),
            w = fill(solution_w(t, a, params), D)),
        right = (u = fill(solution_u(t, b, params), D),
            v = fill(solution_v(t, b, params), D),
            w = fill(solution_w(t, b, params), D)))
end

"""
    problem(; T = Float64, D = 1, params = default_parameters(), timespan = (0.0, 3.0),
            timestep = 0.3, xspan = (0.0, 1.0), xstep = 0.01)

A [`LagrangianPDEProblem`](@ref) of the wave equation, with the massless density
`L = ½v² − ½c²w²` of which the standing wave is the exact solution. A mass or a quartic coupling is
a keyword of `density` only, because the exact solution holds for neither. Every parameter is
converted to `T`, so that the density and the energy of a `Float32` problem are evaluated in
`Float32`.
"""
function problem(; T::Type = Float64, D::Integer = 1, params = default_parameters(),
        timespan = (zero(T), T(3)), timestep = T(0.3), xspan = (zero(T), one(T)),
        xstep = T(0.01))
    params = map(T, params)
    d = density(; params = params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (T(xspan[1]), T(xspan[2]))
    s = solutions(D)
    ics = (x, p) -> field_initial_data(s, x, p, D, tspan[1])
    bcs = (t, p) -> side_data(t, xsp, p, D)
    return LagrangianPDEProblem(d;
        D = D,
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

function periodic_solution_u(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return periodic_solution_u(t, x, convert_parameters(T, default_parameters()))
end

function periodic_solution_u(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    ω₁ = 2 * T(π) * p.c / p.l
    return (p.A1 * cos(ω₁ * t) + p.B1 * sin(ω₁ * t + T(π) / 6)) * sin(2 * T(π) * x / p.l) +
           (p.A2 * cos(2 * ω₁ * t) + p.B2 * sin(2 * ω₁ * t + T(π) / 6)) *
           sin(4 * T(π) * x / p.l)
end

function periodic_solution_v(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return periodic_solution_v(t, x, convert_parameters(T, default_parameters()))
end

function periodic_solution_v(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    ω₁ = 2 * T(π) * p.c / p.l
    return (-p.A1 * ω₁ * sin(ω₁ * t) + p.B1 * ω₁ * cos(ω₁ * t + T(π) / 6)) *
           sin(2 * T(π) * x / p.l) +
           (-2 * p.A2 * ω₁ * sin(2 * ω₁ * t) + 2 * p.B2 * ω₁ * cos(2 * ω₁ * t + T(π) / 6)) *
           sin(4 * T(π) * x / p.l)
end

function periodic_solution_w(t, x)
    T = float(promote_type(typeof(t), typeof(x)))
    return periodic_solution_w(t, x, convert_parameters(T, default_parameters()))
end

function periodic_solution_w(t, x, params)
    T = _solution_type(t, x, params)
    p = convert_parameters(T, params)
    ω₁ = 2 * T(π) * p.c / p.l
    k₁ = 2 * T(π) / p.l
    return (p.A1 * cos(ω₁ * t) + p.B1 * sin(ω₁ * t + T(π) / 6)) * k₁ *
           cos(2 * T(π) * x / p.l) +
           (p.A2 * cos(2 * ω₁ * t) + p.B2 * sin(2 * ω₁ * t + T(π) / 6)) * 2 * k₁ *
           cos(4 * T(π) * x / p.l)
end

function periodic_solutions(D::Integer = 1)
    return (u = field_exact(periodic_solution_u, D),
        v = field_exact(periodic_solution_v, D),
        w = field_exact(periodic_solution_w, D))
end

function _check_periodic_xspan(
        ::Type{T}, fn::AbstractString, xsp::NTuple{2, T}, l::T) where {T}
    (isfinite(l) && l > zero(T)) || throw(ArgumentError(
        "$fn: parameter :l must be positive for periodic harmonics, got $l"))
    a, b = xsp
    (isfinite(a) && isfinite(b) && a < b) || return nothing
    width = b - a
    ratio = width / l
    k = round(ratio)
    scale = max(abs(a), abs(b), width, l)
    if !isfinite(ratio) || k < one(T) || !isfinite(k * l) ||
       abs(width - k * l) > 16 * eps(T) * scale
        throw(ArgumentError(
            "$fn: xspan width ($width) must be a positive integer multiple of params.l ($l) for periodic harmonics"))
    end
    return nothing
end

"""
    periodic_problem(; T = Float64, D = 1, params = default_parameters(),
                     timespan = (0.0, 3.0), timestep = 0.3,
                     xspan = (0.0, params.l), xstep = 0.01)

A [`LagrangianPDEProblem`](@ref) of the wave equation on `x ∈ [a, a + k l]` (`k ∈ ℤ⁺`) with
`l`-periodic standing-wave harmonics `sin(2πx/l)` and `sin(4πx/l)` as its exact solution. Every
parameter is converted to `T`.
"""
function periodic_problem(; T::Type = Float64, D::Integer = 1,
        params = default_parameters(), timespan = (zero(T), T(3)), timestep = T(0.3),
        xspan = nothing, xstep = T(0.01))
    _check_real_finite_params(T, "Wave.periodic_problem", params)
    params = map(T, params)
    d = density(; params = params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = xspan === nothing ? (zero(T), params.l) : (T(xspan[1]), T(xspan[2]))
    _check_periodic_xspan(T, "Wave.periodic_problem", xsp, params.l)
    s = periodic_solutions(D)
    ics = (x, p) -> field_initial_data(s, x, p, D, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, D, xsp)
    return LagrangianPDEProblem(d;
        D = D,
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

"""
    multisymplectic_problem(; T = Float64, D = 1, bc = :periodic,
                            params = default_parameters(), timespan = (0.0, 3.0),
                            timestep = 0.3, xspan = (0.0, params.l), xstep = 0.01)

A first-order [`MultisymplecticPDEProblem`](@ref) of the wave equation obtained via
[`covariant_legendre_transform`](@ref), with periodic (`bc = :periodic`) or Dirichlet
(`bc = :dirichlet`) boundary conditions and exact solution in `z = (u, p, π)`.
"""
function multisymplectic_problem(; T::Type = Float64, D::Integer = 1,
        bc::Symbol = :periodic, params = default_parameters(),
        timespan = (zero(T), T(3)), timestep = T(0.3),
        xspan = nothing, xstep = T(0.01))
    (bc === :periodic || bc === :dirichlet) || throw(ArgumentError(
        "Wave.multisymplectic_problem: bc must be :periodic or :dirichlet, got $bc"))
    _check_real_finite_params(T, "Wave.multisymplectic_problem", params)
    xsp = xspan === nothing ? (zero(T), T(params.l)) : xspan
    lag = bc === :periodic ?
          periodic_problem(; T = T, D = D, params = params, timespan = timespan,
        timestep = timestep, xspan = xsp, xstep = xstep) :
          problem(; T = T, D = D, params = params, timespan = timespan,
        timestep = timestep, xspan = xsp, xstep = xstep)
    return MultisymplecticIntegrators.multisymplectic_problem(lag; bc = bc)
end

end

"""
    VectorWave

The wave equation for a field `u ∈ ℝᴰ` on `x ∈ [0, l]` with zero Dirichlet data, the density

```math
L = \\tfrac{1}{2}|u_t|^2 - \\tfrac{c^2}{2}|u_x|^2 - \\tfrac{m^2}{2}|u|^2 - \\tfrac{\\beta}{4}|u|^4,
```

the exact solution of the uncoupled case `m = β = 0`, each component a standing wave of `Wave` with
amplitudes of its own, and the angular momentum `J = ∫ (u₁ ∂ₜu₂ − u₂ ∂ₜu₁) dx` of the `D = 2`
field.

`L` is invariant under a rotation of `(u, v, w)`, so `J` is conserved; a numerical integration that
loses it has lost the symmetry, which is the oracle of the vector case. The default parameters give
the two components different phases, so that `J` is not zero.

```julia
problem = VectorWave.problem(timespan = (0.0, 1.0), timestep = 0.1, xstep = 0.05)
```
"""
module VectorWave

export default_parameters, component_parameters, density, vector_density, problem,
       multisymplectic_problem, angular_momentum

using MultisymplecticIntegrators
import MultisymplecticIntegrators: derivatives, _check_real_finite_params,
                                   _check_real_finite_scalar
import ..Wave

const DEFAULT_PARAMETERS = (
    c = 0.5, l = 1.0, A1 = (0.8, 0.8), A2 = (0.0, 0.0), B1 = (0.8, 0.0),
    B2 = (0.0, 0.0))

default_parameters() = DEFAULT_PARAMETERS

"""
    component_parameters(params, i)

The parameters of `Wave` for component `i`: the shared speed `c` and length `l`, and the `i`-th
entry of each of the amplitudes `A1`, `A2`, `B1` and `B2`.
"""
function component_parameters(params, i::Integer)
    return (c = params.c, A1 = params.A1[i], A2 = params.A2[i], B1 = params.B1[i],
        B2 = params.B2[i], l = params.l)
end

"""
    VectorDensity(density, D = 2, β = 0)

The density of a component-major vector field `u ∈ ℝᴰ`: the scalar `density` summed over the `D`
components, minus the quartic coupling `¼β|u|⁴`. The scalar `density` carries no quartic term, so
that the whole is invariant under a rotation of `(u, v, w)`. `u`, `v` and `w` hold the `D`
components' values at one point, in any indexable collection of length `D`: the couplings of the
slab pass `NTuple{D}`s, and the energy diagnostics pass `Vector`s, or scalars where `D = 1`.
"""
struct VectorDensity{DT, BT, D}
    density::DT
    D::Int
    β::BT
end

function VectorDensity(density::DT, D::Integer, β::BT) where {DT, BT}
    d = Int(D)
    return VectorDensity{DT, BT, d}(density, d, β)
end

function VectorDensity{DT, BT}(density::DT, D::Integer, β::BT) where {DT, BT}
    VectorDensity(density, D, β)
end

VectorDensity(density; D::Integer = 2, β = 0.0) = VectorDensity(density, Int(D), β)

function MultisymplecticIntegrators.is_linear_density(density::VectorDensity)
    iszero(density.β) &&
        MultisymplecticIntegrators.is_linear_density(density.density)
end

MultisymplecticIntegrators._default_density_dim(density::VectorDensity) = density.D

function MultisymplecticIntegrators._density_param_defaults(density::VectorDensity)
    return density.density.params
end

function MultisymplecticIntegrators._symbolic_lagrangian(
        density::VectorDensity, D::Integer, u_vars, v_vars, w_vars, psyms,
        p_names::Tuple = Tuple(keys(density.density.params)))
    D == density.D || throw(ArgumentError(
        "covariant Legendre transform: VectorDensity has D = $(density.D), got D = $D"))
    L = sum(i -> density.density.L(u_vars[i], v_vars[i], w_vars[i], psyms...), 1:D)
    if !iszero(density.β)
        r² = sum(ui -> ui^2, u_vars)
        L = L - density.β * r²^2 / 4
    end
    return L
end

function MultisymplecticIntegrators._lagrangian_momenta(
        density::VectorDensity{DT, BT, D}, u, v, w, params, ::Val{D}) where {DT, BT, D}
    p = ntuple(d -> derivative_v(density.density, u[d], v[d], w[d], params), Val(D))
    πv = ntuple(d -> derivative_w(density.density, u[d], v[d], w[d], params), Val(D))
    return p, πv
end

function (density::VectorDensity{DT, BT, D})(u, v, w, params) where {DT, BT, D}
    length(u) == D ||
        throw(ArgumentError("expected $(D) components, got $(length(u))"))
    L = sum(i -> density.density(u[i], v[i], w[i], params), 1:D)
    if !iszero(density.β)
        r² = sum(abs2, u)
        L -= oftype(r², density.β) * r²^2 / 4
    end
    return L
end

"""
The derivatives of a vector density, component by component: those of the scalar density, and
`−β|u|²uᵢ` from the quartic coupling in `∂L/∂uᵢ`.
"""
function derivatives(density::VectorDensity{DT, BT, D}, u, v, w, params) where {DT, BT, D}
    length(u) == D ||
        throw(ArgumentError("expected $(D) components, got $(length(u))"))
    T = eltype(u)
    du = if iszero(density.β)
        ntuple(i -> T(derivative_u(density.density, u[i], v[i], w[i], params)), Val(D))
    else
        r² = sum(abs2, u)
        β = oftype(r², density.β)
        TR = typeof(r²)
        ntuple(
            i -> TR(derivative_u(density.density, u[i], v[i], w[i], params) -
                    β * r² * u[i]),
            Val(D))
    end
    return (
        u = du,
        v = ntuple(
            i -> T(derivative_v(density.density, u[i], v[i], w[i], params)),
            Val(D)),
        w = ntuple(
            i -> T(derivative_w(density.density, u[i], v[i], w[i], params)),
            Val(D)))
end

"""
    density(; params = default_parameters(), m = 0.0)

The scalar density of one component, `½v² − ½c²w² − ½m²u²`. The quartic coupling of the
components is in `vector_density`, because `¼β|u|⁴` is not a sum over the components.
"""
function density(; params = default_parameters(), m = 0.0)
    Wave.density(; params = params, m = m)
end

"""
    vector_density(; params = default_parameters(), D = 2, m = 0.0, β = 0.0)

The vector density of `D` components with the mass `m` and the quartic coupling `β`.
"""
function vector_density(; params = default_parameters(), D::Integer = 2, m = 0.0, β = 0.0)
    T = float(typeof(params.c))
    VectorDensity(density(; params = params, m = m), Int(D), convert(T, β))
end

"""
    angular_momentum(u₁, u₂, v₁, v₂, x)

`J = ∫ (u₁ v₂ − u₂ v₁) dx` by the trapezoidal rule on the grid `x`. It is the charge of the
rotation that leaves the density invariant, so an exact solution conserves it.
"""
function angular_momentum(u₁, u₂, v₁, v₂, x::AbstractVector)
    f = @. u₁ * v₂ - u₂ * v₁
    s = zero(eltype(f))
    for i in 1:(length(x) - 1)
        s += (f[i] + f[i + 1]) * (x[i + 1] - x[i]) / 2
    end
    return s
end

# Component-major exact helper evaluating a scalar wave solution function per component.
function _vector_exact(f, ncomp::Int)
    return function (t, x, p)
        if x isa AbstractVector
            return vec([f(t, xi, component_parameters(p, i)) for xi in x, i in 1:ncomp])
        end
        return [f(t, x, component_parameters(p, i)) for i in 1:ncomp]
    end
end

function _vector_side_data(fu, fv, fw, t, xa, xb, p, D::Int)
    lu = [fu(t, xa, component_parameters(p, i)) for i in 1:D]
    lv = [fv(t, xa, component_parameters(p, i)) for i in 1:D]
    lw = [fw(t, xa, component_parameters(p, i)) for i in 1:D]
    ru = [fu(t, xb, component_parameters(p, i)) for i in 1:D]
    rv = [fv(t, xb, component_parameters(p, i)) for i in 1:D]
    rw = [fw(t, xb, component_parameters(p, i)) for i in 1:D]
    return (left = (u = lu, v = lv, w = lw), right = (u = ru, v = rv, w = rw))
end

"""
    problem(; T = Float64, params = default_parameters(), timespan = (0.0, 3.0),
            timestep = 0.3, xspan = (0.0, 1.0), xstep = 0.01)

A [`LagrangianPDEProblem`](@ref) of `D = length(params.A1)` components, with zero Dirichlet data in
space and the exact solution of the uncoupled case: component `i` is the standing wave of `Wave`
with the parameters `component_parameters(params, i)`. Component `i` is column `i` of the initial
data, entry `i` of the side data, and the `i`-th stretch of the component-major exact solution.
Every parameter is converted to `T`, so that the density and the energy of a `Float32` problem are
evaluated in `Float32`.
"""
function problem(; T::Type = Float64, params = default_parameters(),
        timespan = (zero(T), T(3)), timestep = T(0.3), xspan = (zero(T), one(T)),
        xstep = T(0.01))
    D = length(params.A1)
    all(name -> length(getfield(params, name)) == D, (:A2, :B1, :B2)) ||
        throw(ArgumentError("A1, A2, B1 and B2 must hold one amplitude per component"))
    # `T.(value)` converts a scalar and a tuple of amplitudes alike.
    params = map(value -> T.(value), params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (T(xspan[1]), T(xspan[2]))
    val_D = Val(D)
    xa, xb = xsp
    ics = (x, p) -> map(hcat,
        ntuple(i -> Wave.initial_data(x, component_parameters(p, i), 1, tspan[1]), val_D)...)
    bcs = (t, p) -> _vector_side_data(
        Wave.solution_u, Wave.solution_v, Wave.solution_w, t, xa, xb, p, D)
    s = (u = _vector_exact(Wave.solution_u, D),
        v = _vector_exact(Wave.solution_v, D),
        w = _vector_exact(Wave.solution_w, D))
    return LagrangianPDEProblem(density(; params = params);
        D = D,
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

"""
    multisymplectic_problem(; T = Float64, bc = :dirichlet, params = default_parameters(),
                            m = zero(T), β = zero(T), timespan = (0.0, 3.0),
                            timestep = 0.3, xspan = (0.0, params.l), xstep = 0.01)

A first-order [`MultisymplecticPDEProblem`](@ref) of the `D`-component vector wave equation with
optional mass `m` and quartic coupling `β` (`D = length(params.A1)`). Sets `solutions = nothing`
whenever `!iszero(m) || !iszero(β)` because the standing-wave exact solution holds only for the
uncoupled massless case.
"""
function multisymplectic_problem(; T::Type = Float64, bc::Symbol = :dirichlet,
        params = default_parameters(), m = zero(T), β = zero(T),
        timespan = (zero(T), T(3)), timestep = T(0.3),
        xspan = nothing, xstep = T(0.01))
    (bc === :periodic || bc === :dirichlet) || throw(ArgumentError(
        "VectorWave.multisymplectic_problem: bc must be :periodic or :dirichlet, got $bc"))
    D = length(params.A1)
    D ≥ 1 || throw(ArgumentError("VectorWave.multisymplectic_problem: need D ≥ 1"))
    all(name -> length(getfield(params, name)) == D, (:A2, :B1, :B2)) ||
        throw(ArgumentError("A1, A2, B1 and B2 must hold one amplitude per component"))
    _check_real_finite_params(T, "VectorWave.multisymplectic_problem", params)
    params = map(value -> T.(value), params)
    mT = _check_real_finite_scalar(T, "VectorWave.multisymplectic_problem", "m", m)
    βT = _check_real_finite_scalar(T, "VectorWave.multisymplectic_problem", "β", β)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = xspan === nothing ? (zero(T), params.l) : (T(xspan[1]), T(xspan[2]))
    bc === :periodic &&
        Wave._check_periodic_xspan(T, "VectorWave.multisymplectic_problem", xsp, params.l)
    sol_u_fn = bc === :periodic ? Wave.periodic_solution_u : Wave.solution_u
    sol_v_fn = bc === :periodic ? Wave.periodic_solution_v : Wave.solution_v
    sol_w_fn = bc === :periodic ? Wave.periodic_solution_w : Wave.solution_w
    s_raw = (u = _vector_exact(sol_u_fn, D),
        v = _vector_exact(sol_v_fn, D),
        w = _vector_exact(sol_w_fn, D))
    ics = (x, p) -> field_initial_data(s_raw, x, p, D, tspan[1])
    xa, xb = xsp
    bcs = (t, p) -> _vector_side_data(sol_u_fn, sol_v_fn, sol_w_fn, t, xa, xb, p, D)
    dens = vector_density(; params = (c = params.c,), D = D, m = mT, β = βT)
    sol_out = (iszero(mT) && iszero(βT)) ? s_raw : nothing
    lag = LagrangianPDEProblem(dens;
        D = D,
        ics_function = ics,
        bcs_function = bcs,
        solutions = sol_out,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
    return MultisymplecticIntegrators.multisymplectic_problem(lag; bc = bc)
end

end
