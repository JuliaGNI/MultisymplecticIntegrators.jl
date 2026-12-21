"""
    SineGordon

The nonlinear sine-Gordon equation `c ∂ₜ²u − ∂ₓ²u = −sin(u)` on `x ∈ [0, l]`, with the exact
solution of the travelling kink.

The Lagrangian density is `L = ½(c v² − w²) − (1 − cos(u))`, whose vacuum `u = v = w = 0` has
zero energy, and the exact solution is

```math
u(t, x) = 4\\arctan(\\exp(γ (x - v t))), \\qquad γ = 1 / \\sqrt{1 - c v²},
```

with `v = ∂ₜu` and `w = ∂ₓu` its derivatives. `γ` is a function of `c` and the kink velocity, so
the parameters are `(c, velocity)` and a kink exists only where `c velocity² < 1`.

```julia
problem = SineGordon.problem(timespan = (0.0, 10.0), timestep = 1.0, xstep = 0.01)
```
"""
module SineGordon

export default_parameters, density, problem, periodic_problem, multisymplectic_problem,
       solution_u, solution_v, solution_w, lorentz_factor

using Symbolics
using MultisymplecticIntegrators

const DEFAULT_PARAMETERS = (c = 4.0, velocity = 0.25)

default_parameters() = DEFAULT_PARAMETERS

"""
    lorentz_factor(params)

`γ = 1 / √(1 − c velocity²)`. Throws `ArgumentError` where the kink has no solution, which is
where `c velocity² ≥ 1`.
"""
function lorentz_factor(params)
    β² = params.c * params.velocity^2
    β² < 1 || throw(ArgumentError("the kink needs c * velocity² < 1, got $β²"))
    return 1 / sqrt(1 - β²)
end

"""
    density(; params = default_parameters())

The Lagrangian density `L = ½(c v² − w²) − (1 − cos(u))`, whose parameter is `c`. Its energy
density `½(c v² + w²) + 1 − cos(u)` is zero at the vacua `u = 2πn`, `v = w = 0`, and positive
elsewhere.
"""
function density(; params = default_parameters())
    u = Symbolics.variable(:u)
    v = Symbolics.variable(:v)
    w = Symbolics.variable(:w)
    c = Symbolics.variable(:c)
    L = (c * v^2 - w^2) / 2 - (1 - cos(u))
    return LagrangianDensity(L, u, v, w; params = (c = params.c,))
end

function solution_u(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    γ = T(lorentz_factor(params))
    return 4 * atan(exp(γ * (x - p.velocity * t)))
end

function solution_v(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    γ = T(lorentz_factor(params))
    ξ = γ * (x - p.velocity * t)
    return -4 * γ * p.velocity * exp(ξ) / (1 + exp(ξ)^2)
end

function solution_w(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    γ = T(lorentz_factor(params))
    ξ = γ * (x - p.velocity * t)
    return 4 * γ * exp(ξ) / (1 + exp(ξ)^2)
end

"""The exact solution of the kink of `D` components, as [`field_exact`](@ref) lifts it."""
function solutions(D::Integer = 1)
    return (u = field_exact(solution_u, D), v = field_exact(solution_v, D),
        w = field_exact(solution_w, D))
end

"""
    problem(; T = Float64, D = 1, params = default_parameters(), timespan = (0.0, 10.0),
            timestep = 1.0, xspan = (0.0, 1.0), xstep = 0.01)

A [`LagrangianPDEProblem`](@ref) of the sine-Gordon equation. Throws `ArgumentError` where
`c * velocity² ≥ 1`, because the kink solution needs a velocity below the wave speed. Every
parameter is converted to `T`, so that the density and the energy of a `Float32` problem are
evaluated in `Float32`.
"""
function problem(; T::Type = Float64, D::Integer = 1, params = default_parameters(),
        timespan = (zero(T), T(10)), timestep = T(1.0), xspan = (zero(T), one(T)),
        xstep = T(0.01))
    lorentz_factor(params)
    params = map(T, params)
    d = density(; params = params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (T(xspan[1]), T(xspan[2]))
    s = solutions(D)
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

function _check_sg_params(::Type{T}, fn::AbstractString, params) where {T}
    for (k, v) in pairs(params)
        v isa Bool && throw(ArgumentError("$fn: parameter :$k must not be Bool"))
        v isa Real || throw(ArgumentError(
            "$fn: parameter :$k must be a real number, got $(typeof(v))"))
        isfinite(convert(T, v)) || throw(ArgumentError(
            "$fn: parameter :$k must be finite in $T, got $v"))
    end
    return nothing
end

"""
    periodic_problem(; T = Float64, D = 1, params = default_parameters(),
                     timespan = (0.0, 10.0), timestep = 1.0, xspan = (0.0, 1.0),
                     xstep = 0.01)

A [`LagrangianPDEProblem`](@ref) of the sine-Gordon equation on `xspan = (a, b)` with smooth
`(b - a)`-periodic initial data and `solutions = nothing`. Does not require `lorentz_factor` (so
`params` need only carry `c`). Every parameter is converted to `T`.
"""
function periodic_problem(; T::Type = Float64, D::Integer = 1,
        params = default_parameters(), timespan = (zero(T), T(10)), timestep = T(1.0),
        xspan = (zero(T), one(T)), xstep = T(0.01))
    _check_sg_params(T, "SineGordon.periodic_problem", params)
    params = map(T, params)
    d = density(; params = params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (T(xspan[1]), T(xspan[2]))
    a, b = xsp
    l = b - a
    k₁ = 2 * T(π) / l
    ics = function (x, p)
        u_col = [T(0.5) * sin(k₁ * (xi - a)) + T(0.25) * cos(2 * k₁ * (xi - a)) for xi in x]
        v_col = [T(0.3) * cos(k₁ * (xi - a)) for xi in x]
        w_col = [T(0.5) * k₁ * cos(k₁ * (xi - a)) - T(0.5) * k₁ * sin(2 * k₁ * (xi - a))
                 for xi in x]
        u_mat = repeat(u_col, 1, D)
        v_mat = repeat(v_col, 1, D)
        w_mat = repeat(w_col, 1, D)
        return (u = u_mat, v = v_mat, w = w_mat)
    end
    bcs = (t, p) -> throw(ArgumentError(
        "SineGordon.periodic_problem has periodic data and no side data; couple it periodically"))
    return LagrangianPDEProblem(d;
        D = D,
        ics_function = ics,
        bcs_function = bcs,
        solutions = nothing,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

"""
    multisymplectic_problem(; T = Float64, D = 1, bc = :periodic,
                            params = default_parameters(), timespan = (0.0, 10.0),
                            timestep = 1.0, xspan = (0.0, 1.0), xstep = 0.01)

A first-order [`MultisymplecticPDEProblem`](@ref) of the sine-Gordon equation obtained via
[`covariant_legendre_transform`](@ref). With `bc = :periodic`, builds smooth periodic initial data
with `solutions = nothing` without requiring `lorentz_factor`. With `bc = :dirichlet`, validates
`lorentz_factor(params)` and carries the travelling-kink exact solution.
"""
function multisymplectic_problem(; T::Type = Float64, D::Integer = 1,
        bc::Symbol = :periodic, params = default_parameters(),
        timespan = (zero(T), T(10)), timestep = T(1.0), xspan = (zero(T), one(T)),
        xstep = T(0.01))
    (bc === :periodic || bc === :dirichlet) || throw(ArgumentError(
        "SineGordon.multisymplectic_problem: bc must be :periodic or :dirichlet, got $bc"))
    _check_sg_params(T, "SineGordon.multisymplectic_problem", params)
    if bc === :dirichlet
        hasproperty(params, :c) || throw(ArgumentError(
            "SineGordon.multisymplectic_problem: bc = :dirichlet requires parameter :c"))
        hasproperty(params, :velocity) || throw(ArgumentError(
            "SineGordon.multisymplectic_problem: bc = :dirichlet requires parameter :velocity"))
    end
    lag = bc === :periodic ?
          periodic_problem(; T = T, D = D, params = params, timespan = timespan,
        timestep = timestep, xspan = xspan, xstep = xstep) :
          problem(; T = T, D = D, params = params, timespan = timespan,
        timestep = timestep, xspan = xspan, xstep = xstep)
    return MultisymplecticIntegrators.multisymplectic_problem(lag; bc = bc)
end

end
