"""
    PeriodicVectorWave

The nonlinear wave equation of a field `u ∈ ℝ²` on the periodic interval `x ∈ [0, 2π]`,

```math
u_{tt} - c² u_{xx} + m² u + β|u|² u = 0,
```

with the density `L = ½|v|² − ½c²|w|² − ½m²|u|² − ¼β|u|⁴` of
[`VectorWave.vector_density`](@ref MultisymplecticIntegrators.VectorWave.vector_density) and two
cases. [`problem`](@ref MultisymplecticIntegrators.PeriodicVectorWave.problem) is the rotating wave

```math
u(t, x) = a (\\cos φ, \\sin φ), \\qquad φ = k x - ω t, \\qquad ω = \\sqrt{c² k² + m² + β a²},
```

an exact solution that is `2π`-periodic for an integer wave number `k`, and whose angular momentum
`J = ∫ (u₁ v₂ − u₂ v₁) dx = −2π a² ω` is constant.
[`prototype_problem`](@ref MultisymplecticIntegrators.PeriodicVectorWave.prototype_problem) holds
the initial data `u = (0.6 cos x, 0.5 sin x)`, `v = (0.4 sin x, 0.5 cos x)` and no exact solution.
The parameters are `(c, m, β, a, k)`; `a` and `k` describe the rotating wave alone.

```julia
problem = PeriodicVectorWave.problem(timespan = (0.0, 2.0), timestep = 0.05)
```
"""
module PeriodicVectorWave

export default_parameters, density, frequency, problem, prototype_problem,
       multisymplectic_problem, solution_u, solution_v, solution_w

using MultisymplecticIntegrators
import MultisymplecticIntegrators: _check_real_finite_params
import ..VectorWave

const DEFAULT_PARAMETERS = (c = 0.5, m = 0.5, β = 1.0, a = 0.5, k = 1)

default_parameters() = DEFAULT_PARAMETERS

"""
    density(; params = default_parameters())

The vector density of two components with the speed `c`, the mass `m` and the quartic coupling
`β` of `params`, as
[`VectorWave.vector_density`](@ref MultisymplecticIntegrators.VectorWave.vector_density) builds
it.
"""
function density(; params = default_parameters())
    return VectorWave.vector_density(; params = (c = params.c,), D = 2, m = params.m,
        β = params.β)
end

"""
    frequency(params)

The frequency `ω = √(c²k² + m² + βa²)` of the rotating wave. Throws `ArgumentError` where
`c²k² + m² + βa² ≤ 0`, because the rotating wave then has no real frequency. The guard does not
test finiteness: a `NaN` or infinite parameter gives a non-finite frequency, or the `ArgumentError`
where it makes `c²k² + m² + βa²` equal `-Inf`.
"""
function frequency(params)
    ω² = params.c^2 * params.k^2 + params.m^2 + params.β * params.a^2
    ω² <= 0 &&
        throw(ArgumentError("PeriodicVectorWave needs c²k² + m² + βa² > 0, got $ω²"))
    return sqrt(ω²)
end

function solution_u(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    φ = p.k * x - frequency(p) * t
    return (p.a * cos(φ), p.a * sin(φ))
end

function solution_v(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    ω = frequency(p)
    φ = p.k * x - ω * t
    return (p.a * ω * sin(φ), -p.a * ω * cos(φ))
end

function solution_w(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    φ = p.k * x - frequency(p) * t
    return (-p.a * p.k * sin(φ), p.a * p.k * cos(φ))
end

"""The exact rotating wave of the two components, as [`field_exact`](@ref) lifts it."""
function solutions()
    return (u = field_exact(solution_u, 2), v = field_exact(solution_v, 2),
        w = field_exact(solution_w, 2))
end

# The wave number of a periodic case is an integer, because only then is the wave `2π`-periodic.
function check_wave_number(params)
    (!(params.k isa Bool) && isinteger(params.k)) || throw(ArgumentError(
        "PeriodicVectorWave needs an integer wave number k for its 2π-periodic data, " *
        "got $(params.k)"))
    return nothing
end

# The problem of two components on `xspan = (0, 2π)` with every parameter converted to `T`.
# `case(T, tspan, xspan)` returns the case's initial data, side data and solutions.
function periodic_problem(case, T, params, timespan, timestep, xstep)
    check_wave_number(params)
    params = map(T, params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (zero(T), 2 * T(π))
    (; ics, bcs, solutions) = case(T, tspan, xsp)
    return LagrangianPDEProblem(density(; params = params);
        D = 2,
        ics_function = ics,
        bcs_function = bcs,
        solutions = solutions,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

"""
    problem(; T = Float64, params = default_parameters(), timespan = (0.0, 2.0),
            timestep = 0.05, xstep = 2π/64)

A [`LagrangianPDEProblem`](@ref) of two components on `xspan = (0, 2π)`, with the rotating wave of
amplitude `a` and wave number `k` as its solution, initial data and side data. Throws
`ArgumentError` where `k` is not an integer, or where `c²k² + m² + βa² ≤ 0`, as
[`frequency`](@ref MultisymplecticIntegrators.PeriodicVectorWave.frequency) does. Every parameter
is converted to `T`, so that the density and the energy of a `Float32` problem are evaluated in
`Float32`.
"""
function problem(; T::Type = Float64, params = default_parameters(),
        timespan = (zero(T), T(2)), timestep = T(0.05), xstep = 2 * T(π) / 64)
    rotating_wave = function (T, tspan, xsp)
        s = solutions()
        return (ics = (x, p) -> field_initial_data(s, x, p, 2, tspan[1]),
            bcs = (t, p) -> field_side_data(s, t, p, 2, xsp), solutions = s)
    end
    return periodic_problem(rotating_wave, T, params, timespan, timestep, xstep)
end

"""
    prototype_problem(; T = Float64, params = default_parameters(), timespan = (0.0, 2.0),
                      timestep = 0.05, xstep = 2π/64)

A [`LagrangianPDEProblem`](@ref) of two components on `xspan = (0, 2π)` with the initial data
`u = (0.6 cos x, 0.5 sin x)`, `v = (0.4 sin x, 0.5 cos x)` and `w = (−0.6 sin x, 0.5 cos x)`, and
no exact solution. The data is periodic and the problem has no side data: its `bcs_function`
throws `ArgumentError`, so that a coupling that reads side data fails at once. Throws
`ArgumentError` where `k` is not an integer. Every parameter is converted to `T`.
"""
function prototype_problem(; T::Type = Float64, params = default_parameters(),
        timespan = (zero(T), T(2)), timestep = T(0.05), xstep = 2 * T(π) / 64)
    prototype = function (T, tspan, xsp)
        ics = (x, p) -> (u = hcat(T(0.6) .* cos.(x), T(0.5) .* sin.(x)),
            v = hcat(T(0.4) .* sin.(x), T(0.5) .* cos.(x)),
            w = hcat(-T(0.6) .* sin.(x), T(0.5) .* cos.(x)))
        bcs = (t, p) -> throw(ArgumentError(
            "PeriodicVectorWave.prototype_problem has periodic data and no side data; " *
            "couple it periodically"))
        return (ics = ics, bcs = bcs, solutions = nothing)
    end
    return periodic_problem(prototype, T, params, timespan, timestep, xstep)
end

"""
    multisymplectic_problem(; T = Float64, params = default_parameters(),
                            timespan = (0.0, 2.0), timestep = 0.05, xstep = 2π/64)

A periodic first-order [`MultisymplecticPDEProblem`](@ref) of the two-component nonlinear rotating
wave on `x ∈ [0, 2π]`, obtained via [`covariant_legendre_transform`](@ref). Validates that `k` is
an integer and `c²k² + m² + βa² > 0`. Every parameter is converted to `T`.
"""
function multisymplectic_problem(; T::Type = Float64, params = default_parameters(),
        timespan = (zero(T), T(2)), timestep = T(0.05), xstep = 2 * T(π) / 64)
    _check_real_finite_params(T, "PeriodicVectorWave.multisymplectic_problem", params)
    check_wave_number(params)
    frequency(params)
    lag = problem(; T = T, params = params, timespan = timespan, timestep = timestep,
        xstep = xstep)
    return MultisymplecticIntegrators.multisymplectic_problem(lag; bc = :periodic)
end

end
