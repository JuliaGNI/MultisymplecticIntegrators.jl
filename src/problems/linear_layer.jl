"""
    LinearLayer

The Klein–Gordon equation of a linear layer, `∂ₜ²u − ∂ₓ²u + (ω² + a²(z₂ + a x)) u = 0` on
`x ∈ [0, 1]`, whose potential grows linearly across the layer, with an exact standing wave.

The Lagrangian density is `L = ½(v² − w² − (ω² + a²(z₂ + a x)) u²)`, and the exact solution is

```math
u(t, x) = \\operatorname{Ai}(z₂ + a x) \\cos(ω t), \\qquad a = z₁ - z₂,
```

with `v = ∂ₜu` and `w = ∂ₓu` its derivatives and `z₁ ≈ −2.338`, `z₂ ≈ −4.088` the first two zeros
of the Airy function `Ai`, so that the wave vanishes at both ends of the layer. The parameters are
`(x, ω, a, z2)`: `x` is the point parameter of the space-dependent density, which the integrators
set to the coordinate of each quadrature node, and `a` and `z2` are fixed by the zeros of `Ai`.

```julia
problem = LinearLayer.problem(timespan = (0.0, 0.4), timestep = 0.05, xstep = 0.05)
```
"""
module LinearLayer

export default_parameters, density, problem, solution_u, solution_v, solution_w,
       airy_ai_and_prime

using MultisymplecticIntegrators

# The first two zeros of the Airy function `Ai`.
const Z1 = -2.33810741045976703849
const Z2 = -4.08794944413097061664

const DEFAULT_PARAMETERS = (x = 0.0, ω = 4.0, a = Z1 - Z2, z2 = Z2)

default_parameters() = DEFAULT_PARAMETERS

"""
    airy_ai_and_prime(z::T)

The Airy function `Ai(z)` and its derivative `Ai′(z)`, from their Maclaurin series evaluated in
`Float64` and converted to `T`.

The result is accurate on `−4.1 ≤ z ≤ 2`, which holds the layer's arguments `z₂ + a x ∈ [z₂, z₁]`
and `z = 0`. There, in `Float64`, the absolute error is at most `10 eps` for `Ai` and `33 eps` for
`Ai′`, and on `0 ≤ z ≤ 2` the relative error is at most `2e-14`. These figures are measured on a
grid of step `0.001`, against MPFR's `Ai` at 256 bits and its central difference for `Ai′`. The
rounding error of the series grows like `eps` times the sum of the absolute values of its terms,
`Bi(|z|)/√3` for `Ai` and `Bi′(|z|)/√3` for `Ai′`, so outside this interval the result loses
digits: the relative error of `Ai` is `1e-13` at `z = 3` and `6e-8` at `z = 6`.
"""
function airy_ai_and_prime(z::T) where {T <: AbstractFloat}
    zd = Float64(z)
    c1 = 0.35502805388781723926
    c2 = 0.258819403792806798405
    f = 1.0
    fp = 0.0
    term_f = 1.0
    g = zd
    gp = 1.0
    term_g = zd
    zsq = zd * zd
    z3 = zsq * zd
    for k in 1:40
        fp += term_f * zsq / (3k - 1)
        term_f *= z3 / ((3k - 1) * (3k))
        f += term_f
        gp += term_g * zsq / (3k)
        term_g *= z3 / ((3k) * (3k + 1))
        g += term_g
        abs(term_f) + abs(term_g) < 1e-17 && break
    end
    return T(c1 * f - c2 * g), T(c1 * fp - c2 * gp)
end

_linear_layer_L(u, v, w, x, ω, a, z2) = (v^2 - w^2 - (ω^2 + a^2 * (z2 + a * x)) * u^2) / 2
_linear_layer_du(u, v, w, x, ω, a, z2) = -(ω^2 + a^2 * (z2 + a * x)) * u
_linear_layer_dv(u, v, w, x, ω, a, z2) = v
_linear_layer_dw(u, v, w, x, ω, a, z2) = -w

"""
    density(; params = default_parameters())

The Lagrangian density `L = ½(v² − w² − (ω² + a²(z₂ + a x)) u²)`, whose parameters are `x`, `ω`,
`a` and `z2`.
"""
function density(; params = default_parameters())
    return LagrangianDensity(
        _linear_layer_L, _linear_layer_du, _linear_layer_dv, _linear_layer_dw,
        (:x, :ω, :a, :z2), params, true)
end

# `(Ai, Ai′)` at `z₂ + a x`, in the precision of `x`, so that a ForwardDiff `Dual` time reaches
# only the time factor of the exact functions.
function layer_airy(x, params)
    p = convert_parameters(float(typeof(x)), params)
    return airy_ai_and_prime(p.z2 + p.a * x)
end

function solution_u(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    return layer_airy(x, params)[1] * cos(p.ω * t)
end

function solution_v(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    return -p.ω * layer_airy(x, params)[1] * sin(p.ω * t)
end

function solution_w(t, x, params = default_parameters())
    T = float(promote_type(typeof(t), typeof(x)))
    p = convert_parameters(T, params)
    return p.a * layer_airy(x, params)[2] * cos(p.ω * t)
end

"""The exact standing wave of the layer, as [`field_exact`](@ref) lifts it."""
function solutions()
    return (u = field_exact(solution_u, 1), v = field_exact(solution_v, 1),
        w = field_exact(solution_w, 1))
end

"""
    problem(; T = Float64, params = default_parameters(), timespan = (0.0, 0.4),
            timestep = 0.05, xstep = 0.05)

A [`LagrangianPDEProblem`](@ref) of the linear layer on `xspan = (0, 1)`, with the exact standing
wave as its solution, initial data and side data; the side data of `u` and `v` vanish at both ends.
Every parameter is converted to `T`, so that the density and the energy of a `Float32` problem are
evaluated in `Float32`; the Airy series runs in `Float64`.
"""
function problem(; T::Type = Float64, params = default_parameters(),
        timespan = (zero(T), T(0.4)), timestep = T(0.05), xstep = T(0.05))
    params = map(T, params)
    tspan = (T(timespan[1]), T(timespan[2]))
    xsp = (zero(T), one(T))
    s = solutions()
    ics = (x, p) -> field_initial_data(s, x, p, 1, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, xsp)
    return LagrangianPDEProblem(density(; params = params);
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = tspan,
        timestep = T(timestep),
        xspan = xsp,
        xstep = T(xstep),
        params = params)
end

end
