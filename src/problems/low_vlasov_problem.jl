"""
    LowVlasovProblem(; initial_distribution, timespan, timestep, xspan, vspan,
        params = NamedTuple())

A 1D1V (`t + x + v`) periodic-in-space, bounded-in-velocity nonlinear Vlasov–Poisson problem in
Low's (1958) Lagrangian flow-map formulation (F. E. Low, *Proc. R. Soc. Lond. A* 248, 282–287,
doi:10.1098/rspa.1958.0244):

```math
\\mathcal{L}_{\\mathrm{Low}}[X, \\phi] = \\int_{x_a}^{x_b} \\!\\int_{v_a}^{v_b} f_0(x_0, v_0)
    \\left[\\frac{1}{2}\\,\\dot{X}(t; x_0, v_0)^2 + \\phi(t, X(t; x_0, v_0))\\right]
    \\mathrm{d}v_0\\,\\mathrm{d}x_0
    + \\frac{1}{2}\\int_{x_a}^{x_b} (\\partial_x \\phi)^2\\,\\mathrm{d}x
    - \\int_{x_a}^{x_b} \\phi\\,\\mathrm{d}x.
```

The base field is the zero-mean periodic electrostatic potential `ϕ(t, x)` on `xspan = (x_a, x_b)`
with electric field `E = -∂ₓϕ`, and `X(t; x₀, v₀)` is the symplectic characteristic flow map
carrying non-negative initial phase-space density `initial_distribution(x, v, params) ≥ 0` on
`xspan × vspan`. `timespan`, `timestep`, `xspan`, and `vspan` are converted to the floating-point
element type `T` of `timespan`.
"""
struct LowVlasovProblem{T <: AbstractFloat, F0, PT}
    initial_distribution::F0
    params::PT
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, T}
    vspan::NTuple{2, T}
end

function LowVlasovProblem(;
        initial_distribution,
        timespan,
        timestep,
        xspan,
        vspan,
        params = NamedTuple())
    T = eltype(timespan)
    T <: AbstractFloat || throw(ArgumentError("the element type must be a float, got $T"))
    T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
    tspan = _interval(T, timespan, :timespan)
    xsp = _interval(T, xspan, :xspan)
    vsp = _interval(T, vspan, :vspan)
    h = convert(T, timestep)
    (isfinite(h) && h > zero(T)) ||
        throw(ArgumentError("timestep must be finite and positive, got $h"))
    return LowVlasovProblem{T, typeof(initial_distribution), typeof(params)}(
        initial_distribution, params, tspan, h, xsp, vsp)
end

datatype(::LowVlasovProblem{T}) where {T} = T
timespan(problem::LowVlasovProblem) = problem.timespan
timestep(problem::LowVlasovProblem) = problem.timestep
xspan(problem::LowVlasovProblem) = problem.xspan
vspan(problem::LowVlasovProblem) = problem.vspan
parameters(problem::LowVlasovProblem) = problem.params

"""
    NonlinearVlasovPoisson

Preset 1D1V (`t + x + v`) [`LowVlasovProblem`](@ref) constructors for nonlinear Vlasov–Poisson
benchmarks:

- [`NonlinearVlasovPoisson.landau_damping`](@ref): strong nonlinear Maxwellian Landau damping
  `f₀(x, v) = (1 + α cos(k x)) exp(-v² / 2) / √(2π)`.
- [`NonlinearVlasovPoisson.two_stream`](@ref): nonlinear symmetric two-stream instability
  `f₀(x, v) = (1 + α cos(k x)) v² exp(-v² / 2) / √(2π)`.
"""
module NonlinearVlasovPoisson

export landau_damping, two_stream

using MultisymplecticIntegrators: LowVlasovProblem

function _landau_f0(x, v, params)
    T = float(promote_type(typeof(x), typeof(v)))
    k = convert(T, params.k)
    alpha = convert(T, params.alpha)
    return (one(T) + alpha * cos(k * x)) * exp(-T(0.5) * v^2) / sqrt(T(2) * T(π))
end

function _two_stream_f0(x, v, params)
    T = float(promote_type(typeof(x), typeof(v)))
    k = convert(T, params.k)
    alpha = convert(T, params.alpha)
    return (one(T) + alpha * cos(k * x)) * (v^2) * exp(-T(0.5) * v^2) / sqrt(T(2) * T(π))
end

function _check_vlasov_params(::Type{T}, k, alpha, vmax) where {T <: AbstractFloat}
    kT = convert(T, k)
    alphaT = convert(T, alpha)
    vmaxT = convert(T, vmax)
    (isfinite(kT) && kT > zero(T)) ||
        throw(ArgumentError("wavenumber k must be finite and positive, got $k"))
    (isfinite(alphaT) && abs(alphaT) < one(T)) ||
        throw(ArgumentError("perturbation amplitude alpha must satisfy |alpha| < 1, got $alpha"))
    (isfinite(vmaxT) && vmaxT > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    return kT, alphaT, vmaxT
end

"""
    NonlinearVlasovPoisson.landau_damping(; T = Float64, k = T(0.5), alpha = T(0.5),
        vmax = T(6.0), timespan = (zero(T), T(35.0)), timestep = T(0.1))

Build a [`LowVlasovProblem`](@ref) for 1D1V nonlinear Maxwellian Landau damping on
`x ∈ [0, 2π / k]` and `v ∈ [-vmax, vmax]` with initial density
`f₀(x, v) = (1 + alpha * cos(k * x)) * exp(-v² / 2) / √(2π)`.
"""
function landau_damping(; T::Type{<:AbstractFloat} = Float64, k = T(0.5), alpha = T(0.5),
        vmax = T(6.0), timespan = (zero(T), T(35.0)), timestep = T(0.1))
    kT, alphaT, vmaxT = _check_vlasov_params(T, k, alpha, vmax)
    L = T(2) * T(π) / kT
    return LowVlasovProblem(;
        initial_distribution = _landau_f0,
        params = (k = kT, alpha = alphaT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = (zero(T), L),
        vspan = (-vmaxT, vmaxT))
end

"""
    NonlinearVlasovPoisson.two_stream(; T = Float64, k = T(0.5), alpha = T(0.05),
        vmax = T(6.0), timespan = (zero(T), T(25.0)), timestep = T(0.1))

Build a [`LowVlasovProblem`](@ref) for the 1D1V nonlinear symmetric two-stream instability on
`x ∈ [0, 2π / k]` and `v ∈ [-vmax, vmax]` with initial density
`f₀(x, v) = (1 + alpha * cos(k * x)) * v² * exp(-v² / 2) / √(2π)`.
"""
function two_stream(; T::Type{<:AbstractFloat} = Float64, k = T(0.5), alpha = T(0.05),
        vmax = T(6.0), timespan = (zero(T), T(25.0)), timestep = T(0.1))
    kT, alphaT, vmaxT = _check_vlasov_params(T, k, alpha, vmax)
    L = T(2) * T(π) / kT
    return LowVlasovProblem(;
        initial_distribution = _two_stream_f0,
        params = (k = kT, alpha = alphaT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = (zero(T), L),
        vspan = (-vmaxT, vmaxT))
end

end
