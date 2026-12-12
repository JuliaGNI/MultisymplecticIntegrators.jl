"""
    vspan(problem::FibredLagrangianProblem)
    vspan(ansatz::FibredSpaceTimeAnsatz)
    vspan(problem::LowVlasovProblem)
    vspan(ansatz::LowFlowMapAnsatz)
    vspan(problem::LowVlasov2DProblem)
    vspan(ansatz::LowFlowMap2DAnsatz)
    vspan(problem::LowVlasov3DProblem)
    vspan(ansatz::LowFlowMap3DAnsatz)

The velocity domain of a Vlasov–Poisson problem or ansatz: `(0, Vmax)` for even-parity fibred
problems, `(vmin, vmax)` for 1D1V Low flow-map problems, `((vxmin, vxmax), (vymin, vymax))` for
2D2V Low flow-map problems, and `((vxmin, vxmax), (vymin, vymax), (vzmin, vzmax))` for 3D3V Low
flow-map problems.
"""
function vspan end

"""
    FibredLagrangianProblem(; weight, pi_init, q_init, timespan, timestep, xspan, vspan,
        params = NamedTuple())

A 2+1D (`t + x + v`) periodic-in-space, bounded-in-velocity fibred variational PDE problem for the
linearised split-parity Vlasov–Poisson action

```math
\\mathcal{L}_{\\mathrm{2nd}}[\\pi, \\phi] = \\frac{1}{2} \\int_{x_a}^{x_b} \\!\\left[
    2 \\int_0^{V_{\\max}} w(v)\\,(\\partial_t \\pi + \\phi)^2\\,\\mathrm{d}v
    - 2 \\int_0^{V_{\\max}} v^2 w(v)\\,(\\partial_x \\pi)^2\\,\\mathrm{d}v
    + (\\partial_x \\phi)^2
\\right]\\mathrm{d}x.
```

The base field is the zero-mean periodic electrostatic potential `ϕ(t, x)` on `xspan = (x_a, x_b)`,
and the fibre field is the even-in-`v` potential `π(t, x, v)` on `xspan × [0, Vmax]`. The
background slope weight `weight(v, params) = -f₀′(v) / v` is smooth and pole-free for both monotone
equilibria (`w(v) > 0`, such as Maxwellian Landau damping) and non-monotone equilibria whose weight
changes sign smoothly (such as a symmetric two-stream equilibrium).

`pi_init(x, v, params)` gives the initial fibre potential `π(0, x, v)`, and `q_init(x, v, params)`
gives the initial gauge-invariant velocity `Q(0, x, v) = ∂ₜπ(0, x, v) + ϕ(0, x) = -δf₊(0, x, v) / w(v)`.
`timespan`, `timestep`, `xspan`, and `vspan` are converted to the floating-point element type `T`
of `timespan`. `vspan` must start at `0` and have a positive upper limit `Vmax`.
"""
struct FibredLagrangianProblem{T <: AbstractFloat, WF, P0F, Q0F, PT}
    weight::WF
    pi_init::P0F
    q_init::Q0F
    params::PT
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, T}
    vspan::NTuple{2, T}
end

function FibredLagrangianProblem(;
        weight,
        pi_init,
        q_init,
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
    iszero(vsp[1]) ||
        throw(ArgumentError("vspan must start at 0 for even-parity velocity fibres, got $vsp"))
    h = convert(T, timestep)
    (isfinite(h) && h > zero(T)) ||
        throw(ArgumentError("timestep must be finite and positive, got $h"))
    return FibredLagrangianProblem{T, typeof(weight), typeof(pi_init), typeof(q_init),
        typeof(params)}(weight, pi_init, q_init, params, tspan, h, xsp, vsp)
end

datatype(::FibredLagrangianProblem{T}) where {T} = T
timespan(problem::FibredLagrangianProblem) = problem.timespan
timestep(problem::FibredLagrangianProblem) = problem.timestep
xspan(problem::FibredLagrangianProblem) = problem.xspan
vspan(problem::FibredLagrangianProblem) = problem.vspan
parameters(problem::FibredLagrangianProblem) = problem.params

"""
    LinearisedParityVlasov

Preset 2+1D (`t + x + v`) [`FibredLagrangianProblem`](@ref) constructors for the linearised
split-parity Vlasov–Poisson action `L_2nd[π, ϕ]`:

- [`LinearisedParityVlasov.maxwellian`](@ref): monotone Maxwellian Landau damping with
  `w(v) = exp(-v² / 2) / √(2π) > 0`.
- [`LinearisedParityVlasov.two_stream`](@ref): non-monotone symmetric two-stream instability with
  pole-free sign-changing weight `w(v) = (v² - 2) exp(-v² / 2) / √(2π)`.
"""
module LinearisedParityVlasov

export maxwellian, two_stream

using MultisymplecticIntegrators: FibredLagrangianProblem

function _maxwellian_weight(v, ::Any)
    T = float(typeof(v))
    return exp(-T(0.5) * v^2) / sqrt(T(2) * T(π))
end

function _two_stream_weight(v, ::Any)
    T = float(typeof(v))
    return (v^2 - T(2)) * exp(-T(0.5) * v^2) / sqrt(T(2) * T(π))
end

function _zero_pi(x, v, ::Any)
    T = float(promote_type(typeof(x), typeof(v)))
    return zero(T)
end

function _cosine_q(x, v, params)
    T = float(promote_type(typeof(x), typeof(v)))
    return -convert(T, params.alpha) * cos(convert(T, params.k) * x)
end

"""
    LinearisedParityVlasov.maxwellian(; T = Float64, k = T(0.5), alpha = T(0.05),
        vmax = T(6.0), timespan = (zero(T), T(15.0)), timestep = T(0.05))

Build a [`FibredLagrangianProblem`](@ref) for 1D1V Maxwellian Landau damping with wavenumber `k`
on `x ∈ [0, 2π / k]` and velocity half-domain `v ∈ [0, vmax]`.

The initial perturbation is `π(0, x, v) = 0`, `Q(0, x, v) = -alpha * cos(k * x)`, corresponding to
`δf₊(0, x, v) = alpha * w(v) * cos(k * x)`.
"""
function maxwellian(; T::Type{<:AbstractFloat} = Float64, k = T(0.5), alpha = T(0.05),
        vmax = T(6.0), timespan = (zero(T), T(15.0)), timestep = T(0.05))
    kT = convert(T, k)
    alphaT = convert(T, alpha)
    vmaxT = convert(T, vmax)
    (isfinite(kT) && kT > zero(T)) ||
        throw(ArgumentError("wavenumber k must be finite and positive, got $k"))
    isfinite(alphaT) ||
        throw(ArgumentError("perturbation amplitude alpha must be finite, got $alpha"))
    L = T(2) * T(π) / kT
    return FibredLagrangianProblem(;
        weight = _maxwellian_weight,
        pi_init = _zero_pi,
        q_init = _cosine_q,
        params = (k = kT, alpha = alphaT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = (zero(T), L),
        vspan = (zero(T), vmaxT))
end

"""
    LinearisedParityVlasov.two_stream(; T = Float64, k = T(0.5), alpha = T(1e-3),
        vmax = T(6.0), timespan = (zero(T), T(12.0)), timestep = T(0.05))

Build a [`FibredLagrangianProblem`](@ref) for the non-monotone symmetric two-stream instability
`f₀(v) = v² exp(-v² / 2) / √(2π)` with smooth sign-changing slope weight
`w(v) = (v² - 2) exp(-v² / 2) / √(2π)` on `x ∈ [0, 2π / k]` and `v ∈ [0, vmax]`.
"""
function two_stream(; T::Type{<:AbstractFloat} = Float64, k = T(0.5), alpha = T(1e-3),
        vmax = T(6.0), timespan = (zero(T), T(12.0)), timestep = T(0.05))
    kT = convert(T, k)
    alphaT = convert(T, alpha)
    vmaxT = convert(T, vmax)
    (isfinite(kT) && kT > zero(T)) ||
        throw(ArgumentError("wavenumber k must be finite and positive, got $k"))
    isfinite(alphaT) ||
        throw(ArgumentError("perturbation amplitude alpha must be finite, got $alpha"))
    L = T(2) * T(π) / kT
    return FibredLagrangianProblem(;
        weight = _two_stream_weight,
        pi_init = _zero_pi,
        q_init = _cosine_q,
        params = (k = kT, alpha = alphaT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = (zero(T), L),
        vspan = (zero(T), vmaxT))
end

end
