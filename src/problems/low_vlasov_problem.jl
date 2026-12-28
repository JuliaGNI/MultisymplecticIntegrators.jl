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

    function LowVlasovProblem{T, F0, PT}(initial_distribution, params,
            timespan, timestep, xspan, vspan) where {T <: AbstractFloat, F0, PT}
        T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
        tspan = _interval(T, timespan, :timespan)
        xsp = _interval(T, xspan, :xspan)
        vsp = _interval(T, vspan, :vspan)
        h = convert(T, timestep)
        (isfinite(h) && h > zero(T)) ||
            throw(ArgumentError("timestep must be finite and positive, got $h"))
        return new{T, F0, PT}(initial_distribution, params, tspan, h, xsp, vsp)
    end
end

function LowVlasovProblem(initial_distribution::F0, params::PT,
        timespan::NTuple{2, T}, timestep::T, xspan::NTuple{2, T},
        vspan::NTuple{2, T}) where {T <: AbstractFloat, F0, PT}
    return LowVlasovProblem{T, F0, PT}(
        initial_distribution, params, timespan, timestep, xspan, vspan)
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
    return LowVlasovProblem{T, typeof(initial_distribution), typeof(params)}(
        initial_distribution, params, timespan, timestep, xspan, vspan)
end

datatype(::LowVlasovProblem{T}) where {T} = T
timespan(problem::LowVlasovProblem) = problem.timespan
timestep(problem::LowVlasovProblem) = problem.timestep
xspan(problem::LowVlasovProblem) = problem.xspan
vspan(problem::LowVlasovProblem) = problem.vspan
parameters(problem::LowVlasovProblem) = problem.params

"""
    LowVlasov2DProblem(; initial_distribution, timespan, timestep, xspan, vspan,
        params = NamedTuple(), B0 = 0)

A 2D2V (`t + x + y + vₓ + v_y`) doubly periodic in space, bounded-in-velocity nonlinear
Vlasov–Poisson problem with optional uniform external out-of-plane magnetic field `B0 * e_z`
in Low's (1958) Lagrangian flow-map formulation (F. E. Low,
*Proc. R. Soc. Lond. A* 248, 282–287, doi:10.1098/rspa.1958.0244):

```math
\\mathcal{L}_{\\mathrm{Low}}[\\mathbf{X}, \\phi] =
    \\iint f_0(\\mathbf{x}_0, \\mathbf{v}_0)
    \\left[\\frac{1}{2}\\,\\|\\dot{\\mathbf{X}}(t; \\mathbf{x}_0, \\mathbf{v}_0)\\|^2
    - \\mathbf{A}_0(\\mathbf{X}(t; \\mathbf{x}_0, \\mathbf{v}_0)) \\cdot \\dot{\\mathbf{X}}(t; \\mathbf{x}_0, \\mathbf{v}_0)
    + \\phi(t, \\mathbf{X}(t; \\mathbf{x}_0, \\mathbf{v}_0))\\right]
    \\mathrm{d}\\mathbf{v}_0\\,\\mathrm{d}\\mathbf{x}_0
    + \\frac{1}{2}\\int \\|\\nabla \\phi\\|^2\\,\\mathrm{d}\\mathbf{x}
    - \\int \\phi\\,\\mathrm{d}\\mathbf{x},
```

where ``\\mathbf{A}_0(x, y) = \\frac{1}{2} B_0 (-y, x)`` yields the Lorentz force
``q(\\dot{\\mathbf{X}} \\times B_0 \\hat{\\mathbf{e}}_z) = (-B_0 \\dot{Y}, B_0 \\dot{X})`` for electron charge
``q = -1``. `xspan = ((x_a, x_b), (y_a, y_b))` and `vspan = ((vx_a, vx_b), (vy_a, vy_b))` specify
the periodic spatial rectangle and bounded velocity box, converted (along with `B0`) to the
floating-point element type `T` of `timespan`. `initial_distribution(x, y, vx, vy, params) ≥ 0`
returns the initial 4D phase-space density.
"""
struct LowVlasov2DProblem{T <: AbstractFloat, F0, PT}
    initial_distribution::F0
    params::PT
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, NTuple{2, T}}
    vspan::NTuple{2, NTuple{2, T}}
    B0::T

    function LowVlasov2DProblem{T, F0, PT}(initial_distribution, params,
            timespan, timestep, xspan, vspan, B0) where {T <: AbstractFloat, F0, PT}
        T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
        tspan = _interval(T, timespan, :timespan)
        xsp = _interval_2d(T, xspan, :xspan)
        vsp = _interval_2d(T, vspan, :vspan)
        h = convert(T, timestep)
        (isfinite(h) && h > zero(T)) ||
            throw(ArgumentError("timestep must be finite and positive, got $h"))
        !(B0 isa Bool) ||
            throw(ArgumentError("external magnetic field B0 must not be a Bool, got $B0"))
        B0_T = convert(T, B0)
        isfinite(B0_T) ||
            throw(ArgumentError("external magnetic field B0 must be finite in $T, got $B0"))
        return new{T, F0, PT}(initial_distribution, params, tspan, h, xsp, vsp, B0_T)
    end
end

function _interval_2d(::Type{T}, spans, name::Symbol) where {T <: AbstractFloat}
    length(spans) == 2 || throw(ArgumentError("$name must hold 2 intervals, got $spans"))
    return (_interval(T, spans[1], name), _interval(T, spans[2], name))
end

function LowVlasov2DProblem(initial_distribution::F0, params::PT,
        timespan::NTuple{2, T}, timestep::T, xspan::NTuple{2, NTuple{2, T}},
        vspan::NTuple{2, NTuple{2, T}}, B0::T) where {T <: AbstractFloat, F0, PT}
    return LowVlasov2DProblem{T, F0, PT}(
        initial_distribution, params, timespan, timestep, xspan, vspan, B0)
end

function LowVlasov2DProblem(;
        initial_distribution,
        timespan,
        timestep,
        xspan,
        vspan,
        params = NamedTuple(),
        B0::Real = 0)
    T = eltype(timespan)
    T <: AbstractFloat || throw(ArgumentError("the element type must be a float, got $T"))
    return LowVlasov2DProblem{T, typeof(initial_distribution), typeof(params)}(
        initial_distribution, params, timespan, timestep, xspan, vspan, B0)
end

datatype(::LowVlasov2DProblem{T}) where {T} = T
timespan(problem::LowVlasov2DProblem) = problem.timespan
timestep(problem::LowVlasov2DProblem) = problem.timestep
xspan(problem::LowVlasov2DProblem) = problem.xspan
vspan(problem::LowVlasov2DProblem) = problem.vspan
parameters(problem::LowVlasov2DProblem) = problem.params

"""
    LowVlasov3DProblem(; initial_distribution, timespan, timestep, xspan, vspan,
        params = NamedTuple())

A 3D3V (`t + x + y + z + vₓ + v_y + v_z`) triply periodic in space, bounded-in-velocity nonlinear
Vlasov–Poisson problem in Low's (1958) Lagrangian flow-map formulation (F. E. Low,
*Proc. R. Soc. Lond. A* 248, 282–287, doi:10.1098/rspa.1958.0244).

`xspan = ((x_a, x_b), (y_a, y_b), (z_a, z_b))` and
`vspan = ((vx_a, vx_b), (vy_a, vy_b), (vz_a, vz_b))` specify the periodic 3D spatial box and
bounded 3D velocity box, converted to the floating-point element type `T` of `timespan`.
`initial_distribution(x, y, z, vx, vy, vz, params) ≥ 0` returns the initial 6D phase-space density.
"""
struct LowVlasov3DProblem{T <: AbstractFloat, F0, PT}
    initial_distribution::F0
    params::PT
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{3, NTuple{2, T}}
    vspan::NTuple{3, NTuple{2, T}}

    function LowVlasov3DProblem{T, F0, PT}(initial_distribution, params,
            timespan, timestep, xspan, vspan) where {T <: AbstractFloat, F0, PT}
        T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
        tspan = _interval(T, timespan, :timespan)
        xsp = _interval_3d(T, xspan, :xspan)
        vsp = _interval_3d(T, vspan, :vspan)
        h = convert(T, timestep)
        (isfinite(h) && h > zero(T)) ||
            throw(ArgumentError("timestep must be finite and positive, got $h"))
        return new{T, F0, PT}(initial_distribution, params, tspan, h, xsp, vsp)
    end
end

function _interval_3d(::Type{T}, spans, name::Symbol) where {T <: AbstractFloat}
    length(spans) == 3 || throw(ArgumentError("$name must hold 3 intervals, got $spans"))
    return (_interval(T, spans[1], name),
        _interval(T, spans[2], name),
        _interval(T, spans[3], name))
end

function LowVlasov3DProblem(initial_distribution::F0, params::PT,
        timespan::NTuple{2, T}, timestep::T, xspan::NTuple{3, NTuple{2, T}},
        vspan::NTuple{3, NTuple{2, T}}) where {T <: AbstractFloat, F0, PT}
    return LowVlasov3DProblem{T, F0, PT}(
        initial_distribution, params, timespan, timestep, xspan, vspan)
end

function LowVlasov3DProblem(;
        initial_distribution,
        timespan,
        timestep,
        xspan,
        vspan,
        params = NamedTuple())
    T = eltype(timespan)
    T <: AbstractFloat || throw(ArgumentError("the element type must be a float, got $T"))
    return LowVlasov3DProblem{T, typeof(initial_distribution), typeof(params)}(
        initial_distribution, params, timespan, timestep, xspan, vspan)
end

datatype(::LowVlasov3DProblem{T}) where {T} = T
timespan(problem::LowVlasov3DProblem) = problem.timespan
timestep(problem::LowVlasov3DProblem) = problem.timestep
xspan(problem::LowVlasov3DProblem) = problem.xspan
vspan(problem::LowVlasov3DProblem) = problem.vspan
parameters(problem::LowVlasov3DProblem) = problem.params

"""
    NonlinearVlasovPoisson

Preset 1D1V, 2D2V, and 3D3V [`LowVlasovProblem`](@ref) / [`LowVlasov2DProblem`](@ref) /
[`LowVlasov3DProblem`](@ref) constructors for nonlinear Vlasov–Poisson benchmarks:

- [`NonlinearVlasovPoisson.landau_damping`](@ref): 1D1V strong nonlinear Maxwellian Landau damping.
- [`NonlinearVlasovPoisson.two_stream`](@ref): 1D1V nonlinear symmetric two-stream instability.
- [`NonlinearVlasovPoisson.landau_damping_2d`](@ref): 2D2V coupled nonlinear Maxwellian Landau
  damping `f₀(x, y, vₓ, v_y) = (1 + αₓ cos(kₓ x) + α_y cos(k_y y)) exp(-(vₓ² + v_y²)/2) / (2π)`.
- [`NonlinearVlasovPoisson.oblique_landau_2d`](@ref): 2D2V oblique nonlinear Landau damping
  `f₀(x, y, vₓ, v_y) = (1 + α cos(kₓ x + k_y y)) exp(-(vₓ² + v_y²)/2) / (2π)`.
- [`NonlinearVlasovPoisson.two_stream_2d`](@ref): 2D2V nonlinear two-stream instability
  `f₀(x, y, vₓ, v_y) = (1 + αₓ cos(kₓ x) + α_y cos(k_y y)) vₓ² exp(-(vₓ² + v_y²)/2) / (2π)`.
- [`NonlinearVlasovPoisson.bernstein_2d`](@ref): 2D2V perpendicular electron Bernstein waves in a
  uniform out-of-plane magnetic field `B0 * e_z`.
- [`NonlinearVlasovPoisson.landau_damping_3d`](@ref): 3D3V coupled nonlinear Maxwellian Landau
  damping.
- [`NonlinearVlasovPoisson.oblique_landau_3d`](@ref): 3D3V oblique nonlinear Landau damping.
- [`NonlinearVlasovPoisson.two_stream_3d`](@ref): 3D3V coupled nonlinear two-stream instability.
"""
module NonlinearVlasovPoisson

export landau_damping, two_stream, landau_damping_2d, oblique_landau_2d, two_stream_2d,
       bernstein_2d, landau_damping_3d, oblique_landau_3d, two_stream_3d

using MultisymplecticIntegrators: LowVlasovProblem, LowVlasov2DProblem, LowVlasov3DProblem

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

function _landau_2d_f0(x, y, vx, vy, params)
    T = float(promote_type(typeof(x), typeof(y), typeof(vx), typeof(vy)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    ax = convert(T, params.ax)
    ay = convert(T, params.ay)
    return (one(T) + ax * cos(kx * x) + ay * cos(ky * y)) *
           exp(-T(0.5) * (vx^2 + vy^2)) / (T(2) * T(π))
end

function _oblique_landau_2d_f0(x, y, vx, vy, params)
    T = float(promote_type(typeof(x), typeof(y), typeof(vx), typeof(vy)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    alpha = convert(T, params.alpha)
    return (one(T) + alpha * cos(kx * x + ky * y)) *
           exp(-T(0.5) * (vx^2 + vy^2)) / (T(2) * T(π))
end

function _two_stream_2d_f0(x, y, vx, vy, params)
    T = float(promote_type(typeof(x), typeof(y), typeof(vx), typeof(vy)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    ax = convert(T, params.ax)
    ay = convert(T, params.ay)
    return (one(T) + ax * cos(kx * x) + ay * cos(ky * y)) *
           (vx^2) * exp(-T(0.5) * (vx^2 + vy^2)) / (T(2) * T(π))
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

function _pair_real(::Type{T}, val, name::Symbol) where {T <: AbstractFloat}
    if val isa Real
        v = convert(T, val)
        return (v, v)
    end
    length(val) == 2 || throw(ArgumentError("$name must be a scalar or 2-tuple, got $val"))
    return (convert(T, val[1]), convert(T, val[2]))
end

function _preset(f0, ::Type{T}, k, alpha, vmax, timespan, timestep) where {T}
    kT, alphaT, vmaxT = _check_vlasov_params(T, k, alpha, vmax)
    return LowVlasovProblem(;
        initial_distribution = f0,
        params = (k = kT, alpha = alphaT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = (zero(T), T(2) * T(π) / kT),
        vspan = (-vmaxT, vmaxT))
end

# The 2D2V presets whose density perturbation is `alpha[1] cos(k[1] x) + alpha[2] cos(k[2] y)`.
function _preset_2d(f0, ::Type{T}, k, alpha, vmax, timespan, timestep, B0) where {T}
    kx, ky = _pair_real(T, k, :k)
    ax, ay = _pair_real(T, alpha, :alpha)
    vmx, vmy = _pair_real(T, vmax, :vmax)
    (isfinite(kx) && kx > zero(T) && isfinite(ky) && ky > zero(T)) ||
        throw(ArgumentError("wavenumbers k must be finite and positive, got $k"))
    (isfinite(ax) && isfinite(ay) && abs(ax) + abs(ay) < one(T)) ||
        throw(ArgumentError(
            "perturbation amplitudes alpha must satisfy |alpha[1]| + |alpha[2]| < 1, got $alpha"))
    (isfinite(vmx) && vmx > zero(T) && isfinite(vmy) && vmy > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    return LowVlasov2DProblem(;
        initial_distribution = f0,
        params = (kx = kx, ky = ky, ax = ax, ay = ay),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = ((zero(T), T(2) * T(π) / kx), (zero(T), T(2) * T(π) / ky)),
        vspan = ((-vmx, vmx), (-vmy, vmy)),
        B0 = B0)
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
    return _preset(_landau_f0, T, k, alpha, vmax, timespan, timestep)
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
    return _preset(_two_stream_f0, T, k, alpha, vmax, timespan, timestep)
end

"""
    NonlinearVlasovPoisson.landau_damping_2d(; T = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.25), T(0.25)), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.1), B0 = zero(T))

Build a [`LowVlasov2DProblem`](@ref) for coupled 2D2V nonlinear Maxwellian Landau damping on
`[0, 2π / k[1]] × [0, 2π / k[2]]` and `[-vmax, vmax]²` with optional uniform out-of-plane magnetic
field `B0` and initial density
`f₀(x, y, vₓ, v_y) = (1 + alpha[1] * cos(k[1] * x) + alpha[2] * cos(k[2] * y)) * exp(-(vₓ² + v_y²)/2) / (2π)`.
"""
function landau_damping_2d(; T::Type{<:AbstractFloat} = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.25), T(0.25)), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.1), B0::Real = zero(T))
    return _preset_2d(_landau_2d_f0, T, k, alpha, vmax, timespan, timestep, B0)
end

"""
    NonlinearVlasovPoisson.oblique_landau_2d(; T = Float64, k = (T(0.3), T(0.4)),
        alpha = T(0.5), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.1), B0 = zero(T))

Build a [`LowVlasov2DProblem`](@ref) for 2D2V oblique nonlinear Landau damping with wavevector
`k = (kₓ, k_y)`, optional uniform out-of-plane magnetic field `B0`, and initial density
`f₀(x, y, vₓ, v_y) = (1 + alpha * cos(kₓ * x + k_y * y)) * exp(-(vₓ² + v_y²)/2) / (2π)`.
For `B0 == 0` and the unbounded Maxwellian, rotational invariance matches 1D1V Landau damping at
wavenumber `‖k‖₂`. The velocity box `[-vmax, vmax]²` is not rotation-invariant: along `k / ‖k‖₂`
it reaches `vmax (|kₓ| + |k_y|) / ‖k‖₂`, `7 vmax / 5` for the default wavevector, so at finite
`vmax` the match is approximate and depends on the truncated Maxwellian tail.
"""
function oblique_landau_2d(; T::Type{<:AbstractFloat} = Float64, k = (T(0.3), T(0.4)),
        alpha = T(0.5), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.1), B0::Real = zero(T))
    kx, ky = _pair_real(T, k, :k)
    aT = convert(T, alpha)
    vmx, vmy = _pair_real(T, vmax, :vmax)
    (isfinite(kx) && kx > zero(T) && isfinite(ky) && ky > zero(T)) ||
        throw(ArgumentError("wavenumbers k must be finite and positive, got $k"))
    (isfinite(aT) && abs(aT) < one(T)) ||
        throw(ArgumentError("perturbation amplitude alpha must satisfy |alpha| < 1, got $alpha"))
    (isfinite(vmx) && vmx > zero(T) && isfinite(vmy) && vmy > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    Lx = T(2) * T(π) / kx
    Ly = T(2) * T(π) / ky
    return LowVlasov2DProblem(;
        initial_distribution = _oblique_landau_2d_f0,
        params = (kx = kx, ky = ky, alpha = aT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = ((zero(T), Lx), (zero(T), Ly)),
        vspan = ((-vmx, vmx), (-vmy, vmy)),
        B0 = B0)
end

"""
    NonlinearVlasovPoisson.two_stream_2d(; T = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.05), T(0.02)), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.2), B0 = zero(T))

Build a [`LowVlasov2DProblem`](@ref) for the coupled 2D2V nonlinear two-stream instability on
`[0, 2π / k[1]] × [0, 2π / k[2]]` and `[-vmax, vmax]²` with optional uniform out-of-plane magnetic
field `B0` and initial density
`f₀(x, y, vₓ, v_y) = (1 + alpha[1] * cos(k[1] * x) + alpha[2] * cos(k[2] * y)) * vₓ² * exp(-(vₓ² + v_y²)/2) / (2π)`.
"""
function two_stream_2d(; T::Type{<:AbstractFloat} = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.05), T(0.02)), vmax = T(5.5),
        timespan = (zero(T), T(20.0)), timestep = T(0.2), B0::Real = zero(T))
    return _preset_2d(_two_stream_2d_f0, T, k, alpha, vmax, timespan, timestep, B0)
end

"""
    NonlinearVlasovPoisson.bernstein_2d(; T = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.05), zero(T)), B0 = one(T), vmax = T(5.5),
        timespan = (zero(T), T(40.0)), timestep = T(0.1))

Build a [`LowVlasov2DProblem`](@ref) for 2D2V perpendicular electron Bernstein waves in a uniform
out-of-plane magnetic field `B0 * e_z` on `[0, 2π / k[1]] × [0, 2π / k[2]]` and `[-vmax, vmax]²`
with the initial density of [`NonlinearVlasovPoisson.landau_damping_2d`](@ref),
`f₀(x, y, vₓ, v_y) = (1 + alpha[1] * cos(k[1] * x) + alpha[2] * cos(k[2] * y)) * exp(-(vₓ² + v_y²)/2) / (2π)`.
"""
function bernstein_2d(; T::Type{<:AbstractFloat} = Float64, k = (T(0.5), T(0.5)),
        alpha = (T(0.05), zero(T)), B0::Real = one(T), vmax = T(5.5),
        timespan = (zero(T), T(40.0)), timestep = T(0.1))
    return landau_damping_2d(; T = T, k = k, alpha = alpha, vmax = vmax,
        timespan = timespan, timestep = timestep, B0 = B0)
end

function _triple_real(::Type{T}, val, name::Symbol) where {T <: AbstractFloat}
    if val isa Real
        v = convert(T, val)
        return (v, v, v)
    end
    length(val) == 3 || throw(ArgumentError("$name must be a scalar or 3-tuple, got $val"))
    return (convert(T, val[1]), convert(T, val[2]), convert(T, val[3]))
end

# The 3D3V presets whose density perturbation is
# `alpha[1] cos(k[1] x) + alpha[2] cos(k[2] y) + alpha[3] cos(k[3] z)`.
function _preset_3d(f0, ::Type{T}, k, alpha, vmax, timespan, timestep) where {T}
    kx, ky, kz = _triple_real(T, k, :k)
    ax, ay, az = _triple_real(T, alpha, :alpha)
    vmx, vmy, vmz = _triple_real(T, vmax, :vmax)
    (isfinite(kx) && kx > zero(T) && isfinite(ky) && ky > zero(T) &&
     isfinite(kz) && kz > zero(T)) ||
        throw(ArgumentError("wavenumbers k must be finite and positive, got $k"))
    (isfinite(ax) && isfinite(ay) && isfinite(az) &&
     abs(ax) + abs(ay) + abs(az) < one(T)) ||
        throw(ArgumentError(
            "perturbation amplitudes alpha must satisfy sum(abs, alpha) < 1, got $alpha"))
    (isfinite(vmx) && vmx > zero(T) && isfinite(vmy) && vmy > zero(T) &&
     isfinite(vmz) && vmz > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    return LowVlasov3DProblem(;
        initial_distribution = f0,
        params = (kx = kx, ky = ky, kz = kz, ax = ax, ay = ay, az = az),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = ((zero(T), T(2) * T(π) / kx), (zero(T), T(2) * T(π) / ky),
            (zero(T), T(2) * T(π) / kz)),
        vspan = ((-vmx, vmx), (-vmy, vmy), (-vmz, vmz)))
end

function _landau_3d_f0(x, y, z, vx, vy, vz, params)
    T = float(promote_type(
        typeof(x), typeof(y), typeof(z), typeof(vx), typeof(vy), typeof(vz)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    kz = convert(T, params.kz)
    ax = convert(T, params.ax)
    ay = convert(T, params.ay)
    az = convert(T, params.az)
    norm3 = (T(2) * T(π)) * sqrt(T(2) * T(π))
    return (one(T) + ax * cos(kx * x) + ay * cos(ky * y) + az * cos(kz * z)) *
           exp(-T(0.5) * (vx^2 + vy^2 + vz^2)) / norm3
end

function _oblique_landau_3d_f0(x, y, z, vx, vy, vz, params)
    T = float(promote_type(
        typeof(x), typeof(y), typeof(z), typeof(vx), typeof(vy), typeof(vz)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    kz = convert(T, params.kz)
    alpha = convert(T, params.alpha)
    norm3 = (T(2) * T(π)) * sqrt(T(2) * T(π))
    return (one(T) + alpha * cos(kx * x + ky * y + kz * z)) *
           exp(-T(0.5) * (vx^2 + vy^2 + vz^2)) / norm3
end

function _two_stream_3d_f0(x, y, z, vx, vy, vz, params)
    T = float(promote_type(
        typeof(x), typeof(y), typeof(z), typeof(vx), typeof(vy), typeof(vz)))
    kx = convert(T, params.kx)
    ky = convert(T, params.ky)
    kz = convert(T, params.kz)
    ax = convert(T, params.ax)
    ay = convert(T, params.ay)
    az = convert(T, params.az)
    norm3 = (T(2) * T(π)) * sqrt(T(2) * T(π))
    return (one(T) + ax * cos(kx * x) + ay * cos(ky * y) + az * cos(kz * z)) *
           (vx^2) * exp(-T(0.5) * (vx^2 + vy^2 + vz^2)) / norm3
end

"""
    NonlinearVlasovPoisson.landau_damping_3d(; T = Float64, k = (T(0.5), T(0.5), T(0.5)),
        alpha = (T(0.2), T(0.2), T(0.2)), vmax = T(5.0),
        timespan = (zero(T), T(10.0)), timestep = T(0.1))

Build a [`LowVlasov3DProblem`](@ref) for coupled 3D3V nonlinear Maxwellian Landau damping on
`[0, 2π / k[1]] × [0, 2π / k[2]] × [0, 2π / k[3]]` and `[-vmax, vmax]³`.
"""
function landau_damping_3d(; T::Type{<:AbstractFloat} = Float64,
        k = (T(0.5), T(0.5), T(0.5)), alpha = (T(0.2), T(0.2), T(0.2)),
        vmax = T(5.0), timespan = (zero(T), T(10.0)), timestep = T(0.1))
    return _preset_3d(_landau_3d_f0, T, k, alpha, vmax, timespan, timestep)
end

"""
    NonlinearVlasovPoisson.oblique_landau_3d(; T = Float64,
        k = (one(T) / T(6), one(T) / T(3), one(T) / T(3)), alpha = T(0.5), vmax = T(5.0),
        timespan = (zero(T), T(10.0)), timestep = T(0.1))

Build a [`LowVlasov3DProblem`](@ref) for 3D3V oblique nonlinear Landau damping with wavevector
`k = (kₓ, k_y, k_z)`. The default Pythagorean quadruple wavevector `(1/6, 1/3, 1/3)` has exact
magnitude `‖k‖₂ = 0.5`. For the unbounded Maxwellian, rotational invariance makes
`E_pot / (Lₓ L_y L_z)` equal to that of 1D1V Landau damping at `k = 0.5`. The velocity cube
`[-vmax, vmax]³` is not rotation-invariant: along `k / ‖k‖₂` it reaches
`vmax (|kₓ| + |k_y| + |k_z|) / ‖k‖₂`, `5 vmax / 3` for the default wavevector, so at finite
`vmax` the match is approximate and depends on the truncated Maxwellian tail.
"""
function oblique_landau_3d(; T::Type{<:AbstractFloat} = Float64,
        k = (one(T) / T(6), one(T) / T(3), one(T) / T(3)), alpha = T(0.5),
        vmax = T(5.0), timespan = (zero(T), T(10.0)), timestep = T(0.1))
    kx, ky, kz = _triple_real(T, k, :k)
    aT = convert(T, alpha)
    vmx, vmy, vmz = _triple_real(T, vmax, :vmax)
    (isfinite(kx) && kx > zero(T) && isfinite(ky) && ky > zero(T) &&
     isfinite(kz) && kz > zero(T)) ||
        throw(ArgumentError("wavenumbers k must be finite and positive, got $k"))
    (isfinite(aT) && abs(aT) < one(T)) ||
        throw(ArgumentError("perturbation amplitude alpha must satisfy |alpha| < 1, got $alpha"))
    (isfinite(vmx) && vmx > zero(T) && isfinite(vmy) && vmy > zero(T) &&
     isfinite(vmz) && vmz > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    Lx = T(2) * T(π) / kx
    Ly = T(2) * T(π) / ky
    Lz = T(2) * T(π) / kz
    return LowVlasov3DProblem(;
        initial_distribution = _oblique_landau_3d_f0,
        params = (kx = kx, ky = ky, kz = kz, alpha = aT),
        timespan = (convert(T, timespan[1]), convert(T, timespan[2])),
        timestep = convert(T, timestep),
        xspan = ((zero(T), Lx), (zero(T), Ly), (zero(T), Lz)),
        vspan = ((-vmx, vmx), (-vmy, vmy), (-vmz, vmz)))
end

"""
    NonlinearVlasovPoisson.two_stream_3d(; T = Float64, k = (T(0.5), T(0.5), T(0.5)),
        alpha = (T(0.05), T(0.02), T(0.02)), vmax = T(5.0),
        timespan = (zero(T), T(18.0)), timestep = T(0.2))

Build a [`LowVlasov3DProblem`](@ref) for the coupled 3D3V nonlinear two-stream instability on
`[0, 2π / k[1]] × [0, 2π / k[2]] × [0, 2π / k[3]]` and `[-vmax, vmax]³`.
"""
function two_stream_3d(; T::Type{<:AbstractFloat} = Float64,
        k = (T(0.5), T(0.5), T(0.5)), alpha = (T(0.05), T(0.02), T(0.02)),
        vmax = T(5.0), timespan = (zero(T), T(18.0)), timestep = T(0.2))
    return _preset_3d(_two_stream_3d_f0, T, k, alpha, vmax, timespan, timestep)
end

end
