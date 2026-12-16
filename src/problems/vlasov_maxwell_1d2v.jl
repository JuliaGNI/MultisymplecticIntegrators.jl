"""
    VlasovMaxwell1D2VProblem(; timespan, timestep, k = 1.25, v_beam = 0.3,
        sigma = (0.02, 0.02), beta0 = 1e-3)

The 1D2V (`t + x + vₓ + v_y`) Vlasov–Maxwell problem of the Weibel instability (E. S. Weibel,
*Phys. Rev. Lett.* 2, 83–84, 1959, doi:10.1103/PhysRevLett.2.83), periodic in `x` on
`xspan = (0, 2π/k)`: two counter-streaming beams, Maxwellians that drift in `v_y` by `±v_b`, with
the distribution

```math
f_0(x, v_x, v_y) \\propto \\exp\\left(-\\frac{v_x^2}{2\\sigma_x^2}\\right)
    \\left[\\exp\\left(-\\frac{(v_y - v_b)^2}{2\\sigma_y^2}\\right)
    + \\exp\\left(-\\frac{(v_y + v_b)^2}{2\\sigma_y^2}\\right)\\right]
```

of unit density, `v_b = v_beam` and `sigma = (σ_x, σ_y)`, and the magnetic seed
`B_z(x, 0) = beta0 cos(k x)`. The fields are `E_x`, `E_y` and the vector potential `A_y` with
`B_z = ∂ₓA_y`; every field but `A_y` and `E_x` starts at zero, and `E_x` solves the Gauss law
`∂ₓE_x = ρ - 1` of the particles that a method loads. The units are `q = +1`, `m = 1` and `c = 1`
against a neutralising background of density 1, so the force on a particle is `+E + v × B`.

The element type `T` is the floating-point type of `timespan`, `float` of an integer one, and must
be `Float32` or `Float64`. `timestep`, `k`, `v_beam`, `sigma` and `beta0` are converted to `T`.
`k` is a finite positive real, not a `Bool`, with a finite period `2π/k`; `sigma` is a pair of
finite positive reals; `v_beam` and `beta0` are finite reals, zero included. The timespan holds at
least one step and fewer than `2^62` steps. Each violation throws an `ArgumentError`. The
positional constructors `VlasovMaxwell1D2VProblem(timespan, timestep, k, v_beam, sigma, beta0)`
and `VlasovMaxwell1D2VProblem{T}(…)` apply the same guards.

`VlasovMaxwellSplitting` integrates it.
"""
struct VlasovMaxwell1D2VProblem{T <: AbstractFloat}
    timespan::NTuple{2, T}
    timestep::T
    k::T
    v_beam::T
    sigma::NTuple{2, T}
    beta0::T

    function VlasovMaxwell1D2VProblem{T}(timespan, timestep, k::Real, v_beam::Real, sigma,
            beta0::Real) where {T <: AbstractFloat}
        T === Float32 || T === Float64 ||
            throw(ArgumentError("the element type must be Float32 or Float64, got $T"))
        tspan = _interval(T, timespan, :timespan)
        h = convert(T, timestep)
        (isfinite(h) && h > zero(T)) ||
            throw(ArgumentError("timestep must be finite and positive, got $h"))
        (Float64(tspan[2]) - Float64(tspan[1])) / Float64(h) < 2.0^62 ||
            throw(ArgumentError("timespan $tspan holds too many steps of $h"))
        ntimesteps(tspan..., h) ≥ 1 ||
            throw(ArgumentError("timespan $tspan holds no step of $h"))
        k isa Bool && throw(ArgumentError("k must not be a Bool, got $k"))
        kT = convert(T, k)
        (isfinite(kT) && kT > zero(T)) ||
            throw(ArgumentError("k must be finite and positive, got $kT"))
        isfinite(2 * T(π) / kT) ||
            throw(ArgumentError("the period 2π/k must be finite, got k = $kT"))
        sigma isa Tuple{Real, Real} ||
            throw(ArgumentError("sigma must be a pair of reals, got $sigma"))
        σ = (convert(T, sigma[1]), convert(T, sigma[2]))
        all(s -> isfinite(s) && s > zero(T), σ) ||
            throw(ArgumentError("sigma must be finite and positive, got $σ"))
        vb = convert(T, v_beam)
        isfinite(vb) || throw(ArgumentError("v_beam must be finite, got $vb"))
        b0 = convert(T, beta0)
        isfinite(b0) || throw(ArgumentError("beta0 must be finite, got $b0"))
        return new{T}(tspan, h, kT, vb, σ, b0)
    end
end

function VlasovMaxwell1D2VProblem(timespan::NTuple{2, T}, timestep::T, k::T, v_beam::T,
        sigma::NTuple{2, T}, beta0::T) where {T <: AbstractFloat}
    return VlasovMaxwell1D2VProblem{T}(timespan, timestep, k, v_beam, sigma, beta0)
end

function VlasovMaxwell1D2VProblem(;
        timespan,
        timestep,
        k::Real = 1.25,
        v_beam::Real = 0.3,
        sigma = (0.02, 0.02),
        beta0::Real = 1.0e-3)
    T = float(eltype(promote(timespan...)))
    return VlasovMaxwell1D2VProblem{T}(timespan, timestep, k, v_beam, sigma, beta0)
end

timespan(problem::VlasovMaxwell1D2VProblem) = problem.timespan
timestep(problem::VlasovMaxwell1D2VProblem) = problem.timestep
xspan(problem::VlasovMaxwell1D2VProblem{T}) where {T} = (zero(T), 2 * T(π) / problem.k)
