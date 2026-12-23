# Reusable problem-specific physics diagnostics, canonical step-map extractors,
# time-reversibility audits, and non-symplectic RK4 manifold controls for non-Vlasov
# PDE benchmarks in `MultisymplecticIntegrators.jl`.
#
# Depends only on `MultisymplecticIntegrators`, `GeometricBase`, `GeometricIntegratorsBase`,
# `GeometricSolutions`, `GeometricSolvers`, `ForwardDiff`, `LinearAlgebra`, `SimpleSplines`,
# and `Test`.

using ForwardDiff
using GeometricBase: timestep, timespan, timesteps
using GeometricIntegratorsBase: GeometricIntegrator, cache, integrate!, reset!,
                                solutionstep
using GeometricSolutions: GeometricSolution
import GeometricSolvers
using LinearAlgebra
using MultisymplecticIntegrators
using SimpleSplines
using Test

# ---- Quadrature & signal-processing helpers ----------------------------------

# Trapezoidal integration on an arbitrary sorted grid `x`, or uniform periodic rectangle rule.
function _quad_integral(x::AbstractVector{<:Real}, f::AbstractVector{<:Real};
        periodic::Bool = false)
    n = length(x)
    length(f) == n || throw(DimensionMismatch("x and f must have the same length"))
    n ≥ 2 || return 0.0
    if periodic
        dx = Float64(x[2] - x[1])
        return dx * sum(Float64, f)
    end
    acc = 0.0
    for j in 1:(n - 1)
        acc += 0.5 * (Float64(f[j]) + Float64(f[j + 1])) * Float64(x[j + 1] - x[j])
    end
    return acc
end

# Unwrap a phase sequence `ϕ` in radians (removing `2π` jumps).
function _unwrap_phase(ϕ::AbstractVector{<:Real})
    out = Float64.(ϕ)
    for i in 2:length(out)
        Δ = out[i] - out[i - 1]
        while Δ > π
            out[i:end] .-= 2π
            Δ -= 2π
        end
        while Δ < -π
            out[i:end] .+= 2π
            Δ += 2π
        end
    end
    return out
end

# Ordinary least squares slope and intercept for `y ≈ a + b * (t - t[1])`.
function _linear_fit(t::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(t)
    length(y) == n || throw(DimensionMismatch("t and y must share length"))
    n < 2 && return (intercept = isempty(y) ? 0.0 : Float64(y[1]), slope = 0.0)
    τ = Float64.(t) .- Float64(t[1])
    yf = Float64.(y)
    τm = sum(τ) / n
    ym = sum(yf) / n
    num = 0.0
    den = 0.0
    for i in 1:n
        d = τ[i] - τm
        num += d * (yf[i] - ym)
        den += d * d
    end
    slope = den == 0.0 ? 0.0 : num / den
    intercept = ym - slope * τm
    return (; intercept, slope)
end

"""
    energy_oscillation_and_drift(t, energies)

Decompose a time series of total energies `E(t)` into relative maximum deviation
`max_rel_err`, linear secular drift rate `drift_slope`, cumulative linear drift
`total_drift = |drift_slope| * (t[end] - t[1])`, and detrended oscillation amplitude
`osc_amplitude`.
"""
function energy_oscillation_and_drift(t::AbstractVector{<:Real},
        energies::AbstractVector{<:Real})
    n = length(energies)
    length(t) == n || throw(DimensionMismatch("t and energies must share length"))
    n == 0 && return (; max_rel_err = NaN, osc_amplitude = NaN, drift_slope = NaN,
        total_drift = NaN)
    E0 = Float64(energies[1])
    scale = max(abs(E0), eps(Float64))
    rel = [(Float64(energies[i]) - E0) / scale for i in 1:n]
    fit = _linear_fit(t, rel)
    τ = Float64.(t) .- Float64(t[1])
    detrended = [rel[i] - (fit.intercept + fit.slope * τ[i]) for i in 1:n]
    return (;
        max_rel_err = maximum(abs, rel),
        osc_amplitude = maximum(abs, detrended),
        drift_slope = fit.slope,
        total_drift = abs(fit.slope * (Float64(t[end]) - Float64(t[1]))))
end

# ---- 1. Wave physics diagnostics ---------------------------------------------

"""
    wave_physics_diagnostics(t, x, u, v, w; c, boundary = :dirichlet, k_init = 1,
                             xspan = nothing, pulse_sigma = nothing)

Problem-specific physics diagnostics for scalar 1+1D `Wave`:

- `boundary === :dirichlet`: modal dispersion error `rel_dispersion_error` of mode `k_init`,
  spurious high-`k` modal energy leakage `high_k_leakage`, and boundary Poynting flux
  balance residual `poynting_flux_residual`.
- `boundary === :periodic`: Fourier modal dispersion error, pulse width drift
  `width_drift`, pulse skewness `max_skewness`, and trailing dispersive wave-train norm
  `trailing_wave_norm` outside `|d_per(x, x_c)| > 4 * pulse_sigma`.

Both dispersion errors fit the temporal phase of one mode from its displacement and
velocity projections, so a standing and a travelling mode give the same frequency.
`xspan = nothing` takes `(first(x), last(x))` on a Dirichlet grid and the period
`last(x) - first(x) + Δx` on the half-open periodic grid.
"""
function wave_physics_diagnostics(t::AbstractVector{<:Real}, x::AbstractVector{<:Real},
        u::AbstractVector{<:AbstractVector{<:Real}},
        v::AbstractVector{<:AbstractVector{<:Real}},
        w::AbstractVector{<:AbstractVector{<:Real}};
        c::Real, boundary::Symbol = :dirichlet, k_init::Integer = 1,
        xspan = nothing, pulse_sigma = nothing)
    nt = length(t)
    nx = length(x)
    a, b = if xspan !== nothing
        Float64(xspan[1]), Float64(xspan[2])
    elseif boundary === :periodic
        Float64(first(x)), Float64(last(x) + (x[2] - x[1]))
    else
        Float64(first(x)), Float64(last(x))
    end
    L = b - a
    cf = Float64(c)

    # Energy trajectory for oscillation/drift and Poynting balance.
    energies = [0.5 * _quad_integral(x,
                    [Float64(v[n][j])^2 + cf^2 * Float64(w[n][j])^2 for j in 1:nx];
                    periodic = (boundary === :periodic)) for n in 1:nt]
    ed = energy_oscillation_and_drift(t, energies)

    # Boundary Poynting flux balance: dE/dt = [c^2 v w]_a^b.
    poynting_res = 0.0
    if boundary === :dirichlet && nt ≥ 2
        flux = [cf^2 * (Float64(v[n][end]) * Float64(w[n][end]) -
                 Float64(v[n][1]) * Float64(w[n][1])) for n in 1:nt]
        for n in 1:(nt - 1)
            dt = Float64(t[n + 1] - t[n])
            rhs = 0.5 * dt * (flux[n] + flux[n + 1])
            poynting_res = max(poynting_res, abs((energies[n + 1] - energies[n]) - rhs))
        end
    end

    if boundary === :dirichlet
        # The sine modes resolved by `nx` nodes with fixed ends are `1, …, nx - 2`.
        kmax = max(k_init + 2, min(8, nx ÷ 4))
        kmax ≤ nx - 2 || throw(ArgumentError(
            "mode k_init + 2 = $(k_init + 2) is not resolved by $nx Dirichlet nodes"))
        ω_k(k) = k * π * cf / L
        ak = zeros(Float64, nt, kmax)
        vk = zeros(Float64, nt, kmax)
        for k in 1:kmax
            basis = [sin(k * π * (Float64(xj) - a) / L) for xj in x]
            for n in 1:nt
                ak[n, k] = (2.0 / L) * _quad_integral(x, Float64.(u[n]) .* basis)
                vk[n, k] = (2.0 / L) * _quad_integral(x, Float64.(v[n]) .* basis)
            end
        end
        ω_dir = ω_k(k_init)
        ϕ = _unwrap_phase([atan(-vk[n, k_init] / ω_dir, ak[n, k_init]) for n in 1:nt])
        ω_num = _linear_fit(t, ϕ).slope
        rel_disp = abs(ω_num - ω_dir) / ω_dir

        leak = 0.0
        for n in 1:nt
            e_tot = 0.0
            e_hi = 0.0
            for k in 1:kmax
                ek = 0.5 * (vk[n, k]^2 + ω_k(k)^2 * ak[n, k]^2)
                e_tot += ek
                k > k_init && (e_hi += ek)
            end
            e_tot > 0 && (leak = max(leak, e_hi / e_tot))
        end
        return (; energy = ed, rel_dispersion_error = rel_disp, ω_num, ω_exact = ω_dir,
            high_k_leakage = leak, poynting_flux_residual = poynting_res,
            width_drift = NaN, max_skewness = NaN, trailing_wave_norm = NaN)
    elseif boundary === :periodic
        # Circular centroid, width, skewness, and trailing wave-train norm.
        θ = [2π * (Float64(xj) - a) / L for xj in x]
        widths = zeros(Float64, nt)
        skews = zeros(Float64, nt)
        trail = 0.0
        σ0 = pulse_sigma === nothing ? 0.05 * L : Float64(pulse_sigma)
        u0_norm = sqrt(_quad_integral(x, Float64.(u[1]) .^ 2; periodic = true))
        for n in 1:nt
            ρ = Float64.(u[n]) .^ 2
            mass = max(_quad_integral(x, ρ; periodic = true), eps(Float64))
            cs = _quad_integral(x, ρ .* cos.(θ); periodic = true) / mass
            sn = _quad_integral(x, ρ .* sin.(θ); periodic = true) / mass
            θc = atan(sn, cs)
            xc = a + mod(θc, 2π) * L / (2π)
            dper = [mod(Float64(xj) - xc + 0.5 * L, L) - 0.5 * L for xj in x]
            var = max(_quad_integral(x, ρ .* (dper .^ 2); periodic = true) / mass, 0.0)
            σ = sqrt(var)
            widths[n] = σ
            m3 = _quad_integral(x, ρ .* (dper .^ 3); periodic = true) / mass
            skews[n] = σ > 1e-12 ? abs(m3 / σ^3) : 0.0
            tail_ρ = [abs(dper[j]) > 4.0 * σ0 ? ρ[j] : 0.0 for j in 1:nx]
            trail = max(trail,
                sqrt(_quad_integral(x, tail_ρ; periodic = true)) /
                max(u0_norm, eps(Float64)))
        end
        # Fundamental Fourier mode dispersion check. Each of the cosine and sine projections
        # of mode 1 is a harmonic oscillator of frequency `ω_per`; fit the temporal phase of
        # the one with the larger amplitude from its displacement and velocity projections.
        ω_per = 2π * cf / L
        proj(f, g) = [_quad_integral(x, Float64.(f[n]) .* g; periodic = true) for n in 1:nt]
        cu, cv = proj(u, cos.(θ)), proj(v, cos.(θ))
        su, sv = proj(u, sin.(θ)), proj(v, sin.(θ))
        amp(a_, v_) = maximum(n -> hypot(a_[n], v_[n] / ω_per), 1:nt)
        au, av = amp(cu, cv) ≥ amp(su, sv) ? (cu, cv) : (su, sv)
        rel_disp = if amp(au, av) > 1e-10
            ϕ = _unwrap_phase([atan(-av[n] / ω_per, au[n]) for n in 1:nt])
            abs(_linear_fit(t, ϕ).slope - ω_per) / ω_per
        else
            NaN
        end
        return (;
            energy = ed, rel_dispersion_error = rel_disp, ω_num = NaN, ω_exact = ω_per,
            high_k_leakage = NaN, poynting_flux_residual = NaN,
            width_drift = maximum(abs, widths .- widths[1]) / max(widths[1], eps(Float64)),
            max_skewness = maximum(skews), trailing_wave_norm = trail)
    else
        throw(ArgumentError("boundary must be :dirichlet or :periodic, got $boundary"))
    end
end

# ---- 2. VectorWave & PeriodicVectorWave physics diagnostics ------------------

"""
    vector_wave_physics_diagnostics(t, x, u1, u2, v1, v2, w1, w2; c, m = 0.0, β = 0.0,
                                    periodic = false, rotating_a = nothing,
                                    rotating_k = nothing)

Problem-specific physics diagnostics for coupled 2-component SO(2)-symmetric wave models
(`VectorWave` and `PeriodicVectorWave`):

- Global SO(2) Noether angular momentum `J(t)`, its max absolute drift `max_dJ_abs`, and
  its max drift relative to `|J(t₀)|`, `max_dJ_rel` (`NaN` where `J(t₀) = 0`).
- Energy partition `(kinetic, gradient, mass, quartic)` and total-energy oscillation/drift.
- On the exact rotating wave (`rotating_a !== nothing`), amplitude-dependent nonlinear
  frequency error `rel_freq_error` and circular-polarisation modulus error `modulus_err`.
- On periodic grids, odd-harmonic cascade ratio `odd_harmonic_ratio`: the displacement
  power of the final state in the odd modes `3 ≤ k < N/2` relative to that in `k = 1`.
"""
function vector_wave_physics_diagnostics(
        t::AbstractVector{<:Real}, x::AbstractVector{<:Real},
        u1::AbstractVector{<:AbstractVector{<:Real}},
        u2::AbstractVector{<:AbstractVector{<:Real}},
        v1::AbstractVector{<:AbstractVector{<:Real}},
        v2::AbstractVector{<:AbstractVector{<:Real}},
        w1::AbstractVector{<:AbstractVector{<:Real}},
        w2::AbstractVector{<:AbstractVector{<:Real}};
        c::Real, m::Real = 0.0, β::Real = 0.0, periodic::Bool = false,
        rotating_a = nothing, rotating_k = nothing)
    nt = length(t)
    nx = length(x)
    cf, mf, βf = Float64(c), Float64(m), Float64(β)
    J = zeros(Float64, nt)
    T_kin = zeros(Float64, nt)
    V_grad = zeros(Float64, nt)
    V_mass = zeros(Float64, nt)
    V_quart = zeros(Float64, nt)
    E_tot = zeros(Float64, nt)

    for n in 1:nt
        U1, U2 = Float64.(u1[n]), Float64.(u2[n])
        V1, V2 = Float64.(v1[n]), Float64.(v2[n])
        W1, W2 = Float64.(w1[n]), Float64.(w2[n])
        r2 = @. U1^2 + U2^2
        J[n] = _quad_integral(x, @. U1 * V2 - U2 * V1; periodic)
        T_kin[n] = 0.5 * _quad_integral(x, @. V1^2 + V2^2; periodic)
        V_grad[n] = 0.5 * cf^2 * _quad_integral(x, @. W1^2 + W2^2; periodic)
        V_mass[n] = 0.5 * mf^2 * _quad_integral(x, r2; periodic)
        V_quart[n] = 0.25 * βf * _quad_integral(x, r2 .^ 2; periodic)
        E_tot[n] = T_kin[n] + V_grad[n] + V_mass[n] + V_quart[n]
    end
    ed = energy_oscillation_and_drift(t, E_tot)
    max_dJ_abs = maximum(abs, J .- J[1])
    max_dJ_rel = iszero(J[1]) ? NaN : max_dJ_abs / abs(J[1])

    # Rotating wave frequency shift and polarisation modulus stability.
    rel_freq_err = NaN
    ω_num = NaN
    ω_exact = NaN
    modulus_err = NaN
    if rotating_a !== nothing && rotating_k !== nothing
        af = Float64(rotating_a)
        kf = Float64(rotating_k)
        ω_exact = sqrt(cf^2 * kf^2 + mf^2 + βf * af^2)
        modulus_err = maximum(1:nt) do n
            maximum(j -> abs(hypot(Float64(u1[n][j]), Float64(u2[n][j])) - af), 1:nx)
        end
        # Project `z(t, x) = u1 + i u2 ≈ a exp(i(k x - ω t))` onto `exp(i k x)`.
        re_proj = [_quad_integral(x,
                       [Float64(u1[n][j]) * cos(kf * Float64(x[j])) +
                        Float64(u2[n][j]) * sin(kf * Float64(x[j])) for j in 1:nx]; periodic)
                   for n in 1:nt]
        im_proj = [_quad_integral(x,
                       [Float64(u2[n][j]) * cos(kf * Float64(x[j])) -
                        Float64(u1[n][j]) * sin(kf * Float64(x[j])) for j in 1:nx]; periodic)
                   for n in 1:nt]
        ϕ = _unwrap_phase([atan(im_proj[n], re_proj[n]) for n in 1:nt])
        ω_num = -_linear_fit(t, ϕ).slope
        rel_freq_err = abs(ω_num - ω_exact) / ω_exact
    end

    # Odd-harmonic spectral transfer on periodic grids.
    odd_ratio = NaN
    if periodic
        L = Float64(x[end] - x[1] + (x[2] - x[1]))
        function harm_power(k)
            θ = [2π * k * Float64(xj - x[1]) / L for xj in x]
            c1 = _quad_integral(x, Float64.(u1[end]) .* cos.(θ); periodic = true)
            s1 = _quad_integral(x, Float64.(u1[end]) .* sin.(θ); periodic = true)
            c2 = _quad_integral(x, Float64.(u2[end]) .* cos.(θ); periodic = true)
            s2 = _quad_integral(x, Float64.(u2[end]) .* sin.(θ); periodic = true)
            return c1^2 + s1^2 + c2^2 + s2^2
        end
        odd_power = sum(harm_power, 3:2:((nx - 1) ÷ 2); init = 0.0)
        odd_ratio = odd_power / max(harm_power(1), eps(Float64))
    end

    return (;
        energy = ed,
        J,
        max_dJ_abs,
        max_dJ_rel,
        partition = (; T_kin, V_grad, V_mass, V_quart),
        ω_num,
        ω_exact,
        rel_freq_err,
        modulus_err,
        odd_harmonic_ratio = odd_ratio)
end

# ---- 3. SineGordon exact 2-soliton / breather & physics diagnostics ----------

"""
    hirota_kink_antikink(t, x; c = 1.0, velocity = 0.4) -> (u, v, w)

Exact Hirota 2-soliton kink–antikink collision solution of `c u_tt − u_xx + sin(u) = 0`:

    u(t, x) = 4 atan(sinh(γ v t) / (√c v cosh(γ x))),    γ = 1 / √(1 − c v²).

At `t < 0` a kink and antikink approach each other at speed `v`; they collide at `t = 0`
and re-emerge with the exact soliton phase shift.
"""
function hirota_kink_antikink(t::Real, x::Real; c::Real = 1.0, velocity::Real = 0.4)
    T = float(promote_type(typeof(t), typeof(x), typeof(c), typeof(velocity)))
    cf, vf = T(c), T(velocity)
    sc = sqrt(cf)
    v_tilde = sc * vf
    iszero(vf) && throw(ArgumentError("need a nonzero velocity, got $velocity"))
    abs(v_tilde) < one(T) ||
        throw(ArgumentError("need c * velocity² < 1, got $(v_tilde^2)"))
    γ = one(T) / sqrt(one(T) - v_tilde^2)
    s = sinh(γ * vf * T(t))
    ch = cosh(γ * vf * T(t))
    cx = cosh(γ * T(x))
    sx = sinh(γ * T(x))
    arg = s / (v_tilde * cx)
    denom = one(T) + arg^2
    u = 4 * atan(arg)
    v = 4 * (γ * ch / (sc * cx)) / denom
    w = -4 * (γ * s * sx / (v_tilde * cx^2)) / denom
    return (; u, v, w)
end

"""
    sine_gordon_breather(t, x; c = 1.0, ω = 0.6) -> (u, v, w)

Exact standing breather solution of `c u_tt − u_xx + sin(u) = 0` for `0 < √c ω < 1`:

    u(t, x) = 4 atan((η / ω̃) sin(ω t) / cosh(η x)),    ω̃ = √c ω, η = √(1 − ω̃²).
"""
function sine_gordon_breather(t::Real, x::Real; c::Real = 1.0, ω::Real = 0.6)
    T = float(promote_type(typeof(t), typeof(x), typeof(c), typeof(ω)))
    cf, ωf = T(c), T(ω)
    ω̃ = sqrt(cf) * ωf
    (zero(T) < ω̃ < one(T)) || throw(ArgumentError("need 0 < √c ω < 1, got $ω̃"))
    η = sqrt(one(T) - ω̃^2)
    cx = cosh(η * T(x))
    sx = sinh(η * T(x))
    arg = (η / ω̃) * sin(ωf * T(t)) / cx
    denom = one(T) + arg^2
    u = 4 * atan(arg)
    v = 4 * (η * ωf / ω̃) * cos(ωf * T(t)) / (cx * denom)
    w = -4 * (η^2 / ω̃) * sin(ωf * T(t)) * sx / (cx^2 * denom)
    return (; u, v, w)
end

"""
    sine_gordon_physics_diagnostics(t, x, u, v, w; c, periodic = false, v0 = nothing,
                                    γ = nothing, breather_period = nothing)

Problem-specific physics diagnostics for `SineGordon` (`L = ½(c v² − w²) − (1 − cos u)`):

- Topological winding number `Q(t) = (1 / 2π) ∫ u_x dx` and drift `max_dQ`.
- Field translation momentum `P(t) = −c ∫ u_t u_x dx` and drift `max_dP`.
- Energy oscillation/drift plus relativistic kink observables: energy-centroid trajectory
  `x_c(t)`, fitted velocity `v_num` (and `velocity_drift` when `v0 !== nothing`), Lorentz
  energy-density width `lorentz_width`, and Peierls–Nabarro tail radiation fraction
  `tail_radiation_fraction` outside `|x − x_c| > 6 / γ`.
- Breather peak amplitude trajectory `peak_amp`, and `amp_decay_ratio`, the last peak
  amplitude over the first. The two samples are at the same breather phase only when the
  horizon is a whole number of periods, so the ratio is computed only when
  `breather_period` is given and the horizon is a whole multiple of it, and is `NaN`
  otherwise.
"""
function sine_gordon_physics_diagnostics(t::AbstractVector{<:Real},
        x::AbstractVector{<:Real}, u::AbstractVector{<:AbstractVector{<:Real}},
        v::AbstractVector{<:AbstractVector{<:Real}},
        w::AbstractVector{<:AbstractVector{<:Real}};
        c::Real, periodic::Bool = false, v0 = nothing, γ = nothing,
        breather_period = nothing)
    nt = length(t)
    nx = length(x)
    cf = Float64(c)
    Q = zeros(Float64, nt)
    P = zeros(Float64, nt)
    E = zeros(Float64, nt)
    xc = zeros(Float64, nt)
    widths = zeros(Float64, nt)
    peak_amp = zeros(Float64, nt)
    tail_frac = 0.0
    γf = γ === nothing ? 1.0 : Float64(γ)
    cutoff = 6.0 / γf

    for n in 1:nt
        U, V, W = Float64.(u[n]), Float64.(v[n]), Float64.(w[n])
        H = [0.5 * (cf * V[j]^2 + W[j]^2) + (1.0 - cos(U[j])) for j in 1:nx]
        Q[n] = _quad_integral(x, W; periodic) / (2π)
        P[n] = -cf * _quad_integral(x, V .* W; periodic)
        E[n] = _quad_integral(x, H; periodic)
        En = max(E[n], eps(Float64))
        xc[n] = _quad_integral(x, Float64.(x) .* H; periodic) / En
        dx_c = [Float64(x[j]) - xc[n] for j in 1:nx]
        widths[n] = sqrt(max(_quad_integral(x, (dx_c .^ 2) .* H; periodic) / En, 0.0))
        peak_amp[n] = maximum(abs, U)
        H_tail = [abs(dx_c[j]) > cutoff ? H[j] : 0.0 for j in 1:nx]
        tail_frac = max(tail_frac, _quad_integral(x, H_tail; periodic) / En)
    end
    ed = energy_oscillation_and_drift(t, E)
    v_num = _linear_fit(t, xc).slope
    v_drift = v0 === nothing ? NaN : abs(v_num - Float64(v0))
    periods = breather_period === nothing ? NaN :
              (Float64(t[end]) - Float64(t[1])) / Float64(breather_period)
    amp_ratio = isfinite(periods) && periods ≥ 1 && isapprox(periods, round(periods)) ?
                peak_amp[end] / max(peak_amp[1], eps(Float64)) : NaN
    return (;
        energy = ed,
        Q,
        max_dQ = maximum(abs, Q .- Q[1]),
        P,
        max_dP = maximum(abs, P .- P[1]),
        x_centroid = xc,
        v_num,
        velocity_drift = v_drift,
        lorentz_width = widths,
        width_drift = maximum(abs, widths .- widths[1]) / max(widths[1], eps(Float64)),
        tail_radiation_fraction = tail_frac,
        peak_amp,
        amp_decay_ratio = amp_ratio)
end

# ---- 4. LinearTransport physics diagnostics ----------------------------------

"""
    linear_transport_physics_diagnostics(t, x, u, ψ; c, periodic = false, u_exact = nothing)

Problem-specific physics diagnostics for doubled-field `LinearTransport` (`L = ψ(u_t + c u_x)`)
on the output grid. The drifts of the mass and of the `L²` norm come from the stored traces, in
[`transport_drift_diagnostics`](@ref).

- Positivity violation `min_u`, overshoot `max_overshoot`, and total variation ratio
  `tv_ratio = max_t TV(u(t)) / TV(u(0))`.
- Centroid speed error `speed_error` and variance broadening `broadening`. On a periodic
  grid the fitted centroid speed is compared with `c`. On an open grid the pulse need not
  stay inside the window, so the fitted speed is compared with the speed that the same fit
  gives on `u_exact` sampled at the same nodes, and `speed_error` is `NaN` without
  `u_exact`.
- Adjoint field leakage `max_adjoint_norm = max_{t,x} |ψ(t,x)|`.
- Inflow domain-of-dependence split (`inflow_err` on `x < a + c (t − t₀)`, `interior_err`
  on `x ≥ a + c (t − t₀)`) when `!periodic && u_exact !== nothing`.
"""
function linear_transport_physics_diagnostics(t::AbstractVector{<:Real},
        x::AbstractVector{<:Real}, u::AbstractVector{<:AbstractVector{<:Real}},
        ψ::AbstractVector{<:AbstractVector{<:Real}};
        c::Real, periodic::Bool = false, u_exact = nothing)
    nt = length(t)
    nx = length(x)
    cf = Float64(c)
    a = Float64(x[1])
    L = periodic ? Float64(x[end] - x[1] + (x[2] - x[1])) : Float64(x[end] - x[1])

    tv = zeros(Float64, nt)
    xc = zeros(Float64, nt)
    var = zeros(Float64, nt)
    min_u = Inf
    max_u = -Inf
    max_ψ = 0.0
    θ = periodic ? [2π * (Float64(xj) - a) / L for xj in x] : Float64[]

    # Squared-amplitude centroid and variance of one snapshot.
    function centroid_and_variance(U)
        ρ = U .^ 2
        m2 = max(_quad_integral(x, ρ; periodic), eps(Float64))
        if periodic
            cs = _quad_integral(x, ρ .* cos.(θ); periodic = true) / m2
            sn = _quad_integral(x, ρ .* sin.(θ); periodic = true) / m2
            xc_n = a + mod(atan(sn, cs), 2π) * L / (2π)
            dper = [mod(Float64(xj) - xc_n + 0.5 * L, L) - 0.5 * L for xj in x]
            return xc_n, _quad_integral(x, ρ .* (dper .^ 2); periodic = true) / m2
        else
            xc_n = _quad_integral(x, Float64.(x) .* ρ; periodic = false) / m2
            return xc_n,
            _quad_integral(x, ρ .* ((Float64.(x) .- xc_n) .^ 2); periodic = false) / m2
        end
    end

    for n in 1:nt
        U = Float64.(u[n])
        Ψ = Float64.(ψ[n])
        tv_n = sum(j -> abs(U[j + 1] - U[j]), 1:(nx - 1))
        periodic && (tv_n += abs(U[1] - U[end]))
        tv[n] = tv_n
        min_u = min(min_u, minimum(U))
        max_u = max(max_u, maximum(U))
        max_ψ = max(max_ψ, maximum(abs, Ψ))
        xc[n], var[n] = centroid_and_variance(U)
    end

    # Unwrap periodic centroid for speed fit.
    xc_unwrapped = if periodic
        ϕc = _unwrap_phase([2π * (xc[n] - a) / L for n in 1:nt])
        [a + ϕc[n] * L / (2π) for n in 1:nt]
    else
        xc
    end
    c_num = _linear_fit(t, xc_unwrapped).slope
    c_ref = if periodic
        cf
    elseif u_exact !== nothing
        xc_exact = [first(centroid_and_variance([Float64(u_exact(Float64(t[n]), Float64(xj)))
                                                 for xj in x])) for n in 1:nt]
        _linear_fit(t, xc_exact).slope
    else
        NaN
    end

    inflow_err = NaN
    interior_err = NaN
    if !periodic && u_exact !== nothing
        inflow_err = 0.0
        interior_err = 0.0
        for n in 1:nt
            tn = Float64(t[n])
            x_char = a + cf * (tn - Float64(t[1]))
            for j in 1:nx
                xj = Float64(x[j])
                err = abs(Float64(u[n][j]) - Float64(u_exact(tn, xj)))
                if xj < x_char
                    inflow_err = max(inflow_err, err)
                else
                    interior_err = max(interior_err, err)
                end
            end
        end
    end

    return (;
        min_u,
        max_overshoot = max_u - maximum(Float64, u[1]),
        tv_ratio = maximum(tv) / max(tv[1], eps(Float64)),
        c_num,
        speed_error = abs(c_num - c_ref),
        broadening = maximum(abs, var .- var[1]),
        max_adjoint_norm = max_ψ,
        inflow_err,
        interior_err)
end

"""
    transport_drift_diagnostics(traces, weights, nodes, t, u_exact)

The drifts of the mass `∫ u dx` and of the `L²` norm of a transport run, and the errors of its
initial projection, from the first component `u` of the traces that the run stored.

`weights` and `nodes` are the space rule of the method, on whose nodes the traces lie. A trace that
holds its physical points `x`, as on a co-moving and on a warped mesh, takes the nodes `x`, and one
that holds the Jacobian `J`, as on a warped mesh, takes the weights `weights .* J`. `t` holds the
initial time and then the time of each trace, and `u_exact(t, x)` is the first component of the
exact solution at the nodes `x`. With `m_n` the mass or the norm of trace `n`:

- `mass_rel_drift`, `l2_rel_drift`: `max_n |m_n − m_1| / |m_1|`. The first trace lies at `t₀ + h`.
- `mass_rel_drift_exact`, `l2_rel_drift_exact`: the same of the exact solution, at the time, the
  nodes and the weights of each trace. It is the error of the rule and, where the solution
  crosses the ends of the interval, the change of the integral itself.
- `mass_projection_error`, `l2_projection_error`: `|m_1 − m_0| / |m_0|`, with `m_0` the value of the
  exact initial data under the same rule at `nodes`. It also holds the change in the first step.

A run with no trace throws an `ArgumentError`.
"""
function transport_drift_diagnostics(traces, weights::AbstractVector{<:Real},
        nodes::AbstractVector{<:Real}, t::AbstractVector{<:Real}, u_exact)
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no drift"))
    trace_weights(trace) = hasproperty(trace, :J) ? weights .* trace.J : weights
    trace_nodes(trace) = hasproperty(trace, :x) ? trace.x : nodes
    mass(ω, u) = Float64(dot(ω, u))
    l2(ω, u) = sqrt(Float64(dot(ω, abs2.(u))))
    drift(m) = maximum(abs, m .- m[1]) / abs(m[1])

    ωs = trace_weights.(traces)
    us = [trace.u[eachindex(weights)] for trace in traces]
    us_exact = [u_exact(t[n + 1], trace_nodes(trace)) for (n, trace) in enumerate(traces)]
    u_initial = u_exact(t[1], nodes)
    projection_error(m) = abs(m(ωs[1], us[1]) - m(weights, u_initial)) /
                          abs(m(weights, u_initial))
    return (;
        mass_rel_drift = drift(mass.(ωs, us)),
        l2_rel_drift = drift(l2.(ωs, us)),
        mass_rel_drift_exact = drift(mass.(ωs, us_exact)),
        l2_rel_drift_exact = drift(l2.(ωs, us_exact)),
        mass_projection_error = projection_error(mass),
        l2_projection_error = projection_error(l2))
end

# ---- 5. LinearLayer physics diagnostics --------------------------------------

"""
    linear_layer_physics_diagnostics(t, x, u, v, w; V_fn, dV_fn, z_fn = nothing,
                                     ω_exact = nothing, periodic = false, u_exact = nothing)

Problem-specific physics diagnostics for spatially inhomogeneous Klein–Gordon
`u_tt − u_xx + V(x) u = 0` (`LinearLayer`):

- Energy oscillation/drift using the space-dependent potential `V_fn(x)`.
- Region-split error (`oscillatory_err` on `z < 0` vs. `evanescent_err` on `z ≥ 0`) when
  `z_fn !== nothing && u_exact !== nothing`.
- Standing-wave frequency error `rel_freq_error` from modal projection onto `u(t_0, x)`.
- Exact inhomogeneous momentum-force balance residual:
  `P(t_{n+1}) − P(t_n) + ∫_{t_n}^{t_{n+1}} [½ ∫ V'(x) u² dx + boundary_stress] dt = 0`.
"""
function linear_layer_physics_diagnostics(t::AbstractVector{<:Real},
        x::AbstractVector{<:Real}, u::AbstractVector{<:AbstractVector{<:Real}},
        v::AbstractVector{<:AbstractVector{<:Real}},
        w::AbstractVector{<:AbstractVector{<:Real}};
        V_fn, dV_fn, z_fn = nothing, ω_exact = nothing, periodic::Bool = false,
        u_exact = nothing)
    nt = length(t)
    nx = length(x)
    Vx = [Float64(V_fn(xj)) for xj in x]
    dVx = [Float64(dV_fn(xj)) for xj in x]

    E = zeros(Float64, nt)
    P = zeros(Float64, nt)
    F_mom = zeros(Float64, nt)
    for n in 1:nt
        U, V, W = Float64.(u[n]), Float64.(v[n]), Float64.(w[n])
        E[n] = 0.5 * _quad_integral(x, @. V^2 + W^2 + Vx * U^2; periodic)
        P[n] = -_quad_integral(x, V .* W; periodic)
        # dP/dt = -1/2 ∫ V'(x) u^2 dx - 1/2 [v^2 + w^2 - V u^2]_a^b.
        # On periodic domains the boundary term vanishes; on homogeneous Dirichlet u=v=0 it is -1/2[w^2]_a^b.
        bdry = periodic ? 0.0 :
               0.5 * ((V[end]^2 + W[end]^2 - Vx[end] * U[end]^2) -
                (V[1]^2 + W[1]^2 - Vx[1] * U[1]^2))
        F_mom[n] = 0.5 * _quad_integral(x, dVx .* (U .^ 2); periodic) + bdry
    end
    ed = energy_oscillation_and_drift(t, E)

    mom_balance_res = 0.0
    for n in 1:(nt - 1)
        dt = Float64(t[n + 1] - t[n])
        res = (P[n + 1] - P[n]) + 0.5 * dt * (F_mom[n] + F_mom[n + 1])
        mom_balance_res = max(mom_balance_res, abs(res))
    end

    # Standing-wave frequency via projection onto initial spatial shape.
    rel_freq_err = NaN
    ω_num = NaN
    if ω_exact !== nothing
        ωf = Float64(ω_exact)
        ϕ0 = Float64.(u[1])
        nrm = _quad_integral(x, ϕ0 .^ 2; periodic)
        if nrm > 1e-14
            au = [_quad_integral(x, Float64.(u[n]) .* ϕ0; periodic) / nrm for n in 1:nt]
            av = [_quad_integral(x, Float64.(v[n]) .* ϕ0; periodic) / nrm for n in 1:nt]
            ϕ = _unwrap_phase([atan(-av[n] / ωf, au[n]) for n in 1:nt])
            ω_num = _linear_fit(t, ϕ).slope
            rel_freq_err = abs(ω_num - ωf) / ωf
        end
    end

    osc_err = NaN
    evan_err = NaN
    if z_fn !== nothing && u_exact !== nothing
        osc_max = 0.0
        evan_max = 0.0
        has_osc = false
        has_evan = false
        for n in 1:nt
            tn = Float64(t[n])
            for j in 1:nx
                xj = Float64(x[j])
                err = abs(Float64(u[n][j]) - Float64(u_exact(tn, xj)))
                if z_fn(xj) < 0
                    has_osc = true
                    osc_max = max(osc_max, err)
                else
                    has_evan = true
                    evan_max = max(evan_max, err)
                end
            end
        end
        has_osc && (osc_err = osc_max)
        has_evan && (evan_err = evan_max)
    end

    return (;
        energy = ed,
        momentum_balance_residual = mom_balance_res,
        ω_num,
        rel_freq_err,
        oscillatory_err = osc_err,
        evanescent_err = evan_err)
end

# ---- 6. SeparableLagrangianPDEProblem (d-D VFTT) physics diagnostics ---------

"""
    vftt_momentum_and_energies(problem, ansatz, q, q̇)

Evaluate the `d`-dimensional spatial translation momentum `P ∈ ℝᵈ` (`P_ν = −∫ u_t ∂_ν u dx`),
the variational parameter inertia `T_inertia`, the energy `E_mod` of the package's
`vftt_lagrangian` (inertia included), and the physical PDE energy `E_phys = E_mod − T_inertia`
of a `VariationalFTTAnsatz` state `(q, q̇)` on the ansatz's tensor rule, through the package's
1D separable contractions (zero `N^d` grid, valid for arbitrary `d ≥ 1`).
"""
function vftt_momentum_and_energies(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz, q::AbstractVector{<:Real},
        q̇::AbstractVector{<:Real}) where {d, T}
    MSI = MultisymplecticIntegrators
    model = MSI.vftt_model(problem, ansatz)
    bs = 1 + 2d
    R = length(q) ÷ bs
    qf = Float64.(q)
    q̇f = Float64.(q̇)

    # Factors at the nodes, their `x` derivatives, and their time derivatives along `q̇`.
    Φ, Φx = MSI._vftt_nodes(model, qf, nothing)
    _, Φt = MSI._vftt_nodes(model, qf, q̇f)
    M = MSI._vftt_integrals(model, Φ, Φ)      # ∫ φ_r φ_s
    Gx = MSI._vftt_integrals(model, Φ, Φx)    # ∫ φ_r φ'_s
    Gt = MSI._vftt_integrals(model, Φt, Φ)    # ∫ φ̇_r φ_s
    Gtx = MSI._vftt_integrals(model, Φt, Φx)  # ∫ φ̇_r φ'_s
    axis_prod(r, s, skip1, skip2) = MSI._axis_product(M, r, s, skip1, skip2)

    # Spatial momentum P_ν = -∫ u_t ∂_ν u dx.
    P = zeros(Float64, d)
    for s in 1:R, r in 1:R

        cr, dc_r = qf[(r - 1) * bs + 1], q̇f[(r - 1) * bs + 1]
        cs = qf[(s - 1) * bs + 1]
        for ν in 1:d
            # Momentum P_ν = -∫ (dc_r Π φ + c_r Σ_α φ̇_α Π_{μ≠α} φ) (c_s φ'_ν Π_{μ≠ν} φ)
            term = dc_r * cs * Gx[r, s, ν] * axis_prod(r, s, ν, 0)
            term += cr * cs * Gtx[r, s, ν] * axis_prod(r, s, ν, 0)
            for α in 1:d
                α == ν && continue
                term += cr * cs * Gt[r, s, α] * Gx[r, s, ν] * axis_prod(r, s, α, ν)
            end
            P[ν] -= term
        end
    end

    # Variational parameter inertia ½ ε Σ_{r, j ≥ 2} q̇_{r,j}^2, as `vftt_lagrangian` adds it.
    T_inertia = 0.0
    for r in 1:R, j in 2:bs

        T_inertia += 0.5 * Float64(model.inertia) * q̇f[(r - 1) * bs + j]^2
    end

    E_mod = Float64(last(MSI.vftt_lagrangian(problem, ansatz, qf, q̇f)))
    return (; P, T_inertia, E_phys = E_mod - T_inertia, E_mod)
end

"""
    equilibrated_mass_audit(M)

Audit both raw `legendre_nondegeneracy(M)` and symmetrically diagonally equilibrated
`legendre_nondegeneracy(D⁻¹ M D⁻¹)` (`D_ii = √|M_ii|`) to provide quantitative data for
`KNOWN_ISSUES.md` K131.
"""
function equilibrated_mass_audit(M::AbstractMatrix{<:Real})
    Mf = Matrix{Float64}(M)
    raw = legendre_nondegeneracy(Mf)
    d = [sqrt(max(abs(Mf[i, i]), eps(Float64))) for i in axes(Mf, 1)]
    invd = 1.0 ./ d
    Meq = (invd .* Mf) .* transpose(invd)
    eq = legendre_nondegeneracy(Meq)
    return (; raw, equilibrated = eq)
end

"""
    separable_physics_diagnostics(problem, ansatz, result)

Compute `d`-dimensional physics and manifold-conditioning diagnostics for a
`VariationalFTTAnsatz` run (`result = integrate(problem, ansatz)`):

- Spatial momentum conservation `max_dP` across all `d` axes (zero `N^d` grid).
- Physical PDE energy oscillation/drift vs. modified (inertia-included) energy.
- Raw and diagonally equilibrated pullback mass-matrix conditioning (`K131`).
- For `d == 2`, exchange symmetry defect `max_exchange_defect` on a `24 × 24` evaluation
  grid.
"""
function separable_physics_diagnostics(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz, result) where {d, T}
    qs = result.q
    nsteps = size(qs, 2) - 1
    h = Float64(timestep(problem))
    t0 = Float64(first(timespan(problem)))
    t_mid = [t0 + (n - 0.5) * h for n in 1:nsteps]

    Ps = Matrix{Float64}(undef, nsteps, d)
    E_phys = zeros(Float64, nsteps)
    E_mod = zeros(Float64, nsteps)
    T_in = zeros(Float64, nsteps)
    raw_cond = zeros(Float64, nsteps)
    eq_cond = zeros(Float64, nsteps)

    for n in 1:nsteps
        q_n = Float64.(view(qs, :, n))
        q_np1 = Float64.(view(qs, :, n + 1))
        qm = 0.5 .* (q_n .+ q_np1)
        q̇m = (q_np1 .- q_n) ./ h
        st = vftt_momentum_and_energies(problem, ansatz, qm, q̇m)
        Ps[n, :] .= st.P
        E_phys[n] = st.E_phys
        E_mod[n] = st.E_mod
        T_in[n] = st.T_inertia
        M = MultisymplecticIntegrators.vftt_mass_matrix(problem, ansatz, qm)
        aud = equilibrated_mass_audit(M)
        raw_cond[n] = aud.raw.cond
        eq_cond[n] = aud.equilibrated.cond
    end
    max_dP = maximum(1:d) do μ
        maximum(abs, view(Ps, :, μ) .- Ps[1, μ])
    end

    exch_defect = NaN
    if d == 2
        sides = xspan(problem)
        if isapprox(sides[1][1], sides[2][1]) && isapprox(sides[1][2], sides[2][2])
            ng = 24
            gx = range(Float64(sides[1][1]), Float64(sides[1][2]); length = ng + 1)[1:ng]
            q_end = view(qs, :, size(qs, 2))
            U = [Float64(MultisymplecticIntegrators.vftt_field(problem, ansatz, q_end,
                     (gx[i], gx[j]))) for i in 1:ng, j in 1:ng]
            exch_defect = maximum(abs, U .- transpose(U))
        end
    end

    return (;
        energy_physical = energy_oscillation_and_drift(t_mid, E_phys),
        energy_modified = energy_oscillation_and_drift(t_mid, E_mod),
        max_inertia_fraction = maximum(T_in) / max(abs(E_mod[1]), eps(Float64)),
        P = Ps,
        max_dP,
        max_cond_raw = maximum(raw_cond),
        max_cond_equilibrated = maximum(eq_cond),
        max_exchange_defect = exch_defect)
end

"""
    warped_spline_diagnostics(problem, ansatz::WarpedSplineAnsatz, traces)

Separate physical PDE energy `E_phys` from mesh-inertia energy `E_mesh = ½ ε_α ‖ġ‖²`
(with `E_mod = E_phys + E_mesh`) across the traces of a `WarpedSplineAnsatz` run, and
record the minimum and maximum warp Jacobian `J(ξ)` together with the condition number
of the `J`-weighted spatial B-spline mass matrix.
"""
function warped_spline_diagnostics(problem::LagrangianPDEProblem,
        ansatz::WarpedSplineAnsatz, traces)
    ξ = MultisymplecticIntegrators.space_quadrature_nodes(ansatz)
    ω = MultisymplecticIntegrators.space_quadrature_weights(ansatz)
    xb = MultisymplecticIntegrators.space_basis(ansatz)
    nx = MultisymplecticIntegrators.nspace_functions(ansatz)
    nq = length(ξ)
    D = components(problem)
    params = problem.params
    has_x = params isa NamedTuple && (:x in keys(params))
    B = [Float64(SimpleSplines.evaluate(xb, j, ξ[r])) for r in 1:nq, j in 1:nx]

    nsteps = length(traces)
    t0 = Float64(timespan(problem)[1])
    h = Float64(timestep(problem))
    ts = [t0 + n * h for n in 1:nsteps]
    E_phys = zeros(Float64, nsteps)
    E_mesh = zeros(Float64, nsteps)
    E_mod = zeros(Float64, nsteps)
    min_J = Inf
    max_J = -Inf
    max_wcond = 0.0

    for (n, tr) in enumerate(traces)
        ep = 0.0
        for r in 1:nq
            pr = has_x ? merge(params, (; x = tr.x[r])) : params
            edens = if problem.density isa MultisymplecticIntegrators.LagrangianDensity
                sum(
                    d -> Float64(energy_density(problem.density,
                        tr.u[(d - 1) * nq + r], tr.v[(d - 1) * nq + r],
                        tr.w[(d - 1) * nq + r], pr)),
                    1:D)
            else
                u_t = ntuple(d -> tr.u[(d - 1) * nq + r], D)
                v_t = ntuple(d -> tr.v[(d - 1) * nq + r], D)
                w_t = ntuple(d -> tr.w[(d - 1) * nq + r], D)
                Float64(energy_density(problem.density, u_t, v_t, w_t, pr))
            end
            ep += Float64(ω[r]) * Float64(tr.J[r]) * edens
        end
        em = Float64(tr.mesh)
        E_phys[n] = ep
        E_mesh[n] = em
        E_mod[n] = ep + em
        min_J = min(min_J, Float64(minimum(tr.J)))
        max_J = max(max_J, Float64(maximum(tr.J)))
        Mw = B' * (B .* (Float64.(ω) .* Float64.(tr.J)))
        max_wcond = max(max_wcond, Float64(cond(Mw)))
    end

    max_mesh_frac = isempty(E_mod) ? NaN :
                    maximum(E_mesh) / max(abs(E_mod[1]), eps(Float64))
    return (;
        energy_physical = energy_oscillation_and_drift(ts, E_phys),
        energy_modified = energy_oscillation_and_drift(ts, E_mod),
        E_phys, E_mesh, E_mod,
        max_mesh_fraction = max_mesh_frac,
        min_J, max_J,
        max_weighted_mass_cond = max_wcond)
end

"""
    moving_atom_diagnostics(problem, ansatz::MovingAtomAnsatz, traces)

Evaluate the online overlap monitor (`atom_mass` via `legendre_nondegeneracy`) and
amplitude collapse indicator (`atom_amplitude`) across the midpoint traces of a
`MovingAtomAnsatz` run on `MethodOfLines`.
"""
function moving_atom_diagnostics(problem::LagrangianPDEProblem,
        ansatz::MovingAtomAnsatz, traces)
    nsteps = length(traces)
    conds = zeros(Float64, nsteps)
    smins = zeros(Float64, nsteps)
    amps = zeros(Float64, nsteps)
    for (n, tr) in enumerate(traces)
        M_eq = MultisymplecticIntegrators.atom_mass(ansatz, problem, tr.θ)
        nd = MultisymplecticIntegrators.legendre_nondegeneracy(M_eq)
        conds[n] = Float64(nd.cond)
        smins[n] = Float64(nd.smin)
        amps[n] = Float64(MultisymplecticIntegrators.atom_amplitude(ansatz, tr.θ))
    end
    return (;
        max_cond_atom_mass = isempty(conds) ? NaN : maximum(conds),
        min_smin_atom_mass = isempty(smins) ? NaN : minimum(smins),
        min_atom_amplitude = isempty(amps) ? NaN : minimum(amps),
        cond_series = conds,
        amp_series = amps)
end

"""
    zoom_physics_diagnostics(problem, ansatz::ZoomComposedAnsatz, result)

Compute physical vs. modified energy (separating warp inertia `½ ε ∑_{j ≤ 2d} q̇_j²`),
raw and equilibrated `zoom_mass_matrix` conditioning, and online normal-manifold residual
summaries (`result.R_perp`) for a 1+1D or 2+1D `ZoomComposedAnsatz` run.
"""
function zoom_physics_diagnostics(problem::SeparableLagrangianPDEProblem{d},
        ansatz::ZoomComposedAnsatz, result) where {d}
    ts = Float64.(result.times)
    qs = result.q
    nsteps = length(ts) - 1
    h = Float64(timestep(problem))
    t0 = ts[1]
    t_mid = [t0 + (n - 0.5) * h for n in 1:nsteps]
    ε = Float64(ansatz.inertia)

    E_phys = zeros(Float64, nsteps)
    E_mod = zeros(Float64, nsteps)
    T_in = zeros(Float64, nsteps)
    raw_cond = zeros(Float64, nsteps)
    eq_cond = zeros(Float64, nsteps)

    for n in 1:nsteps
        q_n = Float64.(view(qs, :, n))
        q_np1 = Float64.(view(qs, :, n + 1))
        qm = 0.5 .* (q_n .+ q_np1)
        q̇m = (q_np1 .- q_n) ./ h
        _, Em = MultisymplecticIntegrators.zoom_lagrangian(problem, ansatz, qm, q̇m)
        Tin = 0.5 * ε * sum(j -> q̇m[j]^2, 1:(2d))
        E_mod[n] = Float64(Em)
        T_in[n] = Tin
        E_phys[n] = Float64(Em) - Tin
        M = MultisymplecticIntegrators.zoom_mass_matrix(problem, ansatz, qm)
        aud = equilibrated_mass_audit(M)
        raw_cond[n] = aud.raw.cond
        eq_cond[n] = aud.equilibrated.cond
    end

    rp = Float64.(result.R_perp)
    finite_rp = filter(isfinite, rp)
    return (;
        energy_physical = energy_oscillation_and_drift(t_mid, E_phys),
        energy_modified = energy_oscillation_and_drift(t_mid, E_mod),
        E_phys, E_mod, T_in,
        max_inertia_fraction = isempty(E_mod) ? NaN :
                               maximum(T_in) / max(abs(E_mod[1]), eps(Float64)),
        max_cond_raw = isempty(raw_cond) ? NaN : maximum(raw_cond),
        max_cond_equilibrated = isempty(eq_cond) ? NaN : maximum(eq_cond),
        R_perp = rp,
        init_R_perp = isempty(rp) ? NaN : rp[1],
        max_R_perp = isempty(finite_rp) ? NaN : maximum(finite_rp),
        final_R_perp = isempty(rp) ? NaN : rp[end])
end

# ---- 7. Canonical step-map extractors & time-reversibility -------------------

"""
    slab_step_map(problem, method::SpaceTimeGalerkin;
                  solver_keywords = (f_abstol = 1e-13, f_reltol = 0.0))

Extract the canonical one-step map `(q_n, p_n) -> (q_{n+1}, p_{n+1})` and initial canonical
state `(q0, p0)` for a `SpaceTimeGalerkin` method with `CoefficientRestriction()` on
`TensorBSplineAnsatz`, `CoMovingSplineAnsatz`, `SpatialELMAnsatz`, or `WarpedSplineAnsatz`,
ready for `symplecticity_defect` and `time_reversibility_defect`. A step is accepted where
the solver returns `SUCCESS` and the cache records the step as converged by the package's
residual rule.

Every call of the map takes its step from the first time step of the problem, so the map is
the one-step map of an autonomous problem; for a time-dependent forcing it repeats the first
step's forcing. All registered cases are unforced. The same holds for `mol_step_map`.
"""
function slab_step_map(problem::LagrangianPDEProblem{T},
        method::SpaceTimeGalerkin{
            <:Union{TensorBSplineAnsatz, CoMovingSplineAnsatz, SpatialELMAnsatz,
                WarpedSplineAnsatz},
            CoefficientRestriction};
        solver_keywords = (f_abstol = 1e-13, f_reltol = 0.0)) where {T}
    int = GeometricIntegrator(problem, method; solver_keywords...)
    c = cache(int)
    reset!(c)
    sol = GeometricSolution(problem)
    solstep = solutionstep(int, sol[0])
    # Populate the canonical initial state `(q0, p0)` from step 0.
    MultisymplecticIntegrators.slab_bottom!(c, c.coupling, problem, ansatz(method), solstep)

    if ansatz(method) isa Union{TensorBSplineAnsatz, SpatialELMAnsatz}
        q0 = Float64.(vec(copy(c.coupling.bottom)))
        p0 = Float64.(vec(copy(c.coupling.flux)))
        sz = size(c.coupling.bottom)
        function step_bspline(q::AbstractVector{Float64}, p::AbstractVector{Float64})
            reset!(c)
            c.steps = 1
            c.ansatz.top .= reshape(q, sz)
            c.coupling.bottom .= reshape(q, sz)
            c.coupling.flux .= reshape(p, sz)
            reset!(solstep, timesteps(sol)[1])
            status = integrate!(solstep, int)
            status.code == GeometricSolvers.SUCCESS && last(c.converged) ||
                error("slab_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
            return Float64.(vec(copy(c.ansatz.top))), Float64.(vec(copy(c.coupling.flux)))
        end
        return step_bspline, q0, p0
    elseif ansatz(method) isa CoMovingSplineAnsatz
        # CoMovingSplineAnsatz: canonical variables are `(vec(c), s)` and `(vec(p_c), p_s)`.
        q0 = Float64.(vcat(vec(copy(c.coupling.bottom_c)), c.coupling.bottom_s[1]))
        p0 = Float64.(vcat(vec(copy(c.coupling.flux_c)), c.coupling.flux_s[1]))
        sz = size(c.coupling.bottom_c)
        nc = length(c.coupling.bottom_c)
        function step_comoving(q::AbstractVector{Float64}, p::AbstractVector{Float64})
            reset!(c)
            c.steps = 1
            c.ansatz.top_c .= reshape(view(q, 1:nc), sz)
            c.ansatz.top_s[1] = q[nc + 1]
            c.coupling.bottom_c .= reshape(view(q, 1:nc), sz)
            c.coupling.bottom_s[1] = q[nc + 1]
            c.coupling.flux_c .= reshape(view(p, 1:nc), sz)
            c.coupling.flux_s[1] = p[nc + 1]
            reset!(solstep, timesteps(sol)[1])
            status = integrate!(solstep, int)
            status.code == GeometricSolvers.SUCCESS && last(c.converged) ||
                error("slab_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
            q1 = Float64.(vcat(vec(copy(c.ansatz.top_c)), c.ansatz.top_s[1]))
            p1 = Float64.(vcat(vec(copy(c.coupling.flux_c)), c.coupling.flux_s[1]))
            return q1, p1
        end
        return step_comoving, q0, p0
    else
        # WarpedSplineAnsatz: canonical variables are `(vec(c), g)` and `(vec(p_c), p_g)`.
        q0 = Float64.(vcat(vec(copy(c.coupling.bottom_c)), copy(c.coupling.bottom_g)))
        p0 = Float64.(vcat(vec(copy(c.coupling.flux_c)), copy(c.coupling.flux_g)))
        sz_w = size(c.coupling.bottom_c)
        nc_w = length(c.coupling.bottom_c)
        function step_warped(q::AbstractVector{Float64}, p::AbstractVector{Float64})
            reset!(c)
            c.steps = 1
            c.ansatz.top_c .= reshape(view(q, 1:nc_w), sz_w)
            c.ansatz.top_g[:, 1] .= view(q, (nc_w + 1):length(q))
            c.ansatz.top_g[:, 2] .= view(q, (nc_w + 1):length(q))
            c.coupling.bottom_c .= reshape(view(q, 1:nc_w), sz_w)
            c.coupling.bottom_g .= view(q, (nc_w + 1):length(q))
            c.coupling.flux_c .= reshape(view(p, 1:nc_w), sz_w)
            c.coupling.flux_g .= view(p, (nc_w + 1):length(p))
            reset!(solstep, timesteps(sol)[1])
            status = integrate!(solstep, int)
            status.code == GeometricSolvers.SUCCESS && last(c.converged) ||
                error("slab_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
            q1 = Float64.(vcat(vec(copy(c.ansatz.top_c)),
                copy(view(c.ansatz.top_g, :, 1))))
            p1 = Float64.(vcat(vec(copy(c.coupling.flux_c)), copy(c.coupling.flux_g)))
            return q1, p1
        end
        return step_warped, q0, p0
    end
end

"""
    mol_step_map(problem, method::MethodOfLines;
                 solver_keywords = (f_abstol = 1e-13, f_reltol = 0.0))

Extract the canonical one-step map `(θ_n, p_n) -> (θ_{n+1}, p_{n+1})` and initial state
`(θ0, p0)` for a `MethodOfLines` integrator. Like `slab_step_map`, the map is the one-step
map of an autonomous problem.
"""
function mol_step_map(problem::LagrangianPDEProblem{T}, method::MethodOfLines;
        solver_keywords = (f_abstol = 1e-13, f_reltol = 0.0)) where {T}
    int = GeometricIntegrator(problem, method; solver_keywords...)
    c = cache(int)
    reset!(c)
    sol = GeometricSolution(problem)
    solstep = solutionstep(int, sol[0])
    q0 = Float64.(copy(c.θ0))
    p0 = Float64.(copy(c.p0))

    function step_mol(q::AbstractVector{Float64}, p::AbstractVector{Float64})
        reset!(c)
        c.steps = 1
        c.θ .= q
        c.previous .= q
        c.p .= p
        reset!(solstep, timesteps(sol)[1])
        status = integrate!(solstep, int)
        status.code == GeometricSolvers.SUCCESS ||
            error("mol_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
        return Float64.(copy(c.θ)), Float64.(copy(c.p))
    end
    return step_mol, q0, p0
end

"""
    vftt_step_map(problem, ansatz::VariationalFTTAnsatz; options = nothing)

Extract the canonical one-step map `(q_n, p_n) -> (q_{n+1}, p_{n+1})` and initial state
`(q0, p0)` for `VariationalFTTAnsatz`. When `options === nothing`, uses the package's
default `RunningError`-bounded `vftt_step!`; pass explicit `GeometricSolvers.Options` to
audit fixed tight tolerances against the default round-off bound.
"""
function vftt_step_map(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz; options = nothing) where {d, T}
    model = MultisymplecticIntegrators.vftt_model(problem, ansatz)
    h = timestep(problem)
    n = length(ansatz.q₀)
    stepper = MultisymplecticIntegrators.vftt_stepper(model, h, n)
    q0 = Float64.(ansatz.q₀)
    p0_T = ForwardDiff.gradient(
        q̇ -> first(MultisymplecticIntegrators.vftt_lagrangian(
            problem, ansatz, T.(ansatz.q₀), q̇)),
        T.(ansatz.q̇₀))
    p0 = Float64.(p0_T)

    function step_vftt(q::AbstractVector{Float64}, p::AbstractVector{Float64})
        qT = T.(q)
        pT = T.(p)
        M = MultisymplecticIntegrators.vftt_mass_matrix(problem, ansatz, qT)
        guess = qT .+ h .* (M \ pT)
        if options === nothing
            q1, p1, res, ok, _ = MultisymplecticIntegrators.vftt_step!(stepper, qT, pT,
                guess)
            ok || error("vftt_step_map did not converge (residual = $res)")
            return Float64.(q1), Float64.(p1)
        else
            copyto!(view(stepper.x, 1:n), qT)
            copyto!(view(stepper.x, (n + 1):(2n)), guess)
            x̂, status = GeometricSolvers.solve(stepper.problem, stepper.x, stepper.method,
                nothing; b = pT, options = options)
            status.code == GeometricSolvers.SUCCESS ||
                error("vftt_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
            p1 = Vector{T}(undef, n)
            q1 = view(x̂, (n + 1):(2n))
            sr = stepper.step_res
            f_top = MultisymplecticIntegrators._VFTTTopAction(
                sr.model, sr.h, view(x̂, 1:n), sr.scratch1, sr.q_mid1, sr.q̇_mid1)
            ForwardDiff.gradient!(p1, f_top, q1, sr.gcfg, Val(false))
            return Float64.(q1), Float64.(p1)
        end
    end
    return step_vftt, q0, p0
end

"""
    zoom_step_map(problem, ansatz::ZoomComposedAnsatz; options = nothing)

Extract the canonical one-step map `(q_n, p_n) -> (q_{n+1}, p_{n+1})` and initial state
`(q0, p0)` for `ZoomComposedAnsatz`. Uses the package's default `RunningError`-bounded
`vftt_step!` when `options === nothing`, or explicit `GeometricSolvers.Options` to audit
tight fixed tolerances.
"""
function zoom_step_map(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::ZoomComposedAnsatz; options = nothing) where {d, T}
    model = MultisymplecticIntegrators.vftt_model(problem, ansatz)
    h = timestep(problem)
    n = length(ansatz.q₀)
    stepper = MultisymplecticIntegrators.vftt_stepper(model, h, n)
    q0 = Float64.(ansatz.q₀)
    p0_T = ForwardDiff.gradient(
        q̇ -> first(MultisymplecticIntegrators.zoom_lagrangian(
            problem, ansatz, T.(ansatz.q₀), q̇)),
        T.(ansatz.q̇₀))
    p0 = Float64.(p0_T)

    function step_zoom(q::AbstractVector{Float64}, p::AbstractVector{Float64})
        qT = T.(q)
        pT = T.(p)
        M = MultisymplecticIntegrators.zoom_mass_matrix(problem, ansatz, qT)
        guess = qT .+ h .* (M \ pT)
        if options === nothing
            q1, p1, res, ok, _ = MultisymplecticIntegrators.vftt_step!(stepper, qT, pT,
                guess)
            ok || error("zoom_step_map did not converge (residual = $res)")
            return Float64.(q1), Float64.(p1)
        else
            copyto!(view(stepper.x, 1:n), qT)
            copyto!(view(stepper.x, (n + 1):(2n)), guess)
            x̂, status = GeometricSolvers.solve(stepper.problem, stepper.x, stepper.method,
                nothing; b = pT, options = options)
            status.code == GeometricSolvers.SUCCESS ||
                error("zoom_step_map did not converge: $(status.code) (fnorm=$(status.fnorm))")
            p1 = Vector{T}(undef, n)
            q1 = view(x̂, (n + 1):(2n))
            sr = stepper.step_res
            f_top = MultisymplecticIntegrators._VFTTTopAction(
                sr.model, sr.h, view(x̂, 1:n), sr.scratch1, sr.q_mid1, sr.q̇_mid1)
            ForwardDiff.gradient!(p1, f_top, q1, sr.gcfg, Val(false))
            return Float64.(q1), Float64.(p1)
        end
    end
    return step_zoom, q0, p0
end

"""
    time_reversibility_defect(step_map, q0, p0; nsteps = 10)

Integrate forward `nsteps` steps with `step_map`, apply the canonical momentum reversal
`(q, p) -> (q, −p)`, integrate `nsteps` steps, reverse momentum again, and return
`max(‖q_back − q0‖_∞, ‖p_back − p0‖_∞)`. Valid for time-reversible Lagrangians even in
velocities (`Wave`, `VectorWave`, `PeriodicVectorWave`, `SineGordon`, `LinearLayer`,
`SeparableLagrangianPDEProblem`).
"""
function time_reversibility_defect(step_map, q0::AbstractVector{<:Real},
        p0::AbstractVector{<:Real}; nsteps::Integer = 10)
    q = Float64.(copy(q0))
    p = Float64.(copy(p0))
    for _ in 1:nsteps
        q, p = step_map(q, p)
    end
    p = -p
    for _ in 1:nsteps
        q, p = step_map(q, p)
    end
    p = -p
    return max(maximum(abs, q .- Float64.(q0)), maximum(abs, p .- Float64.(p0)))
end

# ---- 8. Non-symplectic RK4 control on the identical nonlinear manifold -------

"""
    rk4_manifold_integrate(lagrangian, q0, q̇0, tspan, dt) -> (; t, q, q̇, E)

Integrate the continuous Euler–Lagrange ODE of a reduced manifold Lagrangian `L(q, q̇)`
using classical non-symplectic 4th-order Runge–Kutta:

    M(q) q̈ = ∂L/∂q − (∂²L / ∂q ∂q̇) q̇,

where all derivatives are evaluated with `ForwardDiff`. Serves as a non-symplectic control
on the same reduced Lagrangian as a variational run: the energy `E = p q̇ − L` it returns is
that Lagrangian's energy at the state `(q, q̇)` of each step, which a comparison sets against
the variational run's energy of the same Lagrangian at its midpoint states. `tspan` must be
a whole number of steps `dt`.
"""
function rk4_manifold_integrate(lagrangian, q0::AbstractVector{<:Real},
        q̇0::AbstractVector{<:Real}, tspan::Tuple{Real, Real}, dt::Real)
    n = length(q0)
    length(q̇0) == n || throw(DimensionMismatch("q0 and q̇0 must share length"))
    t0, t1 = Float64(tspan[1]), Float64(tspan[2])
    h = Float64(dt)
    nsteps = round(Int, (t1 - t0) / h)
    nsteps ≥ 0 && isapprox(t0 + nsteps * h, t1; atol = 1e-12 * max(1.0, abs(t1 - t0))) ||
        throw(ArgumentError("tspan $tspan is not a whole number of steps dt = $dt"))

    function rhs(q::Vector{Float64}, q̇::Vector{Float64})
        ∂L_∂q = ForwardDiff.gradient(x -> lagrangian(x, q̇), q)
        M = ForwardDiff.hessian(v -> lagrangian(q, v), q̇)
        # ∂(∂L/∂q̇)/∂q * q̇ via directional Jacobian-vector product
        C_q̇ = ForwardDiff.jacobian(
            x -> ForwardDiff.gradient(v -> lagrangian(x, v), q̇), q) * q̇
        q̈ = M \ (∂L_∂q .- C_q̇)
        return q̇, q̈
    end

    function energy_of(q::Vector{Float64}, q̇::Vector{Float64})
        p = ForwardDiff.gradient(v -> lagrangian(q, v), q̇)
        return dot(p, q̇) - lagrangian(q, q̇)
    end

    q = Float64.(copy(q0))
    q̇ = Float64.(copy(q̇0))
    ts = Float64[t0]
    qs = Vector{Float64}[copy(q)]
    q̇s = Vector{Float64}[copy(q̇)]
    Es = Float64[energy_of(q, q̇)]

    for step in 1:nsteps
        k1q, k1v = rhs(q, q̇)
        k2q, k2v = rhs(q .+ 0.5 .* h .* k1q, q̇ .+ 0.5 .* h .* k1v)
        k3q, k3v = rhs(q .+ 0.5 .* h .* k2q, q̇ .+ 0.5 .* h .* k2v)
        k4q, k4v = rhs(q .+ h .* k3q, q̇ .+ h .* k3v)
        @. q += (h / 6.0) * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        @. q̇ += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        push!(ts, t0 + step * h)
        push!(qs, copy(q))
        push!(q̇s, copy(q̇))
        push!(Es, energy_of(q, q̇))
    end
    return (; t = ts, q = qs, q̇ = q̇s, E = Es)
end

# ---- 9. Self-check suite with explicit failing negative controls -------------

"""
    selfcheck_physics_diagnostics()

Check, against exact solutions and negative controls that must fail:

1. the exact Hirota kink–antikink and breather formulas, as solutions of the PDE;
2. `energy_oscillation_and_drift` on a series with and without a linear drift;
3. `linear_layer_physics_diagnostics` (frequency error and momentum balance) on the exact
   Airy standing wave;
4. `slab_step_map` with `symplecticity_defect` and `time_reversibility_defect`;
5. `rk4_manifold_integrate`, whose energy drifts on an anharmonic oscillator at a large step;
6. `vftt_momentum_and_energies` against 2D grid quadrature, and `vftt_step_map`;
7. `slab_step_map` on `SpatialELMAnsatz` with `symplecticity_defect` and
   `time_reversibility_defect`;
8. `slab_step_map` on `WarpedSplineAnsatz` with `symplecticity_defect` and
   `time_reversibility_defect`;
9. `mol_step_map` on `MovingAtomAnsatz(:breather)` with `symplecticity_defect` and
   `time_reversibility_defect`;
10. `zoom_step_map` on `ZoomComposedAnsatz` with `symplecticity_defect`,
    `time_reversibility_defect`, and `zoom_physics_diagnostics` inertia separation;
11. `transport_drift_diagnostics` on traces with known drifts and projection errors.

The bounds and their sources (measured values on Julia 1.13.5):

- `1e-13` and `rtol = 1e-13` on the closed-form solutions: ForwardDiff derivatives are exact,
  so only the round-off of `O(1)` terms remains (measured ≤ `1.6e-15`).
- `abs(drift_slope) < 1e-5` and `> 9e-3`: the fit of a `1e-4` oscillation on `[0, 10]`
  leaks a slope of order `1e-4 / 10` at most (measured `2.6e-6`); the drifting series has
  the slope `1e-2` (measured `9.997e-3`).
- `rel_freq_err < 1e-12`: the projection onto the exact standing wave recovers its phase to
  round-off (measured `0`). `momentum_balance_residual < 1e-4`: the trapezoidal rules in `x`
  and `t` at `Δx = 0.01`, `Δt = 0.02` (measured `1.3e-6`); dropping `V'` gives `4.7e-3`.
- `symplecticity_defect < 1e-10`, `time_reversibility_defect < 1e-11`: round-off of the
  solve at `f_abstol = 1e-13` and of the finite differences (measured `6.8e-13`, `4.7e-16`);
  the damped map gives `5.0e-2` and `4.3e-2`, above the `1e-2` bound.
- `abs(drift_slope) > 1e-4` for RK4: the measured slope is `1.6e-3`.
- `rtol = 1e-12` for VFTT `P` and `E_phys`: one tensor rule in two contraction orders.
  The VFTT step map's `symplecticity_defect < 1e-9` is the finite-difference error at
  `eps_fd = 1e-4` (measured `6.8e-11`); its reversibility `< 1e-11` is round-off (measured
  `8.2e-16`).
- `SpatialELMAnsatz` `slab_step_map` (`symplecticity_defect < 1e-10`,
  `time_reversibility_defect < 1e-11`): empirical bounds. The `Wave` slab is linear, so its
  solve ends at round-off (both defects are the same at `f_abstol` from `1e-10` to `1e-13`),
  and the symplecticity defect is the round-off of the finite differences, which grows as
  `1 / eps_fd`. With a unit round-off in each evaluation of the map, that round-off bounds
  the defect by `(‖DPhi‖₁ + ‖DPhi‖∞) · 2d · (3/2) eps max|z₁| / eps_fd = 3.0e-10` at the
  default `eps_fd = eps^(1/5)` (both norms `24.2`, `2d = 20`), looser than `1e-10`
  (measured `8.6e-12`). The reversibility defect (measured `2.3e-14`) equals a unit round-off
  per step carried through the 4 + 4 steps, `2.3e-14`, so a step's error is not below a unit
  round-off, and no bound on it is derived here. The damped map gives `5.0e-2` and
  `1.4e-1`, above the pass bounds.
- `WarpedSplineAnsatz` `slab_step_map` (`symplecticity_defect < 1e-10` at `eps_fd = 4e-4`,
  `time_reversibility_defect < 1e-11`): measured `1.3e-11` and `1.4e-15`; the damped map
  gives `5.0e-2` and `1.6e-2`, above `1e-2`.
- `MovingAtomAnsatz(:breather)` `mol_step_map` (`symplecticity_defect < 1e-8` at
  `eps_fd = 1e-4`, `time_reversibility_defect < 1e-11`): measured `6.3e-11` and `2.0e-14`;
  the damped map gives `5.0e-2` and `8.2`, above `1e-2`.
- `ZoomComposedAnsatz` `zoom_step_map` (`symplecticity_defect < 1e-8` at `eps_fd = 1e-4`,
  `time_reversibility_defect < 1e-11`, `max_inertia_fraction > 1e-6`): measured `1.2e-11`,
  `6.0e-16`, and `9.3e-3`; the damped map gives `5.0e-2` and `3.0e-2`, above `1e-2`.
- `atol = 1e-14` for `transport_drift_diagnostics`: 45 `eps(1.0)`, for differences of sums of
  three terms of order 1. A drift relative to the exact initial data gives `2.0e-2` for equal
  traces, and equal weights give `0.1` in place of `0.05` for the changed node.

The Wave, VectorWave and SineGordon diagnostics and `linear_transport_physics_diagnostics` are not
checked here; the benchmark archives their values on each case's exact solution as `<key>_exact`
beside the values of the run.
"""
function selfcheck_physics_diagnostics()
    @testset "Physics diagnostics & negative controls" begin
        # 1. Exact Hirota kink–antikink & standing breather satisfy c u_tt - u_xx + sin(u) = 0
        for (c_val, v_val) in ((1.0, 0.4), (4.0, 0.25))
            t_test, x_test = 0.7, -0.35
            u_h(τ, ξ) = hirota_kink_antikink(τ, ξ; c = c_val, velocity = v_val).u
            utt = ForwardDiff.derivative(
                τ -> ForwardDiff.derivative(s -> u_h(s, x_test), τ),
                t_test)
            uxx = ForwardDiff.derivative(
                ξ -> ForwardDiff.derivative(y -> u_h(t_test, y), ξ),
                x_test)
            @test abs(c_val * utt - uxx + sin(u_h(t_test, x_test))) < 1e-13
            st = hirota_kink_antikink(t_test, x_test; c = c_val, velocity = v_val)
            @test isapprox(st.v, ForwardDiff.derivative(τ -> u_h(τ, x_test), t_test);
                rtol = 1e-13)
            @test isapprox(st.w, ForwardDiff.derivative(ξ -> u_h(t_test, ξ), x_test);
                rtol = 1e-13)
            # Negative control: wrong sign in PDE must fail by O(1)
            @test abs(c_val * utt + uxx + sin(u_h(t_test, x_test))) > 0.1
        end
        for (c_val, ω_val) in ((1.0, 0.6), (4.0, 0.3))
            t_test, x_test = 1.1, 0.4
            u_b(τ, ξ) = sine_gordon_breather(τ, ξ; c = c_val, ω = ω_val).u
            utt = ForwardDiff.derivative(
                τ -> ForwardDiff.derivative(s -> u_b(s, x_test), τ),
                t_test)
            uxx = ForwardDiff.derivative(
                ξ -> ForwardDiff.derivative(y -> u_b(t_test, y), ξ),
                x_test)
            @test abs(c_val * utt - uxx + sin(u_b(t_test, x_test))) < 1e-13
            st = sine_gordon_breather(t_test, x_test; c = c_val, ω = ω_val)
            @test isapprox(st.v, ForwardDiff.derivative(τ -> u_b(τ, x_test), t_test);
                rtol = 1e-13)
            @test isapprox(st.w, ForwardDiff.derivative(ξ -> u_b(t_test, ξ), x_test);
                rtol = 1e-13)
        end

        # 2. Energy oscillation vs. linear drift negative control
        ts = collect(0.0:0.1:10.0)
        E_osc = [1.0 + 1e-4 * sin(3.0 * t) for t in ts]
        E_drift = [1.0 + 1e-4 * sin(3.0 * t) + 1e-2 * t for t in ts]
        ed_osc = energy_oscillation_and_drift(ts, E_osc)
        ed_drift = energy_oscillation_and_drift(ts, E_drift)
        @test abs(ed_osc.drift_slope) < 1e-5
        @test ed_drift.drift_slope > 9e-3

        # 3. LinearLayer exact Airy inhomogeneous momentum-force balance
        ll = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.02, xstep = 0.01)
        x_ll = collect(xgrid(ll))
        t_ll = collect(0.0:0.02:1.0)
        p_ll = ll.params
        u_ll = [[LinearLayer.solution_u(tn, xj, p_ll) for xj in x_ll] for tn in t_ll]
        v_ll = [[LinearLayer.solution_v(tn, xj, p_ll) for xj in x_ll] for tn in t_ll]
        w_ll = [[LinearLayer.solution_w(tn, xj, p_ll) for xj in x_ll] for tn in t_ll]
        V_ll(xj) = p_ll.ω^2 + p_ll.a^2 * (p_ll.z2 + p_ll.a * xj)
        dV_ll(_) = p_ll.a^3
        diag_ll = linear_layer_physics_diagnostics(t_ll, x_ll, u_ll, v_ll, w_ll;
            V_fn = V_ll, dV_fn = dV_ll, ω_exact = p_ll.ω)
        @test diag_ll.rel_freq_err < 1e-12
        @test diag_ll.momentum_balance_residual < 1e-4
        # Negative control: dropping V'(x) breaks the inhomogeneous momentum balance
        diag_ll_bad = linear_layer_physics_diagnostics(t_ll, x_ll, u_ll, v_ll, w_ll;
            V_fn = V_ll, dV_fn = _ -> 0.0, ω_exact = p_ll.ω)
        @test diag_ll_bad.momentum_balance_residual > 5 * diag_ll.momentum_balance_residual

        # 4. Canonical slab step-map extractor passes symplecticity & reversibility;
        #    perturbed non-symplectic map fails both.
        wp = Wave.problem(timespan = (0.0, 0.2), timestep = 0.05, xstep = 0.05)
        ans = TensorBSplineAnsatz(degree = 1, ncells = (1, 6), xspan = (0.0, 1.0),
            x_boundary = SimpleSplines.Dirichlet(), n = 2)
        meth = SpaceTimeGalerkin(ans, CoefficientRestriction())
        step_fn, q0, p0 = slab_step_map(wp, meth)
        @test symplecticity_defect(step_fn, q0, p0).defect < 1e-10
        @test time_reversibility_defect(step_fn, q0, p0; nsteps = 4) < 1e-11
        # Negative control: damped map breaks symplecticity and time-reversibility
        bad_step(q, p) = begin
            q1, p1 = step_fn(q, p)
            q1, 0.95 .* p1
        end
        @test symplecticity_defect(bad_step, q0, p0).defect > 1e-2
        @test time_reversibility_defect(bad_step, q0, p0; nsteps = 4) > 1e-2

        # 5. Non-symplectic RK4 control on a nonlinear harmonic oscillator loses energy at large h
        L_anh(q, q̇) = 0.5 * q̇[1]^2 - 0.5 * q[1]^2 - 0.25 * q[1]^4
        rk_res = rk4_manifold_integrate(L_anh, [1.2], [0.0], (0.0, 42.0), 0.35)
        rk_ed = energy_oscillation_and_drift(rk_res.t, rk_res.E)
        @test abs(rk_ed.drift_slope) > 1e-4

        # 6. Exact 1D separable contractions for VFTT momentum & energy match 2D grid quadrature
        sp2 = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
            timespan = (0.0, 0.04), timestep = 0.02, c = 0.6, m = 0.5, β = 1.2)
        q2 = [0.7, 0.35, 0.45, 0.22, 0.25, -0.5, 0.72, 0.65, 0.24, 0.20]
        q̇2 = [0.15, 0.3, -0.2, 0.05, -0.04, -0.1, -0.25, 0.18, -0.03, 0.06]
        vftt2 = VariationalFTTAnsatz(q2, q̇2; nq = 20, inertia = 1e-3)
        st2 = vftt_momentum_and_energies(sp2, vftt2, q2, q̇2)
        # Direct 2D tensor grid cross-check of P = -∫ u_t ∇u dx dy and of the physical energy
        # E = ∫ ½u_t² + ½c²|∇u|² + ½m²u² + ¼βu⁴ on the same 20 × 20 rectangle rule as the
        # ansatz: the two sides differ only in the order of the contractions, so they agree
        # to round-off, and the tolerances below are round-off of O(1) sums of 400 terms.
        nq2 = 20
        xs2 = [(i - 1) / nq2 for i in 1:nq2]
        wt2 = (1.0 / nq2)^2
        Px_grid = 0.0
        Py_grid = 0.0
        E_grid = 0.0
        for xi in xs2, yj in xs2

            u = MultisymplecticIntegrators.vftt_field(sp2, vftt2, q2, (xi, yj))
            ut = ForwardDiff.derivative(
                τ -> MultisymplecticIntegrators.vftt_field(sp2, vftt2, q2 .+ τ .* q̇2,
                    (xi, yj)), 0.0)
            ux = ForwardDiff.derivative(
                x -> MultisymplecticIntegrators.vftt_field(sp2, vftt2, q2, (x, yj)), xi)
            uy = ForwardDiff.derivative(
                y -> MultisymplecticIntegrators.vftt_field(sp2, vftt2, q2, (xi, y)), yj)
            Px_grid -= wt2 * ut * ux
            Py_grid -= wt2 * ut * uy
            E_grid += wt2 * (ut^2 / 2 + sp2.c^2 * (ux^2 + uy^2) / 2 + sp2.m^2 * u^2 / 2 +
                       sp2.β * u^4 / 4)
        end
        @test isapprox(st2.P[1], Px_grid; rtol = 1e-12, atol = 1e-13)
        @test isapprox(st2.P[2], Py_grid; rtol = 1e-12, atol = 1e-13)
        @test isapprox(st2.E_phys, E_grid; rtol = 1e-12)
        # Negative control: an energy without the inertia removed misses by `T_inertia`.
        @test !isapprox(st2.E_mod, E_grid; rtol = 1e-12)
        # VFTT step-map symplecticity (at eps_fd = 1e-4, below inertia scale) & reversibility
        vstep, vq0, vp0 = vftt_step_map(sp2, vftt2)
        @test symplecticity_defect(vstep, vq0, vp0; eps_fd = 1e-4).defect < 1e-9
        @test time_reversibility_defect(vstep, vq0, vp0; nsteps = 2) < 1e-11

        # 7. SpatialELMAnsatz slab_step_map symplecticity & time-reversibility
        p_elm = Wave.problem(timespan = (0.0, 0.2), timestep = 0.05, xstep = 0.05)
        a_elm = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 10, features = :silu,
            x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 16, n = 4)
        m_elm = SpaceTimeGalerkin(a_elm, CoefficientRestriction())
        efn, eq0, ep0 = slab_step_map(p_elm, m_elm)
        @test symplecticity_defect(efn, eq0, ep0).defect < 1e-10
        @test time_reversibility_defect(efn, eq0, ep0; nsteps = 4) < 1e-11
        # Negative control: the damped map fails both pass bounds
        bad_efn(q, p) = begin
            q1, p1 = efn(q, p)
            q1, 0.95 .* p1
        end
        @test symplecticity_defect(bad_efn, eq0, ep0).defect > 1e-10
        @test time_reversibility_defect(bad_efn, eq0, ep0; nsteps = 4) > 1e-11

        # 8. WarpedSplineAnsatz slab_step_map symplecticity & time-reversibility
        p_w = LinearLayer.problem(timespan = (0.0, 0.2), timestep = 0.025, xstep = 0.05)
        a_w = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 6), xspan = (0.0, 1.0),
            warp = Dirichlet(), nwarp = 2, eps_alpha = 1e-2)
        m_w = SpaceTimeGalerkin(a_w, CoefficientRestriction())
        wfn, wq0, wp0 = slab_step_map(p_w, m_w;
            solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
        @test symplecticity_defect(wfn, wq0, wp0; eps_fd = 4e-4).defect < 1e-10
        @test time_reversibility_defect(wfn, wq0, wp0; nsteps = 4) < 1e-11
        bad_wfn(q, p) = begin
            q1, p1 = wfn(q, p)
            q1, 0.95 .* p1
        end
        @test symplecticity_defect(bad_wfn, wq0, wp0; eps_fd = 4e-4).defect > 1e-2
        @test time_reversibility_defect(bad_wfn, wq0, wp0; nsteps = 4) > 1e-2

        # 9. MovingAtomAnsatz mol_step_map symplecticity & reversibility
        ω_b, η_b, t0_b = 0.6, 0.8, 0.5
        gb(t, x) = (η_b / ω_b) * sin(ω_b * (t + t0_b)) / cosh(η_b * x)
        gtb(t, x) = η_b * cos(ω_b * (t + t0_b)) / cosh(η_b * x)
        gxb(t, x) = -gb(t, x) * η_b * tanh(η_b * x)
        Ub(t, x) = 4 * atan(gb(t, x))
        Vb(t, x) = 4 * gtb(t, x) / (1 + gb(t, x)^2)
        Wb(t, x) = 4 * gxb(t, x) / (1 + gb(t, x)^2)
        sols_b = (u = (t, x, p) -> Ub.(t, x), v = (t, x, p) -> Vb.(t, x),
            w = (t, x, p) -> Wb.(t, x))
        ics_b = (x, p) -> (u = reshape(Ub.(0.0, x), :, 1), v = reshape(Vb.(0.0, x), :, 1),
            w = reshape(Wb.(0.0, x), :, 1))
        side_b(t, x) = (u = [Ub(t, x)], v = [Vb(t, x)], w = [Wb(t, x)])
        p_ma = LagrangianPDEProblem(SineGordon.density(params = (c = 1.0, velocity = 0.0));
            ics_function = ics_b,
            bcs_function = (t, p) -> (left = side_b(t, -15.0), right = side_b(t, 15.0)),
            solutions = sols_b, timespan = (0.0, 0.2), timestep = 0.05,
            xspan = (-15.0, 15.0), xstep = 30.0 / 160)
        a_ma = MovingAtomAnsatz(:breather; nq = 160)
        m_ma = MethodOfLines(a_ma, [(η_b / ω_b) * sin(ω_b * t0_b), η_b])
        mafn, maq0, map0 = mol_step_map(p_ma, m_ma)
        @test symplecticity_defect(mafn, maq0, map0; eps_fd = 1e-4).defect < 1e-8
        @test time_reversibility_defect(mafn, maq0, map0; nsteps = 4) < 1e-11
        bad_mafn(q, p) = begin
            q1, p1 = mafn(q, p)
            q1, 0.95 .* p1
        end
        @test symplecticity_defect(bad_mafn, maq0, map0; eps_fd = 1e-4).defect > 1e-2
        @test time_reversibility_defect(bad_mafn, maq0, map0; nsteps = 4) > 1e-2

        # 10. ZoomComposedAnsatz zoom_step_map symplecticity, reversibility & inertia split
        p_zm = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
            timespan = (0.0, 0.16), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
            x_boundary = Dirichlet())
        qz0 = [2.4, 1.8, 0.3, 0.1, -0.2, 0.0, 0.05, 0.0]
        q̇z0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        a_zm = ZoomComposedAnsatz(qz0, q̇z0; nq = 32, width = 0.9, inertia = 2e-3)
        zstep, zq0, zp0 = zoom_step_map(p_zm, a_zm)
        @test symplecticity_defect(zstep, zq0, zp0; eps_fd = 1e-4).defect < 1e-8
        @test time_reversibility_defect(zstep, zq0, zp0; nsteps = 4) < 1e-11
        bad_zstep(q, p) = begin
            q1, p1 = zstep(q, p)
            q1, 0.95 .* p1
        end
        @test symplecticity_defect(bad_zstep, zq0, zp0; eps_fd = 1e-4).defect > 1e-2
        @test time_reversibility_defect(bad_zstep, zq0, zp0; nsteps = 4) > 1e-2
        zres = integrate(p_zm, a_zm)
        zdiag = zoom_physics_diagnostics(p_zm, a_zm, zres)
        @test zdiag.max_inertia_fraction > 1e-6
        @test all(isfinite, zdiag.E_phys) && all(isfinite, zdiag.E_mod)
        @test !isapprox(zdiag.E_phys[1], zdiag.E_mod[1]; rtol = 1e-9)

        # 11. Drifts and projection errors of transport on traces with known values. The rule has
        #     the mass 2 and the squared L² norm 26/6 on (1, 2, 3). The second component, which
        #     has other values, enters neither.
        ω_tr, ξ_tr = [1 / 6, 2 / 3, 1 / 6], [1.0, 2.0, 3.0]
        trace_tr(u) = (; u = vcat(u, [7.0, -8.0, 9.0]))
        ex_tr(t, x) = 1.02 .* x
        first_tr, moved_tr = trace_tr([1.0, 2.0, 3.0]), trace_tr([1.0, 2.0, 3.6])
        t_tr = [0.0, 0.5, 1.0]
        # Equal traces do not drift, although the exact initial data differ from them: a drift
        # relative to those data would be 0.02/1.02.
        still = transport_drift_diagnostics([first_tr, first_tr], ω_tr, ξ_tr, t_tr, ex_tr)
        @test still.mass_rel_drift == 0 && still.l2_rel_drift == 0
        @test still.mass_projection_error ≈ 0.02 / 1.02 atol = 1e-14
        @test still.l2_projection_error ≈ 0.02 / 1.02 atol = 1e-14
        @test still.mass_rel_drift_exact == 0 && still.l2_rel_drift_exact == 0
        # One changed node of weight 1/6: equal weights would give 0.1 and 0.133. The largest
        # deviation counts, wherever it lies in the series.
        for series in ([first_tr, moved_tr], [first_tr, moved_tr, first_tr])
            moved = transport_drift_diagnostics(series, ω_tr, ξ_tr, [t_tr; 1.5], ex_tr)
            @test moved.mass_rel_drift ≈ 0.05 atol = 1e-14
            @test moved.l2_rel_drift ≈ sqrt(29.96 / 26) - 1 atol = 1e-14
            @test moved.mass_projection_error ≈ 0.02 / 1.02 atol = 1e-14
        end
        # A warped trace weighs node `r` by `ω_r J_r` and reads the exact solution at `x_r` and at
        # its own time: `J = 2` doubles the mass and gives the norm the factor √2, and the exact
        # solution `(1 + t) x` at `x = 3ξ` and `t = 1` has 2 · 3 · 2/1.5 = 8 times its mass at the
        # first trace, at `t = 0.5` and `x = ξ`, and √2 · 3 · 2/1.5 times its norm.
        warped_tr(J, x) = merge(first_tr, (; J = fill(J, 3), x))
        warped_series = [warped_tr(1.0, ξ_tr), warped_tr(2.0, 3 .* ξ_tr)]
        wd_tr = transport_drift_diagnostics(warped_series, ω_tr, ξ_tr, t_tr,
            (t, x) -> (1 + t) .* x)
        @test wd_tr.mass_rel_drift ≈ 1 atol = 1e-14
        @test wd_tr.l2_rel_drift ≈ sqrt(2) - 1 atol = 1e-14
        @test wd_tr.mass_rel_drift_exact ≈ 7 atol = 1e-14
        @test wd_tr.l2_rel_drift_exact ≈ 4 * sqrt(2) - 1 atol = 1e-14
        # The exact initial data belong to `t₀` and the reference nodes, where `(1 + t) x` is the
        # first trace itself.
        @test wd_tr.mass_projection_error == 0 && wd_tr.l2_projection_error == 0
        # A co-moving trace holds `x` and no `J`: it reads the exact solution at `x_r` under the
        # weights `ω_r`, so the same points give 3 · 2/1.5 = 4 times the mass and the norm.
        shifted_series = [merge(first_tr, (; x)) for x in (ξ_tr, 3 .* ξ_tr)]
        sd_tr = transport_drift_diagnostics(shifted_series, ω_tr, ξ_tr, t_tr,
            (t, x) -> (1 + t) .* x)
        @test sd_tr.mass_rel_drift == 0 && sd_tr.l2_rel_drift == 0
        @test sd_tr.mass_rel_drift_exact ≈ 3 atol = 1e-14
        @test sd_tr.l2_rel_drift_exact ≈ 3 atol = 1e-14
        @test_throws r"^ArgumentError: the run stored no trace" transport_drift_diagnostics(
            typeof(first_tr)[], ω_tr, ξ_tr, [0.0], ex_tr)
    end
    return nothing
end
