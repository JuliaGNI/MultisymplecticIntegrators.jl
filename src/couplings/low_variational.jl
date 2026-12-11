"""
    LowVariationalCoupling(; tol = nothing, max_iterations = 40)

Implicit-midpoint variational slab coupling for a 1D1V (`t + x + v`) [`LowFlowMapAnsatz`](@ref)
on a [`LowVlasovProblem`](@ref).

On every midpoint time slab `[t_n, t_{n+1}]`, variation of the discrete Low action with respect to
the zero-mean periodic base potential `ϕ̄` and the characteristic positions `X_p` yields the
coupled discrete Euler–Lagrange equations

```math
K_x \\bar{\\phi} = b_1 - \\sum_p w_p B(\\bar{X}_p),
\\qquad
\\bar{X}_p = X_{p,n} + \\frac{h}{2} V_{p,n} + \\frac{h^2}{4} \\bar{\\phi}'(\\bar{X}_p),
```

followed by the symplectic midpoint update `X_{p,n+1} = X_{p,n} + h (V_{p,n} + ½ h ϕ̄'(X̄_p))`
(wrapped periodically on `xspan`) and `V_{p,n+1} = V_{p,n} + h ϕ̄'(X̄_p)`.

`tol` sets the `L^∞` stopping tolerance on the change of the midpoint displacements
`X̄_p - X_{p,n}` between two fixed-point iterations (default `100 * eps(T)` for problem element
type `T`), and `max_iterations` caps the iterations per step.
Because the particle weights `w_p ≥ 0` stay fixed along characteristics and the Poisson equation is
solved exactly in the periodic B-spline space, every step preserves non-negativity of the phase
density, exact Liouville weights, the discrete Gauss law to machine precision, and the symplectic
2-form with bounded `O(h²)` total energy oscillation.
"""
struct LowVariationalCoupling{TT <: Union{Nothing, AbstractFloat}} <: SlabCoupling
    tol::TT
    max_iterations::Int
end

function LowVariationalCoupling(;
        tol::Union{Nothing, Real} = nothing, max_iterations::Integer = 40)
    mi = Int(max_iterations)
    mi ≥ 1 || throw(ArgumentError("max_iterations must be ≥ 1, got $max_iterations"))
    if tol === nothing
        return LowVariationalCoupling{Nothing}(nothing, mi)
    end
    tval = float(tol)
    (isfinite(tval) && tval > zero(tval)) ||
        throw(ArgumentError("tol must be finite and positive, got $tol"))
    return LowVariationalCoupling{typeof(tval)}(tval, mi)
end

function SpaceTimeGalerkin(ansatz::LowFlowMapAnsatz,
        coupling::LowVariationalCoupling = LowVariationalCoupling();
        initial_guess::SlabInitialGuess = Continuation(),
        linear_solver::Bool = false)
    return SpaceTimeGalerkin{typeof(ansatz), typeof(coupling), typeof(initial_guess)}(
        ansatz, coupling, initial_guess, linear_solver)
end

function integrate(::LowVlasovProblem, ansatz::LowFlowMapAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

function integrate(::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:SlabCoupling})
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "LowFlowMapAnsatz; use LowVariationalCoupling()"))
end

function _check_low_compatibility(problem::LowVlasovProblem{TP},
        ansatz::LowFlowMapAnsatz{TA}) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    xspan(problem) == xspan(ansatz) || throw(ArgumentError(
        "problem xspan $(xspan(problem)) does not match ansatz xspan $(xspan(ansatz))"))
    vspan(problem) == vspan(ansatz) || throw(ArgumentError(
        "problem vspan $(vspan(problem)) does not match ansatz vspan $(vspan(ansatz))"))
    return nothing
end

# Deposit particle weights onto periodic B-splines and solve the zero-mean Poisson system
# `K_x phi = bx_one - rho` in place, returning `(electric_energy, max_gauss_residual)`.
function _low_deposit_and_poisson!(
        phi::Vector{T}, rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, xbasis, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, X::Vector{T}, w::Vector{T}) where {T <: AbstractFloat, BK}
    nx = length(phi)
    d = degree(xbasis)
    fill!(rho_buf, zero(T))
    @inbounds for p in eachindex(X, w)
        j0 = evaluate_all!(b_vals, xbasis, X[p])
        wp = w[p]
        for k in 0:d
            idx = basis_index(xbasis, j0 + k)
            rho_buf[idx] += wp * b_vals[k + 1]
        end
    end
    @inbounds for i in 1:nx
        rhs_aug[i] = bx_one[i] - rho_buf[i]
    end
    rhs_aug[nx + 1] = zero(T)
    ldiv!(F_poisson, rhs_aug)
    @inbounds for i in 1:nx
        phi[i] = rhs_aug[i]
    end
    mul!(kphi_buf, Kx, phi)
    g_res = zero(T)
    ep = zero(T)
    @inbounds for i in 1:nx
        r = abs(kphi_buf[i] - (bx_one[i] - rho_buf[i]))
        if r > g_res
            g_res = r
        end
        ep += phi[i] * kphi_buf[i]
    end
    return T(0.5) * ep, g_res
end

# Evaluate `ϕ'(X[p])` in place at all characteristic positions with zero heap allocations.
function _low_eval_dphi!(dphi_out::Vector{T}, d_vals::Vector{T}, xbasis,
        phi::Vector{T}, X::Vector{T}) where {T <: AbstractFloat}
    @inbounds for p in eachindex(X, dphi_out)
        dphi_out[p] = spline_evaluate!(d_vals, xbasis, phi, X[p], 1)
    end
    return dphi_out
end

# Compute total kinetic energy `½ ∑ w_p V_p²` and momentum `∑ w_p V_p` with zero allocations.
function _low_kinetic_and_momentum(w::Vector{T}, V::Vector{T}) where {T <: AbstractFloat}
    ek = zero(T)
    mom = zero(T)
    @inbounds for p in eachindex(w, V)
        wp = w[p]
        vp = V[p]
        ek += wp * vp * vp
        mom += wp * vp
    end
    return T(0.5) * ek, mom
end

# Single-step midpoint fixed-point solve and symplectic update, factored into a helper so every
# concrete type (`xbasis`, `F_poisson`) stays fully specialised and allocation-free.
function _low_step!(X::Vector{T}, V::Vector{T}, X_bar::Vector{T}, dphi_bar::Vector{T},
        phi::Vector{T}, rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, w::Vector{T}, x_a::T, L::T, h::T, tol::T,
        max_iters::Int) where {T <: AbstractFloat, BK}
    half_h = T(0.5) * h
    quarter_h2 = T(0.25) * h * h
    @inbounds for p in eachindex(X, V, X_bar, dphi_bar)
        X_bar[p] = X[p] + half_h * V[p]
        dphi_bar[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low_deposit_and_poisson!(
            phi, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one, F_poisson, X_bar, w)
        # The change of the displacement X̄ - X is `h²/4` times the change of ϕ̄', which carries
        # no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, V, X_bar, dphi_bar)
            dp = spline_evaluate!(d_vals, xbasis, phi, X_bar[p], 1)
            change = quarter_h2 * abs(dp - dphi_bar[p])
            if change > max_diff
                max_diff = change
            end
            dphi_bar[p] = dp
            X_bar[p] = X[p] + half_h * V[p] + quarter_h2 * dp
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    # Re-evaluate final ϕ̄ and ϕ̄' at the converged midpoint X̄ for the exact variational update
    _, step_g = _low_deposit_and_poisson!(
        phi, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one, F_poisson, X_bar, w)
    _low_eval_dphi!(dphi_bar, d_vals, xbasis, phi, X_bar)
    @inbounds for p in eachindex(X, V, dphi_bar)
        dp = dphi_bar[p]
        v_bar = V[p] + half_h * dp
        X[p] = x_a + mod(X[p] + h * v_bar - x_a, L)
        V[p] = V[p] + h * dp
    end
    ep, g_post = _low_deposit_and_poisson!(
        phi, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one, F_poisson, X, w)
    step_g = max(step_g, g_post)
    ek, mom = _low_kinetic_and_momentum(w, V)
    return ep, ek, mom, step_g, iters, step_conv
end

"""
    integrate(problem::LowVlasovProblem,
              method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:LowVariationalCoupling})

Integrate a 1D1V (`t + x + v`) [`LowVlasovProblem`](@ref) with a [`LowFlowMapAnsatz`](@ref) and
[`LowVariationalCoupling`](@ref) using the implicit-midpoint discrete Low variational slab.

Returns a named tuple `(; times, electric_energy, kinetic_energy, total_energy, momentum,
gauss_residual, positions, velocities, weights, phi_coeffs, max_iterations, converged)`:

- `times`: step timestamps from `timespan(problem)[1]` to `timespan(problem)[2]`.
- `electric_energy`: electrostatic field energy `½ ∫ (∂ₓϕ)² dx` at each step.
- `kinetic_energy`: characteristic kinetic energy `½ ∑ w_p V_p²` at each step.
- `total_energy`: `kinetic_energy .+ electric_energy` at each step.
- `momentum`: total characteristic momentum `∑ w_p V_p` at each step.
- `gauss_residual`: maximum discrete Gauss law residual `‖K_x ϕ - (b_1 - ρ)‖_∞` at each step.
- `positions`, `velocities`, `weights`: final characteristic positions (wrapped into `xspan`),
  velocities, and non-negative normalised Liouville weights of length `Npx * Npv`.
- `phi_coeffs`: final periodic B-spline coefficients of the zero-mean base potential `ϕ`.
- `max_iterations`: maximum midpoint fixed-point iteration count reached across all steps.
- `converged`: `true` if every step satisfied the midpoint tolerance within `max_iterations`.
"""
function integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:LowVariationalCoupling})
    a = ansatz(method)
    _check_low_compatibility(problem, a)
    return _integrate_low(problem, a, coupling(method))
end

function _integrate_low(problem::LowVlasovProblem{T}, a::LowFlowMapAnsatz{T},
        c::LowVariationalCoupling) where {T <: AbstractFloat}
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))

    tol = c.tol === nothing ? T(100) * eps(T) : convert(T, c.tol)
    max_iters = c.max_iterations

    # Spatial periodic B-spline stiffness matrix and zero-mean augmented Poisson factorisation
    xq = a.xquadrature
    xbasis = a.xbasis
    Φx1 = Matrix{T}(basis_values(xq, 1))
    wx = quadrature_weights(xq)
    Kx = Matrix{T}(Symmetric(Φx1 * Diagonal(wx) * Φx1'))
    bx_one = Vector{T}(basis_integrals(xq))
    nx = nbasis(xbasis)
    K_aug = [Kx bx_one; bx_one' zero(T)]
    F_poisson = bunchkaufman(Symmetric(K_aug))

    # Quiet deterministic tensor-midpoint phase-space quadrature on xspan × vspan
    x_a, x_b = xspan(problem)
    v_a, v_b = vspan(problem)
    L = x_b - x_a
    npx, npv = a.nparticles
    np = npx * npv
    dx0 = L / convert(T, npx)
    dv0 = (v_b - v_a) / convert(T, npv)
    cell_area = dx0 * dv0
    p = parameters(problem)

    X = Vector{T}(undef, np)
    V = Vector{T}(undef, np)
    w = Vector{T}(undef, np)
    idx = 0
    @inbounds for ix in 1:npx
        x0 = x_a + (convert(T, ix) - T(0.5)) * dx0
        for iv in 1:npv
            v0 = v_a + (convert(T, iv) - T(0.5)) * dv0
            fval = convert(T, problem.initial_distribution(x0, v0, p))
            (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $fval at ($x0, $v0)"))
            wp = fval * cell_area
            idx += 1
            X[idx] = x0
            V[idx] = v0
            w[idx] = wp
        end
    end
    sum_w = sum(w)
    sum_w > zero(T) || throw(ArgumentError(
        "initial_distribution integrates to zero on xspan × vspan"))
    # Enforce exact discrete quasineutrality ∑ w_p = L on the truncated velocity domain
    scale_w = L / sum_w
    @inbounds for i in eachindex(w)
        w[i] *= scale_w
    end

    # Preallocate output histories and step workspaces
    times = Vector{T}(undef, nsteps + 1)
    electric_energy = Vector{T}(undef, nsteps + 1)
    kinetic_energy = Vector{T}(undef, nsteps + 1)
    total_energy = Vector{T}(undef, nsteps + 1)
    momentum = Vector{T}(undef, nsteps + 1)
    gauss_residual = Vector{T}(undef, nsteps + 1)

    phi = zeros(T, nx)
    rho_buf = zeros(T, nx)
    rhs_aug = zeros(T, nx + 1)
    kphi_buf = zeros(T, nx)
    b_vals = zeros(T, degree(xbasis) + 1)
    d_vals = zeros(T, degree(xbasis) + 1)
    X_bar = similar(X)
    dphi_bar = similar(X)

    times[1] = t0
    ep0, g0 = _low_deposit_and_poisson!(
        phi, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one, F_poisson, X, w)
    ek0, mom0 = _low_kinetic_and_momentum(w, V)
    electric_energy[1] = ep0
    kinetic_energy[1] = ek0
    total_energy[1] = ek0 + ep0
    momentum[1] = mom0
    gauss_residual[1] = g0

    max_it_used = 0
    all_converged = true
    @inbounds for step in 1:nsteps
        ep, ek, mom, step_g, iters, step_conv = _low_step!(
            X, V, X_bar, dphi_bar, phi, rho_buf, rhs_aug, kphi_buf, b_vals, d_vals,
            xbasis, Kx, bx_one, F_poisson, w, x_a, L, h, tol, max_iters)
        if iters > max_it_used
            max_it_used = iters
        end
        all_converged &= step_conv
        times[step + 1] = t0 + convert(T, step) * h
        electric_energy[step + 1] = ep
        kinetic_energy[step + 1] = ek
        total_energy[step + 1] = ek + ep
        momentum[step + 1] = mom
        gauss_residual[step + 1] = step_g
    end

    return (;
        times,
        electric_energy,
        kinetic_energy,
        total_energy,
        momentum,
        gauss_residual,
        positions = X,
        velocities = V,
        weights = w,
        phi_coeffs = phi,
        max_iterations = max_it_used,
        converged = all_converged)
end
