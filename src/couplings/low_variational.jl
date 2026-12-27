"""
    LowVariationalCoupling(; scheme = :midpoint, tol = nothing, max_iterations = 40,
        anderson = 0, diagnostics_every = 1)

Implicit variational slab coupling for a 1D1V (`t + x + v`) [`LowFlowMapAnsatz`](@ref)
on a [`LowVlasovProblem`](@ref), for a 2D2V [`LowFlowMap2DAnsatz`](@ref) on a
[`LowVlasov2DProblem`](@ref), and for a 3D3V [`LowFlowMap3DAnsatz`](@ref) on a
[`LowVlasov3DProblem`](@ref). The schemes below are written for 1D1V; in 2D2V and 3D3V each
position and velocity equation holds for every component, with `∇ϕ` in place of `ϕ'`, and the
Poisson equation is `K_x Φ M_y + M_x Φ K_y = b_1 - ∑ w_p B(X_p, Y_p)` in 2D2V and
`(K_x ⊗ M_y ⊗ M_z + M_x ⊗ K_y ⊗ M_z + M_x ⊗ M_y ⊗ K_z) Φ = b_1 - ∑ w_p B(X_p, Y_p, Z_p)` in
3D3V.

Three discrete time-integration schemes are supported, each enforcing the exact zero-mean periodic
discrete Poisson equation `K_x ϕ = b_1 - ∑ w_p B(X_p)` and preserving non-negative Liouville
weights `w_p ≥ 0`:

- `:midpoint` (default): 2nd-order symplectic implicit-midpoint discrete Euler–Lagrange slab with
  bounded `O(h²)` total energy oscillation. It solves
  `X̄_p = X_{p,n} + (h/2) V_{p,n} + (h²/4) ϕ̄'(X̄_p)` with `ϕ̄` the potential of the charges at
  `X̄`, then updates `X_{p,n+1} = X_{p,n} + h (V_{p,n} + ½ h ϕ̄'(X̄_p))` and
  `V_{p,n+1} = V_{p,n} + h ϕ̄'(X̄_p)`.
- `:energy_conserving`: 2nd-order time-reversible discrete-gradient slab. It solves
  `X_{p,n+1} = X_{p,n} + h V_{p,n} + (h²/2) F̄_p` and updates `V_{p,n+1} = V_{p,n} + h F̄_p`, with
  the exact cell-split Gauss–Legendre path average
  `F̄_p = ∫₀¹ ϕ̄'(X_{p,n} + τ(X_{p,n+1} - X_{p,n})) dτ` across periodic mesh cells for
  `ϕ̄ = ½(ϕ_n + ϕ_{n+1})`. Once the fixed-point iteration converges, it conserves total discrete
  energy `E_kin + E_pot` and the discrete Gauss law to machine precision at any spline
  `degree ≥ 2`; a large time step `h` can keep the iteration from converging.
- `:gauss4`: 2-stage 4th-order symplectic Gauss–Legendre variational slab with stage positions
  `X_{p,i} = X_{p,n} + c_i h V_{p,n} + h² ∑_j (A²)_{ij} ϕ_j'(X_{p,j})`, where `ϕ_j` is the
  potential of the charges at stage `j`, followed by
  `X_{p,n+1} = X_{p,n} + h V_{p,n} + h² ∑_j b_j (1 - c_j) ϕ_j'(X_{p,j})` and
  `V_{p,n+1} = V_{p,n} + h ∑_j b_j ϕ_j'(X_{p,j})`. Achieves full 4th-order temporal convergence
  and `O(h⁴)` energy oscillation when `degree ≥ 5` (so `E = -∂ₓϕ` is at least `C³` across mesh
  knots); lower spline degrees exhibit knot-crossing order reduction.

`tol` sets the `L^∞` stopping tolerance on the change, between two fixed-point iterations, of the
displacements from `X_{p,n}`: of `X̄_p` for `:midpoint`, of `X_{p,n+1}` for `:energy_conserving`,
and of both stage positions for `:gauss4` (default `100 * eps(T)` for problem element type `T`).
`max_iterations` caps the iterations per step.
`anderson` sets the history depth of Type-II Anderson acceleration (`GeometricSolvers.Anderson`);
`anderson = 0` (default) runs plain Picard iteration.
`diagnostics_every` sets the recording stride for energy, momentum, and Gauss-residual histories:
`1` (default) records every step, `k ≥ 1` records step `0`, every multiple of `k`, and the final
step `nsteps`, and `0` disables per-step diagnostic histories (returning empty `Vector{T}()`
histories while preserving the final particle state and `phi_coeffs`).
"""
struct LowVariationalCoupling{TT <: Union{Nothing, AbstractFloat}, M} <: SlabCoupling
    scheme::Symbol
    tol::TT
    max_iterations::Int
    anderson::Int
    diagnostics_every::Int

    function LowVariationalCoupling{TT, M}(
            scheme::Symbol, tol::TT, max_iterations::Int,
            anderson::Int, diagnostics_every::Int) where {
            TT <: Union{Nothing, AbstractFloat}, M}
        (scheme === :midpoint || scheme === :energy_conserving || scheme === :gauss4) ||
            throw(ArgumentError(
                "scheme must be :midpoint, :energy_conserving, or :gauss4, got :$scheme"))
        max_iterations ≥ 1 ||
            throw(ArgumentError("max_iterations must be ≥ 1, got $max_iterations"))
        if tol !== nothing
            (isfinite(tol) && tol > zero(tol)) ||
                throw(ArgumentError("tol must be finite and positive, got $tol"))
        end
        (M isa Int && M == anderson && anderson ≥ 0) ||
            throw(ArgumentError(
                "anderson must satisfy 0 ≤ anderson ≤ $(typemax(Int)), got $anderson"))
        diagnostics_every ≥ 0 ||
            throw(ArgumentError(
                "diagnostics_every must satisfy 0 ≤ diagnostics_every ≤ $(typemax(Int)), got $diagnostics_every"))
        return new{TT, M}(scheme, tol, max_iterations, anderson, diagnostics_every)
    end
end

function LowVariationalCoupling{TT}(
        scheme::Symbol, tol::TT, max_iterations::Integer) where {
        TT <: Union{Nothing, AbstractFloat}}
    return LowVariationalCoupling(; scheme, tol, max_iterations)
end

function LowVariationalCoupling(
        scheme::Symbol, tol::Union{Nothing, Real}, max_iterations::Integer)
    return LowVariationalCoupling(; scheme, tol, max_iterations)
end

Base.@constprop :aggressive function LowVariationalCoupling(
        scheme::Symbol, tol::Union{Nothing, Real}, max_iterations::Integer,
        anderson::Integer, diagnostics_every::Integer)
    return LowVariationalCoupling(;
        scheme, tol, max_iterations, anderson, diagnostics_every)
end

Base.@constprop :aggressive function LowVariationalCoupling(; scheme::Symbol = :midpoint,
        tol::Union{Nothing, Real} = nothing, max_iterations::Integer = 40,
        anderson::Integer = 0, diagnostics_every::Integer = 1)
    (scheme === :midpoint || scheme === :energy_conserving || scheme === :gauss4) ||
        throw(ArgumentError(
            "scheme must be :midpoint, :energy_conserving, or :gauss4, got :$scheme"))
    max_iterations isa Bool &&
        throw(ArgumentError("max_iterations must be a positive integer, not Bool"))
    (1 ≤ max_iterations ≤ typemax(Int)) ||
        throw(ArgumentError("max_iterations must be ≥ 1, got $max_iterations"))
    mi = Int(max_iterations)
    anderson isa Bool &&
        throw(ArgumentError("anderson must be a non-negative integer, not Bool"))
    (0 ≤ anderson ≤ typemax(Int)) ||
        throw(ArgumentError(
            "anderson must satisfy 0 ≤ anderson ≤ $(typemax(Int)), got $anderson"))
    and_m = Int(anderson)
    diagnostics_every isa Bool &&
        throw(ArgumentError("diagnostics_every must be a non-negative integer, not Bool"))
    (0 ≤ diagnostics_every ≤ typemax(Int)) ||
        throw(ArgumentError(
            "diagnostics_every must satisfy 0 ≤ diagnostics_every ≤ $(typemax(Int)), got $diagnostics_every"))
    diag_ev = Int(diagnostics_every)
    if tol === nothing
        return LowVariationalCoupling{Nothing, and_m}(
            scheme, nothing, mi, and_m, diag_ev)
    end
    tol isa Bool &&
        throw(ArgumentError("tol must be a finite positive real or nothing, not Bool"))
    tval = float(tol)
    (isfinite(tval) && tval > zero(tval)) ||
        throw(ArgumentError("tol must be finite and positive, got $tol"))
    return LowVariationalCoupling{typeof(tval), and_m}(
        scheme, tval, mi, and_m, diag_ev)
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
        method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:SlabCoupling};
        kwargs...)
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

# Radical-inverse Halton coordinate in `base` computed in at least Float64 and rounded to `T`.
@inline function _radical_inverse(n::Int, base::Int, ::Type{T}) where {T <: AbstractFloat}
    R = promote_type(Float64, T)
    inv_b = inv(convert(R, base))
    f = inv_b
    r = zero(R)
    k = n
    while k > 0
        r += f * convert(R, k % base)
        k ÷= base
        f *= inv_b
    end
    return convert(T, r)
end

# Smooth odd core-concentrating velocity map on `[v_a, v_b]` with exact Jacobian `dv / du`.
@inline function _map_velocity(u::T, v_a::T, Lv::T, v_mid::T, v_half::T,
        beta::T, sinh_beta::T) where {T <: AbstractFloat}
    if iszero(beta)
        return v_a + u * Lv, Lv
    end
    s = T(2) * u - one(T)
    v = v_mid + v_half * sinh(beta * s) / sinh_beta
    dv_du = Lv * beta * cosh(beta * s) / sinh_beta
    return v, dv_du
end

# Initialise characteristic coordinates and normalised non-negative Liouville weights.
function _seed_low_particles(problem::LowVlasovProblem{T},
        a::LowFlowMapAnsatz{T}) where {T <: AbstractFloat}
    x_a, x_b = xspan(problem)
    v_a, v_b = vspan(problem)
    L = x_b - x_a
    Lv = v_b - v_a
    v_mid = T(0.5) * (v_a + v_b)
    v_half = T(0.5) * Lv
    beta = a.velocity_stretch
    sinh_beta = iszero(beta) ? one(T) : sinh(beta)
    p = parameters(problem)

    npx, npv = a.nparticles
    np = npx * npv
    X = Vector{T}(undef, np)
    V = Vector{T}(undef, np)
    w = Vector{T}(undef, np)

    if a.seeding === :tensor
        inv_npx = inv(convert(T, npx))
        inv_npv = inv(convert(T, npv))
        dx0 = L * inv_npx
        idx = 0
        @inbounds for ix in 1:npx
            x0 = x_a + (convert(T, ix) - T(0.5)) * dx0
            for iv in 1:npv
                uv = (convert(T, iv) - T(0.5)) * inv_npv
                v0, dv_du = _map_velocity(uv, v_a, Lv, v_mid, v_half, beta, sinh_beta)
                fval = convert(T, problem.initial_distribution(x0, v0, p))
                (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                    "initial_distribution must be finite and non-negative, got $fval at ($x0, $v0)"))
                idx += 1
                X[idx] = x0
                V[idx] = v0
                w[idx] = fval * dx0 * dv_du * inv_npv
            end
        end
    else
        # Reflection-paired 2D Halton sequence (bases 2 and 3)
        nhalf = np ÷ 2
        inv_np = inv(convert(T, np))
        @inbounds for i in 1:nhalf
            ux = _radical_inverse(i, 2, T)
            uv = _radical_inverse(i, 3, T)
            v1, dv_du = _map_velocity(uv, v_a, Lv, v_mid, v_half, beta, sinh_beta)
            v2 = T(2) * v_mid - v1
            x1 = x_a + ux * L
            x2 = x_a + (one(T) - ux) * L
            area = L * dv_du * inv_np
            f1 = convert(T, problem.initial_distribution(x1, v1, p))
            (isfinite(f1) && f1 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f1 at ($x1, $v1)"))
            f2 = convert(T, problem.initial_distribution(x2, v2, p))
            (isfinite(f2) && f2 ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $f2 at ($x2, $v2)"))
            j = 2 * i - 1
            X[j] = x1
            V[j] = v1
            w[j] = f1 * area
            X[j + 1] = x2
            V[j + 1] = v2
            w[j + 1] = f2 * area
        end
    end

    sum_w = sum(w)
    sum_w > zero(T) || throw(ArgumentError(
        "initial_distribution integrates to zero on xspan × vspan"))
    scale_w = L / sum_w
    @inbounds for i in eachindex(w)
        w[i] *= scale_w
    end
    return X, V, w
end

# Exact real DFT eigenvalues of a symmetric circulant matrix from its full periodic first column:
# `λ[k+1] = ∑_{j=0}^{n-1} c[j+1] cos(2π k j / n)`, accumulated in at least Float64 and rounded to
# `T`, exact for all `n` and degrees (including 2d ≥ n).
function _circulant_real_eigenvalues(c::AbstractVector{T}) where {T <: AbstractFloat}
    n = length(c)
    λ = Vector{T}(undef, n)
    R = promote_type(Float64, T)
    two_over_n = R(2) / convert(R, n)
    @inbounds for k in 0:(n - 1)
        s = zero(R)
        for j in 0:(n - 1)
            s += convert(R, c[j + 1]) * cospi(convert(R, mod(k * j, n)) * two_over_n)
        end
        λ[k + 1] = convert(T, s)
    end
    return λ
end

# 1D symmetric circulant mass/stiffness eigenvalues and basis integrals on a uniform periodic grid.
function _periodic_1d_circulant_eigen(xq::SplineQuadrature{T}) where {T <: AbstractFloat}
    Φ0 = basis_values(xq, 0)
    Φ1 = basis_values(xq, 1)
    w = quadrature_weights(xq)
    cM = Vector{T}(Φ0 * (w .* Vector{T}(Φ0[1, :])))
    cK = Vector{T}(Φ1 * (w .* Vector{T}(Φ1[1, :])))
    b1 = Vector{T}(basis_integrals(xq))
    Mhat = _circulant_real_eigenvalues(cM)
    Khat = _circulant_real_eigenvalues(cK)
    Khat[1] = zero(T)
    return Mhat, Khat, b1
end

@inline function _can_use_spectral_poisson(
        ::Type{T}, bases::Tuple) where {T <: AbstractFloat}
    return (T === Float32 || T === Float64) && all(b -> mesh(b) isa UniformMesh, bases)
end

# No-op Jacobian for `GeometricSolvers.NonlinearProblem` under `Anderson` wrapping static `Picard`:
# skips ForwardDiff preparation and keeps `PicardState` concrete without a runtime chunk size.
_low_anderson_noop_jacobian!(J, x, p) = J

function _low_anderson_options(::Type{T}, tol::T, max_iters::Int) where {T <: AbstractFloat}
    # GeometricSolvers.Options stores `max_iterations::Int32`; clamp larger Int caps cleanly.
    mi32 = min(max_iters, Int(typemax(Int32)))
    return GeometricSolvers.Options(T;
        f_abstol = tol, f_reltol = zero(T), x_abstol = zero(T), x_reltol = zero(T),
        max_iterations = mi32, norm = GeometricSolvers.MaxNorm())
end

# Post-deposition 2D/3D spectral Poisson solve and optional Gauss-residual reduction.
@inline function _low_nd_spectral_poisson_solve!(
        Phi::AbstractArray{T}, R::AbstractArray{T}, b1::AbstractArray{T},
        G::AbstractArray{T}, Hat::AbstractArray{T}, op_inv, op_fwd,
        compute_residual::Bool) where {T <: AbstractFloat}
    @inbounds for idx in eachindex(G, b1, R)
        G[idx] = b1[idx] - R[idx]
    end
    mul!(Phi, op_inv, G)
    if !compute_residual
        ep = zero(T)
        @inbounds for idx in eachindex(Phi, G)
            ep += Phi[idx] * G[idx]
        end
        return T(0.5) * ep, zero(T)
    end
    mul!(Hat, op_fwd, Phi)
    ep = zero(T)
    g_res = zero(T)
    @inbounds for idx in eachindex(Phi, Hat, G)
        hval = Hat[idx]
        r = abs(hval - G[idx])
        if r > g_res
            g_res = r
        end
        ep += Phi[idx] * hval
    end
    return T(0.5) * ep, g_res
end

# 2-stage Gauss–Legendre RKN coefficients for electrostatic 1D and 3D steps.
@inline function _low_gauss4_rkn_coeffs(::Type{T}, h::T) where {T <: AbstractFloat}
    s3 = sqrt(T(3))
    c1h = (T(0.5) - s3 / T(6)) * h
    c2h = (T(0.5) + s3 / T(6)) * h
    a2_11 = one(T) / T(24)
    a2_12 = one(T) / T(8) - s3 / T(12)
    a2_21 = one(T) / T(8) + s3 / T(12)
    a2_22 = a2_11
    ba1 = T(0.25) + s3 / T(12)
    ba2 = T(0.25) - s3 / T(12)
    return c1h, c2h, a2_11, a2_12, a2_21, a2_22, ba1, ba2, h * h, T(0.5) * h
end

@inline function _low_record_diag!(
        times::Vector{T}, electric_energy::Vector{T}, kinetic_energy::Vector{T},
        total_energy::Vector{T}, momentum::Vector{T}, gauss_residual::Vector{T},
        rec_idx::Int, t::T, ep::T, ek::T, mom::T, step_g::T) where {T <: AbstractFloat}
    idx = rec_idx + 1
    @inbounds begin
        times[idx] = t
        electric_energy[idx] = ep
        kinetic_energy[idx] = ek
        total_energy[idx] = ek + ep
        momentum[idx] = mom
        gauss_residual[idx] = step_g
    end
    return idx
end

struct _Low1DSpectralPoisson{T <: AbstractFloat, OPINV, OPFWD}
    op_inv::OPINV
    op_fwd::OPFWD
    bx_one::Vector{T}
    rhs_buf::Vector{T}
    kphi_buf::Vector{T}
end

struct _Low1DDensePoisson{T <: AbstractFloat, BK}
    Kx::Matrix{T}
    bx_one::Vector{T}
    F_poisson::BK
    rhs_aug::Vector{T}
    kphi_buf::Vector{T}
end

function _build_low1d_poisson(a::LowFlowMapAnsatz{T}) where {T <: AbstractFloat}
    xq = a.xquadrature
    xbasis = a.xbasis
    nx = nbasis(xbasis)
    if _can_use_spectral_poisson(T, (xbasis,))
        _, Khat, bx_one = _periodic_1d_circulant_eigen(xq)
        nh = nx ÷ 2 + 1
        σ_fwd = Vector{T}(undef, nh)
        σ_inv = zeros(T, nh)
        @inbounds for i in 1:nh
            lam = Khat[i]
            σ_fwd[i] = lam
            if i > 1
                σ_inv[i] = inv(lam)
            end
        end
        op_inv = SpectralOperator(σ_inv, (nx,))
        op_fwd = SpectralOperator(σ_fwd, (nx,))
        return _Low1DSpectralPoisson(op_inv, op_fwd, bx_one, zeros(T, nx), zeros(T, nx))
    end
    Φx1 = Matrix{T}(basis_values(xq, 1))
    wx = quadrature_weights(xq)
    Kx = Matrix{T}(Symmetric(Φx1 * Diagonal(wx) * Φx1'))
    bx_one = Vector{T}(basis_integrals(xq))
    K_aug = [Kx bx_one; bx_one' zero(T)]
    F_poisson = bunchkaufman(Symmetric(K_aug))
    return _Low1DDensePoisson(Kx, bx_one, F_poisson, zeros(T, nx + 1), zeros(T, nx))
end

# Deposit particle weights onto periodic B-splines and solve the zero-mean Poisson system
# `K_x phi = bx_one - rho` in place, returning `(electric_energy, max_gauss_residual)`.
# When `compute_residual` is false, skips the `K_x * phi` product and returns `(zero(T), zero(T))`.
function _low_deposit_and_poisson!(
        phi::Vector{T}, rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, xbasis, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, X::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat, BK}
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
    if !compute_residual
        return zero(T), zero(T)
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

function _low_deposit_and_poisson!(
        phi::Vector{T}, rho_buf::Vector{T}, b_vals::Vector{T}, xbasis,
        poisson::_Low1DDensePoisson{T}, X::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
    return _low_deposit_and_poisson!(
        phi, rho_buf, poisson.rhs_aug, poisson.kphi_buf, b_vals, xbasis,
        poisson.Kx, poisson.bx_one, poisson.F_poisson, X, w; compute_residual)
end

function _low_deposit_and_poisson!(
        phi::Vector{T}, rho_buf::Vector{T}, b_vals::Vector{T}, xbasis,
        poisson::_Low1DSpectralPoisson{T}, X::Vector{T}, w::Vector{T};
        compute_residual::Bool = true) where {T <: AbstractFloat}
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
    rhs_buf = poisson.rhs_buf
    bx_one = poisson.bx_one
    @inbounds for i in 1:nx
        rhs_buf[i] = bx_one[i] - rho_buf[i]
    end
    mul!(phi, poisson.op_inv, rhs_buf)
    if !compute_residual
        return zero(T), zero(T)
    end
    kphi_buf = poisson.kphi_buf
    mul!(kphi_buf, poisson.op_fwd, phi)
    g_res = zero(T)
    ep = zero(T)
    @inbounds for i in 1:nx
        r = abs(kphi_buf[i] - rhs_buf[i])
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

# Exact cell-split Gauss–Legendre path average `∫₀¹ ϕ'(x₀ + τ(x₁ - x₀)) dτ` over periodic mesh
# cells. Because `ϕ'` is a degree `d - 1` polynomial inside each cell, `q = fld(d, 2) + 1` Gauss
# points per crossed sub-segment integrate `(ϕ(x₁) - ϕ(x₀)) / (x₁ - x₀)` to machine precision with
# zero cancellation as `x₁ → x₀` and zero heap allocations.
function _low_eval_cellsplit_avg!(d_vals::Vector{T}, xbasis, breaks::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, phi::Vector{T},
        x0::T, x1::T, x_a::T, x_b::T, L::T) where {T <: AbstractFloat}
    dx = x1 - x0
    a = dx ≥ zero(T) ? x0 : x1
    span = abs(dx)
    if span ≤ T(16) * eps(T) * max(L, abs(x0), one(T))
        return spline_evaluate!(d_vals, xbasis, phi, T(0.5) * (x0 + x1), 1)
    end
    nc = length(breaks) - 1
    cur_x = x_a + mod(a - x_a, L)
    if cur_x ≥ x_b
        cur_x = x_a
    end
    c = clamp(searchsortedlast(breaks, cur_x), 1, nc)
    rem = span
    acc = zero(T)
    @inbounds while rem > zero(T)
        cell_r = breaks[c + 1]
        seg = min(rem, cell_r - cur_x)
        if seg > zero(T)
            half = T(0.5) * seg
            mid = cur_x + half
            seg_acc = zero(T)
            for q in eachindex(gl_xi, gl_w)
                seg_acc += gl_w[q] *
                           spline_evaluate!(d_vals, xbasis, phi, mid + half * gl_xi[q], 1)
            end
            acc += half * seg_acc
        end
        cur_x += seg
        rem -= seg
        if rem > zero(T)
            c += 1
            if c > nc
                c = 1
                cur_x = x_a
            end
        end
    end
    return acc / span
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

# Single-step implicit-midpoint fixed-point solve and symplectic update.
function _low_step!(X::Vector{T}, V::Vector{T}, X_bar::Vector{T}, dphi_bar::Vector{T},
        phi::Vector{T}, rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T},
        xbasis, poisson::PO, w::Vector{T}, x_a::T, L::T, h::T, tol::T,
        max_iters::Int, record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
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
            phi, rho_buf, b_vals, xbasis, poisson, X_bar, w; compute_residual = false)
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
    return _low_midpoint_finish!(X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
        xbasis, poisson, w, x_a, L, h, half_h, iters, step_conv,
        record_step, need_final_phi)
end

function _low_midpoint_finish!(X::Vector{T}, V::Vector{T}, X_bar::Vector{T},
        dphi_bar::Vector{T}, phi::Vector{T}, rho_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, poisson::PO,
        w::Vector{T}, x_a::T, L::T, h::T, half_h::T, iters::Int, step_conv::Bool,
        record_step::Bool, need_final_phi::Bool) where {T <: AbstractFloat, PO}
    # Re-evaluate final ϕ̄ and ϕ̄' at the converged midpoint X̄ for the exact variational update
    _, step_g = _low_deposit_and_poisson!(
        phi, rho_buf, b_vals, xbasis, poisson, X_bar, w; compute_residual = record_step)
    _low_eval_dphi!(dphi_bar, d_vals, xbasis, phi, X_bar)
    @inbounds for p in eachindex(X, V, dphi_bar)
        dp = dphi_bar[p]
        v_bar = V[p] + half_h * dp
        X[p] = x_a + mod(X[p] + h * v_bar - x_a, L)
        V[p] = V[p] + h * dp
    end
    if record_step
        ep, g_post = _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = true)
        step_g = max(step_g, g_post)
        ek, mom = _low_kinetic_and_momentum(w, V)
        return ep, ek, mom, step_g, iters, step_conv
    elseif need_final_phi
        _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low_step!(X::Vector{T}, V::Vector{T}, X_bar::Vector{T}, dphi_bar::Vector{T},
        phi::Vector{T}, rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, w::Vector{T}, x_a::T, L::T, h::T, tol::T,
        max_iters::Int) where {T <: AbstractFloat, BK}
    poisson = _Low1DDensePoisson(Kx, bx_one, F_poisson, rhs_aug, kphi_buf)
    return _low_step!(X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
        xbasis, poisson, w, x_a, L, h, tol, max_iters, true, false)
end

# Single-step exact energy-conserving discrete-gradient update using cell-split Gauss–Legendre.
function _low_step_energy_conserving!(X::Vector{T}, V::Vector{T}, X1::Vector{T},
        F_avg::Vector{T}, phi0::Vector{T}, phi1::Vector{T}, phi_avg::Vector{T},
        rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T},
        xbasis, breaks::Vector{T}, gl_xi::Vector{T}, gl_w::Vector{T},
        poisson::PO, w::Vector{T}, x_a::T, x_b::T, L::T, h::T, tol::T,
        max_iters::Int, record_step::Bool = true) where {T <: AbstractFloat, PO}
    half_h2 = T(0.5) * h * h
    @inbounds for p in eachindex(X, V, X1, F_avg)
        fp0 = spline_evaluate!(d_vals, xbasis, phi0, X[p], 1)
        F_avg[p] = fp0
        X1[p] = X[p] + h * V[p] + half_h2 * fp0
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low_deposit_and_poisson!(
            phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = false)
        @inbounds for i in eachindex(phi0, phi1, phi_avg)
            phi_avg[i] = T(0.5) * (phi0[i] + phi1[i])
        end
        # The change of the displacement X₁ - X is `h²/2` times the change of the path average,
        # which carries no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, V, X1, F_avg)
            fp = _low_eval_cellsplit_avg!(
                d_vals, xbasis, breaks, gl_xi, gl_w, phi_avg, X[p], X1[p], x_a, x_b, L)
            d = half_h2 * abs(fp - F_avg[p])
            if d > max_diff
                max_diff = d
            end
            F_avg[p] = fp
            X1[p] = X[p] + h * V[p] + half_h2 * fp
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low_energy_conserving_finish!(X, V, X1, phi0, phi1, phi_avg, rho_buf,
        b_vals, d_vals, xbasis, breaks, gl_xi, gl_w, poisson, w, x_a, x_b, L, h,
        iters, step_conv, record_step)
end

function _low_energy_conserving_finish!(X::Vector{T}, V::Vector{T}, X1::Vector{T},
        phi0::Vector{T}, phi1::Vector{T}, phi_avg::Vector{T}, rho_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, breaks::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, poisson::PO, w::Vector{T},
        x_a::T, x_b::T, L::T, h::T, iters::Int, step_conv::Bool,
        record_step::Bool) where {T <: AbstractFloat, PO}
    ep, step_g = _low_deposit_and_poisson!(
        phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = record_step)
    @inbounds for i in eachindex(phi0, phi1, phi_avg)
        phi_avg[i] = T(0.5) * (phi0[i] + phi1[i])
    end
    @inbounds for p in eachindex(X, V, X1)
        fp = _low_eval_cellsplit_avg!(
            d_vals, xbasis, breaks, gl_xi, gl_w, phi_avg, X[p], X1[p], x_a, x_b, L)
        X[p] = x_a + mod(X1[p] - x_a, L)
        V[p] = V[p] + h * fp
    end
    copyto!(phi0, phi1)
    if record_step
        ek, mom = _low_kinetic_and_momentum(w, V)
        return ep, ek, mom, step_g, iters, step_conv
    end
    return zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low_step_energy_conserving!(X::Vector{T}, V::Vector{T}, X1::Vector{T},
        F_avg::Vector{T}, phi0::Vector{T}, phi1::Vector{T}, phi_avg::Vector{T},
        rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, breaks::Vector{T},
        gl_xi::Vector{T}, gl_w::Vector{T}, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, w::Vector{T}, x_a::T, x_b::T, L::T, h::T, tol::T,
        max_iters::Int) where {T <: AbstractFloat, BK}
    poisson = _Low1DDensePoisson(Kx, bx_one, F_poisson, rhs_aug, kphi_buf)
    return _low_step_energy_conserving!(X, V, X1, F_avg, phi0, phi1, phi_avg, rho_buf,
        b_vals, d_vals, xbasis, breaks, gl_xi, gl_w, poisson, w, x_a, x_b, L, h, tol,
        max_iters, true)
end

# Single-step 2-stage 4th-order symplectic Gauss–Legendre variational update.
function _low_step_gauss4!(X::Vector{T}, V::Vector{T}, X1::Vector{T}, X2::Vector{T},
        F1::Vector{T}, F2::Vector{T}, phi::Vector{T}, phi1::Vector{T}, phi2::Vector{T},
        rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T},
        xbasis, poisson::PO, w::Vector{T}, x_a::T, L::T, h::T, tol::T,
        max_iters::Int, record_step::Bool = true,
        need_final_phi::Bool = false) where {T <: AbstractFloat, PO}
    s3 = sqrt(T(3))
    c1 = T(0.5) - s3 / T(6)
    c2 = T(0.5) + s3 / T(6)
    a2_11 = one(T) / T(24)
    a2_12 = one(T) / T(8) - s3 / T(12)
    a2_21 = one(T) / T(8) + s3 / T(12)
    a2_22 = a2_11
    ba1 = T(0.25) + s3 / T(12)
    ba2 = T(0.25) - s3 / T(12)
    c1h = c1 * h
    c2h = c2 * h
    h2 = h * h
    half_h = T(0.5) * h

    @inbounds for p in eachindex(X, V, X1, X2, F1, F2)
        X1[p] = X[p] + c1h * V[p]
        X2[p] = X[p] + c2h * V[p]
        F1[p] = zero(T)
        F2[p] = zero(T)
    end
    iters = 0
    step_conv = false
    for k in 1:max_iters
        iters = k
        _low_deposit_and_poisson!(
            phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = false)
        _low_deposit_and_poisson!(
            phi2, rho_buf, b_vals, xbasis, poisson, X2, w; compute_residual = false)
        # The change of each stage displacement Xᵢ - X is `h²` times the change of `A² F`,
        # which carries no rounding of `|X|`, so the test stays meaningful far from the origin.
        max_diff = zero(T)
        @inbounds for p in eachindex(X, V, X1, X2, F1, F2)
            f1 = spline_evaluate!(d_vals, xbasis, phi1, X1[p], 1)
            f2 = spline_evaluate!(d_vals, xbasis, phi2, X2[p], 1)
            df1 = f1 - F1[p]
            df2 = f2 - F2[p]
            d = h2 * max(abs(a2_11 * df1 + a2_12 * df2), abs(a2_21 * df1 + a2_22 * df2))
            if d > max_diff
                max_diff = d
            end
            F1[p] = f1
            F2[p] = f2
            X1[p] = X[p] + c1h * V[p] + h2 * (a2_11 * f1 + a2_12 * f2)
            X2[p] = X[p] + c2h * V[p] + h2 * (a2_21 * f1 + a2_22 * f2)
        end
        if max_diff ≤ tol
            step_conv = true
            break
        end
    end
    return _low_gauss4_finish!(X, V, X1, X2, F1, F2, phi, phi1, phi2, rho_buf,
        b_vals, d_vals, xbasis, poisson, w, x_a, L, h, h2, half_h, ba1, ba2,
        iters, step_conv, record_step, need_final_phi)
end

function _low_gauss4_finish!(X::Vector{T}, V::Vector{T}, X1::Vector{T}, X2::Vector{T},
        F1::Vector{T}, F2::Vector{T}, phi::Vector{T}, phi1::Vector{T}, phi2::Vector{T},
        rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T}, xbasis, poisson::PO,
        w::Vector{T}, x_a::T, L::T, h::T, h2::T, half_h::T, ba1::T, ba2::T,
        iters::Int, step_conv::Bool, record_step::Bool,
        need_final_phi::Bool) where {T <: AbstractFloat, PO}
    _, g1 = _low_deposit_and_poisson!(
        phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = record_step)
    _, g2 = _low_deposit_and_poisson!(
        phi2, rho_buf, b_vals, xbasis, poisson, X2, w; compute_residual = record_step)
    step_g = max(g1, g2)
    _low_eval_dphi!(F1, d_vals, xbasis, phi1, X1)
    _low_eval_dphi!(F2, d_vals, xbasis, phi2, X2)
    @inbounds for p in eachindex(X, V, F1, F2)
        f1 = F1[p]
        f2 = F2[p]
        X[p] = x_a + mod(X[p] + h * V[p] + h2 * (ba1 * f1 + ba2 * f2) - x_a, L)
        V[p] = V[p] + half_h * (f1 + f2)
    end
    if record_step
        ep, g_post = _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = true)
        step_g = max(step_g, g_post)
        ek, mom = _low_kinetic_and_momentum(w, V)
        return ep, ek, mom, step_g, iters, step_conv
    elseif need_final_phi
        _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = false)
    end
    return zero(T), zero(T), zero(T), zero(T), iters, step_conv
end

function _low_step_gauss4!(X::Vector{T}, V::Vector{T}, X1::Vector{T}, X2::Vector{T},
        F1::Vector{T}, F2::Vector{T}, phi::Vector{T}, phi1::Vector{T}, phi2::Vector{T},
        rho_buf::Vector{T}, rhs_aug::Vector{T}, kphi_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, Kx::Matrix{T}, bx_one::Vector{T},
        F_poisson::BK, w::Vector{T}, x_a::T, L::T, h::T, tol::T,
        max_iters::Int) where {T <: AbstractFloat, BK}
    poisson = _Low1DDensePoisson(Kx, bx_one, F_poisson, rhs_aug, kphi_buf)
    return _low_step_gauss4!(X, V, X1, X2, F1, F2, phi, phi1, phi2, rho_buf,
        b_vals, d_vals, xbasis, poisson, w, x_a, L, h, tol, max_iters, true, false)
end

function _make_low1d_midpoint_residual!(
        X::Vector{T}, V::Vector{T}, X_bar::Vector{T}, phi::Vector{T},
        rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T},
        xbasis, poisson::PO, w::Vector{T},
        half_h::T, quarter_h2::T) where {T <: AbstractFloat, PO}
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in eachindex(X, δ, X_bar)
            X_bar[p] = X[p] + δ[p]
        end
        _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X_bar, w; compute_residual = false)
        @inbounds for p in eachindex(X, V, X_bar, δ, res)
            dp = spline_evaluate!(d_vals, xbasis, phi, X_bar[p], 1)
            res[p] = δ[p] - (half_h * V[p] + quarter_h2 * dp)
        end
        return res
    end
end

function _make_low1d_ec_residual!(
        X::Vector{T}, V::Vector{T}, X1::Vector{T},
        phi0::Vector{T}, phi1::Vector{T}, phi_avg::Vector{T},
        rho_buf::Vector{T}, b_vals::Vector{T}, d_vals::Vector{T},
        xbasis, breaks::Vector{T}, gl_xi::Vector{T}, gl_w::Vector{T},
        poisson::PO, w::Vector{T},
        x_a::T, x_b::T, L::T, h::T, half_h2::T) where {T <: AbstractFloat, PO}
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in eachindex(X, δ, X1)
            X1[p] = X[p] + δ[p]
        end
        _low_deposit_and_poisson!(
            phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = false)
        @inbounds for i in eachindex(phi0, phi1, phi_avg)
            phi_avg[i] = T(0.5) * (phi0[i] + phi1[i])
        end
        @inbounds for p in eachindex(X, V, X1, δ, res)
            fp = _low_eval_cellsplit_avg!(
                d_vals, xbasis, breaks, gl_xi, gl_w, phi_avg, X[p], X1[p], x_a, x_b, L)
            res[p] = δ[p] - (h * V[p] + half_h2 * fp)
        end
        return res
    end
end

function _make_low1d_gauss4_residual!(
        X::Vector{T}, V::Vector{T}, X1::Vector{T}, X2::Vector{T},
        phi1::Vector{T}, phi2::Vector{T}, rho_buf::Vector{T},
        b_vals::Vector{T}, d_vals::Vector{T}, xbasis, poisson::PO, w::Vector{T},
        c1h::T, c2h::T, h2::T, a2_11::T, a2_12::T, a2_21::T,
        a2_22::T) where {T <: AbstractFloat, PO}
    np = length(X)
    return function (res::Vector{T}, δ::Vector{T}, ::Any)
        @inbounds for p in 1:np
            X1[p] = X[p] + δ[p]
            X2[p] = X[p] + δ[np + p]
        end
        _low_deposit_and_poisson!(
            phi1, rho_buf, b_vals, xbasis, poisson, X1, w; compute_residual = false)
        _low_deposit_and_poisson!(
            phi2, rho_buf, b_vals, xbasis, poisson, X2, w; compute_residual = false)
        @inbounds for p in 1:np
            f1 = spline_evaluate!(d_vals, xbasis, phi1, X1[p], 1)
            f2 = spline_evaluate!(d_vals, xbasis, phi2, X2[p], 1)
            vp = V[p]
            res[p] = δ[p] - (c1h * vp + h2 * (a2_11 * f1 + a2_12 * f2))
            res[np + p] = δ[np + p] - (c2h * vp + h2 * (a2_21 * f1 + a2_22 * f2))
        end
        return res
    end
end

"""
    integrate(problem::LowVlasovProblem,
              method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:LowVariationalCoupling};
              on_failure = :warn)

Integrate a 1D1V (`t + x + v`) [`LowVlasovProblem`](@ref) with a [`LowFlowMapAnsatz`](@ref) and
[`LowVariationalCoupling`](@ref) using the exact 1D periodic Poisson solver
(`SimpleSplines.SpectralOperator` on uniform `Float32`/`Float64` meshes, dense Bunch–Kaufman
otherwise) and the selected Low variational slab scheme (`:midpoint`, `:energy_conserving`, or
`:gauss4`).

Returns a named tuple `(; times, electric_energy, kinetic_energy, total_energy, momentum,
gauss_residual, positions, velocities, weights, phi_coeffs, max_iterations, converged)`:

- `times`: timestamps of the recorded steps (controlled by `diagnostics_every`; empty when `0`).
- `electric_energy`: electrostatic field energy `½ ∫ (∂ₓϕ)² dx` at each recorded step.
- `kinetic_energy`: characteristic kinetic energy `½ ∑ w_p V_p²` at each recorded step.
- `total_energy`: `kinetic_energy .+ electric_energy` at each recorded step.
- `momentum`: total characteristic momentum `∑ w_p V_p` at each recorded step.
- `gauss_residual`: maximum discrete Gauss law residual `‖K_x ϕ - (b_1 - ρ)‖_∞` at each recorded
  step. The `ϕ` of each step is the solution of this linear system, so the residual measures the
  field solve and not the evolution.
- `positions`, `velocities`, `weights`: final characteristic positions (wrapped into `xspan`),
  velocities, and non-negative normalised Liouville weights.
- `phi_coeffs`: final periodic B-spline coefficients of the zero-mean base potential `ϕ`.
- `max_iterations`: maximum fixed-point iteration count reached across all steps.
- `converged`: `true` if every step satisfied the fixed-point tolerance within `max_iterations`.

A step that does not converge warns with `on_failure = :warn`, the default, and the run goes on;
with `on_failure = :error` it throws an `ErrorException`. Both name the step and its iteration
count. Any other value of `on_failure` throws an `ArgumentError` before the first step.
"""
function integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:LowFlowMapAnsatz, <:LowVariationalCoupling};
        on_failure = :warn)
    a = ansatz(method)
    _check_low_compatibility(problem, a)
    return _integrate_low(problem, a, coupling(method); on_failure)
end

function _integrate_low(problem::LowVlasovProblem{T}, a::LowFlowMapAnsatz{T},
        c::LowVariationalCoupling{TT, M};
        on_failure = :warn) where {T <: AbstractFloat, TT, M}
    check_on_failure(on_failure)
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))

    tol = c.tol === nothing ? T(100) * eps(T) : convert(T, c.tol)
    max_iters = c.max_iterations
    scheme = c.scheme
    diag_ev = c.diagnostics_every

    poisson = _build_low1d_poisson(a)
    return _integrate_low_run!(
        problem, a, poisson, t0, h, nsteps, tol, max_iters, scheme, diag_ev, Val(M),
        on_failure)
end

function _integrate_low_run!(problem::LowVlasovProblem{T}, a::LowFlowMapAnsatz{T},
        poisson::PO, t0::T, h::T, nsteps::Int, tol::T, max_iters::Int,
        scheme::Symbol, diag_ev::Int, ::Val{M},
        on_failure::Symbol) where {T <: AbstractFloat, PO, M}
    xbasis = a.xbasis
    nx = nbasis(xbasis)
    x_a, x_b = xspan(problem)
    L = x_b - x_a
    X, V, w = _seed_low_particles(problem, a)

    nrec = diag_ev == 0 ? 0 : 1 + (nsteps ÷ diag_ev) + (nsteps % diag_ev == 0 ? 0 : 1)
    times = Vector{T}(undef, nrec)
    electric_energy = Vector{T}(undef, nrec)
    kinetic_energy = Vector{T}(undef, nrec)
    total_energy = Vector{T}(undef, nrec)
    momentum = Vector{T}(undef, nrec)
    gauss_residual = Vector{T}(undef, nrec)

    phi = zeros(T, nx)
    rho_buf = zeros(T, nx)
    b_vals = zeros(T, degree(xbasis) + 1)
    d_vals = zeros(T, degree(xbasis) + 1)

    rec_idx = 0
    if diag_ev > 0
        rec_idx = 1
        times[1] = t0
        ep0, g0 = _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = true)
        ek0, mom0 = _low_kinetic_and_momentum(w, V)
        electric_energy[1] = ep0
        kinetic_energy[1] = ek0
        total_energy[1] = ek0 + ep0
        momentum[1] = mom0
        gauss_residual[1] = g0
    elseif scheme === :energy_conserving
        _low_deposit_and_poisson!(
            phi, rho_buf, b_vals, xbasis, poisson, X, w; compute_residual = false)
    end

    max_it_used = 0
    all_converged = true

    if scheme === :midpoint
        X_bar = similar(X)
        dphi_bar = similar(X)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, mom, step_g, iters, step_conv = _low_step!(
                    X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
                    xbasis, poisson, w, x_a, L, h, tol, max_iters,
                    record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        else
            half_h = T(0.5) * h
            quarter_h2 = T(0.25) * h * h
            δ = similar(X)
            F! = _make_low1d_midpoint_residual!(
                X, V, X_bar, phi, rho_buf, b_vals, d_vals,
                xbasis, poisson, w, half_h, quarter_h2)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in eachindex(V, δ)
                    δ[p] = half_h * V[p]
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in eachindex(X, δ_sol, X_bar)
                    X_bar[p] = X[p] + δ_sol[p]
                end
                ep, ek, mom, step_g, iters, step_conv = _low_midpoint_finish!(
                    X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
                    xbasis, poisson, w, x_a, L, h, half_h, iters, step_conv,
                    record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        end
    elseif scheme === :energy_conserving
        X1 = similar(X)
        F_avg = similar(X)
        phi1 = zeros(T, nx)
        phi_avg = zeros(T, nx)
        breaks = Vector{T}(breakpoints(mesh(xbasis)))
        nq_seg = fld(degree(xbasis), 2) + 1
        ref_quad = SplineQuadrature(
            BSplineBasis(UniformMesh(1, -one(T) .. one(T)), 1, Free()); nq = nq_seg)
        gl_xi = Vector{T}(quadrature_nodes(ref_quad))
        gl_w = Vector{T}(quadrature_weights(ref_quad))
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                ep, ek, mom, step_g, iters, step_conv = _low_step_energy_conserving!(
                    X, V, X1, F_avg, phi, phi1, phi_avg, rho_buf,
                    b_vals, d_vals, xbasis, breaks, gl_xi, gl_w, poisson, w,
                    x_a, x_b, L, h, tol, max_iters, record_step)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        else
            half_h2 = T(0.5) * h * h
            δ = similar(X)
            F! = _make_low1d_ec_residual!(
                X, V, X1, phi, phi1, phi_avg, rho_buf, b_vals, d_vals,
                xbasis, breaks, gl_xi, gl_w, poisson, w, x_a, x_b, L, h, half_h2)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                for p in eachindex(X, V, δ)
                    fp0 = spline_evaluate!(d_vals, xbasis, phi, X[p], 1)
                    δ[p] = h * V[p] + half_h2 * fp0
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in eachindex(X, δ_sol, X1)
                    X1[p] = X[p] + δ_sol[p]
                end
                ep, ek, mom, step_g, iters, step_conv = _low_energy_conserving_finish!(
                    X, V, X1, phi, phi1, phi_avg, rho_buf, b_vals, d_vals,
                    xbasis, breaks, gl_xi, gl_w, poisson, w, x_a, x_b, L, h,
                    iters, step_conv, record_step)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        end
    else
        X1 = similar(X)
        X2 = similar(X)
        F1 = similar(X)
        F2 = similar(X)
        phi1 = zeros(T, nx)
        phi2 = zeros(T, nx)
        if M == 0
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                ep, ek, mom, step_g, iters, step_conv = _low_step_gauss4!(
                    X, V, X1, X2, F1, F2, phi, phi1, phi2, rho_buf,
                    b_vals, d_vals, xbasis, poisson, w, x_a, L, h, tol, max_iters,
                    record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        else
            c1h, c2h, a2_11, a2_12, a2_21, a2_22, ba1, ba2, h2,
            half_h = _low_gauss4_rkn_coeffs(T, h)
            np = length(X)
            δ = Vector{T}(undef, 2 * np)
            F! = _make_low1d_gauss4_residual!(
                X, V, X1, X2, phi1, phi2, rho_buf, b_vals, d_vals,
                xbasis, poisson, w, c1h, c2h, h2, a2_11, a2_12, a2_21, a2_22)
            nlprob = GeometricSolvers.NonlinearProblem(F!, _low_anderson_noop_jacobian!)
            opts = _low_anderson_options(T, tol, max_iters)
            solver = GeometricSolvers.init(
                nlprob, δ, GeometricSolvers.Anderson(Val(M)); options = opts)
            @inbounds for step in 1:nsteps
                record_step = diag_ev > 0 && (step % diag_ev == 0 || step == nsteps)
                need_final_phi = (step == nsteps) && (diag_ev == 0)
                for p in 1:np
                    vp = V[p]
                    δ[p] = c1h * vp
                    δ[np + p] = c2h * vp
                end
                δ_sol, st = GeometricSolvers.solve!(solver, δ)
                iters = Int(st.iterations)
                step_conv = st.code == GeometricSolvers.SUCCESS
                for p in 1:np
                    X1[p] = X[p] + δ_sol[p]
                    X2[p] = X[p] + δ_sol[np + p]
                end
                ep, ek, mom, step_g, iters, step_conv = _low_gauss4_finish!(
                    X, V, X1, X2, F1, F2, phi, phi1, phi2, rho_buf,
                    b_vals, d_vals, xbasis, poisson, w, x_a, L, h, h2, half_h,
                    ba1, ba2, iters, step_conv, record_step, need_final_phi)
                max_it_used = max(max_it_used, iters)
                all_converged &= step_conv
                step_conv || report_unconverged(
                    on_failure, step, "stopped after $iters iterations.")
                if record_step
                    rec_idx = _low_record_diag!(times, electric_energy, kinetic_energy,
                        total_energy, momentum, gauss_residual, rec_idx,
                        t0 + convert(T, step) * h, ep, ek, mom, step_g)
                end
            end
        end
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
