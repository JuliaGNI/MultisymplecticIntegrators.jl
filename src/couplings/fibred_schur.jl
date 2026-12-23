"""
    FibredSchurCoupling()

Base-potential Schur-complement coupling for a 2+1D (`t + x + v`) [`FibredSpaceTimeAnsatz`](@ref)
on a [`FibredLagrangianProblem`](@ref).

On every midpoint time slab `[t_n, t_{n+1}]`, variation with respect to the zero-mean periodic base
potential `ϕ(t, x)` enforces the exact discrete Gauss law

```math
(K_x + W_0 M_x) \\bar{\\phi} = -M_x \\dot{\\Pi} b_{v,w},
```

and eliminates `ϕ` in the `M_x`-orthonormal spatial eigenbasis via the exact per-mode Schur
complement `M_{\\mathrm{eff},m} = M_{v,w} - (b_{v,w} b_{v,w}^T) / (λ_m + W_0)` on every mode with
`λ_m > 0`. On the constant mode, `ϕ̂_m = 0` by the zero-mean condition, and the fibre streams
freely with `M_{v,w} ∂ₜΠ̂_m = p̂_m`. Because the
elimination is exact at the discrete variational level, each midpoint step preserves the discrete
Gauss law to machine precision and conserves the discrete Fowler–Kruskal–Oberman free energy for
both monotone (positive-definite) and non-monotone (symmetric-indefinite) background slope weights
`w(v)`.
"""
struct FibredSchurCoupling <: SlabCoupling end

function SpaceTimeGalerkin(ansatz::FibredSpaceTimeAnsatz,
        coupling::FibredSchurCoupling = FibredSchurCoupling();
        initial_guess::SlabInitialGuess = Continuation(),
        linear_solver::Bool = true)
    return SpaceTimeGalerkin{typeof(ansatz), typeof(coupling), typeof(initial_guess)}(
        ansatz, coupling, initial_guess, linear_solver)
end

function integrate(::FibredLagrangianProblem, ansatz::FibredSpaceTimeAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

function integrate(problem::FibredLagrangianProblem,
        method::SpaceTimeGalerkin{<:FibredSpaceTimeAnsatz, <:SlabCoupling})
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "FibredSpaceTimeAnsatz; use FibredSchurCoupling()"))
end

function _check_fibred_compatibility(problem::FibredLagrangianProblem{TP},
        ansatz::FibredSpaceTimeAnsatz{TA}) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    xspan(problem) == xspan(ansatz) || throw(ArgumentError(
        "problem xspan $(xspan(problem)) does not match ansatz xspan $(xspan(ansatz))"))
    vspan(problem) == vspan(ansatz) || throw(ArgumentError(
        "problem vspan $(vspan(problem)) does not match ansatz vspan $(vspan(ansatz))"))
    return nothing
end

# Build an orthonormal even-polynomial (v²) Krylov velocity basis V_r (Nv × r) in the velocity
# spline coefficient space. Uses plain v² (not v² w(v)), so the Krylov operator remains
# positive-definite for sign-changing two-stream slope weights w(v).
function _velocity_krylov_basis(
        Mv_id::Matrix{T}, Mv_v2_plain::Matrix{T}, r::Int) where {T <: AbstractFloat}
    nv = size(Mv_id, 1)
    F_mid = cholesky(Symmetric(Mv_id))
    Kmat = Matrix{T}(undef, nv, r)
    vcur = ones(T, nv)
    @inbounds for j in 1:r
        vcur ./= norm(vcur)
        Kmat[:, j] .= vcur
        if j < r
            vcur = F_mid \ (Mv_v2_plain * vcur)
            for l in 1:j
                col = view(Kmat, :, l)
                vcur .-= dot(col, vcur) .* col
            end
        end
    end
    return Matrix{T}(qr(Kmat).Q)
end

# Evaluate electric energy, discrete Fowler–Kruskal–Oberman free energy, max discrete Gauss
# residual, and modal base potential coefficients `phi_hat` from modal `(Pi_hat, p_hat)` stored
# column-major as `(r_dim, nx)` so each spatial mode is a unit-stride column.
# The Gauss residual is the Poisson law `λ_m ϕ̂_m + ⟨1, p̂_m⟩ = 0`, read from the momentum: on
# the constant mode (`coupled[m] == false`, `ϕ̂_m = 0`) it is the quasi-neutrality `⟨1, p̂_m⟩ = 0`.
function _fibred_observables!(
        phi_hat::Vector{T}, pidot_buf::Vector{T}, tmp_buf::Vector{T},
        Pi_hat::Matrix{T}, p_hat::Matrix{T},
        coupled::BitVector, lam::Vector{T}, W0::T, bv_r::Vector{T}, one_r::Vector{T},
        K_effs::Vector{Matrix{T}},
        F_Meff::Vector{BK}) where {T <: AbstractFloat, BK}
    ep = zero(T)
    fko = zero(T)
    max_g = zero(T)
    @inbounds for m in eachindex(coupled)
        pm = view(p_hat, :, m)
        Pim = view(Pi_hat, :, m)
        copyto!(pidot_buf, pm)
        ldiv!(F_Meff[m], pidot_buf)
        phi_m = coupled[m] ? -dot(bv_r, pidot_buf) / (lam[m] + W0) : zero(T)
        phi_hat[m] = phi_m
        max_g = max(max_g, abs(lam[m] * phi_m + dot(one_r, pm)))
        ep += T(0.5) * lam[m] * phi_m^2
        # `pidot_buf = M_effs[m] \ pm`, so `pidot_buf' * M_effs[m] * pidot_buf == dot(pidot_buf, pm)`.
        e_kin = dot(pidot_buf, pm)
        if coupled[m]
            mul!(tmp_buf, K_effs[m], Pim)
            e_pot_v = dot(Pim, tmp_buf)
        else
            e_pot_v = zero(T)
        end
        fko += T(0.5) * (e_kin + e_pot_v)
    end
    return ep, fko, max_g
end

"""
    integrate(problem::FibredLagrangianProblem,
              method::SpaceTimeGalerkin{<:FibredSpaceTimeAnsatz, FibredSchurCoupling})

Integrate a 2+1D (`t + x + v`) [`FibredLagrangianProblem`](@ref) with a
[`FibredSpaceTimeAnsatz`](@ref) and [`FibredSchurCoupling`](@ref) using the exact midpoint discrete
Euler–Lagrange slab with base-potential Schur elimination.

Returns a named tuple `(; times, electric_energy, free_energy, gauss_residual, pi_coeffs,
momentum_coeffs, phi_coeffs, dof_base, dof_fibre, dof_total)`:

- `times`: step timestamps from `timespan(problem)[1]` in steps of `timestep(problem)`, the last
  at or before `timespan(problem)[2]`.
- `electric_energy`: electrostatic field energy `½ ∫ (∂ₓϕ)² dx` at each step.
- `free_energy`: discrete Fowler–Kruskal–Oberman free energy at each step.
- `gauss_residual`: maximum over the spatial modes of the discrete Poisson residual
  `|λ_m ϕ̂_m + ⟨1, p̂_m⟩|` at each step. On the non-constant modes the `ϕ̂_m` of each step is the
  solution of this linear system, so there the residual measures the field solve and not the
  evolution; on the constant mode, where `ϕ̂_m = 0`, it is the net charge `|⟨1, p̂_m⟩|`.
- `pi_coeffs`, `momentum_coeffs`: final modal fibre coefficients `(Π̂, p̂)` of size
  `(dof_base, dof_fibre)`.
- `phi_coeffs`: final periodic B-spline coefficients of the base potential `ϕ` of length
  `dof_base`.
- `dof_base`, `dof_fibre`, `dof_total`: spatial base DOF count, velocity fibre DOF count, and
  total `(π, ϕ)` DOF count `dof_base * dof_fibre + dof_base`.
"""
function integrate(problem::FibredLagrangianProblem,
        method::SpaceTimeGalerkin{<:FibredSpaceTimeAnsatz, FibredSchurCoupling})
    a = ansatz(method)
    _check_fibred_compatibility(problem, a)
    return _integrate_fibred(problem, a)
end

function _integrate_fibred(problem::FibredLagrangianProblem{T},
        a::FibredSpaceTimeAnsatz{T}) where {T <: AbstractFloat}
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))

    # Spatial periodic B-spline mass and stiffness matrices
    xq = a.xquadrature
    Φx0 = Matrix{T}(basis_values(xq, 0))
    Φx1 = Matrix{T}(basis_values(xq, 1))
    xs = quadrature_nodes(xq)
    wx = quadrature_weights(xq)
    Mx = Matrix{T}(Symmetric(Φx0 * Diagonal(wx) * Φx0'))
    Kx = Matrix{T}(Symmetric(Φx1 * Diagonal(wx) * Φx1'))
    nx = size(Mx, 1)

    # Velocity fibre B-spline weighted mass matrices (factor 2 for even parity on [-Vmax, Vmax])
    vq = a.vquadrature
    Φv0 = Matrix{T}(basis_values(vq, 0))
    vs = quadrature_nodes(vq)
    wv2 = T(2) .* quadrature_weights(vq)
    p = parameters(problem)
    w_vals = T[convert(T, problem.weight(v, p)) for v in vs]
    wv_w = wv2 .* w_vals
    wv_v2w = wv_w .* (vs .^ 2)

    Mv_w = Matrix{T}(Symmetric(Φv0 * Diagonal(wv_w) * Φv0'))
    Mv_v2 = Matrix{T}(Symmetric(Φv0 * Diagonal(wv_v2w) * Φv0'))
    bv_w = Vector{T}(Φv0 * wv_w)
    W0 = sum(wv_w)
    Mv_id = Matrix{T}(Symmetric(Φv0 * Diagonal(wv2) * Φv0'))
    nv_full = size(Mv_w, 1)

    # Diagonalise (Kx, Mx) once: U' Mx U = I, U' Kx U = Diagonal(lam)
    ev = eigen(Symmetric(Kx), Symmetric(Mx))
    lam = max.(Vector{T}(ev.values), zero(T))
    U = Matrix{T}(ev.vectors)
    lam_max = maximum(lam)
    lam_tol = T(100) * eps(T) * max(one(T), lam_max)

    # ϕ has zero mean, so ϕ̂_m = 0 on the constant mode (λ_m = 0): its fibre streams freely
    # with M_{v,w} ∂ₜΠ̂_m = p̂_m, and every other mode couples to ϕ̂_m through the Schur complement.
    coupled = lam .> lam_tol
    any(coupled) || throw(ArgumentError("spatial stiffness matrix has no non-zero modes"))

    # Optional variational Galerkin velocity-fibre subspace V_r
    r_dim = a.velocity_rank
    use_reduced = r_dim < nv_full
    if use_reduced
        Mv_v2_plain = Matrix{T}(Symmetric(Φv0 * Diagonal(wv2 .* (vs .^ 2)) * Φv0'))
        V_r = _velocity_krylov_basis(Mv_id, Mv_v2_plain, r_dim)
    else
        V_r = Matrix{T}(undef, 0, 0)
    end

    # Project initial data onto modal x × velocity fibre space
    qx = length(xs)
    qv = length(vs)
    P0_quad = Matrix{T}(undef, qx, qv)
    Q0_quad = Matrix{T}(undef, qx, qv)
    @inbounds for j in 1:qv
        vj = vs[j]
        for i in 1:qx
            xi = xs[i]
            P0_quad[i, j] = convert(T, problem.pi_init(xi, vj, p))
            Q0_quad[i, j] = convert(T, problem.q_init(xi, vj, p))
        end
    end
    Ut_Φx_wx = (U' * Φx0) * Diagonal(wx)
    if use_reduced
        Mv_id_r = Matrix{T}(Symmetric(V_r' * Mv_id * V_r))
        Pi_rhs = Ut_Φx_wx * P0_quad * (Diagonal(wv2) * (Φv0' * V_r))
        Pi_hat = Matrix{T}(transpose(Pi_rhs / Mv_id_r))
        p_hat = Matrix{T}(transpose(Ut_Φx_wx * Q0_quad * (Diagonal(wv_w) * (Φv0' * V_r))))
        bv_r = Vector{T}(V_r' * bv_w)
        # The Krylov basis starts at the constant function, so V_r V_rᵀ 1 = 1
        one_r = Vector{T}(V_r' * ones(T, nv_full))
        Mv_w_r = Matrix{T}(Symmetric(V_r' * Mv_w * V_r))
        Mv_v2_r = Matrix{T}(Symmetric(V_r' * Mv_v2 * V_r))
    else
        Pi_rhs = Ut_Φx_wx * P0_quad * (Diagonal(wv2) * Φv0')
        Pi_hat = Matrix{T}(transpose(Pi_rhs / Mv_id))
        p_hat = Matrix{T}(transpose(Ut_Φx_wx * Q0_quad * (Diagonal(wv_w) * Φv0')))
        bv_r = bv_w
        one_r = ones(T, nv_full)
        Mv_w_r = Mv_w
        Mv_v2_r = Mv_v2
    end

    # Precompute per-mode Schur-complement operators and Bunch–Kaufman factorisations
    M_effs = Vector{Matrix{T}}(undef, nx)
    K_effs = Vector{Matrix{T}}(undef, nx)
    B_step = Vector{Matrix{T}}(undef, nx)
    bv_outer = bv_r * bv_r'
    inv_h = inv(h)
    half_h = T(0.5) * h
    quarter_h = T(0.25) * h
    denom_tol = T(100) * eps(T) * max(one(T), lam_max, abs(W0))

    @inbounds for m in 1:nx
        if coupled[m]
            denom = lam[m] + W0
            abs(denom) > denom_tol || throw(ArgumentError(
                "singular Poisson Schur complement at spatial mode $m: λ_m + W₀ = $denom"))
            M_m = Matrix{T}(Symmetric(Mv_w_r .- bv_outer ./ denom))
            K_m = lam[m] .* Mv_v2_r
        else
            M_m = copy(Mv_w_r)
            K_m = zeros(T, r_dim, r_dim)
        end
        M_effs[m] = M_m
        K_effs[m] = K_m
        B_step[m] = Matrix{T}(Symmetric(inv_h .* M_m .- quarter_h .* K_m))
    end
    F_step = [bunchkaufman(Symmetric(inv_h .* M_effs[m] .+ quarter_h .* K_effs[m]))
              for m in 1:nx]
    F_Meff = [bunchkaufman(Symmetric(M_effs[m])) for m in 1:nx]

    # Time-stepping loop with preallocated per-mode buffers
    times = Vector{T}(undef, nsteps + 1)
    electric_energy = Vector{T}(undef, nsteps + 1)
    free_energy = Vector{T}(undef, nsteps + 1)
    gauss_residual = Vector{T}(undef, nsteps + 1)
    phi_hat = zeros(T, nx)
    pidot_buf = Vector{T}(undef, r_dim)
    P1_buf = Vector{T}(undef, r_dim)
    tmp_buf = Vector{T}(undef, r_dim)

    times[1] = t0
    electric_energy[1], free_energy[1], gauss_residual[1] = _fibred_observables!(
        phi_hat, pidot_buf, tmp_buf, Pi_hat, p_hat, coupled, lam, W0, bv_r, one_r,
        K_effs, F_Meff)

    @inbounds for step in 1:nsteps
        for m in 1:nx
            P_m = view(Pi_hat, :, m)
            p_m = view(p_hat, :, m)
            # P1 = A_m \ (B_m * P0 + p0)
            mul!(P1_buf, B_step[m], P_m)
            axpy!(one(T), p_m, P1_buf)
            ldiv!(F_step[m], P1_buf)
            # From A_m P1 = B_m P0 + p0, p1 = p0 - (h/2) * K_m * (P0 + P1) (unchanged when K_m = 0).
            if coupled[m]
                for j in 1:r_dim
                    tmp_buf[j] = P_m[j] + P1_buf[j]
                end
                mul!(p_m, K_effs[m], tmp_buf, -half_h, one(T))
            end
            copyto!(P_m, P1_buf)
        end
        times[step + 1] = t0 + convert(T, step) * h
        electric_energy[step + 1], free_energy[step + 1],
        gauss_residual[step + 1] = _fibred_observables!(
            phi_hat, pidot_buf, tmp_buf, Pi_hat, p_hat, coupled, lam, W0, bv_r, one_r,
            K_effs, F_Meff)
    end

    phi_coeffs = U * phi_hat
    return (;
        times,
        electric_energy,
        free_energy,
        gauss_residual,
        pi_coeffs = Matrix{T}(transpose(Pi_hat)),
        momentum_coeffs = Matrix{T}(transpose(p_hat)),
        phi_coeffs,
        dof_base = nx,
        dof_fibre = r_dim,
        dof_total = nx * r_dim + nx)
end
