using ForwardDiff
using GeometricBase: AlgebraicVariable, State, TimeVariable, interface_violations,
                     parameters, timespan, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, history,
                                initial_guess!, integrate_step!, nlsolution, reset!,
                                residual!, solutionstep, solver, update!
using GeometricSolvers
using GeometricSolutions: GeometricSolution
using LinearAlgebra: I, norm, transpose
using SparseArrays: SparseMatrixCSC
using MultisymplecticIntegrators
using MultisymplecticIntegrators: AutoForwardDiff, _ms_box_subspaces,
                                  has_roundoff_bound, point_parameters,
                                  roundoff_bound, slab_sparsity_pattern, top_trace
using Symbolics
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")

struct _MRKZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MRKZeroBasedVector) = (length(v.data),)
Base.axes(v::_MRKZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::_MRKZeroBasedVector, i::Int) = v.data[i + 1]
Base.setindex!(v::_MRKZeroBasedVector, val, i::Int) = (v.data[i + 1] = val)

struct _MRKZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(m::_MRKZeroBasedMatrix) = size(m.data)
Base.axes(m::_MRKZeroBasedMatrix) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.getindex(m::_MRKZeroBasedMatrix, i::Int, j::Int) = m.data[i + 1, j + 1]

function _mrk_regrid_problem(base::MultisymplecticPDEProblem{T};
        timespan = base.timespan, timestep = base.timestep,
        xspan = base.xspan, xstep = base.xstep,
        ics_function = base.ics_function, forcing = base.forcing) where {T}
    return MultisymplecticPDEProblem(base.K, base.L, hamiltonian(base);
        D = base.D, bc = spatial_bc(base), ics_function = ics_function,
        bcs_function = base.bcs_function, solutions = base.solutions,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = parameters(base), forcing = forcing)
end

function _mrk_rotation_3(::Type{T}) where {T <: AbstractFloat}
    c1, s1 = cos(T(7) / 10), sin(T(7) / 10)
    c2, s2 = cos(T(11) / 10), sin(T(11) / 10)
    c3, s3 = cos(T(4) / 10), sin(T(4) / 10)
    R1 = T[one(T) zero(T) zero(T); zero(T) c1 -s1; zero(T) s1 c1]
    R2 = T[c2 zero(T) s2; zero(T) one(T) zero(T); -s2 zero(T) c2]
    R3 = T[c3 -s3 zero(T); s3 c3 zero(T); zero(T) zero(T) one(T)]
    return R3 * R2 * R1
end

const _MRK_ROTATED_WAVE_H = let
    z_vars = [Symbolics.variable(:zmrk, i) for i in 1:3]
    csym = Symbolics.variable(:c)
    q_vars = [Symbolics.variable(Symbol("qm_$(i)_$(j)")) for i in 1:3, j in 1:3]
    p_expr = q_vars[1, 2] * z_vars[1] + q_vars[2, 2] * z_vars[2] + q_vars[3, 2] * z_vars[3]
    pi_expr = q_vars[1, 3] * z_vars[1] + q_vars[2, 3] * z_vars[2] + q_vars[3, 3] * z_vars[3]
    S_expr = (p_expr^2 - pi_expr^2 / csym^2) / 2
    pnames = (:c, (Symbol("qm_$(i)_$(j)") for i in 1:3 for j in 1:3)...)
    pvals = (0.7, (i == j ? 1.0 : 0.0 for i in 1:3 for j in 1:3)...)
    MultisymplecticHamiltonian(S_expr, z_vars; params = NamedTuple{pnames}(pvals))
end

const _MRK_XDEP_WAVE_H = let
    u_s, p_s, pi_s = Symbolics.variable(:um), Symbolics.variable(:pm),
    Symbolics.variable(:πm)
    c_s, x_s = Symbolics.variable(:c), Symbolics.variable(:x)
    S_expr = (p_s^2 - pi_s^2 / c_s^2) / 2 + (1 + (3 // 10) * sin(2 * x_s)) * u_s^2 / 2
    MultisymplecticHamiltonian(S_expr, [u_s, p_s, pi_s]; params = (c = 0.7, x = 0.0))
end

const _MRK_HARMONIC_ODE_H = let
    q_s, p_s = Symbolics.variable(:qm), Symbolics.variable(:pm)
    MultisymplecticHamiltonian((q_s^2 + p_s^2) / 2, [q_s, p_s])
end

function _mrk_rotated_wave(::Type{T}; timespan = (zero(T), T(3) / 10),
        timestep = T(1) / 20, xspan = (zero(T), one(T)), xstep = one(T) / 8,
        c_val = T(7) / 10) where {T <: AbstractFloat}
    base = Wave.multisymplectic_problem(; T = T, bc = :periodic,
        params = (c = c_val, A1 = T(7) / 10, A2 = T(3) / 10, B1 = T(2) / 5,
            B2 = -T(1) / 5, l = xspan[2] - xspan[1]),
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep)
    Q = _mrk_rotation_3(T)
    K_rot = Q * base.K * transpose(Q)
    L_rot = Q * base.L * transpose(Q)
    pnames = (:c, (Symbol("qm_$(i)_$(j)") for i in 1:3 for j in 1:3)...)
    pvals = (c_val, (Q[i, j] for i in 1:3 for j in 1:3)...)
    params_rot = NamedTuple{pnames}(pvals)
    ics_rot = (x, p) -> begin
        Z0 = base.ics_function(x, parameters(base))
        Z0 * transpose(Q)
    end
    prob_rot = MultisymplecticPDEProblem(K_rot, L_rot, _MRK_ROTATED_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_rot,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = params_rot)
    return base, prob_rot, Q
end

function _mrk_forced_wave(::Type{T}; timespan = (T(3) / 10, T(7) / 10),
        timestep = T(1) / 20, xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 16,
        c_val = T(7) / 10) where {T <: AbstractFloat}
    Lx = xspan[2] - xspan[1]
    k = 2 * T(π) / Lx
    ω = T(13) / 10
    # Manufactured periodic solution with all 3 forcing components nonzero:
    # u = sin(k*(x - xa) - ω*t) + 0.3*cos(2*k*(x - xa) + ω*t)
    # p = 0.8*cos(k*(x - xa) - ω*t) - 0.25*sin(2*k*(x - xa) + ω*t)
    # π = -0.6*cos(k*(x - xa) - ω*t) + 0.35*sin(2*k*(x - xa) + ω*t)
    xa = xspan[1]
    u_fn(t, x) = sin(k * (x - xa) - ω * t) + (T(3) / 10) * cos(2 * k * (x - xa) + ω * t)
    ut_fn(t, x) = -ω * cos(k * (x - xa) - ω * t) -
                  (T(3) / 10) * ω * sin(2 * k * (x - xa) + ω * t)
    ux_fn(t, x) = k * cos(k * (x - xa) - ω * t) -
                  (T(3) / 5) * k * sin(2 * k * (x - xa) + ω * t)
    p_fn(t, x) = (T(4) / 5) * cos(k * (x - xa) - ω * t) -
                 (T(1) / 4) * sin(2 * k * (x - xa) + ω * t)
    pt_fn(t, x) = (T(4) / 5) * ω * sin(k * (x - xa) - ω * t) -
                  (T(1) / 4) * ω * cos(2 * k * (x - xa) + ω * t)
    pi_fn(t, x) = -(T(3) / 5) * cos(k * (x - xa) - ω * t) +
                  (T(7) / 20) * sin(2 * k * (x - xa) + ω * t)
    pix_fn(t, x) = (T(3) / 5) * k * sin(k * (x - xa) - ω * t) +
                   (T(7) / 10) * k * cos(2 * k * (x - xa) + ω * t)

    base = Wave.multisymplectic_problem(; T = T, bc = :periodic,
        params = (c = c_val, A1 = one(T), A2 = zero(T), B1 = zero(T), B2 = zero(T), l = Lx),
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep)
    # K z_t + L z_x = [-p_t - π_x, u_t, u_x], ∇S = [0, p, -π / c^2]
    forcing_fn = (t, x, params) -> (
        -pt_fn(t, x) - pix_fn(t, x),
        ut_fn(t, x) - p_fn(t, x),
        ux_fn(t, x) + pi_fn(t, x) / params.c^2
    )
    ics_fn = (xs, params) -> begin
        t0 = timespan[1]
        M = Matrix{T}(undef, length(xs), 3)
        for (j, xj) in enumerate(xs)
            M[j, 1] = u_fn(t0, xj)
            M[j, 2] = p_fn(t0, xj)
            M[j, 3] = pi_fn(t0, xj)
        end
        M
    end
    sol_fn = (t, xs, params) -> begin
        N = length(xs)
        out = Vector{T}(undef, 3 * N)
        for (j, xj) in enumerate(xs)
            out[j] = u_fn(t, xj)
            out[N + j] = p_fn(t, xj)
            out[2 * N + j] = pi_fn(t, xj)
        end
        out
    end
    prob = MultisymplecticPDEProblem(base.K, base.L, hamiltonian(base);
        D = 1, bc = :periodic, ics_function = ics_fn, solutions = sol_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = parameters(base), forcing = forcing_fn)
    return prob
end

function _mrk_xdep_wave(::Type{T}; timespan = (zero(T), T(2) / 10),
        timestep = T(1) / 20, xspan = (zero(T), 2 * T(π)), xstep = 2 * T(π) / 8,
        c_val = T(7) / 10) where {T <: AbstractFloat}
    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 -1; 0 0 0; 1 0 0]
    ics_fn = (xs, p) -> begin
        M = Matrix{T}(undef, length(xs), 3)
        for (j, xj) in enumerate(xs)
            M[j, 1] = sin(xj) + (T(3) / 10) * cos(2 * xj)
            M[j, 2] = (T(2) / 5) * cos(xj) - (T(1) / 5) * sin(2 * xj)
            M[j, 3] = -p.c^2 * (cos(xj) - (T(3) / 5) * sin(2 * xj))
        end
        M
    end
    return MultisymplecticPDEProblem(K, L, _MRK_XDEP_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = (c = c_val, x = zero(T)))
end

function _mrk_ode_problem(::Type{T}; timespan = (zero(T), T(4) / 10),
        timestep = T(1) / 20, xspan = (zero(T), one(T)),
        xstep = one(T) / 4) where {T <: AbstractFloat}
    K = T[0 -1; 1 0]
    L = zeros(T, 2, 2)
    ics_fn = (xs, p) -> begin
        M = Matrix{T}(undef, length(xs), 2)
        for (j, xj) in enumerate(xs)
            M[j, 1] = cos(2 * T(π) * xj) + T(3) / 10
            M[j, 2] = sin(2 * T(π) * xj) - T(1) / 5
        end
        M
    end
    sol_fn = (t, xs, p) -> begin
        N = length(xs)
        out = Vector{T}(undef, 2 * N)
        ct, st = cos(t), sin(t)
        for (j, xj) in enumerate(xs)
            q0 = cos(2 * T(π) * xj) + T(3) / 10
            p0 = sin(2 * T(π) * xj) - T(1) / 5
            # K z_t = [-p_t, q_t] = ∇S = [q, p] -> q_t = p, p_t = -q
            out[j] = q0 * ct + p0 * st
            out[N + j] = -q0 * st + p0 * ct
        end
        out
    end
    return MultisymplecticPDEProblem(K, L, _MRK_HARMONIC_ODE_H;
        D = 1, bc = :periodic, ics_function = ics_fn, solutions = sol_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep)
end

# Textbook Gauss–Legendre Butcher tableaus (S = 1, 2) for independent oracle checks.
function _oracle_gauss_tableau(::Type{T}, s::Int) where {T <: AbstractFloat}
    if s == 1
        return T[T(1) / 2;;], T[one(T)], T[T(1) / 2]
    elseif s == 2
        s3 = sqrt(T(3)) / T(6)
        a = T[(T(1) / 4) (T(1) / 4 - s3); (T(1) / 4 + s3) (T(1) / 4)]
        b = T[T(1) / 2, T(1) / 2]
        c = T[T(1) / 2 - s3, T(1) / 2 + s3]
        return a, b, c
    end
    error("oracle supports s ∈ (1, 2), got $s")
end

# Textbook Lobatto IIIA–IIIB Butcher tableaus (S = 2, 3) for independent oracle checks.
function _oracle_lobatto_tableau(::Type{T}, s::Int) where {T <: AbstractFloat}
    if s == 2
        aA = T[0 0; T(1) / 2 T(1) / 2]
        aB = T[T(1) / 2 0; T(1) / 2 0]
        b = T[T(1) / 2, T(1) / 2]
        c = T[zero(T), one(T)]
        return aA, aB, b, c
    elseif s == 3
        aA = T[0 0 0;
               T(5) / 24 T(1) / 3 -T(1) / 24;
               T(1) / 6 T(2) / 3 T(1) / 6]
        aB = T[T(1) / 6 -T(1) / 6 0;
               T(1) / 6 T(1) / 3 0;
               T(1) / 6 T(5) / 6 0]
        b = T[T(1) / 6, T(2) / 3, T(1) / 6]
        c = T[zero(T), T(1) / 2, one(T)]
        return aA, aB, b, c
    end
    error("oracle supports s ∈ (2, 3), got $s")
end

# Independent 1-step residual oracle for `GaussLegendreMRK`: directly evaluates the RK stage
# equations and spatial face continuity from the solved stage vector `x` without calling `residual!`.
function _independent_gauss_mrk_residual(prob::MultisymplecticPDEProblem{T},
        method::GaussLegendreMRK{S, R}, x::AbstractVector{T},
        a0::Array{T, 3}, t0::T) where {T <: AbstractFloat, S, R}
    Q_K, Q_L, K_tilde, L_tilde = _ms_box_subspaces(prob, "oracle")
    at, _, ct = _oracle_gauss_tableau(T, S)
    ax, bx, cx = _oracle_gauss_tableau(T, R)
    at_inv = inv(at)
    ax_inv = inv(ax)
    bet_x = vec(transpose(bx) * ax_inv)
    grid = collect(xgrid(prob))
    N = length(grid)
    n = state_dim(prob)
    r_K = size(Q_K, 2)
    r_L = size(Q_L, 2)
    dt = timestep(prob)
    dx = (xspan(prob)[2] - xspan(prob)[1]) / T(N)
    bs = S * R * n + S * r_L
    res = zeros(T, N * bs)
    H = hamiltonian(prob)
    params = parameters(prob)
    for j in 1:N
        off = (j - 1) * bs
        j_next = mod1(j + 1, N)
        off_next = (j_next - 1) * bs
        for i in 1:S, m in 1:R

            z_off = off + ((i - 1) * R + (m - 1)) * n
            Z_jim = [x[z_off + k] for k in 1:n]
            x_jm = R == 1 ? grid[j] : grid[j] + cx[m] * dx
            g = gradient_S(H, Z_jim, point_parameters(params, x_jm))
            k_jim = zeros(T, r_K)
            for ip in 1:S
                zip_off = off + ((ip - 1) * R + (m - 1)) * n
                Z_jipm = [x[zip_off + k] for k in 1:n]
                k_jim .+= (at_inv[i, ip] / dt) .* (transpose(Q_K) * Z_jipm .- a0[:, m, j])
            end
            l_jim = zeros(T, r_L)
            if r_L > 0
                b_ji = [x[off + S * R * n + (i - 1) * r_L + q] for q in 1:r_L]
                for mp in 1:R
                    zmp_off = off + ((i - 1) * R + (mp - 1)) * n
                    Z_jimp = [x[zmp_off + k] for k in 1:n]
                    l_jim .+= (ax_inv[m, mp] / dx) .* (transpose(Q_L) * Z_jimp .- b_ji)
                end
            end
            r_pde = Q_K * (K_tilde * k_jim) .+ Q_L * (L_tilde * l_jim) .- g
            if prob.forcing !== nothing
                fv = prob.forcing(t0 + ct[i] * dt, x_jm, params)
                for k in 1:n
                    r_pde[k] -= convert(T, fv[k])
                end
            end
            for k in 1:n
                res[z_off + k] = r_pde[k]
            end
        end
        if r_L > 0
            for i in 1:S
                b_off = off + S * R * n + (i - 1) * r_L
                bn_off = off_next + S * R * n + (i - 1) * r_L
                b_ji = [x[b_off + q] for q in 1:r_L]
                b_jni = [x[bn_off + q] for q in 1:r_L]
                rf = b_jni .- b_ji
                for mp in 1:R
                    zmp_off = off + ((i - 1) * R + (mp - 1)) * n
                    Z_jimp = [x[zmp_off + k] for k in 1:n]
                    rf .-= bet_x[mp] .* (transpose(Q_L) * Z_jimp .- b_ji)
                end
                for q in 1:r_L
                    res[b_off + q] = rf[q] / dx
                end
            end
        end
    end
    return res
end

# Independent 1-step residual oracle for `LobattoIIIAIIIBMRK` on canonical Wave / SineGordon
# (`K = [0 -1 0; 1 0 0; 0 0 0]`, `L = [0 0 -1; 0 0 0; 1 0 0]`): uses explicit textbook Lobatto
# IIIA/IIIB tableaus and explicit canonical splittings (no calls to `_tableau_lobatto` or
# `_resolve_lobatto_splittings`), decoding the solved unknown vector into physical `(u, p, π)`
# variables after verifying the cache's splitting factorization against canonical `(K_plus, L_plus)`.
function _independent_lobatto_mrk_residual(prob::MultisymplecticPDEProblem{T},
        method::LobattoIIIAIIIBMRK{S, R}, c, x::AbstractVector{T},
        a0::Matrix{T}, t0::T) where {T <: AbstractFloat, S, R}
    Kp_canon = T[0 -1 0; 0 0 0; 0 0 0]
    Lp_canon = T[0 0 -1; 0 0 0; 0 0 0]
    @test maximum(abs, c.U_K * c.C_K * transpose(c.V_K) .- Kp_canon) ≤ T(32) * eps(T)
    @test maximum(abs, c.U_L * c.C_L * transpose(c.V_L) .- Lp_canon) ≤ T(32) * eps(T)
    @test maximum(abs, transpose(c.W_L) * c.W_L .- Matrix{T}(I, 2, 2)) ≤ T(32) * eps(T)
    @test maximum(abs, transpose(c.W_L) * c.V_L) ≤ T(32) * eps(T)

    atA, atB, _, ct = _oracle_lobatto_tableau(T, S)
    axA, axB, bx, cx = _oracle_lobatto_tableau(T, R)
    grid = collect(xgrid(prob))
    N = length(grid)
    M = N * (R - 1)
    dt = timestep(prob)
    dx = (xspan(prob)[2] - xspan(prob)[1]) / T(N)
    node_idx(j, m) = m == R ? (mod1(j + 1, N) - 1) * (R - 1) + 1 : (j - 1) * (R - 1) + m
    st_iq = 5  # n + 2 * p_K = 3 + 2
    off_bP = S * M * st_iq
    idx_iq(i, q) = ((q - 1) * S + (i - 1)) * st_iq
    idx_bP(j, i) = off_bP + ((j - 1) * S + (i - 1))

    # Decode physical `(u, p, ku, kp, lpi)` at each shared node `(i, q)` and `bpi` at cell left face.
    u_iq = Matrix{T}(undef, S, M)
    p_iq = Matrix{T}(undef, S, M)
    ku_iq = Matrix{T}(undef, S, M)
    kp_iq = Matrix{T}(undef, S, M)
    lpi_iq = Matrix{T}(undef, S, M)
    u0_q = Vector{T}(undef, M)
    p0_q = Vector{T}(undef, M)
    for q in 1:M
        u0_q[q] = (c.U_K * a0[1:1, q])[1]
        p0_q[q] = (c.V_K * a0[2:2, q])[2]
        for i in 1:S
            base = idx_iq(i, q)
            w_phys = c.W_L * [x[base + 1], x[base + 2]]
            u_iq[i, q] = w_phys[1]
            p_iq[i, q] = w_phys[2]
            ku_iq[i, q] = (c.U_K * [x[base + 3]])[1]
            kp_iq[i, q] = (c.V_K * [x[base + 4]])[2]
            lpi_iq[i, q] = (c.V_L * [x[base + 5]])[3]
        end
    end
    bpi_ji = Matrix{T}(undef, S, N)
    for j in 1:N, i in 1:S

        bpi_ji[i, j] = (c.V_L * [x[idx_bP(j, i) + 1]])[3]
    end

    H = hamiltonian(prob)
    params = parameters(prob)
    g1_acc = zeros(T, S, M)
    g2_acc = zeros(T, S, M)
    g_cnt = zeros(Int, M)
    lu_cell = zeros(T, R, S, N)

    for j in 1:N, i in 1:S

        ti = t0 + ct[i] * dt
        for m in 1:R
            q = node_idx(j, m)
            pi_ijm = bpi_ji[i, j]
            for mp in 1:R
                pi_ijm += dx * axB[m, mp] * lpi_iq[i, node_idx(j, mp)]
            end
            Z_ijm = T[u_iq[i, q], p_iq[i, q], pi_ijm]
            xm = grid[j] + cx[m] * dx
            g = gradient_S(H, Z_ijm, point_parameters(params, xm))
            if prob.forcing !== nothing
                fv = prob.forcing(ti, xm, params)
                for k in 1:3
                    g[k] += convert(T, fv[k])
                end
            end
            # Canonical π-row: u_x = ∂S/∂π + f_3
            lu_cell[m, i, j] = g[3]
            g1_acc[i, q] += g[1]
            g2_acc[i, q] += g[2]
            if i == 1
                g_cnt[q] += 1
            end
        end
    end

    res = T[]
    for q in 1:M
        inv_cnt = inv(T(g_cnt[q]))
        for i in 1:S
            # Canonical u-row: -p_t - π_x = ∂S/∂u + f_1; p-row: u_t = ∂S/∂p + f_2
            push!(res, -kp_iq[i, q] - lpi_iq[i, q] - g1_acc[i, q] * inv_cnt)
            push!(res, ku_iq[i, q] - g2_acc[i, q] * inv_cnt)
            # Time Lobatto IIIA (u) and IIIB (p)
            ru = u_iq[i, q] - u0_q[q]
            rp = p_iq[i, q] - p0_q[q]
            for ip in 1:S
                ru -= dt * atA[i, ip] * ku_iq[ip, q]
                rp -= dt * atB[i, ip] * kp_iq[ip, q]
            end
            push!(res, ru)
            push!(res, rp)
        end
    end
    for j in 1:N, i in 1:S

        q1 = node_idx(j, 1)
        for m in 2:R
            qm = node_idx(j, m)
            ru_x = u_iq[i, qm] - u_iq[i, q1]
            for mp in 1:R
                ru_x -= dx * axA[m, mp] * lu_cell[mp, i, j]
            end
            push!(res, ru_x)
        end
        j_next = mod1(j + 1, N)
        r_bpi = bpi_ji[i, j_next] - bpi_ji[i, j]
        for mp in 1:R
            r_bpi -= dx * bx[mp] * lpi_iq[i, node_idx(j, mp)]
        end
        push!(res, r_bpi)
    end
    return res
end

@testset "Multisymplectic RK schemes" begin
    @testset "Constructors, equality, interface, and guards" begin
        g_def = GaussLegendreMRK()
        @test g_def isa SpaceTimeMethod
        @test g_def.s == 2 && g_def.r == 2
        @test g_def == GaussLegendreMRK(2)
        @test g_def == GaussLegendreMRK(2, 2)
        @test g_def == GaussLegendreMRK(; s = 2, r = 2)
        @test hash(g_def) == hash(GaussLegendreMRK(2, 2))
        @test GaussLegendreMRK(1, 2) != GaussLegendreMRK(2, 1)
        @test has_roundoff_bound(g_def)
        @test isempty(interface_violations(g_def))
        @test isempty(interface_violations(GaussLegendreMRK(1, 1)))

        @test_throws r"^ArgumentError: GaussLegendreMRK: s must not be Bool" GaussLegendreMRK(true)
        @test_throws r"^ArgumentError: GaussLegendreMRK: r must not be Bool" GaussLegendreMRK(2, false)
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer in 1:16" GaussLegendreMRK(0)
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer in 1:16" GaussLegendreMRK(-2)
        @test_throws r"^ArgumentError: GaussLegendreMRK: r must be an integer in 1:16" GaussLegendreMRK(2, 0)
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer in 1:16" GaussLegendreMRK(1.5)
        @test_throws r"^ArgumentError: GaussLegendreMRK: r must be an integer in 1:16" GaussLegendreMRK(;
            s = 2, r = "2")
        # Upper stage-count boundary (construction only — no solve at s = r = 16)
        g16 = GaussLegendreMRK(16, 16)
        @test g16.s == 16 && g16.r == 16
        for bad_hi in (17, Int(1) << 32, typemax(Int), big(10)^50)
            @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer in 1:16" GaussLegendreMRK(
                bad_hi, 2)
            @test_throws r"^ArgumentError: GaussLegendreMRK: r must be an integer in 1:16" GaussLegendreMRK(
                2, bad_hi)
        end

        l_def = LobattoIIIAIIIBMRK()
        @test l_def isa SpaceTimeMethod
        @test l_def.s == 2 && l_def.r == 2
        @test l_def.K_plus === nothing && l_def.L_plus === nothing
        @test l_def == LobattoIIIAIIIBMRK(2)
        @test l_def == LobattoIIIAIIIBMRK(2, 2)
        @test l_def == LobattoIIIAIIIBMRK(2, 2, nothing, nothing)
        @test l_def == LobattoIIIAIIIBMRK(; s = 2, r = 2)
        @test hash(l_def) == hash(LobattoIIIAIIIBMRK(2, 2))
        @test LobattoIIIAIIIBMRK(2, 3) != LobattoIIIAIIIBMRK(3, 2)
        @test has_roundoff_bound(l_def)
        @test isempty(interface_violations(l_def))
        @test isempty(interface_violations(LobattoIIIAIIIBMRK(3, 3)))

        # Copy protection on both keyword and positional constructors
        Kp_mut = [0.0 -1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
        Lp_mut = [0.0 0.0 -1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
        m_kw = LobattoIIIAIIIBMRK(; s = 2, r = 2, K_plus = Kp_mut, L_plus = Lp_mut)
        m_pos = LobattoIIIAIIIBMRK(2, 2, Kp_mut, Lp_mut)
        Kp_mut[1, 2] = 99.0
        Lp_mut[1, 3] = -99.0
        @test m_kw.K_plus[1, 2] == -1.0
        @test m_kw.L_plus[1, 3] == -1.0
        @test m_pos.K_plus[1, 2] == -1.0
        @test m_pos.L_plus[1, 3] == -1.0

        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must not be Bool" LobattoIIIAIIIBMRK(true)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: r must not be Bool" LobattoIIIAIIIBMRK(2, false)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must be an integer in 2:16" LobattoIIIAIIIBMRK(1)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: r must be an integer in 2:16" LobattoIIIAIIIBMRK(
            2, 1)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must be an integer in 2:16" LobattoIIIAIIIBMRK(2.5)
        # Upper stage-count boundary (construction only — no solve at s = r = 16)
        l16 = LobattoIIIAIIIBMRK(16, 16)
        @test l16.s == 16 && l16.r == 16
        for bad_hi in (17, Int(1) << 32, typemax(Int), big(10)^50)
            @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must be an integer in 2:16" LobattoIIIAIIIBMRK(
                bad_hi, 2)
            @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: r must be an integer in 2:16" LobattoIIIAIIIBMRK(
                2, bad_hi)
        end
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must be a square real matrix or nothing" LobattoIIIAIIIBMRK(;
            K_plus = [1.0, 2.0])
        @test_throws r"^DimensionMismatch: LobattoIIIAIIIBMRK: K_plus must be square" LobattoIIIAIIIBMRK(;
            K_plus = zeros(2, 3))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must be non-empty" LobattoIIIAIIIBMRK(;
            K_plus = zeros(0, 0))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must have a concrete real element type" LobattoIIIAIIIBMRK(;
            K_plus = Matrix{Real}(zeros(2, 2)))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: Bool entries are not supported" LobattoIIIAIIIBMRK(;
            K_plus = falses(2, 2))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: expected real numeric entries" LobattoIIIAIIIBMRK(;
            K_plus = zeros(ComplexF64, 2, 2))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must not contain Dual entries" LobattoIIIAIIIBMRK(;
            K_plus = fill(ForwardDiff.Dual(0.0, 1.0), 2, 2))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must contain only finite entries" LobattoIIIAIIIBMRK(;
            K_plus = [NaN 0.0; 0.0 0.0])
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: L_plus must contain only finite entries" LobattoIIIAIIIBMRK(;
            L_plus = [Inf 0.0; 0.0 0.0])
        @test_throws r"^ArgumentError: offset arrays are not supported" LobattoIIIAIIIBMRK(;
            K_plus = _MRKZeroBasedMatrix(zeros(2, 2)))

        # Problem / cache / residual / forcing guards for both methods
        prob_dir = Wave.multisymplectic_problem(; bc = :dirichlet,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
        @test_throws r"^ArgumentError: GaussLegendreMRK on MultisymplecticPDEProblem requires bc === :periodic" GeometricIntegrator(
            prob_dir, GaussLegendreMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK on MultisymplecticPDEProblem requires bc === :periodic" GeometricIntegrator(
            prob_dir, LobattoIIIAIIIBMRK())

        prob_wave = Wave.multisymplectic_problem(; bc = :periodic,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
        prob_zeroK = MultisymplecticPDEProblem(
            zeros(3, 3), prob_wave.L, hamiltonian(prob_wave);
            D = 1, bc = :periodic, ics_function = prob_wave.ics_function,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25,
            params = parameters(prob_wave))
        @test_throws r"^ArgumentError: GaussLegendreMRK on MultisymplecticPDEProblem requires a nonzero time structure matrix K" GeometricIntegrator(
            prob_zeroK, GaussLegendreMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK on MultisymplecticPDEProblem requires a nonzero time structure matrix K" GeometricIntegrator(
            prob_zeroK, LobattoIIIAIIIBMRK())

        # Lobatto splitting and V_L' * K == 0 refusals
        @test_throws r"^DimensionMismatch: LobattoIIIAIIIBMRK: K_plus has size" GeometricIntegrator(
            prob_wave, LobattoIIIAIIIBMRK(; K_plus = zeros(2, 2)))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must satisfy K_plus - K_plusᵀ ≈ K" GeometricIntegrator(
            prob_wave, LobattoIIIAIIIBMRK(; K_plus = zeros(3, 3)))
        Kp_nonnilp = [0.0 -1.0 0.0; 0.0 0.0 -1.0; 0.0 0.0 0.0]
        # Construct a 3×3 skew K with non-nilpotent splitting: K_plus - K_plus^T = K_bad, K_plus^2 != 0
        K_bad = Kp_nonnilp - transpose(Kp_nonnilp)
        prob_kbad = MultisymplecticPDEProblem(K_bad, zeros(3, 3), hamiltonian(prob_wave);
            D = 1, bc = :periodic, ics_function = prob_wave.ics_function,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25,
            params = parameters(prob_wave))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must satisfy K_plus² ≈ 0" GeometricIntegrator(
            prob_kbad, LobattoIIIAIIIBMRK(; K_plus = Kp_nonnilp))

        # V_L' * K != 0: (a) custom reversed L_plus on Wave puts e_u into V_L; (b) K = L = [0 -1; 1 0] has ker(K) = {0}
        Lp_rev = Matrix(-transpose([0.0 0.0 -1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: requires V_Lᵀ K == 0" GeometricIntegrator(
            prob_wave, LobattoIIIAIIIBMRK(; L_plus = Lp_rev))
        J2 = [0.0 -1.0; 1.0 0.0]
        prob_vlk = MultisymplecticPDEProblem(J2, J2, _MRK_HARMONIC_ODE_H;
            D = 1, bc = :periodic,
            ics_function = (xs, p) -> hcat(sin.(2π .* xs), cos.(2π .* xs)),
            timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: requires V_Lᵀ K == 0" GeometricIntegrator(
            prob_vlk, LobattoIIIAIIIBMRK())

        # Distinct sequential reciprocal guards (1/dt vs 1/dx) in Float32
        dt_tiny = nextfloat(0.0f0)
        prob_bad_dt = Wave.multisymplectic_problem(; T = Float32, bc = :periodic,
            timespan = (0.0f0, 4 * dt_tiny), timestep = dt_tiny,
            xspan = (0.0f0, 1.0f0), xstep = 0.25f0)
        prob_bad_dx = MultisymplecticPDEProblem(
            prob_bad_dt.K, prob_bad_dt.L, hamiltonian(prob_bad_dt);
            D = 1, bc = :periodic, ics_function = prob_bad_dt.ics_function,
            timespan = (0.0f0, 0.2f0), timestep = 0.1f0,
            xspan = (0.0f0, 4 * dt_tiny), xstep = dt_tiny,
            params = parameters(prob_bad_dt))
        @test_throws r"^ArgumentError: GaussLegendreMRK: 1 / timestep\(problem\) is not finite" GeometricIntegrator(
            prob_bad_dt, GaussLegendreMRK())
        @test_throws r"^ArgumentError: GaussLegendreMRK: 1 / Δx is not finite" GeometricIntegrator(
            prob_bad_dx, GaussLegendreMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: 1 / timestep\(problem\) is not finite" GeometricIntegrator(
            prob_bad_dt, LobattoIIIAIIIBMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: 1 / Δx is not finite" GeometricIntegrator(
            prob_bad_dx, LobattoIIIAIIIBMRK())

        # Subnormal C_L rescaling and overflow refusal in LobattoIIIAIIIBMRK
        for (T, s_ok, s_ovf) in ((Float64, 1e-308, 1e-310), (Float32, 1.0f-38, 1.0f-40))
            wp_t = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 4)
            p_sub_ok = MultisymplecticPDEProblem(s_ok .* wp_t.K, s_ok .* wp_t.L,
                hamiltonian(wp_t); D = 1, bc = :periodic,
                ics_function = wp_t.ics_function, timespan = wp_t.timespan,
                timestep = wp_t.timestep, xspan = wp_t.xspan, xstep = wp_t.xstep,
                params = parameters(wp_t))
            c_sub = cache(GeometricIntegrator(p_sub_ok, LobattoIIIAIIIBMRK(2, 2)))
            @test all(isfinite, c_sub.CLt_inv_VLt)
            @test maximum(abs, c_sub.CLt_inv_VLt * (c_sub.V_L * transpose(c_sub.C_L)) .-
                               Matrix{T}(I, 1, 1)) ≤ T(16) * eps(T)

            p_sub_ovf = MultisymplecticPDEProblem(s_ovf .* wp_t.K, s_ovf .* wp_t.L,
                hamiltonian(wp_t); D = 1, bc = :periodic,
                ics_function = wp_t.ics_function, timespan = wp_t.timespan,
                timestep = wp_t.timestep, xspan = wp_t.xspan, xstep = wp_t.xstep,
                params = parameters(wp_t))
            @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: \(C_Lᵀ\)⁻¹ V_Lᵀ is not finite" GeometricIntegrator(
                p_sub_ovf, LobattoIIIAIIIBMRK(2, 2))
        end

        # D1 length/indexing guards, aliasing, and atomic runtime forcing validation for both MRKs
        for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
            int = GeometricIntegrator(prob_wave, m)
            c = cache(int)
            x = copy(nlsolution(c))
            nunk = length(x)
            b_short = fill(7.5, nunk - 1)
            @test_throws r"^DimensionMismatch: residual!: output vector b has length" residual!(
                b_short, x, nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_short)
            b_long = fill(7.5, nunk + 1)
            @test_throws r"^DimensionMismatch: residual!: output vector b has length" residual!(
                b_long, x, nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_long)
            b_ok = fill(7.5, nunk)
            @test_throws r"^DimensionMismatch: residual!: input vector x has length" residual!(
                b_ok, x[1:(nunk - 1)], nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_ok)
            @test_throws r"^DimensionMismatch: residual!: input vector x has length" residual!(
                b_ok, zeros(nunk + 1), nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_ok)
            b_off = _MRKZeroBasedVector(fill(7.5, nunk))
            @test_throws r"^ArgumentError: offset arrays are not supported" residual!(
                b_off, x, nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_off.data)
            @test_throws r"^ArgumentError: offset arrays are not supported" residual!(
                b_ok, _MRKZeroBasedVector(x), nothing, parameters(prob_wave), int)
            @test all(==(7.5), b_ok)

            x_alias = fill(3.25, nunk)
            @test_throws r"^ArgumentError: residual!: output vector b must not alias input vector x" residual!(
                x_alias, x_alias, nothing, parameters(prob_wave), int)
            @test all(==(3.25), x_alias)
            @test_throws r"^ArgumentError: residual!: output vector b must not alias input vector x" residual!(
                view(x_alias, :), x_alias, nothing, parameters(prob_wave), int)
            @test all(==(3.25), x_alias)

            # D1 guards in update! before any mutation of c.a or c.t
            ss_u = solutionstep(int, GeometricSolution(prob_wave)[0])
            sol_u = State(0.1, (z = current(ss_u).z,))
            a_before = copy(c.a)
            t_before = c.t
            @test_throws r"^DimensionMismatch: update!: input vector x has length" update!(
                sol_u, parameters(prob_wave), x[1:(nunk - 1)], int)
            @test_throws r"^DimensionMismatch: update!: input vector x has length" update!(
                sol_u, parameters(prob_wave), zeros(nunk + 1), int)
            @test_throws r"^ArgumentError: offset arrays are not supported" update!(
                sol_u, parameters(prob_wave), _MRKZeroBasedVector(x), int)
            @test c.a == a_before && c.t == t_before

            prob_f = _mrk_forced_wave(Float64; timespan = (0.0, 0.2), timestep = 0.1,
                xspan = (0.0, 1.0), xstep = 0.25)
            int_f = GeometricIntegrator(prob_f, m)
            xf = copy(nlsolution(cache(int_f)))
            bf = similar(xf)
            @test_throws r"^ArgumentError: residual!: forced MultisymplecticPDEProblem requires a solution state" residual!(
                bf, xf, nothing, parameters(prob_f), int_f)

            # Runtime forcing returns valid at t0 = 0 (passes constructor) and invalid at t > 0
            for (make_bad, err_pat) in (
                (() -> 42.0,
                r"^ArgumentError: residual!: forcing must return an indexable collection"),
                (() -> _MRKZeroBasedVector([1.0, 2.0, 3.0]),
                r"^ArgumentError: offset arrays are not supported"),
                (() -> (1.0, 2.0),
                r"^DimensionMismatch: residual!: forcing returned length 2, expected 3"),
                (() -> (true, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must not return Bool entries"),
                (() -> (1.5, ForwardDiff.Dual(0.0, 1.0), 0.0),
                r"^ArgumentError: residual!: forcing must not return Dual entries"),
                (() -> (1.0 + 2.0im, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must return real numeric entries"),
                (() -> (NaN, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must return finite entries"),
                (() -> (Inf, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must return finite entries")
            )
                bad_f = (t, xpt, p) -> t == 0.0 ? (0.0, 0.0, 0.0) : make_bad()
                prob_badf = _mrk_regrid_problem(prob_wave; forcing = bad_f)
                int_badf = GeometricIntegrator(prob_badf, m)
                ss = solutionstep(int_badf, GeometricSolution(prob_badf)[0])
                sol_cur = State(0.2, (z = current(ss).z,))
                xbf = copy(nlsolution(cache(int_badf)))
                bbf = fill(7.5, length(xbf))
                @test_throws err_pat residual!(
                    bbf, xbf, sol_cur, parameters(prob_badf), int_badf)
                @test all(==(7.5), bbf)
            end
            # Non-vector 1-based indexable collection (Matrix of size (n, 1)) accepted
            prob_matf = _mrk_regrid_problem(
                prob_wave; forcing = (t, xpt, p) -> reshape([0.1, -0.2, 0.3], 3, 1))
            prob_tupf = _mrk_regrid_problem(
                prob_wave; forcing = (t, xpt, p) -> (0.1, -0.2, 0.3))
            @test integrate(prob_matf, m; on_failure = :error).solution.z[end] ==
                  integrate(prob_tupf, m; on_failure = :error).solution.z[end]
            # Also verify Dual forcing rejection under ST <: ForwardDiff.Dual (Jacobian path)
            bad_f_dual = (t, xpt, p) -> t == 0.0 ? (0.0, 0.0, 0.0) :
                                        (ForwardDiff.Dual(1.0, 1.0), 0.0, 0.0)
            prob_bad_dual = _mrk_regrid_problem(prob_wave; forcing = bad_f_dual)
            int_bad_dual = GeometricIntegrator(prob_bad_dual, m)
            ss_d = solutionstep(int_bad_dual, GeometricSolution(prob_bad_dual)[0])
            sol_cur_d = State(0.2, (z = current(ss_d).z,))
            x_d = copy(nlsolution(cache(int_bad_dual)))
            @test_throws r"^ArgumentError: residual!: forcing must not return Dual entries" ForwardDiff.jacobian(
                x_d) do v
                b_d = similar(v)
                residual!(b_d, v, sol_cur_d, parameters(prob_bad_dual), int_bad_dual)
                b_d
            end
        end

        # Late-node atomic forcing validation across all three MRK methods (call 2, last node, and ForwardDiff.jacobian)
        N_wave = length(xgrid(prob_wave))
        for m in (GaussLegendreMRK(1, 1), GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
            last_node = N_wave * m.s * m.r
            for fail_at in (2, last_node)
                calls = Ref(0)
                bad_late = (t, xpt, p) -> begin
                    t == 0.0 && return (0.0, 0.0, 0.0)
                    calls[] += 1
                    return calls[] < fail_at ? (0.1, 0.2, 0.3) :
                           (1.5, ForwardDiff.Dual(0.0, 1.0), 0.0)
                end
                pf = _mrk_regrid_problem(prob_wave; forcing = bad_late)
                intf = GeometricIntegrator(pf, m)
                ss = solutionstep(intf, GeometricSolution(pf)[0])
                sol_cur = State(0.2, (z = current(ss).z,))
                xf = copy(nlsolution(cache(intf)))
                bf = fill(7.5, length(xf))
                @test_throws r"^ArgumentError: residual!: forcing must not return Dual entries" residual!(
                    bf, xf, sol_cur, parameters(pf), intf)
                @test calls[] == fail_at
                @test all(==(7.5), bf)
            end

            calls_d = Ref(0)
            bad_late_d = (t, xpt, p) -> begin
                t == 0.0 && return (0.0, 0.0, 0.0)
                calls_d[] += 1
                return calls_d[] < 2 ? (0.1, 0.2, 0.3) :
                       (1.5, ForwardDiff.Dual(0.0, 1.0), 0.0)
            end
            pf_d = _mrk_regrid_problem(prob_wave; forcing = bad_late_d)
            intf_d = GeometricIntegrator(pf_d, m)
            ss_d = solutionstep(intf_d, GeometricSolution(pf_d)[0])
            sol_cur_d = State(0.2, (z = current(ss_d).z,))
            xf_d = copy(nlsolution(cache(intf_d)))
            @test_throws r"^ArgumentError: residual!: forcing must not return Dual entries" ForwardDiff.jacobian(
                xf_d) do v
                bf_d = similar(v)
                residual!(bf_d, v, sol_cur_d, parameters(pf_d), intf_d)
                bf_d
            end
            @test calls_d[] == 2
        end

        # Atomic update! sol.t validation before any mutation of c.a, c.z, sol.z, c.t, or c.steps
        for T in (Float64, Float32)
            prob_t = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(2) / 10), timestep = T(1) / 10,
                xspan = (zero(T), one(T)), xstep = one(T) / 4)
            overflow_t = T === Float32 ? 1e40 : big"1e400"
            bad_times = (
                (T(NaN), r"^ArgumentError: update!: sol\.t must be finite in "),
                (T(Inf), r"^ArgumentError: update!: sol\.t must be finite in "),
                (-T(Inf), r"^ArgumentError: update!: sol\.t must be finite in "),
                (overflow_t, r"^ArgumentError: update!: sol\.t must be finite in "),
                (true, r"^ArgumentError: update!: sol\.t must not be Bool"),
                ([true], r"^ArgumentError: update!: sol\.t must not be Bool"),
                (ForwardDiff.Dual(T(1) / 10, one(T)),
                    r"^ArgumentError: update!: sol\.t must not be Dual"),
                (complex(T(1) / 10, one(T)),
                    r"^ArgumentError: update!: sol\.t must be a real scalar"),
                (T[],
                    r"^ArgumentError: update!: sol\.t must be a scalar or 1-based length-1 container, got length 0"),
                (T[T(1) / 10, T(2) / 10],
                    r"^ArgumentError: update!: sol\.t must be a scalar or 1-based length-1 container, got length 2"),
                (_MRKZeroBasedVector(T[T(1) / 10]),
                    r"^ArgumentError: offset arrays are not supported"),
                ((),
                    r"^ArgumentError: update!: sol\.t must be a scalar or 1-based length-1 container, got length 0"),
                ((T(1) / 10, T(2) / 10),
                    r"^ArgumentError: update!: sol\.t must be a scalar or 1-based length-1 container, got length 2"),
                ("0.1",
                    r"^ArgumentError: update!: sol\.t must be a real scalar or 1-based length-1 container")
            )
            for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
                int_t = GeometricIntegrator(prob_t, m)
                c_t = cache(int_t)
                nunk_t = length(nlsolution(c_t))
                x_t = T[T(1) / 10 + T(k) / T(nunk_t) for k in 1:nunk_t]
                c_t.a .= -T(2)
                c_t.z .= -T(3)
                a_before = copy(c_t.a)
                z_before = copy(c_t.z)
                t_before = c_t.t
                steps_before = c_t.steps
                for (tv, pat) in bad_times
                    sz_copy = fill(T(15) / 2, c_t.N * c_t.n)
                    sz_before = copy(sz_copy)
                    sol_bad = (t = tv, z = sz_copy)
                    @test_throws pat update!(sol_bad, parameters(prob_t), x_t, int_t)
                    @test c_t.a == a_before && c_t.z == z_before &&
                          sol_bad.z == sz_before && c_t.t == t_before &&
                          c_t.steps == steps_before
                end
                # Also verify GeometricBase.State carrying non-finite TimeVariable
                sz_state = fill(T(15) / 2, c_t.N * c_t.n)
                sz_state_before = copy(sz_state)
                sol_state_bad = State(T(NaN), (z = AlgebraicVariable(sz_state),))
                @test_throws r"^ArgumentError: update!: sol\.t must be finite in " update!(
                    sol_state_bad, parameters(prob_t), x_t, int_t)
                @test c_t.a == a_before && c_t.z == z_before &&
                      sol_state_bad.z == sz_state_before && c_t.t == t_before &&
                      c_t.steps == steps_before
                # Missing sol.t property is refused atomically
                sol_no_t = (z = copy(sz_state),)
                @test_throws r"^ArgumentError: update!: sol must carry sol\.t" update!(
                    sol_no_t, parameters(prob_t), x_t, int_t)
                @test c_t.a == a_before && c_t.z == z_before &&
                      sol_no_t.z == sz_state_before && c_t.t == t_before &&
                      c_t.steps == steps_before
            end
            # Valid scalar and 1-based length-1 containers return T
            t_exp = T(3) / 10
            for t_ok in (t_exp, T[t_exp], (t_exp,), Ref(t_exp), TimeVariable(t_exp))
                @test MultisymplecticIntegrators._validated_mrk_sol_time(
                    (t = t_ok,), T) === t_exp
            end

            # Atomic forced residual! sol.t validation before any write to b
            prob_ft = _mrk_forced_wave(T; timespan = (zero(T), T(2) / 10),
                timestep = T(1) / 10, xspan = (zero(T), one(T)), xstep = one(T) / 4)
            bad_res_times = (
                (T(NaN), r"^ArgumentError: residual!: sol\.t must be finite in "),
                (T(Inf), r"^ArgumentError: residual!: sol\.t must be finite in "),
                (true, r"^ArgumentError: residual!: sol\.t must not be Bool"),
                (ForwardDiff.Dual(T(1) / 10, one(T)),
                    r"^ArgumentError: residual!: sol\.t must not be Dual"),
                (complex(T(1) / 10, one(T)),
                    r"^ArgumentError: residual!: sol\.t must be a real scalar"),
                (T[],
                    r"^ArgumentError: residual!: sol\.t must be a scalar or 1-based length-1 container, got length 0"),
                (T[T(1) / 10, T(2) / 10],
                    r"^ArgumentError: residual!: sol\.t must be a scalar or 1-based length-1 container, got length 2"),
                (_MRKZeroBasedVector(T[T(1) / 10]),
                    r"^ArgumentError: offset arrays are not supported")
            )
            for m in (GaussLegendreMRK(1, 1), GaussLegendreMRK(2, 2),
                LobattoIIIAIIIBMRK(2, 2))
                int_ft = GeometricIntegrator(prob_ft, m)
                x_ft = copy(nlsolution(cache(int_ft)))
                b_ft = fill(T(15) / 2, length(x_ft))
                for (tv, pat) in bad_res_times
                    @test_throws pat residual!(
                        b_ft, x_ft, (t = tv,), parameters(prob_ft), int_ft)
                    @test all(==(T(15) / 2), b_ft)
                end
                @test_throws r"^ArgumentError: residual!: sol must carry sol\.t" residual!(
                    b_ft, x_ft, (;), parameters(prob_ft), int_ft)
                @test all(==(T(15) / 2), b_ft)
                # Valid 1-based length-1 containers match scalar sol.t bit-for-bit
                b_ref = similar(x_ft)
                residual!(b_ref, x_ft, (t = T(2) / 10,), parameters(prob_ft), int_ft)
                for t_ok in (T[T(2) / 10], (T(2) / 10,), TimeVariable(T(2) / 10))
                    b_chk = similar(x_ft)
                    residual!(b_chk, x_ft, (t = t_ok,), parameters(prob_ft), int_ft)
                    @test b_chk == b_ref
                end
            end
        end
    end

    @testset "GaussLegendreMRK(1, 1) exact equivalence to BoxScheme()" begin
        for T in (Float64, Float32)
            tol_factor = T(256) * eps(T)
            cases = [
                ("Wave (odd N = 7)",
                    Wave.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 7)),
                ("Wave (even N = 6)",
                    Wave.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 6)),
                ("PeriodicVectorWave (even N = 4)",
                    PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 10,
                        xstep = 2 * T(π) / 4)),
                ("SineGordon",
                    SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 7)),
                ("PeriodicVectorWave",
                    PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                        xstep = 2 * T(π) / 7)),
                ("Forced Wave",
                    _mrk_forced_wave(T; timespan = (T(3) / 10, T(5) / 10),
                        timestep = T(1) / 20, xspan = (T(1) / 5, T(17) / 10), xstep = T(3) /
                                                                                      14)),
                ("x-dependent Wave",
                    _mrk_xdep_wave(T; timespan = (zero(T), T(2) / 10),
                        timestep = T(1) / 20, xstep = 2 * T(π) / 7))
            ]
            for (label, prob) in cases
                r_box = integrate(prob, BoxScheme(); on_failure = :error)
                r_gl1 = integrate(prob, GaussLegendreMRK(1, 1); on_failure = :error)
                assert_no_upcast(r_gl1.solution.z[end], T)
                assert_no_upcast(r_gl1.traces[end], T)
                z_box = collect(r_box.solution.z[end])
                z_gl1 = collect(r_gl1.solution.z[end])
                scale = max(one(T), maximum(abs, z_box))
                @test maximum(abs, z_gl1 .- z_box) ≤ tol_factor * scale
            end
        end
    end

    @testset "GaussLegendreMRK(2, 2): oracle, order 4, models, rotation, BigFloat" begin
        # Independent 1-step residual oracle on forced Wave (t0 != 0, non-unit xspan) and SineGordon
        for T in (Float64, Float32)
            for (prob, m) in (
                (
                _mrk_forced_wave(
                    T; timespan = (T(3) / 10, T(4) / 10), timestep = T(1) / 20,
                    xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 10),
                GaussLegendreMRK(2, 2)),
                (
                SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6),
                GaussLegendreMRK(2, 2))
            )
                int = GeometricIntegrator(prob, m)
                c = cache(int)
                sol = GeometricSolution(prob)
                ss = solutionstep(int, sol[0])
                # Populate initial a0 by calling initial_guess!
                sol_cur = State(prob.timespan[1] + timestep(prob), (z = current(ss).z,))
                initial_guess!(
                    sol_cur, history(ss), parameters(prob), int)
                a0_saved = copy(c.a)
                integrate_step!(
                    sol_cur, history(ss), parameters(prob), int)
                x_star = copy(nlsolution(c))
                r_oracle = _independent_gauss_mrk_residual(
                    prob, m, x_star, a0_saved, prob.timespan[1])
                scale = max(one(T), maximum(abs, x_star))
                @test maximum(abs, r_oracle) ≤ T(512) * eps(T) * scale
            end
        end

        # Per-component orders on periodic Wave (even and odd N):
        # dynamical im(K) components (u, p) converge at order 4; extrapolated im(K)^⊥ (π) at ≥ 1.8.
        eu_even, ep_even, epi_even = Float64[], Float64[], Float64[]
        for (N, ns) in ((6, 6), (12, 12), (24, 24))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(res.solution.z[end], Float64)
            assert_no_upcast(res.traces[end], Float64)
            g = collect(xgrid(prob))
            z_ex = prob.solutions(0.4, g, parameters(prob))
            push!(eu_even, maximum(abs, res.solution.z[end][1:N] .- z_ex[1:N]))
            push!(ep_even,
                maximum(abs, res.solution.z[end][(N + 1):(2 * N)] .- z_ex[(N + 1):(2 * N)]))
            max_epi = maximum(1:ns) do k
                z_k = prob.solutions(k * (0.4 / ns), g, parameters(prob))
                maximum(abs,
                    res.solution.z[k][(2 * N + 1):(3 * N)] .- z_k[(2 * N + 1):(3 * N)])
            end
            push!(epi_even, max_epi)
        end
        @test log2(eu_even[2] / eu_even[3]) ≥ 3.8
        @test log2(ep_even[2] / ep_even[3]) ≥ 3.8
        @test log2(epi_even[2] / epi_even[3]) ≥ 1.8

        eu_odd, ep_odd, epi_odd = Float64[], Float64[], Float64[]
        for (N, ns) in ((5, 5), (10, 10), (20, 20))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            g = collect(xgrid(prob))
            z_ex = prob.solutions(0.4, g, parameters(prob))
            push!(eu_odd, maximum(abs, res.solution.z[end][1:N] .- z_ex[1:N]))
            push!(ep_odd,
                maximum(abs, res.solution.z[end][(N + 1):(2 * N)] .- z_ex[(N + 1):(2 * N)]))
            max_epi = maximum(1:ns) do k
                z_k = prob.solutions(k * (0.4 / ns), g, parameters(prob))
                maximum(abs,
                    res.solution.z[k][(2 * N + 1):(3 * N)] .- z_k[(2 * N + 1):(3 * N)])
            end
            push!(epi_odd, max_epi)
        end
        @test log2(eu_odd[2] / eu_odd[3]) ≥ 3.8
        @test log2(ep_odd[2] / ep_odd[3]) ≥ 3.8
        @test log2(epi_odd[2] / epi_odd[3]) ≥ 1.8

        # Separate Δt (u, p order 4; π stage-order extrapolation ≥ 1.8) and Δx (u order 4) checks
        eu_dt, ep_dt, epi_dt = Float64[], Float64[], Float64[]
        for ns in (2, 4, 8)
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.8), timestep = 0.8 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        32)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            g = collect(xgrid(prob))
            z_ex = prob.solutions(0.8, g, parameters(prob))
            push!(eu_dt, maximum(abs, res.solution.z[end][1:32] .- z_ex[1:32]))
            push!(ep_dt, maximum(abs, res.solution.z[end][33:64] .- z_ex[33:64]))
            max_epi = maximum(1:ns) do k
                z_k = prob.solutions(k * (0.8 / ns), g, parameters(prob))
                maximum(abs, res.solution.z[k][65:96] .- z_k[65:96])
            end
            push!(epi_dt, max_epi)
        end
        @test log2(eu_dt[2] / eu_dt[3]) ≥ 3.8
        @test log2(ep_dt[2] / ep_dt[3]) ≥ 3.8
        @test log2(epi_dt[2] / epi_dt[3]) ≥ 1.8

        errs_dx = Float64[]
        for N in (4, 8, 16)
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / 40, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.4, collect(xgrid(prob)), parameters(prob))
            push!(errs_dx, maximum(abs, res.solution.z[end][1:N] .- z_ex[1:N]))
        end
        @test log2(errs_dx[2] / errs_dx[3]) ≥ 3.8

        # GaussLegendreMRK(3, 3): exact order 6 on L = 0 (direct stage-node init),
        # order 4 on L != 0 Wave grid reconstruction (issue #238)
        errs_ode3 = Float64[]
        for N in (4, 8, 16)
            p_o3 = _mrk_ode_problem(Float64; timespan = (0.0, 0.2), timestep = 0.02,
                xspan = (0.0, 1.0), xstep = 1.0 / N)
            r_o3 = integrate(p_o3, GaussLegendreMRK(3, 3); on_failure = :error)
            z_o3_ex = p_o3.solutions(0.2, collect(xgrid(p_o3)), parameters(p_o3))
            push!(errs_ode3, maximum(abs, r_o3.solution.z[end] .- z_o3_ex))
        end
        @test log2(errs_ode3[2] / errs_ode3[3]) ≥ 5.8

        errs_w3 = Float64[]
        for N in (4, 8, 16)
            p_w3 = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.005,
                xspan = (0.0, 1.0), xstep = 1.0 / N)
            r_w3 = integrate(p_w3, GaussLegendreMRK(3, 3); on_failure = :error)
            z_w3_ex = p_w3.solutions(0.4, collect(xgrid(p_w3)), parameters(p_w3))
            push!(errs_w3, maximum(abs, r_w3.solution.z[end][1:N] .- z_w3_ex[1:N]))
        end
        @test log2(errs_w3[2] / errs_w3[3]) ≥ 3.8

        # Forced Wave order 4 (all 3 forcing components nonzero)
        errs_f = Float64[]
        for (N, ns) in ((6, 6), (12, 12), (24, 24))
            prob = _mrk_forced_wave(Float64; timespan = (0.3, 0.7), timestep = 0.4 / ns,
                xspan = (0.2, 1.7), xstep = 1.5 / N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.7, collect(xgrid(prob)), parameters(prob))
            push!(errs_f, maximum(abs, res.solution.z[end][1:(2 * N)] .- z_ex[1:(2 * N)]))
        end
        @test log2(errs_f[2] / errs_f[3]) ≥ 3.8

        # Nonlinear SineGordon, coupled PeriodicVectorWave (D=2), x-dependent Wave, L=0 ODE, Float32 & Float64
        for T in (Float64, Float32)
            sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 8)
            r_sg = integrate(sg, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(r_sg.solution.z[end], T)
            assert_no_upcast(r_sg.traces[end], T)
            @test all(r_sg.stats.converged)
            sg_ref = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(2) / 10), timestep = T(1) / 40,
                xspan = (zero(T), one(T)), xstep = one(T) / 16)
            r_sg_ref = integrate(sg_ref, LobattoIIIAIIIBMRK(3, 3); on_failure = :error)
            @test maximum(abs, r_sg.solution.z[end][1:8] .-
                               r_sg_ref.solution.z[end][1:2:15]) < T(2e-2)

            pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                xstep = 2 * T(π) / 8)
            r_pvw = integrate(pvw, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(r_pvw.solution.z[end], T)
            assert_no_upcast(r_pvw.traces[end], T)
            N_pvw = length(xgrid(pvw))
            z_pvw_ex = pvw.solutions(T(2) / 10, collect(xgrid(pvw)), parameters(pvw))
            @test maximum(abs, r_pvw.solution.z[end][1:(2 * N_pvw)] .-
                               z_pvw_ex[1:(2 * N_pvw)]) <
                  T(1e-2)

            xd = _mrk_xdep_wave(T)
            r_xd = integrate(xd, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(r_xd.solution.z[end], T)
            assert_no_upcast(r_xd.traces[end], T)
            @test all(r_xd.stats.converged)
            xd_ref = _mrk_xdep_wave(T; timestep = T(1) / 40, xstep = 2 * T(π) / 16)
            r_xd_ref = integrate(xd_ref, LobattoIIIAIIIBMRK(3, 3); on_failure = :error)
            @test maximum(abs, r_xd.solution.z[end][1:8] .-
                               r_xd_ref.solution.z[end][1:2:15]) < T(2e-2)

            ode = _mrk_ode_problem(T)
            r_ode = integrate(ode, GaussLegendreMRK(2, 1); on_failure = :error)
            assert_no_upcast(r_ode.solution.z[end], T)
            assert_no_upcast(r_ode.traces[end], T)
            z_ode_ex = ode.solutions(T(4) / 10, collect(xgrid(ode)), parameters(ode))
            @test maximum(abs, r_ode.solution.z[end] .- z_ode_ex) <
                  (T === Float64 ? 1e-7 : 1.0f-5)
            # Also verify r = 2 on L = 0 converges cleanly at finer spatial sampling
            ode16 = _mrk_ode_problem(T; xstep = one(T) / 16)
            r_ode16 = integrate(ode16, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(r_ode16.solution.z[end], T)
            z_ode16_ex = ode16.solutions(T(4) / 10, collect(xgrid(ode16)), parameters(ode16))
            @test maximum(abs, r_ode16.solution.z[end] .- z_ode16_ex) < T(1e-3)

            # Orthogonal rotation equivariance (balanced CFL so cond(J) stays moderate)
            base, rot, Q = _mrk_rotated_wave(T; timespan = (zero(T), T(2) / 10),
                timestep = T(1) / 10, xstep = one(T) / 8)
            r_base = integrate(base, GaussLegendreMRK(2, 2); on_failure = :error)
            r_rot = integrate(rot, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(r_rot.solution.z[end], T)
            assert_no_upcast(r_rot.traces[end], T)
            N_r = length(xgrid(base))
            Z_b = reshape(collect(r_base.solution.z[end]), N_r, 3)
            Z_r = reshape(collect(r_rot.solution.z[end]), N_r, 3)
            Z_exp = Z_b * transpose(Q)
            scale = max(one(T), maximum(abs, Z_exp))
            @test maximum(abs, Z_r .- Z_exp) ≤ T(256) * eps(T) * scale
        end

        # BigFloat smoke & rotation agreement (< 1e-30)
        setprecision(BigFloat, 256) do
            base_b, rot_b, Q_b = _mrk_rotated_wave(BigFloat;
                timespan = (big"0.0", big"0.1"), timestep = big"0.05",
                xspan = (big"0.0", big"1.0"), xstep = big"0.25")
            rb = integrate(base_b, GaussLegendreMRK(2, 2); on_failure = :error)
            rr = integrate(rot_b, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(rb.solution.z[end], BigFloat)
            assert_no_upcast(rr.solution.z[end], BigFloat)
            N_b = length(xgrid(base_b))
            Z_b = reshape(collect(rb.solution.z[end]), N_b, 3)
            Z_r = reshape(collect(rr.solution.z[end]), N_b, 3)
            @test maximum(abs, Z_r .- Z_b * transpose(Q_b)) < big"1e-30"
        end
    end

    @testset "LobattoIIIAIIIBMRK(2, 2) and (3, 3): oracle, orders 2 & 4, models, rotation, BigFloat" begin
        # Independent 1-step residual oracle on forced Wave (t0 != 0) for BOTH (2, 2) and (3, 3)
        # and on nonlinear SineGordon (3, 3).
        for T in (Float64, Float32)
            for (prob, m) in (
                (
                _mrk_forced_wave(
                    T; timespan = (T(3) / 10, T(4) / 10), timestep = T(1) / 20,
                    xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 10),
                LobattoIIIAIIIBMRK(2, 2)),
                (
                _mrk_forced_wave(
                    T; timespan = (T(3) / 10, T(4) / 10), timestep = T(1) / 20,
                    xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 10),
                LobattoIIIAIIIBMRK(3, 3)),
                (
                SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 5),
                LobattoIIIAIIIBMRK(3, 3))
            )
                int = GeometricIntegrator(prob, m)
                c = cache(int)
                sol = GeometricSolution(prob)
                ss = solutionstep(int, sol[0])
                sol_cur = State(prob.timespan[1] + timestep(prob), (z = current(ss).z,))
                initial_guess!(
                    sol_cur, history(ss), parameters(prob), int)
                a0_saved = copy(c.a)
                integrate_step!(
                    sol_cur, history(ss), parameters(prob), int)
                x_star = copy(nlsolution(c))
                r_oracle = _independent_lobatto_mrk_residual(
                    prob, m, c, x_star, a0_saved, prob.timespan[1])
                scale = max(one(T), maximum(abs, x_star))
                @test maximum(abs, r_oracle) ≤ T(512) * eps(T) * scale
            end
        end

        # Full-rank convergence for even and odd N >= 2
        for N in (2, 5, 6), m in (LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))

            prob = Wave.multisymplectic_problem(; bc = :periodic,
                timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 1.0 / N)
            res = integrate(prob, m; on_failure = :error)
            @test all(res.stats.converged)
        end

        # Order 2 for LobattoIIIAIIIBMRK(2, 2) on Wave (Float64 and Float32)
        for T in (Float64, Float32)
            errs2 = T[]
            for (N, ns) in ((8, 8), (16, 16), (32, 32))
                prob = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(4) / 10), timestep = (T(4) / 10) / ns,
                    xspan = (zero(T), one(T)), xstep = one(T) / N)
                res = integrate(prob, LobattoIIIAIIIBMRK(2, 2); on_failure = :error)
                assert_no_upcast(res.solution.z[end], T)
                assert_no_upcast(res.traces[end], T)
                z_ex = prob.solutions(T(4) / 10, collect(xgrid(prob)), parameters(prob))
                push!(errs2, maximum(abs, res.solution.z[end][1:(2 * N)] .-
                                          z_ex[1:(2 * N)]))
            end
            @test log2(errs2[2] / errs2[3]) ≥ 1.85
        end

        # Per-component orders for LobattoIIIAIIIBMRK(3, 3) on Wave (trajectory-max over steps):
        # interface u and π converge at order 2r - 2 = 4; p converges at order 2r - 3 = 3.
        eu4, ep4, epi4 = Float64[], Float64[], Float64[]
        for (N, ns) in ((6, 12), (12, 24), (24, 48))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, LobattoIIIAIIIBMRK(3, 3); on_failure = :error)
            assert_no_upcast(res.solution.z[end], Float64)
            assert_no_upcast(res.traces[end], Float64)
            g = collect(xgrid(prob))
            max_eu = max_ep = max_epi = 0.0
            for k in 1:ns
                z_ex = prob.solutions(k * (0.4 / ns), g, parameters(prob))
                zk = res.solution.z[k]
                max_eu = max(max_eu, maximum(abs, zk[1:N] .- z_ex[1:N]))
                max_ep = max(max_ep, maximum(abs, zk[(N + 1):(2 * N)] .-
                                                  z_ex[(N + 1):(2 * N)]))
                max_epi = max(
                    max_epi, maximum(abs, zk[(2 * N + 1):(3 * N)] .-
                                          z_ex[(2 * N + 1):(3 * N)]))
            end
            push!(eu4, max_eu)
            push!(ep4, max_ep)
            push!(epi4, max_epi)
        end
        @test log2(eu4[2] / eu4[3]) ≥ 3.8
        @test log2(epi4[2] / epi4[3]) ≥ 3.8
        @test log2(ep4[2] / ep4[3]) ≥ 2.8

        # Forced Wave convergence for BOTH (2, 2) and (3, 3) (all 3 forcing components nonzero)
        errs_lf = Float64[]
        for (N, ns) in ((6, 6), (12, 12), (24, 24))
            prob = _mrk_forced_wave(Float64; timespan = (0.3, 0.7), timestep = 0.4 / ns,
                xspan = (0.2, 1.7), xstep = 1.5 / N)
            res = integrate(prob, LobattoIIIAIIIBMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.7, collect(xgrid(prob)), parameters(prob))
            push!(errs_lf, maximum(abs, res.solution.z[end][1:(2 * N)] .- z_ex[1:(2 * N)]))
        end
        @test log2(errs_lf[2] / errs_lf[3]) ≥ 1.85

        feu3, fep3, fepi3 = Float64[], Float64[], Float64[]
        for (N, ns) in ((8, 12), (16, 24), (32, 48))
            prob = _mrk_forced_wave(Float64; timespan = (0.3, 0.7), timestep = 0.4 / ns,
                xspan = (0.2, 1.7), xstep = 1.5 / N)
            res = integrate(prob, LobattoIIIAIIIBMRK(3, 3); on_failure = :error)
            g = collect(xgrid(prob))
            max_eu = max_ep = max_epi = 0.0
            for k in 1:ns
                z_ex = prob.solutions(0.3 + k * (0.4 / ns), g, parameters(prob))
                zk = res.solution.z[k]
                max_eu = max(max_eu, maximum(abs, zk[1:N] .- z_ex[1:N]))
                max_ep = max(max_ep, maximum(abs, zk[(N + 1):(2 * N)] .-
                                                  z_ex[(N + 1):(2 * N)]))
                max_epi = max(
                    max_epi, maximum(abs, zk[(2 * N + 1):(3 * N)] .-
                                          z_ex[(2 * N + 1):(3 * N)]))
            end
            push!(feu3, max_eu)
            push!(fep3, max_ep)
            push!(fepi3, max_epi)
        end
        @test log2(feu3[2] / feu3[3]) ≥ 3.8
        @test log2(fepi3[2] / fepi3[3]) ≥ 3.8
        @test log2(fep3[2] / fep3[3]) ≥ 2.8

        # Nonlinear SineGordon, PeriodicVectorWave (D=2), x-dependent Wave, L=0 ODE, and rotation
        for T in (Float64, Float32)
            sg_ref = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(2) / 10), timestep = T(1) / 40,
                xspan = (zero(T), one(T)), xstep = one(T) / 12)
            r_sg_ref = integrate(sg_ref, GaussLegendreMRK(2, 2); on_failure = :error)
            xd_ref = _mrk_xdep_wave(T; timestep = T(1) / 40, xstep = 2 * T(π) / 12)
            r_xd_ref = integrate(xd_ref, GaussLegendreMRK(2, 2); on_failure = :error)

            for m in (LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))
                sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                r_sg = integrate(sg, m; on_failure = :error)
                assert_no_upcast(r_sg.solution.z[end], T)
                assert_no_upcast(r_sg.traces[end], T)
                @test all(r_sg.stats.converged)
                @test maximum(abs, r_sg.solution.z[end][1:6] .-
                                   r_sg_ref.solution.z[end][1:2:11]) <
                      (m.s == 3 ? T(3e-2) : T(1e-1))

                pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 6)
                r_pvw = integrate(pvw, m; on_failure = :error)
                assert_no_upcast(r_pvw.solution.z[end], T)
                assert_no_upcast(r_pvw.traces[end], T)
                @test all(r_pvw.stats.converged)
                N_pvw = length(xgrid(pvw))
                z_pvw_ex = pvw.solutions(T(2) / 10, collect(xgrid(pvw)), parameters(pvw))
                @test maximum(abs, r_pvw.solution.z[end][1:(2 * N_pvw)] .-
                                   z_pvw_ex[1:(2 * N_pvw)]) <
                      (m.s == 3 ? T(5e-4) : T(1e-3))

                xd = _mrk_xdep_wave(T; xstep = 2 * T(π) / 6)
                r_xd = integrate(xd, m; on_failure = :error)
                assert_no_upcast(r_xd.solution.z[end], T)
                assert_no_upcast(r_xd.traces[end], T)
                @test all(r_xd.stats.converged)
                @test maximum(abs, r_xd.solution.z[end][1:6] .-
                                   r_xd_ref.solution.z[end][1:2:11]) <
                      (m.s == 3 ? T(1e-3) : T(2e-2))

                ode = _mrk_ode_problem(T)
                r_ode = integrate(ode, m; on_failure = :error)
                assert_no_upcast(r_ode.solution.z[end], T)
                assert_no_upcast(r_ode.traces[end], T)
                z_ode_ex = ode.solutions(T(4) / 10, collect(xgrid(ode)), parameters(ode))
                @test maximum(abs, r_ode.solution.z[end] .- z_ode_ex) <
                      (m.s == 3 ? (T === Float64 ? 1e-6 : 1.0f-4) :
                       (T === Float64 ? 1e-3 : 5.0f-3))
            end

            # Orthogonal rotation: automatic Darboux splitting AND custom transformed (K_plus, L_plus)
            base, rot, Q = _mrk_rotated_wave(T; xstep = one(T) / 6)
            Kp_base = T[0 -1 0; 0 0 0; 0 0 0]
            Lp_base = T[0 0 -1; 0 0 0; 0 0 0]
            Kp_rot = Q * Kp_base * transpose(Q)
            Lp_rot = Q * Lp_base * transpose(Q)
            for (s, r) in ((2, 2), (3, 3))
                r_base = integrate(base, LobattoIIIAIIIBMRK(s, r); on_failure = :error)
                r_auto = integrate(rot, LobattoIIIAIIIBMRK(s, r); on_failure = :error)
                r_cust = integrate(
                    rot, LobattoIIIAIIIBMRK(; s = s, r = r, K_plus = Kp_rot, L_plus = Lp_rot);
                    on_failure = :error)
                assert_no_upcast(r_auto.solution.z[end], T)
                assert_no_upcast(r_cust.solution.z[end], T)
                N_r = length(xgrid(base))
                Z_b = reshape(collect(r_base.solution.z[end]), N_r, 3)
                Z_exp = Z_b * transpose(Q)
                scale = max(one(T), maximum(abs, Z_exp))
                # Both automatic Darboux splitting (canonically aligned via U_K = U_L)
                # and custom transformed (Q K_+ Q', Q L_+ Q') match the rotated reference.
                Z_c = reshape(collect(r_cust.solution.z[end]), N_r, 3)
                @test maximum(abs, Z_c .- Z_exp) ≤ T(64) * eps(T) * scale
                Z_a = reshape(collect(r_auto.solution.z[end]), N_r, 3)
                @test maximum(abs, Z_a .- Z_exp) ≤ T(64) * eps(T) * scale
            end
        end

        # BigFloat smoke & rotation agreement (< 1e-30) for automatic and custom splittings
        setprecision(BigFloat, 256) do
            base_b, rot_b, Q_b = _mrk_rotated_wave(BigFloat;
                timespan = (big"0.0", big"0.1"), timestep = big"0.05",
                xspan = (big"0.0", big"1.0"), xstep = big"0.25")
            Kp_b = BigFloat[0 -1 0; 0 0 0; 0 0 0]
            Lp_b = BigFloat[0 0 -1; 0 0 0; 0 0 0]
            rb = integrate(base_b, LobattoIIIAIIIBMRK(2, 2); on_failure = :error)
            ra = integrate(rot_b, LobattoIIIAIIIBMRK(2, 2); on_failure = :error)
            rr = integrate(
                rot_b,
                LobattoIIIAIIIBMRK(; s = 2, r = 2,
                    K_plus = Q_b * Kp_b * transpose(Q_b),
                    L_plus = Q_b * Lp_b * transpose(Q_b));
                on_failure = :error)
            assert_no_upcast(rb.solution.z[end], BigFloat)
            assert_no_upcast(ra.solution.z[end], BigFloat)
            assert_no_upcast(rr.solution.z[end], BigFloat)
            N_b = length(xgrid(base_b))
            Z_b = reshape(collect(rb.solution.z[end]), N_b, 3)
            Z_a = reshape(collect(ra.solution.z[end]), N_b, 3)
            Z_r = reshape(collect(rr.solution.z[end]), N_b, 3)
            @test maximum(abs, Z_a .- Z_b * transpose(Q_b)) < big"1e-30"
            @test maximum(abs, Z_r .- Z_b * transpose(Q_b)) < big"1e-30"
        end
    end

    @testset "Structural slab_sparsity_pattern and sparse Newton" begin
        methods_list = (
            GaussLegendreMRK(1, 1), GaussLegendreMRK(2, 2),
            LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3)
        )
        for T in (Float64, Float32)
            for m in methods_list
                # PeriodicVectorWave N in (2, 5, 6), SineGordon N in (6, 12), rotated Wave, and L=0
                probs = [
                    PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                        xstep = 2 * T(π) / 2),
                    PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                        xstep = 2 * T(π) / 5),
                    PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                        xstep = 2 * T(π) / 6),
                    SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 6),
                    _mrk_rotated_wave(T; timespan = (zero(T), T(1) / 10),
                        timestep = T(1) / 20, xstep = one(T) / 5)[2],
                    _mrk_ode_problem(T; timespan = (zero(T), T(1) / 10),
                        timestep = T(1) / 20, xstep = one(T) / 4)
                ]
                for prob in probs
                    int = GeometricIntegrator(prob, m)
                    P = slab_sparsity_pattern(m, int.caches)
                    @test P isa SparseMatrixCSC{Bool, Int}
                    x0 = copy(nlsolution(cache(int)))
                    # Perturb x0 slightly so nonlinear Jacobians are non-degenerate
                    for i in eachindex(x0)
                        x0[i] += T(1) / 10 * sin(T(i))
                    end
                    J_dense = ForwardDiff.jacobian(x0) do v
                        b = similar(v)
                        residual!(b, v, nothing, parameters(prob), int)
                        b
                    end
                    missed = 0
                    for col in axes(J_dense, 2), row in axes(J_dense, 1)

                        if !iszero(J_dense[row, col]) && !P[row, col]
                            missed += 1
                        end
                    end
                    @test missed == 0
                end

                # Linear nnz(P) scaling in N on SineGordon N = 6 vs N = 12
                sg6 = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 10,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                sg12 = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 10,
                    xspan = (zero(T), one(T)), xstep = one(T) / 12)
                P6 = slab_sparsity_pattern(m, GeometricIntegrator(sg6, m).caches)
                P12 = slab_sparsity_pattern(m, GeometricIntegrator(sg12, m).caches)
                @test count(P12) == 2 * count(P6)

                # Linear solver selection and sparse-vs-dense agreement
                int_sp = GeometricIntegrator(sg6, m)
                if T === Float64
                    @test solver(int_sp).method.linsolve isa
                          GeometricSolvers.UMFPACKFactorization
                else
                    @test solver(int_sp).method.linsolve isa
                          GeometricSolvers.LUFactorization
                end
                r_sp = integrate(sg6, m; on_failure = :error)
                r_dn = integrate(sg6, m;
                    solver = GeometricSolvers.Newton(; jacobian = AutoForwardDiff()),
                    on_failure = :error)
                scale = max(one(T), maximum(abs, r_dn.solution.z[end]))
                @test maximum(abs, r_sp.solution.z[end] .- r_dn.solution.z[end]) ≤
                      T(256) * eps(T) * scale
            end
        end

        # BigFloat uses LUFactorization
        setprecision(BigFloat, 128) do
            p_big = Wave.multisymplectic_problem(; T = BigFloat, bc = :periodic,
                timespan = (big"0.0", big"0.1"), timestep = big"0.05",
                xspan = (big"0.0", big"1.0"), xstep = big"0.25")
            @test solver(GeometricIntegrator(p_big, GaussLegendreMRK(2, 2))).method.linsolve isa
                  GeometricSolvers.LUFactorization
            @test solver(GeometricIntegrator(p_big, LobattoIIIAIIIBMRK(2, 2))).method.linsolve isa
                  GeometricSolvers.LUFactorization
        end
    end

    @testset "Discrete multisymplectic_residual for MRK schemes" begin
        methods_list = (
            GaussLegendreMRK(1, 1), GaussLegendreMRK(2, 2),
            LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3)
        )
        for T in (Float64, Float32)
            tol_fac = T(512) * eps(T)
            wave_p = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(15) / 100), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 5)
            sg_p = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(15) / 100), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 5)
            pvw_p = PeriodicVectorWave.multisymplectic_problem(; T = T,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                xstep = 2 * T(π) / 5)
            _, rot_p, _ = _mrk_rotated_wave(T; timespan = (zero(T), T(1) / 10),
                timestep = T(1) / 20, xstep = one(T) / 5)
            ode_p = _mrk_ode_problem(T; timespan = (zero(T), T(1) / 10),
                timestep = T(1) / 20, xstep = one(T) / 4)

            for m in methods_list
                for prob in (wave_p, sg_p, pvw_p, rot_p, ode_p)
                    r = integrate(prob, m; on_failure = :error)
                    a0 = r.traces[1].a
                    ndyn = length(a0)
                    c_m = cache(GeometricIntegrator(prob, m))
                    Lx = prob.xspan[2] - prob.xspan[1]
                    xa = prob.xspan[1]
                    k1 = 2 * T(π) / Lx
                    # Smooth non-collinear periodic tangents sampled at the scheme's spatial nodes
                    d1 = Vector{T}(undef, ndyn)
                    d2 = Vector{T}(undef, ndyn)
                    if m isa GaussLegendreMRK
                        N_p, r_p, r_K = c_m.N, c_m.r, c_m.r_K
                        for j in 1:N_p, mp in 1:r_p

                            xm = c_m.x_nodes[mp, j]
                            θ = k1 * (xm - xa)
                            base_idx = ((j - 1) * r_p + (mp - 1)) * r_K
                            for q in 1:r_K
                                ph = T(q) * T(7) / 10
                                d1[base_idx + q] = sin(θ + ph) +
                                                   (T(3) / 10) * cos(2 * θ - ph)
                                d2[base_idx + q] = cos(θ - ph) -
                                                   (T(1) / 4) * sin(2 * θ + ph)
                            end
                        end
                    else
                        M_p, p_K = c_m.M, c_m.p_K
                        for qnode in 1:M_p
                            xm = c_m.xs[qnode]
                            θ = k1 * (xm - xa)
                            base_idx = (qnode - 1) * 2 * p_K
                            for col in 1:(2 * p_K)
                                ph = T(col) * T(7) / 10
                                d1[base_idx + col] = sin(θ + ph) +
                                                     (T(3) / 10) * cos(2 * θ - ph)
                                d2[base_idx + col] = cos(θ - ph) -
                                                     (T(1) / 4) * sin(2 * θ + ph)
                            end
                        end
                    end

                    # When allow_z_proj && ndyn == N * state_dim (full-rank K on ode_p),
                    # plain vectors are ambiguous between node-major `a` and component-major `z`.
                    is_ambig = (ndyn == length(xgrid(prob)) * state_dim(prob)) &&
                               ((m isa GaussLegendreMRK && m.r == 1) ||
                                (m isa LobattoIIIAIIIBMRK && (m.r == 2 || c_m.p_L == 0)))
                    d1_arg = is_ambig ? (a = d1,) : d1
                    d2_arg = is_ambig ? (a = d2,) : d2
                    a0_arg = is_ambig ? (a = r.traces[1].a,) : r.traces[1].a
                    a1_arg = is_ambig ? (a = r.traces[2].a,) : r.traces[2].a
                    z_arg = is_ambig ? (a = zeros(T, ndyn),) : zeros(T, ndyn)

                    # 5-arg traces form
                    R_tr = multisymplectic_residual(prob, m, r.traces, d1_arg, d2_arg)
                    @test eltype(R_tr) === T
                    @test size(R_tr) == (length(xgrid(prob)), length(r.traces) - 1)
                    inv_dt = inv(timestep(prob))
                    scale = max(one(T), inv_dt * norm(d1) * norm(d2))
                    @test maximum(abs, R_tr) ≤ tol_fac * scale

                    # 6-arg single-step form (flat a vector, or `(; a)` when ambiguous with `z`)
                    R_6 = multisymplectic_residual(
                        prob, m, a0_arg, a1_arg, d1_arg, d2_arg)
                    @test eltype(R_6) === T
                    @test maximum(abs, R_6 .- R_tr[:, 1]) ≤ T(16) * eps(T) * scale

                    # Zero tangent gives exact zeros
                    R_z = multisymplectic_residual(
                        prob, m, r.traces[1], r.traces[2], z_arg, d2_arg)
                    @test eltype(R_z) === T && all(iszero, R_z)
                end
            end

            # Ambiguous plain-vector refusal when ndyn == N * state_dim (full-rank K, L = 0)
            # and exact `(; z)` projection agreement for component-major basis tangents
            for m in (GaussLegendreMRK(1, 1), LobattoIIIAIIIBMRK(2, 2))
                r_o = integrate(ode_p, m; on_failure = :error)
                nd_o = length(r_o.traces[1].a)
                e1_o = zeros(T, nd_o)
                e2_o = zeros(T, nd_o)
                e1_o[1] = one(T)
                e2_o[2] = one(T)
                @test_throws r"^ArgumentError: multisymplectic_residual: plain vector .* is ambiguous" multisymplectic_residual(
                    ode_p, m, r_o.traces[1].z, r_o.traces[2].z, e1_o, e2_o)
                @test_throws r"^ArgumentError: multisymplectic_residual: plain vector .* is ambiguous" multisymplectic_residual(
                    ode_p, m, r_o.traces, e1_o, e2_o)
                R_z_nt = multisymplectic_residual(
                    ode_p, m, (z = r_o.traces[1].z,), (z = r_o.traces[2].z,),
                    (z = e1_o,), (z = e2_o,))
                @test eltype(R_z_nt) === T
                scale_o = max(one(T), inv(timestep(ode_p)))
                @test maximum(abs, R_z_nt) ≤ tol_fac * scale_o
            end

            # Plain N*n z-vector input acceptance for Gauss(1,1) and Lobatto(2,2)
            for m in (GaussLegendreMRK(1, 1), LobattoIIIAIIIBMRK(2, 2))
                r = integrate(wave_p, m; on_failure = :error)
                N_w = length(xgrid(wave_p))
                ntot = N_w * state_dim(wave_p)
                dz1 = T[sin(T(k)) for k in 1:ntot]
                dz2 = T[cos(T(k)) for k in 1:ntot]
                R_zvec = multisymplectic_residual(
                    wave_p, m, r.traces[1].z, r.traces[2].z, dz1, dz2)
                @test eltype(R_zvec) === T
                scale = max(one(T), inv(timestep(wave_p)) * norm(dz1) * norm(dz2))
                @test maximum(abs, R_zvec) ≤ tol_fac * scale
            end

            # Extreme opposing tangent scales (no overflow to NaN/Inf; scale-invariant)
            scales_ext = T === Float64 ? (T(1e155), T(1e307)) : (T(1e18), T(1e36))
            for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))
                r = integrate(sg_p, m; on_failure = :error)
                ndyn = length(r.traces[1].a)
                d1 = T[sin(T(7) / 10 * k) for k in 1:ndyn]
                d2 = T[cos(T(11) / 10 * k) for k in 1:ndyn]
                R_ref = multisymplectic_residual(sg_p, m, r.traces[1], r.traces[2], d1, d2)
                scale = max(one(T), inv(timestep(sg_p)) * norm(d1) * norm(d2))
                for big_s in scales_ext
                    sml_s = inv(big_s)
                    R_ext = multisymplectic_residual(
                        sg_p, m, r.traces[1], r.traces[2], big_s .* d1, sml_s .* d2)
                    @test all(isfinite, R_ext)
                    @test maximum(abs, R_ext) ≤ tol_fac * scale
                    @test maximum(abs, R_ext .- R_ref) ≤ tol_fac * scale
                end
            end
        end

        # Independent central-FD tangents in 8-arg form + perturbed top tangent negative control
        sg64 = SineGordon.multisymplectic_problem(; T = Float64, bc = :periodic,
            timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.2)
        for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))
            r = integrate(sg64, m; on_failure = :error)
            a0 = copy(r.traces[1].a)
            ndyn = length(a0)
            d1_0 = [sin(0.7 * k + 0.3) for k in 1:ndyn]
            d2_0 = [cos(1.1 * k - 0.2) for k in 1:ndyn]
            # Step map on dynamical state a via single-step solver
            function step_a(a_in)
                int = GeometricIntegrator(sg64, m)
                c = cache(int)
                sol = GeometricSolution(sg64)
                ss = solutionstep(int, sol[0])
                sol_cur = State(timestep(sg64), (z = current(ss).z,))
                copyto!(c.a, a_in)
                c.steps = 1
                initial_guess!(
                    sol_cur, history(ss), parameters(sg64), int)
                integrate_step!(
                    sol_cur, history(ss), parameters(sg64), int)
                return copy(vec(c.a))
            end
            eps_fd = 1e-6
            d1_1_fd = (step_a(a0 .+ eps_fd .* d1_0) .- step_a(a0 .- eps_fd .* d1_0)) ./
                      (2 * eps_fd)
            d2_1_fd = (step_a(a0 .+ eps_fd .* d2_0) .- step_a(a0 .- eps_fd .* d2_0)) ./
                      (2 * eps_fd)
            R_fd = multisymplectic_residual(
                sg64, m, r.traces[1], r.traces[2], d1_0, d1_1_fd, d2_0, d2_1_fd)
            @test maximum(abs, R_fd) < 1e-6

            d1_1_bad = copy(d1_1_fd)
            d1_1_bad .+= 1e-2
            R_bad = multisymplectic_residual(
                sg64, m, r.traces[1], r.traces[2], d1_0, d1_1_bad, d2_0, d2_1_fd)
            @test maximum(abs, R_bad) > 1e-2
        end

        # Forced nonlinear SineGordon step-time propagation via top_trace.t in Float64 and Float32
        # (t0 != 0, non-power-of-two dt = 0.1): 5-arg traces, 6-arg steps 2 & 3, 8-arg FD at step 2,
        # and reset!(c) restoring top_trace(c).t == first(timespan(problem)).
        for T in (Float64, Float32)
            base_sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (T(3) / 10, T(6) / 10), timestep = T(1) / 10,
                xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 10)
            Lx_sg = base_sg.xspan[2] - base_sg.xspan[1]
            k_sg = 2 * T(π) / Lx_sg
            xa_sg = base_sg.xspan[1]
            f_sg = (t, xpt, p) -> (
                (T(7) / 10) * sin(k_sg * (xpt - xa_sg) + (T(19) / 10) * t),
                (T(3) / 10) * cos(k_sg * (xpt - xa_sg) - (T(11) / 10) * t),
                (T(1) / 2) * sin(2 * k_sg * (xpt - xa_sg) + (T(23) / 10) * t)
            )
            prob_fsg = MultisymplecticPDEProblem(
                base_sg.K, base_sg.L, hamiltonian(base_sg);
                D = 1, bc = :periodic, ics_function = base_sg.ics_function,
                timespan = base_sg.timespan, timestep = base_sg.timestep,
                xspan = base_sg.xspan, xstep = base_sg.xstep,
                params = parameters(base_sg), forcing = f_sg)
            tol_fsg = T(256) * eps(T)
            for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
                int_fsg = GeometricIntegrator(prob_fsg, m)
                c_fsg = cache(int_fsg)
                @test top_trace(c_fsg).t === first(timespan(prob_fsg))
                r_fsg = integrate(int_fsg; on_failure = :error)
                @test length(r_fsg.traces) == 3
                for k in 1:3
                    @test r_fsg.traces[k].t isa T
                    @test isapprox(
                        r_fsg.traces[k].t, first(timespan(prob_fsg)) +
                                           T(k) * timestep(prob_fsg);
                        atol = T(16) * eps(T))
                end
                reset!(c_fsg)
                @test top_trace(c_fsg).t === first(timespan(prob_fsg))

                ndyn = length(r_fsg.traces[1].a)
                d1_0 = Vector{T}(undef, ndyn)
                d2_0 = Vector{T}(undef, ndyn)
                if m isa GaussLegendreMRK
                    for j in 1:c_fsg.N, mp in 1:c_fsg.r

                        θ = k_sg * (c_fsg.x_nodes[mp, j] - xa_sg)
                        bidx = ((j - 1) * c_fsg.r + (mp - 1)) * c_fsg.r_K
                        for q in 1:c_fsg.r_K
                            ph = T(q) * T(7) / 10
                            d1_0[bidx + q] = sin(θ + ph) + (T(3) / 10) * cos(2 * θ - ph)
                            d2_0[bidx + q] = cos(θ - ph) - (T(1) / 4) * sin(2 * θ + ph)
                        end
                    end
                else
                    for qnode in 1:c_fsg.M
                        θ = k_sg * (c_fsg.xs[qnode] - xa_sg)
                        bidx = (qnode - 1) * 2 * c_fsg.p_K
                        for col in 1:(2 * c_fsg.p_K)
                            ph = T(col) * T(7) / 10
                            d1_0[bidx + col] = sin(θ + ph) + (T(3) / 10) * cos(2 * θ - ph)
                            d2_0[bidx + col] = cos(θ - ph) - (T(1) / 4) * sin(2 * θ + ph)
                        end
                    end
                end
                scale = max(one(T), inv(timestep(prob_fsg)) * norm(d1_0) * norm(d2_0))

                R5_f = multisymplectic_residual(prob_fsg, m, r_fsg.traces, d1_0, d2_0)
                @test eltype(R5_f) === T && size(R5_f) == (length(xgrid(prob_fsg)), 2)
                @test maximum(abs, R5_f) ≤ tol_fsg * scale

                R6_12 = multisymplectic_residual(
                    prob_fsg, m, r_fsg.traces[1], r_fsg.traces[2], d1_0, d2_0)
                R6_23 = multisymplectic_residual(
                    prob_fsg, m, r_fsg.traces[2], r_fsg.traces[3], d1_0, d2_0)
                @test eltype(R6_12) === T && maximum(abs, R6_12) ≤ tol_fsg * scale
                @test eltype(R6_23) === T && maximum(abs, R6_23) ≤ tol_fsg * scale
                @test maximum(abs, R6_12 .- R5_f[:, 1]) ≤ T(16) * eps(T) * scale

                # Independent central-FD step tangents at step 2 (t_end = t0 + 2*dt)
                a1 = copy(r_fsg.traces[1].a)
                t_end_s2 = first(timespan(prob_fsg)) + T(2) * timestep(prob_fsg)
                function _step_a_forced(a_in)
                    int_s = GeometricIntegrator(prob_fsg, m)
                    c_s = cache(int_s)
                    copyto!(c_s.a, a_in)
                    c_s.steps = 1
                    sol_s = State(t_end_s2,
                        (z = AlgebraicVariable(zeros(T, c_s.N * c_s.n)),))
                    initial_guess!(sol_s, nothing, parameters(prob_fsg), int_s)
                    integrate_step!(sol_s, nothing, parameters(prob_fsg), int_s)
                    return copy(vec(c_s.a))
                end
                eps_fd = T === Float64 ? 1e-6 : 5.0f-3
                d1_1_fd = (_step_a_forced(a1 .+ eps_fd .* d1_0) .-
                           _step_a_forced(a1 .- eps_fd .* d1_0)) ./ (T(2) * eps_fd)
                d2_1_fd = (_step_a_forced(a1 .+ eps_fd .* d2_0) .-
                           _step_a_forced(a1 .- eps_fd .* d2_0)) ./ (T(2) * eps_fd)
                R8_s2 = multisymplectic_residual(
                    prob_fsg, m, r_fsg.traces[1], r_fsg.traces[2],
                    d1_0, d1_1_fd, d2_0, d2_1_fd)
                @test eltype(R8_s2) === T
                @test maximum(abs, R8_s2) < (T === Float64 ? 1e-6 : 5.0f-2)
            end
        end

        # BigFloat smoke (< 1e-30)
        setprecision(BigFloat, 256) do
            p_big = SineGordon.multisymplectic_problem(; T = BigFloat, bc = :periodic,
                timespan = (big"0.0", big"0.1"), timestep = big"0.05",
                xspan = (big"0.0", big"1.0"), xstep = big"0.25")
            for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
                r = integrate(p_big, m; on_failure = :error)
                ndyn = length(r.traces[1].a)
                d1 = [sin(big"0.7" * k) for k in 1:ndyn]
                d2 = [cos(big"1.1" * k) for k in 1:ndyn]
                R_b = multisymplectic_residual(p_big, m, r.traces, d1, d2)
                @test eltype(R_b) === BigFloat
                @test maximum(abs, R_b) < big"1e-30"
            end
        end

        # Validation refusals in multisymplectic_residual (including base-step failures,
        # timestamps, problem/splitting guards, 8-arg δz1_1/δz2_1, traces[2], and z-vector limits)
        wp = Wave.multisymplectic_problem(; bc = :periodic,
            timespan = (0.0, 0.15), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
        wp_dir = Wave.multisymplectic_problem(; bc = :dirichlet,
            timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
        wp_zeroK = MultisymplecticPDEProblem(zeros(3, 3), wp.L, hamiltonian(wp);
            D = 1, bc = :periodic, ics_function = wp.ics_function,
            timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25,
            params = parameters(wp))

        # Base nonlinear step failures: NONFINITE (ends_run) and MAXITERS (non-ends_run)
        H_nan = let u = Symbolics.variable(:up_mrk), p = Symbolics.variable(:pp_mrk),
            pi = Symbolics.variable(:pip_mrk)

            MultisymplecticHamiltonian(exp(u^2) + (p^2 - pi^2) / 2, [u, p, pi])
        end
        prob_fail_nf = MultisymplecticPDEProblem(
            [0.0 -1.0 0.0; 1.0 0.0 0.0; 0.0 0.0 0.0],
            [0.0 0.0 -1.0; 0.0 0.0 0.0; 1.0 0.0 0.0],
            H_nan; D = 1, bc = :periodic,
            ics_function = (xs, p) -> hcat(
                fill(100.0, length(xs)), zeros(length(xs)), zeros(length(xs))),
            timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
        H_noroot = let u = Symbolics.variable(:uq_nr), p = Symbolics.variable(:pq_nr)
            MultisymplecticHamiltonian(p^2 / 2 - u^3 / 3 - 100 * u, [u, p])
        end
        prob_fail_mi = MultisymplecticPDEProblem(
            [0.0 -1.0; 1.0 0.0], zeros(2, 2), H_noroot;
            D = 1, bc = :periodic, ics_function = (xs, p) -> zeros(length(xs), 2),
            timespan = (0.0, 2.0), timestep = 2.0, xspan = (0.0, 1.0), xstep = 0.5)

        for (m_nf, nd_nf) in ((GaussLegendreMRK(2, 2), 16), (LobattoIIIAIIIBMRK(2, 2), 8))
            a_nf = fill(100.0, nd_nf)
            @test_throws r"^ArgumentError: multisymplectic_residual: base nonlinear step failed with status" multisymplectic_residual(
                prob_fail_nf, m_nf, a_nf, a_nf, ones(nd_nf), collect(1.0:nd_nf))
        end
        for m_mi in (GaussLegendreMRK(1, 1), LobattoIIIAIIIBMRK(2, 2))
            a_mi = (a = zeros(4),)
            @test_throws r"^ArgumentError: multisymplectic_residual: base nonlinear step failed to converge \(status MAXITERS" multisymplectic_residual(
                prob_fail_mi, m_mi, a_mi, a_mi, (a = ones(4),), (a = collect(1.0:4.0),))
        end

        for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
            r = integrate(wp, m; on_failure = :error)
            ndyn = length(r.traces[1].a)
            d1 = ones(Float64, ndyn)
            d2 = collect(1.0:ndyn)

            @test_throws r"^ArgumentError: .* requires bc === :periodic" multisymplectic_residual(
                wp_dir, m, r.traces[1], r.traces[2], d1, d2)
            @test_throws r"^ArgumentError: .* requires a nonzero time structure matrix K" multisymplectic_residual(
                wp_zeroK, m, r.traces[1], r.traces[2], d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: needs at least 2 traces, got 0" multisymplectic_residual(
                wp, m, Any[], d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: needs at least 2 traces, got 1" multisymplectic_residual(
                wp, m, [r.traces[1]], d1, d2)
            @test_throws r"^ArgumentError: offset arrays are not supported" multisymplectic_residual(
                wp, m, _MRKZeroBasedVector(r.traces), d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: Bool entries are not supported" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], trues(ndyn), d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: expected real numeric entries" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], ComplexF64.(d1), d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: δz1_0 has element type" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], ForwardDiff.Dual.(d1, 1.0), d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: δz1_0 has element type" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], Float32.(d1), d2)
            d_nan = copy(d1)
            d_nan[1] = NaN
            @test_throws r"^ArgumentError: multisymplectic_residual: δz1_0 contains non-finite values" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d_nan, d2)
            d_inf = copy(d2)
            d_inf[1] = Inf
            @test_throws r"^ArgumentError: multisymplectic_residual: δz2_0 contains non-finite values" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d1, d_inf)
            @test_throws r"^ArgumentError: offset arrays are not supported" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], _MRKZeroBasedVector(d1), d2)
            @test_throws r"^DimensionMismatch: multisymplectic_residual: δz1_0 has length" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], ones(Float64, ndyn + 1), d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: state0 must carry field" multisymplectic_residual(
                wp, m, (foo = d1,), r.traces[2], d1, d2)

            # 8-arg δz1_1 and δz2_1 validation (NaN, Float32, offset, wrong length)
            @test_throws r"^ArgumentError: multisymplectic_residual: δz1_1 contains non-finite values" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d1, d_nan, d2, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: δz2_1 has element type" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d1, d1, d2, Float32.(d2))
            @test_throws r"^ArgumentError: offset arrays are not supported" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d1, _MRKZeroBasedVector(d1), d2, d2)
            @test_throws r"^DimensionMismatch: multisymplectic_residual: δz2_1 has length" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[2], d1, d1, d2, ones(Float64, ndyn + 1))

            # traces[2] validation
            bad_tr2_a = (a = d_nan, t = r.traces[2].t)
            @test_throws r"^ArgumentError: multisymplectic_residual: traces\[2\]\.a contains non-finite values" multisymplectic_residual(
                wp, m, [r.traces[1], bad_tr2_a], d1, d2)
            bad_tr2_t = (a = r.traces[2].a, t = NaN)
            @test_throws r"^ArgumentError: multisymplectic_residual: traces\[2\]\.t must be finite" multisymplectic_residual(
                wp, m, [r.traces[1], bad_tr2_t], d1, d2)

            # Timestamp validation (.t type/finiteness, inconsistent pairs, overflow-safe large t0)
            for (bad_t, pat) in (
                (true,
                r"^ArgumentError: multisymplectic_residual: state0\.t must not be Bool"),
                (ForwardDiff.Dual(0.05, 1.0),
                r"^ArgumentError: multisymplectic_residual: state0\.t must not be Dual"),
                (0.05f0,
                r"^ArgumentError: multisymplectic_residual: state0\.t has type Float32, expected Float64"),
                (
                NaN, r"^ArgumentError: multisymplectic_residual: state0\.t must be finite"),
                (
                Inf, r"^ArgumentError: multisymplectic_residual: state0\.t must be finite"),
                (1.0 + 0.0im,
                r"^ArgumentError: multisymplectic_residual: state0\.t must be a real scalar")
            )
                @test_throws pat multisymplectic_residual(
                    wp, m, (a = r.traces[1].a, t = bad_t), r.traces[2], d1, d2)
            end
            @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent" multisymplectic_residual(
                wp, m, r.traces[2], r.traces[1], d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent" multisymplectic_residual(
                wp, m, r.traces[1], r.traces[3], d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent" multisymplectic_residual(
                wp, m, [r.traces[1], r.traces[3]], d1, d2)

            # Large t0 = 1e8 and near-floatmax timestamp consistency without overflow
            t_big = 1e8
            R_big = multisymplectic_residual(
                wp, m, (a = r.traces[1].a, t = t_big),
                (a = r.traces[2].a, t = t_big + timestep(wp)), d1, d2)
            @test all(isfinite, R_big)
            @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent" multisymplectic_residual(
                wp, m, (a = r.traces[1].a, t = t_big),
                (a = r.traces[2].a, t = t_big + 2 * timestep(wp)), d1, d2)
            t_huge = floatmax(Float64) / 2
            R_huge = multisymplectic_residual(
                wp, m, (a = r.traces[1].a, t = t_huge),
                (a = r.traces[2].a, t = t_huge), d1, d2)
            @test all(isfinite, R_huge)
            @test_throws r"^ArgumentError: multisymplectic_residual: step timestamps .* are inconsistent" multisymplectic_residual(
                wp, m, (a = r.traces[1].a, t = -t_huge),
                (a = r.traces[2].a, t = t_huge), d1, d2)

            # Optional .z validation on state0, state1, and traces[2]
            z_nan = copy(r.traces[1].z)
            z_nan[1] = NaN
            @test_throws r"^ArgumentError: multisymplectic_residual: state0\.z contains non-finite values" multisymplectic_residual(
                wp, m, (a = r.traces[1].a, z = z_nan, t = r.traces[1].t), r.traces[2], d1, d2)
            @test_throws r"^DimensionMismatch: multisymplectic_residual: state1\.z has length" multisymplectic_residual(
                wp, m, r.traces[1],
                (a = r.traces[2].a, z = ones(Float64, 2), t = r.traces[2].t),
                d1, d2)
            @test_throws r"^ArgumentError: multisymplectic_residual: traces\[2\]\.z has element type" multisymplectic_residual(
                wp, m,
                [
                    r.traces[1], (a = r.traces[2].a, z = Float32.(r.traces[2].z),
                        t = r.traces[2].t)],
                d1,
                d2)
        end

        # Invalid splitting / V_L^T K != 0 refusal and plain z-vector refusal on r >= 2 / r >= 3
        Lp_rev_d = Matrix(-transpose([0.0 0.0 -1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: requires V_Lᵀ K == 0" multisymplectic_residual(
            wp, LobattoIIIAIIIBMRK(; L_plus = Lp_rev_d), ones(8), ones(8), ones(8), ones(8))
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: K_plus must satisfy K_plus - K_plusᵀ ≈ K" multisymplectic_residual(
            wp, LobattoIIIAIIIBMRK(; K_plus = zeros(3, 3)), ones(8), ones(8), ones(8), ones(8))
        ntot_wp = length(xgrid(wp)) * state_dim(wp)
        @test_throws r"^DimensionMismatch: multisymplectic_residual: state0 has length" multisymplectic_residual(
            wp, GaussLegendreMRK(2, 2), zeros(ntot_wp), zeros(ntot_wp), zeros(16), ones(16))
        @test_throws r"^DimensionMismatch: multisymplectic_residual: state0 has length" multisymplectic_residual(
            wp, LobattoIIIAIIIBMRK(3, 3), zeros(ntot_wp), zeros(ntot_wp), zeros(16), ones(16))
    end

    @testset "Domain-restricted multisymplectic_residual seeding, asymmetric (s != r), and coupled GaussLegendreMRK" begin
        K_m = [0 -1 0; 1 0 0; 0 0 0]
        L_m = [0 0 1; 0 0 0; -1 0 0]
        u_s = Symbolics.variable(:u_mrk_ex)
        p_s = Symbolics.variable(:p_mrk_ex)
        pi_s = Symbolics.variable(:pi_mrk_ex)

        # 1. Domain-restricted Hamiltonian S(u, p, π) = p²/2 - log(π) - π²/2 (π > 0):
        #    multisymplectic_residual must seed c.z from traces[k].z (or prob.ics fallback)
        #    rather than zeros.
        H_log = MultisymplecticHamiltonian(p_s^2 / 2 - log(pi_s) - pi_s^2 / 2, [
            u_s, p_s, pi_s])
        for T in (Float64, Float32)
            twopi = 2 * T(π)
            ics_log = (xs, p) -> hcat(
                (T(1) / 10) .* sin.(twopi .* xs),
                -(T(1) / 10) .* cos.(twopi .* xs),
                T(2) .+ (T(1) / 10) .* cos.(twopi .* xs))
            forcing_log = (t, x, p) -> begin
                θ = twopi * x - t
                pv = -(T(1) / 10) * cos(θ)
                piv = T(2) + (T(1) / 10) * cos(θ)
                ut = -(T(1) / 10) * cos(θ)
                pt = -(T(1) / 10) * sin(θ)
                ux = (T(1) / 10) * twopi * cos(θ)
                pix = -(T(1) / 10) * twopi * sin(θ)
                return (-pt + pix, ut - pv, -ux + inv(piv) + piv)
            end
            prob_log = MultisymplecticPDEProblem(
                T.(K_m), T.(L_m), H_log;
                bc = :periodic, ics_function = ics_log, forcing = forcing_log,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 5)
            tol_log = T(512) * eps(T)
            for m in (GaussLegendreMRK(1, 1), GaussLegendreMRK(2, 2),
                LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))
                r = integrate(prob_log, m; on_failure = :error)
                @test all(r.stats.converged)
                nd = length(r.traces[1].a)
                d1 = T[sin(T(7) / 10 * k) for k in 1:nd]
                d2 = T[cos(T(11) / 10 * k) for k in 1:nd]
                scale = max(one(T), inv(timestep(prob_log)) * norm(d1) * norm(d2))
                R5 = multisymplectic_residual(prob_log, m, r.traces, d1, d2)
                @test eltype(R5) === T && all(isfinite, R5)
                @test maximum(abs, R5) ≤ tol_log * scale
                R6 = multisymplectic_residual(
                    prob_log, m, r.traces[1], r.traces[2], d1, d2)
                @test eltype(R6) === T && maximum(abs, R6) ≤ tol_log * scale
                R5_no_z = multisymplectic_residual(
                    prob_log, m, [(a = tr.a, t = tr.t) for tr in r.traces], d1, d2)
                @test eltype(R5_no_z) === T && maximum(abs, R5_no_z) ≤ tol_log * scale
            end
        end

        # 2. Asymmetric stage pairs (s != r) with L != 0 on nonlinear SineGordon
        for T in (Float64, Float32)
            sg_a = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                timespan = (zero(T), T(1) / 10), timestep = T(1) / 20,
                xspan = (zero(T), one(T)), xstep = one(T) / 5)
            tol_a = T(512) * eps(T)
            for m in (GaussLegendreMRK(1, 2), GaussLegendreMRK(2, 1),
                LobattoIIIAIIIBMRK(2, 3), LobattoIIIAIIIBMRK(3, 2))
                int_a = GeometricIntegrator(sg_a, m)
                P = slab_sparsity_pattern(m, int_a.caches)
                x0 = copy(nlsolution(cache(int_a)))
                for idx in eachindex(x0)
                    x0[idx] += (T(1) / 10) * sin(T(idx))
                end
                J_dense = ForwardDiff.jacobian(x0) do v
                    b = similar(v)
                    residual!(b, v, nothing, parameters(sg_a), int_a)
                    b
                end
                missed = 0
                for col in axes(J_dense, 2), row in axes(J_dense, 1)

                    if !iszero(J_dense[row, col]) && !P[row, col]
                        missed += 1
                    end
                end
                @test missed == 0

                r = integrate(sg_a, m; on_failure = :error)
                assert_no_upcast(r.solution.z[end], T)
                @test all(r.stats.converged)
                nd = length(r.traces[1].a)
                d1 = T[sin(T(7) / 10 * k) for k in 1:nd]
                d2 = T[cos(T(11) / 10 * k) for k in 1:nd]
                scale = max(one(T), inv(timestep(sg_a)) * norm(d1) * norm(d2))
                R_a = multisymplectic_residual(sg_a, m, r.traces, d1, d2)
                @test eltype(R_a) === T && maximum(abs, R_a) ≤ tol_a * scale
            end
        end

        # 3. Non-separable Hamiltonians (coupling V_L and V_L^⊥) on GaussLegendreMRK
        H_cpl_lin = MultisymplecticHamiltonian(
            (p_s^2 - pi_s^2) / 2 + (4 // 10) * u_s * pi_s + (3 // 10) * p_s * pi_s,
            [u_s, p_s, pi_s])
        H_cpl_nl = MultisymplecticHamiltonian(
            (p_s^2 - (1 + (3 // 10) * sin(u_s)) * pi_s^2) / 2, [u_s, p_s, pi_s])
        ics_cpl = (xs, p) -> hcat(
            sin.(2π .* xs), cos.(2π .* xs), 0.5 .* cos.(2π .* xs))
        for H_cpl in (H_cpl_lin, H_cpl_nl)
            prob_cpl = MultisymplecticPDEProblem(
                Float64.(K_m), Float64.(L_m), H_cpl;
                bc = :periodic, ics_function = ics_cpl,
                timespan = (0.0, 0.1), timestep = 0.05,
                xspan = (0.0, 1.0), xstep = 0.2)
            for m in (GaussLegendreMRK(1, 2), GaussLegendreMRK(2, 1), GaussLegendreMRK(2, 2))
                int_c = GeometricIntegrator(prob_cpl, m)
                P = slab_sparsity_pattern(m, int_c.caches)
                x0 = copy(nlsolution(cache(int_c)))
                for idx in eachindex(x0)
                    x0[idx] += 0.1 * sin(Float64(idx))
                end
                J_dense = ForwardDiff.jacobian(x0) do v
                    b = similar(v)
                    residual!(b, v, nothing, parameters(prob_cpl), int_c)
                    b
                end
                missed = 0
                for col in axes(J_dense, 2), row in axes(J_dense, 1)

                    if !iszero(J_dense[row, col]) && !P[row, col]
                        missed += 1
                    end
                end
                @test missed == 0

                r = integrate(prob_cpl, m; on_failure = :error)
                @test all(r.stats.converged)
                nd = length(r.traces[1].a)
                d1 = [sin(0.7 * k) for k in 1:nd]
                d2 = [cos(1.1 * k) for k in 1:nd]
                scale = max(1.0, inv(timestep(prob_cpl)) * norm(d1) * norm(d2))
                R_c = multisymplectic_residual(prob_cpl, m, r.traces, d1, d2)
                @test maximum(abs, R_c) ≤ 512 * eps(Float64) * scale
            end
        end

        # 4th-order spatial convergence for GaussLegendreMRK(2, 2) on forced coupled linear PDE
        u_fc(t, x) = sin(2π * x - t) + 0.3 * cos(4π * x + 2t)
        p_fc(t, x) = -cos(2π * x - t) - 0.6 * sin(4π * x + 2t)
        pi_fc(t, x) = 2π * cos(2π * x - t) - 1.2π * sin(4π * x + 2t)
        ics_fc = (xs, p) -> hcat(u_fc.(0.0, xs), p_fc.(0.0, xs), pi_fc.(0.0, xs))
        sol_fc = (t, xs, p) -> vcat(u_fc.(t, xs), p_fc.(t, xs), pi_fc.(t, xs))
        forcing_fc = (t, x, p) -> begin
            uv = u_fc(t, x)
            pv = p_fc(t, x)
            piv = pi_fc(t, x)
            ut = -cos(2π * x - t) - 0.6 * sin(4π * x + 2t)
            pt = -sin(2π * x - t) - 1.2 * cos(4π * x + 2t)
            ux = 2π * cos(2π * x - t) - 1.2π * sin(4π * x + 2t)
            pix = -4π^2 * sin(2π * x - t) - 4.8π^2 * cos(4π * x + 2t)
            return (-pt + pix - 0.4 * piv, ut - (pv + 0.3 * piv),
                -ux - (-piv + 0.4 * uv + 0.3 * pv))
        end
        eu_c, ep_c = Float64[], Float64[]
        for N in (8, 16, 32)
            pr = MultisymplecticPDEProblem(
                Float64.(K_m), Float64.(L_m), H_cpl_lin;
                bc = :periodic, ics_function = ics_fc, forcing = forcing_fc,
                solutions = sol_fc, timespan = (0.0, 0.2), timestep = 0.01,
                xspan = (0.0, 1.0), xstep = 1.0 / N)
            res = integrate(pr, GaussLegendreMRK(2, 2); on_failure = :error)
            zex = sol_fc(0.2, collect(xgrid(pr)), nothing)
            zk = res.solution.z[end]
            push!(eu_c, maximum(abs, zk[1:N] .- zex[1:N]))
            push!(ep_c, maximum(abs, zk[(N + 1):(2 * N)] .- zex[(N + 1):(2 * N)]))
        end
        @test log2(eu_c[2] / eu_c[3]) ≥ 3.8
        @test log2(ep_c[2] / ep_c[3]) ≥ 3.8
    end

    @testset "Warm 0 B residual! and roundoff_bound allocations" begin
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(collect, Float64[1.0, 2.0, 3.0, 4.0]) > 0
            for T in (Float64, Float32)
                prob_u = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                prob_f = _mrk_forced_wave(T; timespan = (zero(T), T(2) / 10),
                    timestep = T(1) / 20, xspan = (zero(T), one(T)), xstep = one(T) / 6)
                prob_pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 6)
                for m in (GaussLegendreMRK(1, 1), GaussLegendreMRK(),
                    LobattoIIIAIIIBMRK(), LobattoIIIAIIIBMRK(3, 3))
                    int_u = GeometricIntegrator(prob_u, m)
                    x_u = copy(nlsolution(cache(int_u)))
                    b_u = similar(x_u)
                    @test min_allocated(
                        residual!, b_u, x_u, nothing, parameters(prob_u), int_u) == 0
                    @test min_allocated(
                        roundoff_bound, x_u, nothing, parameters(prob_u), int_u) == 0

                    int_f = GeometricIntegrator(prob_f, m)
                    x_f = copy(nlsolution(cache(int_f)))
                    b_f = similar(x_f)
                    ss_f = solutionstep(int_f, GeometricSolution(prob_f)[0])
                    sol_f = State(first(timespan(prob_f)) + timestep(prob_f),
                        (z = current(ss_f).z,))
                    @test min_allocated(
                        residual!, b_f, x_f, sol_f, parameters(prob_f), int_f) == 0
                    @test min_allocated(
                        roundoff_bound, x_f, sol_f, parameters(prob_f), int_f) == 0
                end
                for m in (GaussLegendreMRK(), LobattoIIIAIIIBMRK())
                    int_p = GeometricIntegrator(prob_pvw, m)
                    x_p = copy(nlsolution(cache(int_p)))
                    b_p = similar(x_p)
                    @test min_allocated(
                        residual!, b_p, x_p, nothing, parameters(prob_pvw), int_p) == 0
                    @test min_allocated(
                        roundoff_bound, x_p, nothing, parameters(prob_pvw), int_p) == 0
                end
            end
        end
    end
end
