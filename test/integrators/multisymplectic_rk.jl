using ForwardDiff
using GeometricBase: State, interface_violations, parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, history,
                                initial_guess!, integrate_step!, nlsolution, residual!,
                                solutionstep, solver
using GeometricSolvers
using GeometricSolutions: GeometricSolution
using LinearAlgebra: I, norm, transpose
using SparseArrays: SparseMatrixCSC
using MultisymplecticIntegrators
using MultisymplecticIntegrators: AutoForwardDiff, _ms_box_subspaces,
                                  _resolve_lobatto_splittings, _tableau_gauss,
                                  _tableau_lobatto, has_roundoff_bound, point_parameters,
                                  roundoff_bound, slab_sparsity_pattern
using Symbolics
using Test

include("../helpers/testsetup.jl")

struct _MRKZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MRKZeroBasedVector) = (length(v.data),)
Base.axes(v::_MRKZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::_MRKZeroBasedVector, i::Int) = v.data[i + 1]

struct _MRKZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(m::_MRKZeroBasedMatrix) = size(m.data)
Base.axes(m::_MRKZeroBasedMatrix) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.getindex(m::_MRKZeroBasedMatrix, i::Int, j::Int) = m.data[i + 1, j + 1]

# Concrete function-barrier allocation helper (warm-up once, minimum of 5 warm readings).
function _mrk_min_allocated(f::F, args...; kw...) where {F}
    f(args...; kw...)
    best = typemax(Int)
    for _ in 1:5
        b = @allocated f(args...; kw...)
        b < best && (best = b)
    end
    return best
end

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

# Independent 1-step residual oracle for `GaussLegendreMRK`: directly evaluates the RK stage
# equations and spatial face continuity from the solved stage vector `x` without calling `residual!`.
function _independent_gauss_mrk_residual(prob::MultisymplecticPDEProblem{T},
        method::GaussLegendreMRK{S, R}, x::AbstractVector{T},
        a0::Array{T, 3}, t0::T) where {T <: AbstractFloat, S, R}
    Q_K, Q_L, K_tilde, L_tilde = _ms_box_subspaces(prob, "oracle")
    at, _, ct = _tableau_gauss(T, Val(S))
    ax, bx, cx = _tableau_gauss(T, Val(R))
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

# Independent 1-step residual oracle for `LobattoIIIAIIIBMRK`: directly evaluates all shared-node
# PDE, time Lobatto IIIA/IIIB, space Lobatto IIIA, and space Lobatto IIIB face continuity equations.
function _independent_lobatto_mrk_residual(prob::MultisymplecticPDEProblem{T},
        method::LobattoIIIAIIIBMRK{S, R}, x::AbstractVector{T},
        a0::Matrix{T}, t0::T) where {T <: AbstractFloat, S, R}
    sub = _resolve_lobatto_splittings(prob, method, "oracle")
    U_K, V_K, C_K = sub.U_K, sub.V_K, sub.C_K
    U_L, V_L, C_L, W_L = sub.U_L, sub.V_L, sub.C_L, sub.W_L
    atA, atB, _, ct = _tableau_lobatto(T, Val(S))
    axA, axB, bx, cx = _tableau_lobatto(T, Val(R))
    grid = collect(xgrid(prob))
    N = length(grid)
    n = state_dim(prob)
    p_K = size(U_K, 2)
    p_L = size(U_L, 2)
    n_w = n - p_L
    M = p_L > 0 ? N * (R - 1) : N
    dt = timestep(prob)
    dx = (xspan(prob)[2] - xspan(prob)[1]) / T(N)
    CLt_inv = p_L > 0 ? inv(Matrix{T}(transpose(C_L))) : zeros(T, 0, 0)
    node_idx(j, m) = p_L == 0 ? j :
                     (m == R ? (mod1(j + 1, N) - 1) * (R - 1) + 1 : (j - 1) * (R - 1) + m)
    st_iq = n + 2 * p_K
    off_bP = S * M * st_iq
    nunk = off_bP + N * S * p_L
    idx_iq(i, q) = ((q - 1) * S + (i - 1)) * st_iq
    idx_bP(j, i) = off_bP + ((j - 1) * S + (i - 1)) * p_L

    res = zeros(T, nunk)
    H = hamiltonian(prob)
    params = parameters(prob)
    grad_w_acc = zeros(T, n_w, S, M)
    grad_w_cnt = zeros(Int, M)
    lQ_cell = zeros(T, p_L, R, S, N)

    if p_L > 0
        for j in 1:N, i in 1:S

            bP_ji = [x[idx_bP(j, i) + c] for c in 1:p_L]
            ti = t0 + ct[i] * dt
            for m in 1:R
                q = node_idx(j, m)
                w_iq = [x[idx_iq(i, q) + c] for c in 1:n_w]
                bP_ijm = copy(bP_ji)
                for mp in 1:R
                    qp = node_idx(j, mp)
                    lp_off = idx_iq(i, qp) + n_w + 2 * p_K
                    for c in 1:p_L
                        bP_ijm[c] += dx * axB[m, mp] * x[lp_off + c]
                    end
                end
                Z_ijm = W_L * w_iq .+ V_L * bP_ijm
                xm = grid[j] + cx[m] * dx
                g = gradient_S(H, Z_ijm, point_parameters(params, xm))
                if prob.forcing !== nothing
                    fv = prob.forcing(ti, xm, params)
                    for k in 1:n
                        g[k] += convert(T, fv[k])
                    end
                end
                lQ_cell[:, m, i, j] .= -(CLt_inv * (transpose(V_L) * g))
                grad_w_acc[:, i, q] .+= transpose(W_L) * g
                if i == 1
                    grad_w_cnt[q] += 1
                end
            end
        end
    else
        for q in 1:M, i in 1:S

            ti = t0 + ct[i] * dt
            Z_iq = [x[idx_iq(i, q) + c] for c in 1:n]
            g = gradient_S(H, Z_iq, point_parameters(params, grid[q]))
            if prob.forcing !== nothing
                fv = prob.forcing(ti, grid[q], params)
                for k in 1:n
                    g[k] += convert(T, fv[k])
                end
            end
            grad_w_acc[:, i, q] .= g
            if i == 1
                grad_w_cnt[q] = 1
            end
        end
    end

    for q in 1:M
        inv_cnt = inv(T(grad_w_cnt[q]))
        aQ_q = a0[1:p_K, q]
        aP_q = a0[(p_K + 1):(2 * p_K), q]
        for i in 1:S
            base = idx_iq(i, q)
            w_iq = [x[base + c] for c in 1:n_w]
            kQ_iq = [x[base + n_w + c] for c in 1:p_K]
            kP_iq = [x[base + n_w + p_K + c] for c in 1:p_K]
            lP_iq = [x[base + n_w + 2 * p_K + c] for c in 1:p_L]
            lhs_full = U_K * (C_K * kP_iq) .- V_K * (transpose(C_K) * kQ_iq)
            if p_L > 0
                lhs_full .+= U_L * (C_L * lP_iq)
            end
            lhs = transpose(W_L) * lhs_full
            rhs_w = grad_w_acc[:, i, q] .* inv_cnt
            for c in 1:n_w
                res[base + c] = lhs[c] - rhs_w[c]
            end
            z_w = W_L * w_iq
            r_aQ = transpose(U_K) * z_w .- aQ_q
            r_aP = transpose(V_K) * z_w .- aP_q
            for ip in 1:S
                bp = idx_iq(ip, q)
                for c in 1:p_K
                    r_aQ[c] -= dt * atA[i, ip] * x[bp + n_w + c]
                    r_aP[c] -= dt * atB[i, ip] * x[bp + n_w + p_K + c]
                end
            end
            for c in 1:p_K
                res[base + n_w + c] = r_aQ[c]
                res[base + n_w + p_K + c] = r_aP[c]
            end
        end
    end

    if p_L > 0
        for j in 1:N, i in 1:S

            q1 = node_idx(j, 1)
            w1 = [x[idx_iq(i, q1) + c] for c in 1:n_w]
            bQ1 = transpose(U_L) * (W_L * w1)
            for m in 2:R
                qm = node_idx(j, m)
                wm = [x[idx_iq(i, qm) + c] for c in 1:n_w]
                bQm = transpose(U_L) * (W_L * wm)
                r_bQ = bQm .- bQ1
                for mp in 1:R
                    r_bQ .-= dx * axA[m, mp] .* lQ_cell[:, mp, i, j]
                end
                slot = idx_iq(i, node_idx(j, m - 1)) + n_w + 2 * p_K
                for c in 1:p_L
                    res[slot + c] = r_bQ[c]
                end
            end
            j_next = mod1(j + 1, N)
            r_bP = [x[idx_bP(j_next, i) + c] - x[idx_bP(j, i) + c] for c in 1:p_L]
            for mp in 1:R
                lp_off = idx_iq(i, node_idx(j, mp)) + n_w + 2 * p_K
                for c in 1:p_L
                    r_bP[c] -= dx * bx[mp] * x[lp_off + c]
                end
            end
            for c in 1:p_L
                res[idx_bP(j, i) + c] = r_bP[c]
            end
        end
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
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer ≥ 1" GaussLegendreMRK(0)
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer ≥ 1" GaussLegendreMRK(-2)
        @test_throws r"^ArgumentError: GaussLegendreMRK: r must be an integer ≥ 1" GaussLegendreMRK(2, 0)
        @test_throws r"^ArgumentError: GaussLegendreMRK: s must be an integer ≥ 1" GaussLegendreMRK(1.5)
        @test_throws r"^ArgumentError: GaussLegendreMRK: r must be an integer ≥ 1" GaussLegendreMRK(;
            s = 2, r = "2")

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
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must be an integer ≥ 2" LobattoIIIAIIIBMRK(1)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: r must be an integer ≥ 2" LobattoIIIAIIIBMRK(2, 1)
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: s must be an integer ≥ 2" LobattoIIIAIIIBMRK(2.5)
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
        prob_bad_dx = Wave.multisymplectic_problem(; T = Float32, bc = :periodic,
            timespan = (0.0f0, 0.2f0), timestep = 0.1f0,
            xspan = (0.0f0, 4 * dt_tiny), xstep = dt_tiny)
        @test_throws r"^ArgumentError: GaussLegendreMRK: 1 / timestep\(problem\) is not finite" GeometricIntegrator(
            prob_bad_dt, GaussLegendreMRK())
        @test_throws r"^ArgumentError: GaussLegendreMRK: 1 / Δx is not finite" GeometricIntegrator(
            prob_bad_dx, GaussLegendreMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: 1 / timestep\(problem\) is not finite" GeometricIntegrator(
            prob_bad_dt, LobattoIIIAIIIBMRK())
        @test_throws r"^ArgumentError: LobattoIIIAIIIBMRK: 1 / Δx is not finite" GeometricIntegrator(
            prob_bad_dx, LobattoIIIAIIIBMRK())

        # Aliasing and runtime forcing validation (including Dual) for both MRK methods
        for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
            int = GeometricIntegrator(prob_wave, m)
            x = copy(nlsolution(cache(int)))
            @test_throws r"^ArgumentError: residual!: output vector b must not alias input vector x" residual!(
                x, x, nothing, parameters(prob_wave), int)
            @test_throws r"^ArgumentError: residual!: output vector b must not alias input vector x" residual!(
                view(x, :), x, nothing, parameters(prob_wave), int)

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
                r"^ArgumentError: residual!: forcing must return a Tuple or AbstractVector"),
                (() -> _MRKZeroBasedVector([1.0, 2.0, 3.0]),
                r"^ArgumentError: offset arrays are not supported"),
                (() -> (1.0, 2.0),
                r"^DimensionMismatch: residual!: forcing returned length 2, expected 3"),
                (() -> (true, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must not return Bool entries"),
                (() -> (ForwardDiff.Dual(1.0, 1.0), 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must not return Dual entries"),
                (() -> (1.0 + 2.0im, 0.0, 0.0),
                r"^ArgumentError: residual!: forcing must return real numeric entries")
            )
                bad_f = (t, xpt, p) -> t == 0.0 ? (0.0, 0.0, 0.0) : make_bad()
                prob_badf = _mrk_regrid_problem(prob_wave; forcing = bad_f)
                int_badf = GeometricIntegrator(prob_badf, m)
                ss = solutionstep(int_badf, GeometricSolution(prob_badf)[0])
                sol_cur = State(0.2, (z = current(ss).z,))
                xbf = copy(nlsolution(cache(int_badf)))
                bbf = similar(xbf)
                @test_throws err_pat residual!(
                    bbf, xbf, sol_cur, parameters(prob_badf), int_badf)
            end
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
    end

    @testset "GaussLegendreMRK(1, 1) exact equivalence to BoxScheme()" begin
        for T in (Float64, Float32)
            tol_factor = T(64) * eps(T)
            cases = [
                ("Wave",
                    Wave.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 7)),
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
                a0_saved = copy(c.a)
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

        # Order 4 simultaneous (Δt, Δx) refinement on periodic Wave (even and odd N)
        errs_even = Float64[]
        for (N, ns) in ((6, 6), (12, 12), (24, 24))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            assert_no_upcast(res.solution.z[end], Float64)
            assert_no_upcast(res.traces[end], Float64)
            z_ex = prob.solutions(0.4, collect(xgrid(prob)), parameters(prob))
            # u and p (im(K)) error
            err_up = maximum(abs, res.solution.z[end][1:(2 * N)] .- z_ex[1:(2 * N)])
            push!(errs_even, err_up)
        end
        @test log2(errs_even[2] / errs_even[3]) ≥ 3.8

        errs_odd = Float64[]
        for (N, ns) in ((5, 5), (10, 10), (20, 20))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.4, collect(xgrid(prob)), parameters(prob))
            err_u = maximum(abs, res.solution.z[end][1:N] .- z_ex[1:N])
            push!(errs_odd, err_u)
        end
        @test log2(errs_odd[2] / errs_odd[3]) ≥ 3.8

        # Separate Δt and Δx order-4 checks on Wave
        errs_dt = Float64[]
        for ns in (2, 4, 8)
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.8), timestep = 0.8 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        32)
            res = integrate(prob, GaussLegendreMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.8, collect(xgrid(prob)), parameters(prob))
            push!(errs_dt, maximum(abs, res.solution.z[end][1:32] .- z_ex[1:32]))
        end
        @test log2(errs_dt[2] / errs_dt[3]) ≥ 3.8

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
            @test maximum(abs, Z_r .- Z_exp) ≤ T(64) * eps(T) * scale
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
        # Independent 1-step residual oracle on forced Wave (t0 != 0) and SineGordon
        for T in (Float64, Float32)
            for (prob, m) in (
                (
                _mrk_forced_wave(
                    T; timespan = (T(3) / 10, T(4) / 10), timestep = T(1) / 20,
                    xspan = (T(1) / 5, T(17) / 10), xstep = T(3) / 10),
                LobattoIIIAIIIBMRK(2, 2)),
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
                    prob, m, x_star, a0_saved, prob.timespan[1])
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

        # Order 4 for LobattoIIIAIIIBMRK(3, 3) on Wave (trajectory-max over steps to average optical phase)
        errs4 = Float64[]
        for (N, ns) in ((6, 12), (12, 24), (24, 48))
            prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.4), timestep = 0.4 / ns, xspan = (0.0, 1.0), xstep = 1.0 /
                                                                                        N)
            res = integrate(prob, LobattoIIIAIIIBMRK(3, 3); on_failure = :error)
            assert_no_upcast(res.solution.z[end], Float64)
            assert_no_upcast(res.traces[end], Float64)
            g = collect(xgrid(prob))
            max_eu = 0.0
            for k in 1:ns
                z_ex = prob.solutions(k * (0.4 / ns), g, parameters(prob))
                eu = maximum(abs, res.solution.z[k][1:N] .- z_ex[1:N])
                eu > max_eu && (max_eu = eu)
            end
            push!(errs4, max_eu)
        end
        @test log2(errs4[2] / errs4[3]) ≥ 3.8

        # Forced Wave accuracy for both (2, 2) and (3, 3) (all 3 forcing components nonzero)
        errs_lf = Float64[]
        for (N, ns) in ((6, 6), (12, 12), (24, 24))
            prob = _mrk_forced_wave(Float64; timespan = (0.3, 0.7), timestep = 0.4 / ns,
                xspan = (0.2, 1.7), xstep = 1.5 / N)
            res = integrate(prob, LobattoIIIAIIIBMRK(2, 2); on_failure = :error)
            z_ex = prob.solutions(0.7, collect(xgrid(prob)), parameters(prob))
            push!(errs_lf, maximum(abs, res.solution.z[end][1:(2 * N)] .- z_ex[1:(2 * N)]))
        end
        @test log2(errs_lf[2] / errs_lf[3]) ≥ 1.85

        # Nonlinear SineGordon, PeriodicVectorWave (D=2), x-dependent Wave, L=0 ODE, and rotation
        for T in (Float64, Float32)
            for m in (LobattoIIIAIIIBMRK(2, 2), LobattoIIIAIIIBMRK(3, 3))
                sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                r_sg = integrate(sg, m; on_failure = :error)
                assert_no_upcast(r_sg.solution.z[end], T)
                assert_no_upcast(r_sg.traces[end], T)
                @test all(r_sg.stats.converged)

                pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 6)
                r_pvw = integrate(pvw, m; on_failure = :error)
                assert_no_upcast(r_pvw.solution.z[end], T)
                assert_no_upcast(r_pvw.traces[end], T)
                @test all(r_pvw.stats.converged)

                xd = _mrk_xdep_wave(T; xstep = 2 * T(π) / 6)
                r_xd = integrate(xd, m; on_failure = :error)
                assert_no_upcast(r_xd.solution.z[end], T)
                assert_no_upcast(r_xd.traces[end], T)
                @test all(r_xd.stats.converged)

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
                      T(64) * eps(T) * scale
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
            tol_fac = T(256) * eps(T)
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

                    # 5-arg traces form
                    R_tr = multisymplectic_residual(prob, m, r.traces, d1, d2)
                    @test eltype(R_tr) === T
                    @test size(R_tr) == (length(xgrid(prob)), length(r.traces) - 1)
                    inv_dt = inv(timestep(prob))
                    scale = max(one(T), inv_dt * norm(d1) * norm(d2))
                    @test maximum(abs, R_tr) ≤ tol_fac * scale

                    # 6-arg single-step form (flat a vector)
                    R_6 = multisymplectic_residual(
                        prob, m, r.traces[1].a, r.traces[2].a, d1, d2)
                    @test eltype(R_6) === T
                    @test maximum(abs, R_6 .- R_tr[:, 1]) ≤ T(16) * eps(T) * scale

                    # Zero tangent gives exact zeros
                    R_z = multisymplectic_residual(
                        prob, m, r.traces[1], r.traces[2], zeros(T, ndyn), d2)
                    @test eltype(R_z) === T && all(iszero, R_z)
                end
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

        # Validation refusals in multisymplectic_residual
        wp = Wave.multisymplectic_problem(; bc = :periodic,
            timespan = (0.0, 0.1), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.25)
        for m in (GaussLegendreMRK(2, 2), LobattoIIIAIIIBMRK(2, 2))
            r = integrate(wp, m; on_failure = :error)
            ndyn = length(r.traces[1].a)
            d1 = ones(Float64, ndyn)
            d2 = collect(1.0:ndyn)
            @test_throws r"^ArgumentError: multisymplectic_residual: needs at least 2 traces" multisymplectic_residual(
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
        end
    end

    @testset "Warm 0 B residual! and roundoff_bound allocations" begin
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test _mrk_min_allocated(collect, Float64[1.0, 2.0, 3.0, 4.0]) > 0
            for T in (Float64, Float32)
                prob_u = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(2) / 10), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                prob_f = _mrk_forced_wave(T; timespan = (zero(T), T(2) / 10),
                    timestep = T(1) / 20, xspan = (zero(T), one(T)), xstep = one(T) / 6)
                for m in (GaussLegendreMRK(), LobattoIIIAIIIBMRK())
                    int_u = GeometricIntegrator(prob_u, m)
                    x_u = copy(nlsolution(cache(int_u)))
                    b_u = similar(x_u)
                    @test _mrk_min_allocated(
                        residual!, b_u, x_u, nothing, parameters(prob_u), int_u) == 0
                    @test _mrk_min_allocated(
                        roundoff_bound, x_u, nothing, parameters(prob_u), int_u) == 0

                    int_f = GeometricIntegrator(prob_f, m)
                    x_f = copy(nlsolution(cache(int_f)))
                    b_f = similar(x_f)
                    ss_f = solutionstep(int_f, GeometricSolution(prob_f)[0])
                    sol_f = current(ss_f)
                    @test _mrk_min_allocated(
                        residual!, b_f, x_f, sol_f, parameters(prob_f), int_f) == 0
                    @test _mrk_min_allocated(
                        roundoff_bound, x_f, sol_f, parameters(prob_f), int_f) == 0
                end
            end
        end
    end
end
