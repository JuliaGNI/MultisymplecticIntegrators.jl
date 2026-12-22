using ForwardDiff
using GeometricBase: parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, nlsolution,
                                residual!, solutionstep, solver
using GeometricSolvers
using GeometricSolutions: GeometricSolution
using LinearAlgebra: I, norm, triu
using MultisymplecticIntegrators
using MultisymplecticIntegrators: AutoForwardDiff, _auto_nilpotent_splitting,
                                  _ms_pow2_scale, _subtract_ms_forcing!,
                                  _validate_and_convert_splitting,
                                  has_roundoff_bound, point_parameters, roundoff_bound,
                                  slab_sparsity_pattern
using Symbolics
using Test

include("../helpers/testsetup.jl")

# Minimal non-1-based wrappers to test 1-based indexing guards without extra dependencies.
struct _MSZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::_MSZeroBasedVector) = (length(v.data),)
Base.axes(v::_MSZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::_MSZeroBasedVector, i::Int) = v.data[i + 1]

struct _MSZeroBasedMatrix{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.size(m::_MSZeroBasedMatrix) = size(m.data)
Base.axes(m::_MSZeroBasedMatrix) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.getindex(m::_MSZeroBasedMatrix, i::Int, j::Int) = m.data[i + 1, j + 1]

# Concrete function-barrier allocation helper (warm-up once, minimum of 5 warm readings).
function _min_allocated(f::F, args...; kw...) where {F}
    f(args...; kw...)
    best = typemax(Int)
    for _ in 1:5
        b = @allocated f(args...; kw...)
        b < best && (best = b)
    end
    return best
end

# Reusable callable wrapper for initial-condition matrices so problems sharing a Hamiltonian
# share one concrete `MultisymplecticPDEProblem` type and avoid duplicate solver compilation.
struct _MSICMatrix{T}
    M::Matrix{T}
end
(f::_MSICMatrix)(x, p) = copy(f.M)

# Reuse a compiled problem's Hamiltonian/K/L on another grid, timestep, or forcing without
# recompiling Symbolics `RuntimeGeneratedFunction`s.
function _regrid_ms_problem(base::MultisymplecticPDEProblem{T};
        timespan = base.timespan, timestep = base.timestep,
        xspan = base.xspan, xstep = base.xstep,
        ics_function = base.ics_function, forcing = base.forcing) where {T}
    return MultisymplecticPDEProblem(base.K, base.L, hamiltonian(base);
        D = base.D, bc = spatial_bc(base), ics_function = ics_function,
        bcs_function = base.bcs_function, solutions = base.solutions,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = parameters(base), forcing = forcing)
end

# Build a 3×3 orthogonal rotation matrix Q in precision T such that UpperTriangular(Q K Q')^2 != 0
# and UpperTriangular(Q L Q')^2 != 0 for the canonical 1D wave structure matrices (K, L).
function _rotation_matrix_3(::Type{T}) where {T <: AbstractFloat}
    c1, s1 = cos(T(7) / 10), sin(T(7) / 10)
    c2, s2 = cos(T(11) / 10), sin(T(11) / 10)
    c3, s3 = cos(T(4) / 10), sin(T(4) / 10)
    R1 = T[one(T) zero(T) zero(T); zero(T) c1 -s1; zero(T) s1 c1]
    R2 = T[c2 zero(T) s2; zero(T) one(T) zero(T); -s2 zero(T) c2]
    R3 = T[c3 -s3 zero(T); s3 c3 zero(T); zero(T) zero(T) one(T)]
    return R3 * R2 * R1
end

# Precision-generic compiled Hamiltonians shared across Float64, Float32, and BigFloat fixtures.
const _ROTATED_WAVE_H = let
    z_vars = [Symbolics.variable(:zr, i) for i in 1:3]
    csym = Symbolics.variable(:c)
    q_vars = [Symbolics.variable(Symbol("q_$(i)_$(j)")) for i in 1:3, j in 1:3]
    p_expr = q_vars[1, 2] * z_vars[1] + q_vars[2, 2] * z_vars[2] + q_vars[3, 2] * z_vars[3]
    pi_expr = q_vars[1, 3] * z_vars[1] + q_vars[2, 3] * z_vars[2] + q_vars[3, 3] * z_vars[3]
    S_expr = (p_expr^2 - pi_expr^2 / csym^2) / 2
    pnames = (:c, (Symbol("q_$(i)_$(j)") for i in 1:3 for j in 1:3)...)
    pvals = (0.7, (i == j ? 1.0 : 0.0 for i in 1:3 for j in 1:3)...)
    MultisymplecticHamiltonian(S_expr, z_vars; params = NamedTuple{pnames}(pvals))
end

const _CANONICAL_WAVE_H = let
    u_s, p_s, pi_s, c_s = Symbolics.variable(:u), Symbolics.variable(:p),
    Symbolics.variable(:π), Symbolics.variable(:c)
    MultisymplecticHamiltonian((p_s^2 - pi_s^2 / c_s^2) / 2, [u_s, p_s, pi_s];
        params = (c = 0.7,))
end

const _XDEP_WAVE_H = let
    u_s, p_s, pi_s = Symbolics.variable(:u), Symbolics.variable(:p), Symbolics.variable(:π)
    c_s, x_s = Symbolics.variable(:c), Symbolics.variable(:x)
    S_expr = (p_s^2 - pi_s^2 / c_s^2) / 2 + (1 + (3 // 10) * sin(2 * x_s)) * u_s^2 / 2
    MultisymplecticHamiltonian(S_expr, [u_s, p_s, pi_s]; params = (c = 0.7, x = 0.0))
end

const _UVW_WAVE_H = let
    u_s, v_s, w_s, c_s = Symbolics.variable(:u), Symbolics.variable(:v),
    Symbolics.variable(:w), Symbolics.variable(:c)
    MultisymplecticHamiltonian((v_s^2 - c_s^2 * w_s^2) / 2, [u_s, v_s, w_s];
        params = (c = 0.7,))
end

const _HARMONIC_ODE_H = let
    q_s, p_s = Symbolics.variable(:q), Symbolics.variable(:p)
    MultisymplecticHamiltonian((q_s^2 + p_s^2) / 2, [q_s, p_s])
end

# Independent 1-step Euler box residual oracle: evaluates
#   K_+ (z_j^1 - z_j^0)/Δt + K_- (Z_j - z_j^0)/Δt
#   + L_+ (Z_{j+1} - Z_j)/Δx + L_- (Z_j - Z_{j-1})/Δx - ∇S(Z_j) - f(tc, x_j)
# directly from `(z0, z1)` and `(K_+, L_+)` without calling the integrator's `residual!`.
function _independent_euler_box_residual(prob::MultisymplecticPDEProblem{T},
        Kp::Matrix{T}, Lp::Matrix{T}, z0_vec::AbstractVector{T},
        z1_vec::AbstractVector{T}, tc::T) where {T <: AbstractFloat}
    grid = collect(xgrid(prob))
    N = length(grid)
    n = state_dim(prob)
    dt = timestep(prob)
    dx = (xspan(prob)[2] - xspan(prob)[1]) / T(N)
    Km = Matrix{T}(-transpose(Kp))
    Lm = Matrix{T}(-transpose(Lp))
    Vp = image_basis(Matrix{T}(transpose(Kp)))
    P_plus = Vp * transpose(Vp)
    z0 = reshape(collect(z0_vec), N, n)
    z1 = reshape(collect(z1_vec), N, n)
    Z = Matrix{T}(undef, N, n)
    for j in 1:N
        zj0 = vec(z0[j, :])
        zj1 = vec(z1[j, :])
        Z[j, :] = zj1 + P_plus * (zj0 - zj1)
    end
    H = hamiltonian(prob)
    p = parameters(prob)
    R = Matrix{T}(undef, N, n)
    for j in 1:N
        j_prev = mod1(j - 1, N)
        j_next = mod1(j + 1, N)
        Zj = vec(Z[j, :])
        zj0 = vec(z0[j, :])
        zj1 = vec(z1[j, :])
        g = gradient_S(H, Zj, point_parameters(p, grid[j]))
        rj = (Kp * (zj1 - zj0) + Km * (Zj - zj0)) / dt +
             (Lp * (vec(Z[j_next, :]) - Zj) + Lm * (Zj - vec(Z[j_prev, :]))) / dx - g
        if prob.forcing !== nothing
            fv = prob.forcing(tc, grid[j], p)
            for i in 1:n
                rj[i] -= convert(T, fv[i])
            end
        end
        R[j, :] = rj
    end
    return R
end

# Independent 1-step Preissmann cell-face residual oracle for `BoxScheme` on
# `MultisymplecticPDEProblem`, verifying both the PDE equation and face continuity directly from
# `(z0, z1)` by reconstructing the unique periodic `b` from `½(b_j + b_{j+1}) = Q_L^T Z_j` and
# `L̃ (b_{j+1} - b_j) / Δx = Q_L^T (∇S(Z_j) + f(tc, x_j) - K (z_j^1 - z_j^0) / Δt)`.
function _independent_preissmann_box_residual(prob::MultisymplecticPDEProblem{T},
        z0_vec::AbstractVector{T}, z1_vec::AbstractVector{T}, tc::T) where {T <:
                                                                            AbstractFloat}
    grid = collect(xgrid(prob))
    N = length(grid)
    n = state_dim(prob)
    dt = timestep(prob)
    dx = (xspan(prob)[2] - xspan(prob)[1]) / T(N)
    Q_L = image_basis(prob.L)
    r_L = size(Q_L, 2)
    L_tilde = (transpose(Q_L) * prob.L * Q_L - transpose(transpose(Q_L) * prob.L * Q_L)) /
              T(2)
    z0 = reshape(collect(z0_vec), N, n)
    z1 = reshape(collect(z1_vec), N, n)
    Z = (z0 .+ z1) ./ T(2)
    H = hamiltonian(prob)
    p = parameters(prob)

    b_left = Matrix{T}(undef, r_L, N)
    b_right = Matrix{T}(undef, r_L, N)
    rhs_all = Matrix{T}(undef, n, N)
    for j in 1:N
        Zj = vec(Z[j, :])
        g = gradient_S(H, Zj, point_parameters(p, grid[j]))
        fv = prob.forcing === nothing ? zeros(T, n) :
             T[convert(T, fi) for fi in prob.forcing(tc, grid[j], p)]
        rhs = g .+ fv .- prob.K * (vec(z1[j, :]) .- vec(z0[j, :])) ./ dt
        rhs_all[:, j] = rhs
        if r_L > 0
            db_dx = L_tilde \ (transpose(Q_L) * rhs)
            qZ = transpose(Q_L) * Zj
            b_left[:, j] = qZ .- (dx / T(2)) .* db_dx
            b_right[:, j] = qZ .+ (dx / T(2)) .* db_dx
        end
    end
    b_face = Matrix{T}(undef, r_L, N)
    for j in 1:N
        j_prev = mod1(j - 1, N)
        if r_L > 0
            b_face[:, j] = (b_right[:, j_prev] .+ b_left[:, j]) ./ T(2)
        end
    end

    R_pde = Matrix{T}(undef, N, n)
    R_face = Matrix{T}(undef, N, r_L)
    for j in 1:N
        j_next = mod1(j + 1, N)
        Zj = vec(Z[j, :])
        s_term = r_L == 0 ? zeros(T, n) :
                 Q_L * L_tilde * (b_face[:, j_next] .- b_face[:, j]) ./ dx
        R_pde[j, :] = s_term .- rhs_all[:, j]
        if r_L > 0
            R_face[j, :] = (b_face[:, j] .+ b_face[:, j_next]) ./ T(2) .-
                           transpose(Q_L) * Zj
        end
    end
    return R_pde, R_face
end

# Build an orthogonally rotated linear wave MultisymplecticPDEProblem: z' = Q z on [0, 2π].
function _rotated_wave_problem(::Type{T}; N::Int = 8, cval = T(7) / 10,
        timespan = (zero(T), T(2) / 5), timestep = T(1) / 10,
        xspan = (zero(T), 2 * T(π))) where {T <: AbstractFloat}
    Q = _rotation_matrix_3(T)
    K0 = T[0 -1 0; 1 0 0; 0 0 0]
    L0 = T[0 0 -1; 0 0 0; 1 0 0]
    Kq = Q * K0 * transpose(Q)
    Lq = Q * L0 * transpose(Q)
    Kq = (Kq - transpose(Kq)) / T(2)
    Lq = (Lq - transpose(Lq)) / T(2)

    pnames = (:c, (Symbol("q_$(i)_$(j)") for i in 1:3 for j in 1:3)...)
    pvals = (T(cval), (Q[i, j] for i in 1:3 for j in 1:3)...)
    params = NamedTuple{pnames}(pvals)

    l = xspan[2] - xspan[1]
    k = 2 * T(π) / l
    ω = T(cval) * k
    exact_unrot(t, x) = T[cos(k * x - ω * t), ω * sin(k * x - ω * t),
        T(cval) ^ 2 * k * sin(k * x - ω * t)]

    xstep = l / N
    grid = collect(range(xspan[1], xspan[2] - xstep; length = N))
    M_rot = Matrix{T}(undef, N, 3)
    M_unrot = Matrix{T}(undef, N, 3)
    for j in 1:N
        z0 = exact_unrot(timespan[1], grid[j])
        zr = Q * z0
        for i in 1:3
            M_unrot[j, i] = z0[i]
            M_rot[j, i] = zr[i]
        end
    end

    exact_rot_vec(t, xvec) = begin
        nx = length(xvec)
        out = Vector{T}(undef, 3 * nx)
        for j in 1:nx
            zr = Q * exact_unrot(t, xvec[j])
            for i in 1:3
                out[(i - 1) * nx + j] = zr[i]
            end
        end
        out
    end

    prob_rot = MultisymplecticPDEProblem(Kq, Lq, _ROTATED_WAVE_H;
        D = 1, bc = :periodic, ics_function = _MSICMatrix(M_rot),
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = params)
    prob_unrot = MultisymplecticPDEProblem(K0, L0, _CANONICAL_WAVE_H;
        D = 1, bc = :periodic, ics_function = _MSICMatrix(M_unrot),
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = (c = T(cval),))

    return prob_rot, prob_unrot, Q, exact_rot_vec
end

# Build a forced periodic linear wave problem on non-unit xspan and non-zero start time with all
# three forcing components nonzero and time-dependent:
#   u(t, x)  = cos(k x) exp(-γ t) + sin(k x) cos(ω t),
#   p(t, x)  = u_t + α sin(k x) exp(-μ t),
#   π(t, x)  = -c^2 u_x + β cos(k x) sin(ν t),
# so K z_t + L z_x - ∇S(z) = f = (-p_t - π_x, u_t - p, u_x + π / c^2) has f₁, f₂, f₃ != 0.
function _forced_periodic_wave_problem(::Type{T}; N::Int = 16, cval = T(7) / 10,
        timespan = (T(3) / 10, T(7) / 10), timestep = T(1) / 20,
        xspan = (T(1) / 5, T(11) / 5)) where {T <: AbstractFloat}
    l = xspan[2] - xspan[1]
    k = 2 * T(π) / l
    γ = T(3) / 5
    ω = T(13) / 10
    α = T(3) / 10
    μ = T(2) / 5
    β = T(1) / 4
    ν = T(11) / 10
    c = T(cval)

    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 -1; 0 0 0; 1 0 0]

    exact_u(t, x) = cos(k * x) * exp(-γ * t) + sin(k * x) * cos(ω * t)
    exact_ut(t, x) = -γ * cos(k * x) * exp(-γ * t) - ω * sin(k * x) * sin(ω * t)
    exact_ux(t, x) = -k * sin(k * x) * exp(-γ * t) + k * cos(k * x) * cos(ω * t)
    exact_utt(t, x) = γ^2 * cos(k * x) * exp(-γ * t) - ω^2 * sin(k * x) * cos(ω * t)
    exact_uxx(t, x) = -k^2 * (cos(k * x) * exp(-γ * t) + sin(k * x) * cos(ω * t))

    exact_p(t, x) = exact_ut(t, x) + α * sin(k * x) * exp(-μ * t)
    exact_pt(t, x) = exact_utt(t, x) - α * μ * sin(k * x) * exp(-μ * t)
    exact_pi(t, x) = -c^2 * exact_ux(t, x) + β * cos(k * x) * sin(ν * t)
    exact_pix(t, x) = -c^2 * exact_uxx(t, x) - β * k * sin(k * x) * sin(ν * t)

    forcing_fn = function (t, x, p)
        f1 = -exact_pt(t, x) - exact_pix(t, x)
        f2 = exact_ut(t, x) - exact_p(t, x)
        f3 = exact_ux(t, x) + exact_pi(t, x) / p.c^2
        return (f1, f2, f3)
    end
    ics_fn = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        t0 = timespan[1]
        for j in eachindex(x)
            M[j, 1] = exact_u(t0, x[j])
            M[j, 2] = exact_p(t0, x[j])
            M[j, 3] = exact_pi(t0, x[j])
        end
        return M
    end
    sol_fn = function (t, x, p)
        if x isa AbstractVector
            nx = length(x)
            out = Vector{T}(undef, 3 * nx)
            for j in 1:nx
                out[j] = exact_u(t, x[j])
                out[nx + j] = exact_p(t, x[j])
                out[2 * nx + j] = exact_pi(t, x[j])
            end
            return out
        end
        return T[exact_u(t, x), exact_p(t, x), exact_pi(t, x)]
    end

    return MultisymplecticPDEProblem(K, L, _CANONICAL_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn, solutions = sol_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = l / N,
        params = (c = c,), forcing = forcing_fn)
end

# Build an :x-dependent periodic MultisymplecticPDEProblem with spatially varying mass m(x).
function _xdep_periodic_problem(::Type{T}; N::Int = 8,
        timespan = (zero(T), T(2) / 5), timestep = T(1) / 20) where {T <: AbstractFloat}
    c = T(7) / 10
    params = (c = c, x = zero(T))
    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 -1; 0 0 0; 1 0 0]
    xspan = (zero(T), 2 * T(π))
    ics_fn = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        for j in eachindex(x)
            M[j, 1] = cos(x[j]) + T(3) / 10 * sin(2 * x[j])
            M[j, 2] = T(2) / 5 * sin(x[j])
            M[j, 3] = -p.c^2 * (-sin(x[j]) + T(6) / 10 * cos(2 * x[j]))
        end
        return M
    end
    return MultisymplecticPDEProblem(K, L, _XDEP_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = 2 * T(π) / N,
        params = params)
end

# Independent hand-written (u, v, w) MultisymplecticPDEProblem for the periodic linear wave equation
# u_tt = c^2 u_xx, where v = u_t = p and w = u_x = -π / c^2.
function _handwritten_uvw_wave_problem(::Type{T}, wave_base::MultisymplecticPDEProblem{T};
        N::Int = 9) where {T <: AbstractFloat}
    wp = parameters(wave_base)
    c = wp.c
    l = wave_base.xspan[2] - wave_base.xspan[1]
    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 c^2; 0 0 0; -c^2 0 0]
    ics_fn = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        t0 = wave_base.timespan[1]
        for j in eachindex(x)
            M[j, 1] = Wave.periodic_solution_u(t0, x[j], wp)
            M[j, 2] = Wave.periodic_solution_v(t0, x[j], wp)
            M[j, 3] = Wave.periodic_solution_w(t0, x[j], wp)
        end
        return M
    end
    prob_uvw = MultisymplecticPDEProblem(K, L, _UVW_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn,
        timespan = wave_base.timespan, timestep = wave_base.timestep,
        xspan = wave_base.xspan, xstep = l / N, params = (c = c,))
    prob_conv = _regrid_ms_problem(wave_base; xstep = l / N)
    return prob_uvw, prob_conv, c
end

# Build two smooth linearly independent periodic tangent vectors of length N * n in type T.
function _tangent_pair(::Type{T}, N::Int, n::Int) where {T <: AbstractFloat}
    δ1 = Vector{T}(undef, N * n)
    δ2 = Vector{T}(undef, N * n)
    for k in 1:n, j in 1:N

        θ = 2 * T(π) * (j - 1) / N
        idx = (k - 1) * N + j
        δ1[idx] = cos(θ + T(k) / 3) + T(3) / 10 * sin(2 * θ - T(k) / 5)
        δ2[idx] = sin(θ + T(2 * k) / 7) - T(2) / 5 * cos(2 * θ + T(k) / 4)
    end
    return δ1, δ2
end

# Max-norm error of the final step of `result` against `problem.solutions`.
function _final_solution_error(problem::MultisymplecticPDEProblem{T}, result) where {T}
    grid = collect(xgrid(problem))
    nsteps = length(result.traces)
    exact = problem.solutions(result.solution.t[nsteps], grid, parameters(problem))
    got = result.solution.z[nsteps]
    @test eltype(got) === T
    return maximum(abs, got .- exact)
end

# Build one compiled base problem per model and precision (shared across all testsets so
# Symbolics `RuntimeGeneratedFunction` compilation runs once per model).
function _make_base_fixtures(::Type{T}) where {T <: AbstractFloat}
    wave = Wave.multisymplectic_problem(; T = T, bc = :periodic,
        params = (c = T(7) / 10, A1 = T(4) / 5, A2 = T(1) / 5,
            B1 = T(3) / 10, B2 = zero(T), l = one(T)),
        timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
        xspan = (zero(T), one(T)), xstep = one(T) / 8)
    sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
        timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
        xspan = (zero(T), one(T)), xstep = one(T) / 8)
    pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
        timespan = (zero(T), T(2) / 5), timestep = T(1) / 20,
        xstep = 2 * T(π) / 8)
    return (; wave, sg, pvw)
end

# Compute one-step top tangent independently by central finite differences of `integrate`,
# without calling any internal tangent propagator or compiling a new problem type.
function _fd_step_tangent(prob::MultisymplecticPDEProblem{Float64}, method,
        z0::AbstractVector{Float64}, δ::AbstractVector{Float64}; ε::Float64 = 1e-6)
    N = length(xgrid(prob))
    n = state_dim(prob)
    dt = timestep(prob)
    p_pert = _regrid_ms_problem(prob;
        timespan = (prob.timespan[1], prob.timespan[1] + dt))
    int_pert = GeometricIntegrator(p_pert, method)
    run_perturbed = function (sign_val)
        p_pert.ics .= reshape(z0 .+ (sign_val * ε) .* δ, N, n)
        r = integrate(int_pert; on_failure = :error)
        @test all(r.stats.converged)
        return copy(r.traces[1].z)
    end
    return (run_perturbed(1.0) .- run_perturbed(-1.0)) ./ (2 * ε)
end

@testset "Multisymplectic BoxScheme and EulerBoxScheme" begin
    fixtures = Dict{DataType, NamedTuple}(
        Float64 => _make_base_fixtures(Float64),
        Float32 => _make_base_fixtures(Float32)
    )
    wave_dir64 = Wave.multisymplectic_problem(; T = Float64, bc = :dirichlet,
        timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
    p_zk64 = MultisymplecticPDEProblem(zeros(2, 2), [0.0 -1.0; 1.0 0.0], _HARMONIC_ODE_H;
        D = 1, bc = :periodic,
        ics_function = (x, _) -> hcat(cos.(2π .* x), sin.(2π .* x)),
        timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)

    @testset "BoxScheme on MultisymplecticPDEProblem" begin
        @testset "Convergence across models, even and odd N, Float64 and Float32" begin
            for T in (Float64, Float32)
                fx = fixtures[T]
                for N in (2, 6, 7, 8, 9, 16)
                    p_wave = N == 8 ? fx.wave :
                             _regrid_ms_problem(fx.wave; xstep = one(T) / N)
                    r_wave = integrate(p_wave, BoxScheme(); on_failure = :error)
                    @test all(r_wave.stats.converged)
                    @test length(r_wave.traces) == 4
                    assert_no_upcast(r_wave.traces[end], T)
                    @test r_wave.solution.z[end] != r_wave.solution.z[0]
                end

                # SineGordon (nonlinear) at even N=8 and odd N=9
                for N in (8, 9)
                    p_sg = N == 8 ? fx.sg : _regrid_ms_problem(fx.sg; xstep = one(T) / N)
                    r_sg = integrate(p_sg, BoxScheme(); on_failure = :error)
                    @test all(r_sg.stats.converged)
                    assert_no_upcast(r_sg.traces[end], T)
                    @test r_sg.solution.z[end] != r_sg.solution.z[0]
                end

                # VectorWave (D = 2, uncoupled and coupled nonlinear β != 0)
                for (mval, βval, N) in ((zero(T), zero(T), 8), (T(2) / 5, T(7) / 10, 9))
                    p_vw = VectorWave.multisymplectic_problem(; T = T, bc = :periodic,
                        m = mval, β = βval, timespan = (zero(T), T(1) / 5),
                        timestep = T(1) / 20, xspan = (zero(T), one(T)),
                        xstep = one(T) / N)
                    r_vw = integrate(p_vw, BoxScheme(); on_failure = :error)
                    @test all(r_vw.stats.converged)
                    assert_no_upcast(r_vw.traces[end], T)
                    @test r_vw.solution.z[end] != r_vw.solution.z[0]
                end

                # PeriodicVectorWave (D = 2, n = 6, nonlinear rotating wave)
                r_pvw = integrate(fx.pvw, BoxScheme(); on_failure = :error)
                @test all(r_pvw.stats.converged)
                assert_no_upcast(r_pvw.traces[end], T)
                @test r_pvw.solution.z[end] != r_pvw.solution.z[0]

                # Forced periodic wave (all 3 forcing components nonzero, order-2 + 1-step oracle)
                errs_f = T[]
                for k_res in (1, 2, 4)
                    pf = _forced_periodic_wave_problem(T; N = 8 * k_res,
                        timestep = T(1) / (20 * k_res))
                    rf = integrate(pf, BoxScheme(); on_failure = :error)
                    @test all(rf.stats.converged)
                    assert_no_upcast(rf.traces[end], T)
                    push!(errs_f, _final_solution_error(pf, rf))
                    if k_res == 1
                        tc1 = pf.timespan[1] + timestep(pf) / T(2)
                        R_pde, R_face = _independent_preissmann_box_residual(
                            pf, rf.solution.z[0], rf.traces[1].z, tc1)
                        sc = (T(2) / timestep(pf) + T(8)) *
                             max(one(T), maximum(abs, rf.traces[1].z))
                        @test maximum(abs, R_pde) ≤ 128 * eps(T) * sc
                        @test maximum(abs, R_face) ≤ 128 * eps(T) * sc
                    end
                end
                @test errs_f[3] < T(2e-2)
                @test log2(errs_f[2] / errs_f[3]) ≥ T(1.9)

                # :x-dependent periodic problem (verified against 1-step oracle at grid[j] and
                # separated from constant-x = grid[1] problem)
                p_xdep = _xdep_periodic_problem(T; N = 8)
                r_xdep = integrate(p_xdep, BoxScheme(); on_failure = :error)
                @test all(r_xdep.stats.converged)
                assert_no_upcast(r_xdep.traces[end], T)
                @test r_xdep.solution.z[end] != r_xdep.solution.z[0]
                R_pde_x, R_face_x = _independent_preissmann_box_residual(
                    p_xdep, r_xdep.solution.z[0], r_xdep.traces[1].z, zero(T))
                sc_x = (T(2) / timestep(p_xdep) + T(8)) *
                       max(one(T), maximum(abs, r_xdep.traces[1].z))
                @test maximum(abs, R_pde_x) ≤ 128 * eps(T) * sc_x
                @test maximum(abs, R_face_x) ≤ 128 * eps(T) * sc_x
                # Verify grid[j] matters: freezing x at grid[1] changes the gradient by > 1e-1
                R_pde_frozen = let
                    grid_x = collect(xgrid(p_xdep))
                    N_x = length(grid_x)
                    z0_m = reshape(collect(r_xdep.solution.z[0]), N_x, 3)
                    z1_m = reshape(collect(r_xdep.traces[1].z), N_x, 3)
                    Zm = (z0_m .+ z1_m) ./ T(2)
                    maximum(1:N_x) do j
                        Zj = vec(Zm[j, :])
                        g_true = gradient_S(_XDEP_WAVE_H, Zj, point_parameters(parameters(p_xdep), grid_x[j]))
                        g_froz = gradient_S(_XDEP_WAVE_H, Zj, point_parameters(parameters(p_xdep), grid_x[1]))
                        maximum(abs, g_true .- g_froz)
                    end
                end
                @test R_pde_frozen > T(1e-1)
            end
        end

        @testset "Order 2 in Δt and Δx (Float64 and Float32)" begin
            for T in (Float64, Float32)
                fx = fixtures[T]
                # Order in Δt: temporal dispersion dominates (m = 2, c = 1/4, N = 32)
                p_dt_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    params = (c = T(1) / 4, m = T(2), β = one(T), a = T(1) / 2, k = one(T)),
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 5,
                    xstep = 2 * T(π) / 32)
                errs_dt = T[]
                for dt in (T(1) / 5, T(1) / 10, T(1) / 20)
                    prob = _regrid_ms_problem(p_dt_base; timestep = dt)
                    res = integrate(prob, BoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)
                    push!(errs_dt, _final_solution_error(prob, res))
                end
                @test log2(errs_dt[2] / errs_dt[3]) ≥ T(1.9)

                # Order in Δx: spatial dispersion dominates (fixed fine Δt = 1/40)
                p_dx_base = _regrid_ms_problem(fx.pvw;
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 40)
                errs_dx = T[]
                for N in (8, 16, 32)
                    prob = _regrid_ms_problem(p_dx_base; xstep = 2 * T(π) / N)
                    res = integrate(prob, BoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)
                    push!(errs_dx, _final_solution_error(prob, res))
                end
                @test log2(errs_dx[2] / errs_dx[3]) ≥ T(1.9)
            end
        end

        @testset "Closed-form Preissmann dispersion for even N = 8, odd N = 9, and BigFloat" begin
            for (T, Ns, tol_fn) in (
                (Float64, (8, 9), T -> 64 * eps(T)),
                (Float32, (8, 9), T -> 64 * eps(T)),
                (BigFloat, (8,), _ -> BigFloat(1e-30))
            )
                for N in Ns
                    c = T(7) / 10
                    l = T(3) / 2
                    dx = l / N
                    dt = T(1) / 20
                    k = 2 * T(π) / l
                    K_num = (T(2) / dx) * tan(k * dx / 2)
                    Ω_exact = c * K_num

                    K = T[0 -1 0; 1 0 0; 0 0 0]
                    L = T[0 0 -1; 0 0 0; 1 0 0]
                    grid0 = collect(range(zero(T), l - dx; length = N))
                    M0 = Matrix{T}(undef, N, 3)
                    for j in 1:N
                        M0[j, 1] = cos(k * grid0[j])
                        M0[j, 2] = Ω_exact * sin(k * grid0[j])
                        M0[j, 3] = c^2 * K_num * sin(k * grid0[j])
                    end
                    nsteps = 4
                    prob = MultisymplecticPDEProblem(K, L, _CANONICAL_WAVE_H;
                        D = 1, bc = :periodic, ics_function = _MSICMatrix(M0),
                        timespan = (zero(T), nsteps * dt), timestep = dt,
                        xspan = (zero(T), l), xstep = dx, params = (c = c,))
                    res = integrate(prob, BoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)

                    grid = collect(xgrid(prob))
                    t_end = nsteps * dt
                    u_end = res.solution.z[nsteps][1:N]
                    a_c = (T(2) / N) * sum(j -> u_end[j] * cos(k * grid[j]), 1:N)
                    a_s = (T(2) / N) * sum(j -> u_end[j] * sin(k * grid[j]), 1:N)
                    ω_num = atan(a_s, a_c) / t_end
                    lhs = tan(ω_num * dt / 2) / (dt / 2)
                    rhs = c * tan(k * dx / 2) / (dx / 2)
                    @test abs(lhs - rhs) ≤ tol_fn(T) * max(one(T), abs(rhs))
                end
            end
        end

        @testset "Converted (u, p, π) agrees with hand-written (u, v, w) oracle" begin
            for T in (Float64, Float32)
                prob_uvw, prob_conv, c = _handwritten_uvw_wave_problem(
                    T, fixtures[T].wave; N = 9)
                r_uvw = integrate(prob_uvw, BoxScheme(); on_failure = :error)
                r_conv = integrate(prob_conv, BoxScheme(); on_failure = :error)
                @test all(r_uvw.stats.converged)
                @test all(r_conv.stats.converged)
                z_uvw = reshape(r_uvw.solution.z[end], :, 3)
                z_conv = reshape(r_conv.solution.z[end], :, 3)
                scale = max(one(T), maximum(abs, z_conv))
                @test maximum(abs, z_conv[:, 1] .- z_uvw[:, 1]) ≤ 64 * eps(T) * scale
                @test maximum(abs, z_conv[:, 2] .- z_uvw[:, 2]) ≤ 64 * eps(T) * scale
                @test maximum(abs, z_conv[:, 3] .- (-c^2 .* z_uvw[:, 3])) ≤
                      64 * eps(T) * scale
            end
        end

        @testset "Even-N Nyquist Jordan block, N = 2, r_L = 0 ODE edge, and rotated invariance" begin
            # Exact Preissmann k Δx = π Nyquist Jordan-block law on PeriodicVectorWave at N = 2
            dt_nyq = 0.05
            p_nyq = _regrid_ms_problem(fixtures[Float64].pvw;
                timespan = (0.0, 0.2), timestep = dt_nyq, xstep = Float64(π))
            r_nyq = integrate(p_nyq, BoxScheme(); on_failure = :warn)
            @test length(r_nyq.traces) == 4
            nyq_proj(v) = (v[1] - v[2]) / 2
            z0_m = reshape(r_nyq.solution.z[0], 2, 6)
            u1_0 = nyq_proj(z0_m[:, 1])
            @test abs(u1_0) > 0.1
            for m in 1:4
                zm_prev = reshape(r_nyq.solution.z[m - 1], 2, 6)
                zm = reshape(r_nyq.solution.z[m], 2, 6)
                u_Z_nyq = nyq_proj((zm_prev[:, 1] .+ zm[:, 1]) ./ 2)
                @test abs(u_Z_nyq) ≤ 64 * eps(Float64) * abs(u1_0)
                @test abs(nyq_proj(zm[:, 1]) - (-1)^m * u1_0) ≤
                      128 * eps(Float64) * abs(u1_0)
                expected_p1 = 4 * m * abs(u1_0) / dt_nyq
                @test abs(abs(nyq_proj(zm[:, 3])) - expected_p1) ≤ 1e-10 * expected_p1
            end

            # N = 2 smallest periodic grid (Wave has zero Nyquist mode in u, converges cleanly)
            p_n2 = _regrid_ms_problem(fixtures[Float64].wave;
                timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.5)
            r_n2_box = integrate(p_n2, BoxScheme(); on_failure = :error)
            @test all(r_n2_box.stats.converged)
            r_n2_eul = integrate(p_n2, EulerBoxScheme(); on_failure = :error)
            @test all(r_n2_eul.stats.converged)

            # r_L == 0 (L = 0 harmonic oscillator at every cell, both BoxScheme and EulerBoxScheme)
            K_ode = [0.0 -1.0; 1.0 0.0]
            L_zero = zeros(2, 2)
            dt_ode = 0.1
            p_ode = MultisymplecticPDEProblem(K_ode, L_zero, _HARMONIC_ODE_H;
                D = 1, bc = :periodic,
                ics_function = (x, _) -> hcat(cos.(2π .* x), sin.(2π .* x)),
                timespan = (0.0, 0.2), timestep = dt_ode, xspan = (0.0, 1.0), xstep = 0.25)
            r_ode_box = integrate(p_ode, BoxScheme(); on_failure = :error)
            @test all(r_ode_box.stats.converged)
            r_ode_eul = integrate(p_ode, EulerBoxScheme(); on_failure = :error)
            @test all(r_ode_eul.stats.converged)
            # Exact closed-form symplectic-Euler step check for EulerBoxScheme at L = 0:
            # With K_+ = [0 -1; 0 0], V_+ = [0; 1], Z = (q^{n+1}, p^n), so
            #   q^{n+1} = q^n + Δt p^n,  p^{n+1} = p^n - Δt q^{n+1}.
            z0_ode = reshape(r_ode_eul.solution.z[0], 4, 2)
            z1_ode = reshape(r_ode_eul.traces[1].z, 4, 2)
            q_exact1 = z0_ode[:, 1] .+ dt_ode .* z0_ode[:, 2]
            p_exact1 = z0_ode[:, 2] .- dt_ode .* q_exact1
            @test maximum(abs, z1_ode[:, 1] .- q_exact1) ≤ 64 * eps(Float64)
            @test maximum(abs, z1_ode[:, 2] .- p_exact1) ≤ 64 * eps(Float64)

            # Sparsity at L = 0 for EulerBoxScheme has only diagonal blocks
            P_ode_eul = slab_sparsity_pattern(
                EulerBoxScheme(), GeometricIntegrator(p_ode, EulerBoxScheme()).caches)
            @test count(P_ode_eul) == 4 * 2 * 2

            # Orthogonal equivariance z' = Q z for BoxScheme
            p_rot, p_unrot, Q, _ = _rotated_wave_problem(Float64; N = 8)
            r_rot = integrate(p_rot, BoxScheme(); on_failure = :error)
            r_unrot = integrate(p_unrot, BoxScheme(); on_failure = :error)
            z_rot = reshape(r_rot.solution.z[end], :, 3)
            z_unrot = reshape(r_unrot.solution.z[end], :, 3)
            z_mapped = z_unrot * transpose(Q)
            @test maximum(abs, z_rot .- z_mapped) ≤
                  64 * eps(Float64) * max(1.0, maximum(abs, z_mapped))
        end

        @testset "Refusal guards (Dirichlet, zero K, aliasing, forced sol, non-finite step)" begin
            @test_throws r"^ArgumentError: .*:periodic" GeometricIntegrator(
                wave_dir64, BoxScheme())
            @test_throws r"^ArgumentError: .*K" GeometricIntegrator(p_zk64, BoxScheme())

            p_wave = fixtures[Float64].wave

            # Non-finite 2/dt guard
            p_dt = _regrid_ms_problem(p_wave;
                timespan = (0.0, 5 * floatmin(Float64)),
                timestep = floatmin(Float64) / 2)
            @test_throws r"^ArgumentError: BoxScheme: 2 / timestep\(problem\) is not finite" GeometricIntegrator(
                p_dt, BoxScheme())

            # Non-finite 1/Δx guard
            p_tiny_dx = _regrid_ms_problem(p_wave;
                timespan = (0.0, 0.2), timestep = 0.1,
                xspan = (0.0, floatmin(Float64)), xstep = floatmin(Float64) / 4)
            @test_throws r"^ArgumentError: BoxScheme: 1 / Δx is not finite" GeometricIntegrator(
                p_tiny_dx, BoxScheme())

            # Output/input aliasing guard in residual!
            int_box = GeometricIntegrator(fixtures[Float64].wave, BoxScheme())
            x_alias = copy(nlsolution(cache(int_box)))
            @test_throws r"^ArgumentError: .*must not alias" residual!(
                x_alias, x_alias, nothing, parameters(fixtures[Float64].wave), int_box)

            # Forced residual! with sol === nothing
            pf = _forced_periodic_wave_problem(Float64; N = 8)
            int_f = GeometricIntegrator(pf, BoxScheme())
            x_f = copy(nlsolution(cache(int_f)))
            b_f = similar(x_f)
            @test_throws r"^ArgumentError: .*forced" residual!(
                b_f, x_f, nothing, parameters(pf), int_f)
        end
    end

    @testset "EulerBoxScheme on MultisymplecticPDEProblem" begin
        @testset "Basic contract and roundoff bound" begin
            m = EulerBoxScheme()
            @test m isa SpaceTimeMethod
            @test has_roundoff_bound(m)
            @test m == EulerBoxScheme(; K_plus = nothing, L_plus = nothing)
            @test hash(m) == hash(EulerBoxScheme())
        end

        @testset "Convergence, independent 1-step oracle, forced & :x-dependent" begin
            for T in (Float64, Float32)
                fx = fixtures[T]
                for N in (6, 7, 8, 9)
                    p_wave = N == 8 ? fx.wave :
                             _regrid_ms_problem(fx.wave; xstep = one(T) / N)
                    r_wave = integrate(p_wave, EulerBoxScheme(); on_failure = :error)
                    @test all(r_wave.stats.converged)
                    assert_no_upcast(r_wave.traces[end], T)
                    @test r_wave.solution.z[end] != r_wave.solution.z[0]
                end

                # SineGordon (nonlinear) + independent 1-step Euler box residual oracle
                int_sg = GeometricIntegrator(fx.sg, EulerBoxScheme())
                r_sg = integrate(int_sg; on_failure = :error)
                @test all(r_sg.stats.converged)
                assert_no_upcast(r_sg.traces[end], T)
                c_sg = cache(int_sg)
                R_sg = _independent_euler_box_residual(fx.sg, c_sg.K_plus, c_sg.L_plus,
                    r_sg.solution.z[0], r_sg.traces[1].z, zero(T))
                sc_sg = (inv(timestep(fx.sg)) + T(8)) *
                        max(one(T), maximum(abs, r_sg.traces[1].z))
                @test maximum(abs, R_sg) ≤ 128 * eps(T) * sc_sg

                # PeriodicVectorWave (D = 2, n = 6, nonlinear)
                r_pvw = integrate(fx.pvw, EulerBoxScheme(); on_failure = :error)
                @test all(r_pvw.stats.converged)
                assert_no_upcast(r_pvw.traces[end], T)

                # Forced periodic wave (all 3 components nonzero, order-1 + 1-step oracle at tc)
                errs_fe = T[]
                for k_res in (1, 2, 4)
                    pf = _forced_periodic_wave_problem(T; N = 8 * k_res,
                        timestep = T(1) / (40 * k_res))
                    int_fe = GeometricIntegrator(pf, EulerBoxScheme())
                    rf = integrate(int_fe; on_failure = :error)
                    @test all(rf.stats.converged)
                    assert_no_upcast(rf.traces[end], T)
                    push!(errs_fe, _final_solution_error(pf, rf))
                    if k_res == 1
                        c_fe = cache(int_fe)
                        tc1 = pf.timespan[1] + timestep(pf) / T(2)
                        R_fe = _independent_euler_box_residual(
                            pf, c_fe.K_plus, c_fe.L_plus,
                            rf.solution.z[0], rf.traces[1].z, tc1)
                        sc_fe = (inv(timestep(pf)) + T(8)) *
                                max(one(T), maximum(abs, rf.traces[1].z))
                        @test maximum(abs, R_fe) ≤ 128 * eps(T) * sc_fe
                    end
                end
                @test errs_fe[3] < T(1.5e-1)
                @test log2(errs_fe[2] / errs_fe[3]) ≥ T(0.9)

                # :x-dependent periodic problem for EulerBoxScheme + independent 1-step oracle
                p_xdep = _xdep_periodic_problem(T; N = 8)
                int_xe = GeometricIntegrator(p_xdep, EulerBoxScheme())
                r_xe = integrate(int_xe; on_failure = :error)
                @test all(r_xe.stats.converged)
                assert_no_upcast(r_xe.traces[end], T)
                @test r_xe.solution.z[end] != r_xe.solution.z[0]
                c_xe = cache(int_xe)
                R_xe = _independent_euler_box_residual(p_xdep, c_xe.K_plus, c_xe.L_plus,
                    r_xe.solution.z[0], r_xe.traces[1].z, zero(T))
                sc_xe = (inv(timestep(p_xdep)) + T(8)) *
                        max(one(T), maximum(abs, r_xe.traces[1].z))
                @test maximum(abs, R_xe) ≤ 128 * eps(T) * sc_xe
            end
        end

        @testset "Order 1 in Δt and Δx (Float64 and Float32)" begin
            for T in (Float64, Float32)
                fx = fixtures[T]
                # Order in Δt: temporal error dominates (m = 2, c = 1/10, N = 32)
                p_dt_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    params = (
                        c = T(1) / 10, m = T(2), β = one(T), a = T(1) / 2, k = one(T)),
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 10,
                    xstep = 2 * T(π) / 32)
                errs_dt = T[]
                for dt in (T(1) / 10, T(1) / 20, T(1) / 40)
                    prob = _regrid_ms_problem(p_dt_base; timestep = dt)
                    res = integrate(prob, EulerBoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)
                    push!(errs_dt, _final_solution_error(prob, res))
                end
                @test log2(errs_dt[2] / errs_dt[3]) ≥ T(0.9)

                # Order in Δx: spatial error dominates (fixed fine Δt = 1/160)
                p_dx_base = _regrid_ms_problem(fx.pvw;
                    timespan = (zero(T), T(1) / 16), timestep = T(1) / 160)
                errs_dx = T[]
                for N in (8, 16, 32)
                    prob = _regrid_ms_problem(p_dx_base; xstep = 2 * T(π) / N)
                    res = integrate(prob, EulerBoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)
                    push!(errs_dx, _final_solution_error(prob, res))
                end
                @test log2(errs_dx[2] / errs_dx[3]) ≥ T(0.9)
            end
        end

        @testset "Orthogonally rotated (Q K Q', Q L Q') Darboux splitting and equivariance" begin
            for T in (Float64, Float32)
                p_rot, p_unrot, Q, _ = _rotated_wave_problem(T; N = 8)
                # Confirm UpperTriangular(K)^2 != 0 so the Darboux splitting path actually runs!
                Uk = triu(p_rot.K)
                Ul = triu(p_rot.L)
                @test norm(Uk * Uk) > T(1e-2)
                @test norm(Ul * Ul) > T(1e-2)

                int_rot = GeometricIntegrator(p_rot, EulerBoxScheme())
                r_rot = integrate(int_rot; on_failure = :error)
                @test all(r_rot.stats.converged)
                assert_no_upcast(r_rot.traces[end], T)

                # Pulling back the Darboux splitting to the unrotated problem matches under z -> Q z.
                c_rot = cache(int_rot)
                Kp_back = transpose(Q) * c_rot.K_plus * Q
                Lp_back = transpose(Q) * c_rot.L_plus * Q
                r_unrot_match = integrate(
                    p_unrot, EulerBoxScheme(; K_plus = Kp_back, L_plus = Lp_back);
                    on_failure = :error)
                @test all(r_unrot_match.stats.converged)
                z_rot = reshape(r_rot.solution.z[end], :, 3)
                z_unrot = reshape(r_unrot_match.solution.z[end], :, 3)
                z_mapped = z_unrot * transpose(Q)
                @test maximum(abs, z_rot .- z_mapped) ≤
                      64 * eps(T) * max(one(T), maximum(abs, z_mapped))

                # Pushing forward the canonical splitting also matches under z -> Q z (Float64).
                if T === Float64
                    Kp_can = T[0 -1 0; 0 0 0; 0 0 0]
                    Lp_can = T[0 0 -1; 0 0 0; 0 0 0]
                    r_unrot_can = integrate(p_unrot, EulerBoxScheme(); on_failure = :error)
                    r_rot_can = integrate(p_rot,
                        EulerBoxScheme(;
                            K_plus = Q * Kp_can * transpose(Q),
                            L_plus = Q * Lp_can * transpose(Q));
                        on_failure = :error)
                    z_rot2 = reshape(r_rot_can.solution.z[end], :, 3)
                    z_unrot2 = reshape(r_unrot_can.solution.z[end], :, 3)
                    z_mapped2 = z_unrot2 * transpose(Q)
                    @test maximum(abs, z_rot2 .- z_mapped2) ≤
                          64 * eps(T) * max(one(T), maximum(abs, z_mapped2))
                end

                # Order-1 check directly on default Darboux EulerBoxScheme() on rotated problem.
                errs_rot = T[]
                for k_res in (1, 2, 4)
                    pr, _, _, exact_fn = _rotated_wave_problem(T;
                        N = 8 * k_res, timespan = (zero(T), T(2) / 5),
                        timestep = T(1) / (10 * k_res))
                    rr = integrate(pr, EulerBoxScheme(); on_failure = :error)
                    @test all(rr.stats.converged)
                    exact_end = exact_fn(rr.solution.t[end], collect(xgrid(pr)))
                    push!(errs_rot, maximum(abs, rr.solution.z[end] .- exact_end))
                end
                @test log2(errs_rot[2] / errs_rot[3]) ≥ T(0.85)
            end

            # BigFloat accuracy beyond Float64 (< 1e-30) on rotated Darboux Householder splitting!
            p_rot_big, _, _, _ = _rotated_wave_problem(BigFloat; N = 6,
                timespan = (zero(BigFloat), BigFloat(1) / 10),
                timestep = BigFloat(1) / 20)
            int_rot_big = GeometricIntegrator(p_rot_big, EulerBoxScheme())
            r_rot_big = integrate(int_rot_big; on_failure = :error)
            @test all(r_rot_big.stats.converged)
            assert_no_upcast(r_rot_big.traces[end], BigFloat)
            c_rb = cache(int_rot_big)
            @test norm(c_rb.K_plus - transpose(c_rb.K_plus) - p_rot_big.K) < BigFloat(1e-30)
            @test norm(c_rb.K_plus * c_rb.K_plus) < BigFloat(1e-30)
            R_rot_big = _independent_euler_box_residual(
                p_rot_big, c_rb.K_plus, c_rb.L_plus,
                r_rot_big.solution.z[0], r_rot_big.traces[1].z, zero(BigFloat))
            @test maximum(abs, R_rot_big) < BigFloat(1e-30)
            δ1_rb, δ2_rb = _tangent_pair(BigFloat, 6, 3)
            R_ms_eul_big = multisymplectic_residual(
                p_rot_big, EulerBoxScheme(), r_rot_big.traces, δ1_rb, δ2_rb)
            @test eltype(R_ms_eul_big) === BigFloat
            @test maximum(abs, R_ms_eul_big) < BigFloat(1e-30)
        end

        @testset "Graded, subnormal, and BigFloat extreme-scale Darboux splittings" begin
            # Graded Float32 4×4 (tiny = 1f-5) round-trips cleanly through validation
            let T = Float32, tiny = 1.0f-5
                u = T[0.3, -0.7, 0.5, 0.4]
                u ./= norm(u)
                Q = Matrix{T}(I, 4, 4) - T(2) * u * transpose(u)
                B = T[0 1 0 0; -1 0 0 0; 0 0 0 tiny; 0 0 -tiny 0]
                M = (Q * B * transpose(Q) - transpose(Q * B * transpose(Q))) / T(2)
                Mp = _auto_nilpotent_splitting(T, M)
                @test norm(Mp - transpose(Mp) - M) ≤ T(64) * eps(T) * norm(M)
                @test norm(Mp * Mp) ≤ T(64) * eps(T) * norm(Mp)^2
                @test size(_validate_and_convert_splitting(T, Mp, M, "K_plus", "K")) ==
                      (4, 4)
            end

            # Graded Float64 10×10 (4 small blocks of 1.3e-14)
            let T = Float64
                B = zeros(T, 10, 10)
                for (k, σ) in enumerate([1.0, 1.3e-14, 1.3e-14, 1.3e-14, 1.3e-14])
                    B[2k - 1, 2k] = σ
                    B[2k, 2k - 1] = -σ
                end
                u = T[sin(T(k)^2 / 3) for k in 1:10]
                u ./= norm(u)
                Q = Matrix{T}(I, 10, 10) - T(2) * u * transpose(u)
                M = (Q * B * transpose(Q) - transpose(Q * B * transpose(Q))) / T(2)
                Mp = _auto_nilpotent_splitting(T, M)
                @test norm(Mp - transpose(Mp) - M) ≤ T(64) * eps(T) * norm(M)
                @test size(_validate_and_convert_splitting(T, Mp, M, "K_plus", "K")) ==
                      (10, 10)
            end

            # Subnormal (1e-322 / 1f-44) and floatmin rotated 3×3 in Float64 and Float32
            for (T, ss_sub) in ((Float64, 1e-322), (Float32, 1.0f-44))
                Q = _rotation_matrix_3(T)
                K0 = T[0 -1 0; 1 0 0; 0 0 0]
                Kr = (Q * K0 * transpose(Q) - transpose(Q * K0 * transpose(Q))) / T(2)
                Msub = (ss_sub .* Kr .- transpose(ss_sub .* Kr)) ./ T(2)
                Mp_sub = _auto_nilpotent_splitting(T, Msub)
                sc_sub = _ms_pow2_scale(T, Msub)
                @test isfinite(sc_sub) && sc_sub > zero(T)
                @test norm((Mp_sub - transpose(Mp_sub) - Msub) .* sc_sub) ≤
                      T(64) * eps(T) * norm(Msub .* sc_sub)

                Mmin = (floatmin(T) .* Kr .- transpose(floatmin(T) .* Kr)) ./ T(2)
                Mp_min = _auto_nilpotent_splitting(T, Mmin)
                sc_min = _ms_pow2_scale(T, Mmin)
                @test norm((Mp_min - transpose(Mp_min) - Mmin) .* sc_min) ≤
                      T(64) * eps(T) * norm(Mmin .* sc_min)
                @test size(_validate_and_convert_splitting(
                    T, Mp_min, Mmin, "K_plus", "K")) ==
                      (3, 3)
            end

            # BigFloat subnormal/tiny nextfloat(zero(BigFloat)) must stay finite
            let s = nextfloat(zero(BigFloat))
                M = BigFloat[0 -s 0; s 0 0; 0 0 0]
                sc = _ms_pow2_scale(BigFloat, M)
                Mp = _auto_nilpotent_splitting(BigFloat, M)
                @test isfinite(sc) && sc > zero(BigFloat)
                @test all(isfinite, Mp)
                @test norm((Mp - transpose(Mp) - M) .* sc) ≤
                      BigFloat(64) * eps(BigFloat) * norm(M .* sc)
            end

            # Graded 6×6 BigFloat block-diagonal skew matrix where the smaller block's
            # squared column norm underflows to zero without Householder normalization
            let s = ldexp(one(BigFloat), -600_000_000)
                B1 = BigFloat[0 1 2; -1 0 3; -2 -3 0]
                B = zeros(BigFloat, 6, 6)
                B[1:3, 1:3] .= B1
                B[4:6, 4:6] .= s .* B1
                Mp = _auto_nilpotent_splitting(BigFloat, B)
                @test all(isfinite, Mp)
                @test norm(Mp - transpose(Mp) - B) ≤
                      BigFloat(64) * eps(BigFloat) * norm(B)
                @test norm((Mp - transpose(Mp) - B)[4:6, 4:6] ./ s) ≤
                      BigFloat(64) * eps(BigFloat) * norm(B1)
                @test norm((Mp * Mp)[1:3, 1:3]) ≤
                      BigFloat(64) * eps(BigFloat) * norm(Mp[1:3, 1:3])^2
                Mp2_s = Mp[4:6, 4:6] ./ s
                @test norm(Mp2_s * Mp2_s) ≤
                      BigFloat(64) * eps(BigFloat) * norm(Mp2_s)^2
            end
        end

        @testset "Custom splitting copy protection, positional constructor, and refusal guards" begin
            p_wave = fixtures[Float64].wave
            Kp = [0.0 -1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
            Lp = [0.0 0.0 -1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
            m_custom = EulerBoxScheme(; K_plus = Kp, L_plus = Lp)
            m_pos = EulerBoxScheme(Kp, Lp)
            Kp .= 99.0
            Lp .= -99.0
            @test m_pos.K_plus[1, 2] == -1.0
            @test m_pos.L_plus[1, 3] == -1.0
            r_custom = integrate(p_wave, m_custom; on_failure = :error)
            r_pos = integrate(p_wave, m_pos; on_failure = :error)
            r_def = integrate(p_wave, EulerBoxScheme(); on_failure = :error)
            @test r_custom.solution.z[end] == r_def.solution.z[end]
            @test r_pos.solution.z[end] == r_def.solution.z[end]

            # Invalid splittings at keyword and positional constructor time
            for ctor in (
                M -> EulerBoxScheme(; K_plus = M),
                M -> EulerBoxScheme(M, nothing)
            )
                @test_throws r"^ArgumentError: .*K_plus" ctor([1.0, 2.0])
                @test_throws r"^ArgumentError: .*K_plus" ctor("ab")
                @test_throws r"^ArgumentError: .*non-empty" ctor(zeros(0, 0))
                @test_throws r"^ArgumentError: .*K_plus" ctor([NaN 0.0; 0.0 0.0])
                @test_throws r"^ArgumentError: .*Bool" ctor(Bool[false true; false false])
                @test_throws r"^ArgumentError: .*real" ctor(ComplexF64[0 -1im; 0 0])
                @test_throws r"^ArgumentError: .*concrete" ctor(Real[0.0 -1.0; 0.0 0.0])
                @test_throws r"^ArgumentError: .*concrete" ctor(Any[0.0 -1.0; 0.0 0.0])
                @test_throws r"^ArgumentError: .*concrete" ctor(
                    Union{Float32, Float64}[0.0 -1.0; 0.0 0.0])
                @test_throws r"^ArgumentError: .*Dual" ctor(
                    [ForwardDiff.Dual(0.0, 1.0) ForwardDiff.Dual(-1.0, 0.0);
                     ForwardDiff.Dual(0.0, 0.0) ForwardDiff.Dual(0.0, 0.0)])
                @test_throws r"^ArgumentError: offset arrays are not supported" ctor(
                    _MSZeroBasedMatrix([0.0 -1.0; 0.0 0.0]))
                @test_throws r"^DimensionMismatch: .*square" ctor(zeros(2, 3))
            end
            @test_throws r"^ArgumentError: .*L_plus" EulerBoxScheme(;
                L_plus = [Inf 0.0; 0.0 0.0])

            # Overflow on Float64 -> Float32 conversion in cache
            @test_throws r"^ArgumentError: .*not finite in Float32" GeometricIntegrator(
                fixtures[Float32].wave, EulerBoxScheme(;
                    K_plus = [0.0 1e40 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]))

            # Wrong size against problem
            @test_throws r"^DimensionMismatch: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = zeros(2, 2)))
            @test_throws r"^DimensionMismatch: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = zeros(2, 2)))

            # K_plus - K_plus' != K and L_plus - L_plus' != L
            @test_throws r"^ArgumentError: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = zeros(3, 3)))
            @test_throws r"^ArgumentError: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = zeros(3, 3)))

            # K_plus - K_plus' == K but K_plus^2 != 0
            Kp_nonnilp = [1.0 -0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0]
            @test norm(Kp_nonnilp - transpose(Kp_nonnilp) - p_wave.K) < 1e-14
            @test norm(Kp_nonnilp * Kp_nonnilp) > 0.5
            @test_throws r"^ArgumentError: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = Kp_nonnilp))

            # L_plus - L_plus' == L but L_plus^2 != 0
            Lp_nonnilp = [1.0 0.0 -0.5; 0.0 0.0 0.0; 0.5 0.0 0.0]
            @test norm(Lp_nonnilp - transpose(Lp_nonnilp) - p_wave.L) < 1e-14
            @test norm(Lp_nonnilp * Lp_nonnilp) > 0.5
            @test_throws r"^ArgumentError: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = Lp_nonnilp))

            # Dirichlet, zero K, non-finite 1/dt, aliasing, forced sol === nothing
            @test_throws r"^ArgumentError: .*:periodic" GeometricIntegrator(
                wave_dir64, EulerBoxScheme())
            @test_throws r"^ArgumentError: .*K" GeometricIntegrator(
                p_zk64, EulerBoxScheme())
            p_tiny_dt = _regrid_ms_problem(p_wave;
                timespan = (0.0, 10 * nextfloat(0.0)), timestep = nextfloat(0.0))
            @test_throws r"^ArgumentError: EulerBoxScheme: 1 / timestep\(problem\) is not finite" GeometricIntegrator(
                p_tiny_dt, EulerBoxScheme())
            int_eul = GeometricIntegrator(p_wave, EulerBoxScheme())
            x_alias = copy(nlsolution(cache(int_eul)))
            @test_throws r"^ArgumentError: .*must not alias" residual!(
                x_alias, x_alias, nothing, parameters(p_wave), int_eul)
            pf = _forced_periodic_wave_problem(Float64; N = 8)
            int_ef = GeometricIntegrator(pf, EulerBoxScheme())
            x_ef = copy(nlsolution(cache(int_ef)))
            b_ef = similar(x_ef)
            @test_throws r"^ArgumentError: .*forced" residual!(
                b_ef, x_ef, nothing, parameters(pf), int_ef)
        end

        @testset "Runtime forcing validation at t > t0 (both BoxScheme and EulerBoxScheme)" begin
            base_w = fixtures[Float64].wave
            t0 = base_w.timespan[1]
            bad_mode = Ref(:short)
            bad_forcing = function (t, x, p)
                t == t0 && return (0.0, 0.0, 0.0)
                m = bad_mode[]
                m === :short && return (0.0, 0.0)
                m === :long && return (0.0, 0.0, 0.0, 0.0)
                m === :bool && return (true, 0.0, 0.0)
                m === :dual && return (ForwardDiff.Dual(0.0, 1.0), 0.0, 0.0)
                m === :complex && return (1.0im, 0.0, 0.0)
                m === :scalar && return 1.0
                m === :nan && return (NaN, 0.0, 0.0)
                m === :inf && return (Inf, 0.0, 0.0)
                return _MSZeroBasedVector([0.0, 0.0, 0.0])
            end
            p_bad = _regrid_ms_problem(base_w; forcing = bad_forcing)
            cases = (
                (:short, r"^DimensionMismatch: .*forcing returned length"),
                (:long, r"^DimensionMismatch: .*forcing returned length"),
                (:bool, r"^ArgumentError: .*Bool"),
                (:dual, r"^ArgumentError: residual!: forcing must not return Dual entries"),
                (:complex, r"^ArgumentError: .*real"),
                (:scalar, r"^ArgumentError: .*indexable collection"),
                (:nan, r"^ArgumentError: residual!: forcing must return finite entries"),
                (:inf, r"^ArgumentError: residual!: forcing must return finite entries"),
                (:offset, r"^ArgumentError: offset arrays are not supported")
            )
            for method in (BoxScheme(), EulerBoxScheme())
                int_b = GeometricIntegrator(p_bad, method)
                ss = solutionstep(int_b, GeometricSolution(p_bad)[0])
                cur = current(ss)
                x = copy(nlsolution(cache(int_b)))
                b = fill(7.5, length(x))
                sol_late = (t = [t0 + timestep(p_bad)], z = cur.z)
                for (mode, pat) in cases
                    bad_mode[] = mode
                    fill!(b, 7.5)
                    @test_throws pat residual!(b, x, sol_late, parameters(p_bad), int_b)
                    @test all(==(7.5), b)
                end
                bad_mode[] = :dual
                @test_throws r"^ArgumentError: residual!: forcing must not return Dual entries" ForwardDiff.jacobian(
                    (bv, xv) -> residual!(bv, xv, sol_late, parameters(p_bad), int_b),
                    similar(x), x)

                # Late-cell (j >= 2) forcing throw must leave `b` completely unmutated
                x1_grid = collect(xgrid(base_w))[1]
                late_f = (t, xpt, p) -> (t == t0 || xpt == x1_grid) ? (0.0, 0.0, 0.0) :
                                        (Inf, 0.0, 0.0)
                p_late = _regrid_ms_problem(base_w; forcing = late_f)
                int_late = GeometricIntegrator(p_late, method)
                x_late = copy(nlsolution(cache(int_late)))
                b_late = fill(7.5, length(x_late))
                @test_throws r"^ArgumentError: residual!: forcing must return finite entries" residual!(
                    b_late, x_late, sol_late, parameters(p_late), int_late)
                @test all(==(7.5), b_late)

                # Float32 overflow on forcing conversion is refused without mutating `b`
                base_w32 = fixtures[Float32].wave
                t0_32 = base_w32.timespan[1]
                ovf_f = (t, xpt, p) -> t == t0_32 ? (0.0f0, 0.0f0, 0.0f0) :
                                       (1e40, 0.0, 0.0)
                p_ovf = _regrid_ms_problem(base_w32; forcing = ovf_f)
                int_ovf = GeometricIntegrator(p_ovf, method)
                x_ovf = copy(nlsolution(cache(int_ovf)))
                b_ovf = fill(7.5f0, length(x_ovf))
                sol_ovf = (t = [t0_32 + timestep(p_ovf)], z = zeros(Float32, length(x_ovf)))
                @test_throws r"^ArgumentError: residual!: forcing must return finite entries" residual!(
                    b_ovf, x_ovf, sol_ovf, parameters(p_ovf), int_ovf)
                @test all(==(7.5f0), b_ovf)

                # Non-vector 1-based indexable collection (Matrix of size (n, 1)) accepted
                mat_f = (t, xpt, p) -> reshape([0.1, -0.2, 0.3], 3, 1)
                tup_f = (t, xpt, p) -> (0.1, -0.2, 0.3)
                p_mat = _regrid_ms_problem(base_w; forcing = mat_f)
                p_tup = _regrid_ms_problem(base_w; forcing = tup_f)
                r_mat = integrate(p_mat, method; on_failure = :error)
                r_tup = integrate(p_tup, method; on_failure = :error)
                @test r_mat.solution.z[end] == r_tup.solution.z[end]
            end

            # Validation must not partially mutate `b` when a later forcing entry throws
            for (bad_fval, pat) in (
                ((1.5, ForwardDiff.Dual(0.0, 1.0), 0.0),
                r"^ArgumentError: residual!: forcing must not return Dual entries"),
                ((1.5, true, 0.0), r"^ArgumentError: .*Bool"),
                ((1.5, 1.0im, 0.0), r"^ArgumentError: .*real"),
                ((1.5, NaN, 0.0),
                r"^ArgumentError: residual!: forcing must return finite entries"),
                ((1.5, Inf, 0.0),
                r"^ArgumentError: residual!: forcing must return finite entries")
            )
                b_orig = [10.0, 20.0, 30.0]
                b_buf = copy(b_orig)
                @test_throws pat _subtract_ms_forcing!(b_buf, 0, bad_fval, 3)
                @test b_buf == b_orig
            end
        end
    end

    @testset "Structural Jacobian sparsity and colored sparse Newton" begin
        pvw_6 = _regrid_ms_problem(fixtures[Float64].pvw;
            timespan = (0.0, 0.2), timestep = 0.05, xstep = 2π / 6)
        pvw_7 = _regrid_ms_problem(pvw_6; xstep = 2π / 7)
        sg_8 = fixtures[Float64].sg
        sg_16 = _regrid_ms_problem(sg_8; xstep = 1 / 16)
        sg_8_32 = fixtures[Float32].sg

        for method in (BoxScheme(), EulerBoxScheme())
            for (label, prob) in (
                ("PeriodicVectorWave N=6", pvw_6),
                ("PeriodicVectorWave N=7", pvw_7),
                ("SineGordon N=8", sg_8)
            )
                @testset "$(typeof(method)) — $label" begin
                    int_sp = GeometricIntegrator(prob, method)
                    P = slab_sparsity_pattern(method, int_sp.caches)
                    @test P !== nothing
                    @test size(P, 1) == size(P, 2) == length(nlsolution(cache(int_sp)))

                    # Compare against dense ForwardDiff Jacobian at a nontrivial state.
                    x_probe = copy(nlsolution(cache(int_sp)))
                    for i in eachindex(x_probe)
                        x_probe[i] = 0.35 * sin(0.7 * i) + 0.15 * cos(1.1 * i)
                    end
                    J_dense = ForwardDiff.jacobian(
                        (b, x) -> residual!(b, x, nothing, parameters(prob), int_sp),
                        similar(x_probe), x_probe)
                    for col in axes(J_dense, 2), row in axes(J_dense, 1)

                        if abs(J_dense[row, col]) > 0
                            @test P[row, col]
                        end
                    end

                    # Sparsity scaling check for N >= 8
                    if length(xgrid(prob)) ≥ 8
                        @test count(P) < size(P, 1)^2 / 2
                    end

                    # Sparse Newton vs dense Newton agreement
                    int_dense = GeometricIntegrator(prob, method;
                        solver = GeometricSolvers.Newton(;
                            linsolve = GeometricSolvers.LUFactorization(),
                            globalization = GeometricSolvers.DogLeg(),
                            jacobian = AutoForwardDiff()))
                    r_sp = integrate(int_sp; on_failure = :error)
                    r_dn = integrate(int_dense; on_failure = :error)
                    @test all(r_sp.stats.converged)
                    @test all(r_dn.stats.converged)
                    scale = max(1.0, maximum(abs, r_dn.solution.z[end]))
                    @test maximum(abs, r_sp.solution.z[end] .- r_dn.solution.z[end]) ≤
                          128 * eps(Float64) * scale
                end
            end

            # Linear O(N) nnz scaling check
            P8 = slab_sparsity_pattern(method, GeometricIntegrator(sg_8, method).caches)
            P16 = slab_sparsity_pattern(method, GeometricIntegrator(sg_16, method).caches)
            @test count(P16) == 2 * count(P8)

            # Linsolve upgrade: UMFPACKFactorization in Float64, LUFactorization in Float32
            int64 = GeometricIntegrator(sg_8, method)
            @test solver(int64).method.linsolve isa GeometricSolvers.UMFPACKFactorization
            int32 = GeometricIntegrator(sg_8_32, method)
            @test solver(int32).method.linsolve isa GeometricSolvers.LUFactorization

            # Sparse vs dense in Float32
            int32_dn = GeometricIntegrator(sg_8_32, method;
                solver = GeometricSolvers.Newton(;
                    linsolve = GeometricSolvers.LUFactorization(),
                    globalization = GeometricSolvers.DogLeg(),
                    jacobian = AutoForwardDiff()))
            r32_sp = integrate(int32; on_failure = :error)
            r32_dn = integrate(int32_dn; on_failure = :error)
            scale32 = max(1.0f0, maximum(abs, r32_dn.solution.z[end]))
            @test maximum(abs, r32_sp.solution.z[end] .- r32_dn.solution.z[end]) ≤
                  32 * eps(Float32) * scale32
        end
    end

    @testset "Discrete multisymplectic_residual on MultisymplecticPDEProblem" begin
        for method in (BoxScheme(), EulerBoxScheme())
            @testset "$(typeof(method)) — round-off conservation and independent FD tangent" begin
                for T in (Float64, Float32)
                    fx = fixtures[T]
                    p_w8 = _regrid_ms_problem(fx.wave; timespan = (zero(T), T(3) / 20))
                    p_w9 = _regrid_ms_problem(p_w8; xstep = one(T) / 9)
                    p_sg8 = _regrid_ms_problem(fx.sg; timespan = (zero(T), T(3) / 20))
                    p_pvw7 = _regrid_ms_problem(fx.pvw;
                        timespan = (zero(T), T(3) / 20), xstep = 2 * T(π) / 7)
                    p_rot8 = first(_rotated_wave_problem(T; N = 8,
                        timespan = (zero(T), T(3) / 20), timestep = T(1) / 20))

                    for (_, prob) in (
                        ("Wave N=8", p_w8),
                        ("Wave N=9", p_w9),
                        ("SineGordon N=8", p_sg8),
                        ("PeriodicVectorWave N=7", p_pvw7),
                        ("Rotated wave N=8", p_rot8)
                    )
                        run = integrate(prob, method; on_failure = :error)
                        @test all(run.stats.converged)
                        N = length(xgrid(prob))
                        n = state_dim(prob)
                        δ1_0, δ2_0 = _tangent_pair(T, N, n)
                        dt = timestep(prob)
                        dx = (xspan(prob)[2] - xspan(prob)[1]) / N
                        scale = (inv(dt) + inv(dx)) * max(one(T), norm(δ1_0) * norm(δ2_0))

                        # 5-arg traces form
                        R_mat = multisymplectic_residual(
                            prob, method, run.traces, δ1_0, δ2_0)
                        @test eltype(R_mat) === T
                        @test size(R_mat) == (N, length(run.traces) - 1)
                        @test maximum(abs, R_mat) ≤ 128 * eps(T) * scale

                        # 6-arg single-step form (both NamedTuple and plain Vector)
                        r_nt = multisymplectic_residual(
                            prob, method, run.traces[1], run.traces[2], δ1_0, δ2_0)
                        r_vec = multisymplectic_residual(
                            prob, method, run.traces[1].z, run.traces[2].z, δ1_0, δ2_0)
                        @test eltype(r_nt) === T
                        @test length(r_nt) == N
                        @test maximum(abs, r_nt) ≤ 128 * eps(T) * scale
                        @test r_nt == r_vec

                        # 8-arg negative control: perturb top tangents by 1e-2
                        δ1_bad = copy(δ1_0)
                        δ2_bad = copy(δ2_0)
                        for j in 1:N
                            δ1_bad[j] += T(1e-2) * sin(2 * T(π) * j / N + T(3) / 10)
                            δ2_bad[j] += T(1e-2) * cos(2 * T(π) * j / N - T(2) / 10)
                        end
                        r_bad = multisymplectic_residual(
                            prob, method, run.traces[1], run.traces[2],
                            δ1_0, δ1_bad, δ2_0, δ2_bad)
                        @test eltype(r_bad) === T
                        @test maximum(abs, r_bad) > T(1e-2)
                    end
                end

                # 8-arg independent finite-difference tangent check on nonlinear SineGordon:
                # verifies that the nonlinear step's Jacobian preserves the discrete 2-form.
                p_sg_fd = _regrid_ms_problem(fixtures[Float64].sg; timespan = (0.0, 0.1))
                r_sg_fd = integrate(p_sg_fd, method; on_failure = :error)
                δ1_sg, δ2_sg = _tangent_pair(Float64, 8, 3)
                d1_fd = _fd_step_tangent(p_sg_fd, method, r_sg_fd.traces[1].z, δ1_sg)
                d2_fd = _fd_step_tangent(p_sg_fd, method, r_sg_fd.traces[1].z, δ2_sg)
                r8_fd = multisymplectic_residual(p_sg_fd, method,
                    r_sg_fd.traces[1], r_sg_fd.traces[2], δ1_sg, d1_fd, δ2_sg, d2_fd)
                @test maximum(abs, r8_fd) < 1e-7

                # Extreme-scale tangent rescaling (no NaN at 1e155, 1e200, floatmax/2, or zero)
                p_ext = _regrid_ms_problem(fixtures[Float64].wave; timespan = (0.0, 0.15))
                r_ext = integrate(p_ext, method; on_failure = :error)
                δ1_e, δ2_e = _tangent_pair(Float64, 8, 3)
                r_zero = multisymplectic_residual(
                    p_ext, method, r_ext.traces[1], r_ext.traces[2], zeros(24), δ2_e)
                @test all(iszero, r_zero)
                r_155 = multisymplectic_residual(
                    p_ext, method, r_ext.traces[1], r_ext.traces[2],
                    δ1_e .* 1e155, δ2_e .* 1e155)
                @test all(isfinite, r_155)
                r_200 = multisymplectic_residual(
                    p_ext, method, r_ext.traces[1], r_ext.traces[2],
                    δ1_e .* 1e200, δ2_e .* 1e200)
                @test !any(isnan, r_200)
                r_fm = multisymplectic_residual(
                    p_ext, method, r_ext.traces[1], r_ext.traces[2],
                    δ1_e .* (floatmax(Float64) / 2), δ2_e)
                @test all(isfinite, r_fm)
                R_traces_fm = multisymplectic_residual(
                    p_ext, method, r_ext.traces,
                    δ1_e .* (floatmax(Float64) / 2), δ2_e)
                @test all(isfinite, R_traces_fm)

                # BigFloat conservation far beyond Float64 precision (< 1e-30) for BoxScheme
                # (EulerBoxScheme BigFloat conservation is verified on the rotated problem above)
                if method isa BoxScheme
                    p_big = _rotated_wave_problem(BigFloat; N = 6,
                        timespan = (zero(BigFloat), BigFloat(1) / 10),
                        timestep = BigFloat(1) / 20)[2]
                    r_big = integrate(p_big, method; on_failure = :error)
                    N_b = length(xgrid(p_big))
                    n_b = state_dim(p_big)
                    δ1_b, δ2_b = _tangent_pair(BigFloat, N_b, n_b)
                    R_big = multisymplectic_residual(
                        p_big, method, r_big.traces, δ1_b, δ2_b)
                    @test eltype(R_big) === BigFloat
                    @test maximum(abs, R_big) < BigFloat(1e-30)
                end
            end

            @testset "$(typeof(method)) — multisymplectic_residual input validation" begin
                prob = _regrid_ms_problem(fixtures[Float64].wave;
                    timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.25)
                run = integrate(prob, method; on_failure = :error)
                N = length(xgrid(prob))
                n = state_dim(prob)
                δ1, δ2 = _tangent_pair(Float64, N, n)
                s0 = run.traces[1]
                s1 = run.traces[2]

                # Fewer than 2 traces
                @test_throws r"^ArgumentError: .*at least 2 traces" multisymplectic_residual(
                    prob, method, run.traces[1:1], δ1, δ2)
                @test_throws r"^ArgumentError: .*at least 2 traces" multisymplectic_residual(
                    prob, method, typeof(run.traces)(), δ1, δ2)

                # Bool / Complex / non-finite / wrong eltype / wrong length / offset
                @test_throws r"^ArgumentError: .*Bool" multisymplectic_residual(
                    prob, method, s0, s1, fill(true, N * n), δ2)
                @test_throws r"^ArgumentError: .*real" multisymplectic_residual(
                    prob, method, s0, s1, complex.(δ1), δ2)
                δ_nan = copy(δ1)
                δ_nan[1] = NaN
                @test_throws r"^ArgumentError: .*non-finite" multisymplectic_residual(
                    prob, method, s0, s1, δ_nan, δ2)
                δ_inf = copy(δ1)
                δ_inf[2] = Inf
                @test_throws r"^ArgumentError: .*non-finite" multisymplectic_residual(
                    prob, method, s0, s1, δ1, δ_inf)
                @test_throws r"^ArgumentError: .*element type" multisymplectic_residual(
                    prob, method, s0, s1, Float32.(δ1), δ2)
                @test_throws r"^DimensionMismatch: .*length" multisymplectic_residual(
                    prob, method, s0, s1, δ1[1:(end - 1)], δ2)
                @test_throws r"^ArgumentError: offset arrays are not supported" multisymplectic_residual(
                    prob, method, s0, s1, _MSZeroBasedVector(δ1), δ2)
                @test_throws r"^ArgumentError: .*field z" multisymplectic_residual(
                    prob, method, (u = s0.z,), s1, δ1, δ2)
                @test_throws r"^ArgumentError: .*concrete" multisymplectic_residual(
                    prob, method, s0, s1, Real[x for x in δ1], δ2)
                @test_throws r"^ArgumentError: offset arrays are not supported" multisymplectic_residual(
                    prob, method, _MSZeroBasedVector(run.traces), δ1, δ2)
                @test_throws r"^ArgumentError: .*AbstractVector or NamedTuple" multisymplectic_residual(
                    prob, method, 42, s1, δ1, δ2)
                @test_throws r"^ArgumentError: .*AbstractVector" multisymplectic_residual(
                    prob, method, (z = 42,), s1, δ1, δ2)

                # Dirichlet and zero-K problems refused
                @test_throws r"^ArgumentError: .*:periodic" multisymplectic_residual(
                    wave_dir64, method, s0, s1, δ1, δ2)
                @test_throws r"^ArgumentError: .*K" multisymplectic_residual(
                    p_zk64, method, zeros(8), zeros(8), ones(8), ones(8))
            end
        end
    end

    @testset "Warm residual! and roundoff_bound zero allocations (two grid sizes)" begin
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            # Positive control: verifies the barrier sees real allocations.
            ctrl = Float64[1.0, 2.0, 3.0, 4.0]
            @test _min_allocated(collect, ctrl) > 0

            for T in (Float64, Float32)
                fx = fixtures[T]
                for N in (8, 16)
                    prob_u = N == 8 ? fx.pvw :
                             _regrid_ms_problem(fx.pvw; xstep = 2 * T(π) / N)
                    prob_f = _forced_periodic_wave_problem(T; N = N)
                    for method in (BoxScheme(), EulerBoxScheme())
                        # Unforced residual! and roundoff_bound
                        int_u = GeometricIntegrator(prob_u, method)
                        x_u = copy(nlsolution(cache(int_u)))
                        b_u = similar(x_u)
                        @test _min_allocated(
                            residual!, b_u, x_u, nothing, parameters(prob_u), int_u) == 0
                        @test _min_allocated(
                            roundoff_bound, x_u, nothing, parameters(prob_u), int_u) == 0

                        # Forced residual! and roundoff_bound
                        int_f = GeometricIntegrator(prob_f, method)
                        ss_f = solutionstep(int_f, GeometricSolution(prob_f)[0])
                        x_f = copy(nlsolution(cache(int_f)))
                        b_f = similar(x_f)
                        @test _min_allocated(
                            residual!, b_f, x_f, current(ss_f), parameters(prob_f), int_f) ==
                              0
                        @test _min_allocated(
                            roundoff_bound, x_f, current(ss_f), parameters(prob_f), int_f) ==
                              0
                    end
                end
            end
        end
    end
end
