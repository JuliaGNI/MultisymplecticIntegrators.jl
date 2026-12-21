using ForwardDiff
using GeometricBase: parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, nlsolution,
                                residual!, solutionstep, solver
using GeometricSolvers
using GeometricSolutions: GeometricSolution
using LinearAlgebra: I, norm, triu
using MultisymplecticIntegrators
using MultisymplecticIntegrators: AutoForwardDiff, has_roundoff_bound, point_parameters,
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

# Reuse a compiled problem's Hamiltonian/K/L on another grid or timestep without recompiling
# Symbolics `RuntimeGeneratedFunction`s.
function _regrid_ms_problem(base::MultisymplecticPDEProblem{T};
        timespan = base.timespan, timestep = base.timestep, xstep = base.xstep) where {T}
    return MultisymplecticPDEProblem(base.K, base.L, hamiltonian(base);
        D = base.D, bc = spatial_bc(base), ics_function = base.ics_function,
        bcs_function = base.bcs_function, solutions = base.solutions,
        timespan = timespan, timestep = timestep, xspan = base.xspan, xstep = xstep,
        params = parameters(base), forcing = base.forcing)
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

    ics_fn = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        for j in eachindex(x)
            zr = Q * exact_unrot(timespan[1], x[j])
            for i in 1:3
                M[j, i] = zr[i]
            end
        end
        return M
    end

    sol_fn = function (t, x, p)
        if x isa AbstractVector
            nx = length(x)
            out = Vector{T}(undef, 3 * nx)
            for j in 1:nx
                zr = Q * exact_unrot(t, x[j])
                for i in 1:3
                    out[(i - 1) * nx + j] = zr[i]
                end
            end
            return out
        end
        return Q * exact_unrot(t, x)
    end

    xstep = l / N
    prob_rot = MultisymplecticPDEProblem(Kq, Lq, _ROTATED_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn, solutions = sol_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = params)

    ics0 = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        for j in eachindex(x)
            z0 = exact_unrot(timespan[1], x[j])
            for i in 1:3
                M[j, i] = z0[i]
            end
        end
        return M
    end
    sol0 = function (t, x, p)
        if x isa AbstractVector
            nx = length(x)
            out = Vector{T}(undef, 3 * nx)
            for j in 1:nx
                z0 = exact_unrot(t, x[j])
                for i in 1:3
                    out[(i - 1) * nx + j] = z0[i]
                end
            end
            return out
        end
        return exact_unrot(t, x)
    end
    prob_unrot = MultisymplecticPDEProblem(K0, L0, _CANONICAL_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics0, solutions = sol0,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = xstep,
        params = (c = T(cval),))

    return prob_rot, prob_unrot, Q
end

# Build a forced periodic linear wave problem on non-unit xspan and non-zero start time.
# Exact solution: u(t, x) = cos(k x) * exp(-γ t) + sin(k x) * cos(ω t), p = u_t, π = -c^2 u_x.
# Forcing enters K z_t + L z_x = ∇S(z) + f, so f = (-p_t - π_x, 0, 0) = (-u_tt + c^2 u_xx, 0, 0).
function _forced_periodic_wave_problem(::Type{T}; N::Int = 16, cval = T(7) / 10,
        timespan = (T(3) / 10, T(7) / 10), timestep = T(1) / 20,
        xspan = (T(1) / 5, T(11) / 5)) where {T <: AbstractFloat}
    l = xspan[2] - xspan[1]
    k = 2 * T(π) / l
    γ = T(3) / 5
    ω = T(13) / 10
    c = T(cval)

    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 -1; 0 0 0; 1 0 0]

    exact_u(t, x) = cos(k * x) * exp(-γ * t) + sin(k * x) * cos(ω * t)
    exact_p(t, x) = -γ * cos(k * x) * exp(-γ * t) - ω * sin(k * x) * sin(ω * t)
    exact_pi(t, x) = -c^2 * (-k * sin(k * x) * exp(-γ * t) + k * cos(k * x) * cos(ω * t))
    exact_utt(t, x) = γ^2 * cos(k * x) * exp(-γ * t) - ω^2 * sin(k * x) * cos(ω * t)
    exact_uxx(t, x) = -k^2 * (cos(k * x) * exp(-γ * t) + sin(k * x) * cos(ω * t))

    forcing_fn = function (t, x, p)
        f1 = -(exact_utt(t, x) - p.c^2 * exact_uxx(t, x))
        return (f1, zero(T), zero(T))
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
function _handwritten_uvw_wave_problem(::Type{T}; N::Int = 9, cval = T(7) / 10,
        timespan = (zero(T), T(2) / 5), timestep = T(1) / 20,
        xspan = (zero(T), one(T))) where {T <: AbstractFloat}
    c = T(cval)
    l = xspan[2] - xspan[1]
    K = T[0 -1 0; 1 0 0; 0 0 0]
    L = T[0 0 c^2; 0 0 0; -c^2 0 0]
    wave_params = (
        c = c, A1 = T(4) / 5, A2 = T(3) / 10, B1 = T(2) / 5, B2 = T(1) / 5, l = l)
    ics_fn = function (x, p)
        M = Matrix{T}(undef, length(x), 3)
        t0 = timespan[1]
        for j in eachindex(x)
            M[j, 1] = Wave.periodic_solution_u(t0, x[j], wave_params)
            M[j, 2] = Wave.periodic_solution_v(t0, x[j], wave_params)
            M[j, 3] = Wave.periodic_solution_w(t0, x[j], wave_params)
        end
        return M
    end
    prob_uvw = MultisymplecticPDEProblem(K, L, _UVW_WAVE_H;
        D = 1, bc = :periodic, ics_function = ics_fn,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = l / N,
        params = (c = c,))
    prob_conv = Wave.multisymplectic_problem(; T = T, bc = :periodic, params = wave_params,
        timespan = timespan, timestep = timestep, xspan = xspan, xstep = l / N)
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

@testset "Multisymplectic BoxScheme and EulerBoxScheme" begin
    @testset "BoxScheme on MultisymplecticPDEProblem" begin
        @testset "Convergence across models, even and odd N, Float64 and Float32" begin
            for T in (Float64, Float32)
                # Periodic Wave across even and odd N (reuse compiled Hamiltonian across N)
                p_wave_base = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                    params = (c = T(7) / 10, A1 = T(4) / 5, A2 = T(1) / 5,
                        B1 = T(3) / 10, B2 = zero(T), l = one(T)),
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                for N in (6, 7, 8, 9, 16)
                    p_wave = N == 6 ? p_wave_base :
                             _regrid_ms_problem(p_wave_base; xstep = one(T) / N)
                    r_wave = integrate(p_wave, BoxScheme(); on_failure = :error)
                    @test all(r_wave.stats.converged)
                    @test length(r_wave.traces) == 4
                    assert_no_upcast(r_wave.traces[end], T)
                    @test r_wave.solution.z[end] != r_wave.solution.z[0]
                end

                # SineGordon (nonlinear) at even N=8 and odd N=9
                p_sg_base = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 8)
                for N in (8, 9)
                    p_sg = N == 8 ? p_sg_base :
                           _regrid_ms_problem(p_sg_base; xstep = one(T) / N)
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
                p_pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 8)
                r_pvw = integrate(p_pvw, BoxScheme(); on_failure = :error)
                @test all(r_pvw.stats.converged)
                assert_no_upcast(r_pvw.traces[end], T)
                @test r_pvw.solution.z[end] != r_pvw.solution.z[0]

                # Forced periodic wave (non-zero t0, non-unit xspan)
                p_forced = _forced_periodic_wave_problem(T; N = 16)
                r_forced = integrate(p_forced, BoxScheme(); on_failure = :error)
                @test all(r_forced.stats.converged)
                assert_no_upcast(r_forced.traces[end], T)
                @test _final_solution_error(p_forced, r_forced) < T(5e-2)

                # :x-dependent periodic problem
                p_xdep = _xdep_periodic_problem(T; N = 8)
                r_xdep = integrate(p_xdep, BoxScheme(); on_failure = :error)
                @test all(r_xdep.stats.converged)
                assert_no_upcast(r_xdep.traces[end], T)
                @test r_xdep.solution.z[end] != r_xdep.solution.z[0]
            end
        end

        @testset "Order 2 in Δt and Δx (Float64 and Float32)" begin
            for T in (Float64, Float32)
                # Order in Δt: temporal dispersion dominates (m = 2, c = 1/4, N = 32)
                p_dt_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    params = (c = T(1) / 4, m = T(2), β = one(T), a = T(1) / 2, k = one(T)),
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 5,
                    xstep = 2 * T(π) / 32)
                dts = (T(1) / 5, T(1) / 10, T(1) / 20)
                errs_dt = T[]
                for dt in dts
                    prob = _regrid_ms_problem(p_dt_base; timestep = dt)
                    res = integrate(prob, BoxScheme(); on_failure = :error)
                    @test all(res.stats.converged)
                    assert_no_upcast(res.traces[end], T)
                    push!(errs_dt, _final_solution_error(prob, res))
                end
                @test log2(errs_dt[2] / errs_dt[3]) ≥ T(1.9)

                # Order in Δx: spatial dispersion dominates (fixed fine Δt = 1/40)
                p_dx_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 40,
                    xstep = 2 * T(π) / 8)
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

        @testset "Closed-form Preissmann dispersion for even N = 8 and odd N = 9" begin
            for T in (Float64, Float32), N in (8, 9)

                c = T(7) / 10
                l = T(3) / 2
                dx = l / N
                dt = T(1) / 20
                k = 2 * T(π) / l
                K_num = (T(2) / dx) * tan(k * dx / 2)
                Ω_exact = c * K_num

                K = T[0 -1 0; 1 0 0; 0 0 0]
                L = T[0 0 -1; 0 0 0; 1 0 0]
                ics_fn = function (x, p)
                    M = Matrix{T}(undef, length(x), 3)
                    for j in eachindex(x)
                        M[j, 1] = cos(k * x[j])
                        M[j, 2] = Ω_exact * sin(k * x[j])
                        M[j, 3] = c^2 * K_num * sin(k * x[j])
                    end
                    return M
                end
                nsteps = 4
                prob = MultisymplecticPDEProblem(K, L, _CANONICAL_WAVE_H;
                    D = 1, bc = :periodic, ics_function = ics_fn,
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
                @test abs(lhs - rhs) ≤ 64 * eps(T) * max(one(T), abs(rhs))
            end
        end

        @testset "Converted (u, p, π) agrees with hand-written (u, v, w) oracle" begin
            for T in (Float64, Float32)
                prob_uvw, prob_conv, c = _handwritten_uvw_wave_problem(T; N = 9)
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

        @testset "BigFloat smoke, N = 2, r_L = 0 ODE edge, and rotated invariance" begin
            # BigFloat smoke
            p_big = Wave.multisymplectic_problem(; T = BigFloat, bc = :periodic,
                timespan = (zero(BigFloat), BigFloat(1) / 5), timestep = BigFloat(1) / 10,
                xspan = (zero(BigFloat), one(BigFloat)), xstep = one(BigFloat) / 6)
            r_big = integrate(p_big, BoxScheme(); on_failure = :error)
            @test all(r_big.stats.converged)
            assert_no_upcast(r_big.traces[end], BigFloat)

            # N = 2 smallest periodic grid (both BoxScheme and EulerBoxScheme)
            p_n2 = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.5)
            r_n2_box = integrate(p_n2, BoxScheme(); on_failure = :error)
            @test all(r_n2_box.stats.converged)
            r_n2_eul = integrate(p_n2, EulerBoxScheme(); on_failure = :error)
            @test all(r_n2_eul.stats.converged)

            # r_L == 0 (L = 0 harmonic oscillator at every cell, both BoxScheme and EulerBoxScheme)
            q_s, p_s = Symbolics.variable(:q), Symbolics.variable(:p)
            H_ode = MultisymplecticHamiltonian((q_s^2 + p_s^2) / 2, [q_s, p_s])
            K_ode = [0.0 -1.0; 1.0 0.0]
            L_zero = zeros(2, 2)
            p_ode = MultisymplecticPDEProblem(K_ode, L_zero, H_ode;
                D = 1, bc = :periodic,
                ics_function = (x, _) -> hcat(cos.(2π .* x), sin.(2π .* x)),
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
            r_ode_box = integrate(p_ode, BoxScheme(); on_failure = :error)
            @test all(r_ode_box.stats.converged)
            r_ode_eul = integrate(p_ode, EulerBoxScheme(); on_failure = :error)
            @test all(r_ode_eul.stats.converged)
            # Sparsity at L = 0 for EulerBoxScheme has only diagonal blocks
            P_ode_eul = slab_sparsity_pattern(
                EulerBoxScheme(), GeometricIntegrator(p_ode, EulerBoxScheme()).caches)
            @test count(P_ode_eul) == 4 * 2 * 2

            # Orthogonal equivariance z' = Q z for BoxScheme
            p_rot, p_unrot, Q = _rotated_wave_problem(Float64; N = 8)
            r_rot = integrate(p_rot, BoxScheme(); on_failure = :error)
            r_unrot = integrate(p_unrot, BoxScheme(); on_failure = :error)
            z_rot = reshape(r_rot.solution.z[end], :, 3)
            z_unrot = reshape(r_unrot.solution.z[end], :, 3)
            z_mapped = z_unrot * transpose(Q)
            @test maximum(abs, z_rot .- z_mapped) ≤
                  64 * eps(Float64) * max(1.0, maximum(abs, z_mapped))
        end

        @testset "Refusal guards (Dirichlet and zero K)" begin
            p_dir = Wave.multisymplectic_problem(; T = Float64, bc = :dirichlet,
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
            @test_throws r"^ArgumentError: .*:periodic" GeometricIntegrator(
                p_dir, BoxScheme())

            u_s, p_s = Symbolics.variable(:u), Symbolics.variable(:p)
            H_zk = MultisymplecticHamiltonian((u_s^2 + p_s^2) / 2, [u_s, p_s])
            p_zk = MultisymplecticPDEProblem(zeros(2, 2), [0.0 -1.0; 1.0 0.0], H_zk;
                D = 1, bc = :periodic,
                ics_function = (x, _) -> hcat(cos.(2π .* x), sin.(2π .* x)),
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
            @test_throws r"^ArgumentError: .*K" GeometricIntegrator(p_zk, BoxScheme())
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

        @testset "Convergence across models, even and odd N, Float64 and Float32" begin
            for T in (Float64, Float32)
                p_wave_base = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                    params = (c = T(7) / 10, A1 = T(4) / 5, A2 = T(1) / 5,
                        B1 = T(3) / 10, B2 = zero(T), l = one(T)),
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 6)
                for N in (6, 7, 8, 9)
                    p_wave = N == 6 ? p_wave_base :
                             _regrid_ms_problem(p_wave_base; xstep = one(T) / N)
                    r_wave = integrate(p_wave, EulerBoxScheme(); on_failure = :error)
                    @test all(r_wave.stats.converged)
                    assert_no_upcast(r_wave.traces[end], T)
                    @test r_wave.solution.z[end] != r_wave.solution.z[0]
                end

                # SineGordon (nonlinear)
                p_sg = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                    timespan = (zero(T), T(1) / 5), timestep = T(1) / 20,
                    xspan = (zero(T), one(T)), xstep = one(T) / 8)
                r_sg = integrate(p_sg, EulerBoxScheme(); on_failure = :error)
                @test all(r_sg.stats.converged)
                assert_no_upcast(r_sg.traces[end], T)

                # PeriodicVectorWave (D = 2, n = 6, nonlinear)
                p_pvw = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 8)
                r_pvw = integrate(p_pvw, EulerBoxScheme(); on_failure = :error)
                @test all(r_pvw.stats.converged)
                assert_no_upcast(r_pvw.traces[end], T)

                # Forced periodic wave
                p_forced = _forced_periodic_wave_problem(T; N = 16, timestep = T(1) / 40)
                r_forced = integrate(p_forced, EulerBoxScheme(); on_failure = :error)
                @test all(r_forced.stats.converged)
                assert_no_upcast(r_forced.traces[end], T)
            end
        end

        @testset "Order 1 in Δt and Δx (Float64 and Float32)" begin
            for T in (Float64, Float32)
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
                p_dx_base = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(1) / 16), timestep = T(1) / 160,
                    xstep = 2 * T(π) / 8)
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
                p_rot, p_unrot, Q = _rotated_wave_problem(T; N = 8)
                # Confirm UpperTriangular(K)^2 != 0 so the Darboux splitting path actually runs!
                Uk = triu(p_rot.K)
                Ul = triu(p_rot.L)
                @test norm(Uk * Uk) > T(1e-2)
                @test norm(Ul * Ul) > T(1e-2)

                # Default EulerBoxScheme() on rotated problem uses Darboux splitting.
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

                # Pushing forward the canonical splitting also matches under z -> Q z.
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

                # Order-1 check directly on default Darboux EulerBoxScheme() on rotated problem.
                errs_rot = T[]
                for k_res in (1, 2, 4)
                    pr = _regrid_ms_problem(p_rot;
                        timespan = (zero(T), T(2) / 5),
                        timestep = T(1) / (10 * k_res),
                        xstep = 2 * T(π) / (8 * k_res))
                    rr = integrate(pr, EulerBoxScheme(); on_failure = :error)
                    @test all(rr.stats.converged)
                    push!(errs_rot, _final_solution_error(pr, rr))
                end
                @test log2(errs_rot[2] / errs_rot[3]) ≥ T(0.9)
            end

            # BigFloat smoke (both canonical and non-canonical rotated!)
            p_big = Wave.multisymplectic_problem(; T = BigFloat, bc = :periodic,
                timespan = (zero(BigFloat), BigFloat(1) / 5), timestep = BigFloat(1) / 10,
                xspan = (zero(BigFloat), one(BigFloat)), xstep = one(BigFloat) / 6)
            r_big = integrate(p_big, EulerBoxScheme(); on_failure = :error)
            @test all(r_big.stats.converged)
            assert_no_upcast(r_big.traces[end], BigFloat)

            p_rot_big, _, _ = _rotated_wave_problem(BigFloat; N = 6,
                timespan = (zero(BigFloat), BigFloat(1) / 10),
                timestep = BigFloat(1) / 20)
            r_rot_big = integrate(p_rot_big, EulerBoxScheme(); on_failure = :error)
            @test all(r_rot_big.stats.converged)
            assert_no_upcast(r_rot_big.traces[end], BigFloat)
        end

        @testset "Custom splitting copy protection and refusal guards" begin
            p_wave = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                timespan = (0.0, 0.2), timestep = 0.05, xspan = (0.0, 1.0), xstep = 0.125)
            Kp = [0.0 -1.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
            Lp = [0.0 0.0 -1.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
            m_custom = EulerBoxScheme(; K_plus = Kp, L_plus = Lp)
            Kp .= 99.0
            Lp .= -99.0
            r_custom = integrate(p_wave, m_custom; on_failure = :error)
            r_def = integrate(p_wave, EulerBoxScheme(); on_failure = :error)
            @test r_custom.solution.z[end] == r_def.solution.z[end]

            # Invalid splittings at constructor time
            @test_throws r"^ArgumentError: .*K_plus" EulerBoxScheme(;
                K_plus = [1.0, 2.0])
            @test_throws r"^ArgumentError: .*non-empty" EulerBoxScheme(;
                K_plus = zeros(0, 0))
            @test_throws r"^ArgumentError: .*K_plus" EulerBoxScheme(;
                K_plus = [NaN 0.0; 0.0 0.0])
            @test_throws r"^ArgumentError: .*L_plus" EulerBoxScheme(;
                L_plus = [Inf 0.0; 0.0 0.0])
            @test_throws r"^ArgumentError: .*Bool" EulerBoxScheme(;
                K_plus = Bool[false true; false false])
            @test_throws r"^ArgumentError: .*real" EulerBoxScheme(;
                K_plus = ComplexF64[0 -1im; 0 0])
            @test_throws r"^ArgumentError: " EulerBoxScheme(;
                K_plus = _MSZeroBasedMatrix([0.0 -1.0; 0.0 0.0]))
            @test_throws r"^DimensionMismatch: .*square" EulerBoxScheme(;
                K_plus = zeros(2, 3))

            # Overflow on Float64 -> Float32 conversion in cache
            p_wave32 = Wave.multisymplectic_problem(; T = Float32, bc = :periodic,
                timespan = (0.0f0, 0.2f0), timestep = 0.05f0, xspan = (0.0f0, 1.0f0),
                xstep = 0.125f0)
            @test_throws r"^ArgumentError: .*not finite in Float32" GeometricIntegrator(
                p_wave32, EulerBoxScheme(;
                    K_plus = [0.0 1e40 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]))

            # Wrong size against problem
            @test_throws r"^DimensionMismatch: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = zeros(2, 2)))
            @test_throws r"^DimensionMismatch: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = zeros(2, 2)))

            # K_plus - K_plus' != K
            @test_throws r"^ArgumentError: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = zeros(3, 3)))
            # L_plus - L_plus' != L
            @test_throws r"^ArgumentError: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = zeros(3, 3)))

            # K_plus - K_plus' == K but K_plus^2 != 0 (e.g., K_plus = K/2 + I)
            Kp_nonnilp = [1.0 -0.5 0.0; 0.5 0.0 0.0; 0.0 0.0 0.0]
            @test norm(Kp_nonnilp - transpose(Kp_nonnilp) - p_wave.K) < 1e-14
            @test norm(Kp_nonnilp * Kp_nonnilp) > 0.5
            @test_throws r"^ArgumentError: .*K_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; K_plus = Kp_nonnilp))

            # L_plus - L_plus' == L but L_plus^2 != 0
            Lp_nonnilp = [1.0 0.0 -0.5; 0.0 0.0 0.0; 0.5 0.0 0.0]
            @test_throws r"^ArgumentError: .*L_plus" GeometricIntegrator(
                p_wave, EulerBoxScheme(; L_plus = Lp_nonnilp))

            # Dirichlet problem refusal
            p_dir = Wave.multisymplectic_problem(; T = Float64, bc = :dirichlet,
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
            @test_throws r"^ArgumentError: .*:periodic" GeometricIntegrator(
                p_dir, EulerBoxScheme())

            # Zero K refusal
            u_s, p_s = Symbolics.variable(:u), Symbolics.variable(:p)
            H_zk = MultisymplecticHamiltonian((u_s^2 + p_s^2) / 2, [u_s, p_s])
            p_zk = MultisymplecticPDEProblem(zeros(2, 2), [0.0 -1.0; 1.0 0.0], H_zk;
                D = 1, bc = :periodic,
                ics_function = (x, _) -> hcat(cos.(2π .* x), sin.(2π .* x)),
                timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
            @test_throws r"^ArgumentError: .*K" GeometricIntegrator(p_zk, EulerBoxScheme())
        end
    end

    @testset "Structural Jacobian sparsity and colored sparse Newton" begin
        pvw_6 = PeriodicVectorWave.multisymplectic_problem(; T = Float64,
            timespan = (0.0, 0.2), timestep = 0.05, xstep = 2π / 6)
        pvw_7 = _regrid_ms_problem(pvw_6; xstep = 2π / 7)
        sg_8 = SineGordon.multisymplectic_problem(; T = Float64, bc = :periodic,
            timespan = (0.0, 0.2), timestep = 0.05, xspan = (0.0, 1.0), xstep = 1 / 8)
        sg_16 = _regrid_ms_problem(sg_8; xstep = 1 / 16)
        sg_8_32 = SineGordon.multisymplectic_problem(; T = Float32, bc = :periodic,
            timespan = (0.0f0, 0.2f0), timestep = 0.05f0, xspan = (0.0f0, 1.0f0),
            xstep = 1.0f0 / 8)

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
                          32 * eps(Float64) * scale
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
            @testset "$(typeof(method)) — round-off conservation and negative control" begin
                for T in (Float64, Float32)
                    p_w8 = Wave.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(3) / 20), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 8)
                    p_w9 = _regrid_ms_problem(p_w8; xstep = one(T) / 9)
                    p_sg8 = SineGordon.multisymplectic_problem(; T = T, bc = :periodic,
                        timespan = (zero(T), T(3) / 20), timestep = T(1) / 20,
                        xspan = (zero(T), one(T)), xstep = one(T) / 8)
                    p_pvw7 = PeriodicVectorWave.multisymplectic_problem(; T = T,
                        timespan = (zero(T), T(3) / 20), timestep = T(1) / 20,
                        xstep = 2 * T(π) / 7)
                    p_rot8 = first(_rotated_wave_problem(T; N = 8,
                        timespan = (zero(T), T(3) / 20), timestep = T(1) / 20))

                    for (label, prob) in (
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

                # 8-arg exact tangent round-off check on nonlinear SineGordon
                p_sg_exact = SineGordon.multisymplectic_problem(; T = Float64,
                    bc = :periodic, timespan = (0.0, 0.1), timestep = 0.05,
                    xspan = (0.0, 1.0), xstep = 1 / 8)
                r_sg_ex = integrate(p_sg_exact, method; on_failure = :error)
                δ1_sg, δ2_sg = _tangent_pair(Float64, 8, 3)
                if method isa BoxScheme
                    _, Q_L, _, L_t = MultisymplecticIntegrators._ms_box_subspaces(
                        p_sg_exact, "test")
                    d1_1, d2_1, _, _ = MultisymplecticIntegrators._ms_box_tangent_step(
                        p_sg_exact, Q_L, L_t,
                        r_sg_ex.traces[1].z, r_sg_ex.traces[2].z, δ1_sg, δ2_sg)
                else
                    _, _, L_p,
                    L_m, V_p = MultisymplecticIntegrators._resolve_euler_splittings(
                        p_sg_exact, method, "test")
                    d1_1, d2_1 = MultisymplecticIntegrators._euler_box_tangent_step(
                        p_sg_exact, L_p, L_m, V_p,
                        r_sg_ex.traces[1].z, r_sg_ex.traces[2].z, δ1_sg, δ2_sg)
                end
                r8_exact = multisymplectic_residual(p_sg_exact, method,
                    r_sg_ex.traces[1], r_sg_ex.traces[2], δ1_sg, d1_1, δ2_sg, d2_1)
                scale_sg = (inv(0.05) + 8.0) * max(1.0, norm(δ1_sg) * norm(δ2_sg))
                @test maximum(abs, r8_exact) ≤ 128 * eps(Float64) * scale_sg

                # BigFloat smoke
                p_big = Wave.multisymplectic_problem(; T = BigFloat, bc = :periodic,
                    timespan = (zero(BigFloat), BigFloat(2) / 10),
                    timestep = BigFloat(1) / 10,
                    xspan = (zero(BigFloat), one(BigFloat)), xstep = one(BigFloat) / 6)
                r_big = integrate(p_big, method; on_failure = :error)
                N_b = length(xgrid(p_big))
                n_b = state_dim(p_big)
                δ1_b, δ2_b = _tangent_pair(BigFloat, N_b, n_b)
                R_big = multisymplectic_residual(p_big, method, r_big.traces, δ1_b, δ2_b)
                @test eltype(R_big) === BigFloat
                scale_b = (inv(timestep(p_big)) + BigFloat(N_b)) *
                          max(one(BigFloat), norm(δ1_b) * norm(δ2_b))
                @test maximum(abs, R_big) ≤ 128 * eps(BigFloat) * scale_b
            end

            @testset "$(typeof(method)) — multisymplectic_residual input validation" begin
                prob = Wave.multisymplectic_problem(; T = Float64, bc = :periodic,
                    timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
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
                @test_throws r"^ArgumentError: " multisymplectic_residual(
                    prob, method, s0, s1, _MSZeroBasedVector(δ1), δ2)
                @test_throws r"^ArgumentError: .*field z" multisymplectic_residual(
                    prob, method, (u = s0.z,), s1, δ1, δ2)
                @test_throws r"^ArgumentError: .*concrete" multisymplectic_residual(
                    prob, method, s0, s1, Real[x for x in δ1], δ2)
                @test_throws r"^ArgumentError: " multisymplectic_residual(
                    prob, method, _MSZeroBasedVector(run.traces), δ1, δ2)
                @test_throws r"^ArgumentError: .*AbstractVector or NamedTuple" multisymplectic_residual(
                    prob, method, 42, s1, δ1, δ2)
                @test_throws r"^ArgumentError: .*AbstractVector" multisymplectic_residual(
                    prob, method, (z = 42,), s1, δ1, δ2)

                # Dirichlet problem refused
                p_dir = Wave.multisymplectic_problem(; T = Float64, bc = :dirichlet,
                    timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
                @test_throws r"^ArgumentError: .*:periodic" multisymplectic_residual(
                    p_dir, method, s0, s1, δ1, δ2)
            end
        end
    end

    @testset "Warm residual! zero allocations" begin
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            # Positive control: verifies the barrier sees real allocations.
            ctrl = Float64[1.0, 2.0, 3.0, 4.0]
            @test _min_allocated(collect, ctrl) > 0

            for T in (Float64, Float32)
                prob = PeriodicVectorWave.multisymplectic_problem(; T = T,
                    timespan = (zero(T), T(2) / 5), timestep = T(1) / 20,
                    xstep = 2 * T(π) / 8)
                for method in (BoxScheme(), EulerBoxScheme())
                    int = GeometricIntegrator(prob, method)
                    x = copy(nlsolution(cache(int)))
                    b = similar(x)
                    alloc = _min_allocated(residual!, b, x, nothing, parameters(prob), int)
                    @test alloc == 0
                end
            end
        end
    end
end
