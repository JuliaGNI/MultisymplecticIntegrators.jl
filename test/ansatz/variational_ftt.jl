using ForwardDiff
using GeometricBase: parameters, timestep
using JET
using LinearAlgebra: svdvals
using MultisymplecticIntegrators
using MultisymplecticIntegrators: vftt_field, vftt_lagrangian, vftt_mass_matrix, vftt_step,
                                  vftt_run, vftt_step!, vftt_stepper, vftt_model
using Random: Xoshiro
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")

struct ZeroBasedVFTTVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.axes(v::ZeroBasedVFTTVec) = (0:(length(v.data) - 1),)
Base.size(v::ZeroBasedVFTTVec) = (length(v.data),)
Base.getindex(v::ZeroBasedVFTTVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedVFTTVec, x, i::Int) = (v.data[i + 1] = x)

# The rectangle rule of the φ⁴ density on the full tensor grid of `nq` nodes per axis, point by
# point, in Float64, plus the inertia of the centres and widths: the reference of the exact 1D
# contractions. It reads `q` and `q̇` in the layout of the ansatz, rank `r` the block
# `(c_r, x_{r,1}, …, x_{r,d}, w_{r,1}, …, w_{r,d})`.
function grid_action(sides, nq, (c, m, β), ε, q, q̇)
    d = length(sides)
    bs = 1 + 2d
    R = length(q) ÷ bs
    a = [Float64(s[1]) for s in sides]
    L = [Float64(s[2] - s[1]) for s in sides]
    w = prod(L) / nq^d
    kinetic = 0.0
    potential = 0.0
    for I in CartesianIndices(ntuple(_ -> nq, d))
        x = [a[μ] + (I[μ] - 1) * L[μ] / nq for μ in 1:d]
        u = 0.0
        ut = 0.0
        ∇u = zeros(d)
        for r in 1:R
            off = (r - 1) * bs
            ϕ = zeros(d)
            ϕx = zeros(d)
            ϕt = zeros(d)
            for μ in 1:d
                xr, wr = Float64(q[off + 1 + μ]), Float64(q[off + 1 + d + μ])
                ẋr, ẇr = Float64(q̇[off + 1 + μ]), Float64(q̇[off + 1 + d + μ])
                θ = π * (x[μ] - xr) / L[μ]
                ϕ[μ] = exp(-sin(θ)^2 / wr^2)
                # ∂ϕ/∂x and ∂ϕ/∂w; ∂ϕ/∂x_r = -∂ϕ/∂x
                ϕx[μ] = -ϕ[μ] * 2 * sin(θ) * cos(θ) * (π / L[μ]) / wr^2
                ϕw = ϕ[μ] * 2 * sin(θ)^2 / wr^3
                ϕt[μ] = -ϕx[μ] * ẋr + ϕw * ẇr
            end
            others(ν) = prod((ϕ[μ] for μ in 1:d if μ != ν); init = 1.0)
            cr, ċr = Float64(q[off + 1]), Float64(q̇[off + 1])
            u += cr * prod(ϕ)
            ut += ċr * prod(ϕ) + cr * sum(ϕt[ν] * others(ν) for ν in 1:d)
            for ν in 1:d
                ∇u[ν] += cr * ϕx[ν] * others(ν)
            end
        end
        kinetic += w * ut^2 / 2
        potential += w * (c^2 * sum(abs2, ∇u) / 2 + m^2 * u^2 / 2 + β * u^4 / 4)
    end
    for r in 1:R, j in 2:bs

        kinetic += ε * Float64(q̇[(r - 1) * bs + j])^2 / 2
    end
    return kinetic - potential, kinetic + potential
end

# A random state of `R` ranks: amplitudes in [0.4, 0.8], centres in the box, widths in [0.2, 0.4]
# of the side, and normal velocities of scale 0.5. The draws are untyped and rounded on assignment.
function random_state(rng, ::Type{T}, sides, R) where {T}
    d = length(sides)
    bs = 1 + 2d
    q = zeros(T, R * bs)
    q̇ = zeros(T, R * bs)
    for r in 1:R
        off = (r - 1) * bs
        q[off + 1] = 0.4 + 0.4 * rand(rng)
        for μ in 1:d
            a, b = sides[μ]
            q[off + 1 + μ] = a + (0.2 + 0.6 * rand(rng)) * (b - a)
            q[off + 1 + d + μ] = 0.2 + 0.2 * rand(rng)
        end
        for j in 1:bs
            q̇[off + j] = 0.5 * randn(rng)
        end
    end
    return q, q̇
end

# The start of the scaling runs: rank 1 at amplitude 0.7, centres 0.30, widths 0.35 and centre
# velocities 0.20; rank 2 at 0.5, 0.70, 0.36 and -0.15; every other velocity zero.
function scaling_state(d)
    bs = 1 + 2d
    q = zeros(2bs)
    q̇ = zeros(2bs)
    q[1] = 0.7
    q[2:(1 + d)] .= 0.30
    q[(2 + d):bs] .= 0.35
    q̇[2:(1 + d)] .= 0.20
    q[bs + 1] = 0.5
    q[(bs + 2):(bs + 1 + d)] .= 0.70
    q[(bs + 2 + d):(2bs)] .= 0.36
    q̇[(bs + 2):(bs + 1 + d)] .= -0.15
    return q, q̇
end

unit_box(T, d) = ntuple(_ -> (zero(T), one(T)), d)

function scaling_problem(::Type{T}, d) where {T}
    return SeparableLagrangianPDEProblem(; xspan = unit_box(T, d),
        timespan = (zero(T), T(0.225)), timestep = T(0.015), c = 0.3, m = 0.5, β = 0.5)
end

function collision_problem(::Type{T}) where {T}
    return SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
        timespan = (zero(T), T(0.9)), timestep = T(0.015), c = 0.5, m = 0.5, β = 1)
end

const COLLISION_Q0 = [0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15]
const COLLISION_V0 = [0, 0.70, 0.15, 0, 0, 0, -0.70, -0.15, 0, 0]

# The fields of a result that carry the element type: every one but `converged`.
typed_fields(result) = Base.structdiff(result, NamedTuple{(:converged,)})

# The deviation of `energy[2:end]` from `energy[2]`, relative to `energy[2]`.
deviation_from_step(energy) = maximum(abs, energy[2:end] .- energy[2]) / abs(energy[2])

# The deviation of an energy trace from the `Float64` trace, relative to its first energy.
trace_deviation(energy, energy64) = maximum(abs, energy .- energy64) / abs(energy64[1])

# The max norm of `∂S/∂q_n + p_n` of step `k` of a result, with `S(q_n, q_{n+1}) =
# h L((q_n + q_{n+1}) / 2, (q_{n+1} - q_n) / h)` differentiated by ForwardDiff in `q_n`.
function step_residual(problem, ansatz, result, k)
    h = timestep(problem)
    q_b = result.q[:, k + 1]
    S(q_a) = h * vftt_lagrangian(problem, ansatz, (q_a .+ q_b) ./ 2, (q_b .- q_a) ./ h)[1]
    return maximum(abs, ForwardDiff.gradient(S, result.q[:, k]) .+ result.p[:, k])
end

# The stop of the solve of each step of a result: `f_abstol` of the options that `vftt_stepper`
# sets, raised by the round-off bound of the step.
function step_stop(problem, ansatz, result)
    model = vftt_model(problem, ansatz)
    f_abstol = vftt_stepper(model, timestep(problem), length(ansatz.q₀)).options.f_abstol
    return f_abstol .+ result.bound
end

# The step of `vftt_run` that reports the solve of call `j` as failed and returns the values of
# `vftt_step!` otherwise.
function fail_at(j)
    calls = Ref(0)
    return function (stepper, q_n, p_n, guess)
        calls[] += 1
        q_next, p_next, residual, success, bound = vftt_step!(stepper, q_n, p_n, guess)
        return q_next, p_next, residual, success && calls[] != j, bound
    end
end

# The normal-manifold residual of a `d = 2` state `(q, q̇)` on the `nq²` tensor nodes of the box.
function normal_residual(problem, ansatz, q, q̇, nq)
    (; c, m, β) = parameters(problem)
    sides = xspan(problem)
    nodes(μ) = [sides[μ][1] + (i - 1) * (sides[μ][2] - sides[μ][1]) / nq for i in 1:nq]
    points = vec([(x, y) for x in nodes(1), y in nodes(2)])
    weights = fill(prod(s -> s[2] - s[1], sides) / nq^2, length(points))
    field(p, x) = vftt_field(problem, ansatz, p, x)
    a_pde = map(points) do x
        H = ForwardDiff.hessian(y -> field(q, (y[1], y[2])), [x[1], x[2]])
        u = field(q, x)
        c^2 * (H[1, 1] + H[2, 2]) - m^2 * u - β * u^3
    end
    a_curv = map(points) do x
        ForwardDiff.derivative(s -> ForwardDiff.derivative(t -> field(q .+ t .* q̇, x), s), 0.0)
    end
    J_u = ForwardDiff.jacobian(p -> [field(p, x) for x in points], q)
    return normal_manifold_residual(a_pde, a_curv, J_u, weights).residual
end

@testset "Variational functional tensor train" begin
    @testset "the contractions against the tensor grid, d = $d, $T" for (d, nq, sides) in (
            (2, 32, ((0.0, 1.0), (-0.5, 1.5))),
            (3, 16, ((0.0, 1.0), (-0.5, 1.5), (0.25, 1.0)))),
        T in (Float64, Float32)

        problem = SeparableLagrangianPDEProblem(;
            xspan = sides, timespan = (zero(T), one(T)),
            timestep = T(0.1), c = 0.5, m = 0.5, β = 1)
        rng = Xoshiro(20261214)
        for _ in 1:3
            q, q̇ = random_state(rng, T, sides, 2)
            ansatz = VariationalFTTAnsatz(q, q̇; nq, inertia = 1e-4)
            L, E = vftt_lagrangian(problem, ansatz, q, q̇)
            L_grid, E_grid = grid_action(sides, nq, (0.5, 0.5, 1.0), Float64(T(1e-4)), q, q̇)
            # The error source is the rounding of the sums: the contractions sum `nq` nodes per
            # axis in `T`, and the reference sums the `nq^d` grid points in `Float64`. A sum of
            # `N` terms rounds to at most `N eps` times the sum of its absolute terms, which is
            # `T_kin + V = E_grid` here, since every term of the density is non-negative. Relative
            # to `abs(L_grid)`, the bound is `E_grid / abs(L_grid)` times larger: the cancellation
            # in `T_kin - V`.
            tol = (nq * eps(T) + nq^d * eps(Float64)) * E_grid
            @test abs(L - L_grid) ≤ tol
            @test abs(E - E_grid) ≤ tol
            assert_no_upcast(L, T)
            assert_no_upcast(E, T)
        end
    end

    @testset "the canonical gauge has full column rank" begin
        problem = SeparableLagrangianPDEProblem(; xspan = unit_box(Float64, 2),
            timespan = (0.0, 1.0), timestep = 0.1)
        θ = [0.88, 0.3, 0.4, 0.18, 0.20, -0.63, 0.7, 0.65, 0.16, 0.22]
        ansatz = VariationalFTTAnsatz(θ, zero(θ))
        points = vec([(0.05 + 0.085 * i, 0.05 + 0.085 * j) for i in 0:10, j in 0:10])
        J = ForwardDiff.jacobian(p -> [vftt_field(problem, ansatz, p, x) for x in points], θ)
        audit = gauge_nullity_audit(J)
        @test audit.nullity == 0
        @test audit.normalized_spectrum[end] > 1e-4
        # The negative control: one amplitude per axis, a scaling nullity per rank.
        θ_raw = [0.8, 1.1, 0.3, 0.4, 0.18, 0.20, -0.7, 0.9, 0.7, 0.65, 0.16, 0.22]
        raw(p) = [sum(p[6(r - 1) + 1] * p[6(r - 1) + 2] *
                      exp(-sin(π * (x - p[6(r - 1) + 3]))^2 / p[6(r - 1) + 5]^2) *
                      exp(-sin(π * (y - p[6(r - 1) + 4]))^2 / p[6(r - 1) + 6]^2)
                  for r in 1:2) for (x, y) in points]
        @test gauge_nullity_audit(ForwardDiff.jacobian(raw, θ_raw)).nullity == 2
    end

    @testset "the inertia at zero amplitude, $T" for T in (Float64, Float32)
        problem = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
            timespan = (zero(T), T(0.03)), timestep = T(0.015), c = 0.5, m = 0.5, β = 1)
        q_zero = [0, 0.3, 0.4, 0.25, 0.25, 0.5, 0.7, 0.6, 0.25, 0.25]
        q_same = [0.5, 0.3, 0.4, 0.25, 0.25, 0.5, 0.3, 0.4, 0.25, 0.25]
        q̇ = [0, 0.1, 0, 0, 0, 0, -0.1, 0, 0, 0]
        bare = VariationalFTTAnsatz(q_zero, q̇; nq = 32, inertia = 0)
        held = VariationalFTTAnsatz(q_zero, q̇; nq = 32, inertia = 1e-4)
        M_bare = vftt_mass_matrix(problem, bare, T.(q_zero))
        M_held = vftt_mass_matrix(problem, held, T.(q_zero))
        assert_no_upcast(M_held, T)
        @test minimum(svdvals(M_bare)) < (T === Float64 ? 1e-15 : 5e-7)
        @test minimum(svdvals(M_held)) ≥ 0.9e-4
        @test_throws r"^ArgumentError: integrate: the mass matrix at the start is degenerate" integrate(
            problem, bare)
        @test_throws r"^ArgumentError: integrate: the mass matrix at the start is degenerate" integrate(
            problem, VariationalFTTAnsatz(q_same, q̇; nq = 32, inertia = 1e-4))
        @test_throws r"^ArgumentError: integrate: the mass matrix at the start is degenerate" integrate(
            problem, VariationalFTTAnsatz(q_same, q̇; nq = 32, inertia = 1))
        result = integrate(problem, held)
        @test result.converged
        @test all(isfinite, result.q)
        @test result.q[:, end] != result.q[:, 1]
    end

    collisions = Dict(T => integrate(collision_problem(T),
                          VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 48,
                              inertia = 0)) for T in (Float64, Float32))

    @testset "the 2+1D collision, $T" for T in (Float64, Float32)
        problem = collision_problem(T)
        ansatz = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 48, inertia = 0)
        result = collisions[T]
        @test result.converged
        @test size(result.q) == (10, 61)
        @test size(result.p) == (10, 61)
        @test length(result.times) == length(result.energy) == length(result.cond_M) == 61
        @test length(result.residual) == 60
        @test result.times[end] ≈ T(0.9)
        @test result.q[:, 1] == T.(COLLISION_Q0)
        @test result.q[:, 2] != result.q[:, 1]
        # The solve of each step stops at `step_stop`, `8 eps(T)` plus the step's round-off bound,
        # from `256 eps(T)` to `662 eps(T)` here; a step that ends on GeometricSolvers' step test
        # above it fails here. The residuals also stay below the absolute stop `512 eps(T)`,
        # which this test asserts beside `step_stop`, as `step_stop` lies above it on some steps.
        @test all(result.residual .≤ step_stop(problem, ansatz, result))
        @test maximum(result.residual) ≤ 512 * eps(T)
        # The residual against an independent gradient of the discrete action, to the rounding of
        # a sum of the size of the momentum.
        for k in (1, 60)
            @test abs(result.residual[k] - step_residual(problem, ansatz, result, k)) ≤
                  8 * eps(T) * max(1, maximum(abs, result.p[:, k]))
        end
        @test maximum(energy_error(problem, ansatz, result)) < 1e-2
        @test deviation_from_step(result.energy) < 8e-3
        @test all(isfinite, result.cond_M)
        @test trace_deviation(result.energy, collisions[Float64].energy) < 1e-4
        assert_no_upcast(typed_fields(result), T)
        @test result.converged isa Bool
        # The records of the start and of the first step, against the seams.
        q₀, q̇₀ = T.(COLLISION_Q0), T.(COLLISION_V0)
        M₀ = vftt_mass_matrix(problem, ansatz, q₀)
        @test result.p[:, 1] ≈ M₀ * q̇₀ rtol=8 * eps(T)
        @test result.energy[1] ≈ vftt_lagrangian(problem, ansatz, q₀, q̇₀)[2] rtol=8 * eps(T)
        @test energy_error(problem, ansatz, result)[1] == 0
        q₁ = result.q[:, 2]
        h = timestep(problem)
        @test result.energy[2] ≈
              vftt_lagrangian(problem, ansatz, (q₀ .+ q₁) ./ 2, (q₁ .- q₀) ./ h)[2] rtol=8 *
                                                                                         eps(T)
        @test result.cond_M[1] ≈ legendre_nondegeneracy(M₀).cond rtol=8 * eps(T)
        @test result.cond_M[2] ≈
              legendre_nondegeneracy(vftt_mass_matrix(problem, ansatz, q₁)).cond rtol=8 *
                                                                                      eps(T)
        if T === Float64
            q0, p0 = result.q[:, 1], result.p[:, 1]
            audit = symplecticity_defect(
                (q, p) -> vftt_step(problem, ansatz, q, p), q0, p0;
                eps_fd = 1e-4)
            @test audit.defect < 1e-9
        end
    end

    # The collision on the box `[0, s]²`, with the centres, the centre velocities and `c`
    # multiplied by `s`, so that every term of the density scales as `s²` and the dynamics in box
    # units do not change. The floor of the step's residual scales with the action, and so does
    # its round-off bound; an absolute stop fails steps at `s = 30`.
    @testset "the stop scales with the action, s = 30, $T" for T in (Float64, Float32)
        s = 30
        q₀, q̇₀ = copy(COLLISION_Q0), copy(COLLISION_V0)
        for r in 0:1, j in 2:3

            q₀[5r + j] *= s
            q̇₀[5r + j] *= s
        end
        problem = SeparableLagrangianPDEProblem(;
            xspan = ((zero(T), T(s)), (zero(T), T(s))),
            timespan = (zero(T), T(0.9)), timestep = T(0.015), c = 0.5 * s, m = 0.5, β = 1)
        ansatz = VariationalFTTAnsatz(q₀, q̇₀; nq = 48, inertia = 0)
        result = integrate(problem, ansatz)
        @test result.converged
        @test all(result.residual .≤ step_stop(problem, ansatz, result))
        # the stop lies above `8 eps(T)` by the bound, which scales as `s²`
        @test minimum(result.bound) > 512 * eps(T)
        # the bound of the collision on the unit box, at which its energy test holds too
        @test maximum(energy_error(problem, ansatz, result)) < 1e-2
    end

    scaling = Dict((T, d) => integrate(scaling_problem(T, d),
                       VariationalFTTAnsatz(scaling_state(d)...; nq = 32, inertia = 1e-4))
    for T in (Float64, Float32), d in (2, 4, 6))

    @testset "the cost grows with d, d = $d, $T" for d in (2, 4, 6), T in (Float64, Float32)

        problem = scaling_problem(T, d)
        ansatz = VariationalFTTAnsatz(scaling_state(d)...; nq = 32, inertia = 1e-4)
        result = scaling[(T, d)]
        @test size(result.q) == (2 * (1 + 2d), 16)
        @test result.converged
        # The solve of each step stops at `step_stop`.
        @test all(result.residual .≤ step_stop(problem, ansatz, result))
        @test maximum(energy_error(problem, ansatz, result)) < 5e-3
        @test trace_deviation(result.energy, scaling[(Float64, d)].energy) < 1e-4
        assert_no_upcast(typed_fields(result), T)
        if T === Float64 && d ≤ 4
            q0, p0 = result.q[:, 1], result.p[:, 1]
            audit = symplecticity_defect(
                (q, p) -> vftt_step(problem, ansatz, q, p), q0, p0;
                eps_fd = d == 2 ? 1e-4 : 1e-5)
            @test audit.defect < 1e-9
        end
    end

    @testset "the memory is linear in d" begin
        bytes = map((2, 6)) do d
            problem = scaling_problem(Float64, d)
            ansatz = VariationalFTTAnsatz(scaling_state(d)...; nq = 32, inertia = 1e-4)
            q, q̇ = scaling_state(d)
            min_allocated(vftt_lagrangian, problem, ansatz, q, q̇)
        end
        @test bytes[2] ≤ 4 * bytes[1]
    end

    @testset "the Pareto record of the collision" begin
        problem = collision_problem(Float64)
        ansatz = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 48, inertia = 0)
        result = collisions[Float64]
        h = timestep(problem)
        q̇ = (result.q[:, end] .- result.q[:, end - 1]) ./ h
        R_perp = normal_residual(problem, ansatz, result.q[:, end], q̇, 48)
        @test isfinite(R_perp)
        @test R_perp ≥ 0
        step_defect(problem, ansatz, result, eps_fd) = symplecticity_defect(
            (q, p) -> vftt_step(problem, ansatz, q, p), result.q[:, 1], result.p[:, 1];
            eps_fd).defect
        records = [(label = "collision", dof = 10, error = NaN,
            rel_dE = maximum(energy_error(problem, ansatz, result)),
            cond_M = maximum(result.cond_M), R_perp,
            symp_defect = step_defect(problem, ansatz, result, 1e-4))]
        for d in (2, 4, 6)
            problem_d = scaling_problem(Float64, d)
            ansatz_d = VariationalFTTAnsatz(scaling_state(d)...; nq = 32, inertia = 1e-4)
            result_d = scaling[(Float64, d)]
            q̇_d = (result_d.q[:, end] .- result_d.q[:, end - 1]) ./ timestep(problem_d)
            push!(records,
                (label = "scaling d = $d", dof = size(result_d.q, 1), error = NaN,
                    rel_dE = maximum(energy_error(problem_d, ansatz_d, result_d)),
                    cond_M = maximum(result_d.cond_M),
                    R_perp = d == 2 ?
                             normal_residual(problem_d, ansatz_d, result_d.q[:, end],
                        q̇_d, 32) : NaN,
                    symp_defect = d ≤ 4 ?
                                  step_defect(problem_d, ansatz_d, result_d,
                        d == 2 ? 1e-4 : 1e-5) :
                                  NaN))
        end
        summary = pareto_frontier_summary(records)
        @test length(summary.rows) == 4
        @test isfinite(records[2].R_perp)
    end

    @testset "the guards" begin
        q = COLLISION_Q0
        q̇ = COLLISION_V0
        problem = collision_problem(Float64)
        dm(pattern, f) = @test_throws pattern f()
        # The ansatz.
        dm(r"^ArgumentError: VariationalFTTAnsatz: the state must be non-empty",
            () -> VariationalFTTAnsatz(Float64[], Float64[]))
        dm(
            r"^DimensionMismatch: VariationalFTTAnsatz: q̇₀ has length 9 and q₀ has length 10",
            () -> VariationalFTTAnsatz(q, q̇[1:9]))
        dm(r"^ArgumentError: VariationalFTTAnsatz: Bool entries are not supported",
            () -> VariationalFTTAnsatz(Any[true; q[2:end]], q̇))
        dm(r"^ArgumentError: VariationalFTTAnsatz: Bool entries are not supported",
            () -> VariationalFTTAnsatz(q, falses(10)))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: expected real numeric entries, got String",
            () -> VariationalFTTAnsatz(Any["a"; q[2:end]], q̇))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: expected real numeric entries, got element type ComplexF64",
            () -> VariationalFTTAnsatz(complex.(q), q̇))
        dm(r"^ArgumentError: VariationalFTTAnsatz: q₀ must contain only finite entries",
            () -> VariationalFTTAnsatz([NaN; q[2:end]], q̇))
        dm(r"^ArgumentError: VariationalFTTAnsatz: q̇₀ must contain only finite entries",
            () -> VariationalFTTAnsatz(q, [q̇[1:9]; Inf]))
        dm(r"^ArgumentError: VariationalFTTAnsatz: nq must be at least 2, got 1",
            () -> VariationalFTTAnsatz(q, q̇; nq = 1))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: inertia must be finite and non-negative, got -0\.0001",
            () -> VariationalFTTAnsatz(q, q̇; inertia = -1e-4))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: inertia must be finite and non-negative, got Inf",
            () -> VariationalFTTAnsatz(q, q̇; inertia = Inf))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: inertia must be finite and non-negative, got NaN",
            () -> VariationalFTTAnsatz(q, q̇; inertia = NaN))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: inertia must be a real number, not a Bool",
            () -> VariationalFTTAnsatz(q, q̇; inertia = true))
        dm(
            r"^ArgumentError: VariationalFTTAnsatz: inertia must be a real number, got String",
            () -> VariationalFTTAnsatz(q, q̇; inertia = "1"))
        # The edges that the ansatz accepts: two nodes per axis and no inertia.
        edge = VariationalFTTAnsatz(Float32.(q), q̇; nq = 2, inertia = 0)
        @test edge.nq == 2
        @test edge.inertia === 0.0
        @test edge.q₀ isa Vector{Float64}
        # The start, where the dimension of the box is known.
        dm(
            r"^DimensionMismatch: integrate: a state on a 2-dimensional box has R\(1 \+ 2d\) = 5R entries, got 9",
            () -> integrate(problem, VariationalFTTAnsatz(q[1:9], q̇[1:9])))
        dm(r"^ArgumentError: integrate: the widths must be positive, got 0\.0 at index 5",
            () -> integrate(problem, VariationalFTTAnsatz([q[1:4]; 0; q[6:end]], q̇)))
        dm(
            r"^ArgumentError: integrate: the widths must be positive, got -0\.15 at index 10",
            () -> integrate(problem, VariationalFTTAnsatz([q[1:9]; -0.15], q̇)))
        problem32 = collision_problem(Float32)
        dm(r"^ArgumentError: integrate: q₀ must contain only finite entries",
            () -> integrate(problem32, VariationalFTTAnsatz([1e300; q[2:end]], q̇)))
        dm(r"^ArgumentError: integrate: q̇₀ must contain only finite entries",
            () -> integrate(problem32, VariationalFTTAnsatz(q, [1e300; q̇[2:end]])))
        dm(r"^ArgumentError: integrate: inertia must be finite in Float32, got Inf",
            () -> integrate(problem32, VariationalFTTAnsatz(q, q̇; inertia = 1e40)))
        dm(
            r"^ArgumentError: integrate: the action, the energy or the mass matrix is not finite at the start",
            () -> integrate(problem32, VariationalFTTAnsatz([1e10; q[2:end]], q̇)))
        dm(r"^ArgumentError: integrate: the mass matrix at the start is degenerate",
            () -> integrate(problem,
                VariationalFTTAnsatz([0; q[2:5]; 0; q[7:end]], q̇; inertia = 0)))
        big_problem = SeparableLagrangianPDEProblem(; xspan = unit_box(BigFloat, 2),
            timespan = (big"0.0", big"0.015"), timestep = big"0.015", c = 0.5, m = 0.5, β = 1)
        dm(
            r"^ArgumentError: legendre_nondegeneracy: element type BigFloat is not supported",
            () -> integrate(big_problem, VariationalFTTAnsatz(q, q̇)))
        # The condition number of a mass matrix that is not finite is NaN, not an error.
        for T in (Float64, Float32)
            @test MultisymplecticIntegrators.vftt_cond(T[2 0; 0 1]) === T(2)
            @test isnan(MultisymplecticIntegrators.vftt_cond(T[NaN 0; 0 1]))
            assert_no_upcast(MultisymplecticIntegrators.vftt_cond(T[Inf 0; 0 1]), T)
        end
        # A run whose steps do not succeed goes on to its end, with converged = false.
        unstable = SeparableLagrangianPDEProblem(; xspan = unit_box(Float64, 2),
            timespan = (0.0, 2.5), timestep = 0.5, c = 0.5, m = 0.5, β = -50)
        unstable_ansatz = VariationalFTTAnsatz(q, q̇; nq = 16)
        result = integrate(unstable, unstable_ansatz)
        @test !result.converged
        @test size(result.q) == (10, 6)
        # The state after a failed solve depends on round-off, so only the first step, which
        # starts from the given state, is read: its residual is that of its accepted state.
        @test result.residual[1] > 1e-2
        @test isapprox(
            result.residual[1], step_residual(unstable, unstable_ansatz, result, 1);
            rtol = 1e-10)
        # The single step from the same start, which does not converge, throws.
        @test_throws r"^vftt_step: the step did not converge" vftt_step(
            unstable, unstable_ansatz, result.q[:, 1], result.p[:, 1])
        # The status of a step, set through the step of the run: a step that does not succeed
        # clears converged, and leaves the stored states as they are.
        for T in (Float64, Float32)
            short = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
                timespan = (zero(T), T(0.045)), timestep = T(0.015), c = 0.5, m = 0.5, β = 1)
            short_ansatz = VariationalFTTAnsatz(q, q̇; nq = 16, inertia = 0)
            reference = integrate(short, short_ansatz)
            seam = vftt_run(vftt_step!, short, short_ansatz)
            @test length(seam.residual) == 3
            @test seam.converged === reference.converged === true
            for field in (:q, :p, :residual, :bound, :energy, :cond_M)
                @test getfield(seam, field) == getfield(reference, field)
            end
            failed_first = vftt_run(fail_at(1), short, short_ansatz)
            @test !failed_first.converged
            for field in (:q, :p, :residual)
                @test getfield(failed_first, field) == getfield(reference, field)
            end
            @test !vftt_run(fail_at(3), short, short_ansatz).converged
        end
        # One rank runs, on a time span that starts away from zero and a box away from the origin.
        one_rank = SeparableLagrangianPDEProblem(; xspan = ((0.5, 1.5), (-1.0, 0.0)),
            timespan = (0.3, 0.345), timestep = 0.015, c = 0.5, m = 0.5, β = 1)
        one_rank_ansatz = VariationalFTTAnsatz(
            [q[1]; q[2] + 0.5; q[3] - 1; q[4:5]], q̇[1:5];
            nq = 32)
        result = integrate(one_rank, one_rank_ansatz)
        @test result.converged
        @test size(result.q) == (5, 4)
        @test result.times ≈ [0.3, 0.315, 0.33, 0.345] rtol=8 * eps(Float64)
        @test result.q[:, end] != result.q[:, 1]
        # The solve of each step stops at `step_stop`, up to `623 eps` here, and the residuals
        # stay below the absolute stop `512 eps`, which this test asserts beside `step_stop`.
        @test all(result.residual .≤ step_stop(one_rank, one_rank_ansatz, result))
        @test maximum(result.residual) ≤ 512 * eps()
    end

    @testset "inference, JET and the type, $T" for T in (Float64, Float32)
        problem = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
            timespan = (zero(T), T(0.03)), timestep = T(0.015), c = 0.5, m = 0.5, β = 1)
        ansatz = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 16)
        q = T.(COLLISION_Q0)
        q̇ = T.(COLLISION_V0)
        @inferred vftt_lagrangian(problem, ansatz, q, q̇)
        @inferred vftt_mass_matrix(problem, ansatz, q)
        p = vftt_mass_matrix(problem, ansatz, q) * q̇
        @inferred vftt_step(problem, ansatz, q, p)
        @inferred integrate(problem, ansatz)
        if JET.JET_AVAILABLE
            JET.@test_opt target_modules = (MultisymplecticIntegrators,) vftt_step(
                problem, ansatz, q, p)
            JET.@test_opt target_modules = (MultisymplecticIntegrators,) integrate(
                problem, ansatz)
        else
            @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
        end
        @test !(VariationalFTTAnsatz <: SpaceTimeAnsatz)
    end

    @testset "the field against the contraction, $T" for T in (Float64, Float32)
        # With c = β = 0 and q̇ = 0 the energy is ½m²∫u², which the rectangle rule of the field
        # gives on the same nodes.
        sides = ((T(0.25), T(1.25)), (T(-1), T(1)))
        problem = SeparableLagrangianPDEProblem(;
            xspan = sides, timespan = (zero(T), one(T)),
            timestep = T(0.1), c = 0, m = 0.7, β = 0)
        q = T.(COLLISION_Q0)
        ansatz = VariationalFTTAnsatz(q, zero(q); nq = 24)
        nodes(μ) = [sides[μ][1] + (i - 1) * (sides[μ][2] - sides[μ][1]) / 24 for i in 1:24]
        w = (sides[1][2] - sides[1][1]) * (sides[2][2] - sides[2][1]) / 24^2
        ∫u² = sum(vftt_field(problem, ansatz, q, (x, y))^2 for x in nodes(1), y in nodes(2))
        _, E = vftt_lagrangian(problem, ansatz, q, zero(q))
        @test E ≈ T(0.7)^2 * w * ∫u² / 2 rtol=(T === Float64 ? 1e-12 : 5e-4)
        assert_no_upcast(vftt_field(problem, ansatz, q, (T(0.5), T(0.5))), T)
    end

    @testset "the field and the mass matrix take nested duals" begin
        problem = collision_problem(Float64)
        ansatz = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 16)
        # The second derivative of the kinetic energy along a path in q, through the mass matrix.
        q̇ = COLLISION_V0
        δ = [0.01, 0.02, -0.01, 0.003, -0.002, 0.0, 0.01, 0.02, 0.001, 0.0]
        kinetic(s) = q̇' * vftt_mass_matrix(problem, ansatz, COLLISION_Q0 .+ s .* δ) * q̇ / 2
        second = ForwardDiff.derivative(s -> ForwardDiff.derivative(kinetic, s), 0.0)
        ε = 1e-3
        fd = (kinetic(ε) - 2 * kinetic(0.0) + kinetic(-ε)) / ε^2
        @test isapprox(second, fd; rtol = 1e-4)
        # The kinetic energy is the quadratic form of the mass matrix.
        L, E = vftt_lagrangian(problem, ansatz, COLLISION_Q0, q̇)
        L0, E0 = vftt_lagrangian(problem, ansatz, COLLISION_Q0, zero(q̇))
        @test isapprox((E + L) / 2, kinetic(0.0); rtol = 1e-12)
        @test isapprox(E0, -L0; rtol = 1e-14)
    end

    @testset "symmetric quartic potential vs brute-force R^4 oracle and R = 1, β = 0: $T" for T in (
        Float64, Float32)
        # Brute-force R^4 sum directly from node values `Φ`, independent of permutation weights.
        function brute_force_quartic(model, q)
            d = length(model.lengths)
            bs = 1 + 2d
            R = length(q) ÷ bs
            nq = model.nq
            Φ, _ = MultisymplecticIntegrators._vftt_nodes(model, q, nothing)
            S = promote_type(T, eltype(q))
            quartic = zero(S)
            for r4 in 1:R, r3 in 1:R, r2 in 1:R, r1 in 1:R
                p4 = one(S)
                for μ in 1:d
                    acc = zero(S)
                    for i in 1:nq
                        acc += Φ[i, r1, μ] * Φ[i, r2, μ] * Φ[i, r3, μ] * Φ[i, r4, μ]
                    end
                    p4 *= (model.lengths[μ] / nq) * acc
                end
                quartic += q[(r1 - 1) * bs + 1] * q[(r2 - 1) * bs + 1] *
                           q[(r3 - 1) * bs + 1] * q[(r4 - 1) * bs + 1] * p4
            end
            return model.β * quartic / 4
        end

        # R = 4, d = 2, β = 1.3 with distinct coefficients hits all 5 multiplicity classes
        # (1, 4, 6, 12, 24) and catches any wrong multinomial weight (e.g. 12 vs 24).
        sides = ((T(0.0), T(1.0)), (T(-0.5), T(1.5)))
        rng = Xoshiro(20261216)
        q4, q̇4 = random_state(rng, T, sides, 4)
        # Ensure all 4 amplitudes are distinct and non-unit so every multiplicity class contributes.
        for r in 1:4
            q4[(r - 1) * 5 + 1] = T(0.35 + 0.23 * r)
        end
        prob_b = SeparableLagrangianPDEProblem(;
            xspan = sides, timespan = (zero(T), one(T)),
            timestep = T(0.1), c = T(0.7), m = T(0.4), β = T(1.3))
        prob_0 = SeparableLagrangianPDEProblem(;
            xspan = sides, timespan = (zero(T), one(T)),
            timestep = T(0.1), c = T(0.7), m = T(0.4), β = zero(T))
        ans4 = VariationalFTTAnsatz(q4, q̇4; nq = 16, inertia = T(1e-4))
        model_b = vftt_model(prob_b, ans4)
        model_0 = vftt_model(prob_0, ans4)

        V_b = MultisymplecticIntegrators._vftt_potential(model_b, q4)
        V_0 = MultisymplecticIntegrators._vftt_potential(model_0, q4)
        Q_ref = brute_force_quartic(model_b, q4)
        assert_no_upcast(V_b, T)
        assert_no_upcast(V_0, T)
        @test Q_ref > zero(T)
        # Pure quartic check (`c = 0, m = 0`) has no cancellation from the quadratic terms.
        prob_q = SeparableLagrangianPDEProblem(;
            xspan = sides, timespan = (zero(T), one(T)),
            timestep = T(0.1), c = zero(T), m = zero(T), β = T(1.3))
        V_q = MultisymplecticIntegrators._vftt_potential(vftt_model(prob_q, ans4), q4)
        assert_no_upcast(V_q, T)
        # Error source: both sides sum the same positive terms (positive amplitudes, factors ≥ 0, so
        # the sums have condition 1) in a different order, with at most d (nq + 4) + 4 + R⁴
        # roundings of u = eps / 2 each, about 150 eps here. The literal 8 eps sits below that worst
        # case and above the measured 0 (Float64) and 2.0 eps (Float32).
        @test isapprox(V_q, Q_ref; rtol = 8 * eps(T))
        # `V_b` adds the quartic to a quadratic part equal to that of `V_0`, and `V_b - V_0`
        # subtracts it again: three roundings of u on |V_b|, beside the quartic's own 8 eps above.
        # Measured: 0.13 eps |V_b|.
        @test abs((V_b - V_0) - Q_ref) ≤ 3 * eps(T) / 2 * abs(V_b) + 8 * eps(T) * Q_ref

        # Fused `_vftt_lagrangian` agrees with separate kinetic and potential evaluations to 8 eps(T).
        L_b, E_b = vftt_lagrangian(prob_b, ans4, q4, q̇4)
        L_0, E_0 = vftt_lagrangian(prob_0, ans4, q4, q̇4)
        assert_no_upcast((; L_b, E_b, L_0, E_0), T)
        K_ref = MultisymplecticIntegrators._vftt_kinetic(model_b, q4, q̇4)
        @test isapprox(L_b, K_ref - V_b; rtol = 8 * eps(T), atol = 8 * eps(T) * E_b)
        @test isapprox(E_b, K_ref + V_b; rtol = 8 * eps(T))
        @test isapprox(L_0, K_ref - V_0; rtol = 8 * eps(T), atol = 8 * eps(T) * E_0)
        @test isapprox(E_0, K_ref + V_0; rtol = 8 * eps(T))
        @test isapprox(E_b - E_0, Q_ref; rtol = 8 * eps(T), atol = 8 * eps(T) * abs(E_b))

        # Minimal rank R = 1 with both β = 0 and β = 1.3.
        q1, q̇1 = random_state(rng, T, sides, 1)
        ans1 = VariationalFTTAnsatz(q1, q̇1; nq = 16, inertia = T(1e-4))
        for (prob, β_val) in ((prob_0, 0.0), (prob_b, 1.3))
            L1, E1 = vftt_lagrangian(prob, ans1, q1, q̇1)
            L1_ref, E1_ref = grid_action(
                sides, 16, (Float64(T(0.7)), Float64(T(0.4)), Float64(T(β_val))),
                Float64(T(1e-4)), q1, q̇1)
            tol1 = (16 * eps(T) + 16^2 * eps(Float64)) * E1_ref
            assert_no_upcast((; L1, E1), T)
            @test abs(L1 - L1_ref) ≤ tol1
            @test abs(E1 - E1_ref) ≤ tol1
        end
    end

    @testset "a factor of width floatmax(T) is constant: $T" for T in (Float64, Float32)
        prob1 = SeparableLagrangianPDEProblem(;
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = ((zero(T), T(2π)),), c = one(T), m = T(0.5), β = T(1.3))
        q_big = T[T(1.5), T(1.2), floatmax(T)]
        ans_big = VariationalFTTAnsatz(q_big, zero(q_big); nq = 5, inertia = one(T))
        L_big, E_big = vftt_lagrangian(prob1, ans_big, q_big, zero(q_big))
        @test isfinite(L_big) && isfinite(E_big)
        @test vftt_field(prob1, ans_big, q_big, (T(2.5),)) == T(1.5)
    end

    @testset "Analytical _vftt_mass_matrix vs nested-AD oracle: d = $d, R = $R, ε = $ε, $T" for d in (
            1, 2, 3),
        R in (1, 3),
        ε in (0.0, 1.7e-3),
        T in (Float64, Float32)
        all_sides = ((T(0.0), T(1.3)), (T(-0.4), T(1.7)), (T(0.2), T(1.5)))
        sides = all_sides[1:d]
        rng = Xoshiro(20261217 + 100 * d + 10 * R + (ε > 0 ? 1 : 0))
        q, q̇ = random_state(rng, T, sides, R)
        # Ensure every amplitude, centre and width is distinct and non-unit.
        bs = 1 + 2d
        for r in 1:R
            off = (r - 1) * bs
            q[off + 1] = T((isodd(r) ? 1 : -1) * (0.45 + 0.27 * r))
        end
        prob = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), T(0.03)), timestep = T(0.015), c = T(0.7), m = T(0.4),
            β = T(1.1))
        ans = VariationalFTTAnsatz(q, q̇; nq = 12, inertia = T(ε))
        model = vftt_model(prob, ans)
        M_ana = @inferred vftt_mass_matrix(prob, ans, q)
        M_ad = invoke(MultisymplecticIntegrators._vftt_mass_matrix,
            Tuple{MultisymplecticIntegrators.SeparableModel{d, T}, AbstractVector},
            model, q)
        assert_no_upcast(M_ana, T)
        @test size(M_ana) == (length(q), length(q))
        @test M_ana == transpose(M_ana)
        @test maximum(abs, M_ana .- M_ad) ≤ 8 * eps(T) * maximum(abs, M_ad)
    end

    @testset "Analytical _vftt_mass_matrix narrow width, nested Dual, and allocation ceiling: $T" for T in (
        Float64, Float32)

        # Narrow finite width `w = sqrt(floatmin(T))` stays finite and matches AD oracle.
        for d in (1, 2)
            sides = ntuple(μ -> (zero(T), T(1.0 + 0.3 * μ)), d)
            bs = 1 + 2d
            q_narrow = zeros(T, bs)
            q_narrow[1] = T(0.8)
            for μ in 1:d
                q_narrow[1 + μ] = T(0.35 + 0.1 * μ)
                q_narrow[1 + d + μ] = sqrt(floatmin(T))
            end
            prob = SeparableLagrangianPDEProblem(; xspan = sides,
                timespan = (zero(T), T(0.03)), timestep = T(0.015), c = T(0.5), m = T(0.5),
                β = T(1.0))
            ans = VariationalFTTAnsatz(q_narrow, zero(q_narrow); nq = 8, inertia = T(1e-3))
            model = vftt_model(prob, ans)
            M_ana = @inferred vftt_mass_matrix(prob, ans, q_narrow)
            M_ad = invoke(MultisymplecticIntegrators._vftt_mass_matrix,
                Tuple{MultisymplecticIntegrators.SeparableModel{d, T}, AbstractVector},
                model, q_narrow)
            assert_no_upcast(M_ana, T)
            @test all(isfinite, M_ana)
            @test maximum(abs, M_ana .- M_ad) ≤ 8 * eps(T) * max(one(T), maximum(abs, M_ad))
        end

        # Nested ForwardDiff.Dual through analytical vftt_mass_matrix in both precisions.
        prob_d = collision_problem(T)
        ans_d = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 12)
        q_d = T.(COLLISION_Q0)
        q̇_d = T.(COLLISION_V0)
        δ_d = T[0.01, 0.02, -0.01, 0.003, -0.002, 0.0, 0.01, 0.02, 0.001, 0.0]
        kin(s) = q̇_d' * vftt_mass_matrix(prob_d, ans_d, q_d .+ s .* δ_d) * q̇_d / 2
        d2 = ForwardDiff.derivative(s -> ForwardDiff.derivative(kin, s), zero(T))
        @test d2 isa T
        @test isfinite(d2)
        kin64(s) = COLLISION_V0' *
                   vftt_mass_matrix(collision_problem(Float64),
                       VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 12),
                       COLLISION_Q0 .+ s .* Float64.(δ_d)) * COLLISION_V0 / 2
        d2_ref = ForwardDiff.derivative(s -> ForwardDiff.derivative(kin64, s), 0.0)
        @test isapprox(d2, d2_ref; rtol = T === Float64 ? 1e-12 : 1e-4)

        # Analytical mass matrix at d = 2, R = 4, nq = 16 stays below 50 kB.
        if Base.JLOptions().check_bounds != 1
            sides2 = ((zero(T), T(1.0)), (zero(T), T(1.3)))
            rng = Xoshiro(20261217)
            q4, q̇4 = random_state(rng, T, sides2, 4)
            prob4 = SeparableLagrangianPDEProblem(; xspan = sides2,
                timespan = (zero(T), T(0.03)), timestep = T(0.015), c = T(0.5), m = T(0.5),
                β = T(1.0))
            ans4 = VariationalFTTAnsatz(q4, q̇4; nq = 16, inertia = T(1e-4))
            @test min_allocated(collect, q4) > 0
            @test min_allocated(vftt_mass_matrix, prob4, ans4, q4) < 50_000
        end
    end

    @testset "diagnostics_every for VariationalFTTAnsatz: $T" for T in (Float64, Float32)
        for nsteps in (1, 4, 5)
            h = T(0.015)
            prob = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
                timespan = (zero(T), nsteps * h), timestep = h, c = T(0.5), m = T(0.5),
                β = T(1.0))
            ans = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 16, inertia = T(1e-4))
            r_def = integrate(prob, ans)
            r1 = @inferred integrate(prob, ans; diagnostics_every = 1)
            @test r1.cond_M == r_def.cond_M
            @test length(r1.cond_M) == nsteps + 1

            r0 = @inferred integrate(prob, ans; diagnostics_every = 0)
            @test r0.cond_M isa Vector{T}
            @test isempty(r0.cond_M)
            @test r0.times == r1.times
            @test r0.q == r1.q
            @test r0.p == r1.p
            @test r0.energy == r1.energy
            @test r0.residual == r1.residual
            @test r0.bound == r1.bound
            @test r0.converged === r1.converged

            for k in (2, Int32(2), 100)
                rk = @inferred integrate(prob, ans; diagnostics_every = k)
                ki = Int(k)
                expected_idx = [1; [n + 1 for n in 1:nsteps if n % ki == 0 || n == nsteps]]
                @test length(rk.cond_M) == length(expected_idx)
                @test rk.cond_M isa Vector{T}
                @test rk.cond_M == r1.cond_M[expected_idx]
                @test rk.q == r1.q
                @test rk.p == r1.p
                @test rk.energy == r1.energy
                @test rk.times == r1.times
                @test rk.residual == r1.residual
                @test rk.bound == r1.bound
                @test rk.converged === r1.converged
            end
        end

        prob_g = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
            timespan = (zero(T), T(0.03)), timestep = T(0.015), c = T(0.5), m = T(0.5),
            β = T(1.0))
        ans_g = VariationalFTTAnsatz(COLLISION_Q0, COLLISION_V0; nq = 16, inertia = T(1e-4))
        @test_throws r"^ArgumentError: diagnostics_every must be ≥ 0, got -1$" integrate(
            prob_g, ans_g; diagnostics_every = -1)
        @test_throws r"^ArgumentError: diagnostics_every must be ≥ 0, got " integrate(
            prob_g, ans_g; diagnostics_every = typemin(Int))
        @test_throws r"^ArgumentError: diagnostics_every must be an integer, not a Bool, got true$" integrate(
            prob_g, ans_g; diagnostics_every = true)
        @test_throws r"^ArgumentError: diagnostics_every must be an integer, not a Bool, got false$" integrate(
            prob_g, ans_g; diagnostics_every = false)
        @test_throws Regex(
            "^ArgumentError: diagnostics_every must be ≤ typemax\\(Int\\), got $(typemax(UInt64))\$") integrate(
            prob_g, ans_g; diagnostics_every = typemax(UInt64))
        @test_throws r"^ArgumentError: diagnostics_every must be ≤ typemax\(Int\)," integrate(
            prob_g, ans_g; diagnostics_every = Int128(typemax(Int)) + 1)
        @test_throws r"^ArgumentError: diagnostics_every must be ≤ typemax\(Int\)," integrate(
            prob_g, ans_g; diagnostics_every = BigInt(typemax(Int)) + 1)
        r_big = @inferred integrate(prob_g, ans_g; diagnostics_every = BigInt(typemax(Int)))
        r_ref_g = integrate(prob_g, ans_g; diagnostics_every = 1)
        @test r_big.cond_M isa Vector{T}
        @test r_big.cond_M == [r_ref_g.cond_M[1], r_ref_g.cond_M[end]]
        @test r_big.q == r_ref_g.q && r_big.p == r_ref_g.p

        # Skipping per-step mass-matrix / condition-number diagnostics saves > 10 kB over 6 steps.
        # `diagnostics_every = 2` evaluates 3 of the 6 per-step mass matrices that `1` evaluates,
        # so it saves about half of what `0` saves; one third leaves room for allocation drift.
        if Base.JLOptions().check_bounds != 1
            h6 = T(0.015)
            prob6 = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
                timespan = (zero(T), 6 * h6), timestep = h6, c = T(0.5), m = T(0.5),
                β = T(1.0))
            b1 = min_allocated(integrate, prob6, ans_g; diagnostics_every = 1)
            b0 = min_allocated(integrate, prob6, ans_g; diagnostics_every = 0)
            b2 = min_allocated(integrate, prob6, ans_g; diagnostics_every = 2)
            @test b1 - b0 > 10_000
            @test b1 - b2 > (b1 - b0) / 3
        end
    end

    @testset "VFTT shape, indexing, scratch, and stepper guards" begin
        for T in (Float64, Float32, BigFloat)
            sides = ((zero(T), one(T)), (zero(T), T(1.3)))
            prob = SeparableLagrangianPDEProblem(; xspan = sides,
                timespan = (zero(T), T(0.03)), timestep = T(0.015), c = T(0.5), m = T(0.5),
                β = T(1.0))
            q_ok = T[0.8, 0.3, 0.3, 0.2, 0.2]
            ans = VariationalFTTAnsatz(q_ok, zero(q_ok); nq = 8, inertia = T(1e-3))
            model = vftt_model(prob, ans)

            # Analytical _vftt_mass_matrix refuses empty, short, and non-multiple-of-(1+2d) vectors.
            @test_throws r"^DimensionMismatch: _vftt_mass_matrix: q has length 0," vftt_mass_matrix(
                prob, ans, T[])
            @test_throws r"^DimensionMismatch: _vftt_mass_matrix: q has length 3," vftt_mass_matrix(
                prob, ans, T[0.8, 0.3, 0.3])
            @test_throws r"^DimensionMismatch: _vftt_mass_matrix: q has length 6," vftt_mass_matrix(
                prob, ans, vcat(q_ok, one(T)))
            @test_throws r"^DimensionMismatch: _vftt_mass_matrix: q has length 7," vftt_mass_matrix(
                prob, ans, ones(T, 7))
            offset_err = r"^ArgumentError: offset arrays are not supported"
            @test_throws offset_err vftt_mass_matrix(
                prob, ans, ZeroBasedVFTTVec(copy(q_ok)))

            # _vftt_lagrangian (with and without scratch) refuses bad lengths, bad scratch, and offset arrays.
            scratch = MultisymplecticIntegrators._VFTTScratch{T}(8, 1, 2)
            bad_scratch = MultisymplecticIntegrators._VFTTScratch{T}(6, 1, 2)
            @test_throws r"^DimensionMismatch: _vftt_lagrangian: q has length 0," MultisymplecticIntegrators._vftt_lagrangian(
                model, T[], T[])
            @test_throws r"^DimensionMismatch: _vftt_lagrangian: q has length 3," MultisymplecticIntegrators._vftt_lagrangian(
                model, T[0.8, 0.3, 0.3], T[0.0, 0.0, 0.0], scratch)
            @test_throws r"^DimensionMismatch: _vftt_lagrangian: q̇ has length 4, expected 5$" MultisymplecticIntegrators._vftt_lagrangian(
                model, q_ok, zeros(T, 4), scratch)
            @test_throws r"^DimensionMismatch: _vftt_lagrangian: scratch size" MultisymplecticIntegrators._vftt_lagrangian(
                model, q_ok, zero(q_ok), bad_scratch)
            @test_throws offset_err MultisymplecticIntegrators._vftt_lagrangian(
                model, ZeroBasedVFTTVec(copy(q_ok)), zero(q_ok), scratch)
            @test_throws offset_err MultisymplecticIntegrators._vftt_lagrangian(
                model, q_ok, ZeroBasedVFTTVec(zero(q_ok)), scratch)
        end

        # Narrow Float32 scratch with Float64 state throws ArgumentError without narrowing.
        prob32 = SeparableLagrangianPDEProblem(; xspan = unit_box(Float32, 2),
            timespan = (0.0f0, 0.03f0), timestep = 0.015f0, c = 0.5f0, m = 0.5f0, β = 1.0f0)
        q32 = Float32[0.8, 0.3, 0.3, 0.2, 0.2]
        model32 = vftt_model(prob32, VariationalFTTAnsatz(q32, zero(q32); nq = 8, inertia = 1.0f-3))
        scratch32 = MultisymplecticIntegrators._VFTTScratch{Float32}(8, 1, 2)
        @test_throws r"^ArgumentError: _vftt_lagrangian: scratch element type Float32 would narrow Float64$" MultisymplecticIntegrators._vftt_lagrangian(
            model32, Float64.(q32), zeros(Float64, 5), scratch32)

        # vftt_step! guards input lengths and 1-based indexing before writing, and stays low-allocation.
        for T in (Float64, Float32)
            h = T(0.015)
            prob = SeparableLagrangianPDEProblem(; xspan = unit_box(T, 2),
                timespan = (zero(T), 2 * h), timestep = h, c = T(0.5), m = T(0.5), β = T(1.0))
            q0 = T.(COLLISION_Q0)
            v0 = T.(COLLISION_V0)
            ans = VariationalFTTAnsatz(q0, v0; nq = 12, inertia = T(1e-4))
            model = vftt_model(prob, ans)
            stepper = vftt_stepper(model, h, length(q0))
            p0 = vftt_mass_matrix(prob, ans, q0) * v0
            g0 = q0 .+ h .* v0
            fill!(stepper.x, T(42))
            fill!(stepper.solver_u, T(43))
            fill!(stepper.solver_p.q_n, T(44))
            fill!(stepper.solver_p.p_n, T(45))
            @test_throws r"^DimensionMismatch: vftt_step!: q_n has length 9, expected 10$" vftt_step!(
                stepper, q0[1:9], p0, g0)
            @test_throws r"^DimensionMismatch: vftt_step!: p_n has length 9, expected 10$" vftt_step!(
                stepper, q0, p0[1:9], g0)
            @test_throws r"^DimensionMismatch: vftt_step!: guess has length 9, expected 10$" vftt_step!(
                stepper, q0, p0, g0[1:9])
            offset_err = r"^ArgumentError: offset arrays are not supported"
            @test_throws offset_err vftt_step!(
                stepper, ZeroBasedVFTTVec(copy(q0)), p0, g0)
            @test_throws offset_err vftt_step!(
                stepper, q0, ZeroBasedVFTTVec(copy(p0)), g0)
            @test_throws offset_err vftt_step!(
                stepper, q0, p0, ZeroBasedVFTTVec(copy(g0)))
            @test all(==(T(42)), stepper.x)
            @test all(==(T(43)), stepper.solver_u)
            @test all(==(T(44)), stepper.solver_p.q_n)
            @test all(==(T(45)), stepper.solver_p.p_n)
            if T === Float32
                @test_throws r"^ArgumentError: vftt_step!: stepper element type Float32 would narrow Float64$" vftt_step!(
                    stepper, Float64.(q0), Float64.(p0), Float64.(g0))
                @test all(==(T(42)), stepper.x)
                @test all(==(T(43)), stepper.solver_u)
                @test all(==(T(44)), stepper.solver_p.q_n)
                @test all(==(T(45)), stepper.solver_p.p_n)
            else
                # Widening Float32 inputs into a Float64 stepper preserves Float64 outputs
                q_w, p_w, r_w, ok_w, b_w = @inferred vftt_step!(
                    stepper, Float32.(q0), Float32.(p0), Float32.(g0))
                @test q_w isa Vector{Float64} && p_w isa Vector{Float64}
                @test r_w isa Float64 && b_w isa Float64 && ok_w
            end
            if Base.JLOptions().check_bounds != 1 # skipped where a run forces --check-bounds=yes
                @test min_allocated(collect, q0) > 0
                @test min_allocated(vftt_step!, stepper, q0, p0, g0) <
                      (T === Float64 ? 2_000 : 1_500)
            end
        end
    end
end
