# A GeometricSolvers method as the solver of the B-spline slab and of the box scheme: the record of
# each step, the steps that the seam of GeometricIntegratorsBase stops, and the options that the
# GeometricSolvers path refuses. The fixed-boundary family's method is tested in
# `test/couplings/fixed_boundary_steps.jl`.
using GeometricIntegratorsBase
import GeometricSolvers
using LinearAlgebra: I
using MultisymplecticIntegrators
using SimpleSolvers
using Test

import GeometricIntegratorsBase: solver, solverstate

include("../helpers/testsetup.jl")

const GS = GeometricSolvers

"""Wave on `(0, 1)` at `h = dx = 0.05`, over `steps` steps."""
function wave(::Type{T}; steps = 2) where {T}
    return Wave.problem(T = T, timespan = (zero(T), T(steps * 0.05)), timestep = T(0.05),
        xstep = T(0.05))
end

"""The quadratic B-spline slab of two time cells and twenty space cells."""
function bspline(::Type{T}; keywords...) where {T}
    return SpaceTimeGalerkin(
        TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (zero(T), one(T)), n = 3);
        keywords...)
end

# Two norms of the residual at one guess agree up to the rounding of the two sums of squares.
agrees(a, b, ::Type{T}) where {T} = abs(a - b) ≤ 8 * eps(T) * max(one(T), abs(b))

@testset "a converged B-spline run" begin
    problem = wave(Float64)
    int = GeometricIntegrator(problem, bspline(Float64); solver = GS.Newton())
    options = config(solver(int))
    @test options isa GS.Options{Float64}
    run = @test_logs integrate(int)
    default = integrate(problem, bspline(Float64))
    @test run.stats.converged == [true, true]
    @test default.stats.converged == [true, true]
    @test all(≥(1), run.stats.iterations)
    @test all(run.stats.residuals .≤
              options.f_abstol .+ options.f_reltol .* run.stats.initial_residuals)
    # both runs evaluate the norm of the residual at the same guess
    @test all(agrees.(run.stats.initial_residuals, default.stats.initial_residuals, Float64))
    @test all(r -> r > 0, run.stats.initial_residuals)
end

@testset "a step capped at zero iterations" begin
    problem = wave(Float64)
    int = GeometricIntegrator(problem, bspline(Float64); solver = GS.Newton(),
        min_iterations = 0, max_iterations = 0)
    options = config(solver(int))
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS \(occurrence 1 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=1: ") (
        :warn, r"^GeometricSolvers returned MAXITERS \(occurrence 2 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=2: ") integrate(int)
    stats = run.stats
    @test stats.iterations == [0, 0]
    @test all(agrees.(stats.residuals, stats.initial_residuals, Float64))
    @test stats.converged == [false, false]
    # the step is unconverged under the rule, not only by the solver's code
    @test all(stats.initial_residuals .>
              options.f_abstol .+ options.f_reltol .* stats.initial_residuals)
    status = SimpleSolvers.status(solver(int), solverstate(int))
    @test status.code == GS.MAXITERS
    @test status.iterations == 0
end

@testset "a step capped at zero iterations keeps its guess" begin
    # The guess of the first slab, filled by the steps that precede the solve in
    # `integrate_step!`, on an integrator of its own.
    problem = wave(Float64; steps = 1)
    capped() = GeometricIntegrator(problem, bspline(Float64); solver = GS.Newton(),
        min_iterations = 0, max_iterations = 0)
    probe = capped()
    solution = GeometricIntegratorsBase.GeometricSolution(problem)
    solstep = GeometricIntegratorsBase.solutionstep(probe, solution[0])
    GeometricIntegratorsBase.reset!(solstep, GeometricIntegratorsBase.timesteps(solution)[1])
    c = GeometricIntegratorsBase.cache(probe)
    sol = GeometricIntegratorsBase.current(solstep)
    MultisymplecticIntegrators.slab_bottom!(c, c.coupling, problem,
        MultisymplecticIntegrators.ansatz(GeometricIntegratorsBase.method(probe)), sol)
    GeometricIntegratorsBase.initial_guess!(sol, GeometricIntegratorsBase.history(solstep),
        GeometricIntegratorsBase.parameters(solstep), probe)
    guess = copy(nlsolution(probe))
    int = capped()
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS \(occurrence 1 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=1: ") integrate(int)
    @test run.stats.iterations == [0]
    @test any(!iszero, guess)
    @test nlsolution(int) == guess
end

@testset "the package's verdict, not the solver's return code" begin
    # At zero iterations the residual is the initial residual r₀. With f_abstol = 0.6 r₀ and
    # f_reltol = 0.6, GeometricSolvers' residual test, r₀ ≤ max(0.6 r₀, 0.6 r₀), fails and the
    # solve returns MAXITERS, while the package's rule, r₀ ≤ 0.6 r₀ + 0.6 r₀, holds.
    problem = wave(Float64; steps = 1)
    keywords = (solver = GS.Newton(), min_iterations = 0, max_iterations = 0)
    unconverged = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS") (:warn,
        r"^The nonlinear solve did not converge") integrate(problem, bspline(Float64);
        keywords...)
    r₀ = only(unconverged.stats.initial_residuals)
    int = GeometricIntegrator(problem, bspline(Float64); keywords...,
        f_abstol = 0.6 * r₀, f_reltol = 0.6)
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS \(occurrence 1 ") integrate(int)
    @test SimpleSolvers.status(solver(int), solverstate(int)).code == GS.MAXITERS
    @test run.stats.iterations == [0]
    @test agrees(only(run.stats.initial_residuals), r₀, Float64)
    @test run.stats.converged == [true]
end

@testset "the box scheme" begin
    problem = wave(Float64)
    int = GeometricIntegrator(problem, BoxScheme(); solver = GS.Newton())
    @test config(solver(int)) isa GS.Options{Float64}
    run = @test_logs integrate(int)
    default = integrate(problem, BoxScheme())
    @test run.stats.converged == [true, true]
    @test default.stats.converged == [true, true]
    @test all(≥(1), run.stats.iterations)
    @test all(agrees.(run.stats.initial_residuals, default.stats.initial_residuals, Float64))
end

@testset "the box scheme capped at zero iterations" begin
    problem = wave(Float64)
    int = GeometricIntegrator(problem, BoxScheme(); solver = GS.Newton(),
        min_iterations = 0, max_iterations = 0)
    options = config(solver(int))
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS \(occurrence 1 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=1: ") (
        :warn, r"^GeometricSolvers returned MAXITERS \(occurrence 2 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=2: ") integrate(int)
    stats = run.stats
    @test stats.iterations == [0, 0]
    @test all(agrees.(stats.residuals, stats.initial_residuals, Float64))
    @test stats.converged == [false, false]
    @test all(stats.initial_residuals .>
              options.f_abstol .+ options.f_reltol .* stats.initial_residuals)
end

@testset "Float32" begin
    run = integrate(wave(Float32), bspline(Float32); solver = GS.Newton())
    stats = run.stats
    @test stats.converged == [true, true]
    @test eltype(stats.residuals) === Float32
    @test eltype(stats.initial_residuals) === Float32
    @test all(isfinite, stats.residuals)
    @test all(isfinite, stats.initial_residuals)
    assert_no_upcast(run.solution.u, Float32)
end

@testset "a NaN guess on the second slab, $T" for T in (Float64, Float32)
    # The guess is finite on the first slab and NaN on the second: the solve returns NONFINITE,
    # on which the seam throws the exception that ends the run.
    guess = FitTo(TargetFunction((t, x, p) -> t > T(0.05) ? T(NaN) :
                                              Wave.solution_u(t, x, p)))
    stopped = @test_logs (:warn, r"nonlinear solver failed at timestep n=2") integrate(
        wave(T; steps = 3), bspline(T; initial_guess = guess); solver = GS.Newton())
    @test length(stopped.traces) == 1
    @test all(entries -> length(entries) == 1, values(stopped.stats))
    @test stopped.stats.converged == [true]
end

@testset "a large finite guess, $T" for T in (Float64, Float32)
    # The sum of squares of the residual at this guess overflows; its norm does not, and the solve
    # of this linear slab takes one step. The package's relative rule
    # `residual ≤ f_abstol + f_reltol · r₀` accepts that step: at `r₀ ≈ 1.5e201` (1.5e31 in Float32)
    # its residual of 6e185 (2.4e24), and in Float64 its field's difference of about 1e185 from a
    # run from the exact guess, are the round-off of one Newton step at that scale, far below
    # `f_reltol · r₀`. Each step is recorded as converged, and the run logs no warning.
    big = T === Float64 ? T(1e200) : T(1e30)
    guess = FitTo(TargetFunction((t, x, p) -> t > T(0.05) ? big : Wave.solution_u(t, x, p)))
    run = @test_logs integrate(
        wave(T; steps = 3), bspline(T; initial_guess = guess); solver = GS.Newton())
    @test length(run.traces) == 3
    @test all(entries -> length(entries) == 3, values(run.stats))
    @test run.stats.converged == [true, true, true]
    @test run.stats.iterations[2] == 1
    @test isfinite(run.stats.residuals[2])
    @test isfinite(run.stats.initial_residuals[2])
end

@testset "a SimpleSolvers option, $key" for (key, value) in (
    :regularization_factor => 1e-8, :verbosity => 0,
    :linear_solver_method => SimpleSolvers.LapackPivotedQR())
    pattern = Regex("^MethodError: no method matching GeometricSolvers\\.Options\\(.*\\b$(key)::")
    @test_throws pattern GeometricIntegrator(wave(Float64), bspline(Float64);
        solver = GS.Newton(), (key => value,)...)
end

@testset "the direct linear solve, $T" for T in (Float32, Float64)
    int = GeometricIntegrator(
        wave(T; steps = 1), bspline(T; linear_solver = true); solver = GS.Newton())
    @test config(solver(int)) isa GS.Options{T}
    run = integrate(int)
    @test run.stats.iterations == [2]
    @test run.stats.converged == [true]
end

# The first factorisation builds the solver, each later one factorises the new matrix into it: the
# solve after a rank-2 matrix and then `2I` is that of `2I`.
@testset "the held factorisation, $T" for T in (Float32, Float64)
    method = GS.SVDFactorization(; rtol = sqrt(eps(T)))
    first = MultisymplecticIntegrators.factorise_held(nothing, T[1 0 1; 0 1 1; 1 1 2], method)
    @test first isa GS.LinearSolver
    @test GS.solve!(first, T[1, 1, 2])[2].rank == 2
    held = MultisymplecticIntegrators.factorise_held(first, Matrix{T}(2I, 3, 3), method)
    x, status = GS.solve!(held, T[2, 4, 6])
    @test status.code == GS.SUCCESS
    @test status.rank == 3
    @test isapprox(x, T[1, 2, 3]; rtol = 0, atol = 8 * eps(T) * 3)
end
