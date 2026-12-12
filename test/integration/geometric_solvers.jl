# A GeometricSolvers method as the solver of the B-spline slab and of the box scheme: the record of
# each step, the steps that the seam of GeometricIntegratorsBase stops, and the options that the
# GeometricSolvers path refuses; and the default solver of each family, its linear solve and its
# cut. The fixed-boundary family's runs are tested in `test/couplings/fixed_boundary_steps.jl`, the
# symbolic family's cut on a caller's method in `test/ansatz/symbolic.jl`.
using GeometricIntegratorsBase
import GeometricEquations
import GeometricSolvers
using LinearAlgebra: I
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet
using Symbolics
using Test

import GeometricIntegratorsBase: default_solver, solver
import GeometricSolutions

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
    options = solver(int).options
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
    options = solver(int).options
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=1: ") (
        :warn, r"^GeometricSolvers returned MAXITERS at timestep n=2 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=2: ") integrate(int)
    stats = run.stats
    @test stats.iterations == [0, 0]
    @test all(agrees.(stats.residuals, stats.initial_residuals, Float64))
    @test stats.converged == [false, false]
    # the step is unconverged under the rule, not only by the solver's code
    @test all(stats.initial_residuals .>
              options.f_abstol .+ options.f_reltol .* stats.initial_residuals)
    @test run.solution.retcode == GeometricSolutions.ReturnCode.MaxIters
    @test run.solution.stats.nmaxiters == 2
    @test run.solution.stats.nnonliniter == 0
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
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (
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
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") integrate(int)
    @test run.solution.retcode == GeometricSolutions.ReturnCode.MaxIters
    @test run.stats.iterations == [0]
    @test agrees(only(run.stats.initial_residuals), r₀, Float64)
    @test run.stats.converged == [true]
end

@testset "the box scheme" begin
    # at `f_reltol = √eps`: at the default `f_reltol = 0` each step of the box scheme ends at
    # LINESEARCH_FAILED near a residual of `1e-14` (K111 in `KNOWN_ISSUES.md`)
    problem = wave(Float64)
    reltol = sqrt(eps(Float64))
    int = GeometricIntegrator(problem, BoxScheme(); solver = GS.Newton(), f_reltol = reltol)
    @test solver(int).options isa GS.Options{Float64}
    run = @test_logs integrate(int)
    default = integrate(problem, BoxScheme(); f_reltol = reltol)
    @test run.stats.converged == [true, true]
    @test default.stats.converged == [true, true]
    @test all(≥(1), run.stats.iterations)
    @test all(agrees.(run.stats.initial_residuals, default.stats.initial_residuals, Float64))
end

@testset "the box scheme capped at zero iterations" begin
    problem = wave(Float64)
    int = GeometricIntegrator(problem, BoxScheme(); solver = GS.Newton(),
        min_iterations = 0, max_iterations = 0)
    options = solver(int).options
    run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (
        :warn, r"^The nonlinear solve did not converge at timestep n=1: ") (
        :warn, r"^GeometricSolvers returned MAXITERS at timestep n=2 ") (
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
    # which ends the run before the step is copied.
    guess = FitTo(TargetFunction((t, x, p) -> t > T(0.05) ? T(NaN) :
                                              Wave.solution_u(t, x, p)))
    stopped = @test_logs (:warn,
        r"^Nonlinear solver failed at timestep n=2: GeometricSolvers returned NONFINITE") integrate(
        wave(T; steps = 3), bspline(T; initial_guess = guess); solver = GS.Newton())
    @test stopped.solution.retcode == GeometricSolutions.ReturnCode.Unstable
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
    # `f_reltol · r₀`. Each step is recorded as converged, and the run logs no warning. The run
    # takes `f_reltol = √eps(T)`: at the default `f_reltol = 0` GeometricSolvers iterates on at
    # the round-off of that scale (K111 in `KNOWN_ISSUES.md`).
    big = T === Float64 ? T(1e200) : T(1e30)
    guess = FitTo(TargetFunction((t, x, p) -> t > T(0.05) ? big : Wave.solution_u(t, x, p)))
    run = @test_logs integrate(
        wave(T; steps = 3), bspline(T; initial_guess = guess); solver = GS.Newton(),
        f_reltol = sqrt(eps(T)))
    @test length(run.traces) == 3
    @test all(entries -> length(entries) == 3, values(run.stats))
    @test run.stats.converged == [true, true, true]
    @test run.stats.iterations[2] == 1
    @test isfinite(run.stats.residuals[2])
    @test isfinite(run.stats.initial_residuals[2])
end

# Each option of SimpleSolvers is refused, with a caller's GeometricSolvers method and with the
# default one, by the message of GeometricIntegratorsBase.
@testset "a SimpleSolvers option, $key" for (key, value) in (
    :regularization_factor => 1e-8, :verbosity => 0)
    pattern = Regex("^ArgumentError: $(key) is a SimpleSolvers option, removed in GeometricIntegratorsBase 0\\.8")
    @test_throws pattern GeometricIntegrator(wave(Float64), bspline(Float64);
        solver = GS.Newton(), (key => value,)...)
    @test_throws pattern GeometricIntegrator(wave(Float64), bspline(Float64);
        (key => value,)...)
end

@variables t x p[1:3]

"""
The five families on `wave(T)`, each with its default solver: the B-spline slab, the box scheme,
a symbolic slab, a `:last_layer` network slab and a fixed-boundary network slab.
"""
function families(::Type{T}) where {T}
    span = (zero(T), one(T))
    symbolic = SymbolicAnsatz(p[1] * sin(p[2] * x - p[3] * t), t, x, p;
        xspan = span, start = T[1, 1, 1])
    network = NetworkAnsatz(S = 10, D = 1, mode = :last_layer, xspan = span, degree = 3,
        ncells = (2, 5))
    fixed = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :abg, mode = :all,
        xspan = span, nq = (6, 4), ncells = 3, D = 1)
    return (bspline = bspline(T), box = BoxScheme(),
        symbolic = SpaceTimeGalerkin(symbolic, WeakInitialAndBoundaryConditions()),
        network = SpaceTimeGalerkin(network, WeakInitialAndBoundaryConditions()),
        fixed = SpaceTimeGalerkin(fixed, FixedBoundary()))
end

# The linear solve of a family's step: LU where the Jacobian is square and of full rank, the SVD
# where it is a saddle point that can be rank deficient.
const LU_FAMILIES = (:bspline, :box)
const SVD_FAMILIES = (:symbolic, :network, :fixed)

@testset "the default solver of each family" begin
    methods = families(Float64)
    for family in LU_FAMILIES
        newton = default_solver(methods[family])
        @test newton isa GS.Newton
        @test newton.linsolve isa GS.LUFactorization
        @test newton.globalization isa GS.DogLeg
    end
    for family in SVD_FAMILIES
        newton = default_solver(methods[family])
        @test newton isa GS.Newton
        @test newton.globalization isa GS.DogLeg
        @test newton.linsolve isa GS.SVDFactorization
        @test newton.linsolve.rtol === nothing
    end
end

@testset "the solver each family builds, $T" for T in (Float32, Float64)
    cut = (bspline = nothing, box = nothing, symbolic = sqrt(eps(T)),
        network = sqrt(eps(T)), fixed = MultisymplecticIntegrators.fixed_boundary_qr_cut(T))
    cap = (bspline = 100, box = 100, symbolic = 100, network = 100, fixed = 300)
    for (family, method) in pairs(families(T))
        s = solver(GeometricIntegrator(wave(T), method))
        @test s.method isa GS.Newton
        @test s.method.globalization isa GS.DogLeg
        if family in LU_FAMILIES
            @test s.method.linsolve isa GS.LUFactorization
        else
            @test s.method.linsolve isa GS.SVDFactorization
            @test s.method.linsolve.rtol == cut[family]
        end
        @test s.options isa GS.Options{T}
        @test s.options.max_iterations == cap[family]
    end
end

@testset "a caller's linear solve on the B-spline slab, $T" for T in (Float32, Float64)
    # the B-spline slab takes no cut, on the caller's method and through linear_solver_method
    linsolve(int::GeometricIntegrator) = solver(int).method.linsolve
    int = GeometricIntegrator(wave(T), bspline(T);
        solver = GS.Newton(; linsolve = GS.SVDFactorization()))
    @test linsolve(int) isa GS.SVDFactorization
    @test linsolve(int).rtol === nothing
    int = GeometricIntegrator(wave(T), bspline(T);
        linear_solver_method = GS.SVDFactorization())
    @test linsolve(int) isa GS.SVDFactorization
    @test linsolve(int).rtol === nothing
end

@testset "linear_solver_method on the box scheme, $T" for T in (Float32, Float64)
    # the key replaces the linear solve of the default and of a caller's Newton; the box takes no cut
    linsolve(int::GeometricIntegrator) = solver(int).method.linsolve
    int = GeometricIntegrator(wave(T), BoxScheme();
        linear_solver_method = GS.SVDFactorization())
    @test linsolve(int) isa GS.SVDFactorization
    @test linsolve(int).rtol === nothing
    @test solver(int).method.globalization isa GS.DogLeg
    int = GeometricIntegrator(wave(T), BoxScheme(); solver = GS.Newton(),
        linear_solver_method = GS.SVDFactorization(; rtol = 1e-3))
    @test linsolve(int) isa GS.SVDFactorization
    # GeometricSolvers holds the method in the precision of the iterate
    @test linsolve(int).rtol == T(1e-3)
    int = GeometricIntegrator(wave(T), BoxScheme();
        solver = GS.Newton(; linsolve = GS.SVDFactorization()),
        linear_solver_method = GS.LUFactorization())
    @test linsolve(int) isa GS.LUFactorization
end

# A caller's `Newton` keeps every field but its linear solve when `linear_solver_method` replaces
# that solve and when the cut rebuilds it. Each field takes a value other than its default; a
# refinement and a Broyden update exclude each other, so two methods cover them. GeometricSolvers
# holds each field in the precision of the iterate, so a real number of the caller's field is
# compared after its rounding to that precision; a Broyden update takes a factor in that precision.
same(a::Real, b::Real) = a == oftype(a, b)
same(a::Function, b::Function) = a === b
function same(a, b)
    return nameof(typeof(a)) === nameof(typeof(b)) &&
           all(f -> same(getfield(a, f), getfield(b, f)), fieldnames(typeof(a)))
end
@testset "a caller's Newton keeps its other fields, $T" for T in (Float32, Float64)
    callers_jacobian(J, x, params) = nothing
    common = (;
        globalization = GS.Backtracking(), jacobian = callers_jacobian, regularization = 1e-10,
        reuse = 3, best = true, keep_factor = true)
    for caller in (GS.Newton(; refinement = GS.Refinement(), common...),
        GS.Newton(; update = GS.BroydenUpdate(2), common...))
        factor = caller.update === nothing ? Float64 : T
        bspline_int = GeometricIntegrator(wave(T), bspline(T); solver = caller,
            linear_solver_method = GS.SVDFactorization(factor))
        symbolic_int = GeometricIntegrator(wave(T), families(T).symbolic;
            solver = GS.Newton(
                GS.SVDFactorization(), caller.globalization, caller.jacobian,
                caller.refinement, caller.regularization, caller.reuse, caller.best,
                caller.keep_factor, caller.update))
        @test solver(bspline_int).method.linsolve isa GS.SVDFactorization{factor}
        @test solver(symbolic_int).method.linsolve.rtol == sqrt(eps(T))
        for int in (bspline_int, symbolic_int), field in fieldnames(typeof(caller))

            field === :linsolve && continue
            @test same(getfield(solver(int).method, field), getfield(caller, field))
        end
    end
end

@testset "a linear_solver_method that is no linear method of GeometricSolvers" begin
    pattern = r"^ArgumentError: linear_solver_method = lu is no linear method of GeometricSolvers; a GeometricSolvers\.Newton takes its linear solve as linsolve"
    for method in (bspline(Float64), BoxScheme())
        @test_throws pattern GeometricIntegrator(wave(Float64), method;
            linear_solver_method = :lu)
        @test_throws pattern GeometricIntegrator(wave(Float64), method;
            solver = GS.Newton(), linear_solver_method = :lu)
    end
end

@testset "a problem that a family has no cache for, $family" for family in (
    :bspline, :box, :symbolic, :network, :fixed)
    # the refusal of the ecosystem's solver, on the default and on a caller's Newton
    ode = GeometricEquations.ODEProblem((v, t, x, params) -> (v .= x),
        (0.0, 1.0), 0.1, [1.0])
    method = families(Float64)[family]
    pattern = Regex("^ArgumentError: $(nameof(typeof(method))) does not support problems of type ODE\\.\$")
    @test_throws pattern GeometricIntegrator(ode, method)
    @test_throws pattern GeometricIntegrator(ode, method; solver = GS.Newton(),
        linear_solver_method = GS.SVDFactorization())
end

@testset "a BigFloat step on the default" begin
    T = BigFloat
    problem = Wave.problem(T = T, timespan = (zero(T), T(0.05)), timestep = T(0.05),
        xstep = T(0.25))
    method = SpaceTimeGalerkin(
        TensorBSplineAnsatz(degree = 2, ncells = (2, 4), xspan = (zero(T), one(T)), n = 3,
            x_boundary = Dirichlet()),
        CoefficientRestriction())
    @test integrate(problem, method).stats.converged == [true]
end

@testset "linear_solver_method with a GeometricSolvers method other than Newton" begin
    pattern = r"^ArgumentError: linear_solver_method is a SimpleSolvers option, removed in GeometricIntegratorsBase 0\.8"
    @test_throws pattern GeometricIntegrator(wave(Float64), bspline(Float64);
        solver = GS.Picard(), linear_solver_method = GS.LUFactorization())
end

@testset "the direct linear solve, $T" for T in (Float32, Float64)
    int = GeometricIntegrator(
        wave(T; steps = 1), bspline(T; linear_solver = true); solver = GS.Newton())
    @test solver(int).options isa GS.Options{T}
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
