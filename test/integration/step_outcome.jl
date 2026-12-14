using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using GeometricSolvers: GeometricSolvers
using MultisymplecticIntegrators
using Symbolics
using Test

import GeometricIntegratorsBase: cache, solutionstep, solver

const M = MultisymplecticIntegrators
const ReturnCode = GeometricSolutions.ReturnCode

# The sine-Gordon slab of testset R1a of `test/integration/integrator_shell.jl`, over 3 steps.
function sine_gordon_slab(::Type{T}) where {T}
    problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
        xstep = T(0.05))
    method = SpaceTimeGalerkin(TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
        xspan = (zero(T), one(T)), n = 3))
    return problem, method
end

# A fixed-boundary network on a short wave, on the coarse rule of the family's tests.
function fixed_boundary_slab(::Type{T}; steps = 2) where {T}
    problem = Wave.problem(
        T = T, timespan = (zero(T), T(0.05) * steps), timestep = T(0.05),
        xstep = T(0.05), xspan = (zero(T), one(T)))
    ansatz = FixedBoundaryNetwork(Sx = 8, St = 10, xspan = (zero(T), one(T)), ncells = 3,
        nq = (6, 4), D = 1)
    return problem, SpaceTimeGalerkin(ansatz, FixedBoundary())
end

@testset "A step returns its status to the run, $T" for T in (Float64, Float32)
    problem, method = sine_gordon_slab(T)

    # At the slab's default options, `f_abstol = 1000 eps(T)` and `f_reltol = 0`, each step ends at
    # `SUCCESS` near the round-off of the slab, and the package's rule accepts it, in either element
    # type: the run ends at `Success` and warns of nothing under `:error`. The box scheme's run
    # below does the same at its default `f_abstol = 3000 eps(T)`.
    @testset "a converging slab run" begin
        result = @test_logs integrate(problem, method; on_failure = :error)
        @test result.solution.retcode == ReturnCode.Success
        @test result.stats.converged == [true, true, true]
        @test result.solution.stats.naccept == 3
        @test result.solution.stats.nnonliniter == sum(result.stats.iterations)
        @test length(result.traces) == 3
        @test eltype(result.solution.u[3]) === T
        # one step on its own returns the status of its solve, in the element type of the problem
        int = GeometricIntegrator(problem, method)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        status = integrate!(solstep, int)
        @test status isa GeometricSolvers.SolverStatus{T}
        @test status.code == GeometricSolvers.SUCCESS
        @test status.fnorm == last(cache(int).residuals)
        @test only(cache(int).converged)
    end

    @testset "a converging box scheme run" begin
        box = SineGordon.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
            xstep = T(0.05))
        result = @test_logs integrate(box, BoxScheme(); on_failure = :error)
        @test result.solution.retcode == ReturnCode.Success
        @test result.stats.converged == [true, true, true]
        @test result.solution.stats.naccept == 3
        @test result.solution.stats.nnonliniter == sum(result.stats.iterations)
        @test length(result.traces) == 3
        int = GeometricIntegrator(box, BoxScheme())
        solution = GeometricSolution(box)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        @test integrate!(solstep, int) isa GeometricSolvers.SolverStatus{T}
        # a level that holds a NaN ends the step at `NONFINITE`, which records nothing
        int = GeometricIntegrator(box, BoxScheme())
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        fill!(current(solstep).u, T(NaN))
        status = integrate!(solstep, int)
        @test status.code == GeometricSolvers.NONFINITE
        @test isempty(cache(int).converged)
    end

    @testset "a capped run" begin
        options = (max_iterations = 1, f_reltol = 100 * eps(T))
        warned = @test_logs (:warn,) (:warn,) (:warn,) (:warn,) (:warn,) match_mode=:any integrate(
            problem, method; on_failure = :warn, options...)
        @test warned.solution.retcode ∉ (ReturnCode.Success, ReturnCode.Default)
        @test warned.solution.retcode == ReturnCode.MaxIters
        @test warned.solution.stats.naccept == 3
        @test warned.solution.stats.nmaxiters == 3
        # GeometricIntegratorsBase throws first, with its own message, at the first capped step
        @test_throws ErrorException integrate(problem, method; on_failure = :error, options...)
        @test_throws r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned MAXITERS" integrate(
            problem, method; on_failure = :error, options...)
    end
end

# Each round-off family solves at `f_abstol = c eps(T)` and `f_reltol = 0` by default, ten times or
# more above the residual floor of its steps that `scripts/tolerance_floors.jl` measures; every
# other space-time method keeps `f_abstol = 8 eps(T)` beside `f_reltol = √eps(T)`.
@testset "each family's default options, $T" for T in (Float64, Float32)
    @variables t x p[1:3]
    problem, slab = sine_gordon_slab(T)
    tbs = ansatz(slab)
    symbolic = SymbolicAnsatz(p[1] * sin(p[2] * x - p[3] * t), t, x, p;
        xspan = (zero(T), one(T)), start = T[1, 1, 2π])
    network = NetworkAnsatz(
        S = 10, D = 1, mode = :all, xspan = (zero(T), one(T)), degree = 3,
        ncells = (2, 5))
    # the direct solve takes a linear density
    wave = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
        xstep = T(0.05))
    options(method, on = problem) = solver(GeometricIntegrator(on, method)).options
    @testset "$name" for (name, method, on, c) in (
        ("tensor B-spline slab", slab, problem, 1000),
        ("symbolic slab", SpaceTimeGalerkin(symbolic, WeakInitialAndBoundaryConditions()),
        problem, 600),
        ("box scheme", BoxScheme(), problem, 3000),
        ("direct solve", SpaceTimeGalerkin(tbs; linear_solver = true), wave, 300))
        o = options(method, on)
        @test o isa GeometricSolvers.Options{T}
        @test o.f_abstol == c * eps(T)
        @test o.f_reltol == 0
        @test o.min_iterations == 1
    end
    @testset "a method outside the families" begin
        o = options(SpaceTimeGalerkin(network, WeakInitialAndBoundaryConditions()))
        @test o isa GeometricSolvers.Options{T}
        @test o.f_abstol == 8 * eps(T)
        @test o.f_reltol == sqrt(eps(T))
        @test o.min_iterations == 1
    end
end

# A step ends the run before its record on the two codes on which GeometricIntegratorsBase stops
# under either value of `on_failure`, and on no other code.
@testset "the codes that end a run" begin
    status(code) = GeometricSolvers.SolverStatus{Float64}(
        code, Int32(1), 1.0, NaN, Int32(0),
        false, false)
    @test M.ends_run(status(GeometricSolvers.NONFINITE))
    @test M.ends_run(status(GeometricSolvers.SINGULAR))
    for code in (GeometricSolvers.SUCCESS, GeometricSolvers.MAXITERS,
        GeometricSolvers.STALLED, GeometricSolvers.LINESEARCH_FAILED)
        @test !M.ends_run(status(code))
    end
end

@testset "Levenberg–Marquardt is a GeometricSolvers method, $T" for T in (Float64, Float32)
    @test LevenbergMarquardt() isa GeometricSolvers.NonlinearMethod
    @test !LevenbergMarquardt().variable_projection
    @test LevenbergMarquardt(variable_projection = true).variable_projection
    problem, method = fixed_boundary_slab(T)
    reference = M.lm_method(T)

    @testset "variable_projection = $projection" for projection in (false, true)
        int = GeometricIntegrator(problem, method;
            solver = LevenbergMarquardt(variable_projection = projection))
        s = solver(int)
        @test s isa GeometricSolvers.NonlinearSolver
        # the fields of `lm_method(T)` that the package sets, as GeometricSolvers' `init` holds
        # them in the element type of the problem
        held = s.method
        @test held isa GeometricSolvers.Newton
        @test held.globalization isa GeometricSolvers.LevenbergMarquardt
        for name in fieldnames(typeof(reference.globalization))
            @test getfield(held.globalization, name) ==
                  getfield(reference.globalization, name)
        end
        @test held.linsolve isa GeometricSolvers.SVDFactorization
        @test held.linsolve.rtol == 0
        # the options of the family's solve
        o = s.options
        @test o.x_abstol == 0
        @test o.x_reltol == 0
        @test o.g_tol == 0
        @test o.max_stalls == 1
        @test o.rate_test == false
        @test o.max_iterations == M.LM_MAX_ITERATIONS == 300
        @test o.f_abstol === (T === Float32 ? 8.0f-5 : zero(T))
        @test o.f_reltol === (T === Float32 ? 0.0f0 : fixed_boundary_f_reltol(T))
        @test o.min_iterations == (T === Float32 ? 1 : 0)
        # the problem: the joint system, or the system with the bubble's output weights eliminated
        if projection
            @test s.prob isa GeometricSolvers.BlockEliminated
            @test collect(s.prob.inner) == M.variable_projection_indices(method)
        else
            @test s.prob isa GeometricSolvers.NonlinearProblem
            @test !(s.prob isa GeometricSolvers.BlockEliminated)
        end
    end

    @testset "a caller's options reach the solver" begin
        int = GeometricIntegrator(problem, method; solver = LevenbergMarquardt(),
            max_iterations = 7, f_abstol = T(1e-9), f_reltol = T(1e-3))
        o = solver(int).options
        @test o.max_iterations == 7
        @test o.f_abstol == T(1e-9)
        @test o.f_reltol == T(1e-3)
    end

    @testset "a removed option is refused" begin
        @test_throws r"^ArgumentError: verbosity is a \w+ option, removed in GeometricIntegratorsBase 0\.8" GeometricIntegrator(
            problem, method; solver = LevenbergMarquardt(), verbosity = 0)
    end

    # A negative or NaN tolerance is refused as for every GeometricSolvers method: `f_abstol` by
    # GeometricIntegratorsBase, `f_reltol` by GeometricSolvers' options.
    @testset "a negative or NaN tolerance is refused, $value" for value in (T(-1), T(NaN))
        # both messages print the value as a `Float64`, in either element type
        shown = Float64(value)
        @test_throws Regex("^ArgumentError: f_abstol = $shown is refused: a GeometricSolvers " *
                           "method needs a non-negative number") GeometricIntegrator(
            problem, method; solver = LevenbergMarquardt(), f_abstol = value)
        @test_throws Regex("^ArgumentError: f_reltol must be non-negative, got $shown") GeometricIntegrator(
            problem, method; solver = LevenbergMarquardt(), f_reltol = value)
    end

    @testset "a zero tolerance passes unchanged" begin
        for (fa, fr) in ((zero(T), T(1e-8)), (T(1e-9), zero(T)))
            o = M.lm_options(T; f_abstol = fa, f_reltol = fr)
            @test (o.f_abstol, o.f_reltol) == (fa, fr)
        end
    end

    @testset "a step and a run" begin
        result = integrate(problem, method; solver = LevenbergMarquardt(), max_iterations = 3)
        @test length(result.traces) == 2
        @test result.solution.stats.naccept == 2
        @test result.solution.stats.nnonliniter == sum(result.stats.iterations)
        @test all(≤(3), result.stats.iterations)
    end

    @testset "a guess whose residual is not finite ends the step" begin
        int = GeometricIntegrator(problem, method; solver = LevenbergMarquardt())
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        c = cache(int)
        M.slab_bottom!(c, c.coupling, problem, ansatz(method), current(solstep))
        fill!(nlsolution(int), T(NaN))
        status = GeometricIntegratorsBase.solve_step!(int, current(solstep),
            parameters(solstep))
        @test status isa GeometricSolvers.SolverStatus{T}
        @test status.code == GeometricSolvers.NONFINITE
    end
end

@testset "a run of Levenberg–Marquardt whose guess is not finite ends at that step, $T" for T in (
    Float64, Float32)
    # The guess is finite on the first slab and NaN on the second, as in the testset "a failed
    # nonlinear solve stops the run" of `test/integration/integrator_shell.jl`.
    problem = Wave.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
        xstep = T(0.05))
    guess = FitTo(TargetFunction((t, x, p) -> t > T(0.05) ? T(NaN) :
                                              Wave.solution_u(t, x, p)))
    method = SpaceTimeGalerkin(
        TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (zero(T), one(T)), n = 3);
        initial_guess = guess)
    int = GeometricIntegrator(problem, method; solver = LevenbergMarquardt())
    stopped = @test_logs (:warn,
        r"^Nonlinear solver failed at timestep n=2: GeometricSolvers returned NONFINITE") match_mode=:any integrate(
        int)
    @test stopped.solution.retcode == ReturnCode.Unstable
    @test stopped.solution.stats.nnonfinite == 1
    @test stopped.solution.stats.naccept == 1
    @test length(stopped.traces) == 1
    @test all(isfinite, stopped.solution.u[1])
    @test all(entries -> length(entries) == 1, values(stopped.stats))
    # the step that ends the run records nothing in the cache, whose record `stats` slices
    @test length(cache(int).iterations) == 1
    @test length(cache(int).converged) == 1
end

@testset "a step at SINGULAR ends the run before its record" begin
    # The `:all` network of K99 in `KNOWN_ISSUES.md` with a caller's `GeometricSolvers.Newton()`,
    # whose LU factorisation fails at the first step: the run ends there under `:warn`, and
    # GeometricIntegratorsBase throws under `:error`; neither stores a trace or a record.
    T = Float64
    problem = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05))
    ansatz = NetworkAnsatz(
        S = 10, D = 1, mode = :all, xspan = (zero(T), one(T)), degree = 3,
        ncells = (2, 5))
    method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions();
        initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy()))
    int = GeometricIntegrator(problem, method; solver = GeometricSolvers.Newton())
    stopped = @test_logs (:warn,
        r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned SINGULAR") match_mode=:any integrate(
        int)
    @test stopped.solution.retcode == ReturnCode.InternalLinearSolveFailed
    @test stopped.solution.stats.nsingular == 1
    @test stopped.solution.stats.naccept == 0
    @test isempty(stopped.traces)
    @test all(isempty, values(stopped.stats))
    @test isempty(cache(int).converged)
    thrown = GeometricIntegrator(problem, method; solver = GeometricSolvers.Newton())
    @test_throws r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned SINGULAR" integrate(
        thrown; on_failure = :error)
    @test isempty(cache(thrown).converged)
end

# A time span shorter than one step holds no complete step: `integrate` takes no run and returns the
# initial solution with no trace and no record, under either value of `on_failure`.
@testset "an integration of no complete step, $T" for T in (Float64, Float32)
    problem = Wave.problem(T = T, timespan = (zero(T), T(0.01)), timestep = T(0.1),
        xstep = T(0.05))
    initial = GeometricSolution(problem)
    @test ntime(initial) == 0
    methods = (
        SpaceTimeGalerkin(TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
            xspan = (zero(T), one(T)), n = 3)),
        BoxScheme())
    @testset "$(nameof(typeof(method))), on_failure = $on_failure" for (method, on_failure) in Iterators.product(
        methods, (:warn, :error))
        result = @test_logs integrate(problem, method; on_failure)
        @test ntime(result.solution) == 0
        @test result.solution.u[0] == initial.u[0]
        @test eltype(result.solution.u[0]) === T
        @test result.solution.retcode == ReturnCode.Default
        @test result.solution.stats.naccept == 0
        @test result.solution.stats.nnonliniter == 0
        @test isempty(result.traces)
        int = GeometricIntegrator(problem, method)
        @test eltype(result.traces) === typeof(M.top_trace(cache(int)))
        @test all(isempty, values(result.stats))
    end
end
