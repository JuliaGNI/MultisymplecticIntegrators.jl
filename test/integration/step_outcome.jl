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

# A co-moving spline slab, a method outside the round-off family.
function comoving_slab(::Type{T}) where {T}
    return SpaceTimeGalerkin(
        CoMovingSplineAnsatz(degree = 2, ncells = (1, 8), xspan = (zero(T), one(T))),
        CoefficientRestriction())
end

# The travelling wave `sin(x − ct)` of K99 in `KNOWN_ISSUES.md`, of `test/ansatz/symbolic.jl`, on
# `x ∈ (0, 2π)` over five slabs of `4π`.
function travelling_problem(::Type{T}) where {T}
    c = T(1) / 2
    span = (zero(T), T(2) * T(π))
    field(t, x, params) = sin(x - c * t)
    velocity(t, x, params) = -c * cos(x - c * t)
    slope(t, x, params) = cos(x - c * t)
    timespan = (zero(T), T(20) * T(π))
    params = (c = c,)
    solutions = (u = field_exact(field, 1), v = field_exact(velocity, 1),
        w = field_exact(slope, 1))
    return LagrangianPDEProblem(Wave.density(; params = params);
        D = 1,
        ics_function = (x, p) -> field_initial_data(solutions, x, p, 1, timespan[1]),
        bcs_function = (t, p) -> field_side_data(solutions, t, p, 1, span),
        solutions = solutions,
        timespan = timespan, timestep = T(4) * T(π), xspan = span, xstep = T(π) / 10,
        params = params)
end

# The ansatz `p₁ sin(p₂x − p₃t̂)` of the same case, whose exact parameters are `[1, 1, 2π]`.
function travelling_ansatz(::Type{T}; start = T[1, 1, 2π]) where {T}
    @variables t x p[1:3]
    return SymbolicAnsatz(p[1] * sin(p[2] * x - p[3] * t), t, x, p;
        xspan = (zero(T), T(2) * T(π)), start = start)
end

@testset "A step returns its status to the run, $T" for T in (Float64, Float32)
    problem, method = sine_gordon_slab(T)

    # At the slab's default options, `f_reltol = 0` and the round-off bound of each step, each step
    # ends at `SUCCESS` near the round-off of the slab, and the package's rule accepts it, in either
    # element type: the run ends at `Success` and warns of nothing under `:error`. The box scheme's
    # run below does the same.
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
        # a cap of zero iterations leaves each step at its guess, whose residual lies far above
        # the round-off bound in either element type; one iteration would reach the bound in
        # `Float32`
        options = (min_iterations = 0, max_iterations = 0)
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

# Each round-off family solves at GeometricIntegratorsBase's `f_abstol = 8 eps(T)` and
# `f_reltol = 0` by default, and its steps converge at their round-off bound; every other
# space-time method keeps `f_abstol = 8 eps(T)` beside `f_reltol = √eps(T)`, with no bound.
@testset "each family's default options, $T" for T in (Float64, Float32)
    @variables t x p[1:3]
    problem, slab = sine_gordon_slab(T)
    tbs = ansatz(slab)
    symbolic = SymbolicAnsatz(p[1] * sin(p[2] * x - p[3] * t), t, x, p;
        xspan = (zero(T), one(T)), start = T[1, 1, 2π])
    # the direct solve takes a linear density
    wave = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
        xstep = T(0.05))
    options(method, on = problem) = solver(GeometricIntegrator(on, method)).options
    @testset "$name" for (name, method, on) in (
        ("tensor B-spline slab", slab, problem),
        ("symbolic slab", SpaceTimeGalerkin(symbolic, WeakInitialAndBoundaryConditions()),
        problem),
        ("box scheme", BoxScheme(), problem),
        ("direct solve", SpaceTimeGalerkin(tbs; linear_solver = true), wave))
        @test M.has_roundoff_bound(method)
        o = options(method, on)
        @test o isa GeometricSolvers.Options{T}
        @test o.f_abstol == 8 * eps(T)
        @test o.f_reltol == 0
        @test o.min_iterations == 1
        # the bound belongs to the default tolerances: a tolerance that the caller names other
        # than the default, of either key, turns it off, and the default value named keeps it
        bounded(; kw...) = M.roundoff_bounded(GeometricIntegrator(on, method; kw...))
        @test bounded()
        @test !bounded(f_abstol = 16 * eps(T))
        @test !bounded(f_abstol = zero(T))
        @test !bounded(f_reltol = T(1e-6))
        @test bounded(f_abstol = 8 * eps(T), f_reltol = zero(T))
    end
    @testset "the fixed-boundary network" begin
        fb_problem, fb = fixed_boundary_slab(T)
        @test M.has_roundoff_bound(fb)
        bounded(; kw...) = M.roundoff_bounded(GeometricIntegrator(fb_problem, fb; kw...))
        # its defaults hand `f_reltol` on as `nothing` outside `Float32`, resolved to the measured
        # value; a caller's `f_reltol` of another value turns the bound off
        @test M.default_tolerances(fb, fb_problem) ==
              (zero(T), T === Float32 ? zero(T) : M.fixed_boundary_f_reltol(T))
        @test bounded()
        @test !bounded(f_reltol = T(1e-3))
        @test !bounded(f_abstol = T(1e-5))
        # at an element type the family has not measured the default is `nothing`, which no
        # tolerance equals
        @test M.measured_f_reltol(BigFloat) === nothing
    end
    @testset "a method outside the families" begin
        method = comoving_slab(T)
        @test !M.has_roundoff_bound(method)
        o = options(method)
        @test o isa GeometricSolvers.Options{T}
        @test o.f_abstol == 8 * eps(T)
        @test o.f_reltol == sqrt(eps(T))
        @test o.min_iterations == 1
    end
end

# The round-off bound scales with the residual's terms, so a default run converges where the data
# are scaled and where the box scheme's mesh is refined, where a tolerance that is a fixed multiple
# of `eps(T)` fails at `s = 130` and at `xstep = 0.0025`. A step of a family without a bound records
# zero.
@testset "the round-off bound follows the scale and the mesh, $T" for T in (Float64, Float32)
    function wave(s; span, xstep)
        params = merge(Wave.default_parameters(), (A1 = 0.8 * s, B1 = 0.8 * s))
        return Wave.problem(T = T, params = params, timespan = (zero(T), T(span)),
            timestep = T(0.05), xspan = (zero(T), one(T)), xstep = T(xstep))
    end
    tbs = TensorBSplineAnsatz(degree = 2, ncells = (2, 4), xspan = (zero(T), one(T)), n = 3)
    runs = Any[]
    for s in (1, 130), direct in (false, true)

        push!(runs,
            ("slab, direct = $direct, s = $s", wave(s; span = 0.15, xstep = 0.25),
                SpaceTimeGalerkin(tbs, CoefficientRestriction(); linear_solver = direct), s))
    end
    for s in (1, 130)
        push!(runs, (
            "box scheme, s = $s", wave(s; span = 0.2, xstep = 0.05), BoxScheme(), s))
    end
    push!(runs, ("box scheme, xstep = 0.0025", wave(1; span = 0.2, xstep = 0.0025),
        BoxScheme(), 1))
    bounds = Dict{Tuple{String, Int}, Vector{T}}()
    @testset "$name" for (name, problem, method, s) in runs
        result = @test_logs integrate(problem, method; on_failure = :error)
        @test result.solution.retcode == ReturnCode.Success
        @test all(result.stats.converged)
        @test all(>(0), result.stats.bounds)
        @test all(result.stats.residuals .≤ result.stats.bounds)
        startswith(name, "box scheme, s") && (bounds[("box", s)] = result.stats.bounds)
        startswith(name, "slab, direct = true") &&
            (bounds[("direct", s)] = result.stats.bounds)
    end
    # the bound of the linear Wave problem scales with its data: 130 times, to within the
    # round-off of the bound itself
    @testset "$family" for family in ("box", "direct")
        @test isapprox(bounds[(family, 130)], 130 .* bounds[(family, 1)]; rtol = 1e-2)
    end
    @testset "a family without a bound" begin
        problem = wave(1; span = 0.05, xstep = 0.05)
        int = GeometricIntegrator(problem, comoving_slab(T))
        x = copy(M.nlsolution(int))
        @test last(M.step_residual_and_bound(x, nothing, parameters(problem), int)) ===
              zero(T)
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
        @test o.f_abstol === zero(T)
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

@testset "a step at SINGULAR ends the run before its record" for T in (Float64, Float32)
    # The travelling wave of K99 in `KNOWN_ISSUES.md` from the zero-amplitude start `[0, 1, 2π]`,
    # at which the Jacobian columns of `p₂` and `p₃` are exactly zero, with a caller's
    # `GeometricSolvers.Newton()`, whose LU factorisation fails at the first step: the run ends
    # there under `:warn`, and GeometricIntegratorsBase throws under `:error`; neither stores a
    # trace or a record.
    problem = travelling_problem(T)
    method = SpaceTimeGalerkin(travelling_ansatz(T; start = T[0, 1, 2π]),
        WeakInitialAndBoundaryConditions())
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
