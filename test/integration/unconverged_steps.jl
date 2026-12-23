# The keyword `on_failure` of the runs with their own step loop: the variational functional tensor
# train (V-FTT) and the zoom ansatz, the KvH ansatz, the Low coupling and the generating-function
# couplings. A step that does not converge warns under `:warn` and throws under `:error`, as a step
# of the slab integrator does. Each expected list of failed steps comes from the records of the
# result, or from a step, a solve or a tolerance that the test sets to fail, never from the log.
using Base.CoreLogging: Warn, with_logger
using GeometricSolvers: GeometricSolvers
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet
using Test

const M = MultisymplecticIntegrators
const VP = NonlinearVlasovPoisson

report(n, detail) = "The nonlinear solve did not converge at timestep n=$n: $detail"

# The result of `run()` and the records that it logs.
function logged(run)
    logger = TestLogger()
    result = with_logger(run, logger)
    return result, logger.logs
end

# The exception that `run()` throws, or `nothing`, and the records that it logs before.
function thrown(run)
    logger = TestLogger()
    exception = try
        with_logger(run, logger)
        nothing
    catch e
        e
    end
    return exception, logger.logs
end

# In the helpers below, `call(kwargs)` is a run with the keywords `kwargs`, a `NamedTuple`.

# The run fails in the steps `steps(result)`, and the report of step `n` ends with
# `detail(result, n)`.
function test_failing_run(call, steps, detail)
    result, logs = logged(() -> call((;)))
    failed = steps(result)
    @test !isempty(failed)
    @test result.converged === false
    @test all(log -> log.level == Warn, logs)
    @test [log.message for log in logs] == [report(n, detail(result, n)) for n in failed]
    exception, logs = thrown(() -> call((; on_failure = :error)))
    @test exception isa ErrorException
    @test exception.msg == report(first(failed), detail(result, first(failed)))
    @test isempty(logs)
end

# The run converges in every step: it reports nothing, and refuses a value that is neither `:warn`
# nor `:error`.
function test_converging_run(call)
    for on_failure in (:warn, :error)
        result, logs = logged(() -> call((; on_failure)))
        @test result.converged === true
        @test isempty(logs)
    end
    for value in (:ignore, "warn", missing, nothing)
        message = "on_failure must be :warn or :error, got $(repr(value))"
        @test_throws ArgumentError(message) call((; on_failure = value))
    end
end

# The run on a span of half a step throws the `ArgumentError` of the span.
function test_no_step(call)
    for on_failure in (:warn, :error)
        @test_throws r"^ArgumentError: .*(holds no step of|yield fewer than 1 step)" call(
            (; on_failure))
    end
end

function vftt_problem(::Type{T}, h, β, n) where {T}
    return SeparableLagrangianPDEProblem(; xspan = ((zero(T), one(T)), (zero(T), one(T))),
        timespan = (zero(T), T(n * h)), timestep = T(h), c = 0.5, m = 0.5, β)
end
function vftt_ansatz(; kwargs...)
    return VariationalFTTAnsatz([0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15],
        [0, 0.70, 0.15, 0, 0, 0, -0.70, -0.15, 0, 0]; kwargs...)
end
const VFTT = vftt_ansatz(; nq = 48, inertia = 0)

function zoom_problem(::Type{T}, h, n) where {T}
    return SeparableLagrangianPDEProblem(; xspan = ((zero(T), T(2π)),),
        timespan = (zero(T), T(n * h)), timestep = T(h), c = 1, m = sqrt(0.15), β = 0.75,
        x_boundary = Dirichlet())
end
const ZOOM = ZoomComposedAnsatz([2.4, 1.8, 0.3, 0.1, -0.2, 0.0, 0.05, 0.0],
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; nq = 32, width = 0.9)

function landau(::Type{T}, h, n; alpha = 0.5) where {T}
    return VP.landau_damping(; T, k = T(0.5), alpha = T(alpha), vmax = T(6),
        timespan = (zero(T), T(n * h)), timestep = T(h))
end

# The steps of a V-FTT or zoom result whose residual misses its stop, and the end of their report.
missed(r) = findall(.!(r.residual .≤ 8 * eps(eltype(r.residual)) .+ r.bound))
detail_vftt(r, n) = "residual $(r.residual[n]), with a round-off bound of $(r.bound[n])."

# The step of `vftt_run` whose call `k` reports a failure and returns the values of `vftt_step!`.
function fail_at(k)
    calls = Ref(0)
    return function (stepper, q, p, guess)
        q1, p1, residual, success, bound = M.vftt_step!(stepper, q, p, guess)
        calls[] += 1
        return q1, p1, residual, success && calls[] != k, bound
    end
end

no_step(args...) = error("a step ran")

@testset "V-FTT, $T" for T in (Float64, Float32)
    test_failing_run(missed, detail_vftt) do kwargs
        integrate(vftt_problem(T, 0.5, -50, 5), vftt_ansatz(; nq = 16); kwargs...)
    end
    # the first steps of this run converge
    test_failing_run(missed, detail_vftt) do kwargs
        integrate(vftt_problem(T, 0.2, 1, 6), VFTT; kwargs...)
    end
    test_converging_run(kwargs -> integrate(
        vftt_problem(T, 0.015, 1, 3), VFTT; kwargs...))
    test_no_step(kwargs -> integrate(vftt_problem(T, 0.015, 1, 0.5), VFTT; kwargs...))
    @test_throws r"^ArgumentError: on_failure must be :warn or :error, got " M.vftt_run(
        no_step, vftt_problem(T, 0.015, 1, 3), VFTT; on_failure = :ignore)

    # A state and a residual of NaN in step 2: the run goes on, and each later step reports.
    function nan_run(; kwargs...)
        calls = Ref(0)
        function step!(args...)
            q1, p1, residual, success, bound = M.vftt_step!(args...)
            (calls[] += 1) == 2 || return q1, p1, residual, success, bound
            return fill(T(NaN), length(q1)), p1, T(NaN), false, bound
        end
        return M.vftt_run(step!, vftt_problem(T, 0.015, 1, 4), VFTT; kwargs...)
    end
    result, logs = logged(nan_run)
    @test result.converged === false
    @test isfinite(result.residual[1]) && all(isnan, result.residual[2:4])
    @test [log.message for log in logs] == [report(n, detail_vftt(result, n)) for n in 2:4]
    exception, _ = thrown(() -> nan_run(; on_failure = :error))
    @test exception isa ErrorException
    @test startswith(exception.msg, report(2, "residual NaN"))
end

@testset "zoom, $T" for T in (Float64, Float32)
    test_failing_run(missed, detail_vftt) do kwargs
        integrate(zoom_problem(T, 0.5, 5), ZOOM; kwargs...)
    end
    # step 2 of 5 fails, and the last step converges
    test_failing_run(r -> [2], detail_vftt) do kwargs
        M.vftt_run(fail_at(2), zoom_problem(T, 0.04, 5), ZOOM; kwargs...)
    end
    test_converging_run(kwargs -> integrate(zoom_problem(T, 0.04, 3), ZOOM; kwargs...))
    test_no_step(kwargs -> integrate(zoom_problem(T, 0.04, 0.5), ZOOM; kwargs...))
end

@testset "KvH, $T" for T in (Float64, Float32)
    ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
    detail(r, n) = "residual $(r.residual[n])."
    # Newton's method does not cope with a step of 20: it fails in some of the ten steps, and
    # round-off decides in which. The result holds no bound, so `kvh_step` gives the bound of step
    # `n` from the state that the run over `n - 1` steps ends in.
    large(n) = landau(T, 20, n)
    fine = RationalChebyshevKvHAnsatz(; Nx = 8, Nv = 16, Lv = T(2), Vc = T(7))
    runs, _ = logged(() -> [integrate(large(n), fine) for n in 1:10])
    basis = M.kvh_basis(large(1), fine)
    states = [[M.kvh_initial_state(basis, large(1))]; [r.state for r in runs[1:9]]]
    bound = [last(M.kvh_step(basis, z, T(20 * (n - 1)))) for (n, z) in enumerate(states)]
    failed(r) = missed((; r.residual, bound))
    test_failing_run(kwargs -> integrate(large(10), fine; kwargs...), failed, detail)
    @test [r.converged for r in runs] == [all(>(n), failed(runs[10])) for n in 1:10]
    # the loop for a step other than `kvh_step`, whose second call reports a failure
    problem = landau(T, 0.05, 4; alpha = 0.05)
    test_failing_run(r -> [2], detail) do kwargs
        calls = Ref(0)
        step = function (basis, z, t)
            z1, residual, success, _ = M.kvh_step(basis, z, t)
            calls[] += 1
            return z1, residual, success && calls[] != 2
        end
        M._integrate_kvh(problem, ansatz; step, kwargs...)
    end
    test_converging_run(kwargs -> integrate(problem, ansatz; kwargs...))
    test_no_step(kwargs -> integrate(landau(T, 0.1, 0.5), ansatz; kwargs...))
    @test_throws r"^ArgumentError: on_failure must be :warn or :error, got " M._integrate_kvh(
        problem, ansatz; step = no_step, on_failure = :ignore)
end

# The problem over `n` steps of `h` and the ansatz of the Low coupling in `d` dimensions.
function low_case(::Type{T}, d, h, n) where {T}
    time = (; timespan = (zero(T), T(n * h)), timestep = T(h))
    if d == 1
        problem = landau(T, h, n)
        return problem,
        LowFlowMapAnsatz(; degree = 3, ncells = 8, xspan = xspan(problem),
            vspan = vspan(problem), nparticles = (12, 16))
    elseif d == 2
        problem = VP.landau_damping_2d(; T, time...)
        return problem,
        LowFlowMap2DAnsatz(; degree = (2, 2), ncells = (6, 6), xspan = xspan(problem),
            vspan = vspan(problem), nparticles = (2, 2, 2, 2))
    end
    problem = VP.landau_damping_3d(; T, time...)
    return problem,
    LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4), xspan = xspan(problem),
        vspan = vspan(problem), nparticles = (2, 2, 2, 4))
end

# The least allocation of `run(args...)` over `n` warm readings.
function min_allocated(n::Int, run::F, args...) where {F}
    run(args...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated run(args...))
    end
    return bytes
end

@testset "Low, $(d)D, $T" for d in 1:3, T in (Float64, Float32)

    problem, ansatz = low_case(T, d, 0.1, 3)
    @testset "$scheme, anderson = $anderson" for scheme in (
            :midpoint, :energy_conserving, :gauss4),
        anderson in (0, 2)

        # one iteration cannot reach this tolerance, so every step fails
        method = SpaceTimeGalerkin(ansatz,
            LowVariationalCoupling(; scheme, anderson, tol = 1e-15, max_iterations = 1))
        test_failing_run(r -> 1:3, (r, n) -> "stopped after 1 iterations.") do kwargs
            integrate(problem, method; kwargs...)
        end
    end
    method = SpaceTimeGalerkin(ansatz)
    test_converging_run(kwargs -> integrate(problem, method; kwargs...))
    test_no_step(kwargs -> integrate(first(low_case(T, d, 0.1, 0.5)), method; kwargs...))

    if d == 1
        # the default coupling at a step that is too large, which reaches its cap of 40
        test_failing_run(r -> 1:4, (r, n) -> "stopped after 40 iterations.") do kwargs
            integrate(landau(T, 2, 4), method; kwargs...)
        end
        # A converged step after a failed one: the only iteration of a step changes the
        # displacements by at most 0.25, 0.03, 0.13 and 0.06 in the four steps.
        capped = LowVariationalCoupling(; anderson = 0, tol = 0.08, max_iterations = 1)
        mixed = SpaceTimeGalerkin(ansatz, capped)
        test_failing_run(r -> [1, 3], (r, n) -> "stopped after 1 iterations.") do kwargs
            integrate(landau(T, 1, 4), mixed; kwargs...)
        end
    end

    # A step that converges builds no text: eight more steps allocate nothing. The bound is skipped
    # where a run forces `--check-bounds=yes`.
    @testset "allocations, $scheme" for scheme in (:midpoint, :energy_conserving, :gauss4)
        quiet = SpaceTimeGalerkin(
            ansatz, LowVariationalCoupling(; scheme, diagnostics_every = 0))
        short, long = first(low_case(T, d, 0.1, 2)), first(low_case(T, d, 0.1, 10))
        @test integrate(long, quiet).converged
        bytes_short = min_allocated(5, integrate, short, quiet)
        bytes_long = min_allocated(5, integrate, long, quiet)
        @test bytes_short > 0
        if Base.JLOptions().check_bounds != 1
            @test abs(bytes_long - bytes_short) ≤ 64
        end
    end
end

# A field solve that solves with GeometricSolvers and reports the code `codes[n]` at its call `n`.
function solve_with_codes(codes)
    calls = Ref(0)
    return function (residual, guess, method, cache; options)
        θ, status = GeometricSolvers.solve(residual, guess, method, cache; options)
        return θ, (; iterations = status.iterations, code = codes[calls[] += 1])
    end
end

@testset "generating function, $T" for T in (Float64, Float32)
    ansatz = GeneratingFunctionVlasovAnsatz(;
        sampler = HaltonSampler(npairs = 200, sigma = 1.6))
    detail = Regex("^field residual (\\S+) after (\\d+) iterations with status (\\w+); " *
                   "(\\d+) of (\\d+) particle solves miss their stop\\.\$")
    # The parts of the report of each step in `steps`, whose field residual the result holds.
    function reports(result, logs, steps)
        @test result.converged === (isempty(steps))
        @test length(logs) == length(steps)
        return map(steps, logs) do n, log
            @test log.level == Warn
            @test startswith(log.message, report(n, ""))
            parts = match(detail, chopprefix(log.message, report(n, "")))
            @test parts !== nothing
            @test parts[1] == string(result.gauss_residual[n + 1])
            @test parts[5] == string(length(result.weights))
            return (iterations = parse(Int, parts[2]), code = parts[3],
                particles = parse(Int, parts[4]))
        end
    end

    @testset "$(nameof(typeof(c))), h = $h" for (c, h) in (
        (PoincareGeneratingVlasov(), 4), (PoincareGeneratingVlasov(order = 4), 2),
        (ComposedFlowMapVlasov(), 8), (Type2GeneratingVlasov(), 2))
        call(; kwargs...) = integrate(landau(T, h, 4), SpaceTimeGalerkin(ansatz, c); kwargs...)
        result, logs = logged(call)
        parts = reports(result, logs, 1:4)
        @test maximum(p -> p.iterations, parts) == result.max_iterations
        exception, before = thrown(() -> call(; on_failure = :error))
        @test exception isa ErrorException
        @test exception.msg == first(logs).message
        @test isempty(before)
    end

    problem = landau(T, 0.1, 3)
    c = PoincareGeneratingVlasov()
    iterations = M._PARTICLE_ITERATIONS
    test_converging_run(kwargs -> integrate(
        problem, SpaceTimeGalerkin(ansatz, c); kwargs...))
    test_no_step(kwargs -> integrate(
        landau(T, 0.1, 0.5), SpaceTimeGalerkin(ansatz, c); kwargs...))
    @test_throws r"^ArgumentError: on_failure must be :warn or :error, got " M._integrate_genfun(
        problem, ansatz, c, iterations, no_step; on_failure = :ignore)

    # the field solve alone fails, in step 1
    (; SUCCESS, STALLED) = (; GeometricSolvers.SUCCESS, GeometricSolvers.STALLED)
    result, logs = logged(() -> M._integrate_genfun(
        problem, ansatz, c, iterations, solve_with_codes([STALLED, SUCCESS, SUCCESS])))
    parts = only(reports(result, logs, 1:1))
    @test (parts.code, parts.particles) == ("STALLED", 0)
    # the particle solves alone fail: one iteration is too few for some of them, and with no
    # iteration each of them misses its stop
    for cap in (1, 0)
        result, logs = logged(() -> M._integrate_genfun(
            problem, ansatz, c, cap, solve_with_codes(fill(SUCCESS, 3))))
        parts = reports(result, logs, 1:3)
        least = cap == 0 ? length(result.weights) : 1
        @test all(p -> p.code == "SUCCESS" && p.particles ≥ least, parts)
    end

    # a state that is not finite is refused, with no report of its step
    function nan_solve(residual, guess, method, cache; options)
        θ, status = GeometricSolvers.solve(residual, guess, method, cache; options)
        return fill(T(NaN), length(θ)), (; iterations = status.iterations, code = STALLED)
    end
    for on_failure in (:warn, :error)
        exception, logs = thrown(() -> M._integrate_genfun(
            problem, ansatz, ComposedFlowMapVlasov(), iterations, nan_solve; on_failure))
        @test exception isa ArgumentError
        @test startswith(exception.msg, "step 1 of timestep $(T(0.1)) leaves a non-finite state")
        @test isempty(logs)
    end

    # the method of the 2D2V and 3D3V problems, on a field solve that is capped at one step
    plane = VP.landau_damping_2d(; T, timespan = (zero(T), T(0.3)), timestep = T(0.1))
    capped = SpaceTimeGalerkin(
        ansatz, PoincareGeneratingVlasov(; max_iterations = 1, tol = 1e-15))
    result, logs = logged(() -> integrate(plane, capped))
    parts = reports(result, logs, 1:3)
    @test all(p -> p.iterations == 1 && p.code != "SUCCESS", parts)
    exception, before = thrown(() -> integrate(plane, capped; on_failure = :error))
    @test exception isa ErrorException
    @test exception.msg == first(logs).message
    @test isempty(before)
    @test_throws r"^ArgumentError: on_failure must be :warn or :error, got " integrate(
        plane, capped; on_failure = missing)
end

# A coupling that the ansatz does not take is refused by its name, with the keyword as without.
@testset "The refusals take the keyword" begin
    @testset "$(nameof(typeof(ansatz)))" for (problem, ansatz) in (
        low_case(Float64, d, 0.1, 1) for d in 1:3)
        method = SpaceTimeGalerkin(ansatz, CoefficientRestriction())
        message = "CoefficientRestriction cannot pair with a $(nameof(typeof(ansatz))); " *
                  "use LowVariationalCoupling()"
        @test_throws ArgumentError(message) integrate(problem, method)
        @test_throws ArgumentError(message) integrate(problem, method; on_failure = :error)
    end
    method = SpaceTimeGalerkin(
        GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 10)),
        CoefficientRestriction())
    message = "CoefficientRestriction cannot pair with a GeneratingFunctionVlasovAnsatz; use " *
              "ComposedFlowMapVlasov(), PoincareGeneratingVlasov() or Type2GeneratingVlasov()"
    problem = landau(Float64, 0.1, 1)
    @test_throws ArgumentError(message) integrate(problem, method)
    @test_throws ArgumentError(message) integrate(problem, method; on_failure = :error)
end
