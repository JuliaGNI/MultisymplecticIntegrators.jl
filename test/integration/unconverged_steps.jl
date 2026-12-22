# The keyword `on_failure` of the runs with their own step loop: the variational functional tensor
# train (V-FTT) and the zoom ansatz, the KvH ansatz, the Low coupling and the generating-function
# couplings. A step that does not converge warns under `:warn` and throws under `:error`, as a step
# of the slab integrator does. Each expected list of failed steps comes from the records of the
# result, or from a step or a solve that the test sets to fail, never from the log.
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
    # The result holds no bound. The converged steps of this run end below 1e-5 and the others
    # above 1e-2.
    test_failing_run(r -> findall(.!(r.residual .≤ 1.0f-2)), detail) do kwargs
        integrate(landau(T, 5, 4), ansatz; kwargs...)
    end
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
