"""
    top_trace(cache)

The top trace `(u, v, w)` of the last step, at the nodes of the space quadrature. On a slab whose
ansatz has no method of its own, the entries of the coupling's [`coupling_trace`](@ref) follow.

A method whose cache keeps no trace returns `nothing`, which is the default. A method that keeps one
extends this function, and the trace is stored beside the solution by [`integrate`](@ref).
"""
top_trace(::Any) = nothing

"""
    solve_stats(cache)

The records of the nonlinear solves of the steps taken since the last `reset!` of the cache, as the
named tuple `(; iterations, residuals, initial_residuals, bounds, converged)`, one entry per step.

[`integrate`](@ref) reads it after every step. A method whose cache keeps no record returns
`nothing`, which is the default. A method that keeps one extends this function for its cache.
"""
solve_stats(::Any) = nothing

# The two values of the keyword `on_failure` of `integrate`. The test is `===`, because `in` gives
# `missing` for the value `missing`.
function check_on_failure(on_failure)
    on_failure === :warn || on_failure === :error ||
        throw(ArgumentError("on_failure must be :warn or :error, got $(repr(on_failure))"))
    return nothing
end

# The report of step `n`, whose nonlinear solve did not converge: a warning under
# `on_failure = :warn` and an `ErrorException` under `:error`, both with one text that ends with
# `detail`. The callback of `integrate` and the step loops of the V-FTT, zoom, KvH, Low and
# generating-function runs call it, and build `detail` for a failed step alone, because the text
# allocates.
@noinline function report_unconverged(on_failure::Symbol, n::Integer, detail::String)
    message = "The nonlinear solve did not converge at timestep n=$n: $detail"
    on_failure === :error && error(message)
    @warn message
    return nothing
end

"""
    integrate(problem::LagrangianPDEProblem, method::SpaceTimeMethod; on_failure = :warn, kwargs...)
    integrate(problem::MultisymplecticPDEProblem, method::SpaceTimeMethod; on_failure = :warn, kwargs...)
    integrate(problem::ScalarLawProblem, method::SpaceTimeMethod; on_failure = :warn, kwargs...)
    integrate(integrator::GeometricIntegrator; on_failure = :warn)

Integrate `problem` with `method` and return the named tuple `(; solution, traces, stats)`.

`solution` is the `GeometricSolution` on the output grid, and `traces` holds one entry per stored
step: the top trace `(u, v, w)` of that step at the nodes of the space quadrature (or `(; z)` on a
[`MultisymplecticPDEProblem`](@ref)), as the method's [`top_trace`](@ref) gives it, or `nothing`
where the method keeps none. The trace of a [`CellAnsatz`](@ref) holds the multipliers of its
[`FaceMultipliers`](@ref) and the coefficients of the cells behind `u`, `v` and `w`. The trace of a
[`LeafMethod`](@ref), which integrates a [`ScalarLawProblem`](@ref), is
`(; θ, energy, momentum, form)`. The trace is needed at the quadrature nodes rather than the
interior ones because the energy diagnostics integrate it there, at the accuracy of the Gauss rule.

`stats` is the named tuple `(; iterations, residuals, initial_residuals, bounds, converged)` of
the nonlinear solves, with one entry per stored trace, as the method's [`solve_stats`](@ref)
records them, or `nothing` where the method keeps no record; `on_failure` then has nothing to act
on. A step of a slab or of the box scheme has converged when its residual is at most
`f_abstol + f_reltol · r₀ + β`, with `r₀` its initial residual, the tolerances of the
integrator's own solver options, and `β` the [`roundoff_bound`](@ref) of the step's residual at
its guess for a method that [`has_roundoff_bound`](@ref), and zero for any other; the term in `r₀`
counts only for a finite `r₀`, so a residual that is not finite never converges. A step of a
[`ParameterStepMethod`](@ref), which is a [`MethodOfLines`](@ref), a
[`TangentBubbleMethod`](@ref) or a [`LeafMethod`](@ref), has converged where the status it
returns has the code `SUCCESS`, as [`step_status`](@ref) decides: a solve that passes its
residual test, whose stop its `β` raises, or that stalls with its last step within the step test
and its residual at most the Frobenius norm of the step equation's Jacobian times the bound of
that test.
A step that has not converged warns with `on_failure = :warn`, the default, and throws an
`ErrorException` with `on_failure = :error`; both name the step. Any other value of `on_failure`
throws an `ArgumentError` before the first step.

The steps are GeometricIntegratorsBase's run: `integrate` builds it with
`init(solution, integrator, 1, ntime(solution); on_failure, callback)` and takes its steps with
`solve!`. The callback, a [`TraceCallback`](@ref), stores the trace of each step that the run copies
into the solution, because the trace of a step exists only while its cache does, and applies the
rule above to the step's record. Every call starts a new run: the integrator's cache is reset
first, so its first slab takes the problem's initial data and the steps it records belong to this
run alone. A problem whose time span holds no complete step, `ntime(solution) == 0`, takes no
run: `integrate` returns the initial solution, with `ReturnCode.Default` and empty `traces` and
`stats`. The keyword arguments other than `on_failure` go to the integrator's constructor, and
to nothing else.

Each step returns the `GeometricSolvers.SolverStatus` of its solve, a step of a
[`ParameterStepMethod`](@ref) as [`step_status`](@ref) returns it, and the run acts on it.
`solution.retcode` and `solution.stats` are the run's: `ReturnCode.Success` where no step failed,
and the `IntegrationStats` of the run, whose `naccept` counts the steps copied into the solution.
They are a record of their own beside the package's `stats` above. `on_failure` goes to the run
as well as to the rule above:

- a step whose status is `NONFINITE` or `SINGULAR` ends the run before it is copied, under either
  value of `on_failure`, with GeometricIntegratorsBase's warning under `:warn` and its
  `ErrorException` under `:error`; `traces` then ends at the step before it, and the solution is
  valid up to that step only;
- a step whose status is `MAXITERS`, `STALLED` or `LINESEARCH_FAILED` is copied under `:warn`, with
  GeometricIntegratorsBase's warning at the failures 1, 2, 4, 8, … of the run beside the warning of
  the rule above where the rule rejects the step (issue #200); under `:error` it
  ends the run with GeometricIntegratorsBase's `ErrorException`, `Nonlinear solver failed at
  timestep n=…`, before it is copied and before the rule above is applied, so the package's
  `ErrorException` is thrown only for a step that the run accepts and the rule rejects;
- a step whose solve returns a state that holds a NaN ends the run after it is copied, with
  GeometricIntegratorsBase's warning under `:warn` and its `ErrorException` under `:error`;
  `traces` then ends at that step, and the solution holds the NaN there. A step of a slab, of its
  direct linear solve or of the box scheme that meets a NaN returns `NONFINITE` or `MAXITERS`, so
  that under `:error` GeometricIntegratorsBase throws its `Nonlinear solver failed` error first;
  only a step that returns no status reaches the error of the NaN under `:error`;
- a step of a [`LeafMethod`](@ref) whose state fails one of the method's checks throws a
  [`RunStop`](@ref) before it is copied, which ends the run: with a warning and the return code
  `ReturnCode.Unstable` under `:warn`, where `traces` and the solution end at the step before it,
  and with an `ErrorException` under `:error`. Both texts name the step and the reason. The checks
  before the first step throw an `ArgumentError` under either value.

The default solver of every method but a fixed-boundary network is GeometricSolvers' `Newton`:
with the LU of `GeometricSolvers.LUFactorization` as its linear solve for a tensor B-spline ansatz,
a [`CellAnsatz`](@ref), the box scheme and a [`ParameterStepMethod`](@ref), and with the truncated
SVD of `GeometricSolvers.SVDFactorization` for a co-moving spline and a warped spline ansatz, cut at
`√eps(T)` (see [`newton_cut`](@ref)). It globalises the Newton step by the dogleg trust region of
`GeometricSolvers.DogLeg`, and for a `ParameterStepMethod` by the line search of
`GeometricSolvers.Backtracking`. A fixed-boundary network takes the `GeometricSolvers.Fallback`
of its [`default_solver`](@ref). A step records the
solve's `iterations`, its `fnorm` as the residual (see [`step_residual`](@ref)), and the norm of
the residual at the step's guess as `r₀`. For a slab and the box scheme the residual rule above
decides convergence, whatever GeometricSolvers' return code; for a `ParameterStepMethod` the
returned code does. The solve of a step of a slab, the box scheme and a `ParameterStepMethod`
raises its `f_abstol` by `β` (see [`solve_bounded!`](@ref)).
Every method but a `ParameterStepMethod` solves at the
[`default_options`](@ref) of a `SpaceTimeMethod`, `min_iterations = 1` and `f_abstol = 8 eps(T)`
(the method defines no `solversize`), and at the other defaults of `GeometricSolvers.Options`: a
slab of a tensor B-spline, a spatial ELM or a fixed-boundary network ansatz or of a
[`CellAnsatz`](@ref), and the box scheme, with `f_reltol = 0`, so that their steps converge at the
round-off bound `β`, and every other method with `f_reltol = √eps(T)`. A fixed-boundary network caps
each fallback method at 75 iterations (up to 225 iterations across the three methods).
The bound belongs to these defaults: a caller who names an `f_abstol` or an `f_reltol` of another
value than its default is solved and judged by the tolerances alone, with `β = 0`, and a tolerance
that the caller does not name keeps its default value (see [`roundoff_bounded`](@ref)). A
`ParameterStepMethod` solves at `min_iterations = 1`, `f_abstol = 8 eps(T)`,
`f_reltol = 0`, `x_reltol = 4 eps(T)` and the max norm, with its round-off bound in that norm. At
`BigFloat` a step of the truncated SVD throws a `MethodError` (issue #98).

The keyword `solver` takes another GeometricSolvers method. A `GeometricSolvers.Newton` that a
caller names gets the same cut where its linear solve is an `SVDFactorization` with no cut of its
own, and keeps any other linear solve: `GeometricSolvers.Newton()` solves with its
`LUFactorization`, which can end a run with `SINGULAR` at a step whose Jacobian is singular.
The option `linear_solver_method` replaces the linear solve of a `GeometricSolvers.Newton`, before
the cut, and must be a linear method of GeometricSolvers, or the integrator's constructor raises an
`ArgumentError`. An option that GeometricIntegratorsBase 0.8 removed, such as
`regularization_factor` or `verbosity`, and `linear_solver_method` with a method other than
`GeometricSolvers.Newton`, raise the `ArgumentError` of GeometricIntegratorsBase that names the
replacement. The direct linear solve of
`linear_solver = true` keeps the integrator's solver, which builds nothing before its first solve,
and reads only the tolerances of its options.
"""
function integrate(problem::LagrangianPDEProblem, method::SpaceTimeMethod;
        on_failure = :warn, kwargs...)
    return integrate(GeometricIntegrator(problem, method; kwargs...); on_failure)
end

function integrate(problem::MultisymplecticPDEProblem, method::SpaceTimeMethod;
        on_failure = :warn, kwargs...)
    return integrate(GeometricIntegrator(problem, method; kwargs...); on_failure)
end

function integrate(problem::ScalarLawProblem, method::SpaceTimeMethod;
        on_failure = :warn, kwargs...)
    return integrate(GeometricIntegrator(problem, method; kwargs...); on_failure)
end

function integrate(::LagrangianPDEProblem, ansatz::SpaceTimeAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

"""
    RunStop(message)

The exception of a step whose state fails a check of its method. The step is not copied into the
solution. [`integrate`](@ref) ends the run at it as `on_failure` asks.
"""
struct RunStop <: Exception
    message::String
end
Base.showerror(io::IO, e::RunStop) = print(io, "RunStop: ", e.message)

# The steps of a run up to its end, or up to a step that throws a `RunStop`: that one ends the run
# with an `ErrorException` under `:error`, and under `:warn` with a warning and the outcome of the
# steps before it in the solution.
function solve_run!(run, on_failure)
    try
        solve!(run)
    catch e
        e isa RunStop || rethrow()
        on_failure === :error && error(e.message)
        @warn "$(e.message) The solution is valid up to n=$(run.n - 1)."
        run.solution.retcode = GeometricSolutions.ReturnCode.Unstable
        run.solution.stats = run.stats
    end
    return nothing
end

function _integrate_spacetime(integrator::GeometricIntegrator, on_failure)
    check_on_failure(on_failure)
    c = cache(integrator)
    reset!(c)
    solution = GeometricSolution(problem(integrator))
    traces = sizehint!(Vector{typeof(top_trace(c))}(), ntime(solution))
    callback = TraceCallback(c, traces, on_failure)
    ntime(solution) > 0 && solve_run!(
        init(solution, integrator, 1, ntime(solution); on_failure, callback), on_failure)
    record = solve_stats(c)
    stats = record === nothing ? nothing : map(entries -> entries[1:length(traces)], record)
    return (; solution, traces, stats)
end

function integrate(
        integrator::GeometricIntegrator{
            <:SpaceTimeMethod, <:LagrangianPDEProblem};
        on_failure = :warn)
    return _integrate_spacetime(integrator, on_failure)
end

function integrate(
        integrator::GeometricIntegrator{
            <:SpaceTimeMethod, <:MultisymplecticPDEProblem};
        on_failure = :warn)
    return _integrate_spacetime(integrator, on_failure)
end

function integrate(
        integrator::GeometricIntegrator{<:SpaceTimeMethod, <:ScalarLawProblem};
        on_failure = :warn)
    return _integrate_spacetime(integrator, on_failure)
end

"""
    TraceCallback(cache, traces, on_failure)

The callback of the run of [`integrate`](@ref), which GeometricIntegratorsBase calls as
`callback(run, n, status)` after it copies step `n` into the solution: it stores a copy of the
step's [`top_trace`](@ref) in `traces`, and applies the package's convergence rule to the step's
record in [`solve_stats`](@ref), with a warning under `on_failure = :warn` and an
`ErrorException` under `:error` for a step that has not converged.
"""
struct TraceCallback{C, V}
    cache::C
    traces::V
    on_failure::Symbol
end

# A type-stable copy of a step's `top_trace`, so that stored traces never alias the cache. A
# `NamedTuple` trace copies its `Array`s of numbers and keeps its numbers, without `deepcopy`'s
# `IdDict` traversal; every other entry, a view included, and every other trace is deep-copied,
# which keeps its type.
copy_trace(::Nothing) = nothing
copy_trace(t::NamedTuple) = map(_copy_trace_entry, t)
copy_trace(t) = deepcopy(t)

_copy_trace_entry(x::Array{<:Number}) = copy(x)
_copy_trace_entry(x::Number) = x
_copy_trace_entry(x) = deepcopy(x)

function (callback::TraceCallback)(run, n, status)
    c = callback.cache
    push!(callback.traces, copy_trace(top_trace(c)))
    record = solve_stats(c)
    if record !== nothing && !record.converged[n]
        report_unconverged(callback.on_failure, n,
            "residual $(record.residuals[n]) after $(record.iterations[n]) iterations, from " *
            "an initial residual of $(record.initial_residuals[n]).")
    end
    return nothing
end
