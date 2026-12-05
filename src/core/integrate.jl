"""
    top_trace(cache)

The top trace `(u, v, w)` of the last step, at the nodes of the space quadrature.

A method whose cache keeps no trace returns `nothing`, which is the default. A method that keeps one
extends this function, and the trace is stored beside the solution by [`integrate`](@ref).
"""
top_trace(::Any) = nothing

"""
    solve_stats(cache)

The records of the nonlinear solves of the steps taken since the last `reset!` of the cache, as the
named tuple `(; iterations, residuals, initial_residuals, converged)`, one entry per step.

[`integrate`](@ref) reads it after every step. A method whose cache keeps no record returns
`nothing`, which is the default. A method that keeps one extends this function for its cache.
"""
solve_stats(::Any) = nothing

# The two values of the keyword `on_failure` of `integrate`.
function check_on_failure(on_failure)
    on_failure in (:warn, :error) ||
        throw(ArgumentError("on_failure must be :warn or :error, got $(repr(on_failure))"))
    return nothing
end

"""
    integrate(problem::LagrangianPDEProblem, method::SpaceTimeMethod; on_failure = :warn, kwargs...)
    integrate(integrator::GeometricIntegrator; on_failure = :warn)

Integrate `problem` with `method` and return the named tuple `(; solution, traces, stats)`.

`solution` is the `GeometricSolution` on the output grid, and `traces` holds one entry per stored
step: the top trace `(u, v, w)` of that step at the nodes of the space quadrature, as the method's
[`top_trace`](@ref) gives it, or `nothing` where the method keeps none. The trace is needed at the
quadrature nodes rather than the interior ones because the energy diagnostics integrate it there, at
the accuracy of the Gauss rule.

`stats` is the named tuple `(; iterations, residuals, initial_residuals, converged)` of the
nonlinear solves, with one entry per stored trace, as the method's [`solve_stats`](@ref) records
them, or `nothing` where the method keeps no record; `on_failure` then has nothing to act on. A
step has converged when its residual is at most `f_abstol + f_reltol · r₀`, with `r₀` its
initial residual and the tolerances of the integrator's own solver options; the term in `r₀`
counts only for a finite `r₀`, so a residual that is not finite never converges. A step that has
not converged warns with `on_failure = :warn`, the default, and throws an `ErrorException` with
`on_failure = :error`; both name the step. Any other value of `on_failure` throws an
`ArgumentError` before the first step.

The steps are driven one at a time, because the trace of a step exists only while its cache does.
Every call starts a new run: the integrator's cache is reset first, so its first slab takes the
problem's initial data and the steps it records belong to this run alone.
As in the ecosystem's `integrate!`, a step whose state holds a NaN ends the run with a warning;
`traces` then ends at that step, and the solution holds the NaN there. A step whose nonlinear solve
raises a `NonlinearSolverException` ends the run with a warning too; `traces` then ends at the step
before it, and the solution is valid up to that step only. The keyword arguments other than
`on_failure` go to the integrator's constructor, and to nothing else.

Among them, the solver option `regularization_factor = λ` makes SimpleSolvers' `Newton`, the
default solver of every method, add `λ`, unscaled, to the diagonal of the slab Jacobian before each
factorisation; the [`LevenbergMarquardt`](@ref) solver a fixed-boundary network may be given does
not read it. It is a shift of the Newton matrix, not a Tikhonov term of a
least-squares step: the residual that a step drives to zero is unchanged. The direct linear solve
of `linear_solver = true` factorises the Jacobian without the shift, so `λ` has no effect there.
On a fixed-boundary network the shift can leave a step unconverged where the same step converges
without it.

The keyword `solver` also takes a method of GeometricSolvers, such as `GeometricSolvers.Newton()`,
which GeometricIntegratorsBase's GeometricSolvers extension solves the steps with. A step then
records the solve's `iterations`, its `fnorm` as the residual, and the norm of the residual at the
step's guess as `r₀`, and the rule above decides convergence, whatever GeometricSolvers' return
code. The options are GeometricSolvers' own: every method but a fixed-boundary network solves at
`f_reltol = √eps(T)` and `max_iterations = 100` of `GeometricSolvers.Options`, beside the
ecosystem's `f_abstol` and `min_iterations = 1`, and a fixed-boundary network at its family's
options. The SimpleSolvers options `regularization_factor`, `verbosity` and `linear_solver_method`
raise a `MethodError` when the integrator is built. The direct linear solve of
`linear_solver = true` takes either kind of solver, and reads only the tolerances of its options:
for a SimpleSolvers method the integrator builds no nonlinear solver but a
[`DirectLinearSolve`](@ref), which holds the `Options` that the method's solver would hold, and for
a GeometricSolvers method its solver, which builds nothing before its first solve.
A solve that returns `NONFINITE` or `SINGULAR` raises a `NonlinearSolverException`, which ends the
run as above. A solve that ends at `MAXITERS`, `STALLED` or `LINESEARCH_FAILED` warns from the
extension, at the occurrences 1, 2, 4, 8, … of such a code in one solver, beside the warning of
`integrate` for a step that has not converged (K97 in `KNOWN_ISSUES.md`). The method solves with
the linear solve it names, and no family adds a rank cut: on the symbolic and the network ansatz,
the default `LUFactorization` of `GeometricSolvers.Newton()` ends the run at the first step with
`SINGULAR`, and a rank-revealing linear solve, such as
`GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization())`, takes every step
(K99 in `KNOWN_ISSUES.md`).
"""
function integrate(problem::LagrangianPDEProblem, method::SpaceTimeMethod;
        on_failure = :warn, kwargs...)
    return integrate(GeometricIntegrator(problem, method; kwargs...); on_failure)
end

function integrate(::LagrangianPDEProblem, ansatz::SpaceTimeAnsatz; kwargs...)
    throw(ArgumentError("$(nameof(typeof(ansatz))) is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz)"))
end

function integrate(
        integrator::GeometricIntegrator{
            <:SpaceTimeMethod, <:LagrangianPDEProblem};
        on_failure = :warn)
    check_on_failure(on_failure)
    c = cache(integrator)
    reset!(c)
    solution = GeometricSolution(problem(integrator))
    steps = ntime(solution)
    sample = top_trace(c)
    traces = sizehint!(Vector{typeof(sample)}(), steps)
    solstep = solutionstep(integrator, solution[0])
    return integrate_steps!(solution, solstep, traces, integrator, c, on_failure)
end

function integrate_steps!(solution, solstep, traces, integrator, c, on_failure)
    steps = ntime(solution)
    for n in 1:steps
        reset!(solstep, timesteps(solution)[n])
        try
            integrate!(solstep, integrator)
        catch e
            e isa NonlinearSolverException || rethrow()
            @warn "The nonlinear solver failed at timestep n=$(n): $(e.msg). " *
                  "The solution is valid up to n=$(n - 1); later entries were never computed."
            break
        end
        copy!(solution, current(solstep), n)
        push!(traces, deepcopy(top_trace(c)))
        record = solve_stats(c)
        if record !== nothing && !record.converged[n]
            message = "The nonlinear solve did not converge at timestep n=$(n): residual " *
                      "$(record.residuals[n]) after $(record.iterations[n]) iterations, from " *
                      "an initial residual of $(record.initial_residuals[n])."
            on_failure === :error && error(message)
            @warn message
        end
        if isnan(current(solstep))
            @warn "The state holds a NaN at timestep n=$(n); the integration stops there."
            break
        end
    end
    record = solve_stats(c)
    stats = record === nothing ? nothing : map(entries -> entries[1:length(traces)], record)
    return (; solution, traces, stats)
end
