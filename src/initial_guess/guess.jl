"""
    Continuation() <: SlabInitialGuess

The default initial guess: the previous slab's solution, carried into the new slab.

For the tensor B-spline ansatz under a [`CoefficientRestriction`](@ref) that is the previous slab's
top coefficient row, repeated in every row: each row of the new slab starts where the previous slab
ended. At the first slab there is nothing to carry, and the guess falls back to
`FitTo(InitialCondition())` with the ansatz's default fit method.

The cells of a [`CellAnsatz`](@ref) start every slab, the first one too, from the incoming field and
its momentum, continued linearly in time, and take no [`FitTo`](@ref).
"""
struct Continuation <: SlabInitialGuess end

"""
    InitialCondition() <: SlabTarget

The problem's initial condition `u₀(x)`, constant in time over the slab.
"""
struct InitialCondition <: SlabTarget end

"""
    PreviousSlab() <: SlabTarget

The previous slab's solution, extrapolated in time beyond the top of that slab.

For the B-spline ansatz the extrapolation is the polynomial piece of the slab's top time cell,
expanded about its top and evaluated at the displacement `t̂` beyond it: a spline is a polynomial on
each cell, so that piece extends the solution without inventing anything. At the first slab, where
there is no previous solution, the target falls back to `InitialCondition()`.
"""
struct PreviousSlab <: SlabTarget end

"""
    ExactSolution() <: SlabTarget

The problem's exact solution `u(t, x)` at the physical time of the slab.

A problem without an exact solution cannot supply it, and `FitTo(ExactSolution())` on one throws an
`ArgumentError` at construction.
"""
struct ExactSolution <: SlabTarget end

"""
    TargetFunction(f) <: SlabTarget

A user-defined target: `f(t, x, params)` in physical time.

The result is converted to the problem's element type, so a `Float32` problem started from a function
that returns `Float64` keeps `Float32` coefficients. A `D`-component problem may return a number,
which every component takes, or a vector of the `D` values.
"""
struct TargetFunction{F} <: SlabTarget
    f::F
end

"""
    FitTo(target; method = nothing) <: SlabInitialGuess

Fit the ansatz to `target` on the slab, with the fit method `method`.

A target is evaluated on the slab — see [`InitialCondition`](@ref), [`PreviousSlab`](@ref),
[`ExactSolution`](@ref) and [`TargetFunction`](@ref) — and the fit brings the ansatz to it. A
`method` that is named is used as it is; an unnamed one resolves through
[`default_fit`](@ref)`(ansatz)`, so that an ansatz with a fit method of its own gets it.

`target` is a [`SlabTarget`](@ref) and `method` a [`SlabFitMethod`](@ref); a value of another role,
such as `FitTo(Continuation())`, has no method and is refused at construction.

A user-defined target is a subtype of `SlabTarget` with one method of

```julia
evaluate!(sample, target, cache, ansatz, problem, sol)
```

filling `sample`, of size `(Qt, Qx, D)`, with the target's value at the quadrature points of the
slab. The guess reuses `cache.u` as `sample` when its time dimension matches the fit's quadrature
(allocating a full-rank `sample` for `Projection()` under reduced interior time quadrature) and
allocates the fitted coefficients once per step.
"""
struct FitTo{T <: SlabTarget, M <: Union{Nothing, SlabFitMethod}} <: SlabInitialGuess
    target::T
    method::M
end

function FitTo(target::SlabTarget; method::Union{Nothing, SlabFitMethod} = nothing)
    FitTo(target, method)
end

"""
    fit_method(fit::FitTo, ansatz)

The fit method a [`FitTo`](@ref) uses: the one it names, or the ansatz's own
[`default_fit`](@ref) where the caller named none.
"""
function fit_method(fit::FitTo, ansatz::SpaceTimeAnsatz)
    fit.method === nothing ? default_fit(ansatz) : fit.method
end

"""Whether a target needs the problem's exact solution."""
needs_exact_solution(::SlabTarget) = false
needs_exact_solution(::ExactSolution) = true

"""
    initial_guess!(sol, history, params, int)

Fill the nonlinear solver's vector of the slab from the method's initial guess, and then the
coupling's own unknowns from the guess the coupling defines for them.

An ansatz whose unknowns are not coefficients supplies its own hook: a fixed-boundary network's is
`apply_guess!(c, guess::Continuation, ansatz::FixedBoundaryNetwork, …)`, which starts each
component `d` of the solved level at `q₀ + h p₀ / c_kin,d` when its kinetic coefficient
`c_kin,d != 0`, or at `q₀` when `c_kin,d == 0`, the bubble at zero and the hidden parameters at
their seeds.
"""
function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem})
    c = cache(int)
    m = method(int)
    a = ansatz(m)
    apply_guess!(c, initial_guess(m), a, problem(int), sol)
    coupling_guess!(c.coupling, c, a, problem(int), sol)
    return nothing
end

function apply_guess!(c::SpaceTimeGalerkinCache, guess::Continuation,
        ansatz::TensorBSplineAnsatz, problem::LagrangianPDEProblem, sol)
    if c.steps == 0
        apply_guess!(c, FitTo(InitialCondition()), ansatz, problem, sol)
    else
        top = c.ansatz.top
        nf = free_rows(coupling(c.coupling), ansatz)
        nx = nspace_functions(ansatz)
        for d in axes(top, 2), j in 1:nx, a in 1:nf
            c.x[free_index(a, j, d, nf, nx)] = top[j, d]
        end
    end
    return nothing
end

function apply_guess!(c::SpaceTimeGalerkinCache{ST}, guess::FitTo,
        ansatz::TensorBSplineAnsatz, problem::LagrangianPDEProblem, sol) where {ST}
    nt = ntime_functions(ansatz)
    nx = nspace_functions(ansatz)
    D = components(problem)
    method = fit_method(guess, ansatz)
    qt_full = nquadrature(boundary_time_tabulation(c.ansatz))
    if method isa Projection && size(c.u, 1) != qt_full
        sample = zeros(ST, qt_full, size(c.u, 2), D)
    else
        sample = c.u
        fill!(sample, zero(ST))
    end
    fit = zeros(ST, nt, nx, D)
    evaluate!(sample, guess.target, c, ansatz, problem, sol)
    fit!(fit, method, ansatz, sample, c)
    nf = free_rows(coupling(c.coupling), ansatz)
    for d in 1:D, j in 1:nx, a in 1:nf
        c.x[free_index(a, j, d, nf, nx)] = fit[a + nt - nf, j, d]
    end
    return nothing
end

# Match `sample`'s time row count to the interior or full-rank time tabulation without allocating.
function _sample_time_tabulation(s::TensorBSplineSlab, sample::AbstractArray{<:Any, 3})
    qt = size(sample, 1)
    t_int = s.tabulation.time
    qt == nquadrature(t_int) && return t_int
    t_bnd = boundary_time_tabulation(s)
    qt == nquadrature(t_bnd) && return t_bnd
    throw(DimensionMismatch(
        "sample has $qt time rows, expected $(nquadrature(t_int)) or $(nquadrature(t_bnd))"))
end

# The problem's initial condition at the nodes of the space quadrature, per component.
function initial_condition_sample(::Type{ST}, problem::LagrangianPDEProblem,
        ansatz::TensorBSplineAnsatz) where {ST}
    xq = collect(space_quadrature_nodes(ansatz))
    qx = length(xq)
    values = problem.ics_function(xq, parameters(problem))
    return ST[convert(ST, values.u[r, d]) for r in 1:qx, d in 1:components(problem)]
end

"""
    evaluate!(sample, target, cache, ansatz, problem, sol)

Fill `sample`, of size `(Qt, Qx, D)`, with the value of `target` at the quadrature points of the
slab, of which `sol` fixes the physical time.
"""
function evaluate!(sample::AbstractArray{ST, 3}, ::InitialCondition,
        c::SpaceTimeGalerkinCache, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    Base.require_one_based_indexing(sample)
    D = components(problem)
    t = _sample_time_tabulation(c.ansatz, sample)
    x = c.ansatz.tabulation.space
    qt, qx = nquadrature(t), nquadrature(x)
    size(sample, 2) == qx || throw(DimensionMismatch(
        "sample has $(size(sample, 2)) space columns, expected $qx"))
    size(sample, 3) == D || throw(DimensionMismatch(
        "sample has $(size(sample, 3)) components, expected $D"))
    initial = initial_condition_sample(ST, problem, ansatz)
    for d in 1:D, r in 1:qx, q in 1:qt
        sample[q, r, d] = initial[r, d]
    end
    return nothing
end

function evaluate!(sample::AbstractArray{ST, 3}, ::PreviousSlab,
        c::SpaceTimeGalerkinCache, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    if c.steps == 0
        return evaluate!(sample, InitialCondition(), c, ansatz, problem, sol)
    end
    Base.require_one_based_indexing(sample)
    D = components(problem)
    t = _sample_time_tabulation(c.ansatz, sample)
    x = c.ansatz.tabulation.space
    qt, qx = nquadrature(t), nquadrature(x)
    size(sample, 2) == qx || throw(DimensionMismatch(
        "sample has $(size(sample, 2)) space columns, expected $qx"))
    size(sample, 3) == D || throw(DimensionMismatch(
        "sample has $(size(sample, 3)) components, expected $D"))
    nt = ntime_functions(ansatz)
    nx = nspace_functions(ansatz)
    order = degree(time_basis(ansatz))
    coeffs = c.ansatz.coeffs
    top = c.ansatz.top_derivatives
    # the Taylor coefficients of the top time cell at t̂ = 1, one per space function and component
    deriv = c.ansatz.top_expansion
    for k in 0:order, d in 1:D, j in 1:nx
        coefficient = zero(ST)
        for a in 1:nt
            coefficient += coeffs[a, j, d] * top[a, k + 1]
        end
        deriv[j, d, k + 1] = coefficient
    end
    # Nested Horner evaluation of Σ_{k=0}^{order} (S_k(r, d) / k!) δ_q^k via
    # y_k = S_k + y_{k+1} * (δ_q / (k + 1)), hoisting S_k(r, d) out of the time loop.
    for k in order:-1:0
        inv_kp1 = k == order ? zero(ST) : inv(convert(ST, k + 1))
        for d in 1:D, r in 1:qx

            sk = zero(ST)
            for l in axes(x.index, 2)
                j = x.index[r, l]
                j == 0 && continue
                sk += deriv[j, d, k + 1] * x.value[r, l]
            end
            if k == order
                for q in 1:qt
                    sample[q, r, d] = sk
                end
            else
                for q in 1:qt
                    sample[q, r, d] = sample[q, r, d] * (convert(ST, t.node[q]) * inv_kp1) +
                                      sk
                end
            end
        end
    end
    return nothing
end

"""
    target_values!(sample, f, tabulation, ansatz, problem, sol)

The value of a pointwise target `f(t, x, params)` on the slab, per component, converted to the
problem's element type. A `f` that returns a number gives every component that number; one that
returns a vector gives component `d` its `d`-th entry.
"""
function target_values!(sample::AbstractArray{ST, 3}, f, tabulation::SlabTabulation,
        ansatz::TensorBSplineAnsatz, problem::LagrangianPDEProblem, sol) where {ST}
    return target_values!(
        sample, f, tabulation.time, tabulation.space, ansatz, problem, sol)
end

function target_values!(sample::AbstractArray{ST, 3}, f, t::AxisTabulation,
        x::AxisTabulation, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    Base.require_one_based_indexing(sample)
    qt, qx, D = nquadrature(t), nquadrature(x), components(problem)
    size(sample) == (qt, qx, D) || throw(DimensionMismatch(
        "sample has size $(size(sample)), expected ($qt, $qx, $D)"))
    t0 = slab_start(problem, sol)
    h = timestep(problem)
    for q in 1:qt, r in 1:qx

        time = t0 + h * t.node[q]
        value = f(time, x.node[r], parameters(problem))
        for d in 1:D
            sample[q, r, d] = convert(ST, value isa Number ? value : value[d])
        end
    end
    return nothing
end

function evaluate!(sample::AbstractArray{ST, 3}, target::TargetFunction,
        c::SpaceTimeGalerkinCache, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    t = _sample_time_tabulation(c.ansatz, sample)
    return target_values!(
        sample, target.f, t, c.ansatz.tabulation.space, ansatz, problem, sol)
end

function evaluate!(sample::AbstractArray{ST, 3}, ::ExactSolution,
        c::SpaceTimeGalerkinCache, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    t = _sample_time_tabulation(c.ansatz, sample)
    return target_values!(
        sample, problem.solutions.u, t, c.ansatz.tabulation.space, ansatz, problem, sol)
end
