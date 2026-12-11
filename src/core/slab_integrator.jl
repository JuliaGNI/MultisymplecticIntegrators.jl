"""
    SpaceTimeGalerkin{A, C, G} <: SpaceTimeMethod

The space-time Galerkin slab integrator: an ansatz `A`, a coupling `C` of consecutive slabs and an
initial guess `G`.

The ansatz is a [`SpaceTimeAnsatz`](@ref), the coupling a [`SlabCoupling`](@ref) and the guess a
[`SlabInitialGuess`](@ref) — [`Continuation`](@ref) or [`FitTo`](@ref). A value of another role,
a method in the place of the ansatz or a target in the place of the guess, is refused when the
method is built.

One step of the integrator solves one slab. The unknown of a [`TensorBSplineAnsatz`](@ref) is its
coefficient array, `(Nt, Nx)` per component, the unknown of a [`SymbolicAnsatz`](@ref) the
parameter vector of its expression, and the unknown of a [`NetworkAnsatz`](@ref) the free part of
its parameter vector. For the coefficient array, a coupling that fixes the bottom
row of the time direction supplies it as a datum — the initial condition at the first step and the
previous slab's top row after it — and the remaining `Nt - 1` rows are determined by the interior
weak Euler–Lagrange form of the slab, tested against the basis functions that vanish at the top of
the slab. The `v` term of that form leaves one boundary term at the bottom of the slab, the
momentum flux, which the coupling supplies as well; the top of the slab is free, so its flux is not
imposed but measured, and handed on as the next slab's bottom flux.

The unknown count is the coupling's: the free rows of each space function and each component, plus
the coupling's own unknowns behind them. A [`CoefficientRestriction`](@ref) fixes the bottom row, so
it leaves `(Nt - 1) * Nx * D` free coefficients; a weak-multiplier coupling imposes the initial
condition with multipliers of its own, so all `Nt` rows are free and the multipliers follow them.
A symbolic ansatz has no rows, and neither has a network: their parameters are their free
unknowns, and [`WeakInitialAndBoundaryConditions`](@ref), the one coupling either takes, puts its
multipliers after them. A step is a nonlinear system of
[`total_free_coefficients`](@ref)`(method, problem)` equations, which the [`default_solver`](@ref),
GeometricSolvers' `Newton` with the dogleg trust region of `GeometricSolvers.DogLeg`, solves: with
an LU as its linear solve for a tensor B-spline ansatz, and with the truncated SVD, cut at
`√eps(T)`, for a symbolic or a network ansatz. With
`linear_solver = true`, for an ansatz whose step is affine in its unknowns and a linear density, one
linear solve replaces Newton's iterations: the step's equations are the slab's weak-form rows — a
network's interior weak form beside the coupling's weak initial and boundary rows — with the
Jacobian of the whole system, and a solution is read from zero and then refined once with the same
factorisation, two solves in all and no iterate. The Jacobian is taken at zero by
[`jacobian_of`](@ref), and factorised in a `GeometricSolvers.LinearSolver` of the linear method
that [`direct_method`](@ref) gives the ansatz — LU for a tensor B-spline ansatz, the SVD at
GeometricSolvers' default cut for a network — whatever the nonlinear solver, at the run's first
step and again at each step whose guess has moved the parameters the step holds fixed, because the
Jacobian depends on them: for a `:last_layer` network those are the hidden parameters before its
free output weights, of which the cache keeps a copy and compares it exactly. The Jacobian of such
a step is a saddle point whose constraint rows reach only the free output weights of a
`:last_layer` network, so it can be rank deficient, and the SVD of a network solves it by its
truncated minimum-norm step. That step leaves a residual of at most `8.6e-4` of the initial one in
`Float32` and `1.3e-14` in `Float64` over three steps of `LinearTransport` at `S = 20` and `D = 2`,
and the solver's default tolerances record each of those steps as converged. A singular or
non-finite factorisation gives a solution of `NaN`s, which ends the run with the warning of
[`integrate`](@ref). The iterate
count, the residual, the initial residual and the convergence of every step are recorded in the
cache, and the trace `(u, v, w)` at the top of the slab, at the nodes of the space quadrature, is
kept for the diagnostics.

The roles of the ansatz, the coupling and the guess, and the functions through which the core
reaches each of them, are on the page *The slab seam* of the manual.

```julia
method = SpaceTimeGalerkin(
    TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0)),
    CoefficientRestriction();
    initial_guess = Continuation(),
    linear_solver = false)

result = integrate(problem, method)
```
"""
struct SpaceTimeGalerkin{A <: SpaceTimeAnsatz, C <: SlabCoupling, G <: SlabInitialGuess} <:
       SpaceTimeMethod
    ansatz::A
    coupling::C
    initial_guess::G
    linear_solver::Bool
end

function SpaceTimeGalerkin(ansatz::A,
        coupling::C,
        initial_guess::G; linear_solver::Bool = false) where {
        A <: SpaceTimeAnsatz, C <: SlabCoupling, G <: SlabInitialGuess}
    return SpaceTimeGalerkin{A, C, G}(ansatz, coupling, initial_guess, linear_solver)
end

function SpaceTimeGalerkin(ansatz::SpaceTimeAnsatz,
        coupling::SlabCoupling = CoefficientRestriction();
        initial_guess::SlabInitialGuess = Continuation(),
        linear_solver::Bool = false)
    return SpaceTimeGalerkin{typeof(ansatz), typeof(coupling), typeof(initial_guess)}(
        ansatz, coupling, initial_guess, linear_solver)
end

function SpaceTimeGalerkin(method::SpaceTimeMethod, args...; kwargs...)
    throw(ArgumentError("SpaceTimeGalerkin needs a SpaceTimeAnsatz, got the method " *
                        "$(nameof(typeof(method)))"))
end

"""The ansatz of the method."""
ansatz(method::SpaceTimeGalerkin) = method.ansatz

"""The coupling of the method, or the coupling that a coupling's block of the cache carries."""
coupling(method::SpaceTimeGalerkin) = method.coupling

"""The initial guess of the method."""
initial_guess(method::SpaceTimeGalerkin) = method.initial_guess

"""
    default_solver(method::SpaceTimeGalerkin)

The nonlinear solver of a slab: GeometricSolvers' `Newton`, globalised by the dogleg trust region
of `GeometricSolvers.DogLeg`, with the LU of `GeometricSolvers.LUFactorization` as its linear solve
for a tensor B-spline ansatz. The symbolic, the network, the fixed-boundary and the co-moving
spline families give it a truncated SVD instead.
"""
function default_solver(::SpaceTimeGalerkin)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

"""
    newton_cut(ansatz, ::Type{T})
    newton_cut(method, ::Type{T})

The relative rank cut that a GeometricSolvers `Newton` of the ansatz's slab gives an
`SVDFactorization` with no cut of its own, at element type `T`; `nothing` leaves the SVD at
GeometricSolvers' default cut. A tensor B-spline slab is not rank deficient, so it takes none. A
`SpaceTimeGalerkin` method takes the cut of its ansatz, and the box scheme takes none.
"""
newton_cut(::SpaceTimeAnsatz, ::Type) = nothing
newton_cut(method::SpaceTimeGalerkin, ::Type{T}) where {T} = newton_cut(ansatz(method), T)

"""
    with_cut(linsolve, cut)
    with_cut(newton::GeometricSolvers.Newton, cut)

The linear method with the relative rank cut `cut`: an `SVDFactorization` with no cut of its own
takes `cut`, with its factor type kept, and every other linear method, an SVD with a cut of its
own, and any method at `cut = nothing` come back as they are. A `Newton` comes back with the cut
applied to its `linsolve` and every other field kept.
"""
with_cut(linsolve, cut) = linsolve

function with_cut(::GeometricSolvers.SVDFactorization{TF, Nothing}, cut::Real) where {TF}
    return GeometricSolvers.SVDFactorization{TF}(; rtol = cut)
end

function with_cut(newton::GeometricSolvers.Newton, cut)
    return rebuild_newton(newton, with_cut(newton.linsolve, cut))
end

"""
    with_linsolve(newton::GeometricSolvers.Newton, linear_solver_method)

The `Newton` with the caller's `linear_solver_method` as its `linsolve`, or as it is where the
caller names none. Only a `GeometricSolvers.LinearMethod` is a linear solve of a GeometricSolvers
`Newton`: a SimpleSolvers linear method is refused, not translated.
"""
with_linsolve(newton::GeometricSolvers.Newton, ::Nothing) = newton

function with_linsolve(newton::GeometricSolvers.Newton,
        linsolve::GeometricSolvers.LinearMethod)
    return rebuild_newton(newton, linsolve)
end

function with_linsolve(::GeometricSolvers.Newton, linsolve)
    throw(ArgumentError("linear_solver_method = $(linsolve) is no linear method of " *
                        "GeometricSolvers; a GeometricSolvers.Newton takes its linear solve " *
                        "as linsolve, such as " *
                        "GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization())"))
end

"""The `Newton` with its linear solve replaced by `linsolve`, and every other field kept."""
function rebuild_newton(m::GeometricSolvers.Newton, linsolve)
    return GeometricSolvers.Newton(linsolve, m.globalization, m.jacobian, m.refinement,
        m.regularization, m.reuse, m.best, m.keep_factor, m.update)
end

"""
    initsolver(solvermethod::GeometricSolvers.Newton, method::SpaceTimeMethod, caches;
        linear_solver_method = nothing, kwargs...)

The solver of a slab or of the box scheme for a GeometricSolvers `Newton`: the caller's
`linear_solver_method`, a `GeometricSolvers.LinearMethod`, replaces the method's `linsolve` first,
and an `SVDFactorization` with no cut of its own then takes the method's [`newton_cut`](@ref) at
the element type of the unknowns. The other options reach the solver as they are: the family's
own `initsolver` for a GeometricSolvers method where it has one, GeometricIntegratorsBase's
otherwise. A problem for which the method has no cache reaches that `initsolver` with the
caller's method, which raises the ecosystem's `ArgumentError`.
"""
function initsolver(solvermethod::GeometricSolvers.Newton, method::SpaceTimeMethod,
        caches::CacheDict; linear_solver_method = nothing, kwargs...)
    x = nlsolution(caches)
    newton = ismissing(x) ? solvermethod :
             with_cut(with_linsolve(solvermethod, linear_solver_method),
        newton_cut(method, real(eltype(x))))
    return invoke(initsolver,
        Tuple{GeometricSolvers.NonlinearMethod, typeof(method), CacheDict},
        newton, method, caches; kwargs...)
end

"""
    DirectLinearSolve{O}

The solver of an integrator in the direct linear solve, `linear_solver = true`, of a SimpleSolvers
nonlinear solver method: it holds the `options` that the method's solver would hold, and none of
its buffers. The direct step solves with the factorisation that its cache holds, and reads only the
tolerances `f_abstol` and `f_reltol` of these options, through `config`, to decide whether a step
has converged.
"""
struct DirectLinearSolve{O} <: GeometricBase.AbstractSolver
    options::O
end

config(s::DirectLinearSolve) = s.options

"""
    construction_keywords(solvermethod::NonlinearSolverMethod)

The names of the keywords with which the solver of `solvermethod` builds its parts beside its
`Options`, as SimpleSolvers 0.14 accepts them: `linear_solver_method`, `linesearch`, `jacobian`,
`jacobian_prototype`, `refactorize` and `DF!` for `Newton`, which `QuasiNewton` builds, the same
but `linesearch` for `DogLeg`, `jacobian` and `DF!` for `Picard`, and none for any other method,
[`LevenbergMarquardt`](@ref) among them.
"""
construction_keywords(::NonlinearSolverMethod) = ()
function construction_keywords(::Newton)
    (:linear_solver_method, :linesearch, :jacobian, :jacobian_prototype, :refactorize,
        :DF!)
end
function construction_keywords(::DogLeg)
    (:linear_solver_method, :jacobian, :jacobian_prototype, :refactorize, :DF!)
end
construction_keywords(::Picard) = (:jacobian, :DF!)

"""
    direct_linear_solve(solvermethod, method, caches; kwargs...)

The [`DirectLinearSolve`](@ref) of the direct linear solve: the SimpleSolvers `Options`, in the
element type of the solver's vector, of the keywords that the integrator hands a nonlinear solver
method — `default_options` of the method beneath the caller's own keywords. These are the options
that the method's own solver would build, so the tolerances of a step are the same as under that
solver. The keywords with which that solver builds its parts, its
[`construction_keywords`](@ref), are accepted and dropped. Every other keyword reaches `Options`,
so a keyword that the method's solver refuses raises the same `MethodError` as in the nonlinear
solve. A problem for which the method has no cache raises the `ArgumentError` of the ecosystem's
solver.
"""
function direct_linear_solve(
        solvermethod::NonlinearSolverMethod, method::SpaceTimeGalerkin,
        caches::CacheDict; kwargs...)
    x = nlsolution(caches)
    ismissing(x) && throw(ArgumentError(string(
        nameof(typeof(method)), " does not support problems of type ",
        nameof(typeof(equation(caches.problem))), ".")))
    options = structdiff(values(kwargs), NamedTuple{construction_keywords(solvermethod)})
    return DirectLinearSolve(SimpleSolvers.Options(eltype(x); options...))
end

"""
    initsolver(solvermethod::NonlinearSolverMethod, method::SpaceTimeGalerkin, caches; kwargs...)

The integrator's solver for a SimpleSolvers nonlinear solver method: the ecosystem's solver of the
method, and, in the direct linear solve, only its options, in a [`DirectLinearSolve`](@ref). A
family's own `initsolver` of a SimpleSolvers method passes on to this one. A GeometricSolvers
method keeps its own solver in both modes, because that solver builds its buffers at its first
solve, which the direct step never calls.
"""
function initsolver(solvermethod::NonlinearSolverMethod, method::SpaceTimeGalerkin,
        caches::CacheDict; kwargs...)
    method.linear_solver &&
        return direct_linear_solve(solvermethod, method, caches; kwargs...)
    return invoke(initsolver, Tuple{NonlinearSolverMethod, GeometricMethod, CacheDict},
        solvermethod, method, caches; kwargs...)
end

"""
    check_method(problem, method)

Reject a method that the problem cannot support, before any step runs.

The refusals are `ArgumentError`s: a target that reads the exact solution of a problem that has
none, a fit that needs an ansatz linear in its coefficients on one that is not, a direct linear
solve (`linear_solver = true`) on an ansatz whose step is not affine in its unknowns or a density
that is not linear, and what the ansatz's [`check_ansatz`](@ref) and the coupling's
[`check_coupling`](@ref) refuse.

The direct linear solve is offered to an ansatz whose step is affine in its unknowns, which
[`has_affine_step`](@ref) reports.
"""
function check_method(problem::LagrangianPDEProblem, method::SpaceTimeGalerkin)
    a = ansatz(method)
    if method.linear_solver
        has_affine_step(a) ||
            throw(ArgumentError("linear_solver = true needs an ansatz whose step is affine in its " *
                                "unknowns; $(nameof(typeof(a))) is not"))
        is_linear_density(problem.density) ||
            throw(ArgumentError("linear_solver = true needs a linear Lagrangian density; " *
                                "the problem's density is not linear"))
    end
    guess = initial_guess(method)
    if guess isa FitTo
        if needs_exact_solution(guess.target) && problem.solutions === nothing
            throw(ArgumentError("FitTo(ExactSolution()) needs a problem with an exact solution; " *
                                "this problem has solutions = nothing"))
        end
        if fit_method(guess, ansatz(method)) isa Projection &&
           !is_linear_in_coefficients(ansatz(method))
            throw(ArgumentError("Projection() needs an ansatz that is linear in its " *
                                "coefficients; $(nameof(typeof(ansatz(method)))) is not"))
        end
    end
    check_ansatz(problem, a)
    check_coupling(problem, coupling(method), a)
    return nothing
end

"""
    check_ansatz(problem, ansatz)

Reject an ansatz that the problem cannot support, when the integrator is built. An ansatz that
declares no requirement is accepted.
"""
check_ansatz(::LagrangianPDEProblem, ::SpaceTimeAnsatz) = nothing

"""
    internal_variables(method::SpaceTimeGalerkin, problem)

The coupling's own state of a step, which the ecosystem's `copy_internal_variables!` fills after
every step.
"""
function GeometricIntegratorsBase.internal_variables(method::SpaceTimeGalerkin,
        problem::LagrangianPDEProblem)
    return coupling_internal(coupling(method), ansatz(method), problem)
end

"""
    CouplingData

The coupling's block of the slab cache.

A coupling fixes how the free coefficients of a slab are laid out, adds terms to the residual, may
transform the field, and may carry unknowns of its own between the coefficients and behind them.
The block carries the coupling itself, in a field `coupling`, and what the coupling keeps between
slabs — its datum, its unknowns, the tables its residual term evaluates and the scratch of that
evaluation. It is built once, when the cache is built, and its type is a parameter of the cache.
Every function of the coupling that runs within a step dispatches on the block.
"""
abstract type CouplingData end

coupling(block::CouplingData) = block.coupling

"""
    NoCouplingData{C}

The block of a coupling `C` that keeps no data of its own: it carries the coupling alone, and has
nothing to guess, to update or to copy.
"""
struct NoCouplingData{C <: SlabCoupling} <: CouplingData
    coupling::C
end

"""
    coupling_data(coupling, ansatz, problem, ST)

The coupling's block of the slab cache, built once for each cache an integrator builds. A
coupling that keeps no data of its own gets a [`NoCouplingData`](@ref).
"""
function coupling_data(coupling::SlabCoupling, ::SpaceTimeAnsatz, ::LagrangianPDEProblem,
        ::Type{ST}) where {ST}
    return NoCouplingData(coupling)
end

"""
    coupling_data_type(coupling, ansatz, problem, ST)

The type of [`coupling_data`](@ref)`(coupling, ansatz, problem, ST)`, computed without building the
block, because the ecosystem asserts the cache's type on every lookup.
"""
function coupling_data_type(
        coupling::SlabCoupling, ::SpaceTimeAnsatz, ::LagrangianPDEProblem,
        ::Type{ST}) where {ST}
    return NoCouplingData{typeof(coupling)}
end

"""
    free_rows(coupling, ansatz)

The number of free time rows of the slab: the rows of the coefficient array that the solver
determines, the time index running fastest over the coefficient part of the solver's vector.

Every coupling declares its own: one that fixes the bottom row of the coefficient array leaves
`Nt - 1` free rows, and one that imposes the initial condition weakly leaves all `Nt`.
"""
function free_rows end

"""
    coupling_unknowns(coupling, ansatz, problem)

The number of the coupling's extra unknowns: the entries of the solver's vector that follow the
coefficients.
"""
coupling_unknowns(::SlabCoupling, ::SpaceTimeAnsatz, ::LagrangianPDEProblem) = 0

"""
    coupling_term!(b, x, data, cache, ansatz, problem)

The coupling's own part of the residual, from its block `data`: its terms on the free rows the
interior weak form already carries, and its own equations after them.

There is no default: a coupling whose residual has no term of its own declares its no-op.
"""
function coupling_term! end

"""
    coupling_guess!(data, cache, ansatz, problem, sol)

The coupling's initial guess of its unknowns, once per slab.
"""
coupling_guess!(::NoCouplingData, cache, ansatz, problem, sol) = nothing

"""
    coupling_update!(data, x, cache, ansatz, problem)

Read the coupling's state out of the solved slab: its unknowns in the solver's vector, and what it
hands on to the next slab.
"""
coupling_update!(::NoCouplingData, x, cache, ansatz, problem) = nothing

"""
    copy_coupling_data!(cache_data, data)

Copy the coupling's datums from the cache of the problem's element type into the cache the solver
works in.
"""
copy_coupling_data!(::NoCouplingData, ::NoCouplingData) = nothing

"""
    copy_ansatz_data!(cache_data, data)

Copy what the ansatz block keeps outside the solver's vector — the parameters it holds fixed — from
the cache of the problem's element type into the cache the solver works in, where the solver
evaluates at another element type.

An ansatz whose every unknown is a row of the solver's vector keeps nothing here, and the default
does nothing; a network in `:last_layer` mode frees its output weights alone and leaves its hidden
layer in the block, which the block of another element type does not inherit.
"""
copy_ansatz_data!(cache_data, data) = nothing

"""
    has_affine_step(ansatz)

Whether the ansatz's step is affine in its unknowns, which the direct linear solve
(`linear_solver = true`) needs. An ansatz linear in its coefficients has one; a
[`NetworkAnsatz`](@ref) has one in `:last_layer` mode alone, whose free output weights enter the
step affinely while its hidden layer is data, and not in `:all` mode, where Newton determines every
layer.
"""
has_affine_step(a) = is_linear_in_coefficients(a)

"""
    held_parameters(block)

The parameters the block's step holds fixed: the ones it reads and never frees, on which the step's
Jacobian therefore depends. An ansatz whose every unknown is a row of the solver's vector holds
none, and the default is the empty range.
"""
held_parameters(block) = 1:0

"""
    bottom_datum(data)

The bottom row of the coefficient array that the coupling fixes, of size `(Nx, D)`, or `nothing`
for a coupling whose free rows are all `Nt` rows.
"""
bottom_datum(::NoCouplingData) = nothing

"""
    transform_field!(u, v, w, data, block, t̂, x, h, problem)

The coupling's transform of the field, applied to the ansatz's field `u` and its derivatives
`v = ∂ₜu` and `w = ∂ₓu` at the points `(t̂[q], x[r])` of the slab, as `u[q, r, d]`, in place. `t̂` is
the normalised time of the slab, so the physical-time derivative of a term `ℓ(t̂, x)` is
`∂_{t̂}ℓ / h`. `data` is the coupling's block and `block` the ansatz's, so that a transform that is
not a function of the point alone — one that projects the field, for instance — reads the
parameters the step is solving for.

The core applies it wherever it evaluates the field: in the residual, at the nodes of the slab's
quadrature, and at the top of the slab, in the trace and in the solution. The default leaves the
field as the ansatz gives it; a coupling that lifts the field adds its lift here.
"""
transform_field!(u, v, w, ::CouplingData, block, t̂, x, h, problem) = nothing

"""
    coupling_internal(coupling, ansatz, problem)

The coupling's own state of a step: the entries of the solution step's `internal` named tuple, which
the ecosystem's `copy_internal_variables!` fills after every step. A coupling that carries nothing
between steps declares no entry.
"""
coupling_internal(::SlabCoupling, ::SpaceTimeAnsatz, ::LagrangianPDEProblem) = NamedTuple()

"""
    check_coupling(problem, coupling, ansatz)

Reject a coupling that the ansatz cannot support, when the integrator is built.
"""
check_coupling(::LagrangianPDEProblem, ::SlabCoupling, ::SpaceTimeAnsatz) = nothing

"""
    slab_bottom!(cache, data, problem, ansatz, sol)

Fix the coupling's datum of the slab, in its block `data`.

A coupling implements this for the two cases it distinguishes: the first slab of a run, where the
datum comes from the problem's initial condition, and every later slab, where it is what the
previous slab carried out. The cache counts its steps, so `cache.steps` says which case this is.
"""
function slab_bottom! end

"""
    SpaceTimeGalerkinCache{ST, AD, CD}

The cache of the slab integrator.

`x` is the nonlinear solver's vector: the free coefficients of the slab, laid out component-major
with the time index fastest — the entry of free row `a ∈ 1:Nf`, space function `j` and component `d`
is `a + (j - 1) * Nf + (d - 1) * Nf * Nx`, with `Nf` the coupling's free-row count — and then the
coupling's own unknowns, in the layout of the coupling's block.

`u`, `v` and `w` hold the field and its derivatives at the points of the slab's quadrature, and
`du`, `dv` and `dw` the density's derivatives there; `trace_u`, `trace_v` and `trace_w` hold the
trace at the top of the last slab. `iterations`, `residuals`, `initial_residuals` and `converged`
record the nonlinear solve of every step: its iterate count, its final residual `‖F(x)‖₂`, its
initial residual `r₀ = ‖F(x₀)‖₂` and whether the step converged. The direct linear solve records its
two solves, the first and the refinement step, as two iterates. `steps` counts the steps taken,
which is what tells the coupling and the guess whether the slab is the run's first.

`linear_solver` holds the factorised Jacobian of the direct linear solve, a
`GeometricSolvers.LinearSolver`, in the cache of the problem's element type from its first
factorisation on; it is `nothing` before, and in every cache of another element type. Its type is
known only at run time, so the step reads it through a function barrier.

`ansatz` is the ansatz's block, of type `AD`, which holds what the ansatz keeps of a slab, and
`coupling` the coupling's block, of type `CD`.
"""
mutable struct SpaceTimeGalerkinCache{ST, AD, CD <: CouplingData} <: IntegratorCache{ST}
    x::Vector{ST}
    u::Array{ST, 3}
    v::Array{ST, 3}
    w::Array{ST, 3}
    du::Array{ST, 3}
    dv::Array{ST, 3}
    dw::Array{ST, 3}
    trace_u::Matrix{ST}
    trace_v::Matrix{ST}
    trace_w::Matrix{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    factorisations::Int
    linear_held::Vector{ST}
    linear_rhs::Vector{ST}
    linear_zero::Vector{ST}
    linear_solver::Union{Nothing, GeometricSolvers.LinearSolver}
    ansatz::AD
    coupling::CD
end

function Cache{ST}(problem::LagrangianPDEProblem,
        method::SpaceTimeGalerkin; kwargs...) where {ST}
    check_method(problem, method)
    a = ansatz(method)
    slab = ansatz_data(a, problem, ST)
    tnodes, xnodes = quadrature_points(slab)
    qt = length(tnodes)
    qx = length(xnodes)
    D = components(problem)
    nfree = total_free_coefficients(method, problem)
    nlin = method.linear_solver ? nfree : 0
    nheld = method.linear_solver ? length(held_parameters(slab)) : 0
    return SpaceTimeGalerkinCache{ST, typeof(slab),
        coupling_data_type(coupling(method), a, problem, ST)}(
        zeros(ST, nfree),
        zeros(ST, qt, qx, D),
        zeros(ST, qt, qx, D),
        zeros(ST, qt, qx, D),
        zeros(ST, qt, qx, D),
        zeros(ST, qt, qx, D),
        zeros(ST, qt, qx, D),
        zeros(ST, qx, D),
        zeros(ST, qx, D),
        zeros(ST, qx, D),
        Int[],
        ST[],
        ST[],
        Bool[],
        0,
        0,
        zeros(ST, nheld),
        zeros(ST, nlin),
        zeros(ST, nlin),
        nothing,
        slab,
        coupling_data(coupling(method), a, problem, ST))
end

@inline function CacheType(ST, problem::LagrangianPDEProblem, method::SpaceTimeGalerkin)
    return SpaceTimeGalerkinCache{ST, ansatz_data_type(ansatz(method), problem, ST),
        coupling_data_type(coupling(method), ansatz(method), problem, ST)}
end

"""
    cache(int::GeometricIntegrator, ST)
    cache(int::GeometricIntegrator)

The slab cache at element type `ST`, and at the problem's own element type.

The ecosystem's accessor takes the element type as a value, which the compiler cannot specialise on,
so the type assertion of the cache dictionary rebuilds the cache's type at every lookup. These two
methods take it as a type parameter, which lets that assertion fold away. The lookup then adds no
allocation to one slab's residual evaluation, except for a [`NetworkAnsatz`](@ref): the type of its
block names the type of a parameter set, which `ansatz_data_type` builds to read that type, and the
compiler keeps the build in every lookup. The transform of [`HardConstraintLifting`](@ref)
allocates on its own: it calls the problem's boundary function at every time node of the slab, and
it builds its scratch arrays for a coefficient ansatz at every call.
"""
@inline function cache(
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem}, ::Type{ST}) where {ST}
    return int.caches[ST]
end

@inline function cache(
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem{T}}) where {T}
    return cache(int, T)
end

nlsolution(cache::SpaceTimeGalerkinCache) = cache.x

function Base.show(io::IO, cache::SpaceTimeGalerkinCache{ST}) where {ST}
    print(io, "SpaceTimeGalerkinCache{$ST} with $(length(cache.x)) free coefficients")
end

"""
    reset!(cache::SpaceTimeGalerkinCache)

Clear the state a run leaves in the cache: the step counter, which is what tells the coupling and
the guess whether the slab is the run's first, the counter of linear-solver factorisations, at zero
of which the next step factorises again, and the per-step records of the nonlinear solve. The held
linear solver stays, and the next factorisation writes into it.

A run starts at the problem's initial data, so a cache that still counted the previous run's steps
would hand that run's last top row to the new first slab as its bottom datum.
"""
function reset!(c::SpaceTimeGalerkinCache)
    c.steps = 0
    c.factorisations = 0
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.converged)
    return nothing
end

"""
    factorisations(cache::SpaceTimeGalerkinCache)
    factorisations(int::GeometricIntegrator)

The number of Jacobian factorisations computed by the direct linear solver since the last `reset!`
of the cache, which is one per run whose guess leaves the parameters the step holds fixed unchanged,
and one more at every step whose guess has moved them.
"""
factorisations(c::SpaceTimeGalerkinCache) = c.factorisations
function factorisations(int::GeometricIntegrator{
        <:SpaceTimeGalerkin, <:LagrangianPDEProblem})
    return factorisations(cache(int))
end

"""
    solve_stats(cache::SpaceTimeGalerkinCache)

The records of the nonlinear solves of the steps taken, as the named tuple
`(; iterations, residuals, initial_residuals, converged)`, one entry per step.
"""
function solve_stats(c::SpaceTimeGalerkinCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, converged = c.converged)
end

"""The solver index of the free coefficient of free row `a`, space function `j`, component `d`."""
@inline function free_index(a::Integer, j::Integer, d::Integer, nf::Integer, nx::Integer)
    return a + (j - 1) * nf + (d - 1) * nf * nx
end

"""
    slab_residual!(cache, x, problem, nf, sol)

The interior weak form of the slab that the solver's vector `x` describes, in the ansatz's block:
the ansatz's field at the nodes of the slab's quadrature, with the coupling's fixed bottom row and
its transform of the field, the density's derivatives there, the problem's forcing added to
`∂L/∂u`, and their weak form.

The forcing is read at each node's absolute time, `slab_start(problem, sol) + h·t̂`, so `sol` is
read only where the problem has a forcing: an unforced residual reads no time and takes
`sol = nothing`.
"""
function slab_residual!(
        c::SpaceTimeGalerkinCache, x::AbstractVector, problem::LagrangianPDEProblem,
        nf::Integer, sol)
    h = timestep(problem)
    slab_field!(c.u, c.v, c.w, c.ansatz, x, bottom_datum(c.coupling), nf, h)
    tnodes, xnodes = quadrature_points(c.ansatz)
    transform_field!(c.u, c.v, c.w, c.coupling, c.ansatz, tnodes, xnodes, h, problem)
    density_derivatives!(c.du, c.dv, c.dw, problem.density, c.u, c.v, c.w,
        parameters(problem); xnodes = xnodes)
    if problem.forcing !== nothing
        add_forcing!(c.du, problem, slab_start(problem, sol), tnodes, xnodes)
    end
    slab_weak_form!(c.ansatz, c.du, c.dv, c.dw, h)
    return nothing
end

# The forcing added to `∂L/∂u`, indexed `[q, r, d]`, at the slab's quadrature node `(t̂_q, x_r)`,
# whose absolute time is `t₀ + h·t̂_q`. The forcing is called once per node, for every component.
function add_forcing!(du::AbstractArray{<:Any, 3}, problem::LagrangianPDEProblem, t₀,
        tnodes::AbstractVector, xnodes::AbstractVector)
    h = timestep(problem)
    for r in axes(du, 2)
        for q in axes(du, 1)
            f = forcing_value(problem, t₀ + h * tnodes[q], xnodes[r])
            for d in axes(du, 3)
                du[q, r, d] += forcing_component(problem, f, d)
            end
        end
    end
    return nothing
end

"""
    residual!(b, x, sol, params, int)

The nonlinear residual of one slab step, in the solver's own layout: one equation per free
coefficient, ordered as the solver's vector is, and after them the coupling's own equations.

The equations of the free coefficients are the interior weak form tested against the basis
functions that the slab's free rows carry, and the coupling adds its own terms to them.
"""
function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem}) where {ST}
    data = cache(int)
    c = cache(int, ST)
    copy_coupling_data!(c.coupling, data.coupling)
    copy_ansatz_data!(c.ansatz, data.ansatz)
    a = ansatz(method(int))
    p = problem(int)
    nf = free_rows(coupling(c.coupling), a)
    slab_residual!(c, x, p, nf, sol)
    free_residual!(b, c.ansatz, nf)
    coupling_term!(b, x, c.coupling, c, a, p)
    return nothing
end

"""
    update!(sol, params, x, int)

Write the solution of the slab into `sol`, keep its trace, and let the coupling read what it hands
on to the next step.
"""
function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem}) where {ST}
    c = cache(int, ST)
    a = ansatz(method(int))
    p = problem(int)
    slab_residual!(c, x, p, free_rows(coupling(c.coupling), a), sol)
    keep_top!(c.ansatz)
    assign!(sol.u, sol.v, sol.w, c, p)
    coupling_update!(c.coupling, x, c, a, p)
    c.steps += 1
    return nothing
end

# The field at the top of the slab, `t̂ = 1`, at the points of `evaluation`, with the coupling's
# transform: `u`, `v` and `w` are indexed `[i, d]`, a row per point.
function top_field!(u::AbstractMatrix, v::AbstractMatrix, w::AbstractMatrix,
        c::SpaceTimeGalerkinCache{ST}, evaluation, problem::LagrangianPDEProblem) where {ST}
    h = timestep(problem)
    top_values!(u, v, w, c.ansatz, evaluation, h)
    n, D = size(u)
    transform_field!(reshape(u, 1, n, D), reshape(v, 1, n, D), reshape(w, 1, n, D),
        c.coupling, c.ansatz, (one(ST),), evaluation_points(evaluation), h, problem)
    return nothing
end

"""
    trace!(cache, problem)

The trace `(u, v, w)` at the top of the slab at the nodes of the space quadrature, component-major,
into the cache's three trace matrices, with a row per node of the space rule.
"""
function trace!(c::SpaceTimeGalerkinCache, problem::LagrangianPDEProblem)
    top_field!(c.trace_u, c.trace_v, c.trace_w, c, trace_evaluation(c.ansatz), problem)
    return nothing
end

"""
    assign!(u, v, w, cache, problem)

The solution and its two derivatives at the top of the slab, on the output grid, component-major,
and beside them the trace `(u, v, w)` at the nodes of the space quadrature, which [`trace!`](@ref)
fills. Both come from one evaluation of the top of the slab, at two sets of points.
"""
function assign!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        c::SpaceTimeGalerkinCache, problem::LagrangianPDEProblem)
    D = size(c.trace_u, 2)
    n = length(u) ÷ D
    top_field!(reshape(u, n, D), reshape(v, n, D), reshape(w, n, D), c,
        output_evaluation(c.ansatz), problem)
    trace!(c, problem)
    return nothing
end

"""
    top_trace(cache::SpaceTimeGalerkinCache)

The trace `(u, v, w)` at the top of the last slab, at the nodes of the space quadrature,
component-major.
"""
function top_trace(c::SpaceTimeGalerkinCache{ST}) where {ST}
    return (u = vec(c.trace_u), v = vec(c.trace_v), w = vec(c.trace_w))
end

"""
    step_converged(residual, initial_residual, options)

Whether a step's nonlinear solve converged: `residual ≤ f_abstol + f_reltol · initial_residual`,
with the tolerances of the solver's `options`. The relative term counts only for a finite
`initial_residual`, as in SimpleSolvers' own residual test, so the bound is finite and a residual
of `Inf` or `NaN` never converges.
"""
function step_converged(residual, initial_residual, options)
    relative = isfinite(initial_residual) ? options.f_reltol * initial_residual :
               zero(residual)
    return residual ≤ options.f_abstol + relative
end

"""
    guess_residual(options, x, sol, params, int)

The norm of a step's residual at its guess `x`, evaluated before the solve where the solver's
status does not carry it.

A GeometricSolvers solver, whose `options` are a `GeometricSolvers.Options`, reports the residual
norm at the iterate it returns and none at the guess: the residual is evaluated once at `x`, and
its Euclidean norm `‖F(x)‖₂` returned. A SimpleSolvers solver keeps the initial residual in its
state, so no residual is evaluated, and the answer is `nothing`.
"""
guess_residual(options, x, sol, params, int) = nothing

function guess_residual(::GeometricSolvers.Options, x, sol, params, int)
    b = similar(x)
    residual!(b, x, sol, params, int)
    return norm(b)
end

"""
    record_step!(cache, status, state, r₀, options)

Push the record of one solved step into the cache: the iterations, the residual, the initial
residual, and the verdict of [`step_converged`](@ref) under the solver's `options`.

The type of `options` chooses the record, as in [`guess_residual`](@ref). A SimpleSolvers status
gives the residual as `rfₐ`, its `state` the initial residual. Under a `GeometricSolvers.Options`
the residual is the status's `fnorm`, the initial residual `r₀`, the norm at the guess. The verdict
is the package's rule on the two norms, whatever GeometricSolvers' return code: its `SUCCESS` also
ends a solve on a step or a rate test; its residual test is `fnorm ≤ max(f_abstol, f_reltol · r₀)`.
"""
function record_step!(c, status, state, r₀, options)
    residual, initial = step_norms(options, status, state, r₀)
    push!(c.iterations, status.iterations)
    push!(c.residuals, convert(eltype(c.residuals), residual))
    push!(c.initial_residuals, convert(eltype(c.initial_residuals), initial))
    push!(c.converged, step_converged(last(c.residuals), last(c.initial_residuals), options))
    return nothing
end

step_norms(options, status, state, r₀) = (status.rfₐ, initial_residual(state))
step_norms(::GeometricSolvers.Options, status, state, r₀) = (status.fnorm, r₀)

"""
    factorise_held(held, J, method)

The linear solver of the matrix `J`: a new `GeometricSolvers.LinearSolver` of the linear `method`
where `held` is `nothing`, and otherwise `held` with `J` factorised into its buffers by
`GeometricSolvers.refactorize!!`, whose result replaces `held`, which is not to be used again.
"""
function factorise_held(::Nothing, J::AbstractMatrix, method)
    return GeometricSolvers.init(GeometricSolvers.LinearProblem(J), method)
end

function factorise_held(held::GeometricSolvers.LinearSolver, J::AbstractMatrix, method)
    return GeometricSolvers.refactorize!!(held, J)
end

"""
    direct_solve!(x, lsolver, rhs)

One solve of the direct linear step with the factorised Jacobian `J` of `lsolver`:
`x ← x - J⁻¹ rhs`. The status of the solve is not read: a singular or non-finite solve gives a
solution of `NaN`s, whose residual records the step as not converged and whose state ends the run.

The function is the barrier behind which the type of `lsolver`, which the cache's field does not
fix, is known. Its arguments are arrays already, so the call at run time boxes nothing.
"""
function direct_solve!(x::AbstractVector, lsolver::GeometricSolvers.LinearSolver,
        rhs::AbstractVector)
    y, _ = GeometricSolvers.solve!(lsolver, rhs)
    x .-= y
    return nothing
end

"""
    integrate_step!(sol, history, params, int)

One slab: the coupling fixes its datum, the initial guess fills the solver's vector, the
integrator's nonlinear solver (or, when `method.linear_solver` is `true`, two solves of
[`direct_solve!`](@ref) with the held factorisation of the Jacobian at zero, in the linear method
that [`direct_method`](@ref) gives the ansatz: the solve from zero, `x = -J⁻¹ F(0)`, and one step of
iterative refinement, `x ← x - J⁻¹ F(x)`) solves the slab, the cache records the solve, and the
update writes the solution, the trace and the data the next slab starts from.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem})
    c = cache(int)
    m = method(int)
    slab_bottom!(c, c.coupling, problem(int), ansatz(m), sol)
    initial_guess!(sol, history, params, int)
    if m.linear_solver
        x = nlsolution(int)
        s = solver(int)
        residual!(c.linear_rhs, x, sol, params, int)
        r₀ = norm(c.linear_rhs)
        held = held_parameters(c.ansatz)
        if c.factorisations == 0 || held != c.linear_held
            J = jacobian_of((b, z) -> residual!(b, z, sol, params, int), c.linear_zero,
                length(c.linear_zero))
            c.linear_solver = factorise_held(
                c.linear_solver, J, direct_method(ansatz(m), eltype(x)))
            c.factorisations += 1
            copyto!(c.linear_held, held)
        end
        residual!(c.linear_rhs, c.linear_zero, sol, params, int)
        fill!(x, zero(eltype(x)))
        direct_solve!(x, c.linear_solver, c.linear_rhs)
        residual!(c.linear_rhs, x, sol, params, int)
        direct_solve!(x, c.linear_solver, c.linear_rhs)
        residual!(c.linear_rhs, x, sol, params, int)
        rfₐ = norm(c.linear_rhs)
        push!(c.iterations, 2)
        push!(c.residuals, convert(eltype(c.residuals), rfₐ))
        push!(c.initial_residuals, convert(eltype(c.initial_residuals), r₀))
        push!(c.converged,
            step_converged(last(c.residuals), last(c.initial_residuals), config(s)))
        update!(sol, params, x, int)
        return nothing
    end
    x = nlsolution(int)
    s = solver(int)
    r₀ = guess_residual(config(s), x, sol, params, int)
    status = solve_with_status!(x, s, solverstate(int), (sol, params, int))
    check_solver_status(status, int)
    record_step!(c, status, solverstate(int), r₀, config(s))
    update!(sol, params, x, int)
    return nothing
end

"""
    nunknowns(ansatz, coupling, problem)

The number of the ansatz's own unknowns of one slab: the entries of the solver's vector that precede
the coupling's.

A tensor B-spline ansatz has one unknown per free row of its coefficient array, per space function
and per component, so its count is

```julia
nunknowns(ansatz::TensorBSplineAnsatz, coupling, problem) =
    free_rows(coupling, ansatz) * nspace_functions(ansatz) * components(problem)
```

with the coupling that leaves the free rows and the problem that fixes the component count in scope.
An ansatz that keeps its unknowns as a parameter vector declares its own count instead; a
[`NetworkAnsatz`](@ref) has one per parameter its mode frees.
"""
function nunknowns(ansatz::TensorBSplineAnsatz, coupling::SlabCoupling,
        problem::LagrangianPDEProblem)
    return free_rows(coupling, ansatz) * nspace_functions(ansatz) * components(problem)
end

"""
    slab_unknowns(ansatz, coupling, problem)

The size of one slab's nonlinear system: one equation per unknown of the ansatz, and one per unknown
the coupling adds after them.
"""
function slab_unknowns(ansatz, coupling, problem)
    nunknowns(ansatz, coupling, problem) + coupling_unknowns(coupling, ansatz, problem)
end

"""
    total_free_coefficients(method, problem)

The size of one slab's nonlinear system: one equation per unknown of the ansatz, and one per unknown
the coupling adds after them.
"""
function total_free_coefficients(method::SpaceTimeGalerkin, problem::LagrangianPDEProblem)
    return slab_unknowns(ansatz(method), coupling(method), problem)
end
