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
`Newton`: any other value is refused with an `ArgumentError`.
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

"""The `Newton` with its linear solve and optional Jacobian replaced, and every other field kept."""
function rebuild_newton(m::GeometricSolvers.Newton, linsolve, jacobian = m.jacobian)
    return GeometricSolvers.Newton(linsolve, m.globalization, jacobian, m.refinement,
        m.regularization, m.reuse, m.best, m.keep_factor, m.update)
end

# Attach colored sparse AD for methods with a structural sparsity pattern when the caller leaves
# `newton.jacobian === nothing`, and upgrade a `Float64` `LUFactorization()`, the default's or the
# caller's, to `UMFPACKFactorization()` where `GeometricSolvers` accepts a sparse factor without
# dense fallback.
function with_sparse_solver(newton::GeometricSolvers.Newton, method::SpaceTimeMethod,
        caches::CacheDict, linear_solver_method, ::Type{T}) where {T}
    newton.jacobian === nothing || return newton
    P = slab_sparsity_pattern(method, caches)
    P === nothing && return newton
    jac = AutoSparse(AutoForwardDiff();
        sparsity_detector = KnownJacobianSparsityDetector(P),
        coloring_algorithm = GreedyColoringAlgorithm())
    linsolve = if T === Float64 && linear_solver_method === nothing &&
                  newton.linsolve isa GeometricSolvers.LUFactorization{Nothing} &&
                  iszero(newton.regularization) &&
                  !(newton.globalization isa GeometricSolvers.LevenbergMarquardt)
        GeometricSolvers.UMFPACKFactorization()
    else
        newton.linsolve
    end
    return rebuild_newton(newton, linsolve, jac)
end

"""
    initsolver(solvermethod::GeometricSolvers.Newton, method::SpaceTimeMethod, caches, p;
        linear_solver_method = nothing, kwargs...)

The solver of a slab or of the box scheme for a GeometricSolvers `Newton`: the caller's
`linear_solver_method`, a `GeometricSolvers.LinearMethod`, replaces the method's `linsolve` first,
and an `SVDFactorization` with no cut of its own then takes the method's [`newton_cut`](@ref) at
the element type of the unknowns. When `jacobian === nothing` and [`slab_sparsity_pattern`](@ref)
supplies a structural `SparseMatrixCSC{Bool, Int}`, colored forward-mode AD (`AutoSparse`) is
attached, and a `Float64` `LUFactorization()` is upgraded to `UMFPACKFactorization()`, whether it
is the default's or the caller's (`LUFactorization()` on `Float32` and `BigFloat` keeps pivoted
dense LU with colored sparse AD). A `linear_solver_method`, an `SVDFactorization()`, a nonzero
`regularization` and a `LevenbergMarquardt` globalization are kept. A caller who sets the
`jacobian` of the `Newton`, such as `AutoForwardDiff()`, keeps the dense Jacobian and the dense LU.
The other options reach the solver as they are: the family's own `initsolver` for a
GeometricSolvers method where it has one, GeometricIntegratorsBase's otherwise. A problem for which
the method has no cache reaches that `initsolver` with the caller's method, which raises the
ecosystem's `ArgumentError`. `p` is the prototype of the parameters of a step, which the solver is
typed by.

The direct linear solve of `linear_solver = true` keeps this solver too, and reads only the
tolerances of its options.
"""
function initsolver(solvermethod::GeometricSolvers.Newton, method::SpaceTimeMethod,
        caches::CacheDict, p; linear_solver_method = nothing, kwargs...)
    x = nlsolution(caches)
    newton = if ismissing(x)
        solvermethod
    else
        T = eltype(x)
        cut_newton = with_cut(with_linsolve(solvermethod, linear_solver_method),
            newton_cut(method, real(T)))
        with_sparse_solver(cut_newton, method, caches, linear_solver_method, T)
    end
    return invoke(initsolver,
        Tuple{GeometricSolvers.NonlinearMethod, typeof(method), CacheDict, Any},
        newton, method, caches, p; kwargs...)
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

# Default fallback for ansätze that declare no direct linear method.
direct_method(::SpaceTimeAnsatz, ::Type) = nothing

# The type of the slab's held `GeometricSolvers.LinearSolver`: the type that `factorise_held`
# builds on the square Jacobian `J::Matrix{T}` with the ansatz's direct method, in the cache of the
# problem's element type `T`, and `Nothing` in every other cache and for an ansatz without one.
@inline function linear_solver_type(
        a::SpaceTimeAnsatz, ::LagrangianPDEProblem{T}, ::Type{ST}) where {T, ST}
    ST === T || return Nothing
    dm = direct_method(a, T)
    return dm === nothing ? Nothing : GeometricSolvers.linear_solver_type(dm, T)
end

"""
    SpaceTimeGalerkinCache{ST, AD, CD, LS}

The cache of the slab integrator.

`x` is the nonlinear solver's vector: the free coefficients of the slab, laid out component-major
with the time index fastest — the entry of free row `a ∈ 1:Nf`, space function `j` and component `d`
is `a + (j - 1) * Nf + (d - 1) * Nf * Nx`, with `Nf` the coupling's free-row count — and then the
coupling's own unknowns, in the layout of the coupling's block.

`u`, `v` and `w` hold the field and its derivatives at the points of the slab's quadrature, and
`du`, `dv` and `dw` the density's derivatives there; `trace_u`, `trace_v` and `trace_w` hold the
trace at the top of the last slab. `iterations`, `residuals`, `initial_residuals`, `bounds` and
`converged` record the nonlinear solve of every step: its iterate count, its final residual
`‖F(x)‖₂`, its initial residual `r₀ = ‖F(x₀)‖₂`, the [`roundoff_bound`](@ref) of its residual (zero
for a method with none) and whether the step converged. The direct linear solve records its
two solves, the first and the refinement step, as two iterates. `steps` counts the steps taken,
which is what tells the coupling and the guess whether the slab is the run's first.

`residual_scratch` holds the residual buffer reused by [`guess_residual`](@ref) in the cache of the
problem's element type, and is empty in caches of other element types.

`linear_solver` holds the factorised Jacobian of the direct linear solve, of type
`Union{Nothing, LS}` with a concrete `LS`, in the cache of the problem's element type from its first factorisation on;
it is `nothing` before, and in every cache of another element type (`LS = Nothing`).

`roundoff_x` and `roundoff_b` hold the iterate and the residual of the evaluation of
[`roundoff_bound`](@ref), in the cache of element type `RunningError{T}`; they are empty in every
other cache, and take their length at the first evaluation.

`ansatz` is the ansatz's block, of type `AD`, which holds what the ansatz keeps of a slab, and
`coupling` the coupling's block, of type `CD`.
"""
mutable struct SpaceTimeGalerkinCache{ST, AD, CD <: CouplingData, LS} <: IntegratorCache{ST}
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
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    factorisations::Int
    linear_held::Vector{ST}
    linear_rhs::Vector{ST}
    linear_zero::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    linear_solver::Union{Nothing, LS}
    ansatz::AD
    coupling::CD

    # The inner constructor replaces the default positional constructor without type parameters,
    # whose `linear_solver::Union{Nothing, LS}` argument leaves `LS` unbound at `nothing`.
    function SpaceTimeGalerkinCache{ST, AD, CD, LS}(fields...) where {
            ST, AD, CD <: CouplingData, LS}
        return new{ST, AD, CD, LS}(fields...)
    end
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
    nscratch = ST === datatype(problem) ? nfree : 0
    LS = linear_solver_type(a, problem, ST)
    return SpaceTimeGalerkinCache{ST, typeof(slab),
        coupling_data_type(coupling(method), a, problem, ST), LS}(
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
        ST[],
        Bool[],
        0,
        0,
        zeros(ST, nheld),
        zeros(ST, nlin),
        zeros(ST, nlin),
        zeros(ST, nscratch),
        ST[],
        ST[],
        nothing,
        slab,
        coupling_data(coupling(method), a, problem, ST))
end

@inline function CacheType(ST, problem::LagrangianPDEProblem, method::SpaceTimeGalerkin)
    a = ansatz(method)
    return SpaceTimeGalerkinCache{ST, ansatz_data_type(a, problem, ST),
        coupling_data_type(coupling(method), a, problem, ST),
        linear_solver_type(a, problem, ST)}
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
    empty!(c.bounds)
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
`(; iterations, residuals, initial_residuals, bounds, converged)`, one entry per step.
"""
function solve_stats(c::SpaceTimeGalerkinCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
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

function _finish_update!(sol, c::SpaceTimeGalerkinCache, x::AbstractVector,
        a::SpaceTimeAnsatz, p::LagrangianPDEProblem)
    keep_top!(c.ansatz)
    assign!(sol.u, sol.v, sol.w, c, p)
    coupling_update!(c.coupling, x, c, a, p)
    c.steps += 1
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
    return _finish_update!(sol, c, x, a, p)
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
    step_converged(residual, initial_residual, bound, options)

Whether a step's nonlinear solve converged:
`residual ≤ f_abstol + f_reltol · initial_residual + bound`, with the tolerances of the solver's
`options` and the step's [`roundoff_bound`](@ref), zero for a method with none and for
tolerances that the caller names with a value other than the default (see
[`roundoff_bounded`](@ref)). The relative term
counts only for a finite `initial_residual`, and the round-off term only for a finite `bound`, so
the right side is finite and a residual of `Inf` or `NaN` never converges.
"""
function step_converged(residual, initial_residual, bound, options)
    relative = isfinite(initial_residual) ? options.f_reltol * initial_residual :
               zero(residual)
    roundoff = isfinite(bound) ? bound : zero(residual)
    return residual ≤ options.f_abstol + relative + roundoff
end

"""
    step_bound(x, sol, params, int)

The round-off bound of the step's residual at its guess `x`: the [`roundoff_bound`](@ref) for an
integrator of [`roundoff_bounded`](@ref), and zero for any other.
"""
function step_bound(x::AbstractVector{T}, sol, params, int) where {T}
    roundoff_bounded(int) || return zero(T)
    return roundoff_bound(x, sol, params, int)
end

"""
    step_residual_and_bound(x, sol, params, int) -> (r₀, β)

The initial residual norm `r₀ = ‖F(x)‖₂` and round-off bound `β` at the step's guess `x`. When
[`roundoff_bounded`](@ref) holds, both come from one `RunningError{T}` residual evaluation via
[`roundoff_residual_and_bound`](@ref); otherwise `r₀` comes from [`guess_residual`](@ref) and `β`
is `zero(T)`.
"""
function step_residual_and_bound(x::AbstractVector{T}, sol, params, int) where {T}
    roundoff_bounded(int) && return roundoff_residual_and_bound(x, sol, params, int)
    return (guess_residual(x, sol, params, int), zero(T))
end

"""
    roundoff_bounded(int)

Whether the steps of `int` converge at their round-off bound: its method
[`has_roundoff_bound`](@ref), and its solver holds the method's [`default_tolerances`](@ref).
A caller who names an `f_abstol` or an `f_reltol` other than the defaults is solved and judged by
those tolerances alone, as the caller's tolerances bind the solve; a tolerance that the caller does
not name keeps its default value, without the bound. The options keep the values and not the
keywords, so a caller who names the default values is solved at the defaults, the bound included.
"""
function roundoff_bounded(int::GeometricIntegrator)
    m = method(int)
    has_roundoff_bound(m) || return false
    options = solver(int).options
    return (options.f_abstol, options.f_reltol) == default_tolerances(m, problem(int))
end

"""
    solve_bounded!(int, sol, params, bound)

The step's solve by the integrator's solver, as `solve_step!` takes it, with the solver's
`f_abstol` raised by the step's round-off `bound` for this solve alone, through the `options` of
`GeometricSolvers.solve!`. Its residual test is then
`fnorm ≤ max(f_abstol + bound, f_reltol · r₀)`, and a step whose solve ends on it is accepted by
the rule of [`step_converged`](@ref), whose right side is the sum of the three terms. A `bound` of
zero, and a bound that is not finite, which the rule does not count, solve at the solver's own
options.
"""
function solve_bounded!(int::GeometricIntegrator, sol, params, bound)
    (iszero(bound) || !isfinite(bound)) && return solve_step!(int, sol, params)
    s = solver(int)
    options = bounded_options(s.options, bound)
    return last(GeometricSolvers.solve!(
        s, nlsolution(int), (sol, params, withoutsolver(int)); options))
end

"""
    bounded_options(options, bound)

The `GeometricSolvers.Options` `options` with `f_abstol` raised by the round-off `bound` of a
step, and every other field kept; `options` themselves where the bound is zero or not finite,
which the rule of [`step_converged`](@ref) does not count.
"""
function bounded_options(o::O, bound) where {O <: GeometricSolvers.Options}
    (iszero(bound) || !isfinite(bound)) && return o
    return O(ntuple(
        i -> fieldname(O, i) === :f_abstol ? o.f_abstol + bound : getfield(o, i),
        Val(fieldcount(O)))...)
end

_residual_scratch(::Any, x) = similar(x)
function _residual_scratch(c::SpaceTimeGalerkinCache{T}, x::AbstractVector{T}) where {T}
    return resize!(c.residual_scratch, length(x))
end

"""
    guess_residual(x, sol, params, int)

The norm of a step's residual at its guess `x`, evaluated before the solve, because the solver's
status reports the residual norm at the iterate it returns and none at the guess: the residual is
evaluated once at `x`, and its Euclidean norm `‖F(x)‖₂` returned. [`step_residual`](@ref) calls it
at the iterate of a solve that eliminates a block.
"""
function guess_residual(x, sol, params, int)
    b = _residual_scratch(cache(int), x)
    residual!(b, x, sol, params, int)
    return norm(b)
end

"""
    step_residual(prob, status, x, sol, params, int)

The norm `‖F(x)‖₂` of the whole system's residual at the iterate `x` that a solve of the problem
`prob` returns with `status`. Where `prob` is the whole system, that norm is the status's `fnorm`.
A `GeometricSolvers.BlockEliminated`, the problem of `LevenbergMarquardt(variable_projection =
true)`, reports in `fnorm` the norm of its outer equations alone, so for it the residual is
evaluated once at `x`.
"""
function step_residual(prob, status::GeometricSolvers.SolverStatus, x, sol, params, int)
    return status.fnorm
end

function step_residual(::GeometricSolvers.BlockEliminated, ::GeometricSolvers.SolverStatus,
        x, sol, params, int)
    return guess_residual(x, sol, params, int)
end

"""
    record_step!(cache, status, r, r₀, β, options)

Push the record of one solved step into the cache: the iterations, the residual, the initial
residual, the round-off bound `β`, and the verdict of [`step_converged`](@ref) under the solver's
`options`.

The iterations are the status's, the residual `r` is the whole system's norm at the returned
iterate, as [`step_residual`](@ref) gives it, the initial residual `r₀` the norm at the guess, and
`β` the [`step_bound`](@ref) at the guess. The verdict is the package's rule on these, whatever
GeometricSolvers' return code: its `SUCCESS` also ends a solve on a step or a rate test; its
residual test is `fnorm ≤ max(f_abstol + β, f_reltol · r₀)`.
"""
function record_step!(c, status::GeometricSolvers.SolverStatus, r, r₀, β, options)
    push!(c.iterations, status.iterations)
    push!(c.residuals, convert(eltype(c.residuals), r))
    push!(c.initial_residuals, convert(eltype(c.initial_residuals), r₀))
    push!(c.bounds, convert(eltype(c.bounds), β))
    push!(c.converged,
        step_converged(last(c.residuals), last(c.initial_residuals), last(c.bounds), options))
    return nothing
end

"""
    ends_run(status)

Whether a step's status ends the run before its copy: `NONFINITE` or `SINGULAR`, the codes on
which GeometricIntegratorsBase stops at every value of `on_failure`. Such a step records nothing
and updates nothing, so its state stays out of the cache's record and of the next slab's datum.
"""
function ends_run(status::GeometricSolvers.SolverStatus)
    return status.code == GeometricSolvers.NONFINITE ||
           status.code == GeometricSolvers.SINGULAR
end

"""
    direct_status(converged, residual, ::Type{T})

The status of a step of the direct linear solve, which takes two solves and no iteration of a
nonlinear solver: `SUCCESS` where the package's rule accepts the step, and `MAXITERS` otherwise,
because the two solves are all the step takes. Its iteration count is 2 and its residual norm
`residual`.
"""
function direct_status(converged::Bool, residual, ::Type{T}) where {T}
    code = converged ? GeometricSolvers.SUCCESS : GeometricSolvers.MAXITERS
    return GeometricSolvers.SolverStatus{T}(code, Int32(2), convert(T, residual), T(NaN),
        Int32(0), false, false)
end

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

The [`step_bound`](@ref) at the guess is the step's round-off bound: the solve stops at it, and
the record judges the step under it. The step returns the `GeometricSolvers.SolverStatus` of its
solve, which GeometricIntegratorsBase's run acts on: that of [`solve_bounded!`](@ref), or that of
[`direct_status`](@ref) for the direct linear solve. A step whose status is `NONFINITE` or
`SINGULAR` records nothing and updates nothing.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:SpaceTimeGalerkin, <:LagrangianPDEProblem})
    c = cache(int)
    m = method(int)
    slab_bottom!(c, c.coupling, problem(int), ansatz(m), sol)
    initial_guess!(sol, history, params, int)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol, params, int)
    if m.linear_solver
        options = solver(int).options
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
        push!(c.bounds, convert(eltype(c.bounds), β))
        push!(c.converged,
            step_converged(
                last(c.residuals), last(c.initial_residuals), last(c.bounds), options))
        # The preceding `residual!` call already evaluated `slab_residual!` at the final `x`.
        _finish_update!(sol, c, x, ansatz(m), problem(int))
        return direct_status(last(c.converged), rfₐ, eltype(c.residuals))
    end
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    rf = step_residual(solver(int).prob, status, x, sol, params, int)
    record_step!(c, status, rf, r₀, β, solver(int).options)
    update!(sol, params, x, int)
    return status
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
