"""
    SpaceTimeAnsatz

Abstract type of a space-time ansatz of one slab.

A slab is the space-time strip that one time step spans, `[t_n, t_{n+1}] × xspan`. The ansatz
carries it in the normalised time coordinate `t̂`, where it is the rectangle `[0, 1] × xspan`.

An ansatz discretises the field `u` and its derivatives `v = ∂ₜu` and `w = ∂ₓu` on the slab, and
gives the integrator the basis functions and the Jacobian from which it assembles the residual. It
is not a method: a [`SpaceTimeMethod`](@ref), such as [`SpaceTimeGalerkin`](@ref), holds one.
"""
abstract type SpaceTimeAnsatz end

"""
    SpaceTimeMethod

Abstract type of a space-time method: an integrator that advances one slab per step, with an
[`SpaceTimeAnsatz`](@ref) inside.

It is a `GeometricMethod`, so `GeometricIntegrator(problem, method)` accepts it, and
[`integrate`](@ref) takes one.
"""
abstract type SpaceTimeMethod <: GeometricMethod end

# A slab is advanced from its bottom trace alone, so there is no past to extrapolate to: the history
# states of the solution step hold the initial data, which `NoExtrapolation` copies into them.
default_extrapolation(::SpaceTimeMethod) = NoExtrapolation()

"""
    default_options(method::SpaceTimeMethod, problem)

The solver options of a space-time method: GeometricIntegratorsBase's `default_options`,
`min_iterations = 1`, `f_abstol = 8 eps(T)` and `f_reltol = 0`, with `T` the element type of the
problem, and for a method that [`has_roundoff_bound`](@ref) nothing else.

A step of a slab or of the box scheme ends at the round-off of its residual, which lies above
`8 eps(T)` and scales with the residual's terms: with the state, and with the mesh. Such a step
converges at the [`roundoff_bound`](@ref) of its residual, which the convergence rule of
[`integrate`](@ref) adds to the tolerances and which the solve stops at: `eps(T) ‖m‖₂`, with `m`
the componentwise bound of a running error analysis of one evaluation of the residual at the
step's guess. The bound is a first-order estimate of the error source, not a value fitted to a
measurement. `scripts/roundoff_bound.jl` measures the largest ratio of a step's residual floor to
its bound, in `Float64` / `Float32`:

| family | largest floor / bound |
|:--|:--|
| a slab of a [`TensorBSplineAnsatz`](@ref) | `0.018` / `0.021` |
| its direct linear solve | `0.023` / `0.034` |
| a slab of a [`SymbolicAnsatz`](@ref) | `0.0053` / `0.0078` |
| the [`BoxScheme`](@ref) | `0.12` / `0.11` |

on these cases, each problem at its default parameters unless a scale is named (Julia 1.13.5,
GeometricIntegratorsBase 0.8.1, GeometricSolvers 0.1.9):

  - a [`TensorBSplineAnsatz`](@ref) slab: `Wave`, `VectorWave` and sine-Gordon at
    `timestep = xstep = 0.05`, three to five steps, `degree = 2`, `ncells = (2, 20)` and `n = 3`,
    under [`CoefficientRestriction`](@ref); sine-Gordon with a free `x` boundary at
    `ncells = (2, 2)`, `(2, 4)` and `(2, 8)` under
    [`WeakInitialAndBoundaryConditions`](@ref)`(multiplier_basis = :bspline)`, three steps; and
    `Wave` on `[0, 1]` with its initial and boundary data multiplied by `s` from `1` to `1e4`, at
    `xstep = 0.25` and `ncells = (2, 4)`, three steps, with and without the direct linear solve;
  - the direct linear solve: also `Wave` and `VectorWave` at `timestep = 0.05` and
    `xstep = 0.25`, five steps, `ncells = (2, 4)`;
  - a [`SymbolicAnsatz`](@ref) slab: a scalar and a two-component travelling wave on `[0, 2π]` at
    `xstep = π/10`, five steps of `4π`, under [`WeakInitialAndBoundaryConditions`](@ref);
  - the [`BoxScheme`](@ref): `Wave`, `VectorWave` and sine-Gordon on `[0, 1]` at
    `timestep = xstep = 0.05`, four steps; `Wave` with its data multiplied by `s` from `1` to
    `1e4`; and `Wave` at `timestep = 0.05` with `xstep` from `0.05` to `0.0025`.

Every step of these cases converges at the defaults, in both types. The bound belongs to the
defaults: a caller who names an `f_abstol` or an `f_reltol` other than these is solved and judged
by those tolerances alone, without the bound (see [`roundoff_bounded`](@ref)). Every other space-time method,
which has no such floor, keeps `f_abstol = 8 eps(T)` and solves at `f_reltol = √eps(T)`: a step
stops at `√eps(T)` of its initial residual. A family that needs other options, such as the
fixed-boundary network, overrides this method.
"""
function default_options(method::SpaceTimeMethod, problem::GeometricProblem)
    defaults = invoke(
        default_options, Tuple{GeometricMethod, GeometricProblem}, method, problem)
    has_roundoff_bound(method) && return defaults
    return merge(defaults, (f_reltol = sqrt(eps(datatype(problem))),))
end

"""
    default_tolerances(method, problem)

The `(f_abstol, f_reltol)` that the solver of `method` on `problem` holds when the caller names
neither: those of [`default_options`](@ref). A family whose defaults hand a tolerance on as
`nothing`, for its `initsolver` to resolve, overrides this method with the resolved value.
"""
function default_tolerances(method::SpaceTimeMethod, problem::GeometricProblem)
    defaults = default_options(method, problem)
    return (defaults.f_abstol, defaults.f_reltol)
end

"""
    has_roundoff_bound(method)

Whether a step of `method` converges at the [`roundoff_bound`](@ref) of its residual, beside its
solver's tolerances: a slab of a [`TensorBSplineAnsatz`](@ref), with its direct linear solve, a
slab of a [`SymbolicAnsatz`](@ref), of a [`FixedBoundaryNetwork`](@ref) or of a
[`SpatialELMAnsatz`](@ref), the [`BoxScheme`](@ref), [`EulerBoxScheme`](@ref),
[`GaussLegendreMRK`](@ref), [`LobattoIIIAIIIBMRK`](@ref), a [`MethodOfLines`](@ref) and a
[`TangentBubbleMethod`](@ref), whose steps end at a floor of the residual that scales with its
terms. Every other method answers `false`. A step of such a method converges at the bound only at
the default tolerances, by [`roundoff_bounded`](@ref).
"""
function has_roundoff_bound(method::SpaceTimeMethod)
    # the types are defined after this file, and are resolved at the call; each test names a type
    # and builds none, so that the call folds and allocates nothing
    method isa BoxScheme && return true
    method isa EulerBoxScheme && return true
    method isa GaussLegendreMRK && return true
    method isa LobattoIIIAIIIBMRK && return true
    method isa ParameterStepMethod && return true
    method isa SpaceTimeGalerkin || return false
    a = ansatz(method)
    return a isa TensorBSplineAnsatz || a isa SymbolicAnsatz ||
           a isa FixedBoundaryNetwork ||
           a isa SpatialELMAnsatz
end

"""
    SlabCoupling

Abstract type of a coupling of one slab.

A coupling adds the terms that the interior weak form alone does not enforce: the initial
condition, the boundary conditions, or both.
"""
abstract type SlabCoupling end

"""
    SlabInitialGuess

Abstract type of an initial guess of one slab: [`Continuation`](@ref) or [`FitTo`](@ref).

The initial guess is one of three roles of the construction of a guess. The other two have types of
their own, so that a value of the wrong role is refused where it is given: a [`SlabTarget`](@ref)
is what a [`FitTo`](@ref) fits, and a [`SlabFitMethod`](@ref) is how it fits.
"""
abstract type SlabInitialGuess end

"""
    SlabTarget

Abstract type of a target of a [`FitTo`](@ref): the function on the slab that the ansatz is fitted
to. The targets of the package are [`InitialCondition`](@ref), [`PreviousSlab`](@ref),
[`ExactSolution`](@ref) and [`TargetFunction`](@ref).
"""
abstract type SlabTarget end

"""
    SlabFitMethod

Abstract type of a fit method of a [`FitTo`](@ref): the way the ansatz is brought to a target. The
package ships [`Projection`](@ref).
"""
abstract type SlabFitMethod end
