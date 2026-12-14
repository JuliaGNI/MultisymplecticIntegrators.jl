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
problem, and the tolerances below in place of its own.

A step of a slab or of the box scheme ends at the round-off of its residual, which lies above
`8 eps(T)`, so at those options the convergence rule of [`integrate`](@ref) would reject every
such step. Four families solve at `f_abstol = c eps(T)` and `f_reltol = 0`, where `c eps(T)` lies
ten times or more above the largest residual floor that `scripts/tolerance_floors.jl` measures for
the family, in `Float64` and in `Float32`:

| family | `c` | largest floor, `Float64` / `Float32` |
|:--|--:|:--|
| a slab of a [`TensorBSplineAnsatz`](@ref) | `1000` | `1.6e-14` / `1.1e-5` |
| a slab of a [`SymbolicAnsatz`](@ref) | `600` | `1.3e-14` / `5.9e-6` |
| the [`BoxScheme`](@ref) | `3000` | `5.7e-14` / `2.4e-5` |
| the direct linear solve of a [`TensorBSplineAnsatz`](@ref) slab | `300` | `3.6e-15` / `2.5e-6` |

The floors are measured on these cases of the script, each problem at its default parameters,
whose data are of order one (Julia 1.13.5, GeometricIntegratorsBase 0.8.1, GeometricSolvers
0.1.9):

  - a [`TensorBSplineAnsatz`](@ref) slab: `Wave`, `VectorWave` and sine-Gordon at
    `timestep = xstep = 0.05`, three to five steps, `degree = 2`, `ncells = (2, 20)` and `n = 3`,
    under [`CoefficientRestriction`](@ref);
  - a [`SymbolicAnsatz`](@ref) slab: a scalar and a two-component travelling wave on `[0, 2π]` at
    `xstep = π/10`, five steps of `4π`, under [`WeakInitialAndBoundaryConditions`](@ref);
  - the [`BoxScheme`](@ref): `Wave`, `VectorWave` and sine-Gordon on `[0, 1]` at
    `timestep = xstep = 0.05`, four steps;
  - the direct linear solve: `Wave` and `VectorWave` at `timestep = 0.05` and `xstep = 0.25`,
    five steps, `ncells = (2, 4)`, under [`CoefficientRestriction`](@ref).

The `c` of a [`TensorBSplineAnsatz`](@ref) slab applies to every coupling of the slab, but the
margin is smaller under [`WeakInitialAndBoundaryConditions`](@ref): on the sine-Gordon slab with a
free `x` boundary, `ncells = (2, 2)`, `(2, 4)` and `(2, 8)`, and `multiplier_basis = :bspline`, the
floor reaches `4.8e-14` / `1.8e-5`, so `1000 eps(T)` lies 4.65 / 6.48 times above it (K124 in
`KNOWN_ISSUES.md`).

These tolerances are absolute: they scale neither with the state nor with the mesh, and the
margin of ten holds only for the measured cases. On `Wave` with its initial and boundary data
multiplied by `s`, at `xstep = 0.25` and `ncells = (2, 4)`, steps of a
[`TensorBSplineAnsatz`](@ref) slab fail from `s = 26` (direct solve, `Float32`), `s = 52` (direct
solve, `Float64`) and `s = 130` (nonlinear solve), and steps of the box scheme fail at `s = 100`
(K127 in `KNOWN_ISSUES.md`). The floor of the box scheme grows as its mesh is refined: on `Wave`
at `timestep = 0.05` and `xstep = 0.0025` it lies above `3000 eps(T)`, and every step fails (K128
in `KNOWN_ISSUES.md`). Such a problem names its own `f_abstol` or `f_reltol`.

Every other space-time method, which has no measured floor, keeps `f_abstol = 8 eps(T)` and
solves at `f_reltol = √eps(T)`: a step stops at `√eps(T)` of its initial residual. A family that
needs other options, such as the fixed-boundary network, overrides this method.
"""
function default_options(method::SpaceTimeMethod, problem::GeometricProblem)
    T = datatype(problem)
    defaults = invoke(
        default_options, Tuple{GeometricMethod, GeometricProblem}, method, problem)
    c = roundoff_factor(method)
    c === nothing && return merge(defaults, (f_reltol = sqrt(eps(T)),))
    return merge(defaults, (f_abstol = T(c) * eps(T), f_reltol = zero(T)))
end

# The factor `c` of a family's default `f_abstol = c eps(T)`, or `nothing` for a method with no
# measured round-off floor. The types are defined after this file, and are resolved at the call.
# A symbolic slab has no direct solve: `linear_solver = true` is refused for its ansatz.
function roundoff_factor(method::SpaceTimeMethod)
    method isa BoxScheme && return 3000
    method isa SpaceTimeGalerkin{<:TensorBSplineAnsatz} &&
        return method.linear_solver ? 300 : 1000
    method isa SpaceTimeGalerkin{<:SymbolicAnsatz} && return 600
    return nothing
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
