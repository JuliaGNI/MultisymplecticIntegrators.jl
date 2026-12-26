```@meta
CurrentModule = MultisymplecticIntegrators
```

# The initial guess

Each slab starts its solve from a guess, the `initial_guess` keyword of
[`SpaceTimeGalerkin`](@ref). A guess is one of two things:

- [`Continuation`](@ref), **the default**: the previous slab's solution, carried into the new slab.
  At the first slab there is nothing to carry: a B-spline ansatz falls back to
  `FitTo(InitialCondition())` with the ansatz's [`default_fit`](@ref), and a fixed-boundary
  network starts each component `d` of every slab at `q_n + h p_n / c_kin,d` when its kinetic
  coefficient `c_kin,d != 0`, or at `q_n` when `c_kin,d == 0`, with its bubble at zero and its
  hidden parameters at their seeds. The cells of a [`CellAnsatz`](@ref) start every slab, the first
  one too, from the incoming field and its momentum, continued linearly in time.
- [`FitTo`](@ref)`(target; method)`: fit the ansatz to a target on the slab with a fit method. An
  unnamed method resolves through `default_fit(ansatz)`.

The examples on this page integrate `Wave` for two steps, with the B-spline ansatz of the
[B-spline family](bspline.md). A run whose method may fail shows its stats, and nothing reads them.

```@example guess
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet

problem = Wave.problem(timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.05)
ansatz = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0),
    x_boundary = Dirichlet())
guessed(guess) = integrate(problem,
    SpaceTimeGalerkin(ansatz, CoefficientRestriction(); initial_guess = guess)).stats
guessed(Continuation())
```

## The targets

A target is a [`SlabTarget`](@ref), which [`evaluate!`](@ref) samples at the points of the slab's
quadrature.

| target | gives |
|:--|:--|
| [`InitialCondition`](@ref) | the problem's initial condition `u₀(x)`, constant in time |
| [`PreviousSlab`](@ref) | the previous slab's solution, extrapolated beyond its top; the initial condition at the first slab |
| [`ExactSolution`](@ref) | the problem's exact solution at the slab's physical time; refused at construction for a problem without one |
| [`TargetFunction`](@ref) | a user function `f(t, x, params)` in physical time |

A [`FixedBoundaryNetwork`](@ref) and a [`CellAnsatz`](@ref) take `Continuation()` alone: `integrate`
refuses a `FitTo` of any target on them with an `ArgumentError`, before any step runs.

```@example guess
guessed(FitTo(InitialCondition()))
```

```@example guess
guessed(FitTo(PreviousSlab()))
```

```@example guess
guessed(FitTo(ExactSolution()))
```

```@example guess
guessed(FitTo(TargetFunction((t, x, params) -> sinpi(x) * cos(t))))
```

## The fit methods

A fit method is a [`SlabFitMethod`](@ref).

| fit method | for |
|:--|:--|
| [`Projection`](@ref) | an ansatz linear in its coefficients: the `L²` projection on the slab's quadrature |

```@example guess
guessed(FitTo(InitialCondition(); method = Projection()))
```

## A target of your own

A user-defined target is a subtype of `SlabTarget` with one method of the unexported
`MultisymplecticIntegrators.evaluate!(sample, target, cache, ansatz, problem, sol)`, which fills
`sample`, of size `(Qt, Qx, D)`, with the target's value at the slab's quadrature points. Under
[`Projection`](@ref) on a [`TensorBSplineAnsatz`](@ref), `sample` has the full-rank time node count
(`MultisymplecticIntegrators.boundary_time_tabulation(cache.ansatz).node`), while interior calls
pass the interior node count from `MultisymplecticIntegrators.quadrature_points(cache.ansatz)`.
Here the space nodes come from `space_quadrature_nodes(ansatz)` and the target is a standing
profile, filling every time row of `axes(sample, 1)`.

```@example guess
struct StandingProfile <: SlabTarget end

function MultisymplecticIntegrators.evaluate!(sample::AbstractArray{ST, 3}, ::StandingProfile,
        cache, ansatz::TensorBSplineAnsatz, problem, sol) where {ST}
    xnodes = space_quadrature_nodes(ansatz)
    for d in axes(sample, 3), r in eachindex(xnodes), q in axes(sample, 1)
        sample[q, r, d] = sinpi(xnodes[r])
    end
    return nothing
end

guessed(FitTo(StandingProfile(); method = Projection()))
```

## A fit method of your own

A user-defined fit method is a subtype of `SlabFitMethod` with one method of the unexported

```julia
MultisymplecticIntegrators.fit!(coeffs, method, ansatz, sample, cache)
```

which places the coefficients `coeffs` — of size `(Nt, Nx, D)` for a tensor ansatz — from the
sampled target `sample`. `cache` is the slab's
[`SpaceTimeGalerkinCache`](@ref), which a fit may read. The contract is stated with
[`Projection`](@ref).
