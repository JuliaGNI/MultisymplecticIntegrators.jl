```@meta
CurrentModule = MultisymplecticIntegrators
```

# The multiplier network

A [`NetworkAnsatz`](@ref) is a two-layer network of `t̂` and `x` with `S` hidden units. Under
[`WeakInitialAndBoundaryConditions`](@ref) the slab's initial and boundary conditions are imposed by
multipliers on the ansatz's trace basis, a B-spline basis built from `degree` and `ncells`. This is
the family of the old `NN_PDE_Integrator` and `NN_PDE_Integrator_Symbolic`; their `:Fully` and
`:Partially` variants are the two values of `mode`:

- `mode = :all` frees every parameter of the network, and the step is a nonlinear system;
- `mode = :last_layer` frees the output weights alone and keeps the hidden layer where the initial
  guess put it, so the step is affine in its unknowns.

The solve of a network step may fail, so each example prints the run's stats, and nothing on this
page reads them or claims that a step converges.

```@example network
using MultisymplecticIntegrators

problem = Wave.problem(timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.05)
ansatz = NetworkAnsatz(S = 4, mode = :all, xspan = (0.0, 1.0), degree = 2, ncells = (2, 4))
result = integrate(problem, SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions()))
result.stats
```

```@example network
last_layer = NetworkAnsatz(S = 4, mode = :last_layer, xspan = (0.0, 1.0), degree = 2,
    ncells = (2, 4))
result = integrate(problem, SpaceTimeGalerkin(last_layer, WeakInitialAndBoundaryConditions()))
result.stats
```

Both modes are declined by the method and are kept for comparison. In `:all` mode no solver variant
converges the step, and the error does not improve where one comes close (K38 in
`KNOWN_ISSUES.md`). In `:last_layer` mode the slab has no root where the coupling's data rows
outnumber what the output weights can satisfy (K39).

## The fits

A network is not linear in its parameters, so a [`Projection`](@ref) is refused on it. Its
[`default_fit`](@ref) is [`OrthogonalGreedy`](@ref), the greedy fit of the old `OGA2D` seed, which
[`Continuation`](@ref) uses at the first slab. [`TrainedHiddenLayer`](@ref) trains the hidden
layer of a `:last_layer` network (the [ELM family](elm.md)), and [`PINNTraining`](@ref) descends
every free parameter (the [TrialNN family](trialnn.md)). The page
[The initial guess](guess.md) runs each of them.

```@example network
method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions();
    initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy(Nw = 10, Nb = 10)))
result = integrate(problem, method)
result.stats
```

## The regularisation factor

The regularisation `λ` is the field `regularization` of a GeometricSolvers `Newton`, which a
caller passes as `solver = GeometricSolvers.Newton(; regularization = λ)`, beside the family's
linear solve and globalization. The `Newton` adds `λ`, unscaled, to the diagonal of the slab
Jacobian before each factorisation. It is a shift of the Newton matrix, not a Tikhonov term: the
residual that a step drives to zero is unchanged. The option `regularization_factor` of SimpleSolvers
is refused with an `ArgumentError`. The shift has two exceptions:

- the direct linear solve of `linear_solver = true` factorises the Jacobian without the shift, so
  `λ` has no effect there;
- a [`LevenbergMarquardt`](@ref) solver, which a fixed-boundary network may be given, has no such
  field.

```@example network
using MultisymplecticIntegrators.GeometricSolvers: GeometricSolvers
newton = GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
    globalization = GeometricSolvers.DogLeg(), regularization = 1e-8)
result = integrate(problem, SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions());
    solver = newton)
result.stats
```

The regularisation scan of `scripts/network_regularisation_model.jl` runs both modes on `Wave` at
four values of `λ`, as rows of the benchmark matrix.
