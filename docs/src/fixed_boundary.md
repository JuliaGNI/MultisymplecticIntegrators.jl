```@meta
CurrentModule = MultisymplecticIntegrators
```

# The fixed-boundary network

A [`FixedBoundaryNetwork`](@ref) is a network method: the configuration of one time level is the
parameter vector of a spatial network that carries the problem's side data, and the slab between
two levels carries a bubble of `St` hidden units. There are no multipliers. The coupling
[`FixedBoundary`](@ref) carries the previous level's parameters and the momentum that level
received, and hands the momentum of the solved level on; the ansatz takes this coupling and nothing
else.

The default solver of the method is GeometricSolvers' `Newton` with the truncated SVD
`GeometricSolvers.SVDFactorization()` as its linear solve, cut at the family's
[`fixed_boundary_qr_cut`](@ref), and the dogleg trust region `GeometricSolvers.DogLeg()`: its Newton
direction is the minimum-norm step of the slab Jacobian. Its step at
`BigFloat` throws (K104 in `KNOWN_ISSUES.md`). A caller may name another GeometricSolvers method
instead, such as `GeometricSolvers.Newton(; globalization = GeometricSolvers.LevenbergMarquardt(T))`,
which damps the step by a shift on the singular values of the Jacobian. The least-squares fit of
the datum solves by GeometricSolvers' Newton method with that globalization.

The guess is [`Continuation`](@ref), the one guess a fixed-boundary network takes: it starts the
solved level at the previous level's parameters and the bubble at the previous slab's, and at the
first slab at the datum and at [`bubble_start`](@ref). A `FitTo` guess of any target is refused
when the integrator is built.

The solve may fail, so the example prints the run's stats and claims nothing about them.

```@example fixed_boundary
using MultisymplecticIntegrators

problem = Wave.problem(timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.05)
ansatz = FixedBoundaryNetwork(Sx = 4, St = 4, xspan = (0.0, 1.0), ncells = 8)
result = integrate(problem, SpaceTimeGalerkin(ansatz, FixedBoundary()))
result.stats
```
