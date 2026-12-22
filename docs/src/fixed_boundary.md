```@meta
CurrentModule = MultisymplecticIntegrators
```

# The fixed-boundary network

A [`FixedBoundaryNetwork`](@ref) is a network method with a linear spatial part: the field is
`u_d = ℓ_d + Σ_j c_{j,d}(τ) Φ_j(x)`, with `Φ` the fixed orthonormal basis that
[`SpatialELMAnsatz`](@ref) builds and `ℓ` the linear lift of the side data under `Dirichlet()`, or
zero under `Periodic()`. On each slab the coefficients run from the previous level `q_n` to the
solved level `q_{n+1}` with a two-sided bubble,

```math
c(τ) = (1 - τ) q_n + τ q_{n+1}
       + τ (1 - τ) \Big[ a_1 + a_2 (2τ - 1) + \sum_{k=1}^{S_t} c^{nl}_k σ(η_k (τ - τ_{c,k})) \Big],
```

a Legendre prefix `(a₁, a₂)` and `St` nonlinear units whose hidden parameters `(η_k, τ_{c,k})` every
coefficient shares. There are no multipliers. The coupling [`FixedBoundary`](@ref) carries the
previous level `q_n` and the momentum `p_n` it received, and hands on `p_{n+1} = ∂S/∂q_{n+1}`; the
ansatz takes this coupling and nothing else.

## The anchor and the gauge

The action alone leaves the hidden parameters a gauge freedom, and the slab Jacobian is singular at
a solved state. The anchor

```math
-\frac{h}{2} μ \sum_k \big((η_k - η^0_k)^2 + (τ_{c,k} - τ^0_{c,k})^2\big)
```

removes it, and the smallest singular value of the Jacobian is of order `h μ`. `mu_anchor`
defaults to `1e-4`, and must be finite and positive in the network's type: `0`, `-0.0` and a value
that rounds to `0` raise an `ArgumentError`. The seeds are `η^0_k = 1.2 + 0.7 (k − 1)` and `τ^0_{c,k} = 0.22 + 0.56 (k − 1) / St`, and
every slab starts its hidden parameters at them.

The anchor scales with the data: a run uses `μ = mu_anchor · max(1, m₀)`, with
`m₀ = ‖u₀‖² / (b − a)` the mean square of the initial datum over `xspan = (a, b)`, a constant of
the run, so that the anchor keeps its weight against the action when the data are scaled.

## Activations

The units take one of the activations `:silu` (the default), `:swish`, `:mish`, `:snake`,
`:rational` and `:tanh` of AbstractNeuralNetworks, with Swish's `β = 2` and Snake's `α = 0.8`. The
network is a round-off family: its steps converge at the round-off bound of their residual. `:sin`
and the spatial feature families are refused.

## The solver ladder

The default solver of the method is GeometricSolvers' `Fallback` of three `Newton` methods, each
tried when the one before it fails:

1. the LU of `GeometricSolvers.LUFactorization()` with the line search of
   `GeometricSolvers.Backtracking()` and iterative refinement;
2. the same LU with the dogleg trust region of `GeometricSolvers.DogLeg()`;
3. the truncated SVD of `GeometricSolvers.SVDFactorization()` with the damping of
   `GeometricSolvers.LevenbergMarquardt()`, which still gives a step where the Jacobian is
   singular.

A step solves at `f_reltol = 0`, `f_abstol = 8 eps(T)` and the round-off bound of its residual,
with a cap of 75 iterations per fallback method (up to 225 iterations across the three methods).
The third rung's step at `BigFloat` throws (K104 in
`KNOWN_ISSUES.md`); the network itself takes `Float32` or `Float64` alone.

## The guess and the first datum

The guess is [`Continuation`](@ref), the one guess a fixed-boundary network takes: every slab
starts each component `d` of the solved level at `q_n + h p_n / c_kin,d`, with `c_kin,d` that
component's kinetic coefficient of the density, the prefix and the amplitudes at zero, and the
hidden parameters at their seeds. Any component with `c_kin,d == 0` starts at `q_n`. A `FitTo`
guess of any target is refused when the integrator is built. The first datum is the projection
`q₀ = Φᵀ W (u₀ − ℓ)` of the initial data on the basis, with the momentum `p₀ = Φᵀ W ∂L/∂v`; an
initial or boundary datum that is not finite is refused before the first solve.

## Energy

[`energy_error`](@ref) of the network reads the trace at the top of each slab, whose velocity is
the field's own `∂_t u` at `τ = 1`. That velocity differs from the discrete Legendre velocity of
the momentum handed on by the time discretisation — for a density with diagonal quadratic kinetic
term and `c_kin,d ≠ 0`, `Σ_j (p_{n+1,j,d} / c_kin,d) Φ_j + (I − Φ Φᵀ W) ∂_t ℓ_d` in component `d` —
so the diagnostic drifts by more than the discrete energy of `(q, p)`.

## The controls

Two variants of the network fail and show what its parts do. A one-sided slab field, with no term
that vanishes at both ends, leaves the velocity at the top of the slab near zero on one mode of the
wave, and its error at the final time is at least `0.5`. Without the prefix
`(a₁, a₂)`, the discrete energy of a four-step `Wave` run drifts by more than `1e-3`. The tests of
`test/couplings/fixed_boundary_steps.jl` run both.

```@example fixed_boundary
using MultisymplecticIntegrators

problem = Wave.problem(timespan = (0.0, 1.0), timestep = 0.25, xstep = 0.05)
ansatz = FixedBoundaryNetwork(xspan = (0.0, 1.0), nfeatures = 8, St = 2)
result = integrate(problem, SpaceTimeGalerkin(ansatz, FixedBoundary()))
result.stats.converged
```
