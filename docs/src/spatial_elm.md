```@meta
CurrentModule = MultisymplecticIntegrators
```

# The spatial ELM ansatz

A [`SpatialELMAnsatz`](@ref) expands each component of the field on a slab in a polynomial time
basis times a fixed spatial basis, `u_h(t̂, x) = Σ_k Σ_j c_{k,j} φ_k(t̂) Φ_j(x) + ℓ(t, x)`, and pairs
with [`CoefficientRestriction`](@ref) alone. The spatial basis is built once, when the ansatz is
constructed:

- `nfeatures` raw features of one of ten families act on `s = (x − a)/L`: the activations `:tanh`,
  `:sin`, `:silu`, `:swish`, `:mish`, `:snake` and `:rational` of AbstractNeuralNetworks, and
  `:periodic_rbf`, `:fourier` and `:chebykan`. The weights of the activations are a ramp, and the
  biases a ramp with a jitter drawn from `Xoshiro(seed)`.
- The boundary kind shapes the features. `Dirichlet()` multiplies them by the envelope
  `4s(1 − s)`, so every basis function vanishes at both ends. `Periodic()` takes periodic features
  with a constant first column. `Free()` keeps them bare. [`InflowOutflow`](@ref) builds two bases:
  one with the envelope `s`, which vanishes at `a`, and one with `1 − s`, which vanishes at `b`.
- A weighted singular value decomposition on a composite Gauss rule of `ncells` cells of `n` nodes
  makes the basis orthonormal, `Φᵀ W Φ = I`, and cuts it at `σ_j > max(rtol, min(q, nfeatures)
  eps(T)) σ₁`, with `q` the number of nodes; the floor is the cut of `LinearAlgebra.rank`. The
  default `rtol` is `max(1e-10, 1000 eps(T))`, so the basis keeps `r ≤ nfeatures` functions.

The lift `ℓ` imposes the side data. Under `Dirichlet()` it interpolates the side values linearly
in `x`, and the first slab projects the initial data less the lift, `Φᵀ W (u₀ − ℓ₀)`. Under
`InflowOutflow()` the transport density of [`LinearTransport`](@ref) is the one density accepted.
Component 1 takes the basis that vanishes at the inflow end and the inflow value as its lift, and
component 2 takes the basis that vanishes at the outflow end. The inflow end is `a` for a speed
`c > 0` and `b` for `c < 0`.

The time scheme is `:midpoint`, the linear time basis with one Gauss node, `:gauss2`, the
quadratic time basis with two nodes, or `:newmark_beta16`, the linear time basis with two nodes.
The basis does not depend on the state, so the step map of the slab is symplectic, and a density
that is invariant under a rotation of the components conserves its discrete charge.

```@example spatial_elm
using MultisymplecticIntegrators

problem = Wave.problem(timespan = (0.0, 0.25), timestep = 0.05)
ansatz = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 12, features = :tanh)
result = integrate(problem, SpaceTimeGalerkin(ansatz, CoefficientRestriction()))
(all(result.stats.converged), length(result.traces))
```

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/spatial_elm.jl"]
```
