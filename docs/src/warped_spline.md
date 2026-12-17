```@meta
CurrentModule = MultisymplecticIntegrators
```

# The warped spline ansatz

A space-time B-spline slab on a moving coordinate warp. The field is a tensor B-spline function of
the reference coordinate `ξ`, and the warp `Φ(t̂, ξ) = ξ + ∑ g_m(t̂) ψ_m(ξ)` maps `ξ` to the
physical point. A `Periodic()` warp has a shift and Fourier harmonics; a `Dirichlet()` warp has sine
modes that fix both ends of the interval. The action is the density at the physical point times the
Jacobian `∂Φ/∂ξ`, plus the mesh inertia `½ ε_α ‖ġ‖²` of the warp coefficients. The ansatz pairs with
`CoefficientRestriction()` and with `TangentAdjoint()`, the dynamic-orthogonality gauge of the shift
for the doubled-field density of `LinearTransport`.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/warped_spline.jl", "src/couplings/tangent_adjoint.jl"]
```
