```@meta
CurrentModule = MultisymplecticIntegrators
```

# The zoom-composed ansatz

A Dirichlet sine series in reference coordinates, composed with a local-zoom warp of each axis
that fixes the sides of the box, for the separable φ⁴ Klein–Gordon problem with
`x_boundary = Dirichlet()` on a box of one or two dimensions. The warp moves a refined region with
a packet, and the sine series covers the whole box, radiation included. It is integrated directly:

```julia
result = integrate(problem, ZoomComposedAnsatz(q₀, q̇₀; nq, width))
```

The run steps the state with the midpoint variational integrator of the variational functional
tensor train, and records beside its fields the normal-manifold residual `R_perp` of each state.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/zoom_composed.jl"]
```
