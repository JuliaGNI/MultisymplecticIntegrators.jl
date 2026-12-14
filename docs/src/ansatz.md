```@meta
CurrentModule = MultisymplecticIntegrators
```

# The ansatz families

The space-time ansätze: the tensor B-spline basis, the co-moving periodic B-spline basis, the
fibred space-time B-spline basis, the Low Lagrangian flow-map ansatz, the networks, the symbolic
field and the nested symbolic chain. The fibred and the Low ansätze have an `integrate` method of
their own, and the nested symbolic chain is integrated by the method of lines below. Each other
ansatz keeps its own block in the slab cache and supplies the seam functions that the page *The
slab seam* describes.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/ansatz/comoving_spline.jl",
    "src/ansatz/fibred_spline.jl",
    "src/ansatz/low_flowmap.jl",
    "src/ansatz/low_flowmap_2d.jl",
    "src/ansatz/low_flowmap_3d.jl",
    "src/ansatz/nested_symbolic.jl",
    "src/ansatz/network.jl",
    "src/ansatz/symbolic.jl",
    "src/ansatz/tensor_bspline.jl",
    "src/core/method_of_lines.jl"
]
```

## The method of lines of a nested symbolic chain

A [`NestedSymbolicAnsatz`](@ref) writes the field as a chain of AbstractNeuralNetworks applied to
an embedding of `x`, `u(t, x) = chain(embed(x); θ(t))`, with time-dependent parameters `θ`. The
embedding follows the boundary: `Free()` passes `x`, `Dirichlet()` multiplies the chain by a bubble
that vanishes at both ends, and `Periodic()` feeds the features `cos kφ, sin kφ` of the listed
modes. [`MethodOfLines`](@ref) integrates `θ` by the midpoint discrete action of the averaged
Lagrangian `L̄(θ, θ̇, t) = Σ_r w_r L(u, u_t, u_x)` over a composite Gauss rule. Its momentum
`p = ∂L̄/∂θ̇` starts from the least-squares fit of the initial velocity, and an anchor of weight
`μ`, kinetic or positional, acts on the nonlinear parameters of the chain. With
`gauge_check = true`, the default, the cache refuses a chain whose tangent map `∂u/∂θ` is
rank-deficient at the initial parameters.
[`fit_parameters`](@ref) fits the initial parameters to the problem's initial data.
