```@meta
CurrentModule = MultisymplecticIntegrators
```

# Example problems and figures

The problem layer: the Lagrangian density, the Lagrangian and first-order multisymplectic problem
types, and the data a slab of a problem hands out. Then the eight example problems, each of which
lives in its own submodule, and the figures of a run (`MultisymplecticIntegrators.Diagnostics`).
The scalar and local conservation-law diagnostics of `src/diagnostics.jl` live on
[Diagnostics](diagnostics.md), and the problem of a scalar Hamiltonian conservation law on
[Scalar laws and families on a leaf](leaf_ansatz.md).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/problems/fibred_problem.jl",
    "src/problems/lagrangian_density.jl",
    "src/problems/lagrangian_problem.jl",
    "src/problems/multisymplectic_problem.jl",
    "src/problems/low_vlasov_problem.jl",
    "src/problems/vlasov_maxwell_1d2v.jl"
]
```

```@autodocs
Modules = [MultisymplecticIntegrators.Wave, MultisymplecticIntegrators.VectorWave,
    MultisymplecticIntegrators.SineGordon, MultisymplecticIntegrators.PeriodicVectorWave,
    MultisymplecticIntegrators.LinearLayer, MultisymplecticIntegrators.LinearTransport,
    MultisymplecticIntegrators.LinearisedParityVlasov,
    MultisymplecticIntegrators.NonlinearVlasovPoisson,
    MultisymplecticIntegrators.Diagnostics]
```

## The separable φ⁴ Klein–Gordon problem

The φ⁴ Klein–Gordon equation on a box of any dimension, for the variational functional tensor
train ansatz and the zoom-composed ansatz. The problem holds the box, the time grid, the three
parameters `c`, `m` and `β`, the boundary condition `x_boundary` (`Periodic()` or `Dirichlet()`)
and the frequencies `trap` of a harmonic trap per axis; the ansatz evaluates the Lagrangian itself.
The tensor train takes the periodic box without a trap, the zoom-composed ansatz the Dirichlet box
of one or two dimensions.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/problems/separable_problem.jl"]
```
