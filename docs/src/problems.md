```@meta
CurrentModule = MultisymplecticIntegrators
```

# Example problems and diagnostics

The problem layer: the Lagrangian density, the problem type and the data a slab of a problem hands
out. Then the eight example problems, each of which lives in its own submodule, and the figures of
a run.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = [
    "src/problems/fibred_problem.jl",
    "src/problems/lagrangian_density.jl",
    "src/problems/lagrangian_problem.jl",
    "src/problems/low_vlasov_problem.jl"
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

The φ⁴ Klein–Gordon equation on a periodic box of any dimension, for the variational functional
tensor train ansatz. The problem holds the box, the time grid and the three parameters `c`, `m`
and `β`; the ansatz evaluates the Lagrangian itself.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/problems/separable_problem.jl"]
```
