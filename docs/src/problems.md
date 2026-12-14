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
