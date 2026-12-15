```@meta
CurrentModule = MultisymplecticIntegrators
```

# The Koopman–van Hove wavefunction

The rational-Chebyshev Koopman–van Hove wavefunction of a 1D1V Vlasov–Poisson problem. Unlike the
space-time ansätze of the page *The ansatz families*, it is no `SpaceTimeAnsatz`, and it has an
`integrate` method of its own.

## Two ansätze of a Vlasov–Poisson problem

A [`LowVlasovProblem`](@ref) integrates with the Low flow-map ansatz through its slab scheme, and
with the Koopman–van Hove wavefunction directly:

```julia
landau = NonlinearVlasovPoisson.landau_damping(; alpha = 0.05, timespan = (0.0, 6.0),
    timestep = 0.05)
integrate(landau, SpaceTimeGalerkin(LowFlowMapAnsatz(; ncells = 16, xspan = landau.xspan,
    vspan = landau.vspan, nparticles = 64), LowVariationalCoupling()))
integrate(landau, RationalChebyshevKvHAnsatz(; Nx = 8, Nv = 64, Lv = 3.6, Vc = 7))
```

The second call takes the ansatz itself, because the wavefunction has no slab and no coupling to
pair with: its midpoint step is the whole scheme.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/rational_chebyshev_kvh.jl"]
```
