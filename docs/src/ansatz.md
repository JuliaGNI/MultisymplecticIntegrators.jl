```@meta
CurrentModule = MultisymplecticIntegrators
```

# The ansatz families

The space-time ansätze: the tensor B-spline basis, the co-moving periodic B-spline basis, the
fibred space-time B-spline basis, the Low Lagrangian flow-map ansatz, the networks and the symbolic
field, and the rational-Chebyshev Koopman–van Hove wavefunction. The fibred and the Low ansätze and
the Koopman–van Hove wavefunction have an `integrate` method of their own. Each other ansatz
keeps its own block in the slab cache and supplies the seam functions that the page *The slab
seam* describes.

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
Pages = [
    "src/ansatz/comoving_spline.jl",
    "src/ansatz/fibred_spline.jl",
    "src/ansatz/low_flowmap.jl",
    "src/ansatz/low_flowmap_2d.jl",
    "src/ansatz/low_flowmap_3d.jl",
    "src/ansatz/network.jl",
    "src/ansatz/rational_chebyshev_kvh.jl",
    "src/ansatz/symbolic.jl",
    "src/ansatz/tensor_bspline.jl"
]
```
