```@meta
CurrentModule = MultisymplecticIntegrators
```

# The variational functional tensor train

A canonical sum of rank-one products of periodic Gaussian factors, with one amplitude per rank,
for the separable φ⁴ Klein–Gordon problem on a box of any dimension. It is integrated directly:

```julia
result = integrate(problem, VariationalFTTAnsatz(q₀, q̇₀))
```

No slab method wraps it, because its unknowns are the parameters of the whole field at one time,
not the coefficients of a space-time slab.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/variational_ftt.jl"]
```
