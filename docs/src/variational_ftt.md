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

## The error in time for wide atoms

An error of a run has two parts: the distance of the solution from the fields that the ansatz can
hold, and the distance that the evolution adds. The table gives the *best* error at the final time,
which is the first part, and the error of the *run*, for two wide atoms in two and in four
dimensions. Their ratio is the *factor*. Beside the ansatz are three methods with fixed functions,
each at its two sizes just below and just above the number of stored numbers of the ansatz.
`scripts/separable_wide_atoms.jl` writes the table and the conditions below it.

The table holds for these data, this short time and these sizes. The start lies in the ansatz of
the moving atoms and in no space of the other methods. The table does not cover narrow atoms, data
outside the ansatz, or the costs of the methods.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/separable_wide_atoms.md"),
    String))
```

## The functions

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/variational_ftt.jl"]
```
