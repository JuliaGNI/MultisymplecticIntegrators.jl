```@meta
CurrentModule = MultisymplecticIntegrators
```

# The round-off bound

A step of a round-off family converges at the round-off bound of its residual: the tensor
B-spline slab and its direct linear solve, the symbolic slab, the fixed-boundary network and the
box scheme (see [`has_roundoff_bound`](@ref)). The bound comes from one evaluation of the step's
residual in the arithmetic of [`RunningError`](@ref), and applies at the default tolerances
(see [`roundoff_bounded`](@ref)).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/core/roundoff.jl"]
```
