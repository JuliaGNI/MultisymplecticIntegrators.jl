```@meta
CurrentModule = MultisymplecticIntegrators
```

# The round-off bound

A step of a round-off family converges at the round-off bound of its residual: the tensor
B-spline slab and its direct linear solve, the spatial ELM slab, the fixed-boundary network, the
box scheme, the method of lines and the tangent bubble method (see [`has_roundoff_bound`](@ref)).
The bound comes from one evaluation of the step's residual in the arithmetic of
[`RunningError`](@ref), and applies at the default tolerances (see [`roundoff_bounded`](@ref)).
The step of the variational functional tensor train adds the bound, in the max norm, to its stop,
and the step of the Koopman–van Hove wavefunction judges its residual by it (see
[`running_bound`](@ref)).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/core/roundoff.jl"]
```
