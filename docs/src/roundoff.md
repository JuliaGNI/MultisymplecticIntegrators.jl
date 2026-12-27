```@meta
CurrentModule = MultisymplecticIntegrators
```

# The round-off bound

A step of a round-off family converges at the round-off bound of its residual: the tensor
B-spline slab and its direct linear solve, the spatial ELM slab, the slab of a [`CellAnsatz`](@ref),
the fixed-boundary network, the box scheme, the method of lines, the tangent bubble method and the
method of a leaf (see [`has_roundoff_bound`](@ref)). The bound comes from one evaluation of the
step's residual in the arithmetic of [`RunningError`](@ref), and applies at the default tolerances
(see [`roundoff_bounded`](@ref)).
The step of the variational functional tensor train adds the bound, in the max norm, to its stop,
and the step of the Koopman–van Hove wavefunction judges its residual by it (see
[`running_bound`](@ref)).

The arithmetic has a rule for the elementary functions of `Base` and for `erf` of
SpecialFunctions. The sum, difference, product or quotient of a `RunningError{T}` and an irrational
constant, such as `π`, keeps the precision `T`. [`plain_value`](@ref) gives the number that a
`RunningError`, or a `Dual` over one, holds, for a decision that reads the value alone, such as the
count of whole periods.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/core/roundoff.jl"]
```
