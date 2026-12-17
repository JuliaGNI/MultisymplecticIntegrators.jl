```@meta
CurrentModule = MultisymplecticIntegrators
```

# The moving-atom ansatz

A [`MovingAtomAnsatz`](@ref) writes the field as a few moving atoms whose amplitudes, centres and
widths are the unknowns of time: `K` periodic Gaussian wavepackets,
`u(x; θ) = Σ_k a_k exp(−sin²(π(x − x_k)/L) / w_k²)` with `3K` parameters, or a sine-Gordon
breather, `u(x; θ) = 4 atan(A / cosh(η x))` with the two parameters `(A, η)`. It is a second ansatz
of [`MethodOfLines`](@ref), which integrates `θ` by the same midpoint discrete action and momentum
matching as for a nested symbolic chain, on a uniform rule of `nq` nodes and weights `L/nq`.

The start check of the method refuses atoms that coincide exactly, a zero amplitude and a width far
below the spacing of the nodes. A near overlap is not refused: each trace of the run carries its
midpoint parameters `θ`, and the singular values of the equilibrated mass of the atoms at `θ`,
[`atom_mass`](@ref), which [`legendre_nondegeneracy`](@ref) gives, monitor it. The equilibration
of that mass hides an amplitude near zero, and [`atom_amplitude`](@ref), the smallest absolute
amplitude, reads that collapse.
[`fit_parameters`](@ref) fits the initial parameters to the problem's initial data, by a variable
projection over the amplitudes of the Gaussian atoms, or by a Gauss–Newton of both parameters of
the breather.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/moving_atoms.jl"]
```
