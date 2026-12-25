```@meta
CurrentModule = MultisymplecticIntegrators
```

# Couplings and initial guesses

The couplings that close a slab's system, and the guess that seeds its solve: a target, the five
targets this package ships, and the fits that bring an ansatz to one of them.

## The hard-constraint lifting

`HardConstraintLifting` is the coupling that imposes a slab's data on the field itself. The field
of the slab is `P[N] + ℓ`: the transfinite projection of the ansatz's field that vanishes at the
two ends of `xspan`, plus the transfinite interpolant `ℓ` of the slab's data
— the problem's boundary function at the two ends, and the initial condition's bottom on the first
slab and the previous slab's top afterwards. The boundary conditions are met exactly. The bottom
datum is stored at the space nodes of the ansatz's rule; between two nodes it is the linear blend
of their two values, and beyond the outer nodes it is the side value. On a tensor B-spline ansatz
the projection vanishes on the bottom at the nodes alone, so the field meets the datum at those
nodes. The interior weak form alone is the residual.

The slab carries **no momentum** between steps: the coupling adds no surface term and no load at the
bottom of the slab, and `coupling_unknowns` is zero, so the solver's vector is the ansatz's own. That
is this coupling's formulation, kept on purpose; a formulation that carries the incoming momentum
at the bottom of each slab is not this one.

A `TensorBSplineAnsatz` is accepted, and an ansatz of any other kind is refused when the integrator
is built. The transform places the data in the field alone, which needs `x_boundary = Dirichlet()`:
the transform reads the field of the slab's two ends at the time nodes of the residual, so a basis
that is free there is refused.

`SimpleSplines` counts the **degree** of a basis and not its **order**, so a trace basis of order
`4` is built with `degree = 3`.

## The generating-function Vlasov couplings

`ComposedFlowMapVlasov`, `PoincareGeneratingVlasov` and `Type2GeneratingVlasov` pair with a
`GeneratingFunctionVlasovAnsatz` alone, as `SpaceTimeGalerkin(ansatz, coupling)`. Each step solves
the Fourier coefficients of the slab's potential for the midpoint Gauss law by GeometricSolvers'
`Newton`, then moves every particle on that potential: by a kick-drift-kick composition of shears,
by the Poincaré generating function of order 2 or 4, or by the type-2 generating function. The
result reports the smallest caustic margin of the particle steps as `min_caustic`, the margin that
each coupling's docstring defines, `det(I - (h/2) J H_G)` for the Poincaré generating function; a
step across a caustic is reported, not refused. The potential `φ` of these couplings is `-ϕ` of
the Low problems. `ComposedFlowMapVlasov` and `PoincareGeneratingVlasov` with `order = 2` also run
on a `LowVlasov2DProblem` with `B0 == 0` and on a `LowVlasov3DProblem`, with the ansatz's `modes`
as integer wavevector tuples and a `HaltonSampler` with `2^d` velocity reflections. The step holds
no phase-space grid: besides the particles, its memory is that of the modes.

Two maps have to be told apart. The step of one particle at a fixed field is symplectic for each of
the four choices: `ComposedFlowMapVlasov`, `PoincareGeneratingVlasov` with `order = 2` or
`order = 4`, and `Type2GeneratingVlasov`. The whole step is the map of all particles, in which the
field depends on all of them; its form is `Σ_p w_p dx_p ∧ dv_p`, with the weights `w_p`. For
`PoincareGeneratingVlasov` with `order = 2`, the exact solution of the coupled field and particle
equations is the implicit midpoint rule, so the exact whole-step map is symplectic too. The
computed step solves those equations iteratively; a small field residual at one state does not by
itself bound the derivative-level symplectic defect. For `ComposedFlowMapVlasov`,
`PoincareGeneratingVlasov` with `order = 4` and `Type2GeneratingVlasov` the whole step is not
symplectic: one step changes that form by a defect of third order in the time step `h`.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/couplings/coefficient_restriction.jl", "src/couplings/fibred_schur.jl",
    "src/couplings/low_variational.jl",
    "src/couplings/low_variational_2d.jl",
    "src/couplings/low_variational_3d.jl",
    "src/couplings/vlasov_maxwell_splitting.jl",
    "src/couplings/vlasov_genfun.jl",
    "src/couplings/weak_multipliers.jl",
    "src/couplings/fixed_boundary_types.jl",
    "src/couplings/fixed_boundary.jl",
    "src/couplings/hard_constraint_lifting.jl",
    "src/initial_guess/fit_methods.jl", "src/initial_guess/guess.jl"]
```
