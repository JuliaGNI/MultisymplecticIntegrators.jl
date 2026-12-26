```@meta
CurrentModule = MultisymplecticIntegrators
```

# MultisymplecticIntegrators

Documentation for [MultisymplecticIntegrators](https://github.com/JuliaGNI/MultisymplecticIntegrators.jl).

Multi-symplectic schemes for Lagrangian partial differential equations in one space dimension:
the Lagrangian problems with their exact solutions, the space-time Galerkin slab integrator, and
the shell that drives an integrator over the slabs of the time span.

## The manual

- The families, one page each, with a running example: [the B-spline family](bspline.md) under
  its three couplings, [the spatial ELM ansatz](spatial_elm.md), [the fixed-boundary
  network](fixed_boundary.md), [the space-time cells](cells.md), [the box
  scheme](box_scheme.md) (the baseline), and [the first-order
  multisymplectic form](multisymplectic_form.md).
- [The initial guess](guess.md): the default, the targets and the fit methods, and how to add
  your own.
- [Verification](verification.md): the convergence tables, the long-time energy and
  stability.
- [From the old stack](inventory.md): every feature of `294f023`, with its test and its page.
- The reference: [the slab seam](seam.md), the [library](library.md),
  [the ansatz families](ansatz.md), [the warped spline ansatz](warped_spline.md),
  [the variational functional tensor train](variational_ftt.md),
  [the zoom-composed ansatz](zoom_composed.md),
  [the Koopman–van Hove wavefunction](rational_chebyshev_kvh.md),
  [the method of lines](method_of_lines.md),
  [the moving-atom ansatz](moving_atoms.md),
  [the scalar laws and families on a leaf](leaf_ansatz.md),
  [the couplings and initial guesses](couplings.md),
  [the multisymplectic integrators](multisymplectic_integrators.md),
  [the multisymplectic Runge–Kutta integrators](multisymplectic_rk.md),
  [the example problems and figures](problems.md), and
  [the diagnostics](diagnostics.md).

```@index
```
