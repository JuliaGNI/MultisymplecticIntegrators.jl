```@meta
CurrentModule = MultisymplecticIntegrators
```

# Verification

The observed orders of the B-spline family under its three couplings and of the box scheme, on a
manufactured solution `u*` of the forced wave equation, and the energy error of a long run. The
tables and the figure are written by `scripts/manual_verification.jl` into `docs/src/assets/`,
where they are committed, so the build of this manual reads them and runs no sweep. The ladders,
the runs and the long-time settings are those of `test/helpers/manufactured.jl`, on which
`test/verification/manufactured.jl` and `test/verification/long_time_energy.jl` assert. Each
caption names the commit and the Julia version of the run.

## The convergence tables

`p` is the spline degree and `D` the number of components of the field. The order of two
consecutive runs is the base-2 logarithm of the ratio of their values.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/convergence_tables.md"),
    String))
```

## The long-time energy

![The relative energy error of Wave over ten periods](assets/long_time_energy.svg)

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/long_time_energy.md"),
    String))
```

## Stability

With its default interior time quadrature `n_t = p` on one time cell (`ncells[1] = 1`), the
B-spline slab integrator is unconditionally stable on `Wave` at degrees `p = 1` and `p = 2` under
all three couplings (`CoefficientRestriction`, `WeakInitialCondition`, and
`WeakInitialAndBoundaryConditions`). `test/verification/long_time_energy.jl` checks that the
one-step spectral radius stays at most `1` to round-off up to `c·h/Δx = 16` and that a 40-step run
at `c·h/Δx = 4` remains bounded, while the explicit full-rank rule `n = (p + 1, p + 1)` is
unstable at `c·h/Δx = 4` as a negative control. Multi-cell time slabs (`ncells[1] > 1`) at `p ≥ 2`
carry a CFL bound; see *The B-spline family*.

## The families with no table

Only the B-spline family and the box scheme have a convergence table; every other family has
none. One of them is the fixed-boundary network, [`FixedBoundaryNetwork`](@ref). Its accuracy is
set by the network, not by the time step `h` and the space step `Δx`, so a table of orders in `h`
and `Δx` would not measure it. Its tests check the implementation instead: the residual against
the gradient of the anchored action written out in the test, the drift of the discrete energy and
of the discrete charge of the step's `(q, p)`, and the symplecticity of the step map.

## The scans and the benchmark matrix

The scripts' benchmark matrix (`scripts/run_benchmark.jl`) runs every family on the example
problems at several resolutions, one process per row, and archives per run the solver's stats, the
errors, the energy drift and the wall time; a run that fails or does not converge is a result. The
energy scan and the phase-drift scan of the B-spline family are `scripts/spline_energy_scan.jl`
and `scripts/spline_phase_drift_scan.jl`. `scripts/README.md` says how to run them.

## Structural diagnostic audits and plotting recipes

Seven precision-generic (`Float32` and `Float64`) structural audits in `src/diagnostics.jl`
verify canonical geometry, conditioning, and multi-axis Pareto trade-offs across nonlinear
variational integrators without introducing extra dependencies:

- [`symplecticity_defect`](@ref) evaluates the Jacobian of a one-step canonical map via a
  4th-order Richardson central difference stencil with component-scaled perturbations and reports
  `‖DΦᵀ J DΦ − J‖_∞`, `|det(DΦ) − 1|`, and `DPhi`.
- [`legendre_nondegeneracy`](@ref) computes scale-safe extreme singular values and the condition
  number of a square mass or pullback matrix `M`, testing nondegeneracy with a pure relative
  singular-value threshold.
- [`saddle_inf_sup`](@ref) audits the Babuška–Brezzi well-posedness of a saddle-point operator
  `[A B'; B 0]`, reporting constraint rank, surjectivity, the inf-sup constant, nullspace
  dimension, reduced operator conditioning on `ker(B)`, and full saddle conditioning.
- [`normal_manifold_residual`](@ref) projects the curvature-corrected residual `a_pde − a_curv`
  onto the quadrature-weighted normal complement of `col(J_u)` via a rank-revealing SVD, falling
  back to the absolute residual when `a_pde` vanishes.
- [`caustic_margin`](@ref) audits the generating-function Jacobian `M_c = I − (h / 2) J H_G` and
  requires both `det(M_c) > 0` and `minimum(real, eigvals(M_c)) > 0` so even-multiplicity
  eigenvalue sign flips are detected.
- [`gauge_nullity_audit`](@ref) computes the scale-safe column rank, gauge nullity `n − rank`,
  condition number, and normalised singular-value spectrum of a parameter Jacobian `J`.
- [`pareto_frontier_summary`](@ref) normalises `NamedTuple` or `AbstractDict` run records, sorts
  them deterministically by `(dof, error, label)` with non-finite errors last, and marks
  non-dominated finite rows on the `(dof, error)` Pareto frontier.

Five plotting recipes in submodule [`MultisymplecticIntegrators.Diagnostics`](@ref) (implemented
in the `MultisymplecticIntegratorsPlots` extension under [`Diagnostics.plot_theme`](@ref)) render
these diagnostics directly or from flat dictionaries dispatched through [`Diagnostics.figures`](@ref):

- [`Diagnostics.plot_pareto_frontier`](@ref) (`"kind" => "pareto"`)
- [`Diagnostics.plot_conditioning_history`](@ref) (`"kind" => "conditioning"`)
- [`Diagnostics.plot_singular_spectrum`](@ref) (`"kind" => "spectrum"`)
- [`Diagnostics.plot_vlasov_diagnostics`](@ref) (`"kind" => "vlasov"`)
- [`Diagnostics.plot_symplecticity_audit`](@ref) (`"kind" => "symplecticity"`)
