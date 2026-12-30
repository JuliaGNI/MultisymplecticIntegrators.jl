# Scripts

Exploratory drivers and studies. Nothing here is run by the docs build or by CI — these are for
investigating one question at a time.

**Code here, data in `runs/`, figures in `results/`.** Both output directories are at the repository
root and git-ignored. The driver and the renderer, and the scans that archive, take `--runs-dir`
and `--results-dir`, so the same run can write into a paper's or a talk's figure directory without
being copied there.

`manual_verification.jl` writes the manual's convergence tables and its long-time energy figure
into `docs/src/assets/`, where they are committed, so the docs build reads them and runs no sweep.
`separable_wide_atoms.jl` writes the table of the manual's page on `VariationalFTTAnsatz` there,
`leaf_baselines.jl` the tables of its page on scalar laws and leaf families, and
`cell_comparison.jl` those of its page on the space-time cells.

```sh
julia --project=scripts -e 'using Pkg; Pkg.instantiate()'
```

`scripts/` is a project of its own. A script started from the repository root would load the
package's environment and find neither `JLD2` nor `CairoMakie`. Every `[deps]` entry of
`scripts/Project.toml` carries a `[compat]` entry, as the package's does.

## The harness

One registry, two drivers, one model file per family, one renderer. Each stage reads what the
previous one wrote.

```sh
julia --project=scripts scripts/run_family.jl spline     # the smallest spline entry → runs/<stem>.jld2
julia --project=scripts scripts/figures.jl               # every archive → the PDFs in results/
```

The matrix's driver runs a selection of rows, one child process per row:

```sh
julia --project=scripts scripts/run_benchmark.jl --tag smoke
julia --project=scripts scripts/run_benchmark.jl --method box --problem wave
julia --project=scripts scripts/run_benchmark.jl wave-box-h0.1 wave-box-h0.05
```

It takes `--method`, `--problem` and `--tag`, each a row field's value matched by equality, with
`--runs-dir` and `--results-dir` beside them, and the stems of rows to run as positional
arguments. Two filters together select their intersection, and `select_rows` refuses an unknown name
before any row runs, so a mistyped tag cannot pass for a selection that archived nothing.

**One child Julia process per row.** A row is started from `Base.julia_cmd()` with the driver's own
active project, so no row's compilation flatters the next one's time and the first step of a run is
dropped from the timing as compilation. The archive records what its numbers mean — the load
average at the process's start, the two thread counts, the Julia version and the `--check-bounds`
setting — because `Pkg.test()` forces `--check-bounds=yes` up to Julia 1.12 and the matrix never
takes its numbers from the suite. No test asserts a wall time.

The driver takes the family name first and then the stems of the entries to run, so one figure can
be regenerated on its own:

```sh
julia --project=scripts scripts/run_family.jl spline wave-spline-h0.2 wave-spline-h0.1
julia --project=scripts scripts/figures.jl wave-spline-h0.1
julia --project=scripts scripts/spline_energy_scan.jl --steps 0.2,0.1
julia --project=scripts scripts/spline_phase_drift_scan.jl
julia --project=scripts scripts/profile_residual.jl --steps 0.05,0.025
```

With no stem named, the driver runs the cheapest entry of the family: the largest time step, which
is what answers "does this family run at all" in the least time. A family whose cheapest entry is
not the one to run names its `default` stem in `register_family!`, and `default_entry` reads it. A
run that throws is reported on stderr with its stem and its backtrace, archives nothing, and makes
the driver exit 1, so a failed family is distinguishable from a family that ran.

**The solves and the figures are separate stages, with `runs/` between them.** A figure can be
restyled without paying for the solves again, and a missing figure stays distinguishable from a
failed run.

| file | does |
|:--|:--|
| `archives.jl` | where output goes, `atomic_write`, the archive's writer and its reader, the option parser, the printing helpers. Depends on `JLD2` and `Printf` alone, so a renderer loads it cheaply. No work at top level. |
| `experiments.jl` | the registry: `register_family!`, `family_entries`, `family_run`, and the selection rules `smallest_entry`, `entry_by_stem` and `default_entry`, plus the ladders of the two scans, and the map from a row's problem to its builder and its display name, `matrix_problem` and `matrix_problem_label`, which every matrix family's rows use. Of the families it holds only the fixed-boundary network's, the run `FIXED_BOUNDARY` and the matrix rows `FIXED_BOUNDARY_MATRIX`, and it integrates nothing on `include`. |
| `spline_model.jl` | the spline family: its registry entries, the problem and the method of one of them, one run timed, the archive of a run, and the error of a run against the exact solution at its last stored step. It ends by registering `:spline`. |
| `run_family.jl` | the one driver: it includes every `*_model.jl` file here in sorted order, takes the family name and the stems of its entries, archives each run under `runs/`, and exits non-zero if one failed. |
| `benchmark.jl` | the matrix's row runner: `benchmark_run`, the record of one row and its per-step series, the reference comparison of a problem's runs against its finest one, and the Markdown tables of a selection. It holds no work at top level, so a test includes it beside the archive layer and the registry. |
| `run_benchmark.jl` | the matrix's driver: it includes every `*_model.jl` file here, selects the rows by method, problem or tag or names them by stem, runs each in a child process of its own, and archives each — a row that fails included. |
| `spline_matrix_model.jl` | the spline family's matrix rows: the three couplings on the four example problems at three resolutions each, 36 rows with distinct stems. |
| `box_model.jl` | the box scheme's matrix rows: the Preissmann box scheme on the three problems whose density is in its class, at two resolutions each, with a `smoke` tag on two of them. |
| `multisymplectic_model.jl` | the first-order multisymplectic comparison study: registers `:multisymplectic_matrix` (all rows tagged `:multisymplectic`, comparing `BoxScheme`, `EulerBoxScheme`, `GaussLegendreMRK(2, 2)`, `LobattoIIIAIIIBMRK(2, 2)`, `LobattoIIIAIIIBMRK(3, 3)`, periodic `SpaceTimeGalerkin(TensorBSplineAnsatz)`, and baseline `BoxScheme` across `Wave`, `SineGordon`, and `PeriodicVectorWave` at `N = 16, 32`) and `:multisymplectic` (`"solution"`, `"energy"`, and `"pareto"` archives renderable by `Diagnostics.figures`). Performs zero solves at top level. |
| `figures.jl` | globs `runs/`, draws each archive as the kind it declares, and writes `results/<stem>.pdf` through `atomic_write`. **The only place an archive's figure is saved.** |
| `spline_energy_scan.jl` | the relative energy error over time at a ladder of time steps, archived as one `"energy"` run that `figures.jl` draws as a comparison. |
| `spline_phase_drift_scan.jl` | the error against the exact solution at the final time, at a ladder of ansatz resolutions. Prints a table and writes nothing. |
| `profile_residual.jl` | one slab's residual, timed, with its allocations and the cost of a full step. |
| `weak_initial_condition_reference.jl` | the reference run of `WeakInitialCondition` on `Wave`, written to `test/helpers/weak_initial_condition_reference.jl` with the commit, the Julia version, the `--check-bounds` flag and the dependency versions in its header. Runs in the package's own environment: `julia --startup-file=no --project=. --check-bounds=yes scripts/weak_initial_condition_reference.jl`. |
| `linear_solver_accuracy.jl` | the direct linear solve (`linear_solver = true`) against Newton, slab by slab, on the runs of the `linear_solver` testset of `test/ansatz/tensor_bspline.jl`, in `Float32` and `Float64`, and both against a `Float64` Newton reference. Prints a table and writes nothing. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/linear_solver_accuracy.jl`. |
| `action_residual_spike.jl` | the slab residual and Jacobian as the AD gradient and Hessian of the property suite's discrete action (`test/helpers/action_oracle.jl`), checked against `residual!` and its forward-mode Jacobian, `jacobian_of`, and then timed against them, with ForwardDiff and with Enzyme (Mooncake where Enzyme fails), one fresh process per backend and problem. Prints a table and writes nothing. |
| `manual_verification.jl` | the manual's verification assets, written into `docs/src/assets/` or into the directory of `--out`: `convergence_tables.md`, one table per B-spline coupling and one for the box scheme, with the errors or differences and the observed orders of the ladders of `test/verification/manufactured.jl`; `long_time_energy.svg`, the relative energy error of the four ten-period runs of `test/verification/long_time_energy.jl`, drawn by `Diagnostics.plot_energy_error`; and `long_time_energy.md`, its caption. It includes `test/helpers/manufactured.jl`, which holds the ladders and the runs that the tests assert on. Each table and the caption name the commit and the Julia version, and the script refuses a tree whose `src/`, `test/helpers/` or script differ from the commit. `julia --startup-file=no --project=scripts scripts/manual_verification.jl [--out <dir>]`. |
| `method_of_lines_derivatives.jl` | the cost of the two selections of the chain's first derivatives of `NestedSymbolicAnsatz`, `derivatives = :forwarddiff` and `derivatives = :symbolic`, on the kink of `SineGordon`, the rotating wave of `PeriodicVectorWave` and the Airy layer of `LinearLayer`: the build of the ansatz, the first call of `integrate` and the warm time per step, each in its own column, one fresh process per case and selection. Prints the versions, the machine and a table of the conditions and the times, compares no two rows, and writes nothing. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/method_of_lines_derivatives.jl`. |
| `fibred_landau_velocity_error.jl` | the velocity error of the fibred slab on Maxwellian Landau damping, which sets the bounds of the Landau testset of `test/problems/fibred_parity_vlasov.jl`: the relative error of the electric energy against the implicit-midpoint reference of `test/helpers/linearised_vp_reference.jl` at each graded and uniform velocity mesh and each Krylov rank, with the reference's own error, the temporal error of a Störmer–Verlet reference and the spatial part. Prints a table and writes nothing. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/fibred_landau_velocity_error.jl`. |
| `vftt_scaling.jl` | the wall time of `integrate` with `VariationalFTTAnsatz` on the scaling case of `test/ansatz/variational_ftt.jl` at `d = 2` and `d = 6` in `Float64`: the minimum of 3 runs after a warm-up, with `uptime`, the Julia version and the ratio, which must be below `40`; it exits non-zero otherwise. Writes nothing. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/vftt_scaling.jl`. |
| `separable_wide_atoms.jl` | the errors in time of `VariationalFTTAnsatz` for the wide atoms of `sep-2d-vftt-w1` and `sep-4d-vftt-w1`, against the reference `yoshida4_periodic_nd` of `spectral_oracles.jl` with its own error, beside the best approximation with two atoms, and beside Fourier modes, cubic splines and fixed atoms, each at its two sizes just below and just above the number of stored numbers of the ansatz, as a best approximation and as a run. Writes one table with its conditions, `separable_wide_atoms.md`, into `docs/src/assets/` or into the directory of `--out`; the table names the commit, with `-dirty` where a tracked file differs from it, and the Julia version. Tested by `test/integration/separable_wide_atoms.jl`. Runs in the package's own environment, in about three minutes: `julia --startup-file=no --project=. scripts/separable_wide_atoms.jl [--out <dir>]`. |
| `leaf_baselines.jl` | the errors in time of `LeafMethod` for transport, a speed that depends on x, Burgers and two solitons of Korteweg–de Vries, beside the slab method with fixed and with co-moving splines, a semi-Lagrangian method (a helper of the script) and `GaussLegendreMRK(1, 2)`, at equal and at larger numbers of stored numbers, with their invariants and costs; and the step in the chart for two atoms through a collision. Each part (`transport`, `speed`, `burgers`, `kdv`, `chart`) writes one table with its conditions, `leaf_<part>.md`, into `docs/src/assets/` or into the directory of `--out`; the table names the commit, with `-dirty` where a tracked file differs from it, the Julia version, the processor and the load. Includes the helpers `leaf_families.jl`, `leaf_references.jl`, `leaf_runs_setup.jl` and `two_atom_chart.jl` of `test/helpers/`. Tested by `test/integration/leaf_baselines.jl`. Runs in the package's own environment, one process per part: `julia --startup-file=no --project=. scripts/leaf_baselines.jl [--out <dir>] <part> ...`. |
| `low_vlasov_references.jl` | the converged references of `test/problems/low_vlasov_1d1v.jl` for the cases `landau`, `two_stream` and `bump_on_tail` of `test/helpers/low_reference_cases.jl`, and the errors of the Low slab against them. `reference <case>` runs the Fourier–Fourier Strang splitting of `test/helpers/nonlinear_vp_reference.jl` on the grid of the case and writes its electric energy at t = 0, 0.1, … to `test/helpers/low_<case>_reference.jl`, with the differences between three grids in each of dt, Nv and Nx, and with the commit, the Julia version, the flags and the dependency versions in its header; it throws and writes nothing where the two finer grids of a direction differ by 1e-2 or more, where the fine trace difference exceeds the coarse one, or where a value is not finite. `errors <case>` prints the trace and peak errors of the slab and of explicit position Verlet over particle grids and time steps, with the band that the Landau testset asserts, or with the factor by which the slab's error falls when the step is halved for the other two cases; it writes nothing, and throws where position Verlet repeats the slab's trace. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/low_vlasov_references.jl reference <case>` (on a tree whose helper, cases and script are committed), then `… errors <case>`. |
| `tolerance_floors.jl` | the residual floor of each solver family against the round-off bound of its steps (`roundoff_bound`): one case of the tensor B-spline and fixed-boundary slabs, the box scheme or the direct linear solve, in `Float64` or `Float32`, run at its default options, and at zero tolerances with caps of 300 and 50 iterations and a solve that does not stop at the bound. Prints each run's return code, residuals, `r₀`, bounds, iterations and convergence per step, and the largest ratio of a floor to its bound, and writes nothing. `julia --startup-file=no --project=scripts scripts/tolerance_floors.jl <case> <Float64\|Float32>`. |
| `roundoff_bound.jl` | the round-off bound of the residual against the residual floor, over the cases of `tolerance_floors.jl`, with the network of `fb-wave` run on the scaled `Wave` (`scale-fb-s=…`), the weak couplings of the tensor B-spline slab, `Wave` with its data scaled from `1e-4` to `1e4`, and the box scheme on meshes from `xstep = 0.05` to `0.0025`: at the default options, or at zero tolerances with a solve that does not stop at the bound. Prints one line per case with its return code, convergence, largest residual, bound and ratio, and the error of the field at the last step; on a tree without the bound it runs the same cases at that tree's options. Writes nothing. Its header gives the versions of the measurement. `julia --startup-file=no --project=scripts scripts/roundoff_bound.jl <Float64\|Float32> <default\|floor>`. |
| `spectral_oracles.jl` | pure-`LinearAlgebra` independent fourth-order symplectic Yoshida-4 Fourier and DST-I spectral reference integrators (1+1D periodic, 1+1D homogeneous Dirichlet, 2+1D periodic, 2+1D homogeneous Dirichlet with optional harmonic trap, and the φ⁴ field on a periodic box of any dimension) for nonlinear and non-exact PDE benchmarks. The self-checks compare each integrator but the last with an exact solution, and add a negative control for the 1+1D periodic and the 2+1D Dirichlet one; `test/integration/separable_wide_atoms.jl` checks the last, `yoshida4_periodic_nd`. The benchmark driver archives the error estimate of each reference that it builds, its difference from a refinement with twice the modes and half the time step, as `oracle_refinement_diff`. |
| `physics_diagnostics.jl` | reusable problem-specific physics diagnostics for `Wave`, `VectorWave`/`PeriodicVectorWave`, `SineGordon` (including exact Hirota kink–antikink and breather), `LinearTransport`, `LinearLayer`, and `SeparableLagrangianPDEProblem`, plus `WarpedSplineAnsatz`, `MovingAtomAnsatz`, and `ZoomComposedAnsatz` online structure diagnostics, energy oscillation-vs-drift decomposition, raw and diagonally equilibrated mass-matrix audits, canonical `SpaceTimeGalerkin`/`MethodOfLines`/`VariationalFTTAnsatz`/`ZoomComposedAnsatz` step-map extractors, time-reversibility checks, non-symplectic RK4 manifold controls, and negative-control self-checks. |
| `nonvlasov_benchmark.jl` | physics and structure-preservation benchmark driver for `Wave`, `VectorWave`, `PeriodicVectorWave`, `SineGordon`, `LinearTransport`, `LinearLayer`, and `SeparableLagrangianPDEProblem` across `BoxScheme`, `TensorBSplineAnsatz`, `CoMovingSplineAnsatz`, `NestedSymbolicAnsatz` with `MethodOfLines` (`:forwarddiff` and `:symbolic`), `VariationalFTTAnsatz`, `SpatialELMAnsatz` (including `InflowOutflow()`), `WarpedSplineAnsatz` (including `TangentAdjoint()`), `MovingAtomAnsatz` with `MethodOfLines`, and `ZoomComposedAnsatz`, with a non-symplectic RK4 control on the same reduced Lagrangian, archiving into `runs/nonvlasov/` and writing Markdown tables and `CairoMakie` figures into `results/nonvlasov/`. Takes `--tag selfcheck\|smoke\|wave1\|wave2_elm\|wave2_warped\|wave2_atoms\|wave2_zoom\|wave2_symbolic\|wave2_vftt_overlap\|longtime\|anchor_sweep\|reversibility\|all` (default `smoke`), `--problem`, `--method`, `--figures true\|false` (default `true`; the option takes the next argument as its value, whatever it is, so `--figures --tag smoke` selects no case), `--runs-dir`, `--results-dir`, and case stems as positional arguments, which select cases within the tag. The summary table names the norm of each field error, the multisymplectic residual, and beside each physics metric of a case with an exact solution its value on that solution, `<key>_exact`. The mass and L² drifts of a `LinearTransport` case come from the traces of the run under the space rule of the method, and the error of its initial projection has the keys `mass_projection_error` and `l2_projection_error`, with no `_exact` value. The `VariationalFTTAnsatz` cases in two dimensions record their error against the spectral reference, except the anchor sweep and the reversibility case, and those in four and six dimensions the error kind `no_reference`. The driver exits 1 when a run's status is not `ok` — `unconverged`, or `failed` for a case that throws — and names those runs on stderr. A case whose registry entry expects a status other than `ok`, with its reason, does not count: the driver lists it with the reason, the table marks its status `(expected)`, and its archive holds `expected_status` and `expected_reason`. The anchor sweep expects `unconverged` at `μ ≤ 1e-6`. A run whose status is not `ok` is left out of the figures. `julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag smoke`. |
| `vftt_2d_resolution.jl` | the field error of the `VariationalFTTAnsatz` case `sep-2d-vftt-smoke` of `nonvlasov_benchmark.jl`, split into the error of its tensor rule (the energy of the initial state on `nq` and on 256 nodes per axis), the time error of its midpoint rule (against an RK4 integration of the same reduced Lagrangian) and the error of its reduced model (both integrations against the spectral reference of `spectral_oracles.jl`, whose own error against 96 modes it prints too), at each `nq` it is given. Writes nothing. `julia --startup-file=no --project=scripts scripts/vftt_2d_resolution.jl [nq …]` (default `24 48 96`). |
| `order_deviation_model.jl` | the model of the order check of the RK4 testset of `test/ansatz/tangent_bubble.jl`: under the error `C₄h⁴ (1 + κh² + μh⁴ + ⋯)` of a symmetric fourth-order method, the estimate `x̂ = κh₁²` from the first error ratio, the series of the remainder `f(x/4) − f(x)/4` and its bound `\|x\|\|p₁ − 4\|/4` on `\|x\| ≤ 1/2` in the truncated model `μ = 0`, the term `−45μh₁⁴/(256 ln 2)` that this bound does not cover and the band of `μh₁⁴` that the reference allowance `2r/ln 2` admits, the first-order effect of an error of the reference or of an error floor of the computed results, and, at the test's `r`, the check on the synthetic errors `h⁴ + c h²` with the thresholds of the check and of the window `4 ± 0.3`, `h²`, `h⁴` and `h⁶`. Prints the margins and exits non-zero where an assertion fails; writes nothing. Base Julia only: `julia --startup-file=no scripts/order_deviation_model.jl`. |
| `cell_comparison.jl` | the error, the order, the energy and the jumps of the six cells of `docs/src/cells.md` for a wave with a source and for a kink and an antikink, at the step ratio 0.075 and at the largest ratio of each cell, the errors of the cells with `CharacteristicPair(tanh, 2)` over those of the other cells at the same density of unknowns, and the local law of each cell with a control. Its parts `wave`, `kinks` and `law` each write their results with the conditions into `cells_<part>.md`, in `docs/src/assets/` or in the directory of `--out`; each file names the commit, with `-dirty` where a tracked file differs from it, the Julia version, the processor and the load. Tested by `test/integration/cell_comparison.jl`. Runs in the package's own environment, in a few minutes per part: `julia --startup-file=no --project=. scripts/cell_comparison.jl [--out <dir>] <part> ...`. |
| `cell_references.jl` | the numbers that `docs/src/cells.md` and the tests of `CellAnsatz` state, from an implementation of the scheme that loads nothing of the package: `values` prints the entries of `REFERENCE` of `test/ansatz/cell_ansatz.jl`, `ratios` scans the step ratio of the six cells of the page for growth with V = 0, and `nodes` prints the error of a travelling wave with 5 and with 20 Gauss nodes. Without an argument all three run. Exits non-zero where a ratio of the scan differs from the script's `CELLS` constants (which record the largest growth-free scan ratios quoted in `docs/src/cells.md`, not the tighter table limits for P3 and P4f); writes nothing. Standard library only: `julia --startup-file=no scripts/cell_references.jl [values] [ratios] [nodes]`. |
| `work_precision_scaling.jl` | cold work-precision size-scaling benchmark across five integrator families (`bspline`, `box`, `low1d`, `vlasov_maxwell`, `vftt`) spanning spatial mesh resolution `nx`, particle count `N_p`, and tensor-train rank `R`, in `Float64` or `Float32`. Spawns one fresh child Julia process per `(family, size)` row (`--startup-file=no --check-bounds=auto`, `BLAS.set_num_threads(1)`), prints machine conditions and a Markdown table of error or relative energy drift, warm kernel and step median times/bytes (`vlasov_maxwell` reports `—` in the kernel columns because `_vm_step!` is the full splitting step), and step-time growth ratios, refuses invalid flags, families, or precisions with `ArgumentError`, and writes nothing to disk. Runs in the package's own environment: `julia --startup-file=no --project=. scripts/work_precision_scaling.jl [--quick] [--families <csv>] [--precision Float64\|Float32]`. |

The spike's gate is `--quick`, the smallest size with one sample, and `--selfcheck`, which must exit
non-zero because both of its checks reject a perturbed vector:

```sh
julia --startup-file=no --project=scripts scripts/action_residual_spike.jl --quick
julia --startup-file=no --project=scripts scripts/action_residual_spike.jl --selfcheck
julia --startup-file=no --project=scripts scripts/action_residual_spike.jl --sizes 60,120,250
```

## Adding a family

A family is one file beside `run_family.jl`, named `<family>_model.jl`, that builds its entries and
the function which runs one of them, and registers both:

```julia
const SPLINE = ((stem = "wave-spline-h0.2", label = "spline, h = 0.2", …),)

function spline_run(entry)
    …
    return Dict{String, Any}("kind" => "solution", "label" => entry.label, …)
end

register_family!(:spline, SPLINE; run = spline_run)
```

An entry is a named tuple with at least `stem`, which names its archive and its figure, and `label`,
which a report and a heading show; `smallest_entry` reads `timestep` and `xstep` where an entry
carries them. `run(entry)` returns the archive as a `Dict{String, Any}` with a `"kind"`, and
`store_run!` adds the `"stem"` and writes the file. Nothing else needs an edit: the driver includes
every model file, and the registry refuses a second family of the same name and a stem that an
earlier entry of any family holds.

A family whose entries are rows of the matrix registers a `benchmark` instead of a `run` — or both,
since the two keywords are independent — and each of its entries names `method`, `problem`, `tag`
and `resolution` beside `stem` and `label`. The registry refuses a row that lacks one of the four,
naming the stem and the field, because neither driver could select it. `benchmark(entry)` builds the
row's problem and method, runs it and returns the record of the `"benchmark"` kind;
`scripts/benchmark.jl` holds the one function every family's `benchmark` calls, and the row's
problem's display name travels as `problem_label` where the table's heading should not be the row's
selection symbol.

## No figure code lives here

Figures are built by `MultisymplecticIntegrators.Diagnostics`, in the `MultisymplecticIntegratorsPlots`
extension, which `using CairoMakie` activates. `figures.jl` reads an archive, hands it to the
diagnostics, and saves what comes back:

| want | use |
|:--|:--|
| the field over the whole slab | `Diagnostics.plot_solution` |
| the energy error of several runs over time | `Diagnostics.plot_energy_error` |
| an animation of the field over the stored steps | `Diagnostics.animate_solution` |
| the figure one archive earns, by its `"kind"` | `Diagnostics.figures` |

`Diagnostics.figures` returns the figure and names nothing: the archive's `"stem"` is what
`figures.jl` calls the file, so the naming is the renderer's and the drawing is the extension's.

Fonts, line widths and colours come from `Diagnostics.plot_theme()`, which the figure methods
apply themselves, so changing the theme restyles every figure. A figure's own extent is not the
theme's: the extension sizes it from `FIGURE_WIDTH` and `PANEL_HEIGHT` per panel, and the `figsize`
keyword overrides that.

## The archive schema

One JLD2 file per run, `runs/<stem>.jld2`. `"kind"` says what shape of figure the run draws and
`"stem"` names the archive and its figure. `store_run!` refuses a data set without a `"kind"` and a
stem that `load_runs` would not find: an empty one, one that starts with a dot, which is the mark of
a temporary, and one that holds a path separator. `figures.jl` refuses a kind it cannot draw — a
figure guessed at would be drawn from the wrong keys.

| kind | keys |
|:--|:--|
| `"solution"` | `"kind"`, `"stem"`, `"label"`, `"problem_label"`, `"timestep"`, `"t"`, `"x"`, `"u"` (one matrix per component) |
| `"energy"` | `"kind"`, `"stem"`, `"title"`, `"labels"`, `"t"` and `"errors"` (one vector per series) |
| `"pareto"` | `"kind"`, `"stem"`, `"title"`, `"labels"`, `"dofs"`, `"errors"`, and optional `"cond_M"` and `"rel_dE"` (one vector per series) |
| `"benchmark"` | `"kind"`, `"stem"`, `"label"`, `"method"`, `"problem"`, `"tag"`, `"resolution"`, `"parameters"`, `"status"`, `"exception"`, `"message"`, `"failed_at_step"`, `"steps"`, `"t"`, `"x"`, `"u"`, `"converged"`, `"residuals"`, `"initial_residuals"`, `"iterations"`, `"error"`, `"error_kind"`, `"reference_stem"`, `"energy_drift"`, `"charge"`, `"cost"`, `"wall_per_step"`, `"wall_time"`, `"pid"`, `"load"`, `"threads"`, `"blas_threads"`, `"julia"`, `"check_bounds"`, plus `"momentum_drift"` and `"multisymplectic_residual"` for `MultisymplecticPDEProblem` rows |

Every key is read: the `"solution"` figure reads the run's identity, its time step and its three
value arrays, and nothing else is stored. A run's energy error is reported by the run that computed
it rather than archived, because it is a diagnostic of the run and a stored copy could only disagree
with it.

The `"benchmark"` kind is the matrix's row: one method on one problem at one resolution, with a
series for every stored step. `"status"` is `:ok`, `:unconverged` or `:failed`, and a row that
failed is archived rather than dropped — `"exception"` names the exception's type, `"message"` the
first line of its text, and `"failed_at_step"` the step that threw, `0` for the construction of the
integrator, with the stats of the steps before it. A step whose solve returns the status `NONFINITE`
or `SINGULAR` ends the run as a step that throws does: `"exception"` is then `"SolverStatus"` and
`"message"` names the status's code. `"converged"`, `"residuals"`,
`"initial_residuals"`, `"iterations"`, `"error"`, `"energy_drift"` and `"cost"` hold one entry per
stored step; `"wall_per_step"` holds one entry per step after the first and `"wall_time"` their sum.
Rows on `MultisymplecticPDEProblem` also store `"momentum_drift"` (one entry per stored step) and
`"multisymplectic_residual"` (maximum absolute cellwise discrete 2-form residual over stored traces
when `steps ≥ 2`, `NaN` otherwise or if the residual solve fails).
`"error_kind"` is `"exact"` where the problem has an exact solution, and `"reference"` where it has
none: the finest row of a method on that problem records `NaN` and names itself in
`"reference_stem"`, and each coarser row records its difference from that row at the times and nodes
the two share. `"charge"` is the rotation charge of a density with that symmetry and `nothing` for
one without it. `"parameters"` is the row's method-defining fields and not the problem's.
`"pid"`, `"load"`, `"threads"`, `"blas_threads"`, `"julia"` and `"check_bounds"` are what the timing
means.

`benchmark_tables` writes one Markdown table per problem and final time of a selection, with a row
per archive — its status included, so a run that failed is in the table — and the eight unconverged
records of the old stack appended to the `Wave` and `SineGordon` tables of their own final time as
`historical`. An archive's final time is the time of its last stored step, the last entry of its
`"t"`, and an archive that stored no step is in a table of its own; `figures.jl` draws the panels by
the same groups and names a table `<problem>-t<final time>.md`, so that no panel and no table
compares errors at two times. Every family's rows of one problem end at one time: every family's
rows of `Wave`, `SineGordon` and `VectorWave` end at `t = 0.2`. Those records are data and not an
oracle: the matrix reproduces none of them. A record's energy error is the old stack's
relative error of its slabs' quadrature energy, so it stands in the energy-drift column where a live
row's drift stands, and its error cell is a dash; a `SineGordon` record's energy is that of the old
density, whose vacuum has the energy density `−2`, so the same absolute deviation reads about twice
as large there as in a live row.

Every file the scripts write under `--runs-dir` and `--results-dir` is written through
`atomic_write`: a sibling temporary carrying the destination's extension, renamed over it. Its name
starts with a dot, which the archive reader skips, so a temporary that a killed writer leaves behind
is never read as a result. A writer that throws leaves the earlier file whole and removes its
temporary, so a failed write is never read as a result either.

### Naming

**One scheme: `<problem>-<family>-h<timestep>`**, so sorting a directory groups the methods of one
problem together and the steps of one method; a run that compares several steps rather than fixing
one is named for its study instead (`wave-spline-energy`). An archive and its figure share the stem,
because the renderer globs the directory rather than consulting a registry.
