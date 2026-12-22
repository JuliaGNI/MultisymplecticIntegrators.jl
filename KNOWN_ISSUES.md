# Known issues

Defects found in review and recorded, not fixed. Each entry names its kind and its evidence.

### K7 · The four problem constructors repeat themselves.

- location: `src/problems/wave.jl`, `src/problems/sine_gordon.jl`,
  `src/problems/linear_transport.jl`
- evidence: each `problem` function of `Wave`, `VectorWave`, `SineGordon` and `LinearTransport`
  converts its spans, builds the two closures and calls `LagrangianPDEProblem` in the same way,
  about twenty lines four times. One shared constructor taking the three exact functions would
  remove about sixty lines. Recorded rather than done, because the shared form has to be chosen
  against the boundary interface that the slab core defines.
- kind: defect
- found: 2026-10-26

### K21 · The `WAVE_GALERKIN_BSPLINE` record is an unconverged solve of a singular layout.

- location: `test/helpers/reference_values.jl:45`
- evidence: the entry's own Newton record is `iterations = [9, 11, 8, 5, 5]` with
  `residual = [9.92e-6, 5.43e-5, 3.28e-4, 1.95e-3, 1.28e-2]` and `converged = Bool[1, 1, 1, 1, 1]`:
  `isconverged` reports a solve whose residual grows by three orders over the run. Its value at
  `x = 0` reaches `-0.256` where the Dirichlet data of the problem is `0`, its `energy_error` reaches
  `4.6867`, and its `u` differs from the exact solution of `Wave` by `1.60e-4 … 2.56e-1`. The layout
  those values come from constrains the two corner functions of its multiplier basis twice, which
  leaves the first slab's Jacobian rank deficient by two (§Audit 2.8), so the record is an iterate
  and not a solution. It is kept as the record of that run and is not a reference: the two
  couplings that replace the family are compared with closed forms, and a later part that wants a
  full-multiplier comparison takes a converged solve of the corner-dropped layout.
- kind: defect
- found: 2026-10-28

### K22 · The `SINE_GORDON_GALERKIN_BSPLINE` record stops seven orders of magnitude above its tolerance.

- location: `test/helpers/reference_values.jl:67`
- evidence: the entry's `iterations = [6, 16, 12]` end at
  `residual = [4.88e-8, 2.27e-8, 6.55e-9]`, where `SOLVER_OPTIONS` asks for
  `f_abstol = 1.7763568394002505e-15` and the converged entries of the same file reach `1e-15`. Its
  `energy_error` runs `-7.17e-7` to `2.27e-7`, and its last step's is `7.40e-8`. It is the same
  full-multiplier layout as K21, so it is a record of that layout's run and not a reference:
  sine-Gordon's order at the head is measured against its exact solution instead.
- kind: defect
- found: 2026-10-28; one issue with K21

### K51 · `integrate!` applies a method's initial guess twice, so a guess that reads state it writes starts the step from its own output.

- location: `src/core/integrate.jl` `solve!(init(solution, integrator, 1, ntime(solution)`,
  `src/core/slab_integrator.jl` `initial_guess!(sol, history, params, int)`
- evidence: GeometricIntegratorsBase's `solve!` drives each step with
  `integrate!(solstep, integrator)`, which calls `initial_guess!` (GeometricIntegratorsBase
  0.8.0, `src/integrate.jl:21`) and then `integrate_step!`, which calls it again
  (`src/core/slab_integrator.jl` `initial_guess!(sol, history, params, int)`). A guess whose fit
  and target read the block's parameter vector measures its own first output on the second
  application. Measured on `Wave` over two steps with the fixed-boundary network of a spatial
  network and a bubble network, step 2's datum `φ₀` differs from step 1's solved `φ₁` by `5.90`
  at `Sx = St = 4` and by `0.427` at `Sx = 8`, `St = 10`, and by `0` through `integrate_step!`
  alone. The double call is the base's; the fixed-boundary family keeps its datum and its
  momentum in the copies `coupling_update!` writes (`q_next`, `p_next`), so that a second
  application of its `Continuation()` guess cannot move the level or the momentum the next slab
  reads.
- kind: upstream
- found: 2026-11-09

### K54 · A reference run that itself failed part-way makes the driver throw after every row has archived.

- location: `scripts/benchmark.jl:265` (`fine_time_rows`), reached from `main` through
  `attach_references!`
- evidence: a problem without an exact solution whose finest run fails at a step raises
  `ArgumentError: the time 0.2 of the coarse run is not a time of the finer run` from
  `fine_time_rows`, so the driver ends with an exception after every selected row has written its
  archive. No registered row is measured against a reference run, so the input lies outside every
  clause's domain and nothing in the suite reaches it; comparing at the times both runs stored, and
  recording `NaN` past them, would make it a result.
- kind: defect
- found: 2026-11-11

### K56 · The box scheme copies the initial level into its cache twice on the first step.

- location: `src/baselines/box_scheme.jl` `function initial_guess!(` and
  `function read_initial_level!(`
- evidence: `initial_guess!` copies `sol.u`, `sol.v` and `sol.w` into the cache when
  `c.steps == 0`, and `integrate_step!` then calls `read_initial_level!`
  (`c.steps == 0 && read_initial_level!(c, sol)`), which copies the same three arrays again.
  Removing the second copy makes a bare `integrate_step!` start from a zero cache, so the choice of
  the one copy that stays is a design decision.
- kind: dead code
- found: #59

### K66 · No forced run has a space span other than `[0, 1]` or a time span that starts away from `t = 0`.

- location: `test/helpers/manufactured.jl:65`
- evidence: every forced problem of the tests is `manufactured_problem`, on the spans
  `(0, tend)` and `(0, 1)`. On `x ∈ [0, 1]` a physical position and a position on the unit
  interval agree, so no test tells the space nodes at which the slab and the box scheme read the
  forcing from their unit-interval counterparts. The slab reads it at the nodes `xnodes` of
  `quadrature_points(c.ansatz)` and at the time `slab_start(problem, sol) + h·t̂`
  (`add_forcing!` in `src/core/slab_integrator.jl`); the runs of several steps reach the time
  offset, but none starts at a time other than `0`.
- kind: missing test
- found: #72

### K77 · The hard-constraint lifting on a Dirichlet B-spline ansatz does not converge on `Wave`: its slab Jacobian is singular to round-off.

- location: `src/couplings/hard_constraint_lifting.jl`
- evidence: the call that `docs/src/bspline.md` shows and does not run, `integrate(problem,
  SpaceTimeGalerkin(ansatz, HardConstraintLifting()))` with `Wave.problem(timespan = (0.0, 0.2),
  timestep = 0.1, xstep = 0.05)` and `TensorBSplineAnsatz(degree = 2, ncells = (1, 20),
  xspan = (0.0, 1.0), x_boundary = Dirichlet())`, records on macOS `iterations = [9, 18]`,
  `residuals = [0.026945, 0.026945]` from `initial_residuals = [0.026946, 0.026947]` and
  `converged = [false, false]`, on Julia 1.13.4. On ubuntu-latest the same call throws
  `SingularException: matrix is singular; factorization failed. Zero pivot found at index 59` from
  SimpleSolvers' `ldiv!` (the Documentation job of CI run 44897936595 on pull request #82). The
  slab Jacobian at zero that `linear_solver = true` factorises, read as
  `jacobianmatrix(solver(int))` after `integrate(int)`, is 60 × 60 with numerical rank 40 on
  macOS, Julia 1.13.4: its 40th singular value is `0.0987`, the 41st `1.69e-16` and the smallest
  `4.7e-19`, against a largest of `1.057`. Under `CoefficientRestriction` the same ansatz gives a
  40 × 40 Jacobian of full rank, smallest singular value `0.0827`, and converges at both steps in
  one iteration, as under `WeakInitialCondition` on the same page. The kernel of 20 dimensions is
  measured in `Float64`; whether it is exact is open. The testset
  "L5 a B-spline ansatz runs under the lifting" of `test/couplings/hard_constraint_lifting.jl`
  runs this arm on another configuration, `lifting_problem` with `ncells = (2, 5)` and
  `FitTo(ExactSolution())`, logs its iterations and residuals with `@info`, and asserts nothing
  about their convergence. Whether the arm must converge is open. The figures above are those of
  SimpleSolvers' `Newton`. Under the default GeometricSolvers `Newton`, whose linear solve is
  `LUFactorization` and whose globalization is `DogLeg()`, the same call on macOS ends both steps
  at `LINESEARCH_FAILED` and records `iterations = [5, 8]`, `residuals = [0.026945, 0.026944]`
  from `initial_residuals = [0.026946, 0.026944]` and `converged = [false, false]` (Julia 1.13.4,
  GeometricSolvers 0.1.4 and 0.1.5).
- kind: not verified
- found: 2026-11-21

### K79 · Documenter renders the two Markdown assets of `docs/src/assets/` as pages of their own.

- location: `docs/src/assets/convergence_tables.md`
- evidence: a build of the manual writes `docs/build/assets/convergence_tables.html` and
  `docs/build/assets/long_time_energy.html` beside the page *Verification*, which reads both files
  with `Markdown.parse` (`docs/src/verification.md:22`, `:32`). Neither page is in the `pages` of
  `docs/make.jl`, so each is reachable by its URL and from no menu.
- kind: docs
- found: 2026-11-21

### K81 · Three library pages of the manual are above Documenter's `size_threshold_warn`.

- location: `docs/src/ansatz.md`
- evidence: a build of the manual warns "Generated HTML over size_threshold_warn limit" for
  `couplings.md` (129.05 KiB), `library.md` (141.24 KiB) and `ansatz.md` (153.52 KiB), against
  `size_threshold_warn` 100 KiB and `size_threshold` 200 KiB. Each of the three pages holds an
  `@autodocs` block.
- kind: docs
- found: 2026-11-21

### K83 · `src/couplings/weak_multipliers.jl` has 650 lines, against a target of about 350.

- location: `src/couplings/weak_multipliers.jl`
- evidence: `wc -l src/couplings/weak_multipliers.jl` prints `650`. The file holds
  `WeakInitialCondition` and `WeakInitialAndBoundaryConditions`, and the audit of 2026-10-31 set
  its target at about 350 lines. Its ansatz-specific methods are for `TensorBSplineAnsatz`
  (`src/couplings/weak_multipliers.jl`
  `function space_multiplier_indices(c::MultiplierCoupling, a::TensorBSplineAnsatz)`). The redraw
  of the kernels and couplings (`e7df04f`) left 395 lines, as
  `git show e7df04f:src/couplings/weak_multipliers.jl | wc -l` prints.
  The file still contracts its trace tables in `row_dot` (`src/couplings/weak_multipliers.jl`
  `function row_dot(`) for `coupling_update!` and `project!`, while `TensorBSplineAnsatz`
  residual evaluation uses precomputed sparse coupling matrices. The file stays above target until
  the rewrite to about 350 lines.
- kind: defect
- found: 2026-10-31

### K84 · The direct linear-solve slab Jacobian (`linear_solver = true`) is dense and built by ForwardDiff over the whole residual.

- location: `src/core/slab_integrator.jl`
  `J = jacobian_of((b, z) -> residual!(b, z, sol, params, int)`
- evidence: nonlinear `Newton` solves on `TensorBSplineAnsatz`, `CoMovingSplineAnsatz`, and
  `BoxScheme` assemble colored sparse Jacobians (`AutoSparse` + `KnownJacobianSparsityDetector` in
  `src/core/sparsity.jl`), whereas `linear_solver = true` still builds a dense Jacobian via
  `jacobian_of` and factorises it in a dense `GeometricSolvers.LinearSolver`. Sparse assembly and
  factorisation for `linear_solver = true` on
  B-spline slabs remain deferred.
- kind: defect
- found: 2026-10-31

### K89 · A problem constructor throws `OutOfMemoryError` for an `xstep` whose grid an `Int` counts but memory cannot hold.

- location: `src/problems/lagrangian_problem.jl:100`
- evidence: `_xgrid` (`:268-276`) refuses only a count that is not below `typemax(Int)`, and the
  constructor then calls `ics_function(collect(grid), params)`. `Wave.problem(xstep = 1e-17)`
  asks for about `10^17` points and throws `OutOfMemoryError` from `collect`, not an
  `ArgumentError` that names `xstep`. A bound on the memory of the grid is a design choice that
  the constructor does not make.
- kind: defect
- found: #85

### K97 · A step that a GeometricSolvers method ends at `MAXITERS`, `STALLED` or `LINESEARCH_FAILED` warns twice.

- location: `src/core/integrate.jl` `function (callback::TraceCallback)(run, n, status)`;
  GeometricIntegratorsBase 0.8.0, the warning of its run on a failed status
- evidence: GeometricIntegratorsBase's run warns "GeometricSolvers returned <code> at timestep
  n=… (failure k of this run); the run goes on" at the failures 1, 2, 4, 8, … of the run, and the
  callback of `integrate` warns "The nonlinear solve did not converge at timestep n=…" at each step
  whose residual fails `step_converged`. The testset "a step capped at zero iterations" of
  `test/integration/geometric_solvers.jl` (`Wave`, the B-spline slab, two steps,
  `solver = GeometricSolvers.Newton()`, `min_iterations = 0, max_iterations = 0`) asserts the four
  warnings in order: `MAXITERS` at step 1, step 1, `MAXITERS` at step 2, step 2. One warning per
  unconverged step needs one of the two sources to yield to the other: the run's warning belongs
  to GeometricIntegratorsBase, and the callback's to this package. The default solver of every
  family but the fixed-boundary network, whose default is a `Fallback` of `Newton` methods, is a
  GeometricSolvers `Newton`, so a run that names no solver reaches it:
  the testsets R1a and R1b of `test/integration/integrator_shell.jl` assert the interleaved
  warnings on the default.
- kind: defect
- found: 2026-12-02; a limit of the chosen form: the change that brings in GeometricSolvers
  methods keeps both warnings and records the doubled one

### K101 · A B-spline direct linear run allocates a fixed amount per run more than on SimpleSolvers' linear solver, because its first factorisation takes a new Jacobian from `jacobian_of`.

- location: `src/core/slab_integrator.jl`
  `J = jacobian_of((b, z) -> residual!(b, z, sol, params, int)` (the Jacobian and its
  factorisation)
- evidence: on the B-spline slabs of `Wave` and `VectorWave` (`h = 0.05`, `xstep = 0.25`,
  `degree = 2`, `n = 3`, `ncells = (2, 4)` and `(2, 12)`, under `CoefficientRestriction()` and
  `WeakInitialAndBoundaryConditions()`, in `Float32` and `Float64`), the difference of
  `@allocated integrate(int)` at 20 and at 10 steps is the same as at `b6369c2` in all 16
  configurations, from 1633.6 B to 14412.8 B per step: a step allocates no more. Per run, a direct
  run allocates 11.7 kB (`Float32`, `Wave`, `CoefficientRestriction()`, `(2, 4)`, 12 unknowns) to
  439.5 kB (`Float64`, `VectorWave`, `WeakInitialAndBoundaryConditions()`, `(2, 12)`, 152 unknowns)
  more than at `b6369c2`. `jacobian_of` of a linear function of the same size allocates all but
  7.6 kB to 12.0 kB of it (2768 B and 428240 B in those two configurations), and
  `GeometricSolvers.refactorize!!` 80 B. The held solver's field `linear_solver::Union{Nothing, LS}`
  (`src/core/slab_integrator.jl` `mutable struct SpaceTimeGalerkinCache{`) is concretely typed, so
  `direct_solve!` incurs no run-time dispatch. Each figure is the smallest `@allocated` of three
  runs on a built integrator after a first run (Julia 1.13.4, GeometricSolvers 0.1.4, 1 BLAS thread,
  `--check-bounds=auto`, MultisymplecticIntegrators `b6369c2` against `8863349`).
- kind: defect
- found: 2026-12-04; a limit of the chosen form: the direct step's Jacobian comes from `jacobian_of`
  by the decision of the direct mode's port to GeometricSolvers

### K104 · A Newton step at `BigFloat` on the default of the co-moving spline and the warped spline slab throws, because GeometricSolvers' dense SVD takes only LAPACK element types.

- location: `src/ansatz/comoving_spline.jl`
  `function default_solver(::SpaceTimeGalerkin{<:CoMovingSplineAnsatz})`,
  `src/ansatz/warped_spline.jl`
  `function default_solver(::SpaceTimeGalerkin{<:WarpedSplineAnsatz})`; GeometricSolvers' dense
  SVD
- evidence: on `Wave.problem(T = BigFloat, timestep = 0.05)` over one step, a co-moving spline
  slab (`degree = 2`, `ncells = (1, 4)`) and a warped spline slab (`degree = (1, 3)`,
  `ncells = (1, 4)`), each on `xspan = (0, 1)` with `CoefficientRestriction()` and
  `xstep = 0.25`, build with `SVDFactorization{Nothing, BigFloat}` and throw `MethodError: no
  method matching factorize!!(::GeometricSolvers.DenseSVD{Matrix{BigFloat}, …}` at the first step
  (Julia 1.13.5, GeometricSolvers 0.1.10, GeometricIntegratorsBase 0.8.4). The third rung of the
  fixed-boundary network's `Fallback` takes the same SVD, and the network refuses a `BigFloat`
  `xspan` when it is built, so no run reaches it. The B-spline
  slab (`degree = 2`, `ncells = (2, 4)`, `n = 3`, `x_boundary = Dirichlet()`,
  `CoefficientRestriction()`, `xstep = 0.25`) and the box scheme converge on the default in one
  iteration, and on SimpleSolvers' `Newton()` in two (Julia 1.13.4, GeometricSolvers 0.1.5,
  GeometricIntegratorsBase 0.7.4, arm64 macOS).
- kind: upstream
- found: 2026-12-05, issue #98; a limit of the chosen form: GeometricSolvers' `Newton` with a
  dense SVD is the default of the co-moving and warped spline families, with no fallback at
  `BigFloat`

### K108 · The default solver stops a linear B-spline slab after one Newton step, and in `Float32` that step leaves the error of A3a's finest mesh above the discretisation error.

- location: `test/couplings/weak_multipliers.jl` `@testset "A3a the two bases agree` (A3a)
- evidence: A3a's slab (`wave_ansatz(T; ncells = (2, cells), x_boundary = Free())` under
  `WeakInitialAndBoundaryConditions`, `cells ∈ (5, 10, 20)`) is linear, and the default
  GeometricSolvers `Newton` accepts it after one iteration at GeometricIntegratorsBase's
  `min_iterations = 1`. In `Float32` the observed order of the fine pair is then `1.819` for the
  Lagrange multiplier basis and `2.216` for the B-spline basis, against `3.398` and `3.283` with
  `min_iterations = 2`, the second step SimpleSolvers took; in `Float64` the two pairs reach `3.97`
  and `4.01` with `min_iterations = 2`. A3a passes `min_iterations = 2`; the default keeps
  `min_iterations = 1` (Julia 1.13.4, GeometricSolvers 0.1.4 and 0.1.5, GeometricIntegratorsBase
  0.7.4).
- kind: defect
- found: 2026-12-05; a limit of the chosen form: the default keeps the stop of its options

### K111 · The oblique 3D3V Landau testset bounds the error of its hybrid run loosely and the error of its Halton run not at all.

- location: `test/problems/low_vlasov_3d3v.jl` `Oblique 3D3V nonlinear Landau`
- evidence: the testset compares the electric energy density of two `:energy_conserving` runs
  (`alpha = 0.5`, `h = 0.1`, `t ∈ [0, 5]`, `degree = (2, 2, 2)`, `ncells = (6, 6, 6)`,
  `velocity_stretch = 1.6`) with the 1D1V Fourier–Fourier Strang reference of
  `test/helpers/nonlinear_vp_reference.jl` at `‖k‖₂ = 0.5`, on 48 × 96 nodes with `Vmax = 5.5`.
  The relative L² error of the hybrid run (`nparticles = (6, 6, 6, 64)`) is `0.1768`, and the test
  asserts `err_hyb < 0.22` (`test/problems/low_vlasov_3d3v.jl` `@test err_hyb < 0.22`). The error
  of the Halton run (`nparticles = 4096`) is `1.488`, and the test asserts no accuracy for it, only
  convergence, the energy, the Gauss residual and the momenta. The reference does not limit either
  figure: its own error against a reference on 96 × 256 nodes with `dt = 0.025` and `Vmax = 7` is
  `5.59e-4`. Neither bound comes from a converged reference or from an error estimate of the 3D
  fixture. The 2D2V test asserts `2e-2` for its tensor run and `1e-1` for its Halton run
  (`test/problems/low_vlasov_2d2v.jl` `@test err_t < 2e-2`,
  `test/problems/low_vlasov_2d2v.jl` `@test err_h < 1e-1`). A bound on the Halton run needs a
  change of its fixture first; the change and both bounds are open. Each figure is from a fresh
  `julia --startup-file=no` process on `0178b09`, Julia 1.13.5, `--check-bounds=auto`.
- kind: missing test
- found: #109

### K115 · The weight normalisation of the 1D1V and 2D2V seeding overflows or underflows at a large `f₀` or a strong velocity stretch.

- location: `src/couplings/low_variational_2d.jl` `function _seed_low_2d_particles(`
- evidence: both `_seed_low_2d_particles` and `_seed_low_particles`
  (`src/couplings/low_variational.jl` `function _seed_low_particles(`) form the raw weights and
  then divide by `sum(w)`, so a raw weight or their sum can leave the range of `T`. In `Float32`,
  the 2D2V seeding gives `NaN` weights at `f₀ = 1f38`, and throws "integrates to zero" at
  `velocity_stretch = 80`; the 1D1V seeding gives all-zero weights at `f₀ = 1f38`. The 3D3V seeding
  does not have the defect: `_seed_low_3d_particles` carries each weight as a significand and a
  binary exponent (`frexp`, `ldexp`) and normalises on those. The same normalisation is the fix.
- kind: defect
- found: #109

### K116 · The shortcut threshold of the 2D2V cell-split path average is shared by both axes.

- location: `src/couplings/low_variational_2d.jl` `scale = max(Lx, Ly, abs(x0), abs(y0), one(T))`
- evidence: `_low2d_eval_grad_cellsplit!` takes the midpoint shortcut when both `|dx|` and `|dy|`
  are below `16 * eps(T) * scale`, and `scale` is one number for both axes. In `Float32` with
  `x0` at `2^20`, `scale` is about `2^20`, so a path that moves in `y` alone takes the midpoint
  shortcut: the result is `1.2` where the exact value is `-0.19999999`. The 3D3V slab compares
  each displacement with the scale of its own axis. The same comparison per axis is the fix.
- kind: defect
- found: #109

### K117 · The cell-split loops of the 1D1V and 2D2V paths can stall in `Float32`.

- location: `src/couplings/low_variational.jl` `rem -= seg`
- evidence: a call of `_low_eval_cellsplit_avg!` over a span of `2^25` in `Float32` did not return
  in 90 s (probed). By reading, the loop `rem -= seg` stops shrinking when `seg` falls below the
  spacing of the floats at `rem` or at `cur_x`. The 2D2V loop of `_low2d_eval_grad_cellsplit!`
  (`src/couplings/low_variational_2d.jl` `tau_next = tau + dtau`) advances `tau` by the same kind
  of step, and has the same defect by reading only; it is not probed. The 3D3V slab raises an
  `ArgumentError` for such a span. The same guard is the fix.
- kind: defect
- found: #109

### K118 · The 1D1V and 2D2V `integrate` convert `tol` without a check of the result.

- location: `src/couplings/low_variational.jl` `convert(T, c.tol)`
- evidence: `convert(T, c.tol)` in `_integrate_low` and in `_integrate_low_2d`
  (`src/couplings/low_variational_2d.jl` `convert(T, c.tol)`) takes any value. In `Float32`,
  `tol = 1e40` becomes `Inf` and `tol = 1e-50` becomes `0`; the fixed-point iteration then
  accepts every iterate or none. This is by reading only for the 1D1V and 2D2V paths. The 3D3V
  slab rejects both values. The same check is the fix.
- kind: defect
- found: #109

### K119 · The docstrings of the 1D1V and 2D2V `integrate` say that `times` ends at `timespan(problem)[2]`.

- location: `src/couplings/low_variational.jl` `step timestamps from`
- evidence: `times` ends at the last whole step, which reaches `timespan(problem)[2]` only when
  `timestep(problem)` divides the span. The 2D2V docstring
  (`src/couplings/low_variational_2d.jl` `step timestamps from`) says the same. The docstring of
  the 3D3V `integrate` states the last whole step.
- kind: docs
- found: #109

### K120 · `prod(nparticles)` overflows `Int` silently in the 1D1V and 2D2V ansätze and their seeding.

- location: `src/ansatz/low_flowmap_2d.jl` `nparticles::NTuple{4, Int}`
- evidence: `LowFlowMap2DAnsatz` checks `iseven(prod(p))` and `_seed_low_2d_particles` computes
  `np = nxp * nyp * nvxp * nvyp`; both wrap on overflow, and the wrapped product is used (probed
  in 2D2V). `LowFlowMapAnsatz` (`src/ansatz/low_flowmap.jl` `nparticles::Tuple{Int, Int}`) takes
  `p[1] * p[2]` and `npx * npv` the same way; the 1D1V case is by reading only. The 3D3V
  constructor throws an `ArgumentError` on overflow. The same check is the fix.
- kind: defect
- found: #109

### K121 · The 2D2V Poisson solve detects its constant mode with one absolute eigenvalue threshold, so a long axis loses physical modes.

- location: `src/couplings/low_variational_2d.jl` `ltol = T(100) * eps(T) * lmax`
- evidence: `_integrate_low_2d` drops each mode with `lam_x[i] + lam_y[j] ≤ ltol`, where `ltol`
  is `100 * eps(T)` times the largest eigenvalue over both axes. The eigenvalues of an axis scale
  as `1 / L²`, so the modes of a long axis lie below the threshold. Probed on a 3D3V slab with the
  same threshold, on a `Float32` box `(1, 1, 400)`: the electric energy `E1` is `5.2e-13` where
  about `1.05e5` is right. The 2D2V solve has the same threshold and is not probed. The 3D3V slab
  zeroes one constant mode per axis. The same treatment is the fix.
- kind: defect
- found: #109

### K122 · The docstring of `oblique_landau_2d` claims rotational invariance without its condition.

- location: `src/problems/low_vlasov_problem.jl`
  `rotational invariance matches 1D1V Landau damping at wavenumber`
- evidence: the docstring says that for `B0 == 0` the run matches 1D1V Landau damping at
  `‖k‖₂`. That holds for the unbounded Maxwellian only. The velocity domain is the cube
  `[-vmax, vmax]²`, which is not rotation-invariant, so the match is approximate and its error
  depends on `vmax`. The docstring needs the condition.
- kind: docs
- found: #109

### K123 · The benchmark driver does not end a row on a `NaN` in a copied state, where `integrate` ends the run.

- location: `scripts/benchmark.jl` `function drive_steps(`
- evidence: `drive_steps` ends a row on a step that throws and on a status for which `ends_run` is
  true (`NONFINITE`, `SINGULAR`), and otherwise copies the state into the solution and goes on. A
  direct linear step returns only `SUCCESS` or `MAXITERS`, so a `NaN` state of such a step is
  copied, the row goes on and is archived `:ok` or `:unconverged`. `integrate` runs
  GeometricIntegratorsBase's `solve!`, which checks the copied state for a `NaN` and, under the
  default `on_failure = :warn`, ends the run with `ReturnCode.Unstable` and a warning
  (GeometricIntegratorsBase 0.8.0, `src/integrate.jl:313`, `# check for NaNs`); under `:error`
  the `MAXITERS` of the step throws first. The archive schema has no field for this end, so the
  fix needs a decision on how to archive such a row. The recommended fix: after
  `copy!(solution, current(solstep), n)`, test the copied state for a `NaN` and end the row as a
  failed row, archived `:failed` with `"exception" = "NonFiniteState"` and a `"message"` that names
  the step, with a test that runs a direct linear row on a problem whose step state is `NaN` and
  asserts the row, the exception and the step.
- kind: defect
- found: 2026-12-12

### K129 · A finite positive `Lv` at either end of the floating-point range gives a `RationalChebyshevKvHAnsatz` run of no meaning, or a misleading error.

- location: `src/ansatz/rational_chebyshev_kvh.jl` `function RationalChebyshevKvHAnsatz(;`
- evidence: the guard `isfinite(LvT) && LvT > zero(T)` admits `Lv = nextfloat(0.0)`, and the weight
  `w_χ = Lv π/Nv` and some nodes `vⱼ = Lv yⱼ/sⱼ` underflow. With `Nx = 8`, `Nv = 8` on the Landau
  preset, `integrate` throws `ArgumentError: the start has zero norm: initial_distribution
  vanishes at every quadrature point`, which blames `f₀`. A critic's run with another grid
  returned `NaN` energies, a norm of `1.9e-322` and `converged = false`. At the other end,
  `Lv = floatmax(T)/2` passes the guard in `Float64` and `Float32`, the outer nodes `vⱼ`
  overflow to `±Inf`, and `kvh_initial_state` on the Landau preset with `Nx = 3`, `Nv = 8`
  throws `DomainError with Inf: Cannot be NaN or Inf.` from `exponent`, not an `ArgumentError`.
  A lower and an upper bound on `Lv`, or on `w_χ`, are the fix, and their values are a decision
  of the plan.
- kind: found late
- found: 2026-12-14, the decided edge "`Lv` finite and `> 0`" of the ansatz's spec

### K140 · The start of a `RationalChebyshevKvHAnsatz` costs about `Nv² log Nv` per x node, so a fine velocity grid takes tens of seconds before the first step.

- location: `src/ansatz/rational_chebyshev_kvh.jl` `uniform = [m / nu for m in 1:(`
- evidence: `kvh_initial_state` puts first panels `w_χ = Lv π/Nv` apart in `s = uv` up to
  `s = |vⱼ|`, so node `j` starts with about `Nv |yⱼ|/(π sⱼ)` panels, and the sum over the nodes
  grows about as `Nv² log Nv`. A critic's warm-session timings of `kvh_initial_state` on the Landau
  preset with `Nx = 8`: `Nv = 64` 0.35 s, `Nv = 256` 0.51 s, `Nv = 1000` 6.2 s, `Nv = 2000` about
  25 s. No clause bounds the cost. Breaks only where the integrand is not negligible would lower
  it; the uniform breaks are the form that the ansatz's spec prescribes.
- kind: found late
- found: 2026-12-14, the start-amplitude requirement of the ansatz's spec (uniform breaks)

### K142 · The total energy of a `RationalChebyshevKvHAnsatz` run deviates by an amount that is not monotone in `Nv` or `Nx`, from `3.4e-5` to `0.55` on the Landau preset.

- location: `src/ansatz/rational_chebyshev_kvh.jl` `function _kvh_record(`
- evidence: `maximum(energy_error(problem, ansatz, integrate(problem, ansatz)))` on
  `NonlinearVlasovPoisson.landau_damping(; alpha = 0.05, k = 0.5, timespan = (0.0, 6.0),
  timestep = 0.05)` with `RationalChebyshevKvHAnsatz(; Nx, Nv, Lv = 3.6, Vc = 7.0)`, `Float64`,
  Julia 1.13.5, every run converged:

  | `Nv` \ `Nx` | 6 | 7 | 8 | 9 | 10 | 12 |
  |--:|--:|--:|--:|--:|--:|--:|
  | 32 | 2.92e-3 | 4.10e-3 | 9.68e-3 | 2.48e-2 | 2.70e-2 | 2.75e-2 |
  | 48 | 6.33e-3 | 6.99e-2 | 1.74e-2 | 9.57e-3 | 6.48e-3 | 1.19e-2 |
  | 64 | 7.80e-2 | 5.12e-3 | 9.03e-4 | 6.26e-2 | 3.76e-3 | 2.54e-3 |
  | 96 | 4.63e-1 | 2.46e-2 | 1.02e-1 | 7.28e-5 | 8.94e-5 | 8.83e-5 |
  | 128 | 5.13e-1 | 7.29e-3 | 5.51e-1 | 2.96e-3 | 3.41e-5 | 4.24e-5 |

  The midpoint step conserves the norm and no energy: its Hamiltonian, the electric energy in
  the sheared frame, depends on time, and it is quartic in the state. The deviation is the
  energy-balance defect of the flow that is semi-discrete in `x` and `v`:
  `D = ∇KE ⋅ ż + ∂ₜH̃`, integrated along the run by the trapezoid rule over the steps, predicts
  `8.68e-4` of the measured `9.03e-4` at `Nx = 8`, `Nv = 64`, and `9.57e-3` of `9.68e-3` at
  `Nv = 32`. At the timestep `0.025` the deviation at `Nx = 8`, `Nv = 64` is `8.57e-4`. At the
  start state at `t = 2`, `|D|` is `0.13 %` of `|∂ₜH̃|` at `Nv = 64` and `1.8 %` at `Nv = 32`
  with `Vc = 7`, and `41` times `|∂ₜH̃|` with `Vc = Inf`. The leading hypothesis, not shown, is
  that the product rule and the integration by parts that the energy balance needs hold on the
  grid only up to the aliasing of the quadratic density in `x` and the truncation of the
  velocity derivative, and that the two trade differently at each `Nx` and `Nv`.
- kind: defect
- found: #122

### K130 · `_interval` takes a `Bool` bound of a span as `1.0`, and the problem constructors other than `SeparableLagrangianPDEProblem` take a `Bool` time step as `1.0` and refuse a non-real one with a `MethodError`.

- location: `src/problems/lagrangian_problem.jl` `function _interval(`
- evidence: `_interval(Float64, (true, 2), :xspan)` gives `(1.0, 2.0)`, so
  `SeparableLagrangianPDEProblem(; xspan = ((true, 2),), timespan = (0.0, 2.0), timestep = 0.1)`
  holds the side `(1.0, 2.0)`. Every constructor that calls `_interval` takes a `Bool` bound the
  same way. `LagrangianPDEProblem`, `FibredLagrangianProblem` and the problems of
  `src/problems/low_vlasov_problem.jl` convert their time step with `convert(T, timestep)`, which
  gives `1.0` for `true` and throws a `MethodError` for `"0.1"`. `SeparableLagrangianPDEProblem`
  refuses a `Bool` and a non-real time step with an `ArgumentError`. `VlasovMaxwell1D2VProblem`
  converts `timestep`, `sigma`, `v_beam` and `beta0` the same way: `timestep = true`,
  `sigma = (true, 0.02)`, `v_beam = true` and `beta0 = true` each build a problem with `1.0` in
  that place (Julia 1.13.5); only its `k` refuses a `Bool`. The fix refuses a `Bool` and a non-real
  bound in `_interval` and a `Bool` and a non-real time step, or physical parameter, in each
  constructor, with a test for each.
- kind: found late
- found: 2026-12-14; `VlasovMaxwell1D2VProblem` 2026-12-16

### K131 · The start check of `VariationalFTTAnsatz` refuses a state by a relative singular-value test that depends on the scale of the box.

- location: `src/ansatz/variational_ftt.jl` `audit = legendre_nondegeneracy(M₀)`
- evidence: the rows of the mass matrix carry different units (amplitude, centre, width), so its
  smallest singular value relative to its largest changes with the side of the box. The collision
  state of `test/ansatz/variational_ftt.jl` (`COLLISION_Q0`, `COLLISION_V0`, `nq = 48`,
  `inertia = 0`) on the box `[0, s]²`, with the centres, the centre velocities and `c`
  multiplied by `s` and the amplitudes, the widths, `m`, `β` and the time step unchanged, audited
  at the start by
  `legendre_nondegeneracy(vftt_mass_matrix(problem, ansatz, q₀))` (Julia 1.13.5, GeometricSolvers
  0.1.9, the package at `cd1ff88`):

  ```
  T        s      nondegenerate  smin       smax
  Float64  1e-4   true           1.94e-11   0.562
  Float64  1      true           1.94e-3    0.562
  Float64  1e6    true           0.344      6.06e10
  Float64  1e8    false          0.344      6.06e14
  Float32  1e-4   false          6.49e-12   0.562
  Float32  1e-2   false          1.95e-7    0.562
  Float32  1      true           1.94e-3    0.562
  Float32  100    true           0.344      606
  Float32  3e3    false          0.344      5.45e5
  ```

  `integrate` refuses each state of a `false` row with "the mass matrix at the start is
  degenerate". The check is `legendre_nondegeneracy` at its default `rtol`; a test independent of
  the scale needs a scaling of the mass matrix by its diagonal before the audit, and a decision on
  that form.
- kind: found late
- found: 2026-12-14, the clause "Value guards of the ansatz and the start" of the G1 spec

### K143 · The step count of a time span takes a step that does not fit when the time origin is large, because its endpoint allowance scales with the time and not with the duration.

- location: `src/problems/separable_problem.jl` `ntimesteps(tspan..., h) ≥ 1 ||`
- evidence: GeometricEquations 0.21.9's `ntimesteps((t₀, t₁), h)`, which GeometricSolutions 0.7.4's
  `ntimesteps(t₀, t₁, h)` calls, rounds `(t₁ - t₀)/h` to the nearest count `n` where
  `|t₀ + n h - t₁| ≤ 8 eps(T) max(|t₀|, |t₁|)`. At `t₀ = 1e12` that allowance is about `1.8e-3`
  in `Float64`, so a step of `1.001` counts as filling a span of `1` (Julia 1.13.5):

  ```
  ntimesteps(1e12, 1e12 + 1, 1.001) = 1
  ntimesteps(0.0, 1.0, 1.001)       = 0
  ```

  `SeparableLagrangianPDEProblem(; xspan = ((0, 1),), timespan = (1e12, 1e12 + 1),
  timestep = 1.001)` is accepted, and `vftt_run` takes that step past `t₁`; the span that starts
  at `0` is refused. Every problem of the package and the time grid of its solutions count steps
  by the same rule. The fix is an allowance in `eps(T)` times the duration `|t₁ - t₀|`, in
  GeometricEquations.
- kind: upstream
- found: #123

### K144 · `chain_layout` infers a non-concrete `ParametersLayout`, so the solve of `fit_parameters` and the constructor of `MethodOfLines` dispatch at run time.

- location: `src/ansatz/nested_symbolic.jl` `function chain_layout(`
- evidence: `Base.return_types(x -> params(NeuralNetwork(x, Float64)), (typeof(kink_chain),))`
  gives `NetworkParameters{_A,_B,<:Tuple{Vararg{NamedTuple}}} where {_A,_B}` (AbstractNeuralNetworks
  0.11.0), so the layout that `flatten` returns is not concrete. `code_typed` of `fit_parameters`
  on the kink chain at `Float64` and `Float32` shows the call of `chain_layout` returning
  `ParametersLayout` and the `GeometricSolvers.solve` of its `VariableProjection` returning
  `Tuple{Vector{Float64}, Any}`. The return values are concrete, `Vector{T}` through `convert`,
  and the steps are concrete, because the layout is a type parameter of `MethodOfLines`: the cost
  is one dynamic dispatch per fit and per construction. The fix is upstream, in
  AbstractNeuralNetworks' `initialparameters` of a `Chain`.
- kind: upstream
- found: 2026-12-14; the same cause as AbstractNeuralNetworks K4 (`NeuralNetwork(chain, T)` infers
  a non-concrete parameter type, AbstractNeuralNetworks 0.11.0 `src/chain.jl:79`)

### K145 · The end-to-end test of a relabelled stall reads the residuals of steps that run after a failed step.

- location: `test/ansatz/nested_symbolic.jl` `@test all(<(1e-10), result.stats.residuals[converged])`
- evidence: the Airy layer with `anchor = :positional` and `μ = 3.0` to `t = 1` in `Float64` stalls
  at step 18 with a residual of `0.0871`; the assertion also reads the residuals of steps 19 and 20,
  `3.4e-16` and `3.9e-15`, whose states follow the failed solve. A state after a failed solve can
  differ between runners, so the margin of five orders below `1e-10` is measured on one runner
  only (Julia 1.13.5, macOS).
- kind: not verified
- found: 2026-12-14; a limit of the chosen form: the spec's decision on the residual of a
  relabelled stall prescribes this assertion

### K146 · `NestedSymbolicAnsatz` accepts a subnormal `quadrature_span`.

- location: `src/ansatz/nested_symbolic.jl` `function nested_span(`
- evidence: `NestedSymbolicAnsatz(chain; ncells = 4, quadrature_span = (0, nextfloat(0.0)))`
  passes `nested_span` and `check_span_length`, which ask for two finite increasing ends and a
  finite length, and set no lower bound on the length. The weights
  of the rule on such a span, a fraction of its length, are subnormal or zero, and no clause names
  a span of this size.
- kind: found late
- found: 2026-12-14

### K147 · `NestedSymbolicAnsatz` `residual!` still allocates per quadrature node inside upstream chain and symbolic-kernel evaluations.

- location: `src/core/method_of_lines.jl` `@inline function _node_state(::Val{D}, a::ForwardDiffNestedAnsatz,`
- evidence: chunked `ForwardDiff` differentiation, cached `SpatialEmbeddings`, and tuple-based
  `_node_state` eliminate all package-side per-node allocations (`MovingAtomAnsatz` `residual!`
  allocates 0 B at both 96 and 384 nodes). The remaining per-node allocations on
  `NestedSymbolicAnsatz` come from out-of-place `AbstractNeuralNetworks.Chain` layer evaluations
  (`a.chain(x_buf, ps)`) and `SymbolicNeuralNetworks` `build_flat_function` kernels
  (`a.kernels.value`, `slope`, `gradient`), which allocate fresh output arrays on each node call.
  Warm `residual!` on the 2-parameter kink (`--check-bounds=auto`, Julia 1.13.5): 49 760 B at 96
  nodes and 197 216 B at 384 nodes (512 B/node) for `:forwarddiff`, and 80 096 B at 96 nodes and
  319 712 B at 384 nodes (832 B/node) for `:symbolic`.
- kind: upstream
- found: 2026-12-14

### K150 · The accuracy tolerances of the method-of-lines tests are set from measured values, not derived from their error sources.

- location: `test/ansatz/nested_symbolic.jl` `@testset "The kink to round-off" begin`
- evidence: the tolerances that bound the residual of the step equation derive from the step's
  round-off bound (`solve_stats(cache).bounds`): the residual of a converged step, and the
  residuals of the discrete action against the momenta of a forced run. The others bound a
  quantity that the error of many steps, a truncation or a fit sets, and keep a value above a
  measured one: the kink's relative errors of `u`, `v` and `w` and its energy error (`1e-11` in
  `Float64`, `1e-4` in `Float32`, measured `9.8e-13` and `2.1e-12`, `5.2e-6` and `4.5e-7`); the
  kink's residual at each guess (`1e-9`, measured `1.2e-11`), which is not round-off alone: it
  lies up to 16 times above the step's round-off bound; the drift of the rotating wave's angular
  momentum (`1e-12` and `1e-4` of `J[1]`) and of the prototype's (`1e-12`); the symplecticity
  defects (`1e-8`, `1e-9`); the energy errors of the prototype and the Airy layer (`1e-3`,
  `2e-2`) and its relative error (`5e-2`); and the fitted `θ̇⁰` and `p₀` (`rtol = 1e-10`). A
  derivation propagates the stop `8 eps(T) + β` of each step, and the truncation of the rule,
  through the run.
- kind: missing test
- found: #124, #125

### K151 · At its default tolerances, `MethodOfLines` throws a `MethodError` on a chain that calls a function with no `RunningError` method, such as `mod2pi`.

- location: `src/core/roundoff.jl` `const PIECEWISE_RULES = (:mod, :rem, :mod2pi, :rem2pi, :ldexp)`
- evidence: the step's round-off bound evaluates the step equation in `RunningError` arithmetic,
  which has no method for the piecewise functions `mod`, `rem`, `mod2pi`, `rem2pi` and `ldexp`,
  the rounding functions and the functions of other modules; ForwardDiff differentiates each of
  them. `NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (mod2pi,)))`, `Free()`,
  `ncells = 16`, `nq = 4`, on `SineGordon.problem(timespan = (0, 0.1), timestep = 0.05)` from
  `θ = [1, 1]` (Julia 1.13.5): in `Float64` and in `Float32` the first step throws
  `MethodError: no method matching rem2pi(::RunningError{T}, ::RoundingMode{:Down})`, and with
  `f_abstol = 16 eps(T)`, which turns the bound off, both runs converge. Before #125 the method
  had no bound and ran this chain. `test/ansatz/nested_symbolic.jl` runs it at the named
  tolerance only. A fix gives `RunningError` the rules of these functions away from their jumps, as ForwardDiff
  has them; a term that is too low at a jump can only reject a step.
- kind: defect
- found: #125, the decision that `MethodOfLines` stops at and judges by `8 eps(T) + β`, as #121

### K152 · The order-4 particle stop of `PoincareGeneratingVlasov` is not met on a large Fourier field, so the run reports `converged = false`.

- location: `src/couplings/vlasov_genfun.jl` `function _particle_stop(s1, s2, u1, u2)`
- evidence: `landau_damping(; k = 0.02, alpha = 0.5, vmax = 6, timespan = (0, 1),
  timestep = 0.1)` with `HaltonSampler(npairs = 200, sigma = 1.6)` and `nmodes = 6` has
  `‖θ‖∞ ≈ 1317`. `PoincareGeneratingVlasov(order = 4)` returns `converged = false`, also with 60
  in place of 30 particle iterations, while every field solve returns `SUCCESS`; order 2,
  Type-2 and the composed map converge on the same problem, and order 4 converges at `k = 0.05`
  (`‖θ‖∞ ≈ 211`) and `k = 0.1`. The order-4 iteration ends in a 2-cycle at round-off: at the
  second step the particle at `x ≈ 149.7`, `v ≈ 0.534` alternates its update between
  `±(1.08e-16, 2.16e-15)`, while the stop `4 eps(T) max(1, ‖displacement‖∞)` is `8.9e-16`. The
  rounding of `h ∂ₓG₄` scales with `h Σ_m k_m (|a_m| + |b_m|) ≈ 3.1` and with the phases
  `k_m (x̄ - x_a)`, up to 18 rad here, not with the displacement (Julia 1.13.5,
  GeometricSolvers 0.1.9).
- kind: found late
- found: #129, outside the runs of its tests, which have `‖θ‖∞ < 1`; the stop is the documented
  form of the `PoincareGeneratingVlasov` docstring

### K155 · The magnetic energy of a `VlasovMaxwellSplitting` run is `NaN` for a small finite `k` that the problem accepts.

- location: `src/couplings/vlasov_maxwell_splitting.jl` `sbz += (m * k)^2 * (Ac[m]^2 + As[m]^2)`
- evidence: the seed `A^s_1 = beta0/k` squares to `Inf` while `(m k)^2` underflows to `0`, so
  `Bz_energy` and `total_energy` are `NaN` from the first entry; the run throws no error, because
  the state stays finite. `integrate(VlasovMaxwell1D2VProblem(; timespan, timestep = 0.1, k),
  VlasovMaxwellSplitting(; nx = 8, nv = 16))` (Julia 1.13.5) gives `Bz_energy[1] = NaN` at
  `timespan = (0, 1)`, `k = 1e-200` (`Float64`) and at `timespan = (0f0, 1f0)`, `k = 1f-25`
  (`Float32`), and `Bz_energy[1] = 1.57e144`, `total_energy[1] = Inf`, at `timespan = (0, 1)`,
  `k = 1e-150`. The problem refuses only a
  `k` whose period `2π/k` is not finite. A fix forms `E_Bz` from `(m k A^{c,s}_m)^2`, or the
  constructor refuses a `k` below the range where the seed's energy is finite.
- kind: found late
- found: 2026-12-15

### K156 · The positional constructor of `LowVlasovProblem` skips every guard of its keyword constructor.

- location: `src/problems/low_vlasov_problem.jl` `struct LowVlasovProblem{T <: AbstractFloat, F0, PT}`
- evidence: the struct keeps Julia's default positional constructor, and the guards run only in
  the keyword one.
  `LowVlasovProblem((x, v) -> 1.0, NamedTuple(), (0.0, 1.0), -0.1, (1.0, 0.0), (0.0, 0.0))`
  builds a problem with `timestep = -0.1` and `xspan = (1.0, 0.0)` (Julia 1.13.5). A fix moves the
  guards into an inner constructor, as `VlasovMaxwell1D2VProblem` has them.
- kind: found late
- found: 2026-12-15

### K157 · A finite input of `VlasovMaxwell1D2VProblem` can load a non-finite initial state, and `integrate` then names step 1 as the cause.

- location: `src/couplings/vlasov_maxwell_splitting.jl` `function _vm_setup(`
- evidence: the loading checks the highest wave number and nothing of the state it builds.
  `VlasovMaxwell1D2VProblem(; timespan = (0.0, 1.0), timestep = 0.1, beta0 = 1.0e300,
  k = 1.0e-10)` with `VlasovMaxwellSplitting(; nx = 8, nv = 16)` loads `A^s_1 = beta0/k = Inf`,
  and `integrate` throws `ArgumentError: the state is not finite after step 1`, though the state is
  not finite before the first step (Julia 1.13.5). A fix checks the loaded state in `_vm_setup`
  and throws an `ArgumentError` that names the loading.
- kind: found late
- found: 2026-12-15

### K162 · The equal-DOF record of `SpatialELMAnsatz` and `TensorBSplineAnsatz` carries no energy drift and no conditioning.

- location: `test/verification/spatial_elm.jl` `summary = pareto_frontier_summary(collect(records))`
- evidence: each record holds `label`, `dof` and `error` only, so `pareto_frontier_summary` prints
  `rel_dE`, `cond_M`, `R_perp` and `symp_defect` as `NaN` for both runs. The record compares the
  two ansätze by their degrees of freedom and their errors alone.
- kind: missing test
- found: #127, the critic

### K163 · The `bcs_function` of the example problems allocates arrays at every call.

- location: `src/problems/lagrangian_problem.jl` `function field_side_data(`,
  `src/problems/wave.jl` `function side_data(` and `bcs = function (t, p)`
- evidence: `field_side_data` and the direct `Wave` and `VectorWave` boundary helpers evaluate
  `u`, `v` and `w` of the exact solution at both ends per call and return them as freshly
  allocated vectors. After a warm-up in a cold process (`--check-bounds=auto`, Julia 1.13.5, 1
  BLAS thread), `@allocated` of one call is 384 bytes for `Wave.problem()`, 480 bytes for
  `VectorWave.problem()`, 384 bytes for `SineGordon.problem()` and 672 bytes for
  `LinearTransport.problem()`. The slab couplings and `SpatialELMAnsatz` pre-tabulate boundary
  values in `slab_bottom!` once per step, so `bcs_function` is not called during `residual!`.
- kind: defect
- found: #127, the branch verifier

### K169 · `TensorBSplineAnsatz` accepts any `BoundaryCondition` other than `InflowOutflow()`, and a subtype that SimpleSplines cannot build fails late with a `MethodError`.

- location: `src/ansatz/tensor_bspline.jl` `x_boundary isa InflowOutflow &&`
- evidence: the guard refuses `InflowOutflow()` alone; every other subtype reaches the
  SimpleSplines basis. With `struct Foreign <: SimpleSplines.BoundaryCondition end`,
  `TensorBSplineAnsatz(degree = 2, ncells = (2, 10), xspan = (0.0, 1.0), x_boundary = Foreign())`
  throws `MethodError: no method matching constraint_coefficients(::Foreign)` (Julia 1.13.5,
  SimpleSplines 0.6.6). `SpatialELMAnsatz` and `NestedSymbolicAnsatz` check `x_boundary` against
  an allowlist instead. A fix lists the accepted conditions, `Dirichlet()`, `Free()`,
  `Periodic()`, `Natural()` and `Neumann()`, and throws an `ArgumentError` for any other; the
  list decides which conditions the ansatz accepts.
- kind: defect
- found: #132, the review

### K175 · A `MethodOfLines` of a chain with no parameters under `gauge_check = false` throws `MethodError: no method matching zero(::Type{Any})`.

- location: `src/core/roundoff.jl` `return eps(T) * norm((e.bound for e in b), p)`
- evidence: `integrate(SineGordon.problem(timespan = (0, 0.1), timestep = 0.05),
  MethodOfLines(NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 1)); ncells = 4),
  Float64[]; gauge_check = false))` throws `MethodError: no method matching zero(::Type{Any})`
  (Julia 1.13.5), with `derivatives = :forwarddiff` and with `derivatives = :symbolic`: the step's
  round-off bound takes `norm` of a generator over the empty residual of a step with no unknowns,
  and `norm` of an empty generator calls `zero` of its element type, which a generator does not
  know. With `gauge_check = true` the cache refuses the chain first, with
  `ArgumentError("gauge_nullity_audit: J must be non-empty")`. A fix refuses a chain with no
  parameters in the constructor of `MethodOfLines`, or gives the bound of an empty residual as zero.
- kind: defect
- found: 2026-12-16, the edges of the symbolic derivatives of `NestedSymbolicAnsatz`

### K174 · Under `Dirichlet()`, the field of a `NestedSymbolicAnsatz` is `NaN` on a finite span whose squared length overflows.

- location: `src/ansatz/nested_symbolic.jl` `bubble = 4 * (x - a) * (b - x) / len^2`
- evidence: the bubble `4(x − a)(b − x)/L²` and its slope square the length `L` before they divide
  by it, so `L²` is `Inf` for `xspan = (0, 1e160)` in Float64 and `(0, 1f20)` in Float32. At
  `x = b/3`, `field_state!` of `NestedSymbolicChain(Linear(1, 1))` with `θ = [0.5]` and
  `xstep = b/100` gives `u = NaN` and `w = NaN`, with `derivatives = :forwarddiff` and with
  `derivatives = :symbolic` (Julia 1.13.5). A fix divides each factor by `L` before the product,
  `4 ((x − a)/L) ((b − x)/L)`.
- kind: found late
- found: 2026-12-16, the review of the symbolic derivatives of `NestedSymbolicAnsatz`

### K172 · The discrete Gauss-residual reduction in the 1D, 2D and 3D `LowVariationalCoupling` field solves swallows `NaN` residuals as `zero(T)`.

- location: `src/couplings/low_variational.jl` `r = abs(kphi_buf[i] - (bx_one[i] - rho_buf[i]))`
- evidence: `_low_deposit_and_poisson!`, `_low2d_deposit_and_poisson!`
  (`src/couplings/low_variational_2d.jl` `r = abs(Hat[i, j] - G[i, j])`) and
  `_low3d_deposit_and_poisson!` (`src/couplings/low_variational_3d.jl`
  `r = abs(Hat[idx] - G[idx])`) each reduce `r` with `if r > g_res; g_res = r; end` from
  `g_res = zero(T)`. Because `NaN > zero(T)` is `false`, a non-finite potential yields `g_res == 0`
  even when `Phi` and `ep` are `NaN`. Probed with one particle at weight `T(NaN)` and
  `compute_residual = true` on `Float32` and `Float64` (Julia 1.13.5): all three solvers return
  `ep = NaN` and `g = 0.0` while every entry of `Phi` is `NaN`. Replacing the update with
  `g_res = ifelse(isnan(r), r, max(g_res, r))` preserves `NaN`.
- kind: defect
- found: 2026-12-16

### K170 · The Picard convergence reduction in the 1D, 2D and 3D `LowVariationalCoupling` steppers ignores `NaN` displacements.

- location: `src/couplings/low_variational_2d.jl`
  `d = max(abs(real(dX1)), abs(imag(dX1)), abs(real(dX2)), abs(imag(dX2)))`
- evidence: `_low2d_step_gauss4!`, `_low2d_step_midpoint!`,
  `_low2d_step_energy_conserving!`, the 1D steppers (`src/couplings/low_variational.jl`
  `d = half_h2 * abs(fp - F_avg[p])`, plus `change > max_diff` in `_low_step!`) and the 3D
  steppers (`src/couplings/low_variational_3d.jl` `abs(a2_11 * dfz1 + a2_12 * dfz2)`) update
  `max_diff` with `if d > max_diff; max_diff = d; end` (or `change > max_diff`) from
  `max_diff = zero(T)` and stop on `max_diff ≤ tol`. Because `NaN > zero(T)` is `false`, a
  `NaN` displacement leaves `max_diff == zero(T)` and sets `step_conv = true` on the first
  iteration (for a `NaN` particle weight in `_low2d_step_gauss4!`, the
  subsequent `evaluate_all!` on the `NaN` stage position throws `InexactError` in `Float32` and
  `Float64`, Julia 1.13.5). Checking `isnan(d) || d > max_diff` and
  `isfinite(max_diff) && max_diff ≤ tol` closes the early-exit path.
- kind: defect
- found: 2026-12-16

### K173 · `fit_parameters` throws on a `NestedSymbolicAnsatz` whose chain has only linear parameters.

- location: `src/ansatz/nested_symbolic.jl` `function fit_parameters(ansatz::NestedSymbolicAnsatz`
- evidence: the fit passes the chain's linear block to GeometricSolvers' `VariableProjection`
  whenever that block is not empty, and a chain such as `NestedSymbolicChain(Linear(6, 1))` has
  every parameter in it, so the outer problem has no variables. On `Wave.problem(timespan =
  (0.0, 0.2), timestep = 0.1)` with `NestedSymbolicAnsatz(NestedSymbolicChain(Linear(6, 1));
  x_boundary = Periodic(), modes = (1, 2, 3), ncells = 24, nq = 4)` and `start = ones(6)`
  (Julia 1.13.5, GeometricSolvers 0.1.9):
  `ArgumentError: iterate length must exceed inner dimension so outer variables are non-empty`.
  The fit of such a chain is a linear weighted least-squares problem; the equal-DOF baseline of
  `test/ansatz/moving_atoms.jl` solves it through the tangent map in the test. A fix solves an
  all-linear chain without `VariableProjection`.
- kind: defect
- found: 2026-12-16, by the moving-atom ansatz's Pareto record

### K176 · A problem of the doubled-field transport density accepts a component count other than 2.

- location: `src/problems/lagrangian_problem.jl` `function LagrangianPDEProblem(density;`
- evidence: `LagrangianPDEProblem(LinearTransport.density(); D = 1, …)` with one-component initial
  data builds, and `integrate` with a `TensorBSplineAnsatz` and `CoefficientRestriction()` then
  stops with `BoundsError: attempt to access Tuple{Float64} at index [2]`, because
  `TransportDensity` reads `u[2]`. A `WarpedSplineAnsatz` with `TangentAdjoint()` stops the same
  way. A check of `D == 2` for a `TransportDensity` when the problem is built would refuse it with
  an `ArgumentError`.
- kind: defect
- found: #141

### K177 · An integer `:x` placeholder in the parameters stops a space-dependent run with an `InexactError`.

- location: `src/problems/lagrangian_density.jl` `@inline function point_parameters(params::NamedTuple{K}, x) where {K}`
- evidence: `LinearLayer`'s parameters with `x = 0` in place of `x = 0.0` build a problem, and
  `integrate` with a `TensorBSplineAnsatz` or a `WarpedSplineAnsatz` stops with
  `InexactError: Int64(0.011571974033828952)`: `point_parameters` converts each quadrature node to
  the type of the placeholder. The residual of a `WarpedSplineAnsatz` substitutes the node without
  the conversion; its run stops in the momentum load of the first step. A check that `params.x`
  is a floating-point number when the problem is built would refuse it with an `ArgumentError`.
- kind: defect
- found: #141

### K178 · `WarpedSplineAnsatz` repeats the constructor of `CoMovingSplineAnsatz`, and its rigid warp is a second implementation of that ansatz.

- location: `src/ansatz/warped_spline.jl` `function WarpedSplineAnsatz(; degree, ncells = nothing, xspan = nothing,`
- evidence: the argument handling of `degree`, `ncells`, `xspan`, `xmesh` and `n` repeats that of
  `src/ansatz/comoving_spline.jl` `function CoMovingSplineAnsatz(; degree, ncells = nothing, xspan = nothing,`
  in about 55 lines, and the two copies already differ: only the warped one refuses a span whose
  length `xspan[2] - xspan[1]` is not finite. A `WarpedSplineAnsatz` with `warp = Periodic()`,
  `nwarp = 0` and `eps_alpha = 0` is the shift of a `CoMovingSplineAnsatz` on the same mesh: the
  test "The rigid warp is the sibling" finds the slab residuals equal to 64 eps(T) and the fields
  after 20 steps equal to 62 eps(T) in Float64 and 45 eps(T) in Float32. A shared constructor
  helper would remove the copy, and the rigid warp could replace `CoMovingSplineAnsatz`; either
  is a change of the sibling, outside #141.
- kind: defect
- found: #141

### K179 · The shift of a `CoMovingSplineAnsatz` is a gauge direction that the solver chooses.

- location: `src/ansatz/comoving_spline.jl`
- evidence: on the doubled-field density `L = ψ(v₁ + c w₁)` of `LinearTransport` with `c = 1`,
  `h = 0.1` and 20 steps, the case of `test/ansatz/comoving_spline.jl` at MSI `903f829`,
  every step converges with `s_top = 1.99419` against the exact shift `c t = 2`; a second
  implementation of the same slab, outside this repository, reaches `s_top = 1.99705`. The field
  error is `≈ 2e-2` in both. With the adjoint restricted to the reference span, the shift's test
  row is empty, and the truncated-SVD Newton step picks the shift by its minimum norm, so its value
  follows the solver and not the equation. `TangentAdjoint` on a `WarpedSplineAnsatz` with a
  `Periodic()` warp and `nwarp = 0` replaces that row by the dynamic-orthogonality gauge and tracks
  `c t`.
- kind: defect
- found: 2026-12-14

### K185 · `_kvh_residual!` corrupts its output when `r` and `z1` are overlapping views.

- location: `src/ansatz/rational_chebyshev_kvh.jl`
  `r[k] = convert(S, z1[k]) - convert(S, zn[k]) - c * grad[n + k]`
- evidence: `_kvh_residual!` reads `z1[k]` and `z1[n + k]` in the same loop that writes `r[k]` and
  `r[n + k]`. Probed with `r = view(buf, 1:2n)` and `z1 = view(buf, 2:(2n + 1))` in `Float64`
  (`vanhove = true`, `Nx = 5`, `Nv = 2`, Julia 1.13.5), the result differs from a non-overlapping
  output buffer by `0.40353935180494077`. Guarding `Base.mightalias(r, z1)` and
  `Base.mightalias(r, zn)` or reconstructing `z1` from `work.zm` after checking `zn` closes it.
- kind: found late
- found: 2026-12-18, the critic (pre-existing on `origin/main` at `5890184`)

### K186 · `kvh_gradient!` and `_kvh_residual!` silently narrow values written to a lower-precision output buffer.

- location: `src/ansatz/rational_chebyshev_kvh.jl` `g[k] = 2 * real(gk)`
- evidence: `kvh_gradient!` and `_kvh_residual!` (`src/ansatz/rational_chebyshev_kvh.jl`
  `function _kvh_residual!(r::AbstractVector, z1::AbstractVector, p)`) check that the workspace
  element type `S` does not narrow inputs, but write into `g` and `r` without checking that
  `real(eltype(g))` or `real(eltype(r))` does not narrow `S`. Calling
  `kvh_gradient!(zeros(Float32, 32), basis64, z64, 0.3, work64)` silently narrows `Float64`
  gradient values (`maxdiff = 2.8613438174396322e-8`, Julia 1.13.5). Adding a
  `promote_type(real(eltype(g)), S) === real(eltype(g))` guard refuses narrow output buffers.
- kind: found late
- found: 2026-12-18, the critic (pre-existing on `origin/main` at `5890184`)

### K187 · `vftt_step!` silently narrows `Float64` inputs into a `Float32` stepper.

- location: `src/ansatz/variational_ftt.jl`
  `function vftt_step!(stepper, q_n::AbstractVector{T}, p_n::AbstractVector{T},`
- evidence: `vftt_step!` binds `T` to `q_n` rather than `eltype(stepper.x)`, so copying into
  `stepper.x` and `stepper.solver_u` silently narrows higher-precision inputs. Calling
  `vftt_step!(stepper32, q64, p64, g64)` with a `Float32` stepper and `Vector{Float64}` inputs
  returns `Tuple{Vector{Float32}, Vector{Float32}, Float64, Bool, Float32}` (Julia 1.13.5).
  Checking `promote_type(eltype(stepper.x), T) === eltype(stepper.x)` refuses narrowing calls.
- kind: found late
- found: 2026-12-18, the critic (pre-existing on `origin/main` at `5890184`)

### K181 · `LowVariationalCoupling(; tol = true)` accepts `Bool` for `tol` and converts it to `1.0`.

- location: `src/couplings/low_variational.jl` `function LowVariationalCoupling(; scheme::Symbol = :midpoint,`
- evidence: `LowVariationalCoupling(; tol = true)` constructs
  `LowVariationalCoupling{Float64, 0}(:midpoint, 1.0, 40, 0, 1)` instead of throwing an
  `ArgumentError`, because the keyword constructor accepts `tol::Union{Nothing, Real}` and converts
  it with `tval = float(tol)` (`src/couplings/low_variational.jl` `tval = float(tol)`) without a
  `tol isa Bool` check (pre-existing on `origin/main` at `5890184`, Julia 1.13.5). Adding
  `tol isa Bool && throw(ArgumentError(...))` closes it.
- kind: defect
- found: 2026-12-17, the critic (pre-existing)

### K182 · `LowVariationalCoupling(; anderson = k)` with a runtime `Int` variable infers as `LowVariationalCoupling{Nothing}`.

- location: `src/couplings/low_variational.jl` `struct LowVariationalCoupling{TT <: Union{Nothing, AbstractFloat}, M} <: SlabCoupling`
- evidence: `Core.Compiler.return_type(k -> LowVariationalCoupling(; anderson = k), Tuple{Int})`
  returns `LowVariationalCoupling{Nothing}` (a `UnionAll` over `M`), while constant-folded calls
  such as `LowVariationalCoupling()` and `LowVariationalCoupling(; anderson = 4)` infer concretely
  (`LowVariationalCoupling{Nothing, 0}` and `LowVariationalCoupling{Nothing, 4}`; Julia 1.13.5).
  Parameterising `LowVariationalCoupling{TT, M}` on `M = Int(anderson)` is the form that keeps
  `_integrate_low*` concrete with zero `JET.report_opt` reports when forwarding `Val(M)` to
  `GeometricSolvers.Anderson(Val(M))`.
- kind: defect
- found: 2026-12-17, the critic; a limit of the `JET.report_opt` concreteness requirement on `_integrate_low*`

### K183 · No 1D1V Anderson test verifies that `max_iterations` tracks the maximum across steps when a later step takes fewer iterations.

- location: `test/problems/low_vlasov_1d1v.jl` `@testset "Anderson acceleration in 1D1V, $T" for T in (Float32, Float64)`
- evidence: replacing `max_it_used = max(max_it_used, iters)` with `max_it_used = iters` in the
  1D midpoint Anderson loop (`src/couplings/low_variational.jl`
  `function _integrate_low_run!(problem::LowVlasovProblem{T}, a::LowFlowMapAnsatz{T},`) survives
  the 1D1V Anderson and `diagnostics_every` testsets (`0` failures), because the testset asserts
  only `@test res_a.max_iterations < res_p.max_iterations` (`test/problems/low_vlasov_1d1v.jl`
  `@test res_a.max_iterations < res_p.max_iterations`, where both single-step and two-step runs
  report `10` against Picard's `18`) and the tight-cap check uses `max_iterations = 1` per step. A
  multi-step Anderson test whose final step takes strictly fewer iterations than an earlier step,
  asserting the exact `res_a.max_iterations`, closes it.
- kind: missing test
- found: 2026-12-18, the critic (non-blocking)

### K195 · `Sparspak 0.3.15` returns `NaN` on unsymmetric and saddle-point `Float32` and `BigFloat` sparse linear systems.

- location: `src/core/slab_integrator.jl` `function with_sparse_solver(`,
  `src/baselines/box_scheme.jl` `function _box_tangent_interleaved_perms(`
- evidence: `GeometricSolvers 0.1.10` routes `LUFactorization()` on sparse `Float32` and `BigFloat`
  Jacobians to `Sparspak.sparspaklu` when `Sparspak` is loaded, while Julia 1.13's
  `LinearAlgebra.lu(::SparseMatrixCSC{Float32})` silently upcasts `Float32` to `Float64` via
  UMFPACK. On unsymmetric and saddle-point slab Jacobians (`WeakInitialCondition`,
  `WeakInitialAndBoundaryConditions`, and `BoxScheme` tangent systems), `Sparspak 0.3.15`'s
  supernode LU encounters zero pivots without pivoting them out and returns `NaN` vectors.
  `MultisymplecticIntegrators` therefore omits `Sparspak` from `Project.toml`, pairs colored sparse
  AD (`AutoSparse`) with `UMFPACKFactorization()` on `Float64` and pivoted dense LU
  (`LUFactorization()`) on `Float32` and `BigFloat`, and solves `Float32` `box_tangent_steps` via
  native-`Float32` banded pivoted LU (`LinearAlgebra.LAPACK.gbtrf!` and `LAPACK.gbtrs!`).
- kind: upstream
- found: 2026-12-17

### K196 · `_solve_box_tangent!` accepts `ComplexF64`, but `test/baselines/box_scheme.jl` tests only `Float64`, `Float32`, and `BigFloat`.

- location: `src/baselines/box_scheme.jl` `T <: Union{Float64, ComplexF64}}`
- evidence: `_solve_box_tangent!(::SparseMatrixCSC{T, Int}, B::Matrix{T}, ::Int, ::Int)` dispatches
  on `T <: Union{Float64, ComplexF64}` and solves via `ldiv!(lu(A), B)`, while
  `test/baselines/box_scheme.jl` exercises `box_tangent_steps` and `_solve_box_tangent!` only in
  `Float64`, `Float32`, and `BigFloat`. A warm probe verified `ComplexF64` agreement with
  `Matrix(A) \ B` within `8 * eps(Float64)`; a kept `ComplexF64` unit test in
  `test/baselines/box_scheme.jl` is missing.
- kind: missing test
- found: 2026-12-18, the critic; `box_tangent_steps` `Float64`/`ComplexF64` sparse LU requirement

### K197 · `TensorBSplineAnsatz` with `HardConstraintLifting()` in `BigFloat` hits `MAXITERS` under default `LUFactorization()` without `FitTo` or `n = 3`.

- location: `src/couplings/hard_constraint_lifting.jl` `struct HardConstraintLifting <: SlabCoupling end`
- evidence: integrating `TensorBSplineAnsatz` with `HardConstraintLifting()` in `BigFloat` using
  the default `LUFactorization()` without `FitTo` or `n = 3` reaches `MAXITERS` (100 iterations,
  residual `0.02423` from `0.02554`) identically under both colored sparse AD (`AutoSparse`) and
  dense `AutoForwardDiff()`.
- kind: found late
- found: 2026-12-18, the critic

### K199 · The order window `3.8 ≤ o ≤ 4.2` of the rotating-wave test of `TangentBubbleMethod` is not derived from its error source and passes a real h² defect.

- location: `test/ansatz/tangent_bubble.jl` `@test all(o -> 3.8 ≤ o ≤ 4.2, orders)`
- evidence: the testset bounds each observed order of the steps `h = 0.05`, `0.025` and `0.0125`
  by a fixed window, with no derivation from the h² term of the error of a symmetric
  fourth-order method or from the error of the exact solution it compares against. A global
  error `h⁴ + 2e-5 h²`, an h² defect, gives the observed orders `3.966` and `3.872` on these
  steps, which the window passes. The RK4 testset of the same file checks the shrinking
  `|p₂ − 4 − (p₁ − 4)/4| ≤ 2r/ln 2 + |x̂| |p₁ − 4|/4` of the h² model
  (`scripts/order_deviation_model.jl`), where the reference allowance `2r/ln 2` admits the data
  and covers, by assumption, the μh⁴ term and the error floor of the computed results, about
  `1e-14` there. The rotating wave has an exact solution and no reference allowance, so the
  same check there needs an allowance of its own for the error floor of its computed results,
  not the round-off of the error norm: in the RK4 testset that floor is far above round-off.
- kind: missing test
- found: #153

### K200 · The allocation bound of the periodic guess in `test/ansatz/nested_symbolic_derivatives.jl` fails on Windows.

- location: `test/ansatz/nested_symbolic_derivatives.jl` `@test guess_alloc(x_g, nothing, ps_g, int_g) ≤`
- evidence: the test asserts that the guess allocates at most 32 bytes more than one residual
  evaluation, `guess_alloc(…) ≤ res_alloc(…) + 32`. The job "Julia 1 - windows-latest" failed
  this assertion as `15781 ≤ 15765` in CI run 50333362029 on `main` and in CI run 50523547387 on a
  branch that does not touch the file: the difference is 48 bytes. Windows quantises allocation
  figures by 16 bytes, and the tolerance of 32 bytes is not derived from the two figures.
- kind: found late
- found: 2026-12-19

### K202 · `FixedBoundaryNetwork` does not converge on `Wave` data scaled by `1e8`, beyond the scale rule's measured range `1e-4` to `1e4`.

- location: `src/couplings/fixed_boundary.jl` `data.mu = a.mu_anchor * max(one(T), m₀ / L)`
- evidence: the Wave case of `test/couplings/fixed_boundary_steps.jl` ("B2 the scale of the
  data") with its initial and boundary data multiplied by `1e8` ends its first step `MaxIters`
  after 225 iterations, 75 per rung, in `Float64`, and `Stalled` in `Float32`, after 138 and 152
  iterations in two runs; the largest entry of the residual at the end is about `2.3e7` in both.
  The scale rule `μ_eff = μ_anchor max(1, m₀)` is the decided form, and the clause "the scale of
  the data" measures it on `1e-4` to `1e4` only.
- kind: found late
- found: 2026-12-20, the critic of the fixed-boundary network's rebuild, outside the clause "the
  scale of the data"

### K203 · `_coordinate_type` promotes a `Bool` bound of `xspan` to `Float64`.

- location: `src/ansatz/tensor_bspline.jl` `function _coordinate_type(xspan)`
- evidence: `_coordinate_type((true, 2))` returns `Float64` instead of throwing an
  `ArgumentError`, because `float(promote_type(Bool, Int))` yields `Float64` and no guard refuses
  `Bool` bounds (Julia 1.13.5, pre-existing on `33a0291`). Refusing `any(x -> x isa Bool, xspan)`
  closes it.
- kind: found late
- found: 2026-12-21, the critic (pre-existing)

### K204 · `AxisTabulation` produces non-finite `value` and `slope` on subnormal-width spans.

- location: `src/core/weak_form.jl`
  `function AxisTabulation(axis::SplineQuadrature{T}) where {T}`,
  `function AxisTabulation(basis::BSplineBasis{T}, nq::Integer) where {T}`
- evidence: on a 4-cell degree-2 `BSplineBasis` over the subnormal-width span `(0.0, 4.94e-322)`
  in `Float64` (cell width `1.24e-322`), both `AxisTabulation(basis, 2)` and
  `AxisTabulation(SplineQuadrature(basis; nq = 3))` return non-finite entries in `value` and
  `slope` (`all(isfinite, value) == false`, `all(isfinite, slope) == false`; same on
  `(0f0, 1.4f-43)` in `Float32`, Julia 1.13.5). `TensorBSplineAnsatz` only calls
  `AxisTabulation(basis, nq)` on the normalised `[0, 1]` time basis. Refusing subnormal cell
  widths at entry closes it.
- kind: found late
- found: 2026-12-21, the critic

### K205 · `scripts/nonvlasov_benchmark.jl` still cites the closed known issue for the old B-spline CFL bound in its `"wave-k62-gauss2-w1"` benchmark entry.

- location: `scripts/nonvlasov_benchmark.jl` `add!("wave-k62-gauss2-w1"`
- evidence: the entry stem, label, and leading comment describe the legacy `n = (3, 3)` large-CFL
  run by citing the removed `KNOWN_ISSUES.md` entry for the old `c·h/Δx ≤ 1` bound. Updating the
  comment and label in `scripts/nonvlasov_benchmark.jl` closes it.
- kind: docs
- found: 2026-12-21, the critic

### K206 · `uniform` in `test/helpers/problem_generator.jl` draws typed random numbers `rand(rng, T)`.

- location: `test/helpers/problem_generator.jl`
  `function uniform(rng::AbstractRNG, ::Type{T}, lo, hi) where {T}`
- evidence: `uniform` computes `T(lo) + (T(hi) - T(lo)) * rand(rng, T)`, so `Float32` and
  `Float64` problem-generator runs take different random streams rather than rounding one untyped
  `rand(rng)` draw to `T` (pre-existing on `33a0291`). Replacing `rand(rng, T)` with
  `T(rand(rng))` closes it.
- kind: defect
- found: 2026-12-21, the critic (pre-existing)

### K207 · `evaluate!(sample, ::InitialCondition, ...)` omits 1-based indexing and size validation.

- location: `src/initial_guess/guess.jl`
  `function evaluate!(sample::AbstractArray{ST, 3}, ::InitialCondition,`
- evidence: when `c.steps == 0`, `evaluate!(sample, PreviousSlab(), ...)` delegates to
  `evaluate!(sample, InitialCondition(), ...)` before calling
  `Base.require_one_based_indexing(sample)` or checking `size(sample)`, so both `InitialCondition()`
  and step-0 `PreviousSlab()` raise `BoundsError` on zero-based or oversized `sample` arrays rather
  than `ArgumentError` or `DimensionMismatch` (Julia 1.13.5, pre-existing on `33a0291`). Adding
  `Base.require_one_based_indexing(sample)` and a size check to
  `evaluate!(sample, ::InitialCondition, ...)` closes it.
- kind: found late
- found: 2026-12-21, the critic (pre-existing)

### K207 · `Wave.solution_u`, `Wave.solution_v`, and `Wave.solution_w` silently narrow `Float64` parameters when `t` or `x` is `Float32`.

- location: `src/problems/wave.jl` `function solution_u(t, x, params = default_parameters())`
- evidence: `Wave.solution_u`, `Wave.solution_v`, and `Wave.solution_w` compute
  `T = float(promote_type(typeof(t), typeof(x)))` and call `convert_parameters(T, params)`, so
  calling them with `Float32` coordinates and non-exact `Float64` parameters (such as `c = 0.7`,
  `l = 1.7`) truncates the parameters to `Float32` (pre-existing on `02772fe`, Julia 1.13.5).
  Promoting `T` across `params` as well as `(t, x)` closes it.
- kind: defect
- found: 2026-12-21, the critic (pre-existing)

### K208 · `PeriodicVectorWave.check_wave_number` accepts `Bool` wave numbers (`k = true`).

- location: `src/problems/periodic_vector_wave.jl` `function check_wave_number(params)`
- evidence: `check_wave_number` tests `isinteger(params.k)`, which returns `true` for `Bool`
  inputs, so `k = true` is accepted as wave number `1` rather than refused with an `ArgumentError`
  (pre-existing on `02772fe`, Julia 1.13.5). Checking `!(params.k isa Bool) && isinteger(params.k)`
  closes it.
- kind: defect
- found: 2026-12-21, the critic (pre-existing)

### K209 · `VectorWave.vector_density` stores raw `β` without converting to the float type of `params.c`.

- location: `src/problems/wave.jl`
  `function vector_density(; params = default_parameters(), D::Integer = 2, m = 0.0, β = 0.0)`
- evidence: unlike `Wave.density`, which converts `m` and `β` to `float(typeof(params.c))`,
  `VectorWave.vector_density` forwards `β` unchanged to `VectorDensity`, so mixing `Float32`
  `params = (c = 0.5f0,)` with a `Float64` `β` embeds a `Float64` coefficient and upcasts symbolic
  Legendre transforms to `Float64` (pre-existing on `02772fe`, Julia 1.13.5). Converting `β` to
  `float(typeof(params.c))` in `vector_density` closes it.
- kind: defect
- found: 2026-12-21, the critic (pre-existing)

### K216 · `step_residual_and_bound` evaluates the round-off bound `β₀` at the initial guess rather than at the converged solution, underestimating the round-off floor when the iterate grows sharply on step 1.

- location: `src/core/slab_integrator.jl` `function step_residual_and_bound`
- evidence: across slab integrators, `LagrangianPDEProblem` `BoxScheme`, and
  `MultisymplecticPDEProblem` `BoxScheme`/`EulerBoxScheme`, `integrate_step!` computes `β₀` from
  `roundoff_bound` at the initial guess `x₀` and tests convergence against
  `f_abstol + f_reltol * r₀ + β₀`. When the step solution is much larger than `x₀` — for example
  on even-`N` periodic `MultisymplecticPDEProblem` initial data with a nonzero Nyquist mode
  (`SineGordon` at `N = 4` or `PeriodicVectorWave` at `N = 2` under `BoxScheme()`), where the
  exact Preissmann `k Δx = π` Jordan block grows momentum by `4 |P_nyq(u⁰)| / Δt` on step 1 —
  `β₀` stays near the initial-state scale while the true residual round-off at `x_end` scales with
  `β_end ≫ β₀`. On `SineGordon` at `N = 4` (`Float64`, `dt = 0.05`) step 1 solves to
  `4.3e-13 ≈ β_end` while `β₀` is smaller, and in `Float32` the DogLeg/line-search solver stops
  with `LINESEARCH_FAILED` at residual `1.39e-4` on step 1; subsequent steps start from the larger
  level and converge. Re-evaluating `roundoff_bound` at the converged iterate when `rf > β₀`
  would close the `:warn` convergence verdict repo-wide; closing `on_failure = :error` on
  `LINESEARCH_FAILED` (where `GeometricIntegratorsBase` throws before `record_step!` runs) also
  requires updating the nonlinear solve's tolerance or status path.
- kind: defect
- found: 2026-12-21, the critic (pre-existing repo-wide convention)

### K218 · `convert(ST, fi)` in first-order multisymplectic box residuals narrows wide-precision forcing callback values into the problem's element type `T`.

- location: `src/problems/multisymplectic_problem.jl` `function _check_ms_forcing`,
  `src/integrators/multisymplectic_box.jl` `b[off + i] -= convert(ST, fi)`
- evidence: a forcing callback returning `Float64` entries on a `Float32`
  `MultisymplecticPDEProblem` is accepted by `_check_ms_forcing` and narrowed via
  `convert(ST, fi)` in `residual!`, matching `box_residual!` in `src/baselines/box_scheme.jl`.
- kind: found late
- found: 2026-12-21, the critic (matches problem layer and `BoxScheme` baseline)

### K221 · The two long-time V-FTT cases of the benchmark driver use 20 nodes per axis, which do not resolve their Gaussians, and record no field error.

- location: `scripts/nonvlasov_benchmark.jl` `notes = "Variational midpoint on 10-DOF VFTT manifold"`
- evidence: the factors have the standard deviation 0.036. On the initial state the energy is 0.4258 with
  `nq = 20` and 0.4724 with `nq = 48` and with 256. Over the run to `t = 0.9` the maximum relative energy
  deviation of `integrate` (`maximum(energy_error(...))`) is 2.68e-2 with 20 nodes and 5.61e-3 with 48 (detrended
  `osc_amplitude`: 2.53e-2 and 3.77e-3). The relative L² error against
  `yoshida4_periodic_2d` is 4.28 and 3.73; the zero field has 1. `longtime-vftt-rk4-control` has the same
  `nq = 20`, so the comparison of the midpoint rule with RK4 is between two under-resolved runs (Julia 1.13.5, `ed07d659`).
  `nq = 48`, as in `sep-2d-vftt-smoke`, and the oracle error in both rows close it.
- kind: defect
- found: 2026-12-21, audit

### K222 · `PoincareGeneratingVlasov(order = 4)` is of second order in a self-consistent run, and its docstring does not say so.

- location: `src/couplings/vlasov_genfun.jl` `The Poincaré generating-function slab coupling of a`
- evidence: one field, taken at the slab midpoint and constant over the slab, drives the step. On
  `NonlinearVlasovPoisson.landau_damping(; k = 0.5, alpha = 0.25, vmax = 6, timespan = (0, 2))` with
  `GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 1500, sigma = 1.6), nmodes = 6)`,
  the final `electric_energy` differences across `h = 0.2, 0.1, 0.05, 0.025` are 1.58e-3, 3.99e-4, 9.99e-5
  (orders 1.99 and 2.00); `order = 2` gives 1.35e-3, 3.41e-4, 8.54e-5 (Julia 1.13.5). The testset
  `test/problems/vlasov_genfun_1d1v.jl` `@testset "Order on a fixed potential" begin` measures order 4 for
  a prescribed field only. As a control, `:gauss4` of `LowVariationalCoupling` gives 4.03 with splines of
  degree 5. A sentence in the docstring and a self-consistent order test close it; order 4 needs a
  field that varies over the slab, such as the two stages of `:gauss4`.
- kind: docs
- found: 2026-12-21, audit

### K223 · `energy_error` of a transport density with `ψ ≡ 0` divides round-off by round-off.

- location: `src/diagnostics.jl` `return iszero(reference) ? abs.(energies .- reference) :`
- evidence: the canonical energy `-c ψ u_x` is zero for `ψ ≡ 0`. On a moving mesh its first value is
  round-off and not exactly zero, so the function returns the relative form. Runs of `WarpedSplineAnsatz` and
  `CoMovingSplineAnsatz` with a mass drift below 2e-15 return maxima between 0.24 and 6.9. The exception is
  `TangentAdjoint()` with `eps_alpha = 1e-2`, with 7.1e-15, where the mesh energy `½ ε_α ṡ²` of the moving
  shift sets the reference. Static runs return 0. The driver archives the value as `energy_max_rel`. A
  comparison of the reference with the round-off scale of its terms closes it.
- kind: defect
- found: 2026-12-21, audit

### K224 · The mass and L² drifts that the benchmark driver archives for transport include the projection error of the initial data and the error of the output grid, which can hide the drift of the run.

- location: `scripts/physics_diagnostics.jl` `mass_rel_drift = maximum(abs, mass .- mass[1])`
- evidence: `mass[1]` is that of the exact initial data on the output grid. The smoke case
  `transport-per-bspline-smoke` gives 6.45e-5 for the mass and 2.18e-3 for the L² norm, and nearly the same for
  `T = 5`. With the traces of the slabs and the rule of the method the same run gives 2.6e-15 and 8.2e-5. The
  stored traces and `space_quadrature_weights`, with the projection error in a column of its own, close it.
- kind: defect
- found: 2026-12-21, audit

### K225 · With `n_t = p + 1` time nodes, `TensorBSplineAnsatz` does not conserve the L² norm on `LinearTransport` and at `p = 1` is unstable at large steps; the documentation states a bound for the wave equation only.

- location: `docs/src/bspline.md` `recovers the Newmark scheme with`
- evidence: for degree 1 in time the full rule gives the two-step relation
  `sin φ = -θ (2 + cos φ)/3`, `θ = h c κ`, with `φ` the phase of one step and `iκ` an eigenvalue of the
  space derivative on the spline space. It has a real `φ` only for `|θ| ≤ √3`. Degree `(1, 3)`, 24
  periodic cells, `c = 1`, `T = 2`: the largest `θ` is 1.08 at `h = 0.02`, where the L² drift is 1.8e-2, and
  2.70 at `h = 0.05`, where the field error is 9e10. The default rule gives an L² drift of 1.5e-15 and
  8.4e-16. Degree `(3, 3)` with `n = 4` stays bounded at `h = 0.1`, with an L² drift of 2.8e-2. The case
  `transport-per-bspline-smoke` of the benchmark driver sets `n = 4`; without it its L² drift falls
  from 8.2e-5 to 8.4e-16. A sentence on transport in `docs/src/bspline.md`, and the default rule in the
  case, close it.
- kind: docs
- found: 2026-12-21, audit

### K226 · The V-FTT, zoom, KvH, Low and generating-function runs go on after an unconverged step with no warning, and their `converged` is one `Bool` that does not name the step.

- location: `src/ansatz/variational_ftt.jl` `converged &= success`
- evidence: `integrate` of a `VariationalFTTAnsatz` with 6 ranks on the data of `sep-2d-vftt-smoke` ends with a
  field error of 1.6e9 and prints nothing. The slab integrator warns by default and names the step. The
  docstrings document the `Bool`. The V-FTT and zoom results also hold the `residual` and the `bound` of each
  step, from which a caller can find the step. The `RationalChebyshevKvHAnsatz` loop in
  `src/ansatz/rational_chebyshev_kvh.jl` `converged &= step_converged(res, zero(T), bound, options)` holds
  each step's `residual` but omits per-step `bound`. The generating-function result holds the `gauss_residual` of
  each step, but no record of the particle solves. The Low result holds only the largest iteration count.
  One warning with the first unconverged step, or the `on_failure` option of the slab integrator, closes
  it. The KvH, Low and generating-function loops are read, not run to failure.
- kind: defect
- found: 2026-12-21, audit

### K227 · The Gauss residual of `LowVariationalCoupling`, and that of the fibred coupling on its non-constant modes, measure the field solve and not the evolution.

- location: `src/couplings/low_variational.jl` `r = abs(kphi_buf[i] - rhs_buf[i])`
- evidence: the residual is that of the linear system that has just given `φ`. It is 6.9e-16 for random particle
  positions, and 4.7e-14 in `src/couplings/fibred_schur.jl`
  `max_g = max(max_g, abs(lam[m] * phi_m + dot(one_r, pm)))` for a random momentum of zero net charge,
  with no time step taken. On the constant mode of the fibred coupling, where `ϕ̂_m = 0`, the residual is the net
  charge of the momentum, which the solve does not set. Tests assert the residual on runs. For
  `VlasovMaxwellSplitting` the residual is a test of the run, because the field evolves by the current.
  A sentence in the docstrings, and a check of the discrete continuity equation, close it.
- kind: docs
- found: 2026-12-21, audit

### K228 · The V-FTT cases of the benchmark driver in 2, 4 and 6 dimensions, `sep-…d-vftt-w1`, record no field error.

- location: `scripts/nonvlasov_benchmark.jl` `"sep-$(d_dim)d-vftt-w1", "Separable`
- evidence: `_run_vftt_case` gets no oracle there. For `d = 2` the relative L² error against
  `yoshida4_periodic_2d` is 0.191, and the best approximation of the reference by two atoms has 0.173. A 2D oracle in
  the case, and the text "no reference" for 4 and 6 dimensions, close it.
- kind: missing test
- found: 2026-12-21, audit

### K229 · The case "Separable 2D φ⁴ Collision" has no collision, and the best fit found of its two atoms to the solution has a relative L² error of 0.71.

- location: `scripts/nonvlasov_benchmark.jl`
  `label = "Separable 2D φ⁴ Collision · VariationalFTT", tag = :smoke,`
- evidence: the humps are 0.51 apart and a signal moves by `c T = 0.15`. The initial speed of the centres is
  0.72, above `c = 0.5`. The field error of the run is 1.73 at `t = 0.3`, and the best approximation of the
  reference by two atoms has 0.71, by four 0.54, by six 0.45 (multi-start fits, so upper bounds). The run
  leaves its best approximation: 0.044 against 0.042 at `t = 0.03`, 0.78 against 0.53 at `t = 0.15`. The term `φ⁴`
  changes the reference by 1.7e-3. The error stays between 1.726 and 1.731 for `h` from 0.015 to 0.00375, for
  48 and 96 nodes and for an inertia from 0 to 1e-4. Wide atoms with speeds below `c` and a time that reaches
  the encounter, or another name, close it.
- kind: defect
- found: 2026-12-21, audit

### K230 · The documentation of the normal residual of `ZoomComposedAnsatz` does not say that it cannot compare two ansätze.

- location: `src/ansatz/zoom_composed.jl`
  `return normal_manifold_residual(a_pde, a_curv, J_u, weights).residual`
- evidence: each run evaluates the residual at its own state, so the residual does not see the projection error of the
  initial data. In 1D the zoom basis (`sep-1d-zoom-w2`) has the residual 9.9e-2 and the error 0.085 at the end;
  the static sine basis with 12 modes (`sep-1d-static-sine-m12-w2`) has 7.3e-3 and 0.281, with an initial
  projection error of 0.258. Sine modes are eigenfunctions of the Laplacian, so their residual is small also for
  few modes. Within the static family the order agrees with the errors. A sentence in the docstring, and the
  initial projection error beside the residual, close it.
- kind: docs
- found: 2026-12-21, audit

### K231 · The documentation of `eps_alpha` of `WarpedSplineAnsatz` does not say that under `CoefficientRestriction` a positive value can hold the shift fixed on `LinearTransport`.

- location: `src/ansatz/warped_spline.jl` `is the mesh inertia, converted to the element type`
- evidence: `LinearTransport`, `CoefficientRestriction()`, exact shift 0.5. The shift is 0.00000 for
  `eps_alpha = 1e-2` and `1e-4`, and 0.49995 for `1e-12` and `0`, where the truncated SVD chooses it. An
  adjoint `ψ₀ = 0.3 sin 2πx` does not free it: the shift is 0.00017 for `1e-2`, and 0.50000 for `0`. So the
  inertia and not `ψ ≡ 0` holds the mesh. With `TangentAdjoint()`, whose gauge replaces the warp row, the shift is
  0.50000 for `1e-2` too. The docstring gives the inertia term of the action and says that `energy_error` adds the
  mesh energy; it does not say that the momentum map and the symplectic form are also those of the
  regularised action. One paragraph closes it.
- kind: docs
- found: 2026-12-21, audit

### K232 · The Weibel test of `VlasovMaxwellSplitting` asserts growth of the magnetic energy and no rate.

- location: `test/problems/vlasov_maxwell_1d2v.jl`
  `@test maximum(r.Bz_energy) / r.Bz_energy[1] > 50`
- evidence: a separate run with `beta0 = 1e-6`, `timespan = (0, 40)`, `timestep = 0.05`, `nmodes = 2`, `nx = 64`
  and `nv = 256` has the growth rate 0.22687 between `t = 20` and `t = 35`. The linear dispersion relation, expanded
  for a small thermal spread, gives 0.22821, a difference of 0.6 %. An assertion on the rate closes it.
- kind: missing test
- found: 2026-12-21, audit

### K233 · No test compares the frequency of `BoxScheme` with its dispersion relation.

- location: `test/baselines/box_scheme.jl` `@testset "observed order 2 in h and Δx" begin`
- evidence: the test measures the orders in `h` and in `Δx` against an exact solution, and no frequency. In a separate
  run the frequencies of standing modes agree with
  `(2/h) tan(ω h/2) = c (2/Δx) tan(k Δx/2)` to 1e-14 for `c·h/Δx = 0.25, 0.5, 1, 2, 2.5`. At `c·h/Δx = 1` the
  scheme has the exact frequency `c k`; at 0.5, with `c = 0.5`, `k = 4π`, `h = Δx = 0.1`, it is 11 % too high.
  A test with standing modes at two ratios closes it.
- kind: missing test
- found: 2026-12-21, audit

### K234 · `_validated_mrk_sol_time` reads `first(sol.t)` without checking the shape or indexing of `sol.t`.

- location: `src/integrators/multisymplectic_rk.jl` `function _validated_mrk_sol_time(`
- evidence: `_validated_mrk_sol_time` validates `tv = first(sol.t)` for `Bool`, `Dual`, real
  scalar type, and finiteness in `T`, matching `AtomicSolution`'s scalar/1-element `t`. A synthetic
  `sol` carrying an empty vector `sol.t = Float64[]` throws `BoundsError`, while a multi-element or
  offset `sol.t` silently uses its first entry. Checking container length and 1-based indexing
  before calling `first(sol.t)` would tighten synthetic-input validation.
- kind: found late
- found: 2026-12-22, the critic (limit of the decided `_validated_mrk_sol_time` form)

### K235 · Forced multisymplectic `residual!` methods do not validate `sol.t` before computing `t0 = first(sol.t) - dt_T`.

- location: `src/integrators/multisymplectic_rk.jl` `function _gauss_mrk_residual!(`
- evidence: `_gauss_mrk_residual!` and `_lobatto_mrk_residual!` (in
  `src/integrators/multisymplectic_rk.jl` `function _lobatto_mrk_residual!(`) reject `sol === nothing`
  on forced problems but do not run `_validated_mrk_sol_time` on `sol.t`, matching the
  pre-existing convention in `src/integrators/multisymplectic_box.jl`. A synthetic forced
  `residual!` call with `sol = (t = true,)` or `sol = (t = NaN,)` passes the computed `t0` into the
  forcing callback rather than throwing an anchored `ArgumentError`.
- kind: found late
- found: 2026-12-22, the critic (matches pre-existing `multisymplectic_box.jl` convention)

### K237 · Global power-of-two tangent rescaling in `multisymplectic_residual` flushes intra-vector components separated by more than the representable range of `T`.

- location: `src/integrators/multisymplectic_box.jl` `function _ms_scale_pair(`
- evidence: `_ms_scale_vec` and `_ms_scale_pair` shift each tangent vector by one power of two
  chosen from `maximum(abs, ...)`. When one tangent vector carries entries separated by more than
  `1 / floatmin(T)` — for example `d1_bottom = [1e-308, 1e308, 0, 0]`,
  `d1_top = [2e-308, 1e308, 0, 0]`, `d2_bottom = d2_top = [0, 0, 1e308, 0]` on an `L = 0`,
  `K = [0 -1; 1 0]` `BoxScheme()` problem with `N = 2` and `dt = 0.1` (`Float64`) — scaling `d1`
  by `2^(-1023)` underflows the `1e-308` component to `0.0`, so 8-arg `multisymplectic_residual`
  returns `[0.0, 0.0]` instead of the exact `[-20.0, 0.0]` (Julia 1.13.5). Global power-of-two
  scaling handles uniform opposing tangent scales (`1e307` vs `1e-307`) in native precision `T`;
  preserving intra-vector dynamic ranges wider than `1 / floatmin(T)` across coupled cells would
  require extended-exponent arithmetic.
- kind: found late
- found: 2026-12-22, CodeRabbit review on #168

### K238 · `GaussLegendreMRK` grid reconstruction on `xgrid(problem)` is limited below `2r` for `L ≠ 0` and `r ≥ 3`.

- location: `src/integrators/multisymplectic_rk.jl` `# Symmetric 2R-point Lagrange weights at interface`
- evidence: for `L = 0` (`r_L == 0`), direct stage-node initialization gives exact `2r` spatial
  order on `xgrid(problem)` (`GaussLegendreMRK(3, 3)` reaches order `5.997` on the `L = 0`
  harmonic problem). For `L ≠ 0` (`Wave`, `timespan = (0, 0.4)`, `timestep = 0.005`,
  `N ∈ (4, 8, 16)`), `GaussLegendreMRK(3, 3)` achieves spatial order `3.97` on `u` (errors
  `1.38e-5`, `8.80e-7`, `5.57e-8`) and `GaussLegendreMRK(4, 4)` achieves `5.76` on `u` and `4.53`
  on `p` (Julia 1.13.5). Even starting from the exact physical Bloch eigenmode (zero optical
  mode), symmetric `2r`-point stage reconstruction `w_sym` on `r = 3` internal Gauss stages yields
  order `3.96` (`2.50e-4`, `1.38e-5`, `7.80e-7`) because internal Gauss stages have stage order
  `r` (`O(Δx^{r+1})`), which does not cancel under symmetric interpolation for odd `r ≥ 3`, while
  cell-interface values `b_j` of the exact Bloch mode reach order `5.99` (`4.76e-7`, `5.14e-9`,
  `6.66e-11`). Reaching `2r` on `xgrid(problem)` for `L ≠ 0`, `r ≥ 3` requires a
  dispersion-matched (Bloch) initialization and a non-singular cell-interface reconstruction.
- kind: defect
- found: 2026-12-22, CodeRabbit review on #168

### K239 · `LobattoIIIAIIIBMRK` shared-node gradient averaging breaks cell-local discrete multisymplectic conservation when `S(z)` couples `V_L` and `V_L^⊥`.

- location: `src/integrators/multisymplectic_rk.jl` `b[base + row] = lhs - grad_w_acc[row, i, q] * inv_cnt`
- evidence: at shared spatial cell interfaces (`m ∈ {1, r}`), `_lobatto_mrk_residual!` averages
  `W_Lᵀ (∇S + f)` across the two adjacent cells, whose reconstructed `V_L` (`π`) stages differ.
  On the canonical 1D `Wave` `(K, L)` with `S(u, p, π) = (p² - π²)/2 + 0.4 u π`, `N = 3`,
  `dt = 0.05`, `LobattoIIIAIIIBMRK(2, 2)`, and tangents `e1`, `e3`, `multisymplectic_residual`
  returns `[-0.589802028, 0.2752409464, 0.3145610816]` while the global sum `sum(R)` is
  `-7.8e-16` (Julia 1.13.5); removing the `0.4 u π` coupling gives `maximum(abs, R) ~ 1e-15`.
  Separating cell-side interface gradients (or eliminating `V_L` coupling via distinct cell-face
  equations) would restore cell-local conservation for non-separable Hamiltonians.
- kind: defect
- found: 2026-12-22, CodeRabbit review on #168
