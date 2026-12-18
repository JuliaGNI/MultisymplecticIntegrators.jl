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

### K38 · `NetworkAnsatz` in `:all` mode is declined by the method: no solver variant converges it, and its three records are unconverged iterates.

- location: `test/helpers/reference_values.jl:55`, `:59` and `:69`, `src/ansatz/network.jl`
- evidence: the §A case of the `WAVE_NN_FULLY` entry — `Wave` at `h = 0.05`, `xspan = (0, 1)`,
  `S = 10`, `tanh`, `Nw = Nb = 50`, the exact solution as the guess with `OrthogonalGreedy()` — run
  with `NetworkAnsatz(; mode = :all)` and `WeakInitialAndBoundaryConditions()` takes
  `iterations = [54, 77, 51, 53, 51]` at `residual = [0.1088, 0.1346, 0.2991, 0.6403, 0.6917]`,
  each from an initial residual of `[15.31, 70.66, 79.15, 50.10, 68.46]`, and `converged = false`
  at every step, in `Float64`. The entry itself reports `converged = true` at
  `residual = [0.602, 4.789, 270.7, 39.61, 1575.0]`. Its sup-norm deviation from the entry is
  `0.5518` over the five steps in `Float64` and `14.74` in `Float32`, on
  `arm64-apple-darwin27.0.0` (`apple-m4`) at Julia 1.13.3, two BLAS threads; the same entry's
  `:all` arm with the initial condition as the guess deviates by `0.6894` and `1.340` there. The
  record is that run and not a reference: the network's rows are the gradient of a discrete action
  the Newton solve cannot drive to round-off, which is the measured result and not a defect of the
  assembly. The three-step sine-Gordon case of the `SINE_GORDON_NN_FULLY` entry takes
  `iterations = [134, 62, 118]` at `residual = [1.79e-3, 5.19e-3, 2.26e-3]`, each from an initial
  residual of `[0.6580, 0.5470, 0.5158]`, and `converged = false` in `Float64`; the entry reports
  `converged = true` at `residual = [0.2339, 1.549, 139.9]`. Its sup-norm deviation from the entry
  is `0.0137` in `Float64` and `0.0222` in `Float32` over the three steps, on the same machine and
  Julia, and that record too is the run and not a reference. The `WAVE_NN_SYMBOLIC_FULLY` entry is
  the symbolic integrator of the old stack on the same §A case, and this tree's counterpart to it is
  the `:all` arm above, whose deviation from it is `0.2451` in `Float64` and `14.74` in `Float32`
  over the five steps, on the same machine and Julia. The entry's own `u` differs from
  `WAVE_NN_FULLY`'s by up to `0.7615`, so the two entries are separate records and neither is the
  other's reference; `maximum(abs, WAVE_NN_FULLY.u)` is `1.48`. The entry reports
  `converged = true` at `iterations = [5, 2, 27, 7, 1]` and
  `residual = [0.602, 8.766, 6.202, 65.82, 47.99]`, so that record too is the run and not a
  reference. The family is declined by the method and kept in the package for comparison. The
  measurement behind that is a run of this package at `4adae16` with a position-dependent density
  parameter added, at Julia 1.13 and SimpleSolvers 0.14, in `Float64`, over three slab steps, at
  `S = 10`, `tanh` and a degree-3 trace basis on `(2, n)` cells. The package's solver runs at its
  defaults of `4adae16`, `f_abstol = 8 eps = 1.78e-15` and `f_reltol = 1.49e-8`, and the
  Levenberg–Marquardt and variable-projection variants stop on the relative test
  `r ≤ 1.49e-8 r₀` alone. The layer case is the linear-layer Klein–Gordon case of a FEEC–FDTD
  benchmark at 5 GHz (`h = 0.1499`, 71 space intervals), whose density depends on the position;
  the package does not hold that problem.
  On the layer case with 71 trace cells the step has no root, with 82 data rows against 40
  parameters, and stops at `r/r₀ = 4.5e-6, 7.2e-6, 5.1e-5`. On `Wave` with 5 cells it is a
  nonlinear crawl, at `r/r₀ = 2.2e-4, 0.33, 2.9e-3`: the residual is in the range of `J`, and the
  true residual grows along the Newton step. Levenberg–Marquardt from the stall reaches `1.6e-5`
  on `Wave` after 3000 trials, and variable projection reaches `1.2e-5, 1.2e-6, 5.6e-6` on `Wave`
  and errors of 1.5 to 13 on the layer case: no variant converges on either problem.
- kind: defect
- found: 2026-11-07; declined 2026-11-22

### K39 · `NetworkAnsatz` in `:last_layer` mode is declined by the method: its slab has no root, its `WAVE_NN_PARTIALLY` run does not converge, and no cutoff conserves its rotation charge.

- location: `test/helpers/reference_values.jl:57`, `test/initial_guess/trained_hidden_layer.jl`,
  `src/ansatz/network.jl`
- evidence: the same §A case with `mode = :last_layer` takes `iterations = [3, 4, 4, 3, 3]` at
  `residual = [9.41e-4, 1.59e-3, 2.34e-3, 3.12e-3, 2.28e-3]`, each from an initial residual of
  `[2.175, 32.10, 61.90, 92.79, 119.7]`, and `converged = false` at every step, in `Float64`: the
  coupling's `16` constraint rows reach only the `10` output weights, so the step's system is rank
  deficient by at least `6`. The run is measured at `f_abstol = 1.78e-15`, as in the options of the
  §A entry, and `f_reltol = √eps(Float64) = 1.49e-8`, the default of a `SpaceTimeMethod`, not
  their `4.44e-16`, and does not meet
  them: its residuals stay near `1e-3`, at `4.3e-4`, `5.0e-5`, `3.8e-5`, `3.4e-5` and `1.9e-5` of
  the initial residual. The run does not use `network_f_reltol`; the last four ratios lie below its
  `1e-4`, which says nothing about convergence under the run's own settings. The run completes and
  records its stats, and its sup-norm deviation from the §A entry is `581.5` in `Float64` and
  `580.4` in `Float32`, on `arm64-apple-darwin27.0.0` (`apple-m4`) at Julia 1.13.3, the entry being
  a diverged iterate whose own `u` reaches `581.76`; the deviation records that entry and not the
  accuracy of this run. The initial condition as the guess instead of the exact solution gives
  `580.5` and `580.5` in that order. The affine control at `S = 20`, where the freed output weights
  carry every row, converges in two iterations to `7.8e-6` of its initial residual in `Float64` and
  `6.4e-3` in `Float32`, which is what the family's `network_f_reltol` records. The rotation charge
  of a `:last_layer` run drifts, and no cutoff conserves it: `J_h = Σⱼ (u¹ⱼ λ²ⱼ − u²ⱼ λ¹ⱼ)` over
  the top trace and the top multiplier of a `VectorWave` run at `β = 0`, `S = 20`, `D = 2`,
  `degree = 3`, `ncells = (2, 5)`, `f_abstol = 0` and `f_reltol = trained_f_reltol(T)` drifts from
  `-0.4362` to `-0.5558` over ten steps in `Float64`, a largest deviation of `0.1196`, and from
  `-0.4101` to `-0.4783` in `Float32`, `0.0682`; both runs converge at every step in two
  iterations, at largest step ratios of `3.26e-5` and `4.26e-3`. `λ_top` lies in the near-null
  space of the `:last_layer` saddle point, whose constraint block reaches only the output weights —
  the `LinearTransport` Jacobian at `S = 10` and `D = 2` has rank 40 of 52 — so resolving it makes
  the run unstable and truncating it leaves the slab's equations unsatisfied there: at a cutoff of
  `1e-14` the residual reaches round-off and the charge grows to `7.3e16`, at `1e-10` and `1e-12`
  to `-1763`, and the drift is identical to five digits at `1e-2` uncapped, at a cap of two
  iterations, and at `1e-12` with fifty. The factorisation's cutoff in these runs is
  `sqrt(eps(T))`, LAPACK's default of the `LapackPivotedQR()` of SimpleSolvers 0.14. Measured in
  `Float64` and `Float32` on `arm64-apple-darwin27.0.0` (`apple-m4`) at Julia 1.13.3, four BLAS
  threads and `--check-bounds=auto`. The weights are the coupling's own: the trace rule's weights
  pair `λ_top` with the trace, and the unweighted sum drifts by `8.97`. The family is declined by
  the method and kept in the package for comparison. The measurement behind that is a run of this
  package at `4adae16` with a position-dependent density parameter added, at Julia 1.13 and
  SimpleSolvers 0.14, in `Float64`, over three slab steps unless a count is named, with `tanh` and
  a degree-3 trace basis on `(2, n)` cells. The package's solver runs at its defaults of
  `4adae16`, `f_abstol = 8 eps = 1.78e-15` and `f_reltol = 1.49e-8`, and the Levenberg–Marquardt
  variant stops on the relative test `r ≤ 1.49e-8 r₀` alone. The layer case is the linear-layer
  Klein–Gordon case of a FEEC–FDTD benchmark at 5 GHz (`h = 0.1499`, 71 space intervals), whose density depends
  on the position; the package does not hold that problem. The slab has no root: 97–100 % of the
  residual left at the stall is outside the range of the slab Jacobian. On `Wave` at `S = 10` with
  5 cells the steps stop at `r/r₀ = 1.5e-3, 6.2e-5, 7.0e-5`, with a constraint block of 16 × 10;
  on the layer case at `S = 40` with 20 cells the block is 31 × 40 of rank 28. The affine control
  at `S = 20` has a root behind the `√eps` rank cut: Levenberg–Marquardt over the full SVD
  converges at 20 of 20 steps on `Wave`, with an error of `5.7e-3 → 0.17` over the 20 steps,
  against `1.5e-3 → 3.5e-2` for the package's unconverged run. With the data rows reduced to `k`
  directions of the range of the constraint block, the dropped data grow: on the layer case at
  `S = 40` and `k = 29`, the block's rank, the error grows from `2.6` to `6.5e24` over 10 steps,
  and on `Wave` at `k = 6` of rank 10 the dropped data grow from `3.2e-3` to `0.22` in 5 steps.
- kind: defect
- found: 2026-11-07; declined 2026-11-22

### K43 · The network family's surface code repeats the symbolic ansatz's.

- location: `src/ansatz/network.jl`, `src/couplings/weak_multipliers.jl`
- evidence: about 180 lines of the network family nearly repeat the code of `SymbolicAnsatz`:
  `edge!`, `slab_weak_form!`, `free_residual!`, `keep_top!`, `top_values!`, `initsolver` (an
  identical body), the `check_coupling` refusals, `coupling_term!` and `coupling_guess!`. They differ
  only in the surface rule and in the names of the scratch buffers. `network_target_values!`, through
  its helper `point_target!`, repeats `target_values!` of `src/initial_guess/guess.jl`, whose
  `ansatz` argument is unused, and the
  network's `evaluate!(::InitialCondition)` differs from the tensor one only in `trace_basis`. A
  shared supertype with a surface-rule accessor removes the copy; a reuse of `target_values!` widens
  its signature.
- kind: defect
- found: #44

### K44 · The ELM family, a `:last_layer` `NetworkAnsatz` fitted by `TrainedHiddenLayer`, is declined by the method: its slab has no root, and its two soundings are unconverged iterates of another architecture.

- location: `test/helpers/reference_values.jl:61` and `:71`,
  `src/initial_guess/trained_hidden_layer.jl`
- evidence: the `WAVE_ELM_LSGD` entry is the old stack's `LSGD` branch on `Wave` at `h = 0.05`
  over five steps, a network of two hidden layers of twenty units whose field's derivative came
  from `Zygote`, and its own record is `iterations = [4, 6, 7, 4, 4]` at
  `residual = [3.46e-6, 2.25e-4, 2.13e-3, 2.69e-2, 6.22e-1]`, with `energy_error` rising to
  `2.74e14`. This tree's counterpart is the `:last_layer`
  network at `S = 20` fitted by `TrainedHiddenLayer(epochs = 100, learning_rate = 1e-5)` from the
  seed 1234, `degree = 3` and `ncells = (10, 10)`, the old constructor's cells: it takes
  `iterations = [3, 3, 3, 3, 5]` at `residual = [9.61e-5, 8.91e-5, 1.55e-4, 2.21e-4, 3.87e-4]`,
  each from an initial residual of `[7.72, 6.92, 8.65, 10.43, 12.42]`, and `converged = false` at
  every step under `f_reltol = √eps(Float64)`, the default of a `SpaceTimeMethod`. Its sup-norm
  deviation from the entry's
  `u` is `1.79e6`, measured in `Float64` in a cold process on `arm64-apple-darwin27.0.0`
  (`apple-m4`) at Julia 1.13.3, four BLAS threads and `--check-bounds=auto`. The record is that run
  and not a reference: the two are unconverged iterates of two architectures, one with two hidden
  layers and one with one. The `SINE_GORDON_ELM_LSGD` entry is the same `LSGD` branch on
  `SineGordon` over three steps at `h = 0.05`, and its own record is `iterations = [13, 3, 27]` at
  `residual = [1.56e-7, 2.17e-2, 5.56e-3]`, with `energy_error` rising to `4.89e6`. This tree's
  counterpart, the same `:last_layer` method on the same cells, takes `iterations = [4, 6, 4]` at
  `residual = [1.23e-5, 1.22e-5, 1.66e-5]`, each from an initial residual of `[4.31, 4.46, 4.37]`,
  and `converged = false` at every step. Its sup-norm deviation from the entry's `u` is `151.3`, on
  the same machine and with the same settings, and that record too is the run and not a reference.
  The family is declined by the method and kept in the package for comparison. The measurement
  behind that is a run of this package at `4adae16` with a position-dependent density parameter
  added, at Julia 1.13 and SimpleSolvers 0.14, in `Float64`, over three slab steps, at `S = 20`,
  `tanh` and a degree-3 trace basis on `(2, n)` cells, with the package's solver at its defaults
  of `4adae16`, `f_abstol = 8 eps = 1.78e-15` and `f_reltol = 1.49e-8`. The layer case is the
  linear-layer Klein–Gordon case of a FEEC–FDTD benchmark at 5 GHz (`h = 0.1499`, 71 space
  intervals), whose density depends on the position; the package does not hold that problem. The slab has no root.
  On `Wave` with 5 cells the steps stop at `r/r₀ = 1.9e-5, 1.0e-5, 1.3e-5`, with a constraint block
  of 16 × 20 of rank 15; on the layer case with 71 cells the block is 82 × 20 of rank 18, 17 and 4,
  and `‖r‖` goes `0.033 → 0.15 → 30`.
- kind: defect
- found: 2026-11-08; declined 2026-11-22

### K47 · `HardConstraintLifting` on a `NetworkAnsatz`, the TrialNN family, is declined by the method: it converges on `Wave` only under variable projection, with the error of the unconverged run, and its two soundings are unconverged iterates.

- location: `test/helpers/reference_values.jl:63` and `:73`,
  `src/couplings/hard_constraint_lifting.jl`
- evidence: the §A case of the `WAVE_TRIALNN_OGA2D` entry — `Wave` at `h = 0.05`,
  `xspan = (0, 1)`, `xstep = 0.05`, `S = 10`, `tanh`, `degree = 3`, `ncells = (2, 5)`, the exact
  solution as the guess with `OrthogonalGreedy(Nw = 50, Nb = 50)`, five steps — run under
  `HardConstraintLifting` takes
  `iterations = [56, 70, 75, 54, 80]` at `residual = [0.01289, 0.07862, 0.0009895, 0.006161,
  0.005156]`, each from an initial residual of `[2.090, 5.846, 9.451, 12.25, 11.16]`, and
  `converged = false` at every step, in `Float64`. The entry itself reports `status = :failed` after
  four steps, at a `NonlinearSolverException`, so the run's sup-norm deviation from its `u` is taken
  over those four steps and is `0.08319`, where the entry's `u` peaks at `1.2526`. Measured in
  `Float64` in a cold `run-tests.jl` run on `arm64-apple-darwin27.0.0` (`apple-m4`) at Julia 1.13.3,
  four BLAS threads and `--check-bounds=auto`; the test asserts that the deviation is finite and
  writes it with `@info`, and no bound is asserted on it. The record is that run and not a
  reference: the network's rows are the gradient of a discrete action the Newton solve cannot drive
  to round-off, as for K38, and the two runs are iterates of two formulations. The same method on
  `SineGordon`, the case of the `SINE_GORDON_TRIALNN_OGA2D` entry, over three steps at `h = 0.05`
  takes `iterations = [63, 54, 63]` at `residual = [0.004098, 0.06072, 0.002168]`, each from an
  initial residual of `[0.5118, 1.0346, 1.5374]`, and `converged = false` at every step, in
  `Float64`. The entry reports `status = :ok` after its three steps, and the run's sup-norm
  deviation from its `u` is `0.02603` there, where the entry's `u` peaks at `5.045`, measured on the
  same machine and with the same settings; the deviation is recorded with `@info` and no bound is
  asserted on it, and that record too is the run and not a reference. The family is declined by the
  method and kept in the package for comparison; the lifting on a `TensorBSplineAnsatz` is not part
  of that decision. The measurement behind it is a run of this package at `4adae16` with a
  position-dependent density parameter added, at Julia 1.13 and SimpleSolvers 0.14, in `Float64`,
  over three slab steps, at `S = 10`, `tanh` and a degree-3 trace basis on `(2, n)` cells. The
  package's solver runs at its defaults of `4adae16`, `f_abstol = 8 eps = 1.78e-15` and
  `f_reltol = 1.49e-8`, and the Levenberg–Marquardt and variable-projection variants stop on the
  relative test `r ≤ 1.49e-8 r₀` alone. The layer case is the linear-layer Klein–Gordon case of a FEEC–FDTD
  benchmark at 5 GHz (`h = 0.1499`, 71 space intervals), whose density depends on the position; the
  package does not hold that problem. Variable projection converges on `Wave` at every step, in 17
  to 79 trials, with the error of the unconverged run: `8.8e-2` after step 3, against `9.1e-2` for
  plain Levenberg–Marquardt and `0.11` for the package's own solve. On the layer case no variant
  converges: variable projection ends 113 times above the tolerance at step 1, and 6 and 2 times
  above it at steps 2 and 3, at an error of `0.16`.
- kind: defect
- found: 2026-11-09; declined 2026-11-22

### K50 · No live-branch variant of the fixed-boundary network converges, and its `:last_layer` affine control has no solution under `FitTo(Predictor())`.

- location: `src/couplings/fixed_boundary.jl`, `src/core/levenberg_marquardt.jl`,
  `scripts/experiments.jl`
- evidence: the family's live branch is `FitTo(Predictor())` with Levenberg–Marquardt, in both
  bubble forms and with and without the projected solve, and the matrix's thirty rows for it are
  built by `scripts/experiments.jl` without being run. A two-step run at `max_iterations = 3` on
  `Wave` at `h = 0.05`, `Sx = 8`, `St = 10`, `ncells = 20` and `nq = (6, 4)` fails the convergence
  rule at both steps in all four combinations, at final residuals of `9.26e-4` and `1.78e-4` (joint,
  `:abg`), `0.200` and `4.60e-3` (projected, `:abg`), `1.03e-4` and `1.03e-4` (joint, `:tsr`) and
  `0.234` and `4.14e-3` (projected, `:tsr`), from initial residuals of `6.82e-3` (`:abg`) and
  `6.83e-3` (`:tsr`) at the first step, and `0.0766`, `0.335`, `5.74e-3` and `0.335` at the second;
  while the dead branch — `Continuation()` with `Newton()` on a pivoted QR cut at `1e-12` —
  converges 20 of 20 steps at a worst ratio of `2.96e-10` and an error of `6.6156e-4` at `t = 1`.
  The affine control under this guess has no solution at all: `FitTo(Predictor())` moves level 1's
  hidden layer away from level 0's by `35.7` on a quadratic entry, and the Jacobian keeps four null
  directions at `D = 1` and two at `D = 2` in the `c₁` columns and `c₀` rows, so that entry leaves
  `0.302` of `r₀` unreachable by any step — an LU solve leaves `1.8e-2`. The family's own affine
  control is therefore `Continuation()`, which holds the spatial hidden layer at `φ₀`'s fit. The
  non-convergence is a measured result of the method and not a defect of its solve: the matrix
  compares it, a row's `converged` is recorded and never asserted, and a fix would be a different
  solve rather than a different tolerance.
- kind: defect
- found: 2026-11-09

### K51 · `integrate!` applies a method's initial guess twice, so a guess that reads state it writes starts the step from its own output.

- location: `src/core/integrate.jl` `solve!(init(solution, integrator, 1, ntime(solution)`,
  `src/core/slab_integrator.jl` `initial_guess!(sol, history, params, int)`
- evidence: GeometricIntegratorsBase's `solve!` drives each step with
  `integrate!(solstep, integrator)`, which calls `initial_guess!` (GeometricIntegratorsBase
  0.8.0, `src/integrate.jl:21`) and then `integrate_step!`, which calls it again
  (`src/core/slab_integrator.jl` `initial_guess!(sol, history, params, int)`). A guess whose fit
  and target read the block's parameter vector measures its own first output on the second
  application. Measured on `Wave` over two steps, step 2's datum `φ₀` differs from step 1's solved
  `φ₁` by `5.90` at `Sx = St = 4` and by `0.427` at `Sx = 8`, `St = 10`, and by `0` through
  `integrate_step!` alone. The double call is the base's; the family keeps its datum, its momentum
  and its top velocity in the copies `coupling_update!` writes (`phi_next`, `p_next`, `v_top`), and
  its fits read the level the fit builds, so that a second application of its guess cannot move the
  level, the momentum or the velocity the next slab reads.
- kind: upstream
- found: 2026-11-09

### K52 · The bubble's output block is rank deficient at `Continuation()`'s first slab, so a projected solve there eliminates an `a` that is not differentiable.

- location: `src/couplings/fixed_boundary.jl`, `src/ansatz/network.jl` (`bubble_start`)
- evidence: the bubble's start grid is antisymmetric under `k ↦ St + 1 − k`: the units at `k` and at
  `St + 1 − k` are exact negatives, measured to `0.0` at `St = 10`, so a first slab solved from
  `Continuation()` differentiates a bubble whose hidden atoms pair off. At `Wave`, `h = 0.05`,
  `Sx = 8`, `St = 10`, `ncells = 20` and `nq = (6, 4)`, the `∂S/∂a` block `J_aa` of that slab has
  rank 4 of 10 at the cut `√eps(T) · σmax` — 5 of 10 lie above `1e-9` — with singular values
  `0.746, 5.34e-3, 6.94e-5, 7.24e-7, 5.93e-9, 3.7e-17 … 3.6e-25` under `:abg`. A projected step
  from that guess therefore eliminates, by its inner solve, an `a*(z)` that a perturbation of a
  hidden entry breaks, and its reduced Jacobian is not the derivative of `z ↦ F_o(z, a*(z))`. The
  testset "FB5 variable projection" takes its measurements from `FitTo(Predictor())`, whose `J_aa`
  is full rank, and no test asserts a projected solve from `Continuation()`. A `bubble_start`
  without the pairing would be a different guess for every run of the family, and the guess is what
  the matrix compares.
- kind: defect
- found: 2026-11-10

### K53 · The plateau probe's extended-precision entry cannot run, because the fit of the first datum takes an SVD that GeometricSolvers does not provide at `BigFloat`.

- location: `scripts/experiments.jl` (the `BigFloat` plateau entry); GeometricSolvers 0.1.0's
  `SVDFactorization`, which factorises only LAPACK element types, called from
  `src/core/levenberg_marquardt.jl` `function least_squares!(`, reached from
  `src/couplings/fixed_boundary.jl` `function first_datum!(`
- evidence: `integrate` of a `BigFloat` `Wave` with
  `FixedBoundaryNetwork(Sx = 4, St = 4, ncells = 3, nq = (6, 4))`, `solver =
  LevenbergMarquardt()` and `f_reltol = big"1e-30"` raises `MethodError: no method matching
  factorize!!(::GeometricSolvers.DenseSVD{Matrix{BigFloat}, …},
  ::GeometricSolvers.SVDFactorization{Nothing, BigFloat}, ::Matrix{BigFloat})` in
  `least_squares!`, which `first_datum!` calls from `slab_bottom!` before the first slab is solved
  (Julia 1.13.4, GeometricSolvers 0.1.0, the package's own test environment).
  `GeometricSolution(problem)` builds at `BigFloat`. The entry names its own `f_reltol =
  big"1e-8"`, because the family measures no tolerance at `BigFloat` and refuses a caller there
  that names none, and `fixed_boundary_solver_keywords` hands the entry's value to the solver, so
  an integrator that names `LevenbergMarquardt()` builds, as "FB18" builds it, and so does one on
  the family's default GeometricSolvers `Newton` (FB8). The entry stays in the registry and in the build-only testset "FB18", which builds it and
  never runs it. GeometricSolvers 0.1.0 defines the dense SVD's `factorize!!` for a
  `StridedMatrix{<:BlasFloat}` only (`src/linear/dense.jl:330`).
- kind: defect
- found: 2026-11-10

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

### K58 · The TrialNN family has no measured solver tolerance, and the ELM and TrialNN runs solve at the generic defaults.

- location: `scripts/trialnn_matrix_model.jl:29` (`TRIALNN_MATRIX`), `scripts/elm_model.jl:72` and
  `scripts/trialnn_model.jl:80`
- evidence: a network family solves at `f_abstol = 0` and a relative `f_reltol` that it measures
  on its affine control. The network family measured
  `network_f_reltol(Float64) = 1.0e-4` (`test/helpers/testsetup.jl`
  `network_f_reltol(::Type{Float64})`) and the ELM family `trained_f_reltol(Float64) = 1.0e-2`
  (`test/helpers/testsetup.jl` `trained_f_reltol(::Type{Float64})`); no test of
  `HardConstraintLifting` names an `f_reltol`, so the TrialNN rows take the network family's value.
  The run families call `integrate(problem, method)` with no solver keywords, so their steps solve
  at the default options of a `SpaceTimeMethod`, `f_abstol = 8 eps = 1.78e-15` and
  `f_reltol = √eps = 1.49e-8`, and their archives' convergence is judged on another rule than the
  matrix rows of the same method.
- kind: defect
- found: 2026-11-12

### K59 · A network's generated kernels follow the GC history, so a trained run reproduces only within one process.

- location: `src/ansatz/network.jl` `function network_kernels(` and
  `function network_functions(`; `SymbolicUtils` 4.56.1, `src/code.jl:1949` (`_cse_compute`) and
  `src/symbolic_ops/addsub.jl:129` (`_dict_copy_into!` in the call method of `AddWorkerBuffer`,
  `:96`, which `add_worker` reaches)
- evidence: `network_kernels` builds the `field` and `gradient` kernels of an architecture once
  per process, through `network_functions` and `SymbolicNeuralNetworks`' `build_flat_function`,
  and every `NetworkAnsatz` of that architecture reads them. The CSE pass of `SymbolicUtils` emits a
  sum's terms in the order of `arguments(expr)`, not `sorted_arguments`, and that order is the term
  dictionary of whichever hash-consed copy of the term the weak cache holds, so it follows the
  process's allocation and `GC.gc()` history. 4.56 seeds a sum's dictionary with a bulk copy of an
  existing one (`_dict_copy_into!`), which keeps that dictionary's slot order, where 4.55 inserts
  the terms one by one; that this change is the cause is likely and not shown.
  `julia --startup-file=no --project=. scripts/kernel_build_order.jl 20 5 30 3` at `6036a47`
  (Julia 1.13.3, `SymbolicUtils` 4.56.1, no `--check-bounds` flag) builds the kernels of
  `S = 20`, `D = 1` 20 times around the cache, with a `GC.gc()` after every fifth build: the builds
  fall into two classes, 1–10 and 11–20 in `Float64` and 1–5 and 6–20 in `Float32`, whose kernel
  values differ by up to `2.5e-15` and `2.2e-7` relative. One differing line is
  `ps.L1.W[21] * x1[2, k]` against `ps.L1.W[1] * x1[1, k]` in the first term of a sum. The same
  builds at `1e0301e`, which has no cache, are one class with 4.55.0. The 20 epochs of a
  `TrainedHiddenLayer` fit carry the rounding difference to the step: at `1e0301e`, where every
  `NetworkAnsatz` builds its own kernels, test E4a's pair of first steps, looped 30 times per
  element type with 3 builds and one `GC.gc()` between its two steps, differs in 2 of 30 `Float64`
  and 2 of 30 `Float32` trials, by up to `3.1e-12` and `1.3e-3` relative, with 4.56.1, and in none
  with 4.55.0. At `6036a47` the script's part 2 counts none of 30 per element type, because both
  steps read the one cached pair. Within one process the kernels are therefore one build; two
  processes whose history differs before that build can generate different kernels, so a trained
  run does not reproduce bit for bit from one process to the next. Sorted arguments in
  `SymbolicUtils`' CSE would remove the dependence at its source.
- kind: upstream
- found: 2026-11-13

### K62 · The B-spline slab integrator on the wave equation is stable only up to about `c·h/Δx = 1`.

- location: `src/core/weak_form.jl`
- evidence: above the bound the high space modes grow by a factor `ρ` per step from round-off. The
  spectral radius of the one-step map of `Wave` (`c = 0.5`) under `CoefficientRestriction` on
  `2f916a2`, Julia 1.13.4, is `1` to round-off at every ratio measured up to `c·h/Δx = 1`, and
  `ρ ≈ 3` at `c·h/Δx = 2` and `3.7` at 16 for degree 1, `1.13` at 2 and `5.7` at 16 for degree 2;
  bisected at `nx = 40`, the bound is `1.0022` at degree 1 and `0.99988` at degree 2. At degree 1
  the step is the Newmark scheme with `β = 1/6`, `γ = 1/2`, whose spectral radius equals the
  measured one to about `1e-14`. Every step converges, so a short run looks right:
  `test/verification/long_time_energy.jl` runs the three couplings at `c·h/Δx = 0.9` for 80 steps
  under a largest `L²` error of `1e-2`, and records the largest error of 40 steps at `c·h/Δx = 4`
  without a bound. The first rung of the self-difference ladder of
  `test/verification/manufactured.jl`, `h = 0.1` at `nx = 20`, runs at `c·h/Δx = 1`, at the bound.
  A stable time rule is not part of the package; it is planned as separate work.
- kind: defect
- found: 2026-11-14

### K64 · The hidden-row check of the per-component lifting holds to `16 * eps(T)`, a bound set from one measurement.

- location: `test/couplings/hard_constraint_lifting.jl:438`
- evidence: the testset "L4 the lifting acts per component on VectorWave, $T" asserts
  `maximum(abs, b₂[1:(3S)] .- 2 * b₁[1:(3S)]) ≤ 16 * eps(T) * maximum(abs, b₁)` for `Float64`
  and `Float32`. The largest measured difference is about 11.4 eps of `maximum(abs, b₁)`, in
  `Float64` on Julia 1.13.4, `windows-latest`
  (run 43575557665, job 132388889007), so the margin is about 1.4. The bound is the measured
  worst case rounded up; it is not derived from the error of the sum over the two components.
- kind: missing test
- found: #73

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

### K72 · A cache lookup of a `NetworkAnsatz` integrator allocates.

- location: `src/ansatz/network.jl` `function ansatz_data_type(a::NetworkAnsatz`
- evidence: `ansatz_data_type` of a `NetworkAnsatz` returns
  `NetworkSlab{ST, T, typeof(a), typeof(parameter_set(a, Vector{ST}(undef, a.np)))}`, and
  `parameter_set` builds a parameter set of views into that new vector. The type folds to a
  constant, but the compiler keeps the call, so `cache(int, T)` allocates the vector at every
  lookup, and `residual!` and the solve's other calls of `cache(int, ST)` pay for it.
  `@allocated` of a warm `cache(int, T)` with `T` known at the call site, over the unforced
  entries of `test/helpers/quality_cases.jl`: 192 and 224 bytes at `Float64` (`D = 1`, `2`) and
  128 and 144 bytes at `Float32` for the three network methods, and 0 bytes for the other six slab
  methods, on Julia 1.13.4. A type-level form of the parameter set's type would remove it.
- kind: defect
- found: 2026-11-15

### K76 · `test/ansatz/tensor_bspline.jl` reaches the 60 s that a `core` file may take.

- location: `test/ansatz/tensor_bspline.jl`
- evidence: two cold runs of `run-tests.jl <repository> core` on Julia 1.13.4, 13 files, all pass:
  196 s at load 6.25 and 188 s at load 7.39. The file took 61.1 s in the first run and less than
  60 s in the second. It is a `core` file at `3cef8d8` too. Whether it is above the limit at the
  machine's usual load is open.
- kind: not verified
- found: 2026-11-21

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

### K78 · The affine controls of the manual's network and ELM examples do not converge under the default solver options.

- location: `docs/src/network.md:29`
- evidence: on `Wave.problem(timespan = (0.0, 0.2), timestep = 0.1, xstep = 0.05)`, the second
  example of `docs/src/network.md`, `NetworkAnsatz(S = 4, mode = :last_layer, xspan = (0.0, 1.0),
  degree = 2, ncells = (2, 4))` under `WeakInitialAndBoundaryConditions()`, records
  `iterations = [3, 3]`, `residuals = [0.005585, 0.005472]` from
  `initial_residuals = [1.2278, 0.5532]` and `converged = [false, false]`. The second example of
  `docs/src/elm.md`, the same ansatz with `FitTo(PreviousSlab(); method =
  TrainedHiddenLayer(epochs = 5))` and `linear_solver = true`, records `iterations = [2, 2]`,
  `residuals = [0.07234, 0.02230]` from `initial_residuals = [0.5681, 11.260]`; its Newton run in
  the first example ends at the same residuals. The docstring of `NetworkAnsatz`
  (`src/ansatz/network.jl` `two Newton iterations reach its tolerance`) says that two Newton
  iterations reach the tolerance of a `:last_layer` step wherever the output weights carry every
  constraint row of the coupling. `network_f_reltol` of `test/helpers/testsetup.jl` is measured at
  `S = 20`, with step ratios up to `7.8e-6`; the examples use `S = 4` and `integrate`'s default
  options. Whether a step at `S = 4` has a root that the residual norm can reach is open. Under the
  default GeometricSolvers `Newton`, with the SVD cut at `√eps(T)` and `DogLeg()`, the network
  example ends both steps at `LINESEARCH_FAILED` and records `iterations = [2, 2]` at the same
  residuals, `[0.005585, 0.005472]` from `[1.2278, 0.5532]`, and `converged = [false, false]`
  (Julia 1.13.4, GeometricSolvers 0.1.4 and 0.1.5); the direct run of the ELM example does not
  depend on the nonlinear solver.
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

### K83 · `src/couplings/weak_multipliers.jl` has 841 lines, against a target of about 350.

- location: `src/couplings/weak_multipliers.jl`
- evidence: `wc -l src/couplings/weak_multipliers.jl` prints `841`. The file holds
  `WeakInitialCondition` and `WeakInitialAndBoundaryConditions`, and the audit of 2026-10-31 set
  its target at about 350 lines. It has methods for `TensorBSplineAnsatz` (`:95`),
  `SymbolicAnsatz` (`:480`) and `NetworkAnsatz` (`:653`). The redraw of the kernels and couplings
  (`e7df04f`) left 395 lines; the symbolic ansatz added 179 (`3094f5f`) and the network ansatz 199
  (`72a9df4`), as `git diff --shortstat <c>^ <c> -- src/couplings/weak_multipliers.jl` prints.
  The file also contracts its trace tables in scalar loops that a `mul!` on the tables would
  replace: `row_dot` (`:223`), a row of a table against a vector, and the sum in `basis_load!`
  (`:194`) of the multipliers' coefficients against the basis at each node. They stay as they are
  until the rewrite to about 350 lines, of which replacing them is a part.
- kind: defect
- found: 2026-10-31

### K84 · The direct linear-solve slab Jacobian (`linear_solver = true`) is dense and built by ForwardDiff over the whole residual.

- location: `src/core/slab_integrator.jl`
  `J = jacobian_of((b, z) -> residual!(b, z, sol, params, int)`
- evidence: nonlinear `Newton` solves on `TensorBSplineAnsatz`, `CoMovingSplineAnsatz`, and
  `BoxScheme` assemble colored sparse Jacobians (`AutoSparse` + `KnownJacobianSparsityDetector` in
  `src/core/sparsity.jl`), whereas `linear_solver = true` still builds a dense Jacobian via
  `jacobian_of` and factorises it in a dense `GeometricSolvers.LinearSolver`. The fixed-boundary
  network's `LevenbergMarquardt` builds a dense `ForwardDiff` Jacobian in place with a preallocated
  `JacobianConfig` (`src/core/levenberg_marquardt.jl` `function _lm_residual_jacobian(`), which
  matches its dense ansatz. Sparse assembly and factorisation for `linear_solver = true` on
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

### K91 · The relative convergence rule asks a fixed-boundary step with a small initial residual for a residual below the floor its slab reaches.

- location: `src/couplings/fixed_boundary.jl` `function fixed_boundary_f_reltol(`,
  `function default_options(`
- evidence: a step converges at `r ≤ f_abstol + f_reltol · r₀ + β`, with `β` the round-off bound
  of its residual, and the family's `Float64`
  defaults are `f_reltol = 1e-8` and `f_abstol = 0`. The case is a problem with a position-dependent density
  parameter, which the package does not hold, on 71 cells at `h = 0.1499` over 119 steps, `:tsr`,
  with `FixedBoundaryNetwork(Sx = 8, St = 10, ncells = 20, nq = (6, 4))`, `Continuation()` and
  SimpleSolvers' `Newton()`, in `Float64` (Julia 1.13, SimpleSolvers 0.14). Step 80 stops after 37
  iterations at `r₀ = 174.7` and `r/r₀ = 1.71e-8`: SimpleSolvers reports stagnation at
  `‖r‖ = 2.98e-6`, a floor that no step lowers, because the residual lies outside the range of the
  Jacobian (share 1.000), and Levenberg–Marquardt from that iterate stops at its μ cap without
  moving. Seven converged steps of the same run end above that floor, at `3.0e-6 … 6.2e-6`. `r₀` is
  110–175 at the turning points of the field (steps 1, 20–21, 40–41, 60–61, 80–81) and up to `6.0e3`
  between them, so with `f_abstol = 0` the relative rule asks those steps for the smallest absolute
  residual of the run. Which steps fail depends on round-off in the history: a 21-step run of the
  same case differs from the 119-step run from step 7 on, as K59 records for the network's
  generated kernels. The tolerance stays as it is; an `f_abstol` would be a change of the rule.
- kind: defect
- found: 2026-11-23

### K94 · On the coarse quadrature of `ncells = 3`, the Newton solvers stall at the cap where Levenberg–Marquardt reduces the residual by six orders.

- location: `src/couplings/fixed_boundary.jl`
  `function default_solver(::SpaceTimeGalerkin{<:FixedBoundaryNetwork})`
- evidence: `Wave` at `h = 0.05` over two steps, with
  `FixedBoundaryNetwork(Sx = 8, St = 10, ncells = 3, nq = (6, 4))`, `Continuation()` and the
  family's default options, in `Float64` (Julia 1.13.4, SimpleSolvers 0.14.4). Under SimpleSolvers'
  `Newton()` both steps stop at the cap of 300 iterations, in both forms: from `r₀ = [0.4689,
  0.0544]` to `r = [0.4559, 0.0317]`. Under the default GeometricSolvers `Newton` both steps stop
  at the cap too, in its own record: from `r₀ = [0.5072, 0.3143]` to `r = [1.01e-3, 2.20e-3]`
  (`:abg`) and from `r₀ = [0.5072, 0.3035]` to `r = [9.54e-4, 7.23e-3]` (`:tsr`), GeometricSolvers
  0.1.4. Under `LevenbergMarquardt()` both steps also stop at 300
  iterations, at `r = [1.18e-7, 1.37e-7]` (`:abg`) and `[6.96e-7, 6.07e-7]` (`:tsr`) from
  `r₀ = [0.4689, 0.398]`, so their ratios are above `f_reltol = 1e-8` as well. Every measurement behind the
  default is on `ncells = 20`, and the default's docstring is limited to it. `fixed_ansatz` in
  `test/helpers/fixed_boundary_setup.jl` builds this quadrature, and FB10, which solves one slab of
  it, names `LevenbergMarquardt()`.
- kind: defect
- found: #91

### K95 · The projected Levenberg–Marquardt solve evaluates the Jacobian of the whole slab at every inner Newton step.

- location: `src/core/levenberg_marquardt.jl` `function lm_problem(` (the `BlockEliminated` problem);
  GeometricSolvers 0.1.0's `BlockEliminated`, which calls the problem's `J` for the whole system
- evidence: `LevenbergMarquardt(variable_projection = true)` eliminates the bubble's output block
  by `BlockEliminated` on the square problem whose `J` is `_lm_residual_jacobian`, the in-place
  `ForwardDiff` Jacobian of the whole slab residual (`src/core/levenberg_marquardt.jl`
  `function _lm_residual_jacobian(`). `BlockEliminated` solves the block again at every outer
  trial and evaluates that Jacobian at every inner Newton step. Its inner stop is the larger of
  `10 eps ‖F_y⁰‖` and `‖F_o‖² / 2` of the outer residual. Late in a solve the second falls below
  the first, which a slab residual does not reach, and the inner loop then runs to its cap of 50
  steps: GeometricSolvers 0.1.0 takes a step that does not lower the inner residual and goes on.
  Under the profiler, 88 % of a projected run (`Wave`, `:tsr`, `Continuation()`, cap 3, two
  steps) is in the whole-slab `ForwardDiff` Jacobian, 85 % from the inner Newton loop (profile of
  2026-11-30, with `J` built by `jacobian_of`). The two projected runs from
  `Continuation()`, the guess of K52 (`Wave`, `h = 0.05`, two steps, cap 20; Julia 1.13.4, aarch64
  macOS, one run each), take 7.2 s (`:abg`) and 108.3 s (`:tsr`), where the hand-written solve
  took 3.0 s and 0.5 s. A copy of the inner loop that stops at the first step that does not lower
  the inner residual takes 5.4 s and 15.0 s, with the same residuals and solution errors to three
  digits. The inner `Newton` here truncates its SVD on a rank-deficient block and projects at
  almost every step, so the stop must apply also after a projection.
  JuliaGNI/GeometricSolvers.jl#164, released in 0.1.1, starts such a step from the residual at the
  projected iterate and stops at every step: at its head 23c81f7, the two runs make 1268 and 2176
  slab Jacobians, against 1323 and 4715 on 0.1.0, in 5.8 s and 32.0 s (load average 6 to 9). The `:tsr`
  solution errors agree to four digits; the `:abg` step-2 error is 1.82e-4, against 2.40e-4. The
  compat bound `"0.1"` admits both releases. A Jacobian of
  the eliminated block alone needs `BlockEliminated` to take one.
- kind: upstream
- found: 2026-11-30; a limit of the chosen form: the projected variant is
  `BlockEliminated(NonlinearProblem(f!, J), projected; …)` with the package's Jacobian as `J`

### K96 · `least_squares!` infers `Any`, because two GeometricSolvers constructors infer a non-concrete type.

- location: `src/core/levenberg_marquardt.jl` `function lm_method(`, `function lm_problem(`;
  GeometricSolvers 0.1.0's `LevenbergMarquardt(R; …)` and `BlockEliminated(…)`
- evidence: `LevenbergMarquardt(T; μ₀, …)` with a runtime `μ₀` infers
  `LevenbergMarquardt{T, Val{_A}}`, because it returns `Val(scaling)` from a runtime `Symbol`, and
  `BlockEliminated(…)` leaves its `linear_inner` type parameter as `_A`. In a fresh process,
  `Base.return_types(least_squares!, (Vector{Float64}, typeof(fit!), Int))` gives `Any`. On
  concrete inputs
  `GeometricSolvers.solve` infers `iterations::Int32`, and every value is right. The cost is one
  dynamic dispatch per solve: on a 3×1 fit at a cap of 50 (Julia 1.13.4), 3.4 µs and 4048 B with
  a typed method against 5.0 µs and 4896 B. The fix is in the two constructors; the change that
  takes it adds an `@inferred` test on `least_squares!`.
- kind: upstream
- found: 2026-12-01; a limit of the chosen form: the change that brings in GeometricSolvers
  builds `LevenbergMarquardt(T; μ₀, …)` and `BlockEliminated(…)` from the caller's values and
  leaves GeometricSolvers unchanged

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
  to GeometricIntegratorsBase, and the callback's to this package. The default
  solver of every family is a GeometricSolvers `Newton`, so a run that names no solver reaches it:
  the testsets R1a and R1b of `test/integration/integrator_shell.jl` assert the interleaved
  warnings on the default, and FB16 of `test/couplings/fixed_boundary_steps.jl` on a
  fixed-boundary network.
- kind: defect
- found: 2026-12-02; a limit of the chosen form: the change that brings in GeometricSolvers
  methods keeps both warnings and records the doubled one

### K99 · A caller's `GeometricSolvers.Newton()` ends a run of the symbolic or the network ansatz at its first step with `SINGULAR`.

- location: `src/core/integrate.jl` (the `integrate` docstring)
- evidence: the default linear solve of `GeometricSolvers.Newton()` is `LUFactorization()`, and a
  `GeometricSolvers.Newton` that a caller names keeps its linear solve: the family cuts an
  `SVDFactorization` that names no cut and changes no other method. The symbolic travelling wave
  of `test/ansatz/symbolic.jl` (`travelling_problem(Float64)`, `travelling_ansatz(Float64)`,
  `WeakInitialAndBoundaryConditions()`, five steps) with `solver = GeometricSolvers.Newton()` ends
  at `SINGULAR after 1 iterations` at n=1 and keeps no trace; on the family's default, `Newton` with the SVD cut at
  `√eps(T)` and `DogLeg()`, every step converges in one iteration, at residuals of at most
  `7.4e-15` (Julia 1.13.4, GeometricSolvers 0.1.4 and 0.1.5, GeometricIntegratorsBase 0.7.4). The
  `:all` `NetworkAnsatz`
  (`S = 10`, `degree = 3`, `ncells = (2, 5)`, `FitTo(InitialCondition(); method =
  OrthogonalGreedy())`, `Wave` over five steps) returns `SINGULAR after 4 iterations` at n=1 with
  `GeometricSolvers.Newton()` (GeometricSolvers 0.1.3 and 0.1.5); with `SVDFactorization` it takes
  all five steps, and the first four do not converge, as K38 records for every solver
  (GeometricSolvers 0.1.3). Under GeometricSolvers 0.1.5, on `Wave` with `h = 0.05`,
  `xstep = 0.05` and the time span `(0, 0.25)`, none of the five steps converges: the steps end at
  `STALLED` or `MAXITERS`, with `residual / r₀` from `5.9e-7` to `8.8e-2`. Under
  GeometricIntegratorsBase 0.8 the network run warns "Nonlinear solver failed at timestep n=1:
  GeometricSolvers returned SINGULAR after 4 iterations" and ends at
  `ReturnCode.InternalLinearSolveFailed`, with no trace and no record; the testset "a step at
  SINGULAR ends the run before its record" of `test/integration/step_outcome.jl` asserts it
  (Julia 1.13.5, GeometricIntegratorsBase 0.8.0, GeometricSolvers 0.1.7).
- kind: defect
- found: PR #95; a limit of the chosen form: a caller's linear solve is kept, and only an
  `SVDFactorization` with no cut of its own takes the family's cut

### K100 · A `:last_layer` network's direct linear solve has no `BigFloat` factorisation, because GeometricSolvers' dense SVD takes only LAPACK element types.

- location: `src/ansatz/network.jl` `direct_method(::NetworkAnsatz`,
  `src/core/slab_integrator.jl` `function factorise_held(::Nothing`
- evidence: `factorise_held(nothing, BigFloat[2 1; 1 3], direct_method(ansatz, BigFloat))`, with
  the `NetworkAnsatz(S = 20, D = 2, mode = :last_layer, degree = 3, ncells = (2, 5))` of E3b at
  `BigFloat`, raises `MethodError: no method matching
  factorize!!(::GeometricSolvers.DenseSVD{Matrix{BigFloat}, …},
  ::GeometricSolvers.SVDFactorization{Nothing, Nothing}, ::Matrix{BigFloat})` (Julia 1.13.4,
  GeometricSolvers 0.1.3). Under the network's default GeometricSolvers `Newton` the integrator
  builds at `BigFloat`, and `integrate` of a `:last_layer` network (`S = 4`, `degree = 3`,
  `ncells = (2, 5)`) with `linear_solver = true` on a `BigFloat` `Wave` raises this `MethodError`
  at its first step (GeometricSolvers 0.1.4). A B-spline direct run at `BigFloat` factorises with
  GeometricSolvers' generic LU and converges (R2 of `test/ansatz/tensor_bspline.jl`).
- kind: upstream
- found: 2026-12-04, one issue with K53; a limit of the chosen form: the network's linear method is
  the SVD, with no fallback, by the decision of the direct mode's port to GeometricSolvers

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
  `--check-bounds=auto`, MultisymplecticIntegrators `b6369c2` against `8863349`). A network direct
  step allocates less than at `b6369c2` on E3b and E3c of
  `test/initial_guess/trained_hidden_layer.jl` and on the run of `docs/src/elm.md`, measured on
  `96a4880`, before the barrier moved to the two solves.
- kind: defect
- found: 2026-12-04; a limit of the chosen form: the direct step's Jacobian comes from `jacobian_of`
  by the decision of the direct mode's port to GeometricSolvers

### K104 · A Newton step at `BigFloat` on the default of the symbolic, the network and the fixed-boundary slab throws, because GeometricSolvers' dense SVD takes only LAPACK element types.

- location: `src/ansatz/symbolic.jl`
  `function default_solver(::SpaceTimeGalerkin{<:SymbolicAnsatz})`, `src/ansatz/network.jl`
  `function default_solver(::SpaceTimeGalerkin{<:NetworkAnsatz})`, `src/couplings/fixed_boundary.jl`
  `function default_solver(::SpaceTimeGalerkin{<:FixedBoundaryNetwork})`; GeometricSolvers' dense
  SVD (as K100)
- evidence: on `Wave.problem(T = BigFloat, timestep = 0.05)` over one step, the default builds
  for every family. A symbolic slab (`p[1] * sin(p[2] * x - p[3] * t)`, `start = [1, 1, 1]`,
  `WeakInitialAndBoundaryConditions()`, `xstep = 0.25`), an `:all` network slab (`S = 2`,
  `degree = 3`, `ncells = (2, 5)`, `quadrature_order = 4`) and a fixed-boundary slab
  (`Sx = St = 4`, `ncells = 3`, `xstep = 0.05`, `f_reltol = big"1e-30"`) throw `MethodError: no
  method matching factorize!!(::GeometricSolvers.DenseSVD{Matrix{BigFloat}, …}` at the first
  step. The B-spline slab
  (`degree = 2`, `ncells = (2, 4)`, `n = 3`, `x_boundary = Dirichlet()`,
  `CoefficientRestriction()`, `xstep = 0.25`) and the box scheme converge on the default in one
  iteration, and on SimpleSolvers' `Newton()` in two (Julia 1.13.4, GeometricSolvers 0.1.5,
  GeometricIntegratorsBase 0.7.4, arm64 macOS).
- kind: upstream
- found: 2026-12-05, issue #98; a limit of the chosen form: GeometricSolvers' `Newton` is the
  default of every family, with no fallback at `BigFloat`

### K106 · The steps of the hard-constraint lifting's test slab do not converge on the default solver.

- location: `test/couplings/hard_constraint_lifting.jl:204-253` (L1)
- evidence: L1 integrates `lifting_problem(T; steps = 1)` and `lifting_problem(T; steps = 2)` with
  `lifting_method(T)` on the default GeometricSolvers `Newton` with `DogLeg()`. In `Float64` each of
  the three solves ends at `MAXITERS`, and the two-step run records `converged == [false, false]`
  with `residual / r₀` of `4.0e-3` and `8.1e-4`; in `Float32` each solve ends at
  `LINESEARCH_FAILED`, with `3.1e-3` and `1.2e-3`. L1 asserts the lifted field at the boundary and
  the carried trace, which hold on these iterates. The full step without a globalization stops at
  a spurious root, whose top trace is at most `2.6e-9` against `1.17`, and fails L1. Under
  `Backtracking`, `StrongWolfe`, `Bisection` and `LevenbergMarquardt` the `Float64` solves end at
  `MAXITERS` or `LINESEARCH_FAILED` too, and `solver = SimpleSolvers.Newton()` leaves both steps
  of the two-step run unconverged in both types (Julia 1.13.4, GeometricSolvers 0.1.4,
  GeometricIntegratorsBase 0.7.4, SimpleSolvers 0.14.4). The default's figures are the same under
  GeometricSolvers 0.1.5.
- kind: defect
- found: 2026-12-05; a limit of the chosen form: the default takes `GeometricSolvers.DogLeg()`, and
  none of the globalizations above converges these steps

### K107 · The steps of the two-output network on `VectorWave` do not converge on the default solver.

- location: `test/ansatz/network_cases.jl:73-97` (N4)
- evidence: N4 integrates ten steps of `VectorWave` (`β = 0.5`, `h = 0.05`) with
  `network_ansatz(T; S = 10, D = 2)` under `WeakInitialAndBoundaryConditions()` and the
  `FitTo(InitialCondition(); method = OrthogonalGreedy())` guess, on the default GeometricSolvers
  `Newton` with `DogLeg()`. In `Float64` every step takes the cap of 100 iterations and warns
  `MAXITERS`, with `residual / r₀` from `8.3e-4` to `1.6e-2` (step 1: `3.95` to `6.3e-2`); in
  `Float32` the steps take 5 to 9 iterations and warn `LINESEARCH_FAILED` or `STALLED`, with
  `residual / r₀` from `2.4e-3` to `0.14`. No step converges. N4 asserts finite states and a
  residual below the initial one at step 1, which hold. The full step without a globalization
  grows the residual of step 1 from `3.95` to `4.35e5` and fails N4. Under `Backtracking`,
  `StrongWolfe`, `Bisection` and `LevenbergMarquardt` the `Float64` solves end at `MAXITERS` or
  `LINESEARCH_FAILED` too, and `solver = SimpleSolvers.Newton()` converges none of the ten steps in
  either type (Julia 1.13.4, GeometricSolvers 0.1.4, GeometricIntegratorsBase 0.7.4,
  SimpleSolvers 0.14.4). The default's figures are the same under GeometricSolvers 0.1.5.
- kind: defect
- found: 2026-12-05; a limit of the chosen form: the default takes `GeometricSolvers.DogLeg()`, and
  none of the globalizations above converges these steps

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

### K109 · The first `Float64` step of the registry's symbolic entry does not converge on the default solver.

- location: `test/ansatz/symbolic.jl` `@testset "A5a the entry's parameters` (A5a)
- evidence: A5a integrates the entry's `symbolic_problem` with `symbolic_method` at
  `f_abstol = 0` and `f_reltol = symbolic_f_reltol(T)`, `1e-12` in `Float64`. On the default
  GeometricSolvers `Newton` with `DogLeg()` the two `Float64` steps take 5 and 3 iterations and end
  at `residual / r₀` of `1.46e-12` and `4.2e-13`, so `converged == [false, true]`; with
  `solver = SimpleSolvers.Newton()` they take 6 and 3 iterations, at `9.8e-13` and `1.0e-13`, and
  both converge. In `Float32` neither solver converges a step: `2.0e-4` and `1.4e-4` on the
  default, `1.3e-4` and `7.9e-5` on SimpleSolvers' `Newton`, against `1e-6`. A5a records the
  convergence and does not assert it (Julia 1.13.4, GeometricSolvers 0.1.4 and 0.1.5,
  GeometricIntegratorsBase 0.7.4, SimpleSolvers 0.14.4).
- kind: defect
- found: 2026-12-05; a limit of the chosen form: the default takes `GeometricSolvers.DogLeg()`
  at the stop of its options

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

### K125 · At `Float32`, a caller's `f_reltol = nothing` on a fixed-boundary network solves at the measured `f_reltol = 3e-2` in place of the default `f_reltol = 0`.

- location: `src/couplings/fixed_boundary.jl` `function resolved_f_reltol(`
- evidence: the family's `Float32` default is `f_abstol = 0.0f0` and `f_reltol = 0.0f0`, so that a
  step converges at the round-off bound of its residual alone, and a caller's keyword replaces the
  default of its own key alone. `resolved_f_reltol` reads an `f_reltol` of `nothing` as a caller
  who names none and fills in `fixed_boundary_f_reltol(Float32) = 3.0f-2`, so a caller who names
  `f_reltol = nothing` gets the measured relative rule without the round-off bound, which stops
  each step after one iteration far above the floor of its residual, and not the family's default
  pair. On `Wave` at
  `h = xstep = 0.05`, `FixedBoundaryNetwork(Sx = 8, St = 10, ncells = 3, nq = (6, 4), D = 1)`,
  `solver(GeometricIntegrator(problem, method; f_reltol = nothing)).options` is, for the default
  `Newton`, `GeometricSolvers.Newton()`, `GeometricSolvers.Picard()` and `LevenbergMarquardt()`
  alike (Julia 1.13.5, GeometricIntegratorsBase 0.8.1, GeometricSolvers 0.1.9):

  ```
  Float64 f_reltol=nothing: f_abstol=0.0 f_reltol=1.0e-8
  Float32 f_reltol=nothing: f_abstol=0.0f0 f_reltol=0.03f0
  ```

  At `Float64` the result equals the family's default. Refusing `nothing` from a caller, or
  reading it as the default pair, needs a decision on what `nothing` means as a caller's value.
- kind: found late
- found: 2026-12-14; a limit of the chosen form: each keyword resolves on its own

### K126 · A caller's `GeometricSolvers.Newton()` or `GeometricSolvers.Picard()` ends a `Float32` fixed-boundary run at its first step.

- location: `src/couplings/fixed_boundary.jl` `function initsolver(solvermethod::GeometricSolvers.NonlinearMethod,`
- evidence: on `Wave` at `h = xstep = 0.05` over two steps, with
  `FixedBoundaryNetwork(Sx = 8, St = 10, ncells = 3, nq = (6, 4), D = 1)` and `FixedBoundary()`
  in `Float32`, `integrate(GeometricIntegrator(problem, method; solver = s))` ends with no step
  recorded for `s = GeometricSolvers.Newton()`, whose linear solve is `LUFactorization()`, and for
  `s = GeometricSolvers.Picard()`; the family's default `Newton`, with the truncated SVD, and
  `LevenbergMarquardt()` end `Success`. The same on the package at `903f829`, so the failure does
  not depend on the default tolerances (Julia 1.13.5, GeometricIntegratorsBase 0.8.1,
  GeometricSolvers 0.1.9):

  ```
  Float32 run Newton: retcode=InternalLinearSolveFailed residuals=Float32[] iterations=Int64[] converged=Bool[]
  Float32 run Picard: retcode=Unstable residuals=Float32[] iterations=Int64[] converged=Bool[]
  ```

  The `Float64` runs are not measured. Whether a Newton step with an LU solve, or a Picard
  iteration, can converge on the slab's rank-deficient Jacobian (K52) is open.
- kind: not verified
- found: 2026-12-14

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

### K180 · `solve_output_layer!` allocates on every call, mostly inside `ldiv!` and partly inside `qr!`.

- location: `src/initial_guess/trained_hidden_layer.jl` `ldiv!(f.weights, F, f.rhs)`
- evidence: the solve writes into the preallocated `f.qr_features` and `f.weights`, but
  `ldiv!(Y, ::Factorization, B)` (`LinearAlgebra/src/factorization.jl:167`, Julia 1.13.5) copies
  `B` and allocates further workspace for a tall `B`, and `qr!(f.qr_features, ColumnNorm())`
  allocates the pivoting workspace. Warm `@allocated` in a cold process under
  `--check-bounds=auto`, Julia 1.13.5, on the `TrainedHiddenLayer` fit of `Wave` with `N = 256`
  sample points and `D = 1`:

  | element type | `S` | `solve_output_layer!` | `qr!` alone | `ldiv!` alone |
  |:--|--:|--:|--:|--:|
  | `Float64` | 8 | 54,480 B | 2,912 B | 51,568 B |
  | `Float64` | 20 | 58,464 B | 6,688 B | 51,776 B |
  | `Float32` | 8 | 23,376 B | 1,536 B | 21,840 B |
  | `Float32` | 20 | 50,400 B | 3,536 B | 46,864 B |

  LAPACK `geqp3!`, `ormqr!` and `trsm!` calls on buffers that `TrainedFit` holds would remove both.
- kind: defect
- found: 2026-12-17, the critic; a limit of the `qr!(buf, ColumnNorm())` form in the `TrainedHiddenLayer` preallocated QR scratch requirement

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

### K188 · The step of a `MethodOfLines` evaluates the residual at its guess twice, once for `r₀` and once for the round-off bound `β`.

- location: `src/core/method_of_lines.jl` `β = step_bound(x, sol, params, int)`
- evidence: `integrate_step!` for a `MethodOfLines` calls `guess_residual(x, sol, params, int)`
  and then `step_bound(x, sol, params, int)` on the same `x`. The slab and box steps take both
  values from one `RunningError{T}` evaluation through `step_residual_and_bound`
  (`src/core/slab_integrator.jl` `function step_residual_and_bound(`), which accepts the same
  arguments.
- kind: defect
- found: #148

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
