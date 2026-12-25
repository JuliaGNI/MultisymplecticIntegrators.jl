# Release Notes

All notable changes to MultisymplecticIntegrators.jl.

This package is pre-1.0, so *every* minor release is potentially breaking in the sense of
[SemVer](https://semver.org) for `0.x` versions. The sections below name what actually
changed, so that a compat-only bump can be told apart from a rename or a change in results.

This file was started on 2026-08-31, and its entries begin there. Nothing has been released
yet — there are no tags, and `Project.toml` stands at `0.1.0` — so the development history that
predates this file is in `git log` alone. It is named as a gap rather than reconstructed,
because a changelog assembled after the fact loses exactly the reasoning that makes it worth
keeping.

## [Unreleased] — targeting 0.1.0

### Breaking Changes

- **A step that does not converge warns in the runs of `VariationalFTTAnsatz`, `ZoomComposedAnsatz`,
  `RationalChebyshevKvHAnsatz`, `LowVariationalCoupling` and the generating-function couplings, and
  throws with `on_failure = :error`.** These runs went on in silence, and their one `converged` did
  not name the step. The eight `integrate` methods, of which the Low coupling has three and the
  generating-function couplings have two, take the keyword `on_failure` of the slab integrator:
  `:warn`, the default, gives one warning per step that does not converge, `:error` throws an
  `ErrorException` with the same text at the first such step, and any other value throws an
  `ArgumentError` before the first step. The text names the step and gives the residual and its
  round-off bound (V-FTT and zoom), the residual (KvH), the iteration count (Low), or the field
  residual, the iteration count and the status of the field solve and the number of particle solves
  that miss their stop (generating functions). The rule by which a step converges, the results and
  the type of `converged` are as before. The methods that refuse a coupling which a Low ansatz or
  `GeneratingFunctionVlasovAnsatz` does not take accept the keyword too, and throw their
  `ArgumentError` in place of a `MethodError`. `on_failure = missing` throws the `ArgumentError` in
  the slab integrator as well, where it threw a `TypeError`. `KNOWN_ISSUES.md` loses K226.

- **`TensorBSplineAnsatz` now defaults its interior time quadrature to `n_t = p` Gauss–Legendre
  nodes per time cell (`degree[1]`), making one-cell B-spline slabs unconditionally stable on the
  wave equation at degrees 1 and 2 across all three couplings, and closing K62.** Previously the
  default used `p + 1` time nodes per cell, which gave Newmark `β = 1/6, γ = 1/2` at degree 1 and a
  `c·h/Δx ≤ 1` stability bound. `quadrature(ansatz)` retains `max(n_t, degree[1] + 1)` time nodes
  per cell so `SimpleSplines.l2_projection`, `FitTo(..., Projection())`, and the side-face
  multipliers of `WeakInitialAndBoundaryConditions` stay full-rank, while `HardConstraintLifting`
  tabulates side data at the interior time nodes. Callers who need legacy full-rank interior parity
  (such as degree-1 FEM / Newmark `β = 1/6`) can pass `n = (p + 1, p + 1)` explicitly. Invalid `n`
  inputs (`Bool`, non-integers, wrong-length tuples, values `< 1`, and integers outside `Int`) now
  throw `ArgumentError` naming `n` before quadrature construction. `CoMovingSplineAnsatz` and
  `WarpedSplineAnsatz` keep their `p + 1` defaults. `KNOWN_ISSUES.md` loses K62.

- **`FixedBoundaryNetwork` is rebuilt on a fixed orthonormal spatial basis, and its keywords
  change: `FixedBoundaryNetwork(; xspan, nfeatures = 8, features = :silu, x_boundary = Dirichlet(),
  St = 2, activation = :silu, mu_anchor = 1e-4, ncells = 32, n = 4, seed = 1234, rtol = nothing,
  D = 1)`.** `Sx`, `bubble_form`, `mode` and `nq` are gone, and `fixed_boundary_f_reltol` is no
  longer exported or defined. The field of a time level is the lift of the side data plus a
  combination of the basis that `SpatialELMAnsatz` builds; on each slab the coefficients run from
  the previous level to the solved one with a bubble of a two-term Legendre prefix and `St`
  nonlinear units in time, whose hidden parameters an anchor of weight
  `μ = mu_anchor · max(1, m₀)` holds near their seeds; `mu_anchor` must be finite and positive in
  the network's element type, and `0` raises an `ArgumentError`, because without the anchor the
  hidden parameters keep a gauge freedom and the steps of a `Wave` run end `MaxIters` in
  `Float64`. The step solves the discrete Euler–Lagrange equations of that anchored action and hands on the discrete momentum. The tests
  bound the drift of the discrete energy of `(q, p)` on `Wave` by `1e-7` in `Float64`, and the
  drift of the discrete charge of the periodic vector wave by `1e-11`. `x_boundary = Periodic()`
  takes periodic problems, and the network takes `Float32` or `Float64` from `xspan`. The default
  solver is a GeometricSolvers `Fallback` of a Newton step on the LU with a line search, the same
  with a dogleg, and the truncated SVD with Levenberg–Marquardt damping, at `f_reltol = 0`,
  `f_abstol = 8 eps(T)` and 75 iterations per fallback method (up to 225 iterations across the
  three methods). The first datum is the projection of the initial data
  on the basis, so `src/core/levenberg_marquardt.jl` and its least-squares fit go, and
  `scripts/fb8_floor.jl` with them. The registry's
  fixed-boundary rows and run name the network's width and run at its default solver; the
  `BigFloat` plateau entry goes. `KNOWN_ISSUES.md` loses K52, K53, K91, K125, K126 and K201, whose
  code or tests are gone; K104 no longer names the fixed-boundary slab, because the network
  refuses a `BigFloat` `xspan` when it is built.

- **The symbolic ansatz with weak multipliers is removed: `SymbolicAnsatz` is no longer exported
  or defined.** Its slab Jacobian is rank deficient at a zero-amplitude start, and its registry
  entry's first `Float64` step does not converge on the default solver, as K99 and K109 recorded.
  Its replacement is a `NestedSymbolicAnsatz` under `MethodOfLines` or `TangentBubbleMethod`,
  which takes no multiplier and imposes none of the problem's side data: its default
  `x_boundary = Free()` imposes no boundary condition, `Periodic()` makes the field periodic and
  imposes no prescribed side value, and `Dirichlet()` makes it vanish at both ends. Under
  `Dirichlet()` the cache samples the side data of `u` at the step times only, and throws an
  `ArgumentError` where they exceed `√eps(T)` times the larger of 1 and the largest initial value
  of `|u|`; side data that vanish at every step time but not between them, or that stay below
  that tolerance, pass the check, so it does not detect all incompatible side data. A run with
  prescribed nonzero side values of `u`, periodic or not, takes a
  `TensorBSplineAnsatz(…; x_boundary = Free())` under `WeakInitialAndBoundaryConditions()`, which
  imposes the problem's side data weakly. Its slab
  `SymbolicSlab`, its default solver and its cut `√eps(T)` go with it, together with the
  multiplier block's `lambda_bottom`, `multiplier_space_basis` and `multiplier_values!`, which only
  the symbolic ansatz read; a weak multiplier coupling now takes a `TensorBSplineAnsatz` alone. The
  manual's page *The symbolic family*, the scripts `symbolic_model.jl` and
  `symbolic_matrix_model.jl` (the registry families `:symbolic` and `:symbolic_matrix`), the
  `sym-*` cases of `tolerance_floors.jl` and `roundoff_bound.jl`, the symbolic row of the table of
  `default_options`, and `Symbolics` in the docs environment go too; the package keeps `Symbolics`
  and `SymbolicNeuralNetworks`. Six tests move to kept fixtures: the cut of a caller's
  `GeometricSolvers.Newton` (`A4c`) and the caller's other fields now run on a co-moving spline
  slab in `test/integration/geometric_solvers.jl`, whose family's cut is `√eps(T)`; the step at `SINGULAR` in
  `test/integration/step_outcome.jl` runs on a `CoMovingSplineAnsatz` slab from the zero field,
  whose shift column of the Jacobian is exactly zero; the refusal of `HardConstraintLifting` is
  tested on a `CoMovingSplineAnsatz`; the registry check of a run-only family reads `:spline`; and
  the run of `scripts/run_family.jl` that archives a family's default entry, in
  `test/integration/benchmark.jl`, runs `:spline`. `KNOWN_ISSUES.md` loses K99 and K109, and K83
  and K104 lose their symbolic clauses; K104 now names the co-moving and the warped spline slab,
  whose default solver throws the same `MethodError` at `BigFloat`.

- **The live branch of `FixedBoundaryNetwork` and the package's own Levenberg–Marquardt solver
  are removed: `BubbleGreedy`, `Predictor`, `bubble_atoms` and `LevenbergMarquardt` are no longer
  exported or defined.** A fixed-boundary network takes the `Continuation()` guess alone, and
  `GeometricIntegrator` refuses `FitTo` of any target on it with
  `ArgumentError: a FixedBoundaryNetwork takes the Continuation() guess alone, got FitTo`. The
  greedy bubble fit, the Störmer–Verlet predictor and the projected variant
  (`variable_projection = true`) go with them, together with the fit's workspace
  `FixedBoundaryFit` and the network's `top_sample`. A caller who wants a Levenberg–Marquardt
  step names `GeometricSolvers.Newton(; globalization = GeometricSolvers.LevenbergMarquardt(T))`;
  the rebuilt network above replaces the fit of a run's first datum. The dead code
  that K184 recorded goes too: the held-parameter test of the direct linear solve and the leading
  entries of the lifting's scratch. `KNOWN_ISSUES.md` loses K50, K94, K95, K184 and K190, which were
  about the removed code, and K96, which no longer held before this change: under GeometricSolvers
  0.1.10, the `[compat]` floor, `least_squares!` infers its return type, and the rebuilt network
  above removes the function. K51 and K84 lose their references to the removed names.

- **The multiplier network and its families are removed: `NetworkAnsatz`, `trace_basis`,
  `OrthogonalGreedy`, `TrainedHiddenLayer` and `PINNTraining` are no longer exported or defined.**
  The method declined each of these families, as K38, K39, K44 and K47 recorded. The ELM family
  (a `:last_layer` network fitted by `TrainedHiddenLayer`), the TrialNN family
  (`HardConstraintLifting` on a network) and the network under the multiplier couplings go with
  it, together with `NetworkSlab`, `NetworkFit`, `greedy_atoms` and `fit_network!`, the manual's
  pages *The multiplier network*, *The ELM family* and *The TrialNN family*, the scripts
  `elm_model.jl`, `elm_matrix_model.jl`, `network_matrix_model.jl`,
  `network_regularisation_model.jl`, `trialnn_model.jl`, `trialnn_matrix_model.jl`,
  `trained_hidden_layer_records.jl` and `kernel_build_order.jl`, and the `initialguess` test group.
  `FixedBoundaryNetwork` stays, and `HardConstraintLifting` takes a `TensorBSplineAnsatz` alone;
  its refusal of another ansatz names that type only. The three testsets of
  `test/integration/step_outcome.jl` that ran on a network now run on a `CoMovingSplineAnsatz`
  slab: as a method outside the round-off families, as a family without a round-off bound, and
  from the zero field for a step at `SINGULAR`.
  `KNOWN_ISSUES.md` loses K38, K39, K43, K44, K47, K58, K59, K64, K72, K78, K100, K106, K107 and
  K180, which were about the removed code alone, and K83, K91, K101 and K104 lose their network
  clauses. The retirement leaves a little dead code, which `KNOWN_ISSUES.md` records as K184: the
  held-parameter test of the direct linear solve, which no ansatz overrides any more, and the
  leading entries of the lifting's scratch, which no method reads.
  What replaces each removed name, or that nothing does:
  - `NetworkAnsatz` and its slab `NetworkSlab` have no replacement as an ansatz under the multiplier
    couplings. `FixedBoundaryNetwork` stays, and is a different method: a spatial network per time
    level that carries its side data in the field and has no multiplier. `SpatialELMAnsatz` stays
    as the ansatz of fixed features (the entry on it below, and `docs/src/spatial_elm.md`).
  - `trace_basis` has no replacement: it returned the `TensorBSplineAnsatz` inside a network, and a
    `TensorBSplineAnsatz` is built directly.
  - `OrthogonalGreedy` and its internals `NetworkFit`, `greedy_atoms` and `fit_network!` have no
    replacement. `Projection` is the only `SlabFitMethod` that remains (`BubbleGreedy` is removed
    above); `FixedBoundaryNetwork` takes `Continuation()` alone and refuses `FitTo` (including
    `Projection()`).
  - `TrainedHiddenLayer` has no replacement. `SpatialELMAnsatz` expands the field in a fixed
    spatial basis of features that it builds once, when it is constructed, and trains nothing.
  - `PINNTraining` has no replacement.
  The legacy names of the migration table below follow: `NN_PDE_Integrator`,
  `NN_PDE_Integrator_Symbolic`, `OGA2D`, `LSGD` and `PINN` have no replacement, `ELM_PDE_int` is
  `SpatialELMAnsatz`, and `TrialNN_PDE_int` is `HardConstraintLifting` on a `TensorBSplineAnsatz`.

- **`SineGordon.density` builds `L = ½(c v² − w²) − (1 − cos u)`, so the vacuum `u = v = w = 0`
  has zero energy.** It built `½(c v² − w²) + 1 + cos u`, whose vacuum has the energy density
  `−2`, so that a relative energy error divided the drift by an energy offset of `−2` per unit
  length. The Euler–Lagrange equation, the exact kink, its defaults and every trajectory are
  unchanged; the energy of a sine-Gordon run rises by `2` per unit length, and its relative energy
  error changes by the ratio of the two first energies. The co-moving spline testset's bound on that
  error becomes `1e-3 · |E₀_old / E₀_new|`, about `1.03e-2`, which keeps its absolute drift: its
  error rises from `6.73e-4` to `6.92e-3` with the same run. The periodic testset of
  `test/problems/space_dependent_and_periodic.jl` keeps its bound `2e-3`.

- **The package runs on SimpleSplines 0.9.** The bound is `SimpleSplines = "0.9"`, in
  `Project.toml` and in `scripts/Project.toml`; 0.4, 0.5 and 0.6 are no longer accepted. The bound
  supersedes the `"0.4, 0.5, 0.6"` of the entries *Compat only: the bounds admit the latest
  releases of the dependencies* and *`SimpleSplines` 0.4 is the floor, from 0.3.5, and the known
  issue K114 is closed*, and of the scripts bound in the entry *The package runs on
  GeometricIntegratorsBase 0.8, and SimpleSolvers is no longer a dependency*. The `GeometricBase`
  floor rises from `"0.15.5"` to `"0.15.7"` in both, because SimpleSplines 0.9 requires 0.15.7,
  and the floors 0.15.5 and 0.9.0 do not resolve together. The breaking changes of SimpleSplines
  0.7, 0.8 and 0.9 change nothing the package, its tests, its docs or its scripts name or call:
  it names neither `CirculantMass` nor `SpectralOperator`, takes no derivative basis or lazy `b'`,
  calls no `grid`, and asks a 1D basis for `nbasis` and never for its `length`, `size` or `axes`.
  The periodic mass solve changed inside SimpleSplines: the quadrature of a periodic
  `TensorBSplineAnsatz` on a uniform mesh holds a `CirculantMass`, which 0.7 rebuilt on a
  `SpectralOperator`, and every `FitTo` projection and every L² projection of such an ansatz solves
  through it, and gives the same coefficients. `nbasis` is now GeometricBase's generic function,
  which SimpleSplines 0.9 extends; the package imports it and adds no method. No source changes,
  and results do not change.

- **The package runs on GeometricIntegratorsBase 0.8, and SimpleSolvers is no longer a
  dependency.** The bounds are `GeometricIntegratorsBase = "0.8"`, `GeometricSolutions = "0.7.4"`,
  `GeometricEquations = "0.21.9"` and `GeometricSolvers = "0.1.10"`, because `init` of
  GeometricSolvers 0.1.5 and 0.1.6 throws an `UndefVarError` in its dual-type walk over the cache
  field `Union{Nothing, GeometricSolvers.LinearSolver}` when the integrator of a `SpaceTimeGalerkin`
  is built; `SimpleSolvers` leaves `Project.toml`, `test/Project.toml` and `docs/Project.toml`. The
  floor also holds GeometricSolvers 0.1.7's fix of the dual-type walk on `ForwardDiff.Dual` leaves
  in the FFT plan of a periodic basis on a uniform mesh, so the Newton solve of such a slab runs on
  Julia 1.14 and later, the `PERIODIC_NEWTON_BROKEN` gate and its `@test_broken` branches of the
  tests are gone, and K110 is removed from `KNOWN_ISSUES.md`. It holds 0.1.10's public
  `GeometricSolvers.linear_solver_type`, which types the direct solver of a slab cache (the entry
  on the concrete `SpaceTimeGalerkinCache.linear_solver`).
  What a caller sees:
  - A solver is a GeometricSolvers method or the package's `LevenbergMarquardt`, which is now a
    `GeometricSolvers.NonlinearMethod` (it was a SimpleSolvers `NonlinearSolverMethod`). Its
    integrator holds a `GeometricSolvers.NonlinearSolver` of `lm_method`; the
    `LevenbergMarquardtSolver`, its state and its status are gone, and so are the internal
    `lm_solve!` and `lm_setup`. A negative or NaN `f_abstol` or `f_reltol` reaches
    `LevenbergMarquardt` unchanged and is refused with an `ArgumentError`, `f_abstol` by
    GeometricIntegratorsBase and `f_reltol` by GeometricSolvers, as for every GeometricSolvers
    method; it was set to zero.
  - A SimpleSolvers option, such as `linesearch`, `jacobian`, `regularization_factor` or
    `verbosity`, raises GeometricIntegratorsBase's `ArgumentError`, "<key> is a SimpleSolvers
    option, removed in GeometricIntegratorsBase 0.8", which names the replacement. A solve's
    regularisation is `GeometricSolvers.Newton(; regularization = λ)`.
  - Each step returns the `GeometricSolvers.SolverStatus` of `solve_step!`, and `integrate` runs
    GeometricIntegratorsBase's `init` and `solve!` with a callback that stores the trace and applies
    the package's convergence rule. The value of `integrate` keeps its form,
    `(; solution, traces, stats)`; `solution.retcode` and `solution.stats` are now the run's
    `ReturnCode` and `IntegrationStats`, beside the package's own `stats`. A time span that holds
    no complete step, such as `timespan = (0.0, 0.01)` with `timestep = 0.1`, starts no run, because
    `init` refuses the empty range; `integrate` returns the initial solution as before, with
    `ReturnCode.Default`, zero `IntegrationStats`, and empty `traces` and `stats`.
  - A step whose status is `NONFINITE` or `SINGULAR` ends the run before it is copied, under
    `on_failure = :warn` as under `:error`. Under `:error`, a step that GeometricSolvers ends at
    `MAXITERS`, `STALLED` or `LINESEARCH_FAILED` ends the run with GeometricIntegratorsBase's
    `ErrorException`, "Nonlinear solver failed at timestep n=…", before the package's rule. The
    warnings are GeometricIntegratorsBase's, "GeometricSolvers returned <code> at timestep n=…
    (failure k of this run)", and a step that the rule rejects still warns a second time (K97).
  - The solver options of a `SpaceTimeMethod` are the package's own `default_options`, with `T`
    the element type of the problem: GeometricIntegratorsBase's `min_iterations = 1`,
    `f_abstol = 8 eps(T)` and `f_reltol = 0`, and `f_reltol = √eps(T)` for a method without a
    round-off bound. At these tolerances alone every step of the sine-Gordon slab (residual about
    `1.5e-14` in `Float64`) and of the box scheme would be recorded as not converged under the
    package's rule, because a step ends at the round-off of its residual, above `8 eps(T)`, and
    that round-off scales with the state and with the mesh. So the slab of a tensor B-spline
    ansatz, its direct linear solve, the slab of a fixed-boundary network, and the box scheme
    converge at the round-off bound of their residual: the rule is
    `residual ≤ f_abstol + f_reltol · r₀ + β`, and the solve of the step raises its `f_abstol` by
    `β`.
    `β = eps(T) ‖m‖₂` is computed at each step from one evaluation of the residual at its guess in
    `RunningError` arithmetic, a running error analysis whose entry `m_i` sums the moduli of the
    intermediate results that form the residual's component `i`; it is derived from the rounding
    of each operation and fitted to no measurement. Its elementary functions take the rules of
    DiffRules, now a direct dependency, by which ForwardDiff forms the Jacobian of a step, so it
    covers the functions of `Base` that a residual may call; the manual documents it on the page
    *The round-off bound*. On the cases of `scripts/tolerance_floors.jl`,
    on the tensor B-spline slab under `WeakInitialAndBoundaryConditions`, on `Wave` with its data
    multiplied by `s` from `1` to `1e4` and on the box scheme from `xstep = 0.05` to `0.0025`,
    every step converges in `Float64` and `Float32`, with the same error of the field at the last
    step as the rule `f_abstol = 8 eps(T)`, `f_reltol = √eps(T)` (the `Float32` fixed-boundary
    steps reach a smaller error). The largest floor lies at `0.12` / `0.11` of its bound (box
    scheme, `Float64` / `Float32`; `scripts/roundoff_bound.jl`), and at `0.17` on the `Float32`
    fixed-boundary network. The extra residual evaluation
    costs 6.8–7.5 % of a warm `Wave` run of a tensor B-spline slab at `ncells = (2, 20)`,
    2.1–2.6 % at `(2, 80)` and 0.021–0.022 % of a box-scheme run at `xstep = 0.0025`, in `Float64`
    with BLAS on one thread, over two runs at a load average near 9; a third run at a load average
    of 28 gives 2.2 %, 2.0 % and 0.021 %, so the ratio moves with the load. The evaluation runs in
    two vectors of the integrator's cache, `roundoff_x` and `roundoff_b` of
    `SpaceTimeGalerkinCache` (and of the box scheme's cache), which take their length at the first
    evaluation, so the bound allocates nothing after it on a slab, and `has_roundoff_bound`
    allocates nothing either; on the box scheme the residual evaluation allocates as K61 says. A
    tolerance
    that is a fixed multiple of `eps(T)` failed on scaled data from `s = 26` and on the box scheme
    at `xstep = 0.0025`, and lay less than ten times above the floor of the weak couplings; K124,
    K127 and K128 are removed from `KNOWN_ISSUES.md`. `solve_stats` and the `stats` of
    `integrate` carry the bound of each step as `bounds`. `running_bound(residual!, b, z, x, p = 2)`
    gives the bound of any residual closure, in the 2-norm or the max norm (`p = Inf`);
    `roundoff_bound` calls it with the norm of the solver's residual test (the max norm under
    `GeometricSolvers.MaxNorm`), and `bounded_options(options, bound)`, factored out of
    `solve_bounded!`, raises the `f_abstol` of a solve by a bound. The Koopman–van Hove step, the
    variational functional tensor train step and the method of lines adopt it, which closes the
    known issues K141, K132 and K149 and records the measured tolerances of
    `test/ansatz/nested_symbolic.jl` that remain as K150; the residual checks of the step equation there
    now derive from the step's bound, and the `max_iterations = 1` test runs on the Airy layer,
    because the steps of the kink now converge in one iteration. The fixed-boundary network keeps
    the options of its family, with 300 iterations: at `Float64` `f_abstol = 0` and its measured
    `f_reltol = 1e-8`, where its floor, which the cut of its truncated SVD sets, lies far above
    the bound; and at `Float32` `f_abstol = 0` and `f_reltol = 0`, so that a step converges at its
    bound, in place of the measured `f_reltol = 3e-2`, which stopped each step after one iteration
    far above its floor; `fixed_boundary_f_reltol(Float32)` stays `3.0f-2`. The `Float32` default
    sets `min_iterations = 1` too, so that a step whose first residual already lies below a
    caller's `f_abstol`, as with data of small amplitude, takes one iteration and does not end at
    its guess recorded as converged; the minimum holds under a positive
    `max_iterations` only, so that a cap of zero (and a negative cap with `LevenbergMarquardt`)
    still builds a solve that takes no step, as at `Float64`, and does not fail at construction with
    "max_iterations = 0 is below min_iterations = 1"; a `min_iterations` that the caller names is
    kept as given. At `Float64` the family keeps GeometricSolvers' `min_iterations = 0`. The bound
    belongs to the default tolerances: a caller who names an `f_abstol` or an `f_reltol` of another
    value than its default is solved and judged by the tolerances alone, without the bound. A
    tolerance that the caller does not name keeps its new default, so a caller who names only
    `f_reltol` solves beside `f_abstol = 8 eps(T)` where the family solved beside its `c eps(T)`
    before (the fixed-boundary network's default is `f_abstol = 0`). Zero tolerances end in
    `MAXITERS`, except on the `Float32` fixed-boundary network, whose defaults they are. A caller
    who names the default values gets the defaults, bound included (`roundoff_bounded`).
    The bound evaluates the step equation in `RunningError` arithmetic, which has no method for
    `mod`, `rem`, `mod2pi`, `rem2pi`, `ldexp`, the rounding functions or the functions of other
    modules except `erf`; at its default tolerances `MethodOfLines` throws a `MethodError` on a
    chain that calls one of them, where it ran such a chain before, and a tolerance that the caller
    names turns the bound off and restores the run (K151, and the `MethodOfLines` docstring).
  - `integrate_steps!`, `DirectLinearSolve` and the package's `initsolver` of a SimpleSolvers
    method are gone; `solver(integrator).options` replaces `config(solver(integrator))`. K63, K92
    and K93, which only a caller's SimpleSolvers `Newton` reached, are removed from
    `KNOWN_ISSUES.md`, and so is K98: the status of `solve_step!` infers the concrete
    `GeometricSolvers.SolverStatus{T}` on the slab and the box scheme, where the extension of
    GeometricIntegratorsBase 0.7 gave the abstract `SolverStatus`.
  - The tests that ran a SimpleSolvers method are removed with it. The test helpers `converging(T)`
    and `converging_reltol(T)` are removed too: the call sites that passed them no longer name
    `f_reltol = sqrt(eps(T))` and run at the default options of their method. Test R3 of
    `test/ansatz/tensor_bspline.jl` pins the defaults of the direct linear solve and of the
    nonlinear slab, and a testset of `test/integration/step_outcome.jl` pins the default of each
    family in `Float64` and `Float32`. A test that passes its own options keeps them.
  - `scripts/Project.toml` loses SimpleSolvers too, and bounds GeometricIntegratorsBase by `"0.8"`
    and GeometricSolutions by `"0.7.4"`. Its `ForwardDiff` bound is the package's, `"1.4"`, not
    `"0.10, 1"`. Its `SimpleSplines` bound is the package's, `"0.4, 0.5, 0.6"`,
    not the `"0.3.5, 0.4, 0.5"` it repeated: 0.3.5 lacks `evaluate!`, which the package needs, and
    the scripts environment includes the package by path, so the package's bound already decided
    the resolution. It lists GeometricSolvers as a dependency, bounded by
    `"0.1.7"`, and `scripts/experiments.jl` imports it
    directly, not through the `MultisymplecticIntegrators` module, so it does not depend on what
    that module exposes. `scripts/fb8_floor.jl` solves with FB8's solver, as test FB8 does:
    `GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization())`, the full Newton
    step, the minimum-norm step of the SVD at the family's cut, with no DogLeg globalisation.
    Neither it nor the fixed-boundary run of `scripts/experiments.jl` passes `verbosity`. The
    benchmark driver's `drive_steps` reads the status of each step: a step whose solve returns
    `NONFINITE` or `SINGULAR` ends the row as a step that throws does, archived `:failed` with
    `"exception" = "SolverStatus"` and the status in `"message"`.

- **The package is rebuilt on the current GeometricBase stack, and every integrator family is back
  under a new name.** A method is a `SpaceTimeGalerkin` of an ansatz, a coupling and an initial
  guess, beside the `BoxScheme` baseline; the abstract types are `SpaceTimeAnsatz`, `SlabCoupling`
  and `SlabInitialGuess`. The old names map to the new ones, one line per old name:
  - `LPDESystem` → `LagrangianDensity`
  - `LPDEProblem` → `LagrangianPDEProblem`
  - `PDEIntegrator` → GeometricIntegratorsBase's `GeometricIntegrator`
  - `Galerkin_Bspline_Integrator` → `SpaceTimeGalerkin(TensorBSplineAnsatz(…; x_boundary = Free()),
    WeakInitialAndBoundaryConditions())`
  - `Galerkin_Dirichlet_Bspline_Integrator` → `SpaceTimeGalerkin(TensorBSplineAnsatz(…;
    x_boundary = Dirichlet()), WeakInitialCondition())`
  - `Galerkin_Full_Restriction_Bspline_Integrator` → `SpaceTimeGalerkin(TensorBSplineAnsatz(…),
    CoefficientRestriction())`
  - `SpaceTime_Spline_Wave_Integrator` → `SpaceTimeGalerkin(TensorBSplineAnsatz(…),
    CoefficientRestriction(); linear_solver = true)` on a linear density
  - `FEM_Multisymplectic_Integrator` → `SpaceTimeGalerkin(TensorBSplineAnsatz(degree = 1, …),
    CoefficientRestriction())`
  - `NN_PDE_Integrator` → removed with the multiplier network; nothing replaces it
  - `NN_PDE_Integrator_Symbolic` → removed with the multiplier network; nothing replaces it
  - `Sindy_PDE_Integrator` → removed with the symbolic ansatz; a `NestedSymbolicAnsatz` under
    `MethodOfLines` or `TangentBubbleMethod` replaces it where the side data of `u` vanish, or
    where the condition is periodic and prescribes no side value, and
    `SpaceTimeGalerkin(TensorBSplineAnsatz(…; x_boundary = Free()),
    WeakInitialAndBoundaryConditions())` where the side values of `u` are prescribed and nonzero
  - `ELM_PDE_int` → `SpatialELMAnsatz`, which expands the field in a fixed spatial basis of
    features, under `CoefficientRestriction`; the ELM on the multiplier network is removed
  - `TrialNN_PDE_int` → `SpaceTimeGalerkin(TensorBSplineAnsatz(…; x_boundary = Dirichlet()),
    HardConstraintLifting())`; the trial solution on a network is removed
  - `OGA2D` → removed with the multiplier network; nothing replaces it
  - `LSGD` → removed with the multiplier network; nothing replaces it
  - `PINN` → removed with the TrialNN family; nothing replaces it
  - `RT` → the time entry of the `n` keyword of `TensorBSplineAnsatz` (Gauss nodes per cell);
    `FixedBoundaryNetwork` takes `max(6, 2 St + 2)` nodes in time and has no keyword for it
  - `RX` → the space entry of `n`, and the `n` keyword of `FixedBoundaryNetwork`
  - `λ₀_x_coes`, `λ₁_x_coes`, `μ₀_t_coes`, `μ₁_t_coes` → the `initial_multiplier`,
    `top_multiplier` and `boundary_multiplier` fields of a weak coupling's block
  - the `λ` and `μ` multipliers → `initial_multiplier` and `top_multiplier` for `λ`, and
    `boundary_multiplier` for `μ`
  - `show_status` → removed (`solution_error`, `energy_error`)
- **`SpaceTimeQuadrature` and `boundary_points` are removed, with their test.** Nothing in the
  package used them: the slab integrates on the tensor-product rule of `SimpleSplines` that the
  ansatz owns. The package no longer exports `nodes`, `weights` and `nnodes`, whose only methods of
  its own were those on `SpaceTimeQuadrature`.
- **`julia = "1.12"` is the floor**, and every dependency has a `[compat]` entry.
  The floor stays at 1.12, because every `SimpleSplines` release from 0.3.3 on requires Julia 1.12,
  and CI's `min` job resolves this bound. The dependency
  list drops `AbstractNeuralNetworks`, `BSplineKit`, `CompactBasisFunctions`, `ForwardDiff`,
  `GeometricMachineLearning`, `IterTools`, `Parameters`, `Plots`, `QuadratureRules`,
  `StaticArrays`, `SymbolicNeuralNetworks`, `Zygote`, `Random` and `Statistics`; of these,
  `AbstractNeuralNetworks`, `SymbolicNeuralNetworks` and `Random` return, with
  `NeuralNetworkParameters`, for the chains of `NestedSymbolicAnsatz` and `MethodOfLines`, the
  features of `SpatialELMAnsatz` and the generator of its seeded draw. The package
  carries no `Plots` dependency: the plotting layer of the entry below arrives as the weak
  dependency `[weakdeps] Makie` with `[extensions] MultisymplecticIntegratorsPlots = "Makie"`. Every
  `[compat]` entry is a patch-level floor
  (`GeometricBase = "0.15.5"`, `GeometricEquations = "0.21.8"`, `GeometricIntegratorsBase = "0.7.2"`,
  `GeometricSolutions = "0.7.2"`, `SimpleSplines = "0.3.4"`,
  `SimpleSolvers = "0.14.1"`, `Symbolics = "7.18.1"`), except `LinearAlgebra = "1"` and `SparseArrays = "1"`,
  which name the major. `SimpleSplines` requires `DomainSets = "0.8"`, which `Symbolics` accepts only from `7.18.1`,
  so the `Symbolics` floor is that patch rather than the major.
- **The package is renamed `MultiSymplectic` → `MultisymplecticIntegrators`.** The repository moved
  from `ZeyuanLee/MultiSymplectic.jl` to `JuliaGNI/MultisymplecticIntegrators.jl`, and the package
  name, the module and `src/MultisymplecticIntegrators.jl` follow it. The UUID is unchanged, as the
  package was never registered. Replace `using MultiSymplectic` and every `MultiSymplectic.` prefix.
  The documentation now deploys to `JuliaGNI.github.io/MultisymplecticIntegrators.jl`.
- **`tests/` renamed to `test/`.** Neither `Pkg.test()` nor `julia-actions/julia-runtest` looks at
  `tests/`, so the ten scripts there were unreachable by any standard tool. Anything referring to
  the old path by name needs updating.
- **`test/Manifest.toml` untracked.** The root one was already removed; this one survived the
  `tests/` → `test/` rename while `.gitignore` claimed to ignore it. The test environment now
  resolves from `test/Project.toml`, so anyone relying on the pinned versions it recorded will get
  a fresh resolve instead.
- **`test/Project.toml` carries no `[compat]` bound for a dependency of the root `Project.toml`.**
  The entries `BenchmarkTools`, `GeometricIntegratorsBase`, `Plots` and `Revise` are removed, and
  its `[compat]` table holds bounds only for the test-only dependencies `Aqua`, `CairoMakie`,
  `ExplicitImports`, `JET`, `JLD2` and `ParallelTestRunner`, none of which the root depends on.
  The test environment contains the package, so the resolver applies the root's bounds to every
  shared dependency; a test bound could only narrow them, and tests that run on narrower bounds
  than the package claims do not test what the package admits. This is the tree-wide rule of the
  test-suite unification.
- **Code that nothing reached is deleted; it stays reachable at `294f023`.** The four files that
  no `include` loaded go: `src/integrator/NN_PDE_LSGD_int.jl`, an older copy of
  `NN_PDE_int.jl`; `src/utils/PINN_for_init.jl`, a prototype script;
  `src/utils/Lagrangian_PDE_solution.jl` and `src/utils/solvers.jl`. So do the functions that
  nothing called: `box_init_plain`, `lagrangianPDE_derivatives`, the dense
  `spline2D_coeff_derivatives` with its `_time` and `_space` variants, `spacestep`,
  `generate_symbolic_u_trial`, the 4-argument `residual!` of `TrialNN_PDE_int`, and the
  `residual!` and `update!` of `FEM_Multisymplectic_Integrator`, which overrides
  `integrate_step!`. `TrialOGA2D` is gone, and so is the export of `GeometricPDESolution`, which no
  file defined (#3); Aqua's undefined-exports check, `broken` until now, passes and is no longer
  marked.
- **`show_status` is removed.** No integrator in `src/` takes the keyword or stores the field any
  more. The reports it switched on, errors against the exact solution printed during a step, are
  deleted, together with every unconditional `@show`, `println` and `@info`, every `@infiltrate` and
  the commented-out code in `src/`. With them goes the read of an undefined `tn` in `components!` of
  `NN_PDE_Integrator_Symbolic` and `ELM_PDE_int` under `show_status = true`. The `atom repeated`
  warning of the OGA2D initial guess in `TrialNN_PDE_int` is gone with that initial guess (the
  entry *The multiplier network and its families are removed*). The only live use of
  the keyword left in `scripts/` is in `scripts/reference_values.jl`,
  which records the integrators at `294f023` and runs only against that commit.
- **A density that couples the components of the field receives `NTuple`s, not `AbstractVector`
  views.** A custom density with its own `derivatives` method, such as `VectorWave.VectorDensity`,
  gets `u`, `v` and `w` as `NTuple{D}`s from the slab through `density_derivatives!`, and from its
  couplings through `momentum_load!` and `flux_load!`, which call `point_derivatives`; the slab
  previously passed it `AbstractVector` views. `energy_error` still passes `Vector`s for `D > 1` and
  scalars for `D = 1`. A `derivatives` method restricted to `AbstractVector` raises a `MethodError`
  in every coupling, so it must be widened to any indexable collection of length `D`. The call
  method is reached only by the energy diagnostics, with the same arguments. The docstrings of
  `LagrangianPDEProblem`, `derivatives` and `VectorWave.VectorDensity` state this contract. The
  derivative path that returns these tuples is described under the pointwise bullet in New
  Features.
- **`SineGordon` and `LinearTransport` no longer export `initial_data` or `boundary_data`.** A
  problem's initial and side data come from its `solutions`, through `field_initial_data` and
  `field_side_data`, so the two modules keep neither helper: `SineGordon.problem` and
  `LinearTransport.problem` build their data from the closed forms they carry. `Wave` keeps
  `initial_data` and its `boundary_data` is now `side_data`.
- **The default solver of a fixed-boundary method is a Newton method, not `LevenbergMarquardt()`,
  so a fixed-boundary run that names no `solver` gives a different result.** The figures of this
  entry are those of SimpleSolvers' `Newton()`, which the family builds with its minimum-norm
  `LapackPivotedQR` step, its tolerance and its 300 iterations; GeometricSolvers' `Newton`, with
  the SVD at the same cut, is the default of the release (the entry *GeometricSolvers' `Newton` is
  the default solver of every family*). Under
  `Continuation()`, on the `ncells = 20` quadrature that every run
  here uses, it converges at every step of the eight `Wave` and `SineGordon` runs at `h = 0.1` and
  `0.05`, in both bubble forms, to `t = 0.2`, and at 612 of 615 steps over those, the `h = 0.025`
  rows, long runs and a 119-step screen of a problem with a position-dependent density parameter,
  where Levenberg–Marquardt as the default converged at 44 of the 119 steps of the screen, with
  errors of the same size. The three steps that fail are K91, K92 and K93 in `KNOWN_ISSUES.md`. On
  the coarser `ncells = 3` quadrature that default stalled at its 300-iteration cap where
  Levenberg–Marquardt reduced the residual by six orders (the former K94). `LevenbergMarquardt` is
  removed above; the rebuilt `FixedBoundaryNetwork` defaults to `GeometricSolvers.Fallback` (LU with
  `Backtracking`, LU with `DogLeg`, and truncated SVD with `GeometricSolvers.LevenbergMarquardt()`
  globalization, where `GeometricSolvers.LevenbergMarquardt()` is a globalization of
  `GeometricSolvers.Newton` rather than a top-level solver).
- **Levenberg–Marquardt solves with `GeometricSolvers`, and the Julia floor rises to
  `julia = "1.13"`.** `GeometricSolvers = "0.1"` is a new dependency, and `GeometricSolvers` needs
  Julia 1.13, so the floor moves from 1.12 to `julia = "1.13"`, which supersedes the 1.12 floor
  named above. The `ForwardDiff` bound is `ForwardDiff = "1.4"` (it was `"0.10.36, 1"`).
  `SimpleSolvers` leaves the dependencies with the move to GeometricIntegratorsBase 0.8 (the entry
  *The package runs on GeometricIntegratorsBase 0.8*).
  The `LevenbergMarquardt()` solver of the fixed-boundary family, with its
  `variable_projection = true` variant, and the two least-squares fits of the datum and the level
  (`least_squares!`) solve with `GeometricSolvers`' `Newton` method and its `LevenbergMarquardt`
  globalization on an uncut SVD, `SVDFactorization(; rtol = 0)`. The damping schedule is the one
  the package had: μ starts at 1e-6 (1e-3 for the fit of the datum), is divided by 3 on an accepted
  step down to 1e-15 (1e-12 for the fits) and multiplied by 4 on a rejected one, and a step stalls,
  which stops the solve, past μ = 1e12. The hand-written SVD step and Schur complement
  (`lm_step!`, `lm_widen!`, `lm_solved_indices` and `project!` of `levenberg_marquardt.jl`) are
  removed; none was exported.
  What a caller sees:
  - A solve's iteration count is the number of steps, not the number of trial steps, accepted or
    rejected, and `max_iterations` caps steps.
  - The fits run to their cap of steps (1000 for the datum, the `iterations` of the method for the
    level) or to the first stalled step, where they ran a fixed number of trials.
  - The projected variant is `GeometricSolvers`' `BlockEliminated`. It solves the eliminated block
    again at every outer trial, by Newton's method with an SVD cut at 1e-12 and `GeometricSolvers`'
    default inner stop: the larger of its round-off floor and half the square of the outer
    residual, or 50 steps. The recorded residual is still ‖F‖ of the whole system, and a solve is
    converged by the package's `step_converged` rule as before.
    It costs more per step: `LevenbergMarquardt(variable_projection = true)` evaluates the
    `ForwardDiff` Jacobian of the whole slab at every inner Newton step. On `Wave` with
    `h = 0.05`, two steps, cap 20, from `Continuation()`, it took 7.2 s under `:abg` and 108.3 s
    under `:tsr` (one run each, aarch64 Mac, Julia 1.13.4), where the hand-written solve took 3.0 s
    and 0.5 s; with zero inner tolerances, the same runs took 234.8 s and 163.7 s. The joint solve
    is not affected in the same way. K95 in `KNOWN_ISSUES.md` records the rest.
  - A fit with fewer residuals than unknowns is padded with zero rows, because the least-squares
    problem of `GeometricSolvers` requires at least as many residuals as unknowns. Zero rows leave
    every step unchanged.
  - At `Float32` the damping floor is `max(μ_min, 4 eps(Float32))`, about 4.8e-7, so a `Float32`
    solve damps at least that much. `Float64` is unaffected.
  - `BigFloat` stays unsupported (K53 in `KNOWN_ISSUES.md`); the limit now sits in the SVD of
    `GeometricSolvers`, which takes only LAPACK types.

  In the tests, testset FB5 checks the outcome of one projected step (the eliminated block at a root
  of its own equations, and the residuals of the record) in place of the checks of the inner solve
  and the central-difference check of the Schur complement. FB7 asserts the method, the options and
  the stops that the solve hands to `GeometricSolvers`.

- **GeometricSolvers' `Newton` is the default solver of every family, so a run that names no
  `solver` gives a different result.** `default_solver` returns
  `GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(), globalization =
  GeometricSolvers.DogLeg())` for a tensor B-spline slab and the box scheme, where SimpleSolvers'
  `Newton()` took LAPACK's LU; a fixed-boundary slab takes the `Fallback` of the entry on
  `FixedBoundaryNetwork`. The slab's `initsolver` cuts an `SVDFactorization` that names no cut at
  the family's `newton_cut`, where the family has one; a caller's `GeometricSolvers.Newton` gets
  the same cut, and keeps a cut of its own, its SVD's factor type and any other linear solve. A
  SimpleSolvers method is no solver of the release (the entry *The package runs on
  GeometricIntegratorsBase 0.8*).
  - A solve is capped at 100 iterations, GeometricSolvers' cap, where SimpleSolvers' was 1000; a
    fixed-boundary slab is capped at 75 for each method of its `Fallback`.
  - A step takes a dogleg trust region (`GeometricSolvers.DogLeg()`) where SimpleSolvers took a
    backtracking line search.
  - At `f_reltol = √eps(T)`, GeometricSolvers' own default, in `Float32` a step can end after one
    iteration where SimpleSolvers took two (K108); the default of a tensor B-spline slab, its
    round-off bound at `min_iterations = 1`, accepts that first iterate too (the entry
    *The package runs on GeometricIntegratorsBase 0.8*).
  - `regularization_factor` and `verbosity` raise GeometricIntegratorsBase's `ArgumentError` when
    the integrator is built; a solve's regularisation is the field `regularization` of a
    `GeometricSolvers.Newton`.
  - `linear_solver_method` with a `GeometricSolvers.Newton` must be a linear method of
    GeometricSolvers, which replaces the `Newton`'s `linsolve` before the cut; any other value
    raises an `ArgumentError` that names `linsolve`.
  - At `BigFloat` the default of the B-spline slab and the box scheme converges, as SimpleSolvers'
    did. The fixed-boundary slab, whose SimpleSolvers QR refused `BigFloat` with an
    `ArgumentError` when the integrator was built, now builds and throws a
    `MethodError` at step 1, because GeometricSolvers' dense SVD takes only LAPACK element types
    (K104).
  - `GeometricSolvers = "0.1.5"`, the first release whose `Newton` takes a `BigFloat` step with its
    own forward-mode Jacobian; the bound rises again to `"0.1.10"` (the entry *The package runs on
    GeometricIntegratorsBase 0.8*).
  - Under the two weak couplings a non-finite residual ends the run with the warning of a failed
    nonlinear solve, where SimpleSolvers' LU threw a `SingularException` (K63).
  - `GeometricIntegratorsBase = "0.7.4"`, whose contract accepts a GeometricSolvers method as a
    `default_solver`.
  - `scripts/action_residual_spike.jl` checks and times
    the package's forward-mode Jacobian, `jacobian_of`, where it read SimpleSolvers' Jacobian
    from the integrator's solver.
  - The tests that read SimpleSolvers' Jacobian of a default-built solver take `jacobian_of`, and
    the unused imports of `jacobian!` and `jacobianmatrix` go, which removes K103.

- **`transform_field!` of `SpatialELMAnsatz` lifts its field only at tabulated times.** Under
  `Dirichlet` and `InflowOutflow`, a normalised time other than 0, 1 and the time nodes of the
  ansatz's rule now raises an `ArgumentError`, where `main` called `bcs_function` at that time. The
  integrator evaluates only at the tabulated times, so a run is unchanged; a direct call at another
  time is the one that sees it. `HardConstraintLifting` keeps its `bcs_function` path off the
  tabulated times. `transform_field!` is internal API.

### New Features

- **`LeafMethod` integrates a `ScalarLawProblem` with a `LeafAnsatz`: the parameters of the family
  are the unknowns of time.** `LeafMethod(ansatz, parameters; nodes)` takes the initial parameters
  and the number of uniform quadrature nodes on the period, and `integrate(problem, method)` returns
  `(; solution, traces, stats)` as it does for the other methods. A step solves the symmetric
  projection of the midpoint rule for the degenerate Lagrangian `ϑ(θ) · θ̇ − H(θ)`. It has order 2, is
  symmetric, and is not symplectic: a step has a defect of `O(h⁵)` in the form. A trace is `(; θ,
  energy, momentum, form)`, and `energy_error` and `momentum_error` read it. The checks before the
  first step refuse, with an `ArgumentError`, a run past the first shock or one whose shock time they
  cannot find, a family with a gauge direction, with a mass that changes or with a pair `density`
  and `variation` that contradict each other, too few nodes, a singular form, a mass other than that
  of the data, and a run in another type than `Float32` or `Float64`. A step to a state that is not
  finite, that the nodes do not resolve, that leaves the leaf, or whose form is singular or lies
  across a singular form, ends the run: with a warning and `ReturnCode.Unstable` under
  `on_failure = :warn`, and with an `ErrorException` under `:error`. `mass(problem)`, public and not
  exported, is the mass of the data, and `fit_parameters(ansatz, problem, start)` has a method that
  fits a `LeafAnsatz` to them. `LeafMethod` is a new export, and StaticArrays a new dependency.

- **`ScalarLawProblem` holds a scalar Hamiltonian conservation law `u_t = −∂ₓ δH/δu` on a period,
  and `LeafAnsatz` is a family of densities of fixed mass.** The problem takes the density
  `h(u, uₓ, x, params)` of the Hamiltonian and the initial data on a periodic grid, in `Float32`,
  `Float64` or `BigFloat`; transport, transport with a variable speed, Burgers and Korteweg–de Vries
  are four densities. A family is a subtype of `LeafAnsatz` with one method, `primitive(ansatz, θ,
  x)`. The package differentiates it by ForwardDiff to `density`, `u = ∂ₓU`, and `variation`,
  `∂_V U`; a family without a closed primitive overloads both. These two names are public and not
  exported, because Makie exports `density` and StatsBase exports `variation`.
  `periodic_sum(G, x, s, w, L)` is the primitive of an atom and all its images on a circle, for a
  `G` such as `erf` or `tanh`: it takes as many images as the width needs, follows the atom into
  any period, and is `NaN` for a width that is not positive. The new exports are
  `ScalarLawEquation`, `ScalarLawProblem`, `LeafAnsatz`, `primitive` and `periodic_sum`.

- **The round-off arithmetic `RunningError` has a rule for `erf`, keeps its precision beside an
  irrational constant, and has a plain value.** `erf` of SpecialFunctions threw a `MethodError`; it
  now carries `|2 exp(-v²)/√π| bound(x) + 2 |erf(v)|`. The rounding term counts two roundings,
  because the error of `erf` reaches 1.67 `u |erf(v)|` in `Float32`. No other function of
  SpecialFunctions has a rule. `π * x` and the other sums, differences, products and quotients with
  an irrational constant give a `RunningError{T}` for a `RunningError{T}`, where `Float16` and
  `Float32` became `Float64`; so do the derivatives of `log2`, `exp2` and `y -> π * y` by
  ForwardDiff, which became `Float64` too, and those of `erf`. `atan(x, π)` and `atan(π, x)`, and
  the derivatives of `atan(x, π)`, `atan(π, x)`, `x^π`, `log(π, x)` and `log(x, π)`, still give
  `Float64` for a `Float32`, as they do for a plain `Float32`. The internal function `plain_value`
  returns the number that a `RunningError`, or a `Dual` of any depth, holds, without its bound
  and its derivatives.

- **The trace of a `CoMovingSplineAnsatz` run holds its physical points `x`.** The entries of
  `traces` that `integrate` returns, and `top_trace`, are `(u, v, w, x)` in place of `(u, v, w)`,
  with `x_r = ξ_r + s_top` wrapped into the period: the point where the values at the reference node
  `ξ_r` lie. The shift `s_top` was not recorded, so a trace could not be compared with a solution in
  physical space. `u`, `v`, `w` and `energy_error` are unchanged.

- **First-order multisymplectic run diagnostics, Makie plotting support, registered comparison
  study, and manual guide.** Extends `solution_data`, `solution_error` (`components = :field` or
  `:all`), `energy_error`, `noether_charge`, and the newly exported `momentum_error` to
  `MultisymplecticPDEProblem{T}` in native `Float64`, `Float32`, and `BigFloat` precision without
  silent upcast, using central periodic finite differences over `xgrid(problem)` for energy and
  momentum drift (`|H_n - H_1| / max(|H_1|, eps(T))`, `|P_n - P_1| / max(|P_1|, one(T))`) and
  canonical `SO(2)` rotation symmetry detection for `noether_charge`, with strict 1-based indexing,
  exact-length, periodicity, and finiteness guards. Extends `MultisymplecticIntegratorsPlots`
  (`Diagnostics.plot_solution` and `Diagnostics.animate_solution`) to `MultisymplecticPDEProblem`
  for `D = 1` and `D = 2` fields using `PLOT_THEME`. Registers `periodic_vector_wave` in
  `scripts/experiments.jl`, extends `scripts/benchmark.jl` (`row_cost`, `drive_steps`,
  `benchmark_run` archiving `"momentum_drift"` and `"multisymplectic_residual"`) to
  `MultisymplecticPDEProblem`, and adds `scripts/multisymplectic_model.jl` registering
  `:multisymplectic_matrix` (tagged `:multisymplectic`, comparing `BoxScheme`, `EulerBoxScheme`,
  `GaussLegendreMRK(2, 2)`, `LobattoIIIAIIIBMRK(2, 2)`, `LobattoIIIAIIIBMRK(3, 3)`, periodic
  `SpaceTimeGalerkin(TensorBSplineAnsatz)`, and baseline `LagrangianPDEProblem` `BoxScheme` across
  `Wave`, `SineGordon`, and `PeriodicVectorWave` at `N = 16, 32`) and `:multisymplectic`
  (`"solution"`, `"energy"`, and `"pareto"` figure archives renderable by `Diagnostics.figures`).
  Adds the manual guide `docs/src/multisymplectic_form.md` under *The families*, documents
  `multisymplectic_model.jl` in `scripts/README.md`, and verifies the full stack in
  `test/integration/multisymplectic_comparison.jl` (registered in `"slow"`) and `test/plots.jl`
  with zero changes to `Project.toml`.

- **Arbitrary-order multisymplectic Runge–Kutta integrators (`GaussLegendreMRK` and
  `LobattoIIIAIIIBMRK`), `RungeKutta` dependency, colored sparse Jacobians, round-off-bounded
  convergence, and discrete 2-form `multisymplectic_residual`.** `Project.toml` adds sibling
  package `RungeKutta` (`compat = "0.7"`) to source `TableauGauss` and `TableauLobattoIIIAIIIB`
  exclusively with no local tableau copies.
  `GaussLegendreMRK(; s = 2, r = s)` / `GaussLegendreMRK(s, r = s) <: SpaceTimeMethod`
  (`1 ≤ s, r ≤ 16`) implements tensor-product Gauss–Legendre multisymplectic Runge–Kutta
  integration (Reich 2000, doi:10.1006/jcph.1999.6372) on periodic `MultisymplecticPDEProblem` via
  the non-singular `im(K)`/`im(L)` cell-face formulation (`GaussLegendreMRKCache`,
  `N * (s * r * n + s * r_L)` unknowns per step; temporal order `2s` and spatial
  dispersion/interface order `2r`, with dynamical `im(K)` components `u`, `p` converging on
  `xgrid(problem)` at spatial order `2r` for `r ∈ {1, 2}` and for all `r` when `L = 0` via direct
  stage-node initialization, and `O(Δx^{r+1})` / `O(Δx^{r+2})` for `L ≠ 0` at `r ≥ 3`, while
  algebraic `im(K)^⊥` components `π` reconstructed by `s`-stage time extrapolation at `t^{n+1}`
  are limited by `O(Δt^s)` and degree-`r` initialization `O(Δx^r)`; matches `BoxScheme()` to
  machine round-off at `s = r = 1`, initializes `r ≥ 2` via direct node evaluation for `L = 0` and
  continuous degree-`r` Lobatto–Lagrange interpolation for `L ≠ 0`, and reconstructs `sol.z` on
  `grid[1:N]` via symmetric `2r`-point Lagrange interpolation in `im(K)` and `s`-stage time
  extrapolation in `im(K)^⊥`).
  `LobattoIIIAIIIBMRK(; s = 2, r = s, K_plus = nothing, L_plus = nothing)` /
  `LobattoIIIAIIIBMRK(s, r = s)` / `LobattoIIIAIIIBMRK(s, r, K_plus, L_plus) <: SpaceTimeMethod`
  implements partitioned Lobatto IIIA–IIIB multisymplectic Runge–Kutta integration
  (`2 ≤ s, r ≤ 16`; interface `u` and `π` converge at order `2s - 2` in time and `2r - 2` in space,
  while `p` at `r ≥ 3` converges at spatial order `2r - 3` due to spatial Lobatto IIIB stage order
  `r - 2` exciting an `O(Δx^{2r-2})` optical mode with `ω_opt ~ O(1/Δx)`; cellwise discrete
  multisymplectic 2-form conservation is exact for `V_L`/`V_L^⊥`-separable Hamiltonians
  `W_Lᵀ ∇²S V_L = 0`, and global conservation holds for coupled Hamiltonians) using validated nilpotent
  skew-symmetric splittings `K = K₊ - K₊ᵀ` (`K₊² = 0`),
  `L = L₊ - L₊ᵀ` (`L₊² = 0`) satisfying the orthogonally invariant subspace condition `V_Lᵀ K = 0`
  and shared interface spatial Lobatto nodes (`LobattoIIIAIIIBMRKCache`,
  `s * M * (n + 2 * p_K) + N * s * p_L` unknowns per step, `M = N * (r - 1)` when `L ≠ 0`, `M = N`
  when `L = 0`), with copy-protected caller splittings and automatic Darboux alignment for rotated
  problems. Both families preserve `Float64`, `Float32`, and `BigFloat` without silent upcast,
  validate stage counts (`1:16` / `2:16`), `:periodic` BCs, nonzero `K`, full-length/1-based
  indexing in `residual!` and `update!`, `mightalias(b, x)` in `residual!`, finite real `sol.t`
  validation before mutation in `update!`, finite inverse steps and rescaled `C_L` inversion, and
  atomic runtime forcing (including rejecting `ForwardDiff.Dual`), register exact structural
  `slab_sparsity_pattern` matrices for colored sparse Newton (`UMFPACKFactorization` in `Float64`,
  `LUFactorization` in `Float32`/`BigFloat`), converge at the `RunningError` round-off bound
  (`has_roundoff_bound`), carry step-end timestamps `t` on `top_trace` (restored by `reset!`), and
  extend `multisymplectic_residual` (5-arg `traces`, 6-arg single-step, and 8-arg explicit forms)
  in native precision `T` with validated step-time propagation, base-step convergence checking,
  and power-of-two tangent rescaling. Verified in `test/integrators/multisymplectic_rk.jl`
  (registered in `"slow"`), registered in `test/helpers/quality_cases.jl`
  (`QUALITY_SPECIALIZED_CASES`), and documented on the dedicated page
  `docs/src/multisymplectic_rk.md`.

- **First-order multisymplectic box integrators (`BoxScheme` dispatch on periodic
  `MultisymplecticPDEProblem` and `EulerBoxScheme`), colored sparse Jacobians, round-off-bounded
  convergence, and discrete tangent-pair `multisymplectic_residual`.** `BoxScheme()` now dispatches
  on periodic `MultisymplecticPDEProblem` via the non-singular `im(K)`/`im(L)` cell-face Preissmann
  formulation (`MultisymplecticBoxCache`, `N * (n + r_L)` unknowns, order 2 in both `Δt` and `Δx`
  with exact Preissmann dispersion across even and odd `N ≥ 2` and no periodic checkerboard
  nullspace; on even `N ≥ 2` the alternating face sum enforces the exact `k Δx = π` Preissmann
  pole `∑ (-1)^j Q_Lᵀ Z_j = 0`, see `KNOWN_ISSUES.md` K216), leaving the existing
  `LagrangianPDEProblem` `BoxScheme` path unchanged.
  `EulerBoxScheme(; K_plus = nothing, L_plus = nothing) <: SpaceTimeMethod` implements the 1-step
  first-order Euler box scheme of Moore & Reich (2003, doi:10.1016/S0167-739X(02)00166-8)
  (`EulerBoxCache`, `N * n` unknowns), constructing nilpotent skew-symmetric splittings
  `K = K₊ - K₊ᵀ`, `L = L₊ - L₊ᵀ` (`K₊² = 0`, `L₊² = 0`) via `UpperTriangular` when canonical,
  real Schur Darboux blocks in `Float32`/`Float64`, and column-normalized finite-step Householder
  skew-tridiagonal bipartite splitting in generic `AbstractFloat` (`BigFloat`), and validating
  concrete finite real caller-supplied splitting matrices on both keyword and positional
  construction with copy protection. Both schemes support `Float64`, `Float32`, and `BigFloat`
  without silent upcast, validated finite forcing at `(t^{n+1/2}, x_j)` (evaluated across all cells
  before mutating the residual), and `:x`-dependent parameters, guard `mightalias(b, x)`
  and finite inverse step sizes, refuse `:dirichlet` problems with `ArgumentError` naming
  `:periodic` and zero `K` with `ArgumentError`, integrate via
  `integrate(::MultisymplecticPDEProblem, ::SpaceTimeMethod)` and
  `integrate(::GeometricIntegrator{<:SpaceTimeMethod, <:MultisymplecticPDEProblem})`, register
  exact structural `slab_sparsity_pattern` matrices (`AutoSparse(AutoForwardDiff())` +
  `GreedyColoringAlgorithm()`, upgrading `Float64` `LUFactorization()` to `UMFPACKFactorization()`),
  and converge at the `RunningError` round-off bound (`has_roundoff_bound`). `src/diagnostics.jl`
  extends `multisymplectic_residual` (6-argument single-step, 8-argument explicit, and 5-argument
  `traces` forms) to `(::MultisymplecticPDEProblem, ::Union{BoxScheme, EulerBoxScheme}, ...)` in
  native precision `T` with power-of-two tangent rescaling. Verified in
  `test/integrators/multisymplectic_box.jl` (registered in `"slow"`),
  `test/helpers/quality_cases.jl` (`QUALITY_SPECIALIZED_CASES`), and documented on the dedicated
  page `docs/src/multisymplectic_integrators.md`. `KNOWN_ISSUES.md` records K216, K218, K234,
  K235, and K237–K239.

- **First-order multisymplectic PDE problem layer (`MultisymplecticEquation`,
  `MultisymplecticHamiltonian`, `MultisymplecticPDEProblem`), covariant Legendre-transform
  converter, periodic/Dirichlet example constructors, and local conservation-law diagnostics.**
  `MultisymplecticHamiltonian(S_expr, z_vars; params = NamedTuple())` compiles `S(z)` and `∇S(z)`
  once via vector-argument `Symbolics.build_function` with static parameter lookup,
  `is_linear_hamiltonian`, element-type preservation across `Float32`, `Float64`, `BigFloat`, and
  `ForwardDiff.Dual` (including integer-literal outputs), and zero-allocation `gradient_S!` with
  length, 1-based-indexing, aliasing, type, and silent-narrowing guards.
  `MultisymplecticPDEProblem` subtypes `GeometricProblem{MultisymplecticEquation{PT}, T, T}`,
  copies and validates skew-symmetric `(K, L)`, grid, boundary, initial-data, and forcing
  contracts, implements `periodicity` and `initialstate` for `GeometricSolution`, and adds
  `state_dim`, `spatial_bc`, `is_periodic`, `structure_matrices`, `hamiltonian`, and generic
  power-of-two-scaled `image_basis`. `covariant_legendre_transform` and
  `multisymplectic_problem(::LagrangianPDEProblem; bc = :dirichlet)` convert regular
  `LagrangianDensity` and `VectorWave.VectorDensity` problems (`D ≥ 1`) into canonical
  `z = (u, p, π)` form and refuse symbolically or numerically singular or non-affine densities
  with `ArgumentError` naming `"Legendre transform"`. `Wave`, `SineGordon`, `VectorWave`, and
  `PeriodicVectorWave` gain `periodic_problem` (for `Wave` and `SineGordon`) and
  `multisymplectic_problem` constructors. `src/diagnostics.jl` adds `multisymplectic_two_forms`,
  `multisymplectic_energy_density`, `multisymplectic_energy_flux`,
  `multisymplectic_momentum_density`, `multisymplectic_momentum_flux`, and
  `local_conservation_residuals`, verified across `Float64`, `Float32`, and `BigFloat` in
  `test/problems/multisymplectic_problem.jl` and `scripts/verify_multisymplectic_laws.jl`.
  `docs/src/problems.md` (retitled *Example problems and figures*) includes
  `src/problems/multisymplectic_problem.jl`, and `src/diagnostics.jl` moves to a dedicated
  `docs/src/diagnostics.md` page wired into `docs/make.jl` so generated pages stay under
  Documenter's `200.0 KiB` size threshold. `KNOWN_ISSUES.md` records pre-existing K207–K209.

- **`TangentBubbleMethod`, the slab of a nested symbolic chain with a tangent-space Legendre
  bubble.** `TangentBubbleMethod(ansatz::NestedSymbolicAnsatz, θ⁰; μ = 0, anchor = :kinetic,
  gauge_check = true)` steps the chain between two parameter sets: the field of a step is the
  chord `(1 − τ) Φ(x; θₙ) + τ Φ(x; θₙ₊₁)` plus the bubble `τ(1 − τ) ∂Φ/∂θ(x; θₙ) a`, whose
  amplitudes `a` are unknowns of the step beside `θₙ₊₁`. Its action integrates the density, and a
  forcing at the two times `tₙ + h τ_q`, over two Gauss nodes in `τ`, with `MethodOfLines`' kinetic
  anchor on `θ̇(τ) = (θₙ₊₁ − θₙ + (1 − 2τ) a)/h`, so that the anchor reaches the amplitudes; a step
  solves `∂S/∂θₙ + pₙ = 0`, `∂S/∂a = 0` and sets `pₙ₊₁ = ∂S/∂θₙ₊₁`. The start, the checks, the
  derivative selection of the ansatz, the solver, its options, the round-off bound
  (`has_roundoff_bound` answers `true`) and the step status are those of the `MethodOfLines` of
  the same arguments, which the method holds; in this constructor, `anchor = :positional` and
  every other anchor throw an `ArgumentError`, and so does a `MethodOfLines` of another anchor in
  `TangentBubbleMethod(lines)`. `slab_action` throws an `ArgumentError` for amplitudes of another
  length than `θₙ`. The solution's `v` is the slab's velocity at the end of the step,
  `[Φ(θₙ₊₁) − Φ(θₙ) − b]/h`, and the trace is the slab's state at `τ = ½` with the amplitudes as
  `a`, which `energy_error(problem, method::TangentBubbleMethod, traces)` and `noether_charge` read.
  On a chain linear in its parameters the method is the two-point Gauss continuous Galerkin scheme
  of degree 2 in time, of order 4. In `Float64`, the rotating wave of `PeriodicVectorWave` on
  `Linear(4, 2)` has the relative `L²` errors `1.573e-8`, `9.834e-10` and `6.149e-11` at `t = 2` for
  `h = 0.05`, `0.025` and `0.0125`, of observed orders `3.9998` and `3.9995`, the energy deviation
  `4.0e-13` and the drift `5.9e-15 |J₀|` of the discrete angular momentum `pₙ · G θₙ`; the
  prototype's vector wave data the energy deviation `4.13e-5` and the symplecticity defect `6.8e-12`
  of the first step; the Airy layer of `LinearLayer` (`μ = 5e-2`, 20 steps through `cos 4t = 0`) the
  error `9.12e-4`, the energy deviation `3.28e-3`, the defect `1.19e-9` and the condition number
  `1.84e4` of the slab Hessian `∂²S/∂(θₙ₊₁, a)²` of the first step; and the sine-Gordon kink, whose
  chord leaves the kink's manifold, the error `1.51e-7`. The docs page *The method of lines* holds
  `src/core/tangent_bubble.jl`.

- **`test/ansatz/tangent_bubble.jl` measures the fourth order of `TangentBubbleMethod` on a
  nonlinear semi-discretisation.** The prototype's data of `PeriodicVectorWave` on `Linear(4, 2)`
  with the modes 1 and 3, whose cubic term couples the two modes, runs to `t = 2` at
  `h = 0.1`, `0.05` and `0.025` against RK4 on the Euler–Lagrange equations of the same averaged
  density in `θ`, from the method's own start, at an eighth and a sixteenth of the smallest step,
  the errors measured against the result at the sixteenth. The testset asserts `r ≤ 1e-2`, where `r`
  is the difference of the RK4 results at the fixed steps `h₃/8` and `h₃/16`, relative to the
  smallest error; `|x̂| ≤ 1/2`, with `x̂ = κh₁²` from the first error ratio, where the expansion
  holds; and the 4× shrinking of the order deviation that the h² term of a symmetric fourth-order
  error predicts: `|p₂ − 4 − (p₁ − 4)/4| ≤ 2r/ln 2 + |x̂| |p₁ − 4|/4`. In `Float64` the errors in
  `θ` are `3.43e-7`, `2.15e-8` and `1.34e-9`, of observed orders `3.998` and `3.9996`, `r = 1.4e-3`,
  and the check reads `1.3e-4 ≤ 3.9e-3`. The tolerance that admits the data is the reference
  allowance `2r/ln 2`; the model term `|x̂| |p₁ − 4|/4` bounds only the remainder of the truncated κ
  series and is `9e-7` here. The check assumes, and does not test, that what the model leaves out
  stays below the reference allowance: the μh⁴ term of the error, admitted up to `|μ|h₁⁴ ≈ 0.016`,
  and the error floor of the computed results, about `1e-14`, admitted up to `3.4e-12`. With a
  converged reference the unchanged method fails, so the reference steps stay at `h₃/8` and `h₃/16`.
  The check refuses an h² defect `C₄(h⁴ + c h²)` from `c = 2.4e-6`, which a window `4 ± 0.3` on each
  order passes up to `c = 2.1e-4`. `scripts/order_deviation_model.jl` derives these bounds. It runs
  in the `ansatz` group.

- **`LowVariationalCoupling` gains `SpectralOperator` FFT Poisson solves, optional `Anderson`
  acceleration, and strided `diagnostics_every` in 1D1V, 2D2V, and 3D3V; `[compat]` `SimpleSplines`
  is raised to `"0.7, 0.8"`.**
  - `Project.toml` updates `[compat]` `SimpleSplines` to `"0.7, 0.8"` (superseding `"0.4, 0.5, 0.6"`
    in the earlier `SimpleSplines` 0.4 entry) and `MultisymplecticIntegrators` imports
    `SpectralOperator` from `SimpleSplines`.
  - On uniform periodic grids (`UniformMesh` on every spatial axis) with `Float32` or `Float64`,
    the 1D, 2D, and 3D Low variational Poisson solves and Gauss-residual evaluations dispatch to
    zero-allocation `SimpleSplines.SpectralOperator` RFFT operators built from exact real symmetric
    circulant DFT eigenvalues over the full periodic first column (setting each axis's constant
    stiffness mode to zero per axis so high-aspect-ratio boxes retain long-axis physical modes).
    Non-uniform `GeneralMesh` axes (including mixed uniform/non-uniform 2D/3D meshes) and 1D
    `BigFloat` continue to use the dense Bunch–Kaufman and Kronecker eigenbasis solvers.
  - `LowVariationalCoupling` accepts `anderson::Integer = 0` and `diagnostics_every::Integer = 1`
    (refusing `Bool`, negative integers, and values above `typemax(Int)` with `ArgumentError`),
    while existing 3-argument positional and keyword calls keep defaults `anderson = 0` and
    `diagnostics_every = 1`.
  - `anderson = 0` runs the existing plain Picard loop unchanged; `anderson ≥ 1` accelerates the
    displacement fixed-point system across all three dimensions (including `B0 ≠ 0` in 2D) and all
    three schemes (`:midpoint`, `:energy_conserving`, `:gauss4`) using a `GeometricSolvers.Anderson`
    solver initialized once per `integrate` call and reused across steps.
  - `diagnostics_every = k ≥ 1` records step `0`, every multiple of `k`, and the final step
    `nsteps`, skipping residual products, post-step diagnostic Poisson solves in `:midpoint` and
    `:gauss4`, and kinetic/momentum reductions on non-diagnostic steps. `diagnostics_every = 0`
    returns empty `Vector{T}()` histories while keeping the final particle state and `phi_coeffs`
    identical to `diagnostics_every = 1`.

- **`WarpedSplineAnsatz`, `MovingAtomAnsatz`, `ZoomComposedAnsatz`, `:symbolic` kernel parity,
  and VFTT overlap-inertia scaling in the Wave, Klein–Gordon, Transport & Separable PDE physics
  benchmark suite (`scripts/spectral_oracles.jl`, `scripts/physics_diagnostics.jl`,
  `scripts/nonvlasov_benchmark.jl`, `scripts/README.md`).**
  Extends the spectral oracles, step-map diagnostics, and benchmark driver across the Wave 2b
  methods:
  - `scripts/spectral_oracles.jl` adds `yoshida4_dirichlet_2d`, a 2+1D homogeneous Dirichlet
    Yoshida-4 DST-I spectral reference integrator with an optional separable harmonic trap
    `V(x, y) = m² + Σ_μ (ω_μ² (x_μ − x̄_μ)² − c ω_μ)` matching
    `SeparableLagrangianPDEProblem(; x_boundary = Dirichlet(), trap)`.
    `selfcheck_spectral_oracles()` adds a 2D Dirichlet Klein–Gordon standing-mode fourth-order
    convergence check (`< 1e-7`) and a trapped (`trap = (0.0, 4.0)`) `O(1)` (`> 0.1`) negative
    control.
  - `scripts/physics_diagnostics.jl` adds `warped_spline_diagnostics` (physical vs. mesh-inertia
    energy, warp Jacobian range `min_J`/`max_J`, and `J`-weighted B-spline mass conditioning),
    `moving_atom_diagnostics` (`atom_mass` conditioning and `atom_amplitude` collapse indicator),
    `zoom_physics_diagnostics` (physical vs. warp-inertia energy, raw and equilibrated
    `zoom_mass_matrix` conditioning, and normal-manifold residual `R_perp`), and `zoom_step_map`
    (with `RunningError`-bounded `vftt_step!` or explicit tight options), and extends
    `slab_step_map` to `WarpedSplineAnsatz` with `CoefficientRestriction()`.
    `selfcheck_physics_diagnostics()` adds checks 8–10 covering `WarpedSplineAnsatz`
    `slab_step_map` (`symplecticity_defect < 1e-10` at `eps_fd = 4e-4`,
    `time_reversibility_defect < 1e-11`), `MovingAtomAnsatz(:breather)` `mol_step_map`
    (`symplecticity_defect < 1e-8` at `eps_fd = 1e-4`, `time_reversibility_defect < 1e-11`), and
    `ZoomComposedAnsatz` `zoom_step_map` (`symplecticity_defect < 1e-8` at `eps_fd = 1e-4`,
    `time_reversibility_defect < 1e-11`, plus non-zero warp-inertia energy separation), each with
    a damped-map (`0.95 .* p1`) negative control (`> 1e-2` on both defects).
  - `scripts/nonvlasov_benchmark.jl` adds five benchmark tags (29 cases total): `--tag wave2_warped`
    (8 cases covering `Periodic` and `Dirichlet` warps, `TangentAdjoint()` vs.
    `CoefficientRestriction()` on two-peak `LinearTransport`, `SineGordon`, `LinearLayer`,
    nonlinear `VectorWave`, and a 10-step default-vs-`1e-14` reversibility audit),
    `--tag wave2_atoms` (8 cases covering periodic 2-packet `Wave`, an `expected = :unconverged`
    atom-overlap singularity case detected by `atom_mass`, `SineGordon` breather convergence and
    anchored vs. unanchored zero-crossing, 1D periodic φ⁴ against a Yoshida-4 oracle, and a
    10-step reversibility audit), `--tag wave2_zoom` (6 cases comparing 1+1D Dirichlet and 2+1D
    trapped φ⁴ `ZoomComposedAnsatz` against static sine controls and DST-I Yoshida-4 oracles,
    plus a 10-step reversibility audit), `--tag wave2_symbolic` (4 cases verifying
    `NestedSymbolicAnsatz` with `derivatives = :symbolic` parity `parity_max_diff_vs_fd` against
    `:forwarddiff` across `SineGordon`, `PeriodicVectorWave`, and `LinearLayer`, plus a 20-step
    reversibility audit), and `--tag wave2_vftt_overlap` (3 cases for `d ∈ (2, 4, 6)` testing
    overlap inertia scaling `ε_d = 1e-4 (L w / √(2π))^d`, which uses the small-width limit
    `L w / √(2π)` of the 1D periodic-Gaussian overlap per axis; the exact overlap is `L e^{-a} I₀(a)`
    with `a = 1/w²`, 1.6 % larger per axis at `w = 0.35`).
  - `scripts/README.md` documents `yoshida4_dirichlet_2d`, the new diagnostics and step-map
    extractors, and all five `wave2_*` tags.

- **`WarpedSplineAnsatz`, a spline slab on a moving coordinate warp, and its coupling
  `TangentAdjoint`.** The field is `u(t̂, Φ(t̂, ξ)) = ∑ c_{k,j} φ_k(t̂) B_j(ξ)` on the reference
  B-spline basis of `CoMovingSplineAnsatz`, with the warp `Φ(t̂, ξ) = ξ + ∑ g_m(t̂) ψ_m(ξ)`: a
  `Periodic()` warp has a shift and `nwarp` Fourier harmonics, and a `Dirichlet()` warp has `nwarp`
  sine modes that fix both ends of the interval. The action is the density at the physical point
  times the Jacobian `J = ∂Φ/∂ξ`, plus the mesh inertia `½ ε_α ‖ġ‖²`, `eps_alpha` in the
  constructor; a slab whose warp folds (`J ≤ 0` at a quadrature node) has a residual of `NaN`. A
  `Dirichlet()` warp takes a density whose parameters carry `:x`, such as `LinearLayer`, whose
  slope in `x` comes from ForwardDiff; a `Periodic()` warp takes a translation-invariant density.
  The solution on `xgrid(problem)` is the physical field, found by inverting the warp, and a
  step's trace holds the field at the quadrature nodes with `J`, the physical points `x` and the
  mesh energy, which `energy_error` adds. The ansatz pairs with `CoefficientRestriction()` and
  `TangentAdjoint()`, refuses the weak couplings and forced problems, and runs in `Float32` and
  `Float64`. `TangentAdjoint()` replaces the shift's test row by the dynamic-orthogonality gauge
  `∫∫ (∂_ξ û ψ₁) ∂_t̂ û = 0` for the doubled-field density of `LinearTransport`, on a `Periodic()`
  warp with `nwarp = 0` and one time cell of degree 1: it tracks the shift `c t` of a transported
  field whose slope does not vanish (on a constant field the gauge is zero for every shift), which
  the restricted coupling leaves to the inertia (it freezes the shift at `ε_α > 0`) or to the
  solver (at `ε_α = 0`, see K179).

- **`MovingAtomAnsatz`, a few moving atoms as a second ansatz of `MethodOfLines`.**
  `MovingAtomAnsatz(:gaussian; atoms = K, nq)` is the field
  `Σ_k a_k exp(−sin²(π(x − x_k)/L) / w_k²)` of `K` periodic Gaussian wavepackets, `3K`
  parameters, and `MovingAtomAnsatz(:breather; nq)` the sine-Gordon breather
  `4 atan(A / cosh(η x))`, centred at `x = 0`, with the two parameters `(A, η)`, both on the
  uniform rule of `nq` nodes `a + L(j − 1)/nq` and weights `L/nq`. `MethodOfLines(ansatz, θ⁰)`
  steps them by the same midpoint discrete action, with the anchor on the centres and the widths,
  or on both parameters of the breather, and refuses parameters of another length, entries that
  are not real numbers or are `Bool`, and parameters that are not finite, widths or an `η` that
  are not positive; its cache repeats the last checks in the element type of the problem and
  refuses a problem of more than one component. The start check refuses coincident atoms, a zero
  amplitude and a width far below the node spacing, with the noun "a gauge of the moving-atom
  ansatz", and lets a near overlap run. `fit_parameters` fits the initial `u` by a variable
  projection over the amplitudes, or a Gauss–Newton of both parameters of the breather, and
  refuses an initial `u` that is not finite at a node. On two pulses of the wave equation
  (6 parameters, 10 steps of `h = 0.02`) the relative `L²` error is `2.4e-7` and the energy
  deviation `4.0e-9` in `Float64`, and on a sine-Gordon breather (2 parameters, 80 steps of
  `h = 0.05`, to `t = 4`, before the amplitude passes through zero near `t = 4.74`) `2.1e-3` and
  `2.6e-4`, of observed order `2.00` and `1.91` against the run at `h = 0.025` (errors `5.3e-4`
  and `7.0e-5`). The docs page *The moving-atom ansatz* holds `src/ansatz/moving_atoms.jl`.

- **Every trace of a `MethodOfLines` run carries its midpoint parameters `θₘ` as `θ`.**
  `top_trace` returns `(u, v, w, anchor, θ)`, with `θ` zero in a new or reset cache. It monitors
  the overlap of moving atoms: the singular values of their equilibrated mass at `θ`, `atom_mass`,
  each nonzero column of `diag(√w) ∂u/∂θ` scaled to unit norm, which `legendre_nondegeneracy`
  reads. For Gaussian atoms, whose amplitudes each scale a column by a nonzero factor, the
  equilibration makes the monitor independent of the amplitudes; the breather's `A` enters
  nonlinearly, and the ratio changes with it (`0.218` at `A = 0.1`, `0.026` at `A = 10`, for
  `η = 0.8`). The equilibration also hides an amplitude near zero: the columns the amplitude
  multiplies come back at unit norm, so the ratio falls to zero only where the amplitude is zero.
  The internal `atom_amplitude(ansatz, θ)` reads that collapse: it returns the smallest absolute
  amplitude, `min_k |a_k|` of the Gaussian atoms and `|A|` of the breather, which falls to zero
  with an amplitude where `atom_mass` stays away from zero until the amplitude is zero, and which
  scales with the amplitudes. It throws a `DimensionMismatch` for `θ` of the wrong length.

- **`SpatialELMAnsatz` and `InflowOutflow()` coverage in the Wave, Klein–Gordon, Transport &
  Separable PDE physics benchmark suite (`scripts/nonvlasov_benchmark.jl`,
  `scripts/physics_diagnostics.jl`, `scripts/README.md`).**
  Extends the benchmark suite and its step-map diagnostics to `SpatialELMAnsatz` with
  `CoefficientRestriction()`:
  - `slab_step_map` in `scripts/physics_diagnostics.jl` now accepts `SpatialELMAnsatz`, reading its
    `(bottom, flux)` canonical coordinates through the same branch as `TensorBSplineAnsatz`, and
    `selfcheck_physics_diagnostics()` checks `symplecticity_defect` (`< 1e-10`) and
    `time_reversibility_defect` (`< 1e-11` over 4 steps) on a `Wave` `:silu`/`:gauss2` slab. Check 7
    has a negative control: a damped step map (momenta scaled by 0.95 after each step) must exceed
    both bounds, `symplecticity_defect > 1e-10` and `time_reversibility_defect > 1e-11`. Both bounds
    are empirical literals (measured 8.6e-12 and 2.3e-14 on Julia 1.13.5).
  - `scripts/nonvlasov_benchmark.jl` adds `--tag wave2_elm` and 13 `SpatialELMAnsatz` cases
    (`--method spatial_elm`) across all six 1+1D problem families: two `:smoke` runs
    (`wave-dir-elm-smoke` on `Wave`, and `transport-inflow-elm-smoke` on `LinearTransport` with
    `InflowOutflow()`), one `:reversibility` run (`rev-elm-default-vs-tight`, comparing default
    tolerances against `f_abstol = 1e-13, f_reltol = 0.0` over 20 steps), and ten `:wave2_elm`
    runs with `:gauss2` covering inhomogeneous Dirichlet `Wave`, periodic and nonlinear Dirichlet
    `VectorWave`/`PeriodicVectorWave` (with Yoshida-4 spectral oracles), `SineGordon` kink,
    Hirota collision, and breather, periodic `LinearTransport`, and Airy (`:chebykan`) and
    periodic (`:fourier`, with Yoshida-4 oracle) `LinearLayer`.
  - `scripts/README.md` documents `SpatialELMAnsatz`, `InflowOutflow()`, and `--tag wave2_elm` in
    the `nonvlasov_benchmark.jl` entry.

- **Non-Vlasov physics and structure-preservation benchmark suite (`scripts/nonvlasov_benchmark.jl`,
  `scripts/physics_diagnostics.jl`, `scripts/spectral_oracles.jl`,
  `scripts/vftt_2d_resolution.jl`).** Adds an independent
  physics and geometric-structure benchmark harness for the six non-Vlasov problem families (`Wave`,
  `VectorWave`/`PeriodicVectorWave`, `SineGordon`, `LinearTransport`, `LinearLayer`, and
  `SeparableLagrangianPDEProblem`), kept separate from the existing benchmark matrix; wall-time
  and allocation measurements are not part of the suite; no package source or test file changes:
  - `scripts/spectral_oracles.jl` provides pure-`LinearAlgebra` fourth-order symplectic Yoshida-4
    spectral reference integrators (`yoshida4_periodic_1d`, `yoshida4_dirichlet_1d` via DST-I, and
    separable `yoshida4_periodic_2d`) for nonlinear and non-exact PDEs, with
    `selfcheck_spectral_oracles()` verifying closed-form solutions and a wrong-sign negative control.
    The driver measures each reference against a second one with twice the modes and half the time
    step, and archives the difference as `oracle_refinement_diff`.
  - `scripts/physics_diagnostics.jl` provides `energy_oscillation_and_drift`, problem-specific
    diagnostics for all six families (including exact `hirota_kink_antikink` and
    `sine_gordon_breather` solutions, Poynting and inhomogeneous momentum-balance checks, and
    grid-free `d`-dimensional `VariationalFTTAnsatz` contractions), raw and symmetrically
    diagonally equilibrated mass-matrix audits (`equilibrated_mass_audit`, supplying data for K131),
    canonical step-map extractors (`slab_step_map`, `mol_step_map`, `vftt_step_map`) with
    `time_reversibility_defect`, a non-symplectic `rk4_manifold_integrate` control on the identical
    reduced manifold, and `selfcheck_physics_diagnostics()` with failing negative controls.
  - `scripts/nonvlasov_benchmark.jl` drives `BoxScheme`, `TensorBSplineAnsatz`,
    `CoMovingSplineAnsatz`, `NestedSymbolicAnsatz` with `MethodOfLines`, and `VariationalFTTAnsatz`,
    plus the RK4 manifold control, across
    `--tag selfcheck|smoke|wave1|longtime|anchor_sweep|reversibility|all` (with `--problem`,
    `--method`, `--figures`, `--runs-dir`, and `--results-dir`), archiving into `runs/nonvlasov/`
    and writing Markdown summary tables (`summary_<tag>.md`) and `CairoMakie` figures
    (`energy_<tag>.pdf`, `anchor_bias_<tag>.pdf`) into `results/nonvlasov/`. Field errors against
    an exact solution or an oracle are taken at every stored time (maximum and final), and the
    table names their norm in the column `error kind` (`exact_max_abs`, `oracle_max_abs`,
    `oracle_rel_l2`) beside a column `ms residual`. For each `Wave`, `SineGordon` and
    `LinearTransport` case with an exact solution, each physics metric is archived on the exact
    solution as `<key>_exact`, so that a metric the solution itself moves is visible as such.
    `MethodOfLines` runs archive the energy of their midpoint traces at the midpoint times, as the
    `VariationalFTTAnsatz` runs do, and the RK4 control's energy is that of the same reduced
    Lagrangian. The driver exits 1 when any run's status is not `ok` (`unconverged`, or `failed`
    for a case that throws) and names those runs on stderr. A case whose registry entry expects
    another status (the keywords `expected` and `reason`) does not count: the driver lists it with
    its reason on stderr, the summary table marks its status `(expected)`, and the archive holds
    `expected_status` and `expected_reason`. The anchor sweep's three `MethodOfLines` cases at
    `μ ≤ 1e-6` (`anchor-airy-kinetic-mu0`, `anchor-airy-kinetic-mu1e-08`,
    `anchor-airy-kinetic-mu1e-06`) expect `unconverged`. A run whose status is not `ok` is left
    out of the figures. `scripts/Project.toml` adds `AbstractNeuralNetworks = "0.11"` for the
    benchmark's symbolic chains.
  - `scripts/vftt_2d_resolution.jl` splits the field error of the case `sep-2d-vftt-smoke` into
    three parts, at each `nq` it is given (default 24, 48, 96): the error of the tensor rule (the
    energy of the initial state on `nq` and on 256 nodes per axis), the time error of the midpoint
    rule (against an RK4 integration of the same reduced Lagrangian), and the error of the reduced
    model (both integrations against the spectral reference, whose own error it prints). On this
    tree (Julia 1.13.5), at `nq = 24` the rule's energy is 1.3 % off (0.466306 against 0.472397)
    and the field error at `t = 0.3` is 2.68; at `nq = 48` and `96` the rule is exact to six
    digits and the error is 1.73 for both integrators; the reference's own error is 4.1e-6. The
    case's tensor rule is therefore set to resolve its factors: `sep-2d-vftt-smoke` uses
    `nq = 48`.
  - `scripts/README.md` documents all four scripts.

- **1D2V Vlasov–Maxwell: `VlasovMaxwell1D2VProblem` and `VlasovMaxwellSplitting`.** The problem
  is the Weibel instability of two counter-streaming beams, Maxwellians that drift in `v_y` by
  `±v_beam`, periodic on `(0, 2π/k)`, with the keywords `k`, `v_beam`, `sigma` and `beta0` and the
  magnetic seed `B_z(x, 0) = beta0 cos(k x)`, in the units `q = +1`, `m = 1`, `c = 1`. The method
  holds `nmodes` Fourier modes of `A_y`, `E_y` and `E_x` and no grid, and loads `2 nx nv`
  particles by a four-fold symmetric quiet start, whose normal quantile is `-√2 erfcinv(2p)` with
  `erfcinv` of SpecialFunctions, now a direct dependency. `integrate(problem, method)` steps the
  symmetric splitting into the exact flows of `H_E`, `H_B`, `H_{p_y}` and `H_{p_x}`, whose current
  `J_x` is integrated exactly along each straight path, and returns the energy histories, the Gauss
  and `p_y` residuals, and the final particles. In `Float64`, the default problem over `(0, 35)`
  with `timestep = 0.1` and the default method grow the magnetic energy `31 487`-fold, keep the
  relative drift of the total energy at `1.29e-4`, the Gauss residual at `1.8e-15` and the `p_y`
  residual at `2.7e-15`. The test composes the package's sub-flows with a midpoint-current
  `H_{p_x}`, whose Gauss residual rises above `1e-5`. `Float32` runs stay `Float32`; `BigFloat`
  and `Float16` throw an `ArgumentError`, as does an invalid `timespan`, `timestep`, `k`, `sigma`,
  `v_beam` or `beta0`, in the keyword and in the positional constructors alike.

- **A hard-boundary spatial ELM ansatz (`SpatialELMAnsatz`) and the boundary kind
  `InflowOutflow()`.** `SpatialELMAnsatz(; xspan, nfeatures, features, x_boundary = Dirichlet(),
  time_scheme = :midpoint, ncells = 32, n = 4, seed = 1234, rtol)` expands each component on a
  slab in a time basis of `:midpoint`, `:gauss2` or `:newmark_beta16` times a fixed spatial basis:
  raw features of one of ten families (seven AbstractNeuralNetworks activations, `:periodic_rbf`,
  `:fourier`, `:chebykan`), shaped by the envelope of the boundary kind and orthonormalised by a
  weighted SVD that cuts at `max(rtol, min(q, nfeatures) eps(T)) σ₁`, with `q` the number of nodes
  and a floor that is the default cut of `LinearAlgebra.rank`, so `rtol = 0` keeps no round-off
  direction, followed by a weighted QR pass that makes `ΦᵀWΦ = I` hold
  to round-off, which the projection of the first slab's data relies on. A basis without a function
  (rank 0), as on a `Float32` span whose nodes coincide or a span whose weights underflow, throws an
  `ArgumentError` at construction. It pairs with `CoefficientRestriction` alone, refuses a
  `FitTo` guess when the integrator is built, imposes Dirichlet side data by a linear lift, and
  converges at the round-off bound of its residual.
  `InflowOutflow()` takes the transport density of `LinearTransport`, with the inflow end chosen by
  the sign of `c`; its two bases are cut to their common rank. The tests check the orthonormality
  of the basis, the basis against closed forms and ForwardDiff, the moving
  sine-Gordon kink, every family on the wave, the fourth-order `:gauss2` scheme, symplecticity and
  the discrete charge of the vector waves, a state-dependent negative control, the transported
  Gaussian for both signs of `c`, and record an equal-DOF comparison with a B-spline ansatz on the
  quadratic time basis.

- **`MethodOfLines`, the method of lines of a nested symbolic chain, with `NestedSymbolicAnsatz`
  and `fit_parameters`.** The field is `u(t, x) = chain(embed(x); θ(t))` for an
  AbstractNeuralNetworks chain, with the embedding of `Free()`, of `Dirichlet()` (a bubble that
  vanishes at both ends: the cache reads the problem's side data of `u` at every time
  `t₀ + n h`, `n = 0, …, ntime(problem)`, of the run, and throws an `ArgumentError` at the first
  time where it exceeds `√eps(T) max(1, max|u₀|)`) or of `Periodic()` (the
  features `cos kφ, sin kφ` of the keyword `modes`), and a composite Gauss rule of `ncells` cells
  and `nq` nodes over `quadrature_span`. `MethodOfLines(ansatz, θ⁰; anchor = :kinetic, μ = 0,
  gauge_check = true)` steps `θ` by the midpoint discrete action of the averaged Lagrangian, with
  the forcing and a kinetic or positional anchor of weight `μ` on the chain's nonlinear parameters,
  from the momentum of the least-squares initial velocity. Its default solver is GeometricSolvers'
  `Newton` with an LU solve and backtracking, at options of its own, `f_abstol = 8 eps(T)` in the
  max norm, `f_reltol = 0` and `x_reltol = 4 eps(T)`, in place of the default options of a
  `SpaceTimeMethod` without a round-off bound. The method has one (`has_roundoff_bound` is true):
  each step solves through `solve_bounded!` at its round-off bound from `step_residual_and_bound`,
  so that the stop scales with the state, and the record of `solve_stats` and the `stats` of
  `integrate` carry that bound of each step as `bounds`; the cache holds `bounds`, `roundoff_x` and
  `roundoff_b`. On the Airy layer
  scaled by `s = 1e4`, every step passes the residual test in 2–3 iterations, where all 20 steps
  stalled at the former `64 eps(T)` and `step_status` accepted them, in 3–7 iterations.
  GeometricSolvers reports a solve that stalls at the round-off of `θ`, its last step within the
  step test or of norm zero and its residual above `f_abstol`, as `STALLED`. Where that residual
  is at most the Frobenius norm of the step equation's Jacobian times the bound of the step test,
  the step returns the status with the code `SUCCESS`, so that the run accepts it under
  `on_failure = :error`; a stall farther from the root, as a line search that ends on a step of
  norm zero, and every other status go to the run as the solver returned them. With
  `gauge_check`, the cache throws an `ArgumentError` for a chain whose
  tangent map `∂u/∂θ` at the nodes of the rule and `θ⁰` has a nullity above zero. The check
  evaluates the map in `Float64`, scales each nonzero column to unit norm, and counts the singular
  values at most `1e-11` times the largest; a column scaling keeps the rank, so the verdict does
  not depend on the amplitude of the field or on the element type. A zero column, a parameter the
  field does not depend on, stays zero and counts as a gauge.
  `fit_parameters(ansatz, problem, start)` fits
  `θ⁰` to the initial data by GeometricSolvers' Gauss–Newton with Levenberg–Marquardt, on the
  variable projection of the chain's linear block where it has one. `energy_error` takes the method
  and its traces, with the anchor's energy, and so does `noether_charge`, which integrates its
  charge on the nodes and weights of the ansatz's rule, on the trace, which is the midpoint state of
  a step. On the sine-Gordon kink the relative discrete L² error of `u` at `t = 2`, against the
  exact kink on the 101 nodes of the problem's output grid, is `2.3e-12`, measured in `Float64` on
  Julia 1.13.5 for `SineGordon.problem(timespan = (0, 2), timestep = 0.05)`, with the chain
  `Affine(1, 1)`, `exp`, `4 atan` and a `Free()` ansatz of 64 cells × 6 nodes on
  `quadrature_span = (−16, 16)`, started at `[γ, 0]`. The method also reproduces the rotating wave
  of `PeriodicVectorWave` at second order, and it joins `QUALITY_METHODS` of the inference and JET
  checks.

- **`NestedSymbolicAnsatz(chain; …, derivatives = :forwarddiff)` selects how `MethodOfLines`
  takes the chain's first derivatives.** With `:forwarddiff`, the default, the values and the
  allocations of the method are unchanged, while the type `NestedSymbolicAnsatz` gains a fifth
  parameter `K` and the field `kernels`, whose type holds the selection: `Nothing` for
  `:forwarddiff`, the `ChainKernels` of the chain for `:symbolic`. The positional constructor takes
  seven arguments, and `show` ends with `, derivatives = :forwarddiff` or
  `, derivatives = :symbolic`. With
  `derivatives = :symbolic`, the constructor builds three kernels of SymbolicNeuralNetworks from
  `SymbolicNeuralNetwork(chain)` once, the chain's value and its derivatives in the input and in the
  flat parameters, and stores them in the ansatz; the method evaluates them at each node, with the
  chain rule of the embedding, for the node state, the tangent map, the gauge check and the initial
  velocity. Every higher derivative stays ForwardDiff's over them, and the round-off bound of a step
  evaluates them in `RunningError` arithmetic. Any other value of `derivatives` throws an
  `ArgumentError`, and a chain that SymbolicNeuralNetworks cannot trace, such as one that branches
  on its input or calls `mod2pi`, throws its error from the constructor. The two selections agree
  to round-off and never bit for bit: the node state and the tangent map agree within
  `1.07 eps(T) max|fd|` on the chains of the tests, in `Float64` and `Float32`
  (SymbolicNeuralNetworks 0.11.0, Julia 1.13.5). Outside the domain of a function of the chain the
  kernels return `NaN`, where ForwardDiff throws a `DomainError`. The
  kink, the rotating wave and the Airy layer run with `:symbolic` within the bounds of their
  ForwardDiff runs, and `QUALITY_METHODS` holds `"method of lines (symbolic)"`.
  `scripts/method_of_lines_derivatives.jl` measures, for each of the three cases and each selection,
  the build of the ansatz, the first call of `integrate` and the warm time per step, one fresh
  process per run. A chain with no parameters under `gauge_check = false` throws a `MethodError`
  in either selection, K175 in `KNOWN_ISSUES.md`.

- **The separable φ⁴ Klein–Gordon problem on a periodic box of any dimension
  (`SeparableLagrangianPDEProblem`) and the variational functional tensor train ansatz
  (`VariationalFTTAnsatz`).**
  The ansatz is a canonical sum of rank-one products of periodic Gaussian factors with one
  amplitude per rank. Its Lagrangian is contracted exactly, one axis at a time, so no grid of the
  whole box is formed. `integrate(problem, VariationalFTTAnsatz(q₀, q̇₀))` steps the
  midpoint discrete action with GeometricSolvers' `StationarityProblem` and `Newton`, and returns
  the times, the states, the momenta, the energy, the condition number of the mass matrix, the
  step residuals, the round-off `bound` of each step and `converged`, in `Float32` and `Float64`.
  Each solve stops on the max norm of `∂S/∂q_n + p_n` at `f_abstol = 8 eps(T)` raised by
  `β = eps(T) ‖m‖∞` at its guess, with the gradient of the action by ForwardDiff in `RunningError`
  arithmetic; a step converges where its residual is at most `8 eps(T) + β`, whatever the solver's
  return code, and `converged` is `false` where any step does not converge. This closes the known
  issue K132. The collision on the box `[0, 30]²` converges in `Float64` and `Float32`; at the
  former stop `512 eps(T)` it had 10 and 13 failed solves. A start with a degenerate mass matrix
  is refused; the keyword `inertia` regularises the widths and centres of a rank whose amplitude
  is zero, and not its amplitude, so two ranks of equal centres and widths stay degenerate.
  `energy_error` has a method for the result.

- **The zoom-composed ansatz (`ZoomComposedAnsatz`), and Dirichlet sides and a harmonic trap for
  `SeparableLagrangianPDEProblem`.** The problem takes `x_boundary = Periodic()` or
  `Dirichlet()`, and `trap`, one frequency `ω_μ ≥ 0` per axis, which adds
  `−½ Σ_μ (ω_μ² (x_μ − x̄_μ)² − c ω_μ) u²` to the density, centred on the box; the shift `c ω_μ`
  puts the ground level of `−c² ∂² + ω_μ² (x_μ − x̄_μ)²` on the line at zero, and on a side much
  longer than `√(c / ω_μ)` near zero. `parameters` returns `(c, m, β, trap)`; the defaults are the
  periodic box with no trap, so a problem built without the new keywords has the action it had.
  `integrate` and the helpers `vftt_lagrangian`, `vftt_field`, `vftt_mass_matrix` and `vftt_step`
  refuse a `VariationalFTTAnsatz` on a Dirichlet box or with a nonzero trap.
  `ZoomComposedAnsatz(q₀, q̇₀; nq, width, zoom_max = 0.82,
  inertia = 2e-3)` composes, on each axis of a Dirichlet box of one or two dimensions, a warp that
  fixes both sides and refines the resolution around a moving centre with a sine series in the
  reference coordinates; its state is the centre and the zoom parameter of each axis and the
  `M^d` coefficients. Its Lagrangian is the pullback of the density to the `nq^d` midpoint nodes,
  plus an inertia on the warp entries that keeps the mass matrix nonsingular where the field
  vanishes. `integrate(problem, ZoomComposedAnsatz(…))` steps it with the midpoint variational
  integrator of the tensor train, whose step, stop and run it shares, and returns its fields and
  `R_perp`, the normal-manifold residual of each state at the physical nodes, with the curvature
  of the field along the velocity. On the 1+1D packet of `M = 10`, `nq = 96` and 35 steps of
  `h = 0.04`, measured on Julia 1.13.5 in `Float64`: every step converges, the relative energy
  deviation stays below `1.4e-3`, the condition number of the mass matrix below `842`, and the
  relative L² error of the final field against a spectral Yoshida-4 reference of 96 modes is
  `0.085`, in `Float32` too; the 2+1D trapped pulse of `M = 7`, `nq = 28` and 25 steps gives
  `1.3e-3`, `718` and `0.180`. `energy_error` has a method for the result.

- **The classical Koopman–van Hove wavefunction of a 1D1V Vlasov–Poisson problem
  (`RationalChebyshevKvHAnsatz`).** `integrate(problem::LowVlasovProblem,
  RationalChebyshevKvHAnsatz(; Nx, Nv, Lv, Vc = Inf, vanhove = true))` steps the wavefunction
  `ψ = e^{i v² t/2} √(1 - y²) χ(t, x - vt, y)` on a Fourier × rational-Chebyshev basis in the
  sheared, phase-detrended frame by the implicit midpoint rule, each step a GeometricSolvers
  `Newton` with a `GMRES` on the ForwardDiff directional derivative of the residual. Here `t` is
  the time since the start of the run, `times[i] - times[1]` of the result: the start state is `χ`
  at `t = 0`, whatever the start `timespan(problem)[1]`. The
  Hamiltonian is the electrostatic energy of the density that keeps the van Hove cancellation
  identity, with no `1/v²` tail; the midpoint step is canonical, and it conserves the norm
  because that energy is invariant under a phase of `χ`. Its gradient is written by hand and is
  generic in the element type. The start is `|ψ₀|² = v⁻² ∫₀^v s f₀(x, s) ds` by an adaptive
  quadrature, and `vanhove = false` gives the Koopman–von Neumann density `|ψ|²` as a negative
  control. The run returns the electric, the windowed kinetic and the total energy, the norm, the
  residual of each step, the final state and `converged`, and `energy_error` has a method for it.
  The tests check the free streaming of the Landau start against its closed form, the gradient and
  its Jacobian against ForwardDiff, the canonical step and its norm, that a density term on the
  Nyquist mode leaves the energy unchanged, that a start at `t0 = 1` repeats the states of `t0 = 0`
  with `times` shifted by 1, weak Landau damping against the Strang-splitting reference of the
  tests to `T = 6` in `Float32` and `Float64`, and the negative control. The
  midpoint step conserves the norm and no energy, so the Landau test records the maximum relative
  deviation of the total energy, not bounds it: it is `9.03e-4` in `Float64` and `8.97e-4` in
  `Float32` at `Nx = 8`, `Nv = 64`, `Lv = 3.6`, `Vc = 7`, `h = 0.05` and `t ≤ 6`, and the test
  asserts it finite, because the deviation is not monotone in `Nv` or `Nx` (K142). Each step stops
  at the absolute `f_abstol = 8 eps(T)` in the max norm. A step converges where its max-norm
  residual is at most `8 eps(T) + β`, whatever the solver's return code, with the round-off bound
  `β = eps(T) ‖m‖∞` of the residual at the guess (`running_bound`), which `kvh_step` returns as
  `bound`; on a state above order one the solver's step test `x_reltol = 2 eps(T)` returns success
  above the stop (52 eps at `f₀` scaled by 1000), and the rule judges that residual by its bound.
  This closes the known issue K141. The bound judges and does not raise the stop: stopping at it
  moved the norm of the `Float32` Landau run (`Nx = 8`, `Nv = 64`, `t ≤ 6`) by `5.6e-3` against
  `3.3e-6`, and its energy deviation to `1.42e-2` against `8.97e-4`. The rounding and truncation
  tolerances are derived from their error sources. The
  comparisons with the Strang reference and between runs (relative error below 0.01 to `t = 4.5`
  and below 0.05 to `t = 6`, the ratio 0.35 against `Nv = 14`, the factor 6 against the KvN
  control) keep their bounds and record their measured values, because the run does not converge
  monotonically in `Nv` or `Nx` (K142). The ansatz is no `SpaceTimeAnsatz`, and `integrate` takes
  it directly.

  The field holds the modes `m ≥ 2`. At an even `Nx` the Nyquist mode `m = Nx ÷ 2 + 1` is excluded
  too, as the differentiation in `x` excludes it, because the grid holds no partner of it at `-k`:
  the electric energy, the Hamiltonian and its gradient leave it out. The constructor requires
  `Nx ≥ 3`, because `Nx = 2` holds the Nyquist mode alone and so no field; a smaller `Nx` throws
  `ArgumentError("Nx must be at least 3, got $Nx")`.

- **Two problems, `PeriodicVectorWave` and `LinearLayer`.** `PeriodicVectorWave` is the
  nonlinear wave of two components, `u_tt − c² u_xx + m² u + β|u|² u = 0`, on the periodic interval
  `[0, 2π]`, on the density of `VectorWave.vector_density`. Its `problem` is the rotating wave
  `a (cos φ, sin φ)`, `φ = k x − ω t`, `ω = frequency(params) = √(c²k² + m² + βa²)`, with its exact
  solution and the constant angular momentum `−2π a² ω`; its `prototype_problem` holds periodic
  initial data with no exact solution, and its side data throws an `ArgumentError`. `frequency`
  throws where `c²k² + m² + βa² ≤ 0`, and both constructors throw where `k` is not an integer.
  `LinearLayer` is the Klein–Gordon layer `u_tt − u_xx + (ω² + a²(z₂ + a x)) u = 0` on `[0, 1]`
  with the exact wave `Ai(z₂ + a x) cos(ω t)`, which vanishes at both ends; it was the test helper
  `linear_layer_problem` of `test/problems/space_dependent_and_periodic.jl`, with its Airy series
  `airy_ai_and_prime`, and that file now calls `LinearLayer.problem`. The exported
  `LinearLayer.airy_ai_and_prime(z)` returns `(Ai(z), Ai′(z))` from the Maclaurin series, accurate on
  `−4.1 ≤ z ≤ 2`, the layer's arguments and `z = 0` included: in `Float64` the absolute error is at
  most `10 eps` for `Ai` and `33 eps` for `Ai′`, measured on a grid of step `0.001` against MPFR.
  Outside that interval the error grows like `eps · Bi(|z|)/√3`, so `Ai` has a relative error of
  `1e-13` at `z = 3` and `6e-8` at `z = 6`.

- **Structural diagnostic audits (`symplecticity_defect`, `legendre_nondegeneracy`,
  `saddle_inf_sup`, `normal_manifold_residual`, `caustic_margin`, `gauge_nullity_audit`,
  `pareto_frontier_summary`) and `Diagnostics` Makie plotting recipes (`plot_pareto_frontier`,
  `plot_conditioning_history`, `plot_singular_spectrum`, `plot_vlasov_diagnostics`,
  `plot_symplecticity_audit`).**
  Adds seven pure `LinearAlgebra`, precision-generic (`Float32` and `Float64`) structural audits
  with scale-safe SVD pre-scaling, pure relative rank thresholds, and full input validation:
  4th-order Richardson canonical symplecticity checking, Legendre mass/pullback nondegeneracy,
  Babuška–Brezzi saddle-point inf-sup and reduced-operator conditioning, quadrature-weighted
  curvature-aware normal-manifold residual projection, generating-function caustic-margin auditing
  checking both determinant and minimum real eigenvalue sign, parameter-Jacobian gauge nullity and
  normalised singular spectrum, and deterministic `(dof, error, label)` Pareto frontier summaries.
  Adds five matching `Diagnostics` plotting recipes (direct and `AbstractDict` forms, registered
  in `Diagnostics.figures` under `"pareto"`, `"conditioning"`, `"spectrum"`, `"vlasov"`, and
  `"symplecticity"`) in the `MultisymplecticIntegratorsPlots` extension using `PLOT_THEME` with no
  per-plot style overrides, log-axis filtering of non-positive and non-finite points, and empty-axis
  legend omission.
- **1D1V, 2D2V, and 3D3V nonlinear Vlasov–Poisson Low Lagrangian flow-map variational slabs
  (`LowVlasovProblem`, `LowVlasov2DProblem`, `LowVlasov3DProblem`, `NonlinearVlasovPoisson`,
  `LowFlowMapAnsatz`, `LowFlowMap2DAnsatz`, `LowFlowMap3DAnsatz`, `LowVariationalCoupling`).**
  Implements Low's (1958) Lagrangian action with 1D, 2D, and 3D tensor periodic `SimpleSplines`
  B-spline base potentials (`UniformMesh` and `GeneralMesh`, degree ≥ 2; exact Kronecker
  eigenbasis 2D and 3D Poisson solvers), deterministic tensor-midpoint, reflection-paired
  2D/4D/6D Halton (`seeding = :halton`), and 3D3V quiet-start hybrid (`seeding = :hybrid`,
  deterministic 3D spatial midpoint × reflection-paired 3D Halton velocity) phase-space
  characteristics with optional smooth core-concentrating `velocity_stretch`, an optional uniform
  external out-of-plane magnetic field `B0` on the 2D2V slab only (`LowVlasov2DProblem(; B0)` and
  the 2D2V presets, with exact closed-form Cayley/Gauss Lorentz velocity updates; the 1D1V and
  3D3V slabs have no `B0`), the preset `NonlinearVlasovPoisson.bernstein_2d`, and three variational
  time schemes in `Float32` and `Float64`. On all three slabs a `velocity_stretch` whose `sinh`
  overflows the element type is rejected with an `ArgumentError`. The quadrature node count `n`
  defaults to `degree + 1` on all three slabs. The 1D1V slab requires `n ≥ degree`, so that the
  stiffness matrix and the electric field energy are integrated exactly; the 2D2V and 3D3V slabs
  require `n ≥ degree + 1` per axis, because their field energy also uses the mass matrices, whose
  degree-2d integrand is exact only for `n ≥ d + 1`. The schemes are `scheme = :midpoint`; exact
  cell-split Gauss–Legendre `:energy_conserving`, which conserves total energy and the discrete
  Gauss law to machine precision, for arbitrary `B0` on the 2D2V slab, once its per-step
  fixed-point iteration converges, at any spline `degree ≥ 2`, though a large time step can keep
  the iteration from converging; and 2-stage symplectic `:gauss4`, which is 4th-order only for
  spline `degree ≥ 5` (lower degrees show knot-crossing order reduction). On every slab, all three
  schemes stop their fixed-point iteration on the change of the displacement from the step's start
  position, so the default `tol = 100 * eps(T)` is also met on an `xspan` far from the origin. On
  the 2D2V slab this stop includes the Lorentz solve, so it holds for `B0 ≠ 0` too.
- **Converged reference traces of the two-stream and the bump-on-tail instability, beside that of
  strong Landau damping.** `test/helpers/low_two_stream_reference.jl` and
  `test/helpers/low_bump_on_tail_reference.jl` hold the field energy at `t = 0, 0.1, …, 40`, and
  each stored trace, that of Landau damping included, holds the differences between three grids in
  each of `dt`, `Nv` and `Nx`. `test/helpers/low_reference_cases.jl` defines the three cases. The
  tests compare the 1D1V Low slab with both new traces, and the growth rate of a run of small
  amplitude with the root of the dispersion relation. `scripts/low_vlasov_references.jl` replaces
  `scripts/low_landau_reference.jl`: it takes a mode and a case, and writes no trace where the two
  finer grids of a direction differ by 1e-2 or more. Its position-Verlet control changes the step
  that a run calls; the control of the replaced script redefined a method that no run called, so
  its table repeated the errors of the shipped slab. The script now throws where the two traces
  are equal.
- **1D1V Fourier-field particle integrators of a `LowVlasovProblem` with no phase-space grid
  (`GeneratingFunctionVlasovAnsatz`, `HaltonSampler`, `QuietStartSampler`, `sample_particles`,
  `ComposedFlowMapVlasov`, `PoincareGeneratingVlasov`, `Type2GeneratingVlasov`).** The ansatz puts
  the potential on `nmodes` Fourier modes and the distribution on a frozen particle quadrature
  from a sampler: the reflection-paired `HaltonSampler` or the stratified `QuietStartSampler`, each
  with a normal velocity proposal centred at the midpoint of `vspan` and weights `f₀ / g` read at
  each node and scaled to sum to the length of `xspan`. The inverse normal CDF of the proposal is
  `-√2 erfcinv(2p)`, so `SpecialFunctions = "2.2"` is a direct dependency. A node outside `vspan`
  is refused, not clipped; so is a node count past `typemax(Int)` (`2 npairs` of the
  `HaltonSampler`, `nx nv` of the `QuietStartSampler`), and `integrate` refuses sampled vectors
  that are empty or of unequal length, each with an `ArgumentError`. The three couplings pair with
  this ansatz alone, as
  `SpaceTimeGalerkin(ansatz, coupling)`; each step attempts to solve the slab's Fourier
  coefficients for the midpoint Gauss law with GeometricSolvers' `Newton` (`LUFactorization`,
  `Backtracking`, a ForwardDiff Jacobian) and moves the particles by a kick-drift-kick composition
  of shears, by the Poincaré generating function of order 2 or 4
  (`PoincareGeneratingVlasov(; order)`), or by the type-2 generating function. A solve that does
  not converge, whether it reaches `max_iterations` or GeometricSolvers ends it with `STALLED`
  when a Newton step falls below its relative step tolerance before the residual test holds, sets
  the `converged` of the result to `false`; the run warns and goes on, or throws with
  `on_failure = :error`. Check `gauss_residual` where the residual matters. `integrate` returns
  the energy, momentum and Gauss-residual histories, the coefficients of every step, the final
  particles, and the smallest caustic margin of the particle steps, `det(I - (h/2) J H_G)` for the
  Poincaré couplings, as `min_caustic` and `caustic_free`; a step across a caustic is reported, not
  refused, but `Type2GeneratingVlasov`
  refuses a step whose Jacobian determinant `1 + (h²/2) φ''(xₙ)` is zero or not finite at the
  field that moves the particles, after the field solve, with an `ArgumentError`. Inside the field
  solve, a trial field at which a Type-2 step is singular or not finite gives a `NaN` residual, so
  GeometricSolvers' line search backtracks from it; when the Poisson guess `P(Xₙ)` itself gives
  one, so that the solve ends `NONFINITE` at 0 iterations, the step solves again from the zero
  field, where every Type-2 determinant is 1. A slab whose guess is singular but that has a
  regular root is therefore solved, not refused: one particle with `(x, v, w) = (0, π + 1, 2π)`
  on `xspan = (0, 2π)`, one mode, `h = 1`, reaches the field `(a₁, b₁) = (0, 2)`. The potential `φ` of these couplings is `-ϕ` of the Low
  problems. The methods
  run in `Float32` and `Float64`; a `BigFloat` problem is refused.
  On strong Landau damping (`alpha = 0.25`, 3000 Halton particles, 6 modes, `h = 0.1` to
  `t = 15`) the relative energy drift of the four couplings is between `7.3e-5` and `2.8e-4`, and
  the electric energy is within `0.019` (relative 2-norm) of a Fourier–Fourier Strang-splitting
  reference.
- **2D2V and 3D3V Fourier-field particle integrators with no phase-space grid
  (`GeneratingFunctionVlasovAnsatz(; modes)`, `sample_particles` and `integrate` on a
  `LowVlasov2DProblem` or a `LowVlasov3DProblem`).** `ComposedFlowMapVlasov` and
  `PoincareGeneratingVlasov(order = 2)` run on a `LowVlasov2DProblem` with `B0 == 0` and on a
  `LowVlasov3DProblem`, on the potential `Σ_m a_m cos(k_m · (x - x_a)) + b_m sin(k_m · (x - x_a))`
  of integer wavevector modes. The ansatz takes the new keyword `modes`, a vector of integer
  tuples in the order of the coefficients; `nmodes` and `modes` both default to `nothing`, a 1D
  problem still takes six modes by default, and a problem in `d > 1` takes the half ball `|m|² ≤ 4`
  (6 modes in 2D, 16 in 3D). The `HaltonSampler` places `2^d` velocity reflections of each base
  node, so `N = 2^d npairs`, and for an `f₀` that is even in each velocity component about
  `v_c = 0` the initial momentum cancels in each component up to rounding;
  `positions` and `velocities` are `d × N` matrices and `momentum` a `d × (nsteps + 1)` matrix. A
  2D problem with `B0 != 0`, `order = 4`, `nmodes` in `d > 1`, modes of the wrong length, a zero,
  repeated or opposite mode, both keywords together and a `QuietStartSampler` in `d > 1` are
  refused with an `ArgumentError`; `Type2GeneratingVlasov` has no method there. On oblique Landau
  damping with `|k| = 0.5` and `alpha = 0.25`, the electric energy per unit volume is within
  `0.039` (2D, 6000 particles, default modes, to `t = 12`) and `0.066` (3D, 8640 particles, 8
  modes, to `t = 10`) (relative 2-norm) of the 1D Strang-splitting reference. The
  particle-independent memory of one 3D step stays below the 64 KiB that a test allows, where a
  grid of 8 points per phase-space dimension takes 2 MiB.
- **2+1D (`t + x + v`) fibred variational slab for linearised split-parity Vlasov–Poisson
  (`FibredLagrangianProblem`, `LinearisedParityVlasov`, `FibredSpaceTimeAnsatz`,
  `FibredSchurCoupling`, `resonant_velocity_mesh`, `vspan`).** Implements periodic-in-`x` ×
  velocity-fibre B-spline discretisations (uniform, resonant-graded via `GeneralMesh`, and
  low-rank `v²`-Krylov Galerkin subspaces) with exact base-potential Poisson Schur elimination,
  machine-precision discrete Gauss law on neutral data, and discrete Fowler–Kruskal–Oberman
  free-energy conservation for both monotone Maxwellian Landau damping and pole-free indefinite
  two-stream equilibria in `Float32` and `Float64`. The constant spatial mode (`λ = 0`) is part of
  the time step: its potential is zero by the zero-mean condition, its fibre streams freely, and
  its kinetic part enters `free_energy`. The reported `gauss_residual` is the Poisson residual
  `|λ_m ϕ̂_m + ⟨1, p̂_m⟩|` evaluated from the momentum over all modes, not a re-evaluation of the
  equation that defines `ϕ̂`; on the constant mode it is the net charge `|⟨1, p̂⟩|`, so non-neutral
  data shows up in it instead of being hidden.
- **Co-moving periodic B-spline ansatz (`CoMovingSplineAnsatz`).** Implements a variational
  co-moving periodic B-spline slab `u(t̂, x) = ∑ c_{k,j} φ_k(t̂) B_j(x - s(t̂))` with collective
  translation `s(t̂)` and knot-aligned periodic Gauss quadrature, solved by truncated-SVD `Newton`
  in `Float32` and `Float64`. It pairs only with `CoefficientRestriction()`; the weak couplings,
  `HardConstraintLifting` and `FixedBoundary` are refused. It supports only unforced problems with
  translation-invariant densities (parameters without an `:x` key); `check_ansatz` refuses
  space-dependent densities and forced problems. The solution on `xgrid(problem)` is the physical
  field, but the trace of a step (the `traces` of `integrate`) is stored in the co-moving frame: its
  value at a node ξ of `space_quadrature_nodes` belongs to the physical point ξ + s_top (mod L),
  where `s_top` is the shift at the top of the slab. The trace holds these points in its entry `x`.
- **Local discrete multisymplectic 2-form residual diagnostic (`multisymplectic_residual`).**
  Computes the per-box conservation-law residual `δₜω + δₓκ` for two tangent solutions of the
  linearised `BoxScheme` step (single-step, explicit top-tangent, and multi-step `traces`
  overloads), supporting scalar, coupled vector, and space-dependent Lagrangian densities. The
  tangent propagation assumes the boundary conditions the docstring states. The 6-argument and
  `traces` forms check the linearisation of the step, not that `state1` solves it, and the
  8-argument form, which takes the tangents directly, does not read `state0` or `state1`.
- **Space-dependent Lagrangian densities via `point_parameters(params, x)`.** Densities whose
  parameter `NamedTuple` carries key `:x` receive the local quadrature or box coordinate across
  `density_derivatives!`, `momentum_load!`, `flux_load!`, `box_residual!`, `energy_error`, and
  `FixedBoundary`, with zero overhead when `:x` is absent. The box scheme takes a space-dependent
  potential `V(u, x)` but not a space-dependent kinetic part: when the parameters read `x`, its
  class check runs every shape probe of the density at every box centre, and refuses a density whose
  `λ` or `λc²` differs between centres, or whose `∂L/∂v` or `∂L/∂w` leaves the class at any one of
  them, with an `ArgumentError` that names the centre.
- **Arbitrary spatial `SimpleSplines.Mesh` on `TensorBSplineAnsatz`.** `TensorBSplineAnsatz` accepts
  an optional `xmesh::Union{Nothing, SimpleSplines.Mesh}` keyword (`UniformMesh`, `GeneralMesh`,
  `GradedMesh`), validates its endpoints and cell count against `xspan` and `ncells`, and supports
  `x_boundary = Periodic()` end-to-end with `CoefficientRestriction()`.
- **A GeometricSolvers method solves the steps of every family.** `integrate(problem, method;
  solver = GeometricSolvers.Newton())`, or any other `GeometricSolvers.NonlinearMethod`, solves each
  step through the GeometricSolvers extension of GeometricIntegratorsBase, so the bounds rise to
  `GeometricSolvers = "0.1.5"` and `GeometricIntegratorsBase = "0.7.4"`, whose contract accepts a
  GeometricSolvers method as a `default_solver` (both bounds rise again in the entry *The package
  runs on GeometricIntegratorsBase 0.8*). GeometricSolvers' `Newton` is the default of every
  family (Breaking Changes). The slab integrator and
  the box scheme record the solve's `iterations`, its `fnorm` as the residual, and the norm of the
  residual at the step's guess, evaluated once before the solve, as the initial residual; a solve
  that eliminates a block reports the norm of its outer equations as `fnorm`, so its residual is the
  whole system's norm, evaluated once at the iterate it returns. The step's
  verdict is `step_converged` on these norms, not GeometricSolvers' return code. A fixed-boundary
  network solves at its family's options and cap of 300 iterations. The options
  `regularization_factor` and `verbosity` are refused with GeometricIntegratorsBase's
  `ArgumentError` when the integrator is built, as is `linear_solver_method` with a
  GeometricSolvers method other than `Newton`; a
  `GeometricSolvers.Newton` takes a GeometricSolvers linear method there as its `linsolve`. A
  solve that returns `NONFINITE` or `SINGULAR` ends the run as a failed
  nonlinear solve does. A guess whose residual's sum of squares overflows is solved and recorded
  with finite norms, where SimpleSolvers' norm was `Inf`. Such a step is recorded as converged under
  the package's relative rule `residual ≤ f_abstol + f_reltol · r₀`: its residual is the round-off
  of one Newton step at the scale of the guess, far below `f_reltol · r₀`. A step that ends at
  `MAXITERS`, `STALLED` or `LINESEARCH_FAILED` can warn twice (K97).
  `test/integration/geometric_solvers.jl` and two testsets of
  `test/couplings/fixed_boundary_steps.jl` test the path.

- **The problem layer.** `LagrangianDensity` builds `∂L/∂u`, `∂L/∂v` and `∂L/∂w` once with
  `Symbolics.build_function`, so an evaluation is a Julia call and not a re-derivation.
  `LagrangianPDEProblem{T}` holds its spans at the element type, passes its parameters to the
  initial, side and exact functions, and states its state as a `GeometricBase.State` of algebraic
  variables, so neither `_state` nor `_vectorfield` is pirated. The field data is in four places:
  `ics_function(x, params) -> (u, v, w)` of `length(x) × D` matrices, which the constructor checks
  against the grid and `D`; `bcs_function(t, params) -> (left, right)` of `D`-vectors at one time,
  which `field_side_data(solutions, t, params, D, xspan)` builds; the optional
  `solutions = (u, v, w)` of `(t, x, params)` functions, which return a `D`-vector at a point and
  the component-major `D * length(x)` vector at a grid, so `Base.return_types` on `solutions.u` is
  `Vector{T}` rather than a union (K11); and the output grid `xgrid(problem)`, the range
  `range(xspan[1], xspan[2]; length = n)` with `n = round(Int, Δx / xstep) + 1`, so the grid ends on
  the end of the span and a step that divides the span builds (K29), where the constructor refuses
  an `xstep` that leaves fewer than two points. The grid is the problem's alone: the package has no
  second grid helper beside it, so the integrator and its callers report on the one grid (K20).
  `ntime(problem)` is the number of steps a `GeometricSolution` of the problem holds (K28), and
  `slab_start(problem, sol) = first(sol.t) - timestep(problem)` is the one spelling of a slab's start
  time.
- **`Wave`, `VectorWave`, `SineGordon` and `LinearTransport`.** The scalar and vector wave
  equations, the sine-Gordon kink and the transport of a Gaussian, each with its closed-form exact
  solution and its parameters. `Wave.problem` is massless: its density `L = ½v² − ½c²w²` has the
  standing wave as exact solution, and the mass `m` and the coupling `β` are keywords of
  `Wave.density` alone. `Wave` takes the keyword `D`. `VectorWave.problem` takes one amplitude per
  component in each of `A1`, `A2`, `B1` and `B2`, so its parameters are `(c, l, A1, A2, B1, B2)`
  and `D` is the number of entries; `VectorWave.component_parameters(params, i)` gives component
  `i` its `Wave` parameters. The default parameters give the two components different phases, so
  the angular momentum `J` of the exact solution is not zero. The exact solution of the vector
  problem is that of the uncoupled equations. The vector density couples the components through
  the quartic term `−¼β|u|⁴`, which keeps it invariant under a rotation of `(u, v, w)` for any
  `β`, so `J` is conserved by the coupled equations too.
  `VectorWave` carries the angular momentum `J` as the conserved diagnostic of the vector case.
  `VectorWave.density` is the scalar density of one component and takes the mass `m` only;
  `vector_density(; params, D, m, β)` carries the coupling. `Wave.problem`, `SineGordon.problem`
  and `LinearTransport.problem` convert their parameters to `T`, as `VectorWave.problem` does, so a
  problem of `Float32` evaluates its density and energy in `Float32`.
- **The first integrator family returns: the space-time Galerkin slab core.**
  `SpaceTimeGalerkin{A, C, G} <: SpaceTimeMethod` holds a tensor B-spline ansatz, a coupling of
  consecutive slabs and an initial guess, and one step of it solves one slab.
  `TensorBSplineAnsatz`, on `SimpleSplines`, is a clamped B-spline basis in `t̂ ∈ [0, 1]` and a
  B-spline basis in `x`, each of given degree and cell count — a number for both directions or a
  `(time, space)` tuple — and the space basis is recombined to a homogeneous `Dirichlet` value or
  left `Free()`, the natural condition. A Gauss rule per cell integrates the products of the basis
  functions and of their first derivatives exactly. It counts the degree, as `SimpleSplines` does,
  not the order: a basis of order `k` is one of degree `k - 1`, and both degrees are at least 1.
  `CoefficientRestriction` makes the previous slab's top coefficient row the bottom datum of the
  next slab, and reads the momentum flux off the row that slab already computed, so no flux is
  re-integrated from a trace and the top of a slab is measured rather than imposed. The unknown of
  a step is the coefficient array of the slab: the bottom row of the time direction is the
  coupling's datum, and the other `Nt - 1` rows of each space function and component are
  determined by the interior weak Euler–Lagrange form of `src/core/weak_form.jl`, tested against
  the basis functions that vanish at the top. That is a nonlinear system of `(Nt - 1) * Nx * D`
  equations, which the `SimpleSolvers` Newton solver solves; the cache keeps each step's iterate
  count, its final residual `‖F(x)‖₂`, its initial residual `r₀ = ‖F(x₀)‖₂` and whether it
  converged, beside the top trace at the nodes of the space quadrature. The initial-guess
  interface of `src/initial_guess/` fills the solver's vector before a step: `Continuation()`, the
  default, carries the previous slab's top row into every row of the new slab;
  `FitTo(target; method = nothing)` fits the ansatz to `InitialCondition()`, to `PreviousSlab()`
  — the polynomial piece of the top time cell expanded about its top, so a quadratic field
  continues as the same quadratic — to
  `ExactSolution()` or to a `TargetFunction(f)`, with `Projection()` where the ansatz names no fit
  of its own, and a user-defined target or fit method is one method of `evaluate!` or `fit!`. Four
  refusals are `ArgumentError`s at construction: `FitTo(ExactSolution())` on a problem with no
  exact solution, `Projection()` on an ansatz that is not linear in its coefficients, an ansatz of
  another element type than the problem's, and an ansatz on another space interval than the
  problem's. `LagrangianPDEProblem` takes any density with the density protocol — a callable
  `L(u, v, w, params)` and a `derivatives` method — not a
  `LagrangianDensity` alone, so the density built by `VectorWave.vector_density`, which couples the
  components, reaches a problem; the problem's parameters default to the density's own `params`
  field where it has one. `Project.toml` gains `SimpleSplines` (compat `0.3.4`), `SimpleSolvers`
  (compat `0.14.1`), `LinearAlgebra` and `SparseArrays` (compat `1`). Three new test files — the tensor B-spline
  ansatz, the coefficient restriction and the initial guess — join the `core` group, with
  `test/helpers/fem_stencil.jl`, an independent FEM stencil oracle for the assembly. The §A
  oracle, `test/helpers/reference_values.jl`, which part C's test-tree commit had removed, is back
  in the tree byte for byte from `ed13663` (K18), and the three new tests read it.
- **The slab core reaches its ansatz and its coupling through one seam.** The cache holds an
  ansatz block, `TensorBSplineSlab` for the B-spline ansatz, with the coefficient array, the tables
  of the slab's quadrature and the evaluation of the top of the slab, and a coupling block that
  carries its coupling: `NoCouplingData`, `RestrictionData` with the restriction's bottom row and
  momentum load, or `MultiplierData`. Every function of a coupling that runs within a step
  dispatches on its block. Every coupling declares its own `free_rows`, and `coupling_term!` has no
  default, so a coupling that implements neither is refused with a `MethodError` that names the
  function. A coupling may transform the field through `transform_field!`, which the core applies
  in the residual, the trace and the solution. The trace and the solution come from one evaluation
  of the top of the slab. The manual's page *The slab seam* states the roles of the ansatz, the
  coupling and the guess, what each keeps in the cache, and the functions of the seam.
- **`integrate` returns `(; solution, traces, stats)`.** The solution on the output grid, per step
  the top trace at the nodes of the space quadrature, where the energy diagnostics integrate it,
  and `stats = (; iterations, residuals, initial_residuals, bounds, converged)`, the record of each
  step's Newton solve, with one entry per stored trace. A step has converged when its residual is
  at most `f_abstol + f_reltol · r₀ + β`, with the tolerances of the integrator's own solver
  options and `β` the round-off bound of a method that has one, and zero for any other; the term
  in `r₀` counts only for a finite `r₀`, so a residual that is not finite never converges. A step
  that has not converged warns with `on_failure = :warn`, the default, and throws with
  `on_failure = :error`; both name the step, and another value of `on_failure` throws an
  `ArgumentError`. `integrate(integrator; on_failure)` takes the keyword itself, so a keyword call
  on an integrator no longer falls through to GeometricIntegratorsBase's `integrate`, which threw a
  `MethodError` for `Solution`. Any other keyword is refused with Julia's `MethodError` for an
  unsupported keyword. This closes the known issue K10. A method extends `solve_stats(cache)` to
  give the record. Every call starts a new run: the method's cache is reset first, so the first
  slab takes the problem's initial data and the steps a method records belong to that run alone.
  A step whose state holds a NaN ends the run with a warning: `traces` ends at that step, and the
  solution holds the NaN there. `SpaceTimeMethod` defaults to `NoExtrapolation()`, so the history
  states of the solution step hold the initial data.
- **The method, the ansatz and the three roles of an initial guess have abstract types of their
  own.** `SpaceTimeMethod <: GeometricMethod` is the supertype of `SpaceTimeGalerkin`, and
  `SpaceTimeAnsatz` is the supertype of `TensorBSplineAnsatz` alone, which is no
  `GeometricMethod` any more. `SlabInitialGuess` covers `Continuation` and `FitTo`;
  `InitialCondition`, `PreviousSlab`, `ExactSolution` and `TargetFunction` are `SlabTarget`s, and
  `Projection` is a `SlabFitMethod`. A value in the wrong role fails where it is given:
  `SpaceTimeGalerkin(ansatz; initial_guess = InitialCondition())`, `FitTo(Continuation())` and
  `FitTo(target; method = Continuation())` raise a `TypeError` or a `MethodError` at
  construction, where each failed with a `MethodError` at the first step. `SpaceTimeGalerkin` of
  a method and `integrate(problem, ansatz)` raise a named `ArgumentError`. A user-defined target
  subtypes `SlabTarget`, and a user-defined fit method `SlabFitMethod`, whose `fit!` takes the
  cache as a fifth argument. A `FitTo` guess allocates its sample and its fitted coefficients once
  per step, and `Projection()` is `SimpleSplines`' `l2_projection!`; the cache holds no scratch of
  the guess.
- **A failed nonlinear solve ends the run with a warning, as a NaN does.** When a slab's solve
  returns `NONFINITE` or `SINGULAR`, the run warns with the timestep and `integrate` returns the
  steps already taken: `traces` ends at the step before, and the solution is valid up to that step,
  its later entries not computed (the entry *The package runs on GeometricIntegratorsBase 0.8*).
  An exception that a step throws still propagates. This closes the known issue K17.
- **The suite is the standard layout**: `core` testsets for the problem layer and the shell,
  `Aqua.test_all` with no `broken` mark, and `test_explicit_imports`. This closes the known issues
  K1 (the broken marks), K2 (the stale bounds), K3 (`Plots` and the GUI packages in
  the test environment), K5 (the two files the formatter could not write), KI-2 (the unused test
  dependencies), KI-3 (the mark that asserts nothing) and KI-4 (the README and the manual saying
  the package does not load).
- **Continuous integration.** `.github/workflows/` holds three workflows, `CI.yml`, `Documenter.yml`
  and `TagBot.yml`.
- **A documentation build.** `docs/` holds `make.jl`, `Project.toml` and a manual, so
  `Documenter` has something to build and the doctest job has an environment. The page
  `docs/src/seam.md`, *The slab seam*, states the seam of the slab integrator and the action form
  that it admits. The library is split over eight pages, the core, the round-off bound, the ansatz
  families, the variational functional tensor train, the Koopman–van Hove wavefunction, the method
  of lines, the couplings and the problems, so that each stays below Documenter's 200 KiB
  `size_threshold`.
- **`test/runtests.jl` runs the test files in worker processes.** It has the parallel form of the
  Harness test layout: one table `TESTS`, group → label → path, which ParallelTestRunner runs
  with each file in a worker process, in a module of its own, with no retry;
  `test/Project.toml` bounds it at `ParallelTestRunner = "2.10"`. Group names in `ARGS`
  select groups, an argument that starts with `--`, such as `--jobs=4`, goes to the runner, an
  unknown group stops the run with an error, and empty `ARGS` runs every group that
  `test/ci-groups.toml` lists. The `core` group holds thirteen files: the Lagrangian density and
  Lagrangian problem tests, the linear transport and vector wave tests, the tensor B-spline ansatz,
  coefficient restriction, coupling seam and initial-guess tests, the integrator shell, archive and
  registry tests, the box scheme, and the diagnostics tests. The `quality` group holds the six
  files under `test/quality/` and the plotting test. `test/quality/inference.jl` is thus no `core`
  file, and the 60 s limit of a `core` file does not apply to it; this closes the known issue K69.
  The other groups are in the entry on the CI test groups.
- **Reference values of the integrators at `294f023`.** `scripts/reference_values.jl` runs every
  integrator family on short `Wave` and `SineGordon` cases and writes
  `test/helpers/reference_values.jl`. Two cases fail at `294f023`. The script does not run on this
  tree, the file it writes is back, restored byte for byte from `ed13663`, and the slab core's
  three new tests include it.
- **The two weak-multiplier couplings.** `WeakInitialCondition()` imposes a slab's initial condition
  weakly, with the multiplier as an unknown of the step, and
  `WeakInitialAndBoundaryConditions(; multiplier_basis = :bspline)` imposes the space boundary
  conditions at `x = a` and `x = b` weakly as well, from the problem's `bcs_function` at every node
  of the time rule. The multiplier of a slab's top surface is the momentum it hands on:
  `slab_bottom!` carries it into the datum of the next step, and `copy_internal_variables!` into
  the solution step's internal state, so the hook that issue #7 records as a no-op carries the
  coupling's own state. Both couplings take `multiplier_basis = :bspline`, the ansatz's own trace
  basis, or `:lagrange`, the nodal basis of the same space, and the second's bottom-surface
  multiplier set leaves out the two corner functions of the trace basis, where they would constrain
  the corners twice and leave the first slab rank deficient by two (§Audit 2.8). The first slab's
  bottom multiplier is the initial momentum read into the multiplier set by the
  quadrature-weighted `L²` projection, factorised once per cache (§Audit 5.4), its bottom load
  vector is cached once per step in `slab_bottom!`, and the multipliers of a step are guessed in
  `initial_guess!` rather than inside a residual evaluation (§Audit 2.2). The multiplier blocks of
  the `D > 1` case keep their components apart (§Audit 1.3). Each coupling accepts one space
  boundary condition and refuses the rest, naming the condition it needs and the one it got:
  `Dirichlet()` for `WeakInitialCondition` and `Free()` for `WeakInitialAndBoundaryConditions`. The
  two `Galerkin_Bspline_Integrator` entries of the reference values are unconverged solves of a
  singular layout, so the coupling that imposes the boundary conditions is compared with closed
  forms instead, and the one that imposes the initial condition alone is compared with a reference of
  its own: `WAVE_WEAK_INITIAL_CONDITION` in `test/helpers/weak_initial_condition_reference.jl`, which
  `scripts/weak_initial_condition_reference.jl` writes, with the commit, the Julia version, the
  `--check-bounds` flag and the dependency versions in its header. It is not the
  `WAVE_GALERKIN_DIRICHLET_BSPLINE` entry of `test/helpers/reference_values.jl`: that entry does not
  use the quadrature-weighted `L²` projection above, so its `u` differs from this coupling's solution
  by up to 1.18e-7 over the five steps and 21 grid nodes. The comparison keeps the bound
  `800 eps(T)`, 100 times the Newton tolerance `8 eps(T)`, in `Float64` and `Float32`, and
  `.JuliaFormatter.toml` ignores the generated file, as it does `reference_values.jl`;
  K21 and K22 record why the entries of the full-multiplier layout cannot serve as references.
- **The energy diagnostics.** `energy_density(density, u, v, w, params)` is the Hamiltonian density
  `v ∂L/∂v − L` of a Lagrangian density, built from the density's own derivative and value, so every
  problem the package integrates has a conserved quantity without a formula of its own. A density
  of one component at a time is applied to each component of the field, and a density that couples
  the components — `VectorWave.vector_density` for one — takes the vectors of a point and closes
  the product as their inner product. `energy_error(problem, method, traces)` integrates it over
  the space quadrature at the nodes the trace is stored on, taking the weights from the ansatz, and
  returns the relative deviation from the first stored step: one value per step, the first of which
  is zero. A first step whose energy vanishes falls back to the absolute deviation rather than a
  `NaN`, and a run that stored no trace raises an `ArgumentError`; so does a trace whose `u`, `v`
  and `w` hold different numbers of entries, or whose length is not a whole number of the field's
  components. `solution_data(problem, result)` is the plain `(t, x, u)` a figure is drawn from, so
  an archived run can be redrawn without a solution object tied to the version that built it.
- **The plotting extension.** The `Diagnostics` submodule holds the declarations of three figures —
  a space-time plot of a solution, the energy error of several runs over time on a logarithmic
  axis, and an animation of the field over the stored steps — together with the dispatcher that
  turns one archive into the figure its `"kind"` asks for, so a renderer needs no second registry of
  which experiment produces which picture. `using Makie`, or a backend such
  as `CairoMakie`, loads `MultisymplecticIntegratorsPlots`, which fills them in and applies one
  theme. The names live in a submodule rather than at the package's top level because
  `plot_solution` and `plot_energy_error` are names `GeometricProblems` already exports, and the
  extension therefore extends `Diagnostics.plot_solution` instead of shadowing it. Fonts, line
  widths and colours come from `Diagnostics.plot_theme()`, applied inside each figure method, so no
  figure sets a font, a line width or a colour of its own; the colour cycle is the colour-blind-safe
  palette Makie provides. The dependency is the weak dependency `Makie = "0.24"` with
  `[extensions] MultisymplecticIntegratorsPlots = "Makie"`, so a caller who loads no backend pays
  nothing for the layer.
- **`scripts/` is a project of its own.** It declares the packages its scripts use, with this
  package as a path source, so a script finds `JLD2` and `CairoMakie` where the package's own
  environment holds neither. `archives.jl` holds the two output directories, the option parser that
  refuses an unknown flag, and the writer and reader of the archive: one JLD2 file per run at
  `runs/<stem>.jld2`, with a `"kind"` and a stem that `store_run!` requires to be non-empty, not to
  start with a dot and to hold no path separator, and `load_runs()` reading the directory back, so
  a renderer needs no registry to know what an archive is, and the schema itself is stated in
  `scripts/README.md`. `experiments.jl` is the registry, which holds no family's entries and runs
  nothing on `include`; `run_family.jl` runs the smallest entry of the family it is named,
  `figures.jl` is the only place a figure is saved, and the energy scan, the phase-drift scan and
  the residual profile are carried against the merged family: the quadrature check that was a
  script is a test of the energy diagnostic, and the two scans and the profile are rewritten for
  the new constructors. `runs/` and `results/` are anchored in `.gitignore`. The archive test,
  `test/integration/archives.jl`, checks `atomic_write`, the stem refusal of `store_run!` and the
  dot-skip of `load_runs`; this closes the known issue K32. The registry test,
  `test/integration/registry.jl`, checks that a family registers once and that a stem names one
  entry across the registry.
- **The old `scripts/` are deleted (K6).** The drivers of the removed families stay reachable at
  `294f023`. The placeholder drivers of the network and symbolic families, which printed that the
  registry held no entry of their family and why, are deleted with them, so the registry holds
  `:spline` alone and a family without a model file is refused by name rather than driven.
- **The scripts are one append-only registry and one driver, and the plotting layer returns what it
  draws.** `scripts/experiments.jl` is the registry — `register_family!(name, entries; run)`,
  `family_entries` and `family_run` — and holds no family's entries: each family's entries and the
  `run` that turns one of them into an archive live in its own `scripts/<family>_model.jl`, and
  `spline_model.jl` registers `:spline`. A name already registered and a name the registry does not
  hold each raise an `ArgumentError` naming the family, so two model files that claim one name are
  reported rather than settled in favour of the later one. A stem that an entry of any registered
  family already holds raises an `ArgumentError` naming it, because a stem names one archive under
  `runs/` and a second run would replace the first. `scripts/run_family.jl` replaces
  `run_spline.jl`, `run_network.jl` and `run_symbolic.jl`, which are deleted: it includes every
  `*_model.jl` beside it in sorted order, takes the family name and then the stems of its entries,
  and returns 0 when every selected entry was archived and 1 when one failed. A run that throws is
  reported on stderr with its full backtrace, archives nothing, and makes the driver exit 1, so a
  failed family is distinguishable from one that ran. The file is includable — `exit(main(ARGS))`
  runs only under `PROGRAM_FILE` — so a caller can register a family of its own and run the real
  driver over it, which is what makes a new family a new file and no edit to the registry or the
  driver. Every file the scripts write goes through `atomic_write(write, path)`: a sibling temporary
  carrying the destination's extension — a rename within one file system, in the format a writer
  takes from the file name — renamed over the destination, and removed with the writer's exception
  rethrown when the writer fails, so `store_run!` and `figures.jl` leave an earlier file whole
  rather than truncated. The `"solution"` archive drops the four keys nothing read — `final_time`,
  `dimension`, `energy_t` and `energy_error` — and holds `kind`, `stem`, `label`, `problem_label`,
  `timestep`, `t`, `x` and `u`, whose row of the schema table in `scripts/README.md` is now the one
  statement of it; a run prints its own maximum energy error from its own series instead of
  archiving a copy that could only disagree with it. Two silent mistakes of the spline family now
  say what is wrong: `spline_method` raises an `ArgumentError` naming an unknown coupling symbol
  instead of silently running `:restriction`, and `phase_drift` measures at the last stored trace,
  `solution.t[length(result.traces)]`, raising an `ArgumentError` for a run that stored nothing, so
  a run that stopped early no longer reports a drift of 1.0.
  `Diagnostics.figures(data)` returns the `Figure` itself — one figure per archive, and a
  `D`-component solution as one figure of `D` panels — and names nothing, so `figures.jl` writes
  `results/<stem>.pdf` through `atomic_write`. `SolutionFields` and the extension's four
  "Implemented in the … extension" stub docstrings are gone, so each name has the one docstring of
  its declaration in `src/plots.jl`, and `draw_solution` no longer shadows Makie's `heatmap` with a
  local of that name. `title = nothing` takes the archive's heading and `title = ""` draws none, in
  the declarations of `plot_solution` and `plot_energy_error` and in their methods.
  `animate_solution` takes `title = nothing` as its default too, where `nothing` and `""` draw no
  heading before the time, and a given title is drawn before it. `plot_energy_error` adds a
  `Legend` only when it drew a series, so an all-zero error figure is
  drawn without one instead of throwing. In `src/diagnostics.jl` a node's `D` values are a static
  tuple rather than a heap `Vector`, so the energy of a vector trace builds no container per node,
  and `scripts/Project.toml` gains a `[compat]` entry for each of its remaining ten unbounded
  dependencies, so no package of the scripts' environment is unbounded.
- **A property suite over seeded generated problems** checks the slab core against an oracle that
  shares none of its code. `test/helpers/problem_generator.jl` draws 24 problems from a keyword
  RNG alone: `D = 1` and `D = 2`, potentials of degree 2, 3 and 4 with random coefficients, the
  rotation-invariant vector density, random wave speeds, timesteps, spans, start times, degrees,
  cell counts and Gauss counts, Noether problems and problems symmetric under `x ↦ a + b − x`.
  `test/helpers/action_oracle.jl` builds the discrete slab action from the density, the data
  functions and SimpleSplines' evaluation of the ansatz, with each coupling's terms and datums, and
  differentiates it with ForwardDiff. Six files under `test/verification/properties/`, in the
  group `verification`, assert in `Float64` and `Float32` the generator's
  controls and the oracle's independence, and under all three couplings: that `residual!` is the
  gradient of the action on the first and the second slab; that the solver's Jacobian equals central differences; that a linear density
  converges in at most two Newton iterations; that the rotation charge of a Noether problem is
  conserved; and that symmetric data give a symmetric top row and symmetric multipliers. The test
  environment adds `ForwardDiff`, `Random` and `SimpleSolvers`, and the `SimpleSplines` bound is
  `0.3.4`, the release whose mesh ends at `b` exactly and whose Greville nodes stay inside the span.
  This closes the known issue K18, whose fix had already landed.
- **`scripts/action_residual_spike.jl` measures the residual as the gradient of a discrete action.**
  It differentiates the property suite's slab action under `CoefficientRestriction` on `Wave` and
  `SineGordon`, checks the gradient against `residual!` and a block of the Hessian against the
  solver's Jacobian at each size, and then times both against the package's code, with ForwardDiff
  and with Enzyme (Mooncake where Enzyme fails), one fresh process per backend and problem.
  `--quick` and `--selfcheck` are its gate. The `scripts/` environment adds `BenchmarkTools`,
  `DifferentiationInterface`, `Enzyme`, `Mooncake`, `SimpleSolvers` and the packages of the two
  test helpers it includes.

- **Direct linear solve for linear densities, with a cached factorisation.** `SpaceTimeGalerkin`
  takes the keyword `linear_solver = false`. When `linear_solver = true`, `check_method` verifies
  that the ansatz is linear in its coefficients and that the problem's density is linear
  (`is_linear_density`, checked
  symbolically when `LagrangianDensity` is built and true for `VectorWave.VectorDensity` when
  `β == 0`), refusing a nonlinear ansatz or density with an `ArgumentError`. On the first step,
  `integrate_step!` evaluates the slab Jacobian and factorises it, and every step then solves from
  zero with that factorisation and takes one step of iterative refinement with it. The run
  factorises once (`factorisations(int) == 1`): a tensor ansatz holds no parameter fixed, so no
  guess moves one. The test that would factorise again at a step whose guess has moved
  the held parameters has no user left (K184).
  `stats.iterations` records 2 for each step. Over five slabs the deviation of the solution from
  the Newton solve is at most 9.5 eps(T) in `Float32` and 13.9 eps(T) in `Float64`.
- **One pointwise density-derivative path and a function barrier for the step loop.**
  `density_derivatives!`, `momentum_load!` and `flux_load!` each call `point_derivatives`,
  `WeakInitialCondition` and `WeakInitialAndBoundaryConditions` compute `bottom_load` once per step
  in `slab_bottom!`, and `VectorWave.derivatives(::VectorDensity, …)` returns `NTuple{D, T}` tuples
  on the stack rather than heap `Vector` comprehensions, so `residual!` allocates 0 bytes on
  `VectorWave` as well as `Wave`, closing K19. `integrate` delegates its step loop to
  `integrate_steps!`, where the solution, solution step, trace vector, integrator and cache have
  concrete types, closing K30.
- **The slab core sizes its system through the ansatz, and an ansatz keeps its fixed parameters
  across element types.** `nunknowns(ansatz, coupling, problem)` is the number of an ansatz's own
  unknowns of one slab and `slab_unknowns` the size of the whole system, which
  `total_free_coefficients` returns, so an ansatz that holds its unknowns as a parameter vector
  declares its own count. `copy_ansatz_data!` copies what an ansatz keeps outside the solver's
  vector — the parameters it holds fixed — from the cache of the problem's element type into the one
  the solver evaluates at, and `residual!` calls it beside `copy_coupling_data!`.
- **The fixed-boundary network, its coupling and Levenberg–Marquardt.** `FixedBoundaryNetwork` makes
  the configuration of one time level the parameter vector of a *spatial* network, carries the side
  data in the field itself and puts a tanh bubble on the slab, so a step solves for the next level's
  parameters and the bubble's and has no multiplier at all. `FixedBoundary` is its coupling: it
  carries the datum `(φ₀, p₀)`, hands on `∂S/∂φ₁`, and its `BubbleGreedy` fit starts a slab from a
  greedy dictionary of 2184 atoms. The bubble's hidden layer has two coordinate systems, `:abg` and
  the ridge chart `:tsr`, whose Jacobian is applied to the equations as well as to the unknowns.
  `Newton()` is the family's default solver, with the minimum-norm step of a pivoted QR cut at
  `1e-12` at `Float64` and `10 * eps(T)` at another element type, and `LevenbergMarquardt` — damped
  by a shift on the singular values, with the bubble's output weights eliminable by an inner Newton
  solve — is a solver a caller names. A step converges when
  `residual ≤ f_abstol + f_reltol · r₀ + β`, with `β` the round-off bound of its residual, by
  default at `f_abstol = 0` and the element type's own `f_reltol` at `Float64`, and at
  `f_abstol = 0`, `f_reltol = 0` and `min_iterations = 1` at `Float32`: the dead branch's twenty
  steps on `Wave` all reach it at `Float64`, and a live-branch row records its convergence flags
  and asserts none of them. `fixed_boundary_f_reltol(T)` is the one place that constant lives, at
  the two element types the family measured it for: a third type is refused, and a caller at such
  a type names its own `f_reltol`. A failed step is carried, with its statistics recorded, as
  every family's is.
  `ForwardDiff` (compat `0.10.36, 1`) joins `[deps]`, because the family differentiates the side
  data in `t`, the initial data's momentum on the level's parameters and the Jacobian of the
  Levenberg–Marquardt routines with it directly rather than through `SimpleSolvers`' re-export; the
  manifest already held it through `SimpleSolvers`, so the load gains no package.
- **`scripts/experiments.jl` registers the fixed-boundary family.** Thirty rows — `Wave` and
  `SineGordon` at three time steps, on the dead branch and on the four combinations of the bubble's
  form and its solve — and the two entries of the plateau probe, one of them at `Sx = 12`, `St = 16`
  and one at `BigFloat`. The plateau's
  numbers are recorded, never asserted. `run_family.jl fixed_boundary` without a stem runs the
  plateau's `Float64` entry, which the family names as its default, and not the `BigFloat` entry,
  which cannot run (K53 in `KNOWN_ISSUES.md`).
  The thirty rows are the matrix's: `:fixed_boundary_matrix`, below.
- **The hard-constraint lifting returns as `HardConstraintLifting` on a `TensorBSplineAnsatz`.**
  The coupling
  makes the field of a slab `P[N] + ℓ`: the transfinite projection of the ansatz's field that
  vanishes at the two ends of `xspan` and at the space nodes of the slab's bottom, plus the transfinite
  interpolant of the slab's data — the problem's `bcs_function` at the two ends, and the initial
  condition's bottom on the first slab and the previous slab's top afterwards. The boundary
  conditions are met exactly and the bottom datum at the space nodes of the ansatz's rule, as the
  linear blend of two nodes between them; the coupling carries no unknown of its own
  (`coupling_unknowns` is zero, `bottom_datum` is `nothing` and `coupling_term!` adds nothing), and
  the interior weak form alone is the residual. The corners are corrected by the term
  `ψ_L(x) * (1 - t̂)` at the left end and `ψ_R(x) * (1 - t̂)` at the right; a problem whose boundary
  function and initial condition disagree at a corner still runs, and the integrator warns once per
  corner when it is built. The coupling reads no exact solution: its sides are the boundary
  function and its bottom is the initial condition and then the previous top, so a problem built
  with `solutions = nothing` runs under it. As in the family it replaces, the slab carries no
  momentum between steps, which the manual's page on couplings states.
  The transform's `v` and `w` are the derivatives of the lifted `u` — its derivative in the
  normalised time over `h`, and its space derivative — which the testset "L1b the lifted field's
  derivatives are the derivatives of its value" checks against central differences of the
  transform's own field on linear data. A `TensorBSplineAnsatz` with `x_boundary = Dirichlet()`
  runs three steps with its boundary data in place; its rows are its own basis functions rather
  than the projected test functions, so the slab's residual is recorded, and K77 records that the
  steps do not converge on `Wave`. An ansatz of any other kind, and a coefficient basis that is
  free at the ends of `xspan`, are refused when the integrator is built rather than failing inside
  a step; the lifting takes no network.
  The lifted residual allocates, which the 0 bytes of the unlifted `residual!` under the pointwise
  bullet do not: the transform calls the problem's boundary function at every time node and builds
  scratch arrays. A warm `residual!` allocates 5440 B for
  `TensorBSplineAnsatz(degree = 2, ncells = (2, 5))` on `Wave` at `h = 0.05` (Julia 1.13.3,
  `--check-bounds=auto`, a fresh process, the minimum of five calls); the slab's cache lookup adds
  none of it. The entry on the lifting's stored buffers, under Changed, takes it to `0 B`.
  `transform_field!` gains the ansatz's block as an argument, so that a coupling whose transform
  depends on the field's parameters can read them; the slab core passes `c.ansatz` at both of its
  call sites, and `test/core/slab_integrator.jl`'s `Lifted` fixture takes the argument.
  `test/couplings/hard_constraint_lifting.jl` joins the `couplings` test group.
- **The benchmark matrix, with the Preissmann box scheme as its baseline.** The scripts' registry
  gains a second driver: `register_family!` takes `run` for the figure archives and `benchmark` for
  the matrix's rows, a row names its `method`, its `problem`, its `tag` and its `resolution` beside
  its stem and is refused without them, and `select_rows(; method, problem, tag)` returns the rows
  whose fields equal every filter given, in stem order, naming the filter that no row matches before
  any row runs. `scripts/run_benchmark.jl` runs a selection with one child Julia process per row, so
  that no row's compilation flatters the next one's time, and archives each row as
  `runs/<stem>.jld2` of the new `"benchmark"` kind: the solve's stats, the error, the energy drift,
  the rotation charge, the cost in scalar unknowns and the wall time of every stored step after the
  first, whose time is compilation, with the load average, the two thread counts, the Julia version
  and the `--check-bounds` setting beside them. A row that throws, and a row that ends on a step
  which did not converge, is archived with its status rather than dropped, so the comparison
  includes the methods that fail, and a problem without an exact solution is measured against its
  finest run. `scripts/benchmark.jl` writes one Markdown table per problem and final time, with the
  eight unconverged records of the old stack appended as historical rows and no family's oracle
  drawn from them. `scripts/spline_matrix_model.jl` registers 36 rows — the three couplings on the four example
  problems at three resolutions each — and `scripts/box_model.jl` the baseline's rows.
  `BoxScheme <: SpaceTimeMethod` is the Preissmann box scheme of the first-order form
  `K z_t + L z_x = ∇S(z)` of a density `λ(½|v|² − ½c²|w|² − V(u))` with `λ > 0`: `integrate`
  advances it like any other method, its observed order is 2 in the time step and in the space step,
  and it satisfies the discrete multisymplectic conservation law `δₜω + δₓκ = 0` per box. A density
  outside its class raises an `ArgumentError`, and the class is decided on the partial derivatives
  the density supplies rather than on the problem's type or its component count, so `SineGordon`'s
  `½(c v² − w²) − (1 − cos u)` is in it and `LinearTransport`'s doubled field is not. The package's
  diagnostics gain `solution_error(problem, result)`, the error of every stored step against the
  problem's exact solution and `nothing` where the problem has none, `noether_charge`, the rotation
  charge of a density with that symmetry and `nothing` for one without it,
  `energy_error(problem, ::BoxScheme, traces)` as the midpoint rule over the boxes of the output
  grid, and `benchmark_panels`, the data of the two comparison panels: the error of a run's last
  stored step against its cost and against its wall time, one series per method.
- **The fixed-boundary family's entries are rows of the matrix.** Its thirty matrix entries
  move to `:fixed_boundary_matrix` and keep their stems, so an archive of either driver names the
  same configuration; `:fixed_boundary` keeps the two plateau entries as runs. A fixed-boundary
  entry's `problem` is the symbol `:wave` or `:sine_gordon`, no
  longer the string `"wave"` or `"sinegordon"`; the stems keep the strings. A plateau entry names
  its branch's solve `solve`, as a row's `parameters` do, so `solver` is a row's solver method
  alone. `register_family!` takes a `default` stem, and `run_family.jl` without a stem runs
  `default_entry`: the entry the family names, else its cheapest. Every family's rows of one
  problem end at one time: the fixed-boundary rows, like the spline and box rows, end at
  `t = 0.2` (2, 4 and 8 steps). `figures.jl` and `benchmark_tables` group
  one problem's archives by the time of their last stored step, so that no panel and no table
  compares errors at two times; a table is named `<problem>-t<final time>.md`. Every row's problem
  and display name come from one map in `scripts/experiments.jl`: `matrix_problem` builds the
  problem a row names, over the matrix's time span `(0.0, 0.2)`, field span `(0.0, 1.0)` and space
  step `0.05` unless the family names its own, and refuses a problem its family does not take;
  `matrix_problem_label` gives the display name. The box, spline and
  fixed-boundary families build their rows' problems through it, which closes K57. Every new row is
  tagged `:matrix`, so the smoke gate runs none of them. The diagnostics gain
  `space_quadrature_weights` and `energy_error` for `FixedBoundaryNetwork`, read on its own space
  rule; `noether_charge` reaches it through the weights.
- **`LagrangianPDEProblem` takes a forcing.** The keyword `forcing = nothing` stores a
  `(t, x, params)` function, in a new last field with its own trailing type parameter, that returns
  the `D` components' values of a load at a point: a real number serves every component, a
  collection of `D` real numbers read by index, such as a vector or a tuple, gives one value per
  component. The load is added to `∂L/∂u`, so on a density
  `λ(½|v|² − ½c²|w|² − V(u))` the forced equation is `λ(u_tt − c² u_xx + V′(u)) = f`; the density
  is unchanged. The slab integrator adds it at every quadrature node of the slab, at the node's
  absolute time, in the residual and in the update, so the top row that `CoefficientRestriction`
  hands on carries it; the box scheme adds it at each box centre. The `Predictor()` target of the
  fixed-boundary network integrates the unforced equation, so its initial guess reads no forcing,
  and only the solved slab does. The forcing's values are converted to the problem's element
  type. The constructor reads the forcing once and throws an `ArgumentError` for
  any other value. Without a forcing the residual reads no time and every run gives the result it
  gave before. A non-finite forcing value is not guarded: no step converges, and
  `CoefficientRestriction` and the box scheme return the run's record, while the two weak couplings
  raise from the linear solve (known issue K63).
- **`test/verification/manufactured.jl` measures the orders of the B-spline couplings and the box
  scheme on a manufactured solution.** The quartic wave equation is forced so that
  `u*(t, x) = sin(πx) cos t + ½ sin(2πx) sin t` solves it, at `D = 1` and `D = 2`. The file asserts
  that every step converges and the observed orders within `0.1`: `p + 1` in `Δx` against `u*` and
  `2p` in `h` on the self-difference of the top traces for degrees `p = 1, 2` under
  `CoefficientRestriction`, `WeakInitialCondition` and `WeakInitialAndBoundaryConditions`, and 2 in
  `Δx` and 2 in `h` for the box scheme, with every slab run at `c·h/Δx ≤ 1`.
- **`test/verification/long_time_energy.jl` runs `Wave` over ten periods and below the slab's
  stability bound.** The largest energy error over the last period is at most twice the largest
  over the first under the three couplings and the box scheme; at `c·h/Δx = 0.9` the largest `L²`
  error of 80 steps is at most `1e-2` at degrees 1 and 2; the run at `c·h/Δx = 4` is recorded
  without a bound. The bound itself is the known issue K62. Both files run in the `verification`
  group, and write every error, order and ratio with `@info`.
- **Inference and JET checks of the Newton solve's two entry points.** `test/quality/inference.jl`
  asserts `@inferred residual!(b, x, sol, params, int)` and `@inferred cache(int, T)`, and
  `test/quality/jet.jl` asserts that `JET.report_opt` with
  `target_modules = (MultisymplecticIntegrators,)` reports nothing on either. Both run in the `quality`
  group over 80 entries, built in `test/helpers/quality_cases.jl`: six pairs of an
  ansatz and a coupling that `SpaceTimeGalerkin` accepts (the B-spline ansatz under each of its
  four couplings, and the fixed-boundary and the spatial ELM ansatz under their own),
  `BoxScheme()`, two `MethodOfLines` and a `TangentBubbleMethod`, in `Float64`
  and `Float32`, with `D = 1` and `D = 2`, unforced and forced. The unforced entries run on
  `Wave.problem` (`D = 1`) and `VectorWave.problem` (`D = 2`) with `sol = nothing`; the forced ones
  on the manufactured problem of `test/helpers/manufactured.jl`, whose forcing returns a real number
  at `D = 1` and one value per component at `D = 2`, with the current state of a solution step as
  `sol`, so that the forcing reads its time. The analysis of `cache` follows the cache's
  construction, so a runtime dispatch in a check that runs when the cache is built counts. JET
  analyses `cache(int, T)` as the integrator calls it, with `T` known at the call site, through
  `cache_at(int, Val(T))`. A reflection at `Type{T}` analyses, from Julia 1.14, a specialisation
  that no real call compiles (JuliaLang/julia#63965): on 1.14.0-beta1 it failed all 36 `cache`
  checks of the nine slab methods on the 40 unforced entries with runtime dispatches that the real
  call does not make (issue #74).
  The box scheme's `residual!` check is `@test_broken` on its 8 entries (2 element types × 2
  component counts × 2 forcings), for the findings of known issue K61, while its 8 `cache` checks
  are plain `@test`; `jet.jl` records one `@test_skip` on a Julia where JET does not run. JET
  `0.13` is a test dependency.
- **Every method type of the package keeps the contract of `GeometricBase.AbstractMethod`, and a
  test checks it.** `test/quality/interface.jl`, in the `quality` group, asserts that
  `GeometricBase.interface_violations` finds no entry on one instance of each concrete method type
  the package owns: every method of the inference and JET checks at `Float64` and `D = 1`,
  the B-spline ansatz under the coefficient restriction with `linear_solver = true`,
  `LevenbergMarquardt(variable_projection = true)`, and `T()` of each owned type with a
  constructor of no argument, which are `BoxScheme` and `LevenbergMarquardt`. The methods are
  built and never run. A second testset walks the subtypes of `AbstractMethod` and fails for a
  concrete type of the package that no instance covers. The `[compat]` floors of `Project.toml`
  and `scripts/Project.toml` rise to `GeometricBase = "0.15.5"`, whose `interface_violations`
  admits an `order` formula as a string on a method type, and `GeometricIntegratorsBase = "0.7.2"`,
  the first release with a method of `interface_violations` for `GeometricMethod`.
  `InteractiveUtils` joins `test/Project.toml` for `subtypes`.
- **`scripts/manual_verification.jl` writes the manual's convergence tables and its long-time energy
  figure into `docs/src/assets/`**, or into the directory of `--out`, so the docs build runs no
  sweep. `convergence_tables.md` holds one table per B-spline coupling and one for the box scheme,
  each row a ladder of `test/verification/manufactured.jl` with its errors or differences, its two
  observed orders and the expected order; `long_time_energy.svg` plots the relative energy error of
  the four ten-period runs of `test/verification/long_time_energy.jl`, and `long_time_energy.md` is
  its caption. Each table and the caption name the commit the script ran on and the Julia version,
  and the script refuses a tree whose `src/`, `test/helpers/` or script differ from that commit.
  The three files are committed.
- **The manual has a page for each integrator family, with examples that run at each docs
  build.** The B-spline family under its three couplings, with the direct linear solve and the
  stability bound `c·τ/Δx ≤ 1` (K62), and the lifting on a Dirichlet B-spline ansatz shown and not
  run, because its slab Jacobian is singular to round-off (K77); the fixed-boundary family; and
  the box scheme. Each example integrates `Wave` for two steps, and a method that may fail shows
  its stats. Three more pages: *The initial guess* runs the default, every target and every fit
  method and a user-defined target; *Verification* shows the committed convergence tables and the
  long-time energy figure and says why the fixed-boundary network has no table; *From the old
  stack* maps every feature of `294f023` to its test and its page. `docs/Project.toml` adds
  `SimpleSplines`, which the examples load. The "mid-rebuild" notes of `README.md` and the manual's
  index are gone.

### Changed

- **Standardised all test-suite allocation assertions on minimum-of-5 warm readings through
  `min_allocated` in `test/helpers/allocations.jl`.**
  - Updated `min_allocated(n::Int, f, args...; kw...)` in `test/helpers/allocations.jl` (default
    `n = 5`, after one warm-up call) to reject `n < 1` with `ArgumentError` before warm-up, added
    unit tests for `min_allocated` in `test/quality/allocations.jl`, and updated
    `bound_allocations` in `test/helpers/step_allocations.jl` to use `min_allocated` while keeping
    `later_step_allocations` over steps `2:end` (aggregated by `minimum` in `test/core/roundoff.jl`,
    and taking the per-step elementwise minimum across 5 runs in
    `test/couplings/fixed_boundary.jl`).
  - Converted all single-reading, local `min`, and bare `@allocated` assertions across 31 test
    files under `test/` (32 allocation-testing files in total, with
    `test/integration/unconverged_steps.jl` already using `min_allocated`), leaving `@allocated`
    only inside `test/helpers/allocations.jl` and `test/helpers/step_allocations.jl`, zero bare
    `@allocated` inside `@test`, and all `Base.JLOptions().check_bounds` guards intact.
- **Batched symbolic-kernel evaluation, hoisted unseeded `TangentBubbleMethod` node passes, and
  cached `RunningError` spatial node embeddings for `NestedSymbolicAnsatz`.**
  - `chain_kernels` wraps `SymbolicNeuralNetworks.build_nn_function` kernels in `_FlatKernel` so
    `MethodOfLines` and `TangentBubbleMethod` unflatten parameters once per chunk and evaluate all
    quadrature nodes in batched matrix calls instead of unflattening and allocating per node.
  - `TangentBubbleMethod` precomputes the unseeded endpoint's node values (`θₙ₊₁` for `Val(1)` and
    `Val(3)` across `residual!`, and `(θₙ, a)` for `Val(2)`) once before chunked gradient passes.
  - `Cache{RunningError{T}}` precomputes `node_embeddings` in `RunningError{T}` arithmetic
    (keeping `grid_embeddings` empty) so `roundoff_bound` reuses cached embeddings instead of
    recomputing trigonometric embeddings on every chunk pass.
- **Eliminated runtime allocations in `zoom_field`, `zoom_inverse`, and `zoom_map`, and reduced
  allocations in `vftt_step!` and `_zoom_perp`.**
  - `_build_vftt_stepper` preallocates a persistent `GeometricSolvers.NonlinearSolver`, AD
    configs, dual scratch buffers, and `RunningError` dual scratch buffers for `running_bound`.
    `vftt_step!` evaluates the round-off bound, step solve, and final residual/momentum (`p_{n+1}`)
    via buffered `_VFTTBottomAction` and `_VFTTTopAction` gradients instead of unbuffered
    `2n`-variable `VFTTAction` passes, reducing per-step allocations from ~9.4 MB (zoom 2D) and
    ~160 KB (VFTT 2D) to ~288–944 B for the returned `q_next`/`p_next` vectors and solver
    wrappers.
  - `zoom_map`, `zoom_inverse`, and `zoom_field` use a stack-allocated `_ZoomGeometry` instead of
    rebuilding `vftt_model` quadrature tables, and `_zoom_value` evaluates the 1D and 2D sine
    series without temporary basis vectors (0 B allocated).
  - `_zoom_perp` reuses a `_ZoomPerpWorkspace` across `vftt_run` and evaluates `a_curv` via
    separable 1D nested `ForwardDiff.Dual` inverse-warp corrections and `_tensor_apply!` instead
    of nested `ForwardDiff.jacobian` calls over every grid node, reducing allocations (~1.49 MB to
    ~689 KB in 2D `Float64`; ~808 KB to ~354 KB in 2D `Float32`) while `normal_manifold_residual`
    still allocates.
- **Five texts name the domain of the property that they state, and no result changes.**
  - The docstring of `PoincareGeneratingVlasov` says that `order = 4` is of fourth order in a
    prescribed field that is constant in time, and that both values of `order` are of second order
    in `h` in a self-consistent run, because one field drives the whole slab.
    `test/problems/vlasov_genfun_1d1v.jl` measures that order in `Float64` and `Float32`, with a
    control that moves the particles by the field at the start of the slab and is of first order.
    This closes the known issue K222.
  - *The B-spline family* says for `LinearTransport` that the full time rule does not conserve the
    L² norm and at degree 1 in time is stable only for `|c| τ κ ≤ √3`, with `c` the transport
    speed, `τ` the width of a time cell and `κ` the largest modulus of an eigenvalue of the space
    derivative, and on which time slabs the default rule conserves the norm without such a bound.
    The bound of the full rule on the wave equation names `τ` too, in place of the time step. This
    closes the documentation half of K225, which is removed from `KNOWN_ISSUES.md`.
  - The docstrings of `integrate` for `LowVariationalCoupling` in one, two and three dimensions and
    for `FibredSchurCoupling` say that `gauss_residual` measures the field solve and not the
    evolution, in the fibred coupling on the non-constant modes. This closes K227; no check of the
    discrete continuity equation is added.
  - The docstring of the `ZoomComposedAnsatz` run says that `R_perp` does not contain the projection
    error of the initial data and does not compare two ansätze. This closes K230.
  - The docstrings of `WarpedSplineAnsatz` and `TangentAdjoint` say that under
    `CoefficientRestriction` a positive `eps_alpha` can hold the shift fixed on `LinearTransport`,
    that the momenta and the symplectic form are then those of the regularised action, and that
    under `TangentAdjoint` the field and the shift do not depend on `eps_alpha`, which enters the
    recorded mesh energy only. This closes K231.
- **The texts on the generating-function Vlasov couplings say which map is symplectic, and no
  result changes.** The docstrings of `ComposedFlowMapVlasov`, `PoincareGeneratingVlasov` and
  `Type2GeneratingVlasov`, and their section of the documentation, tell the step of one particle at
  a fixed field, which is symplectic for every choice, from the whole step, in which the field
  depends on all particles. For `PoincareGeneratingVlasov` with `order = 2`, the exact solution of
  the coupled field and particle equations is the implicit midpoint rule and is symplectic, whereas
  the computed step solves them iteratively and a small field residual at one state does not by
  itself bound the derivative-level symplectic defect; the whole step has a defect of third order
  in `h` for the three other choices. `ComposedFlowMapVlasov` is no longer called "composed
  symplectic", which read as a statement on the run. `test/problems/vlasov_genfun_1d1v.jl`
  differentiates one step of all particles for the four choices at `h = 0.3`: the defect is below
  `1e-10` for `order = 2` and above `1e-3` for the others.
- **Two methods are tested against their linear theory, in `Float64` and `Float32`.**
  `test/problems/vlasov_maxwell_1d2v.jl` compares the growth rate of the magnetic field of a
  `VlasovMaxwellSplitting` run with the root of the Weibel dispersion relation, to 2 %, and
  `test/baselines/box_scheme.jl` compares the frequency of standing waves of `BoxScheme` at
  `c·h/Δx = 0.5` and `2.5` with the scheme's own dispersion relation, to `400 eps(T)`. This closes
  the known issues K232 and K233.

- **Standardised `test/quality/explicit_imports.jl` to enable `all_explicit_imports_are_public`
  with owner-annotated `ignore` lists and to cover `MultisymplecticIntegratorsPlots`.**
  `test_explicit_imports` now checks both `MultisymplecticIntegrators` and its `Makie` extension
  (loaded via `CairoMakie`) with both public-access checks enabled and explicit `ignore` tuples for
  non-public upstream and internal symbols.
- **Enabled per-group CI splitting and rebalanced test groups for parallel execution.**
  - `test/ci-groups.toml` sets `split = true` over six balanced groups (`core`, `quality`, `slow`,
    `ansatz`, `couplings`, and `verification`), merging the rebuilt fixed-boundary tests into
    `couplings` while keeping `once = ["quality", "verification"]`.
  - Moved `test/ansatz/tensor_bspline.jl` into `ansatz` (closes K76; removed from
    `KNOWN_ISSUES.md`) and `test/problems/low_vlasov_3d3v.jl` into `slow`.
  - Split `test/core/slab_integrator.jl` into `test/core/slab_integrator.jl` (`core`) and
    `test/core/slab_sparse_and_sumfact.jl` (`slow`), and split `test/ansatz/nested_symbolic.jl`
    into `test/ansatz/nested_symbolic.jl` and `test/ansatz/nested_symbolic_derivatives.jl` (with
    shared helpers in `test/helpers/nested_symbolic.jl`) so parallel workers execute each half
    concurrently without changing test coverage.

- **Preallocated `ZoomModel` pullback workspace, analytical `zoom_mass_matrix`, chunked and
  embedding-cached `TangentBubbleMethod`, and direct standard problem densities.**
  - `ZoomModel` defines `_ZoomScratch` for `_vftt_lagrangian_scratch` and `_vftt_lagrangian`,
    hoists axis warp constants out of node loops, uses stride-1 in-place tensor contractions, and
    assembles `_vftt_mass_matrix` / `zoom_mass_matrix` analytically via 1D basis Gram matrices and
    separable warp projections rather than `ForwardDiff.hessian` of kinetic energy.
  - `TangentBubbleCache` stores precomputed `SpatialEmbeddings` (empty for `RunningError`),
    `slab_action` and `bubble_field!` use `NTuple` node states for `D ≤ 3` and preallocated buffers
    for `D > 3`, skip `TangentBubbleTag` on `θₙ₊₁` and unused `a.kernels.gradient` calls, and
    `slab_gradient!` runs chunked forward-mode passes via `_run_chunks!` and `_action_chunk_cap`.
  - `Wave.density`, `SineGordon.density`, and `LinearLayer.density` construct `LagrangianDensity`
    directly with module-level functions and typed callables instead of re-invoking
    `Symbolics.build_function` on every call.
  - Test suites hoist precision-independent symbolic ansätze out of `Float64`/`Float32` loops,
    reuse `vftt_stepper` across the `ZoomComposedAnsatz` symplecticity finite differences, and pass
    `ForwardDiff.Chunk{1}()` to `slab_hessian`.
- **Disabled inherited `--code-coverage` in benchmark driver subprocesses and avoided cold package
  loads in exit-code and signal failure tests.**
  - `child_command` in `scripts/run_benchmark.jl` passes `--code-coverage=none` so child benchmark
    processes do not inherit test coverage instrumentation from `Base.julia_cmd()`.
  - `run_row` and `main` in `scripts/run_benchmark.jl` accept an optional `command = child_command`
    keyword argument mapping a row's stem to the `Cmd` that runs it.
  - `test/integration/benchmark_failures.jl` passes `--code-coverage=none` to the renderer failure
    subprocess and passes stub `command` functions directly to `main` (to exit with code 3 or raise
    signal 9 without loading the package stack) and `run_row` (for an unstartable child) without
    copying `scripts/`.

- **Expanded `JET` and `@inferred` quality coverage, added CI size-scaling allocation checks, and
  added `scripts/work_precision_scaling.jl`.**
  - `test/helpers/quality_cases.jl`, `test/quality/jet.jl`, and `test/quality/inference.jl` now
    cover `CoMovingSplineAnsatz` (with `CoefficientRestriction` on `SineGordon.problem`) and
    five specialized integrator families (`LowVariationalCoupling` 1D/2D/3D,
    `FibredSchurCoupling`, `VlasovMaxwellSplitting`, `VariationalFTTAnsatz`, and
    `RationalChebyshevKvHAnsatz`) in both `Float64` and `Float32`, with explicit coverage-count
    assertions while keeping `QUALITY_METHODS` and `test/quality/interface.jl` unchanged.
  - `test/quality/allocations.jl` (registered under `"quality"` in `test/runtests.jl`) asserts
    size-independent `O(1)` (`≤ 64 B`) warm kernel allocations across `Float64` and `Float32` for
    `TensorBSplineAnsatz` (all four couplings), `CoMovingSplineAnsatz`, `SpatialELMAnsatz`,
    `FixedBoundaryNetwork`, `BoxScheme`, `LowVariationalCoupling` 1D/2D/3D,
    `VlasovMaxwellSplitting`, `VariationalFTTAnsatz`, and `RationalChebyshevKvHAnsatz`, alongside
    positive and synthetic `O(N)` controls, guarded for runs that force `--check-bounds=yes`.
  - `scripts/work_precision_scaling.jl` (documented in `scripts/README.md`) runs a cold
    one-process-per-row work-precision scaling sweep across `bspline`, `box`, `low1d`,
    `vlasov_maxwell`, and `vftt` spanning `nx`, `N_p`, and `R` in `Float64` or `Float32` under
    `--project=.`, writing nothing to disk and refusing invalid CLI options with `ArgumentError`.
- **Sum-factorized slab assembly and precomputed sparse weak-multiplier operators (updates K83).**
  - `slab_values!` and `interior_weak_form!` now evaluate tensor-product slab fields and interior
    weak forms in two sum-factorized stages using preallocated `(qt × Nx)` scratch buffers on
    `TensorBSplineSlab` and `CoMovingSplineSlab`, replacing the unfactored 4-nested loop.
    `SpatialELMSlab` uses BLAS `mul!` for dense `Float32`/`Float64` spatial and time contractions
    and stride-1 sum-factorized loops for `ForwardDiff.Dual`, `RunningError{T}`, and `BigFloat`.
  - `WeakInitialCondition` and `WeakInitialAndBoundaryConditions` on `TensorBSplineAnsatz` now
    precompute sparse coupling matrices (`O(p nx)` nonzeros for `BSplineMultiplier`, accumulating
    nonzeros in `ST` when `ST !== T` so `RunningError{T}` bounds hold), static boundary support
    indices, and per-slab projected targets (copied directly for same-type and `ForwardDiff.Dual`
    caches, and re-projected in `ST1` for `RunningError` caches), replacing dense per-residual
    quadrature loops.
  - Warm `residual!` times (median of 15 samples, cold processes, Julia 1.13.5,
    `--check-bounds=auto`, `BLAS.set_num_threads(1)`, aarch64 macOS, vs `main` at `0b451c0`):
    `TensorBSpline` with `CoefficientRestriction` drops from `14.8 / 58.4 / 238 µs` to
    `5.9 / 23.2 / 96.9 µs` (`nx = 20 / 80 / 320`, `2.5×`); `TensorBSpline` with
    `WeakInitialAndBoundaryConditions` drops from `16.5 / 80.4 / 618 µs` to `6.5 / 24.3 / 98.7 µs`
    (`2.5×`–`6.3×`); `CoMovingSpline` drops from `9.8 / 39.0 / 156 µs` to `4.4 / 16.6 / 68.0 µs`
    (`2.3×`); and `SpatialELM` drops from `9.2 / 21.8 / 23.6 µs` to `3.1 / 4.6 / 4.8 µs` on
    `:midpoint` (`3.0×`–`4.9×`) and `24.9 / 62.7 / 67.3 µs` to `5.4 / 8.4 / 9.0 µs` on `:gauss2`
    (`4.6×`–`7.5×`), with `1.6×`–`2.7×` faster `ForwardDiff.jacobian!` across all four families.
- **`MethodOfLines` and `TangentBubbleMethod` share one step, and the step evaluates its residual
  at the guess once; the known issue K188 is closed.** Both methods are subtypes of the new
  internal abstract type `ParameterStepMethod <: SpaceTimeMethod`, and their caches of
  `ParameterStepCache{ST} <: IntegratorCache{ST}`. One method each of `integrate_step!`,
  `solve_stats`, `reset!`, `nlsolution`, `default_solver`, `default_options` and `newton_cut`
  serves both; the `reset!` of a `TangentBubbleCache` calls the shared one and zeroes the
  amplitudes `a` and `trace_a` beside it. `has_roundoff_bound` tests the one abstract type. The
  step takes the initial residual `r₀` and the round-off bound `β` from one `RunningError{T}`
  evaluation through `step_residual_and_bound`, as the slab and box steps do, in place of an
  evaluation in `T` for `r₀` and one in `RunningError{T}` for `β`. Under a caller's tolerance,
  which turns the bound off, `r₀` comes from one evaluation in `T`, as before. The recorded `r₀`
  can move by the round-off of the residual, within `√n β`; the other records, the solution and
  the trace are unchanged. On the Airy layer (`LinearLayer`, ten steps of `h = 0.05`,
  `μ = 5e-2`, Julia 1.13.5, cold processes), the solution and the bounds of a run are bit for bit
  those of `main` at `29283d1`, the first two `r₀` move by at most one ulp, and a run allocates
  3.5 % less with `MethodOfLines` (1566 → 1511 KiB per step at `ncells = 8`, 6033 → 5820 KiB at
  `ncells = 32`) and 4.0 % to 4.3 % less with `TangentBubbleMethod` (31061 → 29815 KiB,
  113029 → 108153 KiB). The step times differ by less than the noise of the loaded machine. The
  internal `step_bound(x, sol, params, int)` is removed: after the shared step it has no caller in
  `src/`, because every step (slab, box scheme, method of lines, tangent bubble) takes `r₀` and `β`
  from `step_residual_and_bound`, which gives `β = roundoff_bound` where `roundoff_bounded(int)`
  holds and zero where it does not. The tests that called it call `roundoff_bound` where the bound
  is on and take `β` from `step_residual_and_bound`, or use zero, where it is off.
- `src/couplings/fixed_boundary.jl` is split into the coupling's types, in
  `src/couplings/fixed_boundary_types.jl`, and its methods, and the module includes each file once.
  The code moves unchanged.
- **Incremental MGS2 QR in `FixedBoundary` `fit_bubble!`.**
  - `fit_bubble!` stores `FixedBoundaryFit.table` column-major (`N × m`) and preallocates
    orthonormal basis (`chosen`), upper-triangular factor (`gram`), and rank-1 correlation update
    (`atom_proj`, `corr_scale`) buffers on `FixedBoundaryFit{ST}`. It replaces the per-iteration
    dense `A \ f.target` solve with allocation-free incremental two-pass Modified Gram–Schmidt
    (MGS2) orthogonalisation with `LinearAlgebra.norm`, column normalisation before the MGS2 passes
    with `f.gram` rescaling, direct correlation products for `D == 1` and per-component `4×`
    correlation refreshes for `D ≥ 2`, and one final `ldiv!(UpperTriangular(...), ...)` solve
    (guarded on `taken > 0`), allocating `0 B` on warm repeat calls in `Float32` and `Float64`
    (measured in all eight configurations, cold process, `--check-bounds=auto`, Julia 1.13.5)
    while keeping `BigFloat` workspace reuse and generic arithmetic.
  - The collinearity guard skips an atom when `gain > eps(ST) * (1 + Σ_j |r_j|)` fails, where
    `gain` is the norm of the unit atom less its projections and `r_j` are its MGS2 projection
    coefficients on the columns taken. For an atom in the span of the atoms taken, the computed
    remainder is the rounding of the normalisation and of the updates `column -= r_j q_j` alone, at
    most `eps(ST) / 2 * (1 + Σ_j |r_j|)` in norm to first order, because the second pass removes
    the error of the products along the span; the guard is twice this bound. A skipped atom stays
    marked as taken, because the span only grows. The greedy selection therefore ends below `St`
    atoms where the dictionary holds fewer numerically independent atoms, and the weights of the
    remaining bubble units are zero; the dense solve took every pick. On a dictionary of exact
    negation twins (`nα = nβ = nγ = 2` on `(-1, 1)`, `St = 6`), the dense solve takes 6 atoms and
    the guard takes 4, with the same residual (`0.4002`). On 48 representative cases (`Float64`
    and `Float32`; `Wave`, `SineGordon` and `VectorWave` with `D = 2`; the clause slab with 2184
    atoms and a small slab with 120 atoms; four samples each) the selections match the dense solve
    at `fcf71c7` in 47 cases, and the 48th swaps two atoms whose exact correlations differ by 0.14
    `eps(Float32)` relative, a round-off tie. The coefficients are within `0.47 cond(A)·eps(T)` of
    a 256-bit least-squares solution, and within `1.1 cond(A)·eps(T)` of the dense solve.
- **Colored sparse Jacobians, sparse direct solvers, banded `Float32` box tangents, and fused
  initial-guess round-off evaluation (updates K84; records K195).**
  - `Project.toml` adds `ADTypes = "1.23"` and `SparseMatrixColorings = "0.4.23"`. Exact structural
    Jacobian sparsity patterns (`slab_sparsity_pattern` in `src/core/sparsity.jl`) cover
    `TensorBSplineAnsatz` (`CoefficientRestriction`, `WeakInitialCondition`,
    `WeakInitialAndBoundaryConditions` with `:bspline` and `:lagrange` multipliers, and
    `HardConstraintLifting`), `CoMovingSplineAnsatz` (`CoefficientRestriction`), and `BoxScheme`,
    while dense ansätze (`SpatialELMAnsatz`, `FixedBoundaryNetwork`) fall back
    to dense differentiation.
  - `initsolver(::GeometricSolvers.Newton, ::SpaceTimeMethod, ...)` attaches
    `AutoSparse(AutoForwardDiff(); sparsity_detector = KnownJacobianSparsityDetector(P),
    coloring_algorithm = GreedyColoringAlgorithm())` when `newton.jacobian === nothing` across
    `Float64`, `Float32`, and `BigFloat`, and upgrades the default `Float64` `LUFactorization()`
    to `GeometricSolvers.UMFPACKFactorization()` when `linear_solver_method === nothing`,
    `regularization == 0`, and globalization is not `LevenbergMarquardt`. `Float32` and `BigFloat`
    keep `LUFactorization()` (pivoted dense LU with colored sparse AD), `CoMovingSplineAnsatz`
    keeps `SVDFactorization()`, caller overrides are preserved, and chord Newton
    (`Newton(; globalization = Backtracking(), reuse = k, keep_factor = true)`) works with the
    sparse path. `Sparspak` is omitted because `Sparspak 0.3.15` produces `NaN` on unsymmetric and
    saddle-point `Float32` and `BigFloat` systems (recorded as K195); K84 is narrowed to the
    remaining dense `linear_solver = true` path.
  - `box_tangent_steps` assembles the tangent operator sparsely without allocating an `nunk × nunk`
    dense matrix on `Float64`, `ComplexF64`, or `Float32`: it solves via `LinearAlgebra.lu(A) \ B`
    on `Float64`/`ComplexF64`, native-`Float32` `O(D² n)` banded pivoted LU
    (`LinearAlgebra.LAPACK.gbtrf!` and `LAPACK.gbtrs!` under box-interleaved ordering with
    bandwidth `(5D, 4D)`, zero upcasting) on `Float32`, and a dense fallback on `BigFloat`.
  - `running_residual_and_bound`, `roundoff_residual_and_bound`, and `step_residual_and_bound`
    compute both the initial residual norm `r₀` and the round-off bound `β` from a single
    `RunningError{T}` evaluation (0 B warm allocation), eliminating the redundant `guess_residual`
    pass in `integrate_step!` for `SpaceTimeGalerkin` and `BoxScheme` when `roundoff_bounded(int)`
    holds.

- **Persistent workspaces and reused solvers for `RationalChebyshevKvHAnsatz` and
  `VariationalFTTAnsatz`, analytical `VFTTModel` mass matrix, and `diagnostics_every` for
  `VariationalFTTAnsatz` and `VlasovMaxwellSplitting`.**
  - `KvHBasis` precomputes transposed and scaled auxiliary arrays (`s2`, `s2y`, `DxT`, `DvT`,
    `DyT`, `FH`, `inv_k2_scale`) while preserving all 17 existing fields. Concrete typed
    `_KvHWorkspace` buffers eliminate per-call matrix allocations in `kvh_gradient!`,
    `_kvh_residual!`, and `_kvh_record`: warm primal `kvh_gradient!` and `_kvh_residual!` calls,
    warm `RunningError` `_kvh_residual!` calls, and 1-partial `ForwardDiff.Dual` GMRES JVPs
    (backed by a flat `Vector{T}` buffer) allocate `0 B` in `Float32` and `Float64` for both
    `vanhove = true` and `vanhove = false`. `_integrate_kvh` initializes one `GeometricSolvers.init`
    solver and reuses it across steps via `GeometricSolvers.solve!` when `step === kvh_step`
    (preserving the custom `step` seam), updating `p.zn` and `p.E` in place.
  - `_vftt_mass_matrix(::VFTTModel, q)` now computes the mass matrix analytically from one 1D node
    pass per axis and six `R × R × d` Gram matrices (generic in `promote_type(T, eltype(q))`,
    supporting nested `ForwardDiff.Dual`, while keeping the `SeparableModel` ForwardDiff Hessian
    fallback for `ZoomModel`). Warm `_vftt_mass_matrix` allocations at `d = 2, R = 4, nq = 16`
    in `Float64` are `7,216 B` for the analytical method and `1,156,848 B` for the generic
    `SeparableModel` method reached by `invoke` (minimum of 5 warm calls in each of two cold
    processes, `--check-bounds=auto`, Julia 1.13.5, ForwardDiff 1.5.1, GeometricSolvers 0.1.10).
  - `vftt_stepper` and `vftt_step!` initialize and reuse one concrete `GeometricSolvers.init` /
    `solve!` solver across steps with preallocated ForwardDiff configs and dual scratch buffers
    (preserving all 12 existing `vftt_stepper` NamedTuple keys; `vftt_stepper` union-splits
    compile-time chunk sizes `10` and `min(1 + 2d, 10)`, while `vftt_step!`, `vftt_step`, and
    `integrate` pass `@inferred` and `JET.@test_opt` for both `VariationalFTTAnsatz` and
    `ZoomComposedAnsatz`), and `vftt_run` reuses preallocated step vectors and `_VFTTScratch` for
    primal `_vftt_lagrangian` evaluations.
  - `integrate(::SeparableLagrangianPDEProblem, ::VariationalFTTAnsatz; diagnostics_every = 1)`
    (and `vftt_run`) and `integrate(::VlasovMaxwell1D2VProblem, ::VlasovMaxwellSplitting;
    diagnostics_every = 1)` accept `diagnostics_every::Integer = 1` (refusing `Bool`, `< 0`, and
    `> typemax(Int)` with `ArgumentError`). `diagnostics_every == k` (`k ≥ 1`) records step `0`,
    multiples of `k`, and the final step; `diagnostics_every == 0` skips all per-step diagnostic
    evaluations, returning empty `Vector{T}()` for `cond_M` (in `VariationalFTTAnsatz`, while
    keeping the initial mass-matrix solve and `legendre_nondegeneracy` guard) and for all eight
    history vectors (in `VlasovMaxwellSplitting`) with bit-identical trajectories and final states.

- **`MethodOfLines` uses chunked `ForwardDiff` differentiation, cached spatial embeddings, and
  preallocated per-step scratch buffers (updates K147).**
  - `action_gradient!`, `velocity_gradient!`, and `tangent_map!(J, ::ForwardDiffAnsatz, ...)`
    propagate up to 8 parameter partials per pass (`Val(8)`, `Val(4)`, `Val(2)`, `Val(1)`) while
    preserving the tag order `ExtTag < GradientTag < StateTag` (keeping inner chunk width 1 when
    an outer `ForwardDiff.Dual` already carries partials or under `RunningError`, and computing
    only `u` without a wasted spatial partial in `tangent_map!`), handling output-input aliasing
    by copying aliased source vectors before chunking and validating array shapes and 1-based
    indexing at entry. The three gradient functions throw a `DimensionMismatch` for a `θ` whose
    length differs from the parameter count of a moving-atom ansatz, and `field_state!` for an
    ansatz whose component count differs from the problem's (both were a `BoundsError`).
    `MovingAtomAnsatz` uses stack-allocated indexed parameter views
    (`ChunkActionParams`, `ChunkVelocityParams`, `ChunkTangentParams`) so warm `residual!`
    allocates `0 B` in `Float32` and `Float64` at both 96 and 384 nodes (down from 4 288 B for
    2-atom `:gaussian` and 800 B for `:breather` in `Float64` on base `5890184`).
  - `SpatialEmbeddings{ST}` precomputes static `(input, slope, B, B′)` tables on
    `MethodOfLinesCache{ST}` at the quadrature nodes and output grid for `NestedSymbolicAnsatz`
    (`Free()`, `Dirichlet()`, `Periodic()`), keeping `MethodOfLinesCache{ST}` a 1-parameter
    concrete struct. `nested_input(::Periodic, ...)` computes `(s, c) = sincos(k * φ)` once per
    mode. `residual!` falls back to uncached embeddings when the element type carries
    `RunningError` and `Cache{RunningError{T}}` leaves its embedding tables empty, preserving full
    round-off propagation through `cos`, `sin`, and the Dirichlet bubble.
  - `_node_state` returns `NTuple{D, S}` for `D ∈ (1, 2, 3)` (with a preallocated buffer fallback
    for `D > 3`) and `field_state!` writes directly into output vectors, eliminating the per-node
    `u`, `v`, `w` vector comprehensions. `MethodOfLinesCache{ST}` preallocates `residual_scratch`
    (reused by `_residual_scratch` in `guess_residual`), `momentum_scratch`, `θm_scratch`, and
    `θ̇_scratch` so `update!` allocates no per-step parameter vectors. Warm `residual!`
    allocations on the 2-parameter kink (`--check-bounds=auto`, Julia 1.13.5, against `5890184`)
    drop from 154 880 B to 49 760 B at 96 nodes and from 615 680 B to 197 216 B at 384 nodes
    (`:forwarddiff`), and reach 80 096 B at 96 nodes and 319 712 B at 384 nodes (`:symbolic`);
    2-step `integrate(int)` on the 8-parameter periodic rotating wave allocates 3 609 552 B in
    `Float64` and 1 356 256 B in `Float32` (down from 25 447 632 B in `Float64` and 8 767 888 B in
    `Float32` on base `5890184`). K147
    in `KNOWN_ISSUES.md` is updated to record the remaining upstream
    `AbstractNeuralNetworks.Chain` and `SymbolicNeuralNetworks` out-of-place per-node allocations.

- **Fixed-boundary networks and initial-guess fits eliminate redundant
  transcendentals, reversed array strides, and per-step cache rebuilds; K90 is closed.**
  - `FixedBoundarySlab` preallocates `ST`-typed scratch vectors and matrices for bubble unit
    coordinates `(α, β, γ, r)` (computed with `sincos`) and for spatial and bubble `tanh`
    activations so `slab_field!` evaluates each `exp`/`sincos` once per bubble unit and each
    `tanh` once per node-unit pair, keeping `residual!` at 0 B allocation and 0 JET reports in
    `Float32` and `Float64`. `top_values!` and `top_velocity!` at `t̂ = 1` reuse the same unit
    coordinates and skip `ψt` and `ψŝ` (which multiply `b(1) = 0`) while keeping `-bump * ψ` in
    `ut`. `side_derivative` uses a one-partial `ForwardDiff.Dual` and allocates 0 B, replacing the
    allocating `gradient(x -> f(x[1]), [t])[1]` call.
  - `slab_weak_form!` for `FixedBoundarySlab` iterates the unknown index outermost and the
    contiguous time-quadrature index innermost, and `slab_field!` and `top_values!` hoist
    `inv(hh)`.
  - `fit_bubble!` checks all seven `BubbleGreedy` fields and workspace dimensions before calling
    `bubble_atoms`, closing K90 (removed from `KNOWN_ISSUES.md`), and hoists `spatial_network` out
    of the time-node loop. `FixedBoundaryData` lazily caches `predictor_mass` (cleared on
    `reset!`) and the eight predictor scratch arrays across steps; `predictor_force!` dispatches
    statically on `D ∈ (1, 2, 3)` with a `Val(D)` barrier for `D > 3` and evaluates coupled
    `derivatives` once per grid point; `side_row!` iterates `axes(data.ga, 2)` without slicing.
  - `PreviousSlab` evaluates
    the B-spline top-cell Taylor extrapolation in nested Horner form with hoisted spatial
    contractions and `0 B` allocation, and `apply_guess!` reuses `cache.u` as the sample buffer.
  - Timings, from an A/B of the shipped functions against the base commit `c915a28`: two cold
    processes per tree, `--check-bounds=auto`, one BLAS thread, `Float64`, Julia 1.13.5, the
    median of 40 samples each folded to at least 20 µs after a warm-up call, on a loaded machine
    (load average 31–58), so a figure moves by about 10 %. Both trees allocate 0 B in every case
    below, and the ranges are the two runs. `residual!` of a `FixedBoundaryNetwork` for `Wave`
    with `ncells = 3` (28 unknowns) takes 31.8–32.0 µs (`:abg`) and 47.8 µs (`:tsr`) on the base
    and 15.3–15.4 µs and 15.5 µs on the branch (one branch run of `:tsr` read 45.2 µs during a
    load spike); with 64 unknowns it takes 501–503 µs (`:abg`) and 768 µs (`:tsr`) on the base and
    232–235 µs and 233–243 µs on the branch.

- **Preallocated in-place Jacobians in Levenberg–Marquardt, zero-allocation `BoxScheme`
  `residual!`, concrete `SpaceTimeGalerkinCache.linear_solver`, and core trace/roundoff cleanups
  (closes K61 and K102).**
  - `jacobian_of(f!, x, n)` now writes into a concrete `Matrix{eltype(x)}` via
    `ForwardDiff.jacobian!` and `JacobianConfig`, inferring `Matrix{T}` in `Float32` and `Float64`
    (closing K102). A new `lm_functions(f!, x, n, N = n)` overload (preserving the 2/3-argument
    `lm_functions(f!, n, N = n)` signature) and `initsolver(::LevenbergMarquardt, ...)` preallocate
    their residual buffer and `JacobianConfig` once and reuse them in place across Jacobian
    evaluations.
  - `box_residual!`, `box_tangent_steps` and `check_box_density` dispatch statically for
    `D ∈ (1, 2, 3)` via literal `Val(1)`, `Val(2)` and `Val(3)` (with `Val(D)` fallbacks for
    `D > 3`, and a `Val`-free scalar `LagrangianDensity` fallback in `box_residual!`).
    `BoxSchemeCache{ST, T}` caches `grid`, `nx`, `inv_2h` and `residual_scratch`; `residual!`
    guards its six `copyto!` calls with `c !== data`; `box_residual!` hoists corner means and
    coupled `derivatives` calls out of the component loop; and `box_potential_hessian!` batches all
    `D` partials into one `D`-partial `Dual` evaluation for coupled densities. Warm `BoxScheme`
    `residual!` allocates `0 B` for `D = 1, 2, 3` in `Float32` and `Float64`, `test/quality/jet.jl`
    passes all box-scheme `residual!` checks without `@test_broken`, and `test/core/roundoff.jl`
    asserts `0 B` for the box-scheme `RunningError` residual and `roundoff_bound` (closing K61).
    K61 and K102 are removed from `KNOWN_ISSUES.md`.
  - `SpaceTimeGalerkinCache{ST, AD, CD, LS}` types `linear_solver::Union{Nothing, LS}` concretely
    from `direct_method`, leaving 0 non-concrete struct fields across the package. `LS` is
    `GeometricSolvers.linear_solver_type(direct_method(ansatz, T), T)`, GeometricSolvers' public
    (not exported) function, from 0.1.10, for the type of the `LinearSolver` that `init` returns
    for a square `Matrix{T}`, computed from types alone. The package's
    `linear_solver_type(ansatz, problem, ST)` calls it in the cache of the problem's element type
    and gives `Nothing` in any other cache, a `RunningError` cache for one, and for an ansatz
    without a direct method, so the package imports no non-public name of GeometricSolvers or
    LinearAlgebra for the type. `test/core/slab_integrator.jl` tests these three cases;
    GeometricSolvers' own suite tests its function.
    `SpaceTimeGalerkinCache` and `BoxSchemeCache` preallocate `residual_scratch` so warm
    `guess_residual` allocates `0 B`, and the direct linear step (`linear_solver = true`) skips the
    redundant `slab_residual!` in `update!` after its final residual evaluation.
  - `TraceCallback` replaces `deepcopy(top_trace(c))` with a type-stable `copy_trace` helper. For a
    `NamedTuple` trace it copies each plain `Array` of numbers with `copy` and deep-copies every
    other entry, a view or a nested array included. The stored trace keeps its type, so a
    view-backed `top_trace` can still be stored, and no stored trace aliases the cache.
  - `src/core/roundoff.jl` removes the unused local `logtwo` and `logten` bindings from the
    generated 1-argument `RunningError` rules (`DiffRules` embeds `IrrationalConstants.logtwo` and
    `IrrationalConstants.logten` directly as values), clearing `fatou lint` `unused-binding`
    warnings and unnecessary `BigFloat` `log` evaluations.

- **Hot-loop and allocation reductions across `VlasovMaxwellSplitting`, `VariationalFTTAnsatz`,
  `RationalChebyshevKvHAnsatz`, `FibredSchurCoupling`, diagnostics, and plotting.** All exported
  signatures and return layouts are unchanged, and numerical results agree with direct reference
  formulas to round-off in `Float32` and `Float64`. Each figure below compares the old and the new
  code of the same function, at main (cceed55) against this branch, on Julia 1.13.5 with one BLAS
  thread, each tree in a fresh `julia --check-bounds=auto` process after a warm-up: the median
  time, and the minimum of `@allocated` over warm calls. Three cold runs per tree for
  `VlasovMaxwellSplitting` and `VariationalFTTAnsatz`, two for the rest, on a host under heavy
  load, so a time is a rough factor:
  - `VlasovMaxwellSplitting` caches `(sin(k x_p), cos(k x_p))` per particle on `_VMState`
    (resynced if `s.x` changes externally), generates the harmonics `m = 2..K` by angle-addition
    recurrence instead of repeated `sincos(k_m x)` calls, hoists `/ (m * k)` out of the
    `_vm_flow_px!` particle loop, and fuses the potential and density passes in `_vm_diagnostics`.
    At N = 4096 particles, `_vm_step!` is about 4× faster at `K = 4` and `K = 16` modes (610 to
    155 µs at `K = 4`), `_vm_diagnostics` about 9× faster, and both still allocate 0 bytes on warm
    calls, as before.
  - `VariationalFTTAnsatz` evaluates the node factors in one fused pass per `_vftt_lagrangian`
    call, skips the quartic contraction when `iszero(model.β)`, uses the 4-index permutation
    symmetry (`1 ≤ r₁ ≤ r₂ ≤ r₃ ≤ r₄ ≤ R` with multinomial weights `1, 4, 6, 12, 24`) when
    `β ≠ 0`, and exploits symmetry in the 1D mass and stiffness contractions. At `d = 2`, `R = 4`,
    `nq = 48`, `_vftt_lagrangian` is about 3.5× faster in `Float64` with 24 % fewer bytes (14 400 to
    10 912 B), and the ForwardDiff gradient of the step action is 4 to 5× faster or more, with
    894 912 to 685 376 B.
  - `RationalChebyshevKvHAnsatz` precomputes the step's windowed phase matrix `E` once per
    `kvh_step` (reusing `conj(E)` in `kvh_gradient!`), accumulates the Fourier density modes in
    stride-1 order, skips `Dx * χ` and `χ * Dvᵀ` when `vanhove = false`, and hoists the `breaks`
    construction out of the spatial loop in `kvh_initial_state`. `kvh_initial_state` allocates 56 %
    fewer bytes. With `vanhove = false`, `kvh_step` allocates 17 % fewer bytes and `kvh_gradient!`
    24 % fewer. With `vanhove = true`, `kvh_step` and `kvh_gradient!(g, basis, z, t)` allocate
    `Nx · Nv` complex numbers more per call, the matrix `E` (8 KB at 16 × 32). With
    `vanhove = false`, one `kvh_step` at 16 × 32 is about 2 to 3× faster (724 and 881 µs on main,
    373, 289 and 263 µs on this branch). `kvh_initial_state` and, with `vanhove = true`, `kvh_step`
    and `kvh_gradient!` show no measurable change in time.
  - `FibredSchurCoupling` stores internal modal arrays column-major as `(r_dim, nx)` (transposing
    on return to preserve `(nx, r_dim)` outputs), computes the modal kinetic energy as
    `dot(pidot_buf, pm)` without an extra `M_effs` product, updates the modal momentum with one
    `K_effs` product (`p₁ = p₀ − (h/2) K_m (P₀ + P₁)`), and hoists the `V_r'` projections out of
    the spatial mode loop during setup. `integrate` allocates 3 % fewer bytes on the full basis and
    30 % fewer on a reduced rank-12 basis, with no measurable change in time.
  - `src/diagnostics.jl` uses strided BLAS views (`F_B.Vt`) and a full-support fast path in
    `saddle_inf_sup`, replaces dense `_canonical_J` products with an `O(n²)` block loop in
    `caustic_margin` and a single half-size block product `Uᵀ L` plus an `O(n²)` skew-difference
    scan in `symplecticity_defect`, returns `(det, sign)` from `_lu_det` (dropping the redundant
    `logabsdet` call and its now-unused import), adds an in-place `_scaled_extreme_svdvals!` at the
    consuming call sites, adds `energy_density(::LagrangianDensity, ...)` calling `derivative_v`
    directly, reduces `normal_manifold_residual` from five `N × p` matrices to one in-place scaled
    matrix plus a single `rank`-length buffer with `mul!`, and loops time outermost in
    `solution_data`. For `n` between 40 and 100, `caustic_margin` allocates 34 to 47 % fewer bytes,
    `saddle_inf_sup` 22 to 27 %, `normal_manifold_residual` 39 to 47 % and `symplecticity_defect`
    16 to 17 %, with no measurable change in time. `solution_data` throws a `DimensionMismatch`
    ("solution_data: state at step n has length …, expected at least …") for a state shorter than
    `D * nx`, and an `ArgumentError` from `Base.require_one_based_indexing` for a state with offset
    axes, in both cases before it writes.
  - `MultisymplecticIntegratorsPlots` avoids redundant `collect` copies of 1-based `AbstractVector`
    series across panels (normalising offset-axis vectors) and updates the `Observable` buffer in
    place in `animate_solution`.

- **A warm `residual!` of `HardConstraintLifting` and `SpatialELMAnsatz` allocates nothing, and the
  weak-multiplier couplings and `CoMovingSplineAnsatz` repeat less work.**
  The figures are measured in cold processes on Julia 1.13.5 with `--check-bounds=auto` and one
  BLAS thread, over two runs per tree, against `main` at `cceed55`, on a loaded machine (load
  average 32–46); so the times are stated as directions, with no ratio.
  `HardConstraintLifting` stores its six coefficient-slab reduction buffers (`a`, `b`, `ca_u`,
  `cb_u`, `cu`, `cw`) and its slab boundary values, a `SideTable` tabulated at `[0; tnodes; 1]`, in
  `HardConstraintLiftingData`, refreshed in `slab_bottom!` and copied across caches in
  `copy_coupling_data!`; `lifting_datum` takes an `O(1)` direct index on quadrature nodes and
  `searchsortedlast` off them, and `lifting_end_value` leaves the spatial loop. Its warm
  `residual!` on `TensorBSplineAnsatz` allocates `0 B`, from `5440 B` at `ncells = (2, 5)` and
  `7168 B` at `(2, 40)` in `Float64` (`5312 B` and `6208 B` in `Float32`), and takes less time at
  both sizes. `SpatialELMAnsatz` tabulates the same `SideTable` in
  `slab_bottom!`, copies it in `copy_ansatz_data!`, runs `_lift!` in
  column-major order and reuses `a.Φ`/`a.Φx` (and `a.Φ2`/`a.Φx2`) for the trace; its warm `residual!`
  allocates `0 B` under `Dirichlet()`, from `672 B`, and under `InflowOutflow()`, from `768 B` in
  `Float64` and `672 B` in `Float32`, with no measurable change in time.
  `WeakInitialCondition`, `WeakInitialAndBoundaryConditions` and `CoMovingSplineAnsatz` already
  allocate `0 B` per `residual!` on `main`, and still do; what changes there is repeated work, with
  no measurable change in the time of `residual!`. The weak couplings split `end_coefficients!`
  so that `coupling_term!` computes edge values without the unused edge slopes (`end_slopes!` runs in
  `coupling_guess!` alone) and loop in column-major order, and `HardConstraintLifting` sizes its
  reduction buffers by dispatch. `CoMovingSplineAnsatz` loops in column-major order
  with hoisted time factors in `slab_weak_form!`, and `top_values!` hoists the top time derivatives
  out of the output-point loop and evaluates only the active periodic basis functions through
  `evaluate_all!` and `basis_index`; `top_values!` takes an order of magnitude or more less time, at
  8 and 64 cells and 23 output points. The residuals agree with `main` to round-off: most
  configurations agree to `0`–`9 eps` relative to the largest residual entry; the one measured at
  about `20 eps`, `HardConstraintLifting` on a network, no longer exists.
  `LagrangianDensity` carries the parameter names in its `Names` type parameter, so
  `parameter_values` infers a concrete tuple with no runtime fallback on heterogeneous, reordered or
  struct parameter containers. `field_exact` evaluates its closed form once per spatial point and not
  `D` times; `Wave.side_data`, the `bcs` of `Wave.problem` and the `bcs` and `solutions` of
  `VectorWave.problem` evaluate `Wave.solution_u/v/w` directly, without rebuilding the
  `Wave.solutions` closures or chaining `vcat`; `VectorDensity` skips the quartic term when
  `β == 0` and uses `sum(abs2, u)`. A direct call of a problem's `bcs_function` allocates less, in
  `Float64`: `Wave.problem()` `384 B` from `672 B`, `VectorWave.problem()` `480 B` from `1824 B`,
  `SineGordon.problem()` `384 B` from `672 B` and `LinearTransport.problem()` `672 B` from `768 B`.
  The slab couplings and `SpatialELMAnsatz` no longer call `bcs_function` inside `residual!`; they
  tabulate the boundary values in `slab_bottom!` once per step. `K163` in `KNOWN_ISSUES.md` records
  the allocation that remains.

- **`LowVariationalCoupling` runs the 3D3V field solve faster.** The 3D Kronecker contraction
  (`_apply_kronecker_3d!`) runs its three mode contractions as BLAS `mul!` calls over reshaped
  and viewed buffers instead of nested scalar loops. In cold processes with one BLAS thread on
  Julia 1.13.5, on a loaded machine, so that only the directions are stated, the contraction takes
  several times less time at 16 and 32 basis functions per direction, and a 3D `:midpoint`
  `integrate` with 32 cells per direction and 4096 particles takes about an order of magnitude
  less wall time (two runs). The 1D1V and 2D2V field solves are not faster: their
  deposit-and-solve time does not change measurably, because the particle deposition dominates
  it. Each call of `_apply_kronecker_3d!` allocates 192 B for the reshaped array headers, which
  the loop version did not, and no matrix storage. It checks the sizes of `Out`, `Tmp1`, `Tmp2` and
  of the factors `A`, `B`, `C` against `In` and throws `DimensionMismatch` before it writes any
  buffer. Inside the Picard fixed-point loops of `:midpoint`, `:energy_conserving` and `:gauss4` in
  1D, 2D and 3D, `_low_deposit_and_poisson!`, `_low2d_deposit_and_poisson!` and
  `_low3d_deposit_and_poisson!` take `compute_residual::Bool = true`, and the loops call them with
  `compute_residual = false` and skip the discrete Gauss-residual products there; the initial,
  post-convergence and post-step diagnostic residuals are unchanged. Results agree with the previous
  version to round-off: 1D1V and 2D2V results are bitwise identical, and the 3D3V runs differ by at
  most 36 ulp of each field's maximum, in `Float32` and `Float64`. All public constructors,
  `integrate` signatures and returned history fields are unchanged.

- **The chain-based ansätze run on AbstractNeuralNetworks 0.11 and SymbolicNeuralNetworks 0.11.** The
  bounds rise from `AbstractNeuralNetworks = "0.10"` and `SymbolicNeuralNetworks = "0.10"` to
  `"0.11"` each. The two move together, because SymbolicNeuralNetworks 0.10 requires
  AbstractNeuralNetworks 0.10 and 0.11.0 requires 0.11. `NeuralNetworkParameters = "0.5"` stays,
  and the resolve takes 0.5.4. The full suite passes on AbstractNeuralNetworks 0.11.0 and
  SymbolicNeuralNetworks 0.11.0, with no change to `src/`.
- **The direct linear solve builds no nonlinear solver.** With `linear_solver = true` and a
  SimpleSolvers method (`Newton()`, the default at 6a1252f, or `LevenbergMarquardt()`),
  `initsolver` no longer constructs the method's nonlinear solver, whose buffers the direct step
  never touched. It returns an internal `DirectLinearSolve`, which holds only the SimpleSolvers
  `Options` that the method's solver would hold (`default_options` beneath the caller's keywords).
  The step reads `f_abstol` and `f_reltol` from them through `config(solver(int))`, as before, so
  its convergence verdicts are unchanged. The integrator drops only the construction keywords
  that the method's own SimpleSolvers solver accepts, as the internal `construction_keywords`
  lists them per method: `linear_solver_method`, `linesearch`, `jacobian`, `jacobian_prototype`,
  `refactorize` and `DF!` for `Newton()` and `QuasiNewton()`, the same without `linesearch` for
  `DogLeg()`, `jacobian` and `DF!` for `Picard()`, and none for `LevenbergMarquardt()` or any other
  method. Every other keyword reaches `Options`, so a keyword that the method's solver refuses raises the same `MethodError`
  from `Options` as in the nonlinear mode, for example `linear_solver_method` with
  `LevenbergMarquardt()`, or `linesearch` and `refactorize` with `Picard()`. A GeometricSolvers
  method is unchanged, since its solver builds nothing before its first solve. With a
  SimpleSolvers method, the solver state `solverstate(int)` is a `NullSolverState` (the GeometricBase
  fallback for a solver with no state), so `SimpleSolvers.status(solver(int), solverstate(int))`
  raises a `MethodError`
  (`no method matching status(::DirectLinearSolve{Options{Float64}}, ::NullSolverState)`), where at
  6a1252f it returned the status of the unused Newton solver, which the direct step never updated:
  `i = 0` and every residual `NaN`. The solver that `Newton()` builds for a direct-mode quadratic
  B-spline `Wave` slab allocates a constant 224 bytes in `Float64` (160 in `Float32`), where at
  6a1252f it allocated 234592 bytes at n = 60 unknowns and 746480 at n = 120 (137088 and 393744
  in `Float32`), growing with n². Measured cold, in a fresh process, on Julia 1.13.4 with
  GeometricIntegratorsBase 0.7.4 and SimpleSolvers 0.14.4 at `--check-bounds=auto`, as the minimum
  of five readings; two runs agree exactly. Relates to #96. The move to GeometricIntegratorsBase 0.8
  removes `DirectLinearSolve` with every SimpleSolvers method (the entry *The package runs on
  GeometricIntegratorsBase 0.8*).
- **The direct linear solve factorises with GeometricSolvers' `LinearSolver`, and takes a
  GeometricSolvers method.** With `linear_solver = true` the step's Jacobian at zero comes from the
  package's own `jacobian_of`, and a `GeometricSolvers.LinearSolver` that the cache of the problem's
  element type holds factorises it, in the method that `direct_method(ansatz, T)` gives:
  `LUFactorization()` for a `TensorBSplineAnsatz` and for a `SpatialELMAnsatz`. The first
  factorisation of a cache builds the
  solver with `GeometricSolvers.init`, each later one writes into it with
  `GeometricSolvers.refactorize!!`, and `reset!` keeps it. The direct mode no longer reads the
  solver's `linear_solver_method`, nor the `linsolve` of a GeometricSolvers method; it reads only
  the tolerances of the solver's options. So `linear_solver = true` runs with
  `solver = GeometricSolvers.Newton()`, where the integrator was refused with an `ArgumentError`.
  This supersedes the factorisation in the solver's own `linear_solver_method` and
  `linearsolver(s)` that the entry on the admission of the direct solve below names. What a
  caller sees:
  - A singular or non-finite factorisation, or a non-finite right-hand side, gives a solution of
    `NaN`s: the step returns `MAXITERS`, and the run stops with GeometricIntegratorsBase's warning
    "Solver encountered NaNs in solution at timestep n=…"; a singular LU of a B-spline Jacobian
    raised `SingularException`.
  - The B-spline direct runs of the R2 testset differ from Newton by at most `12.4 eps(T)` in
    `Float32` and `13.5 eps(T)` in `Float64` over five slabs (`scripts/linear_solver_accuracy.jl`),
    and a B-spline direct run at `BigFloat` factorises with GeometricSolvers' generic LU.
  - Each direct step reads the held solver through a field whose type is known only at run time,
    behind a function barrier on the two linear solves alone, so a step allocates no more than at
    `b6369c2`: over 16 B-spline configurations, the bytes of a step (the difference of a 20-step and
    a 10-step run) are equal to those at `b6369c2` in every one (K101). A B-spline direct run
    allocates a fixed 11.7 kB to 439.5 kB more than at `b6369c2`, growing with the slab's unknowns
    (12 to 152); all but 7.6 kB to 12.0 kB of it is the Jacobian of the run's first factorisation,
    which `jacobian_of` builds anew (K101).

  `jacobian!`, `jacobianmatrix` and `linearsolver` are no longer imported from SimpleSolvers. The
  R2 testset of `test/ansatz/tensor_bspline.jl` asserts the LU method, a non-finite datum's stop and
  a direct run at `BigFloat` and at one unknown; `test/integration/geometric_solvers.jl` runs the direct mode on
  `GeometricSolvers.Newton()` and tests `factorise_held`.
- **Compat only: the bounds admit the latest releases of the dependencies.** `Project.toml` and
  `scripts/Project.toml` admit `SimpleSplines` 0.5 and 0.6 (`"0.4, 0.5, 0.6"`), and
  `scripts/Project.toml`, which admitted only 0.3, now admits 0.4 too; 0.4 is the floor of both.
  SimpleSplines 0.5 throws an `ArgumentError` for a mesh that 0.4 built silently and wrong — an
  overflowing domain length, or breakpoints that are not finite and strictly increasing — and
  fixes the derivatives of a periodic basis at the seam. `TensorBSplineAnsatz` builds its meshes
  on `[0, 1]` and on an increasing `xspan`, and of the meshes it built before only four kinds are
  now refused: a span with an infinite end, a span whose length overflows, a span whose length is
  finite but whose breakpoints overflow, and a span too narrow for its cells at the coordinate
  precision, where breakpoints round onto each other. SimpleSplines 0.6 removes the supertypes
  `CompactBasisFunctions.Basis` and `QuasiArrays.AbstractQuasiMatrix` from `AbstractBSplineBasis`.
  Nothing in `src/`, `ext/`, `test/`, `docs/` or `scripts/` dispatches on either, tests
  `isa Basis` or takes the adjoint `b'` of a basis, so no source changes, and the scripts
  environment resolves with SimpleSplines 0.6.6. From SimpleSplines 0.6.2 the `Float64` error of
  the extrapolation of the previous slab is 100.4 `eps` of the sample's largest entry, where
  0.5.0 and 0.6.1 give 64.6, and testset A4c of `test/initial_guess/guess.jl`, which bounded it
  by a fixed `100 * eps(T) * maximum(abs, sample)`, failed. The bound is now `8 G eps(T)
  maximum(abs, sample)`, with `G = max_δ Σ_a |b_a(1 + δ)|` the growth of the top time cell's
  basis beyond its end (37.56 for the fixture), derived in the test's comment from the rounding
  of the projection that sets the coefficients; the test also asserts its premise,
  `2 maximum(abs, c) < maximum(abs, sample)`. The change is in the test alone: the
  extrapolation is the same. No API of this package changes.
- **The ladders, the runs and the long-time settings of the two verification files move into
  `test/helpers/manufactured.jl`**, with their values: `COUPLINGS`, `slab_run`, `box_run`,
  `self_differences`, `wave_run`, `quadrature_energy`, `energy_periods`, the ladder constants and
  `LONG_TIME`, so the tests and `scripts/manual_verification.jl` run one copy of them. The energy
  series of a long-time run come from `slab_run_energies`, `box_wave_run`, `box_run_energies` and
  `energy_errors` there too. Every test of the two files stays. **`xstep` has a docstring**, and
  `test/quality/sources.jl` asserts that every exported name has a docstring of the package or of
  one of its submodules.
- **The admission of the direct linear solve and its refactorisation test are two seams.**
  `check_method` admits `linear_solver = true` on a linear density for an ansatz whose step is
  affine in its unknowns. The admission is one seam, `has_affine_step(ansatz)`, which is
  `is_linear_in_coefficients` for every ansatz of the package. The refusal names the ansatz type
  where the step is not affine and the density where the density is not linear. The step's
  factorisation is the one of the entry above, `direct_method`, and the cache keeps its
  solver: a step factorises when `factorisations` is zero, which is a run's first step and the
  first after `reset!`, or when the parameters the step holds fixed differ from the cache's copy.
  Those parameters are one seam, `held_parameters(block)`, the empty range `1:0`, which no ansatz
  overrides, so the second test never fires and the seam has no user (K184).
- **`LinearTransport`'s density is the doubled field's.** `L = ψ (v₁ + c w₁)` on `D = 2`, with
  component 1 the transported field `u` and component 2 the adjoint field `ψ` of zero data: `ψ`'s
  rows carry the transport equation for `u` and `u`'s rows the adjoint equation for `ψ`, where
  `L = ½u(v + c w)` was a total divergence whose first slab's Jacobian was the zero matrix (K16).
  The Legendre map is degenerate all the same (`p_u = ψ`, `p_ψ = 0`), and the slab step is both
  solvable and measured: at `cells ∈ (5, 10, 20)` with `timestep = 2/cells` and
  `xstep = 0.5/cells`, every step converges in one Newton iteration under both couplings, and the
  first 20-cell slab of `CoefficientRestriction` is non-singular — 132 unknowns, rank 132, smallest
  singular value `2.54e-4` against `1.54e-2`, a ratio of `1.65e-2`. The whole-grid error under
  `CoefficientRestriction` is largest at the free inflow end `x = -0.5`, where that coupling imposes
  no side datum, so the order is read on the grid the initial data alone determine,
  `x ≥ xspan[1] + c t_end`, where the error is `1.29e-7`, `7.16e-8` and `1.07e-8`, orders `0.85` and
  `2.74`. `WeakInitialAndBoundaryConditions` imposes the inflow value as well, and on the whole grid
  its error is `2.15e-6`, `3.96e-7` and `5.44e-8`, orders `2.44` and `2.86`.
  `LinearTransport.problem` builds `D = 2` and takes no `D` keyword, and its `solution_u`,
  `solution_v` and `solution_w` return the pair `(value, 0)`. K16 is closed, and
  `test/problems/linear_transport.jl` asserts the measurement: both couplings at those three meshes,
  at most two Newton iterations per step, the 20-cell Jacobian at full rank with
  `σ_min/σ_max ≥ 1e-3`, and the masked and whole-grid orders at least `1.9` from 10 to 20 cells.
- **The fixed-boundary affine control is held to its own floor.** The slab's Jacobian is
  rank-deficient, and the part of the initial residual outside its range is a floor that no Newton
  step removes: on entry 10 of the generated family it is `1.51e-10` of the initial residual at the
  first slab, and one to five iterations all end there. The floor moves with the machine's
  round-off, and on a `znver4` CI runner a step of the control ended near `4e-8`, above the
  tolerance `1e-8` that the test held every step to. The test now measures each step's floor with a
  dense column-pivoted QR of the step's Jacobian, under the solver's own rank rule, holds the step's
  ratio to the larger of the tolerance and ten times that floor, asserts convergence wherever the
  floor is a tenth of the tolerance or less, and bounds the floor by `√f_reltol`, so that a residual
  independent of the unknowns (floor `1`) fails. An SVD's rank rule is not the solver's: at
  `Float32` it keeps up to four directions fewer on these slabs, and its floor is up to `57` times
  the QR's. `scripts/fb8_floor.jl` prints the floor, the conditioning, the ratio after one to five
  iterations, and both ranks and floors on every slab of the test.
- **CI coverage and cache.** CI uploads coverage from the `Julia 1 - ubuntu-latest` job instead of
  `Julia min`, and a test job saves the Julia cache only when it succeeds.
- **The tests run in CI as seven groups, in one test job per matrix entry:** `core`, `quality`,
  `slow`, `ansatz`, `couplings`, `verification` and `fixedboundary`.
  `test/ci-groups.toml` lists them, and empty `ARGS` runs every group. `slow` keeps the benchmark
  matrix, and the other long files are in the groups by topic. `split = false` runs all groups of
  a CI matrix entry in one job, and `once = ["quality", "verification"]` makes a pull request and
  a push run those two groups on Ubuntu with Julia 1 only; the weekly run, a tag and a run by hand
  run every group on every entry. The required checks are those of a repository without test
  groups: the four `Julia … - default` jobs and the doctests. `.github/workflows/CI.yml`,
  `codecov.yml` and the git hooks in `.githooks/` follow the Harness template, whose `groups` job
  plans the test jobs from `test/ci-groups.toml` and whose hooks check the group files.
- **Test floors for the merged downgrade check.** CI's Downgrade job resolves `Project.toml` and
  `test/Project.toml` together at their lower bounds and requires each bound to be the version it
  resolves to. The `ForwardDiff` floor is in the root `Project.toml`, as the bound
  `"0.10.36, 1"`: `0.10.36` is the lowest release that the resolve of the merged environment
  reaches. `test/Project.toml` holds no bound for it, because the package itself depends on
  `ForwardDiff`.
- **`SimpleSplines` 0.3.5 is the floor**, from 0.3.4. With FFTA 0.3.2 or later loaded beside
  FFTW, as CairoMakie loads it, SimpleSplines 0.3.4 builds the periodic mass solver through
  FFTA's `plan_rfft`, which takes no `flags` keyword. The ansatz with a `Periodic()` boundary then
  raises a `MethodError`, and a weak-multiplier coupling no longer refuses it with an
  `ArgumentError`. SimpleSplines 0.3.5 calls FFTW's method by `invoke`.
- **Repository hygiene.** `figures/` (13 files that nothing referenced), the tracked `.DS_Store`
  files and `rename_error.jl` are deleted.
- **The manual's library page is split by source layer.** One `@autodocs` block documented every
  name of the package on `library.md`, and the generated page reached `224.65 KiB` against
  Documenter's `200 KiB` size threshold once the network family's docstrings landed there, so the
  Documentation workflow failed. The names now sit on eight pages — *Library* for the abstract
  types and the slab core, *The round-off bound*, *The ansatz families*, *The variational
  functional tensor train*, *The Koopman–van Hove wavefunction*, *The method of lines*, *Couplings
  and initial guesses*, and *Example problems and diagnostics* for the problem layer, the
  diagnostics, the separable problem and the submodules — and every block of those pages that
  documents the top-level module names the source files of its layer, which `@autodocs` matches
  by the end of a file's path. A file that no block names leaves its docstrings out of the manual,
  and the build reports it through `checkdocs = :all`.
  `src/diagnostics.jl` sits on the problems page because the *Library* page rendered to
  `201.16 KiB` with it, above the threshold, before the KvH and the variational functional tensor
  train ansätze added their methods of `energy_error`; a local build with both renders *Library* at
  `165.48 KiB` and *Example problems and diagnostics* at `167.92 KiB`.
- **The fixed-boundary Jacobian test reads the Jacobian along directions.** The testset "FB2 the
  Jacobian is the derivative of the residual", in `test/couplings/fixed_boundary_jacobian.jl`,
  took a central difference per unknown, two residuals per column, and that was the costly part
  of the fixed-boundary tests. It now checks `J · d` along three random directions per vector, drawn
  in `Float64` and rounded to `T` from a second seeded generator, `drng = Xoshiro(12)`, so that
  the testset's `rng = Xoshiro(11)` draws the vectors alone, against `directional_differences`,
  the central difference of the residual along `d` with two residuals per direction, to the bound
  `sqrt(eps(T)) · max|J| · ‖d‖₂`. The `‖d‖₂` in place of the `‖d‖₁` of the former entrywise bound
  carried through the product sees a defect in one entry of `J` at a smaller multiple of its size.
  The legs, forms, modes, vectors, element types, the `Newton()` slab and the `1/100` floor are
  unchanged.
- **The hidden-row sum of the per-component lifting test holds to `16 eps(T)`.** The testset "L4
  the lifting acts per component on VectorWave" of `test/couplings/hard_constraint_lifting.jl`
  compares the hidden rows of the two-component run with twice the scalar run's, relative to the
  largest scalar row. On the `Julia 1 - windows-latest` job the difference in `Float64` is
  `3.997e-15`, about `11.4 eps`, above the former `10 eps`. The bound is now `16 eps(T)`; the
  other bounds of the testset stay at `10 eps(T)`. This closes the known issue K60.
- **The inference and JET checks reach the forced residual, and `ForwardDiff.value` is imported in
  the module file.** `test/quality/inference.jl` and `test/quality/jet.jl` run each of their 40
  former entries a second time on a forced problem, with a solution step as `sol`, so that they
  reach `add_forcing!`, `forcing_value`, `forcing_component` and the read of the step's time; the
  box scheme's forced JET checks are `@test_broken` for K61, as its unforced ones are, and repeat
  their reports, so that neither check sees the forced row of `box_residual!` until K61 is fixed.
  `import ForwardDiff: value` moves from `src/baselines/box_scheme.jl`
  to the module's own `import ForwardDiff` line, and the comment of
  `test/quality/explicit_imports.jl` lists every non-public name the package imports, by owner: the
  23 that `check_all_explicit_imports_are_public` reports, where it named nine before. This closes
  the known issues K65 and K68.
- **`VectorWave.problem`'s initial and side data have an inferred return type.** Its
  `ics_function` and `bcs_function` build their tuple of components with `ntuple` over the
  captured `Val(D)` in place of a splatted generator over `1:D`, whose length inference cannot
  see. The data are the same; the non-concrete named tuples they returned had reached
  `transform_field!` in every residual of `HardConstraintLifting` at `D = 2`, and
  `lifting_corner_check` when its cache is built, as runtime dispatches that
  `test/quality/jet.jl` reports.
- **The known issue K34 is closed: CI evaluates the allocation assertions under
  `Base.JLOptions().check_bounds != 1`.** Every `julia-actions/julia-runtest` step of
  `.github/workflows/CI.yml` runs with `check_bounds: auto`, and ParallelTestRunner starts its
  workers from `Base.julia_cmd()`, which carries the parent's `--check-bounds` setting, so the guard
  is true in CI and the assertions run there.
- **The four longest test files are shorter, toward 180 s each in their group's own process.**
  `test/couplings/fixed_boundary.jl` (592 s cold on this machine) is split into four files of the
  group `fixedboundary`, each in `TESTS` with a label that starts with `Fixed boundary`:
  `fixed_boundary_gradient.jl` (FB1), `fixed_boundary_jacobian.jl` (FB2),
  `fixed_boundary_steps.jl` (FB0, FB3–FB16, N14 and FB18), and `fixed_boundary.jl` itself, which
  keeps FB17. The testsets move unchanged, and the helpers they share move unchanged to
  `test/helpers/fixed_boundary_setup.jl`.
  `test/integration/benchmark.jl` (341 s) starts the smoke matrix once, under `Benchmark matrix`,
  and "the timing record", "each run in its own process" and "one table per problem and final
  time" read its archives, where each ran the matrix itself. Its costliest testset, "a run that
  throws is a result", whose rows run in child processes, moves unchanged to
  `test/integration/benchmark_failures.jl`, labelled `Benchmark matrix: failures` in the group
  `slow`, which also holds the two testsets on the backtraces that the renderer and the driver
  write, and the helpers the two files share move unchanged to
  `test/helpers/benchmark_setup.jl`. The times are the census of
  2026-11-15 on this machine at Julia 1.13.4; no tolerance changes. The census also split
  `test/ansatz/network.jl` and `test/initial_guess/trained_hidden_layer.jl`; the multiplier
  network's tests go with the retirement (the entry *The multiplier network and its families are
  removed*), and `test/ansatz/network.jl` keeps the fixed-boundary ansatz's testsets.
- **A reference comparison matches the nodes as it matches the times.** `reference_error` in
  `scripts/benchmark.jl` finds a coarse run's node on the finer grid with `shared_index`, the
  lookup that already found its times: the nearer of the two sorted neighbours, accepted within a
  relative `1e-12` or within `1e-12` times the span of the finer run's values. A node of the finer
  grid one unit in the last place below the coarse node was refused before, while a time one unit
  off was accepted. The absolute term matches a node or a time a rounding error away from a shared
  `0.0`, such as `-0.3 + 3 * 0.1` against the middle node of `xspan = (-0.5, 0.5)`, which both
  matches refused before. This closes the known issue K55.
- **The renderer, the archive reader and the benchmark driver write the backtrace of a failure.**
  The `catch` of `scripts/figures.jl` that skips a figure it cannot draw, the one of `load_runs` in
  `scripts/archives.jl` that skips an archive it cannot read, and the one of `run_row` in
  `scripts/run_benchmark.jl` that reports a child process it cannot start keep their one-line
  report and also write the exception with its backtrace to `stderr`, as `scripts/run_family.jl`
  does.
- **Every derivative of a `LagrangianDensity` has the type of its arguments.** `derivative_u`,
  `derivative_v` and `derivative_w` promote a derivative that is built as an integer literal, such
  as the wave density's `∂L/∂u = 0`, to the arguments' type, and never narrow a wider value: a
  density with `Float32` parameters gives `Float32` for `.u`, `.v` and `.w` of `derivatives` at
  `Float32` arguments. This closes the known issue K14.
- **A problem constructor refuses an `xstep` so small that the span holds more grid points than an
  `Int` counts with an `ArgumentError` that names `xstep`**, where `Wave.problem(xstep =
  nextfloat(0.0))` threw `InexactError: Int64(Inf)`. A zero or a negative step keeps its own
  message, "xstep must be positive", which `test/problems/lagrangian_problem.jl` now asserts. This
  closes the known issues K36 and K37.
- **The bubble fit of a `FixedBoundaryNetwork` keys its workspace on the method converted to the
  slab's element type.** `FixedBoundaryFit{ST}` holds a `BubbleGreedy{NTuple{2, ST}}`, in place of
  the abstract `BubbleGreedy`, and compares it by value, so a `BigFloat` slab keeps its dictionary
  across fits. `bubble_atoms` converts the ends of the three ranges to the element type before it
  builds them, so each atom is computed in that type and not in `Float64`.
- **The helper `multiplier_momentum` of `test/couplings/weak_multipliers.jl` asserts that every
  step of its `integrate!` run converged.** This closes the known issue K31.
- **The side-data testset of `test/couplings/weak_multipliers.jl` runs on `xspan = (0.1, 0.7)`**,
  which is not symmetric about the middle of the domain, and asserts that the data at its two ends
  are separated, so a target with the left and right data swapped fails it. This closes the known
  issue K35.
- **`quality_problem` of `test/helpers/quality_cases.jl` loses its unreachable `throw`**: every
  caller passes `D = 1` or `D = 2`. This closes the known issue K71.
- **Seven known issues of the docstrings, the manual, the docs build and this file are closed.**
  The `coupling_data` and `ansatz_data` docstrings say that a block is built once for each cache
  an integrator builds, not once per integrator. The docstrings of `Predictor` and
  `predictor_force!` say that the predictor integrates the unforced equation and only the solved
  slab reads the forcing. The docstring of `HardConstraintLifting` and the couplings page say that
  the side data are met exactly, that the bottom datum is the linear blend of its values at the
  ansatz's space nodes and the side value beyond the outer nodes, and that the projection vanishes
  at the nodes alone on a tensor B-spline ansatz; the lifting's other docstrings no longer say the data are imposed "by construction".
  `docs/make.jl` passes `repo` as `Remotes.GitHub("JuliaGNI", "MultisymplecticIntegrators.jl")`,
  so the docs build no longer warns that it cannot determine the repository root URL, and
  `docs/Project.toml` requires Documenter 1, which defines `Remotes`. The entries above name the
  test group that each long test file joins, list `JET` and not `ForwardDiff` among the test
  bounds, and put the `ForwardDiff` floor in the root `Project.toml`; the preamble no longer says
  that this file holds no entries. This closes the known issues K49, K67, K73, K74, K75, K80 and
  K82. Two findings of the audit of 2026-10-31 are recorded as the known issues K83, the size of
  `src/couplings/weak_multipliers.jl`, and K84, the dense slab Jacobian.
- **The extrapolation of the previous slab on a `TensorBSplineAnsatz` allocates nothing after the
  first step.** The block holds the time functions' derivatives at the top of the slab,
  `top_derivatives`, built once with the cache as a matrix of the ansatz's float type, whose
  second column `top_values!` also reads, and the buffer of the expansion, `top_expansion`, where
  `evaluate!(sample, ::PreviousSlab, …)` evaluated the time basis and allocated an
  `nx × D × (degree + 1)` array at every call. The known issue K83 also records the
  scalar loops of `src/couplings/weak_multipliers.jl` that a `mul!` on its trace tables would
  replace.
- **`GeometricSolutions = "0.7.2"` is the bound of `Project.toml` and of `scripts/Project.toml`,
  and GeometricSolutions 0.6 is no longer supported.** GeometricSolutions 0.7.1 counts the steps of
  a time series with `ntimesteps`, which `ntime` of a `LagrangianPDEProblem` now calls (see the
  bug fix "A span of whole steps keeps its last step"), and 0.7.2 declares `ntimesteps` public, so
  the package imports no internal name for it. GeometricSolutions 0.7.2 requires GeometricEquations
  0.21.8, so the `GeometricEquations` floor of `Project.toml` is `"0.21.8"`, the lowest version
  that resolves with it.
- **The package allows GeometricSolutions 0.8**: the bound `"0.7.4"` of `Project.toml` and of
  `scripts/Project.toml` becomes `"0.7.4, 0.8"`. The one breaking change of 0.8 is that `TimeSeries`
  loses the type parameter `N`, its number of steps. No code of this package names a parameter of
  `TimeSeries`, so nothing else changes.

### Bug Fixes

- **`benchmark_run` in `scripts/benchmark.jl` returns a record for a multisymplectic Runge–Kutta run
  whose `K` has full rank.** Under such a `K`, the dynamical state `a` and the grid state `z` of a
  trace can have the same length, and `multisymplectic_residual` refuses a plain vector that can be
  either, as for `GaussLegendreMRK(1, 1)`. The script passed its two tangents as plain vectors, so
  `benchmark_run` threw an `ArgumentError` after the integration and the run's data were lost. It
  now passes them as `(; a = …)` or `(; z = …)`, after the field of the trace whose length they
  take. The tangents hold the same numbers, so the residuals of all other runs are unchanged. The
  registered families hold no such run, so no row of the benchmark matrix changes.

- **`noether_charge` returns the charge for `BigFloat` traces of a `MultisymplecticPDEProblem` on
  Windows.** There, `frexp` returns the exponent of a `BigFloat` as an `Int32`, and a helper of the
  split sum takes an `Int`, so the call threw a `MethodError`. The product of two factors now
  returns its exponent as an `Int` on every platform. No value on another platform changes.

- **`energy_error` returns the absolute deviation where the first energy is round-off, and the known
  issue K223 is closed.** The canonical energy of `LinearTransport` with `ψ ≡ 0` is zero. On a
  moving mesh its first value was round-off and not exactly zero, so the function divided round-off
  by round-off: `WarpedSplineAnsatz` and `CoMovingSplineAnsatz` runs returned maxima between 0.24
  and 14. The deviation is now absolute where the first energy is at most `64 eps(T)` times the
  round-off scale of its own terms, which is the change of the energy sum under a perturbation of
  each field by its largest value on the trace. The same runs return at most 8e-16 in `Float64` and
  2.6e-7 in `Float32`. An energy above that limit keeps its relative deviation. The rule holds for
  the runs whose traces lie on the nodes of a space rule; the box scheme, `MethodOfLines` and the
  methods with an energy series of their own still take the absolute form for a first energy of
  exactly zero only. K223 is removed from `KNOWN_ISSUES.md`.

- **The benchmark driver takes the mass and L² drifts of `LinearTransport` from the traces of the
  run, and the known issue K224 is closed.** `mass_rel_drift` and `l2_rel_drift` compared the output
  grid with the exact initial data, so they held the projection error and the error of that grid.
  They are now relative to the first trace, under the space rule of the method, and
  `mass_projection_error` and `l2_projection_error` hold the error of the initial projection. The
  keys `mass_rel_drift_exact` and `l2_rel_drift_exact` hold the drifts of the exact solution at the
  same times, physical nodes and weights. The case `transport-per-bspline-smoke` also drops `n = 4`
  and takes the default time rule, which closes the half of K225 on the driver. Its drifts are
  6.9e-16 for the mass and 8.4e-16 for the L² norm, where the archive held 6.45e-5 and 2.18e-3.
  `transport_drift_diagnostics` in `scripts/physics_diagnostics.jl` computes the values, and the
  self-check covers it. K224 is removed from `KNOWN_ISSUES.md`.

- **The two-dimensional V-FTT cases of the benchmark driver record their field error, and the known
  issues K221, K228 and K229 are closed.**
  - `longtime-vftt-variational` and `longtime-vftt-rk4-control` take 48 nodes per axis, from 20,
    which did not resolve their Gaussians. Their relative L² errors against the spectral reference
    at `t = 0.9` are 3.73 and 3.75, where the zero field has 1 (K221).
  - `sep-2d-vftt-w1` and `sep-2d-vftt-overlap` record an error of 0.191 each. The cases in four and
    six dimensions have no reference, and their `error_kind` is `no_reference` in place of `none`
    (K228).
  - `sep-2d-vftt-smoke` has the label "Separable 2D φ⁴ Two Atoms · VariationalFTT", because no
    waves of its two atoms meet in the run. Its state, its stem and its error of 1.73 are unchanged
    (K229).
  - Each of these two-dimensional cases archives the reference's own error estimate as
    `oracle_refinement_diff`, at most 1.3e-5. K221, K228 and K229 are removed from `KNOWN_ISSUES.md`.

- **`Wave.density` preserves `Float32` element types when `m` or `β` is passed as `Float64`.**
  `Wave.density` converts `m` and `β` to `float(typeof(params.c))` before building the symbolic
  Lagrangian, so `Wave.density(; params = (c = 0.5f0,), m = 1.0, β = 0.5)` returns `Float32` from
  the density and all three partial derivatives instead of promoting to `Float64`, while integer
  `params.c` (such as `c = 1`) still accepts floating-point `m` and `β`.

- **`TensorBSplineAnsatz` refuses `x_boundary = InflowOutflow()` with an `ArgumentError`, and the
  known issue K164 is closed.** The constructor throws "TensorBSplineAnsatz does not take
  x_boundary = InflowOutflow(), which only SpatialELMAnsatz supports" before any work; it threw a
  `MethodError: no method matching constraint_coefficients(::InflowOutflow)` from SimpleSplines.
  `SpatialELMAnsatz` is the only ansatz that supports `InflowOutflow()`; `NestedSymbolicAnsatz`
  already refused it with an `ArgumentError`, which a test now covers. The other SimpleSplines
  boundary conditions of `TensorBSplineAnsatz` are unchanged. K164 is removed from
  `KNOWN_ISSUES.md`.

- **The nonlinear Dirichlet `VectorWave` benchmark problem follows the side-data contract of
  `LagrangianPDEProblem`.** `_nonlinear_dirichlet_vector_wave_problem` in
  `scripts/nonvlasov_benchmark.jl` returned `(u = (z, z), v = (z, z), w = (z, z))` from
  `bcs_function`, a layout that did not follow the documented contract: `left` and `right`, each
  `(u, v, w)` of `D` vectors. It now returns
  `(left = (u = z, v = z, w = z), right = (u = z, v = z, w = z))`. A method that reads
  `bcs_function`, such as the Dirichlet lift of `SpatialELMAnsatz`, needs the new layout.

- **`SimpleSplines` 0.4 is the floor, from 0.3.5, and the known issue K114 is closed.** The Low
  Vlasov slabs evaluate a spline in place with `evaluate!`, which the package imports from
  SimpleSplines as `spline_evaluate!`, and SimpleSplines 0.3.5 does not define it: the function
  first appears in 0.4.0. At the old floor every Low Vlasov step failed with `UndefVarError:
  spline_evaluate! not defined`, and the Downgrade job, which resolves each bound to the version it
  names, reported 14 such errors. Of the 29 SimpleSplines names that `src/`, `ext/` and `test/`
  use, 0.3.5 lacks only `evaluate!` and 0.4.0 lacks none; at 0.4.0 the three Low Vlasov problem
  files pass 174, 231 and 237 tests. The bound of `Project.toml` is `SimpleSplines = "0.4, 0.5, 0.6"`,
  which supersedes the floor of the entry *`SimpleSplines` 0.3.5 is the floor*. K114 is removed
  from `KNOWN_ISSUES.md`.

- **Aqua's "Unbound type parameters" check passes again.** The internal helper
  `_low3d_scaled_prod`, which keeps a 3D3V Liouville weight as a significand and a binary exponent,
  took `factors::NTuple{N, T}`, whose `T` is unbound for an empty tuple. It now takes
  `Tuple{T, Vararg{T}}`, which needs at least one factor; every call passes two to four. Its value
  for one, two and three factors in `Float64` and `Float32` has a test against a `BigFloat`
  product.

- **A span of whole steps keeps its last step.** `ntime(problem)` and the time grid of
  `GeometricSolution(problem)` both came from the float range `t₀:h:t₁`, which drops the last step
  where `(t₁ − t₀)/h` rounds just below an integer: at `h = λ/21` over `t₁ = 5λ` (λ the 100 GHz
  wavelength in cm) the quotient is `104.99999999999999`, and `integrate` took 104 steps of 105 and
  ended at `t = 1.485` instead of `1.499`. In a sweep of `h = λ/k`, `k = 1:200`, over the spans
  `mλ`, `m = 1:10`, 183 of 2000 `Float64` spans and 92 of 2000 `Float32` spans dropped a step.
  `ntime(problem::LagrangianPDEProblem)` is now `GeometricSolutions.ntimesteps(t₀, t₁, h)`, the
  counting rule of GeometricSolutions 0.7.1: a count `n` whose end `t₀ + n·h` lies within
  `8 eps(T) max(|t₀|, |t₁|)` of `t₁` fills the span, and otherwise the count rounds down, so a span
  that whole steps do not fill still ends at the last whole step before `t₁`. The package no longer
  has its own `GeometricSolution(problem::LagrangianPDEProblem, args...)` method: the generic
  `GeometricSolution(problem)` of GeometricSolutions 0.7.1 builds its `TimeSeries(t₀, t₁, h)` with
  the same rule, so the step count of the problem and of its solution agree. A run over such a
  span now takes one more step than before and ends at `t₁`; runs over other spans are unchanged.
  The package needs GeometricSolutions 0.7.2 for this, as the `[compat]` entry under "Changed"
  records.
- **The box scheme takes each box's width from the grid.** `box_residual!` used `xstep(problem)` as
  the width of every box, while `xgrid(problem)` has `round(Int, Δx / xstep) + 1` equally spaced
  nodes, so its step is `Δx` over that count and is `xstep` only where `xstep` divides the span.
  Where it does not, as at `xstep = 0.3` on `[0, 1]`, whose grid step is `1/3`, `integrate(problem,
  BoxScheme())` discretised `w = ∂u/∂x` and the flux over a width other than the grid's and solved
  a different scheme from the one on the grid it reports. Each box now has the width
  `grid[j + 1] - grid[j]`. Where `xstep` divides the span, results change at round-off only; where
  it does not, `BoxScheme` results change.
- **A 1D1V Fourier-field particle stays in the half-open `xspan` when a step ends a hair left of
  its start.** `ComposedFlowMapVlasov`, `PoincareGeneratingVlasov` and `Type2GeneratingVlasov` on a
  `LowVlasovProblem` wrapped a position `x1` with `x_a + mod(x1 - x_a, L)`, and `mod` rounds to `L`
  when `x1` lies just below `x_a`: with `x_a = 0` and `L = 17`, `x1 = -1e-18` was stored as `17.0`,
  which is the right end `x_b`, outside the half-open `xspan` that `integrate` documents. A
  position that rounds to `x_a + L` is now stored as `x_a`, the guard the 2D2V and 3D3V
  integrators already have; a non-finite position stays non-finite. Only a particle that lands
  within rounding of `x_a` from the left is affected, so other runs are unchanged.
