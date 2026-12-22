```@meta
CurrentModule = MultisymplecticIntegrators
```

# From the old stack

Every feature of the old stack at `294f023`, the test file and the testset that check it on this
version, and the page of this manual that documents it. A row that held no functionality of its own
names the pull request that removed it.

| # | feature at `294f023` | test file | testset | page |
|--:|:--|:--|:--|:--|
| 1 | `Wave`, `SineGordon`, `LinearTransport` problems, with exact solutions and energies | `test/problems/lagrangian_problem.jl` | "the wave functions see the problem's parameters", "the sine-Gordon functions see the problem's parameters" and "the transport functions see the problem's parameters" for the exact solutions; "S2a the energy density is the density's Hamiltonian" of `test/diagnostics.jl` for the wave energy | [Example problems and figures](problems.md) and [Diagnostics](diagnostics.md) |
| 2 | Lagrangians as Symbolics expressions, derivatives generated | `test/problems/lagrangian_density.jl` | "the wave density against its closed form" | [Example problems and figures](problems.md) |
| 3 | Full-multiplier spline Galerkin (`Galerkin_Bspline_Integrator`), with `multiplier_stride` | `test/couplings/weak_multipliers.jl` | "A2a the plane wave" | [The B-spline family](bspline.md) |
| 4 | Dirichlet spline Galerkin with an initial multiplier (`Galerkin_Dirichlet_Bspline_Integrator`) | `test/couplings/weak_multipliers.jl` | "A1a the Dirichlet reference" | [The B-spline family](bspline.md) |
| 5 | Full-restriction spline Galerkin (`Galerkin_Full_Restriction_Bspline_Integrator`) | `test/couplings/coefficient_restriction.jl` | "A1c the full-restriction reference" | [The B-spline family](bspline.md) |
| 6 | Space-time spline wave integrator (`SpaceTime_Spline_Wave_Integrator`), linear, factorised once | `test/ansatz/tensor_bspline.jl` | "A1b the space-time spline equivalence", and "R2 linear_solver = true direct LU path and linearity guards" | [The B-spline family](bspline.md#The-direct-linear-solve) |
| 7 | Bilinear FEM wave integrator (`FEM_Multisymplectic_Integrator`), with `:exact` and Taylor start-up and BDF2 velocity | `test/ansatz/tensor_bspline.jl` | "A1a the FEM equivalence at degree 1" | [The B-spline family](bspline.md) |
| 8 | Network integrator (`NN_PDE_Integrator`), `:Fully` and `:Partially` | — | — | **retired**: the multiplier network is removed, as `CHANGELOG.md` records |
| 9 | Multiplier bases `:BSplineDirichlet` and `:Lagrange` (nodal) | `test/couplings/weak_multipliers.jl` | "A3a the two bases agree as the mesh refines" | [The B-spline family](bspline.md) |
| 10 | Symbolic network (a hand-built Symbolics expression) | — | — | **retired**: the symbolic ansatz with weak multipliers is removed, as `CHANGELOG.md` records; [the method of lines](method_of_lines.md) solves a nested symbolic chain |
| 11 | SINDy integrator (`Sindy_PDE_Integrator`, a closed-form symbolic ansatz) | — | — | **retired**: removed with the symbolic ansatz, as `CHANGELOG.md` records; [the method of lines](method_of_lines.md) solves a nested symbolic chain where the side data of `u` vanish, or where the condition is periodic and prescribes no side value, and a run with prescribed nonzero side values of `u` takes a `TensorBSplineAnsatz(…; x_boundary = Free())` under `WeakInitialAndBoundaryConditions()` ([The B-spline family](bspline.md)) |
| 12 | ELM (`ELM_PDE_int`): random-feature hidden layers, output layer solved | — | — | **retired**: the ELM family on the multiplier network is removed, as `CHANGELOG.md` records; [the spatial ELM ansatz](spatial_elm.md) expands the field in a fixed spatial basis of features |
| 13 | ELM's LSGD training of the hidden layers | — | — | **retired**: the training of the hidden layers is removed, as `CHANGELOG.md` records; [the spatial ELM ansatz](spatial_elm.md) builds its spatial basis once, when it is constructed |
| 14 | ELM's direct least-squares branch (`IPMT <: ELM`, `problem_matrix_assemble`) | — | — | **retired**: removed with the ELM family, as `CHANGELOG.md` records; [the spatial ELM ansatz](spatial_elm.md) |
| 15 | TrialNN (`TrialNN_PDE_int`): hard-constraint trial solution, no multipliers | `test/couplings/hard_constraint_lifting.jl` | "L5 a B-spline ansatz runs under the lifting" | [The B-spline family](bspline.md); the trial solution on the multiplier network is retired, as `CHANGELOG.md` records |
| 16 | TrialNN's PINN pre-training branch, and `PINN_for_init.jl` | — | — | **retired**: removed with the TrialNN family, as `CHANGELOG.md` records |
| 17 | Orthogonal greedy seed `OGA2D` | — | — | **retired**: removed with the multiplier network, as `CHANGELOG.md` records |
| 18 | Exact-solution initial guesses | `test/initial_guess/guess.jl` | "A4a every option converges to the same solution" | [The initial guess](guess.md) |
| 19 | Momentum carry between slabs; the hard-constraint lifting has none, on purpose | `test/couplings/weak_multipliers.jl` | "A1c the momentum carry" | [The B-spline family](bspline.md) |
| 26 | Vector-valued fields, `D > 1` | `test/problems/vector_wave.jl` | "each component carries its own standing wave, component-major" | [Example problems and figures](problems.md) |
| 20 | `show_status` error reports against the exact solution | `test/diagnostics.jl` | "the error of a run against the exact solution" | [Diagnostics](diagnostics.md) |
| 21 | Quadrature values per step returned by `integrate!` | `test/integration/integrator_shell.jl` | "the trace of every step, at the quadrature nodes" | [Library](library.md) |
| 22 | The scripts' scans: energy, phase drift, regularisation, profiling, parallel sweeps | `test/integration/benchmark.jl` | "the drift and the charge a run archives" | [Verification](verification.md#The-scans-and-the-benchmark-matrix); the parallel sweeps `scripts/parallel_run.sh` and `scripts/parallel_run_sindy.sh` were a loop over registry entries and were removed by #34; the regularisation scan was the multiplier network's and is retired with it, as `CHANGELOG.md` records |
| 23 | `NN_PDE_LSGD_int.jl` | — | — | **no own functionality**: an older copy of row 8, removed by #25 |
| 24 | `Lagrangian_PDE_solution.jl` (`LPDE_solution`) | — | — | **no own functionality**: never included, superseded by `GeometricSolution`, removed by #25 |
| 25 | `solvers.jl` (`initsolver` with backtracking) | — | — | **no own functionality**: never included, names undefined at load, removed by #25 |

Row 1's tests check the wave energy and the sine-Gordon vacuum energy: "the vacuum has zero energy"
of `test/problems/sine_gordon.jl` checks that the sine-Gordon energy density is zero at the vacuum
and `½(c v² + w²) + 2` at `u = π`. The transport energy is checked only for its element type, by
"a Float32 problem evaluates its energy in Float32" of `test/problems/linear_transport.jl`, and the
sine-Gordon energy for its element type too, by "a Float32 SineGordon problem evaluates its energy
in Float32" of `test/problems/lagrangian_problem.jl`.
Row 3's `multiplier_stride` is gone: every trace function
carries a multiplier, the corners excepted. Row 7 needs no start-up, because the step is a one-step
form, and its velocity is the ansatz's `∂u/∂t̂ / h`. Row 19's carry is each coupling's; the lifting
carries none, and the other couplings' carries are tested in
`test/couplings/coefficient_restriction.jl` and `test/couplings/weak_multipliers.jl`.
