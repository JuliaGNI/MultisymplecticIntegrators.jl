| method | stored numbers | unknowns of a solve | h | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | mass | J | H | iterations | evaluations | seconds | status |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| leaf | 9 | 12 | 0.0025 | 1.8e-03 | 3.6e-03 | 3.9e-03 | 1.07 | 1.11 | 0.1 | yes | 1.9e-05 | < 1e-12 | 7.2e-01 | 5.4e-06 | 433 | 219777 | 3.2 | converged |
| slab, `n = 9` | 9 | 18 | 0.0025 | 3.1e-01 | 4.2e-01 | 7.3e-01 | 1.74 | 1.74 | 0.4 | yes | 8.4e-04 | 9.9e-10 | 5.7e-01 | 4.9e-02 | 160 | 34596 | 0.28 | converged |
| slab, `n = 18` | 18 | 36 | 0.0025 | 2.8e-02 | 1.9e-01 | 3.5e-01 | 1.83 | 1.83 | 0.4 | yes | 3.7e-03 | 3.8e-12 | 7.0e-01 | 2.3e-02 | 160 | 69192 | 0.17 | converged |
| slab, `n = 36` | 36 | 72 | 0.0025 | 4.0e-03 | 3.6e-02 | 8.6e-02 | 2.41 | 3.32 | 0.2 | no | 7.5e-03 | < 1e-12 | 7.2e-01 | 1.9e-03 | 160 | 138384 | 0.27 | converged |
| slab, `n = 72` | 72 | 144 | 0.0025 | 1.3e-04 | 1.4e-03 | 1.2e-02 | 9.06 | 28.86 | 0.1 | no | 8.4e-03 | < 1e-12 | 7.2e-01 | 5.9e-06 | 160 | 276768 | 0.78 | converged |
| semi-Lagrangian, `n = 9` | 9 | 9 | 0.0025 | 3.1e-01 | 4.2e-01 | 8.3e-01 | 1.96 | 2.05 | 0.1 | yes | 4.4e-02 | 1.0e-04 | 3.1e-01 | 1.2e-01 | 960 | 9440 | 0.00067 | converged |
| semi-Lagrangian, `n = 18` | 18 | 18 | 0.0025 | 2.8e-02 | 1.9e-01 | 4.3e-01 | 2.23 | 2.53 | 0.1 | yes | 4.7e-02 | 2.4e-05 | 4.7e-01 | 1.2e-01 | 960 | 18880 | 0.0025 | converged |
| semi-Lagrangian, `n = 36` | 36 | 36 | 0.0025 | 4.0e-03 | 3.6e-02 | 1.5e-01 | 4.10 | 10.03 | 0.1 | no | 2.3e-02 | 8.8e-06 | 6.6e-01 | 3.5e-02 | 960 | 37600 | 0.01 | converged |
| semi-Lagrangian, `n = 72` | 72 | 72 | 0.0025 | 1.3e-04 | 1.4e-03 | 3.3e-02 | 24.53 | 47.29 | 0.2 | no | 8.7e-03 | 6.1e-06 | 7.1e-01 | 8.0e-03 | 960 | 75520 | 0.051 | converged |
| leaf | 9 | 12 | 0.01 | 1.8e-03 | 3.6e-03 | 4.0e-03 | 1.09 | 1.14 | 0.1 | yes | 2.6e-04 | < 1e-12 | 7.2e-01 | 8.5e-05 | 170 | 75905 | 1.1 | converged |
| slab, `n = 9` | 9 | 18 | 0.01 | 3.1e-01 | 4.2e-01 | 7.4e-01 | 1.74 | 1.74 | 0.4 | yes | 1.3e-02 | 9.9e-10 | 5.7e-01 | 4.8e-02 | 40 | 8676 | 0.02 | converged |
| slab, `n = 18` | 18 | 36 | 0.01 | 2.8e-02 | 1.9e-01 | 3.6e-01 | 1.87 | 1.87 | 0.4 | yes | 5.7e-02 | 3.8e-12 | 6.9e-01 | 2.1e-02 | 40 | 17352 | 0.034 | converged |
| slab, `n = 36` | 36 | 72 | 0.01 | 4.0e-03 | 3.6e-02 | 1.5e-01 | 4.17 | 10.20 | 0.2 | no | 1.0e-01 | < 1e-12 | 7.1e-01 | 1.1e-03 | 40 | 34704 | 0.067 | converged |
| slab, `n = 72` | 72 | 144 | 0.01 | 1.3e-04 | 1.4e-03 | 1.4e-01 | 103.73 | 417.04 | 0.1 | no | 1.1e-01 | < 1e-12 | 7.1e-01 | 1.8e-06 | 40 | 69408 | 0.18 | converged |
| semi-Lagrangian, `n = 9` | 9 | 9 | 0.01 | 3.1e-01 | 4.2e-01 | 7.2e-01 | 1.70 | 1.80 | 0.1 | yes | 1.1e-01 | 4.6e-04 | 1.0e-01 | 2.9e-01 | 280 | 2800 | 0.00017 | converged |
| semi-Lagrangian, `n = 18` | 18 | 18 | 0.01 | 2.8e-02 | 1.9e-01 | 3.7e-01 | 1.91 | 1.95 | 0.1 | yes | 6.7e-02 | 1.5e-04 | 3.6e-01 | 2.0e-01 | 280 | 5600 | 0.00052 | converged |
| semi-Lagrangian, `n = 36` | 36 | 36 | 0.01 | 4.0e-03 | 3.6e-02 | 1.3e-01 | 3.58 | 7.77 | 0.1 | no | 3.2e-02 | 9.6e-05 | 6.2e-01 | 5.7e-02 | 280 | 11040 | 0.0051 | converged |
| semi-Lagrangian, `n = 72` | 72 | 72 | 0.01 | 1.3e-04 | 1.4e-03 | 1.9e-02 | 13.69 | 13.69 | 0.4 | no | 1.7e-02 | 8.5e-05 | 7.1e-01 | 5.1e-03 | 280 | 22000 | 0.01 | converged |

The equation is `u_t + (c u)ₓ = 0` with `c = 1 + 0.3 sin 2πx` on the unit period to `T = 0.4`. The
data are the pulse of `LeafReferences` in `test/helpers/leaf_references.jl`. The leaf family has
three Gaussian atoms. A co-moving spline has one speed for the whole period and refuses this
law. `J` is no invariant of this law, so its column shows how much the solution changes it.

An error is the `L²` error of `u` over the norm of the exact solution, on 1024 points.

- **stored numbers**: the numbers that a method carries from one step to the next. The fixed
  masses of the leaf family count, and the second field of a slab, which is zero, does not.
- **h**: every method runs with the same two steps. All have the order 2 in time, except that the
  semi-Lagrangian method is exact in time where the characteristics are straight, which they are
  for a constant speed and for Burgers. The baselines have cubic splines in space, or the order 4.
- **start**: the error of the state from which the run starts.
- **best**: the smallest error that was found among the states that the method can hold. For a
  spline it is the `L²` projection, for a co-moving spline the smallest over 16 shifts and the
  shift of the run. For the leaf family it is the smallest over fits from the state of the run and
  from other starts: a fixed one and 24 random ones around the state of the run for Burgers,
  four fixed distances of the atoms for two solitons. A closer state is not excluded. The state of
  the multisymplectic method is read as the cubic spline through its values on the grid, at the
  start those of the state from which the method starts, by its own rule.
- **factor**: the error of the run over the best error at the same time. The largest is over the
  times `T/4`, `T/2`, `3T/4` and `T`, or the steps next to them.
- **time error**: the relative difference at `T` from the run with the step `h/2`.
- **mass, J, H**: the largest relative change of `∫u dx`, of `½∫u² dx` and of the Hamiltonian from
  their values at the start of the run. The leaf family has a fixed mass. For the others the
  integrals of the spline are taken by the Gauss rule with five points in a cell, but the mass and
  `J` of the multisymplectic method by its own rule, on the values that it stores.
- **iterations**: the sum over the steps. For the semi-Lagrangian method a step counts the largest
  number of fixed-point iterations for one foot.
- **evaluations**: the calls of the density or of its gradient at a point, or of the interpolant.
  A call with dual numbers is one call. The checks that a method makes before its first step
  count too. For the leaf family of Burgers they are most of the calls, because the search for a
  shock reads the density at many points.
- **seconds**: one run after a run of two steps, on one thread, with the checks that a method
  makes before its first step. They measure these implementations.
- A run with a step that did not converge shows no errors.

Run on commit `7a1f184f` with Julia 1.13.5 on cortex-x925 with the load 2.2.
