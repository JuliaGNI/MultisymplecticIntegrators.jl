| method | stored numbers | unknowns of a solve | h | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | mass | J | H | iterations | evaluations | seconds | status |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| leaf | 9 | 12 | 0.0025 | 1.8e-03 | 1.8e-03 | 1.8e-03 | 1.00 | 1.00 | 0.25 | yes | < 1e-12 | < 1e-12 | < 1e-12 | < 1e-12 | 400 | 459521 | 5.3 | converged |
| slab, `n = 9` | 9 | 18 | 0.0025 | 3.1e-01 | 2.2e-01 | 6.1e-01 | 2.75 | 2.75 | 1 | yes | 1.4e-03 | < 1e-12 | < 1e-12 | < 1e-12 | 400 | 86436 | 0.4 | converged |
| slab, `n = 18` | 18 | 36 | 0.0025 | 2.8e-02 | 2.3e-02 | 2.5e-01 | 11.08 | 11.08 | 1 | no | 5.0e-03 | < 1e-12 | < 1e-12 | < 1e-12 | 400 | 172872 | 0.36 | converged |
| slab, `n = 36` | 36 | 72 | 0.0025 | 4.0e-03 | 3.0e-03 | 3.6e-02 | 11.76 | 11.76 | 1 | no | 9.2e-03 | < 1e-12 | < 1e-12 | < 1e-12 | 400 | 345744 | 0.6 | converged |
| slab, `n = 72` | 72 | 144 | 0.0025 | 1.3e-04 | 8.2e-05 | 1.3e-02 | 160.91 | 160.91 | 1 | no | 9.8e-03 | < 1e-12 | < 1e-12 | < 1e-12 | 400 | 691488 | 1.5 | converged |
| co-moving, `n = 8` | 9 | 17 | 0.0025 | 2.3e-01 | 2.2e-01 | 2.3e-01 | 1.04 | 1.04 | 1 | yes | 2.7e-04 | < 1e-12 | 5.0e-08 | 5.0e-08 | 404 | 154400 | 0.35 | converged |
| co-moving, `n = 17` | 18 | 35 | 0.0025 | 7.1e-02 | 3.1e-02 | 7.1e-02 | 2.24 | 2.24 | 1 | yes | 5.5e-05 | < 1e-12 | 1.3e-08 | 1.3e-08 | 403 | 382500 | 0.77 | converged |
| co-moving, `n = 35` | 36 | 71 | 0.0025 | 4.2e-03 | 3.3e-03 | 4.2e-03 | 1.25 | 1.25 | 0.75 | yes | 8.6e-06 | < 1e-12 | 9.9e-09 | 9.9e-09 | 403 | 1126020 | 2.2 | converged |
| co-moving, `n = 71` | 72 | 143 | 0.0025 | 8.7e-05 | 8.7e-05 | 8.7e-05 | 1.00 | 1.00 | 1 | yes | 2.9e-07 | < 1e-12 | 4.3e-09 | 4.3e-09 | 403 | 3657636 | 8.2 | converged |
| semi-Lagrangian, `n = 9` | 9 | 9 | 0.0025 | 3.1e-01 | 2.2e-01 | 8.6e-01 | 3.88 | 4.07 | 0.75 | no | 9.1e-02 | < 1e-12 | 1.5e-01 | 1.5e-01 | 800 | 10800 | 0.0012 | converged |
| semi-Lagrangian, `n = 18` | 18 | 18 | 0.0025 | 2.8e-02 | 2.3e-02 | 3.6e-01 | 15.87 | 15.87 | 1 | no | 5.4e-02 | < 1e-12 | 9.0e-02 | 9.0e-02 | 800 | 21600 | 0.0075 | converged |
| semi-Lagrangian, `n = 36` | 36 | 36 | 0.0025 | 4.0e-03 | 3.0e-03 | 1.2e-01 | 41.16 | 41.16 | 1 | no | 2.4e-02 | < 1e-12 | 2.7e-02 | 2.7e-02 | 800 | 43200 | 0.016 | converged |
| semi-Lagrangian, `n = 72` | 72 | 72 | 0.0025 | 1.3e-04 | 8.2e-05 | 2.5e-02 | 308.26 | 308.26 | 1 | no | 7.6e-03 | < 1e-12 | 6.7e-03 | 6.7e-03 | 800 | 86400 | 0.093 | converged |
| leaf | 9 | 12 | 0.01 | 1.8e-03 | 1.8e-03 | 1.8e-03 | 1.00 | 1.00 | 1 | yes | < 1e-12 | < 1e-12 | < 1e-12 | < 1e-12 | 100 | 131585 | 1.4 | converged |
| slab, `n = 9` | 9 | 18 | 0.01 | 3.1e-01 | 2.2e-01 | 6.2e-01 | 2.80 | 2.80 | 1 | yes | 2.2e-02 | < 1e-12 | < 1e-12 | < 1e-12 | 100 | 21636 | 0.054 | converged |
| slab, `n = 18` | 18 | 36 | 0.01 | 2.8e-02 | 2.3e-02 | 2.7e-01 | 11.93 | 11.93 | 1 | no | 7.8e-02 | < 1e-12 | < 1e-12 | < 1e-12 | 100 | 43272 | 0.34 | converged |
| slab, `n = 36` | 36 | 72 | 0.01 | 4.0e-03 | 3.0e-03 | 1.6e-01 | 53.94 | 53.94 | 1 | no | 1.3e-01 | < 1e-12 | < 1e-12 | < 1e-12 | 100 | 86544 | 0.17 | converged |
| slab, `n = 72` | 72 | 144 | 0.01 | 1.3e-04 | 8.2e-05 | 1.6e-01 | 2.0e+03 | 2.0e+03 | 1 | no | 1.3e-01 | < 1e-12 | < 1e-12 | < 1e-12 | 100 | 173088 | 0.39 | converged |
| co-moving, `n = 8` | 9 | 17 | 0.01 | 2.3e-01 | 2.2e-01 | 2.3e-01 | 1.03 | 1.03 | 1 | yes | 1.1e-03 | < 1e-12 | 8.0e-07 | 8.0e-07 | 104 | 39200 | 0.086 | converged |
| co-moving, `n = 17` | 18 | 35 | 0.01 | 7.1e-02 | 3.1e-02 | 7.0e-02 | 2.23 | 2.23 | 1 | yes | 2.2e-04 | < 1e-12 | 2.0e-07 | 2.0e-07 | 103 | 96900 | 0.21 | converged |
| co-moving, `n = 35` | 36 | 71 | 0.01 | 4.2e-03 | 3.3e-03 | 4.2e-03 | 1.25 | 1.25 | 0.5 | yes | 3.5e-05 | < 1e-12 | 1.6e-07 | 1.6e-07 | 103 | 286020 | 0.65 | converged |
| co-moving, `n = 71` | 72 | 143 | 0.01 | 8.7e-05 | 8.7e-05 | 8.7e-05 | 1.00 | 1.00 | 0.25 | yes | 1.1e-06 | < 1e-12 | 6.9e-08 | 6.9e-08 | 103 | 931236 | 2.5 | converged |
| semi-Lagrangian, `n = 9` | 9 | 9 | 0.01 | 3.1e-01 | 2.2e-01 | 6.8e-01 | 3.06 | 3.50 | 0.75 | no | 1.2e-01 | < 1e-12 | 2.8e-01 | 2.8e-01 | 200 | 2700 | 0.00029 | converged |
| semi-Lagrangian, `n = 18` | 18 | 18 | 0.01 | 2.8e-02 | 2.3e-02 | 3.1e-01 | 13.64 | 13.64 | 1 | no | 6.4e-02 | < 1e-12 | 1.6e-01 | 1.6e-01 | 200 | 5400 | 0.0039 | converged |
| semi-Lagrangian, `n = 36` | 36 | 36 | 0.01 | 4.0e-03 | 3.0e-03 | 1.1e-01 | 36.05 | 36.05 | 1 | no | 2.8e-02 | < 1e-12 | 4.5e-02 | 4.5e-02 | 200 | 10800 | 0.0033 | converged |
| semi-Lagrangian, `n = 72` | 72 | 72 | 0.01 | 1.3e-04 | 8.2e-05 | 1.2e-02 | 146.75 | 146.75 | 1 | no | 1.6e-02 | < 1e-12 | 3.4e-03 | 3.4e-03 | 200 | 21600 | 0.016 | converged |

The equation is `u_t + uₓ = 0` on the unit period to `T = 1`. The data are the pulse of
`LeafReferences` in `test/helpers/leaf_references.jl`. The leaf family has three Gaussian atoms.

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

Run on commit `7a1f184f` with Julia 1.13.5 on cortex-x925 with the load 2.3.
