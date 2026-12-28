| method | stored numbers | unknowns of a solve | h | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | mass | J | H | iterations | evaluations | seconds | status |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
| leaf | 6 | 8 | 0.05 | 1.4e-08 | 5.3e-09 | 1.1e+00 | 2.1e+08 | 2.1e+08 | 26 | no | 2.6e-04 | < 1e-12 | 1.5e-10 | 1.1e-04 | 976 | 1749122 | 12 | converged |
| multisymplectic, `n = 4` | 16 | 48 | 0.05 | 1.0e+00 | 8.5e-01 | 1.0e+00 | 1.18 | 1.46 | 13 | yes | 4.0e-06 | < 1e-12 | 1.9e+00 | 9.1e-01 | 1560 | 33280 | 0.029 | converged |
| multisymplectic, `n = 8` | 32 | 96 | 0.05 | – | – | – | – | – | – | – | – | – | – | – | 20786 | 874352 | 1.3 | not converged |
| multisymplectic, `n = 16` | 64 | 192 | 0.05 | 4.0e-01 | 4.1e-01 | 1.4e+00 | 3.57 | 3.57 | 26 | no | 5.1e-02 | < 1e-12 | 7.8e-01 | 8.4e-01 | 1560 | 133120 | 0.54 | converged |
| multisymplectic, `n = 32` | 128 | 384 | 0.05 | 1.2e-01 | 1.5e-01 | 1.2e+00 | 7.95 | 9.02 | 19.5 | no | 5.9e-02 | < 1e-12 | 8.2e-02 | 1.5e-01 | 1560 | 266240 | 3.3 | converged |
| multisymplectic, `n = 64` | 256 | 768 | 0.05 | 2.1e-02 | 2.6e-02 | 3.4e-01 | 12.89 | 14.07 | 13 | no | 6.5e-02 | < 1e-12 | 5.5e-03 | 1.2e-02 | 1560 | 532480 | 22 | converged |
| multisymplectic, `n = 128` | 512 | 1536 | 0.05 | 1.8e-03 | 5.2e-04 | 1.3e-01 | 242.95 | 242.95 | 26 | no | 7.8e-02 | < 1e-12 | 1.3e-04 | 3.8e-04 | 1560 | 1064960 | 1.9e+02 | converged |
| leaf | 6 | 8 | 0.2 | 1.4e-08 | 5.3e-09 | 1.1e+00 | 2.1e+08 | 2.1e+08 | 26 | no | 4.0e-03 | < 1e-12 | 3.9e-10 | 1.8e-03 | 294 | 476546 | 3.3 | converged |
| multisymplectic, `n = 4` | 16 | 48 | 0.2 | 1.0e+00 | 8.5e-01 | 1.0e+00 | 1.18 | 1.58 | 13 | yes | 6.4e-05 | < 1e-12 | 1.9e+00 | 9.1e-01 | 395 | 8400 | 0.0087 | converged |
| multisymplectic, `n = 8` | 32 | 96 | 0.2 | – | – | – | – | – | – | – | – | – | – | – | 5401 | 229680 | 0.27 | not converged |
| multisymplectic, `n = 16` | 64 | 192 | 0.2 | 4.0e-01 | 4.1e-01 | 1.5e+00 | 3.65 | 3.65 | 26 | no | 1.2e-01 | < 1e-12 | 7.8e-01 | 8.9e-01 | 509 | 40896 | 0.17 | converged |
| multisymplectic, `n = 32` | 128 | 384 | 0.2 | 1.2e-01 | 1.5e-01 | 1.2e+00 | 8.01 | 12.99 | 19.6 | no | 4.8e-01 | < 1e-12 | 8.0e-02 | 1.5e-01 | 516 | 82688 | 1.1 | converged |
| multisymplectic, `n = 64` | 256 | 768 | 0.2 | 2.1e-02 | 2.6e-02 | 1.1e+00 | 42.52 | 198.92 | 19.6 | no | 8.6e-01 | < 1e-12 | 5.0e-03 | 5.1e-03 | 520 | 166400 | 7.6 | converged |
| multisymplectic, `n = 128` | 512 | 1536 | 0.2 | 1.8e-03 | 5.2e-04 | 1.1e+00 | 2.1e+03 | 2.1e+03 | 26 | no | 8.9e-01 | < 1e-12 | 1.1e-04 | 1.1e-02 | 520 | 332800 | 66 | converged |

The equation is `u_t + u uₓ + uₓₓₓ = 0` on the period 64 to `T = 26`. The data are two free solitons
`12κ² sech²(κ(x − x₀))` with `κ = 0.8` at 12 and `κ = 0.5` at 32. They meet near `t = 13`. The leaf
family has two `sech²` atoms. Its large factor in the collision is a limit of the family, which the
section on the collision describes. After the collision the solution is close to a state of the
family, but the run has the solitons at other places, so the factor is the error over a very small
number. The multisymplectic method is `GaussLegendreMRK(1, 2)`; its smallest size, four cells,
stores 16 numbers against the 6 of the leaf family. It solves for a potential `φ` of `u` less its
mean, and a term `1e-10 φ²/2` in its Hamiltonian holds the mean of `φ` at zero. The `J` of
this method jumps in the first step, whatever the step size, and back in the second, apart from
a drift. With 4 cells its largest change is this jump. With 16 cells it is the drift, which is
largest at the end. With 32 cells the two are of about the same size. The `H` has such a jump
too, and with 4 and 16 cells a drift that is larger than the jump.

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

Run on commit `7a1f184f` with Julia 1.13.5 on cortex-x925 with the load 5.4.
