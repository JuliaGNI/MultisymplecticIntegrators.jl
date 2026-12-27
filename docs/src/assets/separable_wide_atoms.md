| d | method | numbers for u | unknowns of a solve | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | energy | modified energy | status |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|:--|
| 2 | two moving atoms | 10 | 10 | 0.0000 | 0.1726 | 0.1911 | 1.107 | 1.107 | 0.225 | yes | 5.1e-04 | 1.0e-03 | 5.6e-04 | converged |
| 2 | Fourier, `k·k ≤ 2` | 9 | 0 | 0.6653 | 0.5787 | 0.5787 | 1.000 | 1.000 | 0.225 | yes | 6.7e-05 | 1.1e-04 | – | converged |
| 2 | Fourier, `k·k ≤ 4` | 13 | 0 | 0.5418 | 0.5516 | 0.5516 | 1.000 | 1.000 | 0.225 | yes | 1.5e-04 | 3.1e-04 | – | converged |
| 2 | cubic splines, `n = 3` | 9 | 0 | 0.6304 | 0.5371 | 0.5373 | 1.000 | 1.000 | 0.225 | yes | 6.1e-05 | 1.1e-04 | – | converged |
| 2 | cubic splines, `n = 4` | 16 | 0 | 0.4867 | 0.5387 | 0.5387 | 1.000 | 1.000 | 0.225 | yes | 2.5e-04 | 4.4e-04 | – | converged |
| 2 | fixed atoms, `n = 3` | 9 | 0 | 0.5723 | 0.4630 | 0.4638 | 1.002 | 1.002 | 0.225 | yes | 5.3e-05 | 1.1e-04 | – | converged |
| 2 | fixed atoms, `n = 4` | 16 | 0 | 0.4820 | 0.5555 | 0.5556 | 1.000 | 1.000 | 0.225 | yes | 2.5e-04 | 4.4e-04 | – | converged |
| 4 | two moving atoms | 18 | 18 | 0.0000 | 0.3818 | 0.4520 | 1.184 | 1.184 | 0.225 | yes | 1.4e-03 | 2.2e-02 | 1.1e-03 | converged |
| 4 | Fourier, `k·k ≤ 1` | 9 | 0 | 0.9870 | 0.9630 | 0.9630 | 1.000 | 1.000 | 0.225 | yes | 4.4e-05 | 8.2e-05 | – | converged |
| 4 | Fourier, `k·k ≤ 2` | 33 | 0 | 0.8944 | 0.8773 | 0.8773 | 1.000 | 1.000 | 0.225 | yes | 8.8e-05 | 1.5e-04 | – | converged |
| 4 | cubic splines, `n = 2` | 16 | 0 | 0.9866 | 0.9534 | 0.9534 | 1.000 | 1.000 | 0.225 | yes | 8.8e-05 | 1.7e-04 | – | converged |
| 4 | cubic splines, `n = 3` | 81 | 0 | 0.8013 | 0.7218 | 0.7220 | 1.000 | 1.000 | 0.225 | yes | 1.4e-04 | 1.2e-04 | – | converged |
| 4 | fixed atoms, `n = 2` | 16 | 0 | 0.9875 | 0.9546 | 0.9546 | 1.000 | 1.000 | 0.225 | yes | 8.9e-05 | 1.7e-04 | – | converged |
| 4 | fixed atoms, `n = 3` | 81 | 0 | 0.7449 | 0.6457 | 0.6472 | 1.002 | 1.002 | 0.225 | yes | 1.2e-04 | 1.2e-04 | – | converged |

The equation is `u_tt = c² Δu − m² u − β u³` on the periodic box `[0, 1]^d` with `c = 0.3`,
`m = 0.5` and `β = 0.5`, to `T = 0.225` with the step `h = 0.015`. The data are those of the cases
`sep-2d-vftt-w1` and `sep-4d-vftt-w1` of `scripts/nonvlasov_benchmark.jl`: two atoms
`a exp(−Σ_μ sin²(π (x_μ − s)) / w²)` of the ansatz. The first has the amplitude `a = 0.7`, and on each
axis the width `w = 0.35` and the centre `s = 0.3`, which starts with the velocity 0.2; for the
second they are 0.5, 0.36, 0.7 and -0.15. The amplitudes and the widths start at rest.

The moving atoms start without an error, and the linear methods start from projections. An error
is the relative `L²` error of `u` at one time against the reference, on its nodes. The reference has
48² and 24⁴ nodes and the step `h/4`; it differs from one with 4/3 of the nodes per axis
and half of the step by at most 2.4e-08 (`d = 2`) and 3.8e-07 (`d = 4`).

- **numbers for u**: the stored numbers of the field. Each method stores as many again for the
  velocity or the momentum. The sizes of the linear methods are the two next to the number of the
  atoms, and in no case equal to it.
- **best**: for a linear method the `L²` projection of the reference. For the atoms the smallest
  error of 9 fits at each time: from the start, the run, the best fit of the step before, and
  6 random states. It is an upper bound of the best error, so the factor is a lower bound.
- **factor**: the error of the run over the best error at the same time; the largest is over all
  steps after the start.
- **time error**: the relative difference at `T` from the run with `h/4`.
- **energy**: the largest relative change of the physical energy, and of the energy with the
  inertia for the atoms. The atoms have it at the midpoints of the steps.
- The atoms use the implicit midpoint rule with `nq = 16` nodes per axis and the inertia `1e-4`;
  the linear methods use the Störmer–Verlet rule. Both have order 2. Without the inertia the
  error of the run of the atoms at `T` is 0.1913 (`d = 2`) and 0.4624 (`d = 4`).
- The fixed atoms have their centres at multiples of `1/n`, close to the centres 0.3 and 0.7 of
  the data for `n = 3`, and the width `π √(2/3) / n`, which was not tuned.

Run on commit `5df1e34` with Julia 1.13.5.
