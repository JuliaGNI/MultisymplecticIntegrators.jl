| step | H, lowest | H, highest | H, end | J | distance from the reduced flow, end | seconds |
|:--|--:|--:|--:|--:|--:|--:|
| leaf | -4.6e-04 | +1.5e-04 | +1.1e-07 | 1.5e-10 | 6.5e-03 | 4.3 |
| chart | -2.9e-03 | +6.8e-03 | -2.2e-05 | 1.4e-10 | 6.5e-02 | 6.8e+02 |
| midpoint in θ | -3.8e-04 | +2.8e-04 | +3.4e-07 | 2.6e-04 | 1.2e-02 | 2 |

Two `sech²` atoms of Korteweg–de Vries with `κ = 0.8` and `κ = 0.5` on the period 64, with 384 nodes,
from the state of the reduced flow at `t = 5` to `t = 21` with the step 0.1. The atoms meet near
`t = 13`.

- **leaf**: the step of `LeafMethod`, a symmetric projection, which is not symplectic.
- **chart**: the midpoint rule in Darboux coordinates of the two atoms, which is symplectic. It is
  `TwoAtomChart.chart_step` of `test/helpers/two_atom_chart.jl` with 16 nodes, exists for two atoms
  only, and differentiates its coordinates by nested dual numbers.
- **midpoint in θ**: the midpoint rule for the parameters.
- **H**: the relative change of the Hamiltonian from the start: its lowest and its highest value over
  the run, and its value at the end.
- **J**: the largest relative change of `½∫u² dx`.
- **distance from the reduced flow**: the largest difference of a parameter at the end from an
  independent integration of the reduced equation with the tolerance 1e-9.
- **seconds**: one run after a first step, or after a first run for the leaf method, on one thread.

Run on commit `7a1f184f` with Julia 1.13.5 on cortex-x925 with the load 4.1.
