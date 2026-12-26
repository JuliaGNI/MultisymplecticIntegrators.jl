```@meta
CurrentModule = MultisymplecticIntegrators
```

# The space-time cells

A [`CellAnsatz`](@ref) splits the space interval into `ncells` cells of the width `Δx`. On each cell
of each slab the field is a combination of the polynomials in time and space of total degree at most
`degree` and, with a [`CharacteristicPair`](@ref), of the two features `σ(w(ξ - rτ))` and
`σ(w(ξ + rτ))`. Here `ξ` and `τ` run over `[-1, 1]` in the cell and in the slab, and `r = c h/Δx`
is the step ratio, with `c` the characteristic speed of the density. The two features travel with
the speeds `c` and `-c`. The inner weight `w` is fixed before the solve, so the field is linear in
its coefficients.

The field is discontinuous across the cells. The coupling [`FaceMultipliers`](@ref)`(m, s)` joins
them: `m` multipliers on each face between two slabs and `s` on each face between two cells, each
shared by the two cells of its face. The first stand for the momentum `∂L/∂v` and the second for the
flux `∂L/∂w`.

```@example cells
using MultisymplecticIntegrators

problem = SineGordon.periodic_problem(timespan = (0.0, 0.2), timestep = 0.01, xstep = 0.05)
cells = CellAnsatz(degree = 4, ncells = 10, xspan = (0.0, 1.0),
    features = CharacteristicPair(tanh, 2))
method = SpaceTimeGalerkin(cells, FaceMultipliers(3, 3))
(; solution, traces, stats) = integrate(problem, method)
(all(stats.converged), size(traces[end].time_multipliers), size(traces[end].space_multipliers))
```

The trace of a step holds the coefficients of the multipliers behind `u`, `v` and `w`. The first row
of `time_multipliers` is the mean of the momentum over each cell, at the top of the slab:

```@example cells
traces[end].time_multipliers[1, :]
```

## The step ratio

The largest step ratio depends on the cell. The table gives it for six cells, with
`r = c h/Δx`:

| `degree` | `FaceMultipliers` | `features` | largest `r` |
|:--|:--|:--|:--|
| 3 | `(2, 2)` | `nothing` | 0.35 |
| 4 | `(3, 3)` | `nothing` | 0.2625 |
| 5 | `(3, 3)` | `nothing` | 0.175 |
| 5 | `(4, 3)` | `nothing` | 0.175 |
| 4 | `(3, 3)` | `CharacteristicPair(z -> z^5, 1)` | 0.1125 |
| 4 | `(3, 3)` | `CharacteristicPair(tanh, 2)` | 0.175 |

The values come from scans of the step ratio with V = 0. The value 0.35 of the first cell and the
value 0.175 of the last one are limits set below the largest ratios without growth in the scan,
which are 0.4375 and 0.2. The other values are the largest ratios of a scan without growth.
`scripts/cell_references.jl` scans the ratios up to 0.5 in steps of 0.0125, with an implementation
of the scheme that does not load the package. The scans do not suffice for a nonlinear `V`.

There is no warning above these ratios. A solve can converge at every step while the solution grows,
so `stats.converged` does not show the growth. Another cell, or another `σ` or `w`, needs a scan of
its own.

## The problem

- The density is `λ(½v² - ½c²w² - V(u))` with one component and constant `λ > 0` and `c² > 0`. `V`
  may depend on `x`. Every other density is refused.
- The interval is periodic, and `bcs_function` is not read.
- The initial `u`, `v` and `w` must be finite, and must agree at the two ends of the interval up to
  a relative `√eps`. Data that are cut in the tail of a kink are refused: in `Float64` a pair of
  kinks needs a tail of about 19 widths of a kink on each side, or the sum over its periodic images.
- The slab starts from [`Continuation`](@ref) alone; a [`FitTo`](@ref) is refused.

## The quadrature

`n` is the number of Gauss nodes per direction and cell. Its default is `degree + 8` without
features and `degree + 16` with them. A steeper `σ` or a larger `w` needs more Gauss nodes. The least
number is `degree + 1`, and a cell with features can lose its order there: with
`CharacteristicPair(tanh, 2)` on degree 4 and `n = 5`, the error of a travelling wave hardly
decreases from 5 to 10 cells. `scripts/cell_references.jl` prints this error for `n = 5` and for the
default `n = 20`.

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/ansatz/cell_ansatz.jl", "src/couplings/face_multipliers.jl"]
```
