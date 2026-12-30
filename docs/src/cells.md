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

The trace of a step holds the coefficients of the multipliers and of the cells behind `u`, `v` and
`w`. The first row of `time_multipliers` is the mean of the momentum over each cell, at the top of
the slab:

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

An integrator of the cells scans its own step ratio when it is built, for any cell, `σ` and `w`. The
scan solves one slab of the linear wave equation for 720 phases of a wave from cell to cell, and
takes the largest factor by which a slab multiplies such a wave. The integrator gives one warning
when this factor is above `1 + 1e-5`, or when a slab has no finite solution. The cell of the last row
also gives a warning above its limit 0.175, a margin below 0.2, up to which the scan finds no growth.
The run goes on after a warning. A solve can converge at every step while the solution grows, so
`stats.converged` does not show the growth.

The scan has limits of its own. It holds for V = 0. Its 720 phases cover the whole range, so it can
warn of a wave that a run on few cells does not hold. A band of phases narrower than a quarter of a
degree can lie between two phases of the scan. A scan without growth does not bound the growth of a
run. Its work does not depend on the number of cells. The warnings are log records of the level
`Warn`, so a logger of the caller, such as `Logging.NullLogger()`, takes them.

## The local law

The multipliers are shared by the two cells of a face, so each slab satisfies the local
multisymplectic conservation law of each cell. [`multisymplectic_residual`](@ref) gives its residual
for two tangents along the traces of a run. Any two sets of values with the entries of a trace start
the tangents, and the function carries them through the linearised slabs. The result has a row per
cell and a column per slab:

```@example cells
start(n) = map(-, traces[n + 1], traces[n])
size(multisymplectic_residual(problem, method, traces, start(1), start(2)))
```

The law is a property of the structure of the scheme, and it bounds neither the error nor the growth
of a run. A linearised slab satisfies it at every state, so a residual at round-off here does not
show that a solve converged. The differences of converged runs, given as the tangents at both ends
of a slab, satisfy it up to the tolerance of the solves and the size of the difference.

## Error, order, energy and jumps

The tables give the runs of the six cells under *The step ratio* on two problems with a known
solution, at the step ratio 0.075 for every cell and at the largest ratio of each cell. A second
table for each problem divides the error of the cells with `CharacteristicPair(tanh, 2)` by that of
another cell at the same density of unknowns. `scripts/cell_comparison.jl` writes the tables and the
conditions below them.

For four of these comparisons the study states a difference that it expects. The expectations, the
limits 0.8 and 1.25 and the sizes were fixed before the study; the errors of some single runs were
known by then. The runs give, for the cells with `CharacteristicPair(tanh, 2)`:

- *A smaller error than degree 5 with `(3, 3)`, each cell at its largest ratio*: confirmed on both
  problems.
- *A smaller error than degree 5 with `(3, 3)`, both at the ratio 0.075*: not confirmed on either
  problem.
- *A larger error than degree 4 with `(3, 3)` and no features, each cell at its largest ratio*:
  confirmed for the wave with a source, not confirmed for the kink and the antikink.
- *A larger error than degree 5 with `(4, 3)`, each cell at its largest ratio*: confirmed for the
  wave with a source, not confirmed for the kink and the antikink.

*Not confirmed* means that the runs show no clear difference at these sizes. It does not mean that
the opposite holds.

The results hold for these two problems, these sizes and a time of about `L/c`, with `L` the length
of the interval. This is about half the period in time of both solutions, so the energy columns are
no result for long times. The runs do not cover colliding kinks or data that are not smooth. An
equal density of unknowns is not an equal cost, and no comparison here reads the seconds.

### A wave with a source

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/cells_wave.md"), String))
```

### A kink and an antikink

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/cells_kinks.md"), String))
```

### The local law in these runs

In every slab but the first, the differences of converged runs satisfy the local law with a defect
below 1e-7, for each cell and both problems. In the control, where a cell sees another flux on its
left face than its neighbour, the largest defect over the cells is above 1e-3 in each of these
slabs.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/cells_law.md"), String))
```

## The problem

- The density is `λ(½v² - ½c²w² - V(u))` with one component and constant `λ > 0` and `c² > 0`. `V`
  may depend on `x`. Every other density is refused.
- The interval is periodic, and `bcs_function` is not read.
- The initial `u`, `v` and `w` must be finite, and must agree at the two ends of the interval up to
  a relative `√eps`. Data that are cut in the tail of a kink are refused: in `Float64` a pair of
  kinks needs a tail of about 20 widths of a kink on each side, or the sum over its periodic images.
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
