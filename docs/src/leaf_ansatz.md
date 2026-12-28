```@meta
CurrentModule = MultisymplecticIntegrators
```

# Scalar laws and families on a leaf

A scalar Hamiltonian conservation law `u_t = −∂ₓ δH/δu` on a period is the problem of this page, and
a family of densities `u(x; θ)` with a fixed mass is its trial space. The mass `∫ u dx` is a Casimir
of the bracket of the equation, so a density of fixed mass stays on one leaf of that bracket. A
[`LeafMethod`](@ref) integrates the problem on the family.

## The problem

A [`ScalarLawProblem`](@ref) holds the density `h(u, uₓ, x)` of the Hamiltonian `H = ∫ h dx`, the
initial data and the periodic grid. Four densities and their equations:

| law | density `h(u, uₓ, x)` | equation |
|:--|:--|:--|
| transport | `c u²/2` | `u_t + c uₓ = 0` |
| transport with a variable speed | `c(x) u²/2` | `u_t + ∂ₓ(c(x) u) = 0` |
| Burgers | `u³/6` | `u_t + u uₓ = 0` |
| Korteweg–de Vries | `u³/6 − uₓ²/2` | `u_t + u uₓ + uₓₓₓ = 0` |

```julia
using MultisymplecticIntegrators

transport(u, uₓ, x, p) = p.c * u^2 / 2
variable_speed(u, uₓ, x, p) = (1 + p.a * sinpi(2x)) * u^2 / 2
burgers(u, uₓ, x, p) = u^3 / 6
kdv(u, uₓ, x, p) = u^3 / 6 - uₓ^2 / 2

problem = ScalarLawProblem(transport;
    ics_function = (x, p) -> (; u = 1 .+ cospi.(2 .* x) ./ 2),
    timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 1 / 100,
    params = (; c = 1.0))
```

## A family

A [`LeafAnsatz`](@ref) is one function, the [`primitive`](@ref) `U` of its density. Gaussian atoms
with the fixed masses `m_k`, and with their centres and widths as the parameters
`θ = (s₁, w₁, s₂, w₂, …)`, have the primitive `Σ_k m_k erf((x − s_k)/w_k)/2`.
[`periodic_sum`](@ref) adds the images of each atom on the circle. The example uses `erf` from
`SpecialFunctions.jl`; add `SpecialFunctions` to the active environment before running it.

```julia
using SpecialFunctions: erf

struct GaussianAtoms{K, T} <: LeafAnsatz
    masses::NTuple{K, T}
end

function MultisymplecticIntegrators.primitive(a::GaussianAtoms{K}, θ, x) where {K}
    return sum(ntuple(
        k -> a.masses[k] * periodic_sum(erf, x, θ[2k - 1], θ[2k], 1) / 2, Val(K)))
end

atoms = GaussianAtoms((0.6, 0.4))
θ = [0.3, 0.05, 0.7, 0.3]
V = [0.2, -0.1, 0.3, 0.4]

primitive(atoms, θ, 1.25) - primitive(atoms, θ, 0.25)            # the mass, 1
MultisymplecticIntegrators.density(atoms, θ, 0.25)               # u = ∂ₓU
MultisymplecticIntegrators.variation(atoms, θ, V, 0.25)          # ∂_V U
```

[`density`](@ref) and [`variation`](@ref) are public and not exported, because other packages export
these names. A family without a closed primitive has methods of both in place of `primitive`.

## The method

A [`LeafMethod`](@ref) takes the family, its initial parameters and the number of quadrature nodes
on the period. The masses of the atoms add up to the [`mass`](@ref) of the data, and
[`fit_parameters`](@ref) finds the initial parameters from a guess of them.

```julia
bump(x, s, w) = exp(-((x - s) / w)^2)
problem = ScalarLawProblem(transport;
    ics_function = (x, p) -> (; u = @.(bump(x, 0.4, 0.05) + bump(x, 0.55, 0.08) / 2)),
    timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 1 / 100,
    params = (; c = 1.0))

atoms = GaussianAtoms((0.6, 0.4) .* MultisymplecticIntegrators.mass(problem))
θ⁰ = fit_parameters(atoms, problem, [0.38, 0.06, 0.5, 0.1])
method = LeafMethod(atoms, θ⁰; nodes = 128)
(; solution, traces, stats) = integrate(problem, method)

traces[end].θ                               # the parameters at the end of the run
energy_error(problem, method, traces)       # the deviation of H from its value after one step
momentum_error(problem, method, traces)     # the deviation of J = ∫ u²/2 dx
```

The step is the symmetric projection of the midpoint rule for the degenerate Lagrangian
`ϑ(θ) · θ̇ − H(θ)` of the family. It has order 2 and is symmetric. It is not symplectic: one step has
a defect of `O(h⁵)` in the form. A linear drift of the energy is known on one problem, so a long run
needs a look at [`energy_error`](@ref).

The method checks the family and the data before the first step, and the state after each step. It
refuses a run past the first shock, because the form does not select the entropy solution, and a run
for which it cannot find the time of the shock (see [`shock_time`](@ref)). Where a state fails a
check, such as nodes that no longer resolve the density or a form that becomes singular, the run
ends with the reason: with a warning and the return code `Unstable`, or with an error for
`on_failure = :error`. The entry `form` of each trace is the smallest singular value of the scaled
form, so a value near zero announces a singular equation.

## The error of a run

A problem with the keyword `solutions = (; u = (t, x, params) -> …)` holds its exact solution, and
[`solution_error`](@ref) gives the largest error of each stored step on the output grid.

```julia
exact(t, x, p) = @.(bump(x - p.c * t, 0.4, 0.05) + bump(x - p.c * t, 0.55, 0.08) / 2)
problem = ScalarLawProblem(transport;
    ics_function = (x, p) -> (; u = exact(0, x, p)), solutions = (; u = exact),
    timespan = (0.0, 0.2), timestep = 0.1, xspan = (0.0, 1.0), xstep = 1 / 100,
    params = (; c = 1.0))
solution_error(problem, integrate(problem, method))
```

This error has two parts: the distance of the exact solution from the family, and the error of the
evolution. For the first part, fit the family to the exact solution at the same time with
[`fit_parameters`](@ref), which minimises the distance in `L²`. In that norm,
`test/verification/leaf_transport.jl`, `leaf_burgers.jl` and `leaf_kdv.jl` compare the error of a
run with the distance for transport, for Burgers before the shock and for Korteweg–de Vries before a
collision.

## A collision of two solitons

Two `sech²` atoms with the fixed masses `24κ₁` and `24κ₂` hold two separate solitons
`12κ² sech²(κ(x − 4κ²t))` of Korteweg–de Vries, and they leave a collision with the right widths,
speeds, `J` and `H`. Their phase shifts are not those of the equation. This is a limit of the family
and not of the time step: the table has the shifts of the reduced equation from an independent
integration, and the runs of the method with `timestep = 0.05` differ from them by less than `8e-3`.

| `κ₁`, `κ₂` | shifts of the reduced equation | exact shifts |
|:--|:--|:--|
| 0.8, 0.3 | +1.082, −2.290 | +0.986, −2.628 |
| 0.8, 0.5 | −0.042, +2.213 | +1.833, −2.933 |

The first shift is that of the fast soliton. All runs of the method start with the fast atom at
`x = 12` and the slow one at `x = 32`, on the period 64. Those for the two pairs of the table have
384 nodes and end at `t = 18` for `κ₂ = 0.3` and at `t = 26` for `κ₂ = 0.5`, after the atoms have
separated. The runs at the ratios 0.45 and 0.55 below have `κ₁ = 1`, 512 nodes, a time step just
below 0.025 and the end time `10/(1 − κ₂²)`.

The kind of the failure changes at the ratio κ₂/κ₁ = 1/2, where one atom with the mass and the `J`
of both solitons also has their energy. In the runs below the ratio, at 0.375 and 0.45, both shifts
have the right sign. In those above it, at 0.55 and 0.625, the slow atom moves the wrong way. The
right `J` and `H` are therefore no evidence for a right collision.

## Beside methods with splines

The first four tables of this section have the errors in time of [`LeafMethod`](@ref) beside those of
methods with splines. Each of them gives the *best* error at the final time, which is the smallest
error that was found among the states that the method can hold, and the error of the *run*. Their
ratio is the *factor* that the evolution adds. The last table has the step in the chart for two
atoms. `scripts/leaf_baselines.jl` writes the tables, with the conditions below each one. The methods
beside the leaf method are

- the *slab*, a [`SpaceTimeGalerkin`](@ref) method with periodic cubic B-splines in space and degree
  1 in time;
- the *co-moving* spline, the same method with a [`CoMovingSplineAnsatz`](@ref), whose splines move
  by one shift in each step;
- a *semi-Lagrangian* method with periodic cubic interpolation, which is a helper of the script and
  not a method of the package;
- for Korteweg–de Vries, the *multisymplectic* method [`GaussLegendreMRK`](@ref) with one stage in
  time and two in space.

The sizes are chosen by the *stored numbers*, those that a method carries from one step to the next.
For the first three laws each of the other methods starts at the number of the leaf family, or at the
fewest above it that the method admits, and has three larger sizes. For Korteweg–de Vries the
comparison starts at 16 stored numbers beside the 6 of the leaf family: the multisymplectic method
stores four numbers in a cell, and its state is read as a periodic cubic spline, which needs four
cells. Every method runs with the same two time steps, and none has a step chosen for it.

The tables hold for these data, times and sizes. The leaf families were chosen for these data: three
Gaussian atoms for the pulse, a cosine along a warped coordinate for the wave, and one `sech²` atom
for each soliton. The splines were not chosen for them. A factor compares a run with the best state
of its own method, so a large factor can belong to a small error.

The column of the evaluations counts all calls, those of the checks before the first step included.
For the leaf family of Burgers these checks make most of the calls. The seconds include the same
checks. All parts ran on an NVIDIA DGX Spark with 10 Cortex-X925 and 10 Cortex-A725 cores (aarch64),
each on one thread and up to two at a time, at a load of 2 to 5.

These are not the first results of the study. The equations, data, final times, steps, sizes and
methods were fixed before a first run with a prototype of the script and are the same here. Four
things changed after that run, each because its first form was wrong:

1. The best state of the leaf family for Burgers is searched from 24 random starts too. The fixed
   start alone missed the closest state for `N = 8`, and the factor of the leaf method at the final
   time rose from 1.38 to 1.55.
2. The multisymplectic method solves its steps with a QR factorisation, and a small term in its
   Hamiltonian holds the mean of its potential. With an LU factorisation and a regularised matrix,
   every size failed between `t = 10` and `t = 12` with the step 0.05.
3. The iteration of the step in the chart may take 60 iterations in place of 20, with the same
   tolerance. With 20 it stopped at `t = 13`.
4. A time error at round-off is shown as `< 1e-12` and not as a number.

The tables come from one later run of the whole study. For the multisymplectic method, the error at
the start and the change of `H` refer there to the state from which the method starts. In the first
run these two referred to the data on the grid. The changes of the mass and of `J` refer to the state
from which the method starts in both runs. After the later run, the sentences on `J` and `H` below
the table for Korteweg–de Vries were corrected; no number changed.

### Transport

The leaf family moves with the pulse, and so does the co-moving spline. The slab and the
semi-Lagrangian method have fixed cells. The best error of the slab falls with the number of cells,
and the time error does not, so its factor grows. The semi-Lagrangian method is exact in time here
and interpolates once in each step, so its error at the final time is larger with the smaller step.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/leaf_transport.md"), String))
```

### A speed that depends on x

The solution changes its shape and `J`, which is no invariant of this law. The leaf family no longer
holds the solution as closely as at the start: its best error is 1.8e-3 at the start and 3.6e-3 at the
final time.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/leaf_speed.md"), String))
```

### Burgers before the shock

The leaf family has 4, 6 or 8 parameters here, and each is a family of its own in the table. The wave
steepens, so the best error of every method grows by the final time. At that time the factors of all
runs are between 1.06 and 2.36. Larger ones occur earlier, where the best errors are smaller.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/leaf_burgers.md"), String))
```

### Two solitons

The final time is after the collision. The leaf family then holds the exact solution to 5.3e-9, but
the run of the leaf method has the solitons at other places, as the section above describes, and its
error is 1.1 with both steps. The run of the multisymplectic method with 8 cells has steps that do
not converge, with both steps, so its rows show no errors. With 128 cells its error at the final time
is 0.13 with the step 0.05 and 1.1 with the step 0.2.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/leaf_kdv.md"), String))
```

### The step in the chart for two atoms

The step of `LeafMethod` is not symplectic. For two atoms the reduced equation has explicit Darboux
coordinates, and the midpoint rule in them is symplectic. The table has both steps through a
collision, beside the midpoint rule for the parameters, all with the step 0.1. In this run `H` stays
within −2.9e-3 and +6.8e-3 of its start in the chart, and within −4.6e-4 and +1.5e-4 for the step of
`LeafMethod`. Both keep `J` to 1.5e-10.

```@eval
using Markdown, MultisymplecticIntegrators
Markdown.parse(read(pkgdir(MultisymplecticIntegrators, "docs/src/assets/leaf_chart.md"), String))
```

## Reference

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/problems/scalar_law.jl", "src/ansatz/leaf_ansatz.jl", "src/core/leaf_method.jl",
    "src/core/leaf_checks.jl"]
```
