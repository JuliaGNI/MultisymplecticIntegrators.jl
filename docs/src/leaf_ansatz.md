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

## Reference

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/problems/scalar_law.jl", "src/ansatz/leaf_ansatz.jl", "src/core/leaf_method.jl",
    "src/core/leaf_checks.jl"]
```
