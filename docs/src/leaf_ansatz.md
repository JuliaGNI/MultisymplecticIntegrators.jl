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

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/problems/scalar_law.jl", "src/ansatz/leaf_ansatz.jl", "src/core/leaf_method.jl",
    "src/core/leaf_checks.jl"]
```
