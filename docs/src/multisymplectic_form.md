```@meta
CurrentModule = MultisymplecticIntegrators
```

# The first-order multisymplectic form

A [`MultisymplecticPDEProblem`](@ref) writes a one-dimensional Hamiltonian PDE in Bridges'
first-order multisymplectic form

```math
K z_t + L z_x = \nabla_z S(z) + f(t, x),
```

with skew-symmetric structure matrices `K, L ∈ ℝⁿˣⁿ`, a compiled
[`MultisymplecticHamiltonian`](@ref) `S(z)`, and optional forcing `f(t, x)`. Every Lagrangian
problem with a regular quadratic velocity–slope density converts into this form through
[`covariant_legendre_transform`](@ref) and [`multisymplectic_problem`](@ref), introducing canonical
covariant momenta `p = ∂L/∂u_t` and `π = ∂L/∂u_x` so `z = (u, p, π)`.

Smooth solutions satisfy three local conservation laws — the pre-symplectic 2-form law
`∂_t ω + ∂_x κ = 0`, the local energy law `∂_t E + ∂_x F = 0` with
`E = S(z) - ½ zᵀ L z_x`, and (when `∂S/∂x = 0`) the local momentum law
`∂_t I + ∂_x G = 0` with `I = ½ zᵀ K z_x` — evaluated by
[`multisymplectic_two_forms`](@ref), [`multisymplectic_energy_density`](@ref),
[`multisymplectic_momentum_density`](@ref), and [`local_conservation_residuals`](@ref).

## First-order integrators

Four periodic integrators act directly on [`MultisymplecticPDEProblem`](@ref) through the same
[`integrate`](@ref) interface:

| Method | Structure | Per-component convergence on `xgrid(problem)` |
|:--|:--|:--|
| [`BoxScheme`](@ref) | Preissmann cell-face midpoint on `im(K)` and `im(L)` | 2nd order in `Δt` and `Δx` on resolved modes (even-`N` `k Δx = π` Preissmann pole) |
| [`EulerBoxScheme`](@ref) | Nilpotent skew-symmetric splittings `K = K₊ - K₊ᵀ`, `L = L₊ - L₊ᵀ` (`K₊² = L₊² = 0`) | 1st order in `Δt` and `Δx` |
| [`GaussLegendreMRK`](@ref) | Tensor-product `s`-stage time × `r`-stage space Gauss–Legendre MRK (`1 ≤ s, r ≤ 16`) | Dynamical `im(K)` components (`u`, `p`) converge at order `2s` in time and `2r` in space; extrapolated `im(K)^⊥` components (`π`) are limited by stage-order time extrapolation `O(Δt^s)` and initialization `O(Δx^r)`. Matches `BoxScheme` to round-off at `s = r = 1`. |
| [`LobattoIIIAIIIBMRK`](@ref) | Symplectic partitioned Lobatto IIIA–IIIB MRK (`2 ≤ s, r ≤ 16`, `V_Lᵀ K = 0`) | Interface `u` and `π` converge at order `2s - 2` in time and `2r - 2` in space; canonical momentum `p` at `r ≥ 3` converges at spatial order `2r - 3` (at `(3, 3)`: `u` and interface `π` order `4`, `p` order `3`). |

Every method above conserves its exact cellwise discrete multisymplectic 2-form law to machine
round-off, audited by [`multisymplectic_residual`](@ref).

## Side-by-side comparison with space-time Galerkin B-splines

The example below compares all four first-order multisymplectic integrators on periodic `Wave`
against the periodic [`SpaceTimeGalerkin`](@ref) slab with [`TensorBSplineAnsatz`](@ref) and
[`CoefficientRestriction`](@ref). First-order box/MRK schemes and space-time B-spline Galerkin
integrators are **distinct discretizations** whose solutions differ at finite resolution while both
converge to the exact solution.

```@example multisymplectic_form
using MultisymplecticIntegrators
using SimpleSplines: Periodic

N = 16
dt = 0.05
prob_ms = Wave.multisymplectic_problem(; bc = :periodic,
    timespan = (0.0, 0.2), timestep = dt, xspan = (0.0, 1.0), xstep = 1.0 / N)
prob_lag = Wave.periodic_problem(;
    timespan = (0.0, 0.2), timestep = dt, xspan = (0.0, 1.0), xstep = 1.0 / N)

ms_methods = [
    ("BoxScheme", BoxScheme()),
    ("EulerBoxScheme", EulerBoxScheme()),
    ("GaussLegendreMRK(2,2)", GaussLegendreMRK(2, 2)),
    ("LobattoIIIAIIIBMRK(2,2)", LobattoIIIAIIIBMRK(2, 2)),
    ("LobattoIIIAIIIBMRK(3,3)", LobattoIIIAIIIBMRK(3, 3)),
]

for (name, meth) in ms_methods
    res = integrate(prob_ms, meth)
    err_u = last(solution_error(prob_ms, res; components = :field))
    dE = maximum(energy_error(prob_ms, meth, res.traces))
    dP = maximum(momentum_error(prob_ms, meth, res.traces))
    tr1 = res.traces[1]
    L = hasproperty(tr1, :a) ? length(tr1.a) : length(tr1.z)
    δ1 = [sin(2π * k / L) for k in 1:L]
    δ2 = [cos(2π * k / L) for k in 1:L]
    ms_res = maximum(abs, multisymplectic_residual(prob_ms, meth, res.traces, δ1, δ2))
    println(rpad(name, 26),
        " err_u=", round(err_u; sigdigits = 3),
        "  max_dE=", round(dE; sigdigits = 3),
        "  max_dP=", round(dP; sigdigits = 3),
        "  ms_res=", round(ms_res; sigdigits = 2))
end

bsp = SpaceTimeGalerkin(
    TensorBSplineAnsatz(; degree = 2, ncells = (1, N), xspan = (0.0, 1.0),
        n = 3, x_boundary = Periodic()),
    CoefficientRestriction())
res_bsp = integrate(prob_lag, bsp)
println(rpad("SpaceTimeGalerkin(BSpline)", 26),
    " err_u=", round(last(solution_error(prob_lag, res_bsp)); sigdigits = 3),
    "  max_dE=", round(maximum(energy_error(prob_lag, bsp, res_bsp.traces)); sigdigits = 3))
```

## Diagnostics, plotting, and registered study

[`solution_data`](@ref), [`solution_error`](@ref) (`components = :field` or `:all`),
[`energy_error`](@ref), [`momentum_error`](@ref), and [`noether_charge`](@ref) preserve native
`Float64`, `Float32`, and `BigFloat` precision without silent upcast. When `CairoMakie` is loaded,
the `MultisymplecticIntegratorsPlots` extension renders `MultisymplecticPDEProblem` solutions and
animations directly:

```julia
using CairoMakie
import MultisymplecticIntegrators.Diagnostics as Diagnostics

fig = Diagnostics.plot_solution(prob_ms, res; path = "wave_ms.pdf", title = "Periodic Wave")
Diagnostics.animate_solution(prob_ms, res; path = "wave_ms.mp4")
```

The benchmark matrix and figure archive definitions live in `scripts/multisymplectic_model.jl`
under the `:multisymplectic_matrix` (`--tag multisymplectic`) and `:multisymplectic` registry
families.
