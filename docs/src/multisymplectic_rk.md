```@meta
CurrentModule = MultisymplecticIntegrators
```

# Multisymplectic Runge–Kutta Integrators

Arbitrary-order multisymplectic Runge–Kutta integrators acting directly on periodic
[`MultisymplecticPDEProblem`](@ref) problems `K z_t + L z_x = ∇S(z) + f(t, x)`, with all Butcher
tableaus sourced from `RungeKutta`:

- [`GaussLegendreMRK`](@ref) (`RungeKutta.TableauGauss`, Reich 2000,
  doi:10.1006/jcph.1999.6372) via the non-singular `im(K)`/`im(L)` cell-face formulation
  (`GaussLegendreMRKCache`, `N * (s * r * n + s * r_L)` unknowns per step, order `2s` in time and
  `2r` in space; matches [`BoxScheme`](@ref) to machine round-off at `s = r = 1`).
- [`LobattoIIIAIIIBMRK`](@ref) (`RungeKutta.TableauLobattoIIIAIIIB`) via validated nilpotent
  skew-symmetric splittings `K = K₊ - K₊ᵀ` (`K₊² = 0`), `L = L₊ - L₊ᵀ` (`L₊² = 0`) with
  `V_Lᵀ K = 0` and shared interface spatial Lobatto nodes (`LobattoIIIAIIIBMRKCache`,
  `s * M * (n + 2 * p_K) + N * s * p_L` unknowns per step, order `2s - 2` in time and `2r - 2` in
  space).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/integrators/multisymplectic_rk.jl"]
```
