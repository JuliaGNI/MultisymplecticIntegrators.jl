```@meta
CurrentModule = MultisymplecticIntegrators
```

# Multisymplectic Runge–Kutta Integrators

Arbitrary-order multisymplectic Runge–Kutta integrators acting directly on periodic
[`MultisymplecticPDEProblem`](@ref) problems `K z_t + L z_x = ∇S(z) + f(t, x)`, with all Butcher
tableaus sourced from `RungeKutta`:

- [`GaussLegendreMRK`](@ref) (`RungeKutta.TableauGauss`, Reich 2000,
  doi:10.1006/jcph.1999.6372; `1 ≤ s, r ≤ 16`) via the non-singular `im(K)`/`im(L)` cell-face
  formulation (`GaussLegendreMRKCache`, `N * (s * r * n + s * r_L)` unknowns per step; temporal
  order `2s` and spatial dispersion/interface order `2r`, with `xgrid(problem)` reconstruction in
  `im(K)` at spatial order `2r` for `r ∈ {1, 2}` and for all `r` when `L = 0`, and
  `O(Δx^{r+1})` / `O(Δx^{r+2})` for `L ≠ 0` at `r ≥ 3`; extrapolated algebraic `im(K)^⊥`
  components `π` are limited by stage-order time extrapolation `O(Δt^s)` and degree-`r`
  initialization `O(Δx^r)`; matches [`BoxScheme`](@ref) to machine round-off at `s = r = 1`).
- [`LobattoIIIAIIIBMRK`](@ref) (`RungeKutta.TableauLobattoIIIAIIIB`; `2 ≤ s, r ≤ 16`) via
  validated nilpotent skew-symmetric splittings `K = K₊ - K₊ᵀ` (`K₊² = 0`), `L = L₊ - L₊ᵀ`
  (`L₊² = 0`) with `V_Lᵀ K = 0` and shared interface spatial Lobatto nodes
  (`LobattoIIIAIIIBMRKCache`, `s * M * (n + 2 * p_K) + N * s * p_L` unknowns per step; interface
  `u` and `π` converge at order `2s - 2` in time and `2r - 2` in space, while canonical momentum
  `p` at `r ≥ 3` converges at spatial order `2r - 3` due to spatial Lobatto IIIB stage order
  `r - 2` exciting an `O(Δx^{2r-2})` optical mode with `ω_opt ~ O(1/Δx)`; exact cellwise discrete
  multisymplectic 2-form conservation holds for `V_L`/`V_L^⊥`-separable Hamiltonians
  `W_Lᵀ ∇²S V_L = 0`, and global conservation holds for coupled Hamiltonians).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/integrators/multisymplectic_rk.jl"]
```
