```@meta
CurrentModule = MultisymplecticIntegrators
```

# Multisymplectic Integrators

First-order multisymplectic integrators acting directly on periodic
[`MultisymplecticPDEProblem`](@ref) problems `K z_t + L z_x = ∇S(z) + f(t, x)`:

- [`BoxScheme`](@ref) dispatched on periodic [`MultisymplecticPDEProblem`](@ref) via the
  non-singular `im(K)`/`im(L)` cell-face Preissmann formulation (`MultisymplecticBoxCache`);
- [`EulerBoxScheme`](@ref) via validated nilpotent skew-symmetric splittings
  `K = K₊ - K₊ᵀ`, `L = L₊ - L₊ᵀ` with `K₊² = 0`, `L₊² = 0` (`EulerBoxCache`).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/integrators/multisymplectic_box.jl"]
```
