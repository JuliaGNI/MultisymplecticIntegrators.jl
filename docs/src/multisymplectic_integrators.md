```@meta
CurrentModule = MultisymplecticIntegrators
```

# Multisymplectic Integrators

First-order multisymplectic integrators acting directly on periodic
[`MultisymplecticPDEProblem`](@ref) problems `K z_t + L z_x = ∇S(z) + f(t, x)`:

- [`BoxScheme`](@ref) dispatched on periodic [`MultisymplecticPDEProblem`](@ref) via the
  non-singular `im(K)`/`im(L)` cell-face Preissmann formulation (`MultisymplecticBoxCache`);
  on even `N ≥ 2` the step Jacobian stays non-singular while the alternating sum of the face
  equations enforces `∑_{j=1}^N (-1)^j Q_Lᵀ Z_j = 0` (the exact `k Δx = π` Preissmann pole),
  so resolved modes (`|k| < N / 2` or zero Nyquist projection in `im(K) ∩ im(L)`) advance cleanly
  whereas nonzero Nyquist modes in `im(K) ∩ im(L)` excite the exact defective `2 × 2` Jordan block
  `[-1 0; -4 c_p / Δt -1]` with linear secular growth `4 m c_p |P_nyq(u⁰)| / Δt` in momentum;
- [`EulerBoxScheme`](@ref) via validated nilpotent skew-symmetric splittings
  `K = K₊ - K₊ᵀ`, `L = L₊ - L₊ᵀ` with `K₊² = 0`, `L₊² = 0` (`EulerBoxCache`).

```@autodocs
Modules = [MultisymplecticIntegrators]
Pages = ["src/integrators/multisymplectic_box.jl"]
```
