- **The manual shows the error in time of `VariationalFTTAnsatz` for two wide atoms in two and four
  dimensions.** `scripts/separable_wide_atoms.jl` writes the table: the error of the run and of the
  best approximation with two atoms against a spectral reference, beside Fourier modes, cubic
  splines and fixed atoms with about the same number of stored numbers.
  `scripts/spectral_oracles.jl` has the reference, `yoshida4_periodic_nd`, for the φ⁴ field on a
  periodic box of any dimension.
