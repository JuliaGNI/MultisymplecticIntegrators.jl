- **The manual shows the error in time of `VariationalFTTAnsatz` for two wide atoms in two and four
  dimensions.** `scripts/separable_wide_atoms.jl` writes the table: the error of the run and of the
  best approximation with two atoms against a spectral reference, beside Fourier modes, cubic
  splines and fixed atoms, each at its two sizes just below and just above the number of stored
  numbers of the ansatz.
  `scripts/spectral_oracles.jl` has the reference, `yoshida4_periodic_nd`, for the φ⁴ field on a
  periodic box of any dimension.
