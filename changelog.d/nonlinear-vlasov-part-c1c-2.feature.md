- **The manual shows the errors in time of `LeafMethod` beside those of methods with splines.**
  `scripts/leaf_baselines.jl` writes the tables: transport, a speed that depends on `x`, Burgers and
  two solitons of Korteweg–de Vries, with the best approximation, the invariants and the costs of
  each method. The sizes start at the number of stored numbers of the leaf family, or at the fewest
  above it that a method admits, which is 16 beside 6 for Korteweg–de Vries. A further table has the
  step in the chart for two atoms, which is symplectic, beside the step of `LeafMethod` through a
  collision.
