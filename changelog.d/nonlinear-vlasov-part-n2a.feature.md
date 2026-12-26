- **`CellAnsatz` with the coupling `FaceMultipliers(m, s)` integrates a `LagrangianPDEProblem` on
  discontinuous space-time cells.** Each cell of a slab carries the polynomials up to a total degree
  and, with `features = CharacteristicPair(σ, w)`, two features of fixed weight that travel at the
  characteristic speeds `±c`. The cells share one flux multiplier per face, and each trace holds the
  coefficients as `time_multipliers` and `space_multipliers` behind `u`, `v` and `w`. The method
  takes one component, periodic data and a density `λ(½v² - ½c²w² - V(u))` with constant `λ` and
  `c`, where `V` may depend on `x`, and refuses other densities and data with an `ArgumentError`.
  There is no warning when the step ratio `c h/Δx` is too large; the manual's page *The space-time
  cells* gives the largest ratios of six cells.
- **A coupling adds entries of its own to the trace of a slab through `coupling_trace`.** The
  default adds none, so the traces of the other couplings keep their entries. The slabs of a
  `CoMovingSplineAnsatz` and of a `WarpedSplineAnsatz` build their own traces and do not read it.
