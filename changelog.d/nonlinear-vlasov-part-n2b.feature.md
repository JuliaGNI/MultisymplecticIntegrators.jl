- **`multisymplectic_residual` gives the local conservation law of each cell of a `CellAnsatz` with
  `FaceMultipliers`.** It takes two tangents along the traces of a run and carries them through the
  linearised slabs, or takes the tangents at both ends of a slab as given, such as the differences of
  converged runs. The law holds for a converged slab; it bounds neither the error nor the growth of
  a run. For it, each trace of these cells has a further entry `coefficients`.
- **An integrator with a `CellAnsatz` warns when it is built at a step ratio `c h/Δx` where waves
  grow.** The warning comes from a scan of the linear wave equation at the ratio of the run, so it
  holds for V = 0. The scan takes 720 phases of a wave and warns of a factor above `1 + 1e-5` per
  step, so a growth between two phases or by a smaller factor gives no warning. The cell of degree 4
  with `FaceMultipliers(3, 3)` and `CharacteristicPair(tanh, 2)` also warns above 0.175, a margin
  below 0.2, up to which the scan finds no growth. The run goes on after a warning.
