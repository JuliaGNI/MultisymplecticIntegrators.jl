- **Tighten constructor, parameter, and buffer validation across problem, ansatz, and initial-guess types.**
  `LowVlasovProblem` now enforces its element-type, span, and timestep guards in an inner
  constructor so positional calls cannot bypass them; `LagrangianPDEProblem` rejects component
  counts other than `D = 2` for `LinearTransport.TransportDensity` and non-`AbstractFloat` `:x`
  placeholders in `params`; ansatz constructors inferring span element types (such as
  `TensorBSplineAnsatz`, `FibredSpaceTimeAnsatz`, and `LowFlowMapAnsatz`) reject `Bool` bounds in
  `xspan` and `vspan`; `PeriodicVectorWave` rejects `Bool` wave numbers `k`;
  `evaluate!(sample, ::InitialCondition, …)` validates 1-based indexing and `(Qt, Qx, D)`
  dimensions before writing; and `kvh_gradient!`, `_kvh_residual!`, and `vftt_step!` reject
  narrowing output/stepper element types and aliased residual buffers with `ArgumentError`.
- **Fix precision promotion, overflow, all-linear fitting, and `BigFloat` grid inference in ansatz and problem helpers.**
  `fit_parameters` on `NestedSymbolicAnsatz` bypasses `VariableProjection` when every chain
  parameter is linear; the `Dirichlet()` bubble and slope divide by span length before squaring so
  large spans do not overflow to `NaN`; `Wave.solution_u`, `solution_v`, and `solution_w` promote
  across explicit `params` values when called with lower-precision coordinates;
  `VectorWave.vector_density` converts `β` to `float(typeof(params.c))`; `xgrid` returns one
  concrete range type for both periodic and Dirichlet `BigFloat` problems; and
  `NonlinearVlasovPoisson.oblique_landau_2d` documents its finite-`vmax` caveat.
