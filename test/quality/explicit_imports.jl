using ExplicitImports
using MultisymplecticIntegrators
using Test

# Fails on a stale explicit import, on an explicit import or a qualified access through a module
# other than the owner of the name, and on a qualified access to a name its owner does not declare
# public. `no_implicit_imports` is off so that the guard has one form in every package of the
# stack; the check of the explicit imports' public-ness is off because the package imports names
# that their owners do not mark `public`: `CacheType`, `IntegratorCache`,
# `copy_internal_variables!`, `default_options`, `initial_guess!`, `internal`, `method`, `residual!`,
# `solver` and `solver_options` from `GeometricIntegratorsBase`; `Jacobian` and `derivative` from
# `SymbolicNeuralNetworks`; `layers` from `AbstractNeuralNetworks`; `Chunk`, `Dual`,
# `GradientConfig`, `HessianConfig`, `JacobianConfig`, `Tag`, `gradient`, `gradient!`, `hessian!`,
# `jacobian`, `value` and `≺` from `ForwardDiff`; and `diffrule` and `diffrules` from `DiffRules`. The one
# qualified access to a name its owner does not declare public is `GeometricSolvers.LinearMethod`,
# the supertype of GeometricSolvers' linear
# methods, on which a caller's `linear_solver_method` is checked.
test_explicit_imports(
    MultisymplecticIntegrators;
    no_implicit_imports = false,
    all_explicit_imports_are_public = false,
    all_qualified_accesses_are_public = (; ignore = (:LinearMethod,))
)
