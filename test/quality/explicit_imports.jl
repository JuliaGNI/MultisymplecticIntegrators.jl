using ExplicitImports
using MultisymplecticIntegrators
using Test

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :mightalias,                # Base
    :diffrule,                  # DiffRules
    :diffrules,                 # DiffRules
    :Chunk,                     # ForwardDiff
    :Dual,                      # ForwardDiff
    :GradientConfig,            # ForwardDiff
    :HessianConfig,             # ForwardDiff
    :JacobianConfig,            # ForwardDiff
    :Partials,                  # ForwardDiff
    :Tag,                       # ForwardDiff
    :gradient!,                 # ForwardDiff
    :hessian!,                  # ForwardDiff
    :jacobian,                  # ForwardDiff
    :jacobian!,                 # ForwardDiff
    :value,                     # ForwardDiff
    :(≺),                       # ForwardDiff
    :CacheType,                 # GeometricIntegratorsBase
    :IntegratorCache,           # GeometricIntegratorsBase
    :copy_internal_variables!,  # GeometricIntegratorsBase
    :default_options,           # GeometricIntegratorsBase
    :initial_guess!,            # GeometricIntegratorsBase
    :internal,                  # GeometricIntegratorsBase
    :method,                    # GeometricIntegratorsBase
    :residual!,                 # GeometricIntegratorsBase
    :solver,                    # GeometricIntegratorsBase
    :gbtrf!,                    # LinearAlgebra.LAPACK
    :gbtrs!,                    # LinearAlgebra.LAPACK
    :Jacobian,                  # SymbolicNeuralNetworks
    :derivative                # SymbolicNeuralNetworks
)

const NON_PUBLIC_QUALIFIED = (
    :LinearMethod,              # GeometricSolvers
    :Unstable,                  # GeometricSolutions.ReturnCode
    :gradient,                  # ForwardDiff
    :derivative                # ForwardDiff
)

const PLOTS_NON_PUBLIC_IMPORTS = (
    :Diagnostics,  # MultisymplecticIntegrators
    :wong_colors  # Makie
)

# `test_explicit_imports(MultisymplecticIntegrators)` walks any loaded extension too, so include
# `PLOTS_NON_PUBLIC_IMPORTS` in case `CairoMakie` is already loaded in the same worker process.
test_explicit_imports(
    MultisymplecticIntegrators;
    no_implicit_imports = false,  # package uses bare `using` for several dependencies
    all_explicit_imports_are_public = (;
        ignore = (NON_PUBLIC_IMPORTS..., PLOTS_NON_PUBLIC_IMPORTS...)
    ),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED)
)

using CairoMakie

const PLOTS_EXT = Base.get_extension(
    MultisymplecticIntegrators, :MultisymplecticIntegratorsPlots
)
@test PLOTS_EXT isa Module
test_explicit_imports(
    PLOTS_EXT;
    no_implicit_imports = false,  # extension uses bare `using Makie`
    all_explicit_imports_are_public = (; ignore = PLOTS_NON_PUBLIC_IMPORTS)
)
