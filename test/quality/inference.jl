# Inference of `residual!` and `cache(int, T)` for every method of `QUALITY_METHODS` at both
# element types and both component counts (unforced and forced), for `CoMovingSplineAnsatz` on
# `SineGordon.problem`, for `CellAnsatz` on `SineGordon.periodic_problem` (unforced and forced), and
# for every specialized integrator family in `QUALITY_SPECIALIZED_CASES` at both element types.

using MultisymplecticIntegrators
using GeometricIntegratorsBase: cache, residual!
using Test

include("../helpers/quality_cases.jl")

# Concrete function barrier so `@inferred` checks the specialized method rather than the container.
infer_call(f::F, args::A) where {F, A} = @inferred f(args...)

@testset "Inference: $name" for (name, make) in QUALITY_METHODS
    @testset "T = $T, D = $D, forced = $forced" for T in QUALITY_TYPES,
        D in QUALITY_COMPONENTS, forced in QUALITY_FORCED
        int, args = quality_entry(make, T, D, forced)
        @test (@inferred residual!(args...)) === nothing
        @test (@inferred cache(int, T)) === cache(int, T)
    end
end

comoving_checked = Ref(0)
@testset "Inference: co-moving spline ansatz, coefficient restriction" begin
    @testset "T = $T" for T in QUALITY_TYPES
        int, args = quality_comoving_entry(T)
        @test (@inferred residual!(args...)) === nothing
        @test (@inferred cache(int, T)) === cache(int, T)
        comoving_checked[] += 1
    end
end

@testset "Inference: cell ansatz, face multipliers" begin
    @testset "T = $T, forced = $forced" for T in QUALITY_TYPES, forced in QUALITY_FORCED

        int, args = quality_cells_entry(T, forced)
        @test (@inferred residual!(args...)) === nothing
        @test (@inferred cache(int, T)) === cache(int, T)
    end
end

specialized_checked = Ref(0)
@testset "Inference: $name" for (name, build_calls) in QUALITY_SPECIALIZED_CASES
    @testset "T = $T" for T in QUALITY_TYPES
        calls = build_calls(T)
        @test !isempty(calls)
        for (label, f, args) in calls
            @testset "$label" begin
                @test (infer_call(f, args); true)
            end
        end
        specialized_checked[] += 1
    end
end

@testset "Inference: specialized coverage" begin
    @test length(QUALITY_SPECIALIZED_CASES) >= 7
    @test comoving_checked[] == length(QUALITY_TYPES)
    @test specialized_checked[] == length(QUALITY_SPECIALIZED_CASES) * length(QUALITY_TYPES)
end
