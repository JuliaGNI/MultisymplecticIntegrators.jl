# JET's optimisation analysis of the two entry points of the Newton solve, `residual!` and
# `cache(int, T)`, for every method of `QUALITY_METHODS` at both element types and both component
# counts (unforced and forced), for `CoMovingSplineAnsatz` on `SineGordon.problem`, for `CellAnsatz`
# on `SineGordon.periodic_problem` (unforced and forced), and for every specialized integrator
# family in `QUALITY_SPECIALIZED_CASES` at both element types. The analysis of `cache` follows the
# cache dictionary's `getindex` into the construction of the cache, so a runtime dispatch in a check
# that runs when the cache is built counts as a report.

using JET
using MultisymplecticIntegrators
using GeometricIntegratorsBase: cache, residual!
using Test

include("../helpers/quality_cases.jl")

const JET_WORKS = JET.JET_AVAILABLE

function residual_reports(args)
    JET.get_reports(JET.report_opt(residual!, typeof.(args);
        target_modules = (MultisymplecticIntegrators,)))
end

# The call `cache(int, T)` with `T` known at the call site, as the integrator makes it. A reflection
# on `cache` at `Type{T}` analyses, from Julia 1.14, a specialisation that no real call compiles
# (JuliaLang/julia#63965), and reports runtime dispatches that the real call does not make (issue
# #74). The static parameter of `Val{T}` gives the call the signature that a real call compiles.
cache_at(int, ::Val{T}) where {T} = cache(int, T)

function cache_reports(int, T)
    JET.get_reports(JET.report_opt(cache_at, Tuple{typeof(int), Val{T}};
        target_modules = (MultisymplecticIntegrators, @__MODULE__)))
end

function specialized_reports(f, args)
    JET.get_reports(JET.report_opt(f, typeof.(args);
        target_modules = (MultisymplecticIntegrators, @__MODULE__)))
end

if !JET_WORKS
    @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
else
    @testset "JET: $name" for (name, make) in QUALITY_METHODS
        @testset "T = $T, D = $D, forced = $forced" for T in QUALITY_TYPES,
            D in QUALITY_COMPONENTS, forced in QUALITY_FORCED
            int, args = quality_entry(make, T, D, forced)
            @test isempty(residual_reports(args))
            @test isempty(cache_reports(int, T))
        end
    end

    @testset "JET: B-spline ansatz, coefficient restriction (linear_solver = true)" begin
        make_lin = (T, D) -> SpaceTimeGalerkin(
            quality_spline(T, Dirichlet()), CoefficientRestriction(); linear_solver = true)
        @testset "T = $T, D = $D" for T in QUALITY_TYPES, D in QUALITY_COMPONENTS

            int, args = quality_entry(make_lin, T, D, false)
            @test isempty(residual_reports(args))
            @test isempty(cache_reports(int, T))
        end
    end

    comoving_checked = Ref(0)
    @testset "JET: co-moving spline ansatz, coefficient restriction" begin
        @testset "T = $T" for T in QUALITY_TYPES
            int, args = quality_comoving_entry(T)
            @test isempty(residual_reports(args))
            @test isempty(cache_reports(int, T))
            comoving_checked[] += 1
        end
    end

    @testset "JET: cell ansatz, face multipliers" begin
        @testset "T = $T, forced = $forced" for T in QUALITY_TYPES, forced in QUALITY_FORCED

            int, args = quality_cells_entry(T, forced)
            @test isempty(residual_reports(args))
            @test isempty(cache_reports(int, T))
        end
    end

    specialized_checked = Ref(0)
    @testset "JET: $name" for (name, build_calls) in QUALITY_SPECIALIZED_CASES
        @testset "T = $T" for T in QUALITY_TYPES
            calls = build_calls(T)
            @test !isempty(calls)
            for (label, f, args) in calls
                @testset "$label" begin
                    @test isempty(specialized_reports(f, args))
                end
            end
            specialized_checked[] += 1
        end
    end

    @testset "JET: specialized coverage" begin
        @test length(QUALITY_SPECIALIZED_CASES) >= 7
        @test comoving_checked[] == length(QUALITY_TYPES)
        @test specialized_checked[] ==
              length(QUALITY_SPECIALIZED_CASES) * length(QUALITY_TYPES)
    end
end
