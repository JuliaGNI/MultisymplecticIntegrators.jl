# The fixed-boundary coupling: the allocations of its steps and the tie-breakers of its
# `check_coupling` methods. One of the files of `test/couplings/fixed_boundary*.jl`, which share
# `test/helpers/fixed_boundary_setup.jl`.
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, history, reset!,
                                 solutionstep

include("../helpers/fixed_boundary_setup.jl")
include("../helpers/step_allocations.jl")

@testset "FixedBoundaryNetwork step allocations" begin
    # A later step allocates the same whatever the size of the basis and of the space rule: the
    # bytes it allocates do not scale with the unknowns (44 against 79 in `Float64`) or with the
    # nodes (128 against 256). Windows quantises the figures by 16 bytes, so the difference holds
    # to 64 bytes, far below the 352 bytes of one vector of the unknowns.
    for T in (Float64, Float32)
        problem = fb_problem(:wave, T)
        steps(a) = begin
            method = SpaceTimeGalerkin(a, FixedBoundary())
            result = integrate(problem, method)
            @test result.solution.retcode == ReturnCode.Success
            @test eltype(result.solution.u[end]) === T
            # every method a step reaches is compiled by a run of an integrator of the same types
            integrate(GeometricIntegrator(problem, method))
            best = later_step_allocations(GeometricIntegrator(problem, method))
            for _ in 2:5
                best .= min.(
                    best, later_step_allocations(GeometricIntegrator(problem, method)))
            end
            best
        end
        base = steps(fb_network(problem))
        if Base.JLOptions().check_bounds != 1
            @test maximum(abs, steps(fb_network(problem; nfeatures = 16)) .- base) ≤ 64
            @test maximum(abs, steps(fb_network(problem; ncells = 64)) .- base) ≤ 64
        end
    end
end

@testset "B2 the tie-breakers" begin
    ambiguous = filter(Test.detect_ambiguities(MultisymplecticIntegrators)) do (m1, m2)
        m1.name === :check_coupling || m2.name === :check_coupling
    end
    @test isempty(ambiguous)
    problem = fb_problem(:wave, Float64)
    a = fb_network(problem)
    @test M.check_coupling(problem, FixedBoundary(), a) === nothing
    @test_throws r"^ArgumentError: TangentAdjoint takes a WarpedSplineAnsatz, got FixedBoundaryNetwork$" M.check_coupling(
        problem, TangentAdjoint(), a)
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary coupling, got HardConstraintLifting$" M.check_coupling(
        problem, HardConstraintLifting(), a)
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary coupling, got CoefficientRestriction$" M.check_coupling(
        problem, CoefficientRestriction(), a)
    warped = WarpedSplineAnsatz(; degree = (1, 3), ncells = (1, 6), xspan = (0.0, 1.0),
        warp = Dirichlet())
    @test_throws r"^ArgumentError: FixedBoundary cannot pair with a WarpedSplineAnsatz; a WarpedSplineAnsatz takes CoefficientRestriction or TangentAdjoint$" M.check_coupling(
        problem, FixedBoundary(), warped)
    elm = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 8, features = :silu)
    @test_throws r"^ArgumentError: FixedBoundary cannot pair with a SpatialELMAnsatz; a SpatialELMAnsatz takes CoefficientRestriction$" M.check_coupling(
        problem, FixedBoundary(), elm)
end
