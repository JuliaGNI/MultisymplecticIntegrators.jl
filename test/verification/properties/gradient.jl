using GeometricBase: parameters
using GeometricIntegratorsBase
using MultisymplecticIntegrators
using Random
using Test

import GeometricIntegratorsBase: cache, integrate!

include("../../helpers/problem_generator.jl")
include("../../helpers/action_oracle.jl")

const M = MultisymplecticIntegrators

"""
    compare_gradient(b, ∇S, T)

The package's residual `b` against the oracle's `∇S`: both finite, the gradient at least `1/100` in
its largest entry, and the difference at most `100 eps(T)` relative to that entry. No scale and no
sign is fitted between the two.
"""
function compare_gradient(b, ∇S, ::Type{T}) where {T}
    @test all(isfinite, b)
    @test all(isfinite, ∇S)
    scale = maximum(abs, ∇S)
    @test scale ≥ T(1 // 100)
    @test maximum(abs, b - ∇S) ≤ 100 * eps(T) * scale
end

@testset "A3a the residual is the gradient of the action, $T" for T in (Float64, Float32)
    entries = generate_problems(T; rng = Xoshiro(SEED))
    rng = Xoshiro(SEED + 1)
    @testset "entry $i, $(nameof(typeof(coupling)))" for (i, entry) in enumerate(entries),
        coupling in COUPLINGS

        slab = first_slab(entry, coupling)
        oracle = ActionOracle(entry.problem, slab.method)
        c = cache(slab.int)
        params = parameters(entry.problem)
        N = length(c.x)
        @test N == unknown_count(oracle)
        b = zeros(T, N)
        # the first slab, at a random vector away from the solution
        θ₁ = 2 .* rand(rng, T, N) .- 1
        M.residual!(b, θ₁, nothing, params, slab.int)
        datum = first_datum(oracle)
        compare_gradient(b, oracle_residual(oracle, datum, θ₁), T)
        # the second slab, whose datum the oracle carries from the first slab's solved vector
        integrate!(slab.solstep, slab.int)
        solved = copy(c.x)
        next_slab!(slab, 2)
        θ₂ = 2 .* rand(rng, T, N) .- 1
        M.residual!(b, θ₂, nothing, params, slab.int)
        compare_gradient(b, oracle_residual(oracle, next_datum(oracle, datum, solved), θ₂), T)
    end
end

@testset "Default reduced time rule residual equals ActionOracle gradient, $T" for T in (
    Float64, Float32)
    entries = generate_problems(T; rng = Xoshiro(SEED))
    rng = Xoshiro(SEED + 101)
    # Pick general nonlinear entries (D = 1 and D = 2, non-dyadic spans, time-dependent side data)
    sample_entries = (entries[21], entries[22])
    @testset "entry $k, p = $p, nt_cells = $nt_cells, $(nameof(typeof(coupling)))" for (k, entry) in enumerate(
            sample_entries),
        p in (1, 2),
        nt_cells in (1, 2),
        coupling in COUPLINGS
        xb = coupling isa CoefficientRestriction ? entry.x_boundary :
             coupling isa WeakInitialCondition ? Dirichlet() : Free()
        # Construct with default n = nothing so interior time rule uses n_t = p
        a = TensorBSplineAnsatz(degree = p, ncells = (nt_cells, 5),
            xspan = xspan(entry.problem), x_boundary = xb)
        method = SpaceTimeGalerkin(a, coupling)
        int = GeometricIntegrator(entry.problem, method)
        solution = GeometricSolution(entry.problem)
        solstep = solutionstep(int, solution[0])
        slab = (; problem = entry.problem, method, int, solution, solstep)
        next_slab!(slab, 1)

        oracle = ActionOracle(entry.problem, method)
        @test length(oracle.t̂) == nt_cells * p
        @test length(oracle.t̂_b) == nt_cells * (p + 1)
        c = cache(int)
        params = parameters(entry.problem)
        N = length(c.x)
        @test N == unknown_count(oracle)
        b = zeros(T, N)
        # First slab at a random vector away from the solution
        θ₁ = T[2 * rand(rng) - 1 for _ in 1:N]
        M.residual!(b, θ₁, nothing, params, int)
        datum = first_datum(oracle)
        compare_gradient(b, oracle_residual(oracle, datum, θ₁), T)
        # Second slab carrying solved datum forward
        integrate!(solstep, int)
        solved = copy(c.x)
        next_slab!(slab, 2)
        θ₂ = T[2 * rand(rng) - 1 for _ in 1:N]
        M.residual!(b, θ₂, nothing, params, int)
        compare_gradient(b, oracle_residual(oracle, next_datum(oracle, datum, solved), θ₂), T)
    end
end
