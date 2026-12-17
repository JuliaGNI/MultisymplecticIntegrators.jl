# The fixed-boundary coupling: the residual against the action's gradient. One of the files of
# `test/couplings/fixed_boundary*.jl`, which share `test/helpers/fixed_boundary_setup.jl`.
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: BLAS, ColumnNorm, diag, norm, qr
using MultisymplecticIntegrators
using Random
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, integrate!, reset!,
                                 solutionstep, solver
import GeometricBase: ntime, timesteps

include("../helpers/problem_generator.jl")
include("../helpers/action_oracle.jl")
include("../helpers/testsetup.jl")
# The registry of the scripts and no part of the package: the family's rows are built here.
include(joinpath(@__DIR__, "..", "..", "scripts", "experiments.jl"))
include("../helpers/fixed_boundary_setup.jl")

# ---- FB1 -----------------------------------------------------------------------------

@testset "FB1 the residual is the action's gradient" begin
    rng = Xoshiro(7)
    # N4 and N18's first check: all 24 seeded entries at both element types, in both forms and both
    # modes, on the first and the second slab, at the clause's rule of 20 cells.
    @testset "generated entry, $T, $form, $mode" for T in (Float64, Float32),
        (i, entry) in enumerate(generate_problems(T; rng = Xoshiro(SEED))), form in (:abg, :tsr),
        mode in (:all, :last_layer)

        ansatz = clause_ansatz(entry.problem; form = form, mode = mode)
        problem = entry.problem
        # the step is capped: the second slab's datum is a step's final iterate, converged or not,
        # so the cap changes which datum the second slab carries and not the identity asserted on it
        slab = fixed_slab(problem, ansatz; max_iterations = 3)
        c = cache(slab.int)
        oracle = ActionOracle(problem, slab.method; block = c.ansatz)
        @test length(c.x) == unknown_count(oracle)
        θ = 2 .* rand(rng, T, length(c.x)) .- 1
        datum = fixed_datum(c)
        label = (; entry = i, form = form, mode = mode)
        compare_gradient(slab_residual(slab.int, θ, parameters(problem)),
            oracle_residual(oracle, datum, θ), T;
            oracle = oracle, datum = datum, θ = θ, label = (; label..., slab = 1))
        integrate!(slab.solstep, slab.int)
        next_fixed_slab!(slab, 2)
        θ₂ = 2 .* rand(rng, T, length(c.x)) .- 1
        datum₂ = fixed_datum(c)
        compare_gradient(slab_residual(slab.int, θ₂, parameters(problem)),
            oracle_residual(oracle, datum₂, θ₂), T;
            oracle = oracle, datum = datum₂, θ = θ₂, label = (; label..., slab = 2))
    end
    @testset "the two problems, first and second slab, $name, $form, $mode" for name in (:wave, :sinegordon),
        form in (:abg, :tsr), mode in (:all, :last_layer)

        problem = clause_problem(name; steps = 2)
        slab = fixed_slab(problem, clause_ansatz(problem; form = form, mode = mode);
            max_iterations = 3)
        c = cache(slab.int)
        oracle = ActionOracle(problem, slab.method; block = c.ansatz)
        θ = 2 .* rand(rng, Float64, length(c.x)) .- 1
        datum = fixed_datum(c)
        label = (; entry = name, form = form, mode = mode)
        compare_gradient(slab_residual(slab.int, θ, parameters(problem)),
            oracle_residual(oracle, datum, θ), Float64;
            oracle = oracle, datum = datum, θ = θ, label = (; label..., slab = 1))
        integrate!(slab.solstep, slab.int)
        next_fixed_slab!(slab, 2)
        θ₂ = 2 .* rand(rng, Float64, length(c.x)) .- 1
        datum₂ = fixed_datum(c)
        compare_gradient(slab_residual(slab.int, θ₂, parameters(problem)),
            oracle_residual(oracle, datum₂, θ₂), Float64;
            oracle = oracle, datum = datum₂, θ = θ₂, label = (; label..., slab = 2))
    end
end

@testset "FB1b repeated residual! calls agree and preserve precision" begin
    rng = Xoshiro(23)
    for T in (Float64, Float32), form in (:abg, :tsr), mode in (:all, :last_layer)
        problem = clause_problem(:wave; T = T)
        ansatz = fixed_ansatz(problem; Sx = 4, St = 4, form = form, mode = mode)
        slab = fixed_slab(problem, ansatz)
        c = cache(slab.int)
        p = parameters(problem)
        M.initial_guess!(current(slab.solstep), nothing, p, slab.int)
        θ = T.(2 .* rand(rng, length(c.x)) .- 1)
        θ_other = T.(2 .* rand(rng, length(c.x)) .- 1)
        b1 = zeros(T, length(c.x))
        b2 = zeros(T, length(c.x))
        b3 = zeros(T, length(c.x))
        M.residual!(b1, θ, nothing, p, slab.int)
        m1 = copy(c.ansatz.momentum)
        M.residual!(b2, θ, nothing, p, slab.int)
        m2 = copy(c.ansatz.momentum)
        M.residual!(zeros(T, length(c.x)), θ_other, nothing, p, slab.int)
        M.residual!(b3, θ, nothing, p, slab.int)
        m3 = copy(c.ansatz.momentum)
        @test eltype(b1) === T
        @test b2 == b1
        @test b3 == b1
        @test m2 == m1
        @test m3 == m1
        @test maximum(abs, b1) > zero(T)
        @test maximum(abs, m1) > zero(T)
    end
end
