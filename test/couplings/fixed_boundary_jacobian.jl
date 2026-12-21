# The fixed-boundary coupling: the anchor of the hidden parameters and the gauge it removes from the
# slab Jacobian. One of the files of `test/couplings/fixed_boundary*.jl`, which share
# `test/helpers/fixed_boundary_setup.jl`.
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: svdvals
using MultisymplecticIntegrators
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, history, reset!,
                                 solutionstep

include("../helpers/fixed_boundary_setup.jl")

@testset "B2 the gauge" begin
    # At a solved state the action is invariant, to first order, under a shift of the hidden
    # parameters that the amplitudes absorb; the anchor `−(h/2) μ Σ (…)²` adds `h μ` to the
    # Jacobian in those directions, so its smallest singular value is of order `h μ`, and at
    # `μ = 0` the Jacobian is singular to round-off. The network refuses `mu_anchor = 0`, so the
    # singular case sets the slab's anchor to zero after the slab is built at `1e-4`. Measured:
    # `smin/(h μ)` in `0.15–1.0` and `smin/smax ≤ 7.9e-12` at `0`, both types and both
    # activations.
    for T in (Float64, Float32), activation in (:silu, :snake)

        problem = fb_problem(:wave, T; steps = 1)
        solved = fb_steps(problem, fb_network(problem; activation = activation))
        @test solved.steps[1].code == M.GeometricSolvers.SUCCESS
        x = solved.steps[1].x
        h = T(timestep(problem))
        for μ in (1e-4, 1e-6, 0.0)
            a = fb_network(problem; activation = activation, mu_anchor = μ > 0 ? μ : 1e-4)
            slab = fb_slab(problem, a)
            # the data's mean square is below one, so the run's anchor is `mu_anchor`
            @test slab.c.coupling.mu == T(a.mu_anchor)
            slab.c.coupling.mu = T(μ)
            params = parameters(problem)
            f!(b, y) = M.residual!(b, y, nothing, params, slab.int)
            s = svdvals(M.jacobian_of(f!, x, length(x)))
            if μ > 0
                @test s[end] ≥ T(0.1) * h * T(μ)
                @test s[end] ≤ 2 * h * T(μ)
            else
                @test s[end] ≤ 1e-8 * s[1]
            end
        end
    end
end
