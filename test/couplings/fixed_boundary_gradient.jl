# The fixed-boundary coupling: the residual against the gradient of the anchored action, and the
# units at the signed zero and at a non-finite value of their argument. One of the files of
# `test/couplings/fixed_boundary*.jl`, which share `test/helpers/fixed_boundary_setup.jl`.
using ForwardDiff
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
using MultisymplecticIntegrators
using Random
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, history, reset!,
                                 solutionstep

include("../helpers/action_oracle.jl")
include("../helpers/fixed_boundary_setup.jl")

"""
The residual of the first slab of `a` on `problem` and the momentum it hands on, at the guess moved
by `0.3` times a seeded normal draw of `Float64`, rounded to `T`, and the oracle's at the same vector.
"""
function oracle_comparison(problem, a, seed)
    slab = fb_slab(problem, a)
    M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
    x0 = copy(slab.c.x)
    T = eltype(x0)
    rng = Xoshiro(seed)
    x = T[x0[i] + 0.3 * randn(rng) for i in eachindex(x0)]
    b = fb_residual(slab, x)
    momentum = copy(slab.c.ansatz.momentum)
    d = slab.c.coupling
    datum = (q = copy(d.q0), p = copy(d.momentum), start = d.start)
    R, P = oracle_residual(FixedBoundaryOracle(problem, a), datum, x)
    return (; b, momentum, R, P, datum, x)
end

@testset "B2 the action oracle" begin
    # the house comparison of an oracle and a slab that evaluate the same quadrature in the same
    # precision: `100 eps(T)` times the oracle's largest entry. Measured: at most 38 of the 100.
    for T in (Float32, Float64), kind in (:wave, :sine_gordon, :periodic),
        activation in M.FIXED_BOUNDARY_ACTIVATIONS, μ in (1e-4, 1e-3)
        problem = fb_problem(kind, T)
        a = fb_network(problem; activation = activation, mu_anchor = μ)
        for seed in 1:3
            r = oracle_comparison(problem, a, seed)
            scale = maximum(abs, r.R)
            @test all(isfinite, r.b) && all(isfinite, r.R)
            @test scale ≥ 1 / 100
            @test maximum(abs, r.b - r.R) ≤ 100 * eps(T) * scale
            @test maximum(abs, r.momentum - r.P) ≤ 100 * eps(T) * scale
        end
    end
    # the oracle without the datum's momentum `p₀`, the residual of another step, fails the bound
    problem = fb_problem(:wave, Float64)
    a = fb_network(problem)
    r = oracle_comparison(problem, a, 1)
    off, _ = oracle_residual(
        FixedBoundaryOracle(problem, a), merge(r.datum, (p = 0 * r.datum.p,)),
        r.x)
    @test !(maximum(abs, r.b - off) ≤ 100 * eps(Float64) * maximum(abs, off))
end

@testset "B2 the signed zero of the units" begin
    # The tables of a one-unit slab hold the unit `σ(η (τ − τc))`, its slope in `τ` and their
    # derivatives in `η` and `τc`: the entries of the Hessian of `c σ(η (τ − τc))` in `(c, η, τc)`
    # and of its slope. Each is a product of `σ`, `σ'` or `σ''` and the parameters, rounded a few
    # times: `16 eps` of its scale.
    # `σ` is the closed form of the activation's name, not the network's function, and its
    # `σ'(0)` and `σ''(0)` are those that AbstractNeuralNetworks 0.11 gives.
    T = Float64
    problem = fb_problem(:wave, T)
    derivatives_at_zero = Dict(:silu => (0.5, 0.5), :swish => (0.5, 1.0),
        :mish => (0.6, 0.64), :snake => (1.0, 1.6), :rational => (1.0, 1.0),
        :tanh => (1.0, 0.0))
    for activation in M.FIXED_BOUNDARY_ACTIVATIONS
        a = fb_network(problem; St = 1, activation = activation)
        σ = oracle_activation(activation, T)
        σ1(z) = ForwardDiff.derivative(σ, z)
        σ2(z) = ForwardDiff.derivative(σ1, z)
        d1, d2 = derivatives_at_zero[activation]
        @test abs(σ1(0.0) - d1) ≤ 16 * eps(T) && abs(σ2(0.0) - d2) ≤ 16 * eps(T)
        # the second derivative at the two zeros agrees, and so do the values of the package's own
        for z in (0.0, -0.0)
            v, s, c = M.unit_derivatives(a.σ, z)
            @test !isnan(v) && !isnan(s) && !isnan(c)
            @test (v, s, c) == M.unit_derivatives(a.σ, -z)
            @test abs(c - σ2(0.0)) ≤ 16 * eps(T) * max(1, abs(σ2(0.0)))
            @test abs(s - σ1(0.0)) ≤ 16 * eps(T) * max(1, abs(σ1(0.0)))
        end
        slab = fb_slab(problem, a)
        M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
        off = M.hidden_offset(a)
        for η in (-1.2, 1.2), q in (1, 3)
            # the unit's centre at the time node `q`, so that `τ − τc` is an exact zero there
            x = copy(slab.c.x)
            x[off + 1] = η
            x[off + 2] = a.tnode[q]
            fb_residual(slab, x)
            s = slab.c.ansatz
            c = 0.7
            H = ForwardDiff.hessian(y -> y[1] * σ(y[2] * (a.tnode[q] - y[3])), [
                c, η, a.tnode[q]])
            @test all(isfinite, H)
            # at the centre, the closed forms from `σ'(0)` and `σ''(0)`
            @test abs(H[1, 3] - (-σ1(0.0) * η)) ≤ 16 * eps(T) * abs(σ1(0.0) * η)
            @test abs(H[2, 3] - (-c * σ1(0.0))) ≤ 16 * eps(T) * abs(c * σ1(0.0))
            @test abs(H[3, 3] - c * σ2(0.0) * η^2) ≤
                  16 * eps(T) * max(abs(c * σ2(0.0) * η^2), 1)
            @test H[1, 2] == 0 && H[2, 2] == 0
            # and the package's tables carry them
            @test abs(s.unit_dc[q, 1] - H[1, 3]) ≤ 16 * eps(T) * abs(H[1, 3])
            @test abs(-c * s.unit_slope_dη[q, 1] - H[2, 3]) ≤ 16 * eps(T) * abs(H[2, 3])
            @test abs(-c * s.unit_slope_dc[q, 1] - H[3, 3]) ≤
                  16 * eps(T) * max(abs(H[3, 3]), 1)
            @test s.unit_dη[q, 1] == 0
            # at every other node, where `τ − τc` is not zero, the unit and its derivatives are
            # those of `σ(η (τ − τc))`, the sign of `η` kept
            for (r, τ) in enumerate(a.tnode)
                r == q && continue
                z = η * (τ - a.tnode[q])
                @test abs(s.unit_value[r, 1] - σ(z)) ≤ 16 * eps(T) * max(abs(σ(z)), 1)
                @test abs(s.unit_slope[r, 1] - σ1(z) * η) ≤
                      16 * eps(T) * max(abs(σ1(z) * η), 1)
                @test abs(s.unit_dc[r, 1] + σ1(z) * η) ≤
                      16 * eps(T) * max(abs(σ1(z) * η), 1)
            end
        end
    end
end

@testset "B2 a non-finite argument of the units" begin
    # every activation gives `NaN` for the unit and its derivatives, in the solver's precision and
    # on the dual numbers of its Jacobian, so that a diverged `η` ends the step as non-finite
    for T in (Float32, Float64), activation in M.FIXED_BOUNDARY_ACTIVATIONS

        problem = fb_problem(:wave, T)
        a = fb_network(problem; St = 1, activation = activation)
        for z in (T(Inf), T(-Inf), T(NaN))
            @test all(isnan, M.unit_derivatives(a.σ, z))
            dual = ForwardDiff.Dual{Nothing}(z, one(T))
            @test all(d -> isnan(ForwardDiff.value(d)), M.unit_derivatives(a.σ, dual))
        end
        slab = fb_slab(problem, a)
        M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
        x = copy(slab.c.x)
        x[M.hidden_offset(a) + 1] = T(Inf)
        @test !all(isfinite, fb_residual(slab, x))
    end
end
