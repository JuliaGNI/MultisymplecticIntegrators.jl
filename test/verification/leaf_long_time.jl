# The energy of three atoms of Korteweg–de Vries over 800 steps of `LeafMethod`, and of the midpoint
# rule without the projection as the control. Two atoms have the two integrals H and J in four
# dimensions; three atoms have two integrals in six.

using ForwardDiff
using LinearAlgebra: norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density
using StaticArrays
using Test

include("../helpers/leaf_families.jl")
const M = MultisymplecticIntegrators

const THREE = Atoms(tanh, (19.2, 14.4, 9.6), 48.0)
const START = SVector(8, 1.25, 24, 1 / 0.6, 40, 2.5)
const PROBLEM = leaf_law(kdv, THREE, START, 48, 80, 0.1)
const METHOD = LeafMethod(THREE, START; nodes = 400)
const SYSTEM = M.LeafSystem(PROBLEM, METHOD)
const ENERGY = M.leaf_energy(SYSTEM, START)

# the largest mean of the signed relative energy error over an eighth of 800 steps
function largest_mean(energies)
    return maximum(k -> abs(sum(energies[(100k + 1):(100k + 100)]) / 100ENERGY - 1), 0:7)
end

@testset "Three atoms" begin
    r = integrate(PROBLEM, METHOD; on_failure = :error)
    @test length(r.traces) == 800
    @test largest_mean([t.energy for t in r.traces]) < 2e-4
    J₀ = M.leaf_momentum(SYSTEM, START)
    @test maximum(t -> abs(t.momentum / J₀ - 1), r.traces) < 1e-8
end

@testset "Control: the midpoint rule without the projection" begin
    P, h = SYSTEM, 0.1
    # the step from θ to v: Dϑ(c)ᵀ(θ − v) + Dϑ(c)(v − θ) + h ∇H(c) = 0 with c = (θ + v)/2
    function step(θ, v)
        function g(v)
            c = (θ + v) / 2
            turn = ForwardDiff.derivative(e -> M.leaf_theta(P, c + e * (v - θ)), 0.0)
            return M.leaf_pull(P, c, θ - v) + turn + h * M.leaf_force(P, c)
        end
        for _ in 1:12
            d = ForwardDiff.jacobian(g, v) \ g(v)
            v -= d
            norm(d) < 1e-10 && return v
        end
        error("the midpoint rule does not converge")
    end
    energies = Float64[]
    θ, guess = START, START - h * (M.leaf_state(P, START).ω \ M.leaf_force(P, START))
    for _ in 1:800
        v = step(θ, guess)
        θ, guess = v, 2v - θ
        push!(energies, M.leaf_energy(P, θ))
    end
    @test largest_mean(energies) > 1e-3
end
