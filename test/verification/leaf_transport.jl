# `LeafMethod` on linear transport of a pulse that is not in the family: the constant speed, whose
# discrete flow is the shift, and a variable speed against the characteristics.

using ForwardDiff
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density, primitive
using StaticArrays
using Test

include("../helpers/leaf_families.jl")
include("../helpers/leaf_references.jl")
include("../helpers/leaf_runs_setup.jl")
const R = LeafReferences
const M = MultisymplecticIntegrators
const SHIFT = SVector(1, 0, 1, 0, 1, 0)

@testset "The reference for the variable speed" begin
    residual(t, x) = R.rate(R.varied, t, x) +
                     ForwardDiff.derivative(y -> R.speed(y) * R.varied(t, y), x)
    @test maximum(abs, residual.(0.03:0.05:0.4, (0.013:0.0517:1)')) < 1e-11
    @test maximum(x -> abs(R.varied(0.0, x) - R.pulse(x)), 0:0.01:1) < 1e-14
end

@testset "The shift of the projected pulse, $T" for (T, bound) in (
    (Float64, 1e-12), (Float32, 3e-5))
    a, θ₀ = pulse_atoms(T)
    e₀ = distance(a, θ₀, R.shifted, T(0), 1)
    # the pulse is not in the family
    @test 1.5e-3 < e₀ / norm₂(R.pulse, 1) < 2.2e-3
    for h in (0.01, 0.1, 0.7, 3.0)
        r = run_law(exact_law(transport, R.shifted, 1, 10h, h; T), LeafMethod(a, θ₀; nodes = 128))
        @test length(r.traces) == 10
        errors = [largest(t.θ, θ₀ .+ T(k * h) .* SHIFT) for (k, t) in enumerate(r.traces)]
        @test maximum(errors) < bound * (1 + 10h)
        rtol = T == Float64 ? 1e-9 : 2e-3 * (1 + 10h)
        @test isapprox(distance(a, r.traces[end].θ, R.shifted, T(10h), 1), e₀; rtol)
    end
end

@testset "Control: the two-step rule from a start off by 1e-7" begin
    a, θ = pulse_atoms()
    p = exact_law(transport, R.shifted, 1, 20, 0.1)
    P, h, θ₀ = M.LeafSystem(p, LeafMethod(a, θ; nodes = 128)), 0.1, SVector{6}(θ)
    function twostep(θ, q)
        function g(v)
            c = (θ + v) / 2
            return q + M.leaf_pull(P, c, v - θ) / 2 - M.leaf_theta(P, c) -
                   h / 2 * M.leaf_force(P, c)
        end
        v = θ + h * SHIFT
        for _ in 1:20
            v -= ForwardDiff.jacobian(g, v) \ g(v)
        end
        c = (θ + v) / 2
        return v,
        M.leaf_pull(P, c, v - θ) / 2 + M.leaf_theta(P, c) - h / 2 * M.leaf_force(P, c)
    end
    # the error of the momentum moves θ by 1e-3 in each odd step, and it does not decay
    θ, q = θ₀, M.leaf_theta(P, θ₀) + 1e-7 * SVector(1.0, -1, 0.5, 1, 0.3, -0.7)
    for k in 1:199
        θ, q = twostep(θ, q)
    end
    @test 1e-4 < largest(θ, θ₀ + 199h * SHIFT) < 1e-2
    @test largest(run_law(p, LeafMethod(a, θ₀; nodes = 128)).traces[end].θ,
        θ₀ + 20 * SHIFT) < 1e-11
end

@testset "The variable speed" begin
    a, θ₀ = pulse_atoms()
    f = R.Flow((θ, x) -> primitive(a, θ, x), (u, w, x) -> R.speed(x) * u^2 / 2, 1.0, 160)
    θ★, H₀ = R.reduced(f, SVector{6}(θ₀), 0.4, 200), R.hamiltonian(f, θ₀)
    runs = map((0.005, 0.0025)) do h
        run_law(exact_law(variable_speed, R.varied, 1, 0.4, h), LeafMethod(a, θ₀; nodes = 128))
    end
    @test 1.9 < order(map(r -> largest(r.traces[end].θ, θ★), runs)) < 2.1
    @test 1.9 < order(map(r -> maximum(t -> abs(t.energy / H₀ - 1), r.traces), runs)) < 2.1
    # J is no invariant, because the speed depends on x
    @test drift([t.momentum for t in runs[2].traces]) > 1e-3
    θ = runs[2].traces[end].θ
    run, best = distance(a, θ, R.varied, 0.4, 1), projection(a, R.varied, 1, 0.4, θ)[1]
    # 1.15 only guards against a regression: it is chosen above the measured factor 1.07
    @test 1 ≤ run / best < 1.15
    p = exact_law(variable_speed, R.varied, 1, 0.4, 0.0025)
    @test solution_error(p, runs[2])[end] ≈
          maximum(x -> abs(density(a, θ, x) - R.varied(0.4, x)), xgrid(p))
end

# Five Gaussian atoms at fixed places, whose masses move at a fixed sum: a family in a leaf that is
# not closed under translations.
struct Pinned <: LeafAnsatz
    mass::Float64
end
function MultisymplecticIntegrators.primitive(a::Pinned, θ, x)
    m = (θ[1], θ[2], θ[3], θ[4], a.mass - θ[1] - θ[2] - θ[3] - θ[4])
    return sum(ntuple(k -> m[k] * periodic_sum(erf, x, 0.15k, 0.09sqrt(2), 1) / 2, Val(5)))
end

@testset "Control: a family without translations" begin
    p = exact_law(transport, R.shifted, 1, 0.2, 0.02)
    a = Pinned(M.mass(p))
    θ₀ = fit_parameters(a, p, [0.1, 0.4, 0.3, 0.1] .* a.mass)
    θ = run_law(p, LeafMethod(a, θ₀; nodes = 128)).traces[end].θ
    @test distance(a, θ, R.shifted, 0.2, 1) > 1.3 * projection(a, R.shifted, 1, 0.2, θ₀)[1]
end
