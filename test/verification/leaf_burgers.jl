# `LeafMethod` on the inviscid Burgers equation up to the shock, against the characteristics.

using MultisymplecticIntegrators
using MultisymplecticIntegrators: primitive
using GeometricIntegratorsBase: GeometricIntegrator
using GeometricSolutions: ReturnCode
using StaticArrays
using Test

include("../helpers/leaf_families.jl")
include("../helpers/leaf_references.jl")
include("../helpers/leaf_runs_setup.jl")
const R = LeafReferences
const M = MultisymplecticIntegrators
const SHOCK = R.wave_shock()

# The density ψ′(1 + cos(2πψ)/2) of 1 + cos(2πψ)/2 along the warp ψ(y) = y + b₁ sin 2πy +
# b₂ sin 4πy + b₃ sin 6πy + a₁ cos 2πy + a₂ cos 4πy, with y = x − s and
# θ = (s, b₁, b₂, b₃, a₁, a₂).
struct Warp <: LeafAnsatz end
function MultisymplecticIntegrators.primitive(::Warp, θ, x)
    p, y = 2oftype(x, π), x - θ[1]
    ψ = y + θ[2] * sin(p * y) + θ[3] * sin(2p * y) + θ[4] * sin(3p * y) +
        θ[5] * cos(p * y) + θ[6] * cos(2p * y)
    return ψ + sin(p * ψ) / 2p
end
const START = fit_parameters(
    Warp(), exact_law(burgers, R.steepened, 1, 1, 1), [0.25, 0, 0, 0, 0, 0])
warp_method(T = Float64) = LeafMethod(Warp(), T.(START); nodes = 128)
warp_problem(tend, step; T = Float64) = exact_law(burgers, R.steepened, 1, tend, step; T)

@testset "The reference" begin
    # the characteristic from ξ carries u₀(ξ), and it is at ξ + t u₀(ξ) at the time t
    for t in (0.3, 0.6, 0.9) .* SHOCK, ξ in 0.013:0.0517:1

        @test abs(R.steepened(t, ξ + t * R.wave(ξ)) - R.wave(ξ)) < 1e-13
    end
    @test abs(SHOCK - 0.237174) < 1e-6
end

@testset "The evolution error up to 0.9 of the shock time" begin
    h = SHOCK / 80
    p, m = warp_problem(72h, h), warp_method()
    r = run_law(p, m)
    factors = map((20, 40, 56, 64, 72)) do k
        θ = r.traces[k].θ
        # the fit has local minima: from θ alone it misses the closest state at the last three times
        best, _ = projection(Warp(), R.steepened, 1, k * h, θ, START)
        # the distance from the family is far above round-off
        @test best > 1e-2
        distance(Warp(), θ, R.steepened, k * h, 1) / best
    end
    # 1.5 only guards against a regression: it is chosen above the measured 1.02 to 1.39
    @test all(f -> 1 ≤ f < 1.5, factors)
    # the factors of the closest states, to their two decimals: from θ alone the largest is 1.12
    @test all(abs.(factors .- (1.02, 1.06, 1.36, 1.39, 1.36)) .< 0.02)
    @test all(>(1.25), factors[3:5])
    d = drifts(p, m, r)
    @test d.momentum < 1e-12
    @test d.energy < 1e-4
end

@testset "The order" begin
    tend = SHOCK / 2
    f = R.Flow((θ, x) -> primitive(Warp(), θ, x), (u, w, x) -> u^3 / 6, 1.0, 128)
    θ★, H₀ = R.reduced(f, SVector{6}(START), tend, 80), R.hamiltonian(f, START)
    runs = map(n -> run_law(warp_problem(tend, tend / n), warp_method()), (20, 40))
    @test 1.9 < order(map(r -> largest(r.traces[end].θ, θ★), runs)) < 2.1
    @test 1.9 < order(map(r -> maximum(t -> abs(t.energy / H₀ - 1), r.traces), runs)) < 2.1
    s = run_law(warp_problem(tend, tend / 20; T = Float32), warp_method(Float32))
    @test eltype(s.traces[end].θ) == Float32
    @test largest(s.traces[end].θ, runs[1].traces[end].θ) < 1e-3
end

@testset "The shock" begin
    build(c) = GeometricIntegrator(warp_problem(c * SHOCK, c * SHOCK / 20), warp_method())
    for c in (1.001, 1.1)
        @test occursin("shock at t = 0.23717", refusal(() -> build(c), ArgumentError))
    end
    @test build(0.999) isa GeometricIntegrator
end

@testset "Four Gaussian atoms" begin
    # their form is nearly singular at the start, and the run ends in its first steps
    p = warp_problem(72SHOCK / 80, SHOCK / 80)
    a = Atoms(erf, M.mass(p) .* (0.3, 0.3, 0.2, 0.2), 1.0)
    θ = fit_parameters(a, p, [0.15, 0.18, 0.35, 0.18, 0.65, 0.25, 0.9, 0.25])
    m = LeafMethod(a, θ; nodes = 128)
    @test M.leaf_state(M.LeafSystem(p, m), SVector{8}(θ)).form < 1e-4
    r = @test_logs (:warn, r"The run stops at timestep") integrate(p, m)
    @test length(r.traces) < 8
    @test r.solution.retcode == ReturnCode.Unstable
    @test length(solution_error(p, r)) == length(r.traces)
end
