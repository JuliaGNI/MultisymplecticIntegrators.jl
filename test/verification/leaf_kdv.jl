# `LeafMethod` on two solitons of Korteweg–de Vries: the exact solution up to the collision, the
# phase shifts of the reduced flow by an independent code, and the recorded failure of the family in
# the collision, whose kind changes at the ratio κ₂/κ₁ = 1/2.

using ForwardDiff
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density
using Test

include("../helpers/leaf_families.jl")
include("../helpers/leaf_references.jl")
include("../helpers/leaf_runs_setup.jl")
const R = LeafReferences
const L = 64

# The free solitons of the parameters κ₁ > κ₂ start at 12 and 32 on the period 64.
function soliton_run(κ₁, κ₂, tend, h; nodes = 384)
    a, θ₀ = Atoms(tanh, (24κ₁, 24κ₂), Float64(L)), [12, 1 / κ₁, 32, 1 / κ₂]
    u = R.two_solitons(κ₁, κ₂, 12.0, 32.0)
    # the solution is on the line: the period is a window around the middle of the free solitons
    v(t, x) = (c = 22 + 2(κ₁^2 + κ₂^2) * t; u(t, x + L * round((c - x) / L)))
    p = exact_law(kdv, v, L, tend, h; data = x -> density(a, θ₀, x))
    m = LeafMethod(a, θ₀; nodes)
    return (; a, v, p, m, r = run_law(p, m))
end
function measured_shifts(κ₁, κ₂, tend, r)
    θ = r.traces[end].θ
    return θ[1] - 12 - 4κ₁^2 * tend, θ[3] - 32 - 4κ₂^2 * tend
end

@testset "The references" begin
    for (κ₁, κ₂) in ((0.8, 0.5), (0.8, 0.3))
        u = R.two_solitons(κ₁, κ₂, 12.0, 32.0)
        D = ForwardDiff.derivative
        flux(t, y) = u(t, y)^2 / 2 + D(z -> D(w -> u(t, w), z), y)
        residual(t, x) = R.rate(u, t, x) + D(y -> flux(t, y), x)
        @test maximum(abs, residual.((2.0, 12.0, 13.0, 20.0), (10.0:1.7:80.0)')) < 1e-10
        # long after the collision the fast soliton is ahead of free motion by its shift
        x = 12 + 4κ₁^2 * 60 + R.shifts(κ₁, κ₂)[1]
        @test maximum(y -> abs(u(60.0, x + y) - 12κ₁^2 * sech(κ₁ * y)^2), -3:0.1:3) < 1e-10
    end
    # one soliton moves with the speed 4κ² and keeps its width
    @test largest(R.atom_rate([0.0, 1.25], (19.2,)), (2.56, 0)) < 1e-12
    @test largest(R.reduced_shifts(0.8, 0.5),
        R.reduced_shifts(0.8, 0.5; tol = 1e-10, res = 8)) < 1e-5
end

# The bound 1e-2 between the shifts of a run and of the independent flow only guards against a
# regression: it is chosen above the measured differences, 1.6e-3 and 7.2e-3 for the two pairs.
@testset "κ = (0.8, 0.5)" begin
    (; a, v, p, m, r) = soliton_run(0.8, 0.5, 26, 0.05)
    # the evolution factor after k steps, and s₁ − s₂ of the run and of the best fit
    function gate(k)
        θ, t = r.traces[k].θ, 0.05k
        c = (θ[1] + θ[3]) / 2
        # the fit has local minima, one for each order of the atoms
        turned = [[c + d / 2, 1.25, c - d / 2, 2.0] for d in (-6, -3, 3, 6)]
        best, q = projection(a, v, L, t, θ, turned...)
        return (;
            factor = distance(a, θ, v, t, L) / best, run = θ[1] - θ[3], fit = q[1] - q[3])
    end
    @test all(k -> 1 ≤ gate(k).factor < 3, (52, 104, 156, 208))
    # the recorded failure: the best fit changes the order of the atoms, and the flow does not
    g = gate(260)
    @test g.factor > 30
    @test g.run < 0 < g.fit
    e = solution_error(p, r)
    @test e[260] > 10 * e[208]
    d = measured_shifts(0.8, 0.5, 26, r)
    @test largest(d, R.reduced_shifts(0.8, 0.5)) < 1e-2
    # both signs are those of the exact shifts reversed
    @test d[1] < 0 < d[2]
    @test largest(d, R.shifts(0.8, 0.5)) > 0.3
    changes = drifts(p, m, r)
    @test changes.momentum < 1e-9
    @test changes.energy < 1e-3
    # the atoms separate with the widths and the speeds of the free solitons
    θ, before = r.traces[end].θ, r.traces[end - 20].θ
    @test largest(θ[[2, 4]], (1.25, 2)) < 1e-3
    @test largest(θ - before, (2.56, 0, 1, 0)) < 5e-3
end

@testset "κ = (0.8, 0.3)" begin
    (; p, m, r) = soliton_run(0.8, 0.3, 18, 0.05)
    d = measured_shifts(0.8, 0.3, 18, r)
    @test largest(d, R.reduced_shifts(0.8, 0.3)) < 1e-2
    # both signs are right, and the values are wrong
    @test d[1] > 0 > d[2]
    @test largest(d, R.shifts(0.8, 0.3)) > 0.3
    changes = drifts(p, m, r)
    @test changes.momentum < 1e-9
    @test changes.energy < 1e-3
    θ, before = r.traces[end].θ, r.traces[end - 20].θ
    @test largest(θ[[2, 4]], (1.25, 1 / 0.3)) < 1e-3
    @test largest(θ - before, (2.56, 0, 0.36, 0)) < 5e-3
end

@testset "The ratio 1/2" begin
    # one atom with the mass and the momentum of two free solitons of κ₁ = 1, κ₂ = ρ has their
    # energy at ρ = 1/2 alone
    H(m, w) = m^3 / 45w^2 - 2m^2 / 15w^3
    excess(ρ) = H(24(1 + ρ), (1 + ρ) / (1 - ρ + ρ^2)) - 230.4(1 + ρ^5)
    for ρ in (0.1, 0.3, 0.5, 0.7, 0.9)
        @test abs(excess(ρ) - 230.4ρ^2 * (2 - ρ) * (2ρ - 1) / (1 + ρ)) < 1e-10
    end
    # the sign of the shift of the slow atom, −2.2 in the exact solution, changes there
    for (ρ, right) in ((0.45, true), (0.55, false))
        tend = 10 / (1 - ρ^2)
        r = soliton_run(1.0, ρ, tend, tend / ceil(tend / 0.025); nodes = 512).r
        d = measured_shifts(1.0, ρ, tend, r)
        @test (d[2] < 0) == right
        @test largest(d, R.reduced_shifts(1.0, ρ)) < 2e-2
    end
end
