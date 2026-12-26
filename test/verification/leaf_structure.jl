# The symplectic form of `LeafMethod`: closed forms, the defect of one step, and a symplectic step
# in Darboux coordinates of two atoms as the comparison.

using ForwardDiff
using LinearAlgebra: norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density
using StaticArrays
using Test

include("../helpers/leaf_families.jl")
include("../helpers/two_atom_chart.jl")
const M = MultisymplecticIntegrators

function leaf_system(a, θ, nodes)
    return M.LeafSystem(leaf_law(kdv, a, θ, a.L, 1, 1), LeafMethod(a, θ; nodes))
end

@testset "One atom" begin
    # J = m²/(6w) for sech² and m²/(2√(2π) w) for a Gaussian, and ω_sw = ∂_w J = −J/w
    m, w = 7.3, 1.7
    θ = SVector(40.4, w)
    for (g, J) in ((tanh, m^2 / 6w), (erf, m^2 / (2sqrt(2π) * w)))
        P = leaf_system(Atoms(g, (m,), 80.0), θ, 1024)
        @test M.leaf_momentum(P, θ)≈J rtol=1e-13
        @test M.leaf_state(P, θ).ω≈[0 -J/w; J/w 0] rtol=1e-13
    end
    P = leaf_system(Atoms(tanh, (m,), 80.0), θ, 1024)
    @test M.leaf_energy(P, θ)≈m^3 / 45w^2 - 2m^2 / 15w^3 rtol=1e-13
end

@testset "Two Gaussian atoms" begin
    θ, m = SVector(39.3, 1.5, 40.9, 1.0), (2.0, 3.5)
    # ϑ up to a constant, from the overlap m_a m_b N(s_a − s_b; q) with q = (w_a² + w_b²)/2
    function oneform(t)
        s, w = (t[1], t[3]), (t[2], t[4])
        q(a, b) = (w[a]^2 + w[b]^2) / 2
        I(a, b) = m[a] * m[b] * exp(-(s[a] - s[b])^2 / 2q(a, b)) / sqrt(2π * q(a, b))
        K(a, b) = (s[a] - s[b]) / q(a, b) * I(a, b)
        return SVector((I(1, 1) + I(1, 2)) / 2, -w[1] * K(1, 2) / 4,
            (I(2, 1) + I(2, 2)) / 2, -w[2] * K(2, 1) / 4)
    end
    P = leaf_system(Atoms(erf, m, 80.0), θ, 1024)
    D = ForwardDiff.jacobian(oneform, θ)
    E = ForwardDiff.jacobian(t -> M.leaf_theta(P, t), θ)
    @test M.leaf_state(P, θ).ω≈D - D' rtol=1e-13
    @test E - E'≈D - D' rtol=1e-13
end

const ATOMS = sech_atoms()
const SYSTEM = leaf_system(ATOMS, SVector(9.0, 1.3, 13.0, 1.8), 256)
form(θ) = M.leaf_state(SYSTEM, θ).ω
function leaf_step(θ, h)
    r = integrate(leaf_law(kdv, ATOMS, θ, 32, h, h), LeafMethod(ATOMS, θ; nodes = 256);
        on_failure = :error)
    return SVector{4}(r.traces[1].θ)
end
# ‖DΦᵀ ω(Φ) DΦ − ω‖/‖ω‖ of a step Φ, with DΦ by differences of the order 4 or 2
function form_defect(step, θ; δ = 1e-3, order = 4)
    difference(e) = (step(θ + e) - step(θ - e)) / 2δ
    D = mapreduce(hcat, 1:4) do i
        e = δ * SVector{4}(ntuple(==(i), 4))
        order == 2 ? difference(e) : (4difference(e) - difference(2e) / 2) / 3
    end
    return norm(D' * form(step(θ)) * D - form(θ)) / norm(form(θ))
end

@testset "The defect of one step" begin
    # Λ of the projection is O(h²), and the defect is O(h⁵): the step is not symplectic
    θ = SVector(9.0, 1.3, 13.0, 1.8)
    d = map(h -> form_defect(t -> leaf_step(t, h), θ), (0.2, 0.1))
    @test 4.5 < log2(d[1] / d[2]) < 5.5
    @test d[1] > 1e-7
end

@testset "The chart for two atoms" begin
    # a state in the collision
    θ = SVector(31.357, 2.951, 34.366, 1.021)
    ϑ(t) = M.leaf_theta(SYSTEM, t)
    J(t) = M.leaf_momentum(SYSTEM, t)
    velocity(t) = -(form(t) \ M.leaf_force(SYSTEM, t))
    chart_error(n) = TwoAtomChart.chart_error(ϑ, J, form(θ), θ, TwoAtomChart.gauss(n))
    @test chart_error(16) < 1e-8
    # the control: 6 nodes of its quadrature do not give the form
    @test chart_error(6) > 1e-4
    chart_step(t) = TwoAtomChart.chart_step(ϑ, J, velocity, t, 0.2)
    @test largest(chart_step(θ), leaf_step(θ, 0.2)) < 1e-2
    @test form_defect(chart_step, θ; δ = 3e-4, order = 2) <
          form_defect(t -> leaf_step(t, 0.2), θ) / 10
end
