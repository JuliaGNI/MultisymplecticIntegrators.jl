using MultisymplecticIntegrators
using Test

include("../helpers/testsetup.jl")

@testset "Sine-Gordon" begin
    @testset "the vacuum has zero energy" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T)
        density = problem.density
        params = problem.params
        c = params.c
        @test c === T(SineGordon.default_parameters().c)

        # `L = ½(c v² − w²) − (1 − cos u)` vanishes at the vacuum `u = v = w = 0`.
        vacuum = density(zero(T), zero(T), zero(T), params)
        @test vacuum == zero(T)
        @test vacuum isa T
        @test energy_density(density, zero(T), zero(T), zero(T), params) == zero(T)

        # The energy density `½(c v² + w²) + 1 − cos u` at `u = π` carries `1 − cos π = 2`.
        energy = energy_density(density, T(π), T(0.3), T(-0.2), params)
        @test energy isa T
        @test energy≈(c * T(0.09) + T(0.04)) / 2 + 2 rtol=8 * eps(T)

        # The potential `−(1 − cos u)` gives `∂L/∂u = −sin u`, the sine-Gordon equation's term.
        for u in (T(0.5), T(-1.25), T(2))
            ∂u = derivative_u(density, u, T(0.3), T(-0.2), params)
            @test ∂u isa T
            @test ∂u≈-sin(u) rtol=8 * eps(T)
        end
    end

    @testset "the kink and the defaults are those of the travelling kink" for T in (Float64,
        Float32)
        @test SineGordon.default_parameters() == (c = 4.0, velocity = 0.25)
        params = SineGordon.default_parameters()
        γ = SineGordon.lorentz_factor(params)
        @test γ ≈ 1 / sqrt(1 - 4.0 * 0.25^2)
        t, x = T(0.3), T(0.4)
        ξ = T(γ) * (x - T(params.velocity) * t)
        u = SineGordon.solution_u(t, x, params)
        v = SineGordon.solution_v(t, x, params)
        w = SineGordon.solution_w(t, x, params)
        @test u isa T && v isa T && w isa T
        @test u≈4 * atan(exp(ξ)) rtol=8 * eps(T)
        @test v≈-4 * T(γ) * T(params.velocity) * exp(ξ) / (1 + exp(2ξ)) rtol=8 * eps(T)
        @test w≈4 * T(γ) * exp(ξ) / (1 + exp(2ξ)) rtol=8 * eps(T)
    end
end
