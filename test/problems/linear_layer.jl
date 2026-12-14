using MultisymplecticIntegrators
using ForwardDiff
using SpecialFunctions: airyai, airybi, airybiprime, gamma
using Test

include("../helpers/testsetup.jl")

@testset "Linear layer" begin
    # The first two zeros of `Ai`, which fix the layer's parameters `a = z₁ − z₂` and `z2 = z₂`.
    z₁ = -2.33810741045976703849
    z₂ = -4.08794944413097061664

    @testset "the parameters and the Airy series" begin
        params = LinearLayer.default_parameters()
        @test params.x == 0.0
        @test params.ω == 4.0
        @test params.z2 == z₂
        @test params.a ≈ z₁ - z₂ rtol = 8 * eps(Float64)
        for T in (Float64, Float32), z in (z₁, z₂)

            ai, ai′ = LinearLayer.airy_ai_and_prime(T(z))
            @test ai isa T && ai′ isa T
            @test abs(ai) < 8 * eps(T)
        end
    end

    @testset "the Airy series at zero and on its domain" begin
        # `Ai(0) = 1/(3^(2/3) Γ(2/3))` and `Ai′(0) = −1/(3^(1/3) Γ(1/3))`. At `z = 0` the series
        # returns its two constants, each rounded once to Float64 and once to `T`.
        ai_0, ai′_0 = setprecision(BigFloat, 256) do
            return 1 / (cbrt(big(3))^2 * gamma(big(2) / 3)),
            -1 / (cbrt(big(3)) * gamma(big(1) / 3))
        end
        for T in (Float64, Float32)
            ai, ai′ = LinearLayer.airy_ai_and_prime(zero(T))
            @test ai isa T && ai′ isa T
            @test ai≈ai_0 rtol=eps(T)
            @test ai′≈ai′_0 rtol=eps(T)
        end

        # Against MPFR's `Ai` at 256 bits, and its central difference of step `1e-25` for `Ai′`,
        # whose error is near `1e-50`. Each term and partial sum of the series carries a few
        # roundings, so its error is a few `eps(Float64)` times the sum of the absolute values of
        # its terms, `Bi(|z|)/√3` for `Ai` and `Bi′(|z|)/√3` for `Ai′`; the conversion to `T`
        # adds at most `eps(T)` times the value.
        for T in (Float64, Float32), z in range(-4.1, 2.0; step = 0.01)

            zT = T(z)
            ai_ref, ai′_ref = setprecision(BigFloat, 256) do
                b = BigFloat(zT)
                h = BigFloat(10)^-25
                return Float64(airyai(b)), Float64((airyai(b + h) - airyai(b - h)) / (2h))
            end
            ai, ai′ = LinearLayer.airy_ai_and_prime(zT)
            @test abs(ai - ai_ref) ≤
                  8 * eps(Float64) * airybi(abs(zT)) / sqrt(3) + eps(T) * abs(ai_ref)
            @test abs(ai′ - ai′_ref) ≤
                  8 * eps(Float64) * airybiprime(abs(zT)) / sqrt(3) + eps(T) * abs(ai′_ref)
        end
    end

    @testset "the Airy layer solves its equation and vanishes at its ends" for T in (Float64,
        Float32)
        problem = LinearLayer.problem(T = T)
        params = problem.params
        @test xspan(problem) == (zero(T), one(T))
        @test problem.timespan == (zero(T), T(0.4))
        @test problem.timestep == T(0.05)
        @test problem.xstep == T(0.05)
        @test all(value -> value isa T, params)

        # `u` vanishes at both ends to `8 eps(T)`, and `v = −ω Ai sin(ω t)` to `8 eps(T)` times
        # its amplitude `ω`.
        times = range(zero(T), T(0.4); length = 21)
        for t in times
            data = problem.bcs_function(t, params)
            for side in (data.left, data.right)
                for (name, amplitude) in ((:u, one(T)), (:v, params.ω))
                    value = only(getfield(side, name))
                    @test value isa T
                    @test abs(value) < 8 * eps(T) * amplitude
                end
            end
        end

        points = range(zero(T), one(T); length = 21)
        for (t, x) in zip(times, reverse(points))
            u = LinearLayer.solution_u(t, x, params)
            v = LinearLayer.solution_v(t, x, params)
            w = LinearLayer.solution_w(t, x, params)
            @test u isa T && v isa T && w isa T
            @test only(problem.solutions.u(t, x, params)) == u
            @test only(problem.solutions.v(t, x, params)) == v
            @test only(problem.solutions.w(t, x, params)) == w

            # `FixedBoundary` differentiates the side data in time with a ForwardDiff `Dual`: the
            # time derivative of `u` is `v`, to `8 eps(T)` times the amplitude `ω`.
            u_t = ForwardDiff.derivative(s -> LinearLayer.solution_u(s, x, params), t)
            @test u_t isa T
            @test abs(u_t - v) ≤ 8 * eps(T) * params.ω
            side_t = ForwardDiff.derivative(s -> problem.bcs_function(s, params).left.u, t)
            @test eltype(side_t) === T
            @test maximum(abs, side_t .- problem.bcs_function(t, params).left.v) ≤
                  8 * eps(T) * params.ω
        end
        ics = problem.ics
        @test eltype(ics.u) === T && eltype(ics.v) === T && eltype(ics.w) === T
        @test vec(ics.u) == problem.solutions.u(zero(T), collect(xgrid(problem)), params)

        # The residual `u_tt − u_xx + (ω² + a²(z₂ + a x)) u` of the exact solution, in Float64:
        # `u_xx` is a central difference of step `δ`, of truncation `δ²/12 · |∂ₓ⁴u|` and rounding
        # `4 eps |u| / δ²`, and `u_tt = −ω² u` is the time factor `cos(ω t)`'s.
        if T === Float64
            δ = 1.0e-3
            p = params
            u(t, x) = LinearLayer.solution_u(t, x, p)
            residual_bound = 10 * (δ^2 + eps(T) / δ^2)
            slope_bound = 10 * (δ^2 + eps(T) / δ)
            velocity_bound = 10 * (δ^2 * p.ω^3 + eps(T) / δ)
            for (t, x) in zip(times, reverse(points))
                u_xx = (u(t, x + δ) - 2u(t, x) + u(t, x - δ)) / δ^2
                u_tt = -p.ω^2 * u(t, x)
                r = u_tt - u_xx + (p.ω^2 + p.a^2 * (p.z2 + p.a * x)) * u(t, x)
                @test abs(r) < residual_bound
                w_fd = (u(t, x + δ) - u(t, x - δ)) / (2δ)
                @test abs(LinearLayer.solution_w(t, x, p) - w_fd) < slope_bound
                v_fd = (u(t + δ, x) - u(t - δ, x)) / (2δ)
                @test abs(LinearLayer.solution_v(t, x, p) - v_fd) < velocity_bound
            end
        end
    end

    @testset "the density is the layer's Klein–Gordon density" for T in (Float64, Float32)
        params = map(T, LinearLayer.default_parameters())
        density = LinearLayer.density(; params = params)
        x = T(0.3)
        p = merge(params, (x = x,))
        u, v, w = T(0.7), T(-0.4), T(1.1)
        potential = p.ω^2 + p.a^2 * (p.z2 + p.a * x)
        value = density(u, v, w, p)
        @test value isa T
        @test value≈(v^2 - w^2 - potential * u^2) / 2 rtol=8 * eps(T)
        @test derivative_u(density, u, v, w, p)≈-potential * u rtol=8 * eps(T)
    end
end
