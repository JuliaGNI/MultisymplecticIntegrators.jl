using MultisymplecticIntegrators
using Symbolics
using Test

include("../helpers/testsetup.jl")

struct _TestDensityParams
    k::Float32
    c::Float64
end

@testset "Lagrangian density" begin
    u = Symbolics.variable(:u)
    v = Symbolics.variable(:v)
    w = Symbolics.variable(:w)
    c = Symbolics.variable(:c)

    @testset "the wave density against its closed form" begin
        density = LagrangianDensity(v^2 / 2 - c^2 * w^2 / 2, u, v, w; params = (c = 0.5,))
        points = ((0.3, 0.7, -0.2), (-1.0, 2.0, 0.5), (0.0, 0.0, 1.0), (2.5, -0.25, 0.75),
            (-0.5, 1.5, -1.5))
        for T in (Float32, Float64), (u₀, v₀, w₀) in points

            uₜ, vₜ, wₜ = T(u₀), T(v₀), T(w₀)
            @test derivative_u(density, uₜ, vₜ, wₜ) ≈ zero(T) atol = tolerance(T)
            @test derivative_v(density, uₜ, vₜ, wₜ) ≈ vₜ rtol = tolerance(T)
            @test derivative_w(density, uₜ, vₜ, wₜ) ≈ -(T(0.5)^2) * wₜ rtol = tolerance(T)
            @test eltype(derivatives(density, uₜ, vₜ, wₜ).v) === T
        end
    end

    @testset "every derivative has the element type of the arguments" for T in (
        Float32, Float64)
        # The wave density has no `u` term, so its built `∂L/∂u` is the literal `0`, and a density
        # of `u` alone has the literal `0` for `∂L/∂v` and `∂L/∂w`; the parameters are of type
        # `T`, so that no derivative is wider than the arguments.
        densities = (Wave.density(params = (c = T(Wave.default_parameters().c),)),
            LagrangianDensity(-u^2 / 2, u, v, w),
            SineGordon.density(params = (c = T(SineGordon.default_parameters().c),)),
            LinearTransport.density(params = (c = T(LinearTransport.default_parameters().c),)))
        for density in densities
            D = density isa LagrangianDensity ? 1 : 2
            uₜ, vₜ, wₜ = D == 1 ? (T(0.3), T(0.7), T(-0.2)) :
                         (T[0.3, 1.1], T[0.7, 0.6], T[-0.2, -0.25])
            partials = derivatives(density, uₜ, vₜ, wₜ)
            for field in (:u, :v, :w)
                value = getfield(partials, field)
                if D == 1
                    @test value isa T
                else
                    @test all(x -> x isa T, value)
                end
            end
        end
        # A wider result is not narrowed to the arguments' type.
        @test derivative_w(Wave.density(), 0.3f0, 0.7f0, -0.2f0) isa Float64
    end

    @testset "the parameters reach every built function" begin
        density = LagrangianDensity(v^2 / 2 - c^2 * w^2 / 2, u, v, w; params = (c = 0.5,))
        @test derivative_w(density, 0.0, 0.0, 1.0, (c = 2.0,)) ≈ -4.0
        @test derivative_v(density, 0.0, 3.0, 0.0, (c = 2.0,)) ≈ 3.0
        @test density(0.0, 2.0, 1.0, (c = 2.0,)) ≈ 2.0 - 2.0
    end

    @testset "the sine-Gordon density" begin
        density = SineGordon.density()
        for T in (Float32, Float64), u₀ in (T(0.5), T(-1.25), T(0.0))

            @test derivative_u(density, u₀, zero(T), zero(T)) ≈ -sin(u₀) rtol = tolerance(T)
            @test derivative_v(density, u₀, T(2), zero(T)) ≈ T(4) * T(2) rtol = tolerance(T)
            @test derivative_w(density, u₀, zero(T), T(3)) ≈ -T(3) rtol = tolerance(T)
        end
    end

    @testset "the transport density" begin
        # The doubled field's density, `L = ψ (v₁ + c w₁)`: component 1 is the transported field,
        # whose velocity and slope enter it, and component 2 the adjoint field, whose value does.
        points = ((0.3, 1.1, 0.7, -0.2), (-1.0, 0.4, 2.0, 0.5), (0.0, 2.5, 0.0, 1.0))
        for T in (Float32, Float64), (u₁, u₂, v₁, w₁) in points

            c = T(0.2)
            density = LinearTransport.density(; params = (c = c,))
            u, v, w = T[u₁, u₂], T[v₁, 0.6], T[w₁, -0.25]
            @test density(u, v, w) ≈ T(u₂) * (T(v₁) + c * T(w₁)) rtol = tolerance(T)
            partials = derivatives(density, u, v, w)
            @test collect(partials.u) ≈ [zero(T), T(v₁) + c * T(w₁)] atol = tolerance(T)
            @test collect(partials.v) ≈ [T(u₂), zero(T)] atol = tolerance(T)
            @test collect(partials.w) ≈ [c * T(u₂), zero(T)] atol = tolerance(T)
            @test typeof(density(u, v, w)) === T
        end
    end

    @testset "static parameter_values inference and constructors" begin
        u_s = Symbolics.variable(:u)
        v_s = Symbolics.variable(:v)
        w_s = Symbolics.variable(:w)
        c_s = Symbolics.variable(:c)
        k_s = Symbolics.variable(:k)
        density = LagrangianDensity(v_s^2 / 2 - c_s^2 * w_s^2 / 2 - k_s * u_s^2 / 2,
            u_s, v_s, w_s; params = (c = 0.5, k = 1.0f0))
        # Heterogeneous NamedTuple in declared order and reordered with an extra key
        p_same = (c = 0.5, k = 1.0f0)
        p_reord = (extra = :ignored, k = 2.0f0, c = 3.0)
        v_same = @inferred MultisymplecticIntegrators.parameter_values(density, p_same)
        v_reord = @inferred MultisymplecticIntegrators.parameter_values(density, p_reord)
        @test v_same === (0.5, 1.0f0)
        @test v_reord === (3.0, 2.0f0)
        # Non-NamedTuple parameter struct
        v_struct = @inferred MultisymplecticIntegrators.parameter_values(
            density, _TestDensityParams(2.0f0, 3.0))
        @test v_struct === (3.0, 2.0f0)
        # 6-argument and 7-argument positional constructors preserve static Names
        d6 = LagrangianDensity(density.L, density.∂u, density.∂v, density.∂w,
            density.names, density.params)
        d7 = LagrangianDensity(density.L, density.∂u, density.∂v, density.∂w,
            density.names, density.params, true)
        @test !d6.linear
        @test d7.linear
        @test (@inferred MultisymplecticIntegrators.parameter_values(d6, p_reord)) ===
              (3.0, 2.0f0)
        @test (@inferred MultisymplecticIntegrators.parameter_values(d7, p_reord)) ===
              (3.0, 2.0f0)
        # Empty parameter list
        d0 = LagrangianDensity(-u_s^2 / 2, u_s, v_s, w_s)
        @test (@inferred MultisymplecticIntegrators.parameter_values(d0, NamedTuple())) ===
              ()
        @test (@inferred MultisymplecticIntegrators.parameter_values(d0, nothing)) === ()
        # point_derivatives on slab (3D) and trace (2D) arrays in Float32 and Float64
        for T in (Float32, Float64)
            dw = Wave.density(; params = (c = T(0.5),))
            u3 = fill(T(0.3), 2, 3, 2)
            v3 = fill(T(0.7), 2, 3, 2)
            w3 = fill(T(-0.2), 2, 3, 2)
            pd3 = @inferred MultisymplecticIntegrators.point_derivatives(
                dw, u3, v3, w3, 1, 2, (c = T(0.5),), Val(2))
            @test pd3.u isa NTuple{2, T} && pd3.v isa NTuple{2, T} && pd3.w isa NTuple{2, T}
            @test pd3.w[1] ≈ -(T(0.5)^2) * T(-0.2) rtol = 8 * eps(T)
            pd2 = @inferred MultisymplecticIntegrators.point_derivatives(
                dw, u3[1, :, :], v3[1, :, :], w3[1, :, :], 2, (c = T(0.5),), Val(2))
            @test pd2.u isa NTuple{2, T} && pd2.v isa NTuple{2, T} && pd2.w isa NTuple{2, T}
            @test pd2.w[2] ≈ -(T(0.5)^2) * T(-0.2) rtol = 8 * eps(T)
        end
    end
end
