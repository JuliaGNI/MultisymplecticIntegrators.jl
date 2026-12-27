using MultisymplecticIntegrators
using Test

include("../helpers/testsetup.jl")

@testset "Vector wave" begin
    @testset "each component carries its own standing wave, component-major" begin
        problem = VectorWave.problem(timespan = (0.0, 0.4), timestep = 0.1, xstep = 0.25)
        params = VectorWave.default_parameters()
        x = xgrid(problem)
        n = length(x)
        ω = π * params.c / params.l
        phase(i, t) = params.A1[i] * cos(ω * t) + params.B1[i] * sin(ω * t + π / 6)
        @test problem.D == 2
        @test size(problem.ics.u) == (n, 2)
        for i in 1:2
            @test problem.ics.u[:, i] ≈
                  [phase(i, 0.0) * sin(π * xi / params.l) for xi in x]
            @test problem.ics.v[:, i] ≈
                  [params.B1[i] * ω * cos(π / 6) * sin(π * xi / params.l) for xi in x]
        end
        @test !(problem.ics.u[:, 1] ≈ problem.ics.u[:, 2])

        a, b = xspan(problem)
        for t in (0.0, 0.3)
            data = problem.bcs_function(t, params)
            @test data.left.u ≈ [phase(i, t) * sin(π * a / params.l) for i in 1:2]
            @test data.right.u ≈ [phase(i, t) * sin(π * b / params.l) for i in 1:2]
            @test data.left.w ≈
                  [phase(i, t) * π / params.l * cos(π * a / params.l) for i in 1:2]
            @test data.right.w ≈
                  [phase(i, t) * π / params.l * cos(π * b / params.l) for i in 1:2]
        end

        @test problem.solutions.u(0.0, x, params) ≈ vec(problem.ics.u)
        @test problem.solutions.u(0.2, 0.3, params) ≈
              [phase(i, 0.2) * sin(π * 0.3 / params.l) for i in 1:2]
        @test_throws ArgumentError VectorWave.problem(params = merge(params, (B2 = (0.0,),)))
    end

    @testset "the vector density is the scalar one per component" begin
        params = (c = 0.5,)
        scalar = Wave.density(; params = params, m = 0.7)
        vector = VectorWave.vector_density(; params = params, m = 0.7, D = 2)
        u = [0.7, -1.3]
        v = [0.2, 0.9]
        w = [-0.4, 0.1]
        got = VectorWave.derivatives(vector, u, v, w, params)
        for i in eachindex(u)
            each = derivatives(scalar, u[i], v[i], w[i], params)
            @test got.u[i] ≈ each.u
            @test got.v[i] ≈ each.v
            @test got.w[i] ≈ each.w
        end
        @test got.u[1] != 0.0
        @test vector(u, v, w, params) ≈
              sum(scalar(u[i], v[i], w[i], params) for i in eachindex(u))
        @test_throws ArgumentError VectorWave.derivatives(
            vector, [0.7], [0.2], [-0.4], params)
        @test_throws ArgumentError vector([0.7], [0.2], [-0.4], params)
    end

    @testset "the quartic coupling is invariant under a rotation" begin
        params = (c = 0.5,)
        m, β = 0.7, 1.3
        vector = VectorWave.vector_density(; params = params, m = m, β = β, D = 2)
        u = [0.7, -1.3]
        v = [0.2, 0.9]
        w = [-0.4, 0.1]
        r² = sum(abs2, u)
        @test vector(u, v, w, params) ≈
              sum(abs2, v) / 2 - params.c^2 * sum(abs2, w) / 2 - m^2 * r² / 2 - β * r²^2 / 4
        for θ in (π / 7, π / 4, 2.0)
            R = [cos(θ) -sin(θ); sin(θ) cos(θ)]
            @test vector(R * u, R * v, R * w, params) ≈ vector(u, v, w, params) rtol = 16 *
                                                                                       eps(Float64)
        end
        got = VectorWave.derivatives(vector, u, v, w, params)
        @test collect(got.u) ≈ @. -m^2 * u - β * r² * u
        @test collect(got.v) ≈ v
        @test collect(got.w) ≈ -params.c^2 .* w
    end

    @testset "the angular momentum of the problem's exact solution" begin
        problem = VectorWave.problem(timespan = (0.0, 1.0), timestep = 0.1, xstep = 0.05)
        params = problem.params
        x = xgrid(problem)
        n = length(x)
        momentum(t) = begin
            u = problem.solutions.u(t, x, params)
            v = problem.solutions.v(t, x, params)
            VectorWave.angular_momentum(u[1:n], u[(n + 1):end], v[1:n], v[(n + 1):end], x)
        end
        # Each component is `aᵢ(t) sin(πx/l)`, so `J = (a₁a₂′ − a₂a₁′) l/2`; at `t = 0`,
        # `aᵢ = A1ᵢ + B1ᵢ/2` and `aᵢ′ = B1ᵢ ω cos(π/6)`.
        ω = π * params.c / params.l
        j₀ = ω * cos(π / 6) * params.l / 2 *
             (params.A1[1] * params.B1[2] - params.A1[2] * params.B1[1])
        @test abs(j₀) > 0.1
        @test momentum(0.0) ≈ j₀ rtol = 16 * eps(Float64)
        @test momentum(0.35) ≈ j₀ rtol = 16 * eps(Float64)
        @test momentum(1.25) ≈ j₀ rtol = 16 * eps(Float64)
    end

    @testset "a Float32 problem evaluates its energy in Float32" begin
        T = Float32
        problem = VectorWave.problem(
            T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.25))
        @test all(value -> eltype(value) === T, problem.params)
        ansatz = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 4), xspan = (zero(T), one(T)),
            n = 3)
        weights = MultisymplecticIntegrators.space_quadrature_weights(ansatz)
        entries = problem.D * length(weights)
        trace = (u = fill(T(0.3), entries), v = fill(T(0.7), entries),
            w = fill(T(-0.2), entries))
        energy = @inferred MultisymplecticIntegrators.step_energy(
            problem.density, problem.params, weights, trace, 1, Val(problem.D))
        @test energy isa T
        @test energy > zero(T)
    end

    @testset "Float32 Wave.density type preservation and direct BCs" begin
        # Float64 m and β are converted to float(typeof(params.c)) so Float32 inputs stay Float32
        for (m, β) in ((1.0, 0.5), (1.0, 0.0), (0.0, 0.5), (1.7, 0.0), (1.7, 0.5))
            d32 = Wave.density(; params = (c = 0.5f0,), m = m, β = β)
            u, v, w = 0.3f0, 0.7f0, -0.2f0
            val = d32(u, v, w)
            du = derivative_u(d32, u, v, w)
            dv = derivative_v(d32, u, v, w)
            dw = derivative_w(d32, u, v, w)
            @test val isa Float32
            @test du isa Float32
            @test dv isa Float32
            @test dw isa Float32
            m32, β32 = Float32(m), Float32(β)
            @test val ≈ v^2 / 2 - 0.25f0 * w^2 / 2 - m32^2 * u^2 / 2 - β32 * u^4 / 4 rtol = 8 *
                                                                                            eps(Float32)
            @test du ≈ -m32^2 * u - β32 * u^3 rtol = 8 * eps(Float32)
            @test dv ≈ v rtol = 8 * eps(Float32)
            @test dw ≈ -0.25f0 * w rtol = 8 * eps(Float32)
        end
        # Integer params.c widens via float(typeof(params.c)) so Float64 m and β do not throw InexactError
        for c_int in (1, Int32(1))
            for (m, β) in ((0.5, 0.0), (0.5, 0.25))
                di = Wave.density(; params = (c = c_int,), m = m, β = β)
                u, v, w = 0.3, 0.7, -0.2
                @test di(u, v, w) ≈ v^2 / 2 - w^2 / 2 - m^2 * u^2 / 2 - β * u^4 / 4 rtol = 8 *
                                                                                           eps(Float64)
                @test derivative_u(di, u, v, w) ≈ -m^2 * u - β * u^3 rtol = 8 *
                                                                            eps(Float64)
                @test derivative_v(di, u, v, w) ≈ v rtol = 8 * eps(Float64)
                @test derivative_w(di, u, v, w) ≈ -w rtol = 8 * eps(Float64)
            end
        end
        # Wave.side_data and VectorWave bcs/solutions preserve element types in Float32 and Float64
        for T in (Float32, Float64)
            wp = Wave.problem(
                T = T, D = 2, timespan = (zero(T), T(0.2)), timestep = T(0.1),
                xspan = (T(0.1), T(0.9)), xstep = T(0.2))
            sd = Wave.side_data(T(0.15), xspan(wp), wp.params, 2)
            @test sd.left.u isa Vector{T} && length(sd.left.u) == 2
            @test sd.left.u[1] == sd.left.u[2]
            @test sd.left.u[1] ≈ Wave.solution_u(T(0.15), T(0.1), wp.params) rtol = 8 *
                                                                                    eps(T)
            @test sd.right.v[1] ≈ Wave.solution_v(T(0.15), T(0.9), wp.params) rtol = 8 *
                                                                                     eps(T)
            @test sd.right.w[1] ≈ Wave.solution_w(T(0.15), T(0.9), wp.params) rtol = 8 *
                                                                                     eps(T)

            vwp = VectorWave.problem(
                T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1),
                xspan = (T(0.1), T(0.9)), xstep = T(0.2))
            bcs = vwp.bcs_function(T(0.15), vwp.params)
            for i in 1:2
                pi = VectorWave.component_parameters(vwp.params, i)
                @test bcs.left.u isa Vector{T} && bcs.right.w isa Vector{T}
                @test bcs.left.u[i] ≈ Wave.solution_u(T(0.15), T(0.1), pi) rtol = 8 * eps(T)
                @test bcs.left.v[i] ≈ Wave.solution_v(T(0.15), T(0.1), pi) rtol = 8 * eps(T)
                @test bcs.right.u[i] ≈ Wave.solution_u(T(0.15), T(0.9), pi) rtol = 8 *
                                                                                   eps(T)
                @test bcs.right.w[i] ≈ Wave.solution_w(T(0.15), T(0.9), pi) rtol = 8 *
                                                                                   eps(T)
            end
            @test Base.return_types(vwp.solutions.u, Tuple{T, T, typeof(vwp.params)}) ==
                  Any[Vector{T}]
            @test Base.return_types(vwp.solutions.u, Tuple{
                T, Vector{T}, typeof(vwp.params)}) == Any[Vector{T}]

            # VectorDensity with β = 0 and β != 0 on NTuple{2, T} inputs
            for βv in (zero(T), T(0.5))
                vd = VectorWave.vector_density(; params = (c = T(0.5),), m = T(0.7), β = βv, D = 2)
                u_t = (T(0.3), T(-0.5))
                v_t = (T(0.2), T(0.4))
                w_t = (T(-0.1), T(0.6))
                lv = vd(u_t, v_t, w_t, (c = T(0.5),))
                dv = VectorWave.derivatives(vd, u_t, v_t, w_t, (c = T(0.5),))
                @test lv isa T
                @test dv.u isa NTuple{2, T} && dv.v isa NTuple{2, T} &&
                      dv.w isa NTuple{2, T}
                r² = u_t[1]^2 + u_t[2]^2
                lv_want = (v_t[1]^2 + v_t[2]^2) / 2 -
                          T(0.5)^2 * (w_t[1]^2 + w_t[2]^2) / 2 -
                          T(0.7)^2 * r² / 2 - βv * r²^2 / 4
                @test lv ≈ lv_want rtol = 8 * eps(T)
                @test dv.u[1] ≈ -T(0.7)^2 * u_t[1] - βv * r² * u_t[1] rtol = 8 * eps(T)
                @test dv.u[2] ≈ -T(0.7)^2 * u_t[2] - βv * r² * u_t[2] rtol = 8 * eps(T)
            end
        end

        # Wave.solution_u/v/w preserve Float64 params when t or x is Float32, while keeping
        # 2-arg Float32 calls in Float32.
        p64 = (c = 0.7, A1 = 0.8, A2 = 0.3, B1 = 0.5, B2 = 0.2, l = 1.7)
        for fn in (Wave.solution_u, Wave.solution_v, Wave.solution_w)
            v_mix = fn(0.37f0, 0.23f0, p64)
            v_64 = fn(Float64(0.37f0), Float64(0.23f0), p64)
            @test v_mix isa Float64
            @test isapprox(v_mix, v_64; rtol = 8 * eps(Float64), atol = 8 * eps(Float64))
            @test fn(0.37f0, 0.23f0) isa Float32
        end

        # VectorWave.vector_density converts β to float(typeof(params.c))
        vd32 = VectorWave.vector_density(; params = (c = 0.5f0,), m = 0.7, β = 1.3, D = 2)
        @test vd32.β === Float32(1.3)
        lt32 = covariant_legendre_transform(vd32)
        z32 = Float32[0.3, -0.5, 0.2, 0.4, -0.1, 0.6]
        @test lt32.hamiltonian(z32, (c = 0.5f0,)) isa Float32
        @test eltype(gradient_S(lt32.hamiltonian, z32, (c = 0.5f0,))) === Float32
        vdi = VectorWave.vector_density(; params = (c = 1,), m = 0.7, β = 1.3, D = 2)
        @test vdi.β === 1.3
    end
end
