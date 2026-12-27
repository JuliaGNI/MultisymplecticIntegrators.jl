using MultisymplecticIntegrators
using Test

include("../helpers/testsetup.jl")

# The energy of the initial data, the trapezoidal rule over the grid of the energy density of the
# two components at each point.
function initial_energy(problem)
    (; u, v, w) = problem.ics
    x = collect(xgrid(problem))
    e = [energy_density(problem.density, u[r, :], v[r, :], w[r, :], problem.params)
         for r in eachindex(x)]
    s = zero(eltype(e))
    for r in 1:(length(x) - 1)
        s += (e[r] + e[r + 1]) * (x[r + 1] - x[r]) / 2
    end
    return s
end

@testset "Periodic vector wave" begin
    @testset "the parameters and the problem" for T in (Float64, Float32)
        @test PeriodicVectorWave.default_parameters() ==
              (c = 0.5, m = 0.5, β = 1.0, a = 0.5, k = 1)
        problem = PeriodicVectorWave.problem(T = T)
        @test problem isa LagrangianPDEProblem{T}
        @test components(problem) == 2
        @test xspan(problem) == (zero(T), 2 * T(π))
        @test problem.timespan == (zero(T), T(2))
        @test problem.timestep == T(0.05)
        @test problem.xstep == 2 * T(π) / 64
        @test all(value -> value isa T, problem.params)
        p = problem.params
        @test PeriodicVectorWave.frequency(p) isa T
        @test PeriodicVectorWave.frequency(p)≈sqrt(p.c^2 * p.k^2 + p.m^2 + p.β * p.a^2) rtol=8 *
                                                                                             eps(T)
    end

    # Distinct `c`, `m` and `a` tell `c²k² + m²` from `m²k² + c²` at `k = 2`.
    @testset "the rotating wave solves the field equation" for T in (Float64, Float32),
        k in (1, 2), β in (1.0, 0.3), (c, m, a) in ((0.5, 0.5, 0.5), (0.7, 0.3, 0.4))
        params = merge(PeriodicVectorWave.default_parameters(),
            (c = c, m = m, a = a, k = k, β = β))
        problem = PeriodicVectorWave.problem(T = T, params = params)
        p = problem.params
        ω = PeriodicVectorWave.frequency(p)
        a = p.a
        times = range(zero(T), T(2); length = 21)
        points = range(zero(T), 2 * T(π); length = 21)

        # every value has the element type `T`, and the exact functions are the closed forms
        for (t, x) in zip(times, reverse(points))
            for f in (PeriodicVectorWave.solution_u, PeriodicVectorWave.solution_v,
                PeriodicVectorWave.solution_w)
                value = f(t, x, p)
                @test value isa NTuple{2, T}
            end
            @test problem.solutions.u(t, x, p) ==
                  collect(PeriodicVectorWave.solution_u(t, x, p))
            @test problem.solutions.v(t, x, p) ==
                  collect(PeriodicVectorWave.solution_v(t, x, p))
            @test problem.solutions.w(t, x, p) ==
                  collect(PeriodicVectorWave.solution_w(t, x, p))
        end
        @test eltype(problem.ics.u) === T && eltype(problem.ics.v) === T &&
              eltype(problem.ics.w) === T
        @test vec(problem.ics.u) == problem.solutions.u(zero(T), collect(xgrid(problem)), p)

        # The side data at `0` and `2π` agree: the wave is `2π`-periodic for an integer `k`.
        for t in times
            data = problem.bcs_function(t, p)
            for name in (:u, :v, :w)
                left = getfield(data.left, name)
                right = getfield(data.right, name)
                @test eltype(left) === T && eltype(right) === T
                @test maximum(abs, left .- right) ≤ 8 * eps(T)
            end
        end

        # The angular momentum `J = ∫ (u₁v₂ − u₂v₁) dx = −2π a² ω` of the exact solution is the same
        # at each time.
        x = collect(xgrid(problem))
        n = length(x)
        charge = map(times) do t
            uu = problem.solutions.u(t, x, p)
            vv = problem.solutions.v(t, x, p)
            VectorWave.angular_momentum(
                uu[1:n], uu[(n + 1):end], vv[1:n], vv[(n + 1):end], x)
        end
        @test eltype(charge) === T
        J = -2 * T(π) * a^2 * ω
        @test maximum(abs, charge .- first(charge)) ≤ 16 * eps(T)
        @test first(charge)≈J rtol=16 * eps(T)

        # The residual `u_tt − c² u_xx + m² u + β|u|² u` of the exact solution, with central
        # differences of step `δ` in Float64: the truncation of a second difference is
        # `δ²/12 · |∂⁴u| ≤ δ² ω⁴ a`, and its rounding `4 eps a / δ²`.
        if T === Float64
            δ = 1.0e-3
            u(t, x) = collect(PeriodicVectorWave.solution_u(t, x, p))
            residual_bound = 10 * (δ^2 * ω^4 * a + eps(T) / δ^2)
            first_bound = 10 * (δ^2 * ω^3 * a + eps(T) / δ)
            for (t, x) in zip(times, reverse(points))
                u₀ = u(t, x)
                u_tt = (u(t + δ, x) - 2u₀ + u(t - δ, x)) / δ^2
                u_xx = (u(t, x + δ) - 2u₀ + u(t, x - δ)) / δ^2
                r = u_tt - p.c^2 * u_xx + p.m^2 * u₀ + p.β * sum(abs2, u₀) * u₀
                @test maximum(abs, r) / (ω^2 * a) < residual_bound
                v_fd = (u(t + δ, x) - u(t - δ, x)) / (2δ)
                w_fd = (u(t, x + δ) - u(t, x - δ)) / (2δ)
                @test maximum(abs, collect(PeriodicVectorWave.solution_v(t, x, p)) - v_fd) <
                      first_bound
                @test maximum(abs, collect(PeriodicVectorWave.solution_w(t, x, p)) - w_fd) <
                      first_bound
            end

            # The Euler–Lagrange residual `∂L/∂u − ∂ₜ(∂L/∂v) − ∂ₓ(∂L/∂w)` of the problem's own
            # density along the exact solution, with central first differences of `∂L/∂v` and
            # `∂L/∂w`: the truncation is `δ²/6` times their third derivatives, `ω⁴ a` and
            # `c² k⁴ a`, and the rounding `eps` times their sizes `ω a` and `c² k a` over `δ`.
            ∂(t, x) = derivatives(problem.density,
                collect(PeriodicVectorWave.solution_u(t, x, p)),
                collect(PeriodicVectorWave.solution_v(t, x, p)),
                collect(PeriodicVectorWave.solution_w(t, x, p)), p)
            el_bound = 10 *
                       (δ^2 * (ω^4 + p.c^2 * k^4) * a + eps(T) * (ω + p.c^2 * k) * a / δ)
            for (t, x) in zip(times, reverse(points))
                ∂L = ∂(t, x)
                ∂ₜ∂L∂v = (collect(∂(t + δ, x).v) - collect(∂(t - δ, x).v)) / (2δ)
                ∂ₓ∂L∂w = (collect(∂(t, x + δ).w) - collect(∂(t, x - δ).w)) / (2δ)
                @test maximum(abs, collect(∂L.u) - ∂ₜ∂L∂v - ∂ₓ∂L∂w) < el_bound
            end
        end
    end

    @testset "the prototype data, the symmetry and the guards" for T in (Float64, Float32)
        prototype = PeriodicVectorWave.prototype_problem(T = T)
        @test prototype isa LagrangianPDEProblem{T}
        @test components(prototype) == 2
        @test prototype.solutions === nothing
        @test xspan(prototype) == (zero(T), 2 * T(π))
        @test all(value -> value isa T, prototype.params)
        x = collect(xgrid(prototype))
        (; u, v, w) = prototype.ics
        @test eltype(u) === T && eltype(v) === T && eltype(w) === T
        @test maximum(abs, u[:, 1] .- T(0.6) .* cos.(x)) ≤ 8 * eps(T)
        @test maximum(abs, u[:, 2] .- T(0.5) .* sin.(x)) ≤ 8 * eps(T)
        @test maximum(abs, v[:, 1] .- T(0.4) .* sin.(x)) ≤ 8 * eps(T)
        @test maximum(abs, v[:, 2] .- T(0.5) .* cos.(x)) ≤ 8 * eps(T)
        @test maximum(abs, w[:, 1] .+ T(0.6) .* sin.(x)) ≤ 8 * eps(T)
        @test maximum(abs, w[:, 2] .- T(0.5) .* cos.(x)) ≤ 8 * eps(T)

        rotating = PeriodicVectorWave.problem(T = T)
        @test MultisymplecticIntegrators.has_rotation_symmetry(rotating)
        @test MultisymplecticIntegrators.has_rotation_symmetry(prototype)

        energy = initial_energy(prototype)
        @test energy isa T
        @test isfinite(energy) && energy > 0
        @test initial_energy(rotating) isa T

        @test_throws r"^ArgumentError: PeriodicVectorWave.prototype_problem has periodic data" prototype.bcs_function(
            zero(T), prototype.params)

        negative = merge(PeriodicVectorWave.default_parameters(), (β = -10.0,))
        @test_throws r"^ArgumentError: PeriodicVectorWave needs c²k² \+ m² \+ βa² > 0" PeriodicVectorWave.frequency(
            map(T, negative))
        @test_throws r"^ArgumentError: PeriodicVectorWave needs c²k² \+ m² \+ βa² > 0" PeriodicVectorWave.problem(
            T = T, params = negative)
        # `β = −2` gives `c²k² + m² + βa² = 0.25 + 0.25 − 0.5 = 0` exactly, the edge of the guard.
        vanishing = merge(PeriodicVectorWave.default_parameters(), (β = -2.0,))
        @test_throws r"^ArgumentError: PeriodicVectorWave needs c²k² \+ m² \+ βa² > 0" PeriodicVectorWave.frequency(
            map(T, vanishing))

        fractional = merge(PeriodicVectorWave.default_parameters(), (k = 1.5,))
        @test_throws r"^ArgumentError: PeriodicVectorWave needs an integer wave number k" PeriodicVectorWave.problem(
            T = T, params = fractional)
        @test_throws r"^ArgumentError: PeriodicVectorWave needs an integer wave number k" PeriodicVectorWave.prototype_problem(
            T = T, params = fractional)
        for bad_k in (true, false)
            bool_k = merge(PeriodicVectorWave.default_parameters(), (k = bad_k,))
            @test_throws r"^ArgumentError: PeriodicVectorWave needs an integer wave number k" PeriodicVectorWave.problem(
                T = T, params = bool_k)
            @test_throws r"^ArgumentError: PeriodicVectorWave needs an integer wave number k" PeriodicVectorWave.prototype_problem(
                T = T, params = bool_k)
        end

        # `k = 0` and `a = 0` are allowed: a uniform rotation, and the zero solution.
        uniform = PeriodicVectorWave.problem(
            T = T, params = merge(PeriodicVectorWave.default_parameters(), (k = 0,)))
        @test PeriodicVectorWave.frequency(uniform.params)≈sqrt(T(0.25) + T(0.25)) rtol=8 *
                                                                                        eps(T)
        still = PeriodicVectorWave.problem(
            T = T, params = merge(PeriodicVectorWave.default_parameters(), (a = 0.0,)))
        @test all(iszero, still.ics.u)
        @test PeriodicVectorWave.frequency(still.params)≈sqrt(T(0.25) + T(0.25)) rtol=8 *
                                                                                      eps(T)

        # A `NaN` parameter is not guarded: it gives a NaN frequency and non-finite data.
        for name in (:c, :m, :β, :a)
            nan = merge(PeriodicVectorWave.default_parameters(), NamedTuple{(name,)}((NaN,)))
            @test isnan(PeriodicVectorWave.frequency(map(T, nan)))
            @test !all(isfinite, PeriodicVectorWave.problem(T = T, params = nan).ics.v)
            @test PeriodicVectorWave.prototype_problem(T = T, params = nan) isa
                  LagrangianPDEProblem{T}
        end
    end
end
