using LinearAlgebra
using Test

# `scripts/spectral_oracles.jl` is no part of the package, so it is tested through its file.
include(joinpath(@__DIR__, "..", "..", "scripts", "spectral_oracles.jl"))

@testset "Separable wide atoms" begin
    @testset "The oracles against closed forms" begin
        selfcheck_spectral_oracles()
    end

    @testset "The oracle in any dimension: $T" for T in (Float32, Float64)
        # A standing wave on four unequal sides with four unequal grids: each axis has its own part
        # of the frequency.
        sides = ((0.0, 1.0), (0.0, 1.5), (-1.0, 1.0), (0.5, 3.0))
        nodes = (4, 6, 8, 10)
        lengths = map(s -> s[2] - s[1], sides)
        grids = map((n, s, L) -> s[1] .+ (0:(n - 1)) .* (L / n), nodes, sides, lengths)
        wave = [T(prod(cospi.(2 .* (x .- first.(sides)) ./ lengths)))
                for x in Iterators.product(grids...)]
        ω = sqrt(0.3^2 * sum(L -> (2π / L)^2, lengths) + 0.5^2)
        solve(s; dt = 0.01) = yoshida4_periodic_nd(
            T(s) .* wave, zero(wave), sides, (0.0, 1.0), dt; c = 0.3, m = 0.5)
        # the time error of dt = 0.01 is at most 2e-7; at 1e30 the square of a Float32 overflows
        for scale in (1, 3e-8, 3e8, 1e30)
            ref = solve(scale)
            @test eltype(ref.u[end]) === eltype(ref.v[end]) === T
            @test ref.u[end] ≈ T(scale * cos(ω)) .* wave rtol = max(1e-6, 100eps(T))
            @test ref.v[end] ≈ T(-scale * ω * sin(ω)) .* wave rtol = max(1e-6, 100eps(T))
        end
        @test all(eltype(x) === T && x ≈ grid for (x, grid) in zip(solve(1).x, grids))
        if T === Float64
            e₁, e₂ = (norm(solve(1; dt).u[end] .- cos(ω) .* wave) for dt in (0.1, 0.05))
            @test 15 < e₁ / e₂ < 17
        end
    end

    @testset "The oracle against the one in two dimensions" begin
        u₀ = [exp(cospi(2x) + sinpi(y)) / 3 for x in (0:11) ./ 12, y in (0:15) ./ 8]
        v₀ = [cospi(2x) * sinpi(y) for x in (0:11) ./ 12, y in (0:15) ./ 8]
        sides = ((0.0, 1.0), (0.0, 2.0))
        # a start other than zero, and a last step that `save_every` does not reach
        time = (0.5, 1.0), 0.05
        a = yoshida4_periodic_2d(u₀, v₀, sides..., time...; c = 0.3, m = 0.5, β = 2.0)
        b = yoshida4_periodic_nd(
            u₀, v₀, sides, time...; c = 0.3, m = 0.5, β = 2.0, save_every = 4)
        @test b.t ≈ [0.5, 0.7, 0.9, 1.0]
        @test length(b.u) == length(b.v) == 4
        for (k, n) in enumerate((1, 5, 9, 11))
            @test b.u[k] ≈ a.u[n] rtol = 1e-13
            @test b.v[k] ≈ a.v[n] rtol = 1e-13
        end
        linear = yoshida4_periodic_nd(u₀, v₀, sides, time...; c = 0.3, m = 0.5)
        @test !isapprox(linear.u[end], a.u[end]; rtol = 0.01)
        # the data are not overwritten
        @test b.u[1] == u₀ && b.v[1] == v₀
    end

    @testset "The refusals of the oracle" begin
        u = ones(4, 4)
        run(u, v = u; t = (0, 1), dt = 0.5, kw...) = yoshida4_periodic_nd(
            u, v, ((0, 1), (0, 1)), t, dt; kw...)
        still = run(u; t = (2, 2))
        @test still.t == [2] && still.u == still.v == [u]

        @test_throws r"^DimensionMismatch: u0 and v0 must share size$" run(u, ones(4, 6))
        finite = r"^ArgumentError: u0 and v0 must be finite$"
        times = r"^ArgumentError: timespan .* must be finite, and dt positive$"
        whole = r"^ArgumentError: timespan .* is not a whole number of steps dt = "
        for bad in (NaN, Inf, -Inf)
            w = copy(u)
            w[2, 3] = bad
            @test_throws finite run(w, u)
            @test_throws finite run(u, w)
            @test_throws times run(u; dt = bad)
            @test_throws times run(u; t = (0, bad))
            @test_throws times run(u; t = (bad, 0))
        end
        for bad in (0, -0.5)
            @test_throws times run(u; dt = bad)
        end
        @test_throws whole run(u; dt = 0.3)
        @test_throws whole run(u; t = (1, 0))
        # spans that a tolerance in absolute numbers takes for no step
        @test_throws whole run(u; t = (0, 1e-13))
        @test_throws whole run(u; t = (1e-13, 0))
        @test_throws r"^ArgumentError: save_every must be ≥ 1$" run(u; save_every = 0)
        for n in (0, 5)
            @test_throws Regex("^ArgumentError: .* needs even N ≥ 4, got $n\$") run(ones(4, n))
        end
        kind = r"^ArgumentError: u0 must be an array of a concrete float type with d ≥ 1 axes$"
        @test_throws kind yoshida4_periodic_nd(fill(1.0), fill(1.0), (), (0, 1), 0.5)
        @test_throws kind run(AbstractFloat[1.0 1.0; 1.0 1.0])
        @test_throws MethodError run(ones(Int, 4, 4))
    end
end
