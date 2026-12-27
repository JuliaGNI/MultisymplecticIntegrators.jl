using GeometricBase
using GeometricEquations
using GeometricSolutions: GeometricSolution, timesteps
using MultisymplecticIntegrators
using Test

include("../helpers/testsetup.jl")

@testset "Lagrangian problem" begin
    @testset "the step count of a problem" begin
        # The step count is the one a `GeometricSolution` of the problem holds, and not a rounded
        # division: at `(0.0, 0.38)` with `0.076` the division rounds up to 6 where the solution
        # takes 5.
        for (T, span, h) in ((Float64, (0.0, 0.38), 0.076), (Float64, (0.0, 1.0), 0.1),
            (Float64, (0.0, 3.0), 0.3), (Float64, (0.0, 0.15), 0.05),
            (Float32, (0.0f0, 0.38f0), 0.076f0))
            problem = Wave.problem(T = T, timespan = span, timestep = h, xstep = T(0.25))
            @test ntime(problem) == ntime(GeometricSolution(problem))
        end
        @test ntime(Wave.problem(timespan = (0.0, 0.38), timestep = 0.076, xstep = 0.25)) ==
              5
    end

    @testset "a span of whole steps keeps every step" for T in (Float64, Float32)
        # `m · k` steps of `h = λ/k` fill the span `(t₀, t₀ + m · λ)`, however the quotient of span
        # and step rounds. The float range `t₀:h:t₁` drops the last step where the quotient rounds
        # just below `m · k`: at `λ/21` and `5λ` it is `104.99999999999999`. `λ` is the wavelength of
        # 100 GHz in centimetres, `2π / k0` from the wavenumber `k0`: at `c / f` the quotient is
        # `105.0`.
        k0 = 2π * 100e9 / 2.99792458e10
        λ = T(2π / k0)
        wrong = []
        for t₀ in (zero(T), T(0.7)), k in 1:40, m in 1:5
            h, t₁ = λ / k, t₀ + m * λ
            problem = Wave.problem(T = T, timespan = (t₀, t₁), timestep = h, xstep = T(0.25))
            grid = timesteps(GeometricSolution(problem))
            ok = ntime(problem) == m * k && ntime(grid) == m * k &&
                 isapprox(grid[end], t₁; rtol = 8 * eps(T)) &&
                 all(n -> isapprox(grid[n], t₀ + n * h; rtol = 8 * eps(T)), 0:(m * k))
            ok || push!(wrong, (; t₀, k, m, steps = ntime(problem), grid = ntime(grid)))
        end
        @test isempty(wrong)
    end

    @testset "a span from a negative start keeps every step" for T in (Float64, Float32)
        # The end `t₀ + k·h` of `k` steps of `h = (t₁ - t₀)/k` carries a rounding error of the
        # spacing of floats near `|t₀|`, not near `t₁`. A tolerance of `8 eps(t₁)` drops a step at
        # `k = 13` of `(-3.1, 0.2)` in Float64 and at `k = 53` of `(-1000, 1)` in Float32.
        wrong = []
        spans = ((T(-1000), T(1)), (T(-3.1), T(0.2)))
        for ((t₀, t₁), k) in Iterators.product(spans, 1:200)
            h = (t₁ - t₀) / k
            problem = Wave.problem(T = T, timespan = (t₀, t₁), timestep = h, xstep = T(0.25))
            grid = timesteps(GeometricSolution(problem))
            ok = ntime(problem) == k && ntime(grid) == k &&
                 abs(grid[end] - t₁) ≤ 8 * eps(T) * max(abs(t₀), abs(t₁))
            ok || push!(wrong, (; t₀, t₁, k, steps = ntime(problem), grid = ntime(grid)))
        end
        @test isempty(wrong)
    end

    @testset "a span that whole steps do not fill ends before t₁" for T in (Float64, Float32)
        # `0.8 / 0.3` is `2.67`: two steps fit, the third would end past `t₁`, and the nearest count
        # is three.
        problem = Wave.problem(T = T, timespan = (T(0), T(0.8)), timestep = T(0.3),
            xstep = T(0.25))
        grid = timesteps(GeometricSolution(problem))
        @test ntime(problem) == ntime(grid) == 2
        @test grid[end] ≈ T(0.6) rtol = 8 * eps(T)
        # a span `1e-4` short of ten steps holds nine
        problem = Wave.problem(T = T, timespan = (T(0), T(1 - 1e-4)), timestep = T(0.1),
            xstep = T(0.25))
        @test ntime(problem) == ntime(GeometricSolution(problem)) == 9
    end

    @testset "the exact solution is a vector at both call shapes" for T in (Float64, Float32)
        # The wrapper returns a `Vector` at a scalar point and at a grid for every problem, so its
        # return type is no union of a scalar and a vector (`Base.return_types`, because `D` is a
        # runtime value).
        for problem in (Wave.problem(T = T), SineGordon.problem(T = T),
            VectorWave.problem(T = T), LinearTransport.problem(T = T))
            @test problem.solutions !== nothing
            @test Base.return_types(problem.solutions.u,
                Tuple{T, T, typeof(problem.params)}) == Any[Vector{T}]
            scalar = problem.solutions.u(T(0.1), T(0.3), problem.params)
            @test scalar isa Vector{T}
            @test length(scalar) == components(problem)
            grid = problem.solutions.u(T(0.1), collect(xgrid(problem)), problem.params)
            @test length(grid) == components(problem) * length(xgrid(problem))
        end
    end

    @testset "the spans have the element type" begin
        for T in (Float32, Float64)
            problem = Wave.problem(T = T, timespan = (zero(T), T(1)), timestep = T(0.1),
                xstep = T(0.25))
            @test typeof(problem.timespan) === NTuple{2, T}
            @test typeof(problem.timestep) === T
            @test typeof(problem.xspan) === NTuple{2, T}
            @test typeof(problem.xstep) === T
            @test eltype(problem.ics.u) === T
            @test datatype(problem) === T
            @test timetype(problem) === T
        end
    end

    @testset "the wave functions see the problem's parameters" begin
        # The closed form is written here, and not read from the module: a test that calls the
        # routine under test twice compares nothing.
        params = (c = 0.9, A1 = 1.0, A2 = 0.0, B1 = 0.5, B2 = 0.0, l = 2.0)
        problem = Wave.problem(params = params, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = (0.0, 2.0), xstep = 0.5)
        x = xgrid(problem)
        ω = π * params.c / params.l
        phase = params.A1 * cos(0.0) + params.B1 * sin(π / 6)
        @test vec(problem.ics.u) ≈ [phase * sin(π * xi / params.l) for xi in x]
        @test vec(problem.ics.v) ≈
              [params.B1 * ω * cos(π / 6) * sin(π * xi / params.l) for xi in x]
        @test vec(problem.ics.w) ≈
              [phase * π / params.l * cos(π * xi / params.l) for xi in x]
        @test only(problem.solutions.u(0.3, 0.7, params)) ≈
              (params.A1 * cos(ω * 0.3) + params.B1 * sin(ω * 0.3 + π / 6)) *
              sin(π * 0.7 / params.l)
        @test parameters(problem) === params
    end

    @testset "the sine-Gordon functions see the problem's parameters" begin
        params = (c = 4.0, velocity = 0.1)
        problem = SineGordon.problem(
            params = params, timespan = (0.0, 2.0), timestep = 1.0,
            xstep = 0.25)
        γ = 1 / sqrt(1 - params.c * params.velocity^2)
        x = xgrid(problem)
        @test vec(problem.ics.u) ≈ [4 * atan(exp(γ * xi)) for xi in x]
        @test only(problem.solutions.u(0.5, 0.3, params)) ≈
              4 * atan(exp(γ * (0.3 - params.velocity * 0.5)))
        @test parameters(problem) === params
        @test_throws ArgumentError SineGordon.problem(params = (c = 4.0, velocity = 0.75))
    end

    @testset "the transport functions see the problem's parameters" begin
        params = (c = 0.5,)
        problem = LinearTransport.problem(params = params, timespan = (0.0, 2.0),
            timestep = 0.5, xstep = 0.25)
        x = xgrid(problem)
        @test vec(problem.ics.u[:, 1]) ≈ [0.5 * exp(-(xi + 2)^2) / sqrt(π) for xi in x]
        @test all(iszero, problem.ics.u[:, 2])
        @test problem.solutions.u(1.0, -0.25, params)[1] ≈
              0.5 * exp(-(−0.250 + 2 - params.c * 1.0)^2) / sqrt(π)
        @test iszero(problem.solutions.u(1.0, -0.25, params)[2])
        @test parameters(problem) === params
    end

    @testset "the closed forms take integer coordinates" begin
        # An integer time and point compute in `Float64`, and a `Float32` pair stays `Float32`.
        for M in (Wave, SineGordon, LinearTransport),
            f in (M.solution_u, M.solution_v, M.solution_w)

            @test f(1, 0) == f(1.0, 0.0)
            @test eltype(f(1.0f0, 0.0f0)) === Float32
        end
    end

    @testset "the boundary data of a slab" begin
        problem = Wave.problem(
            params = (c = 0.5, A1 = 0.8, A2 = 0.0, B1 = 0.4, B2 = 0.0,
                l = 1.0),
            timespan = (0.0, 1.0), timestep = 0.1, xstep = 0.25)
        data = problem.bcs_function(0.0, problem.params)
        @test keys(data) == (:left, :right)
        @test length(data.left.u) == 1
        @test data.left.u[1] == 0.0
        @test data.left.w[1] != data.right.w[1]
        later = problem.bcs_function(0.4, problem.params)
        @test later.left.w != data.left.w
    end

    @testset "the boundary data sees the problem's parameters" begin
        params = (c = 0.9, A1 = 1.0, A2 = 0.0, B1 = 0.5, B2 = 0.0, l = 2.0)
        problem = Wave.problem(params = params, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = (0.0, 2.0), xstep = 0.5)
        ω = π * params.c / params.l
        phase(t) = params.A1 * cos(ω * t) + params.B1 * sin(ω * t + π / 6)
        a, b = xspan(problem)
        for t in (0.3, 0.7)
            data = problem.bcs_function(t, params)
            @test data.left.u ≈ [phase(t) * sin(π * a / params.l)]
            @test data.right.u ≈ [phase(t) * sin(π * b / params.l)]
            @test data.left.w ≈ [phase(t) * π / params.l * cos(π * a / params.l)]
            @test data.right.w ≈ [phase(t) * π / params.l * cos(π * b / params.l)]
        end

        kink = (c = 4.0, velocity = 0.1)
        nonlinear = SineGordon.problem(
            params = kink, timespan = (0.0, 2.0), timestep = 1.0,
            xstep = 0.25)
        γ = 1 / sqrt(1 - kink.c * kink.velocity^2)
        ka, kb = xspan(nonlinear)
        for t in (0.3, 0.7)
            kink_data = nonlinear.bcs_function(t, kink)
            @test kink_data.left.u ≈ [4 * atan(exp(γ * (ka - kink.velocity * t)))]
            @test kink_data.right.u ≈ [4 * atan(exp(γ * (kb - kink.velocity * t)))]
        end

        vector = Wave.problem(
            D = 2, params = params, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = (0.0, 2.0), xstep = 0.5)
        vector_data = vector.bcs_function(0.3, params)
        @test length(vector_data.left.u) == 2
        @test length(vector_data.left.w) == 2
        for component in 1:2
            @test vector_data.left.u[component] ≈ phase(0.3) * sin(π * a / params.l)
            @test vector_data.right.u[component] ≈ phase(0.3) * sin(π * b / params.l)
            @test vector_data.left.w[component] ≈
                  phase(0.3) * π / params.l * cos(π * a / params.l)
        end
    end

    @testset "initial conditions merge the initial time" begin
        problem = Wave.problem(timespan = (1.0, 2.0), timestep = 0.5, xstep = 0.5)
        ics = initial_conditions(problem)
        @test keys(ics) == (:t, :u, :v, :w)
        @test ics.t == 1.0
        @test ics.u == problem.ics.u
    end

    @testset "the decided edges" begin
        density = Wave.density()
        ics = (x, p) -> (u = zeros(length(x)), v = zeros(length(x)), w = zeros(length(x)))
        # `ics` returns a length-`length(x)` vector, which no problem accepts: it refuses the
        # `D = 2` problem below at the initial data's size. `ics1` returns the matrices a
        # `D = 1` problem accepts, so that each `D = 1` refusal below reaches its own guard.
        ics1 = (x, p) -> (u = zeros(length(x), 1), v = zeros(length(x), 1),
            w = zeros(length(x), 1))
        bcs = (t, p) -> nothing
        @test_throws ArgumentError LagrangianPDEProblem(density; D = 2, ics_function = ics,
            bcs_function = bcs, timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0),
            xstep = 0.25)
        # A step larger than the span leaves a grid of one point, which the constructor refuses.
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0),
            xstep = 2.0)
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (Float16(0), Float16(1)), timestep = Float16(0.1),
            xspan = (Float16(0), Float16(1)), xstep = Float16(0.25))
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (1.0, 0.0), timestep = 0.1, xspan = (0.0, 1.0),
            xstep = 0.25)
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (0.0, 1.0), timestep = 0.1, xspan = (1.0, 0.0),
            xstep = 0.25)
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (0.0, 1.0), timestep = 0.0, xspan = (0.0, 1.0),
            xstep = 0.25)
        @test_throws ArgumentError LagrangianPDEProblem(density; ics_function = ics1,
            bcs_function = bcs, timespan = (0.0, Inf), timestep = 0.1, xspan = (0.0, 1.0),
            xstep = 0.25)

        # TransportDensity requires D = 2
        icsD(D) = (x, p) -> (u = zeros(length(x), D), v = zeros(length(x), D),
            w = zeros(length(x), D))
        @test_throws r"^ArgumentError: TransportDensity requires D = 2, got 1$" LagrangianPDEProblem(
            LinearTransport.density(); D = 1, ics_function = icsD(1), bcs_function = bcs,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (-0.5, 0.0), xstep = 0.25)
        @test_throws r"^ArgumentError: TransportDensity requires D = 2, got 3$" LagrangianPDEProblem(
            LinearTransport.density(); D = 3, ics_function = icsD(3), bcs_function = bcs,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (-0.5, 0.0), xstep = 0.25)
        @test components(LagrangianPDEProblem(
            LinearTransport.density(); D = 2, ics_function = icsD(2), bcs_function = bcs,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (-0.5, 0.0), xstep = 0.25)) == 2

        # A space-dependent :x parameter placeholder must be an AbstractFloat
        for bad_x in (0, true, 1 // 2)
            @test_throws r"^ArgumentError: params\.x must be an AbstractFloat placeholder" LagrangianPDEProblem(
                LinearLayer.density(); ics_function = ics1, bcs_function = bcs,
                timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25,
                params = merge(LinearLayer.default_parameters(), (x = bad_x,)))
        end
        @test LagrangianPDEProblem(
            LinearLayer.density(); ics_function = ics1, bcs_function = bcs,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25,
            params = merge(LinearLayer.default_parameters(), (x = 0.0,))) isa
              LagrangianPDEProblem{Float64}

        # A zero or a negative step is refused by its own guard, and a step so small that the span
        # holds more points than an `Int` counts is refused before the grid is built.
        @test_throws r"^ArgumentError: xstep must be positive" Wave.problem(xstep = 0.0)
        @test_throws r"^ArgumentError: xstep must be positive" Wave.problem(xstep = -0.25)
        @test_throws r"^ArgumentError: xstep .* leaves more grid points" Wave.problem(
            xstep = nextfloat(0.0))
        # The grid is a lazy range, so the bound is read at its two sides without a collect: a
        # count of `2^62` intervals is below `typemax(Int)`, and one of `2^63` is not.
        grid = MultisymplecticIntegrators._xgrid
        @test length(grid((0.0, 1.0), 2.0^-62)) == 2^62 + 1
        @test_throws r"^ArgumentError: xstep .* leaves more grid points" grid(
            (0.0, 1.0), 2.0^-63)
        @test_throws r"^ArgumentError: xstep .* leaves more grid points" grid(
            (0.0f0, 1.0f0), nextfloat(0.0f0))
        # a count below `typemax(Int)` that rounds to it is refused as well, since `n` would wrap
        @test_throws r"^ArgumentError: xstep .* leaves more grid points" grid(
            (big(0.0), big(1.0)), 1 / (big(typemax(Int)) - big(0.25)))

        # The grid ends on the span's end exactly, also where that end is zero.
        ending_at_zero = LinearTransport.problem(T = Float32, xspan = (-0.3f0, 0.0f0),
            xstep = 0.3f0 / 15)
        @test length(xgrid(ending_at_zero)) == 16
        @test last(xgrid(ending_at_zero)) == 0.0f0

        # The grid holds `n = round(Int, Δx / xstep) + 1` points and ends on the span's end, so a
        # step that divides the span builds on a long span too.
        spanning = LinearTransport.problem(T = Float32, xspan = (-1000.0f0, 0.0f0),
            xstep = 0.3f0)
        @test length(xgrid(spanning)) == 3334
        @test last(xgrid(spanning)) == 0.0f0
        @test length(xgrid(LinearTransport.problem(T = Float32, xspan = (-1000.0f0, 0.0f0),
            xstep = 0.25f0))) == 4001
    end

    @testset "the forcing keyword" begin
        density = Wave.density()
        icsD(D) = (x, p) -> (u = zeros(length(x), D), v = zeros(length(x), D),
            w = zeros(length(x), D))
        bcs = (t, p) -> nothing
        build(D, forcing; timespan = (0.0, 1.0), xspan = (0.0, 1.0)) = LagrangianPDEProblem(
            density; D = D, ics_function = icsD(D), bcs_function = bcs, timespan = timespan,
            timestep = 0.1, xspan = xspan, xstep = 0.25, forcing = forcing)

        # The default is no forcing, on the constructor and on the example problems.
        unforced = LagrangianPDEProblem(
            density; ics_function = icsD(1), bcs_function = bcs,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.25)
        @test unforced.forcing === nothing
        @test Wave.problem().forcing === nothing
        @test VectorWave.problem().forcing === nothing

        # A real number serves every component, and a collection of real numbers gives one value
        # per component.
        accepted = [
            (1, 2.0),
            (1, [2.0]),
            (2, 2.0),
            (2, [2.0, -1.0]),
            (2, (2.0, -1.0)),
            (2, (a = 2.0, b = -1.0)),
            (2, reshape([2.0, -1.0], 2, 1)),
            (3, 1),
            (3, [1.0, 2.0, 3.0])
        ]
        for (D, value) in accepted
            f = (t, x, p) -> value
            problem = build(D, f)
            @test problem.forcing === f
            @test typeof(problem).parameters[end] === typeof(f)
            at = MultisymplecticIntegrators.forcing_value(problem, 0.5, 0.25)
            components = [MultisymplecticIntegrators.forcing_component(problem, at, d)
                          for d in 1:D]
            @test components == (value isa Number ? fill(value, D) : vec(collect(value)))
        end

        # The forcing is read with the problem's own parameters, and its values are converted to
        # the problem's element type.
        scaled = (t, x, p) -> [p.c * t, -p.c * x]
        for T in (Float64, Float32)
            problem = LagrangianPDEProblem(density; D = 2, ics_function = icsD(2),
                bcs_function = bcs, timespan = (zero(T), one(T)), timestep = T(0.1),
                xspan = (zero(T), one(T)), xstep = T(0.25), params = (c = 3.0,),
                forcing = scaled)
            value = MultisymplecticIntegrators.forcing_value(problem, 0.5, 0.25)
            @test value == [1.5, -0.75]
            components = [MultisymplecticIntegrators.forcing_component(problem, value, d)
                          for d in 1:2]
            @test components == T[1.5, -0.75]
            @test eltype(components) === T
        end

        # A collection of real numbers of any other length names the length and `D`; any other
        # value names its type, whatever its length.
        refused = [
            (1, [1.0, 2.0]),
            (2, [1.0]),
            (2, [1.0, 2.0, 3.0]),
            (3, (1.0, 2.0)),
            (2, Float64[]),
            (2, (a = 1.0, b = 2.0, c = 3.0)),
            (2, reshape([1.0, 2.0, 3.0], 3, 1))
        ]
        for (D, value) in refused
            @test_throws Regex("^ArgumentError: the forcing returns $(length(value)) values " *
                               "at \\(t, x\\) = .*; D = $D needs a real number or $D values") build(
                D, (t, x, p) -> value)
        end
        @test_throws r"^ArgumentError: the forcing returns a value of type Nothing at" build(
            1, (t, x, p) -> nothing)
        # A complex number is no real number.
        @test_throws r"^ArgumentError: the forcing returns a value of type ComplexF64 at \(t, x\) = \(0\.0, 0\.0\); D = 1 needs a real number or 1 values$" build(
            1, (t, x, p) -> 1.0im)
        # A value of length `D` is refused where its entries are no real numbers, or where its
        # components cannot be read by index.
        nonnumeric = ["ab", ['a', 'b'], Any[1.0, nothing], Set([1.0, 2.0]),
            Dict(:a => 1.0, :b => 2.0), (i for i in 1.0:2.0), [1 + 0im, 2 + 0im],
            (2.0, 1.0im)]
        literal(s) = replace(s, r"[\\^$.|?*+()\[\]{}]" => s"\\\0")
        for value in nonnumeric
            @test length(value) == 2
            @test_throws Regex("^ArgumentError: the forcing returns a value of type " *
                               literal(string(typeof(value))) *
                               " at \\(t, x\\) = \\(0\\.0, 0\\.0\\); D = 2 needs a real number or " *
                               "2 values\$") build(2, (t, x, p) -> value)
        end
        # The entries are read before the length, so a value of the wrong length whose entries are
        # no real numbers names its type, not its length.
        for value in (1.0im, "abc", [1.0im, 2.0im, 3.0im])
            @test length(value) != 2
            @test_throws Regex("^ArgumentError: the forcing returns a value of type " *
                               literal(string(typeof(value))) *
                               " at \\(t, x\\) = \\(0\\.0, 0\\.0\\); D = 2 needs a real number or " *
                               "2 values\$") build(2, (t, x, p) -> value)
        end

        # The check reads the forcing once, at the start of the time span and of the space span.
        spans = (timespan = (0.5, 1.0), xspan = (0.25, 2.0))
        calls = Tuple{Float64, Float64}[]
        recording = (t, x, p) -> (push!(calls, (t, x)); 1.0)
        build(1, recording; spans...)
        @test calls == [(0.5, 0.25)]
        corner = (t, x, p) -> (t == 0.5 && x == 0.25) ? [1.0, 2.0, 3.0] : 1.0
        @test_throws r"^ArgumentError: the forcing returns 3 values at \(t, x\) = \(0\.5, 0\.25\); D = 2 needs a real number or 2 values$" build(
            2, corner; spans...)
        elsewhere = (t, x, p) -> (t == 0.5 && x == 0.25) ? 1.0 : [1.0, 2.0, 3.0]
        @test build(2, elsewhere; spans...).forcing === elsewhere
    end

    @testset "the grid of a mesh" for T in (Float64, Float32)
        # `n = round(Int, Δx / xstep) + 1`: the last mesh divides the span 27 times but for a
        # rounding error, so it holds 28 points, where a floor holds 27.
        for (span, step, n) in (((zero(T), one(T)), T(0.3), 4), ((zero(T), T(3)), T(1), 4),
            ((T(0.1), T(0.7)), T(0.6) / 27, 28))
            problem = Wave.problem(T = T, timespan = (zero(T), T(1)), timestep = T(0.5),
                xspan = span, xstep = step)
            grid = xgrid(problem)
            @test length(grid) == n
            @test grid isa AbstractRange
            @test abs(last(grid) - span[2]) ≤ 16 * eps(T)
            @test first(grid) == span[1]
        end
    end

    @testset "a run that starts at a non-zero time" begin
        problem = Wave.problem(timespan = (1.0, 1.4), timestep = 0.1, xstep = 0.5)
        params = Wave.default_parameters()
        ω = π * params.c / params.l
        phase = params.A1 * cos(ω) + params.B1 * sin(ω + π / 6)
        @test ntime(problem) == 4
        @test vec(problem.ics.u) ≈ [phase * sin(π * xi / params.l) for xi in xgrid(problem)]
    end

    @testset "a Float32 $(nameof(family)) problem evaluates its energy in Float32" for family in (
        Wave, SineGordon)
        T = Float32
        problem = family.problem(
            T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = T(0.25))
        @test all(value -> typeof(value) === T, problem.params)
        ansatz = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 4), xspan = (zero(T), one(T)), n = 3)
        weights = MultisymplecticIntegrators.space_quadrature_weights(ansatz)
        entries = problem.D * length(weights)
        trace = (u = fill(T(0.3), entries), v = fill(T(0.7), entries),
            w = fill(T(-0.2), entries))
        energy = @inferred MultisymplecticIntegrators.step_energy(
            problem.density, problem.params, weights, trace, 1, Val(problem.D))
        @test energy isa T
        @test energy != zero(T)
    end

    @testset "field_exact evaluates once per spatial point" for T in (Float64, Float32)
        calls = Ref(0)
        f_vec(t, x, p) = begin
            calls[] += 1
            (sin(x + t), cos(x - t))
        end
        g_vec = field_exact(f_vec, 2)
        pts = collect(range(zero(T), one(T); length = 7))
        calls[] = 0
        out = g_vec(T(0.25), pts, NamedTuple())
        @test calls[] == length(pts)
        @test out isa Vector{T}
        @test length(out) == 2 * length(pts)
        @test out[1:7] ≈ sin.(pts .+ T(0.25)) rtol = 8 * eps(T)
        @test out[8:14] ≈ cos.(pts .- T(0.25)) rtol = 8 * eps(T)
        # Scalar point evaluates f once (not D times)
        calls[] = 0
        out_s = g_vec(T(0.25), T(0.4), NamedTuple())
        @test calls[] == 1
        @test out_s isa Vector{T}
        @test out_s ≈ T[sin(T(0.65)), cos(T(0.15))] rtol = 8 * eps(T)
        # Scalar-returning closed form broadcasts across D components with one call per point
        f_sca(t, x, p) = (calls[] += 1; sin(x + t))
        g_sca = field_exact(f_sca, 3)
        calls[] = 0
        out_b = g_sca(T(0.25), pts, NamedTuple())
        @test calls[] == length(pts)
        @test out_b isa Vector{T}
        @test out_b[1:7] == out_b[8:14] == out_b[15:21]
        # Empty vector calls f zero times
        calls[] = 0
        out_e = g_vec(T(0.25), T[], NamedTuple())
        @test calls[] == 0
        @test isempty(out_e)
    end
end
