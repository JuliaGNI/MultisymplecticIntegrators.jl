using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: I, opnorm
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet, Free, Periodic
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, history, reset!,
                                 solutionstep

include("../helpers/testsetup.jl")
include("../helpers/fixed_boundary_setup.jl")

@testset "the fixed-boundary ansatz's Gauss rule" begin
    # The rule of the slab's own quadrature, at the two counts the family uses and at three element
    # types: its nodes are the rule's own, sorted on `[0, 1]`, and it integrates `xᵏ` exactly for
    # every `k` below `2n`. `BigFloat` is the leg that shows the Newton iteration's own
    # convergence — a step that is only slowed still reaches the same root at `Float64` in
    # `100` iterations, and does not at a 256-bit mantissa.
    for T in (Float32, Float64, BigFloat), n in (4, 6)

        nodes, weights = M.gauss_legendre(n, T)
        @test eltype(nodes) === T
        @test eltype(weights) === T
        @test length(nodes) == n && length(weights) == n
        @test issorted(nodes)
        @test all(zero(T) .< nodes .< one(T))
        @test all(>(zero(T)), weights)
        for k in 0:(2n - 1)
            @test abs(sum(weights .* nodes .^ k) - one(T) / (k + 1)) ≤ 8 * eps(T)
        end
    end
end

@testset "B2 element type and inference" begin
    # the element type of the network is that of its span, promoted as `SpatialELMAnsatz` does
    for (span, T) in (((0.0f0, 1.0f0), Float32), ((0.0, 1.0), Float64), ((0, 1), Float64),
        ((0.0f0, 1), Float32))
        a = FixedBoundaryNetwork(xspan = span)
        @test a isa FixedBoundaryNetwork{T}
        for field in (a.nodes, a.weights, a.Φ, a.Φx, a.tnode, a.tweight, a.η0, a.τc0)
            @test eltype(field) === T
        end
        @test a.mu_anchor isa T
    end
    alloc_barrier(f::F, args::A) where {F, A} = (f(args...); @allocated f(args...))
    for T in (Float32, Float64)
        problem = fb_problem(:wave, T; steps = 2)
        a = fb_network(problem)
        result = integrate(problem, SpaceTimeGalerkin(a, FixedBoundary()))
        @test result.solution.retcode == ReturnCode.Success
        @test eltype(result.solution.u[end]) === T
        @test eltype(result.stats.residuals) === T
        @test eltype(result.stats.bounds) === T
        @test eltype(result.traces[end].u) === T
        slab = fb_slab(problem, a)
        @test slab.c.coupling.mu isa T
        M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
        x = copy(slab.c.x)
        b = similar(x)
        params = parameters(problem)
        @test (@inferred M.residual!(b, x, nothing, params, slab.int)) === nothing
        @test eltype(b) === T
        @test all(isfinite, b)
        if Base.JLOptions().check_bounds != 1
            @test alloc_barrier(collect, (T[one(T)],)) > 0
            @test alloc_barrier(M.residual!, (b, x, nothing, params, slab.int)) == 0
        end
    end
    # An accumulator that starts from a float literal sums a `Float32` slab in `Float64` and
    # rounds on its store into the typed residual, which the result type and `@inferred` above
    # cannot see; no statement of the network's sources assigns a float literal.
    sources = joinpath.(pkgdir(M), "src",
        ("ansatz/network.jl", "couplings/fixed_boundary.jl",
            "couplings/fixed_boundary_types.jl"))
    literal = r"^\s*[\w\[\], ]+ =\s*-?\d+\.\d*(e-?\d+)?(f0)?\s*$"
    @test isempty([line for file in sources
                   for line in eachline(file) if occursin(literal, line)])
    @test occursin(literal, "        r0 = 0.0")
    @test !occursin(literal, "        r0 = zero(ST)")
end

@testset "B2 argument guards" begin
    span = (0.0, 1.0)
    cases = (
        ((St = 0,), r"^ArgumentError: St must be ≥ 1, got 0"),
        ((St = -1,), r"^ArgumentError: St must be ≥ 1, got -1"),
        ((St = true,), r"^ArgumentError: St must be an integer, not a Bool, got true"),
        ((nfeatures = 0,), r"^ArgumentError: nfeatures must be ≥ 1, got 0"),
        ((xspan = (1.0, 1.0),), r"^ArgumentError: xspan must increase, got \(1\.0, 1\.0\)"),
        ((xspan = (0.0, Inf),), r"^ArgumentError: xspan must be finite, got \(0\.0, Inf\)"),
        ((mu_anchor = -1e-4,),
            r"^ArgumentError: mu_anchor must be finite and > 0 in Float64, got -0\.0001$"),
        ((mu_anchor = NaN,),
            r"^ArgumentError: mu_anchor must be finite and > 0 in Float64, got NaN$"),
        ((mu_anchor = Inf,),
            r"^ArgumentError: mu_anchor must be finite and > 0 in Float64, got Inf$"),
        ((activation = :sin,), r"^ArgumentError: activation must be one of .*, got :sin$"),
        ((activation = :fourier,),
            r"^ArgumentError: activation must be one of .*, got :fourier$"),
        ((x_boundary = Free(),),
            r"^ArgumentError: x_boundary must be Dirichlet\(\) or Periodic\(\), got Free\(\)"),
        ((xspan = (big(0.0), big(1.0)),),
            r"^ArgumentError: xspan must be of Float32 or Float64, got BigFloat in"),
        ((xspan = (Float16(0), Float16(1)),),
            r"^ArgumentError: xspan must be of Float32 or Float64, got Float16 in"))
    for (keywords, message) in cases
        @test_throws message FixedBoundaryNetwork(; xspan = span, keywords...)
    end
    # a zero anchor leaves the gauge of the hidden parameters free, and its steps do not converge
    # in `Float64`; it is refused in either type, as a signed zero and as a positive value that
    # rounds to zero in `T`
    for (T, refused) in ((Float64, (0, 0.0, -0.0, big"1e-400")),
        (Float32, (0, 0.0f0, -0.0f0, -0.0, 1e-50)))
        for μ in refused
            message = Regex("^ArgumentError: mu_anchor must be finite and > 0 in $T, got \\Q$(μ)\\E\$")
            @test_throws message FixedBoundaryNetwork(xspan = (zero(T), one(T)), mu_anchor = μ)
        end
        # the smallest anchor that is positive in `T` constructs
        @test FixedBoundaryNetwork(xspan = (zero(T), one(T)),
            mu_anchor = nextfloat(zero(T))).mu_anchor === nextfloat(zero(T))
    end
    # the last refused value of each type is positive and rounds to zero in it
    @test big"1e-400" > 0 && Float64(big"1e-400") === 0.0
    @test 1e-50 > 0 && Float32(1e-50) === 0.0f0
    @test FixedBoundaryNetwork(xspan = span, St = 1).St == 1
    # an initial datum that holds a NaN or an Inf is refused before the first solve
    for bad in (NaN, Inf)
        problem = WF.problem(
            params = (c = 0.5, A1 = bad, A2 = 0.0, B1 = 0.8, B2 = 0.0, l = 1.0),
            timespan = (0.0, 0.5), timestep = 0.25, xstep = 0.05)
        method = SpaceTimeGalerkin(fb_network(problem), FixedBoundary())
        @test_throws r"^ArgumentError: the initial data of a FixedBoundaryNetwork must be finite" integrate(
            problem, method)
    end
    # and so is boundary data that holds one at the initial time
    for T in (Float32, Float64), bad in (T(NaN), T(Inf))

        wave = fb_problem(:wave, T)
        bcs = (t, p) -> (b = wave.bcs_function(t, p);
            (left = (u = b.left.u .+ bad, v = b.left.v, w = b.left.w), right = b.right))
        problem = M.LagrangianPDEProblem(wave.density; D = wave.D,
            ics_function = wave.ics_function, bcs_function = bcs, solutions = wave.solutions,
            timespan = wave.timespan, timestep = wave.timestep, xspan = wave.xspan,
            xstep = wave.xstep, params = wave.params, forcing = wave.forcing)
        method = SpaceTimeGalerkin(fb_network(problem), FixedBoundary())
        @test_throws r"^ArgumentError: the boundary data of a FixedBoundaryNetwork must be finite" integrate(
            problem, method)
    end
    # a problem of another element type, span or component count
    problem = fb_problem(:wave, Float64)
    @test_throws r"^ArgumentError: the ansatz element type Float32 does not match the problem's Float64" GeometricIntegrator(
        problem, SpaceTimeGalerkin(FixedBoundaryNetwork(xspan = (0.0f0, 1.0f0)),
            FixedBoundary()))
    @test_throws r"^ArgumentError: the ansatz xspan \(0\.0, 2\.0\) does not match" GeometricIntegrator(
        problem, SpaceTimeGalerkin(FixedBoundaryNetwork(xspan = (0.0, 2.0)), FixedBoundary()))
    @test_throws r"^ArgumentError: the network has 2 component\(s\) where the problem has 1" GeometricIntegrator(
        problem, SpaceTimeGalerkin(FixedBoundaryNetwork(xspan = span, D = 2), FixedBoundary()))
end

@testset "B2 the spatial basis" begin
    for T in (Float32, Float64)
        for (span, boundary, nfeatures) in (((zero(T), one(T)), Dirichlet(), 8),
            ((zero(T), 2 * T(π)), Periodic(), 9))
            a = FixedBoundaryNetwork(xspan = span, x_boundary = boundary, nfeatures = nfeatures)
            elm = SpatialELMAnsatz(
                xspan = span, x_boundary = boundary, nfeatures = nfeatures,
                features = :silu)
            # the basis is the one `SpatialELMAnsatz` builds with the same keywords
            @test a.Φ == elm.Φ
            @test a.Φx == elm.Φx
            @test a.nodes == elm.nodes && a.weights == elm.qweights
            W = a.weights
            @test opnorm(a.Φ' * (W .* a.Φ) - I) ≤ length(a.nodes) * eps(T)
            ends = [T(span[1]), T(span[2])]
            F, Fx = M._feature_matrices(a.raw, a.x_boundary, 1, ends)
            ends_value = F * a.transform
            ends_slope = Fx * a.transform
            if boundary isa Dirichlet
                @test maximum(abs, ends_value) ≤ 10 * eps(T) * maximum(abs, a.Φ)
            else
                # the periodic features take the half-turn argument `y = 2s − 2(j − 1)/nfeatures` in
                # `cospi` and `sinpi`, `−r` at `s = 0` and `2 − r` at `s = 1`, so each feature
                # rounds on its own at the two ends, at the scale of its slope, and the transform
                # carries these roundings into the basis with cancellation; the scale of the second
                # derivative is the difference of the slopes at neighbouring nodes. Measured, in
                # `eps(T)` times the scales: values 3.8 (`Float64`) and 1.9 (`Float32`), slopes 0.55.
                L = span[2] - span[1]
                Φxx = diff(a.Φx; dims = 1) ./ diff(a.nodes)
                @test maximum(abs, ends_value[1, :] - ends_value[2, :]) ≤
                      10 * eps(T) * (maximum(abs, a.Φ) + L * maximum(abs, a.Φx))
                @test maximum(abs, ends_slope[1, :] - ends_slope[2, :]) ≤
                      10 * eps(T) * (maximum(abs, a.Φx) + L * maximum(abs, Φxx))
            end
        end
        # the lift equals the side data at both ends, at the top of the first slab
        problem = fb_problem(:sine_gordon, T)
        a = fb_network(problem; mu_anchor = 1e-3)
        slab = fb_slab(problem, a)
        ends = [M.xspan(problem)...]
        u, v, w = (zeros(T, 1, 2, 1) for _ in 1:3)
        M.transform_field!(u, v, w, slab.c.coupling, slab.c.ansatz, (one(T),), ends,
            T(timestep(problem)), problem)
        bc = problem.bcs_function(T(timestep(problem)), parameters(problem))
        data = (bc.left.u[1], bc.right.u[1])
        @test maximum(abs, u[1, :, 1] .- data) ≤ 10 * eps(T) * maximum(abs, data)
    end
end

@testset "B2 the seeds" begin
    for T in (Float32, Float64), St in 1:6

        a = FixedBoundaryNetwork(xspan = (zero(T), one(T)), St = St)
        for k in 1:St
            # each seed is the formula rounded once to `T`
            @test isapprox(a.η0[k], 1.2 + 0.7 * (k - 1); rtol = eps(T))
            @test isapprox(a.τc0[k], 0.22 + 0.56 * (k - 1) / St; rtol = eps(T))
        end
    end
    for T in (Float32, Float64)
        a = FixedBoundaryNetwork(xspan = (zero(T), one(T)), St = 2)
        @test a.η0 ≈ T[1.2, 1.9] atol = eps(T)
        @test a.τc0 ≈ T[0.22, 0.5] atol = eps(T)
        @test minimum(abs(a.τc0[k] + a.τc0[l] - 1) for k in 1:2 for l in (k + 1):2) ≥ 0.25
    end
end

@testset "side_derivative allocations and edge cases" begin
    alloc_barrier(f::F, args::A) where {F, A} = (f(args...); @allocated f(args...))
    for T in (Float64, Float32)
        # side_derivative accuracy, element type, hostile inputs, and zero heap allocation
        sin2(τ) = sin(T(2) * τ)
        exp3(τ) = exp(T(-3) * τ)
        zero_fn(τ) = zero(T)
        for t in (zero(T), -zero(T), T(0.3), T(3e-8), T(3e8))
            ds = M.side_derivative(sin2, t)
            @test typeof(ds) === T
            # the dual's partial is the product `2 cos(2t)` the reference computes, up to its
            # rounding; worst measured 0 eps(T) relative, Float32 and Float64
            @test isapprox(ds, T(2) * cos(T(2) * t); rtol = 8 * eps(T))
            dz = M.side_derivative(zero_fn, t)
            @test typeof(dz) === T
            @test iszero(dz)
        end
        # the derivative 128 eps(T) late, 175 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(sin2, T(0.3) + 128 * eps(T)),
            T(2) * cos(T(2) * T(0.3)); rtol = 8 * eps(T))
        de = M.side_derivative(exp3, T(0.4))
        @test typeof(de) === T
        # the dual's partial is the product `-3 exp(-3t)` the reference computes, up to its
        # rounding; worst measured 0 eps(T) relative, Float32 and Float64
        @test isapprox(de, T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        # the derivative 64 eps(T) late, 191 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(exp3, T(0.4) + 64 * eps(T)),
            T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        @test isnan(M.side_derivative(sin2, T(NaN)))
        if Base.JLOptions().check_bounds != 1
            @test alloc_barrier(collect, (T[one(T)],)) > 0
            @test alloc_barrier(M.side_derivative, (sin2, T(0.3))) == 0
            @test alloc_barrier(M.side_derivative, (zero_fn, T(0.3))) == 0
        end
    end
end
