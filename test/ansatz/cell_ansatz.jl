using Base.CoreLogging: NullLogger, with_logger
using GeometricIntegratorsBase: GeometricIntegrator
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet, Periodic
using Test

include("../helpers/cell_problems.jl")

const M = MultisymplecticIntegrators

build(problem, method) = GeometricIntegrator(problem, method)

@testset "The arguments of the ansatz" begin
    cells(; keywords...) = CellAnsatz(;
        degree = 4, ncells = 40, xspan = (0.0, 1.0), keywords...)
    polynomials, pair = cells(), cells(; features = TANH_PAIR)
    @test polynomials.features === nothing && polynomials.x_boundary isa Periodic
    @test M.x_boundary(polynomials) isa Periodic
    @test (degree(pair), ncells(pair), xspan(pair)) == (4, 40, (0.0, 1.0))
    # 15 polynomials and the pair, with the multipliers of a cell
    @test total_free_coefficients(SpaceTimeGalerkin(pair, FaceMultipliers(3, 3)),
        sine_problem(; h = 0.004, tend = 0.004)) == 23 * 40
    @test length(space_quadrature_nodes(polynomials)) == 12 * 40
    @test length(space_quadrature_nodes(pair)) == 20 * 40
    @test length(space_quadrature_nodes(cells(; n = 5))) == 5 * 40
    @test sum(space_quadrature_weights(pair)) ≈ 1
    @test occursin("degree 4", repr(pair)) && occursin("40 cells", repr(pair))
    for (span, T) in ((0, 1) => Float64, (0, 1.0f0) => Float32, (0.0f0, 1.0f0) => Float32,
        (0.0, 1.0f0) => Float64, (big"0.0", 1) => BigFloat, (0 // 1, 1 // 2) => Float64)
        a = CellAnsatz(; degree = 2, ncells = Int32(3), xspan = span)
        @test eltype(space_quadrature_nodes(a)) === T
        @test xspan(a) isa Tuple{T, T}
    end
    for degree in (1, 0, -1, true, 4.0, nothing)
        @test_throws r"^ArgumentError: degree must be an integer of at least 2" cells(;
            degree)
    end
    for ncells in (0, -3, true, 2.0)
        @test_throws r"^ArgumentError: ncells must be an integer of at least 1" cells(;
            ncells)
    end
    for n in (4, 0, true, 12.0)
        @test_throws r"^ArgumentError: n must be an integer of at least 5" cells(; n)
    end
    # a count that is no `Int`, and the two sides of the limit of a count
    for value in (typemax(UInt64), big(10)^30), name in (:degree, :ncells, :n)

        @test_throws Regex("^ArgumentError: $name must be .* at most 2147483647, got") cells(;
            name => value)
    end
    @test M._cell_count(2147483647, 1, "n") === 2147483647
    for value in (2147483648, typemax(Int))
        @test_throws r"^ArgumentError: n must be .* at most 2147483647, got" M._cell_count(
            value, 1, "n")
    end
    for xspan in ((1.0, 0.0), (0.0, 0.0), (0.0, Inf), (NaN, 1.0), (-1e308, 1.7e308))
        @test_throws r"^ArgumentError: xspan must be a finite interval" cells(; xspan)
    end
    for xspan in ((false, true), (0.0, 1.0, 2.0), (0.0,))
        @test_throws r"^ArgumentError: xspan must hold two real numbers" cells(; xspan)
    end
    @test_throws r"^ArgumentError: CellAnsatz takes x_boundary = Periodic\(\)" cells(;
        x_boundary = Dirichlet())
    @test_throws r"^ArgumentError: features must be nothing or a CharacteristicPair" cells(;
        features = tanh)
    for w in (Inf, NaN, true)
        @test_throws r"^ArgumentError: the weight of a CharacteristicPair" CharacteristicPair(
            tanh, w)
    end
end

@testset "The features that a cell refuses" begin
    wave(T, h) = sine_problem(T; h, tend = h)
    cells(σ, w) = cell_method((4, 3, 3, CharacteristicPair(σ, w)), Float64, 4)
    none = r"^ArgumentError: the features of the CellAnsatz add no function"
    # in the polynomials: a power, a constant, and tanh up to the round-off of the basis
    for (σ, w) in ((z -> z^3, 1), (tanh, 0), (tanh, 1e-4))
        @test_throws none build(wave(Float64, 0.01), cells(σ, w))
    end
    @test_throws r"^ArgumentError: the features of the CellAnsatz are not finite" build(
        wave(Float64, 0.01), cells(z -> 1 / (z - z), 1))
    for w in (0.05, -2)
        @test build(wave(Float64, 0.01), cells(tanh, w)) isa GeometricIntegrator
    end
    # the two features coincide as the step ratio goes to zero
    @test_throws none build(wave(Float64, 1e-11), cells(tanh, 2))
    for T in (Float64, Float32)
        @test converged_run(wave(T, 1e-6), cell_method(CELLS.P4f, T, 4)) isa NamedTuple
    end
end

@testset "A density that is refused" begin
    P4, P4f = cell_method(CELLS.P4, Float64, 4), cell_method(CELLS.P4f, Float64, 4)
    problem(density, params) = cell_problem(
        Float64, x -> sinpi(2x), x -> 0, x -> 2π * cospi(2x);
        density, params, h = 0.01)
    none(u, p...) = zero(u)
    # λ(x) (½v² − ½c²(x) w²) − V(x, u), where a parameter named x is the coordinate
    function with_x(λ, c², dV = (x, a, u) -> 0u)
        return LagrangianDensity(
            (u, v, w, x, a) -> λ(x, a) * (v^2 - c²(x, a) * w^2) / 2 - dV(x, a, u) * u / 2,
            (u, v, w, x, a) -> -dV(x, a, u), (u, v, w, x, a) -> λ(x, a) * v,
            (u, v, w, x, a) -> -λ(x, a) * c²(x, a) * w, (:x, :a), (x = 0.0, a = 0.1))
    end
    one_(x, a) = 1.0
    bump(x, a) = 1 + a * sinpi(2x)
    @test_throws r"^ArgumentError: CellAnsatz integrates .* constant λ;" build(
        problem(with_x(bump, one_), (x = 0.0, a = 0.1)), P4f)
    # the last one is constant at the centres of the output grid of 20 boxes
    for (c², a) in ((bump, 0.1), (bump, 1e-9), ((x, a) -> 1 + sinpi(20x)^2, 0.1))
        @test_throws r"^ArgumentError: CellAnsatz integrates .* constant λc²;" build(
            problem(with_x(one_, c²), (x = 0.0, a)), P4f)
    end
    @test build(problem(with_x(bump, one_), (x = 0.0, a = 0.0)), P4f) isa
          GeometricIntegrator
    @test build(
        problem(with_x(one_, one_, (x, a, u) -> bump(x, a) * u), (x = 0.0, a = 0.1)),
        P4f) isa GeometricIntegrator
    # the densities L(u, v, w) with the derivatives (du, dv, dw)
    plain(L, du, dv, dw) = problem(
        LagrangianDensity(L, du, dv, dw, (), NamedTuple()), NamedTuple())
    tiny = 1e-20
    for (words, L, du, dv, dw) in (
        (r"linear in v", (u, v, w) -> v^4 / 4 - w^2 / 2, none, (u, v, w) -> v^3,
        (u, v, w) -> -w),
        (r"linear in w", (u, v, w) -> v^2 / 2 - w^4 / 4, none, (u, v, w) -> v,
        (u, v, w) -> -w^3),
    # there is no floor under the tolerance
        (r"linear in w", (u, v, w) -> v^2 / 2 - tiny * w^4 / 4, none, (u, v, w) -> v,
        (u, v, w) -> -tiny * w^3),
        (r"linear in v", (u, v, w) -> tiny * (v^4 / 4 - w^2 / 2), none,
        (u, v, w) -> tiny * v^3, (u, v, w) -> -tiny * w),
        (r"λ > 0", (u, v, w) -> -(v^2 + w^2) / 2, none, (u, v, w) -> -v, (u, v, w) -> -w),
        (r"c² > 0", (u, v, w) -> (v^2 + w^2) / 2, none, (u, v, w) -> v, (u, v, w) -> w),
        (r"c² > 0", (u, v, w) -> v^2 / 2, none, (u, v, w) -> v, none),
        (r"does not move", (u, v, w) -> (v^2 - w^2) / 2 + v * w / 4, none,
        (u, v, w) -> v + w / 4, (u, v, w) -> -w + v / 4),
        (r"∂L/∂v", (u, v, w) -> (v^2 - w^2) / 2 + u * v, (u, v, w) -> v,
        (u, v, w) -> v + u, (u, v, w) -> -w))
        e = try
            build(plain(L, du, dv, dw), P4)
        catch exception
            exception
        end
        @test e isa ArgumentError
        @test startswith(e.msg, "CellAnsatz integrates")
        @test occursin(words, e.msg)
    end
    @test build(
        plain((u, v, w) -> v^2 / 2 - tiny * w^2 / 2, none, (u, v, w) -> v,
            (u, v, w) -> -tiny * w),
        P4) isa GeometricIntegrator
end

@testset "Data that differ at the two ends" begin
    kink(x) = 4atan(exp(x))
    slope(x) = 2sech(x)
    zero_(x) = 0
    @testset "$T" for T in (Float64, Float32)
        cells(u, v, w; L = 10) = build(
            cell_problem(T, u, v, w; β = 1, xspan = (-L, L), h = 0.1),
            cell_method(CELLS.P4, T, 10; xspan = (-L, L)))
        refusal(name) = Regex(
            "^ArgumentError: CellAnsatz integrates periodic data; the initial $name is .* at x = -10")
        # u, v and w alone; the half wave is the field between two walls
        for s in (1, 1e-20, 1e20)
            @test_throws refusal("u") cells(x -> s * kink(x), zero_, x -> s * slope(x))
        end
        @test_throws refusal("v") cells(x -> 1, identity, zero_)
        @test_throws refusal("w") cells(
            x -> cospi(x / 20), zero_, x -> -π / 20 * sinpi(x / 20))
        # two kinks at ±d, cut at ±L
        pair(L, d) = cells(x -> kink(x + d) - kink(x - d), zero_,
            x -> slope(x + d) - slope(x - d); L)
        @test_throws refusal("w") pair(10, 4)
        @test pair(30, 8) isa GeometricIntegrator
        for s in (1, 1e-20, 1e20)
            @test cells(x -> s * sin(4π * x), zero_, x -> 4π * s * cos(4π * x)) isa
                  GeometricIntegrator
        end
        # zero data, and data that are zero up to round-off beside another
        @test cells(zero_, zero_, zero_) isa GeometricIntegrator
        @test cells(x -> 1, x -> eps(T) * x, zero_) isa GeometricIntegrator
        @test cells(x -> eps(T) * x, x -> 1, zero_) isa GeometricIntegrator
    end
    # the text gives both values
    @test_throws r"the initial u is 0\.1 at x = 0\.0 and 1\.1 at x = 1\.0" build(
        cell_problem(Float64, x -> x + 0.1, zero_, x -> 1; h = 0.1),
        cell_method(CELLS.P4, Float64, 4))
    # u is measured as u c/L and w as w c, against v = 1: each datum differs at the two ends by a
    # third of the limit for c = 1
    limit = sqrt(eps(Float64))
    small(u, w; c, L) = build(
        cell_problem(Float64, x -> u * x / L, x -> 1, x -> w * x / L; c, h = 0.01,
            xspan = (0, L)),
        cell_method(CELLS.P4, Float64, 4; xspan = (0, L)))
    for L in (0.1, 1, 10), (u, w) in ((L * limit / 3, 0), (0, limit / 3))

        @test small(u, w; c = 2, L) isa GeometricIntegrator
        @test_throws r"periodic data" small(u, w; c = 4, L)
    end
    # the products of the data with c leave the range of the element type
    @testset "$T, data times $s, c = $c" for (T, s, c) in (
        (Float64, 1e300, 1e30), (Float64, 1e-300, 1e-30), (Float32, 1e36, 1e3),
        (Float32, 1e-36, 1e-12))
        ends(u, w) = build(cell_problem(T, u, zero_, w; c, h = 0.01 / c),
            cell_method(CELLS.P4, T, 4))
        @test_throws r"periodic data; the initial u" ends(x -> s * x, x -> s)
        @test ends(x -> s * sinpi(2x), x -> 2π * s * cospi(2x)) isa GeometricIntegrator
    end
    # opposite-sign finite endpoints whose subtraction overflows T, while the scaled difference fits
    @testset "Extreme opposite-sign endpoints in $T" for (T, s, c_ok, c_bad) in (
        (Float32, 3.0f38, 1.0f-5, 1.0f-1), (Float64, 1e308, 1e-10, 1e-4))
        extreme(c) = build(
            cell_problem(T, x -> x == 0 ? s : (x == 100 ? -s : zero(T)), x -> s, zero_;
                c, xspan = (0, 100), h = one(T)),
            cell_method(CELLS.P4, T, 4; xspan = (0, 100)))
        @test extreme(c_ok) isa GeometricIntegrator
        @test_throws r"periodic data; the initial u" extreme(c_bad)
    end
end

@testset "Data that are not finite" begin
    cells = cell_method(CELLS.P4f, Float64, 6)
    quietly(f) = with_logger(f, NullLogger())
    inside(bad) = x -> 0.3 < x < 0.32 ? bad : 1.0
    one_(x) = 1.0
    for bad in (NaN, Inf), on_failure in (:warn, :error)

        problem = cell_problem(Float64, inside(bad), one_, one_; h = 0.02, tspan = (0, 0.1))
        @test_throws r"^ArgumentError: CellAnsatz takes finite initial data; the initial u" quietly(
            () -> integrate(problem, cells; on_failure))
    end
    for (k, data) in ("v" => (one_, inside(NaN), one_), "w" => (one_, one_, inside(NaN)),
    # at an end, and with two ends that differ as well
        "u" => (x -> x == 1 ? NaN : x, one_, one_))
        @test_throws Regex("^ArgumentError: CellAnsatz takes finite .* the initial $k") build(
            cell_problem(Float64, data...; h = 0.02), cells)
    end
    forced = sine_problem(; h = 0.02, tend = 0.1,
        forcing = (t, x, p) -> t > 0.05 ? NaN : 0.0)
    run = quietly(() -> integrate(forced, cells))
    @test length(run.traces) == 2
    @test all(trace -> all(entry -> all(isfinite, entry), trace), run.traces)
    @test_throws ErrorException quietly(() -> integrate(forced, cells; on_failure = :error))
end

# Five slabs of u₀ = 2 sin 2πx + 1, v₀ = 3 cos 2πx on 7 cells of (0, 1) with 16 Gauss nodes, for
# λ = c = 1 and V = 9 (1 − cos u), from an implementation that shares no code with the package. In
# cell 3: the means of u and of P₂(ξ) u (of P₁(ξ) u for m = 2) on the top face, the second time
# multiplier and the first two space multipliers. `scripts/cell_references.jl` prints these values,
# to 1e-11, from an implementation of its own.
const REFERENCE = (
    P3 = (1.9699043983169318, -0.1816734060013174, 1.159990483018047,
        10.25520796659323, 1.6304340577407879),
    P4 = (1.9696078527161036, -0.013496589383688999, 1.1714433151148615,
        10.07189338901683, -0.4848593073680649),
    P5 = (1.9696061248615873, -0.013495065339503075, 1.180941690990529,
        10.078089046725397, -0.42456470433432336),
    P5s = (1.9696002459258855, -0.013491357286315531, 1.1751278355149362,
        10.082279821022421, -0.37466251379145504),
    P4z = (2.2232117255155543, -0.016913460171907292, 0.3654045231072588,
        10.953130993625127, -0.18832997756781922),
    P4f = (1.9696093161635533, -0.013488566600770623, 1.1797353089261833,
        10.076014509853074, -0.4388140018008892))

@testset "Values of an independent implementation" begin
    # with λ = 3 and c = 2 the time is halved, and the multipliers are λc and λc² times larger
    λ, c = 3.0, 2.0
    @testset "$name" for name in keys(CELLS)
        h = cell_ratio(name) / 7 / c
        problem = cell_problem(Float64, x -> 2sin(2π * x) + 1, x -> 3c * cos(2π * x),
            x -> 4π * cos(2π * x); λ, c, β = 9c^2, h, tspan = (0, 5h))
        trace = converged_run(problem, cell_method(CELLS[name], Float64, 7; n = 16)).traces[end]
        x, w = gauss_legendre(16, Float64)
        u, z = trace.u[33:48], 2 .* x .- 1
        last_polynomial = CELLS[name][2] == 2 ? z : (3 .* z .^ 2 .- 1) ./ 2
        values = (sum(w .* u), sum(w .* last_polynomial .* u),
            trace.time_multipliers[2, 3] / (λ * c),
            trace.space_multipliers[1, 3] / (λ * c^2),
            trace.space_multipliers[2, 3] / (λ * c^2))
        @test all(abs.(values .- REFERENCE[name]) .< 1e-10)
    end
end

@testset "Solutions in the space of the cells" begin
    # The bound is ten times the largest measured error, 920 eps. The default rule leaves 6e-10 in
    # the integrals of the tanh pair, and 28 nodes leave round-off.
    @testset "$name, $T, $N cells" for name in keys(CELLS), T in (Float64, Float32),
        N in (1, 2, 5)
        e = closed_form_errors(CELLS[name], T, N; ratio = cell_ratio(name),
            n = name === :P4f ? 28 : nothing)
        @test all(<(1e4 * eps(T)), e)
    end
end

@testset "The order" begin
    # the relative L² error of the wave cos 2π(x − t) at t = 1
    function wave_error(name, N)
        steps = ceil(Int, N / cell_ratio(name) - 1e-6)
        k = 2π
        problem = cell_problem(Float64, x -> cos(k * x), x -> k * sin(k * x),
            x -> -k * sin(k * x); h = 1 / steps)
        method = cell_method(CELLS[name], Float64, N)
        u = converged_run(problem, method).traces[end].u
        x, w = space_quadrature_nodes(ansatz(method)),
        space_quadrature_weights(ansatz(method))
        return sqrt(2 * sum(w .* (u .- cos.(k .* x)) .^ 2))
    end
    least = (P3 = 2.0, P4 = 3.5, P5 = 3.5, P5s = 4.5, P4z = 3.5, P4f = 3.5)
    @testset "$name" for name in keys(CELLS)
        e = [wave_error(name, N) for N in (5, 10, 20)]
        @test all(log2.(e[1:2] ./ e[2:3]) .> least[name])
    end
end

@testset "The number of Gauss nodes" begin
    # a kink pair with its periodic images, whose kinks span about two cells
    images(f) = x -> sum(f(x + 4 + 20j) - f(x - 4 + 20j) for j in -3:3)
    problem = cell_problem(Float64, images(x -> 4atan(exp(x))), x -> 0,
        images(x -> 2sech(x)); β = 1, xspan = (-10, 10), h = 0.1, tspan = (0, 2))
    @testset "$name" for name in keys(CELLS)
        multipliers(n) = converged_run(problem,
            cell_method(CELLS[name], Float64, 20; xspan = (-10, 10), n)).traces[end].time_multipliers
        fine = multipliers(24)
        default = relative_difference(multipliers(nothing), fine)
        @test default < 1e-7
        @test relative_difference(multipliers(CELLS[name][1] + 1), fine) > default
    end
end

@testset "One and two cells" begin
    @testset "$name, $N" for name in keys(CELLS), N in (1, 2)

        problem = sine_problem(; h = 0.15 / N, tend = 8 * 0.15 / N, β = 1)
        run = converged_run(problem, cell_method(CELLS[name], Float64, N))
        @test maximum(abs, run.traces[end].u) < 5
    end
    # a uniform field moves with its velocity
    problem = cell_problem(Float64, x -> 1, x -> 0.5, x -> 0; h = 0.1, tspan = (0, 0.5))
    u = converged_run(problem, cell_method(CELLS.P4f, Float64, 1)).traces[end].u
    @test largest_difference(u, 1.25) < 1e-13
end

@testset "The step ratio" begin
    # the largest |u| after 100 slabs of a wave of size 1 with a disturbance of size 1e-3
    function size_after(ratio)
        λ, c, N, k = 4.0, 0.5, 10, 2π
        h = ratio / N / c
        problem = cell_problem(Float64, x -> cos(k * x) + 1e-3 * cospi(10x),
            x -> c * k * sin(k * x), x -> -k * sin(k * x) - 1e-2π * sinpi(10x);
            λ, c, h, tspan = (0, 100h))
        run = with_logger(
            () -> integrate(problem, cell_method(CELLS.P4f, Float64, N)), NullLogger())
        return maximum(abs, run.traces[end].u)
    end
    @test size_after(0.175) < 2
    @test size_after(0.23) > 1e3
end

@testset "A grid point on a face" begin
    # The trace gives the polynomial of each cell at its Gauss nodes, and from it the values at the
    # two ends and in the middle of the cell.
    function lagrange(z, f, x)
        return sum(f[i] * prod((x - z[j]) / (z[i] - z[j]) for j in eachindex(z) if j != i)
        for i in eachindex(z))
    end
    # u of `N` cells of `xspan` with `waves` waves, on a grid with a point on each face and in the
    # middle of each cell
    @testset "$T, $N cells of $span" for (T, span, N, waves) in (
        (Float64, (0.1, 0.8), 7, 3), (Float32, (0.1, 0.8), 7, 3),
        (Float64, (1000.3, 1001.7), 7, 3), (Float32, (100.3, 101.7), 7, 3),
        (Float64, (0.0, 1.0), 200, 90))
        L = span[2] - span[1]
        k = 2π * waves / L
        phase(x) = k * (Float64(x) - Float64(T(span[1])))
        problem = cell_problem(T, x -> sin(phase(x)), x -> 0, x -> k * cos(phase(x));
            xspan = span, h = 0.15L / N, tspan = (0, 0.45L / N), points = 2N)
        (; solution, traces) = converged_run(
            problem, cell_method(CELLS.P4, T, N; xspan = span))
        cells = reshape(Float64.(traces[end].u), :, N)
        z = first(gauss_legendre(12, Float64))
        at(s) = [lagrange(z, cell, s) for cell in eachcol(cells)]
        left, middle, right = at(0.0), at(0.5), at(1.0)
        after = circshift(left, -1)
        u = Float64.(solution.u[end])
        # the round-off of a coordinate in cells
        bound = 8 * eps(T) * (maximum(abs, span) * N / L + N)
        faces = (right .+ after) ./ 2
        @test largest_difference(u[3:2:end], faces) < bound
        @test abs(u[1] - faces[end]) < bound
        @test largest_difference(u[2:2:end], middle) < bound
        # the two cells of a face differ by more than the comparison resolves
        @test count(abs.(right .- after) .> 5bound) ≥ N / 2
    end
    # u, v and w on the faces and inside the cells, on a grid of four intervals per cell
    problem = sine_problem(; h = 0.03, tend = 0.12, β = 4)
    (; solution, traces) = converged_run(problem, cell_method(CELLS.P4, Float64, 5))
    z = first(gauss_legendre(12, Float64))
    @testset "$name" for (name, size) in (:u => 2, :v => 13, :w => 13)
        cells = eachcol(reshape(getfield(traces[end], name), :, 5))
        g = getproperty(solution, name)[end]
        right = [lagrange(z, cell, 1.0) for cell in cells]
        after = circshift([lagrange(z, cell, 0.0) for cell in cells], -1)
        @test largest_difference(right, after) > 1e-6 * size
        @test largest_difference(g[5:4:21], (right .+ after) ./ 2) < 1e-9 * size
        @test g[1] == g[21]
        for i in 1:3
            inside = [lagrange(z, cell, i / 4) for cell in cells]
            @test largest_difference(g[(1 + i):4:21], inside) < 1e-9 * size
        end
    end
    # distinguishable interior points stay out of the face branch far from the origin and on fine meshes
    for span in ((200000.0f0, 200001.0f0), (2.0f6, 2.000001f6))
        a0 = span[1]
        problem = cell_problem(Float32, x -> sinpi(2 * (x - a0)), x -> 0,
            x -> 2π * cospi(2 * (x - a0));
            xspan = span, h = 0.03f0, tspan = (0, 0.09f0), points = 8)
        method = cell_method(CELLS.P4, Float32, 4; xspan = span)
        basis = M.CellBasis(ansatz(method), problem)
        expected_cells = [4 1 1 2 2 3 3 4 4; 1 1 2 2 3 3 4 4 1]
        e_range = M.CellEvaluation(basis, xgrid(problem))
        e_vec = M.CellEvaluation(basis, collect(xgrid(problem)))
        @test e_range.cells == expected_cells
        @test e_vec.cells == expected_cells
        @test e_vec.value == e_range.value
        if a0 == 200000.0f0
            (; solution, traces) = converged_run(problem, method)
            cells = reshape(Float64.(traces[end].u), :, 4)
            middle = [lagrange(z, cell, 0.5) for cell in eachcol(cells)]
            @test maximum(abs, middle) > 0.5
            @test largest_difference(Float64.(solution.u[end][2:2:end]), middle) < 1e-4
        end
    end
    # near a face on a fine mesh, interior points stay on their own side of the face
    fine_problem = cell_problem(Float32, x -> 0, x -> 0, x -> 0;
        xspan = (0, 1), h = 0.0001f0, tspan = (0, 0.0001f0), points = 2000)
    fine_basis = M.CellBasis(ansatz(cell_method(CELLS.P4, Float32, 2000)), fine_problem)
    f1 = range(0.0f0, 1.0f0; length = 2001)[2]
    e_fine = M.CellEvaluation(fine_basis, Float32[
        prevfloat(f1), f1, nextfloat(f1), 0.000501f0, 0.00075f0])
    @test e_fine.cells == [1 1 2 2 2; 1 2 2 2 2]
end

@testset "The nodes of the trace" begin
    # In `Float32` far from the origin, and on many cells, the first Gauss node of a cell is closer
    # to the face than the tolerance of a grid point. The trace takes the value of its own cell.
    @testset "$N cells of $span" for (span, N) in (((1000.3, 1001.7), 7), ((0, 1), 2000))
        problem = cell_problem(Float32, x -> 0, x -> 0, x -> 0; xspan = span,
            h = 0.15 * (span[2] - span[1]) / N)
        a = ansatz(cell_method(CELLS.P4f, Float32, N; xspan = span))
        e = M.trace_evaluation(M.ansatz_data(a, problem, Float32))
        @test M.evaluation_points(e) == space_quadrature_nodes(a)
        @test e.cells == repeat(repeat(1:N; inner = 20)'; outer = 2)
        # the nodes have the same coordinates in every cell
        for table in (e.value, e.time_slope, e.space_slope)
            first_cell = repeat(table[:, 1:1, 1:20]; outer = (1, 2, N))
            @test relative_difference(table, first_cell) < 8 * eps(Float32)
        end
    end
    # w has jumps between the cells, which a mean of two cells would put into the trace
    function slope(T, left)
        k = 6π / 1.4
        phase(x) = k * (Float64(x) - Float64(T(left)))
        problem = cell_problem(T, x -> sin(phase(x)), x -> 0, x -> k * cos(phase(x));
            xspan = (left, left + 1.4), h = 0.03, tspan = (0, 0.09))
        method = cell_method(CELLS.P4f, T, 7; xspan = (left, left + 1.4))
        return converged_run(problem, method).traces[end].w
    end
    @test relative_difference(slope(Float32, 1000.3), slope(Float64, 0.0)) < 5e-3
end

@testset "A forced run" begin
    # the forcing is read at the absolute time
    @testset "$T" for T in (Float64, Float32)
        e = closed_form_errors(CELLS.P4f, T, 4; start = 3.0, n = 28)
        @test all(<(8000 * eps(T)), e)
    end
    # u = sin 2πx cos 3t with V = β (1 − cos u), refined at one step ratio
    k, β, λ = 2π, 2.0, 2.0
    u(t, x) = sin(k * x) * cos(3t)
    forcing(t, x, p) = λ * ((k^2 - 9) * u(t, x) + β * sin(u(t, x)))
    e = map((5, 10)) do N
        problem = cell_problem(Float64, x -> u(0, x), x -> 0, x -> k * cos(k * x);
            λ, β, h = 0.03 * 5 / N, tspan = (0, 0.6), forcing)
        method = cell_method(CELLS.P4f, Float64, N)
        largest_difference(converged_run(problem, method).traces[end].u,
            u.(0.6, space_quadrature_nodes(ansatz(method))))
    end
    @test e[2] < 1e-4
    @test log2(e[1] / e[2]) > 3
end

@testset "Other units" begin
    # The run with x → X x, t → t X/C, λ → Λ λ at one step ratio, and for V = 0 with u → S u: u, the
    # space multipliers in the unit 1, and the iterations.
    function unit_run(T; X = 1.0, C = 1.0, Λ = 1.0, S = 1.0, β = 4.0)
        k = 2π / X
        h = 0.15 * X / 6 / C
        problem = cell_problem(T, x -> 2S * sin(k * x), x -> S * C / X * cos(k * x),
            x -> 2S * k * cos(k * x); λ = Λ, c = C, β = β * (C / X)^2, xspan = (0, X), h,
            tspan = (0, 8h))
        (; traces, stats) = converged_run(
            problem, cell_method(CELLS.P4f, T, 6; xspan = (0, X)))
        σ = traces[end].space_multipliers
        return traces[end].u ./ T(S), σ ./ T(Λ) ./ T(S) .* T(X) ./ T(C)^2, stats.iterations
    end
    function agree(a, b, T)
        return relative_difference(a[1], b[1]) < 2000 * eps(T) &&
               relative_difference(a[2], b[2]) < 2000 * eps(T) &&
               maximum(abs, a[3] .- b[3]) ≤ 1
    end
    @testset "$T" for T in (Float64, Float32)
        unit = unit_run(T)
        for s in (T === Float64 ? (1e8, 1e-8, 1e30, 1e-30) : (1e4, 1e-4, 1e8, 1e-8))
            @test agree(unit_run(T; X = s), unit, T)
            @test agree(unit_run(T; C = s), unit, T)
            @test agree(unit_run(T; Λ = s), unit, T)
        end
        @test agree(unit_run(T; X = 3e3, C = 7e-3, Λ = 0.3), unit, T)
        linear = unit_run(T; β = 0.0)
        for S in (T === Float64 ? (1e-300, 1e-20, 1e10) : (1e-30, 1e-10, 1e3))
            @test agree(unit_run(T; S, β = 0.0), linear, T)
        end
    end
end

@testset "BigFloat" begin
    setprecision(128) do
        e = closed_form_errors(CELLS.P4f, BigFloat, 2; steps = 2)
        @test all(<(1e-11), e)
        problem = cell_problem(
            BigFloat, x -> sinpi(2x), x -> 0, x -> 2 * big(π) * cospi(2x);
            β = 1, h = big"0.05", tspan = (0, big"0.1"))
        run = converged_run(problem, cell_method(CELLS.P4, BigFloat, 2))
        @test maximum(run.stats.residuals) < 1e-35
    end
end
