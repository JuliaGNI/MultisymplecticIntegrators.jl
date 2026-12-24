# The method of a scalar law on a leaf before its first step: the arguments of the constructor, the
# checks at the start, the time of the shock, the mass and the fit of the data, and the residual.

using GeometricBase: parameters
using GeometricEquations: problem as problem_of
using GeometricIntegratorsBase: residual!, method as method_of
using LinearAlgebra: norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: mass
using StaticArrays: SMatrix, SVector
using Test

include("../helpers/leaf_families.jl")

const M = MultisymplecticIntegrators

# `GeometricIntegrator` builds the cache, so it runs the checks and takes no step.
build(p, a, θ; nodes = 256) = GeometricIntegrator(p, LeafMethod(a, θ; nodes))
function start(a, θ; h = kdv, L = 32, nodes = 256, T = Float64)
    return build(leaf_law(h, a, θ, L, 1, 0.1; T), a, θ; nodes)
end
start_refusal(args...; kw...) = refusal(() -> start(args...; kw...), ArgumentError)
build_refusal(args...; kw...) = refusal(() -> build(args...; kw...), ArgumentError)
const PREFIX = "ArgumentError: LeafMethod: "

@testset "The arguments" begin
    a = sech_atoms()
    make(θ; nodes = 64) = LeafMethod(a, θ; nodes)
    text(args...; kw...) = refusal(() -> make(args...; kw...), ArgumentError)
    @test startswith(text(Float64[]), PREFIX * "the family has no parameter")
    @test startswith(text([8.0, 1.25, 24.0]), PREFIX * "the family has 3 parameters")
    @test occursin("conjugate partner", text([8.0, 1.25, 24.0]))
    @test occursin("gauge direction", text([8.0, 1.25, 24.0]))
    for θ in ([NaN, 1.0], [1.0, Inf])
        @test startswith(text(θ), PREFIX * "the parameters must be finite")
    end
    for θ in ([true, false], [1.0im, 2.0im], Real[true, 1.0], [
        M.ForwardDiff.Dual(1.0, 1.0), 2.0])
        @test startswith(text(θ), PREFIX * "the parameters must be real numbers")
    end
    for nodes in (1, 64.0, true)
        @test startswith(text([1.0, 1.0]; nodes), PREFIX * "nodes must be an integer")
    end
    @test make([1.0, 1.0]; nodes = 2).nodes == 2
    @test_throws UndefKeywordError LeafMethod(a, [1.0, 1.0])
    for θ in ([1, 2], 1:2, Real[1, 2.0], 1.0:1.0:2.0, Real[1.0f0, 2.0], view([1.0, 2.0], 1:2))
        @test make(θ).parameters === SVector(1.0, 2.0)
    end
    @test eltype(make(Float32[1, 2]).parameters) == Float32
    θ = copy(COLLISION)
    m = LeafMethod(a, θ; nodes = 256)
    θ[1] = NaN
    @test m.parameters == COLLISION
    @test sprint(show, m) == "LeafMethod with 4 parameters on 256 nodes"
    @test m isa M.ParameterStepMethod
    @test Base.isexported(M, :LeafMethod)
    @test Base.ispublic(M, :mass) && !Base.isexported(M, :mass)
end

@testset "Resolution before the leaf" begin
    # the narrow atom has a defect of the mass of 1.9e-4 on 128 nodes, above the bound of the leaf
    a, θ = sech_atoms(; L = 64), [20.0, 5.71, 40.0, 0.69]
    text = start_refusal(a, θ; L = 64, nodes = 128)
    @test startswith(text, PREFIX * "at the start, 128 nodes do not resolve")
    @test occursin("more nodes", text)
    @test !occursin("total mass", text)
    @test start(a, θ; L = 64, nodes = 384) isa GeometricIntegrator
end

struct FreeMass <: LeafAnsatz end
M.primitive(::FreeMass, θ, x) = θ[2] * periodic_sum(tanh, x, θ[1], 1.5, 32) / 2
# depends on θ₁ + θ₃ and θ₂θ₄ alone
struct Gauge <: LeafAnsatz end
M.primitive(::Gauge, θ, x) = 6 * periodic_sum(tanh, x, θ[1] + θ[3], θ[2] * θ[4], 32)
# depends on θ₁ + θ₃² alone of these two, with no derivative in θ₃ at zero
struct Hidden <: LeafAnsatz end
function M.primitive(::Hidden, θ, x)
    return (12 + θ[4]) * periodic_sum(tanh, x, θ[1] + θ[3]^2, θ[2], 32) / 2
end
# the second centre has no derivative in θ₃ at zero, and has one beside it
struct Critical <: LeafAnsatz end
function M.primitive(::Critical, θ, x)
    return 9.6 * periodic_sum(tanh, x, θ[1], θ[2], 32) +
           6 * periodic_sum(tanh, x, 24 + θ[3]^2, θ[4], 32)
end
# the family `a` with its variation scaled by `f`
struct Pair{A, T} <: LeafAnsatz
    a::A
    f::T
end
M.density(q::Pair, θ, x) = density(q.a, θ, x)
M.variation(q::Pair, θ, V, x) = q.f * variation(q.a, θ, V, x)
# u = c + θ₁ sin(2πx) + θ₂ cos(2πx) with the primitive of its variation
struct Wave{T} <: LeafAnsatz
    c::T
end
M.density(q::Wave, θ, x) = q.c + θ[1] * sinpi(2x) + θ[2] * cospi(2x)
function M.variation(::Wave{T}, θ, V, x) where {T}
    return (V[2] * sinpi(2x) - V[1] * cospi(2x)) / 2 * T(1 / π)
end
# the density of a wave, with a variation that is not finite
struct Broken <: LeafAnsatz end
M.density(::Broken, θ, x) = density(Wave(1.0), θ, x)
M.variation(::Broken, θ, V, x) = variation(Wave(1.0), θ, V, x) / zero(x)
# a wave with an infinite slope at x = 0
struct Cusp <: LeafAnsatz end
M.density(::Cusp, θ, x) = density(Wave(1.0), θ, x) + sqrt(x)
M.variation(::Cusp, θ, V, x) = variation(Wave(1.0), θ, V, x)

@testset "The families that the method refuses" begin
    text = start_refusal(FreeMass(), [16.0, 12.0])
    @test occursin("total mass changes", text) && occursin("leaf", text)
    @test !occursin("more nodes", text)

    @test occursin("(a gauge direction)", start_refusal(Gauge(), [16.0, 1.2, 0.0, 1.25]))
    @test occursin("(a gauge direction)", start_refusal(Hidden(), [16.0, 1.5, 0.0, 0.0]))
    # two parameters that the family does not read
    @test occursin("(a gauge direction)", start_refusal(sech_atoms(), [COLLISION; 1.0;
                                                                       2.0]))
    # a direction that vanishes at the start alone is no gauge direction
    for (a, θ) in ((sech_atoms(; m = (12.0, 12.0)), [16.0, 1.5, 16.0, 1.5]),
        (Critical(), [8.0, 1.25, 0.0, 2.0]))
        text = start_refusal(a, θ)
        @test startswith(text, PREFIX * "at the start, the form is singular")
        @test occursin("The angle", text)
        @test !occursin("gauge direction", text)
    end
    # a regular state decides without a second one
    regular = M.LeafState{4, Float64, 16}(
        true, 0, 0, 0, 1, ones(SVector{4}), 1, 1, zeros(SMatrix{4, 4}))
    p = leaf_law(kdv, Gauge(), [16.0, 1.2, 0.0, 1.25], 32, 1, 0.1)
    θ = SVector(16.0, 1.2, 0.0, 1.25)
    @test !M.is_gauge(M.LeafSystem(p, LeafMethod(Gauge(), θ; nodes = 256)), θ, regular)
    @test_throws BoundsError start(sech_atoms(), [8.0, 1.25])

    p, a = kdv_problem(; tend = 1), sech_atoms()
    @test occursin("not finite", build_refusal(p, a, [8.0, 0.0, 24.0, 2.0]))
    wave = leaf_law(kdv, Wave(1.0), [0.5, 0.0], 1, 1, 0.1)
    for a in (Broken(), Cusp(), Wave(Inf))
        @test occursin("not finite", build_refusal(wave, a, [0.5, 0.0]; nodes = 64))
    end
    # the squares of these densities overflow
    heavy = sech_atoms(; m = (1.92e200, 1.2e200))
    @test occursin("not finite", start_refusal(heavy, COLLISION; h = (u, uₓ, x, p) -> u))

    text = build_refusal(p, sech_atoms(; m = (19.2, 12.1)), COLLISION)
    @test startswith(text, PREFIX * "the mass of the family is ")
    numbers = [parse(Float64, m.match) for m in eachmatch(r"[0-9]+[.][0-9]+", text)]
    @test length(numbers) == 2 && all(numbers .≈ (31.3, 31.2))

    text = build_refusal(p, Pair(a, 1 + 1e-6), COLLISION)
    @test startswith(text, PREFIX * "`density` and `variation` contradict")
    @test build(p, Pair(a, 1.0), COLLISION) isa GeometricIntegrator

    # the checks run before the first step under either value of `on_failure`
    for on_failure in (:warn, :error)
        m = LeafMethod(a, [8.0, 0.0, 24.0, 2.0]; nodes = 256)
        @test occursin("not finite", refusal(() -> integrate(p, m; on_failure), ArgumentError))
    end
end

@testset "A density without a scale" begin
    # a constant density has no length of its own, and a zero density no norm
    for c in (1.0, 0.0)
        int = start(Wave(c), [0.0, 0.0]; h = (u, uₓ, x, p) -> u^2 / 2, L = 1, nodes = 64)
        s = M.leaf_state(M.LeafSystem(problem_of(int), method_of(int)), SVector(0.0, 0.0))
        @test s.finite && s.resolution < 1e-12
        # with ℓ = L = 1, t₁ = (sin/√2, −cos/(2π√2)) and ω₁₂ = 1/(4π)
        @test s.form ≈ 1 / (4π) / ((1 + 1 / 4π^2) / 4) rtol=1e-12
    end
end

# the wave of twice the wave number, whose first mode two nodes cannot tell from a constant
struct Doubled <: LeafAnsatz end
M.density(::Doubled, θ, x) = density(Wave(1.0), θ, 2x)
M.variation(::Doubled, θ, V, x) = variation(Wave(1.0), θ, V, 2x) / 2

@testset "The resolution of a state" begin
    p = leaf_law((u, uₓ, x, p) -> u^2 / 2, Wave(1.0), [0.5, 0.0], 1, 1, 0.1)
    θ = SVector(0.5, 0.0)
    state(a) = M.leaf_state(M.LeafSystem(p, LeafMethod(a, θ; nodes = 2)), θ)
    # u is (1, 1) on the nodes and (3/2, 1/2) on the midpoints, and the mass of each mode is zero
    s = state(Wave(1.0))
    @test s.resolution ≈ 0.2
    @test s.leaf < 1e-15
    # u is 1 on all, and cos(4πx) is 1 on the nodes and −1 on the midpoints
    s = state(Doubled())
    @test s.resolution ≈ 2
    @test s.leaf ≈ 1
    # the form counts for the resolution where the family is in a leaf
    ω = SMatrix{2, 2}(0.0, -1.0, 1.0, 0.0)
    made(form_error, leaf) = M.LeafState{2, Float64, 4}(
        true, 0, form_error, leaf, 1, ones(SVector{2}), 1, 1, ω)
    @test M.leaf_reason(made(0, 0), 64) === nothing
    @test startswith(M.leaf_reason(made(1e-3, 0), 64), "64 nodes do not resolve")
    @test startswith(M.leaf_reason(made(1e-3, 1e-3), 64), "the total mass changes")
end

@testset "The numbers of the start" begin
    p = kdv_problem(Float32; tend = 1)
    text = build_refusal(p, sech_atoms(), Float32.(COLLISION))
    @test startswith(text, PREFIX * "the density of the family returns Float64")
    @test occursin("Float32", text)
    text = build_refusal(p, Pair(sech_atoms(Float32), 1.0), Float32.(COLLISION))
    @test startswith(text, PREFIX * "the variation of the family returns Float64")
    text = start_refusal(
        sech_atoms(Float32), Float32.(COLLISION); h = (u, uₓ, x, p) -> 0.5 * u^2, T = Float32)
    @test startswith(text, PREFIX * "the density of the Hamiltonian returns Float64")
    text = build_refusal(kdv_problem(BigFloat; tend = 1), sech_atoms(BigFloat), big.(COLLISION))
    @test occursin("Float32 or Float64", text)
end

# The time of the shock in the refusal of a run to `tend`, and `Inf` where the run is accepted.
function shock(h, tend; T = Float64)
    θ = T[0.5, 0]
    p = leaf_law(h, Wave(T(1)), θ, 1, tend, 0.01; T, n = 100)
    text = refusal(() -> build(p, Wave(T(1)), θ; nodes = 64), ArgumentError)
    text == "no exception" && return Inf
    found = match(r"shock at t = ([0-9]+[.][0-9]+(?:e-?[0-9]+)?)", text)
    return found === nothing ? NaN : parse(Float64, found[1])
end
burgers(u, uₓ, x, p) = u^3 / 6

@testset "The time in the refusal" begin
    @test shock(burgers, 1)≈1 / π atol=1e-10
    @test shock(burgers, 1; T = Float32)≈1 / π atol=1e-4
    @test shock(burgers, 1.01 / π)≈1 / π atol=1e-10
    @test shock(burgers, 0.99 / π) == Inf
    # 1/max(−∂ₓu²) by a scan of the closed derivative
    slope = maximum(x -> -2 * (1 + sinpi(2x) / 2) * π * cospi(2x), range(0, 1, 10^5 + 1))
    @test shock((u, uₓ, x, p) -> u^4 / 12, 1)≈1 / slope atol=1e-6
    # neighbouring characteristics meet at 0.24464; with h_uu frozen at x = 0 the time is 0.318
    flux(u, uₓ, x, p) = (1 + sinpi(2x) / 4) * u^3 / 6
    @test shock(flux, 1)≈0.24464 atol=1e-4
    # the steps follow the data and not the length of the run
    @test shock(flux, 200)≈0.24464 atol=1e-4
    # the time counts from the start of the time span
    p = ScalarLawProblem(
        burgers; ics_function = (x, p) -> (; u = 1 .+ sinpi.(2 .* x) ./ 2),
        xspan = (0.0, 1.0), xstep = 0.01, timespan = (2.0, 3.0), timestep = 0.01)
    @test occursin("shock at t = 2.318", build_refusal(p, Wave(1.0), [0.5, 0.0]; nodes = 64))
    # ∂ₓ h_uu is infinite at x = 0
    root(u, uₓ, x, p) = sqrt(x) * u^3 / 6
    text = start_refusal(Wave(1.0), [0.5, 0.0]; h = root, L = 1, nodes = 64)
    @test startswith(text, PREFIX * "the derivatives of the density of the Hamiltonian")
end

@testset "The laws without a shock" begin
    @test shock((u, uₓ, x, p) -> u^2 / 2, 10) == Inf
    @test shock((u, uₓ, x, p) -> (1 + sinpi(2x) / 4) * u^2 / 2, 10) == Inf
    @test shock(kdv, 10) == Inf
    # ∂h/∂uₓ vanishes on constant data, and h depends on uₓ; without uₓ the data steepen
    steepen(u, uₓ, x, p) = (1 + sinpi(2x) / 4) * u^3 / 6
    time(h) = M.shock_time(leaf_law(h, Wave(1.0), [0.0, 0.0], 1, 10, 0.1), 10.0)
    @test 0 < time(steepen) < 10
    @test time((u, uₓ, x, p) -> steepen(u, uₓ, x, p) - uₓ^2 / 2) == Inf
    # the third derivative in u is zero on the data u = 1, and not beside them
    @test time((u, uₓ, x, p) -> (u - 1)^4 + u * sinpi(2x) / 4) == Inf
end

@testset "The characteristics" begin
    # the characteristics leave x = 1.2, where the density of the Hamiltonian ends, before 0.25
    h(u, uₓ, x, p) = (x > 1.2 ? oftype(x, NaN) : one(x)) * u^3 / 6
    p = leaf_law(h, Wave(1.0), [0.5, 0.0], 1, 0.25, 0.01)
    @test isnan(M.shock_time(p, 0.25))
    @test occursin("shock at t = NaN", build_refusal(p, Wave(1.0), [0.5, 0.0]; nodes = 64))
    # an output grid of more than 2048 points is the grid of their starting points
    points = Ref(0)
    p = ScalarLawProblem(
        burgers; ics_function = (x, p) -> (points[] = length(x); (; u = one.(x))),
        xspan = (0.0, 1.0), xstep = 1 / 3000, timespan = (0.0, 1.0), timestep = 0.1)
    @test M.shock_time(p, 1.0) == Inf
    @test points[] == 3000
    # two short times take the same least number of steps
    calls = Ref(0)
    counted(u, uₓ, x, p) = (calls[] += 1; u^3 / 6)
    p = leaf_law(counted, Wave(1.0), [0.5, 0.0], 1, 1, 0.1)
    evaluations(t) = (calls[] = 0; M.shock_time(p, t); calls[])
    @test evaluations(0.02) == evaluations(0.04) > 200 * 2048
end

@testset "The number of singular forms on a segment" begin
    J, O = [0.0 1.0; -1.0 0.0], zeros(2, 2)
    forms(a, b) = SMatrix{4, 4}([a*J O; O b*J])
    @test M.leaf_crossings(forms(1, 1), forms(2, 3)) == 0
    @test M.leaf_crossings(forms(1, 1), forms(-2, 3)) == 1
    @test M.leaf_crossings(forms(1, 1), forms(-2, -3)) == 2
    # a pair that round-off splits into two complex numbers
    turned(ε) = SMatrix{4, 4}([-J ε*[1 0; 0 -1]; ε*[-1 0; 0 1] -J])      # −1 ± iε
    @test M.leaf_crossings(forms(1, 1), turned(1e-6)) == 2
    # the eigenvalues −1 ± i leave the segment regular
    @test M.leaf_crossings(forms(1, 1), turned(1)) == 0
end

@testset "The precision of the residual" begin
    for T in (Float32, Float64)
        P = M.LeafSystem(kdv_problem(T), kdv_method(T))
        θ₀ = SVector{4, T}(COLLISION)
        θ₁, Λ = θ₀ .+ T(1) / 8, fill(T(1) / 64, SVector{4, T})
        @test eltype(M.leaf_residual(P, Λ, θ₁, θ₀, T(1) / 10)) == T
    end
end

@testset "The correction of a step" begin
    int = GeometricIntegrator(transport_problem(), transport_method())
    p = parameters(problem_of(int))
    F(x) = (b = similar(x); residual!(b, x, nothing, p, int); norm(b, Inf))
    # one correction from beside the solution, a translation by h = 0.1
    solution = [zeros(4); PULSE .+ [0.1, 0, 0.1, 0]]
    x = solution .+ 1e-6
    before = F(x)
    M.correct_step!(x, nothing, p, int)
    # the square of 1e-6 relative to the smaller width 0.05 is 4e-10
    @test largest(x, solution) < 4e-10
    @test F(x) < 4e-10 < before
    # a width below zero, where nothing is finite, stays for the checks of the state
    x = [zeros(4); 0.4; -0.05; 0.5; 0.08]
    M.correct_step!(x, nothing, p, int)
    @test x == [zeros(4); 0.4; -0.05; 0.5; 0.08]
end

@testset "The cache" begin
    p, method = transport_problem(), transport_method()
    int = GeometricIntegrator(p, method)
    c, fresh = M.cache(int), M.cache(GeometricIntegrator(p, method))
    fields = setdiff(fieldnames(typeof(c)), (:x, :roundoff_x, :roundoff_b))
    @test all(f -> getfield(c, f) == getfield(fresh, f), fields)
    integrate(int)
    c.ω = 2 * c.ω                       # a translation keeps the form
    @test c.θ != fresh.θ && c.steps == 10
    M.reset!(c)
    @test all(f -> getfield(c, f) == getfield(fresh, f), fields)
    # the cache of another element type checks nothing: no width of this family is positive
    bad = LeafMethod(gauss_atoms(), [0.3, 0.0, 0.42, 0.0]; nodes = 128)
    @test_throws ArgumentError M.Cache{Float64}(p, bad)
    other = M.Cache{Float32}(p, bad)
    @test other isa M.CacheType(Float32, p, bad)
    @test sprint(show, other) == "LeafMethodCache{Float32} with 4 parameters"
end

@testset "The data" begin
    a = sech_atoms()
    for T in (Float64, Float32)
        p = kdv_problem(T)
        @test mass(p) isa T
        @test abs(mass(p) - 31.2) < 500 * eps(T)
        θ = fit_parameters(sech_atoms(T), p, T.(COLLISION .+ [0.3, -0.1, -0.2, 0.15]))
        @test θ isa Vector{T}
        @test largest(θ, COLLISION) < 1000 * eps(T)
    end
    # the mass and the fit do not depend on the output grid
    coarse, fine = (leaf_law(kdv, a, COLLISION, 32, 1, 0.1; n) for n in (8, 256))
    @test abs(mass(coarse) - 31.2) < 1e-12
    @test largest(fit_parameters(a, coarse, COLLISION .+ 0.1), COLLISION) < 1e-11
    # Gaussian atoms cannot reach sech² data, so their fit depends on the points of the sum
    g = Atoms(erf, (19.2, 12.0), 32.0)
    @test largest(
        fit_parameters(g, coarse, COLLISION), fit_parameters(g, fine, COLLISION)) < 1e-11
    # an output grid of more than 1024 points is the grid of the data
    points = Ref(0)
    p = ScalarLawProblem(
        kdv; ics_function = (x, p) -> (points[] = length(x); (; u = one.(x))),
        xspan = (0.0, 2.0), xstep = 2 / 1500, timespan = (0.0, 1.0), timestep = 0.1)
    @test mass(p) ≈ 2
    @test points[] == 1500
    text = refusal(() -> fit_parameters(a, coarse, Float64[]), ArgumentError)
    @test text == "ArgumentError: fit_parameters: the family has no parameter"
end
