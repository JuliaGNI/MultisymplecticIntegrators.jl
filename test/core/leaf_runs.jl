# The runs of a scalar law on a leaf: the step against exact and independent solutions, the checks
# that end a run, and the diagnostics.

using GeometricIntegratorsBase: GeometricIntegrator
using GeometricSolutions: ReturnCode
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density
using Test

include("../helpers/leaf_families.jl")

run_law(p, m; kw...) = integrate(p, m; on_failure = :error, kw...)
drift(v) = maximum(abs, v ./ first(v) .- 1)

@testset "Translation" begin
    @testset "h = $h, $T" for (T, h) in ((Float64, 0.01), (Float64, 0.1), (Float64, 0.7), (
        Float64, 3.0), (Float32, 0.1))
        r = run_law(transport_problem(T; tend = 10h, step = h), transport_method(T))
        @test length(r.traces) == 10
        for (n, t) in enumerate(r.traces)
            @test largest(t.θ, T.(PULSE) .+ T(n * h) .* [1, 0, 1, 0]) <
                  (T == Float64 ? 1e-12 : 1e-5)
        end
        @test all(r.traces) do t
            keys(t) == (:θ, :energy, :momentum, :form) && eltype(t.θ) == T &&
                all(v -> v isa T, (t.energy, t.momentum, t.form))
        end
        @test eltype(r.stats.bounds) == T
        # the guess of each step is the solution: h θ̇⁰ in the first, and 2θₙ − θₙ₋₁ after it
        T == Float64 && @test all(r.stats.initial_residuals .< 1e-13)
        # ten steps of 0.1 are one period
        h == 0.1 && @test largest(r.solution.u[10], r.solution.u[0]) <
              (T == Float64 ? 1e-13 : 1e-4)
    end
end

@testset "One soliton" begin
    # the mass m = 24 and the width w = 1 move with the speed 4
    a, θ = Atoms(tanh, (24.0,), 32.0), [16.0, 1.0]
    r = run_law(leaf_law(kdv, a, θ, 32, 1, 0.1), LeafMethod(a, θ; nodes = 256))
    # m²/(6w) and m³/(45w²) − 2m²/(15w³)
    @test all(t -> abs(t.momentum - 96) < 1e-11, r.traces)
    @test all(t -> abs(t.energy - 230.4) < 1e-10, r.traces)
    @test abs(r.traces[10].θ[1] - 20) < 1e-11
end

@testset "The collision of two atoms" begin
    r = run_law(kdv_problem(), kdv_method())
    s = run_law(kdv_problem(Float32), kdv_method(Float32))
    @test length(r.traces) == length(s.traces) == 120
    @test drift([t.momentum for t in r.traces]) < 1e-13
    @test drift([t.energy for t in r.traces]) < 1e-3
    @test 0.2 < minimum(t.form for t in r.traces) < 0.4
    @test maximum(r.stats.iterations) ≤ 8
    @test drift([t.momentum for t in s.traces]) < 1e-5
    @test maximum(largest(a.θ, b.θ) for (a, b) in zip(r.traces, s.traces)) < 1e-3
end

# θ(2) of the reduced flow from `NEAR`, by 400 steps of the classical Runge–Kutta method on the
# reduced equation with integrals of its own, which 200 steps confirm to 1e-10.
const REDUCED = [13.0321900135784, 1.81215592652046, 16.1222796185772, 1.72190594426501]

@testset "The order" begin
    e = map((0.1, 0.05, 0.025)) do step
        r = run_law(kdv_problem(; tend = 2, step, θ = NEAR), kdv_method(; θ = NEAR))
        largest(r.traces[end].θ, REDUCED)
    end
    @test all(isapprox.(e, (1.09e-3, 2.72e-4, 6.8e-5); rtol = 0.05))
    @test 1.9 < log2(e[2] / e[3]) < 2.1
    # a second run of one integrator starts from the initial parameters
    int = GeometricIntegrator(kdv_problem(; tend = 1, θ = NEAR), kdv_method(; θ = NEAR))
    a, b = integrate(int), integrate(int)
    @test length(b.traces) == 10
    @test a.traces == b.traces
end

# the density −h runs the law backwards in time
backwards(u, uₓ, x, p) = -kdv(u, uₓ, x, p)

@testset "The symmetry of the step" begin
    a, m = sech_atoms(), kdv_method(; θ = NEAR)
    θ = Vector(run_law(kdv_problem(; tend = 1, θ = NEAR), m).traces[end].θ)
    # the distance from the start after a run back to it
    function back(step)
        r = run_law(leaf_law(backwards, a, θ, 32, 1, step), LeafMethod(a, θ; nodes = 256))
        return largest(r.traces[end].θ, NEAR)
    end
    @test back(0.1) < 1e-12
    # the control: steps of another length do not retrace the run
    @test back(0.2) > 1e-4
end

# Pairs of sech² atoms with free s₁, w₁, s₂, m₁, a fixed w₂ = 1.8 and the total mass 31.2. At the
# widths and masses of the start the form is singular at the distance 1.1411.
struct Cross{K} <: LeafAnsatz
    L::Float64
end
one_atom(s, w, m, L, x) = m * periodic_sum(tanh, x, s, w, L) / 2
function one_pair(θ, i, L, x)
    return one_atom(θ[i], θ[i + 1], θ[i + 3], L, x) +
           one_atom(θ[i + 2], 1.8, 31.2 - θ[i + 3], L, x)
end
MultisymplecticIntegrators.primitive(q::Cross{1}, θ, x) = one_pair(θ, 1, q.L, x)
function MultisymplecticIntegrators.primitive(q::Cross{2}, θ, x)
    return one_pair(θ, 1, q.L, x) + one_pair(θ, 5, q.L, x)
end
# Backwards in time the atoms separate.
const CROSS = [9.0, 1.0, 10.05, 12.0]
const TWICE = [CROSS; CROSS .+ [24, 0, 24, 0]]
cross_problem(a, θ, n) = leaf_law(backwards, a, θ, a.L, 0.24, 0.002; n)

@testset "The crossing of a singular form" begin
    for (a, θ, n, words) in ((Cross{1}(32.0), CROSS, 256, "crosses 1 singular form."),
        (Cross{2}(48.0), TWICE, 384, "crosses 2 singular forms."))
        p, m = cross_problem(a, θ, n), LeafMethod(a, θ; nodes = n)
        text = refusal(() -> run_law(p, m), ErrorException)
        @test startswith(text, "The run stops at timestep n=102: at θ = ")
        @test occursin(words, text)
        r = @test_logs (:warn, r"n=102: .*valid up to n=101") integrate(p, m)
        @test length(r.traces) == 101
        # no test of `form` alone ends the run
        @test minimum(t.form for t in r.traces) > 1e-4
    end
end

@testset "The end of a run under `:warn`" begin
    a = Cross{1}(32.0)
    p = cross_problem(a, CROSS, 256)
    r = @test_logs (:warn, r"singular form") integrate(p, LeafMethod(a, CROSS; nodes = 256))
    @test length(r.traces) == 101
    @test all(entries -> length(entries) == 101, r.stats)
    @test r.solution.retcode == ReturnCode.Unstable
    @test r.solution.stats.naccept == 101
    @test largest(r.solution.u[101], density.(Ref(a), Ref(r.traces[101].θ), xgrid(p))) <
          1e-12
    @test all(iszero, r.solution.u[102])
end

@testset "The nodes and the step size in the collision" begin
    # 80 nodes resolve the atoms at the start, and not the narrower one in the collision
    m = kdv_method(; nodes = 80)
    @test GeometricIntegrator(kdv_problem(), m) isa GeometricIntegrator
    text = refusal(() -> run_law(kdv_problem(), m), ErrorException)
    @test startswith(text, "The run stops at timestep n=")
    @test occursin("80 nodes do not resolve", text) && occursin("more nodes", text)
    @test !occursin("total mass", text) && !occursin("crosses", text)
    # a step of 1 converges to a width below zero
    text = refusal(
        () -> run_law(kdv_problem(; tend = 16, step = 1), kdv_method()), ErrorException)
    @test startswith(text, "The run stops at timestep n=9:")
    @test occursin("not finite", text) && !occursin("more nodes", text)
end

@testset "The units of the form" begin
    function form(length, amplitude)
        a = Atoms(erf, length * amplitude .* (0.07, 0.03), length)
        θ = length .* PULSE
        p = leaf_law((u, uₓ, x, q) -> u^2 / 2, a, θ, length, length, length / 2; n = 100)
        return run_law(p, LeafMethod(a, θ; nodes = 128)).traces[1].form
    end
    f = form(1.0, 1.0)
    for (length, amplitude) in ((1000.0, 1.0), (0.001, 1.0), (1.0, 7.0))
        @test form(length, amplitude)≈f rtol=1e-10
    end
end

@testset "A step that does not converge" begin
    p, m = kdv_problem(; tend = 2, step = 0.2, θ = NEAR), kdv_method(; θ = NEAR)
    r = @test_logs min_level=Base.CoreLogging.Error integrate(p, m; max_iterations = 1)
    @test length(r.traces) == 10
    @test count(!, r.stats.converged) > 0
    @test r.solution.retcode == ReturnCode.MaxIters
    # the correction follows a solve that has not converged too
    @test drift([t.momentum for t in r.traces]) < 1e-6
    text = refusal(() -> run_law(p, m; max_iterations = 1), ErrorException)
    @test occursin("n=1:", text)
end

@testset "Another exception out of a step" begin
    armed = Ref(false)
    h(u, uₓ, x, p) = armed[] ? throw(DomainError(plain(x), "the user's own")) : u^2 / 2
    plain(x) = MultisymplecticIntegrators.plain_value(x)
    a = gauss_atoms()
    int = GeometricIntegrator(leaf_law(h, a, PULSE, 1, 1, 0.1), transport_method())
    armed[] = true
    @test_throws DomainError integrate(int; on_failure = :warn)
end

@testset "Non-finite energy at the end of a step" begin
    # h is finite on the solver's dual-valued calls and returns NaN on the plain Float64 call in
    # `update!`, isolating the post-step finiteness guard on `leaf_energy`.
    armed = Ref(false)
    h(u, uₓ, x, p) = (armed[] && u isa Float64) ? NaN : u^2 / 2
    a = gauss_atoms()
    int = GeometricIntegrator(leaf_law(h, a, PULSE, 1, 0.2, 0.1), transport_method())
    armed[] = true
    r = @test_logs (:warn, r"the energy or the momentum is not finite") integrate(
        int; on_failure = :warn)
    @test r.solution.retcode == ReturnCode.Unstable
    @test isempty(r.traces)
    text = refusal(() -> integrate(int; on_failure = :error), ErrorException)
    @test occursin("the energy or the momentum is not finite", text)
end

@testset "The diagnostics" begin
    p, m = kdv_problem(; tend = 2, θ = NEAR), kdv_method(; θ = NEAR)
    r = run_law(p, m)
    H, J = [t.energy for t in r.traces], [t.momentum for t in r.traces]
    e, j = energy_error(p, m, r.traces), momentum_error(p, m, r.traces)
    @test length(e) == length(j) == 20
    @test e[1] == j[1] == 0
    @test e ≈ abs.(H ./ H[1] .- 1)
    @test largest(j, abs.(J ./ J[1] .- 1)) < 1e-15
    @test maximum(e) > 1e-8
    @test maximum(j) < 1e-13
    # a magnitude: a deviation of either sign is positive
    traces = [(; energy = 2.0, momentum = -4.0), (; energy = 1.0, momentum = -5.0)]
    @test energy_error(p, m, traces) == [0, 0.5]
    @test momentum_error(p, m, traces) == [0, 0.25]
    for (f, word) in ((energy_error, "energy"), (momentum_error, "momentum"))
        text = refusal(() -> f(p, m, empty(r.traces)), ArgumentError)
        @test text == "ArgumentError: the run stored no trace, so it has no $word"
    end
end
