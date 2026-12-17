# The moving-atom ansatz on the method of lines: its constructor and the method's refusals, the
# checks in the element type of the problem, the uniform rule and the periodicity of the Gaussian
# atoms, the start check on the exact collapses and on a near overlap, the trace's midpoint
# parameters and the equilibrated mass of the overlap monitor, the fit, two moving Gaussian
# wavepackets (C2) and an adaptive breather (C3), the anchor's block, the Pareto record with an
# equal-DOF baseline, and inference and JET.

using AbstractNeuralNetworks: Linear, NestedSymbolicChain
import ForwardDiff
using GeometricBase: ntime, parameters
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, init, nlsolution,
                                residual!, solve!, solve_step!, solutionstep
using GeometricSolutions: GeometricSolution
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: step_action, xgrid
using SimpleSplines: Periodic
using Test

include("../helpers/testsetup.jl")
include("../helpers/quality_cases.jl")

const MSI = MultisymplecticIntegrators

# A refusal with its exception type and its whole message matched by an anchored pattern.
function refuses(f, ::Type{E}, pattern::Regex) where {E}
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa E && occursin(pattern, err.msg)
end

# The whole message of the start check of the moving-atom ansatz, at nullity n.
function gauge(n)
    Regex("^the tangent map ∂u/∂θ at the initial parameters has nullity $(n) at " *
          "the nodes of the rule: a gauge of the moving-atom ansatz\$")
end

build(problem, method) = () -> cache(GeometricIntegrator(problem, method))

# The field of the ansatz at one point, read through the seam that the method of lines reads.
field(ansatz, θ, x, span) = first(MSI.nested_field(ansatz, θ, x, span))

# C2's start: amplitudes, centres and widths of two Gaussian atoms.
const PULSE_θ = [0.5, 0.5, 0.35, 0.65, 0.14, 0.14]

"""
    pulse_problem(T; timespan = (0, 0.2), xspan = (0, 1), v_nan = nothing)

C2: a periodic pulse of the wave equation `½v² − ½w²` on `xspan`, the d'Alembert
solution `u(t, x) = ½(f(x − t − 0.15) + f(x + t + 0.15))` with
`f(ξ) = exp(−sin²(π(ξ − 0.5))/0.14²)`, `h = 0.02`, `xstep = 1/96`. With `v_nan = x₀`, the initial
`v` is `NaN` at the point `x₀`.
"""
function pulse_problem(::Type{T}; timespan = (0, 0.2), xspan = (0, 1),
        v_nan = nothing) where {T}
    wd, off, half = T(0.14), T(0.15), T(0.5)
    F(ξ) = exp(-sin(T(π) * (ξ - half))^2 / wd^2)
    Fp(ξ) = -2 * T(π) * sin(T(π) * (ξ - half)) * cos(T(π) * (ξ - half)) / wd^2 * F(ξ)
    U(t, x) = (F(x - t - off) + F(x + t + off)) / 2
    V(t, x) = (-Fp(x - t - off) + Fp(x + t + off)) / 2
    W(t, x) = (Fp(x - t - off) + Fp(x + t + off)) / 2
    V0(x) = v_nan !== nothing && x == v_nan ? T(NaN) : V(zero(T), x)
    sols = (u = (t, x, p) -> U.(t, x), v = (t, x, p) -> V.(t, x), w = (t, x, p) -> W.(t, x))
    ics = (x, p) -> (u = reshape(U.(zero(T), x), :, 1), v = reshape(V0.(x), :, 1),
        w = reshape(W.(zero(T), x), :, 1))
    a, b = T(xspan[1]), T(xspan[2])
    side(t, x) = (u = [U(t, x)], v = [V(t, x)], w = [W(t, x)])
    bcs = (t, p) -> (left = side(t, a), right = side(t, b))
    return LagrangianPDEProblem(Wave.density(params = (c = one(T),));
        ics_function = ics, bcs_function = bcs, solutions = sols,
        timespan = (T(timespan[1]), T(timespan[2])), timestep = T(0.02), xspan = (a, b),
        xstep = T(1 / 96))
end

# C3's breather: ω = 0.6, η = 0.8, t0 = 0.5.
const BREATHER = (ω = 0.6, η = 0.8, t0 = 0.5)

"""
    breather_problem(T)

C3: the sine-Gordon breather `u = 4 atan((η/ω) sin(ω(t + t0)) / cosh(η x))` of the
density `½(v² − w²) − (1 − cos u)` on `(−15, 15)`, `xstep = 30/160`, `h = 0.05`, 100 steps.
"""
function breather_problem(::Type{T}) where {T}
    ω, η, t0 = T(BREATHER.ω), T(BREATHER.η), T(BREATHER.t0)
    g(t, x) = (η / ω) * sin(ω * (t + t0)) / cosh(η * x)
    gt(t, x) = η * cos(ω * (t + t0)) / cosh(η * x)
    gx(t, x) = -g(t, x) * η * tanh(η * x)
    U(t, x) = 4 * atan(g(t, x))
    V(t, x) = 4 * gt(t, x) / (1 + g(t, x)^2)
    W(t, x) = 4 * gx(t, x) / (1 + g(t, x)^2)
    sols = (u = (t, x, p) -> U.(t, x), v = (t, x, p) -> V.(t, x), w = (t, x, p) -> W.(t, x))
    ics = (x, p) -> (u = reshape(U.(zero(T), x), :, 1), v = reshape(V.(zero(T), x), :, 1),
        w = reshape(W.(zero(T), x), :, 1))
    side(t, x) = (u = [U(t, x)], v = [V(t, x)], w = [W(t, x)])
    bcs = (t, p) -> (left = side(t, T(-15)), right = side(t, T(15)))
    return LagrangianPDEProblem(
        SineGordon.density(params = (c = one(T), velocity = zero(T)));
        ics_function = ics, bcs_function = bcs, solutions = sols,
        timespan = (zero(T), T(5)), timestep = T(0.05), xspan = (T(-15), T(15)),
        xstep = T(30 / 160))
end

pulse_ansatz() = MovingAtomAnsatz(:gaussian; atoms = 2, nq = 96)
breather_ansatz() = MovingAtomAnsatz(:breather; nq = 160)
pulse_method(T) = MethodOfLines(pulse_ansatz(), T.(PULSE_θ))
function breather_start(::Type{T}) where {T}
    ω, η, t0 = T(BREATHER.ω), T(BREATHER.η), T(BREATHER.t0)
    return [(η / ω) * sin(ω * t0), η]
end
breather_method(T) = MethodOfLines(breather_ansatz(), breather_start(T))

"""
    relative_error(problem, result)

The relative discrete L² error of the last stored `u` against the problem's exact solution at the
points of `xgrid`.
"""
function relative_error(problem, result)
    nodes = collect(xgrid(problem))
    exact = problem.solutions.u(result.solution.t[end], nodes, problem.params)
    return norm(result.solution.u[end] .- exact) / norm(exact)
end

"""
    step_map(problem, method)

The step map `(θₙ, pₙ) ↦ (θₙ₊₁, pₙ₊₁)` of the method's first step, by the integrator's own solve
of the step equation from the guess `θₙ + h θ̇⁰`, with `pₙ₊₁ = ∂S/∂θₙ₊₁` by ForwardDiff on
`step_action`; and the start `(θ⁰, p₀)` of the run.
"""
function step_map(problem, method)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    sol = current(solutionstep(int, GeometricSolution(problem)[0]))
    ps = parameters(gproblem(int))
    T = eltype(c.θ)
    h = problem.timestep
    tm = first(problem.timespan) + h / 2
    θ̇0 = copy(c.θ̇0)
    flow = function (q, p)
        copyto!(c.θ, q)
        copyto!(c.p, p)
        x = nlsolution(int)
        x .= q .+ h .* θ̇0
        solve_step!(int, sol, ps)
        q1 = copy(x)
        p1 = ForwardDiff.gradient(θ -> step_action(method, problem, q, θ, tm), q1)
        return q1, convert(Vector{T}, p1)
    end
    return flow, copy(c.θ0), copy(c.p0)
end

"""
    run_history(problem, method)

The run of the method on the problem, with the parameters `θₙ` of every step, the start included,
and a copy of the trace of every step, both read from the cache after each step; and the cache.
"""
function run_history(problem, method)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    θs, traces = [copy(c.θ0)], []
    solve!(init(GeometricSolution(problem), int, 1, ntime(problem);
        callback = (run, n, status) -> (push!(θs, copy(c.θ));
            push!(traces, deepcopy(MSI.top_trace(c))))))
    return θs, traces, c
end

# The ratio of the extreme singular values of a symmetric positive semidefinite matrix.
ratio(m) = (s = MSI.legendre_nondegeneracy(m); s.smin / s.smax)

# Whether every floating-point field of a named tuple has the type `T`.
function floats_of_type(x::NamedTuple, ::Type{T}) where {T}
    all(v -> !(v isa AbstractFloat) || v isa T, values(x))
end

# The runs of C2 and C3, recorded by their testsets for the Pareto record.
const RUNS = Dict{Tuple{String, DataType}, NamedTuple}()

@testset "The constructor" begin
    @test refuses(() -> MovingAtomAnsatz(:other; nq = 8), ArgumentError,
        r"^kind must be :gaussian or :breather, got :other$")
    @test refuses(() -> MovingAtomAnsatz(:gaussian; atoms = 0, nq = 8), ArgumentError,
        r"^atoms must be an integer of at least 1, got 0$")
    @test refuses(() -> MovingAtomAnsatz(:gaussian; atoms = true, nq = 8), ArgumentError,
        r"^atoms must be an integer of at least 1, got true$")
    @test refuses(() -> MovingAtomAnsatz(:gaussian; atoms = 2, nq = 5), ArgumentError,
        r"^nq must be an integer of at least the number of parameters 6, got 5$")
    @test refuses(() -> MovingAtomAnsatz(:gaussian; atoms = 2, nq = true), ArgumentError,
        r"^nq must be an integer of at least the number of parameters 6, got true$")
    @test refuses(() -> MovingAtomAnsatz(:breather; nq = 1), ArgumentError,
        r"^nq must be an integer of at least the number of parameters 2, got 1$")
    # the least nq of each kind constructs: n = 3K or 2
    @testset "$kind, atoms = $atoms, nq = $nq" for (kind, atoms, nq, n) in (
        (:gaussian, 1, 3, 3), (:gaussian, 2, 6, 6), (:breather, 1, 2, 2))
        ansatz = MovingAtomAnsatz(kind; atoms, nq)
        @test ansatz isa MovingAtomAnsatz
        @test MSI.atom_parameters(ansatz) == n
    end
    # the breather does not read atoms
    @test MSI.atom_parameters(MovingAtomAnsatz(:breather; atoms = 0, nq = 2)) == 2
    # the upper bounds, before the conversion to Int: 3K must not wrap
    atoms_max = typemax(Int) ÷ 3
    @test refuses(() -> MovingAtomAnsatz(:gaussian; atoms = atoms_max + 1, nq = 8),
        ArgumentError,
        r"^atoms must be at most 3074457345618258602, got 3074457345618258603$")
    @test refuses(
        () -> MovingAtomAnsatz(:gaussian; atoms = big(2)^70, nq = 8), ArgumentError,
        r"^atoms must be at most 3074457345618258602, got 1180591620717411303424$")
    @test refuses(
        () -> MovingAtomAnsatz(:gaussian; atoms = atoms_max, nq = 8), ArgumentError,
        r"^nq must be an integer of at least the number of parameters 9223372036854775806, got 8$")
    @test refuses(
        () -> MovingAtomAnsatz(:gaussian; atoms = 2, nq = big(2)^70), ArgumentError,
        r"^nq must be at most 9223372036854775807, got 1180591620717411303424$")
    @test MovingAtomAnsatz(:gaussian; atoms = 2, nq = typemax(Int)).nq == typemax(Int)
    wide = MovingAtomAnsatz(:gaussian; atoms = big(2), nq = big(6))
    @test wide.atoms === 2 && wide.nq === 6
    # the type's own constructor checks as the keyword constructor does
    @test refuses(() -> MovingAtomAnsatz{:gaussian}(0, 6), ArgumentError,
        r"^atoms must be an integer of at least 1, got 0$")
    @test refuses(() -> MovingAtomAnsatz{:gaussian}(2, 5), ArgumentError,
        r"^nq must be an integer of at least the number of parameters 6, got 5$")
    @test refuses(() -> MovingAtomAnsatz{:other}(1, 8), ArgumentError,
        r"^kind must be :gaussian or :breather, got :other$")
    @test MovingAtomAnsatz{:breather}(0, 2).atoms == 1
    # the anchor's block: the centres and the widths of the Gaussian atoms, both parameters of the
    # breather
    @test MethodOfLines(pulse_ansatz(), PULSE_θ).nonlinear == 3:6
    @test MethodOfLines(breather_ansatz(), [0.5, 0.8]).nonlinear == 1:2
end

@testset "The parameters" begin
    ansatz = pulse_ansatz()
    @testset "length $(length(θ))" for θ in (zeros(5), Float64[], Any[])
        @test refuses(() -> MethodOfLines(ansatz, θ), ArgumentError,
            Regex("^the moving-atom ansatz has 6 parameters, got $(length(θ))\$"))
    end
    # a literal [true, 0.5, …] promotes to Float64, so the Bool comes in a container of Any
    @test refuses(() -> MethodOfLines(ansatz, Any[true, 0.5, 0.35, 0.65, 0.14, 0.14]),
        ArgumentError,
        r"^the parameters must be real numbers other than Bool, got Any\[true, 0\.5, 0\.35, 0\.65, 0\.14, 0\.14\]$")
    @test refuses(() -> MethodOfLines(ansatz, Any[0.5, 0.5, 0.35, 0.65, 0.14, "w"]),
        ArgumentError,
        r"^the parameters must be real numbers other than Bool, got Any\[0\.5, 0\.5, 0\.35, 0\.65, 0\.14, \"w\"\]$")
    @test refuses(() -> MethodOfLines(ansatz, [0.5, 0.5, NaN, 0.65, 0.14, 0.14]),
        ArgumentError, r"^the parameters must be finite, got \[0\.5, 0\.5, NaN, 0\.65, 0\.14, 0\.14\]$")
    @test refuses(() -> MethodOfLines(ansatz, [Inf, 0.5, 0.35, 0.65, 0.14, 0.14]),
        ArgumentError, r"^the parameters must be finite, got \[Inf, 0\.5, 0\.35, 0\.65, 0\.14, 0\.14\]$")
    @test refuses(() -> MethodOfLines(ansatz, [0.5, 0.5, 0.35, 0.65, 0.14, 0]),
        ArgumentError, r"^the widths must be positive, got \[0\.14, 0\.0\]$")
    @test refuses(() -> MethodOfLines(ansatz, [0.5, 0.5, 0.35, 0.65, 0.14, -0.14]),
        ArgumentError, r"^the widths must be positive, got \[0\.14, -0\.14\]$")
    @test refuses(() -> MethodOfLines(breather_ansatz(), [0.5, 0]), ArgumentError,
        r"^η must be positive, got 0\.0$")
    @test refuses(() -> MethodOfLines(breather_ansatz(), [0.5, -0.8]), ArgumentError,
        r"^η must be positive, got -0\.8$")
    # the containers that hold real numbers construct, and the method stores Float64
    stored = MethodOfLines(ansatz, PULSE_θ).parameters
    @test stored isa Vector{Float64}
    @test stored == PULSE_θ
    @test MethodOfLines(ansatz, Vector{Any}(PULSE_θ)).parameters == stored
    @test MethodOfLines(ansatz, Vector{Real}(PULSE_θ)).parameters == stored
    integers = MethodOfLines(ansatz, [1, 1, 0, 1, 1, 1]).parameters
    @test integers isa Vector{Float64}
    @test integers == Float64[1, 1, 0, 1, 1, 1]
    # the anchor's checks are those of the nested symbolic ansatz
    @test refuses(() -> MethodOfLines(ansatz, PULSE_θ; μ = -1), ArgumentError,
        r"^μ must be finite and non-negative, got -1$")
    @test refuses(() -> MethodOfLines(ansatz, PULSE_θ; anchor = :mass), ArgumentError,
        r"^anchor must be :kinetic or :positional, got :mass$")
end

@testset "The checks in T and the components, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    tiny = MethodOfLines(pulse_ansatz(), [0.5, 0.5, 0.35, 0.65, 1e-46, 0.14];
        gauge_check = false)
    if T === Float32
        # 1e-46 is a positive Float64 and zero in Float32
        @test refuses(build(problem, tiny), ArgumentError,
            r"^the widths must be positive in Float32, got Float32\[0\.0, 0\.14\]$")
    else
        @test build(problem, tiny)() isa MSI.MethodOfLinesCache{Float64}
    end
    # a parameter beyond floatmax(Float32) is finite in Float64 alone
    huge = MethodOfLines(pulse_ansatz(), [1e39, 0.5, 0.35, 0.65, 0.14, 0.14];
        gauge_check = false)
    if T === Float32
        @test refuses(build(problem, huge), ArgumentError,
            r"^the parameters must be finite in Float32, got Float32\[Inf, 0\.5, 0\.35, 0\.65, 0\.14, 0\.14\]$")
    end
    flat = MethodOfLines(breather_ansatz(), [0.5, 1e-46]; gauge_check = false)
    if T === Float32
        @test refuses(build(breather_problem(T), flat), ArgumentError,
            r"^η must be positive in Float32, got 0\.0$")
    end
    @test refuses(
        build(SineGordon.problem(T = T, D = 2), pulse_method(T)), DimensionMismatch,
        r"^the moving-atom ansatz has 1 component and the problem 2$")
end

# A problem on the span (0.5, 2), of length 1.5, for the rule and the field.
function span_problem(T)
    Wave.problem(T = T, xspan = (T(0.5), T(2)), timespan = (zero(T), T(0.2)),
        timestep = T(0.1), xstep = T(0.05))
end

@testset "The rule, T = $T" for T in (Float64, Float32)
    problem = span_problem(T)
    nodes, weights = MSI.nested_quadrature(MovingAtomAnsatz(:gaussian; atoms = 1, nq = 7),
        problem)
    L = T(1.5)
    @test nodes isa Vector{T}
    @test weights isa Vector{T}
    @test length(nodes) == 7
    @test maximum(abs, nodes .- (T(0.5) .+ L .* (0:6) ./ 7)) ≤ 8 * eps(T) * L
    @test maximum(abs, weights .- L / 7) ≤ 8 * eps(T) * L
    @test abs(sum(weights) - L) ≤ 8 * eps(T) * L
end

@testset "The periodicity of the Gaussian atoms, T = $T" for T in (Float64, Float32)
    problem = span_problem(T)
    ansatz = pulse_ansatz()
    nodes, _ = MSI.nested_quadrature(ansatz, problem)
    span = problem.xspan
    θ = T.(PULSE_θ)
    shifted(s) = (ϑ = copy(θ); ϑ[3] += T(s); ϑ)
    u = [field(ansatz, θ, x, span) for x in nodes]
    u_period = [field(ansatz, shifted(1.5), x, span) for x in nodes]
    u_half = [field(ansatz, shifted(0.75), x, span) for x in nodes]
    @test u isa Vector{T}
    # the rounding of the argument π(x − x₁)/L, of order eps(T) (|x| + |x₁|), reaches u through
    # the slope of the narrow atom: the bound is 8 eps(T) (max|u| + L max|∂ₓu|). Measured: 10.6
    # (Float64) and 12.6 (Float32) times eps(T) max|u|, 15.1 and 12.7 times below the bound; the
    # mutants that drop the sine or set L = 1 change u by 1.0 max|u|, against a bound of
    # 3.6e-14 max|u| (Float64) and 1.9e-5 max|u| (Float32)
    slope = maximum(x -> abs(ForwardDiff.derivative(y -> field(ansatz, θ, y, span), x)), nodes)
    bound = 8 * eps(T) * (maximum(abs, u) + T(1.5) * slope)
    @test maximum(abs, u .- u_period) ≤ bound
    @test maximum(abs, u .- u_half) > bound
end

@testset "The negative controls, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    coincident = T[0.5, 0.5, 0.5, 0.5, 0.14, 0.14]
    narrow = T.(PULSE_θ)
    narrow[5] *= T(3e-8)
    @testset "$name" for (name, θ, n) in (
        ("coincident atoms", coincident, 3),
        ("a₂ = 0", T[0.5, 0, 0.35, 0.65, 0.14, 0.14], 2),
        ("w₁ × 3e-8", narrow, 3))
        @test refuses(build(problem, MethodOfLines(pulse_ansatz(), θ)), ArgumentError,
            gauge(n))
    end
    @test refuses(build(breather_problem(T), MethodOfLines(breather_ansatz(), T[0, 0.8])),
        ArgumentError, gauge(1))
    # the overlap control: the mass of coincident atoms has lost rank
    monitor = MSI.legendre_nondegeneracy(MSI.atom_mass(pulse_ansatz(), problem, coincident))
    @test !monitor.nondegenerate
    T === Float64 && @test monitor.smin / monitor.smax < 1e-14
    # the chain's own noun stays
    layer = LinearLayer.problem(T = T, timespan = (zero(T), one(T)), timestep = T(0.05))
    scaling = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(1, 1), Linear(1, 1));
        ncells = 4)
    @test refuses(build(layer, MethodOfLines(scaling, [0.5, 2.0])), ArgumentError,
        r"^the tangent map ∂u/∂θ at the initial parameters has nullity 1 at the nodes of the rule: a gauge of the chain$")
end

@testset "The torture test: a near overlap, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    @testset "separation $d" for d in (0.02, 1e-4)
        θ = T[0.5, 0.5, 0.5 - d / 2, 0.5 + d / 2, 0.14, 0.14]
        @test build(problem, MethodOfLines(pulse_ansatz(), θ))() isa
              MSI.MethodOfLinesCache{T}
    end
    θ = T[0.5, 0.5, 0.49, 0.51, 0.14, 0.14]
    monitor = MSI.legendre_nondegeneracy(MSI.atom_mass(pulse_ansatz(), problem, θ))
    @test monitor.cond > 1e6
end

@testset "The trace's θ, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    ansatz = pulse_ansatz()
    θs, traces, c = run_history(problem, pulse_method(T))
    @test length(traces) == 10
    nodes = c.nodes
    span = problem.xspan
    @testset "step $n" for n in eachindex(traces)
        θm = traces[n].θ
        @test θm isa Vector{T}
        midpoint = (θs[n] .+ θs[n + 1]) ./ 2
        @test maximum(abs, θm .- midpoint) ≤ 8 * eps(T) * maximum(abs, midpoint)
        u = [field(ansatz, θm, x, span) for x in nodes]
        @test maximum(abs, u .- traces[n].u) ≤ 8 * eps(T) * maximum(abs, u)
    end
end

@testset "Reset and the trace of a new cache, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    int = GeometricIntegrator(problem, pulse_method(T))
    c = cache(int)
    solve!(init(GeometricSolution(problem), int, 1, 1))
    @test any(!iszero, MSI.top_trace(c).θ)
    MSI.reset!(c)
    fresh = cache(GeometricIntegrator(problem, pulse_method(T)))
    @test MSI.top_trace(c) == MSI.top_trace(fresh)
    @test MSI.top_trace(fresh).θ == zeros(T, 6)
    @test (@inferred MSI.top_trace(fresh)) isa NamedTuple{(:u, :v, :w, :anchor, :θ)}
end

# The equilibrated mass from the tangent map `J` at the nodes of the rule, with its weights `w`.
function equilibrated(J, w)
    J̃ = J .* sqrt.(w)
    for j in axes(J̃, 2)
        c = norm(view(J̃, :, j))
        iszero(c) || (J̃[:, j] ./= c)
    end
    return J̃' * J̃
end

# The closed-form tangent map of Gaussian atoms, `θ = (a, x, w)`, at the nodes, on a span of
# length `L`.
function gaussian_tangent(θ, nodes, L)
    K = length(θ) ÷ 3
    J = zeros(eltype(θ), length(nodes), 3K)
    for k in 1:K
        a, xk, w = θ[k], θ[K + k], θ[2K + k]
        for (r, x) in enumerate(nodes)
            φ = eltype(θ)(π) * (x - xk) / L
            e = exp(-sin(φ)^2 / w^2)
            J[r, k] = e
            J[r, K + k] = a * e * 2 * sin(φ) * cos(φ) * eltype(θ)(π) / (L * w^2)
            J[r, 2K + k] = a * e * 2 * sin(φ)^2 / w^3
        end
    end
    return J
end

# The closed-form tangent map of the breather, `θ = (A, η)`, at the nodes.
function breather_tangent(θ, nodes)
    A, η = θ
    d = [cosh(η * x)^2 + A^2 for x in nodes]
    return hcat(4 .* cosh.(η .* nodes) ./ d, -4 .* A .* nodes .* sinh.(η .* nodes) ./ d)
end

@testset "The equilibrated mass, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    ansatz = pulse_ansatz()
    M = MSI.atom_mass(ansatz, problem, T.(PULSE_θ))
    @test M isa Matrix{T}
    @test all(isfinite, M)
    @test maximum(abs, [M[j, j] for j in 1:6] .- 1) ≤ 8 * eps(T)
    # against the closed-form tangent map: each entry of either mass is a dot product of two unit
    # columns of length nq = 96, rounded by at most nq eps(T)/2 to first order, plus a few eps(T)
    # from the entries of the columns, below nq eps(T); so the two differ by at most 2 nq eps(T),
    # measured 1.0 (Float64) and 1.5 (Float32) eps(T). By Weyl's inequality each singular value
    # moves by at most n times that, n = 6 parameters, and the largest is at least 1, the mean of
    # the unit diagonal, so the ratio moves by at most 2n · 2 nq eps(T)
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    reference = equilibrated(gaussian_tangent(T.(PULSE_θ), nodes, one(T)), weights)
    entrywise = 2 * 96 * eps(T)
    @test maximum(abs, M .- reference) ≤ entrywise
    monitor = MSI.legendre_nondegeneracy(M)
    @test monitor.nondegenerate
    @test isapprox(monitor.smin / monitor.smax, ratio(reference); atol = 12 * entrywise)
    # at a₂ = 0 the columns of x₂ and w₂ vanish and stay zero
    Z = MSI.atom_mass(ansatz, problem, T[0.5, 0, 0.35, 0.65, 0.14, 0.14])
    @test Z isa Matrix{T}
    @test all(isfinite, Z)
    @test all(iszero, Z[[4, 6], :]) && all(iszero, Z[:, [4, 6]])
    @test maximum(abs, [Z[j, j] for j in (1, 2, 3, 5)] .- 1) ≤ 8 * eps(T)
    @test !MSI.legendre_nondegeneracy(Z).nondegenerate
    @test refuses(
        () -> MSI.atom_mass(ansatz, problem, T[0.5, 0.5, 0.35, 0.65, 0.14, 0.14, 1]),
        DimensionMismatch, r"^θ has 7 entries and the moving-atom ansatz 6 parameters$")
    # the breather against its closed-form tangent map, by the same bounds with nq = 160 and
    # n = 2; measured 0.5 (Float64) and 1.0 (Float32) eps(T)
    b_problem = breather_problem(T)
    b_nodes, b_weights = MSI.nested_quadrature(breather_ansatz(), b_problem)
    breather = MSI.atom_mass(breather_ansatz(), b_problem, breather_start(T))
    b_reference = equilibrated(breather_tangent(breather_start(T), b_nodes), b_weights)
    @test maximum(abs, breather .- b_reference) ≤ 2 * 160 * eps(T)
    @test isapprox(ratio(breather), ratio(b_reference); atol = 4 * 2 * 160 * eps(T))
end

@testset "The scale rows, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    ansatz = pulse_ansatz()
    unscaled = ratio(MSI.atom_mass(ansatz, problem, T.(PULSE_θ)))
    @testset "amplitudes × $s" for s in (1e8 / 3, 3e-8)
        θ = T.(PULSE_θ)
        θ[1:2] .*= T(s)
        @test build(problem, MethodOfLines(ansatz, θ))() isa MSI.MethodOfLinesCache{T}
        @test isapprox(ratio(MSI.atom_mass(ansatz, problem, θ)), unscaled; rtol = 1e-5)
    end
    wide = T.(PULSE_θ)
    wide[5] *= T(1e8 / 3)
    @test build(problem, MethodOfLines(ansatz, wide))() isa MSI.MethodOfLinesCache{T}
    r = ratio(MSI.atom_mass(ansatz, problem, wide))
    @test isfinite(r) && r > 0
    narrow = T.(PULSE_θ)
    narrow[5] *= T(3e-8)
    @test refuses(build(problem, MethodOfLines(ansatz, narrow)), ArgumentError, gauge(3))
end

@testset "The fit, T = $T" for T in (Float64, Float32)
    pulse = pulse_problem(T)
    θ⁰ = T.(PULSE_θ)
    start = θ⁰ .+ T[0.05, -0.05, 0.02, -0.02, 0.01, 0.01]
    θ = fit_parameters(pulse_ansatz(), pulse, start)
    @test θ isa Vector{T}
    @test maximum(abs, θ .- θ⁰) ≤ 64 * eps(T) * maximum(abs, θ⁰)
    # from zero amplitudes the projection over the amplitudes reaches θ⁰; a Gauss–Newton on all
    # six parameters stops at an error of 0.28 (measured)
    far = fit_parameters(pulse_ansatz(), pulse, T[0, 0, 0.3, 0.7, 0.14, 0.14])
    @test far isa Vector{T}
    @test maximum(abs, far .- θ⁰) ≤ 64 * eps(T) * maximum(abs, θ⁰)
    breather = breather_problem(T)
    b⁰ = breather_start(T)
    b = fit_parameters(breather_ansatz(), breather, [T(1.1) * b⁰[1], T(0.9) * b⁰[2]])
    @test b isa Vector{T}
    @test maximum(abs, b .- b⁰) ≤ 64 * eps(T) * maximum(abs, b⁰)
    @test refuses(() -> fit_parameters(pulse_ansatz(), pulse, θ⁰[1:5]), DimensionMismatch,
        r"^start has 5 entries and the moving-atom ansatz 6 parameters$")
    @test refuses(
        () -> fit_parameters(pulse_ansatz(), SineGordon.problem(T = T, D = 2), θ⁰),
        DimensionMismatch, r"^the moving-atom ansatz has 1 component and the problem 2$")
end

@testset "The fit of a non-finite initial u, T = $T" for T in (Float64, Float32)
    pulse = pulse_problem(T)
    nodes, _ = MSI.nested_quadrature(pulse_ansatz(), pulse)
    @testset "$bad at node $i" for (bad, i) in ((T(NaN), 5), (T(Inf), 9))
        x₀ = nodes[i]
        broken = LagrangianPDEProblem(pulse.density;
            ics_function = (x, p) -> (s = pulse.ics_function(x, p);
                merge(s, (u = ifelse.(x .== x₀, bad, s.u),))),
            bcs_function = pulse.bcs_function, timespan = pulse.timespan,
            timestep = pulse.timestep, xspan = pulse.xspan, xstep = pulse.xstep,
            params = pulse.params)
        message = Regex("^the initial u is not finite at the node x = " *
                        replace(string(x₀), "." => "\\.") * ", got $(bad)\$")
        @test refuses(() -> fit_parameters(pulse_ansatz(), broken, T.(PULSE_θ)),
            ArgumentError, message)
    end
end

@testset "C2: two moving Gaussian wavepackets, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    method = pulse_method(T)
    θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
    @test maximum(abs, θ̇0 .- T[0, 0, -1, 1, 0, 0]) ≤ 256 * eps(T)
    result = integrate(problem, method)
    @test length(result.stats.converged) == 10
    @test all(result.stats.converged)
    error = relative_error(problem, result)
    @test error < 1e-3
    energy = energy_error(problem, method, result.traces)
    # the prototype's 1e-7 in Float64; 10 eps(Float32) κ(M̃⁰) with κ = 1/0.268 in Float32
    @test maximum(energy) < (T === Float64 ? 1e-7 : 4.4e-6)
    assert_no_upcast(θ̇0, T)
    assert_no_upcast(result.solution.u[end], T)
    assert_no_upcast(result.solution.v[end], T)
    assert_no_upcast(result.solution.w[end], T)
    assert_no_upcast(result.traces[end], T)
    assert_no_upcast(result.stats.residuals, T)
    assert_no_upcast(energy, T)
    defect = T(NaN)
    if T === Float64
        flow, q0, p0 = step_map(problem, method)
        defect = MSI.symplecticity_defect(flow, q0, p0; eps_fd = 1e-4).defect
        @test defect < 1e-8
    end
    RUNS[("C2", T)] = (error = T(error), rel_dE = maximum(energy), symp_defect = defect,
        θ̇0 = θ̇0)
end

@testset "C2 with no step and with a non-finite initial v, T = $T" for T in (Float64, Float32)
    short = pulse_problem(T; timespan = (0, 0.01))
    result = integrate(short, pulse_method(T))
    @test isempty(result.traces)
    @test isempty(result.stats.converged)
    @test result.solution.u[0] == result.solution.u[end]
    nodes, _ = MSI.nested_quadrature(pulse_ansatz(), short)
    broken = pulse_problem(T; v_nan = nodes[7])
    # GeometricIntegratorsBase's run ends at the first step, whose status is NONFINITE
    @test refuses(() -> integrate(broken, pulse_method(T); on_failure = :error),
        ErrorException,
        r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned NONFINITE ")
    result = @test_logs (:warn,) match_mode=:any integrate(broken, pulse_method(T))
    @test isempty(result.traces)
end

@testset "C3: the adaptive breather, T = $T" for T in (Float64, Float32)
    problem = breather_problem(T)
    method = breather_method(T)
    ω, η, t0 = T(BREATHER.ω), T(BREATHER.η), T(BREATHER.t0)
    θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
    @test maximum(abs, θ̇0 .- [η * cos(ω * t0), 0]) ≤ 256 * eps(T)
    result = integrate(problem, method)
    @test length(result.stats.converged) == 100
    @test all(result.stats.converged)
    error = relative_error(problem, result)
    # measured 3.8e-2 in both precisions: the time step's error, amplified where A passes through
    # zero near t = 4.7, where ∂u/∂η vanishes and the mass is singular, and η leaves 0.8 for 0.75;
    # to t = 4 the error is 2.1e-3 at h = 0.05 and 5.3e-4 at h = 0.025
    @test error < 5e-2
    energy = energy_error(problem, method, result.traces)
    @test maximum(energy) < 2e-3
    assert_no_upcast(θ̇0, T)
    assert_no_upcast(result.solution.u[end], T)
    assert_no_upcast(result.traces[end], T)
    assert_no_upcast(result.stats.residuals, T)
    assert_no_upcast(energy, T)
    defect = T(NaN)
    if T === Float64
        flow, q0, p0 = step_map(problem, method)
        defect = MSI.symplecticity_defect(flow, q0, p0; eps_fd = 1e-4).defect
        @test defect < 1e-8
    end
    RUNS[("C3", T)] = (error = T(error), rel_dE = maximum(energy), symp_defect = defect,
        θ̇0 = θ̇0)
end

@testset "The anchor acts on the centre and the width, T = $T" for T in (Float64, Float32)
    ansatz = MovingAtomAnsatz(:gaussian; atoms = 1, nq = 96)
    θ⁰ = T[0.5, 0.35, 0.14]
    direction = T[0.3, -1, 0]
    span = (zero(T), one(T))
    u0(x) = field(ansatz, θ⁰, x, span)
    v0(x) = ForwardDiff.derivative(s -> field(ansatz, θ⁰ .+ s .* direction, x, span), zero(T))
    w0(x) = ForwardDiff.derivative(y -> field(ansatz, θ⁰, y, span), x)
    side(x) = (u = [u0(x)], v = [v0(x)], w = [w0(x)])
    problem = LagrangianPDEProblem(Wave.density(params = (c = one(T),));
        ics_function = (x, p) -> (u = reshape(u0.(x), :, 1), v = reshape(v0.(x), :, 1),
            w = reshape(w0.(x), :, 1)),
        bcs_function = (t, p) -> (left = side(zero(T)), right = side(one(T))),
        timespan = (zero(T), T(0.2)), timestep = T(0.02), xspan = span, xstep = T(1 / 96))
    method = MethodOfLines(ansatz, θ⁰; μ = 3)
    θs, traces, c = run_history(problem, method)
    @test length(MSI.solve_stats(c).converged) == 10
    @test all(MSI.solve_stats(c).converged)
    h = T(0.02)
    block(J) = [T(3) / 2 * sum(((θs[n + 1] .- θs[n]) ./ h)[J] .^ 2) for n in 1:10]
    anchors = getfield.(traces, :anchor)
    @test all(isapprox.(anchors, block(2:3); rtol = 16 * eps(T)))
    # the amplitude starts at 0.3 per unit time, so the sum over 1:3 is larger: by 0.10 on the
    # first step, where the amplitude moves at 0.26; its velocity changes sign later in the run.
    # The anchor over 1:3 fails the pass bound of the anchor over 2:3
    @test !all(isapprox.(anchors, block(1:3); rtol = 16 * eps(T)))
    @test !isapprox(anchors[1], block(1:3)[1]; rtol = 16 * eps(T))
end

@testset "The Pareto record with an equal-DOF baseline, T = $T" for T in (Float64, Float32)
    pulse = pulse_problem(T)
    breather = breather_problem(T)
    # R⊥(t₀) on the nodes of the rule, every derivative by ForwardDiff on the field
    function normal_residual(problem, ansatz, θ, θ̇, accel)
        nodes, weights = MSI.nested_quadrature(ansatz, problem)
        span = problem.xspan
        u(x, ϑ) = field(ansatz, ϑ, x, span)
        uxx(x) = ForwardDiff.derivative(y -> ForwardDiff.derivative(z -> u(z, θ), y), x)
        a_pde = [accel(uxx(x), u(x, θ)) for x in nodes]
        along(x, s) = ForwardDiff.derivative(r -> u(x, θ .+ r .* θ̇), s)
        a_curv = [ForwardDiff.derivative(s -> along(x, s), zero(T)) for x in nodes]
        J_u = reduce(vcat, [ForwardDiff.gradient(ϑ -> u(x, ϑ), θ)' for x in nodes])
        return MSI.normal_manifold_residual(a_pde, a_curv, J_u, weights)
    end
    records = []
    for (label, problem, ansatz, θ⁰, accel) in (
        ("C2", pulse, pulse_ansatz(), T.(PULSE_θ), (uxx, u) -> uxx),
        ("C3", breather, breather_ansatz(), breather_start(T), (uxx, u) -> uxx - sin(u)))
        run = get!(RUNS, (label, T)) do
            method = MethodOfLines(ansatz, θ⁰)
            result = integrate(problem, method)
            (error = T(relative_error(problem, result)),
                rel_dE = maximum(energy_error(problem, method, result.traces)),
                symp_defect = T(NaN), θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0)
        end
        monitor = MSI.legendre_nondegeneracy(MSI.atom_mass(ansatz, problem, θ⁰))
        @test monitor.nondegenerate
        @test isfinite(monitor.cond)
        R⊥ = normal_residual(problem, ansatz, θ⁰, run.θ̇0, accel)
        @test R⊥.residual ≤ 64 * eps(T)
        @test floats_of_type(R⊥, T)
        push!(records,
            (label = label, dof = length(θ⁰), error = run.error,
                rel_dE = run.rel_dE, cond_M = monitor.cond, R_perp = R⊥.residual,
                symp_defect = run.symp_defect))
    end
    # the baseline: six Fourier features (modes 1, 2, 3) on the same method, problem and steps,
    # from the weighted least-squares fit of the initial u through its tangent map
    fourier = NestedSymbolicAnsatz(
        NestedSymbolicChain(Linear(6, 1)); x_boundary = Periodic(),
        modes = (1, 2, 3), ncells = 24, nq = 4)
    nodes, weights = MSI.nested_quadrature(fourier, pulse)
    J = MSI.tangent_map(MethodOfLines(fourier, ones(6)), pulse, nodes, ones(T, 6))
    roots = sqrt.(weights)
    θ⁰ = (roots .* J) \ (roots .* vec(pulse.ics_function(nodes, pulse.params).u))
    baseline = MethodOfLines(fourier, θ⁰)
    result = integrate(pulse, baseline)
    @test all(result.stats.converged)
    J̃ = roots .* J
    J̃ ./= [norm(view(J̃, :, j)) for j in axes(J̃, 2)]'
    push!(records,
        (label = "Fourier features", dof = 6,
            error = T(relative_error(pulse, result)),
            rel_dE = maximum(energy_error(pulse, baseline, result.traces)),
            cond_M = MSI.legendre_nondegeneracy(J̃' * J̃).cond, R_perp = T(NaN),
            symp_defect = T(NaN)))
    summary = MSI.pareto_frontier_summary([r for r in records])
    @test length(summary.rows) == 3
    @test all(row -> floats_of_type(row, T), summary.rows)
    for row in summary.rows
        @test isfinite(row.dof) && isfinite(row.error) && isfinite(row.rel_dE) &&
              isfinite(row.cond_M)
    end
    row = only(filter(row -> row.label == "Fourier features", summary.rows))
    @test row.dof == 6
    @test isnan(row.R_perp) && isnan(row.symp_defect)
end

@testset "Inference and JET, T = $T" for T in (Float64, Float32)
    gaussian(T, D) = MethodOfLines(MovingAtomAnsatz(:gaussian; atoms = 1, nq = 20),
        T[0.5, 0.5, 0.14])
    entries = Any[quality_entry(gaussian, T, 1, forced) for forced in (false, true)]
    breather = GeometricIntegrator(breather_problem(T), breather_method(T))
    x = copy(nlsolution(cache(breather)))
    push!(entries,
        (breather, (similar(x), x, nothing, parameters(gproblem(breather)), breather)))
    @testset "entry $k" for (k, (int, args)) in enumerate(entries)
        @test (@inferred residual!(args...)) === nothing
        @test (@inferred cache(int, T)) === cache(int, T)
        @test (@inferred MSI.top_trace(cache(int))) isa NamedTuple
        if JET.JET_AVAILABLE
            reports = JET.get_reports(JET.report_opt(residual!, typeof.(args);
                target_modules = (MultisymplecticIntegrators,)))
            @test isempty(reports)
        end
    end
end
