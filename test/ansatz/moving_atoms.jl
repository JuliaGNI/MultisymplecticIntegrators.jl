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
    pulse_problem(T; timespan = (0, 0.2), xspan = (0, 1), timestep = 0.02, v_nan = nothing)

C2: a periodic pulse of the wave equation `½v² − ½w²` on `xspan`, the d'Alembert
solution `u(t, x) = ½(f(x − t − 0.15) + f(x + t + 0.15))` with
`f(ξ) = exp(−sin²(π(ξ − 0.5))/0.14²)`, `h = timestep`, `xstep = 1/96`. With `v_nan = x₀`, the
initial `v` is `NaN` at the point `x₀`.
"""
function pulse_problem(::Type{T}; timespan = (0, 0.2), xspan = (0, 1), timestep = 0.02,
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
        timespan = (T(timespan[1]), T(timespan[2])), timestep = T(timestep), xspan = (a, b),
        xstep = T(1 / 96))
end

# C3's breather: ω = 0.6, η = 0.8, t0 = 0.5.
const BREATHER = (ω = 0.6, η = 0.8, t0 = 0.5)

"""
    breather_problem(T; timestep = 0.05)

C3: the sine-Gordon breather `u = 4 atan((η/ω) sin(ω(t + t0)) / cosh(η x))` of the
density `½(v² − w²) − (1 − cos u)` on `(−15, 15)`, `xstep = 30/160`, `h = timestep`, to `t = 4`:
80 steps of the default `h`. The amplitude `(η/ω) sin(ω(t + t0))` passes through zero at
`t = π/ω − t0 ≈ 4.74`, after the run.
"""
function breather_problem(::Type{T}; timestep = 0.05) where {T}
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
        timespan = (zero(T), T(4)), timestep = T(timestep), xspan = (T(-15), T(15)),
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
    relative_error(problem, result, t = result.solution.t[end])

The relative discrete L² error of the last stored `u` against the problem's exact solution at the
time `t` at the points of `xgrid`; a `t` other than the last time is a control.
"""
function relative_error(problem, result, t = result.solution.t[end])
    nodes = collect(xgrid(problem))
    exact = problem.solutions.u(t, nodes, problem.params)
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

# The weighted tangent map `diag(√w) ∂u/∂θ` of the ansatz at `θ` on the problem's rule, in closed
# form, and the norms of its columns.
function weighted_tangent(ansatz, problem, θ)
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    J = ansatz isa MovingAtomAnsatz{:breather} ? breather_tangent(θ, nodes) :
        gaussian_tangent(θ, nodes, problem.xspan[2] - problem.xspan[1])
    J̃ = sqrt.(weights) .* J
    return J̃, [norm(view(J̃, :, j)) for j in axes(J̃, 2)]
end

# The condition number of the equilibrated tangent map, `κ(J̃) = (smax / smin)^(1/2)` of the
# equilibrated mass.
tangent_condition(ansatz, problem, θ) = 1 / sqrt(ratio(MSI.atom_mass(ansatz, problem, θ)))

# The bound of the symplecticity defect of a first step map in Float64. The fourth-order stencil
# of `symplecticity_defect` at the step δ ≥ 1e-4 carries the evaluation error of the map, at least
# 4 eps max|z| from the solve's x_reltol, into each entry of DPhi as at most 3/2 · 4 eps max|z|/δ,
# and the defect ‖DPhiᵀ J DPhi − J‖∞ by at most 2 ‖DPhi‖∞ 2d times that: 2.0e-8 (C2) and 3.0e-8
# (C3), looser than this literal. Its truncation error, of order δ⁴, is far below.
const SYMPLECTIC_DEFECT_BOUND = 1e-8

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
    # an integer of another type is stored as an Int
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
    # the monitor's lower bound at separation d = 0.02: for any direction t, the Rayleigh quotient
    # gives smin ≤ ‖J̃t‖²/‖Dt‖² in the equilibrated coordinates `D θ`, and smax ≥ 1, the mean of
    # the unit diagonal, so cond ≥ ‖Dt‖²/‖J̃t‖². The direction t = e_a₁ − e_a₂ + (d/2a)(e_x₁ + e_x₂)
    # cancels the leading orders of the two atoms' Taylor series, J̃t = O(d³): the bound is 2673.
    # Measured cond: 1.4e7 (Float64) and 1.5e7 (Float32); 4.0e4 at d = 0.04
    d = T(0.02)
    θ = T[0.5, 0.5, 0.5 - d / 2, 0.5 + d / 2, 0.14, 0.14]
    J̃, D = weighted_tangent(pulse_ansatz(), problem, θ)
    t = T[1, -1, d / (2 * θ[1]), d / (2 * θ[1]), 0, 0]
    monitor = MSI.legendre_nondegeneracy(MSI.atom_mass(pulse_ansatz(), problem, θ))
    @test monitor.cond ≥ norm(D .* t)^2 / norm(J̃ * t)^2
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

@testset "The collapse indicator, T = $T" for T in (Float64, Float32)
    problem = breather_problem(T)
    ansatz = breather_ansatz()
    ω, η, t0 = T(BREATHER.ω), T(BREATHER.η), T(BREATHER.t0)
    # the exact breather's parameters near the zero of its amplitude, t = π/ω − t0 ≈ 4.74, where
    # |A| is 0.029 and 0.012 against 0.39 at the start: the equilibrated ratio does not fall below
    # its value at the start (measured 0.218 against 0.206), and the indicator is |A|
    exact(t) = [(η / ω) * sin(ω * (t + t0)), η]
    start = ratio(MSI.atom_mass(ansatz, problem, exact(zero(T))))
    @testset "t = $t" for t in (T(4.7), T(4.75))
        θ = exact(t)
        @test ratio(MSI.atom_mass(ansatz, problem, θ)) ≥ start
        @test MSI.atom_amplitude(ansatz, θ) == abs(θ[1])
    end
    @test MSI.atom_amplitude(ansatz, T[0, 0.8]) == 0
    @test MSI.atom_amplitude(pulse_ansatz(), T[0.5, -0.25, 0.35, 0.65, 0.14, 0.14]) ==
          T(0.25)
    @test refuses(() -> MSI.atom_amplitude(ansatz, T[0.5]), DimensionMismatch,
        r"^θ has 1 entries and the moving-atom ansatz 2 parameters$")
end

@testset "The scale rows, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    ansatz = pulse_ansatz()
    unscaled = ratio(MSI.atom_mass(ansatz, problem, T.(PULSE_θ)))
    # the scaling leaves the equilibrated mass unchanged up to its rounding, at most 2 nq eps(T)
    # per entry, nq = 96, and the ratio moves by at most 2n times that, n = 6 (the bounds of "The
    # equilibrated mass"); the collapse indicator scales with the amplitudes
    @testset "amplitudes × $s" for s in (1e8 / 3, 3e-8)
        θ = T.(PULSE_θ)
        θ[1:2] .*= T(s)
        @test build(problem, MethodOfLines(ansatz, θ))() isa MSI.MethodOfLinesCache{T}
        @test isapprox(ratio(MSI.atom_mass(ansatz, problem, θ)), unscaled;
            atol = 12 * 2 * 96 * eps(T))
        @test MSI.atom_amplitude(ansatz, θ) == T(0.5) * T(s)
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
    # The bound of each parameter of a fit of exact data: the last Gauss–Newton step solves the
    # linearised problem, whose residual carries the rounding of the field, at most 8 eps(T) ‖u‖_w
    # in the weighted norm, and moves the parameters by at most that over the smallest singular
    # value √smin of the equilibrated tangent map in the coordinates D θ; the stop
    # x_reltol = 4 eps(T) adds 4 eps(T) ‖θ‖₂. Bounds 5–13 eps(T) (Gaussian) and 9–18 eps(T)
    # (breather); measured at most 1 eps(T)
    function fit_bound(ansatz, problem, θ⁰)
        _, D = weighted_tangent(ansatz, problem, θ⁰)
        nodes, weights = MSI.nested_quadrature(ansatz, problem)
        u = [field(ansatz, θ⁰, x, problem.xspan) for x in nodes]
        smin = MSI.legendre_nondegeneracy(MSI.atom_mass(ansatz, problem, θ⁰)).smin
        return 4 * eps(T) * norm(θ⁰) .+
               8 * eps(T) * norm(sqrt.(weights) .* u) ./ (sqrt(smin) .* D)
    end
    pulse = pulse_problem(T)
    θ⁰ = T.(PULSE_θ)
    bound = fit_bound(pulse_ansatz(), pulse, θ⁰)
    start = θ⁰ .+ T[0.05, -0.05, 0.02, -0.02, 0.01, 0.01]
    θ = fit_parameters(pulse_ansatz(), pulse, start)
    @test θ isa Vector{T}
    @test all(abs.(θ .- θ⁰) .≤ bound)
    # from zero amplitudes the projection over the amplitudes reaches θ⁰; a Gauss–Newton on all
    # six parameters stops at an error of 0.28 (measured)
    far = fit_parameters(pulse_ansatz(), pulse, T[0, 0, 0.3, 0.7, 0.14, 0.14])
    @test far isa Vector{T}
    @test all(abs.(far .- θ⁰) .≤ bound)
    breather = breather_problem(T)
    b⁰ = breather_start(T)
    b = fit_parameters(breather_ansatz(), breather, [T(1.1) * b⁰[1], T(0.9) * b⁰[2]])
    @test b isa Vector{T}
    @test all(abs.(b .- b⁰) .≤ fit_bound(breather_ansatz(), breather, b⁰))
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

"""
    velocity_bound(ansatz, problem, θ⁰, θ̇)

The bound of each entry of the initial velocity `θ̇⁰` of a method of lines against its exact value
`θ̇`: `θ̇⁰` solves the weighted least-squares problem `J̃ θ̇ = √w v` by Householder QR, whose
columnwise backward error is at most `nq eps(T)` per column. With `v` in the range of `J̃`, the
forward error in the coordinates `D θ̇` is at most `κ(J̃) nq eps(T) ‖D θ̇‖`, with `κ(J̃)` of the
equilibrated tangent map, and entry `j` moves by that over `D_j`.
"""
function velocity_bound(ansatz, problem, θ⁰, θ̇)
    T = eltype(θ⁰)
    _, D = weighted_tangent(ansatz, problem, θ⁰)
    κ = tangent_condition(ansatz, problem, θ⁰)
    return ansatz.nq * eps(T) * κ * norm(D .* θ̇) ./ D
end

@testset "C2: two moving Gaussian wavepackets, T = $T" for T in (Float64, Float32)
    problem = pulse_problem(T)
    method = pulse_method(T)
    θ⁰ = T.(PULSE_θ)
    exact_velocity = T[0, 0, -1, 1, 0, 0]
    θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
    # bounds 262–2928 eps(T); measured at most 114 eps(T)
    @test all(abs.(θ̇0 .- exact_velocity) .≤
              velocity_bound(pulse_ansatz(), problem, θ⁰, exact_velocity))
    result = integrate(problem, method)
    @test length(result.stats.converged) == 10
    @test all(result.stats.converged)
    error = relative_error(problem, result)
    # The error against the run at h/2. With e₁ and e₂ the errors at h and h/2 in exact
    # arithmetic, a time error of order at least 1 has e₂ ≤ e₁/2, and e₁ ≤ d + e₂ then gives
    # e₁ ≤ 2d, with d the distance of the two runs. The rounding of a run adds at most
    # 4 eps(T) max|θ| to the parameters per step, the solve's x_reltol, which moves u by at most
    # R = ‖D‖₁ N 4 eps(T) max|θ| / ‖u‖_w relative after N = 10 steps, and 2R at h/2; so
    # error ≤ 2d + 7R. Measured: 2.35e-7 against 2d = 3.04e-7 (Float64, observed order 1.47),
    # and 1.5e-6 against 2d = 1.3e-5 (Float32, where the rounding of the velocities, which grows
    # as h falls, makes the run at h/2 the less accurate)
    half = pulse_problem(T; timestep = 0.01)
    result_half = integrate(half, method)
    exact = problem.solutions.u(T(0.2), collect(xgrid(problem)), problem.params)
    d = norm(result.solution.u[end] .- result_half.solution.u[end]) / norm(exact)
    J̃, D = weighted_tangent(pulse_ansatz(), problem, θ⁰)
    # u is linear in the amplitudes, so ‖u‖_w is that of the amplitudes' columns times them
    u_norm = norm(J̃[:, 1:2] * θ⁰[1:2])
    R = sum(D) * 10 * 4 * eps(T) * maximum(abs, θ⁰) / u_norm
    error_bound = 2 * d + 7 * R
    @test error ≤ error_bound
    # the control: against the exact solution one step early, the run fails the same bound
    @test relative_error(problem, result, T(0.2) - T(0.02)) > error_bound
    energy = energy_error(problem, method, result.traces)
    # The energy deviation. Its time part is the time step's: 7.8e-10, 4.0e-9, 4.2e-9, 2.0e-9 and
    # 7.0e-10 at h = 0.04, 0.02, 0.01, 0.005 and 0.0025, at most 4.7e-9 in between, in Float64,
    # and of order 2 as h → 0; the deviation stays the same for nq = 64, 128 and 192, so the rule
    # does not cause it. A literal 1e-7 bounds it: the derived bound 2(2ε + ε²), with ε = 2.3e-7
    # the energy-norm error of the traces, is 9.2e-7 and looser. The rounding of the velocities,
    # θ̇ = (θₙ₊₁ − θₙ)/h with 4 eps(T) max|θ| in each θ, moves the kinetic half of the energy by
    # at most 2 ‖D‖₁ 8 eps(T) max|θ| / (h ‖v‖_w) relative, in two entries; and each energy sum of
    # nq terms rounds by at most nq eps(T)/2. Measured in Float32: 8.2e-7 at h = 0.02 and
    # 1.7e-5 at h = 0.01, against 1.3e-4 and 2.5e-4
    h = T(0.02)
    v_norm = norm(J̃ * exact_velocity)
    rounding = 16 * sum(D) * eps(T) * maximum(abs, θ⁰) / (h * v_norm)
    @test maximum(energy) ≤ 1e-7 + rounding + 96 * eps(T)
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
        # measured 2.0e-10; the derived bound, 2.0e-8, is looser than the literal
        @test defect < SYMPLECTIC_DEFECT_BOUND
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
    exact_velocity = [η * cos(ω * t0), zero(T)]
    # bounds 269 and 655 eps(T); measured at most 3.5 eps(T)
    @test all(abs.(θ̇0 .- exact_velocity) .≤
              velocity_bound(breather_ansatz(), problem, breather_start(T), exact_velocity))
    result = integrate(problem, method)
    @test length(result.stats.converged) == 80
    @test all(result.stats.converged)
    error = relative_error(problem, result)
    energy = energy_error(problem, method, result.traces)
    # The observed orders of the error and of the energy deviation against the run at h/2: the
    # midpoint step is of order 2, and the window [3/2, 5/2] lies halfway to the orders 1 and 3.
    # With the order at least 3/2, error ≤ d + error/2^(3/2) bounds the error by the distance d of
    # the two runs. The run ends at t = 4, before A passes through zero near t = 4.74, where ∂u/∂η
    # vanishes and the mass is singular. Measured: errors 2.1e-3 and 5.3e-4 (Float64), 3.8e-3
    # and 9.2e-4 (Float32), orders 2.00 and 2.05; energy deviations 2.6e-4 and 7.0e-5 (Float64),
    # 2.4e-4 and 7.1e-5 (Float32), orders 1.91 and 1.75
    half = breather_problem(T; timestep = 0.025)
    result_half = integrate(half, method)
    @test all(result_half.stats.converged)
    error_half = relative_error(half, result_half)
    energy_half = energy_error(half, method, result_half.traces)
    in_window(p) = 3 / 2 ≤ p ≤ 5 / 2
    @test in_window(log2(error / error_half))
    @test in_window(log2(maximum(energy) / maximum(energy_half)))
    exact = problem.solutions.u(T(4), collect(xgrid(problem)), problem.params)
    d = norm(result.solution.u[end] .- result_half.solution.u[end]) / norm(exact)
    @test error ≤ d * 2^(3 / 2) / (2^(3 / 2) - 1)
    # the control: against the exact solution one step early, the order is 0.03 (Float64) and
    # 0.07 (Float32), outside the window
    @test !in_window(log2(relative_error(problem, result, T(4) - T(0.05)) /
                          relative_error(half, result_half, T(4) - T(0.05))))
    assert_no_upcast(θ̇0, T)
    assert_no_upcast(result.solution.u[end], T)
    assert_no_upcast(result.traces[end], T)
    assert_no_upcast(result.stats.residuals, T)
    assert_no_upcast(energy, T)
    defect = T(NaN)
    if T === Float64
        flow, q0, p0 = step_map(problem, method)
        defect = MSI.symplecticity_defect(flow, q0, p0; eps_fd = 1e-4).defect
        # measured 2.1e-11; the derived bound, 3.0e-8, is looser than the literal
        @test defect < SYMPLECTIC_DEFECT_BOUND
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
        # the exact solution lies on the manifold, so R⊥ is rounding: each weighted sum over the nq
        # nodes rounds by at most nq eps(T)/2 relative, which bounds R⊥ by about 2 nq eps(T), 192
        # (C2) and 320 (C3) eps(T), looser than the literal; measured at the run's θ̇⁰: 7.4 and
        # 10.9 eps(T) (C2), 0.9 and 0.8 eps(T) (C3), in Float64 and Float32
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

@testset "Chunked MovingAtomAnsatz across chunk boundary (nθ = 9), T = $T" for T in (
    Float64, Float32)
    # 3 Gaussian atoms => 9 parameters (> chunk cap 8, exercising chunk 8 + remainder 1)
    problem = pulse_problem(T; timespan = (0, 0.04), timestep = 0.02)
    ansatz = MovingAtomAnsatz(:gaussian; atoms = 3, nq = 48)
    θ0 = T[0.4, 0.35, 0.3, 0.2, 0.5, 0.8, 0.12, 0.14, 0.13]
    θa = θ0 .+ T[0.01, -0.01, 0.02, -0.01, 0.01, -0.01, 0.005, -0.005, 0.003]
    θb = θa .+ T[-0.01, 0.015, -0.01, 0.015, -0.01, 0.01, -0.004, 0.004, 0.002]
    θ̇ = (θb .- θa) ./ problem.timestep
    m = MethodOfLines(ansatz, θ0; anchor = :kinetic, μ = T(0.1))
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    tm = T(0.01)

    g1, g2, gv = similar(θa), similar(θb), similar(θ̇)
    MSI.action_gradient!(g1, m, problem, nodes, weights, θ0, θa, θb, tm, Val(1))
    MSI.action_gradient!(g2, m, problem, nodes, weights, θ0, θa, θb, tm, Val(2))
    MSI.velocity_gradient!(gv, m, problem, nodes, weights, θ0, θa, θ̇, tm)
    ref1 = ForwardDiff.gradient(
        ϑ -> step_action(m, problem, nodes, weights, θ0, ϑ, θb, tm), θa)
    ref2 = ForwardDiff.gradient(
        ϑ -> step_action(m, problem, nodes, weights, θ0, θa, ϑ, tm), θb)
    refv = ForwardDiff.gradient(
        ϑ̇ -> MSI.averaged_lagrangian(m, problem, nodes, weights, θ0, θa, ϑ̇, tm), θ̇)
    @test maximum(abs, g1 .- ref1) ≤ 8 * eps(T) * maximum(abs, ref1)
    @test maximum(abs, g2 .- ref2) ≤ 8 * eps(T) * maximum(abs, ref2)
    @test maximum(abs, gv .- refv) ≤ 8 * eps(T) * maximum(abs, refv)
    assert_no_upcast(g1, T)
    assert_no_upcast(g2, T)
    assert_no_upcast(gv, T)

    J = MSI.tangent_map(m, problem, nodes, θa)
    Jref = gaussian_tangent(θa, nodes, problem.xspan[2] - problem.xspan[1])
    @test maximum(abs, J .- Jref) ≤ 8 * eps(T) * maximum(abs, Jref)
    assert_no_upcast(J, T)

    # Multi-chunk (nθ = 9) aliasing safety for MovingAtomAnsatz
    θa_al = copy(θa)
    MSI.action_gradient!(θa_al, m, problem, nodes, weights, θ0, θa_al, θb, tm, Val(1))
    @test maximum(abs, θa_al .- ref1) ≤ 8 * eps(T) * maximum(abs, ref1)
    θb_al = copy(θb)
    MSI.action_gradient!(θb_al, m, problem, nodes, weights, θ0, θa, θb_al, tm, Val(2))
    @test maximum(abs, θb_al .- ref2) ≤ 8 * eps(T) * maximum(abs, ref2)
    θ̇_al = copy(θ̇)
    MSI.velocity_gradient!(θ̇_al, m, problem, nodes, weights, θ0, θa, θ̇_al, tm)
    @test maximum(abs, θ̇_al .- refv) ≤ 8 * eps(T) * maximum(abs, refv)

    int9 = GeometricIntegrator(problem, m)
    c9 = cache(int9)
    sol9 = current(solutionstep(int9, GeometricSolution(problem)[0]))
    ps9 = parameters(gproblem(int9))
    b9_ref = similar(θb)
    residual!(b9_ref, θb, sol9, ps9, int9)
    x9_al = copy(θb)
    residual!(x9_al, x9_al, sol9, ps9, int9)
    @test maximum(abs, x9_al .- b9_ref) ≤ 8 * eps(T) * maximum(abs, b9_ref)

    # Inference and JET on multi-chunk (nθ = 9) MovingAtomAnsatz
    args9 = (similar(θb), copy(θb), sol9, ps9, int9)
    @test (@inferred residual!(args9...)) === nothing
    @test (@inferred cache(int9, T)) === c9
    @test (@inferred MSI.top_trace(c9)) isa NamedTuple
    if JET.JET_AVAILABLE
        reports = JET.get_reports(JET.report_opt(residual!, typeof.(args9);
            target_modules = (MultisymplecticIntegrators,)))
        @test isempty(reports)
    end

    # Extreme values (floatmax/1.5, Inf, NaN) preserve element type T on nθ = 9 MovingAtomAnsatz
    for bad in (floatmax(T) / T(1.5), T(Inf), T(NaN))
        xbad = copy(θb)
        xbad[1] = bad
        b_ext = similar(xbad)
        residual!(b_ext, xbad, sol9, ps9, int9)
        assert_no_upcast(b_ext, T)
        gv_ext = similar(xbad)
        MSI.velocity_gradient!(gv_ext, m, problem, nodes, weights, θ0, θa, xbad, tm)
        assert_no_upcast(gv_ext, T)
        J_ext = MSI.tangent_map(m, problem, nodes, xbad)
        assert_no_upcast(J_ext, T)
    end

    res = integrate(problem, m)
    @test length(res.stats.converged) == 2
    @test all(res.stats.converged)
    assert_no_upcast(res.solution.u[end], T)
end

@testset "MovingAtomAnsatz residual! allocations are O(1) in node count, T = $T" for T in (
    Float64, Float32)
    # skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        alloc_collect(v::Vector{S}) where {S} = (collect(v); @allocated collect(v))
        @test alloc_collect(T[1, 2, 3]) > 0

        function res_alloc(b::B, x::X, sol::S, ps::P, int::I) where {B, X, S, P, I}
            residual!(b, x, sol, ps, int)
            return @allocated residual!(b, x, sol, ps, int)
        end

        function guess_alloc(x::X, sol::S, ps::P, int::I) where {X, S, P, I}
            MSI.guess_residual(x, sol, ps, int)
            return @allocated MSI.guess_residual(x, sol, ps, int)
        end

        function update_alloc(sol::S, ps::P, x::X, int::I) where {S, P, X, I}
            MSI.update!(sol, ps, x, int)
            return @allocated MSI.update!(sol, ps, x, int)
        end

        function field_state_alloc(u::U, v::V, w::W, m::M, p::P, pts::PT, θ::A,
                θ̇::B) where {U, V, W, M, P, PT, A, B}
            MSI.field_state!(u, v, w, m, p, pts, θ, θ̇)
            return @allocated MSI.field_state!(u, v, w, m, p, pts, θ, θ̇)
        end

        function atom_residual_bytes(kind, nq)
            if kind === :gaussian
                p = pulse_problem(T; timespan = (0, 0.04), timestep = 0.02)
                a = MovingAtomAnsatz(:gaussian; atoms = 2, nq)
                m = MethodOfLines(a, T.(PULSE_θ))
            else
                p = breather_problem(T)
                a = MovingAtomAnsatz(:breather; nq)
                m = MethodOfLines(a, breather_start(T))
            end
            int = GeometricIntegrator(p, m)
            x = copy(nlsolution(cache(int)))
            b = similar(x)
            return res_alloc(b, x, nothing, parameters(gproblem(int)), int)
        end

        # MovingAtomAnsatz residual! allocations are O(1) in node count and stay within 256 B
        # (0 B measured on both :gaussian and :breather in Float64 and Float32).
        for kind in (:gaussian, :breather)
            a96 = atom_residual_bytes(kind, 96)
            a384 = atom_residual_bytes(kind, 384)
            @test abs(a384 - a96) ≤ 128
            @test a96 ≤ 256
            @test a384 ≤ 256
        end

        # guess_residual and update! allocate no per-step parameter vectors on nθ = 9:
        # removing residual_scratch adds ≥ 80 B (Float32) / 112 B (Float64); removing any of
        # momentum_scratch, θm_scratch, or θ̇_scratch adds ≥ 80 B (Float32) / 112 B (Float64).
        p9 = pulse_problem(T; timespan = (0, 0.04), timestep = 0.02)
        a9 = MovingAtomAnsatz(:gaussian; atoms = 3, nq = 48)
        θ9 = T[0.4, 0.35, 0.3, 0.2, 0.5, 0.8, 0.12, 0.14, 0.13]
        m9 = MethodOfLines(a9, θ9; anchor = :kinetic, μ = T(0.1))
        int9 = GeometricIntegrator(p9, m9)
        c9 = cache(int9)
        x9 = copy(nlsolution(c9))
        ps9 = parameters(gproblem(int9))
        sol9 = current(solutionstep(int9, GeometricSolution(p9)[0]))
        @test guess_alloc(x9, nothing, ps9, int9) ≤ 32
        u_bytes = update_alloc(sol9, ps9, x9, int9)
        fs_nodes = field_state_alloc(c9.trace_u, c9.trace_v, c9.trace_w, m9, p9,
            c9.nodes, c9.θm_scratch, c9.θ̇_scratch)
        fs_grid = field_state_alloc(sol9.u, sol9.v, sol9.w, m9, p9,
            c9.grid, x9, c9.θ̇_scratch)
        @test abs(u_bytes - (fs_nodes + fs_grid)) ≤ 32
    end
end

@testset "The parameter count of the chunked derivatives, T = $T" for T in (Float64, Float32)
    # the indexed parameter views read θ unchecked, so a θ shorter than the ansatz's count of
    # parameters is refused before any chunk
    problem = pulse_problem(T)
    ansatz = MovingAtomAnsatz(:gaussian; atoms = 1, nq = 32)
    m = MethodOfLines(ansatz, T[0.5, 0.5, 0.14])
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    θ = T[0.5, 0.5]
    @test_throws r"^DimensionMismatch: action_gradient!: θ has 2 entries and the moving-atom ansatz 3 parameters$" MSI.action_gradient!(
        zeros(T, 2), m, problem, nodes, weights, θ, θ, θ, T(0.01), Val(1))
    @test_throws r"^DimensionMismatch: velocity_gradient!: θ has 2 entries and the moving-atom ansatz 3 parameters$" MSI.velocity_gradient!(
        zeros(T, 2), m, problem, nodes, weights, θ, θ, θ, zero(T))
    @test_throws r"^DimensionMismatch: tangent_map!: θ has 2 entries and the moving-atom ansatz 3 parameters$" MSI.tangent_map!(
        zeros(T, length(nodes), 2), ansatz, m.layout, nodes, θ, problem.xspan)
end
