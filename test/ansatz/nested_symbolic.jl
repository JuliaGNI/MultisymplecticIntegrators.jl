# The method of lines of a nested symbolic chain on the three cases of its prototype: the
# sine-Gordon kink, which the ansatz contains exactly; the rotating wave of two components on a
# periodic interval, with its order and its angular momentum, and the prototype's vector wave data;
# and the Airy layer, fitted and anchored. Beside them the discrete action against its definition,
# the guards, the fits of a chain without and with a linear block, the status that a step returns
# and the kink under `on_failure = :error`, the quality entries on the forced problem, the
# embeddings and the allocations of their field, the composite rule, and the Pareto record of the
# three cases. Last, the symbolic derivatives, `derivatives = :symbolic`: the selection, the build
# of the kernels, the node state, the tangent map and the step equation against those of
# ForwardDiff, the three cases, the round-off bound, the gauge check and a point outside a
# function's domain.

using AbstractNeuralNetworks: Affine, DictionaryLayer, Linear, NestedSymbolicChain,
                              NeuralNetwork,
                              PolynomialLayer, nested_symbolic_pr, params
import ForwardDiff
import GeometricSolvers
using GeometricBase: ntime, parameters
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, init, nlsolution,
                                solve!,
                                solve_step!, solutionstep, solver
using GeometricSolutions: GeometricSolution, ReturnCode
using LinearAlgebra: cond, dot, norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: step_action, xgrid
using NeuralNetworkParameters: flatten, unflatten
using Random: Xoshiro
using SimpleSplines: Dirichlet, Free, Periodic
using Test

include("../helpers/testsetup.jl")
include("../helpers/quality_cases.jl")

const MSI = MultisymplecticIntegrators

function kink_chain()
    NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (exp,)),
        DictionaryLayer(1, (x -> 4atan(x),)))
end
periodic_chain() = NestedSymbolicChain(Linear(4, 2))
function airy_chain()
    nested_symbolic_pr(1, (exp, cos, sin); use_bias = false, channels = (1, 2, 2))
end
raw_chain() = nested_symbolic_pr(1, (exp, sin); use_bias = true, include_constant = true)

function kink_ansatz(; derivatives = :forwarddiff)
    NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 64, nq = 6,
        quadrature_span = (-16, 16), derivatives)
end
function periodic_ansatz(; modes = (1, 3), chain = periodic_chain(), kwargs...)
    NestedSymbolicAnsatz(
        chain; x_boundary = Periodic(), modes, ncells = 16, nq = 4, kwargs...)
end
function airy_ansatz(; derivatives = :forwarddiff)
    NestedSymbolicAnsatz(airy_chain(); x_boundary = Dirichlet(), ncells = 16, nq = 4,
        derivatives)
end

# The chain's own layout, read here from AbstractNeuralNetworks and not from the method.
chain_layout(chain) = last(flatten(params(NeuralNetwork(chain, Float64))))

"""
    relative_error(problem, result)

The relative discrete L² error of the last stored `u` against the problem's exact solution at the
nodes of `xgrid`, all components.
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
[`step_action`](@ref); and the start `(θ⁰, p₀)` of the run.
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
    momentum_history(problem, method)

The parameters and momenta `(θₙ, pₙ)` of every step of a run, the start included, read from the
cache after each step.
"""
function momentum_history(problem, method)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    history = [(copy(c.θ0), copy(c.p0))]
    solve!(init(GeometricSolution(problem), int, 1, ntime(problem);
        callback = (run, n, status) -> push!(history, (copy(c.θ), copy(c.p)))))
    return history
end

# The generator of the rotation of the two components on the flat parameters of `Linear(4, 2)`,
# whose weight `W` is 2 × 4 and flattened column by column: each column `(W₁ⱼ, W₂ⱼ)` turns to
# `(−W₂ⱼ, W₁ⱼ)`.
function rotation_generator(θ)
    g = similar(θ)
    for j in 1:2:length(θ)
        g[j] = -θ[j + 1]
        g[j + 1] = θ[j]
    end
    return g
end

angular_momenta(history) = [dot(p, rotation_generator(θ)) for (θ, p) in history]

"""
    relative_error(problem, result, field)

The relative discrete L² error of the last stored `field`, `:v` or `:w`, against the problem's exact
`v` or `w` at the nodes of `xgrid`.
"""
function relative_error(problem, result, field::Symbol)
    nodes = collect(xgrid(problem))
    exact = getproperty(problem.solutions, field)(result.solution.t[end], nodes, problem.params)
    return norm(getproperty(result.solution, field)[end] .- exact) / norm(exact)
end

"""
    mass_matrix(problem, method)

The prototype's mass matrix `M(θ⁰) = ∂²L̄/∂θ̇²` at the start `(θ⁰, θ̇⁰, t₀)` of a run, with the
method's anchor, by a ForwardDiff Hessian of the averaged Lagrangian on the rule of the cache; and
the cache.
"""
function mass_matrix(problem, method)
    c = cache(GeometricIntegrator(problem, method))
    t0 = first(problem.timespan)
    M = ForwardDiff.hessian(
        θ̇ -> MSI.averaged_lagrangian(
            method, problem, c.nodes, c.weights, c.θ0, c.θ0, θ̇, t0),
        c.θ̇0)
    return M, c
end

"""
    kink_normal_residual(problem, cache; curvature = true)

The normal-manifold residual `R⊥` of the kink at `t₀` on the nodes and the weights of the cache:
`a_pde = (∂ₓ²u − sin u)/c` of the density `½(c v² − w²) − (1 − cos u)`, `a_curv = ∂²u/∂θ²[θ̇⁰, θ̇⁰]`
(zero for `curvature = false`) and `J_u = ∂u/∂θ`, all by ForwardDiff on the chain written out here.
"""
function kink_normal_residual(problem, c; curvature = true)
    T = eltype(c.θ0)
    layout = chain_layout(kink_chain())
    u(x, θ) = only(kink_chain()([x], unflatten(layout, θ)))
    slope(y) = ForwardDiff.derivative(z -> u(z, c.θ0), y)
    a_pde = [(ForwardDiff.derivative(slope, x) - sin(u(x, c.θ0))) / T(problem.params.c)
             for x in c.nodes]
    along(x, s) = ForwardDiff.derivative(r -> u(x, c.θ0 .+ r .* c.θ̇0), s)
    a_curv = [curvature ? ForwardDiff.derivative(s -> along(x, s), zero(T)) : zero(T)
              for x in c.nodes]
    J_u = reduce(vcat, [ForwardDiff.gradient(θ -> u(x, θ), c.θ0)' for x in c.nodes])
    return MSI.normal_manifold_residual(a_pde, a_curv, J_u, c.weights)
end

# Whether every floating-point field of a named tuple of diagnostics has the type `T`; its other
# fields are a flag, a count or a label.
function floats_of_type(x::NamedTuple, ::Type{T}) where {T}
    all(v -> !(v isa AbstractFloat) || v isa T, values(x))
end

# The Float64 runs of the three cases, recorded by their testsets for the Pareto record.
const RUNS = Dict{String, NamedTuple}()

# A refusal with its exception type and a message matched from its start.
function refuses(f, ::Type{E}, pattern::Regex) where {E}
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa E && occursin(pattern, err.msg)
end

@testset "The kink to round-off" begin
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(problem.params))
        method = MethodOfLines(kink_ansatz(), [γ, zero(T)])
        int = GeometricIntegrator(problem, method)
        θ̇0 = cache(int).θ̇0
        expected = [zero(T), -γ * problem.params.velocity]
        @test norm(θ̇0 .- expected) ≤ 8 * eps(T) * norm(expected)
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < (T === Float64 ? 1e-11 : 1e-4)
        # v = ∂u/∂θ(θₙ₊₁) θ̇ and w of θₙ₊₁: the kink's θ is linear in t, so both are exact to the
        # same round-off; they measure 9.8e-13 and 2.1e-12 in Float64, 5.2e-6 and 4.5e-7 in Float32
        @test relative_error(problem, result, :v) < (T === Float64 ? 1e-11 : 1e-4)
        @test relative_error(problem, result, :w) < (T === Float64 ? 1e-11 : 1e-4)
        energy = energy_error(problem, method, result.traces)
        @test maximum(energy) < (T === Float64 ? 1e-11 : 1e-4)
        assert_no_upcast(θ̇0, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.solution.v[end], T)
        assert_no_upcast(result.solution.w[end], T)
        assert_no_upcast(result.traces[end], T)
        assert_no_upcast(result.stats.residuals, T)
        if T === Float64
            # the kink's parameters move linearly in time, θ = [γ, −γ v t], so the first guess
            # θ⁰ + h θ̇⁰ and the extrapolation 2θₙ − θₙ₋₁ are exact, and the residual at each
            # guess is round-off; it measures at most 1.2e-11
            @test maximum(result.stats.initial_residuals) < 1e-9
        end
        assert_no_upcast(energy, T)
        if T === Float64
            flow, q0, p0 = step_map(problem, method)
            defect = MSI.symplecticity_defect(flow, q0, p0).defect
            @test defect < 1e-8
            RUNS["kink"] = (problem = problem, method = method,
                error = relative_error(problem, result), rel_dE = maximum(energy),
                symp_defect = defect)
        end
    end
end

@testset "The rotating wave: order and angular momentum" begin
    params = PeriodicVectorWave.default_parameters()
    ω = PeriodicVectorWave.frequency(params)
    a = params.a
    method = MethodOfLines(periodic_ansatz(), [a, 0, 0, a, 0, 0, 0, 0])
    @testset "T = $T, h = $h" for (T, h) in ((Float64, 0.05), (Float64, 0.025), (
        Float32, 0.05))
        problem = PeriodicVectorWave.problem(T = T, timestep = T(h))
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < 2ω^3 * h^2 * 2 / 12
        J = angular_momenta(momentum_history(problem, method))
        @test maximum(abs, J .- J[1]) ≤ (T === Float64 ? 1e-12 : 1e-4) * abs(J[1])
        assert_no_upcast(J, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.traces[end], T)
        energy = energy_error(problem, method, result.traces)
        assert_no_upcast(energy, T)
        assert_no_upcast(noether_charge(problem, method, result.traces), T)
        if T === Float64 && h == 0.05
            RUNS["rotating wave"] = (problem = problem, method = method,
                error = relative_error(problem, result), rel_dE = maximum(energy),
                symp_defect = NaN)
        end
    end
    runs = map((0.05, 0.025)) do h
        problem = PeriodicVectorWave.problem(T = Float64, timestep = h)
        (problem, integrate(problem, method))
    end
    errors = [relative_error(problem, result) for (problem, result) in runs]
    @test 1.9 ≤ log2(errors[1] / errors[2]) ≤ 2.1
    # the rotating wave u = a (cos(x − ωt), sin(x − ωt)) has the charge
    # ∫ (u₁v₂ − u₂v₁) dx = −2π a² ω; noether_charge reads the trace, the midpoint of a step's
    # chord, which misses it at second order
    charges = map(runs) do (problem, result)
        charge = noether_charge(problem, method, result.traces)
        @test length(charge) == length(result.traces)
        maximum(abs, charge .+ 2π * a^2 * ω)
    end
    @test 1.9 ≤ log2(charges[1] / charges[2]) ≤ 2.1
end

@testset "The prototype's vector wave data" begin
    problem = PeriodicVectorWave.prototype_problem(T = Float64)
    method = MethodOfLines(periodic_ansatz(), [0.6, 0, 0, 0.5, 0, 0, 0, 0])
    θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
    @test maximum(abs, θ̇0 .- [0, 0.5, 0.4, 0, 0, 0, 0, 0]) ≤ 8 * eps()
    result = integrate(problem, method)
    @test all(result.stats.converged)
    @test maximum(energy_error(problem, method, result.traces)) < 1e-3
    J = angular_momenta(momentum_history(problem, method))
    @test maximum(abs, J .- J[1]) ≤ 1e-12 * abs(J[1])
    flow, q0, p0 = step_map(problem, method)
    @test MSI.symplecticity_defect(flow, q0, p0).defect < 1e-9
end

@testset "The Airy layer, fitted and anchored" begin
    problem = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
    ansatz = airy_ansatz()
    θ0 = fit_parameters(ansatz, problem, [-1.2, 2.2, 0, 0, 0])
    assert_no_upcast(θ0, Float64)
    # the fit's residual at the quadrature nodes, with the bubble and the chain written out here
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    layout = chain_layout(airy_chain())
    fitted = [4x * (1 - x) * only(airy_chain()([2x - 1], unflatten(layout, θ0)))
              for x in nodes]
    initial = vec(problem.ics_function(nodes, problem.params).u)
    # the fit of this chain measures a relative residual of 8.9e-4; the bound keeps a factor of 1.5
    # or more over it, and a fit that stays at its zero-amplitude start has a residual of 1
    @test sqrt(sum(weights .* (fitted .- initial) .^ 2) / sum(weights .* initial .^ 2)) <
          2e-3
    method = MethodOfLines(ansatz, θ0; anchor = :kinetic, μ = 5e-2)
    result = integrate(problem, method)
    @test all(result.stats.converged)
    @test relative_error(problem, result) < 5e-2
    energy = energy_error(problem, method, result.traces)
    @test maximum(energy) < 2e-2
    @test all(u -> abs(first(u)) < 8eps() && abs(last(u)) < 8eps(), result.solution.u)
    flow, q0, p0 = step_map(problem, method)
    # a finite-difference step for a mass matrix of condition above 500; the default step
    # eps^(1/5) gives 1.19e-5, the δ⁴ truncation of the stencil, and 1e-5 gives 4.94e-10
    defect = MSI.symplecticity_defect(flow, q0, p0; eps_fd = 1e-5).defect
    @test defect < 1e-8
    RUNS["Airy layer"] = (problem = problem, method = method,
        error = relative_error(problem, result), rel_dE = maximum(energy),
        symp_defect = defect)
    # the anchor's energy of each trace, ½ μ Σ θ̇ⱼ² over the nonlinear block 1:2 of the chain
    θs = first.(momentum_history(problem, method))
    anchors = [5e-2 / 2 * sum(((θs[n + 1] .- θs[n]) ./ 0.05)[1:2] .^ 2) for n in 1:20]
    @test isapprox(getfield.(result.traces, :anchor), anchors; rtol = 16eps())
    # energy_error adds the anchor: an anchor energy of (n − 1) δ, far above the field's drift,
    # makes the deviation grow as n − 1
    shifted = [merge(trace, (anchor = (n - 1) * 1e3,))
               for (n, trace) in enumerate(result.traces)]
    deviation = energy_error(problem, method, shifted)
    @test deviation[2] > 1
    @test isapprox(deviation, (0:19) .* deviation[2]; rtol = 1e-6)
end

@testset "The stop of a step scales with the state, $T, s = $s" for T in (Float64, Float32),
    s in (1.0, 1e4)
    # the Airy layer, a linear problem, with its data and the linear block of its fitted
    # parameters scaled by s and the kinetic anchor at μ = 5e-2 s², so that the discrete flow is
    # covariant: the floor of the step equation's residual scales with the state, and so does its
    # round-off bound, so every step passes the residual test, where an absolute stop leaves the
    # steps at s = 1e4 to stall at the round-off of θ
    base = LinearLayer.problem(T = T, timespan = (zero(T), T(1)), timestep = T(0.05))
    problem = LagrangianPDEProblem(base.density;
        ics_function = (x, p) -> map(a -> T(s) .* a, base.ics_function(x, p)),
        bcs_function = base.bcs_function, timespan = base.timespan,
        timestep = base.timestep, xspan = base.xspan, xstep = base.xstep,
        params = base.params)
    θ⁰ = fit_parameters(airy_ansatz(), base, T[-1.2, 2.2, 0, 0, 0])
    linear = setdiff(eachindex(θ⁰), MethodOfLines(airy_ansatz(), θ⁰).nonlinear)
    θ⁰[linear] .*= T(s)
    result = integrate(problem,
        MethodOfLines(airy_ansatz(), θ⁰; anchor = :kinetic, μ = T(5e-2) * T(s)^2))
    @test all(result.stats.converged)
    @test result.solution.u[end] != result.solution.u[0]
    # the solve stops on the max norm at 8 eps plus the bound, which scales as s²; the 2-norm of
    # a residual of n = 5 entries lies within √n of it
    @test all(result.stats.residuals .≤ sqrt(T(5)) .* (8eps(T) .+ result.stats.bounds))
    s > 1 && @test minimum(result.stats.bounds) > 64eps(T)
end

# A density that logs the element type of the values at which it is evaluated.
struct LoggedDensity{L}
    inner::L
    log::Vector{Type}
end
function (d::LoggedDensity)(u, v, w, params)
    push!(d.log, eltype(u))
    return MSI.node_lagrangian(d.inner, u, v, w, params)
end
# the element type under every dual, and the number of duals around it
innermost(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = innermost(V)
innermost(::Type{T}) where {T} = T
dual_depth(::Type{<:ForwardDiff.Dual{<:Any, V}}) where {V} = 1 + dual_depth(V)
dual_depth(::Type) = 0
# the evaluations in T of residuals, at one dual, before the first of a Jacobian, at two
function residual_evaluations_before_jacobian(log, T)
    jacobian = something(findfirst(t -> dual_depth(t) == 2, log), length(log) + 1)
    return count(t -> innermost(t) === T && dual_depth(t) == 1, log[1:(jacobian - 1)])
end

@testset "A step evaluates its residual at the guess once, $(nameof(M)), $T" for M in (
        MethodOfLines, TangentBubbleMethod),
    T in (Float64, Float32)

    base = LinearLayer.problem(T = T, timespan = (zero(T), T(0.05)), timestep = T(0.05))
    log = Type[]
    problem = LagrangianPDEProblem(LoggedDensity(base.density, log);
        ics_function = base.ics_function, bcs_function = base.bcs_function,
        timespan = base.timespan, timestep = base.timestep, xspan = base.xspan,
        xstep = base.xstep, params = base.params)
    θ⁰ = fit_parameters(airy_ansatz(), base, T[-1.2, 2.2, 0, 0, 0])
    RE = MSI.RunningError{T}
    # at the default tolerances the step takes r₀ and β from one evaluation in RunningError{T},
    # its first; a caller's f_abstol turns the bound off, and r₀ comes from an evaluation in T
    @testset "bounded = $bounded" for bounded in (true, false)
        kwargs = bounded ? (;) : (; f_abstol = 16eps(T))
        int = GeometricIntegrator(problem, M(airy_ansatz(), θ⁰; μ = 5e-2); kwargs...)
        # the cache in RunningError{T} evaluates the density at its start, when it is first read
        cache(int, RE)
        empty!(log)
        result = integrate(int)
        n = count(t -> innermost(t) === RE, log)
        first_type = innermost(first(log))
        n_T = residual_evaluations_before_jacobian(log, T)
        # the residual of the first step at its guess, from the start of the run
        c = cache(int)
        MSI.reset!(c)
        x = c.θ0 .+ base.timestep .* c.θ̇0
        M === TangentBubbleMethod && (x = [x; zeros(T, length(x))])
        sol = current(solutionstep(int, GeometricSolution(problem)[0]))
        ps = parameters(gproblem(int))
        empty!(log)
        β = bounded ? MSI.roundoff_bound(x, sol, ps, int) : zero(T)
        n_bound = count(t -> innermost(t) === RE, log)
        empty!(log)
        r = MSI.guess_residual(x, sol, ps, int)
        n_residual = residual_evaluations_before_jacobian(log, T)
        @test n_residual > 0
        # before its first Jacobian the solver evaluates the residual at the guess once, in T
        if bounded
            # the step's own evaluation at the guess is the one in RunningError{T}, first, and
            # none in T
            @test first_type === RE
            @test n == n_bound > 0
            @test n_T == n_residual
            @test only(result.stats.bounds) > 0
        else
            # the step's own evaluation at the guess is one in T
            @test first_type === T
            @test n == 0
            @test n_T == 2 * n_residual
        end
        @test only(result.stats.bounds) == β
        # each norm lies within √n β of the other, as each residual lies within β/2 of the exact
        # one in every entry, beside the rounding of the norms
        @test abs(only(result.stats.initial_residuals) - r) ≤
              sqrt(T(length(x))) * β + 8eps(T) * r
    end
end

@testset "The round-off bound of a method of lines, T = $T" for T in (Float64, Float32)
    # a method of lines solves at f_abstol = 8 eps(T) and f_reltol = 0 in the max norm, and its
    # steps converge at their round-off bound; a tolerance that the caller names other than the
    # default, of either key, turns the bound off, and the default value named keeps it
    problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
    γ = T(SineGordon.lorentz_factor(problem.params))
    method = MethodOfLines(kink_ansatz(), [γ, zero(T)])
    @test MSI.has_roundoff_bound(method)
    o = solver(GeometricIntegrator(problem, method)).options
    @test o.f_abstol == 8 * eps(T)
    @test o.f_reltol == 0
    @test o.norm isa GeometricSolvers.MaxNorm
    bounded(; kw...) = MSI.roundoff_bounded(GeometricIntegrator(problem, method; kw...))
    @test bounded()
    @test !bounded(f_abstol = 16 * eps(T))
    @test !bounded(f_reltol = T(1e-6))
    @test bounded(f_abstol = 8 * eps(T), f_reltol = zero(T))
    @test all(>(0), integrate(problem, method).stats.bounds)
    @test all(iszero, integrate(problem, method; f_abstol = 16 * eps(T)).stats.bounds)
    # the bound is in the norm of the residual test: for the residual `b = z`, `m = |x|`
    x = T[3, -4, 1, 2]
    b, z = zeros(MSI.RunningError{T}, 4), zeros(MSI.RunningError{T}, 4)
    @test MSI.running_bound((b, z) -> (b .= z), b, z, x, Inf) ≈ 4 * eps(T) rtol = 8 * eps(T)
    @test MSI.running_bound((b, z) -> (b .= z), b, z, x) ≈ sqrt(T(30)) * eps(T) rtol = 8 *
                                                                                       eps(T)
    # a method of lines takes the max norm of `m` at its guess, whose 2-norm differs from it
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    sol = current(solutionstep(int, GeometricSolution(problem)[0]))
    ps = parameters(gproblem(int))
    x = nlsolution(int)
    x .= c.θ0 .+ problem.timestep .* c.θ̇0
    F = (b, z) -> MSI.residual!(b, z, sol, ps, int)
    b, z = zeros(MSI.RunningError{T}, 2), zeros(MSI.RunningError{T}, 2)
    β = MSI.roundoff_bound(x, sol, ps, int)
    @test β ≈ MSI.running_bound(F, b, z, x, Inf) rtol = 8 * eps(T)
    @test !isapprox(MSI.running_bound(F, b, z, x, 2), β; rtol = 8 * eps(T))
    # `RunningError` has no method for `mod2pi`, so a chain that calls it runs at a tolerance
    # that the caller names, which turns the bound off (K151)
    wrapped = NestedSymbolicAnsatz(
        NestedSymbolicChain(Affine(1, 1),
            DictionaryLayer(1, (mod2pi,)));
        x_boundary = Free(), ncells = 16, nq = 4)
    named = integrate(problem, MethodOfLines(wrapped, T[1, 1]); f_abstol = 16 * eps(T))
    @test all(named.stats.converged)
    @test named.solution.u[end] != named.solution.u[0]
end

@testset "The discrete action, its anchors and its forcing" begin
    problem = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
    forced = LagrangianPDEProblem(problem.density; ics_function = problem.ics_function,
        bcs_function = problem.bcs_function, solutions = problem.solutions,
        timespan = problem.timespan, timestep = problem.timestep, xspan = problem.xspan,
        xstep = problem.xstep, params = problem.params, forcing = (t, x, p) -> t + x^2)
    ansatz = airy_ansatz()
    θ⁰ = [-0.8, 0.3, 0.2, -0.6, 0.7]
    h = problem.timestep
    tm = 0.3
    nodes, weights = MSI.nested_quadrature(ansatz, problem)
    layout = chain_layout(airy_chain())
    field(x, θ) = 4x * (1 - x) * only(airy_chain()([2x - 1], unflatten(layout, θ)))
    rng = Xoshiro(20261214)
    @testset "pair $k" for k in 1:3
        θa = θ⁰ .+ [randn(rng) for _ in 1:5] ./ 10
        θb = θa .+ [randn(rng) for _ in 1:5] ./ 50
        θm = (θa .+ θb) ./ 2
        θ̇ = (θb .- θa) ./ h
        S(μ, anchor, p = problem) = step_action(
            MethodOfLines(ansatz, θ⁰; anchor, μ, gauge_check = false), p, θa, θb, tm)
        # relative to the action: the difference of two actions carries their round-off
        kinetic = h * 0.3 / 2 * sum(θ̇[1:2] .^ 2)
        @test isapprox(S(0.3, :kinetic), S(0.0, :kinetic) + kinetic; rtol = 16eps())
        positional = -h * 0.3 / 2 * sum((θm[1:2] .- θ⁰[1:2]) .^ 2)
        @test isapprox(S(0.3, :positional), S(0.0, :positional) + positional; rtol = 16eps())
        work = h * sum(weights[r] * (tm + nodes[r]^2) * field(nodes[r], θm)
        for r in eachindex(nodes))
        @test isapprox(S(0.0, :kinetic, forced), S(0.0, :kinetic) + work; rtol = 16eps())
    end
    # a forced run solves the step equation of the action at each step's own midpoint time
    method = MethodOfLines(ansatz, θ⁰; anchor = :kinetic, μ = 0.3)
    history = momentum_history(forced, method)
    bounds = integrate(forced, method).stats.bounds
    # the round-off bound, in the max norm, of the evaluation of `gradient(θ) + datum` at `θ`
    function evaluation_bound(gradient, θ, datum)
        b, z = zeros(MSI.RunningError{Float64}, 5), zeros(MSI.RunningError{Float64}, 5)
        return MSI.running_bound((b, z) -> (b .= gradient(z) .+ datum), b, z, θ, Inf)
    end
    @testset "step $n" for n in 1:2
        (θa, pa), (θb, pb) = history[n], history[n + 1]
        tm = first(forced.timespan) + (n - 1 / 2) * h
        Sa(θ) = ForwardDiff.gradient(ϑ -> step_action(method, forced, ϑ, θb, tm), θ)
        Sb(θ) = ForwardDiff.gradient(ϑ -> step_action(method, forced, θa, ϑ, tm), θ)
        # the solve stops at 8 eps plus the step's bound `bounds[n]`; the evaluation here and the
        # solver's each carry the error `u m`, which the bound `2u ‖m‖∞` of this evaluation covers
        @test maximum(abs, Sa(θa) .+ pa) ≤ 8eps() + bounds[n] + evaluation_bound(Sa, θa, pa)
        # `pb` and this gradient are two evaluations of `∂S/∂θb`, each to `u m`
        @test maximum(abs, Sb(θb) .- pb) ≤ evaluation_bound(Sb, θb, 0)
        @test θb != θa
    end
    # the positional anchor's energy of each trace, ½ μ Σ (θₘ,ⱼ − θ⁰ⱼ)² over the block 1:2, with θ
    # and the trace of each step read from one run, from the fitted start of the Airy layer to
    # t = 0.5 at μ = 3, where every step converges in at most 4 iterations
    short = LinearLayer.problem(T = Float64, timespan = (0.0, 0.5), timestep = 0.05)
    θfit = fit_parameters(ansatz, short, [-1.2, 2.2, 0, 0, 0])
    int = GeometricIntegrator(short,
        MethodOfLines(ansatz, θfit; anchor = :positional, μ = 3.0))
    c = cache(int)
    θs, traces = [copy(c.θ0)], Float64[]
    solve!(init(GeometricSolution(short), int, 1, ntime(short);
        callback = (run, n, status) -> (push!(θs, copy(c.θ));
            push!(traces, MSI.top_trace(c).anchor))))
    @test length(MSI.solve_stats(c).converged) == 10
    @test all(MSI.solve_stats(c).converged)
    anchors = [3.0 / 2 * sum((((θs[n] .+ θs[n + 1]) ./ 2)[1:2] .- θfit[1:2]) .^ 2)
               for n in 1:10]
    @test all(>(0), anchors)
    @test isapprox(traces, anchors; rtol = 16eps())
    # reset! leaves no trace of the run: the trace is that of a new cache
    @test any(!iszero, MSI.top_trace(c).u) && MSI.top_trace(c).anchor > 0
    MSI.reset!(c)
    fresh = cache(GeometricIntegrator(short,
        MethodOfLines(ansatz, θfit; anchor = :positional, μ = 3.0)))
    @test MSI.top_trace(c) == MSI.top_trace(fresh)
    # θ̇⁰ is the weighted least-squares fit of an initial velocity outside the tangent space, and
    # p₀ = ∂L̄/∂θ̇ there
    moving = LagrangianPDEProblem(problem.density;
        ics_function = (x, p) -> (s = problem.ics_function(x, p);
            merge(s, (v = sinpi.(3 .* x) .* (1 .+ x) .+ 0 .* s.v,))),
        bcs_function = problem.bcs_function, timespan = problem.timespan,
        timestep = problem.timestep, xspan = problem.xspan, xstep = problem.xstep,
        params = problem.params)
    c = cache(GeometricIntegrator(moving, MethodOfLines(ansatz, θ⁰)))
    J = reduce(vcat, [ForwardDiff.gradient(θ -> field(x, θ), θ⁰)' for x in nodes])
    v0 = sinpi.(3 .* nodes) .* (1 .+ nodes)
    θ̇⁰ = (sqrt.(weights) .* J) \ (sqrt.(weights) .* v0)
    @test norm(J * θ̇⁰ .- v0) > 1e-2 * norm(v0)
    @test isapprox(c.θ̇0, θ̇⁰; rtol = 1e-10)
    # the layer's kinetic density is ½ v², so p₀ = Σ_r w_r v_r ∂v_r/∂θ̇ = Jᵀ W J θ̇⁰; θ̇⁰ is large
    # here, and v = J θ̇⁰ cancels to about 1e-12 of p₀
    @test isapprox(c.p0, J' * (weights .* (J * c.θ̇0)); rtol = 1e-10)
end

@testset "Guards" begin
    sine_gordon = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05)
    layer = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.05)
    wave = PeriodicVectorWave.problem()
    build(problem, method) = () -> GeometricIntegrator(problem, method)
    raw = NestedSymbolicAnsatz(raw_chain(); x_boundary = Free(), ncells = 16, nq = 4)
    θraw = collect(range(0.3, 1.1; length = 8))
    # the gauge check evaluates the tangent map in Float64 at either precision: in Float32 the
    # raw PR chain's map, its columns scaled to unit norm, has its three smallest singular values
    # at 1.2e-8 to 9.7e-8 of the largest, the round-off of Float32 above the rank rule's 1e-11,
    # and would show nullity 0
    @testset "gauge at T = $T" for T in (Float64, Float32)
        layerT = LinearLayer.problem(T = T, timespan = (zero(T), one(T)), timestep = T(0.05))
        @test refuses(build(layerT, MethodOfLines(raw, θraw)), ArgumentError,
            r"^the tangent map ∂u/∂θ at the initial parameters has nullity 3 ")
        @test cache(GeometricIntegrator(layerT, MethodOfLines(raw, θraw; gauge_check = false))) isa
              MSI.MethodOfLinesCache{T}
        @test refuses(build(layerT, MethodOfLines(airy_ansatz(), [-1.2, 2.2, 0, 0, 0])),
            ArgumentError, r"^the tangent map ∂u/∂θ at the initial parameters has nullity 2 ")
    end
    # two scalar linear layers, u = W₂ W₁ x, have the one gauge (W₁, W₂) ↦ (s W₁, W₂ / s)
    scaling = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(1, 1), Linear(1, 1));
        x_boundary = Free(), ncells = 4)
    @test refuses(build(layer, MethodOfLines(scaling, [0.5, 2.0])), ArgumentError,
        r"^the tangent map ∂u/∂θ at the initial parameters has nullity 1 ")
    # the gauge check scales each column of the tangent map to unit norm, which keeps its rank:
    # with the Airy chain's linear block scaled by s, the smallest singular value of the scaled
    # map stays at 5.3e-6 of the largest at every s, and the scaling chain's gauge at 1e-16, on
    # either side of the rule's 1e-11; on the unscaled map, whose nonlinear columns scale with s,
    # the rule counts nullity 1 for the Airy chain at s = 1e-8, 1e7 and 1e8
    θfit = fit_parameters(airy_ansatz(), layer, [-1.2, 2.2, 0, 0, 0])
    @testset "gauge at amplitude s = $s" for s in (1e-8, 1.0, 1e7, 1e8)
        θs = [θfit[1:2]; s .* θfit[3:5]]
        @test cache(GeometricIntegrator(layer, MethodOfLines(airy_ansatz(), θs))) isa
              MSI.MethodOfLinesCache{Float64}
        @test refuses(build(layer, MethodOfLines(scaling, [0.5, 2.0 * s])), ArgumentError,
            r"^the tangent map ∂u/∂θ at the initial parameters has nullity 1 ")
    end
    @test refuses(() -> MethodOfLines(airy_ansatz(), [1.0, 2.0, 3.0]), ArgumentError,
        r"^the chain has 5 parameters, got 3$")
    @test refuses(() -> MethodOfLines(airy_ansatz(), [NaN, 2.2, 1, 1, 1]), ArgumentError,
        r"^the parameters must be finite")
    @test refuses(() -> MethodOfLines(airy_ansatz(), [Inf, 2.2, 1, 1, 1]), ArgumentError,
        r"^the parameters must be finite")
    # a finite BigFloat beyond floatmax(Float64) is stored as Inf, so it is refused
    @test refuses(() -> MethodOfLines(airy_ansatz(), [big(10)^400, 2.2, 1, 1, 1]),
        ArgumentError, r"^the parameters must be finite")
    @testset "μ = $μ" for μ in (-1, -eps(), NaN, Inf, big(10)^400)
        @test refuses(() -> MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1]; μ),
            ArgumentError, r"^μ must be finite and non-negative")
    end
    @test refuses(() -> MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1]; anchor = :mass),
        ArgumentError, r"^anchor must be :kinetic or :positional, got :mass$")
    @test refuses(
        () -> MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1]; anchor = "kinetic"),
        ArgumentError, r"^anchor must be :kinetic or :positional, got \"kinetic\"$")
    @test refuses(build(wave, MethodOfLines(kink_ansatz(), [1.0, 0.0])), DimensionMismatch,
        r"^the chain has 1 outputs and the problem 2 components$")
    @test refuses(
        build(wave, MethodOfLines(periodic_ansatz(; modes = (1,)), zeros(8) .+ 0.1)),
        DimensionMismatch, r"^the chain has 4 inputs and the embedding of Periodic\(\)")
    @test refuses(
        build(wave,
            MethodOfLines(periodic_ansatz(; quadrature_span = (0, 1)), [
                0.5, 0, 0, 0.5, 0, 0, 0, 0])),
        ArgumentError, r"^a periodic ansatz integrates over the problem's xspan")
    dirichlet_kink = NestedSymbolicAnsatz(kink_chain(); x_boundary = Dirichlet(), ncells = 8)
    @test refuses(
        build(sine_gordon, MethodOfLines(dirichlet_kink, [1.0, 0.0])), ArgumentError,
        r"^a Dirichlet ansatz vanishes at both ends; the problem's side data of u at t = 0\.0 ")
    # side data that vanish at t₀ and not after it: the bubble cannot follow them, so the cache
    # reads every time of the run and refuses the first nonzero one
    moving = LagrangianPDEProblem(layer.density; ics_function = layer.ics_function,
        bcs_function = (t, p) -> (left = (u = layer.bcs_function(t, p).left.u .+ t,),
            right = layer.bcs_function(t, p).right),
        timespan = layer.timespan, timestep = layer.timestep, xspan = layer.xspan,
        xstep = layer.xstep, params = layer.params)
    @test refuses(build(moving, MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1])),
        ArgumentError,
        r"^a Dirichlet ansatz vanishes at both ends; the problem's side data of u at t = 0\.05 ")
    @test refuses(
        () -> energy_error(layer, MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1]), []),
        ArgumentError, r"^the run stored no trace, so it has no energy")
    @test refuses(
        () -> fit_parameters(airy_ansatz(), layer, [-1.2, 2.2, 0]), DimensionMismatch,
        r"^start has 3 entries and the chain")
    @test refuses(() -> NestedSymbolicAnsatz(kink_chain(); x_boundary = :free, ncells = 4),
        ArgumentError, r"^x_boundary must be Free\(\), Dirichlet\(\) or Periodic\(\)")
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); x_boundary = InflowOutflow(), ncells = 4),
        ArgumentError,
        r"^x_boundary must be Free\(\), Dirichlet\(\) or Periodic\(\), got (MultisymplecticIntegrators\.)?InflowOutflow\(\)")
    @testset "modes = $modes" for modes in ((), (1.5,), (1, -1), [1, 2])
        @test refuses(
            () -> NestedSymbolicAnsatz(kink_chain(); x_boundary = Periodic(), modes,
                ncells = 4),
            ArgumentError, r"^modes must be a tuple of positive integers")
    end
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, quadrature_span = (0, Inf)),
        ArgumentError, r"^quadrature_span must be two finite increasing numbers")
    # the side data a Dirichlet ansatz accepts: at most √eps(T) max(1, max|u₀|), here √eps
    # because the Airy layer's initial data stays below 1
    @test maximum(abs, layer.ics.u) < 1
    lifted(δ, side) = LagrangianPDEProblem(
        layer.density; ics_function = layer.ics_function,
        bcs_function = (t, p) -> (s = layer.bcs_function(t, p);
            merge(s, (; side => merge(getfield(s, side), (u = getfield(s, side).u .+ δ,))))),
        timespan = layer.timespan, timestep = layer.timestep, xspan = layer.xspan,
        xstep = layer.xstep, params = layer.params)
    airy_method = MethodOfLines(airy_ansatz(), [-1.2, 2.2, 1, 1, 1])
    @testset "side data lifted at the $side end" for side in (:left, :right)
        @test cache(GeometricIntegrator(lifted(sqrt(eps()) / 2, side), airy_method)) isa
              MSI.MethodOfLinesCache{Float64}
        @test refuses(build(lifted(2sqrt(eps()), side), airy_method), ArgumentError,
            r"^a Dirichlet ansatz vanishes at both ends")
    end
    # a span of finite ends whose length overflows, here or in the element type of the problem
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4,
            quadrature_span = (-1e308, 1e308)),
        ArgumentError, r"^quadrature_span \(-1\.0e308, 1\.0e308\) has no finite positive length")
    wide = NestedSymbolicAnsatz(kink_chain(); ncells = 4, quadrature_span = (0, 1e39))
    sine_gordon32 = SineGordon.problem(T = Float32, timespan = (0.0f0, 2.0f0),
        timestep = 0.05f0)
    @test refuses(() -> MSI.nested_quadrature(wide, sine_gordon32), ArgumentError,
        r"^quadrature_span \(0\.0, 1\.0e39\) has no finite positive length in Float32$")
    @test MSI.nested_quadrature(wide, sine_gordon) isa
          Tuple{Vector{Float64}, Vector{Float64}}
    # two ends 1e-10 apart are one Float32
    narrow = NestedSymbolicAnsatz(kink_chain(); ncells = 4, quadrature_span = (
        1, 1 + 1e-10))
    @test refuses(() -> MSI.nested_quadrature(narrow, sine_gordon32), ArgumentError,
        r"^quadrature_span \(1\.0, 1\.0000000001\) has no finite positive length in Float32$")
    @test MSI.nested_quadrature(narrow, sine_gordon) isa
          Tuple{Vector{Float64}, Vector{Float64}}
    @test refuses(() -> NestedSymbolicAnsatz(kink_chain(); ncells = 2^62, nq = 4),
        ArgumentError, r"^ncells nq = 18446744073709551616 nodes exceed typemax\(Int\)$")
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, quadrature_span = (1, 1)),
        ArgumentError, r"^quadrature_span must be two finite increasing numbers")
    @test refuses(() -> NestedSymbolicAnsatz(kink_chain(); ncells = 0), ArgumentError,
        r"^ncells must be at least 1")
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, nq = 0), ArgumentError,
        r"^nq must be at least 1")
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); x_boundary = Periodic(), modes = (1, 0),
            ncells = 4),
        ArgumentError, r"^modes must be a tuple of positive integers")
    @test refuses(
        () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, quadrature_span = (1, 0)),
        ArgumentError, r"^quadrature_span must be two finite increasing numbers")
end

@testset "The fit of a chain without a linear block" begin
    # the kink chain has no linear block, so the fit is the plain Gauss–Newton of every parameter
    problem = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05)
    γ = SineGordon.lorentz_factor(problem.params)
    θ = fit_parameters(kink_ansatz(), problem, [1.0, 0.1])
    @test isapprox(θ, [γ, 0]; atol = 1e-10)
end

@testset "The fit of a chain with a linear block" begin
    # the variable projection solves the linear block from the nonlinear parameters at each
    # iterate, so its fit does not depend on the start of the linear block; a Gauss–Newton over all
    # five parameters from the second start reaches another minimum, of residual 1.7e-4 against
    # 8.9e-4
    @testset "T = $T" for T in (Float64, Float32)
        problem = LinearLayer.problem(T = T, timespan = (zero(T), one(T)), timestep = T(0.05))
        θa = fit_parameters(airy_ansatz(), problem, [-1.2, 2.2, 0, 0, 0])
        θb = fit_parameters(airy_ansatz(), problem, [-1.2, 2.2, 10, -10, 5])
        assert_no_upcast(θb, T)
        @test isapprox(θa, θb; rtol = 8 * eps(T))
    end
end

@testset "The status of a step, T = $T" for T in (Float64, Float32)
    options = GeometricSolvers.Options(T; f_abstol = 64 * eps(T), x_abstol = zero(T),
        x_reltol = 4 * eps(T))
    x = T[3, 4]  # ‖x‖₂ = 5, so the step test holds for ‖Δx‖₂ ≤ s = 4 eps(T) ‖x‖₂
    s = 4 * eps(T) * norm(x)
    status(code, stepnorm, fnorm) = GeometricSolvers.SolverStatus{T}(
        code, Int32(3), T(fnorm), T(stepnorm), Int32(0), false)
    STALLED = GeometricSolvers.STALLED
    # the residual bound ‖J‖_F s at ‖J‖_F = 3 and 700, the residual at half and at twice the bound
    @testset "$(code), ‖Δx‖₂ = $(stepnorm), ‖F‖₂ = $(fnorm), ‖J‖_F = $(J)" for (
        code, stepnorm, fnorm, J, returned) in (
        (GeometricSolvers.SUCCESS, 1, 3s / 2, 3, GeometricSolvers.SUCCESS),
        (STALLED, 0, 3s / 2, 3, GeometricSolvers.SUCCESS),
        (STALLED, 0, 700s / 2, 700, GeometricSolvers.SUCCESS),
        (STALLED, 0, 2 * 3s, 3, STALLED),
        (STALLED, 0, 2 * 700s, 700, STALLED),
        (STALLED, s / 2, 3s / 2, 3, GeometricSolvers.SUCCESS),
        (STALLED, s, 3s / 2, 3, GeometricSolvers.SUCCESS),
        (STALLED, nextfloat(s), 3s / 2, 3, STALLED),
        (STALLED, 0, 3s / 2, Inf, STALLED),
        (STALLED, 0, 3s / 2, NaN, STALLED),
        (STALLED, 0, NaN, 3, STALLED),
        (GeometricSolvers.MAXITERS, s / 2, 3s / 2, 3, GeometricSolvers.MAXITERS),
        (GeometricSolvers.LINESEARCH_FAILED, s / 2, 3s / 2, 3,
        GeometricSolvers.LINESEARCH_FAILED))
        input = status(code, stepnorm, fnorm)
        # the Jacobian's norm is read only for a stall within the step test
        reads = code == STALLED && input.stepnorm ≤ s
        jacobian_norm = reads ? () -> T(J) : () -> error("the Jacobian's norm was read")
        output = MSI.step_status(input, x, options, jacobian_norm)
        @test output.code == returned
        @test output.iterations == input.iterations
        @test isequal(output.fnorm, input.fnorm)
        @test output.stepnorm == input.stepnorm
        @test output.step_failures == input.step_failures
    end
    # an x whose norm is not finite makes no step test: the status stays STALLED
    @testset "STALLED at x = $y" for y in (T[Inf, 1], T[NaN, 1])
        @test MSI.step_status(status(STALLED, 1e3, 3s / 2), y, options,
            () -> error("the Jacobian's norm was read")).code == STALLED
    end
end

@testset "The Airy layer with the positional anchor to t = 1" begin
    # a line search that ends on a step of norm zero far from the root stays STALLED: every step
    # recorded converged has the residual of a solution, and the record follows the codes
    problem = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
    θ⁰ = fit_parameters(airy_ansatz(), problem, [-1.2, 2.2, 0, 0, 0])
    result = integrate(problem, MethodOfLines(airy_ansatz(), θ⁰; anchor = :positional, μ = 3.0))
    converged = result.stats.converged
    @test length(converged) == 20
    # the solve stops on the max norm of the residual at 8 eps plus the step's round-off bound,
    # so the 2-norm of a residual of n = 5 entries lies within √n of it
    stop = sqrt(5) .* (8eps() .+ result.stats.bounds)
    @test all(result.stats.residuals[converged] .≤ stop[converged])
    stats = result.solution.stats
    @test count(!, converged) == stats.nstalled + stats.nmaxiters + stats.nlinesearchfail
end

@testset "The kink under on_failure = :error" begin
    # every step of the kink returns SUCCESS, so the run under :error ends without an error
    problem = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05)
    γ = SineGordon.lorentz_factor(problem.params)
    result = integrate(problem, MethodOfLines(kink_ansatz(), [γ, 0.0]); on_failure = :error)
    @test result.solution.retcode == ReturnCode.Success
    @test result.solution.stats.nstalled == 0
    @test result.solution.stats.naccept == 40
    @test all(result.stats.converged)
    # one Newton iteration a step leaves steps at MAXITERS, and the record follows the codes:
    # the kink's guess is exact, so its steps converge in one iteration, and the Airy layer, whose
    # steps take more than one at the default stop, has the steps that do not
    layer = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
    θ⁰ = fit_parameters(airy_ansatz(), layer, [-1.2, 2.2, 0, 0, 0])
    method = MethodOfLines(airy_ansatz(), θ⁰; anchor = :kinetic, μ = 5e-2)
    @test minimum(integrate(layer, method).stats.iterations) > 1
    capped = integrate(layer, method; max_iterations = 1)
    failed = capped.solution.stats.nmaxiters + capped.solution.stats.nstalled +
             capped.solution.stats.nlinesearchfail
    @test capped.solution.stats.nmaxiters > 0
    @test count(!, capped.stats.converged) == failed
end

@testset "The quality entries on the forced problem" begin
    @testset "$name, T = $T, D = $D" for (name, T, D) in Iterators.product(
        ("method of lines", "method of lines (symbolic)"), QUALITY_TYPES, QUALITY_COMPONENTS)
        make = Dict(QUALITY_METHODS)[name]
        problem = quality_forced_problem(T, D)
        method = make(T, D)
        result = integrate(problem, method)
        @test length(result.stats.converged) == 2
        @test all(result.stats.converged)
        @test result.solution.u[end] != result.solution.u[0]
        assert_no_upcast(result.solution.u[end], T)
    end
end

@testset "The embeddings" begin
    layout = chain_layout(periodic_chain())
    θ = [0.6, -0.2, 0.3, 0.5, -0.4, 0.1, 0.7, -0.3]
    W = reshape(θ, 2, 4)
    span = (0.5, 2.0)
    ansatz = periodic_ansatz()
    @testset "x = $x" for x in (0.5, 0.9, 1.7, 2.0)
        φ = 2π * (x - 0.5) / 1.5
        features = [cos(φ), sin(φ), cos(3φ), sin(3φ)]
        @test MSI.nested_field(ansatz, unflatten(layout, θ), x, span) ≈ W * features rtol = 16eps()
    end
    kink = NestedSymbolicAnsatz(kink_chain(); x_boundary = Dirichlet(), ncells = 4)
    klayout = chain_layout(kink_chain())
    @testset "Dirichlet at x = $x" for x in (0.5, 1.1, 2.0)
        ξ = 2 * (x - 0.5) / 1.5 - 1
        bubble = 4 * (x - 0.5) * (2.0 - x) / 1.5^2
        @test only(MSI.nested_field(kink, unflatten(klayout, [0.7, 0.2]), x, span)) ≈
              bubble * 4atan(exp(0.7ξ + 0.2)) atol = 16eps()
    end
end

# The bytes that one call of `f` allocates, measured after a first call and with the collector off.
function call_allocations(f::F, ansatz::A, ps::P, x::X, span::S) where {F, A, P, X, S}
    f(ansatz, ps, x, span)
    GC.enable(false)
    try
        return @allocated f(ansatz, ps, x, span)
    finally
        GC.enable(true)
    end
end

@testset "The field allocates what the chain at its input allocates, T = $T" for T in (
    Float64, Float32)
    # the field of the default selection computes the chain's input and, for Dirichlet(), the
    # bubble, and none of the slopes that the symbolic kernels read
    span = (T(0.5), T(2))
    x = ForwardDiff.Dual{Nothing}(T(0.7), one(T), zero(T))
    function dirichlet_reference(ansatz, ps, x, span)
        input, bubble = MSI.nested_input(ansatz.x_boundary, ansatz, x, span)
        return bubble .* ansatz.chain(input, ps)
    end
    function periodic_reference(ansatz, ps, x, span)
        return ansatz.chain(MSI.nested_input(ansatz.x_boundary, ansatz, x, span), ps)
    end
    cases = (
        ("Dirichlet()",
            NestedSymbolicAnsatz(kink_chain(); x_boundary = Dirichlet(), ncells = 4),
            dirichlet_reference),
        ("Periodic(), modes = (1, 3)", periodic_ansatz(), periodic_reference))
    @testset "$name" for (name, ansatz, reference) in cases
        ps = params(NeuralNetwork(ansatz.chain, T))
        u = MSI.nested_field(ansatz, ps, x, span)
        @test u == reference(ansatz, ps, x, span)
        @test eltype(u) === typeof(x)
        @test call_allocations(MSI.nested_field, ansatz, ps, x, span) ≤
              call_allocations(reference, ansatz, ps, x, span)
    end
end

@testset "The composite rule" begin
    # nq Gauss nodes per cell integrate a polynomial of degree 2nq − 1 exactly on every cell; the
    # even degree 2nq − 2 has a nonzero integral on both spans, a sum of positive terms
    layer = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.05)
    @testset "$(name)" for (name, ansatz, (a, b)) in (
        ("Airy rule on xspan", airy_ansatz(), (0.0, 1.0)),
        ("kink rule on (−16, 16)", kink_ansatz(), (-16.0, 16.0)))
        nodes, weights = MSI.nested_quadrature(ansatz, layer)
        @test length(nodes) == ansatz.ncells * ansatz.nq
        @test all(x -> a < x < b, nodes)
        degree = 2 * ansatz.nq - 2
        exact = (b^(degree + 1) - a^(degree + 1)) / (degree + 1)
        @test isapprox(sum(weights), b - a; rtol = 16eps())
        @test isapprox(sum(weights .* nodes .^ degree), exact; rtol = 1e3eps())
    end
end

@testset "The Pareto record of the three cases" begin
    # the pullback conditioning of each case at its start, and the kink's normal-manifold residual;
    # measured on the chains: the kink's cond_M = 1.62 in both precisions and its R⊥ = 2.2e-15
    # (Float64) and 1.3e-6 (Float32), 0.297 without a_curv; the rotating wave's cond_M − 1 = 6 eps
    # (Float64) and 5 eps (Float32), its M a multiple of the identity because ∂²L/∂v² = 1 and the
    # rule of 16 cells sums e^{imφ} exactly for 0 < |m| ≤ 6; the Airy layer's cond_M = 6.1e3
    a = PeriodicVectorWave.default_parameters().a
    @testset "T = $T" for T in (Float64, Float32)
        sine_gordon = SineGordon.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(sine_gordon.params))
        M, c = mass_matrix(sine_gordon, MethodOfLines(kink_ansatz(), [γ, zero(T)]))
        kink = MSI.legendre_nondegeneracy(M)
        @test kink.nondegenerate
        @test isfinite(kink.cond)
        @test floats_of_type(kink, T)
        R⊥ = kink_normal_residual(sine_gordon, c)
        @test R⊥.residual ≤ 64 * eps(T)
        @test floats_of_type(R⊥, T)
        # the kink moves on its manifold, so a_pde = a_curv: without a_curv the residual is O(1)
        @test kink_normal_residual(sine_gordon, c; curvature = false).residual > 0.1
        wave = PeriodicVectorWave.problem(T = T, timestep = T(0.05))
        M, _ = mass_matrix(wave, MethodOfLines(periodic_ansatz(), [a, 0, 0, a, 0, 0, 0, 0]))
        rotating = MSI.legendre_nondegeneracy(M)
        @test rotating.nondegenerate
        @test rotating.cond ≤ 1 + 64 * eps(T)
        @test floats_of_type(rotating, T)
        if T === Float64
            airy = RUNS["Airy layer"]
            M, _ = mass_matrix(airy.problem, airy.method)
            layer = MSI.legendre_nondegeneracy(M)
            @test layer.nondegenerate
            @test isfinite(layer.cond)
            conds = Dict("kink" => kink.cond, "rotating wave" => rotating.cond,
                "Airy layer" => layer.cond)
            records = [(label = label, dof = length(RUNS[label].method.parameters),
                           error = RUNS[label].error, rel_dE = RUNS[label].rel_dE,
                           cond_M = conds[label],
                           R_perp = label == "kink" ? R⊥.residual : NaN,
                           symp_defect = RUNS[label].symp_defect)
                       for label in ("kink", "rotating wave", "Airy layer")]
            summary = MSI.pareto_frontier_summary(records)
            @test length(summary.rows) == 3
            @test all(row -> floats_of_type(row, T), summary.rows)
        end
    end
end

# The state `(u, v, w)` of `(θ, θ̇)` that `field_state!` gives at the points, component-major, and
# the tangent map of `tangent_map` there, as `J`.
function node_states(method, problem, points, θ, θ̇)
    T = eltype(θ)
    n = components(problem) * length(points)
    u, v, w = zeros(T, n), zeros(T, n), zeros(T, n)
    MSI.field_state!(u, v, w, method, problem, points, θ, θ̇)
    return (u = u, v = v, w = w, J = MSI.tangent_map(method, problem, points, θ))
end

# Whether `s` agrees with the reference `f` within `tol` times the largest magnitude of `f`: the
# bound of a comparison and of its must-fail control alike.
agrees(s, f, tol) = maximum(abs, s .- f) ≤ tol * maximum(abs, f)

# `f` with its entry of largest magnitude moved by `factor` times that magnitude.
function moved_largest(f, factor)
    g = copy(f)
    i = argmax(abs.(g))
    g[i] += factor * abs(g[i])
    return g
end

# A refusal whose shown message holds the phrase.
function throws_showing(f, ::Type{E}, phrase::AbstractString) where {E}
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa E && occursin(phrase, sprint(showerror, err))
end

@testset "The selection of the derivatives" begin
    # the selection is the type of the kernels: nothing for ForwardDiff's, and the chain's
    # ChainKernels for the symbolic ones
    fd = NestedSymbolicAnsatz(kink_chain(); ncells = 4)
    named = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :forwarddiff)
    sym = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :symbolic)
    @test fd.kernels === nothing && named.kernels === nothing
    @test fd isa MSI.ForwardDiffNestedAnsatz && !(fd isa MSI.KernelNestedAnsatz)
    @test sym.kernels isa MSI.ChainKernels
    @test sym isa MSI.KernelNestedAnsatz && !(sym isa MSI.ForwardDiffNestedAnsatz)
    @test endswith(sprint(show, fd), ", derivatives = :forwarddiff")
    @test endswith(sprint(show, sym), ", derivatives = :symbolic")
    @testset "derivatives = $(repr(d))" for d in (:zygote, "symbolic")
        @test refuses(
            () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = d),
            ArgumentError, r"^derivatives must be :forwarddiff or :symbolic, got ")
    end
end

@testset "The parameters of a symbolic ansatz" begin
    ansatz = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :symbolic)
    @testset "$(eltype(θ⁰))" for θ⁰ in ([1, 0], [true, false], Any[1.0, 0.0])
        method = MethodOfLines(ansatz, θ⁰)
        @test method.parameters isa Vector{Float64}
        @test method.parameters == [1, 0]
    end
end

@testset "The kernels are built by the constructor" begin
    # SNN traces the chain with symbolic variables: a branch on one throws a TypeError, and
    # `mod2pi` has no method for them; neither chain is integrated nor cached here
    branch = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (x -> x > 0 ? x :
                                                                        zero(x),)))
    rounding = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (mod2pi,)))
    @test throws_showing(
        () -> NestedSymbolicAnsatz(branch; ncells = 4, derivatives = :symbolic), TypeError,
        "non-boolean (Symbolics.Num)")
    # the error is SymbolicNeuralNetworks' own, raised while it traces the chain; no guard of
    # this package writes it
    # ast-grep-ignore: test-throws-bare-type
    @test_throws MethodError NestedSymbolicAnsatz(rounding; ncells = 4, derivatives = :symbolic)
    @test NestedSymbolicAnsatz(branch; ncells = 4).kernels === nothing
    @test NestedSymbolicAnsatz(rounding; ncells = 4, derivatives = :forwarddiff).kernels ===
          nothing
end

@testset "A symbolic chain with no parameters" begin
    ansatz = NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 1)); ncells = 4,
        derivatives = :symbolic)
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        @test refuses(() -> integrate(problem, MethodOfLines(ansatz, T[])), ArgumentError,
            r"^gauge_nullity_audit: J must be non-empty$")
    end
end

@testset "The symbolic node state and tangent map against ForwardDiff" begin
    # on xspan = (0.5, 2.0), of length 1.5, so that the factors 2/L and 2π/L of the embeddings'
    # slopes are not 1; on these cases u, v, w and J agree with ForwardDiff to at most
    # 1.07 eps(T) max|fd|
    cases = (
        ("kink, Free()", kink_chain(), (; x_boundary = Free()), [1.3, 0.2], 1),
        ("kink, Dirichlet()", kink_chain(), (; x_boundary = Dirichlet()), [1.3, 0.2], 1),
        ("Airy, Dirichlet()", airy_chain(), (; x_boundary = Dirichlet()),
            [-1.2, 2.2, 0.3, -0.4, 0.5], 1),
        ("periodic, Periodic()", periodic_chain(),
            (; x_boundary = Periodic(), modes = (1, 3)),
            [0.5, 0, 0, 0.5, 0.1, -0.2, 0.3, 0.05], 2),
        ("polynomial and linear, Free()",
            NestedSymbolicChain(PolynomialLayer(1, 2), Linear(2, 2)), (;
                x_boundary = Free()),
            [0.1, 0.2, -0.3, 0.4], 2),
        ("one parameter, Free()", NestedSymbolicChain(Linear(1, 1)),
            (; x_boundary = Free()),
            [0.7], 1))
    built_cases = map(cases) do (name, chain, embedding, θ64, D)
        ansätze = map(
            d -> NestedSymbolicAnsatz(chain; ncells = 4, nq = 4, derivatives = d,
                embedding...),
            (:forwarddiff, :symbolic))
        (name, ansätze, θ64, D)
    end
    @testset "T = $T" for T in (Float64, Float32)
        @testset "$name" for (name, ansätze, θ64, D) in built_cases
            problem = SineGordon.problem(T = T, D = D, xspan = (T(0.5), T(2)))
            θ = T.(θ64)
            θ̇ = length(θ) == 1 ? T[-0.5] :
                collect(range(T(-0.5), T(0.6); length = length(θ)))
            fd, sym = map(ansätze) do ansatz
                nodes = first(MSI.nested_quadrature(ansatz, problem))
                @test length(nodes) == 16
                node_states(MethodOfLines(ansatz, θ), problem, nodes, θ, θ̇)
            end
            # the two selections evaluate the same derivatives with their rounded operations in
            # another order, so they differ by a few rounding errors of the largest term, within the
            # few-ulp bound 8 eps(T) max|fd|; a move of the largest entry by 9 eps(T) fails it
            @testset "$k" for k in (:u, :v, :w, :J)
                @test agrees(sym[k], fd[k], 8 * eps(T))
                @test !agrees(moved_largest(fd[k], 9 * eps(T)), fd[k], 8 * eps(T))
                assert_no_upcast(sym[k], T)
                assert_no_upcast(fd[k], T)
            end
        end
    end
end

@testset "The symbolic kink at its overflow points" begin
    # exp(1.3x + 0.2) overflows above x ≈ 545.8 in Float64 and 68.1 in Float32, and underflows to 0
    # at the negative points
    ansätze = map(d -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = d),
        (:forwarddiff, :symbolic))
    @testset "T = $T" for (T, points) in (
        (Float64, [-1.3e8, -100, 100, 1.3e8, 1e300]), (Float32, [60, 100, 1.3e8, Inf]))
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[1.3, 0.2], T[0.4, -0.7]
        xs = T.(points)
        fd, sym = map(ansätze) do ansatz
            node_states(MethodOfLines(ansatz, θ), problem, xs, θ, θ̇)
        end
        finite = T === Float64 ? (2:3) : (1:1)
        @testset "$k" for k in (:u, :v, :w, :J)
            @test isfinite.(sym[k]) == isfinite.(fd[k])
            @test all(isfinite, k === :J ? sym[k][finite, :] : sym[k][finite])
            assert_no_upcast(sym[k], T)
            assert_no_upcast(fd[k], T)
        end
    end
end

@testset "The symbolic slope where the value of a linear chain overflows" begin
    # u = 2x overflows at x = floatmax / 1.5, and its slope w = 2 stays finite
    ansätze = map(
        d -> NestedSymbolicAnsatz(NestedSymbolicChain(Linear(1, 1)); ncells = 4,
            derivatives = d), (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[2], T[0.5]
        xs = T[floatmax(T) / 3, floatmax(T) / 1.5]
        fd, sym = map(ansätze) do ansatz
            node_states(MethodOfLines(ansatz, θ), problem, xs, θ, θ̇)
        end
        @test isinf(sym.u[2]) && isinf(fd.u[2])
        @test sym.w == fd.w == T[2, 2]
        assert_no_upcast(sym.w, T)
        assert_no_upcast(sym.u, T)
    end
end

@testset "The symbolic step equation and integrations against ForwardDiff" begin
    kink_pair = map(d -> kink_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    airy_pair = map(d -> airy_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    periodic_pair = map(d -> periodic_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    @testset "The symbolic step equation against ForwardDiff, T = $T" for T in (Float64, Float32)
        sine_gordon = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(sine_gordon.params))
        a = PeriodicVectorWave.default_parameters().a
        cases = (
            ("kink", sine_gordon, kink_pair, [γ, 0], (;), true),
            ("Airy layer",
                LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
                airy_pair, [-1.2, 2.2, 1, 1, 1],
                (anchor = :kinetic, μ = 5e-2), false),
            ("rotating wave", PeriodicVectorWave.problem(T = T, timestep = T(0.05)),
                periodic_pair, [a, 0, 0, a, 0, 0, 0, 0], (;), true))
        @testset "$name" for (name, problem, pair, θ⁰, kwargs, velocity) in cases
            methods = map(an -> MethodOfLines(an, θ⁰; kwargs...), pair)
            ints = map(m -> GeometricIntegrator(problem, m), methods)
            fd, sym = map(cache, ints)
            signs = [isodd(i) ? one(T) : -one(T) for i in eachindex(fd.θ0)]
            x = fd.θ0 .+ problem.timestep .* fd.θ̇0 .+ T(1e-3) .* signs
            (bfd, βfd), (bsym, βsym) = map(ints) do int
                sol = current(solutionstep(int, GeometricSolution(problem)[0]))
                ps = parameters(gproblem(int))
                b = similar(x)
                MSI.residual!(b, x, sol, ps, int)
                (b, MSI.roundoff_bound(x, sol, ps, int))
            end
            # each residual lies within its own bound u m of the exact one
            @test maximum(abs, bsym .- bfd) ≤ βfd + βsym
            assert_no_upcast(bsym, T)
            assert_no_upcast(βsym, T)
            if velocity
                # a least-squares solve multiplies the relative error of the tangent map, a few
                # rounding errors as above, by up to the condition number κ of the weighted map
                J = MSI.tangent_map(methods[1], problem, fd.nodes, fd.θ0)
                κ = cond(repeat(sqrt.(fd.weights), components(problem)) .* J)
                @test agrees(sym.θ̇0, fd.θ̇0, 8 * eps(T) * κ)
                @test !agrees(moved_largest(fd.θ̇0, 9 * eps(T) * κ), fd.θ̇0, 8 * eps(T) * κ)
                # with the kinetic term c|v|²/2 of both densities, p0 = c Jᵀ W J θ̇0, which at the
                # least-squares solution is c Jᵀ W v0: its error is that of the tangent map, without κ
                @test agrees(sym.p0, fd.p0, 8 * eps(T))
                @test !agrees(moved_largest(fd.p0, 9 * eps(T)), fd.p0, 8 * eps(T))
                assert_no_upcast(sym.θ̇0, T)
                assert_no_upcast(sym.p0, T)
            end
        end
    end

    @testset "The kink with the symbolic derivatives, T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(problem.params))
        method = MethodOfLines(kink_pair[2], [γ, zero(T)])
        θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
        expected = [zero(T), -γ * problem.params.velocity]
        @test norm(θ̇0 .- expected) ≤ 8 * eps(T) * norm(expected)
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < (T === Float64 ? 1e-11 : 1e-4)
        energy = energy_error(problem, method, result.traces)
        @test maximum(energy) < (T === Float64 ? 1e-11 : 1e-4)
        assert_no_upcast(θ̇0, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.solution.v[end], T)
        assert_no_upcast(result.solution.w[end], T)
        assert_no_upcast(result.traces[end], T)
        assert_no_upcast(result.stats.residuals, T)
        assert_no_upcast(energy, T)
    end

    @testset "The rotating wave with the symbolic derivatives, T = $T" for T in (Float64, Float32)
        params = PeriodicVectorWave.default_parameters()
        ω = PeriodicVectorWave.frequency(params)
        a = params.a
        h = 0.05
        method = MethodOfLines(periodic_pair[2], [a, 0, 0, a, 0, 0, 0, 0])
        problem = PeriodicVectorWave.problem(T = T, timestep = T(h))
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < 2ω^3 * h^2 * 2 / 12
        J = angular_momenta(momentum_history(problem, method))
        @test maximum(abs, J .- J[1]) ≤ (T === Float64 ? 1e-12 : 1e-4) * abs(J[1])
        assert_no_upcast(J, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.solution.v[end], T)
        assert_no_upcast(result.solution.w[end], T)
        assert_no_upcast(result.traces[end], T)
        assert_no_upcast(result.stats.residuals, T)
        assert_no_upcast(energy_error(problem, method, result.traces), T)
    end

    @testset "The Airy layer with the symbolic derivatives" begin
        # Float64 only, as the Airy layer with ForwardDiff
        problem = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
        ansatz = airy_pair[2]
        θ0 = fit_parameters(ansatz, problem, [-1.2, 2.2, 0, 0, 0])
        method = MethodOfLines(ansatz, θ0; anchor = :kinetic, μ = 5e-2)
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < 5e-2
        @test maximum(energy_error(problem, method, result.traces)) < 2e-2
        @test all(u -> abs(first(u)) < 8eps() && abs(last(u)) < 8eps(), result.solution.u)
    end

    @testset "The round-off bound through the symbolic Airy chain, T = $T" for T in (
        Float64, Float32)
        # the generated code of the Airy chain calls NaNMath, which the bound evaluates in
        # RunningError arithmetic
        problem = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        ansatz = airy_pair[2]
        θ0 = fit_parameters(ansatz, problem, T[-1.2, 2.2, 0, 0, 0])
        result = integrate(problem, MethodOfLines(ansatz, θ0; μ = 5e-2))
        @test length(result.stats.bounds) == 2
        @test all(β -> isfinite(β) && β > 0, result.stats.bounds)
        @test all(result.stats.converged)
        assert_no_upcast(result.stats.bounds, T)
    end
end

@testset "The gauge check of the symbolic tangent map" begin
    raw = NestedSymbolicAnsatz(raw_chain(); x_boundary = Free(), ncells = 16, nq = 4,
        derivatives = :symbolic)
    θraw = collect(range(0.3, 1.1; length = 8))
    @testset "T = $T" for T in (Float64, Float32)
        layer = LinearLayer.problem(T = T, timespan = (zero(T), one(T)), timestep = T(0.05))
        @test refuses(
            () -> GeometricIntegrator(layer, MethodOfLines(raw, θraw)), ArgumentError,
            r"^the tangent map ∂u/∂θ at the initial parameters has nullity 3 ")
        @test cache(GeometricIntegrator(layer, MethodOfLines(raw, θraw; gauge_check = false))) isa
              MSI.MethodOfLinesCache{T}
    end
end

@testset "log at a negative pre-activation" begin
    # SNN's generated code calls NaNMath, which returns NaN outside a function's domain, and
    # ForwardDiff calls Base's log, which throws
    chain = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (log,)))
    ansätze = Dict(
        d => NestedSymbolicAnsatz(chain; ncells = 4, derivatives = d)
    for d in (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[1, 0], T[0.5, 0.5]
        u, v, w = zeros(T, 1), zeros(T, 1), zeros(T, 1)
        state!(derivatives) = MSI.field_state!(u, v, w,
            MethodOfLines(ansätze[derivatives], θ), problem, T[-0.5], θ, θ̇)
        state!(:symbolic)
        @test isnan(u[1])
        # the error is Base's log at a negative argument; no guard of this package writes it
        # ast-grep-ignore: test-throws-bare-type
        @test_throws DomainError state!(:forwarddiff)
    end
end

# A vector over the storage of `data` that defines no `parent`.
struct NoParentMolVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::NoParentMolVec) = size(v.data)
Base.getindex(v::NoParentMolVec, i::Int) = v.data[i]
Base.setindex!(v::NoParentMolVec, x, i::Int) = (v.data[i] = x)
Base.IndexStyle(::Type{<:NoParentMolVec}) = Base.IndexLinear()

@testset "Chunked action_gradient!, velocity_gradient!, and tangent_map! across nθ" begin
    # Build precision-independent ansätze once so SymbolicNeuralNetworks compiles each chain once.
    ansatz0_map = Dict(
        deriv => NestedSymbolicAnsatz(
            NestedSymbolicChain(PolynomialLayer(1, 1)); x_boundary = Free(), ncells = 4,
            derivatives = deriv)
    for deriv in (:forwarddiff, :symbolic))

    chain_specs = (
        ("nθ = 1, Free()", NestedSymbolicChain(Linear(1, 1)), (; x_boundary = Free()), 1,
            :sg, :kinetic, 0.0),
        ("nθ = 2, Free()", kink_chain(), (; x_boundary = Free()), 2,
            :sg, :kinetic, 0.0),
        ("nθ = 5, Dirichlet(), kinetic", airy_chain(), (; x_boundary = Dirichlet()), 5,
            :layer, :kinetic, 0.3),
        ("nθ = 5, Dirichlet(), positional",
            airy_chain(), (; x_boundary = Dirichlet()), 5,
            :layer, :positional, 0.4),
        ("nθ = 10, Periodic()", NestedSymbolicChain(Linear(10, 1)),
            (; x_boundary = Periodic(), modes = (1, 2, 3, 4, 5)), 10,
            :sg, :kinetic, 0.2),
        ("nθ = 12, D = 2, Periodic(), coupled", NestedSymbolicChain(Linear(6, 2)),
            (; x_boundary = Periodic(), modes = (1, 2, 3)), 12,
            :coupled, :positional, 0.25)
    )
    ansatz_specs = [(name, nθ, pkind, anchor, μ, deriv,
                        NestedSymbolicAnsatz(
                            chain; ncells = 4, nq = 4, derivatives = deriv, emb...))
                    for (name, chain, emb, nθ, pkind, anchor, μ) in chain_specs
                    for deriv in (:forwarddiff, :symbolic)]

    function coupled_periodic_problem(::Type{T}, span) where {T}
        d = VectorWave.vector_density(; params = (c = T(0.7),), D = 2, m = T(0.3), β = T(0.4))
        a, b = span
        L = b - a
        ics = (x, p) -> begin
            φ = 2 * T(π) .* (x .- a) ./ L
            (u = hcat(T(0.5) .* cos.(φ), T(0.4) .* sin.(φ)),
                v = hcat(-T(0.3) .* sin.(φ), T(0.2) .* cos.(φ)),
                w = hcat(-T(0.5) .* (2 * T(π) / L) .* sin.(φ),
                    T(0.4) .* (2 * T(π) / L) .* cos.(φ)))
        end
        bcs = (t, p) -> (left = (u = T[0.5, 0.0], v = T[0.0, 0.2], w = T[0.0, 0.4]),
            right = (u = T[0.5, 0.0], v = T[0.0, 0.2], w = T[0.0, 0.4]))
        return LagrangianPDEProblem(d; D = 2, ics_function = ics, bcs_function = bcs,
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = span,
            xstep = L / 16, params = (c = T(0.7),),
            forcing = (t, x, p) -> (T(0.2) * cos(t + x), T(-0.15) * sin(t - x)))
    end

    @testset "T = $T" for T in (Float64, Float32)
        span = (T(0.5), T(2.0))
        rng = Xoshiro(20261217)
        randT(n) = T[randn(rng) for _ in 1:n]
        probs = (
            sg = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = span),
            layer = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
            coupled = coupled_periodic_problem(T, span)
        )

        # nθ = 0: zero-parameter chain integrates cleanly under gauge_check = false and explicit f_abstol
        @testset "nθ = 0, derivatives = $deriv" for deriv in (:forwarddiff, :symbolic)
            ansatz0 = ansatz0_map[deriv]
            prob0 = probs.sg
            m0 = MethodOfLines(ansatz0, T[]; gauge_check = false)
            nodes0, weights0 = MSI.nested_quadrature(ansatz0, prob0)
            g0 = T[]
            MSI.action_gradient!(
                g0, m0, prob0, nodes0, weights0, T[], T[], T[], T(0.025), Val(1))
            MSI.action_gradient!(
                g0, m0, prob0, nodes0, weights0, T[], T[], T[], T(0.025), Val(2))
            MSI.velocity_gradient!(g0, m0, prob0, nodes0, weights0, T[], T[], T[], zero(T))
            J0 = MSI.tangent_map(m0, prob0, nodes0, T[])
            @test size(J0) == (length(nodes0), 0)
            assert_no_upcast(J0, T)
            res0 = integrate(prob0, m0; f_abstol = 16 * eps(T))
            @test length(res0.stats.converged) == 2
            @test all(res0.stats.converged)
            assert_no_upcast(res0.solution.u[end], T)
        end

        @testset "$name, deriv = $deriv" for (name, nθ, pkind, anchor, μ, deriv, ansatz) in ansatz_specs
            prob = getproperty(probs, pkind)
            θ0 = T(0.35) .+ T(0.2) .* randT(nθ)
            θa = θ0 .+ T(0.15) .* randT(nθ)
            θb = θa .+ T(0.12) .* randT(nθ)
            θ̇ = T(0.25) .* randT(nθ)
            tm = T(0.025)
            m = MethodOfLines(ansatz, θ0; anchor, μ = T(μ), gauge_check = false)
            nodes, weights = MSI.nested_quadrature(ansatz, prob)

            # action_gradient! Val(1) and Val(2) vs scalar 1-partial ForwardDiff.gradient(step_action)
            g1 = similar(θa)
            g2 = similar(θb)
            MSI.action_gradient!(g1, m, prob, nodes, weights, θ0, θa, θb, tm, Val(1))
            MSI.action_gradient!(g2, m, prob, nodes, weights, θ0, θa, θb, tm, Val(2))
            f_a = ϑ -> step_action(m, prob, nodes, weights, θ0, ϑ, θb, tm)
            f_b = ϑ -> step_action(m, prob, nodes, weights, θ0, θa, ϑ, tm)
            ref1 = ForwardDiff.gradient(f_a, θa,
                ForwardDiff.GradientConfig(f_a, θa, ForwardDiff.Chunk{1}()))
            ref2 = ForwardDiff.gradient(f_b, θb,
                ForwardDiff.GradientConfig(f_b, θb, ForwardDiff.Chunk{1}()))
            @test agrees(g1, ref1, 8 * eps(T))
            @test !agrees(moved_largest(ref1, 9 * eps(T)), ref1, 8 * eps(T))
            @test agrees(g2, ref2, 8 * eps(T))
            @test !agrees(moved_largest(ref2, 9 * eps(T)), ref2, 8 * eps(T))
            assert_no_upcast(g1, T)
            assert_no_upcast(g2, T)

            # velocity_gradient! vs scalar 1-partial ForwardDiff.gradient(averaged_lagrangian)
            gv = similar(θ̇)
            MSI.velocity_gradient!(gv, m, prob, nodes, weights, θ0, θa, θ̇, tm)
            f_v = ϑ̇ -> MSI.averaged_lagrangian(m, prob, nodes, weights, θ0, θa, ϑ̇, tm)
            refv = ForwardDiff.gradient(f_v, θ̇,
                ForwardDiff.GradientConfig(f_v, θ̇, ForwardDiff.Chunk{1}()))
            @test agrees(gv, refv, 8 * eps(T))
            assert_no_upcast(gv, T)

            # tangent_map vs scalar 1-partial ForwardDiff.jacobian on nested_field
            J = MSI.tangent_map(m, prob, nodes, θa)
            D = components(prob)
            n = length(nodes)
            layout = m.layout
            pspan = prob.xspan
            f_field = ϑ -> begin
                ps = unflatten(layout, ϑ)
                out = Vector{eltype(ϑ)}(undef, D * n)
                for i in 1:n
                    u = MSI.nested_field(ansatz, ps, nodes[i], pspan)
                    for d in 1:D
                        out[(d - 1) * n + i] = u[d]
                    end
                end
                out
            end
            Jref = ForwardDiff.jacobian(f_field, θa,
                ForwardDiff.JacobianConfig(f_field, θa, ForwardDiff.Chunk{1}()))
            @test agrees(J, Jref, 8 * eps(T))
            @test !agrees(moved_largest(Jref, 9 * eps(T)), Jref, 8 * eps(T))
            assert_no_upcast(J, T)

            # ForwardDiff.hessian(averaged_lagrangian) and ForwardDiff.jacobian(residual!)
            hcfg = ForwardDiff.HessianConfig(f_v, θ̇, ForwardDiff.Chunk{1}())
            H = ForwardDiff.hessian(f_v, θ̇, hcfg)
            @test size(H) == (nθ, nθ)
            @test all(isfinite, H)
            assert_no_upcast(H, T)

            int = GeometricIntegrator(prob, m)
            c = cache(int)
            sol = current(solutionstep(int, GeometricSolution(prob)[0]))
            ps_prob = parameters(gproblem(int))
            copyto!(c.θ, θa)
            tm_step = MSI.step_midtime(prob, sol)
            res_f = (b, y) -> MSI.residual!(b, y, sol, ps_prob, int)
            jcfg = ForwardDiff.JacobianConfig(res_f, similar(θb), θb,
                ForwardDiff.Chunk{1}())
            Jres = ForwardDiff.jacobian(res_f, similar(θb), θb, jcfg)
            ref_f = y -> begin
                inner_f = ϑ -> step_action(
                    m, prob, c.nodes, c.weights, c.θ0, ϑ, y, tm_step)
                ForwardDiff.gradient(inner_f, c.θ,
                    ForwardDiff.GradientConfig(inner_f, c.θ, ForwardDiff.Chunk{1}()))
            end
            jref_cfg = ForwardDiff.JacobianConfig(ref_f, θb, ForwardDiff.Chunk{1}())
            Jres_ref = ForwardDiff.jacobian(ref_f, θb, jref_cfg)
            @test agrees(Jres, Jres_ref, 16 * eps(T))
            assert_no_upcast(Jres, T)

            # Outer ForwardDiff.jacobian over velocity_gradient! with cached embeddings, whose
            # outer Dual caps the inner chunk width at 1, against the Hessian
            @test MSI._action_chunk_cap(T) === Val(MSI.MOL_CHUNK_SIZE)
            @test MSI._action_chunk_cap(ForwardDiff.Dual{Nothing, T, 1}) === Val(1)
            vel_f = (b, v) -> MSI.velocity_gradient!(
                b, m, prob, c.nodes, c.weights, c.θ0, θa, v, tm_step, c.node_embeddings)
            Jv = ForwardDiff.jacobian(vel_f, similar(θ̇), θ̇,
                ForwardDiff.JacobianConfig(vel_f, similar(θ̇), θ̇, ForwardDiff.Chunk{1}()))
            @test agrees(Jv, H, 16 * eps(T))
            assert_no_upcast(Jv, T)

            # Aliasing output with read inputs across multi-chunk nθ (e.g. 5 = 4+1, 10 = 8+2)
            if nθ in (5, 10)
                θa_al = copy(θa)
                MSI.action_gradient!(θa_al, m, prob, nodes, weights, θ0, θa_al, θb, tm,
                    Val(1))
                @test agrees(θa_al, ref1, 8 * eps(T))

                θb_al = copy(θb)
                MSI.action_gradient!(θb_al, m, prob, nodes, weights, θ0, θa, θb_al, tm,
                    Val(2))
                @test agrees(θb_al, ref2, 8 * eps(T))

                θ0_al = copy(θ0)
                MSI.action_gradient!(θ0_al, m, prob, nodes, weights, θ0_al, θa, θb, tm,
                    Val(1))
                @test agrees(θ0_al, ref1, 8 * eps(T))

                θ̇_al = copy(θ̇)
                MSI.velocity_gradient!(θ̇_al, m, prob, nodes, weights, θ0, θa, θ̇_al, tm)
                @test agrees(θ̇_al, refv, 8 * eps(T))

                θ_al = copy(θa)
                MSI.velocity_gradient!(θ_al, m, prob, nodes, weights, θ0, θ_al, θ̇, tm)
                @test agrees(θ_al, refv, 8 * eps(T))

                # Overlapping views for action_gradient! and velocity_gradient!
                buf_a = vcat(copy(θa), zeros(T, 2))
                MSI.action_gradient!(view(buf_a, 3:(nθ + 2)), m, prob, nodes, weights,
                    θ0, view(buf_a, 1:nθ), θb, tm, Val(1))
                @test agrees(view(buf_a, 3:(nθ + 2)), ref1, 8 * eps(T))

                buf_v = vcat(copy(θ̇), zeros(T, 2))
                MSI.velocity_gradient!(view(buf_v, 3:(nθ + 2)), m, prob, nodes, weights,
                    θ0, θa, view(buf_v, 1:nθ), tm)
                @test agrees(view(buf_v, 3:(nθ + 2)), refv, 8 * eps(T))

                # An output wrapper without `parent` over the storage of an input counts as
                # aliased
                g_np = NoParentMolVec(copy(θ̇))
                MSI.velocity_gradient!(g_np, m, prob, nodes, weights, θ0, θa, g_np.data, tm)
                @test agrees(g_np.data, refv, 8 * eps(T))
                ga_np = NoParentMolVec(copy(θa))
                MSI.action_gradient!(
                    ga_np, m, prob, nodes, weights, θ0, ga_np.data, θb, tm,
                    Val(1))
                @test agrees(ga_np.data, ref1, 8 * eps(T))

                # g = view(buf, 3:12) overlaps θ0 = view(buf, 1:10) under a positional anchor on
                # every parameter: chunk 1 writes g[7:8], which is θ0[9:10], and chunk 2 reads
                # θ0[9:10] in the anchor, so only the copy of θ0 keeps the gradient right
                if nθ == 10
                    m_pos = MethodOfLines(
                        ansatz, m.parameters, m.layout, 1:nθ, :positional,
                        m.μ, false)
                    f_pos = ϑ -> step_action(m_pos, prob, nodes, weights, θ0, ϑ, θb, tm)
                    ref_pos = ForwardDiff.gradient(f_pos, θa,
                        ForwardDiff.GradientConfig(f_pos, θa, ForwardDiff.Chunk{1}()))
                    buf_0 = vcat(copy(θ0), zeros(T, 2))
                    MSI.action_gradient!(view(buf_0, 3:(nθ + 2)), m_pos, prob, nodes,
                        weights, view(buf_0, 1:nθ), θa, θb, tm, Val(1))
                    @test agrees(view(buf_0, 3:(nθ + 2)), ref_pos, 8 * eps(T))
                end

                # residual!(x, x, ...) aliases b === x
                b_ref = similar(θb)
                MSI.residual!(b_ref, θb, sol, ps_prob, int)
                x_al = copy(θb)
                MSI.residual!(x_al, x_al, sol, ps_prob, int)
                @test agrees(x_al, b_ref, 8 * eps(T))

                # tangent_map! with J aliasing θ via shared backing buffer
                buf_J = zeros(T, D * n * nθ)
                buf_J[1:nθ] .= θa
                J_al = reshape(buf_J, D * n, nθ)
                MSI.tangent_map!(J_al, ansatz, m.layout, nodes, view(buf_J, 1:nθ),
                    map(T, pspan), c.node_embeddings)
                @test agrees(J_al, Jref, 8 * eps(T))
            end
        end
    end
end

@testset "Cached spatial embeddings, sincos, RunningError, and update! safety" begin
    panz = periodic_ansatz(; modes = (1, 3, 5), chain = NestedSymbolicChain(Linear(6, 1)))
    cached_specs = [(name, pkind, θ64, deriv,
                        NestedSymbolicAnsatz(
                            chain; ncells = 6, nq = 4, derivatives = deriv, emb...))
                    for (name, chain, emb, pkind, θ64) in (
        ("Free()", kink_chain(), (; x_boundary = Free()), :sg, [1.2, -0.3]),
        ("Dirichlet()", airy_chain(), (; x_boundary = Dirichlet()), :layer,
        [-1.2, 2.2, 0.3, -0.4, 0.5]),
        ("Periodic()", periodic_chain(), (; x_boundary = Periodic(), modes = (1, 3)), :per,
        [0.5, 0.1, -0.2, 0.4, 0.05, -0.1, 0.15, -0.05]))
                    for deriv in (:forwarddiff, :symbolic)]
    ext_specs = [(pkind, nθ_e,
                     NestedSymbolicAnsatz(
                         chain_e; ncells = 3, nq = 3, derivatives = deriv_e, emb_e...))
                 for (_, chain_e, emb_e, pkind, nθ_e) in (
        ("Free(), nθ = 1", NestedSymbolicChain(Linear(1, 1)), (; x_boundary = Free()),
        :sg, 1),
        ("Dirichlet(), nθ = 5",
        NestedSymbolicChain(PolynomialLayer(1, 5), Linear(5, 1)),
        (; x_boundary = Dirichlet()), :layer, 5),
        ("Periodic(), nθ = 10", NestedSymbolicChain(Linear(10, 1)),
        (; x_boundary = Periodic(), modes = (1, 2, 3, 4, 5)), :sg, 10),
        ("Periodic(), D = 2, nθ = 8", periodic_chain(),
        (; x_boundary = Periodic(), modes = (1, 3)), :per, 8))
                 for deriv_e in (:forwarddiff, :symbolic)]

    @testset "T = $T" for T in (Float64, Float32)
        span = (T(0.5), T(2.0))

        # nested_input(::Periodic, ...) uses sincos cleanly on T, Dual, and RunningError{T}
        x0 = T(1.13)
        φ0 = 2 * T(π) * (x0 - span[1]) / (span[2] - span[1])
        φ′ = 2 * T(π) / (span[2] - span[1])
        expected_feat = T[cos(φ0), sin(φ0), cos(3φ0), sin(3φ0), cos(5φ0), sin(5φ0)]
        expected_slope = T[
            -sin(φ0) * φ′, cos(φ0) * φ′, -3sin(3φ0) * φ′, 3cos(3φ0) * φ′,
            -5sin(5φ0) * φ′, 5cos(5φ0) * φ′]
        feat = MSI.nested_input(Periodic(), panz, x0, span)
        @test agrees(feat, expected_feat, 8 * eps(T))
        assert_no_upcast(feat, T)
        dx = ForwardDiff.Dual(x0, one(T))
        feat_d = MSI.nested_input(Periodic(), panz, dx, span)
        @test feat_d isa Vector{ForwardDiff.Dual{Nothing, T, 1}}
        @test agrees(ForwardDiff.value.(feat_d), expected_feat, 8 * eps(T))
        @test agrees(ForwardDiff.partials.(feat_d, 1), expected_slope, 8 * eps(T))
        re_x = MSI.RunningError{T}(x0, abs(x0))
        feat_re = MSI.nested_input(Periodic(), panz, re_x, span)
        @test feat_re isa Vector{MSI.RunningError{T}}
        @test all(e -> e.bound > 0, feat_re)

        probs = (
            sg = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = span),
            layer = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
            per = PeriodicVectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05))
        )

        @testset "$name, deriv = $deriv" for (name, pkind, θ64, deriv, ansatz) in cached_specs
            prob = getproperty(probs, pkind)
            θ = T.(θ64)
            m = MethodOfLines(ansatz, θ; gauge_check = false)
            int = GeometricIntegrator(prob, m)
            c = cache(int)
            sol = current(solutionstep(int, GeometricSolution(prob)[0]))
            ps_prob = parameters(gproblem(int))
            x = c.θ .+ T(0.02) .* T[isodd(i) ? one(T) : -one(T) for i in eachindex(c.θ)]
            b_cached = similar(x)
            MSI.residual!(b_cached, x, sol, ps_prob, int)
            tm = MSI.step_midtime(prob, sol)
            b_uncached = ForwardDiff.gradient(
                ϑ -> step_action(m, prob, c.nodes, c.weights, c.θ0, ϑ, x, tm), c.θ) .+ c.p
            @test agrees(b_cached, b_uncached, 8 * eps(T))
            assert_no_upcast(b_cached, T)

            # field_state! with cached embeddings matches uncached field_state! on u, v, w
            D = components(prob)
            n = length(c.nodes)
            uc, vc, wc = zeros(T, D * n), zeros(T, D * n), zeros(T, D * n)
            uu, vu, wu = zeros(T, D * n), zeros(T, D * n), zeros(T, D * n)
            θ̇ = T[T(0.1) * (isodd(i) ? 1 : -1) for i in eachindex(c.θ)]
            MSI.field_state!(uc, vc, wc, m, prob, c.nodes, x, θ̇, c.node_embeddings)
            MSI.field_state!(uu, vu, wu, m, prob, c.nodes, x, θ̇)
            @test agrees(uc, uu, 8 * eps(T))
            @test agrees(vc, vu, 8 * eps(T))
            @test agrees(wc, wu, 8 * eps(T))
            assert_no_upcast(uc, T)
            assert_no_upcast(vc, T)
            assert_no_upcast(wc, T)

            # Cache{RunningError{T}} builds empty spatial embeddings (residual! runs uncached)
            c_re = MSI.Cache{MSI.RunningError{T}}(prob, m)
            @test isempty(c_re.node_embeddings.input)
            @test isempty(c_re.grid_embeddings.input)

            # Cached tangent_map preserves Float32 even when given Float64 SpatialEmbeddings
            if T === Float32
                embed64 = MSI.spatial_embeddings(Float64, ansatz, c.nodes, prob.xspan)
                embed32_ref = MSI.SpatialEmbeddings{Float32}(
                    Float32.(embed64.input), Float32.(embed64.slope),
                    Float32.(embed64.B), Float32.(embed64.B′))
                J_mixed = MSI.tangent_map(m, prob, c.nodes, x, embed64)
                J_ref32 = MSI.tangent_map(m, prob, c.nodes, x, embed32_ref)
                @test agrees(J_mixed, J_ref32, 8 * eps(T))
                assert_no_upcast(J_mixed, Float32)
                J_any = Matrix{Any}(undef, D * n, length(x))
                MSI.tangent_map!(J_any, ansatz, m.layout, c.nodes, x,
                    map(Float32, prob.xspan), embed64)
                @test all(v -> v isa Float32, J_any)
            end

            # RunningError roundoff_bound, which runs residual! uncached, matches running_bound on
            # the uncached action_gradient!
            β_cached = MSI.roundoff_bound(x, sol, ps_prob, int)
            b_re = zeros(MSI.RunningError{T}, length(x))
            z_re = zeros(MSI.RunningError{T}, length(x))
            F_uncached = (b, z) -> begin
                MSI.action_gradient!(
                    b, m, prob, c.nodes, c.weights, c.θ0, c.θ, z, tm, Val(1))
                b .+= c.p
            end
            β_uncached = MSI.running_bound(F_uncached, b_re, z_re, x, Inf)
            @test β_cached isa T
            @test isapprox(β_cached, β_uncached; rtol = 8 * eps(T))

            # Cache scratch buffers are pairwise distinct from state vectors (no aliasing)
            @test c.residual_scratch !== c.x
            @test c.momentum_scratch !== c.p
            @test c.θm_scratch !== c.θ
            @test c.θ̇_scratch !== c.θ
            @test c.θm_scratch !== c.θ̇_scratch
            @test c.momentum_scratch !== c.θm_scratch

            # update! that fails on a solution of the wrong size leaves c.p, c.θ, and c.steps
            # intact; it has already written the trace and the anchor
            p_before = copy(c.p)
            θ_before = copy(c.θ)
            steps_before = c.steps
            bad_sol = (t = sol.t, u = T[], v = T[], w = T[])
            @test_throws r"^DimensionMismatch: field_state!: u, v, w have lengths" MSI.update!(
                bad_sol, ps_prob, x, int)
            @test c.p == p_before
            @test c.θ == θ_before
            @test c.steps == steps_before
        end

        # Extreme values (floatmax/1.5, Inf, NaN) preserve element type T across boundaries,
        # multi-chunk AD, D = 1/2, :forwarddiff/:symbolic, action/velocity gradients, and tangent_map
        for (pkind_e, nθ_e, a_e) in ext_specs
            prob_e = getproperty(probs, pkind_e)
            θ0_e = fill(T(0.25), nθ_e)
            m_e = MethodOfLines(a_e, θ0_e; gauge_check = false)
            int_e = GeometricIntegrator(prob_e, m_e)
            c_e = cache(int_e)
            sol_e = current(solutionstep(int_e, GeometricSolution(prob_e)[0]))
            ps_e = parameters(gproblem(int_e))
            for bad in (floatmax(T) / T(1.5), T(Inf), T(NaN))
                xbad = fill(bad, nθ_e)
                b_e = similar(xbad)
                MSI.residual!(b_e, xbad, sol_e, ps_e, int_e)
                assert_no_upcast(b_e, T)
                g2_e = similar(xbad)
                MSI.action_gradient!(g2_e, m_e, prob_e, c_e.nodes, c_e.weights, θ0_e,
                    θ0_e, xbad, T(0.025), Val(2), c_e.node_embeddings)
                assert_no_upcast(g2_e, T)
                gv_e = similar(xbad)
                MSI.velocity_gradient!(gv_e, m_e, prob_e, c_e.nodes, c_e.weights, θ0_e,
                    θ0_e, xbad, T(0.025), c_e.node_embeddings)
                assert_no_upcast(gv_e, T)
                J_e = MSI.tangent_map(m_e, prob_e, c_e.nodes, xbad, c_e.node_embeddings)
                assert_no_upcast(J_e, T)
            end
        end
    end
end

@testset "MethodOfLines node state at D = 3 and D = 4" begin
    # D = 3 takes the tuple node state and D = 4 the buffer node state, uncached and cached. The
    # reference reads u from nested_field, w by ForwardDiff in x and v by ForwardDiff along θ̇.
    function vector_problem(::Type{T}, D, span) where {T}
        d = VectorWave.vector_density(; params = (c = T(0.7),), D, m = T(0.3), β = T(0.4))
        a, b = span
        L = b - a
        k = 2 * T(π) / L
        amp = T[0.5, 0.4, 0.3, 0.2][1:D]
        ics = (x, p) -> begin
            φ = k .* (x .- a)
            (u = hcat((amp[i] .* cos.(i .* φ) for i in 1:D)...),
                v = hcat((amp[i] .* sin.(i .* φ) for i in 1:D)...),
                w = hcat((-i * k * amp[i] .* sin.(i .* φ) for i in 1:D)...))
        end
        side = (u = amp, v = zeros(T, D), w = zeros(T, D))
        return LagrangianPDEProblem(d; D, ics_function = ics,
            bcs_function = (t, p) -> (left = side, right = side),
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = span,
            xstep = L / 16, params = (c = T(0.7),),
            forcing = (t, x, p) -> ntuple(i -> T(i) / 10 * cos(t + i * x), D))
    end

    function reference_lagrangian(m, prob, nodes, weights, θ, θ̇, t)
        a = m.ansatz
        span = prob.xspan
        D = components(prob)
        field(x, ϑ) = MSI.nested_field(a, unflatten(m.layout, ϑ), x, span)
        total = zero(promote_type(eltype(θ), eltype(θ̇)))
        for r in eachindex(nodes)
            xr = nodes[r]
            u = field(xr, θ)
            w = ForwardDiff.derivative(x -> field(x, θ), xr)
            v = ForwardDiff.derivative(s -> field(xr, θ .+ s .* θ̇), zero(eltype(θ)))
            density = MSI.node_lagrangian(prob.density, u, v, w,
                MSI.point_parameters(prob.params, xr))
            f = MSI.forcing_value(prob, t, xr)
            for d in 1:D
                density += MSI.forcing_component(prob, f, d) * u[d]
            end
            total += weights[r] * density
        end
        return total
    end

    vec_ansätze = Dict(
        (D, deriv) => NestedSymbolicAnsatz(
            NestedSymbolicChain(Linear(6, D)); x_boundary = Periodic(),
            modes = (1, 2, 3), ncells = 4, nq = 4, derivatives = deriv)
    for D in (3, 4), deriv in (:forwarddiff, :symbolic))

    @testset "T = $T, D = $D, deriv = $deriv" for T in (Float64, Float32), D in (3, 4),
        deriv in (:forwarddiff, :symbolic)
        span = (T(0.5), T(2.0))
        prob = vector_problem(T, D, span)
        a = vec_ansätze[(D, deriv)]
        nθ = 6 * D
        rng = Xoshiro(20261218)
        θ = T[T(0.3) + T(0.2) * randn(rng) for _ in 1:nθ]
        θ̇ = T[T(0.25) * randn(rng) for _ in 1:nθ]
        t = T(0.025)
        m = MethodOfLines(a, θ; gauge_check = false)
        c = cache(GeometricIntegrator(prob, m))
        nodes, weights = c.nodes, c.weights

        L_ref = reference_lagrangian(m, prob, nodes, weights, θ, θ̇, t)
        L = MSI.averaged_lagrangian(m, prob, nodes, weights, c.θ0, θ, θ̇, t)
        @test agrees(L, L_ref, 8 * eps(T))
        @test !agrees(moved_largest([L_ref], 9 * eps(T)), [L_ref], 8 * eps(T))
        assert_no_upcast(L, T)

        f_v = ϑ̇ -> reference_lagrangian(m, prob, nodes, weights, θ, ϑ̇, t)
        refv = ForwardDiff.gradient(f_v, θ̇,
            ForwardDiff.GradientConfig(f_v, θ̇, ForwardDiff.Chunk{1}()))
        for embed in (nothing, c.node_embeddings)
            gv = similar(θ̇)
            MSI.velocity_gradient!(gv, m, prob, nodes, weights, c.θ0, θ, θ̇, t, embed)
            @test agrees(gv, refv, 8 * eps(T))
            assert_no_upcast(gv, T)
        end
        @test !agrees(moved_largest(refv, 9 * eps(T)), refv, 8 * eps(T))
    end
end

struct ZeroBasedMolVec{T, V <: AbstractVector{T}} <: AbstractVector{T}
    data::V
end
Base.size(v::ZeroBasedMolVec) = size(v.data)
Base.axes(v::ZeroBasedMolVec) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedMolVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedMolVec, x, i::Int) = (v.data[i + 1] = x)
Base.IndexStyle(::Type{<:ZeroBasedMolVec}) = Base.IndexLinear()

@testset "MethodOfLines D1 shape and indexing guards" begin
    a_g = NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 3, nq = 2)
    a_gk = NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 3, nq = 2,
        derivatives = :symbolic)
    a2_pair = Dict(
        deriv => NestedSymbolicAnsatz(
            NestedSymbolicChain(Linear(1, 2)); x_boundary = Free(),
            ncells = 3, nq = 2, derivatives = deriv)
    for deriv in (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        prob = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        θ = T[1.1, 0.2]
        m = MethodOfLines(a_g, θ; gauge_check = false)
        nodes, weights = MSI.nested_quadrature(a_g, prob)
        embed = MSI.spatial_embeddings(T, a_g, nodes, prob.xspan)
        bad_embed = MSI.spatial_embeddings(T, a_g, nodes[1:2], prob.xspan)
        zb = ZeroBasedMolVec(copy(θ))

        # spatial_embeddings handles offset vectors cleanly
        ov_nodes = ZeroBasedMolVec(copy(nodes))
        e_ov = MSI.spatial_embeddings(T, a_g, ov_nodes, prob.xspan)
        @test size(e_ov.input) == size(embed.input)
        @test e_ov.input[:, 1] == MSI.nested_embedding(a_g, nodes[1], prob.xspan)[1]

        # action_gradient! shape and 1-based indexing guards
        @test_throws r"^DimensionMismatch: action_gradient!: g has length 0, expected 2$" MSI.action_gradient!(
            T[], m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: θb has length 1, expected 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, zeros(T, 1), T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: θ0 has length 1, expected 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, zeros(T, 1), θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: nodes has length 6, weights 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights[1:2], θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_embed)
        # a slope table or a B′ table of the wrong size alone shows in the message
        bad_slope = MSI.SpatialEmbeddings{T}(
            embed.input, embed.slope[:, 1:2], embed.B, embed.B′)
        @test_throws r"^DimensionMismatch: spatial embeddings have sizes input \(1, 6\), slope \(1, 2\), B 6, B′ 6; expected input and slope \(1, 6\), B and B′ 6$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_slope)
        bad_B′ = MSI.SpatialEmbeddings{T}(embed.input, embed.slope, embed.B, embed.B′[1:3])
        @test_throws r"^DimensionMismatch: spatial embeddings have sizes input \(1, 6\), slope \(1, 6\), B 6, B′ 3; expected input and slope \(1, 6\), B and B′ 6$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_B′)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.action_gradient!(
            zb, m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zb, θ, T(0.025), Val(1))

        # velocity_gradient! shape and 1-based indexing guards
        @test_throws r"^DimensionMismatch: velocity_gradient!: g has length 1, expected 2$" MSI.velocity_gradient!(
            zeros(T, 1), m, prob, nodes, weights, θ, θ, θ, T(0.025))
        @test_throws r"^DimensionMismatch: velocity_gradient!: θ has length 1, expected 2$" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zeros(T, 1), θ, T(0.025))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), bad_embed)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zb, θ, T(0.025))

        # tangent_map! shape and 1-based indexing guards (:forwarddiff and :symbolic)
        for a_t in (a_g, a_gk)
            @test_throws r"^DimensionMismatch: tangent_map!: J has size \(1, 2\), expected \(6, 2\)$" MSI.tangent_map!(
                zeros(T, 1, 2), a_t, m.layout, nodes, θ, prob.xspan)
            @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.tangent_map!(
                zeros(T, 6, 2), a_t, m.layout, nodes, θ, prob.xspan, bad_embed)
            @test_throws r"^ArgumentError: offset arrays are not supported" MSI.tangent_map!(
                zeros(T, 6, 2), a_t, m.layout, nodes, zb, prob.xspan)
        end

        # field_state! shape and 1-based indexing guards
        u = zeros(T, length(nodes))
        @test_throws r"^DimensionMismatch: field_state!: u, v, w have lengths \(1, 6, 6\), expected 6$" MSI.field_state!(
            zeros(T, 1), copy(u), copy(u), m, prob, nodes, θ, θ)
        @test_throws r"^DimensionMismatch: field_state!: θ has length 2, θ̇ has length 1$" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, θ, zeros(T, 1))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, θ, θ, bad_embed)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, zb, θ)
        # a chain of two outputs on a problem of one component, uncached and cached
        for deriv in (:forwarddiff, :symbolic)
            a2 = a2_pair[deriv]
            m2 = MethodOfLines(a2, T[0.3, 0.7]; gauge_check = false)
            x2 = T[0.4]
            for e2 in (nothing, MSI.spatial_embeddings(T, a2, x2, prob.xspan))
                @test_throws r"^DimensionMismatch: field_state!: the ansatz has 2 components and the problem 1$" MSI.field_state!(
                    zeros(T, 1), zeros(T, 1), zeros(T, 1), m2, prob, x2, T[0.3, 0.7],
                    T[0.1, 0.2], e2)
            end
        end

        # update! checks x before mutating scratch/state; _residual_scratch does not resize on wrong len
        int = GeometricIntegrator(prob, m)
        c = cache(int)
        sol = current(solutionstep(int, GeometricSolution(prob)[0]))
        ps_prob = parameters(gproblem(int))
        mom_before = copy(c.momentum_scratch)
        @test_throws r"^DimensionMismatch: update!: x has length 1, expected 2$" MSI.update!(
            sol, ps_prob, zeros(T, 1), int)
        @test c.momentum_scratch == mom_before
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.update!(
            sol, ps_prob, zb, int)

        n_res_before = length(c.residual_scratch)
        b_wrong = MSI._residual_scratch(c, zeros(T, n_res_before + 3))
        @test length(b_wrong) == n_res_before + 3
        @test length(c.residual_scratch) == n_res_before
        @test MSI._residual_scratch(c, zeros(T, n_res_before)) === c.residual_scratch
    end
end

@testset "MethodOfLines allocation regressions" begin
    # skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        # Concrete function barriers and positive control
        alloc_collect(v::Vector{S}) where {S} = (collect(v); @allocated collect(v))

        function res_alloc(b::B, x::X, sol::S, ps::P, int::I) where {B, X, S, P, I}
            MSI.residual!(b, x, sol, ps, int)
            return @allocated MSI.residual!(b, x, sol, ps, int)
        end

        function guess_alloc(x::X, sol::S, ps::P, int::I) where {X, S, P, I}
            MSI.guess_residual(x, sol, ps, int)
            return @allocated MSI.guess_residual(x, sol, ps, int)
        end

        function integrate2_alloc(prob::P, m::M) where {P, M}
            integrate(prob, m)
            int2 = GeometricIntegrator(prob, m)
            return @allocated integrate(int2)
        end

        kink_alloc_ansätze = Dict(
            (ncells, deriv) => NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(),
                ncells, nq = 6, quadrature_span = (-16, 16), derivatives = deriv)
        for ncells in (16, 64), deriv in (:forwarddiff, :symbolic))

        @testset "T = $T" for T in (Float64, Float32)
            @test alloc_collect(T[1, 2, 3]) > 0

            # Residual allocations on the 2-parameter kink stay below the upstream chain/kernel
            # ceiling (K147 in KNOWN_ISSUES.md) in both Float64 and Float32 and both :forwarddiff
            # and :symbolic.
            @testset "kink residual!, deriv = $deriv" for deriv in (:forwarddiff, :symbolic)
                function kink_residual_bytes(ncells)
                    p = SineGordon.problem(
                        T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
                    γ = SineGordon.lorentz_factor(p.params)
                    a = kink_alloc_ansätze[(ncells, deriv)]
                    m = MethodOfLines(a, [γ, zero(T)])
                    int = GeometricIntegrator(p, m)
                    x = copy(nlsolution(cache(int)))
                    b = similar(x)
                    return res_alloc(b, x, nothing, parameters(gproblem(int)), int)
                end
                b96 = kink_residual_bytes(16)
                b384 = kink_residual_bytes(64)
                @test b96 < (deriv === :forwarddiff ? 90_000 : 120_000)
                @test b384 < (deriv === :forwarddiff ? 350_000 : 480_000)
            end

            # guess_residual reuses c.residual_scratch (no extra Vector allocation over residual!):
            # at nθ = 10, allocating similar(x) adds 128 B (Float64) / 80 B (Float32), far above 32 B.
            p_g = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
            a_g10 = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(10, 1));
                x_boundary = Periodic(), modes = (1, 2, 3, 4, 5), ncells = 4, nq = 4)
            θ_g10 = T[0.2 + 0.01 * i for i in 1:10]
            m_g10 = MethodOfLines(a_g10, θ_g10; gauge_check = false)
            int_g = GeometricIntegrator(p_g, m_g10)
            x_g = copy(nlsolution(cache(int_g)))
            b_g = similar(x_g)
            ps_g = parameters(gproblem(int_g))
            @test guess_alloc(x_g, nothing, ps_g, int_g) ≤
                  res_alloc(b_g, x_g, nothing, ps_g, int_g) + 32

            # 2-step integrate allocations on the 8-parameter periodic rotating wave stay below
            # 5 MB in Float64 and 2.5 MB in Float32.
            prob_2 = PeriodicVectorWave.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
            a_2 = NestedSymbolicAnsatz(periodic_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4)
            θ_2 = T[0.5, 0.1, -0.2, 0.4, 0.05, -0.1, 0.15, -0.05]
            m_2 = MethodOfLines(a_2, θ_2; gauge_check = false)
            b_2step = integrate2_alloc(prob_2, m_2)
            @test b_2step < (T === Float64 ? 5_000_000 : 2_500_000)
        end
    end
end
