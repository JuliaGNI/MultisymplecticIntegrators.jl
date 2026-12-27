# The method of lines of a nested symbolic chain on the three cases of its prototype: the
# sine-Gordon kink, which the ansatz contains exactly; the rotating wave of two components on a
# periodic interval, with its order and its angular momentum, and the prototype's vector wave data;
# and the Airy layer, fitted and anchored. Beside them the discrete action against its definition,
# the guards, the fits of a chain without and with a linear block, the status that a step returns
# and the kink under `on_failure = :error`, the quality entries on the forced problem, the
# embeddings and the allocations of their field, the composite rule, and the Pareto record of the
# three cases.

using AbstractNeuralNetworks: Affine, DictionaryLayer, Linear, NestedSymbolicChain,
                              NeuralNetwork, nested_symbolic_pr, params
import ForwardDiff
import GeometricSolvers
using GeometricBase: ntime, parameters
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, init, nlsolution,
                                solve!,
                                solve_step!, solutionstep, solver
using GeometricSolutions: GeometricSolution, ReturnCode
using LinearAlgebra: dot, norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: step_action, xgrid
using NeuralNetworkParameters: flatten, unflatten
using Random: Xoshiro
using SimpleSplines: Dirichlet, Free, Periodic
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")
include("../helpers/quality_cases.jl")
include("../helpers/nested_symbolic.jl")

const MSI = MultisymplecticIntegrators

# The chain's own layout, read here from AbstractNeuralNetworks and not from the method.
chain_layout(chain) = last(flatten(params(NeuralNetwork(chain, Float64))))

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
    # that the caller names, which turns the bound off (issue #220)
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

@testset "The fit of an all-linear chain" begin
    @testset "T = $T" for T in (Float64, Float32)
        # PeriodicVectorWave rotating wave lies exactly in the Linear(4, 2) periodic basis.
        pvw = PeriodicVectorWave.problem(
            T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
        a = pvw.params.a
        expected = T[a, 0, 0, a, 0, 0, 0, 0]
        θa = fit_parameters(periodic_ansatz(), pvw, ones(T, 8))
        θb = fit_parameters(periodic_ansatz(), pvw, T[-2, 3, -1, 4, 5, -6, 7, -8])
        assert_no_upcast(θa, T)
        assert_no_upcast(θb, T)
        @test isapprox(θa, expected; atol = 64 * eps(T))
        @test isapprox(θb, expected; atol = 64 * eps(T))

        # Single-component Linear(6, 1) periodic chain on Wave.problem also fits without throwing.
        wp = Wave.problem(T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
        ans_w = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(6, 1));
            x_boundary = Periodic(), modes = (1, 2, 3), ncells = 24, nq = 4)
        θw = fit_parameters(ans_w, wp, ones(T, 6))
        assert_no_upcast(θw, T)
        @test length(θw) == 6 && all(isfinite, θw)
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
    @testset "Dirichlet on a span whose squared length overflows, T = $T, derivatives = $deriv" for (
            T, b) in ((Float64, 1.0e160), (Float32, 1.0f20)),
        deriv in (:forwarddiff, :symbolic)

        @test isinf(b^2)
        lin_ansatz = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(1, 1));
            x_boundary = Dirichlet(), ncells = 4, derivatives = deriv)
        x_pt = b / T(3)
        inp, slp, bub, b_slp = MSI.nested_embedding(lin_ansatz, x_pt, (zero(T), b))
        @test isfinite(bub) && isapprox(bub, T(8) / T(9); rtol = 8 * eps(T))
        @test isfinite(b_slp) && isapprox(b_slp, T(4) / (T(3) * b); rtol = 8 * eps(T))
        @test isapprox(only(inp), -one(T) / T(3); rtol = 8 * eps(T))
        @test isapprox(only(slp), T(2) / b; rtol = 8 * eps(T))

        wp = Wave.problem(T = T, params = merge(Wave.default_parameters(), (l = b,)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = (zero(T), b),
            xstep = b / T(100))
        θ = T[T(0.5)]
        θ̇ = T[T(0.25)]
        method = MethodOfLines(lin_ansatz, θ)
        u_buf, v_buf, w_buf = zeros(T, 1), zeros(T, 1), zeros(T, 1)
        MSI.field_state!(u_buf, v_buf, w_buf, method, wp, T[x_pt], θ, θ̇)
        @test isfinite(u_buf[1]) && isapprox(u_buf[1], -T(4) / T(27); rtol = 16 * eps(T))
        @test isfinite(v_buf[1]) && isapprox(v_buf[1], -T(2) / T(27); rtol = 16 * eps(T))
        @test isfinite(w_buf[1]) &&
              isapprox(w_buf[1], T(2) / (T(3) * b); rtol = 16 * eps(T))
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
        @test min_allocated(MSI.nested_field, ansatz, ps, x, span) ≤
              min_allocated(reference, ansatz, ps, x, span)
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
