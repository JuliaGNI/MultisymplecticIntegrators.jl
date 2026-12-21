# The fixed-boundary coupling: the two types and their pair, the side data of the solution, the runs
# of the clauses with their discrete energy and charge, the symplecticity of the step map, the
# negative controls, the edges of the data, the solver defaults and the step record, and the energy
# diagnostic. One of the files of `test/couplings/fixed_boundary*.jl`, which share
# `test/helpers/fixed_boundary_setup.jl`.
using ForwardDiff
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
import GeometricSolvers
using LinearAlgebra: I, SymTridiagonal, eigen, norm
using MultisymplecticIntegrators
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, history, reset!,
                                 solutionstep, solver

include("../helpers/action_oracle.jl")
include("../helpers/fixed_boundary_setup.jl")

const SUCCESS = GeometricSolvers.SUCCESS

"""The relative L² error of the last step's field against the exact Wave solution."""
function wave_error(problem, a, run)
    t = timespan(problem)[2]
    exact = [WF.solution_u(t, x, parameters(problem)) for x in a.nodes]
    field = a.Φ * run.steps[end].q
    return sqrt(sum(a.weights .* (field .- exact) .^ 2) / sum(a.weights .* exact .^ 2))
end

"""
    step_map(problem, a; kwargs...)

The map `(q_n, p_n) ↦ (q_{n+1}, p_{n+1})` of one slab of `a` on `problem` that starts at the
problem's first time, and the datum `(q₀, p₀)` of the problem's initial data.
"""
function step_map(problem, a; kwargs...)
    int = GeometricIntegrator(problem, SpaceTimeGalerkin(a, FixedBoundary()); kwargs...)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    c = cache(int)
    t₀ = timesteps(solution)[1]
    reset!(solstep, t₀)
    M.integrate_step!(current(solstep), history(solstep), parameters(problem), int)
    z₀ = vcat(c.coupling.q0, c.coupling.momentum)
    N = length(c.coupling.q0)
    function F(z)
        c.coupling.q_next .= z[1:N]
        c.coupling.p_next .= z[(N + 1):end]
        reset!(solstep, t₀)
        status = M.integrate_step!(current(solstep), history(solstep), parameters(problem),
            int)
        status.code == SUCCESS || error("the step map's solve ended $(status.code)")
        return vcat(c.coupling.q_next, c.coupling.p_next)
    end
    return F, z₀
end

"""The symplecticity defect `norm(DΦ' J DΦ - J, Inf)` of the step map, by four-point differences."""
function symplecticity_defect(F, z₀; δ = 1e-6)
    n = length(z₀)
    D = zeros(n, n)
    for j in 1:n
        shifted(s) = F(setindex!(copy(z₀), z₀[j] + s, j))
        D[:, j] = (-shifted(2δ) .+ 8 .* shifted(δ) .- 8 .* shifted(-δ) .+ shifted(-2δ)) ./
                  (12δ)
    end
    N = n ÷ 2
    J = [zeros(N, N) I(N); -I(N) zeros(N, N)]
    return norm(D' * J * D - J, Inf)
end

"""
    no_prefix_run(problem, a)

The negative control (b): the slabs of `a` on `problem` solved in the test from the gradient of
[`fixed_boundary_action`](@ref) with the prefix `a₁ = a₂ = 0` held, by Newton's method on its
Hessian, from the guess of the network, for at most 40 iterations. Returns the datum and, for each
step, its `(q, p)` and whether its residual reached `100 eps(T)` times the gradient's largest entry.
"""
function no_prefix_run(problem, a)
    T = eltype(timespan(problem))
    o = FixedBoundaryOracle(problem, a)
    slab = fb_slab(problem, a)
    N, St = M.ncoefficients(a), a.St
    q, p = copy(slab.c.coupling.q0), copy(slab.c.coupling.momentum)
    datum = (; q = copy(q), p = copy(p))
    # the unknowns `q₁`, `c^nl`, `η`, `τc` and their equations, in the layout of the oracle's `z`
    free = vcat((N + 1):(2N), (4N + 1):((4 + St) * N + 2St))
    rows = vcat(1:N, (4N + 1):((4 + St) * N + 2St))
    h = T(timestep(problem))
    steps = []
    for n in 1:(length(timesteps(GeometricSolution(problem))) - 1)
        start = timespan(problem)[1] + (n - 1) * h
        z = vcat(q, q .+ h .* p ./ fb_ckin(problem), zeros(T, (2 + St) * N), a.η0, a.τc0)
        S(y) = fixed_boundary_action(o, start, y)
        converged = false
        for _ in 1:40
            g = ForwardDiff.gradient(S, z)
            r = vcat(g[1:N] .+ p, g[(4N + 1):end])
            converged = norm(r, Inf) ≤ 100 * eps(T) * max(1, norm(g, Inf))
            converged && break
            H = ForwardDiff.hessian(S, z)
            z[free] .-= H[rows, free] \ r
        end
        g = ForwardDiff.gradient(S, z)
        q, p = z[(N + 1):(2N)], g[(N + 1):(2N)]
        push!(steps, (; q = copy(q), p = copy(p), converged))
    end
    return (; datum, steps)
end

"""
    top_velocity(a, q0, x, h)

The field's derivative in time at the top of a slab of a periodic network, at the nodes of its
space rule, written out from `c'(1) = q₁ − q₀ − (a₁ + a₂ + Σ_k c^nl_k σ(η_k (1 − τ_{c,k})))` and
the basis, component after component, with `σ` the closed form of the network's activation.
"""
function top_velocity(a, q0, x, h)
    S, D, St = size(a.Φ, 2), a.D, a.St
    N = S * D
    q1, a1, a2 = x[1:N], x[(N + 1):(2N)], x[(2N + 1):(3N)]
    cnl = reshape(x[(3N + 1):((3 + St) * N)], N, St)
    η, τc = x[((3 + St) * N + 1):((3 + St) * N + St)], x[((3 + St) * N + St + 1):end]
    σ = oracle_activation(a.activation, eltype(x))
    cτ = q1 .- q0 .- (a1 .+ a2 .+ cnl * [σ(η[k] * (1 - τc[k])) for k in 1:St])
    return vcat([a.Φ * cτ[((d - 1) * S + 1):(d * S)] for d in 1:D]...) ./ h
end

"""
    one_sided(T; h = 0.1, nsteps = 10, c = 0.5)

The negative control (a), the one-sided TrialNN network of the prototype on its Wave case: one
mode `sin(πx)` of frequency `ω = π c`, whose slab field is `u + Σ_k c_k τ^k`, five powers, solved
from the slab's action on a seven-node Gauss rule with the top left free. Returns the largest top
velocity and the final error against `0.8 cos(ω t) + 0.8 sin(ω t + π/6)`.
"""
function one_sided(::Type{T}; h = 0.1, nsteps = 10, c = 0.5) where {T}
    E = eigen(SymTridiagonal(zeros(7), [k / sqrt(4k^2 - 1) for k in 1:6]))
    τq, wτ = T.((E.values .+ 1) ./ 2), T.(E.vectors[1, :] .^ 2)
    ω = T(π) * T(c)
    n = 5
    A = zeros(T, n, n)
    b = zeros(T, n)
    hT = T(h)
    for q in eachindex(τq)
        τ, w = τq[q], hT * wτ[q]
        φ = [τ^k for k in 1:n]
        dφ = [k * τ^(k - 1) / hT for k in 1:n]
        A .+= w .* (dφ * dφ' .- ω^2 .* φ * φ')
        b .+= w .* ω^2 .* φ
    end
    u = T(0.8) + T(0.8) * sin(T(π) / 6)
    top = zero(T)
    for _ in 1:nsteps
        cs = A \ (u .* b)
        top = max(top, abs(sum(k * cs[k] for k in 1:n) / hT))
        u += sum(cs)
    end
    exact = T(0.8) * cos(ω * T(h * nsteps)) + T(0.8) * sin(ω * T(h * nsteps) + T(π) / 6)
    return (; top, error = abs(u - exact))
end

@testset "the two types and their pair" begin
    problem = fb_problem(:wave, Float64)
    a = fb_network(problem)
    @test FixedBoundary() isa SlabCoupling
    @test a isa SpaceTimeAnsatz
    N = M.ncoefficients(a)
    @test M.nfree(a) == (3 + a.St) * N + 2 * a.St
    spline = TensorBSplineAnsatz(degree = 3, ncells = (2, 5), xspan = (0.0, 1.0))
    @test_throws r"^ArgumentError: FixedBoundary takes a FixedBoundaryNetwork, got TensorBSplineAnsatz$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(spline, FixedBoundary()))
    for coupling in (WeakInitialAndBoundaryConditions(), WeakInitialCondition(),
        CoefficientRestriction())
        @test_throws Regex("^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary " *
                           "coupling, got $(nameof(typeof(coupling)))\$") GeometricIntegrator(
            problem, SpaceTimeGalerkin(a, coupling))
    end
    method = SpaceTimeGalerkin(a, FixedBoundary())
    int = GeometricIntegrator(problem, method)
    @test length(cache(int).x) == M.nfree(a)
    @test M.coupling_unknowns(FixedBoundary(), a, problem) == 0
    @test M.free_rows(FixedBoundary(), a) == M.nfree(a)
    # a `FitTo` of any target is refused when the integrator is built
    for target in (InitialCondition(), ExactSolution(), PreviousSlab(),
        TargetFunction((t, x, p) -> 0.0))
        @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the Continuation\(\) guess alone, got FitTo$" GeometricIntegrator(
            problem, SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(target)))
    end
end

@testset "the solution carries the side data at every step" begin
    # The state is component-major, and the output grid's ends are the span's.
    for kind in (:wave, :sine_gordon), T in (Float32, Float64)

        problem = fb_problem(kind, T)
        a = fb_network(problem; mu_anchor = kind === :wave ? 1e-4 : 1e-3)
        result = integrate(problem, SpaceTimeGalerkin(a, FixedBoundary()))
        @test result.solution.retcode == ReturnCode.Success
        for n in eachindex(result.stats.converged)
            u = result.solution.u[n]
            bcs = problem.bcs_function(result.solution.t[n], parameters(problem))
            scale = max(1, maximum(abs, u))
            @test abs(u[1] - bcs.left.u[1]) ≤ 8 * eps(T) * scale
            @test abs(u[end] - bcs.right.u[1]) ≤ 8 * eps(T) * scale
        end
    end
end

@testset "B2 the Wave run and its activations" begin
    # The discrete energy `E_h` of `(q, p)` with the Legendre velocity `Σ_j (p_j / c_kin) Φ_j`.
    # Measured: `E_h` deviation `5.0e-11–2.6e-8` in `Float64` and `≤ 3.0e-7` in `Float32`; error
    # `1.2e-5` and `6.4e-4`.
    for T in (Float32, Float64), activation in M.FIXED_BOUNDARY_ACTIVATIONS

        problem = fb_problem(:wave, T)
        a = fb_network(problem; activation = activation)
        method = SpaceTimeGalerkin(a, FixedBoundary())
        result = integrate(problem, method)
        f_abstol = M.default_options(method, problem).f_abstol
        @test result.solution.retcode == ReturnCode.Success
        @test all(result.stats.converged)
        @test all(result.stats.residuals .≤ f_abstol .+ result.stats.bounds)
        run = fb_steps(problem, a)
        @test all(s.code == SUCCESS for s in run.steps)
        @test energy_drift(problem, a, run) ≤ (T === Float64 ? 1e-7 : 1e-5)
        @test wave_error(problem, a, run) ≤ 0.05
    end
end

@testset "B2 the bubble width and the time rule" begin
    for T in (Float32, Float64), St in 1:6

        problem = fb_problem(:wave, T)
        a = fb_network(problem; St = St)
        @test length(a.tnode) == max(6, 2St + 2)
        result = integrate(problem, SpaceTimeGalerkin(a, FixedBoundary()))
        @test result.solution.retcode == ReturnCode.Success
        @test all(result.stats.converged)
    end
end

@testset "B2 the periodic vector wave and its charge" begin
    # Measured: `J_h` deviation `1.9e-15`, `E_h` deviation `1.7e-12` in `Float64`; `8.5e-7` and
    # `1.9e-6` in `Float32`.
    for T in (Float32, Float64)
        problem = fb_problem(:periodic, T; steps = 10)
        a = fb_network(problem; mu_anchor = 1e-3)
        run = fb_steps(problem, a)
        @test all(s.code == SUCCESS for s in run.steps)
        @test all(s.converged for s in run.steps)
        J₀ = discrete_charge(problem, a, run.datum.q, run.datum.p)
        # the datum's charge is the charge of the problem's initial data on the space rule, up to
        # the projection on the basis (measured `2.6e-5` relative); a momentum of one component
        # read from the other gives a charge of the opposite sign
        ic = problem.ics_function(a.nodes, parameters(problem))
        J_ic = sum(a.weights .* (ic.u[:, 1] .* ic.v[:, 2] .- ic.u[:, 2] .* ic.v[:, 1]))
        @test abs(J₀ - J_ic) ≤ 1e-3 * abs(J_ic)
        dJ = maximum(abs(discrete_charge(problem, a, s.q, s.p) - J₀) / abs(J₀)
        for s in run.steps)
        @test dJ ≤ (T === Float64 ? 1e-11 : 1e-5)
        @test energy_drift(problem, a, run) ≤ (T === Float64 ? 1e-10 : 1e-5)
    end
end

@testset "B2 the trace at the top of the slab" begin
    # The trace's velocity is the field's own `∂_t u` at `τ = 1`, with the units' bracket at the top;
    # measured within `2.6 eps(T)` relative. Without the units' term it moves by `7.8e-4` or more.
    for T in (Float32, Float64)
        problem = fb_problem(:periodic, T; steps = 3)
        a = fb_network(problem; mu_anchor = 1e-3)
        run = fb_steps(problem, a)
        h = timestep(problem)
        bottoms = [[run.datum.q]; [s.q for s in run.steps[1:(end - 1)]]]
        for (s, q0) in zip(run.steps, bottoms)
            @test maximum(abs, s.trace.v .- top_velocity(a, q0, s.x, h)) ≤
                  10 * size(a.Φ, 2) * eps(T) * maximum(abs, s.trace.v)
        end
    end
end

@testset "B2 the sine-Gordon run" begin
    for T in (Float32, Float64)
        problem = fb_problem(:sine_gordon, T)
        a = fb_network(problem; mu_anchor = 1e-3)
        method = SpaceTimeGalerkin(a, FixedBoundary())
        result = integrate(problem, method)
        f_abstol = M.default_options(method, problem).f_abstol
        @test result.solution.retcode == ReturnCode.Success
        @test all(result.stats.converged)
        @test all(result.stats.residuals .≤ f_abstol .+ result.stats.bounds)
    end
end

@testset "B2 the symplecticity audit" begin
    # four-point central differences at `δ = 1e-6` in `Float64`, each solve to `f_abstol = 1e-13`
    for (kind, bound) in ((:wave, 1e-8), (:periodic, 1e-7))
        problem = fb_problem(kind, Float64; steps = 1)
        a = fb_network(problem; mu_anchor = kind === :wave ? 1e-4 : 1e-3)
        F, z₀ = step_map(problem, a; f_reltol = 0.0, f_abstol = 1e-13)
        @test symplecticity_defect(F, z₀) ≤ bound
    end
end

@testset "B2 the negative controls" begin
    for T in (Float32, Float64)
        # (a) the one-sided network has no velocity at the top of its slab and misses the wave
        control = one_sided(T)
        @test control.top ≤ (T === Float64 ? 1e-8 : 1e-4)
        @test control.error ≥ 0.5
        # (b) without the prefix the discrete energy drifts; the network's stays within
        # the bound of the Wave run in its precision
        problem = fb_problem(:wave, T)
        a = fb_network(problem)
        no_prefix = no_prefix_run(problem, a)
        @test all(s.converged for s in no_prefix.steps)
        @test energy_drift(problem, a, no_prefix) ≥ 1e-3
        @test energy_drift(problem, a, fb_steps(problem, a)) ≤ (T === Float64 ? 1e-7 : 1e-5)
    end
end

@testset "B2 the first guess" begin
    # sine-Gordon, whose kinetic coefficient `c` is not 1, with a momentum of the datum that is not
    # zero: the guess of the solved level is `q₀ + h p₀ / c_kin`, the bubble zero, the hidden
    # parameters the seeds
    for T in (Float32, Float64)
        problem = fb_problem(:sine_gordon, T)
        a = fb_network(problem; mu_anchor = 1e-3)
        slab = fb_slab(problem, a)
        data = slab.c.coupling
        M.apply_guess!(slab.c, Continuation(), a, problem, nothing)
        N, off = M.ncoefficients(a), M.hidden_offset(a)
        ckin = fb_ckin(problem)
        @test ckin != 1
        @test maximum(abs, data.momentum) > 1
        @test isapprox(
            slab.c.x[1:N], data.q0 .+ timestep(problem) .* data.momentum ./ ckin;
            rtol = 8 * eps(T))
        @test all(iszero, slab.c.x[(N + 1):off])
        @test slab.c.x[(off + 1):end] == vcat(a.η0, a.τc0)
    end
end

@testset "B2 a density linear in the velocity" begin
    # Linear transport, `L = ψ (v₁ + c w₁)`, has `c_kin = 0`, and its first datum's momentum `ψ` is
    # zero, so `h p₀ / c_kin` is `0 / 0`: the solved level starts at `q₀`, and the run follows the
    # travelling Gaussian. Measured: error `6.6e-8` (`Float64`) and `5.0e-6`
    # (`Float32`) at `t = 0.2`, where the Gaussian has moved by `3.7e-3`.
    for T in (Float32, Float64)
        problem = M.LinearTransport.problem(
            T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1), xstep = T(0.05))
        a = FixedBoundaryNetwork(xspan = M.xspan(problem), D = 2)
        slab = fb_slab(problem, a)
        data = slab.c.coupling
        @test length(data.ckin) == 2
        @test all(iszero, data.ckin)
        M.apply_guess!(slab.c, Continuation(), a, problem, nothing)
        @test slab.c.x[1:M.ncoefficients(a)] == data.q0
        result = integrate(problem, SpaceTimeGalerkin(a, FixedBoundary()))
        @test result.solution.retcode == ReturnCode.Success
        @test all(result.stats.converged)
        xs = collect(M.xgrid(problem))
        nx = length(xs)
        u = result.solution.u[end][1:nx]
        exact = [M.LinearTransport.solution_u(result.solution.t[end], x)[1] for x in xs]
        @test maximum(abs, u .- exact) ≤ (T === Float64 ? 1e-6 : 5e-5)
        @test maximum(abs, u .- result.solution.u[0][1:nx]) ≥ 1e-3
    end
end

struct AnisotropicKineticDensity{T}
    c1::T
    c2::T
    linear_first::Bool
end

function (d::AnisotropicKineticDensity)(u, v, w, params = nothing)
    k1 = d.linear_first ? u[1] * v[1] : d.c1 * v[1]^2 / 2
    return k1 + d.c2 * v[2]^2 / 2 - (w[1]^2 + w[2]^2) / 2
end

function M.derivatives(d::AnisotropicKineticDensity, u, v, w, params = nothing)
    z = zero(u[1] + v[1] + w[1])
    du1 = d.linear_first ? v[1] : z
    dv1 = d.linear_first ? u[1] : d.c1 * v[1]
    return (u = (du1, z), v = (dv1, d.c2 * v[2]), w = (-w[1], -w[2]))
end

@testset "B2 per-component kinetic coefficients in the predictor" begin
    for T in (Float32, Float64)
        xsp = (zero(T), one(T))
        tspan = (zero(T), T(0.2))
        h = T(0.1)
        ics(xs, p) = (
            u = hcat(T.(0.8 .* sinpi.(xs)), T.(0.6 .* sinpi.(xs))),
            v = hcat(T.(0.7 .* sinpi.(xs)), T.(0.9 .* sinpi.(xs))),
            w = hcat(T.(0.8 .* T(π) .* cospi.(xs)), T.(0.6 .* T(π) .* cospi.(xs))))
        bcs(t, p) = (
            left = (u = zeros(T, 2), v = zeros(T, 2), w = zeros(T, 2)),
            right = (u = zeros(T, 2), v = zeros(T, 2), w = zeros(T, 2)))
        a = FixedBoundaryNetwork(xspan = xsp, D = 2)
        S = M.nspace_functions(a)
        N, off = M.ncoefficients(a), M.hidden_offset(a)

        # Case 1: distinct nonzero kinetic coefficients (c₁ = 1.5, c₂ = 3.5)
        c1, c2 = T(1.5), T(3.5)
        prob_aniso = LagrangianPDEProblem(AnisotropicKineticDensity(c1, c2, false);
            D = 2, ics_function = ics, bcs_function = bcs,
            timespan = tspan, timestep = h, xspan = xsp, xstep = T(0.05),
            params = (c1 = c1, c2 = c2))
        slab = fb_slab(prob_aniso, a)
        data = slab.c.coupling
        @test data.ckin == T[c1, c2]
        M.apply_guess!(slab.c, Continuation(), a, prob_aniso, nothing)
        @test maximum(abs, data.momentum[1:S]) > 0
        @test maximum(abs, data.momentum[(S + 1):N]) > 0
        @test isapprox(slab.c.x[1:S], data.q0[1:S] .+ h .* data.momentum[1:S] ./ c1;
            rtol = 8 * eps(T))
        @test isapprox(slab.c.x[(S + 1):N],
            data.q0[(S + 1):N] .+ h .* data.momentum[(S + 1):N] ./ c2;
            rtol = 8 * eps(T))
        @test all(iszero, slab.c.x[(N + 1):off])
        @test slab.c.x[(off + 1):end] == vcat(a.η0, a.τc0)

        # `copy_coupling_data!` copies per-component `ckin` without aliasing
        dst = M.coupling_data(FixedBoundary(), a, prob_aniso, T)
        M.copy_coupling_data!(dst, data)
        @test dst.ckin == data.ckin
        @test dst.ckin !== data.ckin

        # Case 2: component 1 has c_kin == 0 (with nonzero p₀) while component 2 has c_kin == 2.5
        c2_mix = T(2.5)
        prob_mix = LagrangianPDEProblem(AnisotropicKineticDensity(zero(T), c2_mix, true);
            D = 2, ics_function = ics, bcs_function = bcs,
            timespan = tspan, timestep = h, xspan = xsp, xstep = T(0.05),
            params = (c1 = zero(T), c2 = c2_mix))
        slab_mix = fb_slab(prob_mix, a)
        data_mix = slab_mix.c.coupling
        @test data_mix.ckin == T[zero(T), c2_mix]
        @test maximum(abs, data_mix.momentum[1:S]) > 0
        @test maximum(abs, data_mix.momentum[(S + 1):N]) > 0
        M.apply_guess!(slab_mix.c, Continuation(), a, prob_mix, nothing)
        @test slab_mix.c.x[1:S] == data_mix.q0[1:S]
        @test isapprox(slab_mix.c.x[(S + 1):N],
            data_mix.q0[(S + 1):N] .+ h .* data_mix.momentum[(S + 1):N] ./ c2_mix;
            rtol = 8 * eps(T))
        @test maximum(abs, slab_mix.c.x[(S + 1):N] .- data_mix.q0[(S + 1):N]) > 0
    end
end

@testset "B2 zero amplitude" begin
    for T in (Float32, Float64)
        problem = fb_problem(:wave, T; steps = 3, amplitude = 0.0)
        a = fb_network(problem)
        run = fb_steps(problem, a)
        off = M.hidden_offset(a)
        for s in run.steps
            @test s.code == SUCCESS && s.converged
            @test all(iszero, s.x[1:off])
            @test s.x[(off + 1):end] == vcat(a.η0, a.τc0)
        end
    end
end

@testset "B2 the scale of the data" begin
    for T in (Float32, Float64)
        problem = fb_problem(:wave, T)
        a = fb_network(problem)
        reference = energy_drift(problem, a, fb_steps(problem, a))
        for s in (1e-4, 1e-2, 1e2, 1e4)
            scaled = fb_problem(:wave, T; scale = s)
            run = fb_steps(scaled, a)
            @test all(step.code == SUCCESS && step.converged for step in run.steps)
            @test all(step.iterations ≤ 60 for step in run.steps)
            @test energy_drift(scaled, a, run) ≤ 10 * reference
        end
    end
end

@testset "B2 the defaults and the record" begin
    for T in (Float32, Float64)
        problem = fb_problem(:wave, T)
        method = SpaceTimeGalerkin(fb_network(problem), FixedBoundary())
        int = GeometricIntegrator(problem, method)
        rungs = solver(int).method
        @test rungs isa GeometricSolvers.Fallback
        @test length(rungs.members) == 3
        @test rungs.members[1] isa GeometricSolvers.Newton
        @test rungs.members[1].linsolve isa GeometricSolvers.LUFactorization
        @test rungs.members[1].globalization isa GeometricSolvers.Backtracking
        @test rungs.members[1].refinement isa GeometricSolvers.Refinement
        @test rungs.members[2].linsolve isa GeometricSolvers.LUFactorization
        @test rungs.members[2].globalization isa GeometricSolvers.DogLeg
        @test rungs.members[3].linsolve isa GeometricSolvers.SVDFactorization
        @test rungs.members[3].globalization isa GeometricSolvers.LevenbergMarquardt
        options = solver(int).options
        @test options.f_reltol == 0
        @test options.f_abstol == 8 * eps(T)
        @test options.max_iterations == 75
        @test M.has_roundoff_bound(method)
        @test M.roundoff_bounded(int)
        # the Wave slab converges in one iteration in `Float32`; the sine-Gordon slab takes two
        # in `Float32` and three in `Float64`, so one iteration per rung leaves its step unsolved
        sine_gordon = fb_problem(:sine_gordon, T)
        capped = @test_logs (:warn,) match_mode=:any integrate(sine_gordon,
            SpaceTimeGalerkin(fb_network(sine_gordon; mu_anchor = 1e-3), FixedBoundary());
            on_failure = :warn, max_iterations = 1)
        @test !capped.stats.converged[1]
        @test capped.solution.retcode != ReturnCode.Success
    end
end

@testset "B2 the energy diagnostic" begin
    # The test's own energy from the trace at the top of each slab: `½ v² + ½ c² w²` for `Wave`,
    # `½ c v² + ½ w² + 1 − cos u` for `SineGordon`, summed over the space rule.
    for T in (Float32, Float64), kind in (:wave, :sine_gordon)

        problem = fb_problem(kind, T)
        a = fb_network(problem; mu_anchor = kind === :wave ? 1e-4 : 1e-3)
        result = integrate(problem, SpaceTimeGalerkin(a, FixedBoundary()))
        P = parameters(problem)
        energies = map(result.traces) do trace
            u, v, w = trace.u, trace.v, trace.w
            density = kind === :wave ? v .^ 2 ./ 2 .+ P.c^2 .* w .^ 2 ./ 2 :
                      P.c .* v .^ 2 ./ 2 .+ w .^ 2 ./ 2 .+ 1 .- cos.(u)
            sum(a.weights .* density)
        end
        own = abs.((energies .- energies[1]) ./ energies[1])
        @test maximum(abs, energy_error(problem, a, result.traces) .- own) ≤
              length(a.nodes) * eps(T)
    end
end
