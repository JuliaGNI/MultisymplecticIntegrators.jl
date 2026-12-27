using LinearAlgebra: Diagonal, I, norm, opnorm
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet, Periodic
using Test

using GeometricBase: parameters
using GeometricIntegratorsBase: GeometricIntegrator, cache, integrate!, reset!, solutionstep
using GeometricSolutions: GeometricSolution, ntime, timesteps

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/spatial_elm_bounds.jl")

method(a) = SpaceTimeGalerkin(a, CoefficientRestriction())

# The relative `L²` error of component 1 of the last trace of `result` on the ansatz's rule,
# against `exact(x)`.
function relative_error(a, result, exact)
    x, w = M.space_quadrature_nodes(a), M.space_quadrature_weights(a)
    u = reshape(result.traces[end].u, length(x), :)[:, 1]
    e = exact.(x)
    return sqrt(sum(w .* (u .- e) .^ 2) / sum(w .* e .^ 2))
end

# The error estimate of the transported field at `t_N = N h`, relative, in Float64 from the stored
# bases. Component 1 takes the basis `Φ₁` that vanishes at the inflow end `x_in`, and its equation
# is tested by the adjoint basis `Φ₂`, with `M = Φ₂ᵀ W Φ₁` and `K = Φ₂ᵀ W ∂ₓΦ₁`; the midpoint rule
# steps `M ċ + c K c = -Φ₂ᵀ W ∂ₜu(t, x_in)` with `G = (M + chK/2)⁻¹ (M - chK/2)`. With `q = u - u(t,
# x_in)`, its Petrov–Galerkin projection `P q = Φ₁ M⁻¹ Φ₂ᵀ W q` and `ρ = q - P q`, the Lax estimate
# is `‖e_N‖ ≤ ‖ρ_N‖ + S (‖θ₀‖ + h Σₙ ‖(M + chK/2)⁻¹ rₙ‖)`: `S = maxₖ ‖Gᵏ‖` the stability of the
# scheme, `θ₀` the gap between the orthogonal projection of the initial datum and `P q₀`, and `rₙ`
# the residual of the scheme on the coefficients of `P q`. `rₙ` is the spatial consistency error
# `-c Φ₂ᵀ W ∂ₓρ` of the fixed basis, which has no order in a mesh width, plus the truncation error of
# the midpoint rule, of second order in `h`.
function transport_error_bound(a, c, h, N, u, ut)
    x, w = Float64.(a.nodes), Float64.(a.qweights)
    inflow_left = c > 0
    Φ1, Φ1x, Φ2 = inflow_left ? (a.Φ, a.Φx, a.Φ2) : (a.Φ2, a.Φx2, a.Φ)
    Φ1, Φ1x, Φ2 = Float64.(Φ1), Float64.(Φ1x), Float64.(Φ2)
    xin = Float64(inflow_left ? a.raw.xspan[1] : a.raw.xspan[2])
    W = Diagonal(w)
    M, K = Φ2' * W * Φ1, Φ2' * W * Φ1x
    A, B = M + (c * h / 2) * K, M - (c * h / 2) * K
    G = A \ B
    q(t) = u.(t, x) .- u(t, xin)
    P(t) = M \ (Φ2' * (W * q(t)))
    wnorm(v) = sqrt(sum(w .* v .^ 2))
    S, Gk = 1.0, Matrix{Float64}(I, size(G)...)
    for _ in 1:N
        Gk = G * Gk
        S = max(S, opnorm(Gk))
    end
    consistency = sum(0:(N - 1)) do n
        t0, t1 = n * h, (n + 1) * h
        rn = M * (P(t1) - P(t0)) / h + c * K * (P(t0) + P(t1)) / 2 +
             Φ2' * (w .* ut((t0 + t1) / 2, xin))
        h * norm(A \ rn)
    end
    θ0 = norm(P(0.0) - Φ1' * (W * q(0.0)))
    ρN = q(N * h) .- Φ1 * P(N * h)
    return (wnorm(ρN) + S * (θ0 + consistency)) / wnorm(u.(N * h, x))
end

function wave_error(problem, a)
    result = integrate(problem, method(a))
    T = eltype(problem.xspan)
    assert_no_upcast(result.solution.u, T)
    foreach(trace -> assert_no_upcast(trace, T), result.traces)
    t, p = problem.timespan[2], parameters(problem)
    return all(result.stats.converged),
    relative_error(a, result, x -> problem.solutions.u(t, x, p)[1]), result
end

# The canonical pairs `(q_n, p_n)` of a run: the coefficients of the top of each slab and the
# momentum it carries out, from the projected initial state on.
function canonical_pairs(problem, a)
    int = GeometricIntegrator(problem, method(a))
    c = cache(int)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    reset!(solstep, timesteps(solution)[1])
    M.slab_bottom!(c, c.coupling, problem, a, solstep)
    qs, ps, converged = [copy(c.coupling.bottom)], [copy(c.coupling.flux)], Bool[]
    for n in 1:ntime(solution)
        reset!(solstep, timesteps(solution)[n])
        integrate!(solstep, int)
        push!(qs, copy(c.ansatz.top))
        push!(ps, copy(c.coupling.flux))
        push!(converged, c.converged[end])
    end
    T = eltype(problem.xspan)
    @test all(q -> eltype(q) === T, qs) && all(p -> eltype(p) === T, ps)
    return qs, ps, converged
end

# The canonical energy `Σ_r w_r E(Φ q, Φ p, Φx q)` of a unit-mass density with zero side data, the
# parameters taken at each node.
function canonical_energy(problem, a, q, p)
    U, V, W = a.Φ * q, a.Φ * p, a.Φx * q
    D = size(q, 2)
    pick(X, r) = D == 1 ? X[r, 1] : X[r, :]
    params = parameters(problem)
    return sum(a.qweights[r] * M.energy_density(problem.density, pick(U, r), pick(V, r),
                   pick(W, r), M.point_parameters(params, a.nodes[r]))
    for r in eachindex(a.qweights))
end

drift(E) = maximum(abs.(E .- E[1])) / abs(E[1])

# The first step's map `(q_0, p_0) ↦ (q_1, p_1)` of a run, on flattened coefficients.
function step_map(problem, a)
    int = GeometricIntegrator(problem, method(a))
    c = cache(int)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    nx, D = size(c.coupling.bottom)
    return function (q, p)
        c.steps = 1
        c.ansatz.top .= reshape(q, nx, D)
        c.coupling.flux .= reshape(p, nx, D)
        reset!(solstep, timesteps(solution)[1])
        integrate!(solstep, int)
        return vec(copy(c.ansatz.top)), vec(copy(c.coupling.flux))
    end
end

audit(problem, a, q, p) = M.symplecticity_defect(step_map(problem, a), vec(q), vec(p))

charge(q, p) = sum(q[j, 1] * p[j, 2] - q[j, 2] * p[j, 1] for j in axes(q, 1))

# A nonlinear vector wave on `(0, 1)` with zero side data; `m = β = 0` is the linear wave.
function vector_wave(::Type{T}; m = 0.5, β = 1) where {T}
    ics = (x, p) -> (u = hcat(T(0.8) .* sinpi.(x), T(0.6) .* sinpi.(2 .* x)),
        v = hcat(T(0.3) .* sinpi.(2 .* x), -T(0.5) .* sinpi.(x)),
        w = hcat(T(0.8) * T(π) .* cospi.(x), T(1.2) * T(π) .* cospi.(2 .* x)))
    z = zeros(T, 2)
    bcs = (t, p) -> (left = (u = z, v = z, w = z), right = (u = z, v = z, w = z))
    params = (c = T(0.5),)
    LagrangianPDEProblem(VectorWave.vector_density(; params, D = 2, m = T(m), β = T(β));
        D = 2, ics_function = ics, bcs_function = bcs, timespan = (zero(T), T(4)),
        timestep = T(0.05), xspan = (zero(T), one(T)), xstep = T(0.01), params)
end

@testset "SpatialELMAnsatz verification" begin
    @testset "the moving kink, $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 20, features = :silu,
            ncells = 16, n = 4, time_scheme = :midpoint)
        converged, err, result = wave_error(problem, a)
        @test converged
        @test length(result.traces) == 40
        # the Lax estimate of the midpoint scheme on the basis, to first order in the error
        u, v = exact_fields(problem)
        @test err ≤
              galerkin_error_bound(a, sine_gordon_model(parameters(problem).c), problem,
            40; u, v)
        # the lift is evaluated in the element type of the span
        sides = problem.bcs_function(T(0.3), parameters(problem))
        @test M.dirichlet_lift(sides, 1, T(0.4), problem.xspan) isa NTuple{3, T}
    end

    @testset "every family on the Dirichlet wave, $T" for T in (Float64, Float32)
        problem = Wave.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        u, v = exact_fields(problem)
        model = wave_model(parameters(problem).c)
        for f in M.ELM_FEATURES
            a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 20, features = f,
                ncells = 16, n = 4)
            converged, err, _ = wave_error(problem, a)
            @test converged
            @test err ≤ galerkin_error_bound(a, model, problem, 40; u, v)
        end
    end

    @testset "the fourth-order scheme, $T" for T in (Float64, Float32)
        problem = Wave.problem(T = T, timespan = (zero(T), T(4)), timestep = T(0.2))
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 16, features = :chebykan,
            time_scheme = :gauss2)
        converged, err, _ = wave_error(problem, a)
        @test converged
        if T === Float64
            u, v = exact_fields(problem)
            @test err ≤
                  galerkin_error_bound(
                a, wave_model(parameters(problem).c), problem, 20; u, v)
        else
            # an empirical literal: the derived bound, 2.55e-4, is looser; observed 4.5e-5
            @test err < 1e-4
        end
    end

    @testset "Newmark above-CFL energy-drift control, $T" for T in (Float64, Float32)
        problem = Wave.problem(T = T, timespan = (zero(T), T(10)), timestep = T(0.5))
        model = wave_model(parameters(problem).c)
        # The midpoint rule conserves the quadratic energy, so its drift is the round-off of the
        # run, and the Newmark scheme above its CFL limit must exceed the same bound.
        runs = map((:midpoint, :newmark_beta16)) do scheme
            a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 16,
                features = :periodic_rbf, time_scheme = scheme)
            qs, ps, converged = canonical_pairs(problem, a)
            @test all(converged)
            (; a, qs, ps,
                E = [canonical_energy(problem, a, q, p) for (q, p) in zip(qs, ps)])
        end
        (; a, qs, ps, E) = runs[1]
        bound = invariant_drift_bound(a, model, problem, qs, ps, energy_gradient(a, model),
            energy_rounding(a, model, T)) / abs(E[1])
        @test drift(runs[1].E) ≤ bound
        @test drift(runs[2].E) > bound
    end

    @testset "ChebyKAN on the linear layer, $T" for T in (Float64, Float32)
        problem = LinearLayer.problem(T = T, timespan = (zero(T), T(0.5)), timestep = T(0.01))
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 8, features = :chebykan,
            ncells = 24)
        converged, err, _ = wave_error(problem, a)
        @test converged
        pr = parameters(problem)
        model = linear_layer_model(pr.ω, pr.a, pr.z2)
        u, v = exact_fields(problem)
        @test err ≤ galerkin_error_bound(a, model, problem, 50; u, v)
        qs, ps, _ = canonical_pairs(problem, a)
        E = [canonical_energy(problem, a, q, p) for (q, p) in zip(qs, ps)]
        @test drift(E) ≤
              invariant_drift_bound(a, model, problem, qs, ps, energy_gradient(a, model),
            energy_rounding(a, model, T)) / abs(E[1])
        # in Float32 the floor of the audit lies above 1e-3, where it checks nothing
        if T === Float64
            res = audit(problem, a, qs[1], ps[1])
            @test res.defect ≤ defect_bound(a, model, problem, qs[1], ps[1], qs[2], ps[2],
                res.DPhi)
        end
    end

    @testset "the nonlinear Dirichlet vector wave, $T" for T in (Float64, Float32)
        problem = vector_wave(T)
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 10, features = :tanh)
        qs, ps, converged = canonical_pairs(problem, a)
        @test all(converged) && length(converged) == 80
        model = vector_wave_model(0.5, 0.5, 1)
        J = [charge(q, p) for (q, p) in zip(qs, ps)]
        @test maximum(abs.(J .- J[1])) ≤
              invariant_drift_bound(a, model, problem, qs, ps, charge_gradient,
            charge_rounding(T))
        E = [canonical_energy(problem, a, q, p) for (q, p) in zip(qs, ps)]
        @test drift(E) ≤ energy_drift_bound(a, model, problem, qs, ps, E[1])
        res = audit(problem, a, qs[1], ps[1])
        if T === Float64
            @test res.defect ≤
                  defect_bound(
                a, model, problem, qs[1], ps[1], qs[2], ps[2], res.DPhi; β = 1)
        else
            # The derived floor lies above 1e-2 in Float32, where it checks nothing; the linear
            # wave's step map is exactly symplectic, and its defect is the audit's floor.
            linear = vector_wave(T; m = 0, β = 0)
            lq, lp, _ = canonical_pairs(linear, a)
            @test res.defect < 10 * audit(linear, a, lq[1], lp[1]).defect
        end
    end

    @testset "the periodic vector wave of the prototype, $T" for T in (Float64, Float32)
        problem = PeriodicVectorWave.prototype_problem(T = T, timespan = (zero(T), T(4)),
            timestep = T(0.05))
        a = SpatialELMAnsatz(
            xspan = problem.xspan, nfeatures = 12, features = :periodic_rbf,
            x_boundary = Periodic())
        qs, ps, converged = canonical_pairs(problem, a)
        @test all(converged) && length(converged) == 80
        pr = parameters(problem)
        model = vector_wave_model(pr.c, pr.m, pr.β)
        J = [charge(q, p) for (q, p) in zip(qs, ps)]
        @test maximum(abs.(J .- J[1])) ≤
              invariant_drift_bound(a, model, problem, qs, ps, charge_gradient,
            charge_rounding(T))
        E = [canonical_energy(problem, a, q, p) for (q, p) in zip(qs, ps)]
        @test drift(E) ≤ energy_drift_bound(a, model, problem, qs, ps, E[1])
        # in Float32 the floor of the audit lies above 1e-2, where it checks nothing
        if T === Float64
            res = audit(problem, a, qs[1], ps[1])
            @test res.defect ≤
                  defect_bound(
                a, model, problem, qs[1], ps[1], qs[2], ps[2], res.DPhi; β = pr.β)
        end

        rotating = PeriodicVectorWave.problem(T = T, timespan = (zero(T), T(2)),
            timestep = T(0.05))
        pr = parameters(rotating)
        model = vector_wave_model(pr.c, pr.m, pr.β)
        for f in M.ELM_FEATURES
            b = SpatialELMAnsatz(xspan = rotating.xspan, nfeatures = 12, features = f,
                x_boundary = Periodic())
            qs, ps, converged = canonical_pairs(rotating, b)
            @test all(converged)
            J = [charge(q, p) for (q, p) in zip(qs, ps)]
            @test maximum(abs.(J .- J[1])) ≤
                  invariant_drift_bound(b, model, rotating, qs, ps, charge_gradient,
                charge_rounding(T))
        end
    end

    @testset "the state-dependent basis is not symplectic" begin
        problem = Wave.problem(timespan = (0.0, 10.0), timestep = 0.5)
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 16, features = :periodic_rbf)
        qs, ps, _ = canonical_pairs(problem, a)
        static = step_map(problem, a)
        # The slab's tabulation shares the ansatz's arrays, so a scaled column moves the basis of
        # the next step.
        Φ0, Φx0 = a.Φ[:, 2], a.Φx[:, 2]
        moving = function (q, p)
            s = 1 + 0.4 * q[1]
            a.Φ[:, 2] .= Φ0 .* s
            a.Φx[:, 2] .= Φx0 .* s
            out = static(q, p)
            a.Φ[:, 2] .= Φ0
            a.Φx[:, 2] .= Φx0
            return out
        end
        # The static map is symplectic, so its defect is the audit's floor, which the moving basis
        # must exceed (observed 2.7e-4); in Float32 the floor lies above the moving map's defect.
        # The floor is an empirical literal: the derived bound, 2.17e-8, is looser; observed
        # 9.5e-13.
        bound = 1e-8
        @test M.symplecticity_defect(static, vec(qs[1]), vec(ps[1])).defect < bound
        @test M.symplecticity_defect(moving, vec(qs[1]), vec(ps[1])).defect > bound
    end

    @testset "the transported Gaussian, $T, c = $c" for T in (Float64, Float32),
        c in (0.2, -0.2)

        problem = LinearTransport.problem(T = T, params = (c = T(c),),
            timespan = (zero(T), one(T)), timestep = T(0.025))
        a = SpatialELMAnsatz(
            xspan = problem.xspan, nfeatures = 16, features = :periodic_rbf,
            x_boundary = InflowOutflow())
        result = integrate(problem, method(a))
        @test all(result.stats.converged) && length(result.traces) == 40
        assert_no_upcast(result.solution.u, T)
        foreach(trace -> assert_no_upcast(trace, T), result.traces)
        sides = problem.bcs_function(T(0.3), parameters(problem))
        @test M.inflow_lift(sides, c > 0, T) isa NTuple{3, T}
        exact(t, x) = exp(-(big(x) + 2 - big(c) * big(t))^2) / (2 * sqrt(big(π)))
        u(t, x) = Float64(exact(t, x))
        ut(t, x) = Float64(big(c) * (big(x) + 2 - big(c) * big(t)) *
                           exp(-(big(x) + 2 - big(c) * big(t))^2) / sqrt(big(π)))
        @test relative_error(a, result, x -> T(exact(1, x))) ≤
              transport_error_bound(a, c, 0.025, 40, u, ut)
        # component 1 at the inflow end carries the inflow value at every stored step
        g = xgrid(problem)
        i = c > 0 ? firstindex(g) : lastindex(g)
        @test all(1:40) do n
            t = n * T(0.025)
            abs(result.solution.u[n][i] - T(exact(t, g[i]))) ≤ 10 * eps(T)
        end
    end

    @testset "the equal-DOF baseline" begin
        problem = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05)
        # Both runs take the quadratic time basis on the 2-node Gauss rule, the one time rule that
        # both ansätze offer.
        a = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 12, features = :chebykan,
            time_scheme = :gauss2)
        r = M.nspace_functions(a)
        spline = TensorBSplineAnsatz(degree = (2, 2), ncells = (1, r), n = (2, 3),
            xspan = problem.xspan)
        @test M.total_free_coefficients(method(a), problem) ==
              M.total_free_coefficients(method(spline), problem)
        records = map((("spatial ELM", a), ("B-spline", spline))) do (label, ansatz)
            result = integrate(problem, method(ansatz))
            @test all(result.stats.converged)
            t, p = problem.timespan[2], parameters(problem)
            x = M.space_quadrature_nodes(ansatz)
            w = M.space_quadrature_weights(ansatz)
            e = [problem.solutions.u(t, xi, p)[1] for xi in x]
            u = result.traces[end].u
            (label = label, dof = M.total_free_coefficients(method(ansatz), problem),
                error = sqrt(sum(w .* (u .- e) .^ 2) / sum(w .* e .^ 2)))
        end
        u, v = exact_fields(problem)
        @test records[1].error ≤
              galerkin_error_bound(a, wave_model(parameters(problem).c), problem, 40; u, v)
        summary = pareto_frontier_summary(collect(records))
        @info "equal-DOF baseline on the Dirichlet wave, h = 0.05, t = 2, quadratic time basis" records summary.rows
    end
end
