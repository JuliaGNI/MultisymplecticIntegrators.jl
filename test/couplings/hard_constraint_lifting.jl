using ForwardDiff
using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: BLAS
using MultisymplecticIntegrators
using Random
using SimpleSplines
using Test

import GeometricEquations: problem
import GeometricIntegratorsBase: GeometricIntegrator, cache, current, reset!, solver,
                                 solutionstep

include("../helpers/testsetup.jl")

const M = MultisymplecticIntegrators

function lifting_problem(::Type{T}; steps = 4, h = 0.05, xstep = 0.05, D = 1,
        timespan = nothing) where {T}
    span = timespan === nothing ? (zero(T), T(h * steps)) : timespan
    return Wave.problem(T = T, D = D, timespan = span, timestep = T(h), xstep = T(xstep))
end

"""
    lifting_slab(problem, method, θ)

The first slab of a run, set up as the residual reads it: the coupling's datum fixed and the
solver's vector the seeded `θ`, with the residual of that vector taken. The solution step is reset
to the time the first step of the run ends, as the integration loop resets it, so the slab starts at
the problem's own `timespan[1]`.
"""
function lifting_slab(problem, method, θ)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    reset!(solstep, timesteps(solution)[1])
    M.slab_bottom!(c, c.coupling, problem, ansatz(method), current(solstep))
    b = zeros(eltype(θ), length(θ))
    M.residual!(b, θ, nothing, parameters(problem), int)
    return int, c, solstep, b
end

"""
    spline_field(ansatz, block, t̂, x, h)

The coefficient slab's field and its two derivatives at one point, by `SimpleSplines`' own
evaluation of the two bases: an evaluation of the coefficient array and not of any transform.
"""
function spline_field(ansatz, block, t̂, x, h)
    tb, xb = SimpleSplines.bases(SimpleSplines.basis(ansatz))
    coeffs = block.coeffs
    nt, nb, D = size(coeffs)
    u = zeros(eltype(coeffs), D)
    v = zeros(eltype(coeffs), D)
    w = zeros(eltype(coeffs), D)
    for d in 1:D, i in 1:nt, j in 1:nb
        c = coeffs[i, j, d]
        φ = SimpleSplines.evaluate(tb, i, t̂)
        φ′ = SimpleSplines.evaluate(tb, i, t̂, 1)
        ψ = SimpleSplines.evaluate(xb, j, x)
        ψ′ = SimpleSplines.evaluate(xb, j, x, 1)
        u[d] += c * φ * ψ
        v[d] += c * φ′ * ψ / h
        w[d] += c * φ * ψ′
    end
    return (u = u, v = v, w = w)
end

"""The transform's field of a coefficient slab at one point, beside the spline's own field there."""
function spline_point(c, problem, ansatz, ::Type{T}, t̂, x, h) where {T}
    D = components(problem)
    field = spline_field(ansatz, c.ansatz, convert(T, t̂), convert(T, x), T(h))
    u = reshape(copy(field.u), 1, 1, D)
    v = reshape(copy(field.v), 1, 1, D)
    w = reshape(copy(field.w), 1, 1, D)
    M.transform_field!(u, v, w, c.coupling, c.ansatz, (T(t̂),), (T(x),), T(h), problem)
    return (u = u[1, 1, :], v = v[1, 1, :], w = w[1, 1, :], own = field.u)
end

"""The central differences of the slab's `residual!` at `θ`, one column per unknown."""
function slab_jacobian(int, θ::AbstractVector{T}, params) where {T}
    N = length(θ)
    J = zeros(T, N, N)
    forward = zeros(T, N)
    backward = zeros(T, N)
    x = copy(θ)
    for k in 1:N
        δ = cbrt(eps(T)) * max(one(T), abs(θ[k]))
        x[k] = θ[k] + δ
        M.residual!(forward, x, nothing, params, int)
        up = x[k]
        x[k] = θ[k] - δ
        M.residual!(backward, x, nothing, params, int)
        J[:, k] .= (forward .- backward) ./ (up - x[k])
        x[k] = θ[k]
    end
    return J
end

"""Whether every state of a solution series is finite."""
finite_states(x) = all(n -> all(isfinite, x[n]), eachindex(x))

@testset "Hard constraint lifting" begin
    @testset "L1b the lifted field's derivatives are the derivatives of its value, $T" for T in (
        Float64,)
        # linear data: `u = 0.3 + 0.5x` at the bottom and `0.3 + 0.4t` and `0.8 + 0.4t` at the two
        # sides, with `v = 0.4` and `w = 0.5` there, so the corners agree and the lifted field is a
        # linear function of both arguments. Its two derivatives are then the central differences
        # of the transform's own `u`, whichever way the transform builds them.
        params = (
            c = T(0.5), l = T(1.0), A1 = T(0.8), A2 = T(0.0), B1 = T(0.8), B2 = T(0.0))
        ics = function (x, p)
            return (u = reshape(T(0.3) .+ T(0.5) .* x, :, 1),
                v = zeros(T, length(x), 1), w = fill(T(0.5), length(x), 1))
        end
        bcs = function (t, p)
            return (left = (u = [T(0.3) + T(0.4) * t], v = [T(0.4)], w = [T(0.5)]),
                right = (u = [T(0.8) + T(0.4) * t], v = [T(0.4)], w = [T(0.5)]))
        end
        problem = LagrangianPDEProblem(Wave.density(; params = params); D = 1,
            ics_function = ics, bcs_function = bcs,
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = (zero(T), one(T)),
            xstep = T(0.05), params = params)
        h = timestep(problem)
        δ = cbrt(eps(T))
        points = ((T(0.37), T(0.41)), (T(0.8), T(0.73)), (T(0.15), T(0.22)))
        # the coefficient slab: its `v` at every point, and its `w` at the top alone, because the
        # bottom it places is blended between the rule's own space nodes
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 5),
            xspan = (zero(T), one(T)), n = 3)
        cmethod = SpaceTimeGalerkin(ansatz, HardConstraintLifting();
            initial_guess = FitTo(InitialCondition()))
        Nc = length(cache(GeometricIntegrator(problem, cmethod)).x)
        θc = 2 .* rand(Xoshiro(20261116), T, Nc) .- 1
        _, cc, _, _ = lifting_slab(problem, cmethod, θc)
        tolc = sqrt(eps(T)) * maximum(abs, cc.u)
        for (t̂, x) in points
            at = spline_point(cc, problem, ansatz, T, t̂, x, h)
            later = spline_point(cc, problem, ansatz, T, t̂ + δ, x, h)
            earlier = spline_point(cc, problem, ansatz, T, t̂ - δ, x, h)
            @test abs(at.v[1] - (later.u[1] - earlier.u[1]) / (2δ) / h) ≤ tolc
        end
        for (_, x) in points
            at = spline_point(cc, problem, ansatz, T, one(T), x, h)
            inward = spline_point(cc, problem, ansatz, T, one(T), x - δ, h)
            outward = spline_point(cc, problem, ansatz, T, one(T), x + δ, h)
            @test abs(at.w[1] - (outward.u[1] - inward.u[1]) / (2δ)) ≤ tolc
        end
    end

    @testset "L5 a B-spline ansatz runs under the lifting, $T" for T in (Float64,)
        problem = lifting_problem(T; steps = 3, timespan = (zero(T), T(0.15)))
        ansatz = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 5), xspan = (zero(T), one(T)),
            n = 3)
        method = SpaceTimeGalerkin(ansatz, HardConstraintLifting();
            initial_guess = FitTo(ExactSolution()))
        N = length(cache(GeometricIntegrator(problem, method)).x)
        θ = 2 .* rand(Xoshiro(20261113), T, N) .- 1
        int, c, solstep, b = lifting_slab(problem, method, θ)
        h = timestep(problem)
        t̂, x = M.quadrature_points(c.ansatz)
        xa, xb = xspan(problem)
        t₀ = M.slab_start(problem, current(solstep))
        scale = maximum(abs, c.u)
        tol = tolerance(T) * scale
        for (corner, point, which) in ((1, xa, :left), (2, xb, :right))
            for tq in t̂
                field = spline_point(c, problem, ansatz, T, tq, point, h)
                sides = problem.bcs_function(t₀ + h * T(tq), parameters(problem))
                want = which === :left ? sides.left.u[1] : sides.right.u[1]
                @test abs(field.u[1] - want) ≤ tol
            end
        end
        values = problem.ics_function(collect(x), parameters(problem))
        for (r, xr) in enumerate(x)
            field = spline_point(c, problem, ansatz, T, zero(T), xr, h)
            @test abs(field.u[1] - values.u[r, 1]) ≤ tol
        end
        @test all(isfinite, b)
        # the run's rows are the block's own basis functions, so no identity is asserted on its
        # residual: the steps and its record are
        int = GeometricIntegrator(problem, method)
        c = cache(int)
        result = integrate(int)
        @test length(result.traces) == 3
        @test length(c.iterations) == 3
        @test finite_states(result.solution.u)
        b = zeros(T, N)
        M.residual!(b, θ, nothing, parameters(problem), int)
        @test all(isfinite, b)
        @info("the lifting's coefficient arm", T, c.iterations, c.residuals, c.converged,
            maximum(abs, b), VERSION, machine=Sys.MACHINE, cpu=Sys.CPU_NAME,
            blas_threads=BLAS.get_num_threads(), check_bounds=Base.JLOptions().check_bounds)
    end

    @testset "the lifting refuses the ansatz and the basis it cannot lift, $T" for T in (
        Float64,)
        problem = lifting_problem(T; steps = 1)
        # an ansatz other than the tensor B-spline one, here a co-moving spline, is refused by the
        # generic check of the coupling
        comoving = CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 8), xspan = (zero(T), one(T)))
        err = try
            GeometricIntegrator(problem, SpaceTimeGalerkin(comoving, HardConstraintLifting()))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("takes a TensorBSplineAnsatz", err.msg)
        # the coefficient arm reads the field of the slab's two ends at the time nodes of the
        # residual, so a basis that is free at those ends is refused rather than lifted at the
        # wrong time
        free = TensorBSplineAnsatz(degree = 2, ncells = (2, 5), xspan = (zero(T), one(T)),
            n = 3, x_boundary = Free())
        err = try
            GeometricIntegrator(problem, SpaceTimeGalerkin(free, HardConstraintLifting()))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("needs x_boundary = Dirichlet()", err.msg)
    end

    @testset "N3 a corner mismatch is a warning, not an error, $T" for T in (Float64,)
        plain = lifting_problem(T; steps = 1, timespan = (zero(T), T(0.05)))
        base = plain.bcs_function
        offset = function (t, p)
            sides = base(t, p)
            return (
                left = (u = sides.left.u .+ T(1e-2), v = sides.left.v,
                    w = sides.left.w),
                right = sides.right)
        end
        problem = LagrangianPDEProblem(plain.density; D = 1,
            ics_function = plain.ics_function, bcs_function = offset,
            timespan = plain.timespan, timestep = plain.timestep, xspan = plain.xspan,
            xstep = plain.xstep, params = plain.params)
        method = SpaceTimeGalerkin(
            TensorBSplineAnsatz(degree = 2, ncells = (2, 5), xspan = (zero(T), one(T)), n = 3),
            HardConstraintLifting(); initial_guess = FitTo(InitialCondition()))
        # the warning is the integrator's, at its construction: the cache a solver builds for
        # another element type is built on top of it and says nothing, so building warns once and
        # running the integrator that was already built warns nothing more
        built, int = Test.collect_test_logs(min_level = Base.CoreLogging.Debug) do
            GeometricIntegrator(problem, method)
        end
        @test length(filter(l -> occursin("corner", l.message), built)) == 1
        run_logs, _ = Test.collect_test_logs(min_level = Base.CoreLogging.Debug) do
            integrate(int)
        end
        @test isempty(filter(l -> occursin("corner", l.message), run_logs))
        # one integrator, built and run, warns once
        for _ in 1:2
            logs, _ = Test.collect_test_logs(min_level = Base.CoreLogging.Debug) do
                integrate(problem, method)
            end
            warnings = filter(l -> occursin("corner", l.message), logs)
            @test length(warnings) == 1
            @test occursin("left", first(warnings).message)
        end
        result = integrate(problem, method)
        @test length(result.traces) == 1
    end

    @testset "pre-tabulated BCs, zero-allocation residual!, off-node lifting, and edges, $T" for T in (
        Float64, Float32)
        allocations(f::F, a...) where {F} = (f(a...); @allocated f(a...))
        # Counting BC wrapper on a non-zero time-dependent boundary condition so stale step-0 BCs
        # fail on step 2+ and any per-residual BC call is observed directly.
        xa, xb = zero(T), one(T)
        h = T(0.05)
        ga(t) = T(0.5) + T(2) * t + t^2
        ga_t(t) = T(2) + T(2) * t
        gb(t) = T(-0.3) + sin(T(3) * t)
        gb_t(t) = T(3) * cos(T(3) * t)
        u_exact(t, x) = (one(T) - x) * ga(t) + x * gb(t)
        v_exact(t, x) = (one(T) - x) * ga_t(t) + x * gb_t(t)
        w_exact(t, x) = gb(t) - ga(t)
        bc_calls = Ref(0)
        td_ics(x, p) = (
            u = reshape(T[u_exact(zero(T), xi) for xi in x], :, 1),
            v = reshape(T[v_exact(zero(T), xi) for xi in x], :, 1),
            w = reshape(T[w_exact(zero(T), xi) for xi in x], :, 1))
        td_bcs(t, p) = begin
            bc_calls[] += 1
            (left = (u = [ga(t)], v = [ga_t(t)], w = [w_exact(t, xa)]),
                right = (u = [gb(t)], v = [gb_t(t)], w = [w_exact(t, xb)]))
        end
        td_prob = LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
            D = 1, ics_function = td_ics, bcs_function = td_bcs,
            timespan = (zero(T), T(0.15)), timestep = h, xspan = (xa, xb), xstep = T(0.1),
            params = (c = T(0.5),))

        # 1. BSpline + HardConstraintLifting: zero allocations, zero BC calls in residual!, and
        #    multi-step time-dependent BC refresh plus Dual cache consistency.
        bs_ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 5), xspan = (xa, xb), n = 3)
        bs_int = GeometricIntegrator(td_prob, SpaceTimeGalerkin(bs_ansatz, HardConstraintLifting()))
        bs_c = cache(bs_int)
        sol = GeometricSolution(td_prob)
        ss = solutionstep(bs_int, sol[0])
        reset!(ss, timesteps(sol)[1])
        M.slab_bottom!(bs_c, bs_c.coupling, td_prob, bs_ansatz, current(ss))
        rng = Xoshiro(20261220)
        θ_bs = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(bs_c))]
        b_bs = zeros(T, length(θ_bs))
        bc_calls[] = 0
        M.residual!(b_bs, θ_bs, nothing, parameters(td_prob), bs_int)
        @test bc_calls[] == 0
        M.trace!(bs_c, td_prob)
        @test bc_calls[] == 0
        if Base.JLOptions().check_bounds != 1
            # skipped where a run forces --check-bounds=yes
            @test allocations(collect, θ_bs) > 0
            @test allocations(
                M.residual!, b_bs, θ_bs, nothing, parameters(td_prob), bs_int) == 0
        end
        # Advance to step 2 (c.steps == 1 > 0) and verify BCs refresh for the new slab start time
        bs_c.steps = 1
        reset!(ss, timesteps(sol)[2])
        M.slab_bottom!(bs_c, bs_c.coupling, td_prob, bs_ansatz, current(ss))
        M.residual!(b_bs, θ_bs, nothing, parameters(td_prob), bs_int)
        t₀_step2 = M.slab_start(td_prob, current(ss))
        t̂_bs, _ = M.quadrature_points(bs_c.ansatz)
        bc_calls[] = 0
        # The end value is the spline's u less (u at the end − g): the test's spline evaluation
        # and the reduction's each sum the three time functions that do not vanish at tq (|c| ≤ 1,
        # a partition of unity), ≤ 3 eps each, and the side term rounds twice on magnitudes
        # ≤ max(1, |g|): ≲ 9 eps · max(1, |g|). Step-0 tables miss g by |g(t₀ + h t̂) − g(h t̂)|,
        # far above the bound, which the last check asserts with the pass bound.
        for (which, point) in ((:left, xa), (:right, xb))
            for tq in t̂_bs
                field = spline_point(bs_c, td_prob, bs_ansatz, T, tq, point, h)
                want = which === :left ? ga(t₀_step2 + h * T(tq)) : gb(t₀_step2 + h * T(tq))
                @test abs(field.u[1] - want) ≤ 16 * eps(T) * max(one(T), abs(want))
            end
        end
        stale = ga(h * T(t̂_bs[1]))
        want_1 = ga(t₀_step2 + h * T(t̂_bs[1]))
        @test abs(stale - want_1) > 16 * eps(T) * max(one(T), abs(want_1))
        @test bc_calls[] == 0
        # Top of slab (t̂ = 1) at output grid (off-node) must match step 2's BCs at t₀ + h with 0 BC calls
        M.assign!(current(ss).u, current(ss).v, current(ss).w, bs_c, td_prob)
        @test bc_calls[] == 0
        # the same sums as above at t̂ = 1 on the output grid: ≲ 9 eps · max(1, |g|)
        @test abs(current(ss).u[1] - ga(t₀_step2 + h)) ≤
              16 * eps(T) * max(one(T), abs(ga(t₀_step2 + h)))
        @test abs(current(ss).u[end] - gb(t₀_step2 + h)) ≤
              16 * eps(T) * max(one(T), abs(gb(t₀_step2 + h)))
        # With zero spline coefficients, the lifted slope w matches the transfinite lift formula
        M.residual!(b_bs, zeros(T, length(θ_bs)), nothing, parameters(td_prob), bs_int)
        span_bs = xb - xa
        dw0 = (gb(t₀_step2) - ga(t₀_step2)) / span_bs
        for q in axes(bs_c.w, 1)
            φ_q = one(T) - T(t̂_bs[q])
            tq = t₀_step2 + h * T(t̂_bs[q])
            dw_q = (gb(tq) - ga(tq)) / span_bs
            want_w = φ_q .* (bs_c.coupling.bottom_w[:, 1] .- dw0) .+ dw_q
            # the transform and want_w round the same three-term formula in a different order,
            # with the slopes from (g_b − g_a) / span on the two sides: about six roundings on
            # operands within a small factor of max(1, |want_w|), ≲ 12 eps
            @test maximum(abs, bs_c.w[q, :, 1] .- want_w) ≤
                  16 * eps(T) * max(one(T), maximum(abs, want_w))
        end
        M.residual!(b_bs, θ_bs, nothing, parameters(td_prob), bs_int)
        # Copy into a Dual cache transfers the refreshed step-2 BC tables as well as bottom data
        DType = ForwardDiff.Dual{Nothing, T, 1}
        bs_dual_c = cache(bs_int, DType)
        M.copy_coupling_data!(bs_dual_c.coupling, bs_c.coupling)
        @test bs_dual_c.coupling.sides.left_u == bs_c.coupling.sides.left_u
        @test bs_dual_c.coupling.sides.left_v == bs_c.coupling.sides.left_v
        @test bs_dual_c.coupling.sides.right_u == bs_c.coupling.sides.right_u
        @test bs_dual_c.coupling.sides.right_v == bs_c.coupling.sides.right_v
        # ForwardDiff Jacobian at step 2 agrees with finite differences (Dual cache copies BCs)
        J_ad = ForwardDiff.jacobian(
            z -> begin
                out = similar(z)
                M.residual!(out, z, nothing, parameters(td_prob), bs_int)
                out
            end, θ_bs)
        J_fd = slab_jacobian(bs_int, θ_bs, parameters(td_prob))
        # central differences with the step δ of slab_jacobian (|θ| ≤ 1): truncation O(δ²),
        # rounding O(eps/δ)
        δ_bs = cbrt(eps(T))
        @test maximum(abs, J_ad .- J_fd) ≤
              10 * (δ_bs^2 + eps(T) / δ_bs) * maximum(abs, J_ad)

        # 2. Off-node lifting_datum interpolation (empty, below, on-node, midpoint, above, -0.0, ±Inf, NaN)
        nodes_d = T[0.1, 0.35, 0.65, 0.9]
        col_d = T[1.2, -0.4, 2.5, 0.8]
        @test M.lifting_datum(col_d, T[], T(0.5), T(7), T(9)) === T(7)
        @test isnan(M.lifting_datum(col_d, T[], T(NaN), T(7), T(9)))
        @test M.lifting_datum(col_d, nodes_d, T(0.05), T(7), T(9)) === T(7)
        @test M.lifting_datum(col_d, nodes_d, T(0.95), T(7), T(9)) === T(9)
        @test M.lifting_datum(col_d, nodes_d, T(-Inf), T(7), T(9)) === T(7)
        @test M.lifting_datum(col_d, nodes_d, T(Inf), T(7), T(9)) === T(9)
        nan_out = M.lifting_datum(col_d, nodes_d, T(NaN), T(7), T(9))
        @test nan_out isa T && isnan(nan_out)
        # Signed negative zero matches nodes equal to zero at both first and interior positions
        @test M.lifting_datum(T[1.0, 2.0], T[0.0, 1.0], -zero(T), T(7), T(9)) === T(1.0)
        @test M.lifting_datum(
            T[Inf, 2.0, Inf], T[-1.0, 0.0, 1.0], -zero(T), T(7), T(9)) === T(2.0)
        @test M.lifting_datum(
            T[Inf, 2.0, Inf], T[-1.0, -zero(T), 1.0], zero(T), T(7), T(9)) === T(2.0)
        for i in eachindex(nodes_d)
            @test M.lifting_datum(col_d, nodes_d, nodes_d[i], T(7), T(9)) === col_d[i]
        end
        x_mid = (nodes_d[2] + nodes_d[3]) / 2
        @test M.lifting_datum(col_d, nodes_d, x_mid, T(7), T(9)) ≈ (col_d[2] + col_d[3]) / 2 rtol = 8 *
                                                                                                    eps(T)
        # Off-node transform_field! on the t̂ = 1 output grid returns finite values of type T
        x_out = collect(xgrid(td_prob))
        n_out = length(x_out)
        u_top = zeros(T, n_out, 1)
        v_top = zeros(T, n_out, 1)
        w_top = zeros(T, n_out, 1)
        M.top_field!(u_top, v_top, w_top, bs_c, M.output_evaluation(bs_c.ansatz), td_prob)
        @test eltype(u_top) === T && eltype(v_top) === T && eltype(w_top) === T
        @test all(isfinite, u_top) && all(isfinite, v_top) && all(isfinite, w_top)

        # 3. Extreme scales 3e8 and 3e-8 and NaN propagation
        base_prob = Wave.problem(T = T, timespan = (xa, T(0.1)), timestep = h, xstep = T(0.1))
        base_int = GeometricIntegrator(base_prob, SpaceTimeGalerkin(bs_ansatz, HardConstraintLifting()))
        base_c = cache(base_int)
        base_sol = GeometricSolution(base_prob)
        base_ss = solutionstep(base_int, base_sol[0])
        reset!(base_ss, timesteps(base_sol)[1])
        M.slab_bottom!(base_c, base_c.coupling, base_prob, bs_ansatz, current(base_ss))
        b_unit = zeros(T, length(θ_bs))
        M.residual!(b_unit, θ_bs, nothing, parameters(base_prob), base_int)
        for scale in (T(3e8), T(3e-8))
            p_sc = Wave.problem(
                T = T, timespan = (xa, T(0.1)), timestep = h, xstep = T(0.1),
                params = (
                    c = T(0.5), A1 = T(0.8) * scale, A2 = zero(T), B1 = T(0.8) * scale,
                    B2 = zero(T), l = one(T)))
            int_sc = GeometricIntegrator(p_sc, SpaceTimeGalerkin(bs_ansatz, HardConstraintLifting()))
            c_sc = cache(int_sc)
            sol_sc = GeometricSolution(p_sc)
            ss_sc = solutionstep(int_sc, sol_sc[0])
            reset!(ss_sc, timesteps(sol_sc)[1])
            M.slab_bottom!(c_sc, c_sc.coupling, p_sc, bs_ansatz, current(ss_sc))
            b_sc = zeros(T, length(θ_bs))
            M.residual!(b_sc, scale .* θ_bs, nothing, parameters(p_sc), int_sc)
            @test eltype(b_sc) === T
            @test all(isfinite, b_sc)
            # The residual is linear in θ and in the data. Neither the scale nor 0.8 · scale is a
            # power of two, so the two runs round each entry's quadrature sum independently, by
            # ≤ 2 n eps of the sum of its n terms. That worst case, with tens of terms, is above
            # the literal; the difference measures ≤ 3 eps of the largest entry in both
            # precisions, and the literal keeps a margin of 10 over it.
            @test maximum(abs, b_sc .- scale .* b_unit) ≤
                  32 * eps(T) * maximum(abs, scale .* b_unit)
        end
        # NaN in state propagates without throwing
        θ_nan = copy(θ_bs)
        θ_nan[1] = T(NaN)
        b_nan = zeros(T, length(θ_nan))
        @test M.residual!(b_nan, θ_nan, nothing, parameters(base_prob), base_int) ===
              nothing
        @test any(isnan, b_nan)
    end

    @testset "HardConstraintLifting with default reduced time rule, $T" for T in (
        Float64, Float32)
        allocs(f::F, v::V) where {F, V} = (f(v); @allocated f(v))
        xa, xb = zero(T), one(T)
        h = T(0.05)
        bc_calls = Ref(0)
        ga(t) = T(0.5) + T(2) * t
        gb(t) = T(-0.3) + sin(T(3) * t)
        td_ics(x, p) = (
            u = reshape(T[(one(T) - xi) * ga(zero(T)) + xi * gb(zero(T)) for xi in x], :, 1),
            v = zeros(T, length(x), 1),
            w = fill(gb(zero(T)) - ga(zero(T)), length(x), 1))
        td_bcs(t, p) = begin
            bc_calls[] += 1
            (left = (u = [ga(t)], v = [T(2)], w = [gb(t) - ga(t)]),
                right = (u = [gb(t)], v = [T(3) * cos(T(3) * t)], w = [gb(t) - ga(t)]))
        end
        td_prob = LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
            D = 1, ics_function = td_ics, bcs_function = td_bcs,
            timespan = (zero(T), T(0.1)), timestep = h, xspan = (xa, xb), xstep = T(0.2),
            params = (c = T(0.5),))

        for p in (1, 2), nt_cells in (1, 2)

            ansatz = TensorBSplineAnsatz(degree = p, ncells = (nt_cells, 5), xspan = (
                xa, xb))
            # lifting_time_nodes aligns directly with interior time_quadrature_nodes
            @test M.lifting_time_nodes(ansatz) == M.time_quadrature_nodes(ansatz)
            @test length(M.lifting_time_nodes(ansatz)) == nt_cells * p
            @test eltype(M.lifting_time_nodes(ansatz)) === T

            int = GeometricIntegrator(td_prob, SpaceTimeGalerkin(ansatz, HardConstraintLifting()))
            c = cache(int)
            @test c.ansatz.tabulation.time.node == M.time_quadrature_nodes(ansatz)
            @test c.coupling.sides.t == [zero(T); M.time_quadrature_nodes(ansatz); one(T)]

            sol = GeometricSolution(td_prob)
            ss = solutionstep(int, sol[0])
            reset!(ss, timesteps(sol)[1])
            M.slab_bottom!(c, c.coupling, td_prob, ansatz, current(ss))
            rng = Xoshiro(20261221 + p + nt_cells)
            θ = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(c))]
            b = zeros(T, length(θ))
            bc_calls[] = 0
            M.residual!(b, θ, nothing, parameters(td_prob), int)
            # SideTable hits every interior time node directly with zero bcs_function fallback calls
            @test bc_calls[] == 0
            @test all(isfinite, b)
            assert_no_upcast(b, T)
            assert_no_upcast(c.u, T)
            # skipped where a run forces --check-bounds=yes
            if Base.JLOptions().check_bounds != 1
                pr = parameters(td_prob)
                res(y) = M.residual!(b, y, nothing, pr, int)
                @test allocs(collect, θ) > 0
                @test allocs(res, θ) == 0
            end
        end
    end
end
