using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using GeometricSolvers: BlockEliminated
using MultisymplecticIntegrators
using Random
using SimpleSplines
using Test

import GeometricEquations: problem
import GeometricIntegratorsBase: GeometricIntegrator, cache, solutionstep

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/action_oracle.jl")

"""A coupling that implements none of the seam, so that each missing function is refused."""
struct Bare <: SlabCoupling end

"""A coupling that declares its free rows and nothing else, so that its residual is refused."""
struct RowsOnly <: SlabCoupling end

M.free_rows(::RowsOnly, a::SpaceTimeAnsatz) = M.ntime_functions(a)

"""
A coupling that restricts the bottom row as `CoefficientRestriction` does, and lifts the field by
the known function [`lift`](@ref) through the coupling's transform of the field.
"""
struct Lifted <: SlabCoupling end

M.free_rows(::Lifted, a::SpaceTimeAnsatz) = M.ntime_functions(a) - 1

"""An ansatz that declares no direct linear method, so that its slab holds no linear solver."""
struct NoDirect <: SpaceTimeAnsatz end

function M.coupling_data(c::Lifted, a::TensorBSplineAnsatz, p::LagrangianPDEProblem,
        ::Type{ST}) where {ST}
    return M.RestrictionData{ST}(c, M.nspace_functions(a), components(p))
end

function M.coupling_data_type(::Lifted, ::TensorBSplineAnsatz, ::LagrangianPDEProblem,
        ::Type{ST}) where {ST}
    return M.RestrictionData{ST, Lifted}
end

"""
    lift(t̂, x, d)

The lift of component `d` at `(t̂, x)`, and its two derivatives `∂_{t̂}` and `∂ₓ`: a polynomial that
is not zero at the top of the slab, nor at an interior point, and that differs per component.
"""
function lift(t̂, x, d)
    a = d + t̂ + t̂^2
    b = x * (1 - x) / 4
    return (a * b, (1 + 2t̂) * b, a * (1 - 2x) / 4)
end

function M.transform_field!(u, v, w, ::M.RestrictionData{ST, Lifted}, block, t̂, x, h,
        problem) where {ST}
    for d in axes(u, 3), r in axes(u, 2), q in axes(u, 1)
        ℓ, ℓt, ℓx = lift(t̂[q], x[r], d)
        u[q, r, d] += ℓ
        v[q, r, d] += ℓt / h
        w[q, r, d] += ℓx
    end
    return nothing
end

# The field of the top row of the coefficient array and its two derivatives at the points `x`, by
# SimpleSplines' own evaluation, component-major, without the lift.
function top_field(c, a::TensorBSplineAnsatz{T}, x, h) where {T}
    tb = SimpleSplines.bases(SimpleSplines.basis(a))[1]
    xb = SimpleSplines.bases(SimpleSplines.basis(a))[2]
    coeffs = c.ansatz.coeffs
    nt, nx, D = size(coeffs)
    u = zeros(T, length(x), D)
    v = zeros(T, length(x), D)
    w = zeros(T, length(x), D)
    for d in 1:D, j in 1:nx, (i, p) in enumerate(x)
        slope = sum(coeffs[k, j, d] * SimpleSplines.evaluate(tb, k, one(T), 1)
        for k in 1:nt)
        u[i, d] += coeffs[nt, j, d] * SimpleSplines.evaluate(xb, j, p)
        v[i, d] += slope / h * SimpleSplines.evaluate(xb, j, p)
        w[i, d] += coeffs[nt, j, d] * SimpleSplines.evaluate(xb, j, p, 1)
    end
    return u, v, w
end

function wave_ansatz(::Type{T}; ncells = (2, 20), degree = 2, n = 3,
        x_boundary = Dirichlet()) where {T}
    return TensorBSplineAnsatz(degree = degree, ncells = ncells,
        xspan = (zero(T), one(T)), n = n, x_boundary = x_boundary)
end

function wave_problem(::Type{T}; timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05)) where {T}
    return Wave.problem(T = T, timespan = timespan, timestep = timestep, xstep = xstep)
end

@testset "The coupling seam of the slab core" begin
    @testset "S1a the two hooks and the layout" for T in (Float64, Float32)
        problem = wave_problem(T)
        dirichlet = wave_ansatz(T)
        free = wave_ansatz(T; x_boundary = Free())
        nt = M.ntime_functions(dirichlet)
        nx = M.nspace_functions(dirichlet)
        nf = M.nspace_functions(free)
        # a coupling that fixes the bottom row leaves Nt - 1 free rows, and no unknowns of its own
        restricted = SpaceTimeGalerkin(dirichlet, CoefficientRestriction())
        @test total_free_coefficients(restricted, problem) == (nt - 1) * nx
        @test length(cache(GeometricIntegrator(problem, restricted)).x) == (nt - 1) * nx
        # the weak couplings leave all Nt rows free, and add their multipliers behind them
        weak = SpaceTimeGalerkin(dirichlet, WeakInitialCondition())
        @test total_free_coefficients(weak, problem) == nt * nx + nx
        @test length(cache(GeometricIntegrator(problem, weak)).x) == nt * nx + nx
        full = SpaceTimeGalerkin(free, WeakInitialAndBoundaryConditions())
        @test total_free_coefficients(full, problem) == nt * nf + (nf - 2) + 2 * nt
        @test length(cache(GeometricIntegrator(problem, full)).x) ==
              nt * nf + (nf - 2) + 2 * nt
        # the block's own sizes are that count: the bottom multipliers and those of the two ends
        block = cache(GeometricIntegrator(problem, full)).coupling
        @test length(block.initial_multiplier) + length(block.boundary_multiplier) ==
              (nf - 2) + 2 * nt
        # every block carries its coupling
        @test coupling(block) === coupling(full)
        @test coupling(cache(GeometricIntegrator(problem, restricted)).coupling) ===
              coupling(restricted)
        # the core asks the coupling for its residual term: the restriction's momentum load reaches
        # the row of the bottom test function, and setting the load aside takes it away again
        int = GeometricIntegrator(problem, restricted)
        c = cache(int)
        solstep = solutionstep(int, GeometricSolution(problem)[0])
        M.slab_bottom!(c, c.coupling, problem, dirichlet, solstep)
        x = copy(c.x)
        b1 = similar(x)
        b2 = similar(x)
        p = parameters(problem)
        M.residual!(b1, x, nothing, p, int)
        flux = copy(c.coupling.flux)
        fill!(c.coupling.flux, zero(T))
        M.residual!(b2, x, nothing, p, int)
        c.coupling.flux .= flux
        @test any(x -> !iszero(x), flux)
        for d in 1:components(problem), j in 1:nx

            row = M.free_index(1, j, d, nt - 1, nx)
            @test b1[row] == b2[row] + flux[j, d]
        end
        # the coupling's load reaches the row of the bottom test function, and no other
        @test count(k -> b1[k] != b2[k], eachindex(b1)) == nx * components(problem)
    end

    @testset "S1b a coupling without the seam is refused, function by function" for T in (
        Float64, Float32)
        problem = wave_problem(T)
        # no free rows: the integrator cannot be built
        err = try
            GeometricIntegrator(problem, SpaceTimeGalerkin(wave_ansatz(T), Bare()))
            nothing
        catch e
            e
        end
        @test err isa MethodError
        @test err.f === M.free_rows
        # free rows and no term of the residual: the residual is refused, not run as a no-op
        int = GeometricIntegrator(problem, SpaceTimeGalerkin(wave_ansatz(T), RowsOnly()))
        c = cache(int)
        @test c.coupling isa M.NoCouplingData{RowsOnly}
        @test coupling(c.coupling) === RowsOnly()
        b = similar(c.x)
        err = try
            M.residual!(b, c.x, nothing, parameters(problem), int)
            nothing
        catch e
            e
        end
        @test err isa MethodError
        @test err.f === M.coupling_term!
        # the per-coupling declarations: one free_rows method per coupling, no default term
        @test !hasmethod(M.free_rows, Tuple{SlabCoupling, SpaceTimeAnsatz})
        @test !hasmethod(M.coupling_term!,
            Tuple{Any, Any, M.CouplingData, Any, Any, Any})
    end

    @testset "S1c the coupling's transform of the field, $T" for T in (Float64, Float32)
        for problem in (wave_problem(T; timespan = (zero(T), T(0.1))),
            VectorWave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05)))
            a = wave_ansatz(T)
            method = SpaceTimeGalerkin(a, Lifted())
            D = components(problem)
            # the residual is the gradient of the action of the lifted field
            int = GeometricIntegrator(problem, method)
            c = cache(int)
            solstep = solutionstep(int, GeometricSolution(problem)[0])
            M.slab_bottom!(c, c.coupling, problem, a, solstep)
            oracle = ActionOracle(problem, method; restricted = true, lift = lift)
            unlifted = ActionOracle(problem, method; restricted = true)
            datum = first_datum(oracle)
            θ = 2 .* rand(Xoshiro(D), T, length(c.x)) .- 1
            b = similar(θ)
            M.residual!(b, θ, nothing, parameters(problem), int)
            ∇S = oracle_residual(oracle, datum, θ)
            scale = maximum(abs, ∇S)
            @test scale ≥ T(1 // 100)
            @test maximum(abs, b - ∇S) ≤ 100 * eps(T) * scale
            # the lift is visible: the residual of the unlifted field is another one
            @test maximum(abs, b - oracle_residual(unlifted, datum, θ)) >
                  T(1 // 100) * scale
            # the trace and the solution are the ansatz's field at the top of the slab plus the lift
            result = integrate(int)
            h = timestep(problem)
            nodes = space_quadrature_nodes(a)
            u, v, w = top_field(c, a, nodes, h)
            for d in 1:D, (r, x) in enumerate(nodes)

                ℓ, ℓt, ℓx = lift(one(T), x, d)
                @test c.trace_u[r, d] ≈ u[r, d] + ℓ atol = 100 * eps(T)
                @test c.trace_v[r, d] ≈ v[r, d] + ℓt / h atol = 100 * eps(T) / h
                @test c.trace_w[r, d] ≈ w[r, d] + ℓx atol = 100 * eps(T)
            end
            grid = xgrid(problem)
            n = length(grid)
            ug, vg, wg = top_field(c, a, grid, h)
            final = ntime(result.solution)
            for d in 1:D, (i, x) in enumerate(grid)

                k = (d - 1) * n + i
                ℓ, ℓt, ℓx = lift(one(T), x, d)
                @test result.solution.u[final][k] ≈ ug[i, d] + ℓ atol = 100 * eps(T)
                @test result.solution.v[final][k] ≈ vg[i, d] + ℓt / h atol = 100 * eps(T) /
                                                                             h
                @test result.solution.w[final][k] ≈ wg[i, d] + ℓx atol = 100 * eps(T)
            end
            assert_no_upcast(result.solution.u, T)
        end
    end

    @testset "S1d the cache holds an ansatz block and a coupling block, $T" for T in (Float64,
        Float32)
        problem = wave_problem(T)
        for method in (SpaceTimeGalerkin(wave_ansatz(T), CoefficientRestriction()),
            SpaceTimeGalerkin(wave_ansatz(T), WeakInitialCondition()),
            SpaceTimeGalerkin(wave_ansatz(T; x_boundary = Free()),
            WeakInitialAndBoundaryConditions()),
            SpaceTimeGalerkin(wave_ansatz(T); initial_guess = FitTo(PreviousSlab())))
            c = cache(GeometricIntegrator(problem, method))
            names = fieldnames(typeof(c))
            # the guess keeps no scratch in the cache
            for field in (:sample, :fit, :initial_sample, :taylor, :weighted, :load, :fibre)
                @test field ∉ names
            end
            # what only the B-spline ansatz fills is in its block, and the restriction's datum in
            # the restriction's block
            for field in (:coeffs, :residual, :top, :tabulation, :evaluation, :bottom, :flux)
                @test field ∉ names
            end
            @test c.ansatz isa M.TensorBSplineSlab{T, T}
            @test c.coupling isa M.CouplingData
            @test coupling(c.coupling) === coupling(method)
        end
    end

    @testset "S1e the trace and the solution share one evaluation, $T" for T in (Float64, Float32)
        problem = VectorWave.problem(
            T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05))
        int = GeometricIntegrator(problem, SpaceTimeGalerkin(wave_ansatz(T)))
        c = cache(int)
        s = c.ansatz
        s.coeffs .= 2 .* rand(Xoshiro(3), T, size(s.coeffs)) .- 1
        # the output grid moved onto the nodes of the trace, so both are read at the same points
        c.ansatz = M.TensorBSplineSlab{T, T}(
            s.coeffs, s.residual, s.top, s.tabulation, s.trace,
            s.trace, s.top_derivatives, s.top_expansion)
        nq, D = size(c.trace_u)
        u, v, w = zeros(T, nq * D), zeros(T, nq * D), zeros(T, nq * D)
        M.assign!(u, v, w, c, problem)
        @test reshape(u, nq, D) == c.trace_u
        @test reshape(v, nq, D) == c.trace_v
        @test reshape(w, nq, D) == c.trace_w
        @test any(!iszero, c.trace_v)
    end
end

# Concrete function barriers for warm allocation measurements.
_core_allocations(f::F, args...) where {F} = (f(args...); @allocated f(args...))
_cache_at(int, ::Val{T}) where {T} = cache(int, T)

@testset "Levenberg–Marquardt Jacobian, weak form, and cache core" begin
    @testset "jacobian_of inference and preallocated lm_functions, $T" for T in (Float64, Float32)
        function sample_residual!(b, z)
            n = length(b)
            m = length(z)
            for i in 1:n
                j = mod1(i, m)
                k = mod1(i + 1, m)
                b[i] = T(1.7) * z[j]^2 - T(0.6) * z[j] * z[k] + sin(z[k])
            end
            return b
        end
        function exact_jacobian(z::AbstractVector{T}, n::Int) where {T}
            m = length(z)
            J = zeros(T, n, m)
            for i in 1:n
                j = mod1(i, m)
                k = mod1(i + 1, m)
                J[i, j] += T(3.4) * z[j] - T(0.6) * z[k]
                J[i, k] += -T(0.6) * z[j] + cos(z[k])
            end
            return J
        end

        # Each `rtol = 8 * eps(T)` in this testset compares two evaluations of one expression
        # that differ only in operation order (ForwardDiff's chain rule against the closed form,
        # or one Jacobian route against another), so the tree's 8-ulp acceptance applies.
        x12 = T.(2 .* rand(Xoshiro(11), 12) .- 1)
        J_inf = @inferred M.jacobian_of(sample_residual!, x12, 12)
        @test J_inf isa Matrix{T}
        @test J_inf ≈ exact_jacobian(x12, 12) rtol = 8 * eps(T)

        # Preallocated lm_functions(f!, x, n, N) allocates <= 64 B on warm J! and zero-fills N > n
        F_sq!, J_sq! = M.lm_functions(sample_residual!, x12, 12, 12)
        r_sq = similar(x12)
        r_ref = similar(x12)
        F_sq!(r_sq, x12, nothing)
        sample_residual!(r_ref, x12)
        @test r_sq == r_ref
        Jm_sq = Matrix{T}(undef, 12, 12)
        J_sq!(Jm_sq, x12, nothing)
        @test Jm_sq ≈ exact_jacobian(x12, 12) rtol = 8 * eps(T)
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test _core_allocations(collect, x12) > 0
            @test _core_allocations(J_sq!, Jm_sq, x12, nothing) ≤ 64
        end

        # Padded N > n clears dirty rows (n + 1):N
        x5 = T.(2 .* rand(Xoshiro(13), 5) .- 1)
        F_pad!, J_pad! = M.lm_functions(sample_residual!, x5, 3, 5)
        r_pad = fill(T(77), 5)
        F_pad!(r_pad, x5, nothing)
        @test all(iszero, view(r_pad, 4:5))
        Jm_pad = fill(T(99), 5, 5)
        J_pad!(Jm_pad, x5, nothing)
        @test view(Jm_pad, 1:3, :) ≈ exact_jacobian(x5, 3) rtol = 8 * eps(T)
        @test all(iszero, view(Jm_pad, 4:5, :))

        # Prototype-free lm_functions(f!, n, N = n) matches the preallocated overload
        _, J_old! = M.lm_functions(sample_residual!, 3, 5)
        Jm_old = fill(T(55), 5, 5)
        J_old!(Jm_old, x5, nothing)
        @test Jm_old ≈ Jm_pad rtol = 8 * eps(T)

        # Extreme scales and non-finite inputs preserve element type and propagate cleanly
        for s in (T(3e8), T(3e-8))
            xs = s .* x5
            # Use a purely linear residual so extreme scales stay finite in Float32
            lin!(b, z) = (for i in eachindex(b)
                    b[i] = T(2.3) * z[i] - T(0.7) * z[mod1(i + 1, length(z))]
                end; b)
            Js = @inferred M.jacobian_of(lin!, xs, 5)
            @test eltype(Js) === T
            @test Js ≈ T[2.3 -0.7 0 0 0; 0 2.3 -0.7 0 0; 0 0 2.3 -0.7 0; 0 0 0 2.3 -0.7;
                    -0.7 0 0 0 2.3] rtol = 8 * eps(T)
        end
        for bad in (T(NaN), T(Inf), -T(Inf))
            xbad = copy(x5)
            xbad[1] = bad
            Jbad = @inferred M.jacobian_of(sample_residual!, xbad, 3)
            @test eltype(Jbad) === T
            @test any(!isfinite, Jbad)
        end

        # initsolver(::LevenbergMarquardt, ...) preallocates JacobianConfig and writes Jm in place
        lm_prob = wave_problem(T; timespan = (zero(T), T(0.05)), timestep = T(0.05),
            xstep = T(0.25))
        lm_int = GeometricIntegrator(lm_prob,
            SpaceTimeGalerkin(wave_ansatz(T; ncells = (1, 4)), CoefficientRestriction());
            solver = LevenbergMarquardt())
        lm_s = GeometricIntegratorsBase.solver(lm_int)
        lm_x = copy(cache(lm_int).x)
        lm_Jm = Matrix{T}(undef, length(lm_x), length(lm_x))
        lm_s.prob.J(lm_Jm, lm_x, lm_s.p)
        lm_ref = M.jacobian_of((b, y) -> M.residual!(b, y, lm_s.p), lm_x, length(lm_x))
        @test isapprox(lm_Jm, lm_ref; rtol = 8 * eps(T))
        @test any(!iszero, lm_Jm)
        if Base.JLOptions().check_bounds != 1
            @test _core_allocations(lm_s.prob.J, lm_Jm, lm_x, lm_s.p) ≤ 64
        end

        # Projected LevenbergMarquardt(variable_projection = true) shares the same preallocated J!
        vp_a = FixedBoundaryNetwork(Sx = 4, St = 4, xspan = (zero(T), one(T)),
            ncells = 4, D = 1)
        vp_int = GeometricIntegrator(lm_prob, SpaceTimeGalerkin(vp_a, FixedBoundary());
            solver = LevenbergMarquardt(variable_projection = true))
        vp_s = GeometricIntegratorsBase.solver(vp_int)
        @test vp_s.prob isa BlockEliminated
        vp_x = copy(cache(vp_int).x)
        vp_Jm = Matrix{T}(undef, length(vp_x), length(vp_x))
        vp_s.prob.prob.J(vp_Jm, vp_x, vp_s.p)
        vp_ref = M.jacobian_of((b, y) -> M.residual!(b, y, vp_s.p), vp_x, length(vp_x))
        @test isapprox(vp_Jm, vp_ref; rtol = 8 * eps(T))
        @test any(!iszero, vp_Jm)
        if Base.JLOptions().check_bounds != 1
            @test _core_allocations(vp_s.prob.prob.J, vp_Jm, vp_x, vp_s.p) ≤ 64
        end
    end

    @testset "weak_form accuracy, repeated calls, and edge inputs, $T" for T in (Float64, Float32)
        problem = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))
        a = wave_ansatz(T; ncells = (2, 8))
        int = GeometricIntegrator(problem, SpaceTimeGalerkin(a, CoefficientRestriction()))
        c = cache(int)
        tab = c.ansatz.tabulation
        t_ax, x_ax = tab.time, tab.space
        qt, qx = M.nquadrature(t_ax), M.nquadrature(x_ax)
        D = components(problem)
        h = timestep(problem)

        # Reference direct summation for slab_values! and interior_weak_form!: the same products,
        # so each `rtol = 8 * eps(T)` below is the 8-ulp acceptance of an identity
        coeffs = T.(2 .* rand(Xoshiro(21), size(c.ansatz.coeffs)...) .- 1)
        u_ref = zeros(T, qt, qx, D)
        v_ref = zeros(T, qt, qx, D)
        w_ref = zeros(T, qt, qx, D)
        for d in 1:D, q in 1:qt, r in 1:qx
            val = zero(T)
            vel = zero(T)
            grad = zero(T)
            for k in axes(t_ax.index, 2)
                ik = t_ax.index[q, k]
                ik == 0 && continue
                for l in axes(x_ax.index, 2)
                    jl = x_ax.index[r, l]
                    jl == 0 && continue
                    cv = coeffs[ik, jl, d]
                    val += cv * t_ax.value[q, k] * x_ax.value[r, l]
                    vel += cv * t_ax.slope[q, k] * x_ax.value[r, l]
                    grad += cv * t_ax.value[q, k] * x_ax.slope[r, l]
                end
            end
            u_ref[q, r, d] = val
            v_ref[q, r, d] = vel / h
            w_ref[q, r, d] = grad
        end

        # Dirty buffers are completely overwritten
        u_out = fill(T(NaN), qt, qx, D)
        v_out = fill(T(Inf), qt, qx, D)
        w_out = fill(-T(Inf), qt, qx, D)
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h)
        @test eltype(u_out) === T && eltype(v_out) === T && eltype(w_out) === T
        @test isapprox(u_out, u_ref; rtol = 8 * eps(T))
        @test isapprox(v_out, v_ref; rtol = 8 * eps(T))
        @test isapprox(w_out, w_ref; rtol = 8 * eps(T))

        # Reference interior_weak_form! and repeated-call idempotence
        du = T.(2 .* rand(Xoshiro(22), qt, qx, D) .- 1)
        dv = T.(2 .* rand(Xoshiro(23), qt, qx, D) .- 1)
        dw = T.(2 .* rand(Xoshiro(24), qt, qx, D) .- 1)
        res_ref = zeros(T, size(coeffs))
        for d in 1:D, q in 1:qt, r in 1:qx
            ω = t_ax.weight[q] * x_ax.weight[r]
            zu = h * ω * du[q, r, d]
            zv = ω * dv[q, r, d]
            zw = h * ω * dw[q, r, d]
            for k in axes(t_ax.index, 2)
                ik = t_ax.index[q, k]
                ik == 0 && continue
                for l in axes(x_ax.index, 2)
                    jl = x_ax.index[r, l]
                    jl == 0 && continue
                    res_ref[ik, jl, d] += zu * t_ax.value[q, k] * x_ax.value[r, l] +
                                          zv * t_ax.slope[q, k] * x_ax.value[r, l] +
                                          zw * t_ax.value[q, k] * x_ax.slope[r, l]
                end
            end
        end
        res_out = fill(T(42), size(coeffs))
        M.interior_weak_form!(res_out, du, dv, dw, tab, h)
        @test eltype(res_out) === T
        @test isapprox(res_out, res_ref; rtol = 8 * eps(T))
        res_first = copy(res_out)
        M.interior_weak_form!(res_out, du, dv, dw, tab, h)
        @test res_out == res_first

        # Two consecutive residual! calls return identical vectors
        solstep = solutionstep(int, GeometricSolution(problem)[0])
        M.slab_bottom!(c, c.coupling, problem, a, solstep)
        x = T.(2 .* rand(Xoshiro(25), length(c.x)) .- 1)
        b1 = similar(x)
        b2 = similar(x)
        M.residual!(b1, x, nothing, parameters(problem), int)
        M.residual!(b2, x, nothing, parameters(problem), int)
        @test b1 == b2
        @test any(!iszero, b1)

        # Scaled inputs (3e8 and 3e-8) agree to 8 * eps(T)
        for s in (T(3e8), T(3e-8))
            M.slab_values!(u_out, v_out, w_out, s .* coeffs, tab, h)
            @test eltype(u_out) === T
            @test isapprox(u_out, s .* u_ref; rtol = 8 * eps(T))
            @test isapprox(v_out, s .* v_ref; rtol = 8 * eps(T))
            @test isapprox(w_out, s .* w_ref; rtol = 8 * eps(T))
            M.interior_weak_form!(res_out, s .* du, s .* dv, s .* dw, tab, h)
            @test isapprox(res_out, s .* res_ref; rtol = 8 * eps(T))
        end

        # Non-finite inputs propagate into outputs without throwing
        for bad in (T(NaN), T(Inf), -T(Inf))
            cbad = copy(coeffs)
            cbad[1, 1, 1] = bad
            M.slab_values!(u_out, v_out, w_out, cbad, tab, h)
            @test eltype(u_out) === T
            @test any(!isfinite, u_out)
            xbad = copy(x)
            xbad[1] = bad
            M.residual!(b1, xbad, nothing, parameters(problem), int)
            @test eltype(b1) === T
            @test any(!isfinite, b1)
        end
    end

    @testset "guess_residual zero allocations and concrete linear_solver, $T" for T in (
        Float64, Float32)
        problem = wave_problem(T; timespan = (zero(T), T(0.15)), timestep = T(0.05),
            xstep = T(0.05))
        a = wave_ansatz(T; ncells = (2, 10))
        int_nl = GeometricIntegrator(problem, SpaceTimeGalerkin(a, CoefficientRestriction()))
        c_nl = cache(int_nl)
        # linear_solver field is concretely typed (Union{Nothing, ConcreteLS})
        ft_nl = fieldtype(typeof(c_nl), :linear_solver)
        @test ft_nl === Nothing ||
              (ft_nl isa Union &&
               all(m -> m === Nothing || isconcretetype(m), Base.uniontypes(ft_nl)))
        @test (@inferred cache(int_nl, T)) === c_nl

        solstep = solutionstep(int_nl, GeometricSolution(problem)[0])
        M.slab_bottom!(c_nl, c_nl.coupling, problem, a, solstep)
        x = copy(c_nl.x)
        p = parameters(problem)
        r0 = @inferred M.guess_residual(x, nothing, p, int_nl)
        @test r0 isa T
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test _core_allocations(collect, x) > 0
            @test _core_allocations(M.guess_residual, x, nothing, p, int_nl) == 0
        end

        # Direct linear solve: concrete linear_solver, single factorisation, matches nonlinear solve
        int_lin = GeometricIntegrator(problem,
            SpaceTimeGalerkin(a, CoefficientRestriction(); linear_solver = true))
        c_lin = cache(int_lin)
        @test (@inferred cache(int_lin, T)) === c_lin
        if Base.JLOptions().check_bounds != 1
            @test _core_allocations(_cache_at, int_lin, Val(T)) == 0
        end
        res_lin = integrate(int_lin)
        res_nl = integrate(int_nl)
        @test all(res_lin.stats.converged)
        @test M.factorisations(int_lin) == 1
        @test c_lin.linear_solver !== nothing
        @test isconcretetype(typeof(c_lin.linear_solver))
        # Both runs solve the same linear slab system and accept an iterate whose residual is
        # below its round-off bound r_b, about 400 eps(T) here. With ‖J⁻¹‖ ≈ 5.5 and ‖x‖ ≈ 5.2,
        # one step's coefficients then differ by up to 2‖J⁻¹‖ r_b ≈ 900 eps(T) ‖x‖, and the three
        # steps by about 2600 eps(T). The derived bound is looser than this literal, which keeps
        # a margin over the measured 2.1 eps (Float64) and 2.4 eps (Float32), Julia 1.13.5.
        @test isapprox(res_lin.solution.u[end], res_nl.solution.u[end];
            rtol = 128 * eps(T))
    end

    @testset "linear_solver_type of the slab cache, $T" for T in (Float64, Float32)
        # The held solver's type is the type that `factorise_held` builds with the ansatz's direct
        # method in the cache of the problem's element type, and `Nothing` in every other cache
        # and for an ansatz without a direct method.
        problem = wave_problem(T)
        a = wave_ansatz(T; ncells = (2, 10))
        J = [T(i == j) + T(i + 4(j - 1)) / 32 for i in 1:4, j in 1:4]
        @test (@inferred M.linear_solver_type(a, problem, T)) ===
              typeof(M.factorise_held(nothing, J, M.direct_method(a, T)))
        @test M.linear_solver_type(a, problem, M.RunningError{T}) === Nothing
        @test M.linear_solver_type(NoDirect(), problem, T) === Nothing
    end

    @testset "SpaceTimeGalerkinCache has no unbound constructor parameters" begin
        # The inner constructor replaces the positional constructor without type parameters, whose
        # `linear_solver::Union{Nothing, LS}` argument leaves `LS` unbound at `nothing`; Aqua's
        # `unbound_args` check in test/quality/aqua.jl covers the whole package.
        @test isempty(methods(SpaceTimeGalerkinCache))
    end
end
