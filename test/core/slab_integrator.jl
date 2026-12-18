using ForwardDiff: ForwardDiff
using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using GeometricSolvers: BlockEliminated
import GeometricSolvers as GS
using MultisymplecticIntegrators
using Random
using SimpleSplines
using Symbolics: @variables
using Test

import GeometricEquations: problem
import GeometricIntegratorsBase: GeometricIntegrator, cache, method, solutionstep, solver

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

@testset "Sparse Jacobian patterns and sparse direct solvers" begin
    function check_pattern_covers_dense(int, solstep, x, p)
        T = eltype(x)
        P = M.slab_sparsity_pattern(method(int), int.caches)
        n = length(x)
        @test P isa M.SparseMatrixCSC{Bool, Int}
        @test size(P) == (n, n)
        y = similar(x)
        cfg = ForwardDiff.JacobianConfig(nothing, y, x, ForwardDiff.Chunk{1}())
        J_dense = ForwardDiff.jacobian(
            (b, z) -> M.residual!(b, z, solstep, p, int), y, x, cfg, Val(false))
        @test eltype(J_dense) === T
        @test any(!iszero, J_dense)
        missing_nz = 0
        for j in 1:n, i in 1:n

            if !iszero(J_dense[i, j]) && !P[i, j]
                missing_nz += 1
            end
        end
        @test missing_nz == 0
        return P, J_dense
    end

    function coupled_vector_wave(::Type{T}; timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1), β = T(0.6)) where {T}
        base = VectorWave.problem(T = T, timespan = timespan, timestep = timestep, xstep = xstep)
        dens = VectorWave.vector_density(; params = parameters(base), D = 2, β = β)
        return LagrangianPDEProblem(dens; D = 2, ics_function = base.ics_function,
            bcs_function = base.bcs_function, timespan = timespan, timestep = timestep,
            xspan = xspan(base), xstep = xstep, params = parameters(base))
    end

    @testset "Structural sparsity completeness vs dense ForwardDiff, $T" for T in (
        Float64, Float32)
        p_wave = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.1))
        p_sg = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)), timestep = T(0.05),
            xstep = T(0.2))
        p_vw_coupled = coupled_vector_wave(T)
        p_vw_scalar = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))
        p_lt = LinearTransport.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))

        # 1. TensorBSplineAnsatz + CoefficientRestriction: Dirichlet, Free, Periodic; scalar & coupled
        for (prob, xb, nc) in (
            (p_wave, Dirichlet(), (2, 8)),
            (p_wave, Dirichlet(), (4, 4)),
            (p_sg, Free(), (2, 8)),
            (p_wave, Periodic(), (2, 8)),
            (p_vw_scalar, Dirichlet(), (2, 6)),
            (p_vw_coupled, Dirichlet(), (2, 6)),
            (p_lt, Periodic(), (2, 6)))
            a = TensorBSplineAnsatz(degree = 2, ncells = nc, xspan = xspan(prob),
                x_boundary = xb)
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, CoefficientRestriction());
                solver = GS.Picard())
            solstep = solutionstep(int, GeometricSolution(prob)[0])
            c = cache(int)
            M.slab_bottom!(c, c.coupling, prob, a, solstep)
            x = T.(2 .* rand(Xoshiro(101), length(c.x)) .- 1)
            P, _ = check_pattern_covers_dense(int, solstep, x, parameters(prob))
            @test count(identity, P) < length(P)
            # Scalar D=2 LagrangianDensity must have zero cross-component entries in P
            if prob === p_vw_scalar
                half = length(x) ÷ 2
                @test all(!, P[1:half, (half + 1):end])
                @test all(!, P[(half + 1):end, 1:half])
            elseif prob === p_vw_coupled || prob === p_lt
                half = length(x) ÷ 2
                @test any(P[1:half, (half + 1):end])
            end
        end

        # D = 3 and D = 4 uncoupled and coupled VectorWave structural sparsity completeness
        for D_dim in (3, 4)
            ics_d = (xs, pr) -> begin
                s = p_wave.ics_function(xs, pr)
                (u = repeat(s.u, 1, D_dim), v = repeat(s.v, 1, D_dim),
                    w = repeat(s.w, 1, D_dim))
            end
            bcs_d = (t, pr) -> begin
                s = p_wave.bcs_function(t, pr)
                (left = (u = fill(s.left.u[1], D_dim), v = fill(s.left.v[1], D_dim)),
                    right = (u = fill(s.right.u[1], D_dim), v = fill(s.right.v[1], D_dim)))
            end
            p_unc = LagrangianPDEProblem(p_wave.density; D = D_dim, ics_function = ics_d,
                bcs_function = bcs_d, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = xspan(p_wave), xstep = T(0.2), params = parameters(p_wave))
            p_cpl = LagrangianPDEProblem(
                VectorWave.vector_density(; params = parameters(p_wave), D = D_dim,
                    β = T(0.4));
                D = D_dim, ics_function = ics_d, bcs_function = bcs_d,
                timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = xspan(p_wave),
                xstep = T(0.2), params = parameters(p_wave))
            for prob in (p_unc, p_cpl)
                a = TensorBSplineAnsatz(degree = 2, ncells = (2, 4), xspan = xspan(prob),
                    x_boundary = Dirichlet())
                int = GeometricIntegrator(prob,
                    SpaceTimeGalerkin(a, CoefficientRestriction()); solver = GS.Picard())
                solstep = solutionstep(int, GeometricSolution(prob)[0])
                c = cache(int)
                M.slab_bottom!(c, c.coupling, prob, a, solstep)
                x = T.(2 .* rand(Xoshiro(106 + D_dim), length(c.x)) .- 1)
                P, _ = check_pattern_covers_dense(int, solstep, x, parameters(prob))
                blk = length(x) ÷ D_dim
                if prob === p_unc
                    @test all(!, P[1:blk, (blk + 1):end])
                else
                    @test any(P[1:blk, (blk + 1):end])
                end
            end
        end

        # 2. TensorBSplineAnsatz + WeakInitialCondition (:bspline & :lagrange), scalar & coupled
        for mb in (:bspline, :lagrange), prob in (p_wave, p_vw_coupled)

            a = TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(prob),
                x_boundary = Dirichlet())
            int = GeometricIntegrator(prob,
                SpaceTimeGalerkin(a, WeakInitialCondition(; multiplier_basis = mb));
                solver = GS.Picard())
            solstep = solutionstep(int, GeometricSolution(prob)[0])
            c = cache(int)
            M.slab_bottom!(c, c.coupling, prob, a, solstep)
            x = T.(2 .* rand(Xoshiro(102), length(c.x)) .- 1)
            P, _ = check_pattern_covers_dense(int, solstep, x, parameters(prob))
            nt = M.ntime_functions(a)
            nx = M.nspace_functions(a)
            D = components(prob)
            nfree = nt * nx * D
            # Multiplier-multiplier block is structurally zero
            @test all(!, P[(nfree + 1):end, (nfree + 1):end])
            # Asymmetric :top multiplier coupling: coeff row k = nt, coeff col a = 1
            @test any(P[M.free_index(nt, j, 1, nt, nx), nfree + 1] for j in 1:nx)
            @test any(P[nfree + 1, M.free_index(1, j, 1, nt, nx)] for j in 1:nx)
            @test !any(P[M.free_index(1, j, 1, nt, nx), nfree + 1] for j in 1:nx)
            @test !any(P[nfree + 1, M.free_index(nt, j, 1, nt, nx)] for j in 1:nx)
        end

        # 3. TensorBSplineAnsatz + WeakInitialAndBoundaryConditions (:bspline & :lagrange)
        for mb in (:bspline, :lagrange), prob in (p_wave, p_vw_coupled)

            a = TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(prob),
                x_boundary = Free())
            int = GeometricIntegrator(prob,
                SpaceTimeGalerkin(a,
                    WeakInitialAndBoundaryConditions(; multiplier_basis = mb));
                solver = GS.Picard())
            solstep = solutionstep(int, GeometricSolution(prob)[0])
            c = cache(int)
            M.slab_bottom!(c, c.coupling, prob, a, solstep)
            x = T.(2 .* rand(Xoshiro(103), length(c.x)) .- 1)
            P, _ = check_pattern_covers_dense(int, solstep, x, parameters(prob))
            nfree = M.ntime_functions(a) * M.nspace_functions(a) * components(prob)
            @test all(!, P[(nfree + 1):end, (nfree + 1):end])
        end

        # 4. TensorBSplineAnsatz + HardConstraintLifting (bottom row a = 1 couples to all test rows k = 1:Nt)
        for prob in (p_wave, p_vw_coupled)
            a = TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(prob),
                x_boundary = Dirichlet())
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, HardConstraintLifting());
                solver = GS.Picard())
            solstep = solutionstep(int, GeometricSolution(prob)[0])
            c = cache(int)
            M.slab_bottom!(c, c.coupling, prob, a, solstep)
            x = T.(2 .* rand(Xoshiro(104), length(c.x)) .- 1)
            P, J_dense = check_pattern_covers_dense(int, solstep, x, parameters(prob))
            nt = M.ntime_functions(a)
            nx = M.nspace_functions(a)
            # Confirm dense Jacobian actually has nonzero (k = nt, a = 1) entries
            @test any(!iszero(J_dense[M.free_index(nt, j, 1, nt, nx),
                          M.free_index(1, j, 1, nt, nx)]) for j in 1:nx)
            @test count(identity, P) < length(P)
        end

        # 5. CoMovingSplineAnsatz + CoefficientRestriction ((c, s) and (s, c) border blocks)
        p_per_vw = PeriodicVectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.25))
        for prob in (p_wave, p_per_vw)
            a = CoMovingSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(prob))
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, CoefficientRestriction());
                solver = GS.Picard())
            solstep = solutionstep(int, GeometricSolution(prob)[0])
            c = cache(int)
            M.slab_bottom!(c, c.coupling, prob, a, solstep)
            x = T.(2 .* rand(Xoshiro(105), length(c.x)) .- 1)
            P, J_dense = check_pattern_covers_dense(int, solstep, x, parameters(prob))
            nf = M.ntime_functions(a) - 1
            s_off = length(x) - nf
            @test any(!iszero, J_dense[1:s_off, (s_off + 1):end])
            @test any(!iszero, J_dense[(s_off + 1):end, 1:s_off])
            @test count(identity, P) < length(P)
        end

        # Dense ansätze return nothing from slab_sparsity_pattern
        elm_a = SpatialELMAnsatz(xspan = (zero(T), one(T)), nfeatures = 6, features = :tanh)
        m_elm = SpaceTimeGalerkin(elm_a, CoefficientRestriction())
        int_elm = GeometricIntegrator(p_wave, m_elm; solver = GS.Picard())
        @test M.slab_sparsity_pattern(m_elm, int_elm.caches) === nothing
        if T === Float64
            @variables sp_τ sp_ξ sp_q[1:2]
            sym_a = SymbolicAnsatz(sp_q[1] * sin(sp_q[2] * sp_ξ - sp_τ), sp_τ, sp_ξ,
                collect(sp_q); xspan = (zero(T), one(T)), start = T[1, 1], degree = 2,
                ncells = (2, 4))
            m_sym = SpaceTimeGalerkin(sym_a, WeakInitialAndBoundaryConditions())
            int_sym = GeometricIntegrator(p_wave, m_sym; solver = GS.Picard())
            @test M.slab_sparsity_pattern(m_sym, int_sym.caches) === nothing
        end
    end

    @testset "Sparse vs dense agreement, chord Newton, overrides, and flat co-moving, $T" for T in (
        Float64, Float32)
        dense_newton = GS.Newton(; linsolve = GS.LUFactorization(),
            globalization = GS.DogLeg(), jacobian = M.AutoForwardDiff())
        p_wave = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.1))
        p_sg = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)), timestep = T(0.05),
            xstep = T(0.2))
        p_vw = coupled_vector_wave(T)
        p_lt = LinearTransport.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))

        for (label, prob, m) in (
            ("CR Wave", p_wave,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 10), xspan = xspan(p_wave)),
                CoefficientRestriction())),
            ("CR SineGordon Free", p_sg,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_sg),
                    x_boundary = Free()),
                CoefficientRestriction())),
            ("CR LinearTransport Periodic", p_lt,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_lt),
                    x_boundary = Periodic()),
                CoefficientRestriction())),
            ("WIC bspline Wave", p_wave,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_wave)),
                WeakInitialCondition(; multiplier_basis = :bspline))),
            ("WIC lagrange Wave", p_wave,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_wave)),
                WeakInitialCondition(; multiplier_basis = :lagrange))),
            ("WIBC bspline coupled VectorWave", p_vw,
            SpaceTimeGalerkin(
                TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(p_vw),
                    x_boundary = Free()),
                WeakInitialAndBoundaryConditions(; multiplier_basis = :bspline))))
            int_sp = GeometricIntegrator(prob, m)
            expected_ls = T === Float64 ? GS.UMFPACKFactorization : GS.LUFactorization
            @test solver(int_sp).method.jacobian isa M.AutoSparse
            @test solver(int_sp).method.linsolve isa expected_ls
            res_sp = integrate(int_sp)
            res_dn = integrate(prob, m; solver = dense_newton)
            @test all(res_sp.stats.converged)
            @test all(res_dn.stats.converged)
            @test eltype(res_sp.solution.u[end]) === T
            @test res_sp.solution.u[end] != res_sp.solution.u[0]
            @test isapprox(res_sp.solution.u[end], res_dn.solution.u[end];
                rtol = 8 * eps(T))
        end

        # CoMovingSplineAnsatz keeps SVDFactorization and handles flat fields (∂ₓu ≡ 0)
        p_cm = PeriodicVectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.25))
        a_cm = CoMovingSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_cm))
        m_cm = SpaceTimeGalerkin(a_cm, CoefficientRestriction())
        int_cm = GeometricIntegrator(p_cm, m_cm)
        @test solver(int_cm).method.linsolve isa GS.SVDFactorization
        res_cm_sp = integrate(int_cm)
        res_cm_dn = integrate(p_cm, m_cm;
            solver = GS.Newton(; linsolve = GS.SVDFactorization(),
                globalization = GS.DogLeg(), jacobian = M.AutoForwardDiff()))
        @test all(res_cm_sp.stats.converged)
        @test eltype(res_cm_sp.solution.u[end]) === T
        @test isapprox(res_cm_sp.solution.u[end], res_cm_dn.solution.u[end];
            rtol = 8 * eps(T))

        # Flat field (∂ₓu ≡ 0) on CoMovingSplineAnsatz remains solvable via SVDFactorization
        p_flat = LagrangianPDEProblem(p_wave.density; D = 1,
            ics_function = (xs, _) -> (u = fill(T(0.5), length(xs), 1),
                v = zeros(T, length(xs), 1), w = zeros(T, length(xs), 1)),
            bcs_function = (t, _) -> (left = (u = T[0.5], v = T[0.0]),
                right = (u = T[0.5], v = T[0.0])),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.1), params = parameters(p_wave))
        m_flat = SpaceTimeGalerkin(
            CoMovingSplineAnsatz(degree = 2, ncells = (2, 8), xspan = (zero(T), one(T))),
            CoefficientRestriction())
        res_flat = integrate(p_flat, m_flat)
        @test all(res_flat.stats.converged)
        @test all(isfinite, res_flat.solution.u[end])

        # Chord Newton (Backtracking + reuse = 3 + keep_factor = true) across 4 steps
        m_chord = SpaceTimeGalerkin(
            TensorBSplineAnsatz(degree = 2, ncells = (2, 8), xspan = xspan(p_sg),
                x_boundary = Free()),
            CoefficientRestriction())
        chord_solver = GS.Newton(; globalization = GS.Backtracking(), reuse = 3,
            keep_factor = true)
        dense_chord = GS.Newton(; linsolve = GS.LUFactorization(),
            globalization = GS.Backtracking(), jacobian = M.AutoForwardDiff(),
            reuse = 3, keep_factor = true)
        int_chord = GeometricIntegrator(p_sg, m_chord; solver = chord_solver)
        expected_ls = T === Float64 ? GS.UMFPACKFactorization : GS.LUFactorization
        @test solver(int_chord).method.jacobian isa M.AutoSparse
        @test solver(int_chord).method.linsolve isa expected_ls
        res_chord = integrate(int_chord)
        res_ref = integrate(p_sg, m_chord; solver = dense_chord)
        @test all(res_chord.stats.converged)
        @test all(res_ref.stats.converged)
        @test eltype(res_chord.solution.u[end]) === T
        @test isapprox(res_chord.solution.u[end], res_ref.solution.u[end];
            rtol = 8 * eps(T))

        # Caller overrides that must not trigger UMFPACKFactorization refusal:
        # regularization > 0 on saddle-point WeakInitialCondition, LevenbergMarquardt,
        # explicit linear_solver_method = LUFactorization(), and mixed-precision LUFactorization
        m_wic = SpaceTimeGalerkin(
            TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(p_wave)),
            WeakInitialCondition())
        int_reg = GeometricIntegrator(p_wave, m_wic;
            solver = GS.Newton(; regularization = T(1e-12)))
        @test solver(int_reg).method.linsolve isa GS.LUFactorization
        @test all(integrate(int_reg).stats.converged)
        m_cr6 = SpaceTimeGalerkin(
            TensorBSplineAnsatz(degree = 2, ncells = (2, 6), xspan = xspan(p_wave)),
            CoefficientRestriction())
        int_lm = GeometricIntegrator(p_wave, m_cr6;
            solver = GS.Newton(; globalization = GS.LevenbergMarquardt(T)))
        @test solver(int_lm).method.linsolve isa GS.LUFactorization
        @test all(integrate(int_lm).stats.converged)
        int_explicit_lu = GeometricIntegrator(p_wave, m_cr6;
            linear_solver_method = GS.LUFactorization())
        @test solver(int_explicit_lu).method.linsolve isa GS.LUFactorization
        @test solver(int_explicit_lu).method.jacobian isa M.AutoSparse
        @test all(integrate(int_explicit_lu).stats.converged)
        other_T = T === Float64 ? Float32 : Float64
        int_mixed_lu = GeometricIntegrator(p_wave, m_cr6;
            solver = GS.Newton(; linsolve = GS.LUFactorization(other_T)))
        @test solver(int_mixed_lu).method.linsolve isa GS.LUFactorization{other_T}
        @test all(integrate(int_mixed_lu).stats.converged)
    end

    @testset "BigFloat TensorBSplineAnsatz uses AutoSparse + LUFactorization" begin
        T = BigFloat
        p_bf = Wave.problem(T = T, timespan = (zero(T), T(0.05)), timestep = T(0.05),
            xstep = T(0.25))
        m_bf = SpaceTimeGalerkin(
            TensorBSplineAnsatz(
                degree = 2, ncells = (2, 4), xspan = (zero(T), one(T)), n = 3,
                x_boundary = Dirichlet()),
            CoefficientRestriction())
        int_bf = GeometricIntegrator(p_bf, m_bf)
        @test solver(int_bf).method.jacobian isa M.AutoSparse
        @test solver(int_bf).method.linsolve isa GS.LUFactorization
        res_bf = integrate(int_bf)
        @test res_bf.stats.converged == [true]
        @test eltype(res_bf.solution.u[end]) === BigFloat
    end

    @testset "O(n) sparse scaling for TensorBSplineAnsatz from nx = 40 to nx = 160" begin
        nnzs = Int[]
        for nx in (40, 160)
            p = Wave.problem(T = Float64, timespan = (0.0, 0.1), timestep = 0.05,
                xstep = 1.0 / nx)
            a = TensorBSplineAnsatz(degree = 2, ncells = (2, nx), xspan = (0.0, 1.0))
            m = SpaceTimeGalerkin(a, CoefficientRestriction())
            int = GeometricIntegrator(p, m)
            P = M.slab_sparsity_pattern(m, int.caches)
            @test P isa M.SparseMatrixCSC{Bool, Int}
            @test solver(int).state.J isa M.SparseMatrixCSC{Float64, Int}
            push!(nnzs, count(identity, P))
            if nx == 160
                n = size(P, 1)
                @test count(identity, P) / (n * n) < 0.05
                res = integrate(int)
                @test all(res.stats.converged)
            end
        end
        # Linear growth (~4x), far below dense quadratic (16x)
        @test nnzs[2] / nnzs[1] < 5.0
    end
end

struct _ZeroBasedScratch{E} <: AbstractMatrix{E}
    data::Matrix{E}
end
Base.axes(A::_ZeroBasedScratch) = (0:(size(A.data, 1) - 1), 0:(size(A.data, 2) - 1))
Base.size(A::_ZeroBasedScratch) = size(A.data)
Base.getindex(A::_ZeroBasedScratch, i::Int, j::Int) = A.data[i + 1, j + 1]
Base.setindex!(A::_ZeroBasedScratch, v, i::Int, j::Int) = (A.data[i + 1, j + 1] = v)

struct _OneBasedAliasScratch{E} <: AbstractMatrix{E}
    data::Matrix{E}
end
Base.size(A::_OneBasedAliasScratch) = size(A.data)
Base.getindex(A::_OneBasedAliasScratch, i::Int, j::Int) = A.data[i, j]
Base.setindex!(A::_OneBasedAliasScratch, v, i::Int, j::Int) = (A.data[i, j] = v)

@testset "Sum-factorized weak_form and TensorBSplineSlab" begin
    @testset "8-arg sum-factorized kernels against direct 4-nested oracle, $T" for T in (
        Float64, Float32, BigFloat)
        h = T(0.37)
        for (deg, xb, D) in (((2, 3), Dirichlet(), 1), ((3, 4), Free(), 2),
            ((2, 3), Periodic(), 3))
            a = TensorBSplineAnsatz(degree = deg, ncells = (2, 6),
                xspan = (T(0.1), T(1.3)), x_boundary = xb)
            tab = M.SlabTabulation(quadrature(a))
            t_ax, x_ax = tab.time, tab.space
            qt, qx = M.nquadrature(t_ax), M.nquadrature(x_ax)
            nt, nx = t_ax.nbasis, x_ax.nbasis
            rng = Xoshiro(701 + D)
            coeffs = T[2 * rand(rng) - 1 for _ in 1:nt, _ in 1:nx, _ in 1:D]
            du = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
            dv = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
            dw = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]

            # Independent direct 4-nested references
            u_ref = zeros(T, qt, qx, D)
            v_ref = zeros(T, qt, qx, D)
            w_ref = zeros(T, qt, qx, D)
            for d in 1:D, q in 1:qt, r in 1:qx
                val, vel, grad = zero(T), zero(T), zero(T)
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
            res_ref = zeros(T, nt, nx, D)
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

            # Dirty outputs and dirty scratch are completely overwritten
            sf_val = fill(T(NaN), qt, nx)
            sf_slp = fill(T(Inf), qt, nx)
            u_out = fill(T(NaN), qt, qx, D)
            v_out = fill(T(Inf), qt, qx, D)
            w_out = fill(-T(Inf), qt, qx, D)
            M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, sf_val, sf_slp)
            @test eltype(u_out) === T && eltype(v_out) === T && eltype(w_out) === T
            # Sum-factorization reorders the same degree-(3,4) products; 32 eps covers the
            # multi-term rounding bound across both precisions and BigFloat.
            tol = 32 * eps(T)
            @test maximum(abs, u_out .- u_ref) ≤ tol * max(one(T), maximum(abs, u_ref))
            @test maximum(abs, v_out .- v_ref) ≤ tol * max(one(T), maximum(abs, v_ref))
            @test maximum(abs, w_out .- w_ref) ≤ tol * max(one(T), maximum(abs, w_ref))

            fill!(sf_val, T(NaN))
            fill!(sf_slp, -T(Inf))
            res_out = fill(T(42), nt, nx, D)
            M.interior_weak_form!(res_out, du, dv, dw, tab, h, sf_val, sf_slp)
            @test eltype(res_out) === T
            @test maximum(abs, res_out .- res_ref) ≤
                  tol * max(one(T), maximum(abs, res_ref))

            # 6-arg methods delegate to the 8-arg sum-factorized kernels and match identically
            u6, v6, w6 = similar(u_out), similar(v_out), similar(w_out)
            res6 = similar(res_out)
            M.slab_values!(u6, v6, w6, coeffs, tab, h)
            M.interior_weak_form!(res6, du, dv, dw, tab, h)
            @test u6 == u_out && v6 == v_out && w6 == w_out
            @test res6 == res_out

            # Wrong-sized scratch buffers throw DimensionMismatch with descriptive messages
            bad_sf = zeros(T, qt + 1, nx)
            @test_throws r"^DimensionMismatch: sf_val has size" M.slab_values!(
                u_out, v_out, w_out, coeffs, tab, h, bad_sf, sf_slp)
            @test_throws r"^DimensionMismatch: sf_slp has size" M.slab_values!(
                u_out, v_out, w_out, coeffs, tab, h, sf_val, bad_sf)
            @test_throws r"^DimensionMismatch: sf_val has size" M.interior_weak_form!(
                res_out, du, dv, dw, tab, h, bad_sf, sf_slp)
            @test_throws r"^DimensionMismatch: sf_slp has size" M.interior_weak_form!(
                res_out, du, dv, dw, tab, h, sf_val, bad_sf)

            # Aliased scratch buffers (identical or overlapping views) are refused before
            # writing outputs; disjoint views of one buffer are accepted.
            u_saved = copy(u_out)
            res_saved = copy(res_out)
            @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
                u_out, v_out, w_out, coeffs, tab, h, sf_val, sf_val)
            @test u_out == u_saved
            @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
                res_out, du, dv, dw, tab, h, sf_val, sf_val)
            @test res_out == res_saved
            sf_big = zeros(T, qt, 2 * nx)
            @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
                u_out, v_out, w_out, coeffs, tab, h,
                view(sf_big, :, 1:nx), view(sf_big, :, 2:(nx + 1)))
            @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
                res_out, du, dv, dw, tab, h,
                view(sf_big, :, 1:nx), view(sf_big, :, 2:(nx + 1)))
            u_dv, v_dv, w_dv = similar(u_out), similar(v_out), similar(w_out)
            res_dv = similar(res_out)
            M.slab_values!(u_dv, v_dv, w_dv, coeffs, tab, h,
                view(sf_big, :, 1:nx), view(sf_big, :, (nx + 1):(2 * nx)))
            M.interior_weak_form!(res_dv, du, dv, dw, tab, h,
                view(sf_big, :, 1:nx), view(sf_big, :, (nx + 1):(2 * nx)))
            @test u_dv == u_out && v_dv == v_out && w_dv == w_out
            @test res_dv == res_out
        end

        # Non-1-based scratch matrices are refused by require_one_based_indexing
        a_ob = TensorBSplineAnsatz(degree = 2, ncells = (1, 3),
            xspan = (zero(T), one(T)), x_boundary = Dirichlet())
        tab_ob = M.SlabTabulation(quadrature(a_ob))
        qt_ob, qx_ob = M.nquadrature(tab_ob.time), M.nquadrature(tab_ob.space)
        nt_ob, nx_ob = tab_ob.time.nbasis, tab_ob.space.nbasis
        c_ob = zeros(T, nt_ob, nx_ob, 1)
        u_ob = zeros(T, qt_ob, qx_ob, 1)
        v_ob = zeros(T, qt_ob, qx_ob, 1)
        w_ob = zeros(T, qt_ob, qx_ob, 1)
        r_ob = zeros(T, nt_ob, nx_ob, 1)
        sf_good = zeros(T, qt_ob, nx_ob)
        sf_zb = _ZeroBasedScratch(zeros(T, qt_ob, nx_ob))
        @test_throws r"^ArgumentError: offset arrays are not supported" M.slab_values!(
            u_ob, v_ob, w_ob, c_ob, tab_ob, h, sf_zb, sf_good)
        @test_throws r"^ArgumentError: offset arrays are not supported" M.slab_values!(
            u_ob, v_ob, w_ob, c_ob, tab_ob, h, sf_good, sf_zb)
        @test_throws r"^ArgumentError: offset arrays are not supported" M.interior_weak_form!(
            r_ob, u_ob, v_ob, w_ob, tab_ob, h, sf_zb, sf_good)
        @test_throws r"^ArgumentError: offset arrays are not supported" M.interior_weak_form!(
            r_ob, u_ob, v_ob, w_ob, tab_ob, h, sf_good, sf_zb)
    end

    @testset "_matrices_alias covers reshapes, wrappers, interleaved, negative-stride, empty, and root fallback, $T" for T in (
        Float64, Float32, BigFloat)
        h = T(0.1)
        a = TensorBSplineAnsatz(degree = 1, ncells = (1, 1),
            xspan = (zero(T), one(T)), x_boundary = Free())
        tab = M.SlabTabulation(quadrature(a))
        qt, qx = M.nquadrature(tab.time), M.nquadrature(tab.space)
        nt, nx = tab.time.nbasis, tab.space.nbasis
        @assert qt == nx == 2

        rng = Xoshiro(719)
        coeffs = T[2 * rand(rng) - 1 for _ in 1:nt, _ in 1:nx, _ in 1:1]
        du = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        dv = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        dw = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        u_ref, v_ref, w_ref = zeros(T, qt, qx, 1), zeros(T, qt, qx, 1), zeros(T, qt, qx, 1)
        r_ref = zeros(T, nt, nx, 1)
        M.slab_values!(u_ref, v_ref, w_ref, coeffs, tab, h)
        M.interior_weak_form!(r_ref, du, dv, dw, tab, h)
        u_out, v_out, w_out = similar(u_ref), similar(v_ref), similar(w_ref)
        r_out = similar(r_ref)

        # 1. Identity check on a non-pointer 1-based custom AbstractMatrix wrapper
        custom_a = _OneBasedAliasScratch(zeros(T, qt, nx))
        custom_b = _OneBasedAliasScratch(zeros(T, qt, nx))
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, custom_a, custom_a)
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, custom_a, custom_a)
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, custom_a, custom_b)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, custom_a, custom_b)
        @test r_out == r_ref

        # 2. Empty matrices never alias (same backing or disjoint 0x0)
        mat_buf = zeros(T, qt, 2 * nx)
        @test !M._matrices_alias(view(mat_buf, 1:0, 1:2),
            view(reshape(vec(mat_buf), length(mat_buf), 1), 1:0, 1:1))
        @test !M._matrices_alias(zeros(T, 0, 0), zeros(T, 0, 0))
        e_same = view(mat_buf, 1:0, 1:2)
        @test !M._matrices_alias(e_same, e_same)

        # 3. Reshaped vectors, overlapping/disjoint reshaped views, and transpose/adjoint/PermutedDimsArray
        vec_buf = zeros(T, qt * nx)
        r1 = reshape(vec_buf, qt, nx)
        r2 = reshape(vec_buf, qt, nx)
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, r1, r2)
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, r1, r2)

        big_vec = zeros(T, 2 * qt * nx)
        rv1 = reshape(view(big_vec, 1:(qt * nx)), qt, nx)
        rv2 = reshape(view(big_vec, 2:(qt * nx + 1)), qt, nx)
        rv_disj = reshape(view(big_vec, (qt * nx + 1):(2 * qt * nx)), qt, nx)
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, rv1, rv2)
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, rv1, rv2)
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, rv1, rv_disj)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, rv1, rv_disj)
        @test r_out == r_ref

        v1 = view(mat_buf, :, 1:nx)
        for wrap in (transpose, adjoint, v -> PermutedDimsArray(v, (2, 1)))
            v_alias = wrap(view(mat_buf, :, 1:nx))
            v_disj = wrap(view(mat_buf, :, (nx + 1):(2 * nx)))
            @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
                u_out, v_out, w_out, coeffs, tab, h, v1, v_alias)
            @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
                r_out, du, dv, dw, tab, h, v1, v_alias)
            M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, v1, v_disj)
            @test u_out == u_ref && v_out == v_ref && w_out == w_ref
            M.interior_weak_form!(r_out, du, dv, dw, tab, h, v1, v_disj)
            @test r_out == r_ref
        end

        # 4. Interleaved strided views on same parent and distinct-parent reshaped views
        big_sf = zeros(T, 2 * qt, 2 * nx)
        iv1 = @view big_sf[1:2:end, 1:2:end]
        iv2 = @view big_sf[2:2:end, 1:2:end]
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, iv1, iv2)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, iv1, iv2)
        @test r_out == r_ref

        iv_vec = zeros(T, 2 * qt * nx)
        dp1 = view(reshape(iv_vec, 2 * qt, nx), 1:2:(2 * qt), 1:nx)
        dp2 = view(reshape(iv_vec, 2 * qt, nx), 2:2:(2 * qt), 1:nx)
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, dp1, dp2)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, dp1, dp2)
        @test r_out == r_ref
        @test !M._matrices_alias(view(reshape(iv_vec, qt, 2 * nx), 1:2:qt, 1:nx),
            view(reshape(iv_vec, qt, 2 * nx), 2:2:qt, 1:nx))
        if T !== BigFloat && Base.JLOptions().check_bounds != 1
            # skipped where a run forces --check-bounds=yes
            @test _core_allocations(
                M.slab_values!, u_out, v_out, w_out, coeffs, tab, h, iv1, iv2) == 0
            @test _core_allocations(
                M.interior_weak_form!, r_out, du, dv, dw, tab, h, iv1, iv2) == 0
            @test _core_allocations(
                M.slab_values!, u_out, v_out, w_out, coeffs, tab, h, dp1, dp2) == 0
            @test _core_allocations(
                M.interior_weak_form!, r_out, du, dv, dw, tab, h, dp1, dp2) == 0
        end

        # 5. Negative-stride views (disjoint and overlapping, including across different parent shapes)
        neg1 = view(reshape(big_vec, qt, 2 * nx), qt:-1:1, 1:nx)
        neg_disj = view(reshape(big_vec, qt, 2 * nx), qt:-1:1, (nx + 1):(2 * nx))
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, neg1, neg_disj)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, neg1, neg_disj)
        @test r_out == r_ref
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, neg_disj, rv1)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, neg_disj, rv1)
        @test r_out == r_ref
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, neg1, rv1)
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, neg1, rv1)
        # Single reversed column overlaps element 1 strictly below pointer(neg_col)
        neg_col = view(reshape(big_vec, qt, 2 * nx), qt:-1:1, 1:1)
        first_elem = reshape(view(big_vec, 1:1), 1, 1)
        @test M._matrices_alias(neg_col, first_elem)

        # 6. Root fallback for non-strided SubArrays and custom array wrappers
        mat_small = zeros(T, qt, nx)
        ns_view = view(mat_small, collect(1:qt), 1:nx)
        rs_same = reshape(vec(mat_small), qt, nx)
        indep = zeros(T, qt, nx)
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, ns_view, rs_same)
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, ns_view, rs_same)
        M.slab_values!(u_out, v_out, w_out, coeffs, tab, h, ns_view, indep)
        @test u_out == u_ref && v_out == v_ref && w_out == w_ref
        M.interior_weak_form!(r_out, du, dv, dw, tab, h, ns_view, indep)
        @test r_out == r_ref
        @test_throws r"^ArgumentError: slab_values!: sf_val and sf_slp must not alias$" M.slab_values!(
            u_out, v_out, w_out, coeffs, tab, h, custom_a, view(custom_a, collect(1:qt), 1:nx))
        @test_throws r"^ArgumentError: interior_weak_form!: sf_val and sf_slp must not alias$" M.interior_weak_form!(
            r_out, du, dv, dw, tab, h, custom_a, view(custom_a, collect(1:qt), 1:nx))
    end

    @testset "mixed-precision ST = BigFloat on Float64 tabulation preserves ST precision" begin
        a_f = TensorBSplineAnsatz(degree = (2, 3), ncells = (2, 4),
            xspan = (0.1, 1.3), x_boundary = Dirichlet())
        tab_f = M.SlabTabulation(quadrature(a_f))
        t_ax, x_ax = tab_f.time, tab_f.space
        qt, qx = M.nquadrature(t_ax), M.nquadrature(x_ax)
        nt, nx = t_ax.nbasis, x_ax.nbasis
        rng = Xoshiro(713)
        du_b = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        dv_b = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        dw_b = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:1]
        h_b = big"0.37"
        res_got = zeros(BigFloat, nt, nx, 1)
        M.interior_weak_form!(res_got, du_b, dv_b, dw_b, tab_f, h_b,
            zeros(BigFloat, qt, nx), zeros(BigFloat, qt, nx))
        res_ref = zeros(BigFloat, nt, nx, 1)
        for q in 1:qt, r in 1:qx

            ω = BigFloat(t_ax.weight[q]) * BigFloat(x_ax.weight[r])
            zu = h_b * ω * du_b[q, r, 1]
            zv = ω * dv_b[q, r, 1]
            zw = h_b * ω * dw_b[q, r, 1]
            for k in axes(t_ax.index, 2)
                ik = t_ax.index[q, k]
                ik == 0 && continue
                for l in axes(x_ax.index, 2)
                    jl = x_ax.index[r, l]
                    jl == 0 && continue
                    res_ref[ik, jl, 1] += zu * BigFloat(t_ax.value[q, k]) *
                                          BigFloat(x_ax.value[r, l]) +
                                          zv * BigFloat(t_ax.slope[q, k]) *
                                          BigFloat(x_ax.value[r, l]) +
                                          zw * BigFloat(t_ax.value[q, k]) *
                                          BigFloat(x_ax.slope[r, l])
                end
            end
        end
        @test eltype(res_got) === BigFloat
        @test maximum(abs, res_got .- res_ref) ≤
              32 * eps(BigFloat) * max(one(BigFloat), maximum(abs, res_ref))
    end

    @testset "Dual, RunningError, hostile inputs, and zero-alloc TensorBSplineSlab, $T" for T in (
        Float64, Float32)
        h = T(0.37)
        a = TensorBSplineAnsatz(degree = (2, 3), ncells = (2, 6),
            xspan = (zero(T), one(T)), x_boundary = Dirichlet())
        tab = M.SlabTabulation(quadrature(a))
        qt, qx = M.nquadrature(tab.time), M.nquadrature(tab.space)
        nt, nx = tab.time.nbasis, tab.space.nbasis

        # ForwardDiff.Dual on zero primal preserves nonzero tangents
        DT = ForwardDiff.Dual{Nothing, T, 1}
        c_dual = fill(ForwardDiff.Dual{Nothing}(zero(T), one(T)), nt, nx, 1)
        u_d = zeros(DT, qt, qx, 1)
        v_d = zeros(DT, qt, qx, 1)
        w_d = zeros(DT, qt, qx, 1)
        sf_vd = zeros(DT, qt, nx)
        sf_sd = zeros(DT, qt, nx)
        M.slab_values!(u_d, v_d, w_d, c_dual, tab, h, sf_vd, sf_sd)
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), u_d)
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), v_d)
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), w_d)
        res_d = zeros(DT, nt, nx, 1)
        M.interior_weak_form!(res_d, u_d, v_d, w_d, tab, h, sf_vd, sf_sd)
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), res_d)

        # RunningError{T}: value agrees with primal and bounds are positive
        RE = M.RunningError{T}
        rng = Xoshiro(709)
        c_p = T[2 * rand(rng) - 1 for _ in 1:nt, _ in 1:nx, _ in 1:1]
        u_p, v_p, w_p = zeros(T, qt, qx, 1), zeros(T, qt, qx, 1), zeros(T, qt, qx, 1)
        M.slab_values!(u_p, v_p, w_p, c_p, tab, h)
        u_r, v_r, w_r = zeros(RE, qt, qx, 1), zeros(RE, qt, qx, 1), zeros(RE, qt, qx, 1)
        M.slab_values!(
            u_r, v_r, w_r, RE.(c_p), tab, h, zeros(RE, qt, nx), zeros(RE, qt, nx))
        @test isapprox(getfield.(u_r, :value), u_p; rtol = 8 * eps(T))
        @test isapprox(getfield.(v_r, :value), v_p; rtol = 8 * eps(T))
        @test isapprox(getfield.(w_r, :value), w_p; rtol = 8 * eps(T))
        @test all(e -> e.bound ≥ zero(T), u_r) && any(e -> e.bound > zero(T), v_r)

        # Hostile scalar magnitudes and non-finite propagation
        sf_v = zeros(T, qt, nx)
        sf_s = zeros(T, qt, nx)
        for val in (zero(T), -zero(T), nextfloat(zero(T)), floatmin(T), eps(T), one(T),
            T(3e8), T(3e-8))
            c_h = fill(val, nt, nx, 1)
            M.slab_values!(u_p, v_p, w_p, c_h, tab, h, sf_v, sf_s)
            @test all(isfinite, u_p) && all(isfinite, v_p) && all(isfinite, w_p)
        end
        for bad in (T(NaN), T(Inf), -T(Inf))
            c_h = copy(c_p)
            c_h[1, 1, 1] = bad
            M.slab_values!(u_p, v_p, w_p, c_h, tab, h, sf_v, sf_s)
            @test any(!isfinite, u_p)
        end

        # Scratch fields on TensorBSplineSlab and 0 B warm residual! for D = 1, 2, 3
        p3_ics(x, p) = (
            u = hcat(sin.(T(2π) .* x), cos.(T(2π) .* x), sin.(T(4π) .* x)),
            v = zeros(T, length(x), 3),
            w = hcat(T(2π) .* cos.(T(2π) .* x), -T(2π) .* sin.(T(2π) .* x),
                T(4π) .* cos.(T(4π) .* x)))
        p3_bcs(t, p) = (
            left = (u = zeros(T, 3), v = zeros(T, 3), w = zeros(T, 3)),
            right = (u = zeros(T, 3), v = zeros(T, 3), w = zeros(T, 3)))
        prob3 = LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
            D = 3, ics_function = p3_ics, bcs_function = p3_bcs,
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.1), params = (c = T(0.5),))
        for (prob, xb) in (
            (
            Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xstep = T(0.1)),
            Dirichlet()),
            (
            VectorWave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xstep = T(0.1)),
            Dirichlet()),
            (prob3, Periodic()))
            a_d = TensorBSplineAnsatz(degree = (2, 3), ncells = (2, 6),
                xspan = xspan(prob), x_boundary = xb)
            int_d = GeometricIntegrator(prob, SpaceTimeGalerkin(a_d, CoefficientRestriction()))
            c_d = cache(int_d)
            @test c_d.ansatz.sf_val isa Matrix{T}
            @test c_d.ansatz.sf_slp isa Matrix{T}
            @test size(c_d.ansatz.sf_val) == (
                M.nquadrature(c_d.ansatz.tabulation.time), M.nspace_functions(a_d))
            @test size(c_d.ansatz.sf_slp) == size(c_d.ansatz.sf_val)
            solstep = solutionstep(int_d, GeometricSolution(prob)[0])
            M.slab_bottom!(c_d, c_d.coupling, prob, a_d, solstep)
            x_d = copy(nlsolution(c_d))
            b_d = similar(x_d)
            @test (@inferred M.residual!(b_d, x_d, nothing, parameters(prob), int_d)) ===
                  nothing
            if Base.JLOptions().check_bounds != 1
                # skipped where a run forces --check-bounds=yes
                @test _core_allocations(collect, x_d) > 0
                @test _core_allocations(
                    M.residual!, b_d, x_d, nothing, parameters(prob), int_d) == 0
            end
        end
    end
end
