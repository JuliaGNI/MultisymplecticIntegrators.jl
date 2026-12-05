using GeometricBase
using GeometricIntegratorsBase
using MultisymplecticIntegrators
using SimpleSplines
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, solver
import GeometricEquations
import GeometricSolvers
import SimpleSolvers
import SimpleSolvers: config

include("../helpers/testsetup.jl")
include("../helpers/fem_stencil.jl")
include("../helpers/reference_values.jl")

const M = MultisymplecticIntegrators

struct DummyNonlinearAnsatz{T} <: SpaceTimeAnsatz
    xspan::Tuple{T, T}
end
Base.eltype(::DummyNonlinearAnsatz{T}) where {T} = T
M.xspan(a::DummyNonlinearAnsatz) = a.xspan

function wave_run(::Type{T}; degree = 2, ncells = (2, 20), n = 3, timestep = T(0.05),
        xstep = T(0.05), timespan = (zero(T), T(0.25)), guess = Continuation()) where {T}
    problem = Wave.problem(T = T, timespan = timespan, timestep = timestep, xstep = xstep)
    ansatz = TensorBSplineAnsatz(degree = degree, ncells = ncells,
        xspan = (zero(T), one(T)), n = n)
    method = SpaceTimeGalerkin(ansatz, CoefficientRestriction(); initial_guess = guess)
    result = integrate(problem, method)
    # the spline family must converge at every step, under its integrator's own tolerances
    @test all(result.stats.converged)
    return problem, method, result
end

@testset "Tensor B-spline ansatz" begin
    @testset "A2a the degree and the boundary condition" for T in (Float64, Float32)
        dirichlet = TensorBSplineAnsatz(
            degree = 2, ncells = (3, 4), xspan = (zero(T), one(T)),
            x_boundary = Dirichlet())
        free = TensorBSplineAnsatz(degree = 2, ncells = (3, 4), xspan = (zero(T), one(T)),
            x_boundary = Free())
        @test degree(basis(dirichlet)) == (2, 2)
        @test degree(basis(free)) == (2, 2)
        @test nbasis(basis(dirichlet)) == 20
        @test nbasis(basis(free)) == 30
        # the condition is part of the ansatz's concrete type, not a field of an abstract type
        @test isconcretetype(fieldtype(typeof(dirichlet), :x_boundary))
        @test fieldtype(typeof(free), :x_boundary) === typeof(Free())
        xb = dirichlet |> basis |> bases |> last
        for j in 1:nbasis(xb)
            @test abs(evaluate(xb, j, zero(T))) ≤ tolerance(T)
            @test abs(evaluate(xb, j, one(T))) ≤ tolerance(T)
        end
        # the interpolant of a degree-two polynomial is reproduced at the quadrature nodes
        # a polynomial of the basis' degree that vanishes at both ends of xspan
        q = quadrature(dirichlet)
        polynomial(t, x) = t^2 * x * (one(T) - x)
        û = SimpleSplines.l2_projection(q, p -> polynomial(p[1], p[2]))
        for (t, x) in Iterators.product(SimpleSplines.quadrature_nodes(q)...)
            @test abs(evaluate(basis(dirichlet), û, (t, x)) - polynomial(t, x)) ≤
                  16 * eps(T)
        end
        qf = quadrature(free)
        ûf = SimpleSplines.l2_projection(qf, p -> p[1]^2 * p[2]^2)
        for (t, x) in Iterators.product(SimpleSplines.quadrature_nodes(qf)...)
            @test abs(evaluate(basis(free), ûf, (t, x)) - t^2 * x^2) ≤ 16 * eps(T)
        end
    end

    @testset "A2c the refusals of the degree" for T in (Float64, Float32)
        @test_throws ArgumentError("degree must be ≥ 1 in the time direction, got (0, 2)") TensorBSplineAnsatz(
            degree = (0, 2), ncells = (2, 4), xspan = (zero(T), one(T)))
        @test_throws ArgumentError("degree must be ≥ 1 in the space direction, got (2, 0)") TensorBSplineAnsatz(
            degree = (2, 0), ncells = (2, 4), xspan = (zero(T), one(T)))
    end

    @testset "A1a the FEM equivalence at degree 1" for T in (Float64, Float32)
        problem, _, result = wave_run(T; degree = 1, ncells = (1, 20), n = 2)
        grid, stencil = fem_stencil(problem; steps = 5)
        @test collect(grid) == collect(xgrid(problem))
        for n in 1:5
            scale = T(100) * eps(T) * maximum(abs, stencil[n, :])
            @test maximum(abs.(result.solution.u[n] .- stencil[n, :])) ≤ scale
        end
    end

    @testset "A1b the space-time spline equivalence" for T in (Float64, Float32)
        _, _, result = wave_run(T; n = 5)
        reference = WAVE_SPACETIME_SPLINE_WAVE.u
        @test datatype(result.solution) === T
        for n in 1:5
            @test maximum(abs.(result.solution.u[n] .- reference[n, :])) ≤
                  T(4500) * eps(T) * maximum(abs, reference[n, :])
        end
    end

    @testset "A1c the full-restriction reference" for T in (Float64, Float32)
        _, _, result = wave_run(T; n = 3)
        reference = WAVE_GALERKIN_FULL_RESTRICTION_BSPLINE.u
        for n in 1:5
            @test maximum(abs.(result.solution.u[n] .- reference[n, :])) ≤
                  T(100) * newton_tolerance(T, SOLVER_OPTIONS)
        end
    end

    @testset "A1d the CFL-1 exactness" for T in (Float64, Float32)
        # A zero initial velocity removes the load startup, whose O(h²) velocity defect is the
        # whole error at CFL 1: the bilinear element is d'Alembert's shift there, so this run is
        # exact to roundoff.
        rest = merge(Wave.default_parameters(), (B1 = zero(T),))
        ansatz = TensorBSplineAnsatz(degree = 1, ncells = (1, 40),
            xspan = (zero(T), one(T)), n = 2)
        for t in (T(0.25), T(5))
            problem = Wave.problem(T = T, params = rest, timespan = (zero(T), t),
                timestep = T(0.05), xstep = T(0.025))
            @test abs(problem.params.c * problem.timestep / problem.xstep - one(T)) ≤
                  tolerance(T)
            result = integrate(problem, SpaceTimeGalerkin(ansatz, CoefficientRestriction()))
            @test all(result.stats.converged)
            grid = collect(xgrid(problem))
            exact = [Wave.solution_u(t, x, rest) for x in grid]
            @test maximum(abs.(result.solution.u[end] .- exact)) ≤ T(45_000) * eps(T)
        end
        # at the default parameters the same setting is the FEM stencil of the same settings
        problem, _, result = wave_run(T; degree = 1, ncells = (1, 40), n = 2,
            xstep = T(0.025))
        grid, stencil = fem_stencil(problem; steps = 5)
        @test collect(grid) == collect(xgrid(problem))
        for n in 1:5
            @test maximum(abs.(result.solution.u[n] .- stencil[n, :])) ≤
                  T(100) * eps(T) * maximum(abs, stencil[n, :])
        end
    end

    @testset "A1e the observed order" begin
        T = Float64
        # The entry's own cells: `t_knot_interval = 0.5` on `timespan = (0, 1)` is two time cells,
        # and its `x_knot_interval = h` refines the space direction alone.
        function errors(; degree)
            e = T[]
            for h in (T(0.1), T(0.05), T(0.025))
                problem, _, result = wave_run(T; degree = degree,
                    ncells = (2, round(Int, 1 / h)), n = degree + 1, timestep = h,
                    xstep = T(0.025), timespan = (zero(T), one(T)))
                grid = collect(xgrid(problem))
                push!(e, maximum(abs.(result.solution.u[end] .-
                                      [Wave.solution_u(one(T), x) for x in grid])))
            end
            return e
        end
        orders(e) = [log(e[i] / e[i + 1]) / log(2) for i in 1:2]
        reference = WAVE_FULL_RESTRICTION_ORDER.observed_order
        observed = orders(errors(degree = 2))
        for i in 1:2
            @test abs(observed[i] - reference[i]) ≤ 0.1
        end
        # degree 1 on the same three space resolutions, where the clause asks for at least 1.9
        for order in orders(errors(degree = 1))
            @test order ≥ T(1.9)
        end
    end

    @testset "A1f the discrete energy of 200 steps" for T in (Float64, Float32)
        problem, _, result = wave_run(T; degree = 1, ncells = (1, 20), n = 2,
            timestep = T(0.05), xstep = T(0.05), timespan = (zero(T), T(10)))
        M, K = fem_matrices(problem)
        h, c = convert(T, problem.timestep), convert(T, problem.params.c)
        function energy(a, b)
            δ = b .- a
            return sum(δ .* (M * δ)) / (2 * h^2) +
                   c^2 / 12 * (sum(b .* (K * b)) + sum(a .* (K * a)) +
                    4 * sum(b .* (K * a)))
        end
        u = [collect(step) for step in result.solution.u]
        @test length(u) == 201
        energies = [energy(u[n], u[n + 1]) for n in 0:199]
        @test eltype(energies) === T
        @test maximum(abs.(energies .- energies[1])) / abs(energies[1]) <
              T(450_000) * eps(T)
    end

    @testset "A1g the residual allocates nothing and infers" for T in (Float64, Float32)
        problem, method, _ = wave_run(T; ncells = (1, 20), n = 3)
        int = GeometricIntegrator(problem, method)
        c = cache(int)
        b = similar(c.x)
        x = copy(c.x)
        p = parameters(problem)
        residual(y) = M.residual!(b, y, nothing, p, int)
        allocations(f::F, a::A) where {F, A} = (f(a); @allocated f(a))
        # the helper sees an allocation, so a zero below is the residual's and not the helper's
        @test allocations(collect, x) > 0
        # the clause's domain is `--check-bounds=auto`; `Pkg.test()` runs the floor under
        # `--check-bounds=yes`, so the count is asserted under the clause's flag only
        if Base.JLOptions().check_bounds != 1
            @test allocations(residual, x) == 0
        end
        @test @inferred(cache(int, T)) === c
        # the step counter is a field of the cache, not a box that its readers dereference
        @test fieldtype(typeof(c), :steps) === Int
    end

    @testset "A1h SineGordon on the slab core" for T in (Float64, Float32)
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
            xspan = (zero(T), one(T)), n = 3, x_boundary = Free())
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.15)),
            timestep = T(0.05), xstep = T(0.05))
        int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, CoefficientRestriction()))
        result = integrate(int)
        c = cache(int)
        @test length(c.iterations) == 3
        @test all(≥(1), c.iterations)
        @test all(result.stats.converged)
        @test result.stats.residuals == c.residuals
        @test datatype(result.solution) === T
        assert_no_upcast(result.solution.u, T)
        grid = collect(xgrid(problem))
        for n in 1:3
            exact = [SineGordon.solution_u(n * T(0.05), x, problem.params) for x in grid]
            @test maximum(abs.(result.solution.u[n][3:(end - 2)] .-
                               exact[3:(end - 2)])) ≤ T(0.01)
            # the free boundary's error travels inward from both ends at 1/√c, so by the last
            # step it has not reached x ∈ [0.3, 0.7]: over the indices 7:end-6 the solution
            # must meet the tighter bound
            @test maximum(abs.(result.solution.u[n][7:(end - 6)] .-
                               exact[7:(end - 6)])) ≤ T(1e-3)
        end
    end

    @testset "A6a the two precisions and the element type" for T in (Float64, Float32)
        problem, method, result = wave_run(T)
        @test datatype(result.solution) === T
        assert_no_upcast(result.solution.u, T)
        for trace in result.traces, entry in values(trace)

            assert_no_upcast(entry, T)
        end
        c = cache(GeometricIntegrator(problem, method))
        assert_no_upcast(c.ansatz.coeffs, T)
        assert_no_upcast(c.coupling.bottom, T)
        @test all(result.stats.converged)
        # the run meets the exact solution on the output grid to a discretisation bound, which is
        # the same number in both precisions and not an `eps` multiple
        grid = collect(xgrid(problem))
        exact = [Wave.solution_u(T(0.25), x) for x in grid]
        @test maximum(abs.(result.solution.u[end] .- exact)) ≤ T(2.0e-3)
    end

    @testset "R2 single density_derivatives! and zero-allocation VectorWave residual!" begin
        @test length(methods(M.density_derivatives!)) == 1
        params = VectorWave.default_parameters()
        vw_nl_density = VectorWave.vector_density(; params = params, β = 0.5)
        allocations(f::F, a::A) where {F, A} = (f(a); @allocated f(a))
        for T in (Float64, Float32)
            template = VectorWave.problem(
                T = T, params = params, timespan = (zero(T), T(0.05)),
                timestep = T(0.05), xstep = T(0.25))
            prob = LagrangianPDEProblem(vw_nl_density;
                D = 2, ics_function = template.ics_function,
                bcs_function = template.bcs_function,
                timespan = template.timespan, timestep = template.timestep,
                xspan = template.xspan, xstep = template.xstep, params = params)
            for (coupling, xb) in ((CoefficientRestriction(), Dirichlet()),
                (WeakInitialCondition(), Dirichlet()),
                (WeakInitialAndBoundaryConditions(), Free()))
                ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
                    xspan = (zero(T), one(T)), n = 3, x_boundary = xb)
                int = GeometricIntegrator(prob, SpaceTimeGalerkin(ansatz, coupling))
                c = cache(int)
                b = similar(c.x)
                x = copy(c.x)
                p = parameters(prob)
                res(y) = M.residual!(b, y, nothing, p, int)
                if Base.JLOptions().check_bounds != 1
                    @test allocations(collect, x) > 0
                    @test allocations(res, x) == 0
                end
            end
            # D = 3 unrolled branches in density_derivatives!, momentum_load! and flux_load!
            vw3_density = VectorWave.vector_density(; params = params, D = 3, β = 0.5)
            u3, v3, w3 = ones(T, 2, 2, 3), ones(T, 2, 2, 3), ones(T, 2, 2, 3)
            du3, dv3, dw3 = zeros(T, 2, 2, 3), zeros(T, 2, 2, 3), zeros(T, 2, 2, 3)
            u2, v2, w2 = ones(T, 4, 3), ones(T, 4, 3), ones(T, 4, 3)
            ml3, fl3 = zeros(T, 4, 3), zeros(T, 4, 3)
            dd3(a) = M.density_derivatives!(du3, dv3, dw3, vw3_density, a, v3, w3, params)
            ml_fn(a) = M.momentum_load!(ml3, vw3_density, a, v2, w2, params)
            fl_fn(a) = M.flux_load!(fl3, vw3_density, a, v2, w2, params)
            # the branches run on every check-bounds setting; at u = v = w = 1 each component
            # is the scalar density's derivative, and ∂L/∂uᵢ also carries −β|u|²uᵢ = −3β
            dd3(u3)
            ml_fn(u2)
            fl_fn(u2)
            scalar = vw3_density.density
            ∂u1 = T(M.derivative_u(scalar, one(T), one(T), one(T), params)) - T(3 * 0.5)
            ∂v1 = T(M.derivative_v(scalar, one(T), one(T), one(T), params))
            ∂w1 = T(M.derivative_w(scalar, one(T), one(T), one(T), params))
            @test all(x -> isapprox(x, ∂u1; rtol = 8 * eps(T)), du3)
            @test all(x -> isapprox(x, ∂v1; rtol = 8 * eps(T)), dv3)
            @test all(x -> isapprox(x, ∂w1; rtol = 8 * eps(T)), dw3)
            @test all(x -> isapprox(x, ∂v1; rtol = 8 * eps(T)), ml3)
            @test all(x -> isapprox(x, ∂w1; rtol = 8 * eps(T)), fl3)
            if Base.JLOptions().check_bounds != 1
                @test allocations(dd3, u3) == 0
                @test allocations(ml_fn, u2) == 0
                @test allocations(fl_fn, u2) == 0
            end
            # D > 3: a scalar density goes component by component, and agrees with the point
            # loop behind the function barrier, which every other density takes
            sd = Wave.density(; m = 1.0, β = 0.5)
            sp = sd.params
            u4 = T.(reshape(1:16, 2, 2, 4)) ./ 16
            v4, w4 = 2 .* u4, 3 .* u4
            a4 = [zeros(T, 2, 2, 4) for _ in 1:6]
            M.density_derivatives!(a4[1], a4[2], a4[3], sd, u4, v4, w4, sp)
            M._density_derivatives!(a4[4], a4[5], a4[6], sd, u4, v4, w4, sp, Val(4))
            for k in 1:3
                @test !iszero(a4[k])
                @test isapprox(a4[k], a4[k + 3]; rtol = 8 * eps(T))
            end
            u4m, v4m, w4m = u4[1, :, :], v4[1, :, :], w4[1, :, :]
            l4 = [zeros(T, 2, 4) for _ in 1:4]
            M.momentum_load!(l4[1], sd, u4m, v4m, w4m, sp)
            M._momentum_load!(l4[2], sd, u4m, v4m, w4m, sp, Val(4))
            M.flux_load!(l4[3], sd, u4m, v4m, w4m, sp)
            M._flux_load!(l4[4], sd, u4m, v4m, w4m, sp, Val(4))
            @test !iszero(l4[1]) && isapprox(l4[1], l4[2]; rtol = 8 * eps(T))
            @test !iszero(l4[3]) && isapprox(l4[3], l4[4]; rtol = 8 * eps(T))
            # D > 3 allocates nothing in the residual
            for D in (4, 5),
                (coupling, xb) in ((CoefficientRestriction(), Dirichlet()),
                    (WeakInitialAndBoundaryConditions(), Free()))

                prob = Wave.problem(T = T, D = D, timespan = (zero(T), T(0.05)),
                    timestep = T(0.05), xstep = T(0.25))
                ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
                    xspan = (zero(T), one(T)), n = 3, x_boundary = xb)
                int = GeometricIntegrator(prob, SpaceTimeGalerkin(ansatz, coupling))
                c = cache(int)
                b = similar(c.x)
                p = parameters(prob)
                res(y) = M.residual!(b, y, nothing, p, int)
                if Base.JLOptions().check_bounds != 1
                    @test allocations(res, copy(c.x)) == 0
                end
            end
        end
    end

    @testset "R2 linear_solver = true direct LU path and linearity guards" begin
        w_density = Wave.density()
        w_nl_density = Wave.density(; m = 0.0, β = 0.5)
        vw_density = VectorWave.vector_density(; β = 0.0)
        vw_nl_density = VectorWave.vector_density(; β = 0.5)
        sg_density = SineGordon.density()
        @test M.is_linear_density(w_density)
        @test M.is_linear_density(Wave.density(; m = 1.0, β = 0.0))
        @test !M.is_linear_density(w_nl_density)
        @test !M.is_linear_density(sg_density)
        @test M.is_linear_density(LinearTransport.density())
        @test M.is_linear_density(vw_density)
        @test !M.is_linear_density(vw_nl_density)
        @test !M.is_linear_density(nothing)

        for T in (Float64, Float32)
            t1 = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
                xstep = T(0.25))
            prob1 = LagrangianPDEProblem(w_density;
                D = 1, ics_function = t1.ics_function, bcs_function = t1.bcs_function,
                timespan = t1.timespan, timestep = t1.timestep,
                xspan = t1.xspan, xstep = t1.xstep, params = t1.params)
            t2 = VectorWave.problem(
                T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05), xstep = T(0.25))
            prob2 = LagrangianPDEProblem(vw_density;
                D = 2, ics_function = t2.ics_function, bcs_function = t2.bcs_function,
                timespan = t2.timespan, timestep = t2.timestep,
                xspan = t2.xspan, xstep = t2.xstep, params = t2.params)
            for (coupling, xb) in ((CoefficientRestriction(), Dirichlet()),
                (WeakInitialCondition(), Dirichlet()),
                (WeakInitialAndBoundaryConditions(), Free()))
                ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
                    xspan = (zero(T), one(T)), n = 3, x_boundary = xb)
                for pr in (prob1, prob2)
                    m_nl = SpaceTimeGalerkin(ansatz, coupling; linear_solver = false)
                    m_lin = SpaceTimeGalerkin(ansatz, coupling; linear_solver = true)
                    int_nl = GeometricIntegrator(pr, m_nl)
                    int_lin = GeometricIntegrator(pr, m_lin)
                    res_nl = integrate(int_nl)
                    res_lin = integrate(int_lin)
                    @test M.factorisations(int_lin) == 1
                    @test M.factorisations(cache(int_lin)) == 1
                    # the held solver factorises with LU in the working type
                    @test cache(int_lin).linear_solver.method isa
                          GeometricSolvers.LUFactorization{Nothing}
                    # one solve from zero and one step of iterative refinement
                    @test res_lin.stats.iterations == fill(2, 5)
                    @test all(res_lin.stats.converged)
                    # Without the refinement step the LU path differs from Newton by up to 169
                    # eps(T) in Float32 over the five slabs. With it, measured on Julia 1.13 by
                    # `scripts/linear_solver_accuracy.jl`, the same under `--check-bounds=auto`
                    # and `yes`: the two paths differ by at most 12.4 eps(T) in Float32 and 13.5
                    # eps(T) in Float64 over the five slabs, and against a Float64 run the LU path
                    # in Float32 stays within 5.3 eps(Float32), Newton within 8.0.
                    for n in 1:5
                        scale = max(one(T), maximum(abs, res_nl.solution.u[n]))
                        @test maximum(abs.(res_lin.solution.u[n] .- res_nl.solution.u[n])) ≤
                              T(100) * eps(T) * scale
                    end
                    # A second integrate call resets the cache and factorises once for the new run
                    res_lin_2 = integrate(int_lin)
                    @test M.factorisations(int_lin) == 1
                    @test res_lin_2.solution.u == res_lin.solution.u
                end
                res_nl_0 = integrate(
                    prob1, SpaceTimeGalerkin(ansatz, coupling; linear_solver = false))
                res_lin_0 = integrate(
                    prob1, SpaceTimeGalerkin(ansatz, coupling; linear_solver = true))
                for cval in (zero(T), T(1e4))
                    ig = FitTo(TargetFunction((t, x, p) -> cval))
                    @test SpaceTimeGalerkin(
                        ansatz, coupling, ig; linear_solver = true).linear_solver === true
                    @test SpaceTimeGalerkin(ansatz, coupling;
                        initial_guess = ig, linear_solver = true).linear_solver === true
                    res_lin_ig = integrate(
                        prob1, SpaceTimeGalerkin(ansatz, coupling, ig; linear_solver = true))
                    @test res_lin_ig.solution.u == res_lin_0.solution.u
                    for n in 1:5
                        scale = max(one(T), maximum(abs, res_nl_0.solution.u[n]))
                        @test maximum(
                            abs.(res_lin_ig.solution.u[n] .- res_nl_0.solution.u[n])) ≤
                              T(100) * eps(T) * scale
                    end
                end
            end
        end

        T = Float64
        t1 = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
            xstep = T(0.25))
        prob1 = LagrangianPDEProblem(w_density;
            D = 1, ics_function = t1.ics_function, bcs_function = t1.bcs_function,
            timespan = t1.timespan, timestep = t1.timestep,
            xspan = t1.xspan, xstep = t1.xstep, params = t1.params)
        t2 = VectorWave.problem(
            T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05), xstep = T(0.25))
        prob2 = LagrangianPDEProblem(vw_density;
            D = 2, ics_function = t2.ics_function, bcs_function = t2.bcs_function,
            timespan = t2.timespan, timestep = t2.timestep,
            xspan = t2.xspan, xstep = t2.xstep, params = t2.params)
        ansatz_d = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
            xspan = (zero(T), one(T)), n = 3, x_boundary = Dirichlet())

        # Non-convergence reporting in the linear solver path when tolerances are impossible
        m_lin_d = SpaceTimeGalerkin(ansatz_d, CoefficientRestriction(); linear_solver = true)
        @test_throws ErrorException integrate(prob1, m_lin_d;
            f_abstol = zero(T), f_reltol = zero(T), on_failure = :error)

        # Nonlinear problems and non-linear-in-coefficients ansatz are refused at construction
        ansatz_f = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
            xspan = (zero(T), one(T)), n = 3, x_boundary = Free())
        sg = LagrangianPDEProblem(sg_density;
            D = 1, ics_function = prob1.ics_function, bcs_function = prob1.bcs_function,
            timespan = prob1.timespan, timestep = prob1.timestep,
            xspan = prob1.xspan, xstep = prob1.xstep, params = prob1.params)
        @test_throws ArgumentError GeometricIntegrator(
            sg, SpaceTimeGalerkin(ansatz_f, CoefficientRestriction(); linear_solver = true))
        @test_throws ArgumentError GeometricIntegrator(
            sg, SpaceTimeGalerkin(ansatz_d, WeakInitialCondition(); linear_solver = true))
        @test_throws ArgumentError GeometricIntegrator(
            sg, SpaceTimeGalerkin(
                ansatz_f, WeakInitialAndBoundaryConditions(); linear_solver = true))
        nl_wave = LagrangianPDEProblem(w_nl_density;
            D = 1, ics_function = prob1.ics_function, bcs_function = prob1.bcs_function,
            timespan = prob1.timespan, timestep = prob1.timestep,
            xspan = prob1.xspan, xstep = prob1.xstep, params = prob1.params)
        @test_throws ArgumentError GeometricIntegrator(
            nl_wave, SpaceTimeGalerkin(ansatz_d, CoefficientRestriction(); linear_solver = true))
        vw_nl = LagrangianPDEProblem(vw_nl_density;
            D = 2, ics_function = prob2.ics_function, bcs_function = prob2.bcs_function,
            timespan = prob2.timespan, timestep = prob2.timestep,
            xspan = prob2.xspan, xstep = prob2.xstep, params = prob2.params)
        @test_throws ArgumentError GeometricIntegrator(
            vw_nl, SpaceTimeGalerkin(ansatz_d, CoefficientRestriction(); linear_solver = true))
        @test_throws ArgumentError M.check_method(
            prob1, SpaceTimeGalerkin(DummyNonlinearAnsatz(prob1.xspan),
                CoefficientRestriction(); linear_solver = true))

        # The Dirichlet Wave slab with its initial data scaled by `s`, over `steps` steps of `h`.
        function scaled_wave_slab(::Type{T}, s; degree = 2, ncells = (2, 4),
                steps = 1, h = T(0.05)) where {T}
            t = Wave.problem(T = T, timespan = (zero(T), steps * h), timestep = h,
                xstep = T(0.25))
            ics = (x, p) -> map(a -> a .* s, t.ics_function(x, p))
            prob = LagrangianPDEProblem(Wave.density();
                D = 1, ics_function = ics, bcs_function = t.bcs_function,
                timespan = t.timespan, timestep = t.timestep,
                xspan = t.xspan, xstep = t.xstep, params = t.params)
            ansatz = TensorBSplineAnsatz(degree = degree, ncells = ncells,
                xspan = (zero(T), one(T)), n = 3, x_boundary = Dirichlet())
            return prob,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction(); linear_solver = true)
        end

        # A non-finite datum gives a non-finite solve, which ends the run at its first step with
        # the NaN warning of `integrate`; the direct mode itself throws nothing.
        for T in (Float64, Float32), s in (T(NaN), T(Inf))

            prob, method = scaled_wave_slab(T, s)
            run = @test_logs (
                :warn, r"^The nonlinear solve did not converge at timestep n=1") (
                :warn, r"^The state holds a NaN at timestep n=1") integrate(prob, method)
            @test length(run.traces) == 1
            @test run.stats.iterations == [2]
            @test run.stats.converged == [false]
        end

        # The direct mode factorises in BigFloat, and solves a slab of one unknown.
        prob, method = scaled_wave_slab(BigFloat, one(BigFloat); steps = 2)
        run = integrate(prob, method)
        @test run.stats.iterations == [2, 2]
        @test run.stats.converged == [true, true]
        prob, method = scaled_wave_slab(
            Float64, 1.0; degree = 1, ncells = (1, 2), steps = 2)
        @test M.total_free_coefficients(method, prob) == 1
        run = integrate(prob, method)
        @test run.stats.iterations == [2, 2]
        @test run.stats.converged == [true, true]
    end

    # The direct mode of a SimpleSolvers method builds no nonlinear solver: the integrator holds
    # only the options that the method's solver would hold, and the step reads its tolerances there.
    @testset "R3 the direct mode builds no nonlinear solver, $T" for T in (Float64, Float32)
        prob = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05))
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
            xspan = (zero(T), one(T)), n = 3)
        m_lin = SpaceTimeGalerkin(ansatz; linear_solver = true)
        m_nl = SpaceTimeGalerkin(ansatz)
        n = M.total_free_coefficients(m_lin, prob)
        newton = SimpleSolvers.Newton()
        int_lin = GeometricIntegrator(prob, m_lin; solver = newton)
        int_nl = GeometricIntegrator(prob, m_nl; solver = newton)
        @test solver(int_lin) isa M.DirectLinearSolve
        @test solver(int_nl) isa SimpleSolvers.NonlinearSolver

        # the default tolerances are those of the ecosystem's Newton: `f_abstol = 8 eps(T)`, the
        # floor of the ecosystem's scaling, which the method's `solversize` of zero leaves, and
        # `f_reltol = √eps(T)`
        options = config(solver(int_lin))
        @test options isa SimpleSolvers.Options{T}
        @test options.f_abstol == 8 * eps(T)
        @test options.f_reltol == sqrt(eps(T))
        @test options.f_abstol == config(solver(int_nl)).f_abstol
        @test options.f_reltol == config(solver(int_nl)).f_reltol

        # the caller's tolerances reach the step, beside a Newton keyword that it drops
        loose = GeometricIntegrator(prob, m_lin; solver = newton, f_abstol = T(3e-3),
            f_reltol = T(2e-2), linear_solver_method = SimpleSolvers.LapackPivotedQR())
        @test config(solver(loose)).f_abstol == T(3e-3)
        @test config(solver(loose)).f_reltol == T(2e-2)
        run = integrate(loose)
        @test run.stats.converged == [true, true]
        # and decide convergence: at zero tolerances no step converges
        strict = @test_logs (
            :warn, r"^The nonlinear solve did not converge at timestep n=1") (
            :warn, r"^The nonlinear solve did not converge at timestep n=2") integrate(
            GeometricIntegrator(prob, m_lin; solver = newton, f_abstol = zero(T),
            f_reltol = zero(T)))
        @test strict.stats.converged == [false, false]
        @test all(>(0), strict.stats.residuals)

        # a keyword that the options do not know is refused
        @test_throws r"^MethodError: no method matching (SimpleSolvers\.)?Options\(.*\bnot_an_option::" GeometricIntegrator(
            prob, m_lin; solver = newton, not_an_option = 1)

        # Levenberg–Marquardt builds no solver of its own in the direct mode either
        int_lm = GeometricIntegrator(prob, m_lin; solver = LevenbergMarquardt())
        @test solver(int_lm) isa M.DirectLinearSolve
        @test config(solver(int_lm)).f_abstol == options.f_abstol
        @test integrate(int_lm).stats.converged == [true, true]
        # and refuses the projected variant on an ansatz that names no block, in both modes
        for m in (m_lin, m_nl)
            @test_throws r"^ArgumentError: variable_projection = true needs a method whose ansatz names the block it eliminates; SpaceTimeGalerkin names none$" GeometricIntegrator(
                prob, m; solver = LevenbergMarquardt(variable_projection = true))
        end

        # a construction keyword is accepted in the direct mode exactly where the method's solver
        # accepts it, and refused by `Options` in both modes elsewhere: Levenberg–Marquardt takes
        # none, Picard only `jacobian` and `DF!`
        keywords = (:linear_solver_method => SimpleSolvers.LapackPivotedQR(),
            :linesearch => SimpleSolvers.Backtracking(T),
            :jacobian => missing,
            :jacobian_prototype => zeros(T, n, n),
            :refactorize => 2,
            Symbol("DF!") => missing)
        for (s, accepted) in ((LevenbergMarquardt(), ()),
                (SimpleSolvers.Picard(), (:jacobian, Symbol("DF!")))),
            (k, v) in keywords, m in (m_lin, m_nl)
            if k in accepted
                @test GeometricIntegrator(prob, m; solver = s, (k => v,)...) isa
                      GeometricIntegrator
            else
                @test_throws Regex("^MethodError: no method matching (SimpleSolvers\\.)?Options\\(.*\\b$(k)::") GeometricIntegrator(
                    prob, m; solver = s, (k => v,)...)
            end
        end

        # the other Newton construction keywords are dropped as well
        dropped = GeometricIntegrator(prob, m_lin; solver = newton, refactorize = 2,
            jacobian_prototype = zeros(T, n, n))
        @test solver(dropped) isa M.DirectLinearSolve
        @test config(solver(dropped)).f_reltol == options.f_reltol

        # a problem that the method has no cache for is refused in both modes, on the default and
        # on a SimpleSolvers method
        ode = GeometricEquations.ODEProblem((v, t, x, params) -> (v .= x),
            (zero(T), one(T)), T(0.1), [one(T)])
        for m in (m_lin, m_nl), keywords in ((;), (; solver = newton))

            @test_throws r"^ArgumentError: SpaceTimeGalerkin does not support problems of type ODE\.$" GeometricIntegrator(
                ode, m; keywords...)
        end

        # the construction saves at least the Newton solver's Jacobian prototype and the matrix of
        # its linear solver, two `n × n` arrays of `T`
        GeometricIntegrator(prob, m_lin; solver = newton)
        GeometricIntegrator(prob, m_nl; solver = newton)
        a_lin = minimum(_ -> (@allocated GeometricIntegrator(prob, m_lin; solver = newton)), 1:3)
        a_nl = minimum(_ -> (@allocated GeometricIntegrator(prob, m_nl; solver = newton)), 1:3)
        @test a_nl - a_lin ≥ 2 * n^2 * sizeof(T)
    end
end
