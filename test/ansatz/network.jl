using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
import GeometricSolvers
using LinearAlgebra: BLAS, norm
using MultisymplecticIntegrators
using Random
using SimpleSplines
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, nlsolution, reset!,
                                 solutionstep, solver, integrate!

include("../helpers/testsetup.jl")
include("../helpers/reference_values.jl")
include("../helpers/action_oracle.jl")
# The helpers this file shares with `test/ansatz/network_cases.jl`, which holds N3, N4 and A1.
include("../helpers/network_setup.jl")

"""
    reads_its_parameters(s, problem, point)

Whether the block `s` evaluates, at `point`, the field of the parameters it holds: its values and
their parameter derivative against those of a block built fresh with a copy of `s.params`, and
against the network's own allocating functions, which lay out the flat vector they are given at
each call. Each pair agrees within `8 eps(T)` relative.
"""
function reads_its_parameters(s, problem, point::AbstractVector{T}) where {T}
    held = copy(s.params)
    M.evaluate_at!(s, point[1], point[2])
    values, gradient = copy(s.values), copy(s.gradient)
    fresh = M.ansatz_data(s.ansatz, problem, T)
    M.set_parameters!(fresh, held)
    M.evaluate_at!(fresh, point[1], point[2])
    rtol = 8 * eps(T)
    return isapprox(values, fresh.values; rtol = rtol) &&
           isapprox(gradient, fresh.gradient; rtol = rtol) &&
           isapprox(values, s.ansatz.field(point, held); rtol = rtol) &&
           isapprox(gradient, s.ansatz.gradient(point, held); rtol = rtol)
end

@testset "Network ansatz" begin
    # The `:all` run of N1's case, once per element type: N1 and N5 read it, and neither changes it.
    all_runs = Dict(T => network_run(T; mode = :all) for T in (Float64, Float32))

    @testset "S1b a projection on a network is refused" for T in (Float64, Float32)
        problem = wave_problem(T)
        ansatz = network_ansatz(T)
        make(fit) = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions();
            initial_guess = fit)
        err = try
            GeometricIntegrator(problem, make(FitTo(InitialCondition(); method = Projection())))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Projection()", err.msg)
        @test occursin("NetworkAnsatz", err.msg)
        @test GeometricIntegrator(problem,
            make(FitTo(InitialCondition()))) isa GeometricIntegrator
        @test GeometricIntegrator(problem, make(Continuation())) isa GeometricIntegrator
    end

    @testset "S2b the size of one slab's system" for T in (Float64, Float32)
        problem = wave_problem(T)
        for mode in (:all, :last_layer), S in (4, 10)

            ansatz = network_ansatz(T; S = S, mode = mode)
            method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
            int = GeometricIntegrator(problem, method)
            @test length(nlsolution(int)) == total_free_coefficients(method, problem)
            @test length(nlsolution(int)) ==
                  M.nfree(ansatz) +
                  M.coupling_unknowns(coupling(method), ansatz,
                problem)
            free = mode === :last_layer ? S : 3S + S
            @test M.nfree(ansatz) == free
        end
        # the bottom multipliers span every space function that vanishes at both ends, as many as a
        # `Dirichlet()` basis of the same degree and cells has, and each side has one per time function
        dirichlet = TensorBSplineAnsatz(
            degree = 3, ncells = (2, 5), xspan = (zero(T), one(T)),
            x_boundary = Dirichlet())
        @test M.multiplier_counts(WeakInitialAndBoundaryConditions(), network_ansatz(T)) ==
              (M.nspace_functions(dirichlet), M.ntime_functions(dirichlet))
        # the tensor path keeps the base's count: free rows × space functions × components
        spline = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 5), xspan = (zero(T), one(T)),
            x_boundary = Free())
        method = SpaceTimeGalerkin(spline, WeakInitialAndBoundaryConditions())
        int = GeometricIntegrator(problem, method)
        @test length(nlsolution(int)) == total_free_coefficients(method, problem)
        @test length(nlsolution(int)) ==
              M.free_rows(coupling(method), spline) *
              M.nspace_functions(spline) * 1 +
              M.coupling_unknowns(coupling(method), spline, problem)
    end

    @testset "N2 the parameters live in the cache, not in the method" for T in (Float64, Float32)
        problem = wave_problem(T)
        ansatz = network_ansatz(T; S = 4)
        before = (ansatz.mode, ansatz.S, ansatz.D, ansatz.np, ansatz.nfree,
            ansatz.first_free, ansatz.xspan, ansatz.chain)
        first_method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions();
            initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy()))
        second_method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions();
            initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy()))
        first_int = GeometricIntegrator(problem, first_method)
        second_int = GeometricIntegrator(problem, second_method)
        first = integrate(first_int)
        second = integrate(second_int)
        again = integrate(first_int)
        for run in (second, again)
            @test same_states(run.solution.u, first.solution.u)
            @test same_states(run.solution.v, first.solution.v)
            @test run.stats.iterations == first.stats.iterations
            @test run.stats.residuals == first.stats.residuals
        end
        after = (ansatz.mode, ansatz.S, ansatz.D, ansatz.np, ansatz.nfree,
            ansatz.first_free, ansatz.xspan, ansatz.chain)
        @test all(before[k] === after[k] for k in eachindex(before))
        # one ansatz object, two integrators: each keeps its parameters in its own block, so a write
        # into one is not seen by the other
        first_block = cache(first_int).ansatz
        second_block = cache(second_int).ansatz
        kept = copy(second_block.params)
        first_block.params .+= one(T)
        @test second_block.params == kept
    end

    @testset "N5 the element type is the problem's" for T in (Float64, Float32)
        _, _, int, result = all_runs[T]
        c = cache(int)
        assert_no_upcast(result.solution.u, T)
        assert_no_upcast(result.solution.v, T)
        assert_no_upcast(c.trace_u, T)
        assert_no_upcast(c.x, T)
        assert_no_upcast(c.ansatz.params, T)
        assert_no_upcast(c.ansatz.u, T)
        assert_no_upcast(c.ansatz.Ju, T)
        assert_no_upcast(c.ansatz.gradient, T)
        foreach(t -> assert_no_upcast(t, T), result.traces)
    end

    # A point evaluation runs the network's in-place kernels from the block's own parameter set: it
    # agrees bit for bit with the allocating call of the generated functions, and allocates nothing.
    @testset "N6 a point evaluation allocates nothing" for T in (Float64, Float32)
        for mode in (:all, :last_layer)
            s = cache(network_slab(T; mode = mode).int).ansatz
            point = T[T(3 // 10), T(2 // 5)]
            M.evaluate_at!(s, point[1], point[2])
            @test s.values == s.ansatz.field(point, s.params)
            @test s.gradient == s.ansatz.gradient(point, s.params)
            evaluate(y) = M.evaluate_at!(s, y[1], y[2])
            allocations(f::F, y::Y) where {F, Y} = (f(y); @allocated f(y))
            # the helper sees an allocation, so a zero below is the evaluation's and not the helper's
            @test allocations(collect, point) > 0
            # asserted under `--check-bounds=auto` only; a run that forces `--check-bounds=yes`
            # skips the count
            if Base.JLOptions().check_bounds != 1
                @test allocations(evaluate, point) == 0
            end
        end
    end

    # After each of five writers of a block's parameters, the next evaluation gives the field of the
    # parameters written: the solver's vector in `slab_field!`, the descent of a `PINNTraining` fit,
    # the fit of a `TrainedHiddenLayer`, a guess that sets the parameters, and the copy of the fixed
    # parameters into the block the solver works in. Each write moves the parameters, so an
    # evaluation that reads an earlier set fails the comparison.
    @testset "N9 an evaluation reads the parameters of the last write, $T, D = $D" for T in (
            Float64, Float32),
        D in (1, 2)

        point = T[T(3 // 10), T(2 // 5)]
        target = TargetFunction(D == 1 ? ((t, x, p) -> sinpi(x) * cospi(t)) :
                                ((t, x, p) -> (sinpi(x) * cospi(t), sinpi(2x) / 2)))
        # a guess that sets the parameters: the block's parameters at build are zero, the guess'
        # fit is not
        slab = network_slab(T; D = D)
        c = cache(slab.int)
        s = c.ansatz
        @test any(!iszero, s.params)
        @test reads_its_parameters(s, slab.problem, point)
        # the solver's vector, through the field of the slab it describes
        before = copy(s.params)
        x = 2 .* rand(Xoshiro(20261122), T, s.ansatz.nfree) .- 1
        qt, qx = M.nquadrature(s.tabulation.time), M.nquadrature(s.tabulation.space)
        u, v, w = (zeros(T, qt, qx, D) for _ in 1:3)
        M.slab_field!(u, v, w, s, x, nothing, s.ansatz.nfree, timestep(slab.problem))
        @test s.params != before
        @test reads_its_parameters(s, slab.problem, point)
        # the descent of a `PINNTraining` fit
        now = current(slab.solstep)
        interior = zeros(T, qt, qx, D)
        M.evaluate!(interior, target, c, s.ansatz, slab.problem, now)
        pinn = PINNTraining(epochs = 1, nsamples = 200, batch = 50)
        before = copy(s.params)
        θ = copy(s.params)
        M.fit!(θ, pinn, s.ansatz,
            M.fit_sample(pinn, interior, target, c, s.ansatz, slab.problem, now), c)
        @test s.params != before
        @test reads_its_parameters(s, slab.problem, point)
        # the fit of a `TrainedHiddenLayer`, which trains the hidden layer of a `:last_layer` block
        last = network_slab(T; D = D, mode = :last_layer)
        cl = cache(last.int)
        sl = cl.ansatz
        nowl = current(last.solstep)
        M.evaluate!(interior, target, cl, sl.ansatz, last.problem, nowl)
        trained = TrainedHiddenLayer(epochs = 2)
        before = copy(sl.params)
        θ = copy(sl.params)
        M.fit!(θ, trained, sl.ansatz,
            M.fit_sample(trained, interior, target, cl, sl.ansatz, last.problem, nowl), cl)
        @test sl.params != before
        @test reads_its_parameters(sl, last.problem, point)
        # the copy of the fixed parameters into the block the solver works in, built at zero
        solver_block = M.ansatz_data(sl.ansatz, last.problem, T)
        M.evaluate_at!(solver_block, point[1], point[2])
        M.copy_ansatz_data!(solver_block, sl)
        @test any(!iszero, solver_block.params)
        @test reads_its_parameters(solver_block, last.problem, point)
    end

    # The two `S = 10` arms are records: in `:last_layer` mode the sixteen constraint rows of the
    # coupling outnumber the ten output weights they reach, so the step's system is inconsistent,
    # and the `:all` arm's solve does not reach round-off (K38); neither arm meets the default
    # tolerances of the solver, and the run is its own expected value (U13, U24). The affine control
    # is the assertion: at `S = 20` the freed output weights carry every row, and two Newton
    # iterations reach the root of an affine system.
    @testset "N1 the network integrates Wave under both modes" for T in (Float64, Float32)
        for (mode, name, entry) in ((:all, :WAVE_NN_FULLY, WAVE_NN_FULLY),
            (:last_layer, :WAVE_NN_PARTIALLY, WAVE_NN_PARTIALLY))
            _, _, int, result = mode === :all ? all_runs[T] : network_run(T; mode = mode)
            c = cache(int)
            @test length(result.traces) == NETWORK_STEPS
            @test length(result.stats.iterations) == NETWORK_STEPS
            @test length(result.stats.residuals) == NETWORK_STEPS
            @test length(result.stats.initial_residuals) == NETWORK_STEPS
            @test length(result.stats.converged) == NETWORK_STEPS
            @test minimum(result.stats.iterations) ≥ 1
            @test finite_states(result.solution.u)
            @test finite_states(result.solution.v)
            @test all(isfinite, c.trace_u)
            deviation = sup_deviation(result, entry)
            @test isfinite(deviation)
            record_deviation(:N1, name, T, deviation)
            assert_no_upcast(result.solution.u, T)
        end
        control = network_control(T)
        @test length(control.traces) == NETWORK_STEPS
        @test all(control.stats.converged)
        @test all(control.stats.iterations .<= LAST_LAYER_ITERATIONS)
        @test maximum(control.stats.residuals ./ control.stats.initial_residuals) ≤
              network_f_reltol(T)
        @test finite_states(control.solution.u)
        # the identity of the free rows: the control's per-step ratio is the solver's round-off,
        # where a step whose fixed parameters never reached the cache of the solver's element type
        # leaves the Jacobian at zero and the ratio at one
        @test maximum(control.stats.residuals ./ control.stats.initial_residuals) < one(T)
        assert_no_upcast(control.solution.u, T)
    end

    # The forward-mode Jacobian of the residual, `jacobian_of`, against central differences of the
    # residual, on the first slab of N1's case, in both modes: a `:last_layer` step whose fixed
    # parameters never reached the cache of the dual element type has a Jacobian of zero, whatever
    # its residual is.
    @testset "N1b the Jacobian is the derivative of the residual" for T in (Float64, Float32)
        for mode in (:all, :last_layer)
            slab = network_slab(T; S = 10, mode = mode)
            N = length(cache(slab.int).x)
            params = parameters(slab.problem)
            reference = network_slab(Float64; S = 10, mode = mode)
            # the reference slab carries the fixed parameters of the slab under test: its own fit
            # selects a hidden layer of another precision, and the two residuals would differ by
            # more than the solver's Jacobian differs from central differences
            cache(reference.int).ansatz.params .= Float64.(cache(slab.int).ansatz.params)
            rng = Xoshiro(1234)
            for _ in 1:16
                θ = T.(2 .* rand(rng, N) .- 1)
                J = M.jacobian_of(
                    (b, z) -> GeometricIntegratorsBase.residual!(
                        b, z, (current(slab.solstep), params, slab.int)), θ, N)
                scale = maximum(abs, J)
                @test scale ≥ T(1 // 100)
                @test maximum(abs,
                    J - central_differences(reference.int, Float64.(θ),
                        parameters(reference.problem))) ≤ sqrt(eps(T)) * scale
            end
        end
    end

    # The `regularization` of a GeometricSolvers `Newton` reaches the step: one Newton iteration
    # of N1's first slab at `λ = 0` and at `λ = 1e-2` solves two different linear systems, so the
    # two steps' states differ by far more than round-off, and each integrator's method holds the
    # `λ` it was built with. No convergence is asserted: one iteration of the `:all` mode is an
    # unconverged iterate. The removed options `regularization_factor` and `verbosity` are refused.
    @testset "N8 the regularization factor reaches the step" for T in (Float64, Float32)
        problem = wave_problem(T; timespan = (zero(T), T(0.05)))
        method = SpaceTimeGalerkin(network_ansatz(T), WeakInitialAndBoundaryConditions();
            initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy()))
        for (key, value) in (:regularization_factor => T(1e-2), :verbosity => 0)
            pattern = Regex("^ArgumentError: $(key) is a \\w+ option, removed in " *
                            "GeometricIntegratorsBase 0\\.8")
            @test_throws pattern GeometricIntegrator(problem, method; (key => value,)...)
        end
        states = map((zero(T), T(1e-2))) do λ
            newton = GeometricSolvers.Newton(;
                linsolve = GeometricSolvers.SVDFactorization(),
                globalization = GeometricSolvers.DogLeg(), regularization = λ)
            int = GeometricIntegrator(problem, method; solver = newton, max_iterations = 1)
            @test solver(int).method.regularization == λ
            result = integrate(int)
            @test length(result.traces) == 1
            @test result.stats.iterations == [1]
            u = result.solution.u[1]
            @test eltype(u) === T
            @test all(isfinite, u)
            u
        end
        plain, shifted = states
        @test norm(shifted - plain) > 100 * eps(T) * norm(plain)
    end

    @testset "N7 networks of one architecture share their kernels" for T in (Float64, Float32)
        a = network_ansatz(T; S = 6, D = 2)
        b = network_ansatz(T; S = 6, D = 2, mode = :last_layer)
        # the mode and the element type do not enter the symbolic build
        c = network_ansatz(T === Float64 ? Float32 : Float64; S = 6, D = 2)
        @test a.field === b.field
        @test a.gradient === b.gradient
        @test a.field === c.field
        @test a.gradient === c.gradient
        # two separate builds of equal bodies are `===` too, so the cache itself is the check
        @test lock(kernels -> kernels[(6, 2, tanh)], M.NETWORK_KERNELS) ===
              (a.field, a.gradient)
        entries = lock(length, M.NETWORK_KERNELS)
        network_ansatz(T; S = 6, D = 2)
        @test lock(length, M.NETWORK_KERNELS) == entries
        # another width, another output count or another activation is another architecture
        @test network_ansatz(T; S = 7, D = 2).field !== a.field
        @test network_ansatz(T; S = 6, D = 1).field !== a.field
        other = NetworkAnsatz(S = 6, D = 2, activation = sin, xspan = (zero(T), one(T)),
            ncells = (2, 5), degree = 3)
        @test other.field !== a.field
        @test other.gradient !== a.gradient
    end

    @testset "Split evaluation kernels: evaluate_field_at! and evaluate_value_gradient_at!" begin
        # Function barriers for 0 B allocation checks.
        alloc_ctrl(x) = (collect(x); @allocated collect(x))
        function eval_field_alloc(s, t̂, x)
            M.evaluate_field_at!(s, t̂, x)
            return @allocated M.evaluate_field_at!(s, t̂, x)
        end
        function eval_vg_alloc(s, t̂, x)
            M.evaluate_value_gradient_at!(s, t̂, x)
            return @allocated M.evaluate_value_gradient_at!(s, t̂, x)
        end
        function top_vals_alloc(u, v, w, s, ev, h)
            M.top_values!(u, v, w, s, ev, h)
            return @allocated M.top_values!(u, v, w, s, ev, h)
        end
        function edge_alloc(u, J, s, ts, xs)
            M.edge!(u, J, s, ts, xs)
            return @allocated M.edge!(u, J, s, ts, xs)
        end
        function residual_alloc(b, x, p, int)
            GeometricIntegratorsBase.residual!(b, x, nothing, p, int)
            return @allocated GeometricIntegratorsBase.residual!(b, x, nothing, p, int)
        end

        for T in (Float64, Float32)
            # NETWORK_VALUE_KERNELS caches (value, value_gradient) per (S, D, activation),
            # keeping NETWORK_KERNELS intact as a 2-tuple.
            a6 = network_ansatz(T; S = 6, D = 2)
            b6 = network_ansatz(T; S = 6, D = 2, mode = :last_layer)
            c6 = network_ansatz(T === Float64 ? Float32 : Float64; S = 6, D = 2)
            @test a6.value === b6.value
            @test a6.value_gradient === b6.value_gradient
            @test a6.value === c6.value
            @test a6.value_gradient === c6.value_gradient
            @test lock(kernels -> kernels[(6, 2, tanh)], M.NETWORK_VALUE_KERNELS) ===
                  (a6.value, a6.value_gradient)
            @test M.flat_layout(a6.value) == M.flat_layout(a6.field)
            @test M.flat_layout(a6.value_gradient) == M.flat_layout(a6.field)
            # Concrete field types on NetworkAnsatz.
            @test all(isconcretetype, fieldtypes(typeof(a6)))
            @test network_ansatz(T; S = 7, D = 2).value !== a6.value
            @test network_ansatz(T; S = 6, D = 1).value !== a6.value
            other = NetworkAnsatz(
                S = 6, D = 2, activation = sin, xspan = (zero(T), one(T)),
                ncells = (2, 5), degree = 3)
            @test other.value !== a6.value
            @test other.value_gradient !== a6.value_gradient

            for D in (1, 2), mode in (:all, :last_layer)

                slab = network_slab(T; S = 4, D = D, mode = mode)
                c = cache(slab.int)
                s = c.ansatz
                a = s.ansatz
                # ansatz_data_type matches NetworkSlab concretely.
                @test M.ansatz_data_type(a, slab.problem, T) === typeof(s)
                @test all(isconcretetype, fieldtypes(typeof(s)))
                # Distinct nonzero parameters across all components.
                rng = Xoshiro(20261217)
                for p in eachindex(s.params)
                    s.params[p] = convert(T, 2 * rand(rng) - 1)
                end

                # 1. Agreement with evaluate_at! across normal and boundary/hostile points.
                for (t̂, x) in ((T(3 // 10), T(2 // 5)), (zero(T), zero(T)),
                    (-zero(T), one(T)), (eps(T), one(T) - eps(T)))
                    M.evaluate_at!(s, t̂, x)
                    ref_vals = copy(s.values)
                    ref_grad = copy(s.gradient)

                    fill!(s.values, T(NaN))
                    fill!(s.gradient, T(NaN))
                    fill!(s.value_buf, T(NaN))
                    fill!(s.value_gradient, T(NaN))
                    M.evaluate_field_at!(s, t̂, x)
                    @test eltype(s.values) === T
                    @test isapprox(s.values, ref_vals; rtol = 8 * eps(T), atol = 8 * eps(T))
                    @test all(isnan, s.gradient)
                    @test all(isnan, s.value_buf)
                    @test all(isnan, s.value_gradient)

                    fill!(s.values, T(NaN))
                    fill!(s.gradient, T(NaN))
                    fill!(s.value_buf, T(NaN))
                    fill!(s.value_gradient, T(NaN))
                    M.evaluate_value_gradient_at!(s, t̂, x)
                    @test eltype(s.value_buf) === T
                    @test eltype(s.value_gradient) === T
                    @test isapprox(
                        s.value_buf, ref_vals[1:D]; rtol = 8 * eps(T), atol = 8 * eps(T))
                    @test isapprox(s.value_gradient, ref_grad[1:D, :];
                        rtol = 8 * eps(T), atol = 8 * eps(T))
                    @test all(isnan, s.values)
                    @test all(isnan, s.gradient)
                end

                # 2. NaN-sentinel checks on field-only and value-gradient call sites.
                h = timestep(slab.problem)
                ev = M.output_evaluation(s)
                utop, vtop, wtop = (zeros(T, length(ev.points), D) for _ in 1:3)
                fill!(s.gradient, T(NaN))
                M.top_values!(utop, vtop, wtop, s, ev, h)
                @test all(isfinite, utop) && all(isfinite, vtop) && all(isfinite, wtop)
                @test all(isnan, s.gradient)

                # PreviousSlab evaluate! and target_point! do not touch s.gradient.
                saved_steps = c.steps
                c.steps = 1
                now = current(slab.solstep)
                qt, qx = M.nquadrature(s.tabulation.time), M.nquadrature(s.tabulation.space)
                smp = zeros(T, qt, qx, D)
                fill!(s.gradient, T(NaN))
                M.evaluate!(smp, PreviousSlab(), c, a, slab.problem, now)
                @test all(isfinite, smp)
                @test all(isnan, s.gradient)
                pt_out = zeros(T, D)
                fill!(s.gradient, T(NaN))
                M.target_point!(pt_out, PreviousSlab(), c, a, slab.problem, now,
                    T(3 // 10), T(2 // 5))
                @test all(isfinite, pt_out)
                @test all(isnan, s.gradient)
                c.steps = saved_steps

                # edge! does not touch s.values or s.gradient and matches evaluate_at!.
                xt = s.trace_tabulation.space
                fill!(s.values, T(NaN))
                fill!(s.gradient, T(NaN))
                M.edge!(s.bottom_u, s.bottom_J, s, Iterators.repeated(zero(T)), xt.node)
                @test all(isfinite, s.bottom_u) && all(isfinite, s.bottom_J)
                @test all(isnan, s.values)
                @test all(isnan, s.gradient)
                for (r, xr) in enumerate(xt.node)
                    M.evaluate_at!(s, zero(T), convert(T, xr))
                    for d in 1:D
                        @test isapprox(s.bottom_u[r, d], s.values[d];
                            rtol = 8 * eps(T), atol = 8 * eps(T))
                        for k in 1:a.nfree
                            @test isapprox(s.bottom_J[r, d, k],
                                s.gradient[d, a.first_free + k - 1];
                                rtol = 8 * eps(T), atol = 8 * eps(T))
                        end
                    end
                end

                # fit!(::PINNTraining) does not touch s.values or s.gradient.
                tgt = TargetFunction(D == 1 ? ((t, x, p) -> sinpi(x) * cospi(t)) :
                                     ((t, x, p) -> (sinpi(x) * cospi(t), sinpi(2x) / 2)))
                interior = zeros(T, qt, qx, D)
                M.evaluate!(interior, tgt, c, a, slab.problem, now)
                pinn = PINNTraining(epochs = 1, nsamples = 40, batch = 20)
                psample = M.fit_sample(pinn, interior, tgt, c, a, slab.problem, now)
                θ_pinn = copy(s.params)
                θ_before = copy(θ_pinn)
                fill!(s.values, T(NaN))
                fill!(s.gradient, T(NaN))
                M.fit!(θ_pinn, pinn, a, psample, c)
                @test all(isfinite, θ_pinn)
                @test θ_pinn != θ_before
                @test all(isnan, s.values)
                @test all(isnan, s.gradient)
                # Reference SGD update through evaluate_at! checks numerical agreement of θ_pinn.
                θ_ref = copy(θ_before)
                lo, nf = a.first_free, a.nfree
                if all(k -> iszero(θ_ref[lo + k - 1]), 1:nf)
                    for k in 1:nf
                        θ_ref[lo + k - 1] = psample.start[k]
                    end
                end
                for k in 1:nf
                    s.params[lo + k - 1] = θ_ref[lo + k - 1]
                end
                grad_ref = zeros(T, nf)
                npts = size(psample.points, 1)
                for _ in 1:pinn.epochs
                    first_i = 1
                    while first_i <= npts
                        last_i = min(first_i + pinn.batch - 1, npts)
                        fill!(grad_ref, zero(T))
                        for i in first_i:last_i
                            M.evaluate_at!(s, psample.points[i, 1], psample.points[i, 2])
                            for d in 1:D
                                misfit = s.values[d] - psample.values[i, d]
                                for k in 1:nf
                                    grad_ref[k] += misfit * s.gradient[d, lo + k - 1]
                                end
                            end
                        end
                        rate = 2 * convert(T, pinn.step) / (last_i - first_i + 1)
                        for k in 1:nf
                            θ_ref[lo + k - 1] -= rate * grad_ref[k]
                            s.params[lo + k - 1] = θ_ref[lo + k - 1]
                        end
                        first_i = last_i + 1
                    end
                end
                @test norm(θ_pinn - θ_ref) ≤ 8 * eps(T) * max(one(T), norm(θ_ref))
                copyto!(s.params, θ_pinn)

                # 3. 0 B warm allocation assertions (skipped where --check-bounds=yes is forced).
                if Base.JLOptions().check_bounds != 1
                    @test alloc_ctrl(s.params) > 0
                    @test eval_field_alloc(s, T(3 // 10), T(2 // 5)) == 0
                    @test eval_vg_alloc(s, T(3 // 10), T(2 // 5)) == 0
                    @test top_vals_alloc(utop, vtop, wtop, s, ev, h) == 0
                    @test edge_alloc(s.bottom_u, s.bottom_J, s,
                        Iterators.repeated(zero(T)), xt.node) == 0
                    b_res = zeros(T, length(c.x))
                    @test residual_alloc(b_res, c.x, parameters(slab.problem), slab.int) ==
                          0
                end

                # 4. ForwardDiff.Dual and RunningError{T} without upcasting.
                DT = ForwardDiff.Dual{Nothing, T, 2}
                s_dual = M.ansatz_data(a, slab.problem, DT)
                for p in eachindex(s_dual.params)
                    s_dual.params[p] = DT(s.params[p],
                        ForwardDiff.Partials((convert(T, 0.25), convert(T, -0.5))))
                end
                t_dual = DT(T(3 // 10), ForwardDiff.Partials((one(T), zero(T))))
                x_dual = DT(T(2 // 5), ForwardDiff.Partials((zero(T), one(T))))
                M.evaluate_at!(s_dual, t_dual, x_dual)
                ref_dv, ref_dg = copy(s_dual.values), copy(s_dual.gradient)
                fill!(s_dual.values, DT(T(NaN)))
                fill!(s_dual.gradient, DT(T(NaN)))
                M.evaluate_field_at!(s_dual, t_dual, x_dual)
                @test eltype(s_dual.values) === DT
                @test all(
                    i -> isapprox(ForwardDiff.value(s_dual.values[i]),
                        ForwardDiff.value(ref_dv[i]); rtol = 8 * eps(T), atol = 8 * eps(T)),
                    eachindex(ref_dv))
                @test all(isnan ∘ ForwardDiff.value, s_dual.gradient)
                M.evaluate_value_gradient_at!(s_dual, t_dual, x_dual)
                @test eltype(s_dual.value_buf) === DT
                @test eltype(s_dual.value_gradient) === DT
                for d in 1:D
                    @test isapprox(ForwardDiff.value(s_dual.value_buf[d]),
                        ForwardDiff.value(ref_dv[d]); rtol = 8 * eps(T), atol = 8 * eps(T))
                    for k in 1:2
                        @test isapprox(ForwardDiff.partials(s_dual.value_buf[d], k),
                            ForwardDiff.partials(ref_dv[d], k);
                            rtol = 8 * eps(T), atol = 8 * eps(T))
                    end
                    for p in 1:a.np
                        @test isapprox(ForwardDiff.value(s_dual.value_gradient[d, p]),
                            ForwardDiff.value(ref_dg[d, p]);
                            rtol = 8 * eps(T), atol = 8 * eps(T))
                    end
                end

                RT = M.RunningError{T}
                s_err = M.ansatz_data(a, slab.problem, RT)
                for p in eachindex(s_err.params)
                    s_err.params[p] = RT(s.params[p])
                end
                t_err, x_err = RT(T(3 // 10)), RT(T(2 // 5))
                M.evaluate_at!(s_err, t_err, x_err)
                ref_rv, ref_rg = copy(s_err.values), copy(s_err.gradient)
                fill!(s_err.values, RT(T(NaN)))
                fill!(s_err.gradient, RT(T(NaN)))
                M.evaluate_field_at!(s_err, t_err, x_err)
                @test eltype(s_err.values) === RT
                @test all(
                    i -> isapprox(s_err.values[i].value, ref_rv[i].value;
                        rtol = 8 * eps(T), atol = 8 * eps(T)),
                    eachindex(ref_rv))
                @test all(x -> isnan(x.value), s_err.gradient)
                M.evaluate_value_gradient_at!(s_err, t_err, x_err)
                @test eltype(s_err.value_buf) === RT
                @test eltype(s_err.value_gradient) === RT
                for d in 1:D
                    @test isapprox(s_err.value_buf[d].value, ref_rv[d].value;
                        rtol = 8 * eps(T), atol = 8 * eps(T))
                    for p in 1:a.np
                        @test isapprox(
                            s_err.value_gradient[d, p].value, ref_rg[d, p].value;
                            rtol = 8 * eps(T), atol = 8 * eps(T))
                    end
                end
            end
        end
    end
end

# ---- the fixed-boundary ansatz -------------------------------------------------------
#
# The spatial-and-bubble network of `FixedBoundaryNetwork`: its two charts and its field map, read
# here from their own formulas. Its slab is built with the coupling, which only carries the datum.

"""A fixed-boundary ansatz on `Wave`'s span at the family's coarse rule."""
function fixed_boundary_ansatz(::Type{T}; Sx = 8, St = 4, form = :abg, mode = :all,
        ncells = 3, nq = (4, 3)) where {T}
    return FixedBoundaryNetwork(Sx = Sx, St = St, bubble_form = form, mode = mode,
        xspan = (zero(T), one(T)), ncells = ncells, nq = nq, D = 1)
end

"""
The field of a fixed-boundary slab at one node, from its formula alone: the two levels' networks,
the lift of the side data, and the bubble.
"""
function fixed_boundary_field(problem, a, φ0, φ1, Θ, t̂, x, h)
    xa, xb = xspan(problem)
    L, span = xb - xa, xb - xa
    ŝ = (x - xa) / span
    bump = (x - xa) * (xb - x)
    slope = xa + xb - 2x
    p = parameters(problem)
    at0 = problem.bcs_function(0.0, p)
    at1 = problem.bcs_function(h, p)
    bcs = problem.bcs_function(h * t̂, p)
    ga0, gb0 = at0.left.u[1], at0.right.u[1]
    ga1, gb1 = at1.left.u[1], at1.right.u[1]
    ga, gb = bcs.left.u[1], bcs.right.u[1]
    dga = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).left.u[1], h * t̂)
    dgb = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).right.u[1], h * t̂)
    level(φ, ga_, gb_) = begin
        m, mŝ = M.spatial_values(φ, a.Sx, a.D, 1, ŝ)
        ((1 - ŝ) * ga_ + ŝ * gb_ + bump * m,
            (gb_ - ga_) / span + slope * m + bump * mŝ / span)
    end
    n0, n0x = level(φ0, ga0, gb0)
    n1, n1x = level(φ1, ga1, gb1)
    ψ, ψt, ψŝ = zero(eltype(Θ)), zero(eltype(Θ)), zero(eltype(Θ))
    for k in 1:a.St
        α, β, γ, _ = M.bubble_unit(a, Θ, k)
        ak = Θ[3a.St + k]
        s = tanh(α * t̂ + β * ŝ + γ)
        ψ += ak * s
        ψt += ak * α * (1 - s^2)
        ψŝ += ak * β * (1 - s^2)
    end
    ra = ga - (1 - t̂) * ga0 - t̂ * ga1
    rb = gb - (1 - t̂) * gb0 - t̂ * gb1
    rat = h * dga + ga0 - ga1
    rbt = h * dgb + gb0 - gb1
    b = t̂ * (1 - t̂)
    u = (1 - t̂) * n0 + t̂ * n1 + (1 - ŝ) * ra + ŝ * rb + b * bump * ψ
    ut = n1 - n0 + (1 - ŝ) * rat + ŝ * rbt + bump * ((1 - 2t̂) * ψ + b * ψt)
    ux = (1 - t̂) * n0x + t̂ * n1x + (rb - ra) / L + b * (slope * ψ + bump * ψŝ / L)
    return u, ut / h, ux
end

@testset "the fixed-boundary ansatz's Gauss rule" begin
    # The rule of the slab's own quadrature, at the two counts the family uses and at three element
    # types: its nodes are the rule's own, sorted on `[0, 1]`, and it integrates `xᵏ` exactly for
    # every `k` below `2n`. `BigFloat` is the leg that shows the Newton iteration's own
    # convergence — a step that is only slowed still reaches the same root at `Float64` in
    # `100` iterations, and does not at a 256-bit mantissa.
    for T in (Float32, Float64, BigFloat), n in (4, 6)

        nodes, weights = M.gauss_legendre(n, T)
        @test eltype(nodes) === T
        @test eltype(weights) === T
        @test length(nodes) == n && length(weights) == n
        @test issorted(nodes)
        @test all(zero(T) .< nodes .< one(T))
        @test all(>(zero(T)), weights)
        for k in 0:(2n - 1)
            @test abs(sum(weights .* nodes .^ k) - one(T) / (k + 1)) ≤ 8 * eps(T)
        end
    end
end

@testset "the fixed-boundary ansatz's two charts" begin
    for form in (:abg, :tsr)
        a = fixed_boundary_ansatz(Float64; form = form)
        Θ = M.bubble_start(a, Float64)
        # one unit, read in its own coordinates, has the radius those coordinates carry
        for k in 1:a.St
            α, β, γ, r = M.bubble_unit(a, Θ, k)
            @test r == sqrt(α^2 + β^2)
            @test isfinite(α) && isfinite(β) && isfinite(γ)
        end
        # the chart of an `:abg` atom is `:tsr`'s and back
        grid = M.bubble_start(fixed_boundary_ansatz(Float64; form = :abg), Float64)
        for k in 1:a.St
            θ, s, ρ = M.bubble_chart(grid[k], grid[a.St + k], grid[2a.St + k], k)
            @test exp(ρ) * cos(θ) ≈ grid[k]
            @test exp(ρ) * sin(θ) ≈ grid[a.St + k]
            @test -exp(ρ) * s ≈ grid[2a.St + k]
        end
        # no `(θ, s, ρ)` writes a unit at `r = 0`, and the refusal names it
        @test_throws r"^ArgumentError: the bubble's unit 3 has α = β = 0" M.bubble_chart(
            0.0, 0.0, 0.5, 3)
        # the dictionary is one dictionary, less its atoms at `α = β = 0`
        atoms = bubble_atoms(BubbleGreedy(), Float64)
        @test size(atoms, 1) == 2184
        @test !any(iszero(atoms[i, 1]) && iszero(atoms[i, 2]) for i in axes(atoms, 1))
    end
end

@testset "the fixed-boundary ansatz's field and its top" begin
    problem = wave_problem(Float64)
    for form in (:abg, :tsr)
        a = fixed_boundary_ansatz(Float64; form = form)
        method = SpaceTimeGalerkin(a, FixedBoundary())
        int = GeometricIntegrator(problem, method)
        c = cache(int)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
        M.initial_guess!(current(solstep), nothing, parameters(problem), int)
        M.residual!(zeros(length(c.x)), c.x, nothing, parameters(problem), int)
        h = timestep(problem)
        φ0 = copy(c.coupling.phi)
        φ1 = copy(c.ansatz.params[1:M.nspatial(a)])
        Θ = copy(M.bubble_parameters(c.ansatz))
        tb = a.tabulation
        worst = (u = 0.0, v = 0.0, w = 0.0)
        for q in eachindex(tb.tnode), r in eachindex(tb.xnode)

            u, v, w = fixed_boundary_field(problem, a, φ0, φ1, Θ, tb.tnode[q],
                tb.xnode[r], h)
            worst = (u = max(worst.u, abs(u - c.u[q, r, 1])),
                v = max(worst.v, abs(v - c.v[q, r, 1])),
                w = max(worst.w, abs(w - c.w[q, r, 1])))
        end
        @test worst.u ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.u))
        @test worst.v ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.v))
        @test worst.w ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.w))
        # the top of the slab is the solved level's network: the bubble's weights vanish there
        ev = M.output_evaluation(c.ansatz)
        u = zeros(length(ev.points), 1)
        v = similar(u)
        w = similar(u)
        M.top_values!(u, v, w, c.ansatz, ev, h)
        at1 = problem.bcs_function(h, parameters(problem))
        for (i, x) in enumerate(ev.points)
            ŝ = (x - xspan(problem)[1]) / (xspan(problem)[2] - xspan(problem)[1])
            m, _ = M.spatial_values(φ1, a.Sx, a.D, 1, ŝ)
            expect = (1 - ŝ) * at1.left.u[1] + ŝ * at1.right.u[1] +
                     (x - xspan(problem)[1]) * (xspan(problem)[2] - x) * m
            @test abs(u[i, 1] - expect) ≤ 1e3 * eps(Float64) * max(1, abs(expect))
        end
    end
end

"""
The sums of the magnitudes of the terms of `fixed_boundary_field`'s `u`, `v` and `w` at the top of
the slab, `t̂ = 1`, at one node: the scale of the rounding of each of the three sums.
"""
function fixed_boundary_top_scale(problem, a, φ0, φ1, Θ, x, h)
    xa, xb = xspan(problem)
    span = xb - xa
    ŝ = (x - xa) / span
    bump = (x - xa) * (xb - x)
    slope = xa + xb - 2x
    p = parameters(problem)
    at0 = problem.bcs_function(0.0, p)
    at1 = problem.bcs_function(h, p)
    ga0, gb0 = at0.left.u[1], at0.right.u[1]
    ga1, gb1 = at1.left.u[1], at1.right.u[1]
    dga = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).left.u[1], h)
    dgb = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).right.u[1], h)
    level(φ, ga_, gb_) = begin
        m, mŝ = zero(eltype(φ)), zero(eltype(φ))
        for i in 1:a.Sx
            t = tanh(φ[i] * ŝ + φ[a.Sx + i])
            m += abs(φ[2a.Sx + i] * t)
            mŝ += abs(φ[2a.Sx + i] * φ[i] * (1 - t^2))
        end
        (abs((1 - ŝ) * ga_) + abs(ŝ * gb_) + bump * m,
            (abs(ga_) + abs(gb_)) / span + abs(slope) * m + bump * mŝ / span)
    end
    n0, _ = level(φ0, ga0, gb0)
    n1, n1x = level(φ1, ga1, gb1)
    ψ = zero(eltype(Θ))
    for k in 1:a.St
        α, β, γ, _ = M.bubble_unit(a, Θ, k)
        ψ += abs(Θ[3a.St + k] * tanh(α + β * ŝ + γ))
    end
    lift = (1 - ŝ) * (abs(h * dga) + abs(ga0) + abs(ga1)) +
           ŝ * (abs(h * dgb) + abs(gb0) + abs(gb1))
    return n1, (n1 + n0 + lift + bump * ψ) / h, n1x
end

@testset "side_derivative and FixedBoundaryNetwork residual! allocations and edge cases" begin
    alloc_barrier(f::F, args::A) where {F, A} = (f(args...); @allocated f(args...))
    for T in (Float64, Float32)
        # side_derivative accuracy, element type, hostile inputs, and zero heap allocation
        sin2(τ) = sin(T(2) * τ)
        exp3(τ) = exp(T(-3) * τ)
        zero_fn(τ) = zero(T)
        for t in (zero(T), -zero(T), T(0.3), T(3e-8), T(3e8))
            ds = M.side_derivative(sin2, t)
            @test typeof(ds) === T
            # the dual's partial is the product `2 cos(2t)` the reference computes, up to its
            # rounding; worst measured 0 eps(T) relative, Float32 and Float64
            @test isapprox(ds, T(2) * cos(T(2) * t); rtol = 8 * eps(T))
            dz = M.side_derivative(zero_fn, t)
            @test typeof(dz) === T
            @test iszero(dz)
        end
        # the derivative 128 eps(T) late, 175 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(sin2, T(0.3) + 128 * eps(T)),
            T(2) * cos(T(2) * T(0.3)); rtol = 8 * eps(T))
        de = M.side_derivative(exp3, T(0.4))
        @test typeof(de) === T
        # the dual's partial is the product `-3 exp(-3t)` the reference computes, up to its
        # rounding; worst measured 0 eps(T) relative, Float32 and Float64
        @test isapprox(de, T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        # the derivative 64 eps(T) late, 191 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(exp3, T(0.4) + 64 * eps(T)),
            T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        @test isnan(M.side_derivative(sin2, T(NaN)))
        if Base.JLOptions().check_bounds != 1
            @test alloc_barrier(collect, (T[one(T)],)) > 0
            @test alloc_barrier(M.side_derivative, (sin2, T(0.3))) == 0
            @test alloc_barrier(M.side_derivative, (zero_fn, T(0.3))) == 0
        end

        # FixedBoundaryNetwork residual! in both forms: 0 B warm allocation, NaN propagation,
        # 3e±8 scales, element-type preservation, and full top_values! (u, v, w) agreement
        problem = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T)))
        p = parameters(problem)
        h = timestep(problem)
        for form in (:abg, :tsr)
            a = fixed_boundary_ansatz(T; form = form)
            method = SpaceTimeGalerkin(a, FixedBoundary())
            int = GeometricIntegrator(problem, method)
            c = cache(int)
            solution = GeometricSolution(problem)
            solstep = solutionstep(int, solution[0])
            reset!(solstep, timesteps(solution)[1])
            M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
            M.initial_guess!(current(solstep), nothing, p, int)
            x0 = copy(c.x)
            b = zeros(T, length(x0))
            M.residual!(b, x0, nothing, p, int)
            @test eltype(b) === T
            @test all(isfinite, b)
            if Base.JLOptions().check_bounds != 1
                @test alloc_barrier(M.residual!, (b, x0, nothing, p, int)) == 0
            end

            # NaN and Inf propagate into residual!
            x_nan = copy(x0)
            x_nan[end] = T(NaN)
            b_nan = zeros(T, length(x0))
            M.residual!(b_nan, x_nan, nothing, p, int)
            @test any(isnan, b_nan)
            x_inf = copy(x0)
            x_inf[end] = T(Inf)
            b_inf = zeros(T, length(x0))
            M.residual!(b_inf, x_inf, nothing, p, int)
            @test any(!isfinite, b_inf)

            # 3e-8 and 3e8 scaled output weights remain finite and match ForwardDiff action oracle
            oracle = ActionOracle(problem, method; block = c.ansatz)
            datum = (; phi = copy(c.coupling.phi), momentum = copy(c.coupling.momentum),
                start = c.coupling.start)
            nnodes = length(a.tabulation.tnode) * length(a.tabulation.xnode)
            for scale_val in (T(3e-8), T(3e8))
                x_s = copy(x0)
                x_s[(end - a.St + 1):end] .= scale_val .* T[1, -0.7, 0.5, -0.3]
                b_s = zeros(T, length(x0))
                M.residual!(b_s, x_s, nothing, p, int)
                ∇S = oracle_residual(oracle, datum, x_s)
                @test eltype(b_s) === T
                @test all(isfinite, b_s)
                # rounding of each entry's sum over the slab's `nnodes = 36` quadrature nodes,
                # whose terms' magnitudes sum to at most 1.7 maximum(abs, ∇S) here; worst
                # measured 2.4 eps(T) times maximum(abs, ∇S), Float32 and Float64, both forms
                @test maximum(abs, b_s - ∇S) ≤ nnodes * eps(T) * maximum(abs, ∇S)
                # the oracle at every parameter 128 eps(T) relative off, 7 to 150 bounds away,
                # fails the bound
                ∇S_off = oracle_residual(oracle, datum, x_s .* (1 + 128 * eps(T)))
                @test !(maximum(abs, b_s - ∇S_off) ≤ nnodes * eps(T) * maximum(abs, ∇S))
            end

            # top_values! agrees on all three outputs (u, v, w) including -bump * ψ in v
            x_nonzero = copy(x0)
            x_nonzero[(2 * a.Sx + 1):(3 * a.Sx)] .+= T(0.2)
            x_nonzero[(end - a.St + 1):end] .= T[0.3, -0.2, 0.4, -0.1]
            M.residual!(b, x_nonzero, nothing, p, int)
            ev = M.output_evaluation(c.ansatz)
            utop, vtop, wtop = (zeros(T, length(ev.points), 1) for _ in 1:3)
            M.top_values!(utop, vtop, wtop, c.ansatz, ev, h)
            φ0 = copy(c.coupling.phi)
            φ1 = copy(c.ansatz.params[1:M.nspatial(a)])
            Θ = copy(M.bubble_parameters(c.ansatz))
            # the field of the solved level's output weights 512 eps(T) relative off
            φ1_off = copy(φ1)
            φ1_off[(2a.Sx + 1):end] .*= 1 + 512 * eps(T)
            off = [fixed_boundary_field(problem, a, φ0, φ1_off, Θ, one(T), xi, h)
                   for xi in ev.points]
            scales = [fixed_boundary_top_scale(problem, a, φ0, φ1, Θ, xi, h)
                      for xi in ev.points]
            for (i, xi) in enumerate(ev.points)
                eu, ev_ref, ew = fixed_boundary_field(problem, a, φ0, φ1, Θ, one(T), xi, h)
                su, sv, sw = scales[i]
                # top_values! sums the terms of the formula in another order, so each output
                # agrees up to the rounding of its terms' magnitudes; worst measured 0 eps(T)
                # times su and sw and 0.2 eps(T) times sv, Float32 and Float64, both forms
                @test abs(utop[i, 1] - eu) ≤ 8 * eps(T) * su
                @test abs(vtop[i, 1] - ev_ref) ≤ 8 * eps(T) * sv
                @test abs(wtop[i, 1] - ew) ≤ 8 * eps(T) * sw
            end
            # the off field, 20 to 60 bounds away at its worst node, fails each bound
            @test !all(i -> abs(utop[i, 1] - off[i][1]) ≤ 8 * eps(T) * scales[i][1],
                eachindex(ev.points))
            @test !all(i -> abs(vtop[i, 1] - off[i][2]) ≤ 8 * eps(T) * scales[i][2],
                eachindex(ev.points))
            @test !all(i -> abs(wtop[i, 1] - off[i][3]) ≤ 8 * eps(T) * scales[i][3],
                eachindex(ev.points))
            @test eltype(utop) === T && eltype(vtop) === T && eltype(wtop) === T
        end
    end
end
