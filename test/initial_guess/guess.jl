using GeometricBase
using GeometricIntegratorsBase
using MultisymplecticIntegrators
using SimpleSplines
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")
include("../helpers/reference_values.jl")

const M = MultisymplecticIntegrators

"""
An ansatz that is not linear in its coefficients: it stands in for any such ansatz, whose
`Projection()` must be refused.
"""
struct NonlinearFixtureAnsatz <: SpaceTimeAnsatz end

"""
The fit method the fixture ansatz gives an unnamed [`FitTo`](@ref): a stand-in for the network fits
of the later parts, and not a `Projection()`.
"""
struct FixtureFit <: SlabFitMethod end

M.default_fit(::NonlinearFixtureAnsatz) = FixtureFit()

struct ZeroBasedArray3{T} <: AbstractArray{T, 3}
    data::Array{T, 3}
end
Base.size(a::ZeroBasedArray3) = size(a.data)
Base.axes(a::ZeroBasedArray3) = map(n -> 0:(n - 1), size(a.data))
Base.getindex(a::ZeroBasedArray3, i::Int, j::Int, k::Int) = a.data[i + 1, j + 1, k + 1]
function Base.setindex!(a::ZeroBasedArray3, v, i::Int, j::Int, k::Int)
    return (a.data[i + 1, j + 1, k + 1] = v)
end

"""The minimum-of-5 warm allocation of one extrapolation of the previous slab."""
function extrapolation_allocations(sample, c, ansatz, problem)
    return min_allocated(M.evaluate!, sample, PreviousSlab(), c, ansatz, problem, nothing)
end

function guess_run(::Type{T}, guess; timestep = T(0.05), xstep = T(0.05),
        problem = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = timestep,
            xstep = xstep)) where {T}
    ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
        xspan = (zero(T), one(T)), n = 3)
    method = SpaceTimeGalerkin(ansatz, CoefficientRestriction(); initial_guess = guess)
    int = GeometricIntegrator(problem, method)
    return int, integrate(int)
end

@testset "Initial guess" begin
    @testset "A4a every option converges to the same solution" for T in (Float64, Float32)
        options = [Continuation(), FitTo(InitialCondition()), FitTo(PreviousSlab()),
            FitTo(ExactSolution()),
            FitTo(TargetFunction((t, x, p) -> Wave.solution_u(t, x, p)))]
        solutions = Vector{Vector{T}}()
        initial_residuals = Vector{Vector{T}}()
        for option in options
            int, result = guess_run(T, option)
            c = cache(int)
            @test length(c.iterations) == 5
            @test length(c.initial_residuals) == 5
            @test all(≥(1), c.iterations)
            @test all(r -> isfinite(r) && r ≥ zero(T), c.initial_residuals)
            push!(solutions, result.solution.u[end])
            push!(initial_residuals, copy(c.initial_residuals))
        end
        for solution in solutions[2:end]
            @test maximum(abs.(solution .- solutions[1])) ≤
                  T(100) * newton_tolerance(T, SOLVER_OPTIONS)
        end
        # The residual is linear, so every guess converges in one iteration and only `r₀` tells a
        # target at the right time from a wrong one: the two exact targets start below
        # `Continuation()` at every step, and a target shifted by one step starts above it.
        for exact in initial_residuals[4:5]
            @test all(exact .< initial_residuals[1])
        end
    end

    @testset "A6b the tolerance helper reads the oracle" for T in (Float64, Float32)
        # the oracle's own field, carried to `T` as the same number of `eps(T)`
        @test newton_tolerance(T, SOLVER_OPTIONS) / eps(T) ==
              T(SOLVER_OPTIONS.f_abstol / eps(Float64))
        @test typeof(newton_tolerance(T, SOLVER_OPTIONS)) === T
        # the one-field options the clause names are read as they stand, not as the oracle's value
        @test newton_tolerance(T, (; f_abstol = 16 * eps(Float64))) == T(16) * eps(T)
    end
    # in `Float64`, where the oracle's entry is a whole number of `eps`, the helper returns it
    @test newton_tolerance(Float64, SOLVER_OPTIONS) === SOLVER_OPTIONS.f_abstol

    @testset "A4c the continuation's guess and the extrapolation's value" for T in (Float64, Float32)
        continuation, _ = guess_run(T, Continuation())
        initial, _ = guess_run(T, FitTo(InitialCondition()))
        rc = cache(continuation).initial_residuals
        ri = cache(initial).initial_residuals
        @test length(rc) == 5
        @test length(ri) == 5
        # the carried top row is the better guess from the second step on
        for n in 2:5
            @test rc[n] < ri[n]
        end
        # the extrapolation is the polynomial piece of the top time cell, about its top
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (3, 20),
            xspan = (zero(T), one(T)), n = 3)
        problem = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
            xstep = T(0.05))
        c = cache(GeometricIntegrator(problem,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                initial_guess = FitTo(PreviousSlab()))))
        field(t̂, x) = (one(T) + t̂ + t̂^2) * x * (one(T) - x)
        c.ansatz.coeffs[:, :, 1] .= SimpleSplines.l2_projection(quadrature(ansatz),
            p -> field(p[1], p[2]))
        c.steps = ncells(ansatz)[1]
        qt = M.nquadrature(c.ansatz.tabulation.time)
        qx = M.nquadrature(c.ansatz.tabulation.space)
        sample = Array{T, 3}(undef, qt, qx, 1)
        M.evaluate!(sample, PreviousSlab(), c, ansatz, problem, nothing)
        xq = space_quadrature_nodes(ansatz)
        tn = c.ansatz.tabulation.time.node
        top = c.ansatz.top_derivatives
        # The extrapolation evaluates the top time cell's polynomial beyond its end, at t̂ = 1 + δ,
        # so an error in the coefficients reaches the sample multiplied by the growth
        # `G = max_δ Σ_a |b_a(1 + δ)|` of that cell's time basis; the space basis sums to one. The
        # projection leaves about 10 eps(T) max|c| of rounding in the coefficients, and
        # max|c| < max|sample| / 2 for this field, which grows in t̂: at most 5 G eps(T) max|sample|.
        # The bound 8 G eps(T) max|sample| covers that and the rounding of the Taylor sum.
        growth = maximum(tn) do δ
            sum(axes(top, 1)) do a
                abs(sum(top[a, k + 1] * δ^k / factorial(k) for k in 0:(size(top, 2) - 1)))
            end
        end
        @test 2 * maximum(abs, c.ansatz.coeffs) < maximum(abs, sample)
        scale = 8 * growth * eps(T) * maximum(abs, sample)
        for q in 1:qt, r in 1:qx

            u = one(T) + tn[q]
            @test abs(sample[q, r, 1] - field(u, xq[r])) ≤ scale
        end
    end

    # The extrapolation reads the time basis at the top of the slab from a table the cache builds
    # once, and expands into a buffer of the cache: a call after the first step allocates nothing
    # that grows with the slab, where an expansion allocated per call is `nx · D · (order + 1)`
    # floats.
    @testset "A4e the extrapolation allocates nothing, D = $D" for D in (1, 2)
        T = Float64
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (3, 20),
            xspan = (zero(T), one(T)), n = 3)
        make = D == 1 ? Wave.problem : VectorWave.problem
        problem = make(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
            xstep = T(0.05))
        c = cache(GeometricIntegrator(problem,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                initial_guess = FitTo(PreviousSlab()))))
        c.ansatz.coeffs .= reshape(
            range(-one(T), one(T); length = length(c.ansatz.coeffs)),
            size(c.ansatz.coeffs))
        c.steps = 1
        qt = M.nquadrature(c.ansatz.tabulation.time)
        qx = M.nquadrature(c.ansatz.tabulation.space)
        sample = Array{T, 3}(undef, qt, qx, D)
        @test extrapolation_allocations(sample, c, ansatz, problem) ≤ 64
        @test all(isfinite, sample)
        @test any(!iszero, sample)
    end

    @testset "A4d the three roles fail at construction" begin
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0), n = 3)
        galerkin(guess) = SpaceTimeGalerkin(ansatz, CoefficientRestriction();
            initial_guess = guess)
        targets = (InitialCondition(), PreviousSlab(), ExactSolution(),
            TargetFunction((t, x, p) -> 0.0))
        # the roles are disjoint abstract types
        for target in targets
            @test target isa SlabTarget
            @test !(target isa SlabInitialGuess)
            @test !(target isa SlabFitMethod)
        end
        @test Projection() isa SlabFitMethod
        @test !(Projection() isa SlabInitialGuess)
        @test !(Projection() isa SlabTarget)
        @test Continuation() isa SlabInitialGuess
        @test FitTo(InitialCondition()) isa SlabInitialGuess
        # a target or a fit method is no guess
        for wrong in (targets..., Projection())
            @test_throws TypeError galerkin(wrong)
        end
        # a guess or a fit method is no target
        @test_throws MethodError FitTo(Continuation())
        @test_throws MethodError FitTo(FitTo(InitialCondition()))
        @test_throws MethodError FitTo(Projection())
        # a guess or a target is no fit method
        for wrong in (Continuation(), InitialCondition(), FitTo(InitialCondition()))
            @test_throws TypeError FitTo(InitialCondition(); method = wrong)
        end
        # the valid forms still build
        @test galerkin(Continuation()) isa SpaceTimeGalerkin
        @test galerkin(FitTo(PreviousSlab(); method = Projection())) isa SpaceTimeGalerkin
    end

    @testset "A4b the two refusals and the element type of a target" begin
        T = Float64
        plain = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05))
        without_exact = LagrangianPDEProblem(plain.density; D = 1,
            ics_function = plain.ics_function, bcs_function = plain.bcs_function,
            timespan = plain.timespan, timestep = plain.timestep, xspan = plain.xspan,
            xstep = plain.xstep, params = plain.params)
        @test without_exact.solutions === nothing
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (1, 20),
            xspan = (zero(T), one(T)), n = 3)
        exact_message = "FitTo(ExactSolution()) needs a problem with an exact solution; " *
                        "this problem has solutions = nothing"
        @test_throws ArgumentError(exact_message) GeometricIntegrator(without_exact,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                initial_guess = FitTo(ExactSolution())))
        # the projection's refusal names the reason: an ansatz that is not linear in its
        # coefficients. The fit is named, because the fixture's own default fit method is not a
        # `Projection()`. The fixture has no block of the slab cache either, so the assertion names
        # the message rather than the type alone.
        @test M.fit_method(FitTo(InitialCondition()), NonlinearFixtureAnsatz()) isa
              FixtureFit
        @test M.fit_method(FitTo(InitialCondition()), ansatz) isa Projection
        @test M.fit_method(FitTo(InitialCondition(); method = Projection()), ansatz) isa
              Projection
        projection_message = "Projection() needs an ansatz that is linear in its coefficients; " *
                             "NonlinearFixtureAnsatz is not"
        nonlinear = SpaceTimeGalerkin(NonlinearFixtureAnsatz(), CoefficientRestriction();
            initial_guess = FitTo(InitialCondition(); method = Projection()))
        @test_throws ArgumentError(projection_message) GeometricIntegrator(plain, nonlinear)
        # the control: the fixture's own default fit is no projection, so the same construction
        # passes its check
        @test M.check_method(plain,
            SpaceTimeGalerkin(NonlinearFixtureAnsatz(), CoefficientRestriction();
                initial_guess = FitTo(InitialCondition()))) === nothing
        # a target that returns another element type gives the problem's element type
        small = Float32
        int, result = guess_run(small,
            FitTo(TargetFunction((t, x, p) -> Float64(Wave.solution_u(Float64(t), Float64(x), p))));
            timestep = small(0.05), xstep = small(0.05))
        @test eltype(cache(int).x) === small
        assert_no_upcast(cache(int).ansatz.coeffs, small)
        assert_no_upcast(result.solution.u, small)
        # a target is evaluated in physical time: the step that ends at `t = 0.1` starts at
        # `t = 0.05`, so the sample of `f(t, x) = t` is `0.05 + 0.05 t̂`
        c = cache(GeometricIntegrator(plain,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction())))
        qt, qx = M.nquadrature(c.ansatz.tabulation.time),
        M.nquadrature(c.ansatz.tabulation.space)
        sample = Array{T, 3}(undef, qt, qx, 1)
        M.target_values!(
            sample, (t, x, p) -> t, c.ansatz.tabulation, ansatz, plain, (t = T(0.1),))
        for q in 1:qt, r in 1:qx

            @test abs(sample[q, r, 1] -
                      (T(0.05) + T(0.05) * c.ansatz.tabulation.time.node[q])) ≤
                  tolerance(T)
        end
    end

    @testset "A4f PreviousSlab extrapolation agrees with direct Taylor expansion" for T in (
            Float64, Float32),
        deg in (1, 2, 3), D in (1, 2)
        ansatz = TensorBSplineAnsatz(degree = deg, ncells = (2, 8),
            xspan = (zero(T), one(T)), n = deg + 1)
        make = D == 1 ? Wave.problem : VectorWave.problem
        problem = make(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05))
        c = cache(GeometricIntegrator(problem,
            SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                initial_guess = FitTo(PreviousSlab()))))
        c.ansatz.coeffs .= reshape(
            T.(range(-1, 1; length = length(c.ansatz.coeffs))),
            size(c.ansatz.coeffs))
        c.steps = 1
        t = c.ansatz.tabulation.time
        x = c.ansatz.tabulation.space
        qt, qx = M.nquadrature(t), M.nquadrature(x)
        sample = fill(T(NaN), qt, qx, D)
        M.evaluate!(sample, PreviousSlab(), c, ansatz, problem, nothing)
        @test eltype(sample) === T
        # independent direct Taylor expansion
        top = c.ansatz.top_derivatives
        nt = M.ntime_functions(ansatz)
        expected = zeros(T, qt, qx, D)
        for q in 1:qt, r in 1:qx, d in 1:D
            δ = t.node[q]
            val = zero(T)
            for l in axes(x.index, 2)
                j = x.index[r, l]
                j == 0 && continue
                poly = zero(T)
                for k in 0:deg
                    dk = sum(c.ansatz.coeffs[a, j, d] * top[a, k + 1] for a in 1:nt)
                    poly += dk * δ^k / T(factorial(k))
                end
                val += poly * x.value[r, l]
            end
            expected[q, r, d] = val
        end
        scale = max(one(T), maximum(abs, expected))
        @test maximum(abs, sample - expected) ≤ 8 * eps(T) * scale
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(collect, sample) > 0
            @test extrapolation_allocations(sample, c, ansatz, problem) == 0
        end
    end

    @testset "FitTo(target, Projection()) under default reduced time rule" begin
        for T in (Float64, Float32), p in (1, 2), nt_cells in (1, 2)
            problem = Wave.problem(
                T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
                xstep = T(0.1))
            ansatz = TensorBSplineAnsatz(degree = p, ncells = (nt_cells, 10),
                xspan = (zero(T), one(T)))
            @test M.time_quadrature_order(ansatz) == p
            options = (
                Continuation(),
                FitTo(InitialCondition(); method = Projection()),
                FitTo(PreviousSlab(); method = Projection()),
                FitTo(ExactSolution(); method = Projection()),
                FitTo(TargetFunction((t, x, pr) -> Wave.solution_u(t, x, pr));
                    method = Projection()))
            sols = Vector{Vector{T}}()
            init_res = Vector{Vector{T}}()
            for opt in options
                int = GeometricIntegrator(
                    problem, SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                        initial_guess = opt))
                result = integrate(int)
                @test all(result.stats.converged)
                @test datatype(result.solution) === T
                assert_no_upcast(result.solution.u, T)
                push!(sols, collect(result.solution.u[end]))
                push!(init_res, copy(cache(int).initial_residuals))
            end
            for sol in sols[2:end]
                @test maximum(abs, sol .- sols[1]) ≤
                      T(100) * newton_tolerance(T, SOLVER_OPTIONS)
            end
            # ExactSolution and TargetFunction must start strictly below Continuation at every step
            for r_exact in init_res[4:5]
                @test all(r_exact .< init_res[1])
            end

            # evaluate!(sample, target, ...) fills every row at both interior and full-rank sizes
            c = cache(GeometricIntegrator(problem,
                SpaceTimeGalerkin(ansatz, CoefficientRestriction();
                    initial_guess = FitTo(PreviousSlab()))))
            c.ansatz.coeffs .= reshape(
                T.(range(-1, 1; length = length(c.ansatz.coeffs))),
                size(c.ansatz.coeffs))
            c.steps = 1
            x_tab = c.ansatz.tabulation.space
            t_int = c.ansatz.tabulation.time
            t_bnd = M.boundary_time_tabulation(c.ansatz)
            qx = M.nquadrature(x_tab)
            qt_int = M.nquadrature(t_int)
            qt_full = M.nquadrature(t_bnd)
            @test qt_int == nt_cells * p
            @test qt_full == nt_cells * (p + 1)

            sol_state = (t = T(0.1),)
            t0 = M.slab_start(problem, sol_state)
            h = GeometricBase.timestep(problem)
            pr = parameters(problem)
            tf_target = TargetFunction((t, x, params) -> Wave.solution_u(t, x, params))
            nt = M.ntime_functions(ansatz)
            top = c.ansatz.top_derivatives
            for (qt_sz, t_tab) in ((qt_int, t_int), (qt_full, t_bnd))
                # ExactSolution and TargetFunction fill every entry at t_tab.node
                expected_u = Array{T, 3}(undef, qt_sz, qx, 1)
                for q in 1:qt_sz, r in 1:qx

                    expected_u[q, r, 1] = T(Wave.solution_u(
                        t0 + h * t_tab.node[q], x_tab.node[r], pr))
                end
                scale_u = max(one(T), maximum(abs, expected_u))
                for target in (ExactSolution(), tf_target)
                    sample = fill(T(NaN), qt_sz, qx, 1)
                    M.evaluate!(sample, target, c, ansatz, problem, sol_state)
                    @test all(isfinite, sample)
                    assert_no_upcast(sample, T)
                    @test maximum(abs, sample .- expected_u) ≤ 8 * eps(T) * scale_u
                end

                # PreviousSlab matches direct Taylor expansion and stays allocation-free
                sample_ps = fill(T(NaN), qt_sz, qx, 1)
                M.evaluate!(sample_ps, PreviousSlab(), c, ansatz, problem, nothing)
                @test all(isfinite, sample_ps)
                assert_no_upcast(sample_ps, T)
                expected_ps = zeros(T, qt_sz, qx, 1)
                for q in 1:qt_sz, r in 1:qx

                    δ = t_tab.node[q]
                    val = zero(T)
                    for l in axes(x_tab.index, 2)
                        j = x_tab.index[r, l]
                        j == 0 && continue
                        poly = zero(T)
                        for k in 0:p
                            dk = sum(c.ansatz.coeffs[a, j, 1] * top[a, k + 1] for a in 1:nt)
                            poly += dk * δ^k / T(factorial(k))
                        end
                        val += poly * x_tab.value[r, l]
                    end
                    expected_ps[q, r, 1] = val
                end
                scale_ps = max(one(T), maximum(abs, expected_ps))
                @test maximum(abs, sample_ps .- expected_ps) ≤ 8 * eps(T) * scale_ps
                # skipped where a run forces --check-bounds=yes
                if Base.JLOptions().check_bounds != 1
                    @test extrapolation_allocations(sample_ps, c, ansatz, problem) == 0
                end
            end

            # Wrong row, column, or component count throws DimensionMismatch without mutating state
            fill!(c.ansatz.top_expansion, T(-99))
            saved_te = copy(c.ansatz.top_expansion)
            @test_throws r"^DimensionMismatch: sample has \d+ time rows" M.evaluate!(
                zeros(T, qt_full + 1, qx, 1), PreviousSlab(), c, ansatz, problem, nothing)
            @test c.ansatz.top_expansion == saved_te
            @test_throws r"^DimensionMismatch: sample has \d+ space columns" M.evaluate!(
                zeros(T, qt_full, qx + 1, 1), PreviousSlab(), c, ansatz, problem, nothing)
            @test c.ansatz.top_expansion == saved_te
            @test_throws r"^DimensionMismatch: sample has \d+ components" M.evaluate!(
                zeros(T, qt_full, qx, 2), PreviousSlab(), c, ansatz, problem, nothing)
            @test c.ansatz.top_expansion == saved_te
            zb_ps = ZeroBasedArray3(fill(T(-7), qt_full, qx, 1))
            @test_throws r"^ArgumentError: offset arrays are not supported" M.evaluate!(
                zb_ps, PreviousSlab(), c, ansatz, problem, nothing)
            @test c.ansatz.top_expansion == saved_te
            @test all(==(T(-7)), zb_ps.data)

            for target in (ExactSolution(), tf_target)
                bad_t = fill(T(-7), qt_full + 1, qx, 1)
                @test_throws r"^DimensionMismatch: sample has \d+ time rows" M.evaluate!(
                    bad_t, target, c, ansatz, problem, sol_state)
                @test all(==(T(-7)), bad_t)
                bad_x = fill(T(-7), qt_full, qx + 1, 1)
                @test_throws r"^DimensionMismatch: sample has size" M.evaluate!(
                    bad_x, target, c, ansatz, problem, sol_state)
                @test all(==(T(-7)), bad_x)
                bad_d = fill(T(-7), qt_full, qx, 2)
                @test_throws r"^DimensionMismatch: sample has size" M.evaluate!(
                    bad_d, target, c, ansatz, problem, sol_state)
                @test all(==(T(-7)), bad_d)
                zb_t = ZeroBasedArray3(fill(T(-7), qt_full, qx, 1))
                @test_throws r"^ArgumentError: offset arrays are not supported" M.evaluate!(
                    zb_t, target, c, ansatz, problem, sol_state)
                @test all(==(T(-7)), zb_t.data)
            end

            # InitialCondition() and step-0 PreviousSlab() enforce 1-based indexing and size checks
            c.steps = 0
            for target in (InitialCondition(), PreviousSlab())
                bad_t = fill(T(-7), qt_full + 1, qx, 1)
                @test_throws r"^DimensionMismatch: sample has \d+ time rows" M.evaluate!(
                    bad_t, target, c, ansatz, problem, nothing)
                @test all(==(T(-7)), bad_t)
                bad_x = fill(T(-7), qt_full, qx + 1, 1)
                @test_throws r"^DimensionMismatch: sample has \d+ space columns" M.evaluate!(
                    bad_x, target, c, ansatz, problem, nothing)
                @test all(==(T(-7)), bad_x)
                bad_d = fill(T(-7), qt_full, qx, 2)
                @test_throws r"^DimensionMismatch: sample has \d+ components" M.evaluate!(
                    bad_d, target, c, ansatz, problem, nothing)
                @test all(==(T(-7)), bad_d)
                zb_ic = ZeroBasedArray3(fill(T(-7), qt_full, qx, 1))
                @test_throws r"^ArgumentError: offset arrays are not supported" M.evaluate!(
                    zb_ic, target, c, ansatz, problem, nothing)
                @test all(==(T(-7)), zb_ic.data)
            end
        end
    end
end
