# The fixed-boundary coupling: the two types and their pair; the momentum, the side data, the solves
# and their tolerances over one or two steps; the runs, the continuation, the predictor, the bubble
# fit, the element type, the two charts and a failed step; the family's rows. One of the files of
# `test/couplings/fixed_boundary*.jl`, which share `test/helpers/fixed_boundary_setup.jl`.
using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
import GeometricSolvers
using LinearAlgebra: BLAS, ColumnNorm, diag, norm, qr
using MultisymplecticIntegrators
using Random
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, integrate!, reset!,
                                 solutionstep, solver
import GeometricBase: ntime, timesteps

include("../helpers/problem_generator.jl")
include("../helpers/action_oracle.jl")
include("../helpers/testsetup.jl")
# The registry of the scripts and no part of the package: the family's rows are built here.
include(joinpath(@__DIR__, "..", "..", "scripts", "experiments.jl"))
include("../helpers/fixed_boundary_setup.jl")
include("../helpers/step_allocations.jl")

# The family's default solver, which the dead branch of the registry names too: GeometricSolvers'
# `Newton` with the truncated SVD, which the family's `initsolver` cuts at `fixed_boundary_qr_cut`,
# and the dogleg trust region.
const FAMILY_NEWTON = GeometricSolvers.Newton(;
    linsolve = GeometricSolvers.SVDFactorization(),
    globalization = GeometricSolvers.DogLeg())

# ---- FB0 -----------------------------------------------------------------------------

@testset "FB0 the two types and their pair" begin
    problem = PROBLEMS[:wave]()
    a = FixedBoundaryNetwork(Sx = 4, St = 4, xspan = (0.0, 1.0))
    @test FixedBoundary() isa SlabCoupling
    @test a isa SpaceTimeAnsatz
    @test (M.nspatial(a), M.nbubble(a), M.nfree(a)) == (12, 16, 28)
    last_layer = FixedBoundaryNetwork(Sx = 4, St = 4, xspan = (0.0, 1.0), mode = :last_layer)
    @test (M.nspatial(last_layer), length(M.spatial_free(last_layer)),
        M.nfree(last_layer)) == (12, 4, 8)
    # At `D = 2` a level frees `Sx·D` output weights, which are not the first `Sx` of them: the
    # level's parameters are `Sx` weights, `Sx` biases and then `Sx·D` output weights.
    wide = FixedBoundaryNetwork(
        Sx = 8, St = 10, xspan = (0.0, 1.0), mode = :last_layer, D = 2)
    @test M.nspatial(wide) == 2 * 8 + 8 * 2
    @test M.spatial_free(wide) == (2 * 8 + 1):(2 * 8 + 8 * 2)
    @test M.bubble_free(wide) == (3 * 10 + 1):(3 * 10 + 10 * 2)
    @test M.nfree(wide) == 8 * 2 + 10 * 2
    @test M.free_indices(wide) == vcat(collect(17:32), 32 .+ collect(31:50))
    network = NetworkAnsatz(S = 4, xspan = (0.0, 1.0), ncells = (2, 5), degree = 3)
    spline = TensorBSplineAnsatz(degree = 3, ncells = (2, 5), xspan = (0.0, 1.0))
    # `@test_throws` matches its `Regex` against `sprint(showerror, e)`, which prefixes the
    # exception's type, so the anchors hold only when the type is part of the pattern.
    @test_throws r"^ArgumentError: FixedBoundary takes a FixedBoundaryNetwork, got NetworkAnsatz$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(network, FixedBoundary()))
    @test_throws r"^ArgumentError: FixedBoundary takes a FixedBoundaryNetwork, got TensorBSplineAnsatz$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(spline, FixedBoundary()))
    for coupling in (WeakInitialAndBoundaryConditions(), WeakInitialCondition(),
        CoefficientRestriction())
        @test_throws Regex("^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary " *
                           "coupling, got $(nameof(typeof(coupling)))\$") GeometricIntegrator(
            problem, SpaceTimeGalerkin(a, coupling))
    end
    # `HardConstraintLifting` takes a `NetworkAnsatz` or a `TensorBSplineAnsatz` and names those two
    # in its own refusal; a `FixedBoundaryNetwork` is neither, so the refusal that answers is this
    # intersection's.
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary coupling, got HardConstraintLifting$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(a, HardConstraintLifting()))
    method = SpaceTimeGalerkin(a, FixedBoundary())
    int = GeometricIntegrator(problem, method)
    @test default_solver(method) isa GeometricSolvers.Newton
    @test solver(int).method isa GeometricSolvers.Newton
    @test solver(int).method.linsolve isa GeometricSolvers.SVDFactorization
    # Levenberg–Marquardt is the solver a caller names, and the family builds it as its own
    named = GeometricIntegrator(problem, method; solver = LevenbergMarquardt())
    @test solver(named) isa GeometricSolvers.NonlinearSolver
    @test solver(named).method.globalization isa GeometricSolvers.LevenbergMarquardt
    # the `FitTo(Predictor())` guess changes the guess and not the solver
    predicted = SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(Predictor()))
    @test solver(GeometricIntegrator(problem, predicted)).method isa GeometricSolvers.Newton
    @test length(cache(int).x) == 28
    # A `PINNTraining` fit on a fixed-boundary network matches the network's refusal for any fit
    # method and `PINNTraining`'s refusal for any ansatz, so it reaches this intersection's.
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork is fitted by BubbleGreedy, got PINNTraining$" M.fit!(
        zeros(1), PINNTraining(epochs = 0), a, nothing, cache(int))
    @test M.coupling_unknowns(FixedBoundary(), a, problem) == 0
    @test M.free_rows(FixedBoundary(), a) == 28
    @test total_free_coefficients(method, problem) == 28
    # A `PreviousSlab` target has no field map for this ansatz, so the guess is refused and the
    # refusal names the target it was given.
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes InitialCondition, ExactSolution, TargetFunction and Predictor as targets, got PreviousSlab$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(PreviousSlab())))
end

# ---- FB3 -----------------------------------------------------------------------------

@testset "FB3 the first momentum and the momentum handed on" begin
    # N6: the datum of a run's first slab — the fit of the level to `u₀`, and `p₀` against the
    # oracle's own integral of the density's momentum, on the free parameters of the mode
    for name in (:wave, :sinegordon), mode in (:all, :last_layer)

        problem = clause_problem(name)
        ansatz = clause_ansatz(problem; mode = mode)
        slab = fixed_slab(problem, ansatz)
        c = cache(slab.int)
        p = parameters(problem)
        # the fit's sup error on the output grid, whose 21 points are `x = 0:0.05:1`
        xs = collect(range(xspan(problem)[1], xspan(problem)[2]; length = 21))
        initial = problem.ics_function(xs, p)
        fitted = [level_network(problem, ansatz, c.coupling.phi, x, 0.0, d)
                  for x in xs, d in 1:ansatz.D]
        @test maximum(abs, fitted .- initial.u) ≤ 1e-5
        # the covector of the mode's own parameters: `Sx·D` under `:last_layer`
        @test length(c.coupling.momentum) == length(M.spatial_free(ansatz))
        nodes, weights = ansatz.tabulation.xnode, ansatz.tabulation.xweight
        ics = problem.ics_function(collect(nodes), p)
        expect = zeros(length(c.coupling.momentum))
        for r in eachindex(nodes)
            g = ForwardDiff.gradient(
                φ -> sum(level_network(problem, ansatz, φ, nodes[r],
                             0.0, d) for d in 1:ansatz.D),
                c.coupling.phi)
            for (k, i) in enumerate(M.spatial_free(ansatz)), d in 1:ansatz.D

                expect[k] += weights[r] *
                             derivative_v(problem.density, ics.u[r, d],
                                 ics.v[r, d], ics.w[r, d], p) * g[i]
            end
        end
        @test all(isfinite, expect)
        @test maximum(abs, c.coupling.momentum - expect) ≤
              100 * eps(Float64) * maximum(abs, expect)
    end
    # N7: the momentum handed on, at the final iterate of a step that is capped at three LM
    # iterations and of one the family's `Newton` takes, unchanged by a further residual
    # evaluation and by a second step
    for solvermethod in (LevenbergMarquardt(), FAMILY_NEWTON)
        problem = clause_problem(:wave; steps = 2)
        ansatz = clause_ansatz(problem)
        method = SpaceTimeGalerkin(ansatz, FixedBoundary(); initial_guess = Continuation())
        int = GeometricIntegrator(problem, method; solver = solvermethod,
            max_iterations = 3)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        c = cache(int)
        p = parameters(problem)
        # A step's own time is the end of the slab it solves — `slab_start` reads one timestep back
        # from it — so a run's first step is placed at `timesteps(solution)[1]`, the first slab's
        # end, as the helper `next_fixed_slab!` places it.
        reset!(solstep, timesteps(solution)[1])
        M.slab_bottom!(c, c.coupling, problem, ansatz, current(solstep))
        datum = fixed_datum(c)
        oracle = ActionOracle(problem, method; block = c.ansatz)
        integrate!(solstep, int)
        solved = copy(c.x)
        handed = copy(c.coupling.p_next)
        solved_level = copy(c.ansatz.params[1:M.nspatial(ansatz)])
        scale = maximum(abs, handed)
        @test all(isfinite, handed)
        @test maximum(abs,
            oracle_momentum(oracle, datum, solved) - handed) ≤ 100 * eps(Float64) * scale
        # a further residual evaluation at another vector rewrites no part of the record — the
        # block's own parameters it does rewrite, which is why the level is read before it
        other = 2 .* rand(MersenneTwister(11), Float64, length(solved)) .- 1
        b = zeros(length(solved))
        M.residual!(b, other, nothing, p, int)
        @test c.coupling.p_next == handed
        # the second slab's datum is that block and that level, exactly
        next_fixed_slab!((; problem, method, int, solution, solstep, ansatz), 2)
        @test c.coupling.momentum == handed
        @test c.coupling.phi == solved_level
    end
end

# ---- FB4 -----------------------------------------------------------------------------

@testset "FB4 the solution carries the side data at every step" begin
    # The state is component-major: component `d`'s `nx` output-grid values start at
    # `(d - 1) * nx + 1`, and the grid's ends are the span's.
    function ends(u, D)
        nx = length(u) ÷ D
        return [(u[(d - 1) * nx + 1], u[d * nx]) for d in 1:D]
    end
    for name in (:wave, :sinegordon), form in (:abg, :tsr)

        problem = clause_problem(name; steps = 3)
        method = SpaceTimeGalerkin(clause_ansatz(problem; form = form), FixedBoundary())
        result = integrate(problem, method; max_iterations = 3)
        @test length(result.traces) == 3
        for n in eachindex(result.stats.converged)
            t = result.solution.t[n]
            bcs = problem.bcs_function(t, parameters(problem))
            scale = max(1, maximum(abs, result.solution.u[n]))
            for (d, (left, right)) in enumerate(ends(result.solution.u[n],
                components(problem)))
                @test abs(left - bcs.left.u[d]) ≤ 8 * eps(Float64) * scale
                @test abs(right - bcs.right.u[d]) ≤ 8 * eps(Float64) * scale
            end
        end
    end
    # The suite's three `:general` entries and one `:symmetric` entry, at the clause's 20 cells: the
    # identity holds at every node of any rule, and the two kinds carry different side data — a
    # `:symmetric` entry's two ends agree and vary in time, a `:general` entry's differ.
    entries = generate_problems(Float64; rng = Xoshiro(SEED))
    legs = vcat([(entry = entries[i], kind = :general) for i in (13, 14, 15)],
        [(entry = entries[9], kind = :symmetric)])
    for leg in legs, form in (:abg, :tsr)

        @test leg.entry.kind === leg.kind
        problem = leg.entry.problem
        method = SpaceTimeGalerkin(clause_ansatz(problem; form = form), FixedBoundary())
        result = integrate(problem, method; max_iterations = 3)
        for n in eachindex(result.stats.converged)
            bcs = problem.bcs_function(result.solution.t[n], parameters(problem))
            scale = max(1, maximum(abs, result.solution.u[n]))
            for (d, (left, right)) in enumerate(ends(result.solution.u[n],
                components(problem)))
                @test abs(left - bcs.left.u[d]) ≤ 8 * eps(Float64) * scale
                @test abs(right - bcs.right.u[d]) ≤ 8 * eps(Float64) * scale
            end
        end
    end
end

# ---- FB5 -----------------------------------------------------------------------------

@testset "FB5 variable projection" begin
    for name in (:wave, :sinegordon), form in (:abg, :tsr)

        problem = name === :wave ?
                  WF.problem(timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05,
            xspan = (0.0, 1.0)) :
                  SG.problem(timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05,
            xspan = (0.0, 1.0))
        ansatz = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = form,
            xspan = (0.0, 1.0), ncells = 20, nq = (6, 4), D = components(problem))
        slab = fixed_slab(problem, ansatz; guess = FitTo(Predictor()),
            solver = LevenbergMarquardt(variable_projection = true), max_iterations = 5)
        int, c = slab.int, cache(slab.int)
        p = parameters(problem)
        slot = length(M.variable_projection_indices(slab.method))
        @test slot == ansatz.St * ansatz.D
        @test M.variable_projection_indices(slab.method) ==
              collect((M.nfree(ansatz) - slot + 1):M.nfree(ansatz))
        projected = M.variable_projection_indices(slab.method)
        oracle = ActionOracle(problem, slab.method; block = c.ansatz)
        datum = fixed_datum(c)
        M.initial_guess!(current(slab.solstep), nothing, p, int)
        θ₀ = copy(c.x)
        # A fixed-boundary guess is a function of the slab's datum alone, so a second application of
        # it writes the same vector; that is what lets the two applications a step makes agree.
        M.initial_guess!(current(slab.solstep), nothing, p, int)
        @test c.x == θ₀
        # the guess is not at a root of the eliminated block's equations: the scale of the
        # oracle's gradient at the projected rows
        g₀ = oracle_residual(oracle, datum, θ₀)
        scale = maximum(abs, view(g₀, projected))
        @test scale ≥ sqrt(eps(Float64))
        # one projected step: its recorded residual is the test's own full-system `‖F‖`
        r₀ = norm(slab_residual(int, θ₀, p))
        integrate!(slab.solstep, int)
        x₁ = copy(c.x)
        @test x₁ != θ₀
        @test c.iterations[end] ≤ 5
        @test abs(c.residuals[end] - norm(slab_residual(int, x₁, p))) ≤
              8 * eps(Float64) * max(1, c.residuals[end])
        @test abs(c.initial_residuals[end] - r₀) ≤ 8 * eps(Float64) * max(1, r₀)
        # after the step, the eliminated block is at a root of its own equations: the oracle's
        # gradient at the projected rows is compared with the larger of `100 eps · scale` and the
        # round-off floor of the oracle's own gradient at the result, read at the projected rows
        floor = maximum(abs, view(oracle_residual(oracle, datum, x₁), projected))
        noise = oracle_floor(oracle, datum, x₁; rows = projected)
        @test noise ≤ 1e6 * eps(Float64) * scale
        @test floor ≤ max(100 * eps(Float64) * scale, noise)
        @info("FB5 the eliminated block after one projected step",
            VERSION, T="Float64", name=name, form=form, scale=scale,
            floor=floor, noise=noise, ratio=Float64(noise/(eps(Float64)*scale)),
            machine=Sys.MACHINE, cpu=Sys.CPU_NAME,
            blas_threads=BLAS.get_num_threads(), check_bounds=Base.JLOptions().check_bounds)
    end
end

# ---- FB6 -----------------------------------------------------------------------------

@testset "FB6 the record of a step under each form and solve" begin
    @test default_solver(SpaceTimeGalerkin(fixed_ansatz(PROBLEMS[:wave]()),
        FixedBoundary())) isa GeometricSolvers.Newton
    for name in (:wave, :sinegordon), form in (:abg, :tsr),
        solve in (:lm, :projected, :newton)
        problem = PROBLEMS[name]()
        a = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = form,
            xspan = xspan(problem), ncells = 20, nq = (6, 4), D = components(problem))
        m = SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(Predictor()))
        solvermethod = if solve === :lm
            LevenbergMarquardt()
        elseif solve === :projected
            LevenbergMarquardt(variable_projection = true)
        else
            FAMILY_NEWTON
        end
        int = GeometricIntegrator(problem, m; solver = solvermethod, max_iterations = 3)
        c = cache(int)
        p = parameters(problem)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        options = solver(int).options
        ns = M.nspatial(a)
        solved = Float64[]
        for n in 1:2
            reset!(solstep, timesteps(solution)[n])
            M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
            # The datum of a later slab is the level the step before it solved, and not whatever
            # the guess of that step left in the block's parameter vector: a run under `integrate!`
            # applies the guess twice, and the second application overwrote that vector.
            n == 2 && @test c.coupling.phi == solved
            # A fixed-boundary guess is a function of the slab's datum alone — the fit and the
            # predictor read the datum, not the block's parameter vector — so the vector measured
            # here is the one the step's own guess writes; FB5 asserts that at the first slab.
            M.initial_guess!(current(solstep), nothing, p, int)
            r₀ = norm(slab_residual(int, c.x, p))
            integrate!(solstep, int)
            r₁ = norm(slab_residual(int, c.x, p))
            @test length(c.iterations) == n
            @test c.iterations[end] ≤ 3
            # the record against the test's own full-system norms, at the guess and at the final one
            @test abs(c.residuals[end] - r₁) ≤ 8 * eps(Float64) * max(1, r₁)
            @test abs(c.initial_residuals[end] - r₀) ≤ 8 * eps(Float64) * max(1, r₀)
            @test isfinite(c.residuals[end]) && isfinite(c.initial_residuals[end])
            @test c.converged[end] == M.step_converged(
                c.residuals[end], c.initial_residuals[end], c.bounds[end], options)
            solved = copy(c.ansatz.params[1:ns])
        end
    end
end

# ---- FB6b ----------------------------------------------------------------------------

# The projected solve of `LevenbergMarquardt(variable_projection = true)`, with an inner solve that
# stops short: one inner Newton step on a decomposition cut at half the largest singular value. The
# inner equations then keep a residual, which the `fnorm` of a `BlockEliminated`, the norm of the
# outer equations alone, leaves out; under the package's own inner solve that residual is many
# orders of magnitude below the outer one, and FB6 cannot tell the two norms apart.
struct TruncatedInner <: GeometricSolvers.NonlinearMethod end

function GeometricIntegratorsBase.initsolver(::TruncatedInner,
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork},
        caches::GeometricIntegratorsBase.CacheDict, p; options...)
    projected = GeometricIntegratorsBase.initsolver(
        LevenbergMarquardt(variable_projection = true), method, caches, p; options...)
    x = GeometricIntegratorsBase.nlsolution(caches)
    T = eltype(x)
    be = projected.prob
    short = GeometricSolvers.BlockEliminated(be.prob, be.inner; inner_eqs = be.inner_eqs,
        inner_method = GeometricSolvers.Newton(;
            linsolve = GeometricSolvers.SVDFactorization(; rtol = T(0.5))),
        inner_options = GeometricSolvers.Options(T; max_iterations = 1))
    return GeometricSolvers.init(short, x, projected.method, p; options = projected.options)
end

@testset "FB6b the record of a projected step whose inner equations keep a residual" begin
    for name in (:wave, :sinegordon), max_iterations in (1, 3)

        problem = PROBLEMS[name]()
        a = FixedBoundaryNetwork(Sx = 8, St = 10, xspan = xspan(problem), ncells = 20,
            nq = (6, 4), D = components(problem))
        m = SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(Predictor()))
        int = GeometricIntegrator(problem, m; solver = TruncatedInner(), max_iterations)
        @test solver(int).prob isa GeometricSolvers.BlockEliminated
        c = cache(int)
        p = parameters(problem)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        status = integrate!(solstep, int)
        r₁ = norm(slab_residual(int, c.x, p))
        # the fixture reaches the case: the inner equations keep most of the residual
        @test status.fnorm < r₁ / 10
        # the record is the whole system's norm at the returned iterate, from `residual!` here
        @test abs(c.residuals[end] - r₁) ≤ 8 * eps(Float64) * max(1, r₁)
        # the solver's iteration count and verdict stay its own
        @test c.iterations[end] == status.iterations
        @test status.code == GeometricSolvers.MAXITERS
        @test c.converged[end] == M.step_converged(
            c.residuals[end], c.initial_residuals[end], c.bounds[end], solver(int).options)
    end
end

# ---- FB7 -----------------------------------------------------------------------------

@testset "FB7 the parts of the LM solves" begin
    f!(b, x) = (b .= atan.(x))

    # the schedule and the cuts of the method of both Levenberg–Marquardt solves
    method = M.lm_method(Float64)
    @test method isa GeometricSolvers.Newton
    lm = method.globalization
    @test lm isa GeometricSolvers.LevenbergMarquardt{Float64}
    @test (lm.μ₀, lm.μ_min, lm.μ_max, lm.μ_decrease, lm.μ_increase) ==
          (1e-6, 1e-15, 1e12, 1 / 3, 4.0)
    @test method.linsolve isa GeometricSolvers.SVDFactorization
    @test method.linsolve.rtol == 0
    @test M.lm_method(Float64; μ₀ = 1e-3).globalization.μ₀ == 1e-3

    # the problem: the joint system, or its block of `projected` eliminated
    joint = GeometricSolvers.NonlinearProblem(M.lm_functions(f!, 2)...)
    @test joint.J !== nothing
    @test M.lm_problem(joint, nothing, Float64) === joint
    # an empty projected block is solved as the joint system
    @test M.lm_problem(joint, Int[], Float64) === joint
    projected = M.lm_problem(joint, [2], Float64)
    @test projected isa GeometricSolvers.BlockEliminated
    @test collect(projected.inner) == [2]
    @test collect(projected.inner_eqs) == [2]
    @test projected.prob.J !== nothing
    @test projected.inner_method isa GeometricSolvers.Newton
    @test projected.inner_method.linsolve.rtol == 1e-12
    # GeometricSolvers' default inner stop, tied to the outer residual: zero inner tolerances
    # chase a round-off floor that a slab residual does not reach, at one Jacobian of the whole
    # slab per inner step (K95)
    @test projected.inner_options === nothing

    # the stops: only the residual test, the cap and `μ > μ_max` end a solve
    o = M.lm_options(Float64; max_iterations = 7, f_abstol = 1e-9, f_reltol = 1e-8)
    @test o isa GeometricSolvers.Options{Float64}
    @test (o.f_abstol, o.f_reltol, o.x_abstol, o.x_reltol, o.g_tol, o.max_iterations,
        o.max_stalls, o.rate_test) == (1e-9, 1e-8, 0.0, 0.0, 0.0, 7, 1, false)
    # a cap below zero takes no step, and a cap past GeometricSolvers' `Int32` count is clamped
    @test M.lm_options(Float64; max_iterations = -1).max_iterations == 0
    @test M.lm_options(Float64; max_iterations = typemax(Int)).max_iterations ==
          typemax(Int32)

    # steps are counted: the undamped first trial from `x = 2` overshoots, so a count of trials
    # would be at least 2 after one step
    F₀ = norm(atan.([2.0, -3.0]))
    @test abs(atan(2.0 - 5 * atan(2.0))) > abs(atan(2.0))
    z, one_step = GeometricSolvers.solve(joint, [2.0, -3.0], method;
        options = M.lm_options(Float64; max_iterations = 1))
    @test one_step.iterations == 1
    @test norm(atan.(z)) < F₀

    # the fits: a least-squares problem run to the cap of steps, every stopping tolerance zero
    fit = M.least_squares_setup([2.0, -3.0], f!, 2; iterations = 400, μ₀ = 1e-3)
    @test fit.problem isa GeometricSolvers.LeastSquaresProblem
    @test fit.problem.J !== nothing
    @test fit.problem.output_length == 2
    @test fit.method isa GeometricSolvers.Newton
    @test fit.method.globalization.μ₀ == 1e-3
    @test fit.method.globalization.μ_min == 1e-12
    @test fit.method.linsolve.rtol == 0
    fo = fit.options
    @test (fo.f_abstol, fo.f_reltol, fo.x_abstol, fo.x_reltol, fo.g_tol, fo.max_iterations,
        fo.max_stalls) == (0.0, 0.0, 0.0, 0.0, 0.0, 400, 1)
    # the fit of `(x − 1, x − 3, 2x)` ends at its least-squares minimum `2/3`
    line!(b, x) = (b[1] = x[1] - 1; b[2] = x[1] - 3; b[3] = 2x[1]; b)
    xl = [0.0]
    @test M.least_squares!(xl, line!, 3) === xl
    @test isapprox(xl[1], 2 / 3; atol = 1e-10)
    @test M.least_squares_setup([0.0], line!, 3).problem.output_length == 3
    # an underdetermined fit, one residual in two unknowns, is padded with a zero row: the
    # problem has two rows, the second of the residual and of the Jacobian zero, and the fit
    # ends at the minimum-norm solution `[0.2, 0.4]` of `x₁ + 2x₂ = 1`
    plane!(b, x) = (b[1] = x[1] + 2x[2] - 1; b)
    under = M.least_squares_setup([0.0, 0.0], plane!, 1)
    @test under.problem.output_length == 2
    ru = under.problem.F(fill(NaN, 2), [0.0, 0.0], nothing)
    @test ru[1] == -1 && ru[2] == 0
    Ju = under.problem.J(fill(NaN, 2, 2), [0.0, 0.0], nothing)
    @test Ju[1, :] == [1.0, 2.0] && Ju[2, :] == [0.0, 0.0]
    @test norm(M.least_squares!([0.0, 0.0], plane!, 1) - [0.2, 0.4]) ≤ 1e-12

    # the fit's cap is clamped as the options' cap
    @test M.least_squares_setup([0.0, 0.0], plane!, 1;
        iterations = typemax(Int)).options.max_iterations == typemax(Int32)
    @test M.least_squares_setup([0.0, 0.0], plane!, 1; iterations = -1).options.max_iterations ==
          0
end

# ---- FB8 -----------------------------------------------------------------------------

@testset "FB8 the affine control in two iterations" begin
    # N13 and N18's third check: the plan's control is `:last_layer` on a linear density, with the
    # spatial hidden layer held at `φ₀`'s fit for the whole run — which is the `Continuation()`
    # guess — and the unknowns `c` and `a`, in both forms and in both element types.
    # `FitTo(Predictor())` is not the control: it moves level 1's hidden layer away from level 0's,
    # and the affine system then has no solution (K50).
    #
    # The slab's Jacobian is rank-deficient, and the part of the initial residual outside its range is
    # a floor that no step removes: on entry 10 of the generated family it is `1.51e-10` of the
    # initial residual at the first slab, and one, two, three and five iterations all end there. The
    # floor is a property of the slab's data, and it moves with the machine's round-off. So each step
    # is held to the larger of the tolerance and ten times its own floor, which a dense pivoted QR of
    # the step's Jacobian measures outside the solver, and the step converges wherever that floor is
    # a tenth of the tolerance or less. The floor itself is bounded by `√f_reltol`: the largest on
    # these slabs is `1.29e-9` at `Float64` and `1.63e-2` at `Float32`, and a residual that has lost
    # its dependence on the unknowns has floor `1`, which would otherwise pass every check here.
    for T in (Float64, Float32), form in (:abg, :tsr)

        linear = [entry.problem
                  for entry in generate_problems(T; rng = Xoshiro(SEED))
                  if entry.potential == 2]
        for (i, problem) in enumerate(vcat([clause_problem(:wave; T = T)], linear))
            ansatz = clause_ansatz(problem; mode = :last_layer, form = form)
            method = SpaceTimeGalerkin(ansatz, FixedBoundary();
                initial_guess = Continuation())
            # the full Newton step, the minimum-norm step of the SVD at the family's cut
            int = GeometricIntegrator(
                problem, method;
                solver = GeometricSolvers.Newton(;
                    linsolve = GeometricSolvers.SVDFactorization()),
                max_iterations = 2, f_reltol = fixed_boundary_f_reltol(T))
            c = cache(int)
            p = parameters(problem)
            solution = GeometricSolution(problem)
            solstep = solutionstep(int, solution[0])
            floors = T[]
            for n in 1:ntime(problem)
                reset!(solstep, timesteps(solution)[n])
                M.slab_bottom!(c, c.coupling, problem, ansatz, current(solstep))
                M.initial_guess!(current(solstep), nothing, p, int)
                push!(floors, residual_floor(int, c.x, p, M.fixed_boundary_qr_cut(T)))
                integrate!(solstep, int)
            end
            ratios = c.residuals ./ c.initial_residuals
            reltol = fixed_boundary_f_reltol(T)
            label = i == 1 ? "wave" : "entry $(i - 1)"
            @info("FB8 the affine control's ratio and floor per step", label, T, form,
                ratios, floors, cpu = Sys.CPU_NAME)
            @testset "$label, $T, $form" begin
                @test length(ratios) == ntime(problem)
                @test all(c.iterations .≤ 2)
                @test all(floors .≤ sqrt(reltol))
                @test all(ratios .≤ max.(reltol, 10 .* floors))
                @test all(c.converged .| (floors .> reltol / 10))
                @test all(c.initial_residuals .≥ T(1 // 100))
            end
        end
    end
    @test fixed_boundary_f_reltol(Float64) == 1e-8
    @test fixed_boundary_f_reltol(Float32) ≥ 1e-8
    @test fixed_boundary_f_reltol(Float32) != Float32(1e-8)
    # N14: a third element type is refused rather than given a tolerance the family never measured,
    # and the refusal names it — matched whole and anchored, as every refusal of this file is.
    @test_throws r"^ArgumentError: the fixed-boundary network has no measured f_reltol at BigFloat; name the tolerance as an option of its own$" fixed_boundary_f_reltol(
        BigFloat)
    # The default GeometricSolvers `Newton` builds at an element type LAPACK does not provide, once
    # the caller names the tolerance; its step at `BigFloat` is K104 in `KNOWN_ISSUES.md`. The
    # option reaches the solver's options unmoved, for the default solver and for
    # Levenberg–Marquardt, and the same build without the tolerance raises the family's refusal.
    big = WF.problem(T = BigFloat, timespan = (big"0.0", big"0.1"), timestep = big"0.05",
        xstep = big"0.05", xspan = (big"0.0", big"1.0"))
    big_method = SpaceTimeGalerkin(fixed_ansatz(big; Sx = 4, St = 4), FixedBoundary())
    big_default = GeometricIntegrator(big, big_method; f_reltol = big"1e-30")
    @test solver(big_default).options isa GeometricSolvers.Options{BigFloat}
    @test solver(big_default).options.f_reltol == big"1e-30"
    big_int = GeometricIntegrator(big, big_method; solver = LevenbergMarquardt(),
        f_reltol = big"1e-30")
    @test eltype(nlsolution(cache(big_int))) === BigFloat
    @test solver(big_int).options.f_reltol == big"1e-30"
    @test_throws r"^ArgumentError: the fixed-boundary network has no measured f_reltol at BigFloat; name the tolerance as an option of its own$" GeometricIntegrator(
        big, big_method; solver = LevenbergMarquardt())
    # the family's rank cut is one value per element type, `1e-12` at `Float64` and `10 eps(T)`
    # for another type
    @test M.fixed_boundary_qr_cut(Float64) == 1e-12
    @test M.fixed_boundary_qr_cut(Float32) == 10 * eps(Float32)
    # the family's default `Newton` takes the SVD at that cut
    for T in (Float64, Float32)
        problemT = clause_problem(:wave; T = T)
        cut = solver(GeometricIntegrator(problemT,
            SpaceTimeGalerkin(fixed_ansatz(problemT), FixedBoundary()))).method.linsolve
        @test cut isa GeometricSolvers.SVDFactorization
        @test cut.rtol == M.fixed_boundary_qr_cut(T)
    end
    problem = PROBLEMS[:wave]()
    int = GeometricIntegrator(problem,
        SpaceTimeGalerkin(fixed_ansatz(problem), FixedBoundary()))
    options = solver(int).options
    @test options.f_abstol == 0
    @test options.f_reltol == fixed_boundary_f_reltol(Float64)
    @test options.max_iterations == 300
end

# ---- N14 -----------------------------------------------------------------------------

@testset "N14 the family's tolerance reaches a GeometricSolvers method" begin
    # N14: outside `Float32`, `default_options` hands the tolerance on unresolved, and the family's
    # `initsolver` fills it in, because `GeometricIntegrator` merges `default_options` before the
    # caller's keywords.
    # Any GeometricSolvers method is solved at the family's options where the caller names none:
    # at `Float64`, `f_abstol = 0` with the measured `f_reltol = 1e-8`; at `Float32`,
    # `f_abstol = 0` with `f_reltol = 0` and `min_iterations = 1`, so that a step converges at its
    # round-off bound; the cap of 300 at both. The caller's own options replace each default on its
    # own, and at `Float64` GeometricSolvers' `min_iterations = 0` holds, since the family names
    # none there.
    abstol = Dict(Float64 => 0.0, Float32 => 0.0f0)
    reltol = Dict(Float64 => 1e-8, Float32 => 0.0f0)
    miniter = Dict(Float64 => 0, Float32 => 1)
    for T in (Float64, Float32),
        s in (nothing, GeometricSolvers.Newton(), GeometricSolvers.Picard(),
            LevenbergMarquardt())

        problem = clause_problem(:wave; T = T)
        method = SpaceTimeGalerkin(fixed_ansatz(problem), FixedBoundary())
        build(; kwargs...) = s === nothing ?
                             GeometricIntegrator(problem, method; kwargs...) :
                             GeometricIntegrator(problem, method; solver = s, kwargs...)
        options = solver(build()).options
        @test options isa GeometricSolvers.Options{T}
        @test options.f_abstol === abstol[T]
        @test options.f_reltol === reltol[T]
        @test options.max_iterations == 300
        @test options.min_iterations == miniter[T]
        named = solver(build(; f_reltol = 1e-6, max_iterations = 40)).options
        @test named.f_reltol == T(1e-6)
        @test named.f_abstol === abstol[T]
        @test named.max_iterations == 40
        named = solver(build(; f_abstol = 1e-4)).options
        @test named.f_abstol == T(1e-4)
        @test named.f_reltol === reltol[T]
    end
    # at an element type the family has not measured, a caller that names the tolerance keeps it ...
    big = WF.problem(T = BigFloat, timespan = (big"0.0", big"0.1"), timestep = big"0.05",
        xstep = big"0.05", xspan = (big"0.0", big"1.0"))
    big_method = SpaceTimeGalerkin(fixed_ansatz(big; Sx = 4, St = 4), FixedBoundary())
    named = GeometricIntegrator(big, big_method; solver = GeometricSolvers.Picard(),
        f_reltol = big"1e-30")
    @test solver(named).options.f_reltol == big"1e-30"
    # ... and a caller that names none is refused with the family's message, whole and anchored,
    # before a solver is built
    @test_throws r"^ArgumentError: the fixed-boundary network has no measured f_reltol at BigFloat; name the tolerance as an option of its own$" GeometricIntegrator(
        big, big_method; solver = GeometricSolvers.Newton())
    # ... and so is a caller that names neither the tolerance nor the solver: the family's default
    # solver resolves the tolerance as every other one does
    @test_throws r"^ArgumentError: the fixed-boundary network has no measured f_reltol at BigFloat; name the tolerance as an option of its own$" GeometricIntegrator(
        big, big_method)
end

@testset "the family's Float32 default run" begin
    # At `f_abstol = 0` and `f_reltol = 0` each step of `Wave` iterates past its first Newton
    # iterate down to its round-off bound.
    problem = clause_problem(:wave; steps = 2, T = Float32)
    method = SpaceTimeGalerkin(clause_ansatz(problem), FixedBoundary())
    result = integrate(problem, method)
    @test result.solution.retcode == GeometricSolutions.ReturnCode.Success
    @test eltype(result.solution.u[2]) === Float32
    @test length(result.stats.residuals) == 2
    @test all(result.stats.converged)
    @test all(≥(2), result.stats.iterations)
    @test all(result.stats.residuals .≤ result.stats.bounds)
    # On data of amplitude `0.8e-4` at a caller's `f_abstol = 8e-5`, the first residual already
    # lies below the tolerance: the family's `min_iterations = 1` still takes one iteration per
    # step, where none would end the step at its guess and record it converged.
    p = WF.default_parameters()
    small = WF.problem(T = Float32,
        params = merge(p, (A1 = p.A1 * 1e-4, B1 = p.B1 * 1e-4)),
        timespan = (0.0f0, 0.1f0), timestep = 0.05f0, xstep = 0.05f0,
        xspan = (0.0f0, 1.0f0))
    result = integrate(small, SpaceTimeGalerkin(clause_ansatz(small), FixedBoundary());
        f_abstol = 8.0f-5)
    @test length(result.stats.residuals) == 2
    @test all(≤(8.0f-5), result.stats.initial_residuals)
    @test all(≥(1), result.stats.iterations)
end

@testset "a Float32 step capped at zero iterations" begin
    # The family's `Float32` minimum of one iteration holds under a positive cap only: a cap of zero
    # takes no step under either solver, as at `Float64`, and so does Levenberg–Marquardt's cap
    # below zero. A caller who names the minimum keeps it, and is refused under a cap of zero.
    problem = clause_problem(:wave; T = Float32)
    method = SpaceTimeGalerkin(clause_ansatz(problem), FixedBoundary())
    build(s; kwargs...) = GeometricIntegrator(problem, method; solver = s, kwargs...)
    for s in (FAMILY_NEWTON, LevenbergMarquardt())
        o = solver(build(s; max_iterations = 0)).options
        @test (o.min_iterations, o.max_iterations) == (0, 0)
        o = solver(build(s; max_iterations = 5)).options
        @test (o.min_iterations, o.max_iterations) == (1, 5)
        @test_throws r"^ArgumentError: max_iterations = 0 is below min_iterations = 1$" build(
            s; max_iterations = 0, min_iterations = 1)
        run = @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (
            :warn, r"^The nonlinear solve did not converge at timestep n=1: ") integrate(build(
            s; max_iterations = 0))
        @test run.stats.iterations == [0]
        @test run.stats.converged == [false]
        @test isapprox(only(run.stats.residuals), only(run.stats.initial_residuals);
            rtol = 8 * eps(Float32))
    end
    o = solver(build(LevenbergMarquardt(); max_iterations = -1)).options
    @test (o.min_iterations, o.max_iterations) == (0, 0)
end

@testset "N14 one converged slab under GeometricSolvers.Newton" begin
    # The step is judged by the family's rule, and its initial residual is the norm of the residual
    # at the same guess as the default run's.
    problem = clause_problem(:wave)
    method = SpaceTimeGalerkin(clause_ansatz(problem), FixedBoundary())
    cut = M.fixed_boundary_qr_cut(Float64)
    newton = GeometricSolvers.Newton(;
        linsolve = GeometricSolvers.SVDFactorization(; rtol = cut))
    run = integrate(problem, method; solver = newton)
    default = integrate(problem, method)
    @test run.stats.converged == [true]
    @test run.stats.residuals[1] ≤ 1e-8 * run.stats.initial_residuals[1]
    r₀ = default.stats.initial_residuals[1]
    @test abs(run.stats.initial_residuals[1] - r₀) ≤ 8 * eps() * max(1, r₀)
end

# ---- FB9 -----------------------------------------------------------------------------

@testset "FB9 the dead branch on Wave over twenty steps" begin
    problem = WF.problem(timespan = (0.0, 1.0), timestep = 0.05, xstep = 0.05,
        xspan = (0.0, 1.0))
    ansatz = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :abg, xspan = (0.0, 1.0),
        ncells = 20, nq = (6, 4))
    # the family's defaults: the guess, the solver, its rank cut, its tolerance and its cap
    method = SpaceTimeGalerkin(ansatz, FixedBoundary())
    result = integrate(problem, method)
    stats = result.stats
    @test length(stats.converged) == 20
    @test all(stats.converged)
    t = result.solution.t
    u = result.solution.u
    grid = xspan(problem)
    xs = collect(range(grid[1], grid[2]; length = 21))
    error = maximum(abs(WF.solution_u(t[end], x, parameters(problem)) - u[end][i])
    for (i, x) in enumerate(xs))
    @info("FB9 the dead branch's twenty steps", VERSION, T="Float64", error=error,
        worst_ratio=maximum(stats.residuals ./ stats.initial_residuals),
        machine=Sys.MACHINE, cpu=Sys.CPU_NAME,
        blas_threads=BLAS.get_num_threads(),
        check_bounds=Base.JLOptions().check_bounds)
    @test 5.96e-4 ≤ error ≤ 7.28e-4
    # N20's `Float32` arm: two steps, recorded, and only the element types asserted
    problem32 = WF.problem(T = Float32, timespan = (0.0f0, 0.1f0), timestep = 0.05f0,
        xstep = 0.05f0, xspan = (0.0f0, 1.0f0))
    ansatz32 = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :abg,
        xspan = (0.0f0, 1.0f0), ncells = 20, nq = (6, 4))
    method32 = SpaceTimeGalerkin(ansatz32, FixedBoundary())
    result32 = integrate(problem32, method32)
    @info("FB9 the dead branch's Float32 arm", VERSION, T="Float32",
        ratios=result32.stats.residuals ./ result32.stats.initial_residuals,
        converged=result32.stats.converged,
        machine=Sys.MACHINE, cpu=Sys.CPU_NAME,
        blas_threads=BLAS.get_num_threads(),
        check_bounds=Base.JLOptions().check_bounds)
    @test length(result32.stats.converged) == 2
    assert_no_upcast(result32.solution.u, Float32)
    @test all(isreal, result32.stats.residuals)
end

# ---- FB10 ----------------------------------------------------------------------------

@testset "FB10 the continuation starts at φ₀ and the previous Θ" begin
    for form in (:abg, :tsr)
        problem = PROBLEMS[:wave]()
        ansatz = fixed_ansatz(problem; form = form)
        # the claim is the guess's layout, whatever the solver; on this coarse rule the default
        # `Newton` stalls at the cap (K94), so Levenberg–Marquardt solves the first slab
        slab = fixed_slab(problem, ansatz; solver = LevenbergMarquardt())
        c = cache(slab.int)
        nfp = length(M.spatial_free(ansatz))
        M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
        start = M.bubble_start(ansatz, Float64)
        @test copy(c.x[1:nfp]) ≈ c.coupling.phi[M.spatial_free(ansatz)]
        @test copy(c.x[(nfp + 1):end]) ≈ start[M.bubble_free(ansatz)]
        @test all(iszero, view(start, (3ansatz.St + 1):length(start)))
        integrate!(slab.solstep, slab.int)
        solved = copy(c.x)
        next_fixed_slab!(slab, 2)
        M.initial_guess!(current(slab.solstep), nothing, parameters(problem), slab.int)
        @test copy(c.x[1:nfp]) ≈ c.coupling.phi[M.spatial_free(ansatz)]
        @test copy(c.x[(nfp + 1):end]) ≈ solved[(nfp + 1):end]
    end
end

# ---- FB11 ----------------------------------------------------------------------------

@testset "FB11 a unit at r = 0" begin
    problem = PROBLEMS[:wave]()
    a = FixedBoundaryNetwork(Sx = 8, St = 9, bubble_form = :tsr, xspan = (0.0, 1.0),
        ncells = 3, nq = (4, 3))
    @test_throws r"^ArgumentError: the bubble's unit 5 has α = β = 0, that is r = 0, and no \(θ, s, ρ\) coordinates: exp\(ρ\) is never zero$" M.bubble_start(
        a, Float64)
    abg = FixedBoundaryNetwork(Sx = 8, St = 9, bubble_form = :abg, xspan = (0.0, 1.0),
        ncells = 3, nq = (4, 3))
    @test length(M.bubble_start(abg, Float64)) == M.nbubble(abg)
    method = SpaceTimeGalerkin(abg, FixedBoundary())
    result = integrate(problem, method; max_iterations = 2)
    @test isfinite(norm(result.solution.u[end]))
    atoms = bubble_atoms(BubbleGreedy(), Float64)
    @test size(atoms, 1) == 2184
    @test !any(iszero(atoms[i, 1]) && iszero(atoms[i, 2]) for i in axes(atoms, 1))
end

# ---- FB12 ----------------------------------------------------------------------------

@testset "FB12 the predictor against the test's own copy" begin
    for name in (:wave, :sinegordon)
        problem = PROBLEMS[name]()
        ansatz = fixed_ansatz(problem)
        slab = fixed_slab(problem, ansatz; max_iterations = 3)
        c = cache(slab.int)
        tb = ansatz.tabulation
        p = parameters(problem)
        h = timestep(problem)
        grid = collect(range(xspan(problem)[1], xspan(problem)[2]; length = 101))
        dx = grid[2] - grid[1]
        dt = h / 10
        # The density's one constant `m`, computed here rather than read from the code under test:
        # `∂L/∂v = m v`, so `m` is that derivative at `v = 1` with `u` and `w` at zero.
        mass = derivative_v(problem.density, 0.0, 1.0, 0.0, p)
        # The test's own Störmer–Verlet: ten substeps, central differences, the side data imposed at
        # every substep of the slab that starts at `t₀`, and nothing of the package's predictor but
        # the density's own derivatives.
        function stormer_verlet(u, v, t₀)
            accel(u, v) = begin
                a = zeros(length(u))
                w = similar(u)
                for j in eachindex(u)
                    j1, j2 = max(j - 1, 1), min(j + 1, length(u))
                    w[j] = (u[j2] - u[j1]) / ((j2 - j1) * dx)
                end
                du = zeros(length(u))
                dw = zeros(length(u))
                for j in eachindex(u)
                    du[j] = derivative_u(problem.density, u[j], v[j], w[j], p)
                    dw[j] = derivative_w(problem.density, u[j], v[j], w[j], p)
                end
                for j in 2:(length(u) - 1)
                    a[j] = (du[j] - (dw[j + 1] - dw[j - 1]) / (2dx)) / mass
                end
                a
            end
            U = zeros(11, length(u))
            U[1, :] .= u
            a = accel(u, v)
            for k in 1:10
                v .+= dt / 2 .* a
                u .+= dt .* v
                u[1] = problem.bcs_function(t₀ + k * dt, p).left.u[1]
                u[end] = problem.bcs_function(t₀ + k * dt, p).right.u[1]
                a = accel(u, v)
                v .+= dt / 2 .* a
                U[k + 1, :] .= u
            end
            return U
        end
        at(values, x) = begin
            j = clamp(floor(Int, (x - grid[1]) / dx) + 1, 1, length(grid) - 1)
            λ = (x - grid[j]) / dx
            (1 - λ) * values[j] + λ * values[j + 1]
        end
        sample = zeros(Float64, length(tb.tnode), length(tb.xnode), ansatz.D)
        function compare(U)
            for q in eachindex(tb.tnode), r in eachindex(tb.xnode)

                position = tb.tnode[q] * 10
                k = clamp(floor(Int, position) + 1, 1, 10)
                λ = position - (k - 1)
                expect = (1 - λ) * at(U[k, :], tb.xnode[r]) +
                         λ * at(U[k + 1, :], tb.xnode[r])
                @test abs(sample[q, r, 1] - expect) ≤
                      1e3 * eps(Float64) * max(1, abs(expect))
            end
            return nothing
        end
        # the first slab: from the datum's level and the initial data's velocity
        M.evaluate!(sample, Predictor(), c, ansatz, problem, current(slab.solstep))
        initial = problem.ics_function(grid, p)
        u = [level_network(problem, ansatz, c.coupling.phi, x, 0.0, 1) for x in grid]
        compare(stormer_verlet(u, collect(initial.v), 0.0))
        # the second slab: from the level the step produced and the velocity at that slab's top
        datum = copy(c.coupling.phi)
        integrate!(slab.solstep, slab.int)
        ns = M.nspatial(ansatz)
        φ1 = copy(c.ansatz.params[1:ns])
        Θ = copy(c.ansatz.params[(ns + 1):end])
        oracle = ActionOracle(problem, slab.method; block = c.ansatz)
        velocity = [top_velocity(oracle, problem, ansatz, datum, φ1, Θ, 0.0, x, 1)
                    for x in grid]
        next_fixed_slab!(slab, 2)
        @test c.coupling.phi == φ1
        M.evaluate!(sample, Predictor(), c, ansatz, problem, current(slab.solstep))
        compare(stormer_verlet([level_network(problem, ansatz, φ1, x, h, 1) for x in grid],
            velocity, h))
        @test isfinite(maximum(abs, c.ansatz.top_sample))
    end
    transport = M.LinearTransport.problem(timespan = (0.0, 0.1), timestep = 0.05,
        xstep = 0.05, xspan = (0.0, 1.0))
    ansatz = fixed_ansatz(transport; Sx = 2, St = 2)
    @test_throws r"^ArgumentError: Predictor\(\) needs a density whose ∂L/∂v" GeometricIntegrator(
        transport,
        SpaceTimeGalerkin(ansatz, FixedBoundary(); initial_guess = FitTo(Predictor())))
    # A density whose `∂L/∂v` is nonlinear vanishes at zero velocity and gives one value at
    # `v = 1` too: only a second velocity shows that its ratio is not the constant `m`.
    u_, v_, w_ = Symbolics.variable.((:u, :v, :w))
    cubic = LagrangianDensity(v_^3 / 3, u_, v_, w_)
    @test_throws r"^ArgumentError: Predictor\(\) needs one constant ∂L/∂v / v" M.predictor_mass(
        cubic, NamedTuple(), Float64, 1)
    wave = PROBLEMS[:wave]()
    spline = TensorBSplineAnsatz(degree = 3, ncells = (1, 5), xspan = (0.0, 1.0))
    @test_throws r"^ArgumentError: Predictor\(\) needs a FixedBoundaryNetwork; TensorBSplineAnsatz has no slab predictor$" GeometricIntegrator(
        wave, SpaceTimeGalerkin(spline, WeakInitialCondition();
            initial_guess = FitTo(Predictor())))
end

# ---- FB13 ----------------------------------------------------------------------------

@testset "FB13 a second bubble fit on one block reads its own dictionary" begin
    problem = PROBLEMS[:wave]()
    ansatz = fixed_ansatz(problem)
    slab = fixed_slab(problem, ansatz)
    c = cache(slab.int)
    tb = ansatz.tabulation
    sample = zeros(Float64, length(tb.tnode), length(tb.xnode), ansatz.D)
    M.evaluate!(sample, InitialCondition(), c, ansatz, problem, current(slab.solstep))
    w = collect(c.ansatz.params)
    M.fit!(w, BubbleGreedy(γ_range = (-6.0, 6.0)), ansatz, sample, c)
    M.fit!(w, BubbleGreedy(γ_range = (-3.0, 3.0)), ansatz, sample, c)
    second = copy(w)
    chosen = c.ansatz.fit.selected[1:ansatz.St]
    @test all(c.ansatz.fit.atoms[i, 3] ≤ 3.0 for i in chosen)
    @test c.ansatz.fit.method.γ_range == (-3.0, 3.0)
    c.ansatz.fit.method = nothing
    w2 = collect(c.ansatz.params)
    M.fit!(w2, BubbleGreedy(γ_range = (-3.0, 3.0)), ansatz, sample, c)
    @test second ≈ w2
    # The workspace keys on the method converted to the slab's element type, so its field is
    # concretely typed, and a `Float32` slab keeps a `Float32` key and `Float32` atoms.
    for T in (Float64, Float32)
        @test fieldtype(M.FixedBoundaryFit{T}, :method) ===
              Union{Nothing, BubbleGreedy{NTuple{2, T}}}
        @test isconcretetype(BubbleGreedy{NTuple{2, T}})
    end
    p32 = WF.problem(T = Float32, timespan = (0.0f0, 0.1f0), timestep = 0.05f0,
        xstep = 0.05f0, xspan = (0.0f0, 1.0f0))
    a32 = fixed_ansatz(p32)
    s32 = fixed_slab(p32, a32)
    c32 = cache(s32.int)
    tb32 = a32.tabulation
    sample32 = zeros(Float32, length(tb32.tnode), length(tb32.xnode), a32.D)
    M.evaluate!(sample32, InitialCondition(), c32, a32, p32, current(s32.solstep))
    w32 = collect(c32.ansatz.params)
    M.fit!(w32, BubbleGreedy(nα = 3, nβ = 3, nγ = 3), a32, sample32, c32)
    @test c32.ansatz.fit.method isa BubbleGreedy{NTuple{2, Float32}}
    @test c32.ansatz.fit.atoms isa Matrix{Float32}
    # The dictionary is built from ends converted to the element type: at `BigFloat` the value
    # `-1/3` of the range `(-1, 1)` on four points carries `BigFloat`'s precision, not `Float64`'s,
    # in each of the three columns.
    third = bubble_atoms(
        BubbleGreedy(nα = 4, nβ = 4, nγ = 4, α_range = (-1.0, 1.0), β_range = (-1.0, 1.0),
            γ_range = (-1.0, 1.0)),
        BigFloat)
    for j in 1:3
        @test minimum(abs(third[i, j] + big(1) / 3) for i in axes(third, 1)) ≤
              4 * eps(BigFloat)
    end
    # A `BigFloat` slab converts the `Float64` ranges to new `BigFloat` objects at every fit; the
    # key compares by value, so a second fit with the same method keeps the table the first built,
    # and a method of other ranges builds it again. The fits of the levels take an `svd` that
    # `BigFloat` lacks (K53), so the slab gets its side data alone and the bubble's fit runs on its
    # own.
    pbig = WF.problem(T = BigFloat, timespan = (big"0.0", big"0.1"), timestep = big"0.05",
        xstep = big"0.05", xspan = (big"0.0", big"1.0"))
    abig = fixed_ansatz(pbig; Sx = 4, St = 4)
    cbig = cache(GeometricIntegrator(pbig, SpaceTimeGalerkin(abig, FixedBoundary());
        solver = LevenbergMarquardt(), f_reltol = big"1e-30"))
    tbbig = abig.tabulation
    for (row, t̂) in enumerate((zero(BigFloat), tbbig.tnode..., one(BigFloat)))
        M.side_row!(cbig.coupling, pbig, row, timestep(pbig) * t̂)
    end
    samplebig = BigFloat[sin(π * x) * (1 + t)
                         for t in tbbig.tnode, x in tbbig.xnode, _ in 1:abig.D]
    wbig, small = collect(cbig.ansatz.params), BubbleGreedy(nα = 3, nβ = 3, nγ = 3)
    M.fit_bubble!(wbig, small, abig, cbig.coupling, samplebig, cbig.ansatz)
    table = cbig.ansatz.fit.table
    @test cbig.ansatz.fit.method isa BubbleGreedy{NTuple{2, BigFloat}}
    M.fit_bubble!(wbig, small, abig, cbig.coupling, samplebig, cbig.ansatz)
    @test cbig.ansatz.fit.table === table
    # each of the three ranges is part of the key
    for other in ((; α_range = (-4.0, 4.0)), (; β_range = (-4.0, 4.0)),
        (; γ_range = (-3.0, 3.0)))
        M.fit_bubble!(wbig, small, abig, cbig.coupling, samplebig, cbig.ansatz)
        before = cbig.ansatz.fit.table
        M.fit_bubble!(wbig, BubbleGreedy(; nα = 3, nβ = 3, nγ = 3, other...), abig,
            cbig.coupling, samplebig, cbig.ansatz)
        @test cbig.ansatz.fit.table !== before
    end
end

# ---- FB14 ----------------------------------------------------------------------------

@testset "FB14 no silent upcast" begin
    problem = WF.problem(T = Float32, timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05,
        xspan = (0.0, 1.0))
    for form in (:abg, :tsr), solve in (:newton, :lm)

        a = fixed_ansatz(problem; form = form)
        m = SpaceTimeGalerkin(a, FixedBoundary())
        solvermethod = solve === :lm ? LevenbergMarquardt() : FAMILY_NEWTON
        # The cache is read after two steps, not as `Cache` built it: the datum, the momentum the
        # steps handed on and the fit's dictionary are written by the run.
        int = GeometricIntegrator(problem, m; solver = solvermethod, max_iterations = 2)
        c = cache(int)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        for n in 1:2
            reset!(solstep, timesteps(solution)[n])
            M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
            M.initial_guess!(current(solstep), nothing, parameters(problem), int)
            integrate!(solstep, int)
        end
        result = integrate(problem, m; solver = solvermethod, max_iterations = 2)
        assert_no_upcast(result.solution.u, Float32)
        assert_no_upcast(c.x, Float32)
        assert_no_upcast(c.coupling.momentum, Float32)
        assert_no_upcast(c.coupling.phi, Float32)
        assert_no_upcast(c.coupling.p_next, Float32)
        assert_no_upcast(c.coupling.phi_next, Float32)
        assert_no_upcast(c.coupling.v_top, Float32)
        assert_no_upcast(c.ansatz.params, Float32)
        assert_no_upcast(c.ansatz.momentum, Float32)
        assert_no_upcast(c.ansatz.top_sample, Float32)
        assert_no_upcast(c.ansatz.fit.atoms, Float32)
        assert_no_upcast(c.ansatz.fit.table, Float32)
        assert_no_upcast(c.u, Float32)
        assert_no_upcast(c.v, Float32)
        assert_no_upcast(c.w, Float32)
    end
end

# ---- FB15 ----------------------------------------------------------------------------

@testset "FB15 the two forms are one scheme" begin
    # N8: at the same greedy atoms the bubble is one bubble in two charts, so the field and its two
    # derivatives agree at every node, the `:tsr` residual is the `:abg` residual after the chart's
    # transpose, and no parameter of either form is wrapped into a range.
    problem = clause_problem(:wave)
    abg = clause_ansatz(problem; form = :abg)
    tsr = clause_ansatz(problem; form = :tsr)
    slab_abg = fixed_slab(problem, abg)
    slab_tsr = fixed_slab(problem, tsr)
    ca, ct = cache(slab_abg.int), cache(slab_tsr.int)
    p = parameters(problem)
    M.initial_guess!(current(slab_abg.solstep), nothing, p, slab_abg.int)
    M.initial_guess!(current(slab_tsr.solstep), nothing, p, slab_tsr.int)
    # the same greedy atoms in both blocks, each in its own coordinates: the dictionary is one
    # dictionary, so atom `k` is the same bubble in either form, and the output weights are one
    # nonzero number in both
    atoms = bubble_atoms(BubbleGreedy(), Float64)
    St, nsp = tsr.St, M.nspatial(tsr)
    for k in 1:St
        i = 1 + (k - 1) * 218
        α, β, γ = atoms[i, 1], atoms[i, 2], atoms[i, 3]
        ca.x[nsp + k], ca.x[nsp + St + k], ca.x[nsp + 2St + k] = α, β, γ
        θ, s, ρ = M.bubble_chart(α, β, γ, k)
        ct.x[nsp + k], ct.x[nsp + St + k], ct.x[nsp + 2St + k] = θ, s, ρ
    end
    first_weight = nsp + 3St + 1
    ca.x[first_weight:end] .= 0.3
    ct.x[first_weight:end] .= 0.3
    hidden = (nsp + 1):(nsp + 3St)
    b_abg = zeros(Float64, length(ca.x))
    b_tsr = zeros(Float64, length(ct.x))
    M.residual!(b_abg, ca.x, nothing, p, slab_abg.int)
    M.residual!(b_tsr, ct.x, nothing, p, slab_tsr.int)
    scale = max(1, maximum(abs, ct.u))
    @test maximum(abs, ca.u - ct.u) ≤ 1e3 * eps(Float64) * scale
    @test maximum(abs, ca.v - ct.v) ≤ 1e3 * eps(Float64) * maximum(abs, ct.v)
    @test maximum(abs, ca.w - ct.w) ≤ 1e3 * eps(Float64) * maximum(abs, ct.w)
    # the chart, written here from its definition: `(α, β, γ) = (e^ρ cos θ, e^ρ sin θ, −e^ρ s)`
    chart(θ, s, ρ) = (exp(ρ) * cos(θ), exp(ρ) * sin(θ), -exp(ρ) * s)
    nf = length(ct.x)
    G = zeros(Float64, nf, nf)
    for k in 1:nf
        G[k, k] = 1
    end
    for k in 1:St
        θ, s, ρ = ct.x[nsp + k], ct.x[nsp + St + k], ct.x[nsp + 2St + k]
        J = ForwardDiff.jacobian(z -> collect(chart(z[1], z[2], z[3])), [θ, s, ρ])
        for i in 1:3, j in 1:3

            G[nsp + (i - 1) * St + k, nsp + (j - 1) * St + k] = J[i, j]
        end
    end
    r_abg = slab_residual(slab_abg.int, ca.x, p)
    r_tsr = slab_residual(slab_tsr.int, ct.x, p)
    # the comparison below is evidence only while the field depends on the atoms and the residual's
    # hidden rows are not zero: the first step's guess writes the output weights as zero, and at zero
    # the chart's transpose blocks multiply nothing
    @test maximum(abs, ca.x[first_weight:end]) > 0
    @test maximum(abs, r_abg[hidden]) > 0
    @test maximum(abs, r_tsr - transpose(G) * r_abg) ≤
          1e3 * eps(Float64) * maximum(abs, transpose(G) * r_abg)
    # nothing is wrapped or clamped: the `:tsr` start's angles are the chart's own, unwrapped
    start = M.bubble_start(tsr, Float64)
    grid = M.bubble_start(abg, Float64)
    for k in 1:St
        α, β, γ = grid[k], grid[St + k], grid[2St + k]
        @test start[k] === atan(β, α)
        @test start[St + k] === -γ / sqrt(α^2 + β^2)
    end
end

# ---- FB16 ----------------------------------------------------------------------------

@testset "FB16 a failed step is carried and its record kept" begin
    # N22: a step that does not reach the tolerance leaves its last accepted iterate, the momentum
    # of that iterate and its three numbers; the next slab starts from them, and `on_failure` is
    # the one place that acts on the record.
    problem = clause_problem(:wave; timestep = 0.05, steps = 2)
    method = SpaceTimeGalerkin(clause_ansatz(problem), FixedBoundary();
        initial_guess = FitTo(Predictor()))
    int = GeometricIntegrator(problem, method; solver = LevenbergMarquardt(),
        max_iterations = 1)
    c = cache(int)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    reset!(solstep, timesteps(solution)[1])
    M.slab_bottom!(c, c.coupling, problem, ansatz(method), current(solstep))
    M.initial_guess!(current(solstep), nothing, parameters(problem), int)
    integrate!(solstep, int)
    level = copy(c.ansatz.params[1:M.nspatial(ansatz(method))])
    momentum = copy(c.coupling.p_next)
    @test !c.converged[end]
    @test c.iterations[end] == 1
    @test isfinite(c.residuals[end]) && isfinite(c.initial_residuals[end])
    # the next slab's datum is what the failed step left
    reset!(solstep, timesteps(solution)[2])
    M.slab_bottom!(c, c.coupling, problem, ansatz(method), current(solstep))
    @test c.coupling.phi == level
    @test c.coupling.momentum == momentum
    # the run completes and records both steps, and `on_failure` acts on the record. A failing step
    # warns once in GeometricIntegratorsBase, on its `MAXITERS`, and once on the package's record,
    # so the run's log is exactly these four records. Under `:error` GeometricIntegratorsBase
    # throws first, on the `MAXITERS` of the first step.
    result = integrate(problem, method; solver = LevenbergMarquardt(), max_iterations = 1)
    @test length(result.stats.converged) == 2
    @test !result.stats.converged[1]
    @test length(result.traces) == 2
    @test result.solution.retcode == GeometricSolutions.ReturnCode.MaxIters
    @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (:warn,
        r"did not converge at timestep n=1") (:warn,
        r"^GeometricSolvers returned MAXITERS at timestep n=2 ") (:warn,
        r"did not converge at timestep n=2") integrate(
        problem, method; solver = LevenbergMarquardt(), max_iterations = 1,
        on_failure = :warn)
    @test_throws r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned MAXITERS" integrate(
        problem, method; solver = LevenbergMarquardt(), max_iterations = 1,
        on_failure = :error)
end

# ---- FB18 ----------------------------------------------------------------------------

@testset "FB18 the family's rows build and the plateau is a record" begin
    # N23: the registry holds the family's 32 entries — 30 rows of the matrix and 2 runs of the
    # plateau probe — each with a distinct stem, one of the plateau's at `Sx = 12`, `St = 16` and
    # `h = 0.025` and one at `BigFloat`, and the plateau's numbers are a record and no assertion.
    plateau = family_entries(:fixed_boundary)
    matrix = family_entries(:fixed_boundary_matrix)
    @test length(plateau) == 2
    @test length(matrix) == 30
    @test allunique(entry.stem for entry in Iterators.flatten((plateau, matrix)))
    @test all(entry -> occursin("plateau", entry.stem), plateau)
    @test !any(entry -> occursin("plateau", entry.stem), matrix)
    @test all(entry -> entry.steps ≥ 1, plateau)
    @test all(entry -> entry.parameters.steps ≥ 1, matrix)
    @test length(Set((entry.problem, entry.parameters.form, entry.parameters.solve,
                         entry.resolution.timestep) for entry in matrix)) == 30
    # a matrix row integrates its ladder up to `t = 0.2`, the final time of the other families'
    # rows of its problem, so that the rows of one problem compare errors at one time
    @test all(entry -> entry.parameters.steps * entry.resolution.timestep ≈ 0.2, matrix)
    @test sort(unique(entry.parameters.steps for entry in matrix)) == [2, 4, 8]
    # a driver given no stem runs the plateau's `Float64` entry, and not the `BigFloat` one, by its
    # stem and whatever the order of the family's tuple: reversed, the cheapest entry of the tie is
    # the `BigFloat` one, and the default stays
    default = default_entry(:fixed_boundary)
    @test default.stem == "wave-fixed-boundary-plateau-h0.025"
    @test default.T === Float64
    held = FAMILIES[:fixed_boundary]
    try
        FAMILIES[:fixed_boundary] = merge(held, (entries = reverse(held.entries),))
        @test smallest_entry(family_entries(:fixed_boundary)).T === BigFloat
        @test default_entry(:fixed_boundary) === default
    finally
        FAMILIES[:fixed_boundary] = held
    end
    # a plateau entry names its solve as a row's `parameters` do; `solver` is a row's solver method
    @test all(entry -> entry.solve in (:newton, :joint, :projected), plateau)
    @test !any(entry -> haskey(entry, :solver), plateau)
    # the cheapest row, the largest time step, runs at `Float64`
    largest = maximum(entry.resolution.timestep for entry in matrix)
    @test all(entry -> entry.parameters.T === :Float64,
        filter(entry -> entry.resolution.timestep == largest, matrix))
    entries = vcat(collect(plateau), collect(matrix))
    @test all(entry -> entry.problem in (:wave, :sine_gordon), entries)
    @test any(entry -> entry.Sx == 12 && entry.St == 16 && entry.timestep == 0.025, plateau)
    @test any(entry -> entry.T === BigFloat, plateau)
    @test all(entry -> entry.steps == 1, filter(entry -> entry.T === BigFloat, plateau))
    # N23: the extended-precision entry names its own tolerance, because the family measures none at
    # `BigFloat`; the entry's driver and this testset build the solver's keywords through one
    # function, so the entry's value is the one the solver is built with
    extended = only(filter(entry -> entry.T === BigFloat, plateau))
    @test extended.f_reltol == big"1e-8"
    extended_int = GeometricIntegrator(fixed_boundary_problem(extended),
        fixed_boundary_method(extended); solver = M.LevenbergMarquardt(),
        fixed_boundary_solver_keywords(extended)...)
    @test solver(extended_int).options.f_reltol == extended.f_reltol
    for entry in entries
        @test fixed_boundary_problem(entry) isa M.LagrangianPDEProblem
        @test fixed_boundary_method(entry) isa SpaceTimeGalerkin
    end
end

# ---- FB19 ----------------------------------------------------------------------------

@testset "FB19 the defaults converge on the matrix's rows" begin
    # The matrix's rows at `h = 0.1` and `h = 0.05`, both problems and both bubble forms, under the
    # family's defaults alone: `Continuation()`, GeometricSolvers' `Newton` on the SVD cut at
    # `fixed_boundary_qr_cut`, `f_reltol = fixed_boundary_f_reltol`, `f_abstol = 0` and 300
    # iterations. Every step converges, and the error lies within ±10 % of its measured value, as
    # FB9's does: Wave 1.28e-4 and 3.26e-5, SineGordon 2.35e-6 and 2.00e-6 at `h = 0.1` and `0.05`,
    # in both forms (Julia 1.13.4). The worst ratio is a record.
    bands = Dict((:Wave, 0.1) => (1.15e-4, 1.41e-4), (:Wave, 0.05) => (2.93e-5, 3.58e-5),
        (:SineGordon, 0.1) => (2.11e-6, 2.58e-6), (:SineGordon, 0.05) => (1.80e-6, 2.20e-6))
    for P in (M.Wave, M.SineGordon), h in (0.1, 0.05), form in (:abg, :tsr)
        problem = P.problem(timespan = (0.0, 0.2), timestep = h, xstep = h,
            xspan = (0.0, 1.0))
        ansatz = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = form,
            xspan = (0.0, 1.0), ncells = 20, nq = (6, 4))
        result = integrate(problem, SpaceTimeGalerkin(ansatz, FixedBoundary()))
        stats = result.stats
        t = result.solution.t
        u = result.solution.u
        xs = collect(xgrid(problem))
        error = maximum(abs(P.solution_u(t[n], x, parameters(problem)) - u[n][i])
        for n in 1:ntime(problem), (i, x) in enumerate(xs))
        @info("FB19 a row under the defaults", problem=nameof(P), h, form,
            worst_ratio=maximum(stats.residuals ./ stats.initial_residuals),
            iterations=stats.iterations, error, cpu=Sys.CPU_NAME)
        @testset "$(nameof(P)), h = $h, $form" begin
            @test length(stats.converged) == (h == 0.1 ? 2 : 4)
            @test all(stats.converged)
            lower, upper = bands[(nameof(P), h)]
            @test lower ≤ error ≤ upper
        end
    end
end

# The round-off bound of a fixed-boundary step evaluates in buffers of the cache, so after its first
# evaluation it allocates nothing, and a step after the first allocates no more than on `main`
# before the bound: the smallest step of this run, measured at 72cef72 (Julia 1.13.5, macOS
# aarch64, `--check-bounds=auto`), is 35296 / 29728 B in `Float64` / `Float32`.
@testset "FB20 the round-off bound allocates nothing, $T" for T in (Float64, Float32)
    main = T === Float64 ? 35296 : 29728
    problem = Wave.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
        xstep = T(0.05), xspan = (zero(T), one(T)))
    method = SpaceTimeGalerkin(
        FixedBoundaryNetwork(
            Sx = 8, St = 10, bubble_form = :abg, xspan = (zero(T), one(T)),
            ncells = 20, nq = (6, 4)), FixedBoundary())
    integrate(GeometricIntegrator(problem, method))
    int = GeometricIntegrator(problem, method)
    steps = later_step_allocations(int)
    x = copy(MultisymplecticIntegrators.nlsolution(int))
    # the clause's domain is `--check-bounds=auto`; skipped where a run forces `--check-bounds=yes`
    if Base.JLOptions().check_bounds != 1
        # the helper sees an allocation, so the zero below is the bound's
        @test maximum(steps) > 0
        @test bound_allocations(x, int) == 0
        @test minimum(steps) ≤ main
    end
end
