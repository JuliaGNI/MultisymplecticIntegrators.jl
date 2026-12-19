# The fixed-boundary coupling: the two types and their pair, and the refused `FitTo` guess; the
# momentum, the side data, the datum's fit, the solve and its tolerances over one or two steps; the
# runs, the continuation, the element type, the two charts and a failed step; the family's rows. One
# of the files of `test/couplings/fixed_boundary*.jl`, which share
# `test/helpers/fixed_boundary_setup.jl`.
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
    spline = TensorBSplineAnsatz(degree = 3, ncells = (2, 5), xspan = (0.0, 1.0))
    # `@test_throws` matches its `Regex` against `sprint(showerror, e)`, which prefixes the
    # exception's type, so the anchors hold only when the type is part of the pattern.
    @test_throws r"^ArgumentError: FixedBoundary takes a FixedBoundaryNetwork, got TensorBSplineAnsatz$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(spline, FixedBoundary()))
    for coupling in (WeakInitialAndBoundaryConditions(), WeakInitialCondition(),
        CoefficientRestriction())
        @test_throws Regex("^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary " *
                           "coupling, got $(nameof(typeof(coupling)))\$") GeometricIntegrator(
            problem, SpaceTimeGalerkin(a, coupling))
    end
    # `HardConstraintLifting` takes a `TensorBSplineAnsatz` and names it in its own refusal; a
    # `FixedBoundaryNetwork` is none, so the refusal that answers is this intersection's.
    @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the FixedBoundary coupling, got HardConstraintLifting$" GeometricIntegrator(
        problem, SpaceTimeGalerkin(a, HardConstraintLifting()))
    method = SpaceTimeGalerkin(a, FixedBoundary())
    int = GeometricIntegrator(problem, method)
    @test default_solver(method) isa GeometricSolvers.Newton
    @test solver(int).method isa GeometricSolvers.Newton
    @test solver(int).method.linsolve isa GeometricSolvers.SVDFactorization
    @test length(cache(int).x) == 28
    @test M.coupling_unknowns(FixedBoundary(), a, problem) == 0
    @test M.free_rows(FixedBoundary(), a) == 28
    @test total_free_coefficients(method, problem) == 28
end

@testset "FB0 a FitTo guess is refused and Continuation() runs, $T" for T in (Float32, Float64)
    # The network starts each step from `Continuation()`: a `FitTo` of any target is refused when
    # the integrator is built, by the network's own refusal, which reads
    # "a FixedBoundaryNetwork takes the Continuation() guess alone, got FitTo{…}".
    problem = clause_problem(:wave; steps = 2, T = T)
    a = clause_ansatz(problem)
    targets = (InitialCondition(), ExactSolution(), PreviousSlab(),
        TargetFunction((t, x, p) -> zero(T)))
    for target in targets
        @test_throws r"^ArgumentError: a FixedBoundaryNetwork takes the Continuation\(\) guess alone, got FitTo" GeometricIntegrator(
            problem, SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = FitTo(target)))
    end
    result = integrate(problem,
        SpaceTimeGalerkin(a, FixedBoundary(); initial_guess = Continuation()))
    @test result.solution.retcode == GeometricSolutions.ReturnCode.Success
    @test length(result.stats.converged) == 2
    @test all(result.stats.converged)
    for n in 1:2
        @test eltype(result.solution.u[n]) === T
        @test all(isfinite, result.solution.u[n])
        @test result.solution.u[n] != result.solution.u[0]
    end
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
    # N7: the momentum handed on, at the final iterate of a step that the family's `Newton` takes,
    # capped at three iterations, unchanged by a further residual evaluation and by a second step
    for solvermethod in (FAMILY_NEWTON,)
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

# ---- FB7 -----------------------------------------------------------------------------

@testset "FB7 the parts of the datum's least-squares fit" begin
    f!(b, x) = (b .= atan.(x))

    # the schedule and the cuts of the method of the fit
    method = M.lm_method(Float64)
    @test method isa GeometricSolvers.Newton
    lm = method.globalization
    @test lm isa GeometricSolvers.LevenbergMarquardt{Float64}
    @test (lm.μ₀, lm.μ_min, lm.μ_max, lm.μ_decrease, lm.μ_increase) ==
          (1e-6, 1e-15, 1e12, 1 / 3, 4.0)
    @test method.linsolve isa GeometricSolvers.SVDFactorization
    @test method.linsolve.rtol == 0
    @test M.lm_method(Float64; μ₀ = 1e-3).globalization.μ₀ == 1e-3

    # the residual and its Jacobian, as GeometricSolvers calls them
    joint = GeometricSolvers.NonlinearProblem(M.lm_functions(f!, 2)...)
    @test joint.J !== nothing

    # steps are counted: the undamped first trial from `x = 2` overshoots, so a count of trials
    # would be at least 2 after one step
    F₀ = norm(atan.([2.0, -3.0]))
    @test abs(atan(2.0 - 5 * atan(2.0))) > abs(atan(2.0))
    z, one_step = GeometricSolvers.solve(joint, [2.0, -3.0], method;
        options = GeometricSolvers.Options(Float64; f_abstol = 0.0, f_reltol = 0.0,
            max_iterations = 1))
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

    # the fit's cap is clamped to GeometricSolvers' `Int32` count, and a cap below zero takes no
    # step
    @test M.least_squares_setup([0.0, 0.0], plane!, 1;
        iterations = typemax(Int)).options.max_iterations == typemax(Int32)
    @test M.least_squares_setup([0.0, 0.0], plane!, 1; iterations = -1).options.max_iterations ==
          0

    # the fit infers its own vector, in either element type and with a caller's damping, and moves
    # it from the start
    for T in (Float32, Float64)
        xT = T[0]
        @test (@inferred M.least_squares!(xT, line!, 3; μ₀ = T(1e-3))) === xT
        @test eltype(xT) === T
        @test xT[1] > zero(T)
    end
end

# ---- FB8 -----------------------------------------------------------------------------

@testset "FB8 the affine control in two iterations" begin
    # N13 and N18's third check: the plan's control is `:last_layer` on a linear density, with the
    # spatial hidden layer held at `φ₀`'s fit for the whole run — which is the `Continuation()`
    # guess — and the unknowns `c` and `a`, in both forms and in both element types.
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
    # option reaches the solver's options unmoved, and the same build without the tolerance raises
    # the family's refusal.
    big = WF.problem(T = BigFloat, timespan = (big"0.0", big"0.1"), timestep = big"0.05",
        xstep = big"0.05", xspan = (big"0.0", big"1.0"))
    big_method = SpaceTimeGalerkin(fixed_ansatz(big; Sx = 4, St = 4), FixedBoundary())
    big_default = GeometricIntegrator(big, big_method; f_reltol = big"1e-30")
    @test eltype(nlsolution(cache(big_default))) === BigFloat
    @test solver(big_default).options isa GeometricSolvers.Options{BigFloat}
    @test solver(big_default).options.f_reltol == big"1e-30"
    @test_throws r"^ArgumentError: the fixed-boundary network has no measured f_reltol at BigFloat; name the tolerance as an option of its own$" GeometricIntegrator(
        big, big_method)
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
        s in (nothing, GeometricSolvers.Newton(), GeometricSolvers.Picard())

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
    # takes no step, as at `Float64`. A caller who names the minimum keeps it, and is refused under a
    # cap of zero.
    problem = clause_problem(:wave; T = Float32)
    method = SpaceTimeGalerkin(clause_ansatz(problem), FixedBoundary())
    build(s; kwargs...) = GeometricIntegrator(problem, method; solver = s, kwargs...)
    for s in (FAMILY_NEWTON,)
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
        # the claim is the guess's layout, whatever the solver and whether its step converges, so
        # the family's `Newton` solves the first slab under a cap of three iterations
        slab = fixed_slab(problem, ansatz; solver = FAMILY_NEWTON, max_iterations = 3)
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
    # the atoms FB15 places hold no unit at `r = 0`
    atoms = bubble_atoms_grid()
    @test size(atoms, 1) == 2184
    @test !any(iszero(atoms[i, 1]) && iszero(atoms[i, 2]) for i in axes(atoms, 1))
end

# ---- FB14 ----------------------------------------------------------------------------

@testset "FB14 no silent upcast" begin
    problem = WF.problem(T = Float32, timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05,
        xspan = (0.0, 1.0))
    for form in (:abg, :tsr)
        a = fixed_ansatz(problem; form = form)
        m = SpaceTimeGalerkin(a, FixedBoundary())
        solvermethod = FAMILY_NEWTON
        # The cache is read after two steps, not as `Cache` built it: the datum and the momentum the
        # steps handed on are written by the run.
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
        assert_no_upcast(c.ansatz.params, Float32)
        assert_no_upcast(c.ansatz.momentum, Float32)
        assert_no_upcast(c.u, Float32)
        assert_no_upcast(c.v, Float32)
        assert_no_upcast(c.w, Float32)
    end
end

# ---- FB15 ----------------------------------------------------------------------------

@testset "FB15 the two forms are one scheme" begin
    # N8: at the same atoms the bubble is one bubble in two charts, so the field and its two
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
    # the same atoms in both blocks, each in its own coordinates: the dictionary is one dictionary,
    # so atom `k` is the same bubble in either form, and the output weights are one nonzero number
    # in both
    atoms = bubble_atoms_grid()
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
        initial_guess = Continuation())
    int = GeometricIntegrator(problem, method; solver = FAMILY_NEWTON, max_iterations = 1)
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
    result = integrate(problem, method; solver = FAMILY_NEWTON, max_iterations = 1)
    @test length(result.stats.converged) == 2
    @test !result.stats.converged[1]
    @test length(result.traces) == 2
    @test result.solution.retcode == GeometricSolutions.ReturnCode.MaxIters
    @test_logs (:warn, r"^GeometricSolvers returned MAXITERS at timestep n=1 ") (:warn,
        r"did not converge at timestep n=1") (:warn,
        r"^GeometricSolvers returned MAXITERS at timestep n=2 ") (:warn,
        r"did not converge at timestep n=2") integrate(
        problem, method; solver = FAMILY_NEWTON, max_iterations = 1,
        on_failure = :warn)
    @test_throws r"^Nonlinear solver failed at timestep n=1: GeometricSolvers returned MAXITERS" integrate(
        problem, method; solver = FAMILY_NEWTON, max_iterations = 1,
        on_failure = :error)
end

# ---- FB18 ----------------------------------------------------------------------------

@testset "FB18 the family's rows build and the plateau is a record" begin
    # N23: the registry holds the family's 8 entries — 6 rows of the matrix and 2 runs of the
    # plateau probe — each with a distinct stem, one of the plateau's at `Sx = 12`, `St = 16` and
    # `h = 0.025` and one at `BigFloat`, and the plateau's numbers are a record and no assertion.
    plateau = family_entries(:fixed_boundary)
    matrix = family_entries(:fixed_boundary_matrix)
    @test length(plateau) == 2
    @test length(matrix) == 6
    @test allunique(entry.stem for entry in Iterators.flatten((plateau, matrix)))
    @test all(entry -> occursin("plateau", entry.stem), plateau)
    @test !any(entry -> occursin("plateau", entry.stem), matrix)
    @test all(entry -> entry.steps ≥ 1, plateau)
    @test all(entry -> entry.parameters.steps ≥ 1, matrix)
    @test length(Set((entry.problem, entry.parameters.form, entry.parameters.solve,
                         entry.resolution.timestep) for entry in matrix)) == 6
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
    @test all(entry -> entry.solve === :newton, plateau)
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
        fixed_boundary_method(extended);
        solver = fixed_boundary_solver_method(extended.solve),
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
