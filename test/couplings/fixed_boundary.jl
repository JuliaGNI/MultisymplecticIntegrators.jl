using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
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
# The helpers this file shares with the other files of `test/couplings/fixed_boundary*.jl`, which
# hold the coupling's other testsets.
include("../helpers/fixed_boundary_setup.jl")
include("../helpers/step_allocations.jl")

alloc_ctrl(x) = (collect(x); @allocated collect(x))
function fit_alloc(w, m, a, data, sample, s)
    (M.fit_bubble!(w, m, a, data, sample, s);
        @allocated M.fit_bubble!(w, m, a, data, sample, s))
end
function pred_alloc(sample, s, c, p, st)
    (M.predictor_sample!(sample, s, c, p, st);
        @allocated M.predictor_sample!(sample, s, c, p, st))
end

# ---- FB17 ----------------------------------------------------------------------------

@testset "FB17 the gauge's two periods are a record" begin
    # N21: the dead branch over two wave periods with `Continuation()` and the minimum-norm step,
    # at the clause's rule of 20 cells. The numbers are a record — the largest `‖(w, b)‖∞` over the
    # run, the steps that converge, the error at the end and the run's cost — and the testset
    # asserts none of them; the two statements the clause does make, that the action holds no gauge
    # term and that the solve re-fits no `φ` to a fixed field, are its source's and not a
    # measurement. The record carries the resolution, the machine and the run it was taken on, and
    # no number of it is compared with the spike's.
    problem = WF.problem(timespan = (0.0, 8.0), timestep = 0.05, xstep = 0.05,
        xspan = (0.0, 1.0))
    ansatz = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :abg, xspan = (0.0, 1.0),
        ncells = 20, nq = (6, 4))
    method = SpaceTimeGalerkin(ansatz, FixedBoundary(); initial_guess = Continuation())
    int = GeometricIntegrator(problem, method; max_iterations = 60,
        f_abstol = 0.0, f_reltol = fixed_boundary_f_reltol(Float64))
    c = cache(int)
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    steps = length(timesteps(solution)) - 1
    started = time()
    # `‖(w, b)‖∞` read after every step and kept as the largest: the parameters of a step's last
    # accepted iterate are the state the drift is measured on, and the value after the last step
    # alone misses a crossing that returns
    drift = zero(Float64)
    for n in 1:steps
        reset!(solstep, timesteps(solution)[n])
        integrate!(solstep, int)
        copy!(solution, current(solstep), n)
        drift = max(drift, maximum(abs, c.ansatz.params[1:(2 * ansatz.Sx)]))
    end
    elapsed = time() - started
    xs = collect(range(xspan(problem)[1], xspan(problem)[2]; length = 21))
    t_end = timesteps(solution)[end]
    final_error = maximum(abs(WF.solution_u(t_end, x, parameters(problem)) -
                              solution.u[end][i])
    for (i, x) in enumerate(xs))
    record = (steps = length(c.converged), converged = count(c.converged), drift = drift,
        error = final_error, T = Float64, nodes = length(ansatz.tabulation.xnode),
        h = timestep(problem), seconds = round(elapsed; digits = 1), version = VERSION,
        machine = Sys.MACHINE, cpu = Sys.CPU_NAME, threads = Threads.nthreads(),
        blas_threads = BLAS.get_num_threads(), check_bounds = Base.JLOptions().check_bounds)
    @info "FB17 the gauge's two periods" record
    @test steps == length(c.converged)
    @test all(isfinite, c.residuals)
    @test all(isfinite, c.ansatz.params)
end

@testset "fit_bubble! workspace reuse and parameter-change rebuild" begin
    for T in (Float64, Float32)
        problem = clause_problem(:wave; T = T, steps = 2)
        ansatz = fixed_ansatz(problem; Sx = 4, St = 4)
        slab = fixed_slab(problem, ansatz)
        c = cache(slab.int)
        tb = ansatz.tabulation
        sample = zeros(T, length(tb.tnode), length(tb.xnode), ansatz.D)
        M.evaluate!(sample, InitialCondition(), c, ansatz, problem, current(slab.solstep))
        w = collect(c.ansatz.params)
        base_m = BubbleGreedy(nα = 5, nβ = 5, nγ = 5)
        M.fit_bubble!(w, base_m, ansatz, c.coupling, sample, c.ansatz)
        prev_atoms = c.ansatz.fit.atoms
        prev_table = c.ansatz.fit.table
        # second call with identical parameters keeps f.atoms and f.table without rebuilding
        M.fit_bubble!(w, base_m, ansatz, c.coupling, sample, c.ansatz)
        @test c.ansatz.fit.atoms === prev_atoms
        @test c.ansatz.fit.table === prev_table
        # compare repeat allocation at two dictionary sizes: reusing the cached dictionary keeps
        # repeat allocation independent of dictionary size
        a_small = fit_alloc(w, base_m, ansatz, c.coupling, sample, c.ansatz)
        big_m = BubbleGreedy(nα = 11, nβ = 11, nγ = 11)
        M.fit_bubble!(w, big_m, ansatz, c.coupling, sample, c.ansatz)
        big_atoms = c.ansatz.fit.atoms
        a_big = fit_alloc(w, big_m, ansatz, c.coupling, sample, c.ansatz)
        @test c.ansatz.fit.atoms === big_atoms
        if Base.JLOptions().check_bounds != 1
            @test alloc_ctrl(w) > 0
            # difference is O(1) vs sizeof(big_atoms) (31680 B Float64 / 15840 B Float32)
            @test abs(a_big - a_small) < sizeof(big_atoms) ÷ 2
        end
        # changing nα, nβ, nγ, α_range, β_range, or γ_range rebuilds the dictionary to match a
        # fresh workspace
        for changed in (BubbleGreedy(nα = 4, nβ = 5, nγ = 5),
            BubbleGreedy(nα = 5, nβ = 4, nγ = 5),
            BubbleGreedy(nα = 5, nβ = 5, nγ = 4),
            BubbleGreedy(nα = 5, nβ = 5, nγ = 5, α_range = (-T(3), T(3))),
            BubbleGreedy(nα = 5, nβ = 5, nγ = 5, β_range = (-T(3), T(3))),
            BubbleGreedy(nα = 5, nβ = 5, nγ = 5, γ_range = (-T(2), T(2))))
            M.fit_bubble!(w, base_m, ansatz, c.coupling, sample, c.ansatz)
            before_atoms = c.ansatz.fit.atoms
            w_rebuilt = collect(c.ansatz.params)
            M.fit_bubble!(w_rebuilt, changed, ansatz, c.coupling, sample, c.ansatz)
            @test c.ansatz.fit.atoms !== before_atoms
            @test size(c.ansatz.fit.atoms) == size(bubble_atoms(changed, T))
            fresh = fixed_slab(problem, ansatz)
            cf = cache(fresh.int)
            M.evaluate!(
                sample, InitialCondition(), cf, ansatz, problem, current(fresh.solstep))
            w_start = collect(cf.ansatz.params)
            w_fresh = copy(w_start)
            M.fit_bubble!(w_fresh, changed, ansatz, cf.coupling, sample, cf.ansatz)
            # the rebuilt dictionary is the fresh one, so both fits run one arithmetic on one
            # sample and agree up to its rounding; worst measured 0 eps(T) relative in norm,
            # Float32 and Float64
            @test isapprox(w_rebuilt, w_fresh; rtol = 8 * eps(T))
            # the fit of the sample scaled by 1 + 256 eps(T), 27 to 44 bounds away (more where
            # the greedy then takes another atom), fails the bound
            w_off = copy(w_start)
            M.fit_bubble!(
                w_off, changed, ansatz, cf.coupling, sample .* (1 + 256 * eps(T)),
                cf.ansatz)
            @test !isapprox(w_rebuilt, w_off; rtol = 8 * eps(T))
            @test eltype(w_rebuilt) === T
        end
    end
end

@testset "VectorWave D = 2 Predictor() and predictor cache reuse" begin
    for T in (Float64, Float32)
        base_p = M.VectorWave.default_parameters()
        raw_params = merge(base_p, (A1 = (T(0.8), T(0.5)), B1 = (T(0.6), T(-0.4))))
        base_prob = M.VectorWave.problem(T = T; params = raw_params,
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = T(0.05))
        params = base_prob.params
        density = M.VectorWave.vector_density(; params = params, D = 2, β = T(0.5))
        problem = LagrangianPDEProblem(density; D = 2,
            ics_function = base_prob.ics_function, bcs_function = base_prob.bcs_function,
            solutions = base_prob.solutions, timespan = base_prob.timespan,
            timestep = base_prob.timestep, xspan = base_prob.xspan, xstep = base_prob.xstep,
            params = params)
        ansatz = fixed_ansatz(problem; Sx = 4, St = 4)
        slab = fixed_slab(problem, ansatz; guess = FitTo(Predictor()), max_iterations = 2)
        c = cache(slab.int)
        tb = ansatz.tabulation
        sample = zeros(T, length(tb.tnode), length(tb.xnode), 2)
        # before first Predictor() call, pred_mass is lazily unpopulated
        @test isempty(c.coupling.pred_mass)
        M.evaluate!(sample, Predictor(), c, ansatz, problem, current(slab.solstep))
        @test eltype(sample) === T
        @test all(isfinite, sample)
        @test !isempty(c.coupling.pred_mass)
        prev_mass = c.coupling.pred_mass
        prev_u = c.coupling.pred_u
        # independent coupled D = 2 Störmer-Verlet reference
        grid = collect(T, range(xspan(problem)[1], xspan(problem)[2]; length = 101))
        dx = grid[2] - grid[1]
        h = timestep(problem)
        dt = h / 10
        u_ref = [level_network(problem, ansatz, c.coupling.phi, x, zero(T), d)
                 for x in grid, d in 1:2]
        ics = problem.ics_function(grid, params)
        v_ref = T.(ics.v)
        mass_ref = M.predictor_mass(density, params, T, 2, xspan(problem))
        function sv_accel(u, v)
            n = size(u, 1)
            w = zeros(T, n, 2)
            for j in 1:n, d in 1:2

                j1, j2 = max(j - 1, 1), min(j + 1, n)
                w[j, d] = (u[j2, d] - u[j1, d]) / ((j2 - j1) * dx)
            end
            du, dw = zeros(T, n, 2), zeros(T, n, 2)
            for j in 1:n
                der = M.derivatives(density, (u[j, 1], u[j, 2]), (v[j, 1], v[j, 2]),
                    (w[j, 1], w[j, 2]), params)
                for d in 1:2
                    du[j, d], dw[j, d] = der.u[d], der.w[d]
                end
            end
            a = zeros(T, n, 2)
            for j in 2:(n - 1), d in 1:2

                a[j, d] = (du[j, d] - (dw[j + 1, d] - dw[j - 1, d]) / (2 * dx)) /
                          mass_ref[d]
            end
            return a
        end
        # the reference's history of the positions from a bottom level `u0`
        function sv_history(u0)
            u, v = copy(u0), copy(v_ref)
            H = zeros(T, 11, 101, 2)
            H[1, :, :] .= u
            a = sv_accel(u, v)
            for k in 1:10
                v .+= (dt / 2) .* a
                u .+= dt .* v
                bcs = problem.bcs_function(k * dt, params)
                for d in 1:2
                    u[1, d] = T(bcs.left.u[d])
                    u[end, d] = T(bcs.right.u[d])
                end
                a = sv_accel(u, v)
                v .+= (dt / 2) .* a
                H[k + 1, :, :] .= u
            end
            return H
        end
        # a history's value at node `(q, r)` of component `d`, interpolated as the predictor does
        function at_node(H, q, r, d)
            pos = tb.tnode[q] * 10
            k = clamp(floor(Int, pos) + 1, 1, 10)
            λ = pos - (k - 1)
            j = clamp(floor(Int, (tb.xnode[r] - grid[1]) / dx) + 1, 1, 100)
            μ = (tb.xnode[r] - grid[j]) / dx
            below = (1 - μ) * H[k, j, d] + μ * H[k, j + 1, d]
            above = (1 - μ) * H[k + 1, j, d] + μ * H[k + 1, j + 1, d]
            return (1 - λ) * below + λ * above
        end
        H_ref = sv_history(u_ref)
        # the rounding of a difference of neighbouring positions scales with the component's
        # largest position, not with the value at the node
        scale = [maximum(abs, view(H_ref, :, :, d)) for d in 1:2]
        for q in eachindex(tb.tnode), r in eachindex(tb.xnode), d in 1:2
            expect = at_node(H_ref, q, r, d)
            # rounding of the 10 substeps, 2 eps(T) of the scale each: the position update, and
            # the force, whose rounding reaches the position at (c dt / dx)² = 1/16 of it; worst
            # measured 1.7 eps(T) times the scale, Float32 and Float64
            @test abs(sample[q, r, d] - expect) ≤ 2 * 10 * eps(T) * scale[d]
        end
        # the history from a bottom level scaled by 1 + 512 eps(T), 25 bounds away, fails the
        # bound
        H_off = sv_history(u_ref .* (1 + 512 * eps(T)))
        @test !all(abs(sample[q, r, d] - at_node(H_off, q, r, d)) ≤
                   2 * 10 * eps(T) * scale[d]
        for q in eachindex(tb.tnode), r in eachindex(tb.xnode), d in 1:2)
        # both components are distinct (catches component-index swap)
        @test maximum(abs, view(sample, :, :, 1) .- view(sample, :, :, 2)) > T(0.05)

        # second slab reuses cached pred_mass and pred_u without rebuilding
        integrate!(slab.solstep, slab.int)
        next_fixed_slab!(slab, 2)
        M.evaluate!(sample, Predictor(), c, ansatz, problem, current(slab.solstep))
        @test c.coupling.pred_mass === prev_mass
        @test c.coupling.pred_u === prev_u

        # reset! invalidates pred_mass so a fresh run does not retain stale mass
        reset!(c)
        @test isempty(c.coupling.pred_mass)
        M.evaluate!(sample, Predictor(), c, ansatz, problem, current(slab.solstep))
        @test !isempty(c.coupling.pred_mass)

        # exercise D = 3 and D = 4 coupled branches in predictor_force!
        for D_hi in (3, 4)
            vd = M.VectorWave.vector_density(; params = params, D = D_hi, β = T(0.5))
            n_g = 9
            u_h = T[sin(T(π) * (r - 1) / (n_g - 1)) * T(d) / T(D_hi)
                    for r in 1:n_g, d in 1:D_hi]
            v_h = T[cos(T(π) * (r - 1) / (n_g - 1)) * T(d) / T(D_hi)
                    for r in 1:n_g, d in 1:D_hi]
            w_h, du_h, dw_h, acc_h = (zeros(T, n_g, D_hi) for _ in 1:4)
            mass_h = M.predictor_mass(vd, params, T, D_hi)
            M.predictor_force!(acc_h, u_h, v_h, w_h, du_h, dw_h, vd, params,
                one(T) / T(n_g - 1), mass_h, D_hi)
            @test eltype(acc_h) === T
            @test all(isfinite, acc_h)
            @test maximum(abs, acc_h) > zero(T)
        end
    end
end

@testset "two-step FixedBoundaryNetwork allocation bounds" begin
    for T in (Float64, Float32)
        problem = WF.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T)))
        a = FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :tsr,
            xspan = (zero(T), one(T)), ncells = 20, nq = (6, 4))
        m_cont = SpaceTimeGalerkin(a, FixedBoundary())
        res = integrate(problem, m_cont; max_iterations = 2)
        @test length(res.traces) == 3
        @test eltype(res.solution.u[end]) === T
        @test all(isfinite, res.solution.u[end])
        # second-step predictor_sample! reuses cached mass and 8 scratch arrays
        slab_p = fixed_slab(problem, a; guess = FitTo(Predictor()), max_iterations = 2)
        cp = cache(slab_p.int)
        cp.steps = 1
        smp = zeros(T, length(a.tabulation.tnode), length(a.tabulation.xnode), 1)
        ap = pred_alloc(smp, cp.ansatz, cp, problem, current(slab_p.solstep))
        if Base.JLOptions().check_bounds != 1
            @test alloc_ctrl(smp) > 0
            # reusing predictor_mass and the eight scratch arrays keeps repeat allocation below 20 KB
            @test ap < 20_000
            # later steps reuse cached buffers and stay below the per-step allocation ceiling
            integrate(GeometricIntegrator(problem, m_cont; max_iterations = 2))
            int_c = GeometricIntegrator(problem, m_cont; max_iterations = 2)
            step_bytes = later_step_allocations(int_c)
            max_step_bytes = T === Float64 ? 35296 : 29728
            @test minimum(step_bytes) < max_step_bytes
        end
    end
end
