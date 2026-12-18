using GeometricBase: parameters, timestep, timespan
using GeometricIntegratorsBase
using GeometricSolutions
using LinearAlgebra: BLAS, ColumnNorm, I, cond, diag, norm, qr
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
scaled_norm_alloc(x) = (M._scaled_norm(x); @allocated M._scaled_norm(x))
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
            # incremental MGS2 QR reuses preallocated workspace with zero heap allocations
            @test a_small == 0
            @test a_big == 0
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

@testset "fit_bubble! MGS2 least-squares oracle, rank deficiency, and edge cases" begin
    # Helper: D = 2 coupled VectorWave problem with distinct amplitudes per component.
    function make_d2_problem(::Type{T}) where {T}
        base_p = M.VectorWave.default_parameters()
        raw_params = merge(base_p, (A1 = (T(0.8), T(0.5)), B1 = (T(0.6), T(-0.4))))
        base_prob = M.VectorWave.problem(T = T; params = raw_params,
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xstep = T(0.05))
        params = base_prob.params
        density = M.VectorWave.vector_density(; params = params, D = 2, β = T(0.5))
        return LagrangianPDEProblem(density; D = 2,
            ics_function = base_prob.ics_function, bcs_function = base_prob.bcs_function,
            solutions = base_prob.solutions, timespan = base_prob.timespan,
            timestep = base_prob.timestep, xspan = base_prob.xspan, xstep = base_prob.xstep,
            params = params)
    end

    # 1. MGS2 vs direct `A \ f.target` least-squares oracle, column-major table, 0 B repeat,
    #    forced rebuild (`method = nothing`), and both forms (:abg, :tsr) across D = 1, 2.
    for T in (Float64, Float32), D in (1, 2), form in (:abg, :tsr)
        problem = D == 1 ? clause_problem(:wave; T = T, steps = 2) : make_d2_problem(T)
        ansatz = fixed_ansatz(problem; Sx = 4, St = 4, form = form)
        slab = fixed_slab(problem, ansatz)
        c = cache(slab.int)
        tb = ansatz.tabulation
        qt, qx = length(tb.tnode), length(tb.xnode)
        N = qt * qx
        sample = zeros(T, qt, qx, D)
        M.evaluate!(sample, InitialCondition(), c, ansatz, problem, current(slab.solstep))
        w = collect(c.ansatz.params)
        method = BubbleGreedy(nα = 5, nβ = 5, nγ = 5)
        M.fit_bubble!(w, method, ansatz, c.coupling, sample, c.ansatz)
        f = c.ansatz.fit
        m = size(f.atoms, 1)
        @test size(f.table) == (N, m)
        @test size(f.chosen) == (N, ansatz.St)
        @test size(f.gram) == (ansatz.St, ansatz.St)
        @test length(f.atom_proj) == m
        @test length(f.corr_scale) == D
        @test eltype(w) === T
        @test eltype(f.chosen) === T && eltype(f.gram) === T
        @test eltype(f.atom_proj) === T && eltype(f.corr_scale) === T
        n_taken = count(!iszero, f.selected)
        @test 1 <= n_taken <= ansatz.St
        @test allunique(f.selected[1:n_taken])
        # Direct dense least-squares oracle on the selected columns.
        A = f.table[:, f.selected[1:n_taken]]
        X_ref = A \ f.target
        R_ref = f.target - A * X_ref
        # Orthonormality of Q = f.chosen[:, 1:n_taken].
        Q = f.chosen[:, 1:n_taken]
        @test maximum(abs, Q' * Q - I) ≤ 8 * eps(T) * n_taken
        # MGS2 weights match A \ f.target and are written into w (catches omitted back-substitution).
        @test norm(f.coefficients[1:n_taken, :] - X_ref) ≤
              8 * eps(T) * max(one(T), cond(A)) * max(one(T), norm(X_ref))
        # Tight residual agreement (norm-scaled 8 * eps(T)) and bubble weights in w.
        @test norm(f.residual - R_ref) ≤
              8 * eps(T) * max(one(T), norm(f.target) + norm(A) * norm(X_ref))
        for j in 1:n_taken, d in 1:D

            @test w[M.nspatial(ansatz) + 3 * ansatz.St + (j - 1) * D + d] ==
                  f.coefficients[j, d]
        end
        # Warm repeat fit_bubble! allocates 0 B (skipped where --check-bounds=yes is forced).
        allocs = fit_alloc(w, method, ansatz, c.coupling, sample, c.ansatz)
        if Base.JLOptions().check_bounds != 1
            @test alloc_ctrl(w) > 0
            @test allocs == 0
        end
        # For D == 1, fit_bubble! takes direct mul! and never touches f.atom_proj.
        if D == 1
            fill!(f.atom_proj, T(NaN))
            M.fit_bubble!(w, method, ansatz, c.coupling, sample, c.ansatz)
            @test all(isnan, f.atom_proj)
        end
        # Forced rebuild via `method = nothing` rebuilds table/chosen/gram and agrees to 8 eps(T).
        prev_table, prev_chosen, prev_gram = f.table, f.chosen, f.gram
        w_before = copy(w)
        f.method = nothing
        M.fit_bubble!(w, method, ansatz, c.coupling, sample, c.ansatz)
        @test f.table !== prev_table
        @test f.chosen !== prev_chosen
        @test f.gram !== prev_gram
        @test isapprox(w, w_before; rtol = 8 * eps(T))
        # Stale workspace dimensions with intact `method` trigger a full rebuild.
        for corrupt! in (
            fit -> (fit.chosen = zeros(T, 0, 0)),
            fit -> (fit.gram = zeros(T, 0, 0)),
            fit -> (fit.atom_proj = T[]),
            fit -> (fit.corr_scale = T[]))
            corrupt!(f)
            M.fit_bubble!(w, method, ansatz, c.coupling, sample, c.ansatz)
            @test size(f.chosen) == (N, ansatz.St)
            @test size(f.gram) == (ansatz.St, ansatz.St)
            @test length(f.atom_proj) == m
            @test length(f.corr_scale) == D
            @test isapprox(w, w_before; rtol = 8 * eps(T))
        end
    end

    # 2. Tight 8 * eps(T) weight oracle on well-conditioned dictionary across Float64, Float32, BigFloat.
    for T in (Float64, Float32, BigFloat)
        p = WF.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T)))
        a = fixed_ansatz(p; Sx = 4, St = 3)
        c = cache(GeometricIntegrator(p, SpaceTimeGalerkin(a, FixedBoundary());
            solver = LevenbergMarquardt(),
            f_reltol = T === BigFloat ? big"1e-30" : fixed_boundary_f_reltol(T)))
        tb = a.tabulation
        for (row, t̂) in enumerate((zero(T), tb.tnode..., one(T)))
            M.side_row!(c.coupling, p, row, timestep(p) * t̂)
        end
        sample = T[sin(T(π) * x) * (one(T) + t) for t in tb.tnode, x in tb.xnode, _ in 1:1]
        w = collect(c.ansatz.params)
        m_well = BubbleGreedy(nα = 3, nβ = 3, nγ = 3, α_range = (-T(6), T(6)),
            β_range = (-T(6), T(6)), γ_range = (-T(4), T(4)))
        M.fit_bubble!(w, m_well, a, c.coupling, sample, c.ansatz)
        f = c.ansatz.fit
        prev_table, prev_chosen, prev_gram = f.table, f.chosen, f.gram
        @test size(f.table) == (length(tb.tnode) * length(tb.xnode), size(f.atoms, 1))
        n_taken = count(!iszero, f.selected)
        @test n_taken == a.St
        A = f.table[:, f.selected[1:n_taken]]
        X_ref = A \ f.target
        R_ref = f.target - A * X_ref
        Q = f.chosen[:, 1:n_taken]
        @test maximum(abs, Q' * Q - I) ≤ 8 * eps(T) * n_taken
        # On well-conditioned atoms, MGS2 weights match A \ f.target within 8 * eps(T) * ‖X_ref‖
        # (raw orthogonal projections Q'Y differ from R⁻¹ Q'Y by O(1)).
        @test norm(f.coefficients[1:n_taken, :] - X_ref) ≤
              8 * eps(T) * max(one(T), norm(X_ref)) *
              (T === BigFloat ? one(T) : max(one(T), T(10)))
        @test norm(f.residual - R_ref) ≤
              8 * eps(T) * max(one(T), norm(f.target) + norm(A) * norm(X_ref))
        # Repeat call keeps workspace (including BigFloat value-compared key).
        M.fit_bubble!(w, m_well, a, c.coupling, sample, c.ansatz)
        @test f.table === prev_table
        @test f.chosen === prev_chosen
        @test f.gram === prev_gram
    end

    # 3. Zero target and scale family (hostile inputs) across Float64, Float32, BigFloat.
    for T in (Float64, Float32, BigFloat), D in (1, 2)

        p = D == 1 ?
            WF.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T))) :
            make_d2_problem(T)
        a = fixed_ansatz(p; Sx = 4, St = 4)
        c = cache(GeometricIntegrator(p, SpaceTimeGalerkin(a, FixedBoundary());
            solver = LevenbergMarquardt(),
            f_reltol = T === BigFloat ? big"1e-30" : fixed_boundary_f_reltol(T)))
        tb = a.tabulation
        # Zero all datum/sides so sample == 0 produces exact f.target == 0.
        fill!(c.coupling.phi, zero(T))
        fill!(c.coupling.ga, zero(T))
        fill!(c.coupling.gb, zero(T))
        w = zeros(T, length(c.ansatz.params))
        method = BubbleGreedy(nα = 3, nβ = 3, nγ = 3)
        # First fit a nonzero sample so workspace buffers are populated.
        nonzero_sample = T[sin(T(π) * x) * (one(T) + T(d) * t)
                           for t in tb.tnode, x in tb.xnode, d in 1:D]
        M.fit_bubble!(w, method, a, c.coupling, nonzero_sample, c.ansatz)
        @test count(!iszero, c.ansatz.fit.selected) > 0
        # Now fit an exact zero target: taken == 0, bubble weights zeroed, no SingularException/NaN.
        zero_sample = zeros(T, length(tb.tnode), length(tb.xnode), D)
        M.fit_bubble!(w, method, a, c.coupling, zero_sample, c.ansatz)
        @test all(isfinite, w)
        @test all(iszero, view(w, (M.nspatial(a) + 1):length(w)))
        @test all(iszero, c.ansatz.fit.selected)
        @test all(iszero, c.ansatz.fit.coefficients)
        # Scale family on Float64/Float32: bubble weights scale linearly with target scale.
        if T !== BigFloat && D == 1
            w1 = zeros(T, length(c.ansatz.params))
            M.fit_bubble!(w1, method, a, c.coupling, nonzero_sample, c.ansatz)
            b1 = copy(view(w1, (M.nspatial(a) + 3 * a.St + 1):length(w1)))
            for sc in (T(1e-8), T(1e-4), T(1e4), T(1e8))
                ws = zeros(T, length(c.ansatz.params))
                M.fit_bubble!(ws, method, a, c.coupling, sc .* nonzero_sample, c.ansatz)
                bs = view(ws, (M.nspatial(a) + 3 * a.St + 1):length(ws))
                @test all(isfinite, ws)
                @test isapprox(bs, sc .* b1; rtol = 64 * eps(T))
            end
        end
    end

    # 4. Collinear / rank-deficient dictionary (St > rank(table)): exercises the collinearity guard.
    #    With nα = nβ = nγ = 2 on symmetric ranges (-1, 1), all 8 atoms form 4 exact negation pairs
    #    (-α, -β, -γ), so rank(table) <= 4 while St = 6.
    for T in (Float64, Float32, BigFloat), D in (1, 2)

        p = D == 1 ?
            WF.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T))) :
            make_d2_problem(T)
        a = fixed_ansatz(p; Sx = 4, St = 6)
        c = cache(GeometricIntegrator(p, SpaceTimeGalerkin(a, FixedBoundary());
            solver = LevenbergMarquardt(),
            f_reltol = T === BigFloat ? big"1e-30" : fixed_boundary_f_reltol(T)))
        tb = a.tabulation
        fill!(c.coupling.phi, zero(T))
        fill!(c.coupling.ga, zero(T))
        fill!(c.coupling.gb, zero(T))
        sample = T[sin(T(π) * x) * (one(T) + T(d) * t) + T(0.3) * d * cos(T(2π) * x) * t
                   for t in tb.tnode, x in tb.xnode, d in 1:D]
        w = zeros(T, length(c.ansatz.params))
        collinear_m = BubbleGreedy(nα = 2, nβ = 2, nγ = 2, α_range = (-one(T), one(T)),
            β_range = (-one(T), one(T)), γ_range = (-one(T), one(T)))
        M.fit_bubble!(w, collinear_m, a, c.coupling, sample, c.ansatz)
        f = c.ansatz.fit
        n_taken = count(!iszero, f.selected)
        @test 1 <= n_taken <= 4
        @test all(isfinite, w)
        @test all(isfinite, f.coefficients)
        @test all(isfinite, f.residual)
        @test all(iszero, view(w, (M.nspatial(a) + 3 * a.St + n_taken * D + 1):length(w)))
        Q = f.chosen[:, 1:n_taken]
        @test maximum(abs, Q' * Q - I) ≤ 16 * eps(T)
        A = f.table[:, f.selected[1:n_taken]]
        R_ref = f.target - A * (A \ f.target)
        @test norm(f.residual - R_ref) ≤
              16 * eps(T) * max(one(T), norm(f.target) + norm(A) * norm(A \ f.target))
        if T !== BigFloat && Base.JLOptions().check_bounds != 1
            @test fit_alloc(w, collinear_m, a, c.coupling, sample, c.ansatz) == 0
        end
    end

    # 5. Near-collinear atoms in Float32 (verifies second MGS reorthogonalization pass) and
    #    unbalanced D = 2 decay in Float32 (verifies per-component correlation refresh).
    @testset "near-collinear Float32 MGS2 orthogonality" begin
        T = Float32
        p = clause_problem(:wave; T = T, steps = 2)
        a = fixed_ansatz(p; Sx = 4, St = 5)
        slab = fixed_slab(p, a)
        c = cache(slab.int)
        tb = a.tabulation
        fill!(c.coupling.phi, zero(T))
        fill!(c.coupling.ga, zero(T))
        fill!(c.coupling.gb, zero(T))
        sample = T[sin(T(π) * x) * (one(T) + t) + T(0.25) * t^2 * sin(T(2π) * x)
                   for t in tb.tnode, x in tb.xnode, _ in 1:1]
        w = zeros(T, length(c.ansatz.params))
        # Narrow parameter ranges yield strongly correlated tanh atoms where 1-pass MGS loses
        # orthogonality (‖Q'Q - I‖ >> 16 eps(Float32)) while 2-pass MGS2 keeps ‖Q'Q - I‖ ~ eps.
        narrow_m = BubbleGreedy(nα = 3, nβ = 3, nγ = 3,
            α_range = (1.0f0, 1.005f0), β_range = (1.0f0, 1.005f0),
            γ_range = (0.0f0, 0.005f0))
        M.fit_bubble!(w, narrow_m, a, c.coupling, sample, c.ansatz)
        f = c.ansatz.fit
        n_taken = count(!iszero, f.selected)
        @test n_taken >= 2
        Q = f.chosen[:, 1:n_taken]
        @test maximum(abs, Q' * Q - I) ≤ 16 * eps(T)
        @test all(isfinite, w)
    end

    @testset "unbalanced D = 2 Float32 correlation refresh" begin
        T = Float32
        p = make_d2_problem(T)
        a = fixed_ansatz(p; Sx = 4, St = 8)
        slab = fixed_slab(p, a)
        c = cache(slab.int)
        tb = a.tabulation
        qt, qx = length(tb.tnode), length(tb.xnode)
        fill!(c.coupling.phi, zero(T))
        fill!(c.coupling.ga, zero(T))
        fill!(c.coupling.gb, zero(T))
        method = BubbleGreedy(nα = 5, nβ = 5, nγ = 5)
        w = zeros(T, length(c.ansatz.params))
        # Populate f.table and f.weighted first.
        M.fit_bubble!(w, method, a, c.coupling, zeros(T, qt, qx, 2), c.ansatz)
        f = c.ansatz.fit
        # Build a D = 2 target where component 1 is a large exact sum of 2 dictionary atoms (so its
        # residual drops by > 10^5 after 2 picks, requiring the 4x per-component refresh) while
        # component 2 is a smaller non-dictionary smooth function.
        for c2 in (T(0.7), T(1e-4))
            sample = zeros(T, qt, qx, 2)
            for q in 1:qt, r in 1:qx

                k = (q - 1) * qx + r
                t̂, x = tb.tnode[q], tb.xnode[r]
                sample[q, r, 1] = T(100) * (f.table[k, 1] + c2 * f.table[k, 25]) /
                                  f.weighted[k]
                sample[q, r, 2] = sin(T(3π) * x) * cos(T(2π) * t̂)
            end
            # Reset corr_scale to zero before the step-one drop so a missed initial scale scan
            # fails to trigger the first-step refresh.
            fill!(f.corr_scale, zero(T))
            M.fit_bubble!(w, method, a, c.coupling, sample, c.ansatz)
            n_taken = count(!iszero, f.selected)
            @test n_taken == a.St
            max_col_norm = maximum(norm, eachcol(f.table))
            for d in 1:2
                direct = transpose(f.table) * view(f.residual, :, d)
                C = norm(view(f.residual, :, d)) * max_col_norm
                if C > zero(T)
                    @test maximum(abs, view(f.correlations, :, d) - direct) ≤
                          (12 * n_taken + 4) * eps(T) * C
                end
            end
        end
        # Moderate ~1000x single-step drop (crosses 4x threshold, stays below 1e5x) refreshes
        # component 1 so correlation error stays within (12 * 1 + 4) * eps(T) * C.
        a1 = fixed_ansatz(p; Sx = 4, St = 1)
        s1 = fixed_slab(p, a1)
        c1 = cache(s1.int)
        fill!(c1.coupling.phi, zero(T))
        fill!(c1.coupling.ga, zero(T))
        fill!(c1.coupling.gb, zero(T))
        w1 = zeros(T, length(c1.ansatz.params))
        M.fit_bubble!(w1, method, a1, c1.coupling, zeros(T, qt, qx, 2), c1.ansatz)
        f1 = c1.ansatz.fit
        k1 = argmax([norm(view(f1.table, :, j)) for j in axes(f1.table, 2)])
        q1 = f1.table[:, k1] ./ norm(view(f1.table, :, k1))
        k2 = argmax([j == k1 ? -one(T) :
                     norm(f1.table[:, j] .- (q1' * view(f1.table, :, j)) .* q1)
                     for j in axes(f1.table, 2)])
        v2 = f1.table[:, k2] .- (q1' * view(f1.table, :, k2)) .* q1
        q2 = v2 ./ norm(v2)
        smp1 = zeros(T, qt, qx, 2)
        for q in 1:qt, r in 1:qx

            k = (q - 1) * qx + r
            smp1[q, r, 1] = (T(1000) * q1[k] + q2[k]) / f1.weighted[k]
        end
        M.fit_bubble!(w1, method, a1, c1.coupling, smp1, c1.ansatz)
        direct1 = transpose(f1.table) * view(f1.residual, :, 1)
        C1 = norm(view(f1.residual, :, 1)) * maximum(norm, eachcol(f1.table))
        @test maximum(abs, view(f1.correlations, :, 1) - direct1) ≤ 16 * eps(T) * C1
    end

    # 6. Direct `_scaled_norm` edge inputs across Float32, Float64 and BigFloat.
    @testset "_scaled_norm edge inputs" begin
        for T in (Float32, Float64, BigFloat)
            z_empty = M._scaled_norm(T[])
            @test z_empty isa T && iszero(z_empty)
            z_zeros = M._scaled_norm(zeros(T, 3))
            @test z_zeros isa T && iszero(z_zeros)
            z_neg = M._scaled_norm(T[-zero(T)])
            @test z_neg isa T && iszero(z_neg) && !signbit(z_neg)
            nf0 = nextfloat(zero(T))
            y_nf0 = M._scaled_norm(T[nf0])
            @test y_nf0 isa T && y_nf0 == nf0
            fmin = floatmin(T)
            y_fmin = M._scaled_norm(T[fmin])
            @test y_fmin isa T && y_fmin == fmin
            fmax2 = floatmax(T) / 2
            y_fmax2 = M._scaled_norm(T[fmax2])
            @test y_fmax2 isa T && y_fmax2 == fmax2
            fmax = floatmax(T)
            y_fmax = M._scaled_norm(T[fmax])
            @test y_fmax isa T && y_fmax == fmax
            v_inf = M._scaled_norm(T[T(Inf), one(T)])
            @test v_inf isa T && isinf(v_inf)
            v_nan1 = M._scaled_norm(T[T(NaN), one(T)])
            @test v_nan1 isa T && isnan(v_nan1)
            v_nan2 = M._scaled_norm(T[one(T), T(NaN)])
            @test v_nan2 isa T && isnan(v_nan2)
            # Negative largest magnitude exercises `abs(xi)` in the max scan.
            @test M._scaled_norm(T[-one(T), zero(T)]) == one(T)
            @test isapprox(M._scaled_norm(T[-T(3), T(2)]), hypot(T(3), T(2));
                rtol = 2 * eps(T))
            if T === Float32
                @test M._scaled_norm(Float32[8.766597f-23]) === 8.766597f-23
            elseif T === Float64
                @test M._scaled_norm(Float64[1.0e-160]) === 1.0e-160
            end
            if T !== BigFloat && Base.JLOptions().check_bounds != 1
                v_alloc = T[T(1.5), -T(2.25), T(0.75)]
                @test alloc_ctrl(v_alloc) > 0
                @test scaled_norm_alloc(v_alloc) == 0
            end
        end
    end

    # 7. Extreme `xspan` scales (normal and subnormal-table regimes) across Float32, Float64 and BigFloat.
    @testset "extreme xspan scales" begin
        scale_cases = [
            (Float32, 1.0f-9, 4, (4, 4), 1.0f0, true),
            (Float32, 1.0f-8, 4, (4, 4), 1.0f0, true),
            (Float32, 1.3f-8, 4, (4, 4), 1.0f0, true),
            (Float32, 1.0f9, 4, (4, 4), 1.0f0, true),
            (Float32, 3.7f9, 4, (4, 4), 1.0f0, true),
            (Float32, 1.0f-9, 2, (2, 2), 1.0f0, true),
            (Float32, 1.0f-8, 2, (2, 2), 1.0f0, true),
            (Float32, 1.3f-8, 2, (2, 2), 1.0f0, true),
            (Float32, 1.0f9, 2, (2, 2), 1.0f0, true),
            (Float32, 3.7f9, 2, (2, 2), 1.0f0, true),
            (Float32, 5.0f-9, 1, (1, 1), 1.0f0, true),
            (Float32, 1.3f-8, 1, (1, 1), 1.0f0, true),
            (Float32, 1.0f-15, 2, (2, 2), 1.0f6, true),
            (Float32, 1.0f-15, 4, (4, 4), 1.0f6, true),
            (Float64, 1.0e-65, 4, (4, 4), 1.0, true),
            (Float64, 3.7e-65, 4, (4, 4), 1.0, true),
            (Float64, 1.0e-63, 4, (4, 4), 1.0, true),
            (Float64, 1.0e65, 4, (4, 4), 1.0, true),
            (Float64, 3.7e65, 4, (4, 4), 1.0, true),
            (Float64, 1.0e-65, 2, (2, 2), 1.0, true),
            (Float64, 3.7e-65, 2, (2, 2), 1.0, true),
            (Float64, 1.0e-63, 2, (2, 2), 1.0, true),
            (Float64, 1.0e65, 2, (2, 2), 1.0, true),
            (Float64, 3.7e65, 2, (2, 2), 1.0, true),
            (Float64, 1.0e-64, 1, (1, 1), 1.0, true),
            (Float64, 1.0e-124, 2, (2, 2), 1.0e120, false),
            (Float64, 1.0e-124, 4, (4, 4), 1.0e120, false),
            (BigFloat, big"3.7e-65", 2, (2, 2), one(BigFloat), true),
            (BigFloat, big"3.7e65", 2, (2, 2), one(BigFloat), true)
        ]
        method = BubbleGreedy(nα = 3, nβ = 3, nγ = 3)
        for (T, L, ncells, nq, sc, finite_solution) in scale_cases
            p = WF.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xstep = L / T(4), xspan = (zero(T), L))
            St = min(4, ncells * nq[1] * nq[2])
            a = FixedBoundaryNetwork(Sx = 4, St = St, xspan = (zero(T), L),
                ncells = ncells, nq = nq, D = 1)
            c = cache(GeometricIntegrator(p, SpaceTimeGalerkin(a, FixedBoundary());
                solver = LevenbergMarquardt(),
                f_reltol = T === BigFloat ? big"1e-30" : fixed_boundary_f_reltol(T)))
            tb = a.tabulation
            fill!(c.coupling.phi, zero(T))
            fill!(c.coupling.ga, zero(T))
            fill!(c.coupling.gb, zero(T))
            sample = T[sc * sin(T(π) * x / L) * (one(T) + t)
                       for t in tb.tnode, x in tb.xnode, _ in 1:1]
            w = zeros(T, M.nparameters(a))
            M.fit_bubble!(w, method, a, c.coupling, sample, c.ansatz)
            f = c.ansatz.fit
            n_taken = count(!iszero, f.selected)
            @test eltype(w) === T
            @test n_taken == St
            Q = f.chosen[:, 1:n_taken]
            @test maximum(abs, Q' * Q - I) ≤ 16 * eps(T)
            if finite_solution
                A = f.table[:, f.selected[1:n_taken]]
                X_ref = A \ f.target
                @test all(isfinite, X_ref)
                @test all(isfinite, w)
                cond_or_1 = T === BigFloat ? one(T) :
                            cond(ldexp.(A, -exponent(maximum(abs, A))))
                @test M._scaled_norm(vec(f.coefficients[1:n_taken, :] - X_ref)) ≤
                      8 * eps(T) * max(one(T), cond_or_1) * M._scaled_norm(vec(X_ref))
            end
        end
    end
end
