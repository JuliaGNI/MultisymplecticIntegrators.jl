using ForwardDiff: ForwardDiff
using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
import GeometricSolvers as GS
using MultisymplecticIntegrators
using Random
using SimpleSplines
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, method, nlsolution,
                                 solutionstep, solver

const M = MultisymplecticIntegrators

_core_allocations(f::F, args...) where {F} = (f(args...); @allocated f(args...))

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
            tol = 8 * eps(T)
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
        end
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
              8 * eps(BigFloat) * max(one(BigFloat), maximum(abs, res_ref))
    end

    @testset "Dual, RunningError, hostile inputs, and zero-alloc TensorBSplineSlab, $T" for T in (
        Float64, Float32)
        h = T(0.37)
        a = TensorBSplineAnsatz(degree = (2, 3), ncells = (2, 6),
            xspan = (zero(T), one(T)), x_boundary = Dirichlet())
        tab = M.SlabTabulation(quadrature(a))
        qt, qx = M.nquadrature(tab.time), M.nquadrature(tab.space)
        nt, nx = tab.time.nbasis, tab.space.nbasis

        # ForwardDiff.Dual on zero primal preserves exact tangents:
        # uniform tangent yields zero exact time derivative by partition of unity;
        # time-and-space-varying tangents match direct 4-nested reference tangents.
        DT = ForwardDiff.Dual{Nothing, T, 1}
        u_d = zeros(DT, qt, qx, 1)
        v_d = zeros(DT, qt, qx, 1)
        w_d = zeros(DT, qt, qx, 1)
        sf_vd = zeros(DT, qt, nx)
        sf_sd = zeros(DT, qt, nx)
        c_unif = fill(ForwardDiff.Dual{Nothing}(zero(T), one(T)), nt, nx, 1)
        M.slab_values!(u_d, v_d, w_d, c_unif, tab, h, sf_vd, sf_sd)
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), u_d)
        @test maximum(abs, ForwardDiff.partials.(v_d, 1)) ≤ 8 * eps(T) / h
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), w_d)

        t_ax, x_ax = tab.time, tab.space
        c_tang = T[T(k) + T(0.3) * T(j) for k in 1:nt, j in 1:nx, _ in 1:1]
        c_dual = ForwardDiff.Dual{Nothing}.(zero(T), c_tang)
        M.slab_values!(u_d, v_d, w_d, c_dual, tab, h, sf_vd, sf_sd)
        u_tref, v_tref, w_tref = zeros(T, qt, qx, 1), zeros(T, qt, qx, 1),
        zeros(T, qt, qx, 1)
        for q in 1:qt, r in 1:qx

            val, vel, grad = zero(T), zero(T), zero(T)
            for k in axes(t_ax.index, 2)
                ik = t_ax.index[q, k]
                ik == 0 && continue
                for l in axes(x_ax.index, 2)
                    jl = x_ax.index[r, l]
                    jl == 0 && continue
                    cv = c_tang[ik, jl, 1]
                    val += cv * t_ax.value[q, k] * x_ax.value[r, l]
                    vel += cv * t_ax.slope[q, k] * x_ax.value[r, l]
                    grad += cv * t_ax.value[q, k] * x_ax.slope[r, l]
                end
            end
            u_tref[q, r, 1] = val
            v_tref[q, r, 1] = vel / h
            w_tref[q, r, 1] = grad
        end
        @test maximum(abs, ForwardDiff.partials.(u_d, 1) .- u_tref) ≤
              8 * eps(T) * max(one(T), maximum(abs, u_tref))
        @test maximum(abs, ForwardDiff.partials.(v_d, 1) .- v_tref) ≤
              8 * eps(T) * max(one(T), maximum(abs, v_tref))
        @test maximum(abs, ForwardDiff.partials.(w_d, 1) .- w_tref) ≤
              8 * eps(T) * max(one(T), maximum(abs, w_tref))
        @test maximum(abs, ForwardDiff.partials.(v_d, 1)) > T(1)
        res_d = zeros(DT, nt, nx, 1)
        M.interior_weak_form!(res_d, u_d, v_d, w_d, tab, h, sf_vd, sf_sd)
        res_tref = zeros(T, nt, nx, 1)
        for q in 1:qt, r in 1:qx

            ω = t_ax.weight[q] * x_ax.weight[r]
            zu = h * ω * u_tref[q, r, 1]
            zv = ω * v_tref[q, r, 1]
            zw = h * ω * w_tref[q, r, 1]
            for k in axes(t_ax.index, 2)
                ik = t_ax.index[q, k]
                ik == 0 && continue
                for l in axes(x_ax.index, 2)
                    jl = x_ax.index[r, l]
                    jl == 0 && continue
                    res_tref[ik, jl, 1] += zu * t_ax.value[q, k] * x_ax.value[r, l] +
                                           zv * t_ax.slope[q, k] * x_ax.value[r, l] +
                                           zw * t_ax.value[q, k] * x_ax.slope[r, l]
                end
            end
        end
        @test maximum(abs, ForwardDiff.partials.(res_d, 1) .- res_tref) ≤
              8 * eps(T) * max(one(T), maximum(abs, res_tref))
        @test any(e -> !iszero(ForwardDiff.partials(e, 1)), res_d)

        # RunningError{T}: value agrees with primal and bounds are positive
        RE = M.RunningError{T}
        rng = Xoshiro(709)
        c_p = T[2 * rand(rng) - 1 for _ in 1:nt, _ in 1:nx, _ in 1:1]
        sf_v = zeros(T, qt, nx)
        sf_s = zeros(T, qt, nx)
        u_p, v_p, w_p = zeros(T, qt, qx, 1), zeros(T, qt, qx, 1), zeros(T, qt, qx, 1)
        M.slab_values!(u_p, v_p, w_p, c_p, tab, h, sf_v, sf_s)
        u_r, v_r, w_r = zeros(RE, qt, qx, 1), zeros(RE, qt, qx, 1), zeros(RE, qt, qx, 1)
        M.slab_values!(
            u_r, v_r, w_r, RE.(c_p), tab, h, zeros(RE, qt, nx), zeros(RE, qt, nx))
        @test isapprox(getfield.(u_r, :value), u_p; rtol = 8 * eps(T))
        @test isapprox(getfield.(v_r, :value), v_p; rtol = 8 * eps(T))
        @test isapprox(getfield.(w_r, :value), w_p; rtol = 8 * eps(T))
        @test all(e -> e.bound ≥ zero(T), u_r) && any(e -> e.bound > zero(T), v_r)

        # Hostile scalar magnitudes and non-finite propagation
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
