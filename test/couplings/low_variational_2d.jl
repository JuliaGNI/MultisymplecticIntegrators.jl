using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, UniformMesh, (..)
using Test

const M = MultisymplecticIntegrators

@testset "Low variational 2D2V per-axis guards" begin
    @testset "Per-axis cell-split midpoint threshold, $T" for T in (Float32, Float64)
        vs = ((-T(4), T(4)), (-T(4), T(4)))
        c = T[0.3, -1.1, 0.8, 0.0]
        gl_xi = T[-sqrt(T(3) / 5), zero(T), sqrt(T(3) / 5)]
        gl_w = T[5 / 9, 8 / 9, 5 / 9]
        brk(basis) = Vector{T}(M.breakpoints(M.mesh(basis)))
        far = T === Float32 ? T(2)^20 : T(2)^49

        function eval_1d(basis, coeffs, s)
            vals = zeros(T, M.degree(basis) + 1)
            j0 = M.evaluate_all!(vals, basis, s)
            return sum(coeffs[M.basis_index(basis, j0 + k)] * vals[k + 1]
            for k in 0:M.degree(basis))
        end

        # Large x coordinate, move in y alone across the knot at y = 1/4:
        # 16 eps(T) |x0| = 2, while y moves by 0.25.
        xs_far_x = ((far, far + one(T)), (zero(T), one(T)))
        ans_x = LowFlowMap2DAnsatz(; degree = 2, ncells = 4, xspan = xs_far_x, vspan = vs,
            nparticles = 2)
        xb, yb = ans_x.xbasis, ans_x.ybasis
        Phi_y = [c[j] for _ in 1:M.nbasis(xb), j in 1:M.nbasis(yb)]
        bufs = [zeros(T, 3) for _ in 1:4]
        x0, y0, y1 = far + T(0.5), T(0.125), T(0.375)
        g_avg_y = M._low2d_eval_grad_cellsplit!(bufs..., xb, yb, brk(xb), brk(yb),
            gl_xi, gl_w, Phi_y, x0, y0, x0, y1,
            far, far + one(T), one(T), zero(T), one(T), one(T))
        exact_y = (eval_1d(yb, c, y1) - eval_1d(yb, c, y0)) / (y1 - y0)
        mid_y = M._low2d_eval_grad_point!(bufs..., xb, yb, Phi_y, x0, T(0.5) * (y0 + y1))[2]
        @test isapprox(g_avg_y[2], exact_y; rtol = 8 * eps(T))
        @test abs(mid_y - exact_y) > T(0.5)

        # Symmetric case: large y coordinate, move in x alone across the knot at x = 1/4.
        xs_far_y = ((zero(T), one(T)), (far, far + one(T)))
        ans_y = LowFlowMap2DAnsatz(; degree = 2, ncells = 4, xspan = xs_far_y, vspan = vs,
            nparticles = 2)
        xb2, yb2 = ans_y.xbasis, ans_y.ybasis
        Phi_x = [c[i] for i in 1:M.nbasis(xb2), _ in 1:M.nbasis(yb2)]
        y0_far, x0_s, x1_s = far + T(0.5), T(0.125), T(0.375)
        g_avg_x = M._low2d_eval_grad_cellsplit!(bufs..., xb2, yb2, brk(xb2), brk(yb2),
            gl_xi, gl_w, Phi_x, x0_s, y0_far, x1_s, y0_far,
            zero(T), one(T), one(T), far, far + one(T), one(T))
        exact_x = (eval_1d(xb2, c, x1_s) - eval_1d(xb2, c, x0_s)) / (x1_s - x0_s)
        mid_x = M._low2d_eval_grad_point!(
            bufs..., xb2, yb2, Phi_x, T(0.5) * (x0_s + x1_s), y0_far)[1]
        @test isapprox(g_avg_x[1], exact_x; rtol = 8 * eps(T))
        @test abs(mid_x - exact_x) > T(0.5)
    end

    @testset "High-aspect-ratio dense 2D Poisson keeps long-axis modes" begin
        # GeneralMesh selects `_Low2DDensePoisson` on Float32. At L = 400, the long-axis
        # physical eigenvalues scale as 1 / L^2 and sit below 100 eps(Float32) times the
        # short-axis maximum eigenvalue, so per-axis constant-mode zeroing is required.
        T = Float32
        vs = ((-T(4), T(4)), (-T(4), T(4)))
        L_long = 400.0f0

        f0_y(x, y, vx, vy, p) = (one(T) + p.α * cos(p.k * y)) * exp(-(vx^2 + vy^2) / T(2))
        function long_y_run(Ly::Float32)
            xs = ((0.0f0, 1.0f0), (0.0f0, Ly))
            prob = LowVlasov2DProblem(; initial_distribution = f0_y,
                params = (k = 2.0f0 * Float32(π) / Ly, α = 0.5f0),
                timespan = (0.0f0, 0.1f0), timestep = 0.1f0, xspan = xs, vspan = vs)
            xm = UniformMesh(4, 0.0f0 .. 1.0f0)
            ym = GeneralMesh(collect(range(0.0f0, Ly; length = 5)))
            ans = LowFlowMap2DAnsatz(; degree = (2, 2), xmesh = xm, ymesh = ym,
                vspan = vs, nparticles = (2, 8, 2, 2), seeding = :tensor)
            po = M._build_low2d_poisson(ans)
            @test po isa M._Low2DDensePoisson{Float32}
            @test count(iszero, po.inv_lam) == 1
            return integrate(prob, SpaceTimeGalerkin(ans))
        end

        ref_y = long_y_run(1.0f0)
        res_y = long_y_run(L_long)
        @test ref_y.converged && res_y.converged
        @test ref_y.electric_energy[1] > 1.0f-3
        @test isapprox(res_y.electric_energy[1] / L_long^3, ref_y.electric_energy[1];
            rtol = 64 * eps(Float32))

        f0_x(x, y, vx, vy, p) = (one(T) + p.α * cos(p.k * x)) * exp(-(vx^2 + vy^2) / T(2))
        function long_x_run(Lx::Float32)
            xs = ((0.0f0, Lx), (0.0f0, 1.0f0))
            prob = LowVlasov2DProblem(; initial_distribution = f0_x,
                params = (k = 2.0f0 * Float32(π) / Lx, α = 0.5f0),
                timespan = (0.0f0, 0.1f0), timestep = 0.1f0, xspan = xs, vspan = vs)
            xm = GeneralMesh(collect(range(0.0f0, Lx; length = 5)))
            ym = UniformMesh(4, 0.0f0 .. 1.0f0)
            ans = LowFlowMap2DAnsatz(; degree = (2, 2), xmesh = xm, ymesh = ym,
                vspan = vs, nparticles = (8, 2, 2, 2), seeding = :tensor)
            po = M._build_low2d_poisson(ans)
            @test po isa M._Low2DDensePoisson{Float32}
            @test count(iszero, po.inv_lam) == 1
            return integrate(prob, SpaceTimeGalerkin(ans))
        end

        ref_x = long_x_run(1.0f0)
        res_x = long_x_run(L_long)
        @test ref_x.converged && res_x.converged
        @test ref_x.electric_energy[1] > 1.0f-3
        @test isapprox(res_x.electric_energy[1] / L_long^3, ref_x.electric_energy[1];
            rtol = 64 * eps(Float32))
    end
end
