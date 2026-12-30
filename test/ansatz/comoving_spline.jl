using ForwardDiff: ForwardDiff
using GeometricBase: parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, integrate!, nlsolution,
                                residual!, reset!, solutionstep
using GeometricSolutions: GeometricSolution, timesteps
import GeometricSolvers as GS
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using Random: Xoshiro
using SimpleSplines
using Symbolics
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")

# Smooth graded periodic mesh on `[0, 2π]` concentrating cells near `x_center` with strength `beta`.
function graded_periodic_mesh(::Type{T}, ncells_x::Integer, x_center::T;
        beta::T = T(0.68)) where {T <: AbstractFloat}
    L = T(2π)
    pts = Vector{T}(undef, ncells_x + 1)
    for i in 0:ncells_x
        s = T(i) / T(ncells_x)
        pts[i + 1] = L * (s - beta * sin(2 * T(π) * (s - x_center / L)) / (2 * T(π)))
    end
    pts[1] = zero(T)
    pts[end] = L
    return GeneralMesh(pts)
end

@testset "Co-moving periodic B-spline ansatz" begin
    @testset "Construction, defaults, and edge guards" for T in (Float64, Float32)
        L = T(2π)
        gmesh = graded_periodic_mesh(T, 12, T(π))
        a_def = CoMovingSplineAnsatz(degree = 2, xmesh = gmesh)
        @test xspan(a_def) === (zero(T), L)
        @test ncells(a_def) == (1, 12)
        @test degree(a_def) == (2, 2)
        @test !is_linear_in_coefficients(a_def)
        @test eltype(space_quadrature_nodes(a_def)) === T

        a_sc = CoMovingSplineAnsatz(degree = (1, 3), ncells = 2, xmesh = gmesh)
        @test ncells(a_sc) == (2, 12)

        a_uni = CoMovingSplineAnsatz(degree = (1, 2), ncells = (1, 8),
            xspan = (zero(T), L))
        @test ncells(a_uni) == (1, 8)

        # Degree, cell count, span, and mesh guards
        @test_throws r"^ArgumentError: degree must be ≥ 1 in the time direction, got \(0, 2\)$" CoMovingSplineAnsatz(
            degree = (0, 2), ncells = (1, 8), xspan = (zero(T), L))
        @test_throws r"^ArgumentError: degree must be ≥ 1 in the space direction, got \(2, 0\)$" CoMovingSplineAnsatz(
            degree = (2, 0), ncells = (1, 8), xspan = (zero(T), L))
        @test_throws r"^ArgumentError: ncells\[2\] must be ≥ 4 for periodic splines, got 3$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 3), xspan = (zero(T), L))
        small_mesh = UniformMesh(3, zero(T) .. L)
        @test_throws r"^ArgumentError: xmesh must have ≥ 4 cells for periodic splines, got 3$" CoMovingSplineAnsatz(
            degree = 2, xmesh = small_mesh)
        @test_throws r"^ArgumentError: xspan must increase, got .*$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 8), xspan = (L, zero(T)))
        @test_throws r"^ArgumentError: xspan must be finite, got .*$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 8), xspan = (T(NaN), L))
        @test_throws r"^ArgumentError: xmesh span .* does not match xspan .*$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 12), xspan = (zero(T), T(1)), xmesh = gmesh)
        @test_throws r"^ArgumentError: ncells\[2\] \(10\) does not match ncells\(xmesh\) \(12\)$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 10), xspan = (zero(T), L), xmesh = gmesh)
        O = T === Float64 ? Float32 : Float64
        nd_mesh = UniformMesh(6, O(0.1) .. O(1.0))
        @test_throws r"^ArgumentError: xmesh element type .* does not match xspan type .*$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 6), xspan = (T(0.1), one(T)), xmesh = nd_mesh)
        @test_throws r"^ArgumentError: ncells must be given when xmesh is not provided$" CoMovingSplineAnsatz(
            degree = 2, xspan = (zero(T), L))
        @test_throws r"^ArgumentError: xspan must be given when xmesh is not provided$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 8))
        @test_throws r"^ArgumentError: ncells\[1\] must be ≥ 1, got 0$" CoMovingSplineAnsatz(
            degree = 2, ncells = (0, 8), xspan = (zero(T), L))
        @test_throws r"^ArgumentError: ncells\[1\] must be ≥ 1, got 0$" CoMovingSplineAnsatz(
            degree = 2, ncells = 0, xmesh = gmesh)
        @test_throws r"^ArgumentError: n must be ≥ 1, got \(0, 0\)$" CoMovingSplineAnsatz(
            degree = 2, ncells = (1, 8), xspan = (zero(T), L), n = 0)

        # `n` sets the Gauss–Legendre node count per cell in each direction
        a_n = CoMovingSplineAnsatz(degree = (1, 2), ncells = (1, 8), xspan = (zero(T), L),
            n = (2, 4))
        @test length(space_quadrature_nodes(a_n)) == 4 * 8
        @test length(space_quadrature_nodes(a_uni)) == 3 * 8

        # Coupling and linear_solver guards
        u0(t, x, p) = T(0.3) * cos(x)
        v0(t, x, p) = zero(T)
        w0(t, x, p) = -T(0.3) * sin(x)
        sols = (u = field_exact(u0, 1), v = field_exact(v0, 1), w = field_exact(w0, 1))
        prob = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), L), xstep = L / 16, params = (c = one(T),))
        for bad_c in (WeakInitialCondition(), WeakInitialAndBoundaryConditions())
            @test_throws r"^ArgumentError: .* cannot pair with a CoMovingSplineAnsatz; a CoMovingSplineAnsatz takes CoefficientRestriction$" GeometricIntegrator(
                prob, SpaceTimeGalerkin(a_uni, bad_c))
        end
        @test_throws r"^ArgumentError: HardConstraintLifting cannot pair with a CoMovingSplineAnsatz.*$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_uni, HardConstraintLifting()))
        @test_throws r"^ArgumentError: FixedBoundary takes a FixedBoundaryNetwork, got CoMovingSplineAnsatz$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_uni, FixedBoundary()))
        @test_throws r"^ArgumentError: linear_solver = true needs an ansatz whose step is affine in its unknowns; CoMovingSplineAnsatz is not$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_uni, CoefficientRestriction(); linear_solver = true))

        # Space-dependent densities and forced problems are refused explicitly
        u_sym = Symbolics.variable(:u)
        v_sym = Symbolics.variable(:v)
        w_sym = Symbolics.variable(:w)
        x_sym = Symbolics.variable(:x)
        sd_params = (x = zero(T),)
        sd_dens = LagrangianDensity(
            (v_sym^2 - w_sym^2 - (one(T) + T(0.2) * cos(x_sym)) * u_sym^2) / 2,
            u_sym, v_sym, w_sym; params = sd_params)
        prob_sd = LagrangianPDEProblem(sd_dens;
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), L), xstep = L / 16, params = sd_params)
        @test_throws r"^ArgumentError: CoMovingSplineAnsatz requires a translation-invariant density \(parameters without key :x\)$" GeometricIntegrator(
            prob_sd, SpaceTimeGalerkin(a_uni, CoefficientRestriction()))

        prob_forced = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), L), xstep = L / 16, params = (c = one(T),),
            forcing = (t, x, p) -> T(0.1) * sin(x - t))
        @test_throws r"^ArgumentError: CoMovingSplineAnsatz does not support forced problems \(forcing !== nothing\)$" GeometricIntegrator(
            prob_forced, SpaceTimeGalerkin(a_uni, CoefficientRestriction()))

        # A wrong element type or span is refused when the integrator is built
        a_32_64 = CoMovingSplineAnsatz(degree = (1, 2), ncells = (1, 8),
            xspan = (zero(O), O(2π)))
        @test_throws r"^ArgumentError: the ansatz element type .* does not match the problem's .*$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_32_64, CoefficientRestriction()))
        a_half = CoMovingSplineAnsatz(degree = (1, 2), ncells = (1, 8),
            xspan = (zero(T), L / 2))
        @test_throws r"^ArgumentError: the ansatz xspan .* does not match the problem's .*$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_half, CoefficientRestriction()))

        # Uniform periodic mesh converges via default truncated-SVD Newton
        m_uni = SpaceTimeGalerkin(a_uni, CoefficientRestriction())
        res_u = integrate(prob, m_uni)
        @test all(res_u.stats.converged)
        assert_no_upcast(res_u.solution.u[end], T)

        # A field with no slope leaves the shift out of the field, so the shift columns of the
        # Jacobian vanish; the default truncated SVD solves the slab, where an LU stops in Float64
        u_c(t, x, p) = T(0.3)
        v_c(t, x, p) = T(0.1)
        w_c(t, x, p) = zero(T)
        sols_c = (u = field_exact(u_c, 1), v = field_exact(v_c, 1), w = field_exact(w_c, 1))
        prob_c = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols_c, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols_c, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), L), xstep = L / 16, params = (c = one(T),))
        res_c = integrate(prob_c, m_uni)
        @test all(res_c.stats.converged)
        @test maximum(res_c.stats.residuals) < (T === Float64 ? T(1e-10) : T(5e-3))
    end

    @testset "Periodic LinearTransport sharp pulse beats equal-DOF uniform B-splines" for T in (
        Float64, Float32)
        L = T(2π)
        c_vel = one(T)
        tend = T(2.0)
        h = T(0.1)
        # Sharp two-peak periodic pulse centred near π
        f_pulse(x) = exp(T(-22) * (one(T) - cos(x - T(π)))) +
                     T(0.6) * exp(T(-35) * (one(T) - cos(x - (T(π) + T(0.35)))))
        df_pulse(x) = T(-22) * sin(x - T(π)) * exp(T(-22) * (one(T) - cos(x - T(π)))) +
                      T(0.6) * T(-35) * sin(x - (T(π) + T(0.35))) *
                      exp(T(-35) * (one(T) - cos(x - (T(π) + T(0.35)))))
        u_ex(t, x, p) = (f_pulse(x - p.c * t), zero(T))
        v_ex(t, x, p) = (-p.c * df_pulse(x - p.c * t), zero(T))
        w_ex(t, x, p) = (df_pulse(x - p.c * t), zero(T))
        sols = (
            u = field_exact(u_ex, 2), v = field_exact(v_ex, 2), w = field_exact(w_ex, 2))
        prob = LagrangianPDEProblem(LinearTransport.density();
            D = 2,
            ics_function = (x, p) -> field_initial_data(sols, x, p, 2, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 2, (zero(T), L)),
            solutions = sols,
            timespan = (zero(T), tend),
            timestep = h,
            xspan = (zero(T), L),
            xstep = L / 256,
            params = (c = c_vel,))

        Nb = 18
        gmesh = graded_periodic_mesh(T, Nb, T(π); beta = T(0.72))
        a_cm = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = gmesh)
        m_cm = SpaceTimeGalerkin(a_cm, CoefficientRestriction())
        res_cm = integrate(prob, m_cm)
        @test all(res_cm.stats.converged)
        assert_no_upcast(res_cm.solution.u[end], T)
        @test maximum(res_cm.stats.residuals) < (T === Float64 ? T(1e-10) : T(5e-3))

        # Equal-DOF uniform periodic TensorBSplineAnsatz (Nb + 1 spatial cells)
        a_uni = TensorBSplineAnsatz(degree = (1, 3), ncells = (1, Nb + 1),
            xspan = (zero(T), L), x_boundary = Periodic())
        m_uni = SpaceTimeGalerkin(a_uni, CoefficientRestriction())
        res_uni = integrate(prob, m_uni)
        @test all(res_uni.stats.converged)

        grid = collect(xgrid(prob))
        nx_eval = length(grid) - 1
        exact_end = T[f_pulse(grid[i] - c_vel * tend) for i in 1:nx_eval]
        l2_cm = norm(res_cm.solution.u[end][1:nx_eval] .- exact_end) * sqrt(L / nx_eval)
        l2_uni = norm(res_uni.solution.u[end][1:nx_eval] .- exact_end) * sqrt(L / nx_eval)
        @test l2_uni / l2_cm > T(4.0)
    end

    @testset "Periodic SineGordon energy conservation and order-2 convergence" for T in (
        Float64, Float32)
        L = T(2π)
        f_sg(x) = T(0.8) * exp(T(-8) * (one(T) - cos(x - T(π))))
        df_sg(x) = T(-6.4) * sin(x - T(π)) * exp(T(-8) * (one(T) - cos(x - T(π))))
        u_sg(t, x, p) = f_sg(x)
        v_sg(t, x, p) = -T(0.4) * df_sg(x)
        w_sg(t, x, p) = df_sg(x)
        sols = (
            u = field_exact(u_sg, 1), v = field_exact(v_sg, 1), w = field_exact(w_sg, 1))
        prob = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.8)),
            timestep = T(0.04),
            xspan = (zero(T), L),
            xstep = L / 64,
            params = (c = one(T),))

        gmesh = graded_periodic_mesh(T, 10, T(π); beta = T(0.5))
        a_sg = CoMovingSplineAnsatz(degree = (2, 2), ncells = 1, xmesh = gmesh)
        m_sg = SpaceTimeGalerkin(a_sg, CoefficientRestriction())
        res_sg = integrate(prob, m_sg)
        @test all(res_sg.stats.converged)
        assert_no_upcast(res_sg.solution.u[end], T)
        @test maximum(res_sg.stats.residuals) < (T === Float64 ? T(1e-8) : T(1e-3))
        eerr = energy_error(prob, m_sg, res_sg.traces)
        @test eltype(eerr) === T
        # The bound is the drift `1e-3` relative to the first stored energy `E₀_old` of the density
        # `½(c v² − w²) + 1 + cos u`, whose vacuum has the energy density `−2`, carried to the first
        # stored energy `E₀_new` of `SineGordon.density`, whose vacuum has zero energy. The two
        # energies differ by the constant `2 L` and their drifts not at all, so the bound
        # `1e-3 |E₀_old / E₀_new|` holds the same absolute drift.
        E₀_new = MultisymplecticIntegrators.step_energy(prob.density, prob.params,
            MultisymplecticIntegrators.space_quadrature_weights(a_sg), first(res_sg.traces),
            1, Val(1))
        E₀_old = E₀_new - 2 * L
        ratio = abs(E₀_old / E₀_new)
        @test 10.2 < ratio < 10.4
        @test maximum(eerr) < T(1e-3) * ratio

        # 4-level asymptotic order-2 temporal refinement in Float64
        if T === Float64
            tend_conv = 0.24
            dts = (0.02, 0.01, 0.005, 0.0025)
            a_conv = CoMovingSplineAnsatz(degree = (1, 2), ncells = 1, xmesh = gmesh)
            m_conv = SpaceTimeGalerkin(a_conv, CoefficientRestriction())
            p_ref = LagrangianPDEProblem(SineGordon.density(params = (c = 1.0,));
                ics_function = (x, p) -> field_initial_data(sols, x, p, 1, 0.0),
                bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (0.0, L)),
                timespan = (0.0, tend_conv), timestep = 0.000625,
                xspan = (0.0, L), xstep = L / 64, params = (c = 1.0,))
            r_ref = integrate(p_ref, m_conv; f_abstol = 1e-12, f_reltol = 1e-12)
            @test all(r_ref.stats.converged)
            @test maximum(r_ref.stats.residuals) < 1e-11
            u_ref = r_ref.solution.u[end]
            errs = Float64[]
            for dt in dts
                p_dt = LagrangianPDEProblem(SineGordon.density(params = (c = 1.0,));
                    ics_function = (x, p) -> field_initial_data(sols, x, p, 1, 0.0),
                    bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (0.0, L)),
                    timespan = (0.0, tend_conv), timestep = dt,
                    xspan = (0.0, L), xstep = L / 64, params = (c = 1.0,))
                r_dt = integrate(p_dt, m_conv; f_abstol = 1e-12, f_reltol = 1e-12)
                @test all(r_dt.stats.converged)
                @test maximum(r_dt.stats.residuals) < 1e-11
                push!(errs, maximum(abs, r_dt.solution.u[end] .- u_ref))
            end
            for k in 1:3
                order = log2(errs[k] / errs[k + 1])
                @test 1.85 < order < 2.15
            end
        end
    end

    @testset "Inference and JET on CoMovingSplineAnsatz" for T in (Float64, Float32)
        L = T(2π)
        gmesh = graded_periodic_mesh(T, 8, T(π); beta = T(0.4))
        a = CoMovingSplineAnsatz(degree = (1, 2), ncells = 1, xmesh = gmesh)
        u0(t, x, p) = T(0.3) * cos(x)
        v0(t, x, p) = zero(T)
        w0(t, x, p) = -T(0.3) * sin(x)
        sols = (u = field_exact(u0, 1), v = field_exact(v0, 1), w = field_exact(w0, 1))
        prob = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), L), xstep = L / 16, params = (c = one(T),))
        int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
        c = cache(int)
        x = copy(nlsolution(c))
        b = similar(x)
        args = (b, x, nothing, parameters(prob), int)
        @test (@inferred residual!(args...)) === nothing
        @test (@inferred cache(int, T)) === c
        if JET.JET_AVAILABLE
            reports = JET.get_reports(JET.report_opt(residual!, typeof.(args);
                target_modules = (MultisymplecticIntegrators,)))
            @test isempty(reports)
        end
    end

    @testset "shifted periodic output evaluation, scales, and NaN propagation, $T" for T in (
        Float64, Float32)
        L = T(2π)
        for (name, a) in (
            ("uniform p=2",
            CoMovingSplineAnsatz(degree = (2, 2), ncells = (1, 8), xspan = (zero(T), L))),
            ("graded p=3",
            CoMovingSplineAnsatz(degree = (2, 3), ncells = 1,
                xmesh = graded_periodic_mesh(T, 8, T(π); beta = T(0.45)))))
            u0(t, x, p) = T(0.4) * cos(x) + T(0.15) * sin(2 * x)
            v0(t, x, p) = T(0.2) * sin(x)
            w0(t, x, p) = -T(0.4) * sin(x) + T(0.3) * cos(2 * x)
            sols = (u = field_exact(u0, 1), v = field_exact(v0, 1), w = field_exact(w0, 1))
            prob = LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
                ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
                bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
                timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), L), xstep = L / 23, params = (c = T(0.5),))
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
            c = cache(int)
            s = c.ansatz
            rng = Xoshiro(20261222)
            for idx in eachindex(s.coeffs)
                s.coeffs[idx] = T(2 * rand(rng) - 1)
            end
            # Shift across both periodic boundaries so periodic wrapping is exercised
            for shift_val in (T(0.37), T(-0.83), T(L - 0.01), zero(T))
                s.shifts .= T[shift_val * T(k) / T(length(s.shifts))
                              for k in eachindex(s.shifts)]
                s.shifts[end] = shift_val
                n_out = length(s.output.points)
                u_got = zeros(T, n_out, 1)
                v_got = zeros(T, n_out, 1)
                w_got = zeros(T, n_out, 1)
                h = timestep(prob)
                MultisymplecticIntegrators.top_values!(u_got, v_got, w_got, s, s.output, h)
                @test eltype(u_got) === T && eltype(v_got) === T && eltype(w_got) === T
                # Independent dense reference via evaluate(xb, j, ξ) over 1:nx
                u_ref = zeros(T, n_out, 1)
                v_ref = zeros(T, n_out, 1)
                w_ref = zeros(T, n_out, 1)
                nt, nx, _ = size(s.coeffs)
                s_dot = MultisymplecticIntegrators._top_shift_velocity(s, h)
                xb = s.xbasis
                for i in 1:n_out
                    ξ = MultisymplecticIntegrators.wrap_periodic(
                        s.output.points[i] -
                        shift_val, zero(T), L)
                    for j in 1:nx
                        vj = T(evaluate(xb, j, ξ))
                        sj = T(evaluate(xb, j, ξ, 1))
                        td = sum(s.coeffs[k, j, 1] * s.top_derivatives[k, 2]
                        for k in 1:nt) / h
                        ct = s.coeffs[nt, j, 1]
                        u_ref[i, 1] += ct * vj
                        w_ref[i, 1] += ct * sj
                        v_ref[i, 1] += td * vj - s_dot * ct * sj
                    end
                end
                @test maximum(abs, u_got .- u_ref) ≤
                      8 * eps(T) * max(one(T), maximum(abs, u_ref))
                @test maximum(abs, v_got .- v_ref) ≤
                      8 * eps(T) * max(one(T), maximum(abs, v_ref))
                @test maximum(abs, w_got .- w_ref) ≤
                      8 * eps(T) * max(one(T), maximum(abs, w_ref))
            end
            # Zero allocations on warm residual! and top_values!
            sol = GeometricSolution(prob)
            ss = solutionstep(int, sol[0])
            reset!(ss, timesteps(sol)[1])
            MultisymplecticIntegrators.slab_bottom!(c, c.coupling, prob, a, current(ss))
            x = T[0.5 * (2 * rand(rng) - 1) for _ in 1:length(nlsolution(c))]
            b = zeros(T, length(x))
            u_buf = zeros(T, length(s.output.points), 1)
            v_buf = similar(u_buf)
            w_buf = similar(u_buf)
            if Base.JLOptions().check_bounds != 1
                # skipped where a run forces --check-bounds=yes
                @test min_allocated(collect, x) > 0
                @test min_allocated(residual!, b, x, nothing, parameters(prob), int) == 0
                @test min_allocated(MultisymplecticIntegrators.top_values!,
                    u_buf, v_buf, w_buf, s, s.output, timestep(prob)) == 0
            end
            # Extreme scales 3e8 and 3e-8 on linear wave residual (hold shift = 0 for linearity)
            if name == "uniform p=2"
                nf = MultisymplecticIntegrators.free_rows(CoefficientRestriction(), a)
                nx = MultisymplecticIntegrators.nspace_functions(a)
                x_lin = copy(x)
                x_lin[(nf * nx + 1):end] .= zero(T)
                c.coupling.bottom_c .= zero(T)
                c.coupling.flux_c .= zero(T)
                c.coupling.flux_s .= zero(T)
                b_unit = zeros(T, length(x_lin))
                residual!(b_unit, x_lin, nothing, parameters(prob), int)
                for scale in (T(3e8), T(3e-8))
                    b_sc = zeros(T, length(x_lin))
                    residual!(b_sc, scale .* x_lin, nothing, parameters(prob), int)
                    @test eltype(b_sc) === T
                    @test all(isfinite, b_sc)
                    # The rows are linear and homogeneous in x_lin, so the bound is relative to
                    # the scaled rows alone: a floor of 1 would make it vacuous at 3e-8. The
                    # scale is no power of two, so the two runs round each row's quadrature sum
                    # independently, by ≤ 2 n eps of the sum of its n terms; that worst case is
                    # above the literal, the difference measures ≤ 3 eps of the largest row, and
                    # the literal keeps a margin of 10 over it.
                    @test maximum(abs, b_sc[1:(nf * nx)] .- scale .* b_unit[1:(nf * nx)]) ≤
                          32 * eps(T) * maximum(abs, scale .* b_unit[1:(nf * nx)])
                end
                # NaN propagation in residual!
                x_nan = copy(x)
                x_nan[1] = T(NaN)
                b_nan = zeros(T, length(x_nan))
                @test residual!(b_nan, x_nan, nothing, parameters(prob), int) === nothing
                @test any(isnan, b_nan)
            end
            # NaN and ±Inf shift propagation in top_values! and top_field!
            fill!(s.coeffs, T(0.1))
            n_out = length(s.output.points)
            u_nf = zeros(T, n_out, 1)
            v_nf = zeros(T, n_out, 1)
            w_nf = zeros(T, n_out, 1)
            h_nf = timestep(prob)
            for bad_shift in (T(NaN), T(Inf), T(-Inf))
                s.shifts .= bad_shift
                @test MultisymplecticIntegrators.top_values!(
                    u_nf, v_nf, w_nf, s, s.output, h_nf) === nothing
                @test eltype(u_nf) === T && eltype(v_nf) === T && eltype(w_nf) === T
                @test all(isnan, u_nf) && all(isnan, v_nf) && all(isnan, w_nf)
                @test MultisymplecticIntegrators.top_field!(
                    u_nf, v_nf, w_nf, c,
                    MultisymplecticIntegrators.output_evaluation(s), prob) === nothing
                @test all(isnan, u_nf) && all(isnan, v_nf) && all(isnan, w_nf)
            end
            # Non-finite output point propagates NaN only at that point while finite points stay finite
            s.shifts .= zero(T)
            pts_nf = copy(s.output.points)
            pts_nf[2] = T(NaN)
            e_nf = MultisymplecticIntegrators.ShiftedOutputEvaluation(pts_nf)
            @test MultisymplecticIntegrators.top_values!(
                u_nf, v_nf, w_nf, s, e_nf, h_nf) === nothing
            @test isnan(u_nf[2, 1]) && isnan(v_nf[2, 1]) && isnan(w_nf[2, 1])
            @test isfinite(u_nf[1, 1]) && isfinite(v_nf[1, 1]) && isfinite(w_nf[1, 1])
        end
    end

    @testset "The trace holds its physical points, $T, on ($a, $b)" for T in (Float64, Float32),
        (a, b) in ((0, 1), (-1, 1))

        x₀, L = T(a), T(b - a)
        σ = L / 25
        offset(x) = mod(x - x₀, L) - L / 2
        pulse(x) = exp(-offset(x)^2 / (2 * σ^2))
        dpulse(x) = -offset(x) / σ^2 * pulse(x)
        sols = (u = field_exact((t, x, p) -> (pulse(x - t), zero(T)), 2),
            v = field_exact((t, x, p) -> (-dpulse(x - t), zero(T)), 2),
            w = field_exact((t, x, p) -> (dpulse(x - t), zero(T)), 2))
        prob = LagrangianPDEProblem(
            LinearTransport.density(; params = (c = one(T),)); D = 2,
            ics_function = (x, p) -> field_initial_data(sols, x, p, 2, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 2, (x₀, T(b))),
            solutions = sols, timespan = (zero(T), T(0.5)), timestep = T(0.025),
            xspan = (x₀, T(b)), xstep = L / 64, params = (c = one(T),))
        ansatz = CoMovingSplineAnsatz(degree = (1, 3), ncells = (1, 24), xspan = (x₀, T(b)))
        method = SpaceTimeGalerkin(ansatz, CoefficientRestriction())
        int = GeometricIntegrator(prob, method)
        (; solution, traces, stats) = integrate(int)
        @test all(stats.converged)
        ξ = space_quadrature_nodes(ansatz)
        nq = length(ξ)
        for trace in traces
            @test keys(trace) == (:u, :v, :w, :x)
            @test trace.x isa Vector{T} && length(trace.x) == nq
            @test all(x -> x₀ ≤ x < x₀ + L, trace.x)
        end
        # The trace and the output grid sample one field, at 96 and at 65 points, so their largest
        # errors differ by the sampling alone: the factor is 2.
        grid = collect(xgrid(prob))
        for (n, trace) in enumerate(traces)
            t = T(timesteps(solution)[n])
            grid_error = maximum(
                abs, solution.u[n][eachindex(grid)] .- pulse.(grid .- t))
            @test maximum(abs, trace.u[1:nq] .- pulse.(trace.x .- t)) ≤ 2 * grid_error
        end
        # The control: the reference nodes are not the points of the last trace.
        @test maximum(abs, last(traces).u[1:nq] .- pulse.(ξ .- T(0.5))) > T(0.1)
        # The energy does not read the points.
        moved = [merge(trace, (; x = fill(T(NaN), nq))) for trace in traces]
        @test energy_error(prob, method, moved) == energy_error(prob, method, traces)
        @test (@inferred top_trace(cache(int))) == last(traces)
    end

    @testset "sum-factorized CoMovingSplineSlab kernels, AD, BigFloat, and zero allocations" begin
        for T in (Float64, Float32)
            L = T(2π)
            h = T(0.37)
            for (mesh_label, a) in (
                ("uniform p=(2,3)",
                CoMovingSplineAnsatz(degree = (2, 3), ncells = (2, 6), xspan = (
                    zero(T), L))),
                ("graded p=(2,3)",
                CoMovingSplineAnsatz(degree = (2, 3), ncells = 2,
                    xmesh = graded_periodic_mesh(T, 6, T(π); beta = T(0.45)))))
                for D in (1, 2)
                    prob = if D == 1
                        u0(t, x, p) = T(0.4) * cos(x)
                        v0(t, x, p) = T(0.2) * sin(x)
                        w0(t, x, p) = -T(0.4) * sin(x)
                        sols = (u = field_exact(u0, 1), v = field_exact(v0, 1),
                            w = field_exact(w0, 1))
                        LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
                            ics_function = (x, p) -> field_initial_data(
                                sols, x, p, 1, zero(T)),
                            bcs_function = (t, p) -> field_side_data(
                                sols, t, p, 1, (zero(T), L)),
                            timespan = (zero(T), 2 * h), timestep = h,
                            xspan = (zero(T), L), xstep = L / 12, params = (c = T(0.5),))
                    else
                        PeriodicVectorWave.problem(T = T, timespan = (zero(T), 2 * h),
                            timestep = h, xstep = L / 12)
                    end
                    int = GeometricIntegrator(
                        prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
                    c = cache(int)
                    s = c.ansatz
                    t_ax, x_ax = s.tabulation.time, s.tabulation.space
                    qt, qx = MultisymplecticIntegrators.nquadrature(t_ax),
                    MultisymplecticIntegrators.nquadrature(x_ax)
                    nt, nx = t_ax.nbasis, x_ax.nbasis
                    nf = MultisymplecticIntegrators.free_rows(CoefficientRestriction(), a)

                    @test s.sf_val isa Matrix{T} && size(s.sf_val) == (qt, nx)
                    @test s.sf_slp isa Matrix{T} && size(s.sf_slp) == (qt, nx)

                    # Populate nontrivial coefficients and nontrivial non-constant shifts so
                    # s_prime != 0, -dv * sp_q != 0, and residual_s != 0.
                    rng = Xoshiro(801 + D)
                    x_vec = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(c))]
                    bot_c = T[2 * rand(rng) - 1 for _ in 1:nx, _ in 1:D]
                    bot_s = T[T(0.41)]
                    bottom = (c = bot_c, s = bot_s)

                    fill!(s.sf_val, T(NaN))
                    fill!(s.sf_slp, T(Inf))
                    u_got = fill(T(NaN), qt, qx, D)
                    v_got = fill(T(Inf), qt, qx, D)
                    w_got = fill(-T(Inf), qt, qx, D)
                    MultisymplecticIntegrators.slab_field!(
                        u_got, v_got, w_got, s, x_vec, bottom, nf, h)
                    @test eltype(u_got) === T && eltype(v_got) === T && eltype(w_got) === T
                    @test any(!iszero, s.s_prime)

                    # Direct 4-nested reference for slab_field!
                    u_ref = zeros(T, qt, qx, D)
                    v_ref = zeros(T, qt, qx, D)
                    w_ref = zeros(T, qt, qx, D)
                    for d in 1:D, q in 1:qt

                        s_dot = s.s_prime[q] / h
                        for r in 1:qx
                            val, ut_co, grad = zero(T), zero(T), zero(T)
                            for k in axes(t_ax.index, 2)
                                ik = t_ax.index[q, k]
                                ik == 0 && continue
                                for l in axes(x_ax.index, 2)
                                    jl = x_ax.index[r, l]
                                    jl == 0 && continue
                                    cv = s.coeffs[ik, jl, d]
                                    val += cv * t_ax.value[q, k] * x_ax.value[r, l]
                                    ut_co += cv * t_ax.slope[q, k] * x_ax.value[r, l]
                                    grad += cv * t_ax.value[q, k] * x_ax.slope[r, l]
                                end
                            end
                            u_ref[q, r, d] = val
                            v_ref[q, r, d] = ut_co / h - s_dot * grad
                            w_ref[q, r, d] = grad
                        end
                    end
                    tol = 8 * eps(T)
                    @test maximum(abs, u_got .- u_ref) ≤
                          tol * max(one(T), maximum(abs, u_ref))
                    @test maximum(abs, v_got .- v_ref) ≤
                          tol * max(one(T), maximum(abs, v_ref))
                    @test maximum(abs, w_got .- w_ref) ≤
                          tol * max(one(T), maximum(abs, w_ref))
                    @test s.w_slab == w_got

                    # Direct 4-nested reference for slab_weak_form!
                    du = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                    dv = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                    dw = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                    fill!(s.sf_val, T(NaN))
                    fill!(s.sf_slp, -T(Inf))
                    MultisymplecticIntegrators.slab_weak_form!(s, du, dv, dw, h)

                    rc_ref = zeros(T, nt, nx, D)
                    rs_ref = zeros(T, nt)
                    for d in 1:D, r in 1:qx

                        wx_r = x_ax.weight[r]
                        for q in 1:qt
                            sp_q = s.s_prime[q]
                            ω = t_ax.weight[q] * wx_r
                            ζu = h * ω * du[q, r, d]
                            ζv = ω * dv[q, r, d]
                            ζw = h * ω * dw[q, r, d]
                            w_val = s.w_slab[q, r, d]
                            for k in axes(t_ax.index, 2)
                                ik = t_ax.index[q, k]
                                ik == 0 && continue
                                φ = t_ax.value[q, k]
                                φ′ = t_ax.slope[q, k]
                                rs_ref[ik] -= ζv * φ′ * w_val
                                a_val = ζu * φ + ζv * φ′
                                a_slp = (ζw - ζv * sp_q) * φ
                                for l in axes(x_ax.index, 2)
                                    jl = x_ax.index[r, l]
                                    jl == 0 && continue
                                    rc_ref[ik, jl, d] += a_val * x_ax.value[r, l] +
                                                         a_slp * x_ax.slope[r, l]
                                end
                            end
                        end
                    end
                    @test maximum(abs, rs_ref) > T(1e-3)
                    @test maximum(abs, s.residual_c .- rc_ref) ≤
                          tol * max(one(T), maximum(abs, rc_ref))
                    @test maximum(abs, s.residual_s .- rs_ref) ≤
                          tol * max(one(T), maximum(abs, rs_ref))

                    # ForwardDiff Jacobian on a nonzero-shift state matches central differences,
                    # and warm residual! allocates 0 B
                    if mesh_label == "uniform p=(2,3)"
                        sol = GeometricSolution(prob)
                        ss = solutionstep(int, sol[0])
                        reset!(ss, timesteps(sol)[1])
                        MultisymplecticIntegrators.slab_bottom!(
                            c, c.coupling, prob, a, current(ss))
                        b_tmp = similar(x_vec)
                        @test (@inferred residual!(
                            b_tmp, x_vec, nothing, parameters(prob), int)) === nothing
                        if Base.JLOptions().check_bounds != 1
                            # skipped where a run forces --check-bounds=yes
                            @test min_allocated(collect, x_vec) > 0
                            @test min_allocated(
                                residual!, b_tmp, x_vec, nothing, parameters(prob), int) ==
                                  0
                        end
                        if D == 1
                            J_ad = ForwardDiff.jacobian(
                                z -> begin
                                    out = similar(z)
                                    residual!(out, z, nothing, parameters(prob), int)
                                    out
                                end, x_vec)
                            δ = cbrt(eps(T))
                            J_fd = zeros(T, length(x_vec), length(x_vec))
                            fp, fm, zt = similar(x_vec), similar(x_vec), copy(x_vec)
                            for k in eachindex(x_vec)
                                zt[k] = x_vec[k] + δ
                                residual!(fp, zt, nothing, parameters(prob), int)
                                zt[k] = x_vec[k] - δ
                                residual!(fm, zt, nothing, parameters(prob), int)
                                J_fd[:, k] .= (fp .- fm) ./ (2 * δ)
                                zt[k] = x_vec[k]
                            end
                            @test maximum(abs, J_ad .- J_fd) ≤
                                  10 * (δ^2 + eps(T) / δ) * max(one(T), maximum(abs, J_ad))
                        end
                    end
                end
            end
        end

        # Direct BigFloat kernel call (default SVD throws MethodError at BigFloat; issue #98)
        L_f = 2.0 * Float64(π)
        a_f = CoMovingSplineAnsatz(degree = (2, 3), ncells = (1, 6), xspan = (0.0, L_f))
        p_f = PeriodicVectorWave.problem(T = Float64, timespan = (0.0, 0.5),
            timestep = 0.25, xstep = L_f / 12)
        s_bf = MultisymplecticIntegrators.ansatz_data(a_f, p_f, BigFloat)
        @test s_bf.sf_val isa Matrix{BigFloat} && s_bf.sf_slp isa Matrix{BigFloat}
        t_ax, x_ax = s_bf.tabulation.time, s_bf.tabulation.space
        qt, qx = MultisymplecticIntegrators.nquadrature(t_ax),
        MultisymplecticIntegrators.nquadrature(x_ax)
        nt, nx = t_ax.nbasis, x_ax.nbasis
        nf = MultisymplecticIntegrators.free_rows(CoefficientRestriction(), a_f)
        rng = Xoshiro(815)
        nunk = MultisymplecticIntegrators.nunknowns(a_f, CoefficientRestriction(), p_f)
        x_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:nunk]
        bot_bf = (c = BigFloat[2 * rand(rng) - 1 for _ in 1:nx, _ in 1:2],
            s = BigFloat[big"0.33"])
        h_bf = big"0.37"
        u_bf = zeros(BigFloat, qt, qx, 2)
        v_bf = zeros(BigFloat, qt, qx, 2)
        w_bf = zeros(BigFloat, qt, qx, 2)
        MultisymplecticIntegrators.slab_field!(
            u_bf, v_bf, w_bf, s_bf, x_bf, bot_bf, nf, h_bf)
        du_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:2]
        dv_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:2]
        dw_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:2]
        MultisymplecticIntegrators.slab_weak_form!(s_bf, du_bf, dv_bf, dw_bf, h_bf)
        rc_bf = zeros(BigFloat, nt, nx, 2)
        rs_bf = zeros(BigFloat, nt)
        for d in 1:2, r in 1:qx

            wx_r = BigFloat(x_ax.weight[r])
            for q in 1:qt
                sp_q = s_bf.s_prime[q]
                ω = BigFloat(t_ax.weight[q]) * wx_r
                ζu = h_bf * ω * du_bf[q, r, d]
                ζv = ω * dv_bf[q, r, d]
                ζw = h_bf * ω * dw_bf[q, r, d]
                for k in axes(t_ax.index, 2)
                    ik = t_ax.index[q, k]
                    ik == 0 && continue
                    φ = BigFloat(t_ax.value[q, k])
                    φ′ = BigFloat(t_ax.slope[q, k])
                    rs_bf[ik] -= ζv * φ′ * s_bf.w_slab[q, r, d]
                    a_val = ζu * φ + ζv * φ′
                    a_slp = (ζw - ζv * sp_q) * φ
                    for l in axes(x_ax.index, 2)
                        jl = x_ax.index[r, l]
                        jl == 0 && continue
                        rc_bf[ik, jl, d] += a_val * BigFloat(x_ax.value[r, l]) +
                                            a_slp * BigFloat(x_ax.slope[r, l])
                    end
                end
            end
        end
        @test eltype(s_bf.residual_c) === BigFloat && eltype(s_bf.residual_s) === BigFloat
        @test maximum(abs, s_bf.residual_c .- rc_bf) ≤
              8 * eps(BigFloat) * max(one(BigFloat), maximum(abs, rc_bf))
        @test maximum(abs, s_bf.residual_s .- rs_bf) ≤
              8 * eps(BigFloat) * max(one(BigFloat), maximum(abs, rs_bf))
    end

    @testset "Canonical slab symplecticity_defect on TensorBSplineAnsatz and CoMovingSplineAnsatz" begin
        M = MultisymplecticIntegrators
        # 1. TensorBSplineAnsatz (Dirichlet Wave with non-unit c = 1.3, and Periodic SineGordon)
        p_wave = Wave.problem(T = Float64,
            params = merge(Wave.default_parameters(), (c = 1.3,)),
            timespan = (0.0, 0.2), timestep = 0.05, xstep = 0.1)
        a_dir = TensorBSplineAnsatz(degree = (1, 2), ncells = (1, 6),
            xspan = (0.0, 1.0), x_boundary = Dirichlet())
        p_sgp = SineGordon.periodic_problem(T = Float64, params = (c = 1.3,),
            timespan = (0.0, 0.2), timestep = 0.05, xspan = (0.0, 2π), xstep = 2π / 16)
        a_per = TensorBSplineAnsatz(degree = (1, 2), ncells = (1, 6),
            xspan = (0.0, 2π), x_boundary = Periodic())

        for (prob, a) in ((p_wave, a_dir), (p_sgp, a_per))
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, CoefficientRestriction());
                f_abstol = 1e-13, f_reltol = 0.0)
            c = cache(int)
            sol = GeometricSolution(prob)
            st = solutionstep(int, sol[0])
            reset!(st, timesteps(sol)[1])
            M.slab_bottom!(c, c.coupling, prob, a, st)
            q0 = vec(copy(c.coupling.bottom))
            p0 = vec(copy(c.coupling.flux))
            nx, D = size(c.coupling.bottom)
            step = function (q, p)
                c.steps = 1
                c.ansatz.top .= reshape(q, nx, D)
                c.coupling.flux .= reshape(p, nx, D)
                reset!(st, timesteps(sol)[1])
                integrate!(st, int)
                return vec(copy(c.ansatz.top)), vec(copy(c.coupling.flux))
            end
            @test symplecticity_defect(step, q0, p0; eps_fd = 1e-4).defect < 1e-9
            @test !isempty(c.converged) && all(c.converged)
            # Non-symplectic negative control: scaling the handed-on momentum breaks symplecticity.
            bad_step = (q, p) -> begin
                q1, p1 = step(q, p)
                return q1, 1.001 .* p1
            end
            @test symplecticity_defect(bad_step, q0, p0; eps_fd = 1e-4).defect > 1e-4
            @test all(c.converged)
        end

        # 2. CoMovingSplineAnsatz (graded Periodic SineGordon with non-unit c = 1.3)
        gmesh = graded_periodic_mesh(Float64, 6, Float64(π); beta = 0.5)
        a_cm = CoMovingSplineAnsatz(degree = (1, 2), ncells = 1, xmesh = gmesh)
        int_cm = GeometricIntegrator(
            p_sgp, SpaceTimeGalerkin(a_cm, CoefficientRestriction());
            f_abstol = 1e-13, f_reltol = 0.0)
        c_cm = cache(int_cm)
        sol_cm = GeometricSolution(p_sgp)
        st_cm = solutionstep(int_cm, sol_cm[0])
        reset!(st_cm, timesteps(sol_cm)[1])
        M.slab_bottom!(c_cm, c_cm.coupling, p_sgp, a_cm, st_cm)
        q0_cm = vcat(vec(copy(c_cm.coupling.bottom_c)), copy(c_cm.coupling.bottom_s))
        p0_cm = vcat(vec(copy(c_cm.coupling.flux_c)), copy(c_cm.coupling.flux_s))
        nx_cm, D_cm = size(c_cm.coupling.bottom_c)
        nc_cm = nx_cm * D_cm
        step_cm = function (q, p)
            c_cm.steps = 1
            c_cm.ansatz.top_c .= reshape(view(q, 1:nc_cm), nx_cm, D_cm)
            c_cm.ansatz.top_s[1] = q[nc_cm + 1]
            c_cm.ansatz.top_s[2] = q[nc_cm + 1]
            c_cm.coupling.flux_c .= reshape(view(p, 1:nc_cm), nx_cm, D_cm)
            c_cm.coupling.flux_s[1] = p[nc_cm + 1]
            reset!(st_cm, timesteps(sol_cm)[1])
            integrate!(st_cm, int_cm)
            return vcat(vec(copy(c_cm.ansatz.top_c)), c_cm.ansatz.top_s[1]),
            vcat(vec(copy(c_cm.coupling.flux_c)), c_cm.coupling.flux_s[1])
        end
        @test symplecticity_defect(step_cm, q0_cm, p0_cm; eps_fd = 1e-4).defect < 1e-9
        @test !isempty(c_cm.converged) && all(c_cm.converged)
        bad_cm = (q, p) -> begin
            q1, p1 = step_cm(q, p)
            return q1, 1.001 .* p1
        end
        @test symplecticity_defect(bad_cm, q0_cm, p0_cm; eps_fd = 1e-4).defect > 1e-4
        @test all(c_cm.converged)
    end

    @testset "Periodic LinearTransport h-convergence, S-convergence, and Krylov solve" begin
        L = Float64(2π)
        c_vel = 1.3
        f_pulse(x) = exp(-22 * (1 - cos(x - π))) +
                     0.6 * exp(-35 * (1 - cos(x - (π + 0.35))))
        df_pulse(x) = -22 * sin(x - π) * exp(-22 * (1 - cos(x - π))) -
                      0.6 * 35 * sin(x - (π + 0.35)) *
                      exp(-35 * (1 - cos(x - (π + 0.35))))
        function lt_prob(::Type{T}, h; tend = T(0.8), nx_out = 128) where {T}
            L_T = T(2π)
            c_T = T(1.3)
            u_ex(t, x, p) = (T(f_pulse(Float64(x - p.c * t))), zero(T))
            v_ex(t, x, p) = (T(-Float64(p.c) * df_pulse(Float64(x - p.c * t))), zero(T))
            w_ex(t, x, p) = (T(df_pulse(Float64(x - p.c * t))), zero(T))
            sols = (u = field_exact(u_ex, 2), v = field_exact(v_ex, 2),
                w = field_exact(w_ex, 2))
            return LagrangianPDEProblem(LinearTransport.density(params = (c = c_T,));
                D = 2,
                ics_function = (x, p) -> field_initial_data(sols, x, p, 2, zero(T)),
                bcs_function = (t, p) -> field_side_data(sols, t, p, 2, (zero(T), L_T)),
                solutions = sols,
                timespan = (zero(T), tend),
                timestep = h,
                xspan = (zero(T), L_T),
                xstep = L_T / nx_out,
                params = (c = c_T,))
        end
        function pulse_l2_error(prob, res)
            tend = prob.timespan[2]
            grid = collect(xgrid(prob))
            n = length(grid) - 1
            exact = [f_pulse(grid[i] - c_vel * tend) for i in 1:n]
            return norm(res.solution.u[end][1:n] .- exact) * sqrt(L / n)
        end

        # 4-level asymptotic order-2 h-convergence on periodic LinearTransport
        a_lt_h = TensorBSplineAnsatz(degree = (1, 3), ncells = (1, 16),
            xspan = (0.0, L), x_boundary = Periodic())
        m_lt_h = SpaceTimeGalerkin(a_lt_h, CoefficientRestriction())
        r_lt_ref = integrate(lt_prob(Float64, 0.005; tend = 0.8), m_lt_h)
        @test all(r_lt_ref.stats.converged)
        u_lt_ref = r_lt_ref.solution.u[end]
        h_errs = Float64[]
        for h in (0.16, 0.08, 0.04, 0.02)
            r_h = integrate(lt_prob(Float64, h; tend = 0.8), m_lt_h)
            @test all(r_h.stats.converged)
            push!(h_errs, maximum(abs, r_h.solution.u[end] .- u_lt_ref))
        end
        for k in 1:3
            @test 1.85 < log2(h_errs[k] / h_errs[k + 1]) < 2.15
        end

        # 4-level S-convergence on periodic LinearTransport with CoMovingSplineAnsatz
        Ns_lt = (8, 12, 18, 28)
        s_errs_lt = Float64[]
        for Nb in Ns_lt
            gm = graded_periodic_mesh(Float64, Nb, Float64(π); beta = 0.72)
            a_s = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = gm)
            p_s = lt_prob(Float64, 0.1; tend = 0.8, nx_out = 256)
            r_s = integrate(p_s, SpaceTimeGalerkin(a_s, CoefficientRestriction()))
            @test all(r_s.stats.converged)
            push!(s_errs_lt, pulse_l2_error(p_s, r_s))
        end
        @test issorted(s_errs_lt; rev = true)
        @test log(s_errs_lt[3] / s_errs_lt[4]) / log(Ns_lt[4] / Ns_lt[3]) > 3.0

        # 4-level S-convergence on periodic SineGordon with CoMovingSplineAnsatz
        f_sg(x) = 0.8 * exp(-8 * (1 - cos(x - π)))
        df_sg(x) = -6.4 * sin(x - π) * exp(-8 * (1 - cos(x - π)))
        u_sg(t, x, p) = f_sg(x)
        v_sg(t, x, p) = -0.4 * df_sg(x)
        w_sg(t, x, p) = df_sg(x)
        sols_sg = (
            u = field_exact(u_sg, 1), v = field_exact(v_sg, 1), w = field_exact(w_sg, 1))
        p_sg_s = LagrangianPDEProblem(SineGordon.density(params = (c = 1.3,));
            ics_function = (x, p) -> field_initial_data(sols_sg, x, p, 1, 0.0),
            bcs_function = (t, p) -> field_side_data(sols_sg, t, p, 1, (0.0, L)),
            timespan = (0.0, 0.4), timestep = 0.02,
            xspan = (0.0, L), xstep = L / 128, params = (c = 1.3,))
        a_sg_ref = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1,
            xmesh = graded_periodic_mesh(Float64, 48, Float64(π); beta = 0.5))
        r_sg_ref = integrate(p_sg_s, SpaceTimeGalerkin(a_sg_ref, CoefficientRestriction());
            f_abstol = 1e-12, f_reltol = 0.0)
        @test all(r_sg_ref.stats.converged)
        u_sg_ref = r_sg_ref.solution.u[end]
        Ns_sg = (6, 10, 16, 26)
        s_errs_sg = Float64[]
        for Nb in Ns_sg
            a_s = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1,
                xmesh = graded_periodic_mesh(Float64, Nb, Float64(π); beta = 0.5))
            r_s = integrate(p_sg_s, SpaceTimeGalerkin(a_s, CoefficientRestriction());
                f_abstol = 1e-12, f_reltol = 0.0)
            @test all(r_s.stats.converged)
            push!(s_errs_sg, maximum(abs, r_s.solution.u[end] .- u_sg_ref))
        end
        @test issorted(s_errs_sg; rev = true)
        @test log(s_errs_sg[3] / s_errs_sg[4]) / log(Ns_sg[4] / Ns_sg[3]) > 3.0

        # Matrix-free Krylov (GMRES) solve on degenerate periodic LinearTransport slab in Float64 & Float32
        for T in (Float64, Float32)
            p_k = lt_prob(T, T(0.1); tend = T(0.2), nx_out = 64)
            a_k = TensorBSplineAnsatz(degree = (1, 2), ncells = (1, 12),
                xspan = (zero(T), T(2π)), x_boundary = Periodic())
            m_k = SpaceTimeGalerkin(a_k, CoefficientRestriction())
            tol_k = T === Float64 ? T(1e-12) : T(1e-4)
            r_def = integrate(p_k, m_k)
            @test all(r_def.stats.converged)
            r_k = integrate(p_k, m_k; solver = GS.Newton(; linsolve = GS.GMRES()))
            @test all(r_k.stats.converged)
            assert_no_upcast(r_k.solution.u[end], T)
            @test maximum(r_k.stats.residuals) < tol_k
            @test maximum(abs, r_k.solution.u[end] .- r_k.solution.u[0]) > T(0.1)
            @test maximum(abs, r_k.solution.u[end] .- r_def.solution.u[end]) < tol_k
            @test_throws r"^ArgumentError: a Newton with MINRESQLP solves the symmetric system of a StationarityProblem" integrate(
                p_k, m_k; solver = GS.Newton(; linsolve = GS.MINRESQLP()))
        end
    end
end
