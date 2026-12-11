using GeometricBase
import GeometricSolvers
using MultisymplecticIntegrators
using SimpleSplines
using Symbolics
using Test

include("../helpers/testsetup.jl")

# On Julia 1.14 and later, the dual-type walk of GeometricSolvers 0.1.6 throws a MethodError on the
# FFT plan that a periodic basis on a uniform mesh caches, so a Newton solve of its slab fails (K110)
const PERIODIC_NEWTON_BROKEN = VERSION ≥ v"1.14.0-" &&
                               pkgversion(GeometricSolvers) < v"0.1.7"

# Exact Airy function Ai(z) and derivative Ai'(z) via the convergent Maclaurin series, accurate to
# full Float64 precision for |z| <= 6 without external dependencies.
function airy_ai_and_prime(z::T) where {T <: AbstractFloat}
    zd = Float64(z)
    c1 = 0.35502805388781723926
    c2 = 0.258819403792806798405
    f = 1.0
    fp = 0.0
    term_f = 1.0
    g = zd
    gp = 1.0
    term_g = zd
    z3 = zd * zd * zd
    for k in 1:40
        term_f *= z3 / ((3k - 1) * (3k))
        f += term_f
        fp += (3k) * term_f / zd
        term_g *= z3 / ((3k) * (3k + 1))
        g += term_g
        gp += (3k + 1) * term_g / zd
        abs(term_f) + abs(term_g) < 1e-17 && break
    end
    return T(c1 * f - c2 * g), T(c1 * fp - c2 * gp)
end

# 1D spatially varying Klein-Gordon ("LinearLayer") standing wave:
#   u_tt - u_xx + (ω² + a² (z₂ + a x)) u = 0,   x ∈ [0, 1],
# whose exact solution u(t, x) = Ai(z₂ + a x) cos(ω t) satisfies homogeneous Dirichlet conditions
# at both ends because z₂ and z₁ = z₂ + a are the second and first zeros of Ai.
function linear_layer_problem(::Type{T}; timespan = (zero(T), T(0.4)),
        timestep = T(0.05), xstep = T(0.05)) where {T <: AbstractFloat}
    z1 = T(-2.33810741045976703849)
    z2 = T(-4.08794944413097061664)
    a = z1 - z2
    ω = T(4.0)

    u_sym = Symbolics.variable(:u)
    v_sym = Symbolics.variable(:v)
    w_sym = Symbolics.variable(:w)
    x_sym = Symbolics.variable(:x)
    ω_sym = Symbolics.variable(:ω)
    a_sym = Symbolics.variable(:a)
    z2_sym = Symbolics.variable(:z2)
    L_expr = (v_sym^2 - w_sym^2 -
              (ω_sym^2 + a_sym^2 * (z2_sym + a_sym * x_sym)) * u_sym^2) / 2
    params = (x = zero(T), ω = ω, a = a, z2 = z2)
    density = LagrangianDensity(L_expr, u_sym, v_sym, w_sym; params = params)

    u_ex(t, x, p) = airy_ai_and_prime(p.z2 + p.a * x)[1] * cos(p.ω * t)
    v_ex(t, x, p) = -p.ω * airy_ai_and_prime(p.z2 + p.a * x)[1] * sin(p.ω * t)
    w_ex(t, x, p) = p.a * airy_ai_and_prime(p.z2 + p.a * x)[2] * cos(p.ω * t)

    sols = (u = field_exact(u_ex, 1), v = field_exact(v_ex, 1), w = field_exact(w_ex, 1))
    ics = (x, p) -> field_initial_data(sols, x, p, 1, zero(T))
    bcs = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), one(T)))

    return LagrangianPDEProblem(density;
        ics_function = ics,
        bcs_function = bcs,
        solutions = sols,
        timespan = timespan,
        timestep = timestep,
        xspan = (zero(T), one(T)),
        xstep = xstep,
        params = params)
end

@testset "Space-dependent densities, graded meshes, and periodic BCs" begin
    @testset "point_parameters inference and precision" for T in (Float64, Float32)
        p_nox = (c = one(T), k = T(2))
        @test (@inferred point_parameters(p_nox, T(0.25))) === p_nox
        @test (@allocated point_parameters(p_nox, T(0.25))) == 0

        p_x = (c = one(T), x = zero(T), k = T(2))
        p_at = @inferred point_parameters(p_x, T(0.25))
        @test p_at === (c = one(T), x = T(0.25), k = T(2))
        @test keys(p_at) === keys(p_x)
        @test typeof(p_at.x) === T
        @test (@allocated point_parameters(p_x, T(0.25))) == 0

        other = T === Float64 ? Float32(0.5) : Float64(0.5)
        p_conv = @inferred point_parameters(p_x, other)
        @test typeof(p_conv.x) === T
        @test p_conv.x == T(0.5)

        @test point_parameters((1, 2), T(0.5)) == (1, 2)
    end

    @testset "TensorBSplineAnsatz xmesh and edge guards" for T in (Float64, Float32)
        pts = T[0.0, 0.08, 0.2, 0.38, 0.62, 0.82, 1.0]
        gmesh = GeneralMesh(pts)
        graded = GradedMesh(8, zero(T) .. one(T); amplitude = T(0.2))

        a_default = TensorBSplineAnsatz(degree = 2, xmesh = gmesh)
        @test xspan(a_default) === (zero(T), one(T))
        @test ncells(a_default) == (1, 6)
        @test eltype(space_quadrature_nodes(a_default)) === T

        a_scalar = TensorBSplineAnsatz(degree = 2, ncells = 2, xmesh = graded,
            x_boundary = Periodic())
        @test xspan(a_scalar) === (zero(T), one(T))
        @test ncells(a_scalar) == (2, 8)

        a_explicit = TensorBSplineAnsatz(degree = 2, ncells = (1, 6),
            xspan = (zero(T), one(T)), xmesh = gmesh)
        @test ncells(a_explicit) == (1, 6)

        # Mismatched endpoints, cell counts, element types, and missing required arguments
        @test_throws r"^ArgumentError: xmesh span .* does not match xspan .*$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 6), xspan = (zero(T), T(2)), xmesh = gmesh)
        @test_throws r"^ArgumentError: ncells\[2\] \(5\) does not match ncells\(xmesh\) \(6\)$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 5), xspan = (zero(T), one(T)), xmesh = gmesh)
        other_span = T === Float64 ? (0.0f0, 1.0f0) : (0.0, 1.0)
        @test_throws r"^ArgumentError: xmesh element type .* does not match xspan type .*$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 6), xspan = other_span, xmesh = gmesh)
        # Non-dyadic endpoint still reports the element-type mismatch first
        nondyadic_mesh = UniformMesh(6, zero(T) .. T(0.1))
        other_nondyadic = T === Float64 ? (0.0f0, 0.1f0) : (0.0, 0.1)
        @test_throws r"^ArgumentError: xmesh element type .* does not match xspan type .*$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 6), xspan = other_nondyadic, xmesh = nondyadic_mesh)
        @test_throws r"^ArgumentError: xspan must be finite, got .*$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 6), xspan = (T(NaN), one(T)))
        @test_throws r"^ArgumentError: ncells must be given when xmesh is not provided$" TensorBSplineAnsatz(
            degree = 2, xspan = (zero(T), one(T)))
        @test_throws r"^ArgumentError: xspan must be given when xmesh is not provided$" TensorBSplineAnsatz(
            degree = 2, ncells = (1, 6))
    end

    @testset "1D LinearLayer spatially varying Klein-Gordon" for T in (Float64, Float32)
        prob = linear_layer_problem(T; timespan = (zero(T), T(0.4)),
            timestep = T(0.05), xstep = T(0.05))

        # Uniform TensorBSplineAnsatz
        a_uni = TensorBSplineAnsatz(degree = 2, ncells = (1, 16),
            xspan = (zero(T), one(T)), x_boundary = Dirichlet())
        m_uni = SpaceTimeGalerkin(a_uni, CoefficientRestriction())
        res_uni = integrate(prob, m_uni)
        @test all(res_uni.stats.converged)
        assert_no_upcast(res_uni.solution.u[end], T)
        err_uni = solution_error(prob, res_uni)
        eerr_uni = energy_error(prob, m_uni, res_uni.traces)
        @test eltype(err_uni) === T
        @test eltype(eerr_uni) === T
        # Derived modified-energy oscillation bound: O((ω * dt)^2 / 4) = 0.01 at ω = 4, dt = 0.05;
        # ignoring x in step_energy would miss the x-dependent potential by > 0.3.
        @test maximum(err_uni) < T(1e-2)
        @test maximum(eerr_uni) < T(1e-2)

        # Non-uniform GeneralMesh TensorBSplineAnsatz (graded towards x = 0)
        s_knots = range(zero(T), one(T); length = 17)
        g_pts = [s^T(1.3) for s in s_knots]
        g_pts[1] = zero(T)
        g_pts[end] = one(T)
        a_grd = TensorBSplineAnsatz(degree = 2, ncells = 1, xmesh = GeneralMesh(g_pts),
            x_boundary = Dirichlet())
        m_grd = SpaceTimeGalerkin(a_grd, CoefficientRestriction())
        res_grd = integrate(prob, m_grd)
        @test all(res_grd.stats.converged)
        assert_no_upcast(res_grd.solution.u[end], T)
        @test maximum(solution_error(prob, res_grd)) < T(1e-2)
        @test maximum(energy_error(prob, m_grd, res_grd.traces)) < T(1e-2)

        # WeakInitialCondition on spatially varying density
        m_wic = SpaceTimeGalerkin(a_uni, WeakInitialCondition())
        res_wic = integrate(prob, m_wic)
        @test all(res_wic.stats.converged)
        assert_no_upcast(res_wic.solution.u[end], T)
        @test maximum(solution_error(prob, res_wic)) < T(1e-2)
        @test maximum(energy_error(prob, m_wic, res_wic.traces)) < T(1e-2)

        # BoxScheme on spatially varying density
        res_box = integrate(prob, BoxScheme())
        @test all(res_box.stats.converged)
        assert_no_upcast(res_box.solution.u[end], T)
        err_box = solution_error(prob, res_box)
        eerr_box = energy_error(prob, BoxScheme(), res_box.traces)
        @test eltype(err_box) === T
        @test eltype(eerr_box) === T
        @test maximum(err_box) < T(5e-2)
        @test maximum(eerr_box) < T(1e-2)

        # BoxScheme and FixedBoundary Predictor refuse spatially varying λ(x) or c²(x)
        u_s, v_s, w_s, x_s = Symbolics.variable.((:u, :v, :w, :x))
        cvar_density = LagrangianDensity((v_s^2 - (1 + x_s) * w_s^2) / 2, u_s, v_s, w_s;
            params = (x = zero(T),))
        cvar_prob = LagrangianPDEProblem(cvar_density;
            ics_function = prob.ics_function, bcs_function = prob.bcs_function,
            timespan = prob.timespan, timestep = prob.timestep,
            xspan = prob.xspan, xstep = prob.xstep, params = prob.params)
        @test_throws r"^ArgumentError: the box scheme integrates a density with spatially constant λc²;" integrate(
            cvar_prob, BoxScheme())
        mvar_density = LagrangianDensity(((1 + x_s) * v_s^2 - w_s^2) / 2, u_s, v_s, w_s;
            params = (x = zero(T),))
        @test_throws r"^ArgumentError: Predictor\(\) needs one constant ∂L/∂v / v" MultisymplecticIntegrators.predictor_mass(
            mvar_density, (x = zero(T),), T, 1, (zero(T), one(T)))
        # λ(x) = 1 + (x − 3/2)² on [0, 3] is 2 at the box centres x = 1/2 and 5/2 and 1 at x = 3/2,
        # and it varies over the predictor's grid, so both refuse it
        sym_density = LagrangianDensity(
            (1 + (x_s - 3 // 2)^2) * (v_s^2 - w_s^2 - u_s^2) / 2, u_s, v_s, w_s;
            params = (x = zero(T),))
        sym_prob = LagrangianPDEProblem(sym_density;
            ics_function = prob.ics_function, bcs_function = prob.bcs_function,
            timespan = prob.timespan, timestep = prob.timestep,
            xspan = (zero(T), T(3)), xstep = one(T), params = prob.params)
        @test_throws r"^ArgumentError: the box scheme integrates a density with spatially constant λ;" integrate(
            sym_prob, BoxScheme())
        @test_throws r"^ArgumentError: Predictor\(\) needs one constant ∂L/∂v / v" MultisymplecticIntegrators.predictor_mass(
            sym_density, (x = zero(T),), T, 1, (zero(T), T(3)))
        # the scale s of a density is free: a constant λ = s and c² = 1 with a potential that varies
        # with x is accepted at every scale, and λ or λc² that move by s between the box centres
        # x = 1/2 and 3/2 are refused at every scale, s = eps(T) included
        s_s = Symbolics.variable(:s)
        scaled(L_expr, s) = LagrangianPDEProblem(
            LagrangianDensity(L_expr, u_s, v_s, w_s; params = (x = zero(T), s = s));
            ics_function = prob.ics_function, bcs_function = prob.bcs_function,
            timespan = prob.timespan, timestep = prob.timestep,
            xspan = (zero(T), T(2)), xstep = one(T), params = merge(prob.params, (s = s,)))
        for s in (eps(T), T(1e-8), T(1e8))
            λ, c² = MultisymplecticIntegrators.check_box_density(
                scaled(s_s * (v_s^2 - w_s^2 - (1 + x_s) * u_s^2) / 2, s))
            @test isapprox(λ, s; rtol = 8 * eps(T))
            @test isapprox(c², one(T); rtol = 8 * eps(T))
            @test_throws r"^ArgumentError: the box scheme integrates a density with spatially constant λ;" integrate(
                scaled(s_s * (1 + x_s) * (v_s^2 - w_s^2 - u_s^2) / 2, s), BoxScheme())
            @test_throws r"^ArgumentError: the box scheme integrates a density with spatially constant λc²;" integrate(
                scaled(s_s * (v_s^2 - (1 + x_s) * w_s^2) / 2, s), BoxScheme())
        end
        # the mixed term (x − 1/2) v w vanishes at the first box centre x = 1/2 and not at the
        # second, x = 3/2, so the class is refused there
        mixed_density = LagrangianDensity(
            (v_s^2 - w_s^2) / 2 + (x_s - 1 // 2) * v_s * w_s, u_s, v_s, w_s;
            params = (x = zero(T),))
        mixed_prob = LagrangianPDEProblem(mixed_density;
            ics_function = prob.ics_function, bcs_function = prob.bcs_function,
            timespan = prob.timespan, timestep = prob.timestep,
            xspan = (zero(T), T(2)), xstep = one(T), params = prob.params)
        @test_throws r"^ArgumentError: the box scheme integrates a density whose ∂L/∂v does not move with u or w; .* at x = 1\.5$" integrate(
            mixed_prob, BoxScheme())
        # a space-dependent potential with a constant mass keeps its predictor
        @test MultisymplecticIntegrators.predictor_mass(
            prob.density, prob.params, T, 1, (zero(T), one(T))) == [one(T)]

        # Temporal 2nd-order refinement on degree-1 time slab (Float64)
        if T === Float64
            dts = (0.08, 0.04, 0.02)
            errs = Float64[]
            for dt in dts
                p_ref = linear_layer_problem(Float64; timespan = (0.0, 0.32),
                    timestep = dt, xstep = 0.05)
                a_ref = TensorBSplineAnsatz(degree = (1, 3), ncells = (1, 16),
                    xspan = (0.0, 1.0), x_boundary = Dirichlet())
                r_ref = integrate(p_ref, SpaceTimeGalerkin(a_ref, CoefficientRestriction()))
                @test all(r_ref.stats.converged)
                push!(errs, last(solution_error(p_ref, r_ref)))
            end
            order1 = log2(errs[1] / errs[2])
            order2 = log2(errs[2] / errs[3])
            @test 1.85 < order1 < 2.15
            @test 1.85 < order2 < 2.15
        end
    end

    @testset "Periodic LinearTransport and SineGordon" for T in (Float64, Float32)
        # Periodic LinearTransport
        c_vel = one(T)
        u_t(t, x, p) = (sin(2 * T(π) * (x - p.c * t)), zero(T))
        v_t(t, x, p) = (-2 * T(π) * p.c * cos(2 * T(π) * (x - p.c * t)), zero(T))
        w_t(t, x, p) = (2 * T(π) * cos(2 * T(π) * (x - p.c * t)), zero(T))
        sols_t = (u = field_exact(u_t, 2), v = field_exact(v_t, 2), w = field_exact(w_t, 2))
        p_tr = LagrangianPDEProblem(LinearTransport.density();
            D = 2,
            ics_function = (x, p) -> field_initial_data(sols_t, x, p, 2, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols_t, t, p, 2, (zero(T), one(T))),
            solutions = sols_t,
            timespan = (zero(T), T(0.5)),
            timestep = T(0.1),
            xspan = (zero(T), one(T)),
            xstep = T(0.05),
            params = (c = c_vel,))
        a_tr = TensorBSplineAnsatz(degree = (2, 2), ncells = (1, 16),
            xspan = (zero(T), one(T)), x_boundary = Periodic())
        m_tr = SpaceTimeGalerkin(a_tr, CoefficientRestriction())
        if PERIODIC_NEWTON_BROKEN
            @test_broken all(integrate(p_tr, m_tr).stats.converged)  # JuliaGNI/GeometricSolvers.jl#189
        else
            res_tr = integrate(p_tr, m_tr)
            @test all(res_tr.stats.converged)
            assert_no_upcast(res_tr.solution.u[end], T)
            @test maximum(res_tr.stats.residuals) < (T === Float64 ? T(1e-12) : T(1e-4))
            @test maximum(solution_error(p_tr, res_tr)) < T(2e-2)
        end

        # Periodic SineGordon on a GradedMesh
        L_dom = T(2π)
        u_sg(t, x, p) = T(0.5) * cos(x)
        v_sg(t, x, p) = zero(T)
        w_sg(t, x, p) = -T(0.5) * sin(x)
        sols_sg = (
            u = field_exact(u_sg, 1), v = field_exact(v_sg, 1), w = field_exact(w_sg, 1))
        p_sg = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = (x, p) -> field_initial_data(sols_sg, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols_sg, t, p, 1, (zero(T), L_dom)),
            timespan = (zero(T), T(1.0)),
            timestep = T(0.05),
            xspan = (zero(T), L_dom),
            xstep = L_dom / 16,
            params = (c = one(T),))
        mesh_sg = GradedMesh(12, zero(T) .. L_dom; amplitude = T(0.15))
        a_sg = TensorBSplineAnsatz(degree = (2, 2), ncells = 1, xmesh = mesh_sg,
            x_boundary = Periodic())
        m_sg = SpaceTimeGalerkin(a_sg, CoefficientRestriction())
        res_sg = integrate(p_sg, m_sg)
        @test all(res_sg.stats.converged)
        assert_no_upcast(res_sg.solution.u[end], T)
        @test maximum(res_sg.stats.residuals) < (T === Float64 ? T(1e-12) : T(1e-4))
        eerr_sg = energy_error(p_sg, m_sg, res_sg.traces)
        @test eltype(eerr_sg) === T
        @test maximum(eerr_sg) < T(2e-3)
    end

    @testset "Non-x densities unchanged with explicit UniformMesh" begin
        prob = Wave.problem(T = Float64, timespan = (0.0, 0.2), timestep = 0.05, xstep = 0.05)
        a1 = TensorBSplineAnsatz(degree = 2, ncells = (1, 12), xspan = (0.0, 1.0))
        a2 = TensorBSplineAnsatz(degree = 2, ncells = (1, 12), xspan = (0.0, 1.0),
            xmesh = UniformMesh(12, 0.0 .. 1.0))
        r1 = integrate(prob, SpaceTimeGalerkin(a1, CoefficientRestriction()))
        r2 = integrate(prob, SpaceTimeGalerkin(a2, CoefficientRestriction()))
        @test r1.solution.u[end] == r2.solution.u[end]
    end
end
