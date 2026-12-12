using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, UniformMesh, (..)
using Test

const M = MultisymplecticIntegrators

# The 1D1V Fourier–Fourier Strang splitting reference. By rotational invariance of 2D2V
# Vlasov–Poisson, an oblique 2D wave with wavevector `k = (kx, ky)` matches the 1D1V electric
# energy density `E_pot / L` at wavenumber `‖k‖₂`.
include("../helpers/nonlinear_vp_reference.jl")

@testset "Low Vlasov 2D2V (4D flow-map variational slab)" begin
    @testset "Constructors, accessors, and validation guards" begin
        prob_ld = NonlinearVlasovPoisson.landau_damping_2d(;
            timespan = (0.0, 2.0), timestep = 0.1)
        @test prob_ld isa LowVlasov2DProblem{Float64}
        @test datatype(prob_ld) === Float64
        @test timespan(prob_ld) == (0.0, 2.0)
        @test timestep(prob_ld) == 0.1
        @test xspan(prob_ld) == ((0.0, 4.0 * Float64(pi)), (0.0, 4.0 * Float64(pi)))
        @test vspan(prob_ld) == ((-5.5, 5.5), (-5.5, 5.5))
        @test parameters(prob_ld) == (kx = 0.5, ky = 0.5, ax = 0.25, ay = 0.25)

        prob_ob = NonlinearVlasovPoisson.oblique_landau_2d(;
            T = Float32, timespan = (0.0f0, 1.0f0), timestep = 0.1f0)
        @test prob_ob isa LowVlasov2DProblem{Float32}
        @test datatype(prob_ob) === Float32

        prob_ts = NonlinearVlasovPoisson.two_stream_2d(;
            k = 0.5, alpha = (0.05, 0.02), vmax = (5.0, 5.5),
            timespan = (0.0, 1.0), timestep = 0.1)
        @test prob_ts isa LowVlasov2DProblem{Float64}
        @test vspan(prob_ts) == ((-5.0, 5.0), (-5.5, 5.5))

        # Problem guards
        f0_ok(x, y, vx, vy, ::Any) = exp(-0.5 * (vx^2 + vy^2))
        @test_throws r"^ArgumentError: the element type must be a float" LowVlasov2DProblem(;
            initial_distribution = f0_ok, timespan = (0, 1), timestep = 1,
            xspan = ((0, 1), (0, 1)), vspan = ((-1, 1), (-1, 1)))
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasov2DProblem(;
            initial_distribution = f0_ok, timespan = (Float16(0), Float16(1)),
            timestep = Float16(0.1),
            xspan = ((Float16(0), Float16(1)), (Float16(0), Float16(1))),
            vspan = ((Float16(-1), Float16(1)), (Float16(-1), Float16(1))))
        @test_throws r"^ArgumentError: xspan must hold 2 intervals" LowVlasov2DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = ((0.0, 1.0),), vspan = ((-1.0, 1.0), (-1.0, 1.0)))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov2DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.0,
            xspan = ((0.0, 1.0), (0.0, 1.0)), vspan = ((-1.0, 1.0), (-1.0, 1.0)))
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.landau_damping_2d(;
            k = (0.0, 0.5))
        @test_throws r"^ArgumentError: perturbation amplitudes alpha must satisfy" NonlinearVlasovPoisson.landau_damping_2d(;
            alpha = (0.6, 0.5))
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.landau_damping_2d(;
            vmax = (-1.0, 5.0))
        @test_throws r"^ArgumentError: k must be a scalar or 2-tuple" NonlinearVlasovPoisson.landau_damping_2d(;
            k = (0.5, 0.5, 0.5))
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.oblique_landau_2d(;
            k = (0.3, -0.4))
        @test_throws r"^ArgumentError: perturbation amplitude alpha must satisfy \|alpha\| < 1" NonlinearVlasovPoisson.oblique_landau_2d(;
            alpha = 1.0)
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.oblique_landau_2d(;
            vmax = 0.0)
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.two_stream_2d(;
            k = (-0.5, 0.5))
        @test_throws r"^ArgumentError: perturbation amplitudes alpha must satisfy" NonlinearVlasovPoisson.two_stream_2d(;
            alpha = (0.5, 0.5))
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.two_stream_2d(;
            vmax = -2.0)

        # Ansatz constructors: Uniform, GeneralMesh, Halton (int & tuple), Tensor (scalar & tuple)
        a_h = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8),
            xspan = xspan(prob_ld), vspan = vspan(prob_ld),
            nparticles = 256, seeding = :halton, velocity_stretch = 1.5, n = (4, 4))
        @test degree(a_h) == (3, 3)
        @test ncells(a_h) == (8, 8)
        @test xspan(a_h) == xspan(prob_ld)
        @test vspan(a_h) == vspan(prob_ld)
        @test a_h.nparticles == (256, 1, 1, 1)
        @test a_h.seeding === :halton
        @test a_h.velocity_stretch == 1.5

        a_ht = LowFlowMap2DAnsatz(; ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = (2, 2, 2, 2), seeding = :halton)
        @test a_ht.nparticles == (2, 2, 2, 2)

        a_ts = LowFlowMap2DAnsatz(; ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 2, seeding = :tensor)
        @test a_ts.nparticles == (2, 2, 2, 2)

        xm_g = GeneralMesh([0.0, 0.3, 0.7, 1.3, 2.0])
        ym_g = GeneralMesh([0.0, 0.4, 0.9, 1.5, 2.5])
        a_gm = LowFlowMap2DAnsatz(; xmesh = xm_g, ymesh = ym_g,
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test ncells(a_gm) == (4, 4)
        @test xspan(a_gm) == ((0.0, 2.0), (0.0, 2.5))

        a_gm_full = LowFlowMap2DAnsatz(; xmesh = xm_g, ymesh = ym_g,
            xspan = ((0.0, 2.0), (0.0, 2.5)), ncells = (4, 4),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test ncells(a_gm_full) == (4, 4)

        # Ansatz guards
        @test_throws r"^ArgumentError: degree entries must be ≥ 2" LowFlowMap2DAnsatz(;
            degree = (1, 3), ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: ncells must be given when x mesh is not provided$" LowFlowMap2DAnsatz(;
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-2.0, 2.0), (-2.0, 2.0)),
            nparticles = 16)
        @test_throws r"^ArgumentError: xspan must be given when x mesh is not provided$" LowFlowMap2DAnsatz(;
            ncells = 6, vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: ncells for x must be ≥ 4 for periodic splines" LowFlowMap2DAnsatz(;
            ncells = (3, 6), xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: xspan must hold 2 spatial intervals" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0),), vspan = ((-2.0, 2.0), (-2.0, 2.0)),
            nparticles = 16)
        @test_throws r"^ArgumentError: xspan for x must be finite" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, Inf), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: xspan for x must increase" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((2.0, 0.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: x mesh must have ≥ 4 cells for periodic splines" LowFlowMap2DAnsatz(;
            xmesh = UniformMesh(3, 0.0 .. 2.0), ymesh = ym_g,
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: x mesh element type Float64 does not match xspan type Float32$" LowFlowMap2DAnsatz(;
            xmesh = xm_g, ymesh = ym_g, xspan = ((0.0f0, 2.0f0), (0.0, 2.5)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: x mesh span \(0\.0, 2\.0\) does not match xspan \(0\.0, 3\.0\)$" LowFlowMap2DAnsatz(;
            xmesh = xm_g, ymesh = ym_g, xspan = ((0.0, 3.0), (0.0, 2.5)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: ncells \(6\) for x does not match mesh cell count \(4\)$" LowFlowMap2DAnsatz(;
            xmesh = xm_g, ymesh = ym_g, ncells = (6, 4),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: y coordinate type Float32 does not match x coordinate type Float64$" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0f0, 2.0f0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: vspan must hold 2 velocity intervals" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0),), nparticles = 16)
        @test_throws r"^ArgumentError: vspan element types .* do not match xspan element type Float64$" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0)), nparticles = 16)
        @test_throws r"^ArgumentError: vspan must be finite" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-Inf, 2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: vspan intervals must increase" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((2.0, -2.0), (-2.0, 2.0)), nparticles = 16)
        @test_throws r"^ArgumentError: seeding must be :tensor or :halton" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16, seeding = :r2)
        @test_throws r"^ArgumentError: nparticles must be an even integer ≥ 2 for :halton seeding" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 15, seeding = :halton)
        @test_throws r"^ArgumentError: nparticles product must be even and ≥ 2 for :halton seeding" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = (3, 3, 3, 3), seeding = :halton)
        @test_throws r"^ArgumentError: nparticles must be a scalar or 4-tuple for :tensor seeding" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = (2, 2), seeding = :tensor)
        @test_throws r"^ArgumentError: nparticles entries must be ≥ 1" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 0, seeding = :tensor)
        @test_throws r"^ArgumentError: velocity_stretch must be finite and non-negative" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16, velocity_stretch = -1.0)
        @test_throws r"^ArgumentError: velocity_stretch = 800.0 overflows sinh" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16, velocity_stretch = 800.0)
        @test_throws r"^ArgumentError: velocity_stretch = 100.0 overflows sinh" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0f0, 2.0f0), (0.0f0, 2.0f0)),
            vspan = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0)), nparticles = 16,
            velocity_stretch = 100.0f0)
        @test LowFlowMap2DAnsatz(; ncells = 6, xspan = ((0.0f0, 2.0f0), (0.0f0, 2.0f0)),
            vspan = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0)), nparticles = 16,
            velocity_stretch = 80.0f0).velocity_stretch == 80.0f0
        @test_throws r"^ArgumentError: n must be ≥ degree \+ 1 = \(4, 3\) per axis, got \(4, 2\)$" LowFlowMap2DAnsatz(;
            degree = (3, 2), ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16, n = (4, 2))
        @test_throws r"^ArgumentError: n must be ≥ degree \+ 1 = \(4, 4\) per axis, got \(3, 3\)$" LowFlowMap2DAnsatz(;
            ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 16, n = 3)
        @test LowFlowMap2DAnsatz(; degree = (3, 2), ncells = 6,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-2.0, 2.0), (-2.0, 2.0)),
            nparticles = 16, n = (4, 3)).degree == (3, 2)

        # Coupling and integration compatibility guards
        @test_throws r"^ArgumentError: LowFlowMap2DAnsatz is an ansatz, not a method" integrate(
            prob_ld, a_h)
        @test_throws r"^ArgumentError: CoefficientRestriction cannot pair with a LowFlowMap2DAnsatz" integrate(
            prob_ld, SpaceTimeGalerkin(a_h, CoefficientRestriction()))
        a_f32 = LowFlowMap2DAnsatz(; ncells = 6,
            xspan = ((0.0f0, Float32(4π)), (0.0f0, Float32(4π))),
            vspan = ((-5.5f0, 5.5f0), (-5.5f0, 5.5f0)), nparticles = 16)
        @test_throws r"^ArgumentError: problem element type Float64 does not match ansatz element type Float32$" integrate(
            prob_ld, SpaceTimeGalerkin(a_f32))
        a_badx = LowFlowMap2DAnsatz(; ncells = 6, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = vspan(prob_ld), nparticles = 16)
        @test_throws r"^ArgumentError: problem xspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badx))
        a_badv = LowFlowMap2DAnsatz(; ncells = 6, xspan = xspan(prob_ld),
            vspan = ((-4.0, 4.0), (-4.0, 4.0)), nparticles = 16)
        @test_throws r"^ArgumentError: problem vspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badv))

        prob_neg = LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> -1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-2.0, 2.0), (-2.0, 2.0)))
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_ts))
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_ht))
        prob_zero = LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> 0.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-2.0, 2.0), (-2.0, 2.0)))
        @test_throws r"^ArgumentError: initial_distribution integrates to zero" integrate(
            prob_zero, SpaceTimeGalerkin(a_ts))
        prob_short = LowVlasov2DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 0.05), timestep = 0.2,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-2.0, 2.0), (-2.0, 2.0)))
        @test_throws r"^ArgumentError: timespan .* yield fewer than 1 step" integrate(
            prob_short, SpaceTimeGalerkin(a_ts))
    end

    @testset "Oblique 2D2V nonlinear Landau vs exact 1D1V rotational Strang reference" begin
        prob = NonlinearVlasovPoisson.oblique_landau_2d(;
            k = (0.3, 0.4), alpha = 0.5, vmax = 5.5,
            timespan = (0.0, 8.0), timestep = 0.1)
        Lx = xspan(prob)[1][2] - xspan(prob)[1][1]
        Ly = xspan(prob)[2][2] - xspan(prob)[2][1]
        f0_1d(x, v) = (1.0 + 0.5 * cos(0.5 * x)) * exp(-0.5 * v^2) / sqrt(2.0 * Float64(pi))
        L_ref = 4.0 * Float64(pi)
        ed_ref = reference_nonlinear_vp(f0_1d, L_ref, 6.0, 8.0, 0.1; Nx = 48, Nv = 96).E_pot ./
                 L_ref

        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        ans_t = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = (8, 8, 12, 12), seeding = :tensor, velocity_stretch = 1.8)
        res_t = @inferred integrate(prob, SpaceTimeGalerkin(ans_t, c_ec))
        err_t = norm(res_t.electric_energy ./ (Lx * Ly) .- ed_ref) / norm(ed_ref)
        dE_t = maximum(abs.(res_t.total_energy .- res_t.total_energy[1])) /
               abs(res_t.total_energy[1])

        @test res_t.converged
        @test all(>=(0.0), res_t.weights)
        @test isapprox(sum(res_t.weights), Lx * Ly; rtol = 16 * eps(Float64))
        @test err_t < 2e-2
        @test dE_t < 1e-13
        @test maximum(res_t.gauss_residual) < 1e-12
        @test maximum(abs.(res_t.momentum_x .- res_t.momentum_x[1])) < 1e-11
        @test maximum(abs.(res_t.momentum_y .- res_t.momentum_y[1])) < 1e-11

        # 4D reflection-paired Halton QMC with core-concentrated velocity stretch
        ans_h = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 8192, seeding = :halton, velocity_stretch = 1.8)
        res_h = integrate(prob, SpaceTimeGalerkin(ans_h, c_ec))
        err_h = norm(res_h.electric_energy ./ (Lx * Ly) .- ed_ref) / norm(ed_ref)
        dE_h = maximum(abs.(res_h.total_energy .- res_h.total_energy[1])) /
               abs(res_h.total_energy[1])
        @test res_h.converged
        @test err_h < 1e-1
        @test dE_h < 1e-13
        @test maximum(res_h.gauss_residual) < 1e-12
        @test maximum(abs.(res_h.momentum_x .- res_h.momentum_x[1])) < 1e-11
        @test maximum(abs.(res_h.momentum_y .- res_h.momentum_y[1])) < 1e-11
    end

    @testset "4-level temporal convergence in 2D2V (:midpoint, :energy_conserving, :gauss4)" begin
        dts = (0.2, 0.1, 0.05, 0.025)
        mkprob(h) = NonlinearVlasovPoisson.landau_damping_2d(;
            k = (0.5, 0.5), alpha = (0.25, 0.25), vmax = 5.0,
            timespan = (0.0, 1.6), timestep = h)
        p0 = mkprob(0.1)
        ans_d3 = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8),
            xspan = xspan(p0), vspan = vspan(p0),
            nparticles = 512, seeding = :halton, velocity_stretch = 1.8)
        ans_d6 = LowFlowMap2DAnsatz(; degree = (6, 6), ncells = (8, 8),
            xspan = xspan(p0), vspan = vspan(p0),
            nparticles = 512, seeding = :halton, velocity_stretch = 1.8)

        c_mid = LowVariationalCoupling(; scheme = :midpoint)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)

        ref_d3 = integrate(mkprob(0.005), SpaceTimeGalerkin(ans_d3, c_g4))
        ref_d6 = integrate(mkprob(0.005), SpaceTimeGalerkin(ans_d6, c_g4))

        runs_mid = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d3, c_mid)) for hc in dts]
        runs_ec = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d3, c_ec)) for hc in dts]
        runs_g4 = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d6, c_g4)) for hc in dts]

        errs_mid = [abs(r.electric_energy[end] - ref_d3.electric_energy[end]) /
                    ref_d3.electric_energy[1] for r in runs_mid]
        errs_ec = [abs(r.electric_energy[end] - ref_d3.electric_energy[end]) /
                   ref_d3.electric_energy[1] for r in runs_ec]
        errs_g4 = [abs(r.electric_energy[end] - ref_d6.electric_energy[end]) /
                   ref_d6.electric_energy[1] for r in runs_g4]

        ords_mid = [log2(errs_mid[i] / errs_mid[i + 1]) for i in 1:3]
        ords_ec = [log2(errs_ec[i] / errs_ec[i + 1]) for i in 1:3]
        ords_g4 = [log2(errs_g4[i] / errs_g4[i + 1]) for i in 1:3]

        dE_ec_max = maximum(
            maximum(abs.(r.total_energy .- r.total_energy[1])) / abs(r.total_energy[1])
        for r in runs_ec)
        dE_mid_fine = maximum(abs.(runs_mid[end].total_energy .-
                                   runs_mid[end].total_energy[1])) /
                      abs(runs_mid[end].total_energy[1])
        dE_g4_fine = maximum(abs.(runs_g4[end].total_energy .-
                                  runs_g4[end].total_energy[1])) /
                     abs(runs_g4[end].total_energy[1])

        @test all(r -> r.converged, runs_mid)
        @test all(r -> r.converged, runs_ec)
        @test all(r -> r.converged, runs_g4)
        @test all(o -> 1.85 < o < 2.15, ords_mid)
        @test all(o -> 1.85 < o < 2.15, ords_ec)
        @test all(o -> 3.80 < o < 4.25, ords_g4)
        @test dE_ec_max < 1e-13
        @test dE_g4_fine < 1e-3 * dE_mid_fine
        @test maximum(runs_g4[end].gauss_residual) < 1e-12
    end

    @testset "Default tolerance far from the origin" begin
        # The same Landau problem on [s, s + 4π]²: one ulp of a position there exceeds the
        # default tolerance 100 eps(T), which an absolute test on positions never meets.
        f0_s(x, y, vx, vy, p) = (1 + p.α * cos(p.k * (x - p.s)) +
                                 p.α * cos(p.k * (y - p.s))) *
                                exp(-(vx^2 + vy^2) / 2) / (2 * oftype(x, π))
        function shifted_run(s::T, scheme) where {T}
            L = T(4) * T(π)
            xs = ((s, s + L), (s, s + L))
            vs = ((-T(5), T(5)), (-T(5), T(5)))
            prob = LowVlasov2DProblem(; initial_distribution = f0_s,
                params = (s = s, k = T(0.5), α = T(0.2)), timespan = (zero(T), T(1)),
                timestep = T(0.1), xspan = xs, vspan = vs)
            ans = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8), xspan = xs,
                vspan = vs, nparticles = 512, seeding = :halton)
            return integrate(prob, SpaceTimeGalerkin(ans, LowVariationalCoupling(; scheme)))
        end
        # The shifted run moves each position by its rounding at |x| ≈ s, ulp(s) / L relative.
        @testset "$scheme, $(typeof(s))" for scheme in (:midpoint, :energy_conserving, :gauss4),
            (s, rtol) in ((1000.0, 1e-10), (200.0f0, 1.0f-4))

            res_0 = shifted_run(zero(s), scheme)
            res_s = shifted_run(s, scheme)
            @test res_s.converged
            @test res_0.max_iterations <= 10
            @test res_s.max_iterations <= 10
            @test isapprox(res_s.electric_energy, res_0.electric_energy; rtol)
        end
    end

    @testset "Coupled 2D2V two-stream, GeneralMesh asymmetric plasma, Float32, and JET" begin
        prob_ts = NonlinearVlasovPoisson.two_stream_2d(;
            k = (0.5, 0.5), alpha = (0.05, 0.02), vmax = 5.5,
            timespan = (0.0, 20.0), timestep = 0.2)
        ans_ts = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (8, 8),
            xspan = xspan(prob_ts), vspan = vspan(prob_ts),
            nparticles = 2048, seeding = :halton, velocity_stretch = 1.6)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        res_ts = integrate(prob_ts, SpaceTimeGalerkin(ans_ts, c_ec))
        @test res_ts.converged
        @test maximum(res_ts.electric_energy) > 4.0 * res_ts.electric_energy[1]
        @test maximum(abs.(res_ts.total_energy .- res_ts.total_energy[1])) /
              abs(res_ts.total_energy[1]) < 1e-12
        @test maximum(res_ts.gauss_residual) < 1e-12

        # Non-uniform GeneralMesh on shifted 2D domain with asymmetric drifting plasma
        Lx = 4.0 * Float64(pi)
        Ly = 3.0 * Float64(pi)
        xa = -1.2
        ya = -0.8
        u = range(0.0, 1.0; length = 9)
        bx = [xa + Lx * (t + 0.04 * sin(2.0 * Float64(pi) * t)) for t in u]
        by = [ya + Ly * (t - 0.03 * sin(2.0 * Float64(pi) * t)) for t in u]
        bx[1] = xa
        bx[end] = xa + Lx
        by[1] = ya
        by[end] = ya + Ly
        xm = GeneralMesh(bx)
        ym = GeneralMesh(by)
        f0_asym(x, y, vx, vy, ::Any) = (1.0 + 0.2 * cos(0.5 * (x - xa)) +
                                        0.15 * sin(2.0 * Float64(pi) * (y - ya) / Ly)) *
                                       exp(-0.5 * ((vx - 0.3)^2 + (vy + 0.25)^2)) /
                                       (2.0 * Float64(pi))
        prob_asym = LowVlasov2DProblem(;
            initial_distribution = f0_asym,
            timespan = (0.0, 1.0), timestep = 0.25,
            xspan = ((xa, xa + Lx), (ya, ya + Ly)),
            vspan = ((-5.0, 5.0), (-5.0, 5.0)))
        ans_asym = LowFlowMap2DAnsatz(; degree = (2, 2), xmesh = xm, ymesh = ym,
            vspan = ((-5.0, 5.0), (-5.0, 5.0)), nparticles = 256, seeding = :halton)
        res_asym = integrate(prob_asym, SpaceTimeGalerkin(ans_asym, c_ec))
        @test res_asym.converged
        @test maximum(abs.(res_asym.total_energy .- res_asym.total_energy[1])) /
              abs(res_asym.total_energy[1]) < 1e-13
        @test maximum(res_asym.gauss_residual) < 1e-12
        @test abs(res_asym.momentum_x[1]) > 1.0
        @test abs(res_asym.momentum_y[1]) > 1.0
        @test all(x -> xa <= x <= xa + Lx, res_asym.positions_x)
        @test all(y -> ya <= y <= ya + Ly, res_asym.positions_y)

        # Stationary-particle branch (dx == 0 && dy == 0 in _low2d_eval_grad_cellsplit!): a
        # uniform 10 × 10 tensor load at rest balances the background, so no marker moves.
        prob_stat = LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> 1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-1.0, 1.0), (-1.0, 1.0)))
        ans_stat = LowFlowMap2DAnsatz(; ncells = 5, xspan = ((0.0, 2.0), (0.0, 2.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0)), nparticles = (10, 10, 1, 1), seeding = :tensor)
        res_stat = integrate(prob_stat, SpaceTimeGalerkin(ans_stat, c_ec))
        @test res_stat.converged
        @test maximum(res_stat.gauss_residual) < 1e-13
        @test maximum(abs, res_stat.velocities_x) < 1e-13
        @test maximum(abs, res_stat.velocities_y) < 1e-13

        # Float32 across all three schemes + @inferred + JET.report_opt
        prob32 = NonlinearVlasovPoisson.landau_damping_2d(;
            T = Float32, timespan = (0.0f0, 0.4f0), timestep = 0.1f0)
        ans32 = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = xspan(prob32), vspan = vspan(prob32),
            nparticles = 128, seeding = :halton, velocity_stretch = 1.5f0)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            c32 = LowVariationalCoupling(; scheme = sc)
            r32 = @inferred integrate(prob32, SpaceTimeGalerkin(ans32, c32))
            @test eltype(r32.times) === Float32
            @test eltype(r32.electric_energy) === Float32
            @test eltype(r32.total_energy) === Float32
            @test eltype(r32.phi_coeffs) === Float32
            @test r32.converged
            @test maximum(r32.gauss_residual) < 1.0f-4
        end

        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            for sc in (:midpoint, :energy_conserving, :gauss4)
                c_sc = LowVariationalCoupling(; scheme = sc)
                rep = JET.report_opt(M._integrate_low_2d,
                    (typeof(prob_asym), typeof(ans_asym), typeof(c_sc));
                    target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end
    end

    @testset "External uniform magnetic field B0 (cyclotron gyration, Bernstein waves, order)" begin
        # Guard checks on invalid B0
        @test_throws r"^ArgumentError: external magnetic field B0 must not be a Bool" LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> 1.0,
            timespan = (0.0, 1.0), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-1.0, 1.0), (-1.0, 1.0)),
            B0 = true)
        @test_throws r"^ArgumentError: external magnetic field B0 must be finite in Float64" LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> 1.0,
            timespan = (0.0, 1.0), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = ((-1.0, 1.0), (-1.0, 1.0)),
            B0 = Inf)
        @test_throws r"^ArgumentError: external magnetic field B0 must be finite in Float32" LowVlasov2DProblem(;
            initial_distribution = (x, y, vx, vy, ::Any) -> 1.0f0,
            timespan = (0.0f0, 1.0f0), timestep = 0.1f0,
            xspan = ((0.0f0, 2.0f0), (0.0f0, 2.0f0)),
            vspan = ((-1.0f0, 1.0f0), (-1.0f0, 1.0f0)),
            B0 = 1e40)
        @test Base.ispublic(NonlinearVlasovPoisson, :bernstein_2d)
        @test NonlinearVlasovPoisson.landau_damping_2d(; B0 = 0.8).B0 == 0.8
        @test NonlinearVlasovPoisson.oblique_landau_2d(; B0 = -1.2).B0 == -1.2
        @test NonlinearVlasovPoisson.two_stream_2d(; B0 = 0.5).B0 == 0.5

        # Cyclotron rotation of a spatially uniform drifting distribution (ϕ ≡ 0) across two B0 values
        f0_drift(x, y, vx, vy, ::Any) = exp(-0.5 * ((vx - 1.1)^2 + (vy - 0.35)^2)) /
                                        (2.0 * Float64(pi))
        for B0_val in (0.7, 2.3)
            T_end = 1.6
            ans_c = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
                xspan = ((0.0, 4.0), (0.0, 4.0)), vspan = ((-5.0, 5.0), (-5.0, 5.0)),
                nparticles = (6, 6, 6, 6), seeding = :tensor)
            # Temporal convergence: midpoint & energy_conserving O(h^2), gauss4 O(h^4)
            dts = (0.1, 0.05)
            for (sc, lo_ord) in ((:midpoint, 1.9), (:energy_conserving, 1.9), (
                :gauss4, 3.8))
                errs = Float64[]
                for h_dt in dts
                    p_c = LowVlasov2DProblem(;
                        initial_distribution = f0_drift,
                        timespan = (0.0, T_end), timestep = h_dt,
                        xspan = ((0.0, 4.0), (0.0, 4.0)),
                        vspan = ((-5.0, 5.0), (-5.0, 5.0)),
                        B0 = B0_val)
                    r_c = integrate(p_c, SpaceTimeGalerkin(ans_c, LowVariationalCoupling(;
                        scheme = sc)))
                    @test r_c.converged
                    # Exact rotation: P(t) = R(B0 t) P(0) (q = -1 -> dPx/dt = -B0 Py, dPy/dt = +B0 Px)
                    θ = B0_val * T_end
                    px_ex = r_c.momentum_x[1] * cos(θ) - r_c.momentum_y[1] * sin(θ)
                    py_ex = r_c.momentum_x[1] * sin(θ) + r_c.momentum_y[1] * cos(θ)
                    push!(errs, hypot(r_c.momentum_x[end] - px_ex, r_c.momentum_y[end] -
                                                                   py_ex))
                    # Exact kinetic-energy conservation for pure magnetic gyration
                    @test maximum(abs.(r_c.total_energy .- r_c.total_energy[1])) /
                          abs(r_c.total_energy[1]) < 1e-13
                end
                ord = log2(errs[1] / errs[2])
                @test ord > lo_ord
            end
        end

        # Coupled electric and magnetic update: temporal self-convergence of the final velocities
        # of a nonlinear magnetised Landau run against a run at a quarter of the finest step. A
        # Lorentz solve that leaves out the electric force lowers the order of :midpoint to about 1
        # and that of :gauss4 to about 2.
        for B0_val in (0.6, 1.3)
            for (sc, lo_ord) in ((:midpoint, 1.9), (:energy_conserving, 1.9), (
                :gauss4, 3.8))
                v_end = map((0.1, 0.05, 0.0125)) do h_dt
                    p_o = NonlinearVlasovPoisson.landau_damping_2d(; alpha = (0.2, 0.1),
                        timespan = (0.0, 1.0), timestep = h_dt, B0 = B0_val)
                    a_o = LowFlowMap2DAnsatz(; degree = (5, 5), ncells = (6, 6),
                        xspan = xspan(p_o), vspan = vspan(p_o), nparticles = 256,
                        seeding = :halton, velocity_stretch = 1.5)
                    r_o = integrate(p_o,
                        SpaceTimeGalerkin(a_o, LowVariationalCoupling(; scheme = sc)))
                    @test r_o.converged
                    vcat(r_o.velocities_x, r_o.velocities_y)
                end
                err_coarse = maximum(abs.(v_end[1] .- v_end[3]))
                err_fine = maximum(abs.(v_end[2] .- v_end[3]))
                @test log2(err_coarse / err_fine) > lo_ord
            end
        end

        # Coupled nonlinear magnetized oblique Landau / Bernstein wave: energy & Gauss to machine precision
        prob_b = NonlinearVlasovPoisson.bernstein_2d(;
            k = (0.5, 0.5), alpha = (0.15, 0.05), B0 = 1.4, vmax = 5.5,
            timespan = (0.0, 4.0), timestep = 0.1)
        prob_b0 = NonlinearVlasovPoisson.bernstein_2d(;
            k = (0.5, 0.5), alpha = (0.15, 0.05), B0 = 0.0, vmax = 5.5,
            timespan = (0.0, 4.0), timestep = 0.1)
        ans_b = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = xspan(prob_b), vspan = vspan(prob_b),
            nparticles = 512, seeding = :halton, velocity_stretch = 1.5)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        res_b = integrate(prob_b, SpaceTimeGalerkin(ans_b, c_ec))
        res_b0 = integrate(prob_b0, SpaceTimeGalerkin(ans_b, c_ec))
        @test res_b.converged
        @test maximum(abs.(res_b.total_energy .- res_b.total_energy[1])) /
              abs(res_b.total_energy[1]) < 1e-13
        @test maximum(res_b.gauss_residual) < 1e-12
        # Negative control: B0 != 0 must visibly alter the electrostatic evolution vs B0 == 0
        @test abs(res_b.electric_energy[end] - res_b0.electric_energy[end]) /
              res_b0.electric_energy[1] > 1e-2

        # Float32 with B0 != 0 across all three schemes
        prob_b32 = NonlinearVlasovPoisson.bernstein_2d(;
            T = Float32, B0 = 1.2f0, timespan = (0.0f0, 0.4f0), timestep = 0.1f0)
        ans_b32 = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = xspan(prob_b32), vspan = vspan(prob_b32),
            nparticles = 128, seeding = :halton, velocity_stretch = 1.5f0)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            r32 = @inferred integrate(prob_b32,
                SpaceTimeGalerkin(ans_b32, LowVariationalCoupling(; scheme = sc)))
            @test eltype(r32.total_energy) === Float32
            @test r32.converged
            @test maximum(r32.gauss_residual) < 1.0f-4
        end
    end
end
