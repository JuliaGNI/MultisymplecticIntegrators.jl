using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh
using Test

const M = MultisymplecticIntegrators

include("../helpers/nonlinear_vp_reference.jl")

@testset "Low Vlasov 3D3V (6D flow-map variational slab)" begin
    @testset "Scaled product of 1, 2 and 3 factors, $T" for T in (Float64, Float32)
        xs = (T(0.3), T(7.5), T(1.0e-3))
        for n in 1:3
            factors = xs[1:n]
            m, e = @inferred M._low3d_scaled_prod(factors)
            @test m isa T
            @test e isa Int
            @test T(0.5) <= m < one(T)
            @test isapprox(ldexp(BigFloat(m), e), prod(BigFloat, factors);
                rtol = 8 * eps(T))
        end
    end

    @testset "Constructors, accessors, and validation guards" begin
        prob_ld = NonlinearVlasovPoisson.landau_damping_3d(;
            timespan = (0.0, 2.0), timestep = 0.1)
        @test prob_ld isa LowVlasov3DProblem{Float64}
        @test datatype(prob_ld) === Float64
        @test timespan(prob_ld) == (0.0, 2.0)
        @test timestep(prob_ld) == 0.1
        @test xspan(prob_ld) ==
              ((0.0, 4.0 * Float64(pi)), (0.0, 4.0 * Float64(pi)), (0.0, 4.0 * Float64(pi)))
        @test vspan(prob_ld) == ((-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0))
        @test parameters(prob_ld) ==
              (kx = 0.5, ky = 0.5, kz = 0.5, ax = 0.2, ay = 0.2, az = 0.2)

        prob_ob = NonlinearVlasovPoisson.oblique_landau_3d(;
            T = Float32, timespan = (0.0f0, 1.0f0), timestep = 0.1f0)
        @test prob_ob isa LowVlasov3DProblem{Float32}
        @test datatype(prob_ob) === Float32
        p_ob = parameters(prob_ob)
        @test isapprox(sqrt(p_ob.kx^2 + p_ob.ky^2 + p_ob.kz^2), 0.5f0; rtol = 8 *
                                                                              eps(Float32))

        prob_ts = NonlinearVlasovPoisson.two_stream_3d(;
            k = 0.5, alpha = (0.05, 0.02, 0.02), vmax = (4.5, 5.0, 5.5),
            timespan = (0.0, 1.0), timestep = 0.1)
        @test prob_ts isa LowVlasov3DProblem{Float64}
        @test vspan(prob_ts) == ((-4.5, 4.5), (-5.0, 5.0), (-5.5, 5.5))

        # Problem guards
        f0_ok(x, y, z, vx, vy, vz, ::Any) = exp(-0.5 * (vx^2 + vy^2 + vz^2))
        @test_throws r"^ArgumentError: the element type must be a float" LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (0, 1), timestep = 1,
            xspan = ((0, 1), (0, 1), (0, 1)), vspan = ((-1, 1), (-1, 1), (-1, 1)))
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (Float16(0), Float16(1)),
            timestep = Float16(0.1),
            xspan = ((Float16(0), Float16(1)), (Float16(0), Float16(1)),
                (Float16(0), Float16(1))),
            vspan = ((Float16(-1), Float16(1)), (Float16(-1), Float16(1)),
                (Float16(-1), Float16(1))))
        @test_throws r"^ArgumentError: xspan must hold 3 intervals" LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = ((0.0, 1.0), (0.0, 1.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
        @test_throws r"^ArgumentError: vspan must hold 3 intervals" LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.1,
            xspan = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0)))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.0,
            xspan = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))

        @test_throws r"^ArgumentError: k must be a scalar or 3-tuple" NonlinearVlasovPoisson.landau_damping_3d(;
            k = (0.5, 0.5))
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.landau_damping_3d(;
            k = (0.0, 0.5, 0.5))
        @test_throws r"^ArgumentError: perturbation amplitudes alpha must satisfy sum\(abs, alpha\) < 1" NonlinearVlasovPoisson.landau_damping_3d(;
            alpha = (0.4, 0.4, 0.3))
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.landau_damping_3d(;
            vmax = (-1.0, 5.0, 5.0))
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.oblique_landau_3d(;
            k = (0.2, -0.3, 0.3))
        @test_throws r"^ArgumentError: perturbation amplitude alpha must satisfy \|alpha\| < 1" NonlinearVlasovPoisson.oblique_landau_3d(;
            alpha = 1.0)
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.oblique_landau_3d(;
            vmax = 0.0)
        @test_throws r"^ArgumentError: wavenumbers k must be finite and positive" NonlinearVlasovPoisson.two_stream_3d(;
            k = (0.5, 0.5, -0.5))
        @test_throws r"^ArgumentError: perturbation amplitudes alpha must satisfy sum\(abs, alpha\) < 1" NonlinearVlasovPoisson.two_stream_3d(;
            alpha = (0.5, 0.3, 0.3))
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.two_stream_3d(;
            vmax = -2.0)

        # Ansatz constructors: :hybrid (int & 4-tuple), :halton (int & 6-tuple), :tensor, GeneralMesh
        x3 = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0))
        v3 = ((-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0))

        a_hyb_int = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (5, 5, 5),
            xspan = xspan(prob_ld), vspan = vspan(prob_ld),
            nparticles = 16, velocity_stretch = 1.4, n = (3, 3, 3))
        @test degree(a_hyb_int) == (2, 2, 2)
        @test ncells(a_hyb_int) == (5, 5, 5)
        @test xspan(a_hyb_int) == xspan(prob_ld)
        @test vspan(a_hyb_int) == vspan(prob_ld)
        @test a_hyb_int.nparticles == (5, 5, 5, 16, 1, 1)
        @test a_hyb_int.seeding === :hybrid
        @test a_hyb_int.velocity_stretch == 1.4

        a_hyb_4 = LowFlowMap3DAnsatz(; ncells = 4, xspan = x3, vspan = v3,
            nparticles = (2, 2, 2, 4), seeding = :hybrid)
        @test a_hyb_4.nparticles == (2, 2, 2, 4, 1, 1)

        a_hal_int = LowFlowMap3DAnsatz(; degree = 3, ncells = 4, xspan = x3, vspan = v3,
            nparticles = 32, seeding = :halton)
        @test a_hal_int.nparticles == (32, 1, 1, 1, 1, 1)
        @test a_hal_int.seeding === :halton

        a_hal_6 = LowFlowMap3DAnsatz(; ncells = 4, xspan = x3, vspan = v3,
            nparticles = (2, 2, 1, 2, 1, 1), seeding = :halton)
        @test a_hal_6.nparticles == (2, 2, 1, 2, 1, 1)

        a_ts_int = LowFlowMap3DAnsatz(; ncells = 4, xspan = x3, vspan = v3,
            nparticles = 2, seeding = :tensor)
        @test a_ts_int.nparticles == (2, 2, 2, 2, 2, 2)

        a_ts_6 = LowFlowMap3DAnsatz(; ncells = 4, xspan = x3, vspan = v3,
            nparticles = (2, 2, 2, 2, 2, 2), seeding = :tensor)
        @test a_ts_6.nparticles == (2, 2, 2, 2, 2, 2)

        xm_g = GeneralMesh([0.0, 0.3, 0.7, 1.3, 2.0])
        ym_g = GeneralMesh([0.0, 0.4, 0.9, 1.5, 2.5])
        zm_g = GeneralMesh([0.0, 0.5, 1.1, 1.8, 3.0])
        a_gm = LowFlowMap3DAnsatz(; xmesh = xm_g, ymesh = ym_g, zmesh = zm_g,
            vspan = v3, nparticles = 8)
        @test ncells(a_gm) == (4, 4, 4)
        @test xspan(a_gm) == ((0.0, 2.0), (0.0, 2.5), (0.0, 3.0))

        # Ansatz guards
        @test_throws r"^ArgumentError: degree must be an integer or 3-tuple" LowFlowMap3DAnsatz(;
            degree = (2, 2), ncells = 4, xspan = x3, vspan = v3, nparticles = 8)
        @test_throws r"^ArgumentError: degree entries must be ≥ 2" LowFlowMap3DAnsatz(;
            degree = (1, 2, 2), ncells = 4, xspan = x3, vspan = v3, nparticles = 8)
        @test_throws r"^ArgumentError: xspan must hold 3 spatial intervals" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = ((0.0, 2.0), (0.0, 2.0)), vspan = v3, nparticles = 8)
        @test_throws r"^ArgumentError: spatial coordinate types .* must match$" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = ((0.0, 2.0), (0.0f0, 2.0f0), (0.0, 2.0)),
            vspan = v3, nparticles = 8)
        @test_throws r"^ArgumentError: vspan must hold 3 velocity intervals" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = ((-2.0, 2.0), (-2.0, 2.0)), nparticles = 8)
        @test_throws r"^ArgumentError: vspan element types .* do not match xspan element type Float64$" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3,
            vspan = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0), (-2.0f0, 2.0f0)), nparticles = 8)
        @test_throws r"^ArgumentError: vspan must be finite" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = ((-Inf, 2.0), (-2.0, 2.0), (-2.0, 2.0)),
            nparticles = 8)
        @test_throws r"^ArgumentError: vspan intervals must increase" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = ((2.0, -2.0), (-2.0, 2.0), (-2.0, 2.0)),
            nparticles = 8)
        @test_throws r"^ArgumentError: seeding must be :hybrid, :halton, or :tensor" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 8, seeding = :r2)
        @test_throws r"^ArgumentError: nparticles must be an even integer ≥ 2 for :hybrid seeding" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 7, seeding = :hybrid)
        @test_throws r"^ArgumentError: nparticles must be an even integer or 4-tuple" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = (2, 2), seeding = :hybrid)
        @test_throws r"^ArgumentError: nparticles \(nx, ny, nz, nvel\) must have nx, ny, nz ≥ 1 and even nvel ≥ 2" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = (2, 2, 2, 3), seeding = :hybrid)
        @test_throws r"^ArgumentError: nparticles must be an even integer ≥ 2 for :halton seeding" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 15, seeding = :halton)
        @test_throws r"^ArgumentError: nparticles must be an even integer or 6-tuple for :halton seeding" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = (2, 2), seeding = :halton)
        @test_throws r"^ArgumentError: nparticles product must be even and ≥ 2 for :halton seeding" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3,
            nparticles = (3, 3, 3, 3, 3, 3), seeding = :halton)
        @test_throws r"^ArgumentError: nparticles entries must be ≥ 1" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 0, seeding = :tensor)
        @test_throws r"^ArgumentError: nparticles must be a scalar or 6-tuple for :tensor seeding" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = (2, 2), seeding = :tensor)
        @test_throws r"^ArgumentError: nparticles entries must be ≥ 1" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3,
            nparticles = (2, 0, 2, 2, 2, 2), seeding = :tensor)
        # Each of these products wraps to 0 in Int.
        @testset "nparticles product overflow, :$seeding" for (seeding, np) in (
            (:tensor, (2^32, 2^32, 1, 1, 1, 1)), (:hybrid, (2^21, 2^21, 2^21, 2)),
            (:halton, (2^32, 2^32, 2, 1, 1, 1)))
            @test_throws r"^ArgumentError: nparticles product overflows Int" LowFlowMap3DAnsatz(;
                ncells = 4, xspan = x3, vspan = v3, nparticles = np, seeding = seeding)
        end
        @test_throws r"^ArgumentError: velocity_stretch must be finite and non-negative" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 8, velocity_stretch = -1.0)
        @test_throws r"^ArgumentError: velocity_stretch = 800.0 overflows sinh" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 8, velocity_stretch = 800.0)
        x3_f32 = ((0.0f0, 2.0f0), (0.0f0, 2.0f0), (0.0f0, 2.0f0))
        v3_f32 = ((-2.0f0, 2.0f0), (-2.0f0, 2.0f0), (-2.0f0, 2.0f0))
        @test_throws r"^ArgumentError: velocity_stretch = 100.0 overflows sinh" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3_f32, vspan = v3_f32, nparticles = 8,
            velocity_stretch = 100.0f0)
        @test LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3_f32, vspan = v3_f32, nparticles = 8,
            velocity_stretch = 80.0f0).velocity_stretch == 80.0f0
        @test_throws r"^ArgumentError: n must be ≥ degree \+ 1 = \(4, 3, 5\) per axis, got \(4, 3, 4\)$" LowFlowMap3DAnsatz(;
            degree = (3, 2, 4), ncells = 6, xspan = x3, vspan = v3, nparticles = 8,
            n = (4, 3, 4))
        @test_throws r"^ArgumentError: n must be ≥ degree \+ 1 = \(4, 3, 5\) per axis, got \(4, 2, 5\)$" LowFlowMap3DAnsatz(;
            degree = (3, 2, 4), ncells = 6, xspan = x3, vspan = v3, nparticles = 8,
            n = (4, 2, 5))
        @test_throws r"^ArgumentError: n must be ≥ degree \+ 1 = \(4, 4, 4\) per axis, got \(3, 3, 3\)$" LowFlowMap3DAnsatz(;
            ncells = 4, xspan = x3, vspan = v3, nparticles = 8, n = 3)
        @test LowFlowMap3DAnsatz(; degree = (3, 2, 4), ncells = 6, xspan = x3, vspan = v3,
            nparticles = 8, n = (4, 3, 5)).degree == (3, 2, 4)

        # Coupling and integration compatibility guards
        @test_throws r"^ArgumentError: LowFlowMap3DAnsatz is an ansatz, not a method" integrate(
            prob_ld, a_hyb_int)
        @test_throws r"^ArgumentError: CoefficientRestriction cannot pair with a LowFlowMap3DAnsatz" integrate(
            prob_ld, SpaceTimeGalerkin(a_hyb_int, CoefficientRestriction()))
        a_f32 = LowFlowMap3DAnsatz(; ncells = 4,
            xspan = ((0.0f0, Float32(4π)), (0.0f0, Float32(4π)), (0.0f0, Float32(4π))),
            vspan = ((-5.0f0, 5.0f0), (-5.0f0, 5.0f0), (-5.0f0, 5.0f0)), nparticles = 8)
        @test_throws r"^ArgumentError: problem element type Float64 does not match ansatz element type Float32$" integrate(
            prob_ld, SpaceTimeGalerkin(a_f32))
        a_badx = LowFlowMap3DAnsatz(; ncells = 4, xspan = x3,
            vspan = vspan(prob_ld), nparticles = 8)
        @test_throws r"^ArgumentError: problem xspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badx))
        a_badv = LowFlowMap3DAnsatz(; ncells = 4, xspan = xspan(prob_ld),
            vspan = ((-4.0, 4.0), (-4.0, 4.0), (-4.0, 4.0)), nparticles = 8)
        @test_throws r"^ArgumentError: problem vspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badv))

        prob_neg = LowVlasov3DProblem(;
            initial_distribution = (x, y, z, vx, vy, vz, ::Any) -> -1.0,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = x3, vspan = v3)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_hyb_4))
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_hal_6))
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_ts_6))
        prob_zero = LowVlasov3DProblem(;
            initial_distribution = (x, y, z, vx, vy, vz, ::Any) -> 0.0,
            timespan = (0.0, 0.2), timestep = 0.1, xspan = x3, vspan = v3)
        @test_throws r"^ArgumentError: initial_distribution integrates to zero" integrate(
            prob_zero, SpaceTimeGalerkin(a_hyb_4))
        prob_short = LowVlasov3DProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 0.05), timestep = 0.2,
            xspan = x3, vspan = v3)
        @test_throws r"^ArgumentError: timespan .* yield fewer than 1 step" integrate(
            prob_short, SpaceTimeGalerkin(a_hyb_4))
    end

    @testset "Scaled product: significand and exponent of the factors' product" begin
        for T in (Float32, Float64)
            # The call shapes of the seeding: two factors and three, then four.
            for factors in (T.((0.3, 7.0)), T.((0.3, 7.0, 0.05)), T.((0.3, 7.0, 0.05, 2.5)))
                m, e = M._low3d_scaled_prod(factors)
                @test T(1 / 2) <= m < one(T)
                @test e isa Int
                @test ldexp(m, e) ≈ prod(big, factors) rtol = 8 * eps(T)
            end
            # A product far outside the range of `T` keeps its significand and exponent.
            big_factors = (floatmax(T) / 4, floatmax(T) / 8, T(3))
            m, e = M._low3d_scaled_prod(big_factors)
            @test isfinite(m) && e > exponent(floatmax(T))
            @test big(m) * big(2)^e ≈ prod(big, big_factors) rtol = 8 * eps(T)
        end
    end

    @testset "Oblique 3D3V nonlinear Landau vs exact 1D1V rotational Strang reference" begin
        prob = NonlinearVlasovPoisson.oblique_landau_3d(;
            alpha = 0.5, vmax = 5.0, timespan = (0.0, 5.0), timestep = 0.1)
        Lx = xspan(prob)[1][2] - xspan(prob)[1][1]
        Ly = xspan(prob)[2][2] - xspan(prob)[2][1]
        Lz = xspan(prob)[3][2] - xspan(prob)[3][1]
        vol3 = Lx * Ly * Lz
        # By rotational invariance of the unbounded Maxwellian, an oblique 3D wave with
        # wavevector `k` matches the 1D1V electric energy density `E_pot / L` at wavenumber
        # `‖k‖₂ = 0.5`; the velocity cube truncation makes the match approximate.
        f0_1d(x, v) = (1.0 + 0.5 * cos(0.5 * x)) * exp(-0.5 * v^2) / sqrt(2.0 * Float64(pi))
        L_ref = 4.0 * Float64(pi)
        ed_ref = reference_nonlinear_vp(f0_1d, L_ref, 5.5, 5.0, 0.1; Nx = 48, Nv = 96).E_pot ./
                 L_ref

        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        ans_hyb = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (6, 6, 6),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = (6, 6, 6, 64), seeding = :hybrid, velocity_stretch = 1.6)
        res_hyb = @inferred integrate(prob, SpaceTimeGalerkin(ans_hyb, c_ec))
        err_hyb = norm(res_hyb.electric_energy ./ vol3 .- ed_ref) / norm(ed_ref)
        dE_hyb = maximum(abs.(res_hyb.total_energy .- res_hyb.total_energy[1])) /
                 abs(res_hyb.total_energy[1])

        @test res_hyb.converged
        @test all(>=(0.0), res_hyb.weights)
        @test isapprox(sum(res_hyb.weights), vol3; rtol = 32 * eps(Float64))
        @test err_hyb < 0.22
        @test dE_hyb < 1e-12
        @test maximum(res_hyb.gauss_residual) < 1e-11
        @test maximum(abs.(res_hyb.momentum_x .- res_hyb.momentum_x[1])) < 1e-10
        @test maximum(abs.(res_hyb.momentum_y .- res_hyb.momentum_y[1])) < 1e-10
        @test maximum(abs.(res_hyb.momentum_z .- res_hyb.momentum_z[1])) < 1e-10

        # 6D reflection-paired Halton QMC with velocity stretch
        ans_hal = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (6, 6, 6),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 4096, seeding = :halton, velocity_stretch = 1.6)
        res_hal = integrate(prob, SpaceTimeGalerkin(ans_hal, c_ec))
        dE_hal = maximum(abs.(res_hal.total_energy .- res_hal.total_energy[1])) /
                 abs(res_hal.total_energy[1])
        @test res_hal.converged
        @test dE_hal < 1e-12
        @test maximum(res_hal.gauss_residual) < 1e-11
        @test maximum(abs.(res_hal.momentum_x .- res_hal.momentum_x[1])) < 1e-10
        @test maximum(abs.(res_hal.momentum_y .- res_hal.momentum_y[1])) < 1e-10
        @test maximum(abs.(res_hal.momentum_z .- res_hal.momentum_z[1])) < 1e-10
    end

    @testset "4-level temporal convergence in 3D3V (:midpoint, :energy_conserving, :gauss4)" begin
        dts = (0.1, 0.05, 0.025, 0.0125)
        mkprob(h) = NonlinearVlasovPoisson.landau_damping_3d(;
            k = (0.5, 0.5, 0.5), alpha = (0.2, 0.2, 0.2), vmax = 4.5,
            timespan = (0.0, 1.6), timestep = h)
        p0 = mkprob(0.1)
        ans_d2 = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (6, 6, 6),
            xspan = xspan(p0), vspan = vspan(p0),
            nparticles = 256, seeding = :halton, velocity_stretch = 1.5)
        ans_d3 = LowFlowMap3DAnsatz(; degree = (3, 3, 3), ncells = (6, 6, 6),
            xspan = xspan(p0), vspan = vspan(p0),
            nparticles = 256, seeding = :halton, velocity_stretch = 1.5)
        ans_d5 = LowFlowMap3DAnsatz(; degree = (5, 5, 5), ncells = (6, 6, 6),
            xspan = xspan(p0), vspan = vspan(p0),
            nparticles = 256, seeding = :halton, velocity_stretch = 1.5)

        c_mid = LowVariationalCoupling(; scheme = :midpoint)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)

        ref_d2 = integrate(mkprob(0.0025), SpaceTimeGalerkin(ans_d2, c_g4))
        ref_d3 = integrate(mkprob(0.0025), SpaceTimeGalerkin(ans_d3, c_g4))
        ref_d5 = integrate(mkprob(0.0025), SpaceTimeGalerkin(ans_d5, c_g4))

        runs_mid = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d3, c_mid)) for hc in dts]
        runs_ec = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d2, c_ec)) for hc in dts]
        runs_g4 = [integrate(mkprob(hc), SpaceTimeGalerkin(ans_d5, c_g4)) for hc in dts]

        errs_mid = [norm(r.phi_coeffs .- ref_d3.phi_coeffs) / norm(ref_d3.phi_coeffs)
                    for r in runs_mid]
        errs_ec = [norm(r.phi_coeffs .- ref_d2.phi_coeffs) / norm(ref_d2.phi_coeffs)
                   for r in runs_ec]
        errs_g4 = [norm(r.phi_coeffs .- ref_d5.phi_coeffs) / norm(ref_d5.phi_coeffs)
                   for r in runs_g4]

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
        @test all(o -> 1.90 < o < 2.10, ords_mid)
        @test all(o -> 1.90 < o < 2.10, ords_ec)
        @test all(o -> 3.90 < o < 4.10, ords_g4)
        @test dE_ec_max < 1e-13
        @test dE_g4_fine < 1e-3 * dE_mid_fine
        @test maximum(runs_g4[end].gauss_residual) < 1e-12
    end

    @testset "Default tolerance far from the origin" begin
        # The same Landau problem on [s, s + 4π]³: one ulp of a position there exceeds the
        # default tolerance 100 eps(T), which an absolute test on positions never meets.
        f0_s(x, y, z, vx, vy, vz, p) = (1 + p.α * cos(p.k * (x - p.s)) +
                                        p.α * cos(p.k * (y - p.s)) +
                                        p.α * cos(p.k * (z - p.s))) *
                                       exp(-(vx^2 + vy^2 + vz^2) / 2)
        function shifted_run(s::T, scheme) where {T}
            L = T(4) * T(π)
            xs = ((s, s + L), (s, s + L), (s, s + L))
            vs = ((-T(5), T(5)), (-T(5), T(5)), (-T(5), T(5)))
            prob = LowVlasov3DProblem(; initial_distribution = f0_s,
                params = (s = s, k = T(0.5), α = T(0.2)), timespan = (zero(T), T(0.5)),
                timestep = T(0.1), xspan = xs, vspan = vs)
            ans = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4), xspan = xs,
                vspan = vs, nparticles = 256, seeding = :halton)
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

    @testset "Box with one long axis: constant Poisson mode found per axis" begin
        # A charge along z lives in the modes of the z axis alone, whose eigenvalues scale as
        # 1/Lz². On a uniform z mesh the field energy at t = 0 then scales as Lz³, so the unit
        # cube is the reference. At Lz = 400 in Float32 the lowest z eigenvalues lie below
        # 100 eps(T) times the largest x eigenvalue, so one threshold on the eigenvalue sum
        # would drop them and leave the field energy at rounding level.
        f0_z(x, y, z, vx, vy, vz, p) = (1 + p.α * cos(p.k * z)) *
                                       exp(-(vx^2 + vy^2 + vz^2) / 2)
        function long_z_run(Lz::T) where {T}
            xs = ((zero(T), one(T)), (zero(T), one(T)), (zero(T), Lz))
            vs = ((-T(4), T(4)), (-T(4), T(4)), (-T(4), T(4)))
            prob = LowVlasov3DProblem(; initial_distribution = f0_z,
                params = (k = T(2) * T(π) / Lz, α = T(0.5)), timespan = (zero(T), T(0.1)),
                timestep = T(0.1), xspan = xs, vspan = vs)
            ans = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4), xspan = xs,
                vspan = vs, nparticles = 2)
            return integrate(prob, SpaceTimeGalerkin(ans))
        end
        Lz = 400.0f0
        ref = long_z_run(one(Lz))
        res = long_z_run(Lz)
        @test ref.converged
        @test res.converged
        @test isapprox(res.electric_energy[1] / Lz^3, ref.electric_energy[1];
            rtol = 32 * eps(Float32))
    end

    @testset "Float32 range limits: weights, path averages, cell crossings, tolerance" begin
        T = Float32
        xs = ((zero(T), one(T)), (zero(T), one(T)), (zero(T), one(T)))
        vs = ((-T(6), T(6)), (-T(6), T(6)), (-T(6), T(6)))
        g(x) = 1 + cos(2 * Float64(π) * x) / 2
        # The tensor markers sit at the stretch centre, where each Jacobian factor is
        # 2 β v_half / sinh(β): 4.1e-15 at β = 40, whose cube is subnormal in Float32, and
        # 3.5e-32 at β = 80, whose cube is zero. The one hybrid pair shares one Jacobian, whose
        # product is zero at β = 80. A density of 1f38 overflows the raw weights. The normalised
        # weights are g(xᵢ) / ∑ g in every case.
        g_ref = [g((i - 0.5) / 4) for i in 1:4]
        @testset "β = $beta, f₀ scale $s, :$seeding" for (beta, s) in (
                (T(40), one(T)), (T(80), one(T)), (zero(T), T(1.0e38))),
            (seeding, np, w_ref) in ((:tensor, (4, 1, 1, 1, 1, 1), g_ref / sum(g_ref)),
                (:hybrid, (4, 1, 1, 2), repeat(g_ref / (2 * sum(g_ref)); inner = 2)))

            prob = LowVlasov3DProblem(;
                initial_distribution = (x, y, z, vx, vy, vz, p) -> p.s * T(g(x)),
                params = (; s), timespan = (zero(T), T(0.1)), timestep = T(0.1),
                xspan = xs, vspan = vs)
            ans = LowFlowMap3DAnsatz(; degree = 2, ncells = 4, xspan = xs, vspan = vs,
                nparticles = np, seeding, velocity_stretch = beta)
            res = integrate(prob, SpaceTimeGalerkin(ans))
            @test isapprox(res.weights, w_ref; rtol = 8 * eps(T))
        end
        # Halton velocities sit off the stretch centre. Rounding u to Float32 moves β (2u - 1) by
        # up to 2 β eps(T) per axis, so a Float64 run gives the weights to 6 β eps(T).
        function halton_weights(::Type{S}) where {S}
            xs_s = ((zero(S), one(S)), (zero(S), one(S)), (zero(S), one(S)))
            vs_s = ((-S(6), S(6)), (-S(6), S(6)), (-S(6), S(6)))
            prob = LowVlasov3DProblem(;
                initial_distribution = (x, y, z, vx, vy, vz, p) -> S(g(x)),
                timespan = (zero(S), S(0.1)), timestep = S(0.1), xspan = xs_s, vspan = vs_s)
            ans = LowFlowMap3DAnsatz(; degree = 2, ncells = 4, xspan = xs_s, vspan = vs_s,
                nparticles = 16, seeding = :halton, velocity_stretch = S(80))
            return integrate(prob, SpaceTimeGalerkin(ans)).weights
        end
        @test isapprox(halton_weights(T), halton_weights(Float64);
            rtol = 6 * 80 * eps(T))

        # ϕ depends on y alone, so the path average of ∂_yϕ from y₀ to y₁ is
        # (ϕ(y₁) - ϕ(y₀)) / (y₁ - y₀). The path stays at x = 2²⁰ + 1/2, where 16 eps(T) |x| = 2,
        # and crosses the y knot at 1/4.
        xa = T(2)^20
        xs_far = ((xa, xa + one(T)), (zero(T), one(T)), (zero(T), one(T)))
        ans_far = LowFlowMap3DAnsatz(; degree = 2, ncells = 4, xspan = xs_far, vspan = vs,
            nparticles = 2)
        xbasis, ybasis, zbasis = ans_far.xbasis, ans_far.ybasis, ans_far.zbasis
        c = T[0.3, -1.1, 0.8, 0.0]
        Phi = zeros(T, M.nbasis(xbasis), M.nbasis(ybasis), M.nbasis(zbasis))
        for k in axes(Phi, 3), j in axes(Phi, 2), i in axes(Phi, 1)
            Phi[i, j, k] = c[j]
        end
        function phi_y(y)
            vals = zeros(T, M.degree(ybasis) + 1)
            j0 = M.evaluate_all!(vals, ybasis, y)
            return sum(c[M.basis_index(ybasis, j0 + k)] * vals[k + 1]
            for k in 0:M.degree(ybasis))
        end
        bufs = [zeros(T, 3) for _ in 1:6]
        brk(basis) = Vector{T}(M.breakpoints(M.mesh(basis)))
        gl_xi = T[-sqrt(T(3) / 5), 0, sqrt(T(3) / 5)]
        gl_w = T[5 / 9, 8 / 9, 5 / 9]
        x0, y0, y1, z0 = xa + T(0.5), T(0.125), T(0.375), T(0.5)
        g_avg = M._low3d_eval_grad_cellsplit!(bufs..., xbasis, ybasis, zbasis,
            brk(xbasis), brk(ybasis), brk(zbasis), gl_xi, gl_w, Phi,
            x0, y0, z0, x0, y1, z0, xa, xa + one(T), one(T),
            zero(T), one(T), one(T), zero(T), one(T), one(T))
        @test isapprox(g_avg[2], (phi_y(y1) - phi_y(y0)) / (y1 - y0); rtol = 8 * eps(T))

        # Two x cells one ulp wide near 0.9: a path over 2.5 periods meets them again at
        # τ ≈ 0.76, where one crossing, ulp(0.9f0) / 2.5, is below half an ulp of τ.
        xm = GeneralMesh(T[0, 0.5, 0.9, nextfloat(0.9f0), nextfloat(0.9f0, 2), 1])
        ans_ulp = LowFlowMap3DAnsatz(; degree = 2, xmesh = xm, ncells = (5, 4, 4),
            xspan = xs, vspan = vs, nparticles = 2)
        Phi_ulp = T.(sin.(1:(M.nbasis(ans_ulp.xbasis) * 16)))
        @test_throws r"^ArgumentError: a characteristic crosses a cell in a fraction of the step that Float32 cannot resolve" M._low3d_eval_grad_cellsplit!(
            bufs..., ans_ulp.xbasis, ans_ulp.ybasis, ans_ulp.zbasis,
            brk(ans_ulp.xbasis), brk(ans_ulp.ybasis), brk(ans_ulp.zbasis), gl_xi, gl_w,
            reshape(Phi_ulp, :, 4, 4), T(0.05), T(0.5), T(0.5), T(2.55), T(0.5), T(0.5),
            zero(T), one(T), one(T), zero(T), one(T), one(T), zero(T), one(T), one(T))

        # A Float64 tolerance that converts to Inf or 0 in Float32 is rejected.
        prob_tol = LowVlasov3DProblem(;
            initial_distribution = (x, y, z, vx, vy, vz, p) -> one(T),
            timespan = (zero(T), T(0.1)), timestep = T(0.1), xspan = xs, vspan = vs)
        ans_tol = LowFlowMap3DAnsatz(; degree = 2, ncells = 4, xspan = xs, vspan = vs,
            nparticles = 2)
        @test_throws r"^ArgumentError: tol = 1.0e40 is Inf in Float32" integrate(prob_tol,
            SpaceTimeGalerkin(ans_tol, LowVariationalCoupling(; tol = 1e40)))
        @test_throws r"^ArgumentError: tol = 1.0e-50 is 0.0 in Float32" integrate(prob_tol,
            SpaceTimeGalerkin(ans_tol, LowVariationalCoupling(; tol = 1e-50)))

        # A timestep that does not divide the span ends `times` at the last whole step.
        prob_t = LowVlasov3DProblem(;
            initial_distribution = (x, y, z, vx, vy, vz, p) -> exp(-(vx^2 + vy^2 + vz^2) /
                                                                   2),
            timespan = (0.0, 1.0), timestep = 0.3, xspan = (
                (0.0, 1.0), (0.0, 1.0), (0.0, 1.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
        ans_t = LowFlowMap3DAnsatz(; degree = 2, ncells = 4, xspan = xspan(prob_t),
            vspan = vspan(prob_t), nparticles = 2)
        @test integrate(prob_t, SpaceTimeGalerkin(ans_t)).times ≈ [0.0, 0.3, 0.6, 0.9]
    end

    @testset "Coupled 3D3V two-stream, GeneralMesh asymmetric plasma, Float32, and JET" begin
        prob_ts = NonlinearVlasovPoisson.two_stream_3d(;
            k = (0.5, 0.5, 0.5), alpha = (0.05, 0.02, 0.02), vmax = 5.0,
            timespan = (0.0, 18.0), timestep = 0.2)
        ans_ts = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (6, 6, 6),
            xspan = xspan(prob_ts), vspan = vspan(prob_ts),
            nparticles = (6, 6, 6, 32), seeding = :hybrid, velocity_stretch = 1.4)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        res_ts = integrate(prob_ts, SpaceTimeGalerkin(ans_ts, c_ec))
        @test res_ts.converged
        @test maximum(res_ts.electric_energy) > 50.0 * res_ts.electric_energy[1]
        @test maximum(abs.(res_ts.total_energy .- res_ts.total_energy[1])) /
              abs(res_ts.total_energy[1]) < 1e-12
        @test maximum(abs.(res_ts.momentum_x .- res_ts.momentum_x[1])) < 1e-10
        @test maximum(abs.(res_ts.momentum_y .- res_ts.momentum_y[1])) < 1e-10
        @test maximum(abs.(res_ts.momentum_z .- res_ts.momentum_z[1])) < 1e-10
        @test maximum(res_ts.gauss_residual) < 1e-11

        # Non-uniform GeneralMesh on shifted 3D domain with asymmetric drifting plasma
        Lx = 4.0 * Float64(pi)
        Ly = 3.0 * Float64(pi)
        Lz = 2.5 * Float64(pi)
        xa = -1.2
        ya = -0.8
        za = -0.5
        u = range(0.0, 1.0; length = 7)
        bx = [xa + Lx * (t + 0.04 * sin(2.0 * Float64(pi) * t)) for t in u]
        by = [ya + Ly * (t - 0.03 * sin(2.0 * Float64(pi) * t)) for t in u]
        bz = [za + Lz * (t + 0.025 * sin(2.0 * Float64(pi) * t)) for t in u]
        bx[1] = xa
        bx[end] = xa + Lx
        by[1] = ya
        by[end] = ya + Ly
        bz[1] = za
        bz[end] = za + Lz
        xm = GeneralMesh(bx)
        ym = GeneralMesh(by)
        zm = GeneralMesh(bz)
        norm3 = (2.0 * Float64(pi)) * sqrt(2.0 * Float64(pi))
        f0_asym(x, y, z, vx, vy, vz, ::Any) = (1.0 + 0.2 * cos(0.5 * (x - xa)) +
                                               0.15 *
                                               sin(2.0 * Float64(pi) * (y - ya) / Ly) +
                                               0.1 * cos(2.0 * Float64(pi) * (z - za) / Lz)) *
                                              exp(-0.5 * ((vx - 0.3)^2 + (vy + 0.25)^2 +
                                                   (vz - 0.2)^2)) / norm3
        prob_asym = LowVlasov3DProblem(;
            initial_distribution = f0_asym,
            timespan = (0.0, 1.0), timestep = 0.25,
            xspan = ((xa, xa + Lx), (ya, ya + Ly), (za, za + Lz)),
            vspan = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)))
        ans_asym = LowFlowMap3DAnsatz(; degree = (2, 2, 2),
            xmesh = xm, ymesh = ym, zmesh = zm,
            vspan = ((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5)),
            nparticles = 256, seeding = :halton)
        res_asym = integrate(prob_asym, SpaceTimeGalerkin(ans_asym, c_ec))
        @test res_asym.converged
        @test maximum(abs.(res_asym.total_energy .- res_asym.total_energy[1])) /
              abs(res_asym.total_energy[1]) < 1e-12
        @test maximum(res_asym.gauss_residual) < 1e-11
        @test abs(res_asym.momentum_x[1]) > 1.0
        @test abs(res_asym.momentum_y[1]) > 1.0
        @test abs(res_asym.momentum_z[1]) > 1.0
        @test all(x -> xa <= x <= xa + Lx, res_asym.positions_x)
        @test all(y -> ya <= y <= ya + Ly, res_asym.positions_y)
        @test all(z -> za <= z <= za + Lz, res_asym.positions_z)

        # Stationary-particle branch (dx == dy == dz == 0) and :tensor seeding
        prob_stat = LowVlasov3DProblem(;
            initial_distribution = (x, y, z, vx, vy, vz, ::Any) -> 1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
        ans_stat = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = 4,
            xspan = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            nparticles = (2, 2, 2, 3, 3, 3), seeding = :tensor)
        res_stat = integrate(prob_stat, SpaceTimeGalerkin(ans_stat, c_ec))
        @test res_stat.converged
        @test maximum(res_stat.gauss_residual) < 1e-12

        # A uniform 4 × 4 × 4 tensor load at rest, one marker per cell midpoint, balances the
        # background, so no marker moves.
        ans_rest = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = 4,
            xspan = ((0.0, 2.0), (0.0, 2.0), (0.0, 2.0)),
            vspan = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)),
            nparticles = (4, 4, 4, 1, 1, 1), seeding = :tensor)
        res_rest = integrate(prob_stat, SpaceTimeGalerkin(ans_rest, c_ec))
        @test res_rest.converged
        @test maximum(res_rest.gauss_residual) < 1e-13
        @test maximum(abs, res_rest.velocities_x) < 1e-13
        @test maximum(abs, res_rest.velocities_y) < 1e-13
        @test maximum(abs, res_rest.velocities_z) < 1e-13
        at_midpoint(x) = abs(mod(x, 0.5) - 0.25) < 1e-13
        @test all(at_midpoint, res_rest.positions_x)
        @test all(at_midpoint, res_rest.positions_y)
        @test all(at_midpoint, res_rest.positions_z)

        # Float32 across all three schemes + @inferred + JET.report_opt
        prob32 = NonlinearVlasovPoisson.landau_damping_3d(;
            T = Float32, timespan = (0.0f0, 0.4f0), timestep = 0.1f0)
        ans32 = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (5, 5, 5),
            xspan = xspan(prob32), vspan = vspan(prob32),
            nparticles = 64, seeding = :halton, velocity_stretch = 1.4f0)
        # The eigenbasis Poisson solve leaves a Gauss residual of order eps(T) times the charge
        # it balances. The background b₁ and the deposit ρ each sum to Lx Ly Lz, which bounds
        # every entry of b₁ - ρ. The residual stays below eps(T) Lx Ly Lz / 2 in Float32 and
        # Float64 for 4 to 8 cells per axis and 64 to 512 markers; the bound is four times that.
        vol32 = prod(hi - lo for (lo, hi) in xspan(prob32))
        for sc in (:midpoint, :energy_conserving, :gauss4)
            c32 = LowVariationalCoupling(; scheme = sc)
            r32 = @inferred integrate(prob32, SpaceTimeGalerkin(ans32, c32))
            @test eltype(r32.times) === Float32
            @test eltype(r32.electric_energy) === Float32
            @test eltype(r32.total_energy) === Float32
            @test eltype(r32.phi_coeffs) === Float32
            @test r32.converged
            @test maximum(r32.gauss_residual) < 2 * eps(Float32) * vol32
        end

        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            for sc in (:midpoint, :energy_conserving, :gauss4)
                c_sc = LowVariationalCoupling(; scheme = sc)
                rep = JET.report_opt(M._integrate_low_3d,
                    (typeof(prob_asym), typeof(ans_asym), typeof(c_sc));
                    target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end
    end
end
