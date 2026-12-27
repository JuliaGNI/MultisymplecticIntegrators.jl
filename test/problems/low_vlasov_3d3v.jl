using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: mul!, norm
using MultisymplecticIntegrators
using Random: Xoshiro
using SimpleSplines: GeneralMesh, SpectralOperator, UniformMesh, basis_index, degree,
                     evaluate_all!, nbasis, (..)
using Test

const M = MultisymplecticIntegrators

include("../helpers/allocations.jl")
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
        # Positional and parametric constructors enforce the same guards as the keyword form
        x3_ok = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
        v3_ok = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0))
        x3_f32 = ((0.0f0, 1.0f0), (0.0f0, 1.0f0), (0.0f0, 1.0f0))
        v3_f32 = ((-1.0f0, 1.0f0), (-1.0f0, 1.0f0), (-1.0f0, 1.0f0))
        prob_pos = LowVlasov3DProblem(f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x3_ok, v3_ok)
        @test prob_pos isa LowVlasov3DProblem{Float64}
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (Float16(0), Float16(1)), Float16(0.1),
            ((Float16(0), Float16(1)), (Float16(0), Float16(1)),
                (Float16(0), Float16(1))),
            ((Float16(-1), Float16(1)), (Float16(-1), Float16(1)),
                (Float16(-1), Float16(1))))
        @test_throws r"^ArgumentError: timespan must increase" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (1.0, 0.0), 0.1, x3_ok, v3_ok)
        @test_throws r"^ArgumentError: timespan must be finite" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, Inf), 0.1, x3_ok, v3_ok)
        @test_throws r"^ArgumentError: timespan must be finite" LowVlasov3DProblem{
            Float32, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0f0, 1.0e40), 0.1f0, x3_f32, v3_f32)
        @test_throws r"^ArgumentError: xspan must increase" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1,
            ((0.0, 1.0), (1.0, 0.0), (0.0, 1.0)), v3_ok)
        @test_throws r"^ArgumentError: xspan must be finite" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1,
            ((0.0, 1.0), (0.0, Inf), (0.0, 1.0)), v3_ok)
        @test_throws r"^ArgumentError: vspan must increase" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x3_ok,
            ((-1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)))
        @test_throws r"^ArgumentError: vspan must be finite" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x3_ok,
            ((-1.0, 1.0), (-1.0, 1.0), (-Inf, 1.0)))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), -0.1, x3_ok, v3_ok)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov3DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), Inf, x3_ok, v3_ok)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov3DProblem{
            Float64, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0, 1.0), NaN, x3_ok, v3_ok)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov3DProblem{
            Float32, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0f0, 1.0f0), 1.0e40, x3_f32, v3_f32)
        prob_conv = LowVlasov3DProblem{Float64, typeof(f0_ok), Float64}(
            f0_ok, 1, (0.0, 1.0), 0.1, x3_ok, v3_ok)
        @test prob_conv.params === 1.0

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

    @testset "BLAS 3D Kronecker contraction (_apply_kronecker_3d!)" begin
        function kronecker_3d_oracle(A, B, C, In)
            nx, ny, nz = size(In)
            out = zeros(BigFloat, nx, ny, nz)
            for c in 1:nz, b in 1:ny, a in 1:nx
                s = zero(BigFloat)
                for k in 1:nz, j in 1:ny, i in 1:nx
                    s += BigFloat(A[a, i]) * BigFloat(B[b, j]) * BigFloat(C[c, k]) *
                         BigFloat(In[i, j, k])
                end
                out[a, b, c] = s
            end
            return out
        end

        @testset "Oracle agreement, edges, and allocations, $T" for T in (Float32, Float64)
            rng = Xoshiro(20260416)
            for (nx, ny, nz) in ((5, 7, 6), (4, 3, 5))
                # Non-symmetric factors detect dropped transposes on any mode
                A = T.(randn(rng, nx, nx))
                B = T.(randn(rng, ny, ny))
                C = T.(randn(rng, nz, nz))
                In = T.(randn(rng, nx, ny, nz))
                Out0 = T.(randn(rng, nx, ny, nz))
                ref = kronecker_3d_oracle(A, B, C, In)
                scale = norm(A) * norm(B) * norm(C) * norm(In)
                tol = 8 * max(nx, ny, nz) * eps(T) * max(scale, one(T))

                Tmp1 = zeros(T, nx, ny, nz)
                Tmp2 = zeros(T, nx, ny, nz)
                Out = copy(Out0)
                M._apply_kronecker_3d!(Out, Tmp1, Tmp2, A, B, C, In, false)
                @test eltype(Out) === T
                @test maximum(abs, BigFloat.(Out) .- ref) <= tol

                # add = false overwrites pre-existing NaN in Out cleanly
                fill!(Out, T(NaN))
                M._apply_kronecker_3d!(Out, Tmp1, Tmp2, A, B, C, In, false)
                @test all(isfinite, Out)
                @test maximum(abs, BigFloat.(Out) .- ref) <= tol

                # add = true accumulates into Out0
                copyto!(Out, Out0)
                M._apply_kronecker_3d!(Out, Tmp1, Tmp2, A, B, C, In, true)
                @test eltype(Out) === T
                ref_add = BigFloat.(Out0) .+ ref
                tol_add = 8 * max(nx, ny, nz) * eps(T) *
                          max(norm(Out0) + scale, one(T))
                @test maximum(abs, BigFloat.(Out) .- ref_add) <= tol_add
            end

            # Unit dimension (1, 1, 1)
            A1 = fill(T(2.5), 1, 1)
            B1 = fill(T(-1.25), 1, 1)
            C1 = fill(T(0.75), 1, 1)
            In1 = fill(T(3.5), 1, 1, 1)
            Out1 = fill(T(1.5), 1, 1, 1)
            Tmp1_1 = zeros(T, 1, 1, 1)
            Tmp2_1 = zeros(T, 1, 1, 1)
            exact1 = A1[1, 1] * B1[1, 1] * C1[1, 1] * In1[1, 1, 1]
            M._apply_kronecker_3d!(Out1, Tmp1_1, Tmp2_1, A1, B1, C1, In1, false)
            @test eltype(Out1) === T
            @test isapprox(Out1[1, 1, 1], exact1; rtol = 8 * eps(T))
            Out1[1, 1, 1] = T(1.5)
            M._apply_kronecker_3d!(Out1, Tmp1_1, Tmp2_1, A1, B1, C1, In1, true)
            @test isapprox(Out1[1, 1, 1], T(1.5) + exact1; rtol = 8 * eps(T))

            # Extreme scales (3e±8) and hostile scalar values
            nx, ny, nz = 3, 4, 2
            A = T.(randn(rng, nx, nx))
            B = T.(randn(rng, ny, ny))
            C = T.(randn(rng, nz, nz))
            In_base = T.(randn(rng, nx, ny, nz))
            Tmp1 = zeros(T, nx, ny, nz)
            Tmp2 = zeros(T, nx, ny, nz)
            Out = zeros(T, nx, ny, nz)
            for s in (T(3e8), T(3e-8), eps(T), floatmin(T), zero(T), -zero(T))
                In_s = s .* In_base
                M._apply_kronecker_3d!(Out, Tmp1, Tmp2, A, B, C, In_s, false)
                @test eltype(Out) === T
                if iszero(s)
                    @test all(iszero, Out)
                else
                    ref_s = kronecker_3d_oracle(A, B, C, In_s)
                    scale_s = norm(A) * norm(B) * norm(C) * norm(In_s)
                    tol_s = 8 * max(nx, ny, nz) * eps(T) * max(scale_s, floatmin(T))
                    @test maximum(abs, BigFloat.(Out) .- ref_s) <= tol_s
                end
            end

            # NaN and Inf propagation through all three contraction modes
            Ap = T[2 1; 1 3]
            Bp = T[5 1; 1 7]
            Cp = T[11 1; 1 13]
            Tmp1_2 = zeros(T, 2, 2, 2)
            Tmp2_2 = zeros(T, 2, 2, 2)
            Out_2 = zeros(T, 2, 2, 2)

            In_nan = ones(T, 2, 2, 2)
            In_nan[1, 1, 1] = T(NaN)
            M._apply_kronecker_3d!(Out_2, Tmp1_2, Tmp2_2, Ap, Bp, Cp, In_nan, false)
            @test all(isnan, Out_2)

            In_inf = ones(T, 2, 2, 2)
            In_inf[1, 1, 1] = T(Inf)
            M._apply_kronecker_3d!(Out_2, Tmp1_2, Tmp2_2, Ap, Bp, Cp, In_inf, false)
            @test all(x -> isinf(x) && x > zero(T), Out_2)

            In_ninf = -ones(T, 2, 2, 2)
            In_ninf[2, 2, 2] = -T(Inf)
            M._apply_kronecker_3d!(Out_2, Tmp1_2, Tmp2_2, Ap, Bp, Cp, In_ninf, false)
            @test all(x -> isinf(x) && x < zero(T), Out_2)

            # Minimum-of-5 warm allocations through min_allocated
            # (skipped where a run forces --check-bounds=yes)
            if Base.JLOptions().check_bounds != 1
                A8 = T.(randn(rng, 8, 8))
                B8 = T.(randn(rng, 8, 8))
                C8 = T.(randn(rng, 8, 8))
                In8 = T.(randn(rng, 8, 8, 8))
                Out8 = zeros(T, 8, 8, 8)
                T1_8 = zeros(T, 8, 8, 8)
                T2_8 = zeros(T, 8, 8, 8)
                @test min_allocated(collect, In8) > 0
                @test min_allocated(
                    M._apply_kronecker_3d!, Out8, T1_8, T2_8, A8, B8, C8, In8, false) <= 512
                @test min_allocated(
                    M._apply_kronecker_3d!, Out8, T1_8, T2_8, A8, B8, C8, In8, true) <= 512
            end
        end

        # Generic AbstractFloat element type fallback (BigFloat)
        rng_b = Xoshiro(99)
        Ab = BigFloat.(randn(rng_b, 2, 2))
        Bb = BigFloat.(randn(rng_b, 3, 3))
        Cb = BigFloat.(randn(rng_b, 2, 2))
        Inb = BigFloat.(randn(rng_b, 2, 3, 2))
        Outb = zeros(BigFloat, 2, 3, 2)
        T1b = zeros(BigFloat, 2, 3, 2)
        T2b = zeros(BigFloat, 2, 3, 2)
        M._apply_kronecker_3d!(Outb, T1b, T2b, Ab, Bb, Cb, Inb, false)
        @test eltype(Outb) === BigFloat
        @test maximum(abs, Outb .- kronecker_3d_oracle(Ab, Bb, Cb, Inb)) <=
              64 * eps(BigFloat)

        # Mismatched buffer shapes with equal total length are refused before any write
        A_g = ones(Float64, 2, 2)
        B_g = ones(Float64, 3, 3)
        C_g = ones(Float64, 4, 4)
        In_g = ones(Float64, 2, 3, 4)
        Out_ok = fill(7.0, 2, 3, 4)
        T1_ok = zeros(Float64, 2, 3, 4)
        T2_ok = zeros(Float64, 2, 3, 4)
        Out_bad = fill(9.0, 4, 3, 2)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: Out has size \(4, 3, 2\), expected \(2, 3, 4\)$" M._apply_kronecker_3d!(
            Out_bad, T1_ok, T2_ok, A_g, B_g, C_g, In_g, false)
        @test all(==(9.0), Out_bad)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: Tmp1 has size \(4, 3, 2\), expected \(2, 3, 4\)$" M._apply_kronecker_3d!(
            Out_ok, zeros(Float64, 4, 3, 2), T2_ok, A_g, B_g, C_g, In_g, false)
        @test all(==(7.0), Out_ok)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: Tmp2 has size \(4, 3, 2\), expected \(2, 3, 4\)$" M._apply_kronecker_3d!(
            Out_ok, T1_ok, zeros(Float64, 4, 3, 2), A_g, B_g, C_g, In_g, false)
        @test all(==(7.0), Out_ok)

        # Mismatched factor sizes are refused before any buffer is written
        T1_s = fill(5.0, 2, 3, 4)
        T2_s = fill(6.0, 2, 3, 4)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: A has size \(3, 3\), expected \(2, 2\)$" M._apply_kronecker_3d!(
            Out_ok, T1_s, T2_s, B_g, B_g, C_g, In_g, false)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: B has size \(2, 2\), expected \(3, 3\)$" M._apply_kronecker_3d!(
            Out_ok, T1_s, T2_s, A_g, A_g, C_g, In_g, false)
        @test_throws r"^DimensionMismatch: _apply_kronecker_3d!: C has size \(3, 3\), expected \(4, 4\)$" M._apply_kronecker_3d!(
            Out_ok, T1_s, T2_s, A_g, B_g, B_g, In_g, true)
        @test all(==(7.0), Out_ok)
        @test all(==(5.0), T1_s)
        @test all(==(6.0), T2_s)
    end

    @testset "Gated Gauss residual in 3D3V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping_3d(;
            T, timespan = (zero(T), T(0.3)), timestep = T(0.1))
        ans = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (5, 5, 5),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 32, seeding = :halton)
        xbasis, ybasis, zbasis = ans.xbasis, ans.ybasis, ans.zbasis
        Mx, Kx, b1_x, lam_x, Ux = M._periodic_1d_poisson_eigen(ans.xquadrature)
        My, Ky, b1_y, lam_y, Uy = M._periodic_1d_poisson_eigen(ans.yquadrature)
        Mz, Kz, b1_z, lam_z, Uz = M._periodic_1d_poisson_eigen(ans.zquadrature)
        for lam in (lam_x, lam_y, lam_z)
            lam[argmin(lam)] = zero(T)
        end
        UxT, UyT, UzT = Matrix{T}(transpose(Ux)), Matrix{T}(transpose(Uy)),
        Matrix{T}(transpose(Uz))
        nx, ny, nz = nbasis(xbasis), nbasis(ybasis), nbasis(zbasis)
        b1_3d = [b1_x[i] * b1_y[j] * b1_z[k] for i in 1:nx, j in 1:ny, k in 1:nz]
        inv_lam = [lam_x[i] + lam_y[j] + lam_z[k] > zero(T) ?
                   inv(lam_x[i] + lam_y[j] + lam_z[k]) : zero(T)
                   for i in 1:nx, j in 1:ny, k in 1:nz]
        X, Y, Z, _, _, _, w = M._seed_low_3d_particles(prob, ans)

        function indep_gauss_3d(Phi_arr, X_v, Y_v, Z_v, w_v,
                xb_loc = xbasis, yb_loc = ybasis, zb_loc = zbasis,
                Mx_l = Mx, Kx_l = Kx, My_l = My, Ky_l = Ky, Mz_l = Mz, Kz_l = Kz,
                b1_l = b1_3d)
            nx_l, ny_l, nz_l = size(Phi_arr)
            R_arr = zeros(T, nx_l, ny_l, nz_l)
            bx = zeros(T, degree(xb_loc) + 1)
            by = zeros(T, degree(yb_loc) + 1)
            bz = zeros(T, degree(zb_loc) + 1)
            for p in eachindex(X_v, Y_v, Z_v, w_v)
                jx0 = evaluate_all!(bx, xb_loc, X_v[p])
                jy0 = evaluate_all!(by, yb_loc, Y_v[p])
                jz0 = evaluate_all!(bz, zb_loc, Z_v[p])
                wp = w_v[p]
                for kz in 0:degree(zb_loc)
                    iz = basis_index(zb_loc, jz0 + kz)
                    wvz = wp * bz[kz + 1]
                    for ky in 0:degree(yb_loc)
                        iy = basis_index(yb_loc, jy0 + ky)
                        wvyz = wvz * by[ky + 1]
                        for kx in 0:degree(xb_loc)
                            ix = basis_index(xb_loc, jx0 + kx)
                            R_arr[ix, iy, iz] += wvyz * bx[kx + 1]
                        end
                    end
                end
            end
            G_arr = b1_l .- R_arr
            Tmp1_l = zeros(T, nx_l, ny_l, nz_l)
            Tmp2_l = zeros(T, nx_l, ny_l, nz_l)
            Hat_l = zeros(T, nx_l, ny_l, nz_l)
            M._apply_kronecker_3d!(Hat_l, Tmp1_l, Tmp2_l, Kx_l, My_l, Mz_l, Phi_arr, false)
            M._apply_kronecker_3d!(Hat_l, Tmp1_l, Tmp2_l, Mx_l, Ky_l, Mz_l, Phi_arr, true)
            M._apply_kronecker_3d!(Hat_l, Tmp1_l, Tmp2_l, Mx_l, My_l, Kz_l, Phi_arr, true)
            return maximum(abs, Hat_l .- G_arr), maximum(abs, G_arr)
        end

        Phi_t = zeros(T, nx, ny, nz)
        Phi_f = zeros(T, nx, ny, nz)
        R_b = zeros(T, nx, ny, nz)
        G_b = zeros(T, nx, ny, nz)
        Tmp1_b = zeros(T, nx, ny, nz)
        Tmp2_b = zeros(T, nx, ny, nz)
        Hat_b = zeros(T, nx, ny, nz)
        bx_v = zeros(T, degree(xbasis) + 1)
        by_v = zeros(T, degree(ybasis) + 1)
        bz_v = zeros(T, degree(zbasis) + 1)

        ep_t, g_t = M._low3d_deposit_and_poisson!(
            Phi_t, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam, X, Y, Z, w;
            compute_residual = true)
        ep_f, g_f = M._low3d_deposit_and_poisson!(
            Phi_f, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam, X, Y, Z, w;
            compute_residual = false)
        g_ind, g_scale = indep_gauss_3d(Phi_t, X, Y, Z, w)

        @test ep_t isa T && g_t isa T
        @test ep_f isa T && g_f isa T
        @test ep_t > zero(T)
        @test isapprox(ep_f, ep_t; rtol = 8 * eps(T))
        @test g_f == zero(T)
        @test isapprox(Phi_f, Phi_t; rtol = 8 * eps(T), atol = 8 * eps(T))
        @test abs(g_t - g_ind) <= 8 * eps(T) * max(g_scale, one(T))

        # Perturbed inverse eigenvalues produce an O(1) residual caught only when computed
        inv_lam_bad = T(0.9) .* inv_lam
        ep_bt, g_bt = M._low3d_deposit_and_poisson!(
            Phi_t, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam_bad, X, Y, Z, w;
            compute_residual = true)
        ep_bf, g_bf = M._low3d_deposit_and_poisson!(
            Phi_f, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam_bad, X, Y, Z, w;
            compute_residual = false)
        g_bind, _ = indep_gauss_3d(Phi_t, X, Y, Z, w)
        @test g_bind > T(1e-3)
        @test isapprox(g_bt, g_bind; rtol = 8 * eps(T))
        @test g_bf == zero(T)
        @test isapprox(ep_bf, ep_bt; rtol = 8 * eps(T))

        # Edge inputs with compute_residual = false: empty, 1-particle scales, -0, NaN
        ep_e, g_e = M._low3d_deposit_and_poisson!(
            Phi_f, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam,
            T[], T[], T[], T[]; compute_residual = false)
        @test ep_e isa T && isfinite(ep_e) && g_e === zero(T) && all(isfinite, Phi_f)
        for s in (T(3e8), T(3e-8), -zero(T))
            ep_s, g_s = M._low3d_deposit_and_poisson!(
                Phi_f, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
                xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
                Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam,
                T[one(T)], T[one(T)], T[one(T)], T[s]; compute_residual = false)
            @test ep_s isa T && isfinite(ep_s) && g_s === zero(T) && all(isfinite, Phi_f)
        end
        ep_n, g_n = M._low3d_deposit_and_poisson!(
            Phi_f, R_b, G_b, Tmp1_b, Tmp2_b, Hat_b, bx_v, by_v, bz_v,
            xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
            Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam,
            T[one(T)], T[one(T)], T[one(T)], T[T(NaN)]; compute_residual = false)
        @test isnan(ep_n) && g_n === zero(T) && all(isnan, Phi_f)

        # Midpoint-uniform / post-step-nonuniform fixture with perturbed inv_lam:
        # g_mid is at rounding level while g_post is O(1), isolating the post-step residual.
        L_m = T(2) * T(π)
        h_m = T(π) / T(2)
        f0_m(x, y, z, vx, vy, vz, p) = one(T) +
                                       T(0.5) * sin(x + T(0.5) * p.h * vx) *
                                       sign(vx)
        xs_m = ((zero(T), L_m), (zero(T), L_m), (zero(T), L_m))
        vs_m = ((-T(2), T(2)), (-one(T), one(T)), (-one(T), one(T)))
        prob_m = LowVlasov3DProblem(; initial_distribution = f0_m, params = (h = h_m,),
            timespan = (zero(T), h_m), timestep = h_m, xspan = xs_m, vspan = vs_m)
        ans_m = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4),
            xspan = xs_m, vspan = vs_m, nparticles = (4, 4, 4, 2, 1, 1), seeding = :tensor)
        Xm, Ym, Zm, Vxm, Vym, Vzm, wm = M._seed_low_3d_particles(prob_m, ans_m)
        Mx_m, Kx_m, b1x_m, lamx_m, Ux_m = M._periodic_1d_poisson_eigen(ans_m.xquadrature)
        My_m, Ky_m, b1y_m, lamy_m, Uy_m = M._periodic_1d_poisson_eigen(ans_m.yquadrature)
        Mz_m, Kz_m, b1z_m, lamz_m, Uz_m = M._periodic_1d_poisson_eigen(ans_m.zquadrature)
        for lam in (lamx_m, lamy_m, lamz_m)
            lam[argmin(lam)] = zero(T)
        end
        b1_m = [b1x_m[i] * b1y_m[j] * b1z_m[k] for i in 1:4, j in 1:4, k in 1:4]
        inv_lam_m = [lamx_m[i] + lamy_m[j] + lamz_m[k] > zero(T) ?
                     T(0.9) * inv(lamx_m[i] + lamy_m[j] + lamz_m[k]) : zero(T)
                     for i in 1:4, j in 1:4, k in 1:4]
        Phi_m, R_m, G_m, T1_m, T2_m, Hat_m = [zeros(T, 4, 4, 4) for _ in 1:6]
        bx_m, dbx_m, by_m, dby_m, bz_m, dbz_m = [zeros(T, 3) for _ in 1:6]
        _, _, _, _, _, step_g_m, _, conv_m = M._low3d_step_midpoint!(
            Xm, Ym, Zm, Vxm, Vym, Vzm, similar(Xm), similar(Ym), similar(Zm),
            similar(Xm), similar(Ym), similar(Zm),
            Phi_m, R_m, G_m, T1_m, T2_m, Hat_m,
            bx_m, dbx_m, by_m, dby_m, bz_m, dbz_m,
            ans_m.xbasis, ans_m.ybasis, ans_m.zbasis,
            Mx_m, Kx_m, My_m, Ky_m, Mz_m, Kz_m,
            Ux_m, Uy_m, Uz_m,
            Matrix{T}(transpose(Ux_m)), Matrix{T}(transpose(Uy_m)),
            Matrix{T}(transpose(Uz_m)),
            lamx_m, lamy_m, lamz_m, b1_m, inv_lam_m, wm,
            zero(T), L_m, zero(T), L_m, zero(T), L_m, h_m, T(100) * eps(T), 20)
        g_post_m, _ = indep_gauss_3d(Phi_m, Xm, Ym, Zm, wm,
            ans_m.xbasis, ans_m.ybasis, ans_m.zbasis,
            Mx_m, Kx_m, My_m, Ky_m, Mz_m, Kz_m, b1_m)
        @test conv_m
        @test g_post_m > T(1e-2)
        @test isapprox(step_g_m, g_post_m; rtol = 8 * eps(T))

        # Perturbed-Poisson 2-particle bunching fixtures isolating all other 3D step diagnostic calls
        L_b = T(2) * T(π)
        h_b = T(0.2)
        v_b = T(12)
        xc_b = T(π)
        ans_b = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (5, 5, 5),
            xspan = ((zero(T), L_b), (zero(T), L_b), (zero(T), L_b)),
            vspan = ((-T(20), T(20)), (-T(20), T(20)), (-T(20), T(20))),
            nparticles = 8, seeding = :halton)
        xb_b, yb_b, zb_b = ans_b.xbasis, ans_b.ybasis, ans_b.zbasis
        Mx_b, Kx_b, b1x_b, lamx_b, Ux_b = M._periodic_1d_poisson_eigen(ans_b.xquadrature)
        My_b, Ky_b, b1y_b, lamy_b, Uy_b = M._periodic_1d_poisson_eigen(ans_b.yquadrature)
        Mz_b, Kz_b, b1z_b, lamz_b, Uz_b = M._periodic_1d_poisson_eigen(ans_b.zquadrature)
        for lam in (lamx_b, lamy_b, lamz_b)
            lam[argmin(lam)] = zero(T)
        end
        UxT_b = Matrix{T}(transpose(Ux_b))
        UyT_b = Matrix{T}(transpose(Uy_b))
        UzT_b = Matrix{T}(transpose(Uz_b))
        nx_b, ny_b, nz_b = nbasis(xb_b), nbasis(yb_b), nbasis(zb_b)
        b1_b = [b1x_b[i] * b1y_b[j] * b1z_b[k] for i in 1:nx_b, j in 1:ny_b, k in 1:nz_b]
        inv_lam_b = [lamx_b[i] + lamy_b[j] + lamz_b[k] > zero(T) ?
                     T(0.9) * inv(lamx_b[i] + lamy_b[j] + lamz_b[k]) : zero(T)
                     for i in 1:nx_b, j in 1:ny_b, k in 1:nz_b]
        w_b = T[L_b ^ 3 / T(2), L_b ^ 3 / T(2)]
        breaks_xb = collect(T, range(zero(T), L_b; length = nx_b + 1))
        breaks_yb = collect(T, range(zero(T), L_b; length = ny_b + 1))
        breaks_zb = collect(T, range(zero(T), L_b; length = nz_b + 1))
        s3 = sqrt(T(3))
        c1_b = T(0.5) - s3 / T(6)
        c2_b = T(0.5) + s3 / T(6)
        # Two-point Gauss–Legendre rule on [-1, 1], the reference rule of the production stepper
        gl_xi_b = T[-one(T) / s3, one(T) / s3]
        gl_w_b = T[one(T), one(T)]

        # Midpoint stage (Xb, Yb, Zb)
        let
            tstar = T(0.5) * h_b
            Xm_s = T[mod(xc_b - v_b * tstar, L_b), mod(xc_b + v_b * tstar, L_b)]
            Ym_s, Zm_s = T[xc_b, xc_b], T[xc_b, xc_b]
            Vxm_s = T[v_b, -v_b]
            Vym_s, Vzm_s = T[zero(T), zero(T)], T[zero(T), zero(T)]
            Xbm, Ybm, Zbm, Fxm, Fym, Fzm = [similar(Xm_s) for _ in 1:6]
            Phi_s, R_s, G_s, T1_s, T2_s, Hat_s = [zeros(T, nx_b, ny_b, nz_b) for _ in 1:6]
            bx_s, dbx_s, by_s, dby_s, bz_s, dbz_s = [zeros(T, 3) for _ in 1:6]
            _, _, _, _, _, sg_s, _, cv_s = M._low3d_step_midpoint!(
                Xm_s, Ym_s, Zm_s, Vxm_s, Vym_s, Vzm_s, Xbm, Ybm, Zbm, Fxm, Fym, Fzm,
                Phi_s, R_s, G_s, T1_s, T2_s, Hat_s, bx_s, dbx_s, by_s, dby_s, bz_s, dbz_s,
                xb_b, yb_b, zb_b, Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b,
                Ux_b, Uy_b, Uz_b, UxT_b, UyT_b, UzT_b, lamx_b, lamy_b, lamz_b, b1_b,
                inv_lam_b, w_b, zero(T), L_b, zero(T), L_b, zero(T), L_b, h_b,
                T(100) * eps(T), 40)
            Phi_mid = zeros(T, nx_b, ny_b, nz_b)
            M._low3d_deposit_and_poisson!(
                Phi_mid, R_s, G_s, T1_s, T2_s, Hat_s, bx_s, by_s, bz_s,
                xb_b, yb_b, zb_b, Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b,
                Ux_b, Uy_b, Uz_b, UxT_b, UyT_b, UzT_b, lamx_b, lamy_b, lamz_b, b1_b,
                inv_lam_b, Xbm, Ybm, Zbm, w_b; compute_residual = false)
            g_mid, _ = indep_gauss_3d(Phi_mid, Xbm, Ybm, Zbm, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            g_post, _ = indep_gauss_3d(Phi_s, Xm_s, Ym_s, Zm_s, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            @test cv_s && g_mid > T(1e-2) && g_mid > T(1.5) * g_post
            @test isapprox(sg_s, g_mid; rtol = 8 * eps(T))
        end

        # Energy-conserving post-convergence (X1, Y1, Z1)
        let
            Xe = T[mod(xc_b - v_b * h_b, L_b), mod(xc_b + v_b * h_b, L_b)]
            Ye, Ze = T[xc_b, xc_b], T[xc_b, xc_b]
            Vxe = T[v_b, -v_b]
            Vye, Vze = T[zero(T), zero(T)], T[zero(T), zero(T)]
            X1e, Y1e, Z1e, Fxe, Fye, Fze = [similar(Xe) for _ in 1:6]
            Phi0_e, Phi1_e, Phi_avg_e, R_e, G_e, T1_e, T2_e, Hat_e = [zeros(
                                                                          T, nx_b, ny_b, nz_b)
                                                                      for _ in 1:8]
            bx_e, dbx_e, by_e, dby_e, bz_e, dbz_e = [zeros(T, 3) for _ in 1:6]
            M._low3d_deposit_and_poisson!(
                Phi0_e, R_e, G_e, T1_e, T2_e, Hat_e, bx_e, by_e, bz_e,
                xb_b, yb_b, zb_b, Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b,
                Ux_b, Uy_b, Uz_b, UxT_b, UyT_b, UzT_b, lamx_b, lamy_b, lamz_b, b1_b,
                inv_lam_b, Xe, Ye, Ze, w_b; compute_residual = false)
            _, _, _, _, _, sg_e, _, cv_e = M._low3d_step_energy_conserving!(
                Xe, Ye, Ze, Vxe, Vye, Vze, X1e, Y1e, Z1e, Fxe, Fye, Fze,
                Phi0_e, Phi1_e, Phi_avg_e, R_e, G_e, T1_e, T2_e, Hat_e,
                bx_e, dbx_e, by_e, dby_e, bz_e, dbz_e, xb_b, yb_b, zb_b,
                breaks_xb, breaks_yb, breaks_zb, gl_xi_b, gl_w_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b,
                Ux_b, Uy_b, Uz_b, UxT_b, UyT_b, UzT_b, lamx_b, lamy_b, lamz_b, b1_b,
                inv_lam_b, w_b, zero(T), L_b, L_b, zero(T), L_b, L_b, zero(T), L_b, L_b,
                h_b, T(100) * eps(T), 40)
            g_ec, _ = indep_gauss_3d(Phi0_e, Xe, Ye, Ze, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            @test cv_e && g_ec > T(1e-2)
            @test isapprox(sg_e, g_ec; rtol = 8 * eps(T))
        end

        # Gauss-4 stage 1 (X1, Y1, Z1), stage 2 (X2, Y2, Z2), and post-step (X, Y, Z)
        for (tag, tstar) in ((:g1, c1_b * h_b), (:g2, c2_b * h_b), (:post, h_b))
            Xg = T[mod(xc_b - v_b * tstar, L_b), mod(xc_b + v_b * tstar, L_b)]
            Yg, Zg = T[xc_b, xc_b], T[xc_b, xc_b]
            Vxg = T[v_b, -v_b]
            Vyg, Vzg = T[zero(T), zero(T)], T[zero(T), zero(T)]
            X1g, Y1g, Z1g, X2g, Y2g, Z2g, Fx1g, Fy1g, Fz1g, Fx2g, Fy2g, Fz2g = [similar(Xg)
                                                                                for _ in 1:12]
            Phi_g, Phi1_g, Phi2_g, R_g, G_g, T1_g, T2_g, Hat_g = [zeros(T, nx_b, ny_b, nz_b)
                                                                  for _ in 1:8]
            bx_g, dbx_g, by_g, dby_g, bz_g, dbz_g = [zeros(T, 3) for _ in 1:6]
            _, _, _, _, _, sg_g, _, cv_g = M._low3d_step_gauss4!(
                Xg, Yg, Zg, Vxg, Vyg, Vzg,
                X1g, Y1g, Z1g, X2g, Y2g, Z2g, Fx1g, Fy1g, Fz1g, Fx2g, Fy2g, Fz2g,
                Phi_g, Phi1_g, Phi2_g, R_g, G_g, T1_g, T2_g, Hat_g,
                bx_g, dbx_g, by_g, dby_g, bz_g, dbz_g, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b,
                Ux_b, Uy_b, Uz_b, UxT_b, UyT_b, UzT_b, lamx_b, lamy_b, lamz_b, b1_b,
                inv_lam_b, w_b, zero(T), L_b, zero(T), L_b, zero(T), L_b, h_b,
                T(100) * eps(T), 40)
            g1_v, _ = indep_gauss_3d(Phi1_g, X1g, Y1g, Z1g, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            g2_v, _ = indep_gauss_3d(Phi2_g, X2g, Y2g, Z2g, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            gp_v, _ = indep_gauss_3d(Phi_g, Xg, Yg, Zg, w_b, xb_b, yb_b, zb_b,
                Mx_b, Kx_b, My_b, Ky_b, Mz_b, Kz_b, b1_b)
            @test cv_g
            if tag === :g1
                @test g1_v > T(1e-2) && g1_v > T(1.2) * max(g2_v, gp_v)
                @test isapprox(sg_g, g1_v; rtol = 8 * eps(T))
            elseif tag === :g2
                @test g2_v > T(1e-2) && g2_v > T(1.2) * max(g1_v, gp_v)
                @test isapprox(sg_g, g2_v; rtol = 8 * eps(T))
            else
                @test gp_v > T(1e-2) && gp_v > T(1.2) * max(g1_v, g2_v)
                @test isapprox(sg_g, gp_v; rtol = 8 * eps(T))
            end
        end

        # End-to-end integrate across all three schemes
        po_spec = M._build_low3d_poisson(ans)
        Phi_spec_0 = zeros(T, nx, ny, nz)
        _, g_t_spec = M._low3d_deposit_and_poisson!(
            Phi_spec_0, R_b, bx_v, by_v, bz_v, xbasis, ybasis, zbasis, po_spec,
            X, Y, Z, w; compute_residual = true)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            res = integrate(prob, SpaceTimeGalerkin(ans, LowVariationalCoupling(;
                scheme = sc)))
            @test eltype(res.gauss_residual) === T
            @test eltype(res.electric_energy) === T
            @test res.converged
            @test all(isfinite, res.gauss_residual)
            @test all(>(zero(T)), res.gauss_residual)
            @test isapprox(res.gauss_residual[1], g_t_spec; rtol = 8 * eps(T))
            g_post, scale_post = indep_gauss_3d(
                res.phi_coeffs, res.positions_x, res.positions_y, res.positions_z,
                res.weights)
            tol_g = 32 * eps(T) * max(scale_post, one(T))
            if sc === :energy_conserving
                @test abs(res.gauss_residual[end] - g_post) <= tol_g
            else
                @test res.gauss_residual[end] >= g_post - tol_g
            end
        end
    end

    @testset "SpectralOperator 3D Poisson vs dense, allocations, and mixed-mesh fallback" begin
        @testset "Spectral vs dense, $T, n=$nc, d=$deg" for T in (Float32, Float64),
            (nc, deg) in (((4, 5, 6), (3, 2, 5)), ((7, 4, 5), (2, 2, 2)))

            prob = NonlinearVlasovPoisson.landau_damping_3d(;
                T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
            ans = LowFlowMap3DAnsatz(; degree = deg, ncells = nc,
                xspan = xspan(prob), vspan = vspan(prob),
                nparticles = 32, seeding = :halton)
            po_s = M._build_low3d_poisson(ans)
            @test po_s isa M._Low3DSpectralPoisson{T}
            @test po_s.op_inv isa SpectralOperator{T, 3}
            @test po_s.op_fwd isa SpectralOperator{T, 3}

            xbasis, ybasis, zbasis = ans.xbasis, ans.ybasis, ans.zbasis
            Mx, Kx, b1_x, lam_x, Ux = M._periodic_1d_poisson_eigen(ans.xquadrature)
            My, Ky, b1_y, lam_y, Uy = M._periodic_1d_poisson_eigen(ans.yquadrature)
            Mz, Kz, b1_z, lam_z, Uz = M._periodic_1d_poisson_eigen(ans.zquadrature)
            for lam in (lam_x, lam_y, lam_z)
                lam[argmin(lam)] = zero(T)
            end
            UxT, UyT, UzT = Matrix{T}(transpose(Ux)), Matrix{T}(transpose(Uy)),
            Matrix{T}(transpose(Uz))
            nx, ny, nz = nbasis(xbasis), nbasis(ybasis), nbasis(zbasis)
            b1_3d = [b1_x[i] * b1_y[j] * b1_z[k] for i in 1:nx, j in 1:ny, k in 1:nz]
            inv_lam = [lam_x[i] + lam_y[j] + lam_z[k] > zero(T) ?
                       inv(lam_x[i] + lam_y[j] + lam_z[k]) : zero(T)
                       for i in 1:nx, j in 1:ny, k in 1:nz]
            X, Y, Z, _, _, _, w = M._seed_low_3d_particles(prob, ans)

            Phi_d, Phi_s = zeros(T, nx, ny, nz), zeros(T, nx, ny, nz)
            R_b, G_b, T1_b, T2_b, Hat_b = [zeros(T, nx, ny, nz) for _ in 1:5]
            bx_v = zeros(T, degree(xbasis) + 1)
            by_v = zeros(T, degree(ybasis) + 1)
            bz_v = zeros(T, degree(zbasis) + 1)
            ep_d, g_d = M._low3d_deposit_and_poisson!(
                Phi_d, R_b, G_b, T1_b, T2_b, Hat_b, bx_v, by_v, bz_v,
                xbasis, ybasis, zbasis, Mx, Kx, My, Ky, Mz, Kz,
                Ux, Uy, Uz, UxT, UyT, UzT, lam_x, lam_y, lam_z, b1_3d, inv_lam,
                X, Y, Z, w; compute_residual = true)
            ep_s, g_s = M._low3d_deposit_and_poisson!(
                Phi_s, R_b, bx_v, by_v, bz_v, xbasis, ybasis, zbasis, po_s,
                X, Y, Z, w; compute_residual = true)

            @test eltype(Phi_s) === T && ep_s isa T && g_s isa T
            @test all(isfinite, Phi_s) && isfinite(ep_s) && isfinite(g_s)
            @test norm(Phi_s .- Phi_d) <= 32 * eps(T) * max(norm(Phi_d), one(T))
            @test abs(ep_s - ep_d) <= 32 * eps(T) * max(abs(ep_d), one(T))
            g_scale = maximum(abs, po_s.G)
            @test g_s <= 32 * eps(T) * max(g_scale, one(T))
            @test abs(g_s - g_d) <= 32 * eps(T) * max(g_scale, one(T))

            # compute_residual = false skips residual (returns 0) and matches Phi_s
            Phi_sf = zeros(T, nx, ny, nz)
            ep_sf, g_sf = M._low3d_deposit_and_poisson!(
                Phi_sf, R_b, bx_v, by_v, bz_v, xbasis, ybasis, zbasis, po_s,
                X, Y, Z, w; compute_residual = false)
            @test ep_sf isa T && isapprox(ep_sf, ep_s; rtol = 32 * eps(T))
            @test g_sf === zero(T)
            @test isapprox(Phi_sf, Phi_s; rtol = 8 * eps(T), atol = 8 * eps(T))

            # Empty particles on spectral 3D Poisson and stepper
            Phi_e = zeros(T, nx, ny, nz)
            ep_e, g_e = M._low3d_deposit_and_poisson!(
                Phi_e, R_b, bx_v, by_v, bz_v, xbasis, ybasis, zbasis, po_s,
                T[], T[], T[], T[]; compute_residual = true)
            b1_max = max(maximum(abs, po_s.b1_3d), one(T))
            @test ep_e isa T && isfinite(ep_e) && abs(ep_e) <= 32 * eps(T) * b1_max^2
            @test g_e isa T && isfinite(g_e)
            @test all(isfinite, Phi_e) &&
                  maximum(abs, Phi_e) <= 32 * eps(T) * b1_max * max(norm(Phi_d), one(T))
            dbx_v = zeros(T, degree(xbasis) + 1)
            dby_v = zeros(T, degree(ybasis) + 1)
            dbz_v = zeros(T, degree(zbasis) + 1)
            (xa_3, xb_3), (ya_3, yb_3), (za_3, zb_3) = xspan(prob)
            ep_st, ek_st, px_st, py_st, pz_st, g_st, it_st, cv_st = M._low3d_step_midpoint!(
                T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], Phi_e, R_b,
                bx_v, dbx_v, by_v, dby_v, bz_v, dbz_v, xbasis, ybasis, zbasis, po_s, T[],
                xa_3, xb_3 - xa_3, ya_3, yb_3 - ya_3, za_3, zb_3 - za_3,
                T(0.1), T(100) * eps(T), 20)
            @test ep_st isa T && isfinite(ep_st) && ek_st === zero(T) &&
                  px_st === zero(T) && py_st === zero(T) && pz_st === zero(T) &&
                  isfinite(g_st) && it_st == 1 && cv_st

            # Warm 0-byte mul! behind concrete barrier
            # (skipped where a run forces --check-bounds=yes)
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(collect, po_s.G) > 0
                @test min_allocated(mul!, Phi_s, po_s.op_inv, po_s.G) == 0
                @test min_allocated(mul!, po_s.Hat, po_s.op_fwd, Phi_s) == 0
            end
        end

        # Mixed UniformMesh / GeneralMesh axes fall back to dense
        for T in (Float32, Float64)
            L = T(4) * T(π)
            u = range(zero(T), one(T); length = 5)
            br = [L * (t + T(0.04) * sin(T(2) * T(π) * t)) for t in u]
            br[1] = zero(T)
            br[end] = L
            gm = GeneralMesh(br)
            um = UniformMesh(4, zero(T) .. L)
            prob_m = NonlinearVlasovPoisson.landau_damping_3d(;
                T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
            for (xm, ym, zm) in ((gm, um, um), (um, gm, um), (um, um, gm))
                ans_m = LowFlowMap3DAnsatz(; degree = (2, 2, 2), xmesh = xm, ymesh = ym,
                    zmesh = zm, vspan = vspan(prob_m), nparticles = 16, seeding = :halton)
                @test M._build_low3d_poisson(ans_m) isa M._Low3DDensePoisson{T}
                rm = @inferred integrate(prob_m, SpaceTimeGalerkin(ans_m))
                @test eltype(rm.electric_energy) === T && rm.converged
            end
        end
    end

    @testset "Anderson acceleration in 3D3V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping_3d(;
            T, k = (T(0.5), T(0.5), T(0.5)), alpha = (T(0.3), T(0.2), T(0.2)),
            vmax = T(4.5), timespan = (zero(T), T(1.0)), timestep = T(0.5))
        ans = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (5, 5, 5),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 64, seeding = :halton)
        tol_cmp = T === Float64 ? 1e-10 : 5.0f-4
        for sc in (:midpoint, :energy_conserving, :gauss4)
            c_p = LowVariationalCoupling(; scheme = sc, max_iterations = 80, anderson = 0)
            c_a = LowVariationalCoupling(; scheme = sc, max_iterations = 80, anderson = 4)
            res_p = @inferred integrate(prob, SpaceTimeGalerkin(ans, c_p))
            res_a = @inferred integrate(prob, SpaceTimeGalerkin(ans, c_a))
            @test eltype(res_a.electric_energy) === T
            @test eltype(res_a.phi_coeffs) === T
            @test res_p.converged && res_a.converged
            @test res_a.max_iterations < res_p.max_iterations
            @test isapprox(res_a.electric_energy, res_p.electric_energy; rtol = tol_cmp)
            @test isapprox(res_a.positions_x, res_p.positions_x;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.positions_y, res_p.positions_y;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.positions_z, res_p.positions_z;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.velocities_x, res_p.velocities_x;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.velocities_y, res_p.velocities_y;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.velocities_z, res_p.velocities_z;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.phi_coeffs, res_p.phi_coeffs;
                rtol = tol_cmp, atol = tol_cmp)
            if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
                rep = JET.report_opt(M._integrate_low_3d,
                    (typeof(prob), typeof(ans), typeof(c_a)); target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end

        # Shifted domain far from origin under Anderson
        s = T === Float64 ? 1000.0 : 200.0f0
        L = T(4) * T(π)
        xs = ((s, s + L), (s, s + L), (s, s + L))
        vs = ((-T(5), T(5)), (-T(5), T(5)), (-T(5), T(5)))
        f0_sh(x, y, z, vx, vy, vz, p) = (1 + p.α * cos(p.k * (x - p.s)) +
                                         p.α * cos(p.k * (y - p.s)) +
                                         p.α * cos(p.k * (z - p.s))) *
                                        exp(-(vx^2 + vy^2 + vz^2) / 2)
        prob_sh = LowVlasov3DProblem(; initial_distribution = f0_sh,
            params = (s = s, k = T(0.5), α = T(0.2)),
            timespan = (zero(T), T(0.4)), timestep = T(0.2),
            xspan = xs, vspan = vs)
        ans_sh = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4),
            xspan = xs, vspan = vs, nparticles = 32, seeding = :halton)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            r_sh = integrate(prob_sh,
                SpaceTimeGalerkin(ans_sh, LowVariationalCoupling(; scheme = sc, anderson = 4)))
            @test r_sh.converged && all(isfinite, r_sh.electric_energy)
        end

        # Tight cap under Anderson returns converged == false
        res_cap = integrate(prob_sh,
            SpaceTimeGalerkin(ans_sh,
                LowVariationalCoupling(; tol = eps(T), max_iterations = 1, anderson = 4)))
        @test !res_cap.converged && res_cap.max_iterations == 1
    end

    @testset "diagnostics_every in 3D3V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping_3d(;
            T, timespan = (zero(T), T(0.5)), timestep = T(0.1))
        ans = LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 32, seeding = :halton)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            r1 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, diagnostics_every = 1)))
            r2 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, diagnostics_every = 2)))
            r_big = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, diagnostics_every = 100)))
            r0 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, diagnostics_every = 0)))

            @test r1.converged && r2.converged && r_big.converged && r0.converged
            @test length(r1.times) == 6
            @test length(r2.times) == 4
            @test length(r_big.times) == 2
            for field in (:times, :electric_energy, :kinetic_energy, :total_energy,
                :momentum_x, :momentum_y, :momentum_z, :gauss_residual)
                v0 = getproperty(r0, field)
                @test isempty(v0) && eltype(v0) === T
                @test getproperty(r2, field) == getproperty(r1, field)[[1, 3, 5, 6]]
                @test getproperty(r_big, field) == getproperty(r1, field)[[1, 6]]
            end
            for r in (r2, r_big, r0)
                @test r.max_iterations == r1.max_iterations
                for f in (:positions_x, :positions_y, :positions_z,
                    :velocities_x, :velocities_y, :velocities_z,
                    :weights, :phi_coeffs)
                    @test isapprox(getproperty(r, f), getproperty(r1, f);
                        rtol = 8 * eps(T), atol = 8 * eps(T))
                end
            end

            # Combined anderson >= 1 with diagnostics_every in (0, 2)
            ra1 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, anderson = 4,
                        diagnostics_every = 1)))
            ra2 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, anderson = 4,
                        diagnostics_every = 2)))
            ra0 = integrate(prob,
                SpaceTimeGalerkin(ans,
                    LowVariationalCoupling(; scheme = sc, anderson = 4,
                        diagnostics_every = 0)))
            @test ra1.converged && ra2.converged && ra0.converged
            @test length(ra2.times) == 4 && isempty(ra0.times) && eltype(ra0.times) === T
            for field in (:times, :electric_energy, :kinetic_energy, :total_energy,
                :momentum_x, :momentum_y, :momentum_z, :gauss_residual)
                @test isempty(getproperty(ra0, field)) &&
                      eltype(getproperty(ra0, field)) === T
                @test getproperty(ra2, field) == getproperty(ra1, field)[[1, 3, 5, 6]]
            end
            for r in (ra2, ra0)
                for f in (:positions_x, :positions_y, :positions_z,
                    :velocities_x, :velocities_y, :velocities_z, :phi_coeffs)
                    @test isapprox(getproperty(r, f), getproperty(ra1, f);
                        rtol = 8 * eps(T), atol = 8 * eps(T))
                end
            end
        end
    end
end
