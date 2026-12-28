using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: mul!, norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, SpectralOperator, UniformMesh, basis_index, degree,
                     evaluate_all!, nbasis, (..)
using Test

const M = MultisymplecticIntegrators

include("../helpers/allocations.jl")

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
        # Positional and parametric constructors enforce the same guards as the keyword form
        x2_ok = ((0.0, 1.0), (0.0, 1.0))
        v2_ok = ((-1.0, 1.0), (-1.0, 1.0))
        x2_f32 = ((0.0f0, 1.0f0), (0.0f0, 1.0f0))
        v2_f32 = ((-1.0f0, 1.0f0), (-1.0f0, 1.0f0))
        prob_pos = LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x2_ok, v2_ok, 0.5)
        @test prob_pos isa LowVlasov2DProblem{Float64}
        @test prob_pos.B0 === 0.5
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (Float16(0), Float16(1)), Float16(0.1),
            ((Float16(0), Float16(1)), (Float16(0), Float16(1))),
            ((Float16(-1), Float16(1)), (Float16(-1), Float16(1))), Float16(0))
        @test_throws r"^ArgumentError: timespan must increase" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (1.0, 0.0), 0.1, x2_ok, v2_ok, 0.0)
        @test_throws r"^ArgumentError: timespan must be finite" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, Inf), 0.1, x2_ok, v2_ok, 0.0)
        @test_throws r"^ArgumentError: timespan must be finite" LowVlasov2DProblem{
            Float32, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0f0, 1.0e40), 0.1f0, x2_f32, v2_f32, 0.0f0)
        @test_throws r"^ArgumentError: xspan must increase" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, ((1.0, 0.0), (0.0, 1.0)), v2_ok, 0.0)
        @test_throws r"^ArgumentError: xspan must be finite" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, ((0.0, 1.0), (-Inf, 1.0)), v2_ok, 0.0)
        @test_throws r"^ArgumentError: vspan must increase" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x2_ok, ((-1.0, 1.0), (0.0, 0.0)), 0.0)
        @test_throws r"^ArgumentError: vspan must be finite" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x2_ok, ((-1.0, 1.0), (-1.0, Inf)), 0.0)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), -0.1, x2_ok, v2_ok, 0.0)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), Inf, x2_ok, v2_ok, 0.0)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov2DProblem{
            Float64, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0, 1.0), NaN, x2_ok, v2_ok, 0.0)
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasov2DProblem{
            Float32, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0f0, 1.0f0), 1.0e40, x2_f32, v2_f32, 0.0f0)
        @test_throws r"^ArgumentError: external magnetic field B0 must be finite in Float64" LowVlasov2DProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x2_ok, v2_ok, Inf)
        @test_throws r"^ArgumentError: external magnetic field B0 must not be a Bool" LowVlasov2DProblem{
            Float64, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, x2_ok, v2_ok, true)
        @test_throws r"^ArgumentError: external magnetic field B0 must be finite in Float32" LowVlasov2DProblem{
            Float32, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0f0, 1.0f0), 0.1f0, x2_f32, v2_f32, 1.0e40)
        prob_conv = LowVlasov2DProblem{Float64, typeof(f0_ok), Float64}(
            f0_ok, 1, (0.0, 1.0), 0.1, x2_ok, v2_ok, 2)
        @test prob_conv.params === 1.0
        @test prob_conv.B0 === 2.0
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

    @testset "Gated Gauss residual in 2D2V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping_2d(;
            T, timespan = (zero(T), T(0.4)), timestep = T(0.1))
        ans = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 32, seeding = :halton)
        xbasis, ybasis = ans.xbasis, ans.ybasis
        Mx, Kx, b1_x, lam_x, Ux = M._periodic_1d_poisson_eigen(ans.xquadrature)
        My, Ky, b1_y, lam_y, Uy = M._periodic_1d_poisson_eigen(ans.yquadrature)
        nx, ny = nbasis(xbasis), nbasis(ybasis)
        b1_2d = b1_x * transpose(b1_y)
        lmax = max(maximum(lam_x), maximum(lam_y), one(T))
        ltol = T(100) * eps(T) * lmax
        inv_lam = [lam_x[i] + lam_y[j] > ltol ? inv(lam_x[i] + lam_y[j]) : zero(T)
                   for i in 1:nx, j in 1:ny]
        X, Y, _, _, w = M._seed_low_2d_particles(prob, ans)

        function indep_gauss_2d(Phi_mat, X_vec, Y_vec, w_vec)
            R_mat = zeros(T, nx, ny)
            bx = zeros(T, degree(xbasis) + 1)
            by = zeros(T, degree(ybasis) + 1)
            for p in eachindex(X_vec, Y_vec, w_vec)
                jx0 = evaluate_all!(bx, xbasis, X_vec[p])
                jy0 = evaluate_all!(by, ybasis, Y_vec[p])
                wp = w_vec[p]
                for ky in 0:degree(ybasis)
                    iy = basis_index(ybasis, jy0 + ky)
                    wvy = wp * by[ky + 1]
                    for kx in 0:degree(xbasis)
                        ix = basis_index(xbasis, jx0 + kx)
                        R_mat[ix, iy] += wvy * bx[kx + 1]
                    end
                end
            end
            G_mat = b1_2d .- R_mat
            A_Phi = Kx * Phi_mat * My .+ Mx * Phi_mat * Ky
            return maximum(abs, A_Phi .- G_mat), maximum(abs, G_mat)
        end

        Phi_t = zeros(T, nx, ny)
        Phi_f = zeros(T, nx, ny)
        R_buf = zeros(T, nx, ny)
        G_buf = zeros(T, nx, ny)
        Tmp_buf = zeros(T, nx, ny)
        Hat_buf = zeros(T, nx, ny)
        bx_vals = zeros(T, degree(xbasis) + 1)
        by_vals = zeros(T, degree(ybasis) + 1)

        ep_t, g_t = M._low2d_deposit_and_poisson!(
            Phi_t, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, X, Y, w;
            compute_residual = true)
        ep_f, g_f = M._low2d_deposit_and_poisson!(
            Phi_f, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, X, Y, w;
            compute_residual = false)
        g_ind, g_scale = indep_gauss_2d(Phi_t, X, Y, w)

        @test ep_t isa T && g_t isa T
        @test ep_f isa T && g_f isa T
        @test ep_t > zero(T)
        @test isapprox(ep_f, ep_t; rtol = 8 * eps(T))
        @test g_f == zero(T)
        @test isapprox(Phi_f, Phi_t; rtol = 8 * eps(T), atol = 8 * eps(T))
        @test abs(g_t - g_ind) <= 8 * eps(T) * max(g_scale, one(T))

        # Perturbed inverse eigenvalues produce an O(1) residual caught only when computed
        inv_lam_bad = T(0.9) .* inv_lam
        ep_bt, g_bt = M._low2d_deposit_and_poisson!(
            Phi_t, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam_bad, X, Y, w;
            compute_residual = true)
        ep_bf, g_bf = M._low2d_deposit_and_poisson!(
            Phi_f, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam_bad, X, Y, w;
            compute_residual = false)
        g_bind, _ = indep_gauss_2d(Phi_t, X, Y, w)
        @test g_bind > T(1e-3)
        @test isapprox(g_bt, g_bind; rtol = 8 * eps(T))
        @test g_bf == zero(T)
        @test isapprox(ep_bf, ep_bt; rtol = 8 * eps(T))

        # Edge inputs with compute_residual = false: empty, 1-particle scales, -0, NaN
        ep_e, g_e = M._low2d_deposit_and_poisson!(
            Phi_f, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, T[], T[], T[];
            compute_residual = false)
        @test ep_e isa T && isfinite(ep_e) && g_e === zero(T) && all(isfinite, Phi_f)
        for s in (T(3e8), T(3e-8), -zero(T))
            ep_s, g_s = M._low2d_deposit_and_poisson!(
                Phi_f, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
                Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam,
                T[one(T)], T[one(T)], T[s]; compute_residual = false)
            @test ep_s isa T && isfinite(ep_s) && g_s === zero(T) && all(isfinite, Phi_f)
        end
        ep_n, g_n = M._low2d_deposit_and_poisson!(
            Phi_f, R_buf, G_buf, Tmp_buf, Hat_buf, bx_vals, by_vals, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam,
            T[one(T)], T[one(T)], T[T(NaN)]; compute_residual = false)
        @test isnan(ep_n) && g_n === zero(T) && all(isnan, Phi_f)

        # Perturbed-Poisson 2-particle bunching fixtures isolating every 2D step diagnostic call
        L_b = T(2) * T(π)
        h_b = T(0.2)
        v_b = T(12)
        xc_b = T(π)
        ans_b = LowFlowMap2DAnsatz(; degree = (2, 2), ncells = (5, 5),
            xspan = ((zero(T), L_b), (zero(T), L_b)),
            vspan = ((-T(20), T(20)), (-T(20), T(20))),
            nparticles = 8, seeding = :halton)
        xb_b, yb_b = ans_b.xbasis, ans_b.ybasis
        Mx_b, Kx_b, b1x_b, lamx_b, Ux_b = M._periodic_1d_poisson_eigen(ans_b.xquadrature)
        My_b, Ky_b, b1y_b, lamy_b, Uy_b = M._periodic_1d_poisson_eigen(ans_b.yquadrature)
        nx_b, ny_b = nbasis(xb_b), nbasis(yb_b)
        b1_b = b1x_b * transpose(b1y_b)
        ltol_b = T(100) * eps(T) * max(maximum(lamx_b), maximum(lamy_b), one(T))
        inv_lam_b = [lamx_b[i] + lamy_b[j] > ltol_b ?
                     T(0.9) * inv(lamx_b[i] + lamy_b[j]) : zero(T)
                     for i in 1:nx_b, j in 1:ny_b]
        w_b = T[L_b * L_b / T(2), L_b * L_b / T(2)]
        breaks_xb = collect(T, range(zero(T), L_b; length = nx_b + 1))
        breaks_yb = collect(T, range(zero(T), L_b; length = ny_b + 1))
        s3 = sqrt(T(3))
        c1_b = T(0.5) - s3 / T(6)
        c2_b = T(0.5) + s3 / T(6)
        # Two-point Gauss–Legendre rule on [-1, 1], the reference rule of the production stepper
        gl_xi_b = T[-one(T) / s3, one(T) / s3]
        gl_w_b = T[one(T), one(T)]

        function indep_gauss_2d_b(Phi_m, Xv, Yv, wv)
            R_l = zeros(T, nx_b, ny_b)
            bx_l = zeros(T, degree(xb_b) + 1)
            by_l = zeros(T, degree(yb_b) + 1)
            for p in eachindex(Xv, Yv, wv)
                jx0 = evaluate_all!(bx_l, xb_b, Xv[p])
                jy0 = evaluate_all!(by_l, yb_b, Yv[p])
                wp = wv[p]
                for ky in 0:degree(yb_b)
                    iy = basis_index(yb_b, jy0 + ky)
                    wvy = wp * by_l[ky + 1]
                    for kx in 0:degree(xb_b)
                        ix = basis_index(xb_b, jx0 + kx)
                        R_l[ix, iy] += wvy * bx_l[kx + 1]
                    end
                end
            end
            G_l = b1_b .- R_l
            return maximum(abs, Kx_b * Phi_m * My_b .+ Mx_b * Phi_m * Ky_b .- G_l)
        end

        # Midpoint stage (Xb, Yb) and post-step (X, Y)
        for (tag, tstar) in ((:mid, T(0.5) * h_b), (:post, h_b))
            Xm = T[mod(xc_b - v_b * tstar, L_b), mod(xc_b + v_b * tstar, L_b)]
            Ym = T[xc_b, xc_b]
            Vxm = T[v_b, -v_b]
            Vym = T[zero(T), zero(T)]
            Xbm, Ybm, Fxm, Fym = similar(Xm), similar(Ym), similar(Xm), similar(Ym)
            Phi_m, R_m, G_m, Tmp_m, Hat_m = [zeros(T, nx_b, ny_b) for _ in 1:5]
            bx_m, dbx_m, by_m, dby_m = [zeros(T, degree(xb_b) + 1) for _ in 1:4]
            _, _, _, _, sg, _, cv = M._low2d_step_midpoint!(
                Xm, Ym, Vxm, Vym, Xbm, Ybm, Fxm, Fym, Phi_m, R_m, G_m, Tmp_m, Hat_m,
                bx_m, dbx_m, by_m, dby_m, xb_b, yb_b,
                Mx_b, Kx_b, My_b, Ky_b, Ux_b, Uy_b, lamx_b, lamy_b, b1_b, inv_lam_b, w_b,
                zero(T), L_b, zero(T), L_b, h_b, T(100) * eps(T), 40, zero(T))
            Phi_mid = zeros(T, nx_b, ny_b)
            M._low2d_deposit_and_poisson!(
                Phi_mid, R_m, G_m, Tmp_m, Hat_m, bx_m, by_m, xb_b, yb_b,
                Mx_b, Kx_b, My_b, Ky_b, Ux_b, Uy_b, lamx_b, lamy_b, b1_b, inv_lam_b,
                Xbm, Ybm, w_b; compute_residual = false)
            g_mid = indep_gauss_2d_b(Phi_mid, Xbm, Ybm, w_b)
            g_post = indep_gauss_2d_b(Phi_m, Xm, Ym, w_b)
            @test cv
            # The perturbed solve leaves an O(1) residual, far above the round-off that the
            # 8 eps(T) pass bound assumes. The residual that a mutant would report instead lies
            # outside that same pass bound.
            if tag === :mid
                @test g_mid > T(1e-2) && g_post < (1 - 8 * eps(T)) * g_mid
                @test isapprox(sg, g_mid; rtol = 8 * eps(T))
            else
                @test g_post > T(1e-2) && g_mid < (1 - 8 * eps(T)) * g_post
                @test isapprox(sg, g_post; rtol = 8 * eps(T))
            end
        end

        # Energy-conserving post-convergence (X1, Y1)
        let
            Xe = T[mod(xc_b - v_b * h_b, L_b), mod(xc_b + v_b * h_b, L_b)]
            Ye = T[xc_b, xc_b]
            Vxe = T[v_b, -v_b]
            Vye = T[zero(T), zero(T)]
            X1e, Y1e, Fxe, Fye = similar(Xe), similar(Ye), similar(Xe), similar(Ye)
            Phi0_e, Phi1_e, Phi_avg_e, R_e, G_e, Tmp_e, Hat_e = [zeros(T, nx_b, ny_b)
                                                                 for _ in 1:7]
            bx_e, dbx_e, by_e, dby_e = [zeros(T, degree(xb_b) + 1) for _ in 1:4]
            M._low2d_deposit_and_poisson!(
                Phi0_e, R_e, G_e, Tmp_e, Hat_e, bx_e, by_e, xb_b, yb_b,
                Mx_b, Kx_b, My_b, Ky_b, Ux_b, Uy_b, lamx_b, lamy_b, b1_b, inv_lam_b,
                Xe, Ye, w_b; compute_residual = false)
            _, _, _, _, sg_e, _, cv_e = M._low2d_step_energy_conserving!(
                Xe, Ye, Vxe, Vye, X1e, Y1e, Fxe, Fye, Phi0_e, Phi1_e, Phi_avg_e,
                R_e, G_e, Tmp_e, Hat_e, bx_e, dbx_e, by_e, dby_e, xb_b, yb_b,
                breaks_xb, breaks_yb, gl_xi_b, gl_w_b,
                Mx_b, Kx_b, My_b, Ky_b, Ux_b, Uy_b, lamx_b, lamy_b, b1_b, inv_lam_b, w_b,
                zero(T), L_b, L_b, zero(T), L_b, L_b, h_b, T(100) * eps(T), 40, zero(T))
            g_ec = indep_gauss_2d_b(Phi0_e, Xe, Ye, w_b)
            @test cv_e && g_ec > T(1e-2)
            @test isapprox(sg_e, g_ec; rtol = 8 * eps(T))
        end

        # Gauss-4 stage 1, stage 2, and post-step at B0 = 0 and B0 = 0.5
        for B0_b in (zero(T), T(0.5))
            ω_b = -B0_b
            for (tag, tstar) in ((:g1, c1_b * h_b), (:g2, c2_b * h_b), (:post, h_b))
                fac = iszero(ω_b) ? Complex{T}(tstar, zero(T)) :
                      (exp(Complex{T}(zero(T), -ω_b * tstar)) - one(Complex{T})) /
                      Complex{T}(zero(T), -ω_b)
                z0_1 = Complex{T}(xc_b, xc_b) - Complex{T}(v_b, zero(T)) * fac
                z0_2 = Complex{T}(xc_b, xc_b) - Complex{T}(-v_b, zero(T)) * fac
                Xg = T[mod(real(z0_1), L_b), mod(real(z0_2), L_b)]
                Yg = T[mod(imag(z0_1), L_b), mod(imag(z0_2), L_b)]
                Vxg = T[v_b, -v_b]
                Vyg = T[zero(T), zero(T)]
                X1g, Y1g, X2g, Y2g, Fx1g, Fy1g, Fx2g, Fy2g = [similar(Xg) for _ in 1:8]
                Phi_g, Phi1_g, Phi2_g, R_g, G_g, Tmp_g, Hat_g = [zeros(T, nx_b, ny_b)
                                                                 for _ in 1:7]
                bx_g, dbx_g, by_g, dby_g = [zeros(T, degree(xb_b) + 1) for _ in 1:4]
                _, _, _, _, sg_g, _, cv_g = M._low2d_step_gauss4!(
                    Xg, Yg, Vxg, Vyg, X1g, Y1g, X2g, Y2g, Fx1g, Fy1g, Fx2g, Fy2g,
                    Phi_g, Phi1_g, Phi2_g, R_g, G_g, Tmp_g, Hat_g,
                    bx_g, dbx_g, by_g, dby_g, xb_b, yb_b,
                    Mx_b, Kx_b, My_b, Ky_b, Ux_b, Uy_b, lamx_b, lamy_b, b1_b, inv_lam_b,
                    w_b, zero(T), L_b, zero(T), L_b, h_b, T(100) * eps(T), 40, B0_b)
                g1_v = indep_gauss_2d_b(Phi1_g, X1g, Y1g, w_b)
                g2_v = indep_gauss_2d_b(Phi2_g, X2g, Y2g, w_b)
                gp_v = indep_gauss_2d_b(Phi_g, Xg, Yg, w_b)
                @test cv_g
                # The step reports the maximum of the three residuals: the one that the fixture
                # isolates dominates, and the maximum of the other two lies outside the pass bound.
                if tag === :g1
                    @test g1_v > T(1e-2) && max(g2_v, gp_v) < (1 - 8 * eps(T)) * g1_v
                    @test isapprox(sg_g, g1_v; rtol = 8 * eps(T))
                elseif tag === :g2
                    @test g2_v > T(1e-2) && max(g1_v, gp_v) < (1 - 8 * eps(T)) * g2_v
                    @test isapprox(sg_g, g2_v; rtol = 8 * eps(T))
                else
                    @test gp_v > T(1e-2) && max(g1_v, g2_v) < (1 - 8 * eps(T)) * gp_v
                    @test isapprox(sg_g, gp_v; rtol = 8 * eps(T))
                end
            end
        end

        po_spec = M._build_low2d_poisson(ans)
        Phi_spec_0 = zeros(T, nx, ny)
        _, g_t_spec = M._low2d_deposit_and_poisson!(
            Phi_spec_0, R_buf, bx_vals, by_vals, xbasis, ybasis, po_spec, X, Y, w;
            compute_residual = true)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            res = integrate(prob, SpaceTimeGalerkin(ans, LowVariationalCoupling(;
                scheme = sc)))
            @test eltype(res.gauss_residual) === T
            @test eltype(res.electric_energy) === T
            @test res.converged
            @test all(isfinite, res.gauss_residual)
            @test all(>(zero(T)), res.gauss_residual)
            @test isapprox(res.gauss_residual[1], g_t_spec; rtol = 8 * eps(T))
            g_post, scale_post = indep_gauss_2d(
                res.phi_coeffs, res.positions_x, res.positions_y, res.weights)
            tol_g = 32 * eps(T) * max(scale_post, one(T))
            if sc === :energy_conserving
                @test abs(res.gauss_residual[end] - g_post) <= tol_g
            else
                @test res.gauss_residual[end] >= g_post - tol_g
            end
        end
    end

    @testset "2D Gauss-4 at B0 = 0 vs small B0 and cyclotron, $T" for T in (Float32, Float64)
        ans = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = ((zero(T), T(4) * T(π)), (zero(T), T(4) * T(π))),
            vspan = ((-T(5.5), T(5.5)), (-T(5.5), T(5.5))),
            nparticles = 64, seeding = :halton, velocity_stretch = T(1.5))
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)

        prob_0 = NonlinearVlasovPoisson.landau_damping_2d(;
            T, B0 = zero(T), timespan = (zero(T), T(0.6)), timestep = T(0.2))
        prob_neg0 = NonlinearVlasovPoisson.landau_damping_2d(;
            T, B0 = -zero(T), timespan = (zero(T), T(0.6)), timestep = T(0.2))
        prob_tiny = NonlinearVlasovPoisson.landau_damping_2d(;
            T, B0 = eps(T) / T(16), timespan = (zero(T), T(0.6)), timestep = T(0.2))
        prob_1e12 = NonlinearVlasovPoisson.landau_damping_2d(;
            T, B0 = T(1e-12), timespan = (zero(T), T(0.6)), timestep = T(0.2))

        res_0 = @inferred integrate(prob_0, SpaceTimeGalerkin(ans, c_g4))
        res_neg0 = integrate(prob_neg0, SpaceTimeGalerkin(ans, c_g4))
        res_tiny = integrate(prob_tiny, SpaceTimeGalerkin(ans, c_g4))
        res_1e12 = integrate(prob_1e12, SpaceTimeGalerkin(ans, c_g4))

        @test eltype(res_0.times) === T
        @test eltype(res_0.electric_energy) === T
        @test eltype(res_0.kinetic_energy) === T
        @test eltype(res_0.total_energy) === T
        @test eltype(res_0.positions_x) === T
        @test eltype(res_0.velocities_x) === T
        @test eltype(res_0.phi_coeffs) === T
        @test res_0.converged && res_neg0.converged && res_tiny.converged &&
              res_1e12.converged

        # B0 = +0 and B0 = -0 agree. At B0 = eps(T)/16 the rotation angle B0 * t_end = 0.0375 eps(T)
        # changes no result by more than flipped roundings (measured: bitwise for -0, at most
        # 0.1 eps(T) relative for eps(T)/16, Float32 and Float64, Julia 1.13.5), so the pass bound
        # is the round-off allowance 8 eps(T).
        @test isapprox(res_0.electric_energy, res_neg0.electric_energy; rtol = 8 * eps(T))
        @test isapprox(res_0.velocities_x, res_neg0.velocities_x; rtol = 8 * eps(T))
        @test isapprox(res_0.velocities_y, res_neg0.velocities_y; rtol = 8 * eps(T))
        @test isapprox(res_0.electric_energy, res_tiny.electric_energy; rtol = 8 * eps(T))
        @test isapprox(res_0.total_energy, res_tiny.total_energy; rtol = 8 * eps(T))
        @test isapprox(res_0.positions_x, res_tiny.positions_x; rtol = 8 * eps(T))
        @test isapprox(res_0.positions_y, res_tiny.positions_y; rtol = 8 * eps(T))
        @test isapprox(res_0.velocities_x, res_tiny.velocities_x;
            rtol = 8 * eps(T), atol = 8 * eps(T))
        @test isapprox(res_0.velocities_y, res_tiny.velocities_y;
            rtol = 8 * eps(T), atol = 8 * eps(T))
        @test isapprox(res_0.phi_coeffs, res_tiny.phi_coeffs;
            rtol = 8 * eps(T), atol = 8 * eps(T))

        # Small-field limit: B0 = 1e-12 rotates every velocity by the angle B0 * t_end, which
        # moves the velocity vector by B0 * t_end of its norm; the field feedback of the moved
        # positions adds a higher-order term. The factor 2 covers that term (measured in Float64:
        # 1.07 B0 * t_end for the velocities, 3.5e-14 for the electric energy; Float32 rounds
        # B0 * h below eps and agrees bitwise), and 8 eps(T) is the round-off allowance.
        tol_1e12 = 2 * T(1e-12) * last(timespan(prob_1e12)) + 8 * eps(T)
        @test isapprox(res_0.electric_energy, res_1e12.electric_energy; rtol = tol_1e12)
        @test isapprox(res_0.velocities_x, res_1e12.velocities_x;
            rtol = tol_1e12, atol = tol_1e12)
        @test isapprox(res_0.velocities_y, res_1e12.velocities_y;
            rtol = tol_1e12, atol = tol_1e12)

        # Energy drift at B0 = 0. The Gauss-4 energy error is an O(h⁴) truncation error whose
        # constant has no a-priori bound, so the bound is empirical: measured 6.5e-6 in Float32
        # and Float64 (Julia 1.13.5), the same in both precisions because truncation, not
        # round-off, dominates. The bound 1e-4 keeps a factor of 15 above it.
        dE_0 = maximum(abs.(res_0.total_energy .- res_0.total_energy[1])) /
               abs(res_0.total_energy[1])
        @test dE_0 < T(1e-4)

        # Direct 2-stage Gauss-4 stage equations at B0 = 0
        xbasis, ybasis = ans.xbasis, ans.ybasis
        Mx, Kx, b1_x, lam_x, Ux = M._periodic_1d_poisson_eigen(ans.xquadrature)
        My, Ky, b1_y, lam_y, Uy = M._periodic_1d_poisson_eigen(ans.yquadrature)
        nx, ny = nbasis(xbasis), nbasis(ybasis)
        b1_2d = b1_x * transpose(b1_y)
        ltol = T(100) * eps(T) * max(maximum(lam_x), maximum(lam_y), one(T))
        inv_lam = [lam_x[i] + lam_y[j] > ltol ? inv(lam_x[i] + lam_y[j]) : zero(T)
                   for i in 1:nx, j in 1:ny]
        X0, Y0, Vx0, Vy0, w0 = M._seed_low_2d_particles(prob_0, ans)
        Xs, Ys, Vxs, Vys = copy(X0), copy(Y0), copy(Vx0), copy(Vy0)
        X1s, Y1s, X2s, Y2s = similar(X0), similar(Y0), similar(X0), similar(Y0)
        Fx1s, Fy1s, Fx2s, Fy2s = similar(X0), similar(Y0), similar(X0), similar(Y0)
        Phi_s, Phi1_s, Phi2_s = zeros(T, nx, ny), zeros(T, nx, ny), zeros(T, nx, ny)
        R_s, G_s, Tmp_s, Hat_s = zeros(T, nx, ny), zeros(T, nx, ny), zeros(T, nx, ny),
        zeros(T, nx, ny)
        bx_s = zeros(T, degree(xbasis) + 1)
        dbx_s = zeros(T, degree(xbasis) + 1)
        by_s = zeros(T, degree(ybasis) + 1)
        dby_s = zeros(T, degree(ybasis) + 1)
        (xa, xb), (ya, yb) = xspan(prob_0)
        Lx_s, Ly_s = xb - xa, yb - ya
        h_s = T(0.2)
        _, _, _, _, _, _, conv_s = M._low2d_step_gauss4!(
            Xs, Ys, Vxs, Vys, X1s, Y1s, X2s, Y2s, Fx1s, Fy1s, Fx2s, Fy2s,
            Phi_s, Phi1_s, Phi2_s, R_s, G_s, Tmp_s, Hat_s,
            bx_s, dbx_s, by_s, dby_s, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, w0,
            xa, Lx_s, ya, Ly_s, h_s, T(100) * eps(T), 40, zero(T))
        @test conv_s
        s3 = sqrt(T(3))
        c1, c2 = T(0.5) - s3 / T(6), T(0.5) + s3 / T(6)
        a2_11 = one(T) / T(24)
        a2_12 = one(T) / T(8) - s3 / T(12)
        a2_21 = one(T) / T(8) + s3 / T(12)
        ba1, ba2 = T(0.25) + s3 / T(12), T(0.25) - s3 / T(12)
        max_stage_res = zero(T)
        max_pos_res = zero(T)
        max_vel_res = zero(T)
        for p in eachindex(X0)
            fx1, fy1 = M._low2d_eval_grad_point!(
                bx_s, dbx_s, by_s, dby_s, xbasis, ybasis, Phi1_s, X1s[p], Y1s[p])
            fx2, fy2 = M._low2d_eval_grad_point!(
                bx_s, dbx_s, by_s, dby_s, xbasis, ybasis, Phi2_s, X2s[p], Y2s[p])
            r_x1 = abs(X1s[p] -
                       (X0[p] + c1 * h_s * Vx0[p] + h_s^2 * (a2_11 * fx1 + a2_12 * fx2)))
            r_y1 = abs(Y1s[p] -
                       (Y0[p] + c1 * h_s * Vy0[p] + h_s^2 * (a2_11 * fy1 + a2_12 * fy2)))
            r_x2 = abs(X2s[p] -
                       (X0[p] + c2 * h_s * Vx0[p] + h_s^2 * (a2_21 * fx1 + a2_11 * fx2)))
            r_y2 = abs(Y2s[p] -
                       (Y0[p] + c2 * h_s * Vy0[p] + h_s^2 * (a2_21 * fy1 + a2_11 * fy2)))
            x_exp = xa +
                    mod(X0[p] + h_s * Vx0[p] + h_s^2 * (ba1 * fx1 + ba2 * fx2) - xa, Lx_s)
            y_exp = ya +
                    mod(Y0[p] + h_s * Vy0[p] + h_s^2 * (ba1 * fy1 + ba2 * fy2) - ya, Ly_s)
            # The step wraps each position into its period; the periodic distance then accepts
            # a result and its expectation at opposite ends of the interval.
            @test xa <= Xs[p] <= xa + Lx_s && ya <= Ys[p] <= ya + Ly_s
            dx_p = min(abs(Xs[p] - x_exp), Lx_s - abs(Xs[p] - x_exp))
            dy_p = min(abs(Ys[p] - y_exp), Ly_s - abs(Ys[p] - y_exp))
            r_vx = abs(Vxs[p] - (Vx0[p] + T(0.5) * h_s * (fx1 + fx2)))
            r_vy = abs(Vys[p] - (Vy0[p] + T(0.5) * h_s * (fy1 + fy2)))
            max_stage_res = max(max_stage_res, r_x1, r_y1, r_x2, r_y2)
            max_pos_res = max(max_pos_res, dx_p, dy_p)
            max_vel_res = max(max_vel_res, r_vx, r_vy)
        end
        # The stored stage positions use the force of the previous Picard iterate, so their
        # residual is the next displacement change, below the Picard stop tolerance for a
        # contracting iteration, plus the round-off of the positions, 8 eps(T) * max(L). The
        # position and velocity updates evaluate the same Gauss-4 update in another association,
        # so their residuals are round-off of |X| ≤ L and of |V| alone (measured: 1 ulp of the
        # positions for all three position residuals, 0 for the velocities, Float32 and Float64).
        x_scale = max(Lx_s, Ly_s)
        @test max_stage_res <= T(100) * eps(T) + 8 * eps(T) * x_scale
        @test max_pos_res <= 8 * eps(T) * x_scale
        @test max_vel_res <=
              8 * eps(T) * max(maximum(abs, Vx0), maximum(abs, Vy0), one(T))

        # Non-zero B0 cyclotron energy conservation and rotation in both precisions
        f0_drift(x, y, vx, vy, ::Any) = exp(-T(0.5) *
                                            ((vx - T(1.1))^2 + (vy - T(0.35))^2)) /
                                        (T(2) * T(π))
        B0_cyc = T(1.3)
        T_cyc = T(0.4)
        prob_cyc = LowVlasov2DProblem(;
            initial_distribution = f0_drift, timespan = (zero(T), T_cyc), timestep = T(0.1),
            xspan = ((zero(T), T(4)), (zero(T), T(4))),
            vspan = ((-T(5), T(5)), (-T(5), T(5))), B0 = B0_cyc)
        ans_cyc = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (4, 4),
            xspan = xspan(prob_cyc), vspan = vspan(prob_cyc),
            nparticles = (4, 4, 4, 4), seeding = :tensor)
        res_cyc = integrate(prob_cyc, SpaceTimeGalerkin(ans_cyc, c_g4))
        @test eltype(res_cyc.total_energy) === T
        @test res_cyc.converged
        # The uniform density keeps the potential at round-off, and the Gauss collocation
        # conserves the quadratic invariant |v|² exactly, so the energy error is round-off: at
        # most 8 eps(T) per step, plus 8 eps(T) for each of the two 256-term energy sums
        # (measured: 0.6 eps(T) in Float32, 1.1 eps(T) in Float64).
        h_cyc = timestep(prob_cyc)
        n_cyc = round(Int, T_cyc / h_cyc)
        roundoff_cyc = 8 * (n_cyc + 2) * eps(T)
        dE_cyc = maximum(abs.(res_cyc.total_energy .- res_cyc.total_energy[1])) /
                 abs(res_cyc.total_energy[1])
        @test dE_cyc < roundoff_cyc
        θ = B0_cyc * T_cyc
        px_ex = res_cyc.momentum_x[1] * cos(θ) - res_cyc.momentum_y[1] * sin(θ)
        py_ex = res_cyc.momentum_x[1] * sin(θ) + res_cyc.momentum_y[1] * cos(θ)
        # The (2,2)-Padé phase error per step is (h B0)^5 / 720, 2.1e-7 over the 4 steps; the
        # next term is smaller by (h B0)², so twice the leading term plus the round-off bounds
        # it (measured: 2.06e-7 in Float64, 4.6e-7 in Float32).
        rot_bound = 2 * n_cyc * (h_cyc * B0_cyc)^5 / 720 + roundoff_cyc
        @test hypot(res_cyc.momentum_x[end] - px_ex, res_cyc.momentum_y[end] - py_ex) /
              hypot(px_ex, py_ex) < rot_bound

        # Edge cases on _low2d_step_gauss4! at B0 = ±0: empty, 1-particle scales, -0, NaN/Inf
        for B0_e in (zero(T), -zero(T))
            ep_em, ek_em, px_em, py_em, g_em, it_em, cv_em = M._low2d_step_gauss4!(
                T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[], T[],
                Phi_s, Phi1_s, Phi2_s, R_s, G_s, Tmp_s, Hat_s,
                bx_s, dbx_s, by_s, dby_s, xbasis, ybasis,
                Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, T[],
                xa, Lx_s, ya, Ly_s, T(0.1), T(100) * eps(T), 20, B0_e)
            @test ep_em isa T && isfinite(ep_em) && ek_em === zero(T)
            @test px_em === zero(T) && py_em === zero(T) && isfinite(g_em)
            @test it_em == 1 && cv_em
        end
        for s_v in (T(3e-8), T(3e8), -zero(T))
            X1p, Y1p = T[xa + T(0.5) * Lx_s], T[ya + T(0.5) * Ly_s]
            Vx1p, Vy1p = T[s_v], T[-zero(T)]
            w1p = T[Lx_s * Ly_s]
            ep_1p, ek_1p, _, _, g_1p, _, cv_1p = M._low2d_step_gauss4!(
                X1p, Y1p, Vx1p, Vy1p, similar(X1p), similar(Y1p), similar(X1p),
                similar(Y1p), similar(X1p), similar(Y1p), similar(X1p), similar(Y1p),
                Phi_s, Phi1_s, Phi2_s, R_s, G_s, Tmp_s, Hat_s,
                bx_s, dbx_s, by_s, dby_s, xbasis, ybasis,
                Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, w1p,
                xa, Lx_s, ya, Ly_s, T(1e-4), T(100) * eps(T), 40, zero(T))
            @test ep_1p isa T && isfinite(ep_1p) && isfinite(ek_1p) && isfinite(g_1p) &&
                  cv_1p
        end
        # Non-finite weight or velocity propagates and throws InexactError in spline evaluation
        # ast-grep-ignore: test-throws-bare-type
        @test_throws InexactError M._low2d_step_gauss4!(
            T[xa + one(T)], T[ya + one(T)], T[zero(T)], T[zero(T)],
            zeros(T, 1), zeros(T, 1), zeros(T, 1), zeros(T, 1),
            zeros(T, 1), zeros(T, 1), zeros(T, 1), zeros(T, 1),
            Phi_s, Phi1_s, Phi2_s, R_s, G_s, Tmp_s, Hat_s,
            bx_s, dbx_s, by_s, dby_s, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, T[T(NaN)],
            xa, Lx_s, ya, Ly_s, T(0.1), T(100) * eps(T), 5, zero(T))
        # ast-grep-ignore: test-throws-bare-type
        @test_throws InexactError M._low2d_step_gauss4!(
            T[xa + one(T)], T[ya + one(T)], T[T(Inf)], T[zero(T)],
            zeros(T, 1), zeros(T, 1), zeros(T, 1), zeros(T, 1),
            zeros(T, 1), zeros(T, 1), zeros(T, 1), zeros(T, 1),
            Phi_s, Phi1_s, Phi2_s, R_s, G_s, Tmp_s, Hat_s,
            bx_s, dbx_s, by_s, dby_s, xbasis, ybasis,
            Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, T[Lx_s * Ly_s],
            xa, Lx_s, ya, Ly_s, T(0.1), T(100) * eps(T), 5, zero(T))
    end

    @testset "SpectralOperator 2D Poisson vs dense, allocations, and mixed-mesh fallback" begin
        @testset "Spectral vs dense, $T, n=$nc, d=$deg" for T in (Float32, Float64),
            (nc, deg) in (((4, 5), (3, 3)), ((7, 8), (3, 2)))

            prob = NonlinearVlasovPoisson.landau_damping_2d(;
                T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
            ans = LowFlowMap2DAnsatz(; degree = deg, ncells = nc,
                xspan = xspan(prob), vspan = vspan(prob),
                nparticles = 32, seeding = :halton)
            po_s = M._build_low2d_poisson(ans)
            @test po_s isa M._Low2DSpectralPoisson{T}
            @test po_s.op_inv isa SpectralOperator{T, 2}
            @test po_s.op_fwd isa SpectralOperator{T, 2}

            xbasis, ybasis = ans.xbasis, ans.ybasis
            Mx, Kx, b1_x, lam_x, Ux = M._periodic_1d_poisson_eigen(ans.xquadrature)
            My, Ky, b1_y, lam_y, Uy = M._periodic_1d_poisson_eigen(ans.yquadrature)
            lam_x[argmin(lam_x)] = zero(T)
            lam_y[argmin(lam_y)] = zero(T)
            nx, ny = nbasis(xbasis), nbasis(ybasis)
            b1_2d = b1_x * transpose(b1_y)
            inv_lam = [lam_x[i] + lam_y[j] > zero(T) ? inv(lam_x[i] + lam_y[j]) : zero(T)
                       for i in 1:nx, j in 1:ny]
            X, Y, _, _, w = M._seed_low_2d_particles(prob, ans)

            Phi_d, Phi_s = zeros(T, nx, ny), zeros(T, nx, ny)
            R_b, G_b, Tmp_b, Hat_b = [zeros(T, nx, ny) for _ in 1:4]
            bx_v = zeros(T, degree(xbasis) + 1)
            by_v = zeros(T, degree(ybasis) + 1)
            ep_d, g_d = M._low2d_deposit_and_poisson!(
                Phi_d, R_b, G_b, Tmp_b, Hat_b, bx_v, by_v, xbasis, ybasis,
                Mx, Kx, My, Ky, Ux, Uy, lam_x, lam_y, b1_2d, inv_lam, X, Y, w;
                compute_residual = true)
            ep_s, g_s = M._low2d_deposit_and_poisson!(
                Phi_s, R_b, bx_v, by_v, xbasis, ybasis, po_s, X, Y, w;
                compute_residual = true)

            @test eltype(Phi_s) === T && ep_s isa T && g_s isa T
            @test all(isfinite, Phi_s) && isfinite(ep_s) && isfinite(g_s)
            @test norm(Phi_s .- Phi_d) <= 32 * eps(T) * max(norm(Phi_d), one(T))
            @test abs(ep_s - ep_d) <= 32 * eps(T) * max(abs(ep_d), one(T))
            g_scale = maximum(abs, po_s.G)
            @test g_s <= 32 * eps(T) * max(g_scale, one(T))
            @test abs(g_s - g_d) <= 32 * eps(T) * max(g_scale, one(T))

            # compute_residual = false skips residual (returns 0) and matches Phi_s
            Phi_sf = zeros(T, nx, ny)
            ep_sf, g_sf = M._low2d_deposit_and_poisson!(
                Phi_sf, R_b, bx_v, by_v, xbasis, ybasis, po_s, X, Y, w;
                compute_residual = false)
            @test ep_sf isa T && isapprox(ep_sf, ep_s; rtol = 32 * eps(T))
            @test g_sf === zero(T)
            @test isapprox(Phi_sf, Phi_s; rtol = 8 * eps(T), atol = 8 * eps(T))

            # Empty particles on spectral 2D Poisson and stepper
            Phi_e = zeros(T, nx, ny)
            ep_e, g_e = M._low2d_deposit_and_poisson!(
                Phi_e, R_b, bx_v, by_v, xbasis, ybasis, po_s, T[], T[], T[];
                compute_residual = true)
            b1_max = max(maximum(abs, po_s.b1_2d), one(T))
            @test ep_e isa T && isfinite(ep_e) && abs(ep_e) <= 32 * eps(T) * b1_max^2
            @test g_e isa T && isfinite(g_e)
            @test all(isfinite, Phi_e) &&
                  maximum(abs, Phi_e) <= 32 * eps(T) * b1_max * max(norm(Phi_d), one(T))
            dbx_v = zeros(T, degree(xbasis) + 1)
            dby_v = zeros(T, degree(ybasis) + 1)
            (xa_2, xb_2), (ya_2, yb_2) = xspan(prob)
            ep_st, ek_st, px_st, py_st, g_st, it_st, cv_st = M._low2d_step_midpoint!(
                T[], T[], T[], T[], T[], T[], T[], T[], Phi_e, R_b,
                bx_v, dbx_v, by_v, dby_v, xbasis, ybasis, po_s, T[],
                xa_2, xb_2 - xa_2, ya_2, yb_2 - ya_2, T(0.1), T(100) * eps(T), 20, T(0.5))
            @test ep_st isa T && isfinite(ep_st) && ek_st === zero(T) &&
                  px_st === zero(T) && py_st === zero(T) && isfinite(g_st) &&
                  it_st == 1 && cv_st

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
            u = range(zero(T), one(T); length = 7)
            br = [L * (t + T(0.04) * sin(T(2) * T(π) * t)) for t in u]
            br[1] = zero(T)
            br[end] = L
            gm = GeneralMesh(br)
            um = UniformMesh(6, zero(T) .. L)
            prob_m = NonlinearVlasovPoisson.landau_damping_2d(;
                T, timespan = (zero(T), T(0.2)), timestep = T(0.1))
            for (xm, ym) in ((gm, um), (um, gm))
                ans_m = LowFlowMap2DAnsatz(; degree = (2, 2), xmesh = xm, ymesh = ym,
                    vspan = vspan(prob_m), nparticles = 32, seeding = :halton)
                @test M._build_low2d_poisson(ans_m) isa M._Low2DDensePoisson{T}
                rm = @inferred integrate(prob_m, SpaceTimeGalerkin(ans_m))
                @test eltype(rm.electric_energy) === T && rm.converged
            end
        end
    end

    @testset "Anderson acceleration in 2D2V (B0 = 0 and B0 != 0), $T" for T in (
        Float32, Float64)
        tol_cmp = T === Float64 ? 1e-10 : 5.0f-4
        for B0_val in (zero(T), T(1.2))
            prob = NonlinearVlasovPoisson.bernstein_2d(;
                T, k = (T(0.5), T(0.5)), alpha = (T(0.3), T(0.2)), B0 = B0_val,
                vmax = T(5), timespan = (zero(T), T(1.2)), timestep = T(0.6))
            ans = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 7),
                xspan = xspan(prob), vspan = vspan(prob),
                nparticles = 64, seeding = :halton)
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
                @test isapprox(res_a.velocities_x, res_p.velocities_x;
                    rtol = tol_cmp, atol = tol_cmp)
                @test isapprox(res_a.velocities_y, res_p.velocities_y;
                    rtol = tol_cmp, atol = tol_cmp)
                @test isapprox(res_a.phi_coeffs, res_p.phi_coeffs;
                    rtol = tol_cmp, atol = tol_cmp)
                if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE &&
                   B0_val == zero(T)
                    rep = JET.report_opt(M._integrate_low_2d,
                        (typeof(prob), typeof(ans), typeof(c_a)); target_modules = (M,))
                    @test isempty(JET.get_reports(rep))
                end
            end
        end

        # Shifted domain far from origin under Anderson
        s = T === Float64 ? 1000.0 : 200.0f0
        L = T(4) * T(π)
        xs = ((s, s + L), (s, s + L))
        vs = ((-T(5), T(5)), (-T(5), T(5)))
        f0_sh(x, y, vx, vy, p) = (1 + p.α * cos(p.k * (x - p.s)) +
                                  p.α * cos(p.k * (y - p.s))) *
                                 exp(-(vx^2 + vy^2) / 2) / (2 * oftype(x, π))
        prob_sh = LowVlasov2DProblem(; initial_distribution = f0_sh,
            params = (s = s, k = T(0.5), α = T(0.2)),
            timespan = (zero(T), T(0.4)), timestep = T(0.2),
            xspan = xs, vspan = vs, B0 = T(0.8))
        ans_sh = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
            xspan = xs, vspan = vs, nparticles = 64, seeding = :halton)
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

    @testset "diagnostics_every in 2D2V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.bernstein_2d(;
            T, B0 = T(0.9), timespan = (zero(T), T(0.5)), timestep = T(0.1))
        ans = LowFlowMap2DAnsatz(; degree = (3, 3), ncells = (6, 6),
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
                :momentum_x, :momentum_y, :gauss_residual)
                v0 = getproperty(r0, field)
                @test isempty(v0) && eltype(v0) === T
                @test getproperty(r2, field) == getproperty(r1, field)[[1, 3, 5, 6]]
                @test getproperty(r_big, field) == getproperty(r1, field)[[1, 6]]
            end
            for r in (r2, r_big, r0)
                @test r.max_iterations == r1.max_iterations
                for f in (:positions_x, :positions_y, :velocities_x, :velocities_y,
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
                :momentum_x, :momentum_y, :gauss_residual)
                @test isempty(getproperty(ra0, field)) &&
                      eltype(getproperty(ra0, field)) === T
                @test getproperty(ra2, field) == getproperty(ra1, field)[[1, 3, 5, 6]]
            end
            for r in (ra2, ra0)
                for f in (:positions_x, :positions_y, :velocities_x, :velocities_y,
                    :phi_coeffs)
                    @test isapprox(getproperty(r, f), getproperty(ra1, f);
                        rtol = 8 * eps(T), atol = 8 * eps(T))
                end
            end
        end
    end
end
