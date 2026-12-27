using ForwardDiff: derivative
using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: Diagonal, Symmetric, bunchkaufman, mul!, norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, SpectralOperator, UniformMesh, basis_index,
                     basis_integrals, basis_values, degree, evaluate_all!, nbasis,
                     quadrature_weights, (..)
using Test

const M = MultisymplecticIntegrators

include("../helpers/allocations.jl")
include("../helpers/nonlinear_vp_reference.jl")
include("../helpers/low_reference_cases.jl")
include("../helpers/low_landau_reference.jl")
include("../helpers/low_two_stream_reference.jl")
include("../helpers/low_bump_on_tail_reference.jl")

@testset "Low Vlasov 1D1V (nonlinear flow-map variational slab)" begin
    @testset "Constructors, accessors, and validation guards" begin
        prob_ld = NonlinearVlasovPoisson.landau_damping(; timespan = (0.0, 2.0), timestep = 0.1)
        @test prob_ld isa LowVlasovProblem{Float64}
        @test datatype(prob_ld) === Float64
        @test timespan(prob_ld) == (0.0, 2.0)
        @test timestep(prob_ld) == 0.1
        @test xspan(prob_ld) == (0.0, 4.0 * Float64(pi))
        @test vspan(prob_ld) == (-6.0, 6.0)
        @test parameters(prob_ld) == (k = 0.5, alpha = 0.5)

        prob_ts = NonlinearVlasovPoisson.two_stream(;
            T = Float32, timespan = (0.0f0, 1.0f0), timestep = 0.1f0)
        @test prob_ts isa LowVlasovProblem{Float32}
        @test datatype(prob_ts) === Float32
        @test vspan(prob_ts) == (-6.0f0, 6.0f0)

        # Problem guards
        f0_ok(x, v, ::Any) = exp(-0.5 * v^2)
        @test_throws r"^ArgumentError: the element type must be a float" LowVlasovProblem(;
            initial_distribution = f0_ok, timespan = (0, 1), timestep = 1,
            xspan = (0, 1), vspan = (-1, 1))
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasovProblem(;
            initial_distribution = f0_ok, timespan = (Float16(0), Float16(1)),
            timestep = Float16(0.1), xspan = (Float16(0), Float16(1)),
            vspan = (Float16(-1), Float16(1)))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasovProblem(;
            initial_distribution = f0_ok, timespan = (0.0, 1.0), timestep = 0.0,
            xspan = (0.0, 1.0), vspan = (-1.0, 1.0))
        # Positional and parametric constructors enforce the same guards as the keyword form
        prob_pos = LowVlasovProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, (0.0, 1.0), (-1.0, 1.0))
        @test prob_pos isa LowVlasovProblem{Float64}
        @test_throws r"^ArgumentError: Float16 problems are not supported$" LowVlasovProblem(
            f0_ok, NamedTuple(), (Float16(0), Float16(1)), Float16(0.1),
            (Float16(0), Float16(1)), (Float16(-1), Float16(1)))
        @test_throws r"^ArgumentError: timespan must increase" LowVlasovProblem(
            f0_ok, NamedTuple(), (1.0, 0.0), 0.1, (0.0, 1.0), (-1.0, 1.0))
        @test_throws r"^ArgumentError: xspan must increase" LowVlasovProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, (1.0, 0.0), (-1.0, 1.0))
        @test_throws r"^ArgumentError: vspan must increase" LowVlasovProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), 0.1, (0.0, 1.0), (0.0, 0.0))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasovProblem(
            f0_ok, NamedTuple(), (0.0, 1.0), -0.1, (0.0, 1.0), (-1.0, 1.0))
        @test_throws r"^ArgumentError: timestep must be finite and positive" LowVlasovProblem{
            Float64, typeof(f0_ok), NamedTuple{(), Tuple{}}}(
            f0_ok, NamedTuple(), (0.0, 1.0), NaN, (0.0, 1.0), (-1.0, 1.0))
        prob_conv = LowVlasovProblem{Float64, typeof(f0_ok), Float64}(
            f0_ok, 1, (0.0, 1.0), 0.1, (0.0, 1.0), (-1.0, 1.0))
        @test prob_conv.params === 1.0
        @test_throws r"^ArgumentError: wavenumber k must be finite and positive" NonlinearVlasovPoisson.landau_damping(;
            k = 0.0)
        @test_throws r"^ArgumentError: perturbation amplitude alpha must satisfy \|alpha\| < 1" NonlinearVlasovPoisson.landau_damping(;
            alpha = 1.0)
        @test_throws r"^ArgumentError: vmax must be finite and positive" NonlinearVlasovPoisson.two_stream(;
            vmax = -1.0)

        # Ansatz constructors: UniformMesh, GeneralMesh, scalar/tuple nparticles, explicit n
        a_u = LowFlowMapAnsatz(; degree = 3, ncells = 12, xspan = (0.0, 4.0 * Float64(pi)),
            vspan = (-6.0, 6.0), nparticles = (16, 24))
        @test degree(a_u) == 3
        @test ncells(a_u) == 12
        @test xspan(a_u) == (0.0, 4.0 * Float64(pi))
        @test vspan(a_u) == (-6.0, 6.0)
        @test M.nspace_functions(a_u) == 12

        a_scalar_np = LowFlowMapAnsatz(; degree = 2, ncells = 8, xspan = (0.0, 2.0),
            vspan = (-3.0, 3.0), nparticles = 10, n = 4)
        @test a_scalar_np.nparticles == (10, 10)

        xm_gen = GeneralMesh([0.0, 0.2, 0.5, 0.9, 1.4, 2.0])
        a_xm_only = LowFlowMapAnsatz(; degree = 3, xmesh = xm_gen,
            vspan = (-3.0, 3.0), nparticles = (8, 8))
        @test ncells(a_xm_only) == 5
        @test xspan(a_xm_only) == (0.0, 2.0)

        a_xm_full = LowFlowMapAnsatz(; degree = 3, xmesh = xm_gen, xspan = (0.0, 2.0),
            ncells = 5, vspan = (-3.0, 3.0), nparticles = (8, 8))
        @test ncells(a_xm_full) == 5

        # Ansatz guards
        @test_throws r"^ArgumentError: degree must be ≥ 2" LowFlowMapAnsatz(;
            degree = 1, ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: ncells must be given when xmesh is not provided$" LowFlowMapAnsatz(;
            xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xspan must be given when xmesh is not provided$" LowFlowMapAnsatz(;
            ncells = 8, vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: ncells must be ≥ 4 for periodic splines" LowFlowMapAnsatz(;
            ncells = 3, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xspan must be finite" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, Inf), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xspan must increase" LowFlowMapAnsatz(;
            ncells = 8, xspan = (2.0, 0.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xmesh must have ≥ 4 cells for periodic splines" LowFlowMapAnsatz(;
            xmesh = UniformMesh(3, 0.0 .. 2.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xspan must be finite" LowFlowMapAnsatz(;
            xmesh = xm_gen, xspan = (0.0, Inf), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xspan must increase" LowFlowMapAnsatz(;
            xmesh = xm_gen, xspan = (2.0, 0.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: xmesh element type Float64 does not match xspan type Float32$" LowFlowMapAnsatz(;
            xmesh = xm_gen, xspan = (0.0f0, 2.0f0), vspan = (-2.0f0, 2.0f0), nparticles = 4)
        @test_throws r"^ArgumentError: xmesh span \(0\.0, 2\.0\) does not match xspan \(0\.0, 3\.0\)$" LowFlowMapAnsatz(;
            xmesh = xm_gen, xspan = (0.0, 3.0), vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: ncells \(8\) does not match ncells\(xmesh\) \(5\)$" LowFlowMapAnsatz(;
            xmesh = xm_gen, ncells = 8, vspan = (-2.0, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: vspan element type Float32 does not match xspan element type Float64$" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0f0, 2.0f0), nparticles = 4)
        @test_throws r"^ArgumentError: vspan must be finite" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-Inf, 2.0), nparticles = 4)
        @test_throws r"^ArgumentError: vspan must increase" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (2.0, -2.0), nparticles = 4)
        @test_throws r"^ArgumentError: nparticles entries must be ≥ 1" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = (0, 4))
        @test_throws r"^ArgumentError: n must be ≥ degree = 3, got 2$" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4, n = 2)
        @test ncells(LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0),
            nparticles = 4, n = 3)) == 8
        @test_throws r"^ArgumentError: seeding must be :tensor or :halton" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4,
            seeding = :sobol)
        @test_throws r"^ArgumentError: nparticles must be an even integer ≥ 2 for :halton seeding" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 5,
            seeding = :halton)
        @test_throws r"^ArgumentError: nparticles product must be even and ≥ 2 for :halton seeding" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = (3, 3),
            seeding = :halton)
        @test_throws r"^ArgumentError: velocity_stretch must be finite and non-negative" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4,
            velocity_stretch = -0.5)
        @test_throws r"^ArgumentError: velocity_stretch = 800.0 overflows sinh" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0, 2.0), vspan = (-2.0, 2.0), nparticles = 4,
            velocity_stretch = 800.0)
        @test_throws r"^ArgumentError: velocity_stretch = 100.0 overflows sinh" LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0f0, 2.0f0), vspan = (-2.0f0, 2.0f0), nparticles = 4,
            velocity_stretch = 100.0f0)
        @test LowFlowMapAnsatz(;
            ncells = 8, xspan = (0.0f0, 2.0f0), vspan = (-2.0f0, 2.0f0),
            nparticles = 4, velocity_stretch = 80.0f0).velocity_stretch == 80.0f0

        a_halton_int = LowFlowMapAnsatz(; ncells = 8, xspan = (0.0, 2.0),
            vspan = (-2.0, 2.0), nparticles = 32, seeding = :halton, velocity_stretch = 2.0)
        @test a_halton_int.seeding === :halton
        @test a_halton_int.nparticles == (32, 1)
        @test a_halton_int.velocity_stretch == 2.0
        a_halton_tup = LowFlowMapAnsatz(; ncells = 8, xspan = (0.0, 2.0),
            vspan = (-2.0, 2.0), nparticles = (8, 6), seeding = :halton)
        @test a_halton_tup.nparticles == (8, 6)

        # Coupling and integration guards
        c_def = LowVariationalCoupling()
        @test c_def.scheme === :midpoint && c_def.tol === nothing &&
              c_def.max_iterations == 40 && c_def.anderson == 0 &&
              c_def.diagnostics_every == 1
        c_pos3 = LowVariationalCoupling(:gauss4, 1e-10, 20)
        @test c_pos3.scheme === :gauss4 && c_pos3.tol == 1e-10 &&
              c_pos3.max_iterations == 20 && c_pos3.anderson == 0 &&
              c_pos3.diagnostics_every == 1
        c_pos3_n = LowVariationalCoupling(:midpoint, nothing, 15)
        @test c_pos3_n.scheme === :midpoint && c_pos3_n.tol === nothing &&
              c_pos3_n.max_iterations == 15 && c_pos3_n.anderson == 0 &&
              c_pos3_n.diagnostics_every == 1
        c_pos5 = LowVariationalCoupling(:gauss4, 1e-10, 20, Int32(4), Int32(2))
        @test c_pos5.scheme === :gauss4 && c_pos5.tol === 1e-10 &&
              c_pos5.max_iterations == 20 && c_pos5.anderson === 4 &&
              c_pos5.diagnostics_every === 2
        c_pos5_n = LowVariationalCoupling(:midpoint, nothing, 15, 0, 0)
        @test c_pos5_n.scheme === :midpoint && c_pos5_n.tol === nothing &&
              c_pos5_n.max_iterations == 15 && c_pos5_n.anderson === 0 &&
              c_pos5_n.diagnostics_every === 0
        @test_throws r"^ArgumentError: anderson must satisfy 0 ≤ anderson" LowVariationalCoupling(
            :midpoint, nothing, 15, -1, 1)
        @test_throws r"^ArgumentError: diagnostics_every must satisfy 0 ≤ diagnostics_every" LowVariationalCoupling(
            :midpoint, nothing, 15, 0, -1)
        c_exp = LowVariationalCoupling(;
            scheme = :energy_conserving, tol = 1e-10, max_iterations = 25,
            anderson = Int32(4), diagnostics_every = Int32(2))
        @test c_exp.scheme === :energy_conserving && c_exp.tol == 1e-10 &&
              c_exp.max_iterations == 25 && c_exp.anderson === 4 &&
              c_exp.diagnostics_every === 2
        c_d0 = LowVariationalCoupling(; anderson = 0, diagnostics_every = 0)
        @test c_d0.anderson === 0 && c_d0.diagnostics_every === 0
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)
        @test c_g4.scheme === :gauss4
        @test_throws r"^ArgumentError: scheme must be :midpoint, :energy_conserving, or :gauss4" LowVariationalCoupling(;
            scheme = :rk4)
        @test_throws r"^ArgumentError: max_iterations must be a positive integer, not Bool" LowVariationalCoupling(;
            max_iterations = true)
        @test_throws r"^ArgumentError: max_iterations must be a positive integer, not Bool" LowVariationalCoupling(;
            max_iterations = false)
        @test_throws r"^ArgumentError: max_iterations must be ≥ 1" LowVariationalCoupling(;
            max_iterations = 0)
        @test_throws r"^ArgumentError: max_iterations must be ≥ 1" LowVariationalCoupling(;
            max_iterations = Int128(typemax(Int)) + 1)
        for T in (Float32, Float64)
            o1 = M._low_anderson_options(T, T(1e-5), 1)
            @test o1.max_iterations == Int32(1)
            o_max32 = M._low_anderson_options(T, T(1e-5), Int(typemax(Int32)))
            @test o_max32.max_iterations == typemax(Int32)
            o_over = M._low_anderson_options(T, T(1e-5), Int(typemax(Int32)) + 1)
            @test o_over.max_iterations == typemax(Int32)
        end
        @test_throws r"^ArgumentError: tol must be finite and positive" LowVariationalCoupling(;
            tol = 0.0)
        @test_throws r"^ArgumentError: anderson must be a non-negative integer, not Bool" LowVariationalCoupling(;
            anderson = true)
        @test_throws r"^ArgumentError: anderson must be a non-negative integer, not Bool" LowVariationalCoupling(;
            anderson = false)
        @test_throws r"^ArgumentError: anderson must satisfy 0 ≤ anderson" LowVariationalCoupling(;
            anderson = -1)
        @test_throws r"^ArgumentError: anderson must satisfy 0 ≤ anderson" LowVariationalCoupling(;
            anderson = Int128(typemax(Int)) + 1)
        @test_throws r"^ArgumentError: diagnostics_every must be a non-negative integer, not Bool" LowVariationalCoupling(;
            diagnostics_every = true)
        @test_throws r"^ArgumentError: diagnostics_every must be a non-negative integer, not Bool" LowVariationalCoupling(;
            diagnostics_every = false)
        @test_throws r"^ArgumentError: diagnostics_every must satisfy 0 ≤ diagnostics_every" LowVariationalCoupling(;
            diagnostics_every = -1)
        @test_throws r"^ArgumentError: diagnostics_every must satisfy 0 ≤ diagnostics_every" LowVariationalCoupling(;
            diagnostics_every = Int128(typemax(Int)) + 1)

        @test_throws r"^ArgumentError: LowFlowMapAnsatz is an ansatz, not a method" integrate(
            prob_ld, a_u)
        @test_throws r"^ArgumentError: CoefficientRestriction cannot pair with a LowFlowMapAnsatz" integrate(
            prob_ld, SpaceTimeGalerkin(a_u, CoefficientRestriction()))

        a_f32 = LowFlowMapAnsatz(; ncells = 8, xspan = (0.0f0, Float32(4π)),
            vspan = (-6.0f0, 6.0f0), nparticles = 8)
        @test_throws r"^ArgumentError: problem element type Float64 does not match ansatz element type Float32$" integrate(
            prob_ld, SpaceTimeGalerkin(a_f32))
        a_badx = LowFlowMapAnsatz(; ncells = 8, xspan = (0.0, 2.0),
            vspan = (-6.0, 6.0), nparticles = 8)
        @test_throws r"^ArgumentError: problem xspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badx))
        a_badv = LowFlowMapAnsatz(; ncells = 8, xspan = xspan(prob_ld),
            vspan = (-4.0, 4.0), nparticles = 8)
        @test_throws r"^ArgumentError: problem vspan" integrate(
            prob_ld, SpaceTimeGalerkin(a_badv))

        prob_neg = LowVlasovProblem(;
            initial_distribution = (x, v, ::Any) -> -1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = (0.0, 2.0), vspan = (-2.0, 2.0))
        a_small = LowFlowMapAnsatz(; ncells = 6, xspan = (0.0, 2.0),
            vspan = (-2.0, 2.0), nparticles = (4, 4))
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(a_small))

        prob_zero = LowVlasovProblem(;
            initial_distribution = (x, v, ::Any) -> 0.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = (0.0, 2.0), vspan = (-2.0, 2.0))
        @test_throws r"^ArgumentError: initial_distribution integrates to zero" integrate(
            prob_zero, SpaceTimeGalerkin(a_small))

        prob_short = LowVlasovProblem(;
            initial_distribution = f0_ok,
            timespan = (0.0, 0.05), timestep = 0.2,
            xspan = (0.0, 2.0), vspan = (-2.0, 2.0))
        @test_throws r"^ArgumentError: timespan .* yield fewer than 1 step" integrate(
            prob_short, SpaceTimeGalerkin(a_small))
    end

    @testset "Strong nonlinear Landau damping: trapping rebound and invariants" begin
        prob = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 35.0), timestep = 0.1)
        ans = LowFlowMapAnsatz(;
            degree = 3, ncells = 24, xspan = xspan(prob), vspan = vspan(prob),
            nparticles = (64, 640))
        res = integrate(prob, SpaceTimeGalerkin(ans))

        # The converged Fourier reference at the test's times, from
        # `scripts/low_vlasov_references.jl reference landau`; the differences of its
        # refinements in dt, Nv and Nx are in the header of its file.
        ref = LOW_LANDAU_REFERENCE.electric_energy
        @test LOW_LANDAU_REFERENCE.timestep == timestep(prob)
        @test length(ref) == length(res.times)

        rel_err = norm(res.electric_energy .- ref) / norm(ref)
        idx_damp = findall(t -> 12.0 <= t <= 18.0, res.times)
        idx_reb = findall(t -> 24.0 <= t <= 35.0, res.times)
        trap_ref = maximum(ref[idx_reb])
        trap_low = maximum(res.electric_energy[idx_reb])
        trap_err = (trap_low - trap_ref) / trap_ref
        rebound_low = trap_low / maximum(res.electric_energy[idx_damp])

        dE = maximum(abs.(res.total_energy .- res.total_energy[1])) /
             abs(res.total_energy[1])
        dP = maximum(abs.(res.momentum .- res.momentum[1]))
        max_gauss = maximum(res.gauss_residual)

        @test res.converged
        @test res.max_iterations <= 10
        @test all(>=(0.0), res.weights)
        @test isapprox(sum(res.weights), xspan(prob)[2]; rtol = 8 * eps(Float64))
        # The bounds come from `scripts/low_vlasov_references.jl errors landau`. The trace error
        # is 1.08e-3 to 1.13e-3 on every grid of ≥ 480 velocity particles at h = 0.1: it is
        # temporal error, and the bound is about twice that. At h = 0.1 the rebound peak lies
        # 1.79 % below the reference on 768 × 1280 particles. This is the temporal error of
        # the midpoint: −1.63 %, −0.29 % and +0.04 % at h = 0.1, 0.05 and 0.025 on 128 × 640
        # particles. The other grids move it by at most 0.45 %, and the band is
        # −1.79 % ± 2 × 0.45 %. Explicit position Verlet, the midpoint without its h²/4 term,
        # is also of second order, but its peak lies 1.6 % above the reference.
        @test rel_err < 2e-3
        @test -2.68e-2 < trap_err < -0.9e-2
        @test rebound_low > 2.5
        @test dE < 1e-3
        # The scheme does not conserve momentum in general; the preset is symmetric under
        # (x, v) ↦ (-x, -v), and the quadrature grid with it, so the momentum stays zero.
        @test dP < 1e-12
        @test max_gauss < 1e-13
        @test all(x -> xspan(prob)[1] <= x <= xspan(prob)[2], res.positions)
        @test !all(iszero, res.phi_coeffs)
    end

    @testset "Nonlinear two-stream instability: saturation and invariants" begin
        prob = NonlinearVlasovPoisson.two_stream(;
            k = 0.5, alpha = 0.05, vmax = 6.0, timespan = (0.0, 25.0), timestep = 0.1)
        ans = LowFlowMapAnsatz(;
            degree = 3, ncells = 24, xspan = xspan(prob), vspan = vspan(prob),
            nparticles = (40, 64))
        res = integrate(prob, SpaceTimeGalerkin(ans))

        f0_ref(x, v) = (1.0 + 0.05 * cos(0.5 * x)) * (v^2) * exp(-0.5 * v^2) /
                       sqrt(2.0 * Float64(pi))
        ref = reference_nonlinear_vp(
            f0_ref, xspan(prob)[2], 6.0, 25.0, 0.1; Nx = 48, Nv = 96)

        rel_err = norm(res.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        sat_ref = maximum(ref.E_pot)
        sat_low = maximum(res.electric_energy)
        dE = maximum(abs.(res.total_energy .- res.total_energy[1])) /
             abs(res.total_energy[1])
        dP = maximum(abs.(res.momentum .- res.momentum[1]))
        max_gauss = maximum(res.gauss_residual)

        @test res.converged
        @test sat_ref > 0.5
        @test abs(sat_low - sat_ref) / sat_ref < 5e-2
        @test rel_err < 5e-2
        @test dE < 1e-3
        # Zero momentum by the (x, v) ↦ (-x, -v) symmetry of the preset, not by the scheme.
        @test dP < 1e-12
        @test max_gauss < 1e-13
    end

    @testset "Reference cases: one density with the preset, $name" for (name, preset) in (
        (:landau, NonlinearVlasovPoisson.landau_damping()),
        (:two_stream, NonlinearVlasovPoisson.two_stream()))
        # The largest value is 0.60 for `landau` and 0.31 for `two_stream`, so 1e-14 is 90 and
        # 180 ulp of it.
        case = LOW_REFERENCE_CASES[name]
        @test xspan(preset) == (0.0, 2π / case.k)
        @test vspan(preset) == (-case.vmax, case.vmax)
        for i in 0:7, j in 0:15

            x, v = i * π / 2, -6 + j * 0.75
            @test isapprox(case.f0(x, v, case.amplitude),
                preset.initial_distribution(x, v, parameters(preset)); atol = 1e-14, rtol = 0)
        end
    end

    @testset "Reference cases: linear growth rate, $name" for name in (
        :two_stream, :bump_on_tail)
        case = LOW_REFERENCE_CASES[name]
        # The dielectric function 1 - k⁻² ∫ F′(v)/(v - ω/k) dv. The trapezoidal rule converges
        # exponentially for Im ω > 0.
        F(v) = case.f0(0.0, v, 0.0)
        vs = range(-14.0, 14.0; length = 4001)
        integral(ω) = sum(derivative(F, v) / (v - ω / case.k) for v in vs) * step(vs)
        dielectric(ω) = 1 - integral(ω) / case.k^2
        @test abs(dielectric(case.omega)) < 1e-8
        # The control: a root whose growth rate is 1 % larger is no root.
        @test abs(dielectric(real(case.omega) + 1.01im * imag(case.omega))) > 1e-3

        # At this amplitude the run is linear up to t = 35, so ½ log E grows with Im ω once the
        # damped modes are gone.
        run = reference_nonlinear_vp((x, v) -> case.f0(x, v, 1e-5), 2π / case.k,
            case.vmax, 35.0, 0.1; Nx = 16, Nv = 128)
        idx = findall(t -> 24.95 < t < 35.05, run.ts)
        fit = [ones(length(idx)) run.ts[idx]] \ (log.(run.E_pot[idx]) ./ 2)
        @test isapprox(fit[2], imag(case.omega); rtol = 1e-2)
    end

    @testset "Stored reference traces: $name" for (name, stored) in (
        (:landau, LOW_LANDAU_REFERENCE), (:two_stream, LOW_TWO_STREAM_REFERENCE),
        (:bump_on_tail, LOW_BUMP_ON_TAIL_REFERENCE))
        case = LOW_REFERENCE_CASES[name]
        @test stored.timestep == 0.1
        @test stored.grid == case.grid
        @test length(stored.electric_energy) == round(Int, case.tend / 0.1) + 1
        @test keys(stored.refinement) == (:dt, :Nv, :Nx)
        for d in stored.refinement
            @test keys(d) == (:coarse, :fine)
            @test all(p -> keys(p) == (:trace, :deviation, :peak), d)
            @test d.fine.trace <= d.coarse.trace
            @test d.fine.trace < 1e-2
            @test d.fine.deviation < 1e-2
            @test abs(d.fine.peak) < 1e-2
        end

        # The field energy of the density 1 + α cos(k x) on one period; the cut of the velocity
        # interval at 6 removes 1.5e-7 of it for the two streams.
        @test isapprox(stored.electric_energy[1],
            π * case.amplitude^2 / (2 * case.k^3); rtol = 1e-6)

        # The header states the parameters of the case, so a changed case needs a new trace.
        file = joinpath(@__DIR__, "..", "helpers", "low_$(name)_reference.jl")
        lines = readlines(file)
        @test any(
            endswith("amplitude $(case.amplitude), k = $(case.k) and vmax = $(case.vmax)"),
            lines)
        @test any(contains("peak on t ∈ [$(join(case.window, ", "))]."), lines)

        # The header prints the same table, with one digit after the point.
        header = filter(contains(r"^# +(dt|Nv|Nx) "), lines)
        @test length(header) == 3
        for (line, (direction, d)) in zip(header, pairs(stored.refinement))
            words = split(line)
            @test words[2] == string(direction)
            printed = parse.(Float64, words[3:end])
            entries = [values(d.coarse)...; values(d.fine)...]
            @test length(printed) == length(entries)
            @test all(isapprox.(printed, entries; rtol = 0.06))
        end
    end

    @testset "Low slab against the stored trace: $name" for (name, stored, band) in (
        (:two_stream, LOW_TWO_STREAM_REFERENCE, (-6.0e-4, 0.0)),
        (:bump_on_tail, LOW_BUMP_ON_TAIL_REFERENCE, (-6.5e-4, 0.0)))
        case = LOW_REFERENCE_CASES[name]
        ref = stored.electric_energy
        xs, vs = (0.0, 2π / case.k), (-case.vmax, case.vmax)
        prob = LowVlasovProblem(;
            initial_distribution = (x, v, ::Any) -> case.f0(x, v, case.amplitude),
            timespan = (0.0, case.tend), timestep = stored.timestep, xspan = xs, vspan = vs)
        ans = LowFlowMapAnsatz(; degree = 3, ncells = 24, xspan = xs, vspan = vs,
            nparticles = (64, 640))
        res = integrate(prob, SpaceTimeGalerkin(ans))
        @test res.converged
        @test length(res.electric_energy) == length(ref)
        # The trace error is 9.6e-3 for `two_stream` and 5.6e-3 for `bump_on_tail`.
        @test norm(res.electric_energy .- ref) / norm(ref) < 2e-2
        # The peak lies 2.5e-4 and 4.0e-4 below the reference. Explicit position Verlet, the
        # midpoint without its h²/4 term, has its peak 1.09e-3 and 9.1e-4 below it, outside the
        # band, while its trace error is smaller than that of the midpoint. So the band of the
        # peak, and not the bound on the trace, tells the two schemes apart.
        idx = findall(t -> case.window[1] <= t <= case.window[2], res.times)
        peak_err = (maximum(res.electric_energy[idx]) - maximum(ref[idx])) /
                   maximum(ref[idx])
        @test band[1] < peak_err < band[2]
    end

    @testset "4-level temporal order-2 convergence" begin
        dts = (0.4, 0.2, 0.1, 0.05)
        mkprob(h) = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 4.0), timestep = h)
        ans = LowFlowMapAnsatz(;
            degree = 3, ncells = 16, xspan = xspan(mkprob(0.1)), vspan = (-6.0, 6.0),
            nparticles = (24, 32))
        meth = SpaceTimeGalerkin(ans)
        ref_fine = integrate(mkprob(0.01), meth)
        errs = [abs(integrate(mkprob(hc), meth).electric_energy[end] -
                    ref_fine.electric_energy[end]) / ref_fine.electric_energy[1]
                for hc in dts]
        orders = [log2(errs[i] / errs[i + 1]) for i in 1:3]
        @test all(o -> 1.85 < o < 2.15, orders)
    end

    @testset "GeneralMesh, shifted xspan, degree 2, and unconverged status" begin
        k = 0.5
        L = 2.0 * Float64(pi) / k
        x_a = -1.5
        x_b = x_a + L
        # Non-uniform periodic spatial mesh on shifted domain [x_a, x_b]
        u = range(0.0, 1.0; length = 17)
        breaks = [x_a + L * (t + 0.04 * sin(2.0 * Float64(pi) * t)) for t in u]
        breaks[1] = x_a
        breaks[end] = x_b
        xm = GeneralMesh(breaks)

        # Asymmetric drifting perturbation so total momentum is nonzero
        f0_asym(x, v, p) = (1.0 + 0.2 * cos(p.k * (x - x_a)) +
                            0.1 * sin(2.0 * p.k * (x - x_a))) *
                           exp(-0.5 * (v - 0.3)^2) / sqrt(2.0 * Float64(pi))
        prob = LowVlasovProblem(;
            initial_distribution = f0_asym, params = (k = k,),
            timespan = (0.0, 2.0), timestep = 0.1,
            xspan = (x_a, x_b), vspan = (-6.0, 6.0))
        ans = LowFlowMapAnsatz(; degree = 2, xmesh = xm, vspan = (-6.0, 6.0),
            nparticles = (24, 32))
        res = integrate(prob, SpaceTimeGalerkin(ans))
        @test res.converged
        @test maximum(res.gauss_residual) < 1e-13
        @test abs(res.momentum[1]) > 1.0
        @test maximum(abs.(res.total_energy .- res.total_energy[1])) /
              abs(res.total_energy[1]) < 5e-3
        @test all(x -> x_a <= x <= x_b, res.positions)

        # Tight cap triggers converged == false cleanly
        res_cap = integrate(prob,
            SpaceTimeGalerkin(ans, LowVariationalCoupling(; tol = 1e-15, max_iterations = 1)))
        @test !res_cap.converged
        @test res_cap.max_iterations == 1
    end

    @testset "Default tolerance far from the origin" begin
        # The same Landau problem on [s, s + 4π]: one ulp of a position there exceeds the
        # default tolerance 100 eps(T), which an absolute test on positions never meets.
        f0_s(x, v, p) = (1 + p.α * cos(p.k * (x - p.s))) * exp(-v^2 / 2) /
                        sqrt(2 * oftype(x, π))
        function shifted_run(s::T, scheme) where {T}
            L = T(4) * T(π)
            prob = LowVlasovProblem(; initial_distribution = f0_s,
                params = (s = s, k = T(0.5), α = T(0.5)), timespan = (zero(T), T(2)),
                timestep = T(0.1), xspan = (s, s + L), vspan = (-T(6), T(6)))
            ans = LowFlowMapAnsatz(; degree = 3, ncells = 16, xspan = (s, s + L),
                vspan = (-T(6), T(6)), nparticles = (24, 32))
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

    @testset "Float32 precision, inference, and JET" begin
        prob32 = NonlinearVlasovPoisson.landau_damping(;
            T = Float32, k = 0.5f0, alpha = 0.5f0, vmax = 6.0f0,
            timespan = (0.0f0, 4.0f0), timestep = 0.1f0)
        ans32 = LowFlowMapAnsatz(;
            degree = 3, ncells = 16, xspan = xspan(prob32), vspan = vspan(prob32),
            nparticles = (24, 32))
        meth32 = SpaceTimeGalerkin(ans32)
        res32 = @inferred integrate(prob32, meth32)

        @test eltype(res32.times) === Float32
        @test eltype(res32.electric_energy) === Float32
        @test eltype(res32.total_energy) === Float32
        @test eltype(res32.positions) === Float32
        @test eltype(res32.phi_coeffs) === Float32
        @test res32.converged
        @test maximum(res32.gauss_residual) < 1.0f-5
        # Zero momentum by the (x, v) ↦ (-x, -v) symmetry of the preset, not by the scheme.
        @test maximum(abs.(res32.momentum .- res32.momentum[1])) < 1.0f-4
        @test maximum(abs.(res32.total_energy .- res32.total_energy[1])) /
              abs(res32.total_energy[1]) < 2.0f-3

        prob64 = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 1.0), timestep = 0.1)
        ans64 = LowFlowMapAnsatz(;
            degree = 3, ncells = 12, xspan = xspan(prob64), vspan = vspan(prob64),
            nparticles = (16, 20))
        meth64 = SpaceTimeGalerkin(ans64)
        res64 = @inferred integrate(prob64, meth64)
        @test res64.converged

        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            rep = JET.report_opt(M._integrate_low,
                (typeof(prob64), typeof(ans64), typeof(coupling(meth64)));
                target_modules = (M,))
            @test isempty(JET.get_reports(rep))
        end
    end

    @testset "Energy-conserving scheme: machine-precision energy on Landau, two-stream, and GeneralMesh" begin
        prob_ld = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 10.0), timestep = 0.25)
        ans_ld = LowFlowMapAnsatz(;
            degree = 3, ncells = 16, xspan = xspan(prob_ld), vspan = vspan(prob_ld),
            nparticles = (24, 32))
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        res_ec = @inferred integrate(prob_ld, SpaceTimeGalerkin(ans_ld, c_ec))
        dE_ec = maximum(abs.(res_ec.total_energy .- res_ec.total_energy[1])) /
                abs(res_ec.total_energy[1])
        @test res_ec.converged
        @test dE_ec < 1e-13
        @test maximum(res_ec.gauss_residual) < 1e-13
        @test maximum(abs.(res_ec.momentum .- res_ec.momentum[1])) < 1e-12

        # 4-level temporal order-2 convergence for :energy_conserving
        dts = (0.4, 0.2, 0.1, 0.05)
        mkprob(h) = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 4.0), timestep = h)
        meth_ec = SpaceTimeGalerkin(ans_ld, c_ec)
        ref_ec = integrate(mkprob(0.01), meth_ec)
        errs_ec = [abs(integrate(mkprob(hc), meth_ec).electric_energy[end] -
                       ref_ec.electric_energy[end]) / ref_ec.electric_energy[1]
                   for hc in dts]
        ords_ec = [log2(errs_ec[i] / errs_ec[i + 1]) for i in 1:3]
        @test all(o -> 1.85 < o < 2.15, ords_ec)

        # Asymmetric drifting plasma on non-uniform GeneralMesh + shifted xspan + degree 2
        k = 0.5
        L = 2.0 * Float64(pi) / k
        x_a = -1.2
        x_b = x_a + L
        u = range(0.0, 1.0; length = 15)
        breaks = [x_a + L * (t + 0.04 * sin(2.0 * Float64(pi) * t)) for t in u]
        breaks[1] = x_a
        breaks[end] = x_b
        xm = GeneralMesh(breaks)
        f0_asym(x, v, p) = (1.0 + 0.25 * cos(p.k * (x - x_a)) +
                            0.12 * sin(2.0 * p.k * (x - x_a))) *
                           exp(-0.5 * (v - 0.35)^2) / sqrt(2.0 * Float64(pi))
        prob_asym = LowVlasovProblem(;
            initial_distribution = f0_asym, params = (k = k,),
            timespan = (0.0, 4.0), timestep = 0.25,
            xspan = (x_a, x_b), vspan = (-6.0, 6.0))
        ans_asym = LowFlowMapAnsatz(; degree = 2, xmesh = xm, vspan = (-6.0, 6.0),
            nparticles = (20, 28))
        res_asym = integrate(prob_asym, SpaceTimeGalerkin(ans_asym, c_ec))
        dE_asym = maximum(abs.(res_asym.total_energy .- res_asym.total_energy[1])) /
                  abs(res_asym.total_energy[1])
        @test res_asym.converged
        @test dE_asym < 1e-13
        @test maximum(res_asym.gauss_residual) < 1e-13
        @test abs(res_asym.momentum[1]) > 1.0

        # Float32 energy conservation & exact zero-displacement cell-split branch
        prob32 = NonlinearVlasovPoisson.two_stream(;
            T = Float32, k = 0.5f0, alpha = 0.05f0, vmax = 6.0f0,
            timespan = (0.0f0, 2.0f0), timestep = 0.2f0)
        ans32 = LowFlowMapAnsatz(;
            degree = 3, ncells = 12, xspan = xspan(prob32), vspan = vspan(prob32),
            nparticles = (16, 24))
        res32 = @inferred integrate(prob32, SpaceTimeGalerkin(ans32, c_ec))
        @test eltype(res32.total_energy) === Float32
        @test res32.converged
        @test maximum(abs.(res32.total_energy .- res32.total_energy[1])) /
              abs(res32.total_energy[1]) < 1.0f-5
        @test maximum(res32.gauss_residual) < 1.0f-5
        # Stationary-particle branch (span <= tol in _low_eval_cellsplit_avg!)
        prob_zero_v = LowVlasovProblem(;
            initial_distribution = (x, v, ::Any) -> 1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = (0.0, 2.0), vspan = (-1.0, 1.0))
        ans_zv = LowFlowMapAnsatz(; ncells = 6, xspan = (0.0, 2.0),
            vspan = (-1.0, 1.0), nparticles = (6, 3))
        res_zv = integrate(prob_zero_v, SpaceTimeGalerkin(ans_zv, c_ec))
        @test res_zv.converged
        @test maximum(res_zv.gauss_residual) < 1e-13

        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            rep_ec = JET.report_opt(M._integrate_low,
                (typeof(prob_ld), typeof(ans_ld), typeof(c_ec));
                target_modules = (M,))
            @test isempty(JET.get_reports(rep_ec))
        end
    end

    @testset "Gauss-4 symplectic scheme: 4-level order-4 convergence and Float32" begin
        dts = (0.4, 0.2, 0.1, 0.05)
        mkprob(h) = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 4.0), timestep = h)
        # Degree-6 periodic B-splines ensure E = -∂ₓϕ ∈ C⁴ so Gauss-4 attains full order 4
        ans_d6 = LowFlowMapAnsatz(;
            degree = 6, ncells = 16, xspan = xspan(mkprob(0.1)), vspan = (-6.0, 6.0),
            nparticles = (24, 32))
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)
        meth_g4 = SpaceTimeGalerkin(ans_d6, c_g4)
        ref_g4 = @inferred integrate(mkprob(0.01), meth_g4)
        runs_g4 = [integrate(mkprob(hc), meth_g4) for hc in dts]
        errs_g4 = [abs(r.electric_energy[end] - ref_g4.electric_energy[end]) /
                   ref_g4.electric_energy[1] for r in runs_g4]
        ords_g4 = [log2(errs_g4[i] / errs_g4[i + 1]) for i in 1:3]

        r_mid_fine = integrate(mkprob(0.05), SpaceTimeGalerkin(ans_d6))
        dE_mid = maximum(abs.(r_mid_fine.total_energy .- r_mid_fine.total_energy[1])) /
                 abs(r_mid_fine.total_energy[1])
        dE_g4 = maximum(abs.(runs_g4[end].total_energy .- runs_g4[end].total_energy[1])) /
                abs(runs_g4[end].total_energy[1])

        @test all(r -> r.converged, runs_g4)
        @test all(o -> 3.85 < o < 4.15, ords_g4)
        @test dE_g4 < 1e-3 * dE_mid
        @test maximum(runs_g4[end].gauss_residual) < 1e-13
        @test maximum(abs.(runs_g4[end].momentum .- runs_g4[end].momentum[1])) < 1e-12

        prob32 = NonlinearVlasovPoisson.landau_damping(;
            T = Float32, k = 0.5f0, alpha = 0.5f0, vmax = 6.0f0,
            timespan = (0.0f0, 2.0f0), timestep = 0.1f0)
        ans32 = LowFlowMapAnsatz(;
            degree = 4, ncells = 12, xspan = xspan(prob32), vspan = vspan(prob32),
            nparticles = (16, 20))
        res32 = @inferred integrate(prob32, SpaceTimeGalerkin(ans32, c_g4))
        @test eltype(res32.electric_energy) === Float32
        @test res32.converged
        @test maximum(res32.gauss_residual) < 1.0f-5

        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            rep_g4 = JET.report_opt(M._integrate_low,
                (typeof(mkprob(0.1)), typeof(ans_d6), typeof(c_g4));
                target_modules = (M,))
            @test isempty(JET.get_reports(rep_g4))
        end
    end

    @testset "Halton QMC seeding and core-concentrated velocity stretch" begin
        prob = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.5, vmax = 6.0, timespan = (0.0, 20.0), timestep = 0.1)
        f0_ref(x, v) = (1.0 + 0.5 * cos(0.5 * x)) * exp(-0.5 * v^2) /
                       sqrt(2.0 * Float64(pi))
        ref = reference_nonlinear_vp(
            f0_ref, xspan(prob)[2], 6.0, 20.0, 0.1; Nx = 32, Nv = 64)

        ans_h = LowFlowMapAnsatz(;
            degree = 3, ncells = 20, xspan = xspan(prob), vspan = vspan(prob),
            nparticles = 3072, seeding = :halton, velocity_stretch = 2.2)
        c_ec = LowVariationalCoupling(; scheme = :energy_conserving)
        res_h = @inferred integrate(prob, SpaceTimeGalerkin(ans_h, c_ec))
        rel_err = norm(res_h.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        dE = maximum(abs.(res_h.total_energy .- res_h.total_energy[1])) /
             abs(res_h.total_energy[1])

        @test res_h.converged
        @test length(res_h.weights) == 3072
        @test all(>=(0.0), res_h.weights)
        @test rel_err < 2.5e-2
        @test dE < 1e-13
        @test maximum(abs.(res_h.momentum .- res_h.momentum[1])) < 1e-12
        @test maximum(res_h.gauss_residual) < 1e-13

        # Also exercise unstretched :halton tuple nparticles + negative f0 guard on :halton
        ans_h_plain = LowFlowMapAnsatz(;
            degree = 3, ncells = 12, xspan = xspan(prob), vspan = vspan(prob),
            nparticles = (16, 20), seeding = :halton)
        res_hp = integrate(
            NonlinearVlasovPoisson.landau_damping(; timespan = (0.0, 1.0), timestep = 0.1),
            SpaceTimeGalerkin(ans_h_plain))
        @test res_hp.converged
        @test length(res_hp.weights) == 320
        @test maximum(abs.(res_hp.momentum .- res_hp.momentum[1])) < 1e-12

        prob_neg = LowVlasovProblem(;
            initial_distribution = (x, v, ::Any) -> v > 0 ? 1.0 : -1.0,
            timespan = (0.0, 0.2), timestep = 0.1,
            xspan = (0.0, 2.0), vspan = (-2.0, 2.0))
        ans_neg_h = LowFlowMapAnsatz(; ncells = 6, xspan = (0.0, 2.0),
            vspan = (-2.0, 2.0), nparticles = 8, seeding = :halton)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative" integrate(
            prob_neg, SpaceTimeGalerkin(ans_neg_h))

        # Second velocity moment 2 E_kin / L of a Maxwellian truncated to [-6, 6], whose exact
        # value is 1 - 12 φ(6) up to a relative 2e-9, on the stretched tensor and Halton paths.
        maxw(x, v, ::Any) = exp(-v^2 / 2) / sqrt(2 * oftype(v, π))
        function seeded(::Type{T}, seeding, np) where {T}
            L = T(4) * T(π)
            prob = LowVlasovProblem(; initial_distribution = maxw,
                timespan = (zero(T), T(0.1)), timestep = T(0.1), xspan = (zero(T), L),
                vspan = (-T(6), T(6)))
            ans = LowFlowMapAnsatz(; degree = 3, ncells = 8, xspan = (zero(T), L),
                vspan = (-T(6), T(6)), nparticles = np, seeding,
                velocity_stretch = T(2.2))
            return integrate(prob, SpaceTimeGalerkin(ans)), L
        end
        m2_ref = 1 - 12 * exp(-18.0) / sqrt(2 * Float64(pi))
        # Midpoint rule in the stretched coordinate on an integrand whose ends vanish to all
        # orders: measured 1.6e-8 relative at 64 velocity markers.
        res_t, L_t = seeded(Float64, :tensor, (4, 64))
        @test isapprox(sum(res_t.weights), L_t; rtol = 8 * eps(Float64))
        @test isapprox(2 * res_t.kinetic_energy[1] / L_t, m2_ref; rtol = 1e-6)
        # Halton in Float32: the quasi-Monte Carlo error sits below log(N)² / N.
        res_h32, L_h32 = seeded(Float32, :halton, 4096)
        @test eltype(res_h32.weights) === Float32
        @test res_h32.converged
        @test isapprox(sum(res_h32.weights), L_h32; rtol = 8 * eps(Float32))
        @test isapprox(2 * res_h32.kinetic_energy[1] / L_h32, m2_ref;
            rtol = log(4096)^2 / 4096)
    end

    @testset "Gated Gauss residual in 1D1V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping(;
            T, k = T(0.5), alpha = T(0.5), vmax = T(6),
            timespan = (zero(T), T(0.4)), timestep = T(0.1))
        ans = LowFlowMapAnsatz(; degree = 3, ncells = 8, xspan = xspan(prob),
            vspan = vspan(prob), nparticles = (8, 8))
        xq = ans.xquadrature
        xbasis = ans.xbasis
        Φx1 = Matrix{T}(basis_values(xq, 1))
        wx = quadrature_weights(xq)
        Kx = Matrix{T}(Symmetric(Φx1 * Diagonal(wx) * Φx1'))
        bx_one = Vector{T}(basis_integrals(xq))
        nx = nbasis(xbasis)
        K_aug = [Kx bx_one; bx_one' zero(T)]
        F_poisson = bunchkaufman(Symmetric(K_aug))
        X, _, w = M._seed_low_particles(prob, ans)

        function indep_gauss_1d(phi_vec, X_vec, w_vec)
            rho = zeros(T, nx)
            bv = zeros(T, degree(xbasis) + 1)
            for p in eachindex(X_vec, w_vec)
                j0 = evaluate_all!(bv, xbasis, X_vec[p])
                wp = w_vec[p]
                for k in 0:degree(xbasis)
                    rho[basis_index(xbasis, j0 + k)] += wp * bv[k + 1]
                end
            end
            rhs = bx_one .- rho
            return maximum(abs, Kx * phi_vec .- rhs), maximum(abs, rhs)
        end

        phi_t = zeros(T, nx)
        phi_f = zeros(T, nx)
        rho_buf = zeros(T, nx)
        rhs_aug = zeros(T, nx + 1)
        kphi_buf = zeros(T, nx)
        b_vals = zeros(T, degree(xbasis) + 1)

        ep_t, g_t = M._low_deposit_and_poisson!(
            phi_t, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson, X, w; compute_residual = true)
        ep_f, g_f = M._low_deposit_and_poisson!(
            phi_f, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson, X, w; compute_residual = false)
        g_ind, rhs_scale = indep_gauss_1d(phi_t, X, w)

        @test ep_t isa T && g_t isa T
        @test ep_f isa T && g_f isa T
        @test ep_t > zero(T)
        @test ep_f == zero(T)
        @test g_f == zero(T)
        @test isapprox(phi_f, phi_t; rtol = 8 * eps(T), atol = 8 * eps(T))
        @test abs(g_t - g_ind) <= 8 * eps(T) * max(rhs_scale, one(T))

        # Perturbed Poisson operator yields an O(1) residual caught only when computed
        F_poisson_bad = bunchkaufman(Symmetric([T(1.1) .* Kx bx_one; bx_one' zero(T)]))
        ep_bt, g_bt = M._low_deposit_and_poisson!(
            phi_t, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson_bad, X, w; compute_residual = true)
        ep_bf, g_bf = M._low_deposit_and_poisson!(
            phi_f, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson_bad, X, w; compute_residual = false)
        g_bind, _ = indep_gauss_1d(phi_t, X, w)
        @test g_bind > T(1e-3)
        @test isapprox(g_bt, g_bind; rtol = 8 * eps(T))
        @test g_bf == zero(T)
        @test ep_bf == zero(T)
        @test ep_bt > zero(T)

        # Edge inputs with compute_residual = false: empty, 1-particle scales, -0, NaN
        ep_e, g_e = M._low_deposit_and_poisson!(
            phi_f, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson, T[], T[]; compute_residual = false)
        @test ep_e === zero(T) && g_e === zero(T) && all(isfinite, phi_f)
        for s in (T(3e8), T(3e-8), -zero(T))
            ep_s, g_s = M._low_deposit_and_poisson!(
                phi_f, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
                F_poisson, T[one(T)], T[s]; compute_residual = false)
            @test ep_s === zero(T) && g_s === zero(T) && all(isfinite, phi_f)
        end
        ep_n, g_n = M._low_deposit_and_poisson!(
            phi_f, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one,
            F_poisson, T[one(T)], T[T(NaN)]; compute_residual = false)
        @test ep_n === zero(T) && g_n === zero(T) && all(isnan, phi_f)

        # Perturbed-Poisson 2-particle bunching fixtures isolating every step diagnostic call:
        # two particles with opposite velocities ±v cross at xc at target time t_star, making
        # the target stage/post-step residual strictly larger than all other calls in the step.
        L_b = T(2) * T(π)
        h_b = T(0.2)
        v_b = T(12)
        xc_b = T(π)
        ans_b = LowFlowMapAnsatz(; degree = 2, ncells = 5, xspan = (zero(T), L_b),
            vspan = (-T(20), T(20)), nparticles = (4, 4))
        xb_b = ans_b.xbasis
        xq_b = ans_b.xquadrature
        nx_b = nbasis(xb_b)
        Φ1_b = Matrix{T}(basis_values(xq_b, 1))
        Kx_b = Matrix{T}(Symmetric(Φ1_b * Diagonal(quadrature_weights(xq_b)) * Φ1_b'))
        bx1_b = Vector{T}(basis_integrals(xq_b))
        F_bad_b = bunchkaufman(Symmetric([T(1.1) .* Kx_b bx1_b; bx1_b' zero(T)]))
        w_b = T[L_b / T(2), L_b / T(2)]
        breaks_b = collect(T, range(zero(T), L_b; length = nx_b + 1))
        s3 = sqrt(T(3))
        c1_b = T(0.5) - s3 / T(6)
        c2_b = T(0.5) + s3 / T(6)
        # Two-point Gauss–Legendre rule on [-1, 1], the reference rule of the production stepper
        gl_xi_b = T[-one(T) / s3, one(T) / s3]
        gl_w_b = T[one(T), one(T)]

        function indep_gauss_1d_b(phi_v, X_v, w_v)
            rho_l = zeros(T, nx_b)
            bv_l = zeros(T, degree(xb_b) + 1)
            for p in eachindex(X_v, w_v)
                j0 = evaluate_all!(bv_l, xb_b, X_v[p])
                wp = w_v[p]
                for k in 0:degree(xb_b)
                    rho_l[basis_index(xb_b, j0 + k)] += wp * bv_l[k + 1]
                end
            end
            return maximum(abs, Kx_b * phi_v .- (bx1_b .- rho_l))
        end

        # Midpoint stage (X_bar) and post-step (X)
        for (tag, tstar) in ((:mid, T(0.5) * h_b), (:post, h_b))
            Xb_p = T[mod(xc_b - v_b * tstar, L_b), mod(xc_b + v_b * tstar, L_b)]
            Vb_p = T[v_b, -v_b]
            X_bar = similar(Xb_p)
            dphi_bar = similar(Xb_p)
            phi_b = zeros(T, nx_b)
            rho_b = zeros(T, nx_b)
            rhs_b = zeros(T, nx_b + 1)
            kphi_b = zeros(T, nx_b)
            bv_b = zeros(T, degree(xb_b) + 1)
            dv_b = zeros(T, degree(xb_b) + 1)
            _, _, _, sg, _, cv = M._low_step!(
                Xb_p, Vb_p, X_bar, dphi_bar, phi_b, rho_b, rhs_b, kphi_b, bv_b, dv_b,
                xb_b, Kx_b, bx1_b, F_bad_b, w_b, zero(T), L_b, h_b, T(100) * eps(T), 40)
            phi_mid = zeros(T, nx_b)
            M._low_deposit_and_poisson!(
                phi_mid, rho_b, rhs_b, kphi_b, bv_b, xb_b, Kx_b, bx1_b, F_bad_b, X_bar, w_b;
                compute_residual = false)
            g_mid = indep_gauss_1d_b(phi_mid, X_bar, w_b)
            g_post = indep_gauss_1d_b(phi_b, Xb_p, w_b)
            @test cv
            if tag === :mid
                @test g_mid > T(1e-2) && g_mid > T(1.2) * g_post
                @test isapprox(sg, g_mid; rtol = 8 * eps(T))
            else
                @test g_post > T(1e-2) && g_post > T(1.2) * g_mid
                @test isapprox(sg, g_post; rtol = 8 * eps(T))
            end
        end

        # Energy-conserving post-convergence (X1)
        let
            Xe = T[mod(xc_b - v_b * h_b, L_b), mod(xc_b + v_b * h_b, L_b)]
            Ve = T[v_b, -v_b]
            X1e = similar(Xe)
            F_avg = similar(Xe)
            phi0_e = zeros(T, nx_b)
            phi1_e = zeros(T, nx_b)
            phi_avg_e = zeros(T, nx_b)
            rho_b = zeros(T, nx_b)
            rhs_b = zeros(T, nx_b + 1)
            kphi_b = zeros(T, nx_b)
            bv_b = zeros(T, degree(xb_b) + 1)
            dv_b = zeros(T, degree(xb_b) + 1)
            M._low_deposit_and_poisson!(
                phi0_e, rho_b, rhs_b, kphi_b, bv_b, xb_b, Kx_b, bx1_b, F_bad_b, Xe, w_b;
                compute_residual = false)
            _, _, _, sg_e, _, cv_e = M._low_step_energy_conserving!(
                Xe, Ve, X1e, F_avg, phi0_e, phi1_e, phi_avg_e, rho_b, rhs_b, kphi_b,
                bv_b, dv_b, xb_b, breaks_b, gl_xi_b, gl_w_b, Kx_b, bx1_b, F_bad_b, w_b,
                zero(T), L_b, L_b, h_b, T(100) * eps(T), 40)
            g_ec = indep_gauss_1d_b(phi0_e, Xe, w_b)
            @test cv_e && g_ec > T(1e-2)
            @test isapprox(sg_e, g_ec; rtol = 8 * eps(T))
        end

        # Gauss-4 stage 1 (X1), stage 2 (X2), and post-step (X)
        for (tag, tstar) in ((:g1, c1_b * h_b), (:g2, c2_b * h_b), (:post, h_b))
            Xg = T[mod(xc_b - v_b * tstar, L_b), mod(xc_b + v_b * tstar, L_b)]
            Vg = T[v_b, -v_b]
            X1g, X2g, d1g, d2g = similar(Xg), similar(Xg), similar(Xg), similar(Xg)
            phi_g, phi1_g, phi2_g = zeros(T, nx_b), zeros(T, nx_b), zeros(T, nx_b)
            rho_b = zeros(T, nx_b)
            rhs_b = zeros(T, nx_b + 1)
            kphi_b = zeros(T, nx_b)
            bv_b = zeros(T, degree(xb_b) + 1)
            dv_b = zeros(T, degree(xb_b) + 1)
            _, _, _, sg_g, _, cv_g = M._low_step_gauss4!(
                Xg, Vg, X1g, X2g, d1g, d2g, phi_g, phi1_g, phi2_g,
                rho_b, rhs_b, kphi_b, bv_b, dv_b, xb_b, Kx_b, bx1_b, F_bad_b, w_b,
                zero(T), L_b, h_b, T(100) * eps(T), 40)
            g1_v = indep_gauss_1d_b(phi1_g, X1g, w_b)
            g2_v = indep_gauss_1d_b(phi2_g, X2g, w_b)
            gp_v = indep_gauss_1d_b(phi_g, Xg, w_b)
            @test cv_g
            if tag === :g1
                @test g1_v > T(1e-2) && g1_v > T(1.1) * max(g2_v, gp_v)
                @test isapprox(sg_g, g1_v; rtol = 8 * eps(T))
            elseif tag === :g2
                @test g2_v > T(1e-2) && g2_v > T(1.1) * max(g1_v, gp_v)
                @test isapprox(sg_g, g2_v; rtol = 8 * eps(T))
            else
                @test gp_v > T(1e-2) && gp_v > T(1.1) * max(g1_v, g2_v)
                @test isapprox(sg_g, gp_v; rtol = 8 * eps(T))
            end
        end

        po_spec = M._build_low1d_poisson(ans)
        phi_spec_0 = zeros(T, nx)
        _, g_t_spec = M._low_deposit_and_poisson!(
            phi_spec_0, rho_buf, b_vals, xbasis, po_spec, X, w; compute_residual = true)
        for sc in (:midpoint, :energy_conserving, :gauss4)
            res = integrate(prob, SpaceTimeGalerkin(ans, LowVariationalCoupling(;
                scheme = sc)))
            @test eltype(res.gauss_residual) === T
            @test eltype(res.electric_energy) === T
            @test res.converged
            @test all(isfinite, res.gauss_residual)
            @test all(>(zero(T)), res.gauss_residual)
            @test isapprox(res.gauss_residual[1], g_t_spec; rtol = 8 * eps(T))
            g_post, scale_post = indep_gauss_1d(res.phi_coeffs, res.positions, res.weights)
            tol_g = 32 * eps(T) * max(scale_post, one(T))
            if sc === :energy_conserving
                @test abs(res.gauss_residual[end] - g_post) <= tol_g
            else
                @test res.gauss_residual[end] >= g_post - tol_g
            end
        end
    end

    @testset "SpectralOperator 1D Poisson vs dense, allocations, and fallbacks" begin
        @testset "Spectral vs dense, $T, n=$n, d=$d" for T in (Float32, Float64),
            (n, d) in ((4, 3), (6, 5), (7, 3), (8, 3))

            prob = NonlinearVlasovPoisson.landau_damping(;
                T, k = T(0.5), alpha = T(0.5), vmax = T(6),
                timespan = (zero(T), T(0.2)), timestep = T(0.1))
            ans = LowFlowMapAnsatz(; degree = d, ncells = n, xspan = xspan(prob),
                vspan = vspan(prob), nparticles = (12, 16))
            po_s = M._build_low1d_poisson(ans)
            @test po_s isa M._Low1DSpectralPoisson{T}
            @test po_s.op_inv isa SpectralOperator{T, 1}
            @test po_s.op_fwd isa SpectralOperator{T, 1}

            xq = ans.xquadrature
            xbasis = ans.xbasis
            Φx1 = Matrix{T}(basis_values(xq, 1))
            Kx = Matrix{T}(Symmetric(Φx1 * Diagonal(quadrature_weights(xq)) * Φx1'))
            bx_one = Vector{T}(basis_integrals(xq))
            F_bk = bunchkaufman(Symmetric([Kx bx_one; bx_one' zero(T)]))
            X, _, w = M._seed_low_particles(prob, ans)

            phi_d, phi_s = zeros(T, n), zeros(T, n)
            rho_buf = zeros(T, n)
            rhs_aug = zeros(T, n + 1)
            kphi_buf = zeros(T, n)
            b_vals = zeros(T, d + 1)
            ep_d, g_d = M._low_deposit_and_poisson!(
                phi_d, rho_buf, rhs_aug, kphi_buf, b_vals, xbasis, Kx, bx_one, F_bk, X, w;
                compute_residual = true)
            ep_s, g_s = M._low_deposit_and_poisson!(
                phi_s, rho_buf, b_vals, xbasis, po_s, X, w; compute_residual = true)

            @test eltype(phi_s) === T && ep_s isa T && g_s isa T
            @test all(isfinite, phi_s) && isfinite(ep_s) && isfinite(g_s)
            @test norm(phi_s .- phi_d) <= 32 * eps(T) * max(norm(phi_d), one(T))
            @test abs(ep_s - ep_d) <= 32 * eps(T) * max(abs(ep_d), one(T))
            rhs_scale = maximum(abs, po_s.rhs_buf)
            @test g_s <= 32 * eps(T) * max(rhs_scale, one(T))
            @test abs(g_s - g_d) <= 32 * eps(T) * max(rhs_scale, one(T))

            # compute_residual = false returns (0, 0) and matches phi_s
            phi_sf = zeros(T, n)
            ep_sf, g_sf = M._low_deposit_and_poisson!(
                phi_sf, rho_buf, b_vals, xbasis, po_s, X, w; compute_residual = false)
            @test ep_sf === zero(T) && g_sf === zero(T)
            @test isapprox(phi_sf, phi_s; rtol = 8 * eps(T), atol = 8 * eps(T))

            # Empty particle array on spectral Poisson and stepper
            ep_e, g_e = M._low_deposit_and_poisson!(
                phi_sf, rho_buf, b_vals, xbasis, po_s, T[], T[]; compute_residual = true)
            b1_max = max(maximum(abs, po_s.bx_one), one(T))
            @test ep_e isa T && isfinite(ep_e) && abs(ep_e) <= 32 * eps(T) * b1_max^2
            @test g_e isa T && isfinite(g_e)
            @test all(isfinite, phi_sf) &&
                  maximum(abs, phi_sf) <= 32 * eps(T) * b1_max * max(norm(phi_d), one(T))
            d_vals = zeros(T, d + 1)
            L_1d = xspan(prob)[2] - xspan(prob)[1]
            ep_st, ek_st, mom_st, g_st, it_st, cv_st = M._low_step!(
                T[], T[], T[], T[], phi_sf, rho_buf, b_vals, d_vals,
                xbasis, po_s, T[], xspan(prob)[1], L_1d, T(0.1), T(100) * eps(T), 20)
            @test ep_st isa T && isfinite(ep_st) && ek_st === zero(T) && mom_st === zero(T)
            @test isfinite(g_st) && it_st == 1 && cv_st

            # Warm 0-byte mul! behind concrete barrier
            # (skipped where a run forces --check-bounds=yes)
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(collect, po_s.rhs_buf) > 0
                @test min_allocated(mul!, phi_s, po_s.op_inv, po_s.rhs_buf) == 0
                @test min_allocated(mul!, po_s.kphi_buf, po_s.op_fwd, phi_s) == 0
            end
        end

        # Float32 circulant DFT eigenvalues at larger grids stay accurate to Float64 truth
        for nx in (64, 128)
            ans32 = LowFlowMapAnsatz(; degree = 2, ncells = nx,
                xspan = (0.0f0, Float32(4π)), vspan = (-6.0f0, 6.0f0), nparticles = (2, 2))
            ans64 = LowFlowMapAnsatz(; degree = 2, ncells = nx,
                xspan = (0.0, 4.0 * Float64(π)), vspan = (-6.0, 6.0), nparticles = (2, 2))
            Mh32, Kh32, _ = M._periodic_1d_circulant_eigen(ans32.xquadrature)
            Mh64, Kh64, _ = M._periodic_1d_circulant_eigen(ans64.xquadrature)
            @test eltype(Mh32) === Float32 && eltype(Kh32) === Float32
            @test isapprox(Float64(Kh32[2]), Kh64[2]; rtol = 8 * eps(Float32))
            @test maximum(abs.(Float64.(Mh32) .- Mh64)) <=
                  8 * eps(Float32) * maximum(abs, Mh64)
        end

        # Non-uniform GeneralMesh and 1D BigFloat use dense fallback
        L = 4.0 * Float64(pi)
        u = range(0.0, 1.0; length = 9)
        breaks = [L * (t + 0.04 * sin(2.0 * Float64(pi) * t)) for t in u]
        breaks[1] = 0.0
        breaks[end] = L
        ans_gm = LowFlowMapAnsatz(; degree = 3, xmesh = GeneralMesh(breaks),
            vspan = (-6.0, 6.0), nparticles = (8, 8))
        @test M._build_low1d_poisson(ans_gm) isa M._Low1DDensePoisson{Float64}

        prob_bf = NonlinearVlasovPoisson.landau_damping(;
            T = BigFloat, k = BigFloat(0.5), alpha = BigFloat(0.5), vmax = BigFloat(6),
            timespan = (zero(BigFloat), BigFloat(0.2)), timestep = BigFloat(0.1))
        ans_bf = LowFlowMapAnsatz(; degree = 2, ncells = 6, xspan = xspan(prob_bf),
            vspan = vspan(prob_bf), nparticles = (4, 4))
        @test M._build_low1d_poisson(ans_bf) isa M._Low1DDensePoisson{BigFloat}
        res_bf = integrate(prob_bf, SpaceTimeGalerkin(ans_bf))
        @test eltype(res_bf.electric_energy) === BigFloat
        @test res_bf.converged && maximum(res_bf.gauss_residual) < BigFloat(1e-60)
    end

    @testset "Anderson acceleration in 1D1V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping(;
            T, k = T(0.5), alpha = T(0.5), vmax = T(6),
            timespan = (zero(T), T(1.6)), timestep = T(0.8))
        ans = LowFlowMapAnsatz(; degree = 3, ncells = 7, xspan = xspan(prob),
            vspan = vspan(prob), nparticles = (16, 20))
        tol_cmp = T(1e-4)
        if T === Float64
            tol_cmp = 1e-11
        end
        for sc in (:midpoint, :energy_conserving, :gauss4)
            c_p = LowVariationalCoupling(; scheme = sc, max_iterations = 80, anderson = 0)
            c_a = LowVariationalCoupling(; scheme = sc, max_iterations = 80, anderson = 4)
            res_p = @inferred integrate(prob, SpaceTimeGalerkin(ans, c_p))
            res_a = @inferred integrate(prob, SpaceTimeGalerkin(ans, c_a))
            @test eltype(res_a.electric_energy) === T
            @test eltype(res_a.positions) === T
            @test eltype(res_a.phi_coeffs) === T
            @test res_p.converged && res_a.converged
            @test res_a.max_iterations < res_p.max_iterations
            @test isapprox(res_a.electric_energy, res_p.electric_energy; rtol = tol_cmp)
            @test isapprox(res_a.positions, res_p.positions; rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.velocities, res_p.velocities;
                rtol = tol_cmp, atol = tol_cmp)
            @test isapprox(res_a.phi_coeffs, res_p.phi_coeffs;
                rtol = tol_cmp, atol = tol_cmp)
            if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
                rep = JET.report_opt(M._integrate_low,
                    (typeof(prob), typeof(ans), typeof(c_a)); target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end

        # Shifted domain far from origin under Anderson
        s = T === Float64 ? 1000.0 : 200.0f0
        L = T(4) * T(π)
        f0_sh(x, v, p) = (1 + p.α * cos(p.k * (x - p.s))) * exp(-v^2 / 2) /
                         sqrt(2 * oftype(x, π))
        prob_sh = LowVlasovProblem(; initial_distribution = f0_sh,
            params = (s = s, k = T(0.5), α = T(0.5)),
            timespan = (zero(T), T(0.4)), timestep = T(0.2),
            xspan = (s, s + L), vspan = (-T(6), T(6)))
        ans_sh = LowFlowMapAnsatz(; degree = 3, ncells = 8, xspan = (s, s + L),
            vspan = (-T(6), T(6)), nparticles = (12, 16))
        for sc in (:midpoint, :energy_conserving, :gauss4)
            r_sh = integrate(prob_sh,
                SpaceTimeGalerkin(ans_sh, LowVariationalCoupling(; scheme = sc, anderson = 4)))
            @test r_sh.converged
            @test all(isfinite, r_sh.electric_energy)
        end

        # Tight cap under Anderson returns converged == false
        res_cap = integrate(prob,
            SpaceTimeGalerkin(ans,
                LowVariationalCoupling(; tol = eps(T), max_iterations = 1, anderson = 4)))
        @test !res_cap.converged && res_cap.max_iterations == 1

        # Multi-step max_iterations tracks the running maximum across steps (monotonic in nsteps
        # even as the electric field damps and later steps take fewer iterations).
        for sc in (:midpoint, :energy_conserving, :gauss4)
            c_a = LowVariationalCoupling(; scheme = sc, max_iterations = 80, anderson = 4)
            prev_max = 0
            for nsteps in 1:4
                prob_k = NonlinearVlasovPoisson.landau_damping(;
                    T, k = T(0.5), alpha = T(0.5), vmax = T(6),
                    timespan = (zero(T), T(nsteps) * T(0.8)), timestep = T(0.8))
                res_k = integrate(prob_k, SpaceTimeGalerkin(ans, c_a))
                @test res_k.converged
                @test res_k.max_iterations ≥ prev_max
                prev_max = res_k.max_iterations
            end
        end
    end

    @testset "diagnostics_every in 1D1V, $T" for T in (Float32, Float64)
        prob = NonlinearVlasovPoisson.landau_damping(;
            T, k = T(0.5), alpha = T(0.5), vmax = T(6),
            timespan = (zero(T), T(0.5)), timestep = T(0.1))
        ans = LowFlowMapAnsatz(; degree = 3, ncells = 8, xspan = xspan(prob),
            vspan = vspan(prob), nparticles = (12, 16))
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
            # nsteps = 5: k=1 -> 6, k=2 -> [0,2,4,5] (4), k=100 -> [0,5] (2), k=0 -> 0
            @test length(r1.times) == 6
            @test length(r2.times) == 4
            @test length(r_big.times) == 2
            for field in (:times, :electric_energy, :kinetic_energy, :total_energy,
                :momentum, :gauss_residual)
                v0 = getproperty(r0, field)
                @test isempty(v0) && eltype(v0) === T
                @test getproperty(r2, field) == getproperty(r1, field)[[1, 3, 5, 6]]
                @test getproperty(r_big, field) == getproperty(r1, field)[[1, 6]]
            end
            for r in (r2, r_big, r0)
                @test r.max_iterations == r1.max_iterations
                @test isapprox(r.positions, r1.positions; rtol = 8 * eps(T), atol = 8 *
                                                                                    eps(T))
                @test isapprox(r.velocities, r1.velocities;
                    rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(r.weights, r1.weights; rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(r.phi_coeffs, r1.phi_coeffs;
                    rtol = 8 * eps(T), atol = 8 * eps(T))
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
                :momentum, :gauss_residual)
                @test isempty(getproperty(ra0, field)) &&
                      eltype(getproperty(ra0, field)) === T
                @test getproperty(ra2, field) == getproperty(ra1, field)[[1, 3, 5, 6]]
            end
            for r in (ra2, ra0)
                @test isapprox(r.positions, ra1.positions;
                    rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(r.velocities, ra1.velocities;
                    rtol = 8 * eps(T), atol = 8 * eps(T))
                @test isapprox(r.phi_coeffs, ra1.phi_coeffs;
                    rtol = 8 * eps(T), atol = 8 * eps(T))
            end
        end
    end
end
