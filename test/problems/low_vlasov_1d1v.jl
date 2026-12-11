using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, UniformMesh, (..)
using Test

const M = MultisymplecticIntegrators

# Independent Fourier–Fourier Strang splitting reference for 1D1V nonlinear Vlasov–Poisson
# on [0, L] × [-Vmax, Vmax]. Uses DFT matrices so the reference is 100% independent of
# `SimpleSplines` and Low's Lagrangian flow-map discretisation.
function _dft_matrix(N::Int)
    twopi = 2.0 * Float64(pi)
    F = Matrix{ComplexF64}(undef, N, N)
    for k in 0:(N - 1), j in 0:(N - 1)

        F[k + 1, j + 1] = exp(-im * twopi * k * j / N)
    end
    return F
end

function reference_nonlinear_vp(f0_fn, L::Float64, Vmax::Float64, T::Float64, dt::Float64;
        Nx::Int = 32, Nv::Int = 64)
    twopi = 2.0 * Float64(pi)
    dx = L / Nx
    dv = 2.0 * Vmax / Nv
    xs = [j * dx for j in 0:(Nx - 1)]
    vs = [-Vmax + j * dv for j in 0:(Nv - 1)]
    kx = [j <= Nx ÷ 2 ? j * twopi / L : (j - Nx) * twopi / L for j in 0:(Nx - 1)]
    kv = [j <= Nv ÷ 2 ? j * twopi / (2.0 * Vmax) : (j - Nv) * twopi / (2.0 * Vmax)
          for j in 0:(Nv - 1)]

    Fx = _dft_matrix(Nx)
    IFx = adjoint(Fx) ./ Nx
    Fv = _dft_matrix(Nv)
    IFv = adjoint(Fv) ./ Nv

    f = [f0_fn(x, v) for x in xs, v in vs]
    phase_x_half = [exp(-im * kx[a] * vs[j] * (0.5 * dt)) for a in 1:Nx, j in 1:Nv]

    function field_and_energy(fmat::Matrix{Float64})
        rho = vec(sum(fmat; dims = 2)) .* dv
        rho_hat = Fx * (rho .- 1.0)
        E_hat = zeros(ComplexF64, Nx)
        for a in 2:Nx
            if abs(kx[a]) > 1e-12
                E_hat[a] = im * rho_hat[a] / kx[a]
            end
        end
        E = real.(IFx * E_hat)
        epot = 0.5 * dx * sum(abs2, E)
        return E, epot
    end

    nsteps = round(Int, T / dt)
    ts = collect(0:nsteps) .* dt
    E_pot = Vector{Float64}(undef, nsteps + 1)
    _, E_pot[1] = field_and_energy(f)

    for step in 1:nsteps
        f = real.(IFx * ((Fx * f) .* phase_x_half))
        E, _ = field_and_energy(f)
        phase_v = [exp(im * kv[j] * E[i] * dt) for i in 1:Nx, j in 1:Nv]
        f = real.(((f * transpose(Fv)) .* phase_v) * transpose(IFv))
        f = real.(IFx * ((Fx * f) .* phase_x_half))
        _, E_pot[step + 1] = field_and_energy(f)
    end
    return (; ts, E_pot)
end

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
              c_def.max_iterations == 40
        c_exp = LowVariationalCoupling(;
            scheme = :energy_conserving, tol = 1e-10, max_iterations = 25)
        @test c_exp.scheme === :energy_conserving && c_exp.tol == 1e-10 &&
              c_exp.max_iterations == 25
        c_g4 = LowVariationalCoupling(; scheme = :gauss4)
        @test c_g4.scheme === :gauss4
        @test_throws r"^ArgumentError: scheme must be :midpoint, :energy_conserving, or :gauss4" LowVariationalCoupling(;
            scheme = :rk4)
        @test_throws r"^ArgumentError: max_iterations must be ≥ 1" LowVariationalCoupling(;
            max_iterations = 0)
        @test_throws r"^ArgumentError: tol must be finite and positive" LowVariationalCoupling(;
            tol = 0.0)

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
            nparticles = (48, 80))
        res = integrate(prob, SpaceTimeGalerkin(ans))

        f0_ref(x, v) = (1.0 + 0.5 * cos(0.5 * x)) * exp(-0.5 * v^2) /
                       sqrt(2.0 * Float64(pi))
        ref = reference_nonlinear_vp(
            f0_ref, xspan(prob)[2], 6.0, 35.0, 0.1; Nx = 48, Nv = 96)

        rel_err = norm(res.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        idx_damp = findall(t -> 12.0 <= t <= 18.0, res.times)
        idx_reb = findall(t -> 24.0 <= t <= 35.0, res.times)
        trap_ref = maximum(ref.E_pot[idx_reb])
        trap_low = maximum(res.electric_energy[idx_reb])
        rebound_low = trap_low / maximum(res.electric_energy[idx_damp])

        dE = maximum(abs.(res.total_energy .- res.total_energy[1])) /
             abs(res.total_energy[1])
        dP = maximum(abs.(res.momentum .- res.momentum[1]))
        max_gauss = maximum(res.gauss_residual)

        @test res.converged
        @test res.max_iterations <= 10
        @test all(>=(0.0), res.weights)
        @test isapprox(sum(res.weights), xspan(prob)[2]; rtol = 8 * eps(Float64))
        @test rel_err < 3e-2
        @test abs(trap_low - trap_ref) / trap_ref < 2e-2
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
end
