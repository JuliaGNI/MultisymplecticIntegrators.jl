using GeometricBase: datatype, parameters, timespan, timestep
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using SimpleSplines: GeneralMesh, UniformMesh, (..), ncells as spline_ncells
using Test

const M = MultisymplecticIntegrators

include("../helpers/linearised_vp_reference.jl")

function measure_landau_rates(ts::AbstractVector, E_pot::AbstractVector)
    peaks = Int[]
    for i in 2:(length(E_pot) - 1)
        if E_pot[i] > E_pot[i - 1] && E_pot[i] > E_pot[i + 1] && ts[i] > 1.0 && ts[i] < 12.0
            push!(peaks, i)
        end
    end
    length(peaks) >= 2 || return (; gamma = NaN, omega_r = NaN, npeaks = length(peaks))
    t_pk = Float64.(ts[peaks])
    y_pk = 0.5 .* log.(Float64.(E_pot[peaks]))
    tm = sum(t_pk) / length(t_pk)
    ym = sum(y_pk) / length(y_pk)
    gamma = sum((t_pk .- tm) .* (y_pk .- ym)) / sum((t_pk .- tm) .^ 2)
    omega_r = Float64(pi) / ((t_pk[end] - t_pk[1]) / (length(t_pk) - 1))
    return (; gamma, omega_r, npeaks = length(peaks))
end

function fit_growth_rate(ts::AbstractVector, E_pot::AbstractVector, tlo::Real, thi::Real)
    idx = findall(t -> tlo <= t <= thi, ts)
    x = Float64.(ts[idx])
    y = 0.5 .* log.(Float64.(E_pot[idx]))
    xm = sum(x) / length(x)
    ym = sum(y) / length(y)
    return sum((x .- xm) .* (y .- ym)) / sum((x .- xm) .^ 2)
end

@testset "2+1D Fibred Split-Parity Vlasov-Poisson" begin
    @testset "Constructors, accessors, and validation guards" begin
        prob64 = LinearisedParityVlasov.maxwellian()
        @test datatype(prob64) === Float64
        @test timespan(prob64) == (0.0, 15.0)
        @test timestep(prob64) == 0.05
        @test xspan(prob64) == (0.0, 4.0 * Float64(pi))
        @test vspan(prob64) == (0.0, 6.0)
        @test parameters(prob64) == (k = 0.5, alpha = 0.05)

        prob32 = LinearisedParityVlasov.maxwellian(; T = Float32)
        @test datatype(prob32) === Float32
        @test vspan(prob32) == (0.0f0, 6.0f0)

        # Problem guards
        @test_throws r"^ArgumentError: the element type must be a float" FibredLagrangianProblem(;
            weight = (v, p) -> 1.0, pi_init = (x, v, p) -> 0.0, q_init = (x, v, p) -> 0.0,
            timespan = (0, 1), timestep = 0.1, xspan = (0.0, 1.0), vspan = (0.0, 1.0))
        @test_throws r"^ArgumentError: Float16 problems are not supported$" FibredLagrangianProblem(;
            weight = (v, p) -> Float16(1), pi_init = (x, v, p) -> Float16(0),
            q_init = (x, v, p) -> Float16(0), timespan = (Float16(0), Float16(1)),
            timestep = Float16(0.1), xspan = (Float16(0), Float16(1)),
            vspan = (Float16(0), Float16(1)))
        @test_throws r"^ArgumentError: vspan must start at 0" FibredLagrangianProblem(;
            weight = (v, p) -> 1.0, pi_init = (x, v, p) -> 0.0, q_init = (x, v, p) -> 0.0,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), vspan = (-1.0, 1.0))
        @test_throws r"^ArgumentError: timestep must be finite and positive" FibredLagrangianProblem(;
            weight = (v, p) -> 1.0, pi_init = (x, v, p) -> 0.0, q_init = (x, v, p) -> 0.0,
            timespan = (0.0, 1.0), timestep = -0.1, xspan = (0.0, 1.0), vspan = (0.0, 1.0))
        @test_throws r"^ArgumentError: wavenumber k must be finite and positive" LinearisedParityVlasov.maxwellian(;
            k = 0.0)
        @test_throws r"^ArgumentError: perturbation amplitude alpha must be finite" LinearisedParityVlasov.two_stream(;
            alpha = NaN)

        # Velocity mesh guards
        vm64 = resonant_velocity_mesh(12, 6.0; v_res = 2.83)
        @test vm64 isa GeneralMesh
        @test eltype(vm64) === Float64
        @test spline_ncells(vm64) == 12
        @test first(vm64) == 0.0 && last(vm64) == 6.0
        vm32 = resonant_velocity_mesh(8, 6.0f0; v_res = 2.83f0)
        @test eltype(vm32) === Float32
        @test_throws r"^ArgumentError: ncells must be ≥ 1" resonant_velocity_mesh(0, 6.0)
        @test_throws r"^ArgumentError: vmax must be finite and positive" resonant_velocity_mesh(
            8, -1.0)
        @test_throws r"^ArgumentError: v_res must be finite and non-negative" resonant_velocity_mesh(
            8, 6.0; v_res = -0.5)

        # Ansatz construction and guards
        a = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 12), xspan = xspan(prob64), vmesh = vm64)
        @test degree(a) == (3, 3)
        @test ncells(a) == (12, 12)
        @test xspan(a) == xspan(prob64)
        @test vspan(a) == vspan(prob64)
        @test M.nspace_functions(a) == 12
        @test M.nvelocity_functions(a) == 15
        @test M.space_basis(a) === a.xbasis
        @test M.velocity_basis(a) === a.vbasis

        # Explicit xmesh (with and without xspan/vspan/n) covers every constructor branch
        xm64 = UniformMesh(12, xspan(prob64)[1] .. xspan(prob64)[2])
        a_xm = FibredSpaceTimeAnsatz(; xmesh = xm64, vmesh = vm64, n = (4, 6))
        @test xspan(a_xm) == xspan(prob64)
        @test vspan(a_xm) == vspan(prob64)
        a_xm2 = FibredSpaceTimeAnsatz(;
            xmesh = xm64, xspan = xspan(prob64), vmesh = vm64, vspan = vspan(prob64),
            ncells = 12)
        @test ncells(a_xm2) == (12, 12)
        a_xm_vunif = FibredSpaceTimeAnsatz(; xmesh = xm64, ncells = 8, vspan = (0.0, 6.0))
        @test ncells(a_xm_vunif) == (12, 8)
        @test_throws r"^ArgumentError: ncells must be given when xmesh is not provided$" FibredSpaceTimeAnsatz(;
            xspan = (0.0, 4.0), vspan = (0.0, 6.0))
        @test_throws r"^ArgumentError: xspan must be given when xmesh is not provided$" FibredSpaceTimeAnsatz(;
            ncells = (8, 8), vspan = (0.0, 6.0))
        @test_throws r"^ArgumentError: xmesh must have ≥ 4 cells" FibredSpaceTimeAnsatz(;
            xmesh = UniformMesh(3, 0.0 .. 4.0), vmesh = vm64)
        @test_throws r"^ArgumentError: xmesh element type Float32 does not match xspan type Float64$" FibredSpaceTimeAnsatz(;
            xmesh = UniformMesh(8, 0.0f0 .. 4.0f0), xspan = (0.0, 4.0), vmesh = vm64)
        @test_throws r"^ArgumentError: xmesh span .* does not match xspan" FibredSpaceTimeAnsatz(;
            xmesh = xm64, xspan = (0.0, 2.0), vmesh = vm64)
        @test_throws r"^ArgumentError: ncells must be given when vmesh is not provided$" FibredSpaceTimeAnsatz(;
            xmesh = xm64, vspan = (0.0, 6.0))
        @test_throws r"^ArgumentError: vspan must be given when vmesh is not provided$" FibredSpaceTimeAnsatz(;
            xmesh = xm64, ncells = 8)
        @test_throws r"^ArgumentError: vspan element type Float32 does not match xspan element type Float64$" FibredSpaceTimeAnsatz(;
            ncells = (8, 8), xspan = (0.0, 4.0), vspan = (0.0f0, 6.0f0))
        @test_throws r"^ArgumentError: vmesh must start at 0" FibredSpaceTimeAnsatz(;
            xmesh = xm64, vmesh = UniformMesh(8, 1.0 .. 6.0))
        @test_throws r"^ArgumentError: vmesh span .* does not match vspan" FibredSpaceTimeAnsatz(;
            xmesh = xm64, vmesh = vm64, vspan = (0.0, 4.0))
        @test_throws r"^ArgumentError: n must be ≥ 1" FibredSpaceTimeAnsatz(;
            xmesh = xm64, vmesh = vm64, n = (0, 6))
        @test_throws r"^ArgumentError: degree\[1\] must be ≥ 1" FibredSpaceTimeAnsatz(;
            degree = (0, 3), ncells = (12, 8), xspan = (0.0, 4.0), vspan = (0.0, 6.0))
        @test_throws r"^ArgumentError: ncells\[1\] must be ≥ 4" FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (3, 8), xspan = (0.0, 4.0), vspan = (0.0, 6.0))
        @test_throws r"^ArgumentError: vspan must start at 0" FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (8, 8), xspan = (0.0, 4.0), vspan = (1.0, 6.0))
        @test_throws r"^ArgumentError: velocity_rank must be in" FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (8, 8), xspan = (0.0, 4.0), vspan = (0.0, 6.0),
            velocity_rank = 100)
        @test_throws r"^ArgumentError: vmesh element type Float32 does not match space type Float64$" FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (8, 8), xspan = (0.0, 4.0), vmesh = vm32)

        # Scalar ncells with one mesh sets the missing axis; with both meshes checks both
        xm12 = UniformMesh(12, 0.0 .. 4.0 * Float64(pi))
        a_xm = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = 8, xmesh = xm12, vspan = (0.0, 6.0))
        @test ncells(a_xm) == (12, 8)
        @test_throws r"^ArgumentError: ncells\[2\] \(12\) does not match ncells\(vmesh\) \(24\)$" FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = 12, xmesh = xm12,
            vmesh = resonant_velocity_mesh(24, 6.0; v_res = 2.83))

        # Integrate compatibility guards
        @test_throws r"^ArgumentError: FibredSpaceTimeAnsatz is an ansatz, not a method" integrate(
            prob64, a)
        @test_throws r"^ArgumentError: CoefficientRestriction cannot pair with a FibredSpaceTimeAnsatz" integrate(
            prob64, SpaceTimeGalerkin(a, CoefficientRestriction()))
        a32 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 8), xspan = xspan(prob32), vmesh = vm32)
        @test_throws r"^ArgumentError: problem element type Float64 does not match ansatz element type Float32$" integrate(
            prob64, SpaceTimeGalerkin(a32))
        a_badx = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 12), xspan = (0.0, 2.0), vmesh = vm64)
        @test_throws r"^ArgumentError: problem xspan .* does not match ansatz xspan" integrate(
            prob64, SpaceTimeGalerkin(a_badx))
    end

    @testset "Maxwellian Landau damping: graded vs uniform, low-rank Krylov, Gauss & F_KO" begin
        k = 0.5
        alpha = 0.05
        vmax = 6.0
        dt = 0.05
        prob = LinearisedParityVlasov.maxwellian(;
            k = k, alpha = alpha, vmax = vmax, timespan = (0.0, 15.0), timestep = dt)
        ref = reference_linearised_vp(:maxwellian, k, alpha, 15.0, dt; Nv = 512, Vmax = 8.0)
        rates_ref = measure_landau_rates(ref.ts, ref.E_pot)

        # The reference shares the time discretisation, so the relative error of E_pot is the
        # velocity error plus a fixed spatial part of 1.0e-6 (12 against 48 cells in x, graded
        # Mv = 32). scripts/fibred_landau_velocity_error.jl measures, on Julia 1.13.5, aarch64
        # Linux: graded Mv = 8, 16, 24 give 1.6e-3, 8.0e-6, 2.1e-6; at Mv = 24, ranks 6, 10, 12,
        # 14 give 0.77, 1.1e-2, 8.0e-6, 2.2e-6. The bound is twice the error of the resolved runs
        # (Mv = 24, full and rank 14), and half the error of the coarser mesh Mv = 16 and of the
        # dropped rank 12, which must fail it.
        err_bound = 4e-6

        # Coarse Mv = 8: resonant-graded velocity B-splines outperform uniform velocity B-splines
        a_unif8 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 8), xspan = xspan(prob), vspan = vspan(prob))
        a_grad8 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 8), xspan = xspan(prob),
            vmesh = resonant_velocity_mesh(8, vmax; v_res = 2.83))
        ru8 = integrate(prob, SpaceTimeGalerkin(a_unif8))
        rg8 = integrate(prob, SpaceTimeGalerkin(a_grad8))
        err_u8 = norm(ru8.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        err_g8 = norm(rg8.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        @test err_g8 < err_u8

        # Resolved Mv = 24 resonant-graded: accurate omega_r, gamma, exact Gauss & F_KO
        vm24 = resonant_velocity_mesh(24, vmax; v_res = 2.83)
        a_grad24 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 24), xspan = xspan(prob), vmesh = vm24)
        rg24 = integrate(prob, SpaceTimeGalerkin(a_grad24))
        err_g24 = norm(rg24.electric_energy .- ref.E_pot) / norm(ref.E_pot)
        rates_g24 = measure_landau_rates(rg24.times, rg24.electric_energy)
        dFKO_24 = maximum(abs.(rg24.free_energy .- rg24.free_energy[1])) /
                  abs(rg24.free_energy[1])
        @test err_g24 < err_bound
        @test abs(rates_g24.omega_r - rates_ref.omega_r) < 0.01
        @test abs(rates_g24.gamma - rates_ref.gamma) < 0.01
        @test dFKO_24 < 1e-12
        @test maximum(rg24.gauss_residual) < 1e-13
        @test rg24.dof_base == 12
        @test rg24.dof_fibre == 27
        @test rg24.dof_total == 12 * 27 + 12

        # Mutant: the coarser graded mesh Mv = 16 fails the bound
        a_grad16 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 16), xspan = xspan(prob),
            vmesh = resonant_velocity_mesh(16, vmax; v_res = 2.83))
        rg16 = integrate(prob, SpaceTimeGalerkin(a_grad16))
        @test norm(rg16.electric_energy .- ref.E_pot) / norm(ref.E_pot) > err_bound

        # Low-rank even-polynomial v²-Krylov velocity-fibre reduction: monotone accuracy in rank
        errs_lr = Float64[]
        for r in (6, 10, 12, 14)
            a_lr = FibredSpaceTimeAnsatz(;
                degree = (3, 3), ncells = (12, 24), xspan = xspan(prob),
                vmesh = vm24, velocity_rank = r)
            rlr = integrate(prob, SpaceTimeGalerkin(a_lr))
            @test rlr.dof_fibre == r
            @test rlr.dof_total == 12 * r + 12
            push!(errs_lr, norm(rlr.electric_energy .- ref.E_pot) / norm(ref.E_pot))
            dFKO_lr = maximum(abs.(rlr.free_energy .- rlr.free_energy[1])) /
                      abs(rlr.free_energy[1])
            @test dFKO_lr < 1e-9
            @test maximum(rlr.gauss_residual) < 1e-13
        end
        @test errs_lr[4] < errs_lr[3] < errs_lr[2] < errs_lr[1]
        @test errs_lr[4] < err_bound
        # Mutant: dropping rank 14 to 12 fails the bound
        @test errs_lr[3] > err_bound
    end

    @testset "Non-monotone two-stream instability (pole-free sign-changing weight)" begin
        k = 0.5
        alpha = 1e-3
        vmax = 6.0
        dt = 0.05
        prob_ts = LinearisedParityVlasov.two_stream(;
            k = k, alpha = alpha, vmax = vmax, timespan = (0.0, 12.0), timestep = dt)
        ref_ts = reference_linearised_vp(
            :twostream, k, alpha, 12.0, dt; Nv = 512, Vmax = 8.0)
        g_ref = fit_growth_rate(ref_ts.ts, ref_ts.E_pot, 4.0, 12.0)
        @test g_ref > 0.25

        vm24 = resonant_velocity_mesh(24, vmax; v_res = 2.83)
        a_full = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 24), xspan = xspan(prob_ts), vmesh = vm24)
        res_full = integrate(prob_ts, SpaceTimeGalerkin(a_full))
        g_full = fit_growth_rate(res_full.times, res_full.electric_energy, 4.0, 12.0)
        err_full = norm(res_full.electric_energy .- ref_ts.E_pot) / norm(ref_ts.E_pot)
        dFKO_full = maximum(abs.(res_full.free_energy .- res_full.free_energy[1])) /
                    max(abs(res_full.free_energy[1]), 1e-30)
        @test abs(g_full - g_ref) / g_ref < 5e-3
        @test err_full < 2e-2
        @test dFKO_full < 1e-9
        @test maximum(res_full.gauss_residual) < 1e-13

        # Low-rank r = 12 stays accurate and conservative on the indefinite weight too
        a_lr12 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 24), xspan = xspan(prob_ts),
            vmesh = vm24, velocity_rank = 12)
        res_lr12 = integrate(prob_ts, SpaceTimeGalerkin(a_lr12))
        g_lr12 = fit_growth_rate(res_lr12.times, res_lr12.electric_energy, 4.0, 12.0)
        dFKO_lr12 = maximum(abs.(res_lr12.free_energy .- res_lr12.free_energy[1])) /
                    max(abs(res_lr12.free_energy[1]), 1e-30)
        @test abs(g_lr12 - g_ref) / g_ref < 1e-2
        @test dFKO_lr12 < 1e-9
        @test maximum(res_lr12.gauss_residual) < 1e-13
    end

    @testset "4-level temporal order-2 convergence" begin
        vm16 = resonant_velocity_mesh(16, 6.0; v_res = 2.83)
        prob_ref = LinearisedParityVlasov.maxwellian(;
            timespan = (0.0, 4.0), timestep = 0.005)
        a16 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 16), xspan = xspan(prob_ref), vmesh = vm16)
        r_ref = integrate(prob_ref, SpaceTimeGalerkin(a16))

        dts = (0.2, 0.1, 0.05, 0.025)
        errs = Float64[]
        for h in dts
            p_h = LinearisedParityVlasov.maxwellian(; timespan = (0.0, 4.0), timestep = h)
            r_h = integrate(p_h, SpaceTimeGalerkin(a16))
            push!(errs, abs(r_h.electric_energy[end] - r_ref.electric_energy[end]) /
                        r_ref.electric_energy[1])
        end
        orders = [log2(errs[i] / errs[i + 1]) for i in 1:3]
        @test all(o -> 1.90 < o < 2.15, orders)
    end

    @testset "Constant spatial mode streams freely and reports its net charge" begin
        # q_init with a spatial mean gives the constant mode (row 1, λ = 0) a momentum p̂₁ ≠ 0.
        # With ϕ̂₁ = 0, its fibre moves linearly in time, and the Gauss residual is the net charge
        # |⟨1, p̂₁⟩| = (1/√L) |∫ Q₀ dx| W₀ = 0.01 √L, with U₁ = 1/√L and W₀ = 2 ∫₀⁶ w dv ≈ 1.
        L = 4.0 * Float64(pi)
        vm12 = resonant_velocity_mesh(12, 6.0; v_res = 2.83)
        for rank in (nothing, 8)
            a_c = FibredSpaceTimeAnsatz(;
                degree = (3, 3), ncells = (12, 12), xspan = (0.0, L), vmesh = vm12,
                velocity_rank = rank)
            run_to(t1) = integrate(
                FibredLagrangianProblem(;
                    weight = (v, p) -> exp(-0.5 * v^2) / sqrt(2.0 * Float64(pi)),
                    pi_init = (x, v, p) -> 0.0,
                    q_init = (x, v, p) -> -0.01 * (1.0 + cos(0.5 * x)),
                    timespan = (0.0, t1), timestep = 0.05,
                    xspan = (0.0, L), vspan = (0.0, 6.0)),
                SpaceTimeGalerkin(a_c))
            r05, r1, r2 = run_to(0.5), run_to(1.0), run_to(2.0)
            d1 = r1.pi_coeffs[1, :] .- r05.pi_coeffs[1, :]
            d2 = r2.pi_coeffs[1, :] .- r1.pi_coeffs[1, :]
            @test norm(d2) > 1e-3
            # Each step solves (M/h) \ ((M/h) P0 + p0), losing cond(M) eps; cond(M) < 1e7 here
            @test isapprox(d2, 2 .* d1; rtol = 10 * 40 * 1e7 * eps())
            @test r2.momentum_coeffs[1, :] ≈ r05.momentum_coeffs[1, :] rtol = 1e-12
            @test isapprox(r2.gauss_residual[1], 0.01 * sqrt(L); rtol = 1e-8)
            @test all(g -> isapprox(g, r2.gauss_residual[1]; rtol = 1e-12), r2.gauss_residual)
            dFKO = maximum(abs.(r2.free_energy .- r2.free_energy[1])) /
                   abs(r2.free_energy[1])
            @test dFKO < 1e-10
        end
    end

    @testset "Float32 support, non-zero pi_init, inference, and JET" begin
        prob32 = LinearisedParityVlasov.maxwellian(;
            T = Float32, timespan = (0.0f0, 4.0f0), timestep = 0.05f0)
        vm32 = resonant_velocity_mesh(12, 6.0f0; v_res = 2.83f0)
        a32 = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 12), xspan = xspan(prob32), vmesh = vm32)
        r32 = integrate(prob32, SpaceTimeGalerkin(a32))
        @test eltype(r32.times) === Float32
        @test eltype(r32.electric_energy) === Float32
        @test eltype(r32.free_energy) === Float32
        @test eltype(r32.gauss_residual) === Float32
        @test eltype(r32.phi_coeffs) === Float32
        @test all(isfinite, r32.electric_energy)
        dFKO_32 = maximum(abs.(r32.free_energy .- r32.free_energy[1])) /
                  abs(r32.free_energy[1])
        @test dFKO_32 < 1.0f-4
        @test maximum(r32.gauss_residual) < 1.0f-5

        # Non-zero pi_init exercises spatial-velocity L² projection and non-trivial evolution
        L = 4.0 * Float64(pi)
        prob_pi = FibredLagrangianProblem(;
            weight = (v, p) -> exp(-0.5 * v^2) / sqrt(2.0 * Float64(pi)),
            pi_init = (x, v, p) -> 0.02 * cos(0.5 * x) * (1.0 + 0.1 * v^2),
            q_init = (x, v, p) -> -0.01 * cos(0.5 * x),
            timespan = (0.0, 2.0), timestep = 0.05,
            xspan = (0.0, L), vspan = (0.0, 6.0))
        a_pi = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (12, 12), xspan = (0.0, L),
            vmesh = resonant_velocity_mesh(12, 6.0; v_res = 2.83), velocity_rank = 8)
        r_pi = integrate(prob_pi, SpaceTimeGalerkin(a_pi))
        dFKO_pi = maximum(abs.(r_pi.free_energy .- r_pi.free_energy[1])) /
                  abs(r_pi.free_energy[1])
        @test norm(r_pi.pi_coeffs) > 0.0
        @test dFKO_pi < 1e-10
        @test maximum(r_pi.gauss_residual) < 1e-13

        # Type inference and JET on the hot integration path
        prob_j = LinearisedParityVlasov.maxwellian(; timespan = (0.0, 0.5), timestep = 0.05)
        a_j = FibredSpaceTimeAnsatz(;
            degree = (3, 3), ncells = (8, 8), xspan = xspan(prob_j), vspan = vspan(prob_j))
        m_j = SpaceTimeGalerkin(a_j)
        res_j = @inferred integrate(prob_j, m_j)
        @test length(res_j.times) == 11
        # Non-multiple timespan/timestep takes whole steps via ntimesteps and does not overshoot t1
        prob_nm = LinearisedParityVlasov.maxwellian(; timespan = (0.0, 1.0), timestep = 0.6)
        res_nm = integrate(prob_nm, m_j)
        @test length(res_nm.times) == 2
        @test res_nm.times[end] <= timespan(prob_nm)[2]
        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            @test isempty(JET.get_reports(
                JET.report_opt(M._integrate_fibred, (typeof(prob_j), typeof(a_j));
                target_modules = (M,))))
        end
    end

    @testset "Column-major storage, one-matvec momentum update, and return shapes: $T" for T in (
        Float32, Float64)
        # Verify full-rank and low-rank FibredSchurCoupling return `(nx, r_dim)` shapes,
        # concrete element types, type inference, free-energy conservation, and Gauss residual.
        prob = LinearisedParityVlasov.maxwellian(;
            T = T, timespan = (zero(T), T(0.5)), timestep = T(0.05))
        vm = resonant_velocity_mesh(8, T(6.0); v_res = T(2.83))
        for rank in (nothing, 6)
            a = FibredSpaceTimeAnsatz(;
                degree = (3, 3), ncells = (8, 8), xspan = xspan(prob), vmesh = vm,
                velocity_rank = rank)
            r = @inferred integrate(prob, SpaceTimeGalerkin(a))
            r_dim = rank === nothing ? M.nvelocity_functions(a) : rank
            @test size(r.pi_coeffs) == (8, r_dim)
            @test size(r.momentum_coeffs) == (8, r_dim)
            @test length(r.phi_coeffs) == 8
            @test eltype(r.times) === T
            @test eltype(r.electric_energy) === T
            @test eltype(r.free_energy) === T
            @test eltype(r.gauss_residual) === T
            @test eltype(r.pi_coeffs) === T
            @test eltype(r.momentum_coeffs) === T
            @test eltype(r.phi_coeffs) === T
            @test all(isfinite, r.electric_energy)
            @test all(isfinite, r.free_energy)
            dFKO = maximum(abs.(r.free_energy .- r.free_energy[1])) /
                   abs(r.free_energy[1])
            # Error source: the scheme conserves the free energy and the Gauss law exactly, so
            # only rounding moves them: per step, the r_dim-term products and solves of each
            # mode, counted as r_dim roundings of eps on |F| and on S_p = max_m Σ|p̂_m|. A count
            # with the condition number of the velocity mass matrix (about 4e6) is vacuous; the
            # measured drift shows it does not enter: at most 5.6 eps (dFKO) and 17 eps S_p
            # (Gauss) over 10 steps, against n r_dim = 60 and 110 eps.
            nsteps = length(r.times) - 1
            S_p = maximum(m -> sum(abs, view(r.momentum_coeffs, m, :)), axes(r.momentum_coeffs, 1))
            @test dFKO ≤ nsteps * r_dim * eps(T)
            @test maximum(r.gauss_residual) ≤ nsteps * r_dim * eps(T) * S_p
        end
    end
end
