using ForwardDiff
using JET
using LinearAlgebra: norm
using MultisymplecticIntegrators
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/nonlinear_vp_reference.jl")

function landau(T; tend = 6, kwargs...)
    NonlinearVlasovPoisson.landau_damping(;
        T, alpha = T(0.05), k = T(0.5), timespan = (zero(T), T(tend)),
        timestep = T(0.05), kwargs...)
end

# The problem of the Landau preset with another initial distribution.
function with_f0(problem::LowVlasovProblem, f0; timespan = problem.timespan)
    return LowVlasovProblem(; initial_distribution = f0, params = problem.params, timespan,
        timestep = problem.timestep, xspan = problem.xspan, vspan = problem.vspan)
end

# The two halves `vec Q` and `vec P` of a state `z = (vec Q, vec P)`.
halves(z) = (z[1:(length(z) ÷ 2)], z[(length(z) ÷ 2 + 1):end])

# The relative 2-norm deviation of an electric energy series from the reference, over its first
# `n` entries.
relerr(E, Eref, n = length(Eref)) = norm(Float64.(E[1:n]) .- Eref[1:n]) / norm(Eref[1:n])

@testset "RationalChebyshevKvHAnsatz" begin
    @testset "Free streaming of the Landau start, T = $T" for T in (Float64, Float32)
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 8, Nv = 40, Lv = T(2.5), Vc = Inf)
        basis = M.kvh_basis(problem, ansatz)
        # The derivatives are the skew parts of their spectral matrices.
        @test basis.Dx == -transpose(basis.Dx)
        @test basis.Dv == -transpose(basis.Dv)
        z0 = M.kvh_initial_state(basis, problem)
        tol = T === Float64 ? 1.0e-7 : 1.0e-5
        for t in (0, 1, 2, 4, 6)
            rho = M.kvh_density_modes(basis, z0, T(t))
            @test eltype(rho) === Complex{T}
            @test rho[1] == 0
            @test abs(real(rho[2]) - 0.05 / 2 * exp(-0.5^2 * t^2 / 2)) < tol
        end
    end

    @testset "The start amplitude at every node, T = $T" for T in (Float64, Float32)
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 8, Nv = 41, Lv = T(3.6))
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        assert_no_upcast(z0, T)
        Q, P = halves(z0)
        @test all(iszero, P)
        tol = T === Float64 ? 1.0e-12 : 5.0e-4
        k, alpha = 0.5, 0.05
        errs = zeros(8, 41)
        errs_s = zeros(8, 41)
        for j in 1:41, i in 1:8

            x = Float64(basis.xs[i])
            v = Float64(basis.vs[j])
            y = Float64(basis.ys[j])
            exact = (1 + alpha * cos(k * x)) / sqrt(2π) *
                    (abs(v) < 1.0e-4 ? 0.5 - v^2 / 8 : (1 - exp(-v^2 / 2)) / v^2)
            errs[i, j] = abs((1 - y^2) * Float64(Q[i + 8 * (j - 1)])^2 - exact) / exact
            errs_s[i, j] = abs(Float64(basis.s[j])^2 * Float64(Q[i + 8 * (j - 1)])^2 -
                               exact) /
                           exact
        end
        @test maximum(errs) < tol
        if T === Float64
            # The adaptive integral stops at an error estimate of 64 eps(T) of its value. The
            # weight `s² = sin² θ` has none of the cancellation of `1 - y²` near `y = ±1`. The Float32
            # start, on nodes rounded to Float32, is off by about 300 eps(Float32).
            @test maximum(errs_s) < 64 * eps(T)
        end
        @test abs(basis.vs[21]) < 1.0e-4
        @test errs[1, 21] < tol
    end

    @testset "The 17-point Clenshaw–Curtis rule of the start, T = $T" for T in (
        Float64, Float32)
        nodes, weights = M._clenshaw_curtis(16, T)
        assert_no_upcast(nodes, T)
        assert_no_upcast(weights, T)
        @test nodes[1] == 0
        @test nodes[end] == 1
        # exact for the polynomials of degree 17 and below
        @test maximum(abs(sum(weights .* nodes .^ k) - one(T) / (k + 1)) for k in 0:17) <
              8 * eps(T)
    end

    # The largest relative error of `s²χ²` against `exact(x, v) = v⁻² ∫₀^v s f0(x, s) ds` over the
    # nodes of `Nx = 8`, `Lv = 3.6`, and the number of nodes where `χ = 0`.
    function start_error(f0, exact; Nv)
        problem = with_f0(landau(Float64), f0)
        basis = M.kvh_basis(problem, RationalChebyshevKvHAnsatz(; Nx = 8, Nv, Lv = 3.6))
        z0 = M.kvh_initial_state(basis, problem)
        errs = [abs(basis.s[j]^2 * z0[i + 8 * (j - 1)]^2 -
                    exact(basis.xs[i], basis.vs[j])) /
                exact(basis.xs[i], basis.vs[j]) for i in 1:8, j in 1:Nv]
        return maximum(errs), count(iszero, view(z0, 1:(8 * Nv)))
    end
    # A Maxwellian of width 0.02, narrower than every node of a fixed rule on `[0, 1]` at the
    # largest node `v ≈ 94` of `Nv = 41`.
    cold(x, v, p) = exp(-v^2 / (2 * 0.02^2)) / (sqrt(2π) * 0.02)
    cold_exact(x, v) = 0.02 * -expm1(-v^2 / (2 * 0.02^2)) / (sqrt(2π) * v^2)
    # The Landau Maxwellian, here at the largest node `v ≈ 4583` of `Nv = 2000`.
    maxwell(x, v, p) = (1 + 0.05cos(0.5x)) * exp(-v^2 / 2) / sqrt(2π)
    maxwell_exact(x, v) = (1 + 0.05cos(0.5x)) * -expm1(-v^2 / 2) / (sqrt(2π) * v^2)
    # The waterbag `f0 = 1` for `|v| < 1`: at `v ≈ ±2.016` of `Nv = 40`, its jump at `u = 1/|v|`
    # lies between the last node of a Gauss rule on `[0, 1]` and the end of the panel.
    waterbag(x, v, p) = abs(v) < 1 ? 1.0 : 0.0
    waterbag_exact(x, v) = abs(v) < 1 ? 0.5 : 1 / (2v^2)
    @testset "The start for any non-negative f0: $label, Nv = $Nv" for (label, f0, exact, Nv) in (
        ("cold Maxwellian", cold, cold_exact, 41),
        ("Landau", maxwell, maxwell_exact, 2000),
        ("waterbag", waterbag, waterbag_exact, 40),
        ("waterbag", waterbag, waterbag_exact, 400))
        err, nzero = start_error(f0, exact; Nv)
        @test nzero == 0
        @test err < 1.0e-12
    end

    @testset "The analytic gradient and its Jacobian, T = $T, vanhove = $vanhove" for T in (
            Float64, Float32),
        vanhove in (true, false)

        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7), vanhove)
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        t = T(1.5)
        g = M.kvh_gradient!(similar(z0), basis, z0, t)
        gfd = ForwardDiff.gradient(z -> M.kvh_hamiltonian(basis, z, t), z0)
        assert_no_upcast(g, T)
        assert_no_upcast(gfd, T)
        @test maximum(abs, g .- gfd) < (T === Float64 ? 1.0e-13 : 5.0e-5)
        J = ForwardDiff.jacobian(z -> M.kvh_gradient!(similar(z), basis, z, t), z0)
        H = ForwardDiff.hessian(z -> M.kvh_hamiltonian(basis, z, t), z0)
        assert_no_upcast(J, T)
        assert_no_upcast(H, T)
        @test maximum(abs, J .- H) / maximum(abs, H) < (T === Float64 ? 1.0e-12 : 5.0e-4)
    end

    # The defect of the Float64 audit, recorded in the Pareto records below.
    symp_defect = Ref(NaN)
    @testset "Ten steps of the compact case, T = $T" for T in (Float64, Float32)
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(problem, ansatz)
        z = M.kvh_initial_state(basis, problem)
        w_tot = basis.wx * basis.wchi
        norm0 = w_tot * sum(abs2, z)
        for n in 1:10
            z, residual, converged = M.kvh_step(basis, z, (n - 1) * T(0.05))
            @test converged
            assert_no_upcast(z, T)
            assert_no_upcast(residual, T)
            @test residual ≤ 8 * eps(T)
            @test abs(w_tot * sum(abs2, z) - norm0) / norm0 <
                  (T === Float64 ? 1.0e-13 : 5.0e-5)
        end
        if T === Float64
            z0 = M.kvh_initial_state(basis, problem)
            Q0, P0 = halves(z0)
            audit = symplecticity_defect(Q0, P0) do q, p
                halves(M.kvh_step(basis, vcat(q, p), 0.0)[1])
            end
            @test audit.defect < 1.0e-10
            symp_defect[] = audit.defect
        end
    end

    p64 = landau(Float64)
    f0, params = p64.initial_distribution, p64.params
    reference = reference_nonlinear_vp((x, v) -> f0(x, v, params), 4π, 6.0, 6.0, 0.05;
        Nx = 64, Nv = 128).E_pot
    runs = Dict{Tuple{Type, Int, Bool}, Any}()
    @testset "Weak Landau damping against the Strang reference, T = $T, Nv = $Nv" for (T, Nv, Lv) in (
        (Float64, 64, 3.6), (Float32, 64, 3.6), (Float64, 14, 2.0))
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 8, Nv, Lv = T(Lv), Vc = T(7))
        result = integrate(problem, ansatz)
        runs[(T, Nv, true)] = result
        @test result.converged isa Bool
        @test result.converged
        assert_no_upcast(Base.structdiff(result, NamedTuple{(:converged,)}), T)
        @test length(result.times) == length(result.electric_energy) ==
              length(result.kinetic_energy) == length(result.total_energy) ==
              length(result.norm) == 121
        @test length(result.residual) == 120
        @test result.times[end] ≈ 6
        @test result.total_energy == result.kinetic_energy .+ result.electric_energy
        @test maximum(result.residual) < (T === Float64 ? 1.0e-12 : 5.0e-4)
        @test maximum(abs.(result.norm .- result.norm[1])) / result.norm[1] <
              (T === Float64 ? 1.0e-12 : 5.0e-4)
        dE = energy_error(problem, ansatz, result)
        assert_no_upcast(dE, T)
        @test dE == M.relative_deviation(result.total_energy)
        if Nv == 64
            @test relerr(result.electric_energy, reference, 91) < 0.01
            @test relerr(result.electric_energy, reference) < 0.05
            @test maximum(dE) < 9.0e-4
        end
    end
    @testset "Nv = 64 against Nv = 14" begin
        @test relerr(runs[(Float64, 64, true)].electric_energy, reference) <
              0.35 * relerr(runs[(Float64, 14, true)].electric_energy, reference)
    end

    @testset "The KvN negative control" begin
        problem = landau(Float64)
        ansatz = RationalChebyshevKvHAnsatz(;
            Nx = 8, Nv = 64, Lv = 3.6, Vc = 7, vanhove = false)
        result = integrate(problem, ansatz)
        runs[(Float64, 64, false)] = result
        @test result.converged
        @test relerr(result.electric_energy, reference) >
              6 * relerr(runs[(Float64, 64, true)].electric_energy, reference)
    end

    @testset "The Pareto record of the Landau run" begin
        # Every record carries the defect of the Float64 audit of the compact case: the step is one
        # code for every basis, and a finite-difference audit at 1024 unknowns takes 4096 steps.
        records = map([("KvH Nv = 64", 64, true), ("KvH Nv = 14", 14, true),
            ("KvN Nv = 64", 64, false)]) do (label, Nv, vanhove)
            result = runs[(Float64, Nv, vanhove)]
            Lv = Nv == 64 ? 3.6 : 2.0
            ansatz = RationalChebyshevKvHAnsatz(; Nx = 8, Nv, Lv, Vc = 7, vanhove)
            (; label, dof = 2 * 8 * Nv, error = relerr(result.electric_energy, reference),
                rel_dE = maximum(energy_error(p64, ansatz, result)), cond_M = 1.0,
                R_perp = NaN, symp_defect = symp_defect[])
        end
        summary = pareto_frontier_summary(records)
        @test length(summary.rows) == 3
        row = only(filter(r -> r.label == "KvH Nv = 64", summary.rows))
        @test row.on_frontier
    end

    @testset "Value guards" begin
        @test_throws r"^ArgumentError: Nx must be at least 2, got 1$" RationalChebyshevKvHAnsatz(;
            Nx = 1, Nv = 8, Lv = 2.0)
        @test_throws r"^ArgumentError: Nv must be at least 2, got 1$" RationalChebyshevKvHAnsatz(;
            Nx = 8, Nv = 1, Lv = 2.0)
        @test_throws r"^ArgumentError: Lv must be a real number, not a Bool$" RationalChebyshevKvHAnsatz(;
            Nx = 8, Nv = 8, Lv = true)
        for Lv in (0.0, -1.0, Inf, NaN)
            @test_throws r"^ArgumentError: Lv must be finite and positive, got" RationalChebyshevKvHAnsatz(;
                Nx = 8, Nv = 8, Lv)
        end
        @test_throws r"^ArgumentError: Vc must be a real number, not a Bool$" RationalChebyshevKvHAnsatz(;
            Nx = 8, Nv = 8, Lv = 2.0, Vc = true)
        for Vc in (0.0, -1.0, -Inf, NaN)
            @test_throws r"^ArgumentError: Vc must be positive or Inf, got" RationalChebyshevKvHAnsatz(;
                Nx = 8, Nv = 8, Lv = 2.0, Vc)
        end
        a_int = RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 6, Lv = 2)
        @test a_int isa RationalChebyshevKvHAnsatz{Float64}
        @test a_int.Lv === 2.0
        @test a_int.Vc === Inf
        @test RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 6, Lv = 2.0f0, Vc = 7).Vc === 7.0f0

        short = landau(Float64; tend = 0.1)
        @test_throws r"^ArgumentError: problem element type Float64 does not match ansatz element type Float32$" integrate(
            short, RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 6, Lv = 2.0f0))
        a = RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 6, Lv = 2.0)
        neg(x, v, p) = -short.initial_distribution(x, v, p)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative, got -[0-9.e-]+ at \(" integrate(
            with_f0(short, neg), a)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative, got NaN at \(" integrate(
            with_f0(short, (x, v, p) -> NaN), a)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative, got Inf at \(" integrate(
            with_f0(short, (x, v, p) -> Inf), a)
        # A comb of period 2e-6 in `v`, which no 1000 panels resolve.
        comb(x, v, p) = isodd(floor(Int, 1.0e6 * v)) ? 1.0 : 0.0
        @test_throws r"^ArgumentError: the start integral at \(.+\) does not reach its tolerance in 1000 panels$" integrate(
            with_f0(short, comb), a)
        @test_throws r"^ArgumentError: the start has zero norm" integrate(
            with_f0(short, (x, v, p) -> 0.0), a)
        # At a subnormal `Lv` the weight `w_χ` and some nodes `vⱼ` underflow to 0.
        @test_throws r"^ArgumentError: the start has zero norm" integrate(
            short, RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 8, Lv = nextfloat(0.0)))
        @test_throws r"^ArgumentError: timespan \(0.0, 0.01\) and timestep 0.05 yield fewer than 1 step" integrate(
            with_f0(short, short.initial_distribution; timespan = (0.0, 0.01)), a)

        # The default `Vc = Inf` runs.
        result = integrate(short, a)
        @test result.converged
        @test length(result.times) == 3
        @test all(isfinite, result.total_energy)

        # The frame is sheared from the start of the timespan, so a later start gives the same run
        # at later times.
        later = integrate(with_f0(short, short.initial_distribution; timespan = (1.0, 1.1)), a)
        @test later.times ≈ [1.0, 1.05, 1.1]
        @test later.electric_energy ≈ result.electric_energy
        @test later.state ≈ result.state

        # A state of another length than `2 Nx Nv`.
        basis = M.kvh_basis(short, a)
        z0 = M.kvh_initial_state(basis, short)
        for z in (z0[1:(end - 1)], vcat(z0, 1.0))
            @test_throws r"^DimensionMismatch: the state has length \d+, not 2 Nx Nv = 48$" M.kvh_hamiltonian(
                basis, z, 0.0)
            @test_throws r"^DimensionMismatch: the state has length \d+, not 2 Nx Nv = 48$" M.kvh_gradient!(
                similar(z0), basis, z, 0.0)
        end
    end

    @testset "A failed step clears converged, and the run goes on" begin
        # Two steps of `h = 50` on a strong perturbation: no Newton solve converges.
        problem = NonlinearVlasovPoisson.landau_damping(;
            T = Float64, alpha = 0.9, k = 0.5, timespan = (0.0, 100.0), timestep = 50.0)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = 2.0, Vc = 7.0)
        result = integrate(problem, ansatz)
        @test !result.converged
        @test length(result.times) == length(result.electric_energy) ==
              length(result.kinetic_energy) == length(result.total_energy) ==
              length(result.norm) == 3
        @test length(result.residual) == 2
        @test maximum(result.residual) > 8 * eps(Float64)
        @test result.times[end] == 100
    end

    @testset "Inference and JET, T = $T" for T in (Float64, Float32)
        problem = landau(T; tend = 0.1)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        @test (@inferred M.kvh_hamiltonian(basis, z0, T(1.5))) isa T
        @test (@inferred M.kvh_gradient!(similar(z0), basis, z0, T(1.5))) isa Vector{T}
        @test (@inferred M.kvh_step(basis, z0, zero(T))) isa Tuple{Vector{T}, T, Bool}
        result = @inferred integrate(problem, ansatz)
        assert_no_upcast(Base.structdiff(result, NamedTuple{(:converged,)}), T)
        if JET.JET_AVAILABLE
            JET.@test_opt target_modules = (MultisymplecticIntegrators,) M.kvh_step(
                basis, z0, zero(T))
        else
            @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
        end
    end

    @testset "The type is not a SpaceTimeAnsatz" begin
        @test !(RationalChebyshevKvHAnsatz <: SpaceTimeAnsatz)
    end
end
