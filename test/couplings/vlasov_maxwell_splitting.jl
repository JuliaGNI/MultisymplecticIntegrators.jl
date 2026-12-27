using MultisymplecticIntegrators
using Test

const M = MultisymplecticIntegrators

@testset "Vlasov–Maxwell splitting numerical guards" begin
    @testset "Magnetic energy avoids 0 * Inf at small k, $T" for (T, k) in (
        (Float64, 1.0e-200), (Float32, 1.0f-25))
        problem = VlasovMaxwell1D2VProblem(;
            timespan = (zero(T), one(T)), timestep = T(0.1), k)
        method = VlasovMaxwellSplitting(; nx = 8, nv = 16)
        res = integrate(problem, method)
        L = xspan(problem)[2]
        @test all(isfinite, res.Bz_energy)
        @test isapprox(res.Bz_energy[1], (L / 4) * problem.beta0^2; rtol = 8 * eps(T))
        @test !any(isnan, res.total_energy)

        # Direct diagnostic check with both Ac and As large so both (km * Ac)^2 and (km * As)^2 run
        s = M._vm_setup(problem, method)
        s.Ac[1] = T(0.75) / k
        s.As[1] = T(1.25) / k
        _, _, _, EBz, _, _ = M._vm_diagnostics(s)
        @test isfinite(EBz)
        @test isapprox(EBz, (L / 4) * (T(0.75)^2 + T(1.25)^2); rtol = 8 * eps(T))
    end

    @testset "Loaded initial state finiteness guard, $T" for (T, beta0, k) in (
        (Float64, 1.0e300, 1.0e-10), (Float32, 1.0f30, 1.0f-10))
        problem = VlasovMaxwell1D2VProblem(;
            timespan = (zero(T), one(T)), timestep = T(0.1), beta0, k)
        method = VlasovMaxwellSplitting(; nx = 8, nv = 16)
        @test_throws r"^ArgumentError: the loaded initial state is not finite$" M._vm_setup(
            problem, method)
        @test_throws r"^ArgumentError: the loaded initial state is not finite$" integrate(
            problem, method)
    end

    @testset "Loaded velocity overflow caught before stepping" begin
        problem_v = VlasovMaxwell1D2VProblem(; timespan = (0.0f0, 1.0f0),
            timestep = 0.1f0, v_beam = floatmax(Float32),
            sigma = (0.02f0, floatmax(Float32) / 2))
        @test_throws r"^ArgumentError: the loaded initial state is not finite$" M._vm_setup(
            problem_v, VlasovMaxwellSplitting(; nx = 2, nv = 4))
    end
end
