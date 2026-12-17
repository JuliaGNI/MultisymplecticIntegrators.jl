using ForwardDiff: ForwardDiff
using LinearAlgebra: I, det, norm
using MultisymplecticIntegrators
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/nonlinear_vp_reference.jl")

# The two couplings of the generating-function ansatz in d > 1, by name.
const ND_COUPLINGS = (
    "poincare2" => PoincareGeneratingVlasov(order = 2), "composed" =>
        ComposedFlowMapVlasov())

# The floating-point fields of the result of `integrate`.
const FLOAT_FIELDS = (:times, :electric_energy, :kinetic_energy, :total_energy, :momentum,
    :gauss_residual, :coefficients, :positions, :velocities, :weights, :min_caustic)

# The modes of the 3D runs: the oblique wavevector and its harmonics, then four transverse modes.
const MODES_3D = [(1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4),
    (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 0)]

# Whether `f()` throws an `ArgumentError` whose message matches `pattern`; the type and the message
# come from one call, and another exception or none gives `false`.
function throws_argument(pattern::Regex, f)
    try
        f()
    catch e
        return e isa ArgumentError && occursin(pattern, e.msg)
    end
    return false
end

function relative_drift(r)
    maximum(abs.(r.total_energy .- r.total_energy[1])) / abs(r.total_energy[1])
end
relative_error(a, b) = norm(a .- b) / norm(b)

landau_f0(alpha; k = 0.5) = (x, v) -> (1 + alpha * cos(k * x)) * exp(-v^2 / 2) / sqrt(2π)

# The Fourier field of the modes `modes` on the spatial box of a problem.
function field_of(problem, modes)
    spans = xspan(problem)
    return M._FourierFieldND{length(spans), eltype(first(spans))}(
        first.(spans), last.(spans) .- first.(spans), modes)
end

# The step map `(x, v) ↦ (x_{n+1}, v_{n+1})` of a coupling on the fixed field of `θ`, unwrapped.
function step_map(c, f::M._FourierFieldND{D}, θ, h) where {D}
    return z -> begin
        x1, v1, _, _, _ = M._particle_step(
            c, f, θ, ntuple(j -> z[j], Val(D)), ntuple(j -> z[D + j], Val(D)), h)
        [x1..., v1...]
    end
end

# The symplecticity defect `‖DΦᵀ J DΦ - J‖_max` of one step at the phase-space point `z`.
function symplectic_defect(c, f::M._FourierFieldND{D}, θ, h, z) where {D}
    DΦ = ForwardDiff.jacobian(step_map(c, f, θ, h), z)
    J = [zeros(D, D) I(D); -I(D) zeros(D, D)]
    return maximum(abs.(DΦ' * J * DΦ .- J))
end

# A caller's sampler that returns every node of `inner` twice, each with half its weight: the same
# field with twice the particles.
struct DoubledSampler{S}
    inner::S
end
function M.sample_particles(s::DoubledSampler, problem::LowVlasov3DProblem)
    p = sample_particles(s.inner, problem)
    return (; positions = repeat(p.positions; inner = (1, 2)),
        velocities = repeat(p.velocities; inner = (1, 2)),
        weights = repeat(p.weights ./ 2; inner = 2))
end

# The bytes that a warm `integrate` allocates.
function allocated_run(problem, method)
    (integrate(problem, method); @allocated integrate(problem, method))
end

@testset "Generating-function Vlasov 3D3V (Fourier field, particles)" begin
    k0 = 0.5 / sqrt(3)
    landau = NonlinearVlasovPoisson.oblique_landau_3d(; k = (k0, k0, k0), alpha = 0.25,
        vmax = 5, timespan = (0, 10), timestep = 0.1)
    spans = xspan(landau)
    L = last.(spans) .- first.(spans)
    V = prod(L)
    sampler = HaltonSampler(npairs = 1080, sigma = 1)
    ansatz = GeneratingFunctionVlasovAnsatz(; sampler, modes = MODES_3D)
    p0 = sample_particles(sampler, landau)
    field = field_of(landau, MODES_3D)
    ref = reference_nonlinear_vp(landau_f0(0.25), 4π, 6.0, 10.0, 0.1;
        Nx = 64, Nv = 128).E_pot ./ 4π
    # The energy `Σ V |k_m|² (a_m² + b_m²) / 4` of the transverse modes 5 to 8 of `θ`.
    ks = [2π .* m ./ L for m in MODES_3D]
    transverse(θ) = sum(V * sum(abs2, ks[m]) * (θ[m]^2 + θ[8 + m]^2) / 4 for m in 5:8)

    @testset "Oblique Landau damping against the 1D reference: $name" for (name, c) in ND_COUPLINGS
        r = integrate(landau, SpaceTimeGalerkin(ansatz, c))
        @test r.converged
        @test symplectic_defect(c, field, r.coefficients[:, 1], 0.1,
            [p0.positions[:, 1]; p0.velocities[:, 1]]) < 1e-13
        @test maximum(r.gauss_residual) < 1e-13
        @test relative_drift(r) < 1e-3
        @test relative_error(r.electric_energy ./ V, ref) < 0.08
        @test maximum(transverse, eachcol(r.coefficients)) < 0.02 * r.electric_energy[1]
        @test size(r.positions) == size(r.velocities) == (3, 8640)
        @test size(r.momentum) == (3, 101)
        @test size(r.coefficients) == (16, 100)
        @test all(first.(spans) .≤ minimum(r.positions; dims = 2) .≤
                  maximum(r.positions; dims = 2) .< last.(spans))
    end

    @testset "No grid in the step, $T" for T in (Float64, Float32)
        problem(t1) = NonlinearVlasovPoisson.oblique_landau_3d(;
            T, k = (T(k0), T(k0), T(k0)),
            alpha = T(0.25), vmax = T(5), timespan = (zero(T), T(t1)), timestep = T(0.1))
        problem₁, problem₂ = problem(0.1), problem(0.2)
        S₁ = HaltonSampler(npairs = 135)
        S₂ = DoubledSampler(S₁)
        for (_, c) in ND_COUPLINGS
            method(S) = SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(;
                    sampler = S, modes = MODES_3D), c)
            r₁ = integrate(problem₂, method(S₁))
            r₂ = integrate(problem₂, method(S₂))
            @test r₁.converged && r₂.converged
            for field_name in FLOAT_FIELDS
                assert_no_upcast(getfield(r₁, field_name), T)
            end
            # The doubled sampler gives the same field.
            @test isapprox(r₂.coefficients, r₁.coefficients; rtol = 64 * eps(T))
            a(S) = allocated_run(problem₂, method(S)) - allocated_run(problem₁, method(S))
            # The particle-independent memory of one step: `O((2M)²)` words for `M = 8` modes,
            # far below a grid of `8^6` words.
            @test 2 * a(S₁) - a(S₂) ≤ 64 * 1024
        end
    end

    @testset "The small determinant and solve, $T" for T in (Float64, Float32)
        A2 = ((T(1.3), T(-0.4)), (T(0.7), T(2.1)))
        A3 = (
            (T(1.3), T(-0.4), T(0.2)), (T(0.7), T(2.1), T(-0.6)), (T(0.5), T(0.9), T(1.7)))
        for (A, r) in ((A2, (T(0.3), T(-1.1))), (A3, (T(0.3), T(-1.1), T(0.8))))
            D = length(A)
            Am = [A[i][j] for i in 1:D, j in 1:D]
            s = M._small_solve(A, r)
            @test typeof(s) === NTuple{D, T}
            @test isapprox(M._small_det(A), det(Am); rtol = 16 * eps(T))
            @test isapprox(collect(s), Am \ collect(r); rtol = 64 * eps(T))
        end
    end

    @testset "The guards in 3D3V" begin
        problem = NonlinearVlasovPoisson.oblique_landau_3d(; timespan = (0, 0.2))
        halton = HaltonSampler(npairs = 20)
        run(c; kwargs...) = () -> integrate(problem,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = halton, kwargs...),
                c))
        @test throws_argument(
            r"^PoincareGeneratingVlasov\(order = 4\) runs on 1D1V problems only",
            run(PoincareGeneratingVlasov(order = 4)))
        @test throws_argument(r"^modes of length 2 do not match the 3 dimensions",
            run(ComposedFlowMapVlasov(); modes = [(1, 0)]))
        @test throws_argument(r"^nmodes sets the modes of a 1D1V problem only",
            run(ComposedFlowMapVlasov(); nmodes = 4))
        @test throws_argument(
            r"^QuietStartSampler stratifies 1D1V problems only, got a 3D3V",
            () -> integrate(problem,
                SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(;
                        sampler = QuietStartSampler(nx = 4, nv = 4)),
                    ComposedFlowMapVlasov())))
        # The default modes of a 3D problem.
        r = run(ComposedFlowMapVlasov())()
        @test r.converged
        @test size(r.coefficients, 1) == 32
    end
end
