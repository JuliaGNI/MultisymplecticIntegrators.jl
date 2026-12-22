using ForwardDiff: ForwardDiff
using LinearAlgebra: I, det, norm
using MultisymplecticIntegrators
using SpecialFunctions: erfcinv
using Test

const M = MultisymplecticIntegrators

include("../helpers/allocations.jl")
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

# The radical inverse of `i` in base `b`, in Float64.
function radical_inverse(i, b)
    r, f = 0.0, 1.0 / b
    while i > 0
        r += f * (i % b)
        i ÷= b
        f /= b
    end
    return r
end

# The minimum-of-5 warm bytes that `integrate` allocates.
allocated_run(problem, method) = min_allocated(integrate, problem, method)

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

    @testset "The Halton sampler in 3D3V, $T" for T in (Float64, Float32)
        # A shifted box whose sides differ, and velocity intervals with the centre `(1, 0, -1)`.
        f0(x, y, z, vx, vy, vz, p) = (1 + 0.25 * cos(0.3 * x + 0.4 * y + 0.5 * z)) *
                                     exp(-(vx^2 + vy^2 + vz^2) / 2) / (2π)^1.5
        problem = LowVlasov3DProblem(; initial_distribution = f0,
            timespan = (zero(T), T(0.2)), timestep = T(0.1),
            xspan = ((T(-1.5), T(2.5)), (T(0.5), T(3.5)), (T(2), T(7))),
            vspan = ((T(-5), T(7)), (T(-6), T(6)), (T(-6), T(4))))
        a, b = first.(xspan(problem)), last.(xspan(problem))
        vc = (1.0, 0.0, -1.0)
        V3 = prod(b .- a)
        σ = 1.2
        p = sample_particles(HaltonSampler(npairs = 3, sigma = σ), problem)
        @test size(p.positions) == size(p.velocities) == (3, 24)
        @test length(p.weights) == 24
        assert_no_upcast(p, T)
        @test isapprox(sum(p.weights), V3; rtol = 16 * eps(T))
        g(v) = prod(exp(-((v[j] - vc[j]) / σ)^2 / 2) / (sqrt(2π) * σ) for j in 1:3)
        ratios = Float64[]
        for i in 1:3
            # The positions take the bases 2, 3, 5 and the velocities 7, 11, 13.
            x = ntuple(j -> a[j] + (b[j] - a[j]) * radical_inverse(i, (2, 3, 5)[j]), 3)
            u = ntuple(j -> σ * -sqrt(2) * erfcinv(2 * radical_inverse(i, (7, 11, 13)[j])), 3)
            # The sign patterns `(+, +, +)` first, then the binary count: bit `j - 1` flips `v_j`.
            for bits in 0:7
                s = ntuple(j -> isodd(bits >> (j - 1)) ? -1 : 1, 3)
                v = vc .+ s .* u
                n = 8 * (i - 1) + bits + 1
                @test isapprox(p.positions[:, n], collect(x); rtol = 4 * eps(T))
                @test isapprox(p.velocities[:, n], collect(v); rtol = 8 * eps(T))
                push!(ratios, f0(x..., v..., nothing) / g(v))
            end
        end
        @test isapprox(p.weights, V3 .* ratios ./ sum(ratios); rtol = 64 * eps(T))
        # Radical inverses written out by hand, in the bases 2, 3, 5 and 7, 11, 13, at indices
        # with two digits or more in the bases 5 to 13, so that a wrong base or a digit string
        # that is not reversed fails: `14 = 13₁₁` gives `r₁₁(14) = 3/11 + 1/121`, not `14/121`.
        literals = (7 => (7 // 8, 5 // 9, 11 // 25, 1 // 49, 7 // 11, 7 // 13),
            8 => (1 // 16, 8 // 9, 16 // 25, 8 // 49, 8 // 11, 8 // 13),
            13 => (11 // 16, 13 // 27, 17 // 25, 43 // 49, 23 // 121, 1 // 169),
            14 => (7 // 16, 22 // 27, 22 // 25, 2 // 49, 34 // 121, 14 // 169))
        p14 = sample_particles(HaltonSampler(npairs = 14, sigma = σ), problem)
        for (i, r) in literals, j in 1:3
            # The node `(+, +, +)` of base node `i`.
            n = 8 * (i - 1) + 1
            # The digit sum of at most four digits in Float64, about 8 roundings of `eps / 2`,
            # then `r` to `T`, the product and the sum, each `eps(T) / 2` of `|x_a| + L r`.
            Lj = b[j] - a[j]
            x = a[j] + Lj * Float64(r[j])
            @test abs(p14.positions[j, n] - x) ≤ 4 * eps(T) * (abs(a[j]) + Lj * r[j])
            # The same digit-sum error carried through `Φ⁻¹` by its derivative `1 / φ(z)`, and
            # `σ`, `Φ⁻¹`, the product and the sum `v_c + u` rounded to `T`.
            z = -sqrt(2) * erfcinv(2 * Float64(r[3 + j]))
            u = σ * z
            tol = σ * 4 * eps() * r[3 + j] * sqrt(2π) * exp(z^2 / 2) +
                  2 * eps(T) * (abs(vc[j]) + abs(u))
            @test abs(p14.velocities[j, n] - (vc[j] + u)) ≤ tol
        end
        # A small normal `σ`: the weights still sum to the volume.
        @test floatmin(T) ≤ T(1e-20)
        p_small = sample_particles(HaltonSampler(npairs = 5, sigma = 1e-20), problem)
        @test all(isfinite, p_small.weights)
        @test isapprox(sum(p_small.weights), V3; rtol = 16 * eps(T))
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

    @testset "The guards in 3D3V, $T" for T in (Float64, Float32)
        problem = NonlinearVlasovPoisson.oblique_landau_3d(; T, timespan = (
            zero(T), T(0.2)))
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
        # A node inside vspan[1] and vspan[2] but outside the narrower vspan[3].
        @test throws_argument(
            r"^HaltonSampler places a node at v_3 = .* outside vspan\[3\]",
            () -> sample_particles(HaltonSampler(npairs = 1500),
                NonlinearVlasovPoisson.oblique_landau_3d(; T, vmax = (T(6), T(6), T(2)))))
        # The default modes of a 3D problem, in a short run at round-off.
        p0 = sample_particles(halton, problem)
        for (_, c) in ND_COUPLINGS
            r = run(c)()
            @test r.converged
            @test size(r.coefficients, 1) == 32
            for field_name in FLOAT_FIELDS
                assert_no_upcast(getfield(r, field_name), T)
            end
            @test r.positions != p0.positions
            # The 3D bound of the Gauss residual, scaled by `eps(T) / eps(Float64)`.
            @test maximum(r.gauss_residual) < 1e-13 * eps(T) / eps(Float64)
            for j in 1:3
                @test abs(r.momentum[j, 1]) ≤
                      16 * eps(T) * sum(p0.weights .* abs.(p0.velocities[j, :]))
            end
        end
        # A box of side about 1e6, where `C_m²` overflows in Float32 and the energy does not.
        big_box = NonlinearVlasovPoisson.oblique_landau_3d(; T,
            k = (T(1 / 6) / T(1e6), T(1 / 3) / T(1e6), T(1 / 3) / T(1e6)),
            alpha = T(0.25), timespan = (zero(T), T(0.2)))
        r_big = integrate(big_box,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler = halton),
                ComposedFlowMapVlasov()))
        @test r_big.converged
        @test all(isfinite, r_big.electric_energy) && all(>(0), r_big.electric_energy)
    end
end
