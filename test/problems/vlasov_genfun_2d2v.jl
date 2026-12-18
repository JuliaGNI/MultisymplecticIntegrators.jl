using ForwardDiff: ForwardDiff
using JET
using LinearAlgebra: I, norm
using MultisymplecticIntegrators
using SpecialFunctions: erfcinv
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/nonlinear_vp_reference.jl")

# The two couplings of the generating-function ansatz in d > 1, by name.
const ND_COUPLINGS = (
    "composed" => ComposedFlowMapVlasov(), "poincare2" =>
        PoincareGeneratingVlasov(order = 2))

# The floating-point fields of the result of `integrate`.
const FLOAT_FIELDS = (:times, :electric_energy, :kinetic_energy, :total_energy, :momentum,
    :gauss_residual, :coefficients, :positions, :velocities, :weights, :min_caustic)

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

# A caller's sampler that returns a stored particle set.
struct StoredSampler{P}
    particles::P
end
M.sample_particles(s::StoredSampler, ::LowVlasov2DProblem) = s.particles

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

@testset "Generating-function Vlasov 2D2V (Fourier field, particles)" begin
    k0 = 0.5 / sqrt(2)
    landau = NonlinearVlasovPoisson.oblique_landau_2d(;
        k = (k0, k0), alpha = 0.25, vmax = 5.5, timespan = (0, 12), timestep = 0.1)
    (x_a, x_b), (y_a, y_b) = xspan(landau)
    Lx, Ly = x_b - x_a, y_b - y_a
    sampler = HaltonSampler(npairs = 1500, sigma = 1)
    ansatz = GeneratingFunctionVlasovAnsatz(; sampler)
    p0 = sample_particles(sampler, landau)
    runs = Dict(name => integrate(landau, SpaceTimeGalerkin(ansatz, c))
    for (name, c) in ND_COUPLINGS)
    field = field_of(landau, M._default_modes(Val(2)))
    # The 1D reference is per unit length of its `4π` box.
    ref = reference_nonlinear_vp(landau_f0(0.25), 4π, 6.0, 12.0, 0.05;
        Nx = 64, Nv = 128).E_pot[1:2:end] ./ 4π
    errors = Dict(name => relative_error(r.electric_energy ./ (Lx * Ly), ref)
    for (name, r) in runs)
    defects = Dict(name => symplectic_defect(
                       c, field, runs[name].coefficients[:, 1],
                       0.1, [1.1, 2.3, 0.4, -0.7])
    for (name, c) in ND_COUPLINGS)

    @testset "Oblique Landau damping against the 1D reference: $name" for (name, c) in ND_COUPLINGS
        r = runs[name]
        @test r.converged
        @test defects[name] < 1e-13
        @test maximum(r.gauss_residual) < 1e-12
        @test relative_drift(r) < 5e-3
        @test errors[name] < 0.15
        if c isa PoincareGeneratingVlasov
            @test 0.9 < r.min_caustic < 1
        else
            @test r.min_caustic == 1
        end
        # The `2^d` reflections cancel the initial momentum in each component.
        for j in 1:2
            @test abs(r.momentum[j, 1]) ≤
                  16 * eps() * sum(p0.weights .* abs.(p0.velocities[j, :]))
        end
        @test all(x_a .≤ r.positions[1, :] .< x_b)
        @test all(y_a .≤ r.positions[2, :] .< y_b)
        @test r.velocities != p0.velocities
        @test size(r.positions) == size(r.velocities) == (2, 6000)
        @test size(r.momentum) == (2, 121)
        @test size(r.coefficients) == (12, 120)
        @test r.times ≈ collect(0:0.1:12)
        @test r.weights == p0.weights
        # The kinetic energy `½ Σ w |v|²` and the momentum `Σ w v` at `t_0` and at the end, from
        # the particles; a sum of `n` terms in another order differs by at most `n eps` of the sum
        # of their magnitudes.
        n = length(p0.weights)
        for (k, V) in ((1, p0.velocities), (121, r.velocities))
            ek = sum(r.weights .* vec(sum(abs2, V; dims = 1))) / 2
            @test abs(r.kinetic_energy[k] - ek) ≤ n * eps() * ek
            for j in 1:2
                scale = sum(r.weights .* abs.(V[j, :]))
                @test abs(r.momentum[j, k] - sum(r.weights .* V[j, :])) ≤ n * eps() * scale
            end
        end
    end

    @testset "Pareto record" begin
        # The 3-axis record of the two runs: the degrees of freedom, the accuracy and the drift,
        # and the symplecticity defect.
        records = [(; label = name, dof = 12, error = errors[name],
                       rel_dE = relative_drift(runs[name]), symp_defect = defects[name])
                   for (name, _) in ND_COUPLINGS]
        rows = pareto_frontier_summary(records).rows
        @test length(rows) == 2
        @test all(row -> row.dof == 12, rows)
        @test all(row -> row.error == errors[row.label], rows)
        @test all(row -> row.symp_defect == defects[row.label], rows)
    end

    @testset "The Halton sampler in 2D2V, $T" for T in (Float64, Float32)
        problem = NonlinearVlasovPoisson.oblique_landau_2d(;
            T, k = (T(0.3), T(0.4)), alpha = T(0.25), vmax = T(5.5))
        σ = 1.3
        p = sample_particles(HaltonSampler(npairs = 3, sigma = σ), problem)
        (a1, b1), (a2, b2) = xspan(problem)
        V = (b1 - a1) * (b2 - a2)
        @test size(p.positions) == size(p.velocities) == (2, 12)
        @test length(p.weights) == 12
        assert_no_upcast(p, T)
        @test isapprox(sum(p.weights), V; rtol = 16 * eps(T))
        f0(x, v) = (1 + 0.25 * cos(0.3 * x[1] + 0.4 * x[2])) * exp(-sum(abs2, v) / 2) / (2π)
        g(v) = prod(exp(-(vj / σ)^2 / 2) / (sqrt(2π) * σ) for vj in v)
        ratios = Float64[]
        for i in 1:3
            x = (a1 + (b1 - a1) * radical_inverse(i, 2),
                a2 + (b2 - a2) * radical_inverse(i, 3))
            u = (σ * -sqrt(2) * erfcinv(2 * radical_inverse(i, 5)),
                σ * -sqrt(2) * erfcinv(2 * radical_inverse(i, 7)))
            # The sign patterns `(+, +)` first, then the binary count: bit `j - 1` flips `v_j`.
            for (b, s) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1)))
                n = 4 * (i - 1) + b
                @test isapprox(p.positions[:, n], collect(x); rtol = 4 * eps(T))
                @test isapprox(p.velocities[:, n], collect(s .* u); rtol = 8 * eps(T))
                push!(ratios, f0(x, s .* u) / g(s .* u))
            end
        end
        @test isapprox(p.weights, V .* ratios ./ sum(ratios); rtol = 64 * eps(T))
        # Radical inverses written out by hand, in the bases 2, 3, 5 and 7, at indices with two
        # digits or more in the bases 5 and 7, so that a wrong base or a digit string that is
        # not reversed fails: `7 = 12₅` gives `r₅(7) = 2/5 + 1/25`, not `7/25`.
        literals = (7 => (7 // 8, 5 // 9, 11 // 25, 1 // 49),
            8 => (1 // 16, 8 // 9, 16 // 25, 8 // 49),
            13 => (11 // 16, 13 // 27, 17 // 25, 43 // 49),
            14 => (7 // 16, 22 // 27, 22 // 25, 2 // 49))
        p14 = sample_particles(HaltonSampler(npairs = 14, sigma = σ), problem)
        a, L = (a1, a2), (b1 - a1, b2 - a2)
        for (i, r) in literals, j in 1:2
            # The node `(+, +)` of base node `i`.
            n = 4 * (i - 1) + 1
            # The digit sum of at most four digits in Float64, about 8 roundings of `eps / 2`,
            # then `r` to `T`, the product and the sum, each `eps(T) / 2` of `|x_a| + L r`.
            x = a[j] + L[j] * Float64(r[j])
            @test abs(p14.positions[j, n] - x) ≤ 4 * eps(T) * (abs(a[j]) + L[j] * r[j])
            # The same digit-sum error carried through `Φ⁻¹` by its derivative `1 / φ(z)`, and
            # `σ`, `Φ⁻¹` and the product rounded to `T`; `v_c = 0` here.
            z = -sqrt(2) * erfcinv(2 * Float64(r[2 + j]))
            u = σ * z
            tol = σ * 4 * eps() * r[2 + j] * sqrt(2π) * exp(z^2 / 2) + 2 * eps(T) * abs(u)
            @test abs(p14.velocities[j, n] - u) ≤ tol
        end
    end

    @testset "Default modes" begin
        @test M._default_modes(Val(2)) == [(-1, 1), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)]
        modes3 = M._default_modes(Val(3))
        @test length(modes3) == 16
        @test issorted(modes3)
        @test all(m -> sum(abs2, m) ≤ 4 && m[findlast(!iszero, m)] > 0, modes3)
        @test length(unique(modes3)) == 16
    end

    # The fixed potential of the derivative and caustic testsets: the modes `(1, 0)`, `(0, 1)`,
    # `(1, 1)` and `(-1, 1)`, with sine and cosine parts, on the shifted box
    # `(-3.1, 4.8) × (1.3, 20.2)`, whose sides differ, so that each axis has its own origin and
    # length.
    fixed_modes = [(1, 0), (0, 1), (1, 1), (-1, 1)]
    fixed_field(T, modes) = M._FourierFieldND{2, T}((T(-3.1), T(1.3)), (T(7.9), T(18.9)), modes)

    @testset "Hand-coded derivatives against ForwardDiff, $T" for T in (Float64, Float32)
        f = fixed_field(T, fixed_modes)
        θ = T[0.8, 0.5, 0.3, -0.2, 0.1, -0.4, 0.25, 0.15]
        xa, ya = T(-3.1), T(1.3)
        ks = [T(2π) .* m ./ (T(7.9), T(18.9)) for m in fixed_modes]
        φ(x) = sum(θ[m] * cos(ks[m][1] * (x[1] - xa) + ks[m][2] * (x[2] - ya)) +
                   θ[4 + m] * sin(ks[m][1] * (x[1] - xa) + ks[m][2] * (x[2] - ya))
        for m in 1:4)
        for x in ((T(-2.8), T(1.5)), (T(2.0), T(11.7)), (T(4.6), T(19.9)))
            g, H = M._phi_derivatives(f, θ, x, (zero(T), zero(T)))
            gref = ForwardDiff.gradient(φ, collect(x))
            Href = ForwardDiff.hessian(φ, collect(x))
            # Each side rounds the phase and a mode term a few times; 64 roundings of
            # `eps(T)/2` of the majorant `Σ_m |k_m|^j (|a_m| + |b_m|) (1 + |k_m| ‖x‖₁)` cover both.
            scale(j) = sum(norm(ks[m])^j * (abs(θ[m]) + abs(θ[4 + m])) *
                           (1 + norm(ks[m]) * sum(abs, x)) for m in 1:4)
            @test all(abs.(collect(g) .- gref) .≤ 32 * eps(T) * scale(1))
            @test all(abs.([H[i][j] for i in 1:2, j in 1:2] .- Href) .≤
                      32 * eps(T) * scale(2))
            @test abs(H[1][2] - H[2][1]) ≤ 32 * eps(T) * scale(2)
            @test typeof(g[1]) === typeof(H[1][2]) === T
        end
    end

    # The box of the clause, `(0, 2π/k0)²`, and the shifted box of the derivative testset.
    caustic_boxes(T) = (((zero(T), zero(T)), (T(2π / k0), T(2π / k0))),
        ((T(-3.1), T(1.3)), (T(7.9), T(18.9))))

    @testset "The caustic margin in 2D, $T, box $ibox" for T in (Float64, Float32),
        ibox in 1:2

        xa, L = caustic_boxes(T)[ibox]
        modes = [(1, 0), (0, 1), (1, 1)]
        f = M._FourierFieldND{2, T}(xa, L, modes)
        θ = T[0.8, 0.5, 0.3, 0, 0, 0]
        h = T(0.4)
        # The particle `(0.3, 0.2)` of the clause, at that offset from `x_a`.
        x0, v0 = xa .+ (T(0.3), T(0.2)), (zero(T), zero(T))
        x1, v1, dm, caustic, converged = M._particle_step(
            PoincareGeneratingVlasov(), f, θ, x0, v0, h)
        @test converged
        @test x1 != x0
        @test v1 != v0
        @test typeof(caustic) === T
        @test typeof(x1) === typeof(v1) === typeof(dm) === NTuple{2, T}
        ks = [T(2π) .* m ./ L for m in modes]
        φ(x) = sum(θ[m] * cos(ks[m][1] * (x[1] - xa[1]) + ks[m][2] * (x[2] - xa[2]))
        for m in 1:3)
        x̄ = collect(x0 .+ dm)
        # The midpoint is the average of the two ends of the step.
        @test isapprox(x̄, collect((x0 .+ x1) ./ 2); rtol = 4 * eps(T))
        A = ForwardDiff.hessian(φ, x̄)
        H_G = [A zeros(T, 2, 2); zeros(T, 2, 2) I(2)]
        @test abs(caustic - caustic_margin(H_G, h).det_margin) ≤ 8 * eps(T) * 4
        # The margin reads the whole Hessian, not its first diagonal entry.
        @test abs(caustic - (1 + h^2 / 4 * A[1, 1])) > 1e3 * eps(T)
    end

    @testset "The order of modes is the order of the coefficients' rows, $T" for T in (
        Float64, Float32)
        # The Float64 bound `1e-12`, scaled by `eps(T) / eps(Float64)` as the Float32 bounds of
        # the clauses are.
        rtol = 1e-12 * eps(T) / eps(Float64)
        short = NonlinearVlasovPoisson.landau_damping(;
            T, k = T(0.5), alpha = T(0.25), timespan = (zero(T), T(0.3)), timestep = T(0.1))
        one_d(; kwargs...) = integrate(short,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 100),
                    kwargs...),
                PoincareGeneratingVlasov()))
        r_n = one_d(nmodes = 3)
        r_d = one_d()
        r_m = one_d(modes = [(3,), (1,), (2,)])
        r_neg = one_d(modes = [(1,), (-2,)])
        @test r_n.converged && r_d.converged && r_m.converged && r_neg.converged
        for r in (r_n, r_d, r_m, r_neg), field_name in FLOAT_FIELDS

            assert_no_upcast(getfield(r, field_name), T)
        end
        @test size(r_d.coefficients, 1) == 12
        @test isapprox(r_m.coefficients, r_n.coefficients[[3, 1, 2, 6, 4, 5], :]; rtol)
        @test isapprox(r_m.electric_energy, r_n.electric_energy; rtol)
        # The mode `-2` has the cosine coefficient of `2` and the negated sine coefficient.
        r_2 = one_d(nmodes = 2)
        @test isapprox(r_neg.coefficients, r_2.coefficients .* [1, 1, 1, -1]; rtol)

        problem = NonlinearVlasovPoisson.oblique_landau_2d(; T, timespan = (
            zero(T), T(0.2)))
        two_d(modes) = integrate(problem,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 50), modes),
                ComposedFlowMapVlasov()))
        r_a = two_d([(1, 0), (1, 1), (0, 1)])
        r_b = two_d([(0, 1), (1, 0), (1, 1)])
        @test r_a.converged && r_b.converged
        for r in (r_a, r_b), field_name in FLOAT_FIELDS

            assert_no_upcast(getfield(r, field_name), T)
        end
        @test isapprox(r_b.coefficients, r_a.coefficients[[3, 1, 2, 6, 4, 5], :]; rtol)
    end

    @testset "The guards, $T" for T in (Float64, Float32)
        short(; kwargs...) = NonlinearVlasovPoisson.oblique_landau_2d(;
            T, timespan = (zero(T), T(0.2)), kwargs...)
        problem = short()
        halton = HaltonSampler(npairs = 20)
        run(p, c = PoincareGeneratingVlasov(); kwargs...) = () -> integrate(p,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = halton, kwargs...),
                c))

        @test throws_argument(r"^the generating-function couplings need B0 == 0",
            run(short(B0 = T(0.5))))
        @test throws_argument(r"^the generating-function couplings need B0 == 0",
            run(short(B0 = T(0.5)), ComposedFlowMapVlasov()))
        @test run(short(B0 = -zero(T)))().converged
        @test throws_argument(
            r"^PoincareGeneratingVlasov\(order = 4\) runs on 1D1V problems only",
            run(problem, PoincareGeneratingVlasov(order = 4)))
        @test throws_argument(r"^modes of length 3 do not match the 2 dimensions",
            run(problem; modes = [(1, 0, 0)]))
        @test throws_argument(r"^nmodes sets the modes of a 1D1V problem only",
            run(problem; nmodes = 4))
        @test throws_argument(
            r"^QuietStartSampler stratifies 1D1V problems only, got a 2D2V",
            () -> integrate(problem,
                SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(;
                        sampler = QuietStartSampler(nx = 4, nv = 4)),
                    ComposedFlowMapVlasov())))
        @test throws_argument(r"^HaltonSampler places a node at v_[12] = .* outside vspan",
            () -> integrate(short(vmax = T(2)),
                SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(;
                        sampler = HaltonSampler(npairs = 1500)),
                    ComposedFlowMapVlasov())))
        # A node inside vspan[1] but outside the narrower vspan[2].
        @test throws_argument(
            r"^HaltonSampler places a node at v_2 = .* outside vspan\[2\]",
            () -> integrate(short(vmax = (T(6), T(2))),
                SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(;
                        sampler = HaltonSampler(npairs = 1500)),
                    ComposedFlowMapVlasov())))
        # No method pairs the type-2 coupling with a problem in d > 1.
        # ast-grep-ignore: test-throws-bare-type
        @test_throws MethodError integrate(problem,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler = halton),
                Type2GeneratingVlasov()))

        # The checks of `modes` at the construction of the ansatz.
        make(modes) = () -> GeneratingFunctionVlasovAnsatz(; sampler = halton, modes)
        @test throws_argument(r"^modes must not hold the zero mode", make([(0, 0)]))
        @test throws_argument(r"^modes holds the mode \(1, 0\) twice", make([
            (1, 0), (1, 0)]))
        @test throws_argument(r"^modes holds the pair \(-1, 0\) and \(1, 0\)",
            make([(1, 0), (-1, 0)]))
        @test throws_argument(r"^modes must be a non-empty vector", make(Tuple{Int, Int}[]))
        @test throws_argument(r"^modes must be a non-empty vector", make(((1, 0),)))
        @test throws_argument(r"^modes must hold tuples of integers, not Bools",
            make([(true, 0)]))
        @test throws_argument(r"^modes must hold tuples of integers, not Bools",
            make([(1.0, 0)]))
        @test throws_argument(r"^modes must hold tuples of one length",
            make([(1, 0), (1,)]))
        # An entry whose magnitude exceeds `typemax(Int)`, so that it or its negative is no `Int`.
        for e in (typemax(UInt), big(2)^70, typemin(Int))
            @test throws_argument(
                r"^modes must hold integers of magnitude at most typemax\(Int\)",
                make([(e, 0)]))
        end
        @test make([(-typemax(Int), 1)])().modes == [(-typemax(Int), 1)]
        @test throws_argument(r"^give nmodes or modes, not both",
            () -> GeneratingFunctionVlasovAnsatz(; sampler = halton, nmodes = 2,
                modes = [(1, 0)]))
        @test GeneratingFunctionVlasovAnsatz(;
            sampler = halton, modes = [(Int32(1), 0)]).modes == [(1, 0)]
        @test GeneratingFunctionVlasovAnsatz(;
            sampler = halton, modes = [(1, 0)]).modes isa Vector{NTuple{2, Int}}

        # A 1D problem takes 1-tuples only.
        @test throws_argument(
            r"^modes of length 2 do not match the 1 dimensions of a 1D1V",
            () -> integrate(
                NonlinearVlasovPoisson.landau_damping(; T, timespan = (zero(T), T(0.2))),
                SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(; sampler = halton, modes = [(1, 0)]),
                    ComposedFlowMapVlasov())))
        # The node count `2^d npairs` of a sampler in d > 1.
        @test throws_argument(r"^4 npairs must be ≤ typemax\(Int\) in 2D2V",
            () -> sample_particles(HaltonSampler(npairs = typemax(Int) ÷ 2), problem))
        # The value of `f₀` at a node.
        (a1, b1), (a2, b2) = xspan(problem)
        with_f0(f0) = LowVlasov2DProblem(; initial_distribution = f0,
            timespan = (zero(T), T(0.2)), timestep = T(0.1), xspan = xspan(problem),
            vspan = vspan(problem))
        @test throws_argument(r"^initial_distribution must return a real number",
            () -> sample_particles(halton, with_f0((x, y, vx, vy, p) -> true)))
        @test throws_argument(r"^initial_distribution must be finite and non-negative",
            () -> sample_particles(halton, with_f0((x, y, vx, vy, p) -> -one(x))))
        # The shapes of a caller's particles.
        V = (b1 - a1) * (b2 - a2)
        stored(X, Vel, w) = SpaceTimeGalerkin(
            GeneratingFunctionVlasovAnsatz(;
                sampler = StoredSampler((; positions = X, velocities = Vel, weights = w)),
                modes = [(1000, 0)]),
            ComposedFlowMapVlasov())
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size",
            () -> integrate(problem, stored(ones(T, 3, 1), zeros(T, 3, 1), [V])))
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size",
            () -> integrate(problem, stored(ones(T, 2, 2), zeros(T, 2, 2), [V])))
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size \(2, 0\)",
            () -> integrate(problem, stored(zeros(T, 2, 0), zeros(T, 2, 0), T[])))
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size \(2,\)",
            () -> integrate(problem, stored(ones(T, 2), zeros(T, 2), [V])))
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size \(2,\), velocities of size \(2, 1\)",
            () -> integrate(problem, stored(ones(T, 2), zeros(T, 2, 1), [V])))
        @test throws_argument(
            r"^sample_particles of StoredSampler returns positions of size \(1, 2\), velocities of size \(2, 1\)",
            () -> integrate(problem, stored(ones(T, 1, 2), zeros(T, 2, 1), [V])))
        # The run works on copies: the caller's arrays keep their values.
        X0 = T[a1+1 a1+2; a2+3 a2+4]
        U0 = T[0.5 -0.25; 0.75 -1.5]
        w0 = T[V / 3, 2V / 3]
        Xc, Uc, wc = copy(X0), copy(U0), copy(w0)
        r_copy = integrate(problem,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(;
                    sampler = StoredSampler((;
                        positions = X0, velocities = U0, weights = w0)),
                    modes = [(1, 0), (0, 1)]),
                ComposedFlowMapVlasov()))
        @test r_copy.positions != Xc
        @test X0 == Xc && U0 == Uc && w0 == wc
        # A phase that overflows gives a non-finite state, which the step refuses.
        @test throws_argument(r"^step 1 of timestep .* leaves a non-finite state",
            () -> integrate(problem,
                stored(ones(T, 2, 1), reshape([floatmax(T) / 2, zero(T)], 2, 1), [V])))
    end

    @testset "The wrap into the box, $T" for T in (Float64, Float32)
        f = fixed_field(T, fixed_modes)
        X, U = zeros(T, 2, 4), zeros(T, 2, 4)
        # Each coordinate wraps by its own origin and length: one period to the right in x and
        # two to the left in y, a hair below `x_a`, and a hair below `x_a + L`.
        M._store_particle!(X, U, 1, (T(-3.1 + 7.9 + 1.25), T(1.3 - 2 * 18.9 + 5.5)),
            (T(0.5), T(-0.5)), f)
        M._store_particle!(X, U, 2, (prevfloat(T(-3.1)), prevfloat(T(1.3))),
            (zero(T), zero(T)), f)
        M._store_particle!(
            X, U, 3, (prevfloat(T(-3.1) + T(7.9)), prevfloat(T(1.3) + T(18.9))),
            (zero(T), zero(T)), f)
        M._store_particle!(X, U, 4, (T(NaN), T(Inf)), (zero(T), zero(T)), f)
        @test isapprox(X[:, 1], [T(-3.1 + 1.25), T(1.3 + 5.5)]; rtol = 64 * eps(T))
        @test U[:, 1] == [T(0.5), T(-0.5)]
        for p in 1:3
            @test T(-3.1) ≤ X[1, p] < T(-3.1) + T(7.9)
            @test T(1.3) ≤ X[2, p] < T(1.3) + T(18.9)
        end
        @test isnan(X[1, 4]) && isnan(X[2, 4])
        # The 1D method of the same name: a hair below `x_a` and a hair below `x_a + L` stay in
        # the half-open interval, the offset `-1e-18` on `[0, 17)`, whose `mod` rounds to `L`,
        # goes to `x_a`, and a non-finite position stays non-finite.
        f1 = M._FourierField1D{T}(T(-3.1), T(7.9), 2)
        f17 = M._FourierField1D{T}(zero(T), T(17), 2)
        X1, U1 = zeros(T, 4), zeros(T, 4)
        M._store_particle!(X1, U1, 1, prevfloat(T(-3.1)), T(0.5), f1)
        M._store_particle!(X1, U1, 2, prevfloat(T(-3.1) + T(7.9)), zero(T), f1)
        M._store_particle!(X1, U1, 3, T(-1e-18), zero(T), f17)
        M._store_particle!(X1, U1, 4, T(NaN), zero(T), f1)
        @test U1[1] == T(0.5)
        @test all(T(-3.1) .≤ X1[1:2] .< T(-3.1) + T(7.9))
        @test X1[3] == zero(T)
        @test isnan(X1[4])
    end

    @testset "Float32 and the element type, $name" for (name, c) in ND_COUPLINGS
        problem32 = NonlinearVlasovPoisson.oblique_landau_2d(; T = Float32,
            k = (0.5f0 / √2, 0.5f0 / √2), alpha = 0.25f0, vmax = 5.5f0,
            timespan = (0.0f0, 2.0f0), timestep = 0.1f0)
        ansatz32 = GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 300))
        method = SpaceTimeGalerkin(ansatz32, c)
        r = integrate(problem32, method)
        @test r.converged
        for field_name in FLOAT_FIELDS
            assert_no_upcast(getfield(r, field_name), Float32)
        end
        f32 = field_of(problem32, M._default_modes(Val(2)))
        @test symplectic_defect(c, f32, r.coefficients[:, 1], 0.1f0,
            Float32[1.1, 2.3, 0.4, -0.7]) < 1e-13 * 2^29
        @test maximum(r.gauss_residual) < 1e-12 * 2^29
        @test relative_drift(r) < 5e-3
        @test (@inferred integrate(problem32, method)).converged
        problem64 = NonlinearVlasovPoisson.oblique_landau_2d(; timespan = (0, 0.2))
        @test (@inferred integrate(problem64, method)).converged
        if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
            for problem in (problem32, problem64,
                NonlinearVlasovPoisson.oblique_landau_3d(; T = Float32))
                rep = JET.report_opt(M._integrate_genfun,
                    (typeof(problem), typeof(ansatz32), typeof(c)); target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end
    end

    @testset "The same run far from the origin: $name" for (name, c) in ND_COUPLINGS
        f0_s(x, y, vx, vy, p) = (1 + p.α * cos(p.k * (x - p.s[1]) + p.k * (y - p.s[2]))) *
                                exp(-(vx^2 + vy^2) / 2) / (2π)
        L = 2π / k0
        function shifted_run(s)
            prob = LowVlasov2DProblem(; initial_distribution = f0_s,
                params = (s = s, k = k0, α = 0.25), timespan = (0.0, 2.0), timestep = 0.1,
                xspan = ((s[1], s[1] + L), (s[2], s[2] + L)),
                vspan = ((-5.5, 5.5), (-5.5, 5.5)))
            ansatz = GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 300))
            return integrate(prob, SpaceTimeGalerkin(ansatz, c))
        end
        res_0 = shifted_run((0.0, 0.0))
        res_s = shifted_run((1000.0, -1000.0))
        @test res_0.converged
        @test res_s.converged
        @test isapprox(res_s.electric_energy, res_0.electric_energy; rtol = 1e-10)
        # The coefficients take the phase `k_m · (x - x_a)`, so the shift leaves them unchanged.
        @test isapprox(res_s.coefficients, res_0.coefficients; rtol = 1e-10)
        # Each coordinate wraps into its own interval of the shifted box.
        @test all(1000.0 .≤ res_s.positions[1, :] .< 1000.0 + L)
        @test all(-1000.0 .≤ res_s.positions[2, :] .< -1000.0 + L)
    end
end
