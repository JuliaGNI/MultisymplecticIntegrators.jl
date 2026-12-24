using ForwardDiff: ForwardDiff
using JET
using LinearAlgebra: Diagonal, I, det, norm
using MultisymplecticIntegrators
using Random: Xoshiro, randn
using SpecialFunctions: erfc
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/nonlinear_vp_reference.jl")

# The four couplings of the generating-function ansatz, by name.
const GENFUN_COUPLINGS = (
    "composed" => ComposedFlowMapVlasov(),
    "poincare2" => PoincareGeneratingVlasov(order = 2),
    "poincare4" => PoincareGeneratingVlasov(order = 4),
    "type2" => Type2GeneratingVlasov())

const PROBES = ((0.7, 0.4), (2.3, -1.2), (5.1, 2.1), (9.4, -0.3))

# The floating-point fields of the result of `integrate`.
const FLOAT_FIELDS = (:times, :electric_energy, :kinetic_energy, :total_energy, :momentum,
    :gauss_residual, :coefficients, :positions, :velocities, :weights, :min_caustic)

# The histories of the run `r` of a Landau preset from the sampled particles `p0`: the kinetic
# energy `½ Σ w v²` and the momentum `Σ w v` at `t_0` from `p0` and at the end from the returned
# particles, and the total energy at each time. A sum of `n` terms in another order differs by at
# most `n eps(T)` of the sum of their magnitudes.
function test_histories(r, p0, ::Type{T}) where {T}
    n = length(p0.weights)
    @test r.weights == p0.weights
    for (k, V) in ((1, p0.velocities), (length(r.times), r.velocities))
        ek = sum(r.weights .* V .^ 2) / 2
        @test abs(r.kinetic_energy[k] - ek) ≤ n * eps(T) * ek
        scale = sum(r.weights .* abs.(V))
        @test abs(r.momentum[k] - sum(r.weights .* V)) ≤ n * eps(T) * scale
    end
    # The reflection pairs of the preset cancel the initial momentum: the kernel adds `w v` and then
    # `w (-v)`, which is exact. A contracted multiply-add leaves at most `eps(T)/2 |w v|` per pair,
    # and `n/2` such errors of either sign have a standard deviation below
    # `eps(T) max |w v| √n / (2√6)`, so the bound `√n eps(T) max |w v|` is about 5σ.
    @test abs(r.momentum[1]) ≤ sqrt(n) * eps(T) * maximum(abs.(p0.weights .* p0.velocities))
    @test r.velocities != p0.velocities
    @test all(abs.(r.total_energy .- (r.kinetic_energy .+ r.electric_energy)) .≤
              8 * eps(T) .* r.total_energy)
    return nothing
end

landau_f0(alpha; k = 0.5) = (x, v) -> (1 + alpha * cos(k * x)) * exp(-v^2 / 2) / sqrt(2π)
function two_stream_f0(alpha; k = 0.5)
    (x, v) -> (1 + alpha * cos(k * x)) * v^2 * exp(-v^2 / 2) /
              sqrt(2π)
end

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

# The field of a problem and an ansatz of `nmodes` modes.
function field_of(problem::LowVlasovProblem{T}, nmodes) where {T}
    x_a, x_b = xspan(problem)
    return M._FourierField1D{T}(x_a, x_b - x_a, nmodes)
end

# The step map `(x, v) ↦ (x_{n+1}, v_{n+1})` of a coupling on the fixed field of `θ`.
step_map(c, f, θ, h) = z -> begin
    x1, v1, _, _, _ = M._particle_step(c, f, θ, z[1], z[2], h)
    [x1, v1]
end

# The round-off bound of `|det DΨ - 1|` of a step map, in units of `eps(T) (|J₁₁ J₂₂| + |J₁₂ J₂₁|)`
# for its ForwardDiff Jacobian `J`. Each entry of `J` passes through at most 28 roundings of
# `eps(T)/2`: the phase `k_m (x - x_a)` 6, its sine and cosine 1, a mode term and the sum over at
# most 6 modes 12, the step's update and an implicit step's 2 × 2 Newton solve 9. The determinant
# adds 3, and the particle stop of an implicit step leaves at most `4 eps(T)` in each entry of a
# product: `31/2 + 8 < 24`.
const P_DET = 24

# The symplecticity defect of the step map at the probe points: the largest `|det DΨ - 1|`, and
# the largest ratio of it to its round-off bound `P_DET eps(T) (|J₁₁ J₂₂| + |J₁₂ J₂₁|)`.
function det_defect(c, f, θ, h, probes = PROBES)
    T = eltype(θ)
    defect, ratio = zero(T), zero(T)
    for (x, v) in probes
        J = ForwardDiff.jacobian(step_map(c, f, θ, h), [T(x), T(v)])
        d = abs(det(J) - 1)
        defect = max(defect, d)
        ratio = max(ratio, d / (P_DET * eps(T) *
                            (abs(J[1, 1] * J[2, 2]) + abs(J[1, 2] * J[2, 1]))))
    end
    return (; defect, ratio)
end

# The symplecticity defect over every stored `θ_n` of a run.
function run_det_defect(c, f, r, h)
    return mapreduce(θ -> det_defect(c, f, θ, h), (a, b) -> map(max, a, b),
        eachcol(r.coefficients))
end

# The end-to-end inverse of the run `r` from the sampled particles `p0`: for each of the first 20
# particles, the distance between `p0` and the final particle undone step by step with `-h` and
# the stored `θ_n`, in reverse order, the position difference taken modulo `L`, over its round-off
# bound; returns the largest ratio. A step rounds the position at most twice and the velocity at
# most four times, at most `3 eps(T) s` with `s` the largest of `L`, `|x|` and `|v|` on the path;
# the rounding of `φ'`, times `h/2`, is smaller. Over the `2n` steps forward and back these errors
# add as a random walk of standard deviation at most `√3 eps(T) s √(2n)`, so the bound
# `6 eps(T) s √(2n)` is about 3.5σ.
function inverse_error(c, f, r, p0, h, L)
    n = size(r.coefficients, 2)
    return maximum(1:20) do p
        x, v = r.positions[p], r.velocities[p]
        s = max(L, abs(x), abs(v))
        for k in n:-1:1
            x, v, _, _, _ = M._particle_step(c, f, r.coefficients[:, k], x, v, -h)
            s = max(s, abs(x), abs(v))
        end
        dx = mod(x - p0.positions[p] + L / 2, L) - L / 2
        hypot(dx, v - p0.velocities[p]) / (6 * eps(typeof(x)) * s * sqrt(2n))
    end
end

# A run through the field-solve seam of the integration kernel that `integrate` calls, with its
# defaults: `(; run, tols)`, the result and the stop tolerance `f_abstol` that each field solve
# receives. The solve's residual test and the `gauss_residual` of a step evaluate
# `θ - P(X_m(θ))` by the same code, so a solve that ends on its residual test leaves a
# `gauss_residual` at most its `f_abstol`; one that ends on GeometricSolvers' relative step
# tolerance `2 eps(T)`, with `SUCCESS` through its rate test or with `STALLED`, leaves a residual of
# that step through `I - ∂P/∂θ`, which is smaller.
function run_with_tols(problem::LowVlasovProblem{T}, ansatz, c) where {T}
    tols = T[]
    solve = function (residual, guess, method, cache; options)
        push!(tols, options.f_abstol)
        return M.GeometricSolvers.solve(residual, guess, method, cache; options)
    end
    return (;
        run = M._integrate_genfun(problem, ansatz, c, M._PARTICLE_ITERATIONS, solve), tols)
end

# A caller's sampler that returns a stored particle set.
struct StoredSampler{P}
    particles::P
end
M.sample_particles(s::StoredSampler, ::LowVlasovProblem) = s.particles

# A field solve for the seam of the integration kernel: it records the `f_abstol` and the guess of
# each solve, solves with GeometricSolvers, and reports the `n`-th solve with `counts[n]`
# iterations and the solver's own return code.
function recording_solve(counts, tols, guesses)
    n = Ref(0)
    return function (residual, guess, method, cache; options)
        push!(tols, options.f_abstol)
        push!(guesses, copy(guess))
        θ, status = M.GeometricSolvers.solve(residual, guess, method, cache; options)
        n[] += 1
        return θ, (; iterations = counts[n[]], code = status.code)
    end
end

# A field solve for the seam of the integration kernel: it solves with GeometricSolvers and reports
# the status code `code` in place of the solver's own.
function status_solve(code)
    return function (residual, guess, method, cache; options)
        θ, status = M.GeometricSolvers.solve(residual, guess, method, cache; options)
        return θ, (; iterations = status.iterations, code)
    end
end

@testset "Generating-function Vlasov 1D1V (Fourier field, particles)" begin
    L = 4π
    landau = NonlinearVlasovPoisson.landau_damping(;
        k = 0.5, alpha = 0.25, vmax = 6, timespan = (0, 15), timestep = 0.1)
    landau_ansatz = GeneratingFunctionVlasovAnsatz(;
        sampler = HaltonSampler(npairs = 1500, sigma = 1.6), nmodes = 6)
    landau_field = field_of(landau, 6)
    landau_records = Dict(name => run_with_tols(landau, landau_ansatz, c)
    for (name, c) in GENFUN_COUPLINGS)
    landau_runs = Dict(name => record.run for (name, record) in landau_records)
    landau_ref = reference_nonlinear_vp(landau_f0(0.25), L, 6.0, 15.0, 0.05;
        Nx = 64, Nv = 128).E_pot[1:2:end]
    landau_errors = Dict(name => relative_error(r.electric_energy, landau_ref)
    for (name, r) in landau_runs)
    landau_defects = Dict(name => run_det_defect(c, landau_field, landau_runs[name], 0.1)
    for (name, c) in GENFUN_COUPLINGS)

    two_stream = NonlinearVlasovPoisson.two_stream(;
        k = 0.5, alpha = 0.05, vmax = 7, timespan = (0, 20), timestep = 0.1)
    two_stream_ansatz = GeneratingFunctionVlasovAnsatz(;
        sampler = HaltonSampler(npairs = 2000, sigma = 1.6), nmodes = 6)
    two_stream_field = field_of(two_stream, 6)
    two_stream_ref = reference_nonlinear_vp(two_stream_f0(0.05), L, 7.0, 20.0, 0.05;
        Nx = 64, Nv = 128).E_pot[1:2:end]

    @testset "Composed flow map: Landau damping against the Strang reference" begin
        c = ComposedFlowMapVlasov()
        r = landau_runs["composed"]
        @test r.converged
        @test r.min_caustic == 1
        @test landau_defects["composed"].ratio ≤ 1
        p0 = sample_particles(landau_ansatz.sampler, landau)
        @test inverse_error(c, landau_field, r, p0, 0.1, L) ≤ 1
        @test all(r.gauss_residual[2:end] .≤ landau_records["composed"].tols)
        @test relative_drift(r) < 5e-3
        @test landau_errors["composed"] < 0.08
        @test r.times ≈ collect(0:0.1:15)
        @test size(r.coefficients) == (12, 150)
    end

    # The filamentation and trapping of the two-stream instability, with the composed flow map; the
    # order-2 run is among the self-consistent runs.
    @testset "Torture tests" begin
        c = ComposedFlowMapVlasov()
        r, tols = run_with_tols(two_stream, two_stream_ansatz, c)
        @test r.converged
        @test run_det_defect(c, two_stream_field, r, 0.1).ratio ≤ 1
        p0 = sample_particles(two_stream_ansatz.sampler, two_stream)
        @test inverse_error(c, two_stream_field, r, p0, 0.1, L) ≤ 1
        @test all(r.gauss_residual[2:end] .≤ tols)
        @test relative_drift(r) < 1e-2
        @test maximum(r.electric_energy) / r.electric_energy[1] > 15
        @test abs(maximum(r.electric_energy) - maximum(two_stream_ref)) /
              maximum(two_stream_ref) < 0.05
    end

    # The fixed potential of the order and derivative testsets.
    fixed_θ(T) = T[0.25, 0.08, 0.05, -0.04]
    fixed_field(T) = M._FourierField1D{T}(zero(T), T(4π), 2)

    @testset "Order on a fixed potential" begin
        f = fixed_field(Float64)
        θ = fixed_θ(Float64)
        function endpoint(c, h, nsteps)
            x, v = 0.7, 0.9
            for _ in 1:nsteps
                x, v, _, _, _ = M._particle_step(c, f, θ, x, v, h)
            end
            return x, v
        end
        xr, vr = endpoint(PoincareGeneratingVlasov(order = 4), 0.0025, 640)
        errors(c) = map((0.4, 0.2, 0.1)) do h
            x, v = endpoint(c, h, round(Int, 1.6 / h))
            hypot(x - xr, v - vr)
        end
        e2 = errors(PoincareGeneratingVlasov(order = 2))
        e4 = errors(PoincareGeneratingVlasov(order = 4))
        et = errors(Type2GeneratingVlasov())
        @test 1.85 < log2(e2[2] / e2[3]) < 2.15
        @test 3.80 < log2(e4[2] / e4[3]) < 4.20
        @test 1.75 < log2(et[2] / et[3]) < 2.25
        @test e4[3] < 1e-3 * e2[3]
        @test det_defect(PoincareGeneratingVlasov(order = 4), f, θ, 0.3).ratio ≤ 1
        @test det_defect(Type2GeneratingVlasov(), f, θ, 0.3).ratio ≤ 1
    end

    # One step of all particles, field solve included, as a map of `z = (X, V)`. Its defect is
    # `‖JᵀωJ - ω‖ / ‖ω‖` for the form `ω = Σ_p w_p dx_p ∧ dv_p` and the Jacobian `J` by central
    # differences of sixth order. With the spacing `δ = 2e-3` their truncation error, of order `δ⁶`,
    # and their round-off, near `eps(Float64) L / δ ≈ 1e-12`, are far below the bound of
    # `order = 2`. The other three choices are the control: their step of one particle is symplectic
    # at a fixed field, but their whole step is not.
    @testset "Symplecticity of the whole step" begin
        n, h, δ = 8, 0.3, 2e-3
        # Unequal weights and no reflection symmetry. Every position is at least 1.6 from the ends
        # of the box and moves by less than 0.7, so no step wraps one.
        weights = [1.1, 2.3, 0.9, 1.7, 1.4, 2.0, 0.7, 1.9]
        weights .*= L / sum(weights)
        z0 = [1.6, 2.9, 3.7, 5.2, 6.1, 7.8, 9.0, 10.7,
            0.4, -1.2, 0.9, 1.6, -0.3, -0.8, 1.9, 0.2]
        problem = LowVlasovProblem(; initial_distribution = (x, v, p) -> exp(-v^2 / 2),
            timespan = (0.0, h), timestep = h, xspan = (0.0, L), vspan = (-9.0, 9.0))
        function whole_step(c, z)
            sampler = StoredSampler((;
                positions = z[1:n], velocities = z[(n + 1):end], weights))
            ansatz = GeneratingFunctionVlasovAnsatz(; sampler, nmodes = 2)
            r = integrate(problem, SpaceTimeGalerkin(ansatz, c); on_failure = :error)
            return [r.positions; r.velocities]
        end
        W = Diagonal(weights)
        ω = [zero(W) W; -W zero(W)]
        function whole_step_defect(c)
            J = mapreduce(hcat, eachindex(z0)) do j
                e = δ .* (eachindex(z0) .== j)
                difference(k) = whole_step(c, z0 .+ k .* e) .- whole_step(c, z0 .- k .* e)
                (45 .* difference(1) .- 9 .* difference(2) .+ difference(3)) ./ (60 * δ)
            end
            return norm(transpose(J) * ω * J - ω) / norm(ω)
        end
        @test whole_step_defect(PoincareGeneratingVlasov(order = 2, tol = 1e-14)) < 1e-10
        for c in (ComposedFlowMapVlasov(tol = 1e-14), Type2GeneratingVlasov(tol = 1e-14),
            PoincareGeneratingVlasov(order = 4, tol = 1e-14))
            @test whole_step_defect(c) > 1e-3
        end
    end

    @testset "Order in a self-consistent run, $T, order = $order" for T in (
            Float64, Float32),
        order in (2, 4)
        # Two modes with a phase between them and a mean velocity: the data have no reflection
        # symmetry.
        f0(x, v, p) = (1 + oftype(x, 0.3) * cos(x / 2) +
                       oftype(x, 0.1) * sin(x + oftype(x, 0.4))) *
                      exp(-(v - oftype(v, 0.7))^2 / 2) / sqrt(2 * oftype(v, π))
        ansatz = GeneratingFunctionVlasovAnsatz(;
            nmodes = 3, sampler = HaltonSampler(npairs = 100))
        coupling = PoincareGeneratingVlasov(; order)
        # The control moves the particles by `P(X_n)`, the field at the start of the slab, and
        # keeps the solver's status.
        function frozen_solve(residual, guess, method, cache; options)
            _, status = M.GeometricSolvers.solve(residual, guess, method, cache; options)
            return copy(guess), status
        end
        # The positions are periodic, so two runs are compared by the wrapped distance.
        wrapped(a, b) = maximum(abs, mod.(a .- b .+ T(L) / 2, T(L)) .- T(L) / 2)
        distance(a, b) = max(
            wrapped(a.positions, b.positions), maximum(abs, a.velocities .- b.velocities))
        function observed_order(solve)
            runs = map((0.2, 0.1, 0.05)) do h
                problem = LowVlasovProblem(; initial_distribution = f0,
                    timespan = (T(0), T(1.6)), timestep = T(h), xspan = (T(0), T(L)),
                    vspan = (T(-5), T(6)))
                M._integrate_genfun(
                    problem, ansatz, coupling, M._PARTICLE_ITERATIONS, solve)
            end
            @test all(r -> r.converged, runs)
            return log2(distance(runs[1], runs[2]) / distance(runs[2], runs[3]))
        end
        @test 1.85 < observed_order(M.GeometricSolvers.solve) < 2.15
        @test 0.85 < observed_order(frozen_solve) < 1.15
    end

    @testset "Hand-coded derivatives against ForwardDiff, $T" for T in (Float64, Float32)
        f = fixed_field(T)
        θ = fixed_θ(T)
        h = T(0.4)
        K = f.nmodes
        # `φ^(j)` at `x` majorised term by term, `Σ_m k_m^j (|a_m| + |b_m|) (1 + k_m |x - x_a|)`:
        # the terms of `_phi_derivatives`, with the rounding of the phase `k_m (x - x_a)` folded in.
        Φ(j, x) = sum(M._wavenumber(f, m)^j * (abs(θ[m]) + abs(θ[K + m])) *
                      (1 + M._wavenumber(f, m) * abs(x - f.x_a)) for m in 1:K)
        # The entries of the order-4 Newton matrix at `(x̄, v̄)`, majorised by `Φ`.
        function m4_majorant(x̄, v̄, h)
            c = h^2 / 24
            Gvx = 2 * c * abs(v̄) * Φ(3, x̄)
            Gxx = Φ(2, x̄) + c * (v̄^2 * Φ(4, x̄) + 2 * Φ(2, x̄)^2 + 2 * Φ(1, x̄) * Φ(3, x̄))
            return (1 + h / 2 * Gvx, h / 2 * (1 + 2 * c * Φ(2, x̄)),
                h / 2 * Gxx, 1 + h / 2 * Gvx)
        end
        # Each side of a comparison rounds at most 24 times, each by `eps(T)/2` of the majorant of
        # the compared value: 14 for `φ^(j)` (the phase 6, its sine and cosine 1, `k_m^j` 3, the
        # products and the sum over 2 modes 4), and up to 10 more for a gradient of `G₄`, an entry
        # of a Newton matrix or the caustic determinant built from them.
        agrees(a, b, scale) = abs(a - b) ≤ 24 * eps(T) * scale
        # The potential and the order-4 modified Hamiltonian
        # `G₄ = ½v² + φ + (h²/24)(v² φ'' + (φ')²)` from their formulas, with ForwardDiff's
        # derivatives of `φ`.
        φ(x) = sum(θ[m] * cos(M._wavenumber(f, m) * (x - f.x_a)) +
                   θ[K + m] * sin(M._wavenumber(f, m) * (x - f.x_a)) for m in 1:K)
        D(g) = x -> ForwardDiff.derivative(g, x)
        G₄(x, v) = v^2 / 2 + φ(x) + h^2 / 24 * (v^2 * D(D(φ))(x) + D(φ)(x)^2)
        for (x, v) in PROBES
            x, v = T(x), T(v)
            d1, d2, d3, _ = M._phi_derivatives(f, θ, x)
            @test agrees(d1, D(φ)(x), Φ(1, x))
            @test agrees(d2, D(D(φ))(x), Φ(2, x))
            @test agrees(d3, D(D(D(φ)))(x), Φ(3, x))
            @test typeof(d1) === T

            g = ForwardDiff.gradient(z -> G₄(z[1], z[2]), [x, v])
            Gx, Gv = M._g4_gradient(f, θ, x, v, h)
            c = h^2 / 24
            @test agrees(Gx, g[1], Φ(1, x) + c * (v^2 * Φ(3, x) + 2 * Φ(1, x) * Φ(2, x)))
            @test agrees(Gv, g[2], abs(v) * (1 + 2 * c * Φ(2, x)))

            # The Newton matrices against the Jacobian of their residuals in the displacement.
            δ = T[0.13, -0.07]
            J2 = ForwardDiff.jacobian(
                z -> collect(M._order2_residual(f, θ, x, v, z[1], z[2], h)), δ)
            m2 = M._order2_matrix(f, θ, x, δ[1], h)
            J4 = ForwardDiff.jacobian(
                z -> collect(M._order4_residual(f, θ, x, v, z[1], z[2], h)), δ)
            m4 = M._order4_matrix(f, θ, x, δ[1] / 2, v + δ[2] / 2, h)
            Jt = ForwardDiff.jacobian(
                z -> collect(M._type2_residual(f, θ, x, v, z[1], z[2], h)), δ)
            mt = M._type2_matrix(f, θ, x, h)
            for (J, m, scale) in (
                (J2, m2, (1, h / 2, h / 2 * Φ(2, x + δ[1]), 1)),
                (J4, m4, m4_majorant(x + δ[1] / 2, v + δ[2] / 2, h)),
                (Jt, mt, (1, h, 0, 1 + h^2 / 2 * Φ(2, x))))
                @test all(agrees.(collect(m), vec(permutedims(J)), collect(scale)))
            end
        end

        # The order-4 caustic margin is `det(I - (h/2) J H)`, `H` the Hessian of `G₄` at the
        # converged midpoint `(x̄, v̄)`. At `h = 1.5` the determinant at `(x_n, v_n)` fails the same
        # bound against it.
        h₁ = T(1.5)
        G₄₁(z) = z[2]^2 / 2 + φ(z[1]) + h₁^2 / 24 * (z[2]^2 * D(D(φ))(z[1]) + D(φ)(z[1])^2)
        det_at(z) = det(I - h₁ / 2 * T[0 1; -1 0] * ForwardDiff.hessian(G₄₁, z))
        x0, v0 = T(0.7), T(0.9)
        _, v1, dm, margin, converged = M._particle_step(
            PoincareGeneratingVlasov(order = 4), f, θ, x0, v0, h₁)
        at_midpoint = det_at([x0 + dm, (v0 + v1) / 2])
        m11, m12, m21, m22 = m4_majorant(x0 + dm, (v0 + v1) / 2, h₁)
        scale = m11 * m22 + m12 * m21
        @test converged
        @test margin isa T
        @test agrees(margin, at_midpoint, scale)
        @test !agrees(det_at([x0, v0]), at_midpoint, scale)
    end

    @testset "The caustic margin and its threshold, $T" for T in (Float64, Float32)
        f = M._FourierField1D{T}(zero(T), T(2π), 1)
        θ = T[2, 0]
        c2 = PoincareGeneratingVlasov(order = 2)
        margin(c, h) = M._particle_step(c, f, θ, zero(T), zero(T), T(h))[4]
        for (_, c) in GENFUN_COUPLINGS
            @test margin(c, 1.2) isa T
        end
        @test abs(margin(c2, 1.2) - (1 - T(1.2)^2 / 2)) ≤ 8 * eps(T)
        @test margin(c2, 1.2) > 0
        @test abs(margin(c2, 1.6) - (1 - T(1.6)^2 / 2)) ≤ 8 * eps(T)
        @test margin(c2, 1.6) < 0
        @test margin(Type2GeneratingVlasov(), 0.3) > 0
        @test abs(margin(Type2GeneratingVlasov(), 2.0) + 3) ≤ 8 * eps(T)
        _, d2, _, _ = M._phi_derivatives(f, θ, zero(T))
        @test abs(margin(c2, 1.2) - caustic_margin([d2 0; 0 1], T(1.2)).det_margin) ≤
              8 * eps(T)
        # At h = 1 the Type-2 determinant `1 + (h²/2) φ''(0) = 1 - h²` is exactly zero, `k_1 = 1`
        # being exact in T; the step is not regular, whatever the velocity.
        for v0 in (zero(T), one(T))
            m0 = M._particle_step(Type2GeneratingVlasov(), f, θ, zero(T), v0, one(T))[4]
            @test iszero(m0)
            @test !M._regular_step(Type2GeneratingVlasov(), m0)
        end
    end

    # One particle `(0, v0, 2π)` on `(0, 2π)` with one mode: its Poisson guess `(2, 0)` has
    # `φ''(0) = -2`, so the Type-2 determinant at h = 1 is exactly zero at that field.
    @testset "A singular Type-2 field, $T" for T in (Float64, Float32)
        problem = LowVlasovProblem(; initial_distribution = (x, v, p) -> exp(-v^2 / 2),
            timespan = (zero(T), one(T)), timestep = one(T), xspan = (zero(T), T(2π)),
            vspan = (T(-10), T(10)))
        one_particle(v0) = GeneratingFunctionVlasovAnsatz(; nmodes = 1,
            sampler = StoredSampler((; positions = T[0], velocities = T[v0],
                weights = [T(2π)])))
        # The field that moves the particles is refused, whatever the velocity: here the solve
        # returns its guess.
        guess_solve = (residual, guess, method, cache; options) -> (
            copy(guess), (; iterations = 0, code = M.GeometricSolvers.SUCCESS))
        for v0 in (zero(T), one(T))
            @test throws_argument(
                r"^the Type-2 step of timestep 1\.0 at x = 0\.0 has a singular or non-finite",
                () -> M._integrate_genfun(
                    problem, one_particle(v0), Type2GeneratingVlasov(),
                    M._PARTICLE_ITERATIONS, guess_solve))
        end
        # At v0 = π + 1 the singular guess ends the first solve with `NONFINITE`, and the second,
        # from the zero field, reaches the root `(0, 2)`: the particle moves to x = π with
        # v = π - 1, X_m = π/2, and `I - ∂P/∂θ = [(π+1)/2 -1/2; 0 1]`, whose inverse has the row
        # sums `(3/2)/((π+1)/2) < 1` and `1`. So θ is within the Gauss residual `g` of the root,
        # and the determinant `1 - a_1/2` within `g/2` of 1, each up to a few roundings.
        (; run, tols) = run_with_tols(problem, one_particle(T(π) + 1), Type2GeneratingVlasov())
        g = run.gauss_residual[2]
        @test length(tols) == 2
        @test run.converged
        @test g ≤ tols[end]
        @test maximum(abs.(run.coefficients[:, 1] .- T[0, 2])) ≤ g + 16 * eps(T)
        @test abs(run.min_caustic - 1) ≤ g / 2 + 8 * eps(T)
    end

    @testset "Self-consistent runs: $name" for name in ("poincare2", "poincare4", "type2")
        r = landau_runs[name]
        @test r.converged
        @test landau_defects[name].ratio ≤ 1
        @test 0.9 < r.min_caustic < 1
        @test r.caustic_free
        @test relative_drift(r) < 5e-3
        @test landau_errors[name] < 0.08
    end

    @testset "Self-consistent runs: two-stream, order 2" begin
        c = PoincareGeneratingVlasov(order = 2)
        r = integrate(two_stream, SpaceTimeGalerkin(two_stream_ansatz, c))
        @test r.converged
        @test run_det_defect(c, two_stream_field, r, 0.1).ratio ≤ 1
        @test relative_drift(r) < 1e-2
    end

    # The histories of each Landau run in Float64; the Float32 runs of "Float32, inference and JET"
    # assert them in both precisions.
    @testset "The energy and momentum histories: $name" for (name, _) in GENFUN_COUPLINGS
        test_histories(landau_runs[name], sample_particles(landau_ansatz.sampler, landau),
            Float64)
    end

    @testset "Quiet start against Halton and the δf control" begin
        c = PoincareGeneratingVlasov(order = 2)
        weak = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.05, vmax = 6, timespan = (0, 12), timestep = 0.1)
        halton = HaltonSampler(npairs = 1500)
        quiet = QuietStartSampler(nx = 15, nv = 200)
        run_with(problem, sampler) = integrate(problem,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler, nmodes = 6), c))
        r_h = run_with(weak, halton)
        r_q, tols_q = run_with_tols(weak,
            GeneratingFunctionVlasovAnsatz(; sampler = quiet, nmodes = 6), c)
        ref = reference_nonlinear_vp(landau_f0(0.05), L, 6.0, 12.0, 0.1; Nx = 64, Nv = 128).E_pot
        late = 81:121
        floor_of(E) = maximum(abs.(E[late] .- ref[late]))

        # The δf control: the Halton run with the Poisson weights w_p (1 - f_eq(v̄_p) / f0_p).
        f = field_of(weak, 6)
        p0 = sample_particles(halton, weak)
        f0_nodes = [landau_f0(0.05)(x, v) for (x, v) in zip(p0.positions, p0.velocities)]
        f_eq(v) = exp(-v^2 / 2) / sqrt(2π)
        δf_weights(V) = [p0.weights[p] * (1 - f_eq(V[p]) / f0_nodes[p])
                         for p in eachindex(V)]
        function δf_run(nsteps, h)
            X = copy(p0.positions)
            V = copy(p0.velocities)
            w = p0.weights
            θ = zeros(12)
            Ep = [M._poisson!(θ, f, X, δf_weights(V))]
            Ek = [sum(w .* V .^ 2) / 2]
            function residual(t)
                y = zeros(eltype(t), 12)
                vm = similar(t, length(X))
                xm = similar(t, length(X))
                for p in eachindex(X)
                    _, v1, dm, _, _ = M._particle_step(c, f, t, X[p], V[p], h)
                    xm[p] = X[p] + dm
                    vm[p] = (V[p] + v1) / 2
                end
                M._poisson!(y, f, xm, δf_weights(vm))
                return t .- y
            end
            for _ in 1:nsteps
                for _ in 1:40
                    r = residual(θ)
                    maximum(abs, r) ≤ 100 * eps() * max(1, maximum(abs, θ)) && break
                    θ = θ .- ForwardDiff.jacobian(residual, θ) \ r
                end
                for p in eachindex(X)
                    X[p], V[p], _, _, _ = M._particle_step(c, f, θ, X[p], V[p], h)
                    X[p] = mod(X[p], L)
                end
                push!(Ep, M._poisson!(θ, f, X, δf_weights(V)))
                push!(Ek, sum(w .* V .^ 2) / 2)
            end
            Et = Ep .+ Ek
            return Ep, maximum(abs.(Et .- Et[1])) / abs(Et[1])
        end
        Ep_δf, drift_δf = δf_run(120, 0.1)

        floor_h = floor_of(r_h.electric_energy)
        floor_q = floor_of(r_q.electric_energy)
        @test r_h.converged && r_q.converged
        @test floor_q < 0.1 * floor_h
        @test floor_q < 5e-4
        # The δf control must fail the drift bound that the quiet-start run passes.
        drift_bound = 1e-5
        @test relative_drift(r_q) < drift_bound
        @test all(r_q.gauss_residual[2:end] .≤ tols_q)
        @test run_det_defect(c, f, r_q, 0.1).ratio ≤ 1
        @test floor_of(Ep_δf) < 0.05 * floor_h
        @test drift_δf > drift_bound

        strong = NonlinearVlasovPoisson.landau_damping(;
            k = 0.5, alpha = 0.25, vmax = 6, timespan = (0, 15), timestep = 0.1)
        ref_strong = reference_nonlinear_vp(landau_f0(0.25), L, 6.0, 15.0, 0.1;
            Nx = 64, Nv = 128).E_pot
        err_h = relative_error(run_with(strong, halton).electric_energy, ref_strong)
        err_q = relative_error(run_with(strong, quiet).electric_energy, ref_strong)
        @test err_q < 0.55 * err_h
        @test err_q < 0.01
    end

    @testset "The weights read their own node, $T" for T in (Float64, Float32)
        drifting(x, v, p) = exp(-(v - T(0.3))^2 / 2) / sqrt(T(2) * T(π))
        function problem_of(f0)
            LowVlasovProblem(; initial_distribution = f0, timespan = (zero(T), T(1)),
                timestep = T(0.1), xspan = (zero(T), T(4π)), vspan = (-T(6), T(6)))
        end
        preset = NonlinearVlasovPoisson.landau_damping(; T, k = T(0.5), alpha = T(0.25),
            vmax = T(6))
        landau_scaled(s) = problem_of((x, v, p) -> s *
                                                   NonlinearVlasovPoisson._landau_f0(x, v,
            (k = T(0.5), alpha = T(0.25))))
        for sampler in (HaltonSampler(npairs = 1500), QuietStartSampler(nx = 15, nv = 200))
            d = sample_particles(sampler, problem_of(drifting))
            @test abs(sum(d.weights .* d.velocities) / sum(d.weights) - T(0.3)) < 1e-2

            pr = sample_particles(sampler, preset)
            assert_no_upcast(pr, T)
            @test abs(sum(pr.weights .* pr.velocities)) ≤
                  16 * eps(T) * sum(pr.weights .* abs.(pr.velocities))
            @test abs(sum(pr.weights) - T(4π)) ≤ 8 * eps(T) * T(4π)
            @test all(≥(0), pr.weights)
            @test all(x -> zero(T) ≤ x < T(4π), pr.positions)

            unscaled = sample_particles(sampler, landau_scaled(one(T))).weights
            for s in (T(3.7e8), T(2.9e-8))
                scaled = sample_particles(sampler, landau_scaled(s)).weights
                @test maximum(abs.(scaled .- unscaled) ./ unscaled) ≤ 8 * eps(T)
            end
        end
    end

    # The nodes against their formulas, on an offset xspan and a vspan whose midpoint is not 0, with
    # Φ⁻¹ by bisection on `Φ(z) = erfc(-z/√2)/2` in 256-bit BigFloat, whose `erfc` is MPFR's: a
    # reference that shares no code with `erfcinv`, which calls `erfinv` for these probabilities.
    # 300 halvings of `[-10, 10]` leave it correctly rounded in Float64, and `erfcinv` is accurate to a few
    # ulp there, so the velocities agree to the rounding of `v_c + σ Φ⁻¹` in T. The weights are
    # `f₀ / g` at the nodes returned, scaled to sum to `L`.
    @testset "The nodes and weights of the samplers, $T" for T in (Float64, Float32)
        x_a, L, v_a, v_b, σ = 1.0, 4π, -5.0, 7.0, 1.3
        v_c = (v_a + v_b) / 2
        f0(x, v, p) = (1 + 0.3 * cos(0.5 * (x - x_a))) * exp(-(v - 1.4)^2 / 2) / sqrt(2π)
        problem = LowVlasovProblem(; initial_distribution = f0, timespan = (zero(T), T(1)),
            timestep = T(0.1), xspan = (T(x_a), T(x_a + L)), vspan = (T(v_a), T(v_b)))
        function radical_inverse(i, b)
            r, scale = 0.0, 1.0 / b
            while i > 0
                r += scale * (i % b)
                i ÷= b
                scale /= b
            end
            return r
        end
        Φinv(p) = setprecision(BigFloat, 256) do
            lo, hi = big(-10.0), big(10.0)
            for _ in 1:300
                mid = (lo + hi) / 2
                erfc(-mid / sqrt(big(2))) / 2 < p ? (lo = mid) : (hi = mid)
            end
            Float64((lo + hi) / 2)
        end
        halton = Tuple{Float64, Float64}[]
        for i in 1:7
            x = x_a + L * radical_inverse(i, 2)
            v = v_c + σ * Φinv(radical_inverse(i, 3))
            push!(halton, (x, v), (x, 2v_c - v))
        end
        quiet = [(x_a + L * (i - 0.5) / 3, v_c + s * σ * Φinv(0.5 + 0.5 * (j - 0.5) / 2))
                 for i in 1:3 for j in 1:2 for s in (1, -1)]
        for (sampler, nodes) in ((HaltonSampler(npairs = 7, sigma = σ), halton),
            (QuietStartSampler(nx = 3, nv = 4, sigma = σ), quiet))
            p = sample_particles(sampler, problem)
            assert_no_upcast(p, T)
            @test length(p.positions) == length(nodes)
            for (k, (x, v)) in enumerate(nodes)
                @test abs(p.positions[k] - x) ≤ 4 * eps(T) * abs(x)
                @test abs(p.velocities[k] - v) ≤ 8 * eps(T) * max(1, abs(v))
            end
            ratio = [f0(x, v, nothing) / (exp(-((v - v_c) / σ)^2 / 2) / (sqrt(2π) * σ))
                     for (x, v) in zip(Float64.(p.positions), Float64.(p.velocities))]
            # A weight rounds at most 16 times by `eps(T)/2` of itself: `z = (v - v_c)/σ` and `z²`
            # 3, `exp` 1, the density `√(2π) σ` and the quotient 5, `f₀` in T 1, `f₀ / g` 1, the
            # node's measure 3, the scaling 2. The exponent's rounding, `3 eps(T)/2` of `z²/2`,
            # gives `3z²/4 eps(T)`, and the sum of the N positive weights a relative error of
            # standard deviation below `√N eps(T)/2`. The Float64 reference rounds as often, so
            # both sides together stay below `(16 + √N + 3z²/2) eps(T)` of the weight.
            N = length(nodes)
            z2 = ((Float64.(p.velocities) .- v_c) ./ σ) .^ 2
            @test all(abs.(p.weights .- ratio .* (L / sum(ratio))) .≤
                      (16 .+ sqrt(N) .+ 3 .* z2 ./ 2) .* eps(T) .* p.weights)
        end
    end

    @testset "The status, the caustic and the Gauss residual of a step, $T" for T in (
        Float64, Float32)
        one_step = NonlinearVlasovPoisson.landau_damping(; T, k = T(0.5), alpha = T(0.25),
            vmax = T(6), timespan = (zero(T), T(0.1)), timestep = T(0.1))
        x_a, x_b = xspan(one_step)
        ansatz = GeneratingFunctionVlasovAnsatz(;
            sampler = HaltonSampler(npairs = 200, sigma = 1.6))
        # A field solve capped at one Newton step stops above its tolerance at the first step. In
        # Float32 one step already meets the default tolerance `100 eps(T) max(1, ‖P(X_0)‖∞)`, so
        # the capped solve there takes `tol = 1e-9`, below its residual after one step.
        tol = T === Float32 ? 1e-9 : nothing
        capped = integrate(one_step,
            SpaceTimeGalerkin(ansatz, PoincareGeneratingVlasov(; max_iterations = 1, tol)))
        @test !capped.converged
        @test capped.max_iterations == 1
        for key in FLOAT_FIELDS
            assert_no_upcast(capped[key], T)
        end
        # A field solve whose status is not `SUCCESS` clears `converged`; the status comes through
        # the kernel's seam, and the same solve reported as `SUCCESS` keeps it.
        for (code, converged) in ((M.GeometricSolvers.STALLED, false),
            (M.GeometricSolvers.SUCCESS, true))
            r = M._integrate_genfun(one_step, ansatz, PoincareGeneratingVlasov(),
                M._PARTICLE_ITERATIONS, status_solve(code))
            @test r.converged == converged
            for key in FLOAT_FIELDS
                assert_no_upcast(r[key], T)
            end
        end
        # A particle solve capped at one Newton step misses its stop; the seam is the kernel's
        # cap on the particle iterations, which is 30 in every run.
        for order in (2, 4)
            c = PoincareGeneratingVlasov(; order)
            for (maxit, converged) in ((1, false), (M._PARTICLE_ITERATIONS, true))
                r = M._integrate_genfun(one_step, ansatz, c, maxit)
                @test r.converged == converged
                for key in FLOAT_FIELDS
                    assert_no_upcast(r[key], T)
                end
            end
        end

        # The Gauss residual of the step, from the stored θ_1 and the sampled particles.
        for (name, c) in GENFUN_COUPLINGS
            r = integrate(one_step, SpaceTimeGalerkin(ansatz, c))
            @test r.gauss_residual[1] == 0
            f = field_of(one_step, 6)
            θ = r.coefficients[:, 1]
            p0 = sample_particles(ansatz.sampler, one_step)
            y = zeros(T, 12)
            for p in eachindex(p0.positions)
                _, _, dm, _, _ = M._particle_step(c, f, θ, p0.positions[p],
                    p0.velocities[p], T(0.1))
                M._accumulate_modes!(y, f, p0.positions[p], p0.weights[p], dm)
            end
            M._modes_to_coefficients!(y, f)
            @test r.gauss_residual[2] ≈ maximum(abs.(θ .- y)) rtol=8 * eps(T)
            @test all(x -> x_a ≤ x ≤ x_b, r.positions)
            for key in FLOAT_FIELDS
                assert_no_upcast(r[key], T)
            end
        end

        # A step of h = 3 crosses a caustic; it is reported, not refused. The run's field solve
        # fails there, so only the identity between the two stored fields is asserted.
        caustic = integrate(
            NonlinearVlasovPoisson.landau_damping(; T, k = T(0.5), alpha = T(0.25),
                vmax = T(6), timespan = (zero(T), T(3)), timestep = T(3)),
            SpaceTimeGalerkin(ansatz, Type2GeneratingVlasov()))
        @test caustic.caustic_free == (caustic.min_caustic > 0)
        for key in FLOAT_FIELDS
            assert_no_upcast(caustic[key], T)
        end
    end

    # The field solves through the kernel's seam: the tolerance that each solve receives, and
    # `max_iterations` as the largest count of the steps, which here is neither the first nor the
    # last. The preset with k = 0.1 has `‖P(X_n)‖∞ ≈ 51`, so the default tolerance is scaled.
    @testset "The tolerance and the iteration count of the field solves, $T" for T in (
        Float64, Float32)
        problem = NonlinearVlasovPoisson.landau_damping(; T, k = T(0.1), alpha = T(0.5),
            vmax = T(6), timespan = (zero(T), T(0.3)), timestep = T(0.1))
        ansatz = GeneratingFunctionVlasovAnsatz(;
            sampler = HaltonSampler(npairs = 100, sigma = 1.6))
        tols, guesses = T[], Vector{T}[]
        r = M._integrate_genfun(problem, ansatz, PoincareGeneratingVlasov(),
            M._PARTICLE_ITERATIONS, recording_solve([3, 7, 2], tols, guesses))
        @test r.max_iterations == 7
        @test length(tols) == 3
        @test all(g -> maximum(abs, g) > 10, guesses)
        @test tols == [T(100) * eps(T) * max(one(T), maximum(abs, g)) for g in guesses]

        tols, guesses = T[], Vector{T}[]
        M._integrate_genfun(problem, ansatz, PoincareGeneratingVlasov(tol = 1e-9),
            M._PARTICLE_ITERATIONS, recording_solve([1, 1, 1], tols, guesses))
        @test tols == fill(T(1e-9), 3)
    end

    # The particle stop accepts an update of exactly `4 eps(T) max(1, ‖displacement‖∞)`.
    @testset "The particle stop at its bound, $T" for T in (Float64, Float32)
        for u in (one(T) / 4, one(T), T(8))
            bound = 4 * eps(T) * max(one(T), u)
            @test M._particle_stop(bound, -bound / 2, u, zero(T))
            @test !M._particle_stop(nextfloat(bound), zero(T), zero(T), -u)
        end
    end

    @testset "The particles of a caller's sampler, $T" for T in (Float64, Float32)
        problem = NonlinearVlasovPoisson.landau_damping(; T, k = T(0.5), alpha = T(0.25),
            vmax = T(6), timespan = (zero(T), T(0.3)), timestep = T(0.1))
        stored = sample_particles(HaltonSampler(npairs = 50), problem)
        sampler = StoredSampler(map(copy, stored))
        method = SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler),
            ComposedFlowMapVlasov())
        first_run = integrate(problem, method)
        second_run = integrate(problem, method)
        # The run copies the particles: the stored set does not change, and a second run equals
        # the first.
        @test sampler.particles == stored
        @test first_run.positions !== sampler.particles.positions
        @test first_run.positions != stored.positions
        @test second_run == first_run

        # Particles of another element type are converted to T.
        wide = StoredSampler(map(v -> Float64.(v), stored))
        r = integrate(problem,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler = wide),
                PoincareGeneratingVlasov()))
        @test r.converged
        assert_no_upcast(r.positions, T)
        assert_no_upcast(r.velocities, T)
        assert_no_upcast(r.weights, T)

        # A particle that is not finite is refused, in each of the three arrays.
        for key in (:positions, :velocities, :weights)
            broken = map(copy, stored)
            broken[key][3] = T(NaN)
            bad = SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = StoredSampler(broken)),
                ComposedFlowMapVlasov())
            @test throws_argument(
                r"^sample_particles of StoredSampler returns a particle that is not finite",
                () -> integrate(problem, bad))
        end
        # No particle, and vectors of unequal length, are refused.
        for particles in ((; positions = T[], velocities = T[], weights = T[]),
            (; positions = T[1, 2], velocities = T[0.1], weights = T[2, 2]),
            (; positions = T[1, 2], velocities = T[0.1, 0.2], weights = T[2]))
            bad = SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = StoredSampler(particles)),
                ComposedFlowMapVlasov())
            @test throws_argument(
                r"^sample_particles of StoredSampler returns \d+ positions, \d+ velocities",
                () -> integrate(problem, bad))
        end

        # One particle at rest at x_a with weight -1 is an equilibrium of its own one-mode field,
        # `φ'' = 2/L > 0` there, so every caustic determinant is above 1: `1 + h²/L` for Type-2
        # and `1 + h²/(2L)` for order 2.
        L, h = T(4π), T(0.1)
        lone = StoredSampler((; positions = T[0], velocities = T[0], weights = T[-1]))
        lone_run(c) = integrate(problem,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler = lone, nmodes = 1), c))
        @test lone_run(Type2GeneratingVlasov()).min_caustic ≈ 1 + h^2 / L rtol=8 * eps(T)
        @test lone_run(PoincareGeneratingVlasov()).min_caustic ≈ 1 + h^2 / (2L) rtol=8 *
                                                                                     eps(T)
        @test lone_run(PoincareGeneratingVlasov(order = 4)).min_caustic > 1 + h^2 / (4L)

        # With the weight `2L/h²` the particle is at rest in its own field, `φ'' = -4/h²` at x_a,
        # so every Type-2 determinant is `1 - 2 = -1`: `integrate` reports it with its sign.
        heavy = StoredSampler((; positions = T[0], velocities = T[0], weights = [2L / h^2]))
        heavy_run = integrate(problem,
            SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = heavy, nmodes = 1),
                Type2GeneratingVlasov()))
        @test heavy_run.min_caustic ≈ -1 rtol=8 * eps(T)
        @test !heavy_run.caustic_free
    end

    @testset "The ansatz is not a method" begin
        ansatz = GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 10))
        problem = NonlinearVlasovPoisson.landau_damping(; alpha = 0.25)
        @test throws_argument(
            r"^GeneratingFunctionVlasovAnsatz is an ansatz, not a method",
            () -> integrate(problem, ansatz))
        for method in (SpaceTimeGalerkin(ansatz),
            SpaceTimeGalerkin(ansatz, LowVariationalCoupling()))
            @test throws_argument(r"cannot pair with a GeneratingFunctionVlasovAnsatz",
                () -> integrate(problem, method))
        end
        low_ansatz = LowFlowMapAnsatz(; degree = 3, ncells = 16, xspan = xspan(problem),
            vspan = vspan(problem), nparticles = (24, 32))
        low_method = SpaceTimeGalerkin(low_ansatz, PoincareGeneratingVlasov())
        @test throws_argument(
            r"^PoincareGeneratingVlasov cannot pair with a LowFlowMapAnsatz",
            () -> integrate(problem, low_method))
    end

    @testset "The guards" begin
        # Constructors: counts, order and sigma.
        for (make, name) in ((n -> HaltonSampler(npairs = n), "npairs"),
            (n -> QuietStartSampler(nx = n, nv = 2), "nx"),
            (n -> QuietStartSampler(nx = 1, nv = n), "nv"),
            (
            n -> GeneratingFunctionVlasovAnsatz(; sampler = nothing, nmodes = n), "nmodes"),
            (n -> ComposedFlowMapVlasov(max_iterations = n), "max_iterations"),
            (n -> PoincareGeneratingVlasov(max_iterations = n), "max_iterations"),
            (n -> Type2GeneratingVlasov(max_iterations = n), "max_iterations"))
            @test throws_argument(Regex("^$name must be an integer, not a Bool"),
                () -> make(true))
            for n in (0, -1)
                @test throws_argument(Regex("^$name must be ≥ 1"), () -> make(n))
            end
            # A non-integer count fails the `::Integer` keyword annotation; no guard writes it.
            # ast-grep-ignore: test-throws-bare-type
            @test_throws TypeError make(1.5)
        end
        @test throws_argument(r"^nv must be even", () -> QuietStartSampler(nx = 1, nv = 3))
        for order in (1, 3, true, 4.0)
            @test throws_argument(r"^order must be 2 or 4",
                () -> PoincareGeneratingVlasov(; order))
        end
        for make in (s -> HaltonSampler(npairs = 1, sigma = s),
            s -> QuietStartSampler(nx = 1, nv = 2, sigma = s))
            @test throws_argument(r"^sigma must be a real number, not a Bool", () -> make(true))
            for s in (0, Inf)
                @test throws_argument(r"^sigma must be finite and positive in Float64",
                    () -> make(s))
            end
        end
        # A positional call passes the same checks, and a valid one equals the keyword call.
        for (pattern, make) in ((r"^npairs must be ≥ 1", () -> HaltonSampler(0, 1.0)),
            (r"^nv must be even", () -> QuietStartSampler(1, 3, 1.0)),
            (r"^sigma must be finite and positive", () -> QuietStartSampler(1, 2, 0.0)),
            (r"^nmodes must be ≥ 1", () -> GeneratingFunctionVlasovAnsatz(nothing, 0)),
            (r"^max_iterations must be ≥ 1", () -> ComposedFlowMapVlasov(nothing, 0)),
            (r"^order must be 2 or 4", () -> PoincareGeneratingVlasov(3, nothing, 40)),
            (r"^tol must be nothing or a real number",
            () -> Type2GeneratingVlasov(true, 40)))
            @test throws_argument(pattern, make)
        end
        @test HaltonSampler(3, 1.5) == HaltonSampler(npairs = 3, sigma = 1.5)
        @test QuietStartSampler(3, 4, 1.5) == QuietStartSampler(nx = 3, nv = 4, sigma = 1.5)
        @test PoincareGeneratingVlasov(4, 1e-9, 7) ==
              PoincareGeneratingVlasov(order = 4, tol = 1e-9, max_iterations = 7)
        # The missing `sampler` and the keywords a coupling does not take are errors of the
        # language, which no guard writes.
        # ast-grep-ignore: test-throws-bare-type
        @test_throws UndefKeywordError GeneratingFunctionVlasovAnsatz(nmodes = 2)
        for (_, c) in GENFUN_COUPLINGS
            make = typeof(c).name.wrapper
            # ast-grep-ignore: test-throws-bare-type
            @test_throws MethodError make(sampler = HaltonSampler(npairs = 1))
            # ast-grep-ignore: test-throws-bare-type
            @test_throws MethodError make(nmodes = 2)
        end

        # Int32 counts convert.
        short = NonlinearVlasovPoisson.landau_damping(;
            alpha = 0.25, timespan = (0, 0.5), timestep = 0.1)
        run_of(sampler; c = PoincareGeneratingVlasov()) = integrate(short,
            SpaceTimeGalerkin(GeneratingFunctionVlasovAnsatz(; sampler), c))
        @test run_of(HaltonSampler(npairs = Int32(1500))) ==
              run_of(HaltonSampler(npairs = 1500))

        # tol is converted to T before its range is checked.
        tiny_tol = PoincareGeneratingVlasov(tol = 1e-46)
        @test run_of(HaltonSampler(npairs = 50); c = tiny_tol).times ≈ 0:0.1:0.5
        short32 = NonlinearVlasovPoisson.landau_damping(;
            T = Float32, alpha = 0.25f0, timespan = (0.0f0, 0.5f0), timestep = 0.1f0)
        method32 = SpaceTimeGalerkin(
            GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 50)), tiny_tol)
        @test throws_argument(r"^tol must be finite and positive in Float32",
            () -> integrate(short32, method32))
        @test throws_argument(r"^tol must be nothing or a real number",
            () -> Type2GeneratingVlasov(tol = true))
        # tol must be finite in T, and sigma a finite normal number in T.
        for (tol, problem) in ((Inf, short), (1e39, short32))
            m = SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 50)),
                PoincareGeneratingVlasov(; tol))
            @test throws_argument(r"^tol must be finite and positive in Float",
                () -> integrate(problem, m))
        end
        for (sigma, problem, T) in ((1e-320, short, Float64), (1e-50, short32, Float32),
            (1e39, short32, Float32))
            for sampler in (HaltonSampler(npairs = 10; sigma),
                QuietStartSampler(nx = 1, nv = 2; sigma))
                name = nameof(typeof(sampler))
                @test throws_argument(
                    Regex("^sigma = .* of $name is not a finite normal number in $T"),
                    () -> sample_particles(sampler, problem))
            end
        end
        # A count above typemax(Int) is refused, not truncated.
        @test throws_argument(r"^npairs must be ≤ typemax\(Int\)",
            () -> HaltonSampler(npairs = Int128(2)^70))
        # A particle count `2 npairs` or `nx nv` above typemax(Int) is refused, not wrapped.
        @test HaltonSampler(npairs = typemax(Int) ÷ 2).npairs == typemax(Int) ÷ 2
        @test throws_argument(r"^2 npairs must be ≤ typemax\(Int\)",
            () -> HaltonSampler(npairs = typemax(Int) ÷ 2 + 1))
        @test QuietStartSampler(nx = 2^31, nv = 2^31).nx == 2^31
        @test throws_argument(r"^nx nv must be ≤ typemax\(Int\)",
            () -> QuietStartSampler(nx = 2^32, nv = 2^32))

        # The element type of the problem.
        big = NonlinearVlasovPoisson.landau_damping(;
            T = BigFloat, alpha = big"0.25", timespan = (big"0", big"0.2"))
        method = SpaceTimeGalerkin(
            GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 10)),
            ComposedFlowMapVlasov())
        @test throws_argument(r"^the element type T = BigFloat", () -> integrate(big, method))

        # The values of initial_distribution, the nodes and the span, in both precisions.
        for T in (Float64, Float32)
            problem_of(f0; timespan = (zero(T), T(0.2)), timestep = T(0.1), vmax = T(6)) = LowVlasovProblem(;
                initial_distribution = f0, timespan, timestep,
                xspan = (zero(T), T(4π)), vspan = (-vmax, vmax))
            for (value, pattern) in ((T(NaN), r"^initial_distribution must be finite"),
                (T(Inf), r"^initial_distribution must be finite"),
                (-1, r"^initial_distribution must be finite"),
                (true, r"^initial_distribution must return a real number"),
                (1 + 0im, r"^initial_distribution must return a real number"),
                ("1", r"^initial_distribution must return a real number"),
                (0, r"^initial_distribution integrates to zero"),
                (floatmax(T) / 2, r"^the unnormalised particle weights sum to"))
                problem = problem_of((x, v, p) -> value)
                @test throws_argument(pattern, () -> integrate(problem, method))
            end
            ones_int = sample_particles(HaltonSampler(npairs = 10), problem_of((
                x, v, p) -> 1))
            ones_float = sample_particles(HaltonSampler(npairs = 10),
                problem_of((x, v, p) -> one(T)))
            @test ones_int == ones_float

            narrow = NonlinearVlasovPoisson.landau_damping(; T, alpha = T(0.25), vmax = T(2))
            quiet = SpaceTimeGalerkin(
                GeneratingFunctionVlasovAnsatz(;
                    sampler = QuietStartSampler(nx = 15, nv = 200)),
                ComposedFlowMapVlasov())
            @test throws_argument(
                r"^QuietStartSampler places a node at v = .* outside vspan",
                () -> integrate(narrow, quiet))

            short_span = problem_of(NonlinearVlasovPoisson._landau_f0;
                timespan = (zero(T), T(0.05)))
            @test throws_argument(r"^timespan .* yield fewer than 1 step",
                () -> integrate(short_span, method))

            one_step = problem_of(
                (x, v, p) -> NonlinearVlasovPoisson._landau_f0(x, v,
                    (k = T(0.5), alpha = T(0.25)));
                timespan = (zero(T), T(0.1)))
            one_run = integrate(one_step, method)
            for key in (:times, :electric_energy, :kinetic_energy, :total_energy, :momentum,
                :gauss_residual)
                @test length(one_run[key]) == 2
            end

            huge = problem_of(
                (x, v, p) -> NonlinearVlasovPoisson._landau_f0(x, v,
                    (k = T(0.5), alpha = T(0.25)));
                timespan = (zero(T), floatmax(T) / 3), timestep = floatmax(T) / 3)
            # The Type-2 step refuses its non-finite determinant `1 + (h²/2) φ''` first.
            for (name, c) in GENFUN_COUPLINGS
                m = SpaceTimeGalerkin(
                    GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 10)), c)
                pattern = name == "type2" ?
                          r"^the Type-2 step of timestep .* has a singular or non-finite" :
                          r"^step 1 of timestep .* leaves a non-finite state"
                @test throws_argument(pattern, () -> integrate(huge, m))
            end
        end
    end

    @testset "Float32, inference and JET: $name" for (name, c) in GENFUN_COUPLINGS
        ansatz = GeneratingFunctionVlasovAnsatz(;
            sampler = HaltonSampler(npairs = 300, sigma = 1.6))
        for T in (Float32, Float64)
            problem = NonlinearVlasovPoisson.landau_damping(;
                T, k = T(0.5), alpha = T(0.25),
                vmax = T(6), timespan = (zero(T), T(4)), timestep = T(0.1))
            method = SpaceTimeGalerkin(ansatz, c)
            r = @inferred integrate(problem, method)
            @test r.converged
            for key in FLOAT_FIELDS
                assert_no_upcast(r[key], T)
            end
            test_histories(r, sample_particles(ansatz.sampler, problem), T)
            # The same run through the field-solve seam, for the stop tolerance of each solve.
            seam, tols = run_with_tols(problem, ansatz, c)
            @test seam == r
            f = field_of(problem, 6)
            @test run_det_defect(c, f, r, T(0.1)).ratio ≤ 1
            @test all(r.gauss_residual[2:end] .≤ tols)
            @test relative_drift(r) < 5e-3
            if isdefined(JET, :JET_AVAILABLE) && JET.JET_AVAILABLE
                rep = JET.report_opt(M._integrate_genfun,
                    (typeof(problem), typeof(ansatz), typeof(c)); target_modules = (M,))
                @test isempty(JET.get_reports(rep))
            end
        end
    end

    @testset "The same run far from the origin: $name" for (name, c) in GENFUN_COUPLINGS
        f0_s(x, v, p) = (1 + p.α * cos(p.k * (x - p.s))) * exp(-v^2 / 2) /
                        sqrt(2 * oftype(x, π))
        function shifted_run(s::T) where {T}
            L = T(4) * T(π)
            prob = LowVlasovProblem(; initial_distribution = f0_s,
                params = (s = s, k = T(0.5), α = T(0.5)), timespan = (zero(T), T(2)),
                timestep = T(0.1), xspan = (s, s + L), vspan = (-T(6), T(6)))
            ansatz = GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 300))
            return integrate(prob, SpaceTimeGalerkin(ansatz, c))
        end
        @testset "$(typeof(s))" for (s, rtol) in ((1000.0, 1e-10), (200.0f0, 1.0f-4))
            res_0 = shifted_run(zero(s))
            res_s = shifted_run(s)
            @test res_0.converged
            @test res_s.converged
            @test isapprox(res_s.electric_energy, res_0.electric_energy; rtol)
        end
    end

    @testset "Negative controls" begin
        # A non-symplectic map breaks the Jacobian and the Casimir that the methods keep.
        rng = Xoshiro(77)
        W1 = 0.25 * randn(rng, 6, 2)
        b1 = 0.1 * randn(rng, 6)
        W2 = 0.15 * randn(rng, 2, 6)
        nonsymplectic(z) = begin
            dz = W2 * tanh.(W1 * [sin(0.5 * z[1]), z[2]] .+ b1)
            [z[1] + z[2] / 2 + dz[1], z[2] + dz[2]]
        end
        nodes = sample_particles(landau_ansatz.sampler, landau)
        f0 = landau_f0(0.25)
        Js = [ForwardDiff.jacobian(nonsymplectic, [
                  nodes.positions[p], nodes.velocities[p]])
              for p in 1:100]
        dets = det.(Js)
        w = nodes.weights[1:100]
        fw = [f0(nodes.positions[p], nodes.velocities[p]) for p in 1:100]
        # The map fails the round-off bound of `|det DΨ - 1|` that the methods' step maps pass.
        @test maximum(abs(det(J) - 1) /
                      (P_DET * eps() * (abs(J[1, 1] * J[2, 2]) + abs(J[1, 2] * J[2, 1])))
        for J in Js) > 1
        @test abs(sum(w .* fw ./ abs.(dets)) - sum(w .* fw)) / sum(w .* fw) > 1e-3
    end

    @testset "Pareto record" begin
        # The 3-axis record of the four Landau runs: the degrees of freedom, the accuracy and the
        # drift, and the symplecticity defect.
        records = [(; label = name, dof = 12, error = landau_errors[name],
                       rel_dE = relative_drift(landau_runs[name]),
                       symp_defect = landau_defects[name].defect)
                   for (name, c) in GENFUN_COUPLINGS]
        rows = pareto_frontier_summary(records).rows
        @test length(rows) == 4
        @test all(row -> row.dof == 12, rows)
        @test all(row -> row.symp_defect == landau_defects[row.label].defect, rows)
        @test sort([row.label for row in rows]) == sort(first.(collect(GENFUN_COUPLINGS)))
    end
end
