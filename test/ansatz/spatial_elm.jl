using ForwardDiff
using JET
using LinearAlgebra: I, Diagonal, opnorm, svdvals
using MultisymplecticIntegrators
using Random: AbstractRNG, Xoshiro
using SimpleSplines: Dirichlet, Free, Periodic
using Test

using GeometricBase: parameters
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, nlsolution,
                                residual!, reset!, solutionstep, solver
using GeometricSolutions: GeometricSolution, ReturnCode, timesteps
using GeometricSolvers: DogLeg, LUFactorization, Newton

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")

elm(T; kwargs...) = SpatialELMAnsatz(; xspan = (zero(T), one(T)), kwargs...)
elm_span(xspan) = SpatialELMAnsatz(; xspan, nfeatures = 6, features = :tanh)

# A boundary kind that is none of the four the ansatz takes.
struct ForeignBoundary <: M.BoundaryCondition end

# The raw features of `ELM_FEATURES` in closed form, in `BigFloat`, from the definitions of the
# docstring of `SpatialELMAnsatz`: the activation at the ramp weight `w_j` and the bias `b_j` drawn
# from `Xoshiro(seed)`, under the envelope `4s(1 - s)` on `Dirichlet()`; on `Periodic()` the
# activation of `cos` of the shifted angle, column 1 identically 1, and `cos kθ`, `sin kθ` for
# `:chebykan`.
function closed_feature(family, kind, nf, j, s, seed)
    s = big(s)
    m = max(nf - 1, 1)
    rng = Xoshiro(seed)
    b = 0.0
    for k in 1:j
        b = -1.4 + 2.8 * (k - 1) / m + 0.15 * (2 * rand(rng) - 1)
    end
    w = (0.6 + 2.6 * (j - 1) / m) * (iseven(j) ? -1 : 1)
    σ = Dict(:tanh => tanh, :sin => sin, :silu => z -> z / (1 + exp(-z)),
        :swish => z -> z / (1 + exp(-2z)), :mish => z -> z * tanh(log1p(exp(z))),
        :snake => z -> z + big(0.8) * sin(z)^2,
        :rational => z -> (z + z^2 / 2 + z^3 / 4) / (1 + z^2 / 2))
    env = kind === :dirichlet ? 4s * (1 - s) : big(1)
    if kind === :periodic
        j == 1 && return big(1)
        θ = 2 * big(π) * s
        family in keys(σ) &&
            return σ[family](abs(w) * cos(θ - 2 * big(π) * (j - 1) / nf) + b)
    end
    if family in keys(σ)
        return env * σ[family](w * (2s - 1) + b)
    elseif family === :periodic_rbf
        c = (j - big(1.5)) / m
        Δθ = 2 * big(π) / m
        κ = 1 / (big(1.8) * Δθ)^2
        return env * exp(κ * (cos(2 * big(π) * (s - c)) - 1))
    elseif family === :fourier
        j == 1 && return env
        k = j ÷ 2
        return env * (iseven(j) ? cos(2 * big(π) * k * s) : sin(2 * big(π) * k * s))
    elseif kind === :periodic
        k = j ÷ 2
        θ = 2 * big(π) * s
        return iseven(j) ? cos(k * θ) : sin(k * θ)
    end
    return env * cos((j - 1) * acos(2s - 1))
end

@testset "SpatialELMAnsatz" begin
    @testset "the Dirichlet and inflow/outflow bases vanish at their ends, $T" for T in (
        Float64, Float32)
        for f in M.ELM_FEATURES
            a = elm(T; nfeatures = 12, features = f)
            bound = 10 * eps(T) * maximum(abs, a.Φ)
            @test maximum(abs, M.elm_basis(a, zero(T))[1]) ≤ bound
            @test maximum(abs, M.elm_basis(a, one(T))[1]) ≤ bound

            io = elm(T; nfeatures = 12, features = f, x_boundary = InflowOutflow())
            # side 1 vanishes at `a` only, side 2 at `b` only
            bound1 = 10 * eps(T) * maximum(abs, io.Φ)
            bound2 = 10 * eps(T) * maximum(abs, io.Φ2)
            @test maximum(abs, M.elm_basis(io, zero(T), 1)[1]) ≤ bound1
            @test maximum(abs, M.elm_basis(io, one(T), 1)[1]) > 1000 * bound1
            @test maximum(abs, M.elm_basis(io, one(T), 2)[1]) ≤ bound2
            @test maximum(abs, M.elm_basis(io, zero(T), 2)[1]) > 1000 * bound2
        end
    end

    @testset "orthonormality and the truncation" begin
        bases = Dict(T => elm(T; nfeatures = 40, features = :tanh, ncells = 32, n = 4)
        for T in (Float64, Float32))
        for (T, a) in bases
            @test a.rtol == max(T(1e-10), 1000 * eps(T))
            r = M.nspace_functions(a)
            σ = a.singular_values
            W = Diagonal(a.qweights)
            # the rounding of the `q`-term sums of `Φᵀ W Φ`, as in "orthonormality to round-off"
            @test opnorm(a.Φ' * W * a.Φ - I) ≤ length(a.nodes) * eps(T)
            F = [M.raw_feature(a, j, x)[1] for x in a.nodes, j in 1:40]
            σF = svdvals(sqrt.(a.qweights) .* F)
            @test r == count(>(a.rtol * σF[1]), σF)
            @test r < 40
            # the recorded spectrum has a tail below the cut
            @test σ[end] < a.rtol * σ[1]
        end
        # The Float32 basis keeps the Float64 singular values above the Float32 cut.
        σ64 = bases[Float64].singular_values
        @test M.nspace_functions(bases[Float32]) ==
              count(>(1000 * eps(Float32) * σ64[1]), σ64)

        half = elm(
            Float64; nfeatures = 40, features = :tanh, ncells = 32, n = 4, rtol = 0.5)
        σ = half.singular_values
        @test M.nspace_functions(half) == count(>(0.5 * σ[1]), σ)
        @test M.nspace_functions(half) < M.nspace_functions(bases[Float64])

        whole = elm(Float64; nfeatures = 12, features = :tanh, rtol = 0)
        @test M.nspace_functions(whole) == count(>(0), whole.singular_values) == 12
    end

    @testset "orthonormality to round-off, $T" for T in (Float64, Float32)
        # Each entry of `Φᵀ W Φ` sums `q` products of a basis of unit norm, whose rounding is about
        # `q eps(T)` at most; the first pass alone leaves an error of about `eps(T) σ₁ / σ_r`,
        # and `σ₁ / σ_r` reaches 8e9 here in `Float64` and 8e3 in `Float32`.
        for f in M.ELM_FEATURES, bc in (Dirichlet(), Periodic(), Free(), InflowOutflow()),
            nf in (12, 20)
            a = elm(T; nfeatures = nf, features = f, x_boundary = bc)
            W = Diagonal(a.qweights)
            bound = length(a.nodes) * eps(T)
            @test opnorm(a.Φ' * W * a.Φ - I) ≤ bound
            @test opnorm(a.Φ2' * W * a.Φ2 - I) ≤ bound
        end
    end

    @testset "a cut at zero keeps no round-off direction, $T" for T in (Float64, Float32)
        # On a rule of few nodes, features repeat each other at the nodes, and the weighted SVD
        # has singular values at round-off; the floor `min(q, nfeatures) eps(T)` of the cut drops
        # them, so the basis stays finite and orthonormal at `rtol = 0`. The Gram entries round in
        # their `q`-term sums, and the QR factorisation and the triangular solve of the second pass
        # each round by about `r eps(T)`, which the few nodes here do not make negligible.
        for f in M.ELM_FEATURES, bc in (Dirichlet(), Periodic(), Free(), InflowOutflow()),
            nf in (2, 6), n in 1:3
            a = elm(
                T; nfeatures = nf, features = f, x_boundary = bc, ncells = 1, n, rtol = 0)
            W = Diagonal(a.qweights)
            bound = (length(a.nodes) + 2 * M.nspace_functions(a)) * eps(T)
            @test all(isfinite, a.Φ) && all(isfinite, a.Φ2)
            @test opnorm(a.Φ' * W * a.Φ - I) ≤ bound
            @test opnorm(a.Φ2' * W * a.Φ2 - I) ≤ bound
            if !(bc isa InflowOutflow)
                σ = a.singular_values
                @test M.nspace_functions(a) == count(>(min(n, nf) * eps(T) * σ[1]), σ)
            end
        end
    end

    @testset "the cut of the inflow/outflow bases to their common rank" begin
        # The two envelopes of `:tanh` with 8 features in `Float32` have ranks that differ.
        a = elm(Float32; nfeatures = 8, features = :tanh, x_boundary = InflowOutflow())
        ranks = map((1, 2)) do side
            F = [M.raw_feature(a, j, x, side)[1] for x in a.nodes, j in 1:8]
            σF = svdvals(sqrt.(a.qweights) .* F)
            count(>(a.rtol * σF[1]), σF)
        end
        @test ranks[1] != ranks[2]
        r = M.nspace_functions(a)
        @test r == minimum(ranks)
        @test size(a.Φ, 2) == size(a.Φx, 2) == size(a.transform, 2) == r
        @test size(a.Φ2, 2) == size(a.Φx2, 2) == size(a.transform2, 2) == r
        @test length(M.elm_basis(a, 0.5f0, 1)[1]) == length(M.elm_basis(a, 0.5f0, 2)[1]) ==
              r
        W = Diagonal(a.qweights)
        bound = length(a.nodes) * eps(Float32)
        @test opnorm(a.Φ' * W * a.Φ - I) ≤ bound
        @test opnorm(a.Φ2' * W * a.Φ2 - I) ≤ bound
    end

    @testset "the scale of the span, $T" for T in (Float64, Float32)
        unit = elm(T; nfeatures = 12, features = :tanh)
        σ = unit.singular_values
        r = M.nspace_functions(unit)
        for L in (T(3e8), T(3e-8))
            a = SpatialELMAnsatz(xspan = (zero(T), L), nfeatures = 12, features = :tanh)
            @test M.nspace_functions(a) == r
            @test maximum(abs.(sqrt(L) .* a.Φ .- unit.Φ)) ≤ 10 * eps(T) * σ[1] / σ[r]
            @test all(isfinite, a.Φx)
        end
    end

    @testset "the derivative basis and the lift, $T" for T in (Float64, Float32)
        xspan = (T(-0.5), T(0.75))
        nf = 12
        # Each side multiplies a row of the raw derivatives `Fx` by the transform, whose columns
        # have a 2-norm of at most `1 / σ_r` and so a 1-norm of at most `√nf / σ_r`. The ForwardDiff
        # row and the evaluator's row round the chain rule of each feature in at most 4 operations
        # each, so they differ by at most 8 roundings of `max|Fx|`, and each of the two products
        # rounds by at most `nf eps(T)` of its sum: `(8 + 2nf) √nf eps(T) max|Fx| / σ_r`. The stored
        # `Φx = (Fx V Σ⁻¹) R⁻¹` and the evaluator's `Fx (V Σ⁻¹ R⁻¹)` take two products of `nf` terms
        # and two triangular solves of `r ≤ nf` terms: `(2nf + 2r) √nf eps(T) max|Fx| / σ_r`.
        for f in M.ELM_FEATURES, bc in (Dirichlet(), Periodic(), Free(), InflowOutflow())

            a = SpatialELMAnsatz(; xspan, nfeatures = nf, features = f, x_boundary = bc)
            r = M.nspace_functions(a)
            for side in (bc isa InflowOutflow ? (1, 2) : (1,))
                σ = side == 1 ? a.singular_values : a.singular_values2
                Fx = M._feature_matrices(a.raw, a.x_boundary, side, a.nodes)[2]
                unit = eps(T) * maximum(abs, Fx) / σ[r]
                Φx = side == 1 ? a.Φx : a.Φx2
                @test all(a.nodes) do x
                    maximum(abs.(ForwardDiff.derivative(y -> M.elm_basis(a, y, side)[1], x) .-
                                 M.elm_basis(a, x, side)[2])) ≤ (8 + 2nf) * sqrt(nf) * unit
                end
                # the stored derivative basis is the evaluator's at the nodes
                @test all(enumerate(a.nodes)) do (i, x)
                    maximum(abs.(Φx[i, :] .- M.elm_basis(a, x, side)[2])) ≤
                    (2nf + 2r) * sqrt(nf) * unit
                end
            end
        end
        sides = (
            left = (u = [T(0.3)], v = [T(0.7)]), right = (u = [T(-1.1)], v = [T(-0.2)]))
        for x in (T(-0.5), T(0.1), T(0.75))
            ℓw = M.dirichlet_lift(sides, 1, x, xspan)[3]
            @test abs(ℓw -
                      ForwardDiff.derivative(y -> M.dirichlet_lift(sides, 1, y, xspan)[1],
                x)) ≤ 10 * eps(T)
            @test ℓw isa T
        end
    end

    @testset "the raw features of each family, $T" for T in (Float64, Float32)
        a0, L = T(-0.5), T(1.25)
        nf = 12
        # `s = (x - a) / L` rounds in 2 operations, and the weight, the bias or the centre of a
        # feature rounds once on assignment to `T`, which moves `f_j` by at most
        # `4 eps(T) max|∂_s f_j|`; the activation or the cosine (2 roundings), the envelope (3) and
        # the sign (1) round `f_j` by at most `6 eps(T) max|f_j|`. The sum is at most
        # `10 eps(T) (max|f_j| + max|∂_s f_j|)`, the maxima over the nodes.
        for f in M.ELM_FEATURES,
            (bc, kind) in ((Dirichlet(), :dirichlet), (Periodic(), :periodic))

            a = SpatialELMAnsatz(xspan = (a0, a0 + L), nfeatures = nf, features = f,
                x_boundary = bc)
            @test all(1:nf) do j
                values = [M.raw_feature(a, j, x) for x in a.nodes]
                bound = 10 * eps(T) *
                        (maximum(abs ∘ first, values) + L * maximum(abs ∘ last, values))
                all(zip(a.nodes, values)) do (x, (fj, _))
                    s = (big(x) - big(a0)) / big(L)
                    abs(fj - closed_feature(f, kind, nf, j, s, 1234)) ≤ bound
                end
            end
            kind === :periodic &&
                @test all(x -> M.raw_feature(a, 1, x) == (one(T), zero(T)),
                    a.nodes)
        end
    end

    @testset "the draws in each precision" begin
        a64 = elm(Float64; nfeatures = 12, features = :tanh, seed = 1234)
        a32 = elm(Float32; nfeatures = 12, features = :tanh, seed = 1234)
        @test a32.raw.weights == Float32.(a64.raw.weights)
        @test a32.raw.biases == Float32.(a64.raw.biases)
        b1 = elm(Float64; nfeatures = 12, features = :tanh, seed = 7)
        b2 = elm(Float64; nfeatures = 12, features = :tanh, seed = 7)
        @test b1.raw.biases == b2.raw.biases && b1.Φ == b2.Φ
        @test b1.raw.biases != a64.raw.biases
        @test !any(T -> T <: AbstractRNG, fieldtypes(typeof(a64)))
        @test !any(T -> T <: AbstractRNG, fieldtypes(typeof(a64.raw)))
    end

    @testset "one feature and the quadrature counts, $T" for T in (Float64, Float32)
        for f in M.ELM_FEATURES, bc in (Dirichlet(), Periodic(), Free(), InflowOutflow())

            a = elm(T; nfeatures = 1, features = f, x_boundary = bc)
            @test M.nspace_functions(a) == 1
            @test !any(isnan, a.Φ) && !any(isnan, a.Φx)
            # on `Periodic()` the one function is the constant mode
            if bc isa Periodic
                @test maximum(a.Φ) - minimum(a.Φ) ≤ 10 * eps(T) * maximum(abs, a.Φ)
            end
            b = elm(T; nfeatures = 6, features = f, x_boundary = bc, ncells = 1, n = 1)
            @test M.nspace_functions(b) == 1
            @test !any(isnan, b.Φ)
        end
    end

    @testset "the energy diagnostic of the ansatz, $T" for T in (Float64, Float32)
        problem = Wave.problem(
            T = T, timespan = (zero(T), 5 * T(0.05)), timestep = T(0.05),
            xstep = T(0.05))
        # The trace velocity of a time basis of degree 1 is the slab's mean velocity, whose energy
        # error is of first order in the step; the quadratic time basis of `:gauss2` stores the
        # velocity at the top, as the B-spline ansatz of degree 2 does in `test/diagnostics.jl`.
        a = elm(T; nfeatures = 12, features = :tanh, time_scheme = :gauss2)
        result = integrate(problem, SpaceTimeGalerkin(a, CoefficientRestriction()))
        err = energy_error(problem, a, result.traces)
        @test length(err) == length(result.traces) == 5
        @test eltype(err) === T
        @test err[1] == 0
        @test all(<(1e-3), err)
        @test abs(sum(M.space_quadrature_weights(a)) - one(T)) ≤ 10 * eps(T)
        L = SpatialELMAnsatz(xspan = (T(-0.5), T(0.75)), nfeatures = 4, features = :tanh)
        @test abs(sum(M.space_quadrature_weights(L)) - T(1.25)) ≤ 10 * eps(T)
        m = which(energy_error, Tuple{typeof(problem), typeof(a), typeof(result.traces)})
        @test m.sig.parameters[3] <: SpatialELMAnsatz
    end

    @testset "the boundary kind's refusals, $T" for T in (Float64, Float32)
        io(problem) = SpatialELMAnsatz(xspan = problem.xspan, nfeatures = 8,
            features = :tanh, x_boundary = InflowOutflow())
        build(problem) = GeometricIntegrator(problem,
            SpaceTimeGalerkin(io(problem), CoefficientRestriction()))
        span = (zero(T), T(0.1))
        for c in (zero(T), T(NaN))
            p = LinearTransport.problem(T = T, params = (c = c,), timespan = span,
                timestep = T(0.05))
            @test_throws r"^ArgumentError: InflowOutflow\(\) needs a finite, non-zero speed c" build(p)
        end
        @test_throws r"^ArgumentError: InflowOutflow\(\) takes the transport density of LinearTransport" build(Wave.problem(
            T = T, timespan = span, timestep = T(0.05)))
        @test_throws r"^ArgumentError: InflowOutflow\(\) takes the transport density of LinearTransport" build(VectorWave.problem(
            T = T, timespan = span, timestep = T(0.05)))
        p = Wave.problem(T = T, timespan = span, timestep = T(0.05))
        a = elm(T; nfeatures = 8, features = :tanh)
        @test_throws r"^ArgumentError: HardConstraintLifting cannot pair with a SpatialELMAnsatz" GeometricIntegrator(
            p, SpaceTimeGalerkin(a, HardConstraintLifting()))
        @test_throws r"^ArgumentError: WeakInitialCondition cannot pair with a SpatialELMAnsatz" GeometricIntegrator(
            p, SpaceTimeGalerkin(a, WeakInitialCondition()))
        @test_throws r"^ArgumentError: FixedBoundary cannot pair with a SpatialELMAnsatz" GeometricIntegrator(
            p, SpaceTimeGalerkin(a, FixedBoundary()))
        for target in (InitialCondition(), ExactSolution())
            @test_throws r"^ArgumentError: SpatialELMAnsatz takes the initial guess Continuation\(\), got FitTo" GeometricIntegrator(
                p, SpaceTimeGalerkin(a, CoefficientRestriction();
                    initial_guess = FitTo(target)))
        end
    end

    @testset "element types and the span" begin
        for xs in ((0, 1), (false, true), (0 // 1, 1 // 1), (0.0, 1.0))
            @test elm_span(xs) isa SpatialELMAnsatz{Float64}
        end
        @test elm_span((0.0f0, 1.0f0)) isa SpatialELMAnsatz{Float32}
        @test_throws r"^ArgumentError: SpatialELMAnsatz takes Float32 or Float64, got BigFloat$" elm_span((
            big(0.0), big(1.0)))
        @test_throws r"^ArgumentError: SpatialELMAnsatz takes Float32 or Float64, got Float16$" elm_span((
            Float16(0), Float16(1)))
        @test_throws r"^ArgumentError: xspan must hold floating-point values" elm_span((
            0.0 + 0im, 1.0 + 0im))
        for T in (Float64, Float32)
            for xs in ((T(NaN), one(T)), (zero(T), T(Inf)), (-T(Inf), zero(T)))
                @test_throws r"^ArgumentError: xspan must be finite" elm_span(xs)
            end
            for xs in ((one(T), zero(T)), (T(0.5), T(0.5)))
                @test_throws r"^ArgumentError: xspan must increase" elm_span(xs)
            end
            edge = T === Float32 ? 3.0f38 : 1.0e308
            @test_throws r"^ArgumentError: xspan width overflows" elm_span((
                -T(edge), T(edge)))
            for xs in ((), (zero(T),), (zero(T), T(0.5), one(T)))
                @test_throws r"^ArgumentError: xspan must hold two values" elm_span(xs)
            end
        end
        # a span whose nodes `Float32` resolves only at the ends, where the Dirichlet envelope
        # vanishes, and a span whose weights underflow to zero
        cases = (((1.0f7, 1.0f7 + 1), Dirichlet()),
            (((0.0, 5e-324), bc)
            for bc in (Dirichlet(), Periodic(), Free(), InflowOutflow()))...)
        for (xs, bc) in cases
            @test_throws r"^ArgumentError: SpatialELMAnsatz has no basis function on xspan" SpatialELMAnsatz(
                xspan = xs, nfeatures = 8, features = :tanh, x_boundary = bc)
        end

        # the element type is compared before the span
        p = Wave.problem(timespan = (0.0, 0.1), timestep = 0.05)
        a = SpatialELMAnsatz(xspan = (0.0f0, 2.0f0), nfeatures = 8, features = :tanh)
        @test_throws r"^ArgumentError: the ansatz element type Float32 does not match the problem's Float64" GeometricIntegrator(
            p, SpaceTimeGalerkin(a, CoefficientRestriction()))
        b = SpatialELMAnsatz(xspan = (0.0, 2.0), nfeatures = 8, features = :tanh)
        @test_throws r"^ArgumentError: the ansatz xspan" GeometricIntegrator(
            p, SpaceTimeGalerkin(b, CoefficientRestriction()))
    end

    @testset "the integer and symbol keywords" begin
        a = elm(Float64; nfeatures = Int32(6), ncells = Int32(4), n = Int32(3),
            seed = Int32(5), features = :tanh)
        @test (a.raw.nfeatures, a.ncells, a.n, a.seed) === (6, 4, 3, 5)
        @test elm(Float64; nfeatures = 6, features = :tanh, seed = -1).seed == -1
        for key in (:nfeatures, :ncells, :n, :seed)
            kw = merge((nfeatures = 6, features = :tanh), NamedTuple{(key,)}((true,)))
            @test_throws Regex("^ArgumentError: $key must be an integer, not a Bool") elm(
                Float64; kw...)
            kw = merge((nfeatures = 6, features = :tanh), NamedTuple{(key,)}((1.0,)))
            @test_throws Regex("^ArgumentError: $key must be an integer, got 1.0") elm(
                Float64; kw...)
        end
        for key in (:nfeatures, :ncells, :n, :seed), k in (typemax(UInt64), -big(2)^70)

            kw = merge((nfeatures = 6, features = :tanh), NamedTuple{(key,)}((k,)))
            @test_throws Regex("^ArgumentError: $key must fit in Int, got $k\$") elm(
                Float64; kw...)
        end
        @test elm(Float64; nfeatures = big(6), features = :tanh, seed = UInt8(7)).seed === 7
        for key in (:nfeatures, :ncells, :n), k in (0, -1)

            kw = merge((nfeatures = 6, features = :tanh), NamedTuple{(key,)}((k,)))
            @test_throws Regex("^ArgumentError: $key must be ≥ 1, got $k\$") elm(Float64; kw...)
        end
        for bad in (:relu, "tanh", missing, nothing)
            @test_throws r"^ArgumentError: features must be one of \(:tanh, :sin," elm(
                Float64; nfeatures = 6, features = bad)
            @test_throws r"^ArgumentError: time_scheme must be one of \(:midpoint, :gauss2, :newmark_beta16\)" elm(
                Float64; nfeatures = 6, features = :tanh, time_scheme = bad)
        end
        @test_throws r"^ArgumentError: x_boundary must be Dirichlet\(\), Periodic\(\), Free\(\) or InflowOutflow\(\)" elm(
            Float64; nfeatures = 6, features = :tanh, x_boundary = ForeignBoundary())
        # the one ansatz that takes InflowOutflow()
        @test elm(Float64; nfeatures = 6, features = :tanh, x_boundary = InflowOutflow()).x_boundary ===
              InflowOutflow()
        for rtol in (-1, 1, NaN, Inf)
            @test_throws r"^ArgumentError: rtol must be finite and in \[0, 1\)" elm(
                Float64; nfeatures = 6, features = :tanh, rtol)
        end
        @test_throws r"^ArgumentError: rtol must be a real number" elm(
            Float64; nfeatures = 6, features = :tanh, rtol = "0.1")
    end

    @testset "non-finite data and the options, $T" for T in (Float64, Float32)
        base = Wave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05))
        with(ics, bcs) = LagrangianPDEProblem(base.density; ics_function = ics,
            bcs_function = bcs, solutions = base.solutions, timespan = base.timespan,
            timestep = base.timestep, xspan = base.xspan, xstep = base.xstep,
            params = base.params)
        nanics = (x, p) -> begin
            d = base.ics_function(x, p)
            u = copy(d.u)
            u[2, 1] = T(NaN)
            (u = u, v = d.v, w = d.w)
        end
        # side data `Inf` from the time nodes of step 3 on
        infbcs = (t, p) -> begin
            s = base.bcs_function(t, p)
            t > T(0.1) ?
            (left = (u = [T(Inf)], v = s.left.v, w = s.left.w), right = s.right) :
            s
        end
        a = elm(T; nfeatures = 12, features = :tanh)
        method = SpaceTimeGalerkin(a, CoefficientRestriction())

        r1 = @test_logs (:warn, r"^Nonlinear solver failed at timestep n=1:") match_mode=:any integrate(
            GeometricIntegrator(with(nanics, base.bcs_function), method))
        @test r1.solution.retcode == ReturnCode.Unstable
        @test r1.solution.stats.nnonfinite == 1
        @test r1.solution.stats.naccept == 0
        @test isempty(r1.traces)

        r2 = @test_logs (:warn, r"^Nonlinear solver failed at timestep n=3:") match_mode=:any integrate(
            GeometricIntegrator(with(base.ics_function, infbcs), method))
        @test r2.solution.retcode == ReturnCode.Unstable
        @test r2.solution.stats.naccept == 2
        @test length(r2.traces) == 2

        int = GeometricIntegrator(base, method)
        s = solver(int)
        @test s.method isa Newton
        @test s.method.linsolve isa LUFactorization
        @test s.method.globalization isa DogLeg
        @test s.options.f_abstol == 8 * eps(T)
        @test s.options.f_reltol == 0
        @test M.has_roundoff_bound(method)
        @test M.roundoff_bounded(int)
        newton = integrate(int)
        direct = integrate(GeometricIntegrator(base,
            SpaceTimeGalerkin(a, CoefficientRestriction(); linear_solver = true)))
        @test all(direct.stats.converged) && all(newton.stats.converged)
        @test all(1:5) do n
            un, ud = newton.solution.u[n], direct.solution.u[n]
            maximum(abs.(un .- ud)) ≤ 100 * eps(T) * maximum(abs, un)
        end
        @test newton.solution.u[5] != newton.solution.u[0]
        foreach(trace -> assert_no_upcast(trace, T), newton.traces)
    end

    @testset "concrete fields and the copy of the slab block, $T" for T in (Float64, Float32)
        for kind in (Dirichlet(), Periodic(), Free())
            a = elm(T; nfeatures = 6, features = :tanh, x_boundary = kind)
            for x in (a, a.raw)
                @test all(isconcretetype, fieldtypes(typeof(x)))
            end
        end
        transport = LinearTransport.problem(T = T, timespan = (zero(T), T(0.05)),
            timestep = T(0.025))
        a = SpatialELMAnsatz(xspan = transport.xspan, nfeatures = 6, features = :tanh,
            x_boundary = InflowOutflow())
        @test all(isconcretetype, fieldtypes(typeof(a)))
        block = M.ansatz_data(a, transport, T)
        @test block isa M.ansatz_data_type(a, transport, T)
        for x in (block, block.output, first(block.tabulations), block.sides)
            @test all(isconcretetype, fieldtypes(typeof(x)))
        end
        # the start time and the side table of the slab are carried over on copy
        other = M.ansatz_data(a, transport, T)
        block.start[1] = T(0.7)
        fill!(block.sides.left_u, T(1.25))
        fill!(block.sides.left_v, T(-0.5))
        fill!(block.sides.right_u, T(2.5))
        fill!(block.sides.right_v, T(-1.75))
        @test M.copy_ansatz_data!(other, block) === nothing
        @test other.start[1] === T(0.7)
        @test other.sides.left_u == block.sides.left_u
        @test other.sides.left_v == block.sides.left_v
        @test other.sides.right_u == block.sides.right_u
        @test other.sides.right_v == block.sides.right_v
        # the lift reads the side table only at its times; any other time is refused
        restriction = M.coupling_data(CoefficientRestriction(), a, transport, T)
        nx = length(block.output.points)
        fu, fv, fw = zeros(T, 1, nx, 2), zeros(T, 1, nx, 2), zeros(T, 1, nx, 2)
        @test M.transform_field!(fu, fv, fw, restriction, block, (one(T),),
            block.output.points, T(0.025), transport) === nothing
        inflow_u = block.inflow_left ? block.sides.left_u : block.sides.right_u
        @test fu[1, :, 1] == fill(inflow_u[end, 1], nx)
        @test_throws r"^ArgumentError: SpatialELMAnsatz lifts its field only at the slab times" M.transform_field!(
            fu, fv, fw, restriction, block, (T(0.3),), block.output.points, T(0.025),
            transport)
    end

    @testset "pre-tabulated BCs and zero-allocation residual!, $T" for T in (Float64, Float32)
        allocations(f::F, a...) where {F} = (f(a...); @allocated f(a...))
        xa, xb = zero(T), one(T)
        h = T(0.05)
        # Non-zero time-dependent boundary values that change markedly across steps
        ga(t) = T(0.4) + T(2.5) * t + T(1.5) * t^2
        ga_t(t) = T(2.5) + T(3) * t
        gb(t) = T(-0.2) + T(1.8) * t - T(0.7) * t^2
        gb_t(t) = T(1.8) - T(1.4) * t
        u_ex(t, x) = (one(T) - x) * ga(t) + x * gb(t)
        v_ex(t, x) = (one(T) - x) * ga_t(t) + x * gb_t(t)
        w_ex(t, x) = gb(t) - ga(t)
        bc_calls = Ref(0)
        td_ics(x, p) = (
            u = reshape(T[u_ex(zero(T), xi) for xi in x], :, 1),
            v = reshape(T[v_ex(zero(T), xi) for xi in x], :, 1),
            w = reshape(T[w_ex(zero(T), xi) for xi in x], :, 1))
        td_bcs(t, p) = begin
            bc_calls[] += 1
            (left = (u = T[ga(t)], v = T[ga_t(t)], w = T[w_ex(t, xa)]),
                right = (u = T[gb(t)], v = T[gb_t(t)], w = T[w_ex(t, xb)]))
        end
        td_prob = LagrangianPDEProblem(Wave.density(; params = (c = T(0.5),));
            D = 1, ics_function = td_ics, bcs_function = td_bcs,
            timespan = (zero(T), T(0.15)), timestep = h, xspan = (xa, xb), xstep = T(0.1),
            params = (c = T(0.5),))

        for scheme in (:midpoint, :gauss2)
            a = elm(T; nfeatures = 10, features = :tanh, time_scheme = scheme)
            int = GeometricIntegrator(td_prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
            c = cache(int)
            sol = GeometricSolution(td_prob)
            ss = solutionstep(int, sol[0])
            reset!(ss, timesteps(sol)[1])
            M.slab_bottom!(c, c.coupling, td_prob, a, current(ss))
            x = copy(nlsolution(c))
            b = similar(x)
            bc_calls[] = 0
            residual!(b, x, nothing, parameters(td_prob), int)
            @test bc_calls[] == 0
            M.trace!(c, td_prob)
            @test bc_calls[] == 0
            if Base.JLOptions().check_bounds != 1
                # skipped where a run forces --check-bounds=yes
                @test allocations(collect, x) > 0
                @test allocations(residual!, b, x, nothing, parameters(td_prob), int) == 0
            end
            # Multi-step integration: step 2 and step 3 must match the time-dependent BCs at both ends
            res = integrate(td_prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
            @test all(res.stats.converged)
            @test length(res.traces) == 3
            # The Dirichlet envelope 4s(1 − s) vanishes exactly at s = 0 and s = 1, and the lift
            # (1 − s) g_a + s g_b is exact there, so the end value is g at t₀ + h exactly. It
            # differs from g(n h) only by the rounding of g at the two times (≤ 3 eps each on
            # terms ≤ max(1, |g|)) and by |g′| · |t₀ + h − n h| ≤ 4 · 2 eps · 0.15: ≤ 8 eps.
            # Step-0 tables give g(h) at every step, which misses by more than the bound.
            for n in 1:3
                tn = n * h
                @test abs(res.solution.u[n][1] - ga(tn)) ≤
                      8 * eps(T) * max(one(T), abs(ga(tn)))
                @test abs(res.solution.u[n][end] - gb(tn)) ≤
                      8 * eps(T) * max(one(T), abs(gb(tn)))
                n > 1 && @test abs(ga(h) - ga(tn)) > 8 * eps(T) * max(one(T), abs(ga(tn)))
            end
        end

        # InflowOutflow: zero allocations, zero BC calls in residual!, and multi-step inflow refresh
        io_calls = Ref(0)
        gin(t) = T(0.5) + T(3) * t
        gin_t(t) = T(3)
        c_spd = T(0.4)
        io_ics(x, p) = (
            u = hcat(T[gin(-xi / c_spd) for xi in x], zeros(T, length(x))),
            v = hcat(T[gin_t(-xi / c_spd) for xi in x], zeros(T, length(x))),
            w = hcat(T[-gin_t(-xi / c_spd) / c_spd for xi in x], zeros(T, length(x))))
        io_bcs(t, p) = begin
            io_calls[] += 1
            (
                left = (u = T[gin(t), zero(T)], v = T[gin_t(t), zero(T)],
                    w = T[-gin_t(t) / c_spd, zero(T)]),
                right = (u = T[gin(t - one(T) / c_spd), zero(T)],
                    v = T[gin_t(t - one(T) / c_spd), zero(T)],
                    w = T[-gin_t(t - one(T) / c_spd) / c_spd, zero(T)]))
        end
        io_prob = LagrangianPDEProblem(LinearTransport.density(; params = (c = c_spd,));
            D = 2, ics_function = io_ics, bcs_function = io_bcs,
            timespan = (zero(T), T(0.15)), timestep = h, xspan = (xa, xb), xstep = T(0.1),
            params = (c = c_spd,))
        a_io = SpatialELMAnsatz(xspan = (xa, xb), nfeatures = 8, features = :tanh,
            x_boundary = InflowOutflow())
        int_io = GeometricIntegrator(io_prob, SpaceTimeGalerkin(a_io, CoefficientRestriction()))
        c_io = cache(int_io)
        sol_io = GeometricSolution(io_prob)
        ss_io = solutionstep(int_io, sol_io[0])
        reset!(ss_io, timesteps(sol_io)[1])
        M.slab_bottom!(c_io, c_io.coupling, io_prob, a_io, current(ss_io))
        x_io = copy(nlsolution(c_io))
        b_io = similar(x_io)
        io_calls[] = 0
        residual!(b_io, x_io, nothing, parameters(io_prob), int_io)
        @test io_calls[] == 0
        if Base.JLOptions().check_bounds != 1
            # skipped where a run forces --check-bounds=yes
            @test allocations(
                residual!, b_io, x_io, nothing, parameters(io_prob), int_io) == 0
        end
        res_io = integrate(io_prob, SpaceTimeGalerkin(a_io, CoefficientRestriction()))
        @test length(res_io.traces) == 3
        # The inflow basis vanishes exactly at the inflow end and the lift there is the side
        # value, so the end value is gin(t₀ + h) exactly: two roundings of gin at each of the two
        # times and |gin′| · |t₀ + h − n h| ≤ 3 · 2 eps · 0.15, ≤ 8 eps. Step-0 tables give
        # gin(h) at every step, which misses by more than the bound.
        for n in 1:3
            tn = n * h
            @test abs(res_io.solution.u[n][1] - gin(tn)) ≤
                  8 * eps(T) * max(one(T), abs(gin(tn)))
            n > 1 && @test abs(gin(h) - gin(tn)) > 8 * eps(T) * max(one(T), abs(gin(tn)))
        end
        # Negative-speed InflowOutflow exercises side-2 trace evaluation (a.Φ2, a.Φx2) on component 1
        neg_prob = LinearTransport.problem(
            T = T, params = (c = -T(0.5),), timespan = (zero(T), T(0.1)), timestep = h)
        a_neg = SpatialELMAnsatz(
            xspan = neg_prob.xspan, nfeatures = 8, features = :tanh,
            x_boundary = InflowOutflow())
        int_neg = GeometricIntegrator(
            neg_prob, SpaceTimeGalerkin(a_neg, CoefficientRestriction()))
        c_neg = cache(int_neg)
        te_neg = M.trace_evaluation(c_neg.ansatz)
        @test te_neg.value[1] === a_neg.Φ2 && te_neg.value[2] === a_neg.Φ
        @test te_neg.slope[1] === a_neg.Φx2 && te_neg.slope[2] === a_neg.Φx
        res_neg = integrate(int_neg)
        @test all(res_neg.stats.converged)
        nn_neg = length(a_neg.nodes)
        tr_neg = res_neg.traces[end]
        @test eltype(tr_neg.u) === T && eltype(tr_neg.w) === T
        e_ref = M._elm_evaluation(a_neg, a_neg.nodes, [2, 1])
        u_ref = zeros(T, nn_neg, 2)
        v_ref = zeros(T, nn_neg, 2)
        w_ref = zeros(T, nn_neg, 2)
        M.top_field!(u_ref, v_ref, w_ref, c_neg, e_ref, neg_prob)
        @test isapprox(tr_neg.u[1:nn_neg], u_ref[:, 1]; rtol = 8 * eps(T))
        @test isapprox(tr_neg.w[1:nn_neg], w_ref[:, 1]; rtol = 8 * eps(T))
        u_ex_neg = neg_prob.solutions.u(T(0.1), a_neg.nodes, neg_prob.params)[1:nn_neg]
        @test maximum(abs, tr_neg.u[1:nn_neg] .- u_ex_neg) < T(1e-3)
    end

    @testset "sum-factorized BLAS and generic SpatialELMSlab kernels" begin
        allocations(f::F, a...) where {F} = (f(a...); @allocated f(a...))
        for T in (Float64, Float32)
            h = T(0.37)
            cases = (
                ("Dirichlet midpoint",
                    Wave.problem(T = T, timespan = (zero(T), 2 * h), timestep = h,
                        xstep = T(0.1)),
                    SpatialELMAnsatz(xspan = (zero(T), one(T)), nfeatures = 8,
                        features = :tanh, x_boundary = Dirichlet(), time_scheme = :midpoint)),
                ("Free gauss2",
                    Wave.problem(T = T, timespan = (zero(T), 2 * h), timestep = h,
                        xstep = T(0.1)),
                    SpatialELMAnsatz(xspan = (zero(T), one(T)), nfeatures = 8,
                        features = :tanh, x_boundary = Free(), time_scheme = :gauss2)),
                ("Periodic newmark_beta16",
                    PeriodicVectorWave.problem(T = T, timespan = (zero(T), 2 * h),
                        timestep = h, xstep = T(2π) / 12),
                    SpatialELMAnsatz(xspan = (zero(T), T(2π)), nfeatures = 8,
                        features = :fourier, x_boundary = Periodic(),
                        time_scheme = :newmark_beta16)),
                ("InflowOutflow c>0",
                    LinearTransport.problem(T = T, params = (c = T(0.5),),
                        timespan = (zero(T), 2 * h), timestep = h),
                    SpatialELMAnsatz(xspan = (-T(0.5), zero(T)), nfeatures = 8,
                        features = :tanh, x_boundary = InflowOutflow(), time_scheme = :gauss2)),
                ("InflowOutflow c<0",
                    LinearTransport.problem(T = T, params = (c = -T(0.5),),
                        timespan = (zero(T), 2 * h), timestep = h),
                    SpatialELMAnsatz(xspan = (-T(0.5), zero(T)), nfeatures = 8,
                        features = :tanh, x_boundary = InflowOutflow(), time_scheme = :gauss2)))
            for (label, prob, a) in cases
                int = GeometricIntegrator(
                    prob, SpaceTimeGalerkin(a, CoefficientRestriction()))
                c = cache(int)
                s = c.ansatz
                D = components(prob)
                t0 = s.tabulations[1].time
                x0 = s.tabulations[1].space
                qt, qx = M.nquadrature(t0), M.nquadrature(x0)
                nt, r = t0.nbasis, x0.nbasis
                nf = M.free_rows(CoefficientRestriction(), a)

                @test s.sf_val isa Matrix{T} && size(s.sf_val) == (qt, r)
                @test s.sf_slp isa Matrix{T} && size(s.sf_slp) == (qt, r)
                @test s.wf_buf isa Matrix{T} && size(s.wf_buf) == (qt, qx)

                rng = Xoshiro(901 + D)
                x_vec = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(c))]
                bot = T[2 * rand(rng) - 1 for _ in 1:r, _ in 1:D]
                fill!(s.sf_val, T(NaN))
                fill!(s.sf_slp, T(Inf))
                fill!(s.wf_buf, -T(Inf))
                u_got = fill(T(NaN), qt, qx, D)
                v_got = fill(T(Inf), qt, qx, D)
                w_got = fill(-T(Inf), qt, qx, D)
                M.slab_field!(u_got, v_got, w_got, s, x_vec, bot, nf, h)
                @test eltype(u_got) === T && eltype(v_got) === T && eltype(w_got) === T

                # Independent direct 4-nested reference reading s.tabulations[d]
                u_ref = zeros(T, qt, qx, D)
                v_ref = zeros(T, qt, qx, D)
                w_ref = zeros(T, qt, qx, D)
                for d in 1:D
                    td, xd = s.tabulations[d].time, s.tabulations[d].space
                    for q in 1:qt, i in 1:qx

                        val, vel, grad = zero(T), zero(T), zero(T)
                        for k in 1:nt, j in 1:r

                            cv = s.coeffs[k, j, d]
                            val += cv * td.value[q, k] * xd.value[i, j]
                            vel += cv * td.slope[q, k] * xd.value[i, j]
                            grad += cv * td.value[q, k] * xd.slope[i, j]
                        end
                        u_ref[q, i, d] = val
                        v_ref[q, i, d] = vel / h
                        w_ref[q, i, d] = grad
                    end
                end
                # BLAS gemm sums r products in a different order from the scalar loop
                tol = 32 * eps(T)
                @test maximum(abs, u_got .- u_ref) ≤ tol * max(one(T), maximum(abs, u_ref))
                @test maximum(abs, v_got .- v_ref) ≤ tol * max(one(T), maximum(abs, v_ref))
                @test maximum(abs, w_got .- w_ref) ≤ tol * max(one(T), maximum(abs, w_ref))

                # Direct 4-nested reference for slab_weak_form! (with nonzero dw so Φx is exercised)
                du = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                dv = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                dw = T[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
                fill!(s.residual, T(NaN))
                M.slab_weak_form!(s, du, dv, dw, h)
                res_ref = zeros(T, nt, r, D)
                res_no_dw = zeros(T, nt, r, D)
                for d in 1:D
                    td, xd = s.tabulations[d].time, s.tabulations[d].space
                    for q in 1:qt, i in 1:qx

                        ω = td.weight[q] * xd.weight[i]
                        zu = h * ω * du[q, i, d]
                        zv = ω * dv[q, i, d]
                        zw = h * ω * dw[q, i, d]
                        for k in 1:nt, j in 1:r

                            res_ref[k, j, d] += zu * td.value[q, k] * xd.value[i, j] +
                                                zv * td.slope[q, k] * xd.value[i, j] +
                                                zw * td.value[q, k] * xd.slope[i, j]
                            res_no_dw[k, j, d] += zu * td.value[q, k] * xd.value[i, j] +
                                                  zv * td.slope[q, k] * xd.value[i, j]
                        end
                    end
                end
                @test maximum(abs, res_ref .- res_no_dw) > T(1e-2)
                @test maximum(abs, s.residual .- res_ref) ≤
                      tol * max(one(T), maximum(abs, res_ref))

                # Warm residual! allocates 0 B, infers, and has 0 JET reports
                sol = GeometricSolution(prob)
                ss = solutionstep(int, sol[0])
                reset!(ss, timesteps(sol)[1])
                M.slab_bottom!(c, c.coupling, prob, a, current(ss))
                b_tmp = similar(x_vec)
                @test (@inferred residual!(
                    b_tmp, x_vec, nothing, parameters(prob), int)) ===
                      nothing
                if Base.JLOptions().check_bounds != 1
                    # skipped where a run forces --check-bounds=yes
                    @test allocations(collect, x_vec) > 0
                    @test allocations(
                        residual!, b_tmp, x_vec, nothing, parameters(prob), int) == 0
                end
                if JET.JET_AVAILABLE && label == "Dirichlet midpoint"
                    args = (b_tmp, x_vec, nothing, parameters(prob), int)
                    @test isempty(JET.get_reports(JET.report_opt(residual!, typeof.(args);
                        target_modules = (MultisymplecticIntegrators,))))
                elseif JET.JET_AVAILABLE && label == "InflowOutflow c<0"
                    @test isempty(JET.get_reports(JET.report_opt(M.slab_field!,
                        typeof.((u_got, v_got, w_got, s, x_vec, bot, nf, h));
                        target_modules = (MultisymplecticIntegrators,))))
                    @test isempty(JET.get_reports(JET.report_opt(M.slab_weak_form!,
                        typeof.((s, du, dv, dw, h));
                        target_modules = (MultisymplecticIntegrators,))))
                end

                # ForwardDiff.jacobian and RunningError{T} exercise the generic non-BLAS path
                if label in ("Dirichlet midpoint", "InflowOutflow c<0")
                    J_ad = ForwardDiff.jacobian(
                        z -> begin
                            out = similar(z)
                            residual!(out, z, nothing, parameters(prob), int)
                            out
                        end, x_vec)
                    δ = cbrt(eps(T))
                    J_fd = zeros(T, length(x_vec), length(x_vec))
                    fp, fm, zt = similar(x_vec), similar(x_vec), copy(x_vec)
                    for k in eachindex(x_vec)
                        zt[k] = x_vec[k] + δ
                        residual!(fp, zt, nothing, parameters(prob), int)
                        zt[k] = x_vec[k] - δ
                        residual!(fm, zt, nothing, parameters(prob), int)
                        J_fd[:, k] .= (fp .- fm) ./ (2 * δ)
                        zt[k] = x_vec[k]
                    end
                    @test maximum(abs, J_ad .- J_fd) ≤
                          10 * (δ^2 + eps(T) / δ) * max(one(T), maximum(abs, J_ad))

                    # Zero primal Dual preserves nonzero derivatives on the generic path
                    z_zero_d = fill(
                        ForwardDiff.Dual{Nothing}(zero(T), one(T)), length(x_vec))
                    b_zero_d = similar(z_zero_d)
                    residual!(b_zero_d, z_zero_d, nothing, parameters(prob), int)
                    @test any(e -> !iszero(ForwardDiff.partials(e, 1)), b_zero_d)

                    # RunningError{T} generic path matches primal residual and carries positive bounds
                    RE = M.RunningError{T}
                    z_re = RE.(x_vec)
                    b_re = similar(z_re)
                    residual!(b_re, z_re, nothing, parameters(prob), int)
                    @test maximum(abs, getfield.(b_re, :value) .- b_tmp) ≤
                          tol * max(one(T), maximum(abs, b_tmp))
                    @test any(e -> e.bound > zero(T), b_re)

                    # Extreme scales 3e±8 and NaN/±Inf propagation
                    for sc in (T(3e8), T(3e-8))
                        b_sc = similar(x_vec)
                        residual!(b_sc, sc .* x_vec, nothing, parameters(prob), int)
                        @test eltype(b_sc) === T && all(isfinite, b_sc)
                    end
                    for bad in (T(NaN), T(Inf), -T(Inf))
                        x_bad = copy(x_vec)
                        x_bad[1] = bad
                        b_bad = similar(x_vec)
                        residual!(b_bad, x_bad, nothing, parameters(prob), int)
                        @test any(!isfinite, b_bad)
                    end
                end
            end
        end

        # Generic non-BLAS path at ST = BigFloat (including negative-speed InflowOutflow)
        for (prob_f, a_f) in (
            (
            Wave.problem(T = Float64, timespan = (0.0, 0.74), timestep = 0.37,
                xstep = 0.1),
            SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 8, features = :tanh,
                x_boundary = Dirichlet(), time_scheme = :gauss2)),
            (
            LinearTransport.problem(T = Float64, params = (c = -0.5,),
                timespan = (0.0, 0.74), timestep = 0.37),
            SpatialELMAnsatz(xspan = (-0.5, 0.0), nfeatures = 8, features = :tanh,
                x_boundary = InflowOutflow(), time_scheme = :gauss2)))
            s_bf = M.ansatz_data(a_f, prob_f, BigFloat)
            @test s_bf.sf_val isa Matrix{BigFloat} && s_bf.sf_slp isa Matrix{BigFloat}
            @test s_bf.wf_buf isa Matrix{BigFloat}
            D = components(prob_f)
            t0, x0 = s_bf.tabulations[1].time, s_bf.tabulations[1].space
            qt, qx = M.nquadrature(t0), M.nquadrature(x0)
            nt, r = t0.nbasis, x0.nbasis
            nf = M.free_rows(CoefficientRestriction(), a_f)
            rng = Xoshiro(927 + D)
            x_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:(nf * r * D)]
            bot_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:r, _ in 1:D]
            h_bf = big"0.37"
            u_bf = zeros(BigFloat, qt, qx, D)
            v_bf = zeros(BigFloat, qt, qx, D)
            w_bf = zeros(BigFloat, qt, qx, D)
            M.slab_field!(u_bf, v_bf, w_bf, s_bf, x_bf, bot_bf, nf, h_bf)
            u_ref_bf = zeros(BigFloat, qt, qx, D)
            v_ref_bf = zeros(BigFloat, qt, qx, D)
            w_ref_bf = zeros(BigFloat, qt, qx, D)
            for d in 1:D
                td, xd = s_bf.tabulations[d].time, s_bf.tabulations[d].space
                for q in 1:qt, i in 1:qx

                    val, vel, grad = zero(BigFloat), zero(BigFloat), zero(BigFloat)
                    for k in 1:nt, j in 1:r

                        cv = s_bf.coeffs[k, j, d]
                        val += cv * BigFloat(td.value[q, k]) * BigFloat(xd.value[i, j])
                        vel += cv * BigFloat(td.slope[q, k]) * BigFloat(xd.value[i, j])
                        grad += cv * BigFloat(td.value[q, k]) * BigFloat(xd.slope[i, j])
                    end
                    u_ref_bf[q, i, d] = val
                    v_ref_bf[q, i, d] = vel / h_bf
                    w_ref_bf[q, i, d] = grad
                end
            end
            @test maximum(abs, u_bf .- u_ref_bf) ≤
                  32 * eps(BigFloat) * max(one(BigFloat), maximum(abs, u_ref_bf))
            @test maximum(abs, v_bf .- v_ref_bf) ≤
                  32 * eps(BigFloat) * max(one(BigFloat), maximum(abs, v_ref_bf))
            @test maximum(abs, w_bf .- w_ref_bf) ≤
                  32 * eps(BigFloat) * max(one(BigFloat), maximum(abs, w_ref_bf))
            du_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
            dv_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
            dw_bf = BigFloat[2 * rand(rng) - 1 for _ in 1:qt, _ in 1:qx, _ in 1:D]
            M.slab_weak_form!(s_bf, du_bf, dv_bf, dw_bf, h_bf)

            res_bf = zeros(BigFloat, nt, r, D)
            for d in 1:D
                td, xd = s_bf.tabulations[d].time, s_bf.tabulations[d].space
                for q in 1:qt, i in 1:qx

                    ω = BigFloat(td.weight[q]) * BigFloat(xd.weight[i])
                    zu = h_bf * ω * du_bf[q, i, d]
                    zv = ω * dv_bf[q, i, d]
                    zw = h_bf * ω * dw_bf[q, i, d]
                    for k in 1:nt, j in 1:r

                        res_bf[k, j, d] += zu * BigFloat(td.value[q, k]) *
                                           BigFloat(xd.value[i, j]) +
                                           zv * BigFloat(td.slope[q, k]) *
                                           BigFloat(xd.value[i, j]) +
                                           zw * BigFloat(td.value[q, k]) *
                                           BigFloat(xd.slope[i, j])
                    end
                end
            end
            @test eltype(u_bf) === BigFloat && eltype(s_bf.residual) === BigFloat
            @test maximum(abs, s_bf.residual .- res_bf) ≤
                  32 * eps(BigFloat) * max(one(BigFloat), maximum(abs, res_bf))
        end
    end
end
