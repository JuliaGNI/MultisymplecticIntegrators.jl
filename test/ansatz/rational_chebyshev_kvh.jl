using ForwardDiff
using JET
using LinearAlgebra: norm, opnorm
using MultisymplecticIntegrators
using Test

const M = MultisymplecticIntegrators

include("../helpers/allocations.jl")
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

struct ZeroBasedKvHVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.axes(v::ZeroBasedKvHVec) = (0:(length(v.data) - 1),)
Base.size(v::ZeroBasedKvHVec) = (length(v.data),)
Base.getindex(v::ZeroBasedKvHVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedKvHVec, x, i::Int) = (v.data[i + 1] = x)

struct ZeroBasedKvHMat{T} <: AbstractMatrix{T}
    data::Matrix{T}
end
Base.axes(m::ZeroBasedKvHMat) = (0:(size(m.data, 1) - 1), 0:(size(m.data, 2) - 1))
Base.size(m::ZeroBasedKvHMat) = size(m.data)
Base.getindex(m::ZeroBasedKvHMat, i::Int, j::Int) = m.data[i + 1, j + 1]
Base.setindex!(m::ZeroBasedKvHMat, x, i::Int, j::Int) = (m.data[i + 1, j + 1] = x)

@testset "RationalChebyshevKvHAnsatz" begin
    @testset "Free streaming of the Landau start, T = $T" for T in (Float64, Float32)
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 8, Nv = 40, Lv = T(2.5), Vc = Inf)
        basis = M.kvh_basis(problem, ansatz)
        # The derivatives are the skew parts of their spectral matrices.
        @test basis.Dx == -transpose(basis.Dx)
        @test basis.Dv == -transpose(basis.Dv)
        z0 = M.kvh_initial_state(basis, problem)
        # The truncation error of the velocity quadrature, estimated in Float64 by the same
        # mode at `2Nv`, which is far more accurate, and the rounding of the `Nx`-term DFT and
        # the `Nv`-term sum, relative to the mean density 1, with the stop `64 eps(T)` of the
        # start integral.
        function rho2(Nv, t)
            p = landau(Float64)
            b = M.kvh_basis(p, RationalChebyshevKvHAnsatz(; Nx = 8, Nv, Lv = 2.5, Vc = Inf))
            return real(M.kvh_density_modes(b, M.kvh_initial_state(b, p), t)[2])
        end
        for t in (0, 1, 2, 4, 6)
            rho = M.kvh_density_modes(basis, z0, T(t))
            @test eltype(rho) === Complex{T}
            @test rho[1] == 0
            truncation = abs(rho2(40, t) - rho2(80, t))
            @test abs(real(rho[2]) - 0.05 / 2 * exp(-0.5^2 * t^2 / 2)) <
                  2 * truncation + (8 + 40 + 64) * eps(T)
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
        # The stop `64 eps(T)` of the start integral (the `s²` check below), the cancellation of
        # `1 - y²` with `y` rounded by up to `eps(T)`, `2 y²/s² eps(T)` relative to `s²`, and
        # `8 eps(T)` for the rounding of `s`, `χ²` and the quotient.
        tol = (64 + 2 * maximum(Float64.(basis.ys) .^ 2 ./ Float64.(basis.s) .^ 2) + 8) *
              eps(T)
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
        # The adaptive integral of this smooth `f0` stops at an error estimate of 64 eps(T) of
        # its value. The weight `s² = sin² θ` has none of the cancellation of `1 - y²` near
        # `y = ±1`, which costs the Float32 start about 300 eps(Float32) in `errs`.
        @test maximum(errs_s) < 64 * eps(T)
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
        # exact for the polynomials of degree 17 and below, so the bound is the rounding: of
        # the weights, `eps(T)/2` of `∑ w = 1`; of the nodes and their power, at most
        # `(⌈log₂ k⌉ + 2) eps(T)` relative; and of the 18-term pairwise sum, `6 eps(T)`, each
        # relative to `∫₀¹ uᵏ du = 1/(k + 1)`: at most `6.5 eps(T)` at `k = 0`, less above.
        @test maximum(abs(sum(weights .* nodes .^ k) - one(T) / (k + 1)) for k in 0:17) <
              8 * eps(T)
    end

    # The largest relative error of `s²χ²` against `exact(x, v) = v⁻² ∫₀^v s f0(x, s) ds` over the
    # nodes of `Nx`, `Nv` and `Lv`, and the number of nodes where `χ = 0`. A reference value below
    # `floatmin(T)/eps(T)`, where the start has no relative accuracy, is not compared.
    function start_error(f0, exact; Nv, Nx = 8, Lv = 3.6, T = Float64)
        problem = with_f0(landau(T), f0)
        basis = M.kvh_basis(problem, RationalChebyshevKvHAnsatz(; Nx, Nv, Lv = T(Lv)))
        z0 = M.kvh_initial_state(basis, problem)
        assert_no_upcast(z0, T)
        errs = map(Iterators.product(1:Nx, 1:Nv)) do (i, j)
            e = exact(Float64(basis.xs[i]), Float64(basis.vs[j]))
            e < floatmin(T) / eps(T) && return 0.0
            return abs(Float64(basis.s[j])^2 * Float64(z0[i + Nx * (j - 1)])^2 - e) / e
        end
        return maximum(errs), count(iszero, view(z0, 1:(Nx * Nv)))
    end
    # The bound of `start_error`: the adaptive integral accepts its value at error estimates of
    # up to `1024 eps(T)` of it, and the start and the Float64 reference each carry the noise of
    # `f0` under a rounding of `s` by `eps(T)`, `ν eps(T)` with `ν` the largest `|s ∂ₛ ln f0|`
    # where `f0` counts: `s²/w²` up to `s = 8w` for a Maxwellian of width `w`, so `ν = 64`, about
    # `v0/σ` for a beam at `v0` of width `σ`, and `0` for a waterbag.
    start_tol(T, ν) = (1024 + 2ν) * eps(T)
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
    @testset "The start for a non-negative f0: $label, Nx = $Nx, Nv = $Nv" for (
        label, f0, exact, Nx, Nv, ν) in (
        ("cold Maxwellian", cold, cold_exact, 8, 41, 64),
        ("Landau", maxwell, maxwell_exact, 3, 2000, 64),
        ("waterbag", waterbag, waterbag_exact, 8, 40, 0),
        ("waterbag", waterbag, waterbag_exact, 8, 400, 0))
        err, nzero = start_error(f0, exact; Nx, Nv)
        @test nzero == 0
        @test err < start_tol(Float64, ν)
    end

    # A beam pair `(g(v - v0) + g(v + v0))/2`, `g` the normal density of width `σ`, and the
    # reference `v⁻² ∫₀^v s f0(s) ds` by an 8-point Gauss–Legendre rule on panels over which the
    # logarithm of the integrand changes by at most about 1/4, in Float64: width `σ/4` at the beam,
    # and `σ²/(4(v0 - |v|))` below it, where the integral is the steep tail of the beam.
    gauss(s, v0, σ) = exp(-(s - v0)^2 / (2σ^2)) / (σ * sqrt(2 * oftype(s, π)))
    function beams(v0, σ)
        return function (x, v, p)
            T = typeof(v)
            return (gauss(v, T(v0), T(σ)) + gauss(v, -T(v0), T(σ))) / 2
        end
    end
    function beams_exact(v0, σ)
        nodes, weights = M.gauss_legendre(8, Float64)
        return function (x, v)
            a = abs(v)
            a == 0 && return gauss(0.0, v0, σ) / 2
            n = ceil(Int, 4a * max(σ, v0 - a) / σ^2)
            h = a / n
            total = sum(1:n) do p
                sum(weights[k] * (h * (p - 1 + nodes[k])) *
                    (gauss(h * (p - 1 + nodes[k]), v0, σ) +
                     gauss(h * (p - 1 + nodes[k]), -v0, σ)) / 2 for k in 1:8)
            end
            return h * total / a^2
        end
    end
    # The noise of `f0` near a beam, about its exponent times `eps(T)`, lies above the stop
    # `64 eps(T)` of the adaptive integral, which then stops at its plateau. Two cases are beams of
    # the finest node width `σ = Lv π/Nv`: at `v0 = 50`, inside the widest panel `u ∈ [1/2, 1]` of
    # the graded breaks at the largest node `v ≈ 94` of `Nv = 41`; and at `v0 = 52.8`, about 4
    # above the node `v ≈ 48.8` of `Nv = 64`, where the integral of 335 first panels plateaus at
    # about 720 panels in Float64, below its cap of 2340.
    @testset "The start of a cold beam pair: v0 = $v0, σ = $σ, Nv = $Nv, T = $T" for (
            v0, σ, Nv) in (
            (3.0, 0.02, 40), (5.0, 0.02, 40), (3.0, 0.03, 64), (3.0, 0.02, 64),
            (50.0, 3.6π / 41, 41), (52.8, 3.6π / 64, 64)),
        T in (Float64, Float32)

        err, _ = start_error(beams(v0, σ), beams_exact(v0, σ); Nx = 3, Nv, T)
        @test err < start_tol(T, v0 / σ)
    end
    # A Maxwellian with a beam pair of the finest node width `σ = Lv π/Nv` at `v0 = 133.6`, where
    # at the largest node `v ≈ 146.6` of `Nv = 64` the beam falls between the nodes of the graded
    # panel `u ∈ [1/2, 1]` and its halves: only the panels of width `σ` in `s` sample it.
    @testset "The start of a beam pair on a Maxwellian, T = $T" for T in (Float64, Float32)
        v0, σ = 133.6, 3.6π / 64
        beam, beam_exact = beams(v0, σ), beams_exact(v0, σ)
        f0(x, v, p) = exp(-v^2 / 2) / sqrt(2 * oftype(v, π)) + beam(x, v, p) / 10
        exact(x, v) = -expm1(-v^2 / 2) / (sqrt(2π) * v^2) + beam_exact(x, v) / 10
        err, _ = start_error(f0, exact; Nx = 3, Nv = 64, T)
        @test err < start_tol(T, v0 / σ)
    end

    # The ends of the domain of the start: tiny and huge values of `f0`, a peak at `v = 0` far
    # narrower than every node, a value of `f0` near `floatmin(T)`, and a node at `v = 0`.
    @testset "The start at the ends of its domain, T = $T" for T in (Float64, Float32)
        # Every `f0` here is a Maxwellian of some width.
        tol = start_tol(T, 64)
        for c in (3.0e-8, 3.0e8)
            scaled(x, v, p) = oftype(v, c) * exp(-v^2 / 2)
            scaled_exact(x, v) = v == 0 ? c / 2 : c * -expm1(-v^2 / 2) / v^2
            @test start_error(scaled, scaled_exact; Nx = 3, Nv = 41, T)[1] < tol
        end
        σ = 1.0e-6
        narrow(x, v, p) = exp(-v^2 / (2 * oftype(v, σ)^2))
        narrow_exact(x, v) = v == 0 ? 0.5 : σ^2 * -expm1(-v^2 / (2σ^2)) / v^2
        @test start_error(narrow, narrow_exact; Nx = 3, Nv = 41, T)[1] < tol
        tiny = 3 * floatmin(T)
        tinybag(x, v, p) = abs(v) < 1 ? tiny : zero(tiny)
        problem = with_f0(landau(T), tinybag)
        basis = M.kvh_basis(problem, RationalChebyshevKvHAnsatz(; Nx = 3, Nv = 40, Lv = T(3.6)))
        @test all(isfinite, M.kvh_initial_state(basis, problem))
        landau_exact(x, v) = (1 + 0.05 * cos(0.5x)) / sqrt(2π) *
                             (v == 0 ? 0.5 : -expm1(-v^2 / 2) / v^2)
        for Nv in (2, 3)
            @test start_error(
                landau(T).initial_distribution, landau_exact; Nx = 3, Nv, T)[1] <
                  tol
        end
        short = landau(T; tend = 0.1)
        a = RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 6, Lv = T(2))
        @test_throws r"^ArgumentError: the start has zero norm" integrate(
            with_f0(short, (x, v, p) -> zero(v)), a)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative, got NaN at \(" integrate(
            with_f0(short, (x, v, p) -> T(NaN)), a)
        @test_throws r"^ArgumentError: initial_distribution must be finite and non-negative, got Inf at \(" integrate(
            with_f0(short, (x, v, p) -> T(Inf)), a)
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
        # Two roundings of one derivative: the longest chain of sums is the `Nx`-term DFT and
        # two `Nv`-term velocity sums, `(Nx + 2Nv) eps(T)` relative to the largest entry.
        tol = (6 + 2 * 8) * eps(T)
        @test maximum(abs, g .- gfd) < tol * maximum(abs, g)
        J = ForwardDiff.jacobian(z -> M.kvh_gradient!(similar(z), basis, z, t), z0)
        H = ForwardDiff.hessian(z -> M.kvh_hamiltonian(basis, z, t), z0)
        assert_no_upcast(J, T)
        assert_no_upcast(H, T)
        @test maximum(abs, J .- H) < tol * maximum(abs, H)
    end

    # A density term `β (-1)^i` on the `x` nodes is the Nyquist mode of an even `Nx`, which has no
    # partner at `-k` and no derivative, so it carries no field. The state with
    # `|χ|² = |χ_α|² + β (-1)^i |χ_u|²`, `χ_α` the start of the Landau preset at `α` and `χ_u` that
    # at `α = 0`, has the energy of `χ_α`: the density is linear in `|χ|²`. The two energies differ
    # by the rounding of `|χ|²` alone, about `eps(T)` per entry relative to the mean density
    # `(1 + β)`, which the mode `α/2` of the energy amplifies by `2(1 + β)/(α/2)`.
    @testset "The Nyquist mode of an even Nx carries no field, T = $T, Nx = $Nx" for T in (
            Float64, Float32),
        Nx in (4, 6)

        α, β = T(0.25), T(0.25)
        preset(α) = NonlinearVlasovPoisson.landau_damping(;
            T, alpha = α, k = T(0.5), timespan = (zero(T), T(1)), timestep = T(0.05))
        ansatz = RationalChebyshevKvHAnsatz(; Nx, Nv = 16, Lv = T(2.5), Vc = T(7))
        basis = M.kvh_basis(preset(α), ansatz)
        zα = M.kvh_initial_state(basis, preset(α))
        zu = M.kvh_initial_state(basis, preset(zero(T)))
        zβ = copy(zα)
        for k in 1:(Nx * 16)
            zβ[k] = sqrt(zα[k]^2 + β * (-1)^(mod1(k, Nx) - 1) * zu[k]^2)
        end
        t = T(0.7)
        @test M.kvh_density_modes(basis, zβ, t)[Nx ÷ 2 + 1] == 0
        Hα = M.kvh_hamiltonian(basis, zα, t)
        @test isapprox(M.kvh_hamiltonian(basis, zβ, t), Hα;
            rtol = 2 * (1 + β) / (α / 2) * eps(T))
    end
    # The norm drift of a run from the step's identity `Δ(w_tot ∑ z²) = 2 w_tot z_m ⋅ r`, with
    # `|z_m ⋅ r| ≤ √n ‖z_m‖ max|r|` and `w_tot ‖z_m‖² ≈ norm₀`, summed over the residuals of its
    # steps, and the rounding of the two pairwise norm sums of `n` terms.
    norm_budget(residuals, n, w_tot, norm0, T) = sum(2 * sqrt(n * w_tot / norm0) .*
                                                     residuals) +
                                                 2 * (ceil(Int, log2(n)) + 1) * eps(T)

    # The defect of the Float64 audit, recorded in the Pareto records below.
    symp_defect = Ref(NaN)
    @testset "Ten steps of the compact case, T = $T" for T in (Float64, Float32)
        problem = landau(T)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(problem, ansatz)
        z = M.kvh_initial_state(basis, problem)
        w_tot = basis.wx * basis.wchi
        norm0 = w_tot * sum(abs2, z)
        residuals = T[]
        for n in 1:10
            z, residual, converged = M.kvh_step(basis, z, (n - 1) * T(0.05))
            @test converged
            assert_no_upcast(z, T)
            assert_no_upcast(residual, T)
            # The solver's stop `f_abstol = 8 eps(T)`; its step test stops above it only on a
            # state above order one (the testset below), and `max|z| < 1` here.
            @test maximum(abs, z) < 1
            @test residual ≤ 8 * eps(T)
            push!(residuals, residual)
            @test abs(w_tot * sum(abs2, z) - norm0) / norm0 <
                  norm_budget(residuals, length(z), w_tot, norm0, T)
        end
        if T === Float64
            z0 = M.kvh_initial_state(basis, problem)
            Q0, P0 = halves(z0)
            audit = symplecticity_defect(Q0, P0) do q, p
                halves(M.kvh_step(basis, vcat(q, p), 0.0)[1])
            end
            # Each entry of the Jacobian carries the noise `1.5 ν/δ` of the difference stencil,
            # `ν = 8 eps(T)` the solver stop on `|z| < 1`, `δ = eps(T)^(1/5)` its step; the product
            # `DPhiᵀ J DPhi` sums `2n` such entries on each side. The truncation `O(δ⁴)` of the
            # stencil lies below. A step that is not symplectic, explicit Euler, gives `1.2e-3`.
            δ = eps(T)^(1 / 5)
            scale = max(opnorm(audit.DPhi, 1), opnorm(audit.DPhi, Inf))
            @test audit.defect < 2 * length(z0) * (1.5 * 8 * eps(T) / δ) * scale
            symp_defect[] = audit.defect
        end
    end

    # On a state above order one the step test ends the solve above the stop `8 eps(T)`, at the
    # floor of the residual, which scales with the state. The step converges where its residual
    # is at most `8 eps(T)` plus the round-off bound of its residual at the guess, and the solve
    # keeps the stop `8 eps(T)`. The Landau preset with `f₀` scaled by `s = 1000` and the time
    # step `0.05/√s`, so that the dynamics in units of `√s` do not change, has `max|z| ≈ 14`.
    @testset "A step above order one converges at its round-off bound, T = $T" for T in (
        Float64, Float32)
        s = 1000
        problem = landau(T)
        f0 = problem.initial_distribution
        scaled = LowVlasovProblem(; initial_distribution = (x, v, p) -> s * f0(x, v, p),
            params = problem.params, timespan = (zero(T), T(1)),
            timestep = T(0.05 / sqrt(s)), xspan = problem.xspan, vspan = problem.vspan)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(scaled, ansatz)
        z = M.kvh_initial_state(basis, scaled)
        @test maximum(abs, z) > 10
        z1, residual, converged, bound = M.kvh_step(basis, z, zero(T))
        assert_no_upcast(bound, T)
        @test z1 != z
        # the residual lies above the solver's stop, and the step converges at its bound
        @test residual > 8 * eps(T)
        @test converged
        @test residual ≤ 8 * eps(T) + bound
    end

    @testset "The frame time is the time since the start of the run, T = $T" for T in (
        Float64, Float32)
        problem0 = landau(T; tend = 0.25)
        problem1 = with_f0(problem0, problem0.initial_distribution;
            timespan = (T(1), T(1.25)))
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(problem1, ansatz)
        run0 = integrate(problem0, ansatz)
        run1 = integrate(problem1, ansatz)
        @test run1.times[1] == 1
        @test run1.times ≈ run0.times .+ 1 rtol=8 * eps(T)
        @test run1.state ≈ run0.state rtol=8 * eps(T)
        # The electric energy of the last state, from the formula at `t = times[end] - times[1]`:
        # the subtraction moves `t` by at most `eps(T) times[end]`, so each phase `kₘ vⱼ t` by
        # `max|k| max|v|` times that, and the energy by twice it, beside the rounding `8 eps(T)`
        # of its sums. At the absolute time `times[end]` the shear is one time unit too long.
        tol = 8 * eps(T) +
              2 * maximum(abs, basis.kx) * maximum(abs, basis.vs) * eps(T) * run1.times[end]
        elapsed = run1.times[end] - run1.times[1]
        @test isapprox(
            M.kvh_hamiltonian(basis, run1.state, elapsed), run1.electric_energy[end];
            rtol = tol)
        @test !isapprox(M.kvh_hamiltonian(basis, run1.state, run1.times[end]),
            run1.electric_energy[end]; rtol = tol)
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
        # The solver's stop `f_abstol = 8 eps(T)`, which holds on a state below order one.
        @test maximum(abs, result.state) < 1
        @test maximum(result.residual) ≤ 8 * eps(T)
        basis = M.kvh_basis(problem, ansatz)
        @test maximum(abs.(result.norm .- result.norm[1])) / result.norm[1] <
              norm_budget(
            result.residual, 2 * 8 * Nv, basis.wx * basis.wchi, result.norm[1], T)
        dE = energy_error(problem, ansatz, result)
        assert_no_upcast(dE, T)
        @test dE == M.relative_deviation(result.total_energy)
        # The step conserves the norm and no energy: the energy balance of the semi-discrete flow
        # in `x` and `v` has a defect, and `dE` follows it, not monotone in `Nv` or `Nx` (issue #211).
        # A record, not a bound: `maximum(dE)` is 9.03e-4 in Float64 and 8.97e-4 in Float32 at
        # `Nx = 8`, `Nv = 64`, `Lv = 3.6`, `Vc = 7`, `h = 0.05`, `t ≤ 6`.
        @test all(isfinite, dE)
        if Nv == 64
            # No estimate of the discretization error bounds these two, because the run does
            # not converge monotonically in `Nv` or `Nx` (issue #211). Measured at these settings:
            # 1.8e-3 to `t = 4.5` and 1.0e-2 to `t = 6`, in Float64 and in Float32.
            @test relerr(result.electric_energy, reference, 91) < 0.01
            @test relerr(result.electric_energy, reference) < 0.05
        end
    end
    # Measured: 1.0e-2 at `Nv = 64` and 0.141 at `Nv = 14`, a ratio of 0.073.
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
        # Measured: 0.38 for the KvN density against 1.0e-2 for the KvH density, a factor of 37.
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
        # `Nx = 2` holds the Nyquist mode alone, which carries no field.
        for Nx in (1, 2)
            @test_throws Regex("^ArgumentError: Nx must be at least 3, got $Nx\$") RationalChebyshevKvHAnsatz(;
                Nx, Nv = 8, Lv = 2.0)
        end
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
        # A comb of period 2e-6 in `v`, far narrower than the nodes, whose error estimates stop
        # falling far above the plateau bound `1024 eps(T)` of the value.
        comb(x, v, p) = isodd(floor(Int, 1.0e6 * v)) ? 1.0 : 0.0
        @test_throws r"^ArgumentError: the start integral at \(.+\) does not reach its tolerance within its panel budget$" integrate(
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
        # The step reports the status `ok(n)` at step `n` of three, through the step seam of the
        # integration loop.
        problem = landau(Float64; tend = 0.15)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = 2.0, Vc = 7.0)
        function run(ok)
            n = Ref(0)
            step = function (basis, z, t)
                z1, residual, _ = M.kvh_step(basis, z, t)
                return z1, residual, ok(n[] += 1)
            end
            return M._integrate_kvh(problem, ansatz; step)
        end
        @test run(n -> true).converged
        for failed in 1:3
            result = run(n -> n != failed)
            @test !result.converged
            @test length(result.times) == length(result.electric_energy) ==
                  length(result.kinetic_energy) == length(result.total_energy) ==
                  length(result.norm) == 4
            @test length(result.residual) == 3
            @test result.times ≈ [0.0, 0.05, 0.1, 0.15]
            @test result.total_energy == result.kinetic_energy .+ result.electric_energy
        end
    end

    @testset "The panel cap of the adaptive integral, T = $T" for T in (Float64, Float32)
        nodes, weights = M._clenshaw_curtis(16, T)
        # `∫₀¹ e^{80u} du`, whose error estimates fall fast under splitting: it stops at
        # 64 eps(T), or unresolved at a cap of 2 panels.
        f(u) = exp(80u)
        value, ok = M._kvh_adaptive_integral(f, T[0, 1], nodes, weights)
        @test ok
        @test abs(value - expm1(T(80)) / 80) / (expm1(T(80)) / 80) < 64 * eps(T)
        @test !M._kvh_adaptive_integral(f, T[0, 1], nodes, weights; maxpanels = 2)[2]
    end

    @testset "Inference and JET, T = $T" for T in (Float64, Float32)
        problem = landau(T; tend = 0.1)
        ansatz = RationalChebyshevKvHAnsatz(; Nx = 6, Nv = 8, Lv = T(2), Vc = T(7))
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        @test (@inferred M.kvh_hamiltonian(basis, z0, T(1.5))) isa T
        @test (@inferred M.kvh_gradient!(similar(z0), basis, z0, T(1.5))) isa Vector{T}
        @test (@inferred M.kvh_step(basis, z0, zero(T))) isa Tuple{Vector{T}, T, Bool, T}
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

    @testset "vanhove = false mode/gradient/step accuracy and type stability, T = $T" for T in (
        Float64, Float32)
        problem = landau(T; tend = 0.2)
        ansatz = RationalChebyshevKvHAnsatz(;
            Nx = 6, Nv = 8, Lv = T(2), Vc = T(7), vanhove = false)
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        t = T(1.3)
        # Reference density modes directly from g = |χ|^2 without Dx * χ or χ * Dvᵀ.
        χ = M._kvh_chi(basis, z0)
        fhat_ref = (basis.F * abs2.(χ)) ./ basis.Nx
        # Error source: both sides form the same Nv products in the same order; they differ in the
        # rounding of the phase `kₘ vⱼ t` (|kₘ vⱼ t| eps) and in the roundings of the two sums
        # (Nv + 4 of eps on each term), so mode m errs by at most `bound[m]`. Measured: 0.
        ρ_ref = zeros(Complex{T}, basis.Nx)
        bound = zeros(T, basis.Nx)
        for m in 2:(basis.Nx)
            iseven(basis.Nx) && m == basis.Nx ÷ 2 + 1 && continue
            acc = zero(Complex{T})
            for j in 1:(basis.Nv)
                acc += basis.window[j] * cis(-basis.kx[m] * basis.vs[j] * t) *
                       fhat_ref[m, j]
                bound[m] += abs(basis.window[j] * fhat_ref[m, j]) *
                            (abs(basis.kx[m] * basis.vs[j] * t) + basis.Nv + 4)
            end
            ρ_ref[m] = basis.wchi * acc
            bound[m] *= basis.wchi * eps(T)
        end
        ρ = @inferred M.kvh_density_modes(basis, z0, t)
        @test eltype(ρ) === Complex{T}
        @test all(abs.(ρ .- ρ_ref) .≤ bound)
        g = @inferred M.kvh_gradient!(similar(z0), basis, z0, t)
        g_ad = ForwardDiff.gradient(z -> M.kvh_hamiltonian(basis, z, t), z0)
        assert_no_upcast(g, T)
        @test maximum(abs, g .- g_ad) ≤ (6 + 2 * 8) * eps(T) * maximum(abs, g_ad)
        z1, res1, conv1, bnd1 = @inferred M.kvh_step(basis, z0, zero(T))
        assert_no_upcast((; z1, res1, bnd1), T)
        @test conv1
        @test z1 != z0
        @test res1 ≤ 8 * eps(T) + bnd1
    end

    @testset "Workspace kvh_gradient! and _kvh_residual! 0 B and accuracy, T = $T, vanhove = $vanhove" for T in (
            Float64, Float32),
        vanhove in (true, false)

        problem = landau(T; tend = 0.25)
        ansatz = RationalChebyshevKvHAnsatz(;
            Nx = 6, Nv = 8, Lv = T(2), Vc = T(7), vanhove)
        basis = M.kvh_basis(problem, ansatz)
        z0 = M.kvh_initial_state(basis, problem)
        t = T(1.3)
        E = M._kvh_phase_matrix(basis, t)
        work = M._KvHWorkspace{T}(basis.Nx, basis.Nv)
        g_w = @inferred M.kvh_gradient!(similar(z0), basis, z0, E, work)
        g_ad = ForwardDiff.gradient(z -> M.kvh_hamiltonian(basis, z, t), z0)
        assert_no_upcast(g_w, T)
        @test maximum(abs, g_ad) > zero(T)
        tol = (basis.Nx + 2 * basis.Nv) * eps(T)
        @test maximum(abs, g_w .- g_ad) < tol * maximum(abs, g_ad)

        g_wt = @inferred M.kvh_gradient!(similar(z0), basis, z0, t, work)
        @test maximum(abs, g_wt .- g_w) ≤ 8 * eps(T) * maximum(abs, g_w)

        # Residual with workspace against independent ForwardDiff midpoint gradient.
        z1 = z0 .+ T(0.03) .* g_w
        p = (; basis, zn = copy(z0), E, work)
        r_w = @inferred M._kvh_residual!(similar(z0), z1, p)
        zm = (z0 .+ z1) ./ 2
        g_mid_ad = ForwardDiff.gradient(z -> M.kvh_hamiltonian(basis, z, t), zm)
        c = basis.h / (2 * basis.wx * basis.wchi)
        n = length(z0) ÷ 2
        r_ref = similar(z0)
        for k in 1:n
            r_ref[k] = z1[k] - z0[k] - c * g_mid_ad[n + k]
            r_ref[n + k] = z1[n + k] - z0[n + k] + c * g_mid_ad[k]
        end
        @test maximum(abs, r_w .- r_ref) ≤ tol * max(maximum(abs, r_ref), maximum(abs, z1))

        # RunningError and ForwardDiff.Dual through _kvh_residual! and 5-arg kvh_gradient!.
        p_full = M._kvh_step_params(basis, z0, t)
        z_err = M.RunningError{T}.(z1, zero(T))
        r_err = @inferred M._kvh_residual!(similar(z_err), z_err, p_full)
        @test eltype(r_err) === M.RunningError{T}
        @test all(x -> isfinite(x.value) && isfinite(x.bound), r_err)
        g_err_w = @inferred M.kvh_gradient!(
            similar(z_err), basis, z_err, t, p_full.work_err)
        g_err_ref = M.kvh_gradient!(similar(z_err), basis, z_err, t)
        @test eltype(g_err_w) === M.RunningError{T}
        @test all(
            i -> g_err_w[i].value == g_err_ref[i].value &&
                 g_err_w[i].bound == g_err_ref[i].bound,
            eachindex(g_err_w))
        J_res = ForwardDiff.jacobian(
            zv -> M._kvh_residual!(similar(zv), zv, p_full), z1)
        assert_no_upcast(J_res, T)
        @test all(isfinite, J_res)
        TagT = typeof(ForwardDiff.Tag(M._kvh_residual!, T))
        z_jvp = [ForwardDiff.Dual{TagT}(z1[i], T(0.1) * (i % 3 - 1)) for i in eachindex(z1)]
        r_jvp = @inferred M._kvh_residual!(similar(z_jvp), z_jvp, p_full)
        @test eltype(r_jvp) === eltype(z_jvp)
        @test all(
            d -> isfinite(ForwardDiff.value(d)) &&
                 isfinite(ForwardDiff.partials(d, 1)), r_jvp)

        # Warm 0 B allocations through concrete function barriers (primal, RunningError, 1-partial JVP).
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(collect, z0) > 0
            @test min_allocated(M.kvh_gradient!, g_w, basis, z0, E, work) == 0
            @test min_allocated(M.kvh_gradient!, g_w, basis, z0, t, work) == 0
            @test min_allocated(M._kvh_residual!, r_w, z1, p) == 0
            @test min_allocated(M._kvh_residual!, r_w, z1, p_full) == 0
            @test min_allocated(M._kvh_residual!, r_err, z_err, p_full) == 0
            @test min_allocated(M._kvh_residual!, r_jvp, z_jvp, p_full) == 0
        end

        # Buffer size, 1-based indexing, and non-mutation guards.
        χ_before = copy(work.χ)
        E_before = copy(work.E)
        @test_throws r"^DimensionMismatch: the gradient buffer has length" M.kvh_gradient!(
            z0[1:(end - 1)], basis, z0, E, work)
        @test work.χ == χ_before
        @test_throws r"^DimensionMismatch: the gradient buffer has length" M.kvh_gradient!(
            vcat(z0, one(T)), basis, z0, t, work)
        @test work.E == E_before && work.χ == χ_before
        @test_throws r"^DimensionMismatch: the state has length" M.kvh_gradient!(
            similar(z0), basis, z0[1:(end - 2)], E, work)
        @test_throws r"^DimensionMismatch: the state has length" M.kvh_gradient!(
            similar(z0), basis, z0[1:(end - 2)], t, work)
        wrong_work = M._KvHWorkspace{T}(basis.Nx - 1, basis.Nv)
        @test_throws r"^DimensionMismatch: the KvH workspace has size" M.kvh_gradient!(
            similar(z0), basis, z0, E, wrong_work)
        @test_throws r"^DimensionMismatch: the KvH workspace has size" M.kvh_gradient!(
            similar(z0), basis, z0, t, wrong_work)
        @test_throws r"^DimensionMismatch: the KvH workspace has size" M._kvh_density!(
            wrong_work, basis)
        @test_throws r"^DimensionMismatch: the KvH workspace has size" M._kvh_modes!(
            wrong_work, basis, E)
        @test_throws r"^DimensionMismatch: the KvH workspace has size" M._kvh_record(
            basis, z0, t, wrong_work)
        bad_E = Matrix{Complex{T}}(undef, basis.Nx - 1, basis.Nv)
        @test_throws r"^DimensionMismatch: the phase matrix has size" M.kvh_gradient!(
            similar(z0), basis, z0, bad_E, work)
        @test_throws r"^DimensionMismatch: the phase matrix has size" M._kvh_phase_matrix!(
            bad_E, basis, t)
        @test_throws r"^DimensionMismatch: the phase matrix has size" M._kvh_modes!(
            work, basis, bad_E)
        @test_throws r"^DimensionMismatch: the wavefunction buffer has size" M._kvh_chi!(
            Matrix{Complex{T}}(undef, basis.Nx - 1, basis.Nv), basis, z0)
        @test_throws r"^DimensionMismatch: the residual buffer has length" M._kvh_residual!(
            similar(z0, length(z0) - 2), z1, p_full)
        @test_throws r"^DimensionMismatch: the state z1 has length" M._kvh_residual!(
            similar(z0), z1[1:(end - 2)], p_full)
        @test_throws r"^DimensionMismatch: the state zn has length" M._kvh_residual!(
            similar(z0), z1, (; basis, zn = z0[1:(end - 2)], E))
        @test_throws r"^DimensionMismatch: the phase matrix has size" M._kvh_residual!(
            similar(z0), z1, (; basis, zn = z0, E = bad_E))
        @test_throws r"^DimensionMismatch: the KvH JVP buffer has length" M._kvh_jvp_workspace(
            Vector{T}(undef, 4), eltype(z_jvp), basis.Nx, basis.Nv)

        # 0-based offset arrays are refused before any @inbounds indexing.
        z_off = ZeroBasedKvHVec(copy(z0))
        E_off = ZeroBasedKvHMat(copy(E))
        offset_err = r"^ArgumentError: offset arrays are not supported"
        @test_throws offset_err M._kvh_chi!(copy(work.χ), basis, z_off)
        @test_throws offset_err M._kvh_chi(basis, z_off)
        @test_throws offset_err M._kvh_phase_matrix!(E_off, basis, t)
        @test_throws offset_err M._kvh_modes!(work, basis, E_off)
        @test_throws offset_err M.kvh_gradient!(similar(z0), basis, z_off, E, work)
        @test_throws offset_err M.kvh_gradient!(
            ZeroBasedKvHVec(similar(z0)), basis, z0, E, work)
        @test_throws offset_err M._kvh_residual!(similar(z0), z_off, p_full)
        @test_throws offset_err M._kvh_residual!(ZeroBasedKvHVec(similar(z0)), z1, p_full)
        # A workspace whose real matrices (`g`, `dg`, `f`, `Φ`, `adj_dg`, `tmp_r`) are 0-based is
        # refused before the wavefunction buffer it shares is written.
        zr() = ZeroBasedKvHMat(zeros(T, basis.Nx, basis.Nv))
        work_off = M._KvHWorkspace(work.χ, zr(), work.χξ, work.χv, zr(), zr(), work.fhat,
            work.Φhat, zr(), zr(), work.G, work.tmp_c, zr(), work.E, work.ρ, work.zm,
            work.grad)
        fill!(work.χ, Complex{T}(3, 4))
        @test_throws offset_err M.kvh_gradient!(similar(z0), basis, z0, E, work_off)
        @test all(==(Complex{T}(3, 4)), work.χ)

        # Overlapping views between residual output r and z1 or zn are refused without mutation.
        buf = vcat(z1, zero(T))
        buf_before = copy(buf)
        r_ov = view(buf, 1:length(z1))
        z1_ov = view(buf, 2:(length(z1) + 1))
        @test_throws r"^ArgumentError: the residual buffer r must not alias the state z1$" M._kvh_residual!(
            r_ov, z1_ov, p_full)
        @test buf == buf_before
        @test_throws r"^ArgumentError: the residual buffer r must not alias the state z1$" M._kvh_residual!(
            z1_ov, z1_ov, p_full)
        @test buf == buf_before
        buf_n = vcat(z0, zero(T))
        buf_n_before = copy(buf_n)
        r_n_ov = view(buf_n, 1:length(z0))
        zn_ov = view(buf_n, 2:(length(z0) + 1))
        @test_throws r"^ArgumentError: the residual buffer r must not alias the state zn$" M._kvh_residual!(
            r_n_ov, z1, (; basis, zn = zn_ov, E))
        @test buf_n == buf_n_before
    end

    @testset "KvH precision non-narrowing and mixed-type residual" begin
        prob32 = landau(Float32; tend = 0.1)
        basis32 = M.kvh_basis(prob32, RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 4, Lv = 2.0f0))
        z32 = M.kvh_initial_state(basis32, prob32)
        z64 = Float64.(z32)
        work32 = M._KvHWorkspace{Float32}(4, 4)
        E32 = M._kvh_phase_matrix(basis32, 0.5f0)
        fill!(work32.E, ComplexF32(7, 9))
        fill!(work32.χ, ComplexF32(3, 4))
        @test_throws r"^ArgumentError: the KvH workspace element type Float32 would narrow Float64$" M.kvh_gradient!(
            similar(z64), basis32, z64, 0.5f0, work32)
        @test all(==(ComplexF32(7, 9)), work32.E) && all(==(ComplexF32(3, 4)), work32.χ)
        @test_throws r"^ArgumentError: the KvH workspace element type Float32 would narrow Float64$" M.kvh_gradient!(
            similar(z64), basis32, z64, E32, work32)
        @test all(==(ComplexF32(3, 4)), work32.χ)

        prob64 = landau(Float64; tend = 0.1)
        basis64 = M.kvh_basis(prob64, RationalChebyshevKvHAnsatz(; Nx = 4, Nv = 4, Lv = 2.0))
        E64 = M._kvh_phase_matrix(basis64, 0.5)
        @test_throws r"^ArgumentError: the phase matrix element type Float32 would narrow Float64$" M._kvh_phase_matrix!(
            Matrix{ComplexF32}(undef, 4, 4), basis64, 0.5)
        @test_throws r"^ArgumentError: the KvH workspace element type Float32 would narrow Float64$" M._kvh_modes!(
            work32, basis64, E64)
        # A phase matrix in another precision than the basis has no allocating method, so a
        # Float32 gradient buffer never receives values computed in Float64.
        g_keep = fill(7.0f0, length(z32))
        err_E = try
            M.kvh_gradient!(g_keep, basis32, z32, E64)
            nothing
        catch e
            e
        end
        @test err_E isa MethodError && err_E.f === M.kvh_gradient!
        @test all(==(7.0f0), g_keep)

        # Float64 basis with Float32 or Int state promotes to Float64 without narrowing or InexactError.
        z0_64 = M.kvh_initial_state(basis64, prob64)
        work64 = M._KvHWorkspace{Float64}(4, 4)
        g_narrow = fill(5.0f0, length(z0_64))
        fill!(work64.E, ComplexF64(7, 9))
        fill!(work64.χ, ComplexF64(3, 4))
        @test_throws r"^ArgumentError: the gradient buffer element type Float32 would narrow Float64$" M.kvh_gradient!(
            g_narrow, basis64, z0_64, 0.5, work64)
        @test all(==(5.0f0), g_narrow) && all(==(ComplexF64(7, 9)), work64.E) &&
              all(==(ComplexF64(3, 4)), work64.χ)
        @test_throws r"^ArgumentError: the gradient buffer element type Float32 would narrow Float64$" M.kvh_gradient!(
            g_narrow, basis64, z0_64, E64, work64)
        @test all(==(5.0f0), g_narrow) && all(==(ComplexF64(3, 4)), work64.χ)
        @test_throws r"^ArgumentError: the gradient buffer element type Float32 would narrow Float64$" M.kvh_gradient!(
            g_narrow, basis64, z0_64, 0.5)
        @test all(==(5.0f0), g_narrow)
        @test_throws r"^ArgumentError: the gradient buffer element type Float32 would narrow Float64$" M.kvh_gradient!(
            g_narrow, basis64, z0_64, E64)
        @test all(==(5.0f0), g_narrow)
        r_narrow = fill(5.0f0, length(z0_64))
        @test_throws r"^ArgumentError: the residual buffer element type Float32 would narrow Float64$" M._kvh_residual!(
            r_narrow, z0_64, (; basis = basis64, zn = z0_64, E = E64, work = work64))
        @test all(==(5.0f0), r_narrow)

        zn_32 = Float32.(z0_64)
        z1_32 = Float32.(z0_64 .+ 0.02)
        r_mix = M._kvh_residual!(similar(z0_64), z1_32, (;
            basis = basis64, zn = zn_32, E = E64))
        r_f64 = M._kvh_residual!(
            similar(z0_64), Float64.(z1_32), (;
                basis = basis64, zn = Float64.(zn_32), E = E64))
        @test maximum(abs, r_mix .- r_f64) ≤ 8 * eps(Float64) * maximum(abs, r_f64)
        zn_int = ones(Int, length(z0_64))
        z1_int = fill(2, length(z0_64))
        r_int = M._kvh_residual!(similar(z0_64), z1_int, (;
            basis = basis64, zn = zn_int, E = E64))
        r_int_ref = M._kvh_residual!(
            similar(z0_64), Float64.(z1_int), (;
                basis = basis64, zn = Float64.(zn_int), E = E64))
        @test maximum(abs, r_int .- r_int_ref) ≤ 8 * eps(Float64) * maximum(abs, r_int_ref)
    end

    @testset "Multi-step persistent integrate agrees with kvh_step, T = $T, vanhove = $vanhove" for T in (
            Float64, Float32),
        vanhove in (true, false)

        problem = landau(T; tend = 0.25)
        ansatz = RationalChebyshevKvHAnsatz(;
            Nx = 6, Nv = 8, Lv = T(2), Vc = T(7), vanhove)
        res = @inferred integrate(problem, ansatz)
        @test res.converged
        assert_no_upcast(Base.structdiff(res, NamedTuple{(:converged,)}), T)

        basis = M.kvh_basis(problem, ansatz)
        z_ref = M.kvh_initial_state(basis, problem)
        z0 = copy(z_ref)
        for n in 1:5
            z_ref, _, ok, _ = M.kvh_step(basis, z_ref, convert(T, n - 1) * basis.h)
            @test ok
        end
        @test res.state != z0
        @test isapprox(res.state, z_ref; rtol = 8 * eps(T),
            atol = 8 * eps(T) * maximum(abs, z_ref))
        E_ref, K_ref, N_ref = M._kvh_record(basis, z_ref, convert(T, 5) * basis.h)
        @test isapprox(res.electric_energy[end], E_ref; rtol = 8 * eps(T))
        @test isapprox(res.kinetic_energy[end], K_ref; rtol = 8 * eps(T))
        @test isapprox(res.norm[end], N_ref; rtol = 8 * eps(T))
        if JET.JET_AVAILABLE
            JET.@test_opt target_modules = (MultisymplecticIntegrators,) integrate(
                problem, ansatz)
        end

        # Persistent solver and workspace keep per-step allocations to the output-vector entries.
        if Base.JLOptions().check_bounds != 1
            p2 = landau(T; tend = 0.1)
            p10 = landau(T; tend = 0.5)
            a8 = RationalChebyshevKvHAnsatz(;
                Nx = 8, Nv = 32, Lv = T(2.5), Vc = T(7), vanhove)
            b2 = min_allocated(integrate, p2, a8)
            b10 = min_allocated(integrate, p10, a8)
            @test b10 - b2 < 10_000
        end
    end
end
