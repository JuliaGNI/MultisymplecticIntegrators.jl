using ForwardDiff
using GeometricBase: parameters, timestep
using JET
using LinearAlgebra: I, norm, opnorm, svdvals
using MultisymplecticIntegrators
using MultisymplecticIntegrators: zoom_lagrangian, zoom_mass_matrix, zoom_step, zoom_map,
                                  zoom_inverse, zoom_field, vftt_run, vftt_step!,
                                  vftt_field, vftt_lagrangian, vftt_mass_matrix,
                                  vftt_step, vftt_cond
using SimpleSplines: Dirichlet, Periodic
using Test

include("../helpers/testsetup.jl")
include("../helpers/allocations.jl")

struct ZeroBasedZoomVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.axes(v::ZeroBasedZoomVec) = (0:(length(v.data) - 1),)
Base.size(v::ZeroBasedZoomVec) = (length(v.data),)
Base.getindex(v::ZeroBasedZoomVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedZoomVec, x, i::Int) = (v.data[i + 1] = x)

# The warp of one axis, written from its definition: `x(ξ) = a + L (g(ξ) - g(a)) / (g(b) - g(a))`,
# `g(ξ) = ξ - γ σ tanh((ξ - c) / σ)`, `γ = zoom_max / (1 + exp(-β))`.
function test_warp(ξ, (a, b), c, β, σ, zoom_max)
    γ = zoom_max / (1 + exp(-β))
    g(z) = z - γ * σ * tanh((z - c) / σ)
    return a + (b - a) * (g(ξ) - g(a)) / (g(b) - g(a))
end

# The pullback sum of the density of the problem, point by point on the `nq^d` midpoint nodes, in
# Float64: `x`, `J = ∂x/∂ξ` and `ẋ` by ForwardDiff of `test_warp`, the field from its sine series,
# and the inertia of the warp entries. Returns `(L, E, scale)`, with `scale` the same sum over the
# absolute values of every term, each series summed in absolute values: the scale of the rounding
# of `L` and `E`.
function pullback_sum(problem, M, nq, σ, zoom_max, inertia, q, q̇)
    sides = xspan(problem)
    d = length(sides)
    params = parameters(problem)
    c, m, β, trap = Float64(params.c), Float64(params.m), Float64(params.β),
    Float64.(params.trap)
    q, q̇ = Float64.(q), Float64.(q̇)
    a = [Float64(s[1]) for s in sides]
    b = [Float64(s[2]) for s in sides]
    L = b .- a
    C = reshape(q[(2d + 1):end], ntuple(_ -> M, d))
    Ċ = reshape(q̇[(2d + 1):end], ntuple(_ -> M, d))
    warp(μ, ξ, t) = test_warp(
        ξ, (a[μ], b[μ]), q[2μ - 1] + t * q̇[2μ - 1], q[2μ] + t * q̇[2μ],
        Float64(σ), Float64(zoom_max))
    φ(μ, k, ξ) = sqrt(2 / L[μ]) * sin(k * π * (ξ - a[μ]) / L[μ])
    φ′(μ, k, ξ) = sqrt(2 / L[μ]) * (k * π / L[μ]) * cos(k * π * (ξ - a[μ]) / L[μ])
    w = prod(L) / nq^d
    kinetic, potential, scale = 0.0, 0.0, 0.0
    for I in CartesianIndices(ntuple(_ -> nq, d))
        ξ = [a[μ] + (I[μ] - 0.5) * L[μ] / nq for μ in 1:d]
        x = [warp(μ, ξ[μ], 0.0) for μ in 1:d]
        J = [ForwardDiff.derivative(s -> warp(μ, s, 0.0), ξ[μ]) for μ in 1:d]
        ẋ = [ForwardDiff.derivative(t -> warp(μ, ξ[μ], t), 0.0) for μ in 1:d]
        U, Ut, U_abs, Ut_abs = 0.0, 0.0, 0.0, 0.0
        Uξ, Uξ_abs = zeros(d), zeros(d)
        for K in CartesianIndices(C)
            basis = prod(φ(μ, K[μ], ξ[μ]) for μ in 1:d)
            U += C[K] * basis
            Ut += Ċ[K] * basis
            U_abs += abs(C[K] * basis)
            Ut_abs += abs(Ċ[K] * basis)
            for ν in 1:d
                term = C[K] *
                       prod(μ == ν ? φ′(μ, K[μ], ξ[μ]) : φ(μ, K[μ], ξ[μ]) for μ in 1:d)
                Uξ[ν] += term
                Uξ_abs[ν] += abs(term)
            end
        end
        ut = Ut - sum(ẋ[ν] / J[ν] * Uξ[ν] for ν in 1:d)
        ux = Uξ ./ J
        offsets = [x[μ] - (a[μ] + b[μ]) / 2 for μ in 1:d]
        V = m^2 + sum(trap[μ]^2 * offsets[μ]^2 - c * trap[μ] for μ in 1:d)
        V_abs = m^2 + sum(trap[μ]^2 * offsets[μ]^2 + c * trap[μ] for μ in 1:d)
        kinetic += w * prod(J) * ut^2 / 2
        potential += w * prod(J) * (c^2 * sum(abs2, ux) / 2 + V * U^2 / 2 + β * U^4 / 4)
        ut_abs = Ut_abs + sum(abs(ẋ[ν] / J[ν]) * Uξ_abs[ν] for ν in 1:d)
        scale += w * prod(J) *
                 (ut_abs^2 / 2 + c^2 * sum(abs2, Uξ_abs ./ J) / 2 + V_abs * U_abs^2 / 2 +
                  abs(β) * U_abs^4 / 4)
    end
    kinetic += Float64(inertia) * sum(abs2, q̇[1:(2d)]) / 2
    scale += Float64(inertia) * sum(abs2, q̇[1:(2d)]) / 2
    return kinetic - potential, kinetic + potential, scale
end

# The relative rounding of a value summed in `T` from terms whose absolute values add up to
# `scale`, with `n` rounded operations on the path of each term: `√n u scale / |value|`, `u =
# eps(T) / 2`, for rounding errors that are independent. The worst case `n u scale / |value|` is
# up to `√n ≈ 96` times larger here, 0.12 for the static form at d = 2 in Float32, above every
# mutant of the testsets.
sum_roundoff(T, n, scale, value) = sqrt(n) * eps(T) / 2 * scale / abs(value)

# The order that an error `e_h` at the step `h` and `e_half` at `h / 2` show. The midpoint rule is
# of second order; the window `[1.5, 2.5]` keeps half an order on each side, so an error of first
# order, or one that does not shrink with `h`, falls outside.
observed_order(e_h, e_half) = log2(e_h / e_half)
second_order(e_h, e_half) = 1.5 ≤ observed_order(e_h, e_half) ≤ 2.5

# The symplecticity defect of the step whose momentum is multiplied by `1 + ε`, from the Jacobian
# `DPhi` of an audit of the step: its symplectic form is `(1 + ε) J`, so its defect is `ε` up to
# the error of `DPhi`.
function conformal_defect(DPhi, ε)
    n = size(DPhi, 1) ÷ 2
    D = copy(DPhi)
    D[(n + 1):end, :] .*= 1 + ε
    J = [zeros(n, n) I; -I zeros(n, n)]
    return norm(D' * J * D - J, Inf)
end

# The centre `c₀` of the warp whose image of `c₀` is `target`: eight damped fixed-point steps.
function centre_start(target, side, β, σ)
    c = target
    for _ in 1:8
        c -= (test_warp(c, side, c, β, σ, 0.82) - target) * 0.8
    end
    return c
end

# The 1+1D packet `u₀ = 0.85 exp(-½((x - π + 0.7)/0.2)²)`, `v₀ = -∂ₓu₀`, and the 2+1D pulse
# `u₀ = 0.85 exp(-½(((x - π + 0.5)/0.26)² + ((y - π)/0.5)²))`, `v₀ = -∂ₓu₀`.
packet(x) = 0.85 * exp(-((x - (π - 0.7)) / 0.2)^2 / 2)
packet_x(x) = -(x - (π - 0.7)) / 0.2^2 * packet(x)
pulse(x, y) = 0.85 * exp(-(((x - (π - 0.5)) / 0.26)^2 + ((y - π) / 0.5)^2) / 2)
pulse_x(x, y) = -(x - (π - 0.5)) / 0.26^2 * pulse(x, y)
pulse_y(x, y) = -(y - π) / 0.5^2 * pulse(x, y)

# The projection of the start on the sine basis at the nodes warped by `α₀`, on `[0, 2π]^d`, with
# `U_t = v₀(x) + Σ_μ ẋ_μ ∂u₀/∂x_μ` along `α̇₀`, in Float64: `(q₀, q̇₀)`.
function start_state(d, M, nq; α₀, α̇₀, zoom_max = 0.82, σ = 0.9)
    a, b = 0.0, 2π
    L = b - a
    ξ = [a + (i - 0.5) * L / nq for i in 1:nq]
    Φ = [sqrt(2 / L) * sin(m * π * (ξi - a) / L) for ξi in ξ, m in 1:M]
    warp(μ, ξi, t) = test_warp(ξi, (a, b), α₀[2μ - 1] + t * α̇₀[2μ - 1],
        α₀[2μ] + t * α̇₀[2μ], σ, zoom_max)
    x = [warp(μ, ξi, 0.0) for ξi in ξ, μ in 1:d]
    ẋ = [ForwardDiff.derivative(t -> warp(μ, ξi, t), 0.0) for ξi in ξ, μ in 1:d]
    if d == 1
        U = packet.(x[:, 1])
        Ut = -packet_x.(x[:, 1]) .+ ẋ[:, 1] .* packet_x.(x[:, 1])
        C, Ċ = (L / nq) .* (Φ' * U), (L / nq) .* (Φ' * Ut)
    else
        U = [pulse(x[i, 1], x[j, 2]) for i in 1:nq, j in 1:nq]
        Ut = [-pulse_x(x[i, 1], x[j, 2]) + ẋ[i, 1] * pulse_x(x[i, 1], x[j, 2]) +
              ẋ[j, 2] * pulse_y(x[i, 1], x[j, 2]) for i in 1:nq, j in 1:nq]
        C, Ċ = (L / nq)^2 .* (Φ' * U * Φ), (L / nq)^2 .* (Φ' * Ut * Φ)
    end
    return [collect(α₀); vec(C)], [collect(α̇₀); vec(Ċ)]
end

const C0_1D = centre_start(π - 0.7, (0.0, 2π), 1.8, 0.9)
const C0_2D = centre_start(π - 0.5, (0.0, 2π), 1.8, 0.9)
const START_1D = start_state(1, 10, 96; α₀ = (C0_1D, 1.8), α̇₀ = (1.0, 0.0))
const START_2D = start_state(2, 7, 28; α₀ = (C0_2D, 1.8, π, 1.2), α̇₀ = (1.0, 0.0, 0.0, 0.0))

# The spectral Dirichlet reference of the φ⁴ field on `[0, L]^d`, `N` sine modes per axis on the
# midpoint nodes, by Yoshida's fourth-order composition of the leapfrog step, in Float64: the nodes
# and the field after `nsteps` steps of `h`.
function spectral_reference(d, L, h, nsteps; N, c, m², β, ω = 0.0)
    xs = [(i - 0.5) * L / N for i in 1:N]
    S = [sqrt(2 / N) * sin(k * π * (i - 0.5) / N) for i in 1:N, k in 1:N]
    S[:, N] ./= sqrt(2)
    k² = [(k * π / L)^2 for k in 1:N]
    if d == 1
        U = packet.(xs)
        V = -packet_x.(xs)
        potential = fill(m², N)
        laplacian = A -> S * ((-c^2 .* k²) .* (S' * A))
    else
        U = [pulse(x, y) for x in xs, y in xs]
        V = [-pulse_x(x, y) for x in xs, y in xs]
        potential = [m² + ω^2 * (y - L / 2)^2 - c * ω for x in xs, y in xs]
        K² = [k²[i] + k²[j] for i in 1:N, j in 1:N]
        laplacian = A -> S * ((-c^2 .* K²) .* (S' * A * S)) * S'
    end
    w1 = 1 / (2 - cbrt(2))
    w0 = -cbrt(2) * w1
    cs = (w1 / 2, (w0 + w1) / 2, (w0 + w1) / 2, w1 / 2)
    ds = (w1, w0, w1)
    for _ in 1:nsteps
        for s in 1:3
            U .+= cs[s] * h .* V
            V .+= ds[s] * h .* (laplacian(U) .- potential .* U .- β .* U .^ 3)
        end
        U .+= cs[4] * h .* V
    end
    return xs, U
end

const REFERENCE_1D = spectral_reference(1, 2π, 0.008, 175; N = 96, c = 1.0, m² = 0.15,
    β = 0.75)
const REFERENCE_2D = spectral_reference(2, 2π, 0.01, 100; N = 32, c = 1.0, m² = 0.15,
    β = 0.75, ω = 4.0)
# the 2+1D reference at t = 0.4, the end of the first 10 steps of `h = 0.04`
const REFERENCE_2D_WINDOW = spectral_reference(2, 2π, 0.01, 40; N = 32, c = 1.0, m² = 0.15,
    β = 0.75, ω = 4.0)

# The relative L² error of the field of a run against the reference on its nodes, at the last
# stored state or at the state of the column `column`.
function final_error(problem, ansatz, result, (xs, U); column = size(result.q, 2))
    q = result.q[:, column]
    u = length(xspan(problem)) == 1 ? [zoom_field(problem, ansatz, q, (x,)) for x in xs] :
        [zoom_field(problem, ansatz, q, (x, y)) for x in xs, y in xs]
    return norm(u .- U) / norm(U)
end

function problem_1d(::Type{T}; steps = 35, s = 1, h = 0.04) where {T}
    return SeparableLagrangianPDEProblem(; xspan = ((zero(T), T(2π * s)),),
        timespan = (zero(T), T(steps * h)), timestep = T(h), c = s, m = sqrt(0.15),
        β = 0.75, x_boundary = Dirichlet())
end

function problem_2d(::Type{T}; steps = 25, h = 0.04) where {T}
    return SeparableLagrangianPDEProblem(; xspan = ((zero(T), T(2π)), (zero(T), T(2π))),
        timespan = (zero(T), T(steps * h)), timestep = T(h), c = 1, m = sqrt(0.15),
        β = 0.75, x_boundary = Dirichlet(), trap = (0, 4))
end

function ansatz_1d(T, (q, q̇) = START_1D; kw...)
    ZoomComposedAnsatz(T.(q), T.(q̇); nq = 96,
        width = T(0.9), inertia = T(2e-3), kw...)
end
function ansatz_2d(T, (q, q̇) = START_2D; kw...)
    ZoomComposedAnsatz(T.(q), T.(q̇); nq = 28,
        width = T(0.9), inertia = T(2e-3), kw...)
end

# The fields of a result that carry the element type: every one but `converged`.
typed_fields(result) = Base.structdiff(result, NamedTuple{(:converged,)})

# The deviation of an energy trace from the `Float64` trace, relative to its first energy.
trace_deviation(energy, energy64) = maximum(abs, energy .- energy64) / abs(energy64[1])

# The step of `vftt_run` that reports the solve of call `j` as failed and returns the values of
# `vftt_step!` otherwise.
function fail_at(j)
    calls = Ref(0)
    return function (stepper, q_n, p_n, guess)
        calls[] += 1
        q_next, p_next, residual, success, bound = vftt_step!(stepper, q_n, p_n, guess)
        return q_next, p_next, residual, success && calls[] != j, bound
    end
end

function step_audit(problem, ansatz, result, eps_fd)
    model = MultisymplecticIntegrators.vftt_model(problem, ansatz)
    h = timestep(problem)
    stepper = MultisymplecticIntegrators.vftt_stepper(model, h, size(result.q, 1))
    T = eltype(model.lower)
    function step_fn(q, p)
        qv = Vector{T}(q)
        pv = Vector{T}(p)
        guess = qv .+ h .* (MultisymplecticIntegrators._vftt_mass_matrix(model, qv) \ pv)
        q_next, p_next, residual, success, _ = MultisymplecticIntegrators.vftt_step!(
            stepper, qv, pv, guess)
        success || error("zoom_step: the step did not converge, residual $residual")
        return q_next, p_next
    end
    return symplecticity_defect(step_fn, result.q[:, 1], result.p[:, 1]; eps_fd)
end

runs_1d = Dict(T => integrate(problem_1d(T), ansatz_1d(T)) for T in (Float64, Float32))
runs_2d = Dict(T => integrate(problem_2d(T), ansatz_2d(T)) for T in (Float64, Float32))

@testset "Zoom-composed ansatz" begin
    @testset "the pullback action equals the point-by-point sum, d = $d, $T" for d in (1, 2),
        T in (Float64, Float32)

        sides = d == 1 ? ((T(0.5), T(0.5 + 2π)),) : ((T(0.5), T(0.5 + 2π)), (T(-1), T(2)))
        problem = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), one(T)), timestep = T(0.1), c = 0.5, m = 0.4, β = 0.75,
            x_boundary = Dirichlet(), trap = d == 1 ? (2.5,) : (0, 4))
        # distinct centres and zoom parameters per axis, a non-symmetric C and nonzero rates
        warp, warp_rate = d == 1 ? ([2.1, 0.7], [0.8, -0.4]) :
                          ([2.1, 0.7, 0.3, -0.5], [0.8, -0.4, -0.6, 0.9])
        C = d == 1 ? [0.5, -0.3, 0.2, 0.1] :
            [0.5 -0.3 0.2 0.1; 0.25 0.4 -0.15 0.05; -0.2 0.1 0.3 -0.12; 0.08 -0.06 0.1 0.2]
        Ċ = d == 1 ? [0.1, 0.3, -0.2, 0.05] : 0.7 .* C' .- 0.1
        q = T.([warp; vec(C)])
        q̇ = T.([warp_rate; vec(Ċ)])
        ansatz = ZoomComposedAnsatz(q, q̇; nq = 16, width = T(0.9), inertia = T(2e-3))
        L, E = zoom_lagrangian(problem, ansatz, q, q̇)
        L_ref, E_ref, scale = pullback_sum(problem, 4, 16, T(0.9), T(0.82), T(2e-3), q, q̇)
        # The rounding of the sum over the 16^d nodes and of the at most 4d + 60 operations of a
        # node, on both sides in Float64 and on the side of `T` alone in Float32, where the
        # reference runs in Float64 on the same rounded inputs: rtol 7.4e-15 and 7.8e-14 at
        # d = 1, 2 in Float64, measured 1.0e-15 and 5.3e-16; 2.0e-6 and 2.1e-5 in Float32,
        # measured 1.8e-7 and 6.2e-8.
        n = 16^d + 4d + 60
        copies = T === Float64 ? 2 : 1
        rtol_L = copies * sum_roundoff(T, n, scale, L_ref)
        rtol_E = copies * sum_roundoff(T, n, scale, E_ref)
        @test L ≈ L_ref rtol=rtol_L
        @test E ≈ E_ref rtol=rtol_E
        # must fail: the sum without the inertia of the warp entries, 3.7e-4 and 7.8e-4 of L
        # away at d = 1, 2
        L_bare, E_bare, _ = pullback_sum(problem, 4, 16, T(0.9), T(0.82), zero(T), q, q̇)
        @test !isapprox(L, L_bare; rtol = rtol_L)
        @test !isapprox(E, E_bare; rtol = rtol_E)
        assert_no_upcast(L, T)
        assert_no_upcast(E, T)
        # Analytical mass matrix matches ForwardDiff Hessian of kinetic energy in T and Dual{T}.
        M_ana = zoom_mass_matrix(problem, ansatz, q)
        f_kin = qd -> MultisymplecticIntegrators._vftt_kinetic(
            MultisymplecticIntegrators.vftt_model(problem, ansatz), q, qd)
        M_ad = ForwardDiff.hessian(f_kin, zeros(T, length(q)))
        @test M_ana ≈ M_ad rtol = 64 * eps(T)
        @test M_ana == transpose(M_ana)
        assert_no_upcast(M_ana, T)
        # ForwardDiff through zoom_mass_matrix matches central finite differences.
        dir = T.(collect(range(-0.1, 0.1; length = length(q))))
        dM_ana = ForwardDiff.derivative(
            s -> zoom_mass_matrix(problem, ansatz, q .+ s .* dir), zero(T))
        dM_fd = (zoom_mass_matrix(problem, ansatz, Float64.(q) .+ 1e-6 .* Float64.(dir)) .-
                 zoom_mass_matrix(problem, ansatz, Float64.(q) .- 1e-6 .* Float64.(dir))) ./
                2e-6
        @test dM_ana ≈ dM_fd rtol = (T === Float64 ? 1e-7 : 1e-4)
        assert_no_upcast(dM_ana, T)
    end

    @testset "the static closed form, d = $d, $T" for d in (1, 2), T in (Float64, Float32)

        sides = d == 1 ? ((zero(T), T(2π)),) : ((zero(T), T(2π)), (zero(T), T(3)))
        problem = SeparableLagrangianPDEProblem(; xspan = sides,
            timespan = (zero(T), one(T)), timestep = T(0.1), c = 0.8, m = 0.4, β = 0,
            x_boundary = Dirichlet())
        M = 10
        # modes of both parities, and rates of their own
        C = [(-1)^(k[1] + 1) * 0.3 / prod(Tuple(k))
             for k in CartesianIndices(ntuple(_ -> M, d))]
        Ċ = [0.2 * sin(sum(Tuple(k))) for k in CartesianIndices(ntuple(_ -> M, d))]
        α = d == 1 ? [2.0, 0.3] : [2.0, 0.3, 1.1, -0.2]
        α̇ = d == 1 ? [0.5, -0.7] : [0.5, -0.7, 0.4, 0.6]
        q = T.([α; vec(C)])
        q̇ = T.([α̇; vec(Ċ)])
        ansatz = ZoomComposedAnsatz(q, q̇; nq = 96, width = T(0.9), zoom_max = 0,
            inertia = T(2e-3))
        L, _ = zoom_lagrangian(problem, ansatz, q, q̇)
        k² = [sum((K[μ] * π / Float64(sides[μ][2] - sides[μ][1]))^2 for μ in 1:d)
              for K in CartesianIndices(C)]
        # the closed form in Float64 from the inputs rounded to `T`
        C64, Ċ64, α̇64 = Float64.(T.(C)), Float64.(T.(Ċ)), Float64.(T.(α̇))
        c64, m64, inertia64 = Float64(T(0.8)), Float64(T(0.4)), Float64(T(2e-3))
        inertia_term = inertia64 * sum(abs2, α̇64) / 2
        L_closed = sum(abs2, Ċ64) / 2 + inertia_term - c64^2 * sum(k² .* C64 .^ 2) / 2 -
                   m64^2 * sum(abs2, C64) / 2
        # The midpoint sine series of M < nq modes is orthogonal on the nodes, so the gap is the
        # rounding of the sum over the 96^d nodes and of the at most 10d + 60 operations of a
        # node, with the scale of the point-by-point sum: rtol 1.1e-13 and 2.3e-12 at d = 1, 2
        # in Float64, measured 2.0e-15 and 1.3e-14; 5.9e-5 and 1.2e-3 in Float32, measured
        # 1.7e-6 and 1.5e-5.
        _, _, scale = pullback_sum(problem, M, 96, T(0.9), zero(T), T(2e-3), q, q̇)
        rtol = sum_roundoff(T, 96^d + 10d + 60, scale, L_closed)
        @test L ≈ L_closed rtol=rtol
        # must fail: the closed form without the inertia of the warp entries, 4.2e-2 and 3.2e-3
        # of L away at d = 1, 2
        @test !isapprox(L, L_closed - inertia_term; rtol)
        assert_no_upcast(L, T)
    end

    @testset "the map fixes the sides, is monotone and inverts, $T" for T in (Float64, Float32)
        a, b = T(0.5), T(0.5 + 2π)
        problem = SeparableLagrangianPDEProblem(; xspan = ((a, b),),
            timespan = (zero(T), one(T)), timestep = T(0.1), x_boundary = Dirichlet())
        scale = max(abs(a), abs(b))
        points = range(a, b; length = 1001)
        # a centre next to a side and one outside the box
        for centre in (a + T(0.05), b + T(0.5))
            q = T[centre, 3, 0.4, -0.2]
            ansatz = ZoomComposedAnsatz(q, zero(q); nq = 16, width = T(0.9))
            @test abs(zoom_map(problem, ansatz, q, 1, a)[1] - a) ≤ 4 * eps(T) * scale
            @test abs(zoom_map(problem, ansatz, q, 1, b)[1] - b) ≤ 4 * eps(T) * scale
            nodes = [a + (2i - 1) * (b - a) / 32 for i in 1:16]
            @test all(ξ -> zoom_map(problem, ansatz, q, 1, ξ)[2] > 0, nodes)
            @test all(ξ -> zoom_map(problem, ansatz, q, 1, ξ)[2] > 0, points)
            round_trip = map(points) do x
                abs(zoom_map(
                    problem, ansatz, q, 1, zoom_inverse(problem, ansatz, q, 1, x))[1] - x)
            end
            @test maximum(round_trip) ≤ 8 * eps(T) * scale
            # the field against its sine series on the shifted box, at the reference point of
            # the inverse: the gap is the rounding of the series, measured at 0.03 of the bound
            series(ξ) = sum(Float64(q[2 + k]) * sqrt(2 / Float64(b - a)) *
                            sin(k * π * (Float64(ξ) - Float64(a)) / Float64(b - a))
            for k in 1:2)
            field_gap = map(points[1:50:end]) do x
                abs(zoom_field(problem, ansatz, q, (x,)) -
                    series(zoom_inverse(problem, ansatz, q, 1, x)))
            end
            @test maximum(field_gap) ≤ 8 * eps(T) * scale
            assert_no_upcast(zoom_field(problem, ansatz, q, (T(3),)), T)
            assert_no_upcast(zoom_map(problem, ansatz, q, 1, a)[2], T)
            assert_no_upcast(zoom_inverse(problem, ansatz, q, 1, b), T)
        end
        q = T[2, 3, 0.4, -0.2]
        ansatz = ZoomComposedAnsatz(q, zero(q); nq = 16, width = T(0.9))
        @test_throws r"^ArgumentError: x must lie in the box, got" zoom_field(
            problem, ansatz, q, (b + 1,))
        for (j, value) in Iterators.product(1:2, (T(NaN), T(Inf), -T(Inf)))
            bad = copy(q)
            bad[j] = value
            @test_throws r"^ArgumentError: the warp entries must be finite, got" zoom_field(
                problem, ansatz, bad, (T(3),))
            @test_throws r"^ArgumentError: the warp entries must be finite, got" zoom_inverse(
                problem, ansatz, bad, 1, T(3))
        end
        # The first and second derivatives of the warp in β at β = +0 and -0, where the logistic
        # switches form, against central differences of the warp in Float64, whose error is
        # `O(δ²)` and `eps |x| / δ` (first) or `eps |x| / δ²` (second), relative to the
        # derivative: about 1e-10 and 2e-6 here, measured 2e-11 and 3.3e-6. The Float32
        # derivatives carry the rounding of the warp: measured 4e-8 and 3.2e-6. A derivative of
        # the wrong sign at -0 is off by 2.
        problem64 = SeparableLagrangianPDEProblem(; xspan = ((0.5, 0.5 + 2π),),
            timespan = (0.0, 1.0), timestep = 0.1, x_boundary = Dirichlet())
        x(β) = zoom_map(problem, ansatz, [T(2), β, T(0.4), T(-0.2)], 1, T(2.5))[1]
        x64(β) = zoom_map(problem64, ansatz, [2.0, β, 0.4, -0.2], 1, Float64(T(2.5)))[1]
        first_fd = (x64(1e-5) - x64(-1e-5)) / 2e-5
        second_fd = (x64(1e-4) - 2x64(0.0) + x64(-1e-4)) / 1e-8
        for β₀ in (zero(T), -zero(T))
            @test ForwardDiff.derivative(x, β₀) ≈ first_fd rtol=1e-6
            @test ForwardDiff.derivative(β -> ForwardDiff.derivative(x, β), β₀) ≈ second_fd rtol=3e-5
        end
    end

    @testset "a large zoom parameter β, $T" for T in (Float64, Float32)
        problem = problem_1d(T; steps = 1)
        for β₁ in (T === Float64 ? (-1000, 1000) : (-100, 100))
            q₀, q̇₀ = copy(START_1D[1]), START_1D[2]
            q₀[2] = β₁
            ansatz = ansatz_1d(T, (q₀, q̇₀))
            @test all(isfinite, zoom_mass_matrix(problem, ansatz, T.(q₀)))
            result = integrate(problem, ansatz)
            @test result.converged
            assert_no_upcast(typed_fields(result), T)
        end
    end

    @testset "the gauge of the zoom and the rigid-shift control, $T" for T in (Float64, Float32)
        problem = problem_1d(T)
        q = T.(START_1D[1])
        ansatz = ansatz_1d(T)
        ξ = [(2i - 1) * T(2π) / 192 for i in 1:96]
        points = [zoom_map(problem, ansatz, q, 1, ξi)[1] for ξi in ξ]
        field(p) = [zoom_field(problem, ansatz, p, (x,)) for x in points]
        J_u = zeros(T, 96, length(q))
        for j in eachindex(q)
            δ = cbrt(eps(T)) * max(1, abs(q[j]))
            e = zero(q)
            e[j] = δ
            J_u[:, j] = (field(q .+ e) .- field(q .- e)) ./ (2δ)
        end
        audit = gauge_nullity_audit(J_u)
        @test audit.nullity == 0
        # A null direction shows as a normalised singular value at the error of the differences:
        # `δ² |∂³u| / 6`, with `|∂³u| / |∂u| ≈ 1 / w²` for the width `w = 0.2` of the packet, plus
        # `eps(T) / δ`, at the largest step `δ` of a warp entry, carried to the spectrum by
        # `√(2 · 96)` for the two columns that are not linear in the state: 1.4e-8 in Float64
        # and 9.4e-3 in Float32. Measured 2.05e-2 in both.
        δ_warp = cbrt(eps(T)) * maximum(abs, q[1:2])
        resolution = sqrt(2 * 96) * (δ_warp^2 / (6 * T(0.2)^2) + eps(T) / δ_warp)
        @test audit.normalized_spectrum[end] > resolution
        # must fail: the column of the centre once more, with twice its step, a null direction
        # at the error of the differences, measured 3.7e-9 in Float64 and 2.4e-3 in Float32
        δ = 2 * cbrt(eps(T)) * max(1, abs(q[1]))
        e = zero(q)
        e[1] = δ
        twice = hcat(J_u, (field(q .+ e) .- field(q .- e)) ./ (2δ))
        @test !(gauge_nullity_audit(twice).normalized_spectrum[end] > resolution)
        # The periodic Fourier basis of K = 4 modes with a rigid shift: the shift's tangent
        # `-U_ξ` lies in the span of the basis, so the tangent matrix has one null direction.
        L, K, Nq = T(2π), 4, 64
        nodes = [(i - 1) * L / Nq for i in 1:Nq]
        Φ = zeros(T, Nq, 2K + 1)
        dΦ = zeros(T, Nq, 2K + 1)
        Φ[:, 1] .= 1 / sqrt(L)
        for k in 1:K, i in 1:Nq

            θ = 2π * k * nodes[i] / L
            Φ[i, 2k] = sqrt(2 / L) * cos(θ)
            dΦ[i, 2k] = -sqrt(2 / L) * (2π * k / L) * sin(θ)
            Φ[i, 2k + 1] = sqrt(2 / L) * sin(θ)
            dΦ[i, 2k + 1] = sqrt(2 / L) * (2π * k / L) * cos(θ)
        end
        coefficients = T[0.3 / k for k in 1:(2K + 1)]
        tangent = hcat(-dΦ * coefficients, Φ)
        @test !legendre_nondegeneracy((L / Nq) .* (tangent' * tangent)).nondegenerate
        @test gauge_nullity_audit(tangent).nullity == 1
    end

    @testset "the inertia at zero amplitude, $T" for T in (Float64, Float32)
        problem = problem_1d(T; steps = 3)
        q₀ = copy(START_1D[1])
        q₀[3:end] .= 0
        q̇₀ = START_1D[2]
        bare = ansatz_1d(T, (q₀, q̇₀); inertia = 0)
        held = ansatz_1d(T, (q₀, q̇₀))
        M_bare = zoom_mass_matrix(problem, bare, T.(q₀))
        M_held = zoom_mass_matrix(problem, held, T.(q₀))
        assert_no_upcast(M_held, T)
        # With the field zero the warp rows of the kinetic energy vanish: the bare matrix is
        # singular, and the held one is `inertia I₂ ⊕ M_C`, whose smallest singular value is the
        # inertia 2e-3 (that of `M_C` is 0.44). The computed singular values carry the backward
        # error of the SVD, at most `n eps(T) ‖M‖₂`: 3.3e-15 in Float64, 1.8e-6 in Float32.
        # Measured 0 and a gap of 0 in Float64, 0 and 2.3e-10 in Float32.
        n = size(M_held, 1)
        tol_bare = n * eps(T) * opnorm(M_bare)
        tol_held = n * eps(T) * opnorm(M_held)
        @test minimum(svdvals(M_bare)) ≤ tol_bare
        @test minimum(svdvals(M_held)) ≈ T(2e-3) atol=tol_held
        # must fail: the held matrix is not singular, and the inertia 1e-3 misses 2e-3
        @test !(minimum(svdvals(M_held)) ≤ tol_bare)
        M_half = zoom_mass_matrix(problem, ansatz_1d(T, (q₀, q̇₀); inertia = T(1e-3)), T.(q₀))
        @test !isapprox(minimum(svdvals(M_half)), T(2e-3); atol = tol_held)
        @test_throws r"^ArgumentError: integrate: the mass matrix at the start is degenerate" integrate(
            problem, bare)
        result = integrate(problem, held)
        @test result.converged
        @test result.q[:, end] != result.q[:, 1]
        # one mode in one dimension, n = 3
        one_mode = ZoomComposedAnsatz(T[C0_1D, 1.8, 0.5], T[1, 0, 0.1]; nq = 8,
            width = T(0.9), inertia = T(2e-3))
        result = integrate(problem, one_mode)
        @test result.converged
        @test size(result.q) == (3, 4)
        @test result.q[:, end] != result.q[:, 1]
        assert_no_upcast(typed_fields(result), T)
    end

    @testset "the 1+1D radiating packet, $T" for T in (Float64, Float32)
        problem = problem_1d(T)
        ansatz = ansatz_1d(T)
        result = runs_1d[T]
        @test length(result.times) == 36
        @test result.converged
        @test result.q[:, 1] == T.(START_1D[1])
        @test result.q[:, 2] != result.q[:, 1]
        @test all(result.residual .≤ 8 * eps(T) .+ result.bound)
        # The energy error of the midpoint rule is of second order: against the run of 70 steps
        # of h / 2 it shows order 1.95 in Float64 and 1.93 in Float32. Must fail: the final
        # error, which the truncation of the ansatz dominates, shows order 0.01 (0.0848 and
        # 0.0843).
        half = integrate(problem_1d(T; steps = 70, h = 0.02), ansatz)
        @test half.converged
        @test second_order(maximum(energy_error(problem, ansatz, result)),
            maximum(energy_error(problem, ansatz, half)))
        error = final_error(problem, ansatz, result, REFERENCE_1D)
        @test !second_order(error, final_error(problem, ansatz, half, REFERENCE_1D))
        @test all(isfinite, result.cond_M)
        # The conditioning of the pullback mass matrix follows the trajectory and has no
        # a-priori bound. Regression bound 1.15e3, the geometric mean of the measured 842 and
        # the 1573 at the start of the same data with a tenth of the inertia, which must fail.
        @test maximum(result.cond_M) < 1.15e3
        weak = zoom_mass_matrix(problem, ansatz_1d(T; inertia = T(2e-4)), T.(START_1D[1]))
        @test !(vftt_cond(weak) < 1.15e3)
        # The projection error of the ansatz has no a-priori bound. Regression bound 0.12, near
        # the geometric mean 0.119 of the measured 0.0848 and the 0.166 of the state one step
        # early, which must fail.
        @test error < 0.12
        @test !(final_error(problem, ansatz, result, REFERENCE_1D; column = 35) < 0.12)
        # measured 7.9e-6, and 7.3e-5 with a single Newton step allowed per solve: the bound
        # lies between the two
        @test trace_deviation(result.energy, runs_1d[Float64].energy) < 3e-5
        @test all(isfinite, result.R_perp)
        @test all(≥(0), result.R_perp)
        @test length(result.R_perp) == 36
        assert_no_upcast(typed_fields(result), T)
        @test result.converged isa Bool
        if T === Float64
            # The defect of a symplectic step is the error of the audit's differences, of order
            # δ⁴ in truncation and 1/δ in rounding: measured 5.1e-8, 1.1e-10 and 9.0e-10 at
            # δ = 1e-3, 1e-4 and 1e-5. At δ = 1e-4 it is the rounding of the solves, which has
            # no a-priori bound. Regression bound 1e-9, near the geometric mean 1.05e-9 of the
            # measured 1.1e-10 and the defect 1e-8 of the step with its momentum scaled by
            # 1 + 1e-8, which must fail.
            audit = step_audit(problem, ansatz, result, 1e-4)
            @test audit.defect < 1e-9
            @test !(conformal_defect(audit.DPhi, 1e-8) < 1e-9)
        end
    end

    @testset "the 2+1D trapped pulse, $T" for T in (Float64, Float32)
        problem = problem_2d(T)
        ansatz = ansatz_2d(T)
        result = runs_2d[T]
        @test length(result.times) == 26
        @test result.converged
        @test result.q[:, 2] != result.q[:, 1]
        @test all(result.residual .≤ 8 * eps(T) .+ result.bound)
        # The second order of the energy error, on the first 10 steps against 20 steps of
        # h / 2: order 1.98 in Float64 and 1.90 in Float32. Must fail: the error of the field at
        # t = 0.4, which the truncation of the ansatz dominates, shows order 0.00 (0.1241 and
        # 0.1242).
        half = integrate(problem_2d(T; steps = 20, h = 0.02), ansatz)
        @test half.converged
        @test second_order(maximum(energy_error(problem, ansatz, result)[1:11]),
            maximum(energy_error(problem, ansatz, half)))
        @test !second_order(
            final_error(problem, ansatz, result, REFERENCE_2D_WINDOW; column = 11),
            final_error(problem, ansatz, half, REFERENCE_2D_WINDOW))
        @test all(isfinite, result.cond_M)
        # No a-priori bound, as in 1+1D. Regression bound 1.9e3, near the geometric mean 1889
        # of the measured 718 and the 4969 at the start of the same data with a tenth of the
        # inertia, which must fail.
        @test maximum(result.cond_M) < 1.9e3
        weak = zoom_mass_matrix(problem, ansatz_2d(T; inertia = T(2e-4)), T.(START_2D[1]))
        @test !(vftt_cond(weak) < 1.9e3)
        # Regression bound 0.19, near the geometric mean 0.190 of the measured 0.1803 and the
        # 0.2003 of the state one step early, which must fail.
        @test final_error(problem, ansatz, result, REFERENCE_2D) < 0.19
        @test !(final_error(problem, ansatz, result, REFERENCE_2D; column = 25) < 0.19)
        # measured 3.5e-6, and 1.2e-4 with a single Newton step allowed per solve: the bound
        # lies between the two
        @test trace_deviation(result.energy, runs_2d[Float64].energy) < 3e-5
        @test all(isfinite, result.R_perp)
        @test all(≥(0), result.R_perp)
        assert_no_upcast(typed_fields(result), T)
        if T === Float64
            # The regression bound of 1+1D: measured 5.9e-11; the momentum scaled by 1 + 1e-8
            # must fail.
            audit = step_audit(problem, ansatz, result, 1e-4)
            @test audit.defect < 1e-9
            @test !(conformal_defect(audit.DPhi, 1e-8) < 1e-9)
        end
    end

    # The differences run in Float64 at the last state of the run of each precision.
    @testset "R_perp against finite differences of the field, $T" for T in (Float64, Float32)
        problem = problem_1d(Float64)
        ansatz = ansatz_1d(Float64)
        result = runs_1d[T]
        h = timestep(problem)
        q_n, q_next = Float64.(result.q[:, end - 1]), Float64.(result.q[:, end])
        q = (q_n .+ q_next) ./ 2
        q̇ = (q_next .- q_n) ./ h
        (; c, m, β) = parameters(problem)
        ξ = [(2i - 1) * 2π / 192 for i in 1:96]
        points = [zoom_map(problem, ansatz, q, 1, ξi)[1] for ξi in ξ]
        weights = [2π / 96 * zoom_map(problem, ansatz, q, 1, ξi)[2] for ξi in ξ]
        u(p, x) = zoom_field(problem, ansatz, p, (x,))
        δx, δs = 3e-4, 3e-4
        a_pde = map(points) do x
            c^2 * (u(q, x + δx) - 2u(q, x) + u(q, x - δx)) / δx^2 - m^2 * u(q, x) -
            β * u(q, x)^3
        end
        a_curv = [(u(q .+ δs .* q̇, x) - 2u(q, x) + u(q .- δs .* q̇, x)) / δs^2
                  for x in points]
        J_u = zeros(96, length(q))
        for j in eachindex(q)
            δ = 1e-6 * max(1, abs(q[j]))
            e = zero(q)
            e[j] = δ
            J_u[:, j] = [(u(q .+ e, x) - u(q .- e, x)) / (2δ) for x in points]
        end
        R = normal_manifold_residual(a_pde, a_curv, J_u, weights).residual
        # The differences are of second order in δ: the gap to `R_perp` measured 7.7e-3, 6.9e-4,
        # 7.7e-5 and 7.0e-6 at δ = 1e-2, 3e-3, 1e-3 and 3e-4 at the Float64 state, and 2.2e-6 at
        # δ = 3e-4 at the Float32 state.
        @test result.R_perp[end] ≈ R rtol=5e-5
        assert_no_upcast(result.R_perp[end], T)
    end

    # The differences run in Float64 at the last state of the run of each precision.
    @testset "R_perp against finite differences of the field, with the trap, $T" for T in (
        Float64, Float32)
        problem = problem_2d(Float64)
        ansatz = ansatz_2d(Float64)
        result = runs_2d[T]
        h = timestep(problem)
        q_n, q_next = Float64.(result.q[:, end - 1]), Float64.(result.q[:, end])
        q = (q_n .+ q_next) ./ 2
        q̇ = (q_next .- q_n) ./ h
        (; c, m, β, trap) = parameters(problem)
        ξ = [(2i - 1) * 2π / 56 for i in 1:28]
        X = [zoom_map(problem, ansatz, q, 1, ξi) for ξi in ξ]
        Y = [zoom_map(problem, ansatz, q, 2, ξi) for ξi in ξ]
        points = [(X[i][1], Y[j][1]) for i in 1:28, j in 1:28]
        weights = [(2π / 28)^2 * X[i][2] * Y[j][2] for i in 1:28, j in 1:28]
        u(p, x) = zoom_field(problem, ansatz, p, x)
        V(x) = m^2 + sum(trap[μ]^2 * (x[μ] - π)^2 - c * trap[μ] for μ in 1:2)
        δx, δs = 3e-4, 3e-4
        a_pde = map(points) do x
            uxx = (u(q, (x[1] + δx, x[2])) - 2u(q, x) + u(q, (x[1] - δx, x[2]))) / δx^2
            uyy = (u(q, (x[1], x[2] + δx)) - 2u(q, x) + u(q, (x[1], x[2] - δx))) / δx^2
            c^2 * (uxx + uyy) - V(x) * u(q, x) - β * u(q, x)^3
        end
        a_curv = [(u(q .+ δs .* q̇, x) - 2u(q, x) + u(q .- δs .* q̇, x)) / δs^2
                  for x in points]
        J_u = zeros(28^2, length(q))
        for j in eachindex(q)
            δ = 1e-6 * max(1, abs(q[j]))
            e = zero(q)
            e[j] = δ
            J_u[:, j] = vec([(u(q .+ e, x) - u(q .- e, x)) / (2δ) for x in points])
        end
        R = normal_manifold_residual(vec(a_pde), vec(a_curv), J_u, vec(weights)).residual
        # The 1+1D bound of the differences: the gap measured 3.8e-6 at the Float64 state and
        # 5.5e-6 at the Float32 state; without the shift `- c ω` of the trap, R_perp is off by 0.17.
        @test result.R_perp[end] ≈ R rtol=5e-5
        assert_no_upcast(result.R_perp[end], T)
    end

    @testset "the records with their conditions" begin
        # A record of a 2+1D run leaves out the symplecticity defect, NaN: its audit takes 4·2n
        # steps, 424 for the zoom, whose defect the testset of its run asserts.
        records = NamedTuple[]
        h = 0.04
        for (d, problem, result, ansatz, reference) in (
            (1, problem_1d(Float64), runs_1d[Float64], ansatz_1d(Float64), REFERENCE_1D),
            (2, problem_2d(Float64), runs_2d[Float64], ansatz_2d(Float64), REFERENCE_2D))
            push!(records,
                (label = "zoom, d = $d", dof = size(result.q, 1),
                    error = final_error(problem, ansatz, result, reference),
                    rel_dE = maximum(energy_error(problem, ansatz, result)),
                    cond_M = maximum(result.cond_M), R_perp = maximum(result.R_perp),
                    symp_defect = d == 1 ?
                                  step_audit(problem, ansatz, result, 1e-4).defect :
                                  NaN))
        end
        # The static sine series: the same ansatz at zoom_max = 0 with no warp rate. The energy
        # error is of second order against the run at h / 2, over the whole run at d = 1 and
        # over the first 10 steps at d = 2: order 1.99, 1.99 and 1.99 at d = 1, M = 12; M = 14;
        # d = 2, M = 8; the field error, which the truncation of the series dominates, shows
        # order 0.00 and must fail. The final error has no a-priori bound: each regression bound
        # lies near the geometric mean of the measured error and that of the state one step
        # early, which must fail: 0.281 and 0.319 with the bound 0.3; 0.207 and 0.261 with
        # 0.23; 0.3604 and 0.3690 with 0.365.
        for (d, M, error_bound) in ((1, 12, 0.3), (1, 14, 0.23), (2, 8, 0.365))
            problem = d == 1 ? problem_1d(Float64) : problem_2d(Float64)
            α₀ = d == 1 ? (C0_1D, 1.8) : (C0_2D, 1.8, π, 1.2)
            q₀, q̇₀ = start_state(d, M, d == 1 ? 96 : 28; α₀, α̇₀ = map(_ -> 0.0, α₀),
                zoom_max = 0)
            ansatz = ZoomComposedAnsatz(q₀, q̇₀; nq = d == 1 ? 96 : 28, width = 0.9,
                zoom_max = 0, inertia = 2e-3)
            result = integrate(problem, ansatz)
            @test result.converged
            @test all(result.residual .≤ 8 * eps() .+ result.bound)
            rel_dE = maximum(energy_error(problem, ansatz, result))
            reference = d == 1 ? REFERENCE_1D : REFERENCE_2D
            error = final_error(problem, ansatz, result, reference)
            half = d == 1 ? integrate(problem_1d(Float64; steps = 70, h = 0.02), ansatz) :
                   integrate(problem_2d(Float64; steps = 20, h = 0.02), ansatz)
            @test half.converged
            window = d == 1 ? length(result.times) : 11
            @test second_order(maximum(energy_error(problem, ansatz, result)[1:window]),
                maximum(energy_error(problem, ansatz, half)))
            field_errors = d == 1 ?
                           (error, final_error(problem, ansatz, half, reference)) :
                           (
                final_error(problem, ansatz, result, REFERENCE_2D_WINDOW;
                    column = 11),
                final_error(problem, ansatz, half, REFERENCE_2D_WINDOW))
            @test !second_order(field_errors...)
            @test error < error_bound
            @test !(final_error(problem, ansatz, result, reference;
                column = length(result.times) - 1) < error_bound)
            @test all(isfinite, result.R_perp)
            push!(records,
                (label = "static sine, d = $d, M = $M", dof = M^d, error, rel_dE,
                    cond_M = maximum(result.cond_M), R_perp = maximum(result.R_perp),
                    symp_defect = d == 1 ?
                                  step_audit(problem, ansatz, result, 1e-4).defect :
                                  NaN))
        end
        # the 3-DOF Gaussian control on the periodic twin of the 1+1D problem
        periodic = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
            timespan = (0.0, 35 * h), timestep = h, c = 1, m = sqrt(0.15), β = 0.75)
        gaussian = VariationalFTTAnsatz([0.85, π - 0.7, 0.2 / sqrt(2)], [0, 1, 0]; nq = 96)
        result = integrate(periodic, gaussian)
        @test result.converged
        xs, U = REFERENCE_1D
        gaussian_error(r, column) = norm(
            [vftt_field(periodic, gaussian, r.q[:, column], (x,)) for x in xs] .- U) /
                                    norm(U)
        error = gaussian_error(result, 36)
        # The energy error is of second order against 70 steps of h / 2 (order 1.88); the final
        # error, which the single Gaussian dominates, shows order 0.00 and must fail (0.3084 and
        # 0.3085). The final error has no a-priori bound: regression bound 0.33, near the
        # geometric mean 0.327 of the measured 0.308 and the 0.347 of the state one step early,
        # which must fail.
        half = integrate(
            SeparableLagrangianPDEProblem(;
                xspan = ((0.0, 2π),), timespan = (0.0, 70 * h / 2),
                timestep = h / 2, c = 1, m = sqrt(0.15), β = 0.75),
            gaussian)
        @test half.converged
        @test second_order(maximum(energy_error(periodic, gaussian, result)),
            maximum(energy_error(periodic, gaussian, half)))
        @test !second_order(error, gaussian_error(half, 71))
        @test error < 0.33
        @test !(gaussian_error(result, 35) < 0.33)
        push!(records,
            (label = "Gaussian, R = 1", dof = 3, error,
                rel_dE = maximum(energy_error(periodic, gaussian, result)),
                cond_M = maximum(result.cond_M), R_perp = NaN,
                symp_defect = symplecticity_defect(
                    (q, p) -> vftt_step(periodic, gaussian, q, p), result.q[:, 1],
                    result.p[:, 1]; eps_fd = 1e-4).defect))
        summary = pareto_frontier_summary(records)
        @test length(summary.rows) == length(records) == 6
        @test all(r -> isfinite(r.error) && isfinite(r.rel_dE) && isfinite(r.cond_M), records)
    end

    @testset "the four refusals of the ansatz–problem match, $T" for T in (Float64, Float32)
        box(d) = ntuple(_ -> (zero(T), one(T)), d)
        kw = (; timespan = (zero(T), T(0.03)), timestep = T(0.015))
        vftt = VariationalFTTAnsatz([0.6, 0.25, 0.45, 0.16, 0.16], [0, 0.7, 0.15, 0, 0])
        dirichlet = SeparableLagrangianPDEProblem(; xspan = box(2), kw...,
            x_boundary = Dirichlet())
        trapped = SeparableLagrangianPDEProblem(; xspan = box(2), kw..., trap = (0, 4))
        zoom = ZoomComposedAnsatz(T[0.4, 1, 0.5, 0.2], T[0, 0, 0.1, 0]; nq = 8, width = T(0.3))
        periodic = SeparableLagrangianPDEProblem(; xspan = box(1), kw...)
        zoom_3d = ZoomComposedAnsatz(T[0.5, 1, 0.5, 1, 0.5, 1, 0.3], zeros(T, 7); nq = 2,
            width = T(0.3))
        cube = SeparableLagrangianPDEProblem(; xspan = box(3), kw..., x_boundary = Dirichlet())
        # `integrate` and every helper that takes the problem refuse the mismatch
        q, q̇ = T[0.6, 0.25, 0.45, 0.16, 0.16], T[0, 0.7, 0.15, 0, 0]
        x = (T(0.5), T(0.5))
        vftt_calls(problem) = (() -> integrate(problem, vftt),
            () -> vftt_lagrangian(problem, vftt, q, q̇), () -> vftt_mass_matrix(problem, vftt, q),
            () -> vftt_step(problem, vftt, q, q̇), () -> vftt_field(problem, vftt, q, x))
        zoom_calls(problem, ansatz) = (() -> integrate(problem, ansatz),
            () -> zoom_lagrangian(problem, ansatz, ansatz.q₀, ansatz.q̇₀),
            () -> zoom_mass_matrix(problem, ansatz, ansatz.q₀),
            () -> zoom_step(problem, ansatz, ansatz.q₀, ansatz.q̇₀),
            () -> zoom_map(problem, ansatz, ansatz.q₀, 1, T(0.5)),
            () -> zoom_inverse(problem, ansatz, ansatz.q₀, 1, T(0.5)),
            () -> zoom_field(problem, ansatz, ansatz.q₀, ntuple(_ -> T(0.5), length(xspan(problem)))))
        for f in vftt_calls(dirichlet)
            @test_throws r"^ArgumentError: VariationalFTTAnsatz takes a Periodic\(\) box, got Dirichlet\(\)" f()
        end
        for f in vftt_calls(trapped)
            @test_throws r"^ArgumentError: VariationalFTTAnsatz takes no trap, got trap = \(0\.0f?0?, 4\.0f?0?\)" f()
        end
        for f in zoom_calls(periodic, zoom)
            @test_throws r"^ArgumentError: ZoomComposedAnsatz takes a Dirichlet\(\) box, got Periodic\(\)" f()
        end
        for f in zoom_calls(cube, zoom_3d)
            @test_throws r"^ArgumentError: ZoomComposedAnsatz takes a box of one or two dimensions, got 3" f()
        end
    end

    @testset "the guards" begin
        q, q̇ = START_1D
        dm(pattern, f) = @test_throws pattern f()
        # The ansatz.
        dm(r"^ArgumentError: ZoomComposedAnsatz: the state must be non-empty",
            () -> ZoomComposedAnsatz(Float64[], Float64[]; nq = 8, width = 0.9))
        dm(
            r"^DimensionMismatch: ZoomComposedAnsatz: q̇₀ has length 11 and q₀ has length 12",
            () -> ZoomComposedAnsatz(q, q̇[1:11]; nq = 96, width = 0.9))
        dm(r"^ArgumentError: ZoomComposedAnsatz: Bool entries are not supported",
            () -> ZoomComposedAnsatz(Any[true; q[2:end]], q̇; nq = 96, width = 0.9))
        dm(
            r"^ArgumentError: ZoomComposedAnsatz: expected real numeric entries, got String",
            () -> ZoomComposedAnsatz(Any["a"; q[2:end]], q̇; nq = 96, width = 0.9))
        dm(
            r"^ArgumentError: ZoomComposedAnsatz: expected real numeric entries, got element type ComplexF64",
            () -> ZoomComposedAnsatz(complex.(q), q̇; nq = 96, width = 0.9))
        dm(r"^ArgumentError: ZoomComposedAnsatz: q₀ must contain only finite entries",
            () -> ZoomComposedAnsatz([NaN; q[2:end]], q̇; nq = 96, width = 0.9))
        dm(r"^ArgumentError: ZoomComposedAnsatz: q̇₀ must contain only finite entries",
            () -> ZoomComposedAnsatz(q, [q̇[1:11]; Inf]; nq = 96, width = 0.9))
        dm(r"^ArgumentError: ZoomComposedAnsatz: nq must be at least 2, got 1",
            () -> ZoomComposedAnsatz(q, q̇; nq = 1, width = 0.9))
        for (width, pattern) in (
            (0, r"^ArgumentError: ZoomComposedAnsatz: width must be positive, got 0\.0"),
            (-0.5,
            r"^ArgumentError: ZoomComposedAnsatz: width must be finite and non-negative, got -0\.5"),
            (Inf,
            r"^ArgumentError: ZoomComposedAnsatz: width must be finite and non-negative, got Inf"),
            (NaN,
            r"^ArgumentError: ZoomComposedAnsatz: width must be finite and non-negative, got NaN"),
            (true,
            r"^ArgumentError: ZoomComposedAnsatz: width must be a real number, not a Bool"),
            ("1",
            r"^ArgumentError: ZoomComposedAnsatz: width must be a real number, got String"))
            dm(pattern, () -> ZoomComposedAnsatz(q, q̇; nq = 96, width))
        end
        for (zoom_max, pattern) in (
            (1,
            r"^ArgumentError: ZoomComposedAnsatz: zoom_max must lie in \[0, 1\), got 1\.0"),
            (1.5,
            r"^ArgumentError: ZoomComposedAnsatz: zoom_max must lie in \[0, 1\), got 1\.5"),
            (-0.1,
            r"^ArgumentError: ZoomComposedAnsatz: zoom_max must be finite and non-negative, got -0\.1"),
            (NaN,
            r"^ArgumentError: ZoomComposedAnsatz: zoom_max must be finite and non-negative, got NaN"),
            (false,
            r"^ArgumentError: ZoomComposedAnsatz: zoom_max must be a real number, not a Bool"))
            dm(pattern, () -> ZoomComposedAnsatz(q, q̇; nq = 96, width = 0.9, zoom_max))
        end
        for (inertia, pattern) in (
            (-1e-4,
            r"^ArgumentError: ZoomComposedAnsatz: inertia must be finite and non-negative, got -0\.0001"),
            (NaN,
            r"^ArgumentError: ZoomComposedAnsatz: inertia must be finite and non-negative, got NaN"),
            (Inf,
            r"^ArgumentError: ZoomComposedAnsatz: inertia must be finite and non-negative, got Inf"),
            (true,
            r"^ArgumentError: ZoomComposedAnsatz: inertia must be a real number, not a Bool"))
            dm(pattern, () -> ZoomComposedAnsatz(q, q̇; nq = 96, width = 0.9, inertia))
        end
        # The start, where the dimension of the box is known.
        problem = problem_1d(Float64; steps = 1)
        dm(
            r"^DimensionMismatch: a state on a 1-dimensional box has 2d \+ M\^d entries for an integer M ≥ 1, got 2",
            () -> integrate(problem, ZoomComposedAnsatz(q[1:2], q̇[1:2]; nq = 8, width = 0.9)))
        square = problem_2d(Float64; steps = 1)
        dm(
            r"^DimensionMismatch: a state on a 2-dimensional box has 2d \+ M\^d entries for an integer M ≥ 1, got 9",
            () -> integrate(square,
                ZoomComposedAnsatz(START_2D[1][1:9], START_2D[2][1:9];
                    nq = 8, width = 0.9)))
        dm(
            r"^ArgumentError: integrate: nq must exceed the number of modes per axis M = 10, got 10",
            () -> integrate(problem, ZoomComposedAnsatz(q, q̇; nq = 10, width = 0.9)))
        # Float32 starts that overflow: an amplitude, a trap, an entry, a width, an inertia, and a
        # zoom_max that rounds to 1.
        problem32 = SeparableLagrangianPDEProblem(; xspan = ((0.0f0, Float32(2π)),),
            timespan = (0.0f0, 0.04f0), timestep = 0.04f0, β = 1, x_boundary = Dirichlet())
        dm(
            r"^ArgumentError: integrate: the action, the energy or the mass matrix is not finite at the start",
            () -> integrate(problem32,
                ZoomComposedAnsatz([q[1:2]; 1e10; q[4:end]], q̇; nq = 96, width = 0.9)))
        trapped32 = SeparableLagrangianPDEProblem(;
            xspan = ((0.0f0, 1.0f0), (0.0f0, 1.0f0)),
            timespan = (0.0f0, 0.04f0), timestep = 0.04f0, x_boundary = Dirichlet(),
            trap = (0, 1e20))
        dm(
            r"^ArgumentError: integrate: the action, the energy or the mass matrix is not finite at the start",
            () -> integrate(trapped32,
                ZoomComposedAnsatz(Float32[0.5, 1, 0.5, 1, 0.3], zeros(Float32, 5); nq = 4,
                    width = 0.3f0)))
        dm(r"^ArgumentError: integrate: q₀ must contain only finite entries",
            () -> integrate(problem32,
                ZoomComposedAnsatz([q[1:2]; 1e300; q[4:end]], q̇; nq = 96, width = 0.9)))
        dm(r"^ArgumentError: integrate: q̇₀ must contain only finite entries",
            () -> integrate(problem32,
                ZoomComposedAnsatz(q, [q̇[1:2]; 1e300; q̇[4:end]]; nq = 96, width = 0.9)))
        dm(
            r"^ArgumentError: integrate: width must be finite and positive in Float32, got Inf",
            () -> integrate(problem32, ZoomComposedAnsatz(q, q̇; nq = 96, width = 1e40)))
        dm(
            r"^ArgumentError: integrate: width must be finite and positive in Float32, got 0\.0",
            () -> integrate(problem32, ZoomComposedAnsatz(q, q̇; nq = 96, width = 1e-50)))
        dm(r"^ArgumentError: integrate: zoom_max must lie below 1 in Float32, got 1\.0",
            () -> integrate(problem32,
                ZoomComposedAnsatz(q, q̇; nq = 96, width = 0.9, zoom_max = 0.99999999)))
        dm(r"^ArgumentError: integrate: inertia must be finite in Float32, got Inf",
            () -> integrate(problem32,
                ZoomComposedAnsatz(q, q̇; nq = 96, width = 0.9, inertia = 1e40)))
        big_problem = SeparableLagrangianPDEProblem(; xspan = ((big"0.0", big"6.0"),),
            timespan = (big"0.0", big"0.04"), timestep = big"0.04", x_boundary = Dirichlet())
        dm(
            r"^ArgumentError: legendre_nondegeneracy: element type BigFloat is not supported",
            () -> integrate(big_problem, ZoomComposedAnsatz(q, q̇; nq = 96, width = 0.9)))
        # The accepted entries: Int and Vector{Any} real entries and an Int32 nq, converted; and
        # the accepted edges nq = M + 1 and zoom_max = 0.95.
        for T in (Float64, Float32)
            problem_T = problem_1d(T; steps = 1)
            for kw in ((; nq = 11), (; nq = 96, zoom_max = T(0.95)))
                result = integrate(problem_T,
                    ZoomComposedAnsatz(T.(q), T.(q̇); width = T(0.9), kw...))
                @test result.converged
                @test result.q[:, end] != result.q[:, 1]
                assert_no_upcast(typed_fields(result), T)
            end
            accepted = ZoomComposedAnsatz([2, 2, 1, 0], Any[1, 0, 0.5, 0]; nq = Int32(8),
                width = 1)
            @test accepted.nq === 8
            @test accepted.q₀ isa Vector{Float64}
            result = integrate(problem_T, accepted)
            @test result.converged
            assert_no_upcast(typed_fields(result), T)
        end
    end

    @testset "the status seam, $T" for T in (Float64, Float32)
        problem = problem_1d(T; steps = 3)
        ansatz = ZoomComposedAnsatz(
            T.(start_state(1, 6, 32; α₀ = (C0_1D, 1.8), α̇₀ = (1.0, 0.0))[1]),
            T.(start_state(1, 6, 32; α₀ = (C0_1D, 1.8), α̇₀ = (1.0, 0.0))[2]);
            nq = 32, width = T(0.9), inertia = T(2e-3))
        reference = integrate(problem, ansatz)
        seam = vftt_run(vftt_step!, problem, ansatz)
        @test length(seam.residual) == 3
        @test seam.converged === reference.converged === true
        for field in (:q, :p, :residual, :bound, :energy, :cond_M, :R_perp)
            @test getfield(seam, field) == getfield(reference, field)
        end
        failed_first = vftt_run(fail_at(1), problem, ansatz)
        @test !failed_first.converged
        for field in (:q, :p, :residual)
            @test getfield(failed_first, field) == getfield(reference, field)
        end
        @test !vftt_run(fail_at(3), problem, ansatz).converged
        # a failed solve of call 2 that leaves a state with one entry not finite: the run goes on,
        # and `R_perp` is `NaN` from the midpoint of that step on
        for (j, value) in ((1, T(Inf)), (2, T(NaN)), (5, T(-Inf)))
            left = vftt_run(problem, ansatz) do stepper, q_n, p_n, guess
                q_next, p_next, residual, success, bound = vftt_step!(stepper, q_n, p_n, guess)
                q_n == reference.q[:, 2] || return q_next, p_next, residual, success, bound
                q_next = copy(q_next)
                q_next[j] = value
                return q_next, p_next, residual, false, bound
            end
            @test !left.converged
            @test left.R_perp[1:2] == reference.R_perp[1:2]
            @test all(isnan, left.R_perp[3:end])
        end
    end

    # The 1+1D data on the box `[0, 2π s]`, with the centre, the width, the centre velocity and `c`
    # multiplied by `s` and `C`, `Ċ` by `√s`: the same field in box units, whose action scales as
    # `s`. The stop of each step scales with it through the round-off bound. At `s = 30` the
    # residual of every step lies above `8 eps(T)`, up to 330 times in Float64 and 21 times in
    # Float32, so `converged` rests on the bound. The solve's own stop does not show here: with
    # its stop at `8 eps(T)` alone, the first solve still ends with SUCCESS on the solver's other
    # tests, after 4 Newton steps in Float64 and 3 in Float32, every step converges, and the
    # states move by 88 eps in Float64 and 8 eps in Float32 relative to their largest entry,
    # round-off that no assertion pins.
    @testset "the stop scales with the action, s = $s, $T" for s in (30, 1 / 30),
        T in (Float64, Float32)

        q₀, q̇₀ = copy(START_1D[1]), copy(START_1D[2])
        q₀[1] *= s
        q̇₀[1] *= s
        q₀[3:end] .*= sqrt(s)
        q̇₀[3:end] .*= sqrt(s)
        problem = problem_1d(T; s)
        ansatz = ZoomComposedAnsatz(T.(q₀), T.(q̇₀); nq = 96, width = T(0.9 * s),
            inertia = T(2e-3))
        result = integrate(problem, ansatz)
        @test result.converged
        @test all(result.residual .≤ 8 * eps(T) .+ result.bound)
        # The energy error is of second order against 70 steps of h / 2: order 1.97 and 1.94 at
        # s = 30, 1.98 and 1.78 at s = 1/30, in Float64 and Float32. Must fail: the final error
        # against the reference in box units, which the truncation of the ansatz dominates,
        # shows order 0.05 and 0.00.
        half = integrate(problem_1d(T; s, steps = 70, h = 0.02), ansatz)
        @test half.converged
        @test second_order(maximum(energy_error(problem, ansatz, result)),
            maximum(energy_error(problem, ansatz, half)))
        xs, U = REFERENCE_1D
        @test !second_order(final_error(problem, ansatz, result, (s .* xs, U)),
            final_error(problem, ansatz, half, (s .* xs, U)))
    end

    @testset "inference, JET and the type, $T" for T in (Float64, Float32)
        problem = problem_1d(T; steps = 2)
        ansatz = ansatz_1d(T)
        q, q̇ = T.(START_1D[1]), T.(START_1D[2])
        @inferred zoom_lagrangian(problem, ansatz, q, q̇)
        @inferred zoom_mass_matrix(problem, ansatz, q)
        p = zoom_mass_matrix(problem, ansatz, q) * q̇
        @inferred zoom_step(problem, ansatz, q, p)
        @inferred integrate(problem, ansatz)
        if JET.JET_AVAILABLE
            JET.@test_opt target_modules = (MultisymplecticIntegrators,) zoom_step(
                problem, ansatz, q, p)
        else
            @test_skip "JET does not work on this Julia version"  # aviatesk/JET.jl#681
        end
        @test !(ZoomComposedAnsatz <: SpaceTimeAnsatz)
    end

    @testset "_zoom_energies scratch guards and warm allocations" begin
        zoom_alloc_bytes(model, q, q̇, scratch) = (
            MultisymplecticIntegrators._vftt_lagrangian(model, q, q̇, scratch);
            @allocated MultisymplecticIntegrators._vftt_lagrangian(model, q, q̇, scratch)
        )

        @testset "scratch guards, d = $d, T = $T" for d in (1, 2), T in (Float64, Float32)

            problem = d == 1 ? problem_1d(T; steps = 1) : problem_2d(T; steps = 1)
            q = d == 1 ? T.(START_1D[1]) : T.(START_2D[1])
            q̇ = d == 1 ? T.(START_1D[2]) : T.(START_2D[2])
            nq = d == 1 ? 16 : 8
            ansatz = ZoomComposedAnsatz(q, q̇; nq = nq, width = T(0.9), inertia = T(2e-3))
            model = MultisymplecticIntegrators.vftt_model(problem, ansatz)
            scratch = MultisymplecticIntegrators._vftt_lagrangian_scratch(model, length(q), T)
            bad_dims = ntuple(_ -> model.nq - 1, Val(d))
            @test_throws r"^DimensionMismatch: _zoom_energies: q has length " MultisymplecticIntegrators._zoom_energies(
                model, q[1:(end - 1)], q̇, scratch)
            @test_throws r"^DimensionMismatch: _zoom_energies: q̇ has length " MultisymplecticIntegrators._zoom_energies(
                model, q, q̇[1:(end - 1)], scratch)
            bad_scratches = [
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    Array{T, d}(undef, bad_dims), scratch.Ut, scratch.Uξ, scratch.tmp,
                    scratch.x, scratch.J, scratch.v),
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    scratch.U, Array{T, d}(undef, bad_dims), scratch.Uξ, scratch.tmp,
                    scratch.x, scratch.J, scratch.v),
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    scratch.U, scratch.Ut, ntuple(_ -> Array{T, d}(undef, bad_dims), Val(d)),
                    scratch.tmp, scratch.x, scratch.J, scratch.v),
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    scratch.U, scratch.Ut, scratch.Uξ, scratch.tmp,
                    ntuple(_ -> Vector{T}(undef, model.nq - 1), Val(d)), scratch.J, scratch.v),
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    scratch.U, scratch.Ut, scratch.Uξ, scratch.tmp,
                    scratch.x, ntuple(_ -> Vector{T}(undef, model.nq - 1), Val(d)), scratch.v),
                MultisymplecticIntegrators._ZoomScratch{d, T}(
                    scratch.U, scratch.Ut, scratch.Uξ, scratch.tmp,
                    scratch.x, scratch.J, ntuple(_ -> Vector{T}(undef, model.nq - 1), Val(d)))
            ]
            if d == 2
                push!(bad_scratches,
                    MultisymplecticIntegrators._ZoomScratch{d, T}(
                        scratch.U, scratch.Ut, scratch.Uξ, Matrix{T}(undef, 1, 1),
                        scratch.x, scratch.J, scratch.v))
            end
            for bad in bad_scratches
                @test_throws r"^DimensionMismatch: _zoom_energies: scratch sizes do not match " MultisymplecticIntegrators._zoom_energies(
                    model, q, q̇, bad)
            end
            if T === Float64
                narrow = MultisymplecticIntegrators._ZoomScratch{d, Float32}(
                    model.nq, model.M)
                @test_throws r"^ArgumentError: _zoom_energies: scratch element type Float32 would narrow Float64" MultisymplecticIntegrators._zoom_energies(
                    model, q, q̇, narrow)
            end
            x_pt = d == 1 ? (T(2.5),) : (T(2.5), T(3.1))
            @test_throws r"^DimensionMismatch: zoom_field: q has length " zoom_field(
                problem, ansatz, q[1:(end - 1)], x_pt)
            ws = MultisymplecticIntegrators._ZoomPerpWorkspace(model)
            @test MultisymplecticIntegrators._zoom_perp(model, q, q̇, ws) ===
                  MultisymplecticIntegrators._zoom_perp(model, q, q̇)
            offset_err = r"^ArgumentError: offset arrays are not supported"
            @test_throws offset_err MultisymplecticIntegrators._zoom_perp(
                model, ZeroBasedZoomVec(copy(q)), q̇, ws)
            @test_throws offset_err MultisymplecticIntegrators._zoom_perp(
                model, q, ZeroBasedZoomVec(copy(q̇)), ws)
            @test_throws r"^DimensionMismatch: _zoom_perp: q has length " MultisymplecticIntegrators._zoom_perp(
                model, q[1:(end - 1)], q̇, ws)
            @test_throws r"^DimensionMismatch: _zoom_perp: q̇ has length " MultisymplecticIntegrators._zoom_perp(
                model, q, q̇[1:(end - 1)], ws)
            D2 = eltype(ws.C_dd)
            N = model.nq^d
            bad_mode_dims = ntuple(_ -> model.M - 1, Val(d))
            bad_workspaces = [
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    Array{T, d}(undef, bad_dims), ws.Uξ, ws.Uξξ, ws.tmp, ws.axis,
                    ws.a_pde, ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd,
                    ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ntuple(_ -> Array{T, d}(undef, bad_dims), Val(d)), ws.Uξξ,
                    ws.tmp, ws.axis, ws.a_pde, ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd,
                    ws.C_dd, ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ntuple(_ -> Array{T, d}(undef, bad_dims), Val(d)),
                    ws.tmp, ws.axis, ws.a_pde, ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd,
                    ws.C_dd, ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp,
                    ntuple(_ -> Vector{NTuple{5, T}}(undef, model.nq - 1), Val(d)),
                    ws.a_pde, ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd,
                    ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, Vector{T}(undef, N - 1),
                    ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde,
                    Vector{T}(undef, N - 1), ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd,
                    ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                    Vector{T}(undef, N - 1), ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                    ws.weights, Matrix{T}(undef, N, length(q) - 1), ws.Φ_dd, ws.C_dd,
                    ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                    ws.weights, ws.J_u,
                    ntuple(_ -> Matrix{D2}(undef, model.nq - 1, model.M), Val(d)),
                    ws.C_dd, ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                    ws.weights, ws.J_u, ws.Φ_dd, Array{D2, d}(undef, bad_mode_dims),
                    ws.U_dd, ws.tmp_dd),
                MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                    ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                    ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, Array{D2, d}(undef, bad_dims),
                    ws.tmp_dd)
            ]
            if d == 2
                push!(bad_workspaces,
                    MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                        ws.U, ws.Uξ, ws.Uξξ, Matrix{T}(undef, 1, 1), ws.axis, ws.a_pde,
                        ws.a_curv, ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd,
                        ws.tmp_dd),
                    MultisymplecticIntegrators._ZoomPerpWorkspace{d, T, D2}(
                        ws.U, ws.Uξ, ws.Uξξ, ws.tmp, ws.axis, ws.a_pde, ws.a_curv,
                        ws.weights, ws.J_u, ws.Φ_dd, ws.C_dd, ws.U_dd,
                        Matrix{D2}(undef, 1, 1)))
            end
            for bad_ws in bad_workspaces
                @test_throws r"^DimensionMismatch: _zoom_perp: workspace sizes do not match " MultisymplecticIntegrators._zoom_perp(
                    model, q, q̇, bad_ws)
            end
        end

        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(collect, Float64[1.0, 2.0, 3.0, 4.0]) > 0

            @testset "warm size-scaling allocations, d = $d, T = $T" for d in (1, 2),
                T in (Float64, Float32)

                problem = d == 1 ? problem_1d(T; steps = 1) : problem_2d(T; steps = 1)
                q = d == 1 ? T.(START_1D[1]) : T.(START_2D[1])
                q̇ = d == 1 ? T.(START_1D[2]) : T.(START_2D[2])
                b_small, b_large = map((12, 24)) do nq
                    ansatz = ZoomComposedAnsatz(q, q̇; nq = nq, width = T(0.9),
                        inertia = T(2e-3))
                    model = MultisymplecticIntegrators.vftt_model(problem, ansatz)
                    scratch = MultisymplecticIntegrators._vftt_lagrangian_scratch(
                        model, length(q), T)
                    L, E = MultisymplecticIntegrators._vftt_lagrangian(
                        model, q, q̇, scratch)
                    @test typeof(L) === T && typeof(E) === T
                    zoom_alloc_bytes(model, q, q̇, scratch)
                end
                @test abs(b_large - b_small) <= 64
                @test b_large <= 64

                # Point queries build no quadrature tables and allocate zero bytes.
                ansatz = ZoomComposedAnsatz(q, q̇; nq = 16, width = T(0.9),
                    inertia = T(2e-3))
                x_pt = d == 1 ? (T(2.5),) : (T(2.5), T(3.1))
                @test typeof(zoom_field(problem, ansatz, q, x_pt)) === T
                @test min_allocated(zoom_field, problem, ansatz, q, x_pt) <= 64
                @test min_allocated(zoom_inverse, problem, ansatz, q, 1, x_pt[1]) <= 64
                @test min_allocated(zoom_map, problem, ansatz, q, 1, x_pt[1]) <= 64
                if T === Float32
                    q64 = Float64.(q)
                    @test typeof(zoom_field(problem, ansatz, q64, x_pt)) === Float32
                    @test min_allocated(zoom_field, problem, ansatz, q64, x_pt) <= 64
                end

                # _zoom_perp reuses its workspace buffers, saving grid/tangent/Dual allocations.
                model_perp = MultisymplecticIntegrators.vftt_model(problem, ansatz)
                ws_perp = MultisymplecticIntegrators._ZoomPerpWorkspace(model_perp)
                b_perp_ws = min_allocated(
                    MultisymplecticIntegrators._zoom_perp, model_perp, q, q̇, ws_perp)
                b_perp_fresh = min_allocated(
                    MultisymplecticIntegrators._zoom_perp, model_perp, q, q̇)
                @test b_perp_ws < b_perp_fresh

                # vftt_step! reuses buffered bottom/top action gradients and RunningError scratch.
                s_small, s_large = map((12, 24)) do nq
                    ans = ZoomComposedAnsatz(q, q̇; nq = nq, width = T(0.9),
                        inertia = T(2e-3))
                    mod = MultisymplecticIntegrators.vftt_model(problem, ans)
                    h = timestep(problem)
                    stp = MultisymplecticIntegrators.vftt_stepper(mod, h, length(q))
                    p0 = MultisymplecticIntegrators._vftt_mass_matrix(mod, q) * q̇
                    g0 = q .+ h .* q̇
                    min_allocated(MultisymplecticIntegrators.vftt_step!, stp, q, p0, g0)
                end
                @test abs(s_large - s_small) <= 64
                @test s_large < (T === Float64 ? 4_096 : 2_048)
            end
        end
    end
end
