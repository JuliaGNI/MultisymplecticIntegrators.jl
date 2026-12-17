"""
    VariationalFTTAnsatz(q₀, q̇₀; nq = 32, inertia = 1e-4)

The gauge-fixed variational functional tensor train of a [`SeparableLagrangianPDEProblem`](@ref): a
field of canonical CP form with one amplitude per rank,

```math
u(t, x) = \\sum_{r=1}^R c_r \\prod_{μ=1}^d φ(x_μ; x_{r,μ}, w_{r,μ}), \\qquad
φ(x; x_r, w) = \\exp\\!\\left(-\\frac{\\sin^2(π (x - x_r) / L_μ)}{w^2}\\right),
```

with `L_μ` the length of side `μ` of the box. The state `q` has `R(1 + 2d)` entries; rank `r` is the
block `(c_r, x_{r,1}, …, x_{r,d}, w_{r,1}, …, w_{r,d})`. `q₀` and `q̇₀` are the state and the
velocity at the start, and the number of ranks `R` follows from their length where `integrate`
knows `d`.

The Lagrangian of the state is the action of the problem's density on the tensor rule of `nq`
uniform nodes per axis, `x_{μ,i} = a_μ + (i - 1) L_μ / nq`, each of weight `L_μ / nq`, plus the
inertia `½ inertia Σ_r Σ_{j ≥ 2} q̇_{r,j}²` on the centres and the widths. The inertia keeps the mass
matrix `∂²L/∂q̇²` nonsingular in the centres and the widths of a rank whose amplitude vanishes. It
adds nothing to the amplitudes, so two ranks of equal centres and widths leave `∂²L/∂q̇²` singular
whatever the inertia. The rule is evaluated exactly through
one-dimensional contractions — per axis the `R × R` integrals of `φ_r φ_s`, `φ'_r φ'_s`,
`φ̇_r φ_s` and `φ̇_r φ̇_s` and the `R⁴` integrals of `φ_{r1} φ_{r2} φ_{r3} φ_{r4}` — in
`O(d R² nq + d³ R² + d R⁴ nq)` work, with no array of `nq^d` entries.

The ansatz is no `SpaceTimeAnsatz`: it carries its own start and steps the state with the problem's
time step. `integrate(problem, ansatz)` takes it directly; no slab method wraps it, because there
is no coupling or slab scheme to choose.

Throws a `DimensionMismatch` where `q̇₀` and `q₀` differ in length, and an `ArgumentError` for an
empty state, for a `Bool`, non-real or non-finite entry, for `nq < 2`, and for an `inertia` that is
a `Bool`, not real, negative or not finite. `integrate` checks the rest of the state, as its
docstring says. `integrate`, `vftt_lagrangian`, `vftt_mass_matrix`, `vftt_step` and `vftt_field`
throw an `ArgumentError` for a problem with `x_boundary = Dirichlet()` or a nonzero trap.
"""
struct VariationalFTTAnsatz{S <: AbstractFloat, I <: AbstractFloat}
    q₀::Vector{S}
    q̇₀::Vector{S}
    nq::Int
    inertia::I
end

function VariationalFTTAnsatz(q₀::AbstractVector, q̇₀::AbstractVector;
        nq::Integer = 32, inertia = 1e-4)
    fn = "VariationalFTTAnsatz"
    isempty(q₀) && throw(ArgumentError("$fn: the state must be non-empty"))
    length(q̇₀) == length(q₀) || throw(DimensionMismatch(
        "$fn: q̇₀ has length $(length(q̇₀)) and q₀ has length $(length(q₀))"))
    S = _audit_float_type(fn, q₀, q̇₀)
    q = _to_finite_vector(S, fn, "q₀", q₀)
    q̇ = _to_finite_vector(S, fn, "q̇₀", q̇₀)
    nq ≥ 2 || throw(ArgumentError("$fn: nq must be at least 2, got $nq"))
    ε = _real_scalar(float, inertia, "$fn: inertia", true)
    return VariationalFTTAnsatz{S, typeof(ε)}(q, q̇, Int(nq), ε)
end

# The data of the action of an ansatz of a `SeparableLagrangianPDEProblem` on a box of `d`
# dimensions, in the problem's element type `T`. The step, the stepper and the run of `integrate`
# take any such model, and dispatch on it for the Lagrangian, the kinetic energy and the records.
abstract type SeparableModel{d, T} end

# The data of the action in the problem's element type `T`: the lower corner and the side lengths of
# the box, the nodes per axis, the parameters of the density and the inertia.
struct VFTTModel{d, T} <: SeparableModel{d, T}
    lower::NTuple{d, T}
    lengths::NTuple{d, T}
    nq::Int
    c::T
    m::T
    β::T
    inertia::T
end

function vftt_model(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz) where {d, T}
    x_boundary(problem) isa Periodic || throw(ArgumentError(
        "VariationalFTTAnsatz takes a Periodic() box, got $(x_boundary(problem))"))
    all(iszero, problem.trap) || throw(ArgumentError(
        "VariationalFTTAnsatz takes no trap, got trap = $(problem.trap)"))
    sides = xspan(problem)
    return VFTTModel{d, T}(map(first, sides), map(s -> s[2] - s[1], sides), ansatz.nq,
        problem.c, problem.m, problem.β, convert(T, ansatz.inertia))
end

# Evaluate `(φ, ∂ₓφ, ∂_w φ)` from `(s, c) = sincos(θ)` with `u = s / w`, `φ = exp(-u²)` and
# `c_x = -2 ∂ₓθ`.
@inline function _vftt_eval_factor(s, c, c_x, w)
    u = s / w
    e = exp(-(u * u))
    e_x = c_x * e * u * c / w
    e_w = 2 * e * u * u / w
    return e, e_x, e_w
end

# The value of the factor `φ` of the rank whose block starts after `off` at the coordinate `x` of
# axis `μ`, and its partial derivatives in `x` and in the width.
@inline function _vftt_factor(model::VFTTModel, q, off::Int, μ::Int, x)
    d = length(model.lengths)
    L = model.lengths[μ]
    w = q[off + 1 + d + μ]
    pi_over_L = oftype(L, π) / L
    θ = pi_over_L * (x - q[off + 1 + μ])
    s, c = sincos(θ)
    return _vftt_eval_factor(s, c, -2 * pi_over_L, w)
end

# The values `Φ[i, r, μ]` of the factors at the nodes, and their derivatives in `x`
# (`q̇ === nothing`), their time derivatives along `q̇` (`Val(false)`), or both `(Φ, Φx, Φt)` in
# one pass (`Val(true)`).
function _vftt_nodes(
        model::VFTTModel{d, T}, q, q̇, ::Val{both} = Val(false)) where {d, T, both}
    bs = 1 + 2d
    R = length(q) ÷ bs
    nq = model.nq
    S = promote_type(T, eltype(q))
    Φ = Array{S}(undef, nq, R, d)
    Φx = (both || q̇ === nothing) ? Array{S}(undef, nq, R, d) : nothing
    Φt = q̇ === nothing ? nothing : Array{promote_type(S, eltype(q̇))}(undef, nq, R, d)
    for μ in 1:d
        x0 = model.lower[μ]
        L = model.lengths[μ]
        dx = L / nq
        pi_over_L = oftype(L, π) / L
        c_x = -2 * pi_over_L
        for r in 1:R
            off = (r - 1) * bs
            xr = q[off + 1 + μ]
            w = q[off + 1 + d + μ]
            if q̇ === nothing
                @inbounds for i in 1:nq
                    x = x0 + (i - 1) * dx
                    s, c = sincos(pi_over_L * (x - xr))
                    e, e_x, _ = _vftt_eval_factor(s, c, c_x, w)
                    Φ[i, r, μ] = e
                    Φx[i, r, μ] = e_x
                end
            else
                ẋr = q̇[off + 1 + μ]
                ẇr = q̇[off + 1 + d + μ]
                @inbounds for i in 1:nq
                    x = x0 + (i - 1) * dx
                    s, c = sincos(pi_over_L * (x - xr))
                    e, e_x, e_w = _vftt_eval_factor(s, c, c_x, w)
                    Φ[i, r, μ] = e
                    if both
                        Φx[i, r, μ] = e_x
                    end
                    Φt[i, r, μ] = -e_x * ẋr + e_w * ẇr
                end
            end
        end
    end
    if both
        return Φ, Φx, Φt
    elseif q̇ === nothing
        return Φ, Φx
    else
        return Φ, Φt
    end
end

# The 1D integrals `C[r, s, μ] = (L_μ / nq) Σ_i A[i, r, μ] B[i, s, μ]`.
function _vftt_integrals(model::VFTTModel, A, B)
    nq, R, d = size(A)
    C = Array{promote_type(eltype(A), eltype(B))}(undef, R, R, d)
    for μ in 1:d
        dx = model.lengths[μ] / nq
        for s in 1:R, r in 1:R

            acc = zero(eltype(C))
            @inbounds for i in 1:nq
                acc += A[i, r, μ] * B[i, s, μ]
            end
            @inbounds C[r, s, μ] = dx * acc
        end
    end
    return C
end

# Symmetric 1D integrals `C[r, s, μ] = C[s, r, μ] = (L_μ / nq) Σ_i A[i, r, μ] A[i, s, μ]`.
function _vftt_integrals_sym(model::VFTTModel, A)
    nq, R, d = size(A)
    C = Array{eltype(A)}(undef, R, R, d)
    for μ in 1:d
        dx = model.lengths[μ] / nq
        for s in 1:R, r in 1:s

            acc = zero(eltype(C))
            @inbounds for i in 1:nq
                acc += A[i, r, μ] * A[i, s, μ]
            end
            val = dx * acc
            @inbounds C[r, s, μ] = val
            @inbounds C[s, r, μ] = val
        end
    end
    return C
end

# Multinomial count of distinct permutations of a sorted 4-tuple `r1 ≤ r2 ≤ r3 ≤ r4`.
@inline function _vftt_quartic_mult(r1::Int, r2::Int, r3::Int, r4::Int)
    e12 = r1 == r2
    e23 = r2 == r3
    e34 = r3 == r4
    if e12 && e23 && e34
        return 1
    elseif (e12 && e23) || (e23 && e34)
        return 4
    elseif e12 && e34
        return 6
    elseif e12 || e23 || e34
        return 12
    else
        return 24
    end
end

# The product of `M[r, s, ν]` over the axes `ν` other than `skip1` and `skip2`.
@inline function _axis_product(M, r::Int, s::Int, skip1::Int, skip2::Int)
    val = one(eltype(M))
    @inbounds for ν in axes(M, 3)
        (ν == skip1 || ν == skip2) && continue
        val *= M[r, s, ν]
    end
    return val
end

# The kinetic energy `½ ∫ u_t²` of the tensor rule from precomputed `(Φ, Φt, M)`, plus the inertia.
function _vftt_kinetic(model::VFTTModel{d, T}, q, q̇, Φ, Φt, M) where {d, T}
    bs = 1 + 2d
    R = length(q) ÷ bs
    Mt = _vftt_integrals(model, Φt, Φ)
    Mtt = _vftt_integrals_sym(model, Φt)
    kinetic = zero(promote_type(T, eltype(q), eltype(q̇)))
    for s in 1:R, r in 1:s

        weight = r == s ? 1 : 2
        c_r, c_s = q[(r - 1) * bs + 1], q[(s - 1) * bs + 1]
        ċ_r, ċ_s = q̇[(r - 1) * bs + 1], q̇[(s - 1) * bs + 1]
        term = ċ_r * ċ_s * _axis_product(M, r, s, 0, 0)
        for ν in 1:d
            others = _axis_product(M, r, s, ν, 0)
            term += (ċ_r * c_s * Mt[s, r, ν] + c_r * ċ_s * Mt[r, s, ν]) * others
            term += c_r * c_s * Mtt[r, s, ν] * others
            for λ in 1:d
                λ == ν && continue
                term += c_r * c_s * Mt[r, s, ν] * Mt[s, r, λ] *
                        _axis_product(M, r, s, ν, λ)
            end
        end
        kinetic += weight * term
    end
    kinetic /= 2
    for r in 1:R, j in 2:bs

        kinetic += model.inertia * q̇[(r - 1) * bs + j]^2 / 2
    end
    return kinetic
end

# The kinetic energy `½ ∫ u_t²` of the tensor rule at `(q, q̇)`, plus the inertia.
function _vftt_kinetic(model::VFTTModel{d, T}, q, q̇) where {d, T}
    Φ, Φt = _vftt_nodes(model, q, q̇)
    M = _vftt_integrals_sym(model, Φ)
    return _vftt_kinetic(model, q, q̇, Φ, Φt, M)
end

# The potential energy `∫ ½c²|∇u|² + ½m²u² + ¼βu⁴` from precomputed `(Φ, Φx, M)`.
function _vftt_potential(model::VFTTModel{d, T}, q, Φ, Φx, M) where {d, T}
    bs = 1 + 2d
    R = length(q) ÷ bs
    nq = model.nq
    K = _vftt_integrals_sym(model, Φx)
    S = promote_type(T, eltype(q))
    gradient_term = zero(S)
    mass_term = zero(S)
    for s in 1:R, r in 1:s

        weight = r == s ? 1 : 2
        cc = weight * q[(r - 1) * bs + 1] * q[(s - 1) * bs + 1]
        mass_term += cc * _axis_product(M, r, s, 0, 0)
        for ν in 1:d
            gradient_term += cc * K[r, s, ν] * _axis_product(M, r, s, ν, 0)
        end
    end
    quartic_term = zero(S)
    if !iszero(model.β)
        dxs = ntuple(μ -> model.lengths[μ] / nq, Val(d))
        for r1 in 1:R
            c1 = q[(r1 - 1) * bs + 1]
            for r2 in r1:R
                c12 = c1 * q[(r2 - 1) * bs + 1]
                for r3 in r2:R
                    c123 = c12 * q[(r3 - 1) * bs + 1]
                    for r4 in r3:R
                        mult = _vftt_quartic_mult(r1, r2, r3, r4)
                        p4 = one(S)
                        for μ in 1:d
                            acc = zero(S)
                            @inbounds for i in 1:nq
                                acc += Φ[i, r1, μ] * Φ[i, r2, μ] * Φ[i, r3, μ] * Φ[i, r4, μ]
                            end
                            p4 *= dxs[μ] * acc
                        end
                        quartic_term += mult * c123 * q[(r4 - 1) * bs + 1] * p4
                    end
                end
            end
        end
    end
    return model.c^2 * gradient_term / 2 + model.m^2 * mass_term / 2 +
           model.β * quartic_term / 4
end

# The potential energy `∫ ½c²|∇u|² + ½m²u² + ¼βu⁴` of the tensor rule at `q`.
function _vftt_potential(model::VFTTModel{d, T}, q) where {d, T}
    Φ, Φx = _vftt_nodes(model, q, nothing)
    M = _vftt_integrals_sym(model, Φ)
    return _vftt_potential(model, q, Φ, Φx, M)
end

# The Lagrangian and the energy of the tensor rule at `(q, q̇)`.
function _vftt_lagrangian(model::VFTTModel, q, q̇)
    Φ, Φx, Φt = _vftt_nodes(model, q, q̇, Val(true))
    M = _vftt_integrals_sym(model, Φ)
    kinetic = _vftt_kinetic(model, q, q̇, Φ, Φt, M)
    potential = _vftt_potential(model, q, Φ, Φx, M)
    return kinetic - potential, kinetic + potential
end

"""
    vftt_lagrangian(problem, ansatz, q, q̇) -> (L, E)

The Lagrangian `L = T_kin - V` and the energy `E = T_kin + V` of the state `(q, q̇)` of a
[`VariationalFTTAnsatz`](@ref) on the tensor rule of `ansatz.nq` nodes per axis, the inertia of the
ansatz included in `T_kin`, evaluated through one-dimensional contractions. Generic in the element
types of `q` and `q̇`, which may be `ForwardDiff.Dual`s; both values have the element type that
promotes those with the problem's.
"""
function vftt_lagrangian(problem::SeparableLagrangianPDEProblem,
        ansatz::VariationalFTTAnsatz, q::AbstractVector, q̇::AbstractVector)
    return _vftt_lagrangian(vftt_model(problem, ansatz), q, q̇)
end

"""
    vftt_field(problem, ansatz, q, x) -> u

The field `u(x)` of the state `q` of a [`VariationalFTTAnsatz`](@ref) at the point
`x::NTuple{d}` of the box. Generic in the element types of `q` and `x`.
"""
function vftt_field(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz, q::AbstractVector, x::NTuple{d, Real}) where {d, T}
    bs = 1 + 2d
    model = vftt_model(problem, ansatz)
    u = zero(promote_type(T, eltype(q), eltype(x)))
    for r in 1:(length(q) ÷ bs)
        off = (r - 1) * bs
        term = q[off + 1]
        for μ in 1:d
            term *= first(_vftt_factor(model, q, off, μ, x[μ]))
        end
        u += term
    end
    return u
end

# The kinetic energy at the fixed state `q` as a function of the velocity, for the mass matrix.
struct VFTTKinetic{M <: SeparableModel, Q <: AbstractVector}
    model::M
    q::Q
end
(f::VFTTKinetic)(q̇) = _vftt_kinetic(f.model, f.q, q̇)

function _vftt_mass_matrix(model::SeparableModel{d, T}, q::AbstractVector) where {d, T}
    S = promote_type(T, eltype(q))
    n = length(q)
    f = VFTTKinetic(model, q)
    q̇ = zeros(S, n)
    config = HessianConfig(f, q̇, Chunk{1 + 2d}())
    return hessian!(Matrix{S}(undef, n, n), f, q̇, config)
end

"""
    vftt_mass_matrix(problem, ansatz, q) -> M

The mass matrix `M = ∂²L/∂q̇²` of a [`VariationalFTTAnsatz`](@ref) at the state `q`, the inertia of
the ansatz included, by forward-mode differentiation of the contracted kinetic energy. The kinetic
energy is quadratic in `q̇`, so `M` does not depend on `q̇`. Generic in the element type of `q`.
"""
function vftt_mass_matrix(problem::SeparableLagrangianPDEProblem,
        ansatz::VariationalFTTAnsatz, q::AbstractVector)
    return _vftt_mass_matrix(vftt_model(problem, ansatz), q)
end

# The discrete action `S(q_n, q_{n+1}) = h L((q_n + q_{n+1}) / 2, (q_{n+1} - q_n) / h)` of one step,
# as a function of `x = [q_n; q_{n+1}]`.
struct VFTTAction{M <: SeparableModel, T}
    model::M
    h::T
    n::Int
end

function (S::VFTTAction)(x::AbstractVector, _)
    n = S.n
    q_a = view(x, 1:n)
    q_b = view(x, (n + 1):(2n))
    L, _ = _vftt_lagrangian(S.model, (q_a .+ q_b) ./ 2, (q_b .- q_a) ./ S.h)
    return S.h * L
end

# The problem, the method and the options of a step, the workspace of the momenta, and that of the
# round-off bound of the step equation in `RunningError` arithmetic: a `StationarityProblem` of the
# action in its first `n` equations and its last `n` unknowns, solved with the datum `p_n`. Every
# solve takes at least two Newton steps: in `Float32` the residual of the extrapolated guess, and
# the remainder of one Newton step, can already lie below the stop, and a solve that stops there
# leaves the energy off the `Float64` trace.
function vftt_stepper(model::SeparableModel{d, T}, h::T, n::Int) where {d, T}
    S = VFTTAction(model, h, n)
    problem = GeometricSolvers.StationarityProblem(S; E = 1:n, U = (n + 1):(2n))
    method = GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.Backtracking())
    options = GeometricSolvers.Options(T; f_abstol = 8 * eps(T), f_reltol = zero(T),
        norm = GeometricSolvers.MaxNorm(), min_iterations = 2)
    x = zeros(T, 2n)
    action = Base.Fix2(S, nothing)
    config = GradientConfig(action, x, Chunk{1 + 2d}())
    bound_x = zeros(RunningError{T}, 2n)
    bound_gradient = similar(bound_x)
    bound_config = GradientConfig(action, bound_x, Chunk{1 + 2d}())
    return (; problem, method, options, action, config, x, gradient = similar(x), n,
        bound_x, bound_gradient, bound_config, bound_b = similar(bound_x, n))
end

# One step from `(q_n, p_n)`, starting the solve at `guess`: the state and the momentum at the top,
# the max norm of `∂S/∂q_n + p_n` at the accepted state, whether that residual is at most the stop,
# and the round-off bound of the step. The solve stops on the max norm of the residual at
# `f_abstol` raised by the bound, `eps(T) ‖m‖∞` of `running_bound` at `[q_n; guess]`, with the
# gradient of the action by ForwardDiff in `RunningError` arithmetic; the step converges by the
# rule of `step_converged`, whatever the solver's return code. The step calls `solve`, whose result
# infers, and builds no solver state of its own.
function vftt_step!(stepper, q_n::AbstractVector{T}, p_n::AbstractVector{T},
        guess::AbstractVector{T}) where {T}
    (; problem, method, options, action, config, x, gradient, n) = stepper
    copyto!(view(x, 1:n), q_n)
    copyto!(view(x, (n + 1):(2n)), guess)
    bound = running_bound(stepper.bound_b, stepper.bound_x, x, Inf) do b, z
        gradient!(stepper.bound_gradient, action, z, stepper.bound_config)
        for i in 1:n
            b[i] = stepper.bound_gradient[i] + p_n[i]
        end
    end
    x̂, _ = GeometricSolvers.solve(problem, x, method, nothing; b = p_n,
        options = bounded_options(options, bound))
    gradient!(gradient, action, x̂, config)
    q_next = x̂[(n + 1):(2n)]
    p_next = gradient[(n + 1):(2n)]
    residual = zero(T)
    for i in 1:n
        residual = max(residual, abs(gradient[i] + p_n[i]))
    end
    return q_next, p_next, residual, step_converged(residual, zero(T), bound, options),
    bound
end

"""
    vftt_step(problem, ansatz, q_n, p_n; guess = nothing) -> (q_{n+1}, p_{n+1})

One step of the variational integrator of a [`VariationalFTTAnsatz`](@ref) from `(q_n, p_n)`, in
the problem's element type, `Float32` or `Float64`: the solve of `∂S/∂q_n(q_n, q_{n+1}) + p_n = 0`
for `q_{n+1}` and the momentum `p_{n+1} = ∂S/∂q_{n+1}`. The solve starts at `guess`, and at
`q_n + h M(q_n)⁻¹ p_n` where `guess` is `nothing`. GeometricSolvers' `StationarityProblem` refuses
a `ForwardDiff.Dual` iterate, so forward-mode differentiation does not pass through the step.
Throws an `ErrorException` where the step does not converge: its residual lies above `8 eps(T)`
plus its round-off bound, the rule of [`step_converged`](@ref).
"""
function vftt_step(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz, q_n::AbstractVector, p_n::AbstractVector;
        guess = nothing) where {d, T}
    return _model_step(
        "vftt_step", vftt_model(problem, ansatz), timestep(problem), q_n, p_n,
        guess)
end

# One step of the model from `(q_n, p_n)` in its element type `T`, as `vftt_step` describes it;
# `fn` names the caller in the error of a step that does not converge.
function _model_step(fn::String, model::SeparableModel{d, T}, h::T, q_n::AbstractVector,
        p_n::AbstractVector, guess) where {d, T}
    q = Vector{T}(q_n)
    p = Vector{T}(p_n)
    start = guess === nothing ? q .+ h .* (_vftt_mass_matrix(model, q) \ p) :
            Vector{T}(guess)
    q_next, p_next, residual, success = vftt_step!(vftt_stepper(model, h, length(q)), q, p,
        start)
    success || error("$fn: the step did not converge, residual $residual")
    return q_next, p_next
end

# The start of a run in the problem's element type: the state, the velocity and the model, with the
# checks that need `d` and `T`. The model is built first, because `vftt_model` refuses a box that
# is not periodic or has a trap.
function vftt_start(problem::SeparableLagrangianPDEProblem{d, T},
        ansatz::VariationalFTTAnsatz) where {d, T}
    model = vftt_model(problem, ansatz)
    bs = 1 + 2d
    n = length(ansatz.q₀)
    n % bs == 0 || throw(DimensionMismatch(
        "integrate: a state on a $d-dimensional box has R(1 + 2d) = $(bs)R entries, got $n"))
    q₀ = _to_finite_vector(T, "integrate", "q₀", ansatz.q₀)
    q̇₀ = _to_finite_vector(T, "integrate", "q̇₀", ansatz.q̇₀)
    for r in 1:(n ÷ bs), μ in 1:d

        j = (r - 1) * bs + 1 + d + μ
        q₀[j] > zero(T) ||
            throw(ArgumentError("integrate: the widths must be positive, got $(q₀[j]) at index $j"))
    end
    inertia = convert(T, ansatz.inertia)
    isfinite(inertia) ||
        throw(ArgumentError("integrate: inertia must be finite in $T, got $inertia"))
    return q₀, q̇₀, model
end

"""
    integrate(problem::SeparableLagrangianPDEProblem, ansatz::VariationalFTTAnsatz)
        -> (; times, q, p, energy, cond_M, residual, bound, converged)

Integrate the φ⁴ field of `problem` in the state of `ansatz` by the midpoint variational
integrator: for each step `[t_n, t_{n+1}]` of the problem's time step `h`, the discrete action
`S(q_n, q_{n+1}) = h L((q_n + q_{n+1}) / 2, (q_{n+1} - q_n) / h)`, the solve of
`∂S/∂q_n + p_n = 0` for `q_{n+1}` by GeometricSolvers' `Newton` with `LUFactorization` and
`Backtracking`, at `f_abstol = 8 eps(T)` raised by the step's round-off bound and `f_reltol = 0`
in the max norm and with at least two Newton steps, and the momentum `p_{n+1} = ∂S/∂q_{n+1}`. The
bound is `eps(T) ‖m‖∞` of [`running_bound`](@ref), with `m` the componentwise bound of
[`RunningError`](@ref) from one evaluation of `∂S/∂q_n + p_n` at the step's guess, so the stop
scales with the action's terms as the residual's floor does. The start is `(q₀, M(q₀) q̇₀)` of the
ansatz, converted to the problem's element type `T`; the solve of the first step starts at
`q₀ + h q̇₀` and that of step `n + 1` at `2q_n - q_{n-1}`.

Returns `times` (`N + 1` entries for the `N` whole steps of the time span), `q` and `p`
(`n × (N + 1)` matrices, column `k` the state at `times[k]`), `energy` (`E(q₀, q̇₀)`, then `E` at
the midpoint state and the difference velocity of each step), `cond_M` (the condition number of
the mass matrix at each state, as `legendre_nondegeneracy` reports it, or `NaN` at a state that is
not finite), `residual` (the max norm of `∂S/∂q_n + p_n` at the accepted `q_{n+1}` of each step),
`bound` (the round-off bound of each step), all in `T`, and `converged`, `false` where the
residual of any step lies above `8 eps(T)` plus its bound, the rule of
[`step_converged`](@ref), whatever the solver's return code. A step that does not converge does
not end the run.

Throws a `DimensionMismatch` for a state whose length is not `R(1 + 2d)`, and an `ArgumentError`
for a problem with `x_boundary = Dirichlet()` or a nonzero trap, for a width that is not positive,
for an entry or an inertia that is not finite in `T`, for an action, an energy or a mass matrix
that is not finite at the start, for a mass matrix at the start that `legendre_nondegeneracy`
reports degenerate, and for an element type other than `Float32` and `Float64`, which
`legendre_nondegeneracy` refuses.

```julia
problem = SeparableLagrangianPDEProblem(; xspan = ((0, 1), (0, 1)), timespan = (0.0, 0.9),
    timestep = 0.015, c = 0.5, m = 0.5, β = 1)
ansatz = VariationalFTTAnsatz([0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15],
    [0, 0.70, 0.15, 0, 0, 0, -0.70, -0.15, 0, 0]; nq = 48, inertia = 0)
result = integrate(problem, ansatz)
```
"""
function integrate(problem::SeparableLagrangianPDEProblem, ansatz::VariationalFTTAnsatz)
    return vftt_run(vftt_step!, problem, ansatz)
end

# The records of a run beside those of every model: none for the tensor train, whose run keeps the
# fields of its result; `_perp_trace` and `_perp_record!` of another model add `R_perp`.
_perp_trace(::VFTTModel, ::Int) = nothing
_perp_record!(::Nothing, ::Int, model, q, q̇) = nothing
_perp_fields(::Nothing) = (;)
_perp_fields(R_perp::AbstractVector) = (; R_perp)

function _degeneracy_note(::VFTTModel)
    "; a positive inertia covers the centres and the widths of a " *
    "vanishing amplitude, not two ranks of equal centres and widths"
end

# The run of `integrate`, with the step as an argument: `step!(stepper, q_n, p_n, guess)` returns
# what `vftt_step!` returns, so that a test can set the status of a step. The ansatz is a
# `VariationalFTTAnsatz` or a `ZoomComposedAnsatz`, through its `vftt_start`.
function vftt_run(step!::F, problem::SeparableLagrangianPDEProblem{d, T},
        ansatz) where {F, d, T}
    q₀, q̇₀, model = vftt_start(problem, ansatz)
    L₀, E₀ = _vftt_lagrangian(model, q₀, q̇₀)
    M₀ = _vftt_mass_matrix(model, q₀)
    (isfinite(L₀) && isfinite(E₀) && all(isfinite, M₀)) || throw(ArgumentError(
        "integrate: the action, the energy or the mass matrix is not finite at the start"))
    audit = legendre_nondegeneracy(M₀)
    audit.nondegenerate || throw(ArgumentError(
        "integrate: the mass matrix at the start is degenerate (smallest singular value " *
        "$(audit.smin), largest $(audit.smax))" * _degeneracy_note(model)))
    h = timestep(problem)
    t₀, t₁ = timespan(problem)
    N = ntimesteps(t₀, t₁, h)
    n = length(q₀)
    times = Vector{T}(undef, N + 1)
    q = Matrix{T}(undef, n, N + 1)
    p = Matrix{T}(undef, n, N + 1)
    energy = Vector{T}(undef, N + 1)
    cond_M = Vector{T}(undef, N + 1)
    residual = Vector{T}(undef, N)
    bound = Vector{T}(undef, N)
    times[1] = t₀
    q[:, 1] = q₀
    p[:, 1] = M₀ * q̇₀
    energy[1] = E₀
    cond_M[1] = audit.cond
    R_perp = _perp_trace(model, N)
    _perp_record!(R_perp, 1, model, q₀, q̇₀)
    stepper = vftt_stepper(model, h, n)
    converged = true
    for k in 1:N
        q_n = q[:, k]
        guess = k == 1 ? q₀ .+ h .* q̇₀ : 2 .* q_n .- view(q, :, k - 1)
        q_next, p_next, residual[k], success, bound[k] = step!(stepper, q_n, p[:, k], guess)
        converged &= success
        times[k + 1] = t₀ + k * h
        q[:, k + 1] = q_next
        p[:, k + 1] = p_next
        q_mid = (q_n .+ q_next) ./ 2
        q̇_mid = (q_next .- q_n) ./ h
        _, energy[k + 1] = _vftt_lagrangian(model, q_mid, q̇_mid)
        _perp_record!(R_perp, k + 1, model, q_mid, q̇_mid)
        cond_M[k + 1] = vftt_cond(_vftt_mass_matrix(model, q_next))
    end
    return merge((; times, q, p, energy, cond_M), _perp_fields(R_perp),
        (; residual, bound, converged))
end

# The condition number of a mass matrix as `legendre_nondegeneracy` reports it, and `NaN` for a
# matrix that is not finite, which a step that does not succeed can leave and the audit refuses.
function vftt_cond(M::AbstractMatrix{T}) where {T}
    return all(isfinite, M) ? legendre_nondegeneracy(M).cond : T(NaN)
end
