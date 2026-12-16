# Bounds of the SpatialELMAnsatz verification, derived from the scheme that the ansatz discretises
# and from the round-off of a run, for a density `L = ½ μ |v|² - ½ κ |w|² - F(u, x)`.
#
# On a slab `[t₀, t₀ + h]` the field is `u = ℓ + Φ Σₖ φₖ(τ) Cₖ`, with the nodal Lobatto time basis
# `φₖ` of degree `p`, the orthonormal basis `Φ` (`ΦᵀWΦ = I`) and the linear lift `ℓ` of the side
# data. The discrete Lagrangian `L_d(C) = h Σᵢ bᵢ Σ_r w_r L` on the Gauss rule `(τᵢ, bᵢ)` gives the
# one-step map `(C₁, p₀) ↦ (C_{p+1}, p₁)` of the Galerkin variational integrator:
# `p₀ + ∂L_d/∂C₁ = 0`, `∂L_d/∂Cₖ = 0` for `1 < k ≤ p`, and `p₁ = ∂L_d/∂C_{p+1}`. Everything here is
# evaluated in `Float64` from the ansatz's stored arrays, so a run in `T` is measured against the
# scheme on its own basis; `T` enters only through the round-off terms.

using GeometricBase: parameters, timestep
using LinearAlgebra: I, dot, kron, norm, opnorm
using SimpleSplines: Dirichlet

"""The density `L = ½ μ |v|² - ½ κ |w|² - F(u, x)`, by `μ`, `κ`, `∇F` and `∇²F`."""
struct DensityModel{F1, F2}
    μ::Float64
    κ::Float64
    dF::F1
    d2F::F2
end

function wave_model(c)
    DensityModel(1.0, Float64(c)^2, (u, x) -> zero(u), (u, x) -> zeros(length(u), length(u)))
end
function vector_wave_model(c, m, β)
    m, β = Float64(m), Float64(β)
    return DensityModel(1.0, Float64(c)^2, (u, x) -> m^2 * u + β * sum(abs2, u) * u,
        (u, x) -> (m^2 + β * sum(abs2, u)) * I(length(u)) + 2β * u * u')
end
function sine_gordon_model(c)
    DensityModel(Float64(c), 1.0, (u, x) -> sin.(u), (u, x) -> fill(cos(u[1]), 1, 1))
end
function linear_layer_model(ω, a, z2)
    V(x) = Float64(ω)^2 + Float64(a)^2 * (Float64(z2) + Float64(a) * x)
    return DensityModel(1.0, 1.0, (u, x) -> V(x) * u, (u, x) -> fill(V(x), 1, 1))
end

# The time basis of degree `p` and the Gauss rule of a scheme on `[0, 1]`.
function time_rule(scheme::Symbol)
    scheme === :midpoint && return 1, [0.5], [1.0]
    scheme === :gauss2 && return 2, [0.5 - sqrt(3) / 6, 0.5 + sqrt(3) / 6], [0.5, 0.5]
    throw(ArgumentError("no model of the time scheme $scheme"))
end

# The nodal Lobatto function `k` of degree `p` at `τ`, and its derivative.
function lobatto(p, k, τ)
    p == 1 && return k == 1 ? (1 - τ, -1.0) : (τ, 1.0)
    k == 1 && return ((1 - τ) * (1 - 2τ), 4τ - 3)
    k == 2 && return (4τ * (1 - τ), 4 - 8τ)
    return (τ * (2τ - 1), 4τ - 1)
end

# The lift `(ℓu, ℓv, ℓw)` at time `t` on the nodes: linear in `x` between the side data under
# `Dirichlet()`, zero otherwise.
function lift(problem, a, t, D)
    nq = length(a.nodes)
    a.x_boundary isa Dirichlet || return zeros(nq, D), zeros(nq, D), zeros(1, D)
    sides = problem.bcs_function(t, parameters(problem))
    xa, xb = Float64.(a.raw.xspan)
    s = (Float64.(a.nodes) .- xa) ./ (xb - xa)
    uL, uR = Float64.(vec(sides.left.u))', Float64.(vec(sides.right.u))'
    vL, vR = Float64.(vec(sides.left.v))', Float64.(vec(sides.right.v))'
    return (1 .- s) .* uL .+ s .* uR, (1 .- s) .* vL .+ s .* vR, (uR .- uL) ./ (xb - xa)
end

# The gradient blocks `gₖ = ∂L_d/∂Cₖ`, the same sums of absolute values, and the Hessian of `L_d`.
function slab(a, model, problem, C, t0, h)
    Φ, Φx = Float64.(a.Φ), Float64.(a.Φx)
    w, x = Float64.(a.qweights), Float64.(a.nodes)
    p, τ, b = time_rule(a.time_scheme)
    r, D = size(C[1])
    n = r * D
    blk(k) = ((k - 1) * n + 1):(k * n)
    g = [zeros(r, D) for _ in 1:(p + 1)]
    gabs = [zeros(r, D) for _ in 1:(p + 1)]
    H = zeros((p + 1) * n, (p + 1) * n)
    mass = kron(I(D), Φ' * (w .* Φ))
    stiffness = kron(I(D), Φx' * (w .* Φx))
    for i in eachindex(τ)
        ℓu, ℓv, ℓw = lift(problem, a, t0 + τ[i] * h, D)
        φ = [lobatto(p, k, τ[i]) for k in 1:(p + 1)]
        U = ℓu + Φ * sum(φ[k][1] * C[k] for k in 1:(p + 1))
        V = ℓv + Φ * sum(φ[k][2] * C[k] for k in 1:(p + 1)) / h
        W = ℓw .+ Φx * sum(φ[k][1] * C[k] for k in 1:(p + 1))
        Lu = -reduce(vcat, (model.dF(U[q, :], x[q])' for q in axes(U, 1)))
        Lv, Lw = model.μ * V, -model.κ * W
        potential = -sum(w[q] * kron(model.d2F(U[q, :], x[q]), Φ[q, :] * Φ[q, :]')
        for q in eachindex(w))
        for k in 1:(p + 1)
            fk, dk = φ[k]
            g[k] .+= h * b[i] .*
                     (fk * Φ' * (w .* Lu) + dk / h * Φ' * (w .* Lv) + fk * Φx' * (w .* Lw))
            gabs[k] .+= h * b[i] .*
                        (abs(fk) * abs.(Φ)' * (w .* abs.(Lu)) +
                         abs(dk) / h * abs.(Φ)' * (w .* abs.(Lv)) +
                         abs(fk) * abs.(Φx)' * (w .* abs.(Lw)))
            for l in 1:(p + 1)
                fl, dl = φ[l]
                H[blk(k), blk(l)] .+= h * b[i] .*
                                      (fk * fl * potential +
                                       model.μ * dk * dl / h^2 * mass -
                                       model.κ * fk * fl * stiffness)
            end
        end
    end
    return g, gabs, H
end

# One step of the scheme from the datum `(C[1], p0)`, linearised about the slab coefficients `C`:
# the local error `τ` that the step makes against the target `(C[end], p1)`, the linearised step map
# `G`, and the round-off map `R` of the step in `T`, whose columns are the changes of `(C[end], p1)`
# that the rounding of each equation makes. The solve accepts a residual of `8 eps(T)` plus the
# round-off bound of the residual, whose entry is a sum of `nq + r` terms, `(nq + r) eps(T)` times
# the sum of their absolute values, and the LU solve of order `pn` adds its componentwise backward
# error `√(pn) eps(T) |J| |C|`; `p1` is a sum of the same kind.
function step_model(a, model, problem, C, p0, p1, t0, h, ::Type{T}) where {T}
    g, gabs, H = slab(a, model, problem, C, t0, h)
    p, n = length(C) - 1, length(C[1])
    blk(k) = ((k - 1) * n + 1):(k * n)
    rows, cols, top = 1:(p * n), (n + 1):((p + 1) * n), blk(p + 1)
    J = H[rows, cols]
    residual = vcat(vec(p0) + vec(g[1]), (vec(g[k]) for k in 2:p)...)
    δC = -(J \ residual)
    τ = vcat(δC[(end - n + 1):end], vec(g[p + 1]) - vec(p1) + H[top, cols] * δC)
    X = -(J \ hcat(H[rows, blk(1)], vcat(Matrix(1.0I, n, n), zeros((p - 1) * n, n))))
    G = vcat(X[(end - n + 1):end, :], hcat(H[top, blk(1)], zeros(n, n)) + H[top, cols] * X)
    terms = (length(a.nodes) + size(C[1], 1)) * eps(T)
    x = reduce(vcat, vec.(C[2:end]))
    rounding = vcat(
        terms .* vcat(abs.(vec(p0)) + vec(gabs[1]), (vec(gabs[k]) for k in 2:p)...) .+
        8 * eps(T) .+ sqrt(p * n) * eps(T) .* (abs.(J) * abs.(x)),
        terms .* vec(gabs[p + 1]) .+ eps(T) .* abs.(vec(p1)))
    Jinv = inv(J)
    S = [-Jinv[(end - n + 1):end, :] zeros(n, n); -H[top, cols]*Jinv Matrix(1.0I, n, n)]
    return (; τ, G, R = S .* rounding')
end

# The exact field and velocity `(u(t, x), v(t, x))` of an example problem, in `Float64`.
function exact_fields(problem)
    p = parameters(problem)
    return (t, x) -> problem.solutions.u(t, x, p), (t, x) -> problem.solutions.v(t, x, p)
end

# `wnorm(X)`, the `W`-norm of the nodal values `X`, and the nodal values of a field `f(t, x)`.
wnorm(a, X) = sqrt(sum(Float64.(a.qweights) .* X .^ 2))
nodal(f, a, t) = reduce(vcat, (Float64.(vec(f(t, x)))' for x in Float64.(a.nodes)))

"""
    galerkin_error_bound(a, model, problem, N; u, v)

The Lax estimate of the relative `W`-norm error of component 1 at `t_N = N h`, against the exact
field `u(t, x)` with velocity `v(t, x)`. With the projection `c(t) = ΦᵀW(u - ℓ)`, the momentum
`π(t) = ΦᵀW μ v` and the projection residual `ρ_N = u - ℓ - Φ c(t_N)`, the coefficient error obeys
`eₙ₊₁ = Gₙ eₙ + τₙ`, so `‖e_N‖ ≤ Σₙ ‖[I 0] G_{N-1}⋯G_{n+1} τₙ‖`: the local errors `τₙ` are the
consistency error of the scheme on the projected exact solution, the truncation of the time rule
and of the fixed basis, and the products the stability of the scheme. The nonlinear case drops
the second-order remainder in `e`. The round-off map `Rₙ` of each step and the rounding of the
projection of the data propagate the same way, each rounding an independent term of a random walk,
`‖[I 0] G_{N-1}⋯G_{n+1} Rₙ‖_F` per step; the measured error adds its own rounding, `√nq eps(T)`.
"""
function galerkin_error_bound(a, model, problem, N; u, v)
    T = eltype(a.nodes)
    h = Float64(timestep(problem))
    p, _, _ = time_rule(a.time_scheme)
    D = length(u(0.0, Float64(a.nodes[1])))
    Φ, w = Float64.(a.Φ), Float64.(a.qweights)
    coefficients(t) = Φ' * (w .* (nodal(u, a, t) - lift(problem, a, t, D)[1]))
    momentum(t) = Φ' * (w .* (model.μ * nodal(v, a, t)))
    steps = map(0:(N - 1)) do k
        t0 = k * h
        C = [coefficients(t0 + (j - 1) * h / p) for j in 1:(p + 1)]
        step_model(a, model, problem, C, momentum(t0), momentum(t0 + h), t0, h, T)
    end
    n = length(coefficients(0.0))
    Q = hcat(Matrix(1.0I, n, n), zeros(n, n))
    truncation, roundoff = 0.0, 0.0
    for k in N:-1:1
        truncation += norm(Q * steps[k].τ)
        roundoff += norm(Q * steps[k].R)^2
        Q = Q * steps[k].G
    end
    projection = sqrt(length(a.nodes)) * eps(T) .*
                 vcat(vec(abs.(Φ)' * (w .* abs.(nodal(u, a, 0.0)))),
        vec(abs.(Φ)' * (w .* abs.(model.μ * nodal(v, a, 0.0)))))
    roundoff = sqrt(roundoff + norm(Q .* projection')^2)
    tN = N * h
    uN = nodal(u, a, tN)
    ρN = uN - lift(problem, a, tN, D)[1] - Φ * coefficients(tN)
    return (wnorm(a, ρN[:, 1]) + truncation + roundoff) / wnorm(a, uN[:, 1]) +
           sqrt(length(a.nodes)) * eps(T)
end

# The round-off map `Rₙ` of each step of a run of the midpoint scheme, at its own states.
function step_roundoff(a, model, problem, qs, ps)
    T = eltype(a.nodes)
    h = Float64(timestep(problem))
    return [step_model(a, model, problem, [Float64.(qs[k]), Float64.(qs[k + 1])], ps[k],
                ps[k + 1], (k - 1) * h, h, T).R for k in 1:(length(qs) - 1)]
end

"""
    invariant_drift_bound(a, model, problem, qs, ps, ∇Q, Qround)

The bound of `maxₙ |Q(zₙ) - Q(z₀)|` for an invariant `Q` with gradient `∇Q` that the midpoint rule
conserves exactly, a quadratic one: the run changes `Q` only by the round-off of each step, `∇Qᵀ Rₙ`, each
rounding an independent term of a random walk over the equations and the steps, and each of the
two evaluations of `Q` adds its own rounding `Qround(q, p)`.
"""
function invariant_drift_bound(a, model, problem, qs, ps, ∇Q, Qround)
    R = step_roundoff(a, model, problem, qs, ps)
    walk = sqrt(sum(norm(∇Q(Float64.(qs[k + 1]), Float64.(ps[k + 1]))' * R[k])^2
    for k in eachindex(R)))
    return walk + Qround(qs[1], ps[1]) + maximum(k -> Qround(qs[k], ps[k]), eachindex(qs))
end

# The canonical energy `H(q, p) = ½|p|² + ½ κ qᵀKq + Σ_r w_r F(Φq)` of a unit-mass density: its
# gradient `(∇_q H, p)`, the rounding of its evaluation on the rule — `√(r + nq) eps(T)` times the
# sum of the absolute values of its terms — and, for the drift of a nonlinear run, the leading
# term `(h²/24) (Q(zₙ) - Q(z₀))` of the energy error of the midpoint rule, from its modified
# energy `H + (h²/24) Q` with `Q = H''(f, f)` and `f = (∂H/∂p, -∂H/∂q)`.
function energy_gradient(a, model)
    Φ, Φx, w, x = Float64.(a.Φ), Float64.(a.Φx), Float64.(a.qweights), Float64.(a.nodes)
    return function (q, p)
        U = Φ * q
        Fu = reduce(vcat, (model.dF(U[r, :], x[r])' for r in axes(U, 1)))
        return vcat(vec(model.κ * Φx' * (w .* (Φx * q)) + Φ' * (w .* Fu)), vec(p))
    end
end

function energy_rounding(a, model, ::Type{T}) where {T}
    Φ, Φx, w, x = Float64.(a.Φ), Float64.(a.Φx), Float64.(a.qweights), Float64.(a.nodes)
    count = sqrt(size(Φ, 2) + length(w)) * eps(T)
    return function (q, p)
        q, p = Float64.(q), Float64.(p)
        U, Uabs = Φ * q, abs.(Φ) * abs.(q)
        Vabs, Wabs = abs.(Φ) * abs.(p), abs.(Φx) * abs.(q)
        Fu = reduce(vcat, (model.dF(U[r, :], x[r])' for r in axes(U, 1)))
        return count * sum(w .* (Vabs .^ 2 + model.κ * Wabs .^ 2 + abs.(Fu) .* Uabs))
    end
end

function modified_energy_term(a, model)
    Φ, Φx, w, x = Float64.(a.Φ), Float64.(a.Φx), Float64.(a.qweights), Float64.(a.nodes)
    D(q) = size(q, 2)
    return function (q, p)
        q, p = Float64.(q), Float64.(p)
        U = Φ * q
        Fu = reduce(vcat, (model.dF(U[r, :], x[r])' for r in axes(U, 1)))
        A = model.κ * kron(I(D(q)), Φx' * (w .* Φx)) +
            sum(w[r] * kron(model.d2F(U[r, :], x[r]), Φ[r, :] * Φ[r, :]')
        for r in eachindex(w))
        ṗ = -(model.κ * Φx' * (w .* (Φx * q)) + Φ' * (w .* Fu))
        return dot(vec(p), A * vec(p)) + sum(abs2, ṗ)
    end
end

"""
    energy_drift_bound(a, model, problem, qs, ps, E0)

The bound of the relative drift of the canonical energy of a nonlinear midpoint run from `E0`:
the leading term `(h²/24) maxₙ |Q(zₙ) - Q(z₀)|` of its modified energy, taken twice to cover the
remainder of order `h⁴`, which is below the leading term in the asymptotic range of `h`, and the
round-off of [`invariant_drift_bound`](@ref).
"""
function energy_drift_bound(a, model, problem, qs, ps, E0)
    h = Float64(timestep(problem))
    Q = modified_energy_term(a, model)
    Q0 = Q(qs[1], ps[1])
    leading = h^2 / 24 * maximum(k -> abs(Q(qs[k], ps[k]) - Q0), eachindex(qs))
    roundoff = invariant_drift_bound(a, model, problem, qs, ps, energy_gradient(a, model),
        energy_rounding(a, model, eltype(a.nodes)))
    return (2 * leading + roundoff) / abs(E0)
end

# The charge `J = Σⱼ q_{j1} p_{j2} - q_{j2} p_{j1}`: its gradient and the rounding of its sum of
# `2r` products.
charge_gradient(q, p) = vcat(vec(hcat(p[:, 2], -p[:, 1])), vec(hcat(-q[:, 2], q[:, 1])))
function charge_rounding(::Type{T}) where {T}
    (q, p) -> sqrt(2 * size(q, 1)) * eps(T) *
              sum(abs.(Float64.(q[:, 1]) .* Float64.(p[:, 2])) +
                  abs.(Float64.(q[:, 2]) .* Float64.(p[:, 1])))
end

"""
    defect_bound(a, model, problem, q0, p0, q1, p1, DPhi; β = 0)

The floor of `symplecticity_defect` at `(q0, p0)` for a step map that is symplectic. Its stencil
`DPhi = d₁ + (d₁ - d₂)/3`, with central differences `d₁` and `d₂` of steps `2δⱼ` and `4δⱼ`, is
exact on a quartic, so the cubic force of the density leaves a truncation of order `(hβ)² δ⁴`,
`120/30 (hβ)² δ⁴` per entry. The round-off `εᵢ` of output `i` of each evaluation of the step map,
the norm of row `i` of its round-off map `R` plus the rounding `eps(T) |z₁ᵢ|` of the output, enters
`d₁` as `εᵢ/δⱼ` and `d₂` as `εᵢ/(2δⱼ)`, so entry `(i, j)` of the error `E` of `DPhi` is at most
`(4/3 + 1/6) εᵢ/δⱼ`. Then `DPhiᵀ J DPhi - J` is `A E - (A E)ᵀ + EᵀJE` with `A = GᵀJ`; entry
`(i, j)` of `A E` is a sum over `k` of independent errors, of size `sᵢⱼ = √(Σₖ Aᵢₖ² Eₖⱼ²)`, and the
`∞`-norm adds `Σⱼ (sᵢⱼ + sⱼᵢ)` along a row, with `‖E‖₁‖E‖_∞` for the second-order term and the
rounding `2d eps(T) ‖G‖₁ ‖G‖_∞` of the product of order `2d`.
"""
function defect_bound(a, model, problem, q0, p0, q1, p1, DPhi; β = 0)
    T = eltype(a.nodes)
    h = Float64(timestep(problem))
    z0, z1 = Float64.(vcat(vec(q0), vec(p0))), Float64.(vcat(vec(q1), vec(p1)))
    R = step_model(a, model, problem, [Float64.(q0), Float64.(q1)], p0, p1, 0.0, h, T).R
    ε = [norm(R[i, :]) for i in axes(R, 1)] .+ eps(T) .* abs.(z1)
    δ = eps(T)^(1 / 5) .* max.(1, abs.(z0))
    E = (3 / 2) .* ε ./ δ' .+ 4 * (h * β)^2 .* δ' .^ 4
    G = Float64.(DPhi)
    d = length(z0) ÷ 2
    A = transpose(G) * [zeros(d, d) I; -I zeros(d, d)]
    s = sqrt.(A .^ 2 * E .^ 2)
    return maximum(sum(s + transpose(s); dims = 2)) + opnorm(E, 1) * opnorm(E, Inf) +
           length(z0) * eps(T) * opnorm(G, 1) * opnorm(G, Inf)
end
