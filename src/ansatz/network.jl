# =====================================================================================
# The fixed-boundary network: a fixed orthonormal spatial basis whose coefficients carry, on each
# slab, a two-sided time bubble of a Legendre prefix and anchored nonlinear units. The coupling side
# of the method is in `couplings/fixed_boundary_types.jl` and `couplings/fixed_boundary.jl`.
# =====================================================================================

"""
    gauss_legendre(n, T)

The `n`-point Gauss–Legendre rule on `[0, 1]`: its nodes and its weights, from Newton's iteration on
the Legendre polynomial and its derivative, which needs nothing of the element type beyond
arithmetic and `cos` and is therefore exact at any precision.
"""
function gauss_legendre(n::Integer, ::Type{T}) where {T}
    n ≥ 1 || throw(ArgumentError("a Gauss rule needs at least one node, got $n"))
    nodes = Vector{T}(undef, n)
    weights = Vector{T}(undef, n)
    # the roots are symmetric about 0 on [-1, 1], so half of them are found and mirrored
    for i in 1:div(n + 1, 2)
        z = cos(T(π) * (T(i) - T(1) / 4) / (T(n) + T(1) / 2))
        derivative = zero(T)
        for _ in 1:100
            p1, p2 = one(T), zero(T)
            for k in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2k - 1) * z * p2 - (k - 1) * p3) / k
            end
            derivative = n * (z * p1 - p2) / (z * z - 1)
            step = p1 / derivative
            z -= step
            abs(step) ≤ eps(T) * max(one(T), abs(z)) && break
        end
        nodes[i], nodes[n + 1 - i] = (1 - z) / 2, (1 + z) / 2
        weights[i] = weights[n + 1 - i] = one(T) / ((1 - z * z) * derivative * derivative)
    end
    return nodes, weights
end

"""The activations of the time units of a [`FixedBoundaryNetwork`](@ref)."""
const FIXED_BOUNDARY_ACTIVATIONS = (:silu, :swish, :mish, :snake, :rational, :tanh)

"""
    FixedBoundaryNetwork(; xspan, nfeatures = 8, features = :silu, x_boundary = Dirichlet(),
        St = 2, activation = :silu, mu_anchor = 1e-4, ncells = 32, n = 4, seed = 1234,
        rtol = nothing, D = 1)

The fixed-boundary network: a field whose spatial part is a fixed orthonormal basis and whose time
part, on each slab, is a two-sided bubble of a Legendre prefix and `St` nonlinear units. On a slab
of the normalised time `τ ∈ [0, 1]` and length `h`,

```math
u_d(τ, x) = ℓ_d(τ, x) + \\sum_j c_{j,d}(τ) Φ_j(x),
```

```math
c(τ) = (1 - τ) q_n + τ q_{n+1}
       + τ (1 - τ) \\Big[ a_1 + a_2 (2τ - 1) + \\sum_{k=1}^{S_t} c^{nl}_k σ(η_k (τ - τ_{c,k})) \\Big],
```

with the hidden parameters `(η_k, τ_{c,k})` shared by every coefficient. The discrete action of a
slab is

```math
S = h \\sum_q w_q \\sum_r w_r L(u, ∂_t u, ∂_x u)
    - \\frac{h}{2} μ \\sum_k \\big((η_k - η^0_k)^2 + (τ_{c,k} - τ^0_{c,k})^2\\big),
```

on a Gauss rule of `max(6, 2 St + 2)` nodes in `τ` and the space rule of the basis. A step solves
`∂S/∂q_n + p_n = 0` and `∂S/∂α = 0` for the unknowns `α = (q_{n+1}, a_1, a_2, c^{nl}, η, τ_c)`,
and hands on `p_{n+1} = ∂S/∂q_{n+1}`; the coupling is [`FixedBoundary`](@ref).

The basis `Φ` is the one [`SpatialELMAnsatz`](@ref) builds with the same `xspan`, `nfeatures`,
`features`, `x_boundary`, `ncells`, `n`, `seed` and `rtol`: `Φᵀ W Φ = I` on its composite Gauss rule
of `ncells` cells of `n` nodes. `x_boundary` is `Dirichlet()`, where `Φ` vanishes at both ends and
`ℓ` is the linear lift of the problem's side data, or `Periodic()`, where `ℓ = 0`. A network takes
the problem's `D` components, and each component has its own coefficients.

`activation` is the `σ` of the units, one of `:silu`, `:swish`, `:mish`, `:snake`, `:rational` and
`:tanh`, the activations of AbstractNeuralNetworks with Swish's `β = 2` and Snake's `α = 0.8`. The
hidden parameters start at the seeds `η^0_k = 1.2 + 0.7 (k - 1)` and
`τ^0_{c,k} = 0.22 + 0.56 (k - 1) / St`.

The anchor `μ` removes the gauge of the hidden parameters, which the action alone leaves free, and
the smallest singular value of the Jacobian of a step is of order `h μ`. `mu_anchor` must be finite
and positive in the network's type: `0`, `-0.0` and a value that rounds to `0` raise an
`ArgumentError`. The anchor scales with the data: a run
uses `μ = mu_anchor · max(1, m₀)`, with `m₀ = ‖u₀‖²/(b - a)` the mean square of the initial datum on
`xspan = (a, b)`, a constant of the run.

The network takes `Float32` or `Float64`, from the type of `xspan`.

```julia
ansatz = FixedBoundaryNetwork(xspan = (0.0, 1.0), nfeatures = 8, St = 2)
```
"""
struct FixedBoundaryNetwork{T, BC <: Union{Dirichlet, Periodic}, F, R} <: SpaceTimeAnsatz
    raw::R
    x_boundary::BC
    St::Int
    D::Int
    activation::Symbol
    σ::F
    mu_anchor::T
    ncells::Int
    n::Int
    seed::Int
    rtol::T
    nodes::Vector{T}
    weights::Vector{T}
    Φ::Matrix{T}
    Φx::Matrix{T}
    transform::Matrix{T}
    tnode::Vector{T}
    tweight::Vector{T}
    η0::Vector{T}
    τc0::Vector{T}
end

function FixedBoundaryNetwork(; xspan, nfeatures = 8, features = :silu,
        x_boundary = Dirichlet(), St = 2, activation = :silu, mu_anchor = 1e-4, ncells = 32,
        n = 4, seed = 1234, rtol = nothing, D = 1)
    length(xspan) == 2 || throw(ArgumentError("xspan must hold two values, got $xspan"))
    T = _coordinate_type(xspan)
    (T === Float32 || T === Float64) || throw(ArgumentError(
        "xspan must be of Float32 or Float64, got $T in $xspan"))
    xsp = (convert(T, xspan[1]), convert(T, xspan[2]))
    (isfinite(xsp[1]) && isfinite(xsp[2])) ||
        throw(ArgumentError("xspan must be finite, got $xsp"))
    xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
    isfinite(xsp[2] - xsp[1]) || throw(ArgumentError("xspan width overflows, got $xsp"))
    nf = _count_keyword(nfeatures, :nfeatures)
    units = _count_keyword(St, :St)
    components = _count_keyword(D, :D)
    nc = _count_keyword(ncells, :ncells)
    nn = _count_keyword(n, :n)
    sd = _integer_keyword(seed, :seed)
    any(isequal(features), ELM_FEATURES) || throw(ArgumentError(
        "features must be one of $(ELM_FEATURES), got $(repr(features))"))
    any(isequal(activation), FIXED_BOUNDARY_ACTIVATIONS) || throw(ArgumentError(
        "activation must be one of $(FIXED_BOUNDARY_ACTIVATIONS), got $(repr(activation))"))
    x_boundary isa Union{Dirichlet, Periodic} || throw(ArgumentError(
        "x_boundary must be Dirichlet() or Periodic(), got $(repr(x_boundary))"))
    mu_anchor isa Real ||
        throw(ArgumentError("mu_anchor must be a real number, got $(repr(mu_anchor))"))
    μ = convert(T, mu_anchor)
    (isfinite(μ) && μ > zero(T)) ||
        throw(ArgumentError("mu_anchor must be finite and > 0 in $T, got $mu_anchor"))
    cut = rtol === nothing ? max(T(1e-10), 1000 * eps(T)) : _check_rtol(T, rtol)
    raw = ELMFeatures{T}(features, nf, _feature_draws(T, nf, sd)..., xsp)
    nodes, weights = _composite_gauss(xsp, nc, nn)
    Φ, Φx, transform, _ = _orthonormal_basis(raw, x_boundary, 1, nodes, sqrt.(weights), cut)
    size(Φ, 2) ≥ 1 || throw(ArgumentError(
        "FixedBoundaryNetwork has no basis function on xspan = $xsp: the weighted features " *
        "have rank 0 in $T"))
    tnode, tweight = _gauss_rule(T, max(6, 2 * units + 2))
    η0 = T[1.2 + 0.7 * (k - 1) for k in 1:units]
    τc0 = T[0.22 + 0.56 * (k - 1) / units for k in 1:units]
    σ = _activation(activation, T)
    return FixedBoundaryNetwork{T, typeof(x_boundary), typeof(σ), typeof(raw)}(raw,
        x_boundary, units,
        components, activation, σ, μ, nc, nn, sd, cut, nodes, weights, Φ, Φx, transform,
        tnode, tweight, η0, τc0)
end

"""The number of basis functions of the orthonormal spatial basis, its rank."""
nspace_functions(a::FixedBoundaryNetwork) = size(a.Φ, 2)

"""The number of the coefficients of one time level: a basis function per component."""
ncoefficients(a::FixedBoundaryNetwork) = nspace_functions(a) * a.D

"""
    nfree(ansatz::FixedBoundaryNetwork)

The number of a slab's unknowns: the coefficients `q_{n+1}`, the prefix `(a₁, a₂)` and the
amplitudes `c^{nl}` of every coefficient, and the hidden parameters `(η, τ_c)` of every unit.
"""
nfree(a::FixedBoundaryNetwork) = (3 + a.St) * ncoefficients(a) + 2 * a.St

"""The offset, in the solver's vector, of the first hidden parameter `η₁`; `τ_c` follows `η`."""
hidden_offset(a::FixedBoundaryNetwork) = (3 + a.St) * ncoefficients(a)

"""The space interval of the network."""
xspan(a::FixedBoundaryNetwork) = a.raw.xspan

x_boundary(a::FixedBoundaryNetwork) = a.x_boundary

"""
    FixedBoundaryEvaluation{T}

The spatial basis at a set of points, at which a fixed-boundary block evaluates its field: the
points, and the basis functions and their derivatives there, a row per point.
"""
struct FixedBoundaryEvaluation{T}
    points::Vector{T}
    value::Matrix{T}
    slope::Matrix{T}
end

"""The points of an evaluation, at which the core applies the coupling's transform of the field."""
evaluation_points(e::FixedBoundaryEvaluation) = e.points

"""
    FixedBoundarySlab{ST, T, A}

The block of a [`FixedBoundaryNetwork`](@ref) in the slab cache: what the ansatz keeps of one slab.

`params` is the solver's vector of the slab and `q0` the coefficients of its bottom level, both as
the last field evaluation read them. `residual` is the action's gradient on the equations of the
step — the bottom level's coefficients, then the prefix, the amplitudes and the hidden parameters —
without the datum's momentum and the anchor, which the coupling adds; `momentum` is the gradient
with respect to `q_{n+1}`, the momentum the step hands on.

`C` and `Cd` hold the coefficients `c(τ)` and their physical time derivative at the time nodes, a
row per node and a column per coefficient, and `P` and `Q` the density's derivatives tested against
the basis there, which the gradient reads. `unit_value` to `unit_slope_dc` hold, a row per time node
and a column per unit, `σ(z)` with `z = η (τ - τ_c)`, its derivative in `τ`, and the derivatives of
both with respect to `η` and to `τ_c`; `unit_top` holds `σ` of each unit at `τ = 1`. `output` and
`trace` are the basis at the output grid and at the nodes of the space rule.
"""
struct FixedBoundarySlab{ST, T, A <: FixedBoundaryNetwork{T}}
    ansatz::A
    params::Vector{ST}
    q0::Vector{ST}
    residual::Vector{ST}
    momentum::Vector{ST}
    C::Matrix{ST}
    Cd::Matrix{ST}
    P::Matrix{ST}
    Q::Matrix{ST}
    unit_value::Matrix{ST}
    unit_slope::Matrix{ST}
    unit_dη::Matrix{ST}
    unit_slope_dη::Matrix{ST}
    unit_dc::Matrix{ST}
    unit_slope_dc::Matrix{ST}
    unit_top::Vector{ST}
    output::FixedBoundaryEvaluation{T}
    trace::FixedBoundaryEvaluation{T}
end

"""
    ansatz_data(ansatz, problem, ST)

The ansatz's block of the slab cache, built once for each cache an integrator builds.
"""
function ansatz_data(a::FixedBoundaryNetwork{T}, problem::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    N, St, nt = ncoefficients(a), a.St, length(a.tnode)
    points = collect(T, xgrid(problem))
    F, Fx = _feature_matrices(a.raw, a.x_boundary, 1, points)
    unit() = zeros(ST, nt, St)
    return FixedBoundarySlab{ST, T, typeof(a)}(a, zeros(ST, nfree(a)), zeros(ST, N),
        zeros(ST, nfree(a)), zeros(ST, N), zeros(ST, nt, N), zeros(ST, nt, N),
        zeros(ST, nt, N), zeros(ST, nt, N), unit(), unit(), unit(), unit(), unit(), unit(),
        zeros(ST, St),
        FixedBoundaryEvaluation{T}(points, F * a.transform, Fx * a.transform),
        FixedBoundaryEvaluation{T}(a.nodes, a.Φ, a.Φx))
end

"""
    ansatz_data_type(ansatz, problem, ST)

The type of [`ansatz_data`](@ref)`(ansatz, problem, ST)`, computed without building the block.
"""
function ansatz_data_type(a::FixedBoundaryNetwork{T}, ::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    return FixedBoundarySlab{ST, T, typeof(a)}
end

"""The normalised time nodes and the space nodes of the slab's quadrature."""
quadrature_points(s::FixedBoundarySlab) = (s.ansatz.tnode, s.ansatz.nodes)

"""The evaluation of the ansatz at the output grid."""
output_evaluation(s::FixedBoundarySlab) = s.output

"""The evaluation of the ansatz at the nodes of the space rule."""
trace_evaluation(s::FixedBoundarySlab) = s.trace

"""
    unit_derivatives(σ, z)

The value `σ(z)`, the first derivative `σ'(z)` and the second derivative `σ''(z)` of an activation,
from one evaluation on a nested dual number. A non-finite `z` gives `NaN` for all three, so that a
diverged hidden parameter ends the step as non-finite for every activation.
"""
@inline function unit_derivatives(σ::F, z::R) where {F, R <: Real}
    if !isfinite(z)
        nan = oftype(z, NaN)
        return nan, nan, nan
    end
    y = Dual{typeof(Tag(unit_derivatives, R))}(z, one(z))
    v, s = _value_slope(σ, y)
    return value(v), value(s), dual_partials(s, 1)
end

"""
    slab_field!(u, v, w, slab, x, data, nf, h)

The field of the slab that the solver's vector `x` describes, at the nodes of the slab's quadrature,
before the coupling's lift: the coefficients `c(τ)` of the bottom level `data.q0` and of `x` at each
time node, and the field, its derivative in physical time and its derivative in `x` from the basis.
The units' values and their derivatives with respect to the hidden parameters are kept in the block
for the gradient.
"""
function slab_field!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        s::FixedBoundarySlab{ST}, x::AbstractVector{ST}, data, nf::Integer, h) where {ST}
    a = s.ansatz
    N, St, S = ncoefficients(a), a.St, nspace_functions(a)
    off = hidden_offset(a)
    hh = convert(ST, h)
    copyto!(s.params, x)
    copyto!(s.q0, data.q0)
    for (q, node) in enumerate(a.tnode)
        τ = convert(ST, node)
        for k in 1:St
            η = x[off + k]
            Δ = τ - x[off + St + k]
            σ0, σ1, σ2 = unit_derivatives(a.σ, η * Δ)
            s.unit_value[q, k] = σ0
            s.unit_slope[q, k] = σ1 * η
            s.unit_dη[q, k] = σ1 * Δ
            s.unit_slope_dη[q, k] = σ2 * η * Δ + σ1
            s.unit_dc[q, k] = -σ1 * η
            s.unit_slope_dc[q, k] = -σ2 * η * η
        end
        e = τ * (1 - τ)
        de = 1 - 2τ
        ℓ1 = 2τ - 1
        for i in 1:N
            B = x[N + i] + x[2N + i] * ℓ1
            dB = 2 * x[2N + i]
            for k in 1:St
                amplitude = x[3N + (k - 1) * N + i]
                B += amplitude * s.unit_value[q, k]
                dB += amplitude * s.unit_slope[q, k]
            end
            q0, q1 = s.q0[i], x[i]
            s.C[q, i] = (1 - τ) * q0 + τ * q1 + e * B
            s.Cd[q, i] = (q1 - q0 + de * B + e * dB) / hh
        end
    end
    for d in 1:(a.D), r in eachindex(a.nodes), q in eachindex(a.tnode)
        uq = zero(ST)
        vq = zero(ST)
        wq = zero(ST)
        for j in 1:S
            i = j + (d - 1) * S
            uq += s.C[q, i] * a.Φ[r, j]
            vq += s.Cd[q, i] * a.Φ[r, j]
            wq += s.C[q, i] * a.Φx[r, j]
        end
        u[q, r, d] = uq
        v[q, r, d] = vq
        w[q, r, d] = wq
    end
    return nothing
end

"""
    slab_weak_form!(slab, ∂u, ∂v, ∂w, h)

The action's gradient on the equations of the step, from the derivatives of the density at the nodes
of the slab's quadrature: the derivatives tested against the basis at each time node,
`P = h w_q Σ_r w_r (∂u Φ + ∂w Φ')` and `Q = w_q Σ_r w_r ∂v Φ`, and each unknown's row
`Σ_q (g P + g' Q)` with `g(τ)` the unknown's factor in `c(τ)` and `g'` its derivative in `τ`. The
derivative with respect to `q_{n+1}` goes into the block's `momentum`.
"""
function slab_weak_form!(s::FixedBoundarySlab{ST}, ∂u, ∂v, ∂w, h) where {ST}
    a = s.ansatz
    N, St, S = ncoefficients(a), a.St, nspace_functions(a)
    off = hidden_offset(a)
    hh = convert(ST, h)
    x = s.params
    for d in 1:(a.D), j in 1:S, q in eachindex(a.tnode)
        i = j + (d - 1) * S
        pq = zero(ST)
        qq = zero(ST)
        for r in eachindex(a.nodes)
            pq += a.weights[r] * (∂u[q, r, d] * a.Φ[r, j] + ∂w[q, r, d] * a.Φx[r, j])
            qq += a.weights[r] * ∂v[q, r, d] * a.Φ[r, j]
        end
        s.P[q, i] = hh * a.tweight[q] * pq
        s.Q[q, i] = a.tweight[q] * qq
    end
    for i in 1:N
        r0 = zero(ST)
        r1 = zero(ST)
        ra1 = zero(ST)
        ra2 = zero(ST)
        for (q, node) in enumerate(a.tnode)
            τ = convert(ST, node)
            e, de, ℓ1 = τ * (1 - τ), 1 - 2τ, 2τ - 1
            P, Q = s.P[q, i], s.Q[q, i]
            r0 += (1 - τ) * P - Q
            r1 += τ * P + Q
            ra1 += e * P + de * Q
            ra2 += e * ℓ1 * P + (de * ℓ1 + 2e) * Q
        end
        s.residual[i] = r0
        s.momentum[i] = r1
        s.residual[N + i] = ra1
        s.residual[2N + i] = ra2
        for k in 1:St
            rk = zero(ST)
            for (q, node) in enumerate(a.tnode)
                τ = convert(ST, node)
                e, de = τ * (1 - τ), 1 - 2τ
                ψ, ψτ = s.unit_value[q, k], s.unit_slope[q, k]
                rk += e * ψ * s.P[q, i] + (de * ψ + e * ψτ) * s.Q[q, i]
            end
            s.residual[3N + (k - 1) * N + i] = rk
        end
    end
    for k in 1:St
        rη = zero(ST)
        rc = zero(ST)
        for (q, node) in enumerate(a.tnode)
            τ = convert(ST, node)
            e, de = τ * (1 - τ), 1 - 2τ
            Pk = zero(ST)
            Qk = zero(ST)
            for i in 1:N
                amplitude = x[3N + (k - 1) * N + i]
                Pk += amplitude * s.P[q, i]
                Qk += amplitude * s.Q[q, i]
            end
            dη, dητ = s.unit_dη[q, k], s.unit_slope_dη[q, k]
            dc, dcτ = s.unit_dc[q, k], s.unit_slope_dc[q, k]
            rη += e * dη * Pk + (de * dη + e * dητ) * Qk
            rc += e * dc * Pk + (de * dc + e * dcτ) * Qk
        end
        s.residual[off + k] = rη
        s.residual[off + St + k] = rc
    end
    return nothing
end

"""
    free_residual!(b, slab, nf)

The action's gradient of the equations of the step, into the first `nf` entries of the solver's
vector.
"""
function free_residual!(b::AbstractVector, s::FixedBoundarySlab, nf::Integer)
    for k in 1:nf
        b[k] = s.residual[k]
    end
    return nothing
end

"""A fixed-boundary level is the solver's vector, which the coupling keeps: nothing to keep here."""
keep_top!(::FixedBoundarySlab) = nothing

"""
    top_values!(u, v, w, slab, evaluation, h)

The field and its two derivatives at the top of the slab, `τ = 1`, at the points of `evaluation`,
before the coupling's lift. The envelope vanishes there, so the coefficients are `q_{n+1}`, and
their time derivative is `(q_{n+1} - q_n - B(1)) / h`, with `B(1) = a₁ + a₂ + Σ_k c^{nl}_k σ(η_k
(1 - τ_{c,k}))` the bubble's bracket at the top.
"""
function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::FixedBoundarySlab{ST}, e::FixedBoundaryEvaluation, h) where {ST}
    a = s.ansatz
    N, St, S = ncoefficients(a), a.St, nspace_functions(a)
    off = hidden_offset(a)
    hh = convert(ST, h)
    x = s.params
    for k in 1:St
        s.unit_top[k] = a.σ(x[off + k] * (1 - x[off + St + k]))
    end
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for d in 1:(a.D), j in 1:S

        i = j + (d - 1) * S
        B = x[N + i] + x[2N + i]
        for k in 1:St
            B += x[3N + (k - 1) * N + i] * s.unit_top[k]
        end
        c = x[i]
        cd = (x[i] - s.q0[i] - B) / hh
        for p in axes(e.value, 1)
            u[p, d] += c * e.value[p, j]
            v[p, d] += cd * e.value[p, j]
            w[p, d] += c * e.slope[p, j]
        end
    end
    return nothing
end

"""
    nunknowns(ansatz::FixedBoundaryNetwork, coupling, problem)

The number of a fixed-boundary slab's unknowns, [`nfree`](@ref), and nothing for the coupling,
which has no multiplier.
"""
function nunknowns(ansatz::FixedBoundaryNetwork, coupling::SlabCoupling,
        problem::LagrangianPDEProblem)
    return nfree(ansatz)
end

# A fixed-boundary network is nonlinear in its parameters, so `Projection()` is refused on it and
# the direct linear solve is not offered.
is_linear_in_coefficients(::FixedBoundaryNetwork) = false

"""
    check_ansatz(problem, ansatz::FixedBoundaryNetwork)

Reject a fixed-boundary network that the problem cannot support, when the integrator is built: the
element type must be the problem's, the network must have one component per component of the field
and the `xspan` must be the problem's.
"""
function check_ansatz(problem::LagrangianPDEProblem{PT}, a::FixedBoundaryNetwork{T}) where {
        PT, T}
    T === PT || throw(ArgumentError(
        "the ansatz element type $T does not match the problem's $PT"))
    a.D == components(problem) || throw(ArgumentError(
        "the network has $(a.D) component(s) where the problem has " *
        "$(components(problem)) component(s)"))
    xspan(a) == xspan(problem) || throw(ArgumentError(
        "the ansatz xspan $(xspan(a)) does not match the problem's $(xspan(problem))"))
    return nothing
end

function Base.show(io::IO, a::FixedBoundaryNetwork{T}) where {T}
    print(io,
        "FixedBoundaryNetwork{$T} of $(nspace_functions(a)) :$(a.raw.family) basis functions, ",
        "$(a.St) :$(a.activation) units, mu_anchor = $(a.mu_anchor), $(nfree(a)) unknowns, ",
        "x ∈ $(xspan(a)), $(a.x_boundary)")
end

"""
    apply_guess!(cache, guess::Continuation, ansatz::FixedBoundaryNetwork, problem, sol)

Fill the solver's vector of a fixed-boundary slab: each component `d` of the next level starts at
the linear predictor `q_n + h p_n / c_kin,d`, with `c_kin,d` the component's kinetic coefficient of
the density, the prefix and the amplitudes at zero, and the hidden parameters at their seeds. Any
component with `c_kin,d == 0` has no such predictor and starts at `q_n`. Every slab starts so, so
that the guess of a step depends on `(q_n, p_n)` alone.
"""
function apply_guess!(c::SpaceTimeGalerkinCache{ST}, guess::Continuation,
        ansatz::FixedBoundaryNetwork, problem::LagrangianPDEProblem, sol) where {ST}
    data = c.coupling
    N, S, St = ncoefficients(ansatz), nspace_functions(ansatz), ansatz.St
    off = hidden_offset(ansatz)
    h = convert(ST, timestep(problem))
    for d in 1:(ansatz.D)
        ckin = data.ckin[d]
        base = (d - 1) * S
        for j in 1:S
            i = base + j
            c.x[i] = iszero(ckin) ? data.q0[i] :
                     data.q0[i] + h * data.momentum[i] / ckin
        end
    end
    for i in (N + 1):off
        c.x[i] = zero(ST)
    end
    for k in 1:St
        c.x[off + k] = ansatz.η0[k]
        c.x[off + St + k] = ansatz.τc0[k]
    end
    return nothing
end

"""
    check_method(problem, method::SpaceTimeGalerkin{<:FixedBoundaryNetwork, <:SlabCoupling, <:FitTo})

A fixed-boundary network starts each step from `Continuation()`: a `FitTo` guess of any target
is refused when the integrator is built.
"""
function check_method(::LagrangianPDEProblem,
        ::SpaceTimeGalerkin{A, C, G}) where {
        A <: FixedBoundaryNetwork, C <: SlabCoupling, G <: FitTo}
    throw(ArgumentError("a FixedBoundaryNetwork takes the Continuation() guess alone, " *
                        "got FitTo"))
end
