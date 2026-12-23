"""
    TangentBubbleMethod(ansatz::NestedSymbolicAnsatz, parameters::AbstractVector;
        μ = 0, anchor = :kinetic, gauge_check = true) <: SpaceTimeMethod

The slab of a [`NestedSymbolicAnsatz`](@ref) between two parameter sets of its chain, with a
tangent-space Legendre bubble in time: the field of a step is the chord of the chain's field
`Φ(x; θ)` between `θₙ` and `θₙ₊₁` plus the bubble `τ(1 − τ) ∂Φ/∂θ(x; θₙ) a`, whose amplitudes `a`
are unknowns of the step beside `θₙ₊₁`. `parameters` are the initial parameters `θ⁰`, and
[`integrate`](@ref) advances them. The start, the anchor's block, the checks and the derivatives
of the chain are those of the [`MethodOfLines`](@ref) of the same arguments, which the method holds
as its field `lines`.

# The step

For a step `[tₙ, tₙ₊₁]` of length `h`, `t = tₙ + hτ` with `τ ∈ [0, 1]` and `e(τ) = τ(1 − τ)`, the
bubble's spatial function is `b(x) = ∂Φ/∂θ(x; θₙ) a`, and the field of the slab and its derivatives
are

- `u(τ, x) = (1 − τ) Φ(x; θₙ) + τ Φ(x; θₙ₊₁) + e(τ) b(x)`,
- `v(τ, x) = [Φ(x; θₙ₊₁) − Φ(x; θₙ) + (1 − 2τ) b(x)] / h`,
- `w(τ, x) = (1 − τ) ∂ₓΦ(x; θₙ) + τ ∂ₓΦ(x; θₙ₊₁) + e(τ) ∂ₓb(x)`,

with the parameters' velocity `θ̇(τ) = (θₙ₊₁ − θₙ + (1 − 2τ) a) / h`. The slab action, on the
two-point Gauss rule `(τ_q, W_q)` on `[0, 1]` and the nodes `x_r` and weights `w_r` of the ansatz's
rule, is

```math
S(θ_n, θ_{n+1}, a) = h \\sum_q W_q \\left[\\sum_r w_r \\left(L(u, v, w, p(x_r))
    + f(t_q, x_r) \\cdot u\\right) + \\tfrac12 μ \\sum_{j∈J} θ̇_j(τ_q)^2\\right],
```

with `u`, `v` and `w` at `(τ_q, x_r)`, `p(x_r)` the problem's parameters at `x_r` as
[`point_parameters`](@ref) gives them, `f` the problem's forcing at `t_q = tₙ + h τ_q`, zero where
it has none, and `J` the indices of the chain's nonlinear block, all parameters but those of a
linear last layer. The kinetic anchor on `θ̇(τ)` reaches the bubble's amplitudes; at `μ = 0`, or
with an empty nonlinear block, it has no effect. A step solves

`∂S/∂θₙ(θₙ, θₙ₊₁, a) + pₙ = 0` and `∂S/∂a(θₙ, θₙ₊₁, a) = 0`

for `(θₙ₊₁, a)`, and sets `pₙ₊₁ = ∂S/∂θₙ₊₁(θₙ, θₙ₊₁, a)`. The run starts from the `θ⁰`, `θ̇⁰` and
`p₀` of the method of lines. The guess of `θₙ₊₁` is `θ⁰ + h θ̇⁰` for the first step and
`2θₙ − θₙ₋₁` after it, and that of `a` is zero for the first step and the last step's `a` after it.

The first derivatives of the chain at a node are those that the keyword `derivatives` of
[`NestedSymbolicAnsatz`](@ref) selects, as for the method of lines. `b` and `∂ₓb` are the
derivatives in `ε` of the field and its slope at `θₙ + ε a`, by ForwardDiff under the tag
[`TangentBubbleTag`](@ref) over those first derivatives, and so is every higher derivative: the
gradients of the action and the Jacobian of the step equations.

# The solve

The solver, its options and the status of a step are those of the method of lines:
GeometricSolvers' `Newton` with an LU linear solve and `Backtracking`, `f_abstol = 8 eps(T)`,
`f_reltol = 0` and `x_reltol = 4 eps(T)` in the max norm, the solve's `f_abstol` raised by the
[`roundoff_bound`](@ref) of the step equations at the guess, and the status of
[`step_status`](@ref) with the Frobenius norm of the ForwardDiff Jacobian of the `2P` step
equations, `P` the number of the chain's parameters.

# The output

The solution of a step holds `u` and `w` of `θₙ₊₁` and the slab's velocity at `τ = 1`,
`v = [Φ(x; θₙ₊₁) − Φ(x; θₙ) − b(x)] / h`, at the nodes of [`xgrid`](@ref), component-major. The
trace of a step, which [`top_trace`](@ref) gives, is the slab's state `(u, v, w)` at `τ = ½` at the
nodes of the ansatz's rule, component-major, the anchor's energy `½ μ Σ_{j∈J} θ̇ⱼ(½)²` as
`anchor`, the mean `(θₙ + θₙ₊₁)/2` as `θ` and the amplitudes as `a`; [`energy_error`](@ref) reads
it.

# The checks

The constructor above throws an `ArgumentError` for an `anchor` other than `:kinetic`, and the
`ArgumentError`s of the constructor of [`MethodOfLines`](@ref) for the parameters and `μ`.
`TangentBubbleMethod(lines::MethodOfLines)` throws an `ArgumentError` for a method of lines whose
anchor is not `:kinetic`. The cache throws what the cache of the method of lines throws, the
refusal of a tangent map of nullity above zero at `θ⁰` with `gauge_check = true` included.
"""
struct TangentBubbleMethod{M <: MethodOfLines{<:NestedSymbolicAnsatz}} <:
       ParameterStepMethod
    lines::M
    function TangentBubbleMethod(lines::M) where {M <:
                                                  MethodOfLines{<:NestedSymbolicAnsatz}}
        lines.anchor === :kinetic ||
            throw(ArgumentError("the method of lines must have anchor :kinetic, got " *
                                "$(repr(lines.anchor))"))
        return new{M}(lines)
    end
end

function TangentBubbleMethod(ansatz::NestedSymbolicAnsatz, parameters::AbstractVector;
        μ::Real = 0, anchor = :kinetic, gauge_check::Bool = true)
    anchor === :kinetic ||
        throw(ArgumentError("anchor must be :kinetic, got $(repr(anchor)); the slab of a " *
                            "tangent bubble has no measured anchor of another kind"))
    return TangentBubbleMethod(MethodOfLines(ansatz, parameters; anchor, μ, gauge_check))
end

ansatz(method::TangentBubbleMethod) = ansatz(method.lines)

function Base.show(io::IO, method::TangentBubbleMethod)
    print(io, "TangentBubbleMethod with $(length(method.lines.parameters)) parameters, ",
        "μ = $(method.lines.μ)")
end

"""
    TangentBubbleTag

The ForwardDiff tag of the derivative in `ε` of the chain at `θₙ + ε a`, which gives the bubble's
spatial function `b = ∂Φ/∂θ(x; θₙ) a` and its slope. It nests inside the gradients of the slab
action, under `GradientTag`, and outside the slope of the field, under `StateTag`: the order of
[`MethodOfLinesTag`](@ref) places it between the two, and every other tag before it.
"""
struct TangentBubbleTag end

function ≺(::Type{TangentBubbleTag}, B::Type{<:MethodOfLinesTag})
    tag_level(B) > tag_level(GradientTag)
end
function ≺(A::Type{<:MethodOfLinesTag}, ::Type{TangentBubbleTag})
    tag_level(A) ≤ tag_level(GradientTag)
end
≺(::Type, ::Type{TangentBubbleTag}) = true
≺(::Type{TangentBubbleTag}, ::Type) = false
≺(::Type{TangentBubbleTag}, ::Type{TangentBubbleTag}) = false

# Seeded parameters for the left end `θa` (under `TangentBubbleTag` along `direction`) and the
# right end `θb` (plain scalar `Sb`, no `TangentBubbleTag` wrapper), unflattened once per call so
# both ForwardDiff and symbolic kernels avoid per-node `unflatten` overhead.
function _bubble_seeded_a(
        ::NestedSymbolicAnsatz, layout, θa, direction, ::Type{Sa}) where {Sa}
    E = Dual{TangentBubbleTag, Sa, 1}
    θε = E[Dual{TangentBubbleTag}(Sa(θa[i]), Sa(direction[i])) for i in eachindex(θa)]
    return unflatten(layout, θε)
end

function _bubble_seeded_b(::NestedSymbolicAnsatz, layout, θb, ::Type{Sb}) where {Sb}
    return unflatten(layout, Sb[Sb(θb[i]) for i in eachindex(θb)])
end

@inline function _make_bubble_x_buf(::ForwardDiffNestedAnsatz, embed::SpatialEmbeddings,
        ::Type{S}, ::Type{TT}) where {S, TT}
    return Vector{Dual{TT, S, 1}}(undef, size(embed.input, 1))
end
@inline _make_bubble_x_buf(::Any, ::Any, ::Type, ::Type) = nothing

@inline function _cached_bubble_fd_node(a::ForwardDiffNestedAnsatz, ps,
        embed::SpatialEmbeddings, x_buf::Vector{Dual{TT, S, 1}}, r::Int,
        ::Type{TT}) where {S, TT}
    @inbounds for m in eachindex(x_buf)
        x_buf[m] = Dual{TT}(S(embed.input[m, r]), S(embed.slope[m, r]))
    end
    out = a.chain(x_buf, ps)
    return out, @inbounds(embed.B[r]), @inbounds(embed.B′[r])
end

# The state `(u, v, w)` of the slab at `τ` from the parts of a node: `NTuple` for `D ≤ 3`,
# in-place buffers for `D > 3`.
@inline function slab_state(Φa::NTuple{D}, wa::NTuple{D}, b::NTuple{D}, bx::NTuple{D},
        Φb::NTuple{D}, wb::NTuple{D}, τ, h) where {D}
    e = τ * (1 - τ)
    one_m_τ = 1 - τ
    one_m_2τ = 1 - 2τ
    u = ntuple(d -> one_m_τ * Φa[d] + τ * Φb[d] + e * b[d], Val(D))
    v = ntuple(d -> (Φb[d] - Φa[d] + one_m_2τ * b[d]) / h, Val(D))
    w = ntuple(d -> one_m_τ * wa[d] + τ * wb[d] + e * bx[d], Val(D))
    return u, v, w
end

@inline function slab_state!(u::Vector, v::Vector, w::Vector, Φa, wa, b, bx, Φb, wb, τ, h)
    e = τ * (1 - τ)
    one_m_τ = 1 - τ
    one_m_2τ = 1 - 2τ
    @inbounds for d in eachindex(u)
        u[d] = one_m_τ * Φa[d] + τ * Φb[d] + e * b[d]
        v[d] = (Φb[d] - Φa[d] + one_m_2τ * b[d]) / h
        w[d] = one_m_τ * wa[d] + τ * wb[d] + e * bx[d]
    end
    return u, v, w
end

# The state at the end of the step, τ = 1: `u` and `w` of θₙ₊₁ and `v = [Φₙ₊₁ − Φₙ − b]/h`.
@inline function end_state(Φa::NTuple{D}, wa::NTuple{D}, b::NTuple{D}, bx::NTuple{D},
        Φb::NTuple{D}, wb::NTuple{D}, h) where {D}
    return Φb, ntuple(d -> (Φb[d] - Φa[d] - b[d]) / h, Val(D)), wb
end

@inline function end_state!(u::Vector, v::Vector, w::Vector, Φa, wa, b, bx, Φb, wb, h)
    @inbounds for d in eachindex(u)
        u[d] = Φb[d]
        v[d] = (Φb[d] - Φa[d] - b[d]) / h
        w[d] = wb[d]
    end
    return u, v, w
end

# The kinetic anchor's energy `½ μ Σ_{j∈J} θ̇ⱼ(τ)²` over the nonlinear block, with
# `θ̇(τ) = (θₙ₊₁ − θₙ + (1 − 2τ) a)/h`.
function slab_anchor(method::TangentBubbleMethod, μ, θa, θb, a, τ, h)
    total = zero(promote_type(eltype(θa), eltype(θb), eltype(a), typeof(μ)))
    iszero(μ) && return total
    for j in method.lines.nonlinear
        θ̇ = (θb[j] - θa[j] + (1 - 2τ) * a[j]) / h
        total += θ̇^2
    end
    return μ * total / 2
end

function _alloc_a_nodes(::Type{Sa}, D::Int, n::Int) where {Sa}
    return (; Φa = Matrix{Sa}(undef, D, n), wa = Matrix{Sa}(undef, D, n),
        b = Matrix{Sa}(undef, D, n), bx = Matrix{Sa}(undef, D, n))
end

function _alloc_b_nodes(::Type{Sb}, D::Int, n::Int) where {Sb}
    return (; Φb = Matrix{Sb}(undef, D, n), wb = Matrix{Sb}(undef, D, n))
end

@inline function _alloc_chunk_a_buf(nθ::Int, ::Val{C}, ::Type{S}, D::Int,
        n::Int) where {C, S}
    return nθ ≥ C ? _alloc_a_nodes(Dual{GradientTag, S, C}, D, n) : nothing
end

@inline function _alloc_chunk_b_buf(nθ::Int, ::Val{C}, ::Type{S}, D::Int,
        n::Int) where {C, S}
    return nθ ≥ C ? _alloc_b_nodes(Dual{GradientTag, S, C}, D, n) : nothing
end

@inline _embed_node_scalar(::Type{S}, ::Nothing) where {S} = S
@inline function _embed_node_scalar(::Type{S}, ::SpatialEmbeddings{E}) where {S, E}
    return _is_running_error(E) ? promote_type(S, E) : S
end

# Evaluate `(Φb, wb)` of the right end `θb` across all `n` nodes into `b_buf`, decoupled from the
# problem's density and forcing so the quadrature loop compiles once per `(D, density, Sa, Sb)`.
function _eval_b_nodes!(b_buf, an::KernelNestedAnsatz, layout, span, D::Int, nodes, θb,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    n = length(nodes)
    Sb = eltype(b_buf.Φb)
    psb = _bubble_seeded_b(an, layout, θb, Sb)
    Φb, wb = b_buf.Φb, b_buf.wb
    bnd = an.x_boundary
    if embed isa SpatialEmbeddings
        X_in = _embed_input_for(embed, Sb)
        cb_all = an.kernels.value.fn(X_in, psb)
        cxb_all = an.kernels.slope.fn(X_in, psb)
        nin = size(embed.input, 1)
        @inbounds for r in 1:n
            B = embed.B[r]
            B′ = embed.B′[r]
            off = (r - 1) * nin
            for d in 1:D
                cd = cb_all[d, r]
                Φb[d, r] = Sb(_embedded_scale(bnd, B, cd))
                wb[d, r] = Sb(embedded_slope(bnd, B, B′, cd,
                    _batch_col_dot(cxb_all, d, off, embed.slope, r)))
            end
        end
    else
        @inbounds for r in 1:n
            input, slope, B, B′ = nested_embedding(an, Sb(nodes[r]), span)
            cb = an.kernels.value.fn(input, psb)
            cxb = an.kernels.slope.fn(input, psb)
            for d in 1:D
                Φb[d, r] = Sb(_embedded_scale(bnd, B, cb[d]))
                wb[d, r] = Sb(embedded_slope(
                    bnd, B, B′, cb[d], _row_dot(cxb, d, slope)))
            end
        end
    end
    return b_buf
end

function _eval_b_nodes!(
        b_buf, an::ForwardDiffNestedAnsatz, layout, span, D::Int, nodes, θb,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    n = length(nodes)
    Sb = eltype(b_buf.Φb)
    psb = _bubble_seeded_b(an, layout, θb, Sb)
    Φb, wb = b_buf.Φb, b_buf.wb
    bnd = an.x_boundary
    if embed isa SpatialEmbeddings
        xb_buf = _make_bubble_x_buf(an, embed, Sb, StateTag)
        @inbounds for r in 1:n
            out_b, B, B′ = _cached_bubble_fd_node(an, psb, embed, xb_buf, r, StateTag)
            for d in 1:D
                cb = value(StateTag, out_b[d])
                Φb[d, r] = Sb(_embedded_scale(bnd, B, cb))
                wb[d, r] = Sb(embedded_slope(
                    bnd, B, B′, cb, dual_partials(StateTag, out_b[d], 1)))
            end
        end
    else
        @inbounds for r in 1:n
            out_b = nested_field(an, psb, Dual{StateTag}(Sb(nodes[r]), one(Sb)), span)
            for d in 1:D
                Φb[d, r] = Sb(value(StateTag, out_b[d]))
                wb[d, r] = Sb(dual_partials(StateTag, out_b[d], 1))
            end
        end
    end
    return b_buf
end

function _eval_b_nodes(an::NestedSymbolicAnsatz, layout, span, D::Int, nodes, θb,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    Sb = _embed_node_scalar(promote_type(eltype(θb), T), embed)
    return _eval_b_nodes!(
        _alloc_b_nodes(Sb, D, length(nodes)), an, layout, span, D, nodes, θb, embed, T)
end

# Evaluate `(Φa, wa, b, bx)` of the left end `(θa, a)` across all `n` nodes into `a_buf`, decoupled
# from the problem's density and forcing.
function _eval_a_nodes!(
        a_buf, an::KernelNestedAnsatz, layout, span, D::Int, nodes, θa, a,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    n = length(nodes)
    Sa = eltype(a_buf.Φa)
    psa = _bubble_seeded_a(an, layout, θa, a, Sa)
    Φa, wa, b, bx = a_buf.Φa, a_buf.wa, a_buf.b, a_buf.bx
    bnd = an.x_boundary
    if embed isa SpatialEmbeddings
        X_in = _embed_input_for(embed, Sa)
        ca_all = an.kernels.value.fn(X_in, psa)
        cxa_all = an.kernels.slope.fn(X_in, psa)
        nin = size(embed.input, 1)
        @inbounds for r in 1:n
            B = embed.B[r]
            B′ = embed.B′[r]
            off = (r - 1) * nin
            for d in 1:D
                cd = ca_all[d, r]
                ua = _embedded_scale(bnd, B, cd)
                wa_e = embedded_slope(
                    bnd, B, B′, cd, _batch_col_dot(cxa_all, d, off, embed.slope, r))
                Φa[d, r] = Sa(value(TangentBubbleTag, ua))
                b[d, r] = Sa(dual_partials(TangentBubbleTag, ua, 1))
                wa[d, r] = Sa(value(TangentBubbleTag, wa_e))
                bx[d, r] = Sa(dual_partials(TangentBubbleTag, wa_e, 1))
            end
        end
    else
        @inbounds for r in 1:n
            input, slope, B, B′ = nested_embedding(an, Sa(nodes[r]), span)
            ca = an.kernels.value.fn(input, psa)
            cxa = an.kernels.slope.fn(input, psa)
            for d in 1:D
                ua = _embedded_scale(bnd, B, ca[d])
                wa_e = embedded_slope(bnd, B, B′, ca[d], _row_dot(cxa, d, slope))
                Φa[d, r] = Sa(value(TangentBubbleTag, ua))
                b[d, r] = Sa(dual_partials(TangentBubbleTag, ua, 1))
                wa[d, r] = Sa(value(TangentBubbleTag, wa_e))
                bx[d, r] = Sa(dual_partials(TangentBubbleTag, wa_e, 1))
            end
        end
    end
    return a_buf
end

function _eval_a_nodes!(
        a_buf, an::ForwardDiffNestedAnsatz, layout, span, D::Int, nodes, θa, a,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    n = length(nodes)
    Sa = eltype(a_buf.Φa)
    Ea = Dual{TangentBubbleTag, Sa, 1}
    psa = _bubble_seeded_a(an, layout, θa, a, Sa)
    Φa, wa, b, bx = a_buf.Φa, a_buf.wa, a_buf.b, a_buf.bx
    bnd = an.x_boundary
    if embed isa SpatialEmbeddings
        xa_buf = _make_bubble_x_buf(an, embed, Ea, StateTag)
        @inbounds for r in 1:n
            out_a, B, B′ = _cached_bubble_fd_node(an, psa, embed, xa_buf, r, StateTag)
            for d in 1:D
                ca = value(StateTag, out_a[d])
                ua = _embedded_scale(bnd, B, ca)
                wa_e = embedded_slope(
                    bnd, B, B′, ca, dual_partials(StateTag, out_a[d], 1))
                Φa[d, r] = Sa(value(TangentBubbleTag, ua))
                b[d, r] = Sa(dual_partials(TangentBubbleTag, ua, 1))
                wa[d, r] = Sa(value(TangentBubbleTag, wa_e))
                bx[d, r] = Sa(dual_partials(TangentBubbleTag, wa_e, 1))
            end
        end
    else
        @inbounds for r in 1:n
            out_a = nested_field(
                an, psa, Dual{StateTag}(Ea(Sa(nodes[r])), one(Ea)), span)
            for d in 1:D
                oa = value(StateTag, out_a[d])
                oxa = dual_partials(StateTag, out_a[d], 1)
                Φa[d, r] = Sa(value(TangentBubbleTag, oa))
                b[d, r] = Sa(dual_partials(TangentBubbleTag, oa, 1))
                wa[d, r] = Sa(value(TangentBubbleTag, oxa))
                bx[d, r] = Sa(dual_partials(TangentBubbleTag, oxa, 1))
            end
        end
    end
    return a_buf
end

function _eval_a_nodes(an::NestedSymbolicAnsatz, layout, span, D::Int, nodes, θa, a,
        embed::Union{Nothing, SpatialEmbeddings}, ::Type{T}) where {T}
    Sa = _embed_node_scalar(promote_type(eltype(θa), eltype(a), T), embed)
    return _eval_a_nodes!(
        _alloc_a_nodes(Sa, D, length(nodes)), an, layout, span, D, nodes, θa, a, embed, T)
end

# Slab field integral from pre-evaluated endpoint node tables `(a_nodes, b_nodes)`:
# independent of the chain, derivative mode, and embedding type.
function _slab_quad_integral_val(
        ::Val{D}, problem::LagrangianPDEProblem, nodes, weights,
        a_nodes, b_nodes, τs, Ws, h, tn) where {D}
    S = promote_type(eltype(a_nodes.Φa), eltype(b_nodes.Φb))
    field = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        wr = weights[r]
        Φa = ntuple(d -> @inbounds(a_nodes.Φa[d, r]), Val(D))
        wa = ntuple(d -> @inbounds(a_nodes.wa[d, r]), Val(D))
        b = ntuple(d -> @inbounds(a_nodes.b[d, r]), Val(D))
        bx = ntuple(d -> @inbounds(a_nodes.bx[d, r]), Val(D))
        Φb = ntuple(d -> @inbounds(b_nodes.Φb[d, r]), Val(D))
        wb = ntuple(d -> @inbounds(b_nodes.wb[d, r]), Val(D))
        params = point_parameters(problem.params, xr)
        for q in eachindex(τs)
            u, v, w = slab_state(Φa, wa, b, bx, Φb, wb, τs[q], h)
            density = node_lagrangian(problem.density, u, v, w, params)
            if problem.forcing !== nothing
                f = forcing_value(problem, tn + h * τs[q], xr)
                for d in 1:D
                    density += forcing_component(problem, f, d) * u[d]
                end
            end
            field += Ws[q] * wr * density
        end
    end
    return field
end

function _slab_quad_integral_vec(
        D::Int, problem::LagrangianPDEProblem, nodes, weights,
        a_nodes, b_nodes, τs, Ws, h, tn)
    Sa = eltype(a_nodes.Φa)
    Sb = eltype(b_nodes.Φb)
    S = promote_type(Sa, Sb)
    Φa, wa, b, bx = Vector{Sa}(undef, D), Vector{Sa}(undef, D), Vector{Sa}(undef, D),
    Vector{Sa}(undef, D)
    Φb, wb = Vector{Sb}(undef, D), Vector{Sb}(undef, D)
    u, v, w = Vector{S}(undef, D), Vector{S}(undef, D), Vector{S}(undef, D)
    field = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        wr = weights[r]
        @inbounds for d in 1:D
            Φa[d] = a_nodes.Φa[d, r]
            wa[d] = a_nodes.wa[d, r]
            b[d] = a_nodes.b[d, r]
            bx[d] = a_nodes.bx[d, r]
            Φb[d] = b_nodes.Φb[d, r]
            wb[d] = b_nodes.wb[d, r]
        end
        params = point_parameters(problem.params, xr)
        for q in eachindex(τs)
            slab_state!(u, v, w, Φa, wa, b, bx, Φb, wb, τs[q], h)
            density = node_lagrangian(problem.density, u, v, w, params)
            if problem.forcing !== nothing
                f = forcing_value(problem, tn + h * τs[q], xr)
                for d in 1:D
                    density += forcing_component(problem, f, d) * u[d]
                end
            end
            field += Ws[q] * wr * density
        end
    end
    return field
end

"""
    slab_action(method, problem, θₙ, θₙ₊₁, a, tₙ)
    slab_action(method, problem, nodes, weights, θₙ, θₙ₊₁, a, tₙ)

The slab action `S(θₙ, θₙ₊₁, a)` of a [`TangentBubbleMethod`](@ref) for the step that starts at
`tₙ`, on the rule of the method's ansatz or on the given `nodes` and `weights`: the density of the
chord plus the bubble on the two Gauss nodes in `τ`, with the forcing at their times, and the
kinetic anchor on `θ̇(τ)`. It throws an `ArgumentError` for amplitudes `a` of another length than
`θₙ`.
"""
function slab_action(method::TangentBubbleMethod, problem::LagrangianPDEProblem, θa, θb, a,
        tn)
    nodes, weights = nested_quadrature(ansatz(method), problem)
    return slab_action(method, problem, nodes, weights, θa, θb, a, tn, nothing)
end

function slab_action(method::TangentBubbleMethod, problem::LagrangianPDEProblem, nodes,
        weights, θa, θb, a, tn)
    return slab_action(method, problem, nodes, weights, θa, θb, a, tn, nothing)
end

function slab_action(method::TangentBubbleMethod, problem::LagrangianPDEProblem{T}, nodes,
        weights, θa, θb, a, tn, embed::Union{Nothing, SpatialEmbeddings},
        a_cache = nothing, b_cache = nothing, work_buf = nothing) where {T}
    Base.require_one_based_indexing(nodes, weights, θa, θb, a)
    length(a) == length(θa) ||
        throw(ArgumentError("the amplitudes must have one entry per parameter, " *
                            "$(length(θa)), got $(length(a))"))
    length(θb) == length(θa) || throw(DimensionMismatch(
        "slab_action: θb has length $(length(θb)), expected $(length(θa))"))
    length(nodes) == length(weights) || throw(DimensionMismatch(
        "slab_action: nodes has length $(length(nodes)), weights $(length(weights))"))
    an = ansatz(method)
    D = components(problem)
    _ansatz_components(an) == D || throw(DimensionMismatch(
        "slab_action: the ansatz has $(_ansatz_components(an)) components and the " *
        "problem $(D)"))
    _check_embeddings(embed, an, length(nodes))
    span = xspan(problem)
    layout = method.lines.layout
    h = timestep(problem)
    τs, Ws = gauss_legendre(2, T)
    a_nodes = if a_cache !== nothing
        a_cache
    elseif work_buf !== nothing && haskey(work_buf, :Φa) &&
           eltype(work_buf.Φa) ===
           _embed_node_scalar(promote_type(eltype(θa), eltype(a), T), embed)
        _eval_a_nodes!(work_buf, an, layout, span, D, nodes, θa, a, embed, T)
    else
        _eval_a_nodes(an, layout, span, D, nodes, θa, a, embed, T)
    end
    b_nodes = if b_cache !== nothing
        b_cache
    elseif work_buf !== nothing && haskey(work_buf, :Φb) &&
           eltype(work_buf.Φb) === _embed_node_scalar(promote_type(eltype(θb), T), embed)
        _eval_b_nodes!(work_buf, an, layout, span, D, nodes, θb, embed, T)
    else
        _eval_b_nodes(an, layout, span, D, nodes, θb, embed, T)
    end
    field = if D == 1
        _slab_quad_integral_val(Val(1), problem, nodes, weights, a_nodes, b_nodes, τs, Ws,
            h, tn)
    elseif D == 2
        _slab_quad_integral_val(Val(2), problem, nodes, weights, a_nodes, b_nodes, τs, Ws,
            h, tn)
    elseif D == 3
        _slab_quad_integral_val(Val(3), problem, nodes, weights, a_nodes, b_nodes, τs, Ws,
            h, tn)
    else
        _slab_quad_integral_vec(D, problem, nodes, weights, a_nodes, b_nodes, τs, Ws, h, tn)
    end
    S = promote_type(eltype(a_nodes.Φa), eltype(b_nodes.Φb))
    μ = T(method.lines.μ)
    anchor = zero(S)
    for q in eachindex(τs)
        anchor += Ws[q] * slab_anchor(method, μ, θa, θb, a, τs[q], h)
    end
    return h * (field + anchor)
end

function _slab_gradient_chunk!(g::AbstractVector, method::TangentBubbleMethod,
        problem::LagrangianPDEProblem{T}, nodes, weights, θa, θb, a, tn,
        ::Val{side}, embed, a_cache, b_cache, work_buf, offset::Int,
        ::Val{C}) where {T, side, C}
    S = _embed_node_scalar(promote_type(eltype(θa), eltype(θb), eltype(a), T), embed)
    TT = GradientTag
    y = side == 1 ? θa : side == 2 ? θb : a
    nθ = length(y)
    SG = Dual{TT, S, C}
    seeded = Vector{SG}(undef, nθ)
    @inbounds for j in 1:nθ
        seeded[j] = _chunk_dual(TT, Val(C), S(y[j]), j, offset, one(S))
    end
    action = side == 1 ?
             slab_action(method, problem, nodes, weights, seeded, θb, a, tn, embed,
        nothing, b_cache, work_buf) :
             side == 2 ?
             slab_action(method, problem, nodes, weights, θa, seeded, a, tn, embed,
        a_cache, nothing, work_buf) :
             slab_action(method, problem, nodes, weights, θa, θb, seeded, tn, embed,
        nothing, b_cache, work_buf)
    @inbounds for k in 1:C
        g[offset + k] = dual_partials(TT, action, k)
    end
    return nothing
end

function _slab_gradient_chunks!(g::AbstractVector, method::TangentBubbleMethod,
        problem::LagrangianPDEProblem{T}, nodes, weights, θa, θb, a, tn,
        ::Val{side}, embed, cap::Val, precomputed = nothing,
        work_buf = nothing) where {T, side}
    nθ = side == 1 ? length(θa) : side == 2 ? length(θb) : length(a)
    an = ansatz(method)
    layout = method.lines.layout
    span = xspan(problem)
    D = components(problem)
    S = _embed_node_scalar(promote_type(eltype(θa), eltype(θb), eltype(a), T), embed)
    a_cache = side == 2 ?
              (precomputed === nothing ?
               _eval_a_nodes(an, layout, span, D, nodes, θa, a, embed, T) : precomputed) :
              nothing
    b_cache = (side == 1 || side == 3) ?
              (precomputed === nothing ?
               _eval_b_nodes(an, layout, span, D, nodes, θb, embed, T) : precomputed) :
              nothing
    buf = if work_buf !== nothing
        work_buf
    elseif side == 2
        _alloc_chunk_b_buf(nθ, cap, S, D, length(nodes))
    else
        _alloc_chunk_a_buf(nθ, cap, S, D, length(nodes))
    end
    _run_chunks!(nθ, cap) do offset, vc
        _slab_gradient_chunk!(g, method, problem, nodes, weights, θa, θb, a, tn,
            Val(side), embed, a_cache, b_cache, buf, offset, vc)
    end
    return g
end

# The gradient of the slab action with respect to `θₙ` for `side = Val(1)`, to `θₙ₊₁` for
# `Val(2)` and to `a` for `Val(3)`, into `g`: chunked forward-mode passes of up to
# `MOL_CHUNK_SIZE` partials (width 1 for nested `Dual` or `RunningError` inputs).
function slab_gradient!(g::AbstractVector, method::TangentBubbleMethod,
        problem::LagrangianPDEProblem{T}, nodes, weights, θa, θb, a, tn,
        ::Val{side}) where {T, side}
    return slab_gradient!(g, method, problem, nodes, weights, θa, θb, a, tn, Val(side),
        nothing, nothing, nothing)
end

function slab_gradient!(g::AbstractVector, method::TangentBubbleMethod,
        problem::LagrangianPDEProblem{T}, nodes, weights, θa, θb, a, tn,
        ::Val{side}, embed::Union{Nothing, SpatialEmbeddings},
        precomputed = nothing, work_buf = nothing) where {T, side}
    (side === 1 || side === 2 || side === 3) ||
        throw(ArgumentError(
            "slab_gradient!: side must be Val(1), Val(2), or Val(3), got Val($(repr(side)))"))
    Base.require_one_based_indexing(g, nodes, weights, θa, θb, a)
    nθ = length(θa)
    length(g) == nθ || throw(DimensionMismatch(
        "slab_gradient!: g has length $(length(g)), expected $(nθ)"))
    length(θb) == nθ || throw(DimensionMismatch(
        "slab_gradient!: θb has length $(length(θb)), expected $(nθ)"))
    length(a) == nθ || throw(DimensionMismatch(
        "slab_gradient!: a has length $(length(a)), expected $(nθ)"))
    length(nodes) == length(weights) || throw(DimensionMismatch(
        "slab_gradient!: nodes has length $(length(nodes)), weights $(length(weights))"))
    an = ansatz(method)
    _ansatz_components(an) == components(problem) || throw(DimensionMismatch(
        "slab_gradient!: the ansatz has $(_ansatz_components(an)) components and the " *
        "problem $(components(problem))"))
    _check_embeddings(embed, an, length(nodes))
    nθ == 0 && return g
    S = _embed_node_scalar(promote_type(eltype(θa), eltype(θb), eltype(a), T), embed)
    cap = _action_chunk_cap(S)
    if nθ > 1 && (_might_alias(g, θa) || _might_alias(g, θb) || _might_alias(g, a))
        return _slab_gradient_chunks!(g, method, problem, nodes, weights,
            copy(θa), copy(θb), copy(a), tn, Val(side), embed, cap, precomputed, work_buf)
    end
    return _slab_gradient_chunks!(g, method, problem, nodes, weights, θa, θb, a, tn,
        Val(side), embed, cap, precomputed, work_buf)
end

function _bubble_field_val!(::Val{D}, state::F, u::AbstractVector, v::AbstractVector,
        w::AbstractVector, a_nodes, b_nodes, n::Int) where {D, F}
    @inbounds for i in 1:n
        Φa = ntuple(d -> a_nodes.Φa[d, i], Val(D))
        wa = ntuple(d -> a_nodes.wa[d, i], Val(D))
        b = ntuple(d -> a_nodes.b[d, i], Val(D))
        bx = ntuple(d -> a_nodes.bx[d, i], Val(D))
        Φb = ntuple(d -> b_nodes.Φb[d, i], Val(D))
        wb = ntuple(d -> b_nodes.wb[d, i], Val(D))
        ui, vi, wi = state(Φa, wa, b, bx, Φb, wb)
        for d in 1:D
            k = (d - 1) * n + i
            u[k] = ui[d]
            v[k] = vi[d]
            w[k] = wi[d]
        end
    end
    return nothing
end

function _bubble_field_vec!(D::Int, state!::F, u::AbstractVector, v::AbstractVector,
        w::AbstractVector, a_nodes, b_nodes, n::Int, ::Type{T}) where {F, T}
    Φa, wa, b, bx = Vector{T}(undef, D), Vector{T}(undef, D), Vector{T}(undef, D),
    Vector{T}(undef, D)
    Φb, wb = Vector{T}(undef, D), Vector{T}(undef, D)
    ui, vi, wi = Vector{T}(undef, D), Vector{T}(undef, D), Vector{T}(undef, D)
    @inbounds for i in 1:n
        for d in 1:D
            Φa[d] = a_nodes.Φa[d, i]
            wa[d] = a_nodes.wa[d, i]
            b[d] = a_nodes.b[d, i]
            bx[d] = a_nodes.bx[d, i]
            Φb[d] = b_nodes.Φb[d, i]
            wb[d] = b_nodes.wb[d, i]
        end
        state!(ui, vi, wi, Φa, wa, b, bx, Φb, wb)
        for d in 1:D
            k = (d - 1) * n + i
            u[k] = ui[d]
            v[k] = vi[d]
            w[k] = wi[d]
        end
    end
    return nothing
end

# The state of the slab at `points` from `state` (`slab_state` at one `τ` or `end_state`), into
# `u`, `v` and `w`, component-major.
function bubble_field!(state::F, state!::G, u::AbstractVector, v::AbstractVector,
        w::AbstractVector, method::TangentBubbleMethod, problem::LagrangianPDEProblem{T},
        points, θa, θb, a,
        embed::Union{Nothing, SpatialEmbeddings} = nothing) where {F, G, T}
    Base.require_one_based_indexing(u, v, w, points, θa, θb, a)
    an = ansatz(method)
    n = length(points)
    D = components(problem)
    _ansatz_components(an) == D || throw(DimensionMismatch(
        "bubble_field!: the ansatz has $(_ansatz_components(an)) components and the " *
        "problem $(D)"))
    expected = D * n
    (length(u) == expected && length(v) == expected && length(w) == expected) ||
        throw(DimensionMismatch(
            "bubble_field!: u, v, w have lengths ($(length(u)), $(length(v)), $(length(w))), " *
            "expected $(expected)"))
    nθ = length(θa)
    length(θb) == nθ || throw(DimensionMismatch(
        "bubble_field!: θb has length $(length(θb)), expected $(nθ)"))
    length(a) == nθ || throw(DimensionMismatch(
        "bubble_field!: a has length $(length(a)), expected $(nθ)"))
    _check_embeddings(embed, an, n)
    span = xspan(problem)
    layout = method.lines.layout
    a_nodes = _eval_a_nodes(an, layout, span, D, points, θa, a, embed, T)
    b_nodes = _eval_b_nodes(an, layout, span, D, points, θb, embed, T)
    if D == 1
        _bubble_field_val!(Val(1), state, u, v, w, a_nodes, b_nodes, n)
    elseif D == 2
        _bubble_field_val!(Val(2), state, u, v, w, a_nodes, b_nodes, n)
    elseif D == 3
        _bubble_field_val!(Val(3), state, u, v, w, a_nodes, b_nodes, n)
    else
        _bubble_field_vec!(D, state!, u, v, w, a_nodes, b_nodes, n, T)
    end
    return nothing
end

"""
    TangentBubbleCache{ST}

The cache of a [`TangentBubbleMethod`](@ref): the nodes and the weights of the ansatz's rule, the
nodes of the output grid, the initial parameters `θ⁰`, velocity `θ̇⁰` and momentum `p₀` of the
method of lines; the parameters `θₙ`, the momentum `pₙ` and the amplitudes `a` of the last step
and the parameters `θₙ₋₁` before them; the solver's vector `[θₙ₊₁; a]`; the trace of the last
step; the record of the solve of every step; in `roundoff_x` and `roundoff_b`, the iterate and the
residual of the evaluation of [`roundoff_bound`](@ref), in the cache of element type
`RunningError{T}`, empty in every other cache; and precomputed [`SpatialEmbeddings`](@ref) at the
quadrature nodes and the output grid (`grid_embeddings` empty in a `RunningError{T}` cache).
"""
mutable struct TangentBubbleCache{ST} <: ParameterStepCache{ST}
    nodes::Vector{ST}
    weights::Vector{ST}
    grid::Vector{ST}
    θ0::Vector{ST}
    θ̇0::Vector{ST}
    p0::Vector{ST}
    θ::Vector{ST}
    p::Vector{ST}
    previous::Vector{ST}
    a::Vector{ST}
    x::Vector{ST}
    trace_u::Vector{ST}
    trace_v::Vector{ST}
    trace_w::Vector{ST}
    trace_θ::Vector{ST}
    trace_a::Vector{ST}
    anchor::ST
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    node_embeddings::SpatialEmbeddings{ST}
    grid_embeddings::SpatialEmbeddings{ST}
end

# The cache of the method of lines runs the checks and gives the start; its vectors are the cache's
# own, so that no two fields share an array.
function Cache{ST}(problem::LagrangianPDEProblem, method::TangentBubbleMethod;
        kwargs...) where {ST}
    start = Cache{ST}(problem, method.lines; kwargs...)
    P = length(start.θ0)
    n = length(start.trace_u)
    return TangentBubbleCache{ST}(start.nodes, start.weights, start.grid, start.θ0,
        start.θ̇0, start.p0, start.θ, start.p, start.previous, zeros(ST, P),
        [start.x; zeros(ST, P)], zeros(ST, n), zeros(ST, n), zeros(ST, n), zeros(ST, P),
        zeros(ST, P), zero(ST), Int[], ST[], ST[], ST[], Bool[], 0, ST[], ST[],
        start.node_embeddings, start.grid_embeddings)
end

CacheType(ST, problem::LagrangianPDEProblem, ::TangentBubbleMethod) = TangentBubbleCache{ST}

function Base.show(io::IO, cache::TangentBubbleCache{ST}) where {ST}
    print(io, "TangentBubbleCache{$ST} with $(length(cache.θ)) parameters")
end

"""
    reset!(cache::TangentBubbleCache)

The [`reset!`](@ref) of a [`ParameterStepCache`](@ref), and zero amplitudes `a` and `trace_a`.
"""
function reset!(c::TangentBubbleCache)
    fill!(c.a, 0)
    fill!(c.trace_a, 0)
    return invoke(reset!, Tuple{ParameterStepCache}, c)
end

"""
    top_trace(cache::TangentBubbleCache)

The trace of the last step: the slab's state `(u, v, w)` at `τ = ½` at the nodes of the ansatz's
rule, component-major, the anchor's energy there as `anchor`, the mean `(θₙ + θₙ₊₁)/2` as `θ` and
the amplitudes as `a`, zero in a new or reset cache.
"""
function top_trace(c::TangentBubbleCache)
    return (u = c.trace_u, v = c.trace_v, w = c.trace_w, anchor = c.anchor, θ = c.trace_θ,
        a = c.trace_a)
end

# The start time of the step that `sol` ends, read only where the problem has a forcing, so that
# an unforced step takes `sol = nothing`.
function step_start(problem::LagrangianPDEProblem{T}, sol) where {T}
    problem.forcing === nothing && return zero(T)
    return T(first(sol.t) - timestep(problem))
end

"""
    residual!(b, x, sol, params, int)

The step equations of a [`TangentBubbleMethod`](@ref) for `x = [θₙ₊₁; a]`: `∂S/∂θₙ + pₙ` in the
first `P` entries and `∂S/∂a` in the last `P`, with `θₙ` and `pₙ` of the cache.
"""
function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:TangentBubbleMethod, <:LagrangianPDEProblem}) where {ST}
    c = cache(int)
    p = problem(int)
    m = method(int)
    P = length(c.θ)
    θb = view(x, 1:P)
    a = view(x, (P + 1):(2P))
    tn = step_start(p, sol)
    embed = _residual_embeddings(int, c, ST)
    T = datatype(p)
    D = components(p)
    S = promote_type(eltype(c.θ), ST, T)
    cap = _action_chunk_cap(S)
    b_cache = _eval_b_nodes(
        ansatz(m), m.lines.layout, xspan(p), D, c.nodes, θb, embed, T)
    a_buf = _alloc_chunk_a_buf(P, cap, S, D, length(c.nodes))
    slab_gradient!(view(b, 1:P), m, p, c.nodes, c.weights, c.θ, θb, a, tn, Val(1),
        embed, b_cache, a_buf)
    slab_gradient!(view(b, (P + 1):(2P)), m, p, c.nodes, c.weights, c.θ, θb, a, tn, Val(3),
        embed, b_cache, a_buf)
    for i in 1:P
        b[i] += c.p[i]
    end
    return nothing
end

"""
    initial_guess!(sol, history, params, int)

The guess of a step of a [`TangentBubbleMethod`](@ref): `θₙ₊₁ = 2θₙ − θₙ₋₁` and the last step's
amplitudes, and `θ⁰ + h θ̇⁰` with zero amplitudes for the first step of a run.
"""
function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:TangentBubbleMethod, <:LagrangianPDEProblem})
    c = cache(int)
    P = length(c.θ)
    θb = view(c.x, 1:P)
    a = view(c.x, (P + 1):(2P))
    if c.steps == 0
        θb .= c.θ0 .+ timestep(problem(int)) .* c.θ̇0
        fill!(a, 0)
    else
        θb .= 2 .* c.θ .- c.previous
        a .= c.a
    end
    return nothing
end

"""
    update!(sol, params, x, int)

Write the step that ends at `x = [θₙ₊₁; a]` into the solution and the cache of a
[`TangentBubbleMethod`](@ref): the momentum `pₙ₊₁ = ∂S/∂θₙ₊₁`, the trace at `τ = ½`, the solution
at the end of the step on the output grid, and `θₙ₊₁`, `a` and `pₙ₊₁` as the cache's last step.
"""
function update!(sol, params, x::AbstractVector,
        int::GeometricIntegrator{<:TangentBubbleMethod, <:LagrangianPDEProblem})
    c = cache(int)
    p = problem(int)
    m = method(int)
    T = eltype(c.θ)
    h = timestep(p)
    P = length(c.θ)
    θb = x[1:P]
    a = x[(P + 1):(2P)]
    momentum = similar(c.p)
    slab_gradient!(momentum, m, p, c.nodes, c.weights, c.θ, θb, a, step_start(p, sol),
        Val(2), c.node_embeddings)
    half = T(1) / 2
    bubble_field!((parts...) -> slab_state(parts..., half, h),
        (u, v, w, parts...) -> slab_state!(u, v, w, parts..., half, h),
        c.trace_u, c.trace_v, c.trace_w, m, p, c.nodes, c.θ, θb, a, c.node_embeddings)
    c.trace_θ .= (c.θ .+ θb) ./ 2
    copyto!(c.trace_a, a)
    c.anchor = slab_anchor(m, T(m.lines.μ), c.θ, θb, a, half, h)
    bubble_field!((parts...) -> end_state(parts..., h),
        (u, v, w, parts...) -> end_state!(u, v, w, parts..., h),
        sol.u, sol.v, sol.w, m, p, c.grid, c.θ, θb, a, c.grid_embeddings)
    copyto!(c.previous, c.θ)
    copyto!(c.θ, θb)
    copyto!(c.a, a)
    copyto!(c.p, momentum)
    c.steps += 1
    return nothing
end
