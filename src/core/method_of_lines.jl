"""
    ParameterStepMethod <: SpaceTimeMethod

A method whose step solves for the parameters of its ansatz at the end of the step, from those of
the last step: [`MethodOfLines`](@ref) and [`TangentBubbleMethod`](@ref), whose steps also carry a
momentum, and [`LeafMethod`](@ref). They share the default solver and its options, the step
[`integrate_step!`](@ref), and the [`solve_stats`](@ref) of their caches, each a
[`ParameterStepCache`](@ref).
"""
abstract type ParameterStepMethod <: SpaceTimeMethod end

"""
    MethodOfLines(ansatz::NestedSymbolicAnsatz, parameters::AbstractVector;
        anchor = :kinetic, μ = 0, gauge_check = true) <: SpaceTimeMethod
    MethodOfLines(ansatz::MovingAtomAnsatz, parameters::AbstractVector;
        anchor = :kinetic, μ = 0, gauge_check = true) <: SpaceTimeMethod

The method of lines of a [`NestedSymbolicAnsatz`](@ref): the field `u(t, x) = chain(embed(x); θ(t))`
with the chain's flat parameters `θ` as the unknowns of time, `θ` linear in time on each step, a
midpoint discrete action and momentum matching through the discrete Legendre transform; or of a
[`MovingAtomAnsatz`](@ref), whose amplitudes, centres and widths, or a breather's `(A, η)`, are the
unknowns `θ` of the same step. `parameters` are the initial parameters `θ⁰`, and
[`integrate`](@ref) advances them.

# The step

For a step `[tₙ, tₙ₊₁]` of length `h`, with `θₘ = (θₙ + θₙ₊₁)/2`, `θ̇ = (θₙ₊₁ − θₙ)/h` and
`tₘ = tₙ + h/2`, the discrete action is `S(θₙ, θₙ₊₁) = h L̄(θₘ, θ̇, tₘ)` with

```math
L̄(θ, θ̇, t) = \\sum_r w_r \\left[L(u_r, v_r, w_r, p(x_r)) + f(t, x_r) \\cdot u_r\\right] + A(θ, θ̇),
```

where `u_r = u(x_r; θ)`, `v_r = ∂u/∂θ(x_r; θ) θ̇` and `w_r = ∂ₓu(x_r; θ)` at the nodes `x_r` and
weights `w_r` of the ansatz's rule, `p(x_r)` the problem's parameters at `x_r` as
[`point_parameters`](@ref) gives them, and `f` the problem's forcing, zero where it has none. The
anchor `A` acts on the indices `J` of the ansatz's nonlinear block: all parameters of a chain but
those of a linear last layer, the centres and the widths of Gaussian atoms, and both parameters of
a breather:

- `anchor = :kinetic`: `A = ½ μ Σ_{j∈J} θ̇ⱼ²`;
- `anchor = :positional`: `A = −½ μ Σ_{j∈J} (θⱼ − θ⁰ⱼ)²`.

At `μ = 0`, or with an empty nonlinear block, the anchor has no effect. A step solves
`∂S/∂θₙ(θₙ, θₙ₊₁) + pₙ = 0` for `θₙ₊₁` and sets `pₙ₊₁ = ∂S/∂θₙ₊₁(θₙ, θₙ₊₁)`. The run starts from
`p₀ = ∂L̄/∂θ̇(θ⁰, θ̇⁰, t₀)`, where `θ̇⁰` is the weighted least-squares solution of
`∂u/∂θ(x_r; θ⁰) θ̇⁰ = v₀(x_r)` at the nodes of the rule, the projection of the problem's initial
velocity onto the tangent space. The guess of a step is `2θₙ − θₙ₋₁`, and `θ⁰ + h θ̇⁰` for the
first.

The first derivatives of a nested symbolic chain at a node, in its input and in its flat
parameters, are those that the keyword `derivatives` of [`NestedSymbolicAnsatz`](@ref) selects: a
forward-mode pass of ForwardDiff for `:forwarddiff`, and the kernels of SymbolicNeuralNetworks that
its constructor builds for `:symbolic`; those of a [`MovingAtomAnsatz`](@ref) are ForwardDiff's.
The two selections agree to round-off and never bit for bit, two builds of one chain's
kernels can differ in the order of the terms of their sums, and the two
selections differ outside the domain of a function of the chain, where the kernels return `NaN`
and ForwardDiff throws a `DomainError`. Every higher derivative is ForwardDiff's over them: the
gradients of the action and of the averaged Lagrangian and the Jacobian of the step equation.

# The solve

The default solver is GeometricSolvers' `Newton` with an LU linear solve, `Backtracking` and the
Jacobian of the step equation by ForwardDiff, at the [`default_options`](@ref) of the method, whose
`f_abstol` the solve of a step raises by the [`roundoff_bound`](@ref) of its step equation at the
guess. The bound evaluates the field in [`RunningError`](@ref) arithmetic, which has no method for
the piecewise and rounding functions, such as `mod2pi`, nor for the functions of other modules
except `erf`: a chain that calls one runs at a tolerance that the caller names, which turns the
bound off (see [`roundoff_bounded`](@ref)). A step has converged where its solve passes the
residual test, status `SUCCESS`, or stalls at the round-off of `θ` with its last step within the
step test and the residual test failing, which GeometricSolvers reports as `STALLED`, and its
residual at most the Frobenius norm of the step equation's Jacobian times the bound of the step
test. The step returns such a status with the code `SUCCESS`, as [`step_status`](@ref) does, so that
GeometricIntegratorsBase's run accepts the step, and every other status as the solver returned
it; [`solve_stats`](@ref) records whether the returned code is `SUCCESS`, and the solve's residual
norm and the bound beside it.

# The output

The solution of a step holds `u` and `w` of `θₙ₊₁`, and `v = ∂u/∂θ(θₙ₊₁) θ̇`, at the nodes of
[`xgrid`](@ref), component-major. The trace of a step, which [`top_trace`](@ref) gives, is the
step's midpoint state `(u, v, w)` of `(θₘ, θ̇)` at the nodes of the rule, with the energy of the
anchor as `anchor`: `½ μ Σ_{j∈J} θ̇ⱼ²` for the kinetic anchor and `½ μ Σ_{j∈J} (θⱼ − θ⁰ⱼ)²` for the
positional one, at the midpoint, and the midpoint parameters `θₘ` as `θ`.
[`energy_error`](@ref) reads it. The overlap of moving atoms is monitored from `θ`: the singular
values of their equilibrated mass at `θₘ`, [`atom_mass`](@ref), which
[`legendre_nondegeneracy`](@ref) gives, and the collapse of an amplitude by
[`atom_amplitude`](@ref).

# The checks

The constructor throws an `ArgumentError` for parameters of another length than the chain's, for
a parameter that is not finite, for a `μ` that is negative or not finite, each as the `Float64`
that the method stores, and for an `anchor` other than `:kinetic` and `:positional`. For a
[`MovingAtomAnsatz`](@ref) it throws an `ArgumentError` for parameters of another length than the
ansatz's, for an entry that is not a real number or is a `Bool`, before the conversion to
`Float64`, and, after it, for a parameter that is not finite, a Gaussian width that is not
positive and a breather's `η` that is not positive; its cache throws a `DimensionMismatch` for a
problem of more than one component, and repeats the checks of finiteness and positivity on the
parameters in the element type of the problem. The cache,
which `GeometricIntegrator` and [`integrate`](@ref) build, throws a `DimensionMismatch` where the
chain's output dimension differs from the problem's components or its input dimension from the
embedding's, and an `ArgumentError` for `Periodic()`
with a `quadrature_span` other than the problem's `xspan`, for `Dirichlet()` on a problem whose side
data of `u` at a time `t₀ + n h` of the run, `n = 0, …, ntime(problem)`, exceeds
`√eps(T) max(1, max|u₀|)` in absolute value, and, with
`gauge_check = true`, where the tangent map `∂u/∂θ(x_r; θ⁰)` at the nodes of the rule has a
nullity above zero. The gauge check evaluates the tangent map in `Float64` whatever the element type
of the problem, scales each nonzero column to unit norm, and counts the singular values at most
`1e-11` times the largest, as [`gauge_nullity_audit`](@ref) does: a gauge is a property of the
ansatz, not of the precision or of the amplitude of the field. A zero column counts as a gauge.
For moving atoms the check refuses coincident atoms, a zero amplitude, a breather of zero
amplitude and a width far below the spacing of the nodes, and does not refuse a near overlap,
which the trace's `θ` monitors.
"""
struct MethodOfLines{A <: Union{NestedSymbolicAnsatz, MovingAtomAnsatz}, L} <:
       ParameterStepMethod
    ansatz::A
    parameters::Vector{Float64}
    layout::L
    nonlinear::UnitRange{Int}
    anchor::Symbol
    μ::Float64
    gauge_check::Bool
end

# The anchor's weight as the Float64 that the method stores, after the checks of the anchor and of
# its weight.
function anchor_weight(anchor, μ::Real)
    (anchor === :kinetic || anchor === :positional) ||
        throw(ArgumentError("anchor must be :kinetic or :positional, got $(repr(anchor))"))
    # the checks read the stored Float64 values, which a finite wider number can overflow
    weight = Float64(μ)
    (isfinite(weight) && weight ≥ 0) ||
        throw(ArgumentError("μ must be finite and non-negative, got $(μ)"))
    return weight
end

function MethodOfLines(ansatz::NestedSymbolicAnsatz, parameters::AbstractVector;
        anchor = :kinetic, μ::Real = 0, gauge_check::Bool = true)
    weight = anchor_weight(anchor, μ)
    layout, partition = chain_layout(ansatz.chain, Float64)
    length(parameters) == length(layout) ||
        throw(ArgumentError("the chain has $(length(layout)) parameters, got " *
                            "$(length(parameters))"))
    θ0 = Vector{Float64}(parameters)
    all(isfinite, θ0) ||
        throw(ArgumentError("the parameters must be finite, got $(parameters)"))
    return MethodOfLines(ansatz, θ0, layout, partition.nonlinear, anchor, weight,
        gauge_check)
end

# The moving-atom ansatz reads its flat parameters, so its layout is `nothing`.
function MethodOfLines(ansatz::MovingAtomAnsatz, parameters::AbstractVector;
        anchor = :kinetic, μ::Real = 0, gauge_check::Bool = true)
    weight = anchor_weight(anchor, μ)
    n = atom_parameters(ansatz)
    length(parameters) == n ||
        throw(ArgumentError("the moving-atom ansatz has $(n) parameters, got " *
                            "$(length(parameters))"))
    all(θ -> θ isa Real && !(θ isa Bool), parameters) ||
        throw(ArgumentError("the parameters must be real numbers other than Bool, got " *
                            "$(parameters)"))
    θ0 = Vector{Float64}(parameters)
    check_atom_parameters(ansatz, θ0, parameters, "")
    return MethodOfLines(ansatz, θ0, nothing, atom_nonlinear(ansatz), anchor, weight,
        gauge_check)
end

ansatz(method::MethodOfLines) = method.ansatz

function Base.show(io::IO, method::MethodOfLines)
    print(io, "MethodOfLines with $(length(method.parameters)) parameters, ",
        "anchor = $(repr(method.anchor)), μ = $(method.μ)")
end

function default_solver(::ParameterStepMethod)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.Backtracking())
end

newton_cut(::ParameterStepMethod, ::Type) = nothing

"""
    default_options(method::ParameterStepMethod, problem)

The solver options of a [`ParameterStepMethod`](@ref): GeometricIntegratorsBase's
`default_options` with `f_abstol = 8 eps(T)`, `f_reltol = 0` and `x_reltol = 4 eps(T)` in the
element type `T` of the problem, and the max norm in the residual test. A step converges at the
[`roundoff_bound`](@ref) of its step equations in that norm, `eps(T) ‖m‖∞`, which the solve adds to
`f_abstol` (see [`has_roundoff_bound`](@ref)), so that the stop scales with the state as the
residual's floor does. A step can also stop at the round-off of its unknowns, which
[`step_status`](@ref) reads.
"""
function default_options(::ParameterStepMethod, problem::GeometricProblem)
    T = datatype(problem)
    return (min_iterations = 1, f_abstol = 8 * eps(T), f_reltol = zero(T),
        x_reltol = 4 * eps(T), norm = GeometricSolvers.MaxNorm())
end

"""
    MethodOfLinesTag{L}

The ForwardDiff tag of the derivatives of a method of lines at the level `L` of their nesting:
`GradientTag`, level 1, for a gradient of the action or of the averaged Lagrangian, and `StateTag`,
level 2, for the slope and the velocity of the field inside it. The levels order the tags, and
every other tag, such as that of the Jacobian of a step equation, is ordered before them, so the
nesting of the duals is fixed by the code and not by the order in which ForwardDiff numbers its
own tags, which a precompiled package does not keep.
"""
struct MethodOfLinesTag{L} end

const GradientTag = MethodOfLinesTag{1}
const StateTag = MethodOfLinesTag{2}

tag_level(::Type{MethodOfLinesTag{L}}) where {L} = L

≺(A::Type{<:MethodOfLinesTag}, B::Type{<:MethodOfLinesTag}) = tag_level(A) < tag_level(B)
≺(::Type, ::Type{<:MethodOfLinesTag}) = true
≺(::Type{<:MethodOfLinesTag}, ::Type) = false

# The ansatz whose first derivatives at a node are ForwardDiff's: a nested symbolic chain without
# kernels, and the moving atoms.
const ForwardDiffAnsatz = Union{ForwardDiffNestedAnsatz, MovingAtomAnsatz}

# Maximum number of parameter partials propagated per chunked ForwardDiff pass.
const MOL_CHUNK_SIZE = 8

@inline _root_parent(a::Array) = a
@inline function _root_parent(a::AbstractArray)
    p = parent(a)
    return p === a ? a : _root_parent(p)
end
@inline function _arrays_overlap(a::Array, b::Array)
    a === b && return true
    (isempty(a) || isempty(b)) && return false
    return GC.@preserve a b begin
        lo_a = UInt(pointer(a))
        lo_b = UInt(pointer(b))
        lo_a < lo_b + UInt(sizeof(b)) && lo_b < lo_a + UInt(sizeof(a))
    end
end
# A root that is not an `Array` hides its storage, so it may alias anything.
@inline _arrays_overlap(a, b) = true
@inline function _might_alias(a::AbstractArray, b::AbstractArray)
    return _arrays_overlap(_root_parent(a), _root_parent(b))
end

@inline function _empty_spatial_embeddings(::Type{ST}) where {ST}
    return SpatialEmbeddings{ST}(
        Matrix{ST}(undef, 0, 0), Matrix{ST}(undef, 0, 0), ST[], ST[])
end

function spatial_embeddings(::Type{ST}, ::MovingAtomAnsatz, points::AbstractVector,
        span) where {ST}
    return _empty_spatial_embeddings(ST)
end

@inline _ansatz_components(a::NestedSymbolicAnsatz) = output_dimension(a.chain)
@inline _ansatz_components(::MovingAtomAnsatz) = 1

# The parameter count of a moving-atom ansatz, whose indexed parameter views read `θ` unchecked.
@inline _check_parameter_count(::NestedSymbolicAnsatz, ::Int, ::String) = nothing
@inline function _check_parameter_count(a::MovingAtomAnsatz, nθ::Int, name::String)
    n = atom_parameters(a)
    nθ == n ||
        throw(DimensionMismatch(
            "$(name): θ has $(nθ) entries and the moving-atom ansatz $(n) parameters"))
    return nothing
end

@inline _check_embeddings(::Nothing, ::Any, ::Int) = nothing
@inline _check_embeddings(::SpatialEmbeddings, ::MovingAtomAnsatz, ::Int) = nothing
@inline function _check_embeddings(embed::SpatialEmbeddings, a::NestedSymbolicAnsatz,
        n::Int)
    nin = embedding_dimension(a)
    (size(embed.input) == (nin, n) && size(embed.slope) == (nin, n) &&
     length(embed.B) == n && length(embed.B′) == n) ||
        throw(DimensionMismatch(
            "spatial embeddings have sizes input $(size(embed.input)), slope " *
            "$(size(embed.slope)), B $(length(embed.B)), B′ $(length(embed.B′)); expected " *
            "input and slope ($(nin), $(n)), B and B′ $(n)"))
    return nothing
end

# Compile-time check for RunningError arithmetic (including Dual wrappers over RunningError) and
# helper to fetch the matching RunningError cache's precomputed node embeddings.
_is_running_error(::Type{<:RunningError}) = true
_is_running_error(::Type{<:Dual{<:Any, V}}) where {V} = _is_running_error(V)
_is_running_error(::Type) = false

_running_error_scalar(::Type{RunningError{T}}) where {T} = RunningError{T}
_running_error_scalar(::Type{<:Dual{<:Any, V}}) where {V} = _running_error_scalar(V)

@inline function _residual_embeddings(int, c, ::Type{ST}) where {ST}
    return _is_running_error(ST) ? cache(int, _running_error_scalar(ST)).node_embeddings :
           c.node_embeddings
end

# Type-stable row dot product when matrix and vector element types differ (e.g. Dual matrix times
# cached Float64/Float32 embedding slope view).
@inline function _row_dot(A::AbstractMatrix{SA}, i::Integer,
        v::AbstractVector{SV}) where {SA, SV}
    s = zero(promote_type(SA, SV))
    @inbounds for j in axes(A, 2)
        s += A[i, j] * v[j]
    end
    return s
end

# Row dot products into batched `SymbolicNeuralNetworks` output matrices `D × (width * n)`.
@inline function _batch_row_dot(A::AbstractMatrix{SA}, d::Int, col_offset::Int,
        v::AbstractVector{SV}) where {SA, SV}
    s = zero(promote_type(SA, SV))
    @inbounds for j in eachindex(v)
        s += A[d, col_offset + j] * v[j]
    end
    return s
end

@inline function _batch_col_dot(A::AbstractMatrix{SA}, d::Int, col_offset::Int,
        M::AbstractMatrix{SM}, r::Int) where {SA, SM}
    s = zero(promote_type(SA, SM))
    @inbounds for m in axes(M, 1)
        s += A[d, col_offset + m] * M[m, r]
    end
    return s
end

# Avoid widening `S` when cached embeddings carry a wider element type (e.g. Float64 embeddings
# passed to a Float32 call); zero-copy in the common case where `promote_type(E, S) === S`.
@inline function _embed_input_for(embed::SpatialEmbeddings{E}, ::Type{S}) where {E, S}
    return promote_type(E, S) === S ? embed.input : S.(embed.input)
end

@inline _embed_node_scalar(::Type{S}, ::Nothing) where {S} = S
@inline function _embed_node_scalar(::Type{S}, ::SpatialEmbeddings{E}) where {S, E}
    return _is_running_error(E) ? promote_type(S, E) : S
end

# Construct a C-partial Dual{TT, S, C} with partial `d` in slot `k` (or all zeros).
@inline function _unit_dual(::Type{TT}, ::Val{C}, v::S, k::Int, d::S) where {TT, C, S}
    z = zero(S)
    return Dual{TT}(v, ntuple(i -> ifelse(i == k, d, z), Val(C))...)
end

@inline function _zero_dual(::Type{TT}, ::Val{C}, v::S) where {TT, C, S}
    z = zero(S)
    return Dual{TT}(v, ntuple(_ -> z, Val(C))...)
end

# The C-partial Dual of `v` for parameter `j` in the chunk `offset+1 : offset+C`: the partial `d` in
# slot `j - offset` for `j` inside the chunk, and all zeros outside it.
@inline function _chunk_dual(::Type{TT}, ::Val{C}, v::S, j::Int, offset::Int,
        d::S) where {TT, C, S}
    return (offset < j ≤ offset + C) ? _unit_dual(TT, Val(C), v, j - offset, d) :
           _zero_dual(TT, Val(C), v)
end

# The seeded midpoint `(θa[j] + θb[j])/2` and velocity `(θb[j] − θa[j])/h` of parameter `j` for one
# chunk of `action_gradient!`, with the partials `dm` and `dv`.
Base.@propagate_inbounds function _action_seed(::Type{TT}, ::Val{C}, θa, θb, h, dm::S,
        dv::S, j::Int, offset::Int) where {TT, C, S}
    m = (S(θa[j]) + S(θb[j])) / 2
    v = (S(θb[j]) - S(θa[j])) / h
    return _chunk_dual(TT, Val(C), m, j, offset, dm),
    _chunk_dual(TT, Val(C), v, j, offset, dv)
end

# Scale a chain value or velocity by the boundary bubble `B` under `Dirichlet()`, and leave it
# unchanged under `Free()` and `Periodic()` where `B = 1`.
@inline _embedded_scale(::Dirichlet, B, val) = B * val
@inline _embedded_scale(::Union{Free, Periodic}, B, val) = val

# The slope `w` of one component from the chain's value `c` and its derivative `cx` in `x`:
# `B′ c + B cx` under `Dirichlet()`, and `cx` alone where `B = 1` and `B′ = 0`, so that a value
# that overflows leaves the slope finite, as under ForwardDiff.
@inline embedded_slope(::Dirichlet, B, B′, c, cx) = B′ * c + B * cx
@inline embedded_slope(::Union{Free, Periodic}, B, B′, c, cx) = cx

# Allocate the single `nin`-element Dual input buffer reused across quadrature nodes when evaluating
# a `ForwardDiffNestedAnsatz` from cached embeddings; nothing for all other paths.
@inline function _make_x_buf(::ForwardDiffNestedAnsatz, embed::SpatialEmbeddings,
        ::Type{S}, ::Type{TT}) where {S, TT}
    return Vector{Dual{TT, S, 2}}(undef, size(embed.input, 1))
end
@inline _make_x_buf(::Any, ::Any, ::Type, ::Type) = nothing

# Shared single-node evaluation helpers for ForwardDiff and symbolic-kernel nested ansätze.
@inline function _cached_fd_node(a::ForwardDiffNestedAnsatz, ps, embed::SpatialEmbeddings,
        x_buf::Vector{Dual{TT, S, 2}}, r::Int, ::Type{TT}) where {S, TT}
    @inbounds for m in eachindex(x_buf)
        x_buf[m] = Dual{TT}(S(embed.input[m, r]), S(embed.slope[m, r]), zero(S))
    end
    out = a.chain(x_buf, ps)
    return out, @inbounds(embed.B[r]), @inbounds(embed.B′[r])
end

@inline function _kernel_node_eval(a::KernelNestedAnsatz, ps_θ, x::S, span, ::Nothing,
        ::Int) where {S}
    input, slope, B, B′ = nested_embedding(a, x, span)
    return a.kernels.value.fn(input, ps_θ), a.kernels.slope.fn(input, ps_θ),
    a.kernels.gradient.fn(input, ps_θ), slope, B, B′
end

# Node state `(u, v, w)` as `NTuple{D, S}` for `D = 1, 2, 3` without per-node heap allocations.
@inline function _node_state(::Val{D}, a::ForwardDiffAnsatz, ps, x::S, span, ::Nothing,
        ::Nothing, ::Int, ::Type{TT}) where {D, S, TT}
    out = nested_field(a, ps, Dual{TT}(x, one(S), zero(S)), span)
    u = ntuple(d -> S(value(TT, out[d])), Val(D))
    w = ntuple(d -> S(dual_partials(TT, out[d], 1)), Val(D))
    v = ntuple(d -> S(dual_partials(TT, out[d], 2)), Val(D))
    return u, v, w
end

@inline function _node_state(::Val{D}, a::ForwardDiffNestedAnsatz, ps, ::S, span,
        embed::SpatialEmbeddings, x_buf::Vector{Dual{TT, S, 2}}, r::Int,
        ::Type{TT}) where {D, S, TT}
    out, B, B′ = _cached_fd_node(a, ps, embed, x_buf, r, TT)
    bnd = a.x_boundary
    u = ntuple(d -> S(_embedded_scale(bnd, B, value(TT, out[d]))), Val(D))
    w = ntuple(
        d -> S(embedded_slope(bnd, B, B′, value(TT, out[d]),
            dual_partials(TT, out[d], 1))), Val(D))
    v = ntuple(d -> S(_embedded_scale(bnd, B, dual_partials(TT, out[d], 2))), Val(D))
    return u, v, w
end

@inline function _node_state(::Val{D}, a::KernelNestedAnsatz, ps, x::S, span, ::Nothing,
        ::Nothing, r::Int, ::Type) where {D, S}
    ps_θ, θ̇ = ps
    c, cx, cθ, slope, B, B′ = _kernel_node_eval(a, ps_θ, x, span, nothing, r)
    bnd = a.x_boundary
    u = ntuple(d -> S(_embedded_scale(bnd, B, c[d])), Val(D))
    w = ntuple(d -> S(embedded_slope(bnd, B, B′, c[d], _row_dot(cx, d, slope))), Val(D))
    v = ntuple(d -> S(_embedded_scale(bnd, B, _row_dot(cθ, d, θ̇))), Val(D))
    return u, v, w
end

# In-place node state into preallocated `D`-element buffers for `D > 3`.
function _node_state!(u::Vector{S}, v::Vector{S}, w::Vector{S}, a::ForwardDiffAnsatz, ps,
        x::S, span, ::Nothing, ::Nothing, ::Int, ::Type{TT}) where {S, TT}
    out = nested_field(a, ps, Dual{TT}(x, one(S), zero(S)), span)
    @inbounds for d in eachindex(u)
        o = out[d]
        u[d] = S(value(TT, o))
        w[d] = S(dual_partials(TT, o, 1))
        v[d] = S(dual_partials(TT, o, 2))
    end
    return u, v, w
end

function _node_state!(u::Vector{S}, v::Vector{S}, w::Vector{S}, a::ForwardDiffNestedAnsatz,
        ps, ::S, span, embed::SpatialEmbeddings, x_buf::Vector{Dual{TT, S, 2}}, r::Int,
        ::Type{TT}) where {S, TT}
    out, B, B′ = _cached_fd_node(a, ps, embed, x_buf, r, TT)
    bnd = a.x_boundary
    @inbounds for d in eachindex(u)
        o = out[d]
        cd = value(TT, o)
        u[d] = S(_embedded_scale(bnd, B, cd))
        w[d] = S(embedded_slope(bnd, B, B′, cd, dual_partials(TT, o, 1)))
        v[d] = S(_embedded_scale(bnd, B, dual_partials(TT, o, 2)))
    end
    return u, v, w
end

function _node_state!(u::Vector{S}, v::Vector{S}, w::Vector{S}, a::KernelNestedAnsatz, ps,
        x::S, span, ::Nothing, ::Nothing, r::Int, ::Type) where {S}
    ps_θ, θ̇ = ps
    c, cx, cθ, slope, B, B′ = _kernel_node_eval(a, ps_θ, x, span, nothing, r)
    bnd = a.x_boundary
    @inbounds for d in eachindex(u)
        u[d] = S(_embedded_scale(bnd, B, c[d]))
        w[d] = S(embedded_slope(bnd, B, B′, c[d], _row_dot(cx, d, slope)))
        v[d] = S(_embedded_scale(bnd, B, _row_dot(cθ, d, θ̇)))
    end
    return u, v, w
end

# The parameters `θ` with the direction `θ̇` in the form that `_node_state` reads: with ForwardDiff's
# derivatives, `θ` seeded with `θ̇` in the second partial, unflattened into the chain's layout, or
# flat where the layout is `nothing`; with the symbolic ones, `θ` unflattened into the chain's
# layout and flat `θ̇` in the element type `S`, `θ` with its partials.
function seeded_parameters(::ForwardDiffAnsatz, layout, θ::AbstractVector,
        θ̇::AbstractVector, ::Type{S}, ::Type{TT}) where {S, TT}
    seeded = [Dual{TT}(S(θ[i]), zero(S), S(θ̇[i])) for i in eachindex(θ)]
    return layout === nothing ? seeded : unflatten(layout, seeded)
end

function seeded_parameters(::KernelNestedAnsatz, layout, θ::AbstractVector,
        θ̇::AbstractVector, ::Type{S}, ::Type) where {S}
    θ_vec = S[S(θ[i]) for i in eachindex(θ)]
    return unflatten(layout, θ_vec), S[S(θ̇[i]) for i in eachindex(θ̇)]
end

# The density at one node, as a sum of its components for a density of one component at a time,
# and on the `D` values at once for one that couples them.
@inline function node_lagrangian(density::LagrangianDensity, u, v, w, params)
    total = zero(promote_type(eltype(u), eltype(v), eltype(w)))
    for d in eachindex(u)
        total += density(u[d], v[d], w[d], params)
    end
    return total
end

@inline node_lagrangian(density, u, v, w, params) = density(u, v, w, params)

# The anchor's term of the averaged Lagrangian: its energy for the kinetic anchor, and the negative
# of its energy for the positional one.
function anchor_lagrangian(method::MethodOfLines, μ, θ, θ̇, θ0)
    energy = anchor_energy(method, μ, θ, θ̇, θ0)
    return method.anchor === :kinetic ? energy : -energy
end

"""
    anchor_energy(method, μ, θ, θ̇, θ0)

The anchor's contribution to the energy at `(θ, θ̇)`: `½ μ Σ_{j∈J} θ̇ⱼ²` for the kinetic anchor and
`½ μ Σ_{j∈J} (θⱼ − θ⁰ⱼ)²` for the positional one, over the indices `J` of the nonlinear block.
"""
function anchor_energy(method::MethodOfLines, μ, θ, θ̇, θ0)
    total = zero(promote_type(eltype(θ), eltype(θ̇)))
    iszero(μ) && return total
    for j in method.nonlinear
        total += method.anchor === :kinetic ? θ̇[j]^2 : (θ[j] - θ0[j])^2
    end
    return μ * total / 2
end

@inline function _node_density_forcing(problem::LagrangianPDEProblem, u, v, w, xr, t, D)
    density = node_lagrangian(problem.density, u, v, w,
        point_parameters(problem.params, xr))
    if problem.forcing !== nothing
        f = forcing_value(problem, t, xr)
        for d in 1:D
            density += forcing_component(problem, f, d) * u[d]
        end
    end
    return density
end

function _integrate_lagrangian_val(::Val{D}, a::KernelNestedAnsatz,
        problem::LagrangianPDEProblem, nodes::AbstractVector, weights::AbstractVector, ps, t,
        embed::SpatialEmbeddings, ::Type{S}) where {D, S}
    ps_θ, θ̇ = ps
    X_in = _embed_input_for(embed, S)
    C_all = a.kernels.value.fn(X_in, ps_θ)
    CX_all = a.kernels.slope.fn(X_in, ps_θ)
    CG_all = a.kernels.gradient.fn(X_in, ps_θ)
    nin = size(embed.input, 1)
    nθ = length(θ̇)
    bnd = a.x_boundary
    total = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        B = @inbounds embed.B[r]
        B′ = @inbounds embed.B′[r]
        off_x = (r - 1) * nin
        off_g = (r - 1) * nθ
        u = ntuple(d -> S(_embedded_scale(bnd, B, @inbounds(C_all[d, r]))), Val(D))
        w = ntuple(
            d -> S(embedded_slope(bnd, B, B′, @inbounds(C_all[d, r]),
                _batch_col_dot(CX_all, d, off_x, embed.slope, r))), Val(D))
        v = ntuple(
            d -> S(_embedded_scale(bnd, B, _batch_row_dot(CG_all, d, off_g, θ̇))), Val(D))
        total += weights[r] * _node_density_forcing(problem, u, v, w, xr, t, D)
    end
    return total
end

function _integrate_lagrangian_vec(D::Int, a::KernelNestedAnsatz,
        problem::LagrangianPDEProblem, nodes::AbstractVector, weights::AbstractVector, ps, t,
        embed::SpatialEmbeddings, ::Type{S}) where {S}
    ps_θ, θ̇ = ps
    X_in = _embed_input_for(embed, S)
    C_all = a.kernels.value.fn(X_in, ps_θ)
    CX_all = a.kernels.slope.fn(X_in, ps_θ)
    CG_all = a.kernels.gradient.fn(X_in, ps_θ)
    nin = size(embed.input, 1)
    nθ = length(θ̇)
    bnd = a.x_boundary
    u = Vector{S}(undef, D)
    v = Vector{S}(undef, D)
    w = Vector{S}(undef, D)
    total = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        B = @inbounds embed.B[r]
        B′ = @inbounds embed.B′[r]
        off_x = (r - 1) * nin
        off_g = (r - 1) * nθ
        @inbounds for d in 1:D
            cd = C_all[d, r]
            u[d] = S(_embedded_scale(bnd, B, cd))
            w[d] = S(embedded_slope(bnd, B, B′, cd,
                _batch_col_dot(CX_all, d, off_x, embed.slope, r)))
            v[d] = S(_embedded_scale(bnd, B, _batch_row_dot(CG_all, d, off_g, θ̇)))
        end
        total += weights[r] * _node_density_forcing(problem, u, v, w, xr, t, D)
    end
    return total
end

function _integrate_lagrangian_val(::Val{D}, a, problem::LagrangianPDEProblem,
        nodes::AbstractVector, weights::AbstractVector, ps, t, embed,
        ::Type{S}) where {D, S}
    TT = StateTag
    span = xspan(problem)
    x_buf = _make_x_buf(a, embed, S, TT)
    total = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        u, v, w = _node_state(Val(D), a, ps, S(xr), span, embed, x_buf, r, TT)
        total += weights[r] * _node_density_forcing(problem, u, v, w, xr, t, D)
    end
    return total
end

function _integrate_lagrangian_vec(D::Int, a, problem::LagrangianPDEProblem,
        nodes::AbstractVector, weights::AbstractVector, ps, t, embed,
        ::Type{S}) where {S}
    TT = StateTag
    span = xspan(problem)
    x_buf = _make_x_buf(a, embed, S, TT)
    u = Vector{S}(undef, D)
    v = Vector{S}(undef, D)
    w = Vector{S}(undef, D)
    total = zero(S)
    for r in eachindex(nodes)
        xr = nodes[r]
        _node_state!(u, v, w, a, ps, S(xr), span, embed, x_buf, r, TT)
        total += weights[r] * _node_density_forcing(problem, u, v, w, xr, t, D)
    end
    return total
end

function _integrate_lagrangian(a::MovingAtomAnsatz, problem::LagrangianPDEProblem,
        nodes::AbstractVector, weights::AbstractVector, ps, t, embed, ::Type{S}) where {S}
    return _integrate_lagrangian_val(Val(1), a, problem, nodes, weights, ps, t, nothing, S)
end

function _integrate_lagrangian(a, problem::LagrangianPDEProblem, nodes::AbstractVector,
        weights::AbstractVector, ps, t, embed, ::Type{S}) where {S}
    D = components(problem)
    if D == 1
        return _integrate_lagrangian_val(
            Val(1), a, problem, nodes, weights, ps, t, embed, S)
    elseif D == 2
        return _integrate_lagrangian_val(
            Val(2), a, problem, nodes, weights, ps, t, embed, S)
    elseif D == 3
        return _integrate_lagrangian_val(
            Val(3), a, problem, nodes, weights, ps, t, embed, S)
    else
        return _integrate_lagrangian_vec(D, a, problem, nodes, weights, ps, t, embed, S)
    end
end

"""
    averaged_lagrangian(method, problem, nodes, weights, θ0, θ, θ̇, t)

`L̄(θ, θ̇, t)`: the density at the state of `(θ, θ̇)` on the rule's `nodes` and `weights`, with the
problem's forcing at `t` and the anchor of the method about the initial parameters `θ0`.
"""
function averaged_lagrangian(method::MethodOfLines, problem::LagrangianPDEProblem{T},
        nodes::AbstractVector, weights::AbstractVector, θ0, θ, θ̇, t) where {T}
    S = promote_type(eltype(θ), eltype(θ̇), T)
    a = ansatz(method)
    ps = seeded_parameters(a, method.layout, θ, θ̇, S, StateTag)
    total = _integrate_lagrangian(a, problem, nodes, weights, ps, t, nothing, S)
    return total + anchor_lagrangian(method, T(method.μ), θ, θ̇, θ0)
end

"""
    step_action(method, problem, θₙ, θₙ₊₁, tₘ)
    step_action(method, problem, nodes, weights, θ0, θₙ, θₙ₊₁, tₘ)

The discrete action `S(θₙ, θₙ₊₁) = h L̄(θₘ, θ̇, tₘ)` of one step, on the rule of the method's ansatz
and about the method's initial parameters, or on the given rule and about `θ0`.
"""
function step_action(method::MethodOfLines, problem::LagrangianPDEProblem{T}, θa, θb,
        tm) where {T}
    nodes, weights = nested_quadrature(ansatz(method), problem)
    θ0 = convert(Vector{T}, method.parameters)
    return step_action(method, problem, nodes, weights, θ0, θa, θb, tm)
end

function step_action(method::MethodOfLines, problem::LagrangianPDEProblem, nodes, weights,
        θ0, θa, θb, tm)
    h = timestep(problem)
    θm = (θa .+ θb) ./ 2
    θ̇ = (θb .- θa) ./ h
    return h * averaged_lagrangian(method, problem, nodes, weights, θ0, θm, θ̇, tm)
end

# Anchor contribution for one GradientTag chunk of `action_gradient!`, avoiding θm/θ̇ allocations.
function _chunk_action_anchor(method::MethodOfLines, μ, θ0, θa, θb, h, dm::S, dv::S,
        offset::Int, ::Val{C}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    total = zero(SG)
    iszero(μ) && return total
    for j in method.nonlinear
        if method.anchor === :kinetic
            v = (S(θb[j]) - S(θa[j])) / h
            total += _chunk_dual(TT, Val(C), v, j, offset, dv)^2
        else
            m = (S(θa[j]) + S(θb[j])) / 2 - S(θ0[j])
            total += _chunk_dual(TT, Val(C), m, j, offset, dm)^2
        end
    end
    energy = μ * total / 2
    return method.anchor === :kinetic ? energy : -energy
end

# Zero-allocation indexed parameter views for `MovingAtomAnsatz` chunked differentiation.
struct ChunkActionParams{C, S, SG, TT, VA <: AbstractVector, VB <: AbstractVector, H}
    θa::VA
    θb::VB
    h::H
    dm::S
    dv::S
    offset::Int
end

function Base.eltype(::Type{ChunkActionParams{
        C, S, SG, TT, VA, VB, H}}) where {
        C, S, SG, TT, VA, VB, H}
    Dual{StateTag, SG, 2}
end

@inline function Base.getindex(p::ChunkActionParams{C, S, SG, TT}, j::Int) where {
        C, S, SG, TT}
    θm_j, θ̇_j = @inbounds _action_seed(TT, Val(C), p.θa, p.θb, p.h, p.dm, p.dv, j,
        p.offset)
    return Dual{StateTag}(θm_j, zero(SG), θ̇_j)
end

struct ChunkVelocityParams{C, S, SG, TT, V1 <: AbstractVector, V2 <: AbstractVector}
    θ::V1
    θ̇::V2
    offset::Int
end

function Base.eltype(::Type{ChunkVelocityParams{
        C, S, SG, TT, V1, V2}}) where {
        C, S, SG, TT, V1, V2}
    Dual{StateTag, SG, 2}
end

@inline function Base.getindex(p::ChunkVelocityParams{C, S, SG, TT}, j::Int) where {
        C, S, SG, TT}
    @inbounds begin
        θ_j = _zero_dual(TT, Val(C), S(p.θ[j]))
        v = S(p.θ̇[j])
    end
    θ̇_j = _chunk_dual(TT, Val(C), v, j, p.offset, one(S))
    return Dual{StateTag}(θ_j, zero(SG), θ̇_j)
end

struct ChunkTangentParams{C, S, TT, V <: AbstractVector}
    θ::V
    offset::Int
end

Base.eltype(::Type{ChunkTangentParams{C, S, TT, V}}) where {C, S, TT, V} = Dual{TT, S, C}

@inline function Base.getindex(p::ChunkTangentParams{C, S, TT}, j::Int) where {C, S, TT}
    v = @inbounds S(p.θ[j])
    return _chunk_dual(TT, Val(C), v, j, p.offset, one(S))
end

# Evaluate `L̄` for one chunk `offset+1 : offset+C` of `action_gradient!`.
function _action_lagrangian_chunk(a::MovingAtomAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θa, θb, tm, h, dm::S, dv::S,
        embed, offset::Int, ::Val{C}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    ps = ChunkActionParams{C, S, SG, TT, typeof(θa), typeof(θb), typeof(h)}(
        θa, θb, h, dm, dv, offset)
    return _integrate_lagrangian(a, problem, nodes, weights, ps, tm, embed, SG)
end

function _action_lagrangian_chunk(a::ForwardDiffNestedAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θa, θb, tm, h, dm::S, dv::S,
        embed, offset::Int, ::Val{C}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    nθ = length(θa)
    seeded = Vector{Dual{StateTag, SG, 2}}(undef, nθ)
    @inbounds for j in 1:nθ
        θm_j, θ̇_j = _action_seed(TT, Val(C), θa, θb, h, dm, dv, j, offset)
        seeded[j] = Dual{StateTag}(θm_j, zero(SG), θ̇_j)
    end
    ps = unflatten(method.layout, seeded)
    return _integrate_lagrangian(a, problem, nodes, weights, ps, tm, embed, SG)
end

function _action_lagrangian_chunk(a::KernelNestedAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θa, θb, tm, h, dm::S, dv::S,
        embed, offset::Int, ::Val{C}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    nθ = length(θa)
    θm = Vector{SG}(undef, nθ)
    θ̇ = Vector{SG}(undef, nθ)
    @inbounds for j in 1:nθ
        θm[j], θ̇[j] = _action_seed(TT, Val(C), θa, θb, h, dm, dv, j, offset)
    end
    ps_θ = unflatten(method.layout, θm)
    return _integrate_lagrangian(a, problem, nodes, weights, (ps_θ, θ̇), tm, embed, SG)
end

function _action_gradient_chunk!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θa, θb, tm,
        ::Val{side}, embed, offset::Int, ::Val{C}) where {T, side, C}
    S = _embed_node_scalar(promote_type(eltype(θa), eltype(θb), T), embed)
    h = timestep(problem)
    dm = one(S) / 2
    dv = side == 1 ? -one(S) / h : one(S) / h
    TT = GradientTag
    L_int = _action_lagrangian_chunk(ansatz(method), method, problem, nodes, weights,
        θa, θb, tm, h, dm, dv, embed, offset, Val(C), TT)
    L_anchor = _chunk_action_anchor(method, T(method.μ), θ0, θa, θb, h, dm, dv,
        offset, Val(C), TT)
    action = h * (L_int + L_anchor)
    @inbounds for k in 1:C
        g[offset + k] = dual_partials(TT, action, k)
    end
    return nothing
end

# When an outer ForwardDiff Dual (e.g. Newton's Jacobian of `residual!`) already propagates a full
# chunk of outer partials in `S <: Dual`, or when `RunningError` evaluates the once-per-step
# round-off bound, keep inner GradientTag at width 1 so compile time stays small.
_action_chunk_cap(::Type{<:Dual}) = Val(1)
_action_chunk_cap(::Type{<:RunningError}) = Val(1)
_action_chunk_cap(::Type) = Val(MOL_CHUNK_SIZE)

# Binary chunk ladder (`Cap`, `4`, `2`, `1`) shared by `action_gradient!`, `velocity_gradient!`,
# and `tangent_map!`.
@inline function _run_chunks!(f::F, nθ::Int, ::Val{Cap}) where {F, Cap}
    offset = 0
    while offset + Cap ≤ nθ
        f(offset, Val(Cap))
        offset += Cap
    end
    if Cap > 4 && offset + 4 ≤ nθ
        f(offset, Val(4))
        offset += 4
    end
    if Cap > 2 && offset + 2 ≤ nθ
        f(offset, Val(2))
        offset += 2
    end
    if offset < nθ
        f(offset, Val(1))
    end
    return nothing
end

function _action_gradient_chunks!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θa, θb, tm,
        ::Val{side}, embed, cap::Val) where {T, side}
    _run_chunks!(length(θa), cap) do offset, vc
        _action_gradient_chunk!(g, method, problem, nodes, weights, θ0, θa, θb, tm,
            Val(side), embed, offset, vc)
    end
    return g
end

"""
    action_gradient!(g, method, problem, nodes, weights, θ0, θa, θb, tm, side)

The gradient of the step's action `S(θa, θb)` with respect to `θa` for `side = Val(1)` and to `θb`
for `side = Val(2)`, into `g`: chunked forward-mode passes of up to `$(MOL_CHUNK_SIZE)` partials.
"""
function action_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θa, θb, tm,
        ::Val{side}) where {T, side}
    return action_gradient!(g, method, problem, nodes, weights, θ0, θa, θb, tm,
        Val(side), nothing)
end

function action_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θa, θb, tm,
        ::Val{side}, embed::Union{Nothing, SpatialEmbeddings}) where {T, side}
    Base.require_one_based_indexing(g, nodes, weights, θ0, θa, θb)
    nθ = length(θa)
    length(g) == nθ ||
        throw(DimensionMismatch(
            "action_gradient!: g has length $(length(g)), expected $(nθ)"))
    length(θb) == nθ ||
        throw(DimensionMismatch(
            "action_gradient!: θb has length $(length(θb)), expected $(nθ)"))
    length(θ0) == nθ ||
        throw(DimensionMismatch(
            "action_gradient!: θ0 has length $(length(θ0)), expected $(nθ)"))
    length(nodes) == length(weights) ||
        throw(DimensionMismatch(
            "action_gradient!: nodes has length $(length(nodes)), weights $(length(weights))"))
    _check_parameter_count(ansatz(method), nθ, "action_gradient!")
    _check_embeddings(embed, ansatz(method), length(nodes))
    nθ == 0 && return g
    S = _embed_node_scalar(promote_type(eltype(θa), eltype(θb), T), embed)
    cap = _action_chunk_cap(S)
    if nθ > 1 && (_might_alias(g, θa) || _might_alias(g, θb) || _might_alias(g, θ0))
        return _action_gradient_chunks!(g, method, problem, nodes, weights,
            copy(θ0), copy(θa), copy(θb), tm, Val(side), embed, cap)
    end
    return _action_gradient_chunks!(g, method, problem, nodes, weights, θ0, θa, θb, tm,
        Val(side), embed, cap)
end

# Anchor contribution for one GradientTag chunk of `velocity_gradient!`.
function _chunk_velocity_anchor(method::MethodOfLines, μ, θ̇, offset::Int, ::Val{C},
        ::Type{S}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    total = zero(SG)
    (iszero(μ) || method.anchor !== :kinetic) && return total
    for j in method.nonlinear
        total += _chunk_dual(TT, Val(C), S(θ̇[j]), j, offset, one(S))^2
    end
    return μ * total / 2
end

function _velocity_lagrangian_chunk(a::MovingAtomAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θ, θ̇, t, embed, offset::Int,
        ::Val{C}, ::Type{S}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    ps = ChunkVelocityParams{C, S, SG, TT, typeof(θ), typeof(θ̇)}(θ, θ̇, offset)
    return _integrate_lagrangian(a, problem, nodes, weights, ps, t, embed, SG)
end

function _velocity_lagrangian_chunk(a::ForwardDiffNestedAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θ, θ̇, t, embed, offset::Int,
        ::Val{C}, ::Type{S}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    nθ = length(θ̇)
    seeded = Vector{Dual{StateTag, SG, 2}}(undef, nθ)
    @inbounds for j in 1:nθ
        θ_j = _zero_dual(TT, Val(C), S(θ[j]))
        θ̇_j = _chunk_dual(TT, Val(C), S(θ̇[j]), j, offset, one(S))
        seeded[j] = Dual{StateTag}(θ_j, zero(SG), θ̇_j)
    end
    ps = unflatten(method.layout, seeded)
    return _integrate_lagrangian(a, problem, nodes, weights, ps, t, embed, SG)
end

function _velocity_lagrangian_chunk(a::KernelNestedAnsatz, method::MethodOfLines,
        problem::LagrangianPDEProblem, nodes, weights, θ, θ̇, t, embed, offset::Int,
        ::Val{C}, ::Type{S}, ::Type{TT}) where {C, S, TT}
    SG = Dual{TT, S, C}
    nθ = length(θ̇)
    θ_vec = Vector{SG}(undef, nθ)
    θ̇_vec = Vector{SG}(undef, nθ)
    @inbounds for j in 1:nθ
        θ_vec[j] = _zero_dual(TT, Val(C), S(θ[j]))
        θ̇_vec[j] = _chunk_dual(TT, Val(C), S(θ̇[j]), j, offset, one(S))
    end
    ps_θ = unflatten(method.layout, θ_vec)
    return _integrate_lagrangian(a, problem, nodes, weights, (ps_θ, θ̇_vec), t, embed, SG)
end

function _velocity_gradient_chunk!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ, θ̇, t, embed,
        offset::Int, ::Val{C}) where {T, C}
    S = _embed_node_scalar(promote_type(eltype(θ), eltype(θ̇), T), embed)
    TT = GradientTag
    L_int = _velocity_lagrangian_chunk(ansatz(method), method, problem, nodes, weights,
        θ, θ̇, t, embed, offset, Val(C), S, TT)
    L_anchor = _chunk_velocity_anchor(method, T(method.μ), θ̇, offset, Val(C), S, TT)
    L_total = L_int + L_anchor
    @inbounds for k in 1:C
        g[offset + k] = dual_partials(TT, L_total, k)
    end
    return nothing
end

function _velocity_gradient_chunks!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ, θ̇, t, embed,
        cap::Val) where {T}
    _run_chunks!(length(θ̇), cap) do offset, vc
        _velocity_gradient_chunk!(g, method, problem, nodes, weights, θ, θ̇, t, embed,
            offset, vc)
    end
    return g
end

"""
    velocity_gradient!(g, method, problem, nodes, weights, θ0, θ, θ̇, t)

`∂L̄/∂θ̇(θ, θ̇, t)` into `g`, the momentum of the continuous Legendre transform: chunked forward-mode
passes of up to `$(MOL_CHUNK_SIZE)` partials.
"""
function velocity_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θ, θ̇, t) where {T}
    return velocity_gradient!(g, method, problem, nodes, weights, θ0, θ, θ̇, t, nothing)
end

function velocity_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θ, θ̇, t,
        embed::Union{Nothing, SpatialEmbeddings}) where {T}
    Base.require_one_based_indexing(g, nodes, weights, θ, θ̇)
    nθ = length(θ̇)
    length(g) == nθ ||
        throw(DimensionMismatch(
            "velocity_gradient!: g has length $(length(g)), expected $(nθ)"))
    length(θ) == nθ ||
        throw(DimensionMismatch(
            "velocity_gradient!: θ has length $(length(θ)), expected $(nθ)"))
    length(nodes) == length(weights) ||
        throw(DimensionMismatch(
            "velocity_gradient!: nodes has length $(length(nodes)), weights $(length(weights))"))
    _check_parameter_count(ansatz(method), nθ, "velocity_gradient!")
    _check_embeddings(embed, ansatz(method), length(nodes))
    nθ == 0 && return g
    S = _embed_node_scalar(promote_type(eltype(θ), eltype(θ̇), T), embed)
    cap = _action_chunk_cap(S)
    if nθ > 1 && (_might_alias(g, θ) || _might_alias(g, θ̇))
        return _velocity_gradient_chunks!(g, method, problem, nodes, weights,
            copy(θ), copy(θ̇), t, embed, cap)
    end
    return _velocity_gradient_chunks!(g, method, problem, nodes, weights, θ, θ̇, t, embed,
        cap)
end

"""
    tangent_map(method, problem, nodes, θ)

The tangent map `∂u/∂θ` of the ansatz at the parameters `θ` and the points `nodes`, with a row per
point and component, component-major, and a column per parameter, in the element type of `θ`.
"""
function tangent_map(method::MethodOfLines, problem::LagrangianPDEProblem,
        nodes::AbstractVector, θ::AbstractVector{S}) where {S}
    return tangent_map(method, problem, nodes, θ, nothing)
end

function tangent_map(method::MethodOfLines, problem::LagrangianPDEProblem,
        nodes::AbstractVector, θ::AbstractVector{S},
        embed::Union{Nothing, SpatialEmbeddings}) where {S}
    D = components(problem)
    Se = _embed_node_scalar(S, embed)
    J = zeros(Se, D * length(nodes), length(θ))
    tangent_map!(J, ansatz(method), method.layout, nodes, θ, map(Se, xspan(problem)), embed)
    return J
end

function _tangent_map_write!(J::AbstractMatrix, a::ForwardDiffAnsatz, ps, nodes, span,
        ::Nothing, offset::Int, ::Val{C}, ::Type{S}, ::Type{TT}) where {C, S, TT}
    n = length(nodes)
    @inbounds for i in 1:n
        out = nested_field(a, ps, S(nodes[i]), span)
        for d in eachindex(out)
            row = (d - 1) * n + i
            od = out[d]
            for k in 1:C
                J[row, offset + k] = dual_partials(TT, od, k)
            end
        end
    end
    return nothing
end

function _tangent_map_write!(
        J::AbstractMatrix, a::ForwardDiffNestedAnsatz, ps, nodes, span,
        embed::SpatialEmbeddings, offset::Int, ::Val{C}, ::Type{S}, ::Type{TT}) where {
        C, S, TT}
    n = length(nodes)
    bnd = a.x_boundary
    x_buf = eltype(embed.input) === S ? nothing : Vector{S}(undef, size(embed.input, 1))
    @inbounds for i in 1:n
        if x_buf === nothing
            inp = view(embed.input, :, i)
        else
            for m in eachindex(x_buf)
                x_buf[m] = S(embed.input[m, i])
            end
            inp = x_buf
        end
        out = a.chain(inp, ps)
        B = S(embed.B[i])
        for d in eachindex(out)
            row = (d - 1) * n + i
            ud = _embedded_scale(bnd, B, out[d])
            for k in 1:C
                J[row, offset + k] = dual_partials(TT, ud, k)
            end
        end
    end
    return nothing
end

function _tangent_map_write!(J::AbstractMatrix, a::MovingAtomAnsatz, ps, nodes, span,
        ::SpatialEmbeddings, offset::Int, ::Val{C}, ::Type{S}, ::Type{TT}) where {C, S, TT}
    return _tangent_map_write!(J, a, ps, nodes, span, nothing, offset, Val(C), S, TT)
end

function _tangent_map_chunk!(J::AbstractMatrix, a::MovingAtomAnsatz, layout, nodes,
        θ::AbstractVector{S}, span, embed, offset::Int, ::Val{C}) where {C, S}
    TT = StateTag
    Se = _embed_node_scalar(S, embed)
    ps = ChunkTangentParams{C, Se, TT, typeof(θ)}(θ, offset)
    _tangent_map_write!(J, a, ps, nodes, span, embed, offset, Val(C), Se, TT)
    return nothing
end

function _tangent_map_chunk!(J::AbstractMatrix, a::ForwardDiffNestedAnsatz, layout, nodes,
        θ::AbstractVector{S}, span, embed, offset::Int, ::Val{C}) where {C, S}
    TT = StateTag
    Se = _embed_node_scalar(S, embed)
    nθ = length(θ)
    seeded = Vector{Dual{TT, Se, C}}(undef, nθ)
    @inbounds for j in 1:nθ
        v = Se(θ[j])
        seeded[j] = (offset < j ≤ offset + C) ?
                    _unit_dual(TT, Val(C), v, j - offset, one(Se)) :
                    _zero_dual(TT, Val(C), v)
    end
    ps = unflatten(layout, seeded)
    _tangent_map_write!(J, a, ps, nodes, span, embed, offset, Val(C), Se, TT)
    return nothing
end

function _tangent_map_chunks!(J::AbstractMatrix, a::ForwardDiffAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span, embed, cap::Val) where {S}
    _run_chunks!(length(θ), cap) do offset, vc
        _tangent_map_chunk!(J, a, layout, nodes, θ, span, embed, offset, vc)
    end
    return J
end

# With ForwardDiff's derivatives, chunked Dual passes over `u` alone (no wasted spatial partial).
function tangent_map!(J::AbstractMatrix, a::ForwardDiffAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span) where {S}
    return tangent_map!(J, a, layout, nodes, θ, span, nothing)
end

function tangent_map!(J::AbstractMatrix, a::ForwardDiffAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span,
        embed::Union{Nothing, SpatialEmbeddings}) where {S}
    Base.require_one_based_indexing(J, nodes, θ)
    nθ = length(θ)
    n = length(nodes)
    D = _ansatz_components(a)
    size(J) == (D * n, nθ) ||
        throw(DimensionMismatch(
            "tangent_map!: J has size $(size(J)), expected ($(D * n), $(nθ))"))
    _check_parameter_count(a, nθ, "tangent_map!")
    _check_embeddings(embed, a, n)
    nθ == 0 && return J
    cap = _action_chunk_cap(_embed_node_scalar(S, embed))
    if nθ > 1 && _might_alias(J, θ)
        return _tangent_map_chunks!(J, a, layout, nodes, copy(θ), span, embed, cap)
    end
    return _tangent_map_chunks!(J, a, layout, nodes, θ, span, embed, cap)
end

function _tangent_map_kernel!(J::AbstractMatrix, a::KernelNestedAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span, ::Nothing) where {S}
    n = length(nodes)
    bnd = a.x_boundary
    ps_θ = unflatten(layout, θ)
    for i in 1:n
        input, _, B, _ = nested_embedding(a, S(nodes[i]), span)
        cθ = a.kernels.gradient.fn(input, ps_θ)
        @inbounds for j in axes(cθ, 2), d in axes(cθ, 1)

            J[(d - 1) * n + i, j] = _embedded_scale(bnd, B, cθ[d, j])
        end
    end
    return J
end

function _tangent_map_kernel!(J::AbstractMatrix, a::KernelNestedAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span,
        embed::SpatialEmbeddings) where {S}
    n = length(nodes)
    nθ = length(θ)
    D = _ansatz_components(a)
    bnd = a.x_boundary
    Se = _embed_node_scalar(S, embed)
    ps_θ = unflatten(layout, Se === S ? θ : Se.(θ))
    X_in = _embed_input_for(embed, Se)
    CG_all = a.kernels.gradient.fn(X_in, ps_θ)
    @inbounds for i in 1:n
        B = Se(embed.B[i])
        off = (i - 1) * nθ
        for j in 1:nθ, d in 1:D

            J[(d - 1) * n + i, j] = Se(_embedded_scale(bnd, B, CG_all[d, off + j]))
        end
    end
    return J
end

# With the symbolic derivatives, the row of a node and a component is `B ∂c/∂θ`, evaluated
# batched across all nodes with pre-unflattened parameters when embeddings are cached.
function tangent_map!(J::AbstractMatrix, a::KernelNestedAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span) where {S}
    return tangent_map!(J, a, layout, nodes, θ, span, nothing)
end

function tangent_map!(J::AbstractMatrix, a::KernelNestedAnsatz, layout,
        nodes::AbstractVector, θ::AbstractVector{S}, span,
        embed::Union{Nothing, SpatialEmbeddings}) where {S}
    Base.require_one_based_indexing(J, nodes, θ)
    nθ = length(θ)
    n = length(nodes)
    D = _ansatz_components(a)
    size(J) == (D * n, nθ) ||
        throw(DimensionMismatch(
            "tangent_map!: J has size $(size(J)), expected ($(D * n), $(nθ))"))
    _check_embeddings(embed, a, n)
    nθ == 0 && return J
    if _might_alias(J, θ)
        return _tangent_map_kernel!(J, a, layout, nodes, copy(θ), span, embed)
    end
    return _tangent_map_kernel!(J, a, layout, nodes, θ, span, embed)
end

"""
    field_state!(u, v, w, method, problem, points, θ, θ̇)

The state `(u, v, w)` of `(θ, θ̇)` at `points`, component-major, into `u`, `v` and `w`.
"""
function field_state!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        method::MethodOfLines, problem::LagrangianPDEProblem{T}, points::AbstractVector,
        θ, θ̇) where {T}
    return field_state!(u, v, w, method, problem, points, θ, θ̇, nothing)
end

function _field_state_loop!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        a::ForwardDiffAnsatz, ps, points::AbstractVector, span, ::Nothing,
        ::Type{T}) where {T}
    TT = StateTag
    n = length(points)
    @inbounds for i in 1:n
        out = nested_field(a, ps, Dual{TT}(T(points[i]), one(T), zero(T)), span)
        for d in eachindex(out)
            k = (d - 1) * n + i
            o = out[d]
            u[k] = value(TT, o)
            w[k] = dual_partials(TT, o, 1)
            v[k] = dual_partials(TT, o, 2)
        end
    end
    return nothing
end

function _field_state_loop!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        a::ForwardDiffNestedAnsatz, ps, points::AbstractVector, span,
        embed::SpatialEmbeddings, ::Type{T}) where {T}
    TT = StateTag
    n = length(points)
    x_buf = Vector{Dual{TT, T, 2}}(undef, size(embed.input, 1))
    bnd = a.x_boundary
    @inbounds for i in 1:n
        out, B_raw, B′_raw = _cached_fd_node(a, ps, embed, x_buf, i, TT)
        B = T(B_raw)
        B′ = T(B′_raw)
        for d in eachindex(out)
            k = (d - 1) * n + i
            o = out[d]
            cd = value(TT, o)
            u[k] = T(_embedded_scale(bnd, B, cd))
            w[k] = T(embedded_slope(bnd, B, B′, cd, dual_partials(TT, o, 1)))
            v[k] = T(_embedded_scale(bnd, B, dual_partials(TT, o, 2)))
        end
    end
    return nothing
end

function _field_state_loop!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        a::MovingAtomAnsatz, ps, points::AbstractVector, span, ::SpatialEmbeddings,
        ::Type{T}) where {T}
    return _field_state_loop!(u, v, w, a, ps, points, span, nothing, T)
end

function _field_state_loop!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        a::KernelNestedAnsatz, ps, points::AbstractVector, span, ::Nothing,
        ::Type{T}) where {T}
    ps_θ, θ̇ = ps
    n = length(points)
    bnd = a.x_boundary
    @inbounds for i in 1:n
        c, cx, cθ, slope, B, B′ = _kernel_node_eval(a, ps_θ, T(points[i]), span, nothing, i)
        for d in eachindex(c)
            k = (d - 1) * n + i
            u[k] = _embedded_scale(bnd, B, c[d])
            w[k] = embedded_slope(bnd, B, B′, c[d], _row_dot(cx, d, slope))
            v[k] = _embedded_scale(bnd, B, _row_dot(cθ, d, θ̇))
        end
    end
    return nothing
end

function _field_state_loop!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        a::KernelNestedAnsatz, ps, points::AbstractVector, span,
        embed::SpatialEmbeddings, ::Type{T}) where {T}
    ps_θ, θ̇ = ps
    n = length(points)
    nin = size(embed.input, 1)
    nθ = length(θ̇)
    D = _ansatz_components(a)
    bnd = a.x_boundary
    X_in = _embed_input_for(embed, T)
    C_all = a.kernels.value.fn(X_in, ps_θ)
    CX_all = a.kernels.slope.fn(X_in, ps_θ)
    CG_all = a.kernels.gradient.fn(X_in, ps_θ)
    @inbounds for i in 1:n
        B = T(embed.B[i])
        B′ = T(embed.B′[i])
        off_x = (i - 1) * nin
        off_g = (i - 1) * nθ
        for d in 1:D
            k = (d - 1) * n + i
            cd = C_all[d, i]
            u[k] = T(_embedded_scale(bnd, B, cd))
            w[k] = T(embedded_slope(bnd, B, B′, cd,
                _batch_col_dot(CX_all, d, off_x, embed.slope, i)))
            v[k] = T(_embedded_scale(bnd, B, _batch_row_dot(CG_all, d, off_g, θ̇)))
        end
    end
    return nothing
end

function field_state!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        method::MethodOfLines, problem::LagrangianPDEProblem{T}, points::AbstractVector,
        θ, θ̇, embed::Union{Nothing, SpatialEmbeddings}) where {T}
    Base.require_one_based_indexing(u, v, w, points, θ, θ̇)
    a = ansatz(method)
    n = length(points)
    _ansatz_components(a) == components(problem) ||
        throw(DimensionMismatch(
            "field_state!: the ansatz has $(_ansatz_components(a)) components and the " *
            "problem $(components(problem))"))
    expected = components(problem) * n
    (length(u) == expected && length(v) == expected && length(w) == expected) ||
        throw(DimensionMismatch(
            "field_state!: u, v, w have lengths ($(length(u)), $(length(v)), $(length(w))), " *
            "expected $(expected)"))
    length(θ) == length(θ̇) ||
        throw(DimensionMismatch(
            "field_state!: θ has length $(length(θ)), θ̇ has length $(length(θ̇))"))
    _check_embeddings(embed, a, n)
    S = _embed_node_scalar(T, embed)
    ps = seeded_parameters(a, method.layout, θ, θ̇, S, StateTag)
    _field_state_loop!(u, v, w, a, ps, points, xspan(problem), embed, S)
    return nothing
end

"""
    ParameterStepCache{ST}

The cache of a [`ParameterStepMethod`](@ref). The functions that every cache shares read the
solver's vector `x` and the records `iterations`, `residuals`, `initial_residuals`, `bounds` and
`converged` of the steps' solves.

The caches of a [`MethodOfLines`](@ref) and a [`TangentBubbleMethod`](@ref) also share their
[`reset!`](@ref), which reads the initial parameters `θ0` and momentum `p0`; the parameters `θ` and
the momentum `p` of the last step and the parameters `previous` before them; the trace `trace_u`,
`trace_v`, `trace_w`, `trace_θ` and `anchor` of the last step; and the step count `steps`. The cache
of a [`LeafMethod`](@ref) has no momentum, and a `reset!` of its own.
"""
abstract type ParameterStepCache{ST} <: IntegratorCache{ST} end

"""
    MethodOfLinesCache{ST}

The cache of a method of lines: the nodes and the weights of the ansatz's rule, the nodes of the
output grid, the initial parameters `θ⁰`, the initial velocity `θ̇⁰` and the initial momentum `p₀`;
the parameters `θₙ` and the momentum `pₙ` of the last step and the parameters `θₙ₋₁` before them;
the solver's vector; the trace of the last step and the energy of its anchor; the record of the
solve of every step; `roundoff_x` and `roundoff_b` for [`roundoff_bound`](@ref) in the cache of
element type `RunningError{T}`, empty in every other cache; per-step scratch buffers for
[`guess_residual`](@ref) and [`update!`](@ref); and precomputed [`SpatialEmbeddings`](@ref) at the
quadrature nodes (empty for moving atoms) and the output grid (empty in a `RunningError{T}` cache
and for moving atoms).

A cache serves one integrator on one task. Its scratch buffers make [`guess_residual`](@ref) and
[`update!`](@ref) non-reentrant on one cache, and no lock guards them.
"""
mutable struct MethodOfLinesCache{ST} <: ParameterStepCache{ST}
    nodes::Vector{ST}
    weights::Vector{ST}
    grid::Vector{ST}
    θ0::Vector{ST}
    θ̇0::Vector{ST}
    p0::Vector{ST}
    θ::Vector{ST}
    p::Vector{ST}
    previous::Vector{ST}
    x::Vector{ST}
    trace_u::Vector{ST}
    trace_v::Vector{ST}
    trace_w::Vector{ST}
    trace_θ::Vector{ST}
    anchor::ST
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    residual_scratch::Vector{ST}
    momentum_scratch::Vector{ST}
    θm_scratch::Vector{ST}
    θ̇_scratch::Vector{ST}
    node_embeddings::SpatialEmbeddings{ST}
    grid_embeddings::SpatialEmbeddings{ST}
end

"""
    check_method_of_lines(problem, method)

The checks of the problem against the method that the cache runs, before it reads the initial
data: the chain's dimensions, the span of a periodic rule and the side data of a Dirichlet ansatz
at every time of the run; for a moving-atom ansatz, its one component and its parameters in the
element type of the problem.
"""
function check_method_of_lines(problem::LagrangianPDEProblem{T},
        method::MethodOfLines{<:NestedSymbolicAnsatz}) where {T}
    a = ansatz(method)
    check_nested_chain(a, problem)
    if a.x_boundary isa Periodic
        quadrature_span(a, problem) == xspan(problem) ||
            throw(ArgumentError("a periodic ansatz integrates over the problem's xspan " *
                                "$(xspan(problem)), got quadrature_span $(a.quadrature_span)"))
    end
    if a.x_boundary isa Dirichlet
        scale = sqrt(eps(T)) * max(one(T), maximum(abs, problem.ics.u))
        for n in 0:ntime(problem)
            t = first(timespan(problem)) + n * timestep(problem)
            side = problem.bcs_function(t, problem.params)
            data = max(maximum(abs, side.left.u), maximum(abs, side.right.u))
            data ≤ scale ||
                throw(ArgumentError("a Dirichlet ansatz vanishes at both ends; the problem's " *
                                    "side data of u at t = $(t) reaches $(data), above $(scale)"))
        end
    end
    return nothing
end

# The checks of a moving-atom ansatz: one component, and the stored parameters finite, with
# positive widths or a positive η, in the element type of the problem.
function check_method_of_lines(problem::LagrangianPDEProblem{T},
        method::MethodOfLines{<:MovingAtomAnsatz}) where {T}
    a = ansatz(method)
    check_atom_components(a, problem)
    θ = convert(Vector{T}, method.parameters)
    check_atom_parameters(a, θ, θ, " in $(T)")
    return nothing
end

# The noun of the start check's message: a gauge of the chain, or of the moving-atom ansatz.
gauge_noun(::NestedSymbolicAnsatz) = "a gauge of the chain"
gauge_noun(::MovingAtomAnsatz) = "a gauge of the moving-atom ansatz"

"""
    check_gauge(method, problem, nodes, θ0)

Refuse initial parameters at which the tangent map `∂u/∂θ` at the nodes of the rule has a nullity
above zero, by [`gauge_nullity_audit`](@ref) with `rtol = 1e-11` on the map evaluated in `Float64`,
each of its nonzero columns scaled to unit norm. A zero column, a parameter the field does not
depend on, stays zero and counts as a gauge.
"""
function check_gauge(method::MethodOfLines, problem::LagrangianPDEProblem, nodes, θ0)
    J = tangent_map(method, problem, convert(Vector{Float64}, nodes),
        convert(Vector{Float64}, θ0))
    # A column scaling J D, with D diagonal and invertible, keeps the rank of J. The columns of
    # the nonlinear block scale with the amplitude of the field and those of the linear block do
    # not, so the rank rule reads the amplitude on the raw map and the rank on the scaled one.
    for j in axes(J, 2)
        c = norm(view(J, :, j))
        iszero(c) || (J[:, j] ./= c)
    end
    nullity = gauge_nullity_audit(J; rtol = 1e-11).nullity
    nullity == 0 ||
        throw(ArgumentError("the tangent map ∂u/∂θ at the initial parameters has nullity " *
                            "$(nullity) at the nodes of the rule: " *
                            gauge_noun(ansatz(method))))
    return nothing
end

function Cache{ST}(problem::LagrangianPDEProblem{T}, method::MethodOfLines;
        kwargs...) where {ST, T}
    check_method_of_lines(problem, method)
    a = ansatz(method)
    nodes, weights = nested_quadrature(a, problem)
    θ0 = convert(Vector{T}, method.parameters)
    method.gauge_check && check_gauge(method, problem, nodes, θ0)
    D = components(problem)
    n = length(nodes)
    span = xspan(problem)
    grid = collect(xgrid(problem))
    node_embed_T = spatial_embeddings(T, a, nodes, span)
    # the initial velocity: the weighted least-squares fit of v₀ at the nodes
    J = tangent_map(method, problem, nodes, θ0, node_embed_T)
    roots = repeat(sqrt.(weights), D)
    v0 = vec(problem.ics_function(nodes, problem.params).v)
    θ̇0 = (roots .* J) \ (roots .* convert(Vector{T}, v0))
    p0 = similar(θ0)
    velocity_gradient!(p0, method, problem, nodes, weights, θ0, θ0, θ̇0,
        first(timespan(problem)), node_embed_T)
    h = timestep(problem)
    node_embed = ST === T ? node_embed_T : spatial_embeddings(ST, a, nodes, span)
    grid_embed = _is_running_error(ST) ? _empty_spatial_embeddings(ST) :
                 spatial_embeddings(ST, a, grid, span)
    nθ = length(θ0)
    # a copy for every field, so that no two fields share an array
    S(values) = Vector{ST}(values)
    return MethodOfLinesCache{ST}(S(nodes), S(weights), S(grid), S(θ0),
        S(θ̇0), S(p0), S(θ0), S(p0), S(θ0), S(θ0 .+ h .* θ̇0),
        zeros(ST, D * n), zeros(ST, D * n), zeros(ST, D * n), zeros(ST, nθ), zero(ST),
        Int[], ST[], ST[], ST[], Bool[], 0, ST[], ST[],
        zeros(ST, nθ), zeros(ST, nθ), zeros(ST, nθ), zeros(ST, nθ),
        node_embed, grid_embed)
end

CacheType(ST, problem::LagrangianPDEProblem, ::MethodOfLines) = MethodOfLinesCache{ST}

function _residual_scratch(c::MethodOfLinesCache{T}, x::AbstractVector{T}) where {T}
    length(x) == length(c.residual_scratch) && return c.residual_scratch
    return similar(x)
end

nlsolution(c::ParameterStepCache) = c.x

function Base.show(io::IO, cache::MethodOfLinesCache{ST}) where {ST}
    print(io, "MethodOfLinesCache{$ST} with $(length(cache.x)) parameters")
end

"""
    reset!(cache::ParameterStepCache)

Return the cache to the start of a run: the initial parameters and momentum as the last step's, no
step taken, no record of a solve, and the zero trace and anchor energy of a new cache.
"""
function reset!(c::ParameterStepCache)
    c.steps = 0
    copyto!(c.θ, c.θ0)
    copyto!(c.p, c.p0)
    copyto!(c.previous, c.θ0)
    fill!(c.trace_u, 0)
    fill!(c.trace_v, 0)
    fill!(c.trace_w, 0)
    fill!(c.trace_θ, 0)
    c.anchor = zero(c.anchor)
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.bounds)
    empty!(c.converged)
    return nothing
end

"""
    solve_stats(cache::ParameterStepCache)

The records of the steps' nonlinear solves, as the named tuple
`(; iterations, residuals, initial_residuals, bounds, converged)`, one entry per step taken since
the last [`reset!`](@ref): `converged` is whether the code of the status that
[`step_status`](@ref) returns is `SUCCESS`, `residuals` the norm the solve returned, and
`initial_residuals` and `bounds` the norm and the round-off bound of the step's residual at its
guess, as [`step_residual_and_bound`](@ref) gives them.
"""
function solve_stats(c::ParameterStepCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
end

"""
    top_trace(cache::MethodOfLinesCache)

The trace of the last step: its midpoint state `(u, v, w)` at the nodes of the ansatz's rule,
component-major, the energy of the anchor at the midpoint as `anchor`, and the midpoint parameters
`θₘ = (θₙ + θₙ₊₁)/2` as `θ`, zero in a new or reset cache.
"""
function top_trace(c::MethodOfLinesCache)
    return (u = c.trace_u, v = c.trace_v, w = c.trace_w, anchor = c.anchor, θ = c.trace_θ)
end

# The midpoint time of the step that `sol` ends, read only where the problem has a forcing, so that
# an unforced step takes `sol = nothing`.
function step_midtime(problem::LagrangianPDEProblem{T}, sol) where {T}
    problem.forcing === nothing && return zero(T)
    return T(first(sol.t) - timestep(problem) / 2)
end

"""
    residual!(b, x, sol, params, int)

The step equation of a method of lines, `∂S/∂θₙ(θₙ, x) + pₙ`, for the parameters `x` at the end of
the step, with `θₙ` and `pₙ` of the cache.
"""
function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:MethodOfLines, <:LagrangianPDEProblem}) where {ST}
    c = cache(int)
    p = problem(int)
    embed = _residual_embeddings(int, c, ST)
    action_gradient!(b, method(int), p, c.nodes, c.weights, c.θ0, c.θ, x,
        step_midtime(p, sol), Val(1), embed)
    for i in eachindex(b)
        b[i] += c.p[i]
    end
    return nothing
end

"""
    initial_guess!(sol, history, params, int)

The guess of a step: `2θₙ − θₙ₋₁`, and `θ⁰ + h θ̇⁰` for the first step of a run.
"""
function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:MethodOfLines, <:LagrangianPDEProblem})
    c = cache(int)
    if c.steps == 0
        c.x .= c.θ0 .+ timestep(problem(int)) .* c.θ̇0
    else
        c.x .= 2 .* c.θ .- c.previous
    end
    return nothing
end

"""
    integrate_step!(sol, history, params, int)

One step of a [`ParameterStepMethod`](@ref): the integrator's nonlinear solver determines the
step's unknowns, `θₙ₊₁` for a method of lines, `[θₙ₊₁; a]` for a tangent bubble method and
`[Λ; θₙ₊₁]` for a leaf method, the cache records the solve, [`correct_step!`](@ref) corrects the
unknowns where the method has such a correction, and [`update!`](@ref) writes the step into the
solution and the cache.

The norm `r₀` and the round-off bound `β` of the residual at the guess come from one evaluation,
by [`step_residual_and_bound`](@ref), and [`solve_bounded!`](@ref) adds `β` to `f_abstol`. The
step returns the `GeometricSolvers.SolverStatus` of that solve as [`step_status`](@ref) reads it,
with the Frobenius norm of the ForwardDiff Jacobian of [`residual!`](@ref) at the returned
unknowns, which it evaluates only for a `STALLED` status whose last step lies within the step
test; GeometricIntegratorsBase's run acts on that status. A step whose status is `NONFINITE` or
`SINGULAR` records nothing and updates nothing. The record of a step is converged where the
returned code is `SUCCESS`.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:ParameterStepMethod,
            <:Union{LagrangianPDEProblem, ScalarLawProblem}})
    c = cache(int)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol, params, int)
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    status = step_status(status, x, solver(int).options,
        () -> norm(step_jacobian(x, sol, params, int)))
    push!(c.iterations, status.iterations)
    push!(c.residuals, status.fnorm)
    push!(c.initial_residuals, r₀)
    push!(c.bounds, β)
    push!(c.converged, status.code == GeometricSolvers.SUCCESS)
    correct_step!(x, sol, params, int)
    update!(sol, params, x, int)
    return status
end

"""
    step_jacobian(x, sol, params, int)

The Jacobian at `x` of the [`residual!`](@ref) of a step, by ForwardDiff.
"""
function step_jacobian(x, sol, params, int)
    return jacobian((b, y) -> residual!(b, y, sol, params, int), similar(x), x)
end

"""
    correct_step!(x, sol, params, int)

A correction of the unknowns `x` of a step after the solver has stopped and before the step is
written. The default changes nothing. The record of the solve holds the state before it.
"""
correct_step!(x, sol, params, int) = nothing

"""
    step_status(status, x, options, jacobian_norm)

The status of a step's solve as the method returns it. With the bound of the step test of the
solver's `options`, `s = max(x_abstol, x_reltol ‖x‖₂)`, a `STALLED` status comes back with the code
`SUCCESS` and every other field unchanged where its last step lies within the step test,
`‖Δx‖₂ ≤ s`, a step of norm zero included, and its residual lies within the reach of such a step,
`‖F‖₂ ≤ ‖J‖_F s`, where `‖J‖_F` is the Frobenius norm of the Jacobian of the step equation at `x`
that the function `jacobian_norm()` returns, and both bounds are finite. `jacobian_norm` is called
only for a `STALLED` status whose last step passes the step test. Every other status comes back as
it is, a residual that is not finite included.

A solve whose residual floor lies above its stop, as at tolerances that a caller names, which the
round-off bound does not raise, stalls at the round-off of `x`, with a last step below the step
test or of norm zero, where `x + Δx` rounds to `x`; GeometricSolvers' own step test needs a step
of nonzero norm, and reports such a solve as `STALLED`. A line search that ends on a
step of norm zero far from a root also stalls, with a residual above the reach of a step at the
round-off of `x`, and stays `STALLED`.
"""
function step_status(status::GeometricSolvers.SolverStatus{R}, x, options,
        jacobian_norm) where {R}
    status.code == GeometricSolvers.STALLED || return status
    bound = max(options.x_abstol, options.x_reltol * norm(x))
    (isfinite(bound) && status.stepnorm ≤ bound) || return status
    reach = jacobian_norm() * bound
    (isfinite(reach) && status.fnorm ≤ reach) || return status
    return GeometricSolvers.SolverStatus{R}(
        GeometricSolvers.SUCCESS, status.f_calls, status.iterations, status.fnorm,
        status.stepnorm, status.step_failures, status.promoted, status.stationary,
        status.jvp_calls, status.rank, status.nullnorm, status.gradratio, status.rate,
        status.contracted, status.reused)
end

"""
    update!(sol, params, x, int)

Write the step that ends at the parameters `x` into the solution and the cache: the momentum
`pₙ₊₁ = ∂S/∂θₙ₊₁`, the trace of the step's midpoint, the solution at the nodes of the output grid,
and `θₙ₊₁` and `pₙ₊₁` as the cache's last step.
"""
function update!(sol, params, x::AbstractVector,
        int::GeometricIntegrator{<:MethodOfLines, <:LagrangianPDEProblem})
    Base.require_one_based_indexing(x)
    c = cache(int)
    length(x) == length(c.θ) ||
        throw(DimensionMismatch(
            "update!: x has length $(length(x)), expected $(length(c.θ))"))
    p = problem(int)
    m = method(int)
    h = timestep(p)
    momentum = c.momentum_scratch
    θm = c.θm_scratch
    θ̇ = c.θ̇_scratch
    action_gradient!(momentum, m, p, c.nodes, c.weights, c.θ0, c.θ, x,
        step_midtime(p, sol), Val(2), c.node_embeddings)
    @inbounds for i in eachindex(θ̇)
        θ̇[i] = (x[i] - c.θ[i]) / h
        θm[i] = (c.θ[i] + x[i]) / 2
    end
    field_state!(c.trace_u, c.trace_v, c.trace_w, m, p, c.nodes, θm, θ̇, c.node_embeddings)
    copyto!(c.trace_θ, θm)
    c.anchor = anchor_energy(m, eltype(c.θ)(m.μ), θm, θ̇, c.θ0)
    field_state!(sol.u, sol.v, sol.w, m, p, c.grid, x, θ̇, c.grid_embeddings)
    copyto!(c.previous, c.θ)
    copyto!(c.θ, x)
    copyto!(c.p, momentum)
    c.steps += 1
    return nothing
end
