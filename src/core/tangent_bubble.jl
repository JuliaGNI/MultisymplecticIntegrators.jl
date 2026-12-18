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
struct TangentBubbleMethod{M <: MethodOfLines{<:NestedSymbolicAnsatz}} <: SpaceTimeMethod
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

default_solver(method::TangentBubbleMethod) = default_solver(method.lines)

newton_cut(::TangentBubbleMethod, ::Type) = nothing

"""
    default_options(method::TangentBubbleMethod, problem)

The solver options of the [`MethodOfLines`](@ref) of the same arguments: `f_abstol = 8 eps(T)`,
`f_reltol = 0` and `x_reltol = 4 eps(T)` in the element type `T` of the problem, and the max norm
in the residual test.
"""
function default_options(method::TangentBubbleMethod, problem::GeometricProblem)
    return default_options(method.lines, problem)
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

# The parameters `θ` seeded with `direction` under `TangentBubbleTag`, in the form that
# `_node_state!` reads, with a zero velocity.
function bubble_seeded_parameters(method::TangentBubbleMethod, θ, direction, ::Type{S}) where {S}
    E = Dual{TangentBubbleTag, S, 1}
    θε = E[Dual{TangentBubbleTag}(S(θ[i]), S(direction[i])) for i in eachindex(θ)]
    return seeded_parameters(ansatz(method), method.lines.layout, θε, zero(θε), E, StateTag)
end

# The chain of `D` components at the point `x` on both ends of the step: `(Φₙ, ∂ₓΦₙ, b, ∂ₓb)` from
# `psa`, θₙ seeded with the amplitudes, and `(Φₙ₊₁, ∂ₓΦₙ₊₁)` from `psb`, θₙ₊₁ with a zero seed.
@inline function slab_node(a::NestedSymbolicAnsatz, psa, psb, x::S, span, D) where {S}
    E = TangentBubbleTag
    ua, va, wa = Vector{S}(undef, D), Vector{S}(undef, D), Vector{S}(undef, D)
    ub, vb, wb = Vector{S}(undef, D), Vector{S}(undef, D), Vector{S}(undef, D)
    _node_state!(ua, va, wa, a, psa, x, span, nothing, nothing, 0, StateTag)
    _node_state!(ub, vb, wb, a, psb, x, span, nothing, nothing, 0, StateTag)
    return ([value(E, o) for o in ua], [value(E, o) for o in wa],
        [dual_partials(E, o, 1) for o in ua], [dual_partials(E, o, 1) for o in wa],
        [value(E, o) for o in ub], [value(E, o) for o in wb])
end

# The state `(u, v, w)` of the slab at `τ` from the parts of `slab_node`.
@inline function slab_state(Φa, wa, b, bx, Φb, wb, τ, h)
    e = τ * (1 - τ)
    u = [(1 - τ) * Φa[d] + τ * Φb[d] + e * b[d] for d in eachindex(Φa)]
    v = [(Φb[d] - Φa[d] + (1 - 2τ) * b[d]) / h for d in eachindex(Φa)]
    w = [(1 - τ) * wa[d] + τ * wb[d] + e * bx[d] for d in eachindex(Φa)]
    return u, v, w
end

# The state at the end of the step, τ = 1: `u` and `w` of θₙ₊₁ and `v = [Φₙ₊₁ − Φₙ − b]/h`.
@inline function end_state(Φa, wa, b, bx, Φb, wb, h)
    return Φb, [(Φb[d] - Φa[d] - b[d]) / h for d in eachindex(Φb)], wb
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
    return slab_action(method, problem, nodes, weights, θa, θb, a, tn)
end

function slab_action(method::TangentBubbleMethod, problem::LagrangianPDEProblem{T}, nodes,
        weights, θa, θb, a, tn) where {T}
    length(a) == length(θa) ||
        throw(ArgumentError("the amplitudes must have one entry per parameter, " *
                            "$(length(θa)), got $(length(a))"))
    S = promote_type(eltype(θa), eltype(θb), eltype(a), T)
    E = Dual{TangentBubbleTag, S, 1}
    an = ansatz(method)
    span = xspan(problem)
    D = components(problem)
    h = timestep(problem)
    τs, Ws = gauss_legendre(2, T)
    psa = bubble_seeded_parameters(method, θa, a, S)
    psb = bubble_seeded_parameters(method, θb, zeros(S, length(θb)), S)
    field = zero(S)
    for r in eachindex(nodes)
        parts = slab_node(an, psa, psb, E(S(nodes[r])), span, D)
        params = point_parameters(problem.params, nodes[r])
        for q in eachindex(τs)
            u, v, w = slab_state(parts..., τs[q], h)
            density = node_lagrangian(problem.density, u, v, w, params)
            if problem.forcing !== nothing
                f = forcing_value(problem, tn + h * τs[q], nodes[r])
                for d in eachindex(u)
                    density += forcing_component(problem, f, d) * u[d]
                end
            end
            field += Ws[q] * weights[r] * density
        end
    end
    μ = T(method.lines.μ)
    anchor = zero(S)
    for q in eachindex(τs)
        anchor += Ws[q] * slab_anchor(method, μ, θa, θb, a, τs[q], h)
    end
    return h * (field + anchor)
end

# The gradient of the slab action with respect to `θₙ` for `side = Val(1)`, to `θₙ₊₁` for
# `Val(2)` and to `a` for `Val(3)`, into `g`: one forward-mode pass of one partial per entry.
function slab_gradient!(g::AbstractVector, method::TangentBubbleMethod,
        problem::LagrangianPDEProblem{T}, nodes, weights, θa, θb, a, tn,
        ::Val{side}) where {T, side}
    S = promote_type(eltype(θa), eltype(θb), eltype(a), T)
    TT = GradientTag
    y = side == 1 ? θa : side == 2 ? θb : a
    seeded = [Dual{TT}(S(y[j]), zero(S)) for j in eachindex(y)]
    for i in eachindex(seeded)
        i > 1 && (seeded[i - 1] = Dual{TT}(value(TT, seeded[i - 1]), zero(S)))
        seeded[i] = Dual{TT}(value(TT, seeded[i]), one(S))
        action = side == 1 ?
                 slab_action(method, problem, nodes, weights, seeded, θb, a, tn) :
                 side == 2 ?
                 slab_action(method, problem, nodes, weights, θa, seeded, a, tn) :
                 slab_action(method, problem, nodes, weights, θa, θb, seeded, tn)
        g[i] = dual_partials(TT, action, 1)
    end
    return g
end

# The state of the slab at `points` from `state`, `slab_state` at one `τ` or `end_state`, into
# `u`, `v` and `w`, component-major.
function bubble_field!(state::F, u::AbstractVector, v::AbstractVector, w::AbstractVector,
        method::TangentBubbleMethod, problem::LagrangianPDEProblem{T}, points, θa, θb,
        a) where {F, T}
    E = Dual{TangentBubbleTag, T, 1}
    psa = bubble_seeded_parameters(method, θa, a, T)
    psb = bubble_seeded_parameters(method, θb, zeros(T, length(θb)), T)
    an = ansatz(method)
    span = xspan(problem)
    D = components(problem)
    n = length(points)
    for i in 1:n
        ui, vi, wi = state(slab_node(an, psa, psb, E(T(points[i])), span, D)...)
        for d in eachindex(ui)
            k = (d - 1) * n + i
            u[k] = ui[d]
            v[k] = vi[d]
            w[k] = wi[d]
        end
    end
    return nothing
end

"""
    TangentBubbleCache{ST}

The cache of a [`TangentBubbleMethod`](@ref): the nodes and the weights of the ansatz's rule, the
nodes of the output grid, the initial parameters `θ⁰`, velocity `θ̇⁰` and momentum `p₀` of the
method of lines; the parameters `θₙ`, the momentum `pₙ` and the amplitudes `a` of the last step
and the parameters `θₙ₋₁` before them; the solver's vector `[θₙ₊₁; a]`; the trace of the last
step; the record of the solve of every step; and, in `roundoff_x` and `roundoff_b`, the iterate
and the residual of the evaluation of [`roundoff_bound`](@ref), in the cache of element type
`RunningError{T}`, empty in every other cache.
"""
mutable struct TangentBubbleCache{ST} <: IntegratorCache{ST}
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
        zeros(ST, P), zero(ST), Int[], ST[], ST[], ST[], Bool[], 0, ST[], ST[])
end

CacheType(ST, problem::LagrangianPDEProblem, ::TangentBubbleMethod) = TangentBubbleCache{ST}

nlsolution(c::TangentBubbleCache) = c.x

function Base.show(io::IO, cache::TangentBubbleCache{ST}) where {ST}
    print(io, "TangentBubbleCache{$ST} with $(length(cache.θ)) parameters")
end

"""
    reset!(cache::TangentBubbleCache)

Return the cache to the start of a run: the initial parameters and momentum as the last step's,
zero amplitudes, no step taken, no record of a solve, and the zero trace of a new cache.
"""
function reset!(c::TangentBubbleCache)
    c.steps = 0
    copyto!(c.θ, c.θ0)
    copyto!(c.p, c.p0)
    copyto!(c.previous, c.θ0)
    fill!(c.a, 0)
    fill!(c.trace_u, 0)
    fill!(c.trace_v, 0)
    fill!(c.trace_w, 0)
    fill!(c.trace_θ, 0)
    fill!(c.trace_a, 0)
    c.anchor = zero(c.anchor)
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.bounds)
    empty!(c.converged)
    return nothing
end

"""
    solve_stats(cache::TangentBubbleCache)

The records of the steps' nonlinear solves, `(; iterations, residuals, initial_residuals, bounds,
converged)`, one entry per step taken since the last [`reset!`](@ref), as for a method of lines:
`converged` is whether the code of the status that [`step_status`](@ref) returns is `SUCCESS`,
`residuals` the norm the solve returned, and `bounds` the [`step_bound`](@ref) of the step at its
guess.
"""
function solve_stats(c::TangentBubbleCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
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
    slab_gradient!(view(b, 1:P), m, p, c.nodes, c.weights, c.θ, θb, a, tn, Val(1))
    slab_gradient!(view(b, (P + 1):(2P)), m, p, c.nodes, c.weights, c.θ, θb, a, tn, Val(3))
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
    integrate_step!(sol, history, params, int)

One step of a [`TangentBubbleMethod`](@ref), as a step of a method of lines: the solve of the step
equations for `[θₙ₊₁; a]` at `f_abstol` raised by the [`step_bound`](@ref) at the guess, the status
of [`step_status`](@ref) with the Frobenius norm of the ForwardDiff Jacobian of
[`residual!`](@ref), the record of the solve, and [`update!`](@ref). A step whose status is
`NONFINITE` or `SINGULAR` records nothing and updates nothing.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:TangentBubbleMethod, <:LagrangianPDEProblem})
    c = cache(int)
    x = nlsolution(int)
    r₀ = guess_residual(x, sol, params, int)
    β = step_bound(x, sol, params, int)
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    status = step_status(status, x, solver(int).options,
        () -> norm(jacobian((b, y) -> residual!(b, y, sol, params, int), similar(x), x)))
    push!(c.iterations, status.iterations)
    push!(c.residuals, status.fnorm)
    push!(c.initial_residuals, r₀)
    push!(c.bounds, β)
    push!(c.converged, status.code == GeometricSolvers.SUCCESS)
    update!(sol, params, x, int)
    return status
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
        Val(2))
    half = T(1) / 2
    bubble_field!((parts...) -> slab_state(parts..., half, h), c.trace_u, c.trace_v,
        c.trace_w, m, p, c.nodes, c.θ, θb, a)
    c.trace_θ .= (c.θ .+ θb) ./ 2
    copyto!(c.trace_a, a)
    c.anchor = slab_anchor(m, T(m.lines.μ), c.θ, θb, a, half, h)
    bubble_field!((parts...) -> end_state(parts..., h), sol.u, sol.v, sol.w, m, p, c.grid,
        c.θ, θb, a)
    copyto!(c.previous, c.θ)
    copyto!(c.θ, θb)
    copyto!(c.a, a)
    copyto!(c.p, momentum)
    c.steps += 1
    return nothing
end
