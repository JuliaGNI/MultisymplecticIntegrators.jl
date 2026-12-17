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
kernels can differ in the order of the terms of their sums (K59 in `KNOWN_ISSUES.md`), and the two
selections differ outside the domain of a function of the chain, where the kernels return `NaN`
and ForwardDiff throws a `DomainError`. Every higher derivative is ForwardDiff's over them: the
gradients of the action and of the averaged Lagrangian and the Jacobian of the step equation.

# The solve

The default solver is GeometricSolvers' `Newton` with an LU linear solve, `Backtracking` and the
Jacobian of the step equation by ForwardDiff, at the [`default_options`](@ref) of the method, whose
`f_abstol` the solve of a step raises by the [`roundoff_bound`](@ref) of its step equation at the
guess. The bound evaluates the field in [`RunningError`](@ref) arithmetic, which has no method for
the piecewise and rounding functions, such as `mod2pi`, nor for the functions of other modules: a
chain that calls one runs at a tolerance that the caller names, which turns the bound off (see
[`roundoff_bounded`](@ref)). A step has converged where its solve passes the residual test,
status `SUCCESS`, or stalls at the round-off of `θ` with its last step within the step test and
the residual test failing, which GeometricSolvers reports as `STALLED`, and its residual at most
the Frobenius norm of the step equation's Jacobian times the bound of the step test. The step
returns such a status with the code `SUCCESS`, as [`step_status`](@ref) does, so that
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
       SpaceTimeMethod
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

function default_solver(::MethodOfLines)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.Backtracking())
end

newton_cut(::MethodOfLines, ::Type) = nothing

"""
    default_options(method::MethodOfLines, problem)

The solver options of a method of lines: GeometricIntegratorsBase's `default_options` with
`f_abstol = 8 eps(T)`, `f_reltol = 0` and `x_reltol = 4 eps(T)` in the element type `T` of the
problem, and the max norm in the residual test. A step converges at the [`roundoff_bound`](@ref)
of its step equation in that norm, `eps(T) ‖m‖∞`, which the solve adds to `f_abstol` (see
[`has_roundoff_bound`](@ref)), so that the stop scales with the state as the residual's floor
does. A step can also stop at the round-off of `θ`, which [`step_status`](@ref) reads.
"""
function default_options(::MethodOfLines, problem::GeometricProblem)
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

# The state of the field at one point, `x`: `u`, its slope `w = ∂ₓu` and its velocity
# `v = ∂u/∂θ θ̇`, with the parameters `ps` of `seeded_parameters`. With ForwardDiff's derivatives,
# one forward-mode pass of two partials, with the parameters seeded under the same tag.
@inline function node_state(ansatz::ForwardDiffAnsatz, ps, x::S, span,
        ::Type{TT}) where {S, TT}
    out = nested_field(ansatz, ps, Dual{TT}(x, one(S), zero(S)), span)
    u = [value(TT, o) for o in out]
    w = [dual_partials(TT, o, 1) for o in out]
    v = [dual_partials(TT, o, 2) for o in out]
    return u, v, w
end

# With the symbolic derivatives, the chain's value `c`, its derivative `∂c/∂input` in the input and
# `∂c/∂θ` in the flat parameters from the kernels, and the chain rule of the embedding,
# `u = B c`, `w = B′ c + B ∂c/∂input · input′` and `v = B ∂c/∂θ · θ̇`.
@inline function node_state(ansatz::KernelNestedAnsatz, ps, x::S, span, ::Type) where {S}
    θ, θ̇ = ps
    input, slope, B, B′ = nested_embedding(ansatz, x, span)
    c = ansatz.kernels.value(input, θ)
    cx = ansatz.kernels.slope(input, θ)
    cθ = ansatz.kernels.gradient(input, θ)
    u = [B * c[d] for d in eachindex(c)]
    w = [embedded_slope(ansatz.x_boundary, B, B′, c[d], row_dot(cx, d, slope))
         for d in eachindex(c)]
    v = [B * row_dot(cθ, d, θ̇) for d in eachindex(c)]
    return u, v, w
end

# The slope `w` of one component from the chain's value `c` and its derivative `cx` in `x`:
# `B′ c + B cx` under `Dirichlet()`, and `cx` alone where `B = 1` and `B′ = 0`, so that a value
# that overflows leaves the slope finite, as under ForwardDiff.
embedded_slope(::Dirichlet, B, B′, c, cx) = B′ * c + B * cx
embedded_slope(::Union{Free, Periodic}, B, B′, c, cx) = cx

# The parameters `θ` with the direction `θ̇` in the form that `node_state` reads: with ForwardDiff's
# derivatives, `θ` seeded with `θ̇` in the second partial, unflattened into the chain's layout, or
# flat where the layout is `nothing`; with the symbolic ones, the flat `θ` and `θ̇` in the element
# type `S`, `θ` with its partials.
function seeded_parameters(::ForwardDiffAnsatz, layout, θ::AbstractVector,
        θ̇::AbstractVector, ::Type{S}, ::Type{TT}) where {S, TT}
    seeded = [Dual{TT}(S(θ[i]), zero(S), S(θ̇[i])) for i in eachindex(θ)]
    return layout === nothing ? seeded : unflatten(layout, seeded)
end

function seeded_parameters(::KernelNestedAnsatz, layout, θ::AbstractVector,
        θ̇::AbstractVector, ::Type{S}, ::Type) where {S}
    return [S(θ[i]) for i in eachindex(θ)], [S(θ̇[i]) for i in eachindex(θ̇)]
end

# The density at one node, as a sum of its components for a density of one component at a time,
# and on the `D` values at once for one that couples them.
@inline function node_lagrangian(density::LagrangianDensity, u, v, w, params)
    total = zero(first(u))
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

"""
    averaged_lagrangian(method, problem, nodes, weights, θ0, θ, θ̇, t)

`L̄(θ, θ̇, t)`: the density at the state of `(θ, θ̇)` on the rule's `nodes` and `weights`, with the
problem's forcing at `t` and the anchor of the method about the initial parameters `θ0`.
"""
function averaged_lagrangian(method::MethodOfLines, problem::LagrangianPDEProblem{T},
        nodes::AbstractVector, weights::AbstractVector, θ0, θ, θ̇, t) where {T}
    S = promote_type(eltype(θ), eltype(θ̇), T)
    TT = StateTag
    a = ansatz(method)
    span = xspan(problem)
    ps = seeded_parameters(a, method.layout, θ, θ̇, S, TT)
    total = zero(S)
    for r in eachindex(nodes)
        u, v, w = node_state(a, ps, S(nodes[r]), span, TT)
        density = node_lagrangian(problem.density, u, v, w,
            point_parameters(problem.params, nodes[r]))
        if problem.forcing !== nothing
            f = forcing_value(problem, t, nodes[r])
            for d in eachindex(u)
                density += forcing_component(problem, f, d) * u[d]
            end
        end
        total += weights[r] * density
    end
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

"""
    action_gradient!(g, method, problem, nodes, weights, θ0, θa, θb, tm, side)

The gradient of the step's action `S(θa, θb)` with respect to `θa` for `side = Val(1)` and to `θb`
for `side = Val(2)`, into `g`: one forward-mode pass of one partial per parameter.
"""
function action_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θa, θb, tm,
        ::Val{side}) where {T, side}
    S = promote_type(eltype(θa), eltype(θb), T)
    TT = GradientTag
    seeded = [Dual{TT}(S(side == 1 ? θa[j] : θb[j]), zero(S)) for j in eachindex(θa)]
    for i in eachindex(seeded)
        i > 1 && (seeded[i - 1] = Dual{TT}(value(TT, seeded[i - 1]), zero(S)))
        seeded[i] = Dual{TT}(value(TT, seeded[i]), one(S))
        action = side == 1 ?
                 step_action(method, problem, nodes, weights, θ0, seeded, θb, tm) :
                 step_action(method, problem, nodes, weights, θ0, θa, seeded, tm)
        g[i] = dual_partials(TT, action, 1)
    end
    return g
end

"""
    velocity_gradient!(g, method, problem, nodes, weights, θ0, θ, θ̇, t)

`∂L̄/∂θ̇(θ, θ̇, t)` into `g`, the momentum of the continuous Legendre transform: one forward-mode
pass of one partial per parameter.
"""
function velocity_gradient!(g::AbstractVector, method::MethodOfLines,
        problem::LagrangianPDEProblem{T}, nodes, weights, θ0, θ, θ̇, t) where {T}
    S = promote_type(eltype(θ), eltype(θ̇), T)
    TT = GradientTag
    seeded = [Dual{TT}(S(θ̇[j]), zero(S)) for j in eachindex(θ̇)]
    for i in eachindex(seeded)
        i > 1 && (seeded[i - 1] = Dual{TT}(value(TT, seeded[i - 1]), zero(S)))
        seeded[i] = Dual{TT}(value(TT, seeded[i]), one(S))
        g[i] = dual_partials(TT,
            averaged_lagrangian(method, problem, nodes, weights, θ0, θ, seeded, t), 1)
    end
    return g
end

"""
    tangent_map(method, problem, nodes, θ)

The tangent map `∂u/∂θ` of the ansatz at the parameters `θ` and the points `nodes`, with a row per
point and component, component-major, and a column per parameter, in the element type of `θ`.
"""
function tangent_map(method::MethodOfLines, problem::LagrangianPDEProblem,
        nodes::AbstractVector, θ::AbstractVector{S}) where {S}
    D = components(problem)
    J = zeros(S, D * length(nodes), length(θ))
    tangent_map!(J, ansatz(method), method.layout, nodes, θ, map(S, xspan(problem)))
    return J
end

# With ForwardDiff's derivatives, the column `j` is the velocity of the direction `eⱼ`.
function tangent_map!(J::AbstractMatrix, a::ForwardDiffAnsatz, layout, nodes,
        θ::AbstractVector{S}, span) where {S}
    n = length(nodes)
    TT = StateTag
    for j in eachindex(θ)
        direction = zeros(S, length(θ))
        direction[j] = one(S)
        ps = seeded_parameters(a, layout, θ, direction, S, TT)
        for i in 1:n
            _, v, _ = node_state(a, ps, S(nodes[i]), span, TT)
            for d in eachindex(v)
                J[(d - 1) * n + i, j] = v[d]
            end
        end
    end
    return J
end

# With the symbolic derivatives, the row of a node and a component is `B ∂c/∂θ`, from one call of
# the kernel per node.
function tangent_map!(J::AbstractMatrix, a::KernelNestedAnsatz, layout, nodes,
        θ::AbstractVector{S}, span) where {S}
    n = length(nodes)
    for i in 1:n
        input, _, B, _ = nested_embedding(a, S(nodes[i]), span)
        cθ = a.kernels.gradient(input, θ)
        for j in axes(cθ, 2), d in axes(cθ, 1)

            J[(d - 1) * n + i, j] = B * cθ[d, j]
        end
    end
    return J
end

"""
    field_state!(u, v, w, method, problem, points, θ, θ̇)

The state `(u, v, w)` of `(θ, θ̇)` at `points`, component-major, into `u`, `v` and `w`.
"""
function field_state!(u::AbstractVector, v::AbstractVector, w::AbstractVector,
        method::MethodOfLines, problem::LagrangianPDEProblem{T}, points::AbstractVector,
        θ, θ̇) where {T}
    a = ansatz(method)
    TT = StateTag
    ps = seeded_parameters(a, method.layout, θ, θ̇, T, TT)
    n = length(points)
    span = xspan(problem)
    for i in 1:n
        ui, vi, wi = node_state(a, ps, T(points[i]), span, TT)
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
    MethodOfLinesCache{ST}

The cache of a method of lines: the nodes and the weights of the ansatz's rule, the nodes of the
output grid, the initial parameters `θ⁰`, the initial velocity `θ̇⁰` and the initial momentum `p₀`;
the parameters `θₙ` and the momentum `pₙ` of the last step and the parameters `θₙ₋₁` before them;
the solver's vector; the trace of the last step and the energy of its anchor; the record of the
solve of every step; and, in `roundoff_x` and `roundoff_b`, the iterate and the residual of the
evaluation of [`roundoff_bound`](@ref), in the cache of element type `RunningError{T}`, empty in
every other cache.
"""
mutable struct MethodOfLinesCache{ST} <: IntegratorCache{ST}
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
    nodes, weights = nested_quadrature(ansatz(method), problem)
    θ0 = convert(Vector{T}, method.parameters)
    method.gauge_check && check_gauge(method, problem, nodes, θ0)
    D = components(problem)
    n = length(nodes)
    # the initial velocity: the weighted least-squares fit of v₀ at the nodes
    J = tangent_map(method, problem, nodes, θ0)
    roots = repeat(sqrt.(weights), D)
    v0 = vec(problem.ics_function(nodes, problem.params).v)
    θ̇0 = (roots .* J) \ (roots .* convert(Vector{T}, v0))
    p0 = similar(θ0)
    velocity_gradient!(p0, method, problem, nodes, weights, θ0, θ0, θ̇0,
        first(timespan(problem)))
    h = timestep(problem)
    # a copy for every field, so that no two fields share an array
    S(values) = Vector{ST}(values)
    return MethodOfLinesCache{ST}(S(nodes), S(weights), S(collect(xgrid(problem))), S(θ0),
        S(θ̇0), S(p0), S(θ0), S(p0), S(θ0), S(θ0 .+ h .* θ̇0),
        zeros(ST, D * n), zeros(ST, D * n), zeros(ST, D * n), zeros(ST, length(θ0)), zero(ST),
        Int[], ST[], ST[], ST[], Bool[], 0, ST[], ST[])
end

CacheType(ST, problem::LagrangianPDEProblem, ::MethodOfLines) = MethodOfLinesCache{ST}

nlsolution(c::MethodOfLinesCache) = c.x

function Base.show(io::IO, cache::MethodOfLinesCache{ST}) where {ST}
    print(io, "MethodOfLinesCache{$ST} with $(length(cache.x)) parameters")
end

"""
    reset!(cache::MethodOfLinesCache)

Return the cache to the start of a run: the initial parameters and momentum as the last step's, no
step taken, no record of a solve, and the zero trace and anchor energy of a new cache.
"""
function reset!(c::MethodOfLinesCache)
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
    solve_stats(cache::MethodOfLinesCache)

The records of the steps' nonlinear solves, as the named tuple
`(; iterations, residuals, initial_residuals, bounds, converged)`, one entry per step taken since
the last [`reset!`](@ref): `converged` is whether the code of the status that
[`step_status`](@ref) returns is `SUCCESS`, `residuals` the norm the solve returned, and `bounds`
the [`step_bound`](@ref) of the step at its guess.
"""
function solve_stats(c::MethodOfLinesCache)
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
    action_gradient!(b, method(int), p, c.nodes, c.weights, c.θ0, c.θ, x,
        step_midtime(p, sol), Val(1))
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

One step of a method of lines: the integrator's nonlinear solver determines `θₙ₊₁`, the cache
records the solve, and [`update!`](@ref) writes the step into the solution and the cache.

The [`step_bound`](@ref) at the guess is the step's round-off bound, which [`solve_bounded!`](@ref)
adds to `f_abstol`. The step returns the `GeometricSolvers.SolverStatus` of that solve as
[`step_status`](@ref) reads it, with the Frobenius norm of the ForwardDiff Jacobian of
[`residual!`](@ref) at the returned parameters, which it evaluates only for a `STALLED` status
whose last step lies within the step test; GeometricIntegratorsBase's run acts on that status. A
step whose status is `NONFINITE` or `SINGULAR` records nothing and updates nothing. The record of
a step is converged where the returned code is `SUCCESS`.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:MethodOfLines, <:LagrangianPDEProblem})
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
    c = cache(int)
    p = problem(int)
    m = method(int)
    h = timestep(p)
    momentum = similar(c.p)
    action_gradient!(momentum, m, p, c.nodes, c.weights, c.θ0, c.θ, x,
        step_midtime(p, sol), Val(2))
    θ̇ = (x .- c.θ) ./ h
    θm = (c.θ .+ x) ./ 2
    field_state!(c.trace_u, c.trace_v, c.trace_w, m, p, c.nodes, θm, θ̇)
    copyto!(c.trace_θ, θm)
    c.anchor = anchor_energy(m, eltype(c.θ)(m.μ), θm, θ̇, c.θ0)
    field_state!(sol.u, sol.v, sol.w, m, p, c.grid, x, θ̇)
    copyto!(c.previous, c.θ)
    copyto!(c.θ, x)
    copyto!(c.p, momentum)
    c.steps += 1
    return nothing
end
