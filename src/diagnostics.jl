"""
    energy_density(density, u, v, w, params = density_params(density))

The Hamiltonian density of a Lagrangian density, `v ∂L/∂v − L`.

For a density `L(u, v, w)` whose field has velocity `v = ∂ₜu` and slope `w = ∂ₓu`, the quantity
conserved by the continuous problem is the integral of this density over space. It is read off the
density's own API — the partial derivative with respect to `v` and the value — so it costs no new
formula per problem, and it is the right notion for a density that couples the components of a
vector field as well, where `u`, `v` and `w` are the vectors of the `D` components at one point
and the product is their inner product.
"""
function energy_density(density, u, v, w, params = density_params(density))
    return dot(v, derivatives(density, u, v, w, params).v) - density(u, v, w, params)
end

function energy_density(density::LagrangianDensity, u, v, w,
        params = density_params(density))
    return dot(v, derivative_v(density, u, v, w, params)) - density(u, v, w, params)
end

"""
    space_quadrature_weights(ansatz)

The weights of the ansatz's space quadrature: the measure the trace `(u, v, w)` of a step is stored
on, and the one that integrates the energy density over `x`.
"""
function space_quadrature_weights(ansatz::Union{TensorBSplineAnsatz, CoMovingSplineAnsatz})
    return quadrature_weights(quadratures(quadrature(ansatz))[2])
end

"""
    space_quadrature_weights(ansatz)

The weights of a [`FixedBoundaryNetwork`](@ref)'s space rule, the composite Gauss rule of its basis,
which is the rule its slab stores the trace on.
"""
space_quadrature_weights(ansatz::FixedBoundaryNetwork) = ansatz.weights

space_quadrature_nodes(ansatz::FixedBoundaryNetwork) = ansatz.nodes

"""
    energy_error(problem, method, traces)
    energy_error(problem, ansatz, traces)

The relative deviation of a run's conserved energy from its value at the first stored step: one
value per stored step, the first of which is zero.

`traces` is the second value [`integrate`](@ref) returns. The energy of a step is
[`energy_density`](@ref) integrated over the space quadrature at the nodes the trace is stored on,
which is why the rule is reached through the ansatz rather than through the problem: a
[`LagrangianPDEProblem`](@ref) holds the space interval and not the rule on it. The deviation is
relative to the first step and not to the initial time, because the trace of a step exists only at
the top of the slab it solved, and no trace of `t₀` is stored.

A run whose first energy is round-off — an all-zero trace, or a transport run whose adjoint field is
zero — has no relative scale, and its deviation is the absolute one. A first energy counts as
round-off where its magnitude is at most `64 eps(T) S`. `S = Σ_r |w_r| Σ_{f, d} |∂E/∂f_d|(r) max |f|`
is the round-off scale of the first trace, with the weights `w_r` of the energy sum, the energy
density `E`, the fields `f` in `u, v, w` with their components `d`, and the maximum of `|f|` over all
nodes and components. The series of a [`BoxScheme`](@ref), a [`MethodOfLines`](@ref), a
[`TangentBubbleMethod`](@ref) and a [`LeafMethod`](@ref) run is absolute only where the first energy
is exactly zero.

A run that stored no trace raises an `ArgumentError`: the energy of a step is a function of its
trace, and no other value of the run carries the velocity and the slope at the quadrature nodes. A
trace whose `u`, `v` and `w` hold different numbers of entries, or whose length is not a whole
number of the problem's components, raises one as well rather than being read at the nodes it
happens to hold.
"""
function energy_error(problem::LagrangianPDEProblem, method::SpaceTimeGalerkin, traces)
    return energy_error(problem, ansatz(method), traces)
end

function energy_error(problem::LagrangianPDEProblem,
        ansatz::Union{TensorBSplineAnsatz, CoMovingSplineAnsatz, CellAnsatz},
        traces)
    return quadrature_energy_error(problem, space_quadrature_weights(ansatz), traces,
        space_quadrature_nodes(ansatz))
end

"""
    energy_error(problem, ansatz::FixedBoundaryNetwork, traces)

The relative energy deviation of a fixed-boundary run: at the top of each slab,
`Σ_r w_r E(u, u_t, u_x)` on the space rule of the network's basis, with `E = v ∂L/∂v − L` the
[`energy_density`](@ref) of the problem's own density, relative to the first stored step, or absolute
where the first energy is at most `64 eps(T) S`, with the round-off scale `S` of
[`energy_error`](@ref) of a slab method. It reads the trace, whose `u_t` is the field's own
derivative in time at the top of the slab; that velocity differs from the
discrete Legendre velocity of the momentum the step hands on by the time discretisation — for a
density with diagonal quadratic kinetic term and `c_kin,d ≠ 0`,
`Σ_j (p_{n+1,j,d} / c_kin,d) Φ_j + (I − Φ Φᵀ W) ∂_t ℓ_d` in component `d` — so this energy drifts
by more than the discrete energy of `(q, p)`.
"""
function energy_error(problem::LagrangianPDEProblem, ansatz::FixedBoundaryNetwork, traces)
    return quadrature_energy_error(problem, ansatz.weights, traces, ansatz.nodes)
end

"""
    energy_error(problem::LowVlasovProblem, ansatz::RationalChebyshevKvHAnsatz, result)

The relative deviation of the total energy `result.total_energy` of an `integrate` run of a
[`RationalChebyshevKvHAnsatz`](@ref) from its first entry, one entry per stored step. The kinetic
energy of that total is windowed as the field is, so it is the energy that the windowed coupling
exchanges with the field.
"""
function energy_error(::LowVlasovProblem, ::RationalChebyshevKvHAnsatz, result)
    return relative_deviation(result.total_energy)
end

# The energy deviation of a run whose traces are stored at the nodes of a space rule with these
# weights, one weight per node.
function quadrature_energy_error(problem::LagrangianPDEProblem{T}, weights::AbstractVector,
        traces, nodes = nothing) where {T}
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no energy; `integrate` returns " *
                            "an empty `traces` for a run that took no step"))
    energies = Vector{T}(undef, length(traces))
    # `Val(problem.D)` is built once for the run and carried into the quadrature behind one function
    # barrier, so the `D` values of a node are a tuple whose length is a compile-time constant. The
    # barrier is given the density and the parameters rather than the problem: a call whose `Val` is
    # built from a runtime `Int` is dynamic, and boxing the problem in it costs more than it saves.
    return step_energy_deviation!(
        energies, problem.density, problem.params, weights, traces, Val(problem.D), nodes)
end

# Fill in the energies of the traces, and return their deviation from the first one at the round-off
# scale of the first trace.
function step_energy_deviation!(energies::AbstractVector, density, params,
        weights::AbstractVector, traces, ::Val{D}, nodes) where {D}
    step_energies!(energies, density, params, weights, traces, Val(D), nodes)
    threshold = energy_roundoff_scale(
        density, params, weights, first(traces), Val(D), nodes,
        64 * eps(eltype(energies)))
    return _relative_deviation(energies, threshold)
end

# The deviation of an energy series from its first entry: relative where that entry is a scale, and
# absolute where it lies within `64 eps` of the round-off scale `scale` of the terms it is summed
# from. At the default scale of zero that is the entry zero alone. A first entry or a scale that is
# `NaN` fails the comparison, and the deviation is then relative.
function relative_deviation(energies, scale = zero(eltype(energies)))
    return _relative_deviation(energies, 64 * eps(eltype(energies)) * scale)
end

function _relative_deviation(energies, threshold)
    reference = first(energies)
    return abs(reference) ≤ threshold ?
           abs.(energies .- reference) :
           abs.((energies .- reference) ./ reference)
end

# The round-off scale of the energy of one trace, `factor * Σ_r |w_r| Σ_{f, d} |∂E/∂f_d|(r) · max |f|`:
# the change of the energy sum under a perturbation of each field `f` in `u, v, w` by its own largest
# value, over all nodes and components, scaled by `factor` (with `0 < factor ≤ 1`) before summing so
# that neither a per-node sum nor the total overflows when `factor * S` is finite. Round-off of a
# field is relative to that value and not to the entry it lands on, so a component that is zero up
# to round-off counts with the size of the field. The trace is one that `step_energy` has read, so
# its shape is checked.
function energy_roundoff_scale(density, params, weights::AbstractVector, trace,
        ::Val{D}, nodes = nothing, factor = one(eltype(trace.u))) where {D}
    nq = length(weights)
    largest = (maximum(abs, trace.u), maximum(abs, trace.v), maximum(abs, trace.w))
    scale = zero(promote_type(eltype(trace.u), eltype(weights), typeof(factor)))
    for j in 1:nq
        pr = nodes === nothing ? params : point_parameters(params, nodes[j])
        scale += node_energy_sensitivity(
            density, trace, j, nq, Val(D), pr, largest, abs(weights[j]), factor)
    end
    return scale
end

# The sum `factor * weight * Σ_{f, d} |∂E/∂f_d| · max |f|` at node `j`, with the split between a
# density of one component at a time and a coupled one that `node_energy_density` makes.
@inline function node_energy_sensitivity(density::LagrangianDensity, trace, j::Integer,
        nq::Integer, ::Val{D}, params, largest, weight, factor) where {D}
    sensitivity = zero(promote_type(eltype(trace.u), typeof(weight), typeof(factor)))
    for d in 1:D
        i = (d - 1) * nq + j
        sensitivity += energy_sensitivity(
            density, trace.u[i], trace.v[i], trace.w[i], params, largest, weight, factor)
    end
    return sensitivity
end

@inline function node_energy_sensitivity(density, trace, j::Integer, nq::Integer, ::Val{D},
        params, largest, weight, factor) where {D}
    return energy_sensitivity(density,
        node_values(trace.u, j, nq, Val(D)),
        node_values(trace.v, j, nq, Val(D)),
        node_values(trace.w, j, nq, Val(D)), params, largest, weight, factor)
end

# The ForwardDiff tag of the gradient of the energy density. It is ordered before every ForwardDiff
# `Tag`, so that a density whose own derivatives are ForwardDiff's nests its duals inside these.
struct EnergyScaleTag end

≺(::Type{EnergyScaleTag}, ::Type{<:Tag}) = true
≺(::Type{<:Tag}, ::Type{EnergyScaleTag}) = false

# `factor * weight * Σ_{f, d} |∂E/∂f_d| · max |f|` of the energy density at one point, whose fields
# are scalars or `D`-tuples: one forward pass with all `3D` entries seeded at once, so that the
# density is evaluated at the fields themselves and `u`, `v` and `w` have one element type inside it.
@inline function energy_sensitivity(density, u, v, w, params, largest, weight, factor)
    D = Val(length(u))
    energy = energy_density(density, seeded_field(u, 0, D), seeded_field(v, 1, D),
        seeded_field(w, 2, D), params)
    return weighted_partials(energy, largest, D, weight, factor)
end

# The values of field `f` (0, 1, 2 for `u, v, w`) with the unit partials `f D + 1, …, f D + D`.
@inline function seeded_field(values::NTuple{D, Any}, f::Integer, ::Val{D}) where {D}
    return ntuple(d -> seeded_value(values[d], f * D + d, Val(3 * D)), Val(D))
end
@inline seeded_field(x::Real, f::Integer, ::Val{1}) = seeded_value(x, f + 1, Val(3))

@inline function seeded_value(x::Real, k::Integer, ::Val{N}) where {N}
    return Dual{EnergyScaleTag}(x, ntuple(i -> oftype(x, i == k), Val(N)))
end

@inline function weighted_partials(energy, largest, ::Val{D}, weight, factor) where {D}
    ∂E = dual_partials(EnergyScaleTag, energy)
    isempty(∂E) &&
        return zero(promote_type(eltype(∂E), eltype(largest), typeof(weight), typeof(factor)))
    return sum(ntuple(
        i -> scaled_product(factor, weight, abs(∂E[i]), largest[(i - 1) ÷ D + 1]),
        Val(3 * D)))
end

# Product `w * p * m` of non-negative scalars without avoidable intermediate overflow or underflow:
# combine `w` first with the larger of `(p, m)` when `w ≤ 1` and with the smaller when `w > 1`.
@inline function scaled_product(w, p, m)
    return (w ≤ one(w)) === (p ≥ m) ? (w * p) * m : p * (w * m)
end

# Product `factor * w * p * m` with `0 < factor ≤ 1`: apply `factor` to the largest factor first so
# that shrinking does not underflow a small factor while preventing overflow of the remaining three.
@inline function scaled_product(factor, w, p, m)
    if w ≥ p && w ≥ m
        return scaled_product(factor * w, p, m)
    elseif p ≥ m
        return scaled_product(w, factor * p, m)
    else
        return scaled_product(w, p, factor * m)
    end
end

"""
    energy_error(problem, method::BoxScheme, traces)

The relative deviation of a box scheme run's energy from its value at the first stored step, one
value per stored step and the first of which is zero.

The deviation is the ansatz method's rule, and the quadrature is the method's own: a box scheme's
trace is stored at the nodes of the output grid, and its energy is [`box_energies`](@ref)' series —
the density's Hamiltonian at the mean of each box's two nodes, summed over the boxes with the boxes'
widths as weights, which is the midpoint rule [`box_quadrature_weights`](@ref) gives. The first
step holds the problem's initial data, and its energy differs from the closed form's by the error of
that rule alone, which is second order in the space step.
"""
function energy_error(problem::LagrangianPDEProblem, method::BoxScheme, traces)
    return relative_deviation(box_energies(problem, traces))
end

"""
    energy_error(problem, method::MethodOfLines, traces)

The relative deviation of a method of lines run's energy from its value at the first stored step,
one value per stored step, the first of which is zero.

The energy of a step is `Σ_r w_r H(u_r, v_r, w_r) + E_A`, with `H = v ∂L/∂v − L` the density's
[`energy_density`](@ref) at the parameters of each node, on the nodes and weights of the ansatz's
rule, and `E_A` the energy of the anchor that the trace carries: the trace of a step is its midpoint
state, so the first entry is the energy of the midpoint of the first step and not that of `t₀`. A
forcing of the problem does work on the field, and the deviation is then a diagnostic only.
"""
function energy_error(problem::LagrangianPDEProblem{T}, method::MethodOfLines,
        traces) where {T}
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no energy; `integrate` returns " *
                            "an empty `traces` for a run that took no step"))
    nodes, weights = nested_quadrature(method.ansatz, problem)
    energies = Vector{T}(undef, length(traces))
    step_energies!(
        energies, problem.density, problem.params, weights, traces, Val(problem.D), nodes)
    for (n, trace) in enumerate(traces)
        energies[n] += trace.anchor
    end
    return relative_deviation(energies)
end

"""
    energy_error(problem, method::TangentBubbleMethod, traces)

The relative deviation of a [`TangentBubbleMethod`](@ref) run's energy from its value at the first
stored step, one value per stored step, the first of which is zero: `Σ_r w_r H(u_r, v_r, w_r) + E_A`
on the rule of the ansatz, as for the [`MethodOfLines`](@ref) of the same arguments, with the
state `(u, v, w)` of the trace at the middle of the slab, `τ = ½`, and the anchor's energy `E_A`
there.
"""
function energy_error(problem::LagrangianPDEProblem, method::TangentBubbleMethod, traces)
    return energy_error(problem, method.lines, traces)
end

"""
    energy_error(problem::SeparableLagrangianPDEProblem, ansatz::VariationalFTTAnsatz, result)

The deviation of the energies of a [`VariationalFTTAnsatz`](@ref) run, the `energy` of the result
of `integrate`, from the energy `E(q₀, q̇₀)` at the start, relative to it, one value per entry of
`result.energy`, the first of which is zero. The energy is that of the Lagrangian of the ansatz,
its inertia included. A start whose energy vanishes has no relative scale, and the deviation is the
absolute one.
"""
function energy_error(::SeparableLagrangianPDEProblem, ::VariationalFTTAnsatz, result)
    return relative_deviation(result.energy)
end

"""
    energy_error(problem::SeparableLagrangianPDEProblem, ansatz::ZoomComposedAnsatz, result)

The deviation of the energies of a [`ZoomComposedAnsatz`](@ref) run, the `energy` of the result of
`integrate`, from the energy `E(q₀, q̇₀)` at the start, relative to it, one value per entry of
`result.energy`, the first of which is zero. The energy is that of the pullback Lagrangian of the
ansatz, the inertia of its warp entries included. A start whose energy vanishes has no relative
scale, and the deviation is the absolute one.
"""
function energy_error(::SeparableLagrangianPDEProblem, ::ZoomComposedAnsatz, result)
    return relative_deviation(result.energy)
end

"""
    energy_error(problem::ScalarLawProblem, method::LeafMethod, traces)

The magnitude of the deviation of the energy `H(θ)` of a [`LeafMethod`](@ref) run from its value in
the first trace, relative to that value, or absolute where it is zero: one value per trace. The
first trace is the state after the first step and not the initial data. A run that stored no trace
raises an `ArgumentError`.
"""
function energy_error(::ScalarLawProblem, ::LeafMethod, traces)
    isempty(traces) && throw(ArgumentError("the run stored no trace, so it has no energy"))
    return relative_deviation([trace.energy for trace in traces])
end

"""
    momentum_error(problem::ScalarLawProblem, method::LeafMethod, traces)

The deviation of the momentum `J(θ)`, half the integral of `u²`, of a [`LeafMethod`](@ref) run from
its value in the first trace, as [`energy_error`](@ref) of the same arguments gives that of the
energy. The equation conserves `J` where `h` does not depend on `x`.
"""
function momentum_error(::ScalarLawProblem, ::LeafMethod, traces)
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no momentum"))
    return relative_deviation([trace.momentum for trace in traces])
end

"""
    solution_error(problem, result) -> Union{Vector, Nothing}

The error of every stored step of a run against the problem's exact solution, as the largest
absolute deviation over the components and the nodes of the output grid, and `nothing` where the
problem has none.

`result` is what [`integrate`](@ref) returns, or a record of a run that holds its `solution` and its
`traces`: the field is read from the solution because that is where every method writes it, on the
output grid the problem fixes, and the steps counted are the ones the run stored. A run that stopped
early ends at its last stored step, and the steps of the grid that it never computed are not read.

This is the error against the continuum and not against another run of the code under test: the
closed form is the problem's own. A problem without one is measured against a finer run of the same
method instead, which the matrix's runner does.
"""
function solution_error(problem::LagrangianPDEProblem{T}, result) where {T}
    problem.solutions === nothing && return nothing
    solution = result.solution
    nodes = collect(xgrid(problem))
    steps = min(ntime(solution), length(result.traces))
    errors = Vector{T}(undef, steps)
    for n in 1:steps
        closed = problem.solutions.u(solution.t[n], nodes, problem.params)
        state = solution.u[n]
        worst = zero(T)
        for i in eachindex(state)
            worst = max(worst, abs(state[i] - closed[i]))
        end
        errors[n] = worst
    end
    return errors
end

"""
    noether_charge(problem, method, traces) -> Union{Vector, Nothing}

The rotation charge of every stored step, `J = ∫ (u₁ v₂ − u₂ v₁) dx` integrated by the method's own
rule — at the nodes the trace of a slab method is stored on, at the nodes of the ansatz's rule for a
[`MethodOfLines`](@ref), whose trace is the midpoint state of a step, and for a
[`TangentBubbleMethod`](@ref), whose trace is the slab's state at `τ = ½`, and at the mean of each
box's two nodes for the box scheme — and `nothing` for a density without the symmetry.

The charge is conserved by a density that a rotation of the field's two components leaves
invariant, and the package's `VectorWave` is the problem with it: its density is the sum of the two
components' `½v² − ½c²w²`, a function of the lengths of `u`, `v` and `w` alone. Whether the symmetry
holds is decided on the density's values, never on the component count: `LinearTransport`'s doubled
field has two components and is not invariant, because its density reads one component against the
other's velocity and slope.

The trace of a step exists only at the top of the slab it solved, so the first entry is the charge
of the first stored step and not of the initial time.
"""
function noether_charge(problem::LagrangianPDEProblem{T}, method::SpaceTimeMethod,
        traces) where {T}
    has_rotation_symmetry(problem) || return nothing
    weights = trace_quadrature_weights(problem, method)
    nq = trace_nodes_per_component(method, weights)
    charges = Vector{T}(undef, length(traces))
    for (n, trace) in enumerate(traces)
        trace === nothing &&
            throw(ArgumentError("the run stored no trace at step $n; the charge of a step needs " *
                                "the trace `(u, v, w)` at the nodes of the space quadrature"))
        length(trace.u) == 2nq ||
            throw(ArgumentError("the trace of step $n holds $(length(trace.u)) entries of `u`, " *
                                "and the charge of two components needs $(2nq)"))
        charges[n] = T(trace_charge(method, weights, trace, nq))
    end
    return charges
end

# The number of nodes of one component of a trace, which the method's quadrature is read on: one
# node per weight for a slab method, and the ends of the boxes for the box scheme.
trace_nodes_per_component(::SpaceTimeMethod, weights) = length(weights)

trace_nodes_per_component(::BoxScheme, weights) = length(weights) + 1

# The rotation charge of one stored trace, `u₁ v₂ − u₂ v₁` integrated by the method's own rule: a
# slab method reads the trace at its nodes, one weight each.
function trace_charge(::SpaceTimeMethod, weights::AbstractVector, trace, nq::Integer)
    charge = zero(eltype(trace.u))
    for j in 1:nq
        charge += weights[j] * (trace.u[j] * trace.v[nq + j] - trace.u[nq + j] * trace.v[j])
    end
    return charge
end

# The box scheme's charge takes the rule its energy takes: one weight per box, and the rotation
# density at the mean of the box's two nodes.
function trace_charge(::BoxScheme, weights::AbstractVector, trace, nq::Integer)
    charge = zero(eltype(trace.u))
    for j in 1:(nq - 1)
        charge += weights[j] * (box_mean(trace.u[j], trace.u[j + 1]) *
                   box_mean(trace.v[nq + j], trace.v[nq + j + 1]) -
                   box_mean(trace.u[nq + j], trace.u[nq + j + 1]) *
                   box_mean(trace.v[j], trace.v[j + 1]))
    end
    return charge
end

# The weights of the rule a method's charge is integrated by: the ansatz's space quadrature for a
# slab method, for a method of lines and for a tangent bubble method, one weight per node of the
# trace, and the box scheme's midpoint rule, one weight per box.
function trace_quadrature_weights(problem::LagrangianPDEProblem, method::SpaceTimeGalerkin)
    return space_quadrature_weights(ansatz(method))
end

function trace_quadrature_weights(problem::LagrangianPDEProblem, ::BoxScheme)
    box_quadrature_weights(problem)
end

function trace_quadrature_weights(problem::LagrangianPDEProblem, method::MethodOfLines)
    return last(nested_quadrature(ansatz(method), problem))
end

function trace_quadrature_weights(problem::LagrangianPDEProblem, method::TangentBubbleMethod)
    return trace_quadrature_weights(problem, method.lines)
end

"""
    has_rotation_symmetry(problem) -> Bool

Whether the density of a two-component problem is invariant under a rotation of the field's
components, which is the symmetry [`noether_charge`](@ref) is conserved by.

The test is on the density's values: the density at a probe point and at the same point with `u`,
`v` and `w` rotated by `π/4` must agree. A density of one component at a time is summed over the two
components, as the energy quadrature applies it.
"""
function has_rotation_symmetry(problem::LagrangianPDEProblem{T}) where {T}
    components(problem) == 2 || return false
    density = problem.density
    params = problem.params
    u = (T(7) / 10, T(3) / 10)
    v = (T(1) / 2, T(-9) / 10)
    w = (T(-2) / 5, T(3) / 5)
    angle = T(π) / 4
    cosine = cos(angle)
    sine = sin(angle)
    rotate(x) = (cosine * x[1] - sine * x[2], sine * x[1] + cosine * x[2])
    value = point_density(density, u, v, w, params)
    turned = point_density(density, rotate(u), rotate(v), rotate(w), params)
    return abs(turned - value) ≤ 64 * eps(T) * max(one(T), abs(value))
end

# The density of one point of a two-component field: each component's density for a density of one
# component at a time, and the coupled value for a density that takes both components at once.
function point_density(density::LagrangianDensity, u, v, w, params)
    return density(u[1], v[1], w[1], params) + density(u[2], v[2], w[2], params)
end

point_density(density, u, v, w, params) = density(u, v, w, params)

"""
    benchmark_panels(runs) -> (; cost, time)

The data of the matrix's two comparison panels, from the archives of the runs: one series per
method, of the archived cost and of the archived wall time against the archived error.

A series is a named tuple `(label, x, y)`: `label` the method's name, `x` the value the panel's own
axis carries and `y` the error of the run's last stored step. The cost panel pairs the error with
the number of scalar unknowns one of the run's solves handled, and the time panel pairs it with the
run's measured wall time. The two are never exchanged, which is the whole point of drawing both.

A run whose error is not finite has no point on a logarithmic axis, and it is left out of both
series rather than drawn as a gap: the tables carry it, with the status that says why it has no
error. A run with no stored step is left out with it, and neither makes the panel refuse to be
drawn.
"""
function benchmark_panels(runs)
    ordered = sort(collect(runs); by = run -> string(get(run, "stem", "")))
    cost = NamedTuple{(:label, :x, :y), Tuple{String, Float64, Float64}}[]
    time = copy(cost)
    for run in ordered
        errors = get(run, "error", Float64[])
        isempty(errors) && continue
        value = last(errors)
        isfinite(value) || continue
        rounds = get(run, "cost", Float64[])
        isempty(rounds) && continue
        seconds = get(run, "wall_time", NaN)
        label = string(get(run, "method", ""))
        push!(cost, (label = label, x = Float64(last(rounds)), y = Float64(value)))
        isfinite(seconds) &&
            push!(time, (label = label, x = Float64(seconds), y = Float64(value)))
    end
    return (; cost = group_series(cost), time = group_series(time))
end

# One series per method, in the order the methods first appear in the sorted archives.
function group_series(points)
    labels = String[]
    for point in points
        point.label in labels || push!(labels, point.label)
    end
    return [(label = label,
                x = [point.x for point in points if point.label == label],
                y = [point.y for point in points if point.label == label])
            for label in labels]
end

# The energy of every trace of a run, one `step_energy` each.
function step_energies!(energies::AbstractVector, density, params, weights::AbstractVector,
        traces, ::Val{D}, nodes = nothing) where {D}
    for (n, trace) in enumerate(traces)
        energies[n] = step_energy(density, params, weights, trace, n, Val(D), nodes)
    end
    return energies
end

# The energy of one trace, as the quadrature sum of the energy density at its nodes, one weight per
# node.
function step_energy(density, params, weights::AbstractVector, trace, n::Integer,
        ::Val{D}, nodes = nothing) where {D}
    nq = trace_node_count(trace, n, Val(D))
    length(weights) == nq ||
        throw(ArgumentError("the trace holds $(nq) nodes per component and the quadrature " *
                            "$(length(weights))"))
    energy = zero(eltype(trace.u))
    for j in 1:nq
        pr = nodes === nothing ? params : point_parameters(params, nodes[j])
        energy += weights[j] * node_energy_density(density, trace, j, nq, Val(D), pr)
    end
    return energy
end

# The number of nodes per component of one stored trace. A trace with `D` components is
# component-major, one block of `nq` entries per component, and the same number of entries in `u`,
# `v` and `w`: a trace of another shape is refused before it is read, because a floored node count
# would drop the surplus entries in silence.
function trace_node_count(trace, n::Integer, ::Val{D}) where {D}
    trace === nothing &&
        throw(ArgumentError("the run stored no trace at step $n; the energy of a step needs " *
                            "the trace `(u, v, w)` at the nodes of the space quadrature"))
    entries = length(trace.u)
    entries == length(trace.v) == length(trace.w) ||
        throw(ArgumentError("the trace of step $n holds $(entries), $(length(trace.v)) and " *
                            "$(length(trace.w)) entries of `u`, `v` and `w`; a trace holds the " *
                            "same number of each"))
    nq, remainder = divrem(entries, D)
    iszero(remainder) ||
        throw(ArgumentError("the trace of step $n holds $(entries) entries, which is not a " *
                            "whole number of the problem's $(D) components"))
    return nq
end

# A density of one component at a time is applied to each component of the node, which is the split
# the slab's own residual makes between a `LagrangianDensity` and a density that couples the
# components of the field.
@inline function node_energy_density(density::LagrangianDensity, trace, j::Integer,
        nq::Integer, ::Val{D}, params) where {D}
    energy = zero(eltype(trace.u))
    for d in 1:D
        i = (d - 1) * nq + j
        energy += energy_density(density, trace.u[i], trace.v[i], trace.w[i], params)
    end
    return energy
end

# A density that takes the `D` components of one point at once gets them as a tuple, and its own
# derivative with respect to `v` is the tuple that closes the inner product.
@inline function node_energy_density(density, trace, j::Integer, nq::Integer, ::Val{D},
        params) where {D}
    return energy_density(density,
        node_values(trace.u, j, nq, Val(D)),
        node_values(trace.v, j, nq, Val(D)),
        node_values(trace.w, j, nq, Val(D)), params)
end

# One component's value at node `j`: the entry itself for a scalar field, and the `D` components of
# that node for a vector one, as a tuple rather than a heap `Vector` — the density reads the `D`
# values of one point and holds none of them, so a container per node is an allocation the
# quadrature does not need. `D` arrives as a `Val` so that the tuple's length is the same constant
# the caller was compiled for.
@inline function node_values(values::AbstractVector, j::Integer, nq::Integer,
        ::Val{D}) where {D}
    D === 1 && return values[j]
    return ntuple(d -> values[(d - 1) * nq + j], Val(D))
end

"""
    box_energies(problem, traces) -> Vector

The energy of every stored step of a box scheme run: the density's Hamiltonian read at the mean of
each box's two nodes and summed over the boxes with the boxes' widths as weights,
`Σ Δx · H(½(zⱼ + zⱼ₊₁))`, which is the midpoint rule.

This is the series [`energy_error`](@ref)'s box method reports the deviation of. At the initial
level the trace is the problem's own initial data, and the sum there is still a discretisation of
the Hamiltonian at `t₀`: the density is read at the mean of two nodes and not at a point of the
field, so the sum differs from the closed form by a term of second order in the space step.
"""
function box_energies(problem::LagrangianPDEProblem{T}, traces) where {T}
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no energy; `integrate` returns " *
                            "an empty `traces` for a run that took no step"))
    energies = Vector{T}(undef, length(traces))
    box_step_energies!(energies, problem.density, problem.params,
        box_quadrature_weights(problem), traces, Val(problem.D), xgrid(problem))
    return energies
end

# The energy of every trace of a run under the midpoint rule over the boxes of the output grid.
function box_step_energies!(
        energies::AbstractVector, density, params, weights::AbstractVector,
        traces, ::Val{D}, grid = nothing) where {D}
    for (n, trace) in enumerate(traces)
        energies[n] = box_step_energy(density, params, weights, trace, n, Val(D), grid)
    end
    return energies
end

# The energy of one trace under the midpoint rule: one weight per box, and the density at the mean of
# the box's two nodes, which is a state the nodes themselves do not hold on a density that is not
# linear in `(u, v, w)`.
function box_step_energy(density, params, weights::AbstractVector, trace, n::Integer,
        ::Val{D}, grid = nothing) where {D}
    nq = trace_node_count(trace, n, Val(D))
    length(weights) == nq - 1 ||
        throw(ArgumentError("the trace holds $(nq) nodes per component and the box quadrature " *
                            "$(length(weights)) boxes"))
    energy = zero(eltype(trace.u))
    for j in 1:(nq - 1)
        pr = grid === nothing ? params :
             point_parameters(params, box_mean(grid[j], grid[j + 1]))
        energy += weights[j] * box_energy_density(density, trace, j, nq, Val(D), pr)
    end
    return energy
end

# A density of one component at a time is applied to each component of the box's mean state, as the
# node rule applies it to each component of a node.
@inline function box_energy_density(density::LagrangianDensity, trace, j::Integer,
        nq::Integer, ::Val{D}, params) where {D}
    energy = zero(eltype(trace.u))
    for d in 1:D
        i = (d - 1) * nq + j
        energy += energy_density(density,
            box_mean(trace.u[i], trace.u[i + 1]), box_mean(trace.v[i], trace.v[i + 1]),
            box_mean(trace.w[i], trace.w[i + 1]), params)
    end
    return energy
end

# A density that takes the `D` components of one point at once gets them as a tuple, as the node rule
# hands them to it.
@inline function box_energy_density(density, trace, j::Integer, nq::Integer, ::Val{D},
        params) where {D}
    return energy_density(density,
        box_node_values(trace.u, j, nq, Val(D)),
        box_node_values(trace.v, j, nq, Val(D)),
        box_node_values(trace.w, j, nq, Val(D)), params)
end

# One component's value at the mean of the two nodes of box `j`: the mean itself for a scalar field,
# and the `D` means as a tuple for a vector one, for the reason `node_values` gives.
@inline function box_node_values(values::AbstractVector, j::Integer, nq::Integer,
        ::Val{D}) where {D}
    D === 1 && return box_mean(values[j], values[j + 1])
    return ntuple(d -> box_mean(values[(d - 1) * nq + j], values[(d - 1) * nq + j + 1]), Val(D))
end

# The mean of two node values: the midpoint rule's point, which is no node of the grid.
@inline box_mean(a, b) = (a + b) / 2

"""
    solution_data(problem, result) -> (t, x, u)

The solution of a run as the plain values a figure is drawn from: the step times including the
problem's initial time, the output grid, and one matrix per component of the field, of size
`length(t) × length(x)`. A run that `integrate` stopped early ends at its last stored trace.

`result` is what [`integrate`](@ref) returns. A figure needs vectors and not a solution object: a
solution is tied to the version of `GeometricSolutions` that built it, so an archived run could not
be drawn without pinning that version, while these three values survive a round trip through a file.
"""
function solution_data(problem::LagrangianPDEProblem{T}, result) where {T}
    solution = result.solution
    D = problem.D
    x = collect(xgrid(problem))
    nx = length(x)
    steps = min(ntime(solution), length(result.traces))
    t = T[solution.t[n] for n in 0:steps]
    # A step's state is component-major: the `nx` entries of component `d` follow those of `d - 1`.
    u = [Matrix{T}(undef, steps + 1, nx) for _ in 1:D]
    for n in 0:steps
        state = solution.u[n]
        Base.require_one_based_indexing(state)
        length(state) >= D * nx || throw(DimensionMismatch(
            "solution_data: state at step $n has length $(length(state)), expected at least $(D * nx)"))
        row = n + 1
        for d in 1:D
            ud = u[d]
            off = (d - 1) * nx
            @inbounds for j in 1:nx
                ud[row, j] = state[off + j]
            end
        end
    end
    return t, x, u
end

"""
    multisymplectic_residual(problem, method::BoxScheme, state0, state1, δz1_0, δz2_0) -> Vector
    multisymplectic_residual(problem, method::BoxScheme, state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) -> Vector
    multisymplectic_residual(problem, method::BoxScheme, traces, δz1_0, δz2_0) -> Matrix

The local discrete multisymplectic 2-form conservation-law residual per space-time box of a
[`BoxScheme`](@ref) step:

```math
r_{n+1/2, j+1/2} = \\frac{\\omega_{n+1, j+1/2} - \\omega_{n, j+1/2}}{\\Delta t}
                 + \\frac{\\kappa_{n+1/2, j+1} - \\kappa_{n+1/2, j}}{\\Delta x},
```

where `ω = λ ∑_d (δu_d^{(1)} δv_d^{(2)} - δv_d^{(1)} δu_d^{(2)})` and
`κ = -λ c² ∑_d (δu_d^{(1)} δw_d^{(2)} - δw_d^{(1)} δu_d^{(2)})` are evaluated at the box edge
midpoints for two tangent solutions `δz1`, `δz2` of the linearised Preissmann box scheme.

In the 6-argument form, `δz1_0` and `δz2_0` are bottom-level tangent states `(u, v, w)` propagated
through the linearised box step from `state0` to `state1` (with space-dependent densities evaluated
at each box midpoint via [`point_parameters`](@ref)). The propagation holds the boundary
perturbations of the new level at zero: `δu` at both end nodes and `δv` at the first node. A
problem whose side data carry no `v` takes the first node's `v` from the old level, so its step has
`δv₁¹ = δv₁⁰`, which the propagation does not follow. In the 8-argument form, both bottom and top
tangent states are supplied explicitly, allowing verification of arbitrary or perturbed tangent
pairs; `state0` and `state1` are validated and not read. In the 5-argument form over a `BoxScheme`
run's `traces`, both initial tangent states are propagated across every consecutive pair of stored
traces, returning an `(nx - 1) × (length(traces) - 1)` matrix.

The linearised step conserves the 2-form at every base point, so the 6-argument and the `traces`
forms return a residual at round-off for any `state0` and `state1`: they check the linearisation of
the box scheme, not that `state1` solves the step.

Throws `ArgumentError` if the problem's density is outside the box scheme's class, if any input
carries a mismatched element type or non-finite values, or if fewer than two traces are given;
throws `DimensionMismatch` if any state vector has the wrong length.
"""
function multisymplectic_residual(problem::LagrangianPDEProblem{T}, ::BoxScheme,
        state0, state1, δz1_0, δz2_0) where {T}
    λ, c² = check_box_density(problem)
    bg = box_grid(problem)
    ntotal = bg.D * bg.nx
    _check_box_state(state0, "state0", T, ntotal)
    _check_box_state(state1, "state1", T, ntotal)
    _check_box_state(δz1_0, "δz1_0", T, ntotal)
    _check_box_state(δz2_0, "δz2_0", T, ntotal)
    δz1_1, δz2_1 = box_tangent_steps(problem, λ, c², state0, state1, (δz1_0, δz2_0))
    return box_multisymplectic_form_residual(problem, λ, c², δz1_0, δz1_1, δz2_0, δz2_1)
end

function multisymplectic_residual(problem::LagrangianPDEProblem{T}, ::BoxScheme,
        state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    λ, c² = check_box_density(problem)
    bg = box_grid(problem)
    ntotal = bg.D * bg.nx
    _check_box_state(state0, "state0", T, ntotal)
    _check_box_state(state1, "state1", T, ntotal)
    _check_box_state(δz1_0, "δz1_0", T, ntotal)
    _check_box_state(δz1_1, "δz1_1", T, ntotal)
    _check_box_state(δz2_0, "δz2_0", T, ntotal)
    _check_box_state(δz2_1, "δz2_1", T, ntotal)
    return box_multisymplectic_form_residual(problem, λ, c², δz1_0, δz1_1, δz2_0, δz2_1)
end

function multisymplectic_residual(problem::LagrangianPDEProblem{T}, ::BoxScheme,
        traces::AbstractVector, δz1_0, δz2_0) where {T}
    length(traces) ≥ 2 ||
        throw(ArgumentError("multisymplectic_residual needs at least 2 traces, got $(length(traces))"))
    λ, c² = check_box_density(problem)
    bg = box_grid(problem)
    ntotal = bg.D * bg.nx
    _check_box_state(δz1_0, "δz1_0", T, ntotal)
    _check_box_state(δz2_0, "δz2_0", T, ntotal)
    nsteps = length(traces) - 1
    out = Matrix{T}(undef, bg.boxes, nsteps)
    δ1 = δz1_0
    δ2 = δz2_0
    _check_box_state(traces[1], "traces[1]", T, ntotal)
    for n in 1:nsteps
        s0 = traces[n]
        s1 = traces[n + 1]
        _check_box_state(s1, "traces[$(n + 1)]", T, ntotal)
        δ1_next, δ2_next = box_tangent_steps(problem, λ, c², s0, s1, (δ1, δ2))
        box_multisymplectic_form_residual!(
            view(out, :, n), problem, λ, c², δ1, δ1_next, δ2, δ2_next)
        δ1 = δ1_next
        δ2 = δ2_next
    end
    return out
end

"""
    multisymplectic_residual(problem, method, state0, state1, δz1_0, δz2_0) -> Vector
    multisymplectic_residual(problem, method, state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) -> Vector
    multisymplectic_residual(problem, method, traces, δz1_0, δz2_0) -> Matrix

The residual of the local multisymplectic conservation law of each cell of a slab, for a `method`
of a [`CellAnsatz`](@ref) with [`FaceMultipliers`](@ref):

```math
r_k = \\frac{\\omega_k^{top} - \\omega_k^{bottom}}{h} + \\frac{\\kappa_k - \\kappa_{k-1}}{\\Delta x}.
```

`ω` is the mean of `δ₁u δ₂p - δ₂u δ₁p` over the top or the bottom face of cell `k`, with the time
multiplier `p` of that face, and `κ_k` is the mean of `δ₁u δ₂σ - δ₂u δ₁σ` over the space face at the
right end of cell `k`, with its space multiplier `σ`. `δ₁` and `δ₂` are two tangents. Each face has
one value of its form, which the two cells of the face share, so the residuals of a slab, summed
over the cells, give the change of the total of `ω` divided by `h`.

A state is a trace of a run of `method`, and a tangent has the same entries: `coefficients`,
`time_multipliers` and `space_multipliers` are read, and any other entry is ignored. The difference
of the traces of two runs at one step is such a tangent.

The form over `traces` carries the two tangents from the first trace through the linearised slab of
every later one, and returns a matrix with a row per cell and a column per slab. The form with two
tangents does so for the one slab from `state0` to `state1`. The form with four tangents takes them
as given, at the bottom (`_0`) and at the top (`_1`) of one slab; it checks `state0` and `state1` and
does not use their values.

The linearised slab satisfies the law at every state, also at one that solves no step. So the forms
that carry the tangents check the structure of the linearised slab, and not that a step converged.
An error in `∂²V/∂u²` does not show in them either. The differences of converged runs satisfy the
law up to the tolerance of their solves and the size of the difference. The law is a property of the
structure of the scheme. It gives no bound on the error or on the growth of a run.

The residual is absolute: it has the unit of `λ u²/h²`, and is to be compared with the size of the
two forms. The forms are evaluated in `BigFloat`, so four given tangents of any size, in any units,
give a finite residual where the element type of the problem can hold it. Where the tangents are
carried, the slab is solved in that element type, and the round-off of the solve, about `eps λ/h²`
times the sizes of the two tangents at the top with their multipliers in the units `λ/h` and
`λ Δx/h²`, can leave the range and give `±Inf`, also where the exact residual is 0. The first trace
of a run is the top of its first slab, so the first slab of a run is not among the slabs of its
traces.

Throws an `ArgumentError` for a problem or a method that the integrator refuses, for fewer than two
traces, and for a state or tangent with a missing entry, an entry that is no matrix, an element type
other than the problem's or a value that is not finite, and a `DimensionMismatch` for an entry of
the wrong size. A singular linearised slab gives the `SingularException` of its factorisation.
"""
function multisymplectic_residual(problem::LagrangianPDEProblem,
        method::SpaceTimeGalerkin{<:CellAnsatz, FaceMultipliers},
        state0, state1, δz1_0, δz2_0)
    return vec(_cell_residual(
        problem, method, ("state0" => state0, "state1" => state1), δz1_0, δz2_0))
end

function multisymplectic_residual(problem::LagrangianPDEProblem{T},
        method::SpaceTimeGalerkin{<:CellAnsatz, FaceMultipliers},
        state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    check_method(problem, method)
    a = ansatz(method)
    d = coupling_data(coupling(method), a, problem, T)
    units = _cell_units(problem, a)
    _cell_state(d, state0, "state0")
    _cell_state(d, state1, "state1")
    δ1_0 = _cell_tangent(d, units, _cell_state(d, δz1_0, "δz1_0"))
    δ1_1 = _cell_tangent(d, units, _cell_state(d, δz1_1, "δz1_1"))
    δ2_0 = _cell_tangent(d, units, _cell_state(d, δz2_0, "δz2_0"))
    δ2_1 = _cell_tangent(d, units, _cell_state(d, δz2_1, "δz2_1"))
    return _cell_law!(zeros(T, ncells(a)), d, units, δ1_0, δ1_1, δ2_0, δ2_1)
end

function multisymplectic_residual(problem::LagrangianPDEProblem,
        method::SpaceTimeGalerkin{<:CellAnsatz, FaceMultipliers},
        traces::AbstractVector, δz1_0, δz2_0)
    Base.require_one_based_indexing(traces)
    length(traces) ≥ 2 || throw(ArgumentError(
        "multisymplectic_residual: needs at least 2 traces, got $(length(traces))"))
    return _cell_residual(problem, method,
        ["traces[$i]" => trace for (i, trace) in enumerate(traces)], δz1_0, δz2_0)
end

# The law of the slabs between the states, each given with its name, for two tangents at the first.
function _cell_residual(
        problem::LagrangianPDEProblem{T}, method, states, δz1_0, δz2_0) where {T}
    check_method(problem, method)
    a = ansatz(method)
    slab = ansatz_data(a, problem, T)
    d = coupling_data(coupling(method), a, problem, T)
    units = _cell_units(problem, a)
    xs = [_cell_state(d, state, label) for (label, state) in states]
    δ1 = _cell_tangent(d, units, _cell_state(d, δz1_0, "δz1_0"))
    δ2 = _cell_tangent(d, units, _cell_state(d, δz2_0, "δz2_0"))
    out = zeros(T, ncells(a), length(xs) - 1)
    for i in axes(out, 2)
        top1, top2 = _cell_tangent_step(problem, a, slab, d, xs[i + 1], δ1, δ2)
        _cell_law!(view(out, :, i), d, units, δ1, top1, δ2, top2)
        δ1, δ2 = top1, top2
    end
    return out
end

# The entries of a trace or of a tangent that the law reads, checked and in the layout of the
# solver's vector of a slab, with the multipliers in their own unit.
function _cell_state(d::FaceMultiplierData{T}, state, label) where {T}
    fail(text) = throw(ArgumentError("multisymplectic_residual: $label $text"))
    entries = (coefficients = d.coefficients, time_multipliers = d.time_multipliers,
        space_multipliers = d.space_multipliers)
    for (name, like) in pairs(entries)
        hasfield(typeof(state), name) || fail("must carry the entry $name")
        x = getfield(state, name)
        x isa AbstractMatrix ||
            fail("must carry a matrix $name, got a $(nameof(typeof(x)))")
        Base.require_one_based_indexing(x)
        eltype(x) === T || fail("has the element type $(eltype(x)) in $name, expected $T")
        size(x) == size(like) || throw(DimensionMismatch(
            "multisymplectic_residual: $label has the size $(size(x)) in $name, expected " *
            "$(size(like))"))
        all(isfinite, x) || fail("contains a value of $name that is not finite")
    end
    return T[vec(state.coefficients); vec(state.time_multipliers);
             vec(state.space_multipliers)]
end

# The units `λ/h` of the time and `λ Δx/h²` of the space multipliers in the solver's vector, and the
# unit `λ/h²` of the law. They are `BigFloat`s, as the tangents are, because a unit and the products
# of the tangents can leave the range of the element type where the residual is inside it.
function _cell_units(problem::LagrangianPDEProblem, a::CellAnsatz)
    λ, h = big(first(check_cell_density(problem, a))), big(timestep(problem))
    return (time = λ / h, space = λ * cell_width(a) / h^2, law = λ / h^2)
end

# The tangent `x`, with its multipliers in their own unit, in the units of the solver's vector.
function _cell_tangent(d::FaceMultiplierData, units, x)
    δ = big.(x)
    _, p, σ = _cell_blocks(d, δ)
    p ./= units.time
    σ ./= units.space
    return δ
end

# The coefficients, the time and the space multipliers in a vector of the solver's layout.
function _cell_blocks(d::FaceMultiplierData, x)
    (n, N), m, s = size(d.coefficients), d.coupling.m, d.coupling.s
    return reshape(view(x, 1:(n * N)), n, N),
    reshape(view(x, (n * N) .+ (1:(m * N))), m, N),
    reshape(view(x, ((n + m) * N) .+ (1:(s * N))), s, N)
end

# The law of the cells of one slab for tangents in the units of the solver's vector. The form on a
# time face divided by `h` and that on a space face divided by `Δx` both have the unit `λ/h²`.
function _cell_law!(out, d::FaceMultiplierData, units, δ1_0, δ1_1, δ2_0, δ2_1)
    C1, p1, σ1 = _cell_blocks(d, δ1_1)
    C2, p2, σ2 = _cell_blocks(d, δ2_1)
    B1, b1, _ = _cell_blocks(d, δ1_0)
    B2, b2, _ = _cell_blocks(d, δ2_0)
    form(face, u1, μ1, u2, μ2) = vec(sum((face * u1) .* μ2 .- (face * u2) .* μ1; dims = 1))
    ω_top, ω_bottom = form(d.top, C1, p1, C2, p2), form(d.top, B1, b1, B2, b2)
    κ = form(d.right, C1, σ1, C2, σ2)
    for k in eachindex(out)
        change = ω_top[k] - ω_bottom[k] + κ[k] - κ[mod1(k - 1, length(κ))]
        out[k] = units.law * change
    end
    return out
end

# The tangents at the top of a slab that start from `δ1` and `δ2` at the top of the slab before. The
# slab is linearised at the coefficients of `x`, a vector of the solver's layout. The solve runs in
# the element type of the problem, for tangents divided by the size of the entries that it reads.
function _cell_tangent_step(problem, a::CellAnsatz, slab::CellSlab{T},
        d::FaceMultiplierData{T}, x, δ1, δ2) where {T}
    rhs = zeros(T, length(x), 2)
    read = 1:(length(d.coefficients) + length(d.time_multipliers))
    size1, size2 = maximum(abs, view(δ1, read)), maximum(abs, view(δ2, read))
    for (column, δ, scale) in zip(eachcol(rhs), (δ1, δ2), (size1, size2))
        iszero(scale) && continue
        C, p, _ = _cell_blocks(d, T.(δ ./ scale))
        flux, moments, _ = _cell_blocks(d, column)
        mul!(flux, transpose(d.bottom), p, -one(T), zero(T))
        mul!(moments, d.top, C, -one(T), zero(T))
    end
    _solve_ms_tangent!(_cell_jacobian(problem, a, slab, d, x), rhs)
    return size1 .* rhs[:, 1], size2 .* rhs[:, 2]
end

# The Jacobian of the residual of a slab at the coefficients of `x`, a vector of the solver's layout.
# The residual has the unit of the field, so `λ`, `h` and `Δx` enter only through `c h/Δx` and `h²/λ`.
function _cell_jacobian(problem::LagrangianPDEProblem, a::CellAnsatz, slab::CellSlab{T},
        d::FaceMultiplierData{T}, x) where {T}
    λ, c² = check_cell_density(problem, a)
    h, C = big(timestep(problem)), first(_cell_blocks(d, x))
    (n, N), m, s = size(C), d.coupling.m, d.coupling.s
    φ, φ_t, φ_x = map(M -> reshape(M, :, n), (
        slab.value, slab.time_slope, slab.space_slope))
    weight = vec(a.weights .* transpose(a.weights))
    φ_c = T(sqrt(big(c²)) * h / slab.width) .* (slab.width .* φ_x)
    wave = transpose(φ_t) * (weight .* φ_t) .- transpose(φ_c) * (weight .* φ_c)
    # `h²/λ ∂²L/∂u²` at the nodes `(q, r)` of one cell. The factor `h²/λ` and the product are
    # `BigFloat`s, because the product can be in the range of the element type where the factor is not
    # and the Hessian is subnormal.
    bend_unit = h^2 / λ
    bend, H = similar(slab.weight), zeros(T, 1, 1)
    nx = size(bend, 2)
    rows, cols, values = Int[], Int[], T[]
    function block!(row, col, M)
        for (j, l) in enumerate(col), (i, k) in enumerate(row)

            push!(rows, k)
            push!(cols, l)
            push!(values, M[i, j])
        end
    end
    still = (zero(T),)
    for k in 1:N
        u = reshape(φ * view(C, :, k), size(bend))
        for r in 1:nx
            p = point_parameters(parameters(problem), slab.space_nodes[(k - 1) * nx + r])
            for q in axes(bend, 1)
                box_potential_hessian!(
                    H, problem.density, (u[q, r],), still, still, p, Val(1))
                bend[q, r] = T(bend_unit * H[1, 1])
            end
        end
        cell = ((k - 1) * n) .+ (1:n)
        top = (n * N + (k - 1) * m) .+ (1:m)
        right = ((n + m) * N + (k - 1) * s) .+ (1:s)
        left = ((n + m) * N + (mod1(k - 1, N) - 1) * s) .+ (1:s)
        block!(cell, cell, wave .+ transpose(φ) * (weight .* vec(bend) .* φ))
        block!(cell, top, -transpose(d.top))
        block!(cell, right, -transpose(d.right))
        block!(cell, left, transpose(d.left))
        block!(top, cell, -d.bottom)
        block!(right, cell, d.right)
        block!(left, cell, -d.left)
    end
    return sparse(rows, cols, values, length(x), length(x))
end

function _extract_ms_state(state, label::AbstractString, ::Type{T},
        ntotal::Integer) where {T <: AbstractFloat}
    arr = if state isa NamedTuple
        hasfield(typeof(state), :z) || throw(ArgumentError(
            "multisymplectic_residual: $label must carry field z"))
        getfield(state, :z)
    elseif state isa AbstractVector
        state
    else
        throw(ArgumentError(
            "multisymplectic_residual: $label must be an AbstractVector or NamedTuple with field z, got $(typeof(state))"))
    end
    arr isa AbstractVector || throw(ArgumentError(
        "multisymplectic_residual: $label.z must be an AbstractVector, got $(typeof(arr))"))
    Base.require_one_based_indexing(arr)
    _audit_raw_eltype("multisymplectic_residual", arr)
    isconcretetype(eltype(arr)) || throw(ArgumentError(
        "multisymplectic_residual: $label must have a concrete real element type, got $(eltype(arr))"))
    eltype(arr) === T || throw(ArgumentError(
        "multisymplectic_residual: $label has element type $(eltype(arr)), expected $T"))
    length(arr) == ntotal || throw(DimensionMismatch(
        "multisymplectic_residual: $label has length $(length(arr)), expected $ntotal"))
    all(isfinite, arr) || throw(ArgumentError(
        "multisymplectic_residual: $label contains non-finite values"))
    return arr
end

"""
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{BoxScheme, EulerBoxScheme}, state0, state1, δz1_0, δz2_0) -> Vector
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{BoxScheme, EulerBoxScheme}, state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) -> Vector
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{BoxScheme, EulerBoxScheme}, traces::AbstractVector, δz1_0, δz2_0) -> Matrix

The cellwise discrete multisymplectic 2-form conservation-law residual

```math
r_j = \\frac{\\omega_j^{n+1} - \\omega_j^n}{\\Delta t}
    + \\frac{\\kappa_{j+1}^{n+1/2} - \\kappa_j^{n+1/2}}{\\Delta x},
\\qquad j = 1, \\dots, N,
```

for [`BoxScheme`](@ref) or [`EulerBoxScheme`](@ref) on a periodic
[`MultisymplecticPDEProblem`](@ref) of element type `T`.

Each state or tangent input may be either a `(; z)` `NamedTuple` trace or a plain
`AbstractVector{T}` of length `N * state_dim(problem)` in column-major `(N, n)` layout. In the
6-argument and 5-argument (`traces`) forms, `(δz1_0, δz2_0)` are propagated through the exact
linearised step Jacobian in native precision `T`. In the 8-argument form, both bottom and top
tangents are supplied explicitly. Tangents are globally power-of-two rescaled before propagation
and bilinear evaluation so uniform extreme opposing scales stay finite (intra-vector dynamic
ranges exceeding the representable range of `T` can still underflow smaller entries; see
issue #237).

Throws `ArgumentError` if `problem` is not periodic, if `K` is zero, if an [`EulerBoxScheme`](@ref)
splitting is invalid, if fewer than two traces are given, or if any input has non-1-based indexing,
non-real/`Bool`/mismatched element type, or non-finite entries; throws `DimensionMismatch` on wrong
vector lengths.
"""
function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{BoxScheme, EulerBoxScheme}, state0, state1, δz1_0, δz2_0) where {T}
    N = length(xgrid(problem))
    ntotal = N * state_dim(problem)
    if method isa BoxScheme
        _, Q_L, _, L_tilde = _ms_box_subspaces(problem, "multisymplectic_residual")
        z0 = _extract_ms_state(state0, "state0", T, ntotal)
        z1 = _extract_ms_state(state1, "state1", T, ntotal)
        d1_raw = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d2_raw = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        d1_0, e1, z1_zero = _ms_scale_vec(T, d1_raw)
        d2_0, e2, z2_zero = _ms_scale_vec(T, d2_raw)
        (z1_zero || z2_zero) && return zeros(T, N)
        d1_1, d2_1, db1, db2 = _ms_box_tangent_step(
            problem, Q_L, L_tilde, z0, z1, d1_0, d2_0)
        return _ms_box_form_residual!(
            Vector{T}(undef, N), problem, L_tilde, d1_0, d1_1, d2_0, d2_1, db1, db2;
            e1 = e1, e2 = e2)
    else
        _, _, L_plus, L_minus, V_plus = _resolve_euler_splittings(
            problem, method, "multisymplectic_residual")
        z0 = _extract_ms_state(state0, "state0", T, ntotal)
        z1 = _extract_ms_state(state1, "state1", T, ntotal)
        d1_raw = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d2_raw = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        d1_0, e1, z1_zero = _ms_scale_vec(T, d1_raw)
        d2_0, e2, z2_zero = _ms_scale_vec(T, d2_raw)
        (z1_zero || z2_zero) && return zeros(T, N)
        d1_1, d2_1 = _euler_box_tangent_step(
            problem, L_plus, L_minus, V_plus, z0, z1, d1_0, d2_0)
        return _euler_box_form_residual!(
            Vector{T}(undef, N), problem, L_plus, V_plus, d1_0, d1_1, d2_0, d2_1;
            e1 = e1, e2 = e2)
    end
end

function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{BoxScheme, EulerBoxScheme}, state0, state1,
        δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    N = length(xgrid(problem))
    ntotal = N * state_dim(problem)
    if method isa BoxScheme
        _, Q_L, _, L_tilde = _ms_box_subspaces(problem, "multisymplectic_residual")
        z0 = _extract_ms_state(state0, "state0", T, ntotal)
        z1 = _extract_ms_state(state1, "state1", T, ntotal)
        d1_0r = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d1_1r = _extract_ms_state(δz1_1, "δz1_1", T, ntotal)
        d2_0r = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        d2_1r = _extract_ms_state(δz2_1, "δz2_1", T, ntotal)
        d1_0, d1_1, e1, z1_zero = _ms_scale_pair(T, d1_0r, d1_1r)
        d2_0, d2_1, e2, z2_zero = _ms_scale_pair(T, d2_0r, d2_1r)
        (z1_zero || z2_zero) && return zeros(T, N)
        db1 = _ms_box_recover_face_tangents(problem, Q_L, L_tilde, z0, z1, d1_0, d1_1)
        db2 = _ms_box_recover_face_tangents(problem, Q_L, L_tilde, z0, z1, d2_0, d2_1)
        return _ms_box_form_residual!(
            Vector{T}(undef, N), problem, L_tilde, d1_0, d1_1, d2_0, d2_1, db1, db2;
            e1 = e1, e2 = e2)
    else
        _, _, L_plus, _, V_plus = _resolve_euler_splittings(
            problem, method, "multisymplectic_residual")
        _extract_ms_state(state0, "state0", T, ntotal)
        _extract_ms_state(state1, "state1", T, ntotal)
        d1_0r = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d1_1r = _extract_ms_state(δz1_1, "δz1_1", T, ntotal)
        d2_0r = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        d2_1r = _extract_ms_state(δz2_1, "δz2_1", T, ntotal)
        d1_0, d1_1, e1, z1_zero = _ms_scale_pair(T, d1_0r, d1_1r)
        d2_0, d2_1, e2, z2_zero = _ms_scale_pair(T, d2_0r, d2_1r)
        (z1_zero || z2_zero) && return zeros(T, N)
        return _euler_box_form_residual!(
            Vector{T}(undef, N), problem, L_plus, V_plus, d1_0, d1_1, d2_0, d2_1;
            e1 = e1, e2 = e2)
    end
end

function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{BoxScheme, EulerBoxScheme}, traces::AbstractVector,
        δz1_0, δz2_0) where {T}
    Base.require_one_based_indexing(traces)
    length(traces) ≥ 2 || throw(ArgumentError(
        "multisymplectic_residual: needs at least 2 traces, got $(length(traces))"))
    N = length(xgrid(problem))
    ntotal = N * state_dim(problem)
    nsteps = length(traces) - 1
    if method isa BoxScheme
        _, Q_L, _, L_tilde = _ms_box_subspaces(problem, "multisymplectic_residual")
        d1_raw = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d2_raw = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        zs = [_extract_ms_state(traces[k], "traces[$k]", T, ntotal)
              for k in eachindex(traces)]
        out = zeros(T, N, nsteps)
        d1, e1_acc, z1_zero = _ms_scale_vec(T, d1_raw)
        d2, e2_acc, z2_zero = _ms_scale_vec(T, d2_raw)
        (z1_zero || z2_zero) && return out
        for step in 1:nsteps
            d1_next, d2_next, db1, db2 = _ms_box_tangent_step(
                problem, Q_L, L_tilde, zs[step], zs[step + 1], d1, d2)
            _ms_box_form_residual!(
                view(out, :, step), problem, L_tilde, d1, d1_next, d2, d2_next, db1, db2;
                e1 = e1_acc, e2 = e2_acc)
            d1, de1, z1_zero = _ms_scale_vec(T, d1_next)
            d2, de2, z2_zero = _ms_scale_vec(T, d2_next)
            (z1_zero || z2_zero) && break
            e1_acc += de1
            e2_acc += de2
        end
        return out
    else
        _, _, L_plus, L_minus, V_plus = _resolve_euler_splittings(
            problem, method, "multisymplectic_residual")
        d1_raw = _extract_ms_state(δz1_0, "δz1_0", T, ntotal)
        d2_raw = _extract_ms_state(δz2_0, "δz2_0", T, ntotal)
        zs = [_extract_ms_state(traces[k], "traces[$k]", T, ntotal)
              for k in eachindex(traces)]
        out = zeros(T, N, nsteps)
        d1, e1_acc, z1_zero = _ms_scale_vec(T, d1_raw)
        d2, e2_acc, z2_zero = _ms_scale_vec(T, d2_raw)
        (z1_zero || z2_zero) && return out
        for step in 1:nsteps
            d1_next, d2_next = _euler_box_tangent_step(
                problem, L_plus, L_minus, V_plus, zs[step], zs[step + 1], d1, d2)
            _euler_box_form_residual!(
                view(out, :, step), problem, L_plus, V_plus, d1, d1_next, d2, d2_next;
                e1 = e1_acc, e2 = e2_acc)
            d1, de1, z1_zero = _ms_scale_vec(T, d1_next)
            d2, de2, z2_zero = _ms_scale_vec(T, d2_next)
            (z1_zero || z2_zero) && break
            e1_acc += de1
            e2_acc += de2
        end
        return out
    end
end

function _validate_mrk_vec(arr, label::AbstractString, ::Type{T}) where {T <: AbstractFloat}
    arr isa AbstractVector || throw(ArgumentError(
        "multisymplectic_residual: $label must be an AbstractVector, got $(typeof(arr))"))
    Base.require_one_based_indexing(arr)
    _audit_raw_eltype("multisymplectic_residual", arr)
    isconcretetype(eltype(arr)) || throw(ArgumentError(
        "multisymplectic_residual: $label must have a concrete real element type, got $(eltype(arr))"))
    eltype(arr) === T || throw(ArgumentError(
        "multisymplectic_residual: $label has element type $(eltype(arr)), expected $T"))
    all(isfinite, arr) || throw(ArgumentError(
        "multisymplectic_residual: $label contains non-finite values"))
    return arr
end

function _project_z_to_mrk_a(z::AbstractVector{T}, c::GaussLegendreMRKCache{
        T, T}) where {
        T <: AbstractFloat}
    N, n, r_K = c.N, c.n, c.r_K
    Q_K = c.Q_K
    out = Vector{T}(undef, N * r_K)
    for j in 1:N
        a_base = (j - 1) * r_K
        for q in 1:r_K
            acc = zero(T)
            for k in 1:n
                acc += Q_K[k, q] * z[(k - 1) * N + j]
            end
            out[a_base + q] = acc
        end
    end
    return out
end

function _project_z_to_mrk_a(z::AbstractVector{T}, c::LobattoIIIAIIIBMRKCache{
        T, T}) where {
        T <: AbstractFloat}
    N, n, p_K = c.N, c.n, c.p_K
    U_K = c.U_K
    V_K = c.V_K
    out = Vector{T}(undef, N * 2 * p_K)
    for j in 1:N
        a_base = (j - 1) * 2 * p_K
        for col in 1:p_K
            aq = zero(T)
            ap = zero(T)
            for k in 1:n
                zk = z[(k - 1) * N + j]
                aq += U_K[k, col] * zk
                ap += V_K[k, col] * zk
            end
            out[a_base + col] = aq
            out[a_base + p_K + col] = ap
        end
    end
    return out
end

function _extract_mrk_state(state, label::AbstractString, ::Type{T},
        c::_MSRKCache{T, T}, ndyn::Int, allow_z_proj::Bool) where {T <: AbstractFloat}
    ntotal = c.N * c.n
    if state isa NamedTuple
        if hasfield(typeof(state), :a)
            arr = _validate_mrk_vec(getfield(state, :a), "$label.a", T)
            length(arr) == ndyn || throw(DimensionMismatch(
                "multisymplectic_residual: $label.a has length $(length(arr)), expected $ndyn"))
            return arr
        elseif allow_z_proj && hasfield(typeof(state), :z)
            arr = _validate_mrk_vec(getfield(state, :z), "$label.z", T)
            length(arr) == ntotal || throw(DimensionMismatch(
                "multisymplectic_residual: $label.z has length $(length(arr)), expected $ntotal"))
            return _project_z_to_mrk_a(arr, c)
        else
            throw(ArgumentError(
                "multisymplectic_residual: $label must carry field a" *
                (allow_z_proj ? " or z" : "")))
        end
    elseif state isa AbstractVector
        arr = _validate_mrk_vec(state, label, T)
        if allow_z_proj && length(arr) == ndyn && ndyn == ntotal
            throw(ArgumentError(
                "multisymplectic_residual: plain vector $label of length $ndyn is ambiguous " *
                "between node-major dynamical state `a` and component-major state `z` " *
                "(ndyn == N * state_dim); pass `(; a = ...)` or `(; z = ...)`"))
        elseif length(arr) == ndyn
            return arr
        elseif allow_z_proj && length(arr) == ntotal
            return _project_z_to_mrk_a(arr, c)
        end
        throw(DimensionMismatch(
            "multisymplectic_residual: $label has length $(length(arr)), expected $ndyn" *
            (allow_z_proj ? " or $ntotal" : "")))
    else
        throw(ArgumentError(
            "multisymplectic_residual: $label must be an AbstractVector or NamedTuple with field a, got $(typeof(state))"))
    end
end

function _mrk_residual_meta(method::GaussLegendreMRK{S, R},
        c::GaussLegendreMRKCache{T, T}) where {T <: AbstractFloat, S, R}
    _, bt, _ = _tableau_gauss(T, Val(S))
    _, bx, _ = _tableau_gauss(T, Val(R))
    return length(c.a), R == 1, bt, bx
end

function _mrk_residual_meta(method::LobattoIIIAIIIBMRK{S, R},
        c::LobattoIIIAIIIBMRKCache{T, T}) where {T <: AbstractFloat, S, R}
    return length(c.a), (R == 2 || c.p_L == 0), c.bt, c.bx
end

function _extract_mrk_z(state, label::AbstractString, ::Type{T},
        c::_MSRKCache{T, T}, ndyn::Int, allow_z_proj::Bool) where {T <: AbstractFloat}
    ntotal = c.N * c.n
    if state isa NamedTuple
        hasfield(typeof(state), :z) || return nothing
        arr = _validate_mrk_vec(getfield(state, :z), "$label.z", T)
        length(arr) == ntotal || throw(DimensionMismatch(
            "multisymplectic_residual: $label.z has length $(length(arr)), expected $ntotal"))
        return arr
    elseif state isa AbstractVector && allow_z_proj &&
           length(state) == ntotal && length(state) != ndyn
        return state
    end
    return nothing
end

function _extract_mrk_time(state, label::AbstractString, ::Type{T}) where {T <:
                                                                           AbstractFloat}
    (state isa NamedTuple && hasfield(typeof(state), :t)) || return nothing
    tv = getfield(state, :t)
    tv isa Bool && throw(ArgumentError(
        "multisymplectic_residual: $label.t must not be Bool"))
    tv isa Dual && throw(ArgumentError(
        "multisymplectic_residual: $label.t must not be Dual"))
    tv isa Real || throw(ArgumentError(
        "multisymplectic_residual: $label.t must be a real scalar of type $T, got $(typeof(tv))"))
    typeof(tv) === T || throw(ArgumentError(
        "multisymplectic_residual: $label.t has type $(typeof(tv)), expected $T"))
    isfinite(tv) || throw(ArgumentError(
        "multisymplectic_residual: $label.t must be finite, got $tv"))
    return tv::T
end

function _resolve_mrk_step_t_end(::Type{T}, t0_state::Union{Nothing, T},
        t1_state::Union{Nothing, T}, dt::T, fallback_t_end::T) where {T <: AbstractFloat}
    if t0_state !== nothing && t1_state !== nothing
        diff_t = t1_state - t0_state
        tol_t = (T(64) * eps(T)) * max(one(T), abs(t0_state), abs(t1_state), abs(dt))
        (isfinite(diff_t) && abs(diff_t - dt) ≤ tol_t) || throw(ArgumentError(
            "multisymplectic_residual: step timestamps t0 = $t0_state and t1 = $t1_state " *
            "are inconsistent with timestep dt = $dt"))
        return t1_state
    elseif t1_state !== nothing
        return t1_state
    elseif t0_state !== nothing
        t_end = t0_state + dt
        isfinite(t_end) || throw(ArgumentError(
            "multisymplectic_residual: state timestamp $t0_state + dt = $dt is not finite in $T"))
        return t_end
    else
        return fallback_t_end
    end
end

function _mrk_step_form!(out::AbstractVector{T}, problem::MultisymplecticPDEProblem{T},
        ::GaussLegendreMRK, c::GaussLegendreMRKCache{T, T},
        bt::Vector{T}, bx::Vector{T}, x_star::Vector{T},
        d1_0::AbstractVector{T}, d2_0::AbstractVector{T},
        d1_1_in, d2_1_in, e1::Int, e2::Int) where {T <: AbstractFloat}
    d1_prop, d2_prop, db1, db2 = _gauss_mrk_tangent_step(problem, c, x_star, d1_0, d2_0)
    d1_1 = d1_1_in === nothing ? d1_prop : d1_1_in
    d2_1 = d2_1_in === nothing ? d2_prop : d2_1_in
    _gauss_mrk_form_residual!(
        out, c, bt, bx, d1_0, d1_1, d2_0, d2_1, db1, db2; e1 = e1, e2 = e2)
    return d1_1, d2_1
end

function _mrk_step_form!(out::AbstractVector{T}, problem::MultisymplecticPDEProblem{T},
        ::LobattoIIIAIIIBMRK, c::LobattoIIIAIIIBMRKCache{T, T},
        bt::Vector{T}, bx::Vector{T}, x_star::Vector{T},
        d1_0::AbstractVector{T}, d2_0::AbstractVector{T},
        d1_1_in, d2_1_in, e1::Int, e2::Int) where {T <: AbstractFloat}
    d1_prop, d2_prop, dbQ1, dbP1, dbQ2, dbP2 = _lobatto_mrk_tangent_step(
        problem, c, x_star, d1_0, d2_0)
    d1_1 = d1_1_in === nothing ? d1_prop : d1_1_in
    d2_1 = d2_1_in === nothing ? d2_prop : d2_1_in
    _lobatto_mrk_form_residual!(
        out, c, d1_0, d1_1, d2_0, d2_1, dbQ1, dbP1, dbQ2, dbP2; e1 = e1, e2 = e2)
    return d1_1, d2_1
end

function _mrk_single_step_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK},
        state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    N = c.N
    ndyn, allow_z, bt, bx = _mrk_residual_meta(method, c)
    a0 = _extract_mrk_state(state0, "state0", T, c, ndyn, allow_z)
    _extract_mrk_state(state1, "state1", T, c, ndyn, allow_z)
    z0 = _extract_mrk_z(state0, "state0", T, c, ndyn, allow_z)
    _extract_mrk_z(state1, "state1", T, c, ndyn, allow_z)
    t0_state = _extract_mrk_time(state0, "state0", T)
    t1_state = _extract_mrk_time(state1, "state1", T)
    dt = timestep(problem)
    t_end = _resolve_mrk_step_t_end(
        T, t0_state, t1_state, dt, first(timespan(problem)) + dt)
    d1_0r = _extract_mrk_state(δz1_0, "δz1_0", T, c, ndyn, allow_z)
    if δz1_1 === nothing
        d2_0r = _extract_mrk_state(δz2_0, "δz2_0", T, c, ndyn, allow_z)
        d1_0, e1, z1_zero = _ms_scale_vec(T, d1_0r)
        d2_0, e2, z2_zero = _ms_scale_vec(T, d2_0r)
        (z1_zero || z2_zero) && return zeros(T, N)
        x_star = _mrk_solve_base_step!(int, a0, t_end, z0)
        out = Vector{T}(undef, N)
        _mrk_step_form!(
            out, problem, method, c, bt, bx, x_star, d1_0, d2_0, nothing, nothing, e1, e2)
        return out
    else
        d1_1r = _extract_mrk_state(δz1_1, "δz1_1", T, c, ndyn, allow_z)
        d2_0r = _extract_mrk_state(δz2_0, "δz2_0", T, c, ndyn, allow_z)
        d2_1r = _extract_mrk_state(δz2_1, "δz2_1", T, c, ndyn, allow_z)
        d1_0, d1_1, e1, z1_zero = _ms_scale_pair(T, d1_0r, d1_1r)
        d2_0, d2_1, e2, z2_zero = _ms_scale_pair(T, d2_0r, d2_1r)
        (z1_zero || z2_zero) && return zeros(T, N)
        x_star = _mrk_solve_base_step!(int, a0, t_end, z0)
        out = Vector{T}(undef, N)
        _mrk_step_form!(
            out, problem, method, c, bt, bx, x_star, d1_0, d2_0, d1_1, d2_1, e1, e2)
        return out
    end
end

"""
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, state0, state1, δz1_0, δz2_0) -> Vector
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) -> Vector
    multisymplectic_residual(problem::MultisymplecticPDEProblem, method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, traces::AbstractVector, δz1_0, δz2_0) -> Matrix

The cellwise discrete multisymplectic 2-form conservation-law residual

```math
r_j = \\frac{1}{\\Delta t} \\sum_{m=1}^{r} b_m^x (\\omega_{j, m}^{n+1} - \\omega_{j, m}^n)
    + \\frac{1}{\\Delta x} \\sum_{i=1}^{s} b_i^t (\\kappa_{j+1, i} - \\kappa_{j, i}),
\\qquad j = 1, \\dots, N,
```

for [`GaussLegendreMRK`](@ref) or [`LobattoIIIAIIIBMRK`](@ref) on a periodic
[`MultisymplecticPDEProblem`](@ref) of element type `T`.

Each state or tangent input may be a `(; a)` / `(; a, z, t)` `NamedTuple` trace (as returned by
[`top_trace`](@ref) and `integrate`), a flat dynamical vector `a` of exact length (`N * r * r_K`
for `GaussLegendreMRK`, `M * 2 * p_K` for `LobattoIIIAIIIBMRK`), or (when `r == 1` for
`GaussLegendreMRK` or `r == 2` / `L = 0` for `LobattoIIIAIIIBMRK`) a `(; z)` trace or plain
`N * state_dim(problem)` state vector `z` projected into the dynamical subspace. When `z`
projection is enabled and `ndyn == N * state_dim(problem)` (full-rank `K`), plain vectors are
ambiguous between node-major `a` and component-major `z` and are refused with `ArgumentError`;
pass `(; a = ...)` or `(; z = ...)` instead. Both `state0` and
`state1` (and each element of `traces`) are validated for shape, element type, finiteness, and
optional `.z` grid state and `.t` timestamp; the base nonlinear step seeds its initial guess from
the step's `.z` state when present (else `problem.ics` on the first step and the previous
converged step state thereafter) and solves at step end time `t_end` resolved from `state1.t`, else
`state0.t + timestep(problem)`, else `first(timespan(problem)) + timestep(problem)` (6/8-argument
forms) or `first(timespan(problem)) + T(step) * timestep(problem)` (5-argument form). When both
consecutive states carry `.t`, their difference must match `timestep(problem)` within
`64 * eps(T) * max(1, |t0|, |t1|, |dt|)`. Tangents are globally power-of-two rescaled before
propagation and bilinear evaluation so uniform extreme opposing scales stay finite.

Throws `ArgumentError` if `problem` is not periodic, if `K` is zero, if a
[`LobattoIIIAIIIBMRK`](@ref) splitting is invalid or violates `V_Lᵀ K == 0`, if fewer than two
traces are given, if any input has non-1-based indexing, non-real/`Bool`/`Dual`/mismatched element
type, or non-finite entries, if `.t` timestamps are invalid or inconsistent with
`timestep(problem)`, or if the base nonlinear step fails to converge; throws `DimensionMismatch` on
wrong vector lengths.
"""
function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK},
        state0, state1, δz1_0, δz2_0) where {T}
    return _mrk_single_step_residual(
        problem, method, state0, state1, δz1_0, nothing, δz2_0, nothing)
end

function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK},
        state0, state1, δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    return _mrk_single_step_residual(
        problem, method, state0, state1, δz1_0, δz1_1, δz2_0, δz2_1)
end

function multisymplectic_residual(problem::MultisymplecticPDEProblem{T},
        method::Union{GaussLegendreMRK, LobattoIIIAIIIBMRK},
        traces::AbstractVector, δz1_0, δz2_0) where {T}
    Base.require_one_based_indexing(traces)
    length(traces) ≥ 2 || throw(ArgumentError(
        "multisymplectic_residual: needs at least 2 traces, got $(length(traces))"))
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    N = c.N
    nsteps = length(traces) - 1
    ndyn, allow_z, bt, bx = _mrk_residual_meta(method, c)
    d1_raw = _extract_mrk_state(δz1_0, "δz1_0", T, c, ndyn, allow_z)
    d2_raw = _extract_mrk_state(δz2_0, "δz2_0", T, c, ndyn, allow_z)
    as = [_extract_mrk_state(traces[k], "traces[$k]", T, c, ndyn, allow_z)
          for k in eachindex(traces)]
    zs = [_extract_mrk_z(traces[k], "traces[$k]", T, c, ndyn, allow_z)
          for k in eachindex(traces)]
    ts = Union{Nothing, T}[_extract_mrk_time(traces[k], "traces[$k]", T)
                           for k in eachindex(traces)]
    t0 = first(timespan(problem))
    dt = timestep(problem)
    t_ends = Vector{T}(undef, nsteps)
    for step in 1:nsteps
        t_ends[step] = _resolve_mrk_step_t_end(
            T, ts[step], ts[step + 1], dt, t0 + T(step) * dt)
    end
    out = zeros(T, N, nsteps)
    d1, e1_acc, z1_zero = _ms_scale_vec(T, d1_raw)
    d2, e2_acc, z2_zero = _ms_scale_vec(T, d2_raw)
    (z1_zero || z2_zero) && return out
    for step in 1:nsteps
        x_star = _mrk_solve_base_step!(int, as[step], t_ends[step], zs[step])
        d1_next, d2_next = _mrk_step_form!(
            view(out, :, step), problem, method, c, bt, bx, x_star,
            d1, d2, nothing, nothing, e1_acc, e2_acc)
        d1, de1, z1_zero = _ms_scale_vec(T, d1_next)
        d2, de2, z2_zero = _ms_scale_vec(T, d2_next)
        (z1_zero || z2_zero) && break
        e1_acc += de1
        e2_acc += de2
    end
    return out
end

# ---- structural diagnostic audits --------------------------------------------

@inline function _audit_raw_eltype(fn::AbstractString, A::AbstractArray{E}) where {E}
    if E === Bool
        throw(ArgumentError("$fn: Bool entries are not supported"))
    elseif isconcretetype(E)
        E <: Real || throw(ArgumentError(
            "$fn: expected real numeric entries, got element type $E"))
        return E
    end
    return _audit_abstract_eltype(fn, A)
end

function _audit_abstract_eltype(fn::AbstractString, A::AbstractArray)
    Tacc = Union{}
    for x in A
        x isa Bool && throw(ArgumentError("$fn: Bool entries are not supported"))
        x isa Real || throw(ArgumentError(
            "$fn: expected real numeric entries, got $(typeof(x))"))
        Tacc = promote_type(Tacc, typeof(x))
    end
    return Tacc
end

@inline function _audit_float_type(fn::AbstractString, A::AbstractArray)
    R = _audit_raw_eltype(fn, A)
    return R === Union{} ? Float64 : float(R)
end

@inline function _audit_float_type(fn::AbstractString, A::AbstractArray, B::AbstractArray)
    R = promote_type(_audit_raw_eltype(fn, A), _audit_raw_eltype(fn, B))
    return R === Union{} ? Float64 : float(R)
end

@inline function _audit_float_type(fn::AbstractString, A::AbstractArray, B::AbstractArray,
        C::AbstractArray, D::AbstractArray)
    R1 = promote_type(_audit_raw_eltype(fn, A), _audit_raw_eltype(fn, B))
    R2 = promote_type(_audit_raw_eltype(fn, C), _audit_raw_eltype(fn, D))
    R = promote_type(R1, R2)
    return R === Union{} ? Float64 : float(R)
end

# The dense SVD and eigenvalue routines of LinearAlgebra take only BLAS element types.
@inline function _check_lapack_eltype(fn::AbstractString, ::Type{T}) where {T}
    T === Float32 || T === Float64 ||
        throw(ArgumentError(
            "$fn: element type $T is not supported; the audit needs Float32 or Float64 entries after promotion"))
    return T
end

function _to_finite_vector(
        ::Type{T}, fn::AbstractString, name::AbstractString,
        v::AbstractVector) where {
        T <: AbstractFloat}
    out = Vector{T}(undef, length(v))
    k = 1
    for x in v
        x isa Bool && throw(ArgumentError("$fn: $name must not contain Bool entries"))
        x isa Real || throw(ArgumentError(
            "$fn: $name must contain real numeric entries, got $(typeof(x))"))
        val = T(x)
        isfinite(val) || throw(ArgumentError("$fn: $name must contain only finite entries"))
        out[k] = val
        k += 1
    end
    return out
end

function _to_finite_matrix(
        ::Type{T}, fn::AbstractString, name::AbstractString,
        M::AbstractMatrix) where {
        T <: AbstractFloat}
    m, n = size(M)
    out = Matrix{T}(undef, m, n)
    cj = 1
    for j in axes(M, 2)
        ci = 1
        for i in axes(M, 1)
            x = M[i, j]
            x isa Bool && throw(ArgumentError("$fn: $name must not contain Bool entries"))
            x isa Real || throw(ArgumentError(
                "$fn: $name must contain real numeric entries, got $(typeof(x))"))
            val = T(x)
            isfinite(val) ||
                throw(ArgumentError("$fn: $name must contain only finite entries"))
            out[ci, cj] = val
            ci += 1
        end
        cj += 1
    end
    return out
end

function _resolve_rtol(::Type{T}, fn::AbstractString, rtol, default_scale::Int) where {
        T <: AbstractFloat}
    rtol === nothing && return T(default_scale) * eps(T)
    rtol isa Bool && throw(ArgumentError("$fn: rtol must not be Bool"))
    rtol isa Real || throw(ArgumentError(
        "$fn: rtol must be a real scalar, got $(typeof(rtol))"))
    isfinite(rtol) && rtol ≥ zero(rtol) || throw(ArgumentError(
        "$fn: rtol must be finite and non-negative, got $rtol"))
    r = T(rtol)
    isfinite(r) && r ≥ zero(T) || throw(ArgumentError(
        "$fn: rtol must be finite and non-negative in $T, got $rtol"))
    return r
end

function _resolve_positive_step(
        ::Type{T}, fn::AbstractString, name::AbstractString, val) where {T <: AbstractFloat}
    val isa Bool && throw(ArgumentError("$fn: $name must not be Bool"))
    val isa Real || throw(ArgumentError(
        "$fn: $name must be a real scalar, got $(typeof(val))"))
    isfinite(val) && val > zero(val) || throw(ArgumentError(
        "$fn: $name must be finite and strictly positive, got $val"))
    v = T(val)
    isfinite(v) && v > zero(T) || throw(ArgumentError(
        "$fn: $name must be finite and strictly positive after conversion to $T, got $val"))
    return v
end

function _scaled_extreme_svdvals!(A::Matrix{T}) where {T <: AbstractFloat}
    scale = maximum(abs, A)
    if iszero(scale)
        return (zero(T), zero(T), T(Inf), zero(T), zero(T))
    end
    A ./= scale
    s_scaled = svdvals!(A)
    smax_scaled = s_scaled[1]
    smin_scaled = s_scaled[end]
    smin = smin_scaled * scale
    smax = smax_scaled * scale
    cnd = iszero(smin_scaled) ? T(Inf) : smax_scaled / smin_scaled
    return (smin, smax, cnd, smin_scaled, smax_scaled)
end

function _scaled_extreme_svdvals(A::Matrix{T}) where {T <: AbstractFloat}
    iszero(maximum(abs, A)) && return (zero(T), zero(T), T(Inf), zero(T), zero(T))
    return _scaled_extreme_svdvals!(copy(A))
end

# `(det(F), sign(det(F)))` with the binary exponent kept apart from the mantissa, so that pivots of
# reciprocal scale cancel before the one final rounding instead of overflowing or underflowing on
# the way, and the sign survives when `ldexp(m, e)` underflows to zero.
function _lu_det(F)
    T = eltype(F)
    m = one(T)
    e = 0
    for i in axes(F.factors, 1)
        u = F.factors[i, i]
        iszero(u) && return (zero(T), zero(T))
        mu, eu = frexp(u)
        m, em = frexp(m * mu)
        e += eu + em
        F.ipiv[i] == i || (m = -m)
    end
    return (ldexp(m, e), m > zero(T) ? one(T) : -one(T))
end

@inline function _scaled_diff(a::T, b::T, h::T) where {T <: AbstractFloat}
    diff = a - b
    return isfinite(diff) ? diff / h : (a / h - b / h)
end

@inline function _weighted_split(sw_m::T, sw_e::Int, x::T) where {T <: AbstractFloat}
    iszero(x) && return (zero(T), 0, false)
    mx, ex = frexp(x)
    return _weight_split(sw_m, sw_e, mx, ex)
end

@inline function _weight_split(sw_m::T, sw_e::Int, m::T, e::Int) where {T <: AbstractFloat}
    mp, ep = frexp(sw_m * m)
    return (mp, sw_e + e + ep, true)
end

@inline function _split_diff(mp::T, ep::Int, nzp::Bool, mc::T, ec::Int,
        nzc::Bool) where {T <: AbstractFloat}
    if !nzp && !nzc
        return (zero(T), 0, false)
    elseif !nzc
        return (mp, ep, true)
    elseif !nzp
        return (-mc, ec, true)
    end
    ei = max(ep, ec)
    d = ldexp(mp, ep - ei) - ldexp(mc, ec - ei)
    iszero(d) && return (zero(T), 0, false)
    md, ed = frexp(d)
    return (md, ei + ed, true)
end

function _copy_step_vec!(
        z_out::Vector{T}, offset::Int, src::AbstractVector) where {T <: AbstractFloat}
    k = offset
    for x in src
        x isa Bool && throw(ArgumentError(
            "symplecticity_defect: step_map output must not contain Bool entries"))
        x isa Real || throw(ArgumentError(
            "symplecticity_defect: step_map output must contain real entries"))
        val = T(x)
        isfinite(val) || throw(ArgumentError(
            "symplecticity_defect: step_map returned non-finite output"))
        z_out[k] = val
        k += 1
    end
    return k
end

function _eval_step_map!(z_out::Vector{T}, step_map::F, q::Vector{T}, p::Vector{T},
        d::Int) where {T <: AbstractFloat, F}
    out = step_map(q, p)
    out isa Tuple && length(out) == 2 || throw(ArgumentError(
        "symplecticity_defect: step_map must return a 2-tuple (q1, p1)"))
    q1, p1 = out
    q1 isa AbstractVector && p1 isa AbstractVector || throw(ArgumentError(
        "symplecticity_defect: step_map must return a 2-tuple of vectors (q1, p1)"))
    length(q1) == d && length(p1) == d || throw(DimensionMismatch(
        "symplecticity_defect: step_map returned lengths ($(length(q1)), $(length(p1))), " *
        "expected ($d, $d)"))
    k = _copy_step_vec!(z_out, 1, q1)
    _copy_step_vec!(z_out, k, p1)
    return z_out
end

function _symplecticity_defect_typed(::Type{T}, step_map::F, q0::AbstractVector,
        p0::AbstractVector, eps_fd) where {T <: AbstractFloat, F}
    qf = _to_finite_vector(T, "symplecticity_defect", "q0", q0)
    pf = _to_finite_vector(T, "symplecticity_defect", "p0", p0)
    d = length(qf)
    h_base = eps_fd === nothing ? eps(T)^(one(T) / T(5)) :
             _resolve_positive_step(T, "symplecticity_defect", "eps_fd", eps_fd)
    n2 = 2 * d
    DPhi = Matrix{T}(undef, n2, n2)
    q_work = copy(qf)
    p_work = copy(pf)
    zp2 = Vector{T}(undef, n2)
    zp1 = Vector{T}(undef, n2)
    zm1 = Vector{T}(undef, n2)
    zm2 = Vector{T}(undef, n2)
    two = T(2)
    three = T(3)
    for j in 1:n2
        is_q = j ≤ d
        idx = is_q ? j : j - d
        z0_j = is_q ? qf[idx] : pf[idx]
        δ = h_base * max(one(T), abs(z0_j))
        xp1 = z0_j + δ
        xm1 = z0_j - δ
        xp2 = z0_j + two * δ
        xm2 = z0_j - two * δ
        h1 = xp1 - xm1
        h2 = xp2 - xm2
        isfinite(δ) && δ > zero(T) && isfinite(xp2) && isfinite(xm2) &&
        isfinite(h1) && h1 > zero(T) && isfinite(h2) && h2 > zero(T) ||
            throw(ArgumentError(
                "symplecticity_defect: finite-difference step overflowed or vanished at component $j"))
        w = is_q ? q_work : p_work
        for (z_out, x) in ((zp2, xp2), (zp1, xp1), (zm1, xm1), (zm2, xm2))
            # A step map may update its arguments in place, so every sample starts from the base
            # point.
            copyto!(q_work, qf)
            copyto!(p_work, pf)
            w[idx] = x
            _eval_step_map!(z_out, step_map, q_work, p_work, d)
        end
        for i in 1:n2
            d1 = _scaled_diff(zp1[i], zm1[i], h1)
            d2 = _scaled_diff(zp2[i], zm2[i], h2)
            DPhi[i, j] = d1 + _scaled_diff(d1, d2, three)
        end
    end
    # With `DPhi = [U; L]`, `transpose(DPhi) * J * DPhi = Uᵀ L - Lᵀ U = P - Pᵀ` for `P = Uᵀ L`.
    U_blk = view(DPhi, 1:d, :)
    L_blk = view(DPhi, (d + 1):n2, :)
    P = transpose(U_blk) * L_blk
    defect = zero(T)
    @inbounds for j in 1:n2, i in 1:n2

        j_ij = j == i + d ? one(T) : (i == j + d ? -one(T) : zero(T))
        defect = max(defect, abs((P[i, j] - P[j, i]) - j_ij))
    end
    isfinite(defect) || throw(ArgumentError(
        "symplecticity_defect: the symplectic product DPhi' * J * DPhi overflowed to a non-finite value"))
    det_val, _ = _lu_det(lu(DPhi; check = false))
    det_err = abs(det_val - one(T))
    return (; defect, det_err, DPhi)
end

"""
    symplecticity_defect(step_map, q0, p0; eps_fd = nothing) -> (; defect, det_err, DPhi)

Audit the symplecticity of a one-step canonical map `(q1, p1) = step_map(q, p)` at `(q0, p0)`.

The Jacobian `DPhi` of size `2d × 2d` is evaluated with the 4th-order Richardson central
difference stencil `(-f(+2δ) + 8f(+δ) - 8f(-δ) + f(-2δ)) / (12δ)` using component-scaled step
`δⱼ = h_base * max(1, |z₀ⱼ|)` with default `h_base = eps(T)^(1/5)`. Returns `(; defect, det_err,
DPhi)` in concrete floating element type `T`, where `defect = norm(DPhi' * J * DPhi - J, Inf)` is
the largest absolute entry of the symplectic error matrix for `J = [0 I; -I 0]` and
`det_err = abs(det(DPhi) - 1)`.

Throws `DimensionMismatch` if `q0` and `p0` differ in length or `step_map` returns vectors of the
wrong length, and `ArgumentError` on empty, `Bool`, non-real, or non-finite inputs or outputs, on
non-2-tuple `step_map` results, on non-positive or non-finite `eps_fd` (after conversion to `T`),
or when the symplectic product `DPhi' * J * DPhi` overflows. Every sample starts from `(q0, p0)`,
so a `step_map` may update its arguments in place.
"""
function symplecticity_defect(step_map::F, q0::AbstractVector, p0::AbstractVector;
        eps_fd = nothing) where {F}
    d = length(q0)
    d == length(p0) || throw(DimensionMismatch(
        "symplecticity_defect: q0 has length $d and p0 has length $(length(p0))"))
    d ≥ 1 || throw(ArgumentError("symplecticity_defect: q0 and p0 must be non-empty"))
    T = _audit_float_type("symplecticity_defect", q0, p0)
    return _symplecticity_defect_typed(T, step_map, q0, p0, eps_fd)
end

function _legendre_nondegeneracy_typed(
        ::Type{T}, M::AbstractMatrix, rtol) where {T <: AbstractFloat}
    Mf = _to_finite_matrix(T, "legendre_nondegeneracy", "M", M)
    n = size(Mf, 1)
    rtol_val = _resolve_rtol(T, "legendre_nondegeneracy", rtol, n)
    smin, smax, cnd, smin_scaled, smax_scaled = _scaled_extreme_svdvals!(Mf)
    nondegenerate = !iszero(smax_scaled) && (smin_scaled > rtol_val * smax_scaled)
    return (; smin, smax, cond = cnd, nondegenerate)
end

"""
    legendre_nondegeneracy(M; rtol = nothing) -> (; smin, smax, cond, nondegenerate)

Audit the scale-safe conditioning and nondegeneracy of a square mass or pullback matrix `M`.

Normalises `M` by `maximum(abs, M)` before computing singular values so extreme scales do not
overflow or underflow. Returns `(; smin, smax, cond, nondegenerate)` with `smin`, `smax`, and
`cond` in concrete floating element type `T`, scale-invariant `cond = smax / smin` (`Inf` when
singular or zero), and `nondegenerate = (smin_scaled > rtol * smax_scaled)` with default
`rtol = size(M, 1) * eps(T)`.

Throws `DimensionMismatch` if `M` is not square, and `ArgumentError` if `M` is empty, contains
`Bool`, non-real, or non-finite entries, if the promoted element type is not `Float32` or
`Float64`, or if `rtol` is negative, `Bool`, or non-finite.
"""
function legendre_nondegeneracy(M::AbstractMatrix; rtol = nothing)
    m, n = size(M)
    m == n || throw(DimensionMismatch(
        "legendre_nondegeneracy: M must be square, got size ($m, $n)"))
    n ≥ 1 || throw(ArgumentError("legendre_nondegeneracy: M must be non-empty"))
    T = _check_lapack_eltype(
        "legendre_nondegeneracy", _audit_float_type("legendre_nondegeneracy", M))
    return _legendre_nondegeneracy_typed(T, M, rtol)
end

# Smallest singular value and condition number of the reduced operator
# `transpose(Z_mat) * A_src * Z_mat`, with `A_src` scaled to unit size in place.
function _reduced_saddle_svd!(A_src::Matrix{T}, Z_mat) where {T}
    scale_sub = maximum(abs, A_src)
    if iszero(scale_sub)
        return zero(T), T(Inf)
    end
    A_src ./= scale_sub
    AZ = A_src * Z_mat
    A_red_unit = transpose(Z_mat) * AZ
    smin_red_unit, _, reduced_cond, _, _ = _scaled_extreme_svdvals!(A_red_unit)
    return smin_red_unit * scale_sub, reduced_cond
end

function _saddle_inf_sup_typed(
        ::Type{T}, A::AbstractMatrix, B::AbstractMatrix, rtol) where {T <: AbstractFloat}
    Af = _to_finite_matrix(T, "saddle_inf_sup", "A", A)
    Bf = _to_finite_matrix(T, "saddle_inf_sup", "B", B)
    n = size(Af, 1)
    m = size(Bf, 1)
    rtol_val = _resolve_rtol(T, "saddle_inf_sup", rtol, max(m, n))
    if m == 0
        smin_A, _, cond_A, _, _ = _scaled_extreme_svdvals!(Af)
        return (;
            m,
            n,
            rank_B = 0,
            surjective = true,
            inf_sup = T(Inf),
            null_dim = n,
            reduced_smin = smin_A,
            reduced_cond = cond_A,
            full_smin = smin_A,
            full_cond = cond_A)
    end
    scale_B = maximum(abs, Bf)
    if iszero(scale_B)
        rank_B = 0
        surjective = false
        inf_sup = zero(T)
        null_dim = n
        reduced_smin, _, reduced_cond, _, _ = _scaled_extreme_svdvals(Af)
    else
        # `ker(B)` needs all `n` columns of `V`; a thin SVD gives them when `m > n`.
        F_B = svd!(Bf ./ scale_B; full = m ≤ n)
        sB_scaled = F_B.S
        sB_max = sB_scaled[1]
        rank_B = count(s -> s > rtol_val * sB_max, sB_scaled)
        surjective = (rank_B == m)
        inf_sup = m > n ? zero(T) : sB_scaled[m] * scale_B
        null_dim = n - rank_B
        if null_dim > 0
            # `Zt` is a strided view of `F_B.Vt` so `transpose(Zt)` and `Zt` hit BLAS `gemm!`.
            Zt = view(F_B.Vt, (rank_B + 1):n, :)
            idx = Int[]
            sizehint!(idx, n)
            @inbounds for i in 1:n
                has_nz = false
                for j in 1:null_dim
                    if !iszero(Zt[j, i])
                        has_nz = true
                        break
                    end
                end
                has_nz && push!(idx, i)
            end
            if length(idx) == n
                reduced_smin, reduced_cond = _reduced_saddle_svd!(copy(Af), transpose(Zt))
            else
                n_sub = length(idx)
                Z_sub = Matrix{T}(undef, n_sub, null_dim)
                @inbounds for j in 1:null_dim
                    for ii in 1:n_sub
                        Z_sub[ii, j] = Zt[j, idx[ii]]
                    end
                end
                A_sub = Af[idx, idx]
                reduced_smin, reduced_cond = _reduced_saddle_svd!(A_sub, Z_sub)
            end
        else
            reduced_smin = T(NaN)
            reduced_cond = T(Inf)
        end
    end
    # For `m > n`, `ker(Bᵀ)` is nontrivial, so `[A Bᵀ; B 0]` is singular and is not formed.
    m > n && return (;
        m,
        n,
        rank_B,
        surjective,
        inf_sup,
        null_dim,
        reduced_smin,
        reduced_cond,
        full_smin = zero(T),
        full_cond = T(Inf))
    K = zeros(T, n + m, n + m)
    K[1:n, 1:n] .= Af
    K[1:n, (n + 1):(n + m)] .= transpose(Bf)
    K[(n + 1):(n + m), 1:n] .= Bf
    full_smin, _, full_cond, _, _ = _scaled_extreme_svdvals!(K)
    return (;
        m,
        n,
        rank_B,
        surjective,
        inf_sup,
        null_dim,
        reduced_smin,
        reduced_cond,
        full_smin,
        full_cond)
end

"""
    saddle_inf_sup(A, B; rtol = nothing) -> (; m, n, rank_B, surjective, inf_sup, null_dim, reduced_smin, reduced_cond, full_smin, full_cond)

Audit the Babuška–Brezzi well-posedness of a discrete saddle-point operator `[A B'; B 0]`, where
`A` is `n × n` (`n ≥ 1`) and `B` is `m × n` (`m ≥ 0`).

Determines `rank_B` with the pure relative singular-value threshold `s > rtol * smax(B)` (default
`rtol = max(m, n) * eps(T)`), checks constraint surjectivity (`rank_B == m`), computes the inf-sup
constant `inf_sup` (`Inf` when `m == 0`, `0` when `m > n`, else the `m`-th singular value of `B`),
and evaluates the reduced operator `Z' * A * Z` on `ker(B)` whenever `null_dim = n - rank_B > 0`
(`reduced_smin = NaN`, `reduced_cond = Inf` when `null_dim == 0`). `full_smin` and `full_cond` are
the smallest singular value and the condition number of the full operator; for `m > n` they are `0`
and `Inf`, because `ker(B')` is nontrivial. All floating fields preserve concrete element type `T`.

Throws `DimensionMismatch` if `A` is not square or `size(B, 2) != size(A, 1)`, and `ArgumentError`
if `n == 0`, if `A` or `B` contains `Bool`, non-real, or non-finite entries, if the promoted
element type is not `Float32` or `Float64`, or if `rtol` is negative, `Bool`, or non-finite.
"""
function saddle_inf_sup(A::AbstractMatrix, B::AbstractMatrix; rtol = nothing)
    n1, n2 = size(A)
    n1 == n2 || throw(DimensionMismatch(
        "saddle_inf_sup: A must be square, got size ($n1, $n2)"))
    size(B, 2) == n1 || throw(DimensionMismatch(
        "saddle_inf_sup: B has $(size(B, 2)) columns, expected $n1 to match A"))
    n1 ≥ 1 || throw(ArgumentError("saddle_inf_sup: A must be non-empty"))
    T = _check_lapack_eltype("saddle_inf_sup", _audit_float_type("saddle_inf_sup", A, B))
    return _saddle_inf_sup_typed(T, A, B, rtol)
end

function _normal_manifold_residual_typed(::Type{T}, a_pde::AbstractVector,
        a_curv::AbstractVector, J_u::AbstractMatrix, weights::AbstractVector,
        rtol) where {T <: AbstractFloat}
    ap = _to_finite_vector(T, "normal_manifold_residual", "a_pde", a_pde)
    ac = _to_finite_vector(T, "normal_manifold_residual", "a_curv", a_curv)
    Jf = _to_finite_matrix(T, "normal_manifold_residual", "J_u", J_u)
    wf = _to_finite_vector(T, "normal_manifold_residual", "weights", weights)
    for w in wf
        w > zero(T) || throw(ArgumentError(
            "normal_manifold_residual: weights must be strictly positive after conversion to $T, got $w"))
    end
    N, p = size(Jf)
    rtol_val = _resolve_rtol(T, "normal_manifold_residual", rtol, max(N, p))
    sw_m = Vector{T}(undef, N)
    sw_e = Vector{Int}(undef, N)
    for i in 1:N
        m_i, e_i = frexp(sqrt(wf[i]))
        sw_m[i] = m_i
        sw_e[i] = e_i
    end
    vap_m = Vector{T}(undef, N)
    vap_e = Vector{Int}(undef, N)
    vap_nz = Vector{Bool}(undef, N)
    v_m = Vector{T}(undef, N)
    v_e = Vector{Int}(undef, N)
    v_nz = Vector{Bool}(undef, N)
    has_vap = false
    e_vap_max = 0
    has_v = false
    e_v_max = 0
    for i in 1:N
        mp, ep, nzp = _weighted_split(sw_m[i], sw_e[i], ap[i])
        vap_m[i] = mp
        vap_e[i] = ep
        vap_nz[i] = nzp
        if nzp
            e_vap_max = has_vap ? max(e_vap_max, ep) : ep
            has_vap = true
        end
        # The difference is taken in split form before the weight, so that one rounding of the
        # weighted product cannot cancel it, and opposite signs cannot overflow.
        ma, ea = frexp(ap[i])
        mc, ec = frexp(ac[i])
        md, ed, nzd = _split_diff(ma, ea, !iszero(ap[i]), mc, ec, !iszero(ac[i]))
        mv, ev, nzv = nzd ? _weight_split(sw_m[i], sw_e[i], md, ed) : (zero(T), 0, false)
        v_m[i] = mv
        v_e[i] = ev
        v_nz[i] = nzv
        if nzv
            e_v_max = has_v ? max(e_v_max, ev) : ev
            has_v = true
        end
    end
    v_dir = zeros(T, N)
    if has_v
        for i in 1:N
            v_nz[i] && (v_dir[i] = ldexp(v_m[i], v_e[i] - e_v_max))
        end
    end
    has_J = false
    e_J_max = 0
    @inbounds for j in 1:p
        for i in 1:N
            _, ej, nzj = _weighted_split(sw_m[i], sw_e[i], Jf[i, j])
            if nzj
                e_J_max = has_J ? max(e_J_max, ej) : ej
                has_J = true
            end
        end
    end
    if !has_J
        rank = 0
        r_perp_dir = v_dir
    else
        @inbounds for j in 1:p
            for i in 1:N
                mj, ej, nzj = _weighted_split(sw_m[i], sw_e[i], Jf[i, j])
                Jf[i, j] = nzj ? ldexp(mj, ej - e_J_max) : zero(T)
            end
        end
        F = svd!(Jf)
        smax = F.S[1]
        rank = count(s -> s > rtol_val * smax, F.S)
        if rank == 0 || !has_v
            r_perp_dir = v_dir
        else
            U = view(F.U, :, 1:rank)
            r_perp_dir = v_dir
            coeff = Vector{T}(undef, rank)
            mul!(coeff, transpose(U), r_perp_dir)
            mul!(r_perp_dir, U, coeff, -one(T), one(T))
            # Second projection pass keeps tangent cancellation at machine round-off.
            mul!(coeff, transpose(U), r_perp_dir)
            mul!(r_perp_dir, U, coeff, -one(T), one(T))
        end
    end
    num_dir = has_v ? T(norm(r_perp_dir)) : zero(T)
    numerator = iszero(num_dir) ? zero(T) : ldexp(num_dir, e_v_max)
    if !has_vap
        denominator = zero(T)
        relative = false
        residual = numerator
    else
        vap_dir = zeros(T, N)
        for i in 1:N
            vap_nz[i] && (vap_dir[i] = ldexp(vap_m[i], vap_e[i] - e_vap_max))
        end
        den_dir = T(norm(vap_dir))
        denominator = iszero(den_dir) ? zero(T) : ldexp(den_dir, e_vap_max)
        relative = true
        # The mantissas are divided before the exponents are restored, so that a subnormal
        # `num_dir` does not round the quotient to zero.
        mn, en = frexp(num_dir)
        md, ed = frexp(den_dir)
        residual = iszero(num_dir) ? zero(T) :
                   ldexp(mn / md, en - ed + e_v_max - e_vap_max)
    end
    return (; residual, numerator, denominator, rank, relative)
end

"""
    normal_manifold_residual(a_pde, a_curv, J_u, weights; rtol = nothing) -> (; residual, numerator, denominator, rank, relative)

Compute the reference-free quadrature-weighted normal-manifold residual
`R_⊥ = ‖(I - P_{T_u M})(a_pde - a_curv)‖_{L²_w} / ‖a_pde‖_{L²_w}` via a rank-revealing SVD of
`Diagonal(sqrt.(weights)) * J_u`.

When `‖a_pde‖_{L²_w} == 0`, sets `relative = false` and returns the absolute residual `numerator`
(`0` when both `a_pde` and `a_curv` vanish). All floating fields preserve concrete element type `T`.

Throws `DimensionMismatch` on inconsistent lengths or row counts, and `ArgumentError` on empty
inputs, non-positive or non-finite weights (after conversion to `T`), `Bool`, non-real, or
non-finite entries, a promoted element type other than `Float32` or `Float64`, or invalid `rtol`.
"""
function normal_manifold_residual(a_pde::AbstractVector, a_curv::AbstractVector,
        J_u::AbstractMatrix, weights::AbstractVector; rtol = nothing)
    N = length(a_pde)
    length(a_curv) == N || throw(DimensionMismatch(
        "normal_manifold_residual: a_curv has length $(length(a_curv)), expected $N"))
    size(J_u, 1) == N || throw(DimensionMismatch(
        "normal_manifold_residual: J_u has $(size(J_u, 1)) rows, expected $N"))
    length(weights) == N || throw(DimensionMismatch(
        "normal_manifold_residual: weights has length $(length(weights)), expected $N"))
    N ≥ 1 && size(J_u, 2) ≥ 1 || throw(ArgumentError(
        "normal_manifold_residual: inputs must be non-empty"))
    T = _check_lapack_eltype("normal_manifold_residual",
        _audit_float_type("normal_manifold_residual", a_pde, a_curv, J_u, weights))
    return _normal_manifold_residual_typed(T, a_pde, a_curv, J_u, weights, rtol)
end

function _caustic_margin_typed(::Type{T}, H_G::AbstractMatrix, h) where {T <: AbstractFloat}
    Hf = _to_finite_matrix(T, "caustic_margin", "H_G", H_G)
    h_T = _resolve_positive_step(T, "caustic_margin", "h", h)
    n = size(Hf, 1)
    d = n ÷ 2
    # Form `M_c = I - (h / 2) * J * Hf` in `O(n²)` using `J = [0 I_d; -I_d 0]`.
    # Halving a subnormal step rounds it; such a step times any finite entry stays below 8, so it
    # is halved after the product.
    M_c = Matrix{T}(undef, n, n)
    use_half = h_T ≥ 2 * floatmin(T)
    half_h = use_half ? h_T / T(2) : h_T
    @inbounds for j in 1:n
        for i in 1:d
            v_top = Hf[d + i, j]
            v_bot = -Hf[i, j]
            t_top = use_half ? half_h * v_top : (h_T * v_top) / T(2)
            t_bot = use_half ? half_h * v_bot : (h_T * v_bot) / T(2)
            M_c[i, j] = (i == j ? one(T) : zero(T)) - t_top
            M_c[d + i, j] = (d + i == j ? one(T) : zero(T)) - t_bot
        end
    end
    all(isfinite, M_c) || throw(ArgumentError(
        "caustic_margin: generating-function Jacobian overflowed to non-finite entries"))
    F = lu(M_c; check = false)
    det_margin, det_sign = _lu_det(F)
    isfinite(det_margin) || throw(ArgumentError(
        "caustic_margin: determinant overflowed to a non-finite value"))
    eigs = eigvals(M_c)
    min_real_eig = T(minimum(real, eigs))
    isfinite(min_real_eig) || throw(ArgumentError(
        "caustic_margin: eigenvalues overflowed to non-finite values"))
    smin, _, _, _, _ = _scaled_extreme_svdvals!(M_c)
    caustic_free = (det_sign > zero(T)) && (min_real_eig > zero(T))
    return (; det_margin, min_real_eig, smin, caustic_free)
end

"""
    caustic_margin(H_G, h) -> (; det_margin, min_real_eig, smin, caustic_free)

Audit the generating-function Jacobian `M_c = I_{2d} - (h / 2) * J_{2d} * H_G` for caustic freedom,
where `H_G` is an even-dimensional `2d × 2d` (`d ≥ 1`) Hessian matrix and `h > 0` is the time step.

Returns `(; det_margin, min_real_eig, smin, caustic_free)` in concrete floating element type `T`,
with `det_margin = det(M_c)`, `min_real_eig = minimum(real, eigvals(M_c))`, smallest singular value
`smin`, and `caustic_free = (det(M_c) > 0) && (min_real_eig > 0)`. Checking both signs prevents
even-multiplicity eigenvalue sign flips in higher dimensions from passing as caustic-free. The sign
of `det(M_c)` is tracked separately from its exponent, so a nonsingular `M_c` whose `det_margin`
underflows to zero keeps its sign.

Throws `DimensionMismatch` if `H_G` is not square, and `ArgumentError` if `H_G` is empty, has odd
dimension, contains `Bool`, non-real, or non-finite entries, if the promoted element type is not
`Float32` or `Float64`, if `h` is `Bool`, non-real, non-finite, or non-positive after conversion to
`T`, or if `M_c` overflows.
"""
function caustic_margin(H_G::AbstractMatrix, h)
    m, n = size(H_G)
    m == n || throw(DimensionMismatch(
        "caustic_margin: H_G must be square, got size ($m, $n)"))
    n ≥ 1 || throw(ArgumentError("caustic_margin: H_G must be non-empty"))
    iseven(n) || throw(ArgumentError(
        "caustic_margin: H_G must have even dimension 2d, got $n"))
    T = _check_lapack_eltype("caustic_margin", _audit_float_type("caustic_margin", H_G))
    return _caustic_margin_typed(T, H_G, h)
end

function _gauge_nullity_audit_typed(
        ::Type{T}, J::AbstractMatrix, rtol) where {T <: AbstractFloat}
    Jf = _to_finite_matrix(T, "gauge_nullity_audit", "J", J)
    m, n = size(Jf)
    k = min(m, n)
    rtol_val = _resolve_rtol(T, "gauge_nullity_audit", rtol, max(m, n))
    scale = maximum(abs, Jf)
    if iszero(scale)
        return (;
            rank = 0,
            nullity = n,
            full_column_rank = false,
            cond = T(Inf),
            singular_values = zeros(T, k),
            normalized_spectrum = zeros(T, k))
    end
    Jf ./= scale
    s_scaled = svdvals!(Jf)
    smax_scaled = s_scaled[1]
    singular_values = s_scaled .* scale
    normalized_spectrum = s_scaled ./ smax_scaled
    rank = count(s -> s > rtol_val * smax_scaled, s_scaled)
    nullity = n - rank
    full_column_rank = (rank == n)
    cnd = (full_column_rank && s_scaled[end] > zero(T)) ? smax_scaled / s_scaled[end] :
          T(Inf)
    return (; rank, nullity, full_column_rank, cond = cnd, singular_values,
        normalized_spectrum)
end

"""
    gauge_nullity_audit(J; rtol = nothing) -> (; rank, nullity, full_column_rank, cond, singular_values, normalized_spectrum)

Audit the column rank, gauge nullity, and normalised singular-value spectrum of an `m × n`
parameter Jacobian `J`.

Normalises `J` by `maximum(abs, J)` before computing its singular values so extreme scales do not
overflow or underflow. Returns `(; rank, nullity, full_column_rank, cond, singular_values,
normalized_spectrum)` in concrete floating element type `T`, where `nullity = n - rank`,
`full_column_rank = (rank == n)`, `cond = singular_values[1] / singular_values[end]` when
full column rank and positive (else `Inf`), and `normalized_spectrum = singular_values ./
singular_values[1]` (or zeros when `J == 0`).

Throws `ArgumentError` if `J` is empty, contains `Bool`, non-real, or non-finite entries, if the
promoted element type is not `Float32` or `Float64`, or if `rtol` is negative, `Bool`, or
non-finite.
"""
function gauge_nullity_audit(J::AbstractMatrix; rtol = nothing)
    isempty(J) && throw(ArgumentError("gauge_nullity_audit: J must be non-empty"))
    T = _check_lapack_eltype("gauge_nullity_audit", _audit_float_type("gauge_nullity_audit", J))
    return _gauge_nullity_audit_typed(T, J, rtol)
end

@inline function _pareto_nt_field_static(::Type{NT}, ::Val{K}) where {NT <: NamedTuple, K}
    hasfield(NT, K) || return true
    S = fieldtype(NT, K)
    return S === Nothing || (S <: Real && isconcretetype(S))
end

@inline function _pareto_nt_is_static(::Type{NT}) where {NT <: NamedTuple}
    return isconcretetype(NT) &&
           _pareto_nt_field_static(NT, Val(:dof)) &&
           _pareto_nt_field_static(NT, Val(:error)) &&
           _pareto_nt_field_static(NT, Val(:rel_dE)) &&
           _pareto_nt_field_static(NT, Val(:cond_M)) &&
           _pareto_nt_field_static(NT, Val(:R_perp)) &&
           _pareto_nt_field_static(NT, Val(:symp_defect))
end

@inline function _pareto_nt_key_type(::Type{NT}, ::Val{K}) where {NT <: NamedTuple, K}
    if hasfield(NT, K)
        S = fieldtype(NT, K)
        return (S <: Real && S !== Bool && isconcretetype(S)) ? S : Union{}
    end
    return Union{}
end

@inline function _pareto_nt_float_type(::Type{NT}) where {NT <: NamedTuple}
    R1 = promote_type(
        _pareto_nt_key_type(NT, Val(:dof)),
        _pareto_nt_key_type(NT, Val(:error)),
        _pareto_nt_key_type(NT, Val(:rel_dE))
    )
    R2 = promote_type(
        _pareto_nt_key_type(NT, Val(:cond_M)),
        _pareto_nt_key_type(NT, Val(:R_perp)),
        _pareto_nt_key_type(NT, Val(:symp_defect))
    )
    R = promote_type(R1, R2)
    return R === Union{} ? Float64 : float(R)
end

@inline _record_has(rec::NamedTuple, ::Val{K}, ::String) where {K} = haskey(rec, K)
@inline _record_get(rec::NamedTuple, ::Val{K}, ::String) where {K} = getfield(rec, K)
function _record_has(rec::AbstractDict, ::Val{K}, skey::String) where {K}
    return haskey(rec, skey) || haskey(rec, K)
end
function _record_get(rec::AbstractDict, ::Val{K}, skey::String) where {K}
    return haskey(rec, skey) ? rec[skey] : rec[K]
end

function _pareto_dynamic_float_type(records::AbstractVector)
    Tacc = Union{}
    numeric_keys = ((Val(:dof), "dof"), (Val(:error), "error"), (Val(:rel_dE), "rel_dE"),
        (Val(:cond_M), "cond_M"), (Val(:R_perp), "R_perp"),
        (Val(:symp_defect), "symp_defect"))
    for rec in records
        rec isa Union{NamedTuple, AbstractDict} || throw(ArgumentError(
            "pareto_frontier_summary: each record must be a NamedTuple or AbstractDict, got $(typeof(rec))"))
        for (ksym, kstr) in numeric_keys
            _record_has(rec, ksym, kstr) || continue
            val = _record_get(rec, ksym, kstr)
            val === nothing && continue
            val isa Bool && throw(ArgumentError(
                "pareto_frontier_summary: field $kstr must not be Bool"))
            val isa Real || throw(ArgumentError(
                "pareto_frontier_summary: field $kstr must be real, got $(typeof(val))"))
            Tacc = promote_type(Tacc, typeof(val))
        end
    end
    return Tacc === Union{} ? Float64 : float(Tacc)
end

function _pareto_nonneg_field(::Type{T}, rec, ksym::Val{K}, kstr::String;
        required::Bool) where {T <: AbstractFloat, K}
    if !_record_has(rec, ksym, kstr)
        required && throw(ArgumentError(
            "pareto_frontier_summary: record is missing required key \"$kstr\""))
        return T(NaN)
    end
    val = _record_get(rec, ksym, kstr)
    if val === nothing
        required && throw(ArgumentError(
            "pareto_frontier_summary: required field \"$kstr\" must not be nothing"))
        return T(NaN)
    end
    val isa Bool && throw(ArgumentError(
        "pareto_frontier_summary: field \"$kstr\" must not be Bool"))
    val isa Real || throw(ArgumentError(
        "pareto_frontier_summary: field \"$kstr\" must be real, got $(typeof(val))"))
    v = T(val)
    (val < zero(val) || v < zero(T)) && throw(ArgumentError(
        "pareto_frontier_summary: field \"$kstr\" must be non-negative, got $val"))
    return v
end

function _pareto_sort_key(label, dof, err)
    tier = isfinite(err) ? 0 : (isinf(err) ? 1 : 2)
    err_key = isfinite(err) ? err : zero(err)
    return (dof, tier, err_key, label)
end

function _pareto_summary_typed(::Type{T}, records::AbstractVector) where {T <:
                                                                          AbstractFloat}
    n = length(records)
    RawRow = NamedTuple{(:label, :dof, :error, :rel_dE, :cond_M, :R_perp, :symp_defect),
        Tuple{String, T, T, T, T, T, T}}
    parsed = Vector{RawRow}(undef, n)
    # The input DOFs and errors order and group the rows and decide dominance: two integers can
    # round to one value of `T`.
    dof_keys = Vector{Real}(undef, n)
    err_keys = Vector{Real}(undef, n)
    idx = 1
    for rec in records
        rec isa Union{NamedTuple, AbstractDict} || throw(ArgumentError(
            "pareto_frontier_summary: each record must be a NamedTuple or AbstractDict, got $(typeof(rec))"))
        _record_has(rec, Val(:label), "label") || throw(ArgumentError(
            "pareto_frontier_summary: record is missing required key \"label\""))
        lbl_raw = _record_get(rec, Val(:label), "label")
        lbl_raw isa AbstractString || throw(ArgumentError(
            "pareto_frontier_summary: field \"label\" must be a string, got $(typeof(lbl_raw))"))
        label = String(lbl_raw)
        _record_has(rec, Val(:dof), "dof") || throw(ArgumentError(
            "pareto_frontier_summary: record is missing required key \"dof\""))
        dof_raw = _record_get(rec, Val(:dof), "dof")
        dof_raw isa Bool && throw(ArgumentError(
            "pareto_frontier_summary: field \"dof\" must not be Bool"))
        dof_raw isa Real || throw(ArgumentError(
            "pareto_frontier_summary: field \"dof\" must be a positive finite real, got $(typeof(dof_raw))"))
        dof_val = T(dof_raw)
        isfinite(dof_raw) && dof_raw > zero(dof_raw) && isfinite(dof_val) &&
        dof_val > zero(T) || throw(ArgumentError(
            "pareto_frontier_summary: field \"dof\" must be finite and positive, got $dof_raw"))
        err_val = _pareto_nonneg_field(T, rec, Val(:error), "error"; required = true)
        rel_dE = _pareto_nonneg_field(T, rec, Val(:rel_dE), "rel_dE"; required = false)
        cond_M = _pareto_nonneg_field(T, rec, Val(:cond_M), "cond_M"; required = false)
        R_perp = _pareto_nonneg_field(T, rec, Val(:R_perp), "R_perp"; required = false)
        symp_defect = _pareto_nonneg_field(
            T, rec, Val(:symp_defect), "symp_defect"; required = false)
        parsed[idx] = (label = label, dof = dof_val, error = err_val, rel_dE = rel_dE,
            cond_M = cond_M, R_perp = R_perp, symp_defect = symp_defect)
        dof_keys[idx] = dof_raw
        err_keys[idx] = _record_get(rec, Val(:error), "error")
        idx += 1
    end
    perm = sortperm([_pareto_sort_key(parsed[k].label, dof_keys[k], err_keys[k])
                     for k in 1:n])
    sorted = parsed[perm]
    sorted_dofs = dof_keys[perm]
    sorted_errs = err_keys[perm]
    Row = NamedTuple{
        (:label, :dof, :error, :rel_dE, :cond_M, :R_perp, :symp_defect, :on_frontier),
        Tuple{String, T, T, T, T, T, T, Bool}}
    rows = Vector{Row}(undef, n)
    frontier_indices = Int[]
    min_err_prev_dof = T(Inf)
    i = 1
    while i ≤ n
        d_cur = sorted_dofs[i]
        j = i
        min_err_cur = T(Inf)
        while j ≤ n && sorted_dofs[j] == d_cur
            ej = sorted_errs[j]
            if isfinite(ej) && ej < min_err_cur
                min_err_cur = ej
            end
            j += 1
        end
        for k in i:(j - 1)
            rk = sorted[k]
            ek = sorted_errs[k]
            on_f = isfinite(ek) && (ek < min_err_prev_dof) && (ek == min_err_cur)
            rows[k] = (
                label = rk.label, dof = rk.dof, error = rk.error, rel_dE = rk.rel_dE,
                cond_M = rk.cond_M, R_perp = rk.R_perp, symp_defect = rk.symp_defect,
                on_frontier = on_f)
            on_f && push!(frontier_indices, k)
        end
        if min_err_cur < min_err_prev_dof
            min_err_prev_dof = min_err_cur
        end
        i = j
    end
    return (; rows, frontier_indices)
end

"""
    pareto_frontier_summary(records) -> (; rows, frontier_indices)

Assemble and sort a 3-axis Pareto comparison table from a non-empty vector of `NamedTuple` or
`AbstractDict` run records.

Each record must carry `label` (string), `dof` (positive finite real or integer), and `error`
(non-negative real, `Inf`, or `NaN`), and may carry `rel_dE`, `cond_M`, `R_perp`, and
`symp_defect` (defaulting to `T(NaN)`). Preserves `Float32` without upcasting when all floating
fields are `Float32`. Sorts `rows` deterministically by `(dof, error, label)` with non-finite
`error` entries ordered after finite values, and sets `on_frontier = true` iff the row has finite
`error` and is not Pareto-dominated on `(dof, error)` by any other finite row. The ordering and the
dominance compare the input `dof` and `error` values, so two DOF counts or two errors that round to
one value of `T` stay distinct.

Throws `ArgumentError` if `records` is empty, if any element is neither a `NamedTuple` nor an
`AbstractDict`, if a required key is missing, or if any field has an invalid type or sign.
"""
function pareto_frontier_summary(records::AbstractVector{NT}) where {NT <: NamedTuple}
    isempty(records) && throw(ArgumentError(
        "pareto_frontier_summary: records must be non-empty"))
    T = _pareto_nt_is_static(NT) ? _pareto_nt_float_type(NT) :
        _pareto_dynamic_float_type(records)
    return _pareto_summary_typed(T, records)
end

function pareto_frontier_summary(records::AbstractVector)
    isempty(records) && throw(ArgumentError(
        "pareto_frontier_summary: records must be non-empty"))
    T = _pareto_dynamic_float_type(records)
    return _pareto_summary_typed(T, records)
end

# ---- First-order multisymplectic local conservation-law diagnostics ----------

function _check_ms_diag_vector(
        fn::AbstractString, name::AbstractString, v::AbstractVector, n::Int)
    Base.require_one_based_indexing(v)
    T = _audit_raw_eltype(fn, v)
    length(v) == n || throw(DimensionMismatch(
        "$fn: $name has length $(length(v)), expected $n"))
    for x in v
        isfinite(x) || throw(ArgumentError(
            "$fn: $name must contain only finite entries"))
    end
    return T === Union{} ? Float64 : float(T)
end

function _check_ms_diag_scalar(fn::AbstractString, name::AbstractString, x)
    x isa Bool && throw(ArgumentError("$fn: $name must not be Bool"))
    x isa Real || throw(ArgumentError("$fn: $name must be a real number, got $(typeof(x))"))
    isfinite(x) || throw(ArgumentError("$fn: $name must be finite, got $x"))
    return float(typeof(x))
end

function _ms_bilinear_form(
        ::Type{T}, M::AbstractMatrix, u::AbstractVector, v::AbstractVector) where {T}
    n = size(M, 1)
    s = zero(T)
    for j in 1:n
        vj = convert(T, v[j])
        acc = zero(T)
        for i in 1:n
            acc += convert(T, u[i]) * convert(T, M[i, j])
        end
        s += acc * vj
    end
    return s
end

@inline _ms_elem_mag(x::AbstractFloat) = abs(x)
@inline _ms_elem_mag(x::Real) = abs(float(x))
@inline function _ms_elem_mag(d::Dual)
    m = _ms_elem_mag(value(d))
    for p in dual_partials(d).values
        mp = _ms_elem_mag(p)
        if mp > m || !isfinite(mp)
            m = mp
        end
    end
    return m
end

@inline _ms_ldexp(x::AbstractFloat, k::Int) = ldexp(x, k)
@inline _ms_ldexp(x::Real, k::Int) = ldexp(float(x), k)
@inline function _ms_ldexp(d::Dual{Tg}, k::Int) where {Tg}
    return Dual{Tg}(_ms_ldexp(value(d), k),
        map(p -> _ms_ldexp(p, k), dual_partials(d).values)...)
end

function _ms_half_bilinear_form(
        ::Type{T}, M::AbstractMatrix, u::AbstractVector, v::AbstractVector) where {T}
    n = size(M, 1)
    n == 0 && return zero(T)
    has_term = false
    e_max = typemin(Int)
    for j in 1:n
        vj = convert(T, v[j])
        mv = _ms_elem_mag(vj)
        if !isfinite(mv)
            return _ms_ldexp(_ms_bilinear_form(T, M, u, v), -1)
        end
        iszero(mv) && continue
        ev = exponent(mv)
        for i in 1:n
            Mij = convert(T, M[i, j])
            mM = _ms_elem_mag(Mij)
            if !isfinite(mM)
                return _ms_ldexp(_ms_bilinear_form(T, M, u, v), -1)
            end
            iszero(mM) && continue
            ui = convert(T, u[i])
            mu = _ms_elem_mag(ui)
            if !isfinite(mu)
                return _ms_ldexp(_ms_bilinear_form(T, M, u, v), -1)
            end
            iszero(mu) && continue
            e_ij = exponent(mu) + exponent(mM) + ev - 1
            if !has_term || e_ij > e_max
                e_max = e_ij
                has_term = true
            end
        end
    end
    has_term || return zero(T)
    s = zero(T)
    for j in 1:n
        vj = convert(T, v[j])
        mv = _ms_elem_mag(vj)
        iszero(mv) && continue
        ev = exponent(mv)
        vj_s = _ms_ldexp(vj, -ev)
        for i in 1:n
            Mij = convert(T, M[i, j])
            mM = _ms_elem_mag(Mij)
            iszero(mM) && continue
            ui = convert(T, u[i])
            mu = _ms_elem_mag(ui)
            iszero(mu) && continue
            eM = exponent(mM)
            eu = exponent(mu)
            e_ij = eu + eM + ev - 1
            term_s = (_ms_ldexp(ui, -eu) * _ms_ldexp(Mij, -eM)) * vj_s
            s += _ms_ldexp(term_s, e_ij - e_max)
        end
    end
    return _ms_ldexp(s, e_max)
end

"""
    multisymplectic_two_forms(problem::MultisymplecticPDEProblem, U, V) -> (; ω, κ)

Evaluate the multisymplectic pre-symplectic 2-forms on two tangent state vectors `U, V ∈ ℝⁿ`:

```math
\\omega(U, V) = U^\\top K V, \\qquad \\kappa(U, V) = U^\\top L V.
```

For solutions `U, V` of the variational equation `K U_t + L U_x = ∇²S(z) U`, these satisfy the
local multisymplectic conservation law `∂_t ω + ∂_x κ = 0`. Preserves element type (`Float32`,
`Float64`, `BigFloat`, `ForwardDiff.Dual`).

Throws `DimensionMismatch` if `length(U) != state_dim(problem)` or `length(V) != state_dim(problem)`,
and `ArgumentError` on non-1-based indexing or `Bool`, non-real, or non-finite entries.
"""
function multisymplectic_two_forms(problem::MultisymplecticPDEProblem{TP},
        U::AbstractVector, V::AbstractVector) where {TP}
    n = state_dim(problem)
    Tu = _check_ms_diag_vector("multisymplectic_two_forms", "U", U, n)
    Tv = _check_ms_diag_vector("multisymplectic_two_forms", "V", V, n)
    T = promote_type(TP, Tu, Tv)
    ω = _ms_bilinear_form(T, problem.K, U, V)
    κ = _ms_bilinear_form(T, problem.L, U, V)
    return (ω = ω, κ = κ)
end

"""
    multisymplectic_energy_density(problem::MultisymplecticPDEProblem, z, z_x;
                                   params = parameters(problem))

Evaluate the local multisymplectic energy density

```math
E(z, z_x) = S(z) - \\tfrac{1}{2} z^\\top L z_x,
```

which satisfies the local energy conservation law `∂_t E + ∂_x F = 0` together with
[`multisymplectic_energy_flux`](@ref). On a periodic domain, `∫ E dx` equals the Lagrangian total
energy `∫ (v ⋅ ∂L/∂v - L) dx` after integration by parts.

Throws `DimensionMismatch` on wrong vector lengths and `ArgumentError` on non-1-based indexing or
`Bool`, non-real, or non-finite entries.
"""
function multisymplectic_energy_density(problem::MultisymplecticPDEProblem{TP},
        z::AbstractVector, z_x::AbstractVector;
        params = parameters(problem)) where {TP}
    n = state_dim(problem)
    Tz = _check_ms_diag_vector("multisymplectic_energy_density", "z", z, n)
    Tzx = _check_ms_diag_vector("multisymplectic_energy_density", "z_x", z_x, n)
    S_val = problem.hamiltonian(z, params)
    T = promote_type(TP, Tz, Tzx, typeof(S_val))
    return convert(T, S_val) - _ms_half_bilinear_form(T, problem.L, z, z_x)
end

"""
    multisymplectic_energy_flux(problem::MultisymplecticPDEProblem, z, z_t)

Evaluate the local multisymplectic energy flux

```math
F(z, z_t) = \\tfrac{1}{2} z^\\top L z_t,
```

which satisfies the local energy conservation law `∂_t E + ∂_x F = 0` together with
[`multisymplectic_energy_density`](@ref).

Throws `DimensionMismatch` on wrong vector lengths and `ArgumentError` on non-1-based indexing or
`Bool`, non-real, or non-finite entries.
"""
function multisymplectic_energy_flux(problem::MultisymplecticPDEProblem{TP},
        z::AbstractVector, z_t::AbstractVector) where {TP}
    n = state_dim(problem)
    Tz = _check_ms_diag_vector("multisymplectic_energy_flux", "z", z, n)
    Tzt = _check_ms_diag_vector("multisymplectic_energy_flux", "z_t", z_t, n)
    T = promote_type(TP, Tz, Tzt)
    return _ms_half_bilinear_form(T, problem.L, z, z_t)
end

"""
    multisymplectic_momentum_density(problem::MultisymplecticPDEProblem, z, z_x)

Evaluate the local multisymplectic momentum density

```math
I(z, z_x) = \\tfrac{1}{2} z^\\top K z_x,
```

which satisfies the local momentum conservation law `∂_t I + ∂_x G = 0` together with
[`multisymplectic_momentum_flux`](@ref) whenever `S(z)` is spatially autonomous (`∂S/∂x = 0`).

Throws `DimensionMismatch` on wrong vector lengths and `ArgumentError` on non-1-based indexing or
`Bool`, non-real, or non-finite entries.
"""
function multisymplectic_momentum_density(problem::MultisymplecticPDEProblem{TP},
        z::AbstractVector, z_x::AbstractVector) where {TP}
    n = state_dim(problem)
    Tz = _check_ms_diag_vector("multisymplectic_momentum_density", "z", z, n)
    Tzx = _check_ms_diag_vector("multisymplectic_momentum_density", "z_x", z_x, n)
    T = promote_type(TP, Tz, Tzx)
    return _ms_half_bilinear_form(T, problem.K, z, z_x)
end

"""
    multisymplectic_momentum_flux(problem::MultisymplecticPDEProblem, z, z_t;
                                  params = parameters(problem))

Evaluate the local multisymplectic momentum flux

```math
G(z, z_t) = S(z) - \\tfrac{1}{2} z^\\top K z_t,
```

which satisfies the local momentum conservation law `∂_t I + ∂_x G = 0` together with
[`multisymplectic_momentum_density`](@ref) whenever `S(z)` is spatially autonomous (`∂S/∂x = 0`).

Throws `DimensionMismatch` on wrong vector lengths and `ArgumentError` on non-1-based indexing or
`Bool`, non-real, or non-finite entries.
"""
function multisymplectic_momentum_flux(problem::MultisymplecticPDEProblem{TP},
        z::AbstractVector, z_t::AbstractVector;
        params = parameters(problem)) where {TP}
    n = state_dim(problem)
    Tz = _check_ms_diag_vector("multisymplectic_momentum_flux", "z", z, n)
    Tzt = _check_ms_diag_vector("multisymplectic_momentum_flux", "z_t", z_t, n)
    S_val = problem.hamiltonian(z, params)
    T = promote_type(TP, Tz, Tzt, typeof(S_val))
    return convert(T, S_val) - _ms_half_bilinear_form(T, problem.K, z, z_t)
end

"""
    local_conservation_residuals(problem::MultisymplecticPDEProblem, z_fn, t, x;
                                 U_fn = nothing, V_fn = nothing,
                                 params = parameters(problem)) -> (; energy, momentum, symplectic)
    local_conservation_residuals(problem::MultisymplecticPDEProblem, z, z_t, z_x, z_tx;
                                 U = nothing, U_t = nothing, U_x = nothing,
                                 V = nothing, V_t = nothing, V_x = nothing,
                                 params = parameters(problem)) -> (; energy, momentum, symplectic)

Evaluate the three local multisymplectic conservation-law residuals at a space-time point:

- `energy = ∂_t E + ∂_x F` (local energy law),
- `momentum = ∂_t I + ∂_x G` (local momentum law; holds for spatially autonomous `S(z)` with
  `∂S/∂x = 0`),
- `symplectic = ∂_t ω + ∂_x κ` (local multisymplectic 2-form law, or `nothing` when no tangent
  pair `(U, V)` is provided).

Differentiates [`multisymplectic_energy_density`](@ref), [`multisymplectic_energy_flux`](@ref),
[`multisymplectic_momentum_density`](@ref), [`multisymplectic_momentum_flux`](@ref), and
[`multisymplectic_two_forms`](@ref) directly using forward-mode automatic differentiation so that
all element types (`Float32`, `Float64`, `BigFloat`) are preserved without silent upcast.

Throws `ArgumentError` if only one of the tangent arguments is provided or if any input is `Bool`,
non-real, non-finite, or non-1-based, and `DimensionMismatch` on wrong state lengths.
"""
function local_conservation_residuals(problem::MultisymplecticPDEProblem,
        z::AbstractVector, z_t::AbstractVector, z_x::AbstractVector,
        z_tx::AbstractVector;
        U = nothing, U_t = nothing, U_x = nothing,
        V = nothing, V_t = nothing, V_x = nothing,
        params = parameters(problem))
    n = state_dim(problem)
    Tz = _check_ms_diag_vector("local_conservation_residuals", "z", z, n)
    Tzt = _check_ms_diag_vector("local_conservation_residuals", "z_t", z_t, n)
    Tzx = _check_ms_diag_vector("local_conservation_residuals", "z_x", z_x, n)
    Tztx = _check_ms_diag_vector("local_conservation_residuals", "z_tx", z_tx, n)
    T = promote_type(datatype(problem), Tz, Tzt, Tzx, Tztx)

    zt_dual = [Dual(convert(T, z[i]), convert(T, z_t[i])) for i in 1:n]
    zx_t_dual = [Dual(convert(T, z_x[i]), convert(T, z_tx[i])) for i in 1:n]
    zx_dual = [Dual(convert(T, z[i]), convert(T, z_x[i])) for i in 1:n]
    zt_x_dual = [Dual(convert(T, z_t[i]), convert(T, z_tx[i])) for i in 1:n]

    dE_dt = dual_partials(
        multisymplectic_energy_density(problem, zt_dual, zx_t_dual; params = params), 1)
    dF_dx = dual_partials(
        multisymplectic_energy_flux(problem, zx_dual, zt_x_dual), 1)
    dI_dt = dual_partials(
        multisymplectic_momentum_density(problem, zt_dual, zx_t_dual), 1)
    dG_dx = dual_partials(
        multisymplectic_momentum_flux(problem, zx_dual, zt_x_dual; params = params), 1)

    has_u = (U !== nothing) || (U_t !== nothing) || (U_x !== nothing)
    has_v = (V !== nothing) || (V_t !== nothing) || (V_x !== nothing)
    symp = if !has_u && !has_v
        nothing
    else
        (U !== nothing && U_t !== nothing && U_x !== nothing &&
         V !== nothing && V_t !== nothing && V_x !== nothing) || throw(ArgumentError(
            "local_conservation_residuals: provide both full tangent tuples (U, U_t, U_x) and (V, V_t, V_x), or neither"))
        Tu = _check_ms_diag_vector("local_conservation_residuals", "U", U, n)
        Tut = _check_ms_diag_vector("local_conservation_residuals", "U_t", U_t, n)
        Tux = _check_ms_diag_vector("local_conservation_residuals", "U_x", U_x, n)
        Tv = _check_ms_diag_vector("local_conservation_residuals", "V", V, n)
        Tvt = _check_ms_diag_vector("local_conservation_residuals", "V_t", V_t, n)
        Tvx = _check_ms_diag_vector("local_conservation_residuals", "V_x", V_x, n)
        Ts = promote_type(T, Tu, Tut, Tux, Tv, Tvt, Tvx)
        Ut_dual = [Dual(convert(Ts, U[i]), convert(Ts, U_t[i])) for i in 1:n]
        Vt_dual = [Dual(convert(Ts, V[i]), convert(Ts, V_t[i])) for i in 1:n]
        Ux_dual = [Dual(convert(Ts, U[i]), convert(Ts, U_x[i])) for i in 1:n]
        Vx_dual = [Dual(convert(Ts, V[i]), convert(Ts, V_x[i])) for i in 1:n]
        dω_dt = dual_partials(
            multisymplectic_two_forms(problem, Ut_dual, Vt_dual).ω, 1)
        dκ_dx = dual_partials(
            multisymplectic_two_forms(problem, Ux_dual, Vx_dual).κ, 1)
        dω_dt + dκ_dx
    end

    return (energy = dE_dt + dF_dx, momentum = dI_dt + dG_dx, symplectic = symp)
end

@inline _ms_extract_partial(::Type{TT}, y::Real) where {TT} = dual_partials(TT, y, 1)
@inline function _ms_extract_partial(::Type{TT}, y::AbstractVector) where {TT}
    return [dual_partials(TT, yi, 1) for yi in y]
end

@inline function _ms_fd_derivative(f::F, x::X) where {F, X}
    TT = typeof(Tag(f, X))
    return _ms_extract_partial(TT, f(Dual{TT}(x, one(x))))
end

function local_conservation_residuals(problem::MultisymplecticPDEProblem, z_fn, t, x;
        U_fn = nothing, V_fn = nothing, params = parameters(problem))
    Tt = _check_ms_diag_scalar("local_conservation_residuals", "t", t)
    Tx = _check_ms_diag_scalar("local_conservation_residuals", "x", x)
    (U_fn === nothing) == (V_fn === nothing) || throw(ArgumentError(
        "local_conservation_residuals: provide both U_fn and V_fn, or neither"))
    T = promote_type(datatype(problem), Tt, Tx)
    tT = convert(T, t)
    xT = convert(T, x)

    z_x_at = (τ, ξ) -> _ms_fd_derivative(s -> z_fn(τ, s, params), ξ)
    z_t_at = (τ, ξ) -> _ms_fd_derivative(s -> z_fn(s, ξ, params), τ)

    dE_dt = _ms_fd_derivative(
        τ -> multisymplectic_energy_density(problem,
            z_fn(τ, xT, params), z_x_at(τ, xT);
            params = _ms_point_parameters(params, xT)),
        tT)
    dF_dx = _ms_fd_derivative(
        ξ -> multisymplectic_energy_flux(problem,
            z_fn(tT, ξ, params), z_t_at(tT, ξ)),
        xT)
    dI_dt = _ms_fd_derivative(
        τ -> multisymplectic_momentum_density(problem,
            z_fn(τ, xT, params), z_x_at(τ, xT)),
        tT)
    dG_dx = _ms_fd_derivative(
        ξ -> multisymplectic_momentum_flux(problem,
            z_fn(tT, ξ, params), z_t_at(tT, ξ);
            params = _ms_point_parameters(params, ξ)),
        xT)

    symp = if U_fn === nothing
        nothing
    else
        dω_dt = _ms_fd_derivative(
            τ -> multisymplectic_two_forms(problem,
                U_fn(τ, xT, params), V_fn(τ, xT, params)).ω,
            tT)
        dκ_dx = _ms_fd_derivative(
            ξ -> multisymplectic_two_forms(problem,
                U_fn(tT, ξ, params), V_fn(tT, ξ, params)).κ,
            xT)
        dω_dt + dκ_dx
    end

    return (energy = dE_dt + dF_dx, momentum = dI_dt + dG_dx, symplectic = symp)
end

# ---- First-order multisymplectic run diagnostics -----------------------------

# Refuse a `raw` that is not a one-based vector of `ntotal` real numbers, each finite in the type `S`.
# `S = Real` tests each entry in its own type.
function _check_ms_diag_entries(::Type{S}, fn::AbstractString, label::AbstractString,
        raw, ntotal::Int) where {S <: Real}
    raw isa AbstractVector || throw(ArgumentError(
        "$fn: $label must be an AbstractVector, got $(typeof(raw))"))
    Base.require_one_based_indexing(raw)
    _audit_raw_eltype(fn, raw)
    length(raw) == ntotal || throw(DimensionMismatch(
        "$fn: $label has length $(length(raw)), expected $ntotal"))
    for x in raw
        x isa Dual && throw(ArgumentError("$fn: $label must not contain Dual entries"))
        isfinite(convert(S, x)) ||
            throw(ArgumentError("$fn: $label contains non-finite values"))
    end
    return nothing
end

function _extract_ms_diag_vector(::Type{T}, fn::AbstractString, label::AbstractString,
        raw, ntotal::Int) where {T <: AbstractFloat}
    _check_ms_diag_entries(T, fn, label, raw, ntotal)
    return convert(Vector{T}, raw)
end

function _extract_ms_trace_z(::Type{T}, fn::AbstractString, trace, step::Int,
        ntotal::Int) where {T <: AbstractFloat}
    trace === nothing && throw(ArgumentError("$fn: trace at step $step is nothing"))
    raw = if trace isa NamedTuple
        hasfield(typeof(trace), :z) || throw(ArgumentError(
            "$fn: trace at step $step must carry field z"))
        getfield(trace, :z)
    elseif trace isa AbstractVector
        trace
    else
        throw(ArgumentError(
            "$fn: trace at step $step must be an AbstractVector or NamedTuple with field z, got $(typeof(trace))"))
    end
    return _extract_ms_diag_vector(T, fn, "trace at step $step", raw, ntotal)
end

function _check_ms_diag_time(::Type{T}, fn::AbstractString, tval,
        step::Int) where {T <: AbstractFloat}
    tval isa Bool && throw(ArgumentError("$fn: time at step $step must not be Bool"))
    tval isa Dual && throw(ArgumentError("$fn: time at step $step must not be Dual"))
    tval isa Real || throw(ArgumentError(
        "$fn: time at step $step must be a real number, got $(typeof(tval))"))
    isfinite(tval) || throw(ArgumentError(
        "$fn: time at step $step must be finite, got $tval"))
    t = convert(T, tval)
    isfinite(t) || throw(ArgumentError(
        "$fn: time at step $step must be finite, got $tval"))
    return t
end

"""
    solution_data(problem::MultisymplecticPDEProblem{T}, result) -> (t, x, u)

Extract the step times `t` (`0:steps`), spatial grid `x`, and primary field matrices `u[1:D]` of
size `(steps + 1) × nx` in native precision `T` from a [`MultisymplecticPDEProblem`](@ref) run.

A run that stopped early ends at `steps = min(ntime(result.solution), length(result.traces))`.
Validates 1-based indexing, exact state lengths `state_dim(problem) * nx`, and finite real entries,
throwing `DimensionMismatch` on wrong state lengths and `ArgumentError` on invalid indexing, types,
or non-finite values.
"""
function solution_data(problem::MultisymplecticPDEProblem{T}, result) where {T}
    D = problem.D
    n = state_dim(problem)
    D ≤ n || throw(ArgumentError(
        "solution_data: problem.D ($D) exceeds state_dim ($n)"))
    solution = result.solution
    x = collect(xgrid(problem))
    nx = length(x)
    ntotal = n * nx
    Base.require_one_based_indexing(result.traces)
    steps = min(ntime(solution), length(result.traces))
    t = Vector{T}(undef, steps + 1)
    u = [Matrix{T}(undef, steps + 1, nx) for _ in 1:D]
    for step in 0:steps
        t[step + 1] = _check_ms_diag_time(T, "solution_data", solution.t[step], step)
        state = _extract_ms_diag_vector(
            T, "solution_data", "state at step $step", solution.z[step], ntotal)
        row = step + 1
        for d in 1:D
            ud = u[d]
            off = (d - 1) * nx
            @inbounds for j in 1:nx
                ud[row, j] = state[off + j]
            end
        end
    end
    return t, x, u
end

"""
    solution_error(problem::MultisymplecticPDEProblem{T}, result; components = :field) -> Union{Vector{T}, Nothing}

Maximum-norm error per stored step of a [`MultisymplecticPDEProblem`](@ref) run against
`problem.solutions`, returning `nothing` when `problem.solutions === nothing`.

When `components === :field` (default), compares only the primary field entries `1:(D * nx)` for an
apples-to-apples comparison with [`LagrangianPDEProblem`](@ref). When `components === :all`,
compares the full multisymplectic state `z` across `1:(state_dim(problem) * nx)`.

Throws `ArgumentError` for any `components` value other than `:field` or `:all`, or for non-1-based,
non-real/`Bool`/`Dual`, or non-finite states or times; throws `DimensionMismatch` on wrong state
lengths.
"""
function solution_error(problem::MultisymplecticPDEProblem{T}, result;
        components = :field) where {T}
    (components === :field || components === :all) || throw(ArgumentError(
        "solution_error: components must be :field or :all, got $(repr(components))"))
    problem.solutions === nothing && return nothing
    D = problem.D
    n = state_dim(problem)
    D ≤ n || throw(ArgumentError(
        "solution_error: problem.D ($D) exceeds state_dim ($n)"))
    solution = result.solution
    nodes = collect(xgrid(problem))
    nx = length(nodes)
    ntotal = n * nx
    Base.require_one_based_indexing(result.traces)
    steps = min(ntime(solution), length(result.traces))
    ncomp = components === :field ? D * nx : ntotal
    errors = Vector{T}(undef, steps)
    for step in 1:steps
        tn = _check_ms_diag_time(T, "solution_error", solution.t[step], step)
        state = _extract_ms_diag_vector(
            T, "solution_error", "state at step $step", solution.z[step], ntotal)
        closed = _extract_ms_diag_vector(
            T, "solution_error", "exact solution at step $step",
            problem.solutions(tn, nodes, problem.params), ntotal)
        worst = zero(T)
        @inbounds for i in 1:ncomp
            worst = max(worst, abs(state[i] - closed[i]))
        end
        errors[step] = worst
    end
    return errors
end

function _ms_periodic_totals(problem::MultisymplecticPDEProblem{T}, traces,
        fn::AbstractString, kind::Symbol) where {T}
    is_periodic(problem) || throw(ArgumentError(
        "$fn: only periodic MultisymplecticPDEProblem is supported, got bc = :$(problem.bc)"))
    Base.require_one_based_indexing(traces)
    isempty(traces) && throw(ArgumentError("$fn: traces must be non-empty"))
    grid = xgrid(problem)
    N = length(grid)
    n = state_dim(problem)
    ntotal = N * n
    Δx = (xspan(problem)[2] - xspan(problem)[1]) / T(N)
    two_dx = T(2) * Δx
    totals = Vector{T}(undef, length(traces))
    zj = Vector{T}(undef, n)
    zxj = Vector{T}(undef, n)
    for m in eachindex(traces)
        z = _extract_ms_trace_z(T, fn, traces[m], m, ntotal)
        acc = zero(T)
        for j in 1:N
            jp = j == N ? 1 : j + 1
            jm = j == 1 ? N : j - 1
            zx_finite = true
            @inbounds for k in 1:n
                off = (k - 1) * N
                zj[k] = z[off + j]
                zxk = _scaled_diff(z[off + jp], z[off + jm], two_dx)
                zxj[k] = zxk
                isfinite(zxk) || (zx_finite = false)
            end
            if zx_finite
                dens = kind === :energy ?
                       multisymplectic_energy_density(problem, zj, zxj;
                    params = _ms_point_parameters(problem.params, grid[j])) :
                       multisymplectic_momentum_density(problem, zj, zxj)
                acc += Δx * convert(T, dens)
            else
                @inbounds for k in 1:n
                    off = (k - 1) * N
                    zxj[k] = z[off + jp] / T(2) - z[off + jm] / T(2)
                end
                term = if kind === :energy
                    p_j = _ms_point_parameters(problem.params, grid[j])
                    Δx * convert(T, problem.hamiltonian(zj, p_j)) -
                    _ms_half_bilinear_form(T, problem.L, zj, zxj)
                else
                    _ms_half_bilinear_form(T, problem.K, zj, zxj)
                end
                acc += term
            end
        end
        totals[m] = acc
    end
    return totals
end

function _ms_relative_drift(totals::Vector{T}, floor::T) where {T <: AbstractFloat}
    t1 = totals[1]
    isfinite(t1) || return fill(T(NaN), length(totals))
    denom = max(abs(t1), floor)
    out = Vector{T}(undef, length(totals))
    out[1] = zero(T)
    for m in 2:length(totals)
        diff = totals[m] - t1
        out[m] = isfinite(diff) ? abs(diff) / denom :
                 abs(totals[m] / denom - t1 / denom)
    end
    return out
end

"""
    energy_error(problem::MultisymplecticPDEProblem{T}, method::SpaceTimeMethod, traces) -> Vector{T}

Relative global energy drift `|H_n - H_1| / max(|H_1|, eps(T))` (`first == zero(T)` when `H_1` is
finite, or `T(NaN)` throughout when `H_1` overflows to non-finite) of a periodic
[`MultisymplecticPDEProblem`](@ref) run, where `H_n` integrates
[`multisymplectic_energy_density`](@ref) over `xgrid(problem)` using central periodic finite
differences for `z_x` and uniform cell width `Δx`.

Throws `ArgumentError` on non-periodic problems, empty or non-1-based `traces`, missing/malformed
traces, or `Bool`/`Dual`/non-real/non-finite entries; throws `DimensionMismatch` on wrong trace
lengths.
"""
function energy_error(problem::MultisymplecticPDEProblem{T}, ::SpaceTimeMethod,
        traces) where {T}
    energies = _ms_periodic_totals(problem, traces, "energy_error", :energy)
    return _ms_relative_drift(energies, eps(T))
end

"""
    momentum_error(problem::MultisymplecticPDEProblem{T}, method::SpaceTimeMethod, traces) -> Vector{T}

Global momentum drift `|P_n - P_1| / max(|P_1|, one(T))` (`first == zero(T)` when `P_1` is finite,
or `T(NaN)` throughout when `P_1` overflows to non-finite) of a periodic
[`MultisymplecticPDEProblem`](@ref) run, where `P_n` integrates
[`multisymplectic_momentum_density`](@ref) over `xgrid(problem)` using central periodic finite
differences for `z_x` and uniform cell width `Δx`.

Using `max(|P_1|, one(T))` as the scale denominator keeps standing waves (whose initial momentum
`P_1` vanishes to round-off) from amplifying round-off noise into an `O(1)` ratio while still
reporting relative drift whenever `|P_1| ≥ 1`.

Throws `ArgumentError` on non-periodic problems, empty or non-1-based `traces`, missing/malformed
traces, or `Bool`/`Dual`/non-real/non-finite entries; throws `DimensionMismatch` on wrong trace
lengths.
"""
function momentum_error(problem::MultisymplecticPDEProblem{T}, ::SpaceTimeMethod,
        traces) where {T}
    momenta = _ms_periodic_totals(problem, traces, "momentum_error", :momentum)
    return _ms_relative_drift(momenta, one(T))
end

function _has_ms_hamiltonian_rotation_symmetry(problem::MultisymplecticPDEProblem{T},
        z_probe::Vector{T}, z_rots::Tuple{Vector{T}, Vector{T}}, params) where {T}
    s0 = convert(T, problem.hamiltonian(z_probe, params))
    isfinite(s0) || return false
    scale_s = max(one(T), abs(s0))
    for z_rot in z_rots
        s1 = convert(T, problem.hamiltonian(z_rot, params))
        isfinite(s1) || return false
        diff_s = s1 - s0
        rel_s = isfinite(diff_s) ? abs(diff_s) / scale_s :
                abs(s1 / scale_s - s0 / scale_s)
        rel_s ≤ 64 * eps(T) || return false
    end
    return true
end

function _has_ms_rotation_symmetry(problem::MultisymplecticPDEProblem{T}) where {T}
    (problem.D == 2 && state_dim(problem) == 6) || return false
    K = problem.K
    tol_K = 64 * eps(T)
    for j in 1:6, i in 1:6

        expected = if (i == 1 && j == 3) || (i == 2 && j == 4)
            -one(T)
        elseif (i == 3 && j == 1) || (i == 4 && j == 2)
            one(T)
        else
            zero(T)
        end
        abs(K[i, j] - expected) ≤ tol_K || return false
    end
    L = problem.L
    max_L = maximum(abs, L)
    isfinite(max_L) || return false
    z_probe = T[T(7) / 10, T(3) / 10, T(1) / 2, T(-9) / 10, T(-2) / 5, T(3) / 5]
    angles = (T(π) / 4, one(T))
    z_rots = map(angles) do θ
        c = cos(θ)
        s = sin(θ)
        R = zeros(T, 6, 6)
        for blk in (0, 2, 4)
            R[blk + 1, blk + 1] = c
            R[blk + 1, blk + 2] = -s
            R[blk + 2, blk + 1] = s
            R[blk + 2, blk + 2] = c
        end
        if max_L > zero(T)
            eL = -exponent(max_L)
            Ls = _ms_ldexp.(L, eL)
            Ls_rot = transpose(R) * Ls * R
            tol_Ls = 64 * eps(T) * _ms_ldexp(max_L, eL)
            for idx in eachindex(Ls)
                abs(Ls_rot[idx] - Ls[idx]) ≤ tol_Ls || return nothing
            end
        end
        return R * z_probe
    end
    (z_rots[1] === nothing || z_rots[2] === nothing) && return false
    rots = (z_rots[1]::Vector{T}, z_rots[2]::Vector{T})
    params = problem.params
    if params isa NamedTuple && hasfield(typeof(params), :x)
        for xj in xgrid(problem)
            _has_ms_hamiltonian_rotation_symmetry(
                problem, z_probe, rots, _ms_point_parameters(params, xj)) || return false
        end
        xsp = xspan(problem)
        x_int = xsp[1] + (xsp[2] - xsp[1]) * (T(37) / 100)
        return _has_ms_hamiltonian_rotation_symmetry(
            problem, z_probe, rots, _ms_point_parameters(params, x_int))
    end
    return _has_ms_hamiltonian_rotation_symmetry(problem, z_probe, rots, params)
end

@inline function _ms_split_prod(a::T, b::T) where {T <: AbstractFloat}
    (iszero(a) || iszero(b)) && return (zero(T), 0, false)
    ma, ea = frexp(a)
    mb, eb = frexp(b)
    mp, ep = frexp(ma * mb)
    # `frexp(::BigFloat)` returns a `Clong` exponent, which is `Int32` on Windows.
    return (mp, Int(ea) + Int(eb) + Int(ep), true)
end

function _ms_noether_charge_step(z::Vector{T}, N::Int, Δx::T) where {T <: AbstractFloat}
    (N == 0 || iszero(Δx)) && return zero(T)
    e_max = typemin(Int)
    has_nz = false
    @inbounds for j in 1:N
        a = _ms_split_prod(z[j], z[3 * N + j])
        b = _ms_split_prod(z[N + j], z[2 * N + j])
        _, ej, nz = _split_diff(a..., b...)
        if nz && (!has_nz || ej > e_max)
            e_max = ej
            has_nz = true
        end
    end
    has_nz || return zero(T)
    acc = zero(T)
    @inbounds for j in 1:N
        a = _ms_split_prod(z[j], z[3 * N + j])
        b = _ms_split_prod(z[N + j], z[2 * N + j])
        mj, ej, nz = _split_diff(a..., b...)
        nz && (acc += ldexp(mj, ej - e_max))
    end
    iszero(acc) && return zero(T)
    ma, ea = frexp(acc)
    mdx, edx = frexp(Δx)
    mp, ep = frexp(mdx * ma)
    return ldexp(mp, e_max + ea + edx + ep)
end

"""
    noether_charge(problem::MultisymplecticPDEProblem{T}, method::SpaceTimeMethod, traces) -> Union{Vector{T}, Nothing}

The `SO(2)` rotation Noether charge `J_n = ∑_j Δx (u₁(x_j) p₂(x_j) - u₂(x_j) p₁(x_j))` in native
precision `T` for a periodic two-component [`MultisymplecticPDEProblem`](@ref) with `D == 2`,
`state_dim(problem) == 6`, canonical `u`-`p` symplectic pairing in `K`, and `SO(2)`-invariant `L`
and `S(z)` (matching [`PeriodicVectorWave`](@ref)). Returns `nothing` when the problem lacks this
structure.

Throws `ArgumentError` when a symmetric problem is non-periodic or when `traces` has non-1-based
indexing, missing/malformed entries, or `Bool`/`Dual`/non-real/non-finite values; throws
`DimensionMismatch` on wrong trace lengths.
"""
function noether_charge(problem::MultisymplecticPDEProblem{T}, ::SpaceTimeMethod,
        traces) where {T}
    _has_ms_rotation_symmetry(problem) || return nothing
    is_periodic(problem) || throw(ArgumentError(
        "noether_charge: only periodic MultisymplecticPDEProblem is supported, got bc = :$(problem.bc)"))
    Base.require_one_based_indexing(traces)
    N = length(xgrid(problem))
    ntotal = 6 * N
    Δx = (xspan(problem)[2] - xspan(problem)[1]) / T(N)
    charges = Vector{T}(undef, length(traces))
    for m in eachindex(traces)
        z = _extract_ms_trace_z(T, "noether_charge", traces[m], m, ntotal)
        charges[m] = _ms_noether_charge_step(z, N, Δx)
    end
    return charges
end
