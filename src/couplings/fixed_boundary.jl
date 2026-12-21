# The methods of the fixed-boundary coupling: the datum of one slab, the anchor, the lift, the
# momentum the slab hands on, and the family's solver and options.
#
# These methods dispatch on the network's ansatz and block, so the module includes this file after
# `ansatz/network.jl`. The types they use are in `couplings/fixed_boundary_types.jl`, which the
# module includes before it.

"""
    coupling_data(coupling, ansatz, problem, ST)

The coupling's block of the slab cache: the datum's arrays of the problem's element type and
size, filled by `slab_bottom!` at every slab.
"""
function coupling_data(c::FixedBoundary, a::FixedBoundaryNetwork,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    nt, N = length(a.tnode), ncoefficients(a)
    side() = zeros(ST, nt + 2, a.D)
    return FixedBoundaryData{ST}(
        c, zeros(ST, N), zeros(ST, N), side(), side(), side(), side(),
        zero(ST), zero(ST), ones(ST, a.D), zeros(ST, N), zeros(ST, N))
end

function coupling_data_type(c::FixedBoundary, a::FixedBoundaryNetwork,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return FixedBoundaryData{ST}
end

"""The datum of a slab reaches the field through this function, as `slab_field!`'s `data`."""
bottom_datum(data::FixedBoundaryData) = data

"""The solver's vector holds the network's unknowns, with no multiplier."""
free_rows(::FixedBoundary, a::FixedBoundaryNetwork) = nfree(a)

"""A fixed-boundary coupling has no unknown of its own."""
coupling_unknowns(::FixedBoundary, ::FixedBoundaryNetwork, ::LagrangianPDEProblem) = 0

"""
    coupling_term!(b, x, data, cache, ansatz, problem)

The datum's momentum and the anchor: `p₀` adds to the rows of the bottom level's coefficients,
which the ansatz wrote, so that they read `∂S/∂q₀ + p₀`, and the anchor's gradient
`-h μ (η - η⁰)` and `-h μ (τ_c - τ_c⁰)` adds to the rows of the hidden parameters, with `μ` the
run's anchor.
"""
function coupling_term!(b::AbstractVector{ST}, x::AbstractVector, data::FixedBoundaryData,
        c::SpaceTimeGalerkinCache, a::FixedBoundaryNetwork,
        problem::LagrangianPDEProblem) where {ST}
    for k in eachindex(data.momentum)
        b[k] += data.momentum[k]
    end
    St, off = a.St, hidden_offset(a)
    weight = convert(ST, timestep(problem)) * data.mu
    for k in 1:St
        b[off + k] -= weight * (x[off + k] - convert(ST, a.η0[k]))
        b[off + St + k] -= weight * (x[off + St + k] - convert(ST, a.τc0[k]))
    end
    return nothing
end

"""A fixed-boundary coupling guesses no unknown of its own: the datum is the coupling's guess."""
function coupling_guess!(::FixedBoundaryData, cache, ansatz::SpaceTimeAnsatz,
        problem::LagrangianPDEProblem, sol)
    return nothing
end

"""
    coupling_update!(data, x, cache, ansatz, problem)

Keep what the solved slab hands on to the next one: the momentum the step passes on and the level
the step produced, each as a copy taken now. The block's `momentum` and the solver's vector are read
after the solve and before any later guess overwrites them, so a copy is the only way to keep them.
"""
function coupling_update!(data::FixedBoundaryData, x::AbstractVector,
        c::SpaceTimeGalerkinCache, ansatz::FixedBoundaryNetwork,
        problem::LagrangianPDEProblem)
    copyto!(data.p_next, c.ansatz.momentum)
    copyto!(data.q_next, 1, x, 1, ncoefficients(ansatz))
    return nothing
end

"""Copy the datum of the problem's element type into the cache the solver works in."""
function copy_coupling_data!(c::FixedBoundaryData, data::FixedBoundaryData)
    copyto!(c.q0, data.q0)
    copyto!(c.momentum, data.momentum)
    c.ga .= data.ga
    c.gb .= data.gb
    c.dga .= data.dga
    c.dgb .= data.dgb
    c.start = data.start
    c.mu = data.mu
    copyto!(c.ckin, data.ckin)
    copyto!(c.p_next, data.p_next)
    copyto!(c.q_next, data.q_next)
    return nothing
end

"""
    transform_field!(u, v, w, data::FixedBoundaryData, block::FixedBoundarySlab, t̂, x, h, problem)

The lift of the field under `Dirichlet()`: `ℓ = (1 - s) g_a(t) + s g_b(t)`, its derivative in
physical time from the side data's, and `∂ₓℓ = (g_b - g_a) / L`, with `s = (x - a) / L`, at the
slab's time nodes in the residual and at its top, `t̂ = (1,)`, in the trace and the solution. Under
`Periodic()` the field has no lift.
"""
function transform_field!(u, v, w, data::FixedBoundaryData, block::FixedBoundarySlab, t̂, x,
        h, problem::LagrangianPDEProblem)
    _lift!(u, v, w, data, block.ansatz, block.ansatz.x_boundary, t̂, x)
    return nothing
end

_lift!(u, v, w, ::FixedBoundaryData, ::FixedBoundaryNetwork, ::Periodic, t̂, x) = nothing

function _lift!(u, v, w, data::FixedBoundaryData, a::FixedBoundaryNetwork, ::Dirichlet, t̂,
        x)
    xa, xb = xspan(a)
    L = xb - xa
    # the core evaluates the slab at the time nodes of its rule, rows `2:(nt + 1)`, and at its
    # top alone, row `nt + 2`
    top = length(t̂) == 1
    for q in axes(u, 1)
        row = top ? size(data.ga, 1) : q + 1
        for d in axes(u, 3)
            ga, gb = data.ga[row, d], data.gb[row, d]
            dga, dgb = data.dga[row, d], data.dgb[row, d]
            for r in axes(u, 2)
                s = (x[r] - xa) / L
                u[q, r, d] += (1 - s) * ga + s * gb
                v[q, r, d] += (1 - s) * dga + s * dgb
                w[q, r, d] += (gb - ga) / L
            end
        end
    end
    return nothing
end

"""
    check_coupling(problem, coupling::FixedBoundary, ansatz)

Refuse either half of the pair on its own: the coupling takes a [`FixedBoundaryNetwork`](@ref)
and the ansatz takes this coupling, and each refusal names the partner the method accepts.
"""
function check_coupling(problem::LagrangianPDEProblem, c::FixedBoundary,
        a::SpaceTimeAnsatz)
    throw(ArgumentError(
        "FixedBoundary takes a FixedBoundaryNetwork, got $(nameof(typeof(a)))"))
end

function check_coupling(problem::LagrangianPDEProblem, c::FixedBoundary,
        a::FixedBoundaryNetwork)
    return nothing
end

function check_coupling(problem::LagrangianPDEProblem, c::SlabCoupling,
        a::FixedBoundaryNetwork)
    throw(ArgumentError(
        "a FixedBoundaryNetwork takes the FixedBoundary coupling, got $(nameof(typeof(c)))"))
end

"""
A fixed-boundary slab is solved by GeometricSolvers' `Fallback` of three `Newton` methods, each
tried after the one before it fails: the LU with a backtracking line search and a step of iterative
refinement, the LU with the dogleg trust region, and the SVD with the Levenberg–Marquardt
globalisation, which still gives a step where the Jacobian is singular. The `Fallback` is the
integrator's method; it is never passed into a `BlockEliminated`.
"""
function default_solver(::SpaceTimeGalerkin{<:FixedBoundaryNetwork})
    return GeometricSolvers.Fallback(
        GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
            globalization = GeometricSolvers.Backtracking(),
            refinement = GeometricSolvers.Refinement()),
        GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
            globalization = GeometricSolvers.DogLeg()),
        GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
            globalization = GeometricSolvers.LevenbergMarquardt()))
end

"""
    default_options(method, problem)

The family's solver options: those of every space-time method that has a round-off bound,
`f_abstol = 8 eps(T)` and `f_reltol = 0`, so that a step converges at the
[`roundoff_bound`](@ref) of its residual, and a cap of 75 iterations, which each method of the
[`default_solver`](@ref)'s `Fallback` takes on its own.
"""
function default_options(
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork}, problem::LagrangianPDEProblem)
    defaults = invoke(
        default_options, Tuple{SpaceTimeMethod, GeometricProblem}, method, problem)
    return merge(defaults, (max_iterations = FIXED_BOUNDARY_MAX_ITERATIONS,))
end

# the cap on the iterations of a fixed-boundary step, which `default_options` hands on
const FIXED_BOUNDARY_MAX_ITERATIONS = 75

# ---- the datum of a slab -------------------------------------------------------------

"""
    side_derivative(f, t)

The derivative of a scalar side function of time at `t`, evaluated via a one-partial
`ForwardDiff.Dual` without heap allocation.

The lift of a slab differentiates the problem's side data in time, and the data function is the only
source of that derivative: a `bcs_function` that is not generic in its time argument therefore raises
where the integrator is built.
"""
@inline function side_derivative(f::F, t::T) where {F, T}
    Ttag = typeof(Tag(f, T))
    return dual_partials(Ttag, f(Dual{Ttag}(t, one(t))), 1)
end

# The two ends' side data of one time, and its derivative in physical time, into the row of the
# coupling's block that holds it.
function side_row!(data::FixedBoundaryData{ST}, problem::LagrangianPDEProblem,
        row::Integer, t) where {ST}
    p = parameters(problem)
    bcs = problem.bcs_function(t, p)
    for d in axes(data.ga, 2)
        data.ga[row, d] = ST(bcs.left.u[d])
        data.gb[row, d] = ST(bcs.right.u[d])
        data.dga[row, d] = ST(side_derivative(
            τ -> problem.bcs_function(τ, p).left.u[d], t))
        data.dgb[row, d] = ST(side_derivative(
            τ -> problem.bcs_function(τ, p).right.u[d], t))
    end
    return nothing
end

# The side data of every time of the slab, which only the lift of `Dirichlet()` reads.
function side_rows!(
        data::FixedBoundaryData{ST}, problem, a::FixedBoundaryNetwork{T, Dirichlet},
        t₀::ST) where {ST, T}
    h = convert(ST, timestep(problem))
    side_row!(data, problem, 1, t₀)
    for q in eachindex(a.tnode)
        side_row!(data, problem, q + 1, t₀ + h * convert(ST, a.tnode[q]))
    end
    side_row!(data, problem, length(a.tnode) + 2, t₀ + h)
    return nothing
end

side_rows!(::FixedBoundaryData, problem, ::FixedBoundaryNetwork, t₀) = nothing

"""
    first_datum!(data, problem, ansatz)

Fix the datum of a run's first slab, at the nodes `x_r` and the weights `w_r` of the basis' space
rule: `q₀ = Φᵀ W (u₀ - ℓ₀)`, the projection of the initial condition less its lift on the
orthonormal basis, and `p₀ = Φᵀ W ∂L/∂v(u₀, v₀, w₀)`, the momentum of the initial data; the run's
anchor `μ = mu_anchor · max(1, m₀)`, with `m₀ = Σ_r w_r |u₀(x_r)|² / (b - a)`; and the kinetic
coefficients `∂L/∂v_d` at `u = w = 0`, `v = e_d`, at the left end of the span, one per component.
An initial or boundary datum that is not finite raises `ArgumentError`, before any solve.
"""
function first_datum!(data::FixedBoundaryData{T}, problem::LagrangianPDEProblem,
        a::FixedBoundaryNetwork{T}) where {T}
    nodes, weights, D, S = a.nodes, a.weights, a.D, nspace_functions(a)
    params = parameters(problem)
    initial = problem.ics_function(nodes, params)
    u0 = T[initial.u[r, d] for r in eachindex(nodes), d in 1:D]
    v0 = T[initial.v[r, d] for r in eachindex(nodes), d in 1:D]
    w0 = T[initial.w[r, d] for r in eachindex(nodes), d in 1:D]
    (all(isfinite, u0) && all(isfinite, v0) && all(isfinite, w0)) || throw(ArgumentError(
        "the initial data of a FixedBoundaryNetwork must be finite, got a NaN or an Inf " *
        "at the nodes of its space rule"))
    sides = view(data.ga, 1, :), view(data.gb, 1, :)
    (all(isfinite, sides[1]) && all(isfinite, sides[2])) || throw(ArgumentError(
        "the boundary data of a FixedBoundaryNetwork must be finite, got $(collect(sides[1])) " *
        "and $(collect(sides[2])) at the initial time"))
    load = similar(u0)
    momentum_load!(load, problem.density, u0, v0, w0, params; xnodes = nodes)
    m₀ = zero(T)
    for d in 1:D, r in eachindex(nodes)

        m₀ += weights[r] * u0[r, d]^2
    end
    xa, xb = xspan(a)
    L = xb - xa
    data.mu = a.mu_anchor * max(one(T), m₀ / L)
    for d in 1:D, j in 1:S

        qj = zero(T)
        pj = zero(T)
        for r in eachindex(nodes)
            # the lift at the start time; the side data are zero under `Periodic()`
            s = (nodes[r] - xa) / L
            ℓ = (1 - s) * data.ga[1, d] + s * data.gb[1, d]
            qj += weights[r] * a.Φ[r, j] * (u0[r, d] - ℓ)
            pj += weights[r] * a.Φ[r, j] * load[r, d]
        end
        data.q0[j + (d - 1) * S] = qj
        data.momentum[j + (d - 1) * S] = pj
    end
    zero_val = zeros(T, 1, D)
    unit = zeros(T, 1, D)
    kinetic = zeros(T, 1, D)
    xprobe = [xa]
    for d in 1:D
        fill!(unit, zero(T))
        unit[1, d] = one(T)
        momentum_load!(kinetic, problem.density, zero_val, unit, zero_val, params;
            xnodes = xprobe)
        data.ckin[d] = kinetic[1, d]
    end
    return nothing
end

"""
    slab_bottom!(cache, data::FixedBoundaryData, problem, ansatz, sol)

Fix the datum of the slab: under `Dirichlet()` the two ends' side data at the slab's start time, at
its time nodes and at its top time, with their derivatives in time; and at the first slab the
projection of the initial condition, at every later slab the previous level's solved coefficients
and the momentum it handed on.
"""
function slab_bottom!(c::SpaceTimeGalerkinCache{ST}, data::FixedBoundaryData{ST},
        problem::LagrangianPDEProblem, ansatz::FixedBoundaryNetwork, sol) where {ST}
    t₀ = convert(ST, slab_start(problem, sol))
    data.start = t₀
    side_rows!(data, problem, ansatz, t₀)
    if c.steps == 0
        first_datum!(data, problem, ansatz)
    else
        copyto!(data.q0, data.q_next)
        copyto!(data.momentum, data.p_next)
    end
    return nothing
end
