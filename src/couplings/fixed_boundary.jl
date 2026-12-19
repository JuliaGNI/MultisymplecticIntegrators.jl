# The methods of the fixed-boundary coupling: the datum of one slab, the momentum the slab hands on,
# and the family's solver and options.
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
    qt, D = length(a.tabulation.tnode), a.D
    side() = zeros(ST, qt + 2, D)
    nfp = length(spatial_free(a))
    return FixedBoundaryData{ST}(c, zeros(ST, nspatial(a)), zeros(ST, nfp),
        side(), side(), side(), side(), zero(ST), zeros(ST, nfp), zeros(ST, nspatial(a)))
end

function coupling_data_type(c::FixedBoundary, a::FixedBoundaryNetwork,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return FixedBoundaryData{ST}
end

"""The datum of a slab reaches the field through this function, as `slab_field!`'s `bottom`."""
bottom_datum(data::FixedBoundaryData) = data

"""The solver's vector holds the level's free parameters and the bubble's, with no multiplier."""
free_rows(::FixedBoundary, a::FixedBoundaryNetwork) = nfree(a)

"""A fixed-boundary coupling has no unknown of its own."""
coupling_unknowns(::FixedBoundary, ::FixedBoundaryNetwork, ::LagrangianPDEProblem) = 0

"""
    coupling_term!(b, x, data, cache, ansatz, problem)

The datum's momentum adds to the first block of the action's gradient, which the ansatz wrote on
the equations of the solved level: the step's residual is `(p₀ + ∂S/∂φ₀, ∂S/∂Θ)`, and the
coupling has no other equation.
"""
function coupling_term!(b::AbstractVector, x::AbstractVector, data::FixedBoundaryData,
        c::SpaceTimeGalerkinCache, ansatz::FixedBoundaryNetwork,
        problem::LagrangianPDEProblem)
    for k in eachindex(data.momentum)
        b[k] += data.momentum[k]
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
the step produced, each as a copy taken now. The block's own `params` and `momentum` are read after
the solve and before any later guess overwrites them, so a copy is the only way to keep them.
"""
function coupling_update!(data::FixedBoundaryData, x::AbstractVector,
        c::SpaceTimeGalerkinCache, ansatz::FixedBoundaryNetwork,
        problem::LagrangianPDEProblem)
    copyto!(data.p_next, c.ansatz.momentum)
    copyto!(data.phi_next, 1, c.ansatz.params, 1, nspatial(ansatz))
    return nothing
end

"""Copy the datum of the problem's element type into the cache the solver works in."""
function copy_coupling_data!(c::FixedBoundaryData, data::FixedBoundaryData)
    copyto!(c.phi, data.phi)
    copyto!(c.momentum, data.momentum)
    c.ga .= data.ga
    c.gb .= data.gb
    c.dga .= data.dga
    c.dgb .= data.dgb
    c.start = data.start
    copyto!(c.p_next, data.p_next)
    copyto!(c.phi_next, data.phi_next)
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
A fixed-boundary slab is solved by GeometricSolvers' `Newton`, globalised by the dogleg trust
region of `GeometricSolvers.DogLeg`, with the truncated SVD of
`GeometricSolvers.SVDFactorization` as its linear solve, which the slab's `initsolver` cuts at
[`fixed_boundary_qr_cut`](@ref), `1e-12` at `Float64`: under a full Newton step, the SVD's own
default cut leaves steps of `Wave` at `h = 0.05` unconverged, with a field error of `1.3` after
20 steps against `6.6e-4`.
"""
function default_solver(::SpaceTimeGalerkin{<:FixedBoundaryNetwork})
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

"""
    newton_cut(ansatz::FixedBoundaryNetwork, ::Type{T})

A fixed-boundary slab's SVD is cut at [`fixed_boundary_qr_cut`](@ref).
"""
newton_cut(::FixedBoundaryNetwork, ::Type{T}) where {T} = fixed_boundary_qr_cut(T)

"""
    default_options(method, problem)

The family's solver options: a step converges on the rule of `step_converged`, which adds the
[`roundoff_bound`](@ref) of the step's residual to the tolerances, and a solve is capped at 300
iterations. At `Float32` the tolerances are `f_abstol = 0` and `f_reltol = 0`, so that a step
converges at its round-off bound alone, after one iteration at least under a positive cap
(`min_iterations = 1`, and none under a cap of zero or below). The relative tolerance
`fixed_boundary_f_reltol(Float32) = 3e-2` would stop each step after one iteration, far above
the floor of its residual. On `Wave` at its default parameters, `h = xstep = 0.05` and
`xspan = (0, 1)`, with
`FixedBoundaryNetwork(Sx = 8, St = 10, bubble_form = :abg, ncells = 20, nq = (6, 4))`, two
steps, the floor of the residual is `7.3e-6` and `2.2e-6`
(`scripts/tolerance_floors.jl`, case `fb-wave`) and the bound `5.1e-5` and `5.3e-5`; with the
initial and boundary data multiplied by `s` from `1e-4` to `1e4`, every step converges
(`scripts/roundoff_bound.jl`, cases `scale-fb-*`), with the largest floor at `0.17` of its
bound (at `s = 1e4`). At every other element type a step converges at `f_abstol = 0` and the
element type's own relative tolerance, beside the bound; at `Float64` the floor of these cases
lies 26 to 1000 times above the bound, because the cut of the truncated SVD and not the
rounding of the residual sets it, so the relative tolerance decides.
The bound belongs to these defaults: a caller who names other tolerances, such as an
`f_reltol = nothing` at `Float32`, which resolves to `3e-2`, is solved and judged by them alone
(see `roundoff_bounded`).
The options are the defaults of every GeometricSolvers method the family is solved with, so that
an affine control and a dead branch are measured under one rule.

Outside `Float32` the relative tolerance is handed on as `nothing`, because
`GeometricIntegrator` merges these defaults into the caller's keywords before any solver is
built: the family's `initsolver` resolves it from [`fixed_boundary_f_reltol`](@ref) once the
caller's own keywords are known, so that a caller who names an `f_reltol` at an element type
the family has not measured is not refused for it. At `Float32` the minimum of iterations is
handed on as `nothing` for the same reason: [`resolved_min_iterations`](@ref) sets it once the
caller's cap is known.
"""
function default_options(
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork},
        problem::LagrangianPDEProblem)
    T = datatype(problem)
    if T === Float32
        return (f_abstol = 0.0f0, f_reltol = 0.0f0, min_iterations = nothing,
            max_iterations = FIXED_BOUNDARY_MAX_ITERATIONS)
    end
    return (f_abstol = zero(T), f_reltol = nothing,
        max_iterations = FIXED_BOUNDARY_MAX_ITERATIONS)
end

# the cap on the iterations of a fixed-boundary step, which `default_options` hands on
const FIXED_BOUNDARY_MAX_ITERATIONS = 300

"""
    default_tolerances(method, problem)

The family's default `(f_abstol, f_reltol)`, with the `f_reltol` that
[`default_options`](@ref) hands on as `nothing` resolved to the measured value, as the family's
`initsolver` resolves it. At an element type the family has not measured, a solver exists only
on a caller's own `f_reltol`, and the default `f_reltol` is `nothing`, which no tolerance equals.
"""
function default_tolerances(
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork}, problem::LagrangianPDEProblem)
    defaults = default_options(method, problem)
    f_reltol = defaults.f_reltol === nothing ? measured_f_reltol(datatype(problem)) :
               defaults.f_reltol
    return (defaults.f_abstol, f_reltol)
end

"""
    initsolver(solvermethod::GeometricSolvers.NonlinearMethod, method, caches, p; kwargs...)

A fixed-boundary integrator's solver for a GeometricSolvers method, built from the options the
integrator was handed, with the family's tolerance resolved here.

Outside `Float32`, [`default_options`](@ref) hands `f_reltol` on as `nothing`, because
`GeometricIntegrator` merges those defaults into the caller's keywords before any solver is
built. Here the caller's own keywords are known: a caller who names an `f_reltol` keeps it, and
one who names none is solved at [`fixed_boundary_f_reltol`](@ref) of the problem's element
type, or refused at an element type the family has not measured. At `Float32` the minimum of
iterations is resolved here too, by [`resolved_min_iterations`](@ref). The family's other
options, `f_abstol = 0`, the `Float32` `f_reltol = 0`, and the cap of 300 iterations, reach the
solver as the caller's own options do.

A `GeometricSolvers.Newton` reaches this method with its linear solve settled: an
`SVDFactorization` with no cut of its own is cut at [`fixed_boundary_qr_cut`](@ref) first. Any
other method is used as given, with the linear solve it names.
"""
function initsolver(solvermethod::GeometricSolvers.NonlinearMethod,
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork}, caches::CacheDict, p;
        kwargs...)
    options = resolved_min_iterations(
        resolved_f_reltol(values(kwargs), eltype(nlsolution(caches))))
    return invoke(initsolver,
        Tuple{GeometricSolvers.NonlinearMethod, GeometricMethod, CacheDict, Any},
        solvermethod, method, caches, p; options...)
end

"""
    initsolver(solvermethod::GeometricSolvers.Newton, method, caches, p; kwargs...)

A fixed-boundary integrator's solver for a GeometricSolvers `Newton`: the slab's method for a
`Newton` settles its linear solve and its cut, and the family's method for a GeometricSolvers
method then resolves the tolerance. This method only decides between the two, which would
otherwise both apply.
"""
function initsolver(solvermethod::GeometricSolvers.Newton,
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork}, caches::CacheDict, p;
        kwargs...)
    return invoke(initsolver,
        Tuple{GeometricSolvers.Newton, SpaceTimeGalerkin, CacheDict, Any},
        solvermethod, method, caches, p; kwargs...)
end

# ---- the datum of a slab -------------------------------------------------------------

# One component's `∂L/∂v` at a point, whatever the density's shape.
@inline function velocity_derivative(density::LagrangianDensity, u, v, w, params,
        d::Integer)
    return derivative_v(density, u[d], v[d], w[d], params)
end

@inline function velocity_derivative(density, u, v, w, params, d::Integer)
    return derivatives(density, u, v, w, params).v[d]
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

# One component of a level's network at one point, from the side data at that level's time.
function spatial_network(a::FixedBoundaryNetwork, φ::AbstractVector, x, ga, gb,
        d::Integer)
    span = a.xspan[2] - a.xspan[1]
    ŝ = (x - a.xspan[1]) / span
    m, _ = spatial_values(φ, a.Sx, a.D, d, ŝ)
    return (1 - ŝ) * ga + ŝ * gb + (x - a.xspan[1]) * (a.xspan[2] - x) * m
end

"""
    first_datum!(data, problem, ansatz, t₀)

Fix the datum of a run's first slab: `φ₀` is a least-squares fit of the level's network to the
initial condition at the nodes of the space rule, weighted by the square root of the rule's
weights, and `p₀` is `∫ ∂L/∂v(u₀, v₀, w₀) · ∂N/∂φ dx` on that rule, on the parameters the mode
frees.
"""
function first_datum!(data::FixedBoundaryData{ST}, problem::LagrangianPDEProblem,
        a::FixedBoundaryNetwork, t₀) where {ST}
    nodes = a.tabulation.xnode
    weights = a.tabulation.xweight
    D = a.D
    params = parameters(problem)
    initial = problem.ics_function(collect(nodes), params)
    ga0, gb0 = data.ga[1, :], data.gb[1, :]
    # the fit of the level to u₀
    u₀ = ST.(initial.u)
    r!(b, φ) = begin
        k = 0
        for r in eachindex(nodes), d in 1:D

            k += 1
            b[k] = sqrt(weights[r]) *
                   (spatial_network(a, φ, nodes[r], ga0[d], gb0[d], d) - u₀[r, d])
        end
        b
    end
    φ = zeros(ST, nspatial(a))
    hidden_start!(φ, a, ST)
    least_squares!(φ, r!, length(nodes) * D; iterations = 1000,
        μ₀ = convert(ST, 1e-3))
    copyto!(data.phi, φ)
    # the momentum of the initial data on the free parameters
    free = spatial_free(a)
    fill!(data.momentum, zero(ST))
    for r in eachindex(nodes)
        u = Tuple(initial.u[r, :])
        v = Tuple(initial.v[r, :])
        w = Tuple(initial.w[r, :])
        pr = point_parameters(params, nodes[r])
        g = gradient(
            z -> sum(velocity_derivative(problem.density, u, v, w, pr, d) *
                     spatial_network(a, z, nodes[r], ga0[d], gb0[d], d) for d in 1:D),
            φ)
        for (k, i) in enumerate(free)
            data.momentum[k] += weights[r] * g[i]
        end
    end
    return nothing
end

# The hidden layer's starting point of the first slab's fit: the fixed-boundary spike's grid, so
# that the fit starts where the reference implementation starts.
function hidden_start!(φ::AbstractVector{T}, a::FixedBoundaryNetwork, ::Type{T}) where {T}
    for i in 1:a.Sx
        φ[i] = T(-6) + T(12) * T(i - 1) / T(max(a.Sx - 1, 1))
        φ[a.Sx + i] = T(-3) + T(6) * T(i - 1) / T(max(a.Sx - 1, 1))
    end
    return φ
end

"""
    slab_bottom!(cache, data::FixedBoundaryData, problem, ansatz, sol)

Fix the datum of the slab: at the first slab the level's parameters and the momentum of the
initial condition, and at every later slab the previous level's solved parameters and the
momentum it handed on; and the two ends' side data at the slab's start time, at its nodes and at
its top time, with their derivatives in time.
"""
function slab_bottom!(c::SpaceTimeGalerkinCache{ST}, data::FixedBoundaryData{ST},
        problem::LagrangianPDEProblem, ansatz::FixedBoundaryNetwork, sol) where {ST}
    a = ansatz
    t₀ = convert(ST, slab_start(problem, sol))
    h = convert(ST, timestep(problem))
    data.start = t₀
    if c.steps == 0
        side_row!(data, problem, 1, t₀)
        first_datum!(data, problem, a, t₀)
    else
        copyto!(data.phi, data.phi_next)
        copyto!(data.momentum, data.p_next)
        side_row!(data, problem, 1, t₀)
    end
    for q in eachindex(a.tabulation.tnode)
        side_row!(data, problem, q + 1, t₀ + h * convert(ST, a.tabulation.tnode[q]))
    end
    side_row!(data, problem, length(a.tabulation.tnode) + 2, t₀ + h)
    return nothing
end
