# The methods of the fixed-boundary coupling: the datum of one slab, the momentum the slab hands on,
# the fit of the method's own guess and the predictor it starts from.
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
        side(), side(), side(), side(), zero(ST), zeros(ST, nfp),
        zeros(ST, nspatial(a)), zeros(ST, PREDICTOR_POINTS, D),
        ST[], ST[], zeros(ST, 0, 0), zeros(ST, 0, 0), zeros(ST, 0, 0),
        zeros(ST, 0, 0), zeros(ST, 0, 0), zeros(ST, 0, 0), zeros(ST, 0, 0, 0))
end

function reset!(c::SpaceTimeGalerkinCache{ST, AD, FixedBoundaryData{ST}}) where {ST, AD}
    invoke(reset!, Tuple{SpaceTimeGalerkinCache}, c)
    empty!(c.coupling.pred_mass)
    return nothing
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

Keep what the solved slab hands on to the next one: the momentum the step passes on, the level
the step produced, and that slab's velocity at its top time on the predictor's grid, each as a
copy taken now. The block's own `params` and `momentum` are read after the solve and before any
later guess overwrites them, so a copy is the only way to keep them.
"""
function coupling_update!(data::FixedBoundaryData, x::AbstractVector,
        c::SpaceTimeGalerkinCache, ansatz::FixedBoundaryNetwork,
        problem::LagrangianPDEProblem)
    copyto!(data.p_next, c.ansatz.momentum)
    copyto!(data.phi_next, 1, c.ansatz.params, 1, nspatial(ansatz))
    top_velocity!(data, c.ansatz, ansatz, problem)
    return nothing
end

"""
    top_velocity!(data, s, ansatz, problem)

The velocity of the solved slab's field at its top time, `∂_{t̂}u / h`, at the predictor's grid:
the field's time derivative from the slab's own datum `φ₀`, the level the solve produced, the
bubble it produced, and the side data at its two ends. This is the velocity the next slab's
predictor starts from, because the next slab's datum is the level this one produced and nothing
of this slab's bottom level or bubble survives into it.
"""
function top_velocity!(data::FixedBoundaryData{ST}, s::FixedBoundarySlab{ST},
        ansatz::FixedBoundaryNetwork, problem::LagrangianPDEProblem) where {ST}
    a = ansatz
    Sx = a.Sx
    xa, xb = a.xspan
    inv_span = inv(xb - xa)
    h = convert(ST, timestep(problem))
    inv_h = inv(h)
    φ0 = data.phi
    φ1 = view(data.phi_next, 1:nspatial(a))
    Θ = bubble_parameters(s)
    precompute_bubble_units!(s, a, Θ)
    bα, bβ, bγ = s.bubble_α, s.bubble_β, s.bubble_γ
    s0_t, s1_t = s.spatial0_t, s.spatial1_t
    grid = range(convert(ST, xa), convert(ST, xb); length = PREDICTOR_POINTS)
    for (r, xr) in enumerate(grid)
        ŝ = (xr - xa) * inv_span
        bump = (xr - xa) * (xb - xr)
        slope = xa + xb - 2 * xr
        bump_over_span = bump * inv_span
        for j in 1:Sx
            s0_t[j] = tanh(φ0[j] * ŝ + φ0[Sx + j])
            s1_t[j] = tanh(φ1[j] * ŝ + φ1[Sx + j])
        end
        for d in axes(data.v_top, 2)
            _, ut, _ = top_point_component(a, d, φ0, φ1, Θ, bα, bβ, bγ, s0_t, s1_t,
                ŝ, bump, slope, bump_over_span, inv_span, h, top_sides(data, d))
            data.v_top[r, d] = ut * inv_h
        end
    end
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
    c.v_top .= data.v_top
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

"""A fixed-boundary slab is started by the fit of the bubble."""
default_fit(::FixedBoundaryNetwork) = BubbleGreedy()

"""
A fixed-boundary slab is solved by GeometricSolvers' `Newton`, globalised by the dogleg trust
region of `GeometricSolvers.DogLeg`, with the truncated SVD of
`GeometricSolvers.SVDFactorization` as its linear solve, which the slab's `initsolver` cuts at
[`fixed_boundary_qr_cut`](@ref), `1e-12` at `Float64`: under a full Newton step, the SVD's own
default cut leaves steps of `Wave` at `h = 0.05` unconverged, with a field error of `1.3` after
20 steps against `6.6e-4`. [`LevenbergMarquardt`](@ref) is the solver a caller may name instead
(K94).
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
The options are the defaults of the family's GeometricSolvers `Newton`, and of the
[`LevenbergMarquardt`](@ref) a caller may name instead, so that an affine control and a dead
branch are measured under one rule.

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
            max_iterations = LM_MAX_ITERATIONS)
    end
    return (f_abstol = zero(T), f_reltol = nothing,
        max_iterations = LM_MAX_ITERATIONS)
end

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

"""
    initsolver(solvermethod::LevenbergMarquardt, method, caches, p; kwargs...)

The Levenberg–Marquardt solver a caller may name, its tolerance and its minimum of iterations
resolved as above.

It is a method of its own because the method of [`LevenbergMarquardt`](@ref) for every
`GeometricMethod` and the family's method for every GeometricSolvers method would otherwise both
apply to this method and this solver, and this one is more specific than either.
"""
function initsolver(solvermethod::LevenbergMarquardt,
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork}, caches::CacheDict, p;
        kwargs...)
    options = resolved_min_iterations(
        resolved_f_reltol(values(kwargs), eltype(nlsolution(caches))))
    return invoke(
        initsolver, Tuple{LevenbergMarquardt, GeometricMethod, CacheDict, Any},
        solvermethod, method, caches, p; options...)
end

"""
    variable_projection_indices(method::SpaceTimeGalerkin{<:FixedBoundaryNetwork})

The positions of the bubble's output weights in the solver's vector, which the projected variant
eliminates by an inner solve.
"""
function variable_projection_indices(
        method::SpaceTimeGalerkin{<:FixedBoundaryNetwork})
    a = ansatz(method)
    nfp = length(spatial_free(a))
    nb = length(bubble_free(a))
    return collect((nfp + nb - a.St * a.D + 1):(nfp + nb))
end

# ---- the predictor's density ---------------------------------------------------------

# One component's `∂L/∂v` at a point, whatever the density's shape.
@inline function velocity_derivative(density::LagrangianDensity, u, v, w, params,
        d::Integer)
    return derivative_v(density, u[d], v[d], w[d], params)
end

@inline function velocity_derivative(density, u, v, w, params, d::Integer)
    return derivatives(density, u, v, w, params).v[d]
end

# Fill `du` and `dw` at every predictor grid point without allocating runtime tuples, calling
# coupled `derivatives` once per grid point with static `Val` dispatch for `D ∈ (1, 2, 3)`.
function predictor_derivatives!(du::AbstractMatrix, dw::AbstractMatrix,
        density::LagrangianDensity, u::AbstractMatrix, v::AbstractMatrix,
        w::AbstractMatrix, params, D::Integer, grid)
    n = size(u, 1)
    for r in 1:n
        pr = grid === nothing ? params : point_parameters(params, grid[r])
        for d in 1:D
            ur, vr, wr = u[r, d], v[r, d], w[r, d]
            du[r, d] = derivative_u(density, ur, vr, wr, pr)
            dw[r, d] = derivative_w(density, ur, vr, wr, pr)
        end
    end
    return nothing
end

function predictor_derivatives!(du::AbstractMatrix, dw::AbstractMatrix,
        density, u::AbstractMatrix, v::AbstractMatrix, w::AbstractMatrix,
        params, D::Integer, grid)
    if D == 1
        _predictor_derivatives!(du, dw, density, u, v, w, params, Val(1), grid)
    elseif D == 2
        _predictor_derivatives!(du, dw, density, u, v, w, params, Val(2), grid)
    elseif D == 3
        _predictor_derivatives!(du, dw, density, u, v, w, params, Val(3), grid)
    else
        _predictor_derivatives!(du, dw, density, u, v, w, params, Val(D), grid)
    end
    return nothing
end

function _predictor_derivatives!(du::AbstractMatrix, dw::AbstractMatrix,
        density, u::AbstractMatrix, v::AbstractMatrix, w::AbstractMatrix,
        params, ::Val{D}, grid) where {D}
    n = size(u, 1)
    for r in 1:n
        point_u = ntuple(d -> u[r, d], Val(D))
        point_v = ntuple(d -> v[r, d], Val(D))
        point_w = ntuple(d -> w[r, d], Val(D))
        pr = grid === nothing ? params : point_parameters(params, grid[r])
        deriv = derivatives(density, point_u, point_v, point_w, pr)
        for d in 1:D
            du[r, d] = deriv.u[d]
            dw[r, d] = deriv.w[d]
        end
    end
    return nothing
end

# The two points at which the predictor reads the density's velocity derivative, the same points
# for every problem so that a refusal does not depend on a draw.
function predictor_points(::Type{T}, D::Integer) where {T}
    (
        (fill(T(37) / T(100), D), fill(T(-23) / T(100), D)),
        (fill(T(-51) / T(100), D), fill(T(44) / T(100), D)))
end

"""
    predictor_mass(density, params, T, D, xspan = nothing)

The constant `m` of a density whose velocity derivative is `∂L/∂v = m v`, one per component:
the ratio `∂L/∂v / v`, read at two seeded points and at two nonzero velocities. Given an
`xspan`, it is read at every node of the predictor's grid on that span as well, so that a
space-dependent density has one `m` wherever the predictor divides by it.

A density whose `∂L/∂v` does not vanish at zero velocity, whose ratio is zero, or whose ratio
is not the same at the two velocities — as `m v³` or `m v²` give — has no such constant, and a
predictor on it would integrate a different equation than the slab solves: it raises
`ArgumentError` here, when the integrator is built.
"""
function predictor_mass(density, params, ::Type{T}, D::Integer, xsp = nothing) where {T}
    mass = fill(convert(T, NaN), D)
    # with a span, the parameters at every node of the predictor's grid, or once when they do
    # not read x
    param_samples = if xsp === nothing
        (params,)
    else
        xs = range(T(xsp[1]), T(xsp[2]); length = PREDICTOR_POINTS)
        p1 = point_parameters(params, first(xs))
        point_parameters(params, last(xs)) === p1 ? (p1,) :
        (point_parameters(params, x) for x in xs)
    end
    for pr in param_samples
        for (u, w) in predictor_points(T, D)
            for v in (zero(T), one(T), T(2))
                for d in 1:D
                    m = velocity_derivative(density, u, fill(v, D), w, pr, d)
                    if iszero(v)
                        abs(m) ≤ 4 * eps(T) || throw(ArgumentError(
                            "Predictor() needs a density whose ∂L/∂v vanishes at zero velocity; " *
                            "component $d of $(nameof(typeof(density))) gives $m there"))
                    else
                        ratio = convert(T, m / v)
                        (isnan(mass[d]) || mass[d] == ratio) || throw(ArgumentError(
                            "Predictor() needs one constant ∂L/∂v / v for each velocity of a " *
                            "component; $(nameof(typeof(density))) gives $(mass[d]) and $ratio"))
                        iszero(ratio) && throw(ArgumentError(
                            "Predictor() needs a density whose ∂L/∂v is not zero; component $d " *
                            "of $(nameof(typeof(density))) gives $m"))
                        mass[d] = ratio
                    end
                end
            end
        end
    end
    return mass
end

function check_predictor_density(problem::LagrangianPDEProblem)
    predictor_mass(problem.density, parameters(problem), datatype(problem),
        components(problem), xspan(problem))
    return nothing
end

# ---- the datum of a slab -------------------------------------------------------------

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

# ---- the predictor -------------------------------------------------------------------

"""The uniform grid of [`PREDICTOR_POINTS`](@ref) points the predictor runs on, from the span's
two ends."""
function predictor_grid(a::FixedBoundaryNetwork, ::Type{T}) where {T}
    return collect(T, range(a.xspan[1], a.xspan[2]; length = PREDICTOR_POINTS))
end

"""The value of one row of the predictor's history at a point `x` of the span, by linear
interpolation on the uniform grid."""
function predictor_interpolate(
        history::AbstractArray{ST, 3}, row::Integer, x, d::Integer,
        grid) where {ST}
    j = clamp(floor(Int, (x - grid[1]) / (grid[2] - grid[1])) + 1, 1, length(grid) - 1)
    λ = (x - grid[j]) / (grid[j + 1] - grid[j])
    return (1 - λ) * history[row, j, d] + λ * history[row, j + 1, d]
end

"""
    predictor_force!(acc, u, v, w, du, dw, density, params, dx, mass, D, grid)

The predictor's acceleration at the grid points, `(∂L/∂u − ∂ₓ(∂L/∂w)) / m`: the slope in space by
central differences of the field, and the divergence of the density's flux by central differences
of `∂L/∂w`. The two ends carry no acceleration, because the side data is imposed there at every
substep. The acceleration is that of the unforced equation: `∂L/∂u` is the density's alone,
and the problem's forcing, which the solved slab adds to `∂L/∂u`, is not read here.
"""
function predictor_force!(acc::AbstractMatrix, u::AbstractMatrix, v::AbstractMatrix,
        w::AbstractMatrix, du::AbstractMatrix, dw::AbstractMatrix, density, params, dx,
        mass, D::Integer, grid = nothing)
    n = size(u, 1)
    T = eltype(u)
    inv_dx = inv(dx)
    inv_2dx = inv(2 * dx)
    for d in 1:D
        w[1, d] = (u[2, d] - u[1, d]) * inv_dx
        for r in 2:(n - 1)
            w[r, d] = (u[r + 1, d] - u[r - 1, d]) * inv_2dx
        end
        w[n, d] = (u[n, d] - u[n - 1, d]) * inv_dx
    end
    predictor_derivatives!(du, dw, density, u, v, w, params, D, grid)
    for d in 1:D
        inv_md = inv(mass[d])
        acc[1, d] = zero(T)
        for r in 2:(n - 1)
            acc[r, d] = (du[r, d] - (dw[r + 1, d] - dw[r - 1, d]) * inv_2dx) * inv_md
        end
        acc[n, d] = zero(T)
    end
    return acc
end

"""
    predictor_sample!(sample, slab, cache, problem, sol)

Run the predictor of one slab — Störmer–Verlet with [`PREDICTOR_SUBSTEPS`](@ref) substeps over
[`PREDICTOR_POINTS`](@ref) points of the span, with the side data imposed at every substep — and
fill `sample` at the nodes of the ansatz's rule by linear interpolation in `x` and in `t̂`, and the
block's `top_sample` at `t̂ = 1` on the space nodes.

The run reads the slab's datum from the coupling's block — the bottom level's parameters, the two
ends' side data and the slab's start time — and not from the block's own copy of it, which the first
residual evaluation writes after the guess that runs this predictor. It starts from the bottom
level's network and the initial data's velocity at the first slab, and from the previous slab's top
velocity after it: the coupling keeps that velocity when it writes the solved slab, at the grid
this predictor runs on, so that the guess reads a state no later step has rewritten.
"""
function predictor_sample!(sample::AbstractArray{ST, 3}, s::FixedBoundarySlab{ST},
        c::SpaceTimeGalerkinCache{ST, AD, FixedBoundaryData{ST}},
        problem::LagrangianPDEProblem, sol) where {ST, AD}
    data = c.coupling
    a = s.ansatz
    D, tb = a.D, a.tabulation
    NG, K = PREDICTOR_POINTS, PREDICTOR_SUBSTEPS
    params = parameters(problem)
    density = problem.density
    if isempty(data.pred_grid)
        data.pred_grid = predictor_grid(a, ST)
        data.pred_u = zeros(ST, NG, D)
        data.pred_v = zeros(ST, NG, D)
        data.pred_acc = zeros(ST, NG, D)
        data.pred_w = zeros(ST, NG, D)
        data.pred_du = zeros(ST, NG, D)
        data.pred_dw = zeros(ST, NG, D)
        data.pred_history = zeros(ST, K + 1, NG, D)
    end
    if isempty(data.pred_mass)
        data.pred_mass = predictor_mass(density, params, ST, D, xspan(problem))
    end
    grid = data.pred_grid
    dx = grid[2] - grid[1]
    h = convert(ST, timestep(problem))
    dt = h / K
    mass = data.pred_mass
    φ0 = data.phi
    u = data.pred_u
    v = data.pred_v
    for d in 1:D, r in 1:NG

        u[r, d] = spatial_network(a, φ0, grid[r], data.ga[1, d], data.gb[1, d], d)
    end
    if c.steps == 0
        initial = problem.ics_function(grid, params)
        for d in 1:D, r in 1:NG

            v[r, d] = ST(initial.v[r, d])
        end
    else
        copyto!(v, data.v_top)
    end
    acc = data.pred_acc
    w = data.pred_w
    du = data.pred_du
    dw = data.pred_dw
    history = data.pred_history
    copyto!(view(history, 1, :, :), u)
    predictor_force!(acc, u, v, w, du, dw, density, params, dx, mass, D, grid)
    for k in 1:K
        for r in 1:NG, d in 1:D

            v[r, d] += dt / 2 * acc[r, d]
            u[r, d] += dt * v[r, d]
        end
        bcs = problem.bcs_function(data.start + k * dt, params)
        for d in 1:D
            u[1, d] = ST(bcs.left.u[d])
            u[NG, d] = ST(bcs.right.u[d])
        end
        predictor_force!(acc, u, v, w, du, dw, density, params, dx, mass, D, grid)
        for r in 1:NG, d in 1:D

            v[r, d] += dt / 2 * acc[r, d]
            history[k + 1, r, d] = u[r, d]
        end
    end
    for q in axes(sample, 1)
        position = tb.tnode[q] * K
        k = clamp(floor(Int, position) + 1, 1, K)
        λ = position - (k - 1)
        for r in axes(sample, 2), d in axes(sample, 3)

            below = predictor_interpolate(history, k, tb.xnode[r], d, grid)
            above = predictor_interpolate(history, k + 1, tb.xnode[r], d, grid)
            sample[q, r, d] = (1 - λ) * below + λ * above
        end
    end
    for r in axes(s.top_sample, 1), d in axes(s.top_sample, 2)

        s.top_sample[r, d] = predictor_interpolate(history, K + 1, tb.xnode[r], d, grid)
    end
    return nothing
end

"""
    evaluate!(sample, ::Predictor, cache, ansatz, problem, sol)

A `Predictor` is a target of a [`FixedBoundaryNetwork`](@ref) alone: another ansatz has no slab
predictor to run, and the construction raises `ArgumentError` rather than fitting a target
nothing filled.
"""
function evaluate!(sample::AbstractArray{ST, 3}, ::Predictor,
        c::SpaceTimeGalerkinCache, ansatz::SpaceTimeAnsatz,
        problem::LagrangianPDEProblem, sol) where {ST}
    return refuse_predictor(ansatz)
end

# ---- the fit that starts a slab ------------------------------------------------------

"""
    fit!(w, method::BubbleGreedy, ansatz::FixedBoundaryNetwork, sample, cache)

Fit the whole parameter vector of a slab to the sampled target: the level's parameters by
Levenberg–Marquardt from the datum to the target at `t̂ = 1` on the space nodes, and then the
bubble, by the greedy selection of [`bubble_atoms`](@ref), to the target's remainder beyond the
interpolation of the two levels and the lift.

The workspace of the fit is the block's, rebuilt when the sizes change or when the method's
parameters differ from the ones that built it.
"""
function fit!(w::AbstractVector{ST}, method::BubbleGreedy,
        ansatz::FixedBoundaryNetwork, sample::AbstractArray{ST, 3},
        c::SpaceTimeGalerkinCache) where {ST}
    fit_spatial!(w, method, ansatz, c.coupling, c.ansatz.top_sample)
    fit_bubble!(w, method, ansatz, c.coupling, sample, c.ansatz)
    return w
end

function fit!(w::AbstractVector, method::SlabFitMethod, ansatz::FixedBoundaryNetwork,
        sample, c::SpaceTimeGalerkinCache)
    throw(ArgumentError(
        "a FixedBoundaryNetwork is fitted by BubbleGreedy, got $(nameof(typeof(method)))"))
end

# The level: Levenberg–Marquardt from the datum's parameters to the target at the top of the
# slab, on the space nodes of the rule weighted by the square root of its weights.
function fit_spatial!(w::AbstractVector{ST}, method::BubbleGreedy,
        a::FixedBoundaryNetwork, data::FixedBoundaryData{ST},
        top::AbstractMatrix{ST}) where {ST}
    nodes, weights, D = a.tabulation.xnode, a.tabulation.xweight, a.D
    ga1 = view(data.ga, size(data.ga, 1), :)
    gb1 = view(data.gb, size(data.gb, 1), :)
    r!(b, φ) = begin
        k = 0
        for r in eachindex(nodes), d in 1:D

            k += 1
            b[k] = sqrt(weights[r]) *
                   (spatial_network(a, φ, nodes[r], ga1[d], gb1[d], d) - top[r, d])
        end
        b
    end
    φ = collect(data.phi)
    least_squares!(φ, r!, length(nodes) * D; iterations = method.iterations)
    copyto!(w, 1, φ, 1, nspatial(a))
    return w
end

# The bubble: the target's remainder beyond the two levels and the lift, and the greedy selection
# of the atoms whose correlation with it is largest.
function fit_bubble!(w::AbstractVector{ST}, method::BubbleGreedy,
        a::FixedBoundaryNetwork, data::FixedBoundaryData{ST},
        sample::AbstractArray{ST, 3}, s::FixedBoundarySlab{ST}) where {ST}
    tb = a.tabulation
    qt, qx, D, St = length(tb.tnode), length(tb.xnode), a.D, a.St
    N = qt * qx
    f = s.fit
    key, old = BubbleGreedy{NTuple{2, ST}}(method), f.method
    # the ranges compare by value: a `BigFloat` end is a new object at every conversion
    if old === nothing ||
       (old.nα, old.nβ, old.nγ, old.α_range,
           old.β_range, old.γ_range, old.iterations) !=
       (key.nα, key.nβ, key.nγ, key.α_range,
           key.β_range, key.γ_range, key.iterations) ||
       size(f.table, 1) != N ||
       size(f.residual, 2) != D || size(f.coefficients, 1) != St ||
       size(f.atoms, 2) != 3 || size(f.table, 2) != size(f.atoms, 1) ||
       size(f.chosen) != (N, St) || size(f.gram) != (St, St) ||
       length(f.atom_proj) != size(f.atoms, 1) || length(f.corr_scale) != D
        atoms = bubble_atoms(key, ST)
        m = size(atoms, 1)
        f.atoms = atoms
        f.table = zeros(ST, N, m)
        f.target = zeros(ST, N, D)
        f.chosen = zeros(ST, N, St)
        f.gram = zeros(ST, St, St)
        f.residual = zeros(ST, N, D)
        f.correlations = zeros(ST, m, D)
        f.coefficients = zeros(ST, St, D)
        f.atom_proj = zeros(ST, m)
        f.corr_scale = zeros(ST, D)
        f.selected = zeros(Int, St)
        f.taken = falses(m)
        f.weighted = zeros(ST, N)
        for q in 1:qt, r in 1:qx

            k = (q - 1) * qx + r
            t̂ = tb.tnode[q]
            ŝ = (tb.xnode[r] - a.xspan[1]) / (a.xspan[2] - a.xspan[1])
            bump = (tb.xnode[r] - a.xspan[1]) * (a.xspan[2] - tb.xnode[r])
            ω = sqrt(tb.tweight[q] * tb.xweight[r]) * t̂ * (1 - t̂) * bump
            f.weighted[k] = sqrt(tb.tweight[q] * tb.xweight[r])
            for i in 1:m
                f.table[k, i] = ω * tanh(f.atoms[i, 1] * t̂ + f.atoms[i, 2] * ŝ +
                                     f.atoms[i, 3])
            end
        end
    end
    f.method = key
    # the remainder of the target beyond the two levels and the lift, at the slab's nodes: the
    # solved level is the one this fit is building, not the block's buffer, which the guess's
    # own fit has already overwritten
    φ0, φ1 = data.phi, view(w, 1:nspatial(a))
    xa, xb = a.xspan
    inv_span = inv(xb - xa)
    for r in 1:qx
        x = tb.xnode[r]
        ŝ = (x - xa) * inv_span
        for d in 1:D
            ga0, gb0 = data.ga[1, d], data.gb[1, d]
            ga1, gb1 = data.ga[end, d], data.gb[end, d]
            n0 = spatial_network(a, φ0, x, ga0, gb0, d)
            n1 = spatial_network(a, φ1, x, ga1, gb1, d)
            for q in 1:qt
                k = (q - 1) * qx + r
                t̂ = tb.tnode[q]
                ra = data.ga[q + 1, d] - (1 - t̂) * ga0 - t̂ * ga1
                rb = data.gb[q + 1, d] - (1 - t̂) * gb0 - t̂ * gb1
                base = (1 - t̂) * n0 + t̂ * n1 + (1 - ŝ) * ra + ŝ * rb
                f.target[k, d] = f.weighted[k] * (sample[q, r, d] - base)
            end
        end
    end
    m = size(f.table, 2)
    copyto!(f.residual, f.target)
    fill!(f.taken, false)
    fill!(f.selected, 0)
    fill!(f.coefficients, zero(ST))
    mul!(f.correlations, transpose(f.table), f.residual)
    if D > 1
        for d in 1:D
            s_d = zero(ST)
            for i in 1:m
                s_d = max(s_d, abs(f.correlations[i, d]))
            end
            f.corr_scale[d] = s_d
        end
    end
    taken = 0
    while taken < St
        best, pick = zero(ST), 0
        for i in 1:m, d in 1:D

            f.taken[i] && continue
            c_id = abs(f.correlations[i, d])
            if c_id > best
                pick, best = i, c_id
            end
        end
        iszero(best) && break
        f.taken[pick] = true
        column = view(f.chosen, :, taken + 1)
        copyto!(column, view(f.table, :, pick))
        colnorm = norm(column)
        rdiv!(column, colnorm)
        # Two-pass Modified Gram–Schmidt (MGS2) keeps orthogonality O(eps(ST)) on
        # nearly collinear atoms across Float32, Float64 and BigFloat.
        for j in 1:taken
            q_j = view(f.chosen, :, j)
            r_j = dot(q_j, column)
            f.gram[j, taken + 1] = r_j
            axpy!(-r_j, q_j, column)
        end
        for j in 1:taken
            q_j = view(f.chosen, :, j)
            δ = dot(q_j, column)
            f.gram[j, taken + 1] += δ
            axpy!(-δ, q_j, column)
        end
        # `column` is now the unit atom less its projections `r_j = gram[j, taken + 1]` on the
        # columns taken. For an atom in their span this remainder is the rounding of the
        # normalisation and of the updates `column -= r_j q_j` alone, at most
        # `eps(ST) / 2 * (1 + Σ_j |r_j|)` in norm to first order: the second pass removes the
        # error of the products `r_j` along the span. An atom whose remainder does not exceed
        # twice this bound is dependent on the atoms taken and is skipped. It stays taken in
        # `f.taken`: the span only grows, so it stays dependent.
        bound = one(ST)
        for j in 1:taken
            bound += abs(f.gram[j, taken + 1])
        end
        gain = norm(column)
        gain > eps(ST) * bound || continue
        taken += 1
        f.selected[taken] = pick
        for j in 1:(taken - 1)
            f.gram[j, taken] *= colnorm
        end
        f.gram[taken, taken] = gain * colnorm
        rdiv!(column, gain)
        for d in 1:D
            c_d = dot(column, view(f.residual, :, d))
            f.coefficients[taken, d] = c_d
            axpy!(-c_d, column, view(f.residual, :, d))
        end
        # One component: the product with the residual costs one `m × N` product, as the
        # projection of the rank-1 update does, so it is taken directly with zero drift.
        if D == 1
            mul!(f.correlations, transpose(f.table), f.residual)
            continue
        end
        mul!(f.atom_proj, transpose(f.table), column)
        for d in 1:D
            c_d = -f.coefficients[taken, d]
            cur_max = zero(ST)
            for i in 1:m
                val = f.correlations[i, d] + c_d * f.atom_proj[i]
                f.correlations[i, d] = val
                if !f.taken[i]
                    cur_max = max(cur_max, abs(val))
                end
            end
            # Refresh component `d` directly from the residual once its untaken peak drops
            # below a quarter of its scale since the last refresh, bounding rank-1 drift.
            if cur_max < f.corr_scale[d] / 4
                mul!(view(f.correlations, :, d), transpose(f.table),
                    view(f.residual, :, d))
                s_d = zero(ST)
                for i in 1:m
                    f.taken[i] && continue
                    s_d = max(s_d, abs(f.correlations[i, d]))
                end
                f.corr_scale[d] = s_d
            else
                f.corr_scale[d] = max(f.corr_scale[d], cur_max)
            end
        end
    end
    if taken > 0
        ldiv!(UpperTriangular(view(f.gram, 1:taken, 1:taken)),
            view(f.coefficients, 1:taken, :))
    end
    fill!(view(w, (nspatial(a) + 1):length(w)), zero(ST))
    for j in 1:taken
        atom = view(f.atoms, f.selected[j], :)
        if a.bubble_form === :tsr
            θ, s_, ρ = bubble_chart(atom[1], atom[2], atom[3], j)
            w[nspatial(a) + j] = θ
            w[nspatial(a) + St + j] = s_
            w[nspatial(a) + 2 * St + j] = ρ
        else
            w[nspatial(a) + j] = atom[1]
            w[nspatial(a) + St + j] = atom[2]
            w[nspatial(a) + 2 * St + j] = atom[3]
        end
        for d in 1:D
            w[nspatial(a) + 3 * St + (j - 1) * D + d] = f.coefficients[j, d]
        end
    end
    return w
end
