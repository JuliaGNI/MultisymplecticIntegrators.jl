import ForwardDiff: Partials

"""
    BoxScheme() <: SpaceTimeMethod

The Preissmann box scheme: the baseline every other method of the package is compared against,
advanced by [`integrate`](@ref) like any other method.

It discretises the first-order form

```math
K z_t + L z_x = \\nabla S(z), \\qquad z = (u, v, w),
```

of a density `λ(½|v|² − ½c²|w|² − V(u))` with `λ > 0` and `V` a function of `u` alone, in which
`v = ∂ₜu` and the third state is `w = −c² ∂ₓu`. The constant matrices are

```math
K = \\begin{pmatrix} 0 & -1 & 0 \\\\ 1 & 0 & 0 \\\\ 0 & 0 & 0 \\end{pmatrix}, \\qquad
L = \\begin{pmatrix} 0 & 0 & -1 \\\\ 0 & 0 & 0 \\\\ 1 & 0 & 0 \\end{pmatrix},
```

both skew-symmetric, and `S(z) = V(u) + ½v² − ½w²/c²`. The scheme evaluates every row of that form
at the centre of a box of the grid — the mean of its four corners for the value, the box's own
differences for the derivatives — which is second order in the time step and in the space step, and
which satisfies the discrete multisymplectic conservation law `δₜω + δₓκ = 0` of the form, with
`ω = UᵀKV` and `κ = UᵀLV` of two solutions of the scheme's linearisation, to round-off per box.
A forcing of the problem is added to `∂L/∂u` at the centre of each box.

# The class of densities

The example problems whose density is of that shape — `Wave`, `VectorWave` and `SineGordon` — are
integrated; a density outside the class, such as `LinearTransport`'s doubled field, raises an
`ArgumentError` when the integrator is built. The class is decided on the partial derivatives the
density supplies, never on the problem's type nor on its component count: `SineGordon`'s density is
in the class up to the constant factor `c` that its `v` term carries, and `LinearTransport` has two
components and no such shape.

# The resolution, and the state

The resolution is the problem's own: one box per `timestep` and `xstep`, and the state lives at the
nodes of the output grid, `(u, v, w)` per component, so that the trace [`top_trace`](@ref) gives and
the solution are on the grid the other methods write. The third state the scheme stores and solves
for is the slope `w = ∂ₓu`, the form's third state divided by `−c²`, and the trace carries it.

The system of one step is square: `u` at the interior nodes, `v` at every node but the first and `w`
at every node are the unknowns, and the three rows of every box are the step's equations. `u` at
both end nodes and `v` at the first node are the problem's boundary data; `v` needs one of them
because the box rows see `v` only through sums over the box, so that an alternating mode of `v` is
invisible to them and one datum fixes it. The step's initial guess is the level it starts from,
continued, and GeometricSolvers' `Newton` with an LU linear solve and the dogleg trust region of
`GeometricSolvers.DogLeg` — the solver of the tensor B-spline slab too — determines the step, so the
solve's residuals and its convergence are the run's own record.

# The energy

The energy that [`energy_error`](@ref) reports for a box scheme is the density's Hamiltonian at the
mean of each box's two nodes, summed over the boxes with the boxes' widths as weights — the midpoint
rule [`box_quadrature_weights`](@ref) gives.
"""
struct BoxScheme <: SpaceTimeMethod end

function default_solver(::BoxScheme)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

newton_cut(::BoxScheme, ::Type) = nothing

"""
    box_grid(problem) -> NamedTuple

The lengths one run of the box scheme works with: the number of nodes of the output grid, the
number of components of the field, the number of boxes between the nodes and the size of one step's
system.
"""
function box_grid(problem::LagrangianPDEProblem)
    nx = length(xgrid(problem))
    D = components(problem)
    return (; nx, D, boxes = nx - 1, unknowns = 3 * D * (nx - 1))
end

# The index of one unknown in the solver's vector, component-major: the interior nodes of `u`, then
# `v` from the second node on, then `w` at every node.
@inline function box_u_index(d::Integer, j::Integer, nx::Integer)
    return (d - 1) * (3nx - 3) + (j - 1)
end

@inline function box_v_index(d::Integer, j::Integer, nx::Integer)
    return (d - 1) * (3nx - 3) + (nx - 2) + (j - 1)
end

@inline function box_w_index(d::Integer, j::Integer, nx::Integer)
    return (d - 1) * (3nx - 3) + (2nx - 3) + j
end

"""
    box_quadrature_weights(problem)

The weights of the box scheme's quadrature, the midpoint rule: one weight per box of the output
grid, the distance between its two nodes.

The rule reads the density at the mean of a box's two nodes and not at the nodes themselves, so the
weights are the boxes' and a grid of `nx` nodes has `nx − 1` of them: the energy of a step is
`Σ Δx · H(½(zⱼ + zⱼ₊₁))`, and a node's own weight is not what this reports.
"""
function box_quadrature_weights(problem::LagrangianPDEProblem{T}) where {T}
    nodes = xgrid(problem)
    nx = length(nodes)
    weights = Vector{T}(undef, nx - 1)
    for j in 1:(nx - 1)
        weights[j] = nodes[j + 1] - nodes[j]
    end
    return weights
end

# The partial derivatives of the density with respect to `u` for all `D` components at one box
# centre. A scalar `LagrangianDensity` evaluates each component independently; a coupled density is
# called once per box and returns its `NTuple{D}` of `u` partials.
@inline function box_centre_potentials(
        density::LagrangianDensity, u_bar::NTuple{D}, v_bar::NTuple{D}, w_bar::NTuple{D},
        params, ::Val{D}) where {D}
    return ntuple(d -> derivative_u(density, u_bar[d], v_bar[d], w_bar[d], params), Val(D))
end

@inline function box_centre_potentials(
        density, u_bar::NTuple{D}, v_bar::NTuple{D}, w_bar::NTuple{D},
        params, ::Val{D}) where {D}
    return derivatives(density, u_bar, v_bar, w_bar, params).u
end

function _box_coefficients(density, p, ::Type{T}, D::Int, site, name, relative) where {T}
    if D == 1
        return box_coefficients(density, p, T, Val(1), site, name, relative)
    elseif D == 2
        return box_coefficients(density, p, T, Val(2), site, name, relative)
    elseif D == 3
        return box_coefficients(density, p, T, Val(3), site, name, relative)
    else
        return box_coefficients(density, p, T, Val(D), site, name, relative)::NTuple{2, T}
    end
end

# The centres of the boxes of the output grid, where the residual of the box scheme reads the density.
function box_centres(problem::LagrangianPDEProblem)
    nodes = xgrid(problem)
    return [(nodes[j] + nodes[j + 1]) / 2 for j in 1:(length(nodes) - 1)]
end

"""
    check_box_density(problem, points = box_centres(problem), name = "the box scheme";
        relative = false) -> (λ, c²)

The coefficients `λ` and `c²` of the density's first-order form, or an `ArgumentError` naming the
part of the class the density misses. The text begins with `name`, the method that asks.

The class is `λ(½|v|² − ½c²|w|² − V(u))` with `λ > 0`, `c² > 0` and `V` a function of `u` alone, and
it is decided by probing the partial derivatives the density itself supplies: `∂L/∂v` must be `λ v`
with one positive `λ` for every component, `∂L/∂w` must be `−λc² w` with the same `λ` and one
positive `c²`, and `∂L/∂u` must move with `u` alone. For parameters that read `x`, every probe runs
at every one of `points`, the places where the residual of the method reads the density: the centres
of the boxes for the box scheme, and the Gauss nodes of the cells for a [`CellAnsatz`](@ref). `λ`
and `λc²` must be the same at all of them; `V` may vary with `x`. A probe compares values the
density computes, so a density whose text resembles the class and whose partials are not in it — the
doubled field of a transport equation, whose `∂L/∂u` reads the other component — is refused.

The probes at one point have the tolerance `64 eps(T)` times the size of the coefficient. With
`relative = false` that size counts as at least one, so that a term of size `eps(T)` outside the
class passes; with `relative = true` there is no such floor. The comparison of `λ` and of `λc²`
between two points is relative to their own size in both cases.
"""
function check_box_density(problem::LagrangianPDEProblem{T}, points = box_centres(problem),
        name = "the box scheme"; relative = false) where {T}
    D = components(problem)
    # parameters that do not read x are the same at every point and are probed once
    at(x) = point_parameters(problem.params, x)
    site(x) = at(x) === problem.params ? "" : " at x = $x"
    # the scale of a density is free, so λ and λc² are compared relative to their own size; a unit
    # floor would accept a coefficient of size eps(T) that varies across the points
    tol(scale) = 64 * eps(T) * abs(scale)
    x1 = first(points)
    λ, slope = _box_coefficients(problem.density, at(x1), T, D, site(x1), name, relative)
    for x2 in points
        at(x2) === at(x1) && continue
        λ2, slope2 = _box_coefficients(
            problem.density, at(x2), T, D, site(x2), name, relative)
        abs(λ2 - λ) ≤ tol(λ) ||
            throw(ArgumentError("$name integrates a density with spatially constant λ; " *
                                "this density's ∂L/∂v is $λ at x = $x1 and $λ2 at x = $x2"))
        abs(slope2 - slope) ≤ tol(slope) ||
            throw(ArgumentError("$name integrates a density with spatially constant λc²; " *
                                "this density's ∂L/∂w is $slope at x = $x1 and $slope2 at x = $x2"))
    end
    c² = -slope / λ
    c² > zero(T) ||
        throw(ArgumentError("$name integrates a density λ(½|v|² − ½c²|w|² − V(u)) with " *
                            "c² > 0; this density's −(∂L/∂w)/(∂L/∂v) is $c²"))
    return λ, c²
end

# `λ` and `λc²` of the density's first-order form at the parameters `p`, once the probes of
# `check_box_density` find the density in the class there; `site` names the point in a refusal and
# `name` the method that asks. The tolerance has a floor of `64 eps(T)` unless `relative` is true.
function box_coefficients(
        density, p, ::Type{T}, ::Val{D}, site, name, relative) where {T, D}
    tol(scale) = 64 * eps(T) * max(relative ? zero(T) : one(T), abs(scale))
    grid(scale) = ones(T, 1, D) .* scale
    partials(u, v, w) = point_derivatives(density, grid(u), grid(v), grid(w), 1, p, Val(D))
    # ∂L/∂v = λ v, with one positive λ for every component
    probe = partials(one(T), one(T), zero(T))
    λ = probe.v
    first(λ) > zero(T) ||
        throw(ArgumentError("$name integrates a density λ(½|v|² − ½c²|w|² − V(u)) with " *
                            "λ > 0; this density's ∂L/∂v is $(first(λ)) at v = 1$site"))
    all(value -> abs(value - first(λ)) ≤ tol(first(λ)), λ) ||
        throw(ArgumentError("$name integrates one λ for every component of the field; " *
                            "this density's ∂L/∂v is $λ at v = 1$site"))
    doubled = partials(one(T), T(2), zero(T))
    all(value -> abs(value - 2 * first(λ)) ≤ tol(4 * first(λ)), doubled.v) ||
        throw(ArgumentError("$name integrates a density whose ∂L/∂v is λ v, linear in " *
                            "v; this density's ∂L/∂v is $(doubled.v) at v = 2 and $λ at v = 1$site"))
    moved = partials(T(2), one(T), T(2))
    all(value -> abs(value - first(λ)) ≤ tol(first(λ)), moved.v) ||
        throw(ArgumentError("$name integrates a density whose ∂L/∂v does not move with " *
                            "u or w; this density's ∂L/∂v is $(moved.v) at (u, v, w) = (2, 1, 2) " *
                            "and $λ at (u, v, w) = (1, 1, 0)$site"))
    # ∂L/∂w = −λ c² w, with one positive λ c² for every component
    slope = partials(one(T), zero(T), one(T)).w
    all(value -> abs(value - first(slope)) ≤ tol(first(slope)), slope) ||
        throw(ArgumentError("$name integrates one λc² for every component of the " *
                            "field; this density's ∂L/∂w is $slope at w = 1$site"))
    first(slope) < zero(T) ||
        throw(ArgumentError("$name integrates a density λ(½|v|² − ½c²|w|² − V(u)) with " *
                            "c² > 0; this density's ∂L/∂w is $slope at w = 1$site"))
    steeper = partials(one(T), zero(T), T(2)).w
    all(value -> abs(value - 2 * first(slope)) ≤ tol(4 * first(slope)), steeper) ||
        throw(ArgumentError("$name integrates a density whose ∂L/∂w is −λc² w, linear " *
                            "in w; this density's ∂L/∂w is $steeper at w = 2 and $slope at w = 1$site"))
    held = partials(T(2), one(T), one(T)).w
    all(value -> abs(value - first(slope)) ≤ tol(first(slope)), held) ||
        throw(ArgumentError("$name integrates a density whose ∂L/∂w does not move with " *
                            "u or v; this density's ∂L/∂w is $held at (u, v, w) = (2, 1, 1) and " *
                            "$slope at (u, v, w) = (1, 0, 1)$site"))
    # ∂L/∂u moves with u alone
    still = partials(one(T), zero(T), zero(T)).u
    others = partials(one(T), one(T), one(T)).u
    all(d -> abs(others[d] - still[d]) ≤ tol(abs(still[d]) + first(λ)), 1:D) ||
        throw(ArgumentError("$name integrates a density whose ∂L/∂u moves with u " *
                            "alone; this density's ∂L/∂u is $others at (u, v, w) = (1, 1, 1) and " *
                            "$still at (u, v, w) = (1, 0, 0)$site"))
    return convert(T, first(λ)), convert(T, first(slope))
end

# The boundary data of the level being solved: `u` at both end nodes and `v` at the first, the three
# of them per component.
#
# A problem whose side data carries `u` alone supplies no velocity datum, and the first node's `v` is
# then the value the level the step starts from holds there: the initial data's on the first step,
# and the previous step's afterwards. The first node's `v` is a datum of the scheme either way,
# because it is what removes the alternating mode of `v`; a problem that supplies none is integrated
# with the velocity it started with at that one node.
function boundary_data!(c, sol, problem::LagrangianPDEProblem)
    side = problem.bcs_function(first(sol.t), problem.params)
    held = hasproperty(side.left, :v)
    nx = c.nx
    for d in eachindex(c.left_u)
        c.left_u[d] = side.left.u[d]
        c.right_u[d] = side.right.u[d]
        c.left_v[d] = held ? side.left.v[d] : c.v[(d - 1) * nx + 1]
    end
    return nothing
end

"""
    BoxSchemeCache{ST, T}

The cache of the box scheme: the level the last step ended at, as `u`, `v` and `w` at the nodes of
the output grid and component-major; the boundary data of the level being solved; the new level the
step assembles; the solver's vector, the scratch buffer reused by [`guess_residual`](@ref), and the
record of the solve of every step. `roundoff_x` and `roundoff_b` hold the iterate and the residual
of the evaluation of [`roundoff_bound`](@ref), in the cache of element type `RunningError{T}`; they
are empty in every other cache, and take their length at the first evaluation.

`grid`, `nx` and `inv_2h` cache the output grid nodes (in the problem's element type `T`), the node
count and `1 / (2h)`. `λ` and `c²` are the coefficients of the density's first-order form, read
once when the cache is built by [`check_box_density`](@ref), which also refuses a density outside
the class.
"""
mutable struct BoxSchemeCache{ST, T} <: IntegratorCache{ST}
    u::Vector{ST}
    v::Vector{ST}
    w::Vector{ST}
    new_u::Vector{ST}
    new_v::Vector{ST}
    new_w::Vector{ST}
    left_u::Vector{ST}
    right_u::Vector{ST}
    left_v::Vector{ST}
    x::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    grid::Vector{T}
    nx::Int
    inv_2h::ST
    λ::ST
    c²::ST
end

function Cache{ST}(problem::LagrangianPDEProblem{T}, method::BoxScheme; kwargs...) where {
        ST, T}
    λ, c² = check_box_density(problem)
    grid = collect(xgrid(problem))
    nx = length(grid)
    D = components(problem)
    cells = D * nx
    nunk = 3 * D * (nx - 1)
    nscratch = ST === T ? nunk : 0
    inv_2h = inv(2 * convert(ST, timestep(problem)))
    return BoxSchemeCache{ST, T}(
        zeros(ST, cells), zeros(ST, cells), zeros(ST, cells),
        zeros(ST, cells), zeros(ST, cells), zeros(ST, cells),
        zeros(ST, D), zeros(ST, D), zeros(ST, D),
        zeros(ST, nunk), zeros(ST, nscratch), ST[], ST[],
        Int[], ST[], ST[], ST[], Bool[], 0, grid, nx, inv_2h, ST(λ), ST(c²))
end

function CacheType(ST, problem::LagrangianPDEProblem{T}, ::BoxScheme) where {T}
    BoxSchemeCache{ST, T}
end

function _residual_scratch(c::BoxSchemeCache{T}, x::AbstractVector{T}) where {T}
    return resize!(c.residual_scratch, length(x))
end

nlsolution(c::BoxSchemeCache) = c.x

function Base.show(io::IO, cache::BoxSchemeCache{ST}) where {ST}
    print(io, "BoxSchemeCache{$ST} with $(length(cache.x)) unknowns")
end

"""
    reset!(cache::BoxSchemeCache)

Clear what a run leaves behind: the step counter and the record of the steps' nonlinear solves. The
level a run starts from is the problem's initial data, which the first step reads from the solution
step, so a cache that still counted the previous run's steps would start the new one at the old
level.
"""
function reset!(c::BoxSchemeCache)
    c.steps = 0
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.bounds)
    empty!(c.converged)
    return nothing
end

"""
    solve_stats(cache::BoxSchemeCache)

The records of the steps' nonlinear solves, as the named tuple
`(; iterations, residuals, initial_residuals, bounds, converged)`, one entry per step taken since
the last [`reset!`](@ref).
"""
function solve_stats(c::BoxSchemeCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
end

"""
    top_trace(cache::BoxSchemeCache)

The trace `(u, v, w)` at the top of the last step, at the nodes of the output grid and
component-major: the solved level's field, its velocity and its slope.
"""
top_trace(c::BoxSchemeCache) = (u = vec(c.u), v = vec(c.v), w = vec(c.w))

# The new level's field at a node: the solved unknown in the interior, and the boundary datum at an
# end node.
@inline function new_u(
        x::AbstractVector, c::BoxSchemeCache, d::Integer, j::Integer, nx::Integer)
    j == 1 && return c.left_u[d]
    j == nx && return c.right_u[d]
    return x[box_u_index(d, j, nx)]
end

@inline function new_v(
        x::AbstractVector, c::BoxSchemeCache, d::Integer, j::Integer, nx::Integer)
    j == 1 && return c.left_v[d]
    return x[box_v_index(d, j, nx)]
end

@inline function new_w(
        x::AbstractVector, c::BoxSchemeCache, d::Integer, j::Integer, nx::Integer)
    return x[box_w_index(d, j, nx)]
end

# The level being solved, written into the cache's own arrays once per residual evaluation.
function assemble_new!(c::BoxSchemeCache, x::AbstractVector, problem::LagrangianPDEProblem)
    nx = c.nx
    D = components(problem)
    for d in 1:D, j in 1:nx

        i = (d - 1) * nx + j
        c.new_u[i] = new_u(x, c, d, j, nx)
        c.new_v[i] = new_v(x, c, d, j, nx)
        c.new_w[i] = new_w(x, c, d, j, nx)
    end
    return nothing
end

"""
    box_residual!(b, x, cache, problem, sol)

The residual of one step, in the solver's layout: for every component and every box, the three rows
of the first-order form at the centre of the box,

```math
\\delta_t v - c^2 \\delta_x w = -V'(u) + f / λ, \\qquad \\delta_t u = v, \\qquad \\delta_x u = w,
```

where `w` is the slope `∂ₓu` that the trace carries, `δₜ` and `δₓ` are the box's own differences,
`V'(u)` is read at the mean of the box's four corners and the problem's forcing `f` at the box's
centre, `(first(sol.t) − h/2, (x_j + x_{j+1})/2)`. `sol` is read only where the problem has a
forcing, so an unforced residual reads no time and takes `sol = nothing`. The rows are ordered
component-major, the three rows of one box together.
"""
function box_residual!(b::AbstractVector, x::AbstractVector, c::BoxSchemeCache,
        problem::LagrangianPDEProblem, sol)
    tc = problem.forcing === nothing ? zero(timestep(problem)) :
         first(sol.t) - timestep(problem) / 2
    D = components(problem)
    if D == 1
        return box_residual!(b, x, c, problem, Val(1), tc)
    elseif D == 2
        return box_residual!(b, x, c, problem, Val(2), tc)
    elseif D == 3
        return box_residual!(b, x, c, problem, Val(3), tc)
    elseif problem.density isa LagrangianDensity
        return _box_residual_scalar!(b, x, c, problem, D, tc)
    else
        return box_residual!(b, x, c, problem, Val(D), tc)
    end
end

@inline function _write_box_row!(b, c::BoxSchemeCache, problem::LagrangianPDEProblem,
        j::Int, d::Int, rows::Int, nx::Int, dx, inv_2h, λ, c², potential, f)
    offset = (d - 1) * rows
    i0 = (d - 1) * nx + j
    i1 = i0 + 1
    # the four corners of the box, the level being solved second
    ua = c.u[i0]
    ub = c.new_u[i0]
    uc = c.u[i1]
    ud = c.new_u[i1]
    va = c.v[i0]
    vb = c.new_v[i0]
    vc = c.v[i1]
    vd = c.new_v[i1]
    wa = c.w[i0]
    wb = c.new_w[i0]
    wc = c.w[i1]
    wd = c.new_w[i1]
    row = ((vb + vd) - (va + vc)) * inv_2h - c² * ((wc + wd) - (wa + wb)) / (2dx) -
          potential / λ
    if f !== nothing
        # `λ` is the cache's, a `Dual` with zero partials inside the Jacobian; its value
        # alone keeps a non-finite forcing out of the row's partials.
        row -= forcing_component(problem, f, d) / value(λ)
    end
    b[offset + 3(j - 1) + 1] = row
    b[offset + 3(j - 1) + 2] = ((ub + ud) - (ua + uc)) * inv_2h -
                               (va + vb + vc + vd) / 4
    b[offset + 3(j - 1) + 3] = ((uc + ud) - (ua + ub)) / (2dx) -
                               (wa + wb + wc + wd) / 4
    return nothing
end

# Scalar `LagrangianDensity` fallback for `D > 3`: components are independent, so each component
# evaluates `derivative_u` directly without building a runtime `Val(D)`.
function _box_residual_scalar!(b::AbstractVector, x::AbstractVector, c::BoxSchemeCache,
        problem::LagrangianPDEProblem, D::Int, tc)
    grid = c.grid
    nx = c.nx
    inv_2h = c.inv_2h
    λ = c.λ
    c² = c.c²
    density = problem.density
    params = problem.params
    rows = 3 * (nx - 1)
    assemble_new!(c, x, problem)
    for j in 1:(nx - 1)
        dx = grid[j + 1] - grid[j]
        x_mid = (grid[j] + grid[j + 1]) / 2
        box_params = point_parameters(params, x_mid)
        f = problem.forcing === nothing ? nothing : forcing_value(problem, tc, x_mid)
        for d in 1:D
            potential = derivative_u(density,
                box_corner_mean(c.u, c.new_u, d, j, nx),
                box_corner_mean(c.v, c.new_v, d, j, nx),
                box_corner_mean(c.w, c.new_w, d, j, nx), box_params)
            _write_box_row!(b, c, problem, j, d, rows, nx, dx, inv_2h, λ, c², potential, f)
        end
    end
    return nothing
end

function box_residual!(b::AbstractVector, x::AbstractVector, c::BoxSchemeCache,
        problem::LagrangianPDEProblem, ::Val{D}, tc) where {D}
    grid = c.grid
    nx = c.nx
    inv_2h = c.inv_2h
    λ = c.λ
    c² = c.c²
    density = problem.density
    params = problem.params
    rows = 3 * (nx - 1)
    assemble_new!(c, x, problem)
    for j in 1:(nx - 1)
        # the width of the box on the grid, which is `xstep` only where `xstep` divides the span
        dx = grid[j + 1] - grid[j]
        x_mid = (grid[j] + grid[j + 1]) / 2
        box_params = point_parameters(params, x_mid)
        # the forcing at the box's centre, one call for every component
        f = problem.forcing === nothing ? nothing : forcing_value(problem, tc, x_mid)
        u_bar = ntuple(e -> box_corner_mean(c.u, c.new_u, e, j, nx), Val(D))
        v_bar = ntuple(e -> box_corner_mean(c.v, c.new_v, e, j, nx), Val(D))
        w_bar = ntuple(e -> box_corner_mean(c.w, c.new_w, e, j, nx), Val(D))
        potentials = box_centre_potentials(density, u_bar, v_bar, w_bar, box_params, Val(D))
        for d in 1:D
            _write_box_row!(
                b, c, problem, j, d, rows, nx, dx, inv_2h, λ, c², potentials[d], f)
        end
    end
    return nothing
end

@inline function box_corner_mean(old::AbstractVector, new::AbstractVector, e::Integer,
        j::Integer, nx::Integer)
    k = (e - 1) * nx + j
    m = k + 1
    return (old[k] + new[k] + old[m] + new[m]) / 4
end

"""
    residual!(b, x, sol, params, int)

The nonlinear residual of one step of a box scheme, in the solver's own layout.

The level the step starts from, and the boundary data of the level it solves, live in the cache of
the problem's element type; when the solver evaluates at another element type (`c !== data`), they
are copied into the cache the solver works in, as the slab integrator copies its coupling's data,
so that an evaluation at the solver's element type reads neither a stale level nor an allocation.
"""
function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:BoxScheme, <:LagrangianPDEProblem}) where {ST}
    data = cache(int)
    c = cache(int, ST)
    if c !== data
        copyto!(c.u, data.u)
        copyto!(c.v, data.v)
        copyto!(c.w, data.w)
        copyto!(c.left_u, data.left_u)
        copyto!(c.right_u, data.right_u)
        copyto!(c.left_v, data.left_v)
    end
    box_residual!(b, x, c, problem(int), sol)
    return nothing
end

"""
    initial_guess!(sol, history, params, int)

The initial guess of one step: the level it starts from, continued.

A box scheme's step is a nonlinear solve, and the previous level is the closest thing the method has
to an answer for the new one: the two are one time step apart, so the guess differs from the
solution by the size of a step's change.
"""
function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:BoxScheme, <:LagrangianPDEProblem})
    c = cache(int)
    p = problem(int)
    if c.steps == 0
        copyto!(c.u, sol.u)
        copyto!(c.v, sol.v)
        copyto!(c.w, sol.w)
    end
    nx = c.nx
    D = components(p)
    for d in 1:D, j in 1:nx

        i = (d - 1) * nx + j
        (j > 1 && j < nx) && (c.x[box_u_index(d, j, nx)] = c.u[i])
        j > 1 && (c.x[box_v_index(d, j, nx)] = c.v[i])
        c.x[box_w_index(d, j, nx)] = c.w[i]
    end
    return nothing
end

"""
    integrate_step!(sol, history, params, int)

One box step: the boundary data of the new level is read from the problem, the integrator's
nonlinear solver determines the step's unknowns, the cache records the solve, and [`update!`](@ref)
writes the solved level into the solution and the cache.

The convergence of the step is recorded under `residual ≤ f_abstol + f_reltol · r₀ + β`, with the
tolerances of the method's own solver options and the [`roundoff_bound`](@ref) `β` of the step's
residual at its guess, exactly as the slab integrator records it; the solve stops at that bound
through [`solve_bounded!`](@ref). The step returns the `GeometricSolvers.SolverStatus` of the
solve, which GeometricIntegratorsBase's run acts on; a step whose status is `NONFINITE` or
`SINGULAR` records nothing and updates nothing.
"""
function integrate_step!(sol, history, params,
        int::GeometricIntegrator{<:BoxScheme, <:LagrangianPDEProblem})
    c = cache(int)
    p = problem(int)
    c.steps == 0 && read_initial_level!(c, sol)
    boundary_data!(c, sol, p)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol, params, int)
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    rf = step_residual(solver(int).prob, status, x, sol, params, int)
    record_step!(c, status, rf, r₀, β, solver(int).options)
    update!(sol, params, x, int)
    return status
end

# The first step of a run starts at the problem's initial data, which the solution step holds.
function read_initial_level!(c::BoxSchemeCache, sol)
    copyto!(c.u, sol.u)
    copyto!(c.v, sol.v)
    copyto!(c.w, sol.w)
    return nothing
end

"""
    update!(sol, params, x, int)

Write the solved level into the solution step: the field, its velocity and its slope, at the nodes of
the output grid and component-major, which is also the trace [`top_trace`](@ref) gives.
"""
function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:BoxScheme, <:LagrangianPDEProblem}) where {ST}
    c = cache(int, ST)
    p = problem(int)
    assemble_new!(c, x, p)
    copyto!(sol.u, c.new_u)
    copyto!(sol.v, c.new_v)
    copyto!(sol.w, c.new_w)
    copyto!(c.u, c.new_u)
    copyto!(c.v, c.new_v)
    copyto!(c.w, c.new_w)
    c.steps += 1
    return nothing
end

# Validate a trace or tangent state `(u, v, w)` for a box scheme run of element type `T` and total
# nodal count `ntotal = D * nx`.
function _check_box_state(state, label::AbstractString, ::Type{T},
        ntotal::Integer) where {T <: AbstractFloat}
    for name in (:u, :v, :w)
        hasfield(typeof(state), name) ||
            throw(ArgumentError("$label must carry fields u, v and w; missing $name"))
        arr = getfield(state, name)
        arr isa AbstractVector ||
            throw(ArgumentError("$label.$name must be an AbstractVector, got $(typeof(arr))"))
        eltype(arr) === T ||
            throw(ArgumentError("$label.$name has element type $(eltype(arr)), expected $T"))
        length(arr) == ntotal ||
            throw(DimensionMismatch("$label.$name has length $(length(arr)), expected $ntotal"))
        all(isfinite, arr) ||
            throw(ArgumentError("$label.$name contains non-finite values"))
    end
    return nothing
end

# Potential Hessian `H[d, e] = ∂²L / (∂u_d ∂u_e)` at one box centre `(u_bar, v_bar, w_bar)` with
# parameters `box_params` (already evaluated at the box midpoint via `point_parameters`), written
# into `H` without heap allocations. A `LagrangianDensity` applies component-by-component so its
# Hessian is diagonal; a general coupled density receives an `NTuple{D}` of `D`-partial `Dual`
# numbers in one pass.
function box_potential_hessian!(H::Matrix{T}, density::LagrangianDensity,
        u_bar::NTuple{D}, v_bar::NTuple{D}, w_bar::NTuple{D},
        box_params, ::Val{D}) where {D, T}
    fill!(H, zero(T))
    for d in 1:D
        u_dual = Dual{Tag{typeof(box_potential_hessian!), T}}(convert(T, u_bar[d]), one(T))
        du = derivative_u(density, u_dual, v_bar[d], w_bar[d], box_params)
        H[d, d] = convert(T, dual_partials(du, 1))
    end
    return H
end

function box_potential_hessian!(H::Matrix{T}, density,
        u_bar::NTuple{D}, v_bar::NTuple{D}, w_bar::NTuple{D},
        box_params, ::Val{D}) where {D, T}
    u_dual = ntuple(
        k -> Dual{Tag{typeof(box_potential_hessian!), T}}(
            convert(T, u_bar[k]),
            Partials(ntuple(e -> k == e ? one(T) : zero(T), Val(D)))),
        Val(D))
    du = derivatives(density, u_dual, v_bar, w_bar, box_params).u
    for d in 1:D, e in 1:D

        H[d, e] = convert(T, dual_partials(du[d], e))
    end
    return H
end

# Assemble the linearised Preissmann box Jacobian `A` (with respect to the top-level unknowns) and
# propagate a tuple of bottom-level tangent states `δz0s` to their unique top-level tangent states
# under homogeneous boundary perturbations `δu₁ = δuₙₓ = 0` and `δv₁ = 0`.
function box_tangent_steps(problem::LagrangianPDEProblem{T}, λ::T, c²::T,
        state0, state1, δz0s::NTuple{K, Any}) where {T, K}
    D = components(problem)
    if D == 1
        return box_tangent_steps(problem, λ, c², state0, state1, δz0s, Val(1))
    elseif D == 2
        return box_tangent_steps(problem, λ, c², state0, state1, δz0s, Val(2))
    elseif D == 3
        return box_tangent_steps(problem, λ, c², state0, state1, δz0s, Val(3))
    else
        return box_tangent_steps(
            problem, λ, c², state0, state1, δz0s,
            Val(D))::NTuple{
            K, NamedTuple{(:u, :v, :w), NTuple{3, Vector{T}}}}
    end
end

# Box-interleaved row and column permutations for the Preissmann box tangent matrix `A`:
# grouping the `3D` equations of each box `j` and the unknowns of each spatial node `j` yields
# lower bandwidth at most `5D - 1` and upper bandwidth at most `4D - 1`.
function _box_tangent_interleaved_perms(nx::Int, D::Int)
    nb = nx - 1
    nunk = 3 * D * nb
    rows_per_comp = 3 * nb
    row_perm = Vector{Int}(undef, nunk)
    col_perm = Vector{Int}(undef, nunk)
    for j in 1:nb, d in 1:D

        r0 = (d - 1) * rows_per_comp + 3 * (j - 1)
        p0 = ((j - 1) * D + (d - 1)) * 3
        row_perm[r0 + 1] = p0 + 1
        row_perm[r0 + 2] = p0 + 2
        row_perm[r0 + 3] = p0 + 3
    end
    for d in 1:D
        col_perm[box_w_index(d, 1, nx)] = d
        for j in 2:(nx - 1)
            c0 = D + 3 * D * (j - 2) + 3 * (d - 1)
            col_perm[box_u_index(d, j, nx)] = c0 + 1
            col_perm[box_v_index(d, j, nx)] = c0 + 2
            col_perm[box_w_index(d, j, nx)] = c0 + 3
        end
        c_end = D + 3 * D * (nx - 2) + 2 * (d - 1)
        col_perm[box_v_index(d, nx, nx)] = c_end + 1
        col_perm[box_w_index(d, nx, nx)] = c_end + 2
    end
    return row_perm, col_perm
end

# Solve the sparse box tangent system `A * X = B` in place of `B`, without upcasting `Float32` to
# `Float64`: UMFPACK (`LinearAlgebra.lu`) for `Float64`/`ComplexF64`, native-`Float32` `O(D² n)`
# banded pivoted LU (`LAPACK.gbtrf!` + `LAPACK.gbtrs!` under box-interleaved ordering, stored with
# bandwidths `(5D, 4D)`, which hold the bandwidths `(5D - 1, 4D - 1)` above) for `Float32`, and
# dense fallback for generic `AbstractFloat` (including `BigFloat`).
function _solve_box_tangent!(
        A::SparseMatrixCSC{T, Int}, B::Matrix{T}, ::Int, ::Int) where {
        T <: Union{Float64, ComplexF64}}
    size(B, 2) == 0 && return B
    return ldiv!(lu(A), B)
end

function _solve_box_tangent!(
        A::SparseMatrixCSC{Float32, Int}, B::Matrix{Float32}, nx::Int, D::Int)
    size(B, 2) == 0 && return B
    nunk = size(A, 1)
    kl = min(5 * D, max(0, nunk - 1))
    ku = min(4 * D, max(0, nunk - 1))
    row_perm, col_perm = _box_tangent_interleaved_perms(nx, D)
    AB = zeros(Float32, 2 * kl + ku + 1, nunk)
    diag_row = kl + ku + 1
    rv = rowvals(A)
    nz = nonzeros(A)
    for c in 1:nunk
        pc = col_perm[c]
        for ptr in nzrange(A, c)
            pr = row_perm[rv[ptr]]
            AB[diag_row + pr - pc, pc] += nz[ptr]
        end
    end
    B_perm = Matrix{Float32}(undef, nunk, size(B, 2))
    for k in axes(B, 2), r in 1:nunk

        B_perm[row_perm[r], k] = B[r, k]
    end
    AB_fac, ipiv = gbtrf!(kl, ku, nunk, AB)
    gbtrs!('N', kl, ku, nunk, AB_fac, ipiv, B_perm)
    for k in axes(B, 2), c in 1:nunk

        B[c, k] = B_perm[col_perm[c], k]
    end
    return B
end

function _solve_box_tangent!(
        A::SparseMatrixCSC{T, Int}, B::Matrix{T}, ::Int, ::Int) where {T <: AbstractFloat}
    size(B, 2) == 0 && return B
    return ldiv!(lu(Matrix(A)), B)
end

function box_tangent_steps(problem::LagrangianPDEProblem{T}, λ::T, c²::T,
        state0, state1, δz0s::NTuple{K, Any}, ::Val{D}) where {T, K, D}
    grid = xgrid(problem)
    bg = box_grid(problem)
    nx, nunk = bg.nx, bg.unknowns
    ntotal = D * nx
    h = timestep(problem)
    density = problem.density
    params = problem.params
    rows = 3 * (nx - 1)
    nnz_est = (12 + 2 * D) * D * (nx - 1)
    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    sizehint!(I_idx, nnz_est)
    sizehint!(J_idx, nnz_est)
    sizehint!(V_val, nnz_est)
    B = zeros(T, nunk, K)
    H = Matrix{T}(undef, D, D)
    inv_2h = inv(2 * h)
    quarter = T(0.25)
    @inline function push_entry!(r::Int, col::Int, val::T)
        push!(I_idx, r)
        push!(J_idx, col)
        push!(V_val, val)
        return nothing
    end
    for j in 1:(nx - 1)
        dx = grid[j + 1] - grid[j]
        inv_2dx = inv(2 * dx)
        x_mid = (grid[j] + grid[j + 1]) / 2
        box_params = point_parameters(params, x_mid)
        u_bar = ntuple(e -> box_corner_mean(state0.u, state1.u, e, j, nx), Val(D))
        v_bar = ntuple(e -> box_corner_mean(state0.v, state1.v, e, j, nx), Val(D))
        w_bar = ntuple(e -> box_corner_mean(state0.w, state1.w, e, j, nx), Val(D))
        box_potential_hessian!(H, density, u_bar, v_bar, w_bar, box_params, Val(D))
        for d in 1:D
            offset = (d - 1) * rows
            r1 = offset + 3 * (j - 1) + 1
            r2 = r1 + 1
            r3 = r1 + 2
            # Row 1: λ (v_j¹ + v_{j+1}¹ - v_j⁰ - v_{j+1}⁰)/(2h)
            #        - λc² (w_{j+1}⁰ + w_{j+1}¹ - w_j⁰ - w_j¹)/(2dx)
            #        - ¼ Σ_e H[d, e] (u_j⁰ + u_j¹ + u_{j+1}⁰ + u_{j+1}¹) = 0
            j > 1 && push_entry!(r1, box_v_index(d, j, nx), λ * inv_2h)
            push_entry!(r1, box_v_index(d, j + 1, nx), λ * inv_2h)
            push_entry!(r1, box_w_index(d, j, nx), λ * c² * inv_2dx)
            push_entry!(r1, box_w_index(d, j + 1, nx), -λ * c² * inv_2dx)
            for e in 1:D
                hde = quarter * H[d, e]
                j > 1 && push_entry!(r1, box_u_index(e, j, nx), -hde)
                j + 1 < nx && push_entry!(r1, box_u_index(e, j + 1, nx), -hde)
            end
            # Row 2: (u_j¹ + u_{j+1}¹ - u_j⁰ - u_{j+1}⁰)/(2h) - ¼(v_j⁰ + v_j¹ + v_{j+1}⁰ + v_{j+1}¹) = 0
            j > 1 && push_entry!(r2, box_u_index(d, j, nx), inv_2h)
            j + 1 < nx && push_entry!(r2, box_u_index(d, j + 1, nx), inv_2h)
            j > 1 && push_entry!(r2, box_v_index(d, j, nx), -quarter)
            push_entry!(r2, box_v_index(d, j + 1, nx), -quarter)
            # Row 3: (u_{j+1}⁰ + u_{j+1}¹ - u_j⁰ - u_j¹)/(2dx) - ¼(w_j⁰ + w_j¹ + w_{j+1}⁰ + w_{j+1}¹) = 0
            j > 1 && push_entry!(r3, box_u_index(d, j, nx), -inv_2dx)
            j + 1 < nx && push_entry!(r3, box_u_index(d, j + 1, nx), inv_2dx)
            push_entry!(r3, box_w_index(d, j, nx), -quarter)
            push_entry!(r3, box_w_index(d, j + 1, nx), -quarter)

            i0 = (d - 1) * nx + j
            i1 = i0 + 1
            for k in 1:K
                δ = δz0s[k]
                hsum = zero(T)
                for e in 1:D
                    ie0 = (e - 1) * nx + j
                    hsum += H[d, e] * (δ.u[ie0] + δ.u[ie0 + 1])
                end
                B[r1, k] = λ * inv_2h * (δ.v[i0] + δ.v[i1]) +
                           λ * c² * inv_2dx * (δ.w[i1] - δ.w[i0]) +
                           quarter * hsum
                B[r2, k] = inv_2h * (δ.u[i0] + δ.u[i1]) + quarter * (δ.v[i0] + δ.v[i1])
                B[r3, k] = inv_2dx * (δ.u[i0] - δ.u[i1]) + quarter * (δ.w[i0] + δ.w[i1])
            end
        end
    end
    A = sparse(I_idx, J_idx, V_val, nunk, nunk)
    X = _solve_box_tangent!(A, B, nx, D)
    return ntuple(Val(K)) do k
        u1 = zeros(T, ntotal)
        v1 = zeros(T, ntotal)
        w1 = zeros(T, ntotal)
        for d in 1:D, j in 1:nx

            idx = (d - 1) * nx + j
            (j > 1 && j < nx) && (u1[idx] = X[box_u_index(d, j, nx), k])
            j > 1 && (v1[idx] = X[box_v_index(d, j, nx), k])
            w1[idx] = X[box_w_index(d, j, nx), k]
        end
        (u = u1, v = v1, w = w1)
    end
end

# Local discrete multisymplectic 2-form conservation-law residual per box:
#   (ω_{n+1, j+1/2} - ω_{n, j+1/2}) / Δt + (κ_{n+1/2, j+1} - κ_{n+1/2, j}) / Δx.
function box_multisymplectic_form_residual!(out::AbstractVector{T},
        problem::LagrangianPDEProblem{T}, λ::T, c²::T,
        δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    grid = xgrid(problem)
    bg = box_grid(problem)
    nx, D = bg.nx, bg.D
    dt = timestep(problem)
    half = T(0.5)
    λc² = λ * c²
    for j in 1:(nx - 1)
        dx = grid[j + 1] - grid[j]
        ω0 = zero(T)
        ω1 = zero(T)
        κL = zero(T)
        κR = zero(T)
        for d in 1:D
            i0 = (d - 1) * nx + j
            i1 = i0 + 1
            u1_0 = half * (δz1_0.u[i0] + δz1_0.u[i1])
            v1_0 = half * (δz1_0.v[i0] + δz1_0.v[i1])
            u2_0 = half * (δz2_0.u[i0] + δz2_0.u[i1])
            v2_0 = half * (δz2_0.v[i0] + δz2_0.v[i1])
            ω0 += λ * (u1_0 * v2_0 - v1_0 * u2_0)

            u1_1 = half * (δz1_1.u[i0] + δz1_1.u[i1])
            v1_1 = half * (δz1_1.v[i0] + δz1_1.v[i1])
            u2_1 = half * (δz2_1.u[i0] + δz2_1.u[i1])
            v2_1 = half * (δz2_1.v[i0] + δz2_1.v[i1])
            ω1 += λ * (u1_1 * v2_1 - v1_1 * u2_1)

            u1_L = half * (δz1_0.u[i0] + δz1_1.u[i0])
            w1_L = half * (δz1_0.w[i0] + δz1_1.w[i0])
            u2_L = half * (δz2_0.u[i0] + δz2_1.u[i0])
            w2_L = half * (δz2_0.w[i0] + δz2_1.w[i0])
            κL -= λc² * (u1_L * w2_L - w1_L * u2_L)

            u1_R = half * (δz1_0.u[i1] + δz1_1.u[i1])
            w1_R = half * (δz1_0.w[i1] + δz1_1.w[i1])
            u2_R = half * (δz2_0.u[i1] + δz2_1.u[i1])
            w2_R = half * (δz2_0.w[i1] + δz2_1.w[i1])
            κR -= λc² * (u1_R * w2_R - w1_R * u2_R)
        end
        out[j] = (ω1 - ω0) / dt + (κR - κL) / dx
    end
    return out
end

function box_multisymplectic_form_residual(problem::LagrangianPDEProblem{T}, λ::T, c²::T,
        δz1_0, δz1_1, δz2_0, δz2_1) where {T}
    out = Vector{T}(undef, box_grid(problem).boxes)
    return box_multisymplectic_form_residual!(
        out, problem, λ, c², δz1_0, δz1_1, δz2_0, δz2_1)
end
