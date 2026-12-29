# =====================================================================================
# The discontinuous space-time cells: on each cell of a slab, the polynomials up to a total degree
# and a fixed pair of features that travel at the characteristic speed of the problem's density. The
# coupling of the cells is in `couplings/face_multipliers.jl`.
# =====================================================================================

"""
    CharacteristicPair(σ, w)

The pair of features `σ(w (ξ - r τ))` and `σ(w (ξ + r τ))` of a cell of a [`CellAnsatz`](@ref), in
the coordinates `ξ, τ ∈ [-1, 1]` of the cell in space and in time, with `r = c h/Δx` the step ratio.
The features travel at the characteristic speeds `c` and `-c` of the problem's density, and each has
the profile `σ(w ξ)` at the middle of the slab. The weight `w` is fixed before the solve and is the
same in every cell.

`σ` is a function of one real number that also takes a `ForwardDiff` dual, and `w` a finite real
number. `CharacteristicPair(tanh, 2)` is a pair of neurons, and `CharacteristicPair(z -> z^5, 1)` a
pair of travelling powers.
"""
struct CharacteristicPair{F, W <: Real}
    σ::F
    w::W

    function CharacteristicPair(σ::F, w::Real) where {F}
        (w isa Bool || !isfinite(w)) && throw(ArgumentError(
            "the weight of a CharacteristicPair must be a finite real number, got $w"))
        return new{F, typeof(w)}(σ, w)
    end
end

"""
    CellAnsatz(; degree, ncells, xspan, x_boundary = Periodic(), features = nothing, n = nothing)

A field that is discontinuous across the cells of a slab. The space interval `xspan` is split into
`ncells` cells of the width `Δx`. On each cell of each slab the field is a linear combination of the
polynomials in the cell's time and space coordinates of total degree at most `degree`, an integer of
at least 2, and of the two functions of `features`, a [`CharacteristicPair`](@ref); with
`features = nothing` it is a polynomial. The coupling [`FaceMultipliers`](@ref) ties the cells to
each other.

The interval is periodic: `x_boundary = Periodic()` is the only value, and the side data of the
problem are not read. The initial `u`, `v` and `w` must agree at the two ends.

`n` is the number of Gauss nodes per direction and cell, at least `degree + 1`. `n = nothing` takes
`degree + 8` nodes for polynomials and `degree + 16` with features. The rule is exact for the
quadratic terms of polynomials, and not for those of features. The number of nodes that a pair needs
grows with `w` and with the steepness of `σ`, and `n = degree + 1` can lose the order of the cell.

The step ratio `r = c h/Δx`, with `c` the characteristic speed and `h` the time step, must stay
below a limit that depends on the cell. For degree 4 with `FaceMultipliers(3, 3)` and
`CharacteristicPair(tanh, 2)` it is 0.175, a margin below 0.2, up to which a scan finds no growth.
The integrator scans its own step ratio with V = 0 when it is built. It warns where one of 720
phases of a wave grows by a factor above `1 + 1e-5` per step and, for this cell, above 0.175. A
growth between two phases, or by a smaller factor, gives no warning. The run goes on after a
warning: every step can converge while the field grows. The page *The space-time cells* of the
manual gives the limits of other cells.

The coefficients of a cell belong to a basis that is orthonormal in the sum of the `L²` products of
the field and of its derivatives with respect to the two coordinates of the cell.
"""
struct CellAnsatz{T <: AbstractFloat, F <: Union{Nothing, CharacteristicPair}} <:
       SpaceTimeAnsatz
    degree::Int
    ncells::Int
    xspan::Tuple{T, T}
    x_boundary::Periodic
    features::F
    nodes::Vector{T}
    weights::Vector{T}
    space_nodes::Vector{T}
    space_weights::Vector{T}
end

function CellAnsatz(; degree, ncells, xspan, x_boundary = Periodic(), features = nothing,
        n = nothing)
    p = _cell_count(degree, 2, "degree")
    N = _cell_count(ncells, 1, "ncells")
    order = n === nothing ? p + (features === nothing ? 8 : 16) : _cell_count(n, p + 1, "n")
    x_boundary isa Periodic || throw(ArgumentError(
        "CellAnsatz takes x_boundary = Periodic(), got $x_boundary"))
    features isa Union{Nothing, CharacteristicPair} || throw(ArgumentError(
        "features must be nothing or a CharacteristicPair, got $features"))
    (length(xspan) == 2 && all(x -> x isa Real && !(x isa Bool), xspan)) ||
        throw(ArgumentError("xspan must hold two real numbers, got $xspan"))
    a, b = float.(promote(xspan...))
    (isfinite(b - a) && a < b) || throw(ArgumentError(
        "xspan must be a finite interval (a, b) with a < b, got $xspan"))
    T = typeof(a)
    nodes, weights = gauss_legendre(order, T)
    Δ = (b - a) / N
    space_nodes = [a + (k - 1 + s) * Δ for s in nodes, k in 1:N]
    return CellAnsatz{T, typeof(features)}(
        p, N, (a, b), x_boundary, features, nodes, weights,
        vec(space_nodes), repeat(Δ .* weights, N))
end

# The integer argument `name`, or an `ArgumentError` where it is no integer of at least `least`. The
# upper limit keeps the sums of the counts inside `Int`.
function _cell_count(value, least, name)
    (value isa Integer && !(value isa Bool) && least ≤ value ≤ typemax(Int32)) ||
        throw(ArgumentError("$name must be an integer of at least $least and at most " *
                            "$(typemax(Int32)), got $value"))
    return Int(value)
end

degree(a::CellAnsatz) = a.degree
ncells(a::CellAnsatz) = a.ncells
xspan(a::CellAnsatz) = a.xspan
x_boundary(a::CellAnsatz) = a.x_boundary
cell_width(a::CellAnsatz) = (a.xspan[2] - a.xspan[1]) / a.ncells
space_quadrature_nodes(a::CellAnsatz) = a.space_nodes
space_quadrature_weights(a::CellAnsatz) = a.space_weights
is_linear_in_coefficients(::CellAnsatz) = true
direct_method(::CellAnsatz, ::Type) = GeometricSolvers.LUFactorization()

"""The number of functions of one cell: the polynomials and the features."""
function cell_functions(a::CellAnsatz)
    return (a.degree + 1) * (a.degree + 2) ÷ 2 + (a.features === nothing ? 0 : 2)
end

function nunknowns(a::CellAnsatz, ::SlabCoupling, ::LagrangianPDEProblem)
    return cell_functions(a) * a.ncells
end

function Base.show(io::IO, a::CellAnsatz{T}) where {T}
    print(io, "CellAnsatz{$T} of degree $(a.degree) on $(a.ncells) cells, ",
        "$(cell_functions(a)) functions per cell, x ∈ $(a.xspan), $(a.x_boundary)")
end

# The Legendre polynomials of degree 0 to `n` at `z`, and their derivatives.
function legendre_values(n::Integer, z::T) where {T}
    P, dP = zeros(T, n + 1), zeros(T, n + 1)
    P[1] = one(T)
    for k in 1:n
        P[k + 1] = k == 1 ? z : ((2k - 1) * z * P[k] - (k - 1) * P[k - 1]) / k
        dP[k + 1] = k * P[k] + z * dP[k]
    end
    return P, dP
end

# The functions of a cell before their orthonormalisation, at the points `(τ, ξ)` of `points`: the
# products of Legendre polynomials, then the features. The three matrices, with a row per point,
# hold the values and the derivatives with respect to `τ` and `ξ`.
function raw_cell_basis(a::CellAnsatz, r::W, points) where {W}
    B = ntuple(_ -> zeros(W, length(points), cell_functions(a)), 3)
    for (i, (τ, ξ)) in enumerate(points)
        P, dP = legendre_values(a.degree, τ)
        Q, dQ = legendre_values(a.degree, ξ)
        column = 0
        for total in 0:(a.degree), j in 0:total

            column += 1
            k = total - j
            B[1][i, column] = P[k + 1] * Q[j + 1]
            B[2][i, column] = dP[k + 1] * Q[j + 1]
            B[3][i, column] = P[k + 1] * dQ[j + 1]
        end
        a.features === nothing && continue
        σ, w = a.features.σ, convert(W, a.features.w)
        for speed in (r, -r)
            column += 1
            z = w * (ξ - speed * τ)
            slope = w * ForwardDiff.derivative(σ, z)
            B[1][i, column] = σ(z)
            B[2][i, column] = -speed * slope
            B[3][i, column] = slope
        end
    end
    return B
end

"""
    CellBasis{T, W, A}

The orthonormal basis of a cell of the ansatz `A` on a problem: the coefficient `λ` of the density,
the step ratio `ratio = c h/Δx`, and `transform`, the inverse of the triangular factor that takes
the functions of the cell to the basis. The basis is computed in `W`, the wider of `T` and
`Float64`, because the two features approach each other as the ratio goes to zero.
"""
struct CellBasis{T, W, A <: CellAnsatz{T}}
    ansatz::A
    λ::T
    ratio::W
    transform::Matrix{W}
end

function CellBasis(a::CellAnsatz{T}, problem::LagrangianPDEProblem) where {T}
    W = promote_type(T, Float64)
    λ, c² = check_cell_density(problem, a)
    r = sqrt(W(c²)) * W(timestep(problem)) / W(cell_width(a))
    x, w = gauss_legendre(length(a.nodes), W)
    B = raw_cell_basis(a, r, [(2t - 1, 2s - 1) for s in x for t in x])
    root = [sqrt(ws * wt) for ws in w for wt in w]
    A = reduce(vcat, map(M -> root .* M, B))
    all(isfinite, A) || throw(ArgumentError(
        "the features of the CellAnsatz are not finite on a cell at the step ratio c h/Δx = $r"))
    R = UpperTriangular(qr(A).R)
    # what a function adds to the functions before it, relative to its own size
    added = [abs(R[j, j]) / norm(view(A, :, j)) for j in axes(A, 2)]
    all(>(sqrt(eps(W))), added) || throw(ArgumentError(
        "the features of the CellAnsatz add no function to the polynomials of total degree " *
        "$(a.degree) at the step ratio c h/Δx = $r; take another σ or w, or features = nothing"))
    return CellBasis{T, W, typeof(a)}(a, λ, r, inv(R))
end

# The orthonormal functions of the cell and their derivatives with respect to `τ` and `ξ` at the
# points `(τ, ξ)` of `points`, as three matrices with a row per point.
function cell_values(b::CellBasis{T}, points) where {T}
    return map(M -> Matrix{T}(M * b.transform), raw_cell_basis(b.ansatz, b.ratio, points))
end

"""
    CellEvaluation{T}

The functions of the cells at the top of the slab, at a set of points of the space interval. The
field at the point `i` is the mean of its values in the cells `cells[1, i]` and `cells[2, i]`: on a
face these are the cells on its two sides, and inside a cell both are that cell. `value`,
`time_slope` and `space_slope`, indexed `[function, side, point]`, hold the functions and their
derivatives with respect to the two coordinates of the cell.
"""
struct CellEvaluation{T}
    points::Vector{T}
    cells::Matrix{Int}
    value::Array{T, 3}
    time_slope::Array{T, 3}
    space_slope::Array{T, 3}
end

evaluation_points(e::CellEvaluation) = e.points

# `at` holds the coordinates `(τ, ξ)` of each point in its two cells, one after the other.
function CellEvaluation(
        b::CellBasis{T}, points::AbstractVector, cells::Matrix{Int}, at) where {T}
    tables = map(M -> reshape(permutedims(M), :, 2, length(points)), cell_values(b, at))
    return CellEvaluation{T}(collect(T, points), cells, tables...)
end

# At the nodes of the space quadrature. The cell of a node and its coordinate there are known, so
# that no node counts as a point on a face, however close to it the first node of a cell lies.
function node_evaluation(b::CellBasis{T, W}) where {T, W}
    a = b.ansatz
    x = first(gauss_legendre(length(a.nodes), W))
    cells = [k for side in 1:2, s in x, k in 1:(a.ncells)]
    at = [(one(W), 2s - 1) for side in 1:2, s in x, k in 1:(a.ncells)]
    return CellEvaluation(b, a.space_nodes, reshape(cells, 2, :), vec(at))
end

# At the points of the output grid.
function CellEvaluation(b::CellBasis{T, W}, points::AbstractVector) where {T, W}
    a = b.ansatz
    np, N = length(points), a.ncells
    cells, at = zeros(Int, 2, np), Vector{Tuple{W, W}}(undef, 2np)
    if points isa AbstractRange && np ≥ 2 &&
       first(points) == a.xspan[1] && last(points) == a.xspan[2]
        M = Int128(np - 1)
        for i in 1:np
            face, r = divrem(widemul(i - 1, N), M)
            if r == 0
                f = Int(face)
                cells[:, i] .= mod1(f, N), mod1(f + 1, N)
                at[2i - 1], at[2i] = (one(W), one(W)), (one(W), -one(W))
            else
                k = Int(face) + 1
                cells[:, i] .= k
                at[2i - 1] = at[2i] = (one(W), 2 * (W(r) / W(M)) - one(W))
            end
        end
    else
        left, right = W(a.xspan[1]), W(a.xspan[2])
        Δ = (right - left) / N
        faces = range(a.xspan[1], a.xspan[2]; length = N + 1)
        for (i, x) in enumerate(points)
            s = (W(x) - left) / Δ
            face = clamp(round(Int, s), 0, N)
            x_T, xf = T(x), faces[face + 1]
            if x_T == xf
                cells[:, i] .= mod1(face, N), mod1(face + 1, N)
                at[2i - 1], at[2i] = (one(W), one(W)), (one(W), -one(W))
            else
                k = x_T < xf ? max(face, 1) : min(face + 1, N)
                cells[:, i] .= k
                ξ = clamp(2 * (s - k + 1) - 1, -one(W), one(W))
                at[2i - 1] = at[2i] = (one(W), ξ)
            end
        end
    end
    return CellEvaluation(b, points, cells, at)
end

"""
    CellSlab{ST, T}

The block of a [`CellAnsatz`](@ref) in the slab cache. `value`, `time_slope` and `space_slope`,
indexed `[time node, space node, function]`, hold the functions of a cell and their derivatives with
respect to `t̂` and `x` at the Gauss nodes of the cell, and `weight` the weights of these nodes.
`coeffs` and `residual`, indexed `[function, cell]`, hold the coefficients of the slab and its
interior weak form. `output` and `trace` evaluate the top of the slab at the output grid and at the
nodes of the space quadrature. The residual is divided by `scale = λ Δx/h`, with `Δx = width`, so
that it has the unit of the field.
"""
struct CellSlab{ST, T}
    coeffs::Matrix{ST}
    residual::Matrix{ST}
    value::Array{T, 3}
    time_slope::Array{T, 3}
    space_slope::Array{T, 3}
    weight::Matrix{T}
    time_nodes::Vector{T}
    space_nodes::Vector{T}
    output::CellEvaluation{T}
    trace::CellEvaluation{T}
    width::T
    scale::T
end

function ansatz_data_type(::CellAnsatz{T}, ::LagrangianPDEProblem, ::Type{ST}) where {T, ST}
    return CellSlab{ST, T}
end

function ansatz_data(
        a::CellAnsatz{T}, problem::LagrangianPDEProblem, ::Type{ST}) where {T, ST}
    basis = CellBasis(a, problem)
    n, Δ = length(a.nodes), cell_width(a)
    x = first(gauss_legendre(n, typeof(basis.ratio)))
    value, τ_slope, ξ_slope = cell_values(basis, [(2t - 1, 2s - 1) for s in x for t in x])
    table(M) = reshape(M, n, n, :)
    coeffs = zeros(ST, cell_functions(a), a.ncells)
    # `t̂` and `x` run over [0, 1] and over the width of the cell, `τ` and `ξ` over [-1, 1]
    return CellSlab{ST, T}(coeffs, zero(coeffs), table(value), table(2 .* τ_slope),
        table((2 / Δ) .* ξ_slope), Δ .* a.weights .* transpose(a.weights), a.nodes,
        a.space_nodes, CellEvaluation(basis, xgrid(problem)),
        node_evaluation(basis), Δ, basis.λ * Δ / timestep(problem))
end

quadrature_points(s::CellSlab) = (s.time_nodes, s.space_nodes)
output_evaluation(s::CellSlab) = s.output
trace_evaluation(s::CellSlab) = s.trace
keep_top!(::CellSlab) = nothing

function slab_field!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        s::CellSlab{ST}, x::AbstractVector{ST}, bottom, nf::Integer, h) where {ST}
    copyto!(s.coeffs, 1, x, 1, length(s.coeffs))
    n = size(s.weight, 1)
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for k in axes(s.coeffs, 2), j in axes(s.coeffs, 1)

        c = s.coeffs[j, k]
        for l in 1:n, q in 1:n

            r = (k - 1) * n + l
            u[q, r, 1] += c * s.value[q, l, j]
            v[q, r, 1] += c * (s.time_slope[q, l, j] / h)
            w[q, r, 1] += c * s.space_slope[q, l, j]
        end
    end
    return nothing
end

function slab_weak_form!(s::CellSlab{ST}, ∂u, ∂v, ∂w, h) where {ST}
    n = size(s.weight, 1)
    for k in axes(s.residual, 2), j in axes(s.residual, 1)

        total = zero(ST)
        for l in 1:n, q in 1:n

            r = (k - 1) * n + l
            total += (s.weight[q, l] / s.scale) *
                     (h * (∂u[q, r, 1] * s.value[q, l, j] +
                       ∂w[q, r, 1] * s.space_slope[q, l, j]) +
                      ∂v[q, r, 1] * s.time_slope[q, l, j])
        end
        s.residual[j, k] = total
    end
    return nothing
end

function free_residual!(b::AbstractVector, s::CellSlab, nf::Integer)
    copyto!(b, 1, s.residual, 1, length(s.residual))
    return nothing
end

function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::CellSlab{ST}, e::CellEvaluation, h) where {ST}
    for i in axes(e.cells, 2)
        a, b, c = zero(ST), zero(ST), zero(ST)
        for side in 1:2, j in axes(s.coeffs, 1)

            half = s.coeffs[j, e.cells[side, i]] / 2
            a += half * e.value[j, side, i]
            b += half * e.time_slope[j, side, i]
            c += half * e.space_slope[j, side, i]
        end
        u[i, 1], v[i, 1], w[i, 1] = a, 2b / h, 2c / s.width
    end
    return nothing
end

"""
    check_ansatz(problem, ansatz::CellAnsatz)

Reject a problem that the cells do not integrate, each with an `ArgumentError`: another element type
or space interval, more than one component, a density outside `λ(½v² − ½c²w² − V(u))` with one `λ`
and one `c²` at every node of the cells, and initial data that are not finite or that differ at the
two ends of the interval. `V` may depend on `x`.
"""
function check_ansatz(problem::LagrangianPDEProblem{PT}, a::CellAnsatz{T}) where {PT, T}
    T === PT || throw(ArgumentError(
        "the ansatz element type $T does not match the problem's $PT"))
    xspan(a) == xspan(problem) || throw(ArgumentError(
        "the ansatz xspan $(xspan(a)) does not match the problem's $(xspan(problem))"))
    components(problem) == 1 || throw(ArgumentError(
        "CellAnsatz integrates one component, got $(components(problem))"))
    _, c² = check_cell_density(problem, a)
    check_periodic_data(problem, a, sqrt(c²))
    return nothing
end

"""
    check_method(problem, method::SpaceTimeGalerkin{<:CellAnsatz, <:SlabCoupling, <:FitTo})

The cells start each slab from `Continuation()`: a `FitTo` guess of any target is refused when the
integrator is built.
"""
function check_method(::LagrangianPDEProblem,
        ::SpaceTimeGalerkin{A, C, G}) where {A <: CellAnsatz, C <: SlabCoupling, G <: FitTo}
    throw(ArgumentError("CellAnsatz starts a slab from Continuation() alone, got a FitTo"))
end

# `λ` and `c²` of the density, or the refusal of one that the cells do not integrate.
function check_cell_density(problem::LagrangianPDEProblem, a::CellAnsatz)
    return check_box_density(problem, a.space_nodes, "CellAnsatz"; relative = true)
end

# The initial `u`, `v` and `w` are finite, and agree at the two ends. All three are compared in the
# unit of `v`, with the largest of the data as the scale, so that a datum that is zero up to
# round-off is no difference. The factors and the endpoint difference are `BigFloat`s, whose range
# holds every product and difference without overflow, so that the scale and the comparison are
# neither infinite nor zero for data and speeds of any size.
function check_periodic_data(problem::LagrangianPDEProblem{T}, a::CellAnsatz, c) where {T}
    left, right = xspan(a)
    data = problem.ics_function([left; right; a.space_nodes], parameters(problem))
    for k in (:u, :v, :w)
        all(isfinite, getfield(data, k)) || throw(ArgumentError(
            "CellAnsatz takes finite initial data; the initial $k is not finite on the cells"))
    end
    speed = big(c)
    factors = (u = speed / (right - left), v = one(speed), w = speed)
    scale = maximum(k -> factors[k] * maximum(abs, getfield(data, k)), keys(factors))
    for k in keys(factors)
        d = getfield(data, k)
        factors[k] * abs(big(d[1]) - big(d[2])) ≤ sqrt(eps(T)) * scale ||
            throw(ArgumentError(
                "CellAnsatz integrates periodic data; the initial $k is $(d[1]) at x = $left and " *
                "$(d[2]) at x = $right"))
    end
    return nothing
end

# The start of a slab is the incoming field and its velocity, both polynomials along the bottom
# face of a cell, continued linearly in time and projected on the orthonormal basis of the cell.
function apply_guess!(c::SpaceTimeGalerkinCache, ::Continuation, a::CellAnsatz,
        problem::LagrangianPDEProblem, sol)
    s, d = c.ansatz, c.coupling
    h, n = timestep(problem), length(a.nodes)
    λ = s.scale * h / s.width
    for k in 1:(a.ncells), j in axes(s.coeffs, 1)

        total = zero(eltype(c.x))
        for l in 1:n
            u, u_ξ, v, v_ξ = bottom_state(d, k, l, λ)
            for q in 1:n
                t = s.time_nodes[q] * h
                # `s.weight` and the slopes are in `t̂` and `x`, the product is in `τ` and `ξ`
                total += s.weight[q, l] / s.width *
                         (s.value[q, l, j] * (u + t * v) +
                          s.time_slope[q, l, j] / 2 * (h / 2 * v) +
                          s.space_slope[q, l, j] * s.width / 2 * (u_ξ + t * v_ξ))
            end
        end
        c.x[(k - 1) * size(s.coeffs, 1) + j] = total
    end
    return nothing
end
