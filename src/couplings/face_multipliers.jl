# =====================================================================================
# The coupling of the discontinuous cells of `ansatz/cell_ansatz.jl`: one flux multiplier per face,
# which the two cells of the face share.
# =====================================================================================

"""
    FaceMultipliers(m, s)

The coupling of the cells of a [`CellAnsatz`](@ref) by flux multipliers on the faces of the cells,
with `m` multipliers on each time face and `s` on each space face. With the Legendre polynomials
`Pⱼ` and the coordinates `ξ, τ ∈ [-1, 1]` of a cell in space and in time:

- on the face between two slabs, over cell `k`, the multiplier is `Σⱼ p[j, k] Pⱼ₋₁(ξ)`. It stands
  for the momentum `∂L/∂v`, in the unit of `λ u_t`;
- on the space face at the right end of cell `k`, it is `Σⱼ σ[j, k] Pⱼ₋₁(τ)`. It stands for the flux
  `∂L/∂w = -λ c² u_x`, in the unit of `λ c² u_x` and with the sign of `∂L/∂w`. The left face of a
  cell is the right face of the cell before it, and the last cell is before the first.

The two cells of a face see the same multiplier. In each slab the coupling imposes that the first
`m` Legendre moments of the field on the bottom face of a cell equal those of the slab before, and
that the first `s` moments on a space face agree from both sides.

The trace of a step holds the coefficients of the last slab behind `u`, `v` and `w`:
`time_multipliers`, the `m × ncells` matrix of the `p[j, k]` on the top faces, and
`space_multipliers`, the `s × ncells` matrix of the `σ[j, k]`.

`m` and `s` are integers of at least 1. The integrator refuses a pair outside `m ≤ degree`,
`s ≤ degree` and `m + s ≤ 2 degree - 1`, a rule that is sufficient for a regular slab and not
necessary. It also refuses every ansatz but a [`CellAnsatz`](@ref).
"""
struct FaceMultipliers <: SlabCoupling
    m::Int
    s::Int

    function FaceMultipliers(m, s)
        return new(_cell_count(m, 1, "m"), _cell_count(s, 1, "s"))
    end
end

"""
    FaceMultiplierData{ST, T}

The block of a [`FaceMultipliers`](@ref) in the slab cache. `top`, `bottom`, `right` and `left`,
indexed `[moment, function]`, hold the Legendre moments of the functions of a cell on its four
faces, divided by the length of the face. `legendre` holds the Legendre polynomials and their
derivatives at the Gauss nodes, whose weights are `weights`.

`moments` and `momentum` are the datum of the slab: the moments of the incoming field on the bottom
face, and the multiplier there. `time_multipliers` and `space_multipliers` are the multipliers of
the last slab. The solver's unknowns are the multipliers divided by `time_unit = λ/h` and
`space_unit = λ Δx/h²`, so that they have the unit of the field.
"""
struct FaceMultiplierData{ST, T} <: CouplingData
    coupling::FaceMultipliers
    top::Matrix{T}
    bottom::Matrix{T}
    right::Matrix{T}
    left::Matrix{T}
    legendre::NTuple{2, Matrix{T}}
    weights::Vector{T}
    moments::Matrix{ST}
    momentum::Matrix{ST}
    time_multipliers::Matrix{ST}
    space_multipliers::Matrix{ST}
    time_unit::T
    space_unit::T
end

function coupling_data_type(::FaceMultipliers, ::CellAnsatz{T}, ::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    return FaceMultiplierData{ST, T}
end

function coupling_data(c::FaceMultipliers, a::CellAnsatz{T}, problem::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    basis = CellBasis(a, problem)
    W = typeof(basis.ratio)
    x, w = gauss_legendre(length(a.nodes), W)
    z, one_ = 2 .* x .- 1, one(W)
    table(n, i) = [legendre_values(n - 1, s)[i][j] for j in 1:n, s in z]
    face(n, points) = Matrix{T}(table(n, 1) * (w .* first(cell_values(basis, points))))
    h, Δ = timestep(problem), cell_width(a)
    per_cell(n) = zeros(ST, n, a.ncells)
    return FaceMultiplierData{ST, T}(c,
        face(c.m, [(one_, ξ) for ξ in z]), face(c.m, [(-one_, ξ) for ξ in z]),
        face(c.s, [(τ, one_) for τ in z]), face(c.s, [(τ, -one_) for τ in z]),
        (Matrix{T}(table(c.m, 1)), Matrix{T}(table(c.m, 2))), a.weights,
        per_cell(c.m), per_cell(c.m), per_cell(c.m), per_cell(c.s),
        basis.λ / h, basis.λ * Δ / h / h)
end

free_rows(::FaceMultipliers, a::CellAnsatz) = cell_functions(a)
bottom_datum(::FaceMultiplierData) = nothing

function coupling_unknowns(c::FaceMultipliers, a::CellAnsatz, ::LagrangianPDEProblem)
    return (c.m + c.s) * a.ncells
end

function coupling_trace(d::FaceMultiplierData)
    return (time_multipliers = d.time_multipliers, space_multipliers = d.space_multipliers)
end

function check_coupling(::LagrangianPDEProblem, c::FaceMultipliers, a::CellAnsatz)
    p = degree(a)
    (c.m ≤ p && c.s ≤ p && c.m + c.s ≤ 2p - 1) || throw(ArgumentError(
        "FaceMultipliers($(c.m), $(c.s)) on cells of degree $p: m ≤ degree, s ≤ degree and " *
        "m + s ≤ 2 degree - 1 must hold"))
    return nothing
end

function check_coupling(::LagrangianPDEProblem, ::FaceMultipliers, a::SpaceTimeAnsatz)
    return _refuse_face_multipliers(a)
end

function check_coupling(::LagrangianPDEProblem, c::SlabCoupling, ::CellAnsatz)
    return _refuse_cell_coupling(c)
end

# A coupling that refuses every ansatz but its own has a method for any ansatz, and an ansatz that
# refuses every coupling but its own one for any coupling. Each is ambiguous with one of the two
# methods above, so its pair needs a method of its own.
function check_coupling(::LagrangianPDEProblem, c::HardConstraintLifting, ::CellAnsatz)
    return _refuse_cell_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::FixedBoundary, ::CellAnsatz)
    return _refuse_cell_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::TangentAdjoint, ::CellAnsatz)
    return _refuse_cell_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, ::FaceMultipliers, a::FixedBoundaryNetwork)
    return _refuse_face_multipliers(a)
end

function check_coupling(::LagrangianPDEProblem, ::FaceMultipliers, a::SpatialELMAnsatz)
    return _refuse_face_multipliers(a)
end

function check_coupling(::LagrangianPDEProblem, ::FaceMultipliers, a::WarpedSplineAnsatz)
    return _refuse_face_multipliers(a)
end

function _refuse_cell_coupling(c::SlabCoupling)
    throw(ArgumentError("CellAnsatz takes the coupling FaceMultipliers, got a " *
                        "$(nameof(typeof(c)))"))
end

function _refuse_face_multipliers(a::SpaceTimeAnsatz)
    throw(ArgumentError("FaceMultipliers couples the cells of a CellAnsatz, got a " *
                        "$(nameof(typeof(a)))"))
end

# The incoming field and velocity at the Gauss node `l` of the bottom face of cell `k`, and their
# derivatives with respect to `ξ`, from the moments and the multiplier of the face.
function bottom_state(d::FaceMultiplierData{ST}, k, l, λ) where {ST}
    u, u_ξ, v, v_ξ = zero(ST), zero(ST), zero(ST), zero(ST)
    for j in axes(d.moments, 1)
        P, dP = d.legendre[1][j, l], d.legendre[2][j, l]
        a, b = (2j - 1) * d.moments[j, k], d.momentum[j, k] / λ
        u += a * P
        u_ξ += a * dP
        v += b * P
        v_ξ += b * dP
    end
    return u, u_ξ, v, v_ξ
end

# The datum of the first slab comes from the initial data; `coupling_update!` leaves that of every
# later one. The momentum has the coefficients (2j - 1)/2 ∫ Pⱼ₋₁(ξ) ∂L/∂v dξ.
function slab_bottom!(c::SpaceTimeGalerkinCache, d::FaceMultiplierData,
        problem::LagrangianPDEProblem{T}, a::CellAnsatz, sol) where {T}
    c.steps > 0 && return nothing
    x = a.space_nodes
    initial = problem.ics_function(x, parameters(problem))
    u = T.(initial.u)
    load = zeros(T, length(x), 1)
    momentum_load!(load, problem.density, u, T.(initial.v), T.(initial.w),
        parameters(problem); xnodes = x)
    n = length(d.weights)
    weighted = d.legendre[1] .* transpose(d.weights)
    mul!(d.moments, weighted, reshape(u, n, :))
    mul!(d.momentum, weighted, reshape(load, n, :))
    d.momentum .*= 2 .* axes(d.momentum, 1) .- 1
    # the start of the space multipliers of the first slab, so that a second run repeats the first
    fill!(d.space_multipliers, zero(T))
    return nothing
end

# The time multipliers start from the incoming momentum, and the space multipliers from those of the
# slab before.
function coupling_guess!(d::FaceMultiplierData, c, a::CellAnsatz, problem, sol)
    time, space = multiplier_ranges(d, c)
    view(c.x, time) .= vec(d.momentum) ./ d.time_unit
    view(c.x, space) .= vec(d.space_multipliers) ./ d.space_unit
    return nothing
end

# The rows of the time and of the space multipliers in the solver's vector, behind the coefficients.
function multiplier_ranges(d::FaceMultiplierData, c)
    first_time = length(c.ansatz.coeffs) + 1
    first_space = first_time + length(d.time_multipliers)
    return first_time:(first_space - 1),
    first_space:(first_space + length(d.space_multipliers) - 1)
end

function copy_coupling_data!(c::FaceMultiplierData, data::FaceMultiplierData)
    c.moments .= data.moments
    c.momentum .= data.momentum
    return nothing
end

function coupling_term!(b::AbstractVector{ST}, x::AbstractVector{ST},
        d::FaceMultiplierData{ST}, c::SpaceTimeGalerkinCache{ST}, a::CellAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    C = c.ansatz.coeffs
    n, N = size(C)
    m, s = d.coupling.m, d.coupling.s
    # the entries of the multipliers of cell `k` follow these two
    top_row(k) = n * N + (k - 1) * m
    right_row(k) = (n + m) * N + (k - 1) * s
    for k in 1:N
        before = mod1(k - 1, N)
        for i in 1:n
            flux = zero(ST)
            for j in 1:m
                flux += d.bottom[j, i] * (d.momentum[j, k] / d.time_unit) -
                        d.top[j, i] * x[top_row(k) + j]
            end
            for j in 1:s
                flux += d.left[j, i] * x[right_row(before) + j] -
                        d.right[j, i] * x[right_row(k) + j]
            end
            b[(k - 1) * n + i] += flux
        end
    end
    # A loop of its own, because the loop above reads the multipliers of `x`, which may be `b`. A
    # partial overlap of the two vectors gives a wrong residual.
    for k in 1:N
        after = mod1(k + 1, N)
        for j in 1:m
            jump = d.moments[j, k]
            for i in 1:n
                jump -= d.bottom[j, i] * C[i, k]
            end
            b[top_row(k) + j] = jump
        end
        for j in 1:s
            jump = zero(ST)
            for i in 1:n
                jump += d.right[j, i] * C[i, k] - d.left[j, i] * C[i, after]
            end
            b[right_row(k) + j] = jump
        end
    end
    return nothing
end

function coupling_update!(d::FaceMultiplierData, x, c, a::CellAnsatz, problem)
    time, space = multiplier_ranges(d, c)
    vec(d.time_multipliers) .= d.time_unit .* view(x, time)
    vec(d.space_multipliers) .= d.space_unit .* view(x, space)
    # the datum of the next slab
    d.momentum .= d.time_multipliers
    mul!(d.moments, d.top, c.ansatz.coeffs)
    return nothing
end
