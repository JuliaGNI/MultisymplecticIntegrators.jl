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

The trace of a step holds three matrices of the last slab behind `u`, `v` and `w`:
`time_multipliers`, the `m × ncells` matrix of the `p[j, k]` on the top faces,
`space_multipliers`, the `s × ncells` matrix of the `σ[j, k]`, and `coefficients`, whose column `k`
holds the coefficients of the functions of cell `k`. [`multisymplectic_residual`](@ref) reads them.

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
face, and the multiplier there. `time_multipliers`, `space_multipliers` and `coefficients` are the
multipliers and the coefficients of the cells in the last slab. The solver's unknowns are the
coefficients and the multipliers divided by `time_unit = λ/h` and `space_unit = λ Δx/h²`, so that
they have the unit of the field.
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
    coefficients::Matrix{ST}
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
    z = 2 .* first(gauss_legendre(length(a.nodes), typeof(basis.ratio))) .- 1
    table(n, i) = T[legendre_values(n - 1, s)[i][j] for j in 1:n, s in z]
    h, Δ = timestep(problem), cell_width(a)
    per_cell(n) = zeros(ST, n, a.ncells)
    return FaceMultiplierData{ST, T}(c, map(Matrix{T}, face_moments(c, basis))...,
        (table(c.m, 1), table(c.m, 2)), a.weights,
        per_cell(c.m), per_cell(c.m), per_cell(c.m), per_cell(c.s),
        per_cell(cell_functions(a)), basis.λ / h, basis.λ * Δ / h / h)
end

# The Legendre moments of the functions of a cell on its top, bottom, right and left face, divided
# by the length of the face and indexed `[moment, function]`, in the type of the basis.
function face_moments(c::FaceMultipliers, b::CellBasis{T, W}) where {T, W}
    x, w = gauss_legendre(length(b.ansatz.nodes), W)
    z, one_ = 2 .* x .- 1, one(W)
    function face(n, points)
        P = [legendre_values(n - 1, s)[1][j] for j in 1:n, s in z]
        return P * (w .* (first(raw_cell_basis(b.ansatz, b.ratio, points)) * b.transform))
    end
    return face(c.m, [(one_, ξ) for ξ in z]), face(c.m, [(-one_, ξ) for ξ in z]),
    face(c.s, [(τ, one_) for τ in z]), face(c.s, [(τ, -one_) for τ in z])
end

# The phases per cell of the growth scan, in (0, π], and the growth per step that counts as growth.
# The threshold lies above the round-off of the scan, which is below 1e-7.
const GROWTH_PHASES = 720
const GROWTH_THRESHOLD = 1.0e-5

"""
    growth_factor(coupling::FaceMultipliers, basis::CellBasis)

The largest factor by which one step of the cells multiplies a wave of the linear equation
`u_tt = c² u_xx`, over $(GROWTH_PHASES) equal phases per cell in `(0, π]`, or `NaN` where a slab
has no finite solution at one of these phases. It depends on the step ratio `c h/Δx` of `basis`, on
the functions of the cells and their Gauss nodes and on `coupling`, and not on the number of cells.

One slab maps the moments and the multiplier of the bottom face of a cell to those of its top face.
For a wave with the phase `θ`, the cell after a cell carries `exp(iθ)` times its values, so the map
is a `2m × 2m` matrix. The factor is the largest absolute value of its eigenvalues. The scan runs
in `Float64` for every element type.
"""
function growth_factor(c::FaceMultipliers, b::CellBasis{T, W}) where {T, W}
    x, w = gauss_legendre(length(b.ansatz.nodes), W)
    points = [(2t - 1, 2s - 1) for s in x for t in x]
    root = [sqrt(ws * wt) for ws in w for wt in w]
    _, τ_slope, ξ_slope = map(
        M -> 2 .* root .* (M * b.transform), raw_cell_basis(b.ansatz, b.ratio, points))
    K = Matrix{Float64}(transpose(τ_slope) * τ_slope .-
                        b.ratio^2 .* (transpose(ξ_slope) * ξ_slope))
    top, bottom, right, left = map(Matrix{Float64}, face_moments(c, b))
    n, m, s = size(K, 1), c.m, c.s
    cell, time, space = 1:n, n .+ (1:m), (n + m) .+ (1:s)
    slab = zeros(ComplexF64, n + m + s, n + m + s)
    datum = zeros(ComplexF64, n + m + s, 2m)
    growth = 0.0
    for k in 1:GROWTH_PHASES
        z = cispi(k / GROWTH_PHASES)
        fill!(slab, 0)
        slab[cell, cell] .= K
        slab[cell, time] .= .-transpose(top)
        slab[cell, space] .= transpose(left) ./ z .- transpose(right)
        slab[time, cell] .= bottom
        slab[space, cell] .= right .- z .* left
        fill!(datum, 0)
        datum[time, 1:m] .= I(m)
        datum[cell, m .+ (1:m)] .= .-transpose(bottom)
        factor = lu!(slab; check = false)
        issuccess(factor) || return NaN
        ldiv!(factor, datum)
        step = [top * datum[cell, :]; datum[time, :]]
        all(isfinite, step) || return NaN
        growth = max(growth, maximum(abs, eigvals!(step)))
    end
    return growth
end

# The limit of the step ratio of the cells of degree 4 with `FaceMultipliers(3, 3)` and the pair of
# `tanh` with `|w| = 2`: a margin below 0.2, up to which the scan finds no growth.
const TANH_PAIR_RATIO = 0.175

function is_limited_cell(a::CellAnsatz, c::FaceMultipliers)
    f = a.features
    return f isa CharacteristicPair && f.σ === tanh && abs(f.w) == 2 && a.degree == 4 &&
           c.m == 3 && c.s == 3
end

function check_growth(problem::LagrangianPDEProblem{T}, c::FaceMultipliers,
        a::CellAnsatz) where {T}
    basis = CellBasis(a, problem)
    r, growth = Float64(basis.ratio), growth_factor(c, basis)
    ratio = "the step ratio c h/Δx = $(round(r; sigdigits = 5))"
    if isnan(growth)
        @warn "The growth scan of the CellAnsatz did not finish at $ratio, so nothing is known " *
              "about the growth of the linear wave equation there."
    elseif growth > 1 + GROWTH_THRESHOLD
        @warn "The CellAnsatz lets waves grow at $ratio: one step multiplies a wave of the " *
              "linear wave equation by up to $(round(growth; sigdigits = 3)). Every step can " *
              "converge while the field grows. A smaller time step or wider cells lower the ratio."
    elseif is_limited_cell(a, c) && r > TANH_PAIR_RATIO * (1 + 8 * eps(T))
        # a computed ratio can exceed the limit by a few roundings
        @warn "The CellAnsatz runs at $ratio, above the limit $TANH_PAIR_RATIO of these cells. " *
              "The scan of the linear wave equation finds no growth at this ratio, but the limit " *
              "keeps a margin below ratios with growth. A smaller time step or wider cells lower " *
              "the ratio."
    end
    return nothing
end

free_rows(::FaceMultipliers, a::CellAnsatz) = cell_functions(a)
bottom_datum(::FaceMultiplierData) = nothing

function coupling_unknowns(c::FaceMultipliers, a::CellAnsatz, ::LagrangianPDEProblem)
    return (c.m + c.s) * a.ncells
end

function coupling_trace(d::FaceMultiplierData)
    return (time_multipliers = d.time_multipliers, space_multipliers = d.space_multipliers,
        coefficients = d.coefficients)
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
    d.coefficients .= c.ansatz.coeffs
    # the datum of the next slab
    d.momentum .= d.time_multipliers
    mul!(d.moments, d.top, c.ansatz.coeffs)
    return nothing
end
