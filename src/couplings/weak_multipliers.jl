"""Abstract type of the basis that a weak boundary condition's multiplier is expanded in: [`BSplineMultiplier`](@ref) or [`LagrangeMultiplier`](@ref)."""
abstract type MultiplierBasis end
"""The multiplier basis of the ansatz's own trace basis, the functions the coupling keeps."""
struct BSplineMultiplier <: MultiplierBasis end
"""The multiplier basis in nodal functions at the spline nodes the coupling keeps."""
struct LagrangeMultiplier <: MultiplierBasis end
function _multiplier_basis(basis::Symbol)
    basis === :bspline && return BSplineMultiplier()
    basis === :lagrange && return LagrangeMultiplier()
    throw(ArgumentError("multiplier_basis must be :bspline or :lagrange, got :$basis"))
end
"""Abstract type of a coupling that imposes the slab's data weakly with surface multipliers."""
abstract type MultiplierCoupling <: SlabCoupling end
"""
    WeakInitialCondition() <: SlabCoupling
    WeakInitialCondition(; multiplier_basis = :bspline) <: SlabCoupling

The initial condition of a slab, imposed weakly.

The bottom row of the coefficient array is free, so all `Nt` rows of the slab are unknowns, and the
slab is closed by one row per multiplier function `ψ_p`,

```math
\\int \\bigl( u_0(x) - u(0, x) \\bigr) \\, \\psi_p(x) \\, dx ,
```

where `u₀` is the problem's initial condition on the first slab and the previous slab's top trace on
every later one. The multiplier at the bottom surface enters the momentum balance as the momentum
that enters the slab: on the first slab, the quadrature-weighted `L²` projection of
`∂L/∂v(u₀, v₀, w₀)` at the nodes of the space rule onto the multiplier functions, and the previous
slab's top multiplier afterwards.

`multiplier_basis` names the basis of `ψ_p`: `:bspline`, the ansatz's own trace basis, or
`:lagrange`, the nodal basis of that same set of functions. `basis` is an alias of the keyword.

The coupling imposes no space boundary condition, so the ends of `xspan` are left to the space
basis: the ansatz must take `x_boundary = Dirichlet()`, and every other value throws an
`ArgumentError` that names the condition the coupling needs and the one it got. A `Free()` basis
leaves the ends unconstrained, and the remaining conditions constrain them in a way the interior
weak form does not carry.

```julia
method = SpaceTimeGalerkin(
    TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (0, 1)),
    WeakInitialCondition())
```
"""
struct WeakInitialCondition{B <: MultiplierBasis} <: MultiplierCoupling
    multiplier_basis::B
end
function WeakInitialCondition(; basis::Symbol = :bspline, multiplier_basis::Symbol = basis)
    WeakInitialCondition(_multiplier_basis(multiplier_basis))
end
"""
    WeakInitialAndBoundaryConditions(; multiplier_basis = :bspline) <: SlabCoupling

The initial condition and the space boundary conditions of a slab, imposed weakly.

The initial condition is imposed as [`WeakInitialCondition`](@ref) imposes it. The multipliers at
`x = a` and at `x = b` are unknowns of the step as well, and their rows are

```math
\\int \\bigl( g_a(t) - u(t, a) \\bigr) \\, \\chi_p(t) \\, dt ,
\\qquad
\\int \\bigl( g_b(t) - u(t, b) \\bigr) \\, \\chi_p(t) \\, dt ,
```

where `g_a` and `g_b` are the problem's side traces, evaluated at each node of the time rule, so
that inhomogeneous data is imposed as it stands. The multiplier basis is the ansatz's own trace
basis, or the nodal basis of that same set of functions, as `multiplier_basis` (alias `basis`)
names it, so that a slab with `Nt` time functions and `Nx` space functions has `Nx - 2`
multipliers at the bottom surface, without its two corner functions, and `Nt` at each end of
`xspan`.

The boundary rows carry an unknown, so the ansatz must take `x_boundary = Free()`; every other value
throws an `ArgumentError` naming the condition the coupling needs and the one it got. A `Dirichlet()`
basis in particular makes the trace vanish at each end of `xspan`, which would leave the rows empty.

```julia
method = SpaceTimeGalerkin(
    TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (0, 1),
        x_boundary = Free()),
    WeakInitialAndBoundaryConditions())
```
"""
struct WeakInitialAndBoundaryConditions{B <: MultiplierBasis} <: MultiplierCoupling
    multiplier_basis::B
end
function WeakInitialAndBoundaryConditions(;
        basis::Symbol = :bspline, multiplier_basis::Symbol = basis)
    WeakInitialAndBoundaryConditions(_multiplier_basis(multiplier_basis))
end
imposes_boundary_conditions(::WeakInitialCondition) = false
imposes_boundary_conditions(::WeakInitialAndBoundaryConditions) = true
function space_multiplier_indices(c::MultiplierCoupling, a::TensorBSplineAnsatz)
    collect((imposes_boundary_conditions(c) ? 2 :
             1):(nspace_functions(a) - imposes_boundary_conditions(c)))
end
function boundary_multiplier_indices(c::MultiplierCoupling, a::TensorBSplineAnsatz)
    imposes_boundary_conditions(c) ? collect(1:ntime_functions(a)) : Int[]
end
function multiplier_counts(c::MultiplierCoupling, a::TensorBSplineAnsatz)
    (length(space_multiplier_indices(c, a)), length(boundary_multiplier_indices(c, a)))
end
free_rows(::MultiplierCoupling, a::SpaceTimeAnsatz) = ntime_functions(a)
const MultiplierTraces{ST} = @NamedTuple{
    bottom_test::Vector{ST}, top_test::Vector{ST}, left_space::Vector{ST}, right_space::Vector{ST},
    left_slope::Vector{ST}, right_slope::Vector{ST}, x_u::Matrix{ST}, x_v::Matrix{ST},
    x_w::Matrix{ST}, x_load::Matrix{ST}, t_u::Matrix{ST}, t_v::Matrix{ST}, t_w::Matrix{ST},
    t_load::Matrix{ST}}
const MultiplierWork{ST} = @NamedTuple{
    target::Matrix{ST}, boundary_target::Matrix{ST}, guess_multiplier::Matrix{ST},
    left_coefficients::Matrix{ST}, right_coefficients::Matrix{ST}, left_slopes::Matrix{ST},
    right_slopes::Matrix{ST}, space_row::Vector{ST}, time_row::Vector{ST},
    space_coupling::SparseMatrixCSC{ST, Int},
    time_coupling::SparseMatrixCSC{ST, Int}, target_proj::Matrix{ST},
    boundary_target_proj::Matrix{ST}, left_space_idx::Vector{Int},
    right_space_idx::Vector{Int}, space_weights::Vector{ST}, time_weights::Vector{ST}}
"""The block of a weak-multiplier coupling `C` in the slab cache."""
struct MultiplierData{ST, C <: MultiplierCoupling} <: CouplingData
    coupling::C
    initial_multiplier::Matrix{ST}
    top_multiplier::Matrix{ST}
    top_values::Matrix{ST}
    boundary_multiplier::Matrix{ST}
    multiplier_basis::Matrix{ST}
    boundary_basis::Matrix{ST}
    projection::Matrix{ST}
    boundary_projection::Matrix{ST}
    bottom_load::Matrix{ST}
    traces::MultiplierTraces{ST}
    work::MultiplierWork{ST}
end
function coupling_data(c::MultiplierCoupling, a::TensorBSplineAnsatz{T},
        p::LagrangianPDEProblem, ::Type{ST}) where {T, ST}
    nt, nx, D = ntime_functions(a), nspace_functions(a), components(p)
    tb, xb, rules = time_basis(a), space_basis(a), quadratures(quadrature(a))
    tn, xn = quadrature_nodes(rules[1]), quadrature_nodes(rules[2])
    tw, xw = quadrature_weights(rules[1]), quadrature_weights(rules[2])
    b, (nλ, nμ) = c.multiplier_basis, multiplier_counts(c, a)
    sidx, bidx = space_multiplier_indices(c, a), boundary_multiplier_indices(c, a)
    qt, qx, xs = length(tn), length(xn), xspan(a)
    λb = multiplier_table(b, xb, xn, sidx, ST)
    μb = multiplier_table(b, tb, tn, bidx, ST)
    ev(bs, n, x, d = 0) = ST[evaluate(bs, i, x, d) for i in 1:n]
    left_raw = T[evaluate(xb, i, xs[1]) for i in 1:nx]
    right_raw = T[evaluate(xb, i, xs[2]) for i in 1:nx]
    left_space_idx = findall(!iszero, left_raw)
    right_space_idx = findall(!iszero, right_raw)
    space_weights = ST.(xw)
    time_weights = ST.(tw)
    space_coupling = _coupling_matrix(ST, b, xb, rules[2], sidx, λb, space_weights)
    time_coupling = _coupling_matrix(ST, b, tb, rules[1], bidx, μb, time_weights)
    zm(m) = zeros(ST, m, D)
    traces = (bottom_test = ev(tb, nt, zero(T)), top_test = ev(tb, nt, one(T)),
        left_space = ST.(left_raw), right_space = ST.(right_raw),
        left_slope = ev(xb, nx, xs[1], 1), right_slope = ev(xb, nx, xs[2], 1),
        x_u = zm(qx), x_v = zm(qx), x_w = zm(qx), x_load = zm(qx),
        t_u = zm(qt), t_v = zm(qt), t_w = zm(qt), t_load = zm(qt))
    work = (target = zm(qx), boundary_target = zm(2 * qt), guess_multiplier = zm(nλ),
        left_coefficients = zm(nt), right_coefficients = zm(nt), left_slopes = zm(nt),
        right_slopes = zm(nt), space_row = zeros(ST, nx), time_row = zeros(ST, nt),
        space_coupling = space_coupling,
        time_coupling = time_coupling, target_proj = zm(nλ),
        boundary_target_proj = zm(2 * nμ), left_space_idx = left_space_idx,
        right_space_idx = right_space_idx, space_weights = space_weights,
        time_weights = time_weights)
    return MultiplierData{ST, typeof(c)}(c, zm(nλ), zm(nλ), zm(qx), zm(2 * nμ), λb, μb,
        least_squares(λb, xw), least_squares(μb, tw), zm(nx), traces, work)
end
function coupling_data_type(c::MultiplierCoupling, ::TensorBSplineAnsatz,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    MultiplierData{ST, typeof(c)}
end
bottom_datum(::MultiplierData) = nothing
function coupling_unknowns(c::MultiplierCoupling, a::TensorBSplineAnsatz, p::LagrangianPDEProblem)
    sum(multiplier_counts(c, a) .* (1, 2)) * components(p)
end
function multiplier_unknowns(d::MultiplierData)
    (size(d.initial_multiplier, 1) + 2 * size(d.boundary_basis, 1)) *
    size(d.initial_multiplier, 2)
end
@inline function multiplier_index(nfree::Integer, D::Integer, nλ::Integer, nμ::Integer,
        edge::Symbol, d::Integer, i::Integer)
    edge === :top && return nfree + (d - 1) * nλ + i
    edge === :left && return nfree + D * nλ + (d - 1) * nμ + i
    edge === :right && return nfree + D * nλ + D * nμ + (d - 1) * nμ + i
    throw(ArgumentError("multiplier edge must be :top, :left or :right, got $(repr(edge))"))
end
@inline multiplier_index(c::SpaceTimeGalerkinCache, edge::Symbol, d::Integer, i::Integer) = multiplier_index(
    length(c.x) - multiplier_unknowns(c.coupling),
    size(c.coupling.initial_multiplier, 2), size(c.coupling.initial_multiplier, 1),
    size(c.coupling.boundary_basis, 1), edge, d, i)
function multiplier_table(::BSplineMultiplier, tr, pts::AbstractVector,
        idx::AbstractVector{<:Integer}, ::Type{ST}) where {ST}
    ST[evaluate(tr, idx[p], pts[r]) for p in eachindex(idx), r in eachindex(pts)]
end
function multiplier_table(::LagrangeMultiplier, tr, pts::AbstractVector,
        idx::AbstractVector{<:Integer}, ::Type{ST}) where {ST}
    ξ, n = nodes(tr), length(idx)
    V = ST[evaluate(tr, idx[j], ξ[idx[i]]) for i in 1:n, j in 1:n]
    return Matrix(transpose(V \ Matrix{ST}(I, n, n))) *
           multiplier_table(BSplineMultiplier(), tr, pts, idx, ST)
end
function least_squares(basis::AbstractMatrix{ST}, weights) where {ST}
    size(basis, 1) == 0 && return zeros(ST, 0, size(basis, 2))
    load = basis * Diagonal(ST.(weights))
    return (load * transpose(basis)) \ load
end
function _coupling_entry(::Type{ST}, Φ0T::SparseMatrixCSC{T, Int},
        w_ST::Vector{ST}, mult_basis::AbstractMatrix{ST},
        row::Int, col::Int) where {ST, T}
    rv = rowvals(Φ0T)
    nz = nonzeros(Φ0T)
    acc = zero(ST)
    for k in nzrange(Φ0T, row)
        r = rv[k]
        acc += convert(ST, nz[k]) * (w_ST[r] * mult_basis[col, r])
    end
    return acc
end

# Precompute the constant (nbasis × nmult) sparse coupling matrix M[j, p] = ∫ Φ_j ψ_p dμ.
# Keep the !iszero sparsity pattern from the basis element type T; when ST !== T, evaluate
# kept nonzeros in ST arithmetic so RunningError{T} quadrature and V \ I bounds are preserved.
function _coupling_matrix(::Type{ST}, ::BSplineMultiplier, tr,
        rule::SplineQuadrature{T}, idx::AbstractVector{<:Integer},
        mult_basis::AbstractMatrix{ST}, w_ST::Vector{ST}) where {ST, T}
    n, m = nbasis(tr), length(idx)
    m == 0 && return sparse(Int[], Int[], ST[], n, 0)
    Φ0 = basis_values(rule, 0)
    w = quadrature_weights(rule)
    M_T = Φ0 * (Diagonal(w) * sparse(transpose(Φ0[idx, :])))
    Φ0T = ST === T ? nothing : sparse(transpose(Φ0))
    I_idx, J_idx, V_val = Int[], Int[], ST[]
    rv, nz = rowvals(M_T), nonzeros(M_T)
    for col in 1:m, ptr in nzrange(M_T, col)

        iszero(nz[ptr]) && continue
        row = rv[ptr]
        push!(I_idx, row)
        push!(J_idx, col)
        val = ST === T ? convert(ST, nz[ptr]) :
              _coupling_entry(ST, Φ0T, w_ST, mult_basis, row, col)
        push!(V_val, val)
    end
    return sparse(I_idx, J_idx, V_val, n, m)
end

@inline _is_exact_zero(x) = iszero(x)
@inline _is_exact_zero(x::RunningError) = iszero(x.value) && iszero(x.bound)

function _coupling_matrix(::Type{ST}, basis_kind::LagrangeMultiplier, tr,
        rule::SplineQuadrature{T}, idx::AbstractVector{<:Integer},
        mult_basis::AbstractMatrix{ST}, w_ST::Vector{ST}) where {ST, T}
    n, m = nbasis(tr), length(idx)
    m == 0 && return sparse(Int[], Int[], ST[], n, 0)
    Φ0 = basis_values(rule, 0)
    I_idx, J_idx, V_val = Int[], Int[], ST[]
    if ST === T
        w = quadrature_weights(rule)
        M_dense = Φ0 * (Diagonal(w) * transpose(mult_basis))
        for col in 1:m, row in 1:n

            v = M_dense[row, col]
            iszero(v) && continue
            push!(I_idx, row)
            push!(J_idx, col)
            push!(V_val, v)
        end
    else
        Φ0T = sparse(transpose(Φ0))
        for col in 1:m, row in 1:n

            val = _coupling_entry(ST, Φ0T, w_ST, mult_basis, row, col)
            _is_exact_zero(val) && continue
            push!(I_idx, row)
            push!(J_idx, col)
            push!(V_val, val)
        end
    end
    return sparse(I_idx, J_idx, V_val, n, m)
end

function _sparse_mul_col!(load::AbstractVector{ST}, M::SparseMatrixCSC{ST, Int},
        coeffs::AbstractMatrix{ST}, scale::ST, d::Integer, p₀::Integer = 0) where {ST}
    fill!(load, zero(ST))
    rv = rowvals(M)
    nz = nonzeros(M)
    for p in 1:size(M, 2)
        c = scale * coeffs[p₀ + p, d]
        for ptr in nzrange(M, p)
            load[rv[ptr]] += nz[ptr] * c
        end
    end
    return nothing
end

function add_tensor_load!(b::AbstractVector{ST}, tvec::AbstractVector{ST},
        xvec::AbstractVector{ST}, nf::Integer, nx::Integer, d::Integer, sgn::ST) where {ST}
    # No short circuit on a zero entry: for some element types `==` compares the primal part
    # only, as ForwardDiff's `Dual` before 1.0 does, and a skipped entry loses its derivative.
    # Either vector is a load of the slab, so either can carry one.
    for j in 1:nx
        s = sgn * xvec[j]
        for a in 1:nf
            b[free_index(a, j, d, nf, nx)] += s * tvec[a]
        end
    end
    return nothing
end

function _add_tensor_load_sparse!(b::AbstractVector{ST}, tvec::AbstractVector{ST},
        xvec::AbstractVector{ST}, xidx::Vector{Int}, nf::Integer, nx::Integer,
        d::Integer, sgn::ST) where {ST}
    for j in xidx
        s = sgn * xvec[j]
        for a in 1:nf
            b[free_index(a, j, d, nf, nx)] += s * tvec[a]
        end
    end
    return nothing
end

@inline function row_dot(A::AbstractMatrix, i::Integer, v::AbstractVector{ST}) where {ST}
    s = zero(ST)
    for j in axes(A, 2)
        s += A[i, j] * v[j]
    end
    return s
end

function _sparse_trace_constraint!(b::AbstractVector{ST},
        target_proj::AbstractMatrix{ST}, p₀::Integer, coeffs,
        M::SparseMatrixCSC{ST, Int}, scale::ST, nfree::Integer, D::Integer,
        nλ::Integer, nμ::Integer, edge::Symbol, d::Integer) where {ST}
    rv = rowvals(M)
    nz = nonzeros(M)
    for p in 1:size(M, 2)
        acc = zero(ST)
        for ptr in nzrange(M, p)
            acc += nz[ptr] * coeffs[rv[ptr]]
        end
        b[multiplier_index(nfree, D, nλ, nμ, edge, d, p)] = scale *
                                                            (target_proj[p₀ + p, d] - acc)
    end
    return nothing
end

function _project_target!(dest::AbstractMatrix{ST}, p₀::Integer,
        basis::AbstractMatrix{ST}, weights::AbstractVector,
        target::AbstractMatrix{ST}, t_off::Integer) where {ST}
    for d in axes(target, 2), p in axes(basis, 1)

        s = zero(ST)
        for r in axes(basis, 2)
            s += basis[p, r] * (weights[r] * target[t_off + r, d])
        end
        dest[p₀ + p, d] = s
    end
    return nothing
end

function coupling_term!(
        b::AbstractVector{ST}, x::AbstractVector{ST}, data::MultiplierData{ST},
        c::SpaceTimeGalerkinCache{ST}, ansatz::TensorBSplineAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    nx, D = size(c.ansatz.top)
    nf = ntime_functions(ansatz)
    nλ, nμ = size(data.initial_multiplier, 1), size(data.boundary_basis, 1)
    h = convert(ST, timestep(problem))
    nt, nfree = size(data.work.left_coefficients, 1), nf * nx * D
    w, tr = data.work, data.traces
    Mλ, Mμ = w.space_coupling, w.time_coupling
    coupling_unknowns!(data, x, D)
    for d in 1:D
        add_tensor_load!(
            b, tr.bottom_test, view(data.bottom_load, :, d), nf, nx, d, one(ST))
        _sparse_mul_col!(w.space_row, Mλ, data.top_multiplier, one(ST), d)
        add_tensor_load!(b, tr.top_test, w.space_row, nf, nx, d, -one(ST))
        if nμ > 0
            _sparse_mul_col!(w.time_row, Mμ, data.boundary_multiplier, h, d, 0)
            _add_tensor_load_sparse!(
                b, w.time_row, tr.left_space, w.left_space_idx, nf, nx, d, one(ST))
            _sparse_mul_col!(w.time_row, Mμ, data.boundary_multiplier, h, d, nμ)
            _add_tensor_load_sparse!(
                b, w.time_row, tr.right_space, w.right_space_idx, nf, nx, d, -one(ST))
        end
        _sparse_trace_constraint!(b, w.target_proj, 0, view(c.ansatz.coeffs, 1, :, d),
            Mλ, one(ST), nfree, D, nλ, nμ, :top, d)
    end
    nμ == 0 && return nothing
    end_coefficients!(data, c.ansatz.coeffs, nx, nt, D)
    for d in 1:D
        _sparse_trace_constraint!(b, w.boundary_target_proj, 0,
            view(w.left_coefficients, :, d), Mμ, h, nfree, D, nλ, nμ, :left, d)
        _sparse_trace_constraint!(b, w.boundary_target_proj, nμ,
            view(w.right_coefficients, :, d), Mμ, h, nfree, D, nλ, nμ, :right, d)
    end
    return nothing
end
function coupling_unknowns!(data::MultiplierData{ST}, x::AbstractVector{ST}, D::Integer) where {ST}
    nλ, nμ = size(data.initial_multiplier, 1), size(data.boundary_basis, 1)
    nf = length(x) - multiplier_unknowns(data)
    for d in 1:D, p in 1:nλ

        data.top_multiplier[p, d] = x[multiplier_index(nf, D, nλ, nμ, :top, d, p)]
    end
    for d in 1:D, p in 1:nμ

        data.boundary_multiplier[p, d] = x[multiplier_index(nf, D, nλ, nμ, :left, d, p)]
        data.boundary_multiplier[nμ + p, d] = x[multiplier_index(
            nf, D, nλ, nμ, :right, d, p)]
    end
    return nothing
end
function coupling_update!(data::MultiplierData{ST}, x::AbstractVector{ST},
        ::SpaceTimeGalerkinCache{ST}, ::SpaceTimeAnsatz, ::LagrangianPDEProblem) where {ST}
    D, λb = size(data.top_multiplier, 2), data.multiplier_basis
    coupling_unknowns!(data, x, D)
    for d in 1:D, r in axes(λb, 2)

        data.top_values[r, d] = row_dot(transpose(λb), r, view(data.top_multiplier, :, d))
    end
    return nothing
end
function project!(coeffs::AbstractMatrix{ST}, r₀::Integer, proj::AbstractMatrix{ST},
        vals::AbstractMatrix{ST}) where {ST}
    for d in axes(vals, 2), p in axes(proj, 1)

        coeffs[r₀ + p - 1, d] = row_dot(proj, p, view(vals, :, d))
    end
    return nothing
end
function end_coefficients!(data::MultiplierData{ST}, coeffs::Array{ST, 3},
        nx::Integer, nt::Integer, D::Integer) where {ST}
    w, t = data.work, data.traces
    fill!(w.left_coefficients, zero(ST))
    fill!(w.right_coefficients, zero(ST))
    for d in 1:D
        for j in w.left_space_idx
            ls = t.left_space[j]
            for a in 1:nt
                w.left_coefficients[a, d] += coeffs[a, j, d] * ls
            end
        end
        for j in w.right_space_idx
            rs = t.right_space[j]
            for a in 1:nt
                w.right_coefficients[a, d] += coeffs[a, j, d] * rs
            end
        end
    end
    return nothing
end
function end_slopes!(data::MultiplierData{ST}, coeffs::Array{ST, 3},
        nx::Integer, nt::Integer, D::Integer) where {ST}
    w, t = data.work, data.traces
    fill!(w.left_slopes, zero(ST))
    fill!(w.right_slopes, zero(ST))
    for d in 1:D, j in 1:nx

        ls = t.left_slope[j]
        rs = t.right_slope[j]
        for a in 1:nt
            c_aj = coeffs[a, j, d]
            w.left_slopes[a, d] += c_aj * ls
            w.right_slopes[a, d] += c_aj * rs
        end
    end
    return nothing
end
function edge_flux!(data::MultiplierData{ST}, c::SpaceTimeGalerkinCache{ST},
        problem::LagrangianPDEProblem, edge::Integer, h) where {ST}
    tq, tr = boundary_time_tabulation(c.ansatz), data.traces
    qt, D, hh = nquadrature(tq), size(tr.t_u, 2), convert(ST, h)
    vals = edge == 1 ? data.work.left_coefficients : data.work.right_coefficients
    slps = edge == 1 ? data.work.left_slopes : data.work.right_slopes
    for d in 1:D
        for rt in 1:qt
            u, v, w = zero(ST), zero(ST), zero(ST)
            for l in axes(tq.index, 2)
                a = tq.index[rt, l]
                a == 0 && continue
                u += vals[a, d] * tq.value[rt, l]
                v += vals[a, d] * tq.slope[rt, l]
                w += slps[a, d] * tq.value[rt, l]
            end
            tr.t_u[rt, d], tr.t_v[rt, d], tr.t_w[rt, d] = u, v / hh, w
        end
    end
    x_end = edge == 1 ? xspan(problem)[1] : xspan(problem)[2]
    return flux_load!(tr.t_load, problem.density, tr.t_u, tr.t_v, tr.t_w,
        point_parameters(parameters(problem), x_end))
end
function flux_load!(load::AbstractMatrix{ST}, density, u::AbstractMatrix,
        v::AbstractMatrix, w::AbstractMatrix, params) where {ST}
    D = size(u, 2)
    if D > 3
        density isa LagrangianDensity ||
            return _flux_load!(load, density, u, v, w, params, Val(D))
        # the components of a scalar density are independent: each is the case `D == 1`
        for c in 1:D
            flux_load!(view(load, :, c:c), density, view(u, :, c:c), view(v, :, c:c),
                view(w, :, c:c), params)
        end
        return nothing
    end
    for r in axes(u, 1)
        if D == 1
            load[r, 1] = point_derivatives(density, u, v, w, r, params, Val(1)).w[1]
        elseif D == 2
            load[r, 1], load[r, 2] = point_derivatives(density, u, v, w, r, params, Val(2)).w
        elseif D == 3
            dw = point_derivatives(density, u, v, w, r, params, Val(3)).w
            load[r, 1], load[r, 2], load[r, 3] = dw[1], dw[2], dw[3]
        end
    end
    return nothing
end
# The function barrier of `flux_load!` for a coupled density with `D > 3`, as
# `_density_derivatives!` is.
function _flux_load!(load, density, u, v, w, params, ::Val{D}) where {D}
    for r in axes(u, 1)
        dw = point_derivatives(density, u, v, w, r, params, Val(D)).w
        for c in 1:D
            load[r, c] = dw[c]
        end
    end
    return nothing
end
function project_momentum!(dest::AbstractMatrix{ST}, data::MultiplierData{ST},
        problem::LagrangianPDEProblem, xnodes = nothing) where {ST}
    tr = data.traces
    momentum_load!(tr.x_load, problem.density, tr.x_u, tr.x_v, tr.x_w, parameters(problem);
        xnodes = xnodes)
    return project!(dest, 1, data.projection, tr.x_load)
end
function coupling_guess!(data::MultiplierData{ST}, c::SpaceTimeGalerkinCache{ST},
        ansatz::TensorBSplineAnsatz, problem::LagrangianPDEProblem, sol) where {ST}
    nt, (nx, D) = ntime_functions(ansatz), size(c.ansatz.top)
    nλ, nμ = size(data.initial_multiplier, 1), size(data.boundary_basis, 1)
    h, nf, tr = timestep(problem), nt * nx * D, data.traces
    scatter!(c.ansatz.coeffs, c.x, nothing, nt)
    top_values!(tr.x_u, tr.x_v, tr.x_w, c.ansatz, trace_evaluation(c.ansatz), h)
    project_momentum!(data.work.guess_multiplier, data, problem,
        c.ansatz.tabulation.space.node)
    for d in 1:D, p in 1:nλ

        c.x[multiplier_index(nf, D, nλ, nμ, :top, d, p)] = data.work.guess_multiplier[p, d]
    end
    nμ == 0 && return nothing
    end_coefficients!(data, c.ansatz.coeffs, nx, nt, D)
    end_slopes!(data, c.ansatz.coeffs, nx, nt, D)
    for (eidx, esym) in ((1, :left), (2, :right))
        edge_flux!(data, c, problem, eidx, h)
        r₀ = (eidx - 1) * nμ
        project!(data.boundary_multiplier, r₀ + 1, data.boundary_projection, tr.t_load)
        for d in 1:D, p in 1:nμ

            c.x[multiplier_index(nf, D, nλ, nμ, esym, d, p)] = data.boundary_multiplier[r₀ + p, d]
        end
    end
    return nothing
end

# What the bottom multiplier contributes once per slab: its load on the coefficient rows of a
# B-spline ansatz.
function bottom_multiplier!(data::MultiplierData{ST}, ::SpaceTimeGalerkinCache{ST},
        ::TensorBSplineAnsatz) where {ST}
    Mλ = data.work.space_coupling
    for d in axes(data.initial_multiplier, 2)
        _sparse_mul_col!(view(data.bottom_load, :, d), Mλ, data.initial_multiplier,
            one(ST), d)
    end
    return nothing
end

function slab_bottom!(c::SpaceTimeGalerkinCache{ST}, data::MultiplierData{ST},
        problem::LagrangianPDEProblem, ansatz::TensorBSplineAnsatz, sol) where {ST}
    tr, w = data.traces, data.work
    if c.steps == 0
        w.target .= initial_condition_sample(ST, problem, ansatz)
        ics = problem.ics_function(collect(space_quadrature_nodes(ansatz)), parameters(problem))
        tr.x_u .= ics.u
        tr.x_v .= ics.v
        tr.x_w .= ics.w
        project_momentum!(data.initial_multiplier, data, problem,
            c.ansatz.tabulation.space.node)
    else
        w.target .= c.trace_u
        copyto!(data.initial_multiplier, data.top_multiplier)
    end
    _project_target!(w.target_proj, 0, data.multiplier_basis, w.space_weights, w.target, 0)
    bottom_multiplier!(data, c, ansatz)
    nμ = size(data.boundary_basis, 1)
    nμ == 0 && return nothing
    tq, h = boundary_time_tabulation(c.ansatz), timestep(problem)
    qt, D, t₀ = nquadrature(tq), size(w.boundary_target, 2), slab_start(problem, sol)
    for rt in 1:qt
        bcs = problem.bcs_function(t₀ + h * tq.node[rt], parameters(problem))
        for d in 1:D
            w.boundary_target[rt, d] = ST(bcs.left.u[d])
            w.boundary_target[qt + rt, d] = ST(bcs.right.u[d])
        end
    end
    _project_target!(w.boundary_target_proj, 0, data.boundary_basis, w.time_weights,
        w.boundary_target, 0)
    _project_target!(w.boundary_target_proj, nμ, data.boundary_basis, w.time_weights,
        w.boundary_target, qt)
    return nothing
end
function check_coupling(::LagrangianPDEProblem, c::MultiplierCoupling, a::TensorBSplineAnsatz)
    b, want = x_boundary(a), imposes_boundary_conditions(c) ? Free : Dirichlet
    b isa want ||
        throw(ArgumentError("$(nameof(typeof(c))) needs x_boundary = $want(), got $(nameof(typeof(b)))"))
    return nothing
end
function coupling_internal(c::MultiplierCoupling, a::TensorBSplineAnsatz, p::LagrangianPDEProblem)
    (top_multiplier = zeros(datatype(p), first(multiplier_counts(c, a)), components(p)),)
end
function copy_internal_variables!(sol::SolutionStep, c::SpaceTimeGalerkinCache{
        <:Any, <:Any, <:MultiplierData})
    (copyto!(internal(sol).top_multiplier, c.coupling.top_multiplier); nothing)
end
function copy_coupling_data!(
        c::MultiplierData{ST1}, data::MultiplierData{ST2}) where {ST1, ST2}
    c === data && return nothing
    c.initial_multiplier .= data.initial_multiplier
    c.bottom_load .= data.bottom_load
    c.work.target .= data.work.target
    c.work.boundary_target .= data.work.boundary_target
    if ST1 === ST2 || ST1 <: Dual{<:Any, ST2}
        c.work.target_proj .= data.work.target_proj
        c.work.boundary_target_proj .= data.work.boundary_target_proj
    else
        w = c.work
        _project_target!(w.target_proj, 0, c.multiplier_basis, w.space_weights,
            w.target, 0)
        nμ = size(c.boundary_basis, 1)
        if nμ > 0
            qt = length(w.time_weights)
            _project_target!(w.boundary_target_proj, 0, c.boundary_basis, w.time_weights,
                w.boundary_target, 0)
            _project_target!(w.boundary_target_proj, nμ, c.boundary_basis, w.time_weights,
                w.boundary_target, qt)
        end
    end
    return nothing
end
