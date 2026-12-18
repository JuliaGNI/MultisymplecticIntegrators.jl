"""
    AxisTabulation{T}

The assembly tables of one axis of the tensor ansatz: at every point of the composite Gauss rule,
the indices of the basis functions that are nonzero there and the values of those functions and of
their first derivative, together with the nodes and the weights.

The tables are dense, `q × width`: a basis function of degree `p` is nonzero on `p + 1` cells, so
the support at one point is `width` functions wide (`p + 1` away from an end, wider for a recombined
basis, whose functions may reach further). An entry whose index is zero is padding and carries no
term.
"""
struct AxisTabulation{T}
    nbasis::Int
    index::Matrix{Int}
    value::Matrix{T}
    slope::Matrix{T}
    node::Vector{T}
    weight::Vector{T}
end

function AxisTabulation(axis::SplineQuadrature{T}) where {T}
    Φ0 = basis_values(axis, 0)
    Φ1 = basis_values(axis, 1)
    node = quadrature_nodes(axis)
    weight = quadrature_weights(axis)
    q = length(node)
    width = maximum(length(nzrange(Φ0, k)) for k in 1:q)
    n = size(Φ0, 1)
    index = zeros(Int, q, width)
    value = zeros(T, q, width)
    slope = zeros(T, q, width)
    for k in 1:q
        for (l, entry) in enumerate(nzrange(Φ0, k))
            index[k, l] = rowvals(Φ0)[entry]
            value[k, l] = nonzeros(Φ0)[entry]
        end
        for (l, entry) in enumerate(nzrange(Φ1, k))
            slope[k, l] = nonzeros(Φ1)[entry]
        end
    end
    return AxisTabulation{T}(n, index, value, slope, node, weight)
end

"""The number of Gauss points of the axis."""
nquadrature(axis::AxisTabulation) = size(axis.index, 1)

"""
    SlabTabulation{T}

The assembly tables of a tensor B-spline ansatz, from its tensor quadrature: one
[`AxisTabulation`](@ref) per direction.
"""
struct SlabTabulation{T}
    time::AxisTabulation{T}
    space::AxisTabulation{T}
end

function SlabTabulation(q::TensorProductQuadrature{T, 2}) where {T}
    rules = quadratures(q)
    return SlabTabulation{T}(AxisTabulation(rules[1]), AxisTabulation(rules[2]))
end

@inline _unwrap_alias(A::SubArray) = A
@inline function _unwrap_alias(A::AbstractArray)
    p = parent(A)
    return p === A ? A : _unwrap_alias(p)
end

@inline function _root_array(A::AbstractArray)
    p = parent(A)
    return p === A ? A : _root_array(p)
end

@inline _is_int_index(::Integer) = true
@inline _is_int_index(::AbstractArray{<:Integer}) = true
@inline _is_int_index(::Any) = false

@inline _indices_overlap(::Tuple{}, ::Tuple{}) = true
@inline function _indices_overlap(idxA::Tuple, idxB::Tuple)
    a, b = first(idxA), first(idxB)
    (_is_int_index(a) && _is_int_index(b) && isdisjoint(a, b)) && return false
    return _indices_overlap(Base.tail(idxA), Base.tail(idxB))
end

@inline function _same_storage_layout(A::AbstractArray, B::AbstractArray)
    A === B && return true
    if A isa StridedArray && B isa StridedArray
        axes(A) == axes(B) || return false
        strides(A) == strides(B) || return false
        Base.elsize(A) == Base.elsize(B) || return false
        (isempty(A) || isempty(B)) && return false
        return Base.GC.@preserve A B UInt(pointer(A)) == UInt(pointer(B))
    end
    return false
end

@inline function _byte_span(A::DenseArray)
    lo = UInt(pointer(A))
    hi = lo + UInt(length(A)) * UInt(Base.elsize(A))
    return (lo, hi)
end

@inline function _byte_span(A::StridedArray)
    base = UInt(pointer(A))
    es = UInt(Base.elsize(A))
    sz = size(A)
    st = strides(A)
    min_off = 0
    max_off = 0
    for d in 1:ndims(A)
        δ = (sz[d] - 1) * st[d]
        if δ < 0
            min_off += δ
        else
            max_off += δ
        end
    end
    lo = base - UInt(-min_off) * es
    hi = base + UInt(max_off + 1) * es
    return (lo, hi)
end

@inline function _spans_overlap(A::StridedArray, B::StridedArray)
    return Base.GC.@preserve A B begin
        loA, hiA = _byte_span(A)
        loB, hiB = _byte_span(B)
        loA < hiB && loB < hiA
    end
end

function _matrices_alias(A::AbstractMatrix, B::AbstractMatrix)
    (isempty(A) || isempty(B)) && return false
    A === B && return true
    uA, uB = _unwrap_alias(A), _unwrap_alias(B)
    if uA isa SubArray && uB isa SubArray && _same_storage_layout(parent(uA), parent(uB))
        idxA, idxB = parentindices(uA), parentindices(uB)
        if length(idxA) == length(idxB) == ndims(parent(uA))
            return _indices_overlap(idxA, idxB)
        end
    end
    if uA isa StridedArray && uB isa StridedArray
        return _spans_overlap(uA, uB)
    end
    rA, rB = _root_array(uA), _root_array(uB)
    rA === rB && return true
    if rA isa StridedArray && rB isa StridedArray
        return _spans_overlap(rA, rB)
    end
    return false
end

"""
    slab_values!(u, v, w, coeffs, tabulation, h)
    slab_values!(u, v, w, coeffs, tabulation, h, sf_val, sf_slp)

The field and its two derivatives at every point of the quadrature grid, from the coefficient array
`coeffs` of size `(Nt, Nx, D)`, laid out component-major, using two-stage sum-factorization with
`(qt × Nx)` scratch matrices `sf_val` and `sf_slp`.

`v` is the derivative in physical time, `∂ₜu = ∂_{t̂}u / h`, and `w` the derivative in space.
"""
function slab_values!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        coeffs::AbstractArray{ST, 3}, tabulation::SlabTabulation, h,
        sf_val::AbstractMatrix{ST}, sf_slp::AbstractMatrix{ST}) where {ST}
    t = tabulation.time
    x = tabulation.space
    qt = nquadrature(t)
    qx = nquadrature(x)
    nx = size(coeffs, 2)
    D = size(coeffs, 3)
    Base.require_one_based_indexing(sf_val, sf_slp)
    size(sf_val) == (qt, nx) ||
        throw(DimensionMismatch("sf_val has size $(size(sf_val)), expected ($qt, $nx)"))
    size(sf_slp) == (qt, nx) ||
        throw(DimensionMismatch("sf_slp has size $(size(sf_slp)), expected ($qt, $nx)"))
    _matrices_alias(sf_val, sf_slp) &&
        throw(ArgumentError("slab_values!: sf_val and sf_slp must not alias"))
    hh = convert(ST, h)
    for d in 1:D
        # Stage 1: contract time into (qt × nx) scratch buffers
        for j in 1:nx
            for q in 1:qt
                sf_val[q, j] = zero(ST)
                sf_slp[q, j] = zero(ST)
            end
            for k in axes(t.index, 2)
                for q in 1:qt
                    ik = t.index[q, k]
                    ik == 0 && continue
                    c = coeffs[ik, j, d]
                    sf_val[q, j] += c * t.value[q, k]
                    sf_slp[q, j] += c * t.slope[q, k]
                end
            end
        end
        # Stage 2: contract space with stride-1 inner loop in q
        for r in 1:qx
            for q in 1:qt
                u[q, r, d] = zero(ST)
                v[q, r, d] = zero(ST)
                w[q, r, d] = zero(ST)
            end
            for l in axes(x.index, 2)
                jl = x.index[r, l]
                jl == 0 && continue
                ψ = x.value[r, l]
                ψ′ = x.slope[r, l]
                for q in 1:qt
                    sv = sf_val[q, jl]
                    u[q, r, d] += sv * ψ
                    v[q, r, d] += sf_slp[q, jl] * ψ
                    w[q, r, d] += sv * ψ′
                end
            end
            for q in 1:qt
                v[q, r, d] /= hh
            end
        end
    end
    return nothing
end

function slab_values!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        coeffs::AbstractArray{ST, 3}, tabulation::SlabTabulation, h) where {ST}
    qt = nquadrature(tabulation.time)
    nx = size(coeffs, 2)
    sf_val = Matrix{ST}(undef, qt, nx)
    sf_slp = Matrix{ST}(undef, qt, nx)
    return slab_values!(u, v, w, coeffs, tabulation, h, sf_val, sf_slp)
end

"""
    density_derivatives!(∂u, ∂v, ∂w, density, u, v, w, params; xnodes = nothing)

`∂L/∂u`, `∂L/∂v` and `∂L/∂w` at every point of the quadrature grid, from the sampled field.

Both a scalar `LagrangianDensity` and a density whose components couple — the vector density of
`VectorWave` — are evaluated through `point_derivatives`, which returns the components of each point
as `D`-tuples without allocating. When `xnodes` is given and `params` carries key `:x`,
[`point_parameters`](@ref) substitutes `xnodes[r]` at each spatial quadrature node.
"""
function density_derivatives!(∂u::AbstractArray{ST, 3}, ∂v::AbstractArray{ST, 3},
        ∂w::AbstractArray{ST, 3}, density, u::AbstractArray{ST, 3},
        v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3}, params;
        xnodes = nothing) where {ST}
    D = size(u, 3)
    if D == 1
        for r in axes(u, 2)
            pr = xnodes === nothing ? params : point_parameters(params, xnodes[r])
            for q in axes(u, 1)
                d = point_derivatives(density, u, v, w, q, r, pr, Val(1))
                ∂u[q, r, 1] = d.u[1]
                ∂v[q, r, 1] = d.v[1]
                ∂w[q, r, 1] = d.w[1]
            end
        end
    elseif D == 2
        for r in axes(u, 2)
            pr = xnodes === nothing ? params : point_parameters(params, xnodes[r])
            for q in axes(u, 1)
                d = point_derivatives(density, u, v, w, q, r, pr, Val(2))
                for c in 1:2
                    ∂u[q, r, c] = d.u[c]
                    ∂v[q, r, c] = d.v[c]
                    ∂w[q, r, c] = d.w[c]
                end
            end
        end
    elseif D == 3
        for r in axes(u, 2)
            pr = xnodes === nothing ? params : point_parameters(params, xnodes[r])
            for q in axes(u, 1)
                d = point_derivatives(density, u, v, w, q, r, pr, Val(3))
                for c in 1:3
                    ∂u[q, r, c] = d.u[c]
                    ∂v[q, r, c] = d.v[c]
                    ∂w[q, r, c] = d.w[c]
                end
            end
        end
    elseif density isa LagrangianDensity
        # the components of a scalar density are independent: each is the case `D == 1`
        for c in 1:D
            density_derivatives!(view(∂u, :, :, c:c), view(∂v, :, :, c:c),
                view(∂w, :, :, c:c), density, view(u, :, :, c:c), view(v, :, :, c:c),
                view(w, :, :, c:c), params; xnodes = xnodes)
        end
    else
        _density_derivatives!(∂u, ∂v, ∂w, density, u, v, w, params, Val(D); xnodes = xnodes)
    end
    return nothing
end

# The function barrier of `density_derivatives!` for a coupled density with `D > 3`: `Val(D)` is
# built once per call and not at every point, so the point loop does not dispatch dynamically.
function _density_derivatives!(
        ∂u, ∂v, ∂w, density, u, v, w, params, ::Val{D}; xnodes = nothing) where {D}
    for r in axes(u, 2)
        pr = xnodes === nothing ? params : point_parameters(params, xnodes[r])
        for q in axes(u, 1)
            d = point_derivatives(density, u, v, w, q, r, pr, Val(D))
            for c in 1:D
                ∂u[q, r, c] = d.u[c]
                ∂v[q, r, c] = d.v[c]
                ∂w[q, r, c] = d.w[c]
            end
        end
    end
    return nothing
end

"""
    interior_weak_form!(residual, ∂u, ∂v, ∂w, tabulation, h)
    interior_weak_form!(residual, ∂u, ∂v, ∂w, tabulation, h, sf_val, sf_slp)

The interior weak Euler–Lagrange form of one slab, from the derivatives of the density at the
quadrature points, evaluated via two-stage sum-factorization with `(qt × Nx)` scratch matrices
`sf_val` and `sf_slp`.

For a test function `φ` it reads

```math
\\int_0^1 \\!\\! \\int_{x_{\\min}}^{x_{\\max}}
\\Bigl( h \\, \\frac{\\partial L}{\\partial u} \\, \\phi
     + \\frac{\\partial L}{\\partial v} \\, \\partial_{\\hat t} \\phi
     + h \\, \\frac{\\partial L}{\\partial w} \\, \\partial_x \\phi \\Bigr) \\, dx \\, d\\hat t ,
```

which is the variation of the action `\\int \\int L \\, dt \\, dx` with the derivatives left on the
test function, `dt = h \\, d\\hat t`. The one factor of `h` that the `v` term does not carry is the
`1 / h` of `∂ₜu = ∂_{t̂}u / h`, so the three terms are the three of `δS` with no factor dropped. The
residual is that form for every basis function, in the coefficient layout of the slab.
"""
function interior_weak_form!(residual::AbstractArray{ST, 3}, ∂u::AbstractArray{ST, 3},
        ∂v::AbstractArray{ST, 3}, ∂w::AbstractArray{ST, 3}, tabulation::SlabTabulation,
        h, sf_val::AbstractMatrix{ST}, sf_slp::AbstractMatrix{ST}) where {ST}
    t = tabulation.time
    x = tabulation.space
    qt = nquadrature(t)
    qx = nquadrature(x)
    nx = size(residual, 2)
    Base.require_one_based_indexing(sf_val, sf_slp)
    size(sf_val) == (qt, nx) ||
        throw(DimensionMismatch("sf_val has size $(size(sf_val)), expected ($qt, $nx)"))
    size(sf_slp) == (qt, nx) ||
        throw(DimensionMismatch("sf_slp has size $(size(sf_slp)), expected ($qt, $nx)"))
    _matrices_alias(sf_val, sf_slp) &&
        throw(ArgumentError("interior_weak_form!: sf_val and sf_slp must not alias"))
    hh = convert(ST, h)
    fill!(residual, zero(ST))
    for d in axes(residual, 3)
        # Stage 1: contract space with stride-1 inner loop in q
        fill!(sf_val, zero(ST))
        fill!(sf_slp, zero(ST))
        for r in 1:qx
            wx = convert(ST, x.weight[r])
            for l in axes(x.index, 2)
                jl = x.index[r, l]
                jl == 0 && continue
                wψ = wx * x.value[r, l]
                wψ′ = wx * x.slope[r, l]
                hwψ = hh * wψ
                hwψ′ = hh * wψ′
                for q in 1:qt
                    sf_val[q, jl] += hwψ * ∂u[q, r, d] + hwψ′ * ∂w[q, r, d]
                    sf_slp[q, jl] += wψ * ∂v[q, r, d]
                end
            end
        end
        # Stage 2: contract time weighted by t.weight into residual[:, j, d]
        for j in 1:nx
            for k in axes(t.index, 2)
                for q in 1:qt
                    ik = t.index[q, k]
                    ik == 0 && continue
                    wt = t.weight[q]
                    residual[ik, j, d] += wt * (sf_val[q, j] * t.value[q, k] +
                                           sf_slp[q, j] * t.slope[q, k])
                end
            end
        end
    end
    return nothing
end

function interior_weak_form!(residual::AbstractArray{ST, 3}, ∂u::AbstractArray{ST, 3},
        ∂v::AbstractArray{ST, 3}, ∂w::AbstractArray{ST, 3}, tabulation::SlabTabulation,
        h) where {ST}
    qt = nquadrature(tabulation.time)
    nx = size(residual, 2)
    sf_val = Matrix{ST}(undef, qt, nx)
    sf_slp = Matrix{ST}(undef, qt, nx)
    return interior_weak_form!(residual, ∂u, ∂v, ∂w, tabulation, h, sf_val, sf_slp)
end

"""
    boundary_form!(load, values, tabulation)

The weak form of a boundary trace: the load `∫ values(x) φ_j(x) dx` of a trace given at the nodes of
the space quadrature, on the functions of the space basis.

It is the top-row weak form that a [`CoefficientRestriction`](@ref) carries into the next slab, and
the initial momentum of the first slab, which is why both are the same construction.
"""
function boundary_form!(load::AbstractMatrix{ST}, values::AbstractMatrix{ST},
        tabulation::SlabTabulation) where {ST}
    x = tabulation.space
    fill!(load, zero(ST))
    for d in axes(values, 2), r in 1:nquadrature(x)

        ω = x.weight[r] * values[r, d]
        for l in axes(x.index, 2)
            jl = x.index[r, l]
            jl == 0 && continue
            load[jl, d] += ω * x.value[r, l]
        end
    end
    return nothing
end
