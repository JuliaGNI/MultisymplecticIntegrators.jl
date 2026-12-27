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

function _check_axis_cell_widths(bps::AbstractVector{T}) where {T <: AbstractFloat}
    min_w = floatmin(T)
    for cell in 1:(length(bps) - 1)
        Δ = bps[cell + 1] - bps[cell]
        (isfinite(Δ) && Δ ≥ min_w) || throw(ArgumentError(
            "AxisTabulation: cell $cell has width $Δ < floatmin($T) = $min_w"))
    end
    return nothing
end

_check_axis_cell_widths(::AbstractVector) = nothing

function AxisTabulation(axis::SplineQuadrature{T}) where {T}
    _check_axis_cell_widths(breakpoints(basis(axis)))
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

function _composite_gauss_nodes_weights(basis::BSplineBasis{T}, nq::Integer) where {T}
    !(nq isa Bool) && nq ≥ 1 ||
        throw(ArgumentError("nq must be an integer ≥ 1, got $nq"))
    bps = breakpoints(basis)
    _check_axis_cell_widths(bps)
    nc = length(bps) - 1
    max_nq = (typemax(Int) ÷ max(sizeof(T), 1)) ÷ max(nc, 1)
    nq ≤ max_nq ||
        throw(ArgumentError("nq is too large for $nc cells of $T, got $nq"))
    nq_int = Int(nq)
    q = nc * nq_int
    ref_nodes, ref_weights = gauss_legendre(nq_int, T)
    node = Vector{T}(undef, q)
    weight = Vector{T}(undef, q)
    for cell in 1:nc
        a = bps[cell]
        Δ = bps[cell + 1] - a
        for j in 1:nq_int
            k = (cell - 1) * nq_int + j
            node[k] = a + Δ * ref_nodes[j]
            weight[k] = Δ * ref_weights[j]
        end
    end
    return node, weight
end

# Direct composite Gauss–Legendre tabulation on a `BSplineBasis` with non-subnormal cell widths
# (used for the normalised `[0, 1]` time basis without assembling a `SimpleSplines` mass matrix).
function AxisTabulation(basis::BSplineBasis{T}, nq::Integer) where {T}
    node, weight = _composite_gauss_nodes_weights(basis, nq)
    q = length(node)
    width = degree(basis) + 1
    n = nbasis(basis)
    index = zeros(Int, q, width)
    value = zeros(T, q, width)
    slope = zeros(T, q, width)
    vals = Vector{T}(undef, width)
    dvals = Vector{T}(undef, width)
    for k in 1:q
        x = node[k]
        i0 = evaluate_all!(vals, basis, x, 0)
        evaluate_all!(dvals, basis, x, 1)
        for l in 1:width
            index[k, l] = i0 + l - 1
            value[k, l] = vals[l]
            slope[k, l] = dvals[l]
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

"""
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
