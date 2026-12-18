"""
    CoMovingSplineAnsatz(; degree, ncells = nothing, xspan = nothing, xmesh = nothing, n = nothing)

A co-moving periodic B-spline space-time ansatz on `SimpleSplines`.

On a periodic space interval `xspan = (a, b)` of period `L = b - a`, the ansatz approximates the
field in a co-moving reference coordinate `ξ = x - s(t̂) (mod L)` by

```math
u_h(t̂, x) = \\sum_{k=1}^{N_t} \\sum_{j=1}^{N_x} c_{k,j} \\, \\phi_k(t̂) \\, B_j(x - s(t̂)),
\\qquad
s(t̂) = \\sum_{k=1}^{N_t} s_k \\, \\phi_k(t̂),
```

where `\\phi_k` is a clamped B-spline basis of degree `degree[1]` on `ncells[1]` uniform cells of
`[0, 1]`, `B_j` is a periodic B-spline basis of degree `degree[2]` on `xmesh` (or on `ncells[2]`
uniform cells of `xspan` when `xmesh` is omitted), and `s(t̂)` is a collective spatial translation.

The slab action is integrated on the fixed knot-aligned Gauss–Legendre rule of the reference
periodic basis `B_j(ξ)`, so spatial quadrature nodes track the moving knots smoothly with no
knot-crossing discontinuities and the physical time derivative is
`∂ₜu = ∂_{t̂}u^{co} / h - (s'(t̂) / h) ∂ₓu`.

When `xmesh` is provided (for example a `SimpleSplines.GeneralMesh` or `GradedMesh` concentrated on
a sharp feature), `xspan` defaults to `(first(xmesh), last(xmesh))` and `ncells[2]` to
`ncells(xmesh)`. `n` sets the Gauss–Legendre node count per cell in each direction (default
`p + 1` for degree `p`). Both degrees must be at least 1, `ncells[1] ≥ 1`, and `ncells[2] ≥ 4`.

`CoMovingSplineAnsatz` pairs with [`CoefficientRestriction`](@ref) and uses a truncated-SVD
`GeometricSolvers.Newton` solver (`rtol = √eps(T)`) by default. A field with no slope, `∂ₓu ≡ 0`,
does not depend on the shift, so the shift columns of the slab Jacobian vanish there; the truncated
SVD keeps such a slab solvable. It supports unforced, translation-invariant periodic problems
(densities whose parameters carry no `:x` key and `forcing = nothing`); space-dependent densities
and forced problems are refused by [`check_ansatz`](@ref).

The solution on `xgrid(problem)` is the physical field. The trace of a step (the `traces` of
[`integrate`](@ref)) is stored in the co-moving frame: its value at the node `ξ_r` of
[`space_quadrature_nodes`](@ref) belongs to the physical point `ξ_r + s_top (mod L)`, where `s_top`
is the shift at the top of the slab, which the run does not record. A diagnostic that integrates a
translation-invariant density over the period, such as [`energy_error`](@ref), is unaffected.
"""
struct CoMovingSplineAnsatz{
    T, BT <: TensorProductBasis{T, 2}, QB <: TensorProductQuadrature} <: SpaceTimeAnsatz
    degree::Tuple{Int, Int}
    ncells::Tuple{Int, Int}
    xspan::NTuple{2, T}
    basis::BT
    quadrature::QB
end

function CoMovingSplineAnsatz(; degree, ncells = nothing, xspan = nothing,
        xmesh::Union{Nothing, Mesh} = nothing, n = nothing)
    d = _per_axis(degree, :degree)
    _check_degree(d)
    if xmesh === nothing
        ncells === nothing &&
            throw(ArgumentError("ncells must be given when xmesh is not provided"))
        xspan === nothing &&
            throw(ArgumentError("xspan must be given when xmesh is not provided"))
        c = _per_axis(ncells, :ncells)
        c[1] ≥ 1 || throw(ArgumentError("ncells[1] must be ≥ 1, got $(c[1])"))
        c[2] ≥ 4 ||
            throw(ArgumentError("ncells[2] must be ≥ 4 for periodic splines, got $(c[2])"))
        T = _coordinate_type(xspan)
        xsp = (convert(T, xspan[1]), convert(T, xspan[2]))
        (isfinite(xsp[1]) && isfinite(xsp[2])) ||
            throw(ArgumentError("xspan must be finite, got $xsp"))
        xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
        mesh_x = UniformMesh(c[2], xsp[1] .. xsp[2])
    else
        xm_cells = SimpleSplines.ncells(xmesh)
        xm_cells ≥ 4 ||
            throw(ArgumentError("xmesh must have ≥ 4 cells for periodic splines, got $xm_cells"))
        xm_a, xm_b = first(xmesh), last(xmesh)
        (isfinite(xm_a) && isfinite(xm_b)) ||
            throw(ArgumentError("xmesh endpoints must be finite, got ($xm_a, $xm_b)"))
        xm_a < xm_b ||
            throw(ArgumentError("xmesh must have increasing endpoints, got ($xm_a, $xm_b)"))
        if xspan === nothing
            T = _coordinate_type((xm_a, xm_b))
            xsp = (convert(T, xm_a), convert(T, xm_b))
        else
            T = _coordinate_type(xspan)
            xsp = (convert(T, xspan[1]), convert(T, xspan[2]))
            (isfinite(xsp[1]) && isfinite(xsp[2])) ||
                throw(ArgumentError("xspan must be finite, got $xsp"))
            xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
            eltype(xmesh) === T || throw(ArgumentError(
                "xmesh element type $(eltype(xmesh)) does not match xspan type $T"))
            (xm_a == xsp[1] && xm_b == xsp[2]) || throw(ArgumentError(
                "xmesh span ($xm_a, $xm_b) does not match xspan $xsp"))
        end
        if ncells === nothing
            c = (1, Int(xm_cells))
        elseif ncells isa Integer
            c = (Int(ncells), Int(xm_cells))
        else
            c = _per_axis(ncells, :ncells)
            c[2] == xm_cells || throw(ArgumentError(
                "ncells[2] ($(c[2])) does not match ncells(xmesh) ($xm_cells)"))
        end
        c[1] ≥ 1 || throw(ArgumentError("ncells[1] must be ≥ 1, got $(c[1])"))
        mesh_x = xmesh
    end
    tbasis = BSplineBasis(UniformMesh(c[1], zero(T) .. one(T)), d[1])
    xbasis = BSplineBasis(mesh_x, d[2], Periodic())
    tp_basis = TensorProductBasis(tbasis, xbasis)
    order = n === nothing ? map(_default_quadrature_order, d) : _per_axis(n, :n)
    all(>=(1), order) || throw(ArgumentError("n must be ≥ 1, got $order"))
    quad = TensorProductQuadrature(tp_basis; nq = order)
    return CoMovingSplineAnsatz{T, typeof(tp_basis), typeof(quad)}(
        d, c, xsp, tp_basis, quad)
end

basis(ansatz::CoMovingSplineAnsatz) = ansatz.basis
quadrature(ansatz::CoMovingSplineAnsatz) = ansatz.quadrature
degree(ansatz::CoMovingSplineAnsatz) = ansatz.degree
ncells(ansatz::CoMovingSplineAnsatz) = ansatz.ncells
xspan(ansatz::CoMovingSplineAnsatz) = ansatz.xspan
time_basis(ansatz::CoMovingSplineAnsatz) = bases(basis(ansatz))[1]
space_basis(ansatz::CoMovingSplineAnsatz) = bases(basis(ansatz))[2]
ntime_functions(ansatz::CoMovingSplineAnsatz) = nbasis(time_basis(ansatz))
nspace_functions(ansatz::CoMovingSplineAnsatz) = nbasis(space_basis(ansatz))

"""
The nodes `ξ_r` of the reference space quadrature, the co-moving points the ansatz stores its trace
at. The physical point of a node is `ξ_r + s_top (mod L)`, with the shift `s_top` at the top of the
slab.
"""
function space_quadrature_nodes(ansatz::CoMovingSplineAnsatz)
    return quadrature_nodes(quadratures(quadrature(ansatz))[2])
end

function default_solver(::SpaceTimeGalerkin{<:CoMovingSplineAnsatz})
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

"""
    newton_cut(ansatz::CoMovingSplineAnsatz, ::Type{T})

A co-moving slab's SVD is cut at `√eps(T)`, which drops the shift directions of a slab whose field
has no slope.
"""
newton_cut(::CoMovingSplineAnsatz, ::Type{T}) where {T} = sqrt(eps(T))

function check_ansatz(problem::LagrangianPDEProblem{PT}, a::CoMovingSplineAnsatz{T}) where {
        PT, T}
    T === PT || throw(ArgumentError(
        "the ansatz element type $T does not match the problem's $PT"))
    xspan(a) == xspan(problem) || throw(ArgumentError(
        "the ansatz xspan $(xspan(a)) does not match the problem's $(xspan(problem))"))
    params = parameters(problem)
    (params isa NamedTuple && (:x in keys(params))) && throw(ArgumentError(
        "CoMovingSplineAnsatz requires a translation-invariant density (parameters without key :x)"))
    problem.forcing === nothing || throw(ArgumentError(
        "CoMovingSplineAnsatz does not support forced problems (forcing !== nothing)"))
    return nothing
end

function check_coupling(::LagrangianPDEProblem, ::CoefficientRestriction, ::CoMovingSplineAnsatz)
    nothing
end

function check_coupling(::LagrangianPDEProblem, c::WeakInitialCondition,
        ::CoMovingSplineAnsatz)
    throw(ArgumentError(
        "$(nameof(typeof(c))) cannot pair with a CoMovingSplineAnsatz; " *
        "a CoMovingSplineAnsatz takes CoefficientRestriction"))
end

function check_coupling(::LagrangianPDEProblem, c::WeakInitialAndBoundaryConditions,
        ::CoMovingSplineAnsatz)
    throw(ArgumentError(
        "$(nameof(typeof(c))) cannot pair with a CoMovingSplineAnsatz; " *
        "a CoMovingSplineAnsatz takes CoefficientRestriction"))
end

function nunknowns(ansatz::CoMovingSplineAnsatz, coupling::CoefficientRestriction,
        problem::LagrangianPDEProblem)
    nf = free_rows(coupling, ansatz)
    return nf * nspace_functions(ansatz) * components(problem) + nf
end

# Wrap a coordinate into the half-open periodic domain `[a, a + L)`.
@inline function wrap_periodic(x, a, L)
    ξ = a + mod(x - a, L)
    return ξ >= a + L ? a : ξ
end

# Marker holding the physical output grid points so `top_values!` shifts them into the co-moving
# frame `ξ = wrap_periodic(x - s_top, a, L)`.
struct ShiftedOutputEvaluation{T}
    points::Vector{T}
end

evaluation_points(e::ShiftedOutputEvaluation) = e.points

"""
    CoMovingSplineSlab{ST, T, XB}

The cache block of a [`CoMovingSplineAnsatz`](@ref): holds the spline coefficients `coeffs` of size
`(Nt, Nx, D)`, collective shift coefficients `shifts` of length `Nt`, interior weak-form residuals
`residual_c` and `residual_s`, the previous slab's top coefficients `top_c` and shift history
`top_s` (`[s_top, s_prev_top]`), precomputed reference quadrature tables `tabulation`, spatial
basis `xbasis`, and scratch buffers for shift slopes, `w`, top time derivatives (`tderiv_buf`),
and active spatial basis values and slopes (`bvals`, `bslps`), plus `(qt × Nx)` sum-factorization
scratch matrices (`sf_val`, `sf_slp`). `output` holds the physical output
points, `trace` the reference basis at the space quadrature nodes, `xspan` the period, and
`top_derivatives[a, k + 1]` the `k`-th derivative of the time basis function `a` at the top of the
slab, `t̂ = 1`.
"""
struct CoMovingSplineSlab{ST, T, XB}
    coeffs::Array{ST, 3}
    shifts::Vector{ST}
    residual_c::Array{ST, 3}
    residual_s::Vector{ST}
    top_c::Matrix{ST}
    top_s::Vector{ST}
    s_prime::Vector{ST}
    w_slab::Array{ST, 3}
    tderiv_buf::Matrix{ST}
    bvals::Vector{ST}
    bslps::Vector{ST}
    sf_val::Matrix{ST}
    sf_slp::Matrix{ST}
    tabulation::SlabTabulation{T}
    xbasis::XB
    output::ShiftedOutputEvaluation{T}
    trace::PointEvaluation{T}
    xspan::NTuple{2, T}
    top_derivatives::Matrix{T}
end

function ansatz_data(a::CoMovingSplineAnsatz{T}, problem::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    nt = ntime_functions(a)
    nx = nspace_functions(a)
    D = components(problem)
    xb = space_basis(a)
    tb = time_basis(a)
    tab = SlabTabulation(quadrature(a))
    qt = nquadrature(tab.time)
    qx = nquadrature(tab.space)
    order = degree(tb)
    p_x = degree(xb)
    coeffs = zeros(ST, nt, nx, D)
    return CoMovingSplineSlab{ST, T, typeof(xb)}(
        coeffs,
        zeros(ST, nt),
        similar(coeffs),
        zeros(ST, nt),
        zeros(ST, nx, D),
        zeros(ST, 2),
        zeros(ST, qt),
        zeros(ST, qt, qx, D),
        zeros(ST, nx, D),
        zeros(ST, p_x + 1),
        zeros(ST, p_x + 1),
        zeros(ST, qt, nx),
        zeros(ST, qt, nx),
        tab,
        xb,
        ShiftedOutputEvaluation{T}(collect(xgrid(problem))),
        PointEvaluation(xb, space_quadrature_nodes(a)),
        xspan(a),
        [evaluate(tb, j, one(T), k) for j in 1:nt, k in 0:order])
end

function ansatz_data_type(a::CoMovingSplineAnsatz{T}, ::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    return CoMovingSplineSlab{ST, T, typeof(space_basis(a))}
end

function copy_ansatz_data!(c::CoMovingSplineSlab, d::CoMovingSplineSlab)
    c.top_c .= d.top_c
    c.top_s .= d.top_s
    return nothing
end

function quadrature_points(s::CoMovingSplineSlab)
    return (s.tabulation.time.node, s.tabulation.space.node)
end

output_evaluation(s::CoMovingSplineSlab) = s.output
trace_evaluation(s::CoMovingSplineSlab) = s.trace

"""
    CoMovingRestrictionData{ST, C} <: CouplingData

The [`CoefficientRestriction`](@ref) block of a [`CoMovingSplineAnsatz`](@ref): holds the fixed
bottom spline row `bottom_c`, bottom collective shift `bottom_s`, and entering momentum loads
`flux_c` and `flux_s`.
"""
struct CoMovingRestrictionData{ST, C <: SlabCoupling} <: CouplingData
    coupling::C
    bottom_c::Matrix{ST}
    bottom_s::Vector{ST}
    flux_c::Matrix{ST}
    flux_s::Vector{ST}
end

function coupling_data(coupling::CoefficientRestriction, ansatz::CoMovingSplineAnsatz,
        problem::LagrangianPDEProblem, ::Type{ST}) where {ST}
    nx = nspace_functions(ansatz)
    D = components(problem)
    return CoMovingRestrictionData{ST, typeof(coupling)}(
        coupling, zeros(ST, nx, D), zeros(ST, 1), zeros(ST, nx, D), zeros(ST, 1))
end

function coupling_data_type(coupling::CoefficientRestriction, ::CoMovingSplineAnsatz,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return CoMovingRestrictionData{ST, typeof(coupling)}
end

bottom_datum(data::CoMovingRestrictionData) = (c = data.bottom_c, s = data.bottom_s)

function copy_coupling_data!(c::CoMovingRestrictionData, data::CoMovingRestrictionData)
    c.bottom_c .= data.bottom_c
    c.bottom_s .= data.bottom_s
    c.flux_c .= data.flux_c
    c.flux_s .= data.flux_s
    return nothing
end

function slab_bottom!(c::SpaceTimeGalerkinCache{ST}, data::CoMovingRestrictionData{ST},
        problem::LagrangianPDEProblem, ansatz::CoMovingSplineAnsatz{T}, sol) where {ST, T}
    if c.steps == 0
        comoving_initial_trace!(data, c, problem, ansatz)
    else
        data.bottom_c .= c.ansatz.top_c
        data.bottom_s[1] = c.ansatz.top_s[1]
    end
    return nothing
end

# Project the initial condition onto the reference periodic space basis by L2 projection on the
# knot-aligned space quadrature, set the initial shift to zero, and compute the entering momentum
# loads for both spline coefficients and collective shift.
function comoving_initial_trace!(data::CoMovingRestrictionData{ST},
        c::SpaceTimeGalerkinCache{ST}, problem::LagrangianPDEProblem,
        ansatz::CoMovingSplineAnsatz{T}) where {ST, T}
    nx = nspace_functions(ansatz)
    D = components(problem)
    xrule = quadratures(quadrature(ansatz))[2]
    xtab = c.ansatz.tabulation.space
    xq = collect(xtab.node)
    qx = length(xq)
    sampled = problem.ics_function(xq, parameters(problem))
    u0 = Matrix{T}(undef, qx, D)
    v0 = Matrix{T}(undef, qx, D)
    w0 = Matrix{T}(undef, qx, D)
    for d in 1:D, r in 1:qx

        u0[r, d] = convert(T, sampled.u[r, d])
        v0[r, d] = convert(T, sampled.v[r, d])
        w0[r, d] = convert(T, sampled.w[r, d])
    end
    c0 = Vector{T}(undef, nx)
    for d in 1:D
        l2_projection!(c0, xrule, view(u0, :, d))
        for j in 1:nx
            data.bottom_c[j, d] = convert(ST, c0[j])
        end
    end
    data.bottom_s[1] = zero(ST)
    momentum = similar(u0, ST)
    momentum_load!(momentum, problem.density, u0, v0, w0, parameters(problem); xnodes = xq)
    boundary_form!(data.flux_c, momentum, c.ansatz.tabulation)
    # Initial shift momentum p₀ˢ = -∫ ∑_d (∂L/∂v_d) w₀,d dξ, using the projected initial slope.
    fs = zero(ST)
    for d in 1:D, r in 1:qx

        w_proj = zero(ST)
        for l in axes(xtab.index, 2)
            jl = xtab.index[r, l]
            jl == 0 && continue
            w_proj += data.bottom_c[jl, d] * xtab.slope[r, l]
        end
        fs -= convert(ST, xtab.weight[r]) * momentum[r, d] * w_proj
    end
    data.flux_s[1] = fs
    return nothing
end

function coupling_term!(b::AbstractVector{ST}, x, data::CoMovingRestrictionData{ST},
        c::SpaceTimeGalerkinCache{ST}, ansatz::CoMovingSplineAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    nx, D = size(data.flux_c)
    nf = free_rows(coupling(data), ansatz)
    for d in 1:D, j in 1:nx

        b[free_index(1, j, d, nf, nx)] += data.flux_c[j, d]
    end
    b[nf * nx * D + 1] += data.flux_s[1]
    return nothing
end

coupling_guess!(::CoMovingRestrictionData, cache, ansatz, problem, sol) = nothing

function coupling_update!(data::CoMovingRestrictionData, x, c::SpaceTimeGalerkinCache,
        ansatz::CoMovingSplineAnsatz, problem)
    nt = ntime_functions(ansatz)
    data.flux_c .= view(c.ansatz.residual_c, nt, :, :)
    data.flux_s[1] = c.ansatz.residual_s[nt]
    return nothing
end

function scatter!(s::CoMovingSplineSlab{ST}, x::AbstractVector{ST}, bottom,
        nf::Integer) where {ST}
    nt, nx, D = size(s.coeffs)
    m = nt - nf
    for d in 1:D, j in 1:nx

        m == 0 || (s.coeffs[1, j, d] = bottom.c[j, d])
        for a in (m + 1):nt
            s.coeffs[a, j, d] = x[free_index(a - m, j, d, nf, nx)]
        end
    end
    m == 0 || (s.shifts[1] = bottom.s[1])
    s_offset = nf * nx * D
    for a in (m + 1):nt
        s.shifts[a] = x[s_offset + (a - m)]
    end
    return nothing
end

function slab_field!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        s::CoMovingSplineSlab{ST}, x::AbstractVector{ST}, bottom, nf::Integer,
        h) where {ST}
    scatter!(s, x, bottom, nf)
    t = s.tabulation.time
    xtab = s.tabulation.space
    hh = convert(ST, h)
    nx = size(s.coeffs, 2)
    D = size(s.coeffs, 3)
    qt = nquadrature(t)
    qx = nquadrature(xtab)
    sf_val = s.sf_val
    sf_slp = s.sf_slp
    for q in 1:qt
        sp = zero(ST)
        for k in axes(t.index, 2)
            ik = t.index[q, k]
            ik == 0 && continue
            sp += s.shifts[ik] * t.slope[q, k]
        end
        s.s_prime[q] = sp
    end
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
                    c = s.coeffs[ik, j, d]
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
            for l in axes(xtab.index, 2)
                jl = xtab.index[r, l]
                jl == 0 && continue
                ψ = xtab.value[r, l]
                ψ′ = xtab.slope[r, l]
                for q in 1:qt
                    sv = sf_val[q, jl]
                    u[q, r, d] += sv * ψ
                    v[q, r, d] += sf_slp[q, jl] * ψ
                    w[q, r, d] += sv * ψ′
                end
            end
            for q in 1:qt
                grad = w[q, r, d]
                v[q, r, d] = v[q, r, d] / hh - (s.s_prime[q] / hh) * grad
                s.w_slab[q, r, d] = grad
            end
        end
    end
    return nothing
end

function slab_weak_form!(s::CoMovingSplineSlab{ST}, ∂u, ∂v, ∂w, h) where {ST}
    t = s.tabulation.time
    xtab = s.tabulation.space
    hh = convert(ST, h)
    fill!(s.residual_c, zero(ST))
    fill!(s.residual_s, zero(ST))
    qt = nquadrature(t)
    qx = nquadrature(xtab)
    nx = size(s.residual_c, 2)
    D = size(s.residual_c, 3)
    sf_val = s.sf_val
    sf_slp = s.sf_slp
    for d in 1:D
        # Stage 1: contract space for residual_c into (qt × nx) scratch buffers
        fill!(sf_val, zero(ST))
        fill!(sf_slp, zero(ST))
        for r in 1:qx
            wx_r = convert(ST, xtab.weight[r])
            for l in axes(xtab.index, 2)
                jl = xtab.index[r, l]
                jl == 0 && continue
                wψ = wx_r * xtab.value[r, l]
                wψ′ = wx_r * xtab.slope[r, l]
                hwψ = hh * wψ
                for q in 1:qt
                    dv_q = ∂v[q, r, d]
                    sf_val[q, jl] += hwψ * ∂u[q, r, d] +
                                     wψ′ * (hh * ∂w[q, r, d] - dv_q * s.s_prime[q])
                    sf_slp[q, jl] += wψ * dv_q
                end
            end
        end
        # Stage 2: contract time into residual_c[:, j, d]
        for j in 1:nx
            for k in axes(t.index, 2)
                for q in 1:qt
                    ik = t.index[q, k]
                    ik == 0 && continue
                    wt = t.weight[q]
                    s.residual_c[ik, j, d] += wt * (sf_val[q, j] * t.value[q, k] +
                                               sf_slp[q, j] * t.slope[q, k])
                end
            end
        end
        # Sum-factorized shift residual: reuse sf_val[:, 1] for sv_q = ∑_r wx_r ∂v w_slab
        for q in 1:qt
            sf_val[q, 1] = zero(ST)
        end
        for r in 1:qx
            wx_r = xtab.weight[r]
            for q in 1:qt
                sf_val[q, 1] += wx_r * ∂v[q, r, d] * s.w_slab[q, r, d]
            end
        end
        for k in axes(t.index, 2)
            for q in 1:qt
                ik = t.index[q, k]
                ik == 0 && continue
                s.residual_s[ik] -= t.weight[q] * sf_val[q, 1] * t.slope[q, k]
            end
        end
    end
    return nothing
end

function free_residual!(b::AbstractVector, s::CoMovingSplineSlab, nf::Integer)
    _, nx, D = size(s.residual_c)
    for d in 1:D, j in 1:nx, k in 1:nf
        b[free_index(k, j, d, nf, nx)] = s.residual_c[k, j, d]
    end
    s_offset = nf * nx * D
    for k in 1:nf
        b[s_offset + k] = s.residual_s[k]
    end
    return nothing
end

function keep_top!(s::CoMovingSplineSlab)
    nt = size(s.coeffs, 1)
    s.top_c .= view(s.coeffs, nt, :, :)
    s.top_s[2] = s.top_s[1]
    s.top_s[1] = s.shifts[nt]
    return nothing
end

function _top_shift_velocity(s::CoMovingSplineSlab{ST}, h) where {ST}
    nt = length(s.shifts)
    s_prime = zero(ST)
    for k in 1:nt
        s_prime += s.shifts[k] * s.top_derivatives[k, 2]
    end
    return s_prime / convert(ST, h)
end

# Top trace in the co-moving frame at the reference quadrature nodes `ξ_r`.
function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::CoMovingSplineSlab{ST}, e::PointEvaluation, h) where {ST}
    nt, nx, D = size(s.coeffs)
    hh = convert(ST, h)
    s_dot = _top_shift_velocity(s, hh)
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for d in 1:D
        for j in 1:nx
            tderiv = zero(ST)
            for k in 1:nt
                tderiv += s.coeffs[k, j, d] * s.top_derivatives[k, 2]
            end
            tderiv /= hh
            c_top = s.coeffs[nt, j, d]
            for i in axes(e.value, 1)
                val_j = e.value[i, j]
                slp_j = e.slope[i, j]
                u[i, d] += c_top * val_j
                w[i, d] += c_top * slp_j
                v[i, d] += tderiv * val_j - s_dot * c_top * slp_j
            end
        end
    end
    return nothing
end

# Top physical field on the output grid `xgrid(problem)` by evaluating only the active periodic
# basis functions at `ξ = wrap_periodic(x - s_top, a, L)`.
function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::CoMovingSplineSlab{ST}, e::ShiftedOutputEvaluation, h) where {ST}
    nt, nx, D = size(s.coeffs)
    hh = convert(ST, h)
    s_top = s.shifts[nt]
    s_dot = _top_shift_velocity(s, hh)
    a, b = s.xspan
    aST, LST = convert(ST, a), convert(ST, b - a)
    xb = s.xbasis
    tderiv_buf = s.tderiv_buf
    bvals = s.bvals
    bslps = s.bslps
    p_x = length(bvals) - 1
    for d in 1:D, j in 1:nx

        td = zero(ST)
        for k in 1:nt
            td += s.coeffs[k, j, d] * s.top_derivatives[k, 2]
        end
        tderiv_buf[j, d] = td / hh
    end
    for i in eachindex(e.points)
        ξ = wrap_periodic(convert(ST, e.points[i]) - s_top, aST, LST)
        if !isfinite(ξ)
            nan = convert(ST, NaN)
            for d in 1:D
                u[i, d] = nan
                v[i, d] = nan
                w[i, d] = nan
            end
            continue
        end
        j0 = evaluate_all!(bvals, xb, ξ)
        evaluate_all!(bslps, xb, ξ, 1)
        for d in 1:D
            ui = zero(ST)
            vi = zero(ST)
            wi = zero(ST)
            for k in 0:p_x
                j = basis_index(xb, j0 + k)
                val_j = bvals[k + 1]
                slp_j = bslps[k + 1]
                c_top = s.coeffs[nt, j, d]
                ui += c_top * val_j
                wi += c_top * slp_j
                vi += tderiv_buf[j, d] * val_j - s_dot * c_top * slp_j
            end
            u[i, d] = ui
            v[i, d] = vi
            w[i, d] = wi
        end
    end
    return nothing
end

function apply_guess!(c::SpaceTimeGalerkinCache{ST}, ::Continuation,
        ansatz::CoMovingSplineAnsatz, problem::LagrangianPDEProblem, sol) where {ST}
    nf = free_rows(coupling(c.coupling), ansatz)
    nx = nspace_functions(ansatz)
    D = components(problem)
    s_offset = nf * nx * D
    if c.steps == 0
        bot = c.coupling.bottom_c
        s0 = c.coupling.bottom_s[1]
        for d in 1:D, j in 1:nx, a in 1:nf
            c.x[free_index(a, j, d, nf, nx)] = bot[j, d]
        end
        for a in 1:nf
            c.x[s_offset + a] = s0
        end
    else
        top = c.ansatz.top_c
        s_top = c.ansatz.top_s[1]
        ds = c.steps == 1 ? zero(ST) : s_top - c.ansatz.top_s[2]
        for d in 1:D, j in 1:nx, a in 1:nf
            c.x[free_index(a, j, d, nf, nx)] = top[j, d]
        end
        for a in 1:nf
            c.x[s_offset + a] = s_top + ds * convert(ST, a) / convert(ST, nf)
        end
    end
    return nothing
end

function Base.show(io::IO, ansatz::CoMovingSplineAnsatz{T}) where {T}
    print(io,
        "CoMovingSplineAnsatz{$T} of degree $(ansatz.degree) on $(ansatz.ncells) cells, ",
        "$(ntime_functions(ansatz)) × $(nspace_functions(ansatz)) + 1 functions, ",
        "x ∈ $(ansatz.xspan), Periodic()")
end
