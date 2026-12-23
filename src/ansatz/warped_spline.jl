"""
    WarpedSplineAnsatz(; degree, ncells = nothing, xspan = nothing, xmesh = nothing, n = nothing,
        warp = Periodic(), nwarp = 1, eps_alpha = 1e-2)

A B-spline space-time ansatz on a reference coordinate `ξ` that a smooth coordinate warp
`x = Φ(t̂, ξ)` carries, with a mesh inertia that keeps the warp a state of its own.

On `xspan = (a, b)`, `L = b - a`, with `θ_m = k_m (ξ - a)`, the warp is

- `warp = Periodic()`: `Φ(ξ) = ξ + s + Σ_{m=1}^{nwarp} [α_{m,s} sin θ_m + α_{m,c} (1 - cos θ_m)] / k_m`,
  `k_m = 2πm / L`, with the `1 + 2 nwarp` warp coefficients `g = (s, α_{1,s}, α_{1,c}, …)`; at
  `nwarp = 0` it is the rigid shift of [`CoMovingSplineAnsatz`](@ref).
- `warp = Dirichlet()`: `Φ(ξ) = ξ + Σ_{m=1}^{nwarp} α_m sin θ_m / k_m`, `k_m = mπ / L`, with the
  `nwarp` warp coefficients `g = (α_1, …, α_nwarp)`; it fixes both ends, `Φ(a) = a` and `Φ(b) = b`.

The Jacobian of the warp is `J = ∂_ξΦ = 1 + Σ_k g_k ∂_ξΨ_k`, with `Ψ_k` the function that multiplies
`g_k` in `Φ`. The field is

```math
u_h(t̂, x) = \\sum_{k=1}^{N_t} \\sum_{j=1}^{N_x} c_{k,j} \\, \\phi_k(t̂) \\, B_j(ξ), \\qquad
x = Φ(t̂, ξ),
```

with `\\phi_k` a clamped B-spline basis of degree `degree[1]` on `ncells[1]` uniform cells of
`[0, 1]`, and `B_j` the periodic, or the homogeneous Dirichlet, B-spline basis of degree `degree[2]`
on `xmesh` or on `ncells[2]` uniform cells of `xspan`. Every warp coefficient is a function of `t̂`
in the same time basis.

The slab action is integrated on the Gauss rule of the reference basis:

```math
S = h \\sum_q \\sum_r ω_q ω_r J \\, L(û, v, w; x) + h \\sum_q ω_q \\, \\tfrac12 ε_α \\, ‖g'(t̂_q) / h‖^2,
```

with `w = ∂_ξû / J`, `v = ∂_{t̂}û / h - (∂_{t̂}Φ / h) w`, and the density read at the physical point
`x = Φ(ξ_r)` where its parameters carry a key `:x`. A slab whose `J` is not positive at a node of
the rule has a residual of `NaN`s, which the solver's trust region rejects; `J` between the nodes is
not checked. The initial warp is the identity, `g = 0`, with no warp velocity; its momentum is the
load of `∂L/∂v` against the warp's motion at the projected initial slope.

`eps_alpha = ε_α` is the mesh inertia, converted to the element type and then required finite and
`≥ 0`. At `ε_α = 0` a warp direction on which the action does not depend, as on a flat field or on
any field of a density linear in the velocity such as `LinearTransport`'s, is a gauge freedom: the
truncated SVD's minimum-norm step chooses it, and the field stays determined. The restriction needs
`ε_α > 0` for the warp to be a state of its own; on `LinearLayer` a run at `ε_α = 0` can diverge.

Under [`CoefficientRestriction`](@ref) a positive `eps_alpha` can hold the shift fixed on
`LinearTransport`, where the exact shift is `c t`. An example in `Float64` with `ψ = 0`, `c = 1`,
`h = 0.025`, 16 cells and `t ≤ 0.5`: at `1e-6` and `1e-2` the shift stays at zero, and at `1e-8`
the solver moves it, with some steps unconverged. These values need not carry over to another step,
grid, speed or final time, where steps can also end unconverged with a shift in between. The momenta
and the symplectic form of a step of `CoefficientRestriction` with `eps_alpha > 0` are those of the
regularised action `S` above, with its inertia term. Under [`TangentAdjoint`](@ref) the shift moves
with the flow of a field whose slope does not vanish, and `eps_alpha` enters the recorded mesh
energy only.

`degree`, `ncells`, `xspan`, `xmesh` and `n` are those of [`CoMovingSplineAnsatz`](@ref), whose
guards apply, and in addition the length `b - a` must be finite. `Periodic()` takes `nwarp ≥ 0` and
`ncells[2] ≥ 4`; `Dirichlet()` takes `nwarp ≥ 1` and `ncells[2] ≥ 1`. `nwarp` is an integer other
than a `Bool`.

The ansatz pairs with [`CoefficientRestriction`](@ref) and [`TangentAdjoint`](@ref), and uses the
truncated-SVD `GeometricSolvers.Newton` of its sibling, cut at `√eps(T)`. A `Periodic()` warp needs a
translation-invariant density (parameters without a key `:x`); a `Dirichlet()` warp takes a
space-dependent one. Forced problems are refused by [`check_ansatz`](@ref).

The solution on `xgrid(problem)` is the physical field, at the inverse `ξ = Φ⁻¹(x)` of the top warp.
The trace of a step (the `traces` of [`integrate`](@ref)) is `(u, v, w, J, mesh, x)`: the physical
`u`, `v` and `w` at the reference nodes `ξ_r` of [`space_quadrature_nodes`](@ref),
component-major, the top Jacobian `J_r`, the mesh energy `½ ε_α ‖ġ‖²` at the top of the slab, and
the physical points `x_r = Φ(ξ_r)`. [`energy_error`](@ref) weights node `r` by `ω_r J_r` and adds
the mesh energy, and [`noether_charge`](@ref) weights node `r` by `ω_r J_r` too.
"""
struct WarpedSplineAnsatz{
    T, BT <: TensorProductBasis{T, 2}, QB <: TensorProductQuadrature,
    W <: BoundaryCondition} <: SpaceTimeAnsatz
    degree::Tuple{Int, Int}
    ncells::Tuple{Int, Int}
    xspan::NTuple{2, T}
    warp::W
    nwarp::Int
    eps_alpha::T
    basis::BT
    quadrature::QB
end

function WarpedSplineAnsatz(; degree, ncells = nothing, xspan = nothing,
        xmesh::Union{Nothing, Mesh} = nothing, n = nothing, warp = Periodic(), nwarp = 1,
        eps_alpha = 1e-2)
    d = _per_axis(degree, :degree)
    _check_degree(d)
    (warp isa Periodic || warp isa Dirichlet) || throw(ArgumentError(
        "warp must be Periodic() or Dirichlet(), got $(warp)"))
    periodic = warp isa Periodic
    (nwarp isa Integer && !(nwarp isa Bool)) ||
        throw(ArgumentError("nwarp must be an integer other than a Bool, got $(repr(nwarp))"))
    nwarp ≥ 0 || throw(ArgumentError("nwarp must be ≥ 0, got $nwarp"))
    (periodic || nwarp ≥ 1) ||
        throw(ArgumentError("a Dirichlet() warp needs nwarp ≥ 1, got $nwarp"))
    min_cells = periodic ? 4 : 1
    if xmesh === nothing
        ncells === nothing &&
            throw(ArgumentError("ncells must be given when xmesh is not provided"))
        xspan === nothing &&
            throw(ArgumentError("xspan must be given when xmesh is not provided"))
        c = _per_axis(ncells, :ncells)
        c[1] ≥ 1 || throw(ArgumentError("ncells[1] must be ≥ 1, got $(c[1])"))
        c[2] ≥ min_cells || throw(ArgumentError(periodic ?
                            "ncells[2] must be ≥ 4 for periodic splines, got $(c[2])" :
                            "ncells[2] must be ≥ 1, got $(c[2])"))
        T = _coordinate_type(xspan)
        xsp = _warped_span(T, xspan)
        mesh_x = UniformMesh(c[2], xsp[1] .. xsp[2])
    else
        xm_cells = SimpleSplines.ncells(xmesh)
        xm_cells ≥ min_cells || throw(ArgumentError(periodic ?
                            "xmesh must have ≥ 4 cells for periodic splines, got $xm_cells" :
                            "xmesh must have ≥ 1 cell, got $xm_cells"))
        xm_a, xm_b = first(xmesh), last(xmesh)
        if xspan === nothing
            T = _coordinate_type((xm_a, xm_b))
            xsp = _warped_span(T, (xm_a, xm_b))
        else
            T = _coordinate_type(xspan)
            xsp = _warped_span(T, xspan)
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
    eps_alpha isa Real ||
        throw(ArgumentError("eps_alpha must be a real number, got $(repr(eps_alpha))"))
    ε = convert(T, eps_alpha)
    (isfinite(ε) && ε ≥ zero(T)) ||
        throw(ArgumentError("eps_alpha must be finite and ≥ 0 in $T, got $ε"))
    tbasis = BSplineBasis(UniformMesh(c[1], zero(T) .. one(T)), d[1])
    xbasis = BSplineBasis(mesh_x, d[2], warp)
    tp_basis = TensorProductBasis(tbasis, xbasis)
    order = n === nothing ? map(_default_quadrature_order, d) : _per_axis(n, :n)
    all(>=(1), order) || throw(ArgumentError("n must be ≥ 1, got $order"))
    quad = TensorProductQuadrature(tp_basis; nq = order)
    return WarpedSplineAnsatz{T, typeof(tp_basis), typeof(quad), typeof(warp)}(
        d, c, xsp, warp, Int(nwarp), ε, tp_basis, quad)
end

# The span in the element type: finite, increasing, and of a finite length `b - a`.
function _warped_span(::Type{T}, span) where {T}
    xsp = (convert(T, span[1]), convert(T, span[2]))
    (isfinite(xsp[1]) && isfinite(xsp[2])) ||
        throw(ArgumentError("xspan must be finite, got $xsp"))
    xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
    isfinite(xsp[2] - xsp[1]) ||
        throw(ArgumentError("the length xspan[2] - xspan[1] must be finite in $T, got $xsp"))
    return xsp
end

basis(ansatz::WarpedSplineAnsatz) = ansatz.basis
quadrature(ansatz::WarpedSplineAnsatz) = ansatz.quadrature
degree(ansatz::WarpedSplineAnsatz) = ansatz.degree
ncells(ansatz::WarpedSplineAnsatz) = ansatz.ncells
xspan(ansatz::WarpedSplineAnsatz) = ansatz.xspan
time_basis(ansatz::WarpedSplineAnsatz) = bases(basis(ansatz))[1]
space_basis(ansatz::WarpedSplineAnsatz) = bases(basis(ansatz))[2]
ntime_functions(ansatz::WarpedSplineAnsatz) = nbasis(time_basis(ansatz))
nspace_functions(ansatz::WarpedSplineAnsatz) = nbasis(space_basis(ansatz))

"""The number of warp coefficients of the ansatz: `1 + 2 nwarp` for `Periodic()`, `nwarp` else."""
nwarp_functions(ansatz::WarpedSplineAnsatz) = nwarp_functions(ansatz.warp, ansatz.nwarp)
nwarp_functions(::Periodic, nwarp::Integer) = 1 + 2 * nwarp
nwarp_functions(::Dirichlet, nwarp::Integer) = nwarp

"""
The nodes `ξ_r` of the reference space quadrature, the points the ansatz stores its trace at. The
physical point of a node is `Φ(ξ_r)` at the top of the slab, which the trace carries as `x`.
"""
function space_quadrature_nodes(ansatz::WarpedSplineAnsatz)
    return quadrature_nodes(quadratures(quadrature(ansatz))[2])
end

"""The weights of the reference space quadrature, which the trace's `J` multiplies."""
function space_quadrature_weights(ansatz::WarpedSplineAnsatz)
    return quadrature_weights(quadratures(quadrature(ansatz))[2])
end

"""
    warp_function(warp, k, ξ, a, L)

The warp function `Ψ_k` of coefficient `k` and its slope `∂_ξΨ_k` at `ξ`, on the span `(a, a + L)`,
as a tuple. For `Periodic()`, `k = 1` is the shift, `k = 2m` the sine term of harmonic `m` and
`k = 2m + 1` its cosine term; for `Dirichlet()`, `k = m` is the sine term of harmonic `m`.
"""
function warp_function(::Periodic, k::Integer, ξ, a, L)
    k == 1 && return (one(ξ), zero(ξ))
    m = k ÷ 2
    κ = 2 * convert(typeof(L), π) * m / L
    θ = κ * (ξ - a)
    iseven(k) && return (sin(θ) / κ, cos(θ))
    return ((one(θ) - cos(θ)) / κ, sin(θ))
end

function warp_function(::Dirichlet, k::Integer, ξ, a, L)
    κ = convert(typeof(L), π) * k / L
    θ = κ * (ξ - a)
    return (sin(θ) / κ, cos(θ))
end

"""
    warp_tables(ansatz)

The warp functions `Ψ[r, k]` and their slopes `Ψξ[r, k]` at the nodes `ξ_r` of the reference space
quadrature, one column per warp coefficient.
"""
function warp_tables(a::WarpedSplineAnsatz{T}) where {T}
    ξ = space_quadrature_nodes(a)
    na = nwarp_functions(a)
    x0, x1 = xspan(a)
    L = x1 - x0
    Ψ = zeros(T, length(ξ), na)
    Ψξ = zeros(T, length(ξ), na)
    for k in 1:na, r in eachindex(ξ)

        Ψ[r, k], Ψξ[r, k] = warp_function(a.warp, k, ξ[r], x0, L)
    end
    return Ψ, Ψξ
end

"""
    warp_map(warp, g, ξ, a, L)
    warp_map(ansatz, g, ξ)

The warp `Φ(ξ)` and its Jacobian `J(ξ) = ∂_ξΦ` at the warp coefficients `g`, as a tuple.
"""
function warp_map(warp, g::AbstractVector, ξ, a, L)
    Φ = ξ + zero(eltype(g))
    J = one(Φ)
    for k in eachindex(g)
        ψ, ψ′ = warp_function(warp, k, ξ, a, L)
        Φ += g[k] * ψ
        J += g[k] * ψ′
    end
    return Φ, J
end

function warp_map(ansatz::WarpedSplineAnsatz, g::AbstractVector, ξ)
    x0, x1 = xspan(ansatz)
    return warp_map(ansatz.warp, g, ξ, x0, x1 - x0)
end

# The iteration cap of the inversion of the warp.
const WARP_INVERSE_STEPS = 100

"""
    warp_inverse(warp, g, x, a, b)
    warp_inverse(ansatz, g, x)

The reference point `ξ` with `Φ(ξ) = x` at the warp coefficients `g`, on the span `(a, b)`: Newton
safeguarded by bisection, stopped where `|Φ(ξ) - x| ≤ 4 eps L` or after a fixed number of steps.

A `Dirichlet()` warp brackets the root in `[a, b]` and starts at `x` clamped to `[a, b]`, so a point
past an end inverts to that end. A `Periodic()` warp solves for the offset `e` of `ξ = x - s + e`
from the shift `s`, bracketed by the largest value `M` of the warp's harmonics, `|e| ≤ M`. Its
residual is `e` plus the harmonics at `ξ`, which increases with `e` where the warp does not fold;
every iterate is wrapped into `[a, b)` with `wrap_periodic`, so the first one is
`wrap_periodic(x - s)`. A warp that is not finite gives `NaN`.
"""
function warp_inverse(warp::Periodic, g::AbstractVector, x, a, b)
    L = b - a
    s = g[1]
    M = zero(s)
    for k in 2:length(g)
        κ = 2 * convert(typeof(L), π) * (k ÷ 2) / L
        M += (iseven(k) ? abs(g[k]) : 2 * abs(g[k])) / κ
    end
    (isfinite(M) && isfinite(s)) || return oftype(x + s, NaN)
    tol = 4 * eps(typeof(L)) * L
    y = x - s
    lo, hi = -M, M
    e = zero(M)
    for _ in 1:WARP_INVERSE_STEPS
        ξ = wrap_periodic(y + e, a, L)
        # the residual `Φ(y + e) - x = e + H(ξ)`, with `H` the harmonics of the warp, which is
        # periodic, so it is read at the wrapped `ξ`; it changes sign in `[-M, M]`, and it
        # increases with `e` where the warp does not fold
        δ = e
        J = one(δ)
        for k in 2:length(g)
            ψ, ψ′ = warp_function(warp, k, ξ, a, L)
            δ += g[k] * ψ
            J += g[k] * ψ′
        end
        abs(δ) ≤ tol && return ξ
        δ > 0 ? (hi = e) : (lo = e)
        e_new = e - δ / J
        e = lo < e_new < hi ? e_new : (lo + hi) / 2
    end
    return wrap_periodic(y + e, a, L)
end

function warp_inverse(warp::Dirichlet, g::AbstractVector, x, a, b)
    L = b - a
    all(isfinite, g) || return oftype(x + zero(eltype(g)), NaN)
    tol = 4 * eps(typeof(L)) * L
    lo, hi = a, b
    ξ = clamp(x + zero(eltype(g)), lo, hi)
    for _ in 1:WARP_INVERSE_STEPS
        Φ, J = warp_map(warp, g, ξ, a, L)
        δ = Φ - x
        abs(δ) ≤ tol && return ξ
        δ > 0 ? (hi = ξ) : (lo = ξ)
        ξ_new = ξ - δ / J
        ξ = lo < ξ_new < hi ? ξ_new : (lo + hi) / 2
    end
    return ξ
end

function warp_inverse(ansatz::WarpedSplineAnsatz, g::AbstractVector, x)
    x0, x1 = xspan(ansatz)
    return warp_inverse(ansatz.warp, g, x, x0, x1)
end

function default_solver(::SpaceTimeGalerkin{<:WarpedSplineAnsatz})
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

"""
    newton_cut(ansatz::WarpedSplineAnsatz, ::Type{T})

A warped slab's SVD is cut at `√eps(T)`, as its sibling's, which drops a warp direction on which the
action does not depend.
"""
newton_cut(::WarpedSplineAnsatz, ::Type{T}) where {T} = sqrt(eps(T))

function check_ansatz(problem::LagrangianPDEProblem{PT}, a::WarpedSplineAnsatz{T}) where {
        PT, T}
    T === PT || throw(ArgumentError(
        "the ansatz element type $T does not match the problem's $PT"))
    xspan(a) == xspan(problem) || throw(ArgumentError(
        "the ansatz xspan $(xspan(a)) does not match the problem's $(xspan(problem))"))
    params = parameters(problem)
    (a.warp isa Periodic && params isa NamedTuple && (:x in keys(params))) &&
        throw(ArgumentError(
            "a WarpedSplineAnsatz with a Periodic() warp requires a translation-invariant " *
            "density (parameters without key :x)"))
    problem.forcing === nothing || throw(ArgumentError(
        "WarpedSplineAnsatz does not support forced problems (forcing !== nothing)"))
    return nothing
end

function check_coupling(::LagrangianPDEProblem, ::CoefficientRestriction, ::WarpedSplineAnsatz)
    nothing
end

function check_coupling(::LagrangianPDEProblem, c::SlabCoupling, ::WarpedSplineAnsatz)
    return _refuse_warped_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::HardConstraintLifting, ::WarpedSplineAnsatz)
    return _refuse_warped_coupling(c)
end

function check_coupling(::LagrangianPDEProblem, c::FixedBoundary, ::WarpedSplineAnsatz)
    return _refuse_warped_coupling(c)
end

function _refuse_warped_coupling(c::SlabCoupling)
    throw(ArgumentError(
        "$(nameof(typeof(c))) cannot pair with a WarpedSplineAnsatz; " *
        "a WarpedSplineAnsatz takes CoefficientRestriction or TangentAdjoint"))
end

function nunknowns(ansatz::WarpedSplineAnsatz, coupling::SlabCoupling,
        problem::LagrangianPDEProblem)
    nf = free_rows(coupling, ansatz)
    return nf * nspace_functions(ansatz) * components(problem) +
           nf * nwarp_functions(ansatz)
end

# The physical output grid, which `top_values!` maps to the reference coordinate by the inverse of
# the top warp.
struct WarpedOutputEvaluation{T}
    points::Vector{T}
end

evaluation_points(e::WarpedOutputEvaluation) = e.points

"""
    WarpedSplineSlab{ST, T, XB, W}

The cache block of a [`WarpedSplineAnsatz`](@ref): the spline coefficients `coeffs` of size
`(Nt, Nx, D)` and the warp coefficients `warps` of size `(Nt, Na)`, their weak-form residuals
`residual_c` and `residual_g`, the previous slab's top rows `top_c` and `top_g` (the columns of
`top_g` are the last and the one before), and at the nodes `(t̂_q, ξ_r)` of the slab's rule the
warp's values `g` and slopes `gp` in `t̂`, the warp `phi`, its velocity `phit` in `t̂`, its
Jacobian `jac`, the co-moving derivatives `uτ` and `uξ` of the field, the density `lag` and its
slope `lx` in `x`. `Ψ` and `Ψξ` are the warp tables at the nodes of the space rule, `gdot` the
warp velocity at the top of the slab, and `trace_J`, `trace_x` and `trace_mesh` the parts of the
trace beside `(u, v, w)`. `top_derivatives[a, k + 1]` is the `k`-th derivative of the time
function `a` at `t̂ = 1`.
"""
struct WarpedSplineSlab{ST, T, XB, W}
    coeffs::Array{ST, 3}
    warps::Matrix{ST}
    residual_c::Array{ST, 3}
    residual_g::Matrix{ST}
    top_c::Matrix{ST}
    top_g::Matrix{ST}
    g::Matrix{ST}
    gp::Matrix{ST}
    gdot::Vector{ST}
    phi::Matrix{ST}
    phit::Matrix{ST}
    jac::Matrix{ST}
    lag::Matrix{ST}
    lx::Matrix{ST}
    uτ::Array{ST, 3}
    uξ::Array{ST, 3}
    trace_J::Vector{ST}
    trace_x::Vector{ST}
    trace_mesh::Vector{ST}
    tabulation::SlabTabulation{T}
    Ψ::Matrix{T}
    Ψξ::Matrix{T}
    xbasis::XB
    output::WarpedOutputEvaluation{T}
    trace::PointEvaluation{T}
    xspan::NTuple{2, T}
    warp::W
    eps::T
    top_derivatives::Matrix{T}
end

function ansatz_data(a::WarpedSplineAnsatz{T}, problem::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    nt = ntime_functions(a)
    nx = nspace_functions(a)
    na = nwarp_functions(a)
    D = components(problem)
    xb = space_basis(a)
    tb = time_basis(a)
    tab = SlabTabulation(quadrature(a))
    qt = nquadrature(tab.time)
    qx = nquadrature(tab.space)
    Ψ, Ψξ = warp_tables(a)
    coeffs = zeros(ST, nt, nx, D)
    return WarpedSplineSlab{ST, T, typeof(xb), typeof(a.warp)}(
        coeffs, zeros(ST, nt, na), similar(coeffs), zeros(ST, nt, na),
        zeros(ST, nx, D), zeros(ST, na, 2),
        zeros(ST, qt, na), zeros(ST, qt, na), zeros(ST, na),
        zeros(ST, qt, qx), zeros(ST, qt, qx), ones(ST, qt, qx), zeros(ST, qt, qx),
        zeros(ST, qt, qx), zeros(ST, qt, qx, D), zeros(ST, qt, qx, D),
        ones(ST, qx), zeros(ST, qx), zeros(ST, 1),
        tab, Ψ, Ψξ, xb,
        WarpedOutputEvaluation{T}(collect(xgrid(problem))),
        PointEvaluation(xb, space_quadrature_nodes(a)),
        xspan(a), a.warp, a.eps_alpha,
        [evaluate(tb, j, one(T), k) for j in 1:nt, k in 0:degree(tb)])
end

function ansatz_data_type(a::WarpedSplineAnsatz{T}, ::LagrangianPDEProblem,
        ::Type{ST}) where {T, ST}
    return WarpedSplineSlab{ST, T, typeof(space_basis(a)), typeof(a.warp)}
end

function copy_ansatz_data!(c::WarpedSplineSlab, d::WarpedSplineSlab)
    c.top_c .= d.top_c
    c.top_g .= d.top_g
    return nothing
end

function quadrature_points(s::WarpedSplineSlab)
    return (s.tabulation.time.node, s.tabulation.space.node)
end

output_evaluation(s::WarpedSplineSlab) = s.output
trace_evaluation(s::WarpedSplineSlab) = s.trace

"""
    WarpedCouplingData{ST, C} <: CouplingData

The block of a [`CoefficientRestriction`](@ref) or a [`TangentAdjoint`](@ref) on a
[`WarpedSplineAnsatz`](@ref): the fixed bottom rows `bottom_c` of the spline and `bottom_g` of the
warp coefficients, and the entering momentum loads `flux_c` and `flux_g`.
"""
struct WarpedCouplingData{ST, C <: SlabCoupling} <: CouplingData
    coupling::C
    bottom_c::Matrix{ST}
    bottom_g::Vector{ST}
    flux_c::Matrix{ST}
    flux_g::Vector{ST}
end

function WarpedCouplingData{ST}(coupling::SlabCoupling, ansatz::WarpedSplineAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    nx = nspace_functions(ansatz)
    na = nwarp_functions(ansatz)
    D = components(problem)
    return WarpedCouplingData{ST, typeof(coupling)}(
        coupling, zeros(ST, nx, D), zeros(ST, na), zeros(ST, nx, D), zeros(ST, na))
end

function coupling_data(coupling::CoefficientRestriction, ansatz::WarpedSplineAnsatz,
        problem::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return WarpedCouplingData{ST}(coupling, ansatz, problem)
end

function coupling_data_type(coupling::CoefficientRestriction, ::WarpedSplineAnsatz,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return WarpedCouplingData{ST, typeof(coupling)}
end

bottom_datum(data::WarpedCouplingData) = (c = data.bottom_c, g = data.bottom_g)

function copy_coupling_data!(c::WarpedCouplingData, data::WarpedCouplingData)
    c.bottom_c .= data.bottom_c
    c.bottom_g .= data.bottom_g
    c.flux_c .= data.flux_c
    c.flux_g .= data.flux_g
    return nothing
end

function slab_bottom!(c::SpaceTimeGalerkinCache{ST}, data::WarpedCouplingData{ST},
        problem::LagrangianPDEProblem, ansatz::WarpedSplineAnsatz, sol) where {ST}
    if c.steps == 0
        warped_initial_trace!(data, c, problem, ansatz)
    else
        data.bottom_c .= c.ansatz.top_c
        data.bottom_g .= view(c.ansatz.top_g, :, 1)
    end
    return nothing
end

# Project the initial condition onto the reference space basis by L2 projection on the space
# quadrature, start the warp at the identity, and compute the entering momentum loads of the spline
# and of the warp coefficients.
function warped_initial_trace!(data::WarpedCouplingData{ST},
        c::SpaceTimeGalerkinCache{ST}, problem::LagrangianPDEProblem,
        ansatz::WarpedSplineAnsatz{T}) where {ST, T}
    nx = nspace_functions(ansatz)
    na = nwarp_functions(ansatz)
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
    fill!(data.bottom_g, zero(ST))
    momentum = similar(u0, ST)
    momentum_load!(momentum, problem.density, u0, v0, w0, parameters(problem); xnodes = xq)
    boundary_form!(data.flux_c, momentum, c.ansatz.tabulation)
    # The initial warp momentum p₀ᵏ = -∫ ∑_d (∂L/∂v_d) ŵ_d Ψ_k dξ, with the projected slope ŵ.
    fill!(data.flux_g, zero(ST))
    for d in 1:D, r in 1:qx

        w_proj = zero(ST)
        for l in axes(xtab.index, 2)
            jl = xtab.index[r, l]
            jl == 0 && continue
            w_proj += data.bottom_c[jl, d] * xtab.slope[r, l]
        end
        p = convert(ST, xtab.weight[r]) * momentum[r, d] * w_proj
        for k in 1:na
            data.flux_g[k] -= p * c.ansatz.Ψ[r, k]
        end
    end
    return nothing
end

# The entering momentum loads on the free field rows of the slab.
function _add_field_flux!(b::AbstractVector, data::WarpedCouplingData, nf::Integer)
    nx, D = size(data.flux_c)
    for d in 1:D, j in 1:nx

        b[free_index(1, j, d, nf, nx)] += data.flux_c[j, d]
    end
    return nothing
end

function coupling_term!(b::AbstractVector{ST}, x,
        data::WarpedCouplingData{ST, CoefficientRestriction},
        c::SpaceTimeGalerkinCache{ST}, ansatz::WarpedSplineAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    nx, D = size(data.flux_c)
    nf = free_rows(coupling(data), ansatz)
    _add_field_flux!(b, data, nf)
    offset = nf * nx * D
    for k in eachindex(data.flux_g)
        b[offset + 1 + (k - 1) * nf] += data.flux_g[k]
    end
    return nothing
end

coupling_guess!(::WarpedCouplingData, cache, ansatz, problem, sol) = nothing

function coupling_update!(data::WarpedCouplingData, x, c::SpaceTimeGalerkinCache,
        ansatz::WarpedSplineAnsatz, problem)
    nt = ntime_functions(ansatz)
    data.flux_c .= view(c.ansatz.residual_c, nt, :, :)
    data.flux_g .= view(c.ansatz.residual_g, nt, :)
    return nothing
end

function scatter!(s::WarpedSplineSlab{ST}, x::AbstractVector{ST}, bottom,
        nf::Integer) where {ST}
    nt, nx, D = size(s.coeffs)
    na = size(s.warps, 2)
    m = nt - nf
    for d in 1:D, j in 1:nx

        m == 0 || (s.coeffs[1, j, d] = bottom.c[j, d])
        for a in (m + 1):nt
            s.coeffs[a, j, d] = x[free_index(a - m, j, d, nf, nx)]
        end
    end
    offset = nf * nx * D
    for k in 1:na
        m == 0 || (s.warps[1, k] = bottom.g[k])
        for a in (m + 1):nt
            s.warps[a, k] = x[offset + (a - m) + (k - 1) * nf]
        end
    end
    return nothing
end

"""Whether the warp of the slab folds: its Jacobian is not positive at a node of the slab's rule."""
folded(s::WarpedSplineSlab) = any(J -> !(J > zero(J)), s.jac)

function slab_field!(
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        s::WarpedSplineSlab{ST}, x::AbstractVector{ST}, bottom, nf::Integer,
        h) where {ST}
    scatter!(s, x, bottom, nf)
    t = s.tabulation.time
    xtab = s.tabulation.space
    hh = convert(ST, h)
    D = size(s.coeffs, 3)
    na = size(s.warps, 2)
    qt = nquadrature(t)
    qx = nquadrature(xtab)
    for q in 1:qt, k in 1:na

        g = zero(ST)
        gp = zero(ST)
        for l in axes(t.index, 2)
            il = t.index[q, l]
            il == 0 && continue
            g += s.warps[il, k] * t.value[q, l]
            gp += s.warps[il, k] * t.slope[q, l]
        end
        s.g[q, k] = g
        s.gp[q, k] = gp
    end
    for r in 1:qx, q in 1:qt

        Φ = convert(ST, xtab.node[r])
        Φτ = zero(ST)
        J = one(ST)
        for k in 1:na
            Φ += s.g[q, k] * s.Ψ[r, k]
            Φτ += s.gp[q, k] * s.Ψ[r, k]
            J += s.g[q, k] * s.Ψξ[r, k]
        end
        s.phi[q, r] = Φ
        s.phit[q, r] = Φτ
        s.jac[q, r] = J
        for d in 1:D
            val = zero(ST)
            ut = zero(ST)
            grad = zero(ST)
            for k in axes(t.index, 2)
                ik = t.index[q, k]
                ik == 0 && continue
                φ = t.value[q, k]
                φ′ = t.slope[q, k]
                for l in axes(xtab.index, 2)
                    jl = xtab.index[r, l]
                    jl == 0 && continue
                    c_val = s.coeffs[ik, jl, d]
                    val += c_val * φ * xtab.value[r, l]
                    ut += c_val * φ′ * xtab.value[r, l]
                    grad += c_val * φ * xtab.slope[r, l]
                end
            end
            wd = grad / J
            u[q, r, d] = val
            w[q, r, d] = wd
            v[q, r, d] = ut / hh - Φτ / hh * wd
            s.uτ[q, r, d] = ut
            s.uξ[q, r, d] = grad
        end
    end
    return nothing
end

# The parameters of the density at the physical point `x`: the key `:x` replaced by `x` itself,
# which is a `Dual` inside every Jacobian, so it is merged and never converted. The other
# floating-point parameters take the type of `x`, so that the density reads parameters of one
# type; a `Bool` or an integer parameter keeps its type.
@inline function warped_point_parameters(params::NamedTuple{K}, x) where {K}
    :x in K || return params
    return merge(map(p -> p isa AbstractFloat ? p + zero(x) : p, params), (; x = x))
end
@inline warped_point_parameters(params, x) = params

# The value of the density at node `(q, r)`: the sum of a scalar density over the `D` components,
# and a coupled density at the `D`-tuples of the node.
@inline function warped_density(density::LagrangianDensity, u, v, w, q, r, pr, D::Integer)
    value = density(u[q, r, 1], v[q, r, 1], w[q, r, 1], pr)
    for d in 2:D
        value += density(u[q, r, d], v[q, r, d], w[q, r, d], pr)
    end
    return value
end

@inline function warped_density(density, u, v, w, q, r, pr, ::Val{D}) where {D}
    return density(ntuple(d -> u[q, r, d], Val(D)), ntuple(d -> v[q, r, d], Val(D)),
        ntuple(d -> w[q, r, d], Val(D)), pr)
end

# The ForwardDiff tag of the slope `∂L/∂x`. Every ForwardDiff `Tag` is ordered before it, as every
# tag is before a `MethodOfLinesTag`, so the slope's partial carries the duals of a Jacobian
# whatever order ForwardDiff numbers its own tags in, which a precompiled package does not keep.
struct WarpedSlopeTag end

≺(::Type{<:Tag}, ::Type{WarpedSlopeTag}) = true
≺(::Type{WarpedSlopeTag}, ::Type{<:Tag}) = false

# The slope `∂L/∂x` of the density at node `(q, r)` and the physical point `x`, by a ForwardDiff
# dual number of the tag `WarpedSlopeTag`, which nests inside the duals of a Jacobian; zero for a
# density whose parameters carry no key `:x`, or whose value does not depend on `x`. `D` is the
# component count, or its `Val`.
@inline function warped_density_slope(density, u, v, w, q, r, params::NamedTuple{K}, x,
        D) where {K}
    :x in K || return zero(x)
    f = y -> warped_density(density, u, v, w, q, r, warped_point_parameters(params, y), D)
    S = WarpedSlopeTag
    lagrangian = f(Dual{S}(x, one(x)))
    return lagrangian isa Dual{S} ? dual_partials(S, lagrangian, 1) : zero(x)
end
@inline warped_density_slope(density, u, v, w, q, r, params, x, D) = zero(x)

# The density, its slope in `x` and its three partial derivatives at every node of the slab, at the
# physical point `Φ` of the node: a scalar density component by component, and a coupled density
# at the `D`-tuples of the node.
function warped_density_terms!(c::SpaceTimeGalerkinCache{ST}, s::WarpedSplineSlab{ST},
        density::LagrangianDensity, params, D::Integer) where {ST}
    for r in axes(c.u, 2), q in axes(c.u, 1)

        x = s.phi[q, r]
        pr = warped_point_parameters(params, x)
        for k in 1:D
            uk, vk, wk = c.u[q, r, k], c.v[q, r, k], c.w[q, r, k]
            c.du[q, r, k] = convert(ST, derivative_u(density, uk, vk, wk, pr))
            c.dv[q, r, k] = convert(ST, derivative_v(density, uk, vk, wk, pr))
            c.dw[q, r, k] = convert(ST, derivative_w(density, uk, vk, wk, pr))
        end
        s.lag[q, r] = convert(ST, warped_density(density, c.u, c.v, c.w, q, r, pr, D))
        s.lx[q, r] = convert(ST,
            warped_density_slope(density, c.u, c.v, c.w, q, r, params, x, D))
    end
    return nothing
end

function warped_density_terms!(c::SpaceTimeGalerkinCache{ST}, s::WarpedSplineSlab{ST},
        density, params, ::Val{D}) where {ST, D}
    for r in axes(c.u, 2), q in axes(c.u, 1)

        x = s.phi[q, r]
        pr = warped_point_parameters(params, x)
        d = point_derivatives(density, c.u, c.v, c.w, q, r, pr, Val(D))
        for k in 1:D
            c.du[q, r, k] = d.u[k]
            c.dv[q, r, k] = d.v[k]
            c.dw[q, r, k] = d.w[k]
        end
        s.lag[q, r] = convert(ST, warped_density(density, c.u, c.v, c.w, q, r, pr, Val(D)))
        s.lx[q, r] = convert(ST,
            warped_density_slope(density, c.u, c.v, c.w, q, r, params, x, Val(D)))
    end
    return nothing
end

"""
    slab_residual!(cache, x, problem, nf, sol)

The weak form of a [`WarpedSplineAnsatz`](@ref) slab: the gradient of its warped action in the
coefficients of the free rows' test functions, with the field read at the physical point `Φ` of
each node. A slab whose warp folds has a residual of `NaN`s.
"""
function slab_residual!(c::SpaceTimeGalerkinCache{ST, <:WarpedSplineSlab},
        x::AbstractVector, problem::LagrangianPDEProblem, nf::Integer, sol) where {ST}
    h = timestep(problem)
    s = c.ansatz
    slab_field!(c.u, c.v, c.w, s, x, bottom_datum(c.coupling), nf, h)
    if folded(s)
        fill!(s.residual_c, convert(ST, NaN))
        fill!(s.residual_g, convert(ST, NaN))
        return nothing
    end
    D = components(problem)
    params = parameters(problem)
    density = problem.density
    if density isa LagrangianDensity
        warped_density_terms!(c, s, density, params, D)
    elseif D == 1
        warped_density_terms!(c, s, density, params, Val(1))
    elseif D == 2
        warped_density_terms!(c, s, density, params, Val(2))
    elseif D == 3
        warped_density_terms!(c, s, density, params, Val(3))
    else
        # a function barrier: the component count of a larger coupled density is known only at
        # run time
        warped_density_terms!(c, s, density, params, Val(D))
    end
    slab_weak_form!(s, c.du, c.dv, c.dw, h)
    return nothing
end

# The node integrand of the action is `I = J L(û, v, w; Φ)`, with `w = ∂_ξû / J` and
# `v = ∂_t̂û / h - (∂_t̂Φ / h) w`, so
#   ∂I/∂û = J L_u,  ∂I/∂(∂_t̂û) = J L_v / h,  ∂I/∂(∂_ξû) = L_w - (∂_t̂Φ / h) L_v,
#   ∂I/∂Φ = J L_x,  ∂I/∂(∂_t̂Φ) = -Σ_d L_v ∂_ξû / h,  ∂I/∂J = L - Σ_d (L_w - (∂_t̂Φ / h) L_v) w,
# and the mesh inertia `½ ε ‖g′ / h‖²` adds `ε g′ φ′ / h` to the warp rows.
function slab_weak_form!(s::WarpedSplineSlab{ST}, ∂u, ∂v, ∂w, h) where {ST}
    t = s.tabulation.time
    xtab = s.tabulation.space
    hh = convert(ST, h)
    fill!(s.residual_c, zero(ST))
    fill!(s.residual_g, zero(ST))
    qt = nquadrature(t)
    qx = nquadrature(xtab)
    D = size(s.residual_c, 3)
    na = size(s.residual_g, 2)
    for r in 1:qx, q in 1:qt

        ω = t.weight[q] * xtab.weight[r]
        J = s.jac[q, r]
        Φτ = s.phit[q, r]
        IJ = s.lag[q, r]
        IΦτ = zero(ST)
        for d in 1:D
            IJ -= (∂w[q, r, d] - Φτ / hh * ∂v[q, r, d]) * s.uξ[q, r, d] / J
            IΦτ -= ∂v[q, r, d] * s.uξ[q, r, d] / hh
        end
        IΦ = J * s.lx[q, r]
        for d in 1:D
            ζu = hh * ω * J * ∂u[q, r, d]
            ζv = ω * J * ∂v[q, r, d]
            ζw = hh * ω * (∂w[q, r, d] - Φτ / hh * ∂v[q, r, d])
            for k in axes(t.index, 2)
                ik = t.index[q, k]
                ik == 0 && continue
                φ = t.value[q, k]
                φ′ = t.slope[q, k]
                for l in axes(xtab.index, 2)
                    jl = xtab.index[r, l]
                    jl == 0 && continue
                    ψ = xtab.value[r, l]
                    ψ′ = xtab.slope[r, l]
                    s.residual_c[ik, jl, d] += ζu * φ * ψ + ζv * φ′ * ψ + ζw * φ * ψ′
                end
            end
        end
        for k in axes(t.index, 2)
            ik = t.index[q, k]
            ik == 0 && continue
            φ = t.value[q, k]
            φ′ = t.slope[q, k]
            for m in 1:na
                s.residual_g[ik, m] += hh * ω *
                                       ((IΦ * φ + IΦτ * φ′) * s.Ψ[r, m] +
                                        IJ * φ * s.Ψξ[r, m])
            end
        end
    end
    ε = convert(ST, s.eps)
    for q in 1:qt, k in axes(t.index, 2)

        ik = t.index[q, k]
        ik == 0 && continue
        φ′ = t.slope[q, k]
        for m in 1:na
            s.residual_g[ik, m] += t.weight[q] * ε * s.gp[q, m] * φ′ / hh
        end
    end
    return nothing
end

function free_residual!(b::AbstractVector, s::WarpedSplineSlab, nf::Integer)
    _, nx, D = size(s.residual_c)
    na = size(s.residual_g, 2)
    for d in 1:D, j in 1:nx, k in 1:nf
        b[free_index(k, j, d, nf, nx)] = s.residual_c[k, j, d]
    end
    offset = nf * nx * D
    for m in 1:na, k in 1:nf

        b[offset + k + (m - 1) * nf] = s.residual_g[k, m]
    end
    return nothing
end

function keep_top!(s::WarpedSplineSlab)
    nt = size(s.coeffs, 1)
    s.top_c .= view(s.coeffs, nt, :, :)
    s.top_g[:, 2] .= view(s.top_g, :, 1)
    s.top_g[:, 1] .= view(s.warps, nt, :)
    return nothing
end

# The warp velocity `ġ = ∂_t̂g / h` at the top of the slab, from the one-sided derivatives of the time
# basis at `t̂ = 1`, into `s.gdot`.
function top_warp_velocity!(s::WarpedSplineSlab{ST}, hh) where {ST}
    nt, na = size(s.warps)
    for k in 1:na
        gp = zero(ST)
        for a in 1:nt
            gp += s.warps[a, k] * s.top_derivatives[a, 2]
        end
        s.gdot[k] = gp / hh
    end
    return nothing
end

# The top trace at the reference quadrature nodes `ξ_r`: the physical `u`, `v` and `w`, and beside
# them the Jacobian `J_r`, the physical point `Φ(ξ_r)` and the mesh energy `½ ε ‖ġ‖²` of the top.
function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::WarpedSplineSlab{ST}, e::PointEvaluation, h) where {ST}
    nt, nx, D = size(s.coeffs)
    na = size(s.warps, 2)
    hh = convert(ST, h)
    top_warp_velocity!(s, hh)
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for i in axes(e.value, 1)
        J = one(ST)
        X = convert(ST, e.points[i])
        Φt = zero(ST)
        for k in 1:na
            J += s.warps[nt, k] * s.Ψξ[i, k]
            X += s.warps[nt, k] * s.Ψ[i, k]
            Φt += s.gdot[k] * s.Ψ[i, k]
        end
        s.trace_J[i] = J
        s.trace_x[i] = X
        for d in 1:D
            val = zero(ST)
            ut = zero(ST)
            grad = zero(ST)
            for j in 1:nx
                tderiv = zero(ST)
                for k in 1:nt
                    tderiv += s.coeffs[k, j, d] * s.top_derivatives[k, 2]
                end
                c_top = s.coeffs[nt, j, d]
                val += c_top * e.value[i, j]
                grad += c_top * e.slope[i, j]
                ut += tderiv / hh * e.value[i, j]
            end
            u[i, d] = val
            w[i, d] = grad / J
            v[i, d] = ut - Φt * grad / J
        end
    end
    mesh = zero(ST)
    for k in 1:na
        mesh += s.gdot[k]^2
    end
    s.trace_mesh[1] = convert(ST, s.eps) / 2 * mesh
    return nothing
end

# The top physical field on the output grid `xgrid(problem)`, by evaluating the reference basis at
# the inverse `ξ = Φ⁻¹(x)` of the top warp; a warp that is not finite gives `NaN`s.
function top_values!(u::AbstractMatrix{ST}, v::AbstractMatrix{ST}, w::AbstractMatrix{ST},
        s::WarpedSplineSlab{ST}, e::WarpedOutputEvaluation, h) where {ST}
    nt, nx, D = size(s.coeffs)
    na = size(s.warps, 2)
    hh = convert(ST, h)
    top_warp_velocity!(s, hh)
    a = convert(ST, s.xspan[1])
    b = convert(ST, s.xspan[2])
    L = b - a
    g = view(s.warps, nt, :)
    xb = s.xbasis
    fill!(u, zero(ST))
    fill!(v, zero(ST))
    fill!(w, zero(ST))
    for i in eachindex(e.points)
        ξ = warp_inverse(s.warp, g, convert(ST, e.points[i]), a, b)
        if !isfinite(ξ)
            for d in 1:D
                u[i, d] = v[i, d] = w[i, d] = convert(ST, NaN)
            end
            continue
        end
        J = one(ST)
        Φt = zero(ST)
        for k in 1:na
            ψ, ψ′ = warp_function(s.warp, k, ξ, a, L)
            J += g[k] * ψ′
            Φt += s.gdot[k] * ψ
        end
        for j in 1:nx
            val_j = convert(ST, evaluate(xb, j, ξ))
            slp_j = convert(ST, evaluate(xb, j, ξ, 1))
            (iszero(val_j) && iszero(slp_j)) && continue
            for d in 1:D
                tderiv = zero(ST)
                for k in 1:nt
                    tderiv += s.coeffs[k, j, d] * s.top_derivatives[k, 2]
                end
                c_top = s.coeffs[nt, j, d]
                u[i, d] += c_top * val_j
                w[i, d] += c_top * slp_j / J
                v[i, d] += tderiv / hh * val_j - Φt * c_top * slp_j / J
            end
        end
    end
    return nothing
end

"""
    top_trace(cache::SpaceTimeGalerkinCache{ST, <:WarpedSplineSlab})

The trace `(u, v, w, J, mesh, x)` at the top of the last slab of a [`WarpedSplineAnsatz`](@ref):
the physical `u`, `v` and `w` at the reference nodes `ξ_r`, component-major, the top Jacobian
`J_r`, the mesh energy `½ ε_α ‖ġ‖²` at the top, and the physical points `x_r = Φ(ξ_r)`.
"""
function top_trace(c::SpaceTimeGalerkinCache{ST, <:WarpedSplineSlab}) where {ST}
    s = c.ansatz
    return (u = vec(c.trace_u), v = vec(c.trace_v), w = vec(c.trace_w), J = s.trace_J,
        mesh = s.trace_mesh[1], x = s.trace_x)
end

"""
    top_warp(cache::SpaceTimeGalerkinCache{ST, <:WarpedSplineSlab})

A copy of the warp coefficients `g` at the top of the last slab of a [`WarpedSplineAnsatz`](@ref).
"""
function top_warp(c::SpaceTimeGalerkinCache{ST, <:WarpedSplineSlab}) where {ST}
    c.ansatz.top_g[:, 1]
end

function apply_guess!(c::SpaceTimeGalerkinCache{ST}, ::Continuation,
        ansatz::WarpedSplineAnsatz, problem::LagrangianPDEProblem, sol) where {ST}
    nf = free_rows(coupling(c.coupling), ansatz)
    nx = nspace_functions(ansatz)
    na = nwarp_functions(ansatz)
    D = components(problem)
    offset = nf * nx * D
    if c.steps == 0
        bot = c.coupling.bottom_c
        for d in 1:D, j in 1:nx, a in 1:nf
            c.x[free_index(a, j, d, nf, nx)] = bot[j, d]
        end
        for k in 1:na, a in 1:nf

            c.x[offset + a + (k - 1) * nf] = c.coupling.bottom_g[k]
        end
    else
        top = c.ansatz.top_c
        for d in 1:D, j in 1:nx, a in 1:nf
            c.x[free_index(a, j, d, nf, nx)] = top[j, d]
        end
        for k in 1:na
            g_top = c.ansatz.top_g[k, 1]
            dg = c.steps == 1 ? zero(ST) : g_top - c.ansatz.top_g[k, 2]
            for a in 1:nf
                c.x[offset + a + (k - 1) * nf] = g_top +
                                                 dg * convert(ST, a) / convert(ST, nf)
            end
        end
    end
    return nothing
end

"""
    energy_error(problem, ansatz::WarpedSplineAnsatz, traces)

The relative deviation of the energy of a [`WarpedSplineAnsatz`](@ref) run from its value at the
first stored step, one value per stored step, the first of which is zero. The energy of a step is
`Σ_r ω_r J_r (v ∂L/∂v - L)(u_r, v_r, w_r) + ½ ε_α ‖ġ‖²` from its trace, with the density at the
physical point `x_r` of each node where its parameters carry a key `:x`. The deviation is the
absolute one where the magnitude of the first energy, the mesh energy included, is at most
`64 eps(T) S`, with the round-off scale `S = Σ_r |ω_r J_r| Σ_{f, d} |∂E/∂f_d|(r) max |f|` of the first
trace, as for the other slab methods; `S` holds no term of the mesh energy, so a mesh energy above
the bound sets a relative scale. A run that stored no trace raises an `ArgumentError`.
"""
function energy_error(problem::LagrangianPDEProblem{T}, ansatz::WarpedSplineAnsatz,
        traces) where {T}
    isempty(traces) &&
        throw(ArgumentError("the run stored no trace, so it has no energy; `integrate` returns " *
                            "an empty `traces` for a run that took no step"))
    energies = Vector{T}(undef, length(traces))
    # `Val(problem.D)` is built once for the run, behind one function barrier, as in
    # `quadrature_energy_error`
    threshold = warped_step_energies!(energies, problem.density, problem.params,
        space_quadrature_weights(ansatz), traces, Val(problem.D), 64 * eps(T))
    return _relative_deviation(energies, threshold)
end

# Fill in the energy of every trace of a run and return the round-off scale of the first one,
# scaled by `factor`: the quadrature weights `ω_r J_r`, the density at the physical points `x_r`
# where its parameters carry a key `:x`, and, in the energy alone, the mesh energy.
function warped_step_energies!(
        energies::AbstractVector, density, params, ω::AbstractVector,
        traces, ::Val{D}, factor = one(eltype(energies))) where {D}
    spatial = params isa NamedTuple && :x in keys(params)
    nodes(trace) = spatial ? trace.x : nothing
    weights = similar(ω)
    for (n, trace) in enumerate(traces)
        weights .= ω .* trace.J
        energies[n] = step_energy(density, params, weights, trace, n, Val(D),
            nodes(trace)) + trace.mesh
    end
    trace = first(traces)
    weights .= ω .* trace.J
    return energy_roundoff_scale(
        density, params, weights, trace, Val(D), nodes(trace), factor)
end

# The rotation charge of one stored trace of a warped slab, `u₁ v₂ − u₂ v₁` integrated over the
# physical coordinate: the trace holds the field at the reference nodes, so node `j` weighs
# `ω_j J_j`, as in the energy.
function trace_charge(
        ::SpaceTimeGalerkin{<:WarpedSplineAnsatz}, weights::AbstractVector, trace,
        nq::Integer)
    charge = zero(eltype(trace.u))
    for j in 1:nq
        charge += weights[j] * trace.J[j] *
                  (trace.u[j] * trace.v[nq + j] - trace.u[nq + j] * trace.v[j])
    end
    return charge
end

function Base.show(io::IO, ansatz::WarpedSplineAnsatz{T}) where {T}
    print(io,
        "WarpedSplineAnsatz{$T} of degree $(ansatz.degree) on $(ansatz.ncells) cells, ",
        "$(ntime_functions(ansatz)) × ($(nspace_functions(ansatz)) + ",
        "$(nwarp_functions(ansatz))) functions, x ∈ $(ansatz.xspan), warp $(ansatz.warp) ",
        "with nwarp = $(ansatz.nwarp), eps_alpha = $(ansatz.eps_alpha)")
end
