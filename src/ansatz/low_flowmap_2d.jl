"""
    LowFlowMap2DAnsatz(; degree = (3, 3), ncells = nothing, xspan = nothing,
        xmesh = nothing, ymesh = nothing, vspan, nparticles, n = nothing,
        seeding = :halton, velocity_stretch = 0)

A 2D2V (`t + x + y + vₓ + v_y`) Low Lagrangian flow-map space-time ansatz on `SimpleSplines` for
[`LowVlasov2DProblem`](@ref).

The doubly periodic electrostatic base potential `ϕ(t, x, y)` lives in the tensor product of two
periodic B-spline spaces of degrees `degree = (dₓ, d_y)` (`dₓ ≥ 2, d_y ≥ 2`, ensuring a continuous
electric field `E = -∇ϕ`) on `xmesh` and `ymesh` (or `ncells = (Nₓ, N_y)` uniform cells on
`xspan = ((x_a, x_b), (y_a, y_b))`).

Characteristics `(X_p, Y_p, Vx_p, Vy_p)` are initialised over `xspan × vspan` according to
`seeding`:

- `:halton` (default): reflection-paired 4D Halton low-discrepancy sequence (bases 2, 3, 5, and 7)
  preserving exact discrete 2D parity on symmetric equilibria without `N⁴` tensor blow-up;
  `nparticles` is either an even total count `Np ≥ 2` or a 4-tuple `(nx, ny, nvx, nvy)` with even
  product.
- `:tensor`: deterministic 4D tensor-midpoint phase-space grid of `nparticles = (nx, ny, nvx, nvy)`
  markers (or a scalar `k` for `(k, k, k, k)`).

When `velocity_stretch > 0` (parameter `β`), both velocity coordinates apply the smooth odd
core-concentrating coordinate `v(u) = v_mid + v_half * sinh(β (2u - 1)) / sinh(β)` with its exact
2D Jacobian weight.

`n` sets the Gauss–Legendre node count per spatial cell (scalar or `(nqx, nqy)`, default
`(dₓ + 1, d_y + 1)`). Each entry must be at least its axis's degree plus one, so that the mass and
stiffness matrices of both axes, and with them the electric field energy `½ ∫ |∇ϕ|² dx dy`, are
integrated exactly.
"""
struct LowFlowMap2DAnsatz{
    T <: AbstractFloat, XB, YB,
    XQ <: SplineQuadrature{T}, YQ <: SplineQuadrature{T}} <: SpaceTimeAnsatz
    degree::Tuple{Int, Int}
    ncells::Tuple{Int, Int}
    xspan::NTuple{2, NTuple{2, T}}
    vspan::NTuple{2, NTuple{2, T}}
    nparticles::NTuple{4, Int}
    seeding::Symbol
    velocity_stretch::T
    xbasis::XB
    ybasis::YB
    xquadrature::XQ
    yquadrature::YQ
end

function _resolve_periodic_axis_2d(
        mesh_in::Union{Nothing, Mesh}, ncells_in, span_in, axis_name::Symbol)
    if mesh_in === nothing
        ncells_in === nothing &&
            throw(ArgumentError("ncells must be given when $axis_name mesh is not provided"))
        span_in === nothing &&
            throw(ArgumentError("xspan must be given when $axis_name mesh is not provided"))
        c = Int(ncells_in)
        c ≥ 4 || throw(ArgumentError(
            "ncells for $axis_name must be ≥ 4 for periodic splines, got $c"))
        T = _coordinate_type(span_in)
        sp = (convert(T, span_in[1]), convert(T, span_in[2]))
        (isfinite(sp[1]) && isfinite(sp[2])) ||
            throw(ArgumentError("xspan for $axis_name must be finite, got $sp"))
        sp[1] < sp[2] ||
            throw(ArgumentError("xspan for $axis_name must increase, got $sp"))
        return T, c, sp, UniformMesh(c, sp[1] .. sp[2])
    end
    c = Int(SimpleSplines.ncells(mesh_in))
    c ≥ 4 || throw(ArgumentError(
        "$axis_name mesh must have ≥ 4 cells for periodic splines, got $c"))
    a, b = first(mesh_in), last(mesh_in)
    (isfinite(a) && isfinite(b)) ||
        throw(ArgumentError("$axis_name mesh endpoints must be finite, got ($a, $b)"))
    a < b ||
        throw(ArgumentError("$axis_name mesh must have increasing endpoints, got ($a, $b)"))
    if span_in === nothing
        T = _coordinate_type((a, b))
        sp = (convert(T, a), convert(T, b))
    else
        T = _coordinate_type(span_in)
        sp = (convert(T, span_in[1]), convert(T, span_in[2]))
        (isfinite(sp[1]) && isfinite(sp[2])) ||
            throw(ArgumentError("xspan for $axis_name must be finite, got $sp"))
        sp[1] < sp[2] ||
            throw(ArgumentError("xspan for $axis_name must increase, got $sp"))
        eltype(mesh_in) === T || throw(ArgumentError(
            "$axis_name mesh element type $(eltype(mesh_in)) does not match xspan type $T"))
        (a == sp[1] && b == sp[2]) || throw(ArgumentError(
            "$axis_name mesh span ($a, $b) does not match xspan $sp"))
    end
    if ncells_in !== nothing
        nc = Int(ncells_in)
        nc == c || throw(ArgumentError(
            "ncells ($nc) for $axis_name does not match mesh cell count ($c)"))
    end
    return T, c, sp, mesh_in
end

function LowFlowMap2DAnsatz(; degree = (3, 3), ncells = nothing, xspan = nothing,
        xmesh::Union{Nothing, Mesh} = nothing, ymesh::Union{Nothing, Mesh} = nothing,
        vspan, nparticles, n = nothing, seeding::Symbol = :halton,
        velocity_stretch::Real = 0)
    d = _per_axis(degree, :degree)
    (d[1] ≥ 2 && d[2] ≥ 2) || throw(ArgumentError(
        "degree entries must be ≥ 2 for a continuous electric field E = -∇ϕ, got $d"))

    nc_pair = ncells === nothing ? (nothing, nothing) : _per_axis(ncells, :ncells)
    if xspan !== nothing
        length(xspan) == 2 ||
            throw(ArgumentError("xspan must hold 2 spatial intervals, got $xspan"))
    end
    sx = xspan === nothing ? nothing : xspan[1]
    sy = xspan === nothing ? nothing : xspan[2]

    Tx, cx, xsp_x, mesh_x = _resolve_periodic_axis_2d(xmesh, nc_pair[1], sx, :x)
    Ty, cy, xsp_y, mesh_y = _resolve_periodic_axis_2d(ymesh, nc_pair[2], sy, :y)
    Ty === Tx || throw(ArgumentError(
        "y coordinate type $Ty does not match x coordinate type $Tx"))

    length(vspan) == 2 ||
        throw(ArgumentError("vspan must hold 2 velocity intervals, got $vspan"))
    Tvx = _coordinate_type(vspan[1])
    Tvy = _coordinate_type(vspan[2])
    (Tvx === Tx && Tvy === Tx) || throw(ArgumentError(
        "vspan element types ($Tvx, $Tvy) do not match xspan element type $Tx"))
    vsp_x = (convert(Tx, vspan[1][1]), convert(Tx, vspan[1][2]))
    vsp_y = (convert(Tx, vspan[2][1]), convert(Tx, vspan[2][2]))
    (isfinite(vsp_x[1]) && isfinite(vsp_x[2]) && isfinite(vsp_y[1]) &&
     isfinite(vsp_y[2])) ||
        throw(ArgumentError("vspan must be finite, got ($vsp_x, $vsp_y)"))
    (vsp_x[1] < vsp_x[2] && vsp_y[1] < vsp_y[2]) ||
        throw(ArgumentError("vspan intervals must increase, got ($vsp_x, $vsp_y)"))

    (seeding === :tensor || seeding === :halton) ||
        throw(ArgumentError("seeding must be :tensor or :halton, got :$seeding"))
    np = if seeding === :tensor
        if nparticles isa Integer
            k = Int(nparticles)
            k ≥ 1 || throw(ArgumentError("nparticles entries must be ≥ 1, got $nparticles"))
            (k, k, k, k)
        else
            length(nparticles) == 4 || throw(ArgumentError(
                "nparticles must be a scalar or 4-tuple for :tensor seeding, got $nparticles"))
            p = (Int(nparticles[1]), Int(nparticles[2]),
                Int(nparticles[3]), Int(nparticles[4]))
            all(>=(1), p) || throw(ArgumentError("nparticles entries must be ≥ 1, got $p"))
            p
        end
    elseif nparticles isa Integer
        ntot = Int(nparticles)
        (ntot ≥ 2 && iseven(ntot)) || throw(ArgumentError(
            "nparticles must be an even integer ≥ 2 for :halton seeding, got $nparticles"))
        (ntot, 1, 1, 1)
    else
        length(nparticles) == 4 || throw(ArgumentError(
            "nparticles must be an even integer or 4-tuple for :halton seeding, got $nparticles"))
        p = (Int(nparticles[1]), Int(nparticles[2]), Int(nparticles[3]), Int(nparticles[4]))
        (all(>=(1), p) && iseven(prod(p))) || throw(ArgumentError(
            "nparticles product must be even and ≥ 2 for :halton seeding, got $p"))
        p
    end

    beta = convert(Tx, velocity_stretch)
    (isfinite(beta) && beta ≥ zero(Tx)) || throw(ArgumentError(
        "velocity_stretch must be finite and non-negative, got $velocity_stretch"))
    isfinite(sinh(beta)) || throw(ArgumentError(
        "velocity_stretch = $velocity_stretch overflows sinh(velocity_stretch) in $Tx"))

    q_order = n === nothing ? (d[1] + 1, d[2] + 1) : _per_axis(n, :n)
    (q_order[1] > d[1] && q_order[2] > d[2]) ||
        throw(ArgumentError("n must be ≥ degree + 1 = $(d .+ 1) per axis, got $q_order"))

    xbasis = BSplineBasis(mesh_x, d[1], Periodic())
    ybasis = BSplineBasis(mesh_y, d[2], Periodic())
    xquad = SplineQuadrature(xbasis; nq = q_order[1])
    yquad = SplineQuadrature(ybasis; nq = q_order[2])
    return LowFlowMap2DAnsatz{
        Tx, typeof(xbasis), typeof(ybasis), typeof(xquad), typeof(yquad)}(
        d, (cx, cy), (xsp_x, xsp_y), (vsp_x, vsp_y), np, seeding, beta,
        xbasis, ybasis, xquad, yquad)
end

degree(ansatz::LowFlowMap2DAnsatz) = ansatz.degree
ncells(ansatz::LowFlowMap2DAnsatz) = ansatz.ncells
xspan(ansatz::LowFlowMap2DAnsatz) = ansatz.xspan
vspan(ansatz::LowFlowMap2DAnsatz) = ansatz.vspan
