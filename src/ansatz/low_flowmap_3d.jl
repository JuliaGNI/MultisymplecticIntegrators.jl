"""
    LowFlowMap3DAnsatz(; degree = (3, 3, 3), ncells = nothing, xspan = nothing,
        xmesh = nothing, ymesh = nothing, zmesh = nothing, vspan, nparticles, n = nothing,
        seeding = :hybrid, velocity_stretch = 0)

A 3D3V (`t + x + y + z + vₓ + v_y + v_z`) Low Lagrangian flow-map space-time ansatz on
`SimpleSplines` for [`LowVlasov3DProblem`](@ref).

The triply periodic electrostatic base potential `ϕ(t, x, y, z)` lives in the tensor product of
three periodic B-spline spaces of degrees `degree = (dₓ, d_y, d_z)` (each `≥ 2`, ensuring a
continuous electric field `E = -∇ϕ`) on `xmesh`, `ymesh`, and `zmesh` (or `ncells = (Nₓ, N_y, N_z)`
uniform cells on `xspan`). Each axis has at least 4 cells, as in 1D1V and 2D2V, and more than its
degree, as `SimpleSplines` requires of a periodic basis.

Characteristics `(X_p, Y_p, Z_p, Vx_p, Vy_p, Vz_p)` are initialised over `xspan × vspan` according
to `seeding`:

- `:hybrid` (default): quiet-start hybrid seeding pairing a deterministic 3D spatial midpoint grid
  with a reflection-paired 3D Halton low-discrepancy velocity sequence (bases 2, 3, and 5),
  eliminating initial 3D spatial shot noise while avoiding `N⁶` tensor blow-up. `nparticles` is
  either an even integer `nvel ≥ 2` (using `ncells` as the spatial grid) or a 4-tuple
  `(nx, ny, nz, nvel)` with even `nvel ≥ 2`.
- `:halton`: reflection-paired 6D Halton low-discrepancy sequence (bases 2, 3, 5, 7, 11, and 13)
  preserving exact discrete 3D parity on symmetric equilibria; `nparticles` is an even integer
  `Np ≥ 2` or a 6-tuple with even product.
- `:tensor`: deterministic 6D tensor-midpoint grid of `nparticles = (nx, ny, nz, nvx, nvy, nvz)`
  markers (or a scalar `k` for `(k, k, k, k, k, k)`).

When `velocity_stretch > 0` (parameter `β`), all three velocity coordinates apply the smooth odd
core-concentrating map `v(u) = v_mid + v_half * sinh(β (2u - 1)) / sinh(β)` with its exact 3D
Jacobian weight.

`n` sets the Gauss–Legendre node count per spatial cell (scalar or 3-tuple, default
`(dₓ + 1, d_y + 1, d_z + 1)`). Each entry must be at least its axis's degree plus one, so that the
mass and stiffness matrices of all three axes, and with them the electric field energy
`½ ∫ |∇ϕ|² dx dy dz`, are integrated exactly.
"""
struct LowFlowMap3DAnsatz{
    T <: AbstractFloat, XB, YB, ZB,
    XQ <: SplineQuadrature{T}, YQ <: SplineQuadrature{T}, ZQ <: SplineQuadrature{T}} <:
       SpaceTimeAnsatz
    degree::NTuple{3, Int}
    ncells::NTuple{3, Int}
    xspan::NTuple{3, NTuple{2, T}}
    vspan::NTuple{3, NTuple{2, T}}
    nparticles::NTuple{6, Int}
    seeding::Symbol
    velocity_stretch::T
    xbasis::XB
    ybasis::YB
    zbasis::ZB
    xquadrature::XQ
    yquadrature::YQ
    zquadrature::ZQ
end

function _per_axis_3d(val, name::Symbol)
    if val isa Integer
        k = Int(val)
        return (k, k, k)
    end
    length(val) == 3 ||
        throw(ArgumentError("$name must be an integer or 3-tuple, got $val"))
    return (Int(val[1]), Int(val[2]), Int(val[3]))
end

function LowFlowMap3DAnsatz(; degree = (3, 3, 3), ncells = nothing, xspan = nothing,
        xmesh::Union{Nothing, Mesh} = nothing, ymesh::Union{Nothing, Mesh} = nothing,
        zmesh::Union{Nothing, Mesh} = nothing, vspan, nparticles, n = nothing,
        seeding::Symbol = :hybrid, velocity_stretch::Real = 0)
    d = _per_axis_3d(degree, :degree)
    all(>=(2), d) || throw(ArgumentError(
        "degree entries must be ≥ 2 for a continuous electric field E = -∇ϕ, got $d"))

    nc_trip = ncells === nothing ? (nothing, nothing, nothing) :
              _per_axis_3d(ncells, :ncells)
    if xspan !== nothing
        length(xspan) == 3 ||
            throw(ArgumentError("xspan must hold 3 spatial intervals, got $xspan"))
    end
    sx = xspan === nothing ? nothing : xspan[1]
    sy = xspan === nothing ? nothing : xspan[2]
    sz = xspan === nothing ? nothing : xspan[3]

    Tx, cx, xsp_x, mesh_x = _resolve_periodic_axis_2d(xmesh, nc_trip[1], sx, :x)
    Ty, cy, xsp_y, mesh_y = _resolve_periodic_axis_2d(ymesh, nc_trip[2], sy, :y)
    Tz, cz, xsp_z, mesh_z = _resolve_periodic_axis_2d(zmesh, nc_trip[3], sz, :z)
    (Ty === Tx && Tz === Tx) || throw(ArgumentError(
        "spatial coordinate types ($Tx, $Ty, $Tz) must match"))

    length(vspan) == 3 ||
        throw(ArgumentError("vspan must hold 3 velocity intervals, got $vspan"))
    Tvx = _coordinate_type(vspan[1])
    Tvy = _coordinate_type(vspan[2])
    Tvz = _coordinate_type(vspan[3])
    (Tvx === Tx && Tvy === Tx && Tvz === Tx) || throw(ArgumentError(
        "vspan element types ($Tvx, $Tvy, $Tvz) do not match xspan element type $Tx"))
    vsp_x = (convert(Tx, vspan[1][1]), convert(Tx, vspan[1][2]))
    vsp_y = (convert(Tx, vspan[2][1]), convert(Tx, vspan[2][2]))
    vsp_z = (convert(Tx, vspan[3][1]), convert(Tx, vspan[3][2]))
    (isfinite(vsp_x[1]) && isfinite(vsp_x[2]) && isfinite(vsp_y[1]) &&
     isfinite(vsp_y[2]) && isfinite(vsp_z[1]) && isfinite(vsp_z[2])) ||
        throw(ArgumentError("vspan must be finite, got ($vsp_x, $vsp_y, $vsp_z)"))
    (vsp_x[1] < vsp_x[2] && vsp_y[1] < vsp_y[2] && vsp_z[1] < vsp_z[2]) ||
        throw(ArgumentError("vspan intervals must increase, got ($vsp_x, $vsp_y, $vsp_z)"))

    (seeding === :hybrid || seeding === :halton || seeding === :tensor) ||
        throw(ArgumentError("seeding must be :hybrid, :halton, or :tensor, got :$seeding"))
    np = if seeding === :hybrid
        if nparticles isa Integer
            nv = Int(nparticles)
            (nv ≥ 2 && iseven(nv)) || throw(ArgumentError(
                "nparticles must be an even integer ≥ 2 for :hybrid seeding, got $nparticles"))
            (cx, cy, cz, nv, 1, 1)
        else
            length(nparticles) == 4 || throw(ArgumentError(
                "nparticles must be an even integer or 4-tuple (nx, ny, nz, nvel) for :hybrid seeding, got $nparticles"))
            p4 = (Int(nparticles[1]), Int(nparticles[2]),
                Int(nparticles[3]), Int(nparticles[4]))
            (p4[1] ≥ 1 && p4[2] ≥ 1 && p4[3] ≥ 1 && p4[4] ≥ 2 && iseven(p4[4])) ||
                throw(ArgumentError(
                    "nparticles (nx, ny, nz, nvel) must have nx, ny, nz ≥ 1 and even nvel ≥ 2, got $p4"))
            (p4[1], p4[2], p4[3], p4[4], 1, 1)
        end
    elseif seeding === :halton
        if nparticles isa Integer
            ntot = Int(nparticles)
            (ntot ≥ 2 && iseven(ntot)) || throw(ArgumentError(
                "nparticles must be an even integer ≥ 2 for :halton seeding, got $nparticles"))
            (ntot, 1, 1, 1, 1, 1)
        else
            length(nparticles) == 6 || throw(ArgumentError(
                "nparticles must be an even integer or 6-tuple for :halton seeding, got $nparticles"))
            p6 = (Int(nparticles[1]), Int(nparticles[2]), Int(nparticles[3]),
                Int(nparticles[4]), Int(nparticles[5]), Int(nparticles[6]))
            (all(>=(1), p6) && iseven(prod(p6))) || throw(ArgumentError(
                "nparticles product must be even and ≥ 2 for :halton seeding, got $p6"))
            p6
        end
    else
        if nparticles isa Integer
            k = Int(nparticles)
            k ≥ 1 || throw(ArgumentError("nparticles entries must be ≥ 1, got $nparticles"))
            (k, k, k, k, k, k)
        else
            length(nparticles) == 6 || throw(ArgumentError(
                "nparticles must be a scalar or 6-tuple for :tensor seeding, got $nparticles"))
            p6 = (Int(nparticles[1]), Int(nparticles[2]), Int(nparticles[3]),
                Int(nparticles[4]), Int(nparticles[5]), Int(nparticles[6]))
            all(>=(1), p6) ||
                throw(ArgumentError("nparticles entries must be ≥ 1, got $p6"))
            p6
        end
    end
    # The seeding sizes its marker arrays by `prod(np)`, which wraps silently on overflow.
    ntot = 1
    for k in np
        ntot ≤ typemax(Int) ÷ k ||
            throw(ArgumentError("nparticles product overflows Int, got $np"))
        ntot *= k
    end

    beta = convert(Tx, velocity_stretch)
    (isfinite(beta) && beta ≥ zero(Tx)) || throw(ArgumentError(
        "velocity_stretch must be finite and non-negative, got $velocity_stretch"))
    isfinite(sinh(beta)) || throw(ArgumentError(
        "velocity_stretch = $velocity_stretch overflows sinh(velocity_stretch) in $Tx"))

    q_order = n === nothing ? (d[1] + 1, d[2] + 1, d[3] + 1) : _per_axis_3d(n, :n)
    all(q_order .> d) ||
        throw(ArgumentError("n must be ≥ degree + 1 = $(d .+ 1) per axis, got $q_order"))

    xbasis = BSplineBasis(mesh_x, d[1], Periodic())
    ybasis = BSplineBasis(mesh_y, d[2], Periodic())
    zbasis = BSplineBasis(mesh_z, d[3], Periodic())
    xquad = SplineQuadrature(xbasis; nq = q_order[1])
    yquad = SplineQuadrature(ybasis; nq = q_order[2])
    zquad = SplineQuadrature(zbasis; nq = q_order[3])
    return LowFlowMap3DAnsatz{
        Tx, typeof(xbasis), typeof(ybasis), typeof(zbasis),
        typeof(xquad), typeof(yquad), typeof(zquad)}(
        d, (cx, cy, cz), (xsp_x, xsp_y, xsp_z), (vsp_x, vsp_y, vsp_z),
        np, seeding, beta, xbasis, ybasis, zbasis, xquad, yquad, zquad)
end

degree(ansatz::LowFlowMap3DAnsatz) = ansatz.degree
ncells(ansatz::LowFlowMap3DAnsatz) = ansatz.ncells
xspan(ansatz::LowFlowMap3DAnsatz) = ansatz.xspan
vspan(ansatz::LowFlowMap3DAnsatz) = ansatz.vspan
