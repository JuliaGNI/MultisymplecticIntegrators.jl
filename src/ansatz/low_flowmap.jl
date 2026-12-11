"""
    LowFlowMapAnsatz(; degree = 3, ncells = nothing, xspan = nothing, xmesh = nothing,
        vspan, nparticles, n = nothing)

A 1D1V (`t + x + v`) Low Lagrangian flow-map space-time ansatz on `SimpleSplines` for
[`LowVlasovProblem`](@ref).

The periodic electrostatic base potential `ϕ(t, x)` lives in a periodic B-spline space of degree
`degree ≥ 2` (so the electric field `E = -∂ₓϕ` is at least `C⁰` continuous across cell boundaries)
on `xmesh` (or `ncells ≥ 4` uniform cells of `xspan`). Characteristics `(X_p(t), V_p(t))` are
seeded on a deterministic tensor-midpoint phase-space quadrature grid of `nparticles = (Npx, Npv)`
markers (or a scalar `Np` for `(Np, Np)`) over `xspan × vspan`.

`n` sets the Gauss–Legendre quadrature node count per spatial cell (default `degree + 1`). It must
be at least `degree`, so that the stiffness matrix, and with it the electric field energy
`½ ∫ (∂ₓϕ)² dx`, is integrated exactly.
"""
struct LowFlowMapAnsatz{
    T <: AbstractFloat, XB, XQ <: SplineQuadrature{T}} <: SpaceTimeAnsatz
    degree::Int
    ncells::Int
    xspan::NTuple{2, T}
    vspan::NTuple{2, T}
    nparticles::Tuple{Int, Int}
    xbasis::XB
    xquadrature::XQ
end

function LowFlowMapAnsatz(; degree::Integer = 3, ncells::Union{Nothing, Integer} = nothing,
        xspan = nothing, xmesh::Union{Nothing, Mesh} = nothing,
        vspan, nparticles, n::Union{Nothing, Integer} = nothing)
    d = Int(degree)
    d ≥ 2 || throw(ArgumentError(
        "degree must be ≥ 2 for a continuous electric field E = -∂ₓϕ, got $d"))

    if xmesh === nothing
        ncells === nothing &&
            throw(ArgumentError("ncells must be given when xmesh is not provided"))
        xspan === nothing &&
            throw(ArgumentError("xspan must be given when xmesh is not provided"))
        cx = Int(ncells)
        cx ≥ 4 ||
            throw(ArgumentError("ncells must be ≥ 4 for periodic splines, got $cx"))
        Tx = _coordinate_type(xspan)
        xsp = (convert(Tx, xspan[1]), convert(Tx, xspan[2]))
        (isfinite(xsp[1]) && isfinite(xsp[2])) ||
            throw(ArgumentError("xspan must be finite, got $xsp"))
        xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
        mesh_x = UniformMesh(cx, xsp[1] .. xsp[2])
    else
        cx = Int(SimpleSplines.ncells(xmesh))
        cx ≥ 4 ||
            throw(ArgumentError("xmesh must have ≥ 4 cells for periodic splines, got $cx"))
        xa, xb = first(xmesh), last(xmesh)
        (isfinite(xa) && isfinite(xb)) ||
            throw(ArgumentError("xmesh endpoints must be finite, got ($xa, $xb)"))
        xa < xb ||
            throw(ArgumentError("xmesh must have increasing endpoints, got ($xa, $xb)"))
        if xspan === nothing
            Tx = _coordinate_type((xa, xb))
            xsp = (convert(Tx, xa), convert(Tx, xb))
        else
            Tx = _coordinate_type(xspan)
            xsp = (convert(Tx, xspan[1]), convert(Tx, xspan[2]))
            (isfinite(xsp[1]) && isfinite(xsp[2])) ||
                throw(ArgumentError("xspan must be finite, got $xsp"))
            xsp[1] < xsp[2] || throw(ArgumentError("xspan must increase, got $xsp"))
            eltype(xmesh) === Tx || throw(ArgumentError(
                "xmesh element type $(eltype(xmesh)) does not match xspan type $Tx"))
            (xa == xsp[1] && xb == xsp[2]) || throw(ArgumentError(
                "xmesh span ($xa, $xb) does not match xspan $xsp"))
        end
        if ncells !== nothing
            nc_x = Int(ncells)
            nc_x == cx || throw(ArgumentError(
                "ncells ($nc_x) does not match ncells(xmesh) ($cx)"))
        end
        mesh_x = xmesh
    end

    Tv = _coordinate_type(vspan)
    Tv === Tx || throw(ArgumentError(
        "vspan element type $Tv does not match xspan element type $Tx"))
    vsp = (convert(Tx, vspan[1]), convert(Tx, vspan[2]))
    (isfinite(vsp[1]) && isfinite(vsp[2])) ||
        throw(ArgumentError("vspan must be finite, got $vsp"))
    vsp[1] < vsp[2] || throw(ArgumentError("vspan must increase, got $vsp"))

    np = _per_axis(nparticles, :nparticles)
    (np[1] ≥ 1 && np[2] ≥ 1) ||
        throw(ArgumentError("nparticles entries must be ≥ 1, got $np"))

    q_order = n === nothing ? d + 1 : Int(n)
    q_order ≥ d || throw(ArgumentError("n must be ≥ degree = $d, got $q_order"))

    xbasis = BSplineBasis(mesh_x, d, Periodic())
    xquad = SplineQuadrature(xbasis; nq = q_order)
    return LowFlowMapAnsatz{Tx, typeof(xbasis), typeof(xquad)}(
        d, cx, xsp, vsp, np, xbasis, xquad)
end

degree(ansatz::LowFlowMapAnsatz) = ansatz.degree
ncells(ansatz::LowFlowMapAnsatz) = ansatz.ncells
xspan(ansatz::LowFlowMapAnsatz) = ansatz.xspan
vspan(ansatz::LowFlowMapAnsatz) = ansatz.vspan
space_basis(ansatz::LowFlowMapAnsatz) = ansatz.xbasis
nspace_functions(ansatz::LowFlowMapAnsatz) = nbasis(ansatz.xbasis)
