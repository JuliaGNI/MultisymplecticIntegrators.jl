"""
    LowFlowMapAnsatz(; degree = 3, ncells = nothing, xspan = nothing, xmesh = nothing,
        vspan, nparticles, n = nothing, seeding = :tensor, velocity_stretch = 0)

A 1D1V (`t + x + v`) Low Lagrangian flow-map space-time ansatz on `SimpleSplines` for
[`LowVlasovProblem`](@ref).

The periodic electrostatic base potential `ϕ(t, x)` lives in a periodic B-spline space of degree
`degree ≥ 2` (so the electric field `E = -∂ₓϕ` is at least `C⁰` continuous across cell boundaries)
on `xmesh` (or `ncells ≥ 4` uniform cells of `xspan`).

Characteristics `(X_p(t), V_p(t))` are initialised over `xspan × vspan` according to `seeding`:

- `:tensor` (default): deterministic tensor-midpoint phase-space quadrature grid of
  `nparticles = (Npx, Npv)` markers (or a scalar `Np` for `(Np, Np)`).
- `:halton`: reflection-paired 2D Halton low-discrepancy sequence (bases 2 and 3) preserving
  discrete spatial-velocity parity on symmetric equilibria; `nparticles` is either an even total
  count `Np ≥ 2` or a pair `(Npx, Npv)` whose product is even.

When `velocity_stretch > 0` (parameter `β`), velocities are mapped through the smooth odd
core-concentrating coordinate `v(u) = v_mid + v_half * sinh(β (2u - 1)) / sinh(β)` with its exact
Jacobian weight, concentrating markers in the thermal and resonant core without truncating the
velocity box.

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
    seeding::Symbol
    velocity_stretch::T
    xbasis::XB
    xquadrature::XQ
end

function LowFlowMapAnsatz(; degree::Integer = 3, ncells::Union{Nothing, Integer} = nothing,
        xspan = nothing, xmesh::Union{Nothing, Mesh} = nothing,
        vspan, nparticles, n::Union{Nothing, Integer} = nothing,
        seeding::Symbol = :tensor, velocity_stretch::Real = 0)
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

    (seeding === :tensor || seeding === :halton) ||
        throw(ArgumentError("seeding must be :tensor or :halton, got :$seeding"))
    np = if seeding === :tensor
        p = _per_axis(nparticles, :nparticles)
        (p[1] ≥ 1 && p[2] ≥ 1) ||
            throw(ArgumentError("nparticles entries must be ≥ 1, got $p"))
        p
    elseif nparticles isa Integer
        ntot = Int(nparticles)
        (ntot ≥ 2 && iseven(ntot)) || throw(ArgumentError(
            "nparticles must be an even integer ≥ 2 for :halton seeding, got $nparticles"))
        (ntot, 1)
    else
        p = _per_axis(nparticles, :nparticles)
        (p[1] ≥ 1 && p[2] ≥ 1 && iseven(p[1] * p[2])) || throw(ArgumentError(
            "nparticles product must be even and ≥ 2 for :halton seeding, got $p"))
        p
    end

    beta = convert(Tx, velocity_stretch)
    (isfinite(beta) && beta ≥ zero(Tx)) || throw(ArgumentError(
        "velocity_stretch must be finite and non-negative, got $velocity_stretch"))
    isfinite(sinh(beta)) || throw(ArgumentError(
        "velocity_stretch = $velocity_stretch overflows sinh(velocity_stretch) in $Tx"))

    q_order = n === nothing ? d + 1 : Int(n)
    q_order ≥ d || throw(ArgumentError("n must be ≥ degree = $d, got $q_order"))

    xbasis = BSplineBasis(mesh_x, d, Periodic())
    xquad = SplineQuadrature(xbasis; nq = q_order)
    return LowFlowMapAnsatz{Tx, typeof(xbasis), typeof(xquad)}(
        d, cx, xsp, vsp, np, seeding, beta, xbasis, xquad)
end

degree(ansatz::LowFlowMapAnsatz) = ansatz.degree
ncells(ansatz::LowFlowMapAnsatz) = ansatz.ncells
xspan(ansatz::LowFlowMapAnsatz) = ansatz.xspan
vspan(ansatz::LowFlowMapAnsatz) = ansatz.vspan
space_basis(ansatz::LowFlowMapAnsatz) = ansatz.xbasis
nspace_functions(ansatz::LowFlowMapAnsatz) = nbasis(ansatz.xbasis)
