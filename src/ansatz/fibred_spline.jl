"""
    resonant_velocity_mesh(ncells::Integer, vmax::Real; v_res = 2.83)

Build a `SimpleSplines.GeneralMesh` on `[0, vmax]` with `ncells` cells whose breakpoints cluster
around the thermal core (`v ≈ 0`) and a resonant phase velocity `v_res` (such as `ω_r / k ≈ 2.83`
for Landau damping at `k = 0.5`).

The breakpoints equidistribute the monitor density
`ρ(v) = 0.25 + 1.5 exp(-0.35 v²) + 1.8 exp(-1.5 (v - v_res)²)`, integrated by the trapezoidal rule
on 2000 uniform points. Its floor `0.25` keeps every cell finite away from the two peaks.

The returned mesh carries the floating-point element type `T = typeof(float(vmax))`.
"""
function resonant_velocity_mesh(ncells::Integer, vmax::Real; v_res::Real = 2.83)
    mv = Int(ncells)
    mv ≥ 1 || throw(ArgumentError("ncells must be ≥ 1, got $ncells"))
    T = typeof(float(vmax))
    T <: AbstractFloat || throw(ArgumentError("vmax must convert to a float, got $vmax"))
    T === Float16 && throw(ArgumentError("Float16 velocity meshes are not supported"))
    vm = convert(T, vmax)
    (isfinite(vm) && vm > zero(T)) ||
        throw(ArgumentError("vmax must be finite and positive, got $vmax"))
    vr = convert(T, v_res)
    (isfinite(vr) && vr ≥ zero(T)) ||
        throw(ArgumentError("v_res must be finite and non-negative, got $v_res"))
    n_fine = 2000
    vf = range(zero(T), vm; length = n_fine)
    mon = Vector{T}(undef, n_fine)
    @inbounds for i in 1:n_fine
        v = vf[i]
        mon[i] = T(0.25) + T(1.5) * exp(-T(0.35) * v^2) +
                 T(1.8) * exp(-T(1.5) * (v - vr)^2)
    end
    cdf = zeros(T, n_fine)
    @inbounds for i in 2:n_fine
        cdf[i] = cdf[i - 1] + T(0.5) * (mon[i - 1] + mon[i]) * (vf[i] - vf[i - 1])
    end
    cdf ./= cdf[end]
    breaks = Vector{T}(undef, mv + 1)
    breaks[1] = zero(T)
    breaks[end] = vm
    @inbounds for j in 2:mv
        tgt = convert(T, j - 1) / convert(T, mv)
        idx = clamp(searchsortedlast(cdf, tgt), 1, n_fine - 1)
        frac = (tgt - cdf[idx]) / (cdf[idx + 1] - cdf[idx])
        breaks[j] = vf[idx] + frac * (vf[idx + 1] - vf[idx])
    end
    return GeneralMesh(breaks)
end

"""
    FibredSpaceTimeAnsatz(; degree = (3, 3), ncells = nothing, xspan = nothing, vspan = nothing,
        xmesh = nothing, vmesh = nothing, n = nothing, velocity_rank = nothing)

A 2+1D (`t + x + v`) fibred B-spline ansatz on `SimpleSplines` for [`FibredLagrangianProblem`](@ref).

The base potential `ϕ(t, x)` lives in a periodic B-spline space of degree `degree[1]` on `xmesh`
(or `ncells[1]` uniform cells of `xspan`). The fibre potential `π(t, x, v)` lives in the tensor
product of that periodic spatial space with a clamped free-boundary B-spline space of degree
`degree[2]` on `vmesh` (or `ncells[2]` uniform cells of `vspan = (0, Vmax)`), optionally reduced by
variational Galerkin projection onto an `r`-dimensional orthonormal even-polynomial
`v²`-Krylov velocity subspace when `velocity_rank = r` is set. `velocity_rank = nothing` and
`velocity_rank` equal to the number of velocity B-splines both keep the full velocity space.

A tuple `ncells` gives `(cells in x, cells in v)`, and a scalar `ncells` applies to both axes. With
one mesh given, `ncells` sets the cell count of the other axis, and a tuple entry for the meshed
axis must match the mesh. With both meshes given, `ncells` must match both.

`n` sets the Gauss–Legendre node count per cell as a scalar or `(nx_quad, nv_quad)` tuple (default
`(degree[1] + 1, degree[2] + 3)` so weighted velocity integrals `w(v)` and `v² w(v)` are resolved
accurately). Both degrees must be at least 1, `ncells[1] ≥ 4` (for periodic splines), and
`ncells[2] ≥ 1`.
"""
struct FibredSpaceTimeAnsatz{
    T <: AbstractFloat, XB, VB,
    XQ <: SplineQuadrature{T}, VQ <: SplineQuadrature{T}} <: SpaceTimeAnsatz
    degree::Tuple{Int, Int}
    ncells::Tuple{Int, Int}
    xspan::NTuple{2, T}
    vspan::NTuple{2, T}
    xbasis::XB
    vbasis::VB
    xquadrature::XQ
    vquadrature::VQ
    velocity_rank::Int
end

function FibredSpaceTimeAnsatz(; degree = (3, 3), ncells = nothing, xspan = nothing,
        vspan = nothing, xmesh::Union{Nothing, Mesh} = nothing,
        vmesh::Union{Nothing, Mesh} = nothing, n = nothing,
        velocity_rank::Union{Nothing, Integer} = nothing)
    d = _per_axis(degree, :degree)
    d[1] ≥ 1 || throw(ArgumentError("degree[1] must be ≥ 1 in space, got $(d[1])"))
    d[2] ≥ 1 || throw(ArgumentError("degree[2] must be ≥ 1 in velocity, got $(d[2])"))

    # Resolve spatial periodic mesh and coordinate type
    if xmesh === nothing
        ncells === nothing &&
            throw(ArgumentError("ncells must be given when xmesh is not provided"))
        xspan === nothing &&
            throw(ArgumentError("xspan must be given when xmesh is not provided"))
        cx = ncells isa Integer ? Int(ncells) : _per_axis(ncells, :ncells)[1]
        cx ≥ 4 ||
            throw(ArgumentError("ncells[1] must be ≥ 4 for periodic splines, got $cx"))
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
        if ncells !== nothing && (!(ncells isa Integer) || vmesh !== nothing)
            nc_x = ncells isa Integer ? Int(ncells) : _per_axis(ncells, :ncells)[1]
            nc_x == cx || throw(ArgumentError(
                "ncells[1] ($nc_x) does not match ncells(xmesh) ($cx)"))
        end
        mesh_x = xmesh
    end

    # Resolve velocity fibre mesh and check element type consistency
    if vmesh === nothing
        ncells === nothing &&
            throw(ArgumentError("ncells must be given when vmesh is not provided"))
        vspan === nothing &&
            throw(ArgumentError("vspan must be given when vmesh is not provided"))
        cv = ncells isa Integer ? Int(ncells) : _per_axis(ncells, :ncells)[2]
        cv ≥ 1 || throw(ArgumentError("ncells[2] must be ≥ 1 in velocity, got $cv"))
        Tv = _coordinate_type(vspan)
        Tv === Tx || throw(ArgumentError(
            "vspan element type $Tv does not match xspan element type $Tx"))
        vsp = (convert(Tx, vspan[1]), convert(Tx, vspan[2]))
        (isfinite(vsp[1]) && isfinite(vsp[2])) ||
            throw(ArgumentError("vspan must be finite, got $vsp"))
        vsp[1] < vsp[2] || throw(ArgumentError("vspan must increase, got $vsp"))
        iszero(vsp[1]) || throw(ArgumentError(
            "vspan must start at 0 for even-parity velocity fibres, got $vsp"))
        mesh_v = UniformMesh(cv, vsp[1] .. vsp[2])
    else
        cv = Int(SimpleSplines.ncells(vmesh))
        cv ≥ 1 || throw(ArgumentError("vmesh must have ≥ 1 cell, got $cv"))
        va, vb = first(vmesh), last(vmesh)
        (isfinite(va) && isfinite(vb)) ||
            throw(ArgumentError("vmesh endpoints must be finite, got ($va, $vb)"))
        va < vb ||
            throw(ArgumentError("vmesh must have increasing endpoints, got ($va, $vb)"))
        iszero(va) || throw(ArgumentError(
            "vmesh must start at 0 for even-parity velocity fibres, got ($va, $vb)"))
        eltype(vmesh) === Tx || throw(ArgumentError(
            "vmesh element type $(eltype(vmesh)) does not match space type $Tx"))
        if vspan === nothing
            vsp = (convert(Tx, va), convert(Tx, vb))
        else
            Tv = _coordinate_type(vspan)
            Tv === Tx || throw(ArgumentError(
                "vspan element type $Tv does not match space type $Tx"))
            vsp = (convert(Tx, vspan[1]), convert(Tx, vspan[2]))
            (va == vsp[1] && vb == vsp[2]) || throw(ArgumentError(
                "vmesh span ($va, $vb) does not match vspan $vsp"))
        end
        if ncells !== nothing && (!(ncells isa Integer) || xmesh !== nothing)
            nc_v = ncells isa Integer ? Int(ncells) : _per_axis(ncells, :ncells)[2]
            nc_v == cv || throw(ArgumentError(
                "ncells[2] ($nc_v) does not match ncells(vmesh) ($cv)"))
        end
        mesh_v = vmesh
    end

    xbasis = BSplineBasis(mesh_x, d[1], Periodic())
    vbasis = BSplineBasis(mesh_v, d[2], Free())
    nv_full = nbasis(vbasis)
    vr = if velocity_rank === nothing
        nv_full
    else
        r = Int(velocity_rank)
        (1 ≤ r ≤ nv_full) || throw(ArgumentError(
            "velocity_rank must be in 1:$nv_full, got $r"))
        r
    end
    q_order = n === nothing ? (d[1] + 1, d[2] + 3) : _per_axis(n, :n)
    all(>=(1), q_order) || throw(ArgumentError("n must be ≥ 1, got $q_order"))
    xquad = SplineQuadrature(xbasis; nq = q_order[1])
    vquad = SplineQuadrature(vbasis; nq = q_order[2])
    return FibredSpaceTimeAnsatz{
        Tx, typeof(xbasis), typeof(vbasis), typeof(xquad), typeof(vquad)}(
        d, (cx, cv), xsp, vsp, xbasis, vbasis, xquad, vquad, vr)
end

degree(ansatz::FibredSpaceTimeAnsatz) = ansatz.degree
ncells(ansatz::FibredSpaceTimeAnsatz) = ansatz.ncells
xspan(ansatz::FibredSpaceTimeAnsatz) = ansatz.xspan
vspan(ansatz::FibredSpaceTimeAnsatz) = ansatz.vspan
space_basis(ansatz::FibredSpaceTimeAnsatz) = ansatz.xbasis
velocity_basis(ansatz::FibredSpaceTimeAnsatz) = ansatz.vbasis
nspace_functions(ansatz::FibredSpaceTimeAnsatz) = nbasis(ansatz.xbasis)
nvelocity_functions(ansatz::FibredSpaceTimeAnsatz) = nbasis(ansatz.vbasis)
