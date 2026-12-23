"""
    TangentAdjoint() <: SlabCoupling

The tangent-adjoint coupling of a [`WarpedSplineAnsatz`](@ref) on the doubled-field density of
`LinearTransport`, `L = ψ (v₁ + c w₁)`, which tracks the shift of a transported field whose slope
does not vanish; on a constant field the gauge below is zero for every shift.

That density is linear in the velocity, so the action does not depend on the shift `s` of a rigid
warp: under [`CoefficientRestriction`](@ref) a mesh inertia `ε_α > 0` that is large enough freezes
the shift, and at `ε_α = 0` it is a gauge direction that the solver chooses. This coupling keeps the
field rows of the restriction and the momentum it hands on, and replaces the warp row by the
dynamic-orthogonality gauge

```math
G = h \\sum_q \\sum_r ω_q ω_r \\, (∂_ξ û_1 \\, Ψ_1(ξ_r)) \\, ∂_{t̂} û_1 = 0,
```

with `Ψ_1 = 1` the shift and `û_1` the transported component in the co-moving frame: the field
moves with the warp, so its co-moving time derivative is orthogonal to its slope. `eps_alpha` enters
only the warp row, which the gauge replaces, so the field and the shift do not depend on it; the mesh
energy `½ ε_α ṡ²` of the trace, which [`energy_error`](@ref) adds, does.

The coupling takes a `WarpedSplineAnsatz` with a `Periodic()` warp, `nwarp = 0` and one time cell of
degree 1, on a problem whose density is a `LinearTransport.TransportDensity`; every other pairing is
refused with an `ArgumentError` when the integrator is built.
"""
struct TangentAdjoint <: SlabCoupling end

free_rows(::TangentAdjoint, ansatz::WarpedSplineAnsatz) = ntime_functions(ansatz) - 1

function check_coupling(problem::LagrangianPDEProblem, ::TangentAdjoint, a::WarpedSplineAnsatz)
    a.warp isa Periodic || throw(ArgumentError(
        "TangentAdjoint needs a Periodic() warp, got $(a.warp)"))
    a.nwarp == 0 ||
        throw(ArgumentError("TangentAdjoint needs nwarp = 0, got nwarp = $(a.nwarp)"))
    problem.density isa LinearTransport.TransportDensity || throw(ArgumentError(
        "TangentAdjoint needs the density of LinearTransport, got a " *
        "$(nameof(typeof(problem.density)))"))
    ntime_functions(a) == 2 || throw(ArgumentError(
        "TangentAdjoint needs one time cell of degree 1, got degree $(a.degree[1]) on " *
        "$(a.ncells[1]) time cells"))
    return nothing
end

function check_coupling(::LagrangianPDEProblem, ::TangentAdjoint, a::SpaceTimeAnsatz)
    throw(ArgumentError("TangentAdjoint takes a WarpedSplineAnsatz, got $(nameof(typeof(a)))"))
end

function check_coupling(::LagrangianPDEProblem, ::TangentAdjoint, a::FixedBoundaryNetwork)
    throw(ArgumentError("TangentAdjoint takes a WarpedSplineAnsatz, got $(nameof(typeof(a)))"))
end

function check_coupling(::LagrangianPDEProblem, ::TangentAdjoint, a::SpatialELMAnsatz)
    throw(ArgumentError("TangentAdjoint takes a WarpedSplineAnsatz, got $(nameof(typeof(a)))"))
end

function coupling_data(coupling::TangentAdjoint, ansatz::WarpedSplineAnsatz,
        problem::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return WarpedCouplingData{ST}(coupling, ansatz, problem)
end

function coupling_data_type(coupling::TangentAdjoint, ::WarpedSplineAnsatz,
        ::LagrangianPDEProblem, ::Type{ST}) where {ST}
    return WarpedCouplingData{ST, typeof(coupling)}
end

function coupling_term!(
        b::AbstractVector{ST}, x, data::WarpedCouplingData{ST, TangentAdjoint},
        c::SpaceTimeGalerkinCache{ST}, ansatz::WarpedSplineAnsatz,
        problem::LagrangianPDEProblem) where {ST}
    nx, D = size(data.flux_c)
    nf = free_rows(coupling(data), ansatz)
    _add_field_flux!(b, data, nf)
    s = c.ansatz
    t = s.tabulation.time
    xtab = s.tabulation.space
    hh = convert(ST, timestep(problem))
    gauge = zero(ST)
    for r in 1:nquadrature(xtab), q in 1:nquadrature(t)

        ω = t.weight[q] * xtab.weight[r]
        gauge += hh * ω * (s.uξ[q, r, 1] * s.Ψ[r, 1]) * s.uτ[q, r, 1]
    end
    # with `nwarp = 0` the warp is a shift, whose Jacobian is 1, so the slab never folds
    b[nf * nx * D + 1] = gauge
    return nothing
end
