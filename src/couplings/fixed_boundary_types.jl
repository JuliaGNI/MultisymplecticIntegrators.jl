# The types of the fixed-boundary coupling: the coupling, the datum of one slab, and the tolerances
# of the family's solve.
#
# The module includes this file before `ansatz/network.jl`. The methods that dispatch on the
# network's ansatz and block are in `couplings/fixed_boundary.jl`, which the module includes after
# it.

"""
    FixedBoundary() <: SlabCoupling

The coupling of the fixed-boundary network: it carries the datum of a slab — the previous
level's parameters `φ₀` and the momentum `p₀` that level received — and hands the momentum of the
solved level on to the next slab. It has no multiplier and no equation of its own: the step's
equations are the action's stationarity alone.

A `FixedBoundary` takes a [`FixedBoundaryNetwork`](@ref) and nothing else, and that ansatz takes
this coupling and nothing else; either mismatch raises `ArgumentError` when the integrator is
built.
"""
struct FixedBoundary <: SlabCoupling end

"""
    FixedBoundaryData{ST} <: CouplingData

The block of a [`FixedBoundary`](@ref) in the slab cache.

`phi` and `momentum` are the datum's pair `(φ₀, p₀)`, the previous level's parameters and the
covector on the free ones. `ga` and `gb` hold the two ends' side data, one row per time of the
slab: the slab's start time in row 1, its nodes in rows `2:(qt + 1)`, and its top time in row
`qt + 2`; `dga` and `dgb` hold the same rows' derivatives in physical time. `start` is the
slab's start time.

`phi_next` is the solved level's parameters and `p_next` the momentum the step hands on; the
next slab's datum is filled from these two copies. Both are taken when the step's solution is
written, so that no buffer a later residual or a later guess rewrites can move them.
"""
mutable struct FixedBoundaryData{ST} <: CouplingData
    coupling::FixedBoundary
    phi::Vector{ST}
    momentum::Vector{ST}
    ga::Matrix{ST}
    gb::Matrix{ST}
    dga::Matrix{ST}
    dgb::Matrix{ST}
    start::ST
    p_next::Vector{ST}
    phi_next::Vector{ST}
end

"""
    fixed_boundary_qr_cut(::Type{T})

The relative rank cut of the SVD that a Newton step of the family takes, at element type `T`:
the `SVDFactorization` of a GeometricSolvers `Newton` that names no cut of its own.

`Float64` is `1e-12`, measured on a pivoted QR: its default cut `√eps(T) = 1.49e-8` drops two
singular directions of a slab's Jacobian in which the residual stalls, so the cut is the floor
the step reaches rather than the factorization's guess. Another element type takes `10 eps(T)`,
the same floor in its own round-off: a cut below it would keep directions that the
factorization at that precision cannot resolve.
"""
fixed_boundary_qr_cut(::Type{Float64}) = 1e-12
fixed_boundary_qr_cut(::Type{T}) where {T} = 10 * eps(T)

"""
    fixed_boundary_f_reltol(::Type{T})

The relative tolerance of a fixed-boundary step's convergence rule, at element type `T`.

`Float64` is `1e-8`. On `Wave` at `h = 0.05` the dead branch's twenty steps reach a worst ratio of
`2.96e-10` under this rule, with the rank cut of the pivoted QR at `1e-12`; the tolerance is not
what limits that run, since the factorization's own cut leaves one step at `3.0e-8`.
`Float32` is `3.0f-2`, the value measured on the family's affine control at that element type,
whose worst ratio is `1.365e-2`; it is never the `Float64` value converted. The family's
default options at `Float32` do not take it: they solve at `f_abstol = 0` and `f_reltol = 0`,
so that a step converges at the round-off bound of its residual alone (see
`default_options`). Any other element type is refused rather than given
the floor of its own round-off: the rule is a measurement on the family's control and not a
formula, so a run at another type names the tolerance it is solved at as an option of its own,
and a run that names none is told the type it asked for.
"""
function fixed_boundary_f_reltol(::Type{T}) where {T}
    f_reltol = measured_f_reltol(T)
    f_reltol === nothing &&
        throw(ArgumentError("the fixed-boundary network has no measured f_reltol at $T; " *
                            "name the tolerance as an option of its own"))
    return f_reltol
end

# the measured values of `fixed_boundary_f_reltol`, and `nothing` at an element type the family
# has not measured
measured_f_reltol(::Type{Float64}) = 1e-8
measured_f_reltol(::Type{Float32}) = 3.0f-2
measured_f_reltol(::Type) = nothing

"""
    resolved_f_reltol(options, ::Type{T})

The solver options with their `f_reltol` filled in: the caller's own where it names one, and
[`fixed_boundary_f_reltol`](@ref) at the element type where it does not. Outside `Float32`,
[`default_options`](@ref) hands the tolerance on as `nothing` rather than resolving it there,
because `GeometricIntegrator` merges the default bundle into the caller's keywords before any
solver is built: only here is a caller's own `f_reltol` known, and only a caller that names none
reaches the element type's measured value. Options with no `f_reltol` key at all belong to a
method of another family and come back as they are, and so do the `Float32` defaults, whose
`f_reltol` is `0`.
"""
function resolved_f_reltol(options::NamedTuple, ::Type{T}) where {T}
    haskey(options, :f_reltol) || return options
    options.f_reltol === nothing || return options
    return merge(options, (f_reltol = fixed_boundary_f_reltol(T),))
end

"""
    resolved_min_iterations(options)

The solver options with their `min_iterations` filled in where [`default_options`](@ref) hands
it on as `nothing`, at `Float32`: one iteration under a positive `max_iterations`, and none
under a cap of zero or below, so that such a cap is solved as at every other element type. A
caller's own `min_iterations`, and options that name none, come back as they are.
"""
function resolved_min_iterations(options::NamedTuple)
    get(options, :min_iterations, 0) === nothing || return options
    return merge(options, (min_iterations = clamp(options.max_iterations, 0, 1),))
end
