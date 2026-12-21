# The types of the fixed-boundary coupling: the coupling and the datum of one slab.
#
# The module includes this file before `ansatz/network.jl`. The methods that dispatch on the
# network's ansatz and block are in `couplings/fixed_boundary.jl`, which the module includes after
# it.

"""
    FixedBoundary() <: SlabCoupling

The coupling of the fixed-boundary network: it carries the datum of a slab — the previous
level's coefficients `q₀` and the momentum `p₀` that level received — adds the anchor of the
network's hidden parameters, and hands the momentum of the solved level on to the next slab. It
has no multiplier and no equation of its own: the step's equations are the action's stationarity
alone. Under `Dirichlet()` it lifts the field by the problem's side data.

A `FixedBoundary` takes a [`FixedBoundaryNetwork`](@ref) and nothing else, and that ansatz takes
this coupling and nothing else; either mismatch raises `ArgumentError` when the integrator is
built.
"""
struct FixedBoundary <: SlabCoupling end

"""
    FixedBoundaryData{ST} <: CouplingData

The block of a [`FixedBoundary`](@ref) in the slab cache.

`q0` and `momentum` are the datum's pair `(q₀, p₀)`, the previous level's coefficients and their
momentum. `ga` and `gb` hold the two ends' side data, one row per time of the slab: the slab's
start time in row 1, its time nodes in rows `2:(nt + 1)`, and its top time in row `nt + 2`; `dga`
and `dgb` hold the same rows' derivatives in physical time. They are zero under `Periodic()`.
`start` is the slab's start time, `mu` the run's anchor `mu_anchor · max(1, m₀)`, and `ckin` the
per-component kinetic coefficients `∂L/∂v_d` of the density at `v = e_d`, which the guess divides
each component's momentum by.

`q_next` is the solved level's coefficients and `p_next` the momentum the step hands on; the next
slab's datum is filled from these two copies. Both are taken when the step's solution is written,
so that no buffer a later residual or a later guess rewrites can move them.
"""
mutable struct FixedBoundaryData{ST} <: CouplingData
    coupling::FixedBoundary
    q0::Vector{ST}
    momentum::Vector{ST}
    ga::Matrix{ST}
    gb::Matrix{ST}
    dga::Matrix{ST}
    dgb::Matrix{ST}
    start::ST
    mu::ST
    ckin::Vector{ST}
    p_next::Vector{ST}
    q_next::Vector{ST}
end
