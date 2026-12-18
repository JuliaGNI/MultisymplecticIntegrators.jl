# The types of the fixed-boundary coupling: the coupling, the datum of one slab, the fit of the
# method's own guess and the predictor it starts from, and the tolerances of the family's solve.
#
# The network block of this method holds the coupling's fit workspace, so the module includes this
# file before `ansatz/network.jl`. The methods that dispatch on the network's ansatz and block are
# in `couplings/fixed_boundary.jl`, which the module includes after it.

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
next slab's datum is filled from these two copies. `v_top` is the solved slab's velocity at its
top time, on the predictor's grid, which a later slab's predictor starts from. All three are
taken when the step's solution is written, so that no buffer a later residual or a later guess
rewrites can move them. `pred_mass` and `pred_grid` through `pred_history` are lazily
populated predictor caches reused across steps.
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
    v_top::Matrix{ST}
    pred_mass::Vector{ST}
    pred_grid::Vector{ST}
    pred_u::Matrix{ST}
    pred_v::Matrix{ST}
    pred_acc::Matrix{ST}
    pred_w::Matrix{ST}
    pred_du::Matrix{ST}
    pred_dw::Matrix{ST}
    pred_history::Array{ST, 3}
end

"""
    BubbleGreedy(; nα = 13, nβ = 13, nγ = 13, α_range = (-8.0, 8.0), β_range = (-8.0, 8.0),
                  γ_range = (-6.0, 6.0), iterations = 60)

The fit that starts a [`FixedBoundaryNetwork`](@ref) slab: the level's parameters by
Levenberg–Marquardt from the datum to the target at the top of the slab, and then the bubble by a
greedy selection of `St` atoms out of a dictionary of `tanh(α t̂ + β ŝ + γ)` units.

The dictionary is `nα × nβ × nγ` atoms on the three ranges, less the atoms at `α = β = 0`, which
no `(θ, s, ρ)` writes; both forms of the bubble therefore start from the same atoms, and the
units are read in the form's own coordinates. The selection takes, at every step, the atom whose
correlation with the target's remainder is largest in absolute value over the atoms and the
components, and its output weights are the least-squares solution on the atoms taken so far. An
atom that lies in the span of the atoms taken, to within the rounding of the orthogonalisation,
is skipped, so the selection ends below `St` atoms where the dictionary holds fewer numerically
independent atoms; the weights of the bubble's other units are zero.
"""
struct BubbleGreedy{R <: Tuple{Vararg{Real, 2}}} <: SlabFitMethod
    nα::Int
    nβ::Int
    nγ::Int
    α_range::R
    β_range::R
    γ_range::R
    iterations::Int
end

function BubbleGreedy(; nα::Integer = 13, nβ::Integer = 13, nγ::Integer = 13,
        α_range = (-8.0, 8.0), β_range = (-8.0, 8.0), γ_range = (-6.0, 6.0),
        iterations::Integer = 60)
    nα ≥ 1 && nβ ≥ 1 && nγ ≥ 1 || throw(ArgumentError(
        "the dictionary needs a positive number of atoms in each range, got ($nα, $nβ, $nγ)"))
    for (name, r) in (("α_range", α_range), ("β_range", β_range), ("γ_range", γ_range))
        length(r) == 2 && all(isfinite, r) && r[1] < r[2] || throw(ArgumentError(
            "$name must hold two increasing finite values, got $r"))
    end
    iterations ≥ 0 ||
        throw(ArgumentError("iterations must be at least 0, got $iterations"))
    # The three ranges are stored at the element type their own values promote to, so that a
    # dictionary of another precision is built from that precision's numbers and not from
    # `Float64`'s.
    E = float(promote_type(eltype(α_range), eltype(β_range), eltype(γ_range)))
    ranges = map(r -> (E(r[1]), E(r[2])), (α_range, β_range, γ_range))
    return BubbleGreedy(Int(nα), Int(nβ), Int(nγ), ranges..., Int(iterations))
end

# The method at the element type of a slab: the key of the fit's workspace, whose dictionary is
# built from exactly these converted ranges.
function BubbleGreedy{NTuple{2, T}}(method::BubbleGreedy) where {T <: Real}
    ranges = map(r -> (convert(T, r[1]), convert(T, r[2])),
        (method.α_range, method.β_range, method.γ_range))
    return BubbleGreedy{NTuple{2, T}}(
        method.nα, method.nβ, method.nγ, ranges..., method.iterations)
end

"""
    bubble_atoms(method::BubbleGreedy, ::Type{T})

The dictionary of a bubble fit, as `(α, β, γ)` rows of precision `T`: every combination of the
method's three ranges, less the atoms at `α = β = 0`, which have no `(θ, s, ρ)` coordinates and
are dropped so that both forms of the bubble start from the same units.
"""
function bubble_atoms(method::BubbleGreedy, ::Type{T}) where {T}
    # the ends are converted before the ranges are built, so that each atom is computed in `T`
    α = range(T(method.α_range[1]), T(method.α_range[2]); length = method.nα)
    β = range(T(method.β_range[1]), T(method.β_range[2]); length = method.nβ)
    γ = range(T(method.γ_range[1]), T(method.γ_range[2]); length = method.nγ)
    atoms = Matrix{T}(undef, method.nα * method.nβ * method.nγ, 3)
    k = 0
    for c in γ, b in β, a in α
        k += 1
        atoms[k, 1], atoms[k, 2], atoms[k, 3] = T(a), T(b), T(c)
    end
    keep = [i for i in axes(atoms, 1) if !(iszero(atoms[i, 1]) && iszero(atoms[i, 2]))]
    return atoms[keep, :]
end

"""
    FixedBoundaryFit{ST}

The workspace of the fit that starts a fixed-boundary slab: the dictionary its method builds,
that dictionary tabulated column-major (`N × m`) at the slab's nodes and weighted by `√(ωₜωₓ)`,
the orthonormal basis `chosen` (`N × St`) and upper-triangular factor `gram` (`St × St`) of the
incremental two-pass Modified Gram–Schmidt (MGS2) QR factorisation, the rank-1 correlation
update buffers `atom_proj` and `corr_scale`, and the output weights it leaves.

The workspace is keyed on the method converted to `ST` as well as on the sizes, so that a second
fit of the same size reads its own dictionary and not the first one's; the key compares by
value, so that a `BigFloat` slab, whose converted ranges are new objects at every fit, keeps its
workspace.
"""
mutable struct FixedBoundaryFit{ST}
    method::Union{Nothing, BubbleGreedy{NTuple{2, ST}}}
    atoms::Matrix{ST}
    table::Matrix{ST}
    target::Matrix{ST}
    chosen::Matrix{ST}
    gram::Matrix{ST}
    correlations::Matrix{ST}
    residual::Matrix{ST}
    coefficients::Matrix{ST}
    atom_proj::Vector{ST}
    corr_scale::Vector{ST}
    selected::Vector{Int}
    taken::Vector{Bool}
    weighted::Vector{ST}
end

function FixedBoundaryFit(::Type{ST}) where {ST}
    empty2 = zeros(ST, 0, 0)
    return FixedBoundaryFit{ST}(
        nothing, empty2, empty2, empty2, empty2, empty2, empty2, empty2, empty2,
        ST[], ST[], Int[], Bool[], zeros(ST, 0))
end

"""
    Predictor() <: SlabTarget

A cheap predictor of the slab, as the target of a `FitTo`: Störmer–Verlet on a uniform grid of
the span, from the bottom level's field and either the initial data's velocity or the previous
slab's top velocity, with the side data imposed at every substep. The guess fits the level to the
predictor's top and the bubble to what the predictor has beyond the interpolation of the two
levels.

The predictor integrates the unforced equation: it reads the density alone and no forcing of the
problem. Only the solved slab reads the forcing, so on a forced problem the guess is a step of
the unforced equation and the solve adds the load.

It is a target of a [`FixedBoundaryNetwork`](@ref) alone, and its acceleration reads the density's
velocity derivative as one constant `m` times the velocity — which holds for the wave equation,
for sine-Gordon and for a generated density, and fails for a density whose momentum is not of
that form, such as a doubled linear transport. Either mismatch raises `ArgumentError` when the
integrator is built.
"""
struct Predictor <: SlabTarget end

"""The number of grid points of the predictor's space stencil."""
const PREDICTOR_POINTS = 101

"""The number of Störmer–Verlet substeps of the predictor."""
const PREDICTOR_SUBSTEPS = 10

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
