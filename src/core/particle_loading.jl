# The count guards of the Vlasov constructors, and the normal quantile of the particle loadings of
# `VlasovMaxwellSplitting`, `HaltonSampler` and `QuietStartSampler`.

# A count keyword as an `Int`: an integer `≥ 1` that is not a `Bool` and fits in an `Int`.
function _positive_count(n::Integer, name::Symbol)
    n isa Bool && throw(ArgumentError("$name must be an integer, not a Bool, got $n"))
    n ≥ 1 || throw(ArgumentError("$name must be ≥ 1, got $n"))
    n ≤ typemax(Int) || throw(ArgumentError("$name must be ≤ typemax(Int), got $n"))
    return Int(n)
end

# The strata counts `(nx, nv)` of a quiet start of `factor nx nv` particles, as `Int`s: each a
# count of `_positive_count`, `nv` even, and the particle count at most `typemax(Int)`.
function _quiet_start_counts(nx::Integer, nv::Integer, factor::Int)
    nx_i = _positive_count(nx, :nx)
    nv_i = _positive_count(nv, :nv)
    iseven(nv_i) || throw(ArgumentError("nv must be even, got $nv"))
    (nv_i ≤ typemax(Int) ÷ factor && nx_i ≤ typemax(Int) ÷ (factor * nv_i)) ||
        throw(ArgumentError("$(factor == 1 ? "" : "$factor ")nx nv must be ≤ typemax(Int), " *
                            "got nx = $nx, nv = $nv"))
    return nx_i, nv_i
end

# The inverse normal CDF `Φ⁻¹(p) = -√2 erfcinv(2p)` in Float64, with `erfcinv` of
# SpecialFunctions. The loadings call it only strictly inside `(0, 1)`.
_norminv(p::Float64) = -sqrt(2.0) * erfcinv(2p)
