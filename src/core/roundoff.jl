"""
    RunningError{T}

A number of precision `T` that carries, beside its `value`, a first-order bound on the round-off
that the computation of the value has accumulated: the computed value lies within `u · bound` of
the value in exact arithmetic, with `u = eps(T) / 2` the unit round-off (the running error analysis
of Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM 2002,
doi:10.1137/1.9780898718027).

Each operation adds the bounds of its operands, weighted by the partial derivatives of the
operation, and the modulus of its own rounded result:

| operation | `bound` of the result `z` |
|:--|:--|
| `x ± y` | `bound(x) + bound(y) + abs(z)` |
| `x * y` | `abs(value(x)) bound(y) + abs(value(y)) bound(x) + abs(z)` |
| `x / y` | `(bound(x) + abs(z) bound(y)) / abs(value(y)) + abs(z)` |
| `f(x)` | `abs(f′(value(x))) bound(x) + abs(z)` |
| `erf(x)` | `abs(2 exp(-value(x)^2) / √π) bound(x) + 2 abs(z)` |

The derivatives of the elementary functions of `Base`, and the partials of `atan`, `hypot`, `log`
and `\\` of two arguments, are the rules of DiffRules, by which ForwardDiff differentiates a
residual. Each, and an integer power `x^n`, counts as one rounding of its result, `abs(z)`. `Base`
rounds these functions faithfully, not correctly, so their error, and that of a power, can reach
about twice that term; a function that `Base` evaluates in several roundings, such as `sec`,
`asec`, `sinc` or `log` of two arguments, about three times. A term that is too low can only
reject a step. The partial of `x^y` in `y`, `z log(x)`, counts at a positive base alone: a real
power of a negative base has an integer exponent, which is exact, and the partial at a zero base
vanishes for a positive exponent. The partial in `x`, `y x^(y - 1)`, vanishes at a zero exponent,
where the power is one at every base. The piecewise `mod`, `rem`, `mod2pi`, `rem2pi` and
`ldexp`, the rounding functions `round`, `floor`, `ceil` and `trunc`, and the functions of other
modules except `erf` have none. `erf` of SpecialFunctions counts as two roundings of its result,
`2 abs(z)`, because its error can exceed one.

A sum of `n` terms thus carries the moduli of its `n` partial sums, the `γₙ` of a normwise
analysis, and a difference that cancels keeps the bounds of its operands. A number converted from
another real type is a datum that was rounded once, and carries `abs(value)`; `zero` and `one` are
exact. The sum, difference, product or quotient of a `RunningError{T}` and an irrational constant,
such as `π`, converts the constant to `T`. An exact operand adds no term, also where its partial is
not finite, as for `sqrt` at zero. A comparison reads the value alone.
"""
struct RunningError{T <: AbstractFloat} <: Real
    value::T
    bound::T
end

# the real types a residual meets; a method on all of `Real` is ambiguous with packages that
# define constructors and promotions of their own real types
const RunningDatum = Union{AbstractFloat, Integer, Rational, AbstractIrrational}

RunningError{T}(x::RunningDatum) where {T} = (v = T(x); RunningError{T}(v, abs(v)))
function RunningError{T}(x::RunningError) where {T}
    return RunningError{T}(T(x.value), T(x.bound))
end

Base.convert(::Type{RunningError{T}}, x::RunningDatum) where {T} = RunningError{T}(x)
Base.convert(::Type{RunningError{T}}, x::RunningError{T}) where {T} = x
function Base.promote_rule(::Type{RunningError{T}}, ::Type{S}) where {T, S <: RunningDatum}
    RunningError{promote_type(T, S)}
end
function Base.promote_rule(::Type{RunningError{T}}, ::Type{RunningError{S}}) where {T, S}
    RunningError{promote_type(T, S)}
end
# `Base` promotes `BigFloat` with every `Real` to `BigFloat`; both directions name the result here,
# or the two rules disagree and `promote_type` recurses
function Base.promote_rule(::Type{RunningError{T}}, ::Type{BigFloat}) where {T}
    RunningError{promote_type(T, BigFloat)}
end
function Base.promote_rule(::Type{BigFloat}, ::Type{RunningError{T}}) where {T}
    RunningError{promote_type(T, BigFloat)}
end
# `Base` promotes an irrational constant with every `Real` through `Float64`; this rule keeps `T`,
# also for the constants of IrrationalConstants, which the rules of DiffRules hold
function Base.promote_rule(::Type{<:AbstractIrrational}, ::Type{RunningError{T}}) where {T}
    RunningError{T}
end

Base.zero(::Type{RunningError{T}}) where {T} = RunningError{T}(zero(T), zero(T))
Base.one(::Type{RunningError{T}}) where {T} = RunningError{T}(one(T), zero(T))
Base.float(x::RunningError) = x

# the result `z` of one rounded operation whose operands carry the propagated bound `m`
@inline rounded(z::T, m::T) where {T} = RunningError{T}(z, m + abs(z))
# the term of an operand of bound `b` whose partial is `d`; an exact operand adds none, also where
# `d` is not finite
@inline propagated(d, b::T) where {T} = iszero(b) ? zero(T) : T(abs(d)) * b

function Base.:+(x::RunningError{T}, y::RunningError{T}) where {T}
    rounded(x.value + y.value, x.bound + y.bound)
end
function Base.:-(x::RunningError{T}, y::RunningError{T}) where {T}
    rounded(x.value - y.value, x.bound + y.bound)
end
Base.:-(x::RunningError{T}) where {T} = RunningError{T}(-x.value, x.bound)
function Base.:*(x::RunningError{T}, y::RunningError{T}) where {T}
    rounded(x.value * y.value, abs(x.value) * y.bound + abs(y.value) * x.bound)
end
function Base.:/(x::RunningError{T}, y::RunningError{T}) where {T}
    z = x.value / y.value
    return rounded(z, (x.bound + abs(z) * y.bound) / abs(y.value))
end
Base.inv(x::RunningError{T}) where {T} = one(x) / x
Base.abs(x::RunningError{T}) where {T} = RunningError{T}(abs(x.value), x.bound)
Base.abs2(x::RunningError) = x * x

function Base.:^(x::RunningError{T}, n::Integer) where {T}
    n == 0 && return one(x)
    return rounded(x.value^n, propagated(n * x.value^(n - 1), x.bound))
end
function Base.:^(x::RunningError{T}, y::RunningError{T}) where {T}
    z = x.value^y.value
    m = iszero(y.value) ? zero(T) : propagated(y.value * x.value^(y.value - 1), x.bound)
    if x.value > 0
        m += propagated(log(x.value) * z, y.bound)
    end
    return rounded(z, m)
end

# One rounded evaluation of an elementary function of `Base`, with the moduli of its partial
# derivatives from the rules of DiffRules, which ForwardDiff differentiates a residual by. The
# arithmetic above is written out; the piecewise `mod`, `rem`, `mod2pi`, `rem2pi` and `ldexp`, whose
# rule is undefined at their jumps, have no running error, and the three-argument `hypot` runs the
# generic method of `Base` in this arithmetic. DiffRules embeds `IrrationalConstants.logtwo` and
# `IrrationalConstants.logten` directly as irrational constants, which preserve `T` without local
# bindings.
const WRITTEN_RULES = (:+, :-, :*, :/, :^, :inv, :abs, :abs2, :max, :min)
const PIECEWISE_RULES = (:mod, :rem, :mod2pi, :rem2pi, :ldexp)
for (M, f, arity) in diffrules(; filter_modules = (:Base,))
    (f in WRITTEN_RULES || f in PIECEWISE_RULES) && continue
    if arity == 1
        df = diffrule(M, f, :v)
        @eval function Base.$f(x::RunningError{T}) where {T}
            v = x.value
            return rounded($f(v), propagated($df, x.bound))
        end
    elseif arity == 2
        da, db = diffrule(M, f, :a, :b)
        @eval function Base.$f(x::RunningError{T}, y::RunningError{T}) where {T}
            a, b = x.value, y.value
            return rounded($f(a, b), propagated($da, x.bound) + propagated($db, y.bound))
        end
    end
end
# `Base` promotes the arguments of a mixed `hypot` into its generic method, which needs `eps` of
# the type; these promote them into the rule above, as `Base` does for `atan` and `log`. The pair
# of two element types names both, or it would be more specific than the rule
Base.hypot(x::RunningError{S}, y::RunningError{T}) where {S, T} = hypot(promote(x, y)...)
Base.hypot(x::RunningError, y::RunningDatum) = hypot(promote(x, y)...)
Base.hypot(x::RunningDatum, y::RunningError) = hypot(promote(x, y)...)

# The error of `erf` can exceed one rounding of its result, so the rule counts two: `rounded` adds
# one modulus, and the propagated bound carries the other.
@eval function erf(x::RunningError{T}) where {T}
    v = x.value
    z = erf(v)
    d = $(diffrule(:SpecialFunctions, :erf, :v))
    return rounded(z, abs(z) + propagated(d, x.bound))
end

Base.:(==)(x::RunningError, y::RunningError) = x.value == y.value
Base.:<(x::RunningError, y::RunningError) = x.value < y.value
Base.:<=(x::RunningError, y::RunningError) = x.value <= y.value
Base.isless(x::RunningError, y::RunningError) = isless(x.value, y.value)
Base.isnan(x::RunningError) = isnan(x.value)
Base.isinf(x::RunningError) = isinf(x.value)
Base.isfinite(x::RunningError) = isfinite(x.value)
Base.iszero(x::RunningError) = iszero(x.value)
Base.signbit(x::RunningError) = signbit(x.value)

"""
    plain_value(x::Real)

The number that `x` holds, without its derivatives and without its round-off bound: the value of a
[`RunningError`](@ref) in its precision `T`, the plain value of the value of a `ForwardDiff.Dual`,
at every depth, and `x` itself for any other real number.
"""
plain_value(x::Real) = x
plain_value(x::RunningError) = x.value
plain_value(x::Dual) = plain_value(value(x))

"""
    roundoff_bound(x, sol, params, int)

The round-off bound of the residual of one step at the iterate `x` of element type `T`:
`eps(T) ‖m‖ₚ`, with `m` the componentwise bound of [`RunningError`](@ref) from one evaluation of
the step's `residual!` at `x`, whose entries carry their own rounding, `abs(x)`, and `p` the norm
of the solver's residual test, `∞` under `GeometricSolvers.MaxNorm` and `2` under any other
(see [`running_bound`](@ref)).

`m` thus bounds, to first order and in units of `u = eps(T) / 2`, the error of the computed
residual from every rounding that forms it: of the iterate, of the data the step starts from, and
of each sum, product and function of the field, the density's derivatives and the weak form. Each
entry of `m` is the sum of the moduli of the intermediate results that form that component of the
residual, so the factor `γₙ ≈ n u` of a normwise analysis of an `n`-term sum is counted operation
by operation and not bounded by its worst case. The rounding of the iterate enters `m` through the
Jacobian, as the term `|J| |x|`.

A Newton iteration cannot bring the computed residual below this error, the limiting residual of
Tisseur (*Newton's method in floating point arithmetic and iterative refinement of generalized
eigenvalue problems*, SIAM J. Matrix Anal. Appl. 22(4), 1038–1057, 2001,
doi:10.1137/S0895479899359837): it ends where the residual is at most `u m` at the returned
iterate, and `u m` again from the error of the last correction. So the bound is `2u ‖m‖ₚ`. It
scales with the state and with the mesh as the residual's terms do, and needs no factor fitted to
a measurement.

The evaluation runs in the vectors `roundoff_x` and `roundoff_b` of the integrator's cache of
element type `RunningError{T}`, which take their length at the first evaluation, so a later one
allocates nothing.
"""
function roundoff_bound(x::AbstractVector{T}, sol, params, int) where {T}
    c = cache(int, RunningError{T})
    z = resize!(c.roundoff_x, length(x))
    b = resize!(c.roundoff_b, length(x))
    p = solver(int).options.norm isa GeometricSolvers.MaxNorm ? Inf : 2
    return running_bound((b, z) -> residual!(b, z, sol, params, int), b, z, x, p)
end

"""
    running_bound(residual!, b, z, x, p = 2)

The round-off bound of a residual at the iterate `x` of element type `T`, as
[`roundoff_bound`](@ref) gives it for a step of an integrator: `eps(T) ‖m‖ₚ`, with `m` the
componentwise bound of [`RunningError`](@ref) from one call `residual!(b, z)` at `z = x`, in the
vectors `b` and `z` of element type `RunningError{T}`. `p` is the norm of the residual test that
the bound enters, `2` or `Inf`: the limiting residual is componentwise, `u m` at the returned
iterate and `u m` from the last correction, so in the max norm it is `eps(T) ‖m‖∞`. An empty
residual vector returns `zero(T)`.
"""
function running_bound(residual!::F, b::AbstractVector{RunningError{T}},
        z::AbstractVector{RunningError{T}}, x::AbstractVector{T}, p::Real = 2) where {F, T}
    z .= RunningError{T}.(x)
    residual!(b, z)
    isempty(b) && return zero(T)
    return eps(T) * norm((e.bound for e in b), p)
end

"""
    running_residual_and_bound(residual!, b, z, x, p = 2) -> (r₀, β)

The Euclidean norm `r₀ = ‖F(x)‖₂` and the round-off bound `β = eps(T) ‖m‖ₚ` of a residual at `x`,
computed together from one evaluation of `residual!(b, z)` in [`RunningError`](@ref) arithmetic.
An empty residual vector returns `(zero(T), zero(T))`.
"""
function running_residual_and_bound(residual!::F, b::AbstractVector{RunningError{T}},
        z::AbstractVector{RunningError{T}}, x::AbstractVector{T}, p::Real = 2) where {F, T}
    z .= RunningError{T}.(x)
    residual!(b, z)
    isempty(b) && return (zero(T), zero(T))
    r₀ = norm((e.value for e in b), 2)
    β = eps(T) * norm((e.bound for e in b), p)
    return (r₀, β)
end

"""
    roundoff_residual_and_bound(x, sol, params, int) -> (r₀, β)

The initial residual norm `r₀ = ‖F(x)‖₂` and the [`roundoff_bound`](@ref) `β` of one step at the
iterate `x`, computed in a single `RunningError{T}` evaluation using the cache's `roundoff_x` and
`roundoff_b` buffers.
"""
function roundoff_residual_and_bound(x::AbstractVector{T}, sol, params, int) where {T}
    c = cache(int, RunningError{T})
    z = resize!(c.roundoff_x, length(x))
    b = resize!(c.roundoff_b, length(x))
    p = solver(int).options.norm isa GeometricSolvers.MaxNorm ? Inf : 2
    return running_residual_and_bound(
        (b, z) -> residual!(b, z, sol, params, int), b, z, x, p)
end
