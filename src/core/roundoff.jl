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

A sum of `n` terms thus carries the moduli of its `n` partial sums, the `γₙ` of a normwise
analysis, and a difference that cancels keeps the bounds of its operands. A number converted from
another real type is a datum that was rounded once, and carries `abs(value)`; `zero` and `one` are
exact. A comparison reads the value alone.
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

Base.zero(::Type{RunningError{T}}) where {T} = RunningError{T}(zero(T), zero(T))
Base.one(::Type{RunningError{T}}) where {T} = RunningError{T}(one(T), zero(T))
Base.float(x::RunningError) = x

# the result `z` of one rounded operation whose operands carry the propagated bound `m`
@inline rounded(z::T, m::T) where {T} = RunningError{T}(z, m + abs(z))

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
    return rounded(x.value^n, abs(n * x.value^(n - 1)) * x.bound)
end
function Base.:^(x::RunningError{T}, y::RunningError{T}) where {T}
    z = x.value^y.value
    return rounded(z,
        abs(y.value * x.value^(y.value - 1)) * x.bound + abs(log(x.value) * z) * y.bound)
end

# one rounded evaluation of an elementary function, with the modulus of its derivative
for (f, df) in ((:sqrt, :(inv(2 * sqrt(v)))), (:cbrt, :(inv(3 * cbrt(v)^2))),
    (:exp, :(exp(v))), (:expm1, :(exp(v))), (:log, :(inv(v))), (:log1p, :(inv(1 + v))),
    (:sin, :(cos(v))), (:cos, :(sin(v))), (:tan, :(1 + tan(v)^2)),
    (:sinh, :(cosh(v))), (:cosh, :(sinh(v))), (:tanh, :(1 - tanh(v)^2)),
    (:atan, :(inv(1 + v^2))))
    @eval function Base.$f(x::RunningError{T}) where {T}
        v = x.value
        return rounded($f(v), abs($df) * x.bound)
    end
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
    roundoff_bound(x, sol, params, int)

The round-off bound of the residual of one step at the iterate `x` of element type `T`:
`eps(T) ‖m‖₂`, with `m` the componentwise bound of [`RunningError`](@ref) from one evaluation of
the step's `residual!` at `x`, whose entries carry their own rounding, `abs(x)`.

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
iterate, and `u m` again from the error of the last correction. So the bound is `2u ‖m‖₂`. It
scales with the state and with the mesh as the residual's terms do, and needs no factor fitted to
a measurement.
"""
function roundoff_bound(x::AbstractVector{T}, sol, params, int) where {T}
    z = RunningError{T}.(x)
    b = similar(z)
    residual!(b, z, sol, params, int)
    return eps(T) * norm(e.bound for e in b)
end
