"""
    LeafAnsatz

Abstract type of a family of densities `u(x; θ)` in one space dimension whose mass does not depend
on the parameters `θ`: a family on one leaf of the bracket of a [`ScalarLawProblem`](@ref).

A family is a subtype with one method, [`primitive`](@ref)`(ansatz, θ, x)`, the primitive `U` of
its density in `x`. The density `u = ∂ₓU` and the variation `∂_V U` follow from it by automatic
differentiation: [`density`](@ref) and [`variation`](@ref). A family without a closed primitive has
methods of these two in its place.

```julia
struct GaussianAtoms{K, T} <: LeafAnsatz
    masses::NTuple{K, T}
end
MultisymplecticIntegrators.primitive(a::GaussianAtoms{K}, θ, x) where {K} =
    sum(ntuple(k -> a.masses[k] * periodic_sum(erf, x, θ[2k - 1], θ[2k], 1) / 2, Val(K)))
```
"""
abstract type LeafAnsatz end

"""
    primitive(ansatz::LeafAnsatz, θ, x)

The primitive `U(x; θ)` in `x` of the density of a family, at the parameters `θ` and the point `x`.
It has no default method: a family adds its own. A constant in `x` does not enter the density, but
`U` is a smooth function of `θ`, that constant included, because [`variation`](@ref)
differentiates it.

A family meets four conditions, which these functions do not check:

  - Its masses add up to the mass of the initial data. The mass on a period `L` is
    `U(x + L; θ) − U(x; θ)`, and it does not depend on `θ`.
  - `U` accepts for `x` and for the entries of `θ` nested `ForwardDiff.Dual` numbers over
    [`RunningError`](@ref), so its method restricts neither to `AbstractFloat`.
  - A translation acts linearly on `θ`: a shift of the density by `a` adds `a` times a constant
    vector to `θ`, as it does where the centres of the atoms are parameters.
  - Its masses, and the other numbers that it stores, have the element type of the run. A `Float64`
    mass makes the results of a `Float32` run `Float64`.
"""
function primitive end

"""
    density(ansatz::LeafAnsatz, θ, x)

The density `u(x; θ) = ∂ₓU(x; θ)` of a family: by default the derivative of [`primitive`](@ref) in
`x` by ForwardDiff.

A family without a closed primitive has methods of both `density` and [`variation`](@ref). The two
belong together: the derivative of `density` in `θ` along `V` equals the derivative of `variation`
in `x`, `∂_V u = ∂ₓ ∂_V U`. A [`LeafMethod`](@ref) checks it at the initial parameters.

A caller differentiates `density` with tags of ForwardDiff, such as those of
`ForwardDiff.derivative`. The tags of the package's own method of lines are ordered after every
other tag, so a family that calls ForwardDiff can throw a `DualMismatchError` under them.
"""
density(ansatz::LeafAnsatz, θ, x) = ForwardDiff.derivative(y -> primitive(ansatz, θ, y), x)

"""
    variation(ansatz::LeafAnsatz, θ, V, x)

The variation `∂_V U(x; θ) = d/dε U(x; θ + εV)` at `ε = 0` of the primitive of a family along the
direction `V`, a vector of the length of `θ`: by default the derivative of [`primitive`](@ref) by
ForwardDiff.

A family without a closed primitive has methods of both [`density`](@ref) and `variation`. The two
belong together: the derivative of `density` in `θ` along `V` equals the derivative of `variation`
in `x`, `∂_V u = ∂ₓ ∂_V U`. A [`LeafMethod`](@ref) checks it at the initial parameters. A constant
in `x` is free in `variation`.

A caller differentiates `variation` with tags of ForwardDiff, as it does `density`. The default
forms the vector `θ .+ ε .* V`, which allocates for a `Vector` and not for a static vector.
"""
function variation(ansatz::LeafAnsatz, θ, V, x)
    axes(θ) == axes(V) || throw(DimensionMismatch(
        "variation: θ and V must have the same axes, got $(axes(θ)) and $(axes(V))"))
    return ForwardDiff.derivative(ε -> primitive(ansatz, θ .+ ε .* V, x), zero(x))
end

# The most pairs of images of a periodic sum. It ends the search for a function that never equals
# its limits.
const MAX_IMAGE_PAIRS = 1000

"""
    periodic_sum(G, x, s, w, L)

The primitive at `x` of the periodic density `Σ_j ∂ₓ G((x − s + jL)/w)`, summed over all integers
`j`: the images of one atom with the centre `s` and the width `w` on the whole period `L`. `G` is a
function that reaches its limits `G(±Inf)` in the working precision and stays equal to them for all
larger `|z|`, such as a monotone primitive with fast tails like `erf` or `tanh`.

With `k = round((x − s)/L)` and `y = x − s − kL`, the sum is

```math
G(y/w) + k \\, (G(∞) - G(-∞)) +
\\sum_{j=1}^{n} \\left[ G((y + jL)/w) + G((y - jL)/w) - G(∞) - G(-∞) \\right] .
```

  - The window of images follows `x − s`, so `x` and `s` can lie in any period.
  - The number `n` of pairs is the first `j` for which `G` equals both limits, in the working
    precision, at the distance `(j − 1/2)L/w`. It grows with the width. `periodic_sum` does not
    verify permanent saturation beyond that distance, so an oscillating or compactly supported
    function that touches its limits early can truncate too soon.
  - `k` and `n` come from the plain values of the arguments and carry no derivative. The constant
    `k (G(∞) − G(−∞))` makes up for the step of `k`.
  - One period further the sum is larger by the mass of `G`:
    `U(x + L) − U(x) = G(∞) − G(−∞)`.
  - A constant in `x` does not enter a density, so `G` and `G + c` give the same one.

The arguments can be `ForwardDiff.Dual` numbers and [`RunningError`](@ref)s. The result has the
type that the arguments promote to, and `Float64` for integers.

The sum is `NaN`, and so are its derivatives, where `x`, `s` or `w` is `NaN`, where `x` or `s` is
infinite, and where the width is not positive or is infinite. It is `NaN` too where 1000 pairs do
not suffice: for a `G` that does not reach its limits, such as `atan`, and for a very wide atom, in
`Float64` above `w/L = 52` for `tanh` and `168` for `erf`. A solver can thus reject the iterate. A
period that is not finite and positive throws an `ArgumentError`.

For a very small positive width the sum is finite, but a derivative can be `NaN` where an inverse
power of `w` in it overflows: the first derivative in `w` in `Float64` is `NaN` below about
`w = 1e-154`.
"""
function periodic_sum(G::F, x::Real, s::Real, w::Real, L::Real) where {F}
    plain = map(plain_value, (x, s, w, L))
    T = float(promote_type(map(typeof, plain)...))
    return _periodic_sum(
        T, G, _widened(T, x), _widened(T, s), _widened(T, w), _widened(T, L))
end

# `x` with plain values of the precision `T`, its derivatives and its round-off bound kept.
_widened(::Type{T}, x) where {T} = convert(promote_type(T, typeof(x)), x)

function _periodic_sum(::Type{T}, G::F, x, s, w, L) where {T, F}
    period = plain_value(L)
    (isfinite(period) && period > 0) || throw(ArgumentError(
        "periodic_sum: the period must be finite and positive, got $period"))
    upper, lower = G(T(Inf)), G(-T(Inf))
    n = _image_pairs(G, upper, lower, period, plain_value(w))
    k = round((plain_value(x) - plain_value(s)) / period)
    y = x - s - k * L
    # the product keeps the type of the sum and makes the derivatives NaN too
    n == 0 && return T(NaN) * G(y / w)
    total = G(y / w) + k * (upper - lower)
    for j in 1:n
        total += (G((y + j * L) / w) - upper) + (G((y - j * L) / w) - lower)
    end
    return total
end

# The number of pairs of images for the plain period `L` and width `w`, and 0 where there is none.
function _image_pairs(G::F, upper, lower, L::T, w::T) where {F, T}
    (isfinite(w) && w > 0) || return 0
    for j in 1:MAX_IMAGE_PAIRS
        distance = (j - one(T) / 2) * L / w
        G(distance) == upper && G(-distance) == lower && return j
    end
    return 0
end
