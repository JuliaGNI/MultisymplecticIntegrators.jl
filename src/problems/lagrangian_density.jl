"""
    LagrangianDensity(L, u, v, w; params = NamedTuple())

The Lagrangian density `L(u, v, w; params)` of a field theory in one space dimension, where
`v = ∂ₜu` and `w = ∂ₓu`, together with its three partial derivatives `∂u`, `∂v` and `∂w`.

`L`, `u`, `v` and `w` are symbolic. Each of the four functions is built once by
`Symbolics.build_function(…; expression = Val(false))`, so an evaluation is an ordinary Julia call
and not a re-derivation of the expression. The names of `params` are the parameters of the
density: every built function takes their values as further positional arguments.

# Fields

- `L(u, v, w, p...)`: the density.
- `∂u(u, v, w, p...)`, `∂v(u, v, w, p...)`, `∂w(u, v, w, p...)`: its partial derivatives.
- `names`: the names of the parameters, in the order of the built functions' arguments.
- `params`: the default parameter values.
- `linear`: whether the partial derivatives are affine in `(u, v, w)`.

# Example

```julia
using Symbolics
@variables u v w
d = LagrangianDensity(v^2 / 2 - w^2 / 2, u, v, w; params = (c = 0.5,))
d(0.0, 1.0, 0.0, (c = 0.5,))   # the density, with the parameters named
d.∂v(0.0, 1.0, 0.0, 0.5)       # ∂L/∂v, with the values in argument order
```
"""
struct LagrangianDensity{LT, UT, VT, WT, NT, PT, Names}
    L::LT
    ∂u::UT
    ∂v::VT
    ∂w::WT
    names::NT
    params::PT
    linear::Bool
    function LagrangianDensity(L::LT, ∂u::UT, ∂v::VT, ∂w::WT, names::NT, params::PT,
            linear::Bool) where {LT, UT, VT, WT, NT, PT}
        name_tuple = Tuple(Symbol(n) for n in names)
        return new{LT, UT, VT, WT, NT, PT, name_tuple}(
            L, ∂u, ∂v, ∂w, names, params, linear)
    end
end

function LagrangianDensity(L, ∂u, ∂v, ∂w, names, params)
    return LagrangianDensity(L, ∂u, ∂v, ∂w, names, params, false)
end

function LagrangianDensity(L, u, v, w; params = NamedTuple())
    names = Tuple(keys(params))
    psyms = map(name -> Symbolics.variable(name), names)
    args = (u, v, w, psyms...)
    build(expression) = Symbolics.build_function(expression, args...; expression = Val(false))
    du = Symbolics.derivative(L, u)
    dv = Symbolics.derivative(L, v)
    dw = Symbolics.derivative(L, w)
    hessian = (
        Symbolics.derivative(du, u),
        Symbolics.derivative(du, v),
        Symbolics.derivative(du, w),
        Symbolics.derivative(dv, v),
        Symbolics.derivative(dv, w),
        Symbolics.derivative(dw, w))
    linear = all(
        iszero(h) || all(
            let d = Symbolics.derivative(h, x)
                iszero(d) || iszero(Symbolics.simplify(d))
            end for x in (u, v, w))
    for h in hessian)
    return LagrangianDensity(
        build(L), build(du), build(dv), build(dw), names, params, linear)
end

"""Whether the density's partial derivatives are affine in `(u, v, w)`."""
is_linear_density(density::LagrangianDensity) = density.linear
is_linear_density(::Any) = false

"""
The values of `params` in the order of the density's built functions, resolved statically from the
`Names` type parameter.
"""
@inline function parameter_values(
        ::LagrangianDensity{LT, UT, VT, WT, NT, PT, Names}, params::NamedTuple) where {
        LT, UT, VT, WT, NT, PT, Names}
    return Tuple(NamedTuple{Names}(params))
end

@inline function parameter_values(
        ::LagrangianDensity{LT, UT, VT, WT, NT, PT, Names}, params) where {
        LT, UT, VT, WT, NT, PT, Names}
    return ntuple(i -> getfield(params, Names[i]), Val(length(Names)))
end

"""
    point_parameters(params, x)

The parameter container `params` evaluated at the spatial coordinate `x`.

When `params` is a `NamedTuple` carrying the key `:x`, its `:x` entry is replaced by
`convert(typeof(params.x), x)` so that space-dependent Lagrangian densities read the local
quadrature or grid coordinate without changing the parameter type or field order. When `:x` is
absent, `params` is returned unchanged with zero overhead.
"""
@inline function point_parameters(params::NamedTuple{K}, x) where {K}
    if :x in K
        return merge(params, (; x = convert(typeof(getfield(params, :x)), x)))
    end
    return params
end

@inline point_parameters(params, x) = params

function (density::LagrangianDensity)(u, v, w, params = density.params)
    density.L(u, v, w, parameter_values(density, params)...)
end

"""
The value of a built derivative at the type of its arguments: a derivative that is an integer
constant, such as one that is identically zero, is built as an integer literal, which this promotes
to the arguments' type. A value of a wider type keeps that type.
"""
@inline function promote_derivative(value, u, v, w)
    return convert(promote_type(typeof(value), typeof(u), typeof(v), typeof(w)), value)
end

"""`∂L/∂u` at `(u, v, w)`."""
function derivative_u(density::LagrangianDensity, u, v, w, params = density.params)
    promote_derivative(density.∂u(u, v, w, parameter_values(density, params)...), u, v, w)
end

"""`∂L/∂v` at `(u, v, w)`."""
function derivative_v(density::LagrangianDensity, u, v, w, params = density.params)
    promote_derivative(density.∂v(u, v, w, parameter_values(density, params)...), u, v, w)
end

"""`∂L/∂w` at `(u, v, w)`."""
function derivative_w(density::LagrangianDensity, u, v, w, params = density.params)
    promote_derivative(density.∂w(u, v, w, parameter_values(density, params)...), u, v, w)
end

"""
The three derivatives of a density at `(u, v, w)`, as a named tuple.

A density that couples the `D` components of the field defines its own method. The couplings of
the slab call it with `NTuple{D}`s for `u`, `v` and `w`, so a method restricted to
`AbstractVector` does not apply; see [`LagrangianPDEProblem`](@ref).
"""
function derivatives(density::LagrangianDensity, u, v, w, params = density.params)
    return (u = derivative_u(density, u, v, w, params),
        v = derivative_v(density, u, v, w, params),
        w = derivative_w(density, u, v, w, params))
end

"""The three partial derivatives of `density` at point `(q, r)` of a slab grid, as `D`-tuples."""
@inline function point_derivatives(density::LagrangianDensity,
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        q::Integer, r::Integer, params, ::Val{D} = Val(1)) where {ST, D}
    pvals = parameter_values(density, params)
    return (
        u = ntuple(
            d -> ST(promote_derivative(
                density.∂u(u[q, r, d], v[q, r, d], w[q, r, d], pvals...),
                u[q, r, d], v[q, r, d], w[q, r, d])),
            Val(D)),
        v = ntuple(
            d -> ST(promote_derivative(
                density.∂v(u[q, r, d], v[q, r, d], w[q, r, d], pvals...),
                u[q, r, d], v[q, r, d], w[q, r, d])),
            Val(D)),
        w = ntuple(
            d -> ST(promote_derivative(
                density.∂w(u[q, r, d], v[q, r, d], w[q, r, d], pvals...),
                u[q, r, d], v[q, r, d], w[q, r, d])),
            Val(D)))
end

@inline function point_derivatives(density,
        u::AbstractArray{ST, 3}, v::AbstractArray{ST, 3}, w::AbstractArray{ST, 3},
        q::Integer, r::Integer, params, ::Val{D} = Val(2)) where {ST, D}
    u_pt = ntuple(d -> u[q, r, d], Val(D))
    v_pt = ntuple(d -> v[q, r, d], Val(D))
    w_pt = ntuple(d -> w[q, r, d], Val(D))
    return derivatives(density, u_pt, v_pt, w_pt, params)
end

"""The three partial derivatives of `density` at node `r` of a boundary trace, as `D`-tuples."""
@inline function point_derivatives(density::LagrangianDensity,
        u::AbstractMatrix, v::AbstractMatrix, w::AbstractMatrix,
        r::Integer, params, ::Val{D} = Val(1)) where {D}
    T = promote_type(eltype(u), eltype(v), eltype(w))
    pvals = parameter_values(density, params)
    return (
        u = ntuple(
            d -> T(promote_derivative(
                density.∂u(u[r, d], v[r, d], w[r, d], pvals...),
                u[r, d], v[r, d], w[r, d])),
            Val(D)),
        v = ntuple(
            d -> T(promote_derivative(
                density.∂v(u[r, d], v[r, d], w[r, d], pvals...),
                u[r, d], v[r, d], w[r, d])),
            Val(D)),
        w = ntuple(
            d -> T(promote_derivative(
                density.∂w(u[r, d], v[r, d], w[r, d], pvals...),
                u[r, d], v[r, d], w[r, d])),
            Val(D)))
end

@inline function point_derivatives(density,
        u::AbstractMatrix, v::AbstractMatrix, w::AbstractMatrix,
        r::Integer, params, ::Val{D} = Val(2)) where {D}
    u_pt = ntuple(d -> u[r, d], Val(D))
    v_pt = ntuple(d -> v[r, d], Val(D))
    w_pt = ntuple(d -> w[r, d], Val(D))
    return derivatives(density, u_pt, v_pt, w_pt, params)
end

function Base.show(io::IO, density::LagrangianDensity)
    print(io, "LagrangianDensity with parameters ", density.names)
end
