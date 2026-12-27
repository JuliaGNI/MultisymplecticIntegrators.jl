"""
    LagrangianEquation{P} <: GeometricEquation

The equation of a Lagrangian field theory in one space dimension, with parameters of type `P`.

It carries no data of its own: the density lives in the problem, because every problem of this kind
is a different density. The type exists so that a `LagrangianPDEProblem` has the equation type its
`GeometricProblem` supertype needs.
"""
struct LagrangianEquation{P} <: GeometricEquation{NullInvariants, P, NullPeriodicity} end

periodicity(::LagrangianEquation) = NullPeriodicity()

"""
    LagrangianPDEProblem(density; D = 1, ics_function, bcs_function, solutions = nothing,
                         timespan, timestep, xspan, xstep, params = density.params,
                         forcing = nothing)

A Lagrangian field theory in one space dimension on a space-time slab, with a generic element type.

`density` is a Lagrangian density: a callable `L(u, v, w, params)` with a `derivatives` method
returning its three partial derivatives `∂L/∂u`, `∂L/∂v` and `∂L/∂w`. A
[`LagrangianDensity`](@ref) supplies both for one component at a time; a density that couples the
components of the field, such as the vector density that `VectorWave.vector_density` builds,
supplies them for the `D` components of one point at once. Such a density receives the `D` values
of `u`, `v` and `w` at a point as an indexable collection: the couplings of the slab pass
`NTuple{D}`s to `derivatives`, and [`energy_error`](@ref) passes `Vector`s, or scalars where
`D = 1`, to `derivatives` and to the density itself. Write its methods for any collection of length `D`, not for
`AbstractVector` alone; `derivatives` returns the named tuple `(u = …, v = …, w = …)` of the `D`
values of each partial derivative. The problem's parameters are the
density's own `params` field where it has one, and the `params` keyword otherwise.

`ics_function(x, params)` returns the named tuple `(u = …, v = …, w = …)` of the initial data on the
vector `x` of grid points, each entry a `length(x) × D` matrix whose column `d` holds component `d`.
`bcs_function(t, params)` returns the side data of the slab at the one time `t`: `left` and `right`,
each `(u = …, v = …, w = …)` of `D` vectors, entry `d` component `d`'s value at that end.
`solutions` is `nothing` where the problem has no exact solution, and otherwise the named tuple
`(u = …, v = …, w = …)` of `(t, x, params)` functions that return the `D` components' values at a
point and the component-major vector of length `D * length(x)` at a grid.

`forcing` is `nothing` where the problem has no forcing, and otherwise a `(t, x, params)` function
that returns the `D` components' values of a load at the point `(t, x)`: a real number serves
every component, and a vector, a tuple or another collection of `D` real numbers read by index
gives entry `d` to component `d`, as the closed forms of [`field_exact`](@ref) do.
The load is added to `∂L/∂u` of each component, so it enters the Euler–Lagrange equation
`∂ₜ(∂L/∂v) + ∂ₓ(∂L/∂w) − ∂L/∂u = f`: on a density `λ(½|v|² − ½c²|w|² − V(u))` the forced equation
is `λ(u_tt − c² u_xx + V′(u)) = f`. The density is unchanged. The constructor reads the forcing
once, at `(timespan[1], xspan[1])`, and throws an `ArgumentError` for a value that is neither a
real number nor such a collection. The integrators convert its values to the element type `T` where
they enter the residual.

`timespan`, `timestep`, `xspan` and `xstep` are converted to the element type `T` of `timespan`.
The functions of the problem take its parameters, never a module-level default.

```julia
problem = LagrangianPDEProblem(density;
    ics_function = (x, p) -> (u = …, v = …, w = …),
    bcs_function = (t, p) -> …,
    timespan = (0.0, 1.0), timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.01)
```
"""
struct LagrangianPDEProblem{T, PT, LDT, ICT, BCT, SOT, ICST, FT} <:
       GeometricProblem{LagrangianEquation{PT}, T, T}
    density::LDT
    params::PT
    D::Int
    ics_function::ICT
    bcs_function::BCT
    solutions::SOT
    ics::ICST
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, T}
    xstep::T
    forcing::FT
end

function LagrangianPDEProblem(density;
        D::Integer = 1,
        ics_function,
        bcs_function,
        solutions = nothing,
        timespan,
        timestep,
        xspan,
        xstep,
        params = density_params(density),
        forcing = nothing)
    T = eltype(timespan)
    T <: AbstractFloat || throw(ArgumentError("the element type must be a float, got $T"))
    T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
    D ≥ 1 || throw(ArgumentError("D must be ≥ 1, got $D"))
    _check_density_components(density, D)
    if params isa NamedTuple && haskey(params, :x) && !(params.x isa AbstractFloat)
        throw(ArgumentError(
            "params.x must be an AbstractFloat placeholder for space-dependent densities, " *
            "got $(typeof(params.x))"))
    end
    tspan = _interval(T, timespan, :timespan)
    xsp = _interval(T, xspan, :xspan)
    h = convert(T, timestep)
    xh = convert(T, xstep)
    h > zero(T) || throw(ArgumentError("timestep must be positive, got $h"))
    xh > zero(T) || throw(ArgumentError("xstep must be positive, got $xh"))
    grid = _xgrid(xsp, xh)
    ics = ics_function(collect(grid), params)
    for name in (:u, :v, :w)
        haskey(ics, name) ||
            throw(ArgumentError("ics_function must return the entries u, v and w, got $(keys(ics))"))
        size(getfield(ics, name)) == (length(grid), D) ||
            throw(ArgumentError("ics.$name is of size $(size(getfield(ics, name))); " *
                                "D = $D and $(length(grid)) grid points need " *
                                "($(length(grid)), $D)"))
    end
    forcing === nothing || _check_forcing(forcing, tspan[1], xsp[1], params, D)
    return LagrangianPDEProblem{T, typeof(params), typeof(density), typeof(ics_function),
        typeof(bcs_function), typeof(solutions), typeof(ics), typeof(forcing)}(
        density, params, Int(D), ics_function, bcs_function, solutions, ics, tspan, h, xsp, xh,
        forcing)
end

# A forcing's value at one point is a real number, which serves every component, or a collection of
# one real number per component, read by index.
function _check_forcing(forcing, t, x, params, D::Integer)
    value = forcing(t, x, params)
    value isa Real && return nothing
    if !(applicable(length, value) && applicable(getindex, value, 1) &&
         all(entry -> entry isa Real, value))
        found = "a value of type $(typeof(value))"
    elseif length(value) != D
        found = "$(length(value)) values"
    else
        return nothing
    end
    throw(ArgumentError("the forcing returns $found at (t, x) = ($t, $x); " *
                        "D = $D needs a real number or $D values"))
end

"""
    forcing_value(problem, t, x)

The problem's forcing at the point `(t, x)`, read with the problem's parameters, as the forcing
returns it: a real number, or one value per component. [`forcing_component`](@ref) takes one
component of it.
"""
forcing_value(problem::LagrangianPDEProblem, t, x) = problem.forcing(t, x, problem.params)

"""
    forcing_component(problem, value, d)

Component `d` of a value of the problem's forcing, converted to the problem's element type.
"""
function forcing_component(::LagrangianPDEProblem{T}, value, d::Integer) where {T}
    return convert(T, _field_component(value, d))
end

"""
    density_params(density)

The parameters of a density: its own `params` field where it has one, and `nothing` otherwise.
"""
density_params(density) = hasproperty(density, :params) ? density.params : nothing

_check_density_components(density, D::Integer) = nothing

function _interval(::Type{T}, span, name::Symbol) where {T}
    length(span) == 2 || throw(ArgumentError("$name must hold two values, got $span"))
    a, b = convert(T, span[1]), convert(T, span[2])
    isfinite(a) && isfinite(b) || throw(ArgumentError("$name must be finite, got $a to $b"))
    a < b || throw(ArgumentError("$name must increase, got $a to $b"))
    return (a, b)
end

"""
    field_initial_data(solutions, x, params, D, t)

The initial data `(u = …, v = …, w = …)` of `D` components at time `t`: three
`(length(x), D)` matrices, entry `[r, d]` the value of component `d` at the `r`-th point of `x`.
Each matrix is the component-major vector that a function of `solutions` returns at the grid `x`,
laid out in `D` columns.
"""
function field_initial_data(solutions, x::AbstractVector, params, D::Integer, t)
    (; u, v, w) = solutions
    across(f) = reshape(f(t, x, params), length(x), D)
    return (u = across(u), v = across(v), w = across(w))
end

# One component of a closed form's value at a point: a number serves every component, and a vector
# holds one entry per component.
_field_component(value::Number, ::Integer) = value
_field_component(value, d::Integer) = value[d]

"""
    convert_parameters(::Type{T}, params)

The parameters of a problem as a named tuple whose entries are all of type `T`, so that a closed
form written with `π` and with the default parameters keeps the element type of its arguments.
"""
convert_parameters(::Type{T}, params) where {T} = map(value -> convert(T, value), params)

"""
    field_exact(f, D)

The exact function of `D` components, `(t, x, params)` returning a `Vector`: the `D` components'
values at a scalar point `x`, and the component-major vector of length `D * length(x)` at a grid.
A closed form that returns a number gives every component that number; one that returns a vector
supplies the components' values.
"""
function field_exact(f, D::Integer)
    d_count = Int(D)
    return function (t, x, params)
        if x isa AbstractVector
            vals = [f(t, xi, params) for xi in x]
            d_count == 1 && eltype(vals) <: Number && return vals
            return vec([_field_component(v, d) for v in vals, d in 1:d_count])
        end
        v = f(t, x, params)
        return [_field_component(v, d) for d in 1:d_count]
    end
end

"""
    field_side_data(solutions, t, params, D, xspan)

The side data of a slab at the one time `t`: `left` and `right`, each `(u = …, v = …, w = …)` of
`D` vectors, the `D`-vector that a function of `solutions` returns at that end of `xspan`, entry `d`
the exact value of component `d`.
"""
function field_side_data(solutions, t, params, D::Integer, xspan)
    (; u, v, w) = solutions
    side(f, x) = reshape(f(t, x, params), D)
    left, right = first(xspan), last(xspan)
    return (left = (u = side(u, left), v = side(v, left), w = side(w, left)),
        right = (u = side(u, right), v = side(v, right), w = side(w, right)))
end

"""
    SideTable{T}(tnodes, D)

The side values `u` and `v` of a problem's `bcs_function` at both ends of `xspan`, for `D`
components, at the normalised times `t = [0; tnodes; 1]` of one slab, in the element type `T`.
[`tabulate_sides!`](@ref) fills it once per slab, so that an evaluation at these times reads the
table and does not call `bcs_function`.
"""
struct SideTable{T}
    t::Vector{T}
    left_u::Matrix{T}
    left_v::Matrix{T}
    right_u::Matrix{T}
    right_v::Matrix{T}
end

function SideTable{T}(tnodes::AbstractVector, D::Integer) where {T}
    t = T[zero(T); convert.(T, tnodes); one(T)]
    n = length(t)
    return SideTable{T}(t, zeros(T, n, D), zeros(T, n, D), zeros(T, n, D), zeros(T, n, D))
end

"""
    tabulate_sides!(table, problem, t₀)

Fill `table` with the side values of `problem` for the slab that starts at `t₀`: row `i` holds them
at the time `t₀ + h t[i]`.
"""
function tabulate_sides!(s::SideTable{T}, problem::LagrangianPDEProblem, t₀) where {T}
    params = parameters(problem)
    t0 = convert(T, t₀)
    h = convert(T, timestep(problem))
    for i in eachindex(s.t)
        sides = problem.bcs_function(t0 + h * s.t[i], params)
        for d in axes(s.left_u, 2)
            s.left_u[i, d] = convert(T, sides.left.u[d])
            s.left_v[i, d] = convert(T, sides.left.v[d])
            s.right_u[i, d] = convert(T, sides.right.u[d])
            s.right_v[i, d] = convert(T, sides.right.v[d])
        end
    end
    return nothing
end

"""
    side_index(table, t̂, q)

The row of `table` at the normalised time `t̂`, or `0` where `t̂` is none of its times. `q` is the
index of `t̂` in the slab's rule, whose time node is row `q + 1`, which is checked first.
"""
@inline function side_index(s::SideTable, t̂, q::Integer)
    n = length(s.t)
    1 ≤ q && q + 1 < n && t̂ == s.t[q + 1] && return q + 1
    t̂ == s.t[n] && return n
    t̂ == s.t[1] && return 1
    for i in 2:(n - 1)
        t̂ == s.t[i] && return i
    end
    return 0
end

"""
    side_row(table, i)

Row `i` of `table` in the layout of a `bcs_function` result, `left` and `right`, each `(u = …,
v = …)` of `D` entries, as views into the table.
"""
@inline function side_row(s::SideTable, i::Integer)
    return (left = (u = view(s.left_u, i, :), v = view(s.left_v, i, :)),
        right = (u = view(s.right_u, i, :), v = view(s.right_v, i, :)))
end

"""
    copy_sides!(table, source)

Copy the side values of `source` into `table`, which has the same times and size.
"""
function copy_sides!(c::SideTable, d::SideTable)
    copyto!(c.left_u, d.left_u)
    copyto!(c.left_v, d.left_v)
    copyto!(c.right_u, d.right_u)
    copyto!(c.right_v, d.right_v)
    return nothing
end

datatype(::LagrangianPDEProblem{T}) where {T} = T
timetype(::LagrangianPDEProblem{T}) where {T} = T
equation(::LagrangianPDEProblem{<:Any, PT}) where {PT} = LagrangianEquation{PT}()
arrtype(::LagrangianPDEProblem{T}) where {T} = Vector{T}
equtype(::LagrangianPDEProblem{<:Any, PT}) where {PT} = LagrangianEquation{PT}

timespan(problem::LagrangianPDEProblem) = problem.timespan
timestep(problem::LagrangianPDEProblem) = problem.timestep
parameters(problem::LagrangianPDEProblem) = problem.params
# The state is component-major, as `GeometricSolution` carries it, so the initial state is the
# initial data's columns one after the other.
function initialstate(problem::LagrangianPDEProblem)
    State(problem.timespan[1], map(ics -> AlgebraicVariable(vec(ics)), problem.ics))
end
function periodicity(problem::LagrangianPDEProblem)
    map(_ -> NullPeriodicity(), problem.ics)
end

"""
    ntime(problem)

The number of steps a run of the problem takes, which is the number of steps its solution holds:
the whole steps of `timestep` that fit into `timespan = (t₀, t₁)`. The count is GeometricSolutions'
`ntimesteps`, the rule of the solution's time grid `TimeSeries(t₀, t₁, h)`: a count `n` whose end
`t₀ + n·h` lies within `8 eps(T) max(|t₀|, |t₁|)` of `t₁` fills the span, so a quotient
`(t₁ - t₀)/h` that rounds just below an integer loses no step.
"""
function ntime(problem::LagrangianPDEProblem)
    return ntimesteps(problem.timespan..., problem.timestep)
end

xspan(problem::LagrangianPDEProblem) = problem.xspan

"""
    xstep(problem)

The spacing of the problem's output grid, in the element type of the problem. [`xgrid`](@ref)
rounds the number of grid cells to the nearest integer, so the grid's actual spacing can differ
from `xstep` when it does not divide the span.
"""
xstep(problem::LagrangianPDEProblem) = problem.xstep

"""The number of components of the field."""
components(problem::LagrangianPDEProblem) = problem.D

"""
    xgrid(problem)

The output grid of the problem: `n = round(Int, Δx / xstep) + 1` equally spaced points from
`xspan[1]` to `xspan[2]`, as a range that ends on the end of the span.
"""
xgrid(problem::LagrangianPDEProblem) = _xgrid(problem.xspan, problem.xstep)

function _xgrid(xsp::NTuple{2, T}, xh::T) where {T}
    intervals = round((xsp[2] - xsp[1]) / xh)
    # an infinite or a NaN count fails the comparison too
    intervals < typemax(Int) || throw(ArgumentError(
        "xstep $xh leaves more grid points on xspan $xsp than an Int counts"))
    n = Int(intervals) + 1
    n ≥ 2 || throw(ArgumentError("xstep $xh is too large for xspan $xsp"))
    return range(xsp[1], xsp[2]; length = n)
end

"""
    slab_start(problem, sol)

The start time of the slab that `sol` ends: the solution step's time less one timestep. A solution
step holds its time either as a scalar or as a `GeometricBase.TimeVariable`, whose single entry is
the scalar.
"""
function slab_start(problem::LagrangianPDEProblem, sol)
    return first(sol.t) - timestep(problem)
end

"""The initial conditions of the problem, merged with its initial time."""
function initial_conditions(problem::LagrangianPDEProblem)
    return merge((t = problem.timespan[1],), problem.ics)
end

# The state already carries the field and its two derivatives, so there is no vector field to
# compute from the initial data.
compute_vectorfields!(state, ::LagrangianPDEProblem) = nothing

function Base.show(io::IO, problem::LagrangianPDEProblem{T}) where {T}
    print(io, "LagrangianPDEProblem{$T} with $(problem.D) component(s) on ")
    print(io, "timespan = $(problem.timespan), timestep = $(problem.timestep), ")
    print(io, "xspan = $(problem.xspan), xstep = $(problem.xstep)")
end
