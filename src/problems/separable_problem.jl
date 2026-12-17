"""
    SeparableLagrangianPDEProblem(; xspan, timespan, timestep, c = 1, m = 0, β = 0,
        x_boundary = Periodic(), trap = ntuple(_ -> 0, d))

The φ⁴ Klein–Gordon field theory on the box `Π_μ [a_μ, b_μ]` of `d` space dimensions, with the
boundary condition `x_boundary` on every side and the density

```math
\\mathcal{L} = \\frac{1}{2} u_t^2 - \\frac{1}{2} c^2 |\\nabla u|^2 - \\frac{1}{2} m^2 u^2
    - \\frac{1}{4} β u^4
    - \\frac{1}{2} \\sum_{μ=1}^d \\left(ω_μ^2 (x_μ - \\bar{x}_μ)^2 - c ω_μ\\right) u^2 ,
    \\qquad \\bar{x}_μ = \\frac{a_μ + b_μ}{2} .
```

`xspan = ((a_1, b_1), …, (a_d, b_d))` holds one side per dimension, `d ≥ 1`. `x_boundary` is one of
SimpleSplines' `Periodic()` and `Dirichlet()`, and [`VariationalFTTAnsatz`](@ref) takes the
periodic box, [`ZoomComposedAnsatz`](@ref) the Dirichlet one. `trap = (ω_1, …, ω_d)` holds the
frequency of a harmonic trap per axis, centred on the box; the shift `c ω_μ` puts the ground level
of `-c² ∂² + ω_μ² (x_μ - x̄_μ)²` on the line at zero, and on a side much longer than `√(c / ω_μ)`
near zero, and `ω_μ = 0` is no trap on axis `μ`. `timespan`,
`timestep`, the sides and the parameters are converted to the element type `T` of `timespan`, a
concrete `AbstractFloat` other than `Float16`. The density is polynomial in `u` and quadratic in
`∇u` and `u_t`, so that an ansatz of separable form evaluates its integrals through
one-dimensional contractions. The problem carries no initial data: the initial state is the
ansatz's, as [`VariationalFTTAnsatz`](@ref) and [`ZoomComposedAnsatz`](@ref) hold it.

Throws an `ArgumentError` for a `T` that is not a concrete float or is `Float16`, for an empty
`xspan` or one that is not a tuple, for a side or a time span that is not finite or not increasing,
for a `timestep` that is not finite and positive, for a time span that holds no whole step or more
steps than an `Int` counts, for a `Bool` or non-real `timestep`, parameter or trap entry, for
`c < 0`, `m < 0` or a negative trap entry, for a parameter or a trap entry that is not finite in
`T`, for a `trap` that is not a tuple of `d` values, and for an `x_boundary` other than
`Periodic()` and `Dirichlet()`.

```julia
problem = SeparableLagrangianPDEProblem(; xspan = ((0, 1), (0, 1)), timespan = (0.0, 0.9),
    timestep = 0.015, c = 0.5, m = 0.5, β = 1)
```
"""
struct SeparableLagrangianPDEProblem{d, T <: AbstractFloat, B <: Union{Periodic, Dirichlet}}
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{d, NTuple{2, T}}
    c::T
    m::T
    β::T
    trap::NTuple{d, T}
    x_boundary::B
end

function SeparableLagrangianPDEProblem(; xspan, timespan, timestep, c = 1, m = 0, β = 0,
        x_boundary = Periodic(), trap = ntuple(_ -> 0, xspan isa Tuple ? length(xspan) : 0))
    T = eltype(timespan)
    T <: AbstractFloat ||
        throw(ArgumentError("the element type of timespan must be a float, got $T"))
    isconcretetype(T) ||
        throw(ArgumentError("the element type of timespan must be concrete, got $T"))
    T === Float16 && throw(ArgumentError("Float16 problems are not supported"))
    xspan isa Tuple ||
        throw(ArgumentError("xspan must be a tuple of intervals, got $xspan"))
    isempty(xspan) && throw(ArgumentError("xspan must hold at least one interval"))
    sides = map(side -> _interval(T, side, :xspan), xspan)
    tspan = _interval(T, timespan, :timespan)
    to_T(x) = convert(T, x)
    timestep isa Bool && throw(ArgumentError("timestep must be a real number, not a Bool"))
    timestep isa Real ||
        throw(ArgumentError("timestep must be a real number, got $(typeof(timestep))"))
    h = to_T(timestep)
    (isfinite(h) && h > zero(T)) ||
        throw(ArgumentError("timestep must be finite and positive, got $h"))
    # The bound is strict, so that the N + 1 time points of a result fit in an Int.
    (tspan[2] - tspan[1]) / h < typemax(Int) ||
        throw(ArgumentError("the time span $tspan holds more steps of $h than an Int counts"))
    ntimesteps(tspan..., h) ≥ 1 ||
        throw(ArgumentError("the time span $tspan holds no step of $h"))
    c_T = _real_scalar(to_T, c, "c", true)
    m_T = _real_scalar(to_T, m, "m", true)
    β_T = _real_scalar(to_T, β, "β", false)
    x_boundary isa Union{Periodic, Dirichlet} || throw(ArgumentError(
        "x_boundary must be Periodic() or Dirichlet(), got $x_boundary"))
    d = length(sides)
    (trap isa Tuple && length(trap) == d) ||
        throw(ArgumentError("trap must be a tuple of $d values, got $trap"))
    ω = map(x -> _real_scalar(to_T, x, "trap", true), trap)
    return SeparableLagrangianPDEProblem{d, T, typeof(x_boundary)}(
        tspan, h, sides, c_T, m_T, β_T, ω, x_boundary)
end

# A real scalar other than a `Bool`, converted by `to`, finite after the conversion, and
# non-negative where `nonnegative` is true.
function _real_scalar(to, x, name::String, nonnegative::Bool)
    x isa Bool && throw(ArgumentError("$name must be a real number, not a Bool"))
    x isa Real || throw(ArgumentError("$name must be a real number, got $(typeof(x))"))
    y = to(x)
    if nonnegative
        (isfinite(y) && y ≥ zero(y)) ||
            throw(ArgumentError("$name must be finite and non-negative, got $y"))
    else
        isfinite(y) || throw(ArgumentError("$name must be finite, got $y"))
    end
    return y
end

datatype(::SeparableLagrangianPDEProblem{d, T}) where {d, T} = T
timespan(problem::SeparableLagrangianPDEProblem) = problem.timespan
timestep(problem::SeparableLagrangianPDEProblem) = problem.timestep
xspan(problem::SeparableLagrangianPDEProblem) = problem.xspan
function parameters(problem::SeparableLagrangianPDEProblem)
    (c = problem.c, m = problem.m, β = problem.β, trap = problem.trap)
end
x_boundary(problem::SeparableLagrangianPDEProblem) = problem.x_boundary
