"""
    ScalarLawEquation{P} <: GeometricEquation

The equation `u_t = −∂ₓ δH/δu` of a scalar Hamiltonian conservation law in one space dimension,
with parameters of type `P`.

The density of the Hamiltonian lives on [`ScalarLawProblem`](@ref); this type supplies the equation
type that `GeometricProblem` requires.
"""
struct ScalarLawEquation{P} <: GeometricEquation{NullInvariants, P, NullPeriodicity} end

periodicity(::ScalarLawEquation) = NullPeriodicity()

"""
    ScalarLawProblem(hamiltonian; ics_function, solutions = nothing, timespan, timestep, xspan,
        xstep, params = (;))

A scalar Hamiltonian conservation law on a period in one space dimension,

```math
u_t = -\\partial_x \\frac{\\delta H}{\\delta u}, \\qquad
H[u] = \\int h(u, u_x, x) \\, dx, \\qquad
\\frac{\\delta H}{\\delta u} = \\frac{\\partial h}{\\partial u} -
\\partial_x \\frac{\\partial h}{\\partial u_x}.
```

`hamiltonian(u, uₓ, x, params)` is the density `h` of the Hamiltonian: a callable of the value `u`,
the slope `uₓ = ∂ₓu`, the point `x` and the parameters, which returns a finite real number. It need
not use every argument.

`ics_function(x, params)` returns the initial data on the vector `x` of grid points, as a named
tuple with the entry `u`, a vector of finite real numbers of the length of `x`. The grid is
periodic: it holds the left end of `xspan` and not the right end. The data and the density are
taken to be periodic on `xspan`. This is not checked.

`solutions` is `nothing` where the problem has no exact solution, and otherwise a named tuple whose
entry `u(t, x, params)` returns the exact solution at the time `t` on the vector `x` of grid points,
for [`solution_error`](@ref). The constructor does not call it, and it does not compare it with the
initial data.

The element type `T` of the problem is that of `timespan`: `Float32`, `Float64`, `BigFloat` or
another concrete float type, and not `Float16`. `timespan`, `timestep`, `xspan`, `xstep` and the
initial data are converted to `T`. `params` is kept as it is given, so a density that is to run in
`Float32` needs parameters that do not widen it.

The constructor calls `ics_function` once. It calls `hamiltonian` once, at the first grid point
with the initial value there and the slope zero. It throws a `DimensionMismatch` for initial data
of another length than the grid, and an `ArgumentError` for every other argument that it refuses.

```julia
problem = ScalarLawProblem((u, uₓ, x, p) -> p.c * u^2 / 2;
    ics_function = (x, p) -> (; u = 1 .+ cospi.(2 .* x) ./ 2), timespan = (0.0, 1.0),
    timestep = 0.1, xspan = (0.0, 1.0), xstep = 1 / 100, params = (; c = 1.0))
```
"""
struct ScalarLawProblem{T <: AbstractFloat, PT, HT, ICT, ST} <:
       GeometricProblem{ScalarLawEquation{PT}, T, T}
    hamiltonian::HT
    params::PT
    ics_function::ICT
    solutions::ST
    ics::Vector{T}
    timespan::NTuple{2, T}
    timestep::T
    xspan::NTuple{2, T}
    xstep::T

    function ScalarLawProblem(
            hamiltonian; ics_function, solutions = nothing, timespan, timestep,
            xspan, xstep, params = (;))
        T = eltype(timespan)
        _, tspan, xsp, h, xh, grid = _validate_ms_geometry(
            T, "ScalarLawProblem", 1, :periodic, timespan, timestep, xspan, xstep)
        ics = _scalar_law_data(T, ics_function(collect(grid), params), length(grid))
        density = hamiltonian(ics[1], zero(T), first(grid), params)
        density isa Bool && throw(ArgumentError(
            "ScalarLawProblem: the density of the Hamiltonian must not return Bool"))
        (density isa Real && !(density isa Dual)) || throw(ArgumentError(
            "ScalarLawProblem: the density of the Hamiltonian must return a real number, " *
            "got $(typeof(density))"))
        isfinite(density) || throw(ArgumentError(
            "ScalarLawProblem: the density of the Hamiltonian must return a finite real number, " *
            "got $density"))
        solutions === nothing ||
            (solutions isa NamedTuple && haskey(solutions, :u) &&
             applicable(solutions.u, first(tspan), collect(grid), params)) ||
            throw(ArgumentError("ScalarLawProblem: solutions must be nothing or a named tuple " *
                                "with the entry u, a function u(t, x, params), " *
                                "got $(typeof(solutions))"))
        return new{
            T, typeof(params), typeof(hamiltonian), typeof(ics_function), typeof(solutions)}(
            hamiltonian, params, ics_function, solutions, ics, tspan, h, xsp, xh)
    end
end

# The entry `u` of the value `data` of an `ics_function` on `n` grid points, as a new vector.
function _scalar_law_data(::Type{T}, data, n::Int) where {T <: AbstractFloat}
    (data isa NamedTuple && haskey(data, :u)) || throw(ArgumentError(
        "ScalarLawProblem: ics_function must return a named tuple with the entry u, " *
        "got $(typeof(data))"))
    u = data.u
    u isa AbstractVector || throw(ArgumentError(
        "ScalarLawProblem: the entry u of ics_function must be a vector, got $(typeof(u))"))
    Base.require_one_based_indexing(u)
    length(u) == n || throw(DimensionMismatch(
        "ScalarLawProblem: the entry u of ics_function has length $(length(u)), expected $n"))
    return vec(_copy_finite_real_matrix(
        T, "ScalarLawProblem", "the entry u of ics_function", reshape(u, n, 1)))
end

"""
    hamiltonian(problem::ScalarLawProblem)

The density `h(u, uₓ, x, params)` of the Hamiltonian of `problem`.
"""
hamiltonian(problem::ScalarLawProblem) = problem.hamiltonian

datatype(::ScalarLawProblem{T}) where {T} = T
timetype(::ScalarLawProblem{T}) where {T} = T
arrtype(::ScalarLawProblem{T}) where {T} = Vector{T}
equation(::ScalarLawProblem{<:Any, PT}) where {PT} = ScalarLawEquation{PT}()
equtype(::ScalarLawProblem{<:Any, PT}) where {PT} = ScalarLawEquation{PT}

timespan(problem::ScalarLawProblem) = problem.timespan
timestep(problem::ScalarLawProblem) = problem.timestep
parameters(problem::ScalarLawProblem) = problem.params
xspan(problem::ScalarLawProblem) = problem.xspan
xstep(problem::ScalarLawProblem) = problem.xstep
components(::ScalarLawProblem) = 1

"""
    xgrid(problem::ScalarLawProblem)

The periodic grid of `problem`: `n = round(Int, Δx / xstep)` equally spaced points from `xspan[1]`,
as a range that ends one cell before `xspan[2]`.
"""
function xgrid(problem::ScalarLawProblem)
    return _ms_xgrid("ScalarLawProblem", problem.xspan, problem.xstep, :periodic)
end

ntime(problem::ScalarLawProblem) = ntimesteps(problem.timespan..., problem.timestep)

periodicity(::ScalarLawProblem) = (u = NullPeriodicity(),)

# `State` copies the data into storage of its own.
function initialstate(problem::ScalarLawProblem)
    return State(problem.timespan[1], (u = AlgebraicVariable(problem.ics),))
end

function initial_conditions(problem::ScalarLawProblem)
    return (t = problem.timespan[1], u = copy(problem.ics))
end

compute_vectorfields!(state, ::ScalarLawProblem) = nothing

function Base.show(io::IO, problem::ScalarLawProblem{T}) where {T}
    print(io, "ScalarLawProblem{$T} on ")
    print(io, "timespan = $(problem.timespan), timestep = $(problem.timestep), ")
    print(io, "xspan = $(problem.xspan), xstep = $(problem.xstep)")
end

function _validate_scalar_law_vector(
        fn::AbstractString, kind::AbstractString, step::Int, raw, n::Int)
    raw isa AbstractVector || throw(ArgumentError(
        "$fn: $kind at step $step must be an AbstractVector, got $(typeof(raw))"))
    Base.require_one_based_indexing(raw)
    R = _audit_raw_eltype(fn, raw)
    length(raw) == n || throw(DimensionMismatch(
        "$fn: $kind at step $step has length $(length(raw)), expected $n"))
    R <: Dual &&
        throw(ArgumentError("$fn: $kind at step $step must not contain Dual entries"))
    for i in 1:n
        v = raw[i]
        v isa Dual &&
            throw(ArgumentError("$fn: $kind at step $step must not contain Dual entries"))
        isfinite(v) ||
            throw(ArgumentError("$fn: $kind at step $step contains non-finite values"))
    end
    return R
end

function _scalar_law_step_error(::Type{T}, ::Type{D}, fn::AbstractString,
        step::Int, u::AbstractVector,
        exact::AbstractVector) where {T <: AbstractFloat, D <: AbstractFloat}
    worst = zero(D)
    for i in eachindex(u, exact)
        worst = max(worst, abs(convert(D, u[i]) - convert(D, exact[i])))
    end
    err = convert(T, worst)
    isfinite(err) || throw(ArgumentError(
        "$fn: error against exact solution at step $step overflows $T"))
    return err
end

"""
    solution_error(problem::ScalarLawProblem{T}, result) -> Union{Vector{T}, Nothing}

The error of every stored step of a run against the exact solution of `problem`, as the largest
absolute deviation over the output grid, and `nothing` where the problem has none.

`result` is what [`integrate`](@ref) returns, or a record with the entries `solution` and `traces`.
There is one value per trace, the first after the first step: a run that ended early gives the
errors of the steps that it stored, and a run without a trace an empty vector. Each value includes
the distance of the solution from the family of the method.

It throws a `DimensionMismatch` where the state or the exact solution has another length than the
grid of `problem`, and an `ArgumentError` where one of them is not a vector of finite real numbers.
"""
function solution_error(problem::ScalarLawProblem{T}, result) where {T}
    problem.solutions === nothing && return nothing
    name = "solution_error"
    x = collect(xgrid(problem))
    npts = length(x)
    Base.require_one_based_indexing(result.traces)
    errors = Vector{T}(undef, length(result.traces))
    for n in eachindex(errors)
        t = _check_ms_diag_time(T, name, result.solution.t[n], n)
        raw_u = result.solution.u[n]
        Ru = _validate_scalar_law_vector(name, "state", n, raw_u, npts)
        raw_exact = problem.solutions.u(t, copy(x), problem.params)
        Re = _validate_scalar_law_vector(name, "exact solution", n, raw_exact, npts)
        D = promote_type(T, float(Ru), float(Re))
        errors[n] = _scalar_law_step_error(T, D, name, n, raw_u, raw_exact)
    end
    return errors
end
