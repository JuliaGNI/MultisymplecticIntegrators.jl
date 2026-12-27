# The problem of a scalar Hamiltonian conservation law: its data and grid in three precisions, its
# accessors, a solution made from it, and the refusals of its geometry, its data and its density.

using ForwardDiff
using GeometricBase
using GeometricEquations
using GeometricSolutions: GeometricSolution
using MultisymplecticIntegrators
using Test

wave_density(u, uₓ, x, p) = p.c * u^2 / 2
wave_data(x, p) = (; u = 1 .+ cospi.(2 .* Float64.(x)) ./ 2)

function scalar_law(density = wave_density; ics_function = wave_data,
        timespan = (0.0, 1.0), timestep = 0.1, xspan = (0, 1), xstep = 1 / 100,
        params = (; c = 2))
    return ScalarLawProblem(
        density; ics_function, timespan, timestep, xspan, xstep, params)
end

# A vector whose first index is 0.
struct ZeroBasedVector{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedVector) = size(v.data)
Base.axes(v::ZeroBasedVector) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedVector, i::Int) = v.data[i + 1]

# The exception of a call, or nothing where it throws none.
function exception(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

# A refusal with its exact exception type and a message that matches the pattern.
function refuses(f, ::Type{E}, pattern::Regex) where {E}
    e = exception(f)
    return e isa E && occursin(pattern, e.msg)
end

@testset "Scalar law" begin
    @testset "The data and the grid, $T" for T in (Float32, Float64, BigFloat)
        problem = scalar_law(; timespan = (T(0), T(1)), timestep = T(1) / 10)
        grid = @inferred xgrid(problem)
        @test problem isa ScalarLawProblem{T}
        @test datatype(problem) === T
        @test timetype(problem) === T
        @test arrtype(problem) === Vector{T}
        @test equtype(problem) === ScalarLawEquation{typeof((; c = 2))}
        @test equation(problem) === ScalarLawEquation{typeof((; c = 2))}()
        @test periodicity(equation(problem)) == NullPeriodicity()
        @test eltype(grid) === T
        @test length(grid) == 100
        @test first(grid) == 0
        @test last(grid) < 1
        @test last(grid) ≈ T(99) / 100
        @test timespan(problem) isa NTuple{2, T}
        @test timespan(problem) == (0, 1)
        @test timestep(problem) == T(1) / 10
        @test xspan(problem) isa NTuple{2, T}
        @test xspan(problem) == (0, 1)
        @test xstep(problem) == T(1 / 100)
        @test xstep(problem) isa T
        @test ntime(problem) == 10
        @test components(problem) == 1
        @test hamiltonian(problem) === wave_density
        @test parameters(problem) === (; c = 2)
        data = initial_conditions(problem)
        @test data.t == 0
        @test data.u isa Vector{T}
        @test length(data.u) == 100
        @test data.u == T.(wave_data(grid, nothing).u)
        @test compute_vectorfields!(initialstate(problem), problem) === nothing
        @test startswith(sprint(show, problem), "ScalarLawProblem{$T}")
    end

    @testset "The calls of the constructor" begin
        data_calls = Any[]
        density_calls = Any[]
        params = (; c = 3)
        ics(x, p) = (push!(data_calls, (x, p)); (; u = 5 .+ x))
        h(u, uₓ, x, p) = (push!(density_calls, (u, uₓ, x, p)); u^2)
        scalar_law(h; ics_function = ics, params, xspan = (2, 3), xstep = 1 / 4,
            timespan = (0.0f0, 1.0f0))
        @test length(data_calls) == 1
        @test data_calls[1][1] isa Vector{Float32}
        @test data_calls[1] == ([2, 2.25, 2.5, 2.75], params)
        @test density_calls == [(7.0f0, 0.0f0, 2.0f0, params)]
        @test all(v -> v isa Float32, density_calls[1][1:3])
        # without the keyword the parameters are empty
        problem = ScalarLawProblem((u, uₓ, x, p) -> u; ics_function = (x, p) -> (; u = x),
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (0, 1), xstep = 0.1)
        @test parameters(problem) === (;)
    end

    @testset "A solution of the problem, $T" for T in (Float32, Float64, BigFloat)
        problem = scalar_law(; timespan = (T(0), T(1)), timestep = T(1) / 10)
        data = copy(initial_conditions(problem).u)
        solution = GeometricSolution(problem)
        @test keys(periodicity(problem)) == (:u,)
        @test hasproperty(solution, :t)
        @test solution.u[0] == data
        @test eltype(solution.u[0]) === T
        @test ntime(solution) == 10
        solution.u[0] .= 7
        @test initial_conditions(problem).u == data
        # every accessor of the data hands out a copy
        initialstate(problem).u .= 7
        initial_conditions(problem).u .= 7
        @test initial_conditions(problem).u == data
    end

    @testset "The problem owns its data" begin
        buffer = collect(1.0:10.0)
        problem = scalar_law(; ics_function = (x, p) -> (; u = buffer), xstep = 1 / 10)
        buffer .= 0
        @test initial_conditions(problem).u == 1:10
    end

    # The first part of the message is of the guard, so no error of Julia passes for it.
    @testset "The refusals of a periodic problem" begin
        @test refuses(() -> scalar_law(; timespan = (0, 1)), ArgumentError,
            r"^ScalarLawProblem: the element type of timespan must be a float, got Int")
        @test refuses(() -> scalar_law(; timespan = (Float16(0), Float16(1))),
            ArgumentError, r"^ScalarLawProblem: Float16 problems are not supported$")
        @test refuses(() -> scalar_law(; timespan = (0, 1.0)), ArgumentError,
            r"^ScalarLawProblem: the element type of timespan must be")
        @test refuses(() -> scalar_law(; timespan = (0.0f0, 1.0)), ArgumentError,
            r"^ScalarLawProblem: the element type of timespan must be concrete")
        @test refuses(() -> scalar_law(; timestep = 0.0), ArgumentError,
            r"^ScalarLawProblem: timestep must be finite and positive, got 0.0$")
        @test refuses(() -> scalar_law(; timestep = NaN), ArgumentError,
            r"^ScalarLawProblem: timestep must be finite and positive, got NaN$")
        @test refuses(() -> scalar_law(; timestep = true), ArgumentError,
            r"^ScalarLawProblem: timestep must not be Bool$")
        @test refuses(() -> scalar_law(; timestep = 1im), ArgumentError,
            r"^ScalarLawProblem: timestep must be a real number")
        @test refuses(() -> scalar_law(; timestep = 2.0), ArgumentError,
            r"^ScalarLawProblem: timespan .* holds no whole step of timestep 2.0$")
        @test refuses(() -> scalar_law(; timestep = 1e-300), ArgumentError,
            r"^ScalarLawProblem: timespan .* holds more steps")
        @test refuses(() -> scalar_law(; xspan = (1, 0)), ArgumentError,
            r"^ScalarLawProblem: xspan must increase")
        @test refuses(() -> scalar_law(; xspan = (0, Inf)), ArgumentError,
            r"^ScalarLawProblem: xspan must be finite")
        @test refuses(() -> scalar_law(; xspan = (0, 1, 2)), ArgumentError,
            r"^ScalarLawProblem: xspan must hold two values")
        @test refuses(() -> scalar_law(; xspan = (false, 1)), ArgumentError,
            r"^ScalarLawProblem: xspan must not contain Bool")
        @test refuses(() -> scalar_law(; xspan = (0, 1im)), ArgumentError,
            r"^ScalarLawProblem: xspan must contain real numbers")
        @test refuses(() -> scalar_law(; xstep = -1.0), ArgumentError,
            r"^ScalarLawProblem: xstep must be finite and positive, got -1.0$")
        @test refuses(() -> scalar_law(; xstep = 1.0), ArgumentError,
            r"^ScalarLawProblem: xstep 1.0 is too large for periodic xspan")
        @test refuses(() -> scalar_law(; xstep = 1e-300), ArgumentError,
            r"^ScalarLawProblem: xstep .* leaves more grid points")
        @test refuses(() -> scalar_law(; xspan = (1, nextfloat(1.0)), xstep = eps() / 4),
            ArgumentError, r"^ScalarLawProblem: periodic grid has zero width cells")
        # two cells are the fewest
        @test length(xgrid(scalar_law(; xstep = 0.5))) == 2
    end

    # The two problem types share the checks of the geometry, and each names itself.
    @testset "The name of the multisymplectic problem in its refusals" begin
        K, L = [0.0 -1.0; 1.0 0.0], [0.0 2.0; -2.0 0.0]
        S(z, p) = sum(abs2, z) / 2
        ics(x, p) = zeros(length(x), 2)
        zero_step = r"^MultisymplecticPDEProblem: timestep must be finite and positive, got 0.0$"
        @test refuses(
            () -> MultisymplecticPDEProblem(K, L, S; ics_function = ics,
                timespan = (0.0, 1.0), timestep = 0.0, xspan = (0, 1), xstep = 0.25),
            ArgumentError, zero_step)
        @test refuses(
            () -> MultisymplecticPDEProblem(K, L, S, (;), 1, :periodic, ics, nothing,
                nothing, zeros(4, 2), (0.0, 1.0), 0.0, (0.0, 1.0), 0.25, nothing),
            ArgumentError, zero_step)
    end

    @testset "The refusals of the data and the density" begin
        with_data(u) = scalar_law(; ics_function = (x, p) -> u, xstep = 1 / 4)
        no_entry = r"^ScalarLawProblem: ics_function must return a named tuple with the entry u"
        @test refuses(() -> with_data((; v = zeros(4))), ArgumentError, no_entry)
        @test refuses(() -> with_data(zeros(4)), ArgumentError, no_entry)
        @test refuses(() -> with_data(nothing), ArgumentError, no_entry)
        no_vector = r"^ScalarLawProblem: the entry u of ics_function must be a vector"
        @test refuses(() -> with_data((; u = 1.0)), ArgumentError, no_vector)
        @test refuses(() -> with_data((; u = zeros(4, 1))), ArgumentError, no_vector)
        for n in (0, 3, 5)
            @test refuses(() -> with_data((; u = zeros(n))), DimensionMismatch,
                r"^ScalarLawProblem: the entry u of ics_function has length \d, expected 4$")
        end
        entry(x) = with_data((; u = [1.0, 2.0, x, 3.0]))
        finite = r"^ScalarLawProblem: the entry u of ics_function must contain only finite"
        @test refuses(() -> entry(NaN), ArgumentError, finite)
        @test refuses(() -> entry(Inf), ArgumentError, finite)
        real_entries = r"^ScalarLawProblem: the entry u of ics_function must contain real"
        @test refuses(() -> entry(ForwardDiff.Dual(1.0, 1.0)), ArgumentError, real_entries)
        @test refuses(() -> entry(1.0im), ArgumentError, real_entries)
        @test refuses(() -> with_data((; u = Any[1.0, 2.0, true, 3.0])), ArgumentError,
            r"^ScalarLawProblem: the entry u of ics_function must not contain Bool")
        # finite in the type of the data, and not in that of the problem
        @test refuses(
            () -> scalar_law(; ics_function = (x, p) -> (; u = fill(1e300, 4)),
                xstep = 1 / 4, timespan = (0.0f0, 1.0f0)), ArgumentError, finite)

        @test refuses(() -> with_data((; u = ZeroBasedVector(ones(4)))), ArgumentError,
            r"^offset arrays are not supported")

        no_real = r"^ScalarLawProblem: the density of the Hamiltonian must return a real number"
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> nothing), ArgumentError, no_real)
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> u + im), ArgumentError, no_real)
        @test refuses(
            () -> scalar_law((u, uₓ, x, p) -> ForwardDiff.Dual(u, one(u))), ArgumentError,
            no_real)
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> true), ArgumentError,
            r"^ScalarLawProblem: the density of the Hamiltonian must not return Bool$")
        no_finite = r"^ScalarLawProblem: the density of the Hamiltonian must return a finite real number"
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> NaN), ArgumentError, no_finite)
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> Inf), ArgumentError, no_finite)
        @test refuses(() -> scalar_law((u, uₓ, x, p) -> -Inf), ArgumentError, no_finite)
    end

    @testset "A density that does not use every argument" begin
        square(u, uₓ, x, p) = u^2 / 2
        variable_speed(u, uₓ, x, p) = x * u^2 / 2
        dispersive(u, uₓ, x, p) = u^3 / 6 - uₓ^2 / 2
        constant(u, uₓ, x, p) = 1
        for h in (square, variable_speed, dispersive, constant)
            @test hamiltonian(scalar_law(h)) === h
        end
        h = hamiltonian(scalar_law(square))
        @test ForwardDiff.derivative(s -> h(0.7, s, 0.3, (;)), 0.2) == 0
        @test ForwardDiff.derivative(x -> h(0.7, 0.2, x, (;)), 0.3) == 0
        h = hamiltonian(scalar_law(constant))
        @test ForwardDiff.derivative(u -> h(u, 0.2, 0.3, (;)), 0.7) == 0
    end

    @testset "The names" begin
        @test Base.isexported(MultisymplecticIntegrators, :ScalarLawEquation)
        @test Base.isexported(MultisymplecticIntegrators, :ScalarLawProblem)
    end
end
