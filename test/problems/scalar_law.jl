# The problem of a scalar Hamiltonian conservation law: its data and grid in three precisions, its
# accessors, a solution made from it, the error of a run against its exact solution, and the refusals
# of its geometry, its data, its density and its exact solution.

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

    @testset "The error against the exact solution, $T" for T in (Float32, Float64)
        u(t, x) = 2 + sinpi(2(x - t))
        function law(solutions; n = 8)
            return ScalarLawProblem(
                wave_density; ics_function = (x, p) -> (; u = u.(T(0), x)),
                solutions, timespan = (T(0), T(1)), timestep = T(1) / 4, xspan = (
                    T(0), T(1)),
                xstep = T(1) / n, params = (; c = T(1)))
        end
        exact(f) = law((; u = f))
        problem = exact((t, x, p) -> u.(t, x))
        # a record of `steps` traces whose state at the time t is f(t, x)
        function record(f; steps = 4)
            solution = GeometricSolution(problem)
            x = collect(xgrid(problem))
            for n in 1:4
                solution.u[n] .= f(solution.t[n], x)
            end
            return (; solution, traces = fill((;), steps))
        end
        same = record((t, x) -> u.(t, x))
        # off by t/2 at the third point, above the solution and below it in turn
        off(t, x) = u.(t, x) .+ (-1)^round(Int, 4t) .* (eachindex(x) .== 3) .* t ./ 2
        @test solution_error(problem, record(off))≈T[1, 2, 3, 4] ./ 8 rtol=16eps(T)
        @test length(solution_error(problem, record(off; steps = 2))) == 2
        @test solution_error(problem, record(off; steps = 0)) == T[]
        for steps in (0, 4)
            @test solution_error(problem, record(off; steps)) isa Vector{T}
        end
        # a step without a trace is not read
        broken = record((t, x) -> t < 0.6 ? off(t, x) : fill(T(NaN), 8); steps = 2)
        @test solution_error(problem, broken)≈T[1, 2] ./ 8 rtol=16eps(T)
        @test solution_error(law(nothing), same) === nothing
        # a zero solution: the error is absolute
        flat = exact((t, x, p) -> zero(x))
        @test solution_error(flat, record((t, x) -> zero(x))) == zeros(T, 4)
        @test solution_error(flat, record((t, x) -> fill(-t, 8))) == T[1, 2, 3, 4] ./ 4
        # the exact solution gets the time, the points and the parameters of the problem
        seen = []
        solution_error(exact((t, x, p) -> (push!(seen, (t, copy(x), p)); u.(t, x))), same)
        @test seen == [(T(n) / 4, collect(xgrid(problem)), (; c = T(1))) for n in 1:4]
        @test all(s -> s[1] isa T && s[2] isa Vector{T}, seen)
        # mutating the grid argument in one step does not corrupt later steps
        mutating = exact((t, x, p) -> (x .= u.(t, x)))
        @test solution_error(mutating, same) == zeros(T, 4)
        for bad in (NaN, Inf, -Inf)
            late = exact((t, x, p) -> t < 0.7 ? u.(t, x) : fill(T(bad), 8))
            @test refuses(() -> solution_error(late, same), ArgumentError,
                r"^solution_error: exact solution at step 3 contains non-finite")
            @test refuses(() -> solution_error(problem, record((t, x) -> fill(T(bad), 8))),
                ArgumentError, r"^solution_error: state at step 1 contains non-finite")
        end
        # both values are finite in T, and their difference is finite only for the smaller ones
        lowest = exact((t, x, p) -> fill(-floatmax(T), length(x)))
        @test refuses(
            () -> solution_error(lowest, record((t, x) -> fill(floatmax(T), 8))), ArgumentError,
            r"^solution_error: error against exact solution at step 1 overflows Float")
        half = exact((t, x, p) -> fill(-floatmax(T) / 2, length(x)))
        @test solution_error(half, record((t, x) -> fill(floatmax(T) / 2, 8))) ==
              fill(floatmax(T), 4)
        @test refuses(() -> solution_error(exact((t, x, p) -> ones(T, 9)), same),
            DimensionMismatch, r"^solution_error: exact solution at step 1 has length 9, expected 8")
        @test refuses(
            () -> solution_error(exact((t, x, p) -> one(T)), same), ArgumentError,
            r"^solution_error: exact solution at step 1 must be an AbstractVector")
        # the time is finite, and the first trace has the index 1
        lost = (; solution = (; t = fill(T(NaN), 4), same.solution.u), same.traces)
        @test refuses(() -> solution_error(problem, lost), ArgumentError,
            r"^solution_error: time at step 1 must be finite")
        shifted = (; same.solution, traces = ZeroBasedVector(same.traces))
        @test refuses(() -> solution_error(problem, shifted), ArgumentError,
            r"^offset arrays are not supported")
        # a run on another grid
        fine = (; solution = GeometricSolution(law(nothing; n = 16)), traces = fill((;), 4))
        @test refuses(() -> solution_error(problem, fine), DimensionMismatch,
            r"^solution_error: state at step 1 has length 16, expected 8")
    end

    @testset "Mixed-precision states and exact solutions" begin
        make(f) = ScalarLawProblem(
            wave_density; ics_function = (x, p) -> (; u = fill(16777216.0f0, length(x))),
            solutions = (; u = f), timespan = (0.0f0, 1.0f0), timestep = 1.0f0,
            xspan = (0.0f0, 1.0f0), xstep = 0.25f0, params = (; c = 1.0f0))
        function single_step(problem, val)
            solution = GeometricSolution(problem)
            solution.u[1] .= val
            return (; solution, traces = [(;)])
        end
        custom_step(u) = (; solution = (; t = [1.0f0], u = [u]), traces = [(;)])
        # Float32(16777217.0) == 16777216f0, so rounding before subtraction would give 0f0
        p64 = make((t, x, p) -> fill(16777217.0, length(x)))
        err64 = @inferred solution_error(p64, single_step(p64, 16777216.0f0))
        @test err64 isa Vector{Float32}
        @test err64 == Float32[1.0f0]
        pint = make((t, x, p) -> fill(16777217, length(x)))
        @test solution_error(pint, single_step(pint, 16777216.0f0)) == Float32[1.0f0]
        psmall = make((t, x, p) -> fill(1.0 + 5e-8, length(x)))
        @test solution_error(psmall, single_step(psmall, 1.0f0)) == Float32[5.0f-8]
        # higher-precision value on either side preserves sub-Float32-ULP differences near 1
        δ = 2.0^-30
        pexact64 = make((t, x, p) -> fill(1.0 + δ, length(x)))
        pexact32 = make((t, x, p) -> fill(1.0f0, length(x)))
        pexact64_one = make((t, x, p) -> fill(1.0, length(x)))
        err_exact_hi = @inferred solution_error(pexact64, custom_step(fill(1.0f0, 4)))
        err_state_hi32 = @inferred solution_error(pexact32, custom_step(fill(1.0 + δ, 4)))
        err_state_hi64 = @inferred solution_error(
            pexact64_one, custom_step(fill(1.0 + δ, 4)))
        @test err_exact_hi == Float32[Float32(δ)]
        @test err_state_hi32 == Float32[Float32(δ)]
        @test err_state_hi64 == Float32[Float32(δ)]
        p16m32 = make((t, x, p) -> fill(16777216.0f0, length(x)))
        @test solution_error(p16m32, custom_step(fill(16777217.0, 4))) == Float32[1.0f0]
        @test solution_error(p16m32, custom_step(fill(16777217, 4))) == Float32[1.0f0]
        # a vector with an abstract element type is compared entry by entry, on either side
        big32 = 16777216.0f0
        for (E, v) in ((Any, 16777217), (Real, 16777217), (Union{Int, Float32}, 16777217),
            (Any, 16777217 // 1), (Any, 16777217.0))
            mixed = E[v, big32, big32, big32]
            pmixed = make((t, x, p) -> mixed)
            @test solution_error(pmixed, single_step(pmixed, big32)) == Float32[1.0f0]
            @test solution_error(p16m32, custom_step(mixed)) == Float32[1.0f0]
            @test solution_error(pmixed, custom_step(mixed)) == Float32[0.0f0]
        end
        # two values of a narrower type than T are compared in T: Float16 holds no 2047.5
        p16 = make((t, x, p) -> fill(Float16(0.5), length(x)))
        @test solution_error(p16, custom_step(fill(Float16(2048), 4))) == Float32[2047.5f0]
        # an error that overflows T is refused, regardless of which side is large
        pover = make((t, x, p) -> fill(1e300, length(x)))
        @test refuses(() -> solution_error(pover, single_step(pover, 1.0f0)),
            ArgumentError,
            r"^solution_error: error against exact solution at step 1 overflows Float32")
        @test refuses(() -> solution_error(pexact32, custom_step(fill(1e300, 4))),
            ArgumentError,
            r"^solution_error: error against exact solution at step 1 overflows Float32")
        @test solution_error(pover, custom_step(fill(1e300, 4))) == Float32[0.0f0]
        # Dual, Bool, Complex and offset vectors from solutions.u are refused
        pdual = make((t, x, p) -> fill(ForwardDiff.Dual(1.0, 1.0), length(x)))
        @test refuses(() -> solution_error(pdual, single_step(pdual, 1.0f0)),
            ArgumentError, r"^solution_error: exact solution at step 1 must not contain Dual")
        panydual = make((t, x, p) -> Any[1.0, ForwardDiff.Dual(1.0, 1.0), 1.0, 1.0])
        @test refuses(() -> solution_error(panydual, single_step(panydual, 1.0f0)),
            ArgumentError, r"^solution_error: exact solution at step 1 must not contain Dual")
        pbool = make((t, x, p) -> fill(true, length(x)))
        @test refuses(() -> solution_error(pbool, single_step(pbool, 1.0f0)),
            ArgumentError, r"^solution_error: Bool entries are not supported")
        pcomplex = make((t, x, p) -> fill(1.0 + 0.0im, length(x)))
        @test refuses(() -> solution_error(pcomplex, single_step(pcomplex, 1.0f0)),
            ArgumentError, r"^solution_error: expected real numeric entries")
        poffset = make((t, x, p) -> ZeroBasedVector(fill(1.0, length(x))))
        @test refuses(() -> solution_error(poffset, single_step(poffset, 1.0f0)),
            ArgumentError, r"^offset arrays are not supported")
        # non-vector, Dual, Bool, Complex and offset custom state vectors are refused
        @test refuses(() -> solution_error(pexact32, custom_step(1.0)),
            ArgumentError, r"^solution_error: state at step 1 must be an AbstractVector")
        @test refuses(
            () -> solution_error(pexact32, custom_step(fill(ForwardDiff.Dual(1.0, 1.0), 4))),
            ArgumentError, r"^solution_error: state at step 1 must not contain Dual")
        @test refuses(
            () -> solution_error(
                pexact32, custom_step(Any[1.0, ForwardDiff.Dual(1.0, 1.0), 1.0, 1.0])),
            ArgumentError, r"^solution_error: state at step 1 must not contain Dual")
        @test refuses(() -> solution_error(pexact32, custom_step(fill(true, 4))),
            ArgumentError, r"^solution_error: Bool entries are not supported")
        @test refuses(() -> solution_error(pexact32, custom_step(fill(1.0 + 0.0im, 4))),
            ArgumentError, r"^solution_error: expected real numeric entries")
        @test refuses(
            () -> solution_error(pexact32, custom_step(ZeroBasedVector(fill(1.0, 4)))),
            ArgumentError, r"^offset arrays are not supported")
    end

    @testset "The keyword solutions" begin
        with(solutions) = ScalarLawProblem(
            wave_density; ics_function = wave_data, solutions,
            timespan = (0.0, 1.0), timestep = 0.1, xspan = (0, 1), xstep = 0.1, params = (;
                c = 2))
        @test scalar_law().solutions === nothing
        # the constructor keeps the value and does not call it
        kept = (; u = (t, x, p) -> error("the constructor calls u"))
        @test with(kept).solutions === kept
        @test isconcretetype(fieldtype(typeof(with(kept)), :solutions))
        # the last two have the entry u, which does not take (t, x, params)
        for bad in (sin, (; v = sin), (sin,), 1, (; u = 1), (; u = sin))
            @test refuses(() -> with(bad), ArgumentError,
                r"^ScalarLawProblem: solutions must be nothing or a named tuple with the entry u")
        end
    end

    @testset "The names" begin
        @test Base.isexported(MultisymplecticIntegrators, :ScalarLawEquation)
        @test Base.isexported(MultisymplecticIntegrators, :ScalarLawProblem)
    end
end
