using ForwardDiff
using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
import GeometricSolvers
using JET
using LinearAlgebra: rank, svdvals
using MultisymplecticIntegrators
using Random
using SimpleSplines
using SparseArrays: SparseMatrixCSC, nnz, nonzeros
using Symbolics
using Test

import GeometricEquations: problem
import GeometricIntegratorsBase: GeometricIntegrator, cache, copy_internal_variables!,
                                 current, integrate!, internal, nlsolution, reset!,
                                 solutionstep

include("../helpers/testsetup.jl")
include("../helpers/reference_values.jl")
include("../helpers/weak_initial_condition_reference.jl")

const M = MultisymplecticIntegrators

"""
The bound of a reference comparison of this file, `800 eps(T)`, as the multiple of the Newton
tolerance the oracle records: `newton_tolerance(T, SOLVER_OPTIONS)` is `8 eps(T)`.
"""
reference_tolerance(::Type{T}) where {T} = T(100) * newton_tolerance(T, SOLVER_OPTIONS)

"""The Newton tolerances of the oracle, `SOLVER_OPTIONS`, scaled to `T`."""
function oracle_tolerances(::Type{T}) where {T}
    return (f_abstol = newton_tolerance(T, SOLVER_OPTIONS),
        f_reltol = T(SOLVER_OPTIONS.f_reltol / eps(Float64)) * eps(T))
end

"""
    assert_orders(orders, floor)

The observed orders of a sweep over three meshes, each at least `floor`, so that a scheme which
falls to second order fails. In `Float32` the finest error of these meshes comes within a decade
of the round-off floor, so there the fine pair keeps only `1.9` and the coarse pair, whose errors
are well above round-off, holds `floor`.
"""
function assert_orders(orders::AbstractVector{T}, floor) where {T}
    @test orders[1] ≥ T(floor)
    @test orders[2] ≥ (T === Float64 ? T(floor) : T(1.9))
end

function wave_ansatz(::Type{T}; ncells = (2, 20), degree = 2, n = 3,
        x_boundary = Dirichlet()) where {T}
    return TensorBSplineAnsatz(degree = degree, ncells = ncells,
        xspan = (zero(T), one(T)), n = n, x_boundary = x_boundary)
end

function wave_problem(::Type{T}; timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05)) where {T}
    return Wave.problem(T = T, timespan = timespan, timestep = timestep, xstep = xstep)
end

"""A whole run of one coupling on `Wave` at its default parameters: five steps of `h = 0.05`."""
function wave_run(::Type{T}; coupling = WeakInitialCondition(), x_boundary = Dirichlet(),
        ncells = (2, 20), degree = 2, guess = Continuation(),
        problem = wave_problem(T)) where {T}
    ansatz = wave_ansatz(T; ncells = ncells, degree = degree, x_boundary = x_boundary)
    method = SpaceTimeGalerkin(ansatz, coupling; initial_guess = guess)
    int = GeometricIntegrator(problem, method)
    result = integrate(int)
    # the spline family must converge at every step, under its integrator's own tolerances
    @test all(result.stats.converged)
    return problem, method, int, result
end

"""
The bound of M1 on the largest energy error of its five steps, per precision, with the value this
tree measures beside it: `3.47e-7` in `Float64`, at `degree = (3, 3)` and
`ncells = (2, 5)`, and `4.44e-5` in `Float32`, at `degree = 2` and `ncells = (2, 20)`. Measured on
`arm64-apple-darwin27.0.0` (`apple-m4`), Julia 1.13.3, `--check-bounds=auto`, one BLAS thread; each
bound is about `2.9` times its own measurement.
"""
m1_spline_energy(::Type{Float64}) = 1.0e-6
m1_spline_energy(::Type{Float32}) = 1.3e-4

"""
A `D = 2` problem whose density is the vector density of `VectorWave`, built through the density
protocol of `LagrangianPDEProblem`: the initial, boundary and exact data of `VectorWave.problem`,
and the quartic coupling `β`.
"""
function vector_density_problem(::Type{T}; β = 0.5, timespan = (zero(T), T(0.25)),
        timestep = T(0.05), xstep = T(0.05)) where {T}
    params = VectorWave.default_parameters()
    template = VectorWave.problem(T = T, params = params, timespan = timespan,
        timestep = timestep, xstep = xstep)
    return LagrangianPDEProblem(VectorWave.vector_density(; params = params, β = β);
        D = 2,
        ics_function = template.ics_function,
        bcs_function = template.bcs_function,
        solutions = template.solutions,
        timespan = template.timespan,
        timestep = template.timestep,
        xspan = template.xspan,
        xstep = template.xstep,
        params = params)
end

"""
    multiplier_momentum(problem, method; options...)

The discrete momentum of every step, `J = Σᵣ ωᵣ (u¹ᵣ λ²ᵣ − u²ᵣ λ¹ᵣ)`, over the top trace `u` at the
nodes of the space rule, its weights `ω`, and the top multipliers `λ` there. The `options` go to
the integrator.

The steps are driven one at a time, because every step overwrites the trace and the multipliers the
cache holds.
"""
function multiplier_momentum(problem, method; options...)
    T = datatype(problem)
    int = GeometricIntegrator(problem, method; options...)
    c = cache(int)
    ω = c.ansatz.tabulation.space.weight
    solution = GeometricSolution(problem)
    solstep = solutionstep(int, solution[0])
    momenta = T[]
    for n in 1:ntime(solution)
        reset!(solstep, timesteps(solution)[n])
        integrate!(solstep, int)
        value = zero(T)
        for r in axes(c.coupling.top_values, 1)
            value += ω[r] * (c.trace_u[r, 1] * c.coupling.top_values[r, 2] -
                      c.trace_u[r, 2] * c.coupling.top_values[r, 1])
        end
        push!(momenta, value)
    end
    # the spline family must converge at every step, under its integrator's own tolerances
    @test length(c.converged) == ntime(solution)
    @test all(c.converged)
    return momenta
end

"""One finite difference per unknown of the slab's residual, at the state the cache holds."""
function slab_jacobian(int)
    x = copy(nlsolution(int))
    T = eltype(x)
    b₀ = similar(x)
    b₁ = similar(x)
    p = parameters(problem(int))
    M.residual!(b₀, x, nothing, p, int)
    J = zeros(T, length(x), length(x))
    δ = sqrt(eps(T))
    for k in eachindex(x)
        x[k] += δ
        M.residual!(b₁, x, nothing, p, int)
        x[k] -= δ
        for i in eachindex(x)
            J[i, k] = (b₁[i] - b₀[i]) / δ
        end
    end
    return J
end

"""The allocations of one residual evaluation, after one warm-up call."""
function residual_allocations(b, x, p, int)
    M.residual!(b, x, nothing, p, int)
    return @allocated M.residual!(b, x, nothing, p, int)
end

"""
A `Wave` problem whose exact solution is the travelling pulse `f(x − ct)` of non-zero value at both
ends of `xspan` over the run, so that the boundary data of every slab is inhomogeneous.
"""
function travelling_wave(::Type{T}; timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05)) where {T}
    params = Wave.default_parameters()
    width = T(0.35)
    centre = T(0.5)
    profile(ξ) = exp(-(ξ - centre)^2 / (2 * width^2))
    slope(ξ) = -(ξ - centre) / width^2 * profile(ξ)
    speed(p) = convert(T, p.c)
    exact_u(t, x, p) = profile(x - speed(p) * t)
    exact_v(t, x, p) = -speed(p) * slope(x - speed(p) * t)
    exact_w(t, x, p) = slope(x - speed(p) * t)
    s = (u = field_exact(exact_u, 1), v = field_exact(exact_v, 1),
        w = field_exact(exact_w, 1))
    ics = (x, p) -> field_initial_data(s, x, p, 1, timespan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, (zero(T), one(T)))
    return LagrangianPDEProblem(Wave.density(; params = params); D = 1,
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = timespan,
        timestep = timestep,
        xspan = (zero(T), one(T)),
        xstep = xstep,
        params = params)
end

"""
A `Wave` problem whose exact solution is the plane wave `u(t, x) = x − c t`, which the degree-2
basis represents exactly and whose boundary flux `−c²` is not zero: the data at the two ends of
`xspan` is `−c t` and `1 − c t`, so both boundary rows carry a value that varies over the slab.
"""
function plane_wave(::Type{T}; timespan = (zero(T), T(0.25)), timestep = T(0.05),
        xstep = T(0.05)) where {T}
    params = Wave.default_parameters()
    speed = convert(T, params.c)
    exact_u(t, x, p) = x - speed * t
    exact_v(t, x, p) = zero(x) + zero(t) - speed
    exact_w(t, x, p) = one(x) + zero(t)
    s = (u = field_exact(exact_u, 1), v = field_exact(exact_v, 1),
        w = field_exact(exact_w, 1))
    ics = (x, p) -> field_initial_data(s, x, p, 1, timespan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, (zero(T), one(T)))
    return LagrangianPDEProblem(Wave.density(; params = params); D = 1,
        ics_function = ics,
        bcs_function = bcs,
        solutions = s,
        timespan = timespan,
        timestep = timestep,
        xspan = (zero(T), one(T)),
        xstep = xstep,
        params = params)
end

@testset "Weak multipliers" begin
    @testset "A1a the Dirichlet reference" for T in (Float64, Float32)
        _, _, int, result = wave_run(T)
        reference = WAVE_WEAK_INITIAL_CONDITION.u
        @test length(result.traces) == 5
        @test minimum(cache(int).iterations) ≥ 1
        for n in 1:5
            @test maximum(abs.(result.solution.u[n] .- reference[n, :])) ≤
                  reference_tolerance(T)
        end
        assert_no_upcast(result.solution.u, T)
    end

    @testset "A1b every other boundary condition is refused" for T in (Float64, Float32)
        problem = wave_problem(T)
        # each coupling accepts one condition — the one it needs — and refuses the other five,
        # naming the coupling, the condition it needs and the condition it got
        for (coupling, needed, accepted, refused) in (
            (WeakInitialCondition(), "Dirichlet", Dirichlet(),
            (Free(), Natural(), Neumann(), Periodic(), Robin(1, 1))),
            (WeakInitialAndBoundaryConditions(), "Free", Free(),
            (Dirichlet(), Natural(), Neumann(), Periodic(), Robin(1, 1))))
            @test GeometricIntegrator(problem,
                SpaceTimeGalerkin(wave_ansatz(T; x_boundary = accepted),
                    coupling)) isa GeometricIntegrator
            for b in refused
                err = try
                    GeometricIntegrator(problem,
                        SpaceTimeGalerkin(wave_ansatz(T; x_boundary = b), coupling))
                    nothing
                catch e
                    e
                end
                @test err isa ArgumentError
                @test occursin(string(nameof(typeof(coupling))), err.msg)
                @test occursin(needed, err.msg)
                @test occursin(string(nameof(typeof(b))), err.msg)
            end
        end
    end

    @testset "A1c the momentum carry" for T in (Float64, Float32)
        problem, method, _, _ = wave_run(T)
        solution = GeometricSolution(problem)
        # a bare integrate_step! carries the whole datum, as slab_bottom! fixes it: the first slab
        # enters with the fit of the initial momentum, and the second with the first's top multiplier
        bare = GeometricIntegrator(problem, method)
        cb = cache(bare)
        step = solutionstep(bare, solution[0])
        reset!(step, timesteps(solution)[1])
        M.integrate_step!(current(step), history(step), parameters(step), bare)
        first_top = copy(cb.coupling.top_multiplier)
        @test any(x -> !iszero(x), first_top)
        @test cb.coupling.initial_multiplier != first_top
        reset!(step, timesteps(solution)[2])
        M.integrate_step!(current(step), history(step), parameters(step), bare)
        @test cb.coupling.initial_multiplier == first_top
        @test cb.coupling.initial_multiplier != cb.coupling.top_multiplier
        # the ecosystem's hook fills the step's internal state and leaves the datum alone
        copy_internal_variables!(step, cb)
        @test internal(step).top_multiplier == cb.coupling.top_multiplier
        @test cb.coupling.initial_multiplier == first_top
        # through integrate: a run of five slabs driven four steps has solved the top multiplier a
        # whole four-slab run hands out, and its fifth slab enters with that multiplier
        four_int = GeometricIntegrator(
            wave_problem(T; timespan = (zero(T), T(0.2))), method)
        four = integrate(four_int)
        @test all(four.stats.converged)
        @test any(x -> !iszero(x), cache(four_int).coupling.top_multiplier)
        five_int = GeometricIntegrator(problem, method)
        five_step = solutionstep(five_int, solution[0])
        for n in 1:4
            reset!(five_step, timesteps(solution)[n])
            integrate!(five_step, five_int)
        end
        @test cache(five_int).coupling.top_multiplier ==
              cache(four_int).coupling.top_multiplier
        reset!(five_step, timesteps(solution)[5])
        integrate!(five_step, five_int)
        @test cache(five_int).coupling.initial_multiplier ==
              cache(four_int).coupling.top_multiplier
        # a run driven through integrate! records each step's convergence in the cache
        @test length(cache(five_int).converged) == 5
        @test all(cache(five_int).converged)
    end

    @testset "A1d the rank of the first slab" for T in (Float64, Float32)
        # the rank tolerance is the one the coupled layout leaves measurable in each precision
        rank_tolerance = T === Float64 ? T(1e-10) : eps(T) / 16
        problem = wave_problem(T; timespan = (zero(T), T(0.05)))
        method = SpaceTimeGalerkin(wave_ansatz(T),
            WeakInitialCondition(multiplier_basis = :bspline))
        int = GeometricIntegrator(problem, method)
        @test all(integrate(int).stats.converged)
        unknown = length(cache(int).x)
        jacobian = slab_jacobian(int)
        σ = svdvals(jacobian)
        @info "A1d the rank of the Dirichlet slab" T unknown smallest=σ[end] relative=σ[end]/σ[1]
        @test rank(jacobian; rtol = rank_tolerance) == unknown
        # the same measurement for the coupling that imposes the boundary conditions; its λ basis
        # has lost the two corner functions, which is the repair of §Audit 2.8's rank deficiency
        full = SpaceTimeGalerkin(wave_ansatz(T; x_boundary = Free()),
            WeakInitialAndBoundaryConditions())
        full_int = GeometricIntegrator(problem, full)
        @test all(integrate(full_int).stats.converged)
        full_unknown = length(cache(full_int).x)
        full_jacobian = slab_jacobian(full_int)
        full_σ = svdvals(full_jacobian)
        @info "A1d the rank of the free slab" T unknown=full_unknown smallest=full_σ[end] relative=full_σ[end]/full_σ[1]
        @test full_unknown == 116
        @test rank(full_jacobian; rtol = rank_tolerance) == full_unknown
    end

    @testset "A1e a problem without an exact solution" for T in (Float64, Float32)
        template = wave_problem(T; timespan = (zero(T), T(0.1)))
        bare = LagrangianPDEProblem(template.density; D = 1,
            ics_function = template.ics_function,
            bcs_function = template.bcs_function,
            timespan = template.timespan, timestep = template.timestep,
            xspan = template.xspan, xstep = template.xstep,
            params = parameters(template))
        @test bare.solutions === nothing
        method = SpaceTimeGalerkin(wave_ansatz(T), WeakInitialCondition())
        with_solution = integrate(template, method)
        without = integrate(bare, method)
        @test all(with_solution.stats.converged)
        @test all(without.stats.converged)
        @test without.solution.u == with_solution.solution.u
        assert_no_upcast(without.solution.u, T)
    end

    @testset "A1f the nonlinear problem" for T in (Float64, Float32)
        errors = T[]
        for cells in (2, 4, 8)
            problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.15)),
                timestep = T(0.05), xstep = T(0.05))
            ansatz = wave_ansatz(T; ncells = (2, cells), x_boundary = Free())
            method = SpaceTimeGalerkin(ansatz,
                WeakInitialAndBoundaryConditions(multiplier_basis = :bspline))
            int = GeometricIntegrator(problem, method)
            result = integrate(int)
            c = cache(int)
            @test length(result.traces) == 3
            @test length(c.iterations) == 3
            @test all(result.stats.converged)
            @test result.stats.residuals == c.residuals
            assert_no_upcast(result.solution.u, T)
            exact = problem.solutions.u(problem.timespan[2], collect(xgrid(problem)),
                parameters(problem))
            push!(errors, maximum(abs.(result.solution.u[end] .- exact)))
        end
        orders = [log2(errors[i] / errors[i + 1]) for i in 1:2]
        @info "A1f the observed order" errors=errors orders=orders
        # sine-Gordon at these meshes observes about 3.1 in both precisions
        assert_orders(orders, 2.8)
    end

    @testset "A2a the plane wave" for T in (Float64, Float32)
        problem = plane_wave(T)
        method = SpaceTimeGalerkin(wave_ansatz(T; x_boundary = Free()),
            WeakInitialAndBoundaryConditions())
        int = GeometricIntegrator(problem, method)
        result = integrate(int)
        p = parameters(problem)
        @test length(result.traces) == 5
        @test all(result.stats.converged)
        for n in 1:5
            exact = problem.solutions.u(timesteps(result.solution)[n],
                collect(xgrid(problem)), p)
            @test maximum(abs.(result.solution.u[n] .- exact)) ≤ reference_tolerance(T)
        end
        assert_no_upcast(result.solution.u, T)
    end

    @testset "A2b the multiplier counts" for T in (Float64, Float32)
        problem = wave_problem(T)
        ansatz = wave_ansatz(T; x_boundary = Free())
        nx = M.nspace_functions(ansatz)
        nt = M.ntime_functions(ansatz)
        nλ, nμ = nx - 2, nt
        for basis in (:bspline, :lagrange)
            coupling = WeakInitialAndBoundaryConditions(multiplier_basis = basis)
            c = cache(GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, coupling)))
            @test M.coupling(c.coupling) === coupling
            @test size(c.coupling.initial_multiplier, 1) == nλ
            @test size(c.coupling.boundary_basis, 1) == nμ
            @test length(c.coupling.initial_multiplier) +
                  length(c.coupling.boundary_multiplier) ==
                  (nλ + 2 * nμ) * components(problem)
            # the two functions that leave the bottom surface's basis are the corners, and the two
            # ends of xspan keep the whole time basis
            @test setdiff(collect(1:nx), M.space_multiplier_indices(coupling, ansatz)) ==
                  [1, nx]
            @test M.boundary_multiplier_indices(coupling, ansatz) == collect(1:nt)
        end
        # the coupling that imposes the initial condition alone keeps the whole space basis
        @test M.space_multiplier_indices(WeakInitialCondition(), wave_ansatz(T)) ==
              collect(1:M.nspace_functions(wave_ansatz(T)))
        # and its block, built through the seam, holds that basis and no boundary multiplier
        initial = WeakInitialCondition()
        c = cache(GeometricIntegrator(problem, SpaceTimeGalerkin(wave_ansatz(T), initial)))
        @test M.coupling(c.coupling) === initial
        @test size(c.coupling.initial_multiplier, 1) == M.nspace_functions(wave_ansatz(T))
        @test isempty(c.coupling.boundary_multiplier)
        @test length(c.coupling.initial_multiplier) ==
              M.nspace_functions(wave_ansatz(T)) * components(problem)
        # the multiplier set is fixed: the coupling takes no stride
        @test_throws MethodError WeakInitialAndBoundaryConditions(stride = 2)
        @test_throws ArgumentError WeakInitialCondition(multiplier_basis = :BSplineDirichlet)
        @test_throws ArgumentError WeakInitialAndBoundaryConditions(multiplier_basis = :Lagrange)
    end

    @testset "A3a the two bases agree as the mesh refines" for T in (Float64, Float32)
        errors = Dict{Symbol, Vector{T}}()
        solutions = Dict{Symbol, Vector{T}}()
        tables = Dict{Symbol, Matrix{T}}()
        for basis in (:bspline, :lagrange)
            errors[basis] = T[]
            for cells in (5, 10, 20)
                problem = wave_problem(T; timestep = T(0.25 / (2 * cells / 5)),
                    xstep = one(T) / cells)
                coupling = WeakInitialAndBoundaryConditions(multiplier_basis = basis)
                # two iterations: the slab is linear, and the default stops it after one, whose
                # Float32 iterate leaves the fine pair at order 1.819 (K108 in KNOWN_ISSUES.md)
                int = GeometricIntegrator(problem,
                    SpaceTimeGalerkin(
                        wave_ansatz(T; ncells = (2, cells), x_boundary = Free()),
                        coupling); min_iterations = 2)
                result = integrate(int)
                @test all(result.stats.converged)
                exact = problem.solutions.u(problem.timespan[2], collect(xgrid(problem)),
                    parameters(problem))
                push!(errors[basis], maximum(abs.(result.solution.u[end] .- exact)))
                # the run's own solution and the table it was assembled in; the finest one stays
                solutions[basis] = copy(result.solution.u[end])
                tables[basis] = copy(cache(int).coupling.multiplier_basis)
                assert_no_upcast(result.solution.u, T)
            end
        end
        orders = map(basis -> [log2(errors[basis][i] / errors[basis][i + 1]) for i in 1:2],
            (:bspline, :lagrange))
        @info "A3a the observed orders" T errors=errors orders=orders
        assert_orders(orders[1], 3.5)
        assert_orders(orders[2], 3.5)
        # the two bases span one space in different functions: the tables differ, and the two runs
        # are the solution of that one space to round-off
        @test size(tables[:bspline]) == size(tables[:lagrange])
        @test tables[:bspline] != tables[:lagrange]
        @test maximum(abs.(solutions[:bspline] .- solutions[:lagrange])) ≤
              reference_tolerance(T)
    end

    @testset "A4a the guess lives in the guess" for T in (Float64, Float32)
        problem, _, int, _ = wave_run(T; coupling = WeakInitialAndBoundaryConditions(),
            x_boundary = Free())
        c = cache(int)
        b₁ = similar(c.x)
        b₂ = similar(c.x)
        p = parameters(problem)
        M.residual!(b₁, c.x, nothing, p, int)
        M.residual!(b₂, c.x, nothing, p, int)
        @test b₁ == b₂
    end

    @testset "A5a the residual allocates nothing" for T in (Float64, Float32)
        problem, _, int, _ = wave_run(T; coupling = WeakInitialAndBoundaryConditions(),
            x_boundary = Free())
        c = cache(int)
        b = similar(c.x)
        p = parameters(problem)
        @test residual_allocations(b, c.x, p, int) == 0
        @test hasproperty(c.coupling, :projection)
        @test size(c.coupling.projection, 1) == size(c.coupling.initial_multiplier, 1)
    end

    @testset "A6a a travelling wave with non-zero boundary values" for T in (Float64, Float32)
        errors = T[]
        for cells in (4, 8, 16)
            problem = travelling_wave(T; timestep = T(0.25 / (2 * cells ÷ 4)),
                xstep = one(T) / cells)
            result = integrate(problem,
                SpaceTimeGalerkin(wave_ansatz(T; ncells = (2, cells), x_boundary = Free()),
                    WeakInitialAndBoundaryConditions()))
            @test all(result.stats.converged)
            exact = problem.solutions.u(problem.timespan[2], collect(xgrid(problem)),
                parameters(problem))
            push!(errors, maximum(abs.(result.solution.u[end] .- exact)))
            assert_no_upcast(result.solution.u, T)
        end
        orders = [log2(errors[i] / errors[i + 1]) for i in 1:2]
        @info "A6a the observed order" T errors=errors orders=orders
        assert_orders(orders, 3.5)
        @test errors[end] < T(1e-4)
    end

    @testset "A7a the two components and the discrete momentum" for T in (Float64, Float32)
        problem = vector_density_problem(T; β = T(0.5), timespan = (zero(T), T(2.5)))
        ansatz = wave_ansatz(T; ncells = (1, 20), x_boundary = Free())
        method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
        # at the oracle's tolerances: `f_reltol = √eps(T)` accepts an early `Float32` iterate,
        # whose momentum drifts by `2.9e-4`
        momenta = multiplier_momentum(problem, method; oracle_tolerances(T)...)
        @test length(momenta) == 50
        @test maximum(abs.(momenta .- momenta[1])) ≤ reference_tolerance(T)
        int = GeometricIntegrator(problem, method)
        result = integrate(int)
        # the spline family must converge at every step, under its integrator's own tolerances
        @test all(result.stats.converged)
        assert_no_upcast(result.solution.u, T)
        c = cache(int)
        @test c.coupling.top_multiplier[:, 1] != c.coupling.top_multiplier[:, 2]
        @test any(x -> !iszero(x), c.coupling.top_values[:, 1])
    end

    @testset "A8a the two precisions and the record" begin
        @test :WeakInitialCondition in names(MultisymplecticIntegrators)
        @test :WeakInitialAndBoundaryConditions in names(MultisymplecticIntegrators)
        # the signature is the docstring's first line, before the prose
        for name in (:WeakInitialCondition, :WeakInitialAndBoundaryConditions)
            binding = Base.Docs.Binding(MultisymplecticIntegrators, name)
            documented = join(Base.Docs.docstr(binding).text)
            first_line = strip(first(filter(!isempty, split(documented, '\n'))))
            @test startswith(first_line, string(name))
            @test occursin("<: SlabCoupling", first_line)
        end
        # the state a step carries between slabs is of the problem's element type as well
        for T in (Float64, Float32)
            problem, _, int, _ = wave_run(T)
            solstep = solutionstep(int, GeometricSolution(problem)[0])
            copy_internal_variables!(solstep, cache(int))
            assert_no_upcast(internal(solstep).top_multiplier, T)
        end
    end

    @testset "the coupling's buffers hold each rule's own length" for T in (Float64, Float32)
        problem = wave_problem(T; timespan = (zero(T), T(0.1)))
        for ncells in ((2, 1), (1, 2))
            int = GeometricIntegrator(problem,
                SpaceTimeGalerkin(wave_ansatz(T; ncells = ncells, x_boundary = Free()),
                    WeakInitialAndBoundaryConditions()))
            c = cache(int)
            qt = length(c.ansatz.tabulation.time.node)
            qx = length(c.ansatz.tabulation.space.node)
            @test qt != qx
            @test size(c.coupling.traces.x_u, 1) == qx
            @test size(c.coupling.traces.t_u, 1) == qt
            result = integrate(int)
            @test length(result.traces) == 2
            @test all(result.stats.converged)
            @test all(>(0), c.iterations)
            @test any(x -> !iszero(x), c.coupling.top_values)
        end
    end

    @testset "the side data of every component reaches the slab" for T in (Float64, Float32)
        # Entry `[rt, d]` of the boundary target is component `d`'s value at the left end at the
        # node's time, and `[qt + rt, d]` its value at the right end. The span leaves out the two
        # ends of `sin(πx/l)`, and the two components of `VectorWave` differ, so a target filled
        # from component 1 for every component is not the closed form. The span is not symmetric
        # about the middle of the domain, so the field differs at its two ends, and a target
        # filled with the right end's data at the left end is not the closed form either.
        a, b = T(0.1), T(0.7)
        problem = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xspan = (a, b), xstep = (b - a) / 8)
        ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 4), xspan = (a, b), n = 3,
            x_boundary = Free())
        int = GeometricIntegrator(problem,
            SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions()))
        c = cache(int)
        solstep = solutionstep(int, GeometricSolution(problem)[0])
        M.slab_bottom!(c, c.coupling, problem, ansatz, solstep)
        tq, target = c.ansatz.tabulation.time, c.coupling.work.boundary_target
        qt, h, params = length(tq.node), timestep(problem), problem.params
        # The first slab ends at the initial time, so it starts one step before it: the time comes
        # from the problem, and not from the start-time function this test does not check.
        t₀ = timespan(problem)[1] - h
        for rt in 1:qt
            t = t₀ + h * tq.node[rt]
            for d in 1:2
                @test target[rt, d] ≈ Wave.solution_u(t, a,
                    VectorWave.component_parameters(params, d))
                @test target[qt + rt, d] ≈ Wave.solution_u(t, b,
                    VectorWave.component_parameters(params, d))
                # the two ends are separated far beyond the tolerance of the two checks above
                @test abs(target[rt, d] - target[qt + rt, d]) >
                      100 * sqrt(eps(T)) * max(abs(target[rt, d]), abs(target[qt + rt, d]))
            end
        end
        @test target[1, 1] != target[1, 2]
    end

    @testset "R2 multiplier structure, projection, and index bijection" for T in (Float64, Float32)
        @test fieldcount(M.MultiplierData) ≤ 12
        @test length(methods(M.flux_load!)) == 1
        @test !isdefined(M, :nodal_fit)
        # Weighted L²(xw) projection orthogonality under both multiplier couplings
        for (coupling, xb) in ((WeakInitialCondition(), Dirichlet()),
            (WeakInitialAndBoundaryConditions(), Free()))
            ansatz = wave_ansatz(T; ncells = (2, 6), degree = 2, n = 4, x_boundary = xb)
            problem = wave_problem(T; timespan = (zero(T), T(0.05)))
            int = GeometricIntegrator(problem, SpaceTimeGalerkin(ansatz, coupling))
            c = cache(int)
            xq = c.ansatz.tabulation.space
            Λ = c.coupling.multiplier_basis
            Π = c.coupling.projection
            @test maximum(abs.(Π .- M.least_squares(Λ, xq.weight))) ≤ 16 * eps(T)
            p = T[sin(3 * T(π) * x) + T(0.4) * cos(5 * T(π) * x) for x in xq.node]
            coeffs = Π * p
            residual = p .- transpose(Λ) * coeffs
            orth = Λ * (xq.weight .* residual)
            @test maximum(abs, orth) ≤ 64 * eps(T)
            # An unweighted nodal fit on a rectangular rule (n = 4 > degree + 1 = 3) leaves a
            # non-zero L²(xw)-weighted residual against the basis
            unweighted = transpose(Λ) \ p
            unweighted_orth = Λ * (xq.weight .* (p .- transpose(Λ) * unweighted))
            @test maximum(abs, unweighted_orth) > 1000 * eps(T)
        end
        # multiplier_index bijection and cached bottom_load on a 2-component slab with nλ != nμ
        prob2 = vector_density_problem(T; β = T(0.5), timespan = (zero(T), T(0.05)))
        ansatz2 = wave_ansatz(T; ncells = (2, 6), x_boundary = Free())
        int2 = GeometricIntegrator(prob2,
            SpaceTimeGalerkin(ansatz2, WeakInitialAndBoundaryConditions()))
        c2 = cache(int2)
        D = 2
        nλ = size(c2.coupling.initial_multiplier, 1)
        nμ = size(c2.coupling.boundary_basis, 1)
        @test nλ != nμ
        nmult = M.multiplier_unknowns(c2.coupling)
        nfree = length(c2.x) - nmult
        seen = Int[]
        for d in 1:D, i in 1:nλ

            push!(seen, M.multiplier_index(c2, :top, d, i))
        end
        for edge in (:left, :right), d in 1:D, i in 1:nμ
            push!(seen, M.multiplier_index(c2, edge, d, i))
        end
        @test seen == collect((nfree + 1):length(c2.x))
        @test_throws ArgumentError M.multiplier_index(c2, :bottom, 1, 1)
        @test WeakInitialCondition(; basis = :lagrange) ==
              WeakInitialCondition(; multiplier_basis = :lagrange)
        @test WeakInitialAndBoundaryConditions(; basis = :lagrange) ==
              WeakInitialAndBoundaryConditions(; multiplier_basis = :lagrange)
        sol = GeometricSolution(prob2)
        sstep = solutionstep(int2, sol[0])
        M.slab_bottom!(c2, c2.coupling, prob2, ansatz2, sstep)
        expected_load = zeros(T, size(c2.ansatz.coeffs, 2), D)
        xq2 = c2.ansatz.tabulation.space
        for d in 1:D
            vals = transpose(c2.coupling.multiplier_basis) *
                   c2.coupling.initial_multiplier[:, d]
            expected_load[:, d] = transpose(c2.ansatz.trace.value) * (xq2.weight .* vals)
        end
        @test maximum(abs.(c2.coupling.bottom_load .- expected_load)) ≤ 32 * eps(T)
        x2 = copy(c2.x)
        b_before = zeros(T, length(x2))
        b_after = zeros(T, length(x2))
        M.residual!(b_before, x2, sstep, parameters(prob2), int2)
        c2.coupling.initial_multiplier .+= T(100)
        M.residual!(b_after, x2, sstep, parameters(prob2), int2)
        @test b_after == b_before
    end

    @testset "M1 the free-boundary spline under WeakInitialAndBoundaryConditions" for T in (
        Float64, Float32)
        # the coupling and an exact-solution guess on the basis whose ends the coupling's boundary
        # rows carry, converging at every step and reaching the energy error a second-order scheme
        # gives at this `h`. In `Float64` it runs at `degree = (3, 3)` and `ncells = (2, 5)`; in
        # `Float32` those settings do not converge —
        # steps 2 to 5 stop at `1.08e-6 … 1.42e-6`, the round-off floor of that solve, against a
        # tolerance of `9.73e-7 … 9.79e-7` measured on `arm64-apple-darwin27.0.0` at Julia 1.13.3 —
        # so `Float32` keeps the coarser basis it solves.
        degree, ncells = T === Float64 ? ((3, 3), (2, 5)) : (2, (2, 20))
        spline_problem, spline_method, _, spline_result = wave_run(T;
            coupling = WeakInitialAndBoundaryConditions(), x_boundary = Free(),
            guess = FitTo(ExactSolution()), degree = degree, ncells = ncells)
        @test all(spline_result.stats.converged)
        @test maximum(energy_error(spline_problem, spline_method, spline_result.traces)) <
              m1_spline_energy(T)
    end

    @testset "precomputed lambda_bottom, split end_coefficients!, and zero-allocation residual!, $T" for T in (
        Float64, Float32)
        allocations(f::F, a...) where {F} = (f(a...); @allocated f(a...))
        prob = wave_problem(T; timespan = (zero(T), T(0.15)))

        # 1. TensorBSpline: end_coefficients! in coupling_term! leaves left_slopes / right_slopes
        #    untouched, while coupling_guess! updates them; warm residual! allocates 0 B.
        a_bs = wave_ansatz(T; ncells = (2, 5), x_boundary = Free())
        int_bs = GeometricIntegrator(prob, SpaceTimeGalerkin(a_bs, WeakInitialAndBoundaryConditions()))
        c_bs = cache(int_bs)
        sol = GeometricSolution(prob)
        ss_bs = solutionstep(int_bs, sol[0])
        reset!(ss_bs, timesteps(sol)[1])
        M.slab_bottom!(c_bs, c_bs.coupling, prob, a_bs, current(ss_bs))
        fill!(c_bs.coupling.work.left_slopes, T(42))
        fill!(c_bs.coupling.work.right_slopes, T(-42))
        x_bs = copy(nlsolution(c_bs))
        b_bs = similar(x_bs)
        M.residual!(b_bs, x_bs, nothing, parameters(prob), int_bs)
        @test all(==(T(42)), c_bs.coupling.work.left_slopes)
        @test all(==(T(-42)), c_bs.coupling.work.right_slopes)
        if Base.JLOptions().check_bounds != 1
            # skipped where a run forces --check-bounds=yes
            @test allocations(collect, x_bs) > 0
            @test allocations(M.residual!, b_bs, x_bs, nothing, parameters(prob), int_bs) ==
                  0
        end
        # coupling_guess! DOES compute left_slopes / right_slopes
        M.coupling_guess!(c_bs.coupling, c_bs, a_bs, prob, current(ss_bs))
        @test !all(==(T(42)), c_bs.coupling.work.left_slopes)

        # 2. SymbolicAnsatz: precomputed lambda_bottom refreshes on step 2+ and Dual copy works
        @variables τ ξ q[1:2]
        a_sym = SymbolicAnsatz(q[1] * sin(q[2] * ξ - τ), τ, ξ, collect(q);
            xspan = (zero(T), one(T)), start = T[1, 1], degree = 2, ncells = (2, 4))
        int_sym = GeometricIntegrator(prob, SpaceTimeGalerkin(a_sym, WeakInitialAndBoundaryConditions()))
        c_sym = cache(int_sym)
        ss_sym = solutionstep(int_sym, sol[0])
        reset!(ss_sym, timesteps(sol)[1])
        M.slab_bottom!(c_sym, c_sym.coupling, prob, a_sym, current(ss_sym))
        x_sym = copy(nlsolution(c_sym))
        b_sym = similar(x_sym)
        if Base.JLOptions().check_bounds != 1
            # skipped where a run forces --check-bounds=yes
            @test allocations(
                M.residual!, b_sym, x_sym, nothing, parameters(prob), int_sym) == 0
        end
        # Run step 1, then step 2: step 2's residual must use step 1's top_multiplier, not step 0's
        M.integrate_step!(current(ss_sym), history(ss_sym), parameters(ss_sym), int_sym)
        step1_top = copy(c_sym.coupling.top_multiplier)
        step0_init = copy(c_sym.coupling.initial_multiplier)
        @test maximum(abs, step1_top .- step0_init) > T(1e-3)
        reset!(ss_sym, timesteps(sol)[2])
        M.slab_bottom!(c_sym, c_sym.coupling, prob, a_sym, current(ss_sym))
        @test c_sym.coupling.initial_multiplier == step1_top
        # Verify residual! at step 2 matches exact formula with step1_top (and NOT step0_init)
        rng = Xoshiro(20261221)
        θ_sym = T[0.5 * (2 * rand(rng) - 1) for _ in 1:length(x_sym)]
        b_step2 = zeros(T, length(θ_sym))
        M.residual!(b_step2, θ_sym, nothing, parameters(prob), int_sym)
        # Mutating initial_multiplier after slab_bottom! must NOT change residual! (reads cached lambda_bottom)
        saved_init = copy(c_sym.coupling.initial_multiplier)
        c_sym.coupling.initial_multiplier .+= T(100)
        b_mut = zeros(T, length(θ_sym))
        M.residual!(b_mut, θ_sym, nothing, parameters(prob), int_sym)
        @test b_mut == b_step2
        c_sym.coupling.initial_multiplier .= saved_init
        # Independent check of the bottom multiplier load contribution on parameter row 1
        s_sym = c_sym.ansatz
        xq = s_sym.tabulation.space
        expected_lb = transpose(c_sym.coupling.multiplier_basis) * step1_top
        stale_lb = transpose(c_sym.coupling.multiplier_basis) * step0_init
        # Compare residual difference against replacing lambda_bottom with stale step-0 values
        Δ_expected = [sum(xq.weight[r] * (expected_lb[r, 1] - stale_lb[r, 1]) *
                          s_sym.bottom_J[r, 1, i]
                      for r in 1:M.nquadrature(xq)) for i in 1:a_sym.num_params]
        # a cache that kept the stale bottom multiplier would give a difference of 0, which the
        # check below must reject: Δ exceeds its pass bound
        @test maximum(abs, Δ_expected) > 32 * eps(T) * max(one(T), maximum(abs, Δ_expected))
        # Re-evaluate via oracle or direct recomputation using step1_top
        int_sym_ref = GeometricIntegrator(prob,
            SpaceTimeGalerkin(a_sym, WeakInitialAndBoundaryConditions()))
        c_ref = cache(int_sym_ref)
        c_ref.steps = 1
        c_ref.trace_u .= c_sym.trace_u
        c_ref.coupling.top_multiplier .= step1_top
        M.slab_bottom!(c_ref, c_ref.coupling, prob, a_sym, current(ss_sym))
        b_ref = zeros(T, length(θ_sym))
        M.residual!(b_ref, θ_sym, nothing, parameters(prob), int_sym_ref)
        @test b_step2 == b_ref
        # Direct check of parameter rows using step1_top vs step0_init: compute residual with
        # step0_init installed via slab_bottom! on a step-1 cache
        int_sym_stale = GeometricIntegrator(prob,
            SpaceTimeGalerkin(a_sym, WeakInitialAndBoundaryConditions()))
        c_stale = cache(int_sym_stale)
        c_stale.steps = 1
        c_stale.trace_u .= c_sym.trace_u
        c_stale.coupling.top_multiplier .= step0_init
        M.slab_bottom!(c_stale, c_stale.coupling, prob, a_sym, current(ss_sym))
        b_stale = zeros(T, length(θ_sym))
        M.residual!(b_stale, θ_sym, nothing, parameters(prob), int_sym_stale)
        # The two residuals differ only in the bottom term of each parameter row's running sum
        # of the 2(qx + qt) surface loads. Their difference then misses Δ (summed here in another
        # order) by ≤ 2(qx + qt) eps of the loads plus one rounding of each row. That bound needs
        # the loads' size, which the test does not compute; the difference measures ≤ 4 eps of
        # max(1, |Δ|) in both precisions, and the literal keeps a margin of 8 over it.
        @test maximum(abs, (b_step2[1:a_sym.num_params] .- b_stale[1:a_sym.num_params]) .-
                           Δ_expected) ≤
              32 * eps(T) * max(one(T), maximum(abs, Δ_expected))
        # ForwardDiff Jacobian at step 2 agrees with finite differences (Dual cache copies lambda_bottom)
        J_sym_ad = ForwardDiff.jacobian(
            z -> begin
                out = similar(z)
                M.residual!(out, z, nothing, parameters(prob), int_sym)
                out
            end, θ_sym)
        δ_fd = cbrt(eps(T))
        J_sym_fd = zeros(T, length(θ_sym), length(θ_sym))
        fp = zeros(T, length(θ_sym))
        fm = zeros(T, length(θ_sym))
        z_tmp = copy(θ_sym)
        for k in eachindex(θ_sym)
            z_tmp[k] = θ_sym[k] + δ_fd
            M.residual!(fp, z_tmp, nothing, parameters(prob), int_sym)
            z_tmp[k] = θ_sym[k] - δ_fd
            M.residual!(fm, z_tmp, nothing, parameters(prob), int_sym)
            J_sym_fd[:, k] .= (fp .- fm) ./ (2 * δ_fd)
            z_tmp[k] = θ_sym[k]
        end
        # central differences with the step δ_fd: truncation O(δ_fd²), rounding O(eps/δ_fd)
        @test maximum(abs, J_sym_ad .- J_sym_fd) ≤
              10 * (δ_fd^2 + eps(T) / δ_fd) * maximum(abs, J_sym_ad)
    end

    @testset "precomputed sparse coupling operators and projected targets" begin
        allocations(f::F, a...) where {F} = (f(a...); @allocated f(a...))
        @test fieldcount(M.MultiplierData) ≤ 12

        # 1. Sparsity scaling O(nx) for BSplineMultiplier at nx = 40 and nx = 160
        nnz_counts = Int[]
        for (nc_x, xb, coup) in ((38, Free(), WeakInitialAndBoundaryConditions()),
            (158, Free(), WeakInitialAndBoundaryConditions()),
            (160, Dirichlet(), WeakInitialCondition()))
            p_sc = Wave.problem(T = Float64, timespan = (0.0, 0.1), timestep = 0.05,
                xstep = 1.0 / 16)
            a_sc = TensorBSplineAnsatz(degree = 2, ncells = (2, nc_x),
                xspan = (0.0, 1.0), x_boundary = xb)
            int_sc = GeometricIntegrator(p_sc, SpaceTimeGalerkin(a_sc, coup))
            w_sc = cache(int_sc).coupling.work
            @test w_sc.space_coupling isa SparseMatrixCSC{Float64, Int}
            @test w_sc.time_coupling isa SparseMatrixCSC{Float64, Int}
            @test w_sc.target_proj isa Matrix{Float64}
            @test w_sc.boundary_target_proj isa Matrix{Float64}
            @test w_sc.left_space_idx isa Vector{Int}
            @test w_sc.right_space_idx isa Vector{Int}
            nx_sc, nλ_sc = size(w_sc.space_coupling)
            if nc_x in (38, 158)
                push!(nnz_counts, nnz(w_sc.space_coupling))
            end
            if nx_sc ≥ 158
                @test nnz(w_sc.space_coupling) / (nx_sc * nλ_sc) < 0.1
            end
            if coup isa WeakInitialCondition
                @test size(w_sc.time_coupling) == (M.ntime_functions(a_sc), 0)
                @test size(w_sc.boundary_target_proj) == (0, 1)
            end
        end
        # Linear O(nx) scaling (~4x from nx = 40 to nx = 160), far below quadratic (16x)
        @test nnz_counts[2] / nnz_counts[1] < 4.5

        # 2. Sparse-vs-dense direct quadrature oracle across precisions, bases, couplings, D = 1, 2
        for T in (Float64, Float32, BigFloat)
            a_x, b_x = T(0.1), T(0.7)
            h = T(0.37)
            for basis_sym in (:bspline, :lagrange),
                (coup, xb) in ((WeakInitialCondition(; basis = basis_sym), Dirichlet()),
                    (WeakInitialAndBoundaryConditions(; basis = basis_sym), Free())),
                D in (1, 2)

                prob = if D == 1
                    Wave.problem(T = T, timespan = (zero(T), T(0.74)), timestep = h,
                        xspan = (a_x, b_x), xstep = (b_x - a_x) / 6)
                else
                    VectorWave.problem(T = T, timespan = (zero(T), T(0.74)), timestep = h,
                        xspan = (a_x, b_x), xstep = (b_x - a_x) / 6)
                end
                ans = TensorBSplineAnsatz(
                    degree = T === BigFloat ? (2, 2) : (2, 3),
                    ncells = T === BigFloat ? (1, 3) : (2, 5),
                    xspan = (a_x, b_x), x_boundary = xb)
                int = GeometricIntegrator(prob, SpaceTimeGalerkin(ans, coup))
                c = cache(int)
                sol = GeometricSolution(prob)
                ss = solutionstep(int, sol[0])
                reset!(ss, timesteps(sol)[1])
                M.slab_bottom!(c, c.coupling, prob, ans, current(ss))

                rng = Xoshiro(1001 + D)
                x_vec = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(c))]
                b_got = zeros(T, length(x_vec))
                M.residual!(b_got, x_vec, nothing, parameters(prob), int)

                # Independent dense quadrature oracle for coupling_term! on top of free_residual!
                b_ref = zeros(T, length(x_vec))
                nf = M.ntime_functions(ans)
                nx = M.nspace_functions(ans)
                nfree = nf * nx * D
                data = c.coupling
                w, tr = data.work, data.traces
                tq, xq = M.boundary_time_tabulation(c.ansatz), c.ansatz.tabulation.space
                qt, qx = M.nquadrature(tq), M.nquadrature(xq)
                nλ, nμ = size(data.initial_multiplier, 1), size(data.boundary_basis, 1)
                M.free_residual!(b_ref, c.ansatz, nf)
                for d in 1:D
                    # Bottom multiplier load (+1) and top multiplier load (-1)
                    for (mult_mat, tvec, sgn) in (
                        (data.initial_multiplier, tr.bottom_test, one(T)),
                        (data.top_multiplier, tr.top_test, -one(T)))
                        load_x = zeros(T, nx)
                        for r in 1:qx
                            val = sum(mult_mat[p, d] * data.multiplier_basis[p, r]
                            for p in 1:nλ)
                            wz = xq.weight[r] * val
                            for l in axes(xq.index, 2)
                                idx = xq.index[r, l]
                                idx == 0 || (load_x[idx] += wz * xq.value[r, l])
                            end
                        end
                        for j in 1:nx, a_i in 1:nf

                            b_ref[M.free_index(a_i, j, d, nf, nx)] += sgn * load_x[j] *
                                                                      tvec[a_i]
                        end
                    end
                    # Top trace constraint: ∫ ψ_p (target - u(0, x)) dx
                    for p in 1:nλ
                        acc = zero(T)
                        for r in 1:qx
                            u_r = zero(T)
                            for l in axes(xq.index, 2)
                                idx = xq.index[r, l]
                                idx == 0 || (u_r += c.ansatz.coeffs[1, idx, d] *
                                        xq.value[r, l])
                            end
                            acc += data.multiplier_basis[p, r] * xq.weight[r] *
                                   (w.target[r, d] - u_r)
                        end
                        b_ref[M.multiplier_index(nfree, D, nλ, nμ, :top, d, p)] = acc
                    end
                    if nμ > 0
                        for (p₀, xvec, sgn, edge, t_off) in (
                            (0, tr.left_space, one(T), :left, 0),
                            (nμ, tr.right_space, -one(T), :right, qt))
                            load_t = zeros(T, nf)
                            for q in 1:qt
                                val = sum(data.boundary_multiplier[p₀ + p, d] *
                                          data.boundary_basis[p, q] for p in 1:nμ)
                                wz = h * tq.weight[q] * val
                                for l in axes(tq.index, 2)
                                    idx = tq.index[q, l]
                                    idx == 0 || (load_t[idx] += wz * tq.value[q, l])
                                end
                            end
                            for j in 1:nx, a_i in 1:nf

                                b_ref[M.free_index(a_i, j, d, nf, nx)] += sgn * xvec[j] *
                                                                          load_t[a_i]
                            end
                            # End trace constraint: h * ∫ χ_p (btarget - u_end(t)) dt̂
                            c_end = [sum(c.ansatz.coeffs[a_i, j, d] * xvec[j]
                                     for j in 1:nx)
                                     for a_i in 1:nf]
                            for p in 1:nμ
                                acc = zero(T)
                                for q in 1:qt
                                    u_q = zero(T)
                                    for l in axes(tq.index, 2)
                                        idx = tq.index[q, l]
                                        idx == 0 || (u_q += c_end[idx] * tq.value[q, l])
                                    end
                                    acc += data.boundary_basis[p, q] * h * tq.weight[q] *
                                           (w.boundary_target[t_off + q, d] - u_q)
                                end
                                b_ref[M.multiplier_index(
                                    nfree, D, nλ, nμ, edge, d, p)] = acc
                            end
                        end
                    end
                end
                @test eltype(b_got) === T
                @test maximum(abs, b_got .- b_ref) ≤
                      8 * eps(T) * max(one(T), maximum(abs, b_ref))

                # Warm 0 B residual!, inference, and JET in Float64 and Float32
                if T !== BigFloat
                    @test (@inferred M.residual!(
                        b_got, x_vec, nothing, parameters(prob), int)) === nothing
                    if Base.JLOptions().check_bounds != 1
                        # skipped where a run forces --check-bounds=yes
                        @test allocations(collect, x_vec) > 0
                        @test allocations(
                            M.residual!, b_got, x_vec, nothing, parameters(prob), int) == 0
                    end
                    if JET.JET_AVAILABLE && D == 1 && basis_sym === :bspline
                        args = (b_got, x_vec, nothing, parameters(prob), int)
                        @test isempty(JET.get_reports(JET.report_opt(
                            M.residual!, typeof.(args);
                            target_modules = (MultisymplecticIntegrators,))))
                    end
                end
            end
        end

        # 3. Multi-step target_proj & boundary_target_proj refresh, copy_coupling_data!
        #    (ForwardDiff.Dual and RunningError{T}), extreme scales, and NaN/Inf propagation
        for T in (Float64, Float32)
            a_x, b_x = T(0.1), T(0.7)
            h = T(0.15)
            prob = VectorWave.problem(T = T, timespan = (zero(T), 2 * h), timestep = h,
                xspan = (a_x, b_x), xstep = (b_x - a_x) / 6)
            ans = TensorBSplineAnsatz(degree = 2, ncells = (2, 5),
                xspan = (a_x, b_x), x_boundary = Free())
            int = GeometricIntegrator(
                prob, SpaceTimeGalerkin(ans, WeakInitialAndBoundaryConditions()))
            c = cache(int)
            sol = GeometricSolution(prob)
            ss = solutionstep(int, sol[0])

            # Step 1
            reset!(ss, timesteps(sol)[1])
            M.slab_bottom!(c, c.coupling, prob, ans, current(ss))
            tp1 = copy(c.coupling.work.target_proj)
            btp1 = copy(c.coupling.work.boundary_target_proj)
            @test maximum(abs, tp1) > T(1e-2)
            @test maximum(abs, btp1) > T(1e-2)
            M.integrate_step!(current(ss), history(ss), parameters(ss), int)

            # Step 2: both target_proj and boundary_target_proj must refresh
            reset!(ss, timesteps(sol)[2])
            M.slab_bottom!(c, c.coupling, prob, ans, current(ss))
            tp2 = copy(c.coupling.work.target_proj)
            btp2 = copy(c.coupling.work.boundary_target_proj)
            @test maximum(abs, tp2 .- tp1) > T(1e-3)
            @test maximum(abs, btp2 .- btp1) > T(1e-3)

            # Direct check of target_proj and boundary_target_proj against step-2 targets
            w = c.coupling.work
            tq, xq = M.boundary_time_tabulation(c.ansatz), c.ansatz.tabulation.space
            qt = M.nquadrature(tq)
            nμ = size(c.coupling.boundary_basis, 1)
            @test maximum(abs,
                tp2 .- c.coupling.multiplier_basis * (xq.weight .* w.target)) ≤
                  8 * eps(T) * max(one(T), maximum(abs, tp2))
            @test maximum(abs,
                btp2[1:nμ, :] .-
                c.coupling.boundary_basis * (tq.weight .* w.boundary_target[1:qt, :])) ≤
                  8 * eps(T) * max(one(T), maximum(abs, btp2))
            @test maximum(abs,
                btp2[(nμ + 1):(2 * nμ), :] .-
                c.coupling.boundary_basis *
                (tq.weight .* w.boundary_target[(qt + 1):(2 * qt), :])) ≤
                  8 * eps(T) * max(one(T), maximum(abs, btp2))

            # copy_coupling_data! propagates target_proj and boundary_target_proj to Dual
            # and RunningError caches across WeakInitialCondition and
            # WeakInitialAndBoundaryConditions (:bspline and :lagrange)
            rng = Xoshiro(1029)
            x2 = T[2 * rand(rng) - 1 for _ in 1:length(nlsolution(c))]
            b2 = similar(x2)
            M.residual!(b2, x2, nothing, parameters(prob), int)

            RE = M.RunningError{T}
            z_re = RE.(x2)
            b_re = similar(z_re)
            M.residual!(b_re, z_re, nothing, parameters(prob), int)
            @test maximum(abs, getfield.(b_re, :value) .- b2) ≤
                  8 * eps(T) * max(one(T), maximum(abs, b2))
            @test any(e -> e.bound > zero(T), b_re)
            @test M.roundoff_bound(x2, nothing, parameters(prob), int) > zero(T)

            for (coup_cb, xb_cb) in (
                (WeakInitialCondition(; basis = :bspline), Dirichlet()),
                (WeakInitialCondition(; basis = :lagrange), Dirichlet()),
                (WeakInitialAndBoundaryConditions(; basis = :bspline), Free()),
                (WeakInitialAndBoundaryConditions(; basis = :lagrange), Free()))
                a_cb = TensorBSplineAnsatz(degree = 2, ncells = (2, 5),
                    xspan = (a_x, b_x), x_boundary = xb_cb)
                int_cb = GeometricIntegrator(prob, SpaceTimeGalerkin(a_cb, coup_cb))
                c_cb = cache(int_cb)
                ss_cb = solutionstep(int_cb, GeometricSolution(prob)[0])
                M.slab_bottom!(c_cb, c_cb.coupling, prob, a_cb, current(ss_cb))
                n_cb = length(nlsolution(c_cb))
                x_cb = T[2 * rand(Xoshiro(1031 + n_cb)) - 1 for _ in 1:n_cb]
                b_cb = similar(x_cb)
                M.residual!(b_cb, x_cb, nothing, parameters(prob), int_cb)
                b_cb_re = similar(RE.(x_cb))
                M.residual!(b_cb_re, RE.(x_cb), nothing, parameters(prob), int_cb)
                @test maximum(abs, getfield.(b_cb_re, :value) .- b_cb) ≤
                      8 * eps(T) * max(one(T), maximum(abs, b_cb))
                @test any(e -> e.bound > zero(T), b_cb_re)
                z_zero = fill(ForwardDiff.Dual{Nothing}(zero(T), one(T)), n_cb)
                b_dual = similar(z_zero)
                M.residual!(b_dual, z_zero, nothing, parameters(prob), int_cb)
                b_at_zero = zeros(T, n_cb)
                M.residual!(b_at_zero, zeros(T, n_cb), nothing, parameters(prob), int_cb)
                @test maximum(abs, ForwardDiff.value.(b_dual) .- b_at_zero) ≤
                      8 * eps(T) * max(one(T), maximum(abs, b_at_zero))
                @test any(e -> !iszero(ForwardDiff.partials(e, 1)), b_dual)
            end

            # ForwardDiff Jacobian at step 2 agrees with central finite differences
            J_ad = ForwardDiff.jacobian(
                z -> begin
                    out = similar(z)
                    M.residual!(out, z, nothing, parameters(prob), int)
                    out
                end, x2)
            δ = cbrt(eps(T))
            J_fd = zeros(T, length(x2), length(x2))
            fp, fm, zt = similar(x2), similar(x2), copy(x2)
            for k in eachindex(x2)
                zt[k] = x2[k] + δ
                M.residual!(fp, zt, nothing, parameters(prob), int)
                zt[k] = x2[k] - δ
                M.residual!(fm, zt, nothing, parameters(prob), int)
                J_fd[:, k] .= (fp .- fm) ./ (2 * δ)
                zt[k] = x2[k]
            end
            @test maximum(abs, J_ad .- J_fd) ≤
                  10 * (δ^2 + eps(T) / δ) * max(one(T), maximum(abs, J_ad))

            # Extreme scales 3e±8 and NaN/±Inf propagation
            for sc in (T(3e8), T(3e-8))
                b_sc = similar(x2)
                M.residual!(b_sc, sc .* x2, nothing, parameters(prob), int)
                @test eltype(b_sc) === T && all(isfinite, b_sc)
            end
            for bad in (T(NaN), T(Inf), -T(Inf))
                x_bad = copy(x2)
                x_bad[1] = bad
                b_bad = similar(x2)
                M.residual!(b_bad, x_bad, nothing, parameters(prob), int)
                @test any(!isfinite, b_bad)
            end
        end

        # 4. RunningError{Float32} componentwise and L2-norm enclosure vs Float64,
        #    RunningError{T} edge inputs, and copy_coupling_data! sentinel semantics
        @testset "RunningError enclosure and copy_coupling_data! semantics" begin
            half_eps32 = Float64(eps(Float32)) / 2

            function osc_wave_problem(::Type{T}) where {T}
                c_p = one(T)
                val_u(x) = T(Float32(1000.0 * cos(20.0 * pi * Float64(Float32(x)))))
                sol_u(t, x, p) = [val_u(xi) for xi in x]
                sol_z(t, x, p) = zeros(T, length(x))
                ics_fn(x, p) = (
                    u = reshape([val_u(xi) for xi in x], :, 1),
                    v = zeros(T, length(x), 1),
                    w = zeros(T, length(x), 1)
                )
                bcs_fn(t, p) = (
                    left = (
                        u = [T(Float32(1000.0 * cos(20.0 * pi * Float64(Float32(t)))))],
                        v = [zero(T)], w = [zero(T)]),
                    right = (
                        u = [T(Float32(1000.0 * cos(20.0 * pi * Float64(Float32(t)))))],
                        v = [zero(T)], w = [zero(T)])
                )
                return LagrangianPDEProblem(Wave.density(; params = (c = c_p,)); D = 1,
                    ics_function = ics_fn, bcs_function = bcs_fn,
                    solutions = (u = sol_u, v = sol_z, w = sol_z),
                    timespan = (zero(T), T(0.2)), timestep = T(0.1),
                    xspan = (zero(T), one(T)), xstep = T(0.1), params = (c = c_p,))
            end

            function zero_target_wave_problem(::Type{T}) where {T}
                c_p = one(T)
                ics_z(x, p) = (u = zeros(eltype(x), length(x), 1),
                    v = zeros(eltype(x), length(x), 1), w = zeros(eltype(x), length(x), 1))
                bcs_z(t, p) = (
                    left = (u = [zero(t)], v = [zero(t)], w = [zero(t)]),
                    right = (u = [zero(t)], v = [zero(t)], w = [zero(t)]))
                sol_z(t, x, p) = zeros(T, length(x))
                return LagrangianPDEProblem(Wave.density(; params = (c = c_p,)); D = 1,
                    ics_function = ics_z, bcs_function = bcs_z,
                    solutions = (u = sol_z, v = sol_z, w = sol_z),
                    timespan = (zero(T), T(0.2)), timestep = T(0.1),
                    xspan = (zero(T), one(T)), xstep = T(0.1), params = (c = c_p,))
            end

            function assert_re_enclosure(p32, p64, a32, a64, coup, x32::Vector{Float32})
                int32 = GeometricIntegrator(p32, SpaceTimeGalerkin(a32, coup))
                int64 = GeometricIntegrator(p64, SpaceTimeGalerkin(a64, coup))
                c32, c64 = cache(int32), cache(int64)
                M.slab_bottom!(c32, c32.coupling, p32, a32,
                    solutionstep(int32, GeometricSolution(p32)[0]))
                M.slab_bottom!(c64, c64.coupling, p64, a64,
                    solutionstep(int64, GeometricSolution(p64)[0]))
                _, norm_bnd = M.roundoff_residual_and_bound(
                    x32, nothing, parameters(p32), int32)
                pre = map(v -> M.RunningError{Float32}(v), parameters(p32))
                bre = Vector{M.RunningError{Float32}}(undef, length(x32))
                M.residual!(bre, M.RunningError{Float32}.(x32), nothing, pre, int32)
                r64 = zeros(Float64, length(x32))
                M.residual!(r64, Float64.(x32), nothing, parameters(p64), int64)
                norm_diff = sqrt(sum((Float64.(getfield.(bre, :value)) .- r64) .^ 2))
                @test norm_diff ≤ Float64(norm_bnd)
                nviol = count(
                    i -> abs(Float64(bre[i].value) - r64[i]) >
                         half_eps32 * Float64(bre[i].bound),
                    eachindex(bre))
                @test nviol == 0
                return nothing
            end

            # Case A: OscF32 under WIBC(:lagrange) and WIC(:lagrange)
            p32_osc, p64_osc = osc_wave_problem(Float32), osc_wave_problem(Float64)
            a32_f = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                xspan = (0.0f0, 1.0f0), n = 3, x_boundary = Free())
            a64_f = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                xspan = (0.0, 1.0), n = 3, x_boundary = Free())
            coup_ib_lag = WeakInitialAndBoundaryConditions(; basis = :lagrange)
            n_ib = length(cache(GeometricIntegrator(
                p32_osc, SpaceTimeGalerkin(a32_f, coup_ib_lag))).x)
            assert_re_enclosure(p32_osc, p64_osc, a32_f, a64_f, coup_ib_lag,
                zeros(Float32, n_ib))

            a32_d = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                xspan = (0.0f0, 1.0f0), n = 3, x_boundary = Dirichlet())
            a64_d = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                xspan = (0.0, 1.0), n = 3, x_boundary = Dirichlet())
            coup_ic_lag = WeakInitialCondition(; basis = :lagrange)
            n_ic = length(cache(GeometricIntegrator(
                p32_osc, SpaceTimeGalerkin(a32_d, coup_ic_lag))).x)
            assert_re_enclosure(p32_osc, p64_osc, a32_d, a64_d, coup_ic_lag,
                zeros(Float32, n_ic))

            # Case B: SineGordon D=2 under WIBC and WIC (:lagrange and :bspline)
            p32_sg = SineGordon.problem(; T = Float32, D = 2, timespan = (0.0f0, 0.2f0),
                timestep = 0.1f0, xspan = (0.0f0, 1.0f0), xstep = 0.1f0)
            p64_sg = SineGordon.problem(; T = Float64, D = 2, timespan = (0.0, 0.2),
                timestep = 0.1, xspan = (0.0, 1.0), xstep = 0.1)
            for basis_sym in (:lagrange, :bspline)
                a32_sg = TensorBSplineAnsatz(degree = 2, ncells = (2, 12),
                    xspan = (0.0f0, 1.0f0), n = 3, x_boundary = Free())
                a64_sg = TensorBSplineAnsatz(degree = 2, ncells = (2, 12),
                    xspan = (0.0, 1.0), n = 3, x_boundary = Free())
                coup_sg = WeakInitialAndBoundaryConditions(; basis = basis_sym)
                n_sg = length(cache(GeometricIntegrator(
                    p32_sg, SpaceTimeGalerkin(a32_sg, coup_sg))).x)
                assert_re_enclosure(p32_sg, p64_sg, a32_sg, a64_sg, coup_sg,
                    zeros(Float32, n_sg))

                a32_sg_d = TensorBSplineAnsatz(degree = 2, ncells = (2, 12),
                    xspan = (0.0f0, 1.0f0), n = 3, x_boundary = Dirichlet())
                a64_sg_d = TensorBSplineAnsatz(degree = 2, ncells = (2, 12),
                    xspan = (0.0, 1.0), n = 3, x_boundary = Dirichlet())
                coup_sg_d = WeakInitialCondition(; basis = basis_sym)
                n_sg_d = length(cache(GeometricIntegrator(
                    p32_sg, SpaceTimeGalerkin(a32_sg_d, coup_sg_d))).x)
                assert_re_enclosure(p32_sg, p64_sg, a32_sg_d, a64_sg_d, coup_sg_d,
                    zeros(Float32, n_sg_d))
            end

            # Wave with nonzero iterate across WIC/WIBC and :bspline/:lagrange
            p32_w = Wave.problem(; T = Float32, timespan = (0.0f0, 0.2f0),
                timestep = 0.1f0, xstep = 0.1f0)
            p64_w = Wave.problem(; T = Float64, timespan = (0.0, 0.2),
                timestep = 0.1, xstep = 0.1)
            for (coup_w, xb_w) in (
                (WeakInitialCondition(; basis = :bspline), Dirichlet()),
                (WeakInitialCondition(; basis = :lagrange), Dirichlet()),
                (WeakInitialAndBoundaryConditions(; basis = :bspline), Free()),
                (WeakInitialAndBoundaryConditions(; basis = :lagrange), Free()))
                a32_w = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                    xspan = (0.0f0, 1.0f0), n = 3, x_boundary = xb_w)
                a64_w = TensorBSplineAnsatz(degree = 2, ncells = (2, 8),
                    xspan = (0.0, 1.0), n = 3, x_boundary = xb_w)
                n_w = length(cache(GeometricIntegrator(
                    p32_w, SpaceTimeGalerkin(a32_w, coup_w))).x)
                x32_w = Float32[2 * rand(Xoshiro(1061 + n_w)) - 1 for _ in 1:n_w]
                assert_re_enclosure(p32_w, p64_w, a32_w, a64_w, coup_w, x32_w)
            end

            # Case C: Degree-3 :lagrange (and :bspline) zero-target, nonzero free coeff (M_λ)
            p32_z, p64_z = zero_target_wave_problem(Float32),
            zero_target_wave_problem(Float64)
            for basis_sym in (:lagrange, :bspline)
                a32_z = TensorBSplineAnsatz(degree = 3, ncells = (2, 8),
                    xspan = (0.0f0, 1.0f0), n = 4, x_boundary = Free())
                a64_z = TensorBSplineAnsatz(degree = 3, ncells = (2, 8),
                    xspan = (0.0, 1.0), n = 4, x_boundary = Free())
                coup_z = WeakInitialAndBoundaryConditions(; basis = basis_sym)
                n_z = length(cache(GeometricIntegrator(
                    p32_z, SpaceTimeGalerkin(a32_z, coup_z))).x)
                x32_z = zeros(Float32, n_z)
                x32_z[M.free_index(1, 10, 1, M.ntime_functions(a32_z),
                    M.nspace_functions(a32_z))] = 1000.0f0
                assert_re_enclosure(p32_z, p64_z, a32_z, a64_z, coup_z, x32_z)
            end

            # Case D: ncells = (1, 1) edge case (WIBC :lagrange and WIC :bspline)
            for (coup_1, xb_1) in (
                (WeakInitialAndBoundaryConditions(; basis = :lagrange), Free()),
                (WeakInitialCondition(; basis = :bspline), Dirichlet()))
                a32_1 = TensorBSplineAnsatz(degree = 2, ncells = (1, 1),
                    xspan = (0.0f0, 1.0f0), n = 3, x_boundary = xb_1)
                a64_1 = TensorBSplineAnsatz(degree = 2, ncells = (1, 1),
                    xspan = (0.0, 1.0), n = 3, x_boundary = xb_1)
                n_1 = length(cache(GeometricIntegrator(
                    p32_osc, SpaceTimeGalerkin(a32_1, coup_1))).x)
                x32_1 = Float32[2 * rand(Xoshiro(1041 + n_1)) - 1 for _ in 1:n_1]
                assert_re_enclosure(p32_osc, p64_osc, a32_1, a64_1, coup_1, x32_1)
            end

            # RunningError{T} extreme scales (3e±8), 0, and NaN/±Inf in Float32 and Float64,
            # plus copy_coupling_data! sentinel check (Dual copies O(nx); RunningError recomputes)
            for T in (Float64, Float32)
                RE = M.RunningError{T}
                DT2 = ForwardDiff.Dual{Nothing, T, 2}
                p_edge = Wave.problem(T = T, timespan = (zero(T), T(0.2)),
                    timestep = T(0.1), xstep = T(0.1))
                for (coup_e, xb_e) in (
                    (WeakInitialAndBoundaryConditions(; basis = :lagrange), Free()),
                    (WeakInitialCondition(; basis = :bspline), Dirichlet()))
                    a_e = TensorBSplineAnsatz(degree = 2, ncells = (2, 6),
                        xspan = (zero(T), one(T)), n = 3, x_boundary = xb_e)
                    int_e = GeometricIntegrator(p_edge, SpaceTimeGalerkin(a_e, coup_e))
                    c_e = cache(int_e)
                    M.slab_bottom!(c_e, c_e.coupling, p_edge, a_e,
                        solutionstep(int_e, GeometricSolution(p_edge)[0]))
                    n_e = length(c_e.x)
                    x_e = T[2 * rand(Xoshiro(1051 + n_e)) - 1 for _ in 1:n_e]
                    b_re = Vector{RE}(undef, n_e)
                    for sc in (zero(T), T(3e8), T(3e-8))
                        M.residual!(
                            b_re, RE.(sc .* x_e), nothing, parameters(p_edge), int_e)
                        @test all(
                            e -> isfinite(e.value) && isfinite(e.bound) &&
                                 e.bound ≥ zero(T), b_re)
                    end
                    for bad in (T(NaN), T(Inf), -T(Inf))
                        x_bad = RE.(x_e)
                        x_bad[1] = RE(bad, abs(bad))
                        M.residual!(b_re, x_bad, nothing, parameters(p_edge), int_e)
                        @test any(e -> !isfinite(e.value) || !isfinite(e.bound), b_re)
                    end

                    # 0 B warm residual! allocation in Float32 and Float64
                    if Base.JLOptions().check_bounds != 1
                        # skipped where a run forces --check-bounds=yes
                        b_e = similar(x_e)
                        @test allocations(
                            M.residual!, b_e, x_e, nothing, parameters(p_edge), int_e) == 0
                    end
                end

                # Sentinel check for copy_coupling_data!: Dual{Nothing, T, 2} copies
                # data.work.target_proj/boundary_target_proj directly; RunningError{T}
                # recomputes from c.work.target/boundary_target with quadrature bounds,
                # and _coupling_matrix accumulates quadrature bounds in ST for both bases.
                p_sent = osc_wave_problem(T)
                a_sent = TensorBSplineAnsatz(degree = 2, ncells = (2, 6),
                    xspan = (zero(T), one(T)), n = 3, x_boundary = Free())
                for basis_s in (:lagrange, :bspline)
                    int_sent = GeometricIntegrator(p_sent,
                        SpaceTimeGalerkin(a_sent,
                            WeakInitialAndBoundaryConditions(; basis = basis_s)))
                    c_sent = cache(int_sent)
                    M.slab_bottom!(c_sent, c_sent.coupling, p_sent, a_sent,
                        solutionstep(int_sent, GeometricSolution(p_sent)[0]))
                    orig_tp = copy(c_sent.coupling.work.target_proj)
                    orig_btp = copy(c_sent.coupling.work.boundary_target_proj)
                    sentinel = T(12345)
                    fill!(c_sent.coupling.work.target_proj, sentinel)
                    fill!(c_sent.coupling.work.boundary_target_proj, sentinel)

                    c_dual = cache(int_sent, DT2)
                    M.copy_coupling_data!(c_dual.coupling, c_sent.coupling)
                    @test all(e -> ForwardDiff.value(e) == sentinel,
                        c_dual.coupling.work.target_proj)
                    @test all(e -> ForwardDiff.value(e) == sentinel,
                        c_dual.coupling.work.boundary_target_proj)

                    c_re = cache(int_sent, RE)
                    M.copy_coupling_data!(c_re.coupling, c_sent.coupling)
                    @test maximum(abs,
                        getfield.(c_re.coupling.work.target_proj, :value) .- orig_tp) ≤
                          8 * eps(T) * max(one(T), maximum(abs, orig_tp))
                    @test maximum(abs,
                        getfield.(c_re.coupling.work.boundary_target_proj, :value) .-
                        orig_btp) ≤
                          8 * eps(T) * max(one(T), maximum(abs, orig_btp))
                    @test any(e -> e.bound > abs(e.value), c_re.coupling.work.target_proj)
                    @test any(e -> e.bound > abs(e.value),
                        c_re.coupling.work.boundary_target_proj)
                    @test any(e -> e.bound > abs(e.value),
                        nonzeros(c_re.coupling.work.space_coupling))
                    @test any(e -> e.bound > abs(e.value),
                        nonzeros(c_re.coupling.work.time_coupling))
                    # Lagrange RunningError coupling matrix retains every bound-bearing
                    # entry (including entries whose primal value cancels to zero).
                    if basis_s === :lagrange
                        @test !M._is_exact_zero(RE(zero(T), eps(T)))
                        @test M._is_exact_zero(RE(zero(T), zero(T)))
                        Φ0_sp = basis_values(quadratures(quadrature(a_sent))[2], 0)
                        w_sp = c_re.coupling.work.space_weights
                        mb_sp = c_re.coupling.multiplier_basis
                        M_re_sp = Matrix(c_re.coupling.work.space_coupling)
                        for col in axes(M_re_sp, 2), row in axes(M_re_sp, 1)

                            ref_ij = zero(RE)
                            for r in axes(Φ0_sp, 2)
                                iszero(Φ0_sp[row, r]) && continue
                                ref_ij += RE(Φ0_sp[row, r]) * (w_sp[r] * mb_sp[col, r])
                            end
                            @test M_re_sp[row, col].value == ref_ij.value
                            @test M_re_sp[row, col].bound == ref_ij.bound
                        end
                    end
                end
            end
        end

        # Full BigFloat integration under WeakInitialCondition and WeakInitialAndBoundaryConditions
        for (coup, xb) in ((WeakInitialCondition(), Dirichlet()),
            (WeakInitialAndBoundaryConditions(), Free()))
            p_bf = Wave.problem(T = BigFloat, timespan = (big"0.0", big"0.05"),
                timestep = big"0.05", xstep = big"0.25")
            a_bf = TensorBSplineAnsatz(degree = 2, ncells = (2, 4),
                xspan = (big"0.0", big"1.0"), n = 3, x_boundary = xb)
            res_bf = integrate(p_bf, SpaceTimeGalerkin(a_bf, coup))
            @test res_bf.stats.converged == [true]
            @test eltype(res_bf.solution.u[end]) === BigFloat
        end
    end

    @testset "Reduced default time rule with full-rank side-face multipliers" begin
        for T in (Float64, Float32), p in (1, 2), basis_sym in (:bspline, :lagrange)
            coup = WeakInitialAndBoundaryConditions(; multiplier_basis = basis_sym)
            # Wave (linear) and SineGordon (nonlinear with inhomogeneous time-dependent side data)
            for (label, prob) in (
                ("Wave",
                Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                    xstep = T(0.1))),
                ("SineGordon",
                SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                    xstep = T(0.1))))
                a = TensorBSplineAnsatz(degree = p, ncells = (1, 10),
                    xspan = xspan(prob), x_boundary = Free())
                m = SpaceTimeGalerkin(a, coup)
                int = GeometricIntegrator(prob, m)
                c = cache(int)
                t_int = c.ansatz.tabulation.time
                t_bnd = M.boundary_time_tabulation(c.ansatz)
                @test M.nquadrature(t_int) == p
                @test M.nquadrature(t_bnd) == p + 1
                @test t_bnd !== t_int

                # slab_bottom! populates all 2 * qt_full entries of boundary_target at t_bnd.node
                sol = GeometricSolution(prob)
                ss = solutionstep(int, sol[0])
                reset!(ss, timesteps(sol)[1])
                M.slab_bottom!(c, c.coupling, prob, a, current(ss))
                qt_full = M.nquadrature(t_bnd)
                t0 = M.slab_start(prob, current(ss))
                h = timestep(prob)
                for rt in 1:qt_full
                    bcs = prob.bcs_function(t0 + h * t_bnd.node[rt], parameters(prob))
                    @test c.coupling.work.boundary_target[rt, 1] ≈ T(bcs.left.u[1]) rtol = 8 *
                                                                                           eps(T)
                    @test c.coupling.work.boundary_target[qt_full + rt, 1] ≈
                          T(bcs.right.u[1]) rtol = 8 * eps(T)
                end

                # edge_flux! populates all qt_full entries of traces.t_load at t_bnd.node on both edges
                rng = Xoshiro(20261220 + p)
                c.ansatz.coeffs .= T.(2 .* rand(rng, size(c.ansatz.coeffs)...) .- 1)
                nx = M.nspace_functions(a)
                nt = M.ntime_functions(a)
                M.end_coefficients!(c.coupling, c.ansatz.coeffs, nx, nt, 1)
                M.end_slopes!(c.coupling, c.ansatz.coeffs, nx, nt, 1)
                xb_s = M.space_basis(a)
                tb_s = M.time_basis(a)
                t_last = t_bnd.node[qt_full]
                for (edge, x_end) in ((1, xspan(prob)[1]), (2, xspan(prob)[2]))
                    fill!(c.coupling.traces.t_load, T(NaN))
                    M.edge_flux!(c.coupling, c, prob, edge, h)
                    @test all(isfinite, c.coupling.traces.t_load)
                    @test size(c.coupling.traces.t_load, 1) == qt_full
                    # Verify last row (index qt_full > qt_int) matches direct evaluation at t_bnd.node[qt_full]
                    u_e = zero(T)
                    v_e = zero(T)
                    w_e = zero(T)
                    for ai in 1:nt, j in 1:nx

                        cij = c.ansatz.coeffs[ai, j, 1]
                        u_e += cij * evaluate(tb_s, ai, t_last) * evaluate(xb_s, j, x_end)
                        v_e += cij * evaluate(tb_s, ai, t_last, 1) *
                               evaluate(xb_s, j, x_end) / h
                        w_e += cij * evaluate(tb_s, ai, t_last) *
                               evaluate(xb_s, j, x_end, 1)
                    end
                    dw_ref = M.derivative_w(prob.density, u_e, v_e, w_e, parameters(prob))
                    @test abs(c.coupling.traces.t_load[qt_full, 1] - dw_ref) ≤
                          16 * eps(T) * max(one(T), abs(dw_ref))
                end

                # slab_sparsity_pattern succeeds and covers every nonzero of dense Jacobian
                P = M.slab_sparsity_pattern(m, int.caches)
                n_unk = length(c.x)
                @test P isa SparseMatrixCSC{Bool, Int}
                @test size(P) == (n_unk, n_unk)
                x_probe = T[2 * rand(rng) - 1 for _ in 1:n_unk]
                J_dense = ForwardDiff.jacobian(
                    z -> begin
                        out = similar(z)
                        M.residual!(out, z, nothing, parameters(prob), int)
                        out
                    end, x_probe)
                @test eltype(J_dense) === T
                @test all(j -> all(i -> iszero(J_dense[i, j]) || P[i, j], 1:n_unk), 1:n_unk)

                # Integration converges without upcast, and solver Jacobian matches dense Jacobian at x_probe
                res = integrate(int)
                @test all(res.stats.converged)
                assert_no_upcast(res.solution.u, T)
                s = GeometricIntegratorsBase.solver(int)
                J_solver = Matrix(GeometricSolvers.jacobian!!(
                    copy(s.state.J), s.state.jacprep, s.prob, x_probe, s.p))
                J_dense_post = ForwardDiff.jacobian(
                    z -> begin
                        out = similar(z)
                        M.residual!(out, z, nothing, parameters(prob), int)
                        out
                    end, x_probe)
                @test maximum(abs, J_solver .- J_dense_post) ≤
                      16 * eps(T) * max(one(T), maximum(abs, J_dense_post))
                if label == "SineGordon"
                    # SineGordon inhomogeneous side data: solution matches exact kink
                    grid = collect(xgrid(prob))
                    exact = [SineGordon.solution_u(T(0.1), xi, prob.params) for xi in grid]
                    @test maximum(abs, res.solution.u[end] .- exact) ≤
                          (p == 1 ? T(2e-2) : T(2e-3))
                end
            end
        end

        # SymbolicAnsatz fallback: boundary_time_tabulation(s) == s.tabulation.time
        @variables τ_s ξ_s q_s[1:1]
        sym = SymbolicAnsatz(q_s[1] * sin(ξ_s - τ_s), τ_s, ξ_s, collect(q_s);
            xspan = (0.0, 1.0), start = [1.0])
        p_sym = Wave.problem(timespan = (0.0, 0.05), timestep = 0.05, xstep = 0.25)
        int_sym = GeometricIntegrator(
            p_sym, SpaceTimeGalerkin(sym, WeakInitialAndBoundaryConditions()))
        c_sym = cache(int_sym)
        @test M.boundary_time_tabulation(c_sym.ansatz) === c_sym.ansatz.tabulation.time
    end
end
