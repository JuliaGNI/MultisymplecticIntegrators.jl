using ForwardDiff: ForwardDiff
using GeometricBase: ntime, parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, method, nlsolution, residual!,
                                solutionstep, solver
using GeometricSolutions: GeometricSolution
import GeometricSolvers as GS
using LinearAlgebra: cond, dot
using MultisymplecticIntegrators
using MultisymplecticIntegrators: RunningError, box_grid, xgrid
using Random: Xoshiro
using Test

include("../helpers/allocations.jl")
include("../helpers/testsetup.jl")

# The two constant matrices of the first-order form, written here as the form states them: the test
# builds the two-form of a run from the form, and never from the method's code.
const FIRST_ORDER_K = [0 -1 0; 1 0 0; 0 0 0]
const FIRST_ORDER_L = [0 0 -1; 0 0 0; 1 0 0]

function builder(name)
    name === "Wave" ? Wave.problem :
    name === "VectorWave" ? VectorWave.problem :
    name === "SineGordon" ? SineGordon.problem :
    throw(ArgumentError("the box scheme has no example problem `$(name)`"))
end

"""
    box_run(name; T, h, dx, span, keywords...)

One run of the box scheme on an example problem of its class, at the resolution the arguments give.
"""
function box_run(name; T = Float64, h = 0.05, dx = 0.05, span = 0.2, keywords...)
    problem = builder(name)(T = T, timespan = (zero(T), T(span)), timestep = T(h),
        xspan = (zero(T), one(T)), xstep = T(dx))
    return problem, integrate(problem, BoxScheme(); keywords...)
end

# The error of one run against the problem's exact solution at the last step it stored, which is the
# closed form's own value on the output grid.
function run_error(problem, result)
    nodes = collect(xgrid(problem))
    last_step = length(result.traces)
    closed = problem.solutions.u(result.solution.t[last_step], nodes, problem.params)
    return maximum(abs, result.solution.u[last_step] .- closed)
end

"""
    observed_order(errors, factor)

The observed orders of a ladder of errors whose resolutions differ by `factor`:
`log(errors[i] / errors[i + 1]) / log(factor)`.
"""
function observed_order(errors, factor)
    [log(errors[i] / errors[i + 1]) / log(factor) for i in 1:(length(errors) - 1)]
end

"""
    massive_problem(; T, A1, A2, h, dx)

The wave problem whose density carries a potential: the density of `Wave` with a mass term, on the
initial, boundary and exact data of `Wave`'s standing wave.

The equation stays linear, so that the difference of two of its runs is a solution of the scheme's
linearisation, and the potential is what makes the discrete conservation law see where `∇S` is
evaluated: a massless wave has `∇S = 0` in its `u` row and no such term at all.
"""
function massive_problem(; T = Float64, A1 = 0.8, A2 = 0.0, h = 0.05, dx = 0.05)
    base = Wave.problem(T = T,
        params = (c = T(1) / 2, A1 = T(A1), A2 = T(A2), B1 = T(8) / 10, B2 = zero(T),
            l = one(T)),
        timespan = (zero(T), 2 * T(h)), timestep = T(h), xspan = (zero(T), one(T)),
        xstep = T(dx))
    density = Wave.density(; params = base.params, m = T(1) / 2)
    return LagrangianPDEProblem(density; D = 1, ics_function = base.ics_function,
        bcs_function = base.bcs_function, solutions = base.solutions,
        timespan = base.timespan, timestep = base.timestep, xspan = base.xspan,
        xstep = base.xstep, params = base.params)
end

# The difference of two runs' traces at one stored step.
function trace_difference(a, b)
    return (u = a.u .- b.u, v = a.v .- b.v, w = a.w .- b.w)
end

# The three components of a trace at one node, the third as the first-order form's own: the state is
# `(u, v, w)` with `w = −c² ∂ₓu`, and the trace carries the physical slope `∂ₓu`.
corner(trace, j, c²) = (trace.u[j], trace.v[j], -c² * trace.w[j])

"""
    box_balance(U, V, problem, box, c²) -> (; residual, scale)

The residual of the discrete multisymplectic conservation law `δₜω + δₓκ = 0` in one box, with
`ω = UᵀKV` and `κ = UᵀLV`, and the scale it is measured against.

The two-forms are those of the perturbations averaged over the box: `ω` of the mean of a box's two
space nodes and `κ` of the mean of its two time levels. That pairing is what the box difference of a
product telescopes into exactly, so the statement holds to round-off and not to the scheme's order.
`U` and `V` are two solutions of the linearisation, each a named tuple `(old, new)` of the traces of
the two levels a step spans.
"""
function box_balance(U, V, problem, box, c²)
    h = problem.timestep
    dx = problem.xstep
    at(P, level, j) = corner(getfield(P, level), j, c²)
    mean3(a, b) = ntuple(k -> (a[k] + b[k]) / 2, 3)
    form(a, b, M) = sum(a[i] * M[i, j] * b[j] for i in 1:3, j in 1:3)
    ω(level) = form(mean3(at(U, level, box), at(U, level, box + 1)),
        mean3(at(V, level, box), at(V, level, box + 1)), FIRST_ORDER_K)
    κ(j) = form(mean3(at(U, :old, j), at(U, :new, j)),
        mean3(at(V, :old, j), at(V, :new, j)), FIRST_ORDER_L)
    time_term = (ω(:new) - ω(:old)) / h
    space_term = (κ(box + 1) - κ(box)) / dx
    return (; residual = time_term + space_term, scale = abs(time_term) + abs(space_term))
end

@testset "Box scheme" begin
    @testset "observed order 2 in h and Δx" begin
        # The ladders, and why they are the ones they are: the time step is refined on a grid whose
        # own error is two orders below the coarsest time step's, and the space step on a time step
        # whose error is below the finest space step's. Each run is measured against the problem's
        # exact solution at its final time.
        time_steps = (0.2, 0.1, 0.05)
        space_steps = (0.05, 0.025, 0.0125)
        for name in ("Wave", "VectorWave", "SineGordon")
            in_time = [run_error(box_run(name; h = h, dx = 0.00625, span = 0.2)...)
                       for h in time_steps]
            in_space = [run_error(box_run(name; h = 0.0025, dx = dx, span = 0.05)...)
                        for dx in space_steps]
            for order in observed_order(in_time, 2)
                @test 1.9 ≤ order ≤ 2.1
            end
            for order in observed_order(in_space, 2)
                @test 1.9 ≤ order ≤ 2.1
            end
        end
    end

    @testset "frequency and dispersion relation, $T, c h/Δx = $ratio" for T in (
            Float64, Float32),
        (dx, ratio) in ((0.1, 0.5), (0.02, 2.5))
        # The standing wave sin(k x) cos(c k t) of mode 4 at c = 1/2. On the grid it is an
        # eigenvector of the scheme, so its amplitude a_n is a pure oscillation with
        # a_{n+1} + a_{n-1} = 2 cos(ω h) a_n.
        h = 0.1
        c, k = T(1) / 2, 4 * T(π)
        exact = (u = field_exact((t, x, p) -> sin(k * x) * cos(c * k * t), 1),
            v = field_exact((t, x, p) -> -c * k * sin(k * x) * sin(c * k * t), 1),
            w = field_exact((t, x, p) -> k * cos(k * x) * cos(c * k * t), 1))
        problem = LagrangianPDEProblem(Wave.density(; params = (c = c,)); D = 1,
            ics_function = (x, p) -> field_initial_data(exact, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(exact, t, p, 1, (zero(T), one(T))),
            solutions = exact, timespan = (zero(T), T(4)), timestep = T(h),
            xspan = (zero(T), one(T)), xstep = T(dx), params = (c = c,))
        result = integrate(problem, BoxScheme())
        @test all(result.stats.converged)
        mode = sin.(4π .* Float64.(xgrid(problem)))
        a = [dot(Float64.(vec(u)), mode) for u in result.solution.u]
        neighbours, centre = a[3:end] .+ a[1:(end - 2)], a[2:(end - 1)]
        cosine = dot(neighbours, centre) / (2 * dot(centre, centre))
        @test abs(cosine) < 1
        ω = acos(clamp(cosine, -1, 1)) / h
        # (2/h) tan(ω h/2) = c (2/Δx) tan(k Δx/2)
        relation = 2 / h * atan(ratio * tan(4π * dx / 2))
        # An error of the cosine enters ω divided by h sin(ω h), a factor below 18 here, so the
        # bound allows the cosine at least 22 eps(T) for the round-off of the steps.
        @test abs(ω - relation) ≤ 400 * eps(T)
        # The frequency c k of the equation is not that of the scheme at either ratio.
        @test abs(ω - 2π) > 1.0e-2
    end

    @testset "the discrete multisymplectic conservation law per box, $T" for T in (Float32, Float64)
        # Three runs of one linear problem whose potential is not zero. Their data differ, so two
        # differences of them are two solutions of the scheme's linearisation, and the law is
        # asserted on them and not on the method's own record of it.
        h = T(1) / 20
        dx = T(1) / 20
        base = integrate(massive_problem(; T = T, A1 = 0.8, h = h, dx = dx), BoxScheme())
        shifted = integrate(
            massive_problem(; T = T, A1 = 0.3, h = h, dx = dx), BoxScheme())
        second = integrate(massive_problem(; T = T, A2 = 0.5, h = h, dx = dx), BoxScheme())
        @test all(base.stats.converged)
        @test all(shifted.stats.converged)
        @test all(second.stats.converged)
        problem = massive_problem(; T = T, A1 = 0.8, h = h, dx = dx)
        U = (old = trace_difference(base.traces[end - 1], shifted.traces[end - 1]),
            new = trace_difference(base.traces[end], shifted.traces[end]))
        V = (old = trace_difference(base.traces[end - 1], second.traces[end - 1]),
            new = trace_difference(base.traces[end], second.traces[end]))
        # The density of that problem is `½v² − ½c²w² − ½m²u²` with `c = 1/2`, so the first-order
        # form's coefficient is `c² = 1/4`.
        #
        # The bound is the rounding of the solves. The law holds exactly on exact solutions of the
        # scheme, and each traced level comes from a solve of one linear system `J x = r` by LU,
        # whose relative error is of order `κ·eps(T)`, with `κ` the 2-norm condition number of `J`.
        # The law is bilinear in the two differences of levels, and the estimate carries that
        # relative error into its residual, relative to `scale`, with the constant `c = 1`:
        # `|residual| ≤ c·κ·eps(T)·scale`. On a fresh cache, whose level and boundary data are zero,
        # the step's residual `F` is linear in the unknowns, so `J` is read column by column as
        # `F(e_k)`. On this grid `κ ≈ 1061` and the largest ratio `|residual| / (eps(T)·scale)` is
        # 59 in Float32 (103 on the Ubuntu CI runner) and 24 in Float64.
        n = length(MultisymplecticIntegrators.Cache{T}(problem, BoxScheme()).x)
        step_residual(x) = begin
            level = MultisymplecticIntegrators.Cache{T}(problem, BoxScheme())
            b = zeros(T, n)
            MultisymplecticIntegrators.box_residual!(b, x, level, problem, nothing)
            b
        end
        J = reduce(hcat, (step_residual(T.(1:n .== k)) for k in 1:n))
        κ = cond(Float64.(J))
        c = 1
        bound = c * κ * eps(T)
        for box in 1:box_grid(problem).boxes
            balance = box_balance(U, V, problem, box, T(1) / 4)
            @test balance.scale > zero(T)
            @test abs(balance.residual) ≤ bound * balance.scale
        end
        # Outside the bound: a coefficient `c²` wrong by one part in a thousand leaves a residual of
        # about `½·10⁻³·scale`: 4159 to 4196 eps(T)·scale over the boxes in Float32, above the
        # bound.
        for box in 1:box_grid(problem).boxes
            wrong = box_balance(U, V, problem, box, T(1) / 4 * (1 + T(1 // 1000)))
            @test abs(wrong.residual) > bound * wrong.scale
        end
    end

    @testset "a density outside the class" begin
        transport = LinearTransport.problem(timespan = (0.0, 0.2), timestep = 0.1,
            xspan = (0.0, 1.0), xstep = 0.05)
        thrown = try
            integrate(transport, BoxScheme())
            nothing
        catch exception
            exception
        end
        @test thrown isa ArgumentError
        # The refusal names the partial derivative that disqualified the density: the doubled
        # field's `∂L/∂v` is not one `λ` for both components.
        @test occursin("∂L/∂v", sprint(showerror, thrown))
        for name in ("Wave", "VectorWave", "SineGordon")
            problem, result = box_run(name; h = 0.1, dx = 0.05, span = 0.2)
            @test length(result.traces) == ntime(problem)
        end
    end

    @testset "The points, the floor and the text" begin
        M = MultisymplecticIntegrators
        nothing_of_u(u, v, w, p...) = zero(u)
        speed(c²) = LagrangianDensity(
            (u, v, w, x) -> v^2 / 2 - c²(x) * w^2 / 2, nothing_of_u,
            (u, v, w, x) -> v, (u, v, w, x) -> -c²(x) * w, (:x,), (x = 0.0,))
        problem(density, params) = LagrangianPDEProblem(density; params,
            ics_function = (x, p) -> (;
                (k => zeros(length(x), 1) for k in (:u, :v, :w))...),
            bcs_function = (t, p) -> nothing, timespan = (0.0, 0.1), timestep = 0.05,
            xspan = (0.0, 1.0), xstep = 0.05)
        at_x = (x = 0.0,)
        # the box scheme probes the centres of its 20 boxes, where sin² 20πx is one
        slow = problem(speed(x -> 1 + sinpi(2x) / 10), at_x)
        @test_throws r"^ArgumentError: the box scheme integrates .* constant λc²" M.check_box_density(slow)
        fast = problem(speed(x -> 1 + sinpi(20x)^2), at_x)
        λ, c² = M.check_box_density(fast)
        @test λ == 1 && c² ≈ 2
        # points, name and tolerance of another caller
        points = [0.01, 0.02]
        @test_throws r"^ArgumentError: MyCells integrates .* constant λc²" M.check_box_density(
            fast, points, "MyCells")
        # the floor of 64 eps passes a flux of size 1e-20 that is not linear
        cubic = problem(
            LagrangianDensity((u, v, w) -> v^2 / 2 - 1e-20 * w^4 / 4, nothing_of_u,
                (u, v, w) -> v, (u, v, w) -> -1e-20 * w^3, (), NamedTuple()), NamedTuple())
        @test M.check_box_density(cubic) == (1.0, 1e-20)
        @test_throws r"^ArgumentError: MyCells integrates .*∂L/∂w is −λc² w, linear" M.check_box_density(
            cubic, points, "MyCells"; relative = true)
        # λ and c², not λ and λc²
        scaled = problem(
            LagrangianDensity((u, v, w) -> 3 * v^2 / 2 - 12 * w^2 / 2, nothing_of_u,
                (u, v, w) -> 3v, (u, v, w) -> -12w, (), NamedTuple()), NamedTuple())
        @test M.check_box_density(scaled) == (3.0, 4.0)
        @test M.check_box_density(scaled, points, "MyCells"; relative = true) == (3.0, 4.0)
    end

    @testset "no silent upcast" begin
        # A `Float32` problem integrated for two steps: every array of the run is `Float32`, the
        # trace, the solution and the solve's record with it.
        T = Float32
        problem, result = box_run(
            "Wave"; T = T, h = T(1) / 20, dx = T(1) / 20, span = T(1) / 10)
        @test eltype(result.solution.u[1]) === T
        @test eltype(result.solution.v[1]) === T
        @test eltype(result.solution.w[1]) === T
        foreach(trace -> assert_no_upcast(trace, T), result.traces)
        @test eltype(result.stats.residuals) === T
        @test eltype(result.stats.initial_residuals) === T
        # The rule the energy is integrated by is an array of the run's too, and a rule of another
        # element type would promote every energy it integrates.
        @test eltype(box_quadrature_weights(problem)) === T
    end

    @testset "the box scheme's stats" begin
        # The solve's record is the run's own: an iteration cap of one leaves the sine-Gordon steps
        # unconverged, and the record says so rather than reporting a constant `true`.
        T = Float64
        _, capped = box_run("SineGordon"; h = T(1) / 20, dx = T(1) / 20, span = T(1) / 10,
            max_iterations = 1, f_reltol = 100 * eps(T))
        @test length(capped.stats.converged) == length(capped.traces)
        @test any(!, capped.stats.converged)
        @test all(isfinite, capped.stats.residuals)
        @test all(isfinite, capped.stats.initial_residuals)
        # the uncapped run converges at the default options
        _, solved = box_run("SineGordon"; h = T(1) / 20, dx = T(1) / 20, span = T(1) / 10)
        @test all(solved.stats.converged)
        @test length(solved.stats.iterations) == length(solved.traces)
    end

    @testset "zero-allocation residual!, guess_residual, Hessian, and edge inputs, $T" for T in (
        Float64, Float32)
        # Independent reference box residual formula for scalar/coupled densities. It divides by
        # `2h` where the scheme multiplies by its cached `inv(2h)`, an ulp or two per row, so each
        # `rtol = 8 * eps(T)` below, on values, partials and Hessians alike, is the 8-ulp
        # acceptance of an identity.
        function ref_box_residual(x, c, problem)
            grid = collect(xgrid(problem))
            nx = length(grid)
            D = components(problem)
            h = timestep(problem)
            rows = 3 * (nx - 1)
            ST = eltype(x)
            new_u = similar(c.u, ST)
            new_v = similar(c.v, ST)
            new_w = similar(c.w, ST)
            for d in 1:D, j in 1:nx

                i = (d - 1) * nx + j
                new_u[i] = j == 1 ? c.left_u[d] :
                           j == nx ? c.right_u[d] :
                           x[MultisymplecticIntegrators.box_u_index(d, j, nx)]
                new_v[i] = j == 1 ? c.left_v[d] :
                           x[MultisymplecticIntegrators.box_v_index(d, j, nx)]
                new_w[i] = x[MultisymplecticIntegrators.box_w_index(d, j, nx)]
            end
            b = zeros(ST, 3 * D * (nx - 1))
            for j in 1:(nx - 1)
                dx = grid[j + 1] - grid[j]
                x_mid = (grid[j] + grid[j + 1]) / 2
                bp = point_parameters(problem.params, x_mid)
                u_bar = ntuple(
                    e -> (c.u[(e - 1) * nx + j] + new_u[(e - 1) * nx + j] +
                          c.u[(e - 1) * nx + j + 1] + new_u[(e - 1) * nx + j + 1]) / 4,
                    D)
                v_bar = ntuple(
                    e -> (c.v[(e - 1) * nx + j] + new_v[(e - 1) * nx + j] +
                          c.v[(e - 1) * nx + j + 1] + new_v[(e - 1) * nx + j + 1]) / 4,
                    D)
                w_bar = ntuple(
                    e -> (c.w[(e - 1) * nx + j] + new_w[(e - 1) * nx + j] +
                          c.w[(e - 1) * nx + j + 1] + new_w[(e - 1) * nx + j + 1]) / 4,
                    D)
                pots = problem.density isa LagrangianDensity ?
                       ntuple(
                    d -> derivative_u(problem.density, u_bar[d], v_bar[d],
                        w_bar[d], bp), D) :
                       derivatives(problem.density, u_bar, v_bar, w_bar, bp).u
                for d in 1:D
                    offset = (d - 1) * rows
                    i0 = (d - 1) * nx + j
                    i1 = i0 + 1
                    b[offset + 3 * (j - 1) + 1] = ((new_v[i0] + new_v[i1]) -
                                                   (c.v[i0] + c.v[i1])) / (2h) -
                                                  c.c² * ((c.w[i1] + new_w[i1]) -
                                                   (c.w[i0] + new_w[i0])) / (2dx) -
                                                  pots[d] / c.λ
                    b[offset + 3 * (j - 1) + 2] = ((new_u[i0] + new_u[i1]) -
                                                   (c.u[i0] + c.u[i1])) / (2h) -
                                                  (c.v[i0] + new_v[i0] + c.v[i1] +
                                                   new_v[i1]) / 4
                    b[offset + 3 * (j - 1) + 3] = ((c.u[i1] + new_u[i1]) -
                                                   (c.u[i0] + new_u[i0])) / (2dx) -
                                                  (c.w[i0] + new_w[i0] + c.w[i1] +
                                                   new_w[i1]) / 4
                end
            end
            return b
        end

        # D = 1 (Wave), D = 2 (VectorWave uncoupled and coupled β = 0.5): 0 B residual!, 0 B guess_residual, exact formula match
        vw_base = VectorWave.problem(
            T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.1))
        vw_coupled = LagrangianPDEProblem(
            VectorWave.vector_density(; params = vw_base.params, D = 2, β = T(0.5));
            D = 2, ics_function = vw_base.ics_function, bcs_function = vw_base.bcs_function,
            timespan = vw_base.timespan, timestep = vw_base.timestep,
            xspan = vw_base.xspan, xstep = vw_base.xstep, params = vw_base.params)
        for prob in (
            Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.1)),
            vw_base, vw_coupled)
            int = GeometricIntegrator(prob, BoxScheme())
            c = cache(int)
            c.u .= T.(2 .* rand(Xoshiro(31), length(c.u)) .- 1)
            c.v .= T.(2 .* rand(Xoshiro(32), length(c.v)) .- 1)
            c.w .= T.(2 .* rand(Xoshiro(33), length(c.w)) .- 1)
            c.left_u .= T.(rand(Xoshiro(34), length(c.left_u)))
            c.right_u .= T.(rand(Xoshiro(35), length(c.right_u)))
            c.left_v .= T.(rand(Xoshiro(36), length(c.left_v)))
            x = T.(2 .* rand(Xoshiro(37), length(nlsolution(int))) .- 1)
            b = similar(x)
            p = parameters(prob)
            residual!(b, x, nothing, p, int)
            @test eltype(b) === T
            @test isapprox(b, ref_box_residual(x, c, prob); rtol = 8 * eps(T))
            # skipped where a run forces `--check-bounds=yes`
            if Base.JLOptions().check_bounds != 1
                @test min_allocated(collect, x) > 0
                @test min_allocated(residual!, b, x, nothing, p, int) == 0
                @test min_allocated(
                    MultisymplecticIntegrators.guess_residual, x, nothing, p, int) == 0
            end
        end

        # Cross-type residual! (`c !== data`) with ForwardDiff.Dual and RunningError:
        # nonzero slab data and boundary data must be copied into the auxiliary cache on every call.
        sg_prob = SineGordon.problem(
            T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.2))
        for prob_ct in (sg_prob, vw_coupled)
            int_ct = GeometricIntegrator(prob_ct, BoxScheme())
            data = cache(int_ct)
            p_ct = parameters(prob_ct)
            x_ct = T.(2 .* rand(Xoshiro(91), length(nlsolution(int_ct))) .- 1)
            v_dir = T.(2 .* rand(Xoshiro(92), length(x_ct)) .- 1)
            x_dual = ForwardDiff.Dual.(x_ct, v_dir)
            x_re = RunningError{T}.(x_ct)
            b_ct = similar(x_ct)
            b_dual = similar(x_dual)
            b_re = similar(x_re)
            @test cache(int_ct, eltype(x_dual)) !== data
            @test cache(int_ct, RunningError{T}) !== data
            for pass in 1:2
                seed0 = 100 * pass
                data.u .= T.(2 .* rand(Xoshiro(seed0 + 1), length(data.u)) .- 1)
                data.v .= T.(2 .* rand(Xoshiro(seed0 + 2), length(data.v)) .- 1)
                data.w .= T.(2 .* rand(Xoshiro(seed0 + 3), length(data.w)) .- 1)
                data.left_u .= T.(rand(Xoshiro(seed0 + 4), length(data.left_u))) .+ T(0.25)
                data.right_u .= T.(rand(Xoshiro(seed0 + 5), length(data.right_u))) .+
                                T(0.25)
                data.left_v .= T.(rand(Xoshiro(seed0 + 6), length(data.left_v))) .+ T(0.25)
                residual!(b_ct, x_ct, nothing, p_ct, int_ct)
                residual!(b_dual, x_dual, nothing, p_ct, int_ct)
                residual!(b_re, x_re, nothing, p_ct, int_ct)
                b_ref_dual = ref_box_residual(x_dual, data, prob_ct)
                @test eltype(b_dual) === eltype(x_dual)
                @test isapprox(ForwardDiff.value.(b_dual), b_ct; rtol = 8 * eps(T))
                @test isapprox(
                    ForwardDiff.partials.(b_dual, 1),
                    ForwardDiff.partials.(b_ref_dual, 1);
                    rtol = 8 * eps(T))
                @test eltype(b_re) === RunningError{T}
                @test isapprox(getfield.(b_re, :value), b_ct; rtol = 8 * eps(T))
                @test all(e -> isfinite(e.bound) && e.bound > zero(T), b_re)
            end
            J_ct = ForwardDiff.jacobian(
                (out, y) -> residual!(out, y, nothing, p_ct, int_ct), similar(x_ct), x_ct)
            J_ref = ForwardDiff.jacobian(y -> ref_box_residual(y, data, prob_ct), x_ct)
            @test eltype(J_ct) === T
            @test isapprox(J_ct, J_ref; rtol = 8 * eps(T))
        end

        # Coupled D = 1 (exercises Val(1) on a non-LagrangianDensity)
        pars1 = (c = T(0.7), m = T(0.4))
        dens1 = VectorWave.vector_density(; params = pars1, D = 1, m = pars1.m, β = T(0.5))
        ics1(xs, _) = (
            u = [T(0.2) * sin(T(π) * x) for x in xs, _ in 1:1],
            v = [T(0.1) * cos(T(π) * x) for x in xs, _ in 1:1],
            w = [T(0.2) * T(π) * cos(T(π) * x) for x in xs, _ in 1:1])
        bcs1(t, _) = (
            left = (u = zeros(T, 1), v = T[0.1]), right = (u = zeros(T, 1), v = T[-0.1]))
        prob1c = LagrangianPDEProblem(
            dens1; D = 1, ics_function = ics1, bcs_function = bcs1,
            timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.2), params = pars1)
        int1c = GeometricIntegrator(prob1c, BoxScheme())
        x1c = T.(2 .* rand(Xoshiro(38), length(nlsolution(int1c))) .- 1)
        b1c = similar(x1c)
        residual!(b1c, x1c, nothing, parameters(prob1c), int1c)
        @test isapprox(b1c, ref_box_residual(x1c, cache(int1c), prob1c); rtol = 8 * eps(T))
        if Base.JLOptions().check_bounds != 1
            @test min_allocated(residual!, b1c, x1c, nothing, parameters(prob1c), int1c) ==
                  0
        end

        # Batched D-partial Dual Hessian for coupled VectorWave density (D = 2, β != 0)
        vw_params = (c = T(0.7), m = T(1.3), β = T(0.6))
        vw_dens = VectorWave.vector_density(; params = vw_params, D = 2, m = vw_params.m,
            β = vw_params.β)
        u_bar = (T(0.4), T(-0.7))
        v_bar = (T(0.2), T(-0.3))
        w_bar = (T(-0.5), T(0.1))
        H = Matrix{T}(undef, 2, 2)
        MultisymplecticIntegrators.box_potential_hessian!(
            H, vw_dens, u_bar, v_bar, w_bar, vw_params, Val(2))
        # L = ½(v₁² + v₂²) - ½c²(w₁² + w₂²) - ½m²(u₁² + u₂²) - ¼β(u₁² + u₂²)²
        # ∂L/∂u_d = -(m² + β(u₁² + u₂²)) u_d
        # ∂²L/(∂u_d ∂u_e) = -(m² + β(u₁² + u₂²)) δ_{de} - 2β u_d u_e
        r2 = u_bar[1]^2 + u_bar[2]^2
        H_exact = T[-(vw_params.m^2 + vw_params.β * r2) - 2 * vw_params.β * u_bar[1]^2 -2 * vw_params.β * u_bar[1] * u_bar[2];
                    -2 * vw_params.β * u_bar[2] * u_bar[1] -(vw_params.m^2 + vw_params.β * r2) - 2 * vw_params.β * u_bar[2]^2]
        @test eltype(H) === T
        @test isapprox(H, H_exact; rtol = 8 * eps(T))

        # D = 3 (Val(3)) and D = 4 (scalar & coupled fallback branches in box_residual!)
        for D in (3, 4), coupled in (false, true)

            pars = (c = T(0.7), m = T(0.4))
            dens = coupled ?
                   VectorWave.vector_density(; params = pars, D = D, m = pars.m, β = T(0.5)) :
                   Wave.density(; params = pars, m = pars.m)
            ics_fn(xs, _) = (
                u = [T(0.2) * d * sin(T(π) * x) for x in xs, d in 1:D],
                v = [T(0.1) * d * cos(T(π) * x) for x in xs, d in 1:D],
                w = [T(0.2) * d * T(π) * cos(T(π) * x) for x in xs, d in 1:D])
            bcs_fn(t, _) = (
                left = (u = zeros(T, D), v = [T(0.1) * d for d in 1:D]),
                right = (u = zeros(T, D), v = [T(-0.1) * d for d in 1:D]))
            probD = LagrangianPDEProblem(dens; D = D, ics_function = ics_fn,
                bcs_function = bcs_fn, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = (zero(T), one(T)), xstep = T(0.2), params = pars)
            intD = GeometricIntegrator(probD, BoxScheme())
            cD = cache(intD)
            cD.u .= T.(2 .* rand(Xoshiro(40 + D), length(cD.u)) .- 1)
            cD.v .= T.(2 .* rand(Xoshiro(50 + D), length(cD.v)) .- 1)
            cD.w .= T.(2 .* rand(Xoshiro(60 + D), length(cD.w)) .- 1)
            xD = T.(2 .* rand(Xoshiro(70 + D), length(nlsolution(intD))) .- 1)
            bD = similar(xD)
            MultisymplecticIntegrators.box_residual!(bD, xD, cD, probD, nothing)
            @test eltype(bD) === T
            @test isapprox(bD, ref_box_residual(xD, cD, probD); rtol = 8 * eps(T))
            # D == 3 takes the static Val(3) fast path with zero allocations (for both scalar & coupled)
            if D == 3 && Base.JLOptions().check_bounds != 1
                @test min_allocated(residual!, bD, xD, nothing, parameters(probD), intD) ==
                      0
            end
            runD = integrate(intD)
            @test all(runD.stats.converged)
        end

        # Hostile inputs: 3e±8 scaling and NaN / Inf / -Inf propagation
        prob_edge = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.2))
        int_edge = GeometricIntegrator(prob_edge, BoxScheme())
        c_edge = cache(int_edge)
        u0 = T.(2 .* rand(Xoshiro(81), length(c_edge.u)) .- 1)
        v0 = T.(2 .* rand(Xoshiro(82), length(c_edge.v)) .- 1)
        w0 = T.(2 .* rand(Xoshiro(83), length(c_edge.w)) .- 1)
        x0 = T.(2 .* rand(Xoshiro(84), length(nlsolution(int_edge))) .- 1)
        b_edge = similar(x0)
        for s in (T(3e8), T(3e-8))
            c_edge.u .= s .* u0
            c_edge.v .= s .* v0
            c_edge.w .= s .* w0
            xs = s .* x0
            MultisymplecticIntegrators.box_residual!(b_edge, xs, c_edge, prob_edge, nothing)
            @test eltype(b_edge) === T
            @test all(isfinite, b_edge)
            @test isapprox(b_edge, ref_box_residual(xs, c_edge, prob_edge); rtol = 8 *
                                                                                   eps(T))
        end
        c_edge.u .= u0
        c_edge.v .= v0
        c_edge.w .= w0
        for bad in (T(NaN), T(Inf), -T(Inf))
            xbad = copy(x0)
            xbad[1] = bad
            MultisymplecticIntegrators.box_residual!(
                b_edge, xbad, c_edge, prob_edge, nothing)
            @test eltype(b_edge) === T
            @test any(!isfinite, b_edge)
        end

        # Non-finite forcing stays out of ForwardDiff.jacobian partials via `value(λ)`
        J_unforced = ForwardDiff.jacobian(
            (b, y) -> residual!(b, y, nothing, parameters(prob_edge), int_edge),
            similar(x0), x0)
        for bad in (T(NaN), T(Inf), -T(Inf))
            prob_badf = LagrangianPDEProblem(prob_edge.density; D = 1,
                ics_function = prob_edge.ics_function,
                bcs_function = prob_edge.bcs_function,
                forcing = (t, x, p) -> bad,
                timespan = prob_edge.timespan, timestep = prob_edge.timestep,
                xspan = prob_edge.xspan, xstep = prob_edge.xstep,
                params = prob_edge.params)
            int_badf = GeometricIntegrator(prob_badf, BoxScheme())
            c_badf = cache(int_badf)
            c_badf.u .= u0
            c_badf.v .= v0
            c_badf.w .= w0
            sol_badf = solutionstep(int_badf, GeometricSolution(prob_badf)[0])
            J_badf = ForwardDiff.jacobian(
                (b, y) -> residual!(b, y, sol_badf, parameters(prob_badf), int_badf),
                similar(x0), x0)
            @test eltype(J_badf) === T
            @test all(isfinite, J_badf)
            @test isapprox(J_badf, J_unforced; rtol = 8 * eps(T))
        end
    end

    @testset "Sparse Jacobian, sparse box_tangent_steps, chord Newton, and scaling" begin
        M = MultisymplecticIntegrators

        # Dense reference tangent solver for box_tangent_steps verification
        function ref_dense_box_tangent_steps(problem::LagrangianPDEProblem{T}, λ::T, c²::T,
                state0, state1, δz0s::NTuple{K, Any}) where {T, K}
            grid = xgrid(problem)
            bg = box_grid(problem)
            nx, D, nunk = bg.nx, bg.D, bg.unknowns
            ntotal = D * nx
            h = timestep(problem)
            rows = 3 * (nx - 1)
            A = zeros(T, nunk, nunk)
            B = zeros(T, nunk, K)
            H = Matrix{T}(undef, D, D)
            inv_2h = inv(2 * h)
            quarter = T(0.25)
            for j in 1:(nx - 1)
                dx = grid[j + 1] - grid[j]
                inv_2dx = inv(2 * dx)
                x_mid = (grid[j] + grid[j + 1]) / 2
                bp = point_parameters(problem.params, x_mid)
                u_bar = ntuple(
                    e -> M.box_corner_mean(state0.u, state1.u, e, j, nx), D)
                v_bar = ntuple(
                    e -> M.box_corner_mean(state0.v, state1.v, e, j, nx), D)
                w_bar = ntuple(
                    e -> M.box_corner_mean(state0.w, state1.w, e, j, nx), D)
                M.box_potential_hessian!(
                    H, problem.density, u_bar, v_bar, w_bar, bp, Val(D))
                for d in 1:D
                    offset = (d - 1) * rows
                    r1 = offset + 3 * (j - 1) + 1
                    r2 = r1 + 1
                    r3 = r1 + 2
                    j > 1 && (A[r1, M.box_v_index(d, j, nx)] += λ * inv_2h)
                    A[r1, M.box_v_index(d, j + 1, nx)] += λ * inv_2h
                    A[r1, M.box_w_index(d, j, nx)] += λ * c² * inv_2dx
                    A[r1, M.box_w_index(d, j + 1, nx)] -= λ * c² * inv_2dx
                    for e in 1:D
                        hde = quarter * H[d, e]
                        j > 1 && (A[r1, M.box_u_index(e, j, nx)] -= hde)
                        j + 1 < nx && (A[r1, M.box_u_index(e, j + 1, nx)] -= hde)
                    end
                    j > 1 && (A[r2, M.box_u_index(d, j, nx)] += inv_2h)
                    j + 1 < nx && (A[r2, M.box_u_index(d, j + 1, nx)] += inv_2h)
                    j > 1 && (A[r2, M.box_v_index(d, j, nx)] -= quarter)
                    A[r2, M.box_v_index(d, j + 1, nx)] -= quarter
                    j > 1 && (A[r3, M.box_u_index(d, j, nx)] -= inv_2dx)
                    j + 1 < nx && (A[r3, M.box_u_index(d, j + 1, nx)] += inv_2dx)
                    A[r3, M.box_w_index(d, j, nx)] -= quarter
                    A[r3, M.box_w_index(d, j + 1, nx)] -= quarter
                    i0 = (d - 1) * nx + j
                    i1 = i0 + 1
                    for k in 1:K
                        δ = δz0s[k]
                        hsum = zero(T)
                        for e in 1:D
                            ie0 = (e - 1) * nx + j
                            hsum += H[d, e] * (δ.u[ie0] + δ.u[ie0 + 1])
                        end
                        B[r1, k] = λ * inv_2h * (δ.v[i0] + δ.v[i1]) +
                                   λ * c² * inv_2dx * (δ.w[i1] - δ.w[i0]) +
                                   quarter * hsum
                        B[r2, k] = inv_2h * (δ.u[i0] + δ.u[i1]) +
                                   quarter * (δ.v[i0] + δ.v[i1])
                        B[r3, k] = inv_2dx * (δ.u[i0] - δ.u[i1]) +
                                   quarter * (δ.w[i0] + δ.w[i1])
                    end
                end
            end
            X = A \ B
            steps = ntuple(Val(K)) do k
                u1 = zeros(T, ntotal)
                v1 = zeros(T, ntotal)
                w1 = zeros(T, ntotal)
                for d in 1:D, j in 1:nx

                    idx = (d - 1) * nx + j
                    (j > 1 && j < nx) && (u1[idx] = X[M.box_u_index(d, j, nx), k])
                    j > 1 && (v1[idx] = X[M.box_v_index(d, j, nx), k])
                    w1[idx] = X[M.box_w_index(d, j, nx), k]
                end
                (u = u1, v = v1, w = w1)
            end
            return steps, cond(Float64.(A))
        end

        @testset "Sparsity completeness, sparse-vs-dense solves, and sparse tangents, $T" for T in (
            Float64, Float32)
            p_wave = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xstep = T(0.1))
            p_sg = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)),
                timestep = T(0.05), xstep = T(0.1))
            p_vw_base = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xstep = T(0.1))
            p_vw_coupled = LagrangianPDEProblem(
                VectorWave.vector_density(; params = parameters(p_vw_base), D = 2,
                    β = T(0.6));
                D = 2, ics_function = p_vw_base.ics_function,
                bcs_function = p_vw_base.bcs_function, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xspan = xspan(p_vw_base), xstep = T(0.1),
                params = parameters(p_vw_base))
            # Edge case: nx = 2 (single box, zero interior u unknowns)
            p_onebox = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xstep = one(T))

            # 1. Structural sparsity completeness against dense ForwardDiff.jacobian
            for (label, prob) in (("Wave", p_wave), ("SineGordon", p_sg),
                ("VectorWave scalar", p_vw_base), ("VectorWave coupled", p_vw_coupled),
                ("single box nx=2", p_onebox))
                int = GeometricIntegrator(prob, BoxScheme(); solver = GS.Picard())
                P = M.slab_sparsity_pattern(method(int), int.caches)
                n = box_grid(prob).unknowns
                @test P isa M.SparseMatrixCSC{Bool, Int}
                @test size(P) == (n, n)
                c = cache(int)
                c.u .= T.(2 .* rand(Xoshiro(201), length(c.u)) .- 1)
                c.v .= T.(2 .* rand(Xoshiro(202), length(c.v)) .- 1)
                c.w .= T.(2 .* rand(Xoshiro(203), length(c.w)) .- 1)
                x = T.(2 .* rand(Xoshiro(204), n) .- 1)
                y = similar(x)
                cfg = ForwardDiff.JacobianConfig(nothing, y, x, ForwardDiff.Chunk{1}())
                J_dense = ForwardDiff.jacobian(
                    (b, z) -> residual!(b, z, nothing, parameters(prob), int),
                    y, x, cfg, Val(false))
                @test all(iszero(J_dense[i, j]) || P[i, j] for i in 1:n, j in 1:n)
                if prob === p_vw_base
                    half = n ÷ 2
                    @test all(!, P[1:half, (half + 1):end])
                    @test all(!, P[(half + 1):end, 1:half])
                elseif prob === p_vw_coupled
                    half = n ÷ 2
                    @test any(!iszero, J_dense[1:half, (half + 1):end])
                    @test any(P[1:half, (half + 1):end])
                end
            end

            # 2. Sparse vs dense BoxScheme integration agreement to 8 * eps(T)
            dense_newton = GS.Newton(; linsolve = GS.LUFactorization(),
                globalization = GS.DogLeg(), jacobian = M.AutoForwardDiff())
            for prob in (p_wave, p_sg, p_vw_coupled)
                int_sp = GeometricIntegrator(prob, BoxScheme())
                expected_ls = T === Float64 ? GS.UMFPACKFactorization : GS.LUFactorization
                @test solver(int_sp).method.jacobian isa M.AutoSparse
                @test solver(int_sp).method.linsolve isa expected_ls
                res_sp = integrate(int_sp)
                res_dn = integrate(prob, BoxScheme(); solver = dense_newton)
                @test all(res_sp.stats.converged)
                @test eltype(res_sp.solution.u[end]) === T
                @test isapprox(res_sp.solution.u[end], res_dn.solution.u[end];
                    rtol = 8 * eps(T))
            end

            # 3. Chord Newton (Backtracking + reuse = 3 + keep_factor = true) on BoxScheme
            int_chord = GeometricIntegrator(p_sg, BoxScheme();
                solver = GS.Newton(; globalization = GS.Backtracking(), reuse = 3,
                    keep_factor = true))
            res_chord = integrate(int_chord)
            res_ref = integrate(p_sg, BoxScheme(); solver = dense_newton)
            @test all(res_chord.stats.converged)
            @test eltype(res_chord.solution.u[end]) === T
            @test isapprox(res_chord.solution.u[end], res_ref.solution.u[end];
                rtol = 8 * eps(T))

            # 4. Sparse/banded box_tangent_steps vs dense reference (including Float32 native banded solve)
            for prob in (p_wave, p_sg, p_vw_coupled, p_onebox)
                res = integrate(prob, BoxScheme())
                λ, c² = M.check_box_density(prob)
                s0, s1 = res.traces[1], res.traces[2]
                bg = box_grid(prob)
                ntot = bg.D * bg.nx
                δ1 = (u = T.(rand(Xoshiro(301), ntot)), v = T.(rand(Xoshiro(302), ntot)),
                    w = T.(rand(Xoshiro(303), ntot)))
                δ2 = (u = T.(rand(Xoshiro(304), ntot)), v = T.(rand(Xoshiro(305), ntot)),
                    w = T.(rand(Xoshiro(306), ntot)))
                sp_out = M.box_tangent_steps(prob, λ, c², s0, s1, (δ1, δ2))
                dn_out, cond_A = ref_dense_box_tangent_steps(prob, λ, c², s0, s1, (δ1, δ2))
                # Forward-error bound between distinct direct LU pivotings (UMFPACK / banded vs dense)
                rtol_lu = 8 * eps(T) * max(one(T), T(cond_A))
                for k in 1:2, f in (:u, :v, :w)

                    @test eltype(getfield(sp_out[k], f)) === T
                    @test isapprox(getfield(sp_out[k], f), getfield(dn_out[k], f);
                        rtol = rtol_lu)
                end
                # Zero tangent δ = 0 produces exact zeros of element type T
                δzero = (u = zeros(T, ntot), v = zeros(T, ntot), w = zeros(T, ntot))
                (sp_zero,) = M.box_tangent_steps(prob, λ, c², s0, s1, (δzero,))
                for f in (:u, :v, :w)
                    @test eltype(getfield(sp_zero, f)) === T
                    @test all(iszero, getfield(sp_zero, f))
                end
                # Non-power-of-two scaling (3e8 and 3e-8) agrees with dense reference
                if prob === p_wave || prob === p_vw_coupled
                    for sc in (T(3e8), T(3e-8))
                        δs = (u = sc .* δ1.u, v = sc .* δ1.v, w = sc .* δ1.w)
                        (sp_s,) = M.box_tangent_steps(prob, λ, c², s0, s1, (δs,))
                        (dn_s,), _ = ref_dense_box_tangent_steps(prob, λ, c², s0, s1, (δs,))
                        for f in (:u, :v, :w)
                            @test eltype(getfield(sp_s, f)) === T
                            @test all(isfinite, getfield(sp_s, f))
                            @test isapprox(getfield(sp_s, f), getfield(dn_s, f);
                                rtol = rtol_lu)
                        end
                    end
                end
                # Empty tangent tuple K = 0 returns ()
                @test M.box_tangent_steps(prob, λ, c², s0, s1, ()) === ()
                # Direct Float32 no-upcast seam check on _solve_box_tangent!
                if T === Float32 && prob === p_onebox
                    nunk_ob = bg.unknowns
                    A_ob = M.sparse(1:nunk_ob, 1:nunk_ob, fill(Float32(2), nunk_ob),
                        nunk_ob, nunk_ob)
                    B_ob = ones(Float32, nunk_ob, 1)
                    X_ob = M._solve_box_tangent!(A_ob, B_ob, bg.nx, bg.D)
                    @test X_ob isa Matrix{Float32}
                end
                # Non-finite Inf tangent is refused before reaching box_tangent_steps
                if prob === p_onebox
                    δ_inf = (u = fill(T(Inf), ntot), v = copy(δ1.v), w = copy(δ1.w))
                    @test_throws r"^ArgumentError: δz1_0\.u contains non-finite values$" multisymplectic_residual(
                        prob, BoxScheme(), s0, s1, δ_inf, δ2)
                end
            end
        end

        @testset "BigFloat BoxScheme and box_tangent_steps smoke test" begin
            T = BigFloat
            for xs in (T(0.25), one(T))
                p_bf = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
                    timestep = T(0.05), xstep = xs)
                int_bf = GeometricIntegrator(p_bf, BoxScheme())
                @test solver(int_bf).method.jacobian isa M.AutoSparse
                @test solver(int_bf).method.linsolve isa GS.LUFactorization
                res_bf = integrate(int_bf)
                @test all(res_bf.stats.converged)
                @test eltype(res_bf.solution.u[end]) === BigFloat
                λ, c² = M.check_box_density(p_bf)
                s0, s1 = res_bf.traces[1], res_bf.traces[2]
                ntot = box_grid(p_bf).nx
                δ = (u = T.(rand(Xoshiro(401), ntot)), v = T.(rand(Xoshiro(402), ntot)),
                    w = T.(rand(Xoshiro(403), ntot)))
                (sp_bf,) = M.box_tangent_steps(p_bf, λ, c², s0, s1, (δ,))
                (dn_bf,), _ = ref_dense_box_tangent_steps(p_bf, λ, c², s0, s1, (δ,))
                for f in (:u, :v, :w)
                    @test eltype(getfield(sp_bf, f)) === BigFloat
                    @test isapprox(getfield(sp_bf, f), getfield(dn_bf, f);
                        rtol = 8 * eps(BigFloat))
                end
                @test M.box_tangent_steps(p_bf, λ, c², s0, s1, ()) === ()
            end
        end

        @testset "ComplexF64 _solve_box_tangent! direct sparse LU" begin
            nx, D = 5, 1
            nunk = 3 * D * (nx - 1)
            rng = Xoshiro(617)
            I_c = Int[]
            J_c = Int[]
            V_c = ComplexF64[]
            for i in 1:nunk
                push!(I_c, i)
                push!(J_c, i)
                push!(V_c, ComplexF64(4.0 + 0.1 * i, 1.5 - 0.05 * i))
                if i > 1
                    push!(I_c, i)
                    push!(J_c, i - 1)
                    push!(V_c, ComplexF64(0.3, -0.25))
                end
                if i < nunk
                    push!(I_c, i)
                    push!(J_c, i + 1)
                    push!(V_c, ComplexF64(-0.4, 0.35))
                end
            end
            A_c = M.sparse(I_c, J_c, V_c, nunk, nunk)
            B_orig = complex.(2.0 .* rand(rng, nunk, 2) .- 1.0,
                2.0 .* rand(rng, nunk, 2) .- 1.0)
            B_c = copy(B_orig)
            X_ref = Matrix(A_c) \ B_orig
            X_c = @inferred M._solve_box_tangent!(A_c, B_c, nx, D)
            @test X_c === B_c
            @test X_c isa Matrix{ComplexF64}
            @test isapprox(X_c, X_ref; rtol = 8 * eps(Float64))
            B_empty = Matrix{ComplexF64}(undef, nunk, 0)
            X_empty = @inferred M._solve_box_tangent!(A_c, B_empty, nx, D)
            @test X_empty === B_empty && size(X_empty) == (nunk, 0)
        end

        @testset "O(n) sparsity scaling and sub-quadratic box_tangent_steps allocation at nx = 160" begin
            nnzs = Int[]
            for nx in (40, 160)
                p = Wave.problem(T = Float64, timespan = (0.0, 0.1), timestep = 0.05,
                    xstep = 1.0 / (nx - 1))
                int = GeometricIntegrator(p, BoxScheme())
                P = M.slab_sparsity_pattern(method(int), int.caches)
                @test P isa M.SparseMatrixCSC{Bool, Int}
                @test solver(int).state.J isa M.SparseMatrixCSC{Float64, Int}
                push!(nnzs, count(identity, P))
                if nx == 160
                    nunk = box_grid(p).unknowns
                    @test count(identity, P) / (nunk * nunk) < 0.01
                end
            end
            @test nnzs[2] / nnzs[1] < 5.0

            function _measure_box_tangent(::Type{T}, nx::Int) where {T}
                p = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
                    timestep = T(0.05), xstep = one(T) / T(nx - 1))
                res = integrate(p, BoxScheme())
                @test all(res.stats.converged)
                λ, c² = M.check_box_density(p)
                bg = box_grid(p)
                @test bg.nx == nx
                ntot = bg.D * bg.nx
                δ1 = (u = T.(rand(Xoshiro(501), ntot)), v = T.(rand(Xoshiro(502), ntot)),
                    w = T.(rand(Xoshiro(503), ntot)))
                δ2 = (u = T.(rand(Xoshiro(504), ntot)), v = T.(rand(Xoshiro(505), ntot)),
                    w = T.(rand(Xoshiro(506), ntot)))
                dense_bytes = sizeof(T) * bg.unknowns^2
                alloc = min_allocated(M.box_tangent_steps, p, λ, c²,
                    res.traces[1], res.traces[2], (δ1, δ2))
                return alloc, dense_bytes, δ1.u
            end
            for T in (Float64, Float32)
                alloc160, dense160, ctrl = _measure_box_tangent(T, 160)
                # skipped where a run forces `--check-bounds=yes`
                if Base.JLOptions().check_bounds != 1
                    @test min_allocated(collect, ctrl) > 0
                    if T === Float32
                        # Native-Float32 LAPACK banded LU stays well under dense_bytes / 4
                        @test alloc160 < dense160 ÷ 4
                    else
                        # UMFPACK sparse LU stays below dense_bytes at nx = 160 and scales O(n)
                        @test alloc160 < (3 * dense160) ÷ 4
                        alloc320, dense320, _ = _measure_box_tangent(T, 320)
                        @test alloc320 < dense320 ÷ 3
                        @test alloc320 / alloc160 < 2.5
                    end
                end
            end
        end
    end
end
