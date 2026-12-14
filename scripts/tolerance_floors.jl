# The residual floor of each solver family against the round-off bound of its steps, the
# measurement behind the defaults of `default_options`. One case in one element type per run:
#
#     julia --startup-file=no --project=scripts scripts/tolerance_floors.jl <case> <Float64|Float32>
#
# The case runs three times: at its default options; at `f_abstol = 0`, `f_reltol = 0` and a cap
# of 300 iterations, with a solve that does not stop at the round-off bound, so that each step
# stops at the floor of its residual; and the same at a cap of 50. Each run prints its return code,
# and the residual, `r₀`, their ratio, the round-off bound `β` of `roundoff_bound`, the ratio of
# the residual to `β`, the iterations and the convergence of each step; the floor run prints the
# median and the largest floor, and the largest ratio of a floor to its bound. The cases are the
# keys of `CASES` below.
#
# The round-off families (`tbs-*`, `sym-*`, `box-*`, `direct-*` and `fb-*`) converge at their
# round-off bound; the network ansatz (`net-*`) has none, and solves at `f_abstol = 8 eps(T)` and
# `f_reltol = √eps(T)`, the default of every other space-time method; its steps do not converge
# (K38, K39 in `KNOWN_ISSUES.md`). The measured ratios are in the docstring of `default_options`.
using MultisymplecticIntegrators, GeometricIntegratorsBase, Symbolics, SimpleSplines
using Logging, Printf

const M = MultisymplecticIntegrators

@variables t x p[1:3] s[1:6]

length(ARGS) == 2 ||
    error("usage: tolerance_floors.jl <case> <Float64|Float32>")
case = ARGS[1]
T = ARGS[2] == "Float32" ? Float32 :
    ARGS[2] == "Float64" ? Float64 :
    error("the element type is Float64 or Float32, got $(ARGS[2])")

function wave_p(T; D = 1, span = 0.25, xstep = 0.05)
    Wave.problem(T = T, D = D, timespan = (zero(T), T(span)), timestep = T(0.05),
        xstep = T(xstep))
end

function tbs(T; ncells = (2, 20), xb = Dirichlet())
    TensorBSplineAnsatz(degree = 2, ncells = ncells,
        xspan = (zero(T), one(T)), n = 3, x_boundary = xb)
end

function travelling(T)
    c = T(1) / 2
    span = (zero(T), T(2) * T(π))
    field(t, x, params) = sin(x - c * t)
    velocity(t, x, params) = -c * cos(x - c * t)
    slope(t, x, params) = cos(x - c * t)
    timespan = (zero(T), T(20) * T(π))
    params = (c = c,)
    solutions = (u = field_exact(field, 1), v = field_exact(velocity, 1),
        w = field_exact(slope, 1))
    problem = LagrangianPDEProblem(Wave.density(; params = params); D = 1,
        ics_function = (x, p) -> field_initial_data(solutions, x, p, 1, timespan[1]),
        bcs_function = (t, p) -> field_side_data(solutions, t, p, 1, span),
        solutions = solutions, timespan = timespan, timestep = T(4) * T(π), xspan = span,
        xstep = T(π) / 10, params = params)
    ansatz = SymbolicAnsatz(p[1] * sin(p[2] * x - p[3] * t), t, x, p;
        xspan = span, start = T[1, 1, 2π])
    return problem, SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
end

function stack(f, g)
    return function (t, x, p)
        x isa AbstractVector || return [f(t, x, p), g(t, x, p)]
        return vcat([f(t, xi, p) for xi in x], [g(t, xi, p) for xi in x])
    end
end

function travelling_vector(T)
    c = T(1) / 2
    span = (zero(T), T(2) * T(π))
    first(t, x, p) = sin(x - c * t)
    first_velocity(t, x, p) = -c * cos(x - c * t)
    first_slope(t, x, p) = cos(x - c * t)
    second(t, x, p) = T(1) / 2 * sin(2x - 2c * t)
    second_velocity(t, x, p) = -T(1) / 2 * 2c * cos(2x - 2c * t)
    second_slope(t, x, p) = T(1) / 2 * 2 * cos(2x - 2c * t)
    timespan = (zero(T), T(20) * T(π))
    params = (c = c,)
    solutions = (u = stack(first, second), v = stack(first_velocity, second_velocity),
        w = stack(first_slope, second_slope))
    problem = LagrangianPDEProblem(
        VectorWave.vector_density(; params = params, D = 2); D = 2,
        ics_function = (x, p) -> field_initial_data(solutions, x, p, 2, timespan[1]),
        bcs_function = (t, p) -> field_side_data(solutions, t, p, 2, span),
        solutions = solutions, timespan = timespan, timestep = T(4) * T(π), xspan = span,
        xstep = T(π) / 10, params = params)
    expressions = Num[s[1] * sin(s[2] * x - s[3] * t), s[4] * sin(s[5] * x - s[6] * t)]
    ansatz = SymbolicAnsatz(expressions, t, x, s;
        xspan = span, start = T[1, 1, 2π, T(1) / 2, 2, 4π])
    return problem, SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
end

function network(T; S = 10, mode = :all)
    SpaceTimeGalerkin(
        NetworkAnsatz(S = S, D = 1, mode = mode, xspan = (zero(T), one(T)), degree = 3,
            ncells = (2, 5)),
        WeakInitialAndBoundaryConditions();
        initial_guess = FitTo(InitialCondition(); method = OrthogonalGreedy()))
end

function fb(T, problem)
    SpaceTimeGalerkin(
        FixedBoundaryNetwork(
            Sx = 8, St = 10, bubble_form = :abg, xspan = (zero(T), one(T)),
            ncells = 20, nq = (6, 4)), FixedBoundary())
end

function box(T, P)
    (
        P(T = T, timespan = (zero(T), T(0.2)), timestep = T(0.05),
            xspan = (zero(T), one(T)), xstep = T(0.05)),
        BoxScheme())
end

const CASES = Dict(
    "tbs-wave" =>
        T -> (wave_p(T),
            SpaceTimeGalerkin(tbs(T), CoefficientRestriction();
                initial_guess = Continuation())),
    "tbs-sinegordon" =>
        T -> (
            SineGordon.problem(T = T, timespan = (zero(T), T(0.15)),
                timestep = T(0.05), xstep = T(0.05)),
            SpaceTimeGalerkin(tbs(T; xb = Free()), CoefficientRestriction())),
    "tbs-vectorwave" =>
        T -> (
            VectorWave.problem(T = T, timespan = (zero(T), T(0.25)),
                timestep = T(0.05), xstep = T(0.05)),
            SpaceTimeGalerkin(tbs(T), CoefficientRestriction())),
    "sym-travelling" => travelling,
    "sym-vector" => travelling_vector,
    "net-all" => T -> (wave_p(T), network(T)),
    "net-lastlayer" => T -> (wave_p(T), network(T; S = 20, mode = :last_layer)),
    "box-wave" => T -> box(T, Wave.problem),
    "box-vectorwave" => T -> box(T, VectorWave.problem),
    "box-sinegordon" => T -> box(T, SineGordon.problem),
    "direct-wave" =>
        T -> (wave_p(T; xstep = 0.25),
            SpaceTimeGalerkin(tbs(T; ncells = (2, 4)), CoefficientRestriction();
                linear_solver = true)),
    "direct-vectorwave" =>
        T -> (
            VectorWave.problem(T = T, timespan = (zero(T), T(0.25)),
                timestep = T(0.05), xstep = T(0.25)),
            SpaceTimeGalerkin(tbs(T; ncells = (2, 4)), CoefficientRestriction();
                linear_solver = true)),
    "fb-wave" =>
        T -> (
            p = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xstep = T(0.05), xspan = (zero(T), one(T)));
            (p, fb(T, p))),
    "fb-sinegordon" =>
        T -> (
            p = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)),
                timestep = T(0.1), xstep = T(0.05), xspan = (zero(T), one(T)));
            (p, fb(T, p))))

haskey(CASES, case) ||
    error("no case $case; the cases are $(join(sort(collect(keys(CASES))), ", "))")

e(v) = join((@sprintf("%.3g", Float64(a)) for a in v), " ")

function measure(label; kwargs...)
    problem, method = CASES[case](T)
    t0 = time()
    result = with_logger(NullLogger()) do
        integrate(problem, method; kwargs...)
    end
    st = result.stats
    println(
        "[$label] kwargs=$(NamedTuple(kwargs)) time=$(round(time() - t0; digits = 1))s",
        " retcode=$(result.solution.retcode) steps=$(length(st.residuals))")
    println("  residual = ", e(st.residuals))
    println("  r0       = ", e(st.initial_residuals))
    println("  ratio    = ", e(st.residuals ./ st.initial_residuals))
    println("  bound    = ", e(st.bounds))
    println("  res/bound= ", e(st.residuals ./ st.bounds))
    println("  iters    = ", join(st.iterations, " "))
    println("  converged= ", join(Int.(st.converged), ""))
    flush(stdout)
    return result
end

function median(v)
    w = sort(v)
    n = length(w)
    return isodd(n) ? w[(n + 1) ÷ 2] : (w[n ÷ 2] + w[n ÷ 2 + 1]) / 2
end

println("### case=$case T=$T")
measure("default")
# from here on each step of a round-off family evaluates and records its bound at the zero
# tolerances that the floor runs name, and the solve ignores it
M.roundoff_bounded(int::GeometricIntegrator) = M.has_roundoff_bound(M.method(int))
function M.solve_bounded!(int::GeometricIntegrator, sol, params, bound)
    M.solve_step!(int, sol, params)
end
floors = measure("floor"; f_abstol = zero(T), f_reltol = zero(T), max_iterations = 300)
measure("floor50"; f_abstol = zero(T), f_reltol = zero(T), max_iterations = 50)
f = Float64.(floors.stats.residuals)
r = f ./ Float64.(floors.stats.initial_residuals)
b = f ./ Float64.(floors.stats.bounds)
println(
    "  FLOOR median=$(@sprintf("%.3g", median(f))) max=$(@sprintf("%.3g", maximum(f)))",
    " spread=$(@sprintf("%.3g", maximum(f) / max(minimum(f), floatmin(Float64))))",
    " relmax=$(@sprintf("%.3g", maximum(r))) boundmax=$(@sprintf("%.3g", maximum(b)))")
