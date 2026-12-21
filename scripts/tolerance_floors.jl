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
# The round-off families (`tbs-*`, `box-*`, `direct-*` and `fb-*`) converge at their
# round-off bound. The measured ratios are in the docstring of `default_options`.
using MultisymplecticIntegrators, GeometricIntegratorsBase, SimpleSplines
using Logging, Printf

const M = MultisymplecticIntegrators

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
