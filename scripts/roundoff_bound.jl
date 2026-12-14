# The round-off bound of the residual against the residual floor, on the cases of
# `scripts/tolerance_floors.jl` and on `Wave` with scaled data and with a refined mesh. One element
# type and one mode per run, every case in it:
#
#     julia --startup-file=no --project=scripts scripts/roundoff_bound.jl <Float64|Float32> <default|floor>
#
# `default` runs each case at its default options. `floor` runs it at `f_abstol = f_reltol = 0`
# and a cap of 50 iterations, with a solve that ignores the round-off bound, so that each step
# stops at the floor of its residual; the step still records its bound, and `res/bound` is then
# the largest ratio of a floor to its bound (the direct linear solve takes its two solves in both
# modes). A run on a tree that has no round-off bound runs the same cases at that tree's options.
# Each case prints its return code, the convergence of each step, the largest residual, the
# largest bound, the largest ratio of a step's residual to its bound, and the error of the field at
# the last step against the exact solution, absolute and divided by the scale `s` of the data.
#
# The cases, `Wave` and its relatives at their default parameters unless a scale is named:
#
# - `tbs-*`, `sym-*`, `box-*`, `direct-*`: the cases of `scripts/tolerance_floors.jl`;
# - `weak-cells=n`: sine-Gordon at `timestep = xstep = 0.05`, three steps,
#   `TensorBSplineAnsatz(degree = 2, ncells = (2, n), n = 3, x_boundary = Free())` under
#   `WeakInitialAndBoundaryConditions(multiplier_basis = :bspline)`;
# - `scale-direct-s=…`, `scale-tbs-s=…`: `Wave` on `[0, 1]` with `A1 = B1 = 0.8 s`, at
#   `xstep = 0.25`, three steps of `0.05`, `TensorBSplineAnsatz(degree = 2, ncells = (2, 4), n = 3)`
#   under `CoefficientRestriction()`, with and without `linear_solver = true`;
# - `scale-box-s=…`: the same `Wave` at `timestep = xstep = 0.05`, four steps of the box scheme;
# - `scale-fb-s=…`: the same `Wave` at `h = xstep = 0.05`, two steps of the fixed-boundary network
#   of `scripts/tolerance_floors.jl` (case `fb-wave`), and `fb-sinegordon`, that network's case
#   `fb-sinegordon` there;
# - `mesh-box-xstep=…`: `Wave` at `timestep = 0.05`, four steps of the box scheme.
#
# Measured with Julia 1.13.5, GeometricIntegratorsBase 0.8.1 and GeometricSolvers 0.1.9, every case
# in both element types: every case ends `Success` with every step converged in `default`, on this
# tree and at `518e19c`, whose defaults are relative tolerances alone, with the same error of the
# field at the last step, except the `Float32` fixed-boundary cases, whose error is smaller here.
# The largest ratios of `floor` are in the docstring of `default_options`.
using MultisymplecticIntegrators, GeometricIntegratorsBase, Symbolics, SimpleSplines
using Logging, Printf

const M = MultisymplecticIntegrators

@variables t x p[1:3] s[1:6]

length(ARGS) == 2 || error("usage: roundoff_bound.jl <Float64|Float32> <default|floor>")
T = ARGS[1] == "Float32" ? Float32 :
    ARGS[1] == "Float64" ? Float64 :
    error("the element type is Float64 or Float32, got $(ARGS[1])")
mode = ARGS[2]
mode in ("default", "floor") || error("the mode is default or floor, got $mode")

const BOUNDED = isdefined(M, :has_roundoff_bound)
if mode == "floor" && BOUNDED
    # each step of a round-off family evaluates and records its bound at the zero tolerances that
    # the floor mode names, and the solve ignores it
    M.roundoff_bounded(int::GeometricIntegrator) = M.has_roundoff_bound(M.method(int))
    function M.solve_bounded!(int::GeometricIntegrator, sol, params, bound)
        M.solve_step!(int, sol, params)
    end
end

function wave(T; scale = 1, span = 0.15, timestep = 0.05, xstep = 0.05)
    params = merge(Wave.default_parameters(), (A1 = 0.8 * scale, B1 = 0.8 * scale))
    return Wave.problem(T = T, params = params, timespan = (zero(T), T(span)),
        timestep = T(timestep), xspan = (zero(T), one(T)), xstep = T(xstep))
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

function fb(T)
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

const CASES = Pair{String, Any}[
    "tbs-wave" => T -> (wave(T; span = 0.25),
        SpaceTimeGalerkin(tbs(T), CoefficientRestriction(); initial_guess = Continuation())),
    "tbs-sinegordon" => T -> (
        SineGordon.problem(T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
            xstep = T(0.05)),
        SpaceTimeGalerkin(tbs(T; xb = Free()), CoefficientRestriction())),
    "tbs-vectorwave" => T -> (
        VectorWave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
            xstep = T(0.05)),
        SpaceTimeGalerkin(tbs(T), CoefficientRestriction())),
    "sym-travelling" => travelling,
    "sym-vector" => travelling_vector,
    "box-wave" => T -> box(T, Wave.problem),
    "box-vectorwave" => T -> box(T, VectorWave.problem),
    "box-sinegordon" => T -> box(T, SineGordon.problem),
    "direct-wave" => T -> (wave(T; span = 0.25, xstep = 0.25),
        SpaceTimeGalerkin(tbs(T; ncells = (2, 4)), CoefficientRestriction();
            linear_solver = true)),
    "direct-vectorwave" => T -> (
        VectorWave.problem(T = T, timespan = (zero(T), T(0.25)), timestep = T(0.05),
            xstep = T(0.25)),
        SpaceTimeGalerkin(tbs(T; ncells = (2, 4)), CoefficientRestriction();
            linear_solver = true))]

for cells in (2, 4, 8)
    push!(CASES,
        "weak-cells=$cells" =>
            T -> (
                SineGordon.problem(
                    T = T, timespan = (zero(T), T(0.15)), timestep = T(0.05),
                    xstep = T(0.05)),
                SpaceTimeGalerkin(tbs(T; ncells = (2, cells), xb = Free()),
                    WeakInitialAndBoundaryConditions(multiplier_basis = :bspline))))
end

const SCALES = (1, 13, 26, 52, 100, 130, 1e3, 1e4)
for sc in SCALES, direct in (true, false)

    push!(CASES,
        "scale-$(direct ? "direct" : "tbs")-s=$sc" =>
            T -> (wave(T; scale = sc, xstep = 0.25),
                SpaceTimeGalerkin(tbs(T; ncells = (2, 4)), CoefficientRestriction();
                    linear_solver = direct)))
end
for sc in SCALES
    push!(CASES, "scale-box-s=$sc" => T -> (wave(T; scale = sc, span = 0.2), BoxScheme()))
end
for sc in (1e-4, 1e-2, 1, 100, 1e4)
    push!(CASES, "scale-fb-s=$sc" => T -> (wave(T; scale = sc, span = 0.1), fb(T)))
end
push!(CASES,
    "fb-sinegordon" =>
        T -> (
            SineGordon.problem(T = T, timespan = (zero(T), T(0.2)), timestep = T(0.1),
                xstep = T(0.05), xspan = (zero(T), one(T))),
            fb(T)))
for h in (0.05, 0.01, 0.005, 0.0025)
    push!(CASES, "mesh-box-xstep=$h" => T -> (wave(T; span = 0.2, xstep = h), BoxScheme()))
end

g(v) = @sprintf("%.3g", Float64(v))

function scale_of(name)
    m = match(r"-s=([0-9.e+]+)$", name)
    return m === nothing ? 1.0 : parse(Float64, m.captures[1])
end

println("### T=$T mode=$mode bounded=$BOUNDED")
for (name, build) in CASES
    problem, method = build(T)
    kwargs = mode == "floor" ?
             (f_abstol = zero(T), f_reltol = zero(T), max_iterations = 50) :
             NamedTuple()
    t0 = time()
    result = try
        with_logger(NullLogger()) do
            integrate(problem, method; kwargs...)
        end
    catch err
        println(rpad(name, 22), " threw ", sprint(showerror, err)[1:min(end, 160)])
        continue
    end
    st = result.stats
    bounds = haskey(st, :bounds) ? st.bounds : fill(T(NaN), length(st.residuals))
    errs = solution_error(problem, result)
    err = errs === nothing || isempty(errs) ? NaN : last(errs)
    println(rpad(name, 22), " ", rpad(string(result.solution.retcode), 24),
        " conv=", join(Int.(st.converged)), " iters=", join(st.iterations, ","),
        " res=", g(maximum(st.residuals; init = zero(T))),
        " bound=", g(maximum(bounds; init = zero(T))),
        " res/bound=", g(maximum(st.residuals ./ bounds; init = zero(T))),
        " err=", g(err), " err/s=", g(err / scale_of(name)),
        " time=", round(time() - t0; digits = 1), "s")
    flush(stdout)
end
