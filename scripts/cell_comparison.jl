# The error, the order, the energy and the jumps of the six cells of the manual's page *The
# space-time cells*, at one common step ratio and at the largest ratio of each cell, and the local
# law of each cell:
#
#   julia --startup-file=no --project=. scripts/cell_comparison.jl [--out <dir>] <part> ...
#
# The parts are `wave`, `kinks` and `law`. Each writes one file, `cells_<part>.md`, into
# `docs/src/assets/` or `<dir>`, and can run in a process of its own. The files name their
# conditions, and they rank no cell.
#
# Two problems on a periodic interval of the length L, both to T = 1.05 L with the speed c = 1:
#
# - `wave`: u_tt − u_xx = f with the manufactured solution exp(sin 2π(x − t/2)), L = 1;
# - `kinks`: u_tt − u_xx = −sin u with a kink and an antikink that travel with the speed 1/2,
#   u = π + 2 asin(k sn(κ(x − t/2), k)), k = 0.999, κ² = 4/3 and L = 4K(k)/κ. It is an exact
#   periodic solution, so no tail is cut.
#
# Both solutions travel without a change of shape, so their energies are constant, that of the
# forced wave too.

using GeometricBase: ntime, timestep
using LinearAlgebra: BLAS
using MultisymplecticIntegrators
using MultisymplecticIntegrators: CellBasis, cell_values, gauss_legendre,
                                  space_quadrature_nodes, space_quadrature_weights
using Printf

include(joinpath(@__DIR__, "..", "test", "helpers", "cell_problems.jl"))

const SPEED = 0.5                              # of both solutions
const PERIODS = 21 // 20                       # T / L
const COMMON = 3 // 40                         # the common step ratio c h/Δx
const RULE = 16                                # the Gauss nodes per direction of the errors
const MODULUS = 0.999                          # of the elliptic functions

# The cells of `CELLS` with their names in the tables, their own step ratios, and their sizes at the
# common and at their own ratio. The sizes of each cell enclose the densities of unknowns of the
# last cell, which the comparison reads.
const STUDY = (
    P3 = (label = "degree 3, (2, 2)", own = 7 // 20,
        common_sizes = (8, 12, 17, 25), own_sizes = (16, 24, 36, 54)),
    P4 = (label = "degree 4, (3, 3)", own = 21 // 80,
        common_sizes = (7, 10, 14, 20), own_sizes = (12, 18, 26, 38)),
    P5 = (label = "degree 5, (3, 3)", own = 7 // 40,
        common_sizes = (6, 9, 13, 18), own_sizes = (9, 13, 18, 26)),
    P5s = (label = "degree 5, (4, 3)", own = 7 // 40,
        common_sizes = (6, 9, 13, 18), own_sizes = (9, 13, 18, 26)),
    P4z = (label = "degree 4, (3, 3), pair `z^5`", own = 9 // 80,
        common_sizes = (7, 10, 14, 19), own_sizes = (6, 9, 12, 18, 24)),
    P4f = (label = "degree 4, (3, 3), pair `tanh`", own = 7 // 40,
        common_sizes = (7, 10, 14, 19), own_sizes = (10, 14, 20, 28)))

# The expected errors of `P4f` beside those of another cell. They are fixed before the runs, and no
# result changes them.
const STATEMENTS = (
    (ratio = "common", other = :P5, expected = "smaller"),
    (ratio = "own", other = :P5, expected = "smaller"),
    (ratio = "own", other = :P4, expected = "larger"),
    (ratio = "own", other = :P5s, expected = "larger"))
const FLOOR = 1e-10                            # errors below it enter no order and no ratio
const LAW_CELLS = 9
const LAW_STEP = 1e-5                          # the size of the differences of the law

# ---- the problems --------------------------------------------------------------------------------

# K(k) and the function z ↦ (sn, cn)(z, k) by the arithmetic-geometric mean.
function elliptic(k)
    a, g, c = [1.0], sqrt((1 - k) * (1 + k)), [k]
    while abs(last(c)) > eps()
        m = last(a)
        push!(a, (m + g) / 2)
        push!(c, (m - g) / 2)
        g = sqrt(m * g)
    end
    n = length(a) - 1
    function functions(z)
        φ = 2.0^n * a[end] * z
        for j in n:-1:1
            φ = (φ + asin(c[j + 1] / a[j + 1] * sin(φ))) / 2
        end
        return sincos(φ)
    end
    return π / (2 * a[end]), functions
end

# The profile `g` of a solution g(x − t/2) with its derivative, the length of the interval, the
# forcing and the density with its parameters.
struct Travelling{G, D, F, E, P}
    g::G
    dg::D
    L::Float64
    forcing::F
    density::E
    params::P
end

function wave()
    g(y) = exp(sinpi(2y))
    dg(y) = 2π * cospi(2y) * g(y)
    ddg(y) = 4π^2 * (cospi(2y)^2 - sinpi(2y)) * g(y)
    params = (c = 1.0,)
    return Travelling(g, dg, 1.0, (t, x, p) -> (SPEED^2 - 1) * ddg(x - SPEED * t),
        Wave.density(; params), params)
end

function kinks()
    K, functions = elliptic(MODULUS)
    κ = 1 / sqrt(1 - SPEED^2)
    # the argument stays within one period, where the recurrence loses no digits
    L = 4K / κ
    at(y) = functions(κ * (mod(y + L / 2, L) - L / 2))
    params = (c = 1.0,)
    return Travelling(y -> π + 2asin(MODULUS * at(y)[1]), y -> 2MODULUS * κ * at(y)[2], L,
        nothing, SineGordon.density(; params), params)
end

const PROBLEMS = (; wave, kinks)

exact(s::Travelling, t, x) = s.g(x - SPEED * t)

# The energy, constant in time, by the trapezoidal rule on a period.
function exact_energy(s::Travelling, n = 1024)
    x = (0:(n - 1)) .* (s.L / n)
    return s.L / n * sum(
        y -> energy_density(s.density, s.g(y), -SPEED * s.dg(y), s.dg(y), s.params), x)
end

# The unknowns of a cell: its coefficients, and the multipliers of its top and of its right face.
function cell_unknowns(name)
    degree, m, s, features = CELLS[name]
    return (degree + 1) * (degree + 2) ÷ 2 + (features === nothing ? 0 : 2) + m + s
end

# The numbers of a cell that go from one slab to the next: `u` and the momentum on its top face, `m`
# of each.
cell_stored(name) = 2 * CELLS[name][2]

# The number of steps to T, which has to be whole, so that the step ratio is exact.
function steps_of(ratio, N)
    n = PERIODS * N / ratio
    isinteger(n) || throw(ArgumentError(
        "$N cells at the step ratio $ratio do not end at T with a whole number of steps"))
    return Int(n)
end

# The two directions of the tangents, as `(u, v, w)` at `x`: an offset and three waves on the
# interval.
function direction(s::Travelling, d, x)
    a, b = ((0.3, 0.7), (1.1, 0.2))[d]
    q = 2π / s.L
    return (0.5 + sum(k -> cos(k * (q * x + a)), 1:3),
        q * sum(k -> k * cos(k * q * x + b * k^2), 1:3),
        -q * sum(k -> k * sin(k * (q * x + a)), 1:3))
end

# The problem on `N` cells at the step ratio `ratio`, with `ϵ` times the direction `d` added to the
# initial data. All its runs have one type, so they compile once.
function study_problem(s::Travelling, ratio, N; d = 1, ϵ = 0.0)
    steps = steps_of(ratio, N)
    T = Float64(PERIODS) * s.L
    add(f, i) = x -> f(x) + ϵ * direction(s, d, x)[i]
    return cell_problem(Float64, add(s.g, 1), add(x -> -SPEED * s.dg(x), 2), add(s.dg, 3);
        h = T / steps, density = s.density, params = s.params, xspan = (0.0, s.L),
        tspan = (0.0, T), forcing = s.forcing)
end

# ---- one run -------------------------------------------------------------------------------------

mean(x) = sum(x) / length(x)

# The errors, the energies and the jumps of a run, from the coefficients of its cells.
function measures(s::Travelling, problem, method, traces)
    a, h = ansatz(method), timestep(problem)
    basis, N, Δ = CellBasis(a, problem), ncells(a), s.L / ncells(a)
    x, w = gauss_legendre(RULE, Float64)
    z = 2 .* x .- 1
    inside = first(cell_values(basis, [(τ, ξ) for τ in z for ξ in z]))
    face(points) = first(cell_values(basis, points))
    top, bottom = face([(1.0, ξ) for ξ in z]), face([(-1.0, ξ) for ξ in z])
    right, left = face([(τ, 1.0) for τ in z]), face([(τ, -1.0) for τ in z])
    weights = [p * q for p in w for q in w]
    points = [(ξ, τ) for τ in x for ξ in x]
    at(k, ξ) = (k - 1 + ξ) * Δ
    slab_error, slab_size = zeros(length(traces)), zeros(length(traces))
    time_jump = space_jump = last_error = last_size = 0.0
    below = [exact(s, 0.0, at(k, ξ)) for ξ in x, k in 1:N]
    for (n, trace) in enumerate(traces)
        C, t = trace.coefficients, (n - 1) * h
        u = [exact(s, t + τ * h, at(k, ξ)) for (ξ, τ) in points, k in 1:N]
        slab_error[n] = sum(weights .* (inside * C .- u) .^ 2) / N
        slab_size[n] = sum(weights .* u .^ 2) / N
        time_jump += sum(w .* (bottom * C .- below) .^ 2) / N
        below = top * C
        space_jump += sum(w .* (right * C .- left * circshift(C, (0, -1))) .^ 2) / N
        if n == length(traces)
            u = [exact(s, n * h, at(k, ξ)) for ξ in x, k in 1:N]
            last_error, last_size = sum(w .* (below .- u) .^ 2), sum(w .* u .^ 2)
        end
    end
    size = mean(slab_size)
    nodes, quadrature = space_quadrature_nodes(a), space_quadrature_weights(a)
    energies = map(traces) do trace
        sum(eachindex(nodes)) do i
            quadrature[i] * energy_density(s.density, trace.u[i], trace.v[i], trace.w[i],
                s.params)
        end
    end
    tenth = max(1, length(traces) ÷ 10)
    return (error = sqrt(mean(slab_error) / size), last = sqrt(last_error / last_size),
        # the largest error of a slab, relative to its solution, which decides on a lost run
        largest = sqrt(maximum(slab_error ./ slab_size)),
        energy = maximum(energy_error(problem, method, traces)),
        drift = abs(mean(last(energies, tenth)) - mean(first(energies, tenth))) /
                exact_energy(s),
        time_jump = sqrt(time_jump / length(traces) / size),
        space_jump = sqrt(space_jump / length(traces) / size))
end

# Whether a run has all `steps` and each converged. A run that stops early has only the statistics
# of the steps before the stop, which can all be converged.
whole_run(run, steps) = length(run.traces) == steps && all(run.stats.converged)

# The status of a run, from whether it is whole and from its largest error of a slab.
function outcome(whole, largest)
    whole || return "not converged"
    return largest ≤ 10 ? "complete" : "lost"
end

# The run of the cell `name` with its measures. It is not specialised on the problem: the solve is
# a call at run time, which compiles in less time.
function study_run(@nospecialize(s::Travelling), name, ratio, N; options...)
    problem = study_problem(s, ratio, N)
    method = cell_method(CELLS[name], Float64, N; xspan = (0.0, s.L))
    seconds = @elapsed run = with_logger(() -> integrate(problem, method; options...), NullLogger())
    whole = whole_run(run, ntime(problem))
    m = whole ? measures(s, problem, method, run.traces) :
        NamedTuple{(:error, :last, :largest, :energy, :drift, :time_jump, :space_jump)}(
        ntuple(_ -> NaN, 7))
    unknowns = cell_unknowns(name)
    return (; name, ratio, N, steps = ntime(problem), m...,
        status = outcome(whole, m.largest),
        stored = cell_stored(name) * N, unknowns = unknowns * N,
        density = unknowns * N^2 / Float64(ratio), iterations = sum(run.stats.iterations), seconds)
end

# ---- orders and comparisons ----------------------------------------------------------------------

usable(r) = r.status == "complete" && r.error ≥ FLOOR

# The slope of log(error) over log(N) on the three finest sizes by least squares, or `NaN` where one
# of the three has no usable error or the two orders between neighbours differ by more than 1/2.
function fitted_order(runs)
    finest = last(sort(runs; by = r -> r.N), 3)
    (length(finest) == 3 && all(usable, finest)) || return NaN
    x, y = [log(r.N) for r in finest], [log(r.error) for r in finest]
    p = -diff(y) ./ diff(x)
    abs(p[1] - p[2]) ≤ 0.5 || return NaN
    return -sum((x .- mean(x)) .* (y .- mean(y))) / sum(abs2, x .- mean(x))
end

# The error of `runs` at the density of unknowns `density`, linear in the logarithms between the two
# sizes next to it, or `NaN` where one of them has no usable error or the density lies outside.
function error_at(runs, density)
    sorted = sort(runs; by = r -> r.density)
    same = findfirst(r -> isapprox(r.density, density; rtol = 1e-12), sorted)
    same === nothing || return usable(sorted[same]) ? sorted[same].error : NaN
    k = findlast(r -> r.density < density, sorted)
    (k === nothing || k == length(sorted)) && return NaN
    a, b = sorted[k], sorted[k + 1]
    (usable(a) && usable(b)) || return NaN
    θ = log(density / a.density) / log(b.density / a.density)
    return exp((1 - θ) * log(a.error) + θ * log(b.error))
end

# The errors of `runs` over those of `others` at the densities of `runs`, from coarse to fine.
function error_ratios(runs, others)
    return [usable(r) ? r.error / error_at(others, r.density) : NaN
            for r in sort(runs; by = r -> r.N)]
end

# The three finest ratios decide: all at most 0.8, all at least 1.25, or neither.
function difference(ratios)
    decisive = last(ratios, 3)
    any(isnan, decisive) && return "not decided"
    all(≤(0.8), decisive) && return "smaller"
    all(≥(1.25), decisive) && return "larger"
    return "no clear difference"
end

function verdict(found, expected)
    found == expected && return "confirmed"
    found == "not decided" && return "not decided"
    found == "no clear difference" && return "not confirmed"
    return "contradicted"
end

# ---- the law -------------------------------------------------------------------------------------

# The defect of the law in each slab after the first, whose bottom is in no trace: the largest over
# its cells, for halved differences of the runs that start ±LAW_STEP along the two directions; and
# the control in each of these slabs, the largest over the cells where a cell sees the flux on its
# left face with the factor 1.1. Both are relative to the largest form on the time faces at the
# bottom of the slab. The tangents are returned too, one for each trace.
function law_run(s::Travelling, name; N = LAW_CELLS)
    ratio = STUDY[name].own
    method = cell_method(CELLS[name], Float64, N; xspan = (0.0, s.L))
    traces(d, ϵ) = converged_run(study_problem(s, ratio, N; d, ϵ), method).traces
    δ1, δ2 = map((1, 2)) do d
        [map((a, b) -> (a .- b) ./ 2, p, q)
         for (p, q) in zip(traces(d, LAW_STEP), traces(d, -LAW_STEP))]
    end
    problem = study_problem(s, ratio, N)
    base, h = converged_run(problem, method).traces, timestep(problem)
    residual(n, scale) = multisymplectic_residual(problem, method, base[n], base[n + 1],
        δ1[n], scale(δ1[n + 1]), δ2[n], scale(δ2[n + 1]))
    # one face at a time, read at the cell on its right
    function raised(k)
        columns = [j == k ? 1.1 : 1.0 for _ in 1:1, j in 1:N]
        return δ -> merge(δ, (; space_multipliers = δ.space_multipliers .* columns))
    end
    defects, controls = Float64[], Float64[]
    for n in 1:(length(base) - 1)
        size = maximum(abs, time_form(δ1[n], δ2[n])) / h
        push!(defects, maximum(abs, residual(n, identity)) / size)
        push!(controls,
            maximum(k -> abs(residual(n, raised(mod1(k - 1, N)))[k]), 1:N) / size)
    end
    return (; name, ratio, N, defects, controls, tangents = (δ1, δ2))
end

# ---- the files -----------------------------------------------------------------------------------

number(x) = isnan(x) ? "–" : @sprintf("%.2e", x)
fixed(x) = isnan(x) ? "–" : @sprintf("%.2f", x)
# no value at round-off is printed
small(x) = x < 1e-12 ? "< 1e-12" : number(x)
fraction(r) = @sprintf("%.4g", Float64(r))
line(cells) = "| " * join(cells, " | ") * " |\n"

const RUN_HEADER = """
| ratio | cell | r | cells | steps | stored | unknowns | density | error | error at T | order | energy | energy drift | jump in time | jump in space | iterations | seconds | status |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
"""
const RATIO_HEADER = """
| ratio | pair `tanh` beside | at each density, coarse to fine | difference | stated before | verdict |
|:--|:--|:--|:--|:--|:--|
"""
const LAW_HEADER = """
| problem | cell | r | cells | slabs | defect of the law | control |
|:--|:--|--:|--:|--:|--:|--:|
"""

function run_line(kind, r, order)
    shown = r.status == "complete" ?
            [
        number(r.error), number(r.last), fixed(order), small(r.energy), small(r.drift),
        small(r.time_jump), small(r.space_jump)] : fill("–", 7)
    return line([kind; STUDY[r.name].label; fraction(r.ratio); string(r.N); string(r.steps);
                 string(r.stored); string(r.unknowns);
                 @sprintf("%.3g", r.density / 1000) * "k"; shown;
                 string(r.iterations); @sprintf("%.2f", r.seconds); r.status])
end

function ratio_line(kind, other, ratios)
    found = difference(ratios)
    k = findfirst(s -> s.ratio == kind && s.other == other, STATEMENTS)
    stated = k === nothing ? ("–", "–") :
             (STATEMENTS[k].expected, verdict(found, STATEMENTS[k].expected))
    return line([kind, STUDY[other].label, join(fixed.(ratios), ", "), found, stated...])
end

# The largest defect and the smallest control over the slabs.
function law_line(problem, r)
    return line([problem, STUDY[r.name].label, fraction(r.ratio), string(r.N),
        string(length(r.defects)), small(maximum(r.defects)), number(minimum(r.controls))])
end

# The runs of one problem, by the kind of the ratio and the cell, from coarse to fine, each by `run`.
function study_runs(s::Travelling; study = STUDY, run = study_run)
    runs = Dict{Tuple{String, Symbol}, Vector{NamedTuple}}()
    for (name, cell) in pairs(study)
        # These runs compile methods of this cell before the timed ones. One size is not enough: the
        # number of cells changes the number of colours of the sparse Jacobian, thus the chunk size
        # of its dual numbers, and each chunk size compiles a solve of its own.
        for N in unique((first(cell.common_sizes), last(cell.common_sizes)))
            run(s, name, COMMON, N)
        end
        for (kind, ratio, sizes) in (
            ("common", COMMON, cell.common_sizes), ("own", cell.own, cell.own_sizes))
            runs[kind, name] = [run(s, name, ratio, N) for N in sizes]
        end
    end
    return runs
end

function study_tables(runs)
    text = [RUN_HEADER]
    for kind in ("common", "own"), name in keys(STUDY)

        sizes = runs[kind, name]
        order = fitted_order(sizes)
        for r in sizes
            push!(text, run_line(kind, r, r === last(sizes) ? order : NaN))
        end
    end
    push!(text, "\n", RATIO_HEADER)
    for kind in ("common", "own"), name in keys(STUDY)

        name === :P4f && continue
        push!(text, ratio_line(kind, name, error_ratios(runs[kind, :P4f], runs[kind, name])))
    end
    return join(text)
end

const CONDITIONS = """
Both ends of the interval are the same point, `c = 1`, `T = 1.05 L`, and the solution travels with
the speed `c/2`. `r = c h/Δx` is exact: `0.075` for every cell in the rows `common`, and in the rows
`own` the largest ratio of each cell under *The step ratio* of this page. The start of the first
slab is the data at `t = 0`, and every later slab starts from the slab before it. The element type
is `Float64`. The cells have their default quadrature: `degree + 8` Gauss nodes per direction, and
`degree + 16` with a pair. All solves stop at the round-off bound of the package, `f_abstol = 8 eps`
and `f_reltol = 0` with the bound added.

- *stored*: the numbers that go from one slab to the next, `2m` in a cell. *unknowns*: those of the
  solve of a slab. *density*: the unknowns in a square of the sides `L` and `L/c`, in thousands.
- *error*: the `L²` norm of the error over the whole of space and time, relative to the solution, by
  16 Gauss nodes per direction in each cell. *error at T*: the same at the top of the last slab.
- *order*: the slope of the error over the cells, fitted to the three finest sizes. It is left out
  where one of them shows no error or an error below 1e-10, and where the orders between neighbours
  differ by more than 0.5.
- *energy*: the largest deviation of the physical energy from its value at the top of the first
  slab, relative to that value. *energy drift*: the change of its mean from the first to the last
  tenth of the slabs, relative to the energy of the solution. The scheme has no known modified
  energy, so there is no column for one.
- *jumps*: the root mean square of the jump of `u` on the faces between slabs, the data at `t = 0`
  included, and on those between cells, relative to the solution.
- *iterations*: those of the solves, summed over all steps of the run.
- *seconds*: one run on one thread, after a run that compiles it.
- *status*: `not converged` where a step misses the tolerance or the run ends early, `lost` where
  the error of a slab is above ten times the solution. Both show no error.

The second table divides the error of the cells with the pair `tanh` by that of another cell at the
same density of unknowns. The other error is interpolated between two sizes, linearly in the
logarithms. A ratio is missing where a run that it needs shows no error or an error below 1e-10. The
*difference* is `smaller` where the three ratios at the largest densities are at most 0.8, `larger`
where they are at least 1.25, `not decided` where one of them is missing, and `no clear difference`
in every other case. *Stated before* is what the study expected before the runs. The ratios hold for
this problem and these sizes.
"""

const PROBLEM_TEXT = (
    wave = "The equation is `u_tt − u_xx = f` with the manufactured solution " *
           "`exp(sin 2π(x − t/2))` on the period `L = 1`.",
    kinks = "The equation is `u_tt − u_xx = −sin u`. A kink and an antikink travel together: " *
            "`u = π + 2 asin(k sn(κ(x − t/2), k))`,\n`k = 0.999`, `κ² = 4/3`, on the period " *
            "`L = 4K(k)/κ = 15.573`. Its energy is 18.445.")

const LAW_TEXT = """
The *defect* is the largest residual of the local law over all cells and all slabs but the first,
times `h`, relative to the largest form on the time faces at the bottom of the slab. The first slab
is left out because no trace holds its bottom. The two problems, the element type, the quadrature of
the cells and the stop of the solves are those of the tables above, with `c = 1` and `T = 1.05 L`.
The two tangents are halved differences of converged runs that start `±1e-5` along two directions
with three waves on the interval. In the *control* a cell sees the flux on its left face with the
factor 1.1; it is the smallest over the slabs of the largest over the cells. The size of the control
depends on the tangents and on the number of cells.
"""

const PARTS = ("wave", "kinks", "law")

function part_text(part)
    if part == "law"
        rows = [law_line(k, law_run(PROBLEMS[k](), name))
                for k in keys(PROBLEMS) for name in keys(STUDY)]
        return LAW_HEADER * join(rows) * "\n" * LAW_TEXT
    end
    key = Symbol(part)
    return study_tables(study_runs(PROBLEMS[key]())) * "\n" * PROBLEM_TEXT[key] * "\n\n" *
           CONDITIONS
end

function stamp()
    # `<hash>-dirty` where a tracked file differs from the commit, empty where there is no history
    describe = Cmd(`git describe --always --dirty --exclude='*'`; dir = dirname(@__DIR__))
    commit = readchomp(ignorestatus(describe))
    return "Run on commit `$(isempty(commit) ? "unknown" : commit)` with Julia $VERSION on " *
           "$(Sys.CPU_NAME) with the load $(@sprintf("%.0f", first(Sys.loadavg()))).\n"
end

function arguments(args)
    out, parts = joinpath(dirname(@__DIR__), "docs", "src", "assets"), args
    if length(args) ≥ 2 && args[1] == "--out"
        out, parts = args[2], args[3:end]
    end
    (!isempty(parts) && all(in(PARTS), parts) && allunique(parts)) || throw(ArgumentError(
        "the arguments are [--out <dir>] and one or more of $(join(PARTS, ", ")), got $args"))
    return out, parts
end

# Writes the file of each part, with the text that `text` gives for it, and returns the paths.
function main(args; text = part_text)
    out, parts = arguments(args)
    BLAS.set_num_threads(1)
    mark = stamp()
    return map(parts) do part
        content = text(part) * "\n" * mark
        path = joinpath(mkpath(out), "cells_$part.md")
        write(path, content)
        path
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && foreach(p -> println("wrote ", p), main(ARGS))
