# The first-order multisymplectic comparison study: matrix rows comparing the four first-order
# multisymplectic integrators (`BoxScheme`, `EulerBoxScheme`, `GaussLegendreMRK`,
# `LobattoIIIAIIIBMRK`) against periodic `SpaceTimeGalerkin(TensorBSplineAnsatz)` and baseline
# `LagrangianPDEProblem` `BoxScheme`, plus figure-archive entries (`"solution"`, `"energy"`,
# `"pareto"`) renderable by `Diagnostics.figures`.
#
# The drivers (`run_benchmark.jl`, `run_family.jl`) include this file through their `*_model.jl`
# glob. It performs zero solve work at top level, imports no plotting backend, and tags every
# matrix row `:multisymplectic` (never `:smoke`).

using MultisymplecticIntegrators
using GeometricIntegratorsBase: GeometricIntegrator, nlsolution
using SimpleSplines: Periodic

const MULTISYMPLECTIC_TIMESPAN = (0.0, 0.2)

const MULTISYMPLECTIC_PROBLEMS = (:wave, :sine_gordon, :periodic_vector_wave)

const MULTISYMPLECTIC_RESOLUTIONS = (
    (N = 16, timestep = 0.05),
    (N = 32, timestep = 0.025)
)

# `SineGordon` uses default wave speed `c = 4.0`, so its dyadic time-step ladder uses
# `0.025` and `0.0125` on `timespan = (0.0, 0.2)` to keep every row convergent while
# preserving dyadic grid and time inclusion for `attach_references!`.
const MULTISYMPLECTIC_SINE_GORDON_RESOLUTIONS = (
    (N = 16, timestep = 0.025),
    (N = 32, timestep = 0.0125)
)

function _ms_resolutions(problem::Symbol)
    return problem === :sine_gordon ? MULTISYMPLECTIC_SINE_GORDON_RESOLUTIONS :
           MULTISYMPLECTIC_RESOLUTIONS
end

const MULTISYMPLECTIC_METHODS = (
    (method = :ms_box, label = "BoxScheme (first-order)", kind = :multisymplectic,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_euler_box, label = "EulerBoxScheme", kind = :multisymplectic,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_gauss_22, label = "GaussLegendreMRK(2, 2)", kind = :multisymplectic,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_lobatto_22, label = "LobattoIIIAIIIBMRK(2, 2)",
        kind = :multisymplectic,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_lobatto_33, label = "LobattoIIIAIIIBMRK(3, 3)",
        kind = :multisymplectic,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_bspline, label = "SpaceTimeGalerkin(TensorBSpline, Periodic)",
        kind = :lagrangian,
        problems = (:wave, :sine_gordon, :periodic_vector_wave)),
    (method = :ms_lagrangian_box, label = "BoxScheme (Lagrangian)", kind = :lagrangian,
        problems = (:wave, :periodic_vector_wave))
)

function multisymplectic_matrix_stem(problem::Symbol, method::Symbol, resolution)
    return "$(problem)-$(method)-n$(resolution.N)-h$(resolution.timestep)"
end

const MULTISYMPLECTIC_MATRIX = Tuple(
    (stem = multisymplectic_matrix_stem(problem, m.method, res),
        label = "$(matrix_problem_label(problem)), $(m.label), N = $(res.N), h = $(res.timestep)",
        method = m.method,
        problem = problem,
        problem_label = matrix_problem_label(problem),
        tag = :multisymplectic,
        resolution = res,
        parameters = (scheme = m.method, formulation = m.kind, N = res.N,
            timestep = res.timestep))
for m in MULTISYMPLECTIC_METHODS
for problem in m.problems
for res in _ms_resolutions(problem)
)

function _ms_problem_xspan(problem::Symbol)
    if problem === :periodic_vector_wave
        return (0.0, 2.0 * pi)
    elseif problem === :wave || problem === :sine_gordon
        return (0.0, 1.0)
    else
        throw(ArgumentError(
            "multisymplectic comparison has no problem `$(problem)`; it takes :wave, :sine_gordon, :periodic_vector_wave"))
    end
end

function _build_ms_problem(problem::Symbol, formulation::Symbol, N::Int, timestep::Float64;
        timespan = MULTISYMPLECTIC_TIMESPAN)
    xsp = _ms_problem_xspan(problem)
    Δx = (xsp[2] - xsp[1]) / N
    if formulation === :multisymplectic
        if problem === :wave
            return Wave.multisymplectic_problem(; bc = :periodic, timespan = timespan,
                timestep = timestep, xspan = xsp, xstep = Δx)
        elseif problem === :sine_gordon
            return SineGordon.multisymplectic_problem(;
                bc = :periodic, timespan = timespan,
                timestep = timestep, xspan = xsp, xstep = Δx)
        elseif problem === :periodic_vector_wave
            return PeriodicVectorWave.multisymplectic_problem(; timespan = timespan,
                timestep = timestep, xstep = Δx)
        end
    elseif formulation === :lagrangian
        if problem === :wave
            return Wave.periodic_problem(; timespan = timespan, timestep = timestep,
                xspan = xsp, xstep = Δx)
        elseif problem === :sine_gordon
            return SineGordon.periodic_problem(; timespan = timespan, timestep = timestep,
                xspan = xsp, xstep = Δx)
        elseif problem === :periodic_vector_wave
            return PeriodicVectorWave.problem(; timespan = timespan, timestep = timestep,
                xstep = Δx)
        end
    end
    throw(ArgumentError(
        "multisymplectic comparison has no ($(problem), $(formulation)) builder"))
end

function _build_ms_method(method::Symbol, problem::Symbol, N::Int)
    xsp = _ms_problem_xspan(problem)
    if method === :ms_box || method === :ms_lagrangian_box
        return BoxScheme()
    elseif method === :ms_euler_box
        return EulerBoxScheme()
    elseif method === :ms_gauss_22
        return GaussLegendreMRK(2, 2)
    elseif method === :ms_lobatto_22
        return LobattoIIIAIIIBMRK(2, 2)
    elseif method === :ms_lobatto_33
        return LobattoIIIAIIIBMRK(3, 3)
    elseif method === :ms_bspline
        ansatz = TensorBSplineAnsatz(; degree = 2, ncells = (1, N), xspan = xsp, n = 3,
            x_boundary = Periodic())
        return SpaceTimeGalerkin(ansatz, CoefficientRestriction())
    else
        throw(ArgumentError("unknown multisymplectic method `$(method)`"))
    end
end

"""
    multisymplectic_matrix_problem(entry)

Build the periodic `MultisymplecticPDEProblem` or matching `LagrangianPDEProblem` for a row of
`:multisymplectic_matrix`.
"""
function multisymplectic_matrix_problem(entry)
    return _build_ms_problem(entry.problem, entry.parameters.formulation,
        entry.resolution.N, entry.resolution.timestep)
end

"""
    multisymplectic_matrix_method(entry)

Build the integrator method for a row of `:multisymplectic_matrix`.
"""
function multisymplectic_matrix_method(entry)
    return _build_ms_method(entry.method, entry.problem, entry.resolution.N)
end

"""
    multisymplectic_benchmark(entry) -> Dict{String, Any}

Run one row of `:multisymplectic_matrix` through [`benchmark_run`](@ref).
"""
function multisymplectic_benchmark(entry)
    return benchmark_run(multisymplectic_matrix_problem(entry),
        multisymplectic_matrix_method(entry), entry)
end

const MULTISYMPLECTIC = (
    (stem = "wave-multisymplectic-solution",
        label = "Wave, GaussLegendreMRK(2, 2), N = 16, h = 0.05",
        kind = :solution, problem = :wave, method = :ms_gauss_22,
        formulation = :multisymplectic, N = 16, timestep = 0.05, timespan = (0.0, 0.2)),
    (stem = "wave-multisymplectic-energy",
        label = "Wave, multisymplectic energy drift",
        kind = :energy, problem = :wave, N = 16, timestep = 0.05, timespan = (0.0, 0.4)),
    (stem = "wave-multisymplectic-pareto",
        label = "Wave, multisymplectic Pareto frontier",
        kind = :pareto, problem = :wave, Ns = (16, 32), timesteps = (0.05, 0.025),
        timespan = (0.0, 0.2))
)

const MULTISYMPLECTIC_DEFAULT = "wave-multisymplectic-pareto"

function _ms_entry_dofs(method::SpaceTimeMethod, problem::MultisymplecticPDEProblem)
    return length(nlsolution(GeometricIntegrator(problem, method)))
end

function _ms_entry_dofs(method::SpaceTimeGalerkin, problem::LagrangianPDEProblem)
    return total_free_coefficients(method, problem)
end

_ms_entry_dofs(::BoxScheme, problem::LagrangianPDEProblem) = box_grid(problem).unknowns

"""
    multisymplectic_run(entry) -> Dict{String, Any}

Generate a `"solution"`, `"energy"`, or `"pareto"` figure archive for `:multisymplectic` that
`Diagnostics.figures` renders directly.
"""
function multisymplectic_run(entry)
    if entry.kind === :solution
        prob = _build_ms_problem(entry.problem, entry.formulation, entry.N, entry.timestep;
            timespan = entry.timespan)
        meth = _build_ms_method(entry.method, entry.problem, entry.N)
        res = integrate(prob, meth)
        t, x, u = solution_data(prob, res)
        return Dict{String, Any}(
            "kind" => "solution",
            "label" => entry.label,
            "problem_label" => matrix_problem_label(entry.problem),
            "timestep" => entry.timestep,
            "t" => t,
            "x" => x,
            "u" => u)
    elseif entry.kind === :energy
        series_spec = (
            (:ms_box, :multisymplectic, "BoxScheme (first-order)"),
            (:ms_euler_box, :multisymplectic, "EulerBoxScheme"),
            (:ms_gauss_22, :multisymplectic, "GaussLegendreMRK(2, 2)"),
            (:ms_lobatto_22, :multisymplectic, "LobattoIIIAIIIBMRK(2, 2)"),
            (:ms_bspline, :lagrangian, "SpaceTimeGalerkin (B-spline)")
        )
        times_vec = Vector{Vector{Float64}}()
        errors_vec = Vector{Vector{Float64}}()
        labels_vec = String[]
        for (msym, form, lbl) in series_spec
            prob = _build_ms_problem(entry.problem, form, entry.N, entry.timestep;
                timespan = entry.timespan)
            meth = _build_ms_method(msym, entry.problem, entry.N)
            res = integrate(prob, meth)
            drift = energy_error(prob, meth, res.traces)
            ts = Float64[res.solution.t[n] for n in 1:length(drift)]
            push!(times_vec, ts)
            push!(errors_vec, Float64.(drift))
            push!(labels_vec, lbl)
        end
        return Dict{String, Any}(
            "kind" => "energy",
            "title" => entry.label,
            "t" => times_vec,
            "labels" => labels_vec,
            "errors" => errors_vec)
    elseif entry.kind === :pareto
        series_spec = (
            (:ms_box, :multisymplectic, "BoxScheme (first-order)"),
            (:ms_euler_box, :multisymplectic, "EulerBoxScheme"),
            (:ms_gauss_22, :multisymplectic, "GaussLegendreMRK(2, 2)"),
            (:ms_lobatto_22, :multisymplectic, "LobattoIIIAIIIBMRK(2, 2)"),
            (:ms_lobatto_33, :multisymplectic, "LobattoIIIAIIIBMRK(3, 3)"),
            (:ms_bspline, :lagrangian, "SpaceTimeGalerkin (B-spline)")
        )
        dofs_vec = Vector{Vector{Int}}()
        errs_vec = Vector{Vector{Float64}}()
        rel_dE_vec = Vector{Vector{Float64}}()
        labels_vec = String[]
        for (msym, form, lbl) in series_spec
            ds = Int[]
            es = Float64[]
            dEs = Float64[]
            for (N, dt) in zip(entry.Ns, entry.timesteps)
                prob = _build_ms_problem(entry.problem, form, N, dt;
                    timespan = entry.timespan)
                meth = _build_ms_method(msym, entry.problem, N)
                res = integrate(prob, meth)
                push!(ds, _ms_entry_dofs(meth, prob))
                push!(es, Float64(last(solution_error(prob, res))))
                push!(dEs, Float64(maximum(energy_error(prob, meth, res.traces))))
            end
            push!(dofs_vec, ds)
            push!(errs_vec, es)
            push!(rel_dE_vec, dEs)
            push!(labels_vec, lbl)
        end
        return Dict{String, Any}(
            "kind" => "pareto",
            "title" => entry.label,
            "labels" => labels_vec,
            "dofs" => dofs_vec,
            "errors" => errs_vec,
            "rel_dE" => rel_dE_vec)
    else
        throw(ArgumentError("unknown multisymplectic archive kind `$(entry.kind)`"))
    end
end

register_family!(:multisymplectic_matrix, MULTISYMPLECTIC_MATRIX;
    benchmark = multisymplectic_benchmark)
register_family!(:multisymplectic, MULTISYMPLECTIC; run = multisymplectic_run,
    default = MULTISYMPLECTIC_DEFAULT)
