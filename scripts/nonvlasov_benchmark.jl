# Comprehensive non-Vlasov physics and structure-preservation benchmark driver for
# `MultisymplecticIntegrators.jl`.
#
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag selfcheck
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag smoke
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave1
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_elm
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_warped
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_atoms
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_zoom
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_symbolic
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag wave2_vftt_overlap
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag longtime
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag anchor_sweep
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl --tag reversibility
#
#   julia --startup-file=no --project=scripts scripts/nonvlasov_benchmark.jl <stem> [<stem> …]
#
# Supports `--runs-dir` (default `runs/nonvlasov`), `--results-dir` (default
# `results/nonvlasov`), `--tag`, `--problem`, `--method`, and `--figures true|false`
# (default `true`; the option takes the value as its next argument). Positional arguments
# select cases by stem within the selected tag.
#
# The driver exits 1 when any run's status is not `ok` — `unconverged`, or `failed` for a case
# that throws — and names those runs on stderr. A case whose registry entry expects a status
# other than `ok`, with its reason, does not count; the driver lists it with that reason, and
# the report marks its status `(expected)`.
#
# The cases cover `BoxScheme`, `TensorBSplineAnsatz`, `CoMovingSplineAnsatz`,
# `NestedSymbolicAnsatz` + `MethodOfLines` (`:forwarddiff` and `:symbolic`),
# `VariationalFTTAnsatz`, `SpatialELMAnsatz` (including `InflowOutflow()`),
# `WarpedSplineAnsatz` (including `TangentAdjoint()`), `MovingAtomAnsatz` +
# `MethodOfLines`, and `ZoomComposedAnsatz`, plus a non-symplectic RK4 control on the
# same reduced Lagrangian. A further method enters as a case of `build_cases()` with the
# same archive schema.
#
# Wall-time and allocation measurements are not part of this benchmark.

using AbstractNeuralNetworks: Affine, DictionaryLayer, Linear, NestedSymbolicChain,
                              nested_symbolic_pr
using CairoMakie
using ForwardDiff
using GeometricBase: ntime, timestep, timespan
import GeometricSolvers
using JLD2
using LinearAlgebra
using MultisymplecticIntegrators
using Printf
using SimpleSplines: Dirichlet, Free, GeneralMesh, Periodic, UniformMesh
using Symbolics

include(joinpath(@__DIR__, "archives.jl"))
include(joinpath(@__DIR__, "spectral_oracles.jl"))
include(joinpath(@__DIR__, "physics_diagnostics.jl"))

# Default output trees stay disjoint from the existing matrix's `runs/` and `results/`.
const DEFAULT_NONVLASOV_RUNS = joinpath(@__DIR__, "..", "runs", "nonvlasov")
const DEFAULT_NONVLASOV_RESULTS = joinpath(@__DIR__, "..", "results", "nonvlasov")

# ---- Helper: extract component time series from integrate() results ----------

function _extract_series_1d(problem::LagrangianPDEProblem, result; comp::Integer = 1)
    sol = result.solution
    idxs = collect(eachindex(sol.t))
    nt = length(idxs)
    nx = length(xgrid(problem))
    D = components(problem)
    ts = [Float64(sol.t[k]) for k in idxs]
    xs = collect(Float64, xgrid(problem))
    us = Vector{Vector{Float64}}(undef, nt)
    vs = Vector{Vector{Float64}}(undef, nt)
    ws = Vector{Vector{Float64}}(undef, nt)
    offset = (comp - 1) * nx
    for (n, k) in enumerate(idxs)
        u_arr = sol.u[k]
        v_arr = sol.v[k]
        w_arr = sol.w[k]
        us[n] = D == 1 ? Float64.(vec(u_arr)) : Float64.(u_arr[(offset + 1):(offset + nx)])
        vs[n] = D == 1 ? Float64.(vec(v_arr)) : Float64.(v_arr[(offset + 1):(offset + nx)])
        ws[n] = D == 1 ? Float64.(vec(w_arr)) : Float64.(w_arr[(offset + 1):(offset + nx)])
    end
    return ts, xs, us, vs, ws
end

# Smooth graded periodic mesh on `[a, b]` concentrating cells near `x_center`.
function _graded_periodic_mesh(ncells_x::Integer, xspan::Tuple{Real, Real}, x_center::Real;
        beta::Real = 0.65)
    abs(beta) < 1 || throw(ArgumentError("need |beta| < 1 for monotonic mesh, got $beta"))
    a, b = Float64(xspan[1]), Float64(xspan[2])
    L = b - a
    s0 = (Float64(x_center) - a) / L
    offset = sin(2π * s0)
    pts = Vector{Float64}(undef, ncells_x + 1)
    for i in 0:ncells_x
        s = i / ncells_x
        pts[i + 1] = a + L * (s - beta * (sin(2π * (s - s0)) + offset) / (2π))
    end
    pts[1] = a
    pts[end] = b
    return GeneralMesh(pts)
end

# Evaluate a `SpaceTimeMethod` result on `(problem, method)` and collect standard solver
# & energy diagnostics.
function _run_pde_method(problem::LagrangianPDEProblem, method::SpaceTimeMethod;
        solver_keywords = (;))
    result = integrate(problem, method; solver_keywords...)
    st = result.stats
    converged_all = all(st.converged)
    max_iters = isempty(st.iterations) ? 0 : maximum(st.iterations)
    max_res = isempty(st.residuals) ? 0.0 : Float64(maximum(st.residuals))
    max_ratio = if hasproperty(st, :bounds) && !isempty(st.bounds)
        maximum(zip(st.residuals, st.bounds)) do (r, b)
            Float64(r) / max(Float64(b), eps(Float64))
        end
    else
        NaN
    end
    e_series = Float64.(energy_error(problem, method, result.traces))
    dofs = if method isa BoxScheme
        box_grid(problem).unknowns
    elseif method isa SpaceTimeGalerkin
        total_free_coefficients(method, problem)
    elseif method isa MethodOfLines
        length(method.parameters)
    else
        0
    end
    return (; result, converged_all, max_iters, max_res, max_ratio, e_series, dofs)
end

# The quadrature energies of a `MethodOfLines` run on the nodes of its ansatz's rule, at the
# trace of each step, which is the step's midpoint state: `E_phys` of the density alone and
# `E_mod` with the anchor's energy, at the midpoint times `t_mid`.
function _mol_trace_energies(problem::LagrangianPDEProblem, method::MethodOfLines, result)
    traces = result.traces
    nodes_q, weights_q = MultisymplecticIntegrators.nested_quadrature(method.ansatz, problem)
    E_phys = Vector{Float64}(undef, length(traces))
    MultisymplecticIntegrators.step_energies!(E_phys, problem.density, problem.params,
        weights_q, traces, Val(problem.D), nodes_q)
    E_mod = [E_phys[n] + Float64(traces[n].anchor) for n in eachindex(traces)]
    t_mid = [Float64(timespan(problem)[1]) + (n - 0.5) * Float64(timestep(problem))
             for n in eachindex(traces)]
    return (; t_mid, E_phys, E_mod)
end

# The energy record of a run: for a `MethodOfLines` run the oscillation and drift of `E_mod`
# at its midpoint traces, beside the largest relative deviations of `E_phys` and `E_mod`,
# and the midpoint times of its energy series; otherwise `grid_energy`, the diagnostic's
# energy on the output grid, and the end times `ts[2:end]` of the steps.
function _energy_record(problem, method, r, grid_energy, ts)
    method isa MethodOfLines || return (; ed = grid_energy, phys_max_rel = NaN,
        mod_max_rel = NaN, t_series = ts[2:end])
    me = _mol_trace_energies(problem, method, r.result)
    ed_phys = energy_oscillation_and_drift(me.t_mid, me.E_phys)
    ed_mod = energy_oscillation_and_drift(me.t_mid, me.E_mod)
    return (; ed = ed_mod, phys_max_rel = ed_phys.max_rel_err,
        mod_max_rel = ed_mod.max_rel_err, t_series = me.t_mid)
end

# The exact field `(u, v, w)` of component `comp` of `problem` at the times `ts` and the
# nodes `xs`, in the layout of `_extract_series_1d`.
function _exact_series_1d(problem::LagrangianPDEProblem, ts, xs; comp::Integer = 1)
    s = problem.solutions
    nx = length(xs)
    pick(f, t) = Float64.(f(t, xs, problem.params)[((comp - 1) * nx + 1):(comp * nx)])
    return ([pick(s.u, t) for t in ts], [pick(s.v, t) for t in ts],
        [pick(s.w, t) for t in ts])
end

# Add the value of each physics metric on the exact solution, `<key>_exact`, beside the
# run's value, so that a metric that the solution itself moves is visible as such.
function _add_exact_baseline!(pdict::Dict{String, Any}, exact_phys)
    for k in collect(keys(pdict))
        hasproperty(exact_phys, Symbol(k)) &&
            (pdict[k * "_exact"] = getproperty(exact_phys, Symbol(k)))
    end
    return pdict
end

# The index of the saved oracle state at each run time `ts[n]`. The tolerance is the
# round-off of `t₀ + n h`, as in the oracles' own check of their time span.
function _oracle_indices(oracle_t, ts)
    return map(ts) do t
        k = findfirst(τ -> isapprox(τ, t; atol = 1e-12 * max(1.0, abs(t))), oracle_t)
        k === nothing && throw(ArgumentError("the oracle saved no state at t = $t"))
        k
    end
end

# The largest absolute difference, at each run time, between the run's components and the
# oracle on the run's nodes, which must be the oracle's nodes.
function _oracle_max_abs_errors(oracle, xs, components, ts)
    (length(oracle.x) == length(xs) && isapprox(oracle.x, xs; atol = 1e-10)) ||
        throw(ArgumentError("the run's nodes are not the oracle's nodes"))
    return map(enumerate(_oracle_indices(oracle.t, ts))) do (n, k)
        maximum(d -> maximum(abs, components[d][n] .- view(oracle.u[k], :, d)),
            eachindex(components))
    end
end

# The largest absolute difference at the final time between a 1D oracle and its refinement
# with twice the modes and half the time step, on the oracle's nodes (every second node of
# the refinement): the oracle's own error estimate.
function _oracle_refinement_diff_1d(oracle, refined)
    return maximum(abs, oracle.u[end] .- refined.u[end][1:2:end, :])
end

# Build a uniform archive dictionary for `store_run!`.
function _make_record(; stem::String, label::String, problem::Symbol, method::Symbol,
        tag::Symbol, dofs::Integer, horizon::Real, dt::Real, status::Symbol,
        converged_all::Bool, max_iters::Integer, max_res::Real, max_res_over_bound::Real,
        error_kind::String, max_field_error::Real, final_field_error::Real,
        energy_max_rel::Real, energy_osc::Real, energy_drift_slope::Real,
        energy_total_drift::Real, symplecticity_defect_val::Real = NaN,
        reversibility_defect_val::Real = NaN, multisymplectic_res::Real = NaN,
        noether_drift::Real = NaN, cond_M_raw::Real = NaN, cond_M_equilibrated::Real = NaN,
        normal_residual::Real = NaN, physics::Dict{String, Any} = Dict{String, Any}(),
        t::Vector{Float64} = Float64[], energy_series::Vector{Float64} = Float64[],
        notes::AbstractString = "")
    return Dict{String, Any}(
        "kind" => "nonvlasov_benchmark",
        "stem" => stem,
        "label" => label,
        "problem" => string(problem),
        "method" => string(method),
        "tag" => string(tag),
        "dofs" => Int(dofs),
        "horizon" => Float64(horizon),
        "timestep" => Float64(dt),
        "status" => status,
        "converged_all" => converged_all,
        "max_iters" => Int(max_iters),
        "max_residual" => Float64(max_res),
        "max_res_over_bound" => Float64(max_res_over_bound),
        "error_kind" => error_kind,
        "max_field_error" => Float64(max_field_error),
        "final_field_error" => Float64(final_field_error),
        "energy_max_rel" => Float64(energy_max_rel),
        "energy_osc" => Float64(energy_osc),
        "energy_drift_slope" => Float64(energy_drift_slope),
        "energy_total_drift" => Float64(energy_total_drift),
        "symplecticity_defect" => Float64(symplecticity_defect_val),
        "reversibility_defect" => Float64(reversibility_defect_val),
        "multisymplectic_residual" => Float64(multisymplectic_res),
        "noether_drift" => Float64(noether_drift),
        "cond_M_raw" => Float64(cond_M_raw),
        "cond_M_equilibrated" => Float64(cond_M_equilibrated),
        "normal_residual" => Float64(normal_residual),
        "physics" => physics,
        "t" => t,
        "energy_series" => energy_series,
        "notes" => String(notes))
end

# ---- Custom benchmark problem builders (beyond default short horizons) -------

function _periodic_wave_pulse_problem(; T = Float64, c = 1.0, σ = 0.05, x0 = 0.5,
        timespan = (0.0, 1.0), timestep = 0.025, xstep = 1.0 / 64)
    params = (c = T(c), σ = T(σ), x0 = T(x0))
    d = Wave.density(; params = (c = T(c),))
    u_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        exp(-δ^2 / (2 * p.σ^2))
    end
    v_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        (p.c * δ / p.σ^2) * exp(-δ^2 / (2 * p.σ^2))
    end
    w_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        (-δ / p.σ^2) * exp(-δ^2 / (2 * p.σ^2))
    end
    s = (u = field_exact(u_fn, 1), v = field_exact(v_fn, 1), w = field_exact(w_fn, 1))
    xsp = (zero(T), one(T))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> field_initial_data(s, x, p, 1, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, xsp)
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = s, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _inhom_dirichlet_wave_problem(; T = Float64, c = 0.5, timespan = (0.0, 2.0),
        timestep = 0.05, xstep = 0.025)
    # Travelling wave u(t, x) = cos(π(x - c t)) has non-zero time-varying Dirichlet ends.
    params = (c = T(c),)
    d = Wave.density(; params)
    u_fn(t, x, p) = cos(T(π) * (x - p.c * t))
    v_fn(t, x, p) = T(π) * p.c * sin(T(π) * (x - p.c * t))
    w_fn(t, x, p) = -T(π) * sin(T(π) * (x - p.c * t))
    s = (u = field_exact(u_fn, 1), v = field_exact(v_fn, 1), w = field_exact(w_fn, 1))
    xsp = (zero(T), one(T))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> field_initial_data(s, x, p, 1, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, xsp)
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = s, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _nonlinear_dirichlet_vector_wave_problem(; T = Float64, c = 0.5, m = 0.5, β = 1.0,
        timespan = (0.0, 2.0), timestep = 0.05, xstep = 1.0 / 32)
    params = (c = T(c), l = one(T), A1 = (T(0.8), T(0.8)), A2 = (zero(T), zero(T)),
        B1 = (T(0.8), zero(T)), B2 = (zero(T), zero(T)))
    d = VectorWave.vector_density(; params = (c = T(c),), D = 2, m = T(m), β = T(β))
    xsp = (zero(T), one(T))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> map(hcat,
        ntuple(
            i -> Wave.initial_data(x, VectorWave.component_parameters(p, i), 1, tspan[1]),
            Val(2))...)
    z = zeros(T, 2)
    bcs = (t, p) -> (left = (u = z, v = z, w = z), right = (u = z, v = z, w = z))
    return LagrangianPDEProblem(d; D = 2, ics_function = ics, bcs_function = bcs,
        solutions = nothing, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _hirota_collision_problem(; T = Float64, c = 1.0, velocity = 0.4,
        xspan = (-10.0, 10.0), timespan = (-2.0, 2.0), timestep = 0.05, xstep = 0.25)
    params = (c = T(c), velocity = T(velocity))
    d = SineGordon.density(; params = (c = T(c),))
    u_fn(t, x, p) = hirota_kink_antikink(t, x; c = p.c, velocity = p.velocity).u
    v_fn(t, x, p) = hirota_kink_antikink(t, x; c = p.c, velocity = p.velocity).v
    w_fn(t, x, p) = hirota_kink_antikink(t, x; c = p.c, velocity = p.velocity).w
    s = (u = field_exact(u_fn, 1), v = field_exact(v_fn, 1), w = field_exact(w_fn, 1))
    xsp = (T(xspan[1]), T(xspan[2]))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> field_initial_data(s, x, p, 1, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, xsp)
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = s, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _sg_breather_problem(; T = Float64, c = 1.0, ω = 0.6, xspan = (-10.0, 10.0),
        timespan = (0.0, 5.0), timestep = 0.05, xstep = 0.25)
    params = (c = T(c), ω = T(ω))
    d = SineGordon.density(; params = (c = T(c),))
    u_fn(t, x, p) = sine_gordon_breather(t, x; c = p.c, ω = p.ω).u
    v_fn(t, x, p) = sine_gordon_breather(t, x; c = p.c, ω = p.ω).v
    w_fn(t, x, p) = sine_gordon_breather(t, x; c = p.c, ω = p.ω).w
    s = (u = field_exact(u_fn, 1), v = field_exact(v_fn, 1), w = field_exact(w_fn, 1))
    xsp = (T(xspan[1]), T(xspan[2]))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> field_initial_data(s, x, p, 1, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 1, xsp)
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = s, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _periodic_transport_problem(; T = Float64, c = 1.0, σ = 0.04, x0 = 0.5,
        timespan = (0.0, 1.0), timestep = 0.025, xstep = 1.0 / 64)
    params = (c = T(c), σ = T(σ), x0 = T(x0))
    d = LinearTransport.density(; params = (c = T(c),))
    u_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        val = exp(-δ^2 / (2 * p.σ^2))
        (val, zero(val))
    end
    v_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        val = (p.c * δ / p.σ^2) * exp(-δ^2 / (2 * p.σ^2))
        (val, zero(val))
    end
    w_fn(t, x, p) = begin
        δ = mod(x - p.x0 - p.c * t + T(0.5), one(T)) - T(0.5)
        val = (-δ / p.σ^2) * exp(-δ^2 / (2 * p.σ^2))
        (val, zero(val))
    end
    s = (u = field_exact(u_fn, 2), v = field_exact(v_fn, 2), w = field_exact(w_fn, 2))
    xsp = (zero(T), one(T))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (x, p) -> field_initial_data(s, x, p, 2, tspan[1])
    bcs = (t, p) -> field_side_data(s, t, p, 2, xsp)
    return LagrangianPDEProblem(d; D = 2, ics_function = ics, bcs_function = bcs,
        solutions = s, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

function _periodic_linear_layer_problem(; T = Float64, m0 = 1.0, m1 = 0.7,
        timespan = (0.0, 2.0), timestep = 0.05, xstep = 1.0 / 32)
    u = Symbolics.variable(:u)
    v = Symbolics.variable(:v)
    w = Symbolics.variable(:w)
    x = Symbolics.variable(:x)
    m0s = Symbolics.variable(:m0)
    m1s = Symbolics.variable(:m1)
    L = (v^2 - w^2 - (m0s^2 + m1s^2 * cos(2 * T(π) * x)) * u^2) / 2
    params = (x = zero(T), m0 = T(m0), m1 = T(m1))
    d = LagrangianDensity(L, u, v, w; params)
    xsp = (zero(T), one(T))
    tspan = (T(timespan[1]), T(timespan[2]))
    ics = (xv, p) -> (
        u = reshape(cos.(2 * T(π) .* xv) .+ T(0.3) .* sin.(4 * T(π) .* xv), :, 1),
        v = zeros(T, length(xv), 1),
        w = reshape(
            -2 * T(π) .* sin.(2 * T(π) .* xv) .+
            T(1.2) * T(π) .* cos.(4 * T(π) .* xv), :, 1))
    bcs = (t, p) -> throw(ArgumentError("periodic linear layer has no side data"))
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = nothing, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = params)
end

# ---- Helper: BoxScheme multisymplectic 2-form residual check -----------------

function _box_ms_residual(problem::LagrangianPDEProblem, traces)
    st0 = traces[1]
    N = length(st0.u)
    # Two linearly independent tangent seeds in `(δu, δv, δw)` at the start of step 1.
    δ1 = (u = [sin(π * j / (N + 1)) for j in 1:N], v = zeros(N),
        w = [cos(π * j / (N + 1)) for j in 1:N])
    δ2 = (u = zeros(N), v = [sin(π * j / (N + 1)) for j in 1:N], w = zeros(N))
    r = multisymplectic_residual(problem, BoxScheme(), traces, δ1, δ2)
    return Float64(maximum(abs, r))
end

# ---- Symbolic chains of the cases --------------------------------------------

function _kink_chain()
    return NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (exp,)),
        DictionaryLayer(1, (x -> 4 * atan(x),)))
end

function _airy_chain()
    return nested_symbolic_pr(1, (exp, cos, sin); use_bias = false, channels = (1, 2, 2))
end

function _periodic_vw_chain()
    return NestedSymbolicChain(Linear(4, 2))
end

# The symplecticity defect, at the finite-difference step `eps_fd`, and the 4-step
# reversibility defect of the canonical slab step map of `method` on `problem`. A
# `WarpedSplineAnsatz` solves its steps to `f_abstol = 1e-14` and takes the step `4e-4`.
function _slab_defects(problem, method; eps_fd = eps(Float64)^(1 / 5))
    warped = ansatz(method) isa WarpedSplineAnsatz
    sfn, q0, p0 = slab_step_map(problem, method;
        solver_keywords = (f_abstol = warped ? 1e-14 : 1e-13, f_reltol = 0.0))
    symp = symplecticity_defect(sfn, q0, p0; eps_fd = warped ? 4e-4 : eps_fd).defect
    return symp, time_reversibility_defect(sfn, q0, p0; nsteps = 4)
end

# Helper: attach ansatz-specific online structure diagnostics (`WarpedSplineAnsatz` or
# `MovingAtomAnsatz`) into `pdict` and return `(cond_raw, cond_eq)` for the archive.
function _attach_ansatz_diagnostics!(pdict::Dict{String, Any}, problem, method, result)
    cond_raw = NaN
    cond_eq = NaN
    if method isa SpaceTimeGalerkin && ansatz(method) isa WarpedSplineAnsatz
        wd = warped_spline_diagnostics(problem, ansatz(method), result.traces)
        pdict["min_J"] = wd.min_J
        pdict["max_J"] = wd.max_J
        pdict["max_mesh_fraction"] = wd.max_mesh_fraction
        pdict["energy_phys_max_rel"] = wd.energy_physical.max_rel_err
        pdict["modified_energy_max_rel"] = wd.energy_modified.max_rel_err
        cond_raw = wd.max_weighted_mass_cond
    elseif method isa MethodOfLines && method.ansatz isa MovingAtomAnsatz
        ad = moving_atom_diagnostics(problem, method.ansatz, result.traces)
        pdict["max_cond_atom_mass"] = ad.max_cond_atom_mass
        pdict["min_smin_atom_mass"] = ad.min_smin_atom_mass
        pdict["min_atom_amplitude"] = ad.min_atom_amplitude
        cond_eq = ad.max_cond_atom_mass
    end
    return cond_raw, cond_eq
end

# Execute one `Wave` case (Dirichlet or Periodic) and compute physics + structure metrics.
function _run_wave_case(
        problem, method; stem, label, method_sym, tag, boundary, k_init = 1,
        pulse_sigma = nothing, do_symp::Bool = false, do_ms::Bool = false)
    r = _run_pde_method(problem, method)
    ts, xs, us, vs, ws = _extract_series_1d(problem, r.result; comp = 1)
    # Drop periodic duplicate endpoint when computing periodic integrals.
    if boundary === :periodic &&
       isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        xs = xs[1:(end - 1)]
        us = [u[1:(end - 1)] for u in us]
        vs = [v[1:(end - 1)] for v in vs]
        ws = [w[1:(end - 1)] for w in ws]
    end
    wave_diag(u_, v_, w_) = wave_physics_diagnostics(ts, xs, u_, v_, w_;
        c = problem.params.c, boundary, k_init, xspan = xspan(problem), pulse_sigma)
    phys = wave_diag(us, vs, ws)
    en = _energy_record(problem, method, r, phys.energy, ts)
    errs = Float64.(solution_error(problem, r.result))
    symp_val = NaN
    rev_val = NaN
    if do_symp
        if method isa SpaceTimeGalerkin
            symp_val, rev_val = _slab_defects(problem, method)
        elseif method isa MethodOfLines
            sfn, q0, p0 = mol_step_map(problem, method)
            symp_val = symplecticity_defect(sfn, q0, p0; eps_fd = 1e-4).defect
            rev_val = time_reversibility_defect(sfn, q0, p0; nsteps = 4)
        end
    end
    ms_val = do_ms && method isa BoxScheme ? _box_ms_residual(problem, r.result.traces) :
             NaN
    pdict = Dict{String, Any}(
        "rel_dispersion_error" => phys.rel_dispersion_error,
        "high_k_leakage" => phys.high_k_leakage,
        "poynting_flux_residual" => phys.poynting_flux_residual,
        "width_drift" => phys.width_drift,
        "max_skewness" => phys.max_skewness,
        "trailing_wave_norm" => phys.trailing_wave_norm)
    _add_exact_baseline!(pdict, wave_diag(_exact_series_1d(problem, ts, xs)...))
    if method isa MethodOfLines
        pdict["energy_phys_max_rel"] = en.phys_max_rel
        pdict["modified_energy_max_rel"] = en.mod_max_rel
    end
    cond_raw, cond_eq = _attach_ansatz_diagnostics!(pdict, problem, method, r.result)
    return _make_record(; stem, label, problem = :wave, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = "exact_max_abs",
        max_field_error = maximum(errs), final_field_error = errs[end],
        energy_max_rel = en.ed.max_rel_err, energy_osc = en.ed.osc_amplitude,
        energy_drift_slope = en.ed.drift_slope, energy_total_drift = en.ed.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        multisymplectic_res = ms_val, cond_M_raw = cond_raw, cond_M_equilibrated = cond_eq,
        physics = pdict, t = en.t_series, energy_series = r.e_series)
end

function _run_vector_wave_case(problem, method; stem, label, problem_sym, method_sym, tag,
        c, m, β, periodic::Bool, rotating_a = nothing, rotating_k = nothing,
        oracle = nothing, do_symp::Bool = false)
    r = _run_pde_method(problem, method)
    ts, xs, u1, v1, w1 = _extract_series_1d(problem, r.result; comp = 1)
    _, _, u2, v2, w2 = _extract_series_1d(problem, r.result; comp = 2)
    if periodic && isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        xs = xs[1:(end - 1)]
        u1 = [a[1:(end - 1)] for a in u1]
        u2 = [a[1:(end - 1)] for a in u2]
        v1 = [a[1:(end - 1)] for a in v1]
        v2 = [a[1:(end - 1)] for a in v2]
        w1 = [a[1:(end - 1)] for a in w1]
        w2 = [a[1:(end - 1)] for a in w2]
    end
    phys = vector_wave_physics_diagnostics(ts, xs, u1, u2, v1, v2, w1, w2; c, m, β,
        periodic, rotating_a, rotating_k)
    en = _energy_record(problem, method, r, phys.energy, ts)
    err_kind = problem.solutions !== nothing ? "exact_max_abs" :
               (oracle !== nothing ? "oracle_max_abs" : "none")
    max_err, fin_err = if problem.solutions !== nothing
        errs = Float64.(solution_error(problem, r.result))
        maximum(errs), errs[end]
    elseif oracle !== nothing
        # Compare against the independent spectral Yoshida-4 oracle on shared nodes and times.
        errs = _oracle_max_abs_errors(oracle, xs, (u1, u2), ts)
        maximum(errs), errs[end]
    else
        NaN, NaN
    end
    symp_val = NaN
    rev_val = NaN
    if do_symp
        if method isa MethodOfLines
            sfn, q0, p0 = mol_step_map(problem, method)
            symp_val = symplecticity_defect(sfn, q0, p0).defect
            rev_val = time_reversibility_defect(sfn, q0, p0; nsteps = 4)
        else
            symp_val, rev_val = _slab_defects(problem, method)
        end
    end
    pdict = Dict{String, Any}(
        "max_dJ_abs" => phys.max_dJ_abs,
        "max_dJ_rel" => phys.max_dJ_rel,
        "rel_freq_err" => phys.rel_freq_err,
        "modulus_err" => phys.modulus_err,
        "odd_harmonic_ratio" => phys.odd_harmonic_ratio)
    if method isa MethodOfLines
        pdict["energy_phys_max_rel"] = en.phys_max_rel
        pdict["modified_energy_max_rel"] = en.mod_max_rel
    end
    cond_raw, cond_eq = _attach_ansatz_diagnostics!(pdict, problem, method, r.result)
    return _make_record(; stem, label, problem = problem_sym, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = err_kind,
        max_field_error = max_err, final_field_error = fin_err,
        energy_max_rel = en.ed.max_rel_err, energy_osc = en.ed.osc_amplitude,
        energy_drift_slope = en.ed.drift_slope, energy_total_drift = en.ed.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        noether_drift = phys.max_dJ_abs, cond_M_raw = cond_raw,
        cond_M_equilibrated = cond_eq, physics = pdict, t = en.t_series,
        energy_series = r.e_series)
end

# The oracle's right-hand side of the two-component Klein–Gordon equation with the
# `β |u|²` coupling: `c² ∂ₓ²u - (m² + β |u|²) u`.
function _vector_wave_accel(c, m, β)
    return function (out, U, D2, _)
        mul!(out, D2, U)
        u1 = @view U[:, 1]
        u2 = @view U[:, 2]
        @. out = c^2 * out - (m^2 + β * (u1^2 + u2^2)) * U
        return nothing
    end
end

# The nonlinear Dirichlet `VectorWave` case (β = 1) on `ansatz`, against the Yoshida-4 DST-I
# oracle and its refinement.
function _vecwave_nl_dir_case(ansatz; stem, label, method_sym, tag)
    c, m, β = 0.5, 0.5, 1.0
    p = _nonlinear_dirichlet_vector_wave_problem(; c, m, β, timespan = (0.0, 4.0),
        timestep = 0.05, xstep = 1.0 / 32)
    accel! = _vector_wave_accel(c, m, β)
    function oracle(N, dt)
        x_int, _, _ = dirichlet_sine_grid(N, (0.0, 1.0))
        ics = p.ics_function(x_int, p.params)
        return yoshida4_dirichlet_1d(ics.u, ics.v, (0.0, 1.0), (0.0, 4.0), dt, accel!)
    end
    or = oracle(31, 0.005)
    rec = _run_vector_wave_case(p, SpaceTimeGalerkin(ansatz, CoefficientRestriction());
        stem, label, problem_sym = :vector_wave, method_sym, tag, c, m, β,
        periodic = false, oracle = or, do_symp = true)
    rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
        oracle(63, 0.0025))
    return rec
end

# The strongly coupled `PeriodicVectorWave` prototype (β = 5) on `ansatz`, against the
# Yoshida-4 Fourier oracle and its refinement.
function _vecwave_beta5_case(ansatz; stem, label, method_sym, tag)
    params = (c = 0.5, m = 0.5, β = 5.0, a = 0.5, k = 1)
    p = PeriodicVectorWave.prototype_problem(; params, timespan = (0.0, 4.0),
        timestep = 0.025, xstep = 2π / 32)
    (; c, m, β) = params
    accel! = _vector_wave_accel(c, m, β)
    function oracle(N, dt)
        x_or, _, _ = periodic_fourier_grid(N, (0.0, 2π))
        ics = p.ics_function(x_or, p.params)
        return yoshida4_periodic_1d(ics.u, ics.v, (0.0, 2π), (0.0, 4.0), dt, accel!)
    end
    or = oracle(32, 0.0025)
    rec = _run_vector_wave_case(p, SpaceTimeGalerkin(ansatz, CoefficientRestriction());
        stem, label, problem_sym = :periodic_vector_wave, method_sym, tag, c, m, β,
        periodic = true, oracle = or)
    rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
        oracle(64, 0.00125))
    return rec
end

function _run_sine_gordon_case(problem, method; stem, label, method_sym, tag,
        periodic::Bool = false, v0 = nothing, γ = nothing, breather_period = nothing,
        oracle = nothing, do_symp::Bool = false)
    r = _run_pde_method(problem, method)
    ts, xs, us, vs, ws = _extract_series_1d(problem, r.result; comp = 1)
    if periodic && isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        xs = xs[1:(end - 1)]
        us = [a[1:(end - 1)] for a in us]
        vs = [a[1:(end - 1)] for a in vs]
        ws = [a[1:(end - 1)] for a in ws]
    end
    sg_diag(u_, v_, w_) = sine_gordon_physics_diagnostics(ts, xs, u_, v_, w_;
        c = problem.params.c, periodic, v0, γ, breather_period)
    phys = sg_diag(us, vs, ws)
    en = _energy_record(problem, method, r, phys.energy, ts)
    err_kind = problem.solutions !== nothing ? "exact_max_abs" :
               (oracle !== nothing ? "oracle_max_abs" : "none")
    max_err, fin_err = if problem.solutions !== nothing
        errs = Float64.(solution_error(problem, r.result))
        maximum(errs), errs[end]
    elseif oracle !== nothing
        errs = _oracle_max_abs_errors(oracle, xs, (us,), ts)
        maximum(errs), errs[end]
    else
        NaN, NaN
    end
    symp_val = NaN
    rev_val = NaN
    if do_symp
        if method isa MethodOfLines
            sfn, q0, p0 = mol_step_map(problem, method)
            efd = method.ansatz isa MovingAtomAnsatz ? 1e-4 : eps(Float64)^(1 / 5)
            symp_val = symplecticity_defect(sfn, q0, p0; eps_fd = efd).defect
            rev_val = time_reversibility_defect(sfn, q0, p0; nsteps = 4)
        else
            symp_val, rev_val = _slab_defects(problem, method)
        end
    end
    pdict = Dict{String, Any}(
        "max_dQ" => phys.max_dQ,
        "max_dP" => phys.max_dP,
        "velocity_drift" => phys.velocity_drift,
        "width_drift" => phys.width_drift,
        "tail_radiation_fraction" => phys.tail_radiation_fraction,
        "amp_decay_ratio" => phys.amp_decay_ratio)
    problem.solutions !== nothing &&
        _add_exact_baseline!(pdict, sg_diag(_exact_series_1d(problem, ts, xs)...))
    if method isa MethodOfLines
        pdict["energy_phys_max_rel"] = en.phys_max_rel
        pdict["modified_energy_max_rel"] = en.mod_max_rel
    end
    cond_raw, cond_eq = _attach_ansatz_diagnostics!(pdict, problem, method, r.result)
    return _make_record(; stem, label, problem = :sine_gordon, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = err_kind,
        max_field_error = max_err, final_field_error = fin_err,
        energy_max_rel = en.ed.max_rel_err, energy_osc = en.ed.osc_amplitude,
        energy_drift_slope = en.ed.drift_slope, energy_total_drift = en.ed.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        noether_drift = phys.max_dP, cond_M_raw = cond_raw,
        cond_M_equilibrated = cond_eq, physics = pdict, t = en.t_series,
        energy_series = r.e_series)
end

function _run_transport_case(problem, method; stem, label, method_sym, tag,
        periodic::Bool = true, u_exact = nothing)
    r = _run_pde_method(problem, method)
    ts, xs, u1, _, _ = _extract_series_1d(problem, r.result; comp = 1)
    _, _, ψ, _, _ = _extract_series_1d(problem, r.result; comp = 2)
    if periodic && isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        xs = xs[1:(end - 1)]
        u1 = [a[1:(end - 1)] for a in u1]
        ψ = [a[1:(end - 1)] for a in ψ]
    end
    tr_diag(u_, ψ_) = linear_transport_physics_diagnostics(ts, xs, u_, ψ_;
        c = problem.params.c, periodic, u_exact)
    phys = tr_diag(u1, ψ)
    errs = Float64.(solution_error(problem, r.result))
    # The drifts come from the stored traces under the ansatz's own space rule, relative to the
    # first trace, so that the projection error of the initial data has keys of its own.
    a = ansatz(method)
    u_first(t, x) = problem.solutions.u(t, x, problem.params)[eachindex(x)]
    drifts = transport_drift_diagnostics(r.result.traces,
        MultisymplecticIntegrators.space_quadrature_weights(a),
        MultisymplecticIntegrators.space_quadrature_nodes(a), ts, u_first)
    pdict = Dict{String, Any}(
        "mass_rel_drift" => drifts.mass_rel_drift,
        "l2_rel_drift" => drifts.l2_rel_drift,
        "mass_rel_drift_exact" => drifts.mass_rel_drift_exact,
        "l2_rel_drift_exact" => drifts.l2_rel_drift_exact,
        "mass_projection_error" => drifts.mass_projection_error,
        "l2_projection_error" => drifts.l2_projection_error,
        "min_u" => phys.min_u,
        "max_overshoot" => phys.max_overshoot,
        "tv_ratio" => phys.tv_ratio,
        "speed_error" => phys.speed_error,
        "broadening" => phys.broadening,
        "max_adjoint_norm" => phys.max_adjoint_norm,
        "inflow_err" => phys.inflow_err,
        "interior_err" => phys.interior_err)
    u_ex1 = first(_exact_series_1d(problem, ts, xs; comp = 1))
    ψ_ex = first(_exact_series_1d(problem, ts, xs; comp = 2))
    _add_exact_baseline!(pdict, tr_diag(u_ex1, ψ_ex))
    cond_raw = NaN
    if method isa SpaceTimeGalerkin && ansatz(method) isa WarpedSplineAnsatz
        a_w = ansatz(method)
        wd = warped_spline_diagnostics(problem, a_w, r.result.traces)
        pdict["min_J"] = wd.min_J
        pdict["max_J"] = wd.max_J
        cond_raw = wd.max_weighted_mass_cond
        if a_w.warp isa Periodic && a_w.nwarp == 0 && !isempty(r.result.traces)
            ξ1 = Float64(first(MultisymplecticIntegrators.space_quadrature_nodes(a_w)))
            s_fin = Float64(r.result.traces[end].x[1]) - ξ1
            s_ex = Float64(problem.params.c) *
                   Float64(timespan(problem)[2] - timespan(problem)[1])
            pdict["final_shift"] = s_fin
            pdict["shift_error"] = abs(s_fin - s_ex)
        end
    end
    return _make_record(;
        stem, label, problem = :linear_transport, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = "exact_max_abs",
        max_field_error = maximum(errs), final_field_error = errs[end],
        energy_max_rel = isempty(r.e_series) ? NaN : maximum(abs, r.e_series),
        energy_osc = NaN, energy_drift_slope = NaN, energy_total_drift = NaN,
        cond_M_raw = cond_raw, physics = pdict, t = ts[2:end], energy_series = r.e_series)
end

function _run_linear_layer_case(problem, method; stem, label, method_sym, tag, V_fn, dV_fn,
        z_fn = nothing, ω_exact = nothing, periodic::Bool = false, u_exact = nothing,
        oracle = nothing, do_symp::Bool = false, do_ms::Bool = false)
    r = _run_pde_method(problem, method)
    ts, xs, us, vs, ws = _extract_series_1d(problem, r.result; comp = 1)
    if periodic && isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        xs = xs[1:(end - 1)]
        us = [a[1:(end - 1)] for a in us]
        vs = [a[1:(end - 1)] for a in vs]
        ws = [a[1:(end - 1)] for a in ws]
    end
    phys = linear_layer_physics_diagnostics(ts, xs, us, vs, ws; V_fn, dV_fn, z_fn, ω_exact,
        periodic, u_exact)
    err_kind = problem.solutions !== nothing ? "exact_max_abs" :
               (oracle !== nothing ? "oracle_max_abs" : "none")
    max_err, fin_err = if problem.solutions !== nothing
        errs = Float64.(solution_error(problem, r.result))
        maximum(errs), errs[end]
    elseif oracle !== nothing
        errs = _oracle_max_abs_errors(oracle, xs, (us,), ts)
        maximum(errs), errs[end]
    else
        NaN, NaN
    end
    # For `MethodOfLines`, the quadrature energies at the midpoint traces, so that the
    # endpoint velocity's O(h) shift does not enter, with physical and modified energy apart.
    en = _energy_record(problem, method, r, phys.energy, ts)
    symp_val = NaN
    rev_val = NaN
    if do_symp
        if method isa MethodOfLines
            sfn, q0, p0 = mol_step_map(problem, method)
            efd = method.μ > 0 ? min(1e-5, 0.1 * method.μ) : 1e-4
            symp_val = symplecticity_defect(sfn, q0, p0; eps_fd = efd).defect
            rev_val = time_reversibility_defect(sfn, q0, p0; nsteps = 4)
        else
            symp_val, rev_val = _slab_defects(problem, method; eps_fd = 1e-4)
        end
    end
    ms_val = do_ms && method isa BoxScheme ? _box_ms_residual(problem, r.result.traces) :
             NaN
    pdict = Dict{String, Any}(
        "momentum_balance_residual" => phys.momentum_balance_residual,
        "rel_freq_err" => phys.rel_freq_err,
        "oscillatory_err" => phys.oscillatory_err,
        "evanescent_err" => phys.evanescent_err)
    if method isa MethodOfLines
        pdict["energy_phys_max_rel"] = en.phys_max_rel
        pdict["modified_energy_max_rel"] = en.mod_max_rel
    end
    cond_raw, cond_eq = _attach_ansatz_diagnostics!(pdict, problem, method, r.result)
    return _make_record(; stem, label, problem = :linear_layer, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = err_kind,
        max_field_error = max_err, final_field_error = fin_err,
        energy_max_rel = en.ed.max_rel_err, energy_osc = en.ed.osc_amplitude,
        energy_drift_slope = en.ed.drift_slope, energy_total_drift = en.ed.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        multisymplectic_res = ms_val, cond_M_raw = cond_raw,
        cond_M_equilibrated = cond_eq, physics = pdict, t = en.t_series,
        energy_series = r.e_series)
end

# The Yoshida-4 Fourier oracle of a 2D V-FTT case on `N` nodes per axis with the step `dt`, from
# the initial field and velocity of the ansatz, with every `save_every`-th step saved.
function _vftt_oracle_2d(problem::SeparableLagrangianPDEProblem{2, Float64},
        ansatz::VariationalFTTAnsatz, N, dt; save_every = 1)
    xsp, ysp = xspan(problem)
    x, _, _ = periodic_fourier_grid(N, xsp)
    y, _, _ = periodic_fourier_grid(N, ysp)
    q0, q̇0 = ansatz.q₀, ansatz.q̇₀
    field(q, z) = MultisymplecticIntegrators.vftt_field(problem, ansatz, q, z)
    u0 = [field(q0, (xi, yj)) for xi in x, yj in y]
    v0 = [ForwardDiff.derivative(τ -> field(q0 .+ τ .* q̇0, (xi, yj)), 0.0)
          for xi in x, yj in y]
    return yoshida4_periodic_2d(u0, v0, xsp, ysp, timespan(problem), dt; c = problem.c,
        m = problem.m, β = problem.β, save_every)
end

# The relative L² errors of the states `qs[n]` of a 2D V-FTT manifold at the times `ts[n]` against
# the oracle on `N` nodes per axis with the step `dt`, on the oracle's nodes, and the oracle's own
# error estimate: its relative L² difference at the last time from an oracle with twice the nodes
# and half the step, whose every second node per axis is a node of the oracle.
function _vftt_oracle_errors(problem::SeparableLagrangianPDEProblem{2, Float64},
        ansatz::VariationalFTTAnsatz, qs, ts; N, dt)
    oracle = _vftt_oracle_2d(problem, ansatz, N, dt)
    errors = map(qs, _oracle_indices(oracle.t, ts)) do q, k
        u = [MultisymplecticIntegrators.vftt_field(problem, ansatz, q, (xi, yj))
             for xi in oracle.x, yj in oracle.y]
        norm(u .- oracle.u[k]) / norm(oracle.u[k])
    end
    refined = _vftt_oracle_2d(problem, ansatz, 2N, dt / 2; save_every = typemax(Int))
    u_refined = refined.u[end][1:2:end, 1:2:end]
    return (; errors, refinement_diff = norm(oracle.u[end] .- u_refined) / norm(u_refined))
end

# Execute a V-FTT case. `oracle_2d = (; N, dt)` names the resolution of the oracle of a 2D case,
# against which the case records its field error. A case of more than two dimensions has no
# reference, and says so in its `error_kind`.
function _run_vftt_case(problem::SeparableLagrangianPDEProblem{d, Float64},
        ansatz::VariationalFTTAnsatz; stem, label, tag, do_symp::Bool = true,
        oracle_2d = nothing, notes::String = "") where {d}
    res = integrate(problem, ansatz)
    phys = separable_physics_diagnostics(problem, ansatz, res)
    e_series_full = Float64.(energy_error(problem, ansatz, res))
    e_series = length(e_series_full) == length(res.times) ? e_series_full[2:end] :
               e_series_full
    symp_val = NaN
    rev_val = NaN
    if do_symp
        vstep, vq0, vp0 = vftt_step_map(problem, ansatz)
        symp_val = symplecticity_defect(vstep, vq0, vp0; eps_fd = 1e-4).defect
        rev_val = time_reversibility_defect(vstep, vq0, vp0; nsteps = 4)
    end
    # After its first entry at `t₀`, the energy series holds the energy of each step's
    # midpoint state, so it is archived at the midpoint times.
    ts = Float64.(res.times)
    t_mid = [0.5 * (ts[n] + ts[n + 1]) for n in 1:(length(ts) - 1)]
    pdict = Dict{String, Any}(
        "max_dP" => phys.max_dP,
        "max_inertia_fraction" => phys.max_inertia_fraction,
        "energy_phys_max_rel" => phys.energy_physical.max_rel_err,
        "energy_phys_drift_slope" => phys.energy_physical.drift_slope,
        "max_exchange_defect" => phys.max_exchange_defect,
        "dimension" => d)
    max_err = NaN
    fin_err = NaN
    err_kind = d > 2 ? "no_reference" : "none"
    if oracle_2d !== nothing
        err_kind = "oracle_rel_l2"
        ref = _vftt_oracle_errors(problem, ansatz, eachcol(res.q), ts; oracle_2d...)
        max_err = maximum(ref.errors)
        fin_err = ref.errors[end]
        pdict["oracle_refinement_diff"] = ref.refinement_diff
    end
    max_res = isempty(res.residual) ? 0.0 : Float64(maximum(res.residual))
    max_ratio = isempty(res.bound) ? NaN :
                maximum(zip(res.residual, res.bound)) do (r, b)
        Float64(r) / max(Float64(b), eps(Float64))
    end
    return _make_record(; stem, label, problem = :separable, method = :vftt, tag,
        dofs = length(ansatz.q₀), horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = all(res.converged) ? :ok : :unconverged,
        converged_all = all(res.converged), max_iters = 0, max_res, max_res_over_bound = max_ratio,
        error_kind = err_kind, max_field_error = max_err, final_field_error = fin_err,
        energy_max_rel = phys.energy_modified.max_rel_err,
        energy_osc = phys.energy_modified.osc_amplitude,
        energy_drift_slope = phys.energy_modified.drift_slope,
        energy_total_drift = phys.energy_modified.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        noether_drift = phys.max_dP, cond_M_raw = phys.max_cond_raw,
        cond_M_equilibrated = phys.max_cond_equilibrated, physics = pdict,
        t = t_mid, energy_series = e_series, notes)
end

# Execute a 1D periodic φ⁴ `MethodOfLines` case (`MovingAtomAnsatz`) against a 1D periodic
# Yoshida-4 Fourier oracle.
function _run_phi4_1d_mol_case(problem::LagrangianPDEProblem, method::MethodOfLines;
        stem, label, method_sym, tag, oracle, do_symp::Bool = true)
    r = _run_pde_method(problem, method)
    ts, xs, us, _, _ = _extract_series_1d(problem, r.result; comp = 1)
    if isapprox(xs[end] - xs[1], xspan(problem)[2] - xspan(problem)[1])
        us = [a[1:(end - 1)] for a in us]
    end
    me = _mol_trace_energies(problem, method, r.result)
    ed_phys = energy_oscillation_and_drift(me.t_mid, me.E_phys)
    ed_mod = energy_oscillation_and_drift(me.t_mid, me.E_mod)
    rels = map(enumerate(_oracle_indices(oracle.t, ts))) do (n, k)
        u_ref = vec(oracle.u[k])
        norm(us[n] .- u_ref) / max(norm(u_ref), eps(Float64))
    end
    symp_val = NaN
    rev_val = NaN
    if do_symp
        sfn, q0, p0 = mol_step_map(problem, method)
        symp_val = symplecticity_defect(sfn, q0, p0; eps_fd = 1e-4).defect
        rev_val = time_reversibility_defect(sfn, q0, p0; nsteps = 4)
    end
    pdict = Dict{String, Any}(
        "energy_phys_max_rel" => ed_phys.max_rel_err,
        "modified_energy_max_rel" => ed_mod.max_rel_err)
    cond_raw, cond_eq = _attach_ansatz_diagnostics!(pdict, problem, method, r.result)
    return _make_record(; stem, label, problem = :separable, method = method_sym, tag,
        dofs = r.dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = r.converged_all ? :ok : :unconverged,
        converged_all = r.converged_all, max_iters = r.max_iters, max_res = r.max_res,
        max_res_over_bound = r.max_ratio, error_kind = "oracle_rel_l2",
        max_field_error = maximum(rels), final_field_error = rels[end],
        energy_max_rel = ed_mod.max_rel_err, energy_osc = ed_mod.osc_amplitude,
        energy_drift_slope = ed_mod.drift_slope, energy_total_drift = ed_mod.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        cond_M_raw = cond_raw, cond_M_equilibrated = cond_eq, physics = pdict,
        t = me.t_mid, energy_series = r.e_series)
end

# Execute a 1+1D or 2+1D `ZoomComposedAnsatz` case against an independent DST-I Yoshida-4
# oracle, tracking physical vs. modified energy, `R_perp`, mass conditioning, and canonical
# step-map symplecticity / reversibility.
function _run_zoom_case(problem::SeparableLagrangianPDEProblem{d, Float64},
        ansatz::ZoomComposedAnsatz; stem, label, method_sym = :zoom_composed, tag,
        oracle = nothing, do_symp::Bool = (d == 1), do_rev::Bool = true,
        notes::String = "") where {d}
    res = integrate(problem, ansatz)
    phys = zoom_physics_diagnostics(problem, ansatz, res)
    e_series_full = Float64.(energy_error(problem, ansatz, res))
    e_series = length(e_series_full) == length(res.times) ? e_series_full[2:end] :
               e_series_full
    max_err = NaN
    fin_err = NaN
    err_kind = "none"
    if oracle !== nothing
        err_kind = "oracle_rel_l2"
        idxs = _oracle_indices(oracle.t, Float64.(res.times))
        rels = map(enumerate(idxs)) do (n, k)
            q_n = view(res.q, :, n)
            if d == 1
                u_num = [Float64(MultisymplecticIntegrators.zoom_field(
                             problem, ansatz, q_n,
                             (xi,))) for xi in oracle.x]
                u_ref = vec(oracle.u[k])
                norm(u_num .- u_ref) / max(norm(u_ref), eps(Float64))
            else
                U_num = [Float64(MultisymplecticIntegrators.zoom_field(
                             problem, ansatz, q_n,
                             (xi, yj))) for xi in oracle.x, yj in oracle.y]
                u_ref = oracle.u[k]
                norm(U_num .- u_ref) / max(norm(u_ref), eps(Float64))
            end
        end
        max_err = maximum(rels)
        fin_err = rels[end]
    end
    symp_val = NaN
    rev_val = NaN
    if do_symp || do_rev
        zstep, zq0, zp0 = zoom_step_map(problem, ansatz)
        do_symp && (symp_val = symplecticity_defect(zstep, zq0, zp0; eps_fd = 1e-4).defect)
        do_rev && (rev_val = time_reversibility_defect(zstep, zq0, zp0; nsteps = 4))
    end
    ts = Float64.(res.times)
    t_mid = [0.5 * (ts[n] + ts[n + 1]) for n in 1:(length(ts) - 1)]
    pdict = Dict{String, Any}(
        "max_inertia_fraction" => phys.max_inertia_fraction,
        "energy_phys_max_rel" => phys.energy_physical.max_rel_err,
        "energy_phys_drift_slope" => phys.energy_physical.drift_slope,
        "init_R_perp" => phys.init_R_perp,
        "max_R_perp" => phys.max_R_perp,
        "final_R_perp" => phys.final_R_perp,
        "dimension" => d,
        "zoom_max" => Float64(ansatz.zoom_max))
    max_res = isempty(res.residual) ? 0.0 : Float64(maximum(res.residual))
    max_ratio = isempty(res.bound) ? NaN :
                maximum(zip(res.residual, res.bound)) do (r, b)
        Float64(r) / max(Float64(b), eps(Float64))
    end
    dofs = ansatz.zoom_max == 0 ? length(ansatz.q₀) - 2d : length(ansatz.q₀)
    return _make_record(; stem, label, problem = :separable, method = method_sym, tag,
        dofs, horizon = timespan(problem)[2] - timespan(problem)[1],
        dt = timestep(problem), status = res.converged ? :ok : :unconverged,
        converged_all = Bool(res.converged), max_iters = 0, max_res,
        max_res_over_bound = max_ratio, error_kind = err_kind,
        max_field_error = max_err, final_field_error = fin_err,
        energy_max_rel = phys.energy_modified.max_rel_err,
        energy_osc = phys.energy_modified.osc_amplitude,
        energy_drift_slope = phys.energy_modified.drift_slope,
        energy_total_drift = phys.energy_modified.total_drift,
        symplecticity_defect_val = symp_val, reversibility_defect_val = rev_val,
        cond_M_raw = phys.max_cond_raw, cond_M_equilibrated = phys.max_cond_equilibrated,
        normal_residual = phys.max_R_perp, physics = pdict, t = t_mid,
        energy_series = e_series, notes)
end

# ---- Wave 2b problem & initial-state builders --------------------------------

function _warped_twopeak_transport_problem(; T = Float64, timespan = (0.0, 2.0),
        timestep = 0.1, xstep = 2π / 256)
    L = T(2π)
    f(x) = exp(T(-22) * (one(T) - cos(x - T(π)))) +
           T(0.6) * exp(T(-35) * (one(T) - cos(x - (T(π) + T(0.35)))))
    df(x) = ForwardDiff.derivative(f, x)
    sols = (u = field_exact((t, x, p) -> (f(x - p.c * t), zero(T)), 2),
        v = field_exact((t, x, p) -> (-p.c * df(x - p.c * t), zero(T)), 2),
        w = field_exact((t, x, p) -> (df(x - p.c * t), zero(T)), 2))
    xsp = (zero(T), L)
    tspan = (T(timespan[1]), T(timespan[2]))
    return LagrangianPDEProblem(LinearTransport.density(); D = 2,
        ics_function = (x, p) -> field_initial_data(sols, x, p, 2, tspan[1]),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 2, xsp),
        solutions = sols, timespan = tspan, timestep = T(timestep), xspan = xsp,
        xstep = T(xstep), params = (c = one(T),))
end

function _warped_sg_pulse_problem(; T = Float64, timespan = (0.0, 0.8), timestep = 0.04,
        xstep = 2π / 64)
    L = T(2π)
    f(x) = T(0.8) * exp(T(-8) * (one(T) - cos(x - T(π))))
    df(x) = T(-6.4) * sin(x - T(π)) * exp(T(-8) * (one(T) - cos(x - T(π))))
    sols = (u = field_exact((t, x, p) -> f(x), 1),
        v = field_exact((t, x, p) -> -T(0.4) * df(x), 1),
        w = field_exact((t, x, p) -> df(x), 1))
    xsp = (zero(T), L)
    tspan = (T(timespan[1]), T(timespan[2]))
    return LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
        ics_function = (x, p) -> field_initial_data(sols, x, p, 1, tspan[1]),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 1, xsp),
        timespan = tspan, timestep = T(timestep), xspan = xsp, xstep = T(xstep),
        params = (c = one(T),))
end

function _atoms_wave_pulse_problem(; T = Float64, timespan = (0.0, 1.0), timestep = 0.02,
        xstep = 1.0 / 96)
    wd, off, half = T(0.14), T(0.15), T(0.5)
    F(ξ) = exp(-sin(T(π) * (ξ - half))^2 / wd^2)
    Fp(ξ) = -2 * T(π) * sin(T(π) * (ξ - half)) * cos(T(π) * (ξ - half)) / wd^2 * F(ξ)
    U(t, x) = (F(x - t - off) + F(x + t + off)) / 2
    V(t, x) = (-Fp(x - t - off) + Fp(x + t + off)) / 2
    W(t, x) = (Fp(x - t - off) + Fp(x + t + off)) / 2
    sols = (u = (t, x, p) -> U.(t, x), v = (t, x, p) -> V.(t, x), w = (t, x, p) -> W.(t, x))
    ics = (x, p) -> (u = reshape(U.(zero(T), x), :, 1), v = reshape(V.(zero(T), x), :, 1),
        w = reshape(W.(zero(T), x), :, 1))
    side(t, x) = (u = [U(t, x)], v = [V(t, x)], w = [W(t, x)])
    bcs = (t, p) -> (left = side(t, zero(T)), right = side(t, one(T)))
    return LagrangianPDEProblem(Wave.density(params = (c = one(T),));
        ics_function = ics, bcs_function = bcs, solutions = sols,
        timespan = (T(timespan[1]), T(timespan[2])), timestep = T(timestep),
        xspan = (zero(T), one(T)), xstep = T(xstep), params = (c = one(T),))
end

function _atoms_breather_problem(; T = Float64, ω = 0.6, η = 0.8, t0 = 0.5,
        timespan = (0.0, 4.0), timestep = 0.05, xspan = (-15.0, 15.0), xstep = 30.0 / 160)
    ωT, ηT, t0T = T(ω), T(η), T(t0)
    g(t, x) = (ηT / ωT) * sin(ωT * (t + t0T)) / cosh(ηT * x)
    gt(t, x) = ηT * cos(ωT * (t + t0T)) / cosh(ηT * x)
    gx(t, x) = -g(t, x) * ηT * tanh(ηT * x)
    U(t, x) = 4 * atan(g(t, x))
    V(t, x) = 4 * gt(t, x) / (1 + g(t, x)^2)
    W(t, x) = 4 * gx(t, x) / (1 + g(t, x)^2)
    sols = (u = (t, x, p) -> U.(t, x), v = (t, x, p) -> V.(t, x), w = (t, x, p) -> W.(t, x))
    ics = (x, p) -> (u = reshape(U.(zero(T), x), :, 1), v = reshape(V.(zero(T), x), :, 1),
        w = reshape(W.(zero(T), x), :, 1))
    a, b = T(xspan[1]), T(xspan[2])
    side(t, x) = (u = [U(t, x)], v = [V(t, x)], w = [W(t, x)])
    bcs = (t, p) -> (left = side(t, a), right = side(t, b))
    return LagrangianPDEProblem(
        SineGordon.density(params = (c = one(T), velocity = zero(T)));
        ics_function = ics, bcs_function = bcs, solutions = sols,
        timespan = (T(timespan[1]), T(timespan[2])), timestep = T(timestep), xspan = (a, b),
        xstep = T(xstep), params = (c = one(T), ω = ωT, η = ηT, t0 = t0T))
end

function _phi4_1d_periodic_problem(; T = Float64, c = 1.0, m = sqrt(0.15), β = 0.75,
        timespan = (0.0, 1.4), timestep = 0.04, xstep = 2π / 96)
    u = Symbolics.variable(:u)
    v = Symbolics.variable(:v)
    w = Symbolics.variable(:w)
    cs = Symbolics.variable(:c)
    ms = Symbolics.variable(:m)
    βs = Symbolics.variable(:β)
    L_expr = (v^2 - cs^2 * w^2 - ms^2 * u^2) / 2 - βs * u^4 / 4
    params = (c = T(c), m = T(m), β = T(β))
    d = LagrangianDensity(L_expr, u, v, w; params)
    Ldom = T(2π)
    # Two periodic Gaussian atoms: one right-moving, one left-moving on [0, 2π].
    F1(x) = T(0.6) * exp(-sin(T(π) * (x - T(2.0)) / Ldom)^2 / T(0.18)^2)
    F2(x) = T(0.5) * exp(-sin(T(π) * (x - T(4.3)) / Ldom)^2 / T(0.20)^2)
    dF1(x) = ForwardDiff.derivative(F1, x)
    dF2(x) = ForwardDiff.derivative(F2, x)
    u0(x) = F1(x) + F2(x)
    v0(x) = -T(0.6) * dF1(x) + T(0.5) * dF2(x)
    w0(x) = dF1(x) + dF2(x)
    ics = (xv, p) -> (u = reshape(u0.(xv), :, 1), v = reshape(v0.(xv), :, 1),
        w = reshape(w0.(xv), :, 1))
    side(x) = (u = [u0(x)], v = [v0(x)], w = [w0(x)])
    bcs = (t, p) -> (left = side(zero(T)), right = side(Ldom))
    return LagrangianPDEProblem(d; D = 1, ics_function = ics, bcs_function = bcs,
        solutions = nothing, timespan = (T(timespan[1]), T(timespan[2])),
        timestep = T(timestep), xspan = (zero(T), Ldom), xstep = T(xstep), params = params)
end

function _zoom_warp_1d(ξ, (a, b), c, β, σ, zoom_max)
    γ = zoom_max / (1 + exp(-β))
    g(z) = z - γ * σ * tanh((z - c) / σ)
    return a + (b - a) * (g(ξ) - g(a)) / (g(b) - g(a))
end

function _zoom_centre_start(target, side, β, σ; zoom_max = 0.82)
    c = target
    for _ in 1:8
        c -= (_zoom_warp_1d(c, side, c, β, σ, zoom_max) - target) * 0.8
    end
    return c
end

_zoom_packet(x) = 0.85 * exp(-((x - (π - 0.7)) / 0.2)^2 / 2)
_zoom_packet_x(x) = -(x - (π - 0.7)) / 0.2^2 * _zoom_packet(x)
_zoom_pulse(x, y) = 0.85 * exp(-(((x - (π - 0.5)) / 0.26)^2 + ((y - π) / 0.5)^2) / 2)
_zoom_pulse_x(x, y) = -(x - (π - 0.5)) / 0.26^2 * _zoom_pulse(x, y)
_zoom_pulse_y(x, y) = -(y - π) / 0.5^2 * _zoom_pulse(x, y)

function _zoom_start_state(d::Int, M::Int, nq::Int; α₀, α̇₀, zoom_max = 0.82, σ = 0.9)
    a, b = 0.0, 2π
    L = b - a
    ξ = [a + (i - 0.5) * L / nq for i in 1:nq]
    Φ = [sqrt(2 / L) * sin(m * π * (ξi - a) / L) for ξi in ξ, m in 1:M]
    warp(μ, ξi, t) = _zoom_warp_1d(ξi, (a, b), α₀[2μ - 1] + t * α̇₀[2μ - 1],
        α₀[2μ] + t * α̇₀[2μ], σ, zoom_max)
    x = [warp(μ, ξi, 0.0) for ξi in ξ, μ in 1:d]
    ẋ = [ForwardDiff.derivative(t -> warp(μ, ξi, t), 0.0) for ξi in ξ, μ in 1:d]
    if d == 1
        U = _zoom_packet.(x[:, 1])
        Ut = -_zoom_packet_x.(x[:, 1]) .+ ẋ[:, 1] .* _zoom_packet_x.(x[:, 1])
        C, Ċ = (L / nq) .* (Φ' * U), (L / nq) .* (Φ' * Ut)
    else
        U = [_zoom_pulse(x[i, 1], x[j, 2]) for i in 1:nq, j in 1:nq]
        Ut = [-_zoom_pulse_x(x[i, 1], x[j, 2]) +
              ẋ[i, 1] * _zoom_pulse_x(x[i, 1], x[j, 2]) +
              ẋ[j, 2] * _zoom_pulse_y(x[i, 1], x[j, 2]) for i in 1:nq, j in 1:nq]
        C, Ċ = (L / nq)^2 .* (Φ' * U * Φ), (L / nq)^2 .* (Φ' * Ut * Φ)
    end
    return [collect(Float64, α₀); vec(C)], [collect(Float64, α̇₀); vec(Ċ)]
end

# The Yoshida-4 DST-I oracle of the 1D Dirichlet φ⁴ zoom cases (`m² = 0.15`, `β = 0.75`,
# `t ∈ [0, 1.4]`) on `N` interior modes with step `dt`; it stores the boundary nodes too.
function _zoom_oracle_1d(N, dt)
    x_int, _, _ = dirichlet_sine_grid(N, (0.0, 2π))
    u0 = reshape(_zoom_packet.(x_int), :, 1)
    v0 = reshape(-_zoom_packet_x.(x_int), :, 1)
    accel!(out, U, D2, _) = begin
        mul!(out, D2, U)
        @. out = out - 0.15 * U - 0.75 * U^3
        return nothing
    end
    return yoshida4_dirichlet_1d(u0, v0, (0.0, 2π), (0.0, 1.4), dt, accel!)
end

# The Yoshida-4 DST-I oracle of the 2D trapped Dirichlet φ⁴ zoom cases (`m² = 0.15`,
# `β = 0.75`, trap `(0, 4)`, `t ∈ [0, 1]`) on `N × N` interior modes with step `dt`; it
# stores the interior nodes only.
function _zoom_oracle_2d(N, dt)
    xs, _, _ = dirichlet_sine_grid(N, (0.0, 2π))
    u0 = [_zoom_pulse(xi, yj) for xi in xs, yj in xs]
    v0 = [-_zoom_pulse_x(xi, yj) for xi in xs, yj in xs]
    return yoshida4_dirichlet_2d(u0, v0, (0.0, 2π), (0.0, 2π), (0.0, 1.0), dt;
        c = 1.0, m = sqrt(0.15), β = 0.75, trap = (0.0, 4.0))
end

# The relative L² difference at the final time between the zoom oracle `or` on `N` modes
# with step `dt` and its refinement on `2N + 1` modes with step `dt / 2`, on the nodes of
# `or`: the oracle's own error estimate. Every second node of the refinement is a node of
# `or`, from the first in 1D (boundary nodes stored) and from the second in 2D (not stored).
function _zoom_oracle_refinement_diff_1d(or, N, dt)
    u_f = _zoom_oracle_1d(2N + 1, dt / 2).u[end][1:2:end, :]
    return norm(or.u[end] .- u_f) / max(norm(u_f), eps(Float64))
end

function _zoom_oracle_refinement_diff_2d(or, N, dt)
    u_f = _zoom_oracle_2d(2N + 1, dt / 2).u[end][2:2:end, 2:2:end]
    return norm(or.u[end] .- u_f) / max(norm(u_f), eps(Float64))
end

# ---- Registry of all cases ---------------------------------------------------

function build_cases()
    cases = NamedTuple[]
    # `expected` is the status other than `:ok` that a case is known to end with, and `reason`
    # says why; such a run does not make the driver exit non-zero.
    add!(stem, label, problem, method, tag, fn; expected = :ok, reason = "") = push!(cases,
        (; stem, label, problem, method, tag, run = fn, expected, reason))

    # ==== TAG: SMOKE (all 6 non-Vlasov problem families, all methods) ====

    add!("wave-dir-box-smoke",
        "Wave Dir · BoxScheme",
        :wave,
        :box,
        :smoke,
        () -> begin
            p = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.05)
            _run_wave_case(p, BoxScheme(); stem = "wave-dir-box-smoke",
                label = "Wave Dir · BoxScheme", method_sym = :box, tag = :smoke,
                boundary = :dirichlet, k_init = 1, do_ms = true)
        end)

    add!("wave-dir-bspline-smoke",
        "Wave Dir · TensorBSpline",
        :wave,
        :bspline,
        :smoke,
        () -> begin
            p = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.05)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 12), xspan = (0.0, 1.0),
                x_boundary = Dirichlet(), n = 3)
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "wave-dir-bspline-smoke", label = "Wave Dir · TensorBSpline",
                method_sym = :bspline, tag = :smoke, boundary = :dirichlet, k_init = 1,
                do_symp = true)
        end)

    add!("wave-per-comoving-smoke", "Wave Per Pulse · CoMovingSpline", :wave, :comoving,
        :smoke, () -> begin
            p = _periodic_wave_pulse_problem(timespan = (0.0, 0.5), timestep = 0.025,
                xstep = 1.0 / 64)
            xm = _graded_periodic_mesh(16, (0.0, 1.0), 0.5)
            a = CoMovingSplineAnsatz(degree = (1, 3), ncells = (1, 16), xmesh = xm, n = 4)
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "wave-per-comoving-smoke",
                label = "Wave Per Pulse · CoMovingSpline", method_sym = :comoving,
                tag = :smoke, boundary = :periodic, pulse_sigma = 0.05)
        end)

    add!("vecwave-per-bspline-smoke", "PeriodicVectorWave · TensorBSpline",
        :periodic_vector_wave, :bspline,
        :smoke,
        () -> begin
            p = PeriodicVectorWave.problem(timespan = (0.0, 1.0), timestep = 0.05,
                xstep = 2π / 32)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 16), xspan = (0.0, 2π),
                x_boundary = Periodic(), n = 3)
            _run_vector_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "vecwave-per-bspline-smoke",
                label = "PeriodicVectorWave · TensorBSpline",
                problem_sym = :periodic_vector_wave, method_sym = :bspline, tag = :smoke,
                c = p.params.c, m = p.params.m, β = p.params.β, periodic = true,
                rotating_a = p.params.a, rotating_k = p.params.k, do_symp = true)
        end)

    add!("vecwave-proto-nested-smoke", "PeriodicVectorWave Proto · NestedSymbolic",
        :periodic_vector_wave, :nested_symbolic,
        :smoke,
        () -> begin
            p = PeriodicVectorWave.prototype_problem(
                timespan = (0.0, 1.0), timestep = 0.05,
                xstep = 2π / 32)
            # Independent Fourier Yoshida-4 oracle
            c, m, β = p.params.c, p.params.m, p.params.β
            accel!(out, U, D2, _) = begin
                mul!(out, D2, U)
                r2 = @. U[:, 1]^2 + U[:, 2]^2
                @. out = c^2 * out - (m^2 + β * r2) * U
                return nothing
            end
            function oracle(N, dt)
                x_or, _, _ = periodic_fourier_grid(N, (0.0, 2π))
                u0 = hcat(0.6 .* cos.(x_or), 0.5 .* sin.(x_or))
                v0 = hcat(0.4 .* sin.(x_or), 0.5 .* cos.(x_or))
                return yoshida4_periodic_1d(u0, v0, (0.0, 2π), (0.0, 1.0), dt, accel!)
            end
            or = oracle(32, 0.005)
            ans = NestedSymbolicAnsatz(_periodic_vw_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4)
            # Linear(4, 2) maps `[cos x, sin x, cos 3x, sin 3x]` -> `(0.6 cos x, 0.5 sin x)`
            θ0 = [0.6, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
            meth = MethodOfLines(ans, θ0)
            rec = _run_vector_wave_case(p, meth; stem = "vecwave-proto-nested-smoke",
                label = "PeriodicVectorWave Proto · NestedSymbolic",
                problem_sym = :periodic_vector_wave, method_sym = :nested_symbolic,
                tag = :smoke, c, m, β, periodic = true, oracle = or, do_symp = true)
            rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
                oracle(64, 0.0025))
            rec
        end)

    add!("sg-kink-nested-smoke", "SineGordon Kink · NestedSymbolic (2 DOF)", :sine_gordon,
        :nested_symbolic, :smoke,
        () -> begin
            p = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.1,
                xspan = (-16.0, 16.0), xstep = 0.25)
            γ = SineGordon.lorentz_factor(p.params)
            ans = NestedSymbolicAnsatz(_kink_chain(); x_boundary = Free(), ncells = 64,
                nq = 6, quadrature_span = (-16.0, 16.0))
            meth = MethodOfLines(ans, [γ, 0.0])
            _run_sine_gordon_case(p, meth; stem = "sg-kink-nested-smoke",
                label = "SineGordon Kink · NestedSymbolic (2 DOF)",
                method_sym = :nested_symbolic, tag = :smoke, periodic = false,
                v0 = p.params.velocity, γ, do_symp = true)
        end)

    add!("sg-hirota-bspline-smoke", "SineGordon Hirota Collision · TensorBSpline",
        :sine_gordon, :bspline,
        :smoke,
        () -> begin
            p = _hirota_collision_problem(timespan = (-1.0, 1.0), timestep = 0.05,
                xspan = (-8.0, 8.0), xstep = 0.25)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 32), xspan = (-8.0, 8.0),
                x_boundary = Periodic(), n = 3)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-hirota-bspline-smoke",
                label = "SineGordon Hirota Collision · TensorBSpline",
                method_sym = :bspline, tag = :smoke, periodic = true)
        end)

    add!("transport-per-bspline-smoke", "LinearTransport Per · TensorBSpline",
        :linear_transport, :bspline,
        :smoke,
        () -> begin
            p = _periodic_transport_problem(timespan = (0.0, 0.5), timestep = 0.025,
                xstep = 1.0 / 64)
            a = TensorBSplineAnsatz(degree = 3, ncells = (1, 24), xspan = (0.0, 1.0),
                x_boundary = Periodic())
            _run_transport_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "transport-per-bspline-smoke",
                label = "LinearTransport Per · TensorBSpline", method_sym = :bspline,
                tag = :smoke, periodic = true)
        end)

    add!("transport-per-comoving-smoke", "LinearTransport Per · CoMovingSpline",
        :linear_transport, :comoving,
        :smoke,
        () -> begin
            p = _periodic_transport_problem(timespan = (0.0, 0.5), timestep = 0.025,
                xstep = 1.0 / 64)
            xm = _graded_periodic_mesh(23, (0.0, 1.0), 0.5)
            a = CoMovingSplineAnsatz(degree = (1, 3), ncells = (1, 23), xmesh = xm, n = 4)
            _run_transport_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "transport-per-comoving-smoke",
                label = "LinearTransport Per · CoMovingSpline", method_sym = :comoving,
                tag = :smoke, periodic = true)
        end)

    add!("layer-airy-box-smoke", "LinearLayer Airy · BoxScheme", :linear_layer, :box,
        :smoke, () -> begin
            p = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.025, xstep = 0.025)
            pp = p.params
            V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
            dV_fn(_) = pp.a^3
            _run_linear_layer_case(p, BoxScheme(); stem = "layer-airy-box-smoke",
                label = "LinearLayer Airy · BoxScheme", method_sym = :box, tag = :smoke,
                V_fn, dV_fn, ω_exact = pp.ω, do_ms = true)
        end)

    add!("layer-airy-nested-smoke", "LinearLayer Airy · NestedSymbolic", :linear_layer,
        :nested_symbolic, :smoke,
        () -> begin
            p = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.025, xstep = 0.025)
            pp = p.params
            V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
            dV_fn(_) = pp.a^3
            ans = NestedSymbolicAnsatz(
                _airy_chain(); x_boundary = Dirichlet(), ncells = 16,
                nq = 4)
            θ_start = [0.5, 0.5, 0.1, 0.1, 0.1]
            θ0 = fit_parameters(ans, p, θ_start)
            meth = MethodOfLines(ans, θ0; anchor = :kinetic, μ = 1e-4)
            _run_linear_layer_case(p, meth; stem = "layer-airy-nested-smoke",
                label = "LinearLayer Airy · NestedSymbolic", method_sym = :nested_symbolic,
                tag = :smoke, V_fn, dV_fn, ω_exact = pp.ω, do_symp = true)
        end)

    add!("sep-2d-vftt-smoke", "Separable 2D φ⁴ Two Atoms · VariationalFTT", :separable,
        :vftt, :smoke,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
                timespan = (0.0, 0.3), timestep = 0.015, c = 0.5, m = 0.5, β = 1.0)
            q0 = [0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15]
            q̇0 = [0.0, 0.70, 0.15, 0.0, 0.0, 0.0, -0.70, -0.15, 0.0, 0.0]
            # The factors are Gaussians of standard deviation ≈ 0.036 in `x`. At `nq = 48`
            # the tensor rule gives the energy of the field to six digits; at `nq = 24` it
            # is 1.3 % off. The field error that remains at `nq = 48`, 1.73 at `t = 0.3`, is
            # the reduced model's: a second integrator of the same reduced Lagrangian gives
            # the same error, as `scripts/vftt_2d_resolution.jl` prints.
            ans = VariationalFTTAnsatz(q0, q̇0; nq = 48, inertia = 1e-4)
            _run_vftt_case(p, ans; stem = "sep-2d-vftt-smoke",
                label = "Separable 2D φ⁴ Two Atoms · VariationalFTT", tag = :smoke,
                do_symp = true, oracle_2d = (; N = 48, dt = 0.0025))
        end)

    # ==== TAG: WAVE1 (multi-period physics horizons, out-of-manifold & high-D) ====

    add!("wave-inhom-bspline-w1", "Wave Inhom Dir · TensorBSpline (Poynting)", :wave,
        :bspline, :wave1,
        () -> begin
            p = _inhom_dirichlet_wave_problem(timespan = (0.0, 4.0), timestep = 0.05,
                xstep = 0.025)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 16), xspan = (0.0, 1.0),
                x_boundary = Free(), n = 3)
            _run_wave_case(p, SpaceTimeGalerkin(a, WeakInitialAndBoundaryConditions());
                stem = "wave-inhom-bspline-w1",
                label = "Wave Inhom Dir · TensorBSpline (Poynting)",
                method_sym = :bspline, tag = :wave1, boundary = :dirichlet, k_init = 1)
        end)

    add!("wave-large-cfl-gauss3-w1", "Wave Dir Large-CFL · B-Spline (n = (3, 3))", :wave,
        :bspline, :wave1,
        () -> begin
            # c = 0.5, Δx = 1/16, h = 0.25 => CFL = c h / Δx = 2.0 > 1. With explicit
            # full-rank time quadrature n = (3, 3) (rather than the unconditionally stable
            # default n_t = p = 2), the one-step spectral radius at CFL = 2 for degree 2 is
            # ρ ≈ 1.13 (ρ ≈ 3 for degree 1), so this degree-2 run is unstable; its 20 steps
            # amplify round-off in the high modes by about 1.13^20 ≈ 12, which stays far
            # below the discretisation error.
            p = Wave.problem(timespan = (0.0, 5.0), timestep = 0.25, xstep = 0.05)
            a = TensorBSplineAnsatz(degree = (2, 2), ncells = (1, 16), xspan = (0.0, 1.0),
                x_boundary = Dirichlet(), n = (3, 3))
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "wave-large-cfl-gauss3-w1",
                label = "Wave Dir Large-CFL · B-Spline (n = (3, 3))",
                method_sym = :bspline, tag = :wave1, boundary = :dirichlet, k_init = 1)
        end)

    add!("vecwave-nl-dir-bspline-w1", "VectorWave NL Dir (β=1) · TensorBSpline",
        :vector_wave, :bspline,
        :wave1,
        () -> begin
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 16), xspan = (0.0, 1.0),
                x_boundary = Dirichlet(), n = 3)
            _vecwave_nl_dir_case(a; stem = "vecwave-nl-dir-bspline-w1",
                label = "VectorWave NL Dir (β=1) · TensorBSpline", method_sym = :bspline,
                tag = :wave1)
        end)

    add!("vecwave-strong-beta5-bspline-w1", "PeriodicVectorWave (β=5) · TensorBSpline",
        :periodic_vector_wave, :bspline,
        :wave1,
        () -> begin
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 24), xspan = (0.0, 2π),
                x_boundary = Periodic(), n = 3)
            _vecwave_beta5_case(a; stem = "vecwave-strong-beta5-bspline-w1",
                label = "PeriodicVectorWave (β=5) · TensorBSpline", method_sym = :bspline,
                tag = :wave1)
        end)

    add!("sg-breather-bspline-w1", "SineGordon Breather · TensorBSpline",
        :sine_gordon, :bspline,
        :wave1,
        () -> begin
            # Start at maximum breather amplitude `t0 = π / (2 ω)` and run 1 full period.
            ω = 0.6
            t0 = π / (2 * ω)
            period = 2π / ω
            p = _sg_breather_problem(ω = ω, timespan = (t0, t0 + period),
                timestep = period / 200, xspan = (-10.0, 10.0), xstep = 0.25)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 40), xspan = (-10.0, 10.0),
                x_boundary = Periodic(), n = 3)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-breather-bspline-w1",
                label = "SineGordon Breather · TensorBSpline", method_sym = :bspline,
                tag = :wave1, periodic = true, breather_period = period)
        end)

    add!("transport-inflow-bspline-w1", "LinearTransport Inflow · TensorBSpline (WeakBC)",
        :linear_transport, :bspline,
        :wave1,
        () -> begin
            p = LinearTransport.problem(timespan = (0.0, 2.0), timestep = 0.05,
                xspan = (-0.5, 0.0), xstep = 0.025)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 16), xspan = (-0.5, 0.0),
                x_boundary = Free(), n = 3)
            u_ex(t, x) = LinearTransport.solution_u(t, x, p.params)[1]
            _run_transport_case(
                p, SpaceTimeGalerkin(a, WeakInitialAndBoundaryConditions());
                stem = "transport-inflow-bspline-w1",
                label = "LinearTransport Inflow · TensorBSpline (WeakBC)",
                method_sym = :bspline, tag = :wave1, periodic = false, u_exact = u_ex)
        end)

    add!("layer-per-bspline-w1", "LinearLayer Periodic Inhom · TensorBSpline",
        :linear_layer, :bspline,
        :wave1,
        () -> begin
            p = _periodic_linear_layer_problem(timespan = (0.0, 4.0), timestep = 0.05,
                xstep = 1.0 / 32)
            V_fn(x) = 1.0 + 0.49 * cos(2π * x)
            dV_fn(x) = -0.49 * 2π * sin(2π * x)
            function oracle(N, dt)
                x_or, _, _ = periodic_fourier_grid(N, (0.0, 1.0))
                u0 = reshape(cos.(2π .* x_or) .+ 0.3 .* sin.(4π .* x_or), :, 1)
                Vx = V_fn.(x_or)
                accel!(out, U, D2, _) = begin
                    mul!(out, D2, U)
                    @. out = out - Vx * U
                    return nothing
                end
                return yoshida4_periodic_1d(u0, zeros(N, 1), (0.0, 1.0), (0.0, 4.0), dt,
                    accel!)
            end
            or = oracle(32, 0.005)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0),
                x_boundary = Periodic(), n = 3)
            rec = _run_linear_layer_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "layer-per-bspline-w1",
                label = "LinearLayer Periodic Inhom · TensorBSpline",
                method_sym = :bspline, tag = :wave1, V_fn, dV_fn, periodic = true,
                oracle = or, do_symp = true)
            rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
                oracle(64, 0.0025))
            rec
        end)

    for d_dim in (2, 4, 6)
        add!(
            "sep-$(d_dim)d-vftt-w1", "Separable $(d_dim)D φ⁴ · VariationalFTT", :separable,
            :vftt, :wave1,
            () -> begin
                sides = ntuple(_ -> (0.0, 1.0), d_dim)
                p = SeparableLagrangianPDEProblem(; xspan = sides, timespan = (0.0, 0.225),
                    timestep = 0.015, c = 0.3, m = 0.5, β = 0.5)
                q0 = vcat(0.7, fill(0.30, d_dim), fill(0.35, d_dim),
                    0.5, fill(0.70, d_dim), fill(0.36, d_dim))
                q̇0 = vcat(0.0, fill(0.20, d_dim), fill(0.0, d_dim),
                    0.0, fill(-0.15, d_dim), fill(0.0, d_dim))
                ans = VariationalFTTAnsatz(q0, q̇0; nq = 16, inertia = 1e-4)
                _run_vftt_case(p, ans; stem = "sep-$(d_dim)d-vftt-w1",
                    label = "Separable $(d_dim)D φ⁴ · VariationalFTT", tag = :wave1,
                    do_symp = (d_dim ≤ 4),
                    oracle_2d = d_dim == 2 ? (; N = 24, dt = 0.005) : nothing)
            end)
    end

    # ==== TAG: LONGTIME (variational midpoint vs. non-symplectic RK4 control) ====

    add!("longtime-vftt-variational", "Long-Time 2D φ⁴ (60 steps) · VariationalFTT",
        :separable, :vftt,
        :longtime,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
                timespan = (0.0, 0.9), timestep = 0.015, c = 0.5, m = 0.5, β = 1.0)
            q0 = [0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15]
            q̇0 = [0.0, 0.70, 0.15, 0.0, 0.0, 0.0, -0.70, -0.15, 0.0, 0.0]
            ans = VariationalFTTAnsatz(q0, q̇0; nq = 48, inertia = 1e-4)
            _run_vftt_case(p, ans; stem = "longtime-vftt-variational",
                label = "Long-Time 2D φ⁴ (60 steps) · VariationalFTT", tag = :longtime,
                do_symp = false, oracle_2d = (; N = 48, dt = 0.0025),
                notes = "Variational midpoint on 10-DOF VFTT manifold")
        end)

    add!("longtime-vftt-rk4-control", "Long-Time 2D φ⁴ (60 steps) · RK4 Control",
        :separable, :rk4_control,
        :longtime,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
                timespan = (0.0, 0.9), timestep = 0.015, c = 0.5, m = 0.5, β = 1.0)
            q0 = [0.6, 0.25, 0.45, 0.16, 0.16, 0.5, 0.75, 0.55, 0.17, 0.15]
            q̇0 = [0.0, 0.70, 0.15, 0.0, 0.0, 0.0, -0.70, -0.15, 0.0, 0.0]
            ans = VariationalFTTAnsatz(q0, q̇0; nq = 48, inertia = 1e-4)
            L_fn(q, q̇) = first(MultisymplecticIntegrators.vftt_lagrangian(p, ans, q, q̇))
            rk = rk4_manifold_integrate(L_fn, q0, q̇0, (0.0, 0.9), 0.015)
            ed = energy_oscillation_and_drift(rk.t, rk.E)
            e_ser = [abs(rk.E[i] - rk.E[1]) / max(abs(rk.E[1]), eps(Float64))
                     for i in 2:length(rk.E)]
            ref = _vftt_oracle_errors(p, ans, rk.q, rk.t; N = 48, dt = 0.0025)
            _make_record(; stem = "longtime-vftt-rk4-control",
                label = "Long-Time 2D φ⁴ (60 steps) · RK4 Control",
                problem = :separable, method = :rk4_control, tag = :longtime,
                dofs = length(q0), horizon = 0.9, dt = 0.015, status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "oracle_rel_l2",
                max_field_error = maximum(ref.errors), final_field_error = ref.errors[end],
                energy_max_rel = ed.max_rel_err,
                energy_osc = ed.osc_amplitude, energy_drift_slope = ed.drift_slope,
                energy_total_drift = ed.total_drift, t = rk.t[2:end],
                physics = Dict{String, Any}(
                    "oracle_refinement_diff" => ref.refinement_diff),
                energy_series = e_ser,
                notes = "Non-symplectic RK4 on identical 10-DOF VFTT Lagrangian")
        end)

    add!("longtime-vecwave-nested-variational",
        "Long-Time PeriodicVectorWave (200 steps) · NestedSymbolic", :periodic_vector_wave,
        :nested_symbolic, :longtime,
        () -> begin
            p = PeriodicVectorWave.prototype_problem(timespan = (0.0, 40.0),
                timestep = 0.2, xstep = 2π / 32)
            ans = NestedSymbolicAnsatz(_periodic_vw_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4)
            θ0 = [0.6, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
            meth = MethodOfLines(ans, θ0)
            _run_vector_wave_case(p, meth; stem = "longtime-vecwave-nested-variational",
                label = "Long-Time PeriodicVectorWave (200 steps) · NestedSymbolic",
                problem_sym = :periodic_vector_wave, method_sym = :nested_symbolic,
                tag = :longtime, c = p.params.c, m = p.params.m, β = p.params.β,
                periodic = true)
        end)

    add!("longtime-vecwave-rk4-control",
        "Long-Time PeriodicVectorWave (200 steps) · RK4 Control", :periodic_vector_wave,
        :rk4_control, :longtime,
        () -> begin
            p = PeriodicVectorWave.prototype_problem(timespan = (0.0, 40.0),
                timestep = 0.2, xstep = 2π / 32)
            ans = NestedSymbolicAnsatz(_periodic_vw_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4)
            θ0 = [0.6, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0]
            # Exact reduced Lagrangian on the same 8-DOF Periodic NestedSymbolic manifold.
            meth = MethodOfLines(ans, θ0)
            nodes, weights = MultisymplecticIntegrators.nested_quadrature(ans, p)
            θ̇0 = copy(cache(GeometricIntegrator(p, meth)).θ̇0)
            function L_fn(θ, θ̇)
                MultisymplecticIntegrators.averaged_lagrangian(
                    meth, p, nodes, weights, θ0, θ, θ̇, 0.0)
            end
            rk = rk4_manifold_integrate(L_fn, θ0, θ̇0, (0.0, 40.0), 0.2)
            ed = energy_oscillation_and_drift(rk.t, rk.E)
            e_ser = [abs(rk.E[i] - rk.E[1]) / max(abs(rk.E[1]), eps(Float64))
                     for i in 2:length(rk.E)]
            _make_record(; stem = "longtime-vecwave-rk4-control",
                label = "Long-Time PeriodicVectorWave (200 steps) · RK4 Control",
                problem = :periodic_vector_wave, method = :rk4_control, tag = :longtime,
                dofs = length(θ0), horizon = 40.0, dt = 0.2, status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = ed.max_rel_err,
                energy_osc = ed.osc_amplitude, energy_drift_slope = ed.drift_slope,
                energy_total_drift = ed.total_drift, t = rk.t[2:end],
                energy_series = e_ser,
                notes = "Non-symplectic RK4 on identical 8-DOF NestedSymbolic Lagrangian")
        end)

    add!("longtime-wave-bspline", "Long-Time Wave (200 steps) · TensorBSpline", :wave,
        :bspline, :longtime,
        () -> begin
            p = Wave.problem(timespan = (0.0, 20.0), timestep = 0.1, xstep = 0.05)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 12), xspan = (0.0, 1.0),
                x_boundary = Dirichlet(), n = 3)
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "longtime-wave-bspline",
                label = "Long-Time Wave (200 steps) · TensorBSpline",
                method_sym = :bspline, tag = :longtime, boundary = :dirichlet, k_init = 1)
        end)

    # ==== TAG: ANCHOR_SWEEP (modified energy vs. physical PDE energy bias) ====

    for μ_val in (0.0, 1e-8, 1e-6, 1e-4, 1e-2)
        tag_str = μ_val == 0.0 ? "0" : @sprintf("%.0e", μ_val)
        add!("anchor-airy-kinetic-mu$(tag_str)",
            "LinearLayer Airy · NestedSymbolic kinetic μ=$(tag_str)", :linear_layer,
            :nested_symbolic, :anchor_sweep,
            () -> begin
                p = LinearLayer.problem(timespan = (0.0, 2.0), timestep = 0.05,
                    xstep = 0.025)
                pp = p.params
                V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
                dV_fn(_) = pp.a^3
                ans = NestedSymbolicAnsatz(_airy_chain(); x_boundary = Dirichlet(),
                    ncells = 16, nq = 4)
                θ0 = fit_parameters(ans, p, [0.5, 0.5, 0.1, 0.1, 0.1])
                meth = MethodOfLines(ans, θ0; anchor = :kinetic, μ = μ_val)
                rec = _run_linear_layer_case(p, meth;
                    stem = "anchor-airy-kinetic-mu$(tag_str)",
                    label = "LinearLayer Airy · NestedSymbolic kinetic μ=$(tag_str)",
                    method_sym = :nested_symbolic, tag = :anchor_sweep, V_fn, dV_fn,
                    ω_exact = pp.ω)
                rec["physics"]["mu"] = μ_val
                rec
            end;
            expected = μ_val ≤ 1e-6 ? :unconverged : :ok,
            reason = μ_val ≤ 1e-6 ?
                     "the sweep runs μ below the range where the step solve converges: " *
                     "at μ ≤ 1e-6 its line search fails from the first step" : "")

        add!("anchor-vftt-inertia-$(tag_str)",
            "Separable 2D φ⁴ · VariationalFTT ε=$(tag_str)", :separable, :vftt,
            :anchor_sweep, () -> begin
                p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
                    timespan = (0.0, 0.3), timestep = 0.015, c = 0.3, m = 0.5, β = 0.5)
                q0 = [0.7, 0.30, 0.30, 0.35, 0.35, 0.5, 0.70, 0.70, 0.36, 0.36]
                q̇0 = [0.0, 0.20, 0.20, 0.0, 0.0, 0.0, -0.15, -0.15, 0.0, 0.0]
                ans = VariationalFTTAnsatz(q0, q̇0; nq = 16, inertia = μ_val)
                rec = _run_vftt_case(p, ans; stem = "anchor-vftt-inertia-$(tag_str)",
                    label = "Separable 2D φ⁴ · VariationalFTT ε=$(tag_str)",
                    tag = :anchor_sweep, do_symp = false)
                rec["physics"]["mu"] = μ_val
                rec
            end)
    end

    # ==== TAG: REVERSIBILITY (RunningError default stop vs. tight 1e-14 stop) ====

    add!("rev-bspline-default-vs-tight", "Reversibility · TensorBSpline (Wave)", :wave,
        :bspline, :reversibility,
        () -> begin
            p = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.05)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 10), xspan = (0.0, 1.0),
                x_boundary = Dirichlet(), n = 3)
            m = SpaceTimeGalerkin(a, CoefficientRestriction())
            s_def, q0, p0 = slab_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = slab_step_map(p, m;
                solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 20)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 20)
            _make_record(; stem = "rev-bspline-default-vs-tight",
                label = "Reversibility · TensorBSpline (Wave)", problem = :wave,
                method = :bspline, tag = :reversibility,
                dofs = total_free_coefficients(m, p), horizon = 1.0, dt = 0.05,
                status = :ok, converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    add!("rev-nested-default-vs-tight", "Reversibility · MethodOfLines (SineGordon Kink)",
        :sine_gordon, :nested_symbolic,
        :reversibility,
        () -> begin
            p = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.1,
                xspan = (-16.0, 16.0), xstep = 0.25)
            γ = SineGordon.lorentz_factor(p.params)
            ans = NestedSymbolicAnsatz(_kink_chain(); x_boundary = Free(), ncells = 64,
                nq = 6, quadrature_span = (-16.0, 16.0))
            m = MethodOfLines(ans, [γ, 0.0])
            s_def, q0, p0 = mol_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = mol_step_map(p, m;
                solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 20)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 20)
            _make_record(; stem = "rev-nested-default-vs-tight",
                label = "Reversibility · MethodOfLines (SineGordon Kink)",
                problem = :sine_gordon, method = :nested_symbolic, tag = :reversibility,
                dofs = 2, horizon = 2.0, dt = 0.1, status = :ok, converged_all = true,
                max_iters = 0, max_res = 0.0, max_res_over_bound = NaN,
                error_kind = "none", max_field_error = NaN, final_field_error = NaN,
                energy_max_rel = NaN, energy_osc = NaN, energy_drift_slope = NaN,
                energy_total_drift = NaN, reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    add!("rev-vftt-default-vs-tight", "Reversibility · VariationalFTT (2D φ⁴)", :separable,
        :vftt, :reversibility,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 1.0), (0.0, 1.0)),
                timespan = (0.0, 0.3), timestep = 0.015, c = 0.3, m = 0.5, β = 0.5)
            q0 = [0.7, 0.30, 0.30, 0.35, 0.35, 0.5, 0.70, 0.70, 0.36, 0.36]
            q̇0 = [0.0, 0.20, 0.20, 0.0, 0.0, 0.0, -0.15, -0.15, 0.0, 0.0]
            ans = VariationalFTTAnsatz(q0, q̇0; nq = 16, inertia = 1e-4)
            s_def, vq0, vp0 = vftt_step_map(p, ans)
            opts_t = GeometricSolvers.Options(Float64; f_abstol = 1e-14, f_reltol = 0.0,
                x_abstol = 1e-15, x_reltol = 1e-15, max_iterations = 60,
                norm = GeometricSolvers.MaxNorm())
            s_tight, _, _ = vftt_step_map(p, ans; options = opts_t)
            rev_def = time_reversibility_defect(s_def, vq0, vp0; nsteps = 10)
            rev_tight = time_reversibility_defect(s_tight, vq0, vp0; nsteps = 10)
            _make_record(; stem = "rev-vftt-default-vs-tight",
                label = "Reversibility · VariationalFTT (2D φ⁴)", problem = :separable,
                method = :vftt, tag = :reversibility, dofs = length(q0),
                horizon = 10 * timestep(p), dt = timestep(p), status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    # ==== SpatialELMAnsatz (:smoke, :reversibility, and TAG: WAVE2_ELM) ====

    add!("wave-dir-elm-smoke", "Wave Dir · SpatialELM (:silu, gauss2)", :wave,
        :spatial_elm, :smoke,
        () -> begin
            p = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.05)
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 20, features = :silu,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "wave-dir-elm-smoke",
                label = "Wave Dir · SpatialELM (:silu, gauss2)",
                method_sym = :spatial_elm, tag = :smoke, boundary = :dirichlet, k_init = 1,
                do_symp = true)
        end)

    add!("transport-inflow-elm-smoke",
        "LinearTransport Inflow · SpatialELM (InflowOutflow)", :linear_transport,
        :spatial_elm, :smoke,
        () -> begin
            p = LinearTransport.problem(timespan = (0.0, 1.5), timestep = 0.05,
                xstep = 0.01)
            a = SpatialELMAnsatz(xspan = p.xspan, nfeatures = 20, features = :silu,
                x_boundary = InflowOutflow(), time_scheme = :midpoint, ncells = 32, n = 4)
            u_ex(t, x) = LinearTransport.solution_u(t, x, p.params)[1]
            _run_transport_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "transport-inflow-elm-smoke",
                label = "LinearTransport Inflow · SpatialELM (InflowOutflow)",
                method_sym = :spatial_elm, tag = :smoke, periodic = false, u_exact = u_ex)
        end)

    add!("rev-elm-default-vs-tight", "Reversibility · SpatialELM (Wave)", :wave,
        :spatial_elm, :reversibility,
        () -> begin
            p = Wave.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.05)
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 16, features = :silu,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            m = SpaceTimeGalerkin(a, CoefficientRestriction())
            # The tight stop is `1e-13`, not the siblings' `1e-14`: this slab's residual
            # stalls at `1.1e-14`, and `f_abstol = 1e-14` throws `STALLED`. At `1e-13` the
            # defect equals the default stop's bit for bit (`2.8e-14`, Julia 1.13.5).
            s_def, q0, p0 = slab_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = slab_step_map(p, m;
                solver_keywords = (f_abstol = 1e-13, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 20)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 20)
            _make_record(; stem = "rev-elm-default-vs-tight",
                label = "Reversibility · SpatialELM (Wave)", problem = :wave,
                method = :spatial_elm, tag = :reversibility,
                dofs = total_free_coefficients(m, p), horizon = 1.0, dt = 0.05,
                status = :ok, converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e13" => rev_tight))
        end)

    add!("wave-inhom-elm-w2", "Wave Inhom Dir · SpatialELM (Dirichlet lift)", :wave,
        :spatial_elm, :wave2_elm,
        () -> begin
            p = _inhom_dirichlet_wave_problem(timespan = (0.0, 4.0), timestep = 0.05,
                xstep = 0.025)
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 20, features = :silu,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            _run_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "wave-inhom-elm-w2",
                label = "Wave Inhom Dir · SpatialELM (Dirichlet lift)",
                method_sym = :spatial_elm, tag = :wave2_elm, boundary = :dirichlet,
                k_init = 1)
        end)

    add!("vecwave-per-elm-w2", "PeriodicVectorWave · SpatialELM (:fourier)",
        :periodic_vector_wave, :spatial_elm, :wave2_elm,
        () -> begin
            p = PeriodicVectorWave.problem(timespan = (0.0, 2.0), timestep = 0.05,
                xstep = 2π / 32)
            a = SpatialELMAnsatz(xspan = (0.0, 2π), nfeatures = 15, features = :fourier,
                x_boundary = Periodic(), time_scheme = :gauss2, ncells = 32, n = 4)
            _run_vector_wave_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "vecwave-per-elm-w2",
                label = "PeriodicVectorWave · SpatialELM (:fourier)",
                problem_sym = :periodic_vector_wave, method_sym = :spatial_elm,
                tag = :wave2_elm, c = p.params.c, m = p.params.m, β = p.params.β,
                periodic = true, rotating_a = p.params.a, rotating_k = p.params.k,
                do_symp = true)
        end)

    add!("vecwave-nl-dir-elm-w2", "VectorWave NL Dir (β=1) · SpatialELM (:silu)",
        :vector_wave, :spatial_elm, :wave2_elm,
        () -> begin
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 20, features = :silu,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            _vecwave_nl_dir_case(a; stem = "vecwave-nl-dir-elm-w2",
                label = "VectorWave NL Dir (β=1) · SpatialELM (:silu)",
                method_sym = :spatial_elm, tag = :wave2_elm)
        end)

    add!("vecwave-beta5-elm-w2", "PeriodicVectorWave (β=5) · SpatialELM (:fourier)",
        :periodic_vector_wave, :spatial_elm, :wave2_elm,
        () -> begin
            a = SpatialELMAnsatz(xspan = (0.0, 2π), nfeatures = 21, features = :fourier,
                x_boundary = Periodic(), time_scheme = :gauss2, ncells = 32, n = 4)
            _vecwave_beta5_case(a; stem = "vecwave-beta5-elm-w2",
                label = "PeriodicVectorWave (β=5) · SpatialELM (:fourier)",
                method_sym = :spatial_elm, tag = :wave2_elm)
        end)

    add!("sg-kink-elm-w2", "SineGordon Kink · SpatialELM (:silu, Dirichlet lift)",
        :sine_gordon, :spatial_elm, :wave2_elm,
        () -> begin
            p = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.025)
            γ = SineGordon.lorentz_factor(p.params)
            a = SpatialELMAnsatz(xspan = p.xspan, nfeatures = 24, features = :silu,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-kink-elm-w2",
                label = "SineGordon Kink · SpatialELM (:silu, Dirichlet lift)",
                method_sym = :spatial_elm, tag = :wave2_elm, periodic = false,
                v0 = p.params.velocity, γ)
        end)

    add!("sg-hirota-elm-w2", "SineGordon Hirota Collision · SpatialELM (:periodic_rbf)",
        :sine_gordon, :spatial_elm, :wave2_elm,
        () -> begin
            p = _hirota_collision_problem(timespan = (-2.0, 2.0), timestep = 0.05,
                xspan = (-10.0, 10.0), xstep = 0.25)
            a = SpatialELMAnsatz(xspan = (-10.0, 10.0), nfeatures = 48,
                features = :periodic_rbf, x_boundary = Periodic(), time_scheme = :gauss2,
                ncells = 48, n = 4)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-hirota-elm-w2",
                label = "SineGordon Hirota Collision · SpatialELM (:periodic_rbf)",
                method_sym = :spatial_elm, tag = :wave2_elm, periodic = true)
        end)

    add!("sg-breather-elm-w2", "SineGordon Breather · SpatialELM (:periodic_rbf)",
        :sine_gordon, :spatial_elm, :wave2_elm,
        () -> begin
            ω_b = 0.6
            t0_b = π / (2 * ω_b)
            period = 2π / ω_b
            p = _sg_breather_problem(; ω = ω_b, timespan = (t0_b, t0_b + period),
                timestep = period / 80, xspan = (-10.0, 10.0), xstep = 0.25)
            a = SpatialELMAnsatz(xspan = (-10.0, 10.0), nfeatures = 48,
                features = :periodic_rbf, x_boundary = Periodic(), time_scheme = :gauss2,
                ncells = 48, n = 4)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-breather-elm-w2",
                label = "SineGordon Breather · SpatialELM (:periodic_rbf)",
                method_sym = :spatial_elm, tag = :wave2_elm, periodic = true,
                breather_period = period)
        end)

    add!("transport-per-gauss-elm-w2",
        "LinearTransport Per Gauss · SpatialELM (:periodic_rbf)", :linear_transport,
        :spatial_elm, :wave2_elm,
        () -> begin
            p = _periodic_transport_problem(timespan = (0.0, 0.5), timestep = 0.025,
                xstep = 1.0 / 64)
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 48,
                features = :periodic_rbf, x_boundary = Periodic(), time_scheme = :gauss2,
                ncells = 48, n = 4)
            _run_transport_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "transport-per-gauss-elm-w2",
                label = "LinearTransport Per Gauss · SpatialELM (:periodic_rbf)",
                method_sym = :spatial_elm, tag = :wave2_elm, periodic = true)
        end)

    add!("layer-airy-elm-w2", "LinearLayer Airy · SpatialELM (:chebykan)", :linear_layer,
        :spatial_elm, :wave2_elm,
        () -> begin
            p = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.025, xstep = 0.025)
            pp = p.params
            V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
            dV_fn(_) = pp.a^3
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 16, features = :chebykan,
                x_boundary = Dirichlet(), time_scheme = :gauss2, ncells = 32, n = 4)
            _run_linear_layer_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "layer-airy-elm-w2",
                label = "LinearLayer Airy · SpatialELM (:chebykan)",
                method_sym = :spatial_elm, tag = :wave2_elm, V_fn, dV_fn,
                ω_exact = pp.ω, do_symp = true)
        end)

    add!("layer-per-elm-w2", "LinearLayer Per · SpatialELM (:fourier)", :linear_layer,
        :spatial_elm, :wave2_elm,
        () -> begin
            p = _periodic_linear_layer_problem(timespan = (0.0, 2.0), timestep = 0.05,
                xstep = 1.0 / 32)
            V_fn(x) = p.params.m0^2 + p.params.m1^2 * cos(2π * x)
            dV_fn(x) = -2π * p.params.m1^2 * sin(2π * x)
            function oracle(N, dt)
                x_or, _, _ = periodic_fourier_grid(N, (0.0, 1.0))
                ics = p.ics_function(x_or, p.params)
                V_vec = [V_fn(xi) for xi in x_or]
                accel!(out, U, D2, _) = begin
                    mul!(out, D2, U)
                    @. out = out - V_vec * U
                    return nothing
                end
                return yoshida4_periodic_1d(ics.u, ics.v, (0.0, 1.0), (0.0, 2.0), dt,
                    accel!)
            end
            or = oracle(32, 0.005)
            a = SpatialELMAnsatz(xspan = (0.0, 1.0), nfeatures = 19, features = :fourier,
                x_boundary = Periodic(), time_scheme = :gauss2, ncells = 32, n = 4)
            rec = _run_linear_layer_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "layer-per-elm-w2",
                label = "LinearLayer Per · SpatialELM (:fourier)",
                method_sym = :spatial_elm, tag = :wave2_elm, V_fn, dV_fn, periodic = true,
                oracle = or, do_symp = true)
            rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
                oracle(64, 0.0025))
            rec
        end)

    # ==== TAG: WAVE2_WARPED (WarpedSplineAnsatz + TangentAdjoint) ====

    add!("transport-per-gauss-warped-w2",
        "LinearTransport Per Gauss · WarpedSpline (TangentAdjoint)", :linear_transport,
        :warped_spline, :wave2_warped,
        () -> begin
            p = _periodic_transport_problem(timespan = (0.0, 0.5), timestep = 0.025,
                xstep = 1.0 / 64)
            xm = _graded_periodic_mesh(16, (0.0, 1.0), 0.5; beta = 0.65)
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = xm,
                warp = Periodic(), nwarp = 0, eps_alpha = 1e-2)
            _run_transport_case(p, SpaceTimeGalerkin(a, TangentAdjoint());
                stem = "transport-per-gauss-warped-w2",
                label = "LinearTransport Per Gauss · WarpedSpline (TangentAdjoint)",
                method_sym = :warped_spline, tag = :wave2_warped, periodic = true)
        end)

    add!("transport-twopeak-warped-ta-w2",
        "LinearTransport Two-Peak · WarpedSpline (TangentAdjoint)", :linear_transport,
        :warped_spline, :wave2_warped,
        () -> begin
            p = _warped_twopeak_transport_problem(timespan = (0.0, 2.0), timestep = 0.1)
            xm = _graded_periodic_mesh(18, (0.0, 2π), π; beta = 0.72)
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = xm,
                warp = Periodic(), nwarp = 0, eps_alpha = 1e-2)
            _run_transport_case(p, SpaceTimeGalerkin(a, TangentAdjoint());
                stem = "transport-twopeak-warped-ta-w2",
                label = "LinearTransport Two-Peak · WarpedSpline (TangentAdjoint)",
                method_sym = :warped_spline, tag = :wave2_warped, periodic = true)
        end)

    add!("transport-twopeak-warped-cr-w2",
        "LinearTransport Two-Peak · WarpedSpline (CoeffRestriction control)",
        :linear_transport, :warped_spline, :wave2_warped,
        () -> begin
            p = _warped_twopeak_transport_problem(timespan = (0.0, 2.0), timestep = 0.1)
            xm = _graded_periodic_mesh(18, (0.0, 2π), π; beta = 0.72)
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = xm,
                warp = Periodic(), nwarp = 0, eps_alpha = 1e-2)
            _run_transport_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "transport-twopeak-warped-cr-w2",
                label = "LinearTransport Two-Peak · WarpedSpline (CoeffRestriction control)",
                method_sym = :warped_spline, tag = :wave2_warped, periodic = true)
        end)

    add!("sg-pulse-warped-w2", "SineGordon Per Pulse · WarpedSpline (Periodic nwarp=1)",
        :sine_gordon, :warped_spline, :wave2_warped,
        () -> begin
            p = _warped_sg_pulse_problem(timespan = (0.0, 0.8), timestep = 0.04,
                xstep = 2π / 64)
            function oracle(N, dt)
                x_or, _, _ = periodic_fourier_grid(N, (0.0, 2π))
                ics = p.ics_function(x_or, p.params)
                accel!(out, U, D2, _) = begin
                    mul!(out, D2, U)
                    @. out = out - sin(U)
                    return nothing
                end
                return yoshida4_periodic_1d(
                    ics.u, ics.v, (0.0, 2π), (0.0, 0.8), dt, accel!)
            end
            or = oracle(64, 0.004)
            xm = _graded_periodic_mesh(10, (0.0, 2π), π; beta = 0.5)
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = xm,
                warp = Periodic(), nwarp = 1, eps_alpha = 1e-2)
            rec = _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-pulse-warped-w2",
                label = "SineGordon Per Pulse · WarpedSpline (Periodic nwarp=1)",
                method_sym = :warped_spline, tag = :wave2_warped, periodic = true,
                oracle = or, do_symp = true)
            rec["physics"]["oracle_refinement_diff"] = _oracle_refinement_diff_1d(or,
                oracle(128, 0.002))
            rec
        end)

    add!("sg-hirota-warped-w2", "SineGordon Hirota · WarpedSpline (Periodic nwarp=2)",
        :sine_gordon, :warped_spline, :wave2_warped,
        () -> begin
            p = _hirota_collision_problem(timespan = (-2.0, 2.0), timestep = 0.05,
                xspan = (-10.0, 10.0), xstep = 0.25)
            a = WarpedSplineAnsatz(
                degree = (1, 3), ncells = (1, 24), xspan = (-10.0, 10.0),
                warp = Periodic(), nwarp = 2, eps_alpha = 1e-2)
            _run_sine_gordon_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "sg-hirota-warped-w2",
                label = "SineGordon Hirota · WarpedSpline (Periodic nwarp=2)",
                method_sym = :warped_spline, tag = :wave2_warped, periodic = true)
        end)

    add!("layer-airy-warped-w2", "LinearLayer Airy · WarpedSpline (Dirichlet nwarp=2)",
        :linear_layer, :warped_spline, :wave2_warped,
        () -> begin
            p = LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.025, xstep = 0.025)
            pp = p.params
            V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
            dV_fn(_) = pp.a^3
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 6), xspan = (0.0, 1.0),
                warp = Dirichlet(), nwarp = 2, eps_alpha = 1e-2)
            _run_linear_layer_case(p, SpaceTimeGalerkin(a, CoefficientRestriction());
                stem = "layer-airy-warped-w2",
                label = "LinearLayer Airy · WarpedSpline (Dirichlet nwarp=2)",
                method_sym = :warped_spline, tag = :wave2_warped, V_fn, dV_fn,
                ω_exact = pp.ω, do_symp = true)
        end)

    add!("vecwave-nl-dir-warped-w2",
        "VectorWave NL Dir (β=1) · WarpedSpline (Dirichlet nwarp=2)", :vector_wave,
        :warped_spline, :wave2_warped,
        () -> begin
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 14), xspan = (0.0, 1.0),
                warp = Dirichlet(), nwarp = 2, eps_alpha = 1e-2)
            _vecwave_nl_dir_case(a; stem = "vecwave-nl-dir-warped-w2",
                label = "VectorWave NL Dir (β=1) · WarpedSpline (Dirichlet nwarp=2)",
                method_sym = :warped_spline, tag = :wave2_warped)
        end)

    add!("rev-warped-default-vs-tight", "Reversibility · WarpedSpline (LinearLayer)",
        :linear_layer, :warped_spline, :wave2_warped,
        () -> begin
            p = LinearLayer.problem(timespan = (0.0, 0.5), timestep = 0.025, xstep = 0.025)
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 6), xspan = (0.0, 1.0),
                warp = Dirichlet(), nwarp = 2, eps_alpha = 1e-2)
            m = SpaceTimeGalerkin(a, CoefficientRestriction())
            s_def, q0, p0 = slab_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = slab_step_map(p, m;
                solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 10)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 10)
            _make_record(; stem = "rev-warped-default-vs-tight",
                label = "Reversibility · WarpedSpline (LinearLayer)",
                problem = :linear_layer, method = :warped_spline, tag = :wave2_warped,
                dofs = total_free_coefficients(m, p), horizon = 10 * timestep(p),
                dt = timestep(p), status = :ok, converged_all = true, max_iters = 0,
                max_res = 0.0, max_res_over_bound = NaN, error_kind = "none",
                max_field_error = NaN, final_field_error = NaN, energy_max_rel = NaN,
                energy_osc = NaN, energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    # ==== TAG: WAVE2_ATOMS (MovingAtomAnsatz on MethodOfLines) ====

    add!("wave-per-pulse-atoms-w2", "Wave Per 2-Packet · MovingAtom (:gaussian, K=2)",
        :wave, :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_wave_pulse_problem(timespan = (0.0, 0.24), timestep = 0.02)
            ans = MovingAtomAnsatz(:gaussian; atoms = 2, nq = 96)
            θ0 = [0.5, 0.5, 0.35, 0.65, 0.14, 0.14]
            _run_wave_case(p, MethodOfLines(ans, θ0);
                stem = "wave-per-pulse-atoms-w2",
                label = "Wave Per 2-Packet · MovingAtom (:gaussian, K=2)",
                method_sym = :moving_atoms, tag = :wave2_atoms, boundary = :periodic,
                do_symp = true)
        end)

    add!("wave-per-pulse-overlap-atoms-w2",
        "Wave Per 2-Packet Overlap Singularity · MovingAtom (:gaussian, K=2)",
        :wave, :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_wave_pulse_problem(timespan = (0.0, 1.0), timestep = 0.02)
            ans = MovingAtomAnsatz(:gaussian; atoms = 2, nq = 96)
            θ0 = [0.5, 0.5, 0.35, 0.65, 0.14, 0.14]
            _run_wave_case(p, MethodOfLines(ans, θ0);
                stem = "wave-per-pulse-overlap-atoms-w2",
                label = "Wave Per 2-Packet Overlap Singularity · MovingAtom (:gaussian, K=2)",
                method_sym = :moving_atoms, tag = :wave2_atoms, boundary = :periodic,
                do_symp = false)
        end;
        expected = :unconverged,
        reason = "two identical Gaussian atoms coincide at t = 0.35 (x_1 = x_2, w_1 = w_2), " *
                 "producing an exact atom-overlap gauge singularity detected by atom_mass")

    add!("sg-breather-atoms-w2", "SineGordon Breather (h=0.05) · MovingAtom (:breather)",
        :sine_gordon, :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_breather_problem(timespan = (0.0, 4.0), timestep = 0.05)
            ans = MovingAtomAnsatz(:breather; nq = 160)
            θ0 = [(0.8 / 0.6) * sin(0.6 * 0.5), 0.8]
            _run_sine_gordon_case(p, MethodOfLines(ans, θ0);
                stem = "sg-breather-atoms-w2",
                label = "SineGordon Breather (h=0.05) · MovingAtom (:breather)",
                method_sym = :moving_atoms, tag = :wave2_atoms, periodic = false,
                do_symp = true)
        end)

    add!("sg-breather-atoms-fine-w2",
        "SineGordon Breather (h=0.025) · MovingAtom (:breather)", :sine_gordon,
        :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_breather_problem(timespan = (0.0, 4.0), timestep = 0.025)
            ans = MovingAtomAnsatz(:breather; nq = 160)
            θ0 = [(0.8 / 0.6) * sin(0.6 * 0.5), 0.8]
            _run_sine_gordon_case(p, MethodOfLines(ans, θ0);
                stem = "sg-breather-atoms-fine-w2",
                label = "SineGordon Breather (h=0.025) · MovingAtom (:breather)",
                method_sym = :moving_atoms, tag = :wave2_atoms, periodic = false,
                do_symp = false)
        end)

    add!("sg-breather-atoms-crossing-anchored-w2",
        "SineGordon Breather Zero-Crossing · MovingAtom (anchored μ=1e-2)",
        :sine_gordon, :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_breather_problem(timespan = (0.0, 6.0), timestep = 0.05)
            ans = MovingAtomAnsatz(:breather; nq = 160)
            θ0 = [(0.8 / 0.6) * sin(0.6 * 0.5), 0.8]
            rec = _run_sine_gordon_case(p,
                MethodOfLines(ans, θ0; anchor = :kinetic, μ = 1e-2);
                stem = "sg-breather-atoms-crossing-anchored-w2",
                label = "SineGordon Breather Zero-Crossing · MovingAtom (anchored μ=1e-2)",
                method_sym = :moving_atoms, tag = :wave2_atoms, periodic = false,
                do_symp = false)
            rec["physics"]["mu"] = 1e-2
            rec
        end)

    add!("sg-breather-atoms-crossing-unanchored-w2",
        "SineGordon Breather Zero-Crossing · MovingAtom (unanchored μ=0)",
        :sine_gordon, :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_breather_problem(timespan = (0.0, 6.0), timestep = 0.05)
            ans = MovingAtomAnsatz(:breather; nq = 160)
            θ0 = [(0.8 / 0.6) * sin(0.6 * 0.5), 0.8]
            rec = _run_sine_gordon_case(p, MethodOfLines(ans, θ0);
                stem = "sg-breather-atoms-crossing-unanchored-w2",
                label = "SineGordon Breather Zero-Crossing · MovingAtom (unanchored μ=0)",
                method_sym = :moving_atoms, tag = :wave2_atoms, periodic = false,
                do_symp = false)
            rec["physics"]["mu"] = 0.0
            rec
        end)

    add!("phi4-1d-atoms-w2", "Separable 1D φ⁴ · MovingAtom (:gaussian, K=2)", :separable,
        :moving_atoms, :wave2_atoms,
        () -> begin
            p = _phi4_1d_periodic_problem(timespan = (0.0, 0.8), timestep = 0.04,
                xstep = 2π / 96)
            c, m, β = p.params.c, p.params.m, p.params.β
            function oracle(N, dt)
                x_or, _, _ = periodic_fourier_grid(N, (0.0, 2π))
                ics = p.ics_function(x_or, p.params)
                accel!(out, U, D2, _) = begin
                    mul!(out, D2, U)
                    @. out = c^2 * out - m^2 * U - β * U^3
                    return nothing
                end
                return yoshida4_periodic_1d(
                    ics.u, ics.v, (0.0, 2π), (0.0, 0.8), dt, accel!)
            end
            or = oracle(96, 0.004)
            ans = MovingAtomAnsatz(:gaussian; atoms = 2, nq = 96)
            θ0 = [0.6, 0.5, 2.0, 4.3, 0.18, 0.20]
            rec = _run_phi4_1d_mol_case(p, MethodOfLines(ans, θ0);
                stem = "phi4-1d-atoms-w2",
                label = "Separable 1D φ⁴ · MovingAtom (:gaussian, K=2)",
                method_sym = :moving_atoms, tag = :wave2_atoms, oracle = or, do_symp = true)
            or_fine = oracle(192, 0.002)
            u_f = or_fine.u[end][1:2:end, :]
            rec["physics"]["oracle_refinement_diff"] = norm(or.u[end] .- u_f) /
                                                       max(norm(u_f), eps(Float64))
            rec
        end)

    add!("rev-atoms-default-vs-tight", "Reversibility · MovingAtom (Wave 2-Packet)", :wave,
        :moving_atoms, :wave2_atoms,
        () -> begin
            p = _atoms_wave_pulse_problem(timespan = (0.0, 0.4), timestep = 0.02)
            ans = MovingAtomAnsatz(:gaussian; atoms = 2, nq = 96)
            m = MethodOfLines(ans, [0.5, 0.5, 0.35, 0.65, 0.14, 0.14])
            s_def, q0, p0 = mol_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = mol_step_map(p, m;
                solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 10)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 10)
            _make_record(; stem = "rev-atoms-default-vs-tight",
                label = "Reversibility · MovingAtom (Wave 2-Packet)", problem = :wave,
                method = :moving_atoms, tag = :wave2_atoms, dofs = 6,
                horizon = 10 * timestep(p), dt = timestep(p), status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    # ==== TAG: WAVE2_ZOOM (ZoomComposedAnsatz on Dirichlet / Trapped φ⁴) ====

    add!("sep-1d-zoom-w2", "Separable 1D Dir φ⁴ · ZoomComposed (M=10, 12 DOFs)",
        :separable, :zoom_composed, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
                timespan = (0.0, 1.4), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet())
            or = _zoom_oracle_1d(95, 0.008)
            c0 = _zoom_centre_start(π - 0.7, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(1, 10, 96; α₀ = (c0, 1.8), α̇₀ = (1.0, 0.0))
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 96, width = 0.9, zoom_max = 0.82,
                inertia = 2e-3)
            rec = _run_zoom_case(p, ans; stem = "sep-1d-zoom-w2",
                label = "Separable 1D Dir φ⁴ · ZoomComposed (M=10, 12 DOFs)",
                tag = :wave2_zoom, oracle = or, do_symp = true, do_rev = true)
            rec["physics"]["oracle_refinement_diff"] = _zoom_oracle_refinement_diff_1d(or,
                95, 0.008)
            rec
        end)

    add!("sep-1d-zoom-fine-w2", "Separable 1D Dir φ⁴ (h=0.02) · ZoomComposed (M=10)",
        :separable, :zoom_composed, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
                timespan = (0.0, 1.4), timestep = 0.02, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet())
            or = _zoom_oracle_1d(95, 0.005)
            c0 = _zoom_centre_start(π - 0.7, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(1, 10, 96; α₀ = (c0, 1.8), α̇₀ = (1.0, 0.0))
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 96, width = 0.9, zoom_max = 0.82,
                inertia = 2e-3)
            rec = _run_zoom_case(p, ans; stem = "sep-1d-zoom-fine-w2",
                label = "Separable 1D Dir φ⁴ (h=0.02) · ZoomComposed (M=10)",
                tag = :wave2_zoom, oracle = or, do_symp = false, do_rev = false)
            rec["physics"]["oracle_refinement_diff"] = _zoom_oracle_refinement_diff_1d(or,
                95, 0.005)
            rec
        end)

    add!("sep-1d-static-sine-m12-w2",
        "Separable 1D Dir φ⁴ · Static Sine Control (M=12, 12 DOFs)", :separable,
        :zoom_static_control, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
                timespan = (0.0, 1.4), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet())
            or = _zoom_oracle_1d(95, 0.008)
            c0 = _zoom_centre_start(π - 0.7, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(1, 12, 96; α₀ = (c0, 1.8), α̇₀ = (0.0, 0.0),
                zoom_max = 0.0)
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 96, width = 0.9, zoom_max = 0.0,
                inertia = 2e-3)
            rec = _run_zoom_case(p, ans; stem = "sep-1d-static-sine-m12-w2",
                label = "Separable 1D Dir φ⁴ · Static Sine Control (M=12, 12 DOFs)",
                method_sym = :zoom_static_control, tag = :wave2_zoom, oracle = or,
                do_symp = true, do_rev = false)
            rec["physics"]["oracle_refinement_diff"] = _zoom_oracle_refinement_diff_1d(or,
                95, 0.008)
            rec
        end)

    add!("sep-2d-zoom-w2", "Separable 2D Trapped φ⁴ · ZoomComposed (M=7, 53 DOFs)",
        :separable, :zoom_composed, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π), (0.0, 2π)),
                timespan = (0.0, 1.0), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet(), trap = (0.0, 4.0))
            or = _zoom_oracle_2d(31, 0.01)
            c0 = _zoom_centre_start(π - 0.5, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(2, 7, 28; α₀ = (c0, 1.8, π, 1.2),
                α̇₀ = (1.0, 0.0, 0.0, 0.0))
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 28, width = 0.9, zoom_max = 0.82,
                inertia = 2e-3)
            rec = _run_zoom_case(p, ans; stem = "sep-2d-zoom-w2",
                label = "Separable 2D Trapped φ⁴ · ZoomComposed (M=7, 53 DOFs)",
                tag = :wave2_zoom, oracle = or, do_symp = false, do_rev = true)
            rec["physics"]["oracle_refinement_diff"] = _zoom_oracle_refinement_diff_2d(or,
                31, 0.01)
            rec
        end)

    add!("sep-2d-static-sine-m8-w2",
        "Separable 2D Trapped φ⁴ · Static Sine Control (M=8, 64 DOFs)", :separable,
        :zoom_static_control, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π), (0.0, 2π)),
                timespan = (0.0, 1.0), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet(), trap = (0.0, 4.0))
            or = _zoom_oracle_2d(31, 0.01)
            c0 = _zoom_centre_start(π - 0.5, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(2, 8, 28; α₀ = (c0, 1.8, π, 1.2),
                α̇₀ = (0.0, 0.0, 0.0, 0.0), zoom_max = 0.0)
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 28, width = 0.9, zoom_max = 0.0,
                inertia = 2e-3)
            rec = _run_zoom_case(p, ans; stem = "sep-2d-static-sine-m8-w2",
                label = "Separable 2D Trapped φ⁴ · Static Sine Control (M=8, 64 DOFs)",
                method_sym = :zoom_static_control, tag = :wave2_zoom, oracle = or,
                do_symp = false, do_rev = false)
            rec["physics"]["oracle_refinement_diff"] = _zoom_oracle_refinement_diff_2d(or,
                31, 0.01)
            rec
        end)

    add!("rev-zoom-default-vs-tight", "Reversibility · ZoomComposed (1D Dir φ⁴)",
        :separable, :zoom_composed, :wave2_zoom,
        () -> begin
            p = SeparableLagrangianPDEProblem(; xspan = ((0.0, 2π),),
                timespan = (0.0, 0.4), timestep = 0.04, c = 1.0, m = sqrt(0.15), β = 0.75,
                x_boundary = Dirichlet())
            c0 = _zoom_centre_start(π - 0.7, (0.0, 2π), 1.8, 0.9)
            q0, q̇0 = _zoom_start_state(1, 10, 96; α₀ = (c0, 1.8), α̇₀ = (1.0, 0.0))
            ans = ZoomComposedAnsatz(q0, q̇0; nq = 96, width = 0.9, zoom_max = 0.82,
                inertia = 2e-3)
            s_def, zq0, zp0 = zoom_step_map(p, ans)
            opts_t = GeometricSolvers.Options(Float64; f_abstol = 1e-14, f_reltol = 0.0,
                x_abstol = 1e-15, x_reltol = 1e-15, max_iterations = 60,
                norm = GeometricSolvers.MaxNorm())
            s_tight, _, _ = zoom_step_map(p, ans; options = opts_t)
            rev_def = time_reversibility_defect(s_def, zq0, zp0; nsteps = 10)
            rev_tight = time_reversibility_defect(s_tight, zq0, zp0; nsteps = 10)
            _make_record(; stem = "rev-zoom-default-vs-tight",
                label = "Reversibility · ZoomComposed (1D Dir φ⁴)", problem = :separable,
                method = :zoom_composed, tag = :wave2_zoom, dofs = length(q0),
                horizon = 10 * timestep(p), dt = timestep(p), status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    # ==== TAG: WAVE2_SYMBOLIC (NestedSymbolicAnsatz derivatives = :symbolic parity) ====

    add!("sg-kink-nested-sym-w2",
        "SineGordon Kink · NestedSymbolic (:symbolic kernels)", :sine_gordon,
        :nested_symbolic_sym, :wave2_symbolic,
        () -> begin
            p = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05,
                xspan = (-16.0, 16.0), xstep = 0.25)
            γ = SineGordon.lorentz_factor(p.params)
            ans_sym = NestedSymbolicAnsatz(_kink_chain(); x_boundary = Free(), ncells = 64,
                nq = 6, quadrature_span = (-16.0, 16.0), derivatives = :symbolic)
            ans_fd = NestedSymbolicAnsatz(_kink_chain(); x_boundary = Free(), ncells = 64,
                nq = 6, quadrature_span = (-16.0, 16.0), derivatives = :forwarddiff)
            m_sym = MethodOfLines(ans_sym, [γ, 0.0])
            m_fd = MethodOfLines(ans_fd, [γ, 0.0])
            rec = _run_sine_gordon_case(p, m_sym;
                stem = "sg-kink-nested-sym-w2",
                label = "SineGordon Kink · NestedSymbolic (:symbolic kernels)",
                method_sym = :nested_symbolic_sym, tag = :wave2_symbolic, periodic = false,
                v0 = p.params.velocity, γ, do_symp = true)
            r_sym = integrate(p, m_sym)
            r_fd = integrate(p, m_fd)
            rec["physics"]["parity_max_diff_vs_fd"] = maximum(
                maximum(abs, r_sym.solution.u[k] .- r_fd.solution.u[k])
            for k in eachindex(r_sym.solution.u))
            rec
        end)

    add!("vecwave-per-nested-sym-w2",
        "PeriodicVectorWave · NestedSymbolic (:symbolic kernels)", :periodic_vector_wave,
        :nested_symbolic_sym, :wave2_symbolic,
        () -> begin
            p = PeriodicVectorWave.problem(timespan = (0.0, 2.0), timestep = 0.05,
                xstep = 2π / 32)
            a_amp = p.params.a
            ans_sym = NestedSymbolicAnsatz(_periodic_vw_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4, derivatives = :symbolic)
            ans_fd = NestedSymbolicAnsatz(_periodic_vw_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4, derivatives = :forwarddiff)
            θ0 = [a_amp, 0.0, 0.0, a_amp, 0.0, 0.0, 0.0, 0.0]
            m_sym = MethodOfLines(ans_sym, θ0)
            m_fd = MethodOfLines(ans_fd, θ0)
            rec = _run_vector_wave_case(p, m_sym;
                stem = "vecwave-per-nested-sym-w2",
                label = "PeriodicVectorWave · NestedSymbolic (:symbolic kernels)",
                problem_sym = :periodic_vector_wave, method_sym = :nested_symbolic_sym,
                tag = :wave2_symbolic, c = p.params.c, m = p.params.m, β = p.params.β,
                periodic = true, rotating_a = a_amp, rotating_k = p.params.k,
                do_symp = true)
            r_sym = integrate(p, m_sym)
            r_fd = integrate(p, m_fd)
            rec["physics"]["parity_max_diff_vs_fd"] = maximum(
                maximum(abs, r_sym.solution.u[k] .- r_fd.solution.u[k])
            for k in eachindex(r_sym.solution.u))
            rec
        end)

    add!("layer-airy-nested-sym-w2",
        "LinearLayer Airy · NestedSymbolic (:symbolic kernels)", :linear_layer,
        :nested_symbolic_sym, :wave2_symbolic,
        () -> begin
            p = LinearLayer.problem(timespan = (0.0, 2.0), timestep = 0.05, xstep = 0.025)
            pp = p.params
            V_fn(x) = pp.ω^2 + pp.a^2 * (pp.z2 + pp.a * x)
            dV_fn(_) = pp.a^3
            ans_sym = NestedSymbolicAnsatz(_airy_chain(); x_boundary = Dirichlet(),
                ncells = 16, nq = 4, derivatives = :symbolic)
            ans_fd = NestedSymbolicAnsatz(_airy_chain(); x_boundary = Dirichlet(),
                ncells = 16, nq = 4, derivatives = :forwarddiff)
            θ0 = fit_parameters(ans_sym, p, [0.5, 0.5, 0.1, 0.1, 0.1])
            m_sym = MethodOfLines(ans_sym, θ0; anchor = :kinetic, μ = 5e-2)
            m_fd = MethodOfLines(ans_fd, θ0; anchor = :kinetic, μ = 5e-2)
            rec = _run_linear_layer_case(p, m_sym;
                stem = "layer-airy-nested-sym-w2",
                label = "LinearLayer Airy · NestedSymbolic (:symbolic kernels)",
                method_sym = :nested_symbolic_sym, tag = :wave2_symbolic, V_fn, dV_fn,
                ω_exact = pp.ω, do_symp = true)
            r_sym = integrate(p, m_sym)
            r_fd = integrate(p, m_fd)
            rec["physics"]["parity_max_diff_vs_fd"] = maximum(
                maximum(abs, r_sym.solution.u[k] .- r_fd.solution.u[k])
            for k in eachindex(r_sym.solution.u))
            rec
        end)

    add!("rev-nested-sym-default-vs-tight",
        "Reversibility · NestedSymbolic (:symbolic, SineGordon Kink)", :sine_gordon,
        :nested_symbolic_sym, :wave2_symbolic,
        () -> begin
            p = SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.1,
                xspan = (-16.0, 16.0), xstep = 0.25)
            γ = SineGordon.lorentz_factor(p.params)
            ans = NestedSymbolicAnsatz(_kink_chain(); x_boundary = Free(), ncells = 64,
                nq = 6, quadrature_span = (-16.0, 16.0), derivatives = :symbolic)
            m = MethodOfLines(ans, [γ, 0.0])
            s_def, q0, p0 = mol_step_map(p, m; solver_keywords = (;))
            s_tight, _, _ = mol_step_map(p, m;
                solver_keywords = (f_abstol = 1e-14, f_reltol = 0.0))
            rev_def = time_reversibility_defect(s_def, q0, p0; nsteps = 20)
            rev_tight = time_reversibility_defect(s_tight, q0, p0; nsteps = 20)
            _make_record(; stem = "rev-nested-sym-default-vs-tight",
                label = "Reversibility · NestedSymbolic (:symbolic, SineGordon Kink)",
                problem = :sine_gordon, method = :nested_symbolic_sym,
                tag = :wave2_symbolic, dofs = 2, horizon = 2.0, dt = 0.1, status = :ok,
                converged_all = true, max_iters = 0, max_res = 0.0,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                reversibility_defect_val = rev_def,
                physics = Dict{String, Any}("rev_default" => rev_def,
                    "rev_tight_1e14" => rev_tight))
        end)

    # ==== TAG: WAVE2_VFTT_OVERLAP (inertia scaled as the small-width Gaussian overlap) ====
    # `L w / √(2π)` is the small-width limit of the overlap `∫φ² = L e⁻ᵃ I₀(a)`, `a = 1/w²`,
    # of the factor `φ = exp(-sin²(πx/L)/w²)`; at `w = 0.35` it is 1.6 % below it per axis.

    for d_dim in (2, 4, 6)
        add!("sep-$(d_dim)d-vftt-overlap",
            "Separable $(d_dim)D φ⁴ · VariationalFTT (overlap-scaled ε_d)", :separable,
            :vftt, :wave2_vftt_overlap,
            () -> begin
                L = 1.0
                w_ref = 0.35
                ε_d = 1e-4 * (L * w_ref / sqrt(2π))^d_dim
                sides = ntuple(_ -> (0.0, L), d_dim)
                p = SeparableLagrangianPDEProblem(; xspan = sides, timespan = (0.0, 0.225),
                    timestep = 0.015, c = 0.3, m = 0.5, β = 0.5)
                q0 = vcat(0.7, fill(0.30, d_dim), fill(0.35, d_dim),
                    0.5, fill(0.70, d_dim), fill(0.36, d_dim))
                q̇0 = vcat(0.0, fill(0.20, d_dim), fill(0.0, d_dim),
                    0.0, fill(-0.15, d_dim), fill(0.0, d_dim))
                ans = VariationalFTTAnsatz(q0, q̇0; nq = 16, inertia = ε_d)
                rec = _run_vftt_case(p, ans; stem = "sep-$(d_dim)d-vftt-overlap",
                    label = "Separable $(d_dim)D φ⁴ · VariationalFTT (overlap-scaled ε_d)",
                    tag = :wave2_vftt_overlap, do_symp = false,
                    oracle_2d = d_dim == 2 ? (; N = 24, dt = 0.005) : nothing,
                    notes = "Small-width 1D periodic-Gaussian overlap inertia scaling ε_d = 1e-4 (L w / √(2π))^d")
                rec["physics"]["inertia_eps"] = ε_d
                rec
            end)
    end

    return cases
end

# ---- Markdown report & CairoMakie summary figures ----------------------------

_fmt(x::Real) = isfinite(x) ? @sprintf("%.2e", Float64(x)) : "—"
_fmt(x) = string(x)

const _PROBLEM_DISPLAY = Dict{String, String}(
    "wave" => "Wave",
    "vector_wave" => "VectorWave",
    "periodic_vector_wave" => "PeriodicVectorWave",
    "sine_gordon" => "SineGordon",
    "linear_transport" => "LinearTransport",
    "linear_layer" => "LinearLayer",
    "separable" => "Separable φ⁴")

function _problem_title(records::Vector{Dict{String, Any}})
    names = [get(_PROBLEM_DISPLAY, p, p)
             for p in sort(unique(String(r["problem"]) for r in records))]
    length(names) <= 3 && return join(names, ", ")
    return "Wave, Klein–Gordon, Transport & Separable PDEs"
end

function write_nonvlasov_report(records::Vector{Dict{String, Any}}, tag::String)
    path = joinpath(RESULTS_DIR[], "summary_$(tag).md")
    ptitle = _problem_title(records)
    atomic_write(path) do tmp
        open(tmp, "w") do io
            println(io, "# $(ptitle) — Physics & Structure Benchmark (`$(tag)`)\n")
            println(io,
                "Wall-time and allocation measurements are not part of this benchmark. " *
                "`field err` is the error at the final time, in the norm that `error kind` " *
                "names: `max_abs` is the largest absolute nodal error, `rel_l2` the " *
                "relative L² error on the oracle's nodes, and `no_reference` marks a case of " *
                "more than two dimensions, which has no reference. A physics key " *
                "`<key>_exact` is the value of `<key>` on the exact solution. " *
                "`mass_rel_drift` and `l2_rel_drift` of a transport run are drifts from the " *
                "first stored step under the space rule of the method, and " *
                "`mass_projection_error` and `l2_projection_error` compare that step with the " *
                "exact initial data under the same rule. `oracle_refinement_diff` " *
                "is the difference between the oracle and its refinement with twice the " *
                "modes and half the time step, in the norm of `field err`. A status marked " *
                "`(expected)` is one that the case's registry entry expects, with the " *
                "reason that its archive holds as `expected_reason`.\n")
            println(io,
                "| stem | problem | method | DOFs | status | error kind | field err | " *
                "E osc | E drift slope | symp defect | rev defect | ms residual | " *
                "key physics |")
            println(io, "|:--|:--|:--|--:|:--|:--|--:|--:|--:|--:|--:|--:|:--|")
            for r in sort(records; by = d -> d["stem"])
                pkeys = sort(collect(keys(r["physics"])))
                pstr = join(
                    ["$(k)=$(_fmt(r["physics"][k]))"
                     for k in pkeys
                     if r["physics"][k] isa Real && isfinite(r["physics"][k])],
                    ", ")
                isempty(pstr) && (pstr = "—")
                st = string(r["status"])
                st != "ok" && st == r["expected_status"] && (st *= " (expected)")
                println(io, "| `", r["stem"], "` | ", r["problem"], " | ", r["method"],
                    " | ", r["dofs"], " | ", st, " | ", r["error_kind"], " | ",
                    _fmt(r["final_field_error"]), " | ", _fmt(r["energy_osc"]), " | ",
                    _fmt(r["energy_drift_slope"]), " | ",
                    _fmt(r["symplecticity_defect"]), " | ",
                    _fmt(r["reversibility_defect"]), " | ",
                    _fmt(r["multisymplectic_residual"]), " | ", pstr, " |")
            end
        end
    end
    return path
end

function render_nonvlasov_figures(records::Vector{Dict{String, Any}}, tag::String)
    paths = String[]
    # The figures draw only the runs whose every step converged; the summary table lists
    # the status of every run.
    is_ok(r) = string(r["status"]) == "ok"
    skipped = [r["stem"] for r in records if !is_ok(r)]
    isempty(skipped) ||
        println("figures leave out the runs that did not converge: ", join(skipped, ", "))
    records = filter(is_ok, records)
    # 1. Energy error traces for runs that recorded non-empty energy series.
    with_e = filter(r -> !isempty(r["energy_series"]) && !isempty(r["t"]), records)
    if !isempty(with_e)
        times = [Float64.(r["t"]) for r in with_e]
        errs = [Float64.(r["energy_series"]) for r in with_e]
        labels = [String(r["label"]) for r in with_e]
        ptitle = _problem_title(with_e)
        p_e = joinpath(RESULTS_DIR[], "energy_$(tag).pdf")
        atomic_write(p_e) do tmp
            MultisymplecticIntegrators.Diagnostics.plot_energy_error(times, errs;
                labels, title = "$(ptitle): Energy Error ($(tag))", path = tmp)
        end
        push!(paths, p_e)
    end
    # 2. Anchor / inertia bias figure when anchor_sweep runs are present.
    anc = filter(r -> r["tag"] == "anchor_sweep" && haskey(r["physics"], "mu"), records)
    if !isempty(anc)
        p_a = joinpath(RESULTS_DIR[], "anchor_bias_$(tag).pdf")
        atomic_write(p_a) do tmp
            with_theme(MultisymplecticIntegrators.Diagnostics.plot_theme()) do
                fig = Figure(; size = (760, 420))
                ax = Axis(fig[1, 1]; xlabel = "Anchor / inertia weight μ",
                    ylabel = "Max relative energy deviation", xscale = log10,
                    yscale = log10,
                    title = "LinearLayer Airy & 2D Separable φ⁴: Physical vs. Modified Energy")
                for mname in sort(unique(r["method"] for r in anc))
                    sub = sort(
                        filter(r -> r["method"] == mname && r["physics"]["mu"] > 0,
                            anc);
                        by = r -> r["physics"]["mu"])
                    isempty(sub) && continue
                    μs = [Float64(r["physics"]["mu"]) for r in sub]
                    e_phys = [max(
                                  Float64(get(r["physics"], "energy_phys_max_rel",
                                      r["energy_max_rel"])),
                                  1e-16) for r in sub]
                    e_mod = [max(
                                 Float64(get(r["physics"], "modified_energy_max_rel",
                                     r["energy_max_rel"])),
                                 1e-16) for r in sub]
                    scatterlines!(ax, μs, e_phys; label = "$(mname) (physical E)")
                    scatterlines!(ax, μs, e_mod; linestyle = :dash,
                        label = "$(mname) (modified E)")
                end
                axislegend(ax; position = :lt)
                save(tmp, fig)
            end
        end
        push!(paths, p_a)
    end
    return paths
end

# ---- CLI entry point ---------------------------------------------------------

function main(args)
    RUNS_DIR[] = DEFAULT_NONVLASOV_RUNS
    RESULTS_DIR[] = DEFAULT_NONVLASOV_RESULTS
    positional, options = parse_arguments(args,
        ("--tag", "--problem", "--method", "--figures"))
    tag_str = get(options, "--tag", "smoke")
    if tag_str == "selfcheck"
        banner("variational PDE benchmark: running self-checks and negative controls")
        selfcheck_spectral_oracles()
        selfcheck_physics_diagnostics()
        return 0
    end
    do_figs = lowercase(get(options, "--figures", "true")) != "false"
    all_cases = build_cases()
    selected = filter(all_cases) do c
        ok_tag = (tag_str == "all") || (string(c.tag) == tag_str)
        ok_prob = !haskey(options, "--problem") ||
                  (string(c.problem) == options["--problem"])
        ok_meth = !haskey(options, "--method") || (string(c.method) == options["--method"])
        ok_pos = isempty(positional) || (c.stem in positional)
        ok_tag && ok_prob && ok_meth && ok_pos
    end
    isempty(selected) && throw(ArgumentError(
        "no variational PDE benchmark case matched tag=$(tag_str), options=$(options)"))

    banner("variational PDE benchmark: $(length(selected)) case(s) into $(RUNS_DIR[])")
    records = Dict{String, Any}[]
    for c in selected
        rec = try
            c.run()
        catch err
            println(stderr, "FAILED $(c.stem): ", sprint(showerror, err))
            _make_record(; stem = c.stem, label = c.label, problem = c.problem,
                method = c.method, tag = c.tag, dofs = 0, horizon = NaN, dt = NaN,
                status = :failed, converged_all = false, max_iters = 0, max_res = NaN,
                max_res_over_bound = NaN, error_kind = "none", max_field_error = NaN,
                final_field_error = NaN, energy_max_rel = NaN, energy_osc = NaN,
                energy_drift_slope = NaN, energy_total_drift = NaN,
                notes = first(split(sprint(showerror, err), '\n')))
        end
        rec["expected_status"] = string(c.expected)
        rec["expected_reason"] = c.reason
        path = store_run!(c.stem, rec)
        report_path(string(rec["status"]), path)
        push!(records, rec)
    end
    report_file = write_nonvlasov_report(records, tag_str)
    report_path("report", report_file)
    if do_figs
        for fig_path in render_nonvlasov_figures(records, tag_str)
            report_path("figure", fig_path)
        end
    end
    # A run whose status is not `ok` makes the driver exit non-zero, unless its case expects
    # that status.
    status(r) = string(r["status"])
    for r in records
        status(r) != "ok" && status(r) == r["expected_status"] &&
            println(stderr, "expected $(status(r)): $(r["stem"]) — $(r["expected_reason"])")
    end
    unexpected = filter(r -> status(r) ∉ ("ok", r["expected_status"]), records)
    for r in unexpected
        println(stderr, "NOT OK $(status(r)): $(r["stem"])")
    end
    return isempty(unexpected) ? 0 : 1
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && exit(main(ARGS))
