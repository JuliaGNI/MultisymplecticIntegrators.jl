# Cold work-precision size-scaling benchmark across five integrator families spanning spatial mesh
# resolution (`nx`), particle count (`N_p`), and tensor-train rank (`R`):
#
#   julia --startup-file=no --project=. scripts/work_precision_scaling.jl \
#       [--quick] [--families <csv>] [--precision Float64|Float32]
#
# Each `(family, size)` row runs in a fresh child Julia process launched via `Base.julia_cmd()`
# with `--threads=<default>,<interactive> --startup-file=no --check-bounds=auto` and
# `--project=$(Base.active_project())`, plus `BLAS.set_num_threads(1)`, so no row's compilation
# flatters the next. Prints a machine conditions
# header and a Markdown table of accuracy, warm kernel and step median times/bytes, and wall-time
# growth ratios (`vlasov_maxwell` reports `—` in the kernel columns because `_vm_step!` is the full
# splitting step). Writes nothing to disk.

const ALL_FAMILIES = ("bspline", "box", "low1d", "vlasov_maxwell", "vftt")
const VALID_PRECISIONS = Dict("Float64" => Float64, "Float32" => Float32)

function parse_precision(s::AbstractString)
    haskey(VALID_PRECISIONS, s) && return VALID_PRECISIONS[s], String(s)
    throw(ArgumentError("unsupported precision '$s'; expected Float64 or Float32"))
end

function parse_families(csv::AbstractString)
    isempty(strip(csv)) &&
        throw(ArgumentError("--families requires a non-empty comma-separated list"))
    parts = split(csv, ',')
    out = String[]
    for raw in parts
        name = strip(raw)
        isempty(name) && throw(ArgumentError("empty family name in --families '$csv'"))
        name in ALL_FAMILIES || throw(ArgumentError(
            "unknown family '$name'; valid families are $(join(ALL_FAMILIES, ", "))"))
        name in out || push!(out, String(name))
    end
    return out
end

function parse_cli(args::Vector{String})
    if !isempty(args) && args[1] == "--one"
        length(args) == 4 || throw(ArgumentError(
            "--one expects exactly 3 arguments: <family> <size> <precision>"))
        family = args[2]
        family in ALL_FAMILIES || throw(ArgumentError(
            "unknown family '$family'; valid families are $(join(ALL_FAMILIES, ", "))"))
        size = tryparse(Int, args[3])
        (size !== nothing && size >= 1) ||
            throw(ArgumentError("invalid size '$(args[3])'; expected positive integer"))
        if family == "vlasov_maxwell" && (!iseven(size) || size < 2)
            throw(ArgumentError(
                "vlasov_maxwell size must be an even integer >= 2, got $size"))
        end
        T, prec_str = parse_precision(args[4])
        return (mode = :one, family = family, size = size, T = T, prec_str = prec_str)
    end

    quick = false
    families = collect(ALL_FAMILIES)
    T = Float64
    prec_str = "Float64"
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--quick"
            quick = true
            i += 1
        elseif arg == "--families"
            (i + 1 <= length(args) && !startswith(args[i + 1], "--")) ||
                throw(ArgumentError("missing value for --families"))
            families = parse_families(args[i + 1])
            i += 2
        elseif arg == "--precision"
            (i + 1 <= length(args) && !startswith(args[i + 1], "--")) ||
                throw(ArgumentError("missing value for --precision"))
            T, prec_str = parse_precision(args[i + 1])
            i += 2
        else
            throw(ArgumentError(
                "unknown argument '$arg'; supported options are --quick, --families <csv>, --precision Float64|Float32"))
        end
    end
    return (mode = :driver, quick = quick, families = families, T = T, prec_str = prec_str)
end

# Validate CLI options before loading the package so invalid invocations fail immediately.
const _CLI_OPTS = if abspath(PROGRAM_FILE) == @__FILE__
    parse_cli(ARGS)
else
    nothing
end

using GeometricBase: parameters
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, history,
                                initial_guess!, integrate_step!, nlsolution, reset!,
                                residual!, solutionstep
using GeometricSolutions: GeometricSolution
using LinearAlgebra: BLAS
using MultisymplecticIntegrators
using MultisymplecticIntegrators: vftt_mass_matrix, vftt_model, vftt_step!, vftt_stepper
using Printf: @printf, @sprintf
using SimpleSplines: Free, degree, nbasis

const M = MultisymplecticIntegrators

function _family_sizes(family::String, quick::Bool)
    if family == "bspline" || family == "box"
        return quick ? (20, 40) : (20, 40, 80, 160)
    elseif family == "low1d"
        return quick ? (8, 16) : (8, 16, 32)
    elseif family == "vlasov_maxwell"
        return quick ? (8, 16) : (8, 16, 32)
    elseif family == "vftt"
        return quick ? (1, 2) : (1, 2, 4)
    end
    throw(ArgumentError("unknown family: $family; valid families are $(join(ALL_FAMILIES, ", "))"))
end

function _median_float(xs::Vector{Float64})
    s = sort(xs)
    n = length(s)
    return isodd(n) ? s[(n + 1) ÷ 2] : 0.5 * (s[n ÷ 2] + s[n ÷ 2 + 1])
end

function _measure_median(f::F, args::A; samples::Int = 5, setup::S = nothing,
        fold::Bool = false) where {F, A, S}
    setup === nothing || setup()
    f(args...)
    setup === nothing || setup()
    bytes = @allocated f(args...)
    reps = 1
    if fold && setup === nothing
        t0 = time_ns()
        f(args...)
        dt_ns = time_ns() - t0
        if dt_ns < 20_000
            reps = clamp(ceil(Int, 20_000 / max(dt_ns, UInt64(1))), 1, 10_000)
        end
    end
    times_us = Vector{Float64}(undef, samples)
    for k in 1:samples
        setup === nothing || setup()
        t0 = time_ns()
        for _ in 1:reps
            f(args...)
        end
        times_us[k] = (time_ns() - t0) / (1.0e3 * reps)
    end
    return _median_float(times_us), bytes
end

function _call_residual!(b, x, sol, params, int)
    return residual!(b, x, sol, params, int)
end

function _call_step!(solstep, int)
    return integrate_step!(current(solstep), history(solstep), parameters(gproblem(int)), int)
end

function _call_box_step!(solstep, int)
    cur = current(solstep)
    hist = history(solstep)
    params = parameters(gproblem(int))
    initial_guess!(cur, hist, params, int)
    return integrate_step!(cur, hist, params, int)
end

function _reset_step!(int, solstep, sol0, t1)
    reset!(int)
    copy!(solstep, sol0)
    reset!(solstep, t1)
    return nothing
end

function _call_low1d_deposit!(phi, rho, b_vals, xbasis, poisson, X, w)
    return M._low_deposit_and_poisson!(
        phi, rho, b_vals, xbasis, poisson, X, w; compute_residual = false)
end

function _call_low1d_step!(X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
        xbasis, poisson, w, x_a, L, h, tol, max_iters)
    return M._low_step!(X, V, X_bar, dphi_bar, phi, rho_buf, b_vals, d_vals,
        xbasis, poisson, w, x_a, L, h, tol, max_iters, false, false)
end

function _run_bspline(::Type{T}, nx::Int) where {T}
    h = T(0.005)
    prob = SineGordon.problem(; T = T, timespan = (zero(T), 4 * h), timestep = h,
        xspan = (zero(T), one(T)), xstep = one(T) / nx)
    ansatz = TensorBSplineAnsatz(; degree = 2, ncells = (1, nx),
        xspan = xspan(prob), x_boundary = Free())
    method = SpaceTimeGalerkin(ansatz, WeakInitialAndBoundaryConditions())
    res = integrate(prob, method)
    err = Float64(maximum(solution_error(prob, res)))

    int = GeometricIntegrator(prob, method)
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    kt_us, kb = _measure_median(
        _call_residual!, (
            b, x, nothing, parameters(gproblem(int)), int); fold = true)

    int_step = GeometricIntegrator(prob, method)
    sol = GeometricSolution(prob)
    sol0 = sol[0]
    st = solutionstep(int_step, sol0)
    st_us, sb = _measure_median(_call_step!, (st, int_step); samples = 5,
        setup = () -> _reset_step!(int_step, st, sol0, h))
    return (axis = "nx", size_label = string(nx), metric = err, aux = NaN,
        kernel_us = kt_us, kernel_bytes = kb, step_us = st_us, step_bytes = sb)
end

function _run_box(::Type{T}, nx::Int) where {T}
    h = T(0.005)
    prob = SineGordon.problem(; T = T, timespan = (zero(T), 4 * h), timestep = h,
        xspan = (zero(T), one(T)), xstep = one(T) / nx)
    method = BoxScheme()
    res = integrate(prob, method)
    err = Float64(maximum(solution_error(prob, res)))

    int = GeometricIntegrator(prob, method)
    x = copy(nlsolution(cache(int)))
    b = similar(x)
    kt_us, kb = _measure_median(
        _call_residual!, (
            b, x, nothing, parameters(gproblem(int)), int); fold = true)

    int_step = GeometricIntegrator(prob, method)
    sol = GeometricSolution(prob)
    sol0 = sol[0]
    st = solutionstep(int_step, sol0)
    st_us, sb = _measure_median(_call_box_step!, (st, int_step); samples = 5,
        setup = () -> _reset_step!(int_step, st, sol0, h))
    return (axis = "nx", size_label = string(nx), metric = err, aux = NaN,
        kernel_us = kt_us, kernel_bytes = kb, step_us = st_us, step_bytes = sb)
end

function _run_low1d(::Type{T}, np_side::Int) where {T}
    h = T(0.1)
    prob = NonlinearVlasovPoisson.landau_damping(;
        T = T, timespan = (zero(T), T(0.5)), timestep = h)
    ansatz = LowFlowMapAnsatz(; degree = 2, ncells = 16, xspan = xspan(prob),
        vspan = vspan(prob), nparticles = (np_side, np_side))
    coupling = LowVariationalCoupling(; scheme = :midpoint)
    res = integrate(prob, SpaceTimeGalerkin(ansatz, coupling))
    drift = Float64(maximum(abs, res.total_energy .- res.total_energy[1]) /
                    abs(res.total_energy[1]))

    poisson = M._build_low1d_poisson(ansatz)
    X, V, w = M._seed_low_particles(prob, ansatz)
    nx = nbasis(ansatz.xbasis)
    phi = zeros(T, nx)
    rho = zeros(T, nx)
    b_vals = zeros(T, degree(ansatz.xbasis) + 1)
    d_vals = zeros(T, degree(ansatz.xbasis) + 1)
    kt_us, kb = _measure_median(_call_low1d_deposit!,
        (phi, rho, b_vals, ansatz.xbasis, poisson, X, w); fold = true)

    X0 = copy(X)
    V0 = copy(V)
    X_bar = similar(X)
    dphi_bar = similar(X)
    x_a, x_b = xspan(prob)
    L = x_b - x_a
    tol = T(100) * eps(T)
    st_us, sb = _measure_median(_call_low1d_step!,
        (X, V, X_bar, dphi_bar, phi, rho, b_vals, d_vals,
            ansatz.xbasis, poisson, w, x_a, L, h, tol, coupling.max_iterations);
        samples = 5, setup = () -> (copyto!(X, X0); copyto!(V, V0)))
    np_total = np_side * np_side
    return (axis = "N_p", size_label = string(np_total), metric = drift, aux = NaN,
        kernel_us = kt_us, kernel_bytes = kb, step_us = st_us, step_bytes = sb)
end

function _reset_vm_state!(dst, src)
    copyto!(dst.x, src.x)
    copyto!(dst.vx, src.vx)
    copyto!(dst.vy, src.vy)
    dst.A0 = src.A0
    copyto!(dst.Ac, src.Ac)
    copyto!(dst.As, src.As)
    dst.Ey0 = src.Ey0
    copyto!(dst.Eyc, src.Eyc)
    copyto!(dst.Eys, src.Eys)
    copyto!(dst.Exc, src.Exc)
    copyto!(dst.Exs, src.Exs)
    copyto!(dst.x_cached, src.x_cached)
    copyto!(dst.sin_x, src.sin_x)
    copyto!(dst.cos_x, src.cos_x)
    return nothing
end

function _run_vlasov_maxwell(::Type{T}, n_side::Int) where {T}
    h = T(0.1)
    prob = VlasovMaxwell1D2VProblem(; timespan = (zero(T), T(0.5)), timestep = h)
    method = VlasovMaxwellSplitting(; nmodes = 4, nx = n_side, nv = n_side)
    res = integrate(prob, method)
    drift = Float64(maximum(abs, res.total_energy .- res.total_energy[1]) /
                    abs(res.total_energy[1]))
    gauss = Float64(maximum(res.gauss_residual))

    state0 = M._vm_setup(prob, method)
    state = M._vm_setup(prob, method)
    st_us, sb = _measure_median(M._vm_step!, (state, h); samples = 5,
        setup = () -> _reset_vm_state!(state, state0))
    np_total = 2 * n_side * n_side
    return (axis = "N_p", size_label = string(np_total), metric = drift, aux = gauss,
        kernel_us = NaN, kernel_bytes = -1, step_us = st_us, step_bytes = sb)
end

function _vftt_state(::Type{T}, R::Int) where {T}
    bs = 5
    q = zeros(T, R * bs)
    v = zeros(T, R * bs)
    for r in 1:R
        off = (r - 1) * bs
        q[off + 1] = T(0.5) / r
        q[off + 2] = T(0.2) + T(0.6) * (r - 1) / max(R, 2)
        q[off + 3] = T(0.3) + T(0.4) * ((r - 1) % 2)
        q[off + 4] = T(0.30)
        q[off + 5] = T(0.32)
        v[off + 2] = isodd(r) ? T(0.15) : T(-0.15)
    end
    return q, v
end

function _run_vftt(::Type{T}, R::Int) where {T}
    h = T(0.015)
    prob = SeparableLagrangianPDEProblem(;
        xspan = ((zero(T), one(T)), (zero(T), one(T))),
        timespan = (zero(T), 6 * h), timestep = h, c = T(0.3), m = T(0.5), β = T(0.5))
    q0, v0 = _vftt_state(T, R)
    ansatz = VariationalFTTAnsatz(q0, v0; nq = 24, inertia = T(1e-4))
    res = integrate(prob, ansatz)
    drift = Float64(maximum(abs, res.energy .- res.energy[1]) / abs(res.energy[1]))

    model = vftt_model(prob, ansatz)
    scratch = M._VFTTScratch{T}(ansatz.nq, R, 2)
    kt_us, kb = _measure_median(M._vftt_lagrangian, (model, q0, v0, scratch); fold = true)

    stepper = vftt_stepper(model, h, length(q0))
    p0 = vftt_mass_matrix(prob, ansatz, q0) * v0
    guess = q0 .+ h .* v0
    st_us, sb = _measure_median(vftt_step!, (stepper, q0, p0, guess); samples = 5)
    return (axis = "R", size_label = string(R), metric = drift, aux = NaN,
        kernel_us = kt_us, kernel_bytes = kb, step_us = st_us, step_bytes = sb)
end

function run_one(family::String, size::Int, ::Type{T}) where {T}
    BLAS.set_num_threads(1)
    size >= 1 || throw(ArgumentError("size must be positive, got $size"))
    if family == "bspline"
        return _run_bspline(T, size)
    elseif family == "box"
        return _run_box(T, size)
    elseif family == "low1d"
        return _run_low1d(T, size)
    elseif family == "vlasov_maxwell"
        iseven(size) && size >= 2 ||
            throw(ArgumentError("vlasov_maxwell size must be an even integer >= 2, got $size"))
        return _run_vlasov_maxwell(T, size)
    elseif family == "vftt"
        return _run_vftt(T, size)
    end
    throw(ArgumentError("unknown family: $family; valid families are $(join(ALL_FAMILIES, ", "))"))
end

function _uptime_str()
    try
        return strip(read(`uptime`, String))
    catch
        return "unavailable"
    end
end

function _fmt_sci(x::Float64)
    return isnan(x) ? "—" : @sprintf("%.3e", x)
end

function _fmt_us(x::Float64)
    return isnan(x) ? "—" : @sprintf("%.2f", x)
end

function _fmt_bytes(n::Int)
    return n < 0 ? "—" : string(n)
end

function main(opts::NamedTuple)
    if opts.mode === :one
        r = run_one(opts.family, opts.size, opts.T)
        println(join(
            (r.axis, r.size_label, r.metric, r.aux, r.kernel_us, r.kernel_bytes,
                r.step_us, r.step_bytes), '\t'))
        return
    end

    BLAS.set_num_threads(1)
    threads = "$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"
    println("# Work-Precision Size-Scaling Benchmark")
    println("- Julia: ", VERSION)
    println("- Arch: ", Sys.ARCH)
    println("- Julia threads: ", threads)
    println("- BLAS threads: ", BLAS.get_num_threads())
    println("- check_bounds: ", Base.JLOptions().check_bounds)
    println("- Precision: ", opts.prec_str)
    println("- Quick: ", opts.quick)
    println("- Uptime: ", _uptime_str())
    println("- Mode: one fresh child process per (family, size) row (--check-bounds=auto)")
    println()
    println("| family | axis | size | precision | error / drift | gauss res | kernel median (μs) | kernel (B) | step median (μs) | step (B) | step ratio |")
    println("|:--|:--|--:|:--|--:|--:|--:|--:|--:|--:|--:|")

    project = Base.active_project()
    for family in opts.families
        prev_step_us = NaN
        for sz in _family_sizes(family, opts.quick)
            cmd = `$(Base.julia_cmd()) --threads=$threads --startup-file=no --check-bounds=auto --project=$project $(@__FILE__) --one $family $sz $(opts.prec_str)`
            line = last(split(readchomp(cmd), '\n'))
            fields = split(line, '\t')
            axis, size_label = fields[1], fields[2]
            metric = parse(Float64, fields[3])
            aux = parse(Float64, fields[4])
            kernel_us = parse(Float64, fields[5])
            kernel_bytes = parse(Int, fields[6])
            step_us = parse(Float64, fields[7])
            step_bytes = parse(Int, fields[8])
            ratio_str = isnan(prev_step_us) ? "—" :
                        @sprintf("%.2f×", step_us / prev_step_us)
            prev_step_us = step_us
            @printf("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |\n",
                family, axis, size_label, opts.prec_str, _fmt_sci(metric), _fmt_sci(aux),
                _fmt_us(kernel_us), _fmt_bytes(kernel_bytes),
                _fmt_us(step_us), _fmt_bytes(step_bytes), ratio_str)
        end
    end
end

main(args::Vector{String} = ARGS) = main(parse_cli(args))

if _CLI_OPTS !== nothing
    main(_CLI_OPTS)
end
