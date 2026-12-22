# The converged references of `test/problems/low_vlasov_1d1v.jl`, and the errors of the Low slab
# against them.
#
#   julia --startup-file=no --project=. scripts/low_vlasov_references.jl reference <case>
#   julia --startup-file=no --project=. scripts/low_vlasov_references.jl errors <case>
#
# A case is `landau`, `two_stream` or `bump_on_tail`, an entry of `LOW_REFERENCE_CASES` in
# `test/helpers/low_reference_cases.jl`, which holds its density, its parameters and its grid.
#
# `reference` runs the Fourier–Fourier Strang splitting of `test/helpers/nonlinear_vp_reference.jl`
# on the grid of the case, and writes its electric energy at t = 0, 0.1, … to
# `test/helpers/low_<case>_reference.jl`. The file also holds, and its header prints, the
# differences between three grids in each of `dt`, `Nv` and `Nx`. The header records the commit,
# the Julia version, the flags and the dependency versions. The mode refuses a tree on which the
# helper, the cases or this script has an uncommitted change. It throws, and writes no file,
# where a difference of the two finer grids of a direction is not below 1e-2, where the fine
# trace difference exceeds the coarse one, or where a value is not finite.
#
# `errors` reads that file and prints, for the shipped slab and for explicit position Verlet (the
# midpoint without its `h²/4 ϕ̄'(X̄)` term), the relative 2-norm error of the electric energy on
# the whole trace and on t ≤ 20, and the signed relative error of its peak on the window of the
# case. For `landau` it runs over particle grids at the test's h = 0.1 and over h on 128 × 640
# particles, and ends with the band that the testset asserts on the peak. For the other two cases
# it runs the test's grid at h = 0.1 and 48 cells with 128 × 640 particles at h = 0.1 and 0.05,
# and ends with the factor by which the error on t ≤ 20 falls between these two steps. It
# writes nothing, and throws where the trace of position Verlet equals that of the shipped slab.
#
# Each run of either mode prints a line when it ends. BLAS uses at most 4 threads, and fewer
# where `OPENBLAS_NUM_THREADS` says so.

using LinearAlgebra: BLAS, norm
using MultisymplecticIntegrators
using Printf: @printf, @sprintf
import Pkg

const MSI = MultisymplecticIntegrators
const ROOT = dirname(@__DIR__)
const HELPER = joinpath("test", "helpers", "nonlinear_vp_reference.jl")
const CASES = joinpath("test", "helpers", "low_reference_cases.jl")
const SCRIPT = joinpath("scripts", "low_vlasov_references.jl")

include(joinpath(ROOT, HELPER))
include(joinpath(ROOT, CASES))

const H = 0.1
output(name) = joinpath(ROOT, "test", "helpers", "low_$(name)_reference.jl")
times(case) = collect(0:round(Int, case.tend / H)) .* H

function stride_to_H(dt)
    ratio = H / dt
    if isfinite(ratio) && 1 <= ratio <= typemax(Int)
        stride = round(Int, ratio)
        if isapprox(stride * dt, H; rtol = 1e-12, atol = 0)
            return stride
        end
    end
    error("H = $H is not a positive integer multiple of dt = $dt")
end

relerr(E, R) = norm(E .- R) / norm(R)
peak(E, case) = maximum(E[findall(t -> case.window[1] <= t <= case.window[2], times(case))])
peakerr(E, R, case) = (peak(E, case) - peak(R, case)) / peak(R, case)

# The electric energy of the Fourier splitting at t = 0, 0.1, …
function fourier(case, Nx, Nv, dt)
    seconds = @elapsed r = reference_nonlinear_vp(
        (x, v) -> case.f0(x, v, case.amplitude), 2π / case.k, case.vmax, case.tend, dt; Nx, Nv)
    @printf("Nx = %d, Nv = %d, dt = %g: %.0f s\n", Nx, Nv, dt, seconds)
    flush(stdout)
    return r.E_pot[1:stride_to_H(dt):end]
end

# The differences of the coarser run `a` of a pair from the finer run `b`.
function differences(a, b, case)
    return (; trace = relerr(a, b), deviation = maximum(abs, a .- b) / maximum(b),
        peak = peakerr(a, b, case))
end

function check_bounds_flag()
    flag = Base.JLOptions().check_bounds
    return flag == 1 ? "yes" : flag == 2 ? "no" : "auto"
end

function source_commit()
    dirty = readchomp(`git -C $ROOT status --porcelain -- $HELPER $CASES $SCRIPT`)
    isempty(dirty) ||
        error("commit the reference helper, the cases and this script first:\n$dirty")
    return readchomp(`git -C $ROOT rev-parse HEAD`)
end

# The stored run, and the differences of three grids in each direction. The grids in `Nv` and
# `Nx` are compared at the step 2dt.
function refine(case)
    (; Nx, Nv, dt) = case.grid
    pair(a, b, c) = (; coarse = differences(a, b, case), fine = differences(b, c, case))
    E = fourier(case, Nx, Nv, dt)
    E_2dt = fourier(case, Nx, Nv, 2dt)
    refinement = (;
        dt = pair(fourier(case, Nx, Nv, 4dt), E_2dt, E),
        Nv = pair(fourier(case, Nx, Nv ÷ 2, 2dt), E_2dt, fourier(case, Nx, 2Nv, 2dt)),
        Nx = pair(fourier(case, Nx ÷ 2, Nv, 2dt), E_2dt, fourier(case, 2Nx, Nv, 2dt)))
    return E, refinement
end

function table_lines(refinement)
    row(d) = join((@sprintf("%8.1e", x) for x in values(d)), "  ")
    head = "      coarse: trace, deviation, peak    fine: trace, deviation, peak"
    return [head;
            [string("  ", name, "  ", row(d.coarse), "    ", row(d.fine))
             for (name, d) in pairs(refinement)]]
end

# The comparisons are false for `NaN`, so a run that breaks down does not pass.
function check_converged(E, refinement)
    all(isfinite, E) || error("the stored electric energy contains non-finite values")
    for (direction, d) in pairs(refinement)
        all(isfinite, values(d.coarse)) ||
            error("the coarse difference in $direction is not finite: $(d.coarse)")
        for (quantity, value) in pairs(d.fine)
            abs(value) < 1e-2 ||
                error(
                    "the runs do not converge in $direction: the difference `$quantity` ",
                    "of the two finer grids is $value, not below 1e-2")
        end
        d.fine.trace <= d.coarse.trace ||
            error("the runs do not converge in $direction: the fine trace difference ",
                "$(d.fine.trace) exceeds the coarse one $(d.coarse.trace)")
    end
    return nothing
end

# The source text of a nested named tuple, with one entry on each line.
literal(x::Float64, indent) = repr(x)
function literal(x::NamedTuple, indent)
    inner = indent * "    "
    entries = ("$inner$key = $(literal(value, inner))" for (key, value) in pairs(x))
    return "(;\n" * join(entries, ",\n") * ")"
end

function write_reference(name, case)
    commit = source_commit()
    E, refinement = refine(case)
    table = table_lines(refinement)
    println(join(table, "\n"))
    check_converged(E, refinement)
    deps = sort!([(info.name, info.version)
                  for info in values(Pkg.dependencies()) if info.is_direct_dep])
    (; Nx, Nv, dt) = case.grid
    open(output(name), "w") do io
        println(io, "# The converged reference of the case `", name, "` of")
        println(io, "# `low_reference_cases.jl` at commit ", commit[1:7], ". Generated by")
        println(io, "# `scripts/low_vlasov_references.jl reference ", name,
            "`; do not edit by hand.")
        println(io, "#")
        println(io, "# commit: ", commit)
        println(io, "# Julia: ", VERSION, ", --check-bounds=", check_bounds_flag(), ", ",
            Threads.nthreads(), " thread(s), ", BLAS.get_num_threads(), " BLAS thread(s)")
        for (dep, version) in deps
            println(io, "# ", dep, " ", version)
        end
        println(io, "#")
        println(io, "# The electric energy of the Fourier–Fourier Strang splitting of")
        println(io, "# `nonlinear_vp_reference.jl` with the amplitude ", case.amplitude,
            ", k = ", case.k, " and vmax = ", case.vmax)
        println(io, "# at Nx = ", Nx, ", Nv = ", Nv, ", dt = ", dt, ", at t = 0, ", H,
            ", …, ", case.tend, ".")
        println(io, "#")
        println(io, "# The differences between three grids in each direction, `coarse` between the")
        println(io, "# first two and `fine` between the last two: the relative 2-norm of the trace,")
        println(io, "# the largest deviation over the peak of the trace, and the signed relative")
        println(io, "# difference of the peak on t ∈ [", join(case.window, ", "), "]. The grids are")
        println(io, "# - dt = $(4dt), $(2dt), $dt at Nx = $Nx, Nv = $Nv;")
        println(io, "# - Nv = $(Nv ÷ 2), $Nv, $(2Nv) at Nx = $Nx, dt = $(2dt);")
        println(io, "# - Nx = $(Nx ÷ 2), $Nx, $(2Nx) at Nv = $Nv, dt = $(2dt).")
        foreach(line -> println(io, "# ", line), table)
        println(io)
        println(io, "const LOW_", uppercase(string(name)), "_REFERENCE = (;")
        println(io, "    timestep = ", H, ",")
        println(io, "    grid = ", case.grid, ",")
        println(io, "    electric_energy = [")
        println(io, join(("        " * repr(e) for e in E), ",\n"))
        println(io, "    ],")
        println(io, "    refinement = ", literal(refinement, "    "), ")")
    end
    println("wrote ", output(name))
    return nothing
end

function low_energy(case, nc, npx, npv, h)
    xs, vs = (0.0, 2π / case.k), (-case.vmax, case.vmax)
    prob = LowVlasovProblem(;
        initial_distribution = (x, v, ::Any) -> case.f0(x, v, case.amplitude),
        timespan = (0.0, case.tend), timestep = h, xspan = xs, vspan = vs)
    a = LowFlowMapAnsatz(; degree = 3, ncells = nc, xspan = xs, vspan = vs,
        nparticles = (npx, npv))
    res = integrate(prob, SpaceTimeGalerkin(a))
    res.converged || error("the run ($nc, $npx, $npv, $h) did not converge")
    return res.electric_energy[1:stride_to_H(h):end]
end

# The cells, the particles and the step of each run. The test's grid is (24, 64, 640) at h = 0.1.
# For `landau`, the finest grid at h = 0.1 gives the temporal error.
const TEST_RUN = (24, 64, 640, H)
const LANDAU_GRIDS = ((24, 48, 480), (24, 64, 640), (32, 64, 480), (24, 96, 640),
    (32, 96, 640), (32, 128, 640), (48, 384, 640), (48, 768, 1280))
const LANDAU_RUNS = (((g..., H) for g in LANDAU_GRIDS)...,
    (32, 128, 640, 0.05), (32, 128, 640, 0.025))
const INSTABILITY_RUNS = (TEST_RUN, (48, 128, 640, H), (48, 128, 640, H / 2))

# The trace of each run, printed with its errors. Where `shipped` holds the traces of the shipped
# slab, a run that repeats one of them shows that the control does not reach the step.
function error_table(label, case, runs, R; shipped = nothing)
    println(label, ": nc, particles, h, trace error, trace error on t ≤ 20, peak error")
    early = findall(<=(20.0), times(case))
    errs = Dict{NTuple{4, Real}, NTuple{3, Float64}}()
    traces = Dict{NTuple{4, Real}, Vector{Float64}}()
    for run in runs
        E = low_energy(case, run...)
        shipped === nothing || E != shipped[run] ||
            error("position Verlet repeats the trace of the shipped slab at $run: ",
                "the control does not change the step that a run calls")
        traces[run] = E
        errs[run] = (relerr(E, R), relerr(E[early], R[early]), peakerr(E, R, case))
        @printf("  %2d  (%3d, %4d)  h = %-5g  %.2e  %.2e  %+.3e\n", run..., errs[run]...)
        flush(stdout)
    end
    return errs, traces
end

# Explicit position Verlet: the `_low_step!` that a run calls, the one that takes `poisson`, with
# the midpoint `X̄ = X + h/2 V`. It is the source of that method, evaluated again without its
# `h²/4 ϕ̄'(X̄)` term.
function install_position_verlet!()
    lines = readlines(joinpath(ROOT, "src", "couplings", "low_variational.jl"))
    first_line = findfirst(startswith("function _low_step!("), lines)
    last_line = first_line === nothing ? nothing : findnext(==("end"), lines, first_line)
    first_line !== nothing && last_line !== nothing ||
        error("could not locate `_low_step!` in low_variational.jl")
    source = join(lines[first_line:last_line], "\n")
    term = "quarter_h2 = T(0.25) * h * h"
    count(term, source) == 1 && occursin("poisson::PO", source) ||
        error("the first `_low_step!` of low_variational.jl is not the midpoint step")
    Base.include_string(MSI, replace(source, term => "quarter_h2 = zero(T)"))
    return nothing
end

function print_errors(name, case)
    isfile(output(name)) || error("no stored trace: run `reference $name` first")
    R = include(output(name)).electric_energy
    length(R) == length(times(case)) ||
        error("the reference has $(length(R)) times, not $(length(times(case)))")
    println("Julia ", VERSION, ", ", Sys.MACHINE, ", --check-bounds=", check_bounds_flag())
    runs = name === :landau ? LANDAU_RUNS : INSTABILITY_RUNS
    shipped, traces = error_table("midpoint slab", case, runs, R)
    install_position_verlet!()
    verlet, _ = Base.invokelatest(
        error_table, "position Verlet", case, runs, R; shipped = traces)
    @printf("peak on the test's grid: midpoint slab %+.3e, position Verlet %+.3e\n",
        shipped[TEST_RUN][3], verlet[TEST_RUN][3])
    if name === :landau
        # The temporal error at h = 0.1 is the peak error of the finest grid; the particles and
        # cells of the other grids at h = 0.1 move the peak by at most `spread` from it.
        at_H = [shipped[(g..., H)] for g in LANDAU_GRIDS]
        temporal = at_H[end][3]
        spread = maximum(abs(e[3] - temporal) for e in at_H)
        @printf("peak: temporal error %+.3e, particle spread %.2e, band (%+.2e, %+.2e)\n",
            temporal, spread, temporal - 2spread, temporal + 2spread)
        @printf("trace: largest error at h = 0.1 %.2e\n", maximum(first, at_H))
    else
        coarse, fine = shipped[INSTABILITY_RUNS[2]], shipped[INSTABILITY_RUNS[3]]
        @printf("midpoint slab, 48 cells, trace error on t ≤ 20: h = 0.1 over h = 0.05 is %.2f\n",
            coarse[2] / fine[2])
    end
    return nothing
end

const USAGE = "usage: low_vlasov_references.jl <reference|errors> <$(join(keys(LOW_REFERENCE_CASES), '|'))>"

function main(args)
    length(args) == 2 || error("a mode and a case are needed; ", USAGE)
    mode, name = args[1], Symbol(args[2])
    mode in ("reference", "errors") || error("no mode `$mode`; ", USAGE)
    haskey(LOW_REFERENCE_CASES, name) || error("no case `$name`; ", USAGE)
    BLAS.set_num_threads(min(4, BLAS.get_num_threads()))
    case = LOW_REFERENCE_CASES[name]
    mode == "reference" ? write_reference(name, case) : print_errors(name, case)
    return nothing
end

main(ARGS)
