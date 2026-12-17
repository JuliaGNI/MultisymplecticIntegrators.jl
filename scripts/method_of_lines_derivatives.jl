# The cost of the two selections of the chain's first derivatives of `MethodOfLines`,
# `derivatives = :forwarddiff` and `derivatives = :symbolic` of `NestedSymbolicAnsatz`, on the three
# cases of its tests: the sine-Gordon kink (Float64, h = 0.05, t ∈ [0, 2]), the rotating wave of
# `PeriodicVectorWave` (Float64, h = 0.05) and the Airy layer of `LinearLayer` (Float64,
# t ∈ [0, 1], fitted, kinetic anchor μ = 5e-2).
#
# Each run of a case and a selection is a fresh process, so that its times do not depend on what an
# earlier run compiled. A run reports three times, each in its own column: `build`, the
# construction of the ansatz, which builds the kernels of SymbolicNeuralNetworks for `:symbolic`;
# `first call`, the first `integrate`, which compiles the method's code for this ansatz; and `warm`,
# a second `integrate` divided by the number of its steps. The fit of the Airy layer's initial
# parameters runs between the build and the first call, untimed. The script prints the versions
# and the machine, and a table of the conditions and the times; it compares no two rows.
#
#     julia --startup-file=no --project=. scripts/method_of_lines_derivatives.jl

using MultisymplecticIntegrators
using AbstractNeuralNetworks: Affine, DictionaryLayer, Linear, NestedSymbolicChain,
                              nested_symbolic_pr
using GeometricBase: ntime
using SimpleSplines: Dirichlet, Free, Periodic
import ForwardDiff, SymbolicNeuralNetworks, Symbolics
using LinearAlgebra: BLAS

# Each case: the problem, the ansatz of a selection, the initial parameters of an ansatz on the
# problem and the keywords of the method.
const CASES = (
    (() -> SineGordon.problem(timespan = (0.0, 2.0), timestep = 0.05),
        d -> NestedSymbolicAnsatz(
            NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (exp,)),
                DictionaryLayer(1, (x -> 4atan(x),)));
            x_boundary = Free(), ncells = 64, nq = 6, quadrature_span = (-16, 16),
            derivatives = d),
        (ansatz, problem) -> [SineGordon.lorentz_factor(problem.params), 0.0], (;)),
    (() -> PeriodicVectorWave.problem(timestep = 0.05),
        d -> NestedSymbolicAnsatz(
            NestedSymbolicChain(Linear(4, 2)); x_boundary = Periodic(),
            modes = (1, 3), ncells = 16, nq = 4, derivatives = d),
        (ansatz, problem) -> (a = PeriodicVectorWave.default_parameters().a;
            [a, 0, 0, a, 0, 0, 0, 0]), (;)),
    (() -> LinearLayer.problem(timespan = (0.0, 1.0), timestep = 0.05),
        d -> NestedSymbolicAnsatz(
            nested_symbolic_pr(1, (exp, cos, sin); use_bias = false, channels = (1, 2, 2));
            x_boundary = Dirichlet(), ncells = 16, nq = 4, derivatives = d),
        (ansatz, problem) -> fit_parameters(ansatz, problem, [-1.2, 2.2, 0, 0, 0]),
        (anchor = :kinetic, μ = 5e-2)))

const SELECTIONS = (:forwarddiff, :symbolic)

# One run in this process: the label of the case and of the ansatz's selection, the number of
# steps, whether both integrations took every step and every step converged, and the three times
# in seconds, the warm one `NaN` where the second integration ends before its last step. A step
# whose solve returns `NONFINITE` or `SINGULAR` ends the run and records nothing. The case's label
# is the module that defines the initial condition of the problem that the run integrates, and the
# selection's label is read from the kernels of the ansatz, `nothing` for ForwardDiff's.
function run_case(case::Integer, selection::Symbol)
    problem_of, ansatz_of, start, kwargs = CASES[case]
    problem = problem_of()
    build = @elapsed ansatz = ansatz_of(selection)
    method = MethodOfLines(ansatz, start(ansatz, problem); kwargs...)
    first_call = @elapsed first_result = integrate(problem, method)
    second = @elapsed result = integrate(problem, method)
    steps = ntime(problem)
    complete(r) = length(r.stats.converged) == steps
    converged = all(r -> complete(r) && all(r.stats.converged), (first_result, result))
    return (case = string(nameof(parentmodule(problem.ics_function))),
        derivatives = ansatz.kernels === nothing ? "forwarddiff" : "symbolic",
        steps = steps, converged = converged, build = build, first_call = first_call,
        warm = complete(result) ? second / steps : NaN)
end

function main()
    if length(ARGS) == 2
        r = run_case(parse(Int, ARGS[1]), Symbol(ARGS[2]))
        println(join(
            (r.case, r.derivatives, r.steps, r.converged, r.build, r.first_call,
                r.warm), '\t'))
        return
    end
    println("Julia ", VERSION)
    println("SymbolicNeuralNetworks ", pkgversion(SymbolicNeuralNetworks))
    println("Symbolics ", pkgversion(Symbolics))
    println("ForwardDiff ", pkgversion(ForwardDiff))
    println("machine ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " threads, ",
        Sys.KERNEL, " ", Sys.ARCH, ", Julia threads ", Threads.nthreads(:default), ",",
        Threads.nthreads(:interactive), ", BLAS threads ", BLAS.get_num_threads())
    println("one fresh process per row; build and first call in s, warm in s per step")
    println()
    println(
        rpad("case", 20), rpad("derivatives", 13), rpad("steps", 7), rpad("converged", 11),
        lpad("build", 10), lpad("first call", 12), lpad("warm", 12))
    project = Base.active_project()
    # `Base.julia_cmd()` does not carry the thread counts, so each run gets those of the header
    threads = "$(Threads.nthreads(:default)),$(Threads.nthreads(:interactive))"
    for case in eachindex(CASES), selection in SELECTIONS

        command = `$(Base.julia_cmd()) --threads=$threads --startup-file=no --project=$project $(@__FILE__) $case $selection`
        # the run's report is the last line of its standard output
        fields = split(last(split(readchomp(command), '\n')), '\t')
        name, derivatives, steps, converged = fields[1:4]
        build, first_call, warm = parse.(Float64, fields[5:7])
        println(rpad(name, 20), rpad(derivatives, 13), rpad(steps, 7), rpad(converged, 11),
            lpad(round(build; digits = 3), 10), lpad(round(first_call; digits = 3), 12),
            lpad(round(warm; sigdigits = 3), 12))
    end
end

main()
