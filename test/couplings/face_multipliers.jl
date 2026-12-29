using Base.CoreLogging: NullLogger, with_logger
using GeometricBase: parameters
using GeometricIntegratorsBase: GeometricIntegrator, cache, integrate!, method, nlsolution,
                                residual!
using GeometricSolutions: GeometricSolution
using InteractiveUtils: subtypes
using MultisymplecticIntegrators
using SimpleSplines: Dirichlet
using Test

include("../helpers/cell_problems.jl")

const M = MultisymplecticIntegrators

build(problem, method) = GeometricIntegrator(problem, method)

@testset "The entries of a trace" begin
    problem = sine_problem(; h = 0.02, tend = 0.2, β = 4)
    traces = integrate(problem, cell_method(CELLS.P4f, Float64, 6)).traces
    @test isconcretetype(eltype(traces))
    @test keys(traces[1]) ==
          (:u, :v, :w, :time_multipliers, :space_multipliers, :coefficients)
    @test length(traces[1].u) == length(traces[1].v) == length(traces[1].w) == 20 * 6
    @test size(traces[1].time_multipliers) == size(traces[1].space_multipliers) == (3, 6)
    @test size(traces[1].coefficients) == (17, 6)
    # each trace is a copy
    @test length(traces) == 10
    @test allunique(trace.time_multipliers for trace in traces)
    @test allunique(trace.space_multipliers for trace in traces)
    @test allunique(trace.coefficients for trace in traces)
    # the shapes are m × ncells and s × ncells
    trace = only(integrate(sine_problem(; h = 0.02, tend = 0.02),
        cell_method(CELLS.P5s, Float64, 6)).traces)
    @test size(trace.time_multipliers) == (4, 6) && size(trace.space_multipliers) == (3, 6)
    spline = SpaceTimeGalerkin(TensorBSplineAnsatz(; degree = 2, ncells = (1, 8),
        xspan = (0.0, 1.0), x_boundary = Dirichlet()))
    wave = Wave.problem(; timespan = (0.0, 0.1), timestep = 0.1)
    @test keys(only(integrate(wave, spline).traces)) == (:u, :v, :w)
end

@testset "The multiplier counts" begin
    for (m, s) in ((0, 3), (3, 0), (-1, 1), (true, 3), (3, true), (3.0, 3), (big(10)^30, 1))
        @test_throws r"^ArgumentError: [ms] must be an integer of at least 1" FaceMultipliers(
            m, s)
    end
    problem = sine_problem(; h = 0.01, tend = 0.01)
    cells(degree, m, s) = cell_method((degree, m, s, nothing), Float64, 4)
    for (degree, m, s) in ((4, 5, 1), (4, 1, 5), (4, 4, 4), (2, 2, 2), (3, 3, 3))
        @test_throws r"^ArgumentError: FaceMultipliers\(.*m \+ s ≤ 2 degree - 1" build(
            problem, cells(degree, m, s))
    end
    for (degree, m, s) in ((4, 4, 3), (4, 3, 4), (2, 2, 1), (2, 1, 2), (3, 3, 2))
        @test build(problem, cells(degree, m, s)) isa GeometricIntegrator
    end
end

@testset "What does not go together" begin
    problem = sine_problem(; h = 0.01, tend = 0.05, density = LINEAR_CELL_DENSITY,
        params = (λ = 1.0, c = 1.0))
    x, v = (0.0, 1.0), (-1.0, 1.0)
    couplings = [CoefficientRestriction(), WeakInitialCondition(),
        WeakInitialAndBoundaryConditions(), HardConstraintLifting(), FixedBoundary(),
        TangentAdjoint(), FibredSchurCoupling(), LowVariationalCoupling(),
        ComposedFlowMapVlasov(), PoincareGeneratingVlasov(), Type2GeneratingVlasov()]
    ansaetze = [
        TensorBSplineAnsatz(;
            degree = 2, ncells = (1, 8), xspan = x, x_boundary = Dirichlet()),
        CoMovingSplineAnsatz(; degree = 2, ncells = (2, 8), xspan = x),
        SpatialELMAnsatz(; xspan = x, nfeatures = 8, features = :tanh),
        FixedBoundaryNetwork(; nfeatures = 4, St = 2, xspan = x, ncells = 8),
        WarpedSplineAnsatz(; degree = 2, ncells = (2, 8), xspan = x),
        FibredSpaceTimeAnsatz(; degree = (2, 2), ncells = (6, 6), xspan = x, vspan = x),
        LowFlowMapAnsatz(; degree = 2, ncells = 8, xspan = x, vspan = v,
            nparticles = (8, 8)),
        LowFlowMap2DAnsatz(; degree = (2, 2), ncells = (6, 6), xspan = (x, x),
            vspan = (v, v), nparticles = (2, 2, 2, 2)),
        LowFlowMap3DAnsatz(; degree = (2, 2, 2), ncells = (4, 4, 4), xspan = (x, x, x),
            vspan = (v, v, v), nparticles = (2, 2, 2, 4)),
        GeneratingFunctionVlasovAnsatz(; sampler = HaltonSampler(npairs = 10))]
    # the two lists hold every coupling and every ansatz of the package
    leaves(S) = isempty(subtypes(S)) ? [S] : reduce(vcat, leaves.(subtypes(S)))
    own(S) = Set(nameof(t) for t in leaves(S) if parentmodule(t) === M)
    @test own(SlabCoupling) == Set([:FaceMultipliers; nameof.(typeof.(couplings))])
    @test own(SpaceTimeAnsatz) == Set([:CellAnsatz; nameof.(typeof.(ansaetze))])
    cells = CellAnsatz(; degree = 4, ncells = 4, xspan = x, features = TANH_PAIR)
    for c in couplings
        @test_throws Regex("^ArgumentError: CellAnsatz takes the coupling FaceMultipliers, " *
                           "got a $(nameof(typeof(c)))") build(
            problem, SpaceTimeGalerkin(cells, c))
    end
    for a in ansaetze
        @test_throws Regex("^ArgumentError: FaceMultipliers couples the cells of a " *
                           "CellAnsatz, got a $(nameof(typeof(a)))") build(
            problem, SpaceTimeGalerkin(a, FaceMultipliers(3, 3)))
    end
    # another test file in the same process can add methods of its own to the package's functions
    @test isempty(filter(pair -> all(m -> parentmodule(m) === M, pair),
        Test.detect_ambiguities(M)))
    for target in (InitialCondition(), PreviousSlab())
        @test_throws r"^ArgumentError: CellAnsatz starts a slab from Continuation\(\)" build(
            problem, SpaceTimeGalerkin(
                cells, FaceMultipliers(3, 3); initial_guess = FitTo(target)))
    end
    P4f = CELLS.P4f
    @test_throws r"^ArgumentError: the ansatz element type Float32" build(
        problem, cell_method(P4f, Float32, 4))
    @test_throws r"^ArgumentError: the ansatz xspan" build(
        problem, cell_method(P4f, Float64, 4; xspan = (0, 2)))
    two = cell_problem(Float64, sinpi, x -> 0, x -> 0; h = 0.01, D = 2,
        density = VectorWave.vector_density(), params = (c = 1.0,))
    @test_throws r"^ArgumentError: CellAnsatz integrates one component, got 2" build(
        two, cell_method(P4f, Float64, 4))
    @test_throws r"^ArgumentError: linear_solver = true needs a linear Lagrangian density" build(
        sine_problem(; h = 0.01, tend = 0.05),
        cell_method(P4f, Float64, 4; linear_solver = true))
end

@testset "Every admissible pair solves" begin
    # one slab of data of size 3, with the pair on the least number of cells and without it on four
    @testset "degree $degree, FaceMultipliers($m, $s)" for degree in 2:4, m in 1:degree,
        s in 1:degree
        m + s ≤ 2 * degree - 1 || continue
        for (N, features) in ((1, TANH_PAIR), (4, nothing))
            h = 0.175 / N
            problem = cell_problem(Float64, x -> 1 + sin(2π * x), x -> 2 + cos(2π * x),
                x -> 2π * cos(2π * x); h, tspan = (0, h))
            run = converged_run(problem, cell_method((degree, m, s, features), Float64, N))
            @test maximum(abs, only(run.traces).u) < 5
        end
    end
end

@testset "The multipliers are the momentum and the flux" begin
    λ, c, k = 4.0, 0.5, 2π
    e = closed_form_errors(CELLS.P4f, Float64, 5; λ, c, n = 28)
    @test e.momentum < 1e-11
    @test e.flux < 1e-11
    # the wave sin 2π(x − c t): the first coefficients are the means of λu_t and −λc²u_x on a face
    N = 40
    h = 0.15 / N / c
    t = 80h
    problem = cell_problem(Float64, x -> sin(k * x), x -> -k * c * cos(k * x),
        x -> k * cos(k * x); λ, c, h, tspan = (0, t))
    trace = converged_run(problem, cell_method(CELLS.P4f, Float64, N)).traces[end]
    average(f, a, b) = (f(b) - f(a)) / (b - a)      # of the derivative of f
    momentum = [average(x -> -λ * c * sin(k * (x - c * t)), (j - 1) / N, j / N)
                for j in 1:N]
    flux = [average(q -> λ * c * sin(k * (j / N - c * q)), t - h, t) for j in 1:N]
    @test relative_difference(trace.time_multipliers[1, :], momentum) < 2e-6
    @test relative_difference(trace.space_multipliers[1, :], flux) < 6e-5
end

@testset "A second run and the stop" begin
    @testset "$T" for T in (Float64, Float32)
        problem = sine_problem(T; h = 0.02, tend = 0.2, β = 4)
        cells = cell_method(CELLS.P4f, T, 6)
        int = build(problem, cells)
        first_run = integrate!(GeometricSolution(problem), int)
        u = copy(first_run.u[end])
        @test integrate!(GeometricSolution(problem), int).u[end] == u
        stats = converged_run(problem, cells).stats
        @test M.has_roundoff_bound(cells)
        @test all(>(0), stats.bounds)
        @test maximum(stats.iterations) ≤ 4
        # the direct linear solve gives the run of Newton's method
        linear = sine_problem(T; h = 0.02, tend = 0.2, density = LINEAR_CELL_DENSITY,
            params = (λ = T(1), c = T(1)))
        newton = converged_run(linear, cells).traces[end].u
        direct = converged_run(
            linear, cell_method(CELLS.P4f, T, 6; linear_solver = true)).traces[end].u
        @test relative_difference(direct, newton) < 500 * eps(T)
    end
end

@testset "The start of a slab" begin
    # u₀ and v₀ are quadratic on each cell, so the start u₀ + t v₀ lies in the space of the cells
    f = SplineField((1.0,), (0.0,), (0.0, 2.0), 4)
    B(y) = space_part(f, y)[1]
    slope(y) = space_part(f, y)[2]
    h = 0.1
    problem = cell_problem(Float64, x -> B(x) + 0.2, x -> 2B(x) - 1, slope;
        λ = 3, c = 0.5, xspan = (0, 2), h, tspan = (0, h))
    int = build(problem, cell_method(CELLS.P4, Float64, 4; xspan = (0, 2)))
    c, a = cache(int), ansatz(method(int))
    M.slab_bottom!(c, c.coupling, problem, a, nothing)
    M.apply_guess!(c, Continuation(), a, problem, nothing)
    u, v, w = zero(c.u), zero(c.v), zero(c.w)
    M.slab_field!(u, v, w, c.ansatz, c.x, nothing, M.free_rows(FaceMultipliers(3, 3), a), h)
    t, x = M.quadrature_points(c.ansatz)
    @test largest_difference(u[:, :, 1], [B(y) + 0.2 + h * s * (2B(y) - 1)
                                          for s in t, y in x]) <
          1e-12
    @test largest_difference(v[:, :, 1], [2B(y) - 1 for s in t, y in x]) < 1e-11
    @test largest_difference(w[:, :, 1], [(1 + 2h * s) * slope(y) for s in t, y in x]) <
          1e-11
    # the cache of another element type, where the bound is computed, gets the datum of the slab
    single = cache(int, Float32).coupling
    M.copy_coupling_data!(single, c.coupling)
    for name in (:moments, :momentum)
        datum = getfield(c.coupling, name)
        @test any(!iszero, datum) && getfield(single, name) == Float32.(datum)
    end
end

@testset "An unconverged step" begin
    problem = sine_problem(; h = 0.02, tend = 0.1, β = 400)
    cells = cell_method(CELLS.P4f, Float64, 6)
    logger = TestLogger()
    run = with_logger(() -> integrate(problem, cells; max_iterations = 1), logger)
    texts = [string(log.message) for log in logger.logs]
    @test length(run.traces) == 5 && !any(run.stats.converged)
    # the run of GeometricIntegratorsBase adds warnings of its own
    for n in 1:5
        @test count(contains("did not converge at timestep n=$n:"), texts) == 1
    end
    @test_throws ErrorException with_logger(
        () -> integrate(problem, cells; max_iterations = 1, on_failure = :error),
        NullLogger())
end

@testset "The residual written over its argument" begin
    int = build(sine_problem(; h = 0.02, tend = 0.02, β = 4),
        cell_method(CELLS.P4f, Float64, 3))
    x = sin.(eachindex(nlsolution(cache(int)))) ./ 10
    b = zero(x)
    residual!(b, x, nothing, parameters(M.problem(int)), int)
    residual!(x, x, nothing, parameters(M.problem(int)), int)
    @test relative_difference(x, b) < 8 * eps(Float64)
end

@testset "The sparsity pattern" begin
    function pattern(name, N)
        int = build(sine_problem(; h = 0.02, tend = 0.02, β = 4),
            cell_method(CELLS[name], Float64, N))
        return int, M.slab_sparsity_pattern(method(int), int.caches)
    end
    # one check per number of cells: on one cell the left and the right face are one face
    @testset "$name, $N cells" for name in keys(CELLS), N in (1, 2, 3, 6)

        int, P = pattern(name, N)
        x = nlsolution(cache(int))
        x .= sin.(eachindex(x)) ./ 10
        J = M.jacobian_of(
            (b, z) -> residual!(b, z, nothing, parameters(M.problem(int)), int), x, length(x))
        @test size(P) == size(J)
        @test all(iszero, J[.!Matrix(P)])
        N == 6 && @test count(P) < 0.3 * length(P)
    end
    # the entries grow with the number of cells and not with its square
    @test count(last(pattern(:P4f, 160))) == 4 * count(last(pattern(:P4f, 40)))
end

@testset "The energy of a sine-Gordon wave" begin
    @testset "$T" for T in (Float64, Float32)
        problem = sine_problem(T; h = 0.01, tend = 0.5, β = 4, λ = 3)
        cells = cell_method(CELLS.P4f, T, 10)
        traces = converged_run(problem, cells).traces
        E = energy_error(problem, cells, traces)
        @test length(E) == 50 && eltype(E) === T
        @test 0 < maximum(E) < 1e-3
        # λ (½v² + ½c²w² + β (1 − cos u)), by the Gauss rule of the cells
        w = repeat(last(gauss_legendre(20, T)) ./ 10, 10)
        energy(t) = sum(w .* 3 .* (t.v .^ 2 ./ 2 .+ t.w .^ 2 ./ 2 .+ 4 .* (1 .- cos.(t.u))))
        @test abs(E[end] - abs(energy(traces[end]) / energy(traces[1]) - 1)) < 64 * eps(T)
    end
end

# The integrator of the cell `name` at the step ratio `r`, and the texts of its log records.
function built(name, r, T = Float64; c = 1, λ = 1, ncells = 4)
    h = T(r) / ncells / T(c)
    problem = cell_problem(T, x -> sinpi(2x), x -> 0, x -> 2 * T(π) * cospi(2x);
        h, tspan = (0, 3h), c, λ)
    logger = TestLogger()
    int = with_logger(() -> build(problem, cell_method(CELLS[name], T, ncells)), logger)
    return int, [string(log.message) for log in logger.logs]
end

warnings(arguments...; keywords...) = last(built(arguments...; keywords...))

@testset "The growth of a wave" begin
    function growth(name, r, T = Float64; c = 1, λ = 1)
        int, _ = built(name, r, T; c, λ)
        return M.growth_factor(FaceMultipliers(CELLS[name][2:3]...),
            M.CellBasis(M.ansatz(method(int)), M.problem(int)))
    end
    # A ratio without growth of each cell, and the factor at a ratio with growth, from the functions
    # `tables` and `spectral_radius` of `scripts/cell_references.jl` at 720 phases, with 20 Gauss
    # nodes per direction for the cell of `tanh`.
    for (name, below, above, factor) in (
        (:P3, 0.4375, 0.5, 1.0531319972), (:P4, 0.2625, 0.3, 443.50446064),
        (:P5, 0.175, 0.19, 241.81943675), (:P5s, 0.175, 0.19, 372.01496631),
        (:P4z, 0.1125, 0.15, 99.139480221), (:P4f, 0.2, 0.2125, 1.9073985023))
        @test abs(growth(name, below) - 1) < 1e-6
        @test growth(name, above) ≈ factor rtol = 1e-6
    end
    # The factor depends on the ratio alone. In `Float32` the ratio itself is rounded, and the factor
    # is steep in the ratio.
    g = growth(:P4f, 0.225)
    for T in (Float64, Float32), c in (1e-8, 1, 1e8)

        @test growth(:P4f, 0.225, T; c, λ = 4) ≈ g rtol = (T === Float64 ? 1e-6 : 0.05)
    end
    # the square of the ratio overflows
    @test isnan(growth(:P4, 1e160))
end

@testset "The warnings of the step ratio" begin
    grows = r"lets waves grow at the step ratio c h/Δx = "
    limit = r"above the limit 0\.175 of these cells"
    for T in (Float64, Float32)
        @test isempty(warnings(:P4f, 0.175, T))
        @test occursin(limit, only(warnings(:P4f, 0.19, T)))
        @test occursin(grows, only(warnings(:P4f, 0.225, T)))
    end
    # the ratio holds the speed: h/Δx is 0.425 and 0.35 here
    @test occursin(r"c h/Δx = 0\.2125: ", only(warnings(:P4f, 0.2125; c = 0.5, λ = 4)))
    @test isempty(warnings(:P4f, 0.175; c = 0.5, λ = 4))
    # a ratio of 0.175 that is rounded up
    for T in (Float64, Float32), (N, c) in ((3, 3), (4, 3), (4, 0.3), (7, 3), (14, 3))

        @test isempty(warnings(:P4f, 0.175, T; c, ncells = N))
    end
    # a ratio above the limit by more than its rounding, and a growth of 5e-4 per step
    for T in (Float64, Float32)
        @test occursin(limit, only(warnings(:P4f, T(0.175) * (1 + 64 * eps(T)), T)))
    end
    @test occursin(grows, only(warnings(:P3, 2.23)))
    # the limit belongs to one cell
    @test isempty(warnings(:P3, 0.19)) && isempty(warnings(:P4, 0.19))
    @test occursin(grows, only(warnings(:P5, 0.19)))
    limited(cell) = M.is_limited_cell(
        CellAnsatz(; degree = cell[1], ncells = 4,
            xspan = (0.0, 1.0), features = cell[4]),
        FaceMultipliers(cell[2], cell[3]))
    @test limited(CELLS.P4f) && limited((4, 3, 3, CharacteristicPair(tanh, -2.0)))
    for cell in ((3, 3, 3, TANH_PAIR), (4, 2, 3, TANH_PAIR), (4, 3, 2, TANH_PAIR),
        (4, 3, 3, CharacteristicPair(sin, 2)), (4, 3, 3, CharacteristicPair(tanh, 1)),
        CELLS.P4, CELLS.P4z)
        @test !limited(cell)
    end
    # a scan that does not finish
    @test occursin("did not finish", only(warnings(:P4, 1e160)))
    # one warning for an integrator, and none from its runs or from a refused method
    int, texts = built(:P4f, 0.19)
    @test length(texts) == 1
    logger = TestLogger()
    with_logger(() -> (integrate(int); integrate(int)), logger)
    @test !any(log -> occursin("step ratio", string(log.message)), logger.logs)
    logger = TestLogger()
    problem = sine_problem(; h = 0.1, tend = 0.1)
    @test_throws ArgumentError with_logger(
        () -> build(problem, cell_method((4, 4, 4, nothing), Float64, 4)), logger)
    @test isempty(logger.logs)
end
