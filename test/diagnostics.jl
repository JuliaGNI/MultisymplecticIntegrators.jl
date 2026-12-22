using ForwardDiff
using GeometricBase: GeometricBase, ntime
using LinearAlgebra: Diagonal, I, det, eigvals, norm, opnorm, qr, svd, svdvals
using MultisymplecticIntegrators
using MultisymplecticIntegrators: space_quadrature_nodes, space_quadrature_weights
using Random: Xoshiro
using Test

include("helpers/testsetup.jl")

# Five steps of the wave equation on the ansatz of `test/ansatz/tensor_bspline.jl`.
function five_step_wave(::Type{T}) where {T}
    problem = Wave.problem(T = T, timespan = (zero(T), 5 * T(0.05)), timestep = T(0.05),
        xstep = T(0.05))
    ansatz = TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = (zero(T), one(T)),
        n = 3)
    method = SpaceTimeGalerkin(ansatz, CoefficientRestriction())
    return problem, method, integrate(problem, method)
end

# The problem whose density couples the two components (`VectorWave.vector_density`) over the data
# of `VectorWave.problem`: the same initial, boundary and exact data, the same spans and step, so
# that the two problems solve the same field through two densities.
function coupled_problem(::Type{T}; timespan = (zero(T), T(0.5)), timestep = T(0.1),
        xstep = T(0.05)) where {T}
    base = VectorWave.problem(T = T, timespan = timespan, timestep = timestep, xstep = xstep)
    return LagrangianPDEProblem(VectorWave.vector_density(; params = base.params, D = 2);
        D = 2, ics_function = base.ics_function, bcs_function = base.bcs_function,
        solutions = base.solutions,
        timespan = base.timespan, timestep = base.timestep, xspan = base.xspan,
        xstep = base.xstep, params = base.params)
end

# A density of the test's own type, of one component: a density that is not a `LagrangianDensity`
# is handed the entry of a node rather than a container, and its own `derivatives` is what closes
# the inner product of `energy_density`.
struct QuadraticDensity{T}
    k::T
end

(density::QuadraticDensity)(u, v, w, params) = density.k * v^2 / 2

function MultisymplecticIntegrators.derivatives(density::QuadraticDensity, u, v, w, params)
    (u = zero(u), v = density.k * v, w = zero(w))
end

# The density `½kuv²`, whose derivative in `v` is ForwardDiff's: an evaluation inside another
# ForwardDiff pass multiplies the inner dual `v` by the outer dual `u`.
struct AutodiffDensity{T}
    k::T
end

(density::AutodiffDensity)(u, v, w, params) = density.k * u * v^2 / 2

function MultisymplecticIntegrators.derivatives(density::AutodiffDensity, u, v, w, params)
    (u = density.k * v^2 / 2,
        v = ForwardDiff.derivative(s -> density(u, s, w, params), v), w = zero(w))
end

# A density whose custom `energy_density` method returns a plain scalar independent of the fields,
# so `ForwardDiff.partials` returns an empty `Partials{0}` tuple.
struct ConstantEnergyDensity{T}
    c::T
end

function MultisymplecticIntegrators.energy_density(
        density::ConstantEnergyDensity, u, v, w, params)
    return density.c
end

# Zero-based AbstractVector fixture to verify `solution_data` rejects non-1-based states.
struct ZeroBasedDiagState{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::ZeroBasedDiagState) = size(v.data)
Base.axes(v::ZeroBasedDiagState) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedDiagState, i::Int) = v.data[i + 1]

struct FakeDiagSolution{T, U}
    t::T
    u::U
    nt::Int
end
GeometricBase.ntime(s::FakeDiagSolution) = s.nt

@testset "Diagnostics" begin
    @testset "S2a the energy density is the density's Hamiltonian" begin
        problem = Wave.problem()
        density = problem.density
        c = problem.params.c
        for (u, v, w) in ((0.3, -0.7, 1.1), (-1.5, 0.25, -0.4), (zero(Float64), 2.0, 0.5))
            # `v ∂L/∂v − L` for `L = ½v² − ½c²w²`, and the density's own accessor
            @test energy_density(density, u, v, w, problem.params) ≈
                  v * derivative_v(density, u, v, w, problem.params) -
                  density(u, v, w, problem.params)
            @test energy_density(density, u, v, w, problem.params) ≈
                  (v^2 + c^2 * w^2) / 2
        end

        # A mass adds `½m²u²` to the energy, which is what the density's own value does not show:
        # the difference between the Hamiltonian and the density is the term the formula keeps.
        massive = Wave.density(; params = problem.params, m = 0.4)
        @test energy_density(massive, 0.3, -0.7, 1.1, problem.params) ≈
              (0.7^2 + (c * 1.1)^2 + (0.4 * 0.3)^2) / 2

        # A vector density sums the components' energies: `v` and `∂L/∂v` are vectors of the `D`
        # components at one point, and the product is their inner product.
        params = VectorWave.default_parameters()
        vector = VectorWave.vector_density(; params = params, D = 2)
        u, v, w = [0.3, -0.2], [-0.7, 0.4], [1.1, 0.5]
        scalar = Wave.density(; params = params)
        @test energy_density(vector, u, v, w, params) ≈
              sum(energy_density(scalar, u[i], v[i], w[i], params) for i in eachindex(u))
    end

    @testset "S2a the energy error of a five-step wave run" begin
        problem, method, result = five_step_wave(Float64)
        err = energy_error(problem, method, result.traces)

        # One value per stored step, of the problem's element type, and none of them negative.
        @test length(err) == length(result.traces) == 5
        @test eltype(err) === Float64
        @test all(isfinite, err)
        @test all(≥(0), err)

        # The deviation is relative to the first stored step, so it is zero there to round-off.
        @test err[1] == 0
        @test abs(err[1]) ≤ eps(Float64)

        # The energy is the conserved quantity of the wave equation, so the deviation stays at the
        # discretisation level of the run rather than drifting with it. This is the oracle: a
        # quantity the density defines, not a second run of the code under test.
        @test maximum(err) < 1e-3

        # The ansatz's quadrature is the rule the trace is stored on, and its own weights integrate
        # the space interval: a wrong measure would show here before it showed in the deviation.
        @test sum(MultisymplecticIntegrators.space_quadrature_weights(
            ansatz(method))) ≈ 1.0

        # An ansatz of another resolution is not the rule the trace was stored on, and the energy
        # would be integrated against the wrong nodes.
        coarse = TensorBSplineAnsatz(degree = 2, ncells = (2, 10), xspan = (0.0, 1.0), n = 3)
        @test_throws ArgumentError energy_error(problem, coarse, result.traces)

        # The same run through the ansatz, which is the signature the driver holds.
        @test energy_error(problem, ansatz(method), result.traces) == err
    end

    @testset "S2a a run without a trace, and an energy that vanishes" begin
        problem, method, result = five_step_wave(Float64)
        nq = length(result.traces[1].u)

        @test_throws ArgumentError energy_error(problem, method, [nothing])
        @test_throws ArgumentError energy_error(problem, method, Any[])
        # A trace that vanishes has no relative scale, and the deviation is the absolute one
        # rather than a `NaN` from `0 / 0`.
        zero_trace = (u = zeros(nq), v = zeros(nq), w = zeros(nq))
        @test energy_error(problem, method, [zero_trace, zero_trace]) == [0.0, 0.0]
    end

    @testset "S2a the quadrature the trace is stored on" begin
        # The energy of a step is the density integrated at the nodes of the ansatz's space
        # quadrature, so the rule there is part of the diagnostic: it has to integrate the exact
        # wave Lagrangian and its Hamiltonian to round-off, against the closed forms of the
        # standing wave, and not merely be a rule of the right total weight.
        problem, method, _ = five_step_wave(Float64)
        a = ansatz(method)
        nodes = collect(space_quadrature_nodes(a))
        weights = MultisymplecticIntegrators.space_quadrature_weights(a)
        p = problem.params
        c = p.c
        ω = π * c / p.l
        k = π / p.l

        @test sum(weights) ≈ problem.xspan[2] - problem.xspan[1]

        for t in (0.0, 0.3)
            u = Wave.solution_u.(t, nodes, Ref(p))
            v = Wave.solution_v.(t, nodes, Ref(p))
            w = Wave.solution_w.(t, nodes, Ref(p))
            # the two coefficients of the standing wave at this time, and the two closed forms
            A = -p.A1 * sin(ω * t) + p.B1 * cos(ω * t + π / 6)
            B = p.A1 * cos(ω * t) + p.B1 * sin(ω * t + π / 6)
            energy = (ω^2 * A^2 + c^2 * k^2 * B^2) * p.l / 4
            lagrangian = (ω^2 * A^2 - c^2 * k^2 * B^2) * p.l / 4

            @test sum(weights[j] * energy_density(problem.density, u[j], v[j], w[j], p)
            for j in eachindex(nodes)) ≈ energy rtol = 32 * eps(Float64)
            @test sum(weights[j] * problem.density(u[j], v[j], w[j], p)
            for j in eachindex(nodes)) ≈ lagrangian rtol = 32 * eps(Float64)
        end
    end

    @testset "S2a a run of two components" begin
        # `D = 2`: each component is its own scalar wave problem, and the trace of a step is the two
        # components at every node. The energy is the sum over the components, so the deviation is
        # that of the whole field and not of its first component.
        params = VectorWave.default_parameters()
        problem = VectorWave.problem(
            params = params, timespan = (0.0, 0.1), timestep = 0.05,
            xstep = 0.05)
        ansatz2 = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0), n = 3)
        method2 = SpaceTimeGalerkin(ansatz2, CoefficientRestriction())
        result2 = integrate(problem, method2)
        nq = length(space_quadrature_nodes(ansatz2))
        @test components(problem) == 2
        @test length(result2.traces) == 2
        @test length(result2.traces[1].u) == 2 * nq
        err = energy_error(problem, method2, result2.traces)
        @test length(err) == 2
        @test err[1] == 0
        @test all(isfinite, err)
        @test maximum(err) < 1e-2

        # The plotting layer's data: one matrix per component, of the step times against the output
        # grid, and component 2 is the second block of the state rather than the first again.
        t, x, u = solution_data(problem, result2)
        @test length(t) == 3
        @test length(x) == length(MultisymplecticIntegrators.xgrid(problem))
        @test length(u) == 2
        @test size(u[1]) == (3, length(x))
        exact2 = Wave.solution_u.(0.0, x, Ref(VectorWave.component_parameters(params, 2)))
        @test maximum(abs.(u[2][1, :] .- exact2)) ≤ 16 * eps(Float64) * maximum(abs, exact2)
    end

    @testset "S2a the data of a run that stopped early" begin
        # `integrate` ends a run at a NaN or a failed solve, and its traces then end before the
        # output grid does. The steps it never computed are not data: the times and the field stop
        # at the last stored trace, and the field there is the solution's own.
        problem, _, result = five_step_wave(Float64)
        stopped = (; solution = result.solution, traces = result.traces[1:2])
        t, x, u = solution_data(problem, stopped)
        @test t == [result.solution.t[n] for n in 0:2]
        @test size(only(u)) == (3, length(x))
        @test only(u)[3, :] == result.solution.u[2]
    end

    @testset "S2a the deviation is the whole field's, and it is unsigned" begin
        # A hand-built pair of traces, so the expected deviation is arithmetic and not a second run:
        # the wave density is `½v²` per component at `w = 0`, the weights of the space rule sum to
        # the interval, and the energy of a trace is therefore known.
        params = VectorWave.default_parameters()
        problem = VectorWave.problem(
            params = params, timespan = (0.0, 0.1), timestep = 0.05,
            xstep = 0.05)
        ansatz2 = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0), n = 3)
        nq = length(space_quadrature_nodes(ansatz2))
        moving(v1, v2) = (u = zeros(2 * nq), v = vcat(fill(v1, nq), fill(v2, nq)),
            w = zeros(2 * nq))
        # both components moving: energy ½ (1 + 1) = 1, then ½ (1 + 0) = ½
        err = energy_error(problem, ansatz2, [moving(1.0, 1.0), moving(1.0, 0.0)])
        @test err[2] ≈ 0.5
        # the fall is reported as a positive deviation: the error is unsigned
        @test err[2] > 0
    end

    @testset "S2a a trace of the wrong shape is refused" begin
        # A trace is the `D` components at the `nq` nodes of the space quadrature, and the energy of
        # a step reads all three of its parts at every node. A trace of another shape is refused
        # rather than read at the nodes it happens to hold.
        params = VectorWave.default_parameters()
        problem = VectorWave.problem(
            params = params, timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05)
        ansatz2 = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0), n = 3)
        nq = length(space_quadrature_nodes(ansatz2))
        entries = 2 * nq

        # One entry more than the nodes carry: the floored count of components per node agrees with
        # the quadrature's length, so without a remainder check the surplus entry goes unread.
        surplus = (u = zeros(entries + 1), v = ones(entries + 1), w = zeros(entries + 1))
        @test_throws ArgumentError energy_error(problem, ansatz2, [surplus])

        # The three parts of a trace are read at the same node, so a `v` shorter than `u` or a `w`
        # longer than it is a malformed trace as well.
        @test_throws ArgumentError energy_error(problem, ansatz2,
            [(u = zeros(entries), v = ones(entries - 1), w = zeros(entries))])
        @test_throws ArgumentError energy_error(problem, ansatz2,
            [(u = zeros(entries), v = ones(entries), w = zeros(entries + 1))])

        # The scalar case refuses the same disagreement.
        problem1, method1, result1 = five_step_wave(Float64)
        trace1 = result1.traces[1]
        @test_throws ArgumentError energy_error(problem1, method1,
            [(u = trace1.u, v = trace1.v[1:(end - 1)], w = trace1.w)])

        # A well-shaped trace is still accepted: the guard refuses a shape and not the value.
        @test energy_error(problem, ansatz2,
            [(u = zeros(entries), v = ones(entries), w = zeros(entries))]) == [0.0]
    end

    @testset "S2a a density that couples the components" begin
        # A problem may carry a density that takes the `D` components of one point at once
        # (`VectorWave.vector_density`). Uncoupled it is the sum of the scalar densities, so the
        # energy error on the same traces must equal the one the scalar density gives — an oracle
        # by construction, and the only path that reads a trace node as a vector of components.
        problem = VectorWave.problem(timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05)
        coupled = coupled_problem(Float64; timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.05)
        ansatz2 = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (0.0, 1.0), n = 3)
        nq = length(space_quadrature_nodes(ansatz2))
        # The profile varies from node to node, so a node read at the wrong index is a different
        # value, and the two traces carry profiles of different shape rather than one profile at
        # two amplitudes, so that a wrong index does not rescale both energies alike and cancel in
        # their ratio. `v` is the only non-zero part of these traces.
        profile = [1.0 + 0.5 * (j - 1) / (nq - 1) for j in 1:nq]
        moving(v1, v2) = (u = zeros(2 * nq), v = vcat(v1, v2), w = zeros(2 * nq))
        traces = [moving(profile, 0.5 .* profile), moving(profile .^ 2, 0.25 .* profile)]
        err = energy_error(coupled, ansatz2, traces)
        @test err ≈ energy_error(problem, ansatz2, traces)
        # The first trace's energy is ½(1 + 0.25) ∫profile², the second's ½ ∫(profile⁴ +
        # 0.0625 profile²), each over the ansatz's own space quadrature.
        weights = space_quadrature_weights(ansatz2)
        first_energy = 0.625 * sum(weights .* profile .^ 2)
        second_energy = 0.5 * sum(weights .* (profile .^ 4 .+ 0.0625 .* profile .^ 2))
        @test err[2] ≈ abs(second_energy - first_energy) / abs(first_energy)
    end

    @testset "S2a the energy of a vector trace allocates no per-node container" begin
        # A density that couples the components of a point is handed them as a tuple whose length
        # is the problem's `D` at compile time; a container built per node escapes the call and
        # grows with the node count. The reading is taken after one warm-up call inside a function
        # of fixed arity, so that what is measured is the call and not its first dispatch.
        allocations(problem, method, traces) = (energy_error(problem, method, traces);
            @allocated energy_error(problem, method, traces))
        for T in (Float64, Float32)
            problem = coupled_problem(T)
            for ncells in ((4, 12), (4, 40))
                ansatz = TensorBSplineAnsatz(degree = 3, ncells = ncells,
                    xspan = (zero(T), one(T)), n = 5)
                method = SpaceTimeGalerkin(ansatz)
                nq = length(space_quadrature_nodes(ansatz))
                profile = [one(T) + T(0.5) * (j - 1) / (nq - 1) for j in 1:nq]
                traces = [(u = zeros(T, 2 * nq),
                              v = vcat(a * profile, (a / 2) * profile),
                              w = zeros(T, 2 * nq))
                          for a in (one(T), T(0.9), T(0.5), T(0.25), T(0.1))]
                # `--check-bounds=yes` puts its checks inside the measured call, so the reading is
                # skipped where a run forces `--check-bounds=yes` and taken under `auto`.
                Base.JLOptions().check_bounds == 1 && continue
                bytes = allocations(problem, method, traces)
                @test bytes <= 512
            end
        end
    end

    @testset "S2a a scalar density of another type reads one value per node" begin
        # `node_values` hands a density that is not a `LagrangianDensity` the entry itself at
        # `D = 1` and a tuple of all `D` components above it. A density of a type of the test's own
        # therefore sees scalars, and its energy is the quadrature of its own density: for
        # `L = ½kv²` the energy density is `½kv²`, so `v = 2` against `v = 1` deviates by `3`.
        for T in (Float64, Float32)
            problem = LagrangianPDEProblem(QuadraticDensity(T(2)); D = 1,
                ics_function = (x, p) -> (u = zeros(T, length(x), 1),
                    v = zeros(T, length(x), 1), w = zeros(T, length(x), 1)),
                bcs_function = (t, p) -> nothing,
                timespan = (zero(T), one(T)), timestep = T(0.1),
                xspan = (zero(T), one(T)), xstep = T(0.1))
            ansatz = TensorBSplineAnsatz(degree = 2, ncells = (1, 20),
                xspan = (zero(T), one(T)), n = 3)
            nq = length(space_quadrature_nodes(ansatz))
            traces = [(u = zeros(T, nq), v = fill(one(T), nq), w = zeros(T, nq)),
                (u = zeros(T, nq), v = fill(T(2), nq), w = zeros(T, nq))]
            err = energy_error(problem, SpaceTimeGalerkin(ansatz), traces)
            @test eltype(err) === T
            @test err ≈ T[0, 3]
        end
    end

    @testset "S2a the box's midpoint rule of a scalar density of another type" begin
        # The box scheme reads its density at the mean of a box's two nodes, and a density that is
        # not a `LagrangianDensity` gets that mean state as a scalar at `D = 1`, as the ansatz's node
        # rule hands it one value per node. For `L = ½kv²` the energy density is `½kv²`, so the
        # energy of a trace is the box sum of `½k v̄²`, which the test builds itself.
        for T in (Float64, Float32)
            problem = LagrangianPDEProblem(QuadraticDensity(T(2)); D = 1,
                ics_function = (x, p) -> (u = zeros(T, length(x), 1),
                    v = zeros(T, length(x), 1), w = zeros(T, length(x), 1)),
                bcs_function = (t, p) -> nothing,
                timespan = (zero(T), one(T)), timestep = T(0.1),
                xspan = (zero(T), one(T)), xstep = T(0.1))
            nodes = collect(xgrid(problem))
            weights = box_quadrature_weights(problem)
            @test length(weights) == length(nodes) - 1
            # A profile that varies from node to node, so that a box's mean is no node's value.
            profile = [one(T) + T(0.5) * (j - 1) / (length(nodes) - 1)
                       for j in eachindex(nodes)]
            traces = [(u = zeros(T, length(nodes)), v = copy(profile),
                w = zeros(T, length(nodes)))]
            boxed = MultisymplecticIntegrators.box_energies(problem, traces)
            closed = sum(weights[j] * T(1) * ((profile[j] + profile[j + 1]) / 2)^2
            for j in eachindex(weights))
            @test isapprox(first(boxed), closed; rtol = 8 * eps(T))
            # One stored trace has no deviation from itself, and what `energy_error` reports is the
            # deviation of the series and not the energies themselves.
            @test energy_error(problem, BoxScheme(), traces) == [zero(T)]
        end
    end

    @testset "S2a a per-component density sums the components of a node" begin
        # `VectorWave.problem` carries a `LagrangianDensity`, which `node_energy_density` applies to
        # each component of a node in turn. The energy of a `D = 2` trace is the sum of the two
        # components' own quadratures, read here through the density's own `energy_density`.
        for T in (Float64, Float32)
            problem = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05), xstep = T(0.05))
            ansatz = TensorBSplineAnsatz(degree = 2, ncells = (1, 20),
                xspan = (zero(T), one(T)), n = 3)
            nq = length(space_quadrature_nodes(ansatz))
            weights = space_quadrature_weights(ansatz)
            profile = [one(T) + T(0.5) * (j - 1) / (nq - 1) for j in 1:nq]
            trace = (u = vcat(fill(one(T), nq), fill(T(2), nq)),
                v = vcat(profile, T(2) .* profile), w = vcat(T(0.5) .* profile, profile))
            density, params = problem.density, problem.params
            energy_of(t) = sum(sum(weights[j] *
                                   energy_density(density, t.u[(d - 1) * nq + j],
                                       t.v[(d - 1) * nq + j], t.w[(d - 1) * nq + j], params)
                               for j in 1:nq)
            for d in 1:2)
            traces = [trace, merge(trace, (v = T(2) .* trace.v,))]
            first_energy, second_energy = energy_of(traces[1]), energy_of(traces[2])
            err = energy_error(problem, SpaceTimeGalerkin(ansatz), traces)
            @test err ≈ [zero(T), abs(second_energy - first_energy) / abs(first_energy)]
        end
    end

    @testset "S2a a run in reduced precision" begin
        problem = Wave.problem(T = Float32, timespan = (0.0f0, 0.1f0), timestep = 0.05f0,
            xstep = 0.05f0)
        ansatz32 = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 20), xspan = (0.0f0, 1.0f0),
            n = 3)
        nodes = collect(space_quadrature_nodes(ansatz32))
        ics = problem.ics_function(nodes, problem.params)
        # Two traces of a Float32 run: the initial data, and the initial data with a perturbed
        # velocity, which is a non-zero energy error of that precision's own scale.
        traces = [(u = vec(ics.u), v = vec(ics.v), w = vec(ics.w)),
            (u = vec(ics.u), v = vec(ics.v) .+ 0.5f0, w = vec(ics.w))]
        err = energy_error(problem, ansatz32, traces)
        @test eltype(err) === Float32
        @test length(err) == 2
        @test err[1] == 0.0f0
        @test err[2] > 16 * eps(Float32)
    end

    @testset "the round-off scale of the first energy" for T in (Float64, Float32)
        # `S = Σ_r |w_r| Σ_{f, d} |∂E/∂f_d|(r) max |f|`, against the derivatives of each energy
        # density taken by hand. The profiles differ in size from field to field and from component
        # to component, so a largest value taken from another field, or from one component alone,
        # is another number.
        unit = (zero(T), one(T))
        a = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = unit, n = 3)
        x, ω = collect(space_quadrature_nodes(a)), space_quadrature_weights(a)
        largest(f) = maximum(abs, f)
        profile(s, k) = s .* cospi.(k .* x)
        function scale(density, params, trace, D, nodes = x)
            return MultisymplecticIntegrators.energy_roundoff_scale(
                density, params, ω, trace, Val(D), nodes)
        end
        u, v, w = profile(T(3), 1), profile(T(1) / 2, 2), profile(T(7), 3)

        # `E = ½v² + ½c²w²`
        wave = Wave.problem(T = T)
        c² = wave.params.c^2
        S = scale(wave.density, wave.params, (; u, v, w), 1)
        @test S isa T
        @test S ≈ sum(ω .* (abs.(v) .* largest(v) .+ c² .* abs.(w) .* largest(w)))
        # weights of either sign count by their size
        @test MultisymplecticIntegrators.energy_roundoff_scale(
            wave.density, wave.params, -ω, (; u, v, w), Val(1)) ≈ S

        # `E = ½v² + ½w² + ½V(x)u²`, whose potential is read at the node and not at the stored `x`
        layer = LinearLayer.problem(T = T)
        p = layer.params
        V = p.ω^2 .+ p.a^2 .* (p.z2 .+ p.a .* x)
        S = scale(layer.density, p, (; u, v, w), 1)
        @test S ≈ sum(ω .* (abs.(V .* u) .* largest(u) .+ abs.(v) .* largest(v) .+
                   abs.(w) .* largest(w)))
        @test !isapprox(scale(layer.density, p, (; u, v, w), 1, nothing), S; rtol = 1e-2)

        # `E = -c ψ w₁` of the coupled density: `ψ` counts with the largest value of `(u, ψ)`
        ψ, w₂ = profile(T(1) / 8, 4), profile(T(1) / 4, 5)
        transport = LinearTransport.problem(T = T)
        c = transport.params.c
        S = scale(transport.density, transport.params,
            (u = vcat(u, ψ), v = vcat(v, v), w = vcat(w, w₂)), 2)
        @test S isa T
        @test S ≈ c * sum(ω .* (abs.(w) .* largest(u) .+ abs.(ψ) .* largest(w)))

        # a `LagrangianDensity` of two components is read per component, at the largest value of both
        vector = VectorWave.problem(T = T)
        c² = vector.params.c^2
        S = scale(vector.density, vector.params,
            (u = vcat(u, ψ), v = vcat(v, 4 .* v), w = vcat(w, w₂)), 2)
        @test S ≈ sum(ω .* (5 .* abs.(v) .* largest(4 .* v) .+
                   c² .* (abs.(w) .+ abs.(w₂)) .* largest(w)))
    end

    @testset "the decided inputs of the energy deviation" for T in (Float64, Float32)
        unit = (zero(T), one(T))
        a = TensorBSplineAnsatz(degree = 2, ncells = (2, 20), xspan = unit, n = 3)
        x, ω = collect(space_quadrature_nodes(a)), space_quadrature_weights(a)
        wave, _, run = five_step_wave(T)
        transport = LinearTransport.problem(T = T, xspan = unit)
        c = transport.params.c
        # a pulse of amplitude 1 and an adjoint field of amplitude `A` in phase with its slope
        σ = T(1) / 10
        slope(s) = -(x .- s) ./ σ^2 .* exp.(-(x .- s) .^ 2 ./ (2 * σ^2))
        function transport_trace(s, A)
            w₁ = slope(s)
            ψ = A .* sinpi.(2 .* (x .- s))
            w₂ = 2 * T(π) * A .* cospi.(2 .* (x .- s))
            return (u = vcat(exp.(-(x .- s) .^ 2 ./ (2 * σ^2)), ψ),
                v = vcat(-c .* w₁, -c .* w₂),
                w = vcat(w₁, w₂))
        end
        wave_energy(t) = sum(ω .* (t.v .^ 2 .+ wave.params.c^2 .* t.w .^ 2)) / 2
        nq = length(x)
        transport_energy(t) = -c * sum(ω .* t.u[(nq + 1):end] .* t.w[1:nq])
        transported = [
            transport_trace(T(1) / 2, T(3) / 10), transport_trace(T(2) / 5, T(1) / 5)]
        cases = (
            (wave, run.traces, wave_energy), (transport, transported, transport_energy))
        for (problem, traces, energy) in cases
            deviation(ts) = energy_error(problem, a, ts)
            # an ordinary run has the relative deviation
            E₁, E₂ = energy(traces[1]), energy(traces[2])
            tol = 64 * eps(T)
            @test deviation(traces) isa Vector{T}
            @test deviation(traces[1:2]) ≈ [zero(T), abs((E₂ - E₁) / E₁)] atol = tol
            # a first trace that is zero everywhere: the absolute deviation
            zero_trace = map(zero, traces[1])
            from_zero = deviation([zero_trace, traces[2]])
            @test from_zero isa Vector{T}
            @test from_zero ≈ [zero(T), abs(E₂)] rtol = tol
            # the scale is that of the first trace, whatever the size of a later one
            tiny = map(f -> sqrt(eps(T)) / 10 .* f, traces[1])
            e₁ = energy(tiny)
            @test deviation([tiny, traces[2]])[2] ≈ abs((E₂ - e₁) / e₁) rtol = tol
            # one stored trace
            @test deviation(traces[1:1]) == [zero(T)]
            @test deviation(traces[1:1]) isa Vector{T}
            # a value that is not finite: not finite wherever the relative rule, which takes no
            # scale, gives such a value
            energies = zeros(T, 2)
            present(ts) = MultisymplecticIntegrators.relative_deviation(
                MultisymplecticIntegrators.step_energies!(energies, problem.density,
                problem.params, ω, ts, Val(problem.D), x))
            seen = 0
            for bad in (T(NaN), T(Inf), -T(Inf)), field in (:u, :v, :w),
                place in (1, 2),
                i in (nq ÷ 3, length(traces[1].u) - nq ÷ 3)
                broken = [map(copy, traces[1]), map(copy, traces[2])]
                getproperty(broken[place], field)[i] = bad
                d = deviation(broken)
                @test d isa Vector{T}
                @test all(isfinite.(d) .≤ isfinite.(present(broken)))
                seen += count(!isfinite, d)
            end
            @test seen > 0
        end

        # an adjoint field of amplitude 1e-3 is a genuine energy
        small = [transport_trace(T(1) / 2, T(1e-3)), transport_trace(T(2) / 5, T(2e-3))]
        E₁, E₂ = transport_energy.(small)
        d = energy_error(transport, a, small)
        @test d isa Vector{T}
        @test d[2] ≈ abs((E₂ - E₁) / E₁) rtol = 256 * eps(T)
        @test !isapprox(d[2], abs(E₂ - E₁); rtol = 1e-1)
        # an adjoint field at round-off of the pulse is none
        faint = [transport_trace(T(1) / 2, eps(T)), transport_trace(T(2) / 5, 2 * eps(T))]
        E₁, E₂ = transport_energy.(faint)
        @test !iszero(E₁)
        @test energy_error(transport, a, faint)[2] ≈ abs(E₂ - E₁) rtol = 256 * eps(T)

        # The deviation does not depend on the size of the fields: it is a difference of energies
        # over the first one, so its round-off is a multiple of `eps(T)` and not of itself.
        reference = energy_error(wave, a, run.traces)
        for factor in (T(1e8), T(1e-8))
            scaled = [map(f -> factor .* f, trace) for trace in run.traces]
            d = energy_error(wave, a, scaled)
            @test d isa Vector{T}
            @test maximum(abs, d .- reference) ≤ 64 * eps(T)
            d = energy_error(transport, a, [map(f -> factor .* f, t) for t in transported])
            @test d isa Vector{T}
            @test d ≈ energy_error(transport, a, transported) atol = 64 * eps(T)
        end
    end

    @testset "the bound of the round-off scale" for T in (Float64, Float32)
        # `64 eps(T) S` separates the two rules, and lies on the side of the absolute one.
        deviation = MultisymplecticIntegrators.relative_deviation
        scale = T(8)
        bound = 64 * eps(T) * scale
        @test deviation([bound, 3 * bound], scale) == [zero(T), 2 * bound]
        @test deviation([-bound, 3 * bound], scale) == [zero(T), 4 * bound]
        @test deviation([2 * bound, 3 * bound], scale) == [zero(T), T(1) / 2]
        @test deviation([-2 * bound, 3 * bound], scale) == [zero(T), T(5) / 2]
        # a caller that passes no scale has the absolute deviation at the entry zero alone
        @test deviation([eps(T), 3 * eps(T)]) == [zero(T), T(2)]
        @test deviation([zero(T), bound]) == [zero(T), bound]
        # a scale that is not a number leaves the relative rule
        @test deviation([bound, 3 * bound], T(NaN)) == [zero(T), T(2)]
    end

    @testset "a density whose derivatives are ForwardDiff's" for T in (Float64, Float32)
        # The gradient of the energy density nests outside the density's own duals: with
        # `L = ½kuv²` the energy density is `½kuv²`, and constant fields on the unit span have
        # `S = ½kv² u + kuv v = 3kuv²/2`. The fields are `u = 3/2` and `k = 2`.
        density = AutodiffDensity(T(2))
        problem = LagrangianPDEProblem(density; D = 1,
            ics_function = (x, p) -> (u = zeros(T, length(x), 1),
                v = zeros(T, length(x), 1), w = zeros(T, length(x), 1)),
            bcs_function = (t, p) -> nothing,
            timespan = (zero(T), one(T)), timestep = T(0.1),
            xspan = (zero(T), one(T)), xstep = T(0.1))
        a = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (zero(T), one(T)), n = 3)
        ω = space_quadrature_weights(a)
        trace(v) = (u = fill(T(3) / 2, length(ω)), v = fill(T(v), length(ω)),
            w = zeros(T, length(ω)))
        @test energy_error(problem, a, [trace(1), trace(2)]) ≈ T[0, 3]
        @test MultisymplecticIntegrators.energy_roundoff_scale(
            density, nothing, ω, trace(3), Val(1)) ≈ T(81) / 2
    end

    @testset "a custom energy_density returning a plain scalar" for T in (Float64, Float32)
        a = TensorBSplineAnsatz(degree = 2, ncells = (1, 20), xspan = (zero(T), one(T)), n = 3)
        ω = space_quadrature_weights(a)
        nq = length(ω)
        trace1 = (u = fill(one(T), nq), v = fill(T(2), nq), w = fill(T(3), nq))
        trace2 = (u = fill(one(T), 2 * nq), v = fill(T(2), 2 * nq), w = fill(T(3), 2 * nq))
        for c in (zero(T), T(3))
            density = ConstantEnergyDensity(c)
            problem = LagrangianPDEProblem(density; D = 1,
                ics_function = (x, p) -> (u = zeros(T, length(x), 1),
                    v = zeros(T, length(x), 1), w = zeros(T, length(x), 1)),
                bcs_function = (t, p) -> nothing,
                timespan = (zero(T), one(T)), timestep = T(0.1),
                xspan = (zero(T), one(T)), xstep = T(0.1))
            scale1 = @inferred MultisymplecticIntegrators.energy_roundoff_scale(
                density, nothing, ω, trace1, Val(1))
            scale2 = @inferred MultisymplecticIntegrators.energy_roundoff_scale(
                density, nothing, ω, trace2, Val(2))
            @test scale1 === zero(T)
            @test scale2 === zero(T)
            @test energy_error(problem, a, [trace1, trace1]) == zeros(T, 2)
        end
    end

    @testset "the round-off scale does not overflow before quadrature weights and threshold" for T in (
        Float64, Float32)
        # Wave with `c = 1`, `u = 0`, `v = w = big`: each partial product `|∂E/∂f| max|f| = big^2`
        # stays below `floatmax(T)`, while their unweighted sum `2 * big^2` overflows `T`.
        # On `(0, 1/4)`, both the energy and the weighted scale `S = 2 * big^2 / 4` are finite; on
        # `(0, 1)`, `S = 2 * big^2` overflows `T` while `E` and `64 eps(T) S` remain finite.
        big_val = T === Float64 ? 1e154 : 1.5f19
        @test isfinite(big_val^2)
        @test isinf(big_val^2 + big_val^2)

        params = merge(Wave.default_parameters(), (c = one(T),))
        for span_end in (T(1) / 4, one(T))
            xspan = (zero(T), span_end)
            problem = Wave.problem(T = T, params = params, xspan = xspan,
                xstep = span_end / 5)
            a = TensorBSplineAnsatz(degree = 2, ncells = (1, 5), xspan = xspan, n = 3)
            ω = space_quadrature_weights(a)
            nq = length(ω)
            t1 = (u = zeros(T, nq), v = fill(big_val, nq), w = fill(big_val, nq))
            t2 = (u = zeros(T, nq), v = fill(big_val / 2, nq), w = fill(big_val / 2, nq))

            E1 = MultisymplecticIntegrators.step_energy(
                problem.density, problem.params, ω, t1, 1, Val(1))
            @test isfinite(E1)
            S = @inferred MultisymplecticIntegrators.energy_roundoff_scale(
                problem.density, problem.params, ω, t1, Val(1))
            if span_end == T(1) / 4
                @test isfinite(S)
                @test isapprox(S, (big_val^2) / 2; rtol = 64 * eps(T))
            end

            err = energy_error(problem, a, [t1, t2])
            @test err isa Vector{T}
            @test isapprox(err, T[0, 0.75]; rtol = 64 * eps(T))
        end

        # Multi-component `LagrangianDensity` (`D = 2`) applies the weight and threshold per term
        # before summing across components.
        vparams = merge(VectorWave.default_parameters(), (c = one(T),))
        vproblem = VectorWave.problem(T = T, params = vparams,
            xspan = (zero(T), T(1) / 4), xstep = T(1) / 20)
        va = TensorBSplineAnsatz(degree = 2, ncells = (1, 5),
            xspan = (zero(T), T(1) / 4), n = 3)
        vnq = length(space_quadrature_weights(va))
        vt1 = (u = zeros(T, 2 * vnq), v = fill(big_val, 2 * vnq), w = zeros(T, 2 * vnq))
        vt2 = (u = zeros(T, 2 * vnq), v = fill(big_val / 2, 2 * vnq), w = zeros(T, 2 * vnq))
        verr = energy_error(vproblem, va, [vt1, vt2])
        @test verr isa Vector{T}
        @test isapprox(verr, T[0, 0.75]; rtol = 64 * eps(T))

        # Genuinely round-off-sized energy at large field amplitude still takes the absolute branch.
        tproblem = LinearTransport.problem(T = T, xspan = (zero(T), one(T)))
        ta = TensorBSplineAnsatz(degree = 2, ncells = (1, 5),
            xspan = (zero(T), one(T)), n = 3)
        tω = space_quadrature_weights(ta)
        tnq = length(tω)
        large = T === Float64 ? 1e150 : 1.0f18
        faint1 = (u = vcat(fill(large, tnq), fill(eps(T) * large, tnq)),
            v = zeros(T, 2 * tnq),
            w = vcat(fill(large, tnq), zeros(T, tnq)))
        faint2 = (u = vcat(fill(large, tnq), fill(2 * eps(T) * large, tnq)),
            v = zeros(T, 2 * tnq),
            w = vcat(fill(large, tnq), zeros(T, tnq)))
        E1_t = MultisymplecticIntegrators.step_energy(
            tproblem.density, tproblem.params, tω, faint1, 1, Val(2))
        E2_t = MultisymplecticIntegrators.step_energy(
            tproblem.density, tproblem.params, tω, faint2, 2, Val(2))
        @test isfinite(E1_t) && !iszero(E1_t)
        terr = energy_error(tproblem, ta, [faint1, faint2])
        @test terr isa Vector{T}
        @test isapprox(terr[2], abs(E2_t - E1_t); rtol = 256 * eps(T))
    end

    @testset "the error of a run against the exact solution" begin
        # A run built by hand: the exact solution at every stored step, and `n ε sin(πx)` added to
        # the last one. The error of that step is arithmetic — `n ε` at the node where the sine is
        # one — and the steps before it are zero, so the value comes from the closed form and not
        # from a second run of the code.
        #
        # The two-component problem's perturbation sits on component 2 alone, so a value read from
        # component 1 reports no error at all.
        function exact_run(problem, ε; component = 1)
            solution = MultisymplecticIntegrators.GeometricSolution(problem)
            nodes = collect(MultisymplecticIntegrators.xgrid(problem))
            nx = length(nodes)
            steps = MultisymplecticIntegrators.ntime(problem)
            for n in 1:steps
                t = solution.t[n]
                solution[n] = (u = problem.solutions.u(t, nodes, problem.params),
                    v = problem.solutions.v(t, nodes, problem.params),
                    w = problem.solutions.w(t, nodes, problem.params))
            end
            last = solution.t[steps]
            u = problem.solutions.u(last, nodes, problem.params)
            for j in 1:nx
                u[(component - 1) * nx + j] += eltype(u)(steps) * ε * sinpi(nodes[j])
            end
            solution[steps] = (u = u,
                v = problem.solutions.v(last, nodes, problem.params),
                w = problem.solutions.w(last, nodes, problem.params))
            return (; solution, traces = fill(nothing, steps))
        end

        for T in (Float32, Float64)
            ε = T(1) / 20
            steps = 5
            scalar = Wave.problem(
                T = T, timespan = (zero(T), T(1) / 4), timestep = T(1) / 20,
                xstep = T(1) / 20)

            err = solution_error(scalar, exact_run(scalar, ε))
            @test eltype(err) === T
            @test length(err) == steps
            @test all(iszero, err[1:(end - 1)])
            @test isapprox(err[end], T(steps) * ε; rtol = 8 * eps(T))

            vector = VectorWave.problem(T = T, timespan = (zero(T), T(1) / 4),
                timestep = T(1) / 20, xstep = T(1) / 20)
            err2 = solution_error(vector, exact_run(vector, ε; component = 2))
            @test length(err2) == steps
            @test all(iszero, err2[1:(end - 1)])
            @test isapprox(err2[end], T(steps) * ε; rtol = 8 * eps(T))

            # A problem without an exact solution has no error to report, and says so rather than
            # returning a value of its own: the matrix measures such a run against a finer one.
            base = scalar
            unsolved = LagrangianPDEProblem(base.density; D = base.D,
                ics_function = base.ics_function, bcs_function = base.bcs_function,
                timespan = base.timespan, timestep = base.timestep, xspan = base.xspan,
                xstep = base.xstep, params = base.params)
            @test unsolved.solutions === nothing
            @test solution_error(unsolved, exact_run(scalar, ε)) === nothing
            # A call outside the method's signature is a `MethodError`, and not `Base.error` printing
            # its arguments.
            @test_throws MethodError solution_error(scalar, scalar, exact_run(scalar, ε))
        end
    end

    @testset "the rotation charge of a density with and without the symmetry" begin
        # `VectorWave`'s density is a function of the components' lengths, so a rotation of the two
        # components leaves it invariant and `∫ (u₁ v₂ − u₂ v₁)` is the run's conserved quantity.
        # `LinearTransport`'s doubled field has two components and no such symmetry: its density
        # reads one component against the other's velocity and slope. Whether the charge exists is
        # decided on the density's values, so the component count is not what tells the two apart,
        # and the answer is `nothing` for a density without the symmetry and a series for the other.
        T = Float64
        span = (zero(T), T(1) / 10)
        vector = VectorWave.problem(T = T, timespan = span, timestep = T(1) / 20,
            xstep = T(1) / 20)
        transport = LinearTransport.problem(T = T, timespan = span, timestep = T(1) / 20,
            xspan = (T(-1) / 2, zero(T)), xstep = T(1) / 20)
        ansatz = TensorBSplineAnsatz(
            degree = 2, ncells = (2, 10), xspan = (zero(T), one(T)),
            n = 3)
        method = SpaceTimeGalerkin(ansatz, CoefficientRestriction())
        splined = integrate(vector, method)
        charge = noether_charge(vector, method, splined.traces)
        @test charge isa Vector{T}
        @test length(charge) == length(splined.traces)
        @test all(isfinite, charge)
        @test abs(first(charge)) > eps(T)
        # The box scheme keeps one convention for its energy and its charge: the charge of its run
        # is integrated by the midpoint rule over its boxes, so it too is a series.
        boxed = integrate(vector, BoxScheme())
        boxed_charge = noether_charge(vector, BoxScheme(), boxed.traces)
        @test boxed_charge isa Vector{T}
        @test length(boxed_charge) == length(boxed.traces)
        @test all(isfinite, boxed_charge)
        @test abs(first(boxed_charge)) > eps(T)
        # A density without the symmetry answers `nothing` under either rule, and the trace is never
        # read for it: the decision comes first.
        for problem in (
            Wave.problem(T = T, timespan = span, timestep = T(1) / 20,
            xstep = T(1) / 20),
            transport)
            @test noether_charge(problem, method, [nothing]) === nothing
            @test noether_charge(problem, BoxScheme(), [nothing]) === nothing
        end
    end

    @testset "the fixed-boundary network's space weights" begin
        # A fixed-boundary network stores its trace at the nodes of its own space rule; the rule's
        # weights sum to the span, and the rule, Gauss on each cell, integrates `x²` exactly.
        for T in (Float64, Float32), D in (1, 2)

            xspan = (T(-1) / 2, one(T))
            length_of_span = xspan[2] - xspan[1]
            for fixed in (FixedBoundaryNetwork(xspan = xspan, D = D),
                FixedBoundaryNetwork(
                nfeatures = 4, St = 4, xspan = xspan, ncells = 7, n = 3, D = D))
                fixed_weights = space_quadrature_weights(fixed)
                nodes = space_quadrature_nodes(fixed)
                @test eltype(fixed_weights) === T
                @test length(fixed_weights) == fixed.ncells * fixed.n == length(nodes)
                @test all(>(zero(T)), fixed_weights)
                @test isapprox(sum(fixed_weights), length_of_span; rtol = 8 * eps(T))
                @test isapprox(sum(fixed_weights .* nodes .^ 2),
                    (xspan[2]^3 - xspan[1]^3) / 3; rtol = 64 * eps(T))
            end
        end
    end

    @testset "the fixed-boundary network's energy error" begin
        # `Wave`'s density at `u = w = 0` is `½ v²` per component, so a trace of constant velocity
        # `c` on `[0, 1]` has the energy `½ D c²`, and two traces at `c₀` and `c₁` deviate by
        # `|c₁² − c₀²| / c₀²`; a first trace at rest has no scale, and the second's deviation is its
        # absolute energy.
        for T in (Float64, Float32), D in (1, 2)

            problem = (D == 1 ? Wave : VectorWave).problem(T = T,
                timespan = (zero(T), T(1) / 5), timestep = T(1) / 10,
                xspan = (zero(T), one(T)), xstep = T(1) / 20)
            @test problem.D == D
            c₀, c₁ = one(T), T(3) / 2
            unit = (zero(T), one(T))
            for ansatz in (FixedBoundaryNetwork(xspan = unit, D = D),
                FixedBoundaryNetwork(
                nfeatures = 4, St = 4, xspan = unit, ncells = 7, n = 3,
                D = D))
                n = D * length(space_quadrature_weights(ansatz))
                trace(c, m = n) = (u = zeros(T, m), v = fill(c, m), w = zeros(T, m))
                drift = energy_error(problem, ansatz, [trace(c₀), trace(c₁)])
                @test drift isa Vector{T}
                @test length(drift) == 2
                @test iszero(drift[1])
                @test isapprox(drift[2], abs(c₁^2 - c₀^2) / c₀^2; rtol = 64 * eps(T))
                at_rest = energy_error(problem, ansatz, [trace(zero(T)), trace(c₁)])
                @test isapprox(at_rest[2], D * c₁^2 / 2; rtol = 64 * eps(T))
                @test_throws ArgumentError energy_error(problem, ansatz, typeof(trace(c₀))[])
                @test_throws ArgumentError energy_error(problem, ansatz, [trace(c₀, n + D)])
                # the method's energy is its ansatz's
                method = SpaceTimeGalerkin(ansatz, FixedBoundary())
                @test energy_error(problem, method, [trace(c₀), trace(c₁)]) == drift
            end
        end
    end

    @testset "the rotation charge of a fixed-boundary network's two-component trace" begin
        # `u₁ = a`, `v₂ = b` and every other entry zero give `∫ (u₁ v₂ − u₂ v₁) dx = a b` on
        # `[0, 1]`, under the network's own space rule.
        for T in (Float64, Float32)
            problem = VectorWave.problem(T = T, timespan = (zero(T), T(1) / 5),
                timestep = T(1) / 10, xspan = (zero(T), one(T)), xstep = T(1) / 20)
            unit = (zero(T), one(T))
            a, b = T(3) / 4, T(-2)
            for method in (
                SpaceTimeGalerkin(FixedBoundaryNetwork(xspan = unit, D = 2), FixedBoundary()),)
                nq = length(space_quadrature_weights(ansatz(method)))
                trace = (u = vcat(fill(a, nq), zeros(T, nq)),
                    v = vcat(zeros(T, nq), fill(b, nq)),
                    w = zeros(T, 2nq))
                charge = noether_charge(problem, method, [trace])
                @test charge isa Vector{T}
                @test isapprox(only(charge), a * b; rtol = 8 * eps(T))
            end
        end
    end

    @testset "symplecticity_defect 4th-order Richardson canonical audit" begin
        for T in (Float32, Float64)
            # Symplectic Störmer-Verlet on 1-DOF and 2-DOF anharmonic oscillators with distinct ω
            for (ω, α, q0, p0) in (
                (T[0.7], T[0.35], T[0.4], T[-0.6]),
                (T[0.7, 3.0], T[0.35, 0.8], T[0.4, -0.9], T[-0.6, 1.2])
            )
                h = T(0.15)
                verlet(q, p) = begin
                    phalf = p .- (h / T(2)) .* (ω .^ 2 .* q .+ α .* q .^ 3)
                    q1 = q .+ h .* phalf
                    p1 = phalf .- (h / T(2)) .* (ω .^ 2 .* q1 .+ α .* q1 .^ 3)
                    return (q1, p1)
                end
                res = symplecticity_defect(verlet, q0, p0)
                assert_no_upcast(res, T)
                n = length(q0)
                @test size(res.DPhi) == (2n, 2n)
                @test res.defect < (T === Float64 ? T(1e-11) : T(1e-4))
                @test res.det_err < (T === Float64 ? T(1e-11) : T(1e-4))

                # Non-symplectic explicit Euler negative control (checks det_err and J sign)
                h_eul = T(0.25)
                euler(q, p) = (q .+ h_eul .* p, p .- h_eul .* (ω .^ 2 .* q))
                res_eul = symplecticity_defect(euler, q0, p0)
                assert_no_upcast(res_eul, T)
                expected_defect = maximum(h_eul^2 .* ω .^ 2)
                expected_det_err = abs(prod(one(T) .+ h_eul^2 .* ω .^ 2) - one(T))
                @test res_eul.defect > T(1e-2)
                @test isapprox(res_eul.defect, expected_defect; rtol = T === Float64 ?
                                                                       1e-8 : 1e-3)
                @test isapprox(res_eul.det_err, expected_det_err; rtol = T === Float64 ?
                                                                         1e-8 : 1e-3)
            end

            # Cubic shear map: degree 3, so 4th-order Richardson is exact at eps_fd = 1e-2
            α_shear = T(1.3)
            cubic_shear(q, p) = (q .+ p .+ α_shear .* p .^ 3, copy(p))
            q0 = T[0.4, -0.7]
            p0 = T[0.6, -1.1]
            res_shear = symplecticity_defect(cubic_shear, q0, p0; eps_fd = T(1e-2))
            assert_no_upcast(res_shear, T)
            exact_DPhi = Matrix{T}(I, 4, 4)
            exact_DPhi[1, 3] = one(T) + T(3) * α_shear * p0[1]^2
            exact_DPhi[2, 4] = one(T) + T(3) * α_shear * p0[2]^2
            @test norm(res_shear.DPhi - exact_DPhi, Inf) <
                  (T === Float64 ? T(1e-11) : T(1e-4))
            @test res_shear.defect < (T === Float64 ? T(1e-11) : T(1e-4))
            @test res_shear.det_err < (T === Float64 ? T(1e-11) : T(1e-4))

            # A step map that updates both arguments in place: symplectic Euler, linear, so the
            # stencil is exact up to round-off, with a distinct ω per degree of freedom
            h_se = T(0.15)
            ω_se = T[0.7, 3.0]
            euler_inplace!(q, p) = (p .-= h_se .* ω_se .^ 2 .* q; q .+= h_se .* p; (q, p))
            res_ip = symplecticity_defect(euler_inplace!, T[0.4, -0.7], T[0.6, -1.1])
            assert_no_upcast(res_ip, T)
            exact_se = zeros(T, 4, 4)
            for k in 1:2
                exact_se[k, k] = one(T) - h_se^2 * ω_se[k]^2
                exact_se[k, 2 + k] = h_se
                exact_se[2 + k, k] = -h_se * ω_se[k]^2
                exact_se[2 + k, 2 + k] = one(T)
            end
            tol_se = T === Float64 ? T(1e-11) : T(1e-4)
            @test norm(res_ip.DPhi - exact_se, Inf) < tol_se
            @test res_ip.defect < tol_se

            # A finite DPhi whose symplectic product overflows is refused; one power of two
            # below the overflow the exact cancellation gives defect 1.
            e_over = T === Float64 ? 600 : 70
            e_fine = T === Float64 ? 500 : 60
            for (e, overflows) in ((e_over, true), (e_fine, false))
                a = T(2)^e
                fold(q, p) = (a .* q, a .* q)
                if overflows
                    @test_throws r"^ArgumentError: symplecticity_defect: the symplectic product" symplecticity_defect(
                        fold, T[0], T[0]; eps_fd = T(0.125))
                else
                    res_fold = symplecticity_defect(fold, T[0], T[0]; eps_fd = T(0.125))
                    @test res_fold.defect == one(T)
                end
            end

            # Extreme scales 1e-8 and 1e8 on a linear symplectic rotation (checks component scaling)
            θ = T(0.73)
            cθ, sθ = cos(θ), sin(θ)
            rot_map(q, p) = (cθ .* q .+ sθ .* p, -sθ .* q .+ cθ .* p)
            exact_rot = [cθ*I(2) sθ*I(2); -sθ*I(2) cθ*I(2)]
            for scale in (T(1e-8), T(1e8))
                qs = scale .* T[1.3, -0.7]
                ps = scale .* T[-0.5, 2.1]
                res_s = symplecticity_defect(rot_map, qs, ps)
                assert_no_upcast(res_s, T)
                tol = T === Float64 ? T(1e-10) : T(1e-3)
                @test res_s.defect < tol
                @test norm(res_s.DPhi - Matrix{T}(exact_rot), Inf) < tol
            end

            # Extreme-coordinate (floatmax/4) and tiny-step (nextfloat(0)) Richardson safety
            id_map(q, p) = (copy(q), copy(p))
            res_fmax = symplecticity_defect(id_map, T[floatmax(T) / T(4)], T[zero(T)])
            assert_no_upcast(res_fmax, T)
            @test isfinite(res_fmax.defect) && res_fmax.defect ≤ 16 * eps(T)
            @test isfinite(res_fmax.det_err) && res_fmax.det_err ≤ 16 * eps(T)

            res_tiny = symplecticity_defect(
                id_map, T[zero(T)], T[zero(T)]; eps_fd = nextfloat(zero(T)))
            assert_no_upcast(res_tiny, T)
            @test isfinite(res_tiny.defect) && res_tiny.defect ≤ 16 * eps(T)
            @test isfinite(res_tiny.det_err) && res_tiny.det_err ≤ 16 * eps(T)

            # Opposite-sign near-floatmax stencil outputs (exercises overflow-safe _scaled_diff)
            scale_map(q, p) = (T(4) .* q, p ./ T(4))
            res_bigstep = symplecticity_defect(
                scale_map, T[zero(T)], T[zero(T)]; eps_fd = T(0.1) * floatmax(T))
            assert_no_upcast(res_bigstep, T)
            @test isfinite(res_bigstep.defect) && res_bigstep.defect ≤ 16 * eps(T)
            @test isfinite(res_bigstep.det_err) && res_bigstep.det_err ≤ 16 * eps(T)

            # Reciprocal block scales a and 1/a with a^2 > floatmax(T): det(DPhi) = 1, although
            # the running product of the large LU pivots overflows before the small ones enter.
            a_rs = ldexp(one(T), T === Float32 ? 70 : 600)
            A_rs = T[1 1; 1 2]
            Ainvt_rs = T[2 -1; -1 1]
            rs_map(q, p) = (a_rs .* (A_rs * q), (Ainvt_rs * p) ./ a_rs)
            res_rs = symplecticity_defect(rs_map, zeros(T, 2), zeros(T, 2); eps_fd = T(0.125))
            assert_no_upcast(res_rs, T)
            @test res_rs.defect ≤ 16 * eps(T)
            @test res_rs.det_err ≤ 16 * eps(T)
        end

        # Non-concrete and integer container promotion
        rot_id(q, p) = (q .+ p, copy(p))
        res_int = symplecticity_defect(rot_id, [1, 2], [3, 4])
        assert_no_upcast(res_int, Float64)
        @test res_int.defect < 1e-11
        res_real = symplecticity_defect(rot_id, Real[1.0f0, 2.0f0], Real[3.0f0, 4.0f0])
        assert_no_upcast(res_real, Float32)
        res_any = symplecticity_defect(rot_id, Any[1, 2.5], Any[3.0, 4])
        assert_no_upcast(res_any, Float64)

        # Guards: DimensionMismatch and anchored ArgumentError
        @test_throws r"^DimensionMismatch: symplecticity_defect: q0 has length" symplecticity_defect(
            rot_id, [1.0, 2.0], [3.0])
        @test_throws r"^ArgumentError: symplecticity_defect: .*empty" symplecticity_defect(
            rot_id, Float64[], Float64[])
        @test_throws r"^ArgumentError: symplecticity_defect: .*Bool" symplecticity_defect(
            rot_id, [true], [false])
        @test_throws r"^ArgumentError: symplecticity_defect: .*real" symplecticity_defect(
            rot_id, [1.0 + 0.0im], [2.0 + 0.0im])
        @test_throws r"^ArgumentError: symplecticity_defect: .*finite" symplecticity_defect(
            rot_id, [NaN], [1.0])
        @test_throws r"^ArgumentError: symplecticity_defect: .*finite" symplecticity_defect(
            rot_id, [1.0], [Inf])
        @test_throws r"^ArgumentError: symplecticity_defect: eps_fd" symplecticity_defect(
            rot_id, [1.0], [1.0]; eps_fd = 0.0)
        @test_throws r"^ArgumentError: symplecticity_defect: eps_fd" symplecticity_defect(
            rot_id, [1.0], [1.0]; eps_fd = -1e-3)
        @test_throws r"^ArgumentError: symplecticity_defect: eps_fd" symplecticity_defect(
            rot_id, [1.0], [1.0]; eps_fd = NaN)
        @test_throws r"^ArgumentError: symplecticity_defect: eps_fd" symplecticity_defect(
            rot_id, [1.0], [1.0]; eps_fd = true)
        # Underflow to 0f0 after conversion to Float32, and step vanishing relative to z0
        @test_throws r"^ArgumentError: symplecticity_defect: eps_fd" symplecticity_defect(
            rot_id, [1.0f0], [1.0f0]; eps_fd = 1e-46)
        @test_throws r"^ArgumentError: symplecticity_defect: finite-difference step" symplecticity_defect(
            rot_id, [1.0], [1.0]; eps_fd = nextfloat(0.0))
        @test_throws r"^DimensionMismatch: symplecticity_defect: step_map returned lengths" symplecticity_defect(
            (q, p) -> (vcat(q, q), p), [1.0], [1.0])
        @test_throws r"^ArgumentError: symplecticity_defect: .*finite" symplecticity_defect(
            (q, p) -> ([NaN], p), [1.0], [1.0])
        @test_throws r"^ArgumentError: symplecticity_defect: .*2-tuple" symplecticity_defect(
            (q, p) -> q, [1.0], [1.0])
    end

    @testset "legendre_nondegeneracy scale-safe conditioning audit" begin
        for T in (Float32, Float64)
            # Well-conditioned diagonal and rotated SPD
            D_mat = Matrix(Diagonal(T[0.7, 3.0, 5.2]))
            res = legendre_nondegeneracy(D_mat)
            assert_no_upcast((; res.smin, res.smax, res.cond), T)
            @test res.nondegenerate isa Bool
            @test res.nondegenerate
            @test isapprox(res.smin, T(0.7); rtol = 16 * eps(T))
            @test isapprox(res.smax, T(5.2); rtol = 16 * eps(T))
            @test isapprox(res.cond, T(5.2) / T(0.7); rtol = 16 * eps(T))

            # Rotated SPD matrix
            Q = Matrix(qr(T[1.0 2.0 -1.0; -0.5 1.5 2.0; 2.0 -1.0 0.5]).Q)
            M_spd = Q * D_mat * transpose(Q)
            res_spd = legendre_nondegeneracy(M_spd)
            assert_no_upcast((; res_spd.smin, res_spd.smax, res_spd.cond), T)
            @test res_spd.nondegenerate
            @test isapprox(res_spd.cond, T(5.2) / T(0.7); rtol = 32 * eps(T))

            # Rank-deficient matrix (duplicate rows/columns)
            M_sing = T[1.0 2.0 1.0; 2.0 4.0 2.0; 1.0 2.0 1.0]
            res_sing = legendre_nondegeneracy(M_sing)
            assert_no_upcast((; res_sing.smin, res_sing.smax, res_sing.cond), T)
            @test !res_sing.nondegenerate
            M_zero_row = T[1.5 0.0 0.0; 0.0 3.0 0.0; 0.0 0.0 0.0]
            res_zr = legendre_nondegeneracy(M_zero_row)
            @test !res_zr.nondegenerate
            @test isinf(res_zr.cond)

            # All-zero matrix
            res_zero = legendre_nondegeneracy(zeros(T, 3, 3))
            assert_no_upcast((; res_zero.smin, res_zero.smax, res_zero.cond), T)
            @test res_zero.smin == zero(T)
            @test res_zero.smax == zero(T)
            @test isinf(res_zero.cond)
            @test !res_zero.nondegenerate

            # Extreme scale invariance
            for c in (T(3.7e-8), T(2.9e8), sqrt(floatmax(T)), sqrt(floatmin(T)))
                res_c = legendre_nondegeneracy(c .* M_spd)
                assert_no_upcast((; res_c.smin, res_c.smax, res_c.cond), T)
                @test res_c.nondegenerate
                @test isapprox(res_c.cond, res_spd.cond; rtol = 16 * eps(T))
            end

            # 1x1 matrix and custom rtol bracketing
            res_1 = legendre_nondegeneracy(reshape(T[2.5], 1, 1))
            assert_no_upcast((; res_1.smin, res_1.smax, res_1.cond), T)
            @test res_1.nondegenerate && res_1.cond == one(T)
            M_cond100 = Matrix(Diagonal(T[0.01, 1.0]))
            @test legendre_nondegeneracy(M_cond100; rtol = T(1e-3)).nondegenerate
            @test !legendre_nondegeneracy(M_cond100; rtol = T(0.05)).nondegenerate
        end

        # Non-concrete and integer promotion
        for M in ([2 0; 0 5], Real[2.0f0 0.0f0; 0.0f0 5.0f0], Any[2 0.0; 0 5])
            res = legendre_nondegeneracy(M)
            Texp = M isa Matrix{Real} ? Float32 : Float64
            assert_no_upcast((; res.smin, res.smax, res.cond), Texp)
            @test res.nondegenerate
            @test isapprox(res.cond, Texp(2.5); rtol = 16 * eps(Texp))
        end

        # Guards
        @test_throws r"^DimensionMismatch: legendre_nondegeneracy: M must be square" legendre_nondegeneracy(
            ones(2, 3))
        @test_throws r"^ArgumentError: legendre_nondegeneracy: .*empty" legendre_nondegeneracy(
            zeros(0, 0))
        @test_throws r"^ArgumentError: legendre_nondegeneracy: .*finite" legendre_nondegeneracy(
            [1.0 NaN; 0.0 1.0])
        @test_throws r"^ArgumentError: legendre_nondegeneracy: .*finite" legendre_nondegeneracy(
            [1.0 Inf; 0.0 1.0])
        @test_throws r"^ArgumentError: legendre_nondegeneracy: .*Bool" legendre_nondegeneracy(
            [true false; false true])
        @test_throws r"^ArgumentError: legendre_nondegeneracy: .*real" legendre_nondegeneracy(
            [1.0+0im 0.0; 0.0 1.0+0im])
        @test_throws r"^ArgumentError: legendre_nondegeneracy: rtol" legendre_nondegeneracy(
            [1.0 0.0; 0.0 1.0]; rtol = -1e-6)
        @test_throws r"^ArgumentError: legendre_nondegeneracy: rtol" legendre_nondegeneracy(
            [1.0 0.0; 0.0 1.0]; rtol = NaN)
        @test_throws r"^ArgumentError: legendre_nondegeneracy: rtol" legendre_nondegeneracy(
            [1.0 0.0; 0.0 1.0]; rtol = true)
        # Element types without a dense SVD, refused before the zero-matrix branch
        for M in (ones(Float16, 1, 1), zeros(Float16, 1, 1), ones(BigFloat, 1, 1),
            ones(BigInt, 1, 1))
            @test_throws r"^ArgumentError: legendre_nondegeneracy: element type" legendre_nondegeneracy(M)
        end
    end

    @testset "saddle_inf_sup Babuska-Brezzi audit" begin
        for T in (Float32, Float64)
            # Construct analytic saddle with distinct eigenvalues on range(B') vs ker(B)
            V = Matrix(qr(T[1.0 2.0 -1.0 0.5; -0.5 1.5 2.0 -1.0;
                            2.0 -1.0 0.5 1.5; 0.3 -0.7 1.2 2.1]).Q)
            U = Matrix(qr(T[1.0 -0.5; 0.8 1.2]).Q)
            B = U * T[3.5 0.0 0.0 0.0; 0.0 1.2 0.0 0.0] * transpose(V)
            # range(B') = V[:, 1:2] has A eigenvalues (10.0, 20.0); ker(B) = V[:, 3:4] has (0.7, 2.3)
            A = V * Matrix(Diagonal(T[10.0, 20.0, 0.7, 2.3])) * transpose(V)

            res = saddle_inf_sup(A, B)
            assert_no_upcast(
                (; res.inf_sup, res.reduced_smin, res.reduced_cond,
                    res.full_smin, res.full_cond),
                T)
            @test res.m == 2 && res.n == 4 && res.rank_B == 2 && res.null_dim == 2
            @test res.surjective
            @test isapprox(res.inf_sup, T(1.2); rtol = 32 * eps(T))
            @test isapprox(res.reduced_smin, T(0.7); rtol = 32 * eps(T))
            @test isapprox(res.reduced_cond, T(2.3) / T(0.7); rtol = 64 * eps(T))
            @test isfinite(res.full_smin) && res.full_smin > zero(T)
            @test isfinite(res.full_cond) && res.full_cond > one(T)

            # Over-constrained (m > n)
            B_over = T[1.0 0.0; 0.0 1.0; 1.0 1.0; 2.0 -1.0]
            A_small = Matrix(Diagonal(T[1.5, 2.5]))
            res_over = saddle_inf_sup(A_small, B_over)
            assert_no_upcast(
                (; res_over.inf_sup, res_over.reduced_smin, res_over.reduced_cond,
                    res_over.full_smin, res_over.full_cond),
                T)
            @test res_over.m == 4 && res_over.n == 2
            @test !res_over.surjective
            @test res_over.inf_sup == zero(T)
            # ker(B') is nontrivial, so the full operator is singular
            @test res_over.full_smin == zero(T) && res_over.full_cond == T(Inf)
            @test res_over.rank_B == 2 && res_over.null_dim == 0
            # Tall rank-deficient B: ker(B) = span([1, -1]) comes from the thin SVD's V
            res_tdef = saddle_inf_sup(A_small, T[1 1; 2 2; 3 3])
            @test res_tdef.rank_B == 1 && res_tdef.null_dim == 1
            @test isapprox(res_tdef.reduced_smin, T(2); rtol = 16 * eps(T))
            @test res_tdef.full_smin == zero(T) && res_tdef.full_cond == T(Inf)

            # Rank-deficient B (m <= n, rank_B < m)
            B_def = vcat(B[1:1, :], T(2.0) .* B[1:1, :])
            res_def = saddle_inf_sup(A, B_def)
            @test res_def.rank_B == 1 && !res_def.surjective && res_def.null_dim == 3

            # Fully constrained (m == n, null_dim == 0)
            B_full = Matrix(Diagonal(T[1.5, 2.5, 3.5, 4.5]))
            res_full = saddle_inf_sup(A, B_full)
            assert_no_upcast(
                (; res_full.inf_sup, res_full.reduced_smin, res_full.reduced_cond,
                    res_full.full_smin, res_full.full_cond),
                T)
            @test res_full.null_dim == 0 && res_full.surjective
            @test isnan(res_full.reduced_smin) && isinf(res_full.reduced_cond)

            # Unconstrained (m == 0)
            B_empty = zeros(T, 0, 4)
            res_unc = saddle_inf_sup(A, B_empty)
            assert_no_upcast(
                (; res_unc.inf_sup, res_unc.reduced_smin, res_unc.reduced_cond,
                    res_unc.full_smin, res_unc.full_cond),
                T)
            @test res_unc.m == 0 && res_unc.rank_B == 0 && res_unc.surjective
            @test isinf(res_unc.inf_sup) && res_unc.inf_sup > zero(T)
            @test res_unc.null_dim == 4
            @test isapprox(res_unc.reduced_smin, res_unc.full_smin; rtol = 16 * eps(T))
            @test isapprox(res_unc.reduced_cond, res_unc.full_cond; rtol = 16 * eps(T))

            # Scale invariance of rank_B at small B and large A
            res_scaled = saddle_inf_sup(T(2.9e8) .* A, T(3.7e-8) .* B)
            @test res_scaled.rank_B == 2 && res_scaled.surjective
            res_scaled_rtol = saddle_inf_sup(A, T(3.7e-8) .* B; rtol = T(1e-6))
            @test res_scaled_rtol.rank_B == 2 && res_scaled_rtol.surjective

            # Extreme large A (0.8 * floatmax) and zero A on ker(B)
            f_huge = T(0.8) * floatmax(T)
            A_huge = T[f_huge -f_huge 0 0; -f_huge f_huge 0 0; 0 0 f_huge 0; 0 0 0 f_huge]
            B_huge = T[1 1 0 0]
            res_huge = saddle_inf_sup(A_huge, B_huge)
            assert_no_upcast(
                (; res_huge.inf_sup, res_huge.reduced_smin, res_huge.reduced_cond,
                    res_huge.full_smin, res_huge.full_cond),
                T)
            @test isfinite(res_huge.reduced_smin)
            @test isfinite(res_huge.reduced_cond)
            @test isapprox(res_huge.reduced_cond, T(2); rtol = 16 * eps(T))

            res_zeroA = saddle_inf_sup(zeros(T, 4, 4), B_huge)
            @test res_zeroA.reduced_smin == zero(T) && isinf(res_zeroA.reduced_cond)

            # Disparate scales between range(B') and ker(B) (support-restricted scaling)
            big_s = T === Float32 ? 1.0f25 : 1e200
            small_s = T === Float32 ? 1.0f-25 : 1e-200
            A_disp = Matrix(Diagonal(T[big_s, small_s, T(2) * small_s]))
            B_unit = T[one(T) zero(T) zero(T)]
            res_disp = saddle_inf_sup(A_disp, B_unit)
            assert_no_upcast(
                (; res_disp.inf_sup, res_disp.reduced_smin, res_disp.reduced_cond,
                    res_disp.full_smin, res_disp.full_cond),
                T)
            @test isapprox(res_disp.reduced_smin, small_s; rtol = 16 * eps(T))
            @test isapprox(res_disp.reduced_cond, T(2); rtol = 16 * eps(T))

            # Non-power-of-2 disparate scales and extreme-scale sweep on ker(B)
            A_np2 = Matrix(Diagonal(T[T(2.7e8), T(1.3e-8), T(3.1e-8)]))
            res_np2 = saddle_inf_sup(A_np2, B_unit)
            assert_no_upcast(
                (; res_np2.inf_sup, res_np2.reduced_smin, res_np2.reduced_cond,
                    res_np2.full_smin, res_np2.full_cond),
                T)
            @test isapprox(res_np2.reduced_smin, T(1.3e-8); rtol = 16 * eps(T))
            @test isapprox(res_np2.reduced_cond, T(3.1e-8) / T(1.3e-8); rtol = 16 * eps(T))

            for s in (nextfloat(zero(T)), floatmin(T), T(1.3e-8), T(2.7e8))
                s2 = T(2.7) * s
                A_ext = Matrix(Diagonal(T[T(0.8) * floatmax(T), s, s2]))
                res_ext = saddle_inf_sup(A_ext, B_unit)
                assert_no_upcast(
                    (; res_ext.inf_sup, res_ext.reduced_smin, res_ext.reduced_cond,
                        res_ext.full_smin, res_ext.full_cond),
                    T)
                @test isapprox(res_ext.reduced_smin, s; rtol = 16 * eps(T))
                @test isapprox(res_ext.reduced_cond, s2 / s; rtol = 16 * eps(T))
            end

            # Zero on ker(B) with huge nonzero entry on range(B')
            A_zker = Matrix(Diagonal(T[T(1.3e20), zero(T), zero(T)]))
            res_zker = saddle_inf_sup(A_zker, B_unit)
            assert_no_upcast(
                (; res_zker.inf_sup, res_zker.reduced_smin, res_zker.reduced_cond,
                    res_zker.full_smin, res_zker.full_cond),
                T)
            @test res_zker.reduced_smin == zero(T) && isinf(res_zker.reduced_cond)

            # 1x1 saddle (m = 0 and m = 1)
            A_1 = reshape(T[2.5], 1, 1)
            res_1_m0 = saddle_inf_sup(A_1, zeros(T, 0, 1))
            assert_no_upcast(
                (; res_1_m0.inf_sup, res_1_m0.reduced_smin, res_1_m0.reduced_cond,
                    res_1_m0.full_smin, res_1_m0.full_cond),
                T)
            @test res_1_m0.m == 0 && res_1_m0.n == 1 && res_1_m0.surjective &&
                  isinf(res_1_m0.inf_sup) && res_1_m0.null_dim == 1
            @test isapprox(res_1_m0.reduced_smin, T(2.5); rtol = 16 * eps(T))
            @test isapprox(res_1_m0.reduced_cond, one(T); rtol = 16 * eps(T))

            res_1_m1 = saddle_inf_sup(A_1, reshape(T[1.7], 1, 1))
            assert_no_upcast(
                (; res_1_m1.inf_sup, res_1_m1.reduced_smin, res_1_m1.reduced_cond,
                    res_1_m1.full_smin, res_1_m1.full_cond),
                T)
            @test res_1_m1.m == 1 && res_1_m1.n == 1 && res_1_m1.surjective &&
                  res_1_m1.null_dim == 0
            @test isapprox(res_1_m1.inf_sup, T(1.7); rtol = 16 * eps(T))
            @test isnan(res_1_m1.reduced_smin) && isinf(res_1_m1.reduced_cond)
        end

        # Non-concrete and integer inputs
        res_int = saddle_inf_sup([2 0; 0 3], [1 0])
        assert_no_upcast(
            (; res_int.inf_sup, res_int.reduced_smin, res_int.reduced_cond,
                res_int.full_smin, res_int.full_cond),
            Float64)
        @test res_int.surjective &&
              isapprox(res_int.reduced_smin, 3.0; rtol = 16 * eps(Float64))
        res_real = saddle_inf_sup(Real[2.0f0 0.0f0; 0.0f0 3.0f0], Real[1.0f0 0.0f0])
        assert_no_upcast(
            (; res_real.inf_sup, res_real.reduced_smin, res_real.reduced_cond,
                res_real.full_smin, res_real.full_cond),
            Float32)
        res_any = saddle_inf_sup(Any[2 0; 0 3.0], Any[1 0])
        assert_no_upcast(
            (; res_any.inf_sup, res_any.reduced_smin, res_any.reduced_cond,
                res_any.full_smin, res_any.full_cond),
            Float64)

        # Guards
        @test_throws r"^DimensionMismatch: saddle_inf_sup: A must be square" saddle_inf_sup(
            ones(2, 3), ones(1, 3))
        @test_throws r"^DimensionMismatch: saddle_inf_sup: B has" saddle_inf_sup(
            ones(3, 3), ones(1, 2))
        @test_throws r"^ArgumentError: saddle_inf_sup: .*empty" saddle_inf_sup(
            zeros(0, 0), zeros(0, 0))
        @test_throws r"^ArgumentError: saddle_inf_sup: .*finite" saddle_inf_sup(
            [1.0 NaN; 0.0 1.0], [1.0 0.0])
        @test_throws r"^ArgumentError: saddle_inf_sup: .*finite" saddle_inf_sup(
            [1.0 0.0; 0.0 1.0], [1.0 Inf])
        @test_throws r"^ArgumentError: saddle_inf_sup: .*Bool" saddle_inf_sup(
            [true false; false true], [1.0 0.0])
        @test_throws r"^ArgumentError: saddle_inf_sup: .*real" saddle_inf_sup(
            [1.0 0.0; 0.0 1.0], [1.0+0im 0.0])
        @test_throws r"^ArgumentError: saddle_inf_sup: rtol" saddle_inf_sup(
            [1.0 0.0; 0.0 1.0], [1.0 0.0]; rtol = -1e-5)
        @test_throws r"^ArgumentError: saddle_inf_sup: element type Float16" saddle_inf_sup(
            Float16[2 0; 0 3], Float16[1 1])
        @test_throws r"^ArgumentError: saddle_inf_sup: element type BigFloat" saddle_inf_sup(
            [2.0 0.0; 0.0 3.0], BigFloat[1 1])
    end

    @testset "normal_manifold_residual reference-free curvature-aware projection" begin
        for T in (Float32, Float64)
            w = T[0.3, 1.7, 4.2, 0.8, 2.5]
            J_u = T[1.0 0.2; -0.5 1.3; 0.7 -0.8; 1.2 0.6; -0.4 0.9]
            c_tan = T[1.3, -0.7]
            a_tan = J_u * c_tan
            z = zeros(T, 5)

            # (a) Purely tangent acceleration
            res_tan = normal_manifold_residual(a_tan, z, J_u, w)
            assert_no_upcast((; res_tan.residual, res_tan.numerator, res_tan.denominator), T)
            @test res_tan.rank == 2 && res_tan.relative
            @test res_tan.residual ≤ 16 * eps(T)

            # (b) Exact L2_w-orthogonal component (distinguishes weighted from unweighted projection)
            F_orth = svd(transpose(Diagonal(w) * J_u); full = true)
            r_perp = F_orth.V[:, 3] .* T(1.5)
            # Confirm r_perp is w-orthogonal to J_u but not Euclidean-orthogonal
            @test norm(transpose(J_u) * (w .* r_perp)) ≤ 32 * eps(T)
            @test norm(transpose(J_u) * r_perp) > T(0.1)
            a_pde = a_tan .+ r_perp
            norm_w(x) = sqrt(sum(w .* x .^ 2))
            expected_num = norm_w(r_perp)
            expected_den = norm_w(a_pde)
            res_orth = normal_manifold_residual(a_pde, z, J_u, w)
            assert_no_upcast(
                (;
                    res_orth.residual, res_orth.numerator, res_orth.denominator), T)
            @test res_orth.relative && res_orth.rank == 2
            @test isapprox(res_orth.numerator, expected_num; rtol = 16 * eps(T))
            @test isapprox(res_orth.denominator, expected_den; rtol = 16 * eps(T))
            @test isapprox(res_orth.residual, expected_num / expected_den; rtol = 16 *
                                                                                  eps(T))

            # (c) Curvature cancellation: a_pde - a_curv ∈ col(J_u), plus exact a_pde == a_curv
            res_curv = normal_manifold_residual(a_pde, r_perp, J_u, w)
            assert_no_upcast(
                (;
                    res_curv.residual, res_curv.numerator, res_curv.denominator), T)
            @test res_curv.relative
            @test res_curv.residual ≤ 16 * eps(T)
            @test isapprox(res_curv.denominator, expected_den; rtol = 16 * eps(T))
            res_eq = normal_manifold_residual(a_pde, a_pde, J_u, w)
            assert_no_upcast((; res_eq.residual, res_eq.numerator, res_eq.denominator), T)
            @test res_eq.relative && res_eq.residual == zero(T) &&
                  res_eq.numerator == zero(T)

            # (d) Rank-deficient J_u
            J_def = hcat(J_u, T(0.5) .* J_u[:, 1] .- T(1.2) .* J_u[:, 2])
            res_def = normal_manifold_residual(a_pde, z, J_def, w)
            @test res_def.rank == 2
            @test isapprox(res_def.residual, expected_num / expected_den; rtol = 16 *
                                                                                 eps(T))

            # (e) Zero a_pde fallback
            res_zz = normal_manifold_residual(z, z, J_u, w)
            assert_no_upcast((; res_zz.residual, res_zz.numerator, res_zz.denominator), T)
            @test !res_zz.relative && res_zz.residual == zero(T) &&
                  res_zz.numerator == zero(T) &&
                  res_zz.denominator == zero(T)
            res_zc = normal_manifold_residual(z, r_perp, J_u, w)
            @test !res_zc.relative && res_zc.denominator == zero(T)
            @test isapprox(res_zc.residual, expected_num; rtol = 16 * eps(T))
            @test res_zc.residual == res_zc.numerator

            # (f) Scale invariance under (a_pde, a_curv) -> c * (...) and weights -> c * weights
            for c in (T(3.7e-8), T(2.9e8))
                res_sa = normal_manifold_residual(c .* a_pde, c .* z, J_u, w)
                @test isapprox(res_sa.residual, res_orth.residual; rtol = 32 * eps(T))
                res_sw = normal_manifold_residual(a_pde, z, J_u, c .* w)
                @test isapprox(res_sw.residual, res_orth.residual; rtol = 32 * eps(T))
            end

            # (f') The difference is taken before the weight: a one-ulp gap survives a weight
            # whose rounded products of the two accelerations coincide
            for wk in (T(2), T(0.3))
                res_ulp = normal_manifold_residual(
                    T[nextfloat(T(1.5))], T[1.5], zeros(T, 1, 1), T[wk])
                @test res_ulp.rank == 0
                @test isapprox(res_ulp.numerator, sqrt(wk) * eps(T(1.5)); rtol = 8 * eps(T))
            end

            # (g) Extreme weight span (> floatmax(T)), near-floatmax projection, and opposite-sign ap - ac
            w_span = T === Float32 ? Float32[1.0f20, 1.0f-26] : Float64[1e200, 1e-200]
            res_span = normal_manifold_residual(
                T[0, 1], T[0, 0], reshape(T[1, 0], 2, 1), w_span)
            assert_no_upcast(
                (; res_span.residual, res_span.numerator, res_span.denominator), T)
            @test res_span.relative
            @test isapprox(res_span.residual, one(T); rtol = 16 * eps(T))

            # Near-floatmax tangent vector (avoids U' * v overflow)
            N_big = 100
            v_big = fill(T(0.2) * floatmax(T), N_big)
            res_big_tan = normal_manifold_residual(
                v_big, zeros(T, N_big), ones(T, N_big, 1), ones(T, N_big))
            assert_no_upcast(
                (; res_big_tan.residual, res_big_tan.numerator, res_big_tan.denominator), T)
            @test isfinite(res_big_tan.residual) && res_big_tan.residual ≤ 16 * eps(T)

            # Opposite-sign near-floatmax ap and ac (avoids ap - ac overflow before scaling)
            ap_opp = T[-T(0.6) * floatmax(T), zero(T)]
            ac_opp = T[T(0.6) * floatmax(T), zero(T)]
            J_opp = reshape(T[zero(T), one(T)], 2, 1)
            for w_opp in (T[T(1e-10), one(T)], T[one(T), one(T)])
                res_opp = normal_manifold_residual(ap_opp, ac_opp, J_opp, w_opp)
                assert_no_upcast(
                    (; res_opp.residual, res_opp.numerator, res_opp.denominator), T)
                @test isfinite(res_opp.residual)
                @test isapprox(res_opp.residual, T(2); rtol = 16 * eps(T))
            end

            # Second projection pass on large cancellation. v = a_pde - a_curv = s * 1 + u_alt is
            # exact, r_perp = u_alt, and the residual is 1. A computed r̂ = r_perp + e with
            # ‖e‖ ≤ eps(T) * ‖v‖ moves ‖r̂‖ / ‖r_perp‖ by at most eps(T) * κ, κ = ‖v‖ / ‖r_perp‖ =
            # sqrt(s^2 + 1). With one pass, the tangent leakage of ⟨1, v⟩ grows with N and exceeds
            # that bound at these N.
            N_reorth = T === Float32 ? 1000 : 500
            tan_scale = T === Float32 ? ldexp(1.0f0, 21) : ldexp(1.0, 49)
            u_alt = T[isodd(i) ? one(T) : -one(T) for i in 1:N_reorth]
            res_reorth = normal_manifold_residual(
                u_alt, fill(-tan_scale, N_reorth), ones(T, N_reorth, 1), ones(T, N_reorth))
            assert_no_upcast(
                (; res_reorth.residual, res_reorth.numerator, res_reorth.denominator), T)
            κ_reorth = sqrt(tan_scale^2 + one(T))
            @test isapprox(res_reorth.residual, one(T); rtol = eps(T) * κ_reorth)

            # A subnormal normal component over a denominator above one: the quotient keeps its
            # value 1/4 instead of rounding to zero before the exponents are restored.
            k_sub = exponent(nextfloat(zero(T)))
            k_a = T === Float32 ? -104 : -1000
            a_sn = ldexp(one(T), k_a)
            ap_sn = [zero(T); fill(a_sn, 16)]
            ac_sn = [-ldexp(one(T), k_a - 1 - k_sub); zero(T); fill(a_sn, 15)]
            J_sn = zeros(T, 17, 1)
            J_sn[1, 1] = one(T)
            res_sn = normal_manifold_residual(ap_sn, ac_sn, J_sn, ones(T, 17))
            assert_no_upcast((; res_sn.residual, res_sn.numerator, res_sn.denominator), T)
            @test res_sn.rank == 1 && res_sn.relative
            @test isapprox(res_sn.numerator, a_sn; rtol = 8 * eps(T))
            @test isapprox(res_sn.denominator, 4 * a_sn; rtol = 8 * eps(T))
            @test isapprox(res_sn.residual, T(0.25); rtol = 8 * eps(T))

            # Zero Jacobian J_u returns rank 0 and full weighted norm
            res_zJ = normal_manifold_residual(a_pde, z, zeros(T, 5, 2), w)
            assert_no_upcast((; res_zJ.residual, res_zJ.numerator, res_zJ.denominator), T)
            @test res_zJ.rank == 0 && res_zJ.relative
            @test isapprox(res_zJ.residual, one(T); rtol = 16 * eps(T))

            # Weighted disparate-scale ap/ac without unweighted underflow
            ap_wu = T === Float32 ? Float32[0.0f0, 1.0f-18] : Float64[0.0, 1e-130]
            ac_wu = T === Float32 ? Float32[1.0f36, 0.0f0] : Float64[1e200, 0.0]
            w_wu = T === Float32 ? Float32[1.0f-36, 1.0f36] : Float64[1e-308, 1e308]
            exp_wu = T === Float32 ? 1.0f0 : 1e24
            res_wu = normal_manifold_residual(
                ap_wu, ac_wu, reshape(T[one(T), zero(T)], 2, 1), w_wu)
            assert_no_upcast((; res_wu.residual, res_wu.numerator, res_wu.denominator), T)
            @test res_wu.relative
            @test isapprox(res_wu.denominator, exp_wu; rtol = 16 * eps(T))
            @test isapprox(res_wu.numerator, exp_wu; rtol = 16 * eps(T))
            @test isapprox(res_wu.numerator, res_wu.denominator; rtol = 16 * eps(T))
            @test isapprox(res_wu.residual, one(T); rtol = 16 * eps(T))

            # Weighted disparate-scale Jacobian columns without unweighted underflow
            w_ju = T[nextfloat(zero(T)), floatmax(T)]
            J_ju = T === Float32 ?
                   Float32[ldexp(1.0f0, 127) 0.0f0; 0.0f0 ldexp(1.0f0, -23)] :
                   Float64[ldexp(1.0, 1023) 0.0; 0.0 ldexp(1.0, -52)]
            res_ju = normal_manifold_residual(
                T[zero(T), one(T)], T[zero(T), zero(T)], J_ju, w_ju)
            assert_no_upcast((; res_ju.residual, res_ju.numerator, res_ju.denominator), T)
            @test res_ju.rank == 2
            @test res_ju.residual ≤ 16 * eps(T)

            # Non-power-of-2 disparate weighted probe
            ap_np2 = T[zero(T), T(1.3e-8)]
            ac_np2 = T[T(2.7e8), zero(T)]
            J_np2 = reshape(T[T(3.1), zero(T)], 2, 1)
            w_np2 = T[T(1.7e-16), T(2.3e16)]
            res_np2 = normal_manifold_residual(ap_np2, ac_np2, J_np2, w_np2)
            assert_no_upcast(
                (; res_np2.residual, res_np2.numerator, res_np2.denominator), T)
            @test res_np2.relative
            @test isapprox(res_np2.residual, one(T); rtol = 16 * eps(T))
            @test isapprox(res_np2.numerator, sqrt(T(2.3e16)) * T(1.3e-8); rtol = 16 *
                                                                                  eps(T))

            # Exact cancellation on a subnormal index must not pollute the residual exponent
            ap_sub = T === Float32 ? Float32[nextfloat(0.0f0), 1.0f-30] :
                     Float64[nextfloat(0.0), 1e-200]
            ac_sub = T === Float32 ? Float32[nextfloat(0.0f0), 0.0f0] :
                     Float64[nextfloat(0.0), 0.0]
            w_sub = T === Float32 ? Float32[nextfloat(0.0f0), 1.0f-36] :
                    Float64[nextfloat(0.0), 1e-300]
            res_sub = normal_manifold_residual(
                ap_sub, ac_sub, reshape(T[one(T), zero(T)], 2, 1), w_sub)
            assert_no_upcast(
                (; res_sub.residual, res_sub.numerator, res_sub.denominator), T)
            @test res_sub.relative
            @test isapprox(res_sub.residual, one(T); rtol = 16 * eps(T))

            # 1-element (N = 1, p = 1) tangent and zero-ap extreme-scale sweep
            for s in (nextfloat(zero(T)), floatmin(T), T(1.3e-8), T(1.3e8),
                floatmax(T) / T(4))
                res_1t = normal_manifold_residual(
                    T[s], T[zero(T)], reshape(T[s], 1, 1), T[s])
                assert_no_upcast(
                    (; res_1t.residual, res_1t.numerator, res_1t.denominator), T)
                @test res_1t.relative && res_1t.rank == 1
                @test res_1t.residual ≤ 16 * eps(T)

                res_1z = normal_manifold_residual(
                    T[zero(T)], T[s], reshape(T[zero(T)], 1, 1), T[s])
                assert_no_upcast(
                    (; res_1z.residual, res_1z.numerator, res_1z.denominator), T)
                @test !res_1z.relative && res_1z.rank == 0 &&
                      res_1z.denominator == zero(T)
                @test res_1z.residual == res_1z.numerator
            end
        end

        # Non-concrete and integer inputs
        res_int = normal_manifold_residual([1, 2, 3], [0, 0, 0], [1 0; 2 1; 3 0], [1, 2, 1])
        assert_no_upcast((; res_int.residual, res_int.numerator, res_int.denominator), Float64)
        @test res_int.residual ≤ 16 * eps(Float64)
        res_real = normal_manifold_residual(
            Real[1.0f0, 2.0f0], Real[0.0f0, 0.0f0], Real[1.0f0; 2.0f0;;], Real[1.0f0, 2.0f0])
        assert_no_upcast((; res_real.residual, res_real.numerator, res_real.denominator), Float32)
        res_any = normal_manifold_residual(Any[1, 2.0], Any[0, 0], Any[1; 2;;], Any[1, 2])
        assert_no_upcast((; res_any.residual, res_any.numerator, res_any.denominator), Float64)

        # Guards (including non-positive weights)
        J2 = [1.0 0.0; 0.0 1.0; 1.0 1.0]
        @test_throws r"^DimensionMismatch: normal_manifold_residual: a_curv has length" normal_manifold_residual(
            [1.0, 2.0], [0.0, 0.0, 0.0], J2, [1.0, 1.0, 1.0])
        @test_throws r"^DimensionMismatch: normal_manifold_residual: J_u has" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], ones(2, 2), [1.0, 1.0, 1.0])
        @test_throws r"^DimensionMismatch: normal_manifold_residual: weights has length" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*empty" normal_manifold_residual(
            Float64[], Float64[], zeros(0, 2), Float64[])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*empty" normal_manifold_residual(
            [1.0, 2.0], [0.0, 0.0], zeros(2, 0), [1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: weights" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, 0.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: weights" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, -0.5, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: weights" normal_manifold_residual(
            Float32[1, 2], Float32[0, 0], Float32[1; 2;;], Float32[1.0f0, -0.0f0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*finite" normal_manifold_residual(
            [NaN, 1.0, 2.0], [0.0, 0.0, 0.0], J2, [1.0, 1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*finite" normal_manifold_residual(
            [1.0, 2.0, 3.0], [Inf, 0.0, 0.0], J2, [1.0, 1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*finite" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, Inf, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*Bool" normal_manifold_residual(
            [true, false, true], [0.0, 0.0, 0.0], J2, [1.0, 1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: .*real" normal_manifold_residual(
            [1.0+0im, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, 1.0, 1.0])
        @test_throws r"^ArgumentError: normal_manifold_residual: rtol" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, [1.0, 1.0, 1.0]; rtol = -1e-4)
        @test_throws r"^ArgumentError: normal_manifold_residual: element type Float16" normal_manifold_residual(
            Float16[1, 2, 3], Float16[0, 0, 0], Float16.(J2), Float16[1, 1, 1])
        @test_throws r"^ArgumentError: normal_manifold_residual: element type BigFloat" normal_manifold_residual(
            [1.0, 2.0, 3.0], [0.0, 0.0, 0.0], J2, BigFloat[1, 1, 1])
    end

    @testset "caustic_margin generating-function Jacobian audit" begin
        for T in (Float32, Float64)
            # (a) Free particle H_G = diag(0, 1)
            res_free = caustic_margin(Matrix(Diagonal(T[0, 1])), T(0.7))
            assert_no_upcast((; res_free.det_margin, res_free.min_real_eig, res_free.smin), T)
            @test res_free.caustic_free isa Bool
            @test isapprox(res_free.det_margin, one(T); rtol = 16 * eps(T))
            @test isapprox(res_free.min_real_eig, one(T); rtol = 16 * eps(T))
            @test res_free.caustic_free

            # (b) Harmonic oscillator H_G = diag(ω^2, 1)
            ω = T(1.7)
            h = T(0.8)
            res_harm = caustic_margin(Matrix(Diagonal(T[ω ^ 2, 1])), h)
            assert_no_upcast((; res_harm.det_margin, res_harm.min_real_eig, res_harm.smin), T)
            @test isapprox(res_harm.det_margin, one(T) + (h * ω / T(2))^2; rtol = 16 *
                                                                                  eps(T))
            @test isapprox(res_harm.min_real_eig, one(T); rtol = 16 * eps(T))
            @test res_harm.caustic_free

            # (c) Inverted saddle H_G = diag(-κ, 1) with κ = 2.0
            H_inv = Matrix(Diagonal(T[-2, 1]))
            res_below = caustic_margin(H_inv, T(0.5))
            @test isapprox(res_below.det_margin, T(0.875); rtol = 16 * eps(T))
            @test res_below.caustic_free

            # At the transition: H_G = [0 1; 1 0] with h = 2 gives M_c = diag(0, 2) exactly.
            res_at = caustic_margin(T[0 1; 1 0], T(2))
            @test res_at.det_margin == zero(T)
            @test res_at.min_real_eig == zero(T)
            @test !res_at.caustic_free

            # (c') A nonsingular M_c whose determinant underflows: 21 pairs of eigenvalues
            # 1 - c and 1 + c, c = prevfloat(1), give det(M_c) below floatmin(T) in both
            # precisions, yet every eigenvalue is positive.
            c = prevfloat(one(T))
            nd = 21
            H_uf = zeros(T, 2nd, 2nd)
            H_uf[1:nd, (nd + 1):(2nd)] = c * I(nd)
            H_uf[(nd + 1):(2nd), 1:nd] = c * I(nd)
            res_uf = caustic_margin(H_uf, T(2))
            @test res_uf.det_margin == zero(T)
            @test isapprox(res_uf.min_real_eig, one(T) - c; rtol = 16 * eps(T))
            @test res_uf.caustic_free
            # The same block structure with c = 1 is singular and stays flagged.
            H_sing = zeros(T, 2nd, 2nd)
            H_sing[1:nd, (nd + 1):(2nd)] = I(nd)
            H_sing[(nd + 1):(2nd), 1:nd] = I(nd)
            @test !caustic_margin(H_sing, T(2)).caustic_free
            # n_s small pairs, whose running pivot product underflows, then one pair 1 ∓ b: the
            # determinant (1 - c^2)^n_s * (1 - b^2) is representable and keeps its magnitude.
            # Each of the 2 * n_s + 2 entries and pivot products rounds once.
            n_s, k_b = T === Float32 ? (7, 60) : (21, 100)
            b_rs = ldexp(one(T), k_b)
            cs_rs = [fill(c, n_s); b_rs]
            H_rs = zeros(T, 2n_s + 2, 2n_s + 2)
            for i in 1:(n_s + 1)
                H_rs[i, n_s + 1 + i] = cs_rs[i]
                H_rs[n_s + 1 + i, i] = cs_rs[i]
            end
            res_rs = caustic_margin(H_rs, T(2))
            det_rs = T((1 - big(c)^2)^n_s * (1 - big(b_rs)^2))
            @test isapprox(res_rs.det_margin, det_rs; rtol = 2 * (2n_s + 2) * eps(T))
            @test isapprox(res_rs.min_real_eig, one(T) - b_rs; rtol = 16 * eps(T))
            @test !res_rs.caustic_free

            # A subnormal step h = prevfloat(floatmin(T)) with H_G = [0 x; x 0], x = 2^emax(T):
            # M_c = diag(eps(T), 2 - eps(T)) exactly, although h / 2 alone rounds up.
            h_sn = prevfloat(floatmin(T))
            x_sn = ldexp(one(T), exponent(floatmax(T)))
            res_hsn = caustic_margin(T[0 x_sn; x_sn 0], h_sn)
            assert_no_upcast((; res_hsn.det_margin, res_hsn.min_real_eig, res_hsn.smin), T)
            @test isapprox(res_hsn.min_real_eig, eps(T); rtol = 8 * eps(T))
            @test isapprox(res_hsn.det_margin, eps(T) * (2 - eps(T)); rtol = 8 * eps(T))
            @test res_hsn.caustic_free

            res_past = caustic_margin(H_inv, T(2.0))
            @test isapprox(res_past.det_margin, -one(T); rtol = 16 * eps(T))
            @test res_past.min_real_eig < zero(T)
            @test !res_past.caustic_free

            # (d) 2D2V double inverted mode: det_margin > 0 yet min_real_eig < 0
            H_2d = Matrix(Diagonal(T[-2, -2, 1, 1]))
            res_2d = caustic_margin(H_2d, T(2.0))
            assert_no_upcast((; res_2d.det_margin, res_2d.min_real_eig, res_2d.smin), T)
            @test res_2d.det_margin > zero(T)
            @test isapprox(res_2d.det_margin, one(T); rtol = 32 * eps(T))
            @test res_2d.min_real_eig < zero(T)
            @test !res_2d.caustic_free
        end

        # Non-concrete and integer promotion
        for H in ([0 0; 0 1], Real[0.0f0 0.0f0; 0.0f0 1.0f0], Any[0 0; 0 1.0])
            res = caustic_margin(H, 0.5)
            Texp = H isa Matrix{Real} ? Float32 : Float64
            assert_no_upcast((; res.det_margin, res.min_real_eig, res.smin), Texp)
            @test res.caustic_free
        end

        # Guards
        @test_throws r"^DimensionMismatch: caustic_margin: H_G must be square" caustic_margin(
            ones(2, 4), 0.5)
        @test_throws r"^ArgumentError: caustic_margin: .*empty" caustic_margin(zeros(0, 0), 0.5)
        @test_throws r"^ArgumentError: caustic_margin: .*even" caustic_margin(ones(3, 3), 0.5)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), 0.0)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), -0.5)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), NaN)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), Inf)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), true)
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(ones(2, 2), 1.0 +
                                                                                     0.0im)
        # Underflow to 0f0 in Float32
        @test_throws r"^ArgumentError: caustic_margin: h" caustic_margin(
            Matrix(Diagonal(Float32[1, 1])), 1e-46)
        @test_throws r"^ArgumentError: caustic_margin: .*finite" caustic_margin(
            [NaN 0.0; 0.0 1.0], 0.5)
        @test_throws r"^ArgumentError: caustic_margin: .*Bool" caustic_margin(
            [true false; false true], 0.5)
        @test_throws r"^ArgumentError: caustic_margin: .*real" caustic_margin(
            [1.0+0im 0.0; 0.0 1.0+0im], 0.5)
        # Overflow-scale h * H_G
        @test_throws r"^ArgumentError: caustic_margin: .*overflow" caustic_margin(
            Matrix(Diagonal(Float32[1.0f30, 1.0f30])), 1.0f20)
        for H in (Float16[1 0; 0 1], BigFloat[1 0; 0 1])
            @test_throws r"^ArgumentError: caustic_margin: element type" caustic_margin(H, 0.5)
        end
    end

    @testset "gauge_nullity_audit rank and normalised SVD spectrum" begin
        for T in (Float32, Float64)
            # (a) Tall full-column-rank 5x3
            U5 = Matrix(qr(T[1.0 0.2 -0.5; -0.4 1.3 0.7; 0.8 -0.6 1.1;
                             0.3 0.9 -0.8; -1.1 0.5 0.4]).Q)
            V3 = Matrix(qr(T[1.0 -0.3 0.6; 0.5 1.2 -0.4; -0.7 0.8 1.1]).Q)
            J_tall = U5[:, 1:3] * Matrix(Diagonal(T[4.5, 2.0, 0.9])) * transpose(V3)
            res = gauge_nullity_audit(J_tall)
            assert_no_upcast((; res.cond, res.singular_values, res.normalized_spectrum), T)
            @test res.rank == 3 && res.nullity == 0 && res.full_column_rank
            @test isapprox(res.cond, T(4.5) / T(0.9); rtol = 32 * eps(T))
            @test isapprox(res.normalized_spectrum[1], one(T); rtol = 16 * eps(T))
            @test isapprox(res.normalized_spectrum[3], T(0.9) / T(4.5); rtol = 32 * eps(T))

            # (b) 1D gauge nullspace
            J_gauge = hcat(J_tall[:, 1:2], J_tall[:, 1] .+ T(0.7) .* J_tall[:, 2])
            res_g = gauge_nullity_audit(J_gauge)
            @test res_g.rank == 2 && res_g.nullity == 1 && !res_g.full_column_rank
            @test isinf(res_g.cond)

            # (c) Wide 2x4 matrix
            J_wide = T[2.0 -1.0 0.5 1.5; 0.3 1.7 -0.8 0.4]
            res_w = gauge_nullity_audit(J_wide)
            assert_no_upcast(
                (;
                    res_w.cond, res_w.singular_values, res_w.normalized_spectrum), T)
            @test res_w.rank == 2 && res_w.nullity == 2 && !res_w.full_column_rank
            @test isinf(res_w.cond)

            # (d) All-zero matrix
            res_z = gauge_nullity_audit(zeros(T, 3, 4))
            assert_no_upcast(
                (;
                    res_z.cond, res_z.singular_values, res_z.normalized_spectrum), T)
            @test res_z.rank == 0 && res_z.nullity == 4 && !res_z.full_column_rank
            @test isinf(res_z.cond)
            @test all(iszero, res_z.singular_values)
            @test all(iszero, res_z.normalized_spectrum)

            # (e) Extreme scale invariance
            for c in (T(3.7e-8), T(2.9e8), sqrt(floatmax(T)), sqrt(floatmin(T)))
                res_c = gauge_nullity_audit(c .* J_tall)
                assert_no_upcast(
                    (;
                        res_c.cond, res_c.singular_values, res_c.normalized_spectrum), T)
                @test res_c.rank == 3 && res_c.nullity == 0 && res_c.full_column_rank
                @test isapprox(res_c.cond, res.cond; rtol = 16 * eps(T))
                @test isapprox(res_c.normalized_spectrum, res.normalized_spectrum; rtol = 16 *
                                                                                          eps(T))
            end
        end

        # Non-concrete and integer inputs
        for J in ([1 0; 0 2; 1 1], Real[1.0f0 0.0f0; 0.0f0 2.0f0], Any[1 0; 0 2.0])
            res = gauge_nullity_audit(J)
            Texp = J isa Matrix{Real} ? Float32 : Float64
            assert_no_upcast((; res.cond, res.singular_values, res.normalized_spectrum), Texp)
            @test res.full_column_rank
        end

        # Guards
        @test_throws r"^ArgumentError: gauge_nullity_audit: .*empty" gauge_nullity_audit(zeros(0, 3))
        @test_throws r"^ArgumentError: gauge_nullity_audit: .*empty" gauge_nullity_audit(zeros(3, 0))
        @test_throws r"^ArgumentError: gauge_nullity_audit: .*finite" gauge_nullity_audit([
                                                                                           1.0 NaN
                                                                                           ])
        @test_throws r"^ArgumentError: gauge_nullity_audit: .*Bool" gauge_nullity_audit([
                                                                                         true false
                                                                                         ])
        @test_throws r"^ArgumentError: gauge_nullity_audit: .*real" gauge_nullity_audit([
                                                                                         1.0+0im 2.0
                                                                                         ])
        @test_throws r"^ArgumentError: gauge_nullity_audit: rtol" gauge_nullity_audit(
            [1.0 0.0; 0.0 1.0]; rtol = -1e-5)
        for J in (Float16[1 0; 0 1], zeros(Float16, 2, 2), BigFloat[1 0; 0 1])
            @test_throws r"^ArgumentError: gauge_nullity_audit: element type" gauge_nullity_audit(J)
        end
    end

    @testset "pareto_frontier_summary 3-axis comparison table" begin
        # Shuffled NamedTuple and Dict records (dominance, NaN/Inf ordering, and tie-breaking)
        recs_nt = [
            (label = "fine", dof = 64, error = 8e-4, rel_dE = 1e-6, cond_M = 25.0),
            (label = "slow_mid", dof = 40, error = 1e-2, rel_dE = 2e-5, cond_M = 80.0),
            (label = "failed", dof = 8, error = NaN, rel_dE = NaN, cond_M = NaN),
            (label = "mid_bad", dof = 32, error = 9e-3, rel_dE = 3e-5, cond_M = 50.0),
            (label = "coarse", dof = 16, error = 2e-2, rel_dE = 5e-5, cond_M = 12.0),
            (label = "mid_tie", dof = 32, error = 5e-3, rel_dE = 1e-5, cond_M = 40.0),
            (label = "mid", dof = 32, error = 5e-3, rel_dE = 1e-5, cond_M = 35.0),
            (label = "diverged", dof = 16, error = Inf, rel_dE = Inf, cond_M = Inf)
        ]
        recs_dict = [Dict{String, Any}(
                         "label" => r.label, "dof" => r.dof, "error" => r.error,
                         "rel_dE" => r.rel_dE, "cond_M" => r.cond_M)
                     for r in reverse(recs_nt)]

        sum_nt = pareto_frontier_summary(recs_nt)
        sum_dict = pareto_frontier_summary(recs_dict)

        @test [r.label for r in sum_nt.rows] ==
              [
            "failed", "coarse", "diverged", "mid", "mid_tie", "mid_bad", "slow_mid", "fine"]
        @test [r.label for r in sum_dict.rows] == [r.label for r in sum_nt.rows]
        @test [r.on_frontier for r in sum_nt.rows] ==
              [false, true, false, true, true, false, false, true]
        @test [r.on_frontier for r in sum_dict.rows] == [r.on_frontier for r in sum_nt.rows]
        @test sum_nt.frontier_indices == [2, 4, 5, 8]
        @test sum_dict.frontier_indices == sum_nt.frontier_indices
        @test all(r -> isnan(r.R_perp) && isnan(r.symp_defect), sum_nt.rows)

        # Float32 preservation across all floating columns
        recs_f32 = [
            (label = "b", dof = 32, error = 5.0f-3, rel_dE = 1.0f-5, cond_M = 15.0f0,
                R_perp = 2.0f-4, symp_defect = 3.0f-6),
            (label = "a", dof = 16, error = 2.0f-2, rel_dE = 4.0f-5, cond_M = 8.0f0,
                R_perp = 5.0f-4, symp_defect = 6.0f-6)
        ]
        sum_f32 = pareto_frontier_summary(recs_f32)
        for r in sum_f32.rows
            @test r.label isa String
            @test r.on_frontier isa Bool
            assert_no_upcast(
                (;
                    r.dof, r.error, r.rel_dE, r.cond_M, r.R_perp, r.symp_defect), Float32)
        end
        @test [r.label for r in sum_f32.rows] == ["a", "b"]
        @test sum_f32.frontier_indices == [1, 2]

        # Errors that round to one Float64 value are ordered and compared exactly too: at an
        # equal DOF, the larger error is dominated.
        sum_err = pareto_frontier_summary([(label = "a", dof = 10, error = 2^53 + 1),
            (label = "b", dof = 10, error = 2^53)])
        @test all(r -> r.error === 2.0^53, sum_err.rows)
        @test [r.label for r in sum_err.rows] == ["b", "a"]
        @test [r.on_frontier for r in sum_err.rows] == [true, false]
        @test sum_err.frontier_indices == [1]

        # DOF counts that round to one Float32 value are still ordered and compared exactly:
        # the larger run with an equal error is dominated, and equal input DOFs still tie.
        for (recs, on_f) in (
            (
            [(label = "big", dof = 16_777_217, error = 1.0f0),
                (label = "small", dof = 16_777_216, error = 1.0f0)],
            [true, false]),
            (
            [Dict{String, Any}("label" => "big", "dof" => 16_777_217, "error" => 1.0f0),
                Dict{String, Any}("label" => "small", "dof" => 16_777_216,
                    "error" => 1.0f0)],
            [true, false]),
            (
            [(label = "b", dof = 16_777_217, error = 1.0f0),
                (label = "a", dof = 16_777_217, error = 1.0f0)],
            [true, true])
        )
            sum_big = pareto_frontier_summary(recs)
            @test all(r -> r.dof isa Float32 && r.dof == 16_777_216.0f0, sum_big.rows)
            @test [r.label for r in sum_big.rows] ==
                  (on_f[2] ? ["a", "b"] : ["small", "big"])
            @test [r.on_frontier for r in sum_big.rows] == on_f
        end

        # Extra non-Pareto Float64 metadata fields must not upcast Float32 Pareto columns
        recs_f32_meta = [
            (label = "a", dof = 16, error = 2.0f-2, dt = 0.05),
            (label = "b", dof = 32, error = 5.0f-3, dt = 0.025)
        ]
        sum_f32_meta = @inferred pareto_frontier_summary(recs_f32_meta)
        for r in sum_f32_meta.rows
            assert_no_upcast(
                (;
                    r.dof, r.error, r.rel_dE, r.cond_M, r.R_perp, r.symp_defect), Float32)
        end

        # NamedTuple with Union/abstract Pareto numeric field must inspect runtime values
        # instead of silently dropping the field from type promotion and downcasting to Float32
        NTUnion = NamedTuple{(:label, :dof, :error, :rel_dE),
            Tuple{String, Int, Float32, Union{Float64, Nothing}}}
        recs_union = NTUnion[
            (label = "a", dof = 16, error = 1.0f-2, rel_dE = 1e-100),
            (label = "b", dof = 32, error = 2.0f-3, rel_dE = nothing)
        ]
        sum_union = pareto_frontier_summary(recs_union)
        @test sum_union.rows[1].rel_dE isa Float64
        @test sum_union.rows[1].rel_dE == 1e-100
        @test isnan(sum_union.rows[2].rel_dE) && sum_union.rows[2].rel_dE isa Float64

        NTAny = NamedTuple{(:label, :dof, :error), Tuple{String, Int, Any}}
        recs_any_f32 = NTAny[(label = "a", dof = 16, error = 1.0f-2)]
        sum_any_f32 = pareto_frontier_summary(recs_any_f32)
        assert_no_upcast(
            (;
                sum_any_f32.rows[1].dof, sum_any_f32.rows[1].error,
                sum_any_f32.rows[1].rel_dE, sum_any_f32.rows[1].cond_M,
                sum_any_f32.rows[1].R_perp, sum_any_f32.rows[1].symp_defect), Float32)

        # Guards
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*empty" pareto_frontier_summary(
            NamedTuple[])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*missing required" pareto_frontier_summary(
            [(label = "a", dof = 10)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*label" pareto_frontier_summary(
            [(label = 123, dof = 10, error = 1e-2)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*dof" pareto_frontier_summary(
            [(label = "a", dof = 0, error = 1e-2)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*dof" pareto_frontier_summary(
            [(label = "a", dof = -5, error = 1e-2)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*dof" pareto_frontier_summary(
            [(label = "a", dof = NaN, error = 1e-2)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*error" pareto_frontier_summary(
            [(label = "a", dof = 10, error = -1e-3)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*rel_dE" pareto_frontier_summary(
            [(label = "a", dof = 10, error = 1e-3, rel_dE = -1e-5)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*Bool" pareto_frontier_summary(
            [(label = "a", dof = true, error = 1e-3)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*Bool" pareto_frontier_summary(
            [(label = "a", dof = 10, error = false)])
        @test_throws r"^ArgumentError: pareto_frontier_summary: .*record" pareto_frontier_summary(
            [42])
    end

    @testset "structural audits inference and zero Core.Box IR scan" begin
        for T in (Float32, Float64)
            step_id(q, p) = (q .+ T(0.1) .* p, copy(p))
            @inferred symplecticity_defect(step_id, T[0.5, -0.3], T[0.2, 0.4])
            @inferred legendre_nondegeneracy(Matrix(Diagonal(T[1, 2, 3])))
            @inferred saddle_inf_sup(Matrix(Diagonal(T[1, 2, 3])), T[1 0 0; 0 1 0])
            @inferred normal_manifold_residual(
                T[1, 2, 3], T[0, 0, 0], T[1 0; 0 1; 1 1], T[1, 2, 1])
            @inferred caustic_margin(Matrix(Diagonal(T[1, 1])), T(0.5))
            @inferred gauge_nullity_audit(T[1 0; 0 2; 1 1])
            recs = [
                (label = "a", dof = 10, error = T(1e-2)),
                (label = "b", dof = 20, error = T(2e-3))
            ]
            @inferred pareto_frontier_summary(recs)
        end

        audits = (symplecticity_defect, legendre_nondegeneracy, saddle_inf_sup,
            normal_manifold_residual, caustic_margin, gauge_nullity_audit,
            pareto_frontier_summary,
            MultisymplecticIntegrators._symplecticity_defect_typed,
            MultisymplecticIntegrators._legendre_nondegeneracy_typed,
            MultisymplecticIntegrators._saddle_inf_sup_typed,
            MultisymplecticIntegrators._normal_manifold_residual_typed,
            MultisymplecticIntegrators._caustic_margin_typed,
            MultisymplecticIntegrators._gauge_nullity_audit_typed,
            MultisymplecticIntegrators._weighted_split,
            MultisymplecticIntegrators._split_diff)
        scanned = 0
        for fn in audits
            for m in methods(fn)
                ir = string(Base.uncompressed_ir(m))
                @test !occursin("Core.Box", ir)
                scanned += 1
            end
        end
        @test scanned ≥ 15
    end

    @testset "dense references, direct derivative_v, extreme scales, and allocation ceilings" begin
        # 1. `energy_density(::LagrangianDensity, ...)` calls `derivative_v` directly without
        # touching `derivative_u` or `derivative_w`.
        @testset "direct derivative_v for LagrangianDensity, $T" for T in (Float32, Float64)
            only_v = LagrangianDensity(
                (u, v, w, c) -> (v^2 - c^2 * w^2) / T(2) - T(0.3) * u^2 / T(2),
                (u, v, w, c) -> error("∂u must not be called by energy_density"),
                (u, v, w, c) -> v,
                (u, v, w, c) -> error("∂w must not be called by energy_density"),
                (:c,), (c = T(0.7),))
            val = energy_density(only_v, T(0.4), T(-0.9), T(1.2))
            @test val isa T
            expected = (T(-0.9)^2 + (T(0.7) * T(1.2))^2 + T(0.3) * T(0.4)^2) / T(2)
            @test isapprox(val, expected; rtol = 8 * eps(T))
        end

        # 2. Dense reference checks for `caustic_margin`, `symplecticity_defect`, `saddle_inf_sup`
        # (both length(idx) == n and length(idx) < n, plus B == 0), and `normal_manifold_residual`.
        function dense_J(::Type{T}, d::Int) where {T}
            J = zeros(T, 2d, 2d)
            for i in 1:d
                J[i, d + i] = one(T)
                J[d + i, i] = -one(T)
            end
            return J
        end

        for T in (Float32, Float64)
            rng = Xoshiro(20261216)

            # `caustic_margin` on general non-diagonal 2d × 2d Hessian (d = 1 and d = 3)
            for d in (1, 3)
                A_rand = T.(randn(rng, 2d, 2d))
                H_G = T(0.15) .* (A_rand .+ transpose(A_rand))
                h_c = T(0.35)
                res = caustic_margin(H_G, h_c)
                assert_no_upcast((; res.det_margin, res.min_real_eig, res.smin), T)
                J = dense_J(T, d)
                M_ref = Matrix{T}(I, 2d, 2d) .- (h_c / T(2)) .* (J * H_G)
                det_ref = T(det(M_ref))
                eig_ref = T(minimum(real, eigvals(M_ref)))
                smin_ref = T(minimum(svdvals(M_ref)))
                @test isapprox(res.det_margin, det_ref;
                    rtol = 16 * eps(T), atol = 16 * eps(T))
                @test isapprox(res.min_real_eig, eig_ref;
                    rtol = 16 * eps(T), atol = 16 * eps(T))
                @test isapprox(res.smin, smin_ref;
                    rtol = 16 * eps(T), atol = 16 * eps(T))
                @test res.caustic_free == ((det_ref > zero(T)) && (eig_ref > zero(T)))
            end

            # `caustic_margin` extreme scales: 3e±8 (Float32/Float64) and 1e±150 (Float64)
            scales_cm = T === Float64 ? (3e-8, 3e8, 1e-150, 1e150) : (3.0f-8, 3.0f8)
            for s in scales_cm
                # H_G scaled by s, h scaled by 1/s so h * H_G = O(1)
                H_sc = Matrix(Diagonal(T[T(0.5) * s, T(1.5) * s]))
                res_sc = caustic_margin(H_sc, inv(T(s)))
                assert_no_upcast((; res_sc.det_margin, res_sc.min_real_eig, res_sc.smin), T)
                @test res_sc.caustic_free
                @test isapprox(res_sc.det_margin, one(T) + T(0.5) * T(1.5) / T(4);
                    rtol = 16 * eps(T))
                @test isapprox(res_sc.min_real_eig, one(T); rtol = 16 * eps(T))
            end

            # `symplecticity_defect` dense reference on general non-symplectic linear map (d = 1, 3)
            for d in (1, 3)
                M_lin = Matrix{T}(I, 2d, 2d) .+ T(0.17) .* T.(randn(rng, 2d, 2d))
                lin_map(q, p) = begin
                    z = M_lin * vcat(q, p)
                    return (z[1:d], z[(d + 1):(2d)])
                end
                q0 = T.(randn(rng, d))
                p0 = T.(randn(rng, d))
                h_fd = T(1e-2)
                res = symplecticity_defect(lin_map, q0, p0; eps_fd = h_fd)
                assert_no_upcast(res, T)
                J = dense_J(T, d)
                def_ref = T(norm(transpose(M_lin) * J * M_lin - J, Inf))
                det_ref = abs(T(det(M_lin)) - one(T))
                # Error source: a linear map has no truncation error. Each sample `M_lin * z`
                # rounds by 2d u ‖M_lin‖∞ z_max, the differences divide that by the steps
                # 2δ and 4δ (δ ≥ eps_fd), and the Richardson combination scales it by 3/2, so
                # an entry of DPhi errs by εD. `DPhiᵀ J DPhi` then moves by at most
                # 2 (2d) ‖M_lin‖₁ εD in the ∞-norm, and `det` by |det M_lin| Σ|M_lin⁻¹| εD.
                # Measured over 2000 draws: at most 0.10 (defect) and 0.22 (det) of each bound.
                z_max = max(one(T), maximum(abs, vcat(q0, p0))) + 2 * h_fd
                εD = 3 * (2d) * eps(T) / 4 * opnorm(M_lin, Inf) * z_max / h_fd
                @test abs(res.defect - def_ref) ≤ 2 * (2d) * opnorm(M_lin, 1) * εD
                @test abs(res.det_err - det_ref) ≤
                      abs(det(M_lin)) * sum(abs, inv(M_lin)) * εD
            end

            # `saddle_inf_sup` with dense Z (length(idx) == n) and B == 0 (checking Af stays
            # intact before K is formed).
            A_d = T.(randn(rng, 8, 8))
            A_d = A_d' * A_d + T(0.5) * Matrix{T}(I, 8, 8)
            B_d = T.(randn(rng, 3, 8))
            res_d = saddle_inf_sup(A_d, B_d)
            assert_no_upcast(
                (; res_d.inf_sup, res_d.reduced_smin, res_d.reduced_cond,
                    res_d.full_smin, res_d.full_cond),
                T)
            Z_ref = svd(B_d; full = true).V[:, 4:8]
            s_red_ref = svdvals(transpose(Z_ref) * A_d * Z_ref)
            K_ref = [A_d transpose(B_d); B_d zeros(T, 3, 3)]
            s_full_ref = svdvals(K_ref)
            @test isapprox(res_d.reduced_smin, s_red_ref[end]; rtol = 64 * eps(T))
            @test isapprox(res_d.reduced_cond, s_red_ref[1] / s_red_ref[end];
                rtol = 64 * eps(T))
            @test isapprox(res_d.full_smin, s_full_ref[end]; rtol = 64 * eps(T))
            @test isapprox(res_d.full_cond, s_full_ref[1] / s_full_ref[end];
                rtol = 64 * eps(T))

            # B == 0: Af must remain intact for K = [Af 0; 0 0]
            res_zB = saddle_inf_sup(A_d, zeros(T, 2, 8))
            s_A = svdvals(A_d)
            @test res_zB.rank_B == 0 && !res_zB.surjective && res_zB.null_dim == 8
            @test isapprox(res_zB.reduced_smin, s_A[end]; rtol = 32 * eps(T))
            @test isapprox(res_zB.reduced_cond, s_A[1] / s_A[end]; rtol = 32 * eps(T))
            @test res_zB.full_smin == zero(T) && isinf(res_zB.full_cond)

            # `normal_manifold_residual` extreme scales: 3e±8 (Float32/Float64) & 1e±150 (Float64)
            scales_nm = T === Float64 ? (3e-8, 3e8, 1e-150, 1e150) : (3.0f-8, 3.0f8)
            w_e = T[0.4, 1.3, 2.7, 0.9, 1.8]
            J_e = T[1.0 0.2; -0.5 1.3; 0.7 -0.8; 1.2 0.6; -0.4 0.9]
            F_e = svd(transpose(Diagonal(w_e) * J_e); full = true)
            r_e = F_e.V[:, 3]
            ap_e = J_e * T[1.1, -0.8] .+ r_e
            ref_e = normal_manifold_residual(ap_e, zeros(T, 5), J_e, w_e)
            for sc in scales_nm
                sT = T(sc)
                r_sc = normal_manifold_residual(sT .* ap_e, zeros(T, 5), sT .* J_e, w_e)
                assert_no_upcast((; r_sc.residual, r_sc.numerator, r_sc.denominator), T)
                @test isapprox(r_sc.residual, ref_e.residual; rtol = 32 * eps(T))
            end

            # Ill-conditioned rank-2 J_u with a large tangent component: orthogonal projection
            # recovers the unit normal component within the cancellation bound `4 eps(T) κ_ic`.
            N_ic = 256
            u1 = ones(T, N_ic)
            u2 = T[isodd(i) ? one(T) : -one(T) for i in 1:N_ic]
            J_ic = hcat(u1, u1 .+ (T === Float32 ? 1.0f-3 : 1e-6) .* u2)
            u3 = T[i <= N_ic ÷ 2 ? one(T) : -one(T) for i in 1:N_ic]
            u3 .-= (sum(u3) / N_ic) .* u1
            u3 .-= (sum(u3 .* u2) / N_ic) .* u2
            u3 ./= norm(u3)
            t_big = T === Float32 ? ldexp(1.0f0, 16) : ldexp(1.0, 40)
            ap_ic = u3
            ac_ic = -(t_big .* (u1 ./ norm(u1)))
            res_ic = normal_manifold_residual(ap_ic, ac_ic, J_ic, ones(T, N_ic))
            assert_no_upcast((; res_ic.residual, res_ic.numerator, res_ic.denominator), T)
            @test res_ic.rank == 2
            κ_ic = sqrt(t_big^2 + one(T))
            @test isapprox(res_ic.residual, one(T); rtol = 4 * eps(T) * κ_ic)

            # Large-N tangent projection: a single pass leaves O(√N eps(T)) tangent leakage,
            # while the second pass restores O(eps(T)) cancellation accuracy.
            N_2p = 5000
            J_2p = ones(T, N_2p, 1)
            w_2p = ones(T, N_2p)
            res_2p_pure = normal_manifold_residual(ones(T, N_2p), zeros(T, N_2p), J_2p, w_2p)
            assert_no_upcast(
                (; res_2p_pure.residual, res_2p_pure.numerator, res_2p_pure.denominator), T)
            @test res_2p_pure.residual ≤ 4 * eps(T)
            u_alt_2p = T[isodd(i) ? one(T) : -one(T) for i in 1:N_2p]
            t_2p = T === Float32 ? ldexp(one(T), 20) : ldexp(one(T), 48)
            res_2p_alt = normal_manifold_residual(u_alt_2p, fill(-t_2p, N_2p), J_2p, w_2p)
            assert_no_upcast(
                (; res_2p_alt.residual, res_2p_alt.numerator, res_2p_alt.denominator), T)
            @test isapprox(res_2p_alt.residual, one(T); rtol = eps(T) * t_2p)
        end

        # 3. Allocation slopes (guarded for --check-bounds=auto). A call allocates c n² bytes
        # plus lower-order workspaces; the difference between two sizes cancels the constant part,
        # and its slope counts the Float64 matrices of the leading size. Measured slopes on Julia
        # 1.13.5, here and on the base without the reductions: `caustic_margin` 4.24 and 9.04
        # (n × n), `normal_manifold_residual` 2.36 and 5.67 (N × p, N doubled), `saddle_inf_sup`
        # 5.03 and 6.97 ((n + m)²). Each bound is the measured slope plus one half, so one more
        # temporary of the leading size fails it.
        alloc(f::F, args...) where {F} = (f(args...);
            minimum(@allocated(f(args...)) for _ in 1:3))
        if Base.JLOptions().check_bounds != 1
            rng = Xoshiro(77)
            @test alloc(collect, ones(10)) > 0

            sym(n) = (H = randn(rng, n, n); 0.01 .* (H .+ H'))
            H_80, H_160 = sym(80), sym(160)
            @test (alloc(caustic_margin, H_160, 0.1) - alloc(caustic_margin, H_80, 0.1)) /
                  (8 * (160^2 - 80^2)) ≤ 4.24 + 0.5

            nmr_args(N) = (
                randn(rng, N), randn(rng, N), randn(rng, N, 40), rand(rng, N) .+ 0.1)
            args_400, args_800 = nmr_args(400), nmr_args(800)
            @test (alloc(normal_manifold_residual, args_800...) -
                   alloc(normal_manifold_residual, args_400...)) / (8 * 400 * 40) ≤
                  2.36 + 0.5

            spd(n) = (A = randn(rng, n, n); A' * A + Matrix{Float64}(I, n, n))
            A_60, B_60 = spd(60), randn(rng, 20, 60)
            A_120, B_120 = spd(120), randn(rng, 40, 120)
            @test (alloc(saddle_inf_sup, A_120, B_120) -
                   alloc(saddle_inf_sup, A_60, B_60)) /
                  (8 * (160^2 - 80^2)) ≤ 5.03 + 0.5
        end

        # 4. `multisymplectic_residual` names the failing trace in its error message.
        prob_bx = Wave.problem(timespan = (0.0, 0.1), timestep = 0.05, xstep = 0.1)
        res_bx = integrate(prob_bx, BoxScheme())
        nt_bx = length(res_bx.traces[1].u)
        bad_trace = (u = fill(NaN, nt_bx), v = zeros(nt_bx), w = zeros(nt_bx))
        δ1 = (u = zeros(nt_bx), v = zeros(nt_bx), w = zeros(nt_bx))
        @test_throws r"^ArgumentError: traces\[2\]\.u contains non-finite values$" multisymplectic_residual(
            prob_bx, BoxScheme(), [res_bx.traces[1], bad_trace], δ1, δ1)

        # 5. `solution_data` refuses short or non-1-based states before `@inbounds` writes.
        nx_bx = length(MultisymplecticIntegrators.xgrid(prob_bx))
        nt_sol = ntime(res_bx.solution)
        short_backing = zeros(nx_bx)
        short_u = ZeroBasedDiagState([view(short_backing, 1:2) for _ in 0:nt_sol])
        short_res = (;
            solution = FakeDiagSolution(res_bx.solution.t, short_u, nt_sol),
            traces = res_bx.traces)
        @test_throws Regex("^DimensionMismatch: solution_data: state at step 0 has length 2, expected at least $(nx_bx)\$") solution_data(
            prob_bx, short_res)
        off_u = ZeroBasedDiagState([ZeroBasedDiagState(zeros(nx_bx)) for _ in 0:nt_sol])
        off_res = (;
            solution = FakeDiagSolution(res_bx.solution.t, off_u, nt_sol),
            traces = res_bx.traces)
        @test_throws r"^ArgumentError: offset arrays are not supported" solution_data(
            prob_bx, off_res)
    end
end
