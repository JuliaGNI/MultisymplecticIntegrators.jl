# Symbolic derivatives (`derivatives = :symbolic`), chunked gradients, cached spatial embeddings,
# multi-component MethodOfLines node states, guards, and allocation regressions for
# `NestedSymbolicAnsatz`.

using AbstractNeuralNetworks: Affine, DictionaryLayer, Linear, NestedSymbolicChain,
                              PolynomialLayer, nested_symbolic_pr
import ForwardDiff
using GeometricBase: ntime, parameters
using GeometricEquations: problem as gproblem
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, init, nlsolution,
                                solve!, solutionstep
using GeometricSolutions: GeometricSolution
using LinearAlgebra: cond, dot, norm
using MultisymplecticIntegrators
using MultisymplecticIntegrators: step_action, xgrid
using NeuralNetworkParameters: unflatten
using Random: Xoshiro
using SimpleSplines: Dirichlet, Free, Periodic
using Test

include("../helpers/testsetup.jl")
include("../helpers/nested_symbolic.jl")

const MSI = MultisymplecticIntegrators

# The state `(u, v, w)` of `(θ, θ̇)` that `field_state!` gives at the points, component-major, and
# the tangent map of `tangent_map` there, as `J`.
function node_states(method, problem, points, θ, θ̇)
    T = eltype(θ)
    n = components(problem) * length(points)
    u, v, w = zeros(T, n), zeros(T, n), zeros(T, n)
    MSI.field_state!(u, v, w, method, problem, points, θ, θ̇)
    return (u = u, v = v, w = w, J = MSI.tangent_map(method, problem, points, θ))
end

# Whether `s` agrees with the reference `f` within `tol` times the largest magnitude of `f`: the
# bound of a comparison and of its must-fail control alike.
agrees(s, f, tol) = maximum(abs, s .- f) ≤ tol * maximum(abs, f)

# `f` with its entry of largest magnitude moved by `factor` times that magnitude.
function moved_largest(f, factor)
    g = copy(f)
    i = argmax(abs.(g))
    g[i] += factor * abs(g[i])
    return g
end

# A refusal whose shown message holds the phrase.
function throws_showing(f, ::Type{E}, phrase::AbstractString) where {E}
    err = try
        f()
        nothing
    catch e
        e
    end
    return err isa E && occursin(phrase, sprint(showerror, err))
end

@testset "The selection of the derivatives" begin
    # the selection is the type of the kernels: nothing for ForwardDiff's, and the chain's
    # ChainKernels for the symbolic ones
    fd = NestedSymbolicAnsatz(kink_chain(); ncells = 4)
    named = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :forwarddiff)
    sym = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :symbolic)
    @test fd.kernels === nothing && named.kernels === nothing
    @test fd isa MSI.ForwardDiffNestedAnsatz && !(fd isa MSI.KernelNestedAnsatz)
    @test sym.kernels isa MSI.ChainKernels
    @test sym isa MSI.KernelNestedAnsatz && !(sym isa MSI.ForwardDiffNestedAnsatz)
    @test endswith(sprint(show, fd), ", derivatives = :forwarddiff")
    @test endswith(sprint(show, sym), ", derivatives = :symbolic")

    # _FlatKernel preserves the flat-vector call contract f(input, θ) for both vector and
    # batched matrix inputs, matching direct .fn(input, unflatten(layout, θ)) evaluation.
    sym2 = NestedSymbolicAnsatz(NestedSymbolicChain(Affine(2, 2));
        x_boundary = Periodic(), modes = (1,), ncells = 2, derivatives = :symbolic)
    @testset "_FlatKernel callable contract, T = $T" for T in (Float64, Float32)
        θ = T[0.3, -0.5, 0.2, 0.7, -0.1, 0.4]
        x_vec = T[0.6, -0.8]
        X_mat = T[0.6 -0.2 0.9; -0.8 0.5 -0.3]
        for (k, exp_vec_size, exp_mat_size) in (
            (sym2.kernels.value, (2,), (2, 3)),
            (sym2.kernels.slope, (2, 2), (2, 6)),
            (sym2.kernels.gradient, (2, 6), (2, 18)))
            ps = unflatten(k.layout, θ)
            v_call = k(x_vec, θ)
            v_ref = k.fn(x_vec, ps)
            @test size(v_call) == exp_vec_size
            @test eltype(v_call) === T
            @test v_call == v_ref
            m_call = k(X_mat, θ)
            m_ref = k.fn(X_mat, ps)
            @test size(m_call) == exp_mat_size
            @test eltype(m_call) === T
            @test m_call == m_ref
        end
    end

    @testset "derivatives = $(repr(d))" for d in (:zygote, "symbolic")
        @test refuses(
            () -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = d),
            ArgumentError, r"^derivatives must be :forwarddiff or :symbolic, got ")
    end
end

@testset "The parameters of a symbolic ansatz" begin
    ansatz = NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = :symbolic)
    @testset "$(eltype(θ⁰))" for θ⁰ in ([1, 0], [true, false], Any[1.0, 0.0])
        method = MethodOfLines(ansatz, θ⁰)
        @test method.parameters isa Vector{Float64}
        @test method.parameters == [1, 0]
    end
end

@testset "The kernels are built by the constructor" begin
    # SNN traces the chain with symbolic variables: a branch on one throws a TypeError, and
    # `mod2pi` has no method for them; neither chain is integrated nor cached here
    branch = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (x -> x > 0 ? x :
                                                                        zero(x),)))
    rounding = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (mod2pi,)))
    @test throws_showing(
        () -> NestedSymbolicAnsatz(branch; ncells = 4, derivatives = :symbolic), TypeError,
        "non-boolean (Symbolics.Num)")
    # the error is SymbolicNeuralNetworks' own, raised while it traces the chain; no guard of
    # this package writes it
    # ast-grep-ignore: test-throws-bare-type
    @test_throws MethodError NestedSymbolicAnsatz(rounding; ncells = 4, derivatives = :symbolic)
    @test NestedSymbolicAnsatz(branch; ncells = 4).kernels === nothing
    @test NestedSymbolicAnsatz(rounding; ncells = 4, derivatives = :forwarddiff).kernels ===
          nothing
end

@testset "A symbolic chain with no parameters" begin
    ansatz = NestedSymbolicAnsatz(NestedSymbolicChain(PolynomialLayer(1, 1)); ncells = 4,
        derivatives = :symbolic)
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        @test refuses(() -> integrate(problem, MethodOfLines(ansatz, T[])), ArgumentError,
            r"^gauge_nullity_audit: J must be non-empty$")
    end
end

@testset "The symbolic node state and tangent map against ForwardDiff" begin
    # on xspan = (0.5, 2.0), of length 1.5, so that the factors 2/L and 2π/L of the embeddings'
    # slopes are not 1; on these cases u, v, w and J agree with ForwardDiff to at most
    # 1.07 eps(T) max|fd|
    cases = (
        ("kink, Free()", kink_chain(), (; x_boundary = Free()), [1.3, 0.2], 1),
        ("kink, Dirichlet()", kink_chain(), (; x_boundary = Dirichlet()), [1.3, 0.2], 1),
        ("Airy, Dirichlet()", airy_chain(), (; x_boundary = Dirichlet()),
            [-1.2, 2.2, 0.3, -0.4, 0.5], 1),
        ("periodic, Periodic()", periodic_chain(),
            (; x_boundary = Periodic(), modes = (1, 3)),
            [0.5, 0, 0, 0.5, 0.1, -0.2, 0.3, 0.05], 2),
        ("polynomial and linear, Free()",
            NestedSymbolicChain(PolynomialLayer(1, 2), Linear(2, 2)), (;
                x_boundary = Free()),
            [0.1, 0.2, -0.3, 0.4], 2),
        ("one parameter, Free()", NestedSymbolicChain(Linear(1, 1)),
            (; x_boundary = Free()),
            [0.7], 1))
    built_cases = map(cases) do (name, chain, embedding, θ64, D)
        ansätze = map(
            d -> NestedSymbolicAnsatz(chain; ncells = 4, nq = 4, derivatives = d,
                embedding...),
            (:forwarddiff, :symbolic))
        (name, ansätze, θ64, D)
    end
    @testset "T = $T" for T in (Float64, Float32)
        @testset "$name" for (name, ansätze, θ64, D) in built_cases
            problem = SineGordon.problem(T = T, D = D, xspan = (T(0.5), T(2)))
            θ = T.(θ64)
            θ̇ = length(θ) == 1 ? T[-0.5] :
                collect(range(T(-0.5), T(0.6); length = length(θ)))
            fd, sym = map(ansätze) do ansatz
                nodes = first(MSI.nested_quadrature(ansatz, problem))
                @test length(nodes) == 16
                node_states(MethodOfLines(ansatz, θ), problem, nodes, θ, θ̇)
            end
            # the two selections evaluate the same derivatives with their rounded operations in
            # another order, so they differ by a few rounding errors of the largest term, within the
            # few-ulp bound 8 eps(T) max|fd|; a move of the largest entry by 9 eps(T) fails it
            @testset "$k" for k in (:u, :v, :w, :J)
                @test agrees(sym[k], fd[k], 8 * eps(T))
                @test !agrees(moved_largest(fd[k], 9 * eps(T)), fd[k], 8 * eps(T))
                assert_no_upcast(sym[k], T)
                assert_no_upcast(fd[k], T)
            end
        end
    end
end

@testset "The symbolic kink at its overflow points" begin
    # exp(1.3x + 0.2) overflows above x ≈ 545.8 in Float64 and 68.1 in Float32, and underflows to 0
    # at the negative points
    ansätze = map(d -> NestedSymbolicAnsatz(kink_chain(); ncells = 4, derivatives = d),
        (:forwarddiff, :symbolic))
    @testset "T = $T" for (T, points) in (
        (Float64, [-1.3e8, -100, 100, 1.3e8, 1e300]), (Float32, [60, 100, 1.3e8, Inf]))
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[1.3, 0.2], T[0.4, -0.7]
        xs = T.(points)
        fd, sym = map(ansätze) do ansatz
            node_states(MethodOfLines(ansatz, θ), problem, xs, θ, θ̇)
        end
        finite = T === Float64 ? (2:3) : (1:1)
        @testset "$k" for k in (:u, :v, :w, :J)
            @test isfinite.(sym[k]) == isfinite.(fd[k])
            @test all(isfinite, k === :J ? sym[k][finite, :] : sym[k][finite])
            assert_no_upcast(sym[k], T)
            assert_no_upcast(fd[k], T)
        end
    end
end

@testset "The symbolic slope where the value of a linear chain overflows" begin
    # u = 2x overflows at x = floatmax / 1.5, and its slope w = 2 stays finite
    ansätze = map(
        d -> NestedSymbolicAnsatz(NestedSymbolicChain(Linear(1, 1)); ncells = 4,
            derivatives = d), (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[2], T[0.5]
        xs = T[floatmax(T) / 3, floatmax(T) / 1.5]
        fd, sym = map(ansätze) do ansatz
            node_states(MethodOfLines(ansatz, θ), problem, xs, θ, θ̇)
        end
        @test isinf(sym.u[2]) && isinf(fd.u[2])
        @test sym.w == fd.w == T[2, 2]
        assert_no_upcast(sym.w, T)
        assert_no_upcast(sym.u, T)
    end
end

@testset "The symbolic step equation and integrations against ForwardDiff" begin
    kink_pair = map(d -> kink_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    airy_pair = map(d -> airy_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    periodic_pair = map(d -> periodic_ansatz(; derivatives = d), (:forwarddiff, :symbolic))
    @testset "The symbolic step equation against ForwardDiff, T = $T" for T in (Float64, Float32)
        sine_gordon = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(sine_gordon.params))
        a = PeriodicVectorWave.default_parameters().a
        cases = (
            ("kink", sine_gordon, kink_pair, [γ, 0], (;), true),
            ("Airy layer",
                LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
                airy_pair, [-1.2, 2.2, 1, 1, 1],
                (anchor = :kinetic, μ = 5e-2), false),
            ("rotating wave", PeriodicVectorWave.problem(T = T, timestep = T(0.05)),
                periodic_pair, [a, 0, 0, a, 0, 0, 0, 0], (;), true))
        @testset "$name" for (name, problem, pair, θ⁰, kwargs, velocity) in cases
            methods = map(an -> MethodOfLines(an, θ⁰; kwargs...), pair)
            ints = map(m -> GeometricIntegrator(problem, m), methods)
            fd, sym = map(cache, ints)
            signs = [isodd(i) ? one(T) : -one(T) for i in eachindex(fd.θ0)]
            x = fd.θ0 .+ problem.timestep .* fd.θ̇0 .+ T(1e-3) .* signs
            (bfd, βfd), (bsym, βsym) = map(ints) do int
                sol = current(solutionstep(int, GeometricSolution(problem)[0]))
                ps = parameters(gproblem(int))
                b = similar(x)
                MSI.residual!(b, x, sol, ps, int)
                (b, MSI.roundoff_bound(x, sol, ps, int))
            end
            # each residual lies within its own bound u m of the exact one
            @test maximum(abs, bsym .- bfd) ≤ βfd + βsym
            assert_no_upcast(bsym, T)
            assert_no_upcast(βsym, T)
            if velocity
                # a least-squares solve multiplies the relative error of the tangent map, a few
                # rounding errors as above, by up to the condition number κ of the weighted map
                J = MSI.tangent_map(methods[1], problem, fd.nodes, fd.θ0)
                κ = cond(repeat(sqrt.(fd.weights), components(problem)) .* J)
                @test agrees(sym.θ̇0, fd.θ̇0, 8 * eps(T) * κ)
                @test !agrees(moved_largest(fd.θ̇0, 9 * eps(T) * κ), fd.θ̇0, 8 * eps(T) * κ)
                # with the kinetic term c|v|²/2 of both densities, p0 = c Jᵀ W J θ̇0, which at the
                # least-squares solution is c Jᵀ W v0: its error is that of the tangent map, without κ
                @test agrees(sym.p0, fd.p0, 8 * eps(T))
                @test !agrees(moved_largest(fd.p0, 9 * eps(T)), fd.p0, 8 * eps(T))
                assert_no_upcast(sym.θ̇0, T)
                assert_no_upcast(sym.p0, T)
            end
        end
    end

    @testset "The kink with the symbolic derivatives, T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T, timespan = (zero(T), T(2)), timestep = T(0.05))
        γ = T(SineGordon.lorentz_factor(problem.params))
        method = MethodOfLines(kink_pair[2], [γ, zero(T)])
        θ̇0 = cache(GeometricIntegrator(problem, method)).θ̇0
        expected = [zero(T), -γ * problem.params.velocity]
        @test norm(θ̇0 .- expected) ≤ 8 * eps(T) * norm(expected)
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < (T === Float64 ? 1e-11 : 1e-4)
        energy = energy_error(problem, method, result.traces)
        @test maximum(energy) < (T === Float64 ? 1e-11 : 1e-4)
        assert_no_upcast(θ̇0, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.solution.v[end], T)
        assert_no_upcast(result.solution.w[end], T)
        assert_no_upcast(result.traces[end], T)
        assert_no_upcast(result.stats.residuals, T)
        assert_no_upcast(energy, T)
    end

    @testset "The rotating wave with the symbolic derivatives, T = $T" for T in (Float64, Float32)
        params = PeriodicVectorWave.default_parameters()
        ω = PeriodicVectorWave.frequency(params)
        a = params.a
        h = 0.05
        method = MethodOfLines(periodic_pair[2], [a, 0, 0, a, 0, 0, 0, 0])
        problem = PeriodicVectorWave.problem(T = T, timestep = T(h))
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < 2ω^3 * h^2 * 2 / 12
        J = angular_momenta(momentum_history(problem, method))
        @test maximum(abs, J .- J[1]) ≤ (T === Float64 ? 1e-12 : 1e-4) * abs(J[1])
        assert_no_upcast(J, T)
        assert_no_upcast(result.solution.u[end], T)
        assert_no_upcast(result.solution.v[end], T)
        assert_no_upcast(result.solution.w[end], T)
        assert_no_upcast(result.traces[end], T)
        assert_no_upcast(result.stats.residuals, T)
        assert_no_upcast(energy_error(problem, method, result.traces), T)
    end

    @testset "The Airy layer with the symbolic derivatives" begin
        # Float64 only, as the Airy layer with ForwardDiff
        problem = LinearLayer.problem(T = Float64, timespan = (0.0, 1.0), timestep = 0.05)
        ansatz = airy_pair[2]
        θ0 = fit_parameters(ansatz, problem, [-1.2, 2.2, 0, 0, 0])
        method = MethodOfLines(ansatz, θ0; anchor = :kinetic, μ = 5e-2)
        result = integrate(problem, method)
        @test all(result.stats.converged)
        @test relative_error(problem, result) < 5e-2
        @test maximum(energy_error(problem, method, result.traces)) < 2e-2
        @test all(u -> abs(first(u)) < 8eps() && abs(last(u)) < 8eps(), result.solution.u)
    end

    @testset "The round-off bound through the symbolic Airy chain, T = $T" for T in (
        Float64, Float32)
        # the generated code of the Airy chain calls NaNMath, which the bound evaluates in
        # RunningError arithmetic
        problem = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        ansatz = airy_pair[2]
        θ0 = fit_parameters(ansatz, problem, T[-1.2, 2.2, 0, 0, 0])
        result = integrate(problem, MethodOfLines(ansatz, θ0; μ = 5e-2))
        @test length(result.stats.bounds) == 2
        @test all(β -> isfinite(β) && β > 0, result.stats.bounds)
        @test all(result.stats.converged)
        assert_no_upcast(result.stats.bounds, T)
    end
end

@testset "The gauge check of the symbolic tangent map" begin
    raw = NestedSymbolicAnsatz(raw_chain(); x_boundary = Free(), ncells = 16, nq = 4,
        derivatives = :symbolic)
    θraw = collect(range(0.3, 1.1; length = 8))
    @testset "T = $T" for T in (Float64, Float32)
        layer = LinearLayer.problem(T = T, timespan = (zero(T), one(T)), timestep = T(0.05))
        @test refuses(
            () -> GeometricIntegrator(layer, MethodOfLines(raw, θraw)), ArgumentError,
            r"^the tangent map ∂u/∂θ at the initial parameters has nullity 3 ")
        @test cache(GeometricIntegrator(layer, MethodOfLines(raw, θraw; gauge_check = false))) isa
              MSI.MethodOfLinesCache{T}
    end
end

@testset "log at a negative pre-activation" begin
    # SNN's generated code calls NaNMath, which returns NaN outside a function's domain, and
    # ForwardDiff calls Base's log, which throws
    chain = NestedSymbolicChain(Affine(1, 1), DictionaryLayer(1, (log,)))
    ansätze = Dict(
        d => NestedSymbolicAnsatz(chain; ncells = 4, derivatives = d)
    for d in (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        problem = SineGordon.problem(T = T)
        θ, θ̇ = T[1, 0], T[0.5, 0.5]
        u, v, w = zeros(T, 1), zeros(T, 1), zeros(T, 1)
        state!(derivatives) = MSI.field_state!(u, v, w,
            MethodOfLines(ansätze[derivatives], θ), problem, T[-0.5], θ, θ̇)
        state!(:symbolic)
        @test isnan(u[1])
        # the error is Base's log at a negative argument; no guard of this package writes it
        # ast-grep-ignore: test-throws-bare-type
        @test_throws DomainError state!(:forwarddiff)
    end
end

# A vector over the storage of `data` that defines no `parent`.
struct NoParentMolVec{T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(v::NoParentMolVec) = size(v.data)
Base.getindex(v::NoParentMolVec, i::Int) = v.data[i]
Base.setindex!(v::NoParentMolVec, x, i::Int) = (v.data[i] = x)
Base.IndexStyle(::Type{<:NoParentMolVec}) = Base.IndexLinear()

@testset "Chunked action_gradient!, velocity_gradient!, and tangent_map! across nθ" begin
    # Build precision-independent ansätze once so SymbolicNeuralNetworks compiles each chain once.
    ansatz0_map = Dict(
        deriv => NestedSymbolicAnsatz(
            NestedSymbolicChain(PolynomialLayer(1, 1)); x_boundary = Free(), ncells = 4,
            derivatives = deriv)
    for deriv in (:forwarddiff, :symbolic))

    chain_specs = (
        ("nθ = 1, Free()", NestedSymbolicChain(Linear(1, 1)), (; x_boundary = Free()), 1,
            :sg, :kinetic, 0.0),
        ("nθ = 2, Free()", kink_chain(), (; x_boundary = Free()), 2,
            :sg, :kinetic, 0.0),
        ("nθ = 5, Dirichlet(), kinetic", airy_chain(), (; x_boundary = Dirichlet()), 5,
            :layer, :kinetic, 0.3),
        ("nθ = 5, Dirichlet(), positional",
            airy_chain(), (; x_boundary = Dirichlet()), 5,
            :layer, :positional, 0.4),
        ("nθ = 10, Periodic()", NestedSymbolicChain(Linear(10, 1)),
            (; x_boundary = Periodic(), modes = (1, 2, 3, 4, 5)), 10,
            :sg, :kinetic, 0.2),
        ("nθ = 12, D = 2, Periodic(), coupled", NestedSymbolicChain(Linear(6, 2)),
            (; x_boundary = Periodic(), modes = (1, 2, 3)), 12,
            :coupled, :positional, 0.25)
    )
    ansatz_specs = [(name, nθ, pkind, anchor, μ, deriv,
                        NestedSymbolicAnsatz(
                            chain; ncells = 4, nq = 4, derivatives = deriv, emb...))
                    for (name, chain, emb, nθ, pkind, anchor, μ) in chain_specs
                    for deriv in (:forwarddiff, :symbolic)]

    function coupled_periodic_problem(::Type{T}, span) where {T}
        d = VectorWave.vector_density(; params = (c = T(0.7),), D = 2, m = T(0.3), β = T(0.4))
        a, b = span
        L = b - a
        ics = (x, p) -> begin
            φ = 2 * T(π) .* (x .- a) ./ L
            (u = hcat(T(0.5) .* cos.(φ), T(0.4) .* sin.(φ)),
                v = hcat(-T(0.3) .* sin.(φ), T(0.2) .* cos.(φ)),
                w = hcat(-T(0.5) .* (2 * T(π) / L) .* sin.(φ),
                    T(0.4) .* (2 * T(π) / L) .* cos.(φ)))
        end
        bcs = (t, p) -> (left = (u = T[0.5, 0.0], v = T[0.0, 0.2], w = T[0.0, 0.4]),
            right = (u = T[0.5, 0.0], v = T[0.0, 0.2], w = T[0.0, 0.4]))
        return LagrangianPDEProblem(d; D = 2, ics_function = ics, bcs_function = bcs,
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = span,
            xstep = L / 16, params = (c = T(0.7),),
            forcing = (t, x, p) -> (T(0.2) * cos(t + x), T(-0.15) * sin(t - x)))
    end

    @testset "T = $T" for T in (Float64, Float32)
        span = (T(0.5), T(2.0))
        rng = Xoshiro(20261217)
        randT(n) = T[randn(rng) for _ in 1:n]
        probs = (
            sg = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = span),
            layer = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
            coupled = coupled_periodic_problem(T, span)
        )

        # nθ = 0: zero-parameter chain integrates cleanly under gauge_check = false and explicit f_abstol
        @testset "nθ = 0, derivatives = $deriv" for deriv in (:forwarddiff, :symbolic)
            ansatz0 = ansatz0_map[deriv]
            prob0 = probs.sg
            m0 = MethodOfLines(ansatz0, T[]; gauge_check = false)
            nodes0, weights0 = MSI.nested_quadrature(ansatz0, prob0)
            g0 = T[]
            MSI.action_gradient!(
                g0, m0, prob0, nodes0, weights0, T[], T[], T[], T(0.025), Val(1))
            MSI.action_gradient!(
                g0, m0, prob0, nodes0, weights0, T[], T[], T[], T(0.025), Val(2))
            MSI.velocity_gradient!(g0, m0, prob0, nodes0, weights0, T[], T[], T[], zero(T))
            J0 = MSI.tangent_map(m0, prob0, nodes0, T[])
            @test size(J0) == (length(nodes0), 0)
            assert_no_upcast(J0, T)
            res0 = integrate(prob0, m0; f_abstol = 16 * eps(T))
            @test length(res0.stats.converged) == 2
            @test all(res0.stats.converged)
            assert_no_upcast(res0.solution.u[end], T)
        end

        @testset "$name, deriv = $deriv" for (name, nθ, pkind, anchor, μ, deriv, ansatz) in ansatz_specs
            prob = getproperty(probs, pkind)
            θ0 = T(0.35) .+ T(0.2) .* randT(nθ)
            θa = θ0 .+ T(0.15) .* randT(nθ)
            θb = θa .+ T(0.12) .* randT(nθ)
            θ̇ = T(0.25) .* randT(nθ)
            tm = T(0.025)
            m = MethodOfLines(ansatz, θ0; anchor, μ = T(μ), gauge_check = false)
            nodes, weights = MSI.nested_quadrature(ansatz, prob)

            # action_gradient! Val(1) and Val(2) vs scalar 1-partial ForwardDiff.gradient(step_action)
            g1 = similar(θa)
            g2 = similar(θb)
            MSI.action_gradient!(g1, m, prob, nodes, weights, θ0, θa, θb, tm, Val(1))
            MSI.action_gradient!(g2, m, prob, nodes, weights, θ0, θa, θb, tm, Val(2))
            f_a = ϑ -> step_action(m, prob, nodes, weights, θ0, ϑ, θb, tm)
            f_b = ϑ -> step_action(m, prob, nodes, weights, θ0, θa, ϑ, tm)
            ref1 = ForwardDiff.gradient(f_a, θa,
                ForwardDiff.GradientConfig(f_a, θa, ForwardDiff.Chunk{1}()))
            ref2 = ForwardDiff.gradient(f_b, θb,
                ForwardDiff.GradientConfig(f_b, θb, ForwardDiff.Chunk{1}()))
            @test agrees(g1, ref1, 8 * eps(T))
            @test !agrees(moved_largest(ref1, 9 * eps(T)), ref1, 8 * eps(T))
            @test agrees(g2, ref2, 8 * eps(T))
            @test !agrees(moved_largest(ref2, 9 * eps(T)), ref2, 8 * eps(T))
            assert_no_upcast(g1, T)
            assert_no_upcast(g2, T)

            # velocity_gradient! vs scalar 1-partial ForwardDiff.gradient(averaged_lagrangian)
            gv = similar(θ̇)
            MSI.velocity_gradient!(gv, m, prob, nodes, weights, θ0, θa, θ̇, tm)
            f_v = ϑ̇ -> MSI.averaged_lagrangian(m, prob, nodes, weights, θ0, θa, ϑ̇, tm)
            refv = ForwardDiff.gradient(f_v, θ̇,
                ForwardDiff.GradientConfig(f_v, θ̇, ForwardDiff.Chunk{1}()))
            @test agrees(gv, refv, 8 * eps(T))
            assert_no_upcast(gv, T)

            # tangent_map vs scalar 1-partial ForwardDiff.jacobian on nested_field
            J = MSI.tangent_map(m, prob, nodes, θa)
            D = components(prob)
            n = length(nodes)
            layout = m.layout
            pspan = prob.xspan
            f_field = ϑ -> begin
                ps = unflatten(layout, ϑ)
                out = Vector{eltype(ϑ)}(undef, D * n)
                for i in 1:n
                    u = MSI.nested_field(ansatz, ps, nodes[i], pspan)
                    for d in 1:D
                        out[(d - 1) * n + i] = u[d]
                    end
                end
                out
            end
            Jref = ForwardDiff.jacobian(f_field, θa,
                ForwardDiff.JacobianConfig(f_field, θa, ForwardDiff.Chunk{1}()))
            @test agrees(J, Jref, 8 * eps(T))
            @test !agrees(moved_largest(Jref, 9 * eps(T)), Jref, 8 * eps(T))
            assert_no_upcast(J, T)

            # ForwardDiff.hessian(averaged_lagrangian) and ForwardDiff.jacobian(residual!)
            hcfg = ForwardDiff.HessianConfig(f_v, θ̇, ForwardDiff.Chunk{1}())
            H = ForwardDiff.hessian(f_v, θ̇, hcfg)
            @test size(H) == (nθ, nθ)
            @test all(isfinite, H)
            assert_no_upcast(H, T)

            int = GeometricIntegrator(prob, m)
            c = cache(int)
            sol = current(solutionstep(int, GeometricSolution(prob)[0]))
            ps_prob = parameters(gproblem(int))
            copyto!(c.θ, θa)
            tm_step = MSI.step_midtime(prob, sol)
            res_f = (b, y) -> MSI.residual!(b, y, sol, ps_prob, int)
            jcfg = ForwardDiff.JacobianConfig(res_f, similar(θb), θb,
                ForwardDiff.Chunk{1}())
            Jres = ForwardDiff.jacobian(res_f, similar(θb), θb, jcfg)
            ref_f = y -> begin
                inner_f = ϑ -> step_action(
                    m, prob, c.nodes, c.weights, c.θ0, ϑ, y, tm_step)
                ForwardDiff.gradient(inner_f, c.θ,
                    ForwardDiff.GradientConfig(inner_f, c.θ, ForwardDiff.Chunk{1}()))
            end
            jref_cfg = ForwardDiff.JacobianConfig(ref_f, θb, ForwardDiff.Chunk{1}())
            Jres_ref = ForwardDiff.jacobian(ref_f, θb, jref_cfg)
            @test agrees(Jres, Jres_ref, 16 * eps(T))
            assert_no_upcast(Jres, T)

            # Outer ForwardDiff.jacobian over velocity_gradient! with cached embeddings, whose
            # outer Dual caps the inner chunk width at 1, against the Hessian
            @test MSI._action_chunk_cap(T) === Val(MSI.MOL_CHUNK_SIZE)
            @test MSI._action_chunk_cap(ForwardDiff.Dual{Nothing, T, 1}) === Val(1)
            vel_f = (b, v) -> MSI.velocity_gradient!(
                b, m, prob, c.nodes, c.weights, c.θ0, θa, v, tm_step, c.node_embeddings)
            Jv = ForwardDiff.jacobian(vel_f, similar(θ̇), θ̇,
                ForwardDiff.JacobianConfig(vel_f, similar(θ̇), θ̇, ForwardDiff.Chunk{1}()))
            @test agrees(Jv, H, 16 * eps(T))
            assert_no_upcast(Jv, T)

            # Aliasing output with read inputs across multi-chunk nθ (e.g. 5 = 4+1, 10 = 8+2)
            if nθ in (5, 10)
                θa_al = copy(θa)
                MSI.action_gradient!(θa_al, m, prob, nodes, weights, θ0, θa_al, θb, tm,
                    Val(1))
                @test agrees(θa_al, ref1, 8 * eps(T))

                θb_al = copy(θb)
                MSI.action_gradient!(θb_al, m, prob, nodes, weights, θ0, θa, θb_al, tm,
                    Val(2))
                @test agrees(θb_al, ref2, 8 * eps(T))

                θ0_al = copy(θ0)
                MSI.action_gradient!(θ0_al, m, prob, nodes, weights, θ0_al, θa, θb, tm,
                    Val(1))
                @test agrees(θ0_al, ref1, 8 * eps(T))

                θ̇_al = copy(θ̇)
                MSI.velocity_gradient!(θ̇_al, m, prob, nodes, weights, θ0, θa, θ̇_al, tm)
                @test agrees(θ̇_al, refv, 8 * eps(T))

                θ_al = copy(θa)
                MSI.velocity_gradient!(θ_al, m, prob, nodes, weights, θ0, θ_al, θ̇, tm)
                @test agrees(θ_al, refv, 8 * eps(T))

                # Overlapping views for action_gradient! and velocity_gradient!
                buf_a = vcat(copy(θa), zeros(T, 2))
                MSI.action_gradient!(view(buf_a, 3:(nθ + 2)), m, prob, nodes, weights,
                    θ0, view(buf_a, 1:nθ), θb, tm, Val(1))
                @test agrees(view(buf_a, 3:(nθ + 2)), ref1, 8 * eps(T))

                buf_v = vcat(copy(θ̇), zeros(T, 2))
                MSI.velocity_gradient!(view(buf_v, 3:(nθ + 2)), m, prob, nodes, weights,
                    θ0, θa, view(buf_v, 1:nθ), tm)
                @test agrees(view(buf_v, 3:(nθ + 2)), refv, 8 * eps(T))

                # An output wrapper without `parent` over the storage of an input counts as
                # aliased
                g_np = NoParentMolVec(copy(θ̇))
                MSI.velocity_gradient!(g_np, m, prob, nodes, weights, θ0, θa, g_np.data, tm)
                @test agrees(g_np.data, refv, 8 * eps(T))
                ga_np = NoParentMolVec(copy(θa))
                MSI.action_gradient!(
                    ga_np, m, prob, nodes, weights, θ0, ga_np.data, θb, tm,
                    Val(1))
                @test agrees(ga_np.data, ref1, 8 * eps(T))

                # g = view(buf, 3:12) overlaps θ0 = view(buf, 1:10) under a positional anchor on
                # every parameter: chunk 1 writes g[7:8], which is θ0[9:10], and chunk 2 reads
                # θ0[9:10] in the anchor, so only the copy of θ0 keeps the gradient right
                if nθ == 10
                    m_pos = MethodOfLines(
                        ansatz, m.parameters, m.layout, 1:nθ, :positional,
                        m.μ, false)
                    f_pos = ϑ -> step_action(m_pos, prob, nodes, weights, θ0, ϑ, θb, tm)
                    ref_pos = ForwardDiff.gradient(f_pos, θa,
                        ForwardDiff.GradientConfig(f_pos, θa, ForwardDiff.Chunk{1}()))
                    buf_0 = vcat(copy(θ0), zeros(T, 2))
                    MSI.action_gradient!(view(buf_0, 3:(nθ + 2)), m_pos, prob, nodes,
                        weights, view(buf_0, 1:nθ), θa, θb, tm, Val(1))
                    @test agrees(view(buf_0, 3:(nθ + 2)), ref_pos, 8 * eps(T))
                end

                # residual!(x, x, ...) aliases b === x
                b_ref = similar(θb)
                MSI.residual!(b_ref, θb, sol, ps_prob, int)
                x_al = copy(θb)
                MSI.residual!(x_al, x_al, sol, ps_prob, int)
                @test agrees(x_al, b_ref, 8 * eps(T))

                # tangent_map! with J aliasing θ via shared backing buffer
                buf_J = zeros(T, D * n * nθ)
                buf_J[1:nθ] .= θa
                J_al = reshape(buf_J, D * n, nθ)
                MSI.tangent_map!(J_al, ansatz, m.layout, nodes, view(buf_J, 1:nθ),
                    map(T, pspan), c.node_embeddings)
                @test agrees(J_al, Jref, 8 * eps(T))
            end
        end
    end
end

@testset "Cached spatial embeddings, sincos, RunningError, and update! safety" begin
    panz = periodic_ansatz(; modes = (1, 3, 5), chain = NestedSymbolicChain(Linear(6, 1)))
    cached_specs = [(name, pkind, θ64, deriv,
                        NestedSymbolicAnsatz(
                            chain; ncells = 6, nq = 4, derivatives = deriv, emb...))
                    for (name, chain, emb, pkind, θ64) in (
        ("Free()", kink_chain(), (; x_boundary = Free()), :sg, [1.2, -0.3]),
        ("Dirichlet()", airy_chain(), (; x_boundary = Dirichlet()), :layer,
        [-1.2, 2.2, 0.3, -0.4, 0.5]),
        ("Periodic()", periodic_chain(), (; x_boundary = Periodic(), modes = (1, 3)), :per,
        [0.5, 0.1, -0.2, 0.4, 0.05, -0.1, 0.15, -0.05]))
                    for deriv in (:forwarddiff, :symbolic)]
    ext_specs = [(pkind, nθ_e,
                     NestedSymbolicAnsatz(
                         chain_e; ncells = 3, nq = 3, derivatives = deriv_e, emb_e...))
                 for (_, chain_e, emb_e, pkind, nθ_e) in (
        ("Free(), nθ = 1", NestedSymbolicChain(Linear(1, 1)), (; x_boundary = Free()),
        :sg, 1),
        ("Dirichlet(), nθ = 5",
        NestedSymbolicChain(PolynomialLayer(1, 5), Linear(5, 1)),
        (; x_boundary = Dirichlet()), :layer, 5),
        ("Periodic(), nθ = 10", NestedSymbolicChain(Linear(10, 1)),
        (; x_boundary = Periodic(), modes = (1, 2, 3, 4, 5)), :sg, 10),
        ("Periodic(), D = 2, nθ = 8", periodic_chain(),
        (; x_boundary = Periodic(), modes = (1, 3)), :per, 8))
                 for deriv_e in (:forwarddiff, :symbolic)]

    @testset "T = $T" for T in (Float64, Float32)
        span = (T(0.5), T(2.0))

        # nested_input(::Periodic, ...) uses sincos cleanly on T, Dual, and RunningError{T}
        x0 = T(1.13)
        φ0 = 2 * T(π) * (x0 - span[1]) / (span[2] - span[1])
        φ′ = 2 * T(π) / (span[2] - span[1])
        expected_feat = T[cos(φ0), sin(φ0), cos(3φ0), sin(3φ0), cos(5φ0), sin(5φ0)]
        expected_slope = T[
            -sin(φ0) * φ′, cos(φ0) * φ′, -3sin(3φ0) * φ′, 3cos(3φ0) * φ′,
            -5sin(5φ0) * φ′, 5cos(5φ0) * φ′]
        feat = MSI.nested_input(Periodic(), panz, x0, span)
        @test agrees(feat, expected_feat, 8 * eps(T))
        assert_no_upcast(feat, T)
        dx = ForwardDiff.Dual(x0, one(T))
        feat_d = MSI.nested_input(Periodic(), panz, dx, span)
        @test feat_d isa Vector{ForwardDiff.Dual{Nothing, T, 1}}
        @test agrees(ForwardDiff.value.(feat_d), expected_feat, 8 * eps(T))
        @test agrees(ForwardDiff.partials.(feat_d, 1), expected_slope, 8 * eps(T))
        re_x = MSI.RunningError{T}(x0, abs(x0))
        feat_re = MSI.nested_input(Periodic(), panz, re_x, span)
        @test feat_re isa Vector{MSI.RunningError{T}}
        @test all(e -> e.bound > 0, feat_re)

        probs = (
            sg = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
                xspan = span),
            layer = LinearLayer.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05)),
            per = PeriodicVectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
                timestep = T(0.05))
        )

        @testset "$name, deriv = $deriv" for (name, pkind, θ64, deriv, ansatz) in cached_specs
            prob = getproperty(probs, pkind)
            θ = T.(θ64)
            m = MethodOfLines(ansatz, θ; gauge_check = false)
            int = GeometricIntegrator(prob, m)
            c = cache(int)
            sol = current(solutionstep(int, GeometricSolution(prob)[0]))
            ps_prob = parameters(gproblem(int))
            x = c.θ .+ T(0.02) .* T[isodd(i) ? one(T) : -one(T) for i in eachindex(c.θ)]
            b_cached = similar(x)
            MSI.residual!(b_cached, x, sol, ps_prob, int)
            tm = MSI.step_midtime(prob, sol)
            b_uncached = ForwardDiff.gradient(
                ϑ -> step_action(m, prob, c.nodes, c.weights, c.θ0, ϑ, x, tm), c.θ) .+ c.p
            @test agrees(b_cached, b_uncached, 8 * eps(T))
            assert_no_upcast(b_cached, T)

            # field_state! with cached embeddings matches uncached field_state! on u, v, w
            D = components(prob)
            n = length(c.nodes)
            uc, vc, wc = zeros(T, D * n), zeros(T, D * n), zeros(T, D * n)
            uu, vu, wu = zeros(T, D * n), zeros(T, D * n), zeros(T, D * n)
            θ̇ = T[T(0.1) * (isodd(i) ? 1 : -1) for i in eachindex(c.θ)]
            MSI.field_state!(uc, vc, wc, m, prob, c.nodes, x, θ̇, c.node_embeddings)
            MSI.field_state!(uu, vu, wu, m, prob, c.nodes, x, θ̇)
            @test agrees(uc, uu, 8 * eps(T))
            @test agrees(vc, vu, 8 * eps(T))
            @test agrees(wc, wu, 8 * eps(T))
            assert_no_upcast(uc, T)
            assert_no_upcast(vc, T)
            assert_no_upcast(wc, T)

            # Cache{RunningError{T}} caches node_embeddings in RunningError{T} arithmetic
            # (leaving grid_embeddings empty since update! runs in T alone)
            c_re = MSI.Cache{MSI.RunningError{T}}(prob, m)
            @test !isempty(c_re.node_embeddings.input)
            @test isempty(c_re.grid_embeddings.input)

            # Cached tangent_map preserves Float32 even when given Float64 SpatialEmbeddings
            if T === Float32
                embed64 = MSI.spatial_embeddings(Float64, ansatz, c.nodes, prob.xspan)
                embed32_ref = MSI.SpatialEmbeddings{Float32}(
                    Float32.(embed64.input), Float32.(embed64.slope),
                    Float32.(embed64.B), Float32.(embed64.B′))
                J_mixed = MSI.tangent_map(m, prob, c.nodes, x, embed64)
                J_ref32 = MSI.tangent_map(m, prob, c.nodes, x, embed32_ref)
                @test agrees(J_mixed, J_ref32, 8 * eps(T))
                assert_no_upcast(J_mixed, Float32)
                J_any = Matrix{Any}(undef, D * n, length(x))
                MSI.tangent_map!(J_any, ansatz, m.layout, c.nodes, x,
                    map(Float32, prob.xspan), embed64)
                @test all(v -> v isa Float32, J_any)
                u_ref32, v_ref32, w_ref32 = zeros(Float32, D * n), zeros(Float32, D * n),
                zeros(Float32, D * n)
                MSI.field_state!(
                    u_ref32, v_ref32, w_ref32, m, prob, c.nodes, x, θ̇, embed32_ref)
                u_any = Vector{Any}(undef, D * n)
                v_any = Vector{Any}(undef, D * n)
                w_any = Vector{Any}(undef, D * n)
                MSI.field_state!(u_any, v_any, w_any, m, prob, c.nodes, x, θ̇, embed64)
                @test all(val -> val isa Float32, u_any)
                @test all(val -> val isa Float32, v_any)
                @test all(val -> val isa Float32, w_any)
                @test agrees(Float32.(u_any), u_ref32, 8 * eps(T))
                @test agrees(Float32.(v_any), v_ref32, 8 * eps(T))
                @test agrees(Float32.(w_any), w_ref32, 8 * eps(T))
            end

            # MethodOfLines entry points promote cleanly when passed RunningError node_embeddings
            # with plain T parameter vectors
            g_ag_re = zeros(MSI.RunningError{T}, length(x))
            MSI.action_gradient!(
                g_ag_re, m, prob, c.nodes, c.weights, c.θ0, c.θ, x, tm, Val(1),
                c_re.node_embeddings)
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), g_ag_re)
            @test any(e -> e.bound > zero(T), g_ag_re)
            g_vg_re = zeros(MSI.RunningError{T}, length(x))
            MSI.velocity_gradient!(g_vg_re, m, prob, c.nodes, c.weights, c.θ0, x, θ̇, tm,
                c_re.node_embeddings)
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), g_vg_re)
            @test any(e -> e.bound > zero(T), g_vg_re)
            J_re = MSI.tangent_map(m, prob, c.nodes, x, c_re.node_embeddings)
            @test J_re isa Matrix{MSI.RunningError{T}}
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), J_re)
            u_re = zeros(MSI.RunningError{T}, D * n)
            v_re = zeros(MSI.RunningError{T}, D * n)
            w_re = zeros(MSI.RunningError{T}, D * n)
            MSI.field_state!(u_re, v_re, w_re, m, prob, c.nodes, x, θ̇, c_re.node_embeddings)
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), u_re)
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), v_re)
            @test all(e -> isfinite(e.value) && e.bound ≥ zero(T), w_re)
            @test agrees(getfield.(u_re, :value), uc, 8 * eps(T))
            @test agrees(getfield.(v_re, :value), vc, 8 * eps(T))
            @test agrees(getfield.(w_re, :value), wc, 8 * eps(T))

            # RunningError roundoff_bound uses Cache{RunningError{T}}.node_embeddings, matching
            # running_bound with c_re.node_embeddings to round-off and tracking uncached bounds.
            β_cached = MSI.roundoff_bound(x, sol, ps_prob, int)
            b_re = zeros(MSI.RunningError{T}, length(x))
            z_re = zeros(MSI.RunningError{T}, length(x))
            F_re_cached = (b, z) -> begin
                MSI.action_gradient!(
                    b, m, prob, c.nodes, c.weights, c.θ0, c.θ, z, tm, Val(1),
                    c_re.node_embeddings)
                b .+= c.p
            end
            β_re_ref = MSI.running_bound(F_re_cached, b_re, z_re, x, Inf)
            F_uncached = (b, z) -> begin
                MSI.action_gradient!(
                    b, m, prob, c.nodes, c.weights, c.θ0, c.θ, z, tm, Val(1))
                b .+= c.p
            end
            β_uncached = MSI.running_bound(F_uncached, b_re, z_re, x, Inf)
            @test β_cached isa T
            @test isapprox(β_cached, β_re_ref; rtol = 8 * eps(T))
            @test isapprox(β_cached, β_uncached; rtol = T(0.1))

            # Cache scratch buffers are pairwise distinct from state vectors (no aliasing)
            @test c.residual_scratch !== c.x
            @test c.momentum_scratch !== c.p
            @test c.θm_scratch !== c.θ
            @test c.θ̇_scratch !== c.θ
            @test c.θm_scratch !== c.θ̇_scratch
            @test c.momentum_scratch !== c.θm_scratch

            # update! that fails on a solution of the wrong size leaves c.p, c.θ, and c.steps
            # intact; it has already written the trace and the anchor
            p_before = copy(c.p)
            θ_before = copy(c.θ)
            steps_before = c.steps
            bad_sol = (t = sol.t, u = T[], v = T[], w = T[])
            @test_throws r"^DimensionMismatch: field_state!: u, v, w have lengths" MSI.update!(
                bad_sol, ps_prob, x, int)
            @test c.p == p_before
            @test c.θ == θ_before
            @test c.steps == steps_before
        end

        # Extreme values (floatmax/1.5, Inf, NaN) preserve element type T across boundaries,
        # multi-chunk AD, D = 1/2, :forwarddiff/:symbolic, action/velocity gradients, and tangent_map
        for (pkind_e, nθ_e, a_e) in ext_specs
            prob_e = getproperty(probs, pkind_e)
            θ0_e = fill(T(0.25), nθ_e)
            m_e = MethodOfLines(a_e, θ0_e; gauge_check = false)
            int_e = GeometricIntegrator(prob_e, m_e)
            c_e = cache(int_e)
            sol_e = current(solutionstep(int_e, GeometricSolution(prob_e)[0]))
            ps_e = parameters(gproblem(int_e))
            for bad in (floatmax(T) / T(1.5), T(Inf), T(NaN))
                xbad = fill(bad, nθ_e)
                b_e = similar(xbad)
                MSI.residual!(b_e, xbad, sol_e, ps_e, int_e)
                assert_no_upcast(b_e, T)
                g2_e = similar(xbad)
                MSI.action_gradient!(g2_e, m_e, prob_e, c_e.nodes, c_e.weights, θ0_e,
                    θ0_e, xbad, T(0.025), Val(2), c_e.node_embeddings)
                assert_no_upcast(g2_e, T)
                gv_e = similar(xbad)
                MSI.velocity_gradient!(gv_e, m_e, prob_e, c_e.nodes, c_e.weights, θ0_e,
                    θ0_e, xbad, T(0.025), c_e.node_embeddings)
                assert_no_upcast(gv_e, T)
                J_e = MSI.tangent_map(m_e, prob_e, c_e.nodes, xbad, c_e.node_embeddings)
                assert_no_upcast(J_e, T)
            end
        end
    end
end

@testset "MethodOfLines node state at D = 3 and D = 4" begin
    # D = 3 takes the tuple node state and D = 4 the buffer node state, uncached and cached. The
    # reference reads u from nested_field, w by ForwardDiff in x and v by ForwardDiff along θ̇.
    function vector_problem(::Type{T}, D, span) where {T}
        d = VectorWave.vector_density(; params = (c = T(0.7),), D, m = T(0.3), β = T(0.4))
        a, b = span
        L = b - a
        k = 2 * T(π) / L
        amp = T[0.5, 0.4, 0.3, 0.2][1:D]
        ics = (x, p) -> begin
            φ = k .* (x .- a)
            (u = hcat((amp[i] .* cos.(i .* φ) for i in 1:D)...),
                v = hcat((amp[i] .* sin.(i .* φ) for i in 1:D)...),
                w = hcat((-i * k * amp[i] .* sin.(i .* φ) for i in 1:D)...))
        end
        side = (u = amp, v = zeros(T, D), w = zeros(T, D))
        return LagrangianPDEProblem(d; D, ics_function = ics,
            bcs_function = (t, p) -> (left = side, right = side),
            timespan = (zero(T), T(0.1)), timestep = T(0.05), xspan = span,
            xstep = L / 16, params = (c = T(0.7),),
            forcing = (t, x, p) -> ntuple(i -> T(i) / 10 * cos(t + i * x), D))
    end

    function reference_lagrangian(m, prob, nodes, weights, θ, θ̇, t)
        a = m.ansatz
        span = prob.xspan
        D = components(prob)
        field(x, ϑ) = MSI.nested_field(a, unflatten(m.layout, ϑ), x, span)
        total = zero(promote_type(eltype(θ), eltype(θ̇)))
        for r in eachindex(nodes)
            xr = nodes[r]
            u = field(xr, θ)
            w = ForwardDiff.derivative(x -> field(x, θ), xr)
            v = ForwardDiff.derivative(s -> field(xr, θ .+ s .* θ̇), zero(eltype(θ)))
            density = MSI.node_lagrangian(prob.density, u, v, w,
                MSI.point_parameters(prob.params, xr))
            f = MSI.forcing_value(prob, t, xr)
            for d in 1:D
                density += MSI.forcing_component(prob, f, d) * u[d]
            end
            total += weights[r] * density
        end
        return total
    end

    vec_ansätze = Dict(
        (D, deriv) => NestedSymbolicAnsatz(
            NestedSymbolicChain(Linear(6, D)); x_boundary = Periodic(),
            modes = (1, 2, 3), ncells = 4, nq = 4, derivatives = deriv)
    for D in (3, 4), deriv in (:forwarddiff, :symbolic))

    @testset "T = $T, D = $D, deriv = $deriv" for T in (Float64, Float32), D in (3, 4),
        deriv in (:forwarddiff, :symbolic)
        span = (T(0.5), T(2.0))
        prob = vector_problem(T, D, span)
        a = vec_ansätze[(D, deriv)]
        nθ = 6 * D
        rng = Xoshiro(20261218)
        θ = T[T(0.3) + T(0.2) * randn(rng) for _ in 1:nθ]
        θ̇ = T[T(0.25) * randn(rng) for _ in 1:nθ]
        t = T(0.025)
        m = MethodOfLines(a, θ; gauge_check = false)
        c = cache(GeometricIntegrator(prob, m))
        nodes, weights = c.nodes, c.weights

        L_ref = reference_lagrangian(m, prob, nodes, weights, θ, θ̇, t)
        L = MSI.averaged_lagrangian(m, prob, nodes, weights, c.θ0, θ, θ̇, t)
        @test agrees(L, L_ref, 8 * eps(T))
        @test !agrees(moved_largest([L_ref], 9 * eps(T)), [L_ref], 8 * eps(T))
        assert_no_upcast(L, T)

        f_v = ϑ̇ -> reference_lagrangian(m, prob, nodes, weights, θ, ϑ̇, t)
        refv = ForwardDiff.gradient(f_v, θ̇,
            ForwardDiff.GradientConfig(f_v, θ̇, ForwardDiff.Chunk{1}()))
        for embed in (nothing, c.node_embeddings)
            gv = similar(θ̇)
            MSI.velocity_gradient!(gv, m, prob, nodes, weights, c.θ0, θ, θ̇, t, embed)
            @test agrees(gv, refv, 8 * eps(T))
            assert_no_upcast(gv, T)
        end
        @test !agrees(moved_largest(refv, 9 * eps(T)), refv, 8 * eps(T))
    end
end

struct ZeroBasedMolVec{T, V <: AbstractVector{T}} <: AbstractVector{T}
    data::V
end
Base.size(v::ZeroBasedMolVec) = size(v.data)
Base.axes(v::ZeroBasedMolVec) = (0:(length(v.data) - 1),)
Base.getindex(v::ZeroBasedMolVec, i::Int) = v.data[i + 1]
Base.setindex!(v::ZeroBasedMolVec, x, i::Int) = (v.data[i + 1] = x)
Base.IndexStyle(::Type{<:ZeroBasedMolVec}) = Base.IndexLinear()

@testset "MethodOfLines D1 shape and indexing guards" begin
    a_g = NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 3, nq = 2)
    a_gk = NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(), ncells = 3, nq = 2,
        derivatives = :symbolic)
    a2_pair = Dict(
        deriv => NestedSymbolicAnsatz(
            NestedSymbolicChain(Linear(1, 2)); x_boundary = Free(),
            ncells = 3, nq = 2, derivatives = deriv)
    for deriv in (:forwarddiff, :symbolic))
    @testset "T = $T" for T in (Float64, Float32)
        prob = SineGordon.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
        θ = T[1.1, 0.2]
        m = MethodOfLines(a_g, θ; gauge_check = false)
        nodes, weights = MSI.nested_quadrature(a_g, prob)
        embed = MSI.spatial_embeddings(T, a_g, nodes, prob.xspan)
        bad_embed = MSI.spatial_embeddings(T, a_g, nodes[1:2], prob.xspan)
        zb = ZeroBasedMolVec(copy(θ))

        # spatial_embeddings handles offset vectors cleanly
        ov_nodes = ZeroBasedMolVec(copy(nodes))
        e_ov = MSI.spatial_embeddings(T, a_g, ov_nodes, prob.xspan)
        @test size(e_ov.input) == size(embed.input)
        @test e_ov.input[:, 1] == MSI.nested_embedding(a_g, nodes[1], prob.xspan)[1]

        # action_gradient! shape and 1-based indexing guards
        @test_throws r"^DimensionMismatch: action_gradient!: g has length 0, expected 2$" MSI.action_gradient!(
            T[], m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: θb has length 1, expected 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, zeros(T, 1), T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: θ0 has length 1, expected 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, zeros(T, 1), θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: action_gradient!: nodes has length 6, weights 2$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights[1:2], θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_embed)
        # a slope table or a B′ table of the wrong size alone shows in the message
        bad_slope = MSI.SpatialEmbeddings{T}(
            embed.input, embed.slope[:, 1:2], embed.B, embed.B′)
        @test_throws r"^DimensionMismatch: spatial embeddings have sizes input \(1, 6\), slope \(1, 2\), B 6, B′ 6; expected input and slope \(1, 6\), B and B′ 6$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_slope)
        bad_B′ = MSI.SpatialEmbeddings{T}(embed.input, embed.slope, embed.B, embed.B′[1:3])
        @test_throws r"^DimensionMismatch: spatial embeddings have sizes input \(1, 6\), slope \(1, 6\), B 6, B′ 3; expected input and slope \(1, 6\), B and B′ 6$" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1), bad_B′)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.action_gradient!(
            zb, m, prob, nodes, weights, θ, θ, θ, T(0.025), Val(1))
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.action_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zb, θ, T(0.025), Val(1))

        # velocity_gradient! shape and 1-based indexing guards
        @test_throws r"^DimensionMismatch: velocity_gradient!: g has length 1, expected 2$" MSI.velocity_gradient!(
            zeros(T, 1), m, prob, nodes, weights, θ, θ, θ, T(0.025))
        @test_throws r"^DimensionMismatch: velocity_gradient!: θ has length 1, expected 2$" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zeros(T, 1), θ, T(0.025))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, θ, θ, T(0.025), bad_embed)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.velocity_gradient!(
            zeros(T, 2), m, prob, nodes, weights, θ, zb, θ, T(0.025))

        # tangent_map! shape and 1-based indexing guards (:forwarddiff and :symbolic)
        for a_t in (a_g, a_gk)
            @test_throws r"^DimensionMismatch: tangent_map!: J has size \(1, 2\), expected \(6, 2\)$" MSI.tangent_map!(
                zeros(T, 1, 2), a_t, m.layout, nodes, θ, prob.xspan)
            @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.tangent_map!(
                zeros(T, 6, 2), a_t, m.layout, nodes, θ, prob.xspan, bad_embed)
            @test_throws r"^ArgumentError: offset arrays are not supported" MSI.tangent_map!(
                zeros(T, 6, 2), a_t, m.layout, nodes, zb, prob.xspan)
        end

        # field_state! shape and 1-based indexing guards
        u = zeros(T, length(nodes))
        @test_throws r"^DimensionMismatch: field_state!: u, v, w have lengths \(1, 6, 6\), expected 6$" MSI.field_state!(
            zeros(T, 1), copy(u), copy(u), m, prob, nodes, θ, θ)
        @test_throws r"^DimensionMismatch: field_state!: θ has length 2, θ̇ has length 1$" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, θ, zeros(T, 1))
        @test_throws r"^DimensionMismatch: spatial embeddings have size" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, θ, θ, bad_embed)
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.field_state!(
            copy(u), copy(u), copy(u), m, prob, nodes, zb, θ)
        # a chain of two outputs on a problem of one component, uncached and cached
        for deriv in (:forwarddiff, :symbolic)
            a2 = a2_pair[deriv]
            m2 = MethodOfLines(a2, T[0.3, 0.7]; gauge_check = false)
            x2 = T[0.4]
            for e2 in (nothing, MSI.spatial_embeddings(T, a2, x2, prob.xspan))
                @test_throws r"^DimensionMismatch: field_state!: the ansatz has 2 components and the problem 1$" MSI.field_state!(
                    zeros(T, 1), zeros(T, 1), zeros(T, 1), m2, prob, x2, T[0.3, 0.7],
                    T[0.1, 0.2], e2)
            end
        end

        # update! checks x before mutating scratch/state; _residual_scratch does not resize on wrong len
        int = GeometricIntegrator(prob, m)
        c = cache(int)
        sol = current(solutionstep(int, GeometricSolution(prob)[0]))
        ps_prob = parameters(gproblem(int))
        mom_before = copy(c.momentum_scratch)
        @test_throws r"^DimensionMismatch: update!: x has length 1, expected 2$" MSI.update!(
            sol, ps_prob, zeros(T, 1), int)
        @test c.momentum_scratch == mom_before
        @test_throws r"^ArgumentError: offset arrays are not supported" MSI.update!(
            sol, ps_prob, zb, int)

        n_res_before = length(c.residual_scratch)
        b_wrong = MSI._residual_scratch(c, zeros(T, n_res_before + 3))
        @test length(b_wrong) == n_res_before + 3
        @test length(c.residual_scratch) == n_res_before
        @test MSI._residual_scratch(c, zeros(T, n_res_before)) === c.residual_scratch
    end
end

@testset "MethodOfLines allocation regressions" begin
    # skipped where a run forces --check-bounds=yes
    if Base.JLOptions().check_bounds != 1
        # Concrete function barriers and positive control
        alloc_collect(v::Vector{S}) where {S} = (collect(v); @allocated collect(v))

        function res_alloc(b::B, x::X, sol::S, ps::P, int::I) where {B, X, S, P, I}
            MSI.residual!(b, x, sol, ps, int)
            best = typemax(Int)
            for _ in 1:5
                bytes = @allocated MSI.residual!(b, x, sol, ps, int)
                bytes < best && (best = bytes)
            end
            return best
        end

        function guess_alloc(x::X, sol::S, ps::P, int::I) where {X, S, P, I}
            MSI.guess_residual(x, sol, ps, int)
            best = typemax(Int)
            for _ in 1:5
                bytes = @allocated MSI.guess_residual(x, sol, ps, int)
                bytes < best && (best = bytes)
            end
            return best
        end

        function integrate2_alloc(prob::P, m::M) where {P, M}
            integrate(prob, m)
            int2 = GeometricIntegrator(prob, m)
            return @allocated integrate(int2)
        end

        kink_alloc_ansätze = Dict(
            (ncells, deriv) => NestedSymbolicAnsatz(kink_chain(); x_boundary = Free(),
                ncells, nq = 6, quadrature_span = (-16, 16), derivatives = deriv)
        for ncells in (16, 64), deriv in (:forwarddiff, :symbolic))

        @testset "T = $T" for T in (Float64, Float32)
            @test alloc_collect(T[1, 2, 3]) > 0

            # Residual allocations on the 2-parameter kink stay below the upstream chain/kernel
            # ceiling (K147 in KNOWN_ISSUES.md) in both Float64 and Float32 and both :forwarddiff
            # and :symbolic.
            @testset "kink residual!, deriv = $deriv" for deriv in (:forwarddiff, :symbolic)
                function kink_residual_bytes(ncells)
                    p = SineGordon.problem(
                        T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
                    γ = SineGordon.lorentz_factor(p.params)
                    a = kink_alloc_ansätze[(ncells, deriv)]
                    m = MethodOfLines(a, [γ, zero(T)])
                    int = GeometricIntegrator(p, m)
                    x = copy(nlsolution(cache(int)))
                    b = similar(x)
                    return res_alloc(b, x, nothing, parameters(gproblem(int)), int)
                end
                b96 = kink_residual_bytes(16)
                b384 = kink_residual_bytes(64)
                @test b96 < (deriv === :forwarddiff ? 90_000 : 25_000)
                @test b384 < (deriv === :forwarddiff ? 350_000 : 80_000)
            end

            # guess_residual reuses c.residual_scratch (no extra Vector allocation over residual!):
            # at nθ = 10, allocating similar(x) adds 128 B (Float64) / 80 B (Float32), far above 32 B.
            p_g = SineGordon.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
            a_g10 = NestedSymbolicAnsatz(NestedSymbolicChain(Linear(10, 1));
                x_boundary = Periodic(), modes = (1, 2, 3, 4, 5), ncells = 4, nq = 4)
            θ_g10 = T[0.2 + 0.01 * i for i in 1:10]
            m_g10 = MethodOfLines(a_g10, θ_g10; gauge_check = false)
            int_g = GeometricIntegrator(p_g, m_g10)
            x_g = copy(nlsolution(cache(int_g)))
            b_g = similar(x_g)
            ps_g = parameters(gproblem(int_g))
            @test guess_alloc(x_g, nothing, ps_g, int_g) ≤
                  res_alloc(b_g, x_g, nothing, ps_g, int_g) + 32

            # 2-step integrate allocations on the 8-parameter periodic rotating wave stay below
            # 5 MB in Float64 and 2.5 MB in Float32.
            prob_2 = PeriodicVectorWave.problem(
                T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05))
            a_2 = NestedSymbolicAnsatz(periodic_chain(); x_boundary = Periodic(),
                modes = (1, 3), ncells = 16, nq = 4)
            θ_2 = T[0.5, 0.1, -0.2, 0.4, 0.05, -0.1, 0.15, -0.05]
            m_2 = MethodOfLines(a_2, θ_2; gauge_check = false)
            b_2step = integrate2_alloc(prob_2, m_2)
            @test b_2step < (T === Float64 ? 5_000_000 : 2_500_000)
        end
    end
end
