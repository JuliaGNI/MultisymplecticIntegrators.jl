using GeometricBase: parameters, timesteps
using GeometricIntegratorsBase: GeometricIntegrator, cache, current, history,
                                integrate_step!, reset!, solutionstep
using GeometricSolutions: GeometricSolution
using LinearAlgebra: eigvals
using MultisymplecticIntegrators
using Test

const M = MultisymplecticIntegrators

include("../helpers/testsetup.jl")
include("../helpers/manufactured.jl")

# Assemble the exact one-step linear propagation matrix of `SpaceTimeGalerkin` with
# `linear_solver = true` on homogeneous `Wave` (`c = 0.5`, `xspan = (0, 1)`), preserving `T`.
function one_step_propagation_matrix(::Type{T}, coupling, boundary, p::Integer,
        cfl::Real, nx::Integer; n = nothing) where {T}
    Δx = one(T) / nx
    h = T(cfl) * Δx / T(0.5)
    problem = Wave.problem(T = T, timespan = (zero(T), 2 * h), timestep = h, xstep = Δx)
    ansatz = TensorBSplineAnsatz(degree = p, ncells = (1, nx), xspan = (zero(T), one(T)),
        x_boundary = boundary, n = n)
    method = SpaceTimeGalerkin(ansatz, coupling; linear_solver = true)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    sol = GeometricSolution(problem)
    ss = solutionstep(int, sol[0])
    reset!(ss, timesteps(sol)[1])
    params = parameters(problem)
    # One warm step to factorise the held linear solver and leave `c.steps ≥ 1`
    integrate_step!(current(ss), history(ss), params, int)

    nx_b = M.nspace_functions(ansatz)
    if coupling isa CoefficientRestriction
        m = 2 * nx_b
        A = zeros(T, m, m)
        for k in 1:m
            fill!(c.ansatz.top, zero(T))
            fill!(c.coupling.flux, zero(T))
            if k ≤ nx_b
                c.ansatz.top[k, 1] = one(T)
            else
                c.coupling.flux[k - nx_b, 1] = one(T)
            end
            c.steps = 1
            reset!(ss, timesteps(sol)[2])
            integrate_step!(current(ss), history(ss), params, int)
            A[1:nx_b, k] .= view(c.ansatz.top, :, 1)
            A[(nx_b + 1):m, k] .= view(c.coupling.flux, :, 1)
        end
        return A
    else
        nλ = size(c.coupling.top_multiplier, 1)
        m = nx_b + nλ
        A = zeros(T, m, m)
        trace_val = c.ansatz.trace.value
        for k in 1:m
            fill!(c.trace_u, zero(T))
            fill!(c.coupling.top_multiplier, zero(T))
            if k ≤ nx_b
                c.trace_u[:, 1] .= view(trace_val, :, k)
            else
                c.coupling.top_multiplier[k - nx_b, 1] = one(T)
            end
            c.steps = 1
            reset!(ss, timesteps(sol)[2])
            integrate_step!(current(ss), history(ss), params, int)
            A[1:nx_b, k] .= view(c.ansatz.top, :, 1)
            A[(nx_b + 1):m, k] .= view(c.coupling.top_multiplier, :, 1)
        end
        return A
    end
end

function one_step_spectral_radius(::Type{T}, coupling, boundary, p::Integer,
        cfl::Real, nx::Integer; n = nothing) where {T}
    A = one_step_propagation_matrix(T, coupling, boundary, p, cfl, nx; n = n)
    assert_no_upcast(A, T)
    return maximum(abs, eigvals(A))
end

# `Wave` at its defaults: `c = 0.5` on `[0, 1]`, the standing wave of period `2l/c = 4`. With `nx`
# space cells, `c·h/Δx = 0.5 · h · nx`.

# The `L²` errors of a run's top traces against the exact solution, one per step.
function trace_errors(problem, ansatz, result, h)
    nodes = space_quadrature_nodes(ansatz)
    weights = M.space_quadrature_weights(ansatz)
    return [l2_norm(weights,
                result.traces[n].u .-
                problem.solutions.u(n * h, nodes, parameters(problem)),
                1)
            for n in eachindex(result.traces)]
end

@testset "Long-time energy and the bound" begin
    @testset "ten periods of $name without drift" for (name, coupling, boundary) in COUPLINGS
        (; h, tend, nx, p) = LONG_TIME
        run = wave_run(coupling, boundary, p, h, nx, round(Int, tend / h))
        @test length(run.result.traces) == 800
        @test all_steps_converge(run.result, run.int)
        periods = energy_periods(slab_run_energies(run, h)..., h, tend)
        @test periods.last_period ≤ 2 * periods.first_period
        @info("long-time energy, $name, p = $p, nx = $nx, h = $h, t = $tend", periods...,
            run_metadata()...)
    end

    @testset "ten periods of the box scheme without drift" begin
        (; h, tend, box_xstep) = LONG_TIME
        run = box_wave_run(h, tend, box_xstep)
        @test length(run.result.traces) == 800
        @test all_steps_converge(run.result, run.int)
        periods = energy_periods(box_run_energies(run, h)..., h, tend)
        @test periods.last_period ≤ 2 * periods.first_period
        @info("long-time energy, box scheme, xstep = $box_xstep, h = $h, t = $tend",
            periods..., run_metadata()...)
    end

    @testset "below the bound, $name, p = $p" for (name, coupling, boundary) in COUPLINGS,
        p in (1, 2)
        # `c·h/Δx = 0.9`, 80 steps: the error stays at the size of a stable run's.
        run = wave_run(coupling, boundary, p, 0.09, 20, 80)
        @test length(run.result.traces) == 80
        @test all_steps_converge(run.result, run.int)
        errors = trace_errors(run.problem, run.ansatz, run.result, 0.09)
        largest = maximum(errors)
        @test largest ≤ 1e-2
        @info("below the bound, $name, p = $p, c·h/Δx = 0.9, 80 steps", largest,
            first=errors[1], ratio=largest/errors[1], run_metadata()...)
    end

    @testset "above the old bound, $name, p = $p" for (name, coupling, boundary) in COUPLINGS,
        p in (1, 2)
        # `c·h/Δx = 4`, 40 steps: unconditionally stable under the default `n_t = p` time rule.
        run = wave_run(coupling, boundary, p, 0.4, 20, 40)
        @test length(run.result.traces) == 40
        @test all_steps_converge(run.result, run.int)
        largest = maximum(trace_errors(run.problem, run.ansatz, run.result, 0.4))
        @test largest ≤ (p == 1 ? 0.5 : 0.05)
        @info("above the old bound, $name, p = $p, c·h/Δx = 4, 40 steps", largest,
            run_metadata()...)
    end

    @testset "spectral radius of the one-step map, $T" for T in (Float64, Float32)
        tol = T === Float64 ? T(1e-12) : T(1e-5)
        @testset "$name, p = $p" for (name, coupling, boundary) in COUPLINGS, p in (1, 2)

            for cfl in (0.5, 1, 2, 4, 8, 16)
                ρ = one_step_spectral_radius(T, coupling, boundary, p, cfl, 20)
                @test typeof(ρ) === T
                @test ρ ≤ one(T) + tol
            end
            # Negative control: explicit legacy full-rank rule n = (p + 1, p + 1) is unstable at cfl = 4
            ρ_legacy = one_step_spectral_radius(
                T, coupling, boundary, p, 4, 20; n = (p + 1, p + 1))
            @test typeof(ρ_legacy) === T
            @test ρ_legacy > T(3.0)
        end
    end
end
