using GeometricBase: parameters, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, nlsolution, residual!
import GeometricSolvers
using ForwardDiff
using JET
using LinearAlgebra: cond, norm
using MultisymplecticIntegrators
using Random: Xoshiro
using SimpleSplines
using Symbolics
using Test

include("../helpers/testsetup.jl")

const MSI = MultisymplecticIntegrators

# Smooth graded periodic mesh on `[0, 2π]` concentrating cells near `x_center` with strength `beta`.
function graded_periodic_mesh(::Type{T}, ncells_x::Integer, x_center::T;
        beta::T = T(0.68)) where {T <: AbstractFloat}
    L = T(2π)
    pts = Vector{T}(undef, ncells_x + 1)
    for i in 0:ncells_x
        s = T(i) / T(ncells_x)
        pts[i + 1] = L * (s - beta * sin(2 * T(π) * (s - x_center / L)) / (2 * T(π)))
    end
    pts[1] = zero(T)
    pts[end] = L
    return GeneralMesh(pts)
end

# The test's own warp functions and their slopes, written from the closed forms of the warp.
function test_psi(periodic::Bool, k::Integer, ξ, a, L)
    if periodic
        k == 1 && return one(ξ)
        m = k ÷ 2
        κ = 2 * oftype(L, π) * m / L
        θ = κ * (ξ - a)
        return iseven(k) ? sin(θ) / κ : (1 - cos(θ)) / κ
    end
    κ = oftype(L, π) * k / L
    return sin(κ * (ξ - a)) / κ
end

function test_dpsi(periodic::Bool, k::Integer, ξ, a, L)
    if periodic
        k == 1 && return zero(ξ)
        m = k ÷ 2
        θ = 2 * oftype(L, π) * m / L * (ξ - a)
        return iseven(k) ? cos(θ) : sin(θ)
    end
    return cos(oftype(L, π) * k / L * (ξ - a))
end

function test_phi(periodic, g, ξ, a, L)
    ξ + sum(g[k] * test_psi(periodic, k, ξ, a, L) for k in eachindex(g))
end

# The periodic Sine-Gordon pulse of the sibling's energy testset.
function sg_problem(::Type{T}; h = T(0.04), tend = T(0.8)) where {T}
    L = T(2π)
    f(x) = T(0.8) * exp(T(-8) * (one(T) - cos(x - T(π))))
    df(x) = T(-6.4) * sin(x - T(π)) * exp(T(-8) * (one(T) - cos(x - T(π))))
    sols = (u = field_exact((t, x, p) -> f(x), 1),
        v = field_exact((t, x, p) -> -T(0.4) * df(x), 1),
        w = field_exact((t, x, p) -> df(x), 1))
    return LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
        ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), L)),
        timespan = (zero(T), tend), timestep = h, xspan = (zero(T), L), xstep = L / 64,
        params = (c = one(T),))
end

# The sharp two-peak periodic pulse of the sibling's transport testset, and its profile.
function transport_pulse(x::T) where {T}
    exp(T(-22) * (one(T) - cos(x - T(π)))) +
    T(0.6) * exp(T(-35) * (one(T) - cos(x - (T(π) + T(0.35)))))
end

function lt_problem(::Type{T}) where {T}
    L = T(2π)
    f = transport_pulse
    df(x) = ForwardDiff.derivative(f, x)
    sols = (u = field_exact((t, x, p) -> (f(x - p.c * t), zero(T)), 2),
        v = field_exact((t, x, p) -> (-p.c * df(x - p.c * t), zero(T)), 2),
        w = field_exact((t, x, p) -> (df(x - p.c * t), zero(T)), 2))
    return LagrangianPDEProblem(LinearTransport.density(); D = 2,
        ics_function = (x, p) -> field_initial_data(sols, x, p, 2, zero(T)),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 2, (zero(T), L)),
        solutions = sols, timespan = (zero(T), T(2)), timestep = T(0.1),
        xspan = (zero(T), L), xstep = L / 256, params = (c = one(T),))
end

# A periodic Gaussian pulse on `(0, 1)`, transported at speed 1 together with the adjoint field
# `A sin 2πx`, over 20 steps.
function adjoint_problem(::Type{T}, A) where {T}
    σ, τ = T(0.04), 2 * T(π)
    offset(x) = mod(x, one(x)) - one(x) / 2
    pulse(x) = exp(-offset(x)^2 / (2 * σ^2))
    dpulse(x) = -offset(x) / σ^2 * pulse(x)
    ψ(x) = A * sin(τ * x)
    dψ(x) = A * τ * cos(τ * x)
    sols = (u = field_exact((t, x, p) -> (pulse(x - t), ψ(x - t)), 2),
        v = field_exact((t, x, p) -> (-dpulse(x - t), -dψ(x - t)), 2),
        w = field_exact((t, x, p) -> (dpulse(x - t), dψ(x - t)), 2))
    params = (c = one(T),)
    return LagrangianPDEProblem(LinearTransport.density(; params); D = 2,
        ics_function = (x, p) -> field_initial_data(sols, x, p, 2, zero(T)),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 2, (zero(T), one(T))),
        solutions = sols, timespan = (zero(T), T(0.5)), timestep = T(0.025),
        xspan = (zero(T), one(T)), xstep = T(1) / 64, params)
end

function ll_problem(::Type{T}) where {T}
    return LinearLayer.problem(T = T, timespan = (zero(T), T(0.5)), timestep = T(0.025),
        xstep = T(0.01))
end

function lt_ansatz(::Type{T}; kwargs...) where {T}
    WarpedSplineAnsatz(; degree = (1, 3), ncells = 1,
        xmesh = graded_periodic_mesh(T, 18, T(π); beta = T(0.72)), kwargs...)
end
function sg_ansatz(::Type{T}; kwargs...) where {T}
    WarpedSplineAnsatz(; degree = (1, 3), ncells = 1,
        xmesh = graded_periodic_mesh(T, 10, T(π); beta = T(0.5)), kwargs...)
end
function ll_ansatz(::Type{T}; kwargs...) where {T}
    WarpedSplineAnsatz(; degree = (1, 3),
        ncells = (1, 6), xspan = (zero(T), one(T)), warp = Dirichlet(), kwargs...)
end

# The data of `VectorWave` with `D` components of their own amplitudes on `(0, 1)`, on its coupled
# density `vector_density` with the quartic coupling `β = 0.3`
function vw_problem(::Type{T}, D) where {T}
    amplitudes = (A1 = (0.8, 0.3, 0.5, 0.2), A2 = (0.0, 0.2, 0.0, 0.0),
        B1 = (0.6, 0.0, 0.4, 0.1), B2 = (0.0, 0.0, 0.1, 0.0))
    params = merge((c = 0.5, l = 1.0), map(a -> a[1:D], amplitudes))
    p = VectorWave.problem(T = T, params = params, timespan = (zero(T), T(0.5)),
        timestep = T(0.05), xstep = T(0.01))
    return LagrangianPDEProblem(
        VectorWave.vector_density(params = p.params, D = D, β = 0.3);
        D = D, ics_function = p.ics_function, bcs_function = p.bcs_function,
        timespan = p.timespan, timestep = timestep(p), xspan = p.xspan, xstep = p.xstep,
        params = p.params)
end
vw_ansatz(::Type{T}; kwargs...) where {T} = ll_ansatz(T; nwarp = 2, kwargs...)

# The relative L2 error of component 1 of the last solution on the grid of a periodic problem,
# without its last point, which repeats the first.
function periodic_error(problem, result, exact)
    grid = collect(xgrid(problem))
    n = length(grid) - 1
    u1 = result.solution.u[end][1:n]
    ref = exact.(grid[1:n])
    return norm(u1 .- ref) / norm(ref)
end

# The integrator with the coupling block's datum of the first slab fixed, as a step fixes it.
function first_slab(problem, method)
    int = GeometricIntegrator(problem, method)
    c = cache(int)
    MSI.slab_bottom!(c, c.coupling, problem, MSI.ansatz(method), nothing)
    return int, c
end

bottom_vector(c) = [vec(c.coupling.bottom_c); c.coupling.bottom_g]
entering_momentum(c) = [vec(c.coupling.flux_c); c.coupling.flux_g]

function slab_residual(int, problem, x)
    b = similar(x)
    residual!(b, x, nothing, parameters(problem), int)
    return b
end

# The test's own slab action: the warp from `test_psi`, the field from
# SimpleSplines' basis of the ansatz, the density at `x = Φ(ξ_r)` by `merge`, and the mesh inertia.
# `jacobian = false` drops the factor `J` of the measure, the mutant of the oracle test.
function oracle_action(a, problem, zb, zt; jacobian = true)
    tb = MSI.time_basis(a)
    xb = MSI.space_basis(a)
    trule, xrule = MSI.quadratures(MSI.quadrature(a))
    tn, tw = MSI.quadrature_nodes(trule), MSI.quadrature_weights(trule)
    xn, xw = MSI.quadrature_nodes(xrule), MSI.quadrature_weights(xrule)
    nx = MSI.nspace_functions(a)
    D = problem.D
    n = nx * D
    periodic = a.warp isa Periodic
    x0, x1 = xspan(a)
    L = x1 - x0
    h = timestep(problem)
    params = parameters(problem)
    cb, gb = reshape(zb[1:n], nx, D), zb[(n + 1):end]
    ct, gt = reshape(zt[1:n], nx, D), zt[(n + 1):end]
    S = zero(promote_type(eltype(zb), eltype(zt)))
    for (q, τ) in enumerate(tn)
        φ = (SimpleSplines.evaluate(tb, 1, τ), SimpleSplines.evaluate(tb, 2, τ))
        φ′ = (SimpleSplines.evaluate(tb, 1, τ, 1), SimpleSplines.evaluate(tb, 2, τ, 1))
        g = gb .* φ[1] .+ gt .* φ[2]
        gτ = gb .* φ′[1] .+ gt .* φ′[2]
        for (r, ξ) in enumerate(xn)
            Φ = test_phi(periodic, g, ξ, x0, L)
            Φτ = sum(gτ[k] * test_psi(periodic, k, ξ, x0, L) for k in eachindex(g))
            J = 1 + sum(g[k] * test_dpsi(periodic, k, ξ, x0, L) for k in eachindex(g))
            B = [SimpleSplines.evaluate(xb, j, ξ) for j in 1:nx]
            B′ = [SimpleSplines.evaluate(xb, j, ξ, 1) for j in 1:nx]
            c = cb .* φ[1] .+ ct .* φ[2]
            cτ = cb .* φ′[1] .+ ct .* φ′[2]
            u = ntuple(d -> sum(c[j, d] * B[j] for j in 1:nx), D)
            uτ = ntuple(d -> sum(cτ[j, d] * B[j] for j in 1:nx), D)
            w = ntuple(d -> sum(c[j, d] * B′[j] for j in 1:nx) / J, D)
            v = ntuple(d -> uτ[d] / h - Φτ / h * w[d], D)
            pr = haskey(params, :x) ? merge(params, (; x = Φ)) : params
            ℓ = problem.density isa MSI.LagrangianDensity ?
                sum(d -> problem.density(u[d], v[d], w[d], pr), 1:D) :
                problem.density(u, v, w, pr)
            S += h * tw[q] * xw[r] * (jacobian ? J : one(J)) * ℓ
        end
        S += h * tw[q] * a.eps_alpha / 2 * sum(abs2, gτ ./ h)
    end
    return S
end

# The step map `(q, p) ↦ (q', p')` of the restriction: the bottom row and the entering momentum in,
# the top row and the momentum it hands on out, solved at `f_abstol`, `f_reltol = 0`.
function step_map(int, problem, f_abstol)
    c = cache(int)
    a = MSI.ansatz(MSI.method(int))
    T = eltype(nlsolution(c))
    nx, D = size(c.coupling.bottom_c)
    n = nx * D
    params = parameters(problem)
    F!(y, x, _) = residual!(y, x, nothing, params, int)
    newton = GeometricSolvers.Newton(;
        linsolve = GeometricSolvers.SVDFactorization(; rtol = sqrt(eps(T))),
        globalization = GeometricSolvers.DogLeg())
    options = GeometricSolvers.Options(T; f_abstol = T(f_abstol), f_reltol = zero(T),
        max_iterations = 100)
    nt = MSI.ntime_functions(a)
    return function (q, p)
        c.coupling.bottom_c .= reshape(q[1:n], nx, D)
        c.coupling.bottom_g .= q[(n + 1):end]
        c.coupling.flux_c .= reshape(p[1:n], nx, D)
        c.coupling.flux_g .= p[(n + 1):end]
        solver = GeometricSolvers.init(
            GeometricSolvers.NonlinearProblem(F!), copy(q), newton,
            nothing; options)
        x, _ = GeometricSolvers.solve!(solver, copy(q), nothing)
        # a solve that stops above its tolerance is not a sample of the step map
        y = similar(x)
        F!(y, x, nothing)
        maximum(abs, y) ≤ f_abstol ||
            error("the step map's solve stopped at a residual of " *
                  "$(maximum(abs, y)), above f_abstol = $f_abstol")
        MSI.slab_residual!(c, x, problem, nt - 1, nothing)
        return (
            Vector{T}(x), [vec(c.ansatz.residual_c[nt, :, :]); c.ansatz.residual_g[nt, :]])
    end
end

# The condition number of the `J`-weighted mass matrix of the space basis at the nodes of a trace.
function weighted_mass_cond(a, J)
    xb = MSI.space_basis(a)
    ξ = space_quadrature_nodes(a)
    ω = MSI.space_quadrature_weights(a)
    nx = MSI.nspace_functions(a)
    B = [SimpleSplines.evaluate(xb, j, ξ[r]) for r in eachindex(ξ), j in 1:nx]
    return cond(B' * (B .* (ω .* J)))
end

# A Float64 reference of the periodic Sine-Gordon pulse at `t = 0.8`, on a fine uniform spline.
const SG_REFERENCE = let T = Float64
    p = sg_problem(T; h = T(0.005))
    a = TensorBSplineAnsatz(degree = (1, 3), ncells = (1, 128), xspan = (zero(T), T(2π)),
        x_boundary = Periodic())
    r = integrate(p, SpaceTimeGalerkin(a); f_abstol = 1e-13, f_reltol = 0.0)
    @assert all(r.stats.converged)
    grid = collect(xgrid(p))
    (x = grid[1:(end - 1)], u = r.solution.u[end][1:(end - 1)])
end

@testset "Warped spline ansatz" begin
    @testset "Construction, element type and guards" for T in (Float64, Float32)
        for (span, S) in (((0, 1), Float64), ((0.0f0, 1), Float32), ((0.0, 1.0), Float64),
            ((0.0f0, 1.0f0), Float32))
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 4), xspan = span,
                warp = Dirichlet(), nwarp = 1)
            @test xspan(a) isa NTuple{2, S}
            @test eltype(space_quadrature_nodes(a)) === S
            @test a.eps_alpha === S(1e-2)
        end
        a_mesh = WarpedSplineAnsatz(degree = (1, 3), xmesh = graded_periodic_mesh(T, 8, T(π)))
        @test xspan(a_mesh) === (zero(T), T(2π))
        @test eltype(space_quadrature_nodes(a_mesh)) === T
        @test ncells(a_mesh) == (1, 8)
        @test a_mesh.warp isa Periodic && a_mesh.nwarp === 1
        @test MSI.nwarp_functions(a_mesh) == 3
        a_i32 = WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (zero(T), one(T)),
            nwarp = Int32(2))
        @test a_i32.nwarp === 2
        @test MSI.nwarp_functions(a_i32) == 5
        @test !is_linear_in_coefficients(a_i32)

        span = (zero(T), one(T))
        build(; kwargs...) = WarpedSplineAnsatz(; degree = (1, 3), ncells = (1, 8),
            xspan = span, kwargs...)
        @test_throws r"^ArgumentError: nwarp must be an integer other than a Bool, got true$" build(
            nwarp = true)
        @test_throws r"^ArgumentError: nwarp must be ≥ 0, got -1$" build(nwarp = -1)
        @test_throws r"^ArgumentError: a Dirichlet\(\) warp needs nwarp ≥ 1, got 0$" build(
            warp = Dirichlet(), nwarp = 0)
        @test_throws r"^ArgumentError: warp must be Periodic\(\) or Dirichlet\(\), got .*$" build(
            warp = Free())
        for bad in (-1, NaN, Inf)
            @test_throws r"^ArgumentError: eps_alpha must be finite and ≥ 0 in .*, got .*$" build(
                eps_alpha = bad)
        end
        @test_throws r"^ArgumentError: eps_alpha must be a real number, got .*$" build(
            eps_alpha = 1.0im)
        @test_throws r"^ArgumentError: eps_alpha must be finite and ≥ 0 in Float32, got Inf$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (0.0f0, 1.0f0), eps_alpha = 1e39)
        @test_throws r"^ArgumentError: the length xspan\[2\] - xspan\[1\] must be finite in .*$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (-floatmax(T), floatmax(T)))
        @test_throws r"^ArgumentError: xspan must increase, got .*$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (1, 0))
        @test_throws r"^ArgumentError: xspan must increase, got .*$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (one(T), zero(T)))
        @test_throws r"^ArgumentError: xspan must be finite, got .*$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (zero(T), T(Inf)))
        @test_throws r"^ArgumentError: degree must be ≥ 1 in the time direction, got \(0, 0\)$" WarpedSplineAnsatz(
            degree = 0, ncells = (1, 8), xspan = span)
        @test_throws r"^ArgumentError: ncells\[2\] must be ≥ 4 for periodic splines, got 3$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 3), xspan = span, warp = Periodic())
        @test_throws r"^ArgumentError: ncells\[1\] must be ≥ 1, got 0$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (0, 4), xspan = span)
        @test_throws r"^ArgumentError: n must be ≥ 1, got \(0, 0\)$" build(n = 0)
        @test_throws r"^ArgumentError: ncells\[2\] must be ≥ 1, got 0$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 0), xspan = span, warp = Dirichlet())
        @test_throws r"^ArgumentError: xmesh must have ≥ 4 cells for periodic splines, got 3$" WarpedSplineAnsatz(
            degree = (1, 3), xmesh = UniformMesh(3, zero(T) .. one(T)))
        @test_throws r"^ArgumentError: ncells must be given when xmesh is not provided$" WarpedSplineAnsatz(
            degree = (1, 3), xspan = span)
        @test_throws r"^ArgumentError: xspan must be given when xmesh is not provided$" WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8))
        mesh8 = graded_periodic_mesh(T, 8, T(π))
        O = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: xmesh element type .* does not match xspan type .*$" WarpedSplineAnsatz(
            degree = (1, 3), xmesh = mesh8, xspan = (zero(O), O(2π)))
        @test_throws r"^ArgumentError: xmesh span .* does not match xspan .*$" WarpedSplineAnsatz(
            degree = (1, 3), xmesh = mesh8, xspan = (zero(T), T(π)))
        @test_throws r"^ArgumentError: ncells\[2\] \(6\) does not match ncells\(xmesh\) \(8\)$" WarpedSplineAnsatz(
            degree = (1, 3), xmesh = mesh8, ncells = (2, 6))
        a_both = WarpedSplineAnsatz(
            degree = (1, 3), xmesh = mesh8, xspan = (zero(T), T(2π)), ncells = (2, 8))
        @test ncells(a_both) == (2, 8) && xspan(a_both) === (zero(T), T(2π))

        @test build(eps_alpha = 0).eps_alpha === zero(T)
        @test build(eps_alpha = 1e12).eps_alpha === T(1e12)
        @test WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 8), xspan = (0.0f0, 1.0f0),
            eps_alpha = 1e-50).eps_alpha === 0.0f0
        @test MSI.nwarp_functions(build(nwarp = 0)) == 1
        a_d1 = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 1), xspan = span,
            warp = Dirichlet())
        @test ncells(a_d1) == (1, 1)
        @test a_d1.warp isa Dirichlet
    end

    @testset "Problem and coupling guards" for T in (Float64, Float32)
        prob = sg_problem(T; tend = T(0.08))
        a = sg_ansatz(T)
        u_sym, v_sym, w_sym, x_sym = Symbolics.variable.((:u, :v, :w, :x))
        sd_params = (x = zero(T),)
        sd_dens = LagrangianDensity(
            (v_sym^2 - w_sym^2 - (one(T) + T(0.2) * cos(x_sym)) * u_sym^2) / 2,
            u_sym, v_sym, w_sym; params = sd_params)
        prob_sd = LagrangianPDEProblem(sd_dens; ics_function = prob.ics_function,
            bcs_function = prob.bcs_function, timespan = (zero(T), T(0.08)),
            timestep = T(0.04), xspan = (zero(T), T(2π)), xstep = T(2π) / 64,
            params = sd_params)
        @test_throws r"^ArgumentError: a WarpedSplineAnsatz with a Periodic\(\) warp requires a translation-invariant density \(parameters without key :x\)$" GeometricIntegrator(
            prob_sd, SpaceTimeGalerkin(a))
        prob_forced = LagrangianPDEProblem(SineGordon.density(params = (c = one(T),));
            ics_function = prob.ics_function, bcs_function = prob.bcs_function,
            timespan = (zero(T), T(0.08)), timestep = T(0.04), xspan = (zero(T), T(2π)),
            xstep = T(2π) / 64, params = (c = one(T),),
            forcing = (t, x, p) -> T(0.1) * sin(x - t))
        @test_throws r"^ArgumentError: WarpedSplineAnsatz does not support forced problems \(forcing !== nothing\)$" GeometricIntegrator(
            prob_forced, SpaceTimeGalerkin(a))
        O = T === Float64 ? Float32 : Float64
        @test_throws r"^ArgumentError: the ansatz element type .* does not match the problem's .*$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(sg_ansatz(O)))
        a_half = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 8), xspan = (
            zero(T), T(π)))
        @test_throws r"^ArgumentError: the ansatz xspan .* does not match the problem's .*$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a_half))
        for bad_c in (WeakInitialCondition(), WeakInitialAndBoundaryConditions(),
            HardConstraintLifting(), FixedBoundary(), MSI.LowVariationalCoupling(),
            MSI.FibredSchurCoupling())
            name = nameof(typeof(bad_c))
            @test_throws Regex("^ArgumentError: $name cannot pair with a WarpedSplineAnsatz; " *
                               "a WarpedSplineAnsatz takes CoefficientRestriction or TangentAdjoint\$") GeometricIntegrator(
                prob, SpaceTimeGalerkin(a, bad_c))
        end
        @test_throws r"^ArgumentError: linear_solver = true needs an ansatz whose step is affine in its unknowns; WarpedSplineAnsatz is not$" GeometricIntegrator(
            prob, SpaceTimeGalerkin(a, CoefficientRestriction(); linear_solver = true))
        int = GeometricIntegrator(ll_problem(T), SpaceTimeGalerkin(ll_ansatz(T; nwarp = 2)))
        @test length(nlsolution(cache(int))) == MSI.nspace_functions(ll_ansatz(T)) + 2
    end

    @testset "The tangent coupling's guards" for T in (Float64, Float32)
        lt = lt_problem(T)
        @test_throws r"^ArgumentError: TangentAdjoint needs nwarp = 0, got nwarp = 1$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(lt_ansatz(T; nwarp = 1), TangentAdjoint()))
        a_dir = WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 18), xspan = (zero(T), T(2π)),
            warp = Dirichlet(), nwarp = 1)
        @test_throws r"^ArgumentError: TangentAdjoint needs a Periodic\(\) warp, got Dirichlet\(\)$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(a_dir, TangentAdjoint()))
        @test_throws r"^ArgumentError: TangentAdjoint needs the density of LinearTransport, got a LagrangianDensity$" GeometricIntegrator(
            sg_problem(T), SpaceTimeGalerkin(sg_ansatz(T; nwarp = 0), TangentAdjoint()))
        @test_throws r"^ArgumentError: TangentAdjoint needs one time cell of degree 1, got degree 2 on 1 time cells$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(
                WarpedSplineAnsatz(degree = (2, 3), ncells = 1,
                    xmesh = graded_periodic_mesh(T, 18, T(π)), nwarp = 0),
                TangentAdjoint()))
        @test_throws r"^ArgumentError: TangentAdjoint needs one time cell of degree 1, got degree 1 on 2 time cells$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(
                WarpedSplineAnsatz(degree = (1, 3), ncells = 2,
                    xmesh = graded_periodic_mesh(T, 18, T(π)), nwarp = 0),
                TangentAdjoint()))
        cm = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1,
            xmesh = graded_periodic_mesh(T, 18, T(π)))
        tb = TensorBSplineAnsatz(
            degree = (1, 3), ncells = (1, 18), xspan = (zero(T), T(2π)),
            x_boundary = Periodic())
        @test_throws r"^ArgumentError: TangentAdjoint takes a WarpedSplineAnsatz, got CoMovingSplineAnsatz$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(cm, TangentAdjoint()))
        @test_throws r"^ArgumentError: TangentAdjoint takes a WarpedSplineAnsatz, got TensorBSplineAnsatz$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(tb, TangentAdjoint()))
        elm = SpatialELMAnsatz(; xspan = (zero(T), T(2π)), nfeatures = 6, features = :tanh)
        @test_throws r"^ArgumentError: TangentAdjoint takes a WarpedSplineAnsatz, got SpatialELMAnsatz$" GeometricIntegrator(
            lt, SpaceTimeGalerkin(elm, TangentAdjoint()))
        int = GeometricIntegrator(lt, SpaceTimeGalerkin(lt_ansatz(T; nwarp = 0), TangentAdjoint()))
        @test length(nlsolution(cache(int))) == 2 * 18 + 1
    end

    @testset "Warp tables at three scales" for T in (Float64, Float32)
        rng = Xoshiro(11)
        for warp in (Periodic(), Dirichlet()), L in (T(2π), T(3e8), T(3e-8))

            periodic = warp isa Periodic
            x0 = L / 4
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 4), xspan = (x0, x0 + L),
                warp = warp, nwarp = 2)
            Ψ, Ψξ = MSI.warp_tables(a)
            @test eltype(Ψ) === T && eltype(Ψξ) === T
            ξ = space_quadrature_nodes(a)
            na = MSI.nwarp_functions(a)
            g = T[0.6 * rand(rng) - 0.3 for _ in 1:na]
            Lspan = xspan(a)[2] - xspan(a)[1]
            for r in eachindex(ξ)
                J = 1 + sum(g[k] * Ψξ[r, k] for k in 1:na)
                J_ad = ForwardDiff.derivative(y -> test_phi(periodic, g, y, x0, Lspan), ξ[r])
                @test abs(J - J_ad) ≤ 8 * eps(T) * abs(J_ad)
                for k in 1:na
                    @test abs(Ψ[r, k] - test_psi(periodic, k, ξ[r], x0, Lspan)) ≤
                          8 * eps(T) * Lspan
                end
            end
        end
    end

    @testset "The Dirichlet ends are fixed" for T in (Float64, Float32)
        rng = Xoshiro(12)
        for span in ((zero(T), one(T)), (T(-0.7), T(2.3)))
            a = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 4), xspan = span,
                warp = Dirichlet(), nwarp = 3)
            L = span[2] - span[1]
            for _ in 1:20
                g = T[0.6 * rand(rng) - 0.3 for _ in 1:3]
                @test abs(first(MSI.warp_map(a, g, span[1])) - span[1]) ≤ 4 * eps(T) * L
                @test abs(first(MSI.warp_map(a, g, span[2])) - span[2]) ≤ 4 * eps(T) * L
            end
        end
    end

    @testset "The inversion on a strong warp and on a non-finite one" for T in (Float64, Float32)
        # Warps whose Jacobian falls to about 0.05, where a Newton step can leave the bracket and
        # the bisection brings it back.
        ap = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 8), xspan = (zero(T), T(2π)),
            nwarp = 1)
        ad = WarpedSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (T(-0.7), T(2.3)),
            warp = Dirichlet(), nwarp = 1)
        for (a, g) in ((ap, T[0.4, 0.3, 0.9]), (ap, T[-1.3, 0.0, -0.95]), (ad, T[0.95]),
            (ad, T[-0.95]))
            x0, x1 = xspan(a)
            L = x1 - x0
            for x in range(x0, x1; length = 101)
                ξ = MSI.warp_inverse(a, g, x)
                @test x0 ≤ ξ ≤ x1
                δ = first(MSI.warp_map(a, g, ξ)) - x
                a.warp isa Periodic && (δ = mod(δ + L / 2, L) - L / 2)
                @test abs(δ) ≤ 8 * eps(T) * L
            end
            if a.warp isa Dirichlet
                # a point past an end inverts to that end: the bracket keeps every iterate in
                # the span, where Newton alone would follow Φ's continuation outside it
                @test MSI.warp_inverse(a, g, x1 + L / 100) == x1
                @test MSI.warp_inverse(a, g, x0 - L / 100) == x0
            end
            @test isnan(MSI.warp_inverse(a, fill(T(NaN), length(g)), x0 + L / 3))
            @test isnan(MSI.warp_inverse(a, [T(Inf); g[2:end]], x0 + L / 3))
        end
        # a warp of two harmonics that does not fold (min J ≈ 0.068), with points where the
        # residual `Φ - x` exceeds L/2 inside the bracket, so a residual taken modulo L would have
        # the wrong sign there
        a2 = WarpedSplineAnsatz(degree = (1, 3), ncells = (1, 8), xspan = (zero(T), T(2π)),
            nwarp = 2)
        g2 = T[1.24594, -0.765838, 0.651152, 0.204534, -0.647966]
        L = T(2π)
        jacobians = [last(MSI.warp_map(a2, g2, ξ))
                     for ξ in range(zero(T), L; length = 4001)]
        @test minimum(jacobians) > 0.06
        for x in [range(zero(T), L; length = 101); T(1.91986)]
            ξ = MSI.warp_inverse(a2, g2, x)
            @test zero(T) ≤ ξ < L
            δ = first(MSI.warp_map(a2, g2, ξ)) - x
            @test abs(mod(δ + L / 2, L) - L / 2) ≤ 8 * eps(T) * L
        end
        # the solution of a slab whose warp is not finite is `NaN`
        prob = sg_problem(T)
        a = sg_ansatz(T; nwarp = 1)
        _, c = first_slab(prob, SpaceTimeGalerkin(a))
        s = c.ansatz
        fill!(s.warps, T(NaN))
        n = length(s.output.points)
        u, v, w = zeros(T, n, 1), zeros(T, n, 1), zeros(T, n, 1)
        MSI.top_values!(u, v, w, s, s.output, timestep(prob))
        @test all(isnan, u) && all(isnan, v) && all(isnan, w)
    end

    @testset "The diffeomorphism bracket" for T in (Float64, Float32)
        prob = ll_problem(T)
        a = ll_ansatz(T; nwarp = 1)
        int, c = first_slab(prob, SpaceTimeGalerkin(a))
        nx = MSI.nspace_functions(a)
        tn = c.ansatz.tabulation.time.node
        top = [SimpleSplines.evaluate(MSI.time_basis(a), 2, τ) for τ in tn]
        _, Ψξ = MSI.warp_tables(a)
        slope = minimum(φ * ψ for φ in top, ψ in Ψξ[:, 1])
        @test slope < 0
        for (Jmin, folds) in ((T(-0.01), true), (T(0.01), false))
            x = [vec(c.coupling.bottom_c); (Jmin - 1) / slope]
            b = slab_residual(int, prob, x)
            @test length(b) == nx + 1
            @test folds ? all(isnan, b) : all(isfinite, b)
            # the minimum of `J` over the slab's nodes is the one the vector was built for
            @test minimum(c.ansatz.jac) ≈ Jmin rtol = 64 * eps(T)
        end
    end

    @testset "The action oracle" for T in (Float64, Float32)
        rng = Xoshiro(13)
        cases = (
            ("SineGordon", sg_problem(T), eps -> sg_ansatz(T; nwarp = 1, eps_alpha = eps)),
            ("LinearLayer", ll_problem(T), eps -> ll_ansatz(T; nwarp = 2, eps_alpha = eps)),
            # the coupled density of one to four components; four takes the `Val(D)` barrier
            (("VectorWave, D = $D", vw_problem(T, D), eps -> vw_ansatz(T; eps_alpha = eps))
            for D in 1:4)...)
        for (name, prob, make) in cases, eps_alpha in (0.0, 1e-2)

            a = make(eps_alpha)
            int, c = first_slab(prob, SpaceTimeGalerkin(a))
            zb = bottom_vector(c)
            nfield = length(zb) - MSI.nwarp_functions(a)
            scale = maximum(abs, zb[1:nfield])
            x = copy(zb)
            for i in 1:nfield
                x[i] += T(0.1 * scale * randn(rng))
            end
            for i in (nfield + 1):length(x)
                x[i] = T(0.2 * (2 * rand(rng) - 1))
            end
            b = slab_residual(int, prob, x)
            oracle = ForwardDiff.gradient(z -> oracle_action(a, prob, z, x), zb) .+
                     entering_momentum(c)
            # Both sides sum the same quadrature terms in another order, so they differ by the
            # rounding of those sums, a few eps(T) of the largest entry: at most 4.1 eps(T) over
            # the twelve cases in either precision. The oracle without the factor J of the
            # measure lies outside the bound.
            tol = 64 * eps(T) * maximum(abs, oracle)
            @test maximum(abs, b .- oracle) ≤ tol
            mutant = ForwardDiff.gradient(
                z -> oracle_action(a, prob, z, x; jacobian = false), zb) .+
                     entering_momentum(c)
            @test maximum(abs, b .- mutant) > tol
            @test eltype(b) === T
        end
    end

    @testset "The rigid warp is the sibling" for T in (Float64, Float32)
        prob = sg_problem(T)
        mesh = graded_periodic_mesh(T, 10, T(π); beta = T(0.5))
        aw = WarpedSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = mesh, nwarp = 0,
            eps_alpha = 0)
        ac = CoMovingSplineAnsatz(degree = (1, 3), ncells = 1, xmesh = mesh)
        mw = SpaceTimeGalerkin(aw)
        mc = SpaceTimeGalerkin(ac)
        intw, cw = first_slab(prob, mw)
        intc, cc = first_slab(prob, mc)
        @test bottom_vector(cw) == [vec(cc.coupling.bottom_c); cc.coupling.bottom_s]
        rng = Xoshiro(14)
        x = bottom_vector(cw)
        x .+= T.(0.05 .* randn(rng, length(x)))
        bw = slab_residual(intw, prob, x)
        bc = slab_residual(intc, prob, x)
        @test maximum(abs, bw .- bc) ≤ 64 * eps(T) * maximum(abs, bc)
        rw = integrate(prob, mw)
        rc = integrate(prob, mc)
        @test length(rw.stats.converged) == 20 && all(rw.stats.converged)
        @test length(rc.stats.converged) == 20 && all(rc.stats.converged)
        # The two residuals agree to 64 eps(T) (above), and the solves take the same iterates, so
        # the solutions differ by the rounding of 20 such steps, 20 · 64 eps(T): 62 eps(T) in
        # Float64 and 45 eps(T) in Float32. The solution one step earlier lies outside the bound.
        uw, uc = rw.solution.u[end], rc.solution.u[end]
        tol = 20 * 64 * eps(T) * maximum(abs, uc)
        @test maximum(abs, uw .- uc) ≤ tol
        @test maximum(abs, rw.solution.u[end - 1] .- uc) > tol
        assert_no_upcast(uw, T)
    end

    @testset "Flat-field negative control" for T in (Float64, Float32)
        params = map(T, LinearLayer.default_parameters())
        zero_field = field_exact((t, x, p) -> zero(T), 1)
        sols = (u = zero_field, v = zero_field, w = zero_field)
        prob = LagrangianPDEProblem(LinearLayer.density(params = params);
            ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
            bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), one(T))),
            timespan = (zero(T), T(0.1)), timestep = T(0.1), xspan = (zero(T), one(T)),
            xstep = T(0.05), params = params)
        for (eps_alpha, nondegenerate) in ((0.0, false), (1e-6, true), (1e-2, true))
            a = WarpedSplineAnsatz(
                degree = (1, 3), ncells = (1, 4), xspan = (zero(T), one(T)),
                warp = Dirichlet(), nwarp = 1, eps_alpha = eps_alpha)
            int, c = first_slab(prob, SpaceTimeGalerkin(a))
            z = zeros(T, length(nlsolution(c)))
            jac = ForwardDiff.jacobian(x -> slab_residual(int, prob, x), z)
            @test eltype(jac) === T
            @test legendre_nondegeneracy(jac).nondegenerate == nondegenerate
        end
    end

    @testset "LinearTransport: the tangent coupling tracks the shift" for T in (Float64, Float32)
        prob = lt_problem(T)
        exact(x) = transport_pulse(x - 2 * one(T))
        run(a, coupling) = begin
            int = GeometricIntegrator(prob, SpaceTimeGalerkin(a, coupling))
            r = integrate(int)
            (r, MSI.top_warp(cache(int)), periodic_error(prob, r, exact))
        end
        rt, gt, et = run(lt_ansatz(T; nwarp = 0), TangentAdjoint())
        @test length(rt.stats.converged) == 20 && all(rt.stats.converged)
        # The gauge moves the shift by c h = 0.1 a step, so after 20 steps it is c t = 2 up to
        # one rounding of |s| ≤ 2 a step, 20 · 2 eps(T); it measures one ulp of 2 in either
        # precision.
        shift_tol = 20 * 2 * eps(T)
        @test abs(gt[1] - 2) ≤ shift_tol
        assert_no_upcast(rt.solution.u[end], T)
        # With the shift exact, the co-moving field is the projection of the initial pulse onto
        # the 18 cubic cells, carried by c t: u and w on the grid are that spline at x - c t, and
        # v = -c w. The density is linear, so each step is one linear solve, and the only error
        # is the rounding of 20 solves, taken as 8 eps(T) of the largest value each; u measures
        # 6 eps(T) and w 33 eps(T) in either precision. The truncation error is the projection's
        # own (0.0199 in u and 0.114 in w against the exact pulse), which this
        # comparison takes out.
        grid = collect(xgrid(prob))
        n = length(grid) - 1
        a0 = lt_ansatz(T; nwarp = 0)
        _, c0 = first_slab(prob, SpaceTimeGalerkin(a0, TangentAdjoint()))
        xb = MSI.space_basis(a0)
        cb = c0.coupling.bottom_c[:, 1]
        ξ = [mod(x - 2, T(2π)) for x in grid[1:n]]
        u_proj = [sum(cb[j] * SimpleSplines.evaluate(xb, j, s) for j in eachindex(cb))
                  for s in ξ]
        w_proj = [sum(cb[j] * SimpleSplines.evaluate(xb, j, s, 1) for j in eachindex(cb))
                  for s in ξ]
        u_tol = 20 * 8 * eps(T) * maximum(abs, u_proj)
        w_tol = 20 * 8 * eps(T) * maximum(abs, w_proj)
        vt, wt = rt.solution.v[end], rt.solution.w[end]
        assert_no_upcast(vt, T)
        assert_no_upcast(wt, T)
        @test maximum(abs, rt.solution.u[end][1:n] .- u_proj) ≤ u_tol
        @test maximum(abs, wt[1:n] .- w_proj) ≤ w_tol
        @test maximum(abs, vt[1:n] .+ w_proj) ≤ w_tol
        # v without the warp velocity term -Φ_t w = -c w lies outside the bound
        @test maximum(abs, vt[1:n] .+ wt[1:n] .+ w_proj) > w_tol
        frozen_errors = T[]
        for nwarp in (0, 1)
            rr, gr, er = run(lt_ansatz(T; nwarp, eps_alpha = 1e-2), CoefficientRestriction())
            push!(frozen_errors, er)
            @test length(rr.stats.converged) == 20 && all(rr.stats.converged)
            # The inertia freezes the shift at 0, and only the rounding of the linear solves moves
            # it: an error r in the warp row, whose coefficient is ε_α/h = 0.1, moves the shift
            # by 10 r. With r taken as 8 eps(T) a step, the bound is 20 · 10 · 8 eps(T) after 20
            # steps; it measures 340 eps(T) in Float64 and 256 eps(T) in Float32. The shift of the
            # gauge lies outside the bound.
            frozen_tol = 20 * 10 * 8 * eps(T)
            @test abs(gr[1]) ≤ frozen_tol
            @test abs(gt[1]) > frozen_tol
            # with the shift frozen the field is not carried: outside the bound of the gauge
            @test maximum(abs, rr.solution.u[end][1:n] .- u_proj) > u_tol
        end
        # At ε_α = 0 the shift of the restriction is a gauge direction that the solver chooses
        # (1.99419 at nwarp = 0, 0.747 at nwarp = 1), so its field error has no derivable bound:
        # this is a regression bound, 1.25 times the measured 0.0196 (nwarp = 0) and 0.0155
        # (nwarp = 1) in either precision. The field of the frozen shift, 0.268, lies outside it.
        e0_tol = 2.5e-2
        chosen_shifts = T[]
        for nwarp in (0, 1)
            r0, g0, e0 = run(lt_ansatz(T; nwarp, eps_alpha = 0), CoefficientRestriction())
            push!(chosen_shifts, g0[1])
            @test length(r0.stats.converged) == 20 && all(r0.stats.converged)
            @test e0 ≤ e0_tol
        end
        @test all(>(e0_tol), frozen_errors)
        # ε_α enters only the warp row, which the gauge replaces, so the run at ε_α = 0 takes the
        # same steps: its shift agrees to a few rounding errors of |s| = 2. The shifts the solver
        # chooses for the restriction at ε_α = 0 lie outside that bound.
        rt0, gt0, et0 = run(lt_ansatz(T; nwarp = 0, eps_alpha = 0), TangentAdjoint())
        @test length(rt0.stats.converged) == 20 && all(rt0.stats.converged)
        @test abs(gt0[1] - gt[1]) ≤ 8 * 2 * eps(T)
        @test isapprox(et0, et; rtol = 8 * eps(T))
        @test all(s -> abs(s - gt[1]) > 8 * 2 * eps(T), chosen_shifts)
    end

    @testset "The energy deviation of a transport run" for T in (Float64, Float32)
        warp(eps_alpha) = WarpedSplineAnsatz(; degree = (1, 3), ncells = (1, 24),
            xspan = (zero(T), one(T)), warp = Periodic(), nwarp = 0, eps_alpha)
        comoving = CoMovingSplineAnsatz(;
            degree = (1, 3), ncells = (1, 24), xspan = (zero(T), one(T)))
        # With ψ = 0 the energy density -c ψ u_x is zero and every energy is round-off, so the
        # deviation is the absolute one. The mesh energy is zero or round-off as well: the mesh is
        # at rest, or has no inertia. The bound is some thousand rounding errors of the fields,
        # whose largest value is 1; the relative rule gives more than 0.1 in each run.
        zero_adjoint = adjoint_problem(T, zero(T))
        for method in (SpaceTimeGalerkin(warp(1e-2), CoefficientRestriction()),
            SpaceTimeGalerkin(warp(0), CoefficientRestriction()),
            SpaceTimeGalerkin(warp(0), TangentAdjoint()),
            SpaceTimeGalerkin(comoving, CoefficientRestriction()))
            # the rank-deficient steps of a mesh without inertia can end in a failed line search
            r = integrate(zero_adjoint, method)
            d = energy_error(zero_adjoint, method, r.traces)
            @test d isa Vector{T}
            @test length(d) == length(r.traces) == 20
            @test iszero(d[1])
            @test maximum(d) ≤ 4096 * eps(T)
        end
        # The control: ψ ≠ 0 has a genuine energy and keeps its relative deviation. The inertia
        # holds the mesh at rest, and the deviation is 8.1e-3 in either precision.
        moving = adjoint_problem(T, T(3) / 10)
        method = SpaceTimeGalerkin(warp(1e-2), CoefficientRestriction())
        r = integrate(moving, method)
        d = energy_error(moving, method, r.traces)
        @test T(8.0e-3) < maximum(d) < T(8.3e-3)
        ω = MSI.space_quadrature_weights(ansatz(method))
        E = [-sum(ω .* t.J .* t.u[(length(ω) + 1):end] .* t.w[1:length(ω)]) + t.mesh
             for t in r.traces]
        # The energy is a sum of terms of either sign, so its round-off is larger than `eps` times
        # its value.
        @test isapprox(d, abs.((E .- E[1]) ./ E[1]); atol = 4096 * eps(T))

        # The mesh energy counts in the first energy and not in the round-off scale: with ψ = 0 and
        # a mesh energy `m₁`, the deviation is relative where `m₁` lies above the bound, and absolute
        # where it lies below.
        trace = first(integrate(zero_adjoint, method).traces)
        ψ = (length(ω) + 1):(2 * length(ω))
        at_rest = map(copy, trace)
        at_rest.u[ψ] .= 0
        # `S = Σ_r ω_r J_r c |∂ₓu| max|(u, ψ)|` at `ψ = 0`, with `J` another value than 1
        stretched(mesh) = merge(at_rest, (; J = trace.J .* T(5) ./ 4, mesh = T(mesh)))
        S = sum(ω .* T(5) ./ 4 .* trace.J .* abs.(at_rest.w[1:length(ω)])) *
            maximum(abs, at_rest.u)
        energies = zeros(T, 1)
        @test MSI.warped_step_energies!(energies, moving.density, moving.params, ω,
            [stretched(1)], Val(2)) ≈ S
        above, below = 128 * eps(T) * S, 32 * eps(T) * S
        a = ansatz(method)
        @test energy_error(moving, a, [stretched(above), stretched(3 * above)]) ≈ T[0, 2]
        @test energy_error(moving, a, [stretched(below), stretched(3 * below)]) ≈
              [zero(T), 2 * below]
        # the scale is that of the first trace, whatever the size of a later one
        wide = merge(stretched(3 * above), (; J = 100 .* trace.J))
        @test energy_error(moving, a, [stretched(above), wide]) ≈ T[0, 2]
    end

    @testset "The round-off scale at the physical points" for T in (Float64, Float32)
        # Where the parameters carry a key `:x`, the scale reads the potential at the physical
        # point of the trace: `S = Σ_r ω_r J_r |V(x_r) u| max|u|` for a trace of `u` alone.
        prob, a = ll_problem(T), ll_ansatz(T; nwarp = 1)
        ω = MSI.space_quadrature_weights(a)
        n = length(ω)
        # physical points that are not the reference nodes
        x = T(1) / 2 .+ T(1) / 2 .* collect(MSI.space_quadrature_nodes(a))
        u = cospi.(x)
        J = fill(T(1) / 2, n)
        trace = (; u, v = zeros(T, n), w = zeros(T, n), J, mesh = zero(T), x)
        p = prob.params
        V = p.ω^2 .+ p.a^2 .* (p.z2 .+ p.a .* x)
        S = MSI.warped_step_energies!(zeros(T, 1), prob.density, p, ω, [trace], Val(1))
        @test S isa T
        @test S ≈ sum(ω ./ 2 .* abs.(V .* u)) * maximum(abs, u)
    end

    @testset "The round-off scale does not overflow before weights and threshold" for T in (
        Float64, Float32)
        big_val = T === Float64 ? 1e154 : 1.5f19
        params = merge(Wave.default_parameters(), (c = one(T),))
        for span_end in (T(1) / 4, one(T))
            xspan = (zero(T), span_end)
            prob = Wave.problem(T = T, params = params, xspan = xspan, xstep = span_end / 5)
            a = WarpedSplineAnsatz(; degree = (1, 2), ncells = (1, 5), xspan = xspan,
                nwarp = 1, warp = Dirichlet())
            ω = MSI.space_quadrature_weights(a)
            nq = length(ω)
            J = ones(T, nq)
            x = collect(MSI.space_quadrature_nodes(a))
            t1 = (; u = zeros(T, nq), v = fill(big_val, nq), w = fill(big_val, nq),
                J, mesh = zero(T), x)
            t2 = (; u = zeros(T, nq), v = fill(big_val / 2, nq), w = fill(big_val / 2, nq),
                J, mesh = zero(T), x)
            err = energy_error(prob, a, [t1, t2])
            @test err isa Vector{T}
            @test isapprox(err, T[0, 0.75]; rtol = 64 * eps(T))
        end
    end

    @testset "Periodic SineGordon pulse with a stretching warp" for T in (Float64, Float32)
        prob = sg_problem(T)
        a = sg_ansatz(T; nwarp = 1, eps_alpha = 1e-2)
        method = SpaceTimeGalerkin(a)
        int = GeometricIntegrator(prob, method)
        r = integrate(int)
        @test length(r.stats.converged) == 20 && all(r.stats.converged)
        # The three bounds below are regression bounds: the truncation error of the slab, of
        # order Δx⁴ + h², has no constant that the test can derive. Each one sits about 20 %
        # above its measurement, which agrees to 1e-3 between the precisions, and a mutant of
        # the quantity lies outside it.
        # The warp stretches the pulse: its first harmonic measures 0.302 in either precision.
        # The identity warp, the mutant, has g = 0.
        g = MSI.top_warp(cache(int))
        @test max(abs(g[2]), abs(g[3])) > 0.25
        # The relative energy error measures 0.0440 in either precision; the energy without
        # the Jacobian J of the measure gives 0.165.
        eerr = energy_error(prob, a, r.traces)
        energy_tol = 0.055
        @test maximum(eerr) ≤ energy_tol
        ω = MSI.space_quadrature_weights(a)
        E_noJ = map(r.traces) do trace
            sum(ω[i] * energy_density(
                    prob.density, trace.u[i], trace.v[i], trace.w[i], prob.params)
            for i in eachindex(ω)) + trace.mesh
        end
        @test maximum(abs, (E_noJ .- E_noJ[1]) ./ E_noJ[1]) > energy_tol
        # The error against the fine reference measures 0.0820 in Float64 and 0.0822 in
        # Float32; the top field read at ξ = x, without the inversion of the warp, gives 0.98.
        u_ref = T.(SG_REFERENCE.u)
        error_ref = norm(r.solution.u[end][1:(end - 1)] .- u_ref) / norm(u_ref)
        error_tol = 0.1
        @test error_ref ≤ error_tol
        s = cache(int).ansatz
        xb = MSI.space_basis(a)
        u_noinv = [sum(s.coeffs[end, j, 1] * SimpleSplines.evaluate(xb, j, x)
                   for j in 1:MSI.nspace_functions(a))
                   for x in collect(xgrid(prob))[1:(end - 1)]]
        @test norm(u_noinv .- u_ref) / norm(u_ref) > error_tol

        @testset "the mesh energy of the trace" begin
            # degree 1 in time: ġ = (g_top - g_bottom) / h, so the mesh energy is ½ ε ‖ġ‖²
            s = cache(int).ansatz
            gdot = (s.warps[2, :] .- s.warps[1, :]) ./ timestep(prob)
            mesh = last(r.traces).mesh
            @test mesh isa T && mesh > 0
            @test isapprox(mesh, T(1e-2) / 2 * sum(abs2, gdot); rtol = 64 * eps(T))
        end

        @testset "the Jacobian of the trace" begin
            # J_r = 1 + Σ_k g_k ∂_ξΨ_k(ξ_r) of the top warp, from the test's own slopes
            trace = last(r.traces)
            ξ = MSI.space_quadrature_nodes(a)
            J = [1 +
                 sum(g[k] * test_dpsi(true, k, ξ[i], zero(T), T(2π)) for k in eachindex(g))
                 for i in eachindex(ξ)]
            @test eltype(trace.J) === T && length(trace.J) == length(ξ)
            @test maximum(abs, trace.J .- J) ≤ 8 * eps(T)
        end

        @testset "the inversion round trip" begin
            L = T(2π)
            for x in xgrid(prob)
                ξ = MSI.warp_inverse(a, g, x)
                @test zero(T) ≤ ξ < L
                Φ = first(MSI.warp_map(a, g, ξ))
                @test abs(mod(Φ - x + L / 2, L) - L / 2) ≤ 8 * eps(T) * L
            end
        end

        @testset "the energy diagnostic" begin
            @test eerr == energy_error(prob, method, r.traces)
            @test length(eerr) == 20 && iszero(first(eerr)) && eltype(eerr) === T
            ω = MSI.space_quadrature_weights(a)
            E = map(r.traces) do trace
                sum(ω[i] * trace.J[i] *
                    energy_density(
                        prob.density, trace.u[i], trace.v[i], trace.w[i], prob.params)
                for i in eachindex(ω)) + trace.mesh
            end
            @test maximum(abs, eerr .- abs.((E .- E[1]) ./ E[1])) ≤ 64 * eps(T)
            @test any(trace -> any(!=(one(T)), trace.J), r.traces)
            @test any(trace -> trace.mesh > 0, r.traces)
            foreach(trace -> assert_no_upcast(trace, T), r.traces)
            @test which(energy_error, Tuple{typeof(prob), typeof(a), typeof(r.traces)}).file ===
                  which(top_trace, Tuple{typeof(cache(int))}).file
            @test_throws r"^ArgumentError: the run stored no trace, so it has no energy" energy_error(
                prob, a, empty(r.traces))
        end

        if T === Float64
            int1, c1 = first_slab(prob, method)
            q0, p0 = bottom_vector(c1), entering_momentum(c1)
            # The audit's error is c·f_abstol/δ + b·δ⁴ for the step δ = eps_fd: the solves' stop
            # divided by the step, and the truncation of the difference. At f_abstol = 1e-14 and
            # δ = 6e-5 it is at most 5.7e-11; at δ = 1e-4 the truncation alone gives 9.2e-11.
            flow = step_map(int1, prob, 1e-14)
            audit = symplecticity_defect(flow, q0, p0; eps_fd = 6e-5)
            @test audit.defect < 1e-10
            # a map that scales the momentum it hands on by 1 + 1e-9 is not symplectic
            scaled = (q, p) -> (s = flow(q, p); (s[1], (1 + 1e-9) .* s[2]))
            @test symplecticity_defect(scaled, q0, p0; eps_fd = 6e-5).defect > 1e-10
        end
    end

    @testset "Dirichlet LinearLayer with ForwardDiff ∂ₓL" for T in (Float64, Float32)
        prob = ll_problem(T)
        a = ll_ansatz(T; nwarp = 2, eps_alpha = 1e-2)
        method = SpaceTimeGalerkin(a)
        int = GeometricIntegrator(prob, method)
        r = integrate(int)
        @test length(r.stats.converged) == 20 && all(r.stats.converged)
        grid = collect(xgrid(prob))
        u_ex = [LinearLayer.solution_u(T(0.5), x, parameters(prob)) for x in grid]
        # The bounds on u, v, w and the energy are regression bounds: the truncation error of
        # the slab, of order Δx⁴ + h², has no constant that the test can derive. Each one sits
        # 15 to 25 % above its measurement, which agrees to 1.5 % between the precisions. The
        # mutant of the field bounds is the exact solution one step h off in time.
        h = timestep(prob)
        relerr(x, y) = norm(x .- y) / norm(y)
        u = r.solution.u[end]
        # u measures 1.82e-3 in Float64 and 1.80e-3 in Float32; against u(t - h) it gives 0.285
        u_lag = [LinearLayer.solution_u(T(0.5) - h, x, parameters(prob)) for x in grid]
        u_tol = 2.3e-3
        @test relerr(u, u_ex) ≤ u_tol
        @test relerr(u, u_lag) > u_tol
        # The relative energy error measures 0.0435 in either precision; the energy with the
        # parameter x held at 0, not at the physical point, gives 0.216.
        energy_tol = 0.055
        @test maximum(energy_error(prob, a, r.traces)) ≤ energy_tol
        ω = MSI.space_quadrature_weights(a)
        E_x0 = map(r.traces) do tr
            sum(ω[i] * tr.J[i] *
                energy_density(prob.density, tr.u[i], tr.v[i], tr.w[i],
                    merge(prob.params, (; x = zero(T))))
            for i in eachindex(ω)) + tr.mesh
        end
        @test maximum(abs, (E_x0 .- E_x0[1]) ./ E_x0[1]) > energy_tol
        @test abs(first(u)) ≤ 10 * eps(T) && abs(last(u)) ≤ 10 * eps(T)
        assert_no_upcast(u, T)
        # The physical v and w on the grid against the exact standing wave: v measures 2.11e-2
        # and w 2.06e-3 in either precision. Against v(t + h), v gives 0.0756, and against
        # w(t - h), w gives 0.285. w without the factor 1/J measures 2.85e-3 in Float64 and
        # 3.86e-3 in Float32; it moves with the warp, which is weakly determined (below), so
        # it is no stable mutant.
        P = parameters(prob)
        v_ex = [LinearLayer.solution_v(T(0.5), x, P) for x in grid]
        w_ex = [LinearLayer.solution_w(T(0.5), x, P) for x in grid]
        v_lead = [LinearLayer.solution_v(T(0.5) + h, x, P) for x in grid]
        w_lag = [LinearLayer.solution_w(T(0.5) - h, x, P) for x in grid]
        v, w = r.solution.v[end], r.solution.w[end]
        assert_no_upcast(v, T)
        assert_no_upcast(w, T)
        v_tol, w_tol = 2.5e-2, 2.4e-3
        @test relerr(v, v_ex) ≤ v_tol
        @test relerr(v, v_lead) > v_tol
        @test relerr(w, w_ex) ≤ w_tol
        @test relerr(w, w_lag) > w_tol
        # The warp moves off the identity, whose g = 0 is the mutant. Its amplitude is weakly
        # determined: it measures 1.5e-3 in Float64 and 3.1e-3 in Float32, so the bound only
        # asserts the move.
        g = MSI.top_warp(cache(int))
        @test maximum(abs, g) > 1e-4
        @testset "the inversion round trip" begin
            for x in grid
                ξ = MSI.warp_inverse(a, g, x)
                @test abs(first(MSI.warp_map(a, g, ξ)) - x) ≤ 8 * eps(T)
            end
            @test MSI.warp_inverse(a, g, zero(T)) === zero(T)
            @test MSI.warp_inverse(a, g, one(T)) === one(T)
        end
        @testset "the physical points and the Jacobian of the trace, and the energy at them" begin
            trace = last(r.traces)
            ξ = MSI.space_quadrature_nodes(a)
            @test eltype(trace.x) === T && length(trace.x) == length(ξ)
            @test maximum(i -> abs(trace.x[i] - test_phi(false, g, ξ[i], zero(T), one(T))),
                eachindex(ξ)) ≤ 8 * eps(T)
            @test eltype(trace.J) === T && length(trace.J) == length(ξ)
            J = [1 +
                 sum(g[k] * test_dpsi(false, k, ξr, zero(T), one(T)) for k in eachindex(g))
                 for ξr in ξ]
            @test maximum(abs, trace.J .- J) ≤ 8 * eps(T)
            ω = MSI.space_quadrature_weights(a)
            E = map(r.traces) do tr
                sum(ω[i] * tr.J[i] *
                    energy_density(prob.density, tr.u[i], tr.v[i], tr.w[i],
                        merge(prob.params, (; x = tr.x[i])))
                for i in eachindex(ω)) + tr.mesh
            end
            eerr = energy_error(prob, a, r.traces)
            @test eltype(eerr) === T
            @test maximum(abs, eerr .- abs.((E .- E[1]) ./ E[1])) ≤ 64 * eps(T)
        end
        if T === Float64
            int1, c1 = first_slab(prob, method)
            q0, p0 = bottom_vector(c1), entering_momentum(c1)
            # The audit's error is c·f_abstol/δ + b·δ⁴ for the step δ = eps_fd: the solves' stop
            # divided by the step, and the truncation of the difference, with c ≤ 0.7 and
            # b ≈ 510. At f_abstol = 1e-14 and δ = 4e-4 it is about 1.3e-11.
            flow = step_map(int1, prob, 1e-14)
            audit = symplecticity_defect(flow, q0, p0; eps_fd = 4e-4)
            @test audit.defect < 1e-10
            # a map that scales the momentum it hands on by 1 + 1e-9 is not symplectic
            scaled = (q, p) -> (s = flow(q, p); (s[1], (1 + 1e-9) .* s[2]))
            @test symplecticity_defect(scaled, q0, p0; eps_fd = 4e-4).defect > 1e-10
        end
    end

    @testset "The parameters at the physical point" for T in (Float64, Float32)
        # the key :x is the point itself, a floating-point parameter takes its type, and a Bool or
        # an integer parameter keeps its own
        x = ForwardDiff.Dual(T(0.3), one(T))
        p = MSI.warped_point_parameters((x = zero(T), flag = true, n = 3, ω = T(4)), x)
        @test p.x === x
        @test p.flag === true && p.n === 3
        @test p.ω isa typeof(x) && ForwardDiff.value(p.ω) == T(4)
        @test MSI.warped_point_parameters((c = one(T),), x) === (c = one(T),)
    end

    @testset "The slope in x inside the duals of a Jacobian" for T in (Float64, Float32)
        # ∂L/∂x = -a³u²/2 for the density of LinearLayer, and its derivative along u is -a³u. The
        # second tag is not numbered before the call, as the tag of a Jacobian in a precompiled
        # package need not be; a slope tag that ForwardDiff numbers nests outside it and gives
        # zero for both. The bound is a few rounding errors of the density's own arithmetic.
        params = map(T, LinearLayer.default_parameters())
        dens = LinearLayer.density(params = params)
        a, u0 = params.a, T(0.3)
        slope = T(-big(a)^3 * big(u0)^2 / 2)
        dslope = T(-big(a)^3 * big(u0))
        cell(z) = fill(z, 1, 1, 1)
        numbered = typeof(ForwardDiff.Tag(y -> y + 1, T))
        unnumbered = ForwardDiff.Tag{typeof(y -> y + 2), T}
        for S in (numbered, unnumbered)
            u = cell(ForwardDiff.Dual{S}(u0, one(T)))
            v = cell(ForwardDiff.Dual{S}(T(-0.2), zero(T)))
            w = cell(ForwardDiff.Dual{S}(T(0.7), zero(T)))
            s = MSI.warped_density_slope(
                dens, u, v, w, 1, 1, params, ForwardDiff.Dual{S}(T(0.4), zero(T)), 1)
            @test s isa ForwardDiff.Dual{S}
            @test isapprox(ForwardDiff.value(s), slope; rtol = 8 * eps(T))
            @test isapprox(ForwardDiff.partials(s)[1], dslope; rtol = 8 * eps(T))
        end
        s = MSI.warped_density_slope(
            dens, cell(u0), cell(T(-0.2)), cell(T(0.7)), 1, 1, params, T(0.4), 1)
        @test s isa T && isapprox(s, slope; rtol = 8 * eps(T))
    end

    @testset "The rotation charge over the physical coordinate" for T in (Float64, Float32)
        # the charge of the rotation-invariant two-component density is ∫ (u₁v₂ − u₂v₁) dx, which
        # is Σ_j ω_j J_j (u₁v₂ − u₂v₁)_j at the reference nodes of the trace; the bound is a few
        # rounding errors of that sum, and the charge with the reference weights ω_j alone, which
        # integrates over ξ, lies outside it
        prob = vw_problem(T, 2)
        a = vw_ansatz(T; eps_alpha = 1e-2)
        method = SpaceTimeGalerkin(a)
        r = integrate(prob, method)
        @test all(r.stats.converged)
        charge = noether_charge(prob, method, r.traces)
        @test eltype(charge) === T && length(charge) == length(r.traces)
        ω = MSI.space_quadrature_weights(a)
        nq = length(ω)
        rot(tr, j) = tr.u[j] * tr.v[nq + j] - tr.u[nq + j] * tr.v[j]
        for (n, tr) in enumerate(r.traces)
            @test any(!=(one(T)), tr.J)
            bound = 8 * eps(T) * sum(j -> abs(ω[j] * tr.J[j] * rot(tr, j)), 1:nq)
            @test abs(charge[n] - sum(j -> ω[j] * tr.J[j] * rot(tr, j), 1:nq)) ≤ bound
            @test abs(charge[n] - sum(j -> ω[j] * rot(tr, j), 1:nq)) > bound
        end
    end

    @testset "The Pareto record" for T in (Float64, Float32)
        prob = ll_problem(T)
        grid = collect(xgrid(prob))
        u_ex = [LinearLayer.solution_u(T(0.5), x, parameters(prob)) for x in grid]
        records = []
        a = ll_ansatz(T; nwarp = 2)
        r = integrate(prob, SpaceTimeGalerkin(a))
        push!(records,
            (; label = "warped Dirichlet", dof = MSI.nspace_functions(a) + 2,
                error = norm(r.solution.u[end] .- u_ex) / norm(u_ex),
                rel_dE = maximum(energy_error(prob, a, r.traces)),
                cond_M = T(weighted_mass_cond(a, last(r.traces).J)), R_perp = T(NaN),
                symp_defect = T(NaN)))
        tb = TensorBSplineAnsatz(
            degree = (1, 3), ncells = (1, 8), xspan = (zero(T), one(T)),
            x_boundary = Dirichlet())
        rb = integrate(prob, SpaceTimeGalerkin(tb))
        push!(records,
            (; label = "static Dirichlet", dof = MSI.nspace_functions(tb),
                error = norm(rb.solution.u[end] .- u_ex) / norm(u_ex),
                rel_dE = maximum(energy_error(prob, tb, rb.traces)),
                cond_M = T(weighted_mass_cond(tb, ones(T, length(space_quadrature_nodes(tb))))),
                R_perp = T(NaN), symp_defect = T(NaN)))
        sg = sg_problem(T)
        for nwarp in (0, 1)
            aw = sg_ansatz(T; nwarp)
            rw = integrate(sg, SpaceTimeGalerkin(aw))
            push!(records,
                (; label = "warped periodic, nwarp = $nwarp",
                    dof = MSI.nspace_functions(aw) + MSI.nwarp_functions(aw),
                    error = norm(rw.solution.u[end][1:(end - 1)] .- T.(SG_REFERENCE.u)) /
                            norm(T.(SG_REFERENCE.u)),
                    rel_dE = maximum(energy_error(sg, aw, rw.traces)),
                    cond_M = T(weighted_mass_cond(aw, last(rw.traces).J)), R_perp = T(NaN),
                    symp_defect = T(NaN)))
        end
        @test records[1].dof == records[2].dof == 9
        summary = pareto_frontier_summary([records...])
        @test length(summary.rows) == 4
        for row in summary.rows
            @test isfinite(row.dof) && isfinite(row.error) && isfinite(row.rel_dE) &&
                  isfinite(row.cond_M)
            @test typeof(row.error) === T && typeof(row.rel_dE) === T &&
                  typeof(row.cond_M) === T
        end
    end

    @testset "Non-finite initial data" for T in (Float64, Float32)
        sg = sg_problem(T; tend = T(0.08))
        ll = LinearLayer.problem(T = T, timespan = (zero(T), T(0.05)), timestep = T(0.025),
            xstep = T(0.01))
        for (prob, a) in ((sg, sg_ansatz(T)), (ll, ll_ansatz(T; nwarp = 2))),
            bad in (NaN, Inf)

            ics(x, p) = (
                s = prob.ics_function(x, p); u = copy(s.u); u[1] = bad; merge(s, (; u)))
            broken = LagrangianPDEProblem(prob.density; ics_function = ics,
                bcs_function = prob.bcs_function, timespan = prob.timespan,
                timestep = timestep(prob), xspan = xspan(prob), xstep = T(0.01),
                params = prob.params)
            method = SpaceTimeGalerkin(a)
            @test_throws r"^(Nonlinear solver failed at timestep n=1|The nonlinear solve did not converge at timestep n=1:)" integrate(
                broken, method; on_failure = :error)
            r = @test_logs (:warn,) match_mode=:any integrate(broken, method; on_failure = :warn)
            @test isempty(r.traces)
            @test all(isempty, r.stats)
        end
    end

    @testset "Inference and JET" for T in (Float64, Float32)
        lt = lt_problem(T)
        cases = ((sg_problem(T), SpaceTimeGalerkin(sg_ansatz(T; nwarp = 1))),
            (ll_problem(T), SpaceTimeGalerkin(ll_ansatz(T; nwarp = 2))),
            (lt, SpaceTimeGalerkin(lt_ansatz(T; nwarp = 0))),
            (lt, SpaceTimeGalerkin(lt_ansatz(T; nwarp = 0), TangentAdjoint())))
        for (prob, method) in cases
            int = GeometricIntegrator(prob, method)
            c = cache(int)
            x = copy(nlsolution(c))
            b = similar(x)
            args = (b, x, nothing, parameters(prob), int)
            @test (@inferred residual!(args...)) === nothing
            @test (@inferred cache(int, T)) === c
            @test (@inferred top_trace(cache(int))) isa NamedTuple
            if JET.JET_AVAILABLE
                reports = JET.get_reports(JET.report_opt(residual!, typeof.(args);
                    target_modules = (MultisymplecticIntegrators,)))
                if prob.density isa MSI.LagrangianDensity
                    @test isempty(reports)
                else
                    # a coupled density reaches the function barrier of `D > 3`, whose `Val(D)`
                    # is built at run time, as the base's `density_derivatives!` builds it; no
                    # other call dispatches at run time
                    @test length(reports) == 1
                    report = only(reports)
                    @test report isa JET.RuntimeDispatchReport
                    @test occursin("warped_density_terms!", sprint(show, report))
                    frame = last(report.vst)
                    @test endswith(string(frame.file), joinpath("ansatz", "warped_spline.jl"))
                    @test frame.linfo.def.name === :slab_residual!
                end
            end
        end
    end
end
