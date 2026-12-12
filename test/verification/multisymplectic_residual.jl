using ForwardDiff
using GeometricBase: parameters, timespan, timestep
using LinearAlgebra: cond
using MultisymplecticIntegrators
using Symbolics
using Test

include("../helpers/testsetup.jl")

# Smooth non-collinear initial tangent pair `(δz1, δz2)` vanishing at both spatial endpoints.
function smooth_tangents(problem::LagrangianPDEProblem{T}) where {T}
    grid = collect(xgrid(problem))
    a, b = xspan(problem)
    L = b - a
    nx = length(grid)
    D = components(problem)
    u1 = zeros(T, D * nx)
    v1 = zeros(T, D * nx)
    w1 = zeros(T, D * nx)
    u2 = zeros(T, D * nx)
    v2 = zeros(T, D * nx)
    w2 = zeros(T, D * nx)
    for d in 1:D, j in 1:nx

        ξ = (grid[j] - a) / L
        idx = (d - 1) * nx + j
        u1[idx] = sin(T(π) * ξ) * (one(T) + T(0.2) * (d - 1))
        v1[idx] = T(0.7) * sin(2 * T(π) * ξ)
        w1[idx] = (T(π) / L) * cos(T(π) * ξ) * (one(T) + T(0.2) * (d - 1))
        u2[idx] = sin(2 * T(π) * ξ) * (one(T) - T(0.15) * (d - 1))
        v2[idx] = -T(0.9) * sin(T(π) * ξ)
        w2[idx] = (2 * T(π) / L) * cos(2 * T(π) * ξ) * (one(T) - T(0.15) * (d - 1))
    end
    return (u = u1, v = v1, w = w1), (u = u2, v = v2, w = w2)
end

# 1D spatially varying Klein-Gordon ("LinearLayer") problem for box multisymplectic verification.
function box_linear_layer_problem(::Type{T}; timespan = (zero(T), T(0.16)),
        timestep = T(0.04), xstep = T(0.1)) where {T}
    u_sym = Symbolics.variable(:u)
    v_sym = Symbolics.variable(:v)
    w_sym = Symbolics.variable(:w)
    x_sym = Symbolics.variable(:x)
    L_expr = (v_sym^2 - w_sym^2 - (T(2.0) + T(3.0) * x_sym) * u_sym^2) / 2
    params = (x = zero(T),)
    density = LagrangianDensity(L_expr, u_sym, v_sym, w_sym; params = params)
    u0(t, x, p) = sin(T(π) * x)
    v0(t, x, p) = zero(T)
    w0(t, x, p) = T(π) * cos(T(π) * x)
    sols = (u = field_exact(u0, 1), v = field_exact(v0, 1), w = field_exact(w0, 1))
    return LagrangianPDEProblem(density;
        ics_function = (x, p) -> field_initial_data(sols, x, p, 1, zero(T)),
        bcs_function = (t, p) -> field_side_data(sols, t, p, 1, (zero(T), one(T))),
        timespan = timespan,
        timestep = timestep,
        xspan = (zero(T), one(T)),
        xstep = xstep,
        params = params)
end

# The unknowns of the box scheme's level being solved, packed from a state `(u, v, w)`.
function box_unknowns(problem, s)
    bg = box_grid(problem)
    nx = bg.nx
    x = zeros(eltype(s.u), bg.unknowns)
    for d in 1:(bg.D), j in 1:nx

        i = (d - 1) * nx + j
        (j > 1 && j < nx) && (x[MultisymplecticIntegrators.box_u_index(d, j, nx)] = s.u[i])
        j > 1 && (x[MultisymplecticIntegrators.box_v_index(d, j, nx)] = s.v[i])
        x[MultisymplecticIntegrators.box_w_index(d, j, nx)] = s.w[i]
    end
    return x
end

# The integrated scheme's own residual `box_residual!` at the old level `s0 + ε δ` and the unknowns
# `x`, with the boundary data of the new level held at those of `s1`.
function box_scheme_residual(problem, s0, s1, δ, ε, x)
    S = promote_type(eltype(x), typeof(ε))
    c = MultisymplecticIntegrators.Cache{S}(problem, BoxScheme())
    bg = box_grid(problem)
    nx = bg.nx
    c.u .= s0.u .+ ε .* δ.u
    c.v .= s0.v .+ ε .* δ.v
    c.w .= s0.w .+ ε .* δ.w
    for d in 1:(bg.D)
        c.left_u[d] = s1.u[(d - 1) * nx + 1]
        c.right_u[d] = s1.u[d * nx]
        c.left_v[d] = s1.v[(d - 1) * nx + 1]
    end
    b = zeros(S, bg.unknowns)
    MultisymplecticIntegrators.box_residual!(
        b, S.(x), c, problem, Val(bg.D), zero(timestep(problem)))
    return b
end

# The tangent of the step `s0 → s1` along `δ`, from ForwardDiff Jacobians of `box_residual!`,
# unpacked to a state `(u, v, w)`, and the condition number of the Jacobian it solves with.
function box_scheme_tangent(problem::LagrangianPDEProblem{T}, s0, s1, δ) where {T}
    x1 = box_unknowns(problem, s1)
    Jx = ForwardDiff.jacobian(x -> box_scheme_residual(problem, s0, s1, δ, zero(T), x), x1)
    Jo = ForwardDiff.derivative(ε -> box_scheme_residual(problem, s0, s1, δ, ε, x1), zero(T))
    X = -(Jx \ Jo)
    bg = box_grid(problem)
    nx = bg.nx
    u, v, w = zeros(T, bg.D * nx), zeros(T, bg.D * nx), zeros(T, bg.D * nx)
    for d in 1:(bg.D), j in 1:nx

        i = (d - 1) * nx + j
        (j > 1 && j < nx) && (u[i] = X[MultisymplecticIntegrators.box_u_index(d, j, nx)])
        j > 1 && (v[i] = X[MultisymplecticIntegrators.box_v_index(d, j, nx)])
        w[i] = X[MultisymplecticIntegrators.box_w_index(d, j, nx)]
    end
    return (u = u, v = v, w = w), cond(Jx)
end

# The runs whose steps the residual reads converge at `converging(T)`, `f_reltol = √eps(T)` (K112 in
# `KNOWN_ISSUES.md`).
@testset "Local discrete multisymplectic 2-form residual" begin
    @testset "Wave, VectorWave, SineGordon, and LinearLayer" for T in (Float64, Float32)
        tol = T === Float64 ? T(1e-12) : T(1e-4)

        # Wave with dt != dx to exercise independent time and space difference scaling
        p_wave = Wave.problem(T = T, timespan = (zero(T), T(0.15)),
            timestep = T(0.03), xstep = T(0.1))
        res_wave = integrate(p_wave, BoxScheme(); converging(T)...)
        @test all(res_wave.stats.converged)
        δ1, δ2 = smooth_tangents(p_wave)
        r_wave = multisymplectic_residual(p_wave, BoxScheme(),
            res_wave.traces[1], res_wave.traces[2], δ1, δ2)
        @test eltype(r_wave) === T
        @test length(r_wave) == box_grid(p_wave).boxes
        @test maximum(abs, r_wave) < tol

        R_wave = multisymplectic_residual(p_wave, BoxScheme(), res_wave.traces, δ1, δ2)
        @test eltype(R_wave) === T
        @test size(R_wave) == (box_grid(p_wave).boxes, length(res_wave.traces) - 1)
        @test maximum(abs, R_wave) < tol

        # Verify δₜω and δₓκ are individually O(1) while their sum cancels
        λ_w, c²_w = MultisymplecticIntegrators.check_box_density(p_wave)
        δ1_1, δ2_1 = MultisymplecticIntegrators.box_tangent_steps(
            p_wave, λ_w, c²_w, res_wave.traces[1], res_wave.traces[2], (δ1, δ2))
        dt = timestep(p_wave)
        nx = box_grid(p_wave).nx
        ω0_max = maximum(
            abs(λ_w *
                (T(0.5) * (δ1.u[j] + δ1.u[j + 1]) * T(0.5) * (δ2.v[j] + δ2.v[j + 1]) -
                 T(0.5) * (δ1.v[j] + δ1.v[j + 1]) * T(0.5) * (δ2.u[j] + δ2.u[j + 1])))
        for j in 1:(nx - 1))
        ω1_max = maximum(
            abs(λ_w * (T(0.5) * (δ1_1.u[j] + δ1_1.u[j + 1]) *
                 T(0.5) * (δ2_1.v[j] + δ2_1.v[j + 1]) -
                 T(0.5) * (δ1_1.v[j] + δ1_1.v[j + 1]) *
                 T(0.5) * (δ2_1.u[j] + δ2_1.u[j + 1])))
        for j in 1:(nx - 1))
        @test max(ω0_max, ω1_max) / dt > T(1.0)

        # Explicit top-tangent overload agrees with the single-step overload on exact tangents
        r_explicit = multisymplectic_residual(p_wave, BoxScheme(),
            res_wave.traces[1], res_wave.traces[2], δ1, δ1_1, δ2, δ2_1)
        @test eltype(r_explicit) === T
        @test r_explicit == r_wave

        # Negative control: perturbing δz1_1 off the tangent plane breaks conservation by > 1e-2
        δ1_bad = (u = copy(δ1_1.u), v = δ1_1.v .+ T(0.1), w = copy(δ1_1.w))
        r_bad = multisymplectic_residual(p_wave, BoxScheme(),
            res_wave.traces[1], res_wave.traces[2], δ1, δ1_bad, δ2, δ2_1)
        @test eltype(r_bad) === T
        @test maximum(abs, r_bad) > T(1e-2)

        # Coupled nonlinear VectorWave (D = 2)
        p_vw_base = VectorWave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))
        p_vw = LagrangianPDEProblem(
            VectorWave.vector_density(; params = parameters(p_vw_base), β = T(0.5));
            D = 2,
            ics_function = p_vw_base.ics_function,
            bcs_function = p_vw_base.bcs_function,
            timespan = timespan(p_vw_base),
            timestep = timestep(p_vw_base),
            xspan = xspan(p_vw_base),
            xstep = xstep(p_vw_base),
            params = parameters(p_vw_base))
        res_vw = integrate(p_vw, BoxScheme(); converging(T)...)
        @test all(res_vw.stats.converged)
        δ1_vw, δ2_vw = smooth_tangents(p_vw)
        R_vw = multisymplectic_residual(p_vw, BoxScheme(), res_vw.traces, δ1_vw, δ2_vw)
        @test eltype(R_vw) === T
        @test maximum(abs, R_vw) < tol

        # Nonlinear SineGordon
        p_sg = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)),
            timestep = T(0.05), xstep = T(0.2))
        res_sg = integrate(p_sg, BoxScheme(); converging(T)...)
        @test all(res_sg.stats.converged)
        δ1_sg, δ2_sg = smooth_tangents(p_sg)
        R_sg = multisymplectic_residual(p_sg, BoxScheme(), res_sg.traces, δ1_sg, δ2_sg)
        @test eltype(R_sg) === T
        @test maximum(abs, R_sg) < tol

        # Space-dependent LinearLayer (uses point_parameters inside box_potential_hessian!)
        p_ll = box_linear_layer_problem(T)
        res_ll = integrate(p_ll, BoxScheme(); converging(T)...)
        @test all(res_ll.stats.converged)
        δ1_ll, δ2_ll = smooth_tangents(p_ll)
        R_ll = multisymplectic_residual(p_ll, BoxScheme(), res_ll.traces, δ1_ll, δ2_ll)
        @test eltype(R_ll) === T
        @test maximum(abs, R_ll) < tol
    end

    # The tangent step against the one the integrated scheme defines, from ForwardDiff Jacobians of
    # `box_residual!`; an `xstep` that does not divide the span gives a grid step other than `xstep`
    @testset "Tangent step of the integrated scheme: $label" for (label, problem) in (
        "SineGordon, xstep 0.2" => SineGordon.problem(T = Float64, timespan = (0.0, 0.2),
        timestep = 0.05, xstep = 0.2),
        "SineGordon, xstep 0.3, grid step 1/3" => SineGordon.problem(T = Float64,
        timespan = (0.0, 0.2), timestep = 0.05, xstep = 0.3),
        "LinearLayer, xstep 0.15, grid step 1/7" => box_linear_layer_problem(
        Float64; xstep = 0.15))
        res = integrate(problem, BoxScheme(); converging(Float64)...)
        @test all(res.stats.converged)
        s0, s1 = res.traces[1], res.traces[2]
        δ1, δ2 = smooth_tangents(problem)
        λ, c² = MultisymplecticIntegrators.check_box_density(problem)
        δ1_1, δ2_1 = MultisymplecticIntegrators.box_tangent_steps(
            problem, λ, c², s0, s1, (δ1, δ2))
        ref1, κ1 = box_scheme_tangent(problem, s0, s1, δ1)
        ref2, κ2 = box_scheme_tangent(problem, s0, s1, δ2)
        # the rounding of a linear solve, relative to the solution's size
        for (δ_1, ref, κ) in ((δ1_1, ref1, κ1), (δ2_1, ref2, κ2)), f in (:u, :v, :w)

            @test maximum(abs, getfield(δ_1, f) - getfield(ref, f)) ≤
                  10 * κ * eps() * maximum(abs, getfield(ref, f))
        end
        r = multisymplectic_residual(problem, BoxScheme(), s0, s1, δ1, ref1, δ2, ref2)
        @test maximum(abs, r) < 1e-12
    end

    @testset "Edge cases and input validation" for T in (Float64, Float32)
        p = Wave.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.2))
        res = integrate(p, BoxScheme())
        s0, s1 = res.traces[1], res.traces[2]
        δ1, δ2 = smooth_tangents(p)
        ntotal = box_grid(p).D * box_grid(p).nx

        # Zero tangent perturbation returns exact zeros without NaN
        δzero = (u = zeros(T, ntotal), v = zeros(T, ntotal), w = zeros(T, ntotal))
        r_zero = multisymplectic_residual(p, BoxScheme(), s0, s1, δzero, δ2)
        @test eltype(r_zero) === T
        @test all(iszero, r_zero)

        # Inadmissible density (LinearTransport) refused via check_box_density
        p_lt = LinearTransport.problem(T = T, timespan = (zero(T), T(0.1)),
            timestep = T(0.05), xstep = T(0.1))
        δ1_lt, δ2_lt = smooth_tangents(p_lt)
        @test_throws r"^ArgumentError: the box scheme integrates .*$" multisymplectic_residual(
            p_lt, BoxScheme(), δ1_lt, δ1_lt, δ1_lt, δ2_lt)

        # Missing state field
        δ_missing = (u = copy(δ1.u), v = copy(δ1.v))
        @test_throws r"^ArgumentError: δz1_0 must carry fields u, v and w; missing w$" multisymplectic_residual(
            p, BoxScheme(), s0, s1, δ_missing, δ2)

        # Non-vector state field
        δ_nonvec = (u = zeros(T, ntotal, 1), v = copy(δ1.v), w = copy(δ1.w))
        @test_throws r"^ArgumentError: δz1_0\.u must be an AbstractVector, got .*$" multisymplectic_residual(
            p, BoxScheme(), s0, s1, δ_nonvec, δ2)

        # Non-finite input
        δ_nan = (u = fill(T(NaN), ntotal), v = copy(δ1.v), w = copy(δ1.w))
        @test_throws r"^ArgumentError: δz1_0\.u contains non-finite values$" multisymplectic_residual(
            p, BoxScheme(), s0, s1, δ_nan, δ2)

        # Mismatched element type
        O = T === Float64 ? Float32 : Float64
        δ_wrong_T = (u = zeros(O, ntotal), v = zeros(O, ntotal), w = zeros(O, ntotal))
        @test_throws r"^ArgumentError: δz1_0\.u has element type .*, expected .*$" multisymplectic_residual(
            p, BoxScheme(), s0, s1, δ_wrong_T, δ2)

        # Mismatched state length
        δ_short = (
            u = zeros(T, ntotal - 1), v = zeros(T, ntotal - 1), w = zeros(T, ntotal - 1))
        @test_throws r"^DimensionMismatch: δz1_0\.u has length .*, expected .*$" multisymplectic_residual(
            p, BoxScheme(), s0, s1, δ_short, δ2)

        # Too few traces
        @test_throws r"^ArgumentError: multisymplectic_residual needs at least 2 traces, got 1$" multisymplectic_residual(
            p, BoxScheme(), [s0], δ1, δ2)
    end
end
