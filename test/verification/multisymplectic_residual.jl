using ForwardDiff
using GeometricBase: parameters, timespan, timestep
using GeometricIntegratorsBase: GeometricIntegrator, cache, nlsolution, residual!
using LinearAlgebra: cond
using MultisymplecticIntegrators
using Symbolics
using Test

include("../helpers/testsetup.jl")
include("../helpers/cell_problems.jl")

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

@testset "Local discrete multisymplectic 2-form residual" begin
    @testset "Wave, VectorWave, SineGordon, and LinearLayer" for T in (Float64, Float32)
        tol = T === Float64 ? T(1e-12) : T(1e-4)

        # Wave with dt != dx to exercise independent time and space difference scaling
        p_wave = Wave.problem(T = T, timespan = (zero(T), T(0.15)),
            timestep = T(0.03), xstep = T(0.1))
        res_wave = integrate(p_wave, BoxScheme())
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
        res_vw = integrate(p_vw, BoxScheme())
        @test all(res_vw.stats.converged)
        δ1_vw, δ2_vw = smooth_tangents(p_vw)
        R_vw = multisymplectic_residual(p_vw, BoxScheme(), res_vw.traces, δ1_vw, δ2_vw)
        @test eltype(R_vw) === T
        @test maximum(abs, R_vw) < tol

        # Nonlinear SineGordon
        p_sg = SineGordon.problem(T = T, timespan = (zero(T), T(0.2)),
            timestep = T(0.05), xstep = T(0.2))
        res_sg = integrate(p_sg, BoxScheme())
        @test all(res_sg.stats.converged)
        δ1_sg, δ2_sg = smooth_tangents(p_sg)
        R_sg = multisymplectic_residual(p_sg, BoxScheme(), res_sg.traces, δ1_sg, δ2_sg)
        @test eltype(R_sg) === T
        @test maximum(abs, R_sg) < tol

        # Space-dependent LinearLayer (uses point_parameters inside box_potential_hessian!)
        p_ll = box_linear_layer_problem(T)
        res_ll = integrate(p_ll, BoxScheme())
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
        res = integrate(problem, BoxScheme())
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

# The blocks of the ansatz and of the coupling in the slab cache, whose tables the tests read.
function cell_blocks(problem, method)
    a, T = ansatz(method), typeof(timestep(problem))
    M = MultisymplecticIntegrators
    return M.ansatz_data(a, problem, T), M.coupling_data(M.coupling(method), a, problem, T)
end

# The solver's vector of a slab from a trace or a tangent, and back.
function solver_vector(d, δ)
    return [vec(δ.coefficients); vec(δ.time_multipliers) ./ d.time_unit;
            vec(δ.space_multipliers) ./ d.space_unit]
end

function cell_tangent(d, x)
    C, p, σ = MultisymplecticIntegrators._cell_blocks(d, x)
    return (coefficients = Matrix(C), time_multipliers = p .* d.time_unit,
        space_multipliers = σ .* d.space_unit)
end

@testset "The law of the cells" begin
    M = MultisymplecticIntegrators
    # The largest residual of a slab, relative to the form on the time faces at its bottom.
    function defect(problem, r, δ1, δ2)
        return maximum(abs, r) * timestep(problem) / maximum(abs, time_form(δ1, δ2))
    end
    # The slab of the second trace with the flux on the left face of a cell multiplied by `factor`,
    # while the cell on the other side of the face keeps it: the tangents that start from `δ1` and
    # `δ2` satisfy the linearised slab with that change.
    function one_sided(problem, method, traces, δ1, δ2, factor)
        slab, d = cell_blocks(problem, method)
        x = solver_vector(d, traces[2])
        J = Matrix(M._cell_jacobian(problem, ansatz(method), slab, d, x))
        K = copy(J)
        (n, N), m, s = size(d.coefficients), d.coupling.m, d.coupling.s
        for k in 1:N
            left = ((n + m) * N + (mod1(k - 1, N) - 1) * s) .+ (1:s)
            K[((k - 1) * n) .+ (1:n), left] .+= (factor - 1) .* transpose(d.left)
        end
        starts = solver_vector(d, δ1), solver_vector(d, δ2)
        tops = map(M._cell_tangent_step(
            problem, ansatz(method), slab, d, x, starts...)) do top
            cell_tangent(d, K \ (J * top))
        end
        return multisymplectic_residual(
            problem, method, traces[1], traces[2], δ1, tops[1], δ2, tops[2])
    end
    @testset "$name, $N cells" for (name, N) in (
        (:P3, 3), (:P4, 3), (:P5, 3), (:P5s, 3), (:P4z, 3), (:P4f, 3), (:P4f, 1), (:P4f, 2),
        (:P4f, 6))
        problem, method, traces, δ1, δ2 = tangent_runs(name, Float64, N)
        exact = multisymplectic_residual(problem, method, traces, δ1[1], δ2[1])
        @test size(exact) == (N, 3)
        @test defect(problem, exact, δ1[1], δ2[1]) < 1e-12
        for i in 1:3
            r = multisymplectic_residual(problem, method, traces[i], traces[i + 1],
                δ1[i], δ1[i + 1], δ2[i], δ2[i + 1])
            @test defect(problem, r, δ1[i], δ2[i]) < 1e-7
        end
        N == 3 || continue
        law(factor) = defect(problem,
            one_sided(problem, method, traces, δ1[1], δ2[1], factor), δ1[1], δ2[1])
        @test law(1) < 1e-12
        @test law(1.1) > 1e-2
    end
    @testset "Float32" begin
        problem, method, traces, δ1, δ2 = tangent_runs(:P4f, Float32, 3; ϵ = 1e-2)
        exact = multisymplectic_residual(problem, method, traces, δ1[1], δ2[1])
        @test eltype(exact) === Float32
        @test defect(problem, exact, δ1[1], δ2[1]) < 1.0f-4
    end
end

@testset "The values of the law of the cells" begin
    problem, method, traces, δ1, δ2 = tangent_runs(:P4f, Float64, 3)
    # Over the period the forms on the space faces cancel. Tangents of two slabs that do not follow
    # each other leave the change of the form on the time faces.
    r = multisymplectic_residual(problem, method, traces[1], traces[2],
        δ1[1], δ1[4], δ2[1], δ2[3])
    change = sum(time_form(δ1[4], δ2[3])) - sum(time_form(δ1[1], δ2[1]))
    @test abs(change) > 1e-3 * maximum(abs, time_form(δ1[1], δ2[1]))
    @test sum(r) ≈ change / timestep(problem) rtol = 1e-10
    # the two tangents change places
    @test multisymplectic_residual(problem, method, traces[1], traces[2],
        δ2[1], δ2[3], δ1[1], δ1[4]) ≈ -r rtol = 1e-12
    # the form with two tangents is that of the traces
    exact = multisymplectic_residual(problem, method, traces, δ1[1], δ2[1])
    @test multisymplectic_residual(problem, method, traces[1], traces[2], δ1[1], δ2[1]) ==
          exact[:, 1]
    # tangents of any size, and a tangent that is zero
    scaled(δ, k) = map(x -> ldexp.(x, k), δ)
    for (j, k) in ((600, -600), (-600, 600), (-400, -200), (300, 300))
        @test multisymplectic_residual(
            problem, method, traces[1], traces[2], scaled(δ1[1], j),
            scaled(δ1[4], j), scaled(δ2[1], k), scaled(δ2[3], k)) == ldexp.(r, j + k)
        @test multisymplectic_residual(
            problem, method, traces, scaled(δ1[1], j), scaled(δ2[1], k)) ==
              ldexp.(exact, j + k)
    end
    zero_ = map(zero, δ1[1])
    @test all(iszero, multisymplectic_residual(problem, method, traces, zero_, δ2[1]))
    @test all(iszero, multisymplectic_residual(problem, method, traces, δ1[1], zero_))
    @test all(iszero,
        multisymplectic_residual(
            problem, method, traces[1], traces[2], zero_, zero_, δ2[1], δ2[3]))
    @test all(iszero,
        multisymplectic_residual(
            problem, method, traces[1], traces[2], δ1[1], δ1[4], zero_, zero_))
end

@testset "The range of the numbers in the law of the cells" begin
    # The law of one slab with the coefficients `C` and the time multipliers `p` of the two tangents,
    # each at the bottom and at the top, all of them constant.
    function law(T, λ; p, C)
        problem = sine_problem(T; h = 0.1, tend = 0.1, λ)
        method = cell_method(CELLS.P4, T, 2)
        _, d = cell_blocks(problem, method)
        tangent(C, p) = (coefficients = fill(T(C), size(d.coefficients)),
            time_multipliers = fill(T(p), size(d.time_multipliers)),
            space_multipliers = zero(d.space_multipliers))
        state = tangent(0, 0)
        return multisymplectic_residual(problem, method, state, state,
            tangent(C[1], p[1]), tangent(C[2], p[2]), tangent(C[3], p[3]),
            tangent(C[4], p[4]))
    end
    # λ/h = 0.01, so the multipliers of the first tangent in the solver's unit exceed `floatmax`
    large(k) = law(Float64, 1e-3; p = (ldexp(0.5, k), ldexp(1.0, k), 0, 0),
        C = (0, 0, ldexp(0.7, -k), ldexp(1.1, -k)))
    @test all(!iszero, large(0))
    @test large(1023) ≈ large(0) rtol = 1e-14
    # the multipliers have the size λ, and the square of 1/λ is below the smallest `Float32`
    heavy(λ) = law(Float32, λ; p = λ .* (0.5, 1.0, 0.3, 0.9), C = (0.2, 0.6, 0.7, 1.1))
    @test all(!iszero, heavy(1))
    @test heavy(1e30) ≈ 1.0f30 .* heavy(1) rtol = 1e-4
end

@testset "The range of the problem in the law of the cells" begin
    M = MultisymplecticIntegrators
    # A problem on `N` cells of the width `Δ` and a tangent of it. The coefficients have the size `u`
    # and the multipliers the size `μ`, or the size of their units times `u`.
    function setting(T, N; λ, c, h, Δ, β = 0)
        xspan = (0, N * Δ)
        problem = cell_problem(T, one, zero, zero; h, tspan = (0, h), λ, c, β, xspan)
        method = cell_method(CELLS.P4, T, N; xspan)
        slab, d = cell_blocks(problem, method)
        units = M._cell_units(problem, ansatz(method))
        return (; T, problem, method, slab, d, units, λ = big(T(λ)),
            h = big(timestep(problem)), Δ = big(M.cell_width(ansatz(method))))
    end
    solver_order(δ) = reduce(vcat, map(vec, values(δ)))
    function tangent(s, k, u; μ = nothing)
        table(like, j, scale) = s.T[scale * sin(k * i + j) for i in LinearIndices(like)]
        time, space = μ === nothing ? (u * s.λ / s.h, u * s.λ * s.Δ / s.h^2) : (μ, μ)
        return (coefficients = table(s.d.coefficients, 1, u),
            time_multipliers = table(s.d.time_multipliers, 2, time),
            space_multipliers = table(s.d.space_multipliers, 3, space))
    end
    # The two parts of the law in `BigFloat`, from the tangents as they are given.
    function form(s, face, multipliers, δ1, δ2)
        q(δ) = big.(face) * big.(δ.coefficients)
        μ(δ) = big.(getfield(δ, multipliers))
        return vec(sum(q(δ1) .* μ(δ2) .- q(δ2) .* μ(δ1); dims = 1))
    end
    ω(s, δ1, δ2) = form(s, s.d.top, :time_multipliers, δ1, δ2)
    function reference(s, a0, a1, b0, b1)
        κ = form(s, s.d.right, :space_multipliers, a1, b1)
        return (ω(s, a1, b1) .- ω(s, a0, b0)) ./ s.h .+ (κ .- circshift(κ, 1)) ./ s.Δ
    end
    law(s, states...) = multisymplectic_residual(s.problem, s.method, states...)
    # `λ/h²` or `λ/h` is above the largest number of the type or below its smallest normal one
    heavy = setting(Float32, 3; λ = 1, c = 1.0f18, h = 0.1 / 3 / 1.0e18, Δ = 1 / 3)
    dense = setting(Float32, 3; λ = 1.0f36, c = 1, h = 0.1 / 3, Δ = 1 / 3)
    short = setting(Float64, 2; λ = 1, c = 1, h = 1e-160, Δ = 1e-20)
    light = setting(Float64, 2; λ = 1e-310, c = 1, h = 0.1, Δ = 0.5)
    fast = setting(Float64, 2; λ = 1, c = 5e153, h = 1e-155, Δ = 0.5)
    @testset "$name" for (name, s, u, μ) in (
        ("Float32, a large speed", heavy, 1.0e-10, nothing),
        ("Float32, a large λ", dense, 1.0e-5, nothing),
        ("Float64, a short step on narrow cells", short, 1e-100, nothing),
        ("Float64, a short step", fast, 1e-100, nothing),
        ("Float64, a small λ", light, 1.0, nothing),
        ("Float64, a small λ and multipliers of the size 1", light, 1.0, 1.0),
        ("Float64, a small λ and multipliers only", light, 0.0, 1.0))
        a0, a1 = tangent(s, 1.1, u; μ), tangent(s, 2.3, u; μ)
        # the second tangent has coefficients too, because two of multipliers only have no form
        b0, b1 = map(k -> tangent(s, k, iszero(u) ? 1.0 : u; μ), (1.9, 3.1))
        state, zero_ = tangent(s, 0.7, 1.0; μ = 0.0), map(zero, a0)
        want = reference(s, a0, a1, b0, b1)
        @test 0 < maximum(abs, want) < floatmax(s.T)
        got = law(s, state, state, a0, a1, b0, b1)
        @test eltype(got) === s.T
        @test maximum(abs, got .- want) ≤ 8 * eps(s.T) * maximum(abs, want)
        for (a, b) in ((zero_, zero_), (zero_, b0), (a0, zero_))
            @test all(iszero, law(s, state, state, a, a, b, b))
            @test all(iszero, law(s, state, state, a, b))
            @test all(iszero, law(s, [state, state, state], a, b))
        end
        # The forms that carry the tangents leave the round-off of the solve, whose size is that of
        # the products of the tangents at the top of the slab.
        r = law(s, [state, state], a0, b0)
        @test all(isfinite, r)
        @test law(s, state, state, a0, b0) == vec(r)
        y, z = (M._cell_tangent(s.d, s.units, solver_order(δ)) for δ in (a0, b0))
        tops = M._cell_tangent_step(
            s.problem, ansatz(s.method), s.slab, s.d, solver_order(state), y, z)
        @test maximum(abs, r) ≤
              1000 * eps(s.T) * s.units.law * prod(top -> maximum(abs, top), tops)
        # the solve does not read the space multipliers at the bottom, whatever their size
        σ = fill(floatmax(s.T), size(a0.space_multipliers))
        far = merge(a0, (; space_multipliers = σ))
        @test law(s, state, state, far, b0) == vec(r)
    end
    # The matrix of a slab has no unit: it is that of the problem with `λ = h = Δx = 1`, whose speed
    # is the step ratio.
    bent = setting(Float64, 2; λ = 1e-310, c = 0.25, h = 1, Δ = 2, β = 3)
    for (s, β) in ((heavy, 0), (dense, 0), (short, 0), (fast, 0), (light, 0), (bent, 3))
        p = parameters(s.problem)
        one_ = setting(s.T, length(s.d.coefficients) ÷ 15;
            λ = 1, c = big(p.c) * s.h / s.Δ, h = 1, Δ = 1, β)
        x = solver_order(tangent(s, 0.7, 1.0; μ = 0.0))
        J, K = (M._cell_jacobian(q.problem, ansatz(q.method), q.slab, q.d, x)
        for q in (s, one_))
        @test maximum(abs, J .- K) ≤ 1000 * eps(s.T) * maximum(abs, K)
    end
    # The curvature of V is subnormal, with `h²/λ` above the range of the type and a product of -1.
    @testset "$T, the smallest λ" for T in (Float32, Float64)
        s = setting(T, 2; λ = nextfloat(zero(T)), c = 1, h = 1, Δ = 2, β = 1)
        J, K, flat = (M._cell_jacobian(q.problem, ansatz(q.method), q.slab, q.d,
                          zeros(T, sum(length, values(tangent(q, 0.7, 1.0)))))
        for q in (s, setting(T, 2; λ = 1, c = 0.5, h = 1, Δ = 1, β = 1),
            setting(T, 2; λ = 1, c = 0.5, h = 1, Δ = 1)))
        @test maximum(abs, J .- K) ≤ 1000 * eps(T) * maximum(abs, K)
        # the bound is below what the curvature adds to the matrix
        @test maximum(abs, flat .- K) > 10000 * eps(T) * maximum(abs, K)
    end
    # Each slab starts from the tangents at the top of the one before: at a step ratio at which waves
    # grow, the round-off that the law leaves grows with the tangents.
    s = setting(Float64, 4; λ = 1, c = 1, h = 0.5, Δ = 1)
    a, b, state = tangent(s, 1.1, 1.0), tangent(s, 1.9, 1.0), tangent(s, 0.7, 1.0)
    r = law(s, fill(state, 11), a, b)
    @test all(isfinite, r)
    @test maximum(abs, r[:, end]) > 1e6 * maximum(abs, r[:, 1])
end

@testset "The linearised slab of the cells" begin
    M = MultisymplecticIntegrators
    # V = β (1 + x/2) (1 − cos u)
    varying = LagrangianDensity(
        (u, v, w, x, λ, c, β) -> λ * (v^2 / 2 - c^2 * w^2 / 2 -
                                  β * (1 + x / 2) * (1 - cos(u))),
        (u, v, w, x, λ, c, β) -> -λ * β * (1 + x / 2) * sin(u),
        (u, v, w, x, λ, c, β) -> λ * v, (u, v, w, x, λ, c, β) -> -λ * c^2 * w,
        (:x, :λ, :c, :β), (x = 0.0, λ = 1.5, c = 0.5, β = 30.0))
    @testset "$name, $N cells" for name in (:P5s, :P4f), N in (1, 2, 3)

        method = cell_method(CELLS[name], Float64, N)
        problem = sine_problem(; h = 0.3 / N, tend = 0.3 / N, density = varying,
            params = varying.params)
        int = GeometricIntegrator(problem, method)
        x = sin.(eachindex(nlsolution(cache(int))))
        J = M.jacobian_of(
            (b, z) -> residual!(b, z, nothing, parameters(problem), int), x, length(x))
        slab, d = cell_blocks(problem, method)
        @test largest_difference(M._cell_jacobian(problem, ansatz(method), slab, d, x), J) <
              1e-12 * maximum(abs, J)
    end
    # A slab is linearised at the later of its two states: the curvature of this V is read there and
    # throws for the values of the other state.
    walled = LagrangianDensity(
        CELL_DENSITY.L, (u, v, w, λ, c, β) -> abs(u) > 50 ? error("a far state is read") :
                                              -λ * β * sin(u),
        (u, v, w, λ, c, β) -> λ * v, (u, v, w, λ, c, β) -> -λ * c^2 * w, (:λ, :c, :β),
        (λ = 1.5, c = 0.5, β = 3.0))
    problem = sine_problem(; h = 0.1, tend = 0.1, density = walled, params = walled.params)
    method = cell_method(CELLS.P4, Float64, 2)
    filled(C) = (coefficients = fill(C, 15, 2), time_multipliers = fill(0.4, 3, 2),
        space_multipliers = zeros(3, 2))
    near, far = filled(0.1), filled(1e3)
    law(states...) = multisymplectic_residual(problem, method, states..., near, filled(0.3))
    @test maximum(abs, law(far, near)) < 1e-10
    @test_throws "a far state is read" law(near, far)
    @test size(law([far, near, near])) == (2, 2)
    @test_throws "a far state is read" law([near, near, far])
    # the tangent that the slab carries is the difference of the runs
    problem, method, traces, δ1, δ2 = tangent_runs(:P4f, Float64, 3)
    slab, d = cell_blocks(problem, method)
    x(δ) = solver_vector(d, δ)
    tops = M._cell_tangent_step(
        problem, ansatz(method), slab, d, x(traces[2]), x(δ1[1]), x(δ2[1]))
    @test relative_difference(tops[1], x(δ1[2])) < 1e-6
    @test relative_difference(tops[2], x(δ2[2])) < 1e-6
end

# An array whose indices start at 0.
struct FromZero{T, N} <: AbstractArray{T, N}
    parent::Array{T, N}
end

Base.size(a::FromZero) = size(a.parent)
Base.axes(a::FromZero) = map(n -> Base.IdentityUnitRange(0:(n - 1)), size(a.parent))
Base.getindex(a::FromZero{T, N}, i::Vararg{Int, N}) where {T, N} = a.parent[(i .+ 1)...]

@testset "What the law of the cells refuses" begin
    problem, method, traces, δ1, δ2 = tangent_runs(:P4f, Float64, 2; steps = 2)
    law(states...) = multisymplectic_residual(problem, method, states...)
    a, b = δ1[1], δ2[1]
    @test_throws r"^ArgumentError: .* at least 2 traces, got 1$" law(traces[1:1], a, b)
    @test_throws r"^ArgumentError: .* at least 2 traces, got 0$" law(traces[1:0], a, b)
    @test_throws r"^ArgumentError: offset arrays" law(FromZero(traces), a, b)
    @test_throws r"^ArgumentError: offset arrays" law(
        traces, merge(a, (; coefficients = FromZero(a.coefficients))), b)
    @test_throws r"^ArgumentError: .* δz1_0 must carry the entry coefficients$" law(
        traces, Base.structdiff(a, (; coefficients = 0)), b)
    @test_throws r"^ArgumentError: .* δz2_0 must carry a matrix time_multipliers" law(
        traces, a, merge(b, (; time_multipliers = vec(b.time_multipliers))))
    for T in (Float32, Int, Bool, Real, BigFloat, ComplexF64)
        C = convert(Matrix{T}, zero(a.coefficients))
        @test_throws r"^ArgumentError: .* the element type .*, expected Float64$" law(
            traces, merge(a, (; coefficients = C)), b)
    end
    # each argument of each form is checked, and the error names it
    s0, s1 = traces
    for value in (NaN, Inf)
        σ = copy(s0.space_multipliers)
        σ[1] = value
        bad(state) = merge(state, (; space_multipliers = σ))
        fails(name) = Regex("^ArgumentError: .* $name contains a value of " *
                            "space_multipliers that is not finite\$")
        @test_throws fails("traces\\[1\\]") law([bad(s0), s1], a, b)
        @test_throws fails("traces\\[2\\]") law([s0, bad(s1)], a, b)
        @test_throws fails("δz1_0") law(traces, bad(a), b)
        @test_throws fails("δz2_0") law(traces, a, bad(b))
        @test_throws fails("state0") law(bad(s0), s1, a, b)
        @test_throws fails("state1") law(s0, bad(s1), a, b)
        @test_throws fails("state0") law(bad(s0), s1, a, a, b, b)
        @test_throws fails("state1") law(s0, bad(s1), a, a, b, b)
        @test_throws fails("δz1_0") law(s0, s1, bad(a), a, b, b)
        @test_throws fails("δz1_1") law(s0, s1, a, bad(a), b, b)
        @test_throws fails("δz2_0") law(s0, s1, a, a, bad(b), b)
        @test_throws fails("δz2_1") law(s0, s1, a, a, b, bad(b))
    end
    @test_throws r"^DimensionMismatch: .* δz1_0 has the size \(17, 1\) in coefficients" law(
        traces, merge(a, (; coefficients = a.coefficients[:, 1:1])), b)
    refused = cell_method((4, 4, 4, nothing), Float64, 2)
    for states in ((traces, a, b), (s0, s1, a, b), (s0, s1, a, a, b, b))
        @test_throws r"^ArgumentError: FaceMultipliers\(4, 4\)" multisymplectic_residual(
            problem, refused, states...)
    end
    # an entry that the law does not read may be missing
    @test law(traces, (; a.coefficients, a.time_multipliers, a.space_multipliers), b) ==
          law(traces, a, b)
end

@testset "Periodic LinearTransport multisymplectic residual" begin
    for T in (Float64, Float32)
        u_s, ψ_s = Symbolics.variable(:u), Symbolics.variable(:ψ)
        c_vel = T(1.3)
        L_dom = T(2π)
        H_lt = MultisymplecticHamiltonian(0 * u_s, [u_s, ψ_s])
        K_lt = T[0 -1; 1 0]
        L_lt = T[0 -c_vel; c_vel 0]
        prob = MultisymplecticPDEProblem(K_lt, L_lt, H_lt;
            ics_function = (x, p) -> hcat(sin.(x), T(0.6) .* cos.(x)),
            bc = :periodic,
            timespan = (zero(T), T(0.2)),
            timestep = T(0.05),
            xspan = (zero(T), L_dom),
            xstep = L_dom / 12)
        x = collect(xgrid(prob))
        δ1 = vec(hcat(cos.(x), T(0.3) .* sin.(2 .* x)))
        δ2 = vec(hcat(sin.(2 .* x), T(-0.4) .* cos.(x)))
        tol = T === Float64 ? T(1e-12) : T(1e-4)

        res_box = integrate(prob, EulerBoxScheme())
        @test all(res_box.stats.converged)
        assert_no_upcast(res_box.traces[end].z, T)
        R_box = multisymplectic_residual(prob, EulerBoxScheme(), res_box.traces, δ1, δ2)
        @test eltype(R_box) === T
        @test size(R_box) == (length(x), length(res_box.traces) - 1)
        @test maximum(abs, R_box) < tol
        # Negative control: unpropagated end-step variations (and a perturbation of δz1_1) off the linearised tangent plane break the 2-form law.
        r_bad_box = multisymplectic_residual(prob, EulerBoxScheme(),
            res_box.traces[1], res_box.traces[2],
            δ1, δ1 .+ T(0.2), δ2, δ2)
        @test eltype(r_bad_box) === T
        @test maximum(abs, r_bad_box) > T(1e-2)

        res_rk = integrate(prob, GaussLegendreMRK(1))
        @test all(res_rk.stats.converged)
        assert_no_upcast(res_rk.traces[end].z, T)
        R_rk = multisymplectic_residual(
            prob, GaussLegendreMRK(1), res_rk.traces, (; z = δ1), (; z = δ2))
        @test eltype(R_rk) === T
        @test size(R_rk) == (length(x), length(res_rk.traces) - 1)
        @test maximum(abs, R_rk) < tol
        r_bad_rk = multisymplectic_residual(prob, GaussLegendreMRK(1),
            res_rk.traces[1], res_rk.traces[2],
            (; z = δ1), (; z = δ1 .+ T(0.2)), (; z = δ2), (; z = δ2))
        @test eltype(r_bad_rk) === T
        @test maximum(abs, r_bad_rk) > T(1e-2)
    end
end
