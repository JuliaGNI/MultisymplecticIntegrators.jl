using GeometricBase
using GeometricIntegratorsBase
using GeometricSolutions
using MultisymplecticIntegrators
using SimpleSplines
using Test

import GeometricIntegratorsBase: GeometricIntegrator, cache, current, reset!, solutionstep

include("../helpers/testsetup.jl")
include("../helpers/action_oracle.jl")
include("../helpers/network_setup.jl")

# ---- the fixed-boundary ansatz -------------------------------------------------------
#
# The spatial-and-bubble network of `FixedBoundaryNetwork`: its two charts and its field map, read
# here from their own formulas. Its slab is built with the coupling, which only carries the datum.

"""A fixed-boundary ansatz on `Wave`'s span at the family's coarse rule."""
function fixed_boundary_ansatz(::Type{T}; Sx = 8, St = 4, form = :abg, mode = :all,
        ncells = 3, nq = (4, 3)) where {T}
    return FixedBoundaryNetwork(Sx = Sx, St = St, bubble_form = form, mode = mode,
        xspan = (zero(T), one(T)), ncells = ncells, nq = nq, D = 1)
end

"""
The field of a fixed-boundary slab at one node, from its formula alone: the two levels' networks,
the lift of the side data, and the bubble.
"""
function fixed_boundary_field(problem, a, φ0, φ1, Θ, t̂, x, h)
    xa, xb = xspan(problem)
    L, span = xb - xa, xb - xa
    ŝ = (x - xa) / span
    bump = (x - xa) * (xb - x)
    slope = xa + xb - 2x
    p = parameters(problem)
    at0 = problem.bcs_function(0.0, p)
    at1 = problem.bcs_function(h, p)
    bcs = problem.bcs_function(h * t̂, p)
    ga0, gb0 = at0.left.u[1], at0.right.u[1]
    ga1, gb1 = at1.left.u[1], at1.right.u[1]
    ga, gb = bcs.left.u[1], bcs.right.u[1]
    dga = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).left.u[1], h * t̂)
    dgb = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).right.u[1], h * t̂)
    level(φ, ga_, gb_) = begin
        m, mŝ = M.spatial_values(φ, a.Sx, a.D, 1, ŝ)
        ((1 - ŝ) * ga_ + ŝ * gb_ + bump * m,
            (gb_ - ga_) / span + slope * m + bump * mŝ / span)
    end
    n0, n0x = level(φ0, ga0, gb0)
    n1, n1x = level(φ1, ga1, gb1)
    ψ, ψt, ψŝ = zero(eltype(Θ)), zero(eltype(Θ)), zero(eltype(Θ))
    for k in 1:a.St
        α, β, γ, _ = M.bubble_unit(a, Θ, k)
        ak = Θ[3a.St + k]
        s = tanh(α * t̂ + β * ŝ + γ)
        ψ += ak * s
        ψt += ak * α * (1 - s^2)
        ψŝ += ak * β * (1 - s^2)
    end
    ra = ga - (1 - t̂) * ga0 - t̂ * ga1
    rb = gb - (1 - t̂) * gb0 - t̂ * gb1
    rat = h * dga + ga0 - ga1
    rbt = h * dgb + gb0 - gb1
    b = t̂ * (1 - t̂)
    u = (1 - t̂) * n0 + t̂ * n1 + (1 - ŝ) * ra + ŝ * rb + b * bump * ψ
    ut = n1 - n0 + (1 - ŝ) * rat + ŝ * rbt + bump * ((1 - 2t̂) * ψ + b * ψt)
    ux = (1 - t̂) * n0x + t̂ * n1x + (rb - ra) / L + b * (slope * ψ + bump * ψŝ / L)
    return u, ut / h, ux
end

@testset "the fixed-boundary ansatz's Gauss rule" begin
    # The rule of the slab's own quadrature, at the two counts the family uses and at three element
    # types: its nodes are the rule's own, sorted on `[0, 1]`, and it integrates `xᵏ` exactly for
    # every `k` below `2n`. `BigFloat` is the leg that shows the Newton iteration's own
    # convergence — a step that is only slowed still reaches the same root at `Float64` in
    # `100` iterations, and does not at a 256-bit mantissa.
    for T in (Float32, Float64, BigFloat), n in (4, 6)

        nodes, weights = M.gauss_legendre(n, T)
        @test eltype(nodes) === T
        @test eltype(weights) === T
        @test length(nodes) == n && length(weights) == n
        @test issorted(nodes)
        @test all(zero(T) .< nodes .< one(T))
        @test all(>(zero(T)), weights)
        for k in 0:(2n - 1)
            @test abs(sum(weights .* nodes .^ k) - one(T) / (k + 1)) ≤ 8 * eps(T)
        end
    end
end

@testset "the fixed-boundary ansatz's two charts" begin
    for form in (:abg, :tsr)
        a = fixed_boundary_ansatz(Float64; form = form)
        Θ = M.bubble_start(a, Float64)
        # one unit, read in its own coordinates, has the radius those coordinates carry
        for k in 1:a.St
            α, β, γ, r = M.bubble_unit(a, Θ, k)
            @test r == sqrt(α^2 + β^2)
            @test isfinite(α) && isfinite(β) && isfinite(γ)
        end
        # the chart of an `:abg` atom is `:tsr`'s and back
        grid = M.bubble_start(fixed_boundary_ansatz(Float64; form = :abg), Float64)
        for k in 1:a.St
            θ, s, ρ = M.bubble_chart(grid[k], grid[a.St + k], grid[2a.St + k], k)
            @test exp(ρ) * cos(θ) ≈ grid[k]
            @test exp(ρ) * sin(θ) ≈ grid[a.St + k]
            @test -exp(ρ) * s ≈ grid[2a.St + k]
        end
        # no `(θ, s, ρ)` writes a unit at `r = 0`, and the refusal names it
        @test_throws r"^ArgumentError: the bubble's unit 3 has α = β = 0" M.bubble_chart(
            0.0, 0.0, 0.5, 3)
        # the dictionary is one dictionary, less its atoms at `α = β = 0`
        atoms = bubble_atoms(BubbleGreedy(), Float64)
        @test size(atoms, 1) == 2184
        @test !any(iszero(atoms[i, 1]) && iszero(atoms[i, 2]) for i in axes(atoms, 1))
    end
end

@testset "the fixed-boundary ansatz's field and its top" begin
    problem = wave_problem(Float64)
    for form in (:abg, :tsr)
        a = fixed_boundary_ansatz(Float64; form = form)
        method = SpaceTimeGalerkin(a, FixedBoundary())
        int = GeometricIntegrator(problem, method)
        c = cache(int)
        solution = GeometricSolution(problem)
        solstep = solutionstep(int, solution[0])
        reset!(solstep, timesteps(solution)[1])
        M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
        M.initial_guess!(current(solstep), nothing, parameters(problem), int)
        M.residual!(zeros(length(c.x)), c.x, nothing, parameters(problem), int)
        h = timestep(problem)
        φ0 = copy(c.coupling.phi)
        φ1 = copy(c.ansatz.params[1:M.nspatial(a)])
        Θ = copy(M.bubble_parameters(c.ansatz))
        tb = a.tabulation
        worst = (u = 0.0, v = 0.0, w = 0.0)
        for q in eachindex(tb.tnode), r in eachindex(tb.xnode)

            u, v, w = fixed_boundary_field(problem, a, φ0, φ1, Θ, tb.tnode[q],
                tb.xnode[r], h)
            worst = (u = max(worst.u, abs(u - c.u[q, r, 1])),
                v = max(worst.v, abs(v - c.v[q, r, 1])),
                w = max(worst.w, abs(w - c.w[q, r, 1])))
        end
        @test worst.u ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.u))
        @test worst.v ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.v))
        @test worst.w ≤ 1e3 * eps(Float64) * max(1, maximum(abs, c.w))
        # the top of the slab is the solved level's network: the bubble's weights vanish there
        ev = M.output_evaluation(c.ansatz)
        u = zeros(length(ev.points), 1)
        v = similar(u)
        w = similar(u)
        M.top_values!(u, v, w, c.ansatz, ev, h)
        at1 = problem.bcs_function(h, parameters(problem))
        for (i, x) in enumerate(ev.points)
            ŝ = (x - xspan(problem)[1]) / (xspan(problem)[2] - xspan(problem)[1])
            m, _ = M.spatial_values(φ1, a.Sx, a.D, 1, ŝ)
            expect = (1 - ŝ) * at1.left.u[1] + ŝ * at1.right.u[1] +
                     (x - xspan(problem)[1]) * (xspan(problem)[2] - x) * m
            @test abs(u[i, 1] - expect) ≤ 1e3 * eps(Float64) * max(1, abs(expect))
        end
    end
end

"""
The sums of the magnitudes of the terms of `fixed_boundary_field`'s `u`, `v` and `w` at the top of
the slab, `t̂ = 1`, at one node: the scale of the rounding of each of the three sums.
"""
function fixed_boundary_top_scale(problem, a, φ0, φ1, Θ, x, h)
    xa, xb = xspan(problem)
    span = xb - xa
    ŝ = (x - xa) / span
    bump = (x - xa) * (xb - x)
    slope = xa + xb - 2x
    p = parameters(problem)
    at0 = problem.bcs_function(0.0, p)
    at1 = problem.bcs_function(h, p)
    ga0, gb0 = at0.left.u[1], at0.right.u[1]
    ga1, gb1 = at1.left.u[1], at1.right.u[1]
    dga = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).left.u[1], h)
    dgb = ForwardDiff.derivative(τ -> problem.bcs_function(τ, p).right.u[1], h)
    level(φ, ga_, gb_) = begin
        m, mŝ = zero(eltype(φ)), zero(eltype(φ))
        for i in 1:a.Sx
            t = tanh(φ[i] * ŝ + φ[a.Sx + i])
            m += abs(φ[2a.Sx + i] * t)
            mŝ += abs(φ[2a.Sx + i] * φ[i] * (1 - t^2))
        end
        (abs((1 - ŝ) * ga_) + abs(ŝ * gb_) + bump * m,
            (abs(ga_) + abs(gb_)) / span + abs(slope) * m + bump * mŝ / span)
    end
    n0, _ = level(φ0, ga0, gb0)
    n1, n1x = level(φ1, ga1, gb1)
    ψ = zero(eltype(Θ))
    for k in 1:a.St
        α, β, γ, _ = M.bubble_unit(a, Θ, k)
        ψ += abs(Θ[3a.St + k] * tanh(α + β * ŝ + γ))
    end
    lift = (1 - ŝ) * (abs(h * dga) + abs(ga0) + abs(ga1)) +
           ŝ * (abs(h * dgb) + abs(gb0) + abs(gb1))
    return n1, (n1 + n0 + lift + bump * ψ) / h, n1x
end

@testset "side_derivative and FixedBoundaryNetwork residual! allocations and edge cases" begin
    alloc_barrier(f::F, args::A) where {F, A} = (f(args...); @allocated f(args...))
    for T in (Float64, Float32)
        # side_derivative accuracy, element type, hostile inputs, and zero heap allocation
        sin2(τ) = sin(T(2) * τ)
        exp3(τ) = exp(T(-3) * τ)
        zero_fn(τ) = zero(T)
        for t in (zero(T), -zero(T), T(0.3), T(3e-8), T(3e8))
            ds = M.side_derivative(sin2, t)
            @test typeof(ds) === T
            # the dual's partial is the product `2 cos(2t)` the reference computes, up to its
            # rounding; worst measured 0 eps(T) relative, Float32 and Float64
            @test isapprox(ds, T(2) * cos(T(2) * t); rtol = 8 * eps(T))
            dz = M.side_derivative(zero_fn, t)
            @test typeof(dz) === T
            @test iszero(dz)
        end
        # the derivative 128 eps(T) late, 175 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(sin2, T(0.3) + 128 * eps(T)),
            T(2) * cos(T(2) * T(0.3)); rtol = 8 * eps(T))
        de = M.side_derivative(exp3, T(0.4))
        @test typeof(de) === T
        # the dual's partial is the product `-3 exp(-3t)` the reference computes, up to its
        # rounding; worst measured 0 eps(T) relative, Float32 and Float64
        @test isapprox(de, T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        # the derivative 64 eps(T) late, 191 eps(T) relative off, fails the bound
        @test !isapprox(M.side_derivative(exp3, T(0.4) + 64 * eps(T)),
            T(-3) * exp(T(-3) * T(0.4)); rtol = 8 * eps(T))
        @test isnan(M.side_derivative(sin2, T(NaN)))
        if Base.JLOptions().check_bounds != 1
            @test alloc_barrier(collect, (T[one(T)],)) > 0
            @test alloc_barrier(M.side_derivative, (sin2, T(0.3))) == 0
            @test alloc_barrier(M.side_derivative, (zero_fn, T(0.3))) == 0
        end

        # FixedBoundaryNetwork residual! in both forms: 0 B warm allocation, NaN propagation,
        # 3e±8 scales, element-type preservation, and full top_values! (u, v, w) agreement
        problem = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
            xstep = T(0.05), xspan = (zero(T), one(T)))
        p = parameters(problem)
        h = timestep(problem)
        for form in (:abg, :tsr)
            a = fixed_boundary_ansatz(T; form = form)
            method = SpaceTimeGalerkin(a, FixedBoundary())
            int = GeometricIntegrator(problem, method)
            c = cache(int)
            solution = GeometricSolution(problem)
            solstep = solutionstep(int, solution[0])
            reset!(solstep, timesteps(solution)[1])
            M.slab_bottom!(c, c.coupling, problem, a, current(solstep))
            M.initial_guess!(current(solstep), nothing, p, int)
            x0 = copy(c.x)
            b = zeros(T, length(x0))
            M.residual!(b, x0, nothing, p, int)
            @test eltype(b) === T
            @test all(isfinite, b)
            if Base.JLOptions().check_bounds != 1
                @test alloc_barrier(M.residual!, (b, x0, nothing, p, int)) == 0
            end

            # NaN and Inf propagate into residual!
            x_nan = copy(x0)
            x_nan[end] = T(NaN)
            b_nan = zeros(T, length(x0))
            M.residual!(b_nan, x_nan, nothing, p, int)
            @test any(isnan, b_nan)
            x_inf = copy(x0)
            x_inf[end] = T(Inf)
            b_inf = zeros(T, length(x0))
            M.residual!(b_inf, x_inf, nothing, p, int)
            @test any(!isfinite, b_inf)

            # 3e-8 and 3e8 scaled output weights remain finite and match ForwardDiff action oracle
            oracle = ActionOracle(problem, method; block = c.ansatz)
            datum = (; phi = copy(c.coupling.phi), momentum = copy(c.coupling.momentum),
                start = c.coupling.start)
            nnodes = length(a.tabulation.tnode) * length(a.tabulation.xnode)
            for scale_val in (T(3e-8), T(3e8))
                x_s = copy(x0)
                x_s[(end - a.St + 1):end] .= scale_val .* T[1, -0.7, 0.5, -0.3]
                b_s = zeros(T, length(x0))
                M.residual!(b_s, x_s, nothing, p, int)
                ∇S = oracle_residual(oracle, datum, x_s)
                @test eltype(b_s) === T
                @test all(isfinite, b_s)
                # rounding of each entry's sum over the slab's `nnodes = 36` quadrature nodes,
                # whose terms' magnitudes sum to at most 1.7 maximum(abs, ∇S) here; worst
                # measured 2.4 eps(T) times maximum(abs, ∇S), Float32 and Float64, both forms
                @test maximum(abs, b_s - ∇S) ≤ nnodes * eps(T) * maximum(abs, ∇S)
                # the oracle at every parameter 128 eps(T) relative off, 7 to 150 bounds away,
                # fails the bound
                ∇S_off = oracle_residual(oracle, datum, x_s .* (1 + 128 * eps(T)))
                @test !(maximum(abs, b_s - ∇S_off) ≤ nnodes * eps(T) * maximum(abs, ∇S))
            end

            # top_values! agrees on all three outputs (u, v, w) including -bump * ψ in v
            x_nonzero = copy(x0)
            x_nonzero[(2 * a.Sx + 1):(3 * a.Sx)] .+= T(0.2)
            x_nonzero[(end - a.St + 1):end] .= T[0.3, -0.2, 0.4, -0.1]
            M.residual!(b, x_nonzero, nothing, p, int)
            ev = M.output_evaluation(c.ansatz)
            utop, vtop, wtop = (zeros(T, length(ev.points), 1) for _ in 1:3)
            M.top_values!(utop, vtop, wtop, c.ansatz, ev, h)
            φ0 = copy(c.coupling.phi)
            φ1 = copy(c.ansatz.params[1:M.nspatial(a)])
            Θ = copy(M.bubble_parameters(c.ansatz))
            # the field of the solved level's output weights 512 eps(T) relative off
            φ1_off = copy(φ1)
            φ1_off[(2a.Sx + 1):end] .*= 1 + 512 * eps(T)
            off = [fixed_boundary_field(problem, a, φ0, φ1_off, Θ, one(T), xi, h)
                   for xi in ev.points]
            scales = [fixed_boundary_top_scale(problem, a, φ0, φ1, Θ, xi, h)
                      for xi in ev.points]
            for (i, xi) in enumerate(ev.points)
                eu, ev_ref, ew = fixed_boundary_field(problem, a, φ0, φ1, Θ, one(T), xi, h)
                su, sv, sw = scales[i]
                # top_values! sums the terms of the formula in another order, so each output
                # agrees up to the rounding of its terms' magnitudes; worst measured 0 eps(T)
                # times su and sw and 0.2 eps(T) times sv, Float32 and Float64, both forms
                @test abs(utop[i, 1] - eu) ≤ 8 * eps(T) * su
                @test abs(vtop[i, 1] - ev_ref) ≤ 8 * eps(T) * sv
                @test abs(wtop[i, 1] - ew) ≤ 8 * eps(T) * sw
            end
            # the off field, 20 to 60 bounds away at its worst node, fails each bound
            @test !all(i -> abs(utop[i, 1] - off[i][1]) ≤ 8 * eps(T) * scales[i][1],
                eachindex(ev.points))
            @test !all(i -> abs(vtop[i, 1] - off[i][2]) ≤ 8 * eps(T) * scales[i][2],
                eachindex(ev.points))
            @test !all(i -> abs(wtop[i, 1] - off[i][3]) ≤ 8 * eps(T) * scales[i][3],
                eachindex(ev.points))
            @test eltype(utop) === T && eltype(vtop) === T && eltype(wtop) === T
        end
    end
end
