using ForwardDiff
using GeometricBase: parameters
using GeometricIntegratorsBase
using GeometricSolutions: GeometricSolution
import GeometricSolvers as GS
using LinearAlgebra: norm
using MultisymplecticIntegrators
using SpecialFunctions: erf, erfc
using Test

include("../helpers/step_allocations.jl")

const M = MultisymplecticIntegrators
const RE = M.RunningError

"""The allocations of one residual evaluation at `z`, after one warm-up call."""
function residual_allocations(b, z, int)
    M.residual!(b, z, nothing, nothing, int)
    return @allocated M.residual!(b, z, nothing, nothing, int)
end

# Each rule of the running error analysis, against its closed form on operands whose values and
# bounds are exact in both element types.
@testset "the rules of RunningError, $T" for T in (Float64, Float32)
    x = RE{T}(T(3), T(1))
    y = RE{T}(T(-2), T(1) / 2)
    @test (x + y).value == 1 && (x + y).bound == 1 + 1 / 2 + 1
    @test (x - y).value == 5 && (x - y).bound == 1 + 1 / 2 + 5
    @test (-y).value == 2 && (-y).bound == 1 / 2
    # |x| bound(y) + |y| bound(x) + |xy|
    @test (x * y).value == -6 && (x * y).bound == 3 / 2 + 2 + 6
    # (bound(x) + |z| bound(y)) / |y| + |z|, z = x / y = -3/2
    @test (x / y).value == -3 / 2 && (x / y).bound == (1 + 3 / 4) / 2 + 3 / 2
    # |3 x²| bound(x) + |x³|
    @test (x^3).value == 27 && (x^3).bound == 27 + 27
    @test (x^0).value == 1 && (x^0).bound == 0
    @test abs(y).value == 2 && abs(y).bound == 1 / 2
    # one rounding of `sin`, and the derivative's modulus on the operand's bound
    s = sin(RE{T}(T(1) / 2, T(1)))
    @test s.value == sin(T(1) / 2)
    @test s.bound ≈ cos(T(1) / 2) + sin(T(1) / 2) rtol = 8 * eps(T)
    e = exp(RE{T}(T(1), T(2)))
    @test e.bound ≈ 3 * exp(T(1)) rtol = 8 * eps(T)
    # a sum of three exact terms carries its two partial sums
    a, b, c = RE{T}(T(1), zero(T)), RE{T}(T(2), zero(T)), RE{T}(T(-4), zero(T))
    @test ((a + b) + c).bound == 3 + 1
    # a difference that cancels keeps the bounds of its operands
    d = RE{T}(one(T)) - RE{T}(prevfloat(one(T)))
    @test d.value == eps(T) / 2
    @test d.bound ≈ 2 rtol = 8 * eps(T)
    # a converted datum carries one rounding; zero and one are exact
    @test RE{T}(-5 // 2).value == -5 / 2 && RE{T}(-5 // 2).bound == 5 / 2
    @test zero(RE{T}).bound == 0 && one(RE{T}).bound == 0 && one(RE{T}).value == 1
    @test x + 2 isa RE{T}
    @test x + 2.0f0 isa RE{T}
    # `BigFloat` promotes with every `Real` in `Base`; both directions give the running error
    @test promote_type(RE{T}, BigFloat) === RE{BigFloat}
    @test promote_type(BigFloat, RE{T}) === RE{BigFloat}
    # the converted `2` carries one rounding, `2`: `|2| bound(x) + |x| 2 + |6|`
    @test (x + big(2)).value == 5 && (big(2) * x).bound == 2 + 6 + 6
    # a comparison reads the value alone
    @test RE{T}(T(1), T(5)) == RE{T}(T(1), T(0))
    @test y < x && !(x < y) && x <= x
    @test isfinite(x) && !isnan(x) && iszero(zero(RE{T}))
end

# The elementary functions take their rules from DiffRules, as ForwardDiff does: each gives its
# value and `|f′(x)| bound(x) + |f(x)|`, with `f′` from ForwardDiff in `Float64`, at a point inside
# the domain of every function. The two-argument functions weigh each bound by its own partial.
@testset "the elementary functions of RunningError, $T" for T in (Float64, Float32)
    v, β = T(0.37), T(0.25)
    @testset "$f" for f in (sqrt, cbrt, exp, exp2, exp10, expm1, log, log2, log10, log1p, sin,
        cos, tan, sinpi, cospi, sinh, cosh, tanh, asin, acos, atan, asinh, atanh, sec, csc, cot,
        sind, cosd, deg2rad, rad2deg, sinc)
        y = f(RE{T}(v, β))
        d = ForwardDiff.derivative(f, Float64(v))
        @test y isa RE{T}
        @test y.value == f(v)
        @test y.bound ≈ abs(d) * β + abs(f(v)) rtol = 16 * eps(T)
    end
    a, b, βa, βb = T(1.3), T(0.6), T(0.5), T(0.75)
    @testset "$g" for g in (atan, hypot, log, \)
        y = g(RE{T}(a, βa), RE{T}(b, βb))
        da = ForwardDiff.derivative(s -> g(s, Float64(b)), Float64(a))
        db = ForwardDiff.derivative(s -> g(Float64(a), s), Float64(b))
        @test y isa RE{T}
        @test y.value == g(a, b)
        @test y.bound ≈ abs(da) * βa + abs(db) * βb + abs(g(a, b)) rtol = 16 * eps(T)
        # a datum or a running error of another type is promoted into the same rule
        for (x, z) in ((RE{T}(a, βa), b), (a, RE{T}(b, βb)), (
            RE{T}(a, βa), RE{Float16}(b, βb)))
            w = g(x, z)
            @test w isa RE{T}
            @test w.bound ≈ g(RE{T}(x), RE{T}(z)).bound rtol = 16 * eps(T)
        end
    end
    if T === Float64
        vb, βb = big"0.37", big"0.25"
        for f in (log2, log10, exp2, exp10, sin)
            yb = f(RE{BigFloat}(vb, βb))
            @test yb isa RE{BigFloat}
            @test yb.value == f(vb)
            db = ForwardDiff.derivative(f, vb)
            @test yb.bound ≈ abs(db) * βb + abs(f(vb)) rtol = 16 * eps(BigFloat)
        end
    end
end

# The written rules, three partials of DiffRules and the edges of the domains, against closed forms
# that take nothing from DiffRules: a power with a running-error exponent, `abs2`, `inv`, and exact
# operands, which add no term where their partial is not finite.
@testset "the written rules and the edges of RunningError, $T" for T in (Float64, Float32)
    # z = 4^(1/2) = 2: |y x^(y - 1)| bound(x) + |z log(x)| bound(y) + |z|
    p = RE{T}(T(4), T(1))^RE{T}(T(1) / 2, T(1) / 4)
    @test p.value == 2
    @test p.bound ≈ T(1) / 4 + log(T(2)) + 2 rtol = 8 * eps(T)
    # a negative base with an integral exponent, whose own term is zero, as in `x^2`
    x = RE{T}(-T(1) / 2, T(1))
    @test (x^T(2)).value == T(1) / 4
    @test (x^T(2)).bound == (x^2).bound == 1 + T(1) / 4
    # a zero base, where the partial in the exponent vanishes
    @test (RE{T}(zero(T), T(1))^T(2)).bound == 0
    # a zero exponent, where the power is one at every base and the partial in the base vanishes:
    # z = 1 carries its rounding, |z| = 1, and at a positive base |z log(x)| bound(y)
    for y in (RE{T}(zero(T), zero(T)), RE{T}(zero(T), T(1) / 4))
        w = RE{T}(zero(T), T(1))^y
        @test w.value == 1 && w.bound == 1
    end
    @test (RE{T}(T(4), T(1))^RE{T}(zero(T), zero(T))).bound == 1
    w = RE{T}(T(4), T(1))^RE{T}(zero(T), T(1) / 4)
    @test w.value == 1
    @test w.bound ≈ log(T(2)) / 2 + 1 rtol = 8 * eps(T)
    @test abs2(RE{T}(T(3), T(1))).bound == 3 + 3 + 9
    # z = 1/2: (0 + |z| 1) / 2 + |z|
    @test inv(RE{T}(T(2), T(1))).bound == T(1) / 4 + T(1) / 2
    v, β = T(0.37), T(0.25)
    @test log10(RE{T}(v, β)).bound ≈ β / (v * log(T(10))) + abs(log10(v)) rtol = 16 * eps(T)
    @test sqrt(RE{T}(v, β)).bound ≈ β / (2 * sqrt(v)) + sqrt(v) rtol = 16 * eps(T)
    a, b, βa, βb = T(1.3), T(0.6), T(0.5), T(0.75)
    @test atan(RE{T}(a, βa), RE{T}(b, βb)).bound ≈
          (b * βa + a * βb) / (a^2 + b^2) + atan(a, b) rtol = 16 * eps(T)
    # an exact zero adds no term where its partial is not finite; a zero with a bound has an
    # infinite one
    @test sqrt(zero(RE{T})).bound == 0
    @test hypot(zero(RE{T}), zero(RE{T})).bound == 0
    @test isinf(sqrt(RE{T}(zero(T), T(1))).bound)
end

"""
The grid points of `xs` at which `f`, evaluated in `RunningError{T}`, gives another type than
`RunningError{T}` or an error above `u · bound` against the function `exact` in `BigFloat`: once at
the exact operand `T(x)`, and once at the datum `x`, which the conversion rounds.
"""
function uncovered_points(f, exact, xs, ::Type{T}) where {T}
    u = big(eps(T)) / 2
    covered(z, e) = z isa RE{T} && abs(z.value - e) ≤ u * z.bound
    operand = filter(x -> !covered(f(RE{T}(T(x), zero(T))), exact(big(T(x)))), xs)
    datum = filter(x -> !covered(f(RE{T}(x)), exact(big(x))), xs)
    return (; operand, datum)
end

# `erf` counts two roundings of its result: `|2 exp(-v²)/√π| bound(x) + 2 |erf(v)|`, against the
# closed form and, in `Float32` and `Float64`, against the error in `BigFloat`.
@testset "erf of RunningError, $T" for T in (Float32, Float64, BigFloat)
    for v in (T(0.3), T(-1.7), T(3))
        z = erf(RE{T}(v, T(5)))
        @test z isa RE{T}
        @test z.value == erf(v)
        @test z.bound ≈ 10 * exp(-big(v)^2) / sqrt(big(π)) + 2 * abs(erf(big(v))) rtol = 16 *
                                                                                         eps(T)
    end
    # no other function of SpecialFunctions has a rule
    @test_throws r"^MethodError: no method matching \w*erfc\(::.*RunningError" erfc(RE{T}(T(0.3)))
    T === BigFloat && continue

    # the 4801 points of [-6, 6] at the distance 1/400, as exact rationals
    xs = (-2400:2400) .// 400
    ∂erf = x -> ForwardDiff.derivative(erf, x)
    ∂²erf = x -> ForwardDiff.derivative(∂erf, x)
    for (f, exact) in ((erf, erf), (∂erf, x -> 2 * exp(-x^2) / sqrt(big(π))),
        (∂²erf, x -> -4 * x * exp(-x^2) / sqrt(big(π))))
        failed = uncovered_points(f, exact, xs, T)
        @test isempty(failed.operand)
        @test isempty(failed.datum)
    end

    # an exact zero stays exact; a zero with a bound carries the derivative there, 2/√π
    z = erf(zero(RE{T}))
    @test z.value == 0 && z.bound == 0
    z = erf(RE{T}(zero(T), one(T)))
    @test z.value == 0
    @test z.bound ≈ 2 / sqrt(big(π)) rtol = 16 * eps(T)
    # the derivative underflows to zero, so the bound of the operand adds nothing
    for v in (T(30), floatmax(T)), s in (1, -1)

        z = erf(RE{T}(s * v))
        @test z.value == s && z.bound == 2
    end
    # an exact infinity adds no term; a converted one has the term 0 · ∞, as in `tanh`
    z = erf(RE{T}(T(Inf), zero(T)))
    @test z.value == 1 && z.bound == 2
    z = erf(RE{T}(T(Inf)))
    @test z.value == 1 && isnan(z.bound)
    z = erf(RE{T}(T(NaN)))
    @test isnan(z.value) && isnan(z.bound)
    v = nextfloat(zero(T))
    z = erf(RE{T}(v))
    @test z.value == erf(v) && isfinite(z.bound)
    # the operand's bound carries a cancellation, which two roundings of the result do not cover
    a, s = T === Float64 ? T(1e8) : T(1e4), T(0.3)
    z = erf((RE{T}(a, zero(T)) + RE{T}(s, zero(T))) - RE{T}(a, zero(T)))
    @test eps(T) * abs(z.value) < abs(z.value - erf(big(s))) ≤ big(eps(T)) / 2 * z.bound
end

# An irrational constant takes the element type of the `RunningError` beside it, in both orders of
# the arguments and inside a derivative; the rules of DiffRules for `erf` and `log2` hold constants
# of IrrationalConstants, which are no `Irrational`.
@testset "an irrational constant keeps the element type, $T" for T in (
    Float16, Float32, Float64, BigFloat)
    x = RE{T}(T(0.375), T(0.25))
    for P in (typeof(π), typeof(ℯ))
        @test promote_type(RE{T}, P) === RE{T}
        @test promote_type(P, RE{T}) === RE{T}
    end
    for y in (π * x, x * π, x + π, π - x, x / π, π / x)
        @test y isa RE{T}
    end
    # the converted constant carries one rounding: |π| bound(x) + |x| |π| + |π x|
    @test (π * x).value == T(π) * x.value
    @test (π * x).bound ≈ T(π) * x.bound + 2 * T(π) * x.value rtol = 8 * eps(T)
    for f in (erf, log2, exp2, y -> π * y)
        ∂f = y -> ForwardDiff.derivative(f, y)
        @test ∂f(x) isa RE{T}
        @test ForwardDiff.derivative(∂f, x) isa RE{T}
    end
end

# The plain value of a number at every depth of a `Dual`, whose partials and bounds hold other
# numbers than its value, and every other real number as it is.
@testset "plain_value, $T" for T in (Float32, Float64, BigFloat)
    dual(tag, x, p) = ForwardDiff.Dual{tag}(x, oftype(x, p))
    v = T(1.5)
    x = RE{T}(v, T(3))
    d₁ = dual(:a, x, 2)
    d₂ = dual(:b, d₁, 4)
    d₃ = dual(:c, d₂, 5)
    for y in (v, x, d₁, d₂, d₃, dual(:b, dual(:a, v, 2), 4))
        p = @inferred M.plain_value(y)
        @test p isa T
        @test p == 1.5
    end
    @test M.plain_value(3) === 3
    @test M.plain_value(1 // 3) === 1 // 3
    @test M.plain_value(true) === true
    @test isnan(@inferred M.plain_value(RE{T}(T(NaN))))
    @test M.plain_value(RE{T}(T(-Inf))) == -Inf
    @test !Base.isexported(M, :plain_value)
end

# The bound of one residual evaluation in `Float32` bounds its error, componentwise, against the
# same evaluation in `Float64` at the same iterate and the same data: the running error analysis
# is a first-order bound on every rounding, and the `Float64` evaluation's own error lies eight
# orders below it. On a linear density no elementary function rounds, so the bound holds.
@testset "the bound of a Float32 residual, $name" for (name, problem, method) in (
    ("tensor B-spline slab",
    Wave.problem(T = Float32, timespan = (0.0f0, 0.1f0), timestep = 0.05f0,
        xstep = 0.05f0),
    SpaceTimeGalerkin(TensorBSplineAnsatz(degree = 2, ncells = (2, 20),
        xspan = (0.0f0, 1.0f0), n = 3))),
    ("box scheme",
    Wave.problem(T = Float32, timespan = (0.0f0, 0.1f0), timestep = 0.05f0,
        xstep = 0.05f0, xspan = (0.0f0, 1.0f0)),
    BoxScheme()))
    int = GeometricIntegrator(problem, method)
    result = integrate(int)
    @test all(result.stats.converged)
    # the iterate and the data of the last step, perturbed off the solution so that the residual
    # has terms of order one
    x₀ = M.nlsolution(int)
    x = x₀ .* (1 .+ 0.01f0 .* sin.(Float32.(eachindex(x₀))))
    @test eltype(x) === Float32
    r32 = similar(x)
    M.residual!(r32, x, nothing, nothing, int)
    r64 = zeros(Float64, length(x))
    M.residual!(r64, Float64.(x), nothing, nothing, int)
    z = RE{Float32}.(x)
    b = similar(z)
    M.residual!(b, z, nothing, nothing, int)
    m = [e.bound for e in b]
    @test all(abs.(Float64.(r32) .- r64) .≤ eps(Float32) / 2 .* m)
    @test [e.value for e in b] ≈ r32 rtol = 8 * eps(Float32)
    @test M.roundoff_bound(x, nothing, nothing, int) ≈ eps(Float32) * norm(m) rtol = 8 *
                                                                                     eps(Float32)
end

# The bound evaluates in the vectors `roundoff_x` and `roundoff_b` of the cache of element type
# `RunningError{T}`, so after its first evaluation it allocates nothing on a slab or on the box
# scheme. Under explicit dense `AutoForwardDiff()` + `LUFactorization()` (and under the default
# `Float32` `AutoSparse` + pivoted dense LU), the smallest warm step stays within the ceilings
# measured at 72cef72 (576 / 304 B for the tensor B-spline slab, 0 / 0 B for its direct linear
# solve, and 3936 / 2896 B for the box scheme). Under the default `Float64` `AutoSparse` +
# `UMFPACKFactorization()`, colored Jacobian evaluation (`GeometricSolvers.jacobian!!`) and
# triangular solve (`GeometricSolvers.ldiv!!`) allocate 0 B, while a warm step stays within
# 128 KiB (UMFPACK's internal refactorisation workspace).
function _jac_allocations(J, jp, prob, x, p)
    GS.jacobian!!(J, jp, prob, x, p)
    return @allocated GS.jacobian!!(J, jp, prob, x, p)
end

function _ldiv_allocations(d, fac, r)
    GS.ldiv!!(d, fac, r)
    return @allocated GS.ldiv!!(d, fac, r)
end

@testset "the bound allocates nothing after its first evaluation, $T" for T in (Float64, Float32)
    main = T === Float64 ? (tbs = 576, direct = 0, box = 3936) :
           (tbs = 304, direct = 0, box = 2896)
    dense_newton = GS.Newton(; linsolve = GS.LUFactorization(),
        globalization = GS.DogLeg(), jacobian = M.AutoForwardDiff())
    wave(span, xstep) = Wave.problem(T = T, timespan = (zero(T), T(span)),
        timestep = T(0.05), xstep = T(xstep), xspan = (zero(T), one(T)))
    tbs(ncells) = TensorBSplineAnsatz(
        degree = 2, ncells = ncells, xspan = (zero(T), one(T)),
        n = 3)
    cases = (
        tbs = (wave(0.25, 0.05), SpaceTimeGalerkin(tbs((2, 20)), CoefficientRestriction())),
        direct = (wave(0.25, 0.25),
            SpaceTimeGalerkin(tbs((2, 4)), CoefficientRestriction(); linear_solver = true)),
        box = (wave(0.2, 0.05), BoxScheme()))
    for (name, (problem, method)) in pairs(cases)
        # Explicit dense Newton keeps the dense ceilings; direct linear solve stays 0 B
        kw = name === :direct ? (;) : (; solver = dense_newton)
        integrate(GeometricIntegrator(problem, method; kw...))
        int = GeometricIntegrator(problem, method; kw...)
        steps = later_step_allocations(int)
        x = copy(M.nlsolution(int))
        z = RE{T}.(x)
        r = residual_allocations(similar(z), z, int)
        # the clause's domain is `--check-bounds=auto`; skipped where a run forces
        # `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test (@allocated collect(x)) > 0
            if name === :box
                @test r == 0
                @test bound_allocations(x, int) == 0
                @test minimum(steps) ≤ main.box
            else
                @test bound_allocations(x, int) == 0
                @test minimum(steps) ≤ main[name]
            end
        end

        name === :direct && continue
        # Default sparse AD solver: Float32 stays within the tight ceilings; Float64 UMFPACK has
        # 0 B colored Jacobian and 0 B ldiv!! and warm step <= 128 KiB
        integrate(GeometricIntegrator(problem, method))
        int_sp = GeometricIntegrator(problem, method)
        steps_sp = later_step_allocations(int_sp)
        x_sp = copy(M.nlsolution(int_sp))
        z_sp = RE{T}.(x_sp)
        r_sp = residual_allocations(similar(z_sp), z_sp, int_sp)
        if Base.JLOptions().check_bounds != 1
            @test bound_allocations(x_sp, int_sp) == 0
            name === :box && @test r_sp == 0
            if T === Float32
                @test minimum(steps_sp) ≤ main[name]
            else
                s = GeometricIntegratorsBase.solver(int_sp)
                st = s.state
                sol0 = GeometricIntegratorsBase.current(
                    GeometricIntegratorsBase.solutionstep(int_sp, GeometricSolution(problem)[0]))
                p_step = (sol0, parameters(problem),
                    GeometricIntegratorsBase.withoutsolver(int_sp))
                @test _jac_allocations(st.J, st.jacprep, s.prob, x_sp, p_step) == 0
                # SparseArrays v1.14.0 UMFPACK ldiv! allocates a 2000 B internal workspace per call
                if VERSION < v"1.14-"
                    @test _ldiv_allocations(copy(st.d), st.fac, copy(st.Fx)) == 0
                else
                    @test _ldiv_allocations(copy(st.d), st.fac, copy(st.Fx)) ≤ 4096
                end
                @test minimum(steps_sp) ≤ 128 * 1024
            end
        end
    end
end

function _fused_allocations(f::F, x, p, int) where {F}
    f(x, nothing, p, int)
    return @allocated f(x, nothing, p, int)
end

@testset "fused residual and round-off bound, $T" for T in (Float64, Float32)
    # Empty residual buffer returns (zero(T), zero(T)) with element type T
    empty_b = RE{T}[]
    empty_z = RE{T}[]
    empty_x = T[]
    r_empty, β_empty = @inferred M.running_residual_and_bound(
        (b, z) -> nothing, empty_b, empty_z, empty_x, 2)
    @test r_empty === zero(T)
    @test β_empty === zero(T)

    # Non-empty running_residual_and_bound agrees with 2-norm of values and p-norm of bounds
    x_vec = T[1.25, -0.75, 0.5]
    b_re = Vector{RE{T}}(undef, length(x_vec))
    z_re = Vector{RE{T}}(undef, length(x_vec))
    f_simple!(b, z) = (
        b[1] = z[1]^2 + z[2]; b[2] = z[2] * z[3] - one(z[1]); b[3] = sin(z[3]))
    for pnorm in (2, Inf)
        r_val, β_val = M.running_residual_and_bound(f_simple!, b_re, z_re, x_vec, pnorm)
        @test r_val isa T
        @test β_val isa T
        @test r_val ≈ norm([e.value for e in b_re], 2) rtol = 8 * eps(T)
        @test β_val ≈ eps(T) * norm([e.bound for e in b_re], pnorm) rtol = 8 * eps(T)
        @test abs(r_val - norm([e.bound for e in b_re], 2)) > T(1e-2) * r_val
    end

    # Fused roundoff_residual_and_bound and step_residual_and_bound match separate calls
    wave_p = Wave.problem(T = T, timespan = (zero(T), T(0.1)), timestep = T(0.05),
        xstep = T(0.1), xspan = (zero(T), one(T)))
    tbs_m = SpaceTimeGalerkin(
        TensorBSplineAnsatz(degree = 2, ncells = (2, 10), xspan = (zero(T), one(T)), n = 3),
        CoefficientRestriction())
    for (label, method) in (("tensor B-spline slab", tbs_m), ("box scheme", BoxScheme()))
        int = GeometricIntegrator(wave_p, method)
        integrate(int)
        x0 = M.nlsolution(int)
        # Perturb off the converged iterate so r₀ is O(1) while β is O(eps(T))
        x = x0 .* (one(T) .+ T(0.05) .* sin.(T.(eachindex(x0)))) .+ T(0.02)
        pars = parameters(wave_p)
        r_sep = M.guess_residual(x, nothing, pars, int)
        β_sep = M.roundoff_bound(x, nothing, pars, int)
        r_fused, β_fused = @inferred M.roundoff_residual_and_bound(x, nothing, pars, int)
        @test r_fused isa T && β_fused isa T
        @test r_fused > zero(T) && β_fused > zero(T)
        @test isapprox(r_fused, r_sep; rtol = 8 * eps(T))
        @test isapprox(β_fused, β_sep; rtol = 8 * eps(T))
        r_step, β_step = @inferred M.step_residual_and_bound(x, nothing, pars, int)
        @test r_step === r_fused && β_step === β_fused
        # skipped where a run forces `--check-bounds=yes`
        if Base.JLOptions().check_bounds != 1
            @test (@allocated collect(x)) > 0
            @test _fused_allocations(M.roundoff_residual_and_bound, x, pars, int) == 0
            @test _fused_allocations(M.step_residual_and_bound, x, pars, int) == 0
        end

        # Non-default tolerances disable the round-off bound: β === zero(T), r₀ matches guess_residual
        int_unbounded = GeometricIntegrator(wave_p, method; f_abstol = T(1e-4))
        integrate(int_unbounded)
        r_ub, β_ub = @inferred M.step_residual_and_bound(x, nothing, pars, int_unbounded)
        @test r_ub isa T && β_ub === zero(T)
        @test isapprox(r_ub, M.guess_residual(x, nothing, pars, int_unbounded); rtol = 8 *
                                                                                       eps(T))
    end
end
