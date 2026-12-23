# The families of densities on a leaf and the periodic sum of a primitive: the sum and its
# derivatives against closed forms in wider precision, its refusals, its types, allocations and
# round-off bound, the two default functions of a family, and the optional pair.

using ForwardDiff
using MultisymplecticIntegrators
using MultisymplecticIntegrators: density, variation
using SpecialFunctions: erf
using StaticArrays: SVector
using Test

include("../helpers/allocations.jl")

const M = MultisymplecticIntegrators
const RE = M.RunningError

# The derivatives of the periodic sum by nested ForwardDiff derivatives, as a caller takes them.
sum_value(G, x, s, w, L) = periodic_sum(G, x, s, w, L)
sum_s(G, x, s, w, L) = ForwardDiff.derivative(s -> periodic_sum(G, x, s, w, L), s)
sum_w(G, x, s, w, L) = ForwardDiff.derivative(w -> periodic_sum(G, x, s, w, L), w)
sum_x(G, x, s, w, L) = ForwardDiff.derivative(x -> periodic_sum(G, x, s, w, L), x)
sum_xx(G, x, s, w, L) = ForwardDiff.derivative(x -> sum_x(G, x, s, w, L), x)
sum_wxx(G, x, s, w, L) = ForwardDiff.derivative(w -> sum_xx(G, x, s, w, L), w)

# Each function with the order of its derivative.
const DERIVATIVES = (
    (sum_value, 0), (sum_s, 1), (sum_w, 1), (sum_x, 1), (sum_xx, 2), (sum_wxx, 3))

# The function G and its first three derivatives in closed form.
function closed_forms(::typeof(erf), z)
    g = 2 * exp(-z^2) / sqrt(oftype(z, π))
    return (erf(z), g, -2z * g, (4z^2 - 2) * g)
end
function closed_forms(::typeof(tanh), z)
    t = tanh(z)
    g = 1 - t^2
    return (t, g, -2t * g, (6t^2 - 2) * g)
end

# The six functions of `DERIVATIVES` for the period 1, from 120 pairs of images around the period
# of 0 in 320 bits. The limits of `erf` and `tanh` add up to zero, so the sum over the images is
# the primitive, and it needs no constant for the period of the point.
function reference(G, x, s, w)
    return setprecision(BigFloat, 320) do
        X, S, W = BigFloat(x), BigFloat(s), BigFloat(w)
        total = zeros(BigFloat, 6)
        for j in -120:120
            z = (X - S + j) / W
            g0, g1, g2, g3 = closed_forms(G, z)
            total .+= (g0, -g1 / W, -z * g1 / W, g1 / W, g2 / W^2, -(z * g3 + 2g2) / W^3)
        end
        return total
    end
end

pulse(z) = exp(-z^2)
slow_below(z) = z < 0 ? tanh(z / 8) : tanh(z)
slow_above(z) = -slow_below(-z)
step_of_three(z) = 1 + 3 * tanh(z)

# Gaussian atoms with fixed masses on the period 1; θ holds the centre and the width of each.
struct GaussianAtoms{K, T} <: LeafAnsatz
    masses::NTuple{K, T}
end
function M.primitive(a::GaussianAtoms{K}, θ, x) where {K}
    return sum(ntuple(
        k -> a.masses[k] * periodic_sum(erf, x, θ[2k - 1], θ[2k], 1) / 2, Val(K)))
end

# A warp of u₀(y) = 1 + cos(2πy)/2, once by its primitive and once by the optional pair.
struct WarpPrimitive <: LeafAnsatz end
struct WarpPair <: LeafAnsatz end
function warp(θ, x)
    z = 2π * (x - θ[1])
    return x - θ[1] + θ[2] * sin(z) + θ[3] * sin(2z) + θ[4] * cos(z)
end
warp_profile(y) = 1 + cos(2π * y) / 2
M.primitive(::WarpPrimitive, θ, x) = (ψ = warp(θ, x); ψ + sin(2π * ψ) / 4π)
function M.density(::WarpPair, θ, x)
    return warp_profile(warp(θ, x)) * ForwardDiff.derivative(y -> warp(θ, y), x)
end
function M.variation(::WarpPair, θ, V, x)
    return warp_profile(warp(θ, x)) * ForwardDiff.derivative(ε -> warp(θ + ε * V, x), 0.0)
end

# A primitive that differentiates with ForwardDiff inside, through a function that captures x.
struct InnerDerivative <: LeafAnsatz end
function M.primitive(::InnerDerivative, θ, x)
    return ForwardDiff.derivative(c -> erf((x - c * θ[1]) / θ[2]), one(eltype(θ)))
end

struct NoPrimitive <: LeafAnsatz end

function exception(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

@testset "Periodic sum" begin
    @testset "The place of the atom, $T" for T in (Float32, Float64, BigFloat)
        w = T(1) / 8
        for a in (0, 1, -4, 5, 1024)
            s = a + T(1) / 4
            @test sum_x(erf, s, s, w, 1)≈reference(erf, s, s, w)[4] rtol=16 * eps(T)
        end
    end

    @testset "One period further, $T" for T in (Float32, Float64, BigFloat)
        s = T(1) / 4
        for G in (erf, tanh), w in (T(1) / 10, T(1) / 2, T(2)), i in 0:32
            x = T(i) / 16
            step = periodic_sum(G, x + 1, s, w, 1) - periodic_sum(G, x, s, w, 1)
            @test abs(step - 2) ≤ 64 * eps(T)
        end
        for G in (erf, tanh), w in (T(1) / 10, T(3) / 2)

            x = T(3) / 4
            jump = periodic_sum(G, x + eps(T), s, w, 1) -
                   periodic_sum(G, x - eps(T), s, w, 1)
            @test abs(jump) ≤ 16 * eps(T)
        end
    end

    @testset "The truncation, $T" for T in (Float32, Float64, BigFloat)
        s = T(3) / 10
        for G in (erf, tanh), w in T.((2, 10, 30, 70, 100)) ./ 100

            worst = zeros(6)
            for i in 0:24
                x = T(i) / 24
                exact = reference(G, x, s, w)
                for (n, (f, m)) in enumerate(DERIVATIVES)
                    error = abs(f(G, x, s, w, 1) - exact[n]) * w^m / eps(T)
                    worst[n] = max(worst[n], error)
                end
            end
            @test all(≤(32), worst)
        end
    end

    @testset "A period other than one, $T" for T in (Float32, Float64)
        x, s, w, L = T(7) / 3, T(-1) / 5, T(1) / 2, T(5) / 2
        exact = reference(tanh, big(x) / L, big(s) / L, big(w) / L)
        @test abs(periodic_sum(tanh, x, s, w, L) - exact[1]) ≤ 32 * eps(T)
        @test abs(sum_x(tanh, x, s, w, L) - exact[4] / L) ≤ 32 * eps(T) / w
        difference = periodic_sum(tanh, x + L, s, w, L) - periodic_sum(tanh, x, s, w, L)
        @test abs(difference - 2) ≤ 64 * eps(T)
    end

    # Each side reaches its limit at its own distance, and the limits need not add up to zero.
    @testset "The limits of G, $G" for G in (slow_below, slow_above, step_of_three)
        upper, lower = G(Inf), G(-Inf)
        s, w = 0.3, 0.2
        for x in (0.1, 0.45, 1.7, -2.2)
            exact = sum(j -> G((big(x) - s + j) / w), -120:120) - 120 * (big(upper) + lower)
            @test abs(periodic_sum(G, x, s, w, 1) - exact) ≤ 64 * eps() * (upper - lower)
        end
        difference = periodic_sum(G, 1.45, s, w, 1) - periodic_sum(G, 0.45, s, w, 1)
        @test abs(difference - (upper - lower)) ≤ 64 * eps() * (upper - lower)
    end

    @testset "Arguments that give no sum, $T" for T in (Float32, Float64)
        x, s, w = T(1) / 3, T(1) / 4, T(1) / 10
        no_sum(args...) = isnan(periodic_sum(args...)) && isnan(sum_x(args...))
        for G in (tanh, pulse)
            @test !no_sum(G, x, s, w, 1)
            @test no_sum(G, T(NaN), s, w, 1)
            @test no_sum(G, x, T(NaN), w, 1)
            @test no_sum(G, x, s, T(NaN), 1)
            @test no_sum(G, x, s, T(Inf), 1)
            @test no_sum(G, x, s, zero(T), 1)
            @test no_sum(G, x, s, -w, 1)
            @test no_sum(G, T(Inf), s, w, 1)
            @test isnan(sum_xx(G, x, s, zero(T), 1))
            @test isnan(sum_w(G, x, s, -w, 1))
        end
        @test no_sum(atan, x, s, w, 1)
        # w = Inf returns NaN immediately without looping over MAX_IMAGE_PAIRS
        calls = Ref(0)
        counted_tanh(z) = (calls[] += 1; tanh(z))
        @test isnan(periodic_sum(counted_tanh, x, s, T(Inf), 1))
        @test calls[] ≤ 4
        odd_pulse(z) = isfinite(z) ? z * exp(-z^2) : zero(z)
        @test isnan(periodic_sum(odd_pulse, x, s, T(Inf), 1))
        for L in (0, -1, T(NaN), T(Inf))
            for f in (sum_value, sum_x)
                e = exception(() -> f(tanh, x, s, w, L))
                @test e isa ArgumentError
                @test occursin("the period must be finite and positive", e.msg)
            end
        end
    end

    # tanh reaches its limits in Float64 at 19.06, so 1000 pairs serve a width of up to 52 periods.
    @testset "The limit of 1000 pairs" begin
        @test isfinite(periodic_sum(tanh, 0.3, 0.1, 52.0, 1))
        @test isnan(periodic_sum(tanh, 0.3, 0.1, 53.0, 1))
    end

    @testset "Types and allocations" begin
        third, quarter, tenth = 1.0f0 / 3, 0.25f0, 0.1f0
        @test @inferred(periodic_sum(erf, third, quarter, tenth, 1)) isa Float32
        @test @inferred(periodic_sum(erf, third, quarter, tenth, 1.0f0)) isa Float32
        @test @inferred(periodic_sum(erf, 1 / 3, 0.25, 0.1, 1.0)) isa Float64
        @test @inferred(periodic_sum(erf, big(1) / 3, 0.25, big(0.1), 1.0)) isa BigFloat
        @test @inferred(periodic_sum(erf, 3, 1, 2, 5)) isa Float64
        # a sum that has no value has the type of the others
        @test @inferred(periodic_sum(erf, third, quarter, -tenth, 1)) isa Float32
        # the difference x - s is formed in the type of the result
        @test periodic_sum(erf, third, tenth, 0.2, 1) ==
              periodic_sum(erf, Float64(third), Float64(tenth), 0.2, 1)
        for T in (Float32, Float64), G in (erf, tanh)

            args = (G, T(1) / 3, T(1) / 4, T(1) / 10, 1)
            @test @inferred(sum_xx(args...)) isa T
            @test min_allocated(sum_value, args...) == 0
            @test min_allocated(sum_xx, args...) == 0
        end
        @test min_allocated(collect, (1.0, 2.0)) > 0
    end

    @testset "The round-off bound covers the error, $T" for T in (Float32, Float64)
        for G in (erf, tanh), w in T.((1 // 25, 1 // 5, 3 // 5, 3 // 2)),
            k in (0, 1, -3, 1000)
            s = T(3) / 10 + k
            for (f, m) in DERIVATIVES
                covered = true
                for i in 0:23
                    x = T(i) / 24
                    r = f(G, RE{T}(x, 0), RE{T}(s, 0), RE{T}(w, 0), 1)
                    exact = f(G, big(x), big(s), big(w), 1)
                    covered &= r isa RE{T} &&
                               abs(r.value - exact) ≤
                               eps(T) / 2 * big(r.bound) + floatmin(T) / big(w)^m
                end
                @test covered
            end
        end
    end
end

@testset "Families of a leaf" begin
    @testset "The defaults against closed forms, $T" for T in (Float32, Float64)
        atoms = GaussianAtoms(T.((0.6, 0.4)))
        θ = T[0.3, 0.05, 0.7, 0.3]
        V = T[0.2, -0.1, 0.3, 0.4]
        function closed(x)
            u, v = big(0.0), big(0.0)
            for k in 1:2, j in -8:8

                m, s, w = big.((atoms.masses[k], θ[2k - 1], θ[2k]))
                z = (x - s + j) / w
                g = m * exp(-z^2) / (sqrt(big(π)) * w)
                u += g
                v -= g * (V[2k - 1] + z * V[2k])
            end
            return u, v
        end
        for container in (Vector{T}, SVector{4, T}), i in 0:24

            x = T(i) / 24
            u, v = closed(x)
            θc, Vc = container(θ), container(V)
            @test abs(density(atoms, θc, x) - u) ≤ 32 * eps(T)
            @test abs(variation(atoms, θc, Vc, x) - v) ≤ 32 * eps(T)
        end
        V_range = T(0.1):T(0.1):T(0.4)
        @test variation(atoms, θ, V_range, T(0.25)) ≈
              variation(atoms, θ, collect(V_range), T(0.25)) rtol = 8 * eps(T)
    end

    @testset "The optional pair" begin
        θ = [0.2, 0.03, -0.01, 0.02]
        V = [0.3, -0.2, 0.5, 0.1]
        along_V(f) = ForwardDiff.derivative(ε -> f(θ + ε * V), 0.0)
        u_x(a, θ, x) = ForwardDiff.derivative(y -> density(a, θ, y), x)
        u_V(a, x) = along_V(θ -> density(a, θ, x))
        u_xV(a, x) = along_V(θ -> u_x(a, θ, x))
        U_Vx(a, x) = ForwardDiff.derivative(y -> variation(a, θ, V, y), x)
        a, b = WarpPrimitive(), WarpPair()
        bound = 256 * eps()
        constant = variation(a, θ, V, 0.0) - variation(b, θ, V, 0.0)
        for i in 0:24
            x = i / 24
            @test abs(density(a, θ, x) - density(b, θ, x)) ≤ bound
            @test abs(u_x(a, θ, x) - u_x(b, θ, x)) ≤ bound
            @test abs(u_V(a, x) - u_V(b, x)) ≤ bound
            @test abs(u_xV(a, x) - u_xV(b, x)) ≤ bound
            @test abs(variation(a, θ, V, x) - variation(b, θ, V, x) - constant) ≤ bound
            @test abs(u_V(b, x) - U_Vx(b, x)) ≤ bound
        end
    end

    @testset "A primitive that calls ForwardDiff, $T" for T in (Float32, Float64)
        θ₂, x = T(1) / 2, T(1) / 3
        slope = ForwardDiff.derivative(
            θ₁ -> density(InnerDerivative(), SVector(θ₁, θ₂), x), T(1) / 5)
        @test slope isa T
        @test abs(slope + 0.6426992778780165) ≤ 16 * eps(T)
    end

    @testset "Missing methods and wrong shapes" begin
        atoms = GaussianAtoms((0.6, 0.4))
        θ = [0.3, 0.05, 0.7, 0.3]
        for f in (() -> density(NoPrimitive(), θ, 0.1),
            () -> variation(NoPrimitive(), θ, θ, 0.1))
            e = exception(f)
            @test e isa MethodError
            @test e.f === primitive
        end
        for n in (1, 3, 5)
            @test exception(() -> variation(atoms, θ, ones(n), 0.1)) isa DimensionMismatch
            @test exception(() -> variation(
                atoms, SVector{4}(θ), ones(SVector{n}), 0.1)) isa DimensionMismatch
        end
        for short in (θ[1:3], θ[1:0], SVector{3}(θ[1:3]), SVector{0, Float64}(), [])
            @test exception(() -> density(atoms, short, 0.1)) isa BoundsError
            @test exception(() -> variation(atoms, short, short, 0.1)) isa BoundsError
        end
    end

    @testset "Types and allocations of the functions, $T" for T in (Float32, Float64)
        atoms = GaussianAtoms(T.((0.6, 0.4)))
        θ, V, x = T[0.3, 0.05, 0.7, 0.3], T[0.2, -0.1, 0.3, 0.4], T(1) / 3
        θs, Vs = SVector{4}(θ), SVector{4}(V)
        @test @inferred(density(atoms, θ, x)) isa T
        @test @inferred(variation(atoms, θ, V, x)) isa T
        @test @inferred(density(atoms, θs, x)) isa T
        @test @inferred(variation(atoms, θs, Vs, x)) isa T
        @test min_allocated(density, atoms, θs, x) == 0
        @test min_allocated(variation, atoms, θs, Vs, x) == 0
        @test min_allocated(density, atoms, θ, x) == 0
        @test min_allocated(variation, atoms, θ, V, x) > 0
    end

    @testset "The names" begin
        @test all(n -> Base.isexported(M, n), (:LeafAnsatz, :primitive, :periodic_sum))
        @test all(n -> Base.ispublic(M, n) && !Base.isexported(M, n), (
            :density, :variation))
        for name in (:density, :variation)
            @test haskey(Base.Docs.meta(M), Base.Docs.Binding(M, name))
        end
    end
end
