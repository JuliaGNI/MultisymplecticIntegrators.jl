# Darboux coordinates of two atoms θ = (s₁, w₁, s₂, w₂) with fixed masses, and the midpoint rule in
# them: a symplectic step to compare the step of `LeafMethod` with. The form ω = dϑ is invariant
# under the translation of both atoms, whose momentum map is J. At fixed r = s₁ − s₂ and J one
# quadrature in w₂ is left. The step costs nested derivatives of ϑ.
module TwoAtomChart
using ForwardDiff, LinearAlgebra, StaticArrays
const FD = ForwardDiff
plain(x) = x isa FD.Dual ? plain(FD.value(x)) : x
unit(i) = SVector{4}(ntuple(==(i), 4))
part(f, θ, i) = FD.derivative(e -> f(θ + e * unit(i)), zero(θ[1]))

# Gauss–Legendre nodes and weights on (0, 1)
function gauss(n)
    F = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]))
    return Tuple((F.values .+ 1) ./ 2), Tuple(F.vectors[1, :] .^ 2)
end

# the width w₁ with J(r, w₁, 0, w₂) = j: a bracketed Newton iteration on the plain values, and three
# Newton steps that carry the derivatives. J falls with w₁
function width(J, r, j, w₂, guess)
    f(w, r, w₂) = J(SVector(promote(r, w, zero(r), w₂)))
    r₀, v₀, j₀, w, lo, hi = plain(r), plain(w₂), plain(j), plain(guess), 0.2, 50.0
    f(hi, r₀, v₀) < j₀ < f(lo, r₀, v₀) ||
        error("no width w₁ in [0.2, 50] has this momentum")
    for _ in 1:80
        g = f(w, r₀, v₀) - j₀
        g > 0 ? (lo = w) : (hi = w)
        v = w - g / FD.derivative(x -> f(x, r₀, v₀), w)
        v = lo < v < hi ? v : (lo + hi) / 2
        done = abs(v - w) < 1e-13w
        w = v
        done && break
    end
    v = w + zero(r + j + w₂)
    for _ in 1:3
        v -= (f(v, r, w₂) - j) / FD.derivative(x -> f(x, r, w₂), v)
    end
    return v
end

# The coordinates χ: the pairs are (χ₁, χ₃ = J) and (χ₂ = r, χ₄).
function chart(ϑ, J, θ, rule)
    function component(r, j, w₂)
        q = SVector(promote(r, width(J, r, j, w₂, θ[2]), zero(r), w₂))
        c = ϑ(q)
        return c[4] - c[2] * part(J, q, 4) / part(J, q, 2)
    end
    r, w₂, j = θ[1] - θ[3], θ[4], J(θ)
    S(r, j) = sum(w * component(r, j, 2 + c * (w₂ - 2)) for (c, w) in zip(rule...)) *
              (w₂ - 2)
    a = ϑ(θ)
    e = a[2] / part(J, θ, 2)
    return SVector(θ[3] - e + FD.derivative(x -> S(r, x), j), r, j,
        a[1] - e * part(J, θ, 1) - FD.derivative(x -> S(x, j), r))
end
# ‖Dχᵀ K Dχ − ω‖/‖ω‖, where the sign of each pair is free
function chart_error(ϑ, J, ω, θ, rule)
    D = FD.jacobian(t -> chart(ϑ, J, t, rule), θ)
    K = SMatrix{4, 4}([0 0 1 0; 0 0 0 1; -1 0 0 0; 0 -1 0 0])
    M = SMatrix{4, 4}([0 0 1 0; 0 0 0 -1; -1 0 0 0; 0 1 0 0])
    return minimum(norm(D' * k * D - ω) / norm(ω) for k in (K, -K, M, -M))
end

# The rate in the chart is differentiated at the plain state, so the iteration converges linearly:
# where the atoms meet, a step of 0.1 takes 23 iterations.
function newton(f, u)
    for _ in 1:60
        d = FD.jacobian(f, u) \ f(u)
        u -= d
        norm(d) < 1e-12 * (1 + norm(u)) && return u
    end
    error("the midpoint rule in the chart does not converge")
end
# one step of the midpoint rule in the chart for θ̇ = v(θ)
function chart_step(ϑ, J, v, θ, h; rule = gauss(16))
    χ(t) = chart(ϑ, J, t, rule)
    c = χ(θ)
    m = newton(θ + h / 2 * v(θ)) do u
        rate = FD.derivative(e -> χ(u + e * v(plain.(u))), 0.0)
        χ(u) - c - h / 2 * rate
    end
    return newton(u -> χ(u) - 2χ(m) + c, 2m - θ)
end
end
