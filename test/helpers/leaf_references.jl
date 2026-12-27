# The references of the verification of `LeafMethod`: exact solutions, and integrators of the reduced
# flow that share no code with the package. The module loads no function of the package.
module LeafReferences
using ForwardDiff, LinearAlgebra, StaticArrays
const FD = ForwardDiff

# ------------------------------------------------------------------ the exact solutions
# The pulse of the transport runs on the unit period: positive, one steep and one flat side.
function pulse(x)
    y = 2oftype(x, π) * (x - 7 // 20)
    return exp(8(cos(y + 4cos(y) / 5) - 1)) * (1 + 3sin(3y) / 5)
end
shifted(t, x) = pulse(x - t)

# u_t + (c u)_x = 0 with c = 1 + a sin 2πx. y = tan πx obeys y′ = π(y² + 2ay + 1), so the
# foot ξ of the characteristic that is at x at the time t has a closed form.
const SPEED = 3 // 10
speed(x) = 1 + SPEED * sin(2oftype(x, π) * x)
function foot(t, x)
    p, a = oftype(x, π), oftype(x, SPEED)
    b = sqrt(1 - a^2)
    return atan(b * tan(atan((tan(p * x) + a) / b) - p * b * t) - a) / p
end
varied(t, x) = (ξ = foot(t, x); pulse(ξ) * speed(ξ) / speed(x))

# Burgers before the shock: u₀(ξ) with ξ + t u₀(ξ) = x, by bisection. 0 < u₀ < 2, and the left
# side increases with ξ up to the shock at 1/max(−u₀′).
wave(x) = (p = oftype(x, π); 1 + sin(2p * x) / 2 + cos(4p * x + 7 // 10) / 10)
wave_slope(x) = FD.derivative(wave, x)
wave_shock() = inv(maximum(x -> -wave_slope(x), range(0.0, 1.0; length = 100_001)))
function steepened(t, x)
    a, b = x - 2t, x
    for _ in 1:(precision(x) + 8)
        c = (a + b) / 2
        c + t * wave(c) < x ? (a = c) : (b = c)
    end
    return wave((a + b) / 2)
end

# Korteweg–de Vries, u_t + u uₓ + uₓₓₓ = 0, on the line: solitons 12κ² sech²(κ(x − 4κ²t)).
# u = 12 ∂ₓ² log F. Long before the collision the free solitons are at x₁ + 4κ₁²t and x₂ + 4κ₂²t.
shifts(κ₁, κ₂) = (d = log((κ₁ + κ₂) / (κ₁ - κ₂)); (d / κ₁, -d / κ₂))
function two_solitons(κ₁, κ₂, x₁, x₂)
    b = ((κ₁ - κ₂) / (κ₁ + κ₂))^2
    c₂ = x₂ + log(b) / 2κ₂
    return function (t, x)
        p, q = 2κ₁ * (x - x₁ - 4κ₁^2 * t), 2κ₂ * (x - c₂ - 4κ₂^2 * t)
        m = max(zero(p), p, q, p + q)
        e = (exp(-m), exp(p - m), exp(q - m), b * exp(p + q - m))
        k = (0, 2κ₁, 2κ₂, 2κ₁ + 2κ₂)
        F, F₁, F₂ = sum(e), sum(e .* k), sum(e .* k .^ 2)
        return 12(F * F₂ - F₁^2) / F^2
    end
end

# u_t at (t, x)
rate(u, t, x) = FD.derivative(s -> u(s, x), t)

# ------------------------------------------------------------------ the reduced flow, one family
# ω θ̇ = −∇H with ω_ij = ½∫(∂_iu ∂_jU − ∂_ju ∂_iU) dx, for a primitive U(θ, x) and a density
# h(u, w, x), by the uniform rule with n points. The package builds its step from ϑ and ∂ϑ instead.
struct Flow{F, H}
    U::F
    h::H
    L::Float64
    n::Int
end
nodes(f::Flow) = range(0.0, f.L; length = f.n + 1)[1:(end - 1)]
density(f::Flow, θ, x) = FD.derivative(y -> f.U(θ, y), x)
function hamiltonian(f::Flow, θ)
    return f.L / f.n * sum(nodes(f)) do x
        u, w = density(f, θ, x), FD.derivative(y -> density(f, θ, y), x)
        f.h(u, w, x)
    end
end
function form(f::Flow, θ::SVector{N, T}) where {N, T}
    W = zero(SMatrix{N, N, T})
    for x in nodes(f)
        a = FD.gradient(t -> density(f, t, x), θ)
        A = FD.gradient(t -> f.U(t, x), θ)
        W += a * A'
    end
    return (W - W') * (f.L / f.n / 2)
end
velocity(f::Flow, θ) = -(form(f, θ) \ FD.gradient(t -> hamiltonian(f, t), θ))
function runge_kutta(f, y, h, n)
    for _ in 1:n
        a = f(y)
        b = f(y + h / 2 * a)
        c = f(y + h / 2 * b)
        d = f(y + h * c)
        y += h / 6 * (a + 2b + 2c + d)
    end
    return y
end
reduced(f::Flow, θ, t, n) = runge_kutta(q -> velocity(f, q), θ, t / n, n)

# ------------------------------------------------------------------ the reduced flow of KdV atoms
# sech² atoms on the line with every derivative written by hand, nodes that move with the atoms, and
# the Runge–Kutta pair of Dormand and Prince with step control.
function atom_rate(θ, m; res = 5, reach = 22)
    K = length(m)
    lo = minimum(θ[2k - 1] - reach * θ[2k] for k in 1:K)
    hi = maximum(θ[2k - 1] + reach * θ[2k] for k in 1:K)
    Δ = minimum(θ[2k] for k in 1:K) / res
    x = lo:Δ:hi
    n = length(x)
    u, g, a, A = zeros(n), zeros(n), zeros(n, 2K), zeros(n, 2K)
    for k in 1:K, r in 1:n

        s, w = θ[2k - 1], θ[2k]
        z = (x[r] - s) / w
        t, c = tanh(z), sech(z)^2
        v = m[k] / 2w * c
        u[r] += v
        g[r] += v * (4 - 6c) / w^2
        a[r, 2k - 1], A[r, 2k - 1] = 2t / w * v, -v
        a[r, 2k], A[r, 2k] = (2z * t - 1) / w * v, -z * v
    end
    g .+= u .^ 2 ./ 2
    W = Δ * (a' * A)
    return -(((W - W') / 2) \ (Δ * (a' * g)))
end
const TABLEAU = ([1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
const EMBEDDED = [71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40]
function dormand_prince(f, y, T; tol = 1e-9, h = 1e-3)
    t, k₁ = 0.0, f(y)
    while t < T * (1 - 1e-14)
        h = min(h, T - t)
        k = [k₁]
        for row in TABLEAU
            push!(k, f(y + h * sum(row[i] * k[i] for i in eachindex(row))))
        end
        e = norm(h * sum(EMBEDDED[i] * k[i] for i in 1:7)) / (tol * (1 + norm(y)))
        if e <= 1
            t, y, k₁ = t + h, y + h * sum(TABLEAU[6][i] * k[i] for i in 1:6), k[7]
        end
        h *= clamp(0.9 * (e + 1e-14)^(-0.2), 0.2, 4.0)
        h > 1e-9 || error("the reduced flow needs a step below 1e-9 at t = $t")
    end
    return y
end
# the shifts of the atoms after a collision from the distance d, against free motion
function reduced_shifts(κ₁, κ₂; d = 20.0, tol = 1e-9, res = 5)
    T = 2d / (4κ₁^2 - 4κ₂^2)
    y = dormand_prince(q -> atom_rate(q, (24κ₁, 24κ₂); res), [0.0, 1 / κ₁, d, 1 / κ₂], T; tol)
    return y[1] - 4κ₁^2 * T, y[3] - d - 4κ₂^2 * T
end
end
