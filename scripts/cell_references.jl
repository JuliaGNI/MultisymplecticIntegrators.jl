# The numbers that the manual's page of the space-time cells and the tests of `CellAnsatz` state,
# from an implementation of the scheme that loads nothing of the package:
#
#     julia --startup-file=no scripts/cell_references.jl [values] [ratios] [nodes]
#
# Without an argument all three parts run. The script writes no file.
#
# The density is L = v²/2 − w²/2 − β (1 − cos u) on the periodic interval (0, 1), so λ = c = 1. On
# each cell u = Σᵢ cᵢ φᵢ, with φᵢ from an SVD of the products of Legendre polynomials and the
# features. For every φ of cell k,
#
#     ∫∫ (u_t φ_t − u_x φ_x − β sin(u) φ) − ∫ p φ(top) + ∫ p⁻ φ(bottom) − ∫ σₖ φ(right)
#         + ∫ σₖ₋₁ φ(left) = 0,
#
# with the m moments of u(bottom) equal to those of the slab before and the s moments of u equal
# from both sides of a space face. The multipliers are Legendre series in ξ and in τ.
#
# - `values` prints the entries of `REFERENCE` of `test/ansatz/cell_ansatz.jl`: five slabs of
#   u₀ = 2 sin 2πx + 1, v₀ = 3 cos 2πx with β = 9 on 7 cells with 16 Gauss nodes, at r = 0.15, and
#   at 0.1 for P4z. Each entry holds, for cell 3, the means of u and of P₂(ξ) u (of P₁(ξ) u where
#   m = 2) on the top face, the second time multiplier and the first two space multipliers.
# - `ratios` scans r = h/Δx = 0.0125, 0.025, …, 0.5 for β = 0. A cell grows at r if the spectral
#   radius of the map of a slab exceeds 1 + 1e-5 at one of the phases 0.25°, 0.5°, …, 180° between
#   two cells. The script fails where the largest r below the first growth differs from the
#   expected `ratio` recorded in `CELLS` (which mirrors the largest growth-free scan ratios stated
#   in `docs/src/cells.md`, not the tighter table limits 0.35 for P3 and 0.175 for P4f).
# - `nodes` prints the relative L² error at t = 1 of the wave cos 2π(x − t) on 5 and 10 cells at
#   r = 0.15, for the tanh pair on degree 4 with 5 and with 20 Gauss nodes.

using LinearAlgebra
using Printf

# The degree, m, s, the profile σ of the pair with its derivative and its weight w, and the
# expected largest scan ratio without growth (matching the scan values in `docs/src/cells.md`).
const CELLS = (
    P3 = (p = 3, m = 2, s = 2, pair = nothing, ratio = 0.4375),
    P4 = (p = 4, m = 3, s = 3, pair = nothing, ratio = 0.2625),
    P5 = (p = 5, m = 3, s = 3, pair = nothing, ratio = 0.175),
    P5s = (p = 5, m = 4, s = 3, pair = nothing, ratio = 0.175),
    P4z = (p = 4, m = 3, s = 3, pair = (z -> z^5, z -> 5z^4, 1.0), ratio = 0.1125),
    P4f = (p = 4, m = 3, s = 3, pair = (tanh, z -> sech(z)^2, 2.0), ratio = 0.2))

# The Gauss rule on (−1, 1) from the eigenvalues of the Jacobi matrix.
function gauss(n)
    E = eigen(SymTridiagonal(zeros(n), [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]))
    return E.values, 2 .* E.vectors[1, :] .^ 2
end

# P₀ … Pₙ at x and their derivatives.
function legendre(n, x)
    P, D = ones(n + 1), zeros(n + 1)
    n > 0 && ((P[2], D[2]) = (x, 1.0))
    for k in 2:n
        P[k + 1] = ((2k - 1) * x * P[k] - (k - 1) * P[k - 1]) / k
        D[k + 1] = D[k - 1] + (2k - 1) * P[k]
    end
    return P, D
end

# The values, the τ-derivatives and the ξ-derivatives of the functions of a cell before the SVD,
# with a row per point.
function raw_functions(cell, r, points)
    rows = map(points) do (τ, ξ)
        (P, dP), (Q, dQ) = legendre(cell.p, τ), legendre(cell.p, ξ)
        f = [(P[i + 1] * Q[j + 1], dP[i + 1] * Q[j + 1], P[i + 1] * dQ[j + 1])
             for i in 0:(cell.p) for j in 0:(cell.p - i)]
        if cell.pair !== nothing
            σ, dσ, w = cell.pair
            for q in (r, -r)
                z = w * (ξ - q * τ)
                push!(f, (σ(z), -w * q * dσ(z), w * dσ(z)))
            end
        end
        f
    end
    return ntuple(d -> [row[i][d] for row in rows, i in eachindex(rows[1])], 3)
end

# The tables of a cell of the width Δ and the height h with `n` Gauss nodes per direction: U, Ut and
# Ux at the nodes with their weights W, the moments of the functions on the four faces, and the
# values `U_top` at the nodes of the top face.
function tables(cell, Δ, h, n)
    x, w = gauss(n)
    r = h / Δ
    U, Uτ, Uξ = raw_functions(cell, r, [(τ, ξ) for τ in x for ξ in x])
    root = sqrt.([a * b for a in w for b in w])
    F = svd([root .* U; root .* Uτ; root .* Uξ])
    minimum(F.S) > 1e-10 * maximum(F.S) || error("the functions of the cell are dependent")
    V = F.V ./ F.S'
    values_at(points) = raw_functions(cell, r, points)[1] * V
    moments(k, points) = [w[i] * legendre(k - 1, x[i])[1][j] / 2 for j in 1:k, i in 1:n] *
                         values_at(points)
    return (; x, w, U = U * V, Ut = Uτ * V .* (2 / h), Ux = Uξ * V .* (2 / Δ),
        W = root .^ 2 .* (h * Δ / 4), U_top = values_at([(1.0, ξ) for ξ in x]),
        top = Δ .* moments(cell.m, [(1.0, ξ) for ξ in x]),
        bottom = Δ .* moments(cell.m, [(-1.0, ξ) for ξ in x]),
        right = h .* moments(cell.s, [(τ, 1.0) for τ in x]),
        left = h .* moments(cell.s, [(τ, -1.0) for τ in x]))
end

stiffness(t) = t.Ut' * (t.W .* t.Ut) .- t.Ux' * (t.W .* t.Ux)

# One slab of N cells by Newton's method, from the moments q of u and the momentum P on the bottom
# faces: the coefficients, and the multipliers p on the top and σ on the right faces.
function solve_slab(t, N, β, q, P)
    n, m, s = size(t.U, 2), size(t.top, 1), size(t.right, 1)
    c(k) = (k - 1) * n .+ (1:n)
    p(k) = n * N + (k - 1) * m .+ (1:m)
    σ(k) = (n + m) * N + (mod1(k, N) - 1) * s .+ (1:s)
    K, y = stiffness(t), zeros((n + m + s) * N)
    for iteration in 1:30
        F, J = zero(y), zeros(length(y), length(y))
        for k in 1:N
            u = t.U * y[c(k)]
            F[c(k)] .= K * y[c(k)] .- t.U' * (t.W .* β .* sin.(u)) .- t.top' * y[p(k)] .+
                       t.bottom' * P[:, k] .- t.right' * y[σ(k)] .+ t.left' * y[σ(k - 1)]
            J[c(k), c(k)] .= K .- t.U' * (t.W .* β .* cos.(u) .* t.U)
            J[c(k), p(k)] .-= t.top'
            # on one cell σ(k) and σ(k − 1) are the same unknowns
            J[c(k), σ(k)] .-= t.right'
            J[c(k), σ(k - 1)] .+= t.left'
            F[p(k)] .= t.bottom * y[c(k)] .- q[:, k]
            J[p(k), c(k)] .= t.bottom
            F[σ(k)] .+= t.right * y[c(k)]
            F[σ(k - 1)] .-= t.left * y[c(k)]
            J[σ(k), c(k)] .+= t.right
            J[σ(k - 1), c(k)] .-= t.left
        end
        δ = J \ F
        y .-= δ
        if norm(δ) < 1e-12 * norm(y)
            return [y[c(k)] for k in 1:N], stack(y[p(k)] for k in 1:N),
            stack(y[σ(k)] for k in 1:N)
        end
    end
    error("Newton's method does not converge")
end

# `steps` slabs from the data u₀ and v₀: the moments of u on the top faces, the multipliers of the
# last slab, and the relative L² error against `exact` at the end.
function run_cells(cell, N, h, n, steps, β, u₀, v₀; exact = u₀)
    Δ = 1 / N
    t = tables(cell, Δ, h, n)
    at = [(k - 1 + (1 + ξ) / 2) * Δ for ξ in t.x, k in 1:N]
    L = [t.w[i] * legendre(cell.m - 1, t.x[i])[1][j] / 2 for j in 1:(cell.m), i in 1:n]
    q, P = Δ .* (L * u₀.(at)), (2 .* (1:(cell.m)) .- 1) .* (L * v₀.(at))
    local σ, u
    for _ in 1:steps
        c, P, σ = solve_slab(t, N, β, q, P)
        q = stack(t.top * z for z in c)
        u = stack(t.U_top * z for z in c)
    end
    e = sqrt(sum(t.w .* (u .- exact.(at)) .^ 2) / sum(t.w .* exact.(at) .^ 2))
    return q ./ Δ, P, σ, e
end

function print_values()
    println("values: the entries of REFERENCE of test/ansatz/cell_ansatz.jl")
    for (name, cell) in pairs(CELLS)
        N = 7
        h = (name === :P4z ? 0.1 : 0.15) / N
        means, P, σ, _ = run_cells(cell, N, h, 16, 5, 9.0,
            x -> 2sin(2π * x) + 1, x -> 3cos(2π * x))
        println("    ", name, " = ",
            (means[1, 3], means[min(cell.m, 3), 3], P[2, 3], σ[1, 3], σ[2, 3]))
    end
end

# The spectral radius of the map (q, p⁻) → (q, p) of a slab for β = 0, on cells that differ from
# their left neighbour by the phase θ.
function spectral_radius(t, θ)
    n, m, s, z = size(t.U, 2), size(t.top, 1), size(t.right, 1), cis(θ)
    c, p, σ = 1:n, n .+ (1:m), (n + m) .+ (1:s)
    J, E = zeros(ComplexF64, n + m + s, n + m + s), zeros(ComplexF64, n + m + s, 2m)
    J[c, c] .= stiffness(t)
    J[c, p] .= .-t.top'
    J[c, σ] .= .-t.right' .+ t.left' ./ z
    J[p, c] .= t.bottom
    J[σ, c] .= t.right .- z .* t.left
    E[p, 1:m] .= I(m)
    E[c, m .+ (1:m)] .= .-t.bottom'
    Y = J \ E
    return maximum(abs, eigvals([t.top * Y[c, :]; Y[p, :]]))
end

function scan_ratios()
    println("ratios: the largest r = c h/Δx below the first growth, for V = 0")
    rs, phases = 0.0125:0.0125:0.5, deg2rad.(0.25:0.25:180)
    agree = true
    for (name, cell) in pairs(CELLS)
        first_growth = findfirst(rs) do r
            t = tables(cell, 1.0, r, 16)
            any(θ -> spectral_radius(t, θ) > 1 + 1e-5, phases)
        end
        largest = first_growth === nothing ? last(rs) :
                  first_growth == 1 ? 0.0 : rs[first_growth - 1]
        same = largest ≈ cell.ratio
        agree &= same
        @printf("    %-4s %.4f, expected %.4f%s\n", name, largest, cell.ratio,
            same ? "" : "   DIFFERS")
    end
    return agree
end

function print_node_errors()
    println("nodes: the error of the wave at t = 1 for the tanh pair on degree 4")
    for n in (5, 20), N in (5, 10)

        steps = ceil(Int, N / 0.15 - 1e-6)
        e = last(run_cells(CELLS.P4f, N, 1 / steps, n, steps, 0.0,
            x -> cos(2π * x), x -> 2π * sin(2π * x)))
        @printf("    n = %2d, %2d cells: %.1e\n", n, N, e)
    end
end

function main(parts)
    unknown = setdiff(parts, ("values", "ratios", "nodes"))
    isempty(unknown) ||
        error("no part $(join(unknown, ", ")); take values, ratios or nodes")
    wanted(part) = isempty(parts) || part in parts
    wanted("values") && print_values()
    wanted("nodes") && print_node_errors()
    agree = !wanted("ratios") || scan_ratios()
    return agree ? 0 : 1
end

exit(main(ARGS))
