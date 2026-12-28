# The problems and the methods of the tests of `CellAnsatz` and `FaceMultipliers`: wave equations
# λ (u_tt − c² u_xx + β sin u) = f on a periodic interval, the six cells of the manual's page, and a
# closed form that lies in the space of the cells.

using Base.CoreLogging: NullLogger, with_logger
using GeometricBase: ntime
using MultisymplecticIntegrators
using MultisymplecticIntegrators: gauss_legendre, space_quadrature_nodes,
                                  space_quadrature_weights

const CELL_DENSITY = LagrangianDensity(
    (u, v, w, λ, c, β) -> λ * (v^2 / 2 - c^2 * w^2 / 2 - β * (1 - cos(u))),
    (u, v, w, λ, c, β) -> -λ * β * sin(u), (u, v, w, λ, c, β) -> λ * v,
    (u, v, w, λ, c, β) -> -λ * c^2 * w, (:λ, :c, :β), (λ = 1.0, c = 1.0, β = 0.0))
const LINEAR_CELL_DENSITY = LagrangianDensity(
    (u, v, w, λ, c) -> λ * (v^2 / 2 - c^2 * w^2 / 2), (u, v, w, λ, c) -> zero(u),
    (u, v, w, λ, c) -> λ * v, (u, v, w, λ, c) -> -λ * c^2 * w, (:λ, :c),
    (λ = 1.0, c = 1.0), true)

# The initial data of `D` equal components and a forcing, both in the element type `T`.
struct CellData{T, U, V, W}
    u::U
    v::V
    w::W
    D::Int
end

CellData{T}(u::U, v::V, w::W, D) where {T, U, V, W} = CellData{T, U, V, W}(u, v, w, D)

function (d::CellData{T})(x, p) where {T}
    table(f) = repeat(T[f(y) for y in x], 1, d.D)::Matrix{T}
    return (u = table(d.u), v = table(d.v), w = table(d.w))
end

struct CellForcing{T, F}
    f::F
end

CellForcing{T}(f::F) where {T, F} = CellForcing{T, F}(f)

(g::CellForcing{T})(t, x, p) where {T} = convert(T, g.f(t, x, p))::T

"""
    cell_problem(T, u, v, w; h, density, params, λ, c, β, xspan, tspan, points, forcing, D)

The problem in the element type `T` with the initial data `u(x)`, `v(x)` and `w(x)`, the time step
`h` and `points` intervals of the output grid. Its boundary function throws, so that a method that
reads the side data fails.
"""
function cell_problem(T, u, v, w; h, density = CELL_DENSITY, λ = 1, c = 1, β = 0,
        params = (λ = T(λ), c = T(c), β = T(β)), xspan = (0, 1), tspan = (0, 1),
        points = 20, forcing = nothing, D = 1)
    return LagrangianPDEProblem(density; D, params,
        forcing = forcing === nothing ? nothing : CellForcing{T}(forcing),
        ics_function = CellData{T}(u, v, w, D),
        bcs_function = (t, p) -> error("the side data are read"),
        timespan = T.(tspan), timestep = T(h), xspan = T.(xspan),
        xstep = (T(xspan[2]) - T(xspan[1])) / points)
end

"""The wave `u = 2 sin 2πx`, `v = cos 2πx` at `t = 0` on (0, 1), until `tend`."""
function sine_problem(T = Float64; h, tend, keywords...)
    return cell_problem(T, x -> 2sin(2π * x), x -> cos(2π * x), x -> 4π * cos(2π * x);
        h, tspan = (0, tend), keywords...)
end

const TANH_PAIR = CharacteristicPair(tanh, 2)

# The cells by name, as (degree, m, s, features).
const CELLS = (P3 = (3, 2, 2, nothing), P4 = (4, 3, 3, nothing), P5 = (5, 3, 3, nothing),
    P5s = (5, 4, 3, nothing), P4z = (4, 3, 3, CharacteristicPair(z -> z^5, 1)),
    P4f = (4, 3, 3, TANH_PAIR))

"""The step ratio `c h/Δx` of the runs of the cell `name`, below the limit of each cell."""
cell_ratio(name) = name === :P4z ? 0.1 : 0.15

"""
    cell_method((degree, m, s, features), T, ncells; xspan, n, linear_solver)

The method of `ncells` cells with `FaceMultipliers(m, s)` in the element type `T`.
"""
function cell_method((degree, m, s, features), T, ncells; xspan = (0, 1), n = nothing,
        linear_solver = false)
    a = CellAnsatz(; degree, ncells, xspan = T.(xspan), features, n)
    return SpaceTimeGalerkin(a, FaceMultipliers(m, s); linear_solver)
end

"""The run of `method`, or an error where a step does not converge by the rule of the package."""
function converged_run(problem, method)
    run = with_logger(() -> integrate(problem, method), NullLogger())
    length(run.traces) == ntime(problem) || error("the run ends early")
    all(run.stats.converged) || error("a step does not converge")
    return run
end

largest_difference(a, b) = maximum(abs, a .- b)
relative_difference(a, b) = largest_difference(a, b) / maximum(abs, b)

# The field `A(τ) B(x) + C(τ)` with the polynomials `A` and `C`, of the coefficients `a` and `c`, and
# `B` a periodic spline of degree 2 on `N` cells: `slopes` are the values of `B′` at the faces, and
# `B′` is linear between them.
struct SplineField
    a::Vector{Float64}
    c::Vector{Float64}
    left::Float64
    width::Float64
    slopes::Vector{Float64}
end

function SplineField(a, c, (left, right), N)
    # the sum of the slopes over a period vanishes, so that `B` is periodic; on one cell `B = 0`
    slope(k) = N == 1 ? 0.0 : cos(2π * k / N) + (N > 2 ? sin(4π * k / N) / 2 : 0.0)
    return SplineField(collect(a), collect(c), left, (right - left) / N,
        [slope(k) / (right - left) for k in 0:N])
end

# `B` and its first two derivatives at `x`.
function space_part(f::SplineField, x)
    s = (Float64(x) - f.left) / f.width
    k = clamp(floor(Int, s), 0, length(f.slopes) - 2)
    y, g = (s - k) * f.width, f.slopes
    bend = (g[k + 2] - g[k + 1]) / f.width
    value = sum(i -> (g[i] + g[i + 1]) / 2 * f.width, 1:k; init = 0.0)
    return value + g[k + 1] * y + bend * y^2 / 2, g[k + 1] + bend * y, bend
end

# The derivative of order `d` of the polynomial with the coefficients `p`.
function polynomial(p, τ, d)
    sum(
        prod((i - d + 1):i; init = 1) * p[i + 1] * τ^(i - d)
        for i in d:(length(p) - 1); init = 0.0)
end

# The derivative of order `i` in `τ` and `j` in `x`.
function field_value(f::SplineField, τ, x, i, j)
    constant = j == 0 ? polynomial(f.c, τ, i) : 0.0
    return polynomial(f.a, τ, i) * space_part(f, x)[j + 1] + constant
end

# The first `n` Legendre coefficients on (-1, 1) of `f`, a function on (0, 1).
function legendre_coefficients(n, f)
    P = (z -> 1.0, z -> z, z -> (3z^2 - 1) / 2, z -> (5z^3 - 3z) / 2)
    x, w = gauss_legendre(12, Float64)
    return [(2j - 1) * sum(w .* P[j].(2 .* x .- 1) .* f.(x)) for j in 1:n]
end

"""
    closed_form_errors(cell, T, ncells; λ, c, β, xspan, start, ratio, steps, n)

The errors of a run of the cells on a field that lies in their space, driven by its forcing, with
`V = β (1 − cos u)`: of `u`, `v`, `w` in the last trace and on the output grid, and of the two
multipliers against `λ u_t` and `−λ c² u_x`, each relative to the size of the closed form. The run
starts at the time `start`.
"""
function closed_form_errors(cell, T, ncells; λ = 1.5, c = 0.5, β = 3.0, xspan = (0.0, 2.0),
        start = 0.0, ratio = 0.15, steps = 6, n = nothing)
    degree, m, s, _ = cell
    L = xspan[2] - xspan[1]
    Δ = L / ncells
    h = ratio * Δ / c
    clock = steps * h
    # the flux and the momentum of the field must lie in the spaces of the multipliers
    a = m ≥ 3 && s ≥ 3 ? (1.0, 0.7, -0.4) : (1.0,)
    f = SplineField(a, (0.3, -0.5, 0.8, 0.6, -0.5, 0.4)[1:(degree + 1)], xspan, ncells)
    τ(t) = (Float64(t) - start) / clock
    force(t, x, p) = λ * (field_value(f, τ(t), x, 2, 0) / clock^2 -
                      c^2 * field_value(f, τ(t), x, 0, 2) +
                      β * sin(field_value(f, τ(t), x, 0, 0)))
    problem = cell_problem(T, x -> field_value(f, 0, x, 0, 0),
        x -> field_value(f, 0, x, 1, 0) / clock, x -> field_value(f, 0, x, 0, 1);
        λ, c, β, xspan, tspan = (start, start + clock), h, points = 4ncells, forcing = force)
    method = cell_method(cell, T, ncells; xspan, n)
    (; solution, traces) = converged_run(problem, method)
    trace = traces[end]
    u(x) = [field_value(f, 1, y, 0, 0) for y in x]
    v(x) = [field_value(f, 1, y, 1, 0) / clock for y in x]
    w(x) = [field_value(f, 1, y, 0, 1) for y in x]
    nodes, grid = space_quadrature_nodes(ansatz(method)), xgrid(problem)
    slope = max(maximum(abs, w(nodes)), maximum(abs, u(nodes)) / L)
    momentum = stack(legendre_coefficients(m,
                         y -> λ * only(v(xspan[1] + (k - 1 + y) * Δ))) for k in 1:ncells)
    # `B` is smooth at the faces, and the last slab ends at the time of the last trace
    flux = stack(legendre_coefficients(s,
                     q -> -λ * c^2 *
                          field_value(f, 1 - (1 - q) / steps,
                              xspan[1] + k * Δ, 0, 1)) for k in 1:ncells)
    return (u = relative_difference(trace.u, u(nodes)),
        v = relative_difference(trace.v, v(nodes)),
        w = largest_difference(trace.w, w(nodes)) / slope,
        grid_u = relative_difference(solution.u[end], u(grid)),
        grid_v = relative_difference(solution.v[end], v(grid)),
        grid_w = largest_difference(solution.w[end], w(grid)) / slope,
        momentum = relative_difference(trace.time_multipliers, momentum),
        flux = largest_difference(trace.space_multipliers, flux) / (λ * c^2 * slope))
end

"""
    tangent_runs(name, T, ncells; ϵ, steps, λ, c, β)

The problem and the method of the cell `name`, the traces of a converged run, and two tangents along
it: halved differences of the converged runs that start `±ϵ` along two directions, each with three
waves on the interval and an offset, so that both tangents vary inside every cell.
"""
function tangent_runs(name, T, ncells; ϵ = 1e-4, steps = 4, λ = 1.5, c = 0.5, β = 3)
    h = T(cell_ratio(name)) / ncells / T(c)
    u(x, a) = T(0.5) + sum(k -> cospi(2k * x + a * k), 1:3)
    v(x, a) = 2 * T(π) * T(c) * sum(k -> k * cospi(2k * x + a * k^2), 1:3)
    w(x, a) = -2 * T(π) * sum(k -> k * sinpi(2k * x + a * k), 1:3)
    one_, two = T.((0.3, 0.7)), T.((1.1, 0.2))
    method = cell_method(CELLS[name], T, ncells)
    function problem(a, b)
        return cell_problem(
            T, x -> T(0.7) + 2sinpi(2x) + a * u(x, one_[1]) + b * u(x, two[1]),
            x -> cospi(2x) + a * v(x, one_[2]) + b * v(x, two[2]),
            x -> 4 * T(π) * cospi(2x) + a * w(x, one_[1]) + b * w(x, two[1]);
            h, tspan = (0, steps * h), λ, c, β)
    end
    run(a, b) = converged_run(problem(T(a), T(b)), method).traces
    difference(right, left) = [map((x, y) -> (x .- y) ./ 2, r, l)
                               for (r, l) in zip(right, left)]
    return problem(zero(T), zero(T)), method, run(0, 0), difference(run(ϵ, 0), run(-ϵ, 0)),
    difference(run(0, ϵ), run(0, -ϵ))
end

"""
    time_form(δ1, δ2)

The mean of `δ₁u δ₂p - δ₂u δ₁p` over the top face of each cell, by the Gauss rule, from the values
of `u` at the nodes and the Legendre coefficients of the multiplier.
"""
function time_form(δ1, δ2)
    m, N = size(δ1.time_multipliers)
    x, w = gauss_legendre(length(δ1.u) ÷ N, eltype(δ1.u))
    P = (z -> one(z), identity, z -> (3z^2 - 1) / 2, z -> (5z^3 - 3z) / 2)
    p(δ) = [sum(P[j](2y - 1) * δ.time_multipliers[j, k] for j in 1:m) for y in x, k in 1:N]
    u(δ) = reshape(δ.u, :, N)
    return vec(sum(w .* (u(δ1) .* p(δ2) .- u(δ2) .* p(δ1)); dims = 1))
end
