# The errors in time of `LeafMethod` beside those of methods with fixed or translated splines, at
# equal numbers of stored numbers and at larger ones, and the step in the chart for two atoms beside
# the method through a collision:
#
#   julia --startup-file=no --project=. scripts/leaf_baselines.jl [--out <dir>] <part> ...
#
# The parts are `transport`, `speed`, `burgers`, `kdv` and `chart`. They are independent, and each
# writes one table with its conditions, `leaf_<part>.md`, into `docs/src/assets/` or `<dir>`. No
# table ranks a method. The baselines are
#
# - the slab method with periodic cubic B-splines in space and degree 1 in time;
# - the same with splines that move by one shift per time level (`CoMovingSplineAnsatz`);
# - a semi-Lagrangian method, which is a helper of this script: periodic cubic spline interpolation
#   at the feet of the characteristics;
# - `GaussLegendreMRK(1, 2)` for Korteweg–de Vries.
#
# Every method has the order 2 in time or is exact in time, and the baselines have cubic splines or
# the order 4 in space.

using GeometricSolvers: DogLeg, Newton, QRFactorization
using ForwardDiff
using LinearAlgebra
using MultisymplecticIntegrators
using Printf
using Random: Xoshiro
using SimpleSplines: Periodic
using StaticArrays
using Symbolics

for helper in ("leaf_families", "leaf_references", "leaf_runs_setup", "two_atom_chart")
    include(joinpath(@__DIR__, "..", "test", "helpers", helper * ".jl"))
end

const POINTS = 1024                             # the points of every norm and every best fit
const LADDER = (1, 2, 4, 8)                     # the sizes over the size of the leaf method
const CHECKPOINTS = 4                           # the times of the best fits, T/4 to T
const SHIFTS = 16                               # the shifts of a best fit within one cell
const STARTS = 24                               # the random starts of a best fit for Burgers

# ---- counting ----------------------------------------------------------------

# A function that counts its calls. One call is one evaluation at a point, also with dual numbers.
struct Counted{F} <: Function
    f::F
    calls::Base.RefValue{Int}
end
Counted(f) = Counted(f, Ref(0))
(c::Counted)(args...) = (c.calls[] += 1; c.f(args...))

# ---- periodic cubic splines --------------------------------------------------

# Σ_j c_j B(n(x − s)/L − j) on the period L, with the cubic B-spline B on the integers.
struct Spline
    c::Vector{Float64}
    s::Float64
    L::Float64
end

bspline(z) = (a = abs(z); a < 1 ? 2 / 3 - a^2 + a^3 / 2 : a < 2 ? (2 - a)^3 / 6 : zero(a))
function (f::Spline)(x)
    n = length(f.c)
    z = n * (x - f.s) / f.L
    k = floor(Int, ForwardDiff.value(z))
    return sum(f.c[mod1(k + j + 1, n)] * bspline(z - k - j) for j in -1:2)
end

grid(n, L) = (0:(n - 1)) .* (L / n)
basis(n, x, s, L) = reduce(hcat, [Spline(I(n)[:, j], s, L).(x) for j in 1:n])
# The spline through the values `v` at the points `s + jL/n`, and the closest one to `u` in L².
interpolant(v, L, s = 0.0) = Spline(basis(length(v), grid(length(v), L), 0.0, L) \ v, s, L)
function closest(n, u, L, s = 0.0)
    x = grid(POINTS, L)
    return Spline(basis(n, x, s, L) \ u.(x), s, L)
end

# ∫ f(u, uₓ, x) dx over the period, by the Gauss rule with five points in each cell.
const GAUSS = TwoAtomChart.gauss(5)
function integral(f, u::Spline)
    n = length(u.c)
    return u.L / n * sum(Iterators.product(0:(n - 1), zip(GAUSS...))) do (j, (c, w))
        x = u.s + (j + c) * u.L / n
        w * f(u(x), ForwardDiff.derivative(u, x), x)
    end
end

# ---- the laws ----------------------------------------------------------------

# A law with the density `h` of its Hamiltonian, its exact solution `u(t, x)`, the period, the final
# time, the numbers of steps, the initial data `data(x)` of every run, and the leaf family: its
# ansatz, its start, the number of its stored numbers, the nodes, and the starts of a best fit beside
# the state of the run.
Base.@kwdef struct Law{H, U, A, D, S}
    name::String
    h::H
    u::U
    L::Float64 = 1.0
    T::Float64
    steps::Tuple{Int, Int}
    ansatz::A
    θ₀::Vector{Float64}
    numbers::Int
    nodes::Int = 128
    data::D
    starts::S = θ -> ()
end

function transport_law()
    a, θ₀ = pulse_atoms()
    return Law(; name = "transport", h = transport, u = LeafReferences.shifted, T = 1.0,
        steps = (400, 100), ansatz = a, θ₀, numbers = 9, data = LeafReferences.pulse)
end
function speed_law()
    a, θ₀ = pulse_atoms()
    return Law(; name = "variable speed", h = variable_speed, u = LeafReferences.varied,
        T = 0.4, steps = (160, 40), ansatz = a, θ₀, numbers = 9, data = LeafReferences.pulse)
end

# 1 + cos(2πψ)/2 along ψ(y) = y + Σ_k b_k sin 2πky + Σ_k a_k cos 2πky, y = x − s, with
# θ = (s, b₁, …, b_K, a₁, …, a_{K−1}) and N = 2K
struct WarpedWave{N} <: LeafAnsatz end
function MultisymplecticIntegrators.primitive(::WarpedWave{N}, θ, x) where {N}
    p, y = oftype(x, π), x - θ[1]
    ψ = y + sum(ntuple(k -> θ[1 + k] * sin(2p * k * y), Val(N ÷ 2))) +
        sum(ntuple(k -> θ[1 + N ÷ 2 + k] * cos(2p * k * y), Val(N ÷ 2 - 1)))
    return ψ + sin(2p * ψ) / 4p
end
function burgers_law(N)
    a, start = WarpedWave{N}(), [0.25; zeros(N - 1)]
    θ₀ = fit_parameters(a, exact_law(burgers, LeafReferences.steepened, 1, 1, 1), start)
    # the fit has local minima from N = 6 on: random starts around the state of the run
    function around(θ)
        rng = Xoshiro(1)
        return (start, (θ .+ 0.1 .* randn(rng, N) for _ in 1:STARTS)...)
    end
    return Law(; name = "Burgers, `N = $N`", h = burgers, u = LeafReferences.steepened,
        T = 0.9 * LeafReferences.wave_shock(), steps = (72, 18), ansatz = a, θ₀, numbers = N,
        data = LeafReferences.wave, starts = around)
end

function kdv_law(κ₁ = 0.8, κ₂ = 0.5)
    L = 64.0
    a, θ₀ = Atoms(tanh, (24κ₁, 24κ₂), L), [12, 1 / κ₁, 32, 1 / κ₂]
    u = LeafReferences.two_solitons(κ₁, κ₂, 12.0, 32.0)
    # the solution is on the line: the period is a window around the middle of the free solitons
    v(t, x) = (c = 22 + 2(κ₁^2 + κ₂^2) * t; u(t, x + L * round((c - x) / L)))
    # the fit has local minima, one for each order of the atoms
    function turned(θ)
        c = (θ[1] + θ[3]) / 2
        return Tuple([c + d / 2, 1 / κ₁, c - d / 2, 1 / κ₂] for d in (-6, -3, 3, 6))
    end
    return Law(;
        name = "Korteweg–de Vries", h = kdv, u = v, L, T = 26.0, steps = (520, 130),
        ansatz = a, θ₀, numbers = 6, nodes = 384, data = x -> density(a, θ₀, x), starts = turned)
end

# ---- the runs ----------------------------------------------------------------

# Every run returns the states at the times 0, h, …, T as functions of x, the momentum J = ∫u²/2, the
# energy H and the mass at these times, the iterations and evaluations of all steps, the seconds and
# whether every step converged. `run(law, n; until)` makes `n` steps to the time `until`.
function measured(run, law, n)
    run(law, 2; until = 2law.T / n)             # the compilation is not timed
    return run(law, n; until = law.T)
end
# whether the result `r` of `integrate` holds `n` steps that all converged
finished(r, n) = all(r.stats.converged) && length(r.traces) == n

function spline_outcome(
        law, states::Vector{Spline}, iterations, evaluations, seconds, converged)
    return (; states, mass = [integral((u, w, x) -> u, s) for s in states],
        J = [integral((u, w, x) -> u^2 / 2, s) for s in states],
        H = [integral((u, w, x) -> law.h(u, w, x, nothing), s) for s in states],
        iterations, evaluations, seconds, converged)
end

function leaf_run(law, n; until)
    h = Counted(law.h)
    p = exact_law(h, law.u, law.L, until, until / n; data = law.data)
    m = LeafMethod(law.ansatz, law.θ₀; law.nodes)
    h.calls[] = 0
    seconds = @elapsed r = integrate(p, m)
    evaluations = h.calls[]
    P = MultisymplecticIntegrators.LeafSystem(p, m)
    θ = [[law.θ₀]; [collect(t.θ) for t in r.traces]]
    return (; states = [x -> density(law.ansatz, q, x) for q in θ], θ,
        mass = fill(MultisymplecticIntegrators.mass(p), length(θ)),
        J = [MultisymplecticIntegrators.leaf_momentum(P, law.θ₀);
             [t.momentum for t in r.traces]],
        H = [MultisymplecticIntegrators.leaf_energy(P, law.θ₀);
             [t.energy for t in r.traces]],
        iterations = sum(r.stats.iterations), evaluations, seconds,
        converged = finished(r, n))
end

# The doubled field (u, ψ) of u_t + (c(u, x) u)ₓ = 0 in the form ψ (v + a w + b), with a = ∂(cu)/∂u
# and b = u ∂c/∂x. The data ψ = 0 keep ψ = 0, and the first component is the solution.
struct Doubled{A, B} <: Function
    a::A
    b::B
end
(d::Doubled)(u, v, w, p = nothing) = u[2] * (v[1] + d.a(u[1], p) * w[1] + d.b(u[1], p))
function MultisymplecticIntegrators.derivatives(d::Doubled, u, v, w, p = nothing)
    a, b, o = d.a(u[1], p), d.b(u[1], p), zero(u[2])
    a′ = ForwardDiff.derivative(y -> d.a(y, p), u[1])
    b′ = ForwardDiff.derivative(y -> d.b(y, p), u[1])
    return (u = (u[2] * (a′ * w[1] + b′), v[1] + a * w[1] + b),
        v = (u[2], o), w = (a * u[2], o))
end
function MultisymplecticIntegrators.derivatives(c::Counted, args...)
    c.calls[] += 1
    return MultisymplecticIntegrators.derivatives(c.f, args...)
end

speed(x) = LeafReferences.speed(x)
speed_slope(x) = ForwardDiff.derivative(speed, x)
doubled(::typeof(transport)) = (Doubled((u, p) -> one(u), (u, p) -> zero(u)), (;))
doubled(::typeof(burgers)) = (Doubled((u, p) -> u, (u, p) -> zero(u)), (;))
# the key `x` of the parameters makes the slab method hand the density the point
function doubled(::typeof(variable_speed))
    return Doubled((u, p) -> speed(p.x) * one(u), (u, p) -> speed_slope(p.x) * u),
    (; x = 0.0)
end

function fixed_splines(n, L)
    TensorBSplineAnsatz(;
        degree = (1, 3), ncells = (1, n), xspan = (0.0, L), x_boundary = Periodic())
end
function moving_splines(n, L)
    CoMovingSplineAnsatz(; degree = (1, 3), ncells = (1, n), xspan = (0.0, L))
end
# The shift of the splines at the end of a step, and the state from which a run starts: the
# interpolant at the knots, and for the co-moving splines the projection by their own rule.
shift(::TensorBSplineAnsatz, trace, L) = 0.0
function shift(ansatz::CoMovingSplineAnsatz, trace, L)
    return mod(first(trace.x) - first(space_quadrature_nodes(ansatz)), L)
end
start(::TensorBSplineAnsatz, law, n) = interpolant(law.data.(grid(n, law.L)), law.L)
function start(ansatz::CoMovingSplineAnsatz, law, n)
    x = space_quadrature_nodes(ansatz)
    w = sqrt.(repeat(collect(last(TwoAtomChart.gauss(length(x) ÷ n))), n))
    return Spline((w .* basis(n, x, 0.0, law.L)) \ (w .* law.data.(x)), 0.0, law.L)
end

function slab_run(ansatz)
    return function (law, n; until)
        d, params = doubled(law.h)
        d = Counted(d)
        side = (; u = [0.0, 0.0], v = [0.0, 0.0], w = [0.0, 0.0])
        rest(x) = zeros(length(x), 2)
        p = LagrangianPDEProblem(d; D = 2,
            ics_function = (x, p) -> (u = [law.data.(x) zero(x)], v = rest(x), w = rest(x)),
            bcs_function = (t, p) -> (left = side, right = side), timespan = (0.0, until),
            timestep = until / n, xspan = (0.0, law.L), xstep = law.L / POINTS, params)
        d.calls[] = 0
        seconds = @elapsed r = integrate(p, SpaceTimeGalerkin(ansatz))
        evaluations = d.calls[]
        cells = MultisymplecticIntegrators.ncells(ansatz)[2]
        states = [start(ansatz, law, cells)]
        x = grid(POINTS, law.L)
        for (k, trace) in enumerate(r.traces)
            s = shift(ansatz, trace, law.L)
            push!(states,
                Spline(basis(cells, x, s, law.L) \ r.solution.u[k][1:POINTS], s, law.L))
        end
        return spline_outcome(
            law, states, sum(r.stats.iterations), evaluations, seconds, finished(r, n))
    end
end

# The quantity that a characteristic carries, u over `carried`, and the speed of the characteristic.
carried(::typeof(variable_speed), x) = 1 / speed(x)
carried(h, x) = one(x)
velocity(::typeof(transport), u, x) = one(x)
velocity(::typeof(variable_speed), u, x) = speed(x)
velocity(::typeof(burgers), u, x) = u

# One step of the semi-Lagrangian method: at each grid point the foot X of the characteristic that
# arrives there, by a fixed-point iteration for X = x − h c(u(X), (x + X)/2), and the interpolated
# value at X. The largest change of the last iteration decides convergence.
function semi_lagrangian_step(law, f::Counted{Spline}, x, h; tol = 1e-14, most = 200)
    X = x
    for k in 1:most
        Y = x - h * velocity(law.h, f(X) * carried(law.h, X), (x + X) / 2)
        abs(Y - X) ≤ tol * law.L && return f(Y) * carried(law.h, x), k, true
        X = Y
    end
    return f(X) * carried(law.h, x), most, false
end
function semi_lagrangian_run(cells)
    return function (law, n; until)
        x = grid(cells, law.L)
        w(v) = interpolant(v ./ carried.(law.h, x), law.L)
        v = law.data.(x)
        values, iterations, evaluations, converged = [v], 0, 0, true
        seconds = @elapsed for _ in 1:n
            f = Counted(w(v))
            steps = [semi_lagrangian_step(law, f, y, until / n) for y in x]
            v = first.(steps)
            push!(values, v)
            iterations += maximum(s -> s[2], steps)
            evaluations += f.calls[]
            converged &= all(last, steps)
        end
        states = [interpolant(v, law.L) for v in values]
        return spline_outcome(law, states, iterations, evaluations, seconds, converged)
    end
end

# Korteweg–de Vries as K z_t + L z_x = ∇S with z = (φ, u − ū, uₓ, w) and φₓ = u − ū. A periodic φ
# needs a zero mean of u − ū in the rule of the scheme, so ū is Simpson's mean over the cells: with
# the exact mean the equations of a step have no solution. A constant of φ that is linear in time is
# free, with a constant of w. The term HOLD φ²/2 in S keeps the mean of φ at zero: without it the
# free part grows by a factor of about ten in a unit of time, until u is lost to round-off. The
# factorization is QR, because LU is not stable for this matrix.
const HOLD = 1e-10
function box_problem(law, cells, n; until)
    x = grid(cells, law.L)
    ū = (sum(law.data, x) + 2sum(y -> law.data(y + law.L / 2cells), x)) / 3cells
    φ, u, v, w = Symbolics.variable.((:φ, :u, :v, :w))
    S = MultisymplecticHamiltonian(
        HOLD * φ^2 / 2 + v^2 / 2 - u * w + (ū + u)^3 / 6, [φ, u, v, w])
    count = Ref(0)
    S = MultisymplecticHamiltonian(S.S, Counted(S.grad_oop, count),
        Counted(S.grad_iip!, count), S.n, S.names, S.params, S.linear)
    K = [0 0.5 0 0; -0.5 0 0 0; 0 0 0 0; 0 0 0 0]
    A = [0 0 0 1.0; 0 0 -1 0; 0 1 0 0; -1 0 0 0]
    slope(y) = ForwardDiff.derivative(law.data, y)
    potential(y) = MultisymplecticIntegrators.primitive(law.ansatz, law.θ₀, y) - ū * y
    φ̄ = (sum(potential, x) + 2sum(y -> potential(y + law.L / 2cells), x)) / 3cells
    function start(y)
        q = law.data(y)
        flux = q^2 / 2 + ForwardDiff.derivative(slope, y)
        return [potential(y)-φ̄ q-ū slope(y) flux/2]
    end
    p = MultisymplecticPDEProblem(
        K, A, S; ics_function = (y, p) -> reduce(vcat, start.(y)),
        timespan = (0.0, until), timestep = until / n, xspan = (0.0, law.L),
        xstep = law.L / cells)
    return p, ū, count
end
function box_run(cells)
    return function (law, n; until)
        p, ū, count = box_problem(law, cells, n; until)
        solver = Newton(; linsolve = QRFactorization(), globalization = DogLeg())
        count[] = 0
        seconds = @elapsed r = integrate(p, GaussLegendreMRK(1, 2); solver)
        # the values of u on the grid, at the start those of the state from which the scheme starts
        # and not the data
        kept₀ = kept_start(law, cells)
        values = [[on_grid(kept₀)];
                  [r.solution.z[k][(cells + 1):(2cells)] .+ ū for k in 1:length(r.traces)]]
        states = [interpolant(v, law.L) for v in values]
        outcome = spline_outcome(
            law, states, sum(r.stats.iterations), count[], seconds, finished(r, n))
        # mass and J by the rule of the scheme, on the two values of u that it keeps in each cell;
        # `free` is the largest mean of φ, which has to stay small
        Q = MultisymplecticIntegrators.image_basis(p.K)[2, :]
        now(trace) = ū .+ vec(sum(Q .* reshape(trace.a, 2, :); dims = 1))
        kept = [[kept₀]; now.(r.traces)]
        return (; outcome..., mass = sum.(kept) .* (law.L / 2cells),
            J = sum.(abs2, kept) .* (law.L / 4cells),
            free = maximum(k -> abs(sum(r.solution.z[k][1:cells])) / cells,
                0:length(r.traces)))
    end
end
# The start of the scheme: the parabola through the data at the ends and the middle of a cell, at
# the two Gauss points of the cell.
function kept_start(law, cells)
    h = law.L / cells
    return [law.data(x) * (1 - c) * (1 - 2c) + 4law.data(x + h / 2) * c * (1 - c) +
            law.data(x + h) * c * (2c - 1)
            for c in first(TwoAtomChart.gauss(2)), x in grid(cells, law.L)][:]
end
# The values on the grid of a state that the scheme keeps, by its own rule: the cubic through the two
# Gauss points on each side of a grid point, at the distances (1 ∓ 1/√3)/2 of a cell.
function on_grid(kept)
    right = reshape(kept, 2, :)
    left = circshift(right, (0, 1))
    near, far = (3 + 2√3) / 12, (3 - 2√3) / 12
    return near .* (left[2, :] .+ right[1, :]) .+ far .* (left[1, :] .+ right[2, :])
end

# ---- the methods and their sizes ---------------------------------------------

# A method: its name in the table, the numbers that it carries from one step to the next, without
# those that are zero for all times, the unknowns of the solve of a step, its run, and its best
# approximation of `u(t, ·)` with the state of the run at the step k as a candidate.
function leaf_method(law)
    function best(t, r, k)
        starts = (r.θ[k + 1], law.starts(r.θ[k + 1])...)
        return first(projection(law.ansatz, law.u, law.L, t, starts...))
    end
    return (; name = "leaf", law.numbers, unknowns = 2length(law.θ₀), run = leaf_run, best)
end
error_of(f, law, t) = norm₂(x -> f(x) - law.u(t, x), law.L)
function spline_best(law, cells, shifts = (0.0,))
    return function (t, r, k)
        own = r.states[k + 1].s
        return minimum(s -> error_of(closest(cells, x -> law.u(t, x), law.L, s), law, t),
            (own, shifts...))
    end
end
function slab_method(law, n)
    (; name = "slab, `n = $n`", numbers = n, unknowns = 2n,
        run = slab_run(fixed_splines(n, law.L)), best = spline_best(law, n))
end
function moving_method(law, n)
    (; name = "co-moving, `n = $n`", numbers = n + 1, unknowns = 2n + 1,
        run = slab_run(moving_splines(n, law.L)),
        best = spline_best(law, n, (0:(SHIFTS - 1)) .* (law.L / n / SHIFTS)))
end
function semi_lagrangian_method(law, n)
    (; name = "semi-Lagrangian, `n = $n`", numbers = n, unknowns = n,
        run = semi_lagrangian_run(n), best = spline_best(law, n))
end
function box_method(law, n)
    (; name = "multisymplectic, `n = $n`", numbers = 4n, unknowns = 12n,
        run = box_run(n), best = spline_best(law, n))
end

# The sizes of the baselines: the numbers of the leaf method times the factors of the ladder, where a
# cubic spline on a period needs four cells.
cells(numbers) = max(4, numbers)
function methods(law)
    law.h === kdv && return [leaf_method(law); [box_method(law, 2^k) for k in 2:7]]
    sizes = law.numbers .* LADDER
    slabs = [slab_method(law, cells(m)) for m in sizes]
    feet = [semi_lagrangian_method(law, cells(m)) for m in sizes]
    # the speed of a co-moving spline is one number, so the ansatz refuses a density that reads x
    law.h === variable_speed && return [leaf_method(law); slabs; feet]
    return [leaf_method(law); slabs; [moving_method(law, cells(m - 1)) for m in sizes];
            feet]
end

# ---- the rows ----------------------------------------------------------------

drift(v) = maximum(x -> abs(x / first(v) - 1), v)

# The errors relative to the norm of the solution, at the start and at the checkpoints, for a run with
# `n` steps, and its difference at T from the run with `2n` steps.
function row(law, method, n)
    r = measured(method.run, law, n)
    ks = unique(round.(Int, (1:CHECKPOINTS) .* (n / CHECKPOINTS)))
    head = (; method.name, method.numbers, method.unknowns, h = law.T / n,
        start = error_of(first(r.states), law, 0.0) / norm₂(x -> law.u(0.0, x), law.L),
        r.iterations, r.evaluations, r.seconds, r.converged)
    # a run that did not converge at every step has no errors to compare
    r.converged ||
        return (; head..., times = Float64[], bests = Float64[], errors = Float64[],
            factors = Float64[], time = NaN, mass = NaN, J = NaN, H = NaN)
    times = ks .* (law.T / n)
    scales = [norm₂(x -> law.u(t, x), law.L) for t in times]
    errors = [error_of(r.states[k + 1], law, t) for (k, t) in zip(ks, times)]
    bests = [method.best(t, r, k) for (k, t) in zip(ks, times)]
    fine = method.run(law, 2n; until = law.T)
    time = fine.converged ?
           norm₂(x -> last(r.states)(x) - last(fine.states)(x), law.L) / last(scales) : NaN
    return (; head..., times, bests = bests ./ scales, errors = errors ./ scales,
        factors = errors ./ bests, time, mass = drift(r.mass), J = drift(r.J), H = drift(r.H))
end

rows(law) = [row(law, m, n) for n in law.steps for m in methods(law)]

const HEADER = """
| method | stored numbers | unknowns of a solve | h | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | mass | J | H | iterations | evaluations | seconds | status |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|--:|--:|:--|
"""
digits(x) = isfinite(x) ? @sprintf("%.1e", x) : "–"
# a change or a difference at round-off is not a measurement
change(x) = x < 1e-12 ? "< 1e-12" : digits(x)
ratio(x) = x < 1000 ? @sprintf("%.2f", x) : digits(x)
function table_line(r)
    errors = if r.converged
        largest, k = findmax(r.factors)
        [digits(r.start), digits(last(r.bests)),
            digits(last(r.errors)), ratio(last(r.factors)),
            ratio(largest), @sprintf("%.3g", r.times[k]), largest ≤ 3 ? "yes" : "no",
            change(r.time), change(r.mass), change(r.J), change(r.H)]
    else
        fill("–", 11)
    end
    cells = [
        r.name, string(r.numbers), string(r.unknowns), @sprintf("%.3g", r.h), errors...,
        string(r.iterations), string(r.evaluations), @sprintf("%.2g", r.seconds),
        r.converged ? "converged" : "not converged"]
    return "| " * join(cells, " | ") * " |\n"
end

# ---- the chart ---------------------------------------------------------------

# The three steps for the atoms of Korteweg–de Vries through a collision, from one state before it:
# the step of the method, the midpoint rule in Darboux coordinates, and the midpoint rule in θ. The
# state and the reference at the end are those of the independent flow of the references.
function chart_runs(; from = 5.0, n = 160, h = 0.1)
    law = kdv_law()
    masses = law.ansatz.masses
    flow(θ, t) = LeafReferences.dormand_prince(q -> LeafReferences.atom_rate(q, masses), θ, t)
    θ₀ = SVector{4}(flow(law.θ₀, from))
    p = exact_law(kdv, law.u, law.L, n * h, h; data = x -> density(law.ansatz, θ₀, x))
    m = LeafMethod(law.ansatz, collect(θ₀); law.nodes)
    P = MultisymplecticIntegrators.LeafSystem(p, m)
    ϑ(q) = MultisymplecticIntegrators.leaf_theta(P, q)
    J(q) = MultisymplecticIntegrators.leaf_momentum(P, q)
    H(q) = MultisymplecticIntegrators.leaf_energy(P, q)
    function v(q)
        D = ForwardDiff.jacobian(ϑ, q)
        return -((D - D') \ MultisymplecticIntegrators.leaf_force(P, q))
    end
    rule = TwoAtomChart.gauss(16)
    midpoint(q) = 2TwoAtomChart.newton(c -> c - q - h / 2 * v(c), q + h / 2 * v(q)) - q
    chart(q) = TwoAtomChart.chart_step(ϑ, J, v, q, h; rule)
    function steps(step)
        step(θ₀)
        states = [θ₀]
        seconds = @elapsed for _ in 1:n
            push!(states, step(last(states)))
        end
        return states, seconds
    end
    integrate(p, m)
    seconds = @elapsed r = integrate(p, m; on_failure = :error)
    leaf = [[θ₀]; [SVector{4}(t.θ) for t in r.traces]]
    runs = [
        "leaf" => (leaf, seconds),
        "chart" => steps(chart),
        "midpoint in θ" => steps(midpoint)
    ]
    θ = flow(collect(θ₀), n * h)
    return map(runs) do (name, (states, seconds))
        energy = H.(states) ./ H(θ₀) .- 1
        (; name, lowest = minimum(energy), highest = maximum(energy), last = last(energy),
            J = drift(J.(states)), distance = norm(last(states) - θ, Inf), seconds)
    end
end
const CHART_HEADER = """
| step | H, lowest | H, highest | H, end | J | distance from the reduced flow, end | seconds |
|:--|--:|--:|--:|--:|--:|--:|
"""
signed_change(x) = abs(x) < 1e-12 ? "< 1e-12" : @sprintf("%+.1e", x)
function chart_line(r)
    numbers = join(signed_change.((r.lowest, r.highest, r.last)), " | ")
    return "| $(r.name) | $numbers | $(change(r.J)) | $(digits(r.distance)) | " *
           @sprintf("%.2g", r.seconds) * " |\n"
end

# ---- the text ----------------------------------------------------------------

const DATA = Dict(
    "transport" => """
    The equation is `u_t + uₓ = 0` on the unit period to `T = 1`. The data are the pulse of
    `LeafReferences` in `test/helpers/leaf_references.jl`. The leaf family has three Gaussian atoms.""",
    "speed" => """
    The equation is `u_t + (c u)ₓ = 0` with `c = 1 + 0.3 sin 2πx` on the unit period to `T = 0.4`. The
    data are the pulse of `LeafReferences` in `test/helpers/leaf_references.jl`. The leaf family has
    three Gaussian atoms. A co-moving spline has one speed for the whole period and refuses this
    law. `J` is no invariant of this law, so its column shows how much the solution changes it.""",
    "burgers" => """
    The equation is `u_t + u uₓ = 0` on the unit period to 0.9 of the time of the shock. The data are
    the wave of `LeafReferences` in `test/helpers/leaf_references.jl`. The leaf family is a cosine
    along a warped coordinate with `N` parameters and no fixed numbers. The smallest spline has four
    cells, so the smallest co-moving spline stores one number more than the family with `N = 4`.""",
    "kdv" => """
    The equation is `u_t + u uₓ + uₓₓₓ = 0` on the period 64 to `T = 26`. The data are two free solitons
    `12κ² sech²(κ(x − x₀))` with `κ = 0.8` at 12 and `κ = 0.5` at 32. They meet near `t = 13`. The leaf
    family has two `sech²` atoms. Its large factor in the collision is a limit of the family, which the
    section on the collision describes. After the collision the solution is close to a state of the
    family, but the run has the solitons at other places, so the factor is the error over a very small
    number. The multisymplectic method is `GaussLegendreMRK(1, 2)`; its smallest size, four cells,
    stores 16 numbers against the 6 of the leaf family. It solves for a potential `φ` of `u` less its
    mean, and a term `1e-10 φ²/2` in its Hamiltonian holds the mean of `φ` at zero. The `J` of
    this method jumps in the first step, whatever the step size, and back in the second, apart from
    a drift. With 4 cells its largest change is this jump. With 16 cells it is the drift, which is
    largest at the end. With 32 cells the two are of about the same size. The `H` has such a jump
    too, and with 4 and 16 cells a drift that is larger than the jump.""")

function conditions(part, stamp)
    return """
    $(DATA[part])

    An error is the `L²` error of `u` over the norm of the exact solution, on $POINTS points.

    - **stored numbers**: the numbers that a method carries from one step to the next. The fixed
      masses of the leaf family count, and the second field of a slab, which is zero, does not.
    - **h**: every method runs with the same two steps. All have the order 2 in time, except that the
      semi-Lagrangian method is exact in time where the characteristics are straight, which they are
      for a constant speed and for Burgers. The baselines have cubic splines in space, or the order 4.
    - **start**: the error of the state from which the run starts.
    - **best**: the smallest error that was found among the states that the method can hold. For a
      spline it is the `L²` projection, for a co-moving spline the smallest over $SHIFTS shifts and the
      shift of the run. For the leaf family it is the smallest over fits from the state of the run and
      from other starts: a fixed one and $STARTS random ones around the state of the run for Burgers,
      four fixed distances of the atoms for two solitons. A closer state is not excluded. The state of
      the multisymplectic method is read as the cubic spline through its values on the grid, at the
      start those of the state from which the method starts, by its own rule.
    - **factor**: the error of the run over the best error at the same time. The largest is over the
      times `T/4`, `T/2`, `3T/4` and `T`, or the steps next to them.
    - **time error**: the relative difference at `T` from the run with the step `h/2`.
    - **mass, J, H**: the largest relative change of `∫u dx`, of `½∫u² dx` and of the Hamiltonian from
      their values at the start of the run. The leaf family has a fixed mass. For the others the
      integrals of the spline are taken by the Gauss rule with five points in a cell, but the mass and
      `J` of the multisymplectic method by its own rule, on the values that it stores.
    - **iterations**: the sum over the steps. For the semi-Lagrangian method a step counts the largest
      number of fixed-point iterations for one foot.
    - **evaluations**: the calls of the density or of its gradient at a point, or of the interpolant.
      A call with dual numbers is one call. The checks that a method makes before its first step
      count too. For the leaf family of Burgers they are most of the calls, because the search for a
      shock reads the density at many points.
    - **seconds**: one run after a run of two steps, on one thread, with the checks that a method
      makes before its first step. They measure these implementations.
    - A run with a step that did not converge shows no errors.

    $stamp
    """
end

const CHART_CONDITIONS = """
Two `sech²` atoms of Korteweg–de Vries with `κ = 0.8` and `κ = 0.5` on the period 64, with 384 nodes,
from the state of the reduced flow at `t = 5` to `t = 21` with the step 0.1. The atoms meet near
`t = 13`.

- **leaf**: the step of `LeafMethod`, a symmetric projection, which is not symplectic.
- **chart**: the midpoint rule in Darboux coordinates of the two atoms, which is symplectic. It is
  `TwoAtomChart.chart_step` of `test/helpers/two_atom_chart.jl` with 16 nodes, exists for two atoms
  only, and differentiates its coordinates by nested dual numbers.
- **midpoint in θ**: the midpoint rule for the parameters.
- **H**: the relative change of the Hamiltonian from the start: its lowest and its highest value over
  the run, and its value at the end.
- **J**: the largest relative change of `½∫u² dx`.
- **distance from the reduced flow**: the largest difference of a parameter at the end from an
  independent integration of the reduced equation with the tolerance 1e-9.
- **seconds**: one run after a first step, or after a first run for the leaf method, on one thread.
"""

function table(part)
    part == "chart" && return CHART_HEADER, chart_line.(chart_runs())
    part == "burgers" && return "| family " * replace(HEADER, "\n|:" => "\n|:--|:"),
    ["| `N = $N` " * table_line(r) for N in (4, 6, 8) for r in rows(burgers_law(N))]
    laws = Dict("transport" => transport_law, "speed" => speed_law, "kdv" => kdv_law)
    return HEADER, table_line.(rows(laws[part]()))
end

const PARTS = ("transport", "speed", "burgers", "kdv", "chart")
function arguments(args)
    out = joinpath(dirname(@__DIR__), "docs", "src", "assets")
    if length(args) ≥ 2 && args[1] == "--out"
        out, args = args[2], args[3:end]
    end
    !isempty(args) && all(in(PARTS), args) ||
        throw(ArgumentError("the arguments are [--out <dir>] and some of $PARTS, got $args"))
    return out, args
end

function main(args)
    out, parts = arguments(args)
    mkpath(out)
    # the column of the seconds is for one thread
    BLAS.set_num_threads(1)
    # `<hash>-dirty` where a tracked file differs from the commit, empty in an export with no history
    describe = Cmd(`git describe --always --dirty --exclude='*'`; dir = dirname(@__DIR__))
    commit = readchomp(ignorestatus(describe))
    for part in parts
        header, lines = table(part)
        stamp = "Run on commit `$(isempty(commit) ? "unknown" : commit)` with Julia $VERSION on " *
                "$(Sys.CPU_NAME) with the load $(@sprintf("%.1f", first(Sys.loadavg())))."
        text = part == "chart" ? CHART_CONDITIONS * "\n$stamp\n" : conditions(part, stamp)
        write(joinpath(out, "leaf_$part.md"), header, lines..., "\n", text)
        println("wrote leaf_$part.md")
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main(ARGS)
