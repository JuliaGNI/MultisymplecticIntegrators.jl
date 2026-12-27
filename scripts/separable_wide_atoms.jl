# The errors in time of `VariationalFTTAnsatz` for the wide atoms in two and four dimensions, beside
# the best approximation with the same number of atoms and beside three linear methods, each at its
# two sizes just below and just above the number of stored numbers of the atoms:
#
#   julia --startup-file=no --project=. scripts/separable_wide_atoms.jl [--out <dir>]
#
# It writes one table, `separable_wide_atoms.md`, into `docs/src/assets/` or `<dir>`. The problem,
# the start, the step and the ansatz are those of the cases `sep-2d-vftt-w1` and `sep-4d-vftt-w1`
# of `scripts/nonvlasov_benchmark.jl`. The table names its conditions, and it ranks no method.
#
# The linear methods hold `u = Σ_j a_j(t) B_j(x)` with fixed functions `B_j`, products of functions
# of one coordinate, and take the Galerkin equations of the same Lagrangian:
#
# - Fourier: the real modes with the integer wave vectors `k·k ≤ kmax2`;
# - splines: periodic cubic B-splines on `n` uniform cells per axis;
# - fixed atoms: the factors of `VariationalFTTAnsatz` with their centres on the lattice of `n^d`
#   points and one width `π √(2/3) / n`, at which the narrow-width variance of the factor is that of
#   the cubic B-spline on the same lattice. The width is a rule and was not tuned.
#
# All integrals and norms are sums over the nodes of the reference. The linear methods step with
# the Störmer–Verlet rule, which has the order 2 of the ansatz's midpoint rule, at the ansatz's step.

using ForwardDiff
using GeometricSolvers
using LinearAlgebra
using MultisymplecticIntegrators
using Printf
using Random: Xoshiro

include(joinpath(@__DIR__, "spectral_oracles.jl"))

const TIMESTEP = 0.015
const T_END = 0.225
const NODES = Dict(2 => 48, 4 => 24)            # the nodes per axis of the reference
const SUBSTEPS = 4                              # the steps of the reference in one TIMESTEP
const NQ = 16                                   # the nodes per axis of the ansatz's integrals
const INERTIA = 1e-4                            # the inertia of the centres and the widths
const TRIALS = 6                                # the random starts of a fit

function wide_problem(::Type{T}, d; timestep = TIMESTEP, β = 0.5) where {T}
    return SeparableLagrangianPDEProblem(; xspan = ntuple(_ -> (0, 1), d),
        timespan = (zero(T), T(T_END)), timestep, c = 0.3, m = 0.5, β)
end

# The state and the velocity of the two atoms at the start: `(c, x₁ … x_d, w₁ … w_d)` for each.
function wide_start(d)
    q = [0.7; fill(0.30, d); fill(0.35, d); 0.5; fill(0.70, d); fill(0.36, d)]
    q̇ = [0.0; fill(0.20, d); zeros(d); 0.0; fill(-0.15, d); zeros(d)]
    return q, q̇
end

factor(x, x₀, w) = exp(-(sinpi(x - x₀) / w)^2)

# The field of the atoms `q` on the grid `x` of every axis, from its products of one coordinate.
function atoms_field(q, x, ::Val{d}) where {d}
    u = zeros(promote_type(eltype(q), eltype(x)), ntuple(_ -> length(x), d))
    for atom in Iterators.partition(q, 1 + 2d)
        axes = ntuple(d) do μ
            reshape(factor.(x, atom[1 + μ], atom[1 + d + μ]),
                ntuple(ν -> ν == μ ? length(x) : 1, d))
        end
        u .+= atom[1] .* broadcast(*, axes...)
    end
    return u
end

relative_error(u, v) = norm(u .- v) / norm(v)

# ---- the linear methods ------------------------------------------------------

# A space of products of one-dimensional functions: `Q[i, j]` is the function `j` at the node `i`,
# orthonormal in the mean over the nodes, `K` its stiffness matrix, and `used` marks the products
# that the space holds.
struct ProductSpace{T, d}
    Q::Matrix{T}
    K::Matrix{T}
    used::BitArray{d}
end

unknowns(space::ProductSpace) = count(space.used)

# From the values `B` and the derivatives `∂B` of any basis at the nodes.
function ProductSpace(B::Matrix{T}, ∂B::Matrix{T}, used::BitArray{d}) where {T, d}
    R = inv(cholesky(Symmetric(B'B ./ size(B, 1))).U)
    K = R' * (∂B'∂B ./ size(B, 1)) * R
    return ProductSpace{T, d}(B * R, Matrix(Symmetric(K)), used)
end

function fourier_space(::Type{T}, d, N, kmax2) where {T}
    kmax = isqrt(kmax2)
    # the cubic term against a test function holds the wave numbers up to `4kmax`
    4kmax < N ||
        throw(ArgumentError("the cubic term of $kmax modes needs more than $N nodes"))
    x = (0:(N - 1)) .// N
    k = [0; repeat(1:kmax; inner = 2)]
    B = T[j == 1 ? 1 : √2 * (iseven(j) ? cospi(2k[j] * x) : sinpi(2k[j] * x))
          for x in x, j in eachindex(k)]
    ∂B = T[2π * k[j] * √2 * (iseven(j) ? -sinpi(2k[j] * x) : cospi(2k[j] * x))
           for x in x, j in eachindex(k)]
    k² = k .^ 2
    used = BitArray(sum(κ²) ≤ kmax2 for κ² in Iterators.product(ntuple(_ -> k², d)...))
    return ProductSpace(B, ∂B, used)
end

# The cubic B-spline on the integers and its derivative.
bspline(z) = (a = abs(z); a < 1 ? 2 / 3 - a^2 + a^3 / 2 : a < 2 ? (2 - a)^3 / 6 : 0.0)
function ∂bspline(z)
    a = abs(z)
    return sign(z) * (a < 1 ? 1.5a^2 - 2a : a < 2 ? -(2 - a)^2 / 2 : 0.0)
end

function spline_space(::Type{T}, d, N, n) where {T}
    periodic(f, i, j) = sum(f(n * i / N - j + n * s) for s in -2:2)
    B = T[periodic(bspline, i, j) for i in 0:(N - 1), j in 0:(n - 1)]
    ∂B = T[n * periodic(∂bspline, i, j) for i in 0:(N - 1), j in 0:(n - 1)]
    return ProductSpace(B, ∂B, trues(ntuple(_ -> n, d)))
end

function fixed_atom_space(::Type{T}, d, N, n) where {T}
    w = π * √(2 / 3) / n
    B = T[factor(i / N, j / n, w) for i in 0:(N - 1), j in 0:(n - 1)]
    ∂B = T[-π * sinpi(2 * (i / N - j / n)) / w^2 * factor(i / N, j / n, w)
           for i in 0:(N - 1), j in 0:(n - 1)]
    return ProductSpace(B, ∂B, trues(ntuple(_ -> n, d)))
end

# `M` along every axis: each pass moves the first axis to the end.
function on_axes(M, U::Array{T, d}) where {T, d}
    for _ in 1:d
        V = permutedims(M * reshape(U, size(M, 2), :))
        U = reshape(V, (size(U)[2:end]..., size(M, 1)))
    end
    return U
end

nodal(space, a) = on_axes(space.Q, a)
project(space, U) = space.used .* on_axes(space.Q' ./ size(space.Q, 1), U)

# `Σ_μ K_μ a`, the negative Laplacian in the coefficients.
function stiffness(space, a::Array{T, d}) where {T, d}
    A = zero(a)
    n = size(space.K, 1)
    for μ in 1:d
        A = reshape(permutedims(reshape(A, n, :) .+ space.K * reshape(a, n, :)), size(A))
        μ < d && (a = reshape(permutedims(reshape(a, n, :)), size(a)))
    end
    return space.used .* A
end

# The Störmer–Verlet run of the Galerkin equations from the projections of `u₀` and `v₀`: the nodal
# fields and the physical energy at every step.
function galerkin_run(
        space::ProductSpace{T}, problem, u₀::Array{T}, v₀::Array{T}) where {T}
    h = problem.timestep
    c², m², β = problem.c^2, problem.m^2, problem.β
    N = round(Int, (problem.timespan[2] - problem.timespan[1]) / h)
    a, ȧ = project(space, u₀), project(space, v₀)
    U = nodal(space, a)
    force(a, U) = -(c² .* stiffness(space, a) .+ m² .* a .+ project(space, β .* U .^ 3))
    function energy(a, ȧ, U)
        quadratic = sum(abs2, ȧ) + c² * dot(a, stiffness(space, a)) + m² * sum(abs2, a)
        return quadratic / 2 + β * sum(x -> x^4, U) / 4 / length(U)
    end
    f = force(a, U)
    fields, energies = [U], [energy(a, ȧ, U)]
    for _ in 1:N
        ȧ = ȧ .+ h / 2 .* f
        a = a .+ h .* ȧ
        U = nodal(space, a)
        f = force(a, U)
        ȧ = ȧ .+ h / 2 .* f
        push!(fields, U)
        push!(energies, energy(a, ȧ, U))
    end
    return (; fields, energies, converged = all(isfinite, last(fields)))
end

# ---- the atoms ---------------------------------------------------------------

# The smallest relative error against `U` that the fits from `starts` find, on all nodes of `x`, its
# state, and the errors of all fits. A fit reads every second node of each axis. The error of a fit
# that is not finite is NaN, and it is then the result, so the table shows it.
function best_atoms(U::Array{Float64, d}, x, starts) where {d}
    coarse = x[1:2:end]
    target = U[ntuple(_ -> 1:2:length(x), d)...]
    scale = norm(target)
    function residual!(r, q, _)
        r .= vec(atoms_field(q, coarse, Val(d)) .- target) ./ scale
        return r
    end
    fit = GeometricSolvers.LeastSquaresProblem(residual!, length(target))
    method = GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.LevenbergMarquardt())
    options = GeometricSolvers.Options(Float64; f_abstol = 0.0, f_reltol = 0.0,
        x_reltol = 1e-8, max_iterations = 100)
    fits = [first(GeometricSolvers.solve(fit, copy(q), method; options)) for q in starts]
    errors = [relative_error(atoms_field(q, x, Val(d)), U) for q in fits]
    best = argmin(errors)
    return errors[best], fits[best], errors
end

# Two atoms with the amplitudes of the start, random centres, and random widths in 0.2 to 0.8.
function random_start(rng, d)
    q, _ = wide_start(d)
    for offset in (0, 1 + 2d), μ in 1:d

        q[offset + 1 + μ] = rand(rng)
        q[offset + 1 + d + μ] = 0.2 * 4^rand(rng)
    end
    return q
end

# The starts of the fits at one step: the data `q₀`, the state `q` of the run, the best fit of the
# step before, and random states.
function fit_starts(rng, d, q₀, q, previous)
    return [[q₀, q, previous]; [random_start(rng, d) for _ in 1:TRIALS]]
end

function atoms_run(problem, d, x; nq = NQ, inertia = INERTIA)
    q, q̇ = wide_start(d)
    run = integrate(problem, VariationalFTTAnsatz(q, q̇; nq, inertia))
    # the physical energy: without the share of the inertia at the start and at each midpoint
    velocity = [q̇ diff(run.q; dims = 2) ./ problem.timestep]
    shape = [j for j in eachindex(q) if j % (1 + 2d) != 1]
    inertial = [inertia * sum(abs2, v[shape]) / 2 for v in eachcol(velocity)]
    fields = [atoms_field(q, x, Val(d)) for q in eachcol(run.q)]
    return (; fields, energies = run.energy .- inertial, modified = run.energy,
        converged = run.converged, q = run.q)
end

# ---- the table ---------------------------------------------------------------

function wide_reference(d; N = NODES[d], substeps = SUBSTEPS)
    x = (0:(N - 1)) ./ N
    q, q̇ = wide_start(d)
    u₀ = atoms_field(q, x, Val(d))
    v₀ = ForwardDiff.derivative(s -> atoms_field(q .+ s .* q̇, x, Val(d)), 0.0)
    p = wide_problem(Float64, d)
    ref = yoshida4_periodic_nd(u₀, v₀, p.xspan, p.timespan, TIMESTEP / substeps;
        c = p.c, m = p.m, β = p.β, save_every = substeps)
    return (; x, ref.u, ref.v)
end

# The largest relative difference over the steps between the reference and one with 4/3 of its nodes
# per axis and half of its step, on the common nodes.
function reference_error(reference, d)
    N = length(reference.x)
    fine = wide_reference(d; N = 4N ÷ 3, substeps = 2SUBSTEPS)
    every(u, s) = u[ntuple(_ -> 1:s:size(u, 1), d)...]
    return maximum(splat((u, v) -> relative_error(every(u, 3), every(v, 4))),
        zip(reference.u, fine.u))
end

drift(energies) = maximum(abs, energies ./ first(energies) .- 1)

# One row: the errors of the best approximation and of the run at every step, their ratio from the
# first step on, and the difference at the last step from the run with a quarter of the step.
function row(method, numbers, solve, bests, run, fine, reference; modified = NaN)
    errors = relative_error.(run.fields, reference.u)
    factors = errors[2:end] ./ bests[2:end]
    return (; method, numbers, solve, bests, errors, factors,
        time = relative_error(last(fine.fields), last(run.fields)),
        energy = drift(run.energies), modified, converged = run.converged && fine.converged)
end

function linear_row(name, space, d, reference)
    bests = [relative_error(nodal(space, project(space, U)), U) for U in reference.u]
    run, fine = map((1, 4)) do s
        galerkin_run(space, wide_problem(Float64, d; timestep = TIMESTEP / s),
            reference.u[1], reference.v[1])
    end
    return row(name, unknowns(space), 0, bests, run, fine, reference)
end

function atoms_row(d, reference)
    run, fine = map((1, 4)) do s
        atoms_run(wide_problem(Float64, d; timestep = TIMESTEP / s), d, reference.x)
    end
    rng = Xoshiro(20261226)
    q₀, _ = wide_start(d)
    # the start is in the ansatz, so its best error is zero
    bests, previous = zeros(length(reference.u)), q₀
    for k in 2:length(bests)
        starts = fit_starts(rng, d, q₀, run.q[:, k], previous)
        bests[k], previous, _ = best_atoms(reference.u[k], reference.x, starts)
    end
    return row("two moving atoms", length(q₀), length(q₀), bests, run, fine, reference;
        modified = drift(run.modified))
end

# For each linear method the sizes on the two sides of the 2(1 + 2d) numbers of the atoms.
const SIZES = Dict(2 => (; fourier = (2, 4), lattice = (3, 4)),
    4 => (; fourier = (1, 2), lattice = (2, 3)))

function linear_rows(d, reference)
    N = length(reference.x)
    fourier = [linear_row("Fourier, `k·k ≤ $k`", fourier_space(Float64, d, N, k), d, reference)
               for k in SIZES[d].fourier]
    splines = [linear_row("cubic splines, `n = $n`", spline_space(Float64, d, N, n), d, reference)
               for n in SIZES[d].lattice]
    fixed = [linear_row("fixed atoms, `n = $n`", fixed_atom_space(Float64, d, N, n), d, reference)
             for n in SIZES[d].lattice]
    return [fourier; splines; fixed]
end

function table_rows(d, reference = wide_reference(d))
    return [atoms_row(d, reference); linear_rows(d, reference)]
end

const HEADER = """
| d | method | numbers for u | unknowns of a solve | start | best, T | run, T | factor, T | largest factor | at t | at most 3 | time error | energy | modified energy | status |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|:--|
"""

# The factor of a run that did not converge is not printed.
function table_line(d, r)
    largest, k = findmax(r.factors)
    factors = r.converged ?
              [@sprintf("%.3f", r.factors[end]), @sprintf("%.3f", largest),
        @sprintf("%.3f", k * TIMESTEP), largest ≤ 3 ? "yes" : "no"] : fill("–", 4)
    cells = [string(d), r.method, string(r.numbers), string(r.solve),
        @sprintf("%.4f", r.errors[1]), @sprintf("%.4f", r.bests[end]),
        @sprintf("%.4f", r.errors[end]), factors..., @sprintf("%.1e", r.time),
        @sprintf("%.1e", r.energy), isnan(r.modified) ? "–" : @sprintf("%.1e", r.modified),
        r.converged ? "converged" : "not converged"]
    return "| " * join(cells, " | ") * " |\n"
end

# The error at the last step of a run that the text quotes, so the run has to converge.
function quoted_error(run, reference)
    run.converged || error("the run that the text of the table quotes did not converge")
    return relative_error(last(run.fields), last(reference.u))
end

# The text below the table, from the errors of the reference and of the runs without the inertia
# for each `d`.
function conditions(reference_errors, without_inertia, stamp)
    e2, e4 = (@sprintf("%.1e", reference_errors[d]) for d in (2, 4))
    i2, i4 = (@sprintf("%.4f", without_inertia[d]) for d in (2, 4))
    p = wide_problem(Float64, 1)
    # one axis stands for each: the atoms have the same centre, width and velocity on every axis
    (a₁, s₁, w₁, a₂, s₂, w₂), (_, v₁, _, _, v₂, _) = wide_start(1)
    return """
    The equation is `u_tt = c² Δu − m² u − β u³` on the periodic box `[0, 1]^d` with `c = $(p.c)`,
    `m = $(p.m)` and `β = $(p.β)`, to `T = $T_END` with the step `h = $TIMESTEP`. The data are those of the cases
    `sep-2d-vftt-w1` and `sep-4d-vftt-w1` of `scripts/nonvlasov_benchmark.jl`: two atoms
    `a exp(−Σ_μ sin²(π (x_μ − s)) / w²)` of the ansatz. The first has the amplitude `a = $a₁`, and on each
    axis the width `w = $w₁` and the centre `s = $s₁`, which starts with the velocity $v₁; for the
    second they are $a₂, $w₂, $s₂ and $v₂. The amplitudes and the widths start at rest.

    The moving atoms start without an error, and the linear methods start from projections. An error
    is the relative `L²` error of `u` at one time against the reference, on its nodes. The reference has
    $(NODES[2])² and $(NODES[4])⁴ nodes and the step `h/$SUBSTEPS`; it differs from one with 4/3 of the nodes per axis
    and half of the step by at most $e2 (`d = 2`) and $e4 (`d = 4`).

    - **numbers for u**: the stored numbers of the field. Each method stores as many again for the
      velocity or the momentum. The sizes of the linear methods are the two next to the number of the
      atoms, and in no case equal to it.
    - **best**: for a linear method the `L²` projection of the reference. For the atoms the smallest
      error of $(3 + TRIALS) fits at each time: from the start, the run, the best fit of the step before, and
      $TRIALS random states. It is an upper bound of the best error, so the factor is a lower bound.
    - **factor**: the error of the run over the best error at the same time; the largest is over all
      steps after the start.
    - **time error**: the relative difference at `T` from the run with `h/4`.
    - **energy**: the largest relative change of the physical energy, and of the energy with the
      inertia for the atoms. The atoms have it at the midpoints of the steps.
    - The atoms use the implicit midpoint rule with `nq = $NQ` nodes per axis and the inertia `1e-4`;
      the linear methods use the Störmer–Verlet rule. Both have order 2. Without the inertia the
      error of the run of the atoms at `T` is $i2 (`d = 2`) and $i4 (`d = 4`).
    - The fixed atoms have their centres at multiples of `1/n`, close to the centres $s₁ and $s₂ of
      the data for `n = 3`, and the width `π √(2/3) / n`, which was not tuned.

    $stamp
    """
end

function output_directory(args)
    isempty(args) && return joinpath(dirname(@__DIR__), "docs", "src", "assets")
    length(args) == 2 && args[1] == "--out" && return args[2]
    throw(ArgumentError("the arguments are nothing or --out <dir>, got $args"))
end

function main(args)
    out = mkpath(output_directory(args))
    # `<hash>-dirty` where a tracked file differs from the commit, empty in an export with no history
    describe = Cmd(`git describe --always --dirty --exclude='*'`; dir = dirname(@__DIR__))
    commit = readchomp(ignorestatus(describe))
    lines = String[]
    errors, without_inertia = Dict{Int, Float64}(), Dict{Int, Float64}()
    for d in (2, 4)
        reference = wide_reference(d)
        errors[d] = reference_error(reference, d)
        run = atoms_run(wide_problem(Float64, d), d, reference.x; inertia = 0.0)
        without_inertia[d] = quoted_error(run, reference)
        append!(lines, [table_line(d, r) for r in table_rows(d, reference)])
    end
    stamp = "Run on commit `$(isempty(commit) ? "unknown" : commit)` with Julia $VERSION."
    path = joinpath(out, "separable_wide_atoms.md")
    write(path, HEADER, lines..., "\n", conditions(errors, without_inertia, stamp))
    return path
end

abspath(PROGRAM_FILE) == @__FILE__() && println("wrote ", main(ARGS))
