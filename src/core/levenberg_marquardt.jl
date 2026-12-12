"""
    LevenbergMarquardt(; variable_projection = false) <: GeometricSolvers.NonlinearMethod

The Levenberg–Marquardt nonlinear solver of a fixed-boundary network slab, solved by the
`LevenbergMarquardt` globalization of GeometricSolvers' Newton method. The integrator's solver is
a `GeometricSolvers.NonlinearSolver` of the method [`lm_method`](@ref) at the element type of the
problem, which its `initsolver` builds.

The step is damped by a shift on the singular values of the Jacobian,

```math
\\delta(\\mu) = -V \\operatorname{diag}\\bigl(\\sigma_i / (\\sigma_i^2 + \\mu)\\bigr) U^\\top r,
```

from the uncut singular value decomposition of the Jacobian, with the identity as the damping
matrix. `μ` starts at `1e-6`, is divided by 3 after an accepted step down to `1e-15` (to
`4 eps(Float32)` in `Float32`, GeometricSolvers' floor), and multiplied by 4 after a rejected
one. A trial point whose residual is not finite is rejected, and a guess whose residual is not
finite ends the step with GeometricSolvers' status `NONFINITE`, which ends the run. The solve stops
on GeometricSolvers' residual test with the integrator's `f_abstol` and `f_reltol`, at
`max_iterations` (300 by default), or at the first step whose `μ` passes `1e12`; every other test
of GeometricSolvers is off. The step's verdict is the rule of `step_converged`. Its iteration count
is the number of steps, and its residual is `‖F‖` of the whole system, so the slab's record path is
the one every family uses.

With `variable_projection = true` the bubble's output weights are eliminated by GeometricSolvers'
`BlockEliminated`: an inner Newton solve brings their own residuals below the larger of the
round-off floor and half the square of the outer residual, by the minimum-norm step of a
decomposition truncated at `1e-12`, and the outer solve is
Levenberg–Marquardt on the Schur complement `J_oo − J_oa J_aa⁺ J_ao`. The
residuals the cache records stay those of the whole system, so that a joint row and a projected row
of the benchmark matrix compare one quantity.

A fixed-boundary slab's residual has a floor above the machine epsilon of its type under either
variant, and the projected solve reaches a lower one than the joint solve; a row's convergence is
recorded and not asserted, which is why both are offered.

```julia
integrate(problem, SpaceTimeGalerkin(FixedBoundaryNetwork(xspan = (0.0, 1.0)), FixedBoundary());
    solver = LevenbergMarquardt(variable_projection = true))
```
"""
struct LevenbergMarquardt <: GeometricSolvers.NonlinearMethod
    variable_projection::Bool
end

function LevenbergMarquardt(; variable_projection = false)
    return LevenbergMarquardt(Bool(variable_projection))
end

"""The damping `μ` a solve starts from."""
const LM_MU_START = 1e-6

"""The smallest damping an accepted step divides down to."""
const LM_MU_MIN = 1e-15

"""
The damping past which a step stalls and the solve gives up: every singular value is damped away
there.
"""
const LM_MU_MAX = 1e12

"""
The iteration cap of a fixed-boundary solve, by Levenberg–Marquardt or by `Newton()`, when the
integrator's options name none.
"""
const LM_MAX_ITERATIONS = 300

"""The relative singular value below which a decomposition's rank stops."""
const LM_TRUNCATION = 1e-12

"""
    jacobian_of(f!, x, n)

The Jacobian, at `x`, of the `n`-residual `f!(b, x)`. The residual buffer is the routine's own, so
that a caller's residual is not overwritten by the differentiation.
"""
function jacobian_of(f!, x::AbstractVector{T}, n::Integer) where {T}
    return jacobian(
        z -> (b = Vector{eltype(z)}(undef, n); f!(b, z); b), x)
end

"""
    lm_functions(f!, n, N = n)

The residual `F!(r, x, p)` and the Jacobian `J!(Jm, x, p)` of the `n`-residual `f!(b, x)`, in the
form that GeometricSolvers calls them, with `N ≥ n` rows. The first `n` rows are those of `f!` and
of [`jacobian_of`](@ref), and the rows `n + 1:N` are zero. `p` is unused, and `J!` is
[`jacobian_of`](@ref), so that GeometricSolvers never differentiates the residual.
"""
function lm_functions(f!, n::Integer, N::Integer = n)
    function F!(r, x, _)
        f!(view(r, 1:n), x)
        fill!(view(r, (n + 1):N), zero(eltype(r)))
        return r
    end
    function J!(Jm, x, _)
        copyto!(view(Jm, 1:n, :), jacobian_of(f!, x, n))
        fill!(view(Jm, (n + 1):N, :), zero(eltype(Jm)))
        return Jm
    end
    return F!, J!
end

"""
    lm_method(T; μ₀, μ_min)

The GeometricSolvers method of both Levenberg–Marquardt solves of the family, in the element type
`T` of the iterate: Newton's method, damped by Levenberg–Marquardt on the uncut singular value
decomposition of the Jacobian. `μ` starts at `μ₀`, is divided by 3 after an accepted step down to
`μ_min`, and multiplied by 4 after a rejected one; a step whose `μ` passes [`LM_MU_MAX`](@ref)
stalls. GeometricSolvers requires `0 < μ_min ≤ μ₀ ≤ 1e12`.
"""
function lm_method(::Type{T}; μ₀ = LM_MU_START, μ_min = LM_MU_MIN) where {T}
    globalization = GeometricSolvers.LevenbergMarquardt(T; μ₀, μ_min, μ_max = LM_MU_MAX,
        μ_decrease = 1 / 3, μ_increase = 4)
    return GeometricSolvers.Newton(;
        globalization, linsolve = GeometricSolvers.SVDFactorization(; rtol = zero(T)))
end

"""
    least_squares_setup(x, f!, n; iterations, μ₀, μ_min)

The GeometricSolvers problem, method and options of [`least_squares!`](@ref), as
`(; problem, method, options)`: a least-squares problem of the `n` residuals of `f!`, solved by
[`lm_method`](@ref) with every stopping tolerance zero, so that the solve runs to `iterations`
steps or to the first step that stalls. `iterations` is clamped to `0:typemax(Int32)`, as in
[`lm_setup`](@ref).

GeometricSolvers' least-squares problem requires at least as many residuals as unknowns. A fit
with fewer residuals than unknowns is given `max(n, length(x))` rows, the rows past `n` zero in the
residual and in the Jacobian; zero rows leave `JᵀJ` and `Jᵀr`, and so every step, unchanged.
"""
function least_squares_setup(x::AbstractVector{T}, f!, n::Integer;
        iterations::Integer = 400, μ₀ = LM_MU_START, μ_min = 1e-12) where {T}
    N = max(n, length(x))
    F!, J! = lm_functions(f!, n, N)
    options = GeometricSolvers.Options(T; f_abstol = zero(T), f_reltol = zero(T),
        x_abstol = zero(T), x_reltol = zero(T), g_tol = zero(T),
        max_iterations = clamp(iterations, 0, typemax(Int32)), max_stalls = 1,
        rate_test = false)
    return (; problem = GeometricSolvers.LeastSquaresProblem(F!, J!, N),
        method = lm_method(T; μ₀, μ_min), options)
end

"""
    least_squares!(x, f!, n; iterations, μ₀, μ_min)

Bring `x` to a least-squares minimum of `‖f(x)‖` — `f!` writes the `n` residuals of `x` — by
Levenberg–Marquardt, and return `x`. The solve is the one that
[`least_squares_setup`](@ref) builds; a fit with fewer residuals than unknowns is padded there with
zero rows.

One routine serves both fits of the family, the datum's and the level's, so that one damping
schedule and one acceptance rule hold for both; the slab's solve is the solver that the
`initsolver` of [`LevenbergMarquardt`](@ref) builds.
"""
function least_squares!(x::AbstractVector, f!, n::Integer;
        iterations::Integer = 400, μ₀ = LM_MU_START, μ_min = 1e-12)
    (; problem, method, options) = least_squares_setup(x, f!, n; iterations, μ₀, μ_min)
    x̂, _ = GeometricSolvers.solve(problem, x, method; options)
    return copyto!(x, x̂)
end

"""
    lm_setup(x, f!, n; max_iterations, μ₀, f_abstol, f_reltol, projected)

The GeometricSolvers problem, method and options of [`lm_solve!`](@ref), as
`(; problem, method, options)`.

The problem is the square system of the `n` residuals of `f!`. With a non-empty `projected` it is
that system with the block of `projected` eliminated on its own equations, by Newton's method on
a decomposition cut at [`LM_TRUNCATION`](@ref), with GeometricSolvers' default inner stop: the
larger of its round-off floor and `‖F_o‖² / 2` of the outer residual at the last iterate, or 50
steps. The method is [`lm_method`](@ref). The options stop a solve
on GeometricSolvers' residual test with `f_abstol` and `f_reltol`, at `max_iterations` steps, or
at the first step that stalls; every other test is off. A negative `max_iterations` caps at no
step, and one past `typemax(Int32)`, GeometricSolvers' count, at `typemax(Int32)`. Where
`f_abstol` or `f_reltol` is NaN or negative, both go to GeometricSolvers as zero, so that only the
cap or a stalled step ends the solve.
"""
function lm_setup(x::AbstractVector{T}, f!, n::Integer;
        max_iterations::Integer = LM_MAX_ITERATIONS, μ₀ = LM_MU_START,
        f_abstol = zero(T), f_reltol = sqrt(eps(T)),
        projected::Union{Nothing, Vector{Int}} = nothing) where {T}
    joint = GeometricSolvers.NonlinearProblem(lm_functions(f!, n)...)
    return (; problem = lm_problem(joint, projected, T), method = lm_method(T; μ₀),
        options = lm_options(T; max_iterations, f_abstol, f_reltol))
end

"""
    lm_problem(joint, projected, T)

The problem of a Levenberg–Marquardt solve at element type `T`: the square system `joint` where
`projected` is `nothing` or empty, and otherwise `joint` with the block of `projected` eliminated
on its own equations by a `GeometricSolvers.BlockEliminated`, by Newton's method on a
decomposition cut at [`LM_TRUNCATION`](@ref), with GeometricSolvers' default inner stop.
"""
function lm_problem(joint, projected::Union{Nothing, Vector{Int}}, ::Type{T}) where {T}
    (projected === nothing || isempty(projected)) && return joint
    inner_method = GeometricSolvers.Newton(;
        linsolve = GeometricSolvers.SVDFactorization(; rtol = T(LM_TRUNCATION)))
    return GeometricSolvers.BlockEliminated(joint, projected; inner_eqs = projected,
        inner_method)
end

"""
    lm_options(T; max_iterations, f_abstol, f_reltol, options...)

The `GeometricSolvers.Options` of a Levenberg–Marquardt solve at element type `T`: GeometricSolvers'
residual test with `f_abstol` and `f_reltol`, the cap `max_iterations`, and a stop at the first
step that stalls (`max_stalls = 1`); the step tests `x_abstol`, `x_reltol` and `g_tol` and the rate
test are off. The other `options` reach GeometricSolvers as GeometricIntegratorsBase passes the
options of an integrator on, so that an option that GeometricIntegratorsBase 0.8 removed is
refused with the `ArgumentError` that names its replacement.

A negative `max_iterations` caps at no step, and one past `typemax(Int32)`, GeometricSolvers'
count, at `typemax(Int32)`. Where `f_abstol` or `f_reltol` is NaN or negative, both go to
GeometricSolvers as zero, so that only the cap or a stalled step ends the solve.
"""
function lm_options(::Type{T}; max_iterations::Integer = LM_MAX_ITERATIONS,
        f_abstol = zero(T), f_reltol = sqrt(eps(T)), options...) where {T}
    # GeometricSolvers counts steps in an `Int32` and refuses a negative cap; a cap below zero
    # takes no step, and a cap past `typemax(Int32)` is one that no solve reaches
    cap = clamp(max_iterations, 0, typemax(Int32))
    # GeometricSolvers refuses a NaN or negative tolerance; with one, neither tolerance stops the
    # solve, `lm_solve!`'s verdict reads the caller's values, and the record of an integrator's
    # step reads these zeros
    usable = f_abstol ≥ 0 && f_reltol ≥ 0
    abstol, reltol = usable ? (f_abstol, f_reltol) : (zero(T), zero(T))
    fixed = (; x_abstol = zero(T), x_reltol = zero(T), g_tol = zero(T), max_stalls = 1,
        rate_test = false)
    return solver_options(T;
        merge(fixed, values(options),
            (; f_abstol = abstol, f_reltol = reltol, max_iterations = cap))...)
end

"""
    lm_solve!(x, f!, n; max_iterations, μ₀, f_abstol, f_reltol, projected)

Solve `f(x) = 0` for the `n`-residual `f!` by Levenberg–Marquardt, from `x` and in place, and return
`(; iterations, residual, initial_residual, converged)`. The solve is the one that
[`lm_setup`](@ref) builds.

`iterations` is the number of steps. `residual` and `initial_residual` are `‖F‖` of the whole
system, also for the projected variant, and `converged` is [`step_converged`](@ref) on them with the
caller's `f_abstol` and `f_reltol`. A guess
whose residual is not finite returns at once, after one evaluation of `f!`, with no step. The
system is square: `n` other than `length(x)` raises a `DimensionMismatch`.
"""
function lm_solve!(x::AbstractVector{T}, f!, n::Integer;
        max_iterations::Integer = LM_MAX_ITERATIONS, μ₀ = LM_MU_START,
        f_abstol = zero(T), f_reltol = sqrt(eps(T)),
        projected::Union{Nothing, Vector{Int}} = nothing) where {T}
    n == length(x) || throw(DimensionMismatch(
        "lm_solve! solves a square system, got $n residuals in $(length(x)) unknowns"))
    r = zeros(T, n)
    f!(r, x)
    r₀ = norm(r)
    all(isfinite, r) ||
        return (; iterations = 0, residual = r₀, initial_residual = r₀, converged = false)
    (; problem, method, options) = lm_setup(x, f!, n;
        max_iterations, μ₀, f_abstol, f_reltol, projected)
    x̂, status = GeometricSolvers.solve(problem, x, method; options)
    copyto!(x, x̂)
    f!(r, x)
    residual = norm(r)
    return (; iterations = Int(status.iterations), residual, initial_residual = r₀,
        converged = step_converged(residual, r₀, (; f_abstol, f_reltol)))
end

"""
    variable_projection_indices(method)

The positions, in the solver's vector, of the unknowns that the projected variant eliminates. A
method that keeps no block of its own answers `nothing`.
"""
variable_projection_indices(::GeometricMethod) = nothing

"""
    initsolver(solvermethod::LevenbergMarquardt, method::GeometricMethod, caches, p; options...)

Build the Levenberg–Marquardt solver of one integrator: the `GeometricSolvers.NonlinearSolver` of
[`lm_method`](@ref) at the element type `T` of the solver's vector, on the joint system of the
integrator's residual and its Jacobian, or, with `variable_projection = true`, on that system with
the block of [`variable_projection_indices`](@ref) eliminated, as [`lm_problem`](@ref) builds it.
Its options are those of [`lm_options`](@ref), from the options the integrator was handed, which
`GeometricIntegrator` merges over `default_options`. `p` is the prototype of the parameters
`(sol, params, int)` of a step, which the residual and its Jacobian pass on to `residual!`.

A method that names no block for the projected variant refuses it rather than silently solving
the whole system, and a problem for which the method has no cache raises the `ArgumentError` of
the ecosystem.
"""
function initsolver(solvermethod::LevenbergMarquardt, method::GeometricMethod,
        caches::CacheDict, p; options...)
    x = nlsolution(caches)
    ismissing(x) && throw(ArgumentError(string(
        nameof(typeof(method)), " does not support problems of type ",
        nameof(typeof(equation(caches.problem))), ".")))
    T = eltype(x)
    projected = projected_block(solvermethod, method)
    n = length(x)
    F!(r, z, q) = residual!(r, z, q)
    J!(Jm, z, q) = copyto!(Jm, jacobian_of((b, y) -> residual!(b, y, q), z, n))
    joint = GeometricSolvers.NonlinearProblem(F!, J!)
    problem = lm_problem(joint, solvermethod.variable_projection ? projected : nothing, T)
    return GeometricSolvers.init(problem, x, lm_method(T), p;
        options = lm_options(T; options...))
end

"""
    projected_block(solvermethod::LevenbergMarquardt, method)

The block of the method's unknowns that the projected variant eliminates, as
[`variable_projection_indices`](@ref) names it, or `nothing`. A solver with
`variable_projection = true` on a method that names no block is refused with an `ArgumentError`.
"""
function projected_block(solvermethod::LevenbergMarquardt, method::GeometricMethod)
    projected = variable_projection_indices(method)
    if solvermethod.variable_projection && projected === nothing
        throw(ArgumentError("variable_projection = true needs a method whose ansatz names the " *
                            "block it eliminates; $(nameof(typeof(method))) names none"))
    end
    return projected
end
