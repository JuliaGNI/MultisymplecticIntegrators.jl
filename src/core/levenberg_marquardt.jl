import ForwardDiff: JacobianConfig, jacobian!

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
    jacobian_of(f!, x, n)

The Jacobian, at `x`, of the `n`-residual `f!(b, x)`, returned as a `Matrix{eltype(x)}`. The
residual buffer is the routine's own, so that a caller's residual is not overwritten by the
differentiation.
"""
function jacobian_of(f!, x::AbstractVector{T}, n::Integer) where {T}
    y = Vector{T}(undef, n)
    out = Matrix{T}(undef, n, length(x))
    cfg = JacobianConfig(f!, y, x)
    jacobian!(out, f!, y, x, cfg)
    return out
end

"""
    lm_functions(f!, x, n, N = n)
    lm_functions(f!, n, N = n)

The residual `F!(r, z, p)` and the Jacobian `J!(Jm, z, p)` of the `n`-residual `f!(b, z)`, in the
form that GeometricSolvers calls them, with `N ≥ n` rows. The first `n` rows are those of `f!` and
its forward-mode Jacobian, and the rows `n + 1:N` are zero. `p` is unused, and `J!` differentiates
`f!` directly so that GeometricSolvers never differentiates the residual.

When a prototype iterate `x` is given, the residual buffer and `ForwardDiff.JacobianConfig` are
preallocated once and reused in place across `J!` calls.
"""
function lm_functions(f!::F, x::AbstractVector{T}, n::Integer, N::Integer = n) where {F, T}
    y_buf = Vector{T}(undef, n)
    cfg = JacobianConfig(f!, y_buf, x)
    function F!(r, z, _)
        f!(view(r, 1:n), z)
        fill!(view(r, (n + 1):N), zero(eltype(r)))
        return r
    end
    function J!(Jm, z, _)
        jacobian!(view(Jm, 1:n, :), f!, y_buf, z, cfg)
        fill!(view(Jm, (n + 1):N, :), zero(eltype(Jm)))
        return Jm
    end
    return F!, J!
end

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

The GeometricSolvers method of the least-squares fit of [`least_squares!`](@ref), in the element
type `T` of the iterate: Newton's method, damped by Levenberg–Marquardt on the uncut singular value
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
steps or to the first step that stalls. `iterations` is clamped to `0:typemax(Int32)`,
GeometricSolvers' count, which refuses a negative cap.

GeometricSolvers' least-squares problem requires at least as many residuals as unknowns. A fit
with fewer residuals than unknowns is given `max(n, length(x))` rows, the rows past `n` zero in the
residual and in the Jacobian; zero rows leave `JᵀJ` and `Jᵀr`, and so every step, unchanged.
"""
function least_squares_setup(x::AbstractVector{T}, f!, n::Integer;
        iterations::Integer = 400, μ₀ = LM_MU_START, μ_min = 1e-12) where {T}
    N = max(n, length(x))
    F!, J! = lm_functions(f!, x, n, N)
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
zero rows. The datum of a fixed-boundary run's first slab is fitted by it.
"""
function least_squares!(x::AbstractVector, f!, n::Integer;
        iterations::Integer = 400, μ₀ = LM_MU_START, μ_min = 1e-12)
    (; problem, method, options) = least_squares_setup(x, f!, n; iterations, μ₀, μ_min)
    x̂, _ = GeometricSolvers.solve(problem, x, method; options)
    return copyto!(x, x̂)
end
