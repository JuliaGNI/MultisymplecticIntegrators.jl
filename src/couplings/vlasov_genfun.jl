# The 1D1V Fourier-field particle couplings of a `GeneratingFunctionVlasovAnsatz`.

# The common text of the three couplings' docstrings: the field, its sign, the slab solve and the
# keywords.
const _GENFUN_FIELD_DOC = """
The potential is the Fourier series `φ(x) = Σ_m a_m cos(k_m (x - x_a)) + b_m sin(k_m (x - x_a))`
of the ansatz's `nmodes = K` modes, `k_m = 2πm / L`, with coefficients
`θ = (a_1, …, a_K, b_1, …, b_K)`. The Poisson map `P` of the weights `w_p` at the positions `X_p`
is `a_m = (2/L) C_m / k_m²` and `b_m = (2/L) S_m / k_m²`, with
`C_m = Σ_p w_p cos(k_m (X_p - x_a))` and `S_m = Σ_p w_p sin(k_m (X_p - x_a))`, so that
`-φ'' = ρ - 1` on the `K` modes; the electric energy is `Σ_m (C_m² + S_m²) / (k_m² L)`. The
particle Hamiltonian is `G = ½v² + φ(x)` and the force is `E = -φ'`. This `φ` is `-ϕ` of the
[`LowVlasovProblem`](@ref) docstring, so this `E` is `-E` there, and the `coefficients` of the
result are those of `φ`.

One step from `(X_n, V_n)` with `h = timestep(problem)` solves the slab coefficients
`θ_n = P(X_m(θ_n))`, with `X_m` the particles' midpoints below, by GeometricSolvers' `Newton`
with `LUFactorization` and `Backtracking`, a ForwardDiff Jacobian, the guess `P(X_n)` and the
residual test `‖θ - P(X_m(θ))‖∞ ≤ tol`. GeometricSolvers also ends a solve when a Newton step is
below its default relative step tolerance `2 eps(T)`: with `SUCCESS` where its rate test holds,
and otherwise with `STALLED`, which sets the `converged` of the result to `false`. The
`gauss_residual` of the result records the residual that each step reaches, so read it where the
residual matters. Then the step moves each particle with
`θ_n` and wraps its position as `x_a + mod(x - x_a, L)`. `tol` defaults to
`100 eps(T) max(1, ‖P(X_n)‖∞)` for the
element type `T` of the problem; a given `tol` is converted to `T` and must be finite and positive
there. `max_iterations ≥ 1` caps the Newton steps of each field solve.
"""

"""
    ComposedFlowMapVlasov(; tol = nothing, max_iterations::Integer = 40)

The composed symplectic flow-map slab coupling of a [`GeneratingFunctionVlasovAnsatz`](@ref) on a
[`LowVlasovProblem`](@ref): each particle moves by kick-drift-kick on the slab field,

`v' = v_n + (h/2) E(x_n)`, `x_{n+1} = x_n + h v'`, `v_{n+1} = v' + (h/2) E(x_{n+1})`,

with the midpoint `X_m = x_n + (h/2) v'`. Each step is an exact composition of shears, so its
`min_caustic` is `1`.

$(_GENFUN_FIELD_DOC)
"""
struct ComposedFlowMapVlasov{TT <: Union{Nothing, Real}} <: SlabCoupling
    tol::TT
    max_iterations::Int
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function ComposedFlowMapVlasov(tol, max_iterations::Integer)
        t = _coupling_tol(tol)
        return new{typeof(t)}(t, _positive_count(max_iterations, :max_iterations))
    end
end

"""
    PoincareGeneratingVlasov(; order = 2, tol = nothing, max_iterations::Integer = 40)

The Poincaré generating-function slab coupling of a [`GeneratingFunctionVlasovAnsatz`](@ref) on a
[`LowVlasovProblem`](@ref). With `x̄ = (x_n + x_{n+1})/2` and `v̄ = (v_n + v_{n+1})/2`, each
particle solves

`x_{n+1} - x_n = h ∂_v G(x̄, v̄)`, `v_{n+1} - v_n = -h ∂_x G(x̄, v̄)`,

with `G = ½v² + φ` for `order = 2` and
`G₄ = ½v² + φ + (h²/24)(v² φ'' + (φ')²)` for `order = 4`; the midpoint is `X_m = x̄`. The particle
solve is a Newton iteration of at most 30 steps on the displacement, `(x̄ - x_n, v̄ - v_n)` for
order 2 and `(x_{n+1} - x_n, v_{n+1} - v_n)` for order 4, which stops when the update is at most
`4 eps(T) max(1, ‖displacement‖∞)`. `min_caustic` is the determinant `det(I - (h/2) J H_G)` of the
2 × 2 Newton matrix at the converged midpoint, `1 + h² φ''(x̄)/4` for order 2. `order` is `2` or
`4`, an integer that is not a `Bool`.

$(_GENFUN_FIELD_DOC)
"""
struct PoincareGeneratingVlasov{TT <: Union{Nothing, Real}} <: SlabCoupling
    order::Int
    tol::TT
    max_iterations::Int
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function PoincareGeneratingVlasov(order, tol, max_iterations::Integer)
        # A `Bool` is an `Integer`, but neither `true` nor `false` equals 2 or 4.
        (order isa Integer && (order == 2 || order == 4)) ||
            throw(ArgumentError("order must be 2 or 4, got $(repr(order))"))
        t = _coupling_tol(tol)
        return new{typeof(t)}(
            Int(order), t, _positive_count(max_iterations, :max_iterations))
    end
end

"""
    Type2GeneratingVlasov(; tol = nothing, max_iterations::Integer = 40)

The type-2 generating-function slab coupling of a [`GeneratingFunctionVlasovAnsatz`](@ref) on a
[`LowVlasovProblem`](@ref): each particle moves by

`v_{n+1} = (v_n - h φ'(x_n)) / (1 + (h²/2) φ''(x_n))`, `x_{n+1} = x_n + h v_{n+1} + (h²/2) φ'(x_n)`,

with the midpoint `X_m = (x_n + x_{n+1})/2`. `min_caustic` is the determinant
`1 + (h²/2) φ''(x_n)` of the step's 2 × 2 Newton matrix; a step where it is negative is reported
there, not refused. A step where it is zero or not finite at the field that moves the particles is
refused with an `ArgumentError`. Inside the field solve, such a trial field gives a `NaN`
residual, from which the line search backtracks; where the guess `P(X_n)` gives one, the solve
starts again from the zero field, where every determinant is 1.

$(_GENFUN_FIELD_DOC)
"""
struct Type2GeneratingVlasov{TT <: Union{Nothing, Real}} <: SlabCoupling
    tol::TT
    max_iterations::Int
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function Type2GeneratingVlasov(tol, max_iterations::Integer)
        t = _coupling_tol(tol)
        return new{typeof(t)}(t, _positive_count(max_iterations, :max_iterations))
    end
end

# The tolerance keyword of a coupling: `nothing` or a real number that is not a `Bool`. Its range
# is checked once it is converted to the problem's element type.
function _coupling_tol(tol)
    tol === nothing && return nothing
    (tol isa Real && !(tol isa Bool)) ||
        throw(ArgumentError("tol must be nothing or a real number, got $(repr(tol))"))
    return tol
end

function ComposedFlowMapVlasov(; tol = nothing, max_iterations::Integer = 40)
    return ComposedFlowMapVlasov(tol, max_iterations)
end

function PoincareGeneratingVlasov(; order = 2, tol = nothing, max_iterations::Integer = 40)
    return PoincareGeneratingVlasov(order, tol, max_iterations)
end

function Type2GeneratingVlasov(; tol = nothing, max_iterations::Integer = 40)
    return Type2GeneratingVlasov(tol, max_iterations)
end

const _GenFunCoupling = Union{
    ComposedFlowMapVlasov, PoincareGeneratingVlasov, Type2GeneratingVlasov}

function integrate(::LowVlasovProblem, ansatz::GeneratingFunctionVlasovAnsatz; kwargs...)
    throw(ArgumentError("GeneratingFunctionVlasovAnsatz is an ansatz, not a method; " *
                        "integrate with SpaceTimeGalerkin(ansatz, coupling)"))
end

function integrate(::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, <:SlabCoupling})
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "GeneratingFunctionVlasovAnsatz; use ComposedFlowMapVlasov(), " *
                        "PoincareGeneratingVlasov() or Type2GeneratingVlasov()"))
end

# The Fourier field of `nmodes` modes on a periodic interval of left end `x_a` and length `L`.
struct _FourierField1D{T <: AbstractFloat}
    x_a::T
    L::T
    nmodes::Int
end

# The wavenumber `k_m = 2πm / L` of mode `m`.
_wavenumber(f::_FourierField1D{T}, m::Int) where {T} = T(2) * T(π) * convert(T, m) / f.L

# The sine and cosine of the phase `k_m ((x - x_a) + dx)` of mode `m` at the position `x` moved by
# the displacement `dx`. The phase reads the offset `x - x_a` and the displacement, never the
# rounded position `x + dx`, so that it is as accurate far from the origin as near it. A phase
# that is not finite, from a position that overflowed, gives `NaN` for both, which the state check
# of the step then reports.
function _mode_sincos(f::_FourierField1D, m::Int, x, dx)
    ang = _wavenumber(f, m) * ((x - f.x_a) + dx)
    isfinite(ang) || return ang - ang, ang - ang
    return sincos(ang)
end

# The derivatives `(φ', φ'', φ''', φ'''')` of the potential of `θ` at `x`, or at `x + dx`.
function _phi_derivatives(f::_FourierField1D, θ::AbstractVector, x)
    _phi_derivatives(f, θ, x, zero(x))
end

function _phi_derivatives(f::_FourierField1D, θ::AbstractVector, x, dx)
    K = f.nmodes
    R = promote_type(eltype(θ), typeof(x), typeof(dx))
    d1 = d2 = d3 = d4 = zero(R)
    for m in 1:K
        k = _wavenumber(f, m)
        s, c = _mode_sincos(f, m, x, dx)
        a = θ[m]
        b = θ[K + m]
        d1 += k * (b * c - a * s)
        d2 -= k^2 * (a * c + b * s)
        d3 += k^3 * (a * s - b * c)
        d4 += k^4 * (a * c + b * s)
    end
    return d1, d2, d3, d4
end

# Add the weight `w` of a particle at `x + dx` to the mode sums:
# `y[m] += w cos(k_m ((x - x_a) + dx))` and `y[K + m] += w sin(k_m ((x - x_a) + dx))`.
function _accumulate_modes!(y::AbstractVector, f::_FourierField1D, x, w, dx = zero(x))
    K = f.nmodes
    for m in 1:K
        sn, cs = _mode_sincos(f, m, x, dx)
        y[m] += w * cs
        y[K + m] += w * sn
    end
    return y
end

# Turn the mode sums `y = (C, S)` into the coefficients `P` in place, and return the electric
# energy `Σ_m (C_m² + S_m²) / (k_m² L)`.
function _modes_to_coefficients!(y::AbstractVector, f::_FourierField1D{T}) where {T}
    K = f.nmodes
    L = f.L
    ep = zero(eltype(y))
    for m in 1:K
        k2 = _wavenumber(f, m)^2
        ep += (y[m]^2 + y[K + m]^2) / (k2 * L)
        y[m] = 2 * y[m] / (L * k2)
        y[K + m] = 2 * y[K + m] / (L * k2)
    end
    return ep
end

# The Poisson map `θ = P(X)` of the weights `w` at the positions `X`, in place, and the electric
# energy.
function _poisson!(θ::AbstractVector, f::_FourierField1D, X::AbstractVector, w::AbstractVector)
    fill!(θ, zero(eltype(θ)))
    for p in eachindex(X, w)
        _accumulate_modes!(θ, f, X[p], w[p])
    end
    return _modes_to_coefficients!(θ, f)
end

# The gradient `(∂ₓG₄, ∂ᵥG₄)` of the order-4 modified Hamiltonian
# `G₄ = ½v² + φ + (h²/24)(v² φ'' + (φ')²)` at `(x + dx, v)`.
function _g4_gradient(f::_FourierField1D, θ::AbstractVector, x, v, h, dx = zero(x))
    d1, d2, d3, _ = _phi_derivatives(f, θ, x, dx)
    c = h^2 / 24
    return d1 + c * (v^2 * d3 + 2 * d1 * d2), v + 2 * c * v * d2
end

# The order-2 residual of the displacement `(δx, δv) = (x̄ - x_n, v̄ - v_n)`:
# `δx - (h/2)(v_n + δv)` and `δv + (h/2) φ'(x_n + δx)`.
function _order2_residual(f::_FourierField1D, θ::AbstractVector, x0, v0, δx, δv, h)
    d1, _, _, _ = _phi_derivatives(f, θ, x0, δx)
    return δx - h / 2 * (v0 + δv), δv + h / 2 * d1
end

# The order-2 Newton matrix, row by row, at the midpoint `x̄ = x_n + δx`:
# `[1 -h/2; (h/2) φ''(x̄) 1]`.
function _order2_matrix(f::_FourierField1D, θ::AbstractVector, x0, δx, h)
    _, d2, _, _ = _phi_derivatives(f, θ, x0, δx)
    return one(d2), -h / 2 * one(d2), h / 2 * d2, one(d2)
end

# The order-4 residual of the displacement `(dx, dv) = (x_{n+1} - x_n, v_{n+1} - v_n)`:
# `dx - h ∂ᵥG₄(x̄, v̄)` and `dv + h ∂ₓG₄(x̄, v̄)`.
function _order4_residual(f::_FourierField1D, θ::AbstractVector, x0, v0, dx, dv, h)
    Gx, Gv = _g4_gradient(f, θ, x0, v0 + dv / 2, h, dx / 2)
    return dx - h * Gv, dv + h * Gx
end

# The order-4 Newton matrix, row by row, at the midpoint `(x̄, v̄) = (x_n + δx, v̄)`.
function _order4_matrix(f::_FourierField1D, θ::AbstractVector, x0, δx, vm, h)
    d1, d2, d3, d4 = _phi_derivatives(f, θ, x0, δx)
    c = h^2 / 24
    Gvx = 2 * c * vm * d3
    Gvv = 1 + 2 * c * d2
    Gxx = d2 + c * (vm^2 * d4 + 2 * d2^2 + 2 * d1 * d3)
    return 1 - h / 2 * Gvx, -h / 2 * Gvv, h / 2 * Gxx, 1 + h / 2 * Gvx
end

# The type-2 residual of the displacement `(dx, dv) = (x_{n+1} - x_n, v_{n+1} - v_n)`, linear in
# it: `dx - h v_{n+1} - (h²/2) φ'(x_n)` and `v_{n+1} (1 + (h²/2) φ''(x_n)) - v_n + h φ'(x_n)`.
function _type2_residual(f::_FourierField1D, θ::AbstractVector, x0, v0, dx, dv, h)
    d1, d2, _, _ = _phi_derivatives(f, θ, x0)
    v1 = v0 + dv
    return dx - h * v1 - h^2 / 2 * d1, v1 * (1 + h^2 / 2 * d2) - v0 + h * d1
end

# The type-2 Newton matrix, row by row: `[1 -h; 0 1 + (h²/2) φ''(x_n)]`.
function _type2_matrix(f::_FourierField1D, θ::AbstractVector, x0, h)
    _, d2, _, _ = _phi_derivatives(f, θ, x0)
    return one(d2), -h * one(d2), zero(d2), 1 + h^2 / 2 * d2
end

# The Newton update `M \ (r1, r2)` of a 2 × 2 matrix given row by row, and its determinant.
function _solve2(m, r1, r2)
    m11, m12, m21, m22 = m
    detm = m11 * m22 - m12 * m21
    return (m22 * r1 - m12 * r2) / detm, (m11 * r2 - m21 * r1) / detm, detm
end

# Whether a Newton update `(s1, s2)` of the displacement `(u1, u2)` meets the particle stop, in
# plain values.
function _particle_stop(s1, s2, u1, u2)
    s = max(abs(value(s1)), abs(value(s2)))
    u = max(abs(value(u1)), abs(value(u2)))
    T = typeof(s)
    return s ≤ 4 * eps(T) * max(one(T), u)
end

const _PARTICLE_ITERATIONS = 30

# One particle step on the field of `θ`:
# `(x_{n+1}, v_{n+1}, X_m - x_n, caustic determinant, converged)`, with the midpoint as its
# displacement from `x_n`. The position is not wrapped. `maxit` caps the Newton steps of an
# implicit particle solve, `_PARTICLE_ITERATIONS` in every run; a test lowers it to reach the
# unconverged branch.
function _particle_step(
        ::ComposedFlowMapVlasov, f::_FourierField1D, θ::AbstractVector, x0, v0,
        h, maxit::Int = _PARTICLE_ITERATIONS)
    d1_0, _, _, _ = _phi_derivatives(f, θ, x0)
    vh = v0 - h / 2 * d1_0
    dx = h * vh
    d1_1, _, _, _ = _phi_derivatives(f, θ, x0, dx)
    v1 = vh - h / 2 * d1_1
    return x0 + dx, v1, dx / 2, one(value(dx)), true
end

function _particle_step(c::PoincareGeneratingVlasov, f::_FourierField1D, θ::AbstractVector,
        x0, v0, h, maxit::Int = _PARTICLE_ITERATIONS)
    return c.order == 2 ? _poincare2_step(f, θ, x0, v0, h, maxit) :
           _poincare4_step(f, θ, x0, v0, h, maxit)
end

# The Newton iteration of a particle solve on the displacement `(u1, u2)`, from the guess, with
# the residual `residual(u1, u2)` and the Newton matrix `matrix(u1, u2)`, row by row: at most
# `maxit` steps, until an update meets the particle stop. Returns the displacement, the caustic
# determinant of the matrix there, and whether the stop was met.
function _particle_newton(residual, matrix, u1, u2, maxit::Int)
    converged = false
    for _ in 1:maxit
        s1, s2, _ = _solve2(matrix(u1, u2), residual(u1, u2)...)
        u1 -= s1
        u2 -= s2
        if _particle_stop(s1, s2, u1, u2)
            converged = true
            break
        end
    end
    m11, m12, m21, m22 = matrix(u1, u2)
    return u1, u2, value(m11 * m22 - m12 * m21), converged
end

function _poincare2_step(f::_FourierField1D, θ::AbstractVector, x0, v0, h, maxit::Int)
    d1, _, _, _ = _phi_derivatives(f, θ, x0)
    δx, δv, caustic, converged = _particle_newton(
        (δx, δv) -> _order2_residual(f, θ, x0, v0, δx, δv, h),
        (δx, _) -> _order2_matrix(f, θ, x0, δx, h),
        h / 2 * v0 - h^2 / 4 * d1, -h / 2 * d1, maxit)
    return x0 + 2 * δx, v0 + 2 * δv, δx, caustic, converged
end

function _poincare4_step(f::_FourierField1D, θ::AbstractVector, x0, v0, h, maxit::Int)
    d1, _, _, _ = _phi_derivatives(f, θ, x0)
    dx, dv, caustic, converged = _particle_newton(
        (dx, dv) -> _order4_residual(f, θ, x0, v0, dx, dv, h),
        (dx, dv) -> _order4_matrix(f, θ, x0, dx / 2, v0 + dv / 2, h),
        h * v0 - h^2 / 2 * d1, -h * d1, maxit)
    return x0 + dx, v0 + dv, dx / 2, caustic, converged
end

# The type-2 residual is linear in the displacement, so one Newton step from zero solves it.
function _particle_step(
        ::Type2GeneratingVlasov, f::_FourierField1D, θ::AbstractVector, x0, v0,
        h, maxit::Int = _PARTICLE_ITERATIONS)
    z = zero(promote_type(eltype(θ), typeof(x0), typeof(v0)))
    r1, r2 = _type2_residual(f, θ, x0, v0, z, z, h)
    dx, dv, detm = _solve2(_type2_matrix(f, θ, x0, h), r1, r2)
    dx = -dx
    dv = -dv
    return x0 + dx, v0 + dv, dx / 2, value(detm), true
end

# Whether a particle step of caustic determinant `margin` is regular: a Type-2 step needs
# `1 + (h²/2) φ''(x_n)` finite and not zero, and the steps of the other couplings always are.
_regular_step(::Type2GeneratingVlasov, margin) = isfinite(margin) && !iszero(margin)
_regular_step(::_GenFunCoupling, margin) = true

# The residual `θ - P(X_m(θ))` of the slab coefficients, in place. A trial field at which a
# particle step is not regular has no midpoints, so its residual is `NaN`: the solver's line search
# backtracks from it, and at the guess the solve ends with `NONFINITE`.
function _field_residual!(y::AbstractVector, θ::AbstractVector, c::_GenFunCoupling,
        f::_FourierField1D, X::AbstractVector, V::AbstractVector, w::AbstractVector, h,
        maxit::Int)
    fill!(y, zero(eltype(y)))
    for p in eachindex(X, V, w)
        _, _, dm, caustic, _ = _particle_step(c, f, θ, X[p], V[p], h, maxit)
        _regular_step(c, caustic) || return fill!(y, convert(eltype(y), NaN))
        _accumulate_modes!(y, f, X[p], w[p], dm)
    end
    _modes_to_coefficients!(y, f)
    for i in eachindex(y, θ)
        y[i] = θ[i] - y[i]
    end
    return y
end

# The kinetic energy `½ Σ w v²` and the momentum `Σ w v`.
function _genfun_kinetic_and_momentum(w::Vector{T}, V::Vector{T}) where {T}
    ek = zero(T)
    mom = zero(T)
    for p in eachindex(w, V)
        ek += w[p] * V[p]^2 / 2
        mom += w[p] * V[p]
    end
    return ek, mom
end

"""
    integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, C})

Integrate `problem` with a [`GeneratingFunctionVlasovAnsatz`](@ref) and a coupling `C`, one of
[`ComposedFlowMapVlasov`](@ref), [`PoincareGeneratingVlasov`](@ref) and
[`Type2GeneratingVlasov`](@ref), from the particles of `sample_particles(sampler, problem)`. The
`initial_guess` and `linear_solver` of the method are not read.

Returns a named tuple:

- `times`: `t_0` and each whole step of `h` after it.
- `electric_energy`, `kinetic_energy`, `total_energy`, `momentum`: the energies and the momentum
  `Σ w v` at each time.
- `gauss_residual`: `0` at `t_0`, then `‖θ_n - P(X_m(θ_n))‖∞` of each step `n`.
- `coefficients`: the `2K × nsteps` matrix whose column `n` is a copy of the slab coefficients
  `θ_n` of the potential `φ`.
- `positions`, `velocities`, `weights`: the final particles, positions wrapped into `xspan`.
- `min_caustic`: the minimum over the steps and the particles of the caustic determinant that the
  docstring of `C` defines: `det(I - (h/2) J H_G)` at the converged midpoint for
  `PoincareGeneratingVlasov`, `1 + (h²/2) φ''(x_n)` for `Type2GeneratingVlasov` and `1` for
  `ComposedFlowMapVlasov`; and `caustic_free = min_caustic > 0`. A step across a caustic is
  reported here, not refused; a Type-2 step whose determinant is zero or not finite at the field
  that moves the particles is refused.
- `max_iterations`: the largest Newton count of a field solve.
- `converged`: `true` when every field solve reports convergence and every particle solve meets
  its stop. An unconverged solve sets it to `false`, and the run goes on.

The element type `T` of the problem must be `Float32` or `Float64`; another, such as `BigFloat`, is
refused with an `ArgumentError` before sampling. A timespan shorter than one step, a `tol` that is
not finite and positive in `T`, sampled vectors that are empty or of unequal length, a sampled
particle that is not finite in `T`, and a step whose state (positions, velocities, coefficients
or energies) is not finite are refused with an `ArgumentError`. The run works on copies of the sampled particles.
"""
function integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, <:_GenFunCoupling})
    return _integrate_genfun(problem, ansatz(method), coupling(method))
end

# `particle_iterations` caps the Newton steps of each implicit particle solve; a test lowers it to
# reach the unconverged branch. `field_solve` is the solve of the slab coefficients, called as
# `GeometricSolvers.solve` is; a test passes a wrapper of it to read the options of each solve and
# to set the iteration count of its status.
function _integrate_genfun(problem::LowVlasovProblem{T}, a::GeneratingFunctionVlasovAnsatz,
        c::_GenFunCoupling, particle_iterations::Int = _PARTICLE_ITERATIONS,
        field_solve::F = GeometricSolvers.solve) where {T, F}
    (T === Float32 || T === Float64) || throw(ArgumentError(
        "the element type T = $T of the problem must be Float32 or Float64"))
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))
    tol_T = c.tol === nothing ? nothing : convert(T, c.tol)
    tol_T === nothing || (isfinite(tol_T) && tol_T > zero(T)) ||
        throw(ArgumentError(
            "tol must be finite and positive in $T, got $(c.tol)"))

    # The particles are the working state of the run: copied into `Vector{T}`s, so that the
    # sampler's own arrays are not changed and the state keeps the element type of the problem.
    particles = sample_particles(a.sampler, problem)
    X = Vector{T}(particles.positions)
    V = Vector{T}(particles.velocities)
    w = Vector{T}(particles.weights)
    (!isempty(X) && length(V) == length(X) && length(w) == length(X)) ||
        throw(ArgumentError(
            "sample_particles of $(nameof(typeof(a.sampler))) returns $(length(X)) positions, " *
            "$(length(V)) velocities and $(length(w)) weights; it must return at least one " *
            "particle and three vectors of one length"))
    (all(isfinite, X) && all(isfinite, V) && all(isfinite, w)) || throw(ArgumentError(
        "sample_particles of $(nameof(typeof(a.sampler))) returns a particle that is not " *
        "finite in $T"))
    x_a, x_b = xspan(problem)
    L = x_b - x_a
    field = _FourierField1D{T}(x_a, L, a.nmodes)
    K2 = 2 * a.nmodes

    times = Vector{T}(undef, nsteps + 1)
    electric_energy = Vector{T}(undef, nsteps + 1)
    kinetic_energy = Vector{T}(undef, nsteps + 1)
    total_energy = Vector{T}(undef, nsteps + 1)
    momentum = Vector{T}(undef, nsteps + 1)
    gauss_residual = Vector{T}(undef, nsteps + 1)
    coefficients = Matrix{T}(undef, K2, nsteps)
    guess = zeros(T, K2)
    pm = zeros(T, K2)

    ep = _poisson!(guess, field, X, w)
    ek, mom = _genfun_kinetic_and_momentum(w, V)
    times[1] = t0
    electric_energy[1] = ep
    kinetic_energy[1] = ek
    total_energy[1] = ek + ep
    momentum[1] = mom
    gauss_residual[1] = zero(T)

    newton = GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.Backtracking())
    residual = GeometricSolvers.NonlinearProblem(
        (y, θ, _) -> _field_residual!(y, θ, c, field, X, V, w, h, particle_iterations))
    min_caustic = typemax(T)
    max_it_used = 0
    all_converged = true

    for step in 1:nsteps
        tol = tol_T === nothing ? T(100) * eps(T) * max(one(T), maximum(abs, guess)) : tol_T
        options = GeometricSolvers.Options(T; f_abstol = tol, f_reltol = zero(T),
            max_iterations = c.max_iterations, norm = GeometricSolvers.MaxNorm())
        θ, status = field_solve(residual, guess, newton, nothing; options)
        if status.code === GeometricSolvers.NONFINITE && iszero(status.iterations)
            # The residual at the guess `P(X_n)` is not finite, as where a Type-2 step is not
            # regular there; the zero field, where every Type-2 determinant is 1, is the guess of
            # a second solve.
            θ, status = field_solve(residual, zero(guess), newton, nothing; options)
        end
        max_it_used = max(max_it_used, Int(status.iterations))
        all_converged &= status.code === GeometricSolvers.SUCCESS
        copyto!(view(coefficients, :, step), θ)

        fill!(pm, zero(T))
        for p in eachindex(X, V, w)
            x1, v1, dm, caustic, particle_converged = _particle_step(
                c, field, θ, X[p], V[p], h, particle_iterations)
            _regular_step(c, caustic) || throw(ArgumentError(
                "the Type-2 step of timestep $h at x = $(X[p]) has a singular or non-finite " *
                "Jacobian, 1 + (h²/2) φ''(x) = $caustic; lower the timestep"))
            _accumulate_modes!(pm, field, X[p], w[p], dm)
            min_caustic = min(min_caustic, caustic)
            all_converged &= particle_converged
            X[p] = x_a + mod(x1 - x_a, L)
            V[p] = v1
        end
        _modes_to_coefficients!(pm, field)
        g = zero(T)
        for i in eachindex(pm, θ)
            g = max(g, abs(θ[i] - pm[i]))
        end

        ep = _poisson!(guess, field, X, w)
        ek, mom = _genfun_kinetic_and_momentum(w, V)
        (all(isfinite, X) && all(isfinite, V) && all(isfinite, θ) && isfinite(ep) &&
         isfinite(ek)) || throw(ArgumentError(
            "step $step of timestep $h leaves a non-finite state; lower the timestep"))
        times[step + 1] = t0 + convert(T, step) * h
        electric_energy[step + 1] = ep
        kinetic_energy[step + 1] = ek
        total_energy[step + 1] = ek + ep
        momentum[step + 1] = mom
        gauss_residual[step + 1] = g
    end

    return (;
        times,
        electric_energy,
        kinetic_energy,
        total_energy,
        momentum,
        gauss_residual,
        coefficients,
        positions = X,
        velocities = V,
        weights = w,
        min_caustic,
        caustic_free = min_caustic > zero(T),
        max_iterations = max_it_used,
        converged = all_converged)
end
