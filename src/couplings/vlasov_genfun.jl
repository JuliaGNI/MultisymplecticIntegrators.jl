# The Fourier-field particle couplings of a `GeneratingFunctionVlasovAnsatz`, in 1D1V, 2D2V and
# 3D3V.

# The common text of the three couplings' docstrings: the field, its sign, the slab solve and the
# keywords.
const _GENFUN_FIELD_DOC = """
The potential is the Fourier series `φ(x) = Σ_m a_m cos(k_m (x - x_a)) + b_m sin(k_m (x - x_a))`
of the ansatz's `K` integer modes `m`, `1, …, nmodes` or the entries of the 1-tuples of `modes`,
with `k_m = 2πm / L` and coefficients `θ = (a_1, …, a_K, b_1, …, b_K)` in the order of the modes.
The Poisson map `P` of the weights `w_p` at the positions `X_p` is `a_m = (2/L) C_m / k_m²` and
`b_m = (2/L) S_m / k_m²`, with
`C_m = Σ_p w_p cos(k_m (X_p - x_a))` and `S_m = Σ_p w_p sin(k_m (X_p - x_a))`, so that
`-φ'' = ρ - 1` on the `K` modes; the electric energy is `Σ_m (C_m² + S_m²) / (k_m² L)`. The
particle Hamiltonian is `G = ½v² + φ(x)` and the force is `E = -φ'`. This `φ` is `-ϕ` of the
[`LowVlasovProblem`](@ref) docstring, so this `E` is `-E` there, and the `coefficients` of the
result are those of `φ`. On a [`LowVlasov2DProblem`](@ref) or a [`LowVlasov3DProblem`](@ref),
where `ComposedFlowMapVlasov` and `PoincareGeneratingVlasov(order = 2)` run, the box has volume
`V` and the phase is `k_m · (x - x_a)`; the Poisson map is `a_m = 2 C_m / (V |k_m|²)` and
`b_m = 2 S_m / (V |k_m|²)`, the electric energy is `Σ_m (C_m² + S_m²) / (|k_m|² V)`,
`G = ½|v|² + φ(x)`, `E = -∇φ`, and the wrap below acts on each coordinate.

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

The composed flow-map slab coupling of a [`GeneratingFunctionVlasovAnsatz`](@ref) on a
[`LowVlasovProblem`](@ref), a [`LowVlasov2DProblem`](@ref) with `B0 == 0` or a
[`LowVlasov3DProblem`](@ref): each particle moves by kick-drift-kick on the slab field,

`v' = v_n + (h/2) E(x_n)`, `x_{n+1} = x_n + h v'`, `v_{n+1} = v' + (h/2) E(x_{n+1})`,

with the midpoint `X_m = x_n + (h/2) v'`. Each step is an exact composition of shears, so its
`min_caustic` is `1`.

The step of one particle at a fixed field `θ_n` is symplectic. The whole step, the map of all
particles in which `θ_n` depends on all of them, is not symplectic: one step changes the form
`Σ_p w_p dx_p ∧ dv_p` by a defect of third order in `h`.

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
[`LowVlasovProblem`](@ref), and with `order = 2` on a [`LowVlasov2DProblem`](@ref) with `B0 == 0`
or a [`LowVlasov3DProblem`](@ref). With `x̄ = (x_n + x_{n+1})/2` and `v̄ = (v_n + v_{n+1})/2`, each
particle solves

`x_{n+1} - x_n = h ∂_v G(x̄, v̄)`, `v_{n+1} - v_n = -h ∂_x G(x̄, v̄)`,

with `G = ½v² + φ` for `order = 2` and
`G₄ = ½v² + φ + (h²/24)(v² φ'' + (φ')²)` for `order = 4`; the midpoint is `X_m = x̄`. The particle
solve is a Newton iteration of at most 30 steps on the displacement, `(x̄ - x_n, v̄ - v_n)` for
order 2 and `(x_{n+1} - x_n, v_{n+1} - v_n)` for order 4, which stops when the update is at most
`4 eps(T) max(1, ‖displacement‖∞)`. `min_caustic` is the determinant `det(I - (h/2) J H_G)` of the
2 × 2 Newton matrix at the converged midpoint, `1 + h² φ''(x̄)/4` for order 2. `order` is `2` or
`4`, an integer that is not a `Bool`.

`order` is the order of the particle step in a prescribed field that is constant in time:
`order = 4` is of fourth order there. Both values of `order` are of second order in `h` in a
self-consistent run, because one field, solved at the particles' midpoints, drives the whole slab.

The step of one particle at a fixed field `θ_n` is symplectic for both values of `order`. The whole
step is the map of all particles in which `θ_n` depends on all of them. For `order = 2`, the exact
solution of the coupled field and particle equations is the implicit midpoint rule of the
all-particle Hamiltonian. That exact whole-step map is symplectic for the form
`Σ_p w_p dx_p ∧ dv_p`. The computed step solves those equations iteratively; a small field residual
at one state does not by itself bound the derivative-level symplectic defect. For `order = 4` the
whole step is not symplectic: one step changes that form by a defect of third order in `h`.

In `d > 1` dimensions only `order = 2` runs. Its Newton iteration solves the midpoint displacement
`δ = x̄ - x_n` of `δ - (h/2) v_n - (h²/4) E(x_n + δ) = 0` with the matrix `I + (h²/4) ∇²φ`, under
the same stop on `δ`, and sets `x_{n+1} = x_n + 2δ` and `v_{n+1} = v_n + h E(x̄)`; `min_caustic` is
`det(I + (h²/4) ∇²φ(x̄)) = det(I - (h/2) J H_G)` for `H_G = diag(∇²φ, I)`.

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

The step of one particle at a fixed field `θ_n` is symplectic. The whole step, the map of all
particles in which `θ_n` depends on all of them, is not symplectic: one step changes the form
`Σ_p w_p dx_p ∧ dv_p` by a defect of third order in `h`.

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
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, <:SlabCoupling};
        kwargs...)
    throw(ArgumentError("$(nameof(typeof(coupling(method)))) cannot pair with a " *
                        "GeneratingFunctionVlasovAnsatz; use ComposedFlowMapVlasov(), " *
                        "PoincareGeneratingVlasov() or Type2GeneratingVlasov()"))
end

# The Fourier field of the integer modes `modes` on a periodic interval of left end `x_a` and
# length `L`; `nmodes` is their number.
struct _FourierField1D{T <: AbstractFloat}
    x_a::T
    L::T
    nmodes::Int
    modes::Vector{Int}
end

function _FourierField1D{T}(x_a, L, modes::Vector{Int}) where {T}
    return _FourierField1D{T}(x_a, L, length(modes), modes)
end

# The field of the modes `1, …, nmodes`.
function _FourierField1D{T}(x_a, L, nmodes::Int) where {T}
    _FourierField1D{T}(x_a, L, collect(1:nmodes))
end

# The wavenumber `k_m = 2π n_m / L` of the `m`-th mode `n_m`.
function _wavenumber(f::_FourierField1D{T}, m::Int) where {T}
    return T(2) * T(π) * convert(T, f.modes[m]) / f.L
end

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

# The Fourier field of the integer modes `m` on the periodic box `x_a + [0, L_1) × … × [0, L_D)`
# of volume `volume`, with the wavevectors `k_m = 2π (m_1/L_1, …, m_D/L_D)`.
struct _FourierFieldND{D, T <: AbstractFloat}
    x_a::NTuple{D, T}
    L::NTuple{D, T}
    volume::T
    wavevectors::Vector{NTuple{D, T}}
end

function _FourierFieldND{D, T}(x_a::NTuple{D, T}, L::NTuple{D, T},
        modes::AbstractVector{NTuple{D, Int}}) where {D, T}
    wavevectors = [ntuple(j -> T(2) * T(π) * convert(T, m[j]) / L[j], Val(D))
                   for m in modes]
    return _FourierFieldND{D, T}(x_a, L, prod(L), wavevectors)
end

_nmodes(f::_FourierField1D) = f.nmodes
_nmodes(f::_FourierFieldND) = length(f.wavevectors)

# The sine and cosine of the phase `k_m · ((x - x_a) + dx)` of mode `m` at the position `x` moved by
# the displacement `dx`, read from the offsets `x - x_a` as in 1D; a phase that is not finite gives
# `NaN` for both.
function _mode_sincos(f::_FourierFieldND{D}, m::Int, x::NTuple{D}, dx::NTuple{D}) where {D}
    k = f.wavevectors[m]
    ang = sum(ntuple(j -> k[j] * ((x[j] - f.x_a[j]) + dx[j]), Val(D)))
    isfinite(ang) || return ang - ang, ang - ang
    return sincos(ang)
end

# The gradient `∇φ` and the Hessian `∇²φ`, row by row, of the potential of `θ` at `x + dx`.
function _phi_derivatives(f::_FourierFieldND{D}, θ::AbstractVector, x::NTuple{D},
        dx::NTuple{D}) where {D}
    K = _nmodes(f)
    R = promote_type(eltype(θ), map(typeof, x)..., map(typeof, dx)...)
    z = ntuple(_ -> zero(R), Val(D))
    g = z
    H = ntuple(_ -> z, Val(D))
    for m in 1:K
        k = f.wavevectors[m]
        s, c = _mode_sincos(f, m, x, dx)
        a = θ[m]
        b = θ[K + m]
        t1 = b * c - a * s
        t2 = a * c + b * s
        # `map` over the arguments, so that no closure captures the updated `g` and `H`.
        g = map((gi, ki) -> gi + ki * t1, g, k)
        H = map((Hi, ki) -> map((Hij, kj) -> Hij - ki * kj * t2, Hi, k), H, k)
    end
    return g, H
end

# Add the weight `w` of a particle at `x + dx` to the mode sums `y = (C, S)`.
function _accumulate_modes!(y::AbstractVector, f::_FourierFieldND{D}, x::NTuple{D}, w,
        dx::NTuple{D} = map(zero, x)) where {D}
    K = _nmodes(f)
    for m in 1:K
        sn, cs = _mode_sincos(f, m, x, dx)
        y[m] += w * cs
        y[K + m] += w * sn
    end
    return y
end

# Turn the mode sums `y = (C, S)` into the coefficients `a_m = 2 C_m / (V |k_m|²)` and
# `b_m = 2 S_m / (V |k_m|²)` in place, and return the electric energy
# `Σ_m (C_m² + S_m²) / (|k_m|² V)`. The energy squares `C_m / V` and `S_m / V`, which are at most
# 1 in magnitude for non-negative weights that sum to `V`, so that a large box, where `C_m²`
# overflows, still has a finite energy.
function _modes_to_coefficients!(y::AbstractVector, f::_FourierFieldND)
    K = _nmodes(f)
    V = f.volume
    ep = zero(eltype(y))
    for m in 1:K
        k2 = sum(abs2, f.wavevectors[m])
        ep += V * ((y[m] / V)^2 + (y[K + m] / V)^2) / k2
        y[m] = 2 * y[m] / (V * k2)
        y[K + m] = 2 * y[K + m] / (V * k2)
    end
    return ep
end

# The position or the velocity of particle `p` of the `D × N` state `X`.
function _particle(X::AbstractMatrix, p::Int, ::_FourierFieldND{D}) where {D}
    ntuple(
        j -> X[j, p], Val(D))
end
_particle(X::AbstractVector, p::Int, ::_FourierField1D) = X[p]

# The Poisson map `θ = P(X)` of the weights `w` at the columns of `X`, in place, and the electric
# energy.
function _poisson!(θ::AbstractVector, f::_FourierFieldND, X::AbstractMatrix, w::AbstractVector)
    fill!(θ, zero(eltype(θ)))
    for p in eachindex(w)
        _accumulate_modes!(θ, f, _particle(X, p, f), w[p])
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

# The determinant of a 2 × 2 or 3 × 3 matrix given row by row.
_small_det(A::NTuple{2, NTuple{2}}) = A[1][1] * A[2][2] - A[1][2] * A[2][1]
function _small_det(A::NTuple{3, NTuple{3}})
    return A[1][1] * (A[2][2] * A[3][3] - A[2][3] * A[3][2]) -
           A[1][2] * (A[2][1] * A[3][3] - A[2][3] * A[3][1]) +
           A[1][3] * (A[2][1] * A[3][2] - A[2][2] * A[3][1])
end

# The solution `A \ r` of a 2 × 2 or 3 × 3 system given row by row, by Cramer's rule.
function _small_solve(A::NTuple{D, NTuple{D}}, r::NTuple{D}) where {D}
    detA = _small_det(A)
    return ntuple(
        i -> _small_det(ntuple(
            row -> ntuple(col -> col == i ? r[row] : A[row][col], Val(D)), Val(D))) / detA,
        Val(D))
end

# The order-2 Newton matrix `I + c ∇²φ`, row by row, for `c = h²/4`.
function _identity_plus(c, H::NTuple{D, NTuple{D}}) where {D}
    return ntuple(i -> ntuple(j -> (i == j) + c * H[i][j], Val(D)), Val(D))
end

# Whether a Newton update `s` of the displacement `u` meets the particle stop, in plain values.
function _particle_stop(s::NTuple{D}, u::NTuple{D}) where {D}
    sv = maximum(x -> abs(value(x)), s)
    uv = maximum(x -> abs(value(x)), u)
    T = typeof(sv)
    return sv ≤ 4 * eps(T) * max(one(T), uv)
end

function _particle_step(
        ::ComposedFlowMapVlasov, f::_FourierFieldND{D}, θ::AbstractVector, x0::NTuple{D},
        v0::NTuple{D}, h, maxit::Int = _PARTICLE_ITERATIONS) where {D}
    g0, _ = _phi_derivatives(f, θ, x0, map(zero, x0))
    vh = v0 .- h / 2 .* g0
    dx = h .* vh
    g1, _ = _phi_derivatives(f, θ, x0, dx)
    v1 = vh .- h / 2 .* g1
    return x0 .+ dx, v1, dx ./ 2, one(value(dx[1])), true
end

# The order-2 step in d > 1: Newton on the midpoint displacement `δ = x̄ - x_n` of
# `δ - (h/2) v_n + (h²/4) ∇φ(x_n + δ) = 0`, with the matrix `I + (h²/4) ∇²φ(x_n + δ)`, from the
# guess `(h/2) v_n - (h²/4) ∇φ(x_n)`; then `x_{n+1} = x_n + 2δ` and `v_{n+1} = v_n - h ∇φ(x̄)`. The
# caustic determinant is `det(I + (h²/4) ∇²φ(x̄))`, which equals `det(I - (h/2) J H_G)`. The order
# is checked before the run: `order = 4` is refused in d > 1.
function _particle_step(c::PoincareGeneratingVlasov, f::_FourierFieldND{D},
        θ::AbstractVector, x0::NTuple{D}, v0::NTuple{D}, h,
        maxit::Int = _PARTICLE_ITERATIONS) where {D}
    q = h^2 / 4
    g0, _ = _phi_derivatives(f, θ, x0, map(zero, x0))
    δ = h / 2 .* v0 .- q .* g0
    converged = false
    for _ in 1:maxit
        g, H = _phi_derivatives(f, θ, x0, δ)
        s = _small_solve(_identity_plus(q, H), δ .- h / 2 .* v0 .+ q .* g)
        δ = δ .- s
        if _particle_stop(s, δ)
            converged = true
            break
        end
    end
    g, H = _phi_derivatives(f, θ, x0, δ)
    caustic = value(_small_det(_identity_plus(q, H)))
    return x0 .+ 2 .* δ, v0 .- h .* g, δ, caustic, converged
end

# Whether a particle step of caustic determinant `margin` is regular: a Type-2 step needs
# `1 + (h²/2) φ''(x_n)` finite and not zero, and the steps of the other couplings always are.
_regular_step(::Type2GeneratingVlasov, margin) = isfinite(margin) && !iszero(margin)
_regular_step(::_GenFunCoupling, margin) = true

# The residual `θ - P(X_m(θ))` of the slab coefficients, in place. A trial field at which a
# particle step is not regular has no midpoints, so its residual is `NaN`: the solver's line search
# backtracks from it, and at the guess the solve ends with `NONFINITE`.
function _field_residual!(y::AbstractVector, θ::AbstractVector, c::_GenFunCoupling,
        f::Union{_FourierField1D, _FourierFieldND}, X::AbstractArray, V::AbstractArray,
        w::AbstractVector, h, maxit::Int)
    fill!(y, zero(eltype(y)))
    for p in eachindex(w)
        x = _particle(X, p, f)
        _, _, dm, caustic, _ = _particle_step(c, f, θ, x, _particle(V, p, f), h, maxit)
        _regular_step(c, caustic) || return fill!(y, convert(eltype(y), NaN))
        _accumulate_modes!(y, f, x, w[p], dm)
    end
    _modes_to_coefficients!(y, f)
    for i in eachindex(y, θ)
        y[i] = θ[i] - y[i]
    end
    return y
end

# The kinetic energy `½ Σ w |v|²`, with the momentum `Σ w v` stored in column `k` of `momentum`, or
# in its entry `k` in 1D.
function _genfun_kinetic_and_momentum!(
        momentum::Vector{T}, k::Int, w::Vector{T}, V::Vector{T}) where {T}
    ek = zero(T)
    mom = zero(T)
    for p in eachindex(w, V)
        ek += w[p] * V[p]^2 / 2
        mom += w[p] * V[p]
    end
    momentum[k] = mom
    return ek
end

function _genfun_kinetic_and_momentum!(
        momentum::Matrix{T}, k::Int, w::Vector{T}, V::Matrix{T}) where {T}
    ek = zero(T)
    for j in axes(momentum, 1)
        momentum[j, k] = zero(T)
    end
    for p in eachindex(w), j in axes(V, 1)

        ek += w[p] * V[j, p]^2 / 2
        momentum[j, k] += w[p] * V[j, p]
    end
    return ek
end

# The momentum history of `n` times for the velocities `V`.
_momentum_history(V::Vector{T}, n::Int) where {T} = Vector{T}(undef, n)
_momentum_history(V::Matrix{T}, n::Int) where {T} = Matrix{T}(undef, size(V, 1), n)

# Store the step's particle `p` and wrap its position into the box, coordinate by coordinate. A
# wrapped position that rounds to `x_a + L`, such as that of an offset a hair below zero, goes to
# `x_a`, so that it stays in the half-open box. A non-finite position stays non-finite.
function _store_particle!(X::Vector, V::Vector, p::Int, x1, v1, f::_FourierField1D)
    y = f.x_a + mod(x1 - f.x_a, f.L)
    X[p] = y == f.x_a + f.L ? f.x_a : y
    V[p] = v1
    return nothing
end

function _store_particle!(X::Matrix, V::Matrix, p::Int, x1::NTuple{D}, v1::NTuple{D},
        f::_FourierFieldND{D}) where {D}
    for j in 1:D
        y = f.x_a[j] + mod(x1[j] - f.x_a[j], f.L[j])
        X[j, p] = y == f.x_a[j] + f.L[j] ? f.x_a[j] : y
        V[j, p] = v1[j]
    end
    return nothing
end

# The Fourier field of a problem and an ansatz. In 1D the modes are `1, …, nmodes`, six with
# neither keyword, or the 1-tuples of `modes`.
function _genfun_field(problem::LowVlasovProblem{T}, a::GeneratingFunctionVlasovAnsatz) where {T}
    x_a, x_b = xspan(problem)
    return _FourierField1D{T}(x_a, x_b - x_a, _modes_1d(a.nmodes, a.modes))
end

function _genfun_field(problem::_LowVlasovMultiD{T}, a::GeneratingFunctionVlasovAnsatz) where {T}
    return _genfun_field(problem, a, _vlasov_dims(problem))
end

function _genfun_field(problem::_LowVlasovMultiD{T}, a::GeneratingFunctionVlasovAnsatz,
        d::Val{D}) where {T, D}
    spans = xspan(problem)
    x_a = first.(spans)
    return _FourierFieldND{D, T}(x_a, last.(spans) .- x_a, _modes_nd(a.nmodes, a.modes, d))
end

_modes_1d(::Nothing, ::Nothing) = collect(1:6)
_modes_1d(nmodes::Int, ::Nothing) = collect(1:nmodes)
function _modes_1d(::Nothing, modes::Vector{NTuple{K, Int}}) where {K}
    K == 1 || throw(_mode_length_error(K, Val(1)))
    return first.(modes)
end

_modes_nd(::Nothing, ::Nothing, d::Val) = _default_modes(d)
function _modes_nd(nmodes::Int, ::Nothing, d::Val)
    throw(ArgumentError("nmodes sets the modes of a 1D1V problem only, got nmodes = $nmodes " *
                        "on a $(_dims_label(d)) problem; give modes"))
end
function _modes_nd(::Nothing, modes::Vector{NTuple{K, Int}}, d::Val{D}) where {K, D}
    K == D || throw(_mode_length_error(K, d))
    return modes
end

function _mode_length_error(K::Int, d::Val{D}) where {D}
    return ArgumentError("modes of length $K do not match the $D dimensions of a " *
                         "$(_dims_label(d)) problem")
end

# The default modes in `D > 1` dimensions: the integer `D`-tuples `m` with `|m|² ≤ 4` whose last
# non-zero entry is positive, in lexicographic order.
function _default_modes(::Val{D}) where {D}
    modes = NTuple{D, Int}[]
    for I in CartesianIndices(ntuple(_ -> (-2):2, Val(D)))
        m = Tuple(I)
        j = D
        while j > 0 && iszero(m[j])
            j -= 1
        end
        (j > 0 && m[j] > 0 && sum(abs2, m) ≤ 4) && push!(modes, m)
    end
    return sort!(modes)
end

# The checks of a problem and a coupling before the run: in 1D every coupling runs; in d > 1 the
# order-2 Poincaré and the composed couplings run, and a 2D problem needs `B0 == 0`.
_check_genfun_problem(::LowVlasovProblem, ::_GenFunCoupling) = nothing

function _check_genfun_problem(problem::LowVlasov2DProblem, c::_GenFunCoupling)
    iszero(problem.B0) || throw(ArgumentError(
        "the generating-function couplings need B0 == 0 on a LowVlasov2DProblem, got " *
        "B0 = $(problem.B0)"))
    return _check_genfun_coupling(c, _vlasov_dims(problem))
end

function _check_genfun_problem(problem::LowVlasov3DProblem, c::_GenFunCoupling)
    return _check_genfun_coupling(c, _vlasov_dims(problem))
end

_check_genfun_coupling(::ComposedFlowMapVlasov, ::Val) = nothing
function _check_genfun_coupling(c::PoincareGeneratingVlasov, d::Val)
    c.order == 2 || throw(ArgumentError(
        "PoincareGeneratingVlasov(order = $(c.order)) runs on 1D1V problems only, got a " *
        "$(_dims_label(d)) problem; use order = 2"))
    return nothing
end

# The particles of a sampler as the working state of the run: copied into arrays of `T`, so that
# the sampler's own arrays are not changed and the state keeps the element type of the problem.
function _genfun_particles(::LowVlasovProblem{T}, particles, sampler) where {T}
    X = Vector{T}(particles.positions)
    V = Vector{T}(particles.velocities)
    w = Vector{T}(particles.weights)
    (!isempty(X) && length(V) == length(X) && length(w) == length(X)) ||
        throw(ArgumentError(
            "sample_particles of $(nameof(typeof(sampler))) returns $(length(X)) positions, " *
            "$(length(V)) velocities and $(length(w)) weights; it must return at least one " *
            "particle and three vectors of one length"))
    return X, V, w
end

function _genfun_particles(problem::_LowVlasovMultiD{T}, particles, sampler) where {T}
    D = length(xspan(problem))
    P = particles.positions
    U = particles.velocities
    w = Vector{T}(particles.weights)
    N = length(w)
    (N ≥ 1 && size(P) == (D, N) && size(U) == (D, N)) || throw(ArgumentError(
        "sample_particles of $(nameof(typeof(sampler))) returns positions of size " *
        "$(size(P)), velocities of size $(size(U)) and $N weights; it must return at least " *
        "one particle, two $D × N matrices and N weights"))
    return Matrix{T}(P), Matrix{T}(U), w
end

"""
    integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, C}; on_failure = :warn)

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
  its stop.

A step with an unconverged field or particle solve warns once with `on_failure = :warn`, the
default, and the run goes on; with `on_failure = :error` it throws an `ErrorException`. Both name
the step, its entry of `gauss_residual`, the iteration count and the status of its field solve, and
the number of particle solves that miss their stop. Any other value of `on_failure` throws an
`ArgumentError` before the first step.

The element type `T` of the problem must be `Float32` or `Float64`; another, such as `BigFloat`, is
refused with an `ArgumentError` before sampling. A timespan shorter than one step, a `tol` that is
not finite and positive in `T`, sampled vectors that are empty or of unequal length, a sampled
particle that is not finite in `T`, and a step whose state (positions, velocities, coefficients
or energies) is not finite are refused with an `ArgumentError`. The run works on copies of the sampled particles.
"""
function integrate(problem::LowVlasovProblem,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, <:_GenFunCoupling};
        on_failure = :warn)
    return _integrate_genfun(problem, ansatz(method), coupling(method); on_failure)
end

"""
    integrate(problem::Union{LowVlasov2DProblem, LowVlasov3DProblem},
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz, C}; on_failure = :warn)

Integrate a 2D2V or 3D3V `problem` with a [`GeneratingFunctionVlasovAnsatz`](@ref) and a coupling
`C`, [`ComposedFlowMapVlasov`](@ref) or [`PoincareGeneratingVlasov`](@ref) with `order = 2`, as
the 1D1V method does on the `d`-dimensional Fourier field of the ansatz's modes. The result has
the fields of the 1D1V result, with `positions` and `velocities` as `d × N` matrices and
`momentum` a `d × (nsteps + 1)` matrix whose column `n` is `Σ w v` at `times[n]`. A step that does
not converge warns with `on_failure = :warn`, the default, and throws an `ErrorException` with
`on_failure = :error`, as in the 1D1V method.

Besides the refusals of the 1D1V method, an `ArgumentError` refuses, before sampling, a 2D problem
with `B0 != 0`, `PoincareGeneratingVlasov(order = 4)`, an ansatz with `nmodes`, and modes whose
length is not `d`; after sampling, it refuses sampled positions or velocities that are not
`d × N` matrices for `N ≥ 1` weights. No method pairs [`Type2GeneratingVlasov`](@ref) with these
problems.
"""
function integrate(problem::_LowVlasovMultiD,
        method::SpaceTimeGalerkin{<:GeneratingFunctionVlasovAnsatz,
            <:Union{ComposedFlowMapVlasov, PoincareGeneratingVlasov}};
        on_failure = :warn)
    return _integrate_genfun(problem, ansatz(method), coupling(method); on_failure)
end

# `particle_iterations` caps the Newton steps of each implicit particle solve; a test lowers it to
# reach the unconverged branch. `field_solve` is the solve of the slab coefficients, called as
# `GeometricSolvers.solve` is; a test passes a wrapper of it to read the options of each solve and
# to set the field that it returns, or the iteration count or the code of its status.
function _integrate_genfun(
        problem::Union{LowVlasovProblem{T}, _LowVlasovMultiD{T}},
        a::GeneratingFunctionVlasovAnsatz,
        c::_GenFunCoupling, particle_iterations::Int = _PARTICLE_ITERATIONS,
        field_solve::F = GeometricSolvers.solve; on_failure = :warn) where {T, F}
    check_on_failure(on_failure)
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
    _check_genfun_problem(problem, c)
    field = _genfun_field(problem, a)
    K2 = 2 * _nmodes(field)

    X, V, w = _genfun_particles(problem, sample_particles(a.sampler, problem), a.sampler)
    (all(isfinite, X) && all(isfinite, V) && all(isfinite, w)) || throw(ArgumentError(
        "sample_particles of $(nameof(typeof(a.sampler))) returns a particle that is not " *
        "finite in $T"))

    times = Vector{T}(undef, nsteps + 1)
    electric_energy = Vector{T}(undef, nsteps + 1)
    kinetic_energy = Vector{T}(undef, nsteps + 1)
    total_energy = Vector{T}(undef, nsteps + 1)
    momentum = _momentum_history(V, nsteps + 1)
    gauss_residual = Vector{T}(undef, nsteps + 1)
    coefficients = Matrix{T}(undef, K2, nsteps)
    guess = zeros(T, K2)
    pm = zeros(T, K2)

    ep = _poisson!(guess, field, X, w)
    ek = _genfun_kinetic_and_momentum!(momentum, 1, w, V)
    times[1] = t0
    electric_energy[1] = ep
    kinetic_energy[1] = ek
    total_energy[1] = ek + ep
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
        copyto!(view(coefficients, :, step), θ)

        fill!(pm, zero(T))
        missed_stops = 0
        for p in eachindex(w)
            x = _particle(X, p, field)
            x1, v1, dm, caustic, particle_converged = _particle_step(
                c, field, θ, x, _particle(V, p, field), h, particle_iterations)
            _regular_step(c, caustic) || throw(ArgumentError(
                "the Type-2 step of timestep $h at x = $x has a singular or non-finite " *
                "Jacobian, 1 + (h²/2) φ''(x) = $caustic; lower the timestep"))
            _accumulate_modes!(pm, field, x, w[p], dm)
            min_caustic = min(min_caustic, caustic)
            missed_stops += !particle_converged
            _store_particle!(X, V, p, x1, v1, field)
        end
        _modes_to_coefficients!(pm, field)
        g = zero(T)
        for i in eachindex(pm, θ)
            g = max(g, abs(θ[i] - pm[i]))
        end

        ep = _poisson!(guess, field, X, w)
        ek = _genfun_kinetic_and_momentum!(momentum, step + 1, w, V)
        (all(isfinite, X) && all(isfinite, V) && all(isfinite, θ) && isfinite(ep) &&
         isfinite(ek)) || throw(ArgumentError(
            "step $step of timestep $h leaves a non-finite state; lower the timestep"))
        step_conv = status.code === GeometricSolvers.SUCCESS && iszero(missed_stops)
        all_converged &= step_conv
        step_conv || report_unconverged(on_failure, step,
            "field residual $g after $(status.iterations) iterations with status " *
            "$(status.code); $missed_stops of $(length(w)) particle solves miss their stop.")
        times[step + 1] = t0 + convert(T, step) * h
        electric_energy[step + 1] = ep
        kinetic_energy[step + 1] = ek
        total_energy[step + 1] = ek + ep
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
