# First-order multisymplectic box integrators on periodic `MultisymplecticPDEProblem`:
# 1. `BoxScheme()` dispatch via the non-singular `im(K)`/`im(L)` cell-face Preissmann formulation
#    (`N * (n + r_L)` unknowns, order 2, no periodic even-`N` checkerboard nullspace).
# 2. `EulerBoxScheme` (Moore & Reich 2003, doi:10.1016/S0167-739X(02)00166-8) via nilpotent
#    skew-symmetric splitting `K = K_+ - K_+^T`, `L = L_+ - L_+^T` with `K_+^2 = 0`, `L_+^2 = 0`
#    (`N * n` unknowns, order 1).
# 3. Exact linearised tangent propagators and cellwise discrete multisymplectic 2-form residuals
#    for both schemes in native precision `T` (`Float64`, `Float32`, `BigFloat`).

# ---- Shared validation and helpers -------------------------------------------

function _check_ms_periodic(problem::MultisymplecticPDEProblem, label::AbstractString)
    is_periodic(problem) || throw(ArgumentError(
        "$label on MultisymplecticPDEProblem requires bc === :periodic, got :$(spatial_bc(problem))"))
    return nothing
end

function _ms_box_subspaces(problem::MultisymplecticPDEProblem{T},
        label::AbstractString) where {T <: AbstractFloat}
    _check_ms_periodic(problem, label)
    Q_K = image_basis(problem.K)
    r_K = size(Q_K, 2)
    r_K ≥ 1 || throw(ArgumentError(
        "$label on MultisymplecticPDEProblem requires a nonzero time structure matrix K (got rank 0)"))
    Q_L = image_basis(problem.L)
    K_raw = transpose(Q_K) * problem.K * Q_K
    K_tilde = (K_raw .- transpose(K_raw)) ./ T(2)
    L_raw = transpose(Q_L) * problem.L * Q_L
    L_tilde = (L_raw .- transpose(L_raw)) ./ T(2)
    return Q_K, Q_L, K_tilde, L_tilde
end

# Power-of-two shift exponent `e` such that `ldexp(maxabs, e) ∈ [1/2, 1)` (clamped to the
# representable finite exponent range of `T`, including `BigFloat`). Returns `(0, true)` when
# every entry is zero.
function _ms_pow2_shift(::Type{T}, arrs...) where {T <: AbstractFloat}
    maxabs = zero(T)
    for arr in arrs
        for x in arr
            ax = abs(x)
            if ax > maxabs
                maxabs = ax
            end
        end
    end
    iszero(maxabs) && return 0, true
    max_exp = exponent(prevfloat(T(Inf)))
    exp_shift = clamp(-exponent(maxabs), -max_exp, max_exp)
    return exp_shift, false
end

# Power-of-two rescaling factor for a matrix `M` so `scale * M` has largest absolute entry in
# `[1/2, 1)`, avoiding overflow and underflow in squares and Frobenius norms.
function _ms_pow2_scale(::Type{T}, M::AbstractMatrix{T}) where {T <: AbstractFloat}
    exp_shift, is_zero = _ms_pow2_shift(T, M)
    is_zero && return zero(T)
    return ldexp(one(T), exp_shift)
end

# Unscale a bilinear quantity computed on tangents shifted by `2^e1` and `2^e2`, avoiding
# intermediate overflow when opposing shifts cancel or sequential shifts stay finite.
@inline function _ms_unscale_pair(val::T, e1::Int, e2::Int) where {T <: AbstractFloat}
    iszero(val) && return zero(T)
    if (e1 ≥ 0) == (e2 ≥ 0)
        return ldexp(ldexp(val, -e1), -e2)
    end
    return ldexp(val, -(e1 + e2))
end

function _ms_scale_vec(::Type{T}, v::AbstractVector{T}) where {T <: AbstractFloat}
    e, is_zero = _ms_pow2_shift(T, v)
    is_zero && return zeros(T, length(v)), 0, true
    s = ldexp(one(T), e)
    out = Vector{T}(undef, length(v))
    for i in eachindex(v)
        out[i] = v[i] * s
    end
    return out, e, false
end

function _ms_scale_pair(::Type{T}, v0::AbstractVector{T},
        v1::AbstractVector{T}) where {T <: AbstractFloat}
    e, is_zero = _ms_pow2_shift(T, v0, v1)
    if is_zero
        return zeros(T, length(v0)), zeros(T, length(v1)), 0, true
    end
    s = ldexp(one(T), e)
    o0 = Vector{T}(undef, length(v0))
    o1 = Vector{T}(undef, length(v1))
    for i in eachindex(v0)
        o0[i] = v0[i] * s
        o1[i] = v1[i] * s
    end
    return o0, o1, e, false
end

function _ms_step_inverses(problem::MultisymplecticPDEProblem{T},
        label::AbstractString; need_two_inv_dt::Bool = false) where {T <: AbstractFloat}
    N = length(xgrid(problem))
    xsp = xspan(problem)
    dt = timestep(problem)
    dx = (xsp[2] - xsp[1]) / T(N)
    inv_dt = one(T) / dt
    two_inv_dt = need_two_inv_dt ? T(2) / dt : inv_dt
    inv_dx = one(T) / dx
    isfinite(inv_dt) || throw(ArgumentError(
        "$label: 1 / timestep(problem) is not finite in $T (timestep = $dt)"))
    (!need_two_inv_dt || isfinite(two_inv_dt)) || throw(ArgumentError(
        "$label: 2 / timestep(problem) is not finite in $T (timestep = $dt)"))
    isfinite(inv_dx) || throw(ArgumentError(
        "$label: 1 / Δx is not finite in $T (Δx = $dx)"))
    return inv_dt, two_inv_dt, inv_dx
end

@inline function _subtract_ms_forcing!(b::AbstractVector{ST}, off::Int,
        fval, n::Int) where {ST}
    if fval isa AbstractArray
        Base.require_one_based_indexing(fval)
    elseif !(fval isa Tuple)
        if fval isa Number || !(applicable(length, fval) && applicable(getindex, fval, 1))
            throw(ArgumentError(
                "residual!: forcing must return an indexable collection of length $n, got $(typeof(fval))"))
        end
    end
    length(fval) == n || throw(DimensionMismatch(
        "residual!: forcing returned length $(length(fval)), expected $n"))
    for i in 1:n
        fi = fval[i]
        fi isa Bool && throw(ArgumentError(
            "residual!: forcing must not return Bool entries"))
        fi isa Dual && throw(ArgumentError(
            "residual!: forcing must not return Dual entries"))
        fi isa Real || throw(ArgumentError(
            "residual!: forcing must return real numeric entries, got $(typeof(fi))"))
        val = convert(ST, fi)
        isfinite(val) || throw(ArgumentError(
            "residual!: forcing must return finite entries"))
    end
    for i in 1:n
        fi = fval[i]
        b[off + i] -= convert(ST, fi)
    end
    return nothing
end

# ---- BoxScheme on MultisymplecticPDEProblem ----------------------------------

"""
    MultisymplecticBoxCache{ST, T} <: IntegratorCache{ST}

Cache of the Preissmann [`BoxScheme`](@ref) dispatched on a periodic
[`MultisymplecticPDEProblem`](@ref) in the non-singular `im(K)`/`im(L)` cell-face formulation.

For `N = length(xgrid(problem))` cells of width `Δx = (xspan[2] - xspan[1]) / N`, orthonormal bases
`Q_K = image_basis(K)` (`n × r_K`) and `Q_L = image_basis(L)` (`n × r_L`), and reduced skew
matrices `K̃ = Q_Kᵀ K Q_K` and `L̃ = Q_Lᵀ L Q_L`, one step solves the `N * (n + r_L)` nonlinear
system for cell-interleaved `(Z_j ∈ ℝⁿ, b_j ∈ ℝ^{r_L})`:

```math
\\frac{2}{\\Delta t} Q_K \\tilde{K} (Q_K^\\top Z_j - a_j^n)
+ \\frac{1}{\\Delta x} Q_L \\tilde{L} (b_{j+1} - b_j)
- \\nabla S(Z_j) - f(t^{n+1/2}, x_j) = 0,
\\qquad
\\tfrac{1}{2}(b_j + b_{j+1}) - Q_L^\\top Z_j = 0,
```

with cyclic wrap `b_{N+1} = b_1`, followed by the time-face update
`a_j^{n+1} = 2 Q_Kᵀ Z_j - a_j^n` and
`z_j^{n+1} = Q_K a_j^{n+1} + (I - Q_K Q_Kᵀ)(2 Z_j - z_j^n)`.

On even `N ≥ 2`, the step Jacobian stays non-singular while the alternating sum of the face
continuity equations enforces `∑_{j=1}^N (-1)^j Q_Lᵀ Z_j = 0` (the exact `k Δx = π` Preissmann
pole). Resolved modes (`|k| < N / 2`, or initial data with zero Nyquist projection in
`im(K) ∩ im(L)`) advance without distortion, whereas initial data with a nonzero Nyquist mode in
`im(K) ∩ im(L)` excite the exact defective `2 × 2` Jordan block `[-1 0; -4 c_p / Δt -1]` with
linear secular growth `4 m c_p |P_nyq(u⁰)| / Δt` in the canonical momentum.
"""
mutable struct MultisymplecticBoxCache{ST, T} <: IntegratorCache{ST}
    z::Matrix{ST}
    a::Matrix{ST}
    x::Vector{ST}
    Q_K::Matrix{ST}
    Q_L::Matrix{ST}
    K_tilde::Matrix{ST}
    L_tilde::Matrix{ST}
    QK_Ktilde::Matrix{ST}
    QL_Ltilde::Matrix{ST}
    Z_buf::Vector{ST}
    grad_buf::Vector{ST}
    f_neg::Vector{ST}
    a_diff::Vector{ST}
    b_diff::Vector{ST}
    z_new::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    grid::Vector{T}
    N::Int
    n::Int
    r_K::Int
    r_L::Int
    two_inv_dt::ST
    inv_dx::ST
end

function Cache{ST}(problem::MultisymplecticPDEProblem{T}, ::BoxScheme; kwargs...) where {
        ST, T}
    Q_K_T, Q_L_T, K_tilde_T, L_tilde_T = _ms_box_subspaces(problem, "BoxScheme")
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    r_K = size(Q_K_T, 2)
    r_L = size(Q_L_T, 2)
    nunk = N * (n + r_L)
    nscratch = ST === T ? nunk : 0
    QK_Kt_T = Q_K_T * K_tilde_T
    QL_Lt_T = Q_L_T * L_tilde_T
    _, two_inv_dt_T, inv_dx_T = _ms_step_inverses(
        problem, "BoxScheme"; need_two_inv_dt = true)
    two_inv_dt = convert(ST, two_inv_dt_T)
    inv_dx = convert(ST, inv_dx_T)
    return MultisymplecticBoxCache{ST, T}(
        zeros(ST, N, n),
        zeros(ST, r_K, N),
        zeros(ST, nunk),
        convert(Matrix{ST}, Q_K_T),
        convert(Matrix{ST}, Q_L_T),
        convert(Matrix{ST}, K_tilde_T),
        convert(Matrix{ST}, L_tilde_T),
        convert(Matrix{ST}, QK_Kt_T),
        convert(Matrix{ST}, QL_Lt_T),
        zeros(ST, n),
        zeros(ST, n),
        problem.forcing === nothing ? ST[] : zeros(ST, N * n),
        zeros(ST, r_K),
        zeros(ST, r_L),
        zeros(ST, n),
        zeros(ST, nscratch),
        ST[],
        ST[],
        Int[],
        ST[],
        ST[],
        ST[],
        Bool[],
        0,
        grid,
        N,
        n,
        r_K,
        r_L,
        two_inv_dt,
        inv_dx)
end

function CacheType(ST, ::MultisymplecticPDEProblem{T}, ::BoxScheme) where {T}
    return MultisymplecticBoxCache{ST, T}
end

function _ms_read_initial_level!(c::MultisymplecticBoxCache{ST}, sol) where {ST}
    N, n, r_K = c.N, c.n, c.r_K
    Q_K = c.Q_K
    z = c.z
    a = c.a
    sz = sol.z
    for i in 1:n, j in 1:N

        z[j, i] = sz[(i - 1) * N + j]
    end
    for j in 1:N
        for m in 1:r_K
            acc = zero(ST)
            for i in 1:n
                acc += Q_K[i, m] * z[j, i]
            end
            a[m, j] = acc
        end
    end
    return nothing
end

function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:BoxScheme, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _ms_read_initial_level!(c, sol)
    N, n, r_L = c.N, c.n, c.r_L
    bs = n + r_L
    Q_L = c.Q_L
    z = c.z
    x = c.x
    T = eltype(x)
    for j in 1:N
        off = (j - 1) * bs
        for i in 1:n
            x[off + i] = z[j, i]
        end
        for m in 1:r_L
            acc = zero(T)
            for i in 1:n
                acc += Q_L[i, m] * z[j, i]
            end
            x[off + n + m] = acc
        end
    end
    return nothing
end

function _ms_box_residual!(b::AbstractVector{ST}, x::AbstractVector{ST},
        c::MultisymplecticBoxCache{ST, T}, problem::MultisymplecticPDEProblem{T},
        sol) where {ST, T}
    mightalias(b, x) && throw(ArgumentError(
        "residual!: output vector b must not alias input vector x"))
    N, n, r_K, r_L = c.N, c.n, c.r_K, c.r_L
    bs = n + r_L
    Q_K = c.Q_K
    Q_L = c.Q_L
    QK_Kt = c.QK_Ktilde
    QL_Lt = c.QL_Ltilde
    a = c.a
    Z_buf = c.Z_buf
    grad_buf = c.grad_buf
    a_diff = c.a_diff
    b_diff = c.b_diff
    two_inv_dt = c.two_inv_dt
    inv_dx = c.inv_dx
    half = inv(ST(2))
    grid = c.grid
    H = problem.hamiltonian
    params = problem.params
    if problem.forcing !== nothing && sol === nothing
        throw(ArgumentError(
            "residual!: forced MultisymplecticPDEProblem requires a solution state carrying sol.t"))
    end
    tc = problem.forcing === nothing ? zero(T) :
         first(sol.t) - timestep(problem) / 2

    # Pass 0: validate and evaluate forcing at every cell before any write to `b`.
    f_neg = c.f_neg
    if problem.forcing !== nothing
        fill!(f_neg, zero(ST))
        for j in 1:N
            fval = problem.forcing(tc, grid[j], params)
            _subtract_ms_forcing!(f_neg, (j - 1) * n, fval, n)
        end
    end

    for j in 1:N
        off = (j - 1) * bs
        j_next = j == N ? 1 : j + 1
        off_next = (j_next - 1) * bs

        for i in 1:n
            Z_buf[i] = x[off + i]
        end

        cell_params = point_parameters(params, grid[j])
        gradient_S!(grad_buf, H, Z_buf, cell_params)

        # a_diff = Q_K^T Z_j - a_j^n
        for m in 1:r_K
            acc = zero(ST)
            for i in 1:n
                acc += Q_K[i, m] * Z_buf[i]
            end
            a_diff[m] = acc - a[m, j]
        end

        # b_diff = b_{j+1} - b_j
        for m in 1:r_L
            b_diff[m] = x[off_next + n + m] - x[off + n + m]
        end

        # Cell PDE rows: (2/Δt) Q_K K̃ (Q_K^T Z_j - a_j^n) + (1/Δx) Q_L L̃ (b_{j+1} - b_j) - ∇S(Z_j) - f
        f_off = (j - 1) * n
        for i in 1:n
            t_term = zero(ST)
            for m in 1:r_K
                t_term += QK_Kt[i, m] * a_diff[m]
            end
            s_term = zero(ST)
            for m in 1:r_L
                s_term += QL_Lt[i, m] * b_diff[m]
            end
            val = two_inv_dt * t_term + inv_dx * s_term - grad_buf[i]
            if problem.forcing !== nothing
                val += f_neg[f_off + i]
            end
            b[off + i] = val
        end

        # Spatial face continuity rows: ½(b_j + b_{j+1}) - Q_L^T Z_j = 0
        for m in 1:r_L
            q_z = zero(ST)
            for i in 1:n
                q_z += Q_L[i, m] * Z_buf[i]
            end
            b[off + n + m] = half * (x[off + n + m] + x[off_next + n + m]) - q_z
        end
    end
    return nothing
end

function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:BoxScheme, <:MultisymplecticPDEProblem}) where {ST}
    data = cache(int)
    c = cache(int, ST)
    if c !== data
        copyto!(c.z, data.z)
        copyto!(c.a, data.a)
    end
    _ms_box_residual!(b, x, c, problem(int), sol)
    return nothing
end

function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:BoxScheme, <:MultisymplecticPDEProblem}) where {ST}
    c = cache(int, ST)
    N, n, r_K, r_L = c.N, c.n, c.r_K, c.r_L
    bs = n + r_L
    Q_K = c.Q_K
    a = c.a
    z = c.z
    a_new = c.a_diff
    z_new = c.z_new
    two = ST(2)
    sz = sol.z

    for j in 1:N
        off = (j - 1) * bs
        # a_j^{n+1} = 2 Q_K^T Z_j - a_j^n
        for m in 1:r_K
            qz = zero(ST)
            for i in 1:n
                qz += Q_K[i, m] * x[off + i]
            end
            a_new[m] = two * qz - a[m, j]
        end
        # w = 2 Z_j - z_j^n
        for i in 1:n
            z_new[i] = two * x[off + i] - z[j, i]
        end
        # z_j^{n+1} = Q_K a_j^{n+1} + (I - Q_K Q_K^T)(2 Z_j - z_j^n)
        #           = w + Q_K (a_j^{n+1} - Q_K^T w)
        for m in 1:r_K
            qw = zero(ST)
            for i in 1:n
                qw += Q_K[i, m] * z_new[i]
            end
            delta_m = a_new[m] - qw
            for i in 1:n
                z_new[i] += Q_K[i, m] * delta_m
            end
        end
        for m in 1:r_K
            a[m, j] = a_new[m]
        end
        for i in 1:n
            z[j, i] = z_new[i]
            sz[(i - 1) * N + j] = z_new[i]
        end
    end
    c.steps += 1
    return nothing
end

# ---- EulerBoxScheme on MultisymplecticPDEProblem -----------------------------

function _copy_validated_splitting_arg(M, name::AbstractString;
        label::AbstractString = "EulerBoxScheme")
    M === nothing && return nothing
    M isa AbstractMatrix || throw(ArgumentError(
        "$label: $name must be a square real matrix or nothing, got $(typeof(M))"))
    Base.require_one_based_indexing(M)
    m, n = size(M)
    m == n || throw(DimensionMismatch(
        "$label: $name must be square, got size $(size(M))"))
    m ≥ 1 || throw(ArgumentError(
        "$label: $name must be non-empty"))
    isconcretetype(eltype(M)) || throw(ArgumentError(
        "$label: $name must have a concrete real element type, got $(eltype(M))"))
    R = _audit_raw_eltype(label, M)
    R <: Dual && throw(ArgumentError(
        "$label: $name must not contain Dual entries, got $R"))
    out = Matrix{R}(undef, m, n)
    for j in 1:n, i in 1:m

        val = convert(R, M[i, j])
        isfinite(val) || throw(ArgumentError(
            "$label: $name must contain only finite entries"))
        out[i, j] = val
    end
    return out
end

"""
    EulerBoxScheme(; K_plus = nothing, L_plus = nothing) <: SpaceTimeMethod

First-order multisymplectic Euler box scheme of Moore & Reich (2003,
doi:10.1016/S0167-739X(02)00166-8) for periodic [`MultisymplecticPDEProblem`](@ref) problems.

Splits each skew-symmetric structure matrix as `K = K₊ - K₊ᵀ` (`K₋ = -K₊ᵀ`) and `L = L₊ - L₊ᵀ`
(`L₋ = -L₊ᵀ`) with `K₊² = 0` and `L₊² = 0`. When `K_plus` or `L_plus` is `nothing`, the cache
builds a nilpotent splitting automatically in the problem's native floating-point type `T`, taking
`UpperTriangular(M)` whenever `UpperTriangular(M)^2 ≈ 0` and an exact orthogonal Darboux splitting
otherwise. Caller-supplied matrices are validated and copied on construction.

With `V_+ = image_basis(K₊ᵀ)` and cell state `Z_j = z_j^{n+1} + V_+ (V_+ᵀ (z_j^n - z_j^{n+1}))`,
each step solves the `N * n` nonlinear system for `z_j^{n+1} ∈ ℝⁿ` (`j = 1:N`, cyclic wrap):

```math
K_+ \\frac{z_j^{n+1} - z_j^n}{\\Delta t}
+ K_- \\frac{Z_j - z_j^n}{\\Delta t}
+ L_+ \\frac{Z_{j+1} - Z_j}{\\Delta x}
+ L_- \\frac{Z_j - Z_{j-1}}{\\Delta x}
= \\nabla S(Z_j) + f(t^{n+1/2}, x_j).
```
"""
struct EulerBoxScheme{KP, LP} <: SpaceTimeMethod
    K_plus::KP
    L_plus::LP
    function EulerBoxScheme(K_plus, L_plus)
        kp = _copy_validated_splitting_arg(K_plus, "K_plus")
        lp = _copy_validated_splitting_arg(L_plus, "L_plus")
        return new{typeof(kp), typeof(lp)}(kp, lp)
    end
end

function EulerBoxScheme(; K_plus = nothing, L_plus = nothing)
    return EulerBoxScheme(K_plus, L_plus)
end

function Base.:(==)(a::EulerBoxScheme, b::EulerBoxScheme)
    return a.K_plus == b.K_plus && a.L_plus == b.L_plus
end

function Base.hash(m::EulerBoxScheme, h::UInt)
    hash(m.K_plus, hash(m.L_plus, hash(:EulerBoxScheme, h)))
end

function default_solver(::EulerBoxScheme)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

newton_cut(::EulerBoxScheme, ::Type) = nothing

# Real Schur Darboux splitting for LAPACK float types (`Float32`, `Float64`):
# decomposes skew-symmetric `A = Z * S * Z^T` into 2×2 skew blocks `[0 σ; -σ 0]` and 1×1 zero
# blocks, sets `S_+` to `[0 σ; 0 0]` on each 2×2 block, and returns `Z * S_+ * Z^T`.
function _darboux_nilpotent_splitting(::Type{T}, A::Matrix{T}) where {T <: Union{
        Float32, Float64}}
    n = size(A, 1)
    F = schur(A)
    S = F.T
    Z = F.Z
    S_plus = zeros(T, n, n)
    tol = eps(T) * norm(A)
    i = 1
    while i ≤ n
        if i < n && abs(S[i + 1, i]) > tol
            σ = (S[i, i + 1] - S[i + 1, i]) / T(2)
            S_plus[i, i + 1] = σ
            i += 2
        else
            i += 1
        end
    end
    return Z * S_plus * transpose(Z)
end

# Exact finite-step Householder skew-tridiagonalization + odd/even bipartite splitting for generic
# `AbstractFloat` (e.g. `BigFloat`): reduces `A = Q * Tr * Q^T` with `Tr` skew-tridiagonal, then
# puts all `(odd, even)` entries into `Tr_+`, satisfying `Tr_+ - Tr_+^T = Tr` and `Tr_+^2 = 0`
# identically.
function _darboux_nilpotent_splitting(::Type{T}, A::Matrix{T}) where {T <: AbstractFloat}
    n = size(A, 1)
    Tr = copy(A)
    Q = Matrix{T}(I, n, n)
    v = zeros(T, n)
    w = zeros(T, n)
    for k in 1:(n - 2)
        col_norm = zero(T)
        for i in (k + 1):n
            col_norm = hypot(col_norm, Tr[i, k])
        end
        iszero(col_norm) && continue
        t1 = Tr[k + 1, k] / col_norm
        fill!(v, zero(T))
        v[k + 1] = t1 ≥ zero(T) ? t1 + one(T) : t1 - one(T)
        for i in (k + 2):n
            v[i] = Tr[i, k] / col_norm
        end
        vnorm2 = zero(T)
        for i in (k + 1):n
            vnorm2 += v[i]^2
        end
        iszero(vnorm2) && continue
        beta = T(2) / vnorm2
        # Left update: Tr <- (I - beta v v^T) Tr
        for j in 1:n
            dot_vj = zero(T)
            for i in (k + 1):n
                dot_vj += v[i] * Tr[i, j]
            end
            s = beta * dot_vj
            for i in (k + 1):n
                Tr[i, j] -= s * v[i]
            end
        end
        # Right update: Tr <- Tr (I - beta v v^T)
        for i in 1:n
            dot_iv = zero(T)
            for j in (k + 1):n
                dot_iv += Tr[i, j] * v[j]
            end
            w[i] = beta * dot_iv
        end
        for j in (k + 1):n, i in 1:n

            Tr[i, j] -= w[i] * v[j]
        end
        # Enforce exact skew-symmetry on active submatrix
        for j in 1:n
            Tr[j, j] = zero(T)
            for i in (j + 1):n
                avg = (Tr[i, j] - Tr[j, i]) / T(2)
                Tr[i, j] = avg
                Tr[j, i] = -avg
            end
        end
        # Accumulate Q <- Q (I - beta v v^T)
        for i in 1:n
            dot_iv = zero(T)
            for j in (k + 1):n
                dot_iv += Q[i, j] * v[j]
            end
            w[i] = beta * dot_iv
        end
        for j in (k + 1):n, i in 1:n

            Q[i, j] -= w[i] * v[j]
        end
    end
    # Bipartite odd-row, even-col extraction of tridiagonal skew matrix `Tr`
    Tr_plus = zeros(T, n, n)
    for i in 1:(n - 1)
        if isodd(i)
            Tr_plus[i, i + 1] = Tr[i, i + 1]
        else
            Tr_plus[i + 1, i] = Tr[i + 1, i]
        end
    end
    return Q * Tr_plus * transpose(Q)
end

function _auto_nilpotent_splitting(::Type{T}, M::Matrix{T}) where {T <: AbstractFloat}
    n = size(M, 1)
    scale = _ms_pow2_scale(T, M)
    iszero(scale) && return zeros(T, n, n)
    M_s = scale .* M
    U_s = Matrix{T}(UpperTriangular(M_s))
    for i in 1:n
        U_s[i, i] = zero(T)
    end
    norm_Ms = norm(M_s)
    if norm(U_s * U_s) ≤ T(64) * eps(T) * norm_Ms^2
        return U_s ./ scale
    end
    Mp_s = _darboux_nilpotent_splitting(T, M_s)
    return Mp_s ./ scale
end

function _validate_and_convert_splitting(::Type{T}, M_plus, M::Matrix{T},
        name::AbstractString, mat_name::AbstractString;
        label::AbstractString = "EulerBoxScheme") where {T <: AbstractFloat}
    n = size(M, 1)
    M_plus === nothing && return _auto_nilpotent_splitting(T, M)
    size(M_plus) == (n, n) || throw(DimensionMismatch(
        "$label: $name has size $(size(M_plus)), expected ($n, $n)"))
    Mp = Matrix{T}(undef, n, n)
    for j in 1:n, i in 1:n

        val = convert(T, M_plus[i, j])
        isfinite(val) || throw(ArgumentError(
            "$label: $name entry ($i, $j) is not finite in $T"))
        Mp[i, j] = val
    end
    scale_M = _ms_pow2_scale(T, M)
    scale_Mp = _ms_pow2_scale(T, Mp)
    scale = iszero(scale_M) ? scale_Mp :
            (iszero(scale_Mp) ? scale_M : min(scale_M, scale_Mp))
    if !iszero(scale)
        Mp_s = scale .* Mp
        M_s = scale .* M
        diff_norm = norm(Mp_s - transpose(Mp_s) - M_s)
        ref_norm = max(norm(M_s), norm(Mp_s))
        diff_norm ≤ T(64) * eps(T) * ref_norm || throw(ArgumentError(
            "$label: $name must satisfy $name - $(name)ᵀ ≈ $mat_name " *
            "(relative mismatch $(diff_norm / ref_norm))"))
        nilp_norm = norm(Mp_s * Mp_s)
        norm_Mps = norm(Mp_s)
        nilp_norm ≤ T(64) * eps(T) * norm_Mps^2 || throw(ArgumentError(
            "$label: $name must satisfy $(name)² ≈ 0 " *
            "(relative mismatch $(nilp_norm / norm_Mps^2))"))
    end
    return Mp
end

function _resolve_euler_splittings(problem::MultisymplecticPDEProblem{T},
        method::EulerBoxScheme, label::AbstractString) where {T <: AbstractFloat}
    _check_ms_periodic(problem, label)
    size(image_basis(problem.K), 2) ≥ 1 || throw(ArgumentError(
        "$label on MultisymplecticPDEProblem requires a nonzero time structure matrix K (got rank 0)"))
    K_plus = _validate_and_convert_splitting(T, method.K_plus, problem.K, "K_plus", "K")
    L_plus = _validate_and_convert_splitting(T, method.L_plus, problem.L, "L_plus", "L")
    K_minus = Matrix{T}(-transpose(K_plus))
    L_minus = Matrix{T}(-transpose(L_plus))
    V_plus = image_basis(Matrix{T}(transpose(K_plus)))
    return K_plus, K_minus, L_plus, L_minus, V_plus
end

"""
    EulerBoxCache{ST, T} <: IntegratorCache{ST}

Cache of [`EulerBoxScheme`](@ref) on a periodic [`MultisymplecticPDEProblem`](@ref), storing the
validated nilpotent splitting matrices `(K_plus, K_minus, L_plus, L_minus)`, the projection basis
`V_plus = image_basis(K_plusᵀ)`, the current level `z`, cell states `Z`, solver unknowns `x`,
preallocated residual scratch buffers, and per-step solve statistics.
"""
mutable struct EulerBoxCache{ST, T} <: IntegratorCache{ST}
    z::Matrix{ST}
    Z::Matrix{ST}
    x::Vector{ST}
    K_plus::Matrix{ST}
    K_minus::Matrix{ST}
    L_plus::Matrix{ST}
    L_minus::Matrix{ST}
    V_plus::Matrix{ST}
    Z_buf::Vector{ST}
    grad_buf::Vector{ST}
    f_neg::Vector{ST}
    diff_buf::Vector{ST}
    vp_buf::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    grid::Vector{T}
    N::Int
    n::Int
    r_Vp::Int
    inv_dt::ST
    inv_dx::ST
end

function Cache{ST}(problem::MultisymplecticPDEProblem{T}, method::EulerBoxScheme;
        kwargs...) where {ST, T}
    Kp_T, Km_T, Lp_T, Lm_T, Vp_T = _resolve_euler_splittings(
        problem, method, "EulerBoxScheme")
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    r_Vp = size(Vp_T, 2)
    nunk = N * n
    nscratch = ST === T ? nunk : 0
    inv_dt_T, _, inv_dx_T = _ms_step_inverses(problem, "EulerBoxScheme")
    inv_dt = convert(ST, inv_dt_T)
    inv_dx = convert(ST, inv_dx_T)
    return EulerBoxCache{ST, T}(
        zeros(ST, N, n),
        zeros(ST, N, n),
        zeros(ST, nunk),
        convert(Matrix{ST}, Kp_T),
        convert(Matrix{ST}, Km_T),
        convert(Matrix{ST}, Lp_T),
        convert(Matrix{ST}, Lm_T),
        convert(Matrix{ST}, Vp_T),
        zeros(ST, n),
        zeros(ST, n),
        problem.forcing === nothing ? ST[] : zeros(ST, N * n),
        zeros(ST, n),
        zeros(ST, r_Vp),
        zeros(ST, nscratch),
        ST[],
        ST[],
        Int[],
        ST[],
        ST[],
        ST[],
        Bool[],
        0,
        grid,
        N,
        n,
        r_Vp,
        inv_dt,
        inv_dx)
end

function CacheType(ST, ::MultisymplecticPDEProblem{T}, ::EulerBoxScheme) where {T}
    return EulerBoxCache{ST, T}
end

const _MSBoxCache{ST, T} = Union{MultisymplecticBoxCache{ST, T}, EulerBoxCache{ST, T}}

function _residual_scratch(c::_MSBoxCache{T}, x::AbstractVector{T}) where {T}
    return resize!(c.residual_scratch, length(x))
end

nlsolution(c::_MSBoxCache) = c.x

function Base.show(io::IO, c::_MSBoxCache{ST}) where {ST}
    print(io, "$(nameof(typeof(c))){$ST} with $(length(c.x)) unknowns")
end

function reset!(c::_MSBoxCache)
    c.steps = 0
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.bounds)
    empty!(c.converged)
    return nothing
end

function solve_stats(c::_MSBoxCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
end

top_trace(c::_MSBoxCache) = (z = vec(c.z),)

function _ms_read_initial_level!(c::EulerBoxCache, sol)
    N, n = c.N, c.n
    z = c.z
    sz = sol.z
    for i in 1:n, j in 1:N

        z[j, i] = sz[(i - 1) * N + j]
    end
    return nothing
end

function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:EulerBoxScheme, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _ms_read_initial_level!(c, sol)
    N, n = c.N, c.n
    z = c.z
    x = c.x
    for j in 1:N
        off = (j - 1) * n
        for i in 1:n
            x[off + i] = z[j, i]
        end
    end
    return nothing
end

function _euler_box_residual!(b::AbstractVector{ST}, x::AbstractVector{ST},
        c::EulerBoxCache{ST, T}, problem::MultisymplecticPDEProblem{T},
        sol) where {ST, T}
    mightalias(b, x) && throw(ArgumentError(
        "residual!: output vector b must not alias input vector x"))
    N, n, r_Vp = c.N, c.n, c.r_Vp
    z = c.z
    Z = c.Z
    Kp = c.K_plus
    Km = c.K_minus
    Lp = c.L_plus
    Lm = c.L_minus
    Vp = c.V_plus
    Z_buf = c.Z_buf
    grad_buf = c.grad_buf
    diff_buf = c.diff_buf
    vp_buf = c.vp_buf
    inv_dt = c.inv_dt
    inv_dx = c.inv_dx
    grid = c.grid
    H = problem.hamiltonian
    params = problem.params
    if problem.forcing !== nothing && sol === nothing
        throw(ArgumentError(
            "residual!: forced MultisymplecticPDEProblem requires a solution state carrying sol.t"))
    end
    tc = problem.forcing === nothing ? zero(T) :
         first(sol.t) - timestep(problem) / 2

    # Pass 0: validate and evaluate forcing at every cell before any write to `b`.
    f_neg = c.f_neg
    if problem.forcing !== nothing
        fill!(f_neg, zero(ST))
        for j in 1:N
            fval = problem.forcing(tc, grid[j], params)
            _subtract_ms_forcing!(f_neg, (j - 1) * n, fval, n)
        end
    end

    # Pass 1: assemble cell states Z_j = z_j^{n+1} + V_+ (V_+^T (z_j^n - z_j^{n+1}))
    for j in 1:N
        off = (j - 1) * n
        for i in 1:n
            diff_buf[i] = z[j, i] - x[off + i]
        end
        for m in 1:r_Vp
            acc = zero(ST)
            for i in 1:n
                acc += Vp[i, m] * diff_buf[i]
            end
            vp_buf[m] = acc
        end
        for i in 1:n
            proj = zero(ST)
            for m in 1:r_Vp
                proj += Vp[i, m] * vp_buf[m]
            end
            Z[j, i] = x[off + i] + proj
        end
    end

    # Pass 2: cell PDE residual
    for j in 1:N
        off = (j - 1) * n
        j_prev = j == 1 ? N : j - 1
        j_next = j == N ? 1 : j + 1

        for i in 1:n
            Z_buf[i] = Z[j, i]
        end
        cell_params = point_parameters(params, grid[j])
        gradient_S!(grad_buf, H, Z_buf, cell_params)

        for i in 1:n
            # K_+ (z_j^{n+1} - z_j^n) / Δt + K_- (Z_j - z_j^n) / Δt
            kt = zero(ST)
            # L_+ (Z_{j+1} - Z_j) / Δx + L_- (Z_j - Z_{j-1}) / Δx
            lx = zero(ST)
            for k in 1:n
                dz_k = x[off + k] - z[j, k]
                dZ_k = Z[j, k] - z[j, k]
                kt += Kp[i, k] * dz_k + Km[i, k] * dZ_k
                lx += Lp[i, k] * (Z[j_next, k] - Z[j, k]) +
                      Lm[i, k] * (Z[j, k] - Z[j_prev, k])
            end
            val = inv_dt * kt + inv_dx * lx - grad_buf[i]
            if problem.forcing !== nothing
                val += f_neg[off + i]
            end
            b[off + i] = val
        end
    end
    return nothing
end

function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:EulerBoxScheme, <:MultisymplecticPDEProblem}) where {ST}
    data = cache(int)
    c = cache(int, ST)
    if c !== data
        copyto!(c.z, data.z)
    end
    _euler_box_residual!(b, x, c, problem(int), sol)
    return nothing
end

function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:EulerBoxScheme, <:MultisymplecticPDEProblem}) where {ST}
    c = cache(int, ST)
    N, n = c.N, c.n
    z = c.z
    sz = sol.z
    for j in 1:N
        off = (j - 1) * n
        for i in 1:n
            val = x[off + i]
            z[j, i] = val
            sz[(i - 1) * N + j] = val
        end
    end
    c.steps += 1
    return nothing
end

function integrate_step!(sol, history, params,
        int::GeometricIntegrator{
            <:Union{BoxScheme, EulerBoxScheme}, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _ms_read_initial_level!(c, sol)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol, params, int)
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    rf = step_residual(solver(int).prob, status, x, sol, params, int)
    record_step!(c, status, rf, r₀, β, solver(int).options)
    update!(sol, params, x, int)
    return status
end

# Type-parameterised `cache` accessors so `cache(int, ST)` constant-folds without allocation
# or runtime dispatch during `residual!` and `roundoff_bound`.
@inline function cache(
        int::GeometricIntegrator{
            <:Union{BoxScheme, EulerBoxScheme}, <:MultisymplecticPDEProblem},
        ::Type{ST}) where {ST}
    return int.caches[ST]
end

@inline function cache(
        int::GeometricIntegrator{
        <:Union{BoxScheme, EulerBoxScheme}, <:MultisymplecticPDEProblem{T}}) where {T}
    return cache(int, T)
end

# ---- Exact linearised tangent propagation & discrete 2-form residuals --------

function _ms_hamiltonian_hessian!(H_mat::Matrix{T}, H_obj, z::Vector{T}, cell_params,
        z_dual::Vector{Dual{Tag{typeof(_ms_hamiltonian_hessian!), T}, T, 1}},
        g_dual::Vector{Dual{Tag{typeof(_ms_hamiltonian_hessian!), T}, T, 1}}) where {T}
    n = length(z)
    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    for k in 1:n
        for i in 1:n
            z_dual[i] = Dual{TT}(z[i], i == k ? one(T) : zero(T))
        end
        gradient_S!(g_dual, H_obj, z_dual, cell_params)
        for i in 1:n
            H_mat[i, k] = dual_partials(g_dual[i], 1)
        end
    end
    return H_mat
end

# Native-precision sparse/dense tangent linear solve (no Float32 -> Float64 upcast).
function _solve_ms_tangent!(
        A::SparseMatrixCSC{
            T, Int}, B::Matrix{T}) where {
        T <: Union{Float64, ComplexF64}}
    size(B, 2) == 0 && return B
    return ldiv!(lu(A), B)
end

function _solve_ms_tangent!(A::SparseMatrixCSC{T, Int}, B::Matrix{T}) where {
        T <: AbstractFloat}
    size(B, 2) == 0 && return B
    return ldiv!(lu(Matrix(A)), B)
end

# Propagate two bottom-level tangent vectors `(δz1_0, δz2_0)` (column-major N × n layout) through
# one linearised `BoxScheme` step on `MultisymplecticPDEProblem`, returning top tangents
# `(δz1_1, δz2_1)` and cell-face tangent values `(δb1, δb2)` (each `r_L × N`).
function _ms_box_tangent_step(problem::MultisymplecticPDEProblem{T},
        Q_L::Matrix{T}, L_tilde::Matrix{T},
        z0::AbstractVector{T}, z1::AbstractVector{T},
        δz1_0::AbstractVector{T}, δz2_0::AbstractVector{T}) where {T <: AbstractFloat}
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    r_L = size(Q_L, 2)
    bs = n + r_L
    nunk = N * bs
    _, two_inv_dt, inv_dx = _ms_step_inverses(
        problem, "multisymplectic_residual"; need_two_inv_dt = true)
    half = inv(T(2))

    K_mat = problem.K
    QL_Lt = Q_L * L_tilde

    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    nnz_est = N * (n * n + 3 * n * r_L + 2 * r_L)
    sizehint!(I_idx, nnz_est)
    sizehint!(J_idx, nnz_est)
    sizehint!(V_val, nnz_est)
    B = zeros(T, nunk, 2)

    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    Z_cell = Vector{T}(undef, n)
    z_dual = Vector{Dual{TT, T, 1}}(undef, n)
    g_dual = Vector{Dual{TT, T, 1}}(undef, n)
    H_mat = Matrix{T}(undef, n, n)
    H_obj = problem.hamiltonian
    params = problem.params

    for j in 1:N
        off = (j - 1) * bs
        j_next = j == N ? 1 : j + 1
        off_next = (j_next - 1) * bs

        for i in 1:n
            idx = (i - 1) * N + j
            Z_cell[i] = half * (z0[idx] + z1[idx])
        end
        _ms_hamiltonian_hessian!(
            H_mat, H_obj, Z_cell, point_parameters(params, grid[j]), z_dual, g_dual)

        # Cell PDE rows: ((2/Δt) K - H_j) δZ_j + (1/Δx) Q_L L̃ (δb_{j+1} - δb_j) = (2/Δt) K δz_j^0
        for col in 1:n, row in 1:n

            val = two_inv_dt * K_mat[row, col] - H_mat[row, col]
            if !iszero(val)
                push!(I_idx, off + row)
                push!(J_idx, off + col)
                push!(V_val, val)
            end
        end
        for m in 1:r_L, row in 1:n

            val = inv_dx * QL_Lt[row, m]
            if !iszero(val)
                push!(I_idx, off + row)
                push!(J_idx, off_next + n + m)
                push!(V_val, val)
                push!(I_idx, off + row)
                push!(J_idx, off + n + m)
                push!(V_val, -val)
            end
        end

        # RHS for both tangents
        for row in 1:n
            s1 = zero(T)
            s2 = zero(T)
            for col in 1:n
                krc = K_mat[row, col]
                idx = (col - 1) * N + j
                s1 += krc * δz1_0[idx]
                s2 += krc * δz2_0[idx]
            end
            B[off + row, 1] = two_inv_dt * s1
            B[off + row, 2] = two_inv_dt * s2
        end

        # Spatial face continuity rows: ½(δb_j + δb_{j+1}) - Q_L^T δZ_j = 0
        for m in 1:r_L
            r_face = off + n + m
            push!(I_idx, r_face)
            push!(J_idx, off + n + m)
            push!(V_val, half)
            push!(I_idx, r_face)
            push!(J_idx, off_next + n + m)
            push!(V_val, half)
            for col in 1:n
                val = -Q_L[col, m]
                if !iszero(val)
                    push!(I_idx, r_face)
                    push!(J_idx, off + col)
                    push!(V_val, val)
                end
            end
        end
    end

    A = sparse(I_idx, J_idx, V_val, nunk, nunk)
    X = _solve_ms_tangent!(A, B)

    δz1_1 = Vector{T}(undef, N * n)
    δz2_1 = Vector{T}(undef, N * n)
    δb1 = Matrix{T}(undef, r_L, N)
    δb2 = Matrix{T}(undef, r_L, N)
    two = T(2)
    for j in 1:N
        off = (j - 1) * bs
        for i in 1:n
            idx = (i - 1) * N + j
            δz1_1[idx] = two * X[off + i, 1] - δz1_0[idx]
            δz2_1[idx] = two * X[off + i, 2] - δz2_0[idx]
        end
        for m in 1:r_L
            δb1[m, j] = X[off + n + m, 1]
            δb2[m, j] = X[off + n + m, 2]
        end
    end
    return δz1_1, δz2_1, δb1, δb2
end

# Cellwise discrete multisymplectic 2-form residual for `BoxScheme` given nodal tangents and
# spatial face tangents `(δb1, δb2)`:
#   r_j = (ω_j^{n+1} - ω_j^n) / Δt + (κ_{j+1}^{n+1/2} - κ_j^{n+1/2}) / Δx,
# where `ω_j = (δz_j^{(1)})ᵀ K δz_j^{(2)}` and `κ_j = (δb_j^{(1)})ᵀ L̃ δb_j^{(2)}`.
function _ms_box_form_residual!(out::AbstractVector{T},
        problem::MultisymplecticPDEProblem{T}, L_tilde::Matrix{T},
        δz1_0::AbstractVector{T}, δz1_1::AbstractVector{T},
        δz2_0::AbstractVector{T}, δz2_1::AbstractVector{T},
        δb1::Matrix{T}, δb2::Matrix{T};
        e1::Int = 0, e2::Int = 0) where {T <: AbstractFloat}
    N = length(out)
    n = state_dim(problem)
    r_L = size(L_tilde, 1)
    K_mat = problem.K
    inv_dt, _, inv_dx = _ms_step_inverses(problem, "multisymplectic_residual")

    κ = Vector{T}(undef, N)
    for j in 1:N
        s = zero(T)
        for col in 1:r_L
            v_col = δb2[col, j]
            acc = zero(T)
            for row in 1:r_L
                acc += δb1[row, j] * L_tilde[row, col]
            end
            s += acc * v_col
        end
        κ[j] = s
    end

    for j in 1:N
        ω0 = zero(T)
        ω1 = zero(T)
        for col in 1:n
            ic = (col - 1) * N + j
            v0 = δz2_0[ic]
            v1 = δz2_1[ic]
            a0 = zero(T)
            a1 = zero(T)
            for row in 1:n
                ir = (row - 1) * N + j
                krc = K_mat[row, col]
                a0 += δz1_0[ir] * krc
                a1 += δz1_1[ir] * krc
            end
            ω0 += a0 * v0
            ω1 += a1 * v1
        end
        j_next = j == N ? 1 : j + 1
        out[j] = (ω1 - ω0) * inv_dt + (κ[j_next] - κ[j]) * inv_dx
        if e1 != 0 || e2 != 0
            out[j] = _ms_unscale_pair(out[j], e1, e2)
        end
    end
    return out
end

# Recover single-valued spatial face tangents `δb_j` from explicit `(δz_0, δz_1)` for the 8-arg
# `BoxScheme` `multisymplectic_residual` form by averaging the left and right cell predictions of
# face `j` using `½(δb_j + δb_{j+1}) = Q_L^T δZ_j` and
# `L̃(δb_{j+1} - δb_j) / Δx = Q_L^T (H_j δZ_j - K (δz_j^1 - δz_j^0) / Δt)`.
function _ms_box_recover_face_tangents(problem::MultisymplecticPDEProblem{T},
        Q_L::Matrix{T}, L_tilde::Matrix{T},
        z0::AbstractVector{T}, z1::AbstractVector{T},
        δz_0::AbstractVector{T}, δz_1::AbstractVector{T}) where {T <: AbstractFloat}
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    r_L = size(L_tilde, 1)
    r_L == 0 && return Matrix{T}(undef, 0, N)
    inv_dt, _, _ = _ms_step_inverses(problem, "multisymplectic_residual")
    dx = (xspan(problem)[2] - xspan(problem)[1]) / T(N)
    half = inv(T(2))
    half_dx = half * dx

    L_fac = lu(L_tilde)
    K_mat = problem.K
    H_obj = problem.hamiltonian
    params = problem.params

    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    Z_cell = Vector{T}(undef, n)
    δZ_cell = Vector{T}(undef, n)
    z_dual = Vector{Dual{TT, T, 1}}(undef, n)
    g_dual = Vector{Dual{TT, T, 1}}(undef, n)
    H_mat = Matrix{T}(undef, n, n)
    rhs_n = Vector{T}(undef, n)
    rhs_rL = Vector{T}(undef, r_L)

    b_left = Matrix{T}(undef, r_L, N)
    b_right = Matrix{T}(undef, r_L, N)

    for j in 1:N
        for i in 1:n
            idx = (i - 1) * N + j
            Z_cell[i] = half * (z0[idx] + z1[idx])
            δZ_cell[i] = half * (δz_0[idx] + δz_1[idx])
        end
        _ms_hamiltonian_hessian!(
            H_mat, H_obj, Z_cell, point_parameters(params, grid[j]), z_dual, g_dual)
        for i in 1:n
            acc = zero(T)
            for k in 1:n
                idx_k = (k - 1) * N + j
                acc += H_mat[i, k] * δZ_cell[k] -
                       K_mat[i, k] * (δz_1[idx_k] - δz_0[idx_k]) * inv_dt
            end
            rhs_n[i] = acc
        end
        for m in 1:r_L
            acc = zero(T)
            for i in 1:n
                acc += Q_L[i, m] * rhs_n[i]
            end
            rhs_rL[m] = acc
        end
        ldiv!(L_fac, rhs_rL)
        for m in 1:r_L
            q_dZ = zero(T)
            for i in 1:n
                q_dZ += Q_L[i, m] * δZ_cell[i]
            end
            b_left[m, j] = q_dZ - half_dx * rhs_rL[m]
            b_right[m, j] = q_dZ + half_dx * rhs_rL[m]
        end
    end

    δb = Matrix{T}(undef, r_L, N)
    for j in 1:N
        j_prev = j == 1 ? N : j - 1
        for m in 1:r_L
            δb[m, j] = half * (b_right[m, j_prev] + b_left[m, j])
        end
    end
    return δb
end

# Propagate two bottom-level tangent vectors `(δz1_0, δz2_0)` through one linearised
# `EulerBoxScheme` step, returning top tangents `(δz1_1, δz2_1)`.
function _euler_box_tangent_step(problem::MultisymplecticPDEProblem{T},
        L_plus::Matrix{T}, L_minus::Matrix{T}, V_plus::Matrix{T},
        z0::AbstractVector{T}, z1::AbstractVector{T},
        δz1_0::AbstractVector{T}, δz2_0::AbstractVector{T}) where {T <: AbstractFloat}
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    nunk = N * n
    inv_dt, _, inv_dx = _ms_step_inverses(problem, "multisymplectic_residual")

    K_mat = problem.K
    P_plus = V_plus * transpose(V_plus)
    Q_plus = Matrix{T}(I, n, n) - P_plus
    Lp_Qp = L_plus * Q_plus
    Lm_Qp = L_minus * Q_plus
    Lp_Pp = L_plus * P_plus
    Lm_Pp = L_minus * P_plus
    Ldiff_Qp = (L_minus - L_plus) * Q_plus

    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    nnz_est = 3 * N * n * n
    sizehint!(I_idx, nnz_est)
    sizehint!(J_idx, nnz_est)
    sizehint!(V_val, nnz_est)
    B = zeros(T, nunk, 2)

    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    Z_cell = Vector{T}(undef, n)
    z_dual = Vector{Dual{TT, T, 1}}(undef, n)
    g_dual = Vector{Dual{TT, T, 1}}(undef, n)
    H_mat = Matrix{T}(undef, n, n)
    H_Qp = Matrix{T}(undef, n, n)
    H_Pp = Matrix{T}(undef, n, n)
    H_obj = problem.hamiltonian
    params = problem.params

    for j in 1:N
        off = (j - 1) * n
        j_prev = j == 1 ? N : j - 1
        j_next = j == N ? 1 : j + 1
        off_prev = (j_prev - 1) * n
        off_next = (j_next - 1) * n

        # Base cell state Z_j = Q_+ z_j^1 + P_+ z_j^0
        for i in 1:n
            acc = zero(T)
            for k in 1:n
                idx_k = (k - 1) * N + j
                acc += Q_plus[i, k] * z1[idx_k] + P_plus[i, k] * z0[idx_k]
            end
            Z_cell[i] = acc
        end

        _ms_hamiltonian_hessian!(
            H_mat, H_obj, Z_cell, point_parameters(params, grid[j]), z_dual, g_dual)
        mul!(H_Qp, H_mat, Q_plus)
        mul!(H_Pp, H_mat, P_plus)

        # Diagonal block: (1/Δt) K + (1/Δx)(L_- - L_+) Q_+ - H_j Q_+
        for col in 1:n, row in 1:n

            val = inv_dt * K_mat[row, col] + inv_dx * Ldiff_Qp[row, col] - H_Qp[row, col]
            if !iszero(val)
                push!(I_idx, off + row)
                push!(J_idx, off + col)
                push!(V_val, val)
            end
        end
        # Right neighbor (j + 1): +(1/Δx) L_+ Q_+
        for col in 1:n, row in 1:n

            val = inv_dx * Lp_Qp[row, col]
            if !iszero(val)
                push!(I_idx, off + row)
                push!(J_idx, off_next + col)
                push!(V_val, val)
            end
        end
        # Left neighbor (j - 1): -(1/Δx) L_- Q_+
        for col in 1:n, row in 1:n

            val = -inv_dx * Lm_Qp[row, col]
            if !iszero(val)
                push!(I_idx, off + row)
                push!(J_idx, off_prev + col)
                push!(V_val, val)
            end
        end

        # RHS: (1/Δt) K δz_j^0 - (1/Δx) L_+ P_+ (δz_{j+1}^0 - δz_j^0)
        #      - (1/Δx) L_- P_+ (δz_j^0 - δz_{j-1}^0) + H_j P_+ δz_j^0
        for row in 1:n
            r1 = zero(T)
            r2 = zero(T)
            for col in 1:n
                ic = (col - 1) * N + j
                ic_prev = (col - 1) * N + j_prev
                ic_next = (col - 1) * N + j_next
                c_diag = inv_dt * K_mat[row, col] + H_Pp[row, col]
                lp_rc = inv_dx * Lp_Pp[row, col]
                lm_rc = inv_dx * Lm_Pp[row, col]
                r1 += c_diag * δz1_0[ic] - lp_rc * (δz1_0[ic_next] - δz1_0[ic]) -
                      lm_rc * (δz1_0[ic] - δz1_0[ic_prev])
                r2 += c_diag * δz2_0[ic] - lp_rc * (δz2_0[ic_next] - δz2_0[ic]) -
                      lm_rc * (δz2_0[ic] - δz2_0[ic_prev])
            end
            B[off + row, 1] = r1
            B[off + row, 2] = r2
        end
    end

    A = sparse(I_idx, J_idx, V_val, nunk, nunk)
    X = _solve_ms_tangent!(A, B)

    δz1_1 = Vector{T}(undef, N * n)
    δz2_1 = Vector{T}(undef, N * n)
    for j in 1:N
        off = (j - 1) * n
        for i in 1:n
            idx = (i - 1) * N + j
            δz1_1[idx] = X[off + i, 1]
            δz2_1[idx] = X[off + i, 2]
        end
    end
    return δz1_1, δz2_1
end

# Cellwise discrete multisymplectic 2-form residual for `EulerBoxScheme`:
#   r_j = (ω_j^{n+1} - ω_j^n) / Δt + (κ_{j+1/2} - κ_{j-1/2}) / Δx,
# where `ω_j = (δz_j^{(1)})ᵀ K δz_j^{(2)}`,
# `κ_{j+1/2} = (δZ_j^{(1)})ᵀ L_+ δZ_{j+1}^{(2)} - (δZ_j^{(2)})ᵀ L_+ δZ_{j+1}^{(1)}`,
# and `δZ_j = δz_j^{n+1} + V_+ (V_+^T (δz_j^n - δz_j^{n+1}))`.
function _euler_box_form_residual!(out::AbstractVector{T},
        problem::MultisymplecticPDEProblem{T}, L_plus::Matrix{T}, V_plus::Matrix{T},
        δz1_0::AbstractVector{T}, δz1_1::AbstractVector{T},
        δz2_0::AbstractVector{T}, δz2_1::AbstractVector{T};
        e1::Int = 0, e2::Int = 0) where {T <: AbstractFloat}
    N = length(out)
    n = state_dim(problem)
    K_mat = problem.K
    inv_dt, _, inv_dx = _ms_step_inverses(problem, "multisymplectic_residual")

    P_plus = V_plus * transpose(V_plus)
    Q_plus = Matrix{T}(I, n, n) - P_plus
    δZ1 = Matrix{T}(undef, n, N)
    δZ2 = Matrix{T}(undef, n, N)
    for j in 1:N, i in 1:n

        a1 = zero(T)
        a2 = zero(T)
        for k in 1:n
            idx = (k - 1) * N + j
            a1 += Q_plus[i, k] * δz1_1[idx] + P_plus[i, k] * δz1_0[idx]
            a2 += Q_plus[i, k] * δz2_1[idx] + P_plus[i, k] * δz2_0[idx]
        end
        δZ1[i, j] = a1
        δZ2[i, j] = a2
    end

    # κ_face[j] = κ_{j+1/2} on the face between cell j and cell j + 1
    κ_face = Vector{T}(undef, N)
    for j in 1:N
        j_next = j == N ? 1 : j + 1
        s = zero(T)
        for col in 1:n
            v2_next = δZ2[col, j_next]
            v1_next = δZ1[col, j_next]
            a1 = zero(T)
            a2 = zero(T)
            for row in 1:n
                lp_rc = L_plus[row, col]
                a1 += δZ1[row, j] * lp_rc
                a2 += δZ2[row, j] * lp_rc
            end
            s += a1 * v2_next - a2 * v1_next
        end
        κ_face[j] = s
    end

    for j in 1:N
        ω0 = zero(T)
        ω1 = zero(T)
        for col in 1:n
            ic = (col - 1) * N + j
            v0 = δz2_0[ic]
            v1 = δz2_1[ic]
            a0 = zero(T)
            a1 = zero(T)
            for row in 1:n
                ir = (row - 1) * N + j
                krc = K_mat[row, col]
                a0 += δz1_0[ir] * krc
                a1 += δz1_1[ir] * krc
            end
            ω0 += a0 * v0
            ω1 += a1 * v1
        end
        j_prev = j == 1 ? N : j - 1
        out[j] = (ω1 - ω0) * inv_dt + (κ_face[j] - κ_face[j_prev]) * inv_dx
        if e1 != 0 || e2 != 0
            out[j] = _ms_unscale_pair(out[j], e1, e2)
        end
    end
    return out
end
