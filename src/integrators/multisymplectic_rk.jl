# Arbitrary-order multisymplectic Runge–Kutta integrators on periodic
# `MultisymplecticPDEProblem`:
# 1. `GaussLegendreMRK{S, R}` (Reich 2000, doi:10.1006/jcph.1999.6372; `1 ≤ S, R ≤ 16`) using
#    `RungeKutta`'s `TableauGauss` in the `im(K)`/`im(L)` cell-face formulation
#    (`N * (s * r * n + s * r_L)` unknowns; temporal order `2s` and spatial dispersion/interface
#    order `2r`, with grid reconstruction in `im(K)` at spatial order `2r` for `r ∈ {1, 2}` and
#    for all `r` when `L = 0`, and `O(Δx^{r+1})` / `O(Δx^{r+2})` when `L ≠ 0` and `r ≥ 3`; matches
#    `BoxScheme()` at `s = r = 1`).
# 2. `LobattoIIIAIIIBMRK{S, R, KP, LP}` (`2 ≤ S, R ≤ 16`) using `RungeKutta`'s
#    `TableauLobattoIIIAIIIB` and nilpotent skew-symmetric splittings `K = K_+ - K_+^T`,
#    `L = L_+ - L_+^T` (`K_+^2 = 0`, `L_+^2 = 0`, `V_L^T K = 0`) with shared interface spatial
#    Lobatto nodes (`s * M * (n + 2 * p_K) + N * s * p_L` unknowns; order `2s - 2` in time and
#    `2r - 2` in space for interface `u`, `π`, and spatial order `2r - 3` for `p` at `r ≥ 3`).
# 3. Exact linearised tangent propagators and cellwise discrete multisymplectic 2-form residuals
#    for both families in native precision `T` (`Float64`, `Float32`, `BigFloat`).

# ---- Shared MRK helpers ------------------------------------------------------

const _MAX_MRK_STAGES = 16

function _validate_stage_count(val, name::AbstractString, min_stages::Int,
        label::AbstractString)
    val isa Bool && throw(ArgumentError("$label: $name must not be Bool"))
    val isa Integer || throw(ArgumentError(
        "$label: $name must be an integer in $min_stages:$_MAX_MRK_STAGES, got $(typeof(val))"))
    (min_stages ≤ val ≤ _MAX_MRK_STAGES) || throw(ArgumentError(
        "$label: $name must be an integer in $min_stages:$_MAX_MRK_STAGES, got $val"))
    return Int(val)
end

# Type-stable extraction of Butcher tableau arrays from `RungeKutta` using compile-time stage
# counts `S` and `L = S * S`. Reads `:data` via `getfield` rather than `Tuple(tab.a)` because
# `TableauGauss(T, S)` returns an `SMatrix{_A, _A, T} where _A`, so `Tuple(...)` triggers a
# runtime dispatch flagged by `JET.report_opt` (`StaticArraysCore` is not a direct dependency).
function _tableau_gauss_sized(::Type{T}, ::Val{S}, ::Val{L}) where {
        T <: AbstractFloat, S, L}
    tab = TableauGauss(T, S)
    ad = (getfield(tab.a, :data))::NTuple{L, T}
    bd = (getfield(tab.b, :data))::NTuple{S, T}
    cd = (getfield(tab.c, :data))::NTuple{S, T}
    a = Matrix{T}(undef, S, S)
    for k in 1:L
        a[k] = ad[k]
    end
    b = Vector{T}(undef, S)
    c = Vector{T}(undef, S)
    for k in 1:S
        b[k] = bd[k]
        c[k] = cd[k]
    end
    return a, b, c
end

@inline function _tableau_gauss(::Type{T}, ::Val{S}) where {T <: AbstractFloat, S}
    return _tableau_gauss_sized(T, Val(S), Val(S * S))
end

function _tableau_lobatto_sized(::Type{T}, ::Val{S}, ::Val{L}) where {
        T <: AbstractFloat, S, L}
    tab = TableauLobattoIIIAIIIB(T, S)
    aq = (getfield(tab.q.a, :data))::NTuple{L, T}
    ap = (getfield(tab.p.a, :data))::NTuple{L, T}
    bd = (getfield(tab.q.b, :data))::NTuple{S, T}
    cd = (getfield(tab.q.c, :data))::NTuple{S, T}
    aA = Matrix{T}(undef, S, S)
    aB = Matrix{T}(undef, S, S)
    for k in 1:L
        aA[k] = aq[k]
        aB[k] = ap[k]
    end
    b = Vector{T}(undef, S)
    c = Vector{T}(undef, S)
    for k in 1:S
        b[k] = bd[k]
        c[k] = cd[k]
    end
    return aA, aB, b, c
end

@inline function _tableau_lobatto(::Type{T}, ::Val{S}) where {T <: AbstractFloat, S}
    return _tableau_lobatto_sized(T, Val(S), Val(S * S))
end

# Lagrange interpolation weights at `x0` for distinct nodes `pts`, in native precision `T`.
function _mrk_lagrange_weights(pts::AbstractVector{T}, x0::T) where {T <: AbstractFloat}
    m = length(pts)
    w = Vector{T}(undef, m)
    for i in 1:m
        num = one(T)
        den = one(T)
        xi = pts[i]
        for k in 1:m
            k == i && continue
            num *= (x0 - pts[k])
            den *= (xi - pts[k])
        end
        w[i] = num / den
    end
    return w
end

function _eval_mrk_ics(::Type{T}, problem::MultisymplecticPDEProblem{T},
        xs::Vector{T}, label::AbstractString) where {T <: AbstractFloat}
    nx = length(xs)
    n = state_dim(problem)
    raw = problem.ics_function(xs, problem.params)
    raw isa AbstractMatrix || throw(ArgumentError(
        "$label: ics_function must return a matrix of size ($nx, $n), got $(typeof(raw))"))
    Base.require_one_based_indexing(raw)
    size(raw) == (nx, n) || throw(DimensionMismatch(
        "$label: ics_function returned size $(size(raw)), expected ($nx, $n)"))
    return _copy_finite_real_matrix(T, label, "ics_function", raw)
end

@inline function _eval_ms_neg_forcing!(f_neg_buf::Vector{ST}, forcing::F,
        ti::T, xm::T, params, n::Int) where {ST, T, F}
    fill!(f_neg_buf, zero(ST))
    fval = forcing(ti, xm, params)
    _subtract_ms_forcing!(f_neg_buf, 0, fval, n)
    return nothing
end

@inline function _add_ms_forcing_to_grad!(grad_buf::Vector{ST}, f_neg_buf::Vector{ST},
        forcing::F, ti::T, xm::T, params, n::Int) where {ST, T, F}
    _eval_ms_neg_forcing!(f_neg_buf, forcing, ti, xm, params, n)
    for k in 1:n
        grad_buf[k] -= f_neg_buf[k]
    end
    return nothing
end

# Orthonormal basis of `im(B)^⊥` in `ℝ^m`, working for `Float32`, `Float64`, and `BigFloat`.
function _orthonormal_complement(::Type{T}, B::Matrix{T}) where {T <: AbstractFloat}
    m = size(B, 1)
    k = size(B, 2)
    k == 0 && return Matrix{T}(I, m, m)
    k == m && return Matrix{T}(undef, m, 0)
    P = Matrix{T}(I, m, m) - B * transpose(B)
    return image_basis(P; rtol = inv(T(2)))
end

function _validated_mrk_sol_time(
        sol, ::Type{T}, caller::String = "update!") where {T <: AbstractFloat}
    hasproperty(sol, :t) ||
        throw(ArgumentError("$caller: sol must carry sol.t"))
    t = sol.t
    tv = if t isa Number
        t
    elseif t isa AbstractArray
        Base.require_one_based_indexing(t)
        length(t) == 1 || throw(ArgumentError(
            "$caller: sol.t must be a scalar or 1-based length-1 container, got length $(length(t))"))
        first(t)
    elseif t isa Tuple || t isa Ref
        length(t) == 1 || throw(ArgumentError(
            "$caller: sol.t must be a scalar or 1-based length-1 container, got length $(length(t))"))
        first(t)
    else
        throw(ArgumentError(
            "$caller: sol.t must be a real scalar or 1-based length-1 container, got $(typeof(t))"))
    end
    tv isa Bool && throw(ArgumentError("$caller: sol.t must not be Bool"))
    tv isa Dual && throw(ArgumentError("$caller: sol.t must not be Dual"))
    tv isa Real || throw(ArgumentError(
        "$caller: sol.t must be a real scalar, got $(typeof(tv))"))
    t_new = convert(T, tv)
    isfinite(t_new) || throw(ArgumentError(
        "$caller: sol.t must be finite in $T, got $tv"))
    return t_new
end

# ---- GaussLegendreMRK --------------------------------------------------------

"""
    GaussLegendreMRK(; s = 2, r = s) <: SpaceTimeMethod
    GaussLegendreMRK(s, r = s) <: SpaceTimeMethod

Tensor-product Gauss–Legendre multisymplectic Runge–Kutta integrator (Reich 2000,
doi:10.1006/jcph.1999.6372) for periodic [`MultisymplecticPDEProblem`](@ref) problems.

Uses `1 ≤ s ≤ 16` Gauss–Legendre stages in time and `1 ≤ r ≤ 16` Gauss–Legendre stages in space,
with all Butcher tableaus sourced from `RungeKutta.TableauGauss`. Integrates in the non-singular
`im(K)`/`im(L)` cell-face formulation (`N * (s * r * n + s * r_L)` unknowns per step) with
temporal order `2s` and spatial dispersion/interface order `2r`. On `xgrid(problem)` under
symmetric `2r`-point stage reconstruction, dynamical `im(K)` components (`u`, `p`) converge at
order `2s` in time and order `2r` in space for `r ∈ {1, 2}` and for all `r` when `L = 0` (direct
stage-node initialization); for `L ≠ 0` at `r ≥ 3`, internal Gauss stage order `r` and continuous
degree-`r` Lobatto–Lagrange initialization limit `xgrid(problem)` reconstruction to `O(Δx^{r+1})`
for odd `r` (`4` for `r = 3`) and `O(Δx^{r+2})` for even `r` (see issue #238). Algebraic
`im(K)^⊥` components (`π`) reconstructed via `s`-stage time extrapolation at `t^{n+1}` are
limited by stage-order extrapolation `O(Δt^s)` and degree-`r` initialization `O(Δx^r)`. At
`s = r = 1`, cell `j` is centered at `xgrid(problem)[j]` and the scheme matches
[`BoxScheme`](@ref) on periodic [`MultisymplecticPDEProblem`](@ref) to machine round-off.

Throws `ArgumentError` if `s` or `r` is a `Bool`, not an integer, or outside `1:16`.
"""
struct GaussLegendreMRK{S, R} <: SpaceTimeMethod
    s::Int
    r::Int
    function GaussLegendreMRK(s, r = s)
        si = _validate_stage_count(s, "s", 1, "GaussLegendreMRK")
        ri = _validate_stage_count(r, "r", 1, "GaussLegendreMRK")
        return new{si, ri}(si, ri)
    end
end

function GaussLegendreMRK(; s = 2, r = s)
    return GaussLegendreMRK(s, r)
end

function Base.:(==)(a::GaussLegendreMRK, b::GaussLegendreMRK)
    return a.s == b.s && a.r == b.r
end

function Base.hash(m::GaussLegendreMRK, h::UInt)
    return hash(m.s, hash(m.r, hash(:GaussLegendreMRK, h)))
end

function default_solver(::GaussLegendreMRK)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

newton_cut(::GaussLegendreMRK, ::Type) = nothing

"""
    GaussLegendreMRKCache{ST, T} <: IntegratorCache{ST}

Cache of [`GaussLegendreMRK`](@ref) on a periodic [`MultisymplecticPDEProblem`](@ref), storing
the `im(K)`/`im(L)` subspace bases and reduced skew matrices, precomputed Butcher tableau inverses
and extrapolation weights, the grid state `z`, the time-face dynamical state `a` (`r_K × r × N`),
solver unknowns `x`, preallocated residual scratch buffers, and per-step solve statistics.
"""
mutable struct GaussLegendreMRKCache{ST, T} <: IntegratorCache{ST}
    z::Matrix{ST}
    a::Array{ST, 3}
    a_init::Array{T, 3}
    x::Vector{ST}
    Q_K::Matrix{ST}
    Q_L::Matrix{ST}
    K_tilde::Matrix{ST}
    L_tilde::Matrix{ST}
    QK_Ktilde::Matrix{ST}
    QL_Ltilde::Matrix{ST}
    at_inv::Matrix{ST}
    ax_inv::Matrix{ST}
    bet_t::Vector{ST}
    bet_x::Vector{ST}
    ct_T::Vector{T}
    w_sym::Vector{ST}
    w_time_s::Vector{ST}
    Z_buf::Vector{ST}
    grad_buf::Vector{ST}
    f_neg_buf::Vector{ST}
    f_neg_cell::Array{ST, 4}
    qZ_K::Matrix{ST}
    qZ_L::Matrix{ST}
    k_buf::Vector{ST}
    l_buf::Vector{ST}
    b_face::Vector{ST}
    a_new::Vector{ST}
    z_new::Vector{ST}
    z_interp::Vector{ST}
    z_stage::Matrix{ST}
    a_grid::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    t::T
    t0_T::T
    x_nodes::Matrix{T}
    N::Int
    n::Int
    s::Int
    r::Int
    r_K::Int
    r_L::Int
    inv_dt::ST
    inv_dx::ST
    dt_T::T
end

function Cache{ST}(problem::MultisymplecticPDEProblem{T},
        method::GaussLegendreMRK{S, R}; kwargs...) where {ST, T, S, R}
    Q_K_T, Q_L_T, K_tilde_T, L_tilde_T = _ms_box_subspaces(problem, "GaussLegendreMRK")
    inv_dt_T, _, inv_dx_T = _ms_step_inverses(problem, "GaussLegendreMRK")
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    r_K = size(Q_K_T, 2)
    r_L = size(Q_L_T, 2)
    dt_T = timestep(problem)
    dx_T = (xspan(problem)[2] - xspan(problem)[1]) / T(N)

    at_T, bt_T, ct_T = _tableau_gauss(T, Val(S))
    ax_T, bx_T, cx_T = _tableau_gauss(T, Val(R))
    at_inv_T = inv(at_T)
    ax_inv_T = inv(ax_T)
    bet_t_T = Vector{T}(vec(transpose(bt_T) * at_inv_T))
    bet_x_T = Vector{T}(vec(transpose(bx_T) * ax_inv_T))

    # Spatial Gauss node coordinates per cell
    x_nodes = Matrix{T}(undef, R, N)
    if R == 1
        for j in 1:N
            x_nodes[1, j] = grid[j]
        end
    else
        for j in 1:N, m in 1:R

            x_nodes[m, j] = grid[j] + cx_T[m] * dx_T
        end
    end

    # Initial time-face state `a_init` for `R >= 2`: when `L == 0` (`r_L == 0`), cells are
    # spatially uncoupled so direct evaluation at `x_nodes` preserves full order `2r` for all `r`;
    # when `L != 0` (`r_L > 0`), continuous degree-`R` Lobatto-Lagrange interpolation avoids
    # cell-interface jumps that excite `O(1/Δx)` spatial optical modes.
    a_init = zeros(T, r_K, R, N)
    if R ≥ 2 && r_L == 0
        Z_nodes = _eval_mrk_ics(T, problem, vec(x_nodes), "GaussLegendreMRK")
        for j in 1:N, m in 1:R

            row_idx = (j - 1) * R + m
            for q in 1:r_K
                acc = zero(T)
                for k in 1:n
                    acc += Q_K_T[k, q] * Z_nodes[row_idx, k]
                end
                a_init[q, m, j] = acc
            end
        end
    elseif R ≥ 2
        _, _, _, c_lob = _tableau_lobatto(T, Val(R + 1))
        W_init = Matrix{T}(undef, R, R + 1)
        for m in 1:R
            wm = _mrk_lagrange_weights(c_lob, cx_T[m])
            for ν in 1:(R + 1)
                W_init[m, ν] = wm[ν]
            end
        end
        xs_lob = Vector{T}(undef, N * R)
        for j in 1:N, ν in 1:R

            xs_lob[(j - 1) * R + ν] = grid[j] + c_lob[ν] * dx_T
        end
        Z_lob = _eval_mrk_ics(T, problem, xs_lob, "GaussLegendreMRK")
        z_tmp = Vector{T}(undef, n)
        for j in 1:N
            j_next = j == N ? 1 : j + 1
            for m in 1:R
                fill!(z_tmp, zero(T))
                for ν in 1:R
                    w_mν = W_init[m, ν]
                    row_lob = (j - 1) * R + ν
                    for k in 1:n
                        z_tmp[k] += w_mν * Z_lob[row_lob, k]
                    end
                end
                w_end = W_init[m, R + 1]
                row_end = (j_next - 1) * R + 1
                for k in 1:n
                    z_tmp[k] += w_end * Z_lob[row_end, k]
                end
                for q in 1:r_K
                    acc = zero(T)
                    for k in 1:n
                        acc += Q_K_T[k, q] * z_tmp[k]
                    end
                    a_init[q, m, j] = acc
                end
            end
        end
    end

    # Symmetric 2R-point Lagrange weights at interface `ξ = 0` for `R >= 2`
    w_sym_T = if R ≥ 2
        sym_pts = Vector{T}(undef, 2 * R)
        for m in 1:R
            sym_pts[m] = cx_T[m] - one(T)
            sym_pts[R + m] = cx_T[m]
        end
        _mrk_lagrange_weights(sym_pts, zero(T))
    else
        T[one(T)]
    end
    w_time_s_T = _mrk_lagrange_weights(ct_T, one(T))

    nunk = N * (S * R * n + S * r_L)
    nscratch = ST === T ? nunk : 0
    QK_Kt_T = Q_K_T * K_tilde_T
    QL_Lt_T = Q_L_T * L_tilde_T
    t0_T = first(timespan(problem))
    f_neg_cell = problem.forcing === nothing ? Array{ST, 4}(undef, 0, 0, 0, 0) :
                 zeros(ST, n, R, S, N)

    return GaussLegendreMRKCache{ST, T}(
        zeros(ST, N, n),
        zeros(ST, r_K, R, N),
        a_init,
        zeros(ST, nunk),
        convert(Matrix{ST}, Q_K_T),
        convert(Matrix{ST}, Q_L_T),
        convert(Matrix{ST}, K_tilde_T),
        convert(Matrix{ST}, L_tilde_T),
        convert(Matrix{ST}, QK_Kt_T),
        convert(Matrix{ST}, QL_Lt_T),
        convert(Matrix{ST}, at_inv_T),
        convert(Matrix{ST}, ax_inv_T),
        convert(Vector{ST}, bet_t_T),
        convert(Vector{ST}, bet_x_T),
        ct_T,
        convert(Vector{ST}, w_sym_T),
        convert(Vector{ST}, w_time_s_T),
        zeros(ST, n),
        zeros(ST, n),
        zeros(ST, n),
        f_neg_cell,
        zeros(ST, r_K, S * R),
        zeros(ST, r_L, S * R),
        zeros(ST, r_K),
        zeros(ST, r_L),
        zeros(ST, r_L),
        zeros(ST, r_K),
        zeros(ST, n),
        zeros(ST, n),
        zeros(ST, n, S),
        zeros(ST, r_K),
        zeros(ST, nscratch),
        ST[],
        ST[],
        Int[],
        ST[],
        ST[],
        ST[],
        Bool[],
        0,
        t0_T,
        t0_T,
        x_nodes,
        N,
        n,
        S,
        R,
        r_K,
        r_L,
        convert(ST, inv_dt_T),
        convert(ST, inv_dx_T),
        dt_T)
end

function CacheType(ST, ::MultisymplecticPDEProblem{T}, ::GaussLegendreMRK) where {T}
    return GaussLegendreMRKCache{ST, T}
end

function _mrk_read_initial_level!(c::GaussLegendreMRKCache{ST}, sol) where {ST}
    N, n, r, r_K = c.N, c.n, c.r, c.r_K
    Q_K = c.Q_K
    z = c.z
    a = c.a
    sz = sol.z
    for i in 1:n, j in 1:N

        z[j, i] = sz[(i - 1) * N + j]
    end
    if r == 1
        for j in 1:N
            for q in 1:r_K
                acc = zero(ST)
                for i in 1:n
                    acc += Q_K[i, q] * z[j, i]
                end
                a[q, 1, j] = acc
            end
        end
    else
        a_init = c.a_init
        for k in eachindex(a)
            a[k] = convert(ST, a_init[k])
        end
    end
    return nothing
end

function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:GaussLegendreMRK, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _mrk_read_initial_level!(c, sol)
    N, n, s, r, r_K, r_L = c.N, c.n, c.s, c.r, c.r_K, c.r_L
    bs = s * r * n + s * r_L
    Q_K = c.Q_K
    Q_L = c.Q_L
    z = c.z
    a = c.a
    x = c.x
    Z_buf = c.Z_buf
    T = eltype(x)
    for j in 1:N
        off = (j - 1) * bs
        for m in 1:r
            # Reconstruct stage guess from current `a[:, m, j]` and orthogonal part of `z[j, :]`.
            for k in 1:n
                Z_buf[k] = z[j, k]
            end
            for q in 1:r_K
                qz = zero(T)
                for k in 1:n
                    qz += Q_K[k, q] * z[j, k]
                end
                delta = a[q, m, j] - qz
                for k in 1:n
                    Z_buf[k] += Q_K[k, q] * delta
                end
            end
            for i in 1:s
                z_off = off + ((i - 1) * r + (m - 1)) * n
                for k in 1:n
                    x[z_off + k] = Z_buf[k]
                end
            end
        end
        if r_L > 0
            for q in 1:r_L
                acc = zero(T)
                for k in 1:n
                    acc += Q_L[k, q] * z[j, k]
                end
                for i in 1:s
                    x[off + s * r * n + (i - 1) * r_L + q] = acc
                end
            end
        end
    end
    return nothing
end

function _gauss_mrk_residual!(b::AbstractVector{ST}, x::AbstractVector{ST},
        c::GaussLegendreMRKCache{ST, T}, problem::MultisymplecticPDEProblem{T},
        sol) where {ST, T}
    Base.require_one_based_indexing(b, x)
    nunk = length(c.x)
    length(b) == nunk || throw(DimensionMismatch(
        "residual!: output vector b has length $(length(b)), expected $nunk"))
    length(x) == nunk || throw(DimensionMismatch(
        "residual!: input vector x has length $(length(x)), expected $nunk"))
    mightalias(b, x) && throw(ArgumentError(
        "residual!: output vector b must not alias input vector x"))
    N, n, s, r, r_K, r_L = c.N, c.n, c.s, c.r, c.r_K, c.r_L
    bs = s * r * n + s * r_L
    Q_K = c.Q_K
    Q_L = c.Q_L
    QK_Kt = c.QK_Ktilde
    QL_Lt = c.QL_Ltilde
    at_inv = c.at_inv
    ax_inv = c.ax_inv
    bet_x = c.bet_x
    a = c.a
    Z_buf = c.Z_buf
    grad_buf = c.grad_buf
    f_neg_buf = c.f_neg_buf
    f_neg_cell = c.f_neg_cell
    qZ_K = c.qZ_K
    qZ_L = c.qZ_L
    k_buf = c.k_buf
    l_buf = c.l_buf
    inv_dt = c.inv_dt
    inv_dx = c.inv_dx
    x_nodes = c.x_nodes
    ct_T = c.ct_T
    dt_T = c.dt_T
    H = problem.hamiltonian
    params = problem.params
    if problem.forcing !== nothing && sol === nothing
        throw(ArgumentError(
            "residual!: forced MultisymplecticPDEProblem requires a solution state carrying sol.t"))
    end
    t0 = problem.forcing === nothing ? zero(T) :
         _validated_mrk_sol_time(sol, T, "residual!") - dt_T

    # Pass 0: validate and evaluate forcing at every quadrature node before any write to `b`.
    if problem.forcing !== nothing
        for j in 1:N, i in 1:s

            ti = t0 + ct_T[i] * dt_T
            for m in 1:r
                xm = x_nodes[m, j]
                _eval_ms_neg_forcing!(f_neg_buf, problem.forcing, ti, xm, params, n)
                for k in 1:n
                    f_neg_cell[k, m, i, j] = f_neg_buf[k]
                end
            end
        end
    end

    # Pass 1: assemble cell PDE and spatial face continuity rows.
    for j in 1:N
        off = (j - 1) * bs
        j_next = j == N ? 1 : j + 1
        off_next = (j_next - 1) * bs

        # Precompute `Q_K^T Z_{j, i, m}` and `Q_L^T Z_{j, i, m}` for all `(i, m)` in cell `j`.
        for i in 1:s, m in 1:r

            im_idx = (i - 1) * r + m
            z_off = off + (im_idx - 1) * n
            for q in 1:r_K
                acc = zero(ST)
                for k in 1:n
                    acc += Q_K[k, q] * x[z_off + k]
                end
                qZ_K[q, im_idx] = acc
            end
            for q in 1:r_L
                acc = zero(ST)
                for k in 1:n
                    acc += Q_L[k, q] * x[z_off + k]
                end
                qZ_L[q, im_idx] = acc
            end
        end

        # Cell PDE rows
        for i in 1:s
            b_off = off + s * r * n + (i - 1) * r_L
            for m in 1:r
                im_idx = (i - 1) * r + m
                z_off = off + (im_idx - 1) * n
                for k in 1:n
                    Z_buf[k] = x[z_off + k]
                end
                xm = x_nodes[m, j]
                gradient_S!(grad_buf, H, Z_buf, point_parameters(params, xm))

                # k_{j, i, m} = (1/Δt) ∑_{i'} (a^t)^{-1}_{i, i'} (Q_K^T Z_{j, i', m} - a_{j, m}^n)
                for q in 1:r_K
                    acc = zero(ST)
                    a_qmj = a[q, m, j]
                    for ip in 1:s
                        acc += at_inv[i, ip] * (qZ_K[q, (ip - 1) * r + m] - a_qmj)
                    end
                    k_buf[q] = inv_dt * acc
                end

                # l_{j, i, m} = (1/Δx) ∑_{m'} (a^x)^{-1}_{m, m'} (Q_L^T Z_{j, i, m'} - b_{j, i})
                for q in 1:r_L
                    acc = zero(ST)
                    b_ji_q = x[b_off + q]
                    for mp in 1:r
                        acc += ax_inv[m, mp] * (qZ_L[q, (i - 1) * r + mp] - b_ji_q)
                    end
                    l_buf[q] = inv_dx * acc
                end

                for k in 1:n
                    t_term = zero(ST)
                    for q in 1:r_K
                        t_term += QK_Kt[k, q] * k_buf[q]
                    end
                    s_term = zero(ST)
                    for q in 1:r_L
                        s_term += QL_Lt[k, q] * l_buf[q]
                    end
                    val = t_term + s_term - grad_buf[k]
                    if problem.forcing !== nothing
                        val += f_neg_cell[k, m, i, j]
                    end
                    b[z_off + k] = val
                end
            end

            # Spatial face continuity rows: (1/Δx)(b_{j+1, i} - b_{j, i} - ∑_{m'} β_{x, m'} (Q_L^T Z_{j, i, m'} - b_{j, i})) = 0
            if r_L > 0
                bn_off = off_next + s * r * n + (i - 1) * r_L
                for q in 1:r_L
                    b_ji_q = x[b_off + q]
                    acc = x[bn_off + q] - b_ji_q
                    for mp in 1:r
                        acc -= bet_x[mp] * (qZ_L[q, (i - 1) * r + mp] - b_ji_q)
                    end
                    b[b_off + q] = inv_dx * acc
                end
            end
        end
    end
    return nothing
end

function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:GaussLegendreMRK, <:MultisymplecticPDEProblem}) where {
        ST}
    data = cache(int)
    c = cache(int, ST)
    if c !== data
        copyto!(c.z, data.z)
        copyto!(c.a, data.a)
    end
    _gauss_mrk_residual!(b, x, c, problem(int), sol)
    return nothing
end

function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:GaussLegendreMRK, <:MultisymplecticPDEProblem}) where {
        ST}
    c = cache(int, ST)
    Base.require_one_based_indexing(x)
    nunk = length(c.x)
    length(x) == nunk || throw(DimensionMismatch(
        "update!: input vector x has length $(length(x)), expected $nunk"))
    N, n, s, r, r_K, r_L = c.N, c.n, c.s, c.r, c.r_K, c.r_L
    sz = sol.z
    Base.require_one_based_indexing(sz)
    length(sz) == N * n || throw(DimensionMismatch(
        "update!: sol.z has length $(length(sz)), expected $(N * n)"))
    t_new = _validated_mrk_sol_time(sol, typeof(c.t))
    bs = s * r * n + s * r_L
    Q_K = c.Q_K
    Q_L = c.Q_L
    bet_t = c.bet_t
    w_sym = c.w_sym
    w_time_s = c.w_time_s
    a = c.a
    z = c.z
    a_new = c.a_new
    z_new = c.z_new
    z_interp = c.z_interp
    z_stage = c.z_stage
    a_grid = c.a_grid
    two = ST(2)

    # Pass 1: advance time-face dynamical state `a[:, m, j]` to `t^{n+1}`.
    for j in 1:N
        off = (j - 1) * bs
        for m in 1:r
            for q in 1:r_K
                a_old = a[q, m, j]
                acc = a_old
                for ip in 1:s
                    z_off = off + ((ip - 1) * r + (m - 1)) * n
                    qz = zero(ST)
                    for k in 1:n
                        qz += Q_K[k, q] * x[z_off + k]
                    end
                    acc += bet_t[ip] * (qz - a_old)
                end
                a_new[q] = acc
            end
            for q in 1:r_K
                a[q, m, j] = a_new[q]
            end
        end
    end

    # Pass 2: reconstruct grid state `z[j, :]` at `grid[1:N]`.
    for j in 1:N
        off = (j - 1) * bs
        j_prev = j == 1 ? N : j - 1
        off_prev = (j_prev - 1) * bs

        # `im(K)` component: `a[:, 1, j]` for `r == 1`, symmetric `2r`-point Lagrange
        # interpolation of `a^{n+1}` around `grid[j]` for `r >= 2`.
        if r == 1
            for q in 1:r_K
                a_grid[q] = a[q, 1, j]
            end
        else
            for q in 1:r_K
                acc = zero(ST)
                for m in 1:r
                    acc += w_sym[m] * a[q, m, j_prev] + w_sym[r + m] * a[q, m, j]
                end
                a_grid[q] = acc
            end
        end

        # `im(K)^⊥` component from spatial face `b_{j, i}` (in `im(L)`) and stage states `Z`
        # (in `im(L)^⊥`), extrapolated in time to `t^{n+1}`.
        for i in 1:s
            if r == 1
                z_off = off + (i - 1) * n
                for k in 1:n
                    z_stage[k, i] = x[z_off + k]
                end
            else
                for k in 1:n
                    acc = zero(ST)
                    for m in 1:r
                        zl_off = off_prev + ((i - 1) * r + (m - 1)) * n
                        zr_off = off + ((i - 1) * r + (m - 1)) * n
                        acc += w_sym[m] * x[zl_off + k] + w_sym[r + m] * x[zr_off + k]
                    end
                    z_interp[k] = acc
                end
                if r_L > 0
                    b_off = off + s * r * n + (i - 1) * r_L
                    for q in 1:r_L
                        qz = zero(ST)
                        for k in 1:n
                            qz += Q_L[k, q] * z_interp[k]
                        end
                        delta = x[b_off + q] - qz
                        for k in 1:n
                            z_interp[k] += Q_L[k, q] * delta
                        end
                    end
                end
                for k in 1:n
                    z_stage[k, i] = z_interp[k]
                end
            end
        end

        if s == 1
            for k in 1:n
                z_new[k] = two * z_stage[k, 1] - z[j, k]
            end
        else
            for k in 1:n
                acc = zero(ST)
                for i in 1:s
                    acc += w_time_s[i] * z_stage[k, i]
                end
                z_new[k] = acc
            end
        end

        # Replace `im(K)` projection with `Q_K * a_grid`.
        for q in 1:r_K
            qw = zero(ST)
            for k in 1:n
                qw += Q_K[k, q] * z_new[k]
            end
            delta = a_grid[q] - qw
            for k in 1:n
                z_new[k] += Q_K[k, q] * delta
            end
        end

        for k in 1:n
            z[j, k] = z_new[k]
            sz[(k - 1) * N + j] = z_new[k]
        end
    end
    c.t = t_new
    c.steps += 1
    return nothing
end

# ---- LobattoIIIAIIIBMRK ------------------------------------------------------

"""
    LobattoIIIAIIIBMRK(; s = 2, r = s, K_plus = nothing, L_plus = nothing) <: SpaceTimeMethod
    LobattoIIIAIIIBMRK(s, r = s; K_plus = nothing, L_plus = nothing) <: SpaceTimeMethod
    LobattoIIIAIIIBMRK(s, r, K_plus, L_plus) <: SpaceTimeMethod

Partitioned Lobatto IIIA–IIIB multisymplectic Runge–Kutta integrator for splittable periodic
[`MultisymplecticPDEProblem`](@ref) problems.

Uses `2 ≤ s ≤ 16` Lobatto IIIA–IIIB stages in time and `2 ≤ r ≤ 16` Lobatto IIIA–IIIB stages in
space, sourced from `RungeKutta.TableauLobattoIIIAIIIB`, together with nilpotent skew-symmetric
splittings `K = K₊ - K₊ᵀ` (`K₊² = 0`) and `L = L₊ - L₊ᵀ` (`L₊² = 0`) satisfying the orthogonally
invariant subspace separation condition `V_Lᵀ K = 0` (`V_L = image_basis(L₊ᵀ)`). Integrates via
shared interface spatial Lobatto nodes (`M = N * (r - 1)` when `L ≠ 0`, `M = N` when `L = 0`),
giving a non-singular step Jacobian for all even and odd `N ≥ 2`. On `xgrid(problem)`, interface
`u` and `π` components converge at order `2s - 2` in time and `2r - 2` in space, while canonical
momentum `p` at `r ≥ 3` converges at spatial order `2r - 3` (`3` for `r = 3`) because spatial
Lobatto IIIB has stage order `r - 2` (`C(r - 2)`), exciting an `O(Δx^{2r-2})` optical mode with
`ω_opt ~ O(1/Δx)` whose time derivative `p = ∂_t u` scales as `O(Δx^{2r-3})`. Shared-node
gradient averaging yields exact cellwise discrete multisymplectic 2-form conservation when `S(z)`
is separable between `V_L` and `V_L^⊥` (`W_Lᵀ ∇²S V_L = 0`), while `V_L`/`V_L^⊥`-coupled
Hamiltonians preserve global conservation (`∑_j r_j = 0`) with nonzero cell-local flux exchange
(see issue #239). Caller-supplied `K_plus` and `L_plus` are validated and copied on
construction.

Throws `ArgumentError` or `DimensionMismatch` on invalid stage counts (`Bool`, non-integer, outside
`2:16`) or invalid splitting matrices.
"""
struct LobattoIIIAIIIBMRK{S, R, KP, LP} <: SpaceTimeMethod
    s::Int
    r::Int
    K_plus::KP
    L_plus::LP
    function LobattoIIIAIIIBMRK(s, r, K_plus, L_plus)
        si = _validate_stage_count(s, "s", 2, "LobattoIIIAIIIBMRK")
        ri = _validate_stage_count(r, "r", 2, "LobattoIIIAIIIBMRK")
        kp = _copy_validated_splitting_arg(K_plus, "K_plus"; label = "LobattoIIIAIIIBMRK")
        lp = _copy_validated_splitting_arg(L_plus, "L_plus"; label = "LobattoIIIAIIIBMRK")
        return new{si, ri, typeof(kp), typeof(lp)}(si, ri, kp, lp)
    end
end

function LobattoIIIAIIIBMRK(; s = 2, r = s, K_plus = nothing, L_plus = nothing)
    return LobattoIIIAIIIBMRK(s, r, K_plus, L_plus)
end

function LobattoIIIAIIIBMRK(s, r = s; K_plus = nothing, L_plus = nothing)
    return LobattoIIIAIIIBMRK(s, r, K_plus, L_plus)
end

function Base.:(==)(a::LobattoIIIAIIIBMRK, b::LobattoIIIAIIIBMRK)
    return a.s == b.s && a.r == b.r && a.K_plus == b.K_plus && a.L_plus == b.L_plus
end

function Base.hash(m::LobattoIIIAIIIBMRK, h::UInt)
    return hash(m.s, hash(m.r, hash(m.K_plus, hash(m.L_plus, hash(:LobattoIIIAIIIBMRK, h)))))
end

function default_solver(::LobattoIIIAIIIBMRK)
    return GeometricSolvers.Newton(; linsolve = GeometricSolvers.LUFactorization(),
        globalization = GeometricSolvers.DogLeg())
end

newton_cut(::LobattoIIIAIIIBMRK, ::Type) = nothing

function _check_vlk_zero(::Type{T}, V_L::Matrix{T}, K::Matrix{T}) where {T <: AbstractFloat}
    size(V_L, 2) == 0 && return true, zero(T)
    scale_K = _ms_pow2_scale(T, K)
    iszero(scale_K) && return true, zero(T)
    K_s = scale_K .* K
    rel = norm(transpose(V_L) * K_s) / norm(K_s)
    return rel ≤ T(64) * eps(T), rel
end

function _auto_aligned_L_splitting(::Type{T}, K::Matrix{T}, L::Matrix{T},
        Lp_init::Matrix{T}) where {T <: AbstractFloat}
    V_L = image_basis(Matrix{T}(transpose(Lp_init)))
    ok, _ = _check_vlk_zero(T, V_L, K)
    ok && return Lp_init

    # Check direct transpose flip `-L_+^T` first (swaps `U_L` and `V_L`).
    Lp_flip = Matrix{T}(-transpose(Lp_init))
    V_L_flip = image_basis(Matrix{T}(transpose(Lp_flip)))
    ok_flip, _ = _check_vlk_zero(T, V_L_flip, K)
    ok_flip && return Lp_flip

    # Build a Darboux-aligned splitting placing `V_L` inside `im(L) ∩ ker(K)`.
    Q_L = image_basis(L)
    r_L = size(Q_L, 2)
    p_L = r_L ÷ 2
    p_L == 0 && return Lp_init
    scale_K = _ms_pow2_scale(T, K)
    KQ = (scale_K .* K) * Q_L
    row_basis = image_basis(Matrix{T}(transpose(KQ)))
    null_c = _orthonormal_complement(T, row_basis)
    size(null_c, 2) ≥ p_L || return Lp_init
    V_c = Matrix{T}(null_c[:, 1:p_L])
    V_L_cand = Q_L * V_c
    scale_L = _ms_pow2_scale(T, L)
    L_s = scale_L .* L
    norm_Ls = norm(L_s)
    norm(transpose(V_L_cand) * L_s * V_L_cand) ≤ T(64) * eps(T) * norm_Ls || return Lp_init
    U_c = _orthonormal_complement(T, V_c)
    size(U_c, 2) == p_L || return Lp_init
    U_L_cand = Q_L * U_c
    norm(transpose(U_L_cand) * L_s * U_L_cand) ≤ T(64) * eps(T) * norm_Ls || return Lp_init
    return U_L_cand * (transpose(U_L_cand) * L * V_L_cand) * transpose(V_L_cand)
end

# Align an automatic `K_plus` splitting with `U_L = im(L_plus)` whenever `U_L` is a Lagrangian
# subspace of `(im(K), K)` (`U_L ⊆ im(K)`, `dim(U_L) = rank(K)/2`, isotropic for `K`). This
# uniquely and orthogonally-equivariantly selects the shared configuration polarization `U_K = U_L`.
function _auto_aligned_K_splitting(::Type{T}, K::Matrix{T}, U_L::Matrix{T},
        Kp_init::Matrix{T}) where {T <: AbstractFloat}
    Q_K = image_basis(K)
    r_K = size(Q_K, 2)
    p_K = r_K ÷ 2
    p_K == 0 && return Kp_init
    size(U_L, 2) == p_K || return Kp_init
    U_c = Matrix{T}(transpose(Q_K) * U_L)
    U_K_cand = Q_K * U_c
    norm(U_L - U_K_cand) ≤ T(64) * eps(T) * sqrt(T(p_K)) || return Kp_init
    scale_K = _ms_pow2_scale(T, K)
    K_s = scale_K .* K
    norm_Ks = norm(K_s)
    norm(transpose(U_K_cand) * K_s * U_K_cand) ≤ T(64) * eps(T) * norm_Ks || return Kp_init
    V_c = _orthonormal_complement(T, U_c)
    size(V_c, 2) == p_K || return Kp_init
    V_K_cand = Q_K * V_c
    norm(transpose(V_K_cand) * K_s * V_K_cand) ≤ T(64) * eps(T) * norm_Ks || return Kp_init
    return U_K_cand * (transpose(U_K_cand) * K * V_K_cand) * transpose(V_K_cand)
end

function _resolve_lobatto_splittings(problem::MultisymplecticPDEProblem{T},
        method::LobattoIIIAIIIBMRK, label::AbstractString) where {T <: AbstractFloat}
    _check_ms_periodic(problem, label)
    size(image_basis(problem.K), 2) ≥ 1 || throw(ArgumentError(
        "$label on MultisymplecticPDEProblem requires a nonzero time structure matrix K (got rank 0)"))
    K_plus = _validate_and_convert_splitting(
        T, method.K_plus, problem.K, "K_plus", "K"; label = label)
    L_plus = _validate_and_convert_splitting(
        T, method.L_plus, problem.L, "L_plus", "L"; label = label)
    if method.L_plus === nothing
        L_plus = _auto_aligned_L_splitting(T, problem.K, problem.L, L_plus)
    end
    U_L = image_basis(L_plus)
    V_L = image_basis(Matrix{T}(transpose(L_plus)))
    if method.K_plus === nothing
        K_plus = _auto_aligned_K_splitting(T, problem.K, U_L, K_plus)
    end
    U_K = image_basis(K_plus)
    V_K = image_basis(Matrix{T}(transpose(K_plus)))
    ok_vlk, rel_vlk = _check_vlk_zero(T, V_L, problem.K)
    ok_vlk || throw(ArgumentError(
        "$label: requires V_Lᵀ K == 0 (image(L_plusᵀ) ⊆ ker(K)); relative mismatch $rel_vlk"))
    C_K = transpose(U_K) * K_plus * V_K
    C_L = transpose(U_L) * L_plus * V_L
    W_L = _orthonormal_complement(T, V_L)
    return (; K_plus, L_plus, U_K, V_K, C_K, U_L, V_L, C_L, W_L)
end

"""
    LobattoIIIAIIIBMRKCache{ST, T} <: IntegratorCache{ST}

Cache of [`LobattoIIIAIIIBMRK`](@ref) on a periodic [`MultisymplecticPDEProblem`](@ref), storing
the validated nilpotent splitting subspaces `(U_K, V_K, C_K, U_L, V_L, C_L, W_L)`, Butcher tableaus
from `RungeKutta.TableauLobattoIIIAIIIB`, the grid state `z`, shared-node dynamical state `a`
(`2 * p_K × M`), solver unknowns `x`, preallocated residual scratch buffers, and per-step solve
statistics.
"""
mutable struct LobattoIIIAIIIBMRKCache{ST, T} <: IntegratorCache{ST}
    z::Matrix{ST}
    a::Matrix{ST}
    a_init::Matrix{T}
    x::Vector{ST}
    U_K::Matrix{ST}
    V_K::Matrix{ST}
    C_K::Matrix{ST}
    U_L::Matrix{ST}
    V_L::Matrix{ST}
    C_L::Matrix{ST}
    W_L::Matrix{ST}
    WL_UK_CK::Matrix{ST}
    WL_VK_CKt::Matrix{ST}
    WL_UL_CL::Matrix{ST}
    UKt_WL::Matrix{ST}
    VKt_WL::Matrix{ST}
    ULt_WL::Matrix{ST}
    CLt_inv_VLt::Matrix{ST}
    atA::Matrix{ST}
    atB::Matrix{ST}
    bt::Vector{ST}
    axA::Matrix{ST}
    axB::Matrix{ST}
    bx::Vector{ST}
    ct_T::Vector{T}
    cx_T::Vector{T}
    grad_w_inv_cnt::Vector{ST}
    Z_buf::Vector{ST}
    grad_buf::Vector{ST}
    f_neg_buf::Vector{ST}
    bP_buf::Vector{ST}
    grad_w_acc::Array{ST, 3}
    lQ_cell::Array{ST, 4}
    bQ1_buf::Vector{ST}
    bQm_buf::Vector{ST}
    z_s_buf::Vector{ST}
    residual_scratch::Vector{ST}
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    t::T
    t0_T::T
    grid::Vector{T}
    xs::Vector{T}
    N::Int
    M::Int
    n::Int
    s::Int
    r::Int
    p_K::Int
    p_L::Int
    n_w::Int
    dt::ST
    dx::ST
    dt_T::T
    dx_T::T
end

@inline function _lobatto_node_index(j::Int, m::Int, N::Int, r::Int, p_L::Int)
    p_L == 0 && return j
    if m == r
        j_next = j == N ? 1 : j + 1
        return (j_next - 1) * (r - 1) + 1
    end
    return (j - 1) * (r - 1) + m
end

function Cache{ST}(problem::MultisymplecticPDEProblem{T},
        method::LobattoIIIAIIIBMRK{S, R}; kwargs...) where {ST, T, S, R}
    sub = _resolve_lobatto_splittings(problem, method, "LobattoIIIAIIIBMRK")
    _ms_step_inverses(problem, "LobattoIIIAIIIBMRK")
    grid = collect(xgrid(problem))
    N = length(grid)
    n = state_dim(problem)
    p_K = size(sub.U_K, 2)
    p_L = size(sub.U_L, 2)
    n_w = n - p_L
    M = p_L > 0 ? N * (R - 1) : N
    dt_T = timestep(problem)
    dx_T = (xspan(problem)[2] - xspan(problem)[1]) / T(N)

    atA_T, atB_T, bt_T, ct_T = _tableau_lobatto(T, Val(S))
    axA_T, axB_T, bx_T, cx_T = _tableau_lobatto(T, Val(R))

    xs = if p_L == 0 || R == 2
        copy(grid)
    else
        pts = Vector{T}(undef, M)
        for j in 1:N, m in 1:(R - 1)

            pts[(j - 1) * (R - 1) + m] = grid[j] + cx_T[m] * dx_T
        end
        pts
    end

    # Precompute `a_init` for `R >= 3 && p_L > 0` so `integrate_step!` never invokes user
    # `ics_function`.
    a_init = zeros(T, 2 * p_K, M)
    if p_L > 0 && R ≥ 3
        Z0 = _eval_mrk_ics(T, problem, xs, "LobattoIIIAIIIBMRK")
        for q in 1:M
            for c in 1:p_K
                aq = zero(T)
                ap = zero(T)
                for k in 1:n
                    zk = Z0[q, k]
                    aq += sub.U_K[k, c] * zk
                    ap += sub.V_K[k, c] * zk
                end
                a_init[c, q] = aq
                a_init[p_K + c, q] = ap
            end
        end
    end

    # Precompute small subspace operators in `T`, then convert to `ST`.
    WL_UK_CK_T = transpose(sub.W_L) * (sub.U_K * sub.C_K)
    WL_VK_CKt_T = transpose(sub.W_L) * (sub.V_K * transpose(sub.C_K))
    WL_UL_CL_T = p_L > 0 ? transpose(sub.W_L) * (sub.U_L * sub.C_L) : zeros(T, n_w, 0)
    UKt_WL_T = transpose(sub.U_K) * sub.W_L
    VKt_WL_T = transpose(sub.V_K) * sub.W_L
    ULt_WL_T = p_L > 0 ? transpose(sub.U_L) * sub.W_L : zeros(T, 0, n_w)
    CLt_inv_VLt_T = if p_L > 0
        e_cl, cl_zero = _ms_pow2_shift(T, sub.C_L)
        cl_zero && throw(ArgumentError(
            "LobattoIIIAIIIBMRK: reduced spatial splitting factor C_L is zero"))
        CLt_scaled = ldexp.(Matrix{T}(transpose(sub.C_L)), e_cl)
        res_cl = ldexp.(inv(CLt_scaled) * transpose(sub.V_L), e_cl)
        all(isfinite, res_cl) || throw(ArgumentError(
            "LobattoIIIAIIIBMRK: (C_Lᵀ)⁻¹ V_Lᵀ is not finite in $T"))
        res_cl
    else
        zeros(T, 0, n)
    end

    grad_w_inv_cnt = Vector{ST}(undef, M)
    if p_L == 0
        fill!(grad_w_inv_cnt, one(ST))
    else
        half_st = inv(ST(2))
        for j in 1:N, m in 1:(R - 1)

            q = (j - 1) * (R - 1) + m
            grad_w_inv_cnt[q] = m == 1 ? half_st : one(ST)
        end
    end

    st_iq = n + 2 * p_K
    nunk = S * M * st_iq + N * S * p_L
    nscratch = ST === T ? nunk : 0
    t0_T = first(timespan(problem))

    return LobattoIIIAIIIBMRKCache{ST, T}(
        zeros(ST, N, n),
        zeros(ST, 2 * p_K, M),
        a_init,
        zeros(ST, nunk),
        convert(Matrix{ST}, sub.U_K),
        convert(Matrix{ST}, sub.V_K),
        convert(Matrix{ST}, sub.C_K),
        convert(Matrix{ST}, sub.U_L),
        convert(Matrix{ST}, sub.V_L),
        convert(Matrix{ST}, sub.C_L),
        convert(Matrix{ST}, sub.W_L),
        convert(Matrix{ST}, WL_UK_CK_T),
        convert(Matrix{ST}, WL_VK_CKt_T),
        convert(Matrix{ST}, WL_UL_CL_T),
        convert(Matrix{ST}, UKt_WL_T),
        convert(Matrix{ST}, VKt_WL_T),
        convert(Matrix{ST}, ULt_WL_T),
        convert(Matrix{ST}, CLt_inv_VLt_T),
        convert(Matrix{ST}, atA_T),
        convert(Matrix{ST}, atB_T),
        convert(Vector{ST}, bt_T),
        convert(Matrix{ST}, axA_T),
        convert(Matrix{ST}, axB_T),
        convert(Vector{ST}, bx_T),
        ct_T,
        cx_T,
        grad_w_inv_cnt,
        zeros(ST, n),
        zeros(ST, n),
        zeros(ST, n),
        zeros(ST, p_L),
        zeros(ST, n_w, S, M),
        zeros(ST, p_L, R, S, N),
        zeros(ST, p_L),
        zeros(ST, p_L),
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
        t0_T,
        t0_T,
        grid,
        xs,
        N,
        M,
        n,
        S,
        R,
        p_K,
        p_L,
        n_w,
        convert(ST, dt_T),
        convert(ST, dx_T),
        dt_T,
        dx_T)
end

function CacheType(ST, ::MultisymplecticPDEProblem{T}, ::LobattoIIIAIIIBMRK) where {T}
    return LobattoIIIAIIIBMRKCache{ST, T}
end

function _mrk_read_initial_level!(c::LobattoIIIAIIIBMRKCache{ST}, sol) where {ST}
    N, M, n, r, p_K, p_L = c.N, c.M, c.n, c.r, c.p_K, c.p_L
    U_K = c.U_K
    V_K = c.V_K
    z = c.z
    a = c.a
    sz = sol.z
    for i in 1:n, j in 1:N

        z[j, i] = sz[(i - 1) * N + j]
    end
    if p_L == 0 || r == 2
        for q in 1:M
            for k_idx in 1:p_K
                aq = zero(ST)
                ap = zero(ST)
                for i in 1:n
                    zi = z[q, i]
                    aq += U_K[i, k_idx] * zi
                    ap += V_K[i, k_idx] * zi
                end
                a[k_idx, q] = aq
                a[p_K + k_idx, q] = ap
            end
        end
    else
        a_init = c.a_init
        for k in eachindex(a)
            a[k] = convert(ST, a_init[k])
        end
    end
    return nothing
end

function initial_guess!(sol, history, params,
        int::GeometricIntegrator{<:LobattoIIIAIIIBMRK, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _mrk_read_initial_level!(c, sol)
    N, M, n, s, r, p_K, p_L, n_w = c.N, c.M, c.n, c.s, c.r, c.p_K, c.p_L, c.n_w
    U_K = c.U_K
    V_K = c.V_K
    V_L = c.V_L
    W_L = c.W_L
    a = c.a
    z = c.z
    x = c.x
    Z_buf = c.Z_buf
    T = eltype(x)
    st_iq = n + 2 * p_K
    off_bP = s * M * st_iq
    fill!(x, zero(T))

    for q in 1:M
        # Reconstruct node state in `im(K)` from `a[:, q]`, plus `im(K)^⊥` from `z[j, :]`.
        j_cell = p_L == 0 ? q : cld(q, r - 1)
        for i in 1:n
            Z_buf[i] = z[j_cell, i]
        end
        for k_idx in 1:p_K
            uq = zero(T)
            vp = zero(T)
            for i in 1:n
                zi = Z_buf[i]
                uq += U_K[i, k_idx] * zi
                vp += V_K[i, k_idx] * zi
            end
            du = a[k_idx, q] - uq
            dv = a[p_K + k_idx, q] - vp
            for i in 1:n
                Z_buf[i] += U_K[i, k_idx] * du + V_K[i, k_idx] * dv
            end
        end
        for i in 1:s
            base = ((q - 1) * s + (i - 1)) * st_iq
            for row in 1:n_w
                acc = zero(T)
                for k in 1:n
                    acc += W_L[k, row] * Z_buf[k]
                end
                x[base + row] = acc
            end
        end
    end
    if p_L > 0
        for j in 1:N
            for col in 1:p_L
                acc = zero(T)
                for k in 1:n
                    acc += V_L[k, col] * z[j, k]
                end
                for i in 1:s
                    x[off_bP + ((j - 1) * s + (i - 1)) * p_L + col] = acc
                end
            end
        end
    end
    return nothing
end

function _lobatto_mrk_residual!(b::AbstractVector{ST}, x::AbstractVector{ST},
        c::LobattoIIIAIIIBMRKCache{ST, T}, problem::MultisymplecticPDEProblem{T},
        sol) where {ST, T}
    Base.require_one_based_indexing(b, x)
    nunk = length(c.x)
    length(b) == nunk || throw(DimensionMismatch(
        "residual!: output vector b has length $(length(b)), expected $nunk"))
    length(x) == nunk || throw(DimensionMismatch(
        "residual!: input vector x has length $(length(x)), expected $nunk"))
    mightalias(b, x) && throw(ArgumentError(
        "residual!: output vector b must not alias input vector x"))
    N, M, n, s, r, p_K, p_L, n_w = c.N, c.M, c.n, c.s, c.r, c.p_K, c.p_L, c.n_w
    st_iq = n + 2 * p_K
    off_bP = s * M * st_iq
    V_L = c.V_L
    W_L = c.W_L
    WL_UK_CK = c.WL_UK_CK
    WL_VK_CKt = c.WL_VK_CKt
    WL_UL_CL = c.WL_UL_CL
    UKt_WL = c.UKt_WL
    VKt_WL = c.VKt_WL
    ULt_WL = c.ULt_WL
    CLt_inv_VLt = c.CLt_inv_VLt
    atA = c.atA
    atB = c.atB
    axA = c.axA
    axB = c.axB
    bx = c.bx
    a = c.a
    dt = c.dt
    dx = c.dx
    dt_T = c.dt_T
    dx_T = c.dx_T
    ct_T = c.ct_T
    cx_T = c.cx_T
    grid = c.grid
    xs = c.xs
    grad_w_inv_cnt = c.grad_w_inv_cnt
    Z_buf = c.Z_buf
    grad_buf = c.grad_buf
    f_neg_buf = c.f_neg_buf
    bP_buf = c.bP_buf
    grad_w_acc = c.grad_w_acc
    lQ_cell = c.lQ_cell
    bQ1_buf = c.bQ1_buf
    bQm_buf = c.bQm_buf
    H = problem.hamiltonian
    params = problem.params
    if problem.forcing !== nothing && sol === nothing
        throw(ArgumentError(
            "residual!: forced MultisymplecticPDEProblem requires a solution state carrying sol.t"))
    end
    t0 = problem.forcing === nothing ? zero(T) :
         _validated_mrk_sol_time(sol, T, "residual!") - dt_T

    fill!(grad_w_acc, zero(ST))

    # Pass 1: evaluate `∇S(Z) + f` at all cell stages and compute `l_{Q; i, j, m}` + `W_L^T(∇S + f)`.
    if p_L > 0
        for j in 1:N, i in 1:s

            ti = problem.forcing === nothing ? zero(T) : t0 + ct_T[i] * dt_T
            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            for m in 1:r
                q = _lobatto_node_index(j, m, N, r, p_L)
                base_iq = ((q - 1) * s + (i - 1)) * st_iq

                # bP_{i, j, m} = bP_{j, i} + Δx ∑_{m'} a^x_{B, m, m'} l_{P; i, node(j, m')}
                for col in 1:p_L
                    acc = x[bP_off + col]
                    for mp in 1:r
                        qp = _lobatto_node_index(j, mp, N, r, p_L)
                        lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                        acc += dx * axB[m, mp] * x[lp_off + col]
                    end
                    bP_buf[col] = acc
                end

                # Z_{i, j, m} = W_L w_{i, q} + V_L bP_{i, j, m}
                for k in 1:n
                    acc = zero(ST)
                    for row in 1:n_w
                        acc += W_L[k, row] * x[base_iq + row]
                    end
                    for col in 1:p_L
                        acc += V_L[k, col] * bP_buf[col]
                    end
                    Z_buf[k] = acc
                end

                xm = grid[j] + cx_T[m] * dx_T
                gradient_S!(grad_buf, H, Z_buf, point_parameters(params, xm))
                if problem.forcing !== nothing
                    _add_ms_forcing_to_grad!(
                        grad_buf, f_neg_buf, problem.forcing, ti, xm, params, n)
                end

                # l_{Q; i, j, m} = -(C_L^T)^{-1} V_L^T (∇S + f)
                for col in 1:p_L
                    acc = zero(ST)
                    for k in 1:n
                        acc += CLt_inv_VLt[col, k] * grad_buf[k]
                    end
                    lQ_cell[col, m, i, j] = -acc
                end

                # Accumulate `W_L^T (∇S + f)` at shared node `(i, q)`
                for row in 1:n_w
                    acc = zero(ST)
                    for k in 1:n
                        acc += W_L[k, row] * grad_buf[k]
                    end
                    grad_w_acc[row, i, q] += acc
                end
            end
        end
    else
        for q in 1:M, i in 1:s

            ti = problem.forcing === nothing ? zero(T) : t0 + ct_T[i] * dt_T
            base_iq = ((q - 1) * s + (i - 1)) * st_iq
            for k in 1:n
                Z_buf[k] = x[base_iq + k]
            end
            gradient_S!(grad_buf, H, Z_buf, point_parameters(params, xs[q]))
            if problem.forcing !== nothing
                _add_ms_forcing_to_grad!(
                    grad_buf, f_neg_buf, problem.forcing, ti, xs[q], params, n)
            end
            for row in 1:n_w
                acc = zero(ST)
                for k in 1:n
                    acc += W_L[k, row] * grad_buf[k]
                end
                grad_w_acc[row, i, q] = acc
            end
        end
    end

    # Pass 2: shared-node `V_L^⊥`-PDE rows and time Lobatto IIIA/IIIB stage rows.
    for q in 1:M
        inv_cnt = grad_w_inv_cnt[q]
        for i in 1:s
            base = ((q - 1) * s + (i - 1)) * st_iq
            kQ_off = base + n_w
            kP_off = base + n_w + p_K
            lP_off = base + n_w + 2 * p_K

            # V_L^⊥ PDE rows
            for row in 1:n_w
                lhs = zero(ST)
                for col in 1:p_K
                    lhs += WL_UK_CK[row, col] * x[kP_off + col] -
                           WL_VK_CKt[row, col] * x[kQ_off + col]
                end
                for col in 1:p_L
                    lhs += WL_UL_CL[row, col] * x[lP_off + col]
                end
                b[base + row] = lhs - grad_w_acc[row, i, q] * inv_cnt
            end

            # Time Lobatto IIIA (`a_Q`) and IIIB (`a_P`) stage rows
            for col in 1:p_K
                uq = zero(ST)
                vp = zero(ST)
                for row in 1:n_w
                    w_val = x[base + row]
                    uq += UKt_WL[col, row] * w_val
                    vp += VKt_WL[col, row] * w_val
                end
                r_aQ = uq - a[col, q]
                r_aP = vp - a[p_K + col, q]
                for ip in 1:s
                    bp = ((q - 1) * s + (ip - 1)) * st_iq
                    r_aQ -= dt * atA[i, ip] * x[bp + n_w + col]
                    r_aP -= dt * atB[i, ip] * x[bp + n_w + p_K + col]
                end
                b[kQ_off + col] = r_aQ
                b[kP_off + col] = r_aP
            end
        end
    end

    # Pass 3: space Lobatto IIIA stage rows (`m = 2:r`) and Lobatto IIIB face continuity rows.
    if p_L > 0
        for j in 1:N, i in 1:s

            q1 = _lobatto_node_index(j, 1, N, r, p_L)
            base_1 = ((q1 - 1) * s + (i - 1)) * st_iq
            for col in 1:p_L
                acc = zero(ST)
                for row in 1:n_w
                    acc += ULt_WL[col, row] * x[base_1 + row]
                end
                bQ1_buf[col] = acc
            end

            for m in 2:r
                qm = _lobatto_node_index(j, m, N, r, p_L)
                base_m = ((qm - 1) * s + (i - 1)) * st_iq
                for col in 1:p_L
                    acc = zero(ST)
                    for row in 1:n_w
                        acc += ULt_WL[col, row] * x[base_m + row]
                    end
                    bQm_buf[col] = acc
                end
                q_slot = _lobatto_node_index(j, m - 1, N, r, p_L)
                slot_off = ((q_slot - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                for col in 1:p_L
                    acc = bQm_buf[col] - bQ1_buf[col]
                    for mp in 1:r
                        acc -= dx * axA[m, mp] * lQ_cell[col, mp, i, j]
                    end
                    b[slot_off + col] = acc
                end
            end

            # Space Lobatto IIIB face continuity: b_{P; j+1, i} - b_{P; j, i} - Δx ∑ b_m^x l_{P; i, node(j, m)} = 0
            j_next = j == N ? 1 : j + 1
            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            bPn_off = off_bP + ((j_next - 1) * s + (i - 1)) * p_L
            for col in 1:p_L
                acc = x[bPn_off + col] - x[bP_off + col]
                for mp in 1:r
                    qp = _lobatto_node_index(j, mp, N, r, p_L)
                    lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                    acc -= dx * bx[mp] * x[lp_off + col]
                end
                b[bP_off + col] = acc
            end
        end
    end
    return nothing
end

function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::GeometricIntegrator{<:LobattoIIIAIIIBMRK, <:MultisymplecticPDEProblem}) where {
        ST}
    data = cache(int)
    c = cache(int, ST)
    if c !== data
        copyto!(c.z, data.z)
        copyto!(c.a, data.a)
    end
    _lobatto_mrk_residual!(b, x, c, problem(int), sol)
    return nothing
end

function update!(sol, params, x::AbstractVector{ST},
        int::GeometricIntegrator{<:LobattoIIIAIIIBMRK, <:MultisymplecticPDEProblem}) where {
        ST}
    c = cache(int, ST)
    Base.require_one_based_indexing(x)
    nunk = length(c.x)
    length(x) == nunk || throw(DimensionMismatch(
        "update!: input vector x has length $(length(x)), expected $nunk"))
    N, M, n, s, r, p_K, p_L, n_w = c.N, c.M, c.n, c.s, c.r, c.p_K, c.p_L, c.n_w
    sz = sol.z
    Base.require_one_based_indexing(sz)
    length(sz) == N * n || throw(DimensionMismatch(
        "update!: sol.z has length $(length(sz)), expected $(N * n)"))
    t_new = _validated_mrk_sol_time(sol, typeof(c.t))
    st_iq = n + 2 * p_K
    off_bP = s * M * st_iq
    U_K = c.U_K
    V_K = c.V_K
    V_L = c.V_L
    W_L = c.W_L
    bt = c.bt
    dt = c.dt
    a = c.a
    z = c.z
    z_s = c.z_s_buf

    # Advance shared-node time-face state `(a_Q, a_P)` to `t^{n+1}`.
    for q in 1:M
        for col in 1:p_K
            daQ = zero(ST)
            daP = zero(ST)
            for i in 1:s
                base = ((q - 1) * s + (i - 1)) * st_iq
                daQ += bt[i] * x[base + n_w + col]
                daP += bt[i] * x[base + n_w + p_K + col]
            end
            a[col, q] += dt * daQ
            a[p_K + col, q] += dt * daP
        end
    end

    # Reconstruct grid state `z[j, :]` at `grid[1:N]` using updated `(a_Q, a_P)` in `im(K)` and
    # the `c_s^t = 1` stage `(w_{s, q}, b_{P; j, s})` in `im(K)^⊥`.
    for j in 1:N
        q = _lobatto_node_index(j, 1, N, r, p_L)
        base_s = ((q - 1) * s + (s - 1)) * st_iq
        bP_s_off = off_bP + ((j - 1) * s + (s - 1)) * p_L

        for k in 1:n
            acc = zero(ST)
            for row in 1:n_w
                acc += W_L[k, row] * x[base_s + row]
            end
            for col in 1:p_L
                acc += V_L[k, col] * x[bP_s_off + col]
            end
            z_s[k] = acc
        end

        # Replace `im(K)` projection with `U_K * a_Q[:, q] + V_K * a_P[:, q]`.
        for col in 1:p_K
            uq = zero(ST)
            vp = zero(ST)
            for k in 1:n
                uq += U_K[k, col] * z_s[k]
                vp += V_K[k, col] * z_s[k]
            end
            du = a[col, q] - uq
            dv = a[p_K + col, q] - vp
            for k in 1:n
                z_s[k] += U_K[k, col] * du + V_K[k, col] * dv
            end
        end

        for k in 1:n
            z[j, k] = z_s[k]
            sz[(k - 1) * N + j] = z_s[k]
        end
    end
    c.t = t_new
    c.steps += 1
    return nothing
end

# ---- Shared MRK cache interface & specialized cache accessors ----------------

const _MSRKCache{ST, T} = Union{
    GaussLegendreMRKCache{ST, T}, LobattoIIIAIIIBMRKCache{ST, T}}

function _residual_scratch(c::_MSRKCache{T}, x::AbstractVector{T}) where {T}
    return resize!(c.residual_scratch, length(x))
end

nlsolution(c::_MSRKCache) = c.x

function Base.show(io::IO, c::_MSRKCache{ST}) where {ST}
    print(io, "$(nameof(typeof(c))){$ST} with $(length(c.x)) unknowns")
end

function reset!(c::_MSRKCache)
    c.steps = 0
    c.t = c.t0_T
    empty!(c.iterations)
    empty!(c.residuals)
    empty!(c.initial_residuals)
    empty!(c.bounds)
    empty!(c.converged)
    return nothing
end

function solve_stats(c::_MSRKCache)
    return (; iterations = c.iterations, residuals = c.residuals,
        initial_residuals = c.initial_residuals, bounds = c.bounds, converged = c.converged)
end

top_trace(c::_MSRKCache) = (z = vec(c.z), a = vec(c.a), t = c.t)

function integrate_step!(sol, history, params,
        int::GeometricIntegrator{
            <:Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, <:MultisymplecticPDEProblem})
    c = cache(int)
    c.steps == 0 && _mrk_read_initial_level!(c, sol)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol, params, int)
    status = solve_bounded!(int, sol, params, β)
    ends_run(status) && return status
    rf = step_residual(solver(int).prob, status, x, sol, params, int)
    record_step!(c, status, rf, r₀, β, solver(int).options)
    update!(sol, params, x, int)
    return status
end

@inline function cache(
        int::GeometricIntegrator{
            <:Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, <:MultisymplecticPDEProblem},
        ::Type{ST}) where {ST}
    return int.caches[ST]
end

@inline function cache(
        int::GeometricIntegrator{
        <:Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, <:MultisymplecticPDEProblem{T}}) where {
        T}
    return cache(int, T)
end

# ---- Exact linearised tangent propagation & discrete 2-form residuals --------

# Solve one nonlinear MRK step from dynamical bottom state `a0` (seeding `c.z` from optional
# grid state `z0`, else `problem.ics` on the first call, and updating `c.z` after convergence)
# using a prebuilt integrator `int`, returning the converged stage solution vector `x`.
function _mrk_solve_base_step!(
        int::GeometricIntegrator{
            <:Union{GaussLegendreMRK, LobattoIIIAIIIBMRK}, <:MultisymplecticPDEProblem{T}},
        a0::AbstractVector{T}, t_end::T,
        z0::Union{Nothing, AbstractVector{T}} = nothing) where {T <: AbstractFloat}
    c = cache(int)
    prob = problem(int)
    if z0 !== nothing
        copyto!(c.z, z0)
    elseif c.steps == 0
        copyto!(c.z, prob.ics)
    end
    copyto!(c.a, a0)
    c.steps = 1
    sol_state = State(t_end, (z = AlgebraicVariable(vec(copy(c.z))),))
    initial_guess!(sol_state, nothing, prob.params, int)
    x = nlsolution(int)
    r₀, β = step_residual_and_bound(x, sol_state, prob.params, int)
    status = solve_bounded!(int, sol_state, prob.params, β)
    ends_run(status) && throw(ArgumentError(
        "multisymplectic_residual: base nonlinear step failed with status $(status.code)"))
    rf = step_residual(solver(int).prob, status, x, sol_state, prob.params, int)
    converged = status.code == GeometricSolvers.SUCCESS && all(isfinite, x) &&
                step_converged(rf, r₀, β, solver(int).options)
    converged || throw(ArgumentError(
        "multisymplectic_residual: base nonlinear step failed to converge (status $(status.code), residual $rf)"))
    x_star = copy(x)
    update!(sol_state, prob.params, x_star, int)
    return x_star
end

# Propagate two bottom-level dynamical tangents `(δa1_0, δa2_0)` (`N * r * r_K`) through one
# linearised `GaussLegendreMRK` step around stage vector `x_star`, returning top tangents
# `(δa1_1, δa2_1)` and spatial face tangents `(δb1, δb2)` (each `r_L × s × N`).
function _gauss_mrk_tangent_step(problem::MultisymplecticPDEProblem{T},
        c::GaussLegendreMRKCache{T, T}, x_star::Vector{T},
        δa1_0::AbstractVector{T}, δa2_0::AbstractVector{T}) where {T <: AbstractFloat}
    N, n, s, r, r_K, r_L = c.N, c.n, c.s, c.r, c.r_K, c.r_L
    bs = s * r * n + s * r_L
    nunk = N * bs
    inv_dt = c.inv_dt
    inv_dx = c.inv_dx
    at_inv = c.at_inv
    ax_inv = c.ax_inv
    bet_t = c.bet_t
    bet_x = c.bet_x
    Q_K = c.Q_K
    Q_L = c.Q_L
    QK_Kt = c.QK_Ktilde
    QL_Lt = c.QL_Ltilde
    K_mat = problem.K
    L_mat = problem.L
    x_nodes = c.x_nodes
    H_obj = problem.hamiltonian
    params = problem.params

    at_inv_rowsum = [sum(at_inv[i, ip] for ip in 1:s) for i in 1:s]
    ax_inv_rowsum = [sum(ax_inv[m, mp] for mp in 1:r) for m in 1:r]
    bet_x_sum = sum(bet_x)

    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    nnz_est = N * (s * r * (s + r) * n * n + 3 * s * r * n * r_L + 2 * s * r_L)
    sizehint!(I_idx, nnz_est)
    sizehint!(J_idx, nnz_est)
    sizehint!(V_val, nnz_est)
    B = zeros(T, nunk, 2)

    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    Z_buf = Vector{T}(undef, n)
    z_dual = Vector{Dual{TT, T, 1}}(undef, n)
    g_dual = Vector{Dual{TT, T, 1}}(undef, n)
    H_mat = Matrix{T}(undef, n, n)

    for j in 1:N
        off = (j - 1) * bs
        j_next = j == N ? 1 : j + 1
        off_next = (j_next - 1) * bs

        for i in 1:s, m in 1:r

            z_off = off + ((i - 1) * r + (m - 1)) * n
            for k in 1:n
                Z_buf[k] = x_star[z_off + k]
            end
            _ms_hamiltonian_hessian!(
                H_mat, H_obj, Z_buf, point_parameters(params, x_nodes[m, j]), z_dual, g_dual)

            # Time coupling `(1/Δt) (a^t)^{-1}_{i, i'} K` for `i' in 1:s`
            for ip in 1:s
                zip_off = off + ((ip - 1) * r + (m - 1)) * n
                fac_t = inv_dt * at_inv[i, ip]
                for col in 1:n, row in 1:n

                    val = fac_t * K_mat[row, col]
                    if ip == i
                        val -= H_mat[row, col]
                        if r_L > 0
                            val += inv_dx * ax_inv[m, m] * L_mat[row, col]
                        end
                    end
                    if !iszero(val)
                        push!(I_idx, z_off + row)
                        push!(J_idx, zip_off + col)
                        push!(V_val, val)
                    end
                end
            end

            # Space coupling `(1/Δx) (a^x)^{-1}_{m, m'} L` for `m' != m`
            if r_L > 0
                for mp in 1:r
                    mp == m && continue
                    zmp_off = off + ((i - 1) * r + (mp - 1)) * n
                    fac_x = inv_dx * ax_inv[m, mp]
                    for col in 1:n, row in 1:n

                        val = fac_x * L_mat[row, col]
                        if !iszero(val)
                            push!(I_idx, z_off + row)
                            push!(J_idx, zmp_off + col)
                            push!(V_val, val)
                        end
                    end
                end

                # Face coupling `-(1/Δx) (∑_{m'} (a^x)^{-1}_{m, m'}) Q_L L̃` vs `δb_{j, i}`
                b_off = off + s * r * n + (i - 1) * r_L
                fac_b = -inv_dx * ax_inv_rowsum[m]
                for q in 1:r_L, row in 1:n

                    val = fac_b * QL_Lt[row, q]
                    if !iszero(val)
                        push!(I_idx, z_off + row)
                        push!(J_idx, b_off + q)
                        push!(V_val, val)
                    end
                end
            end

            # RHS: `+(1/Δt) (∑_{i'} (a^t)^{-1}_{i, i'}) Q_K K̃ δa_{j, m}^0`
            fac_rhs = inv_dt * at_inv_rowsum[i]
            a_base = ((j - 1) * r + (m - 1)) * r_K
            for row in 1:n
                s1 = zero(T)
                s2 = zero(T)
                for q in 1:r_K
                    c_rq = QK_Kt[row, q]
                    s1 += c_rq * δa1_0[a_base + q]
                    s2 += c_rq * δa2_0[a_base + q]
                end
                B[z_off + row, 1] = fac_rhs * s1
                B[z_off + row, 2] = fac_rhs * s2
            end
        end

        # Spatial face continuity rows (scaled by 1/Δx to match cell PDE scaling)
        if r_L > 0
            c_self = inv_dx * (bet_x_sum - one(T))
            for i in 1:s
                b_off = off + s * r * n + (i - 1) * r_L
                bn_off = off_next + s * r * n + (i - 1) * r_L
                for q in 1:r_L
                    r_face = b_off + q
                    push!(I_idx, r_face)
                    push!(J_idx, bn_off + q)
                    push!(V_val, inv_dx)
                    if !iszero(c_self)
                        push!(I_idx, r_face)
                        push!(J_idx, b_off + q)
                        push!(V_val, c_self)
                    end
                    for mp in 1:r
                        zmp_off = off + ((i - 1) * r + (mp - 1)) * n
                        bm = -inv_dx * bet_x[mp]
                        for col in 1:n
                            val = bm * Q_L[col, q]
                            if !iszero(val)
                                push!(I_idx, r_face)
                                push!(J_idx, zmp_off + col)
                                push!(V_val, val)
                            end
                        end
                    end
                end
            end
        end
    end

    A = sparse(I_idx, J_idx, V_val, nunk, nunk)
    X = _solve_ms_tangent!(A, B)

    ndyn = N * r * r_K
    δa1_1 = Vector{T}(undef, ndyn)
    δa2_1 = Vector{T}(undef, ndyn)
    δb1 = Array{T, 3}(undef, r_L, s, N)
    δb2 = Array{T, 3}(undef, r_L, s, N)

    for j in 1:N
        off = (j - 1) * bs
        for m in 1:r
            a_base = ((j - 1) * r + (m - 1)) * r_K
            for q in 1:r_K
                a1_0 = δa1_0[a_base + q]
                a2_0 = δa2_0[a_base + q]
                acc1 = a1_0
                acc2 = a2_0
                for ip in 1:s
                    z_off = off + ((ip - 1) * r + (m - 1)) * n
                    qz1 = zero(T)
                    qz2 = zero(T)
                    for k in 1:n
                        qk = Q_K[k, q]
                        qz1 += qk * X[z_off + k, 1]
                        qz2 += qk * X[z_off + k, 2]
                    end
                    acc1 += bet_t[ip] * (qz1 - a1_0)
                    acc2 += bet_t[ip] * (qz2 - a2_0)
                end
                δa1_1[a_base + q] = acc1
                δa2_1[a_base + q] = acc2
            end
        end
        for i in 1:s
            b_off = off + s * r * n + (i - 1) * r_L
            for q in 1:r_L
                δb1[q, i, j] = X[b_off + q, 1]
                δb2[q, i, j] = X[b_off + q, 2]
            end
        end
    end
    return δa1_1, δa2_1, δb1, δb2
end

# Cellwise discrete multisymplectic 2-form residual for `GaussLegendreMRK`:
#   r_j = (1/Δt) ∑_{m=1}^r b_m^x (ω_{j, m}^{n+1} - ω_{j, m}^n)
#       + (1/Δx) ∑_{i=1}^s b_i^t (κ_{j+1, i} - κ_{j, i})
function _gauss_mrk_form_residual!(out::AbstractVector{T},
        c::GaussLegendreMRKCache{T, T}, bt::Vector{T}, bx::Vector{T},
        δa1_0::AbstractVector{T}, δa1_1::AbstractVector{T},
        δa2_0::AbstractVector{T}, δa2_1::AbstractVector{T},
        δb1::Array{T, 3}, δb2::Array{T, 3};
        e1::Int = 0, e2::Int = 0) where {T <: AbstractFloat}
    N, s, r, r_K, r_L = c.N, c.s, c.r, c.r_K, c.r_L
    K_tilde = c.K_tilde
    L_tilde = c.L_tilde
    inv_dt = c.inv_dt
    inv_dx = c.inv_dx

    κ = Matrix{T}(undef, s, N)
    for j in 1:N, i in 1:s

        acc_k = zero(T)
        for col in 1:r_L
            v2 = δb2[col, i, j]
            tmp = zero(T)
            for row in 1:r_L
                tmp += δb1[row, i, j] * L_tilde[row, col]
            end
            acc_k += tmp * v2
        end
        κ[i, j] = acc_k
    end

    for j in 1:N
        j_next = j == N ? 1 : j + 1
        t_sum = zero(T)
        for m in 1:r
            a_base = ((j - 1) * r + (m - 1)) * r_K
            ω0 = zero(T)
            ω1 = zero(T)
            for col in 1:r_K
                v0 = δa2_0[a_base + col]
                v1 = δa2_1[a_base + col]
                tmp0 = zero(T)
                tmp1 = zero(T)
                for row in 1:r_K
                    krc = K_tilde[row, col]
                    tmp0 += δa1_0[a_base + row] * krc
                    tmp1 += δa1_1[a_base + row] * krc
                end
                ω0 += tmp0 * v0
                ω1 += tmp1 * v1
            end
            t_sum += bx[m] * (ω1 - ω0)
        end
        x_sum = zero(T)
        for i in 1:s
            x_sum += bt[i] * (κ[i, j_next] - κ[i, j])
        end
        val = t_sum * inv_dt + x_sum * inv_dx
        if e1 != 0 || e2 != 0
            val = _ms_unscale_pair(val, e1, e2)
        end
        out[j] = val
    end
    return out
end

# Propagate two bottom-level dynamical tangents `(δa1_0, δa2_0)` (`M * 2 * p_K`) through one
# linearised `LobattoIIIAIIIBMRK` step around stage vector `x_star`, returning top tangents
# `(δa1_1, δa2_1)` and spatial face tangents `(δbQ1, δbP1, δbQ2, δbP2)` (each `p_L × s × N`).
function _lobatto_mrk_tangent_step(problem::MultisymplecticPDEProblem{T},
        c::LobattoIIIAIIIBMRKCache{T, T}, x_star::Vector{T},
        δa1_0::AbstractVector{T}, δa2_0::AbstractVector{T}) where {T <: AbstractFloat}
    N, M, n, s, r, p_K, p_L, n_w = c.N, c.M, c.n, c.s, c.r, c.p_K, c.p_L, c.n_w
    st_iq = n + 2 * p_K
    off_bP = s * M * st_iq
    nunk = off_bP + N * s * p_L
    V_L = c.V_L
    W_L = c.W_L
    WL_UK_CK = c.WL_UK_CK
    WL_VK_CKt = c.WL_VK_CKt
    WL_UL_CL = c.WL_UL_CL
    UKt_WL = c.UKt_WL
    VKt_WL = c.VKt_WL
    ULt_WL = c.ULt_WL
    CLt_inv_VLt = c.CLt_inv_VLt
    atA = c.atA
    atB = c.atB
    bt = c.bt
    axA = c.axA
    axB = c.axB
    bx = c.bx
    dt = c.dt
    dx = c.dx
    grid = c.grid
    xs = c.xs
    cx_T = c.cx_T
    dx_T = c.dx_T
    grad_w_inv_cnt = c.grad_w_inv_cnt
    H_obj = problem.hamiltonian
    params = problem.params

    I_idx = Int[]
    J_idx = Int[]
    V_val = T[]
    nnz_est = nunk * 16
    sizehint!(I_idx, nnz_est)
    sizehint!(J_idx, nnz_est)
    sizehint!(V_val, nnz_est)
    B = zeros(T, nunk, 2)

    TT = Tag{typeof(_ms_hamiltonian_hessian!), T}
    Z_buf = Vector{T}(undef, n)
    bP_buf = Vector{T}(undef, p_L)
    z_dual = Vector{Dual{TT, T, 1}}(undef, n)
    g_dual = Vector{Dual{TT, T, 1}}(undef, n)
    H_mat = Matrix{T}(undef, n, n)
    WLt_H = Matrix{T}(undef, n_w, n)
    WLt_H_WL = Matrix{T}(undef, n_w, n_w)
    WLt_H_VL = Matrix{T}(undef, n_w, p_L)
    Cinv_VLt_H = Matrix{T}(undef, p_L, n)
    Cinv_VLt_H_WL = Matrix{T}(undef, p_L, n_w)
    Cinv_VLt_H_VL = Matrix{T}(undef, p_L, p_L)

    # 1. Hessian contributions from cell stages to `V_L^⊥`-PDE rows and space Lobatto IIIA rows
    if p_L > 0
        for j in 1:N, i in 1:s

            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            for m in 1:r
                q = _lobatto_node_index(j, m, N, r, p_L)
                base_iq = ((q - 1) * s + (i - 1)) * st_iq
                for col in 1:p_L
                    acc = x_star[bP_off + col]
                    for mp in 1:r
                        qp = _lobatto_node_index(j, mp, N, r, p_L)
                        lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                        acc += dx * axB[m, mp] * x_star[lp_off + col]
                    end
                    bP_buf[col] = acc
                end
                for k in 1:n
                    acc = zero(T)
                    for row in 1:n_w
                        acc += W_L[k, row] * x_star[base_iq + row]
                    end
                    for col in 1:p_L
                        acc += V_L[k, col] * bP_buf[col]
                    end
                    Z_buf[k] = acc
                end
                xm = grid[j] + cx_T[m] * dx_T
                _ms_hamiltonian_hessian!(
                    H_mat, H_obj, Z_buf, point_parameters(params, xm), z_dual, g_dual)
                mul!(WLt_H, transpose(W_L), H_mat)
                mul!(WLt_H_WL, WLt_H, W_L)
                mul!(WLt_H_VL, WLt_H, V_L)
                mul!(Cinv_VLt_H, CLt_inv_VLt, H_mat)
                mul!(Cinv_VLt_H_WL, Cinv_VLt_H, W_L)
                mul!(Cinv_VLt_H_VL, Cinv_VLt_H, V_L)

                # Contribution to `V_L^⊥`-PDE row at `(i, q)`: `-inv_cnt * W_L^T H δZ_{i, j, m}`
                inv_cnt = grad_w_inv_cnt[q]
                for col in 1:n_w, row in 1:n_w

                    val = -inv_cnt * WLt_H_WL[row, col]
                    if !iszero(val)
                        push!(I_idx, base_iq + row)
                        push!(J_idx, base_iq + col)
                        push!(V_val, val)
                    end
                end
                for col in 1:p_L, row in 1:n_w

                    val = -inv_cnt * WLt_H_VL[row, col]
                    if !iszero(val)
                        push!(I_idx, base_iq + row)
                        push!(J_idx, bP_off + col)
                        push!(V_val, val)
                        for kp in 1:r
                            c_kp = dx * axB[m, kp]
                            iszero(c_kp) && continue
                            qp = _lobatto_node_index(j, kp, N, r, p_L)
                            lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                            push!(I_idx, base_iq + row)
                            push!(J_idx, lp_off + col)
                            push!(V_val, val * c_kp)
                        end
                    end
                end

                # Contribution to space Lobatto IIIA rows `mr in 2:r` of cell `(j, i)`:
                # `+dx * axA[mr, m] * (C_L^T)^{-1} V_L^T H δZ_{i, j, m}`
                for mr in 2:r
                    fac_a = dx * axA[mr, m]
                    iszero(fac_a) && continue
                    q_slot = _lobatto_node_index(j, mr - 1, N, r, p_L)
                    slot_off = ((q_slot - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                    for col in 1:n_w, row in 1:p_L

                        val = fac_a * Cinv_VLt_H_WL[row, col]
                        if !iszero(val)
                            push!(I_idx, slot_off + row)
                            push!(J_idx, base_iq + col)
                            push!(V_val, val)
                        end
                    end
                    for col in 1:p_L, row in 1:p_L

                        val = fac_a * Cinv_VLt_H_VL[row, col]
                        if !iszero(val)
                            push!(I_idx, slot_off + row)
                            push!(J_idx, bP_off + col)
                            push!(V_val, val)
                            for kp in 1:r
                                c_kp = dx * axB[m, kp]
                                iszero(c_kp) && continue
                                qp = _lobatto_node_index(j, kp, N, r, p_L)
                                lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                                push!(I_idx, slot_off + row)
                                push!(J_idx, lp_off + col)
                                push!(V_val, val * c_kp)
                            end
                        end
                    end
                end
            end
        end
    else
        for q in 1:M, i in 1:s

            base_iq = ((q - 1) * s + (i - 1)) * st_iq
            for k in 1:n
                Z_buf[k] = x_star[base_iq + k]
            end
            _ms_hamiltonian_hessian!(
                H_mat, H_obj, Z_buf, point_parameters(params, xs[q]), z_dual, g_dual)
            mul!(WLt_H, transpose(W_L), H_mat)
            mul!(WLt_H_WL, WLt_H, W_L)
            for col in 1:n_w, row in 1:n_w

                val = -WLt_H_WL[row, col]
                if !iszero(val)
                    push!(I_idx, base_iq + row)
                    push!(J_idx, base_iq + col)
                    push!(V_val, val)
                end
            end
        end
    end

    # 2. Linear node terms (`V_L^⊥`-PDE LHS + time Lobatto IIIA/IIIB stage rows + RHS)
    for q in 1:M
        a_base = (q - 1) * 2 * p_K
        for i in 1:s
            base = ((q - 1) * s + (i - 1)) * st_iq
            kQ_off = base + n_w
            kP_off = base + n_w + p_K
            lP_off = base + n_w + 2 * p_K

            for col in 1:p_K, row in 1:n_w

                v_kp = WL_UK_CK[row, col]
                if !iszero(v_kp)
                    push!(I_idx, base + row)
                    push!(J_idx, kP_off + col)
                    push!(V_val, v_kp)
                end
                v_kq = -WL_VK_CKt[row, col]
                if !iszero(v_kq)
                    push!(I_idx, base + row)
                    push!(J_idx, kQ_off + col)
                    push!(V_val, v_kq)
                end
            end
            for col in 1:p_L, row in 1:n_w

                v_lp = WL_UL_CL[row, col]
                if !iszero(v_lp)
                    push!(I_idx, base + row)
                    push!(J_idx, lP_off + col)
                    push!(V_val, v_lp)
                end
            end

            for col in 1:p_K
                for row in 1:n_w
                    uq = UKt_WL[col, row]
                    if !iszero(uq)
                        push!(I_idx, kQ_off + col)
                        push!(J_idx, base + row)
                        push!(V_val, uq)
                    end
                    vp = VKt_WL[col, row]
                    if !iszero(vp)
                        push!(I_idx, kP_off + col)
                        push!(J_idx, base + row)
                        push!(V_val, vp)
                    end
                end
                for ip in 1:s
                    bp = ((q - 1) * s + (ip - 1)) * st_iq
                    ca = -dt * atA[i, ip]
                    if !iszero(ca)
                        push!(I_idx, kQ_off + col)
                        push!(J_idx, bp + n_w + col)
                        push!(V_val, ca)
                    end
                    cb = -dt * atB[i, ip]
                    if !iszero(cb)
                        push!(I_idx, kP_off + col)
                        push!(J_idx, bp + n_w + p_K + col)
                        push!(V_val, cb)
                    end
                end
                B[kQ_off + col, 1] = δa1_0[a_base + col]
                B[kP_off + col, 1] = δa1_0[a_base + p_K + col]
                B[kQ_off + col, 2] = δa2_0[a_base + col]
                B[kP_off + col, 2] = δa2_0[a_base + p_K + col]
            end
        end
    end

    # 3. Linear space Lobatto IIIA (`bQ_m - bQ_1`) and Lobatto IIIB face continuity terms
    if p_L > 0
        for j in 1:N, i in 1:s

            q1 = _lobatto_node_index(j, 1, N, r, p_L)
            base_1 = ((q1 - 1) * s + (i - 1)) * st_iq
            for m in 2:r
                qm = _lobatto_node_index(j, m, N, r, p_L)
                base_m = ((qm - 1) * s + (i - 1)) * st_iq
                q_slot = _lobatto_node_index(j, m - 1, N, r, p_L)
                slot_off = ((q_slot - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                for col in 1:n_w, row in 1:p_L

                    val = ULt_WL[row, col]
                    if !iszero(val)
                        push!(I_idx, slot_off + row)
                        push!(J_idx, base_m + col)
                        push!(V_val, val)
                        push!(I_idx, slot_off + row)
                        push!(J_idx, base_1 + col)
                        push!(V_val, -val)
                    end
                end
            end
            j_next = j == N ? 1 : j + 1
            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            bPn_off = off_bP + ((j_next - 1) * s + (i - 1)) * p_L
            for col in 1:p_L
                push!(I_idx, bP_off + col)
                push!(J_idx, bPn_off + col)
                push!(V_val, one(T))
                push!(I_idx, bP_off + col)
                push!(J_idx, bP_off + col)
                push!(V_val, -one(T))
                for mp in 1:r
                    qp = _lobatto_node_index(j, mp, N, r, p_L)
                    lp_off = ((qp - 1) * s + (i - 1)) * st_iq + n_w + 2 * p_K
                    push!(I_idx, bP_off + col)
                    push!(J_idx, lp_off + col)
                    push!(V_val, -dx * bx[mp])
                end
            end
        end
    end

    A = sparse(I_idx, J_idx, V_val, nunk, nunk)
    X = _solve_ms_tangent!(A, B)

    δa1_1 = copy(δa1_0)
    δa2_1 = copy(δa2_0)
    for q in 1:M
        a_base = (q - 1) * 2 * p_K
        for col in 1:p_K
            dq1 = zero(T)
            dp1 = zero(T)
            dq2 = zero(T)
            dp2 = zero(T)
            for i in 1:s
                base = ((q - 1) * s + (i - 1)) * st_iq
                bi = bt[i]
                dq1 += bi * X[base + n_w + col, 1]
                dp1 += bi * X[base + n_w + p_K + col, 1]
                dq2 += bi * X[base + n_w + col, 2]
                dp2 += bi * X[base + n_w + p_K + col, 2]
            end
            δa1_1[a_base + col] += dt * dq1
            δa1_1[a_base + p_K + col] += dt * dp1
            δa2_1[a_base + col] += dt * dq2
            δa2_1[a_base + p_K + col] += dt * dp2
        end
    end

    δbQ1 = Array{T, 3}(undef, p_L, s, N)
    δbP1 = Array{T, 3}(undef, p_L, s, N)
    δbQ2 = Array{T, 3}(undef, p_L, s, N)
    δbP2 = Array{T, 3}(undef, p_L, s, N)
    if p_L > 0
        for j in 1:N, i in 1:s

            q1 = _lobatto_node_index(j, 1, N, r, p_L)
            base_1 = ((q1 - 1) * s + (i - 1)) * st_iq
            bP_off = off_bP + ((j - 1) * s + (i - 1)) * p_L
            for col in 1:p_L
                q1_val = zero(T)
                q2_val = zero(T)
                for row in 1:n_w
                    u_cr = ULt_WL[col, row]
                    q1_val += u_cr * X[base_1 + row, 1]
                    q2_val += u_cr * X[base_1 + row, 2]
                end
                δbQ1[col, i, j] = q1_val
                δbQ2[col, i, j] = q2_val
                δbP1[col, i, j] = X[bP_off + col, 1]
                δbP2[col, i, j] = X[bP_off + col, 2]
            end
        end
    end
    return δa1_1, δa2_1, δbQ1, δbP1, δbQ2, δbP2
end

@inline function _lobatto_node_omega_diff(C_K::Matrix{T},
        δa1_0::AbstractVector{T}, δa1_1::AbstractVector{T},
        δa2_0::AbstractVector{T}, δa2_1::AbstractVector{T},
        a_base::Int, p_K::Int) where {T <: AbstractFloat}
    ω0 = zero(T)
    ω1 = zero(T)
    for col in 1:p_K
        p2_0 = δa2_0[a_base + p_K + col]
        p1_0 = δa1_0[a_base + p_K + col]
        p2_1 = δa2_1[a_base + p_K + col]
        p1_1 = δa1_1[a_base + p_K + col]
        t1_0 = zero(T)
        t2_0 = zero(T)
        t1_1 = zero(T)
        t2_1 = zero(T)
        for row in 1:p_K
            crc = C_K[row, col]
            t1_0 += δa1_0[a_base + row] * crc
            t2_0 += δa2_0[a_base + row] * crc
            t1_1 += δa1_1[a_base + row] * crc
            t2_1 += δa2_1[a_base + row] * crc
        end
        ω0 += t1_0 * p2_0 - t2_0 * p1_0
        ω1 += t1_1 * p2_1 - t2_1 * p1_1
    end
    return ω1 - ω0
end

# Cellwise discrete multisymplectic 2-form residual for `LobattoIIIAIIIBMRK`:
#   r_j = (1/Δt) ∑_{m=1}^r b_m^x (ω_{j, m}^{n+1} - ω_{j, m}^n)
#       + (1/Δx) ∑_{i=1}^s b_i^t (κ_{j+1, i} - κ_{j, i})
function _lobatto_mrk_form_residual!(out::AbstractVector{T},
        c::LobattoIIIAIIIBMRKCache{T, T},
        δa1_0::AbstractVector{T}, δa1_1::AbstractVector{T},
        δa2_0::AbstractVector{T}, δa2_1::AbstractVector{T},
        δbQ1::Array{T, 3}, δbP1::Array{T, 3},
        δbQ2::Array{T, 3}, δbP2::Array{T, 3};
        e1::Int = 0, e2::Int = 0) where {T <: AbstractFloat}
    N, s, r, p_K, p_L = c.N, c.s, c.r, c.p_K, c.p_L
    C_K = c.C_K
    C_L = c.C_L
    bt = c.bt
    bx = c.bx
    inv_dt = one(T) / c.dt
    inv_dx = one(T) / c.dx

    κ = zeros(T, s, N)
    if p_L > 0
        for j in 1:N, i in 1:s

            acc_k = zero(T)
            for col in 1:p_L
                p2 = δbP2[col, i, j]
                p1 = δbP1[col, i, j]
                t1 = zero(T)
                t2 = zero(T)
                for row in 1:p_L
                    crc = C_L[row, col]
                    t1 += δbQ1[row, i, j] * crc
                    t2 += δbQ2[row, i, j] * crc
                end
                acc_k += t1 * p2 - t2 * p1
            end
            κ[i, j] = acc_k
        end
    end

    for j in 1:N
        j_next = j == N ? 1 : j + 1
        t_sum = zero(T)
        if p_L == 0
            t_sum = _lobatto_node_omega_diff(
                C_K, δa1_0, δa1_1, δa2_0, δa2_1, (j - 1) * 2 * p_K, p_K)
        else
            for m in 1:r
                q = _lobatto_node_index(j, m, N, r, p_L)
                t_sum += bx[m] * _lobatto_node_omega_diff(
                    C_K, δa1_0, δa1_1, δa2_0, δa2_1, (q - 1) * 2 * p_K, p_K)
            end
        end
        x_sum = zero(T)
        if p_L > 0
            for i in 1:s
                x_sum += bt[i] * (κ[i, j_next] - κ[i, j])
            end
        end
        val = t_sum * inv_dt + x_sum * inv_dx
        if e1 != 0 || e2 != 0
            val = _ms_unscale_pair(val, e1, e2)
        end
        out[j] = val
    end
    return out
end
