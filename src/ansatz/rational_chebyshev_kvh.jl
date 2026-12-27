"""
    RationalChebyshevKvHAnsatz(; Nx, Nv, Lv, Vc = Inf, vanhove = true)

The classical (`ħ = 0`) Koopman–van Hove wavefunction `ψ(t, x, v)` of a 1D1V
[`LowVlasovProblem`](@ref), on a Fourier × rational-Chebyshev basis in a sheared, phase-detrended
frame:

```math
\\psi(t, x, v) = e^{\\mathrm{i} v^2 t / 2} \\sqrt{1 - y^2}\\, \\chi(t, x - v t, y), \\qquad
v = L_v \\frac{y}{\\sqrt{1 - y^2}}.
```

`t` is the time since the start of the run, `times[i] - times[1]` of the result of `integrate`:
the start state is `χ` at `t = 0`, whatever the start `timespan(problem)[1]`.

`χ` is held at the `Nx` equispaced nodes of the problem's `xspan` and at the `Nv` Chebyshev roots
`yⱼ = cos θⱼ`, `θⱼ = (2j - 1)π / (2Nv)`; the rational map with the scale `Lv` covers all of `ℝ`, so
the problem's `vspan` is not read. The electrostatic energy `(L/2) ∑_{m ≥ 2} |ρ̂ₘ|² / kₘ²` of the
density modes is the Hamiltonian of a canonical system in `(Re χ, Im χ)`, which the implicit
midpoint rule steps canonically and with conserved norm, to the tolerance of its Newton solve.
Each Newton solve of a step is a GeometricSolvers `Newton` with a `GMRES` on the ForwardDiff
directional derivative of the residual.

The density of the van Hove momentum map, `vanhove = true`, keeps the pointwise cancellation
`|ψ|² + ∂ᵥ(v|ψ|²) + 2 Im(ψ̄ₓ ψᵥ)` before the velocity quadrature, so it has no `1/v²` tail. The
density `|ψ|²` of `vanhove = false`, the Koopman–von Neumann density, is the negative control: it
lacks those terms, and its electric energy does not follow the Vlasov–Poisson solution.

The field mode `k = 0` is excluded, a neutralising background. At an even `Nx`, the Nyquist mode
`k = π Nx / L` is excluded as well, as the differentiation `Dx` excludes it: the grid holds no
partner of it at `-k`. `Nx ≥ 3` keeps the field mode `k = 2π / L`. `Vc` sets the window
`W(v) = exp(-(v / Vc)⁶)` on the velocity quadrature of the field and of the kinetic energy;
`Vc = Inf` is `W ≡ 1`. The element type is `T = float(typeof(Lv))`, and `Vc` is converted to `T`.
Throws `ArgumentError` for `Nx < 3`, `Nv < 2`, a `Bool`, non-finite or non-positive `Lv`, and a
`Bool`, `NaN` or non-positive `Vc`.

`integrate` takes this ansatz directly, `integrate(problem, RationalChebyshevKvHAnsatz(; Nx, Nv,
Lv))`: it is no [`SpaceTimeAnsatz`](@ref), and no slab coupling pairs with it, unlike
[`LowFlowMapAnsatz`](@ref), which integrates as `SpaceTimeGalerkin(ansatz,
LowVariationalCoupling())`.
"""
struct RationalChebyshevKvHAnsatz{T <: AbstractFloat}
    Nx::Int
    Nv::Int
    Lv::T
    Vc::T
    vanhove::Bool
end

function RationalChebyshevKvHAnsatz(; Nx::Integer, Nv::Integer, Lv::Real, Vc::Real = Inf,
        vanhove::Bool = true)
    Nx ≥ 3 || throw(ArgumentError("Nx must be at least 3, got $Nx"))
    Nv ≥ 2 || throw(ArgumentError("Nv must be at least 2, got $Nv"))
    Lv isa Bool && throw(ArgumentError("Lv must be a real number, not a Bool"))
    Vc isa Bool && throw(ArgumentError("Vc must be a real number, not a Bool"))
    T = float(typeof(Lv))
    LvT = convert(T, Lv)
    VcT = convert(T, Vc)
    (isfinite(LvT) && LvT > zero(T)) ||
        throw(ArgumentError("Lv must be finite and positive, got $Lv"))
    VcT > zero(T) || throw(ArgumentError("Vc must be positive or Inf, got $Vc"))
    return RationalChebyshevKvHAnsatz{T}(Int(Nx), Int(Nv), LvT, VcT, vanhove)
end

# The discrete basis of a run: the Fourier nodes, wavenumbers and differentiation matrix in `ξ`, the
# rational-Chebyshev nodes, weights and differentiation matrices in `y`, the window, the DFT matrix,
# the time step, and precomputed transposed/scaled arrays for in-place workspace kernels.
struct KvHBasis{T <: AbstractFloat}
    L::T
    Nx::Int
    Nv::Int
    h::T
    wx::T
    wchi::T
    xs::Vector{T}
    kx::Vector{T}
    Dx::Matrix{T}
    ys::Vector{T}
    s::Vector{T}
    vs::Vector{T}
    window::Vector{T}
    Dy::Matrix{T}
    Dv::Matrix{T}
    F::Matrix{Complex{T}}
    vanhove::Bool
    s2::Vector{T}
    s2y::Vector{T}
    DxT::Matrix{T}
    DvT::Matrix{T}
    DyT::Matrix{T}
    FH::Matrix{Complex{T}}
    inv_k2_scale::Vector{T}
end

"""
    kvh_basis(problem::LowVlasovProblem, ansatz::RationalChebyshevKvHAnsatz) -> KvHBasis

The basis of a run on the problem's `xspan` and with its time step, built in at least `Float64`
and rounded to the element type. The Fourier differentiation `Dx` and the velocity derivative `Dv`
are the skew parts of their spectral matrices.
"""
function kvh_basis(problem::LowVlasovProblem{T},
        ansatz::RationalChebyshevKvHAnsatz{T}) where {T}
    R = promote_type(T, Float64)
    Nx, Nv = ansatz.Nx, ansatz.Nv
    a, b = xspan(problem)
    L = R(b) - R(a)
    Lv = R(ansatz.Lv)
    xs = [R(a) + (i - 1) * L / Nx for i in 1:Nx]
    kx = [2 * R(π) / L * (i - 1 <= Nx ÷ 2 ? i - 1 : i - 1 - Nx) for i in 1:Nx]
    F = [cis(-2 * R(π) * (m - 1) * (i - 1) / Nx) for m in 1:Nx, i in 1:Nx]
    Dx = real.(F' * Diagonal(im .* kx) * F) ./ Nx
    Dx = (Dx .- transpose(Dx)) ./ 2

    θ = [(2j - 1) * R(π) / (2Nv) for j in 1:Nv]
    ys = cos.(θ)
    s = sin.(θ)
    vs = Lv .* ys ./ s
    # The Chebyshev coefficients of the values at the roots, and the derivatives of the
    # polynomials there: `Tₙ'(cos θ) = n sin(nθ) / sin θ`.
    Tinv = [(n == 1 ? one(R) : R(2)) / Nv * cos((n - 1) * θ[j]) for n in 1:Nv, j in 1:Nv]
    dT = [(n - 1) * sin((n - 1) * θ[j]) / s[j] for j in 1:Nv, n in 1:Nv]
    Dy = dT * Tinv
    Dv = Diagonal(s .^ 3 ./ Lv) * Dy .- Diagonal(ys .* s ./ Lv)
    Dv = (Dv .- transpose(Dv)) ./ 2
    Vc = R(ansatz.Vc)
    window = isinf(Vc) ? ones(R, Nv) : exp.(.-(vs ./ Vc) .^ 6)

    L_T = T(L)
    wchi_T = T(Lv * R(π) / Nv)
    kx_T = T.(kx)
    Dx_T = T.(Dx)
    ys_T = T.(ys)
    s_T = T.(s)
    Dy_T = T.(Dy)
    Dv_T = T.(Dv)
    F_T = Complex{T}.(F)
    s2 = s_T .^ 2
    s2y = s2 .* ys_T
    DxT = Matrix(transpose(Dx_T))
    DvT = Matrix(transpose(Dv_T))
    DyT = Matrix(transpose(Dy_T))
    FH = Matrix(F_T')
    nyq = iseven(Nx) ? Nx ÷ 2 + 1 : 0
    c_L = L_T * wchi_T
    inv_k2_scale = Vector{T}(undef, Nx)
    inv_k2_scale[1] = zero(T)
    for m in 2:Nx
        inv_k2_scale[m] = m == nyq ? zero(T) : c_L / kx_T[m]^2
    end

    return KvHBasis{T}(
        L_T, Nx, Nv, timestep(problem), T(L / Nx), wchi_T, T.(xs),
        kx_T, Dx_T, ys_T, s_T, T.(vs), T.(window), Dy_T, Dv_T, F_T,
        ansatz.vanhove, s2, s2y, DxT, DvT, DyT, FH, inv_k2_scale)
end

# Concrete typed scratch buffers for in-place `kvh_gradient!`, `_kvh_residual!` and `_kvh_record`.
struct _KvHWorkspace{
    S <: Real,
    MC <: AbstractMatrix{Complex{S}},
    MR <: AbstractMatrix{S},
    VC <: AbstractVector{Complex{S}},
    VR <: AbstractVector{S}
}
    χ::MC
    g::MR
    χξ::MC
    χv::MC
    dg::MR
    f::MR
    fhat::MC
    Φhat::MC
    Φ::MR
    adj_dg::MR
    G::MC
    tmp_c::MC
    tmp_r::MR
    E::MC
    ρ::VC
    zm::VR
    grad::VR
end

function _KvHWorkspace{S}(Nx::Int, Nv::Int) where {S <: Real}
    n = Nx * Nv
    return _KvHWorkspace{
        S, Matrix{Complex{S}}, Matrix{S}, Vector{Complex{S}}, Vector{S}}(
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Matrix{S}(undef, Nx, Nv),
        Matrix{Complex{S}}(undef, Nx, Nv),
        Vector{Complex{S}}(undef, Nx),
        Vector{S}(undef, 2n),
        Vector{S}(undef, 2n))
end

# Scalar count of a flat `Vector{T}` backing a 1-partial `ForwardDiff.Dual` `_KvHWorkspace`.
_kvh_jvp_buf_length(Nx::Int, Nv::Int) = 2 * (26 * Nx * Nv + 2 * Nx)

# Build a zero-allocation `_KvHWorkspace{S}` over a flat `Vector{T}` when `sizeof(S) == 2 sizeof(T)`.
@inline function _kvh_jvp_workspace(
        buf::Vector{T}, ::Type{S}, Nx::Int, Nv::Int) where {T <: AbstractFloat, S <: Real}
    Base.require_one_based_indexing(buf)
    req = _kvh_jvp_buf_length(Nx, Nv)
    length(buf) ≥ req || throw(DimensionMismatch(
        "the KvH JVP buffer has length $(length(buf)), expected at least $req"))
    n = Nx * Nv
    nc = 4 * n
    nr = 2 * n
    nrho = 4 * Nx
    nz = 4 * n
    o0 = 0
    o1 = o0 + nc
    o2 = o1 + nc
    o3 = o2 + nc
    o4 = o3 + nc
    o5 = o4 + nc
    o6 = o5 + nc
    o7 = o6 + nc
    o8 = o7 + nc
    o9 = o8 + nr
    o10 = o9 + nr
    o11 = o10 + nr
    o12 = o11 + nr
    o13 = o12 + nr
    o14 = o13 + nr
    o15 = o14 + nrho
    o16 = o15 + nz
    o17 = o16 + nz
    χ = reshape(reinterpret(Complex{S}, view(buf, (o0 + 1):o1)), Nx, Nv)
    χξ = reshape(reinterpret(Complex{S}, view(buf, (o1 + 1):o2)), Nx, Nv)
    χv = reshape(reinterpret(Complex{S}, view(buf, (o2 + 1):o3)), Nx, Nv)
    fhat = reshape(reinterpret(Complex{S}, view(buf, (o3 + 1):o4)), Nx, Nv)
    Φhat = reshape(reinterpret(Complex{S}, view(buf, (o4 + 1):o5)), Nx, Nv)
    G = reshape(reinterpret(Complex{S}, view(buf, (o5 + 1):o6)), Nx, Nv)
    tmp_c = reshape(reinterpret(Complex{S}, view(buf, (o6 + 1):o7)), Nx, Nv)
    E = reshape(reinterpret(Complex{S}, view(buf, (o7 + 1):o8)), Nx, Nv)
    g = reshape(reinterpret(S, view(buf, (o8 + 1):o9)), Nx, Nv)
    dg = reshape(reinterpret(S, view(buf, (o9 + 1):o10)), Nx, Nv)
    f = reshape(reinterpret(S, view(buf, (o10 + 1):o11)), Nx, Nv)
    Φ = reshape(reinterpret(S, view(buf, (o11 + 1):o12)), Nx, Nv)
    adj_dg = reshape(reinterpret(S, view(buf, (o12 + 1):o13)), Nx, Nv)
    tmp_r = reshape(reinterpret(S, view(buf, (o13 + 1):o14)), Nx, Nv)
    ρ = reinterpret(Complex{S}, view(buf, (o14 + 1):o15))
    zm = reinterpret(S, view(buf, (o15 + 1):o16))
    grad = reinterpret(S, view(buf, (o16 + 1):o17))
    return _KvHWorkspace{S, typeof(χ), typeof(g), typeof(ρ), typeof(zm)}(
        χ, g, χξ, χv, dg, f, fhat, Φhat, Φ, adj_dg, G, tmp_c, tmp_r, E, ρ, zm, grad)
end

@inline function _check_kvh_workspace(work::_KvHWorkspace, basis::KvHBasis)
    Nx, Nv = basis.Nx, basis.Nv
    n = Nx * Nv
    dims = (Nx, Nv)
    (size(work.χ) == dims && size(work.g) == dims && size(work.χξ) == dims &&
     size(work.χv) == dims && size(work.dg) == dims && size(work.f) == dims &&
     size(work.fhat) == dims && size(work.Φhat) == dims && size(work.Φ) == dims &&
     size(work.adj_dg) == dims && size(work.G) == dims && size(work.tmp_c) == dims &&
     size(work.tmp_r) == dims && size(work.E) == dims &&
     length(work.ρ) == Nx && length(work.zm) == 2n && length(work.grad) == 2n) ||
        throw(DimensionMismatch(
            "the KvH workspace has size $(size(work.χ)), not ($Nx, $Nv)"))
    Base.require_one_based_indexing(work.χ)
    Base.require_one_based_indexing(work.g)
    Base.require_one_based_indexing(work.E)
    Base.require_one_based_indexing(work.ρ)
    Base.require_one_based_indexing(work.zm)
    Base.require_one_based_indexing(work.grad)
    return nothing
end

@inline function _kvh_get_workspace(p, ::Type{S}) where {S}
    if hasfield(typeof(p), :work) && p.work isa _KvHWorkspace{S}
        return p.work
    elseif hasfield(typeof(p), :work_err) && p.work_err isa _KvHWorkspace{S}
        return p.work_err
    elseif hasfield(typeof(p), :jvp_buf) &&
           S <: Dual{<:Any, eltype(p.jvp_buf), 1} &&
           isbitstype(S) && sizeof(S) == 2 * sizeof(eltype(p.jvp_buf))
        return _kvh_jvp_workspace(p.jvp_buf, S, p.basis.Nx, p.basis.Nv)
    else
        return _KvHWorkspace{S}(p.basis.Nx, p.basis.Nv)
    end
end

# The parameters of a step: the state `zn`, the phase matrix `E` and the workspaces, which every
# residual and JVP call overwrites, so one task at a time uses them.
function _kvh_step_params(basis::KvHBasis{T}, zn::AbstractVector{T}, t::T) where {T}
    Nx, Nv = basis.Nx, basis.Nv
    work = _KvHWorkspace{T}(Nx, Nv)
    work_err = _KvHWorkspace{RunningError{T}}(Nx, Nv)
    jvp_buf = Vector{T}(undef, _kvh_jvp_buf_length(Nx, Nv))
    E = _kvh_phase_matrix(basis, t)
    return (; basis, zn = copy(zn), E, work, work_err, jvp_buf)
end

# Write `χ = Q + iP` of a state `z = (vec Q, vec P)` into `χ`.
function _kvh_chi!(χ::AbstractMatrix, basis::KvHBasis, z::AbstractVector)
    Base.require_one_based_indexing(χ)
    Base.require_one_based_indexing(z)
    size(χ) == (basis.Nx, basis.Nv) || throw(DimensionMismatch(
        "the wavefunction buffer has size $(size(χ)), not ($(basis.Nx), $(basis.Nv))"))
    n = basis.Nx * basis.Nv
    length(z) == 2n || throw(DimensionMismatch(
        "the state has length $(length(z)), not 2 Nx Nv = $(2n)"))
    @inbounds for k in 1:n
        χ[k] = Complex(z[k], z[n + k])
    end
    return χ
end

# The complex matrix `χ = Q + iP` of a state `z = (vec Q, vec P)`.
function _kvh_chi(basis::KvHBasis, z::AbstractVector)
    Base.require_one_based_indexing(z)
    n = basis.Nx * basis.Nv
    length(z) == 2n || throw(DimensionMismatch(
        "the state has length $(length(z)), not 2 Nx Nv = $(2n)"))
    Q = reshape(view(z, 1:n), basis.Nx, basis.Nv)
    P = reshape(view(z, (n + 1):(2n)), basis.Nx, basis.Nv)
    return complex.(Q, P)
end

# The density weight `f` at the nodes, with `χ_ξ = Dx χ` and `χ_v = χ Dvᵀ`, which the gradient
# reads again: the cancellation identity `s²(2g + y ∂_y g) + 2 Im(conj(χ_ξ) χ_v)`, `g = |χ|²`, or
# `g` alone for the Koopman–von Neumann control (returning empty concrete matrices for `χξ, χv` so
# callers stay type-stable).
function _kvh_density(basis::KvHBasis, χ::AbstractMatrix)
    g = abs2.(χ)
    if !basis.vanhove
        C = typeof(zero(eltype(basis.Dx)) * zero(eltype(χ)))
        empty_χ = Matrix{C}(undef, 0, 0)
        return g, empty_χ, empty_χ
    end
    χξ = basis.Dx * χ
    χv = χ * transpose(basis.Dv)
    dg = g * transpose(basis.Dy)
    f = similar(g)
    @inbounds for j in 1:(basis.Nv), i in 1:(basis.Nx)

        f[i, j] = basis.s[j]^2 * (2 * g[i, j] + basis.ys[j] * dg[i, j]) +
                  2 * imag(conj(χξ[i, j]) * χv[i, j])
    end
    return f, χξ, χv
end

# In-place density weight `work.f` (and `work.χξ`, `work.χv` when `basis.vanhove`) from `work.χ`.
function _kvh_density!(work::_KvHWorkspace, basis::KvHBasis)
    _check_kvh_workspace(work, basis)
    Nx, Nv = basis.Nx, basis.Nv
    χ, g, f = work.χ, work.g, work.f
    if !basis.vanhove
        @inbounds for k in 1:(Nx * Nv)
            f[k] = abs2(χ[k])
        end
        return nothing
    end
    @inbounds for k in 1:(Nx * Nv)
        g[k] = abs2(χ[k])
    end
    mul!(work.χξ, basis.Dx, χ)
    mul!(work.χv, χ, basis.DvT)
    mul!(work.dg, g, basis.DyT)
    χξ, χv, dg = work.χξ, work.χv, work.dg
    @inbounds for j in 1:Nv
        s2j = basis.s2[j]
        yj = basis.ys[j]
        for i in 1:Nx
            f[i, j] = s2j * (2 * g[i, j] + yj * dg[i, j]) +
                      2 * imag(conj(χξ[i, j]) * χv[i, j])
        end
    end
    return nothing
end

# Write windowed phase matrix `E[m, j] = W(vⱼ) e^{-i kₘ vⱼ t}` for `m ≥ 2` (with zero at `m = 1`
# and at the Nyquist mode `m = Nx ÷ 2 + 1` of an even `Nx`) into `E`.
function _kvh_phase_matrix!(E::AbstractMatrix{Complex{S}}, basis::KvHBasis{T},
        t::T) where {S, T}
    Base.require_one_based_indexing(E)
    Nx, Nv = basis.Nx, basis.Nv
    size(E) == (Nx, Nv) || throw(DimensionMismatch(
        "the phase matrix has size $(size(E)), not ($Nx, $Nv)"))
    promote_type(S, T) === S || throw(ArgumentError(
        "the phase matrix element type $S would narrow $T"))
    nyq = iseven(Nx) ? Nx ÷ 2 + 1 : 0
    @inbounds for j in 1:Nv
        wj = basis.window[j]
        vt = basis.vs[j] * t
        E[1, j] = zero(Complex{S})
        for m in 2:Nx
            E[m, j] = m == nyq ? zero(Complex{S}) :
                      Complex{S}(wj * cis(-basis.kx[m] * vt))
        end
    end
    return E
end

# Precomputed windowed phase matrix `E[m, j] = W(vⱼ) e^{-i kₘ vⱼ t}` for `m ≥ 2` (with zero at
# `m = 1` and at the Nyquist mode `m = Nx ÷ 2 + 1` of an even `Nx`).
function _kvh_phase_matrix(basis::KvHBasis{T}, t::T) where {T}
    E = Matrix{Complex{T}}(undef, basis.Nx, basis.Nv)
    return _kvh_phase_matrix!(E, basis, t)
end

# In-place density modes `work.ρ` from `work.f` and precomputed phase matrix `E`.
function _kvh_modes!(work::_KvHWorkspace{S}, basis::KvHBasis{T},
        E::AbstractMatrix{<:Complex}) where {S, T}
    Base.require_one_based_indexing(E)
    Nx, Nv = basis.Nx, basis.Nv
    size(E) == (Nx, Nv) || throw(DimensionMismatch(
        "the phase matrix has size $(size(E)), not ($Nx, $Nv)"))
    _check_kvh_workspace(work, basis)
    R = promote_type(T, real(eltype(E)))
    promote_type(S, R) === S || throw(ArgumentError(
        "the KvH workspace element type $S would narrow $R"))
    mul!(work.fhat, basis.F, work.f)
    ρ = work.ρ
    fhat = work.fhat
    fill!(ρ, zero(Complex{S}))
    nyq = iseven(Nx) ? Nx ÷ 2 + 1 : 0
    @inbounds for j in 1:Nv
        for m in 2:Nx
            m == nyq && continue
            ρ[m] += E[m, j] * fhat[m, j]
        end
    end
    scale = basis.wchi / Nx
    @inbounds for m in 2:Nx
        ρ[m] *= scale
    end
    return ρ
end

# The density modes `ρ̂ₘ = w_χ ∑ⱼ E[m, j] f̂ₘⱼ` for `m ≥ 2`, and `ρ̂₁ = 0`; at an even `Nx`, also
# `ρ̂ₘ = 0` at the Nyquist mode `m = Nx ÷ 2 + 1`, which `Dx` drops too.
function _kvh_modes(basis::KvHBasis{T}, f::AbstractMatrix{S},
        E::AbstractMatrix{Complex{T}}) where {T, S}
    Nx, Nv = basis.Nx, basis.Nv
    fhat = (basis.F * f) ./ Nx
    R = promote_type(T, S)
    ρ = zeros(Complex{R}, Nx)
    nyq = iseven(Nx) ? Nx ÷ 2 + 1 : 0
    @inbounds for j in 1:Nv
        for m in 2:Nx
            m == nyq && continue
            ρ[m] += E[m, j] * fhat[m, j]
        end
    end
    wchi = basis.wchi
    @inbounds for m in 2:Nx
        ρ[m] *= wchi
    end
    return ρ
end

function _kvh_modes(basis::KvHBasis{T}, f::AbstractMatrix, t) where {T}
    return _kvh_modes(basis, f, _kvh_phase_matrix(basis, convert(T, t)))
end

# The electrostatic energy `(L/2) ∑_{m ≥ 2} |ρ̂ₘ|² / kₘ²`.
function _kvh_energy(basis::KvHBasis, ρ::AbstractVector{Complex{S}}) where {S}
    E = zero(S)
    for m in 2:(basis.Nx)
        E += abs2(ρ[m]) / basis.kx[m]^2
    end
    return basis.L / 2 * E
end

"""
    kvh_density_modes(basis, z, t) -> ρ̂

The Fourier modes `ρ̂ₘ` of the density of the state `z` at the time `t` since the start, with
`ρ̂₁ = 0`, and `ρ̂ₘ = 0` at the Nyquist mode `m = Nx ÷ 2 + 1` of an even `Nx`.
"""
function kvh_density_modes(basis::KvHBasis{T}, z::AbstractVector, t::Real) where {T}
    f, _, _ = _kvh_density(basis, _kvh_chi(basis, z))
    return _kvh_modes(basis, f, convert(T, t))
end

"""
    kvh_hamiltonian(basis, z, t) -> H̃

The electrostatic energy of the state `z` at the time `t` since the start, the Hamiltonian of the
step.
"""
function kvh_hamiltonian(basis::KvHBasis{T}, z::AbstractVector, t::Real) where {T}
    return _kvh_energy(basis, kvh_density_modes(basis, z, t))
end

"""
    kvh_gradient!(g, basis, z, t) -> g

Write the gradient of [`kvh_hamiltonian`](@ref) in `z = (Q, P)` into `g`, by reverse-mode
differentiation by hand: with the field `Φ` that the density weight enters the energy with and
`G = ∂H̃/∂χ̄`, `∂H̃/∂Q = 2 Re G` and `∂H̃/∂P = 2 Im G`. Generic in the element type of `z`, so that
its ForwardDiff derivative is the Hessian.
"""
function kvh_gradient!(g::AbstractVector, basis::KvHBasis{T}, z::AbstractVector,
        t::Real) where {T}
    return kvh_gradient!(g, basis, z, _kvh_phase_matrix(basis, convert(T, t)))
end

function kvh_gradient!(g::AbstractVector, basis::KvHBasis{T}, z::AbstractVector,
        t::Real, work::_KvHWorkspace{S}) where {T, S}
    Base.require_one_based_indexing(g)
    Base.require_one_based_indexing(z)
    Nx, Nv = basis.Nx, basis.Nv
    n = Nx * Nv
    length(z) == 2n || throw(DimensionMismatch(
        "the state has length $(length(z)), not 2 Nx Nv = $(2n)"))
    length(g) == 2n || throw(DimensionMismatch(
        "the gradient buffer has length $(length(g)), not 2 Nx Nv = $(2n)"))
    _check_kvh_workspace(work, basis)
    R = promote_type(T, real(eltype(z)))
    promote_type(S, R) === S || throw(ArgumentError(
        "the KvH workspace element type $S would narrow $R"))
    promote_type(real(eltype(g)), S) === real(eltype(g)) || throw(ArgumentError(
        "the gradient buffer element type $(eltype(g)) would narrow $S"))
    _kvh_phase_matrix!(work.E, basis, convert(T, t))
    return kvh_gradient!(g, basis, z, work.E, work)
end

function kvh_gradient!(g::AbstractVector, basis::KvHBasis{T}, z::AbstractVector,
        E::AbstractMatrix{Complex{T}}) where {T}
    S = promote_type(T, real(eltype(z)))
    work = _KvHWorkspace{S}(basis.Nx, basis.Nv)
    return kvh_gradient!(g, basis, z, E, work)
end

function kvh_gradient!(g::AbstractVector, basis::KvHBasis{T}, z::AbstractVector,
        E::AbstractMatrix{<:Complex}, work::_KvHWorkspace{S}) where {T, S}
    Base.require_one_based_indexing(g)
    Base.require_one_based_indexing(z)
    Base.require_one_based_indexing(E)
    Nx, Nv = basis.Nx, basis.Nv
    n = Nx * Nv
    length(z) == 2n || throw(DimensionMismatch(
        "the state has length $(length(z)), not 2 Nx Nv = $(2n)"))
    length(g) == 2n || throw(DimensionMismatch(
        "the gradient buffer has length $(length(g)), not 2 Nx Nv = $(2n)"))
    size(E) == (Nx, Nv) || throw(DimensionMismatch(
        "the phase matrix has size $(size(E)), not ($Nx, $Nv)"))
    _check_kvh_workspace(work, basis)
    R = promote_type(T, real(eltype(z)), real(eltype(E)))
    promote_type(S, R) === S || throw(ArgumentError(
        "the KvH workspace element type $S would narrow $R"))
    promote_type(real(eltype(g)), S) === real(eltype(g)) || throw(ArgumentError(
        "the gradient buffer element type $(eltype(g)) would narrow $S"))
    _kvh_chi!(work.χ, basis, z)
    _kvh_density!(work, basis)
    _kvh_modes!(work, basis, E)
    # dH̃ = Re ∑ₘ (L / kₘ²) conj(ρ̂ₘ) dρ̂ₘ = ∑ᵢⱼ Φᵢⱼ dfᵢⱼ
    ρ = work.ρ
    @inbounds for m in 2:Nx
        ρ[m] *= basis.inv_k2_scale[m]
    end
    Φhat = work.Φhat
    @inbounds for j in 1:Nv
        Φhat[1, j] = zero(Complex{S})
        for m in 2:Nx
            Φhat[m, j] = ρ[m] * conj(E[m, j])
        end
    end
    mul!(work.tmp_c, basis.FH, Φhat)
    inv_Nx = one(T) / Nx
    Φ = work.Φ
    tmp_c = work.tmp_c
    @inbounds for k in 1:n
        Φ[k] = real(tmp_c[k]) * inv_Nx
    end
    G = work.G
    χ = work.χ
    if basis.vanhove
        tmp_r = work.tmp_r
        @inbounds for j in 1:Nv
            s2yj = basis.s2y[j]
            for i in 1:Nx
                tmp_r[i, j] = Φ[i, j] * s2yj
            end
        end
        mul!(work.adj_dg, tmp_r, basis.Dy)
        adj_dg = work.adj_dg
        @inbounds for j in 1:Nv
            two_s2j = 2 * basis.s2[j]
            for i in 1:Nx
                G[i, j] = (two_s2j * Φ[i, j] + adj_dg[i, j]) * χ[i, j]
            end
        end
        χv = work.χv
        @inbounds for k in 1:n
            c = χv[k]
            φ = Φ[k]
            tmp_c[k] = Complex(imag(c) * φ, -real(c) * φ)
        end
        mul!(G, basis.DxT, tmp_c, one(T), one(T))
        χξ = work.χξ
        @inbounds for k in 1:n
            c = χξ[k]
            φ = Φ[k]
            tmp_c[k] = Complex(-imag(c) * φ, real(c) * φ)
        end
        mul!(G, tmp_c, basis.Dv, one(T), one(T))
    else
        @inbounds for k in 1:n
            G[k] = Φ[k] * χ[k]
        end
    end
    @inbounds for k in 1:n
        gk = G[k]
        g[k] = 2 * real(gk)
        g[n + k] = 2 * imag(gk)
    end
    return g
end

# The residual `r = z₁ - zₙ - (h / (2 w_tot)) 𝕁 ∇H̃((zₙ + z₁)/2, tₘ)` of a midpoint step,
# `𝕁∇H̃ = (∂H̃/∂P, -∂H̃/∂Q)`.
function _kvh_residual!(r::AbstractVector, z1::AbstractVector, p)
    (; basis, zn, E) = p
    Base.require_one_based_indexing(r)
    Base.require_one_based_indexing(z1)
    Base.require_one_based_indexing(zn)
    Base.require_one_based_indexing(E)
    Nx, Nv = basis.Nx, basis.Nv
    n = Nx * Nv
    length(zn) == 2n || throw(DimensionMismatch(
        "the state zn has length $(length(zn)), not 2 Nx Nv = $(2n)"))
    length(z1) == 2n || throw(DimensionMismatch(
        "the state z1 has length $(length(z1)), not 2 Nx Nv = $(2n)"))
    length(r) == 2n || throw(DimensionMismatch(
        "the residual buffer has length $(length(r)), not 2 Nx Nv = $(2n)"))
    size(E) == (Nx, Nv) || throw(DimensionMismatch(
        "the phase matrix has size $(size(E)), not ($Nx, $Nv)"))
    mightalias(r, z1) && throw(ArgumentError(
        "the residual buffer r must not alias the state z1"))
    mightalias(r, zn) && throw(ArgumentError(
        "the residual buffer r must not alias the state zn"))
    S = promote_type(
        eltype(basis.xs), real(eltype(zn)), real(eltype(z1)), real(eltype(E)))
    promote_type(real(eltype(r)), S) === real(eltype(r)) || throw(ArgumentError(
        "the residual buffer element type $(eltype(r)) would narrow $S"))
    work = _kvh_get_workspace(p, S)
    _check_kvh_workspace(work, basis)
    zm = work.zm
    grad = work.grad
    @inbounds for k in 1:(2n)
        zm[k] = (convert(S, zn[k]) + convert(S, z1[k])) / 2
    end
    kvh_gradient!(grad, basis, zm, E, work)
    c = basis.h / (2 * basis.wx * basis.wchi)
    @inbounds for k in 1:n
        r[k] = convert(S, z1[k]) - convert(S, zn[k]) - c * grad[n + k]
        r[n + k] = convert(S, z1[n + k]) - convert(S, zn[n + k]) + c * grad[k]
    end
    return r
end

"""
    kvh_step(basis, zn, tn) -> (z₁, residual, converged, bound)

One implicit midpoint step of the length `basis.h` from the state `zn` at the time `tn` since the
start, solved by a GeometricSolvers `Newton` with a `GMRES` from the guess `zn`, with the stop
`f_abstol = 8 eps(T)` on the max norm of the residual; the solver's step and rate tests can also
stop it. `residual` is the max norm of the midpoint residual `r` at `z₁`, the measure of the
solve, and `converged` whether it is at most `8 eps(T) + bound`, the rule of
[`step_converged`](@ref), whatever the solver's return code. `bound` is the round-off bound of
the residual at the guess in the max norm, `eps(T) ‖m‖∞` of [`running_bound`](@ref), which scales
with the state as the residual's terms do, so a step on a state above order one, which the step
test ends above `8 eps(T)`, converges at its floor. The bound judges the step and does not raise
the stop: it lies 450 to 1070 times above the floor of this residual on the first step of the
Landau preset at `Nx = 6`, `Nv = 8`, with `f₀` scaled by 1 and 1000, and a solve that stops at it
moves the norm by `5.6e-3` over the `Float32` Landau run of `integrate` at `Nx = 8`, `Nv = 64`,
where the stop `8 eps(T)` moves it by `3.3e-6`. The Hamiltonian is invariant under a phase of
`χ`, so the step changes the norm `w_tot ∑ z²` by exactly `2 w_tot z_m ⋅ r`,
`z_m = (zₙ + z₁)/2`.
"""
function kvh_step(basis::KvHBasis{T}, zn::AbstractVector{T}, tn::Real) where {T}
    tm = convert(T, tn) + basis.h / 2
    p = _kvh_step_params(basis, zn, tm)
    problem = GeometricSolvers.NonlinearProblem(_kvh_residual!)
    method = GeometricSolvers.Newton(; linsolve = GeometricSolvers.GMRES())
    options = GeometricSolvers.Options(T; f_abstol = 8 * eps(T), f_reltol = zero(T),
        norm = GeometricSolvers.MaxNorm())
    x = copy(zn)
    bound = running_bound((b, z) -> _kvh_residual!(b, z, p), similar(x, RunningError{T}),
        similar(x, RunningError{T}), x, Inf)
    z1, _ = GeometricSolvers.solve(problem, x, method, p; options)
    residual = maximum(abs, _kvh_residual!(similar(z1), z1, p))
    return z1, residual, step_converged(residual, zero(T), bound, options), bound
end

# The `n + 1`-point Clenshaw–Curtis rule on `[0, 1]`, `n` even: the nodes `(1 - cos(kπ/n))/2`,
# both ends included, and their weights, built in at least `Float64` and rounded to `T`.
function _clenshaw_curtis(n::Int, ::Type{T}) where {T}
    R = promote_type(T, Float64)
    nodes = [(1 - cospi(R(k) / n)) / 2 for k in 0:n]
    weights = map(0:n) do k
        c = k == 0 || k == n ? one(R) : R(2)
        sk = sum((j == n ÷ 2 ? one(R) : R(2)) / (4j^2 - 1) * cospi(R(2j * k) / n)
        for j in 1:(n ÷ 2))
        c / n * (1 - sk) / 2
    end
    return T.(nodes), T.(weights)
end

# `∫₀¹ integrand(u) du` by globally adaptive bisection, from the panels between the sorted
# `breaks` of `[0, 1]`. The error estimate of a panel is the difference between its value by the
# rule `nodes`, `weights` on `[0, 1]` and the sum over its halves; with a rule that samples both
# ends of a panel, a jump inside it changes the estimate. The panel of the largest estimate is
# split until the estimates sum to `64 eps(T)` of the value. Where the evaluation noise of the
# integrand lies above that stop, the estimates stop falling: when the panels double in number
# without the sum of the estimates halving, the loop stops at that plateau, and the value counts
# as resolved if the estimates sum to at most `1024 eps(T)` of it (or `floatmin(T)`). Returns the
# value and whether it is resolved, `false` also at `maxpanels` panels, by default `4n + 1000`
# for `n` first panels.
function _kvh_adaptive_integral(integrand::I, breaks::Vector{T}, nodes::Vector{T},
        weights::Vector{T}; maxpanels::Int = 4 * (length(breaks) - 1) + 1000) where {I, T}
    rule(a, b) = (b - a) * sum(weights[k] * integrand(a + (b - a) * nodes[k])
    for k in eachindex(nodes))
    lo, hi = breaks[1:(end - 1)], breaks[2:end]
    coarse = [rule(lo[k], hi[k]) for k in eachindex(lo)]
    fine, err = similar(coarse), similar(coarse)
    function refine!(k)
        m = (lo[k] + hi[k]) / 2
        fine[k] = rule(lo[k], m) + rule(m, hi[k])
        err[k] = abs(fine[k] - coarse[k])
        return nothing
    end
    foreach(refine!, eachindex(lo))
    best, nbest = sum(err), length(lo)
    while sum(err) > 64 * eps(T) * abs(sum(fine))
        if sum(err) ≤ best / 2
            best, nbest = sum(err), length(lo)
        elseif length(lo) ≥ 2 * nbest
            return sum(fine), sum(err) ≤ 1024 * eps(T) * abs(sum(fine)) + floatmin(T)
        end
        length(lo) < maxpanels || return sum(fine), false
        k = argmax(err)
        a, b = lo[k], hi[k]
        m = (a + b) / 2
        hi[k] = m
        coarse[k] = rule(a, m)
        push!(lo, m)
        push!(hi, b)
        push!(coarse, rule(m, b))
        push!(fine, zero(T))
        push!(err, zero(T))
        refine!(k)
        refine!(length(lo))
    end
    return sum(fine), true
end

"""
    kvh_initial_state(basis, problem) -> z₀

The start `χᵢⱼ = √(|ψ₀|²(ξᵢ, vⱼ) / (1 - yⱼ²))`, real, with
`|ψ₀|²(x, v) = v⁻² ∫₀^v s f₀(x, s) ds = ∫₀¹ u f₀(x, uv) du`, which is `f₀(x, 0)/2` at `v = 0`.

The start holds, to the round-off of the evaluation of `f₀`, for a non-negative `f₀` whose
features in `v` are no narrower than the finest node spacing `w_χ = Lv π/Nv`; a narrower feature
can fall between the nodes of the integral, with no error, and the basis cannot represent it
anyway. The integral is adaptive in `u`. Its first panels are no wider than `w_χ` in `s = uv`, and
their ends `u = 2⁻ᵏ` also grade `s` geometrically from `|v|` down to `eps(T)`, so it samples a peak
of `f₀` at `s = 0` of any width above `eps(T)`. Its 17-point Clenshaw–Curtis rule samples both
ends of each panel, so it resolves a jump of `f₀`. It splits the panel of the largest error
estimate until the estimates sum to `64 eps(T)` of the value. Where the evaluation noise of `f₀`
lies above that, it stops once the panels double in number without the estimates halving, and
accepts the value if they sum to at most `1024 eps(T)` of it, or to `floatmin(T)`.

Throws `ArgumentError` for a value of `f₀` that is negative or not finite, naming the point, for
an integral that the rule does not resolve within its panel budget, and for a start of zero norm.
"""
function kvh_initial_state(basis::KvHBasis{T}, problem::LowVlasovProblem{T}) where {T}
    f0 = problem.initial_distribution
    params = parameters(problem)
    nodes, weights = _clenshaw_curtis(16, T)
    Nx, Nv = basis.Nx, basis.Nv
    z = zeros(T, 2 * Nx * Nv)
    for j in 1:Nv
        v = basis.vs[j]
        sj = basis.s[j]
        K = max(1, exponent(max(abs(v), floatmin(T))) - exponent(eps(T)) + 1)
        graded = [ldexp(one(T), -k) for k in K:-1:0]
        # Breaks `w_χ = Lv π/Nv` apart in `s = uv` below `s = |v|`; a `w_χ` that underflows to 0
        # gives a start of zero norm, refused below.
        nu = abs(v) / basis.wchi
        uniform = [m / nu for m in 1:(isfinite(nu) ? ceil(Int, nu) - 1 : 0)]
        breaks = sort!(unique!([zero(T); graded; uniform]))
        for i in 1:Nx
            x = basis.xs[i]
            integrand = function (u)
                fval = convert(T, f0(x, u * v, params))
                (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                    "initial_distribution must be finite and non-negative, got $fval at ($x, $(u * v))"))
                return u * fval
            end
            value, ok = _kvh_adaptive_integral(integrand, breaks, nodes, weights)
            ok || throw(ArgumentError(
                "the start integral at ($x, $v) does not reach its tolerance within its panel budget"))
            z[i + Nx * (j - 1)] = sqrt(value) / sj
        end
    end
    basis.wx * basis.wchi * sum(abs2, z) > zero(T) || throw(ArgumentError(
        "the start has zero norm: initial_distribution vanishes at every quadrature point"))
    return z
end

# The kinetic energy `w_tot ∑ᵢⱼ W(vⱼ) (vⱼ²/2) fᵢⱼ`, the electric energy and the norm of a state.
function _kvh_record(basis::KvHBasis{T}, z::AbstractVector{T}, t::T,
        work::_KvHWorkspace{T} = _KvHWorkspace{T}(basis.Nx, basis.Nv)) where {T}
    _check_kvh_workspace(work, basis)
    _kvh_chi!(work.χ, basis, z)
    _kvh_density!(work, basis)
    _kvh_phase_matrix!(work.E, basis, t)
    _kvh_modes!(work, basis, work.E)
    w_tot = basis.wx * basis.wchi
    kinetic = zero(T)
    f = work.f
    @inbounds for j in 1:(basis.Nv)
        wj_v2 = basis.window[j] * basis.vs[j]^2 / 2
        for i in 1:(basis.Nx)
            kinetic += wj_v2 * f[i, j]
        end
    end
    return _kvh_energy(basis, work.ρ), w_tot * kinetic, w_tot * sum(abs2, z)
end

"""
    integrate(problem::LowVlasovProblem, ansatz::RationalChebyshevKvHAnsatz; on_failure = :warn)

Integrate a 1D1V [`LowVlasovProblem`](@ref) with the Koopman–van Hove wavefunction of a
[`RationalChebyshevKvHAnsatz`](@ref) by the implicit midpoint rule. Returns
`(; times, electric_energy, kinetic_energy, total_energy, norm, residual, state, converged)`:

- `times`: the step times from `timespan(problem)[1]`.
- `electric_energy`: `(L/2) ∑_{m ≥ 2} |ρ̂ₘ|² / kₘ²` at each step.
- `kinetic_energy`: the windowed `∫∫ W(v) (v²/2) f dx dv` at each step.
- `total_energy`: `kinetic_energy .+ electric_energy`.
- `norm`: `w_x w_χ ∑ z²` at each step, which the step conserves.
- `residual`: the max norm of the midpoint residual of each step.
- `state`: the final state `z = (vec Re χ, vec Im χ)`.
- `converged`: `true` if the residual of every step is at most `8 eps(T)` plus its round-off
  bound, as [`kvh_step`](@ref) judges it.

A step that does not converge warns with `on_failure = :warn`, the default: it keeps its iterate,
and the run goes on. With `on_failure = :error` it throws an `ErrorException`. Both name the step
and its residual. Any other value of `on_failure` throws an `ArgumentError` before the first step.

Throws `ArgumentError` if the element types of the problem and the ansatz differ, if the timespan
holds fewer than 1 step, and for a value of the initial distribution that is negative or not
finite, a start integral that `kvh_initial_state` does not resolve within its panel budget, or a
start of zero norm.
"""
function integrate(problem::LowVlasovProblem{TP},
        ansatz::RationalChebyshevKvHAnsatz{TA}; on_failure = :warn) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    return _integrate_kvh(problem, ansatz; on_failure)
end

# `step(basis, zₙ, tₙ)`, whose first three values are `(zₙ₊₁, residual, converged)`, is
# `kvh_step`; the tests pass another step to set the status of a step.
function _integrate_kvh(problem::LowVlasovProblem{T},
        ansatz::RationalChebyshevKvHAnsatz{T}; step::S = kvh_step,
        on_failure = :warn) where {T, S}
    check_on_failure(on_failure)
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    nsteps ≥ 1 || throw(ArgumentError(
        "timespan ($t0, $t1) and timestep $h yield fewer than 1 step ($nsteps)"))
    basis = kvh_basis(problem, ansatz)
    z = kvh_initial_state(basis, problem)

    times = Vector{T}(undef, nsteps + 1)
    electric_energy = Vector{T}(undef, nsteps + 1)
    kinetic_energy = Vector{T}(undef, nsteps + 1)
    norm = Vector{T}(undef, nsteps + 1)
    residual = Vector{T}(undef, nsteps)
    converged = true
    times[1] = t0
    if step === kvh_step
        p = _kvh_step_params(basis, z, basis.h / 2)
        electric_energy[1], kinetic_energy[1], norm[1] = _kvh_record(
            basis, z, zero(T), p.work)
        nlproblem = GeometricSolvers.NonlinearProblem(_kvh_residual!)
        method = GeometricSolvers.Newton(; linsolve = GeometricSolvers.GMRES())
        options = GeometricSolvers.Options(T; f_abstol = 8 * eps(T), f_reltol = zero(T),
            norm = GeometricSolvers.MaxNorm())
        x = copy(z)
        solver = GeometricSolvers.init(nlproblem, x, method, p; options)
        r_buf = similar(z)
        rb_b = Vector{RunningError{T}}(undef, length(z))
        rb_x = Vector{RunningError{T}}(undef, length(z))
        for n in 1:nsteps
            tm = convert(T, n - 1) * h + basis.h / 2
            _kvh_phase_matrix!(p.E, basis, tm)
            copyto!(p.zn, z)
            copyto!(x, z)
            bound = running_bound((b, zv) -> _kvh_residual!(b, zv, p), rb_b, rb_x, x, Inf)
            x̂, _ = GeometricSolvers.solve!(solver, x, p; options)
            copyto!(z, x̂)
            _kvh_residual!(r_buf, z, p)
            res = maximum(abs, r_buf)
            residual[n] = res
            ok = step_converged(res, zero(T), bound, options)
            converged &= ok
            ok || report_unconverged(on_failure, n, "residual $res.")
            τ = convert(T, n) * h
            times[n + 1] = t0 + τ
            electric_energy[n + 1], kinetic_energy[n + 1], norm[n + 1] = _kvh_record(
                basis, z, τ, p.work)
        end
    else
        electric_energy[1], kinetic_energy[1], norm[1] = _kvh_record(basis, z, zero(T))
        for n in 1:nsteps
            z, residual[n], ok = step(basis, z, convert(T, n - 1) * h)
            converged &= ok
            ok || report_unconverged(on_failure, n, "residual $(residual[n]).")
            τ = convert(T, n) * h
            times[n + 1] = t0 + τ
            electric_energy[n + 1], kinetic_energy[n + 1], norm[n + 1] = _kvh_record(
                basis, z, τ)
        end
    end
    total_energy = kinetic_energy .+ electric_energy
    return (; times, electric_energy, kinetic_energy, total_energy, norm, residual,
        state = z, converged)
end
