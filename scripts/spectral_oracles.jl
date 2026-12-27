# Independent spectral Yoshida-4 reference oracles for non-Vlasov PDE benchmarks.
#
# Pure `LinearAlgebra` + `Test` — no extra package dependencies. Provides fourth-order
# symplectic reference solutions for nonlinear and non-exact 1+1D and 2+1D problems
# (`VectorWave` β > 0, `PeriodicVectorWave.prototype_problem`, `SineGordon` breather and
# collisions, `LinearLayer` periodic/turning-point, and 1+1D / 2+1D
# `SeparableLagrangianPDEProblem`) and for the φ⁴ field on a periodic box of any dimension,
# computed by a dense spectral discretisation that shares no code with the methods they are
# compared against.
#
# A reference has two error sources: the spatial truncation of its `N` modes and the
# fourth-order time-step error of its Yoshida-4 step. The self-checks below measure both on
# closed-form solutions, except for `yoshida4_periodic_nd`, whose checks are in
# `test/integration/separable_wide_atoms.jl`. The benchmark driver measures the accuracy of
# each reference it builds against a second reference with twice the modes and half the time
# step, and archives that difference as `oracle_refinement_diff`.

using LinearAlgebra
using Test

# Fourth-order symmetric triple-jump coefficients for Störmer–Verlet: H. Yoshida,
# "Construction of higher order symplectic integrators", Phys. Lett. A 150, 262–268 (1990),
# doi:10.1016/0375-9601(90)90092-3.
const _YOSHIDA4_CBRT2 = cbrt(2.0)
const _YOSHIDA4_W1 = 1.0 / (2.0 - _YOSHIDA4_CBRT2)
const _YOSHIDA4_W0 = -_YOSHIDA4_CBRT2 / (2.0 - _YOSHIDA4_CBRT2)
const _YOSHIDA4_WEIGHTS = (_YOSHIDA4_W1, _YOSHIDA4_W0, _YOSHIDA4_W1)

# ---- 1D periodic Fourier spectral matrices -----------------------------------

"""
    periodic_fourier_grid(N, xspan) -> (x, dx, k)

Uniform `N`-point periodic grid on `[a, b)` (even `N ≥ 4`) and real angular wavenumbers `k`
ordered as `[0, 1, …, N/2 - 1, -N/2, …, -1] * 2π / L`.
"""
function periodic_fourier_grid(N::Integer, xspan::Tuple{Real, Real})
    (N ≥ 4 && iseven(N)) ||
        throw(ArgumentError("periodic Fourier grid needs even N ≥ 4, got $N"))
    a, b = Float64(xspan[1]), Float64(xspan[2])
    L = b - a
    L > 0 || throw(ArgumentError("xspan must increase, got $xspan"))
    dx = L / N
    x = [a + (j - 1) * dx for j in 1:N]
    k_int = [j ≤ N ÷ 2 ? (j - 1) : (j - 1 - N) for j in 1:N]
    k = (2π / L) .* k_int
    return x, dx, k
end

"""
    periodic_fourier_diff_matrices(N, xspan) -> (D1, D2)

Exact real Fourier spectral first- and second-derivative matrices on the `N`-point periodic
grid of `xspan` (even `N ≥ 4`). The Nyquist mode is zeroed in `D1` for skew-symmetry.
"""
function periodic_fourier_diff_matrices(N::Integer, xspan::Tuple{Real, Real})
    _, _, k = periodic_fourier_grid(N, xspan)
    F = [exp(-im * 2π * (m - 1) * (j - 1) / N) for m in 1:N, j in 1:N]
    Finv = conj.(transpose(F)) ./ N
    k1 = copy(k)
    k1[N ÷ 2 + 1] = 0.0
    D1 = real.(Finv * (Diagonal(im .* k1) * F))
    D2 = real.(Finv * (Diagonal(-(k .^ 2)) * F))
    return D1, D2
end

"""
    dirichlet_sine_grid(N, xspan) -> (x_int, dx, k)

Interior `N`-point uniform grid `x_j = a + j Δx` (`j = 1, …, N`, `Δx = L / (N + 1)`) for
homogeneous Dirichlet problems and sine wavenumbers `k_m = m π / L`.
"""
function dirichlet_sine_grid(N::Integer, xspan::Tuple{Real, Real})
    N ≥ 2 || throw(ArgumentError("Dirichlet sine grid needs N ≥ 2, got $N"))
    a, b = Float64(xspan[1]), Float64(xspan[2])
    L = b - a
    L > 0 || throw(ArgumentError("xspan must increase, got $xspan"))
    dx = L / (N + 1)
    x_int = [a + j * dx for j in 1:N]
    k = [(m * π / L) for m in 1:N]
    return x_int, dx, k
end

"""
    dirichlet_sine_diff_matrices(N, xspan) -> (S, D2)

Orthonormal DST-I matrix `S` (`S' * S == I`) and exact Dirichlet Laplacian matrix
`D2 = S * Diagonal(-k^2) * S'` on the `N` interior grid points of `xspan`.
"""
function dirichlet_sine_diff_matrices(N::Integer, xspan::Tuple{Real, Real})
    _, _, k = dirichlet_sine_grid(N, xspan)
    scale = sqrt(2.0 / (N + 1))
    S = [scale * sin(π * j * m / (N + 1)) for j in 1:N, m in 1:N]
    D2 = S * Diagonal(-(k .^ 2)) * transpose(S)
    return S, D2
end

# ---- Yoshida-4 symplectic integrators for second-order PDEs ------------------

# Single Störmer–Verlet step of length `τ` for `u'' = force(u)` on matrices `u, v` (N × D).
function _verlet_step_1d!(u::Matrix{Float64}, v::Matrix{Float64}, a::Matrix{Float64},
        force!, τ::Float64)
    @. v += 0.5 * τ * a
    @. u += τ * v
    force!(a, u)
    @. v += 0.5 * τ * a
    return nothing
end

"""
    yoshida4_periodic_1d(u0, v0, xspan, timespan, dt, accel!; save_every = 1)

Fourth-order symmetric symplectic Yoshida-4 Fourier-spectral reference integrator for a
1+1D periodic second-order PDE `u_tt = accel!(a, u, D2, x)`.

`u0` and `v0` have size `(N, D)` on `periodic_fourier_grid(N, xspan)`. Returns
`(; t, x, dx, u, v, w)` where `u`, `v`, `w` are `Vector{Matrix{Float64}}` (one `(N, D)`
matrix per saved step).
"""
function yoshida4_periodic_1d(u0::AbstractMatrix{<:Real}, v0::AbstractMatrix{<:Real},
        xspan::Tuple{Real, Real}, timespan::Tuple{Real, Real}, dt::Real, accel!;
        save_every::Integer = 1)
    N, D = size(u0)
    size(v0) == (N, D) || throw(DimensionMismatch("u0 and v0 must share size"))
    x, dx, _ = periodic_fourier_grid(N, xspan)
    D1, D2 = periodic_fourier_diff_matrices(N, xspan)
    t0, t1 = Float64(timespan[1]), Float64(timespan[2])
    h = Float64(dt)
    nsteps = round(Int, (t1 - t0) / h)
    nsteps ≥ 0 ||
        throw(ArgumentError("dt = $dt points away from the end of timespan $timespan"))
    isapprox(t0 + nsteps * h, t1; atol = 1e-12 * max(1.0, abs(t1 - t0))) ||
        throw(ArgumentError("timespan $timespan is not an integer multiple of dt = $dt"))
    save_every ≥ 1 || throw(ArgumentError("save_every must be ≥ 1"))

    u = Matrix{Float64}(u0)
    v = Matrix{Float64}(v0)
    a = zeros(Float64, N, D)
    force!(out, state) = accel!(out, state, D2, x)
    force!(a, u)

    ts = Float64[t0]
    us = Matrix{Float64}[copy(u)]
    vs = Matrix{Float64}[copy(v)]
    ws = Matrix{Float64}[D1 * u]

    for step in 1:nsteps
        for wj in _YOSHIDA4_WEIGHTS
            _verlet_step_1d!(u, v, a, force!, wj * h)
        end
        if step % save_every == 0 || step == nsteps
            push!(ts, t0 + step * h)
            push!(us, copy(u))
            push!(vs, copy(v))
            push!(ws, D1 * u)
        end
    end
    return (; t = ts, x, dx, u = us, v = vs, w = ws)
end

"""
    yoshida4_dirichlet_1d(u0_int, v0_int, xspan, timespan, dt, accel!; save_every = 1)

Fourth-order symmetric symplectic Yoshida-4 DST-I spectral reference integrator for a 1+1D
homogeneous Dirichlet second-order PDE `u_tt = accel!(a, u_int, D2, x_int)` on the `N`
interior nodes of `xspan`. Returns `(; t, x, dx, u, v, w)` including the two zero boundary
endpoints (`N + 2` nodes).
"""
function yoshida4_dirichlet_1d(u0_int::AbstractMatrix{<:Real},
        v0_int::AbstractMatrix{<:Real}, xspan::Tuple{Real, Real},
        timespan::Tuple{Real, Real}, dt::Real, accel!; save_every::Integer = 1)
    N, D = size(u0_int)
    size(v0_int) == (N, D) || throw(DimensionMismatch("u0_int and v0_int must share size"))
    x_int, dx, k = dirichlet_sine_grid(N, xspan)
    S, D2 = dirichlet_sine_diff_matrices(N, xspan)
    a_end, b_end = Float64(xspan[1]), Float64(xspan[2])
    x_full = vcat(a_end, x_int, b_end)
    # Cosine evaluation matrix mapping sine coefficients to `∂_x u` on all `N + 2` nodes.
    scale = sqrt(2.0 / (N + 1))
    C_full = [scale * k[m] * cos(k[m] * (x_full[j] - a_end)) for j in 1:(N + 2), m in 1:N]
    Dx_from_int = C_full * transpose(S)

    t0, t1 = Float64(timespan[1]), Float64(timespan[2])
    h = Float64(dt)
    nsteps = round(Int, (t1 - t0) / h)
    nsteps ≥ 0 ||
        throw(ArgumentError("dt = $dt points away from the end of timespan $timespan"))
    isapprox(t0 + nsteps * h, t1; atol = 1e-12 * max(1.0, abs(t1 - t0))) ||
        throw(ArgumentError("timespan $timespan is not an integer multiple of dt = $dt"))
    save_every ≥ 1 || throw(ArgumentError("save_every must be ≥ 1"))

    u = Matrix{Float64}(u0_int)
    v = Matrix{Float64}(v0_int)
    a = zeros(Float64, N, D)
    force!(out, state) = accel!(out, state, D2, x_int)
    force!(a, u)

    pad_zero(M) = vcat(zeros(Float64, 1, D), M, zeros(Float64, 1, D))
    ts = Float64[t0]
    us = Matrix{Float64}[pad_zero(u)]
    vs = Matrix{Float64}[pad_zero(v)]
    ws = Matrix{Float64}[Dx_from_int * u]

    for step in 1:nsteps
        for wj in _YOSHIDA4_WEIGHTS
            _verlet_step_1d!(u, v, a, force!, wj * h)
        end
        if step % save_every == 0 || step == nsteps
            push!(ts, t0 + step * h)
            push!(us, pad_zero(u))
            push!(vs, pad_zero(v))
            push!(ws, Dx_from_int * u)
        end
    end
    return (; t = ts, x = x_full, dx, u = us, v = vs, w = ws)
end

"""
    yoshida4_periodic_2d(u0, v0, xspan, yspan, timespan, dt; c = 1.0, m = 0.0, β = 0.0,
                         save_every = 1)

Fourth-order symmetric symplectic Yoshida-4 2D Fourier-spectral reference integrator for
`u_tt = c² Δu - m² u - β u³` on the periodic box `xspan × yspan`. Uses separable 1D
spectral matrices (`O(N_x N_y (N_x + N_y))`) with zero external FFT dependencies.
"""
function yoshida4_periodic_2d(u0::AbstractMatrix{<:Real}, v0::AbstractMatrix{<:Real},
        xspan::Tuple{Real, Real}, yspan::Tuple{Real, Real}, timespan::Tuple{Real, Real},
        dt::Real; c::Real = 1.0, m::Real = 0.0, β::Real = 0.0, save_every::Integer = 1)
    Nx, Ny = size(u0)
    size(v0) == (Nx, Ny) || throw(DimensionMismatch("u0 and v0 must share size"))
    x, dx, _ = periodic_fourier_grid(Nx, xspan)
    y, dy, _ = periodic_fourier_grid(Ny, yspan)
    Dx1, Dx2 = periodic_fourier_diff_matrices(Nx, xspan)
    Dy1, Dy2 = periodic_fourier_diff_matrices(Ny, yspan)
    Dy1T = Matrix{Float64}(transpose(Dy1))
    Dy2T = Matrix{Float64}(transpose(Dy2))

    c2 = Float64(c)^2
    m2 = Float64(m)^2
    βf = Float64(β)
    t0, t1 = Float64(timespan[1]), Float64(timespan[2])
    h = Float64(dt)
    nsteps = round(Int, (t1 - t0) / h)
    nsteps ≥ 0 ||
        throw(ArgumentError("dt = $dt points away from the end of timespan $timespan"))
    isapprox(t0 + nsteps * h, t1; atol = 1e-12 * max(1.0, abs(t1 - t0))) ||
        throw(ArgumentError("timespan $timespan is not an integer multiple of dt = $dt"))
    save_every ≥ 1 || throw(ArgumentError("save_every must be ≥ 1"))

    u = Matrix{Float64}(u0)
    v = Matrix{Float64}(v0)
    a = zeros(Float64, Nx, Ny)
    tmp1 = zeros(Float64, Nx, Ny)
    tmp2 = zeros(Float64, Nx, Ny)

    function force!(out, state)
        mul!(tmp1, Dx2, state)
        mul!(tmp2, state, Dy2T)
        @. out = c2 * (tmp1 + tmp2) - m2 * state - βf * state^3
        return nothing
    end
    force!(a, u)

    ts = Float64[t0]
    us = Matrix{Float64}[copy(u)]
    vs = Matrix{Float64}[copy(v)]
    uxs = Matrix{Float64}[Dx1 * u]
    uys = Matrix{Float64}[u * Dy1T]

    for step in 1:nsteps
        for wj in _YOSHIDA4_WEIGHTS
            τ = wj * h
            @. v += 0.5 * τ * a
            @. u += τ * v
            force!(a, u)
            @. v += 0.5 * τ * a
        end
        if step % save_every == 0 || step == nsteps
            push!(ts, t0 + step * h)
            push!(us, copy(u))
            push!(vs, copy(v))
            push!(uxs, Dx1 * u)
            push!(uys, u * Dy1T)
        end
    end
    return (; t = ts, x, y, dx, dy, u = us, v = vs, ux = uxs, uy = uys)
end

"""
    yoshida4_periodic_nd(u0, v0, sides, timespan, dt; c = 1, m = 0, β = 0, save_every = 1)

Fourth-order symmetric symplectic Yoshida-4 Fourier-spectral reference integrator for
`u_tt = c² Δu - m² u - β u³` on the periodic box `sides = ((a₁, b₁), …, (a_d, b_d))` of any
dimension `d ≥ 1`. The arrays `u0` and `v0` hold the values on the grids
`periodic_fourier_grid(size(u0, μ), sides[μ])`. One force costs `O(Π_μ N_μ · Σ_μ N_μ)`.

Returns `(; t, x, u, v)`: `t` holds the saved times, `x` is the tuple of the `d` grids, and `u` and
`v` hold one array per saved step, all in the element type `T` of the data. The matrices and the
weights are computed in `Float64`, so a `T` wider than `Float64` gives no smaller error.

`timespan` and `dt` are read in `Float64`, and the span must be a whole number of steps to a
relative `1e-10`. A `Float32` step such as `0.1f0` misses that bound, so give both in `Float64`, also
for `Float32` data.
"""
function yoshida4_periodic_nd(u0::Array{T, d}, v0::Array{T, d},
        sides::NTuple{d, Tuple{Real, Real}}, timespan::Tuple{Real, Real}, dt::Real;
        c::Real = 1, m::Real = 0, β::Real = 0,
        save_every::Integer = 1) where {T <: AbstractFloat, d}
    (isconcretetype(T) && d ≥ 1) ||
        throw(ArgumentError("u0 must be an array of a concrete float type with d ≥ 1 axes"))
    size(v0) == size(u0) || throw(DimensionMismatch("u0 and v0 must share size"))
    all(N -> N ≥ 4 && iseven(N), size(u0)) ||
        throw(ArgumentError("u0 must have an even number of nodes ≥ 4 on each axis, " *
                            "got the size $(size(u0))"))
    all(isfinite, u0) && all(isfinite, v0) ||
        throw(ArgumentError("u0 and v0 must be finite"))
    all(((a, b),) -> 0 < Float64(b) - Float64(a) < Inf, sides) ||
        throw(ArgumentError("sides must be finite and increase, got $sides"))
    save_every ≥ 1 || throw(ArgumentError("save_every must be ≥ 1"))
    t0, t1 = Float64(timespan[1]), Float64(timespan[2])
    h = Float64(dt)
    # `T` holds the saved times too
    (all(isfinite ∘ T, (t0, t1, t1 - t0, h)) && h > 0) ||
        throw(ArgumentError("timespan $timespan and dt = $dt must be finite in $T, and dt positive"))
    steps = (t1 - t0) / h
    abs(steps) < typemax(Int) ||
        throw(ArgumentError("dt = $dt gives too many steps in the timespan $timespan"))
    nsteps = round(Int, steps)
    # relative to `steps`, so a reversed span and a span far shorter than `dt` fail too
    abs(steps - nsteps) ≤ 1e-10 * steps ||
        throw(ArgumentError("timespan $timespan is not a whole number of steps dt = $dt"))
    substeps = map(wj -> T(wj * h), _YOSHIDA4_WEIGHTS)
    (nsteps == 0 || all(τ -> isfinite(τ) && !iszero(τ / 2), substeps)) ||
        throw(ArgumentError("dt = $dt gives unrepresentable Yoshida-4 substeps in $T"))

    x = ntuple(μ -> T.(first(periodic_fourier_grid(size(u0, μ), sides[μ]))), d)
    all(g -> all(isfinite, g) && all(i -> g[i] < g[i + 1], 1:(length(g) - 1)), x) ||
        throw(ArgumentError("sides $sides do not give finite, distinct grid nodes in $T"))
    c2D2 = ntuple(d) do μ
        T.(Float64(c)^2 .* last(periodic_fourier_diff_matrices(size(u0, μ), sides[μ])))
    end
    m2 = T(m)^2
    βT = T(β)
    (isfinite(m2) && isfinite(βT) && all(D2 -> all(isfinite, D2), c2D2)) ||
        throw(ArgumentError("c = $c, m = $m and β = $β on the sides $sides give no finite " *
                            "coefficients in $T"))

    # Each pass applies the matrix of one axis along the first axis and moves that axis to the
    # end, so `d` passes return to the original order.
    function force(state)
        # `β * u` first: for β = 0 the cubic term is zero also where `u²` overflows
        U, A = state, @. -m2 * state - βT * state * state * state
        for μ in 1:d
            U1, A1 = reshape(U, size(u0, μ), :), reshape(A, size(u0, μ), :)
            A = permutedims(mul!(A1, c2D2[μ], U1, true, true))
            μ < d && (U = permutedims(U1))
        end
        return reshape(A, size(u0))
    end

    u, v, a = copy(u0), copy(v0), force(u0)
    ts, us, vs = T[t0], [copy(u)], [copy(v)]
    for step in 1:nsteps
        for τ in substeps
            @. v += τ / 2 * a
            @. u += τ * v
            a = force(u)
            @. v += τ / 2 * a
        end
        if step % save_every == 0 || step == nsteps
            push!(ts, t0 + step * h)
            push!(us, copy(u))
            push!(vs, copy(v))
        end
    end
    return (; t = ts, x, u = us, v = vs)
end

function yoshida4_periodic_nd(
        u0::Union{Array{Real, d}, Array{Number, d}, Array{Any, d}},
        v0::Union{Array{Real, d}, Array{Number, d}, Array{Any, d}},
        sides::NTuple{d, Tuple{Real, Real}}, timespan::Tuple{Real, Real}, dt::Real;
        c::Real = 1, m::Real = 0, β::Real = 0,
        save_every::Integer = 1) where {d}
    throw(ArgumentError("u0 must be an array of a concrete float type with d ≥ 1 axes"))
end

"""
    yoshida4_dirichlet_2d(u0_int, v0_int, xspan, yspan, timespan, dt;
                          c = 1.0, m = 0.0, β = 0.0, trap = (0.0, 0.0), save_every = 1)

Fourth-order symmetric symplectic Yoshida-4 2D DST-I spectral reference integrator for
`u_tt = c² Δu - V(x, y) u - β u³` with homogeneous Dirichlet boundary conditions on
`xspan × yspan` and optional separable harmonic trap
`V(x, y) = m² + Σ_μ (ω_μ² (x_μ - x̄_μ)² - c ω_μ)` matching
`SeparableLagrangianPDEProblem(; x_boundary = Dirichlet(), trap)`. Operates on the
`Nx × Ny` interior sine grid and returns `(; t, x, y, dx, dy, u, v)`.
"""
function yoshida4_dirichlet_2d(u0_int::AbstractMatrix{<:Real},
        v0_int::AbstractMatrix{<:Real}, xspan::Tuple{Real, Real},
        yspan::Tuple{Real, Real}, timespan::Tuple{Real, Real}, dt::Real;
        c::Real = 1.0, m::Real = 0.0, β::Real = 0.0,
        trap::Tuple{Real, Real} = (0.0, 0.0), save_every::Integer = 1)
    Nx, Ny = size(u0_int)
    size(v0_int) == (Nx, Ny) ||
        throw(DimensionMismatch("u0_int and v0_int must share size"))
    x_int, dx, _ = dirichlet_sine_grid(Nx, xspan)
    y_int, dy, _ = dirichlet_sine_grid(Ny, yspan)
    _, D2x = dirichlet_sine_diff_matrices(Nx, xspan)
    _, D2y = dirichlet_sine_diff_matrices(Ny, yspan)
    D2yT = Matrix{Float64}(transpose(D2y))

    cf = Float64(c)
    c2 = cf^2
    m2 = Float64(m)^2
    βf = Float64(β)
    cx = 0.5 * (Float64(xspan[1]) + Float64(xspan[2]))
    cy = 0.5 * (Float64(yspan[1]) + Float64(yspan[2]))
    ωx, ωy = Float64(trap[1]), Float64(trap[2])
    V = [m2 + ωx^2 * (xi - cx)^2 - cf * ωx + ωy^2 * (yj - cy)^2 - cf * ωy
         for xi in x_int, yj in y_int]

    t0, t1 = Float64(timespan[1]), Float64(timespan[2])
    h = Float64(dt)
    nsteps = round(Int, (t1 - t0) / h)
    nsteps ≥ 0 ||
        throw(ArgumentError("dt = $dt points away from the end of timespan $timespan"))
    isapprox(t0 + nsteps * h, t1; atol = 1e-12 * max(1.0, abs(t1 - t0))) ||
        throw(ArgumentError("timespan $timespan is not an integer multiple of dt = $dt"))
    save_every ≥ 1 || throw(ArgumentError("save_every must be ≥ 1"))

    u = Matrix{Float64}(u0_int)
    v = Matrix{Float64}(v0_int)
    a = zeros(Float64, Nx, Ny)
    tmp1 = zeros(Float64, Nx, Ny)
    tmp2 = zeros(Float64, Nx, Ny)

    function force!(out, state)
        mul!(tmp1, D2x, state)
        mul!(tmp2, state, D2yT)
        @. out = c2 * (tmp1 + tmp2) - V * state - βf * state^3
        return nothing
    end
    force!(a, u)

    ts = Float64[t0]
    us = Matrix{Float64}[copy(u)]
    vs = Matrix{Float64}[copy(v)]

    for step in 1:nsteps
        for wj in _YOSHIDA4_WEIGHTS
            τ = wj * h
            @. v += 0.5 * τ * a
            @. u += τ * v
            force!(a, u)
            @. v += 0.5 * τ * a
        end
        if step % save_every == 0 || step == nsteps
            push!(ts, t0 + step * h)
            push!(us, copy(u))
            push!(vs, copy(v))
        end
    end
    return (; t = ts, x = x_int, y = y_int, dx, dy, u = us, v = vs)
end

# ---- Self-check against exact solutions + failing negative control -----------

"""
    selfcheck_spectral_oracles()

Verify the 1D periodic, 1D Dirichlet, 2D periodic, and 2D Dirichlet Yoshida-4 spectral
oracles against closed-form solutions and failing negative controls.

Each closed-form solution is a single mode that the grid resolves exactly, so the spatial
error is at round-off and the error checked is the time-step error `C h⁴` of Yoshida-4. Its
bound sits above the error measured at `h` (Julia 1.13.5): `5.6e-10` 1D periodic, `1.0e-8`
1D Dirichlet, `7.4e-8` 2D periodic, `3.3e-8` 2D Dirichlet. Halving `h` divides a
fourth-order error by `2⁴ = 16`; the band `16 ± 0.5` admits the higher-order terms, which
moved the measured ratio by at most `1.1e-3`.
"""
function selfcheck_spectral_oracles()
    @testset "Spectral Yoshida-4 oracles" begin
        # 1. 1D periodic rotating nonlinear VectorWave exact solution
        c, m, β, a_amp, k_wave = 0.5, 0.5, 1.0, 0.5, 1
        ω = sqrt(c^2 * k_wave^2 + m^2 + β * a_amp^2)
        x, _, _ = periodic_fourier_grid(32, (0.0, 2π))
        u0 = hcat(a_amp .* cos.(k_wave .* x), a_amp .* sin.(k_wave .* x))
        v0 = hcat(a_amp .* ω .* sin.(k_wave .* x), -a_amp .* ω .* cos.(k_wave .* x))
        accel_vw!(out, U, D2, _) = begin
            mul!(out, D2, U)
            r2 = @. U[:, 1]^2 + U[:, 2]^2
            @. out = c^2 * out - (m^2 + β * r2) * U
            return nothing
        end
        ref = yoshida4_periodic_1d(u0, v0, (0.0, 2π), (0.0, 2.0), 0.01, accel_vw!)
        ref_fine = yoshida4_periodic_1d(u0, v0, (0.0, 2π), (0.0, 2.0), 0.005, accel_vw!)
        u_ex = hcat(a_amp .* cos.(k_wave .* x .- ω * 2.0),
            a_amp .* sin.(k_wave .* x .- ω * 2.0))
        err_c = maximum(abs, ref.u[end] .- u_ex)
        err_f = maximum(abs, ref_fine.u[end] .- u_ex)
        @test err_c < 1e-9
        @test 15.5 < err_c / err_f < 16.5

        # Negative control: flipping sign of quartic coupling must fail badly (an O(1)
        # change of the solution, measured 0.52, against the 0.1 bound)
        accel_bad!(out, U, D2, _) = begin
            mul!(out, D2, U)
            r2 = @. U[:, 1]^2 + U[:, 2]^2
            @. out = c^2 * out - (m^2 - β * r2) * U
            return nothing
        end
        ref_bad = yoshida4_periodic_1d(u0, v0, (0.0, 2π), (0.0, 2.0), 0.01, accel_bad!)
        @test maximum(abs, ref_bad.u[end] .- u_ex) > 0.1

        # 2. 1D Dirichlet linear Wave standing mode
        x_int, _, _ = dirichlet_sine_grid(31, (0.0, 1.0))
        c_w = 0.5
        ω_w = π * c_w
        u0_d = reshape(0.8 .* sin.(π .* x_int), :, 1)
        v0_d = reshape(0.8 * ω_w .* sin.(π .* x_int), :, 1)
        accel_w!(out, U, D2, _) = begin
            mul!(out, D2, U)
            out .*= c_w^2
            return nothing
        end
        ref_d = yoshida4_dirichlet_1d(u0_d, v0_d, (0.0, 1.0), (0.0, 2.0), 0.01, accel_w!)
        ref_df = yoshida4_dirichlet_1d(u0_d, v0_d, (0.0, 1.0), (0.0, 2.0), 0.005, accel_w!)
        u_ex_d = (0.8 * cos(ω_w * 2.0) + 0.8 * sin(ω_w * 2.0)) .* sin.(π .* ref_d.x)
        err_dc = maximum(abs, vec(ref_d.u[end]) .- u_ex_d)
        err_df = maximum(abs, vec(ref_df.u[end]) .- u_ex_d)
        @test err_dc < 2e-8
        @test 15.5 < err_dc / err_df < 16.5

        # 3. 2D periodic linear Klein–Gordon standing wave
        x2, _, _ = periodic_fourier_grid(16, (0.0, 1.0))
        y2, _, _ = periodic_fourier_grid(16, (0.0, 1.0))
        c2, m2 = 0.5, 0.7
        ω2 = sqrt(c2^2 * (4π^2 + 4π^2) + m2^2)
        u0_2d = [cos(2π * xi) * cos(2π * yj) for xi in x2, yj in y2]
        v0_2d = zeros(Float64, 16, 16)
        ref_2d = yoshida4_periodic_2d(u0_2d, v0_2d, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
            0.005; c = c2, m = m2, β = 0.0)
        ref_2df = yoshida4_periodic_2d(u0_2d, v0_2d, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
            0.0025; c = c2, m = m2, β = 0.0)
        u_ex_2d = cos(ω2 * 1.0) .* u0_2d
        err_2c = maximum(abs, ref_2d.u[end] .- u_ex_2d)
        err_2f = maximum(abs, ref_2df.u[end] .- u_ex_2d)
        @test err_2c < 1e-7
        @test 15.5 < err_2c / err_2f < 16.5

        # 4. 2D Dirichlet linear Klein–Gordon standing mode + trapped negative control
        xd2, _, _ = dirichlet_sine_grid(15, (0.0, 1.0))
        yd2, _, _ = dirichlet_sine_grid(15, (0.0, 1.0))
        ωd2 = sqrt(c2^2 * (π^2 + π^2) + m2^2)
        u0_d2 = [sin(π * xi) * sin(π * yj) for xi in xd2, yj in yd2]
        v0_d2 = zeros(Float64, 15, 15)
        ref_d2 = yoshida4_dirichlet_2d(u0_d2, v0_d2, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
            0.01; c = c2, m = m2, β = 0.0)
        ref_d2f = yoshida4_dirichlet_2d(u0_d2, v0_d2, (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
            0.005; c = c2, m = m2, β = 0.0)
        u_ex_d2 = cos(ωd2 * 1.0) .* u0_d2
        err_d2c = maximum(abs, ref_d2.u[end] .- u_ex_d2)
        err_d2f = maximum(abs, ref_d2f.u[end] .- u_ex_d2)
        @test err_d2c < 1e-7
        @test 15.5 < err_d2c / err_d2f < 16.5
        # Negative control: adding a harmonic trap must move the solution by O(1)
        ref_d2_trap = yoshida4_dirichlet_2d(u0_d2, v0_d2, (0.0, 1.0), (0.0, 1.0),
            (0.0, 1.0), 0.01; c = c2, m = m2, β = 0.0, trap = (0.0, 4.0))
        @test maximum(abs, ref_d2_trap.u[end] .- u_ex_d2) > 0.1
    end
    return nothing
end
