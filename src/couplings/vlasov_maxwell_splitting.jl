"""
    VlasovMaxwellSplitting(; nmodes::Integer = 4, nx::Integer = 32, nv::Integer = 64)
    VlasovMaxwellSplitting(nmodes::Integer, nx::Integer, nv::Integer)

The symmetric splitting of the 1D2V Vlasov–Maxwell Hamiltonian into the exact flows of its four
parts, for `VlasovMaxwell1D2VProblem`, with particles and Fourier fields of `nmodes` modes on no
grid. On `[0, L)`, `L = 2π/k`, with `K = nmodes` and `k_m = m k`, the fields are

```math
A_y = A_0 + \\sum_{m=1}^{K} A^c_m \\cos(k_m x) + A^s_m \\sin(k_m x), \\quad
E_y = E_{y,0} + \\sum_{m=1}^{K} E^c_{y,m} \\cos(k_m x) + E^s_{y,m} \\sin(k_m x), \\quad
E_x = \\sum_{m=1}^{K} E^c_{x,m} \\cos(k_m x) + E^s_{x,m} \\sin(k_m x),
```

and `B_z = ∂ₓA_y`. The particles carry the canonical variables `(x, v_x, p_y = v_y + A_y(x))`. The
exact flows over a time `τ` are those of

- `H_E`: `v_x += τ E_x(x)`, `v_y += τ E_y(x)`, and every coefficient of `A_y` decreases by `τ` times
  that of `E_y`;
- `H_B`: `E^{c,s}_{y,m} += τ k_m² A^{c,s}_m`;
- `H_{p_y}`: `v_x += τ v_y B_z(x)`, and `E_y` decreases by `τ` times the Fourier coefficients of
  the current `J_y = Σ w v_y δ(x - x_p)`;
- `H_{p_x}`: `x' = x + τ v_x`, `v_y += A_y(x) - A_y(x')`, and `E_x` decreases by the current `J_x`
  integrated exactly along the straight path from `x` to `x'`; then `x'` wraps into `[0, L]` by
  `mod(x', L)`, which rounds to `L` for a tiny negative `x'`.

The four parts are those of the Hamiltonian splitting of N. Crouseilles, L. Einkemmer and E. Faou
(*J. Comput. Phys.* 283, 224–240, 2015, doi:10.1016/j.jcp.2014.11.029), in the particle form of
M. Kraus, K. Kormann, P. J. Morrison and E. Sonnendrücker (*J. Plasma Phys.* 83, 905830401, 2017,
doi:10.1017/S002237781700040X), whose `H_{p_x}` also integrates the current along each path.

One step of size `h` is `H_E(h/2) H_B(h/2) H_{p_y}(h/2) H_{p_x}(h) H_{p_y}(h/2) H_B(h/2) H_E(h/2)`.
Each flow is exact and symplectic, `p_y` of every particle is kept to round-off, and so is the
Gauss law, because the exact current of `H_{p_x}` changes `E_x` by the change of the particles'
charge density. These hold while the run is stable: the fields' part of the step,
`H_E(h/2) H_B(h) H_E(h/2)`, is the Störmer–Verlet method for the light waves of wave number `k_m`,
which is stable only for `h k_m < 2`. A run with `h · nmodes · k` above 2 can diverge; the
default problem over `(0, 35)` with `h = 0.1` keeps its invariants at `nmodes = 16`
(`h · nmodes · k = 2`) and diverges at `nmodes = 17`. The initial `E_x` solves the Gauss law
from the deposited density, whose round-off is divided by `k_m`; in `Float32`, where `k σ`
approaches `eps(Float32)`, the energy of that round-off is of the order of the kinetic energy,
and the total energy is not kept.

The loading is a quiet start of `N = 2 nx nv` particles of weight `L/N`: for each of the `nx`
positions `x = L (i - ½)/nx` and each `j = 1, …, nv/2`, the speeds
`|v_x| = σ_x |Φ⁻¹(½ + ½ r₂(j))|` and `v_y = v_beam + σ_y Φ⁻¹(r₃(j))`, with `r_b` the radical
inverse in base `b` and `Φ⁻¹` the normal quantile, give the four particles `(s_x |v_x|, s_y v_y)`,
`s_x, s_y ∈ (-1, 1)`. The quantile is Acklam's rational approximation, accurate to a relative
`1.15e-9` on `[1e-12, 1 - 1e-12]`. `nmodes`, `nx` and `nv` are integers of at least 1 and not
`Bool`s, `nv` is even, and each count and `N` fit in `Int`; each violation throws an
`ArgumentError`. `VlasovMaxwellSplitting(nmodes, nx, nv)` takes the same counts by position.
"""
struct VlasovMaxwellSplitting
    nmodes::Int
    nx::Int
    nv::Int

    function VlasovMaxwellSplitting(nmodes::Integer, nx::Integer, nv::Integer)
        _vm_count(nmodes, :nmodes)
        _vm_count(nx, :nx)
        _vm_count(nv, :nv)
        iseven(nv) || throw(ArgumentError("nv must be even, got $nv"))
        (nv <= typemax(Int) ÷ 2 && nx <= typemax(Int) ÷ (2 * Int(nv))) ||
            throw(ArgumentError(
                "the particle count 2 nx nv must fit in Int, got nx = $nx, nv = $nv"))
        return new(nmodes, nx, nv)
    end
end

function VlasovMaxwellSplitting(; nmodes::Integer = 4, nx::Integer = 32, nv::Integer = 64)
    return VlasovMaxwellSplitting(nmodes, nx, nv)
end

function _vm_count(n::Integer, name::Symbol)
    (n isa Bool || n < 1) && throw(ArgumentError(
        "$name must be an integer of at least 1, not a Bool, got $n"))
    n <= typemax(Int) || throw(ArgumentError("$name must fit in Int, got $n"))
    return nothing
end

# Acklam's rational approximation of the standard normal quantile `Φ⁻¹(p)`, with a relative error
# below 1.15e-9 on `[1e-12, 1 - 1e-12]`, for `p` in `(0, 1)`.
function _acklam_norminv(p::Float64)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00)
    plow = 0.02425
    if p < plow || p > 1.0 - plow
        q = sqrt(-2.0 * log(min(p, 1.0 - p)))
        z = (((((c[1] * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) * q + c[6]) /
            ((((d[1] * q + d[2]) * q + d[3]) * q + d[4]) * q + 1.0)
        return p < plow ? z : -z
    end
    q = p - 0.5
    r = q * q
    return (((((a[1] * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * r + a[6]) * q /
           (((((b[1] * r + b[2]) * r + b[3]) * r + b[4]) * r + b[5]) * r + 1.0)
end

# The particles, the Fourier coefficients of the fields, the invariants `p_y(t₀)` and the two
# deposit buffers of one run.
mutable struct _VMState{T <: AbstractFloat}
    x::Vector{T}
    vx::Vector{T}
    vy::Vector{T}
    w::Vector{T}
    py0::Vector{T}
    A0::T
    Ac::Vector{T}
    As::Vector{T}
    Ey0::T
    Eyc::Vector{T}
    Eys::Vector{T}
    Exc::Vector{T}
    Exs::Vector{T}
    cbuf::Vector{T}
    sbuf::Vector{T}
    k::T
    L::T
end

# `(A_y(x), B_z(x))`.
function _vm_potential(s::_VMState{T}, x::T) where {T}
    Ay = s.A0
    Bz = zero(T)
    @inbounds for m in eachindex(s.Ac)
        km = m * s.k
        sm, cm = sincos(km * x)
        Ay += s.Ac[m] * cm + s.As[m] * sm
        Bz += km * (s.As[m] * cm - s.Ac[m] * sm)
    end
    return Ay, Bz
end

# `(E_x(x), E_y(x))`.
function _vm_electric(s::_VMState{T}, x::T) where {T}
    Ex = zero(T)
    Ey = s.Ey0
    @inbounds for m in eachindex(s.Exc)
        sm, cm = sincos(m * s.k * x)
        Ex += s.Exc[m] * cm + s.Exs[m] * sm
        Ey += s.Eyc[m] * cm + s.Eys[m] * sm
    end
    return Ex, Ey
end

# The Fourier coefficients `(2/L) Σ w (cos, sin)(k_m x)` of the particles' charge density, in the
# two buffers.
function _vm_density!(s::_VMState{T}) where {T}
    (; x, w, cbuf, sbuf, k, L) = s
    c2 = 2 / L
    @inbounds for m in eachindex(cbuf)
        km = m * k
        rc = zero(T)
        rs = zero(T)
        for p in eachindex(x)
            sm, cm = sincos(km * x[p])
            rc += w[p] * cm
            rs += w[p] * sm
        end
        cbuf[m] = c2 * rc
        sbuf[m] = c2 * rs
    end
    return nothing
end

# Sets `E_x` to the solution of the Gauss law `∂ₓE_x = ρ - 1`.
function _vm_solve_gauss!(s::_VMState)
    _vm_density!(s)
    @inbounds for m in eachindex(s.Exc)
        km = m * s.k
        s.Exs[m] = s.cbuf[m] / km
        s.Exc[m] = -s.sbuf[m] / km
    end
    return nothing
end

# `max_m max(|k_m E^s_{x,m} - ρ^c_m|, |-k_m E^c_{x,m} - ρ^s_m|)`.
function _vm_gauss_residual(s::_VMState{T}) where {T}
    _vm_density!(s)
    g = zero(T)
    @inbounds for m in eachindex(s.Exc)
        km = m * s.k
        g = max(g, abs(km * s.Exs[m] - s.cbuf[m]), abs(-km * s.Exc[m] - s.sbuf[m]))
    end
    return g
end

# The position `L (ix - ½)/nx`, in `[0, L)`: the quotient is formed first, so that no product with
# `L` overflows, and a node that rounds to `L` wraps to 0.
_vm_node(L::T, ix::Int, nx::Int) where {T} = mod(L * (T(2ix - 1) / T(2nx)), L)

function _vm_setup(problem::VlasovMaxwell1D2VProblem{T},
        method::VlasovMaxwellSplitting) where {T}
    K = method.nmodes
    nx = method.nx
    nh = method.nv ÷ 2
    k = problem.k
    isfinite(K * k) || throw(ArgumentError(
        "the highest wave number nmodes * k must be finite, got $K * $k"))
    L = xspan(problem)[2]
    N = 4 * nx * nh
    x = Vector{T}(undef, N)
    vx = Vector{T}(undef, N)
    vy = Vector{T}(undef, N)
    w = fill(L / N, N)
    σx, σy = problem.sigma
    vb = problem.v_beam
    p = 0
    for ix in 1:nx
        xi = _vm_node(L, ix, nx)
        for j in 1:nh
            r2 = _radical_inverse(j, 2, Float64)
            r3 = _radical_inverse(j, 3, Float64)
            dvx = convert(T, Float64(σx) * abs(_acklam_norminv(0.5 + 0.5 * r2)))
            dvy = convert(T, Float64(vb) + Float64(σy) * _acklam_norminv(r3))
            for sx in (-1, 1), sy in (-1, 1)

                p += 1
                x[p] = xi
                vx[p] = sx * dvx
                vy[p] = sy * dvy
            end
        end
    end
    As = zeros(T, K)
    As[1] = problem.beta0 / k
    s = _VMState{T}(x, vx, vy, w, similar(x), zero(T), zeros(T, K), As, zero(T),
        zeros(T, K), zeros(T, K), zeros(T, K), zeros(T, K), zeros(T, K), zeros(T, K), k, L)
    @inbounds for q in eachindex(x)
        s.py0[q] = vy[q] + first(_vm_potential(s, x[q]))
    end
    _vm_solve_gauss!(s)
    return s
end

# The exact flow of `H_E = ½ ∫ (E_x² + E_y²) dx`.
function _vm_flow_E!(s::_VMState{T}, τ::T) where {T}
    (; x, vx, vy, Ac, As, Eyc, Eys) = s
    Ey0 = s.Ey0
    @inbounds for p in eachindex(x)
        Ex, Ey = _vm_electric(s, x[p])
        vx[p] += τ * Ex
        vy[p] += τ * Ey
    end
    s.A0 -= τ * Ey0
    @inbounds for m in eachindex(Ac)
        Ac[m] -= τ * Eyc[m]
        As[m] -= τ * Eys[m]
    end
    return nothing
end

# The exact flow of `H_B = ½ ∫ (∂ₓA_y)² dx`.
function _vm_flow_B!(s::_VMState{T}, τ::T) where {T}
    (; Ac, As, Eyc, Eys, k) = s
    @inbounds for m in eachindex(Ac)
        km2 = (m * k)^2
        Eyc[m] += τ * km2 * Ac[m]
        Eys[m] += τ * km2 * As[m]
    end
    return nothing
end

# The exact flow of `H_{p_y} = ½ Σ w (p_y - A_y(x))²`, along which `x`, `v_y` and `A_y` are fixed.
function _vm_flow_py!(s::_VMState{T}, τ::T) where {T}
    (; x, vx, vy, w, Ac, As, Eyc, Eys, cbuf, sbuf, k, L) = s
    fill!(cbuf, zero(T))
    fill!(sbuf, zero(T))
    j0 = zero(T)
    @inbounds for p in eachindex(x)
        wy = w[p] * vy[p]
        j0 += wy
        Bz = zero(T)
        for m in eachindex(cbuf)
            km = m * k
            sm, cm = sincos(km * x[p])
            Bz += km * (As[m] * cm - Ac[m] * sm)
            cbuf[m] += wy * cm
            sbuf[m] += wy * sm
        end
        vx[p] += τ * vy[p] * Bz
    end
    s.Ey0 -= τ * j0 / L
    jscale = 2 * τ / L
    @inbounds for m in eachindex(Eyc)
        Eyc[m] -= jscale * cbuf[m]
        Eys[m] -= jscale * sbuf[m]
    end
    return nothing
end

# The exact flow of `H_{p_x} = ½ Σ w v_x²`: each particle moves on its straight path, and `E_x`
# changes by the current integrated exactly along it,
# `∫₀^τ v_x (cos, sin)(k_m (x + t v_x)) dt = ((sin, -cos)(k_m x') - (sin, -cos)(k_m x)) / k_m`.
# Returns `false`, before it moves the particle, at the first `x'` whose highest phase
# `k_K x'` is not finite.
function _vm_flow_px!(s::_VMState{T}, τ::T) where {T}
    (; x, vx, vy, w, Ac, As, Exc, Exs, cbuf, sbuf, k, L) = s
    fill!(cbuf, zero(T))
    fill!(sbuf, zero(T))
    A0 = s.A0
    kK = length(cbuf) * k
    @inbounds for p in eachindex(x)
        xo = x[p]
        xn = xo + τ * vx[p]
        isfinite(kK * xn) || return false
        Ay_old = A0
        Ay_new = A0
        for m in eachindex(cbuf)
            km = m * k
            so, co = sincos(km * xo)
            sn, cn = sincos(km * xn)
            Ay_old += Ac[m] * co + As[m] * so
            Ay_new += Ac[m] * cn + As[m] * sn
            cbuf[m] += w[p] * (sn - so) / km
            sbuf[m] += w[p] * (co - cn) / km
        end
        vy[p] += Ay_old - Ay_new
        x[p] = mod(xn, L)
    end
    escale = 2 / L
    @inbounds for m in eachindex(Exc)
        Exc[m] -= escale * cbuf[m]
        Exs[m] -= escale * sbuf[m]
    end
    return true
end

function _vm_isfinite(s::_VMState)
    return all(isfinite, s.x) && all(isfinite, s.vx) && all(isfinite, s.vy) &&
           isfinite(s.A0) && all(isfinite, s.Ac) && all(isfinite, s.As) &&
           isfinite(s.Ey0) && all(isfinite, s.Eyc) && all(isfinite, s.Eys) &&
           all(isfinite, s.Exc) && all(isfinite, s.Exs)
end

# One symmetric step of size `h`; `false` where the state is not finite after it.
function _vm_step!(s::_VMState{T}, h::T) where {T}
    half = h / 2
    _vm_flow_E!(s, half)
    _vm_flow_B!(s, half)
    _vm_flow_py!(s, half)
    _vm_flow_px!(s, h) || return false
    _vm_flow_py!(s, half)
    _vm_flow_B!(s, half)
    _vm_flow_E!(s, half)
    return _vm_isfinite(s)
end

# The kinetic, `E_x`, `E_y` and `B_z` energies, the Gauss residual and the `p_y` residual.
function _vm_diagnostics(s::_VMState{T}) where {T}
    (; x, vx, vy, w, py0, Ac, As, Eyc, Eys, Exc, Exs, k, L) = s
    Ekin = zero(T)
    py_res = zero(T)
    @inbounds for p in eachindex(x)
        Ekin += w[p] * (vx[p]^2 + vy[p]^2) / 2
        py_res = max(py_res, abs(vy[p] + first(_vm_potential(s, x[p])) - py0[p]))
    end
    sx = zero(T)
    sy = zero(T)
    sbz = zero(T)
    @inbounds for m in eachindex(Ac)
        sx += Exc[m]^2 + Exs[m]^2
        sy += Eyc[m]^2 + Eys[m]^2
        sbz += (m * k)^2 * (Ac[m]^2 + As[m]^2)
    end
    EEx = L / 4 * sx
    EEy = L / 2 * s.Ey0^2 + L / 4 * sy
    EBz = L / 4 * sbz
    return Ekin, EEx, EEy, EBz, _vm_gauss_residual(s), py_res
end

"""
    integrate(problem::VlasovMaxwell1D2VProblem, method::VlasovMaxwellSplitting)

Integrate `problem` over its `timespan` with `ntimesteps` steps of its `timestep`, each one
symmetric step of the exact Hamiltonian splitting of `method`, and return the histories, one entry
per time, and the final particles:

- `times`: `t₀ + n h` for `n = 0, …, nsteps`.
- `kinetic_energy`: `½ Σ w (v_x² + v_y²)`.
- `Ex_energy`: `(L/4) Σ (E^c_{x,m}² + E^s_{x,m}²)`.
- `Ey_energy`: `(L/2) E_{y,0}² + (L/4) Σ (E^c_{y,m}² + E^s_{y,m}²)`.
- `Bz_energy`: `(L/4) Σ k_m² (A^c_m² + A^s_m²)`.
- `total_energy`: the sum of the four.
- `gauss_residual`: `max_m max(|k_m E^s_{x,m} - ρ^c_m|, |-k_m E^c_{x,m} - ρ^s_m|)`, with
  `(ρ^c_m, ρ^s_m) = (2/L) Σ w (cos, sin)(k_m x)`.
- `py_residual`: `max_p |v_{y,p} + A_y(x_p) - p_{y,p}(t₀)|`.
- `positions`: the final positions, in `[0, L]`.
- `velocities`: the final velocities, a `2 × N` matrix of rows `v_x` and `v_y`.
- `weights`: the particle weights, each `L/N`.

A highest wave number `nmodes * k` that is not finite throws an `ArgumentError`, and so does a
step after which the state is not finite; that error names the step. A finite state whose energy
overflows gives `Inf` or `NaN` in the histories and throws no error.
"""
function integrate(problem::VlasovMaxwell1D2VProblem{T},
        method::VlasovMaxwellSplitting) where {T}
    t0, t1 = timespan(problem)
    h = timestep(problem)
    nsteps = ntimesteps(t0, t1, h)
    s = _vm_setup(problem, method)

    times = Vector{T}(undef, nsteps + 1)
    kinetic_energy = similar(times)
    Ex_energy = similar(times)
    Ey_energy = similar(times)
    Bz_energy = similar(times)
    gauss_residual = similar(times)
    py_residual = similar(times)

    times[1] = t0
    kinetic_energy[1], Ex_energy[1], Ey_energy[1], Bz_energy[1],
    gauss_residual[1],
    py_residual[1] = _vm_diagnostics(s)
    for n in 1:nsteps
        _vm_step!(s, h) ||
            throw(ArgumentError("the state is not finite after step $n"))
        times[n + 1] = t0 + n * h
        kinetic_energy[n + 1], Ex_energy[n + 1], Ey_energy[n + 1], Bz_energy[n + 1],
        gauss_residual[n + 1], py_residual[n + 1] = _vm_diagnostics(s)
    end
    total_energy = kinetic_energy .+ Ex_energy .+ Ey_energy .+ Bz_energy

    velocities = permutedims(hcat(s.vx, s.vy))
    return (; times, kinetic_energy, Ex_energy, Ey_energy, Bz_energy, total_energy,
        gauss_residual, py_residual, positions = copy(s.x), velocities, weights = copy(s.w))
end
