"""
    RationalChebyshevKvHAnsatz(; Nx, Nv, Lv, Vc = Inf, vanhove = true)

The classical (`ħ = 0`) Koopman–van Hove wavefunction `ψ(t, x, v)` of a 1D1V
[`LowVlasovProblem`](@ref), on a Fourier × rational-Chebyshev basis in a sheared, phase-detrended
frame:

```math
\\psi(t, x, v) = e^{\\mathrm{i} v^2 t / 2} \\sqrt{1 - y^2}\\, \\chi(t, x - v t, y), \\qquad
v = L_v \\frac{y}{\\sqrt{1 - y^2}}.
```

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

The field mode `k = 0` is excluded, a neutralising background. `Vc` sets the window
`W(v) = exp(-(v / Vc)⁶)` on the velocity quadrature of the field and of the kinetic energy;
`Vc = Inf` is `W ≡ 1`. The element type is `T = float(typeof(Lv))`, and `Vc` is converted to `T`.
Throws `ArgumentError` for `Nx < 2`, `Nv < 2`, a `Bool`, non-finite or non-positive `Lv`, and a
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
    Nx ≥ 2 || throw(ArgumentError("Nx must be at least 2, got $Nx"))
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
# and the time step.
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

    return KvHBasis{T}(
        T(L), Nx, Nv, timestep(problem), T(L / Nx), T(Lv * R(π) / Nv), T.(xs),
        T.(kx), T.(Dx), T.(ys), T.(s), T.(vs), T.(window), T.(Dy), T.(Dv), Complex{T}.(F),
        ansatz.vanhove)
end

# The complex matrix `χ = Q + iP` of a state `z = (vec Q, vec P)`.
function _kvh_chi(basis::KvHBasis, z::AbstractVector)
    n = basis.Nx * basis.Nv
    Q = reshape(view(z, 1:n), basis.Nx, basis.Nv)
    P = reshape(view(z, (n + 1):(2n)), basis.Nx, basis.Nv)
    return complex.(Q, P)
end

# The density weight `f` at the nodes, with `χ_ξ = Dx χ` and `χ_v = χ Dvᵀ`, which the gradient
# reads again: the cancellation identity `s²(2g + y ∂_y g) + 2 Im(conj(χ_ξ) χ_v)`, `g = |χ|²`, or
# `g` alone for the Koopman–von Neumann control.
function _kvh_density(basis::KvHBasis, χ::AbstractMatrix)
    χξ = basis.Dx * χ
    χv = χ * transpose(basis.Dv)
    g = abs2.(χ)
    basis.vanhove || return g, χξ, χv
    dg = g * transpose(basis.Dy)
    f = similar(g)
    for j in 1:(basis.Nv), i in 1:(basis.Nx)

        f[i, j] = basis.s[j]^2 * (2 * g[i, j] + basis.ys[j] * dg[i, j]) +
                  2 * imag(conj(χξ[i, j]) * χv[i, j])
    end
    return f, χξ, χv
end

# The density modes `ρ̂ₘ = w_χ ∑ⱼ W(vⱼ) e^{-i kₘ vⱼ t} f̂ₘⱼ` for `m ≥ 2`, and `ρ̂₁ = 0`.
function _kvh_modes(basis::KvHBasis, f::AbstractMatrix{S}, t) where {S}
    fhat = (basis.F * f) ./ basis.Nx
    ρ = zeros(Complex{S}, basis.Nx)
    for m in 2:(basis.Nx)
        acc = zero(Complex{S})
        for j in 1:(basis.Nv)
            acc += basis.window[j] * cis(-basis.kx[m] * basis.vs[j] * t) * fhat[m, j]
        end
        ρ[m] = basis.wchi * acc
    end
    return ρ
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
`ρ̂₁ = 0`.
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
    t = convert(T, t)
    Nx, Nv = basis.Nx, basis.Nv
    χ = _kvh_chi(basis, z)
    f, χξ, χv = _kvh_density(basis, χ)
    ρ = _kvh_modes(basis, f, t)
    S = real(eltype(χ))
    # dH̃ = Re ∑ₘ (L / kₘ²) conj(ρ̂ₘ) dρ̂ₘ = ∑ᵢⱼ Φᵢⱼ dfᵢⱼ
    Φhat = zeros(Complex{S}, Nx, Nv)
    for j in 1:Nv, m in 2:Nx

        Φhat[m, j] = basis.L * basis.wchi / basis.kx[m]^2 * ρ[m] * basis.window[j] *
                     cis(basis.kx[m] * basis.vs[j] * t)
    end
    Φ = real.(basis.F' * Φhat) ./ Nx
    if basis.vanhove
        s2 = basis.s .^ 2
        adj_dg = (Φ .* transpose(s2 .* basis.ys)) * basis.Dy
        G = (2 .* transpose(s2) .* Φ .+ adj_dg) .* χ
        G .+= transpose(basis.Dx) * ((-im) .* Φ .* χv)
        G .+= (im .* Φ .* χξ) * basis.Dv
    else
        G = Φ .* χ
    end
    n = Nx * Nv
    for k in 1:n
        g[k] = 2 * real(G[k])
        g[n + k] = 2 * imag(G[k])
    end
    return g
end

# The residual `r = z₁ - zₙ - (h / (2 w_tot)) 𝕁 ∇H̃((zₙ + z₁)/2, tₘ)` of a midpoint step,
# `𝕁∇H̃ = (∂H̃/∂P, -∂H̃/∂Q)`.
function _kvh_residual!(r::AbstractVector, z1::AbstractVector, p)
    (; basis, zn, tm) = p
    zm = (zn .+ z1) ./ 2
    grad = kvh_gradient!(similar(zm), basis, zm, tm)
    c = basis.h / (2 * basis.wx * basis.wchi)
    n = length(zn) ÷ 2
    for k in 1:n
        r[k] = z1[k] - zn[k] - c * grad[n + k]
        r[n + k] = z1[n + k] - zn[n + k] + c * grad[k]
    end
    return r
end

"""
    kvh_step(basis, zn, tn) -> (z₁, residual, converged)

One implicit midpoint step of the length `basis.h` from the state `zn` at the time `tn` since the
start, solved by a GeometricSolvers `Newton` with a `GMRES` to `f_abstol = 512 eps(T)` in the max
norm, in at least two Newton iterations. `residual` is the max norm of the midpoint residual at
`z₁`, and `converged` whether the solve returned `SUCCESS`.

In `Float32` the first Newton iterate can already have a residual below `512 eps(T)`, about
`5e-5`, and an error of that size changes the norm by about as much at every step; the second
iteration reduces that error, and with it the drift of the norm and the energy.
"""
function kvh_step(basis::KvHBasis{T}, zn::AbstractVector{T}, tn::Real) where {T}
    p = (; basis, zn, tm = convert(T, tn) + basis.h / 2)
    problem = GeometricSolvers.NonlinearProblem(_kvh_residual!)
    method = GeometricSolvers.Newton(; linsolve = GeometricSolvers.GMRES())
    options = GeometricSolvers.Options(T; f_abstol = 512 * eps(T), f_reltol = zero(T),
        norm = GeometricSolvers.MaxNorm(), min_iterations = 2)
    z1, status = GeometricSolvers.solve(problem, copy(zn), method, p; options)
    r = _kvh_residual!(similar(z1), z1, p)
    return z1, maximum(abs, r), status.code === GeometricSolvers.SUCCESS
end

# The nodes and weights of the `n`-point Gauss–Legendre rule on `[-1, 1]` (Golub–Welsch).
function _gauss_legendre(::Type{T}, n::Int) where {T}
    R = promote_type(T, Float64)
    β = [k / sqrt(R(4k^2 - 1)) for k in 1:(n - 1)]
    J = zeros(R, n, n)
    for k in 1:(n - 1)
        J[k, k + 1] = J[k + 1, k] = β[k]
    end
    λ, V = eigen(Symmetric(J))
    return T.(λ), T.(2 .* V[1, :] .^ 2)
end

# `∫₀¹ integrand(u) du` by globally adaptive bisection: the panel of the largest error estimate,
# the difference of its Gauss–Legendre value and the sum over its halves, is split until the
# estimates sum to `64 eps(T)` of the value, or 500 panels.
function _kvh_adaptive_integral(integrand::I, nodes::Vector{T}, weights::Vector{T}) where {
        I, T}
    rule(a, b) = (b - a) / 2 *
                 sum(weights[k] * integrand((a + b) / 2 + (b - a) / 2 * nodes[k])
    for k in eachindex(nodes))
    lo, hi = T[zero(T)], T[one(T)]
    coarse = T[rule(zero(T), one(T))]
    fine, err = T[], T[]
    function refine!(k)
        m = (lo[k] + hi[k]) / 2
        value = rule(lo[k], m) + rule(m, hi[k])
        k > length(fine) ? (push!(fine, value); push!(err, abs(value - coarse[k]))) :
        (fine[k] = value; err[k] = abs(value - coarse[k]))
        return nothing
    end
    refine!(1)
    while sum(err) > 64 * eps(T) * abs(sum(fine)) && length(lo) < 500
        k = argmax(err)
        a, b = lo[k], hi[k]
        m = (a + b) / 2
        hi[k] = m
        coarse[k] = rule(a, m)
        push!(lo, m)
        push!(hi, b)
        push!(coarse, rule(m, b))
        refine!(k)
        refine!(length(lo))
    end
    return sum(fine)
end

"""
    kvh_initial_state(basis, problem) -> z₀

The start `χᵢⱼ = √(|ψ₀|²(ξᵢ, vⱼ) / (1 - yⱼ²))`, real, with
`|ψ₀|²(x, v) = v⁻² ∫₀^v s f₀(x, s) ds = ∫₀¹ u f₀(x, uv) du`, which is `f₀(x, 0)/2` at `v = 0`. The
integral is adaptive in `u`, so it resolves the peak of width `1/|v|` at `u = 0` of the largest
nodes. Throws `ArgumentError` for a value of `f₀` that is negative or not finite, naming the point,
and for a start of zero norm.
"""
function kvh_initial_state(basis::KvHBasis{T}, problem::LowVlasovProblem{T}) where {T}
    f0 = problem.initial_distribution
    params = parameters(problem)
    nodes, weights = _gauss_legendre(T, 8)
    Nx, Nv = basis.Nx, basis.Nv
    z = zeros(T, 2 * Nx * Nv)
    for j in 1:Nv, i in 1:Nx

        x, v = basis.xs[i], basis.vs[j]
        integrand = function (u)
            fval = convert(T, f0(x, u * v, params))
            (isfinite(fval) && fval ≥ zero(T)) || throw(ArgumentError(
                "initial_distribution must be finite and non-negative, got $fval at ($x, $(u * v))"))
            return u * fval
        end
        z[i + Nx * (j - 1)] = sqrt(_kvh_adaptive_integral(integrand, nodes, weights)) /
                              basis.s[j]
    end
    basis.wx * basis.wchi * sum(abs2, z) > zero(T) || throw(ArgumentError(
        "the start has zero norm: initial_distribution vanishes at every quadrature point"))
    return z
end

# The kinetic energy `w_tot ∑ᵢⱼ W(vⱼ) (vⱼ²/2) fᵢⱼ`, the electric energy and the norm of a state.
function _kvh_record(basis::KvHBasis{T}, z::AbstractVector{T}, t::T) where {T}
    f, _, _ = _kvh_density(basis, _kvh_chi(basis, z))
    w_tot = basis.wx * basis.wchi
    kinetic = zero(T)
    for j in 1:(basis.Nv), i in 1:(basis.Nx)

        kinetic += basis.window[j] * basis.vs[j]^2 / 2 * f[i, j]
    end
    return _kvh_energy(basis, _kvh_modes(basis, f, t)), w_tot * kinetic,
    w_tot * sum(abs2, z)
end

"""
    integrate(problem::LowVlasovProblem, ansatz::RationalChebyshevKvHAnsatz)

Integrate a 1D1V [`LowVlasovProblem`](@ref) with the Koopman–van Hove wavefunction of a
[`RationalChebyshevKvHAnsatz`](@ref) by the implicit midpoint rule. Returns
`(; times, electric_energy, kinetic_energy, total_energy, norm, residual, state, converged)`:

- `times`: the step times from `timespan(problem)[1]`.
- `electric_energy`: `(L/2) ∑_{m ≥ 2} |ρ̂ₘ|² / kₘ²` at each step.
- `kinetic_energy`: the windowed `∫∫ W(v) (v²/2) f dx dv` at each step.
- `total_energy`: `kinetic_energy .+ electric_energy`.
- `norm`: `w_x w_χ ∑ z²` at each step, which the step conserves.
- `residual`: the max norm of the midpoint residual of each accepted step.
- `state`: the final state `z = (vec Re χ, vec Im χ)`.
- `converged`: `true` if every Newton solve returned `SUCCESS`; a failed step keeps its iterate,
  and the run goes on.

Throws `ArgumentError` if the element types of the problem and the ansatz differ, if the timespan
holds fewer than 1 step, and for a value of the initial distribution that is negative or not
finite, or a start of zero norm.
"""
function integrate(problem::LowVlasovProblem{TP},
        ansatz::RationalChebyshevKvHAnsatz{TA}) where {TP, TA}
    TP === TA || throw(ArgumentError(
        "problem element type $TP does not match ansatz element type $TA"))
    return _integrate_kvh(problem, ansatz)
end

function _integrate_kvh(problem::LowVlasovProblem{T},
        ansatz::RationalChebyshevKvHAnsatz{T}) where {T}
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
    electric_energy[1], kinetic_energy[1], norm[1] = _kvh_record(basis, z, zero(T))
    for n in 1:nsteps
        z, residual[n], ok = kvh_step(basis, z, convert(T, n - 1) * h)
        converged &= ok
        τ = convert(T, n) * h
        times[n + 1] = t0 + τ
        electric_energy[n + 1], kinetic_energy[n + 1], norm[n + 1] = _kvh_record(basis, z, τ)
    end
    total_energy = kinetic_energy .+ electric_energy
    return (; times, electric_energy, kinetic_energy, total_energy, norm, residual,
        state = z, converged)
end
