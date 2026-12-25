"""
    LeafMethod(ansatz::LeafAnsatz, parameters::AbstractVector; nodes) <: SpaceTimeMethod

The method that integrates a [`ScalarLawProblem`](@ref) with a family of densities `u(x; θ)` of
fixed mass, a [`LeafAnsatz`](@ref): the parameters `θ` are the unknowns of time. `parameters` are
the initial parameters `θ⁰`, which [`fit_parameters`](@ref) finds for given data, and `nodes` is the
number of uniform nodes on the period. `nodes` has no default, because no number is right for every
family; a run asks for more where the density is not resolved.

```julia
atoms = GaussianAtoms((0.65, 0.35) .* MultisymplecticIntegrators.mass(problem))
θ⁰ = fit_parameters(atoms, problem, [0.27, 0.04, 0.2, 0.04])
(; solution, traces, stats) = integrate(problem, LeafMethod(atoms, θ⁰; nodes = 128))
```

# The reduced equation

The pull-back of the form of the leaf to the parameters gives the equation `ω(θ) θ̇ = −∇H(θ)`. With
the primitive `U`, `u = ∂ₓU`, the uniform nodes `x_r` from the left end of the period, their weight
`Δ = L / nodes` and the mean `⟨·⟩` over them,

```math
ϑ_i(θ) = -\\tfrac12 Δ \\sum_r u(x_r) \\left(∂_i U(x_r) - ⟨∂_i U⟩\\right), \\qquad
H(θ) = Δ \\sum_r h(u, u_x, x_r), \\qquad
ω_{ij} = \\tfrac12 Δ \\sum_r (∂_i u \\, ∂_j U - ∂_j u \\, ∂_i U).
```

# The step

A step of length `h` from `θ₀` to `θ₁` solves for `θ₁` and a multiplier `Λ`. With
`m = (θ₀ + θ₁)/2 + Λ`, `(Dϑ)_ij = ∂_j ϑ_i` and `f = ½ Dϑ(m)ᵀ (θ₁ − θ₀) − ½ h ∇H(m)`,

```math
ϑ(θ_0) + Dϑ(θ_0)^T Λ = ϑ(m) - f, \\qquad ϑ(θ_1) + Dϑ(θ_1)^T Λ = ϑ(m) + f .
```

It is the symmetric projection of the midpoint rule for the degenerate Lagrangian
`ϑ(θ) · θ̇ − H(θ)`.

  - It has order 2 and is symmetric.
  - It is not symplectic: a step has a defect of `O(h⁵)` in `ω`.
  - A linear drift of the energy is known on one problem, so a long run needs a look at
    [`energy_error`](@ref).
  - It is exact for a translation, where a shift of the density acts linearly on `θ`.

The solver, its options and its round-off bound are those of a [`MethodOfLines`](@ref). After the
solver stops, converged or not, the step makes one more Newton correction with a fresh Jacobian,
which brings the momentum to round-off; `stats` describes the state before it. A solve that meets a
singular Jacobian or a number that is not finite ends the run without the correction.

The trace of a step is `(; θ, energy, momentum, form)`: the parameters at the end of the step,
`H(θ)`, `J(θ) = ½ Δ Σ_r u(x_r)²`, and the smallest singular value of the form in units that make it
free of the scales of `x`, `u` and `θ`. A `form` near zero announces a singular equation.

# The checks

The construction of the integrator throws an `ArgumentError` where the run has no meaning:

  - the element type of the problem is not `Float32` or `Float64`, or the family or the density `h`
    of the Hamiltonian returns a wider one;
  - the density of the family or one of its derivatives, the momentum, or the Hamiltonian or its
    gradient is not finite;
  - a shock forms up to the end of the run, for an `h` that does not depend on `uₓ` and whose third
    derivative in `u` is not zero on all of the data, or the time of the shock cannot be found (see
    [`shock_time`](@ref));
  - a direction in the parameters does not change the density, a gauge direction;
  - [`density`](@ref) and [`variation`](@ref) contradict each other;
  - the nodes do not resolve the density;
  - the mass changes with a parameter, so the family is in no leaf;
  - the form is singular;
  - the mass of the family is not that of the data.

After each step the run checks that the density, the energy and the momentum are finite, that the
nodes resolve the density, that the family stays in the leaf, that the form is regular, and that no
singular form lies between the last state and the new one. A step that fails a check does not enter
the solution, and it ends the run as [`integrate`](@ref) describes. The bound of each check is
`√eps(T)`, and that of the gauge direction `eps(T)^(3/4)`.

# The arguments

The constructor copies `parameters` as floats. It throws an `ArgumentError` for no parameter, for
an odd number of them, for one that is a `Bool`, not real or not finite, and for `nodes` that is
not an integer from 2 to `typemax(Int)`. A family does not state its number of parameters: entries
beyond those that it reads are gauge directions, which the integrator refuses, and with fewer the
family's own `BoundsError` passes through.
"""
struct LeafMethod{A <: LeafAnsatz, N, T <: AbstractFloat} <: ParameterStepMethod
    ansatz::A
    parameters::SVector{N, T}
    nodes::Int

    function LeafMethod(ansatz::LeafAnsatz, parameters::AbstractVector; nodes)
        N = length(parameters)
        N == 0 && throw(ArgumentError("LeafMethod: the family has no parameter"))
        T = all(p -> p isa Real && !(p isa Bool), parameters) ?
            float(mapreduce(typeof, promote_type, parameters)) : Bool
        T <: AbstractFloat || throw(ArgumentError(
            "LeafMethod: the parameters must be real numbers other than Bool and Dual, got " *
            "$(typeof(parameters))"))
        θ = SVector{N, T}(Tuple(parameters))
        all(isfinite, θ) ||
            throw(ArgumentError("LeafMethod: the parameters must be finite, got $parameters"))
        isodd(N) && throw(ArgumentError(
            "LeafMethod: the family has $N parameters, and the form of an odd number of " *
            "directions is singular: one direction has no conjugate partner, or one does not " *
            "change the density (a gauge direction). Remove or add one parameter."))
        (nodes isa Integer && 2 <= nodes <= typemax(Int)) ||
            throw(ArgumentError("LeafMethod: nodes must be an integer of at least 2 and at most " *
                                "$(typemax(Int)), got $nodes"))
        return new{typeof(ansatz), N, T}(ansatz, θ, Int(nodes))
    end
end

ansatz(method::LeafMethod) = method.ansatz

function Base.show(io::IO, method::LeafMethod{A, N}) where {A, N}
    print(io, "LeafMethod with $N parameters on $(method.nodes) nodes")
end

"""
    LeafSystem(problem::ScalarLawProblem, method::LeafMethod)

The reduced system of a [`LeafMethod`](@ref): the density `h` of the Hamiltonian with its
parameters, the family, the left end `a` and the length `L` of the period, and the number `n` of
uniform nodes on it.
"""
struct LeafSystem{H, P, A, T}
    h::H
    params::P
    ansatz::A
    a::T
    L::T
    n::Int
end

function LeafSystem(problem::ScalarLawProblem, method::LeafMethod)
    a, b = xspan(problem)
    return LeafSystem(
        hamiltonian(problem), parameters(problem), method.ansatz, a, b - a, method.nodes)
end

# the slope ∂ₓu of the density of a family
leaf_slope(ansatz, θ, x) = ForwardDiff.derivative(y -> density(ansatz, θ, y), x)

# Δ Σ_r g(x_r) over the nodes
@inline function leaf_sum(g::G, P::LeafSystem) where {G}
    Δ = P.L / P.n
    s = g(P.a)
    for r in 1:(P.n - 1)
        s += g(P.a + r * Δ)
    end
    return s * Δ
end

# ϑ(θ) · V, linear in V
function leaf_oneform(P::LeafSystem, θ, V)
    s = leaf_sum(P) do x
        u, dU = density(P.ansatz, θ, x), variation(P.ansatz, θ, V, x)
        SVector(u * dU, u, dU)
    end
    return -(s[1] - s[2] * s[3] / P.L) / 2
end

# H(θ) and J(θ)
function leaf_energy(P::LeafSystem, θ)
    return leaf_sum(P) do x
        P.h(density(P.ansatz, θ, x), leaf_slope(P.ansatz, θ, x), x, P.params)
    end
end
leaf_momentum(P::LeafSystem, θ) = leaf_sum(x -> density(P.ansatz, θ, x)^2 / 2, P)

# ϑ(θ), Dϑ(θ)ᵀ V and ∇H(θ)
leaf_theta(P, θ::SVector) = ForwardDiff.gradient(V -> leaf_oneform(P, θ, V), zero(θ))
leaf_pull(P, θ::SVector, V) = ForwardDiff.gradient(t -> leaf_oneform(P, t, V), θ)
leaf_force(P, θ::SVector) = ForwardDiff.gradient(t -> leaf_energy(P, t), θ)

"""
    leaf_residual(P::LeafSystem, Λ, θ₁, θ₀, h)

The two equations of the step of a [`LeafMethod`](@ref) of length `h` from `θ₀` to `θ₁` with the
multiplier `Λ`, as one static vector.
"""
function leaf_residual(P::LeafSystem, Λ::SVector, θ₁::SVector, θ₀::SVector, h)
    m = (θ₀ + θ₁) / 2 + Λ
    f = leaf_pull(P, m, θ₁ - θ₀) / 2 - h / 2 * leaf_force(P, m)
    c = leaf_theta(P, m)
    return vcat(leaf_theta(P, θ₀) + leaf_pull(P, θ₀, Λ) - c + f,
        leaf_theta(P, θ₁) + leaf_pull(P, θ₁, Λ) - c - f)
end

# The data on `n` uniform points of the period, with the points.
function leaf_data(problem::ScalarLawProblem{T}, n) where {T}
    a, b = xspan(problem)
    x = [a + r * ((b - a) / n) for r in 0:(n - 1)]
    return x, _scalar_law_data(T, problem.ics_function(x, parameters(problem)), n)
end

# the number of points of the integrals and of the fit of the data, whatever the output grid
leaf_points(problem) = max(1024, length(problem.ics))

# ∫ g(u₀) dx over the period
function data_integral(g, problem::ScalarLawProblem)
    a, b = xspan(problem)
    _, u = leaf_data(problem, leaf_points(problem))
    return sum(g, u) * ((b - a) / length(u))
end

"""
    mass(problem::ScalarLawProblem{T}) -> T

The mass `∫ u₀ dx` of the initial data of `problem`, by the uniform rule on the points of the output
grid, or on 1024 points where the grid has fewer. The masses of a [`LeafAnsatz`](@ref) add up to it.
"""
mass(problem::ScalarLawProblem) = data_integral(identity, problem)

"""
    fit_parameters(ansatz::LeafAnsatz, problem::ScalarLawProblem{T}, start) -> Vector{T}

The parameters of the family whose density is closest to the initial data of `problem` in `L²`,
from the parameters `start`, on the points of [`mass`](@ref).

The fit is GeometricSolvers' `GaussNewton` with a truncated SVD and the `LevenbergMarquardt`
globalisation. It returns the solver's last iterate whatever the status of the solve, so the
distance of the fit is the caller's check. It throws an `ArgumentError` for an empty `start`.
"""
function fit_parameters(ansatz::LeafAnsatz, problem::ScalarLawProblem{T},
        start::AbstractVector) where {T}
    isempty(start) && throw(ArgumentError("fit_parameters: the family has no parameter"))
    x, target = leaf_data(problem, leaf_points(problem))
    a, b = xspan(problem)
    root = sqrt((b - a) / length(x))
    static = Val(length(start))
    function residual!(r, θ, _)
        t = SVector(ntuple(i -> θ[i], static))
        for i in eachindex(x)
            r[i] = root * (density(ansatz, t, x[i]) - target[i])
        end
        return r
    end
    options = GeometricSolvers.Options(T; f_abstol = zero(T), f_reltol = zero(T),
        x_reltol = 4 * eps(T), max_iterations = 200)
    method = GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.LevenbergMarquardt(T))
    θ, _ = GeometricSolvers.solve(
        GeometricSolvers.LeastSquaresProblem(residual!, length(x)),
        Vector{T}(start), method; options)
    return convert(Vector{T}, θ)
end

"""
    LeafMethodCache{ST}

The cache of a [`LeafMethod`](@ref): the initial parameters `θ0`, their velocity `θ̇0` and the form
`ω0` there; the parameters `θ` of the last step, the parameters `previous` before them and the form
`ω` at `θ`; the solver's vector `x`, which holds `[Λ; θ₁]`; the entries `energy`, `momentum` and
`form` of the trace of the last step; the records of the steps' solves; and `roundoff_x` and
`roundoff_b` for [`roundoff_bound`](@ref).

The cache of the element type of the problem runs the checks before the first step, by
[`check_leaf_start`](@ref). A cache of another element type, which the solver or the round-off bound
asks for, holds the vectors of its type alone and checks nothing.
"""
mutable struct LeafMethodCache{ST, N, NN} <: ParameterStepCache{ST}
    θ0::SVector{N, ST}
    θ̇0::SVector{N, ST}
    ω0::SMatrix{N, N, ST, NN}
    θ::SVector{N, ST}
    previous::SVector{N, ST}
    ω::SMatrix{N, N, ST, NN}
    x::Vector{ST}
    energy::ST
    momentum::ST
    form::ST
    iterations::Vector{Int}
    residuals::Vector{ST}
    initial_residuals::Vector{ST}
    bounds::Vector{ST}
    converged::Vector{Bool}
    steps::Int
    roundoff_x::Vector{ST}
    roundoff_b::Vector{ST}
end

function LeafMethodCache{ST}(θ::SVector{N}, θ̇, ω) where {ST, N}
    θ0, θ̇0, ω0 = SVector{N, ST}(θ), SVector{N, ST}(θ̇), SMatrix{N, N, ST, N * N}(ω)
    z = zero(ST)
    return LeafMethodCache{ST, N, N * N}(θ0, θ̇0, ω0, θ0, θ0, ω0, zeros(ST, 2N),
        z, z, z, Int[], ST[], ST[], ST[], Bool[], 0, ST[], ST[])
end

function Cache{ST}(problem::ScalarLawProblem{T}, method::LeafMethod{A, N};
        kwargs...) where {ST, T, A, N}
    θ = SVector{N, T}(method.parameters)
    ST === T || return LeafMethodCache{ST}(θ, zero(θ), zeros(SMatrix{N, N, T}))
    P = LeafSystem(problem, method)
    ω = check_leaf_start(P, problem, θ)
    return LeafMethodCache{ST}(θ, -(ω \ leaf_force(P, θ)), ω)
end

function CacheType(ST, problem::ScalarLawProblem, ::LeafMethod{A, N}) where {A, N}
    return LeafMethodCache{ST, N, N * N}
end

function Base.show(io::IO, ::LeafMethodCache{ST, N}) where {ST, N}
    print(io, "LeafMethodCache{$ST} with $N parameters")
end

"""
    reset!(cache::LeafMethodCache)

Return the cache to the start of a run: the initial parameters and the form there as the last
step's, no step taken, no record of a solve, and zero for the energy, the momentum and the entry
`form` of the trace.
"""
function reset!(c::LeafMethodCache)
    c.steps = 0
    c.θ = c.previous = c.θ0
    c.ω = c.ω0
    c.energy = c.momentum = c.form = zero(c.energy)
    foreach(empty!, (c.iterations, c.residuals, c.initial_residuals, c.bounds, c.converged))
    return nothing
end

"""
    top_trace(cache::LeafMethodCache)

The trace `(; θ, energy, momentum, form)` of the last step of a [`LeafMethod`](@ref), at the end of
the step.
"""
function top_trace(c::LeafMethodCache)
    return (; θ = c.θ, energy = c.energy, momentum = c.momentum, form = c.form)
end

const LeafIntegrator{A, N} = GeometricIntegrator{<:LeafMethod{A, N}, <:ScalarLawProblem}

"""
    residual!(b, x, sol, params, int)

The two equations of the step of a [`LeafMethod`](@ref), for `x = [Λ; θ₁]`, from the parameters of
the last step in the cache.
"""
function residual!(b::AbstractVector{ST}, x::AbstractVector{ST}, sol, params,
        int::LeafIntegrator{A, N}) where {ST, A, N}
    p = problem(int)
    Λ = SVector{N, ST}(ntuple(i -> x[i], Val(N)))
    θ₁ = SVector{N, ST}(ntuple(i -> x[N + i], Val(N)))
    b .= leaf_residual(LeafSystem(p, method(int)), Λ, θ₁, cache(int).θ, timestep(p))
    return nothing
end

"""
    initial_guess!(sol, history, params, int)

The guess of a step of a [`LeafMethod`](@ref): `Λ = 0`, and `θ₁ = 2θₙ − θₙ₋₁`, or `θ⁰ + h θ̇⁰` in the
first step of a run.
"""
function initial_guess!(sol, history, params, int::LeafIntegrator{A, N}) where {A, N}
    c = cache(int)
    guess = c.steps == 0 ? c.θ0 + timestep(problem(int)) * c.θ̇0 : 2 * c.θ - c.previous
    c.x[1:N] .= 0
    c.x[(N + 1):2N] .= guess
    return nothing
end

"""
    step_jacobian(x, sol, params, int)

The Jacobian of the step of a [`LeafMethod`](@ref). The number of its unknowns is in the type of the
method, so the number of partial derivatives of the dual numbers is a constant and the call is
inferred. The dual numbers carry the tag of `residual!`, which is that of the solver's Jacobian.
"""
function step_jacobian(x, sol, params, int::LeafIntegrator{A, N}) where {A, N}
    b = similar(x)
    chunk = Chunk{cld(2N, cld(2N, 12))}()        # ForwardDiff's own choice for 2N unknowns
    return jacobian((b, y) -> residual!(b, y, sol, params, int), b, x,
        JacobianConfig(residual!, b, x, chunk), Val(false))
end

"""
    correct_step!(x, sol, params, int)

One Newton correction of the unknowns `x` of a step of a [`LeafMethod`](@ref), with the Jacobian at
`x`. Where the Jacobian is not finite, `x` stays as it is; a singular one gives numbers that are
not finite. [`update!`](@ref) then checks the state.
"""
function correct_step!(x, sol, params, int::LeafIntegrator)
    J = step_jacobian(x, sol, params, int)
    all(isfinite, J) || return nothing
    b = similar(x)
    residual!(b, x, sol, params, int)
    x .-= lu(J; check = false) \ b
    return nothing
end

"""
    update!(sol, params, x, int)

Check the state at the end of a step of a [`LeafMethod`](@ref), and write it into the solution and
the cache. A state that fails a check throws a [`RunStop`](@ref) and changes neither.
"""
function update!(sol, params, x::AbstractVector, int::LeafIntegrator{A, N}) where {A, N}
    c, p, m = cache(int), problem(int), method(int)
    P = LeafSystem(p, m)
    θ = SVector{N, datatype(p)}(ntuple(i -> x[N + i], Val(N)))
    s = leaf_state(P, θ)
    n = c.steps + 1
    why = leaf_reason(s, m.nodes, c.ω)
    why === nothing || throw(RunStop("The run stops at timestep n=$n: at θ = $θ, $why"))
    energy, momentum = leaf_energy(P, θ), leaf_momentum(P, θ)
    isfinite(energy) && isfinite(momentum) || throw(RunStop(
        "The run stops at timestep n=$n: at θ = $θ, the energy or the momentum is not finite."))
    c.previous, c.θ, c.ω, c.steps = c.θ, θ, s.ω, n
    c.energy, c.momentum, c.form = energy, momentum, s.form
    sol.u .= density.(Ref(m.ansatz), Ref(θ), xgrid(p))
    return nothing
end
