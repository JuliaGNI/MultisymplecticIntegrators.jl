"""
    HaltonSampler(; npairs::Integer, sigma::Real = 1)

A reflection-paired Halton sampler of the particles of a [`LowVlasovProblem`](@ref), for
[`sample_particles`](@ref).

With `x_a` the left end of `xspan`, `L` its length, `v_c` the midpoint of `vspan` and `Φ⁻¹` the
inverse normal CDF, node `i = 1:npairs` takes `x = x_a + L r₂(i)` and `v = v_c + σ Φ⁻¹(r₃(i))`,
with `r_b(i)` the radical inverse of `i` in base `b`, and places the two nodes `(x, v)` and
`(x, 2v_c - v)`, in that order. The proposal is the normal density `g` of mean `v_c` and standard
deviation `σ = sigma`, and each node's weight is `f₀(x, v) / g(v)` at its own node, times the
node's measure `L / (2 npairs)`; the weights are then scaled so that they sum to `L`.

`npairs` is an integer `≥ 1`, not a `Bool`, and `2 npairs ≤ typemax(Int)`; `sigma` is a real
number, not a `Bool`, finite and positive in `Float64`. Each is refused with an `ArgumentError`
otherwise, and `sample_particles` refuses a `sigma` that is not a finite normal number in the
element type of the problem. `Φ⁻¹(p) = -√2 erfcinv(2p)`, with `erfcinv` of SpecialFunctions.
"""
struct HaltonSampler
    npairs::Int
    sigma::Float64
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function HaltonSampler(npairs::Integer, sigma::Real)
        n = _positive_count(npairs, :npairs)
        n ≤ typemax(Int) ÷ 2 ||
            throw(ArgumentError("2 npairs must be ≤ typemax(Int), got npairs = $npairs"))
        return new(n, _proposal_sigma(sigma))
    end
end

"""
    QuietStartSampler(; nx::Integer, nv::Integer, sigma::Real = 1)

A stratified quiet-start sampler of the particles of a [`LowVlasovProblem`](@ref), for
[`sample_particles`](@ref).

With `x_a` the left end of `xspan`, `L` its length, `v_c` the midpoint of `vspan` and `Φ⁻¹` the
inverse normal CDF, the strata `i = 1:nx` and `j = 1:nv/2` take `x = x_a + L (i - ½) / nx` and
`u = σ Φ⁻¹(½ + ½ (j - ½) / (nv/2))`, and place the two nodes `(x, v_c + u)` and `(x, v_c - u)`, in
that order. The proposal is the normal density `g` of mean `v_c` and standard deviation
`σ = sigma`, and each node's weight is `f₀(x, v) / g(v)` at its own node, times the node's measure
`L / (nx nv)`; the weights are then scaled so that they sum to `L`.

`nx` and `nv` are integers `≥ 1`, not `Bool`s, `nv` is even and `nx nv ≤ typemax(Int)`; `sigma`
is a real number, not a `Bool`, finite and positive in `Float64`. Each is refused with an
`ArgumentError` otherwise, and `sample_particles` refuses a `sigma` that is not a finite normal
number in the element type of the problem. `Φ⁻¹(p) = -√2 erfcinv(2p)`, with `erfcinv` of
SpecialFunctions.
"""
struct QuietStartSampler
    nx::Int
    nv::Int
    sigma::Float64
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function QuietStartSampler(nx::Integer, nv::Integer, sigma::Real)
        nx_i = _positive_count(nx, :nx)
        nv_i = _positive_count(nv, :nv)
        iseven(nv_i) || throw(ArgumentError("nv must be even, got $nv"))
        nx_i ≤ typemax(Int) ÷ nv_i ||
            throw(ArgumentError("nx nv must be ≤ typemax(Int), got nx = $nx, nv = $nv"))
        return new(nx_i, nv_i, _proposal_sigma(sigma))
    end
end

# A count keyword as an `Int`: an integer `≥ 1` that is not a `Bool` and fits in an `Int`.
function _positive_count(n::Integer, name::Symbol)
    n isa Bool && throw(ArgumentError("$name must be an integer, not a Bool, got $n"))
    n ≥ 1 || throw(ArgumentError("$name must be ≥ 1, got $n"))
    n ≤ typemax(Int) || throw(ArgumentError("$name must be ≤ typemax(Int), got $n"))
    return Int(n)
end

# The standard deviation of a sampler's normal proposal: a real number that is not a `Bool`,
# finite and positive in `Float64`.
function _proposal_sigma(sigma::Real)
    sigma isa Bool &&
        throw(ArgumentError("sigma must be a real number, not a Bool, got $sigma"))
    s = Float64(sigma)
    (isfinite(s) && s > 0) ||
        throw(ArgumentError("sigma must be finite and positive in Float64, got $sigma"))
    return s
end

HaltonSampler(; npairs::Integer, sigma::Real = 1) = HaltonSampler(npairs, sigma)

function QuietStartSampler(; nx::Integer, nv::Integer, sigma::Real = 1)
    return QuietStartSampler(nx, nv, sigma)
end

"""
    GeneratingFunctionVlasovAnsatz(; sampler, nmodes::Integer = 6)

A 1D1V (`t + x + v`) particle ansatz of a [`LowVlasovProblem`](@ref) with a Fourier potential and
a frozen particle quadrature, for the couplings [`ComposedFlowMapVlasov`](@ref),
[`PoincareGeneratingVlasov`](@ref) and [`Type2GeneratingVlasov`](@ref).

On `xspan = (x_a, x_b)`, `L = x_b - x_a`, the potential is
`φ(x) = Σ_{m=1}^{K} a_m cos(k_m (x - x_a)) + b_m sin(k_m (x - x_a))` with `K = nmodes` and
`k_m = 2πm / L`. The particles are the nodes and weights that
[`sample_particles`](@ref)`(sampler, problem)` returns: `sampler` is a [`HaltonSampler`](@ref), a
[`QuietStartSampler`](@ref), or any object with a `sample_particles` method that returns
`(; positions, velocities, weights)`, three vectors of real numbers of one length; `integrate`
copies them into `Vector{T}`s, so that the sampler's own arrays are not changed. `sampler` has no
default, and `nmodes` is an integer `≥ 1`, not a `Bool`.

The ansatz holds no element type and no spans: `integrate` takes them from the problem. It is not
a method: integrate with `SpaceTimeGalerkin(ansatz, coupling)`.
"""
struct GeneratingFunctionVlasovAnsatz{S} <: SpaceTimeAnsatz
    sampler::S
    nmodes::Int
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function GeneratingFunctionVlasovAnsatz(sampler, nmodes::Integer)
        return new{typeof(sampler)}(sampler, _positive_count(nmodes, :nmodes))
    end
end

function GeneratingFunctionVlasovAnsatz(; sampler, nmodes::Integer = 6)
    return GeneratingFunctionVlasovAnsatz(sampler, nmodes)
end

# The inverse normal CDF `Φ⁻¹(p) = -√2 erfcinv(2p)` in Float64, with `erfcinv` of
# SpecialFunctions. The samplers call it only strictly inside `(0, 1)`.
_norminv(p::Float64) = -sqrt(2.0) * erfcinv(2p)

# The value of `f₀` at a node, as `T`: a real number that is not a `Bool`, finite and
# non-negative.
function _node_density(problem::LowVlasovProblem{T}, x::T, v::T) where {T}
    f = problem.initial_distribution(x, v, parameters(problem))
    (f isa Real && !(f isa Bool)) || throw(ArgumentError(
        "initial_distribution must return a real number, got $(repr(f)) at ($x, $v)"))
    fT = convert(T, f)
    (isfinite(fT) && fT ≥ zero(T)) || throw(ArgumentError(
        "initial_distribution must be finite and non-negative, got $fT at ($x, $v)"))
    return fT
end

# The weight `f₀(x, v) / g(v)` of a node before its measure, `g` the normal density of mean `v_c`
# and standard deviation `σ`.
function _proposal_ratio(problem::LowVlasovProblem{T}, x::T, v::T, v_c::T, σ::T) where {T}
    z = (v - v_c) / σ
    g = exp(-z^2 / 2) / (sqrt(T(2) * T(π)) * σ)
    return _node_density(problem, x, v) / g
end

# The standard deviation of a sampler's proposal in the element type `T`: a finite normal number,
# so that the proposal density `1 / (√(2π) σ)` is finite.
function _sampler_sigma(sampler, ::Type{T}) where {T}
    σ = convert(T, sampler.sigma)
    (isfinite(σ) && σ ≥ floatmin(T)) || throw(ArgumentError(
        "sigma = $(sampler.sigma) of $(nameof(typeof(sampler))) is not a finite normal " *
        "number in $T"))
    return σ
end

# A node of a sampler must lie in `vspan`, on which `f₀` is defined; nodes are never clipped.
function _check_node_velocity(sampler, problem::LowVlasovProblem, v)
    v_a, v_b = vspan(problem)
    v_a ≤ v ≤ v_b || throw(ArgumentError(
        "$(nameof(typeof(sampler))) places a node at v = $v outside vspan = $(vspan(problem)); " *
        "lower sigma or widen vspan"))
    return nothing
end

# Scale the weights so that they sum to `L`; a sum that is zero or not finite is refused.
function _normalise_weights!(w::Vector{T}, L::T) where {T}
    sum_w = sum(w)
    isfinite(sum_w) || throw(ArgumentError(
        "the unnormalised particle weights sum to $sum_w; scale initial_distribution down"))
    sum_w > zero(T) || throw(ArgumentError(
        "initial_distribution integrates to zero on xspan × vspan"))
    w .*= L / sum_w
    return w
end

"""
    sample_particles(sampler, problem::LowVlasovProblem) -> (; positions, velocities, weights)

The particle nodes and weights of `sampler` for `problem`, each a `Vector{T}` for the element type
`T` of the problem, the weights non-negative and summing to the length `L` of `xspan`. The
inverse normal CDF is evaluated in `Float64`, strictly inside `(0, 1)`, and rounded to `T`.

Throws an `ArgumentError` when `sigma` is not a finite normal number in `T`; when a node lies
outside `vspan`; when `initial_distribution` returns a
`Bool`, a value that is not a real number, or a value that is not finite or negative at a node;
when the weights sum to zero; and when their sum before the scaling is not finite.
"""
function sample_particles(sampler::HaltonSampler, problem::LowVlasovProblem{T}) where {T}
    x_a, x_b = xspan(problem)
    v_a, v_b = vspan(problem)
    L = x_b - x_a
    v_c = (v_a + v_b) / 2
    σ = _sampler_sigma(sampler, T)
    n = sampler.npairs
    X = Vector{T}(undef, 2n)
    V = Vector{T}(undef, 2n)
    w = Vector{T}(undef, 2n)
    measure = L / convert(T, 2n)
    for i in 1:n
        x = x_a + L * _radical_inverse(i, 2, T)
        v1 = v_c + σ * convert(T, _norminv(_radical_inverse(i, 3, Float64)))
        v2 = 2 * v_c - v1
        _check_node_velocity(sampler, problem, v1)
        _check_node_velocity(sampler, problem, v2)
        X[2i - 1] = x
        V[2i - 1] = v1
        w[2i - 1] = _proposal_ratio(problem, x, v1, v_c, σ) * measure
        X[2i] = x
        V[2i] = v2
        w[2i] = _proposal_ratio(problem, x, v2, v_c, σ) * measure
    end
    _normalise_weights!(w, L)
    return (; positions = X, velocities = V, weights = w)
end

function sample_particles(sampler::QuietStartSampler, problem::LowVlasovProblem{T}) where {T}
    x_a, x_b = xspan(problem)
    v_a, v_b = vspan(problem)
    L = x_b - x_a
    v_c = (v_a + v_b) / 2
    σ = _sampler_sigma(sampler, T)
    nx = sampler.nx
    nh = sampler.nv ÷ 2
    N = nx * sampler.nv
    X = Vector{T}(undef, N)
    V = Vector{T}(undef, N)
    w = Vector{T}(undef, N)
    measure = L / convert(T, N)
    idx = 0
    for i in 1:nx
        x = x_a + L * (convert(T, i) - one(T) / 2) / convert(T, nx)
        for j in 1:nh
            u = σ * convert(T, _norminv(0.5 + 0.5 * (j - 0.5) / nh))
            for v in (v_c + u, v_c - u)
                _check_node_velocity(sampler, problem, v)
                idx += 1
                X[idx] = x
                V[idx] = v
                w[idx] = _proposal_ratio(problem, x, v, v_c, σ) * measure
            end
        end
    end
    _normalise_weights!(w, L)
    return (; positions = X, velocities = V, weights = w)
end
