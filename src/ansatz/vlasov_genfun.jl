"""
    HaltonSampler(; npairs::Integer, sigma::Real = 1)

A reflection-paired Halton sampler of the particles of a [`LowVlasovProblem`](@ref), a
[`LowVlasov2DProblem`](@ref) or a [`LowVlasov3DProblem`](@ref), for [`sample_particles`](@ref).

With `x_a` the left end of `xspan`, `L` its length, `v_c` the midpoint of `vspan` and `Φ⁻¹` the
inverse normal CDF, node `i = 1:npairs` takes `x = x_a + L r₂(i)` and `v = v_c + σ Φ⁻¹(r₃(i))`,
with `r_b(i)` the radical inverse of `i` in base `b`, and places the two nodes `(x, v)` and
`(x, 2v_c - v)`, in that order. The proposal is the normal density `g` of mean `v_c` and standard
deviation `σ = sigma`, and each node's weight is `f₀(x, v) / g(v)` at its own node, times the
node's measure `L / (2 npairs)`; the weights are then scaled so that they sum to `L`.

In `d = 2` and `3` dimensions, on the box `x_a + [0, L_1) × … × [0, L_d)` of volume `V`, node `i`
takes `x_j = x_{a,j} + L_j r_{p_j}(i)` with the primes `p = 2, 3[, 5]` and
`v_j = v_{c,j} + σ Φ⁻¹(r_{q_j}(i))` with the next `d` primes, `q = 5, 7` in 2D and `7, 11, 13` in
3D, and places the `2^d` nodes `(x, v)` reflected about `v_c` through the sign patterns of the
binary count `b = 0, …, 2^d - 1`, in that order: bit `j - 1` of `b` flips `v_j`. The proposal is
the product of the normal densities of the components, the measure of a node is `V / N` for the
`N = 2^d npairs` nodes, and the weights are scaled so that they sum to `V`.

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
        nx_i, nv_i = _quiet_start_counts(nx, nv, 1)
        return new(nx_i, nv_i, _proposal_sigma(sigma))
    end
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
    GeneratingFunctionVlasovAnsatz(; sampler, nmodes = nothing, modes = nothing)

A particle ansatz with a Fourier potential and a frozen particle quadrature, for the couplings
[`ComposedFlowMapVlasov`](@ref), [`PoincareGeneratingVlasov`](@ref) and
[`Type2GeneratingVlasov`](@ref) on a 1D1V (`t + x + v`) [`LowVlasovProblem`](@ref), and for the
first two on a [`LowVlasov2DProblem`](@ref) with `B0 == 0` and a [`LowVlasov3DProblem`](@ref).

On the spatial box `x_a + [0, L_1) × … × [0, L_d)` of the problem, a mode is an integer `d`-tuple
`m` with wavevector `k_m = 2π (m_1/L_1, …, m_d/L_d)`, and the potential is
`φ(x) = Σ_m a_m cos(k_m · (x - x_a)) + b_m sin(k_m · (x - x_a))`. `modes` is a non-empty vector of
`d`-tuples of integers, not `Bool`s, of magnitude at most `typemax(Int)`, each non-zero, with no
mode twice and no pair `m`, `-m`; its order is the order of the coefficients. `nmodes`, an integer
`≥ 1` that is not a `Bool`, gives the modes `(1,), …, (nmodes,)` of a 1D problem and is refused in
`d > 1`. With neither, a 1D problem takes `nmodes = 6`, and a problem in `d > 1` the modes with
`|m|² ≤ 4` whose last non-zero entry is positive, in lexicographic order: in 2D
`(-1, 1), (0, 1), (0, 2), (1, 0), (1, 1), (2, 0)`, and 16 modes in 3D. The ansatz refuses both
keywords together, and `integrate` refuses modes whose length is not the dimension of the problem;
each with an `ArgumentError`.

The particles are the nodes and weights that [`sample_particles`](@ref)`(sampler, problem)`
returns: `sampler` is a [`HaltonSampler`](@ref), a [`QuietStartSampler`](@ref) (1D only), or any
object with a `sample_particles` method that returns `(; positions, velocities, weights)`: three
vectors of real numbers of one length in 1D, and in `d > 1` two `d × N` matrices and a vector of
length `N`. `integrate` copies them into arrays of the element type of the problem, so that the
sampler's own arrays are not changed. `sampler` has no default.

The ansatz holds no element type and no spans: `integrate` takes them from the problem. It is not
a method: integrate with `SpaceTimeGalerkin(ansatz, coupling)`.
"""
struct GeneratingFunctionVlasovAnsatz{S, NM <: Union{Nothing, Int}, MD} <: SpaceTimeAnsatz
    sampler::S
    nmodes::NM
    modes::MD
    # The one constructor, so that a positional call passes the checks of the keyword one.
    function GeneratingFunctionVlasovAnsatz(sampler, nmodes, modes)
        (nmodes === nothing || modes === nothing) || throw(ArgumentError(
            "give nmodes or modes, not both, got nmodes = $nmodes and modes = $(repr(modes))"))
        n = nmodes === nothing ? nothing : _positive_count(nmodes, :nmodes)
        ms = modes === nothing ? nothing : _checked_modes(modes)
        return new{typeof(sampler), typeof(n), typeof(ms)}(sampler, n, ms)
    end
end

function GeneratingFunctionVlasovAnsatz(sampler, nmodes)
    return GeneratingFunctionVlasovAnsatz(sampler, nmodes, nothing)
end

function GeneratingFunctionVlasovAnsatz(;
        sampler, nmodes::Union{Nothing, Integer} = nothing, modes = nothing)
    return GeneratingFunctionVlasovAnsatz(sampler, nmodes, modes)
end

# The length of a mode: a non-empty tuple of integers that are not `Bool`s, each of magnitude at
# most `typemax(Int)`, so that the mode and its negative are `Int` tuples.
function _mode_length(m)
    (m isa Tuple && !isempty(m) && all(e -> e isa Integer && !(e isa Bool), m)) ||
        throw(ArgumentError("modes must hold tuples of integers, not Bools, got $(repr(m))"))
    all(e -> -typemax(Int) ≤ e ≤ typemax(Int), m) || throw(ArgumentError(
        "modes must hold integers of magnitude at most typemax(Int), got $(repr(m))"))
    return length(m)
end

# The modes of the keyword `modes` as a `Vector{NTuple{d, Int}}`: a non-empty vector of integer
# tuples of one length, each non-zero, with no mode twice and no pair `m`, `-m`.
function _checked_modes(modes)
    (modes isa AbstractVector && !isempty(modes)) || throw(ArgumentError(
        "modes must be a non-empty vector of integer tuples, got $(repr(modes))"))
    d = _mode_length(first(modes))
    ms = Vector{NTuple{d, Int}}(undef, length(modes))
    for (i, m) in enumerate(modes)
        _mode_length(m) == d || throw(ArgumentError(
            "modes must hold tuples of one length, got $(repr(first(modes))) and $(repr(m))"))
        ms[i] = ntuple(j -> Int(m[j]), d)
    end
    for (i, m) in enumerate(ms)
        all(iszero, m) && throw(ArgumentError("modes must not hold the zero mode, got $m"))
        for n in view(ms, 1:(i - 1))
            n == m && throw(ArgumentError("modes holds the mode $m twice"))
            n == .-m && throw(ArgumentError(
                "modes holds the pair $m and $n, which give one field; keep one of them"))
        end
    end
    return ms
end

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
    sample_particles(sampler::HaltonSampler, problem::LowVlasov2DProblem)
    sample_particles(sampler::HaltonSampler, problem::LowVlasov3DProblem)

The particle nodes and weights of `sampler` for `problem`, each a `Vector{T}` for the element type
`T` of the problem, the weights non-negative and summing to the length `L` of `xspan`. In
`d = 2` and `3` dimensions, `positions` and `velocities` are `d × N` matrices of `T`, and the
weights sum to the volume of the spatial box. The inverse normal CDF is evaluated in `Float64`,
strictly inside `(0, 1)`, and rounded to `T`.

Throws an `ArgumentError` when `sigma` is not a finite normal number in `T`; when a node lies
outside `vspan`; when `initial_distribution` returns a
`Bool`, a value that is not a real number, or a value that is not finite or negative at a node;
when the weights sum to zero; and when their sum before the scaling is not finite. In `d > 1` it
also throws one when `2^d npairs > typemax(Int)`, and for a `QuietStartSampler`, which stratifies
1D1V problems only.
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

# The Low Vlasov problems in d = 2 and 3 dimensions, and their dimension.
const _LowVlasovMultiD{T} = Union{LowVlasov2DProblem{T}, LowVlasov3DProblem{T}}
_vlasov_dims(::LowVlasov2DProblem) = Val(2)
_vlasov_dims(::LowVlasov3DProblem) = Val(3)

# The value of `f₀` at a node `(x, v)` of a problem in d > 1, as `T`: a real number that is not a
# `Bool`, finite and non-negative.
function _node_density(problem::_LowVlasovMultiD{T}, x::NTuple{D, T},
        v::NTuple{D, T}) where {T, D}
    f = problem.initial_distribution(x..., v..., parameters(problem))
    (f isa Real && !(f isa Bool)) || throw(ArgumentError(
        "initial_distribution must return a real number, got $(repr(f)) at ($x, $v)"))
    fT = convert(T, f)
    (isfinite(fT) && fT ≥ zero(T)) || throw(ArgumentError(
        "initial_distribution must be finite and non-negative, got $fT at ($x, $v)"))
    return fT
end

# The weight of a node in d > 1 before its measure: `f₀(x, v) exp(|z|²/2)` for
# `z = (v - v_c) / σ`. That is `f₀ / g` for the product `g` of the normal densities of mean
# `v_{c,j}` and standard deviation `σ`, times the constant `(√(2π) σ)^d`, which the normalisation
# to the volume cancels and which underflows for a small normal `σ`.
function _proposal_ratio(problem::_LowVlasovMultiD{T}, x::NTuple{D, T}, v::NTuple{D, T},
        v_c::NTuple{D, T}, σ::T) where {T, D}
    z2 = sum(ntuple(j -> ((v[j] - v_c[j]) / σ)^2, Val(D)))
    return _node_density(problem, x, v) * exp(z2 / 2)
end

# A node of a sampler must lie in each interval of `vspan`, on which `f₀` is defined.
function _check_node_velocity(sampler, problem::_LowVlasovMultiD, v::NTuple)
    for (j, (v_a, v_b)) in enumerate(vspan(problem))
        v_a ≤ v[j] ≤ v_b || throw(ArgumentError(
            "$(nameof(typeof(sampler))) places a node at v_$j = $(v[j]) outside " *
            "vspan[$j] = $((v_a, v_b)); lower sigma or widen vspan"))
    end
    return nothing
end

# The Halton bases of the positions, then of the velocities.
const _HALTON_PRIMES = (2, 3, 5, 7, 11, 13)

function sample_particles(sampler::HaltonSampler, problem::_LowVlasovMultiD{T}) where {T}
    return _halton_particles(sampler, problem, _vlasov_dims(problem))
end

function _halton_particles(sampler::HaltonSampler, problem::_LowVlasovMultiD{T},
        ::Val{D}) where {T, D}
    spans = xspan(problem)
    x_a = first.(spans)
    L = last.(spans) .- x_a
    v_c = (first.(vspan(problem)) .+ last.(vspan(problem))) ./ 2
    volume = prod(L)
    σ = _sampler_sigma(sampler, T)
    n = sampler.npairs
    nr = 2^D
    n ≤ typemax(Int) ÷ nr || throw(ArgumentError(
        "$nr npairs must be ≤ typemax(Int) in $(D)D$(D)V, got npairs = $n"))
    N = nr * n
    X = Matrix{T}(undef, D, N)
    V = Matrix{T}(undef, D, N)
    w = Vector{T}(undef, N)
    measure = volume / convert(T, N)
    for i in 1:n
        x = ntuple(j -> x_a[j] + L[j] * _radical_inverse(i, _HALTON_PRIMES[j], T), Val(D))
        u = ntuple(
            j -> σ *
                 convert(T, _norminv(_radical_inverse(i, _HALTON_PRIMES[D + j], Float64))),
            Val(D))
        for b in 0:(nr - 1)
            v = ntuple(j -> isodd(b >> (j - 1)) ? v_c[j] - u[j] : v_c[j] + u[j], Val(D))
            _check_node_velocity(sampler, problem, v)
            idx = (i - 1) * nr + b + 1
            for j in 1:D
                X[j, idx] = x[j]
                V[j, idx] = v[j]
            end
            w[idx] = _proposal_ratio(problem, x, v, v_c, σ) * measure
        end
    end
    _normalise_weights!(w, volume)
    return (; positions = X, velocities = V, weights = w)
end

function sample_particles(::QuietStartSampler, problem::_LowVlasovMultiD)
    d = _vlasov_dims(problem)
    throw(ArgumentError("QuietStartSampler stratifies 1D1V problems only, got a " *
                        "$(_dims_label(d)) problem; use HaltonSampler"))
end

_dims_label(::Val{D}) where {D} = "$(D)D$(D)V"
