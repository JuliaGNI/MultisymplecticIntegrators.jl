"""
    NestedSymbolicAnsatz(chain; x_boundary = Free(), modes = (1,), ncells, nq = 4,
        quadrature_span = nothing, derivatives = :forwarddiff)

The field of a method of lines: `u(t, x) = chain(embed(x); θ(t))`, a nested symbolic chain of
AbstractNeuralNetworks with its flat parameters `θ` as the unknowns of time, and a composite
Gauss–Legendre rule in space on which [`MethodOfLines`](@ref) integrates the density.

The rule has `ncells` uniform cells of `nq` nodes each on `quadrature_span`, which is the problem's
`xspan` where it is `nothing`. The embedding of `x` on the problem's `xspan = (a, b)`, `L = b − a`,
follows `x_boundary`, one of SimpleSplines' boundary conditions:

- `Free()`: the chain's input is `[x]`, and no boundary condition is imposed;
- `Dirichlet()`: `u = 4(x − a)(b − x)/L² · chain([ξ])` with `ξ = 2(x − a)/L − 1`, so that `u`
  vanishes at both ends; the data at the ends must be zero;
- `Periodic()`: the input is `(cos kφ, sin kφ)` for each `k` of `modes`, in that order, with
  `φ = 2π(x − a)/L`, so that `u` is `L`-periodic.

`modes` is read by `Periodic()` alone.

`derivatives` selects how [`MethodOfLines`](@ref) takes the chain's first derivatives: its value,
its derivative in the input and its derivative in the flat parameters at a node. The ansatz holds
the selection as the type of its field `kernels`: `nothing` for `:forwarddiff` and the
[`ChainKernels`](@ref) of the chain for `:symbolic`. With `derivatives = :forwarddiff`, the
default, a forward-mode pass of ForwardDiff takes them. With `derivatives = :symbolic`, the
constructor builds the three kernels of `SymbolicNeuralNetworks` from
`SymbolicNeuralNetwork(chain)` once and stores them in the ansatz, and the method evaluates them
and applies the chain rule of the embedding to them; every higher derivative is ForwardDiff's over
either selection. A chain that SymbolicNeuralNetworks cannot
trace, such as one that branches on its input or calls `mod2pi`, throws its error from the
constructor. The two selections agree to round-off and never bit for bit, and two builds of one
chain can generate sums whose terms differ in order, and so in their rounding. Outside the
domain of a function of the chain they differ: the code of SymbolicNeuralNetworks calls
`NaNMath`, whose functions return `NaN` there, and ForwardDiff calls those of `Base`, which throw
a `DomainError`, as `log` does at a negative argument.

The constructor throws an `ArgumentError` for another boundary condition, for `modes` other than a
non-empty tuple of positive integers, for `ncells < 1` or `nq < 1`, and for a `quadrature_span`
that is not two finite increasing numbers of a finite length, for a number of nodes `ncells nq`
beyond `typemax(Int)`, and for `derivatives` other than `:forwarddiff` and `:symbolic`; the span
throws the same where it loses a finite length in the element type of a problem. The chain is
checked against a problem where [`MethodOfLines`](@ref) builds its cache, and by
[`fit_parameters`](@ref).
"""
struct NestedSymbolicAnsatz{C <: Chain, B, M <: Tuple, S, K}
    chain::C
    x_boundary::B
    modes::M
    ncells::Int
    nq::Int
    quadrature_span::S
    kernels::K
end

# Callable wrapper preserving flat-vector `f(input, θ)` invocation over a `build_nn_function`
# kernel without compiling the symbolic expression twice. Internal callers read `.fn` directly
# with pre-unflattened parameters and batched node matrices.
struct _FlatKernel{F, L}
    fn::F
    layout::L
end
(k::_FlatKernel)(input, θ) = k.fn(input, unflatten(k.layout, θ))

"""
    ChainKernels

The compiled first derivatives of a chain that `SymbolicNeuralNetworks` builds from its symbolic
form: `value(input, θ)`, the chain's `D` outputs, `slope(input, θ)`, their `D × nin` derivative
in the input, and `gradient(input, θ)`, their `D × nθ` derivative in the flat parameters `θ`, in
the order of `flatten(params(NeuralNetwork(chain, T)))`. Each takes the input and the flat `θ` in
the element types that the method passes, a float, a ForwardDiff `Dual`, a nested `Dual`, a
[`RunningError`](@ref) or a `Dual` over one, and returns arrays of their promoted type.
"""
struct ChainKernels{V, X, G}
    value::V
    slope::X
    gradient::G
end

"""
    chain_kernels(chain)

The [`ChainKernels`](@ref) of the chain, built from `SymbolicNeuralNetwork(chain)` by
`build_nn_function`. A chain that SymbolicNeuralNetworks cannot trace throws its own error here.
"""
function chain_kernels(chain::Chain)
    snn = SymbolicNeuralNetwork(chain)
    out = chain(snn.input, params(snn))
    _, layout = flatten(params(NeuralNetwork(chain, Float64)))
    return ChainKernels(
        _FlatKernel(build_nn_function(out, snn), layout),
        _FlatKernel(build_nn_function(derivative(Jacobian(snn)), snn), layout),
        _FlatKernel(build_nn_function(flat_parameter_gradient(out, snn), snn), layout))
end

# The ansatz of each selection of the derivatives: no kernels for ForwardDiff's, and the chain's
# kernels for the symbolic ones.
const ForwardDiffNestedAnsatz = NestedSymbolicAnsatz{
    <:Chain, <:Any, <:Tuple, <:Any, Nothing}
const KernelNestedAnsatz = NestedSymbolicAnsatz{
    <:Chain, <:Any, <:Tuple, <:Any, <:ChainKernels}

function NestedSymbolicAnsatz(chain::Chain; x_boundary = Free(), modes = (1,),
        ncells::Integer, nq::Integer = 4, quadrature_span = nothing,
        derivatives = :forwarddiff)
    x_boundary isa Union{Free, Dirichlet, Periodic} ||
        throw(ArgumentError("x_boundary must be Free(), Dirichlet() or Periodic(), " *
                            "got $(x_boundary)"))
    (modes isa Tuple && !isempty(modes) &&
     all(k -> k isa Integer && k > 0, modes)) ||
        throw(ArgumentError("modes must be a tuple of positive integers, got $(modes)"))
    ncells ≥ 1 || throw(ArgumentError("ncells must be at least 1, got $(ncells)"))
    nq ≥ 1 || throw(ArgumentError("nq must be at least 1, got $(nq)"))
    # the number of nodes, which an overflow of Int would wrap
    widemul(Int(ncells), Int(nq)) ≤ typemax(Int) ||
        throw(ArgumentError("ncells nq = $(widemul(Int(ncells), Int(nq))) nodes exceed " *
                            "typemax(Int)"))
    span = quadrature_span === nothing ? nothing : nested_span(quadrature_span)
    (derivatives === :forwarddiff || derivatives === :symbolic) ||
        throw(ArgumentError("derivatives must be :forwarddiff or :symbolic, got " *
                            "$(repr(derivatives))"))
    kernels = derivatives === :symbolic ? chain_kernels(chain) : nothing
    return NestedSymbolicAnsatz(chain, x_boundary, map(Int, modes), Int(ncells), Int(nq),
        span, kernels)
end

# A quadrature span given by hand: two finite increasing numbers, kept as floats, of a finite
# length.
function nested_span(span)
    (length(span) == 2 && all(x -> x isa Real && isfinite(x), span) && span[1] < span[2]) ||
        throw(ArgumentError("quadrature_span must be two finite increasing numbers, " *
                            "got $(span)"))
    a, b = float.(promote(span[1], span[2]))
    check_span_length(a, b, span)
    return (a, b)
end

function check_span_length(a, b, span)
    (isfinite(a) && isfinite(b) && a < b && isfinite(b - a)) ||
        throw(ArgumentError("quadrature_span $(span) has no finite positive length in " *
                            "$(typeof(b - a))"))
    return nothing
end

function Base.show(io::IO, ansatz::NestedSymbolicAnsatz)
    print(io, "NestedSymbolicAnsatz with x_boundary = $(ansatz.x_boundary), ",
        "ncells = $(ansatz.ncells), nq = $(ansatz.nq), derivatives = ",
        ansatz.kernels === nothing ? ":forwarddiff" : ":symbolic")
end

"""
    nested_quadrature(ansatz, problem)

The nodes and the weights of the ansatz's composite Gauss–Legendre rule in the element type `T` of
the problem: `ncells` uniform cells of `nq` nodes on `quadrature_span`, or on the problem's `xspan`
where the span is `nothing`.
"""
function nested_quadrature(ansatz::NestedSymbolicAnsatz,
        problem::LagrangianPDEProblem{T}) where {T}
    a, b = quadrature_span(ansatz, problem)
    reference, reference_weights = gauss_legendre(ansatz.nq, T)
    width = (b - a) / ansatz.ncells
    nodes = Vector{T}(undef, ansatz.ncells * ansatz.nq)
    weights = similar(nodes)
    for cell in 1:(ansatz.ncells), q in 1:(ansatz.nq)

        i = (cell - 1) * ansatz.nq + q
        nodes[i] = a + (cell - 1 + reference[q]) * width
        weights[i] = reference_weights[q] * width
    end
    return nodes, weights
end

function quadrature_span(ansatz::NestedSymbolicAnsatz, problem::LagrangianPDEProblem{T}) where {T}
    span = ansatz.quadrature_span
    span === nothing && return xspan(problem)
    a, b = T(span[1]), T(span[2])
    check_span_length(a, b, span)
    return (a, b)
end

"""
    embedding_dimension(ansatz)

The number of inputs the embedding of `x` hands the chain: one for `Free()` and `Dirichlet()`, and
two per mode for `Periodic()`.
"""
function embedding_dimension(ansatz::NestedSymbolicAnsatz)
    embedding_dimension(ansatz.x_boundary, ansatz)
end
embedding_dimension(::Union{Free, Dirichlet}, ::NestedSymbolicAnsatz) = 1
embedding_dimension(::Periodic, ansatz::NestedSymbolicAnsatz) = 2 * length(ansatz.modes)

"""
    check_nested_chain(ansatz, problem)

Refuse a chain that does not fit the problem: a `DimensionMismatch` where the chain's output
dimension differs from the problem's components, or its input dimension from the embedding's.
"""
function check_nested_chain(ansatz::NestedSymbolicAnsatz, problem::LagrangianPDEProblem)
    D = components(problem)
    outputs = output_dimension(ansatz.chain)
    outputs == D ||
        throw(DimensionMismatch("the chain has $(outputs) outputs and the problem $(D) " *
                                "components"))
    inputs = input_dimension(ansatz.chain)
    embedded = embedding_dimension(ansatz)
    inputs == embedded ||
        throw(DimensionMismatch("the chain has $(inputs) inputs and the embedding of " *
                                "$(ansatz.x_boundary) with modes $(ansatz.modes) gives $(embedded)"))
    return nothing
end

"""
    nested_field(ansatz, ps, x, span)

The field `u(x)` of the ansatz, the `D` outputs of the chain with the parameters `ps` at the
embedding of `x` on `span = (a, b)`, the problem's `xspan`.
"""
function nested_field(ansatz::NestedSymbolicAnsatz, ps, x, span)
    return nested_field(ansatz.x_boundary, ansatz, ps, x, span)
end

function nested_field(::Free, ansatz::NestedSymbolicAnsatz, ps, x, span)
    return ansatz.chain([x], ps)
end

function nested_field(boundary::Dirichlet, ansatz::NestedSymbolicAnsatz, ps, x, span)
    input, bubble = nested_input(boundary, ansatz, x, span)
    return bubble .* ansatz.chain(input, ps)
end

function nested_field(boundary::Periodic, ansatz::NestedSymbolicAnsatz, ps, x, span)
    return ansatz.chain(nested_input(boundary, ansatz, x, span), ps)
end

"""
    nested_input(x_boundary, ansatz, x, span)

The chain's input at `x` on `span = (a, b)`, without its derivative in `x`: `(input, B)` for
`Dirichlet()`, with the bubble `B` of the field `u = B chain(input)`, and the features alone for
`Periodic()`.
"""
function nested_input(::Dirichlet, ::NestedSymbolicAnsatz, x, span)
    a, b = span
    len = b - a
    bubble = 4 * ((x - a) / len) * ((b - x) / len)
    ξ = 2 * (x - a) / len - 1
    return [ξ], bubble
end

function nested_input(::Periodic, ansatz::NestedSymbolicAnsatz, x, span)
    a, b = span
    φ = 2 * oftype(x, π) * (x - a) / (b - a)
    K = length(ansatz.modes)
    features = Vector{typeof(φ)}(undef, 2K)
    @inbounds for m in 1:K
        s, c = sincos(ansatz.modes[m] * φ)
        features[2m - 1] = c
        features[2m] = s
    end
    return features
end

"""
    SpatialEmbeddings{ST}

Precomputed spatial embeddings at a fixed set of spatial points for a [`NestedSymbolicAnsatz`](@ref):
column `r` of `input` and `slope` holds the embedded chain input and its spatial derivative at point
`r`, and `B[r]`, `B′[r]` hold the boundary bubble factor and its spatial derivative. Empty for ansätze
without a static spatial embedding.
"""
struct SpatialEmbeddings{ST}
    input::Matrix{ST}
    slope::Matrix{ST}
    B::Vector{ST}
    B′::Vector{ST}
end

"""
    spatial_embeddings(::Type{ST}, ansatz, points, span) -> SpatialEmbeddings{ST}

Precompute `(input, slope, B, B′)` in element type `ST` at each point of `points` on `span = (a, b)`.
"""
function spatial_embeddings(::Type{ST}, ansatz::NestedSymbolicAnsatz,
        points::AbstractVector, span) where {ST}
    nin = embedding_dimension(ansatz)
    n = length(points)
    input = Matrix{ST}(undef, nin, n)
    slope = Matrix{ST}(undef, nin, n)
    B = Vector{ST}(undef, n)
    B′ = Vector{ST}(undef, n)
    s = (ST(span[1]), ST(span[2]))
    for (r, pt) in enumerate(points)
        inp, slp, b, bp = nested_embedding(ansatz, ST(pt), s)
        @inbounds for m in 1:nin
            input[m, r] = inp[m]
            slope[m, r] = slp[m]
        end
        @inbounds B[r] = b
        @inbounds B′[r] = bp
    end
    return SpatialEmbeddings{ST}(input, slope, B, B′)
end

"""
    nested_embedding(ansatz, x, span)

The embedding of `x` on `span = (a, b)` as `(input, slope, B, B′)`: the chain's input, its
derivative in `x`, and the factor `B` of the field `u = B chain(input)` and its derivative `B′` in
`x`; `B = 1` and `B′ = 0` but for `Dirichlet()`.
"""
function nested_embedding(ansatz::NestedSymbolicAnsatz, x, span)
    return nested_embedding(ansatz.x_boundary, ansatz, x, span)
end

function nested_embedding(::Free, ::NestedSymbolicAnsatz, x, span)
    return [x], [one(x)], one(x), zero(x)
end

function nested_embedding(boundary::Dirichlet, ansatz::NestedSymbolicAnsatz, x, span)
    input, bubble = nested_input(boundary, ansatz, x, span)
    a, b = span
    len = b - a
    slope = 4 * ((b - x) / len - (x - a) / len) / len
    return input, [2 / len + zero(x)], bubble, slope
end

function nested_embedding(boundary::Periodic, ansatz::NestedSymbolicAnsatz, x, span)
    features = nested_input(boundary, ansatz, x, span)
    a, b = span
    φ′ = 2 * oftype(x, π) / (b - a)
    # the slope of cos kφ is −k sin kφ φ′, of sin kφ its neighbour k cos kφ φ′
    slopes = [isodd(i) ? -ansatz.modes[(i + 1) ÷ 2] * features[i + 1] * φ′ :
              ansatz.modes[i ÷ 2] * features[i - 1] * φ′
              for i in eachindex(features)]
    return features, slopes, one(x), zero(x)
end

"""
    chain_layout(chain, ::Type{T})

The parameter layout of the chain's flat parameters and the partition of their indices into the
block the output depends on linearly and the rest, as AbstractNeuralNetworks' `parameter_partition`
gives it.
"""
function chain_layout(chain::Chain, ::Type{T}) where {T}
    ps = params(NeuralNetwork(chain, T))
    _, layout = flatten(ps)
    return layout, parameter_partition(chain, ps)
end

"""
    fit_parameters(ansatz, problem, start) -> Vector{T}

The flat parameters of the ansatz's chain that fit the problem's initial `u` at the nodes of the
ansatz's quadrature in the least-squares sense, weighted by the rule's weights, from the parameters
`start`, in the element type `T` of the problem.

The fit is GeometricSolvers' `GaussNewton` with a truncated SVD and the `LevenbergMarquardt`
globalisation: on the reduced problem of a `VariableProjection` over the chain's linear block, the
parameters of a last `Linear`, `Affine` or `MaskedAffine` layer, where that block is a proper
non-empty subset of the parameters, and on all parameters otherwise. It throws a `DimensionMismatch`
for a chain that does not fit the problem, as the cache of a [`MethodOfLines`](@ref) does, and for
a `start` whose length is not the chain's number of parameters. It returns the solver's last iterate
whatever the status of the solve, so a `start` that is not finite gives parameters that are not
finite, which [`MethodOfLines`](@ref) refuses; the residual of the fit is the caller's check.
"""
function fit_parameters(ansatz::NestedSymbolicAnsatz, problem::LagrangianPDEProblem{T},
        start::AbstractVector) where {T}
    check_nested_chain(ansatz, problem)
    layout, partition = chain_layout(ansatz.chain, T)
    length(start) == length(layout) ||
        throw(DimensionMismatch("start has $(length(start)) entries and the chain " *
                                "$(length(layout)) parameters"))
    nodes, weights = nested_quadrature(ansatz, problem)
    D = components(problem)
    target = vec(problem.ics_function(nodes, problem.params).u)
    roots = sqrt.(weights)
    span = xspan(problem)
    n = length(nodes)
    function residual!(r, θ, _)
        ps = unflatten(layout, θ)
        for i in 1:n
            u = nested_field(ansatz, ps, nodes[i], span)
            for d in 1:D
                k = (d - 1) * n + i
                r[k] = roots[i] * (u[d] - target[k])
            end
        end
        return r
    end
    problem_ls = GeometricSolvers.LeastSquaresProblem(residual!, n * D)
    options = GeometricSolvers.Options(T; f_abstol = zero(T), f_reltol = zero(T),
        x_reltol = 4 * eps(T), max_iterations = 200)
    θ0 = Vector{T}(start)
    method = GeometricSolvers.GaussNewton(; linsolve = GeometricSolvers.SVDFactorization(),
        globalization = GeometricSolvers.LevenbergMarquardt(T))
    θ, _ = if isempty(partition.linear) || isempty(partition.nonlinear)
        GeometricSolvers.solve(problem_ls, θ0, method; options)
    else
        GeometricSolvers.solve(
            GeometricSolvers.VariableProjection(problem_ls, collect(partition.linear)),
            θ0, method; options)
    end
    return convert(Vector{T}, θ)
end
